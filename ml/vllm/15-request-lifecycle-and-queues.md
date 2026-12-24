# Ch 15 — 请求生命周期与队列策略

> **目标**：把一个请求从进入引擎到离开引擎的状态流转、排队位置、准入条件和 abort 路径讲清楚；解释 FCFS 与 priority 两种队列策略在准入与抢占上的真实差别；用纯 Python 模拟量化 abort 释放 KV 块带来的等待时间差异。
> **环境**：vLLM 0.35.0（V1 引擎，源码 commit `4cc0dd4`，路径相对 `.scratch/vllm-src-v0.35.0/`）；本机 Python 3.14.4。模拟脚本 `ml/vllm/code/15_queue_policy.py` 为纯 Python，不启动模型或 `EngineCore`。

## 为什么需要这个？

[Ch 12 — 连续批处理与 iteration 级调度](./12-continuous-batching.md) 把一次调度迭代看成一笔 token 预算，[Ch 13 — V1 Scheduler 源码精读](./13-v1-scheduler-source.md) 顺着 `schedule()` 走了一遍预算分配。但实际系统里还有另一组问题不在这两章的主线上：

1. **一个请求在什么状态、排在哪条队列里？** waiting 里的请求和 running 里的请求，处理规则完全不同；阻塞在语法编译、远程 KV 传输或流式输入上的请求，也与普通 waiting 不同。
2. **先来先服务（FCFS）和优先级（priority）究竟差在哪？** 只是把 waiting 换成堆吗？已经 running 的请求会被后来者挤掉吗？KV 不够时又由谁决定牺牲谁？
3. **客户端断开或调用 abort 时，资源什么时候释放？** 是等请求自然生成完，还是立即归还 KV 块与 running 槽位？等待中的请求什么时候能补上？
4. **队列长度有没有上限？** `max_num_seqs`、`max_num_active_seqs`、`max_num_queued_reqs` 分别管什么，分别在哪个进程生效？

这些问题决定了线上行为：优先级配置错可能导致低优先级请求饿死；误解 abort 的释放时机可能误判显存占用；把 API 层的队列上限和调度器的并发上限混为一谈，会在容量规划时算出错误结论。

本章围绕 `vllm/v1/request.py`、`vllm/v1/core/sched/request_queue.py`、`vllm/v1/core/sched/scheduler.py` 与 `vllm/v1/engine/` 下的调用链展开，并用模拟脚本把 FCFS/priority 与 abort 释放变成可重复的对照实验。

## 先建立直觉

### 一个请求的状态机

`RequestStatus` 定义在 `vllm/v1/request.py:427-454`。忽略细节，先看主路径与三个阻塞状态：

```
新建请求
  │
  ▼
WAITING ──────────────┐
  │  准入成功          │  被抢占（KV 不够）
  ▼                   │
RUNNING ──────────────┘（PREEMPTED，重新回到 waiting）
  │
  │ 停止条件满足：stop token / max_tokens / abort / error
  ▼
FINISHED_STOPPED / FINISHED_LENGTH_CAPPED / FINISHED_ABORTED /
FINISHED_IGNORED / FINISHED_ERROR / FINISHED_REPETITION

阻塞型等待（不在 RUNNING，也不产出 token）：
  WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR   语法还在后台编译
  WAITING_FOR_REMOTE_KVS                  KV connector 正在加载远端 KV
  WAITING_FOR_STREAMING_REQ               流式输入会话等待下一段输入
```

`RequestStatus` 是 `IntEnum`，`is_finished()` 的判断条件是 `status > RequestStatus.PREEMPTED`（`vllm/v1/request.py:448-450`）。这个顺序意味着 `PREEMPTED` 不是终态：它之后的状态才算“完成”。`FINISHED_ABORTED` 映射到 `FinishReason.ABORT`，`FINISHED_IGNORED`（prompt 超长被忽略）映射到 `FinishReason.LENGTH`（`vllm/v1/request.py:461-469`）。

`Request.__init__` 在收到 `SamplingParams` 且其中带 `structured_outputs` 时，直接把初始状态设为 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`（`vllm/v1/request.py:120-125`），而不是普通 `WAITING`。这个细节在 Ch 17 还会遇到。

### 调度器眼里有不止一个 waiting

0.35.0 的 `Scheduler` 初始化了四个等待容器（`vllm/v1/core/sched/scheduler.py:261-269`）：

```
self.waiting           普通等待队列（FCFS deque 或 priority heap）
self.kv_holding_waiting 已经持有 KV block、但还没在 RUNNING 的请求
self.async_kv_waiting   能通过 KV connector 异步加载 KV 的请求
self.deferred_waiting  本步被跳过或处于阻塞状态的请求（set，用于统计与跳过）

self.running           list，按准入顺序保存正在跑的请求
```

入队路由由 `_enqueue_waiting_request` 决定（`vllm/v1/core/sched/scheduler.py:2917-2932`）：

```python
# vllm/v1/core/sched/scheduler.py:2917-2932（源码摘录，16 行）
    def _enqueue_waiting_request(self, request: Request) -> None:
        if self._is_blocked_waiting_status(request.status):
            self.deferred_waiting.add(request)
        if self._holds_kv_blocks(request):
            self.kv_holding_waiting.add_request(request)
        elif (
            self.connector is not None
            and (
                self.scheduler_config.max_num_inflight_kv_loads
                or self.scheduler_config.max_async_kv_loads_per_step
            )
            and self.connector.may_load_async(request)
        ):
            self.async_kv_waiting.add_request(request)
        else:
            self.waiting.add_request(request)
```

读法：被标记为 blocked 的请求额外记入 `deferred_waiting`，但它仍会进入下面三个队列之一（通常是 `waiting`）；而“持有 KV 块”的请求优先进入 `kv_holding_waiting`，因为调度器必须先把它们排空，避免一个持块请求卡在会失败分配的新请求后面（见源码注释 `vllm/v1/core/sched/scheduler.py:264-266`）。扫描 waiting 时，`_next_waiting_queue`（`vllm/v1/core/sched/scheduler.py:2974-2987`）会在 `waiting` 与 `async_kv_waiting` 之间比较队头：priority 策略比较 `Request.__lt__`（`async_head < head`），FCFS 比较 `arrival_time`。

## Request：排序键与生命周期字段

`Request.__init__` 里与本章相关的字段（`vllm/v1/request.py:66-125`）：

| 字段 | 来源 | 作用 |
| --- | --- | --- |
| `request_id` | 输入处理阶段生成/透传 | 在 `self.requests` 字典与 running/waiting 中定位请求 |
| `priority` | `EngineCoreRequest.priority`，默认 0 | priority 策略的排序主键：数值越小越先 |
| `arrival_time` | 未传时取 `time.time()` | 同优先级时的 tie-break；FCFS 队列的到达时间参考 |
| `status` | 初始 `WAITING` 或 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` | 生命周期状态 |
| `sampling_params` | 请求参数 | `max_tokens`、`stop_token_ids`、`structured_outputs` 等 |
| `num_computed_tokens` | 初始 0 | 已被前向计算的 token 数，预算与抢占恢复都看它 |
| `num_tokens` | 动态属性 | `prompt + output` 总 token 数 |

priority 策略下，堆里存放的就是 `Request` 对象本身，比较逻辑是 `Request.__lt__`（`vllm/v1/request.py:414-424`）：

```python
# vllm/v1/request.py:414-424（源码摘录，11 行）
    def __lt__(self, other: "Request") -> bool:
        """Compare two requests based on priority, arrival time, and request ID.
        Used in priority scheduling.
        """
        if self.priority != other.priority:
            return self.priority < other.priority
        if self.arrival_time != other.arrival_time:
            return self.arrival_time < other.arrival_time
        if self.request_id != other.request_id:
            return self.request_id < other.request_id
        return id(self) < id(other)
```

四个层级的比较键依次是：`priority`（小者先）→ `arrival_time`（早者先）→ `request_id`（字典序小者先）→ 对象地址兜底，保证全序，避免两个对象在所有字段相等时堆比较出现不确定行为。最后一行用 `id(self)` 兜底，是为了在 `request_id` 也相同（理论上不该发生）时仍能给出确定顺序。

## 队列实现：deque 与 heap

`SchedulingPolicy` 只有两个取值：`FCFS = "fcfs"` 与 `PRIORITY = "priority"`（`vllm/v1/core/sched/request_queue.py:14-17`）。`create_request_queue` 按策略返回 `FCFSRequestQueue` 或 `PriorityRequestQueue`，外层可包一层 `TalliedRequestQueue` 用于统计排队工作量（`vllm/v1/core/sched/request_queue.py:250-261`）。

三种实现的关键差异：

| 操作 | `FCFSRequestQueue`（`deque`） | `PriorityRequestQueue`（heap） |
| --- | --- | --- |
| `add_request` | `append`，O(1) | `heappush`，O(log n)，按 `Request.__lt__` |
| `pop_request` | `popleft`，O(1) | `heappop`，O(log n) |
| `peek_request` | 取 `self[0]` | 取 `self._heap[0]` |
| `prepend_request` | `appendleft`，O(1) | 直接 `heappush`，仍按 `(priority, arrival_time)` 排 |
| `remove_request(s)` | `deque.remove` / 过滤重建 | 列表移除后 `heapify` |
| 遍历 `__iter__` | 按队列顺序 | 复制堆逐个 `heappop`，不修改原堆 |

一个常被忽略的语义：**在 priority 队列中，`prepend_request` 没有“插到最前面”的效果**，它只是再入堆一次（`vllm/v1/core/sched/request_queue.py:160-175` 的注释写得很明确）。因此被抢占的请求在 FCFS 下回到队首、在 priority 下按 `(priority, arrival_time)` 重新排位（`scheduler.py:1919-1925` 的 `_preempt_request` 调用 `self.waiting.prepend_request(request)`）。`PriorityRequestQueue` 的 `__iter__` 返回的是拷贝的弹出序列（`request_queue.py:195-200`），不会破坏原堆。

策略由 `Scheduler` 构造时解析（`vllm/v1/core/sched/scheduler.py:246-252`），配置默认值是 `"fcfs"`（`vllm/config/scheduler.py:200-206`），CLI 开关为 `--scheduling-policy`（`vllm/engine/arg_utils.py:1807`）。如果配上非法字符串，构造 `SchedulingPolicy` 时会抛 `ValueError: Unknown scheduling policy: ...`（`scheduler.py:247-251`）。

## 0.35.0 的缓存感知准入重排

等待队列的顺序并非在所有情况下都等于到达顺序。0.35.0 增加了一个可选的 **缓存感知准入（cache-aware admission）** 机制：当 KV cache 使用率超过阈值时，在等待队列的窗口内，把已经命中前缀缓存的请求排到前面，避免它们被冷请求挤出缓存后再重算。核心函数 `_reorder_waiting_by_cached_prefix` 在 `vllm/v1/core/sched/scheduler.py:2934-2971`，调用点在 waiting 调度之前（`scheduler.py:1073-1075`）。

它的生效条件（`scheduler.py:435-444` 与 `2934-2971`）：

- 调度策略必须是 `FCFS` 且启用了前缀缓存；否则 `cache_aware_window` 被强制设为 0，重排不会发生。
- `cache_aware_admission_window` 默认 `0`（关闭），必须显式设置；重排只作用于等待队列的前 `window` 个请求。
- `kv_cache_manager.usage < cache_aware_admission_threshold`（默认 `0.5`）时跳过，避免缓存还宽裕时改变公平性。
- 只重排窗口内状态为 `WAITING` 且 `num_computed_tokens == 0` 的普通请求；阻塞状态或已部分计算的请求位置不动，也不会被越过。
- 排序键是 `(-cached_tokens, 原索引)`：命中前缀越长的越靠前，命中长度相同则保持到达顺序。

用 `ml/vllm/code/15_queue_policy.py` 的 D 场景可以直观看到这个窗口语义：

```
原始 waiting: ['q1', 'q2', 'q3', 'q4', 'q5']
usage=0.80, window=5: ['q5', 'q2', 'q3', 'q4', 'q1']
usage=0.40 < threshold=0.5: ['q1', 'q2', 'q3', 'q4', 'q5']
window=0（默认关闭）: ['q1', 'q2', 'q3', 'q4', 'q5']
说明: q4 处于 blocked/部分计算状态，位置固定在 index 3，不被越过。
```

注意重排的边界被刻意限制在窗口内、且不越过 blocked 请求：源码注释称其为“同侪重排，而不是优先级变更”（`scheduler.py:2936-2943`）。这个设计的代价是每步每个窗口内请求多做一次前缀缓存探测，因此 `cache_aware_admission_window` 的文档建议用刚好覆盖常规队列深度的最小窗口（`vllm/config/scheduler.py:252-265`）。

## 准入：谁能在这一步进入 RUNNING

`schedule()` 的第一步是扫 running、第二步才扫 waiting（`scheduler.py:813` 与 `1071-1072`；详见 Ch 12/13）。waiting 循环要同时满足几个上限：

1. **running 槽位**：`num_running = len(self.running) + self.num_waiting_for_streaming_input`，当 `num_running >= self.max_num_active_reqs` 时不再准入新请求（`scheduler.py:1100-1115`）。
2. **token 预算**：`token_budget <= 0` 或 `input_budget <= draft_slots` 时退出循环（`scheduler.py:1104-1108`、`1125-1128`）。
3. **KV block**：`kv_cache_manager.allocate_slots(...)` 返回 `None` 时，当前等待循环 `break`（`scheduler.py:1540-1547`）。注意这里是 **break 而非 continue**：队头请求放不进 KV，后面的请求即使更小也不会被跳过；这一点在 Ch 12 讲 chunked prefill 的队头阻塞时也出现过。

三个“并发上限”容易混淆：

| 配置 | 默认 | 生效位置 | 含义 |
| --- | --- | --- | --- |
| `max_num_seqs` | 128（`DEFAULT_MAX_NUM_SEQS`，`vllm/config/scheduler.py:42`） | 调度器 + ModelRunner 缓冲区 | `max_num_running_reqs`，同时限制 running 请求数与模型前向 batch 槽位 |
| `max_num_active_seqs` | `None` | 调度器准入 | 只限制准入 RUNNING 的请求数，必须 `<= max_num_seqs`，用于不缩小 ModelRunner 容量而降低并发（`vllm/config/scheduler.py:68-79`） |
| `max_num_queued_reqs` | `None` | API server 进程（`AsyncLLM.add_request`） | 限制“等待 + 运行”的总在途请求数；超过时直接拒绝并返回 HTTP 503（`vllm/config/scheduler.py:123-135`） |
| `max_num_queued_tokens` | `None` | API server 进程 | 限制处于 prefill 阶段请求的 prompt token 总数，超过同样拒绝（`vllm/config/scheduler.py:136-148`） |

`max_num_queued_reqs` 的检查发生在 `AsyncLLM.add_request`（`vllm/v1/engine/async_llm.py:375-401`）：它读取 `self.admission_stats.get_num_requests()`（如果共享内存可用）或本地 `get_num_unfinished_requests()`，超过上限就抛 `QueueOverflowError`。这个计数由 `vllm/v1/engine/output_processor.py:961-965` 在请求添加/结束时写入 `admission_stats`。

顺带澄清 `vllm/v1/engine/admission_control.py` 的真实内容：0.35.0 里它只包含 `SharedAdmissionStats`——把每个 API server 进程的未完成请求计数写到共享内存的不同 slot 中，每个 slot 按 64 字节缓存行对齐以避免伪共享（`admission_control.py:10-48`）。它本身不做复杂准入策略，真正的限制逻辑在 `AsyncLLM.add_request`。

### priority 与抢占：两件不同的事

把 `policy` 设为 `priority` 后，**新到达的高优先级请求不会立即抢占已经 RUNNING 的低优先级请求**，它只是在 waiting 堆里排到前面，等有槽位或 KV 空间时先被准入。抢占只在 KV block 分配失败时发生（`scheduler.py:933-944`）：

```python
# vllm/v1/core/sched/scheduler.py:933-944（源码摘录，12 行）
                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                    else:
                        preempted_req = self.running[-1]

                    # A deferred free will not help with immediate allocation.
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break
```

所以两种策略下的 victim 选择不同：

- **FCFS**：`self.running[-1]`，即最后被准入的 running 请求。
- **priority**：`max(running, key=(priority, arrival_time))`，即优先级数值最大（最低优先级）、同优先级中到达最晚的请求。

被抢占的请求由 `_preempt_request`（`scheduler.py:1877-1925`）释放 KV block、清零 `num_computed_tokens`、状态改为 `PREEMPTED`，再调用 `self.waiting.prepend_request(request)` 放回等待队列。结合前面 `prepend_request` 在两种队列中的语义：FCFS 下回到队首，priority 下按 `(priority, arrival_time)` 重新入堆。抢占的代价与恢复细节在 [Ch 14 — 抢占与恢复](./14-preemption-and-recovery.md)。

## 代码：FCFS vs priority 与 abort 资源释放

脚本路径：`ml/vllm/code/15_queue_policy.py`。它用极简模型复刻了以下规则：

- 请求字段与 `Request.__lt__` 一致：priority 小者优先，其次到达时间，再按 id。
- `FCFSQueue`（`deque`）与 `PriorityQueue`（`heapq`）对应两种队列。
- 每个请求在准入时一次性 prefill 整段 prompt；此后每步 decode 一个 token；KV 块按 `ceil((prompt + 已回灌输出) / 16)` 增长；完成或 abort 时立即释放。
- 准入同时受 `max_num_active` 与 `block_capacity` 限制；队头块不够时 `break`，模拟 `scheduler.py:1540-1547`。

运行命令：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/15_queue_policy.py
```

场景 A：4 个请求、`max_num_active=2`，比较 FCFS 与 priority 的准入与完成顺序（真实输出，节选）：

```text
A. 队列策略：FCFS vs priority（max_num_active=2, block_capacity=200）
请求: A(arr=0,prio=5,6 tok) B(arr=0,prio=1,4) C(arr=0,prio=3,8) D(arr=2,prio=0,4)
--- policy=fcfs ---
准入顺序: A -> B -> C -> D
完成顺序: B -> A -> D -> C
  step  0: 准入 A (priority=5, blocks=3, used=3/200)
  step  0: 准入 B (priority=1, blocks=2, used=5/200)
  step  3: 完成 B，释放 3 blocks（used=4/200）
  step  4: 准入 C (priority=3, blocks=1, used=5/200)
  step  5: 完成 A，释放 4 blocks（used=2/200）
  step  6: 准入 D (priority=0, blocks=1, used=3/200)
  step  9: 完成 D，释放 2 blocks（used=2/200）
  step 11: 完成 C，释放 2 blocks（used=0/200）

--- policy=priority ---
准入顺序: B -> C -> D -> A
完成顺序: B -> C -> D -> A
  step  0: 准入 B (priority=1, blocks=2, used=2/200)
  step  0: 准入 C (priority=3, blocks=1, used=3/200)
  step  3: 完成 B，释放 3 blocks（used=2/200）
  step  4: 准入 D (priority=0, blocks=1, used=3/200)
  step  7: 完成 C，释放 2 blocks（used=2/200）
  step  7: 完成 D，释放 2 blocks（used=0/200）
  step  8: 准入 A (priority=5, blocks=3, used=3/200)
  step 13: 完成 A，释放 4 blocks（used=0/200）
```

同一个 A（最先到达）在 FCFS 下先被准入，在 priority 下优先级数值最大（5），一直等到 B、C、D 都完成才被准入——这是低优先级请求被饿死的直接示例。完成顺序里 B 在两种策略下都最先结束，因为它在两种顺序里都排在前面。

场景 B：`max_num_active=1`，低优先级 L 在 step 0 已 RUNNING，高优先级 H 在 step 1 到达（真实输出）：

```text
B. priority 不是抢占式：已有 RUNNING 请求不会被后来高优先级挤掉
--- max_num_active=1, policy=priority ---
准入顺序: L -> H
完成顺序: L -> H
  step  0: 准入 L (priority=10, blocks=1, used=1/200)
  step  5: 完成 L，释放 2 blocks（used=0/200）
  step  6: 准入 H (priority=0, blocks=1, used=1/200)
  step  7: 完成 H，释放 2 blocks（used=0/200）
```

这里刻意把 `block_capacity` 设得很大（200），没有 KV 压力，所以调度器不会触发抢占逻辑；H 只能等 L 自然结束。如果在场景 B 把 `block_capacity` 调到 2，让 L 在 decode 时申请新块失败，才会进入 `scheduler.py:933-944` 的抢占分支——那属于 Ch 14 的主题。

场景 C：KV 块容量成为瓶颈时，abort 立即释放块对等待请求的影响（真实输出，节选）。配置为 `block_capacity=12`、`max_num_active=4`，R1/R2/R3 各需要 3 个块起步、随后涨到 4 个块；R4 需要 4 个块，只能等：

```text
C. abort 释放资源：block_capacity=12 时 R4 要等 R1-R3 释放 4 个块
--- 不 abort ---
准入顺序: R1 -> R2 -> R3 -> R4
完成顺序: R1 -> R2 -> R3 -> R4
  step  0: 准入 R1 (priority=0, blocks=3, used=3/12)
  step  0: 准入 R2 (priority=0, blocks=3, used=6/12)
  step  0: 准入 R3 (priority=0, blocks=3, used=9/12)
  step  0: 队头 R4 需要 4 blocks，剩余 3，队头阻塞
  step 15: 完成 R1，释放 4 blocks（used=8/12）
  step 15: 完成 R2，释放 4 blocks（used=4/12）
  step 15: 完成 R3，释放 4 blocks（used=0/12）
  step 16: 准入 R4 (priority=0, blocks=4, used=4/12)
  step 16: 完成 R4，释放 4 blocks（used=0/12）

--- step 5 abort R1（并重复 abort R1、abort 未知 ID） ---
准入顺序: R1 -> R2 -> R3 -> R4
完成顺序: R4 -> R2 -> R3
abort 顺序: R1
  step  5: abort R1（在 running），释放 4 blocks（used=8/12）
  step  5: abort R1 -> 忽略（不存在或已结束）
  step  5: abort NOPE -> 忽略（不存在或已结束）
  step  5: 准入 R4 (priority=0, blocks=4, used=12/12)
  step  5: 完成 R4，释放 4 blocks（used=8/12）
  step 15: 完成 R2，释放 4 blocks（used=4/12）
  step 15: 完成 R3，释放 4 blocks（used=0/12）
R4: admit_step=5, finish_step=5
```

R4 的准入步从 16 提前到 5，收益来自 abort 立刻把 R1 的 4 个块归还块池。脚本还验证了两个幂等路径：同一 step 重复 abort 同一个 request_id，以及 abort 未知 ID，都会被忽略；对已经完成的 R4 再 abort 也返回“忽略”。这对应 `finish_requests` 里的 `if request is None or request.is_finished(): continue`（`scheduler.py:3271-3274`）。

### 故意改错：缺少 `__lt__` 与空队列 peek

脚本 E 场景故意复现两个真实异常（真实输出）：

```text
E. 故意改错：真实异常输出
  TypeError: '<' not supported between instances of 'NoOrderRequest' and 'NoOrderRequest'
  IndexError: peek from an empty queue
```

第一个错误来自把没有实现 `__lt__` 的对象塞进 `heapq`：第一次 `heappush` 不比较，第二次 push 需要比较时就抛 `TypeError`。这正是 `Request.__lt__` 存在的原因。第二个错误对应 `FCFSRequestQueue.peek_request` 在空队列上的 `raise IndexError("peek from an empty queue")`（`request_queue.py:106-110`）。

## 底层机制：abort 与流式取消的完整链路

“abort 时 KV 什么时候释放”这个问题的答案分布在四个层次。按调用方向从外到内：

1. **生成协程感知取消**：在 `AsyncLLM.generate` 的循环里，如果客户端断开，生成器会被关闭或任务被取消。代码在 `vllm/v1/engine/async_llm.py:832-838` 捕获 `(asyncio.CancelledError, GeneratorExit)`，调用 `await self.abort(q.request_id, internal=True)` 后重新抛出。
2. **AsyncLLM.abort**（`async_llm.py:980-990`）：先让 `OutputProcessor.abort_requests(request_ids, internal)` 把外部 ID 展开成内部 ID 并清理请求状态，再调用 `await self.engine_core.abort_requests_async(all_request_ids)`。在流式生成中，`OutputProcessor` 还会把停止字符串触发的 `reqs_to_abort` 走同一路径（`async_llm.py:946-949`）。
3. **OutputProcessor.abort_requests**（`vllm/v1/engine/output_processor.py:635-698`）：如果传的是外部请求 ID，会从 `external_req_ids` 取出所有对应的内部 ID（并行采样会产生多个内部请求）；同时处理父子请求，父请求被 abort 时递归 abort 子请求。对每个内部 ID，从 `request_states` 弹出状态，往输出队列放入一个 `finish_reason=ABORT` 的终态结果，并更新 admission 计数。
4. **EngineCore 与 Scheduler**：`EngineCore.abort_requests` 只是转发（`vllm/v1/engine/core.py:607-612`）：

```python
# vllm/v1/engine/core.py:607-612（源码摘录，6 行）
    def abort_requests(self, request_ids: list[str]):
        """Abort requests from the scheduler."""
        # TODO: The scheduler doesn't really need to know the
        # specific finish reason, TBD whether we propagate that
        # (i.e., client-aborted vs stop criteria met).
        self.scheduler.finish_requests(request_ids, RequestStatus.FINISHED_ABORTED)
```

`Scheduler.finish_requests`（`scheduler.py:3242-3311`）分两遍处理：第一遍筛掉未知或已结束的 ID、把有效请求分为 running 与 waiting 两组；然后批量从 `running` 与四个 waiting 容器移除（`scheduler.py:3284-3291`）。第二遍把每个有效请求的状态设为 `FINISHED_ABORTED`，并调用 `_free_request`（`scheduler.py:3294-3311`）。`_free_request` 释放 encoder cache、记录 `finished_req_ids`，在非延迟释放的情况下调用 `_free_blocks`（`scheduler.py:3312-3352`）；`_free_blocks` 再调用 `_free_request_blocks`，最终走到 `kv_cache_manager.free(request)`（`vllm/v1/core/kv_cache_manager.py:693-705`）与 `block_pool.free_blocks`（`vllm/v1/core/block_pool.py:812`）。

时序上还有两个细节：

- **执行中断的 abort 在输出更新前处理**：`EngineCore.step` 在拿到模型输出后、调用 `update_from_output` 前，会先 `_process_aborts_queue()`（`vllm/v1/engine/core.py:727-734` 与 `904-912`）。这样在 GPU 执行期间到达的 abort 不会等本步的输出处理完才生效。
- **延迟释放**：如果配置了 KV connector，且它还需要在块被复用前完成异步写回，`_free_request` 可能设置 `delay_free_blocks=True`，把块交给 connector 稍后释放（`scheduler.py:3322-3344`、`3362-3367`）。普通部署没有 connector 时，abort 当步就释放。

把这条链路与模拟场景 C 对照：模拟中“step 5 abort R1”对应的就是引擎在两个 step 之间收到 abort、`finish_requests` 清掉 running 与块、下一个 `schedule()` 立刻能把 R4 放进空出来的块。真实系统的释放还会受“当前 step 已提交的 GPU 工作尚未完成”影响，因此 0.35.0 用 `deferred_frees` 与 `processed_step_seq` 做栅栏（`scheduler.py:3348-3385` 的 `_free_request_blocks` / `_drain_deferred_frees`），确保块不会在 GPU 仍可能写入时被复用。

## 对比与取舍

| 维度 | FCFS（默认） | Priority |
| --- | --- | --- |
| waiting 数据结构 | `deque`，O(1) 进出 | 小顶堆，O(log n) 进出 |
| 准入顺序 | 严格到达顺序 | `(priority, arrival_time, request_id)` |
| 抢占 victim（仅 KV 分配失败时） | `running[-1]`（最后准入者） | `max((priority, arrival_time))`（最低优先级、最晚到达） |
| 公平性 | 先到先得，无饥饿（除非 KV 长期不足） | 高优先级持续到达时，低优先级可能长期等待 |
| 额外开销 | 无 | 堆操作、比较键维护 |
| 适用场景 | 通用在线服务、默认配置 | 多租户或交互式请求需要压过批处理任务时 |

缓存感知准入重排是 FCFS 之上的局部修改，取舍点在于：用一点公平性和每步缓存探测开销，换取“已命中前缀的请求先跑、少驱逐缓存块”的局部性收益。它的作用域限定在窗口内和普通 WAITING 请求上，因此不会彻底打乱等待顺序；但也因此只对队列头部附近的请求有效。

队列上限的取舍是另一组：`max_num_queued_reqs` 在 API 层快速返回 503，保护引擎不被无限排队压垮，代价是客户端需要自己重试/换实例；`max_num_active_seqs` 在调度器层压低并发而不缩小 ModelRunner 的缓冲区与图捕获尺寸，适合“想少跑但不想重新编译/缩容”的场景。两者与 `max_num_seqs` 的关系是：

```
max_num_active_seqs <= max_num_seqs                       （配置校验，scheduler.py:423-428）
API 层最大在途数 ≈ max_num_queued_reqs                     （跨 DP rank 统计，在 API 进程检查）
调度器单 rank 运行上限 = max_num_seqs / max_num_active_seqs
```

## 踩雷集锦

1. **错误直觉**：设了 `--scheduling-policy priority`，后来的高优先级请求会立刻抢走低优先级请求的 running 槽位。  
   **正确认识**：priority 只改变 waiting 队列顺序与 KV 压力下的抢占 victim 选择；新请求到达本身不触发抢占。只有 KV block 分配失败时才会进入抢占分支（`scheduler.py:933-944`），且被抢占的请求回到 waiting 重新排队。

2. **错误直觉**：abort 只是让客户端收不到后续 token，KV block 要等请求自然结束或引擎重启才回收。  
   **正确认识**：客户端断开会让 `AsyncLLM.generate` 捕获取消并调用 `abort`，经 `OutputProcessor` 与 `EngineCore` 传到 `Scheduler.finish_requests(..., FINISHED_ABORTED)`，后者立即把请求移出 running/waiting 并在 `_free_request` 中释放 KV block（启用 KV connector 且需要异步写回时才会延迟释放）。

3. **错误直觉**：调度器只有一个 waiting 队列，所有“等待中”的请求共享同一个顺序。  
   **正确认识**：0.35.0 有 `waiting`、`kv_holding_waiting`、`async_kv_waiting` 三个队列，外加记录跳过/阻塞请求的 `deferred_waiting` 集合；持有 KV 块的请求会被优先排空，异步 KV 加载请求可以通过 `_next_waiting_queue` 与普通等待请求竞争队头。

4. **错误直觉**：`max_num_seqs` 就是 API 能接受的最大请求数，超过就返回 503。  
   **正确认识**：`max_num_seqs` 是调度器与 ModelRunner 的单 rank 并发上限；API 层在途总量由 `max_num_queued_reqs`（以及按 prompt token 计数的 `max_num_queued_tokens`）控制，并在 `AsyncLLM.add_request` 中抛 `QueueOverflowError`。两者默认都不设 API 总量上限。

5. **错误直觉**：缓存感知重排会把任何命中前缀缓存的请求插到队首，越过阻塞请求和其他所有等待者。  
   **正确认识**：重排仅在 FCFS + 前缀缓存、且使用率超过阈值时生效；只作用于队首窗口内的 `WAITING` 且未计算任何 token 的请求，排序后仍占原来的槽位集合，blocked 或部分计算的请求位置不动（`scheduler.py:2948-2956`）。

6. **错误直觉**：FCFS 队列里给请求设置 `priority` 字段也会影响顺序。  
   **正确认识**：`FCFSRequestQueue` 的 `add_request` 只做 `append`，完全不读 `priority`；只有在 `SchedulingPolicy.PRIORITY` 下，堆比较才会用到它。

## 进阶：再往深一层

### 流式输入会话（streaming input）的特殊等待状态

0.35.0 的 `Request` 有一个 `resumable` 概念：同一 `request_id` 可以多次追加输入片段（`StreamingUpdate`，`vllm/v1/request.py:43-62`）。当一轮生成结束而会话还没关闭时，`_handle_stopped_request` 会把状态设为 `WAITING_FOR_STREAMING_REQ` 并递增 `num_waiting_for_streaming_input`（`scheduler.py:2998-3046`）。这类请求虽然不在 `running` 列表里，但仍然占用 ModelRunner 的请求槽位，因此 waiting 准入时的 `num_running` 计算会把它算进去（`scheduler.py:1100-1104`）。它也不参与普通的 running 扫描，直到下一段输入通过 `add_request` 追加进来并重新变成 `WAITING`。如果把这部分漏掉，会误判“为什么 running 为空但新请求进不来”。

### `admission_control.py` 的共享计数如何做到无锁

`SharedAdmissionStats` 通过 `client_addresses["mp_admission_counters"]` 拿到一块共享内存（`vllm/v1/engine/admission_control.py:27-48`）。每个 API server 进程拥有一个 64 字节的 slot（`CACHE_LINE_BYTES = 64`），只写自己的 slot；读方把所有 slot 的第一个 8 字节计数器求和。这样多进程并发更新时不需要加锁，也避免多个进程写同一缓存行导致的伪共享。`OutputProcessor._update_admission_stats` 每次请求添加或移除时调用 `set_num_requests`（`vllm/v1/engine/output_processor.py:961-965`），而 `AsyncLLM.add_request` 在检查 `max_num_queued_reqs` 时读取总计数（`async_llm.py:388-392`）。

### `finish_requests(None, ...)` 的“全清”语义

`finish_requests` 的 `request_ids` 参数允许为 `None`，此时取 `self.requests.keys()`，相当于结束调度器里所有请求（`scheduler.py:3259-3263`）。这个入口用于暂停/关闭等“清空在途请求”的路径；因为第一遍会跳过已经 finished 的请求，重复调用不会对同一请求二次释放块。

## 动手练习

1. 修改 `ml/vllm/code/15_queue_policy.py` 的 `SimRequest.__lt__`，删除 `request_id` 层比较，改成只比较 `(priority, arrival)`，观察两个 priority 与到达时间都相同的请求在堆中的弹出顺序是否稳定；再恢复成源码的四层比较，用不同 `req_id` 的插入顺序验证顺序稳定。
2. 在场景 B 中把 `block_capacity` 从 200 改为 2，重新运行 priority 策略，打印出抢占发生时的 victim 与 `num_computed_tokens` 清零过程；对照 `scheduler.py:933-944` 与 `_preempt_request`（`scheduler.py:1877-1925`），说明为什么 H 仍然可能等到 L 释放块后才能准入。
3. 给 `SimServer` 增加一个 `abort_request` 的 waiting 分支测试：在 R4 还处于 waiting 时 abort 它，确认不会释放不存在（为 0）的块、不会影响 R1-R3 的块计数，并把该行为与 `finish_requests` 第一遍的 `waiting_requests_to_remove` 路径对应起来。

## 本章重点整理

- **生命周期**：`WAITING → RUNNING → FINISHED_*`；`PREEMPTED` 可回到 waiting；三个阻塞等待状态（语法编译、远程 KV、流式输入）不属于普通 waiting。`RequestStatus.is_finished()` 以 `status > PREEMPTED` 判定。
- **两个竞速队列**：FCFS 用 `deque`（O(1)），priority 用堆并按 `(priority, arrival_time, request_id, id)` 全序比较；priority 队列的 `prepend_request` 仍然按堆键重排。
- **四个等待容器**：`waiting`、`kv_holding_waiting`（持块优先排空）、`async_kv_waiting`（异步 KV 加载）、`deferred_waiting`（本步跳过/阻塞记录）。
- **缓存感知准入**：默认关闭（window=0）；仅 FCFS + 前缀缓存且 usage ≥ 0.5 时，在窗口内按命中前缀长度重排普通 WAITING 请求。
- **priority 与抢占**：新请求到达不会抢占 running；仅 KV 分配失败时按策略选 victim（FCFS 取 `running[-1]`，priority 取 `(priority, arrival_time)` 最大者），被抢占者回到 waiting。
- **abort 链路**：取消/断开 → `AsyncLLM.abort` → `OutputProcessor.abort_requests`（展开外部 ID 与并行子请求）→ `EngineCore.abort_requests` → `Scheduler.finish_requests(FINISHED_ABORTED)` → 移出队列 → `_free_request` → `kv_cache_manager.free`。
- **三层上限**：`max_num_seqs`（runner/调度槽位）、`max_num_active_seqs`（准入上限）、`max_num_queued_reqs`/`max_num_queued_tokens`（API 层 503）。

## 自我检核

- [ ] 不看源码，画出请求从 `WAITING` 到 `FINISHED_ABORTED` 的状态路径，并标出三个阻塞等待状态与 `PREEMPTED` 回边。
- [ ] `Request.__lt__` 的四级比较键是什么？为什么最后还要用 `id(self)` 兜底？
- [ ] `FCFSRequestQueue.prepend_request` 与 `PriorityRequestQueue.prepend_request` 在被抢占请求恢复时分别产生什么效果？
- [ ] 哪些条件下 `_reorder_waiting_by_cached_prefix` 会直接返回而不做任何重排？它在窗口内最多移动哪些请求？
- [ ] 客户端断开连接后，abort 信号经过哪四个层次？KV block 在什么情况下会被延迟释放？
- [ ] 一个请求处于 `WAITING_FOR_STREAMING_REQ` 时，为什么新请求的准入计数里仍然会算上它？请指出对应的源码行。
- [ ] `max_num_seqs`、`max_num_active_seqs`、`max_num_queued_reqs` 分别由哪个进程、哪段代码检查？
- [ ] 为什么 priority 策略下高优先级请求到达不会立刻挤掉低优先级 running 请求？触发抢占的唯一条件是什么？

## 延伸阅读

1. **vLLM v0.35.0 架构总览 — Scheduler 与 Scheduling Policies**  
   读哪里：<https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/arch_overview.md>（Scheduler / Scheduling Policies / Preemption 小节）。学什么：官方对 FCFS 与 priority 准入、抢占 victim 与回收路径的概括，可与本章源码行号对照。前提：先读 [Ch 12 — 连续批处理与 iteration 级调度](./12-continuous-batching.md)。

2. **vLLM v0.35.0 用户指南 — V1 调度策略**  
   读哪里：<https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/v1_guide.md>。学什么：`--scheduling-policy` 的对外语义与历史背景；了解 V1 统一 token budget 如何把队列策略与 prefill/decode 合在一处。前提：知道 `LLM`/`vllm serve` 的基本用法。

3. **vllm v0.35.0 源码 — `request_queue.py`**  
   读哪里：<https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/request_queue.py>。学什么：FCFS、Priority、Tallied 三种队列接口与实现细节，重点看 `prepend_requests` 的顺序语义与 `__iter__` 的拷贝行为。前提：读过本章「队列实现」并理解 Python `heapq`。

4. **vLLM 自动前缀缓存文档（v0.35.0）**  
   读哪里：<https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/automatic_prefix_caching.md>。学什么：前缀缓存命中如何产生、为什么缓存利用率会驱动缓存感知准入；配合 `cache_aware_admission_threshold` 理解重排的动机。前提：先读 [Ch 08 — 自动前缀缓存](./08-prefix-caching.md)。

5. **vLLM V1: A Major Upgrade to vLLM's Core Architecture（2025-01-27）**  
   读哪里：<https://blog.vllm.ai/2025/01/27/v1-alpha-release.html>。学什么：V1 调度器重写的设计动机，包括统一 token budget、FCFS/priority 与抢占的早期讨论。前提：把博客当历史背景，具体行为以 v0.35.0 源码为准。

→ [Ch 16 — 投机解码](./16-speculative-decoding.md)
