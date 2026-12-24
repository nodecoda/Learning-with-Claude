# Ch 14 — 抢占与恢复

> **目标**：理解 V1 的抢占（preemption）为什么是重算（recompute）式而不是 V0 的换出/换入（swap-out/swap-in）；能沿着 `allocate_slots` 失败 → 选 victim → `_preempt_request` → `waiting.prepend_request` → 下一轮重新准入的路径读源码；说清 `RequestStatus.PREEMPTED` 的状态语义、`num_preemptions` 指标从请求字段到 Prometheus 的传递；用容量受限的模拟量化抢占代价与缓解手段。
> **环境**：vLLM 0.35.0（V1 引擎，源码 commit `4cc0dd4`）；本机 Python 3.14.4。模拟脚本 `ml/vllm/code/14_preempt_sim.py` 是纯 Python，不需要加载模型或启动 `EngineCore`。文中的输出都在本机以 `.scratch/vllm-env/bin/python` 实际运行得到；数值是教学模拟里的 token/步数，不是 GPU 实测耗时。源码行号对照 `.scratch/vllm-src-v0.35.0/`。

## 为什么需要这个？

[Ch 13 — V1 Scheduler 源码精读](./13-v1-scheduler-source.md) 讲到 `schedule()` 的 running 循环里，`allocate_slots` 失败时会进入一个循环：选 victim、调用 `_preempt_request`、再重试分配（`vllm/v1/core/sched/scheduler.py:918-1001`）。当时把它留成了黑盒。这个黑盒回答的是推理服务里一个不可回避的问题：

**KV 缓存池的块数是有限的。当 running 请求继续 decode、每个 step 都要为新 token 补块，而池子已经满了，调度器该怎么办？**

可选方案只有三类：

1. 停止接收新请求，让现有请求慢慢跑完（不抢占）；
2. 把某个 running 请求的 KV 块搬走，腾出空间（V0 的 swap 思路）；
3. 丢弃某个 running 请求的 KV 块，之后从零重算（V1 的 recompute 思路）。

V1 选择了第 3 类。它带来一个鲜明后果：**一个请求的「已计算 token 数」可以被清零重来**，所以 `num_computed_tokens` 在生命周期里不是单调递增的。第一次读 V1 代码的人常在这里困惑：为什么 `PP=1` 没有异步调度时这个计数器也会下降？抢占就是主要原因之一（另一个是投机解码拒绝）。

本章的路线：

- 触发：什么条件下会抢占，victim 怎么选；
- 动作：`_preempt_request`（`:1877`）里哪些状态被改、哪些资源被释放、为什么放回 waiting 队首；
- 状态机：`RequestStatus`（`vllm/v1/request.py:427`）中 `PREEMPTED` 位置的含义；
- 证据：源码里确认 V1 没有 V0 的 swap 路径；
- 观测：`num_preemptions` 与 `vllm:num_preemptions` 等指标；
- 代价与缓解：重算多少、为什么发生、怎样减少；
- 实验：8 个 KV 块、4 token/块、3 个请求下观察一次抢占与恢复的全过程。

如果对块池的分配/释放还不熟，先回看 [Ch 07 — 块池与引用计数（待补）](./07-block-pool-and-refcount.md)；如果对 KV 容量如何由显存推导还不熟，回看 [Ch 11 — KV 容量规划（待补）](./11-kv-capacity-planning.md) 与 [Ch 06 — 分页内存模型](./06-paged-memory-model.md)。

## 先建立直觉

想象一个只能装 8 个块的 KV 池，每个块装 4 个 token。三个请求 A、B、C 同时推进，每个 step 的 token budget 是 8。某一时刻池子满了，而 A 还想再要 1 个块：

```
KV 池（8 块，每块 4 token）：
  step 5: [A A A][B B B][C C]     已用 8/8（A 3 块=12 token，B 3 块=10，C 2 块=8）
  step 6:
    A 需要第 4 块 → allocate_slots 返回 None
    FCFS victim = running[-1] = C（最近准入、已算工作最少）
    ├─ C 的 2 个块被释放 → 池子 6/8
    ├─ C.status = PREEMPTED，C.num_computed_tokens = 0
    └─ C 被放到 waiting 队首（它的 prompt 与已生成输出仍在）
    A 重试分配成功 → 池子 7/8；A 完成并退出，释放 4 块
  step 7:
    C 从 waiting 被重新准入，从 prompt + 已生成输出共 9 个 token 开始重算
```

把「抢占」和「恢复」连起来看：

```
              ┌────────────────── RUNNING ──────────────────┐
              │ 请求 A：持续 decode                           │
              │ 请求 B：持续 decode                           │
              │ 请求 C：decode 到一半                          │
              └──────────────────┬──────────────────────────┘
                                 │ allocate_slots 失败，C 被选为 victim
                                 ▼
   C.status = PREEMPTED, num_computed_tokens = 0, KV 块全部释放
   C 在 waiting 队首，prompt_token_ids 与 output_token_ids 原样保留
                                 │ 下一 step（或更晚）被重新准入
                                 ▼
   C 在 RUNNING 重新算 prompt + 已生成输出（这里 6 + 3 = 9 个 token）
   重算完成后继续 decode，直到达到 max_tokens
```

记忆要点：**抢占不是取消请求，也不是把 KV 搬到 CPU；它把请求的「计算进度」归零，但保留请求身份与已生成的 token 文本**。恢复时，调度器把 C 当成新请求重新发完整数据（`NewRequestData`，`vllm/v1/core/sched/output.py:43-138`），worker 重新为它建立状态；模型看到的输入是 prompt + 已经生成的 3 个输出，于是重新产出 KV cache 并继续下一 token。

## 触发条件：allocate_slots 失败之后发生什么

抢占只在 `schedule()` 的 **running 循环**里发生。waiting 循环分配失败时直接 `break`（`scheduler.py:1540-1547`），不会抢占——[Ch 13 — V1 Scheduler 源码精读](./13-v1-scheduler-source.md) 已解释这个不对称：新人尚未占用池子，没有「占用既得利益」可回收。running 循环里的 `while True`（`scheduler.py:918-1001`）才是抢占入口：

```python
# vllm/v1/core/sched/scheduler.py:918-1001（源码摘录，省略 encoder/LoRA 细节）
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                    )
                    if new_blocks is not None:
                        break
                    if (
                        self.connector is not None
                        and self.connector.has_pending_block_frees()
                    ):
                        break
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                    else:
                        preempted_req = self.running[-1]
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break
                    if self.policy == SchedulingPolicy.PRIORITY:
                        # 若 victim 本步已经排过，撤销其调度并归还预算
                        ...
                    else:
                        preempted_req = self.running.pop()
                    self._preempt_request(
                        preempted_req,
                        scheduled_timestamp,
                        drop_stale_output=self.requires_kv_delivery,
                    )
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        break
```

拆开看五个关键决策：

### 1. 为什么分配会失败

`allocate_slots`（`vllm/v1/core/sched/scheduler.py:920-924`）尝试为请求的 `num_new_tokens` 及 lookahead/encoder 预留分配块；失败通常意味着 KV 池空闲块不足，也可能来自保留块或其他约束。源码先检查 `connector.has_pending_block_frees()`（`:930-934`）：若 KV connector 有刚释放、尚未归还池子的块，等它们比抢走另一个请求的块更划算，于是 `break`。

### 2. victim 怎么选

| 策略 | victim 选择 | 含义 |
| --- | --- | --- |
| FCFS | `preempted_req = self.running[-1]`（`:943-944`） | 抢占**最近准入**的请求。它通常已算 token 最少，重算代价最小，且保护了更早到达的请求 |
| priority | `max(self.running, key=lambda r: (r.priority, r.arrival_time))`（`:938-942`） | 选择 `priority` 数值最大的请求（priority 队列中**数值小者优先**，见 `vllm/v1/core/sched/request_queue.py:132-139` 与 `Request.__lt__`，`vllm/v1/request.py:414-424`）；同优先级时选 `arrival_time` 最大的（最新到达） |

FCFS 选择 `running[-1]` 还有一个实现上的便利：列表尾部 `pop()` 是 O(1)，且不会打乱前面请求的 `req_index`。

### 3. 为什么还要检查 `_request_blocks_can_be_freed`

```python
# vllm/v1/core/sched/scheduler.py:3362-3367（源码摘录）
    def _request_blocks_can_be_freed(self, request: Request) -> bool:
        # We must defer freeing blocks if an async kv connector may
        # write to them immediately (not ordered with GPU stream).
        return not self.defer_block_free or (
            request.last_sched_seq <= self.processed_step_seq
        )
```

开启延迟块释放（如异步 KV connector、流水线并行）时，一个请求上一 step 调度出去的 KV 写可能还在 GPU 队列里没有完成；此时立刻把块收回并重新分配给 A，会让 A 的写与旧请求的写在设备上竞争同一块内存。`last_sched_seq <= processed_step_seq` 保证该请求最近一次调度的步骤已经执行完，块可以安全回收。不满足条件就 `break`，宁可本步不调度 A，也不冒数据竞争风险。

### 4. priority 策略多做了什么

priority victim 可能在本步前面已经被调度过（因为它不一定是 `running[-1]`）。源码（`:950-989`）会：

- 从 `self.running` 的 `victim_index` 删除它，若 `victim_index < req_index` 则 `req_index -= 1`；从 `scheduled_running_reqs` 移除它；
- 从 `num_scheduled_tokens`、`req_to_new_blocks`、`scheduled_spec_decode_tokens` 删除相应项，把本步已分配的 token 预算加回 `token_budget`、`input_budget`（后者加回 `restored + draft_slots`）；若它有已调度的 encoder 输入，回滚 encoder 预算与计数。

FCFS 分支更简单：`preempted_req = self.running.pop()`（`:990-991`），victim 一定是当前或更靠后的请求，之前已记账的请求不受影响。

### 5. 自抢占与收尾

抢占后 `preempted_reqs.append(preempted_req)`。若 `preempted_req == request`（`:999-1001`），说明当前请求自己成了最低优先级 victim，已被放回 waiting，本步无法再调度它，直接 `break`。若 `new_blocks` 仍为 `None`（`:1003-1015`），priority 策略下若当前请求状态已是 `PREEMPTED`，源码 `continue` 去看后面更高优先级的 running 请求；否则 `break`。只要本步有抢占，后面的 waiting 循环就被 `if not preempted_reqs` 整体跳过（`:1073`）。

## 底层机制：_preempt_request 与恢复路径

`_preempt_request` 定义在 `vllm/v1/core/sched/scheduler.py:1877`，是抢占动作的唯一实现。它的 docstring（`:1880-1889`）先声明了一条调用约定：**调用方必须已经把请求从 running 队列中弹出**，本函数只负责状态与资源。

| 源码行 | 动作 | 解释 |
| --- | --- | --- |
| `:1890-1892` | `assert request.status == RUNNING` | 只允许抢占正在运行的请求；已完成的请求不该出现在 running |
| `:1893-1894` | `aux_output_connector.request_finished(request)` | 若配置了辅助输出 connector，通知它请求被中止/抢占 |
| `:1895` | `self._free_request_blocks(request)` | 释放该请求持有的 KV 块（`_free_request_blocks`，`:3369-3378`） |
| `:1896-1898` | 释放 encoder cache、待处理 encoder 输入、`_inflight_prefills` | 多模态与 prefill lookahead 相关状态一并清理 |
| `:1899` | `request.status = RequestStatus.PREEMPTED` | 标记为「被抢占」，不是完成状态 |
| `:1900` | `request.num_computed_tokens = 0` | **进度归零**；这是 recompute 式抢占的核心 |
| `:1901-1902` | `request.spec_token_ids = []` | 丢弃投机解码草稿，恢复后重新生成 |
| `:1903-1915` | 处理异步调度的陈旧输出：`drop_stale_output`、`num_stale_output_tokens = num_in_flight_tokens`、清零 `num_output_placeholders` | 在途步骤的输出可能晚点返回；要么投递并忽略其对重置计数器的影响，要么丢弃；详见「进阶」 |
| `:1916` | `request.num_preemptions += 1` | 请求级抢占计数加 1 |
| `:1917-1919` | 若 `collect_stats`：`self._num_preempted_reqs += 1`，`request.record_event(PREEMPTED, timestamp)` | 调度器统计与事件记录 |
| `:1922` | `self.waiting.prepend_request(request)` | 放回 waiting，FCFS 插到队首，priority 按堆序重新插入 |
| `:1923` | `self.reset_preempted_req_ids.add(request.request_id)` | 让下一次 `SchedulerOutput.preempted_req_ids` 带上它 |

### 释放块意味着什么

`_free_request_blocks(request)`（`:3369-3378`）：

```python
# vllm/v1/core/sched/scheduler.py:3369-3378（源码摘录）
    def _free_request_blocks(self, request: Request):
        """Free the request's KV blocks, deferring the return to the block
        pool when an in-flight GPU step may still write them.
        """
        if self._request_blocks_can_be_freed(request):
            self.kv_cache_manager.free(request)
            return
        blocks = self.kv_cache_manager.pop_blocks_for_free(request)
        if blocks:
            self.deferred_frees.append((self.sched_step_seq, blocks))
```

- 若可以立即回收（普通同步调度下成立），直接 `kv_cache_manager.free(request)` 把块归还块池。注意开启前缀缓存（prefix caching，默认 `True`，`vllm/config/cache.py:271`）时，`free` 的具体行为由 KV cache manager 决定：完整块可能进入前缀缓存而不是立刻清空数据，从而让恢复请求有机会重新命中（是否命中取决于块是否仍被保留与是否已被驱逐）。
- 若块仍被在途 GPU step 写入，先把块从请求账本里弹出、放进 `deferred_frees`，由 `update_from_output()` 在确认 GPU 写完成后 `_drain_deferred_frees()`（`:2423-2428`）。因此「抢占释放块」在这些场景下是**逻辑释放立即、物理归还延迟**。

### 什么保留、什么丢弃

`_preempt_request` 之后，请求对象仍在 `self.requests` 字典里，下列内容保留：`request_id`、`client_index`、`sampling_params`、`max_tokens`/`stop` 配置、`prompt_token_ids`、已生成的 `output_token_ids`（所以恢复时 `num_tokens` 包含输出）、`arrival_time`、`priority`、`num_preemptions`。

被清理或重置的：KV 块、encoder cache 条目、预取/在途 prefill 状态、`num_computed_tokens`、`spec_token_ids`、输出占位（异步调度），以及在途输出的陈旧标记（按 `drop_stale_output` 处理）。

### 恢复路径：为什么恢复像新请求

被抢占请求在 waiting 中保持 `status = PREEMPTED`。等到 `schedule()` 的 waiting 循环（`:1072-1697`）愿意准入它：

1. 状态校验允许 `WAITING` 或 `PREEMPTED`（`:1639-1645`）；
2. 差额用 `request.num_tokens - num_computed_tokens`（`:1380`）。此时 `num_computed_tokens = 0`，`num_tokens = prompt_len + len(output_token_ids)`，所以恢复请求会从 prompt **加上已生成的输出** 一起重算；
3. 它被放进 `scheduled_new_reqs`（`:1646`），因为 worker 侧的请求缓存已在抢占时丢失/失效，必须重发完整数据；
4. `NewRequestData.prefill_token_ids` 的注释（`output.py:52-53`）明确说明：「所有需要 prefill 的 token：prompt，加上恢复时已经生成的输出」；
5. 恢复后若 `num_new_tokens` 小于恢复总量（chunked prefill），它会像普通长 prompt 一样被切成多个 chunk，直到 `num_computed_tokens` 追平 `num_tokens`，模型才重新采样输出 token。

因为 `PREEMPTED` 不是完成状态，请求的 `arrival_time` 不变，所以对外看到的端到端延迟会把重算时间算进去；`RequestStatus` 的 `is_finished` 也不会把它误判为结束（`request.py:449-450`）。

## RequestStatus 状态机与恢复语义

`RequestStatus`（`vllm/v1/request.py:427-454`）中与抢占相关的状态顺序：

```
WAITING → RUNNING → PREEMPTED → (waiting 中排队) → RUNNING → FINISHED_*
            │                        │
            └──── abort/停止 ────────┴──→ FINISHED_ABORTED / FINISHED_STOPPED / ...
```

注意两个细节：

- `PREEMPTED` 的值是 6，`is_finished` 判断为 `status > PREEMPTED`（`:449-450`），所以 `PREEMPTED` 仍属「未完成」，可以留在队列中等待恢复；`FINISHED_*` 才真正结束。
- 被抢占的请求如果此时被用户 abort，它需要从 waiting 队列中移除；这由 `update_from_output()` 的 `stopped_preempted_reqs` 分支处理（`scheduler.py:2727-2729`），同时从 `waiting`、`kv_holding_waiting`、`async_kv_waiting`、`deferred_waiting` 清理，保证不会再次准入一个已取消的请求。

从 `Request` 字段角度再看一次恢复时的账本：

| 时刻 | `status` | `num_computed_tokens` | `num_tokens`（prompt + outputs） | KV 块 |
| --- | --- | --- | --- | --- |
| 抢占前（模拟 C 在 step 5 后） | `RUNNING` | 8 | 9（prompt 6 + 3 个输出） | 2 块（8 token） |
| 抢占动作后 | `PREEMPTED` | 0 | 9 | 0 |
| 恢复 step 7（chunk） | `RUNNING` | 7 | 9 | 2 块（覆盖 7 token） |
| 恢复 step 8（补齐） | `RUNNING` | 9 → 采样第 4 个输出 → `FINISHED_LENGTH_CAPPED` | 9 → 10 | 释放 |

这就是为什么「恢复时算 9 个 token」不等于「9 个 token 都白算了」：其中 8 个是重算之前已经算过的（prompt 6 + 前两个 decode 输入），第 9 个是之前已采样但还没作为输入计算过的第 3 个输出 token；它本来下一步就要算。真正浪费的是被丢弃的 8 个已计算 token。

## 为什么 V1 没有 V0 的 swap

V0 的抢占有两种模式：`RECOMPUTE` 与 `SWAP`。`SWAP` 模式下，被抢占请求的 KV 块被复制到 CPU 内存（swap-out），等需要恢复时再从 CPU 复制回 GPU（swap-in），从而避免重算 prefill。V1 把这条路径移除了：

1. **文档直接说明**：`docs/configuration/optimization.md:85` 写明「In vLLM V1, the default preemption mode is `RECOMPUTE` rather than `SWAP`, as recomputation has lower overhead in the V1 architecture.」`docs/usage/v1_guide.md` 的已移除功能表列出「GPU <> CPU KV Cache Swapping | Removed」。
2. **旧指标被移除**：`docs/design/metrics.md:521-531` 说明 `vllm:num_requests_swapped` 与 `vllm:cpu_cache_usage_perc` 属于已不再适用于 V1 的 swapped 模式，「The `--swap-space` flag has been removed as this feature is no longer used in V1.」同一节解释历史原因：`SWAP` 主要服务于 V0 `SequenceGroup` 下的 beam search 等分支场景；后来前缀缓存（prefix caching）成为更优选择——块可以按需驱逐、被驱逐的 prompt 部分再重算；V1 移除了 `SequenceGroup` 与 beam search 核心支持。
3. **源码确认**：在 v0.35.0 源码里对 `vllm/v1/core/` 搜索换出/换入入口，没有 V0 的 `swap_out` / `swap_in` / `swap_space`：

```text
$ grep -rn "swap_out\|swap_in\|swap_space\|swap_blocks" vllm/v1/core/
（无输出）
```

需要区分一个容易混淆的地方：在更大的 `vllm/v1/` 目录里搜索 `swap` 会命中 `vllm/v1/kv_offload/` 下的 `swap_blocks_triton.py`、`swap_blocks_batch` 等符号。这是 **KV offloading connector**（把 KV 块卸载到 CPU/远端存储）的块搬运实现，不是 V0 调度器意义上的 `swap_out`/`swap_in` 抢占路径；`vllm/v1/core/sched/` 与 `vllm/v1/kv_cache_manager` 中没有 swap 模式分支。`vllm/v1/core/sched/scheduler.py` 的抢占函数只有 `_preempt_request` 一条路径。

V1 去掉 swap 的取舍：`SWAP` 需要额外的 CPU 内存、固定缓冲、PCIe/设备拷贝与更复杂的块生命周期（块在 CPU 与 GPU 之间往返时仍要处理共享、驱逐、异步完成）；`RECOMPUTE` 仅需「释放块 + 清零进度」，调度器与 worker 的协议已由 `SchedulerOutput` 的 new/cached 差分支持。代价是长上下文请求被抢占后重算成本高，这一点由前缀缓存、容量规划与抢占策略缓解。V1 的实现也体现在模型运行器文档里：`docs/design/model_runner_v2.md:33-38` 写道「Treat preemption as completion. On resume, re-add request data as fresh state.」——从 worker 视角，抢占就是该请求的完成/销毁，恢复时重新初始化。

## num_preemptions：从请求字段到指标

抢占是少数既有请求级计数器、又有全局计数器的调度事件，二者不要混淆：

| 层级 | 字段 / 指标 | 位置 | 语义 |
| --- | --- | --- | --- |
| 请求对象 | `Request.num_preemptions` | `vllm/v1/request.py:231` | 该请求累计被抢占次数；`_preempt_request` 里 `+= 1`（`scheduler.py:1916`） |
| 调度器 | `Scheduler._num_preempted_reqs` | `scheduler.py:281` | 自上次 `make_stats()` 以来的抢占**事件数**；`:1918` 累加，`make_stats()` 在 `:3598` 读出并清零 |
| 调度器统计 | `SchedulerStats.num_preempted_reqs` | `vllm/v1/metrics/stats.py:236` | `make_stats()` 输出的本统计区间抢占数（`:3598`、`:3606`） |
| 引擎日志 | `self.num_preemptions`（`LoggingStatLogger`） | `vllm/v1/metrics/loggers.py:157` | 日志统计器累计值；`:238` 把 `scheduler_stats.num_preempted_reqs` 加上；`:322-324` 当值 > 0 时输出 `Preemptions: %d` |
| Prometheus | `vllm:num_preemptions` | `loggers.py:752-759` | 引擎级累计抢占事件计数器（counter） |
| 请求状态统计 | `RequestStateStats.num_preemptions` | `stats.py:275` | 在收到 `PREEMPTED` 事件时 `+= 1`（`stats.py:610`） |
| 完成请求统计 | `FinishedRequestStats.num_preemptions` | `stats.py:307` | 请求完成时复制请求级计数（`stats.py:651`） |
| Prometheus 直方图 | `vllm:request_num_preemptions` | 定义 `loggers.py:1024-1031`，观测 `:1322-1323` | 以完成请求为单位，观察每个请求被抢占过几次 |

两个容易犯的错：

- **把 `SchedulerStats.num_preempted_reqs` 当成累计值**：它是「自上次统计以来」的增量（`make_stats()` 读取后把 `_num_preempted_reqs` 重置为 0，`:3598`），而 `LoggingStatLogger` 与 Prometheus counter 在做累计。写监控报警时看清用的是哪一个。
- **把 `num_preemptions` 事件数当成受影响请求数**：同一个请求可能被抢占多次；`Request.num_preemptions` 与 `vllm:request_num_preemptions` 才能区分「1 个请求被抢占 3 次」和「3 个请求各被抢占 1 次」。

`docs/design/metrics.md:231-243` 还说明了抢占如何影响延迟区间统计：decode 期间发生抢占时，由于已生成的 token 会复用，统计上把抢占计入 inter-token、decode 与 inference 区间；prefill 期间发生抢占时，计入 time-to-first-token 与 prefill 区间。换句话说，延迟看板上的尖峰可能来自抢占后的重算，而不是模型突然变慢。

> **文档差异提示**：`docs/configuration/optimization.md:68-73` 仍保留了一段 V0 风格的示例日志（`Sequence group 0 is preempted by PreemptionMode.RECOMPUTE ... scheduler.py:1057`）。V1 没有 `SequenceGroup`，源码里也没有这条日志文本；V1 的对应观测是 `Preemptions: %d` 日志（`loggers.py:322-324`）与 `vllm:num_preemptions`、`vllm:request_num_preemptions` 指标。读文档时不要把这段 V0 示例当成 V1 的实际输出。

## 代价与缓解

### 代价：重算多少

设请求在抢占时已有 `P` 个 prompt token、`G` 个已生成输出 token，已计算 `C` 个 token：

- 被立即丢弃的计算量是 `C`（对应模拟里的 `lost_computed_tokens`）；
- 恢复时要重新计算的 token 数是 `P + G`（`request.num_tokens`；对应模拟里的 `recompute_tokens`）；
- 其中有 `C` 个是重复劳动，`P + G - C` 个是本来就还要算的（可能是已采样但尚未作为输入计算的输出 token，或抢占时尚未覆盖的 prompt 位置）；
- 若恢复时前缀缓存仍保留了该请求 prompt 的前缀块，则 `P` 的一部分可能直接命中缓存而不必重算——这取决于块是否已被驱逐、命中长度与前缀缓存容量（[Ch 08 — 前缀缓存（待补）](./08-prefix-caching.md)）。

重算的后果：

1. **额外 prefill 计算**：抢占一次会多花约 `C` 个 token 的前向计算；并发高、抢占频繁时，这部分算力抢占本可用于推进其他请求，降低有效吞吐。
2. **延迟尖峰**：被抢占请求的 TTFT/ITL 被拉长；如果它在等待队列里排很久才恢复，端到端延迟进一步增加。文档 `docs/design/metrics.md:231-243` 的区间口径已把这类影响计入。
3. **抖动（thrashing）**：若 KV 池不足以容纳实际并发，一个请求恢复后可能再次触发抢占，反复释放与重算。每次抢占都会推进 `num_preemptions` 并浪费计算；这时需要调容量或并发，而不是继续加负载。

### 缓解：按优先级排序的检查清单

官方文档 `docs/configuration/optimization.md:76-85` 给的建议，结合 V1 源码结构：

| 手段 | 作用 | 代价 / 注意 |
| --- | --- | --- |
| 保持或提高 `gpu_memory_utilization` | 给 KV cache 更多显存。文档说明：extensible KV cache 默认（CUDA/ROCm）为 1.0，调低会把显存从 KV cache 拿走；其他平台默认 0.92 | 过高可能挤压其他进程或 CUDA graph 等运行时内存；先确认模型权重与激活占用 |
| 降低 `max_num_seqs` 或 `max_num_batched_tokens` | 减少每 step 并发请求数或 token 需求，从而降低并行 KV 占用 | 吞吐下降、TTFT 可能变长；不要为了「更多预算」反向调高 `max_num_batched_tokens` 来治抢占——它增加每步要分配的 KV，而不是增加池子 |
| 提高 `tensor_parallel_size` | 权重切分到多卡，每卡留出更多显存给 KV cache | 跨卡同步开销；需要多卡 |
| 提高 `pipeline_parallel_size` | 层切分到多卡，减少每卡权重占用，间接增加 KV 空间 | 引入流水线延迟与气泡；文档提示有 latency penalty |
| 降低 `max_model_len` | 限制单请求最大上下文，降低最坏情况块需求、允许更高并发 | 会拒绝或截断更长请求；必须不低于业务实际最大长度；关闭 chunked prefill 时还受 `max_num_batched_tokens >= max_model_len` 校验（`vllm/config/scheduler.py:401-413`） |
| 使用前缀缓存（默认开启） | 恢复请求的 prompt 前缀可重新命中缓存，减少重算；共享前缀的并发请求也能复用块 | 缓存容量有限，块会被驱逐；共享块需要块哈希命中；`vllm/config/cache.py:271` 默认 `True` |
| 观测与告警 `num_preemptions` | 用 `Preemptions: %d` 日志、`vllm:num_preemptions` 与 `vllm:request_num_preemptions` 定位抢占频率与受影响请求 | 指标有区间/累计两种口径，见上一节 |

还有一个代码层的缓解点：[Ch 12 — 连续批处理与 iteration 级调度](./12-continuous-batching.md) 提到的 `max_num_batched_tokens` 调小可以让长 prefill 分更多 chunk，单个 step 的 KV 增量更平缓；但这不增加 KV 总量。真正决定能否容纳并发的是「KV 池块数 × 每块 token 数」与请求实际占用（[Ch 11 — KV 容量规划（待补）](./11-kv-capacity-planning.md)）。把 `max_num_seqs` 从默认 128 降到与 KV 容量匹配的水平，往往是最直接的手段。

## 代码：容量受限时的抢占与恢复

模拟脚本：`ml/vllm/code/14_preempt_sim.py`。它复刻了 FCFS 策略、chunked prefill、固定 KV block 池、`allocate_slots` 失败 → `running[-1]` victim → `_preempt_request` → waiting 队首 → 下一轮恢复的主干。运行：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/14_preempt_sim.py
```

正常路径输出（`num_blocks=8, block_size=4, budget=8`；A(8,6)、B(8,6)、C(6,4)）：

```text
=== 正常路径：num_blocks=8, block_size=4, token budget=8 ===
  step 1: new=['A'] cached=[] num_scheduled={'A': 8} total=8/8 blocks=2/8 preempted=[]
    after_schedule: A:8/8
    update_from_output: sampled={'A': 2000} finished=[] freed=[] waiting=['B', 'C'] running=['A']
  step 2: new=['B'] cached=['A'] num_scheduled={'A': 1, 'B': 7} total=8/8 blocks=5/8 preempted=[]
    after_schedule: A:9/9, B:7/8(chunk)
    update_from_output: sampled={'A': 2001} finished=[] freed=[] waiting=['C'] running=['A', 'B']
  step 3: new=['C'] cached=['A', 'B'] num_scheduled={'A': 1, 'B': 1, 'C': 6} total=8/8 blocks=7/8 preempted=[]
    after_schedule: A:10/10, B:8/8, C:6/6
    update_from_output: sampled={'A': 2002, 'B': 2100, 'C': 2200} finished=[] freed=[] waiting=[] running=['A', 'B', 'C']
  step 4: new=[] cached=['A', 'B', 'C'] num_scheduled={'A': 1, 'B': 1, 'C': 1} total=3/8 blocks=8/8 preempted=[]
    after_schedule: A:11/11, B:9/9, C:7/7
    update_from_output: sampled={'A': 2003, 'B': 2101, 'C': 2201} finished=[] freed=[] waiting=[] running=['A', 'B', 'C']
  step 5: new=[] cached=['A', 'B', 'C'] num_scheduled={'A': 1, 'B': 1, 'C': 1} total=3/8 blocks=8/8 preempted=[]
    after_schedule: A:12/12, B:10/10, C:8/8
    update_from_output: sampled={'A': 2004, 'B': 2102, 'C': 2202} finished=[] freed=[] waiting=[] running=['A', 'B', 'C']
  step 6: new=[] cached=['A', 'B'] num_scheduled={'A': 1, 'B': 1} total=2/8 blocks=7/8 preempted=['C']
    after_schedule: A:13/13, B:11/11
    update_from_output: sampled={'A': 2005, 'B': 2103} finished=['A'] freed=['A'] waiting=['C'] running=['B']
  step 7: new=['C'] cached=['B'] num_scheduled={'B': 1, 'C': 7} total=8/8 blocks=5/8 preempted=[]
    after_schedule: B:12/12, C:7/9(chunk)
    update_from_output: sampled={'B': 2104} finished=[] freed=[] waiting=[] running=['B', 'C']
  step 8: new=[] cached=['B', 'C'] num_scheduled={'B': 1, 'C': 2} total=3/8 blocks=7/8 preempted=[]
    after_schedule: B:13/13, C:9/9
    update_from_output: sampled={'B': 2105, 'C': 2203} finished=['B', 'C'] freed=['B', 'C'] waiting=[] running=[]
最终状态:
  A: prompt=8 outputs=[2000, 2001, 2002, 2003, 2004, 2005] status=FINISHED_LENGTH_CAPPED preemptions=0 lost_computed=0 recompute_tokens=0 scheduled_tokens=13 finish_step=6
  B: prompt=8 outputs=[2100, 2101, 2102, 2103, 2104, 2105] status=FINISHED_LENGTH_CAPPED preemptions=0 lost_computed=0 recompute_tokens=0 scheduled_tokens=13 finish_step=8
  C: prompt=6 outputs=[2200, 2201, 2202, 2203] status=FINISHED_LENGTH_CAPPED preemptions=1 lost_computed=8 recompute_tokens=9 scheduled_tokens=17 finish_step=8
汇总: steps=8, preemptions=1, useful_tokens=35, scheduled_tokens=43, recompute_waste=8 (22.9% 额外计算)
  useful token 推导: A(8+6-1) + B(8+6-1) + C(6+4-1) = 35
```

### step 1-5：三个请求占满 8 个块

- 每块 4 token，占用块数 = `ceil(num_computed_tokens / 4)`（`block_size=4`，脚本里 `KVBlockPool.blocks_for`）。
- step 1：A 的 prompt 8 个 token，占 2 块；采样 2000。step 2：A decode 1 个（computed 9，3 块），B 准入并只分到 7 个 chunk（computed 7，2 块），合计 5/8；B 未完成 prefill 不采样。step 3：A 1、B 1（补到 8/8 并采样 2100）、C 准入得 6（2 块，采样 2200）；合计 7/8。
- step 4-5：三者各 1 个 token，块数 3+3+2=8/8；每步总调度量只有 3/8，说明「块池满」不等于「token budget 满」——池子先成了瓶颈。
- step 5 结束时：A computed 12、B computed 10、C computed 8；C 的 `num_tokens=9`（prompt 6 + 3 个输出 token）。

### step 6：A 要第 4 块，FCFS 选 C 为 victim

- A 需要把 computed 从 12 推进到 13，占用 `ceil(13/4)=4` 块，比原来多 1 块；池子 8/8，`allocate_slots` 返回 `None`。
- FCFS victim = `running[-1]` = C。C 已占 2 块，被抢占后立即归还，块池降到 6/8。
- `_preempt_request` 记录：`lost_computed=8`（C 抢占前 computed 值），`recompute_tokens=9`（C 的 `num_tokens`），`preemptions=1`；`status=PREEMPTED`，`num_computed_tokens=0`；C 放回 waiting 队首（原本为空，现在 `waiting=['C']`）。
- 重试 A 分配成功（4 块）；A 采样 2005 达到第 6 个输出，`finished=['A']`，随即释放 4 块。
- 注意 step 6 的 `new=[]`：虽然 C 在 waiting 中，但本步发生过抢占，waiting 循环被跳过（`scheduler.py:1073`）。C 的恢复推迟到 step 7。

### step 7-8：C 重新准入并从 0 重算 9 个 token

- step 7：B 先得 1 个 token（computed 12，采样 2104）；预算剩 7，C 作为 `scheduled_new_reqs` 重新准入。C 差额 = `num_tokens(9) - num_computed_tokens(0) = 9`，预算只够 7，所以 chunk 为 7，computed 7/9，不采样；块数 `ceil(7/4)=2`，总块数 3+2=5/8。
- step 8：B 得 1（computed 13，采样 2105，达到第 6 个输出，完成）；C 得 2（computed 9，采样 2203，达到第 4 个输出，完成）。B、C 释放全部块。
- C 的账本：`scheduled_tokens = 8（抢占前：step3 的 6 + step4 的 1 + step5 的 1）+ 9（恢复后：step7 的 7 + step8 的 2）= 17`。C 的有用计算量是 `prompt 6 + max_tokens 4 - 1 = 9`，多出的 8 正是 `lost_computed`。
- `useful_tokens = 13(A) + 13(B) + 9(C) = 35`；`scheduled_tokens = 43`；`recompute_waste = 43 - 35 = 8`；相对有用计算量 `8 / 35 = 22.9%`。

这里 `lost_computed_tokens`、`recompute_tokens`、`recompute_waste` 是模拟脚本为了讲授代价而加的教学字段，不是 vLLM `Request` 的字段；vLLM 真实请求只有 `num_preemptions`（以及全局/请求级指标）。

### 对比实验：改 KV 池大小与 token budget

脚本同一组请求下的对比（真实输出）：

```text
=== 对比：改变 KV 池大小 / token budget（同一组 3 个请求）===
  blocks | budget | steps | preemptions | C finish | scheduled | waste
       6 |      8 |    12 |           1 |       12 |        45 |    10
       8 |      8 |     8 |           1 |        8 |        43 |     8
      10 |      8 |     8 |           0 |        6 |        35 |     0
      12 |      8 |     8 |           0 |        6 |        35 |     0
       8 |      4 |    12 |           1 |       12 |        38 |     3
       8 |      6 |    10 |           1 |       10 |        42 |     7
```

读法：

- **10 块是这组请求的峰值工作集**。无抢占时三个请求最多同时需要 `A 4 + B 3 + C 3 = 10` 块（step 6 时 A 占 13 token=4 块、B 11 token=3 块、C 9 token=3 块）；10 块刚好放下，C 在 step 6 完成，`waste=0`。12 块同样无抢占，但总步数仍为 8，因为 B 到 step 8 才完成——池子不是唯一瓶颈。
- **8 块时峰值差 2 块**：C 被抢占一次，`C finish` 从 6 推迟到 8，`waste=8`。总步数没有从 8 变多，因为最长请求 B 仍需 8 步；抢占主要伤害 C 的延迟与额外计算。
- **6 块时**：C 在前面根本进不来，A、B 先占满；step 6 A 需要第 4 块时抢占 B（B 已 computed 10，`lost_computed=10`），B 恢复后重算 11 个 token；总步数 12 步、`waste=10`、C 到 step 12 才完成。池子越紧，抢占越早落到别的请求上，整体进度越慢。
- **8 块 + budget 4**：预算小使每个请求推进更慢，C 在 prefill 只算了 3 个 token 就被抢占，所以 `waste=3` 看起来更小；但总步数从 8 涨到 12，C 到 step 12 才完成。**`waste` 小不等于性能好**：它只衡量额外重算量，不衡量吞吐和延迟。budget 6 介于两者之间：10 步、waste 7。
- 从这个表能得到的调参结论：先把 KV 池扩到能容纳峰值工作集（这里是 10 块），再考虑 token budget；反过来只调 budget 只能改变抢占时机，不能消除容量缺口。

### 故意把它弄坏：两类失败

```text
=== 失败案例 1：num_gpu_blocks=0，触发初始化断言 ===
  AssertionError: num_gpu_blocks must be > 0

=== 失败案例 2：V1 没有 V0 的 swap_out / swap_in 路径 ===
  AttributeError: 'PreemptingScheduler' object has no attribute 'swap_out'
```

- 失败 1 对应 `vllm/v1/core/sched/scheduler.py:237-238` 的 `assert num_gpu_blocks is not None and num_gpu_blocks > 0`；模拟为了可读性附加了 `num_gpu_blocks must be > 0` 消息，真实源码的断言没有消息文本。
- 失败 2 不是 vLLM 的真实运行时报错，而是模拟里故意调用不存在的 `swap_out` 来演示：V1 调度器没有 V0 的 swap 入口。真实源码的确认方式是上一节的 grep 与文档；不要把这个 `AttributeError` 当成 vLLM 用户会看到的错误。

### 模拟与真实引擎的边界

模拟省略了：priority 策略（只实现 FCFS）、前缀缓存、延迟块释放（`defer_block_free`）、KV connector、encoder/Mamba、异步调度中的 `num_stale_output_tokens` 与 `drop_stale_output`、`max_model_len` 裁剪与投机解码草稿。它验证的是 FCFS 抢占的块分配/释放与重算算术，不验证高并发或分布式场景下的全部交互。

## 对比与取舍

### recompute vs swap

| 维度 | recompute（V1） | swap（V0 的 SWAP 模式） |
| --- | --- | --- |
| 抢占时动作 | 释放 KV 块，`num_computed_tokens=0`，回 waiting | 把 KV 块从 GPU 复制到 CPU 内存 |
| 恢复时动作 | 重新 prefill prompt + 已生成输出 | 把 KV 块从 CPU 复制回 GPU |
| 额外资源 | 重算消耗 GPU 计算（算力） | 需要 CPU 内存、固定缓冲与 PCIe 带宽 |
| 调度器复杂度 | 低：复用 new/cached 差分与普通 prefill 路径 | 高：块在 CPU/GPU 间往返，需处理共享、驱逐、异步拷贝 |
| 长上下文代价 | 重算 prompt 很长时开销大；可被前缀缓存部分抵消 | 拷贝量大时也慢，但避免重复计算 |
| 与 V1 其他机制的关系 | 与统一 token budget、前缀缓存、chunked prefill 一致 | `SequenceGroup`/beam search 移除后需求下降；`--swap-space` 已删 |

V1 的取舍不是「recompute 在所有场景都更快」，而是「在 V1 架构下，recompute 的实现复杂度与常见负载开销更低」。前缀缓存默认开启后，被抢占请求的 prompt 块若仍在缓存中，可以部分避免重算；这比维护 CPU swapping 的块生命周期更符合 V1 简化调度器的方向（`docs/design/metrics.md:536-550`）。

### FCFS 抢占 vs priority 抢占

- **FCFS**：victim = `running[-1]`，保护先到请求，牺牲最新请求。适合交互式服务中「早到的请求已经等了很久，不应再被拖慢」的场景；实现最简单（列表尾部 `pop`）。
- **priority**：victim = `(priority, arrival_time)` 最大者，即最低优先级、同优先级中最晚到达者。适合「高优先级请求必须优先获得 KV」的场景；但需要处理 victim 本步已调度的情况（回滚 `num_scheduled_tokens`、归还预算、清理 encoder 调度），源码复杂度集中在 `:950-989`。
- 无论哪种策略，被抢占请求都会进入 waiting，下一轮重新参与准入竞争；FCFS 下它会被放到队首（`prepend_request`），priority 下按堆序插入（`vllm/v1/core/sched/request_queue.py:160-166` 注释明确「priority 队列没有队首概念」）。

### 为什么不直接拒绝新请求

不在 waiting 侧拒绝、而是在 running 侧抢占，看起来会「浪费已完成的计算」；但如果永远不抢占，一个 running 请求在 KV 池满时连自己的 decode 块都无法分配，调度器会卡住或只能让整个批次停摆。抢占把「容量不足」转化为「牺牲一个请求的部分进度，让其余请求继续前进」，是保证系统持续运行的背压机制。代价由 `num_preemptions` 指标暴露；如果频繁发生，应改造容量/并发配置，而不是把抢占当作正常运行状态。

## 踩雷集锦

1. **错误直觉**：抢占会把请求取消，客户端会收到中断或错误。  
   **正确认识**：`_preempt_request` 把状态置为 `PREEMPTED` 并放回 waiting（`scheduler.py:1899`、`:1922`），请求的 prompt、已生成输出与 `sampling_params` 都保留；它会在后续 step 被重新准入并继续生成。只有 abort/stop/达到 `max_tokens` 才会完成。

2. **错误直觉**：被抢占的请求恢复时只重算 prompt，已经生成的输出还在 KV cache 里。  
   **正确认识**：抢占释放了 KV 块并置 `num_computed_tokens=0`（`:1900`），KV cache 内容不再可靠（块可能被其他请求复用或已被前缀缓存驱逐）。恢复时差额按 `request.num_tokens` 计算（`:1380`），包含 prompt 加上所有已生成输出；`NewRequestData.prefill_token_ids` 的注释（`output.py:52-53`）也明确「prompt 加上恢复时已经生成的输出」。模拟里 C 恢复要算 9 个 token（6 prompt + 3 输出），而不是 6 个。

3. **错误直觉**：KV 池满时，waiting 里的新请求也会触发抢占，或者会优先被拒绝。  
   **正确认识**：waiting 循环的 `allocate_slots` 失败直接 `break`（`:1540-1547`），不抢占 running；抢占只发生在 running 循环（`:918-1001`）。所以新请求在池满时只是留在 waiting 等待，已运行的请求之间才会根据策略选 victim。

4. **错误直觉**：抢占之后会立刻尝试调度 waiting，恢复被抢占的请求。  
   **正确认识**：只要本步发生过抢占（`preempted_reqs` 非空），waiting 循环整体被跳过（`:1073`）。模拟 step 6 抢占 C 后，`new=[]`，C 在 step 7 才被恢复。这样避免同一 step 里「刚释放就重新准入」造成预算与块状态反复。

5. **错误直觉**：`RequestStatus.PREEMPTED` 也是完成状态（或被当成异常），`is_finished` 应包含它。  
   **正确认识**：`is_finished` 的实现是 `status > RequestStatus.PREEMPTED`（`request.py:449-450`），`PREEMPTED`（值 6）位于完成状态（`FINISHED_STOPPED=7` 起）之前，明确属于未完成；恢复时 waiting 循环允许状态为 `WAITING` 或 `PREEMPTED`（`:1639-1645`）。

6. **错误直觉**：`num_preempted_reqs` 是累计计数，直接拿它做长期告警；或者把 `num_preemptions` 当成受影响请求数。  
   **正确认识**：`SchedulerStats.num_preempted_reqs` 是自上次 `make_stats()` 以来的增量，读取时 `_num_preempted_reqs` 被清零（`scheduler.py:3598`）；累计值由日志统计器与 Prometheus counter `vllm:num_preemptions`（`loggers.py:238`、`:752-759`）维护。一个请求可被抢占多次，区分单请求次数要用 `Request.num_preemptions`、`vllm:request_num_preemptions`。同时注意 `docs/configuration/optimization.md:68-73` 的 V0 日志示例已过时（V1 无 `SequenceGroup`）。

7. **错误直觉**：V1 没有 swap 是因为源码里 grep 不到 `swap`。  
   **正确认识**：在 `vllm/v1/` 全局搜索 `swap` 会命中 `vllm/v1/kv_offload/` 下的 `swap_blocks_triton.py` 等 KV offloading connector 代码；但在 `vllm/v1/core/`（调度与 KV cache manager 核心）里没有 `swap_out`/`swap_in`/`swap_space`。`vllm/v1/core/sched/scheduler.py` 的抢占只有 `_preempt_request` 一条路径，官方文档也明确 V1 默认 `RECOMPUTE` 并移除了 GPU↔CPU KV Cache Swapping。

## 进阶：再往深一层

### 延迟块释放与 `deferred_frees`

当 `defer_block_free` 开启（例如异步 KV connector 或 PP），`_free_request_blocks` 不立刻调用 `kv_cache_manager.free`，而是 `pop_blocks_for_free` 后把 `(sched_step_seq, blocks)` 放进 `deferred_frees`（`:3369-3378`）。真正归还发生在 `update_from_output()` 确认本步 GPU 写完成后（`:2423-2428` 调用 `_drain_deferred_frees()` / `_drain_deferred_loads()`）。这也是 `_request_blocks_can_be_freed`（`:3362-3367`）在抢占 victim 前要检查 `request.last_sched_seq <= self.processed_step_seq` 的原因：不能回收一个还可能被在途 GPU step 写入的块。

### 异步调度下的陈旧输出

`_preempt_request` 的 `:1903-1915` 处理异步调度：抢占发生时，之前已调度但尚未返回的步骤可能还会送回该请求的 sampled token。源码用 `drop_stale_output` 决定是丢弃这些输出还是投递但不让它们修改重置后的计数器；`num_stale_output_tokens = num_in_flight_tokens` 记录需要吸收的陈旧 token 数，后续 `update_from_output()` 在 `:2476-2479` 与 `:2494-2496` 中按 step 扣减或丢弃。若只看同步路径，可以认为这些字段恒为 0。

### 恢复时的前缀缓存命中

若被抢占请求的 prompt 很长、且抢占时其完整 block 仍留在前缀缓存中，恢复准入时的 `_get_local_prefix_cache_hit`（`scheduler.py:700-712`）可能返回非零的 `num_computed_tokens`，于是 `:1370-1375` 与 `:1380` 只重算未命中的部分。命中长度取决于块哈希、缓存容量与驱逐情况（[Ch 08 — 前缀缓存（待补）](./08-prefix-caching.md)）；模拟里没有前缀缓存，所以 C 从 0 重算 9 个 token 是最坏情况。

### `reset_prefix_cache` 触发的抢占

除容量不足外，`reset_prefix_cache(reset_running_requests=True)`（`scheduler.py:3493`）也会按逆序把 running 请求逐个 `pop` 并调用 `_preempt_request`（`:3513`），显式传入 `drop_stale_output=True`，用于避免同 step 恢复时旧输出乱序。读源码时可以把 `_preempt_request` 的两个调用方放在一起看：running 循环的 `allocate_slots` 失败（`:993-997`）与 prefix cache 重置（`:3493-3513`）。

## 动手练习

1. **改 FCFS victim 观察结果**：把模拟 `schedule()` 里的 `victim = self.running[-1]` 改成 `victim = self.running[0]`（抢占最早准入的 A 而不是 C），运行并记录 `steps`、`preemptions`、`lost_computed` 与 `waste`。解释为什么 FCFS 选择最近准入者更合理。
2. **验证 10 块峰值**：把 `num_blocks` 依次设为 9 与 10，运行 `run_scenario`，确认 9 块仍发生抢占而 10 块无抢占，并从 trace 里找出三个请求各自达到的最大块数（4、3、3）。
3. **给恢复路径加前缀缓存**：在模拟里为每个请求记录其 prompt 的前缀块在抢占后仍保留（例如假设 6 个 prompt token 中的 4 个可命中），恢复时把 `num_computed_tokens` 初始设为 4 而不是 0，重新运行并计算 `waste` 降低多少。
4. **复刻延迟块释放保护**：在 `KVBlockPool.free` 中加一个开关，使块在释放后延迟 1 个 step 才能复用；在 `schedule()` 抢占前检查 victim 的 `last_sched_seq`，观察 pool 很小时是否出现「宁可本步 `break` 也不抢占」的分支。
5. **触发失败案例**：直接运行 `.scratch/vllm-env/bin/python -c "import sys; sys.path.insert(0,'ml/vllm/code'); import importlib; m=importlib.import_module('14_preempt_sim'); m.run_scenario(num_blocks=0)"`，阅读 `AssertionError` 并对照 `scheduler.py:237-238`；再把 `num_blocks` 设为 1 运行，思考为什么这组请求（A prompt 8 需要 2 块）会在池子里永远无法推进（脚本用 100 步上限抛出 `RuntimeError`）。

## 本章重点整理

- **触发点**：只有 running 循环的 `allocate_slots` 失败才会抢占（`scheduler.py:918-1001`）；waiting 分配失败直接 `break`（`:1540-1547`）；本步发生过抢占就跳过 waiting 准入（`:1073`）。
- **victim 选择**：FCFS 取 `running[-1]`（最近准入，重算代价小，`:943-944`）；priority 取 `(priority, arrival_time)` 最大者（最低优先级，同优先级中最新到达，`:938-942`）；必要时先检查 `_request_blocks_can_be_freed`（`:3362-3367`）。
- **`_preempt_request`（`:1877`）的核心**：`_free_request_blocks` 释放 KV（`:1895`）、清 encoder 状态（`:1896-1898`）、`status=PREEMPTED`（`:1899`）、`num_computed_tokens=0`（`:1900`）、清空 `spec_token_ids`（`:1901-1902`）、`num_preemptions += 1`（`:1916`）、`waiting.prepend_request`（`:1922`）、登记 `reset_preempted_req_ids`（`:1923`）。
- **恢复语义**：请求保留 prompt、已生成输出与采样参数；恢复按 `request.num_tokens - num_computed_tokens` 重算 prompt + 已生成输出（`:1380`），作为 `scheduled_new_reqs` 重发（`:1646`，`NewRequestData.prefill_token_ids` 注释 `output.py:52-53`）。`PREEMPTED` 不是完成态（`request.py:449-450`）。
- **V1 无 V0 swap**：`vllm/v1/core/` 无 `swap_out`/`swap_in`/`swap_space`；`docs/configuration/optimization.md:85` 说明默认 `RECOMPUTE`；`docs/usage/v1_guide.md` 与 `docs/design/metrics.md:521-531` 说明 GPU↔CPU KV cache swapping 与 `--swap-space` 已移除。`vllm/v1/kv_offload/` 的 `swap_blocks_*` 是 offloading connector，不是调度器 swap。
- **指标**：`Request.num_preemptions`（`request.py:231`）与 `SchedulerStats.num_preempted_reqs`（增量，`scheduler.py:281`、`:3598`；`stats.py:236`）；日志 `Preemptions: %d`（`loggers.py:322-324`）；Prometheus `vllm:num_preemptions`（`loggers.py:752-759`）与 `vllm:request_num_preemptions`（`loggers.py:1322-1323`）。
- **代价与缓解**：丢弃 `lost_computed` 个已算 token，恢复重算 `num_tokens` 个；模拟里 8 块时 C 被抢占一次，丢弃 8 个 token、多算 8 个（占有用计算 35 的 22.9%），C 完成从 step 6 推迟到 step 8。缓解：提高 `gpu_memory_utilization`、降低 `max_num_seqs`/`max_num_batched_tokens`、增加 TP/PP、降低 `max_model_len`、利用前缀缓存。
- **模拟对比**：10 块是当前 3 请求的峰值工作集（4+3+3），无抢占且 waste=0；6 块时 B 被抢占、C 到 step 12 才完成；8 块 + budget 4 时 waste 较小但总步数升至 12，说明 waste 不能单独当性能指标。
- **文档差异**：`docs/configuration/optimization.md:68-73` 仍展示 V0 的 `SequenceGroup` 抢占日志；V1 用 `Preemptions: %d` 日志与 Prometheus 指标观测。

## 自我检核

- [ ] 不看笔记，能否按顺序说出 `_preempt_request` 的 6 个以上关键动作（释放块、状态、computed、spec、计数、入队）及其源码行号？
- [ ] 为什么 waiting 分配失败不抢占，而 running 分配失败要抢占？为什么本步抢占后要跳过 waiting 循环？
- [ ] FCFS 与 priority 的 victim 分别是如何选出来的？priority 分支为什么需要回滚已调度的 token 与预算？
- [ ] `_preempt_request` 之后 `Request` 的哪些字段保留、哪些被重置？恢复时为什么按 `num_tokens` 而不是 `prompt_len` 计算差额？
- [ ] 说出至少两条文档/源码证据证明 V1 没有 V0 的 swap；`vllm/v1/kv_offload/` 里的 `swap_blocks_*` 是做什么的，为什么不能拿来当反例？
- [ ] `SchedulerStats.num_preempted_reqs`、`Request.num_preemptions` 与 `vllm:num_preemptions` 三者口径有什么不同？各在什么文件、什么行号产生？
- [ ] 模拟里 8 块时 C 的 `lost_computed=8` 与 `recompute_tokens=9` 为什么不相等？`recompute_waste=8` 是如何从 `scheduled_tokens=43` 与 `useful_tokens=35` 算出的？
- [ ] 如果线上 `Preemptions: %d` 持续增长，按本章清单应该先检查哪几个配置或资源？为什么说「把 `max_num_batched_tokens` 调大」不能解决 KV 容量不足？

## 延伸阅读

1. **vLLM 官方文档（v0.35.0）— Preemption 与 Chunked Prefill**  
   读哪里：<https://docs.vllm.ai/en/v0.35.0/configuration/optimization.html#preemption>（源文件 <https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/configuration/optimization.md>）。学什么：官方对抢占原因、缓解清单（`gpu_memory_utilization`、`max_num_seqs`、`max_num_batched_tokens`、TP/PP）与默认 `RECOMPUTE` 策略的说明。前提：先读本章「触发条件」与「代价与缓解」；注意文档 `:68-73` 的日志例子是 V0 风格，V1 观测以源码为准。

2. **vLLM 官方文档（v0.35.0）— Metrics 设计与 Preemption 区间**  
   读哪里：<https://docs.vllm.ai/en/v0.35.0/design/metrics.html>（源文件 <https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/design/metrics.md>）。学什么：抢占对 TTFT/ITL/decode/prefill 区间统计的影响（`:231-243`）、legacy swapped 指标与 `--swap-space` 为何在 V1 被移除（`:521-531`）、前缀缓存为何成为更好的选择（`:536-550`）。前提：了解基本延迟指标定义，读过本章「num_preemptions」；文档中的 `intervals-N.png` 图可帮助理解区间口径。

3. **`vllm/v1/core/sched/scheduler.py`（v0.35.0 源码）**  
   读哪里：<https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/v1/core/sched/scheduler.py>。学什么：抢占全路径：`schedule()` 中 `allocate_slots` 失败循环（`:918-1015`）、`_preempt_request`（`:1877-1923`）、`_free_request_blocks`（`:3369-3378`）、`_request_blocks_can_be_freed`（`:3362-3367`）、`make_stats` 的计数清零（`:3598`）。前提：读完本章与 [Ch 13 — V1 Scheduler 源码精读](./13-v1-scheduler-source.md)；按行号跳读。

4. **vLLM V1 使用指南（v0.35.0）与 Model Runner V2 设计文档**  
   读哪里：<https://docs.vllm.ai/en/v0.35.0/usage/v1_guide.html> 与 <https://docs.vllm.ai/en/v0.35.0/design/model_runner_v2.html>（源文件 <https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/usage/v1_guide.md>、<https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/design/model_runner_v2.md>）。学什么：已移除的 GPU↔CPU KV Cache Swapping；MRv2「把抢占当成完成、恢复时作为新状态重新加入请求数据」的设计。前提：先读本章「为什么 V1 没有 V0 的 swap」与「恢复路径」。

5. **Efficient Memory Management for Large Language Model Serving with PagedAttention（SOSP 2023）**  
   读哪里：第 4 节关于抢占/重算与 swapping 的讨论，论文 <https://arxiv.org/abs/2309.06180>。学什么：PagedAttention 论文对「重算 vs 换出」的早期分析与分页内存管理动机；论文中的 V0 设计与 V1 当前实现有差异，作为背景阅读。前提：了解分页 KV block 概念（[Ch 06 — 分页内存模型](./06-paged-memory-model.md)）。

→ [Ch 15 — 请求生命周期与队列策略](./15-request-lifecycle-and-queues.md)
