# Ch 13 — V1 Scheduler 源码精读

> **目标**：沿着 `Scheduler.__init__` → `schedule()` → `_update_after_schedule()` → `update_from_output()` 四段控制流读一遍 V1 调度器主干；说清 `running` 与 `waiting` 的真实扫描顺序、`SchedulerOutput` 作为「调度器到 worker 的差量合同」包含什么、`Request` 的哪些字段撑起这套账本；用三请求模拟复现每个 step 的预算分配、chunked prefill 与停止清理。
> **环境**：vLLM 0.35.0（V1 引擎，源码 commit `4cc0dd4`）；本机 Python 3.14.4。模拟脚本 `ml/vllm/code/13_scheduler_triage_sim.py` 是纯 Python，不需要加载模型或启动 `EngineCore`。文中的输出都在本机以 `.scratch/vllm-env/bin/python` 实际运行得到；数值单位是教学模拟里的 token 计算量，不是 GPU 实测耗时。源码行号对照 `.scratch/vllm-src-v0.35.0/`。

## 为什么需要这个？

[Ch 12 — 连续批处理与 iteration 级调度](./12-continuous-batching.md) 已建立心智模型：每个 step 用 token budget 填补 `num_computed_tokens` 与 `num_tokens_with_spec` 之间的差额，没有固定 prefill/decode 相位。但离改调度器代码还差三步：

- `schedule()` 在 `vllm/v1/core/sched/scheduler.py:735`，函数本体接近一千行（`:735-1862`）；KV connector、encoder cache、Mamba 对齐、投机解码、PP 与异步调度等分支容易冲散主线。
- 相近字段必须分清：`num_computed_tokens`（已覆盖的位置数）、`num_in_flight_tokens`（已调度但输出未回来对账的量）、`num_output_placeholders`（异步调度的输出占位）、`num_tokens` 与 `num_tokens_with_spec`。
- 调度器与 worker 只通过 `SchedulerOutput` 通信；弄懂其字段分组，才知道读 `model_runner` 或写补丁时信息存在哪里。

本章回答四个问题：构造时哪些上限被固化；`schedule()` 先扫谁、何时跳过 waiting；`_update_after_schedule()` 为什么在模型执行前就推进账本；`update_from_output()` 如何对账、判定停止并清理。队列策略细节留到 [Ch 15 — 请求生命周期与队列策略](./15-request-lifecycle-and-queues.md)，KV 块管理见 [Ch 06 — 分页内存模型](./06-paged-memory-model.md) 与 [Ch 07 — 块池与引用计数（待补）](./07-block-pool-and-refcount.md)。

## 先建立直觉

一次引擎迭代（step）由三件大事组成（`vllm/v1/engine/core.py:710-740`）：

```
EngineCore.step(): schedule() → SchedulerOutput → execute_model() → update_from_output() → EngineCoreOutputs
```

`schedule()` 内部并不是「先 prefill 再 decode」，而是按请求当前所在队列分两段扫：

```
schedule()  (vllm/v1/core/sched/scheduler.py:735)
  ├─ current_step += 1；token_budget = max_num_scheduled_tokens，input_budget = max_num_batched_tokens  :736-776
  ├─ 第一段：扫 running（算差额、分配块、失败则抢占）                                                     :813-1069
  ├─ 第二段：扫 waiting（仅当本步未发生抢占）                                                            :1072-1697
  └─ 断言约束 → 组装 SchedulerOutput → _update_after_schedule()                                          :1705-1855
```

容易漏掉的事实：**`schedule()` 结束时，请求的 `num_computed_tokens` 已经加上本步分配的 token 数**，而模型此时还没执行。`_update_after_schedule()` 改的是乐观账本；模型返回后，`update_from_output()` 再用 `num_in_flight_tokens` 与实际采样结果对账：

```
schedule() → _update_after_schedule() → 模型执行 → update_from_output()
              num_computed += N                       num_in_flight -= N
              num_in_flight += N                      追加输出 / 回滚被拒草稿 / check_stop
```

两个计数器并列记住：`num_computed_tokens` 是「调度器认为覆盖到第几个 token 位置」（`scheduler.py:196`）；`num_in_flight_tokens` 是「已调度、输出未回来对账的量」（`:185` 定义，`:1936-1938` 增加，`:2475` 减少）。

## Scheduler.__init__：构造时定下哪些上限

`Scheduler.__init__` 从 `vllm/v1/core/sched/scheduler.py:106` 开始。第一遍只抓上限、队列与状态集合三类字段：

| 字段 | 位置 | 含义 |
| --- | --- | --- |
| `max_num_running_reqs` | `:149` | 等于 `max_num_seqs`，模型运行器请求槽位数（每槽有持久缓冲区） |
| `max_num_active_reqs` | `:152-156` | 准入 `running` 的活跃请求上限；默认等于上一项，可由 `max_num_active_seqs` 单独设 |
| `max_num_scheduled_tokens` | `:157-161` | 调度器一次 step 最多发出的 token 数；配置为 `None` 时等于 `max_num_batched_tokens` |
| `max_model_len` | `:165` | 单请求上下文上限，用于裁剪与停止判定 |
| `num_sampled_tokens_per_step` | `:172-179` | 每请求每 step 采样 token 数；普通生成 1，pooling/diffusion 模型 0 |
| `num_gpu_blocks` 断言 | `:237-238` | 必须非空且大于 0，否则构造失败 |
| `requests` | `:244` | `req_id -> Request`，调度与对账的中央字典 |
| `policy` | `:245-251` | FCFS 或 priority，决定 waiting 队列实现与 victim 选择 |
| `waiting` / `kv_holding_waiting` / `async_kv_waiting` | `:258-268` | 主等待队列、持有 KV 块的等待队列、异步加载等待队列；源码注释要求持有块者最先排空 |
| `running` | `:269` | 运行中请求列表，其顺序参与 FCFS 抢占 victim 选择 |
| `finished_req_ids` / `reset_preempted_req_ids` | `:275-278` | 待下发给 worker 释缓存的完成 ID / 抢占 ID |
| `_num_preempted_reqs` | `:281` | 自上次 `make_stats()` 以来的抢占次数累加器（Ch 14 详讲） |
| `max_num_encoder_input_tokens` | `:302-317` | 多模态 encoder 每 step 计算预算；无多模态输入时为 0，否则取 `mm_budget.encoder_compute_budget` |

配置定义在 `vllm/config/scheduler.py`：默认 `max_num_batched_tokens=2048`、`max_num_seqs=128`（`:40-42`、`:47`、`:61`）；`max_num_scheduled_tokens` 默认 `None`（`:54-59`）；`enable_chunked_prefill` 默认 `True`（`:165-171`）；`max_num_encoder_input_tokens` 在 `__post_init__` 先被设为 `max_num_batched_tokens`（`:389`）。

启动校验 `verify_max_model_len`（`vllm/config/scheduler.py:401-420`）有两条硬约束：

1. 关闭 chunked prefill 时要求 `max_num_batched_tokens >= max_model_len`（`:401-413`），否则报错「会把最大序列长度隐式限制到 batch 预算并拒绝更长请求」。
2. 任何配置都要求 `max_num_batched_tokens >= max_num_seqs`（`:415-420`），否则每个并发槽位连一个 token 预算都分不到。

模拟脚本的 `MiniScheduler.__init__` 复刻了这两条校验（`ml/vllm/code/13_scheduler_triage_sim.py:99-121`），失败案例会打出同形的 `ValueError`。`num_sampled_tokens_per_step` 在 `max_model_len` 裁剪中用到（`scheduler.py:858-863`）：减掉它是给最后采样出的 token 留位置；pooling 不采样，所以该项为 0。

## Request 与 RequestStatus：调度器账本的最小单元

`Request` 定义在 `vllm/v1/request.py:63`。按调度器实际读写的字段筛选：

| 字段 | 位置 | 作用 |
| --- | --- | --- |
| `request_id` / `priority` / `arrival_time` | `:90-102` | 队列键；priority 策略与抢占 victim 排序依据 |
| `status` | `:104` | 初始 `WAITING`；队列归属与完成判定都看它 |
| `num_computed_tokens` | `:196` | 已覆盖的 token 位置数，初始 0 |
| `num_in_flight_tokens` | `:185` | 已调度、输出未回来对账的 token 数 |
| `num_output_placeholders` | `:172` | 异步调度/PP 下尚未落地的输出占位，普通同步执行常为 0 |
| `spec_token_ids` | `:195` | 投机解码草稿 token 列表 |
| `output_token_ids` / `all_token_ids` | `:205-206` | 输出与全部 token 的只读视图（`ConstantList`） |
| `is_prefill_chunk` | `:216` | 本步调度后是否仍处于未完成的 prefill 分块 |
| `num_preemptions` | `:231` | 该请求被抢占过的次数，进入请求级指标 |
| `sampling_params` | `:91` | `max_tokens`、EOS、stop token 等停止条件来源 |

三个派生量决定「还差多少 token」：

```python
# vllm/v1/request.py:337-343（源码摘录）
    @property
    def num_tokens(self) -> int:
        return len(self._all_token_ids)

    @property
    def num_tokens_with_spec(self) -> int:
        return self.num_tokens + len(self.spec_token_ids)
```

running 循环用 `num_tokens_with_spec + num_output_placeholders - num_computed_tokens`（`scheduler.py:845-849`）算差额；waiting 循环用 `request.num_tokens - num_computed_tokens`（`:1380`）。普通同步生成、无草稿时二者相等。

### RequestStatus 的枚举顺序是契约

`RequestStatus` 在 `vllm/v1/request.py:427-454`，取值顺序为：

```
WAITING=1 … WAITING_FOR_REMOTE_KVS=3 … RUNNING=5, PREEMPTED=6, FINISHED_STOPPED=7 … FINISHED_REPETITION=12
```

`is_finished` 直接比较枚举值大小：`return status > RequestStatus.PREEMPTED`（`:449-450`）。因此未完成状态必须插在 `PREEMPTED` 之前，完成状态必须放在它之后；顺序改错会同时破坏 `Request.is_finished`（`:384-385`）与清理分支。`PREEMPTED` 不是完成状态：它表示「曾在 running，被踢回 waiting，KV 块已释放」，可以再次准入为 `RUNNING`。完成状态到对外原因的映射在 `_FINISHED_REASON_MAP`（`:461-469`）：`FINISHED_STOPPED → stop`、`FINISHED_LENGTH_CAPPED → length`、`FINISHED_ABORTED → abort`、`FINISHED_ERROR → error`、`FINISHED_REPETITION → repetition`。

## SchedulerOutput：调度器给 worker 的「差量合同」

`SchedulerOutput` 定义在 `vllm/v1/core/sched/output.py:245`。按用途可把三十多个字段分成四组：

| 组别 | 字段 | 作用 |
| --- | --- | --- |
| 请求数据 | `scheduled_new_reqs: list[NewRequestData]`（`:249`） | 本 step 首次（或抢占恢复后重新）进入 running 的请求；worker 缓存中没有它们的元数据 |
| 请求数据 | `scheduled_cached_reqs: CachedRequestData`（`:253`） | 已在 worker 缓存中的请求，只发增量 |
| 工作量 | `num_scheduled_tokens`（`:257`）、`total_num_scheduled_tokens`（`:260`）、`scheduled_spec_decode_tokens`（`:264`）、`scheduled_encoder_inputs`（`:268`） | 每请求分到多少 token、总量、草稿与 encoder 下标 |
| 控制信号 | `finished_req_ids`（`:273`）、`free_encoder_mm_hashes`（`:276`）、`encoder_input_updates`（`:281`）、`preempted_req_ids`（`:290`） | 通知 worker 释放/更新请求与 encoder 状态 |
| 可选元数据 | `iteration_details`（`:286`）、结构化输出标志（`:294-302`）、KV connector 元数据（`:305-316`）、`new_block_ids_to_zero`（`:323`）、`kv_cache_block_copies`（`:326`）、`num_spec_tokens_to_schedule`（`:333`）、`skip_drafts`（`:338`） | 观测、并发功能开关、新块清零与投机解码控制；普通文本生成多为默认值 |

### 为什么区分 new 与 cached

源码注释（`output.py:247-255`）：worker 会缓存请求数据，已调度过的请求不必每步重发 prompt token、sampling params 与 block 表，只发差分。

- `NewRequestData`（`output.py:43-138`）：`req_id`、`prompt_token_ids`、`mm_features`、`sampling_params`、`block_ids`、`num_computed_tokens`、`prefill_token_ids` 等。`prefill_token_ids` 的注释（`:52-53`）是「所有需要 prefill 的 token：prompt，加上恢复时已经生成的输出」，这正是抢占恢复被当成新请求重发的原因。
- `CachedRequestData`（`output.py:141-193`）：按列组织的 `req_ids`、`new_token_ids`（仅 PP 用）、`new_block_ids`、`num_computed_tokens`、`num_output_tokens`。

`schedule()` 末尾由 `NewRequestData.from_request(...)` 构造新请求数据（`scheduler.py:1720-1728`），由 `_make_cached_request_data(...)` 构造缓存请求数据（`:1730-1737`），再填进 `SchedulerOutput(...)`（`:1795-1822`）。

### `finished_req_ids` 为什么有一拍延迟

注释 `scheduler.py:1804-1809` 说明：`finished_req_ids` 是「上一 step 到本 step 之间」完成的请求，不是本 step 刚完成的。step N 构造 `SchedulerOutput` 时请求尚未完成；step N 执行后，`update_from_output()` 经 `_free_request()` 把 ID 加入 `self.finished_req_ids`（`:3336`）；step N+1 的 `schedule()` 才把它放进输出（`:1808`），随后 `_update_after_schedule()` 清空（`:1961`）。

若最后一个请求完成后没有新请求，`has_finished_requests()` 仍为真（`:3442-3449`），`has_requests()` 也把它算作有工作（`:3475-3489`），引擎会再跑一个零 token step 发出完成 ID。模拟没有模拟这个收尾空 step，所以最后一个请求的完成 ID 留在调度器内部，这是已知简化。

## schedule()：先 running，再 waiting——源码的真实顺序

`schedule()` 签名是 `def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput`（`scheduler.py:735`）。

### 第 0 步：计数与两份预算

`scheduler.py:759-764` 初始化 `token_budget = max_num_scheduled_tokens`、`input_budget = max_num_batched_tokens`，以及投机解码草稿输入行数 `draft_slots`（无投机解码时为 0）。

- `token_budget` 约束调度器发出的 `num_scheduled_tokens` 总和（`:1706-1707` 断言）；`input_budget` 约束模型输入行数，有投机解码时要预留 `draft_slots` 行（`:817`、`:852-854`、`:1024`）。
- 无投机解码时两份预算相等。PP 的 `pp_microbatch_cap` 会再封顶 `token_budget`（`:768-769`），暂停状态下 `token_budget` 置 0（`:765-767`）。

### 第一段：running 循环（`scheduler.py:813-1069`）

```python
# vllm/v1/core/sched/scheduler.py:813-817（源码摘录）
        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            if input_budget <= draft_slots:
                break
```

入口条件是 `req_index < len(running) and token_budget > 0`，进入后若 `input_budget <= draft_slots` 则 `break`。随后若干 `continue` 分支不终止循环：`_needs_no_more_steps`（`:820`，异步调度下已确定在途步骤足够达到 `max_tokens`）、PP 解码间隔 `next_decode_eligible_step`（`:827`）、DP 的 `defer_prefills` 跳过 prefill 分块（`:833`）、encoder 传输未完成（`:840-843`）。

接着按 Ch 12 的统一差额计算本请求的 token 数：

```python
# vllm/v1/core/sched/scheduler.py:845-854（源码摘录；max_model_len 裁剪在 :858-863）
            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            num_new_tokens = min(
                num_new_tokens, token_budget, input_budget - draft_slots
            )
```

`:858-863` 再用 `max_model_len - num_computed_tokens - num_sampled_tokens_per_step` 裁剪；`:871-895` 处理 encoder budget、Mamba 块对齐与 prefill lookahead 预留。这些分支只进一步裁剪，不改变「分配量 ≤ 差额与预算」。

若 `num_new_tokens == 0`（差额为 0、encoder 预算耗尽、对齐后不足等），源码执行 `req_index += 1; continue`（`:897-915`），并在注释里说明：用 `continue` 而非 `break`，因此**不严格遵循 FCFS**，后面优先级更低的 running 请求仍可能被调度。FCFS 是队列选择与 victim 选择规则，不是「前一个没排上就一个都不排」的硬闸门。

接下来是 `allocate_slots` 与抢占循环（`:918-1015`，Ch 14 展开）。成功则记账：`scheduled_running_reqs.append(request)`（`:1022` 附近）、`num_scheduled_tokens[req_id] = num_new_tokens`、`token_budget -= num_new_tokens`（`:1023`）、`input_budget -= num_new_tokens + draft_slots`（`:1024`）。分配失败则选 victim 抢占并重试；若当前请求自己成了最低优先级 victim（`preempted_req == request`），`break`（`:999-1001`），本步不能再调度它。

### 第二段：waiting 循环（`scheduler.py:1072-1697`）

`scheduler.py:1072-1075` 的入口是 `if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:`，并在 cache-aware window 开启且无 defer prefills 时先调用 `_reorder_waiting_by_cached_prefix()`。

三个前置条件：**本步不能发生抢占**；未处于 `PAUSED_ALL`；经过可选的前缀重排（队列策略见 Ch 15）。正常路径的队列选择在 `:1105-1124`：无槽位或无预算时只尝试启动异步 KV load 或 `break`；`kv_holding_waiting` 优先于主 `waiting`。这些 KV connector 分支不在模拟内，读真实源码时要知道它们插在 waiting 循环开头。

进入单个 waiting 请求后的主干：

```python
# vllm/v1/core/sched/scheduler.py:1369-1380（源码摘录，省略前缀缓存分支）
                request_token_budget = min(token_budget, input_budget - draft_slots)
                num_new_tokens = request.num_tokens - num_computed_tokens
```

这里用 `request.num_tokens` 而不是 `num_prompt_tokens`；源码注释（`:1376-1378`）说明是为了考虑被抢占后恢复的请求——已有输出 token，恢复时要把 prompt 与输出一起重算。`num_computed_tokens` 来自前缀缓存命中结果，无命中时为 0。随后：

- 长 prefill 阈值限制单次 token 数（`:1406-1407`）；若 `enable_chunked_prefill` 为 False 且 `num_new_tokens > request_token_budget`，直接 `break`（`:1409-1418`），放不下的长请求挡住后面所有 waiting 请求。
- `num_new_tokens = min(num_new_tokens, request_token_budget)`（`:1420`）；再经 Mamba 对齐（`:1424-1444`）、encoder 预算与缓存（`:1447-1504`）、lookahead 预留（`:1464-1466`）裁剪。若结果为 0，跳过并放回队列（`:1480-1484`、`:1690-1697`）。

等待 KV 块分配（`:1521-1547`）：

```python
# vllm/v1/core/sched/scheduler.py:1521-1547（源码摘录）
                new_blocks = self.kv_cache_manager.allocate_slots(request, num_tokens_past_hit, ...)
                if new_blocks is None:
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    break
```

与 running 不同，waiting 分配失败**直接 `break`，不抢占 running**：新人还没拿到槽位，没有「占着块不放」的既得利益；为它踢走正在推进的请求只会回退已有进度。这个不对称是 Ch 14 抢占触发条件的关键背景。

分配成功后（`:1629-1657`），请求从队列 `pop_request()`，`self.running.append(request)`，校验状态属于 `WAITING` 或 `PREEMPTED`（`:1639-1645`，否则 `RuntimeError`），再加入 `scheduled_new_reqs`（`:1646`），扣减 `token_budget` 与 `input_budget`（扣后者时加 `draft_slots`），置 `request.status = RUNNING`、`request.num_computed_tokens = num_computed_tokens`（`:1656-1657`；此处是前缀缓存命中量或 0，本步调度量由 `_update_after_schedule` 统一加）。

**恢复的被抢占请求走 `scheduled_new_reqs`**：它的 KV 块已释放、worker 缓存已回收，必须像新请求一样重发完整数据。

### 循环结束：断言与组装

`scheduler.py:1705-1717` 的四项断言把所有分支的共同契约收紧：`total_num_scheduled_tokens <= max_num_scheduled_tokens`、`token_budget >= 0`、`input_budget >= 0`、`len(running) <= max_num_running_reqs`、被调度的请求数不超过 running 数。随后：

随后构造 `new_reqs_data`（`:1720-1728`）与 `cached_reqs_data`（`:1730-1737`），填进 `SchedulerOutput`（`:1795-1822`），再补 KV connector 元数据、新块清零清单、动态投机解码 K 值等（`:1827-1848`）；调用 `_update_after_schedule(scheduler_output)`（`:1854-1855`）。若 `skip_idle_steps` 开启且本步零 token，记 `_idle_step`（`:1856-1861`）。

### 一张表看清 running 与 waiting 的分工

| 维度 | running 循环（`:813-1069`） | waiting 循环（`:1072-1697`） |
| --- | --- | --- |
| 处理对象 | 已在 running 中持续推进的请求 | 等待准入的新请求或已抢占恢复的请求 |
| 入口条件 | `req_index < len(running) and token_budget > 0`；`input_budget <= draft_slots` 时 `break` | 本步未抢占、未 `PAUSED_ALL`、有槽位且 `token_budget > 0` |
| 差额公式 | `num_tokens_with_spec + num_output_placeholders - num_computed_tokens`（`:845-849`） | `request.num_tokens - num_computed_tokens`（`:1380`） |
| 分配失败 | 选 victim 抢占并重试（`:930-1001`） | 直接 `break`，不抢占（`:1540-1547`） |
| chunked off | 仍按差额与预算裁剪 | `num_new_tokens > request_token_budget` 时 `break`（`:1409-1418`） |
| 输出列表 | `scheduled_running_reqs` → `CachedRequestData` | `scheduled_new_reqs` → `NewRequestData` |
| 状态要求 | 隐含为 `RUNNING`（调度器维护的不变量） | 校验 `WAITING` / `PREEMPTED`，否则 `RuntimeError`（`:1639-1645`） |

## 底层机制：_update_after_schedule 为什么先记账、后执行

`_update_after_schedule` 定义在 `vllm/v1/core/sched/scheduler.py:1925`。其 docstring（`:1926-1934`）列出在模型执行前推进计数的三个理由：本步 `SchedulerOutput` 需携带原始 `num_scheduled_tokens` 以确定输入 ID；推进后下一 step 才能立刻再调度同一请求（尤其是 chunked prefill 的下一块）；若草稿 token 稍后被拒绝，`update_from_output()` 再调整回来。

```python
# vllm/v1/core/sched/scheduler.py:1935-1951（源码摘录）
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            request.num_in_flight_tokens += num_scheduled_token
            if self.defer_block_free:
                request.last_sched_seq = self.sched_step_seq
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders
            )
            scheduler_output.has_structured_output_requests |= (
                request.use_structured_output and not request.is_prefill_chunk
            )
            if not request.is_prefill_chunk:
                self._inflight_prefills.discard(request)
```

逐项：

- `num_computed_tokens += num_scheduled_token`：乐观推进，下一步 `schedule()` 即可看到新进度。
- `num_in_flight_tokens += num_scheduled_token`：记录已发出、未对账的量；`update_from_output()` 对每个返回的 `req_id` 减去 `num_tokens_scheduled`（`:2475`）。若请求在执行途中被 abort，`request is None or request.is_finished()` 会跳过对账（`:2484-2492`），而请求已不在队列中，不再调度。
- `is_prefill_chunk = num_computed_tokens < num_tokens + num_output_placeholders`：没追上含占位的 token 总数就是非最终 prefill 分块；异步调度下，追平的是含占位长度，模型这步即可采样，不算 chunk。
- `has_structured_output_requests` 只对非 chunk 请求置位（这一步会真正产 token 并接受 grammar 约束）。
- `_inflight_prefills.discard(request)`：不再是 prefill chunk 后移出在途集合；有 encoder 输入时释放本步已消费的 encoder 输入（`:1955-1956`）。
- 最后清空两个已随本步输出带走的集合（`:1961-1962`）：`self.finished_req_ids = set()`、`self.reset_preempted_req_ids = set()`。源码注释提醒不能直接 `clear()`，因为 `SchedulerOutput` 持有的正是原集合对象；重新赋新集合才能既保留输出快照又清空状态。

## update_from_output：采样、停止判定与清理

`update_from_output`（`scheduler.py:2397`）接收 `SchedulerOutput` 与 `ModelRunnerOutput`，按 `client_index` 分组返回 `EngineCoreOutputs`。

### 主循环前

- 若本步有 token 或刚结束 idle step，清空 `_idle_step`（`:2403-2407`）。
- 若 `defer_block_free` 开启且本步有 token，推进 `processed_step_seq` 并 `_drain_deferred_frees()` / `_drain_deferred_loads()`（`:2423-2428`），保证上一批 GPU 写完成后再还块。
- KV connector 的失败接收/非法块处理会把受影响请求加入 `failed_kv_load_req_ids`（`:2439-2453`）。
- 性能注释（`:2459-2461`）：`len(num_scheduled_tokens)` 可达 1K 以上，循环内应避免昂贵操作。

### 逐请求对账

主循环 `for req_id, num_scheduled_tokens in num_scheduled_tokens.items()`（`:2470` 起）：

1. `assert num_tokens_scheduled > 0`（`:2471`）；`request = self.requests.get(req_id)`（`:2472`），若执行期间被 abort 则跳过（`:2484-2492`）。
2. `request.num_in_flight_tokens -= num_tokens_scheduled`（`:2475`）；处理陈旧输出 `num_stale_output_tokens` 与 `drop_stale_output`（`:2476-2479`、`:2494-2496`，Ch 14 再谈）。
3. 取采样结果：`req_index` 来自 `model_runner_output.req_ids` 的顺序，而不是字典顺序（`:2467-2469`、`:2498-2501`）。
4. 投机解码分支（`:2503-2546`）：按接受/拒绝数回滚 `num_computed_tokens -= num_rejected`（`:2524-2533`），把 `_update_after_schedule` 中乐观算入的草稿位置退回去；仅在 `not output_is_stale` 时执行，避免对抢占前的陈旧输出重复回滚。
5. 释放 encoder 输入（`:2549-2550`）；`status_before_stop = request.status`（`:2561`）；调用 `_update_request_with_output(request, new_token_ids)`（`:2565-2568`）。
6. 发布前缀缓存块（`:2570-2586`）；处理 pooling 与 encoder-only（`:2587-2601`）和结构化输出状态机（`:2603-2614`）。
7. 只有 `should_emit_output` 为真才构造 `EngineCoreOutput`（`:2617-2619`、`:2689-2716`）；否则末尾断言不会返回部分 prefill 输出（`:2717-2720`）。

`_update_request_with_output`（`:3024-3050`）逐个追加采样 token 并调用 `check_stop(request, self.max_model_len)`；若在多个 token（投机解码）中间停止，就截掉多余 token，并执行 `request.num_computed_tokens -= len(new_token_ids) - num_new`（`:3039-3043`），保持「computed 覆盖所有 token 除了最后一个」的不变量。

`check_stop` 在 `vllm/v1/core/sched/utils.py:98-140`，判定顺序：

```python
# vllm/v1/core/sched/utils.py:104-119（源码摘录）
    if last_token_id == sampling_params.eos_token_id:
        request.status = RequestStatus.FINISHED_STOPPED
        return True
    if last_token_id in sampling_params.stop_token_ids_set:
        request.status = RequestStatus.FINISHED_STOPPED
        request.stop_reason = last_token_id
        return True
    if (
        request.num_tokens >= max_model_len
        or request.num_output_tokens >= request.max_tokens
    ):
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return True
```

之后才检查 `min_tokens` 门槛（`:126-127`）与重复检测（`:129-138`，命中置 `FINISHED_REPETITION`）。`check_stop` 只改 `status`，真正出队与释放由 `update_from_output` 处理。

8. 停止处理（`:2650-2668`）：记下 `finish_reason = request.get_finished_reason()`，调用 `_handle_stopped_request(request)`（`:2996-3022`）。普通请求返回真，走 `_free_request(request)`（`:3312-3346`）；可恢复的流式会话返回假，进入 `continuing_reqs` 稍后重新入队。随后按 `status_before_stop == RUNNING` 还是抢占状态，分别记入 `stopped_running_reqs` 或 `stopped_preempted_reqs`。

`_free_request` 做三件事：`finished_req_ids.add(request_id)`（`:3336`）；调用 `_free_blocks(request)`（`:3344`），内部 `_free_request_blocks` 归还 KV 块并 `del self.requests[request_id]`（`:3348-3352`、`:3369-3378`）；若 KV connector 要求延迟释放，则先把请求留在 `_kv_transfer_req_ids` 中，等传输结束再释放（`:3324-3339`）。

### 循环后：队列清理

```python
# vllm/v1/core/sched/scheduler.py:2722-2732（源码摘录）
        # Remove stopped requests from their queues, then enqueue the ones
        # that continue, so each ends up in exactly one queue.
        if stopped_running_reqs:
            self.running = remove_all(self.running, stopped_running_reqs)
        if stopped_preempted_reqs:
            self.waiting.remove_requests(stopped_preempted_reqs)
            self.kv_holding_waiting.remove_requests(stopped_preempted_reqs)
            self.async_kv_waiting.remove_requests(stopped_preempted_reqs)
            self.deferred_waiting.difference_update(stopped_preempted_reqs)
        for request in continuing_reqs:
            self._enqueue_waiting_request(request)
```

顺序：先让完成请求离开 `running`；再从各个等待队列删掉「处于抢占状态时被 abort/完成」的请求，避免它被再次准入；最后把继续运行的流式请求放回相应等待队列（`_enqueue_waiting_request`，`:2917-2932`）。这样每个请求在任意时刻只属于一个队列，不会重复调度。

## 代码：三个请求的 triage 全过程

运行模拟脚本：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/13_scheduler_triage_sim.py
```

正常路径的实际输出（三个请求，预算 8，chunked prefill 开启）：

```text
=== 正常路径：3 个请求，budget=8，chunked prefill 开启 ===
配置: max_num_batched_tokens=8, max_num_seqs=3, chunked_prefill=True
step 1:
  schedule: new=['R0', 'R1'] cached=[] num_scheduled={'R0': 6, 'R1': 2} total=8
  after_schedule: R0:6/6, R1:2/10(chunk) | output.finished_req_ids=[]
  update_from_output: sampled={'R0': 1000} finished=[] freed=[]
step 2:
  schedule: new=[] cached=['R0', 'R1'] num_scheduled={'R0': 1, 'R1': 7} total=8
  after_schedule: R0:7/7, R1:9/10(chunk) | output.finished_req_ids=[]
  update_from_output: sampled={'R0': 1001} finished=[] freed=[]
step 3:
  schedule: new=['R2'] cached=['R0', 'R1'] num_scheduled={'R0': 1, 'R1': 1, 'R2': 4} total=6
  after_schedule: R0:8/8, R1:10/10, R2:4/4 | output.finished_req_ids=[]
  update_from_output: sampled={'R0': 1002, 'R1': 1100, 'R2': 1200} finished=[] freed=[]
step 4:
  schedule: new=[] cached=['R0', 'R1', 'R2'] num_scheduled={'R0': 1, 'R1': 1, 'R2': 1} total=3
  after_schedule: R0:9/9, R1:11/11, R2:5/5 | output.finished_req_ids=[]
  update_from_output: sampled={'R0': 1003, 'R1': 1101, 'R2': 1201} finished=['R0', 'R2'] freed=['R0', 'R2']
step 5:
  schedule: new=[] cached=['R1'] num_scheduled={'R1': 1} total=1
  after_schedule: R1:12/12 | output.finished_req_ids=['R0', 'R2']
  update_from_output: sampled={'R1': 1102} finished=['R1'] freed=['R1']

各请求最终状态:
  R0: prompt=6 outputs=[1000, 1001, 1002, 1003] finish_reason=length scheduled_tokens=9 status=FINISHED_LENGTH_CAPPED
  R1: prompt=10 outputs=[1100, 1101, 1102] finish_reason=length scheduled_tokens=12 status=FINISHED_LENGTH_CAPPED
  R2: prompt=4 outputs=[1200, 1201] finish_reason=length scheduled_tokens=5 status=FINISHED_LENGTH_CAPPED
```

请求规格：R0(prompt 6, max_tokens 4)、R1(10, 3)、R2(4, 2)；预算 8、`max_num_seqs=3`、`max_model_len=256`。逐步对照源码：

1. **step 1**：`running` 为空，第一段跳过；waiting 准入 R0（差额 6，预算剩 2）与 R1 的 2-token 分块（预算归零）。R0 的 `num_computed_tokens=6==num_tokens`，不是 chunk，采样 1000；R1 只有 2/10，`is_prefill_chunk=True`，不产生输出（对应 `scheduler.py:2717-2720` 的不变量）。两者都进 `scheduled_new_reqs`。
2. **step 2**：先扫 running。R0 差额 1、R1 差额 8，但只有 8 预算，R1 分到 7，`9/10` 仍是 chunk，本步只采样 R0 的 1001。预算耗尽，R2 仍在 waiting。
3. **step 3**：R0、R1 各差 1，R1 补到 10/10 后不再是 chunk；预算剩 6，waiting 准入 R2（差额 4）。R1、R2 首次采样，输出 1100、1200，与 R0 的 1002 一起返回。此时 `scheduled_new_reqs=[R2]`、`scheduled_cached_reqs=[R0,R1]`。
4. **step 4**：三者各差 1，共 3 token，全部采样。R0 输出数到 4、R2 到 2，各自达到 `max_tokens`，`check_stop` 置 `FINISHED_LENGTH_CAPPED`；`finished=['R0','R2']`，随即移出 running，`_free_request` 登记完成 ID 并释放资源。R1 尚未到 3 个输出。
5. **step 5**：running 只剩 R1，取差额 1 并采样 1102 后完成。注意 `SchedulerOutput.finished_req_ids=['R0','R2']` 是 step 4 登记、在本次输出才下发的 ID；随后 `_update_after_schedule` 清空集合。R1 的完成 ID 留给下一次输出（模拟在此停止）。

有用计算量核对：

| 请求 | prompt | max_tokens | 有用计算量 = prompt + max_tokens − 1 | `scheduled_tokens` | 构成 |
| --- | --- | --- | --- | --- | --- |
| R0 | 6 | 4 | 9 | 9 | step1 6 + step2 1 + step3 1 + step4 1 |
| R1 | 10 | 3 | 12 | 12 | step1 2 + step2 7 + step3 1 + step4 1 + step5 1 |
| R2 | 4 | 2 | 5 | 5 | step3 4 + step4 1 |

最后一列解释为什么是 `max_tokens - 1` 个 decode 输入：最后一个输出 token 由前一次前向采样得到，无需再为它做一次前向。R1 的 12 = prefill 10（2+7+1）+ decode 输入 2。

### 对比：关闭 chunked prefill

同一脚本的对比实验（A(prompt6,max2)、B(9,2)、C(4,2)、D(3,2)；预算 12、`max_model_len=12`）真实输出：

```text
=== 对比：关闭 vs 开启 chunked prefill（budget=12, max_model_len=12）===
  chunked_prefill=False
    step 1: num_scheduled={'A': 6} total=6/12 running=['A']
    step 2: num_scheduled={'A': 1, 'B': 9} total=10/12 running=['A', 'B']
    step 3: num_scheduled={'B': 1, 'C': 4, 'D': 3} total=8/12 running=['B', 'C', 'D']
    step 4: num_scheduled={'C': 1, 'D': 1} total=2/12 running=['C', 'D']
  chunked_prefill=True
    step 1: num_scheduled={'A': 6, 'B': 6} total=12/12 running=['A', 'B']
    step 2: num_scheduled={'A': 1, 'B': 3, 'C': 4, 'D': 3} total=11/12 running=['A', 'B', 'C', 'D']
    step 3: num_scheduled={'B': 1, 'C': 1, 'D': 1} total=3/12 running=['B', 'C', 'D']
```

关闭时 step 1 只准入 A（6/12），剩余 6 个预算闲置：B 需要 9 个放不下，waiting 循环按 `scheduler.py:1409-1418` 直接 `break`，C、D 也被挡住；共 4 步。开启后 step 1 把 B 切成 6-token chunk 填满 12；step 2 准入 C、D；共 3 步。该实验说明 chunked prefill 同时改善预算利用与队头阻塞；数值是小规模教学模拟，真实性能还受 kernel 与 batch 形状影响。

### 故意把它弄坏：两类失败

```text
=== 失败案例 1：非法参数，budget 小于 max_num_seqs ===
  ValueError: max_num_batched_tokens (2) must be greater than or equal to max_num_seqs (4)

=== 失败案例 2：把 RUNNING 请求塞回 waiting，触发状态断言 ===
  RuntimeError: Invalid request status: RUNNING
```

- 失败 1 对应 `vllm/config/scheduler.py:415-420` 的启动校验；`MiniScheduler.__init__`（`13_scheduler_triage_sim.py:99-108`）复刻了它。真实 vLLM 在配置构造阶段就拒绝，不会进入调度。
- 失败 2 对应 `scheduler.py:1639-1645`：waiting 循环只接受 `WAITING` 与 `PREEMPTED`。模拟把一个 `RUNNING` 请求放进 waiting，准入前检查直接抛 `RuntimeError`。真实引擎里若 bug 让同一请求同时留在 running 与 waiting，这条检查会立即暴露，而不会重复调度。
- 另有一类启动错误没有进入默认输出：关闭 chunked prefill 且 `max_num_batched_tokens < max_model_len` 时，`MiniScheduler` 会抛与 `vllm/config/scheduler.py:401-413` 同形的 `ValueError`（对比实验显式传 `max_model_len=12` 来避开）。

### 模拟与真实引擎的边界

模拟省略了：KV 块分配与抢占（Ch 14）；前缀缓存命中（`num_computed_tokens` 可从 >0 开始）；encoder/multimodal 预算；Mamba 块对齐；LoRA、KV connector、PP 与异步调度；最后一个请求完成后的零 token 收尾 step。因此它验证的是主干控制流与预算算术，不验证性能或所有边界。

## 对比与取舍

**先 running 后 waiting**：若反向先准入新人，长 prompt 可能先吃光预算，正在 decode 的请求得不到 token，表现为输出卡顿；且它仍占着 KV 块。先 running 保护已投入资源的进度，代价是新请求 TTFT 可能变差。chunked prefill 打开后，已进入 running 的分块会排在后来者之前；公平性由队列策略与 `long_prefill_token_threshold` 调节，而不是每步按阶段重排。

**waiting 分配失败不抢占**：running 分配失败时抢占的代价是丢掉已算的 KV；若 waiting 也抢占，就变成「为尚未开始的请求丢掉已完成的工作」。源码让 waiting `break`（`:1540-1547`），把压力留给后续 step 或容量调整。这也是 `max_num_batched_tokens` 与 `max_num_seqs` 必须联合调的原因：预算不够时即使有空槽也进不来，槽位不够时预算再多也用不完。

**断言与 new/cached 拆分的取舍**：断言（`:1705-1717`）把不变量放在热路径上尽早暴露问题，避免以无限生成或块泄漏的形式延迟出现；成本是少量求值与集合操作，相对模型前向可忽略。new/cached 拆分让稳态只发差分，降低 CPU 序列化与进程间通信开销；代价是 worker 要维护请求缓存并遵守「恢复即新请求」规则，调度器不能漏发完成/抢占 ID。

## 踩雷集锦

1. **错误直觉**：`schedule()` 先调度 prefill 再调度 decode，`waiting` 是 prefill 队列、`running` 是 decode 队列。  
   **正确认识**：V1 按队列扫描：先 running（`:813`），后 waiting（`:1072`）；两边都可能是 prefill 分块或 decode。判断阶段看 `is_prefill_chunk`（`:1943-1945` 更新），不是看在哪个队列。chunked prefill 请求进入 running 后，下一 step 在 running 循环继续补齐，不回 waiting。

2. **错误直觉**：running 循环里某个请求分不到 token 就 `break`，后面所有请求都别想被调度。  
   **正确认识**：`num_new_tokens == 0` 的分支是 `continue`（`:897-915`），注释明确说这允许更低优先级请求被调度。真正 `break` 的是预算耗尽、`input_budget <= draft_slots`，或分配失败且当前请求成为 victim（`:999-1001`）。

3. **错误直觉**：waiting 请求分配 KV 失败时，调度器会抢占一个 running 请求腾地方。  
   **正确认识**：waiting 分配失败直接 `break`（`:1540-1547`），不抢占。只有 running 循环的 `allocate_slots` 失败才进入 victim 选择与 `_preempt_request`（`:930-1001`）。且本步一旦发生抢占，waiting 循环整体被跳过（`:1073`）。

4. **错误直觉**：`num_computed_tokens` 在模型返回、`update_from_output()` 执行后才增加。  
   **正确认识**：它在 `_update_after_schedule()`（`:1925-1938`）里、模型执行前就乐观加上本步调度量，同时 `num_in_flight_tokens` 加同样多。模型返回后 `update_from_output()` 减 in-flight，并在投机拒绝或停止裁剪时回滚 `num_computed_tokens`（`:2524-2533`、`:3039-3043`）。

5. **错误直觉**：`SchedulerOutput.finished_req_ids` 是本 step 刚完成的请求。  
   **正确认识**：注释（`:1804-1809`）写明它是「上一 step 到本 step 之间」完成的请求。本 step 完成的请求在 `update_from_output()` 里经 `_free_request` 加入 `self.finished_req_ids`（`:3336`），下一次 `schedule()` 才放进 `SchedulerOutput`，再被 `_update_after_schedule()` 清空（`:1961-1962`）。模拟 step 5 的 `finished_req_ids=['R0','R2']` 演示了这次延迟。

6. **错误直觉**：`RequestStatus.is_finished` 用大小比较只是实现细节，枚举顺序可以随意改。  
   **正确认识**：实现就是 `status > RequestStatus.PREEMPTED`（`request.py:449-450`），`PREEMPTED` 是未完成与完成的分界。新状态插错位置会同时破坏 `Request.is_finished`、`_free_request` 的断言与清理。`PREEMPTED` 本身不是完成态，恢复后可回到 `RUNNING`。

7. **错误直觉**：`max_num_scheduled_tokens` 与 `max_num_batched_tokens` 永远相等。  
   **正确认识**：默认相等（`scheduler.py:157-161`），但投机解码下 `input_budget` 还要扣 `draft_slots`（`:817`、`:1024`），且 `max_num_scheduled_tokens` 可单独配置得更小（`vllm/config/scheduler.py:54-59`）。它们分别约束「调度器发出的 token」与「模型输入行数」。

## 进阶：再往深一层

### 异步调度下的占位账本

`_needs_no_more_steps`（`scheduler.py:3451` 起）与 `num_output_placeholders` 属于异步调度：调度器可能在上一 step 输出尚未返回时就调度下一 step，并为预期的输出 token 记占位。此时 `num_computed_tokens` 的「已覆盖」含义包含占位位置，`is_prefill_chunk` 也改为与 `num_tokens + num_output_placeholders` 比较（`:1943-1945`）。不熟悉异步调度时，可先把 placeholders 视为 0，本章其余推导仍成立。

### 投机解码拒绝的回滚边界

`update_from_output` 的投机分支（`:2503-2546`）计算 `num_accepted` 与 `num_rejected`。被拒绝的草稿此前已在 `_update_after_schedule` 中乐观计入 `num_computed_tokens`，所以这里减去 `num_rejected`（`:2524-2526`），下一步才会重新调度这些位置。回滚只在 `not output_is_stale` 时执行：若输出来自抢占前的陈旧步骤，其拒绝计数早于抢占时的回滚，不能再减一次（`:2519-2523` 的注释）。

### `_update_request_with_output` 的停止裁剪

一个前向可能产出多个 token（投机解码）。`_update_request_with_output`（`:3024-3050`）逐个追加并调用 `check_stop`；若在第 `num_new` 个 token 停止，执行 `num_computed_tokens -= len(new_token_ids) - num_new`（`:3039-3043`），把多余 token 的计算位置退回。源码注释给出的不变量是：`num_computed_tokens` 覆盖所有新 token，除了最后一个；它让可恢复的流式会话能从正确位置继续。

### 读源码的推荐断点

在 `scheduler.py` 里优先观察这些位置：`:738`（新调度列表建立）、`:912`（zero-gap `continue`，FCFS 被放宽之处）、`:999`（自抢占后 `break`）、`:1656`（waiting → `RUNNING`）、`:1961`（清空完成 ID 集合）、`:2724`（完成请求移出 running）。

## 动手练习

1. **手推 3 请求 triage**：把 R0/R1/R2 改成 prompt `[5, 8, 3]`、max_tokens `[3, 2, 2]`，预算仍为 8，先在纸上写每步 `num_scheduled_tokens` 与 `is_prefill_chunk`，再改 `main()` 跑脚本核对。
2. **验证完成 ID 的一拍延迟**：在 `run_triage_demo` 的循环里同时打印 `scheduler.finished_req_ids` 与 `output.finished_req_ids`，确认 step N 完成的请求出现在 step N+1 的 `SchedulerOutput` 中；再让 `has_requests()` 在 `finished_req_ids` 非空时也返回真，观察多出的空 step。
3. **拆分两份预算**：给 `MiniScheduler.__init__` 增加 `max_num_scheduled_tokens` 参数，令 `token_budget` 用它、`input_budget` 用 `max_num_batched_tokens`；设 `max_num_scheduled_tokens=4, max_num_batched_tokens=8`，确认 `total` 上限变成 4，而 `input_budget` 为 8 时也不会多发。
4. **触发启动校验**：运行
   `.scratch/vllm-env/bin/python -c "import sys; sys.path.insert(0, 'ml/vllm/code'); from importlib import import_module; m = import_module('13_scheduler_triage_sim'); m.MiniScheduler([], max_num_batched_tokens=8, max_num_seqs=2, max_model_len=20, chunked_prefill=False)"`
   读取 `ValueError` 文案，对照 `vllm/config/scheduler.py:401-413`；再把 `max_model_len` 改为 8，确认通过。
5. **检查准入状态白名单**：把失败案例 2 的请求状态改成 `RequestStatus.WAITING_FOR_REMOTE_KVS`，先预测通过还是抛错（对照 `scheduler.py:1639-1645`），再运行验证，并解释它为什么不应直接从主 waiting 队列准入。

## 本章重点整理

- **一个 step 三段式**：`schedule()` 出计划 → `model_executor` 执行 → `update_from_output()` 对账；调度器与 worker 只通过 `SchedulerOutput` 交换差量合同。
- **`__init__` 的五类字段**：槽位上限、token 上限、上下文上限、四个队列字段（`waiting`/`kv_holding_waiting`/`async_kv_waiting`/`running`）、状态集合。启动校验要求 `max_num_batched_tokens >= max_num_seqs`，关闭 chunked prefill 时还要求 `>= max_model_len`（`vllm/config/scheduler.py:401-420`）。
- **`schedule()` 的真实顺序**：先 running（`:813-1069`），后 waiting（`:1072-1697`）；只有本步无抢占才进入 waiting（`:1073`）；waiting 只准入 `WAITING`/`PREEMPTED`（`:1639-1645`），分配失败直接 `break` 不抢占（`:1540-1547`）。
- **两份预算**：`token_budget` 从 `max_num_scheduled_tokens` 开始，`input_budget` 从 `max_num_batched_tokens` 开始；投机解码时后者扣 `draft_slots`。running 差额含 spec 与 placeholders，waiting 差额用 `request.num_tokens - num_computed_tokens`。
- **乐观记账**：`_update_after_schedule()` 在模型执行前增加 `num_computed_tokens` 与 `num_in_flight_tokens` 并更新 `is_prefill_chunk`；`update_from_output()` 减 in-flight、按 `check_stop` 判停、在投机拒绝或停止裁剪时回滚 `num_computed_tokens`。
- **`SchedulerOutput` 四组字段**：请求数据（`NewRequestData`/`CachedRequestData`）、工作量（`num_scheduled_tokens` 等）、控制信号（`finished_req_ids`/`preempted_req_ids`）、可选元数据。new/cached 拆分避免稳态重发完整请求；`finished_req_ids` 有一拍延迟。
- **`RequestStatus` 顺序是契约**：`is_finished = status > PREEMPTED`（`request.py:449-450`）；`PREEMPTED` 不是完成态。
- **模拟结果**：预算 8、R0(6,4)/R1(10,3)/R2(4,2) 共 5 步；每步总量 8→8→6→3→1；R1 的 prefill 分成 2+7+1 三步；step 4 完成的 R0/R2 在 step 5 的 `SchedulerOutput.finished_req_ids` 中出现。

## 自我检核

- [ ] 能否画出 `EngineCore.step()` 与 `schedule()` 中 running/waiting 两段扫描的关系，并说出 waiting 被跳过的条件？
- [ ] `max_num_batched_tokens`、`max_num_scheduled_tokens`、`max_num_seqs`、`max_model_len` 各自约束什么？关闭 chunked prefill 会触发哪条启动校验？
- [ ] 为什么 `schedule()` 在模型执行前就增加 `num_computed_tokens`？`num_in_flight_tokens` 在哪个函数被减回去？
- [ ] `SchedulerOutput` 为什么区分 `scheduled_new_reqs` 与 `scheduled_cached_reqs`？抢占恢复的请求进入哪一个，为什么？
- [ ] 请求在 step N 完成，`SchedulerOutput.finished_req_ids` 最早在哪个 step 带上它？若是最后一个请求，引擎为何还要多跑一趟空调度？
- [ ] `RequestStatus` 中 `WAITING`、`RUNNING`、`PREEMPTED`、`FINISHED_LENGTH_CAPPED` 的先后关系是什么？为何顺序影响 `is_finished`？
- [ ] 模拟里 R1 用了 12 个 `scheduled_tokens`，为什么不是 10+3=13？它的 prefill 分成哪三个 step 完成？
- [ ] 把 `RUNNING` 请求放进 waiting 会触发哪条源码检查？如果 waiting 队头放不下剩余预算且关闭了 chunked prefill，调度器会怎么做？

## 延伸阅读

1. **vLLM 架构总览（v0.35.0）— Scheduler 小节**  
   读哪里：<https://docs.vllm.ai/en/v0.35.0/design/arch_overview.html#scheduler>（源文件 <https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/design/arch_overview.md>）。学什么：Scheduler 在 EngineCore 中的位置、token budget、FCFS/priority 与抢占总览。前提：读完 [Ch 04 — vLLM V1 全景架构](./04-v1-architecture-map.md) 与本章「先建立直觉」。

2. **vLLM V1 使用指南（v0.35.0）**  
   读哪里：<https://docs.vllm.ai/en/v0.35.0/usage/v1_guide.html>（源文件 <https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/usage/v1_guide.md>）。学什么：统一调度器说明、调度策略选项、V1 移除功能列表（含 GPU/CPU KV cache swapping）。前提：了解 V0/V1 基本差异；功能状态表可作为后续章节地图。

3. **`vllm/v1/core/sched/scheduler.py`（v0.35.0 源码）**  
   读哪里：<https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/v1/core/sched/scheduler.py>。学什么：本章引用的 `__init__`、`schedule()`、`_update_after_schedule()`、`update_from_output()`、`_free_request()` 本体。前提：先读本章的 step 三段式与两段扫描表；源码约 3900 行，按本章行号跳读，不要从第一行顺序啃。

4. **`vllm/v1/core/sched/output.py` 与 `vllm/v1/request.py`（v0.35.0 源码）**  
   读哪里：<https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/v1/core/sched/output.py>、<https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/v1/request.py>。学什么：`NewRequestData`、`CachedRequestData`、`SchedulerOutput` 每个字段的完整注释，以及 `Request`/`RequestStatus` 全部定义。前提：先读本章「SchedulerOutput」与「Request 与 RequestStatus」两节；可先读 dataclass 字段与注释，再回看 `update_from_output` 如何填写。

5. **vLLM V1: A Major Upgrade to vLLM's Core Architecture（2025-01-27）**  
   读哪里：<https://blog.vllm.ai/2025/01/27/v1-alpha-release.html>。学什么：V1 统一调度器取代 V0 prefill/decode 分离调度的动机、async scheduling 与 KV connector 路线。前提：知道 V0 `SequenceGroup` 已移除；博客是历史背景，行为以 v0.35.0 源码为准。

6. **Orca: A Distributed Serving System for Transformer-Based Generative Models（OSDI 2022）**  
   读哪里：第 3 节 iteration-level scheduling，<https://www.usenix.org/conference/osdi22/presentation/yu>（PDF <https://www.usenix.org/system/files/osdi22-yu.pdf>）。学什么：把「一次前向迭代」当作调度单位的思想来源；论文不含 vLLM token budget 实现。前提：知道自回归解码与 prefill/decode 差异。

→ [Ch 14 — 抢占与恢复](./14-preemption-and-recovery.md)
