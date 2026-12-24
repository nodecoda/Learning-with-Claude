# Ch 12 — 连续批处理与 iteration 级调度

> **目标**：理解 V1 调度器的一次迭代（step）如何用 token budget 把 running 与 waiting 请求拼成一个批次；解释 V1 为什么没有固定 prefill/decode 相位；用可运行模拟量化连续批处理相对静态批处理的延迟、吞吐与 padding 浪费。
> **环境**：vLLM 0.35.0（V1 引擎，源码 commit `4cc0dd4`）；本机 Python 3.14.4。模拟脚本 `ml/vllm/code/12_continuous_batch_sim.py` 是纯 Python，不需要加载模型或启动 `EngineCore`。本机是 CPU wheel，所有耗时都是模拟单位，不是 GPU 实测。

## 为什么需要这个？

如果你只用过 Hugging Face `generate()` 或一张卡上的简单推理脚本，你看到的批处理通常是**请求级**的：

```
时间 →
请求 A: [  prefill + 生成 8 token  ] 完成
请求 B: [  prefill + 生成 3 token  ] 完成，槽位空着
请求 C: [  prefill + 生成 10 token ] 完成
─────────────────────────────────────
整批结束，下一批才能进来
```

这个模型有三个结构性问题：

1. **短请求等长请求**：B 生成 3 个 token 就结束了，但它的 batch 槽位要等到 A、C 全部结束才能释放。
2. **padding 浪费**：所有 prompt padding 到 batch 内最长 prompt，所有输出也按最长输出对齐；padding 位置仍要参与前向计算。
3. **无法提前吸收新请求**：请求 D 在 B 结束时到达，只能等整批结束。

Orca（OSDI 2022）提出 **iteration 级调度（iteration-level scheduling）**：调度的单位不再是「一批请求」，而是「一次前向迭代」。每次迭代结束都能重新决定下一步 batch 里有谁。vLLM 在 PagedAttention 论文里把这种思路与分页 KV cache 结合，称为 **连续批处理（continuous batching）**：请求可以按 token 推进、随时加入、完成后立即退出。

V1 调度器又往前走了一步：它把 prefill 与 decode 都统一成同一本账——每个请求记录「已经算了多少 token」和「一共有多少 token」，每个 step 用有限 token budget 去填补差额。源码里有一段很关键的 NOTE：

```python
# vllm/v1/core/sched/scheduler.py:740-746（源码摘录；NOTE 从 :737 开始）
        # num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.
```

这段注释解释了本章的核心：**V1 调度器不关心「这个请求现在处于 prefill 还是 decode 阶段」，它只关心差额**。你的请求差 10 个 token，预算够 10 个就全给；预算只剩 4 个，就先给 4 个，下个 step 继续补。chunked prefill、前缀缓存、投机解码都落在这个统一模型里。

## 先建立直觉

先看两种批处理在时间轴上的形状。用 `□` 表示一个请求在一个 step 里做 work，`·` 表示槽位空闲：

```
静态批处理（batch=2，两个请求一个长一个短）

step:      1    2    3    4    5    6
请求 A:   □    □    □    □    □    □   (prefill + 5 decode)
请求 B:   □    □    □    ·    ·    ·   (prefill + 2 decode，之后槽位空着)
请求 C:   等待 ────────────────────────  等 A、B 整批结束才能进
请求 D:   等待 ────────────────────────

连续批处理（每次 step 重新填 batch）

step:      1    2    3    4    5    6
请求 A:   □    □    □    □    □    □
请求 B:   □    □    □    □              (完成即退出)
请求 C:         □    □    □    □       (B 退出后立刻补位)
请求 D:              □    □    □       (随时可加入)
```

这个图里有两个关键点：

- **每个 step 的批次可以不同**：参与 step 2 的请求集合，不必等于参与 step 1 的集合。
- **推进单位是 token，不是整个请求**：请求 B 在 step 4 第一个 token 输出后就结束，它的槽位马上可以被 C 复用。

把一次调度迭代想成一次「预算分配会」：

```
token_budget = max_num_batched_tokens      # 例如 2048
for req in running:                        # 先照顾已经在跑的请求
    分配 min(它还差的 token 数, token_budget)
    token_budget -= 分配量
if 没有抢占 and token_budget > 0:
    for req in waiting:                    # 再用剩余预算准入新请求
        分配 min(它还差的 token 数, token_budget)
        token_budget -= 分配量
```

注意这里说的「差多少 token」不是写死的：

- prompt 还没算完的请求，差的是 `prompt_len + len(output_tokens) - num_computed_tokens`；
- 已经进入 decode 的请求，差的是 1 个 token（或投机解码下包含 draft token 的若干 token）；
- 被抢占过的请求，`num_computed_tokens` 被重置成 0，差的是 prompt + 已经生成的输出。

所以在 V1 里，「prefill」「decode」「chunked prefill 的中间块」只是同一个差额的不同取值，不需要三套调度路径。

## 从请求批次到 token 批次

先澄清几个名字，它们是后面所有源码阅读的坐标。

| 名字 | 含义 | 在哪里出现 |
| --- | --- | --- |
| `num_computed_tokens` | 这个请求已经被模型计算过的 token 数 | `Request.__init__`（`vllm/v1/request.py:196`） |
| `num_tokens` | 请求当前已有的 token 总数 = prompt + 已生成输出 | `Request.num_tokens`（`vllm/v1/request.py:337-339`） |
| `num_tokens_with_spec` | `num_tokens + len(spec_token_ids)`，投机解码下包含草稿 token | `vllm/v1/request.py:341-343` |
| `num_scheduled_tokens` | 调度器为一次 step 中每个请求分配的 token 数 | `SchedulerOutput`（`vllm/v1/core/sched/output.py:257`） |
| `token_budget` | 本次调度还能分配多少 token | `scheduler.py:761` 起始值 |

一个请求在某个 step 的「差额」就是：

```
gap = num_tokens_with_spec + num_output_placeholders - num_computed_tokens
```

没有异步调度（async scheduling）与投机解码时，`num_output_placeholders` 与 `spec_token_ids` 都是 0，因此 `gap = num_tokens - num_computed_tokens`。模拟脚本里 `RequestRuntime.gap` 就是这条朴素公式（`ml/vllm/code/12_continuous_batch_sim.py:48-50`）：

```python
# ml/vllm/code/12_continuous_batch_sim.py:41-50（节选）
    @property
    def num_tokens(self) -> int:
        """已存在的 token 总数 = prompt + 已生成输出。"""
        return self.spec.prompt_len + self.generated

    @property
    def gap(self) -> int:
        return self.num_tokens - self.computed
```

调度器每次把这个 `gap` 缩小；当 `num_computed_tokens == num_tokens` 时，模型在这一步的最后一个位置输出 logits，采样出一个新 token，`num_tokens` 增加 1，下一步又产生新的 gap=1。**prefill 和 decode 的区别只在于 gap 的初始值大小，而不是调度器走了另一条分支**。

> **历史背景**：Orca 的 iteration-level scheduling 解决了「每步都能重新组 batch」，但当时 KV cache 仍按连续内存预留，长请求仍然会因显存碎片/预留问题限制并发。vLLM 的 PagedAttention 把 KV cache 切成固定大小 block，使「随时加入、完成即退」在显存层面可行。KV 分页细节见 [Ch 06 — 分页内存模型](./06-paged-memory-model.md) 与 [Ch 09 — PagedAttention 计算与后端接口](./09-paged-attention.md)。

## 一个 step 里发生什么

先不去追 `schedule()` 的 1000 行所有分支，只看主干顺序。V1 `Scheduler.schedule()` 在 `vllm/v1/core/sched/scheduler.py:735`，它的预算初始化在 `:761-764`：

```python
# vllm/v1/core/sched/scheduler.py:761-764（源码摘录）
        token_budget = self.max_num_scheduled_tokens
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        input_budget = self.scheduler_config.max_num_batched_tokens
```

两个预算名字很像，但不是同一件事：

- `token_budget` 的初值是 `max_num_scheduled_tokens`（`scheduler.py:157-161`）。配置里这个值默认等于 `max_num_batched_tokens`（`vllm/config/scheduler.py:54-59`），在投机解码下可以设得更小，因为它只统计调度器「发出的 token」，不包含 worker 随后追加的 draft row。
- `input_budget` 的初值是 `max_num_batched_tokens`（默认 `2048`，`vllm/config/scheduler.py:40,47`）。每个请求实际消耗 `num_new_tokens + draft_slots`（`scheduler.py:1023-1024`），所以它在没有投机解码时与 `token_budget` 同步减少；有投机解码时，它额外为 draft 输入留出位置。

接下来 `schedule()` 做两段扫描，顺序是**先 running，再 waiting**：

1. **先调度 RUNNING**（源码注释就在 `scheduler.py:813`：`# First, schedule the RUNNING requests.`）。循环条件在 `:815`：`while req_index < len(self.running) and token_budget > 0:`。对每个 running 请求（`:845-849`）：
   ```python
   num_new_tokens = (
       request.num_tokens_with_spec
       + request.num_output_placeholders
       - request.num_computed_tokens
   )
   ```
   然后受 `long_prefill_token_threshold`、`token_budget`、`input_budget - draft_slots`、`max_model_len` 等约束裁剪（`:850-863`），再为它申请 KV block（`:918-1001`）。如果 `num_new_tokens == 0`，源码用的是 `continue` 而不是 `break`（`:897-915` 的 NOTE 特意解释了这一点），让后面的低优先级请求还有机会被调度。
2. **再调度 WAITING**（源码注释在 `scheduler.py:1072`：`# Next, schedule the WAITING requests.`）。入口条件是 `if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:`（`:1073`）。它的准入循环会先看 `len(self.running) >= self.max_num_active_reqs` 或 `token_budget <= 0`（`:1105-1108`）；确认还有运行槽位和剩余预算后，peek waiting 队首，计算差额（`:1380`），应用 chunked prefill 限制（`:1409-1420`），申请 KV block（`:1521-1547`）。成功就把请求 append 到 `self.running`（`:1631`），`status = RUNNING`（`:1656`），并加入 `scheduled_new_reqs`。
3. **构造 `SchedulerOutput`**（`:1795-1822`），里面带：
   - `num_scheduled_tokens: dict[str, int]`（step 为每个请求分配多少 token）；
   - `total_num_scheduled_tokens`；
   - `scheduled_new_reqs` 与 `scheduled_cached_reqs`（新请求发全量数据，老请求只发增量）；
   - `preempted_req_ids`、`finished_req_ids` 等控制信息。
4. **调用 `_update_after_schedule`**（`:1855`，定义在 `:1925`），把每个请求的 `num_computed_tokens` 推进 `num_scheduled_tokens` 那么多，并重算 `is_prefill_chunk`。

源码最后有一条与预算有关的兜底断言（`:1706-1707`）：

```python
# vllm/v1/core/sched/scheduler.py:1705-1707（源码摘录）
        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens
```

这条断言也是我们模拟脚本里故意触发预算错误时模仿的对象。

### waiting 与 running 队列分别是什么

`scheduler.py:258-269` 里：

- `self.waiting` 是一个 `RequestQueue`，由 `create_request_queue(self.policy, tally)` 创建。FCFS 策略下它是 `deque`，Priority 策略下它是小顶堆（`vllm/v1/core/sched/request_queue.py:76,132`）。请求按策略排序，排队等待准入。
- `self.running` 是普通的 Python `list`。它按**准入顺序**保存正在跑的请求，没有在每一步重新按「decode 优先」排序。`schedule()` 的 running 循环就是按这个 list 的顺序消费预算的。
- 抢占发生时，被抢占的请求会被 `prepend_request` 放回 waiting 队首（`scheduler.py:1922`），过程中不经过普通队尾排队。

这个顺序差异有一个重要推论：**「decode 优先」是这套扫描顺序与准入时机的结果，而不是调度器显式把 decode 请求挑出来单独排前面**。已经处于 running 的请求（无论它是在 decode 还是在做一个 chunked prefill）会先分预算；waiting 里的新请求只能吃剩余预算。源码里 `long_prefill_token_threshold` 就是为了防止一个已经在 running 的长 prompt 在后续 step 里把预算吃光，而让等待队列一直吃不到（`scheduler.py:796-811`）。这个阈值的默认值是 `0`（关闭），如果要启用以防止长 prefill 饿死别人，需要显式配置，见 `vllm/config/scheduler.py:104-116`。

## 代码：模拟静态批处理 vs 连续批处理

脚本：`ml/vllm/code/12_continuous_batch_sim.py`。它构造 5 个请求，prompt 长度分别为 `12, 4, 20, 8, 6`，输出长度为 `6, 10, 3, 8, 4`，并把 `max_num_batched_tokens` 设为 16、`max_num_seqs` 设为 4。代价模型是显式写出的：

```
每步耗时 = 1.0 + 0.025 * prefill_tokens + 0.004 * decode_tokens
```

这是教学用的假想单位，不是 GPU 实测。固定的 1.0 代表每步的 kernel 启动/调度开销；`prefill_tokens` 系数较大，因为 prefill 是计算受限；`decode_tokens` 系数较小，因为同一 step 内新增一个 decode 行的边际成本低于一个 prefill token。

模拟的连续调度循环遵循 V1 的结构：running 先按顺序拿 token，waiting 再吃剩余预算；请求只有在 `computed == num_tokens` 时才会采样新 token（对应 partial prefill chunk 不产出 token 的语义）。核心状态更新在 `simulate_continuous` 里（`ml/vllm/code/12_continuous_batch_sim.py:175-367`），下面是其中 running 与 waiting 分配的那段（`:240-292`，节选）：

```python
# ml/vllm/code/12_continuous_batch_sim.py:240-263（节选）
        # ---- 第一阶段：running 请求（对应 scheduler.py:813-1028）----
        for req in running_snapshot:
            if budget <= 0:
                break
            gap = req.gap
            if gap <= 0:
                continue
            n = gap if buggy_ignore_chunking else min(gap, budget)
            if not buggy_ignore_chunking:
                budget -= n
            scheduled[req.spec.req_id] = n
            before = req.computed
            req.computed += n
            prompt_tokens_in_step = max(0, min(n, req.spec.prompt_len - before))
            prefill_tokens += prompt_tokens_in_step
            decode_tokens += n - prompt_tokens_in_step

        # ---- 第二阶段：waiting 请求（对应 scheduler.py:1072-1697）----
        admitted: list[RequestRuntime] = []
        while waiting and budget > 0 and len(running) + len(admitted) < max_num_seqs:
            req = waiting[0]
            gap = req.gap
            if not chunked_prefill and gap > budget:
                # 对应 scheduler.py:1411-1418：禁用 chunked prefill 时直接 break
                break
            n = gap if buggy_ignore_chunking else min(gap, budget)
```

实际运行（从仓库根目录）：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/12_continuous_batch_sim.py
```

正常路径的输出（节选，逐字来自本机运行）：

```text
=== 正常路径：同一个请求集合，静态 vs 连续 ===
代价模型: 每步耗时 = 1.0 + 0.025*prefill_tokens + 0.004*decode_tokens
[静态批处理] batch_size=4，5 个请求（固定 batch，padding 到最长）
  wave 1 step  1: prefill padded=80 useful=44 padding=36 cost=3.000
  wave 1 step  2: decode rows=4 useful=4 padding=0 cost=1.016
  ...
  wave 2 step 11: prefill padded=6 useful=6 padding=0 cost=1.150
  wave 2 step 12: decode rows=1 useful=1 padding=0 cost=1.004
  wave 2 step 13: decode rows=1 useful=1 padding=0 cost=1.004
  wave 2 step 14: decode rows=1 useful=1 padding=0 cost=1.004
  完成时间(全部)=16.306 单位 | 平均请求延迟=12.976 | steps=14
  有效 token=76 / 计算 token=125 (padding 浪费 49, 39.2%) | 吞吐=4.66 useful tok/单位
  各请求完成时间: R0=12.144, R1=12.144, R2=12.144, R3=12.144, R4=16.306

[连续批处理] max_num_batched_tokens=16, max_num_seqs=4
  step  1: {'R0': 12, 'R1': 4} total=16/16 prefill=16 decode=0 running=2 waiting=3 cost=1.400
  step  2: {'R0': 1, 'R1': 1, 'R2': 14} total=16/16 prefill=14 decode=2 running=3 waiting=2 cost=1.358
  step  3: {'R0': 1, 'R1': 1, 'R2': 6, 'R3': 8} total=16/16 prefill=14 decode=2 running=4 waiting=1 cost=1.358
  step  4: {'R0': 1, 'R1': 1, 'R2': 1, 'R3': 1} total= 4/16 prefill=0 decode=4 running=4 waiting=1 cost=1.016
  step  5: {'R0': 1, 'R1': 1, 'R2': 1, 'R3': 1} total= 4/16 prefill=0 decode=4 running=3 waiting=1 cost=1.016
  step  6: {'R0': 1, 'R1': 1, 'R3': 1, 'R4': 6} total= 9/16 prefill=6 decode=3 running=3 waiting=0 cost=1.162
  step  7: {'R1': 1, 'R3': 1, 'R4': 1} total= 3/16 prefill=0 decode=3 running=3 waiting=0 cost=1.012
  step  8: {'R1': 1, 'R3': 1, 'R4': 1} total= 3/16 prefill=0 decode=3 running=3 waiting=0 cost=1.012
  step  9: {'R1': 1, 'R3': 1, 'R4': 1} total= 3/16 prefill=0 decode=3 running=2 waiting=0 cost=1.012
  step 10: {'R1': 1, 'R3': 1} total= 2/16 prefill=0 decode=2 running=0 waiting=0 cost=1.008
  完成时间(全部)=11.354 单位 | 平均请求延迟=9.302 | steps=10
  有效 token=76 / 预算容量=160 (token-budget 利用率 47.5%) | 吞吐=6.69 useful tok/单位
  各请求完成时间: R0=7.310, R1=11.354, R2=6.148, R3=11.354, R4=10.346
```

把关键数字拆开核对：

- 5 个请求的「有效 token」= 所有 prompt `12+4+20+8+6=50` + 输出部分 `sum(output_len) - 5 = (6+10+3+8+4) - 5 = 26`（每个请求的首个输出 token 由 prefill 末位采样，不额外占一个 decode token）= 76。
- 静态批处理的计算 token = prefill padded `4*20=80` + wave2 `1*6=6` + decode rows：wave1 为 `4*9=36`，wave2 为 `1*3=3`，合计 `80 + 6 + 36 + 3 = 125`；浪费 `125 - 76 = 49`，占比 `49/125 = 39.2%`。
- 静态总耗时 = wave1 prefill `1.0 + 0.025*80 = 3.000` + 9 个 decode `9 * (1.0 + 0.004*4) = 9.144` + wave2 prefill `1.0 + 0.025*6 = 1.150` + 3 个 decode `3 * 1.004 = 3.012` = `16.306`。
- 连续总耗时 = 10 步各自耗时相加：`1.400 + 1.358 + 1.358 + 1.016 + 1.016 + 1.162 + 1.012 + 1.012 + 1.012 + 1.008 = 11.354`。平均请求延迟 = `(7.310 + 11.354 + 6.148 + 11.354 + 10.346)/5 = 9.302`。
- 连续 token-budget 利用率 = `76 / (10 * 16) = 47.5%`。它没有填满预算不是 bug：step 4-10 时等待队列已经空了，只有若干 decode 请求各需要 1 个 token，预算的剩余部分无人可用。

这组数字说明的是结构差异，而不是某个真实 GPU 的吞吐倍数。在这个模型里，静态批处理平均请求延迟 12.976、连续 9.302（低 28.3%）；有效 token 吞吐 4.66 对 6.69（高 43.5%）；差异主要来自静态批处理的 padding（49/125）和「整批结束才开下一批」（R4 被拖到 16.306）。真实 GPU 上比例会随模型大小、prompt/输出分布、调度参数变化。

### 边界：预算与并发槽位是两把锁

把 `max_num_seqs` 改成 1 再跑，会看到另一个方向的瓶颈：

```text
=== 边界：max_num_seqs=1 时 token budget 大量闲置 ===
  steps=32, 利用率=14.8%, 完成时间=33.354
```

原因很直接：同一时刻只允许 1 个请求在 running，即使 token budget 是 16，它一个 decode step 只用 1 个 token，剩下 15 个预算不能分给 waiting。连续批处理同时受两条约束：

- **token budget**：这一步总共算多少 token；
- **sequence 槽位**（`max_num_seqs` / `max_num_active_seqs`）：这一步最多有多少个请求。

两个上限中更紧的那个决定吞吐。调优时只盯 `max_num_batched_tokens` 而忽略 `max_num_seqs`，会遇到「预算用不完但延迟下不来」的情况。

### 对比：关闭 chunked prefill 会发生什么

chunked prefill 是连续批处理里的关键拼图。V1 的配置默认值是 `enable_chunked_prefill: bool = True`（`vllm/config/scheduler.py:165`），启动时会打印日志（`:393-397`）：

```text
Chunked prefill is enabled with max_num_batched_tokens=2048.
```

（日志文案来自 `vllm/config/scheduler.py:394-396`，`%d` 填的是 `max_num_batched_tokens`。）

关闭它时，waiting 请求如果整个 `num_new_tokens` 放不进当前剩余预算，源码会直接 `break`（`scheduler.py:1411-1418`）：

```python
# vllm/v1/core/sched/scheduler.py:1409-1420（源码摘录）
                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > request_token_budget
                        and not self.is_mm_encoder_only
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, request_token_budget)
```

模拟脚本用 4 个请求（prompt 为 `12, 4, 15, 4`，`max_num_batched_tokens=16`、`max_model_len=16`）对比开关：

```text
=== 对比：关闭 chunked prefill 时的队头阻塞（预算 16，max_model_len 16）===
  chunked_prefill=False: steps=7, 完成时间=7.907
  chunked_prefill=True : steps=4, 完成时间=4.907
  False 的 step 2: step  2: {'A': 1, 'B': 1} total= 2/16 prefill=0 decode=2 running=2 waiting=2 cost=1.008
  True  的 step 2: step  2: {'A': 1, 'B': 1, 'C': 14} total=16/16 prefill=14 decode=2 running=3 waiting=1 cost=1.358
```

关闭时，step 2 里 A、B 各 decode 1 个 token 后还剩 14 个预算；队头 C 的 prompt 是 15，放不下，于是 `break`。排在 C 后面的 D（prompt 4）也一起被挡住——这就是**队头阻塞（head-of-line blocking）**。开启 chunked prefill 后，C 先拿 14 个做一个 chunk，下一步补剩下的 1 个；同一 step 的剩余预算还可以给别的请求用。模拟结果里 7 步降到 4 步。

### 故意把它弄坏

脚本里还准备了三个失败/边界案例（全部真实运行）：

```text
=== 失败案例 1：故意不按 budget 切分，触发预算断言 ===
  BudgetExceededError: total_num_scheduled_tokens=44 > max_num_batched_tokens=16

=== 失败案例 2：非法参数组合 max_num_batched_tokens < max_num_seqs ===
  ValueError: max_num_batched_tokens (2) must be greater than or equal to max_num_seqs (4)

=== 失败案例 3：关闭 chunked prefill 且预算小于 max_model_len ===
  ValueError: max_num_batched_tokens (16) is smaller than max_model_len (24). This effectively limits the maximum sequence length to max_num_batched_tokens and makes vLLM reject longer sequences.
```

它们分别对应源码里的三处校验：

- `scheduler.py:1706-1707`：`assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens`；
- `vllm/config/scheduler.py:415-420`：`max_num_batched_tokens < max_num_seqs` 直接报错；
- `vllm/config/scheduler.py:401-413`：`enable_chunked_prefill=False` 时，`max_num_batched_tokens < max_model_len` 直接报错。

第三条的实际文案在源码里略有不同：源码是 `This effectively limits the maximum sequence length to max_num_batched_tokens and makes vLLM reject longer sequences.`（见 `vllm/config/scheduler.py:406-412`）；模拟脚本对它做了轻微措辞调整，错误条件与触发路径一致。读源码时以源码为准。

## 底层机制：预算、队列与 chunked prefill

把 `schedule()` 的预算流程写成不变量，更容易在脑内执行：

```
入口:
  token_budget = max_num_scheduled_tokens; input_budget = max_num_batched_tokens
  scheduled = {}; running_snapshot = list(running)

第一段（running）:
  for req in running 的顺序:
      若 token_budget <= 0 或 input_budget <= 0: 停止扫描 running
      gap = num_tokens_with_spec + placeholders - num_computed_tokens
      n = min(gap, long_threshold, token_budget, input_budget - draft_slots,
              max_model_len - num_computed_tokens - 1)
      若 n <= 0: 继续下一个 running 请求
      分配 KV blocks（失败则进入抢占循环）; scheduled[req] = n
      token_budget -= n; input_budget -= n + draft_slots

第二段（waiting，前提：第一段没有抢占）:
  while waiting 非空 and token_budget > 0 and len(running) < max_num_active_reqs:
      req = waiting 队首; gap = req.num_tokens - req.num_computed_tokens
      若 disabled chunked 且 gap > min(token_budget, input_budget - draft_slots): break
      n = min(gap, token_budget, input_budget - draft_slots); 若 n <= 0: break
      分配 KV blocks（失败则 break，不抢占）
      waiting.pop; running.append; scheduled[req] = n
      token_budget -= n; input_budget -= n + draft_slots

收尾: assert sum(scheduled.values()) <= max_num_scheduled_tokens
      SchedulerOutput(...); _update_after_schedule(output)
```

几个源码细节值得单独标记：

1. **running 循环里的 `continue`**：当 `num_new_tokens == 0` 时，源码在 `scheduler.py:897-915` 逐条列出可能原因（PP 流水线还没到、async 调度已到 max_tokens、encoder budget 用完、Mamba 对齐、lookahead 窗口等），然后 `req_index += 1; continue`，并注释说明这里「不严格遵循 FCFS，允许低优先级请求被调度」。如果这里误写成 `break`，一个暂不可调度的队首就会堵住后面所有 running 请求。
2. **waiting 循环里的 `break`**：waiting 请求分配 KV block 失败时会 `break`（`scheduler.py:1540-1547`），不会去抢占 running 请求。真正的抢占只发生在 running 循环的 `allocate_slots` 失败循环里（`:918-1001`）。这条边界在 [Ch 14 — 抢占与恢复](./14-preemption-and-recovery.md) 会展开。
3. **`is_prefill_chunk` 的判定**：`_update_after_schedule` 里用 `request.num_computed_tokens < request.num_tokens + request.num_output_placeholders`（`scheduler.py:1943-1945`）判断这个请求是否还没把已知 token 算完。它影响 structured output、draft 跳过、以及下一步是否视为 prefill chunk。这个字段本身不决定「prefill 还是 decode」的调度分支，因为分支只看 gap。
4. **`max_num_encoder_input_tokens` 是另一本预算**：多模态模型的 encoder compute 使用独立预算，在 `Scheduler.__init__` 里由 `MultiModalBudget` 计算（`scheduler.py:315-317`；若纯文本模型没有 `mm_budget` 则为 0）。`schedule()` 里它的初值是 `scheduler.py:774` 的 `encoder_compute_budget = self.max_num_encoder_input_tokens`，与 token budget 分开扣减（`:1053`、`:1679-1680`）。纯文本章节可以先忽略它，但读 `schedule()` 时不要把它当成 token budget 的另一名字。

### 为什么长 prompt 不再阻塞短请求

把静态批处理与 V1 token-budget 调度放在一起比较：

| 场景 | 静态批处理 | V1 token budget |
| --- | --- | --- |
| 长 prompt 在 batch 中 | 整个 batch 的 prefill 步按最长 prompt padding 一起算 | prompt 被切成 chunk，每次只占当前 step 的剩余预算 |
| 短请求在长 prompt 之后到达 | 等整批结束 | 下个 step 若 running 消费后仍有预算，就能准入；或等长 prefill 被 chunk 间隔 |
| 已完成请求的槽位 | 占用到整批结束 | 完成即释放，下一 step 可复用 |
| decode 与 prefill 混合 | 通常分阶段，padding 对齐 | 同一 step 可以既有 decode token 又有 prefill chunk |
| 队头长 prompt 影响 | 显著：整批等待 | 受 chunk 大小与 `long_prefill_token_threshold` 控制 |

不过要把「不再阻塞」说准确：**chunked prefill 把阻塞从「整个请求生命周期」缩短为「一个 step 的预算份额」**，并没有消灭竞争。一个已经进入 running 的长 prefill 在后续 step 仍排在后来准入的 waiting 请求之前消费预算；如果它的 chunk 很大，新请求可能要等到长 prefill 的某个 chunk 结束后才有剩余预算。`long_prefill_token_threshold`（默认 0，按需配置）与 `long_prefill_token_threshold_adaptive`（默认 False，`vllm/config/scheduler.py:112-116`）就是给这种场景设的上限。真正的公平性策略（priority/FCFS、排队顺序、准入控制）在 [Ch 15 — 请求生命周期与队列策略](./15-request-lifecycle-and-queues.md) 展开。

## 对比与取舍

### 三种批处理形态

| 维度 | 静态批处理（HF 风格） | 连续批处理（vLLM token budget） | V1 进一步统一 |
| --- | --- | --- | --- |
| 调度单位 | 请求 batch | iteration（step） | step + token budget |
| prefill/decode 相位 | 显式分阶段 | 可混合，仍常以请求状态区分 | 无相位，只看 `num_computed_tokens` gap |
| 新请求加入 | 整批结束后 | 每个 step 的剩余预算 | running 循环后 waiting 循环准入，受槽位限制 |
| padding | prompt 与输出都 padding | 不按最长请求 padding（同一步 token 数由 budget 分配） | 同左；变长由 attention metadata 支持 |
| KV 内存 | 连续预留 | 分页 block（PagedAttention） | 由 `KVCacheManager` 管理，支持前缀缓存、混合模型 |
| 主要旋钮 | batch size | `max_num_batched_tokens`、`max_num_seqs` | 再加 `max_num_scheduled_tokens`、`long_prefill_token_threshold` |

V1 放弃「固定 prefill/decode 相位」换来了更统一的状态机和更好的混合能力，也带来了新的阅读成本：`schedule()` 里要处理 chunk 边界、prefix cache 命中、speculative token、encoder input、KV connector、PP/DP/async 调度等分支。对只做单机文本、无 spec decode、无多模态的读者，可以先把这些分支当成旁路，抓住 `running -> waiting -> SchedulerOutput -> _update_after_schedule` 的主干，再看 [Ch 13 — V1 Scheduler 源码精读](./13-v1-scheduler-source.md) 的逐段拆解。

### 为什么没有把 prefill 与 decode 分成两个独立调度器

一个自然的替代方案是保留两个队列、两套 batch，每 step 先跑 decode batch 再跑 prefill batch（或反过来）。V1 没有这样做，原因可以从机制推出来：

- **chunked prefill** 让一个 prefill 可以跨多个 step，用固定 prefill batch 需要维护「半成品 prefill」的状态；
- **prefix caching** 让新请求可能带着 `num_computed_tokens > 0` 进入，让「prefill 从 0 开始」的假设失效；
- **speculative decoding** 让一个 decode 请求一次比较多个 token，decode 不再是「每个请求固定 1 token」；
- **混合 KV cache**（滑动窗口、Mamba/SSM 等）让 token 级调度与 KV 管理需要更细的配合（见 [Ch 10 — 混合 KV cache 管理](./10-hybrid-kv-cache.md)）。

这些功能的共同需求都是：「给这个请求分配 n 个待计算 token，再把 KV 块分配给它」。V1 抽成统一 token budget 后，一个循环覆盖所有情况；代价是调度器需要知道每个请求的 `num_computed_tokens` 与 token 结构，而 worker 也需要用 `SchedulerOutput` 里的差异信息重建 batch。取舍就是**调度器复杂度换取功能正交与显存利用率**。

## 踩雷集锦

1. **错误直觉**：`max_num_batched_tokens` 是每个 step 必须填满的目标。  
   **正确认识**：它是上限。没有足够请求时预算会闲置；模拟里 step 4-10 的 `total` 只有 2-4/16。把「利用率 47.5%」当成调度器浪费，会误判负载不足与调度低效。

2. **错误直觉**：开了 chunked prefill，decode 就在任何情况下都优先于所有 prefill，长 prompt 不会挡住新请求。  
   **正确认识**：`schedule()` 先扫 running、再扫 waiting。已经在 running 里的 chunked prefill 仍会在后续 step 里排在后来准入的请求之前消费预算；`long_prefill_token_threshold` 默认 0（不设上限）。文档说的「prioritizes decode requests」是策略描述，实际效果依赖 running 的准入顺序与阈值设置，读源码时要按 `scheduler.py:813-1028` 与 `:1072-1697` 的先后顺序理解。

3. **错误直觉**：padding 浪费主要来自 prompt 长度不一致。  
   **正确认识**：输出长度不一致同样导致 padding。模拟里静态批处理 49 个浪费 token 中，有 13 个来自 decode 阶段：早完成的请求仍占着 batch 行，后续 decode step 还在为它跑前向。

4. **错误直觉**：关闭 chunked prefill 只是让长 prompt 慢一点。  
   **正确认识**：关闭后，waiting 队头请求放不进当前剩余预算就 `break`（`scheduler.py:1411-1418`），会堵住后面更短的请求（队头阻塞）。此外 startup 校验要求 `max_num_batched_tokens >= max_model_len`（`vllm/config/scheduler.py:401-413`）；若某平台因模型原因强制关闭 chunked prefill（例如非 GPU 平台的 MLA 模型，`vllm/platforms/cpu.py:563-568`），它会同时把预算抬到至少 `max(max_model_len, DEFAULTS)`。

5. **错误直觉**：`max_num_seqs` 只影响显存和模型运行器缓冲区，与调度效率关系不大。  
   **正确认识**：它是 running 槽位上限。模拟里 `max_num_seqs=1` 时 token budget 利用率掉到 14.8%，完成时间从 11.354 涨到 33.354；同时配置校验要求 `max_num_batched_tokens >= max_num_seqs`（`vllm/config/scheduler.py:415-420`）。调参时要把 token budget 与并发槽位一起看。

6. **错误直觉**：`num_tokens` 就是 prompt 长度。  
   **正确认识**：`num_tokens` 是 `len(prompt_token_ids) + len(output_token_ids)`（`vllm/v1/request.py:338-339`）。decode 阶段它随着输出不断增长；chunked prefill 与抢占恢复的差额计算都用 `num_tokens`（或带 spec 的 `num_tokens_with_spec`），不是 `num_prompt_tokens`。

## 进阶：再往深一层

### `long_prefill_token_threshold` 的计算方式

源码里这个阈值并不是直接取配置值就用。`scheduler.py:801-811` 会先算：

```python
long_prefill_token_threshold = (
    self.scheduler_config.long_prefill_token_threshold
    if self.scheduler_config.enable_chunked_prefill and num_eligible_reqs > 1
    else 0
)
if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:
    long_prefill_token_threshold = max(
        long_prefill_token_threshold, input_budget // num_eligible_reqs
    )
```

三个条件要记住：

- `enable_chunked_prefill` 为 False 时阈值被置 0；
- 只有 `num_eligible_reqs > 1`（running + waiting 总数大于 1）时才启用，避免唯一请求被无谓切碎；
- 自适应模式取 `max(配置阈值, input_budget // 候选请求数)`，也就是把阈值抬高到至少平均份额，避免切得过细导致请求延迟反而变高。

在 running 循环里阈值对 `num_new_tokens` 做上限（`:850-851`），在 waiting 循环里也做上限（`:1406-1407`）。注意：它**只限制每次调度的 token 数**，不会改变优先级顺序；如果队列里压根没有别的请求，限了也没意义，源码因此在 `num_eligible_reqs == 1` 时直接关闭阈值。

### `max_num_scheduled_tokens` 与投机解码

前面提到 `token_budget` 的初值是 `max_num_scheduled_tokens`，而 `input_budget` 的初值是 `max_num_batched_tokens`。在普通生成下两者相等；开启投机解码后，worker 可能在某些请求后面追加 draft 输入行，这些行不来自调度器发出的 `num_scheduled_tokens`，而来自 `spec` 的 `max_num_new_slots_for_drafting`（`vllm/config/speculative.py:2081-2089`）。因此：

- 调度器发出的总量受 `max_num_scheduled_tokens` 限制；
- 真正送进模型前向的 token 输入（含 draft 追加）受 `max_num_batched_tokens` 限制；
- 读 `schedule()` 时看到 `min(num_new_tokens, token_budget, input_budget - draft_slots)`（`:852-854`）和 `input_budget -= num_new_tokens + draft_slots`（`:1024`），就是这两本账的区别。

投机解码在 [Ch 16 — 投机解码](./16-speculative-decoding.md) 展开；这里掌握它为什么让两个预算名字分开即可。

### 异步调度与流水线并行的影响

如果你在 `schedule()` 里看到 `num_output_placeholders`、`current_step < request.next_decode_eligible_step`（`:820-831`）、`defer_prefills`（`:790-794`、`:833-837`）等分支，它们是异步调度、流水线并行（PP）和数据并行（DP）预填充均衡的产物。核心思路仍是 token 预算与 gap 追踪，只是在时间线上提前调度下一步（用 placeholder 表示还没从 GPU 回来的可见 token）。这些路径默认在单卡同步推理下不激活，阅读时可以先把它们跳过，等读到执行与并行章节再回来对照。

## 动手练习

1. **跑通基线**：在仓库根目录运行
   ```bash
   .scratch/vllm-env/bin/python ml/vllm/code/12_continuous_batch_sim.py
   ```
   确认静态 16.306、连续 11.354、`max_num_seqs=1` 的 32 步 33.354 都能复现；把输出和上面正文里的数字逐一对照。
2. **改变请求分布**：把 `specs` 里的 `output_len` 改成 `[2, 2, 2, 2, 2]`，再运行。记录静态与连续的平均请求延迟、padding 浪费、吞吐各变化了多少，并解释为什么此时静态批处理的劣势变大或变小。
3. **撞一次预算上限**：把 `budget=16` 改成 `budget=4`、保持 `max_num_seqs=4`。观察 `ValueError` 是否触发；再改成 `budget=16, max_num_seqs=2`，看连续批处理的完成时间与利用率。
4. **打开/关闭 chunked prefill**：把 `main()` 里 `chunked_prefill=False` 的对比实验的参数改一改（例如把 C 的 prompt 改成 17），观察队头阻塞的变化；再思考 `long_prefill_token_threshold` 应该设多少才能让 D 更早被准入（可以先手动在模拟里实现阈值裁剪，再对照 `scheduler.py:796-811`）。
5. **扩展模拟**：在 `simulate_continuous` 里加入 `long_prefill_token_threshold` 参数，按 `scheduler.py:850-851` 与 `:1406-1407` 的位置裁剪 `n`，并用一个长 prompt + 若干短请求的例子验证阈值是否降低了短请求完成时间。

## 本章重点整理

- **step = 一次 token 预算分配**：`token_budget = max_num_scheduled_tokens`（默认等于 `max_num_batched_tokens`），每个请求按 gap 拿 token，直到预算用尽或请求/槽位为空。
- **没有固定 prefill/decode 相位**：调度只看 `num_computed_tokens` 与 `num_tokens_with_spec` 的差额（`scheduler.py:737-746`）；chunked prefill、prefix caching、speculative decoding 都复用同一套差额计算。
- **两段扫描顺序**：先 running（`scheduler.py:813`），再 waiting（`:1072`）；waiting 准入还受 `max_num_active_reqs` 与剩余 token budget 双重限制；本步发生抢占时跳过 waiting 准入（`:1073`）。
- **两条预算与两个上限**：`max_num_scheduled_tokens` 约束调度器发出的 token 数，`max_num_batched_tokens` 约束模型前向输入（含 draft slots）；`max_num_seqs` 约束并发请求槽位，且配置校验要求 `max_num_batched_tokens >= max_num_seqs`。
- **chunked prefill**：`enable_chunked_prefill` 默认 True（`vllm/config/scheduler.py:165`），长 prompt 按剩余预算分块；关闭时 waiting 请求放不下就 break，造成队头阻塞，且要求 `max_num_batched_tokens >= max_model_len`。
- **连续批处理的收益来自结构**：padding 减少、槽位即时复用、prefill 与 decode 可以混合；模拟里平均请求延迟 12.976 → 9.302、有效 token 吞吐 4.66 → 6.69（教学假想单位，非 GPU 实测）。
- **长 prompt 不会永远阻塞，但也没有被消灭**：它把阻塞限制到 chunk 粒度；已经进入 running 的 chunked prefill 仍可能先于后来请求吃预算，`long_prefill_token_threshold` 是可选缓解旋钮（默认 0）。

## 自我检核

- [ ] 不看笔记，能否用 `num_computed_tokens` 和 `num_tokens_with_spec` 写出 V1 调度器「一步要分配多少 token」的公式？chunked prefill 的中间块为什么不会采样输出 token？
- [ ] 如果面试官问「V1 为什么没有 prefill 和 decode 两个阶段」，你会怎样用统一差额、chunked prefill、prefix caching、speculative decoding 四点回答？
- [ ] `max_num_batched_tokens` 与 `max_num_scheduled_tokens` 有什么区别？没有投机解码时它们为什么相等？
- [ ] 为什么 `max_num_seqs=1` 时 token budget 利用率会很低？如果想把预算利用率提上去，应该先动哪个旋钮，代价是什么？
- [ ] 关闭 chunked prefill 时，waiting 队头一个放不下的长 prompt 会怎样影响后面的短请求？源码里哪一行 `break` 导致了这个行为？
- [ ] 静态批处理里，已完成的请求为什么仍然造成浪费？在模拟中这部分浪费是 prefill 还是 decode 贡献的，各是多少？

## 延伸阅读

1. **Orca: A Distributed Serving System for Transformer-Based Generative Models（OSDI 2022）**  
   读哪里：第 3 节 iteration-level scheduling、第 4 节 selective batching，PDF <https://www.usenix.org/system/files/osdi22-yu.pdf>。学什么：连续批处理的原始动机与调度器设计。前提：知道自回归解码基本流程，不需要读过 vLLM。

2. **Efficient Memory Management for Large Language Model Serving with PagedAttention（SOSP 2023）**  
   读哪里：第 3-4 节（PagedAttention 与 vLLM 内存/调度），论文 <https://arxiv.org/abs/2309.06180>。学什么：连续批处理与分页 KV 管理的组合，以及早期 preemption/recomputation 讨论。前提：读过 [Ch 06 — 分页内存模型](./06-paged-memory-model.md) 或了解逻辑块/物理块；论文 V0 细节与本书 V1 有差异。

3. **Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve（OSDI 2024）**  
   读哪里：第 3-4 节（chunked prefill 与 stall-free batching），<https://arxiv.org/abs/2403.07815>（OSDI PDF：<https://www.usenix.org/system/files/osdi24-agrawal.pdf>）。学什么：chunked prefill 如何同时影响 TTFT/ITL 与吞吐。前提：理解本章 token budget 与 prefill/decode 差异；论文调度器与 V1 不完全相同。

4. **vLLM 官方文档（v0.35.0）— Chunked Prefill**  
   读哪里：<https://docs.vllm.ai/en/v0.35.0/configuration/optimization.html#chunked-prefill>（源文件 <https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/configuration/optimization.md>）。学什么：官方对默认行为、`max_num_batched_tokens` 调参与 ITL/TTFT 取舍的说明。前提：能读英文文档，先看本章「一个 step 里发生什么」。

5. **vLLM V1 架构总览（v0.35.0）— Scheduler 小节**  
   读哪里：<https://docs.vllm.ai/en/v0.35.0/design/arch_overview.html#scheduler>（源文件 <https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/design/arch_overview.md>）。学什么：调度器在 EngineCore 中的位置、FCFS/Priority 与 preemption 的总览。前提：先读 [Ch 04 — vLLM V1 全景架构](./04-v1-architecture-map.md)。

6. **vLLM V1: A Major Upgrade to vLLM's Core Architecture（2025-01-27）**  
   读哪里：<https://blog.vllm.ai/2025/01/27/v1-alpha-release.html>。学什么：V1 重写调度与执行路径的背景、统一 token budget 的设计动机。前提：知道 V0 已弃用；博客作为历史背景，行为以 v0.35.0 源码为准。

→ [Ch 13 — V1 Scheduler 源码精读](./13-v1-scheduler-source.md)
