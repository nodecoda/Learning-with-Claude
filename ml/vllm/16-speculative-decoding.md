# Ch 16 — 投机解码：草稿、验证与调度记账

> **目标**：解释投机解码（speculative decoding）为什么能在不改变目标模型输出分布的前提下减少 decode 步数；把 0.35.0 V1 调度器里的草稿槽位、`scheduled_spec_decode_tokens`、回退记账与结构化输出的交叉讲清楚；用纯 Python 模拟量化接受率、加速比边界、拒绝采样与拒绝回退。
> **环境**：vLLM 0.35.0（V1 引擎，源码 commit `4cc0dd4`，路径相对 `.scratch/vllm-src-v0.35.0/`）；本机 Python 3.14.4、i7-7700、无 CUDA 可用设备（GTX 1050 compute capability 6.1 低于 vLLM 要求的 7.5）。模拟脚本 `ml/vllm/code/16_spec_decode_sim.py` 是纯 Python，不启动引擎；文中所有数字都来自该脚本或源码，不是 GPU 实测。凡是 GPU 验证 kernel 与性能结论，均标 `guided`。

## 为什么需要这个？

自回归 decode 有一个结构性矛盾：每一步只生成一个 token，却要把模型权重和整段 KV cache 从显存搬一遍。当 batch 较小、GPU 还没被填满时，这一步是典型的显存带宽受限（memory-bound）：算力大量闲置，延迟由「把权重和 KV 读出来」决定。把 batch 拉大可以摊薄权重读取，但会抬高单请求的 token 延迟（TPOT）与 KV 压力；在低到中等 QPS 的在线服务里，未必总能靠堆 batch 解决问题。

投机解码换了一个方向：用便宜的草稿（draft）先猜出接下来 K 个 token，再让目标模型（target）在一次前向里并行验证这 K 个位置，外加一个奖励（bonus）或修正位置。如果猜得准，一步目标前向就能产出多个 token；如果猜错，目标模型会给出正确的修正 token，至少也产出 1 个。关键在于：**验证不是简单比较字符串是否相等，而是通过拒绝采样（rejection sampling）保持目标模型的输出分布**。

从 V1 引擎的视角看，投机解码远不只是采样器里的一个开关：

1. **调度器要预留预算**：除了每个 decode 请求本来要算的一个 token，还要给草稿输入、草稿验证留出槽位。
2. **`SchedulerOutput` 要携带草稿**：`scheduled_spec_decode_tokens` 把每个请求本步要验证的草稿 token 列表交给 worker。
3. **输出回来要对账**：被拒绝的草稿位置从未真正进入已提交上下文，调度器必须回滚 `num_computed_tokens`；否则下一步会跳过位置或把错误 token 当成历史。
4. **与结构化输出、chunked prefill 交叉**：prefill chunk 不产生采样 token，草稿会被丢弃；grammar 可能判定草稿非法，调度器要在验证前裁剪。
5. **收益依赖负载**：草稿模型自身的计算、验证 K+1 行的计算、动态 K 策略、高并发下的 compute-bound 反转，都会改变「是否值得」的答案。

如果只记住「投机解码 = EAGLE / n-gram 加速」，就会在排查吞吐下降、上下文错位、grammar 与草稿冲突时失去抓手。本章沿着「方法 → 调度 → 验证 → 记账」四条线读源码，并用模拟脚本把收益边界量化出来。

> 如果你对每步 token budget、`num_computed_tokens` 与 `_update_after_schedule()` 还不熟，先回看 [Ch 12 — 连续批处理与 iteration 级调度](./12-continuous-batching.md) 与 [Ch 13 — V1 Scheduler 源码精读](./13-v1-scheduler-source.md)。

## 先建立直觉

### 一步目标前向能产出几个 token

先看没有投机解码的时间轴。每个 decode step 目标模型前向一次，采样一个 token：

```
step 1        step 2        step 3        step 4
target → t1   target → t2   target → t3   target → t4      4 次目标前向，产出 4 个 token
```

现在设 K=3。草稿模型先给出 `d1, d2, d3`，目标模型把「已提交前缀 + d1 + d2 + d3」一次前向，得到 4 个位置的分布（最后一个位置用于奖励 token）：

```
草稿:                d1      d2      d3
目标一次前向验证:    p1      p2      p3      p4
                     │       │       │       └─ 若 d1,d2,d3 全接受，从 p4 采 bonus token
                     └─ 从 p1 校验 d1；若拒绝，p1 的残差分布给出修正 token并停止
```

验证规则按位置顺序进行：

- 设草稿在第 i 个位置给出的分布为 `q_i`，目标分布为 `p_i`，草稿 token 为 `d_i`。若采用概率草稿，则以概率 `min(1, p_i(d_i) / q_i(d_i))` 接受 `d_i`。
- 一直接受到第一个拒绝位置 j。前 j-1 个草稿被接受；在位置 j 从残差分布 `norm(max(0, p_j - q_j))` 采样一个修正 token，后面的草稿全部丢弃。
- 如果 K 个草稿全部接受，再从目标模型第 K+1 个位置采样一个 bonus token。

因此一次目标前向的产出范围是 **[1, K+1]** 个 token：最差是第一个草稿就被拒绝，仍得到一个正确的修正 token；最好是全部接受并拿到 bonus。上面这个流程依赖两个前提：草稿分布 `q` 能拿到（概率草稿），以及目标模型能对多个位置并行打分。vLLM 也支持贪心草稿（greedy draft）下的 target-only acceptance 变体，由 `draft_sample_method` 控制（`vllm/config/speculative.py:686`，默认 `"greedy"`）；两类路径的细节分支在 `rejection_sampler_utils.py` 里，本章先以概率模型建立直觉。

一个容易误解的点：**投机解码不保证「更快」**。它只是把「多次目标前向」换成「一次目标前向 + K 份验证计算 + 草稿计算」。能否更快取决于：接受率 p、草稿成本、验证额外行的成本、当前 batch 大小，以及目标是 memory-bound 还是 compute-bound。

### 收益的粗粒度公式

把模型简化成两个成本系数：

- 目标模型验证 K 个草稿要多算 K 行，每行让本步成本增加 `alpha`；
- 草稿模型每个 token 的成本为 `beta`（相对一次目标 decode 步）；
- 每个草稿被独立接受的概率为 `p`。

一次目标验证步的期望产出是 `E(K, p) = 1 + p + p^2 + ... + p^K`，本步成本约为 `1 + (alpha + beta) * K`。于是期望加速比为：

```
speedup(K, p) = (1 + p + p^2 + ... + p^K) / (1 + (alpha + beta) * K)
```

当 `p` 高且 `alpha + beta` 小时，增大 K 能拿到明显收益；当 `p` 低时，`p^i` 衰减很快，分子很快接近 1，分母却线性增长，多提草稿只会更慢；当 `alpha` 随并发变高（目标前向从 memory-bound 变成 compute-bound）时，即使接受率不低，收益也可能消失。接下来的脚本就把这个边界算出来。

## 方法地图：草稿从哪里来

0.35.0 的 `docs/features/speculative_decoding/` 提供多种方法。按「草稿来源与额外成本」分组：

| 方法 | 草稿来源 | 额外模型/权重 | 适用与备注 |
| --- | --- | --- | --- |
| n-gram | 在 prompt 里查匹配的 n-gram 续写 | 无 | 轻量；重复模式（代码、模板、长 prompt）下有效；文档将其归为中等收益 |
| suffix decoding | 在 prompt、本请求历史与共享语料里做后缀匹配 | 无 | 同上；语料跨请求共享，可用 `suffix_decoding_corpus_tokens` 关闭 |
| draft model | 独立的小自回归草稿模型 | 有，需要草稿 KV cache | 需要词表与目标一致；调度器要为自回归草稿输入多留一个槽位 |
| EAGLE / EAGLE3 | 用目标模型的隐藏状态驱动草稿头 | 需要训练好的 EAGLE 草稿模型 | 文档列为通用强收益方法；草稿计算在 GPU 上，标 `guided` |
| MTP | 目标模型自带的原生多 token 预测头 | 无独立通用草稿模型 | 例如 Gemma 4 assistant 走 `method: "mtp"`；模型本身必须支持 |
| DFlash / DSpine / DFly / FLy 等 | 专用草稿/验证算法 | 视方法而定 | 部分在独立 query pass 中草稿，不占目标 batch 的行；属于 0.35.0 的新路径，细节以对应文档为准（`guided`） |

两种配置层面的调节器值得单独记住：

- **动态投机解码（Dynamic SD）**：`num_speculative_tokens_per_batch_size` 用区间指定不同并发下的 K，例如 `[[1, 64, 3], [65, 128, 1], [129, 512, 0]]`（`docs/features/speculative_decoding/dynamic_speculative_decoding.md`）。调度器把它展开成按 batch size 索引的密集查找表（`vllm/v1/spec_decode/dynamic/utils.py`），在组装 `SchedulerOutput` 时按本步已调度请求数取 K（`scheduler.py:1790-1793`）。文档特别指出：MoE 模型在数据并行（DP）下，各 rank 独立调度但需要同步步调，动态 K 可能让 rank 选到不同的 K 导致集合通信死锁或分歧，因此 vLLM 会自动禁用该调度表并回退到静态 K（`dynamic_speculative_decoding.md` 的 Limitations）。
- **自适应验证（Adaptive Verification）**：0.35.0 新增，默认关闭，通过 `enable_adaptive_verification` 开启。它按每个（请求，位置）的「存活概率」和启动时 profile 出的成本模型，决定每步实际验证多少草稿槽位；高并发时宁可少验证，避免无效草稿挤占真实 token 的计算（`docs/features/speculative_decoding/adaptive_verification.md`）。它要求 full cudagraph，且不支持 LoRA 与流水并行；这些是 GPU 侧能力，标 `guided`。

> suffix decoding 的共享语料有一个常被忽略的隔离含义：默认最多保留 100 万 token 的已完成响应，且不区分 `cache_salt` 或 LoRA adapter，任何请求都可能从别的请求的输出里起草。草稿不会改变目标分布，但会影响接受率与解码速度；对请求间隔离敏感或需要可复现的 seeded sampling 时，文档建议设置 `suffix_decoding_corpus_tokens: 0`，并关闭 adaptive verification。

## V1 调度器里的投机解码

### 配置校验与槽位预算

`SpeculativeConfig` 要求 `num_speculative_tokens` 存在且大于 0，否则在初始化阶段抛出 `ValueError`（`vllm/config/speculative.py:1960-1972`）。如果草稿模型自带词表，`verify_equal_vocab_size_if_draft_model()` 会检查目标与草稿的词表大小是否一致，不一致时抛出 `ValueError`（`vllm/config/speculative.py:2063-2079`），避免草稿 token 在目标词表里越界。

调度器相关的是 `max_num_new_slots_for_drafting`（`vllm/config/speculative.py:2081-2090`）。它表示每个 decode 请求除自身那一行之外，还需要额外预留多少「输入槽位」：

- 对标准的自回归草稿模型（`method: "draft_model"`），`StandaloneARSpeculatorConfig.max_num_new_slots_for_drafting` 返回 `1`，注释写的是「自回归草稿输入保留一个未切片的 token」（`vllm/v1/worker/gpu/spec_decode/standalone_ar/config.py:24-27`）。
- DFlash/DSpark 这类在独立 query pass 草稿的方法，默认返回 `0`，不为目标 batch 增加行（`speculator_config.py:167-171`）。
- n-gram、suffix 等无独立草稿前向的方法也不会占这一额外槽位。

`Scheduler.schedule()` 一开始取 `draft_slots = spec.max_num_new_slots_for_drafting`（`scheduler.py:763`），随后在几处预算检查里都把它算进去：

- running 段：每个请求扣 `input_budget -= num_new_tokens + draft_slots`（`scheduler.py:1024`）；
- running 段上限：`num_new_tokens = min(num_new_tokens, token_budget, input_budget - draft_slots)`（`scheduler.py:852-854`）；
- waiting 段：`if input_budget <= draft_slots` 就不再准入（`scheduler.py:817`、`1126`），且新请求可用预算为 `min(token_budget, input_budget - draft_slots)`（`scheduler.py:1369`）。

这解释了为什么开启投机解码后，同样的 `max_num_batched_tokens` 可能容纳更少的并发请求：`token_budget` 按「目标模型要处理的 token 数」结算，`input_budget` 还要为草稿输入额外留行。

### `scheduled_spec_decode_tokens`：调度器到 worker 的草稿清单

`SchedulerOutput` 里的字段 `scheduled_spec_decode_tokens: dict[str, list[int]]`（`vllm/v1/core/sched/output.py:264`）以请求 ID 为键，值是本步要验证的草稿 token ID 列表；没有草稿的请求不出现在字典里。

running 请求的草稿清单在 `scheduler.py:1031-1046` 生成：

```python
# vllm/v1/core/sched/scheduler.py:1029-1046（源码摘录，18 行）
            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    spec_token_ids = request.spec_token_ids
                    if len(spec_token_ids) > num_scheduled_spec_tokens:
                        spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
                    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []
```

读法分两层：

1. **预算层**：running 段的 `num_new_tokens` 来自 `request.num_tokens_with_spec + placeholders - num_computed_tokens`（`scheduler.py:845-849`），其中 `num_tokens_with_spec = len(all_token_ids) + len(spec_token_ids)`（`vllm/v1/request.py:342-343`）。也就是说，草稿 token 在调度时就被当成「待算的 token」计入了 token budget。
2. **形状层**：`num_scheduled_spec_tokens` 用「本步调度的 token 数 + 已算 token 数 - 已提交 token 数 - 输出占位」反推本步预算里还容得下多少个草稿位置。稳态 decode 下，已提交但尚未计算的位置通常有 1 个，所以若本步调度 1+K 个 token，这里正好得到 K；预算不足时会截断草稿列表。随后清空 `request.spec_token_ids`，等本步输出回来后再由 `update_draft_token_ids` 填入下一轮的草稿。

对于**新准入的 decode 请求**，调度器还会做一步 cudagraph 对齐的 padding（`scheduler.py:1382-1405`）：当启用静态投机解码（`num_spec_tokens > 0` 且 `dynamic_sd_lookup is None`）、没有 prefill 请求参与、且新请求本步只需 1 个 decode token 时，调度器把 `num_new_tokens` 设为 `1 + num_spec_tokens`，并在 `scheduled_spec_decode_tokens[req_id]` 里放入 `[-1] * num_spec_tokens` 作为占位（`scheduler.py:1662-1666`）。前提是这次 padding 后 `num_computed_tokens + padded_num_tokens + num_sampled_tokens_per_step <= max_model_len`；如果预算不够，调度器宁可本步不调度该请求，也不发一个形状不齐的 batch。这里的 `-1` 是哨兵值，不是合法 token ID；后续结构化输出裁剪与统计逻辑都要识别它。

### 草稿生命周期的另一头：`update_draft_token_ids`

worker 在一步验证之后，可能继续为下一轮产生草稿，通过 `DraftTokenIds` 送回调度的 `Scheduler.update_draft_token_ids()`（`scheduler.py:3140-3159`）：

- 请求不存在或已结束：忽略。
- `request.is_prefill_chunk`：丢弃草稿并清空 `request.spec_token_ids`；非最终 prefill chunk 没有采样 token，草稿不会被验证。
- 其余情况：把草稿交给 `structured_output_manager.trim_spec_tokens(request, spec_token_ids)`，先去掉 `-1` padding，再用 grammar 校验合法前缀；非法草稿会被裁剪掉。

当草稿来自同步输出路径时，还有 `update_draft_token_ids_in_output()`（`scheduler.py:3161-3186`）：它把草稿裁到本步已调度的槽位数，再用 `-1` 补齐到原槽位数，以保持 `scheduled_spec_decode_tokens` 的形状稳定；注释明确说，grammar 非法位置由 rejection sampling 处理。两条路径的共同点是：**调度器在把草稿交出去之前，会先与结构化输出对齐**；这一点在 Ch 17 还会从 grammar bitmask 的角度再看一次。

另外，`_drafts_unused()`（`scheduler.py:536-577`）判断某请求本步之后提出的草稿是否必然用不上：非最终 prefill chunk、或本步会生成最后一个输出 token（达到 `max_tokens`）时，草稿不会被下一步验证。当本步所有已调度请求都满足该条件时，model runner 可以跳过草稿前向，直接按 K=0 处理。这是 0.35.0 为避免「白算草稿」加的一条优化路径，GPU 侧的具体执行逻辑标 `guided`。

## 一次验证步与拒绝采样

### 数学保证：为什么输出分布不变

先看单 token 的标准拒绝采样。目标分布 `p`，草稿分布 `q`，从 `q` 采出 `x` 后：

```
接受 x 的概率:  a(x) = min(1, p(x) / q(x))
若拒绝，从残差分布 r(y) = max(0, p(y) - q(y)) / sum_z max(0, p(z) - q(z)) 采样
```

总接受率是 `sum_x q(x) * min(1, p(x)/q(x)) = sum_x min(p(x), q(x)) = 1 - TV(p, q)`，其中 TV 是总变差距离。被拒绝时的残差分布恰好补上 `p - min(p, q)` 的差额。两步合起来得到的目标分布正是 `p`：

```
P(输出 y) = q(y) * min(1, p(y)/q(y)) + [1 - sum_x min(p(x), q(x))] * r(y) = p(y)
```

多 token 版本把同样的逻辑按位置串起来：在接受前缀的条件下，对第 i 个草稿做一次 `p_i/q_i` 的接受判断；第一个拒绝处从残差采样修正 token 并终止；全部接受时从第 K+1 个位置采 bonus。注意这里有一个容易写错的分支：**拒绝后的回退必须从残差分布采样，不能直接从 `p` 采样**；直接从 `p` 采会把高概率区域放大两次，破坏无偏性。

### vLLM 的 GPU 验证路径（`guided`）

本机没有满足 vLLM 要求的 CUDA 设备，下面只根据 0.35.0 源码说明调用链，未在本机 GPU 上运行：

- `RejectionSampler` 定义在 `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:152`。入口 `__call__`（`:432-483`）先收集草稿 token 与位置，调用 `_verify_in_chunks`（`:317`）分块验证，最后由 `get_num_sampled_and_rejected(...)` 算出 `num_sampled` 与 `num_rejected`，返回 `SamplerOutput`。
- `_verify`（`:263-315`）先执行 `self.sampler.apply_sampling_params(...)`，把采样参数（温度、top-p/top-k 等）应用到 logits 上，再调用 `rejection_sample(...)`（`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:1128`）。`rejection_sample` 接收目标 logits、可选草稿 logits cache、`draft_sampled`、`cu_num_logits`、位置、请求索引映射、温度、种子与草稿步数等参数；贪心草稿与概率草稿的接受分支都在这个文件里。
- 分块（`_verify_in_chunks`）与 logits 行数、词表大小有关，避免一次性构造过大的中间张量；具体内存与 kernel 行为需要 GPU 环境确认，标 `guided`。

一个与本机 CPU 相关的提醒：上述代码路径位于 `gpu` 目录下，不代表 CPU 上能运行投机解码的 GPU kernel；本章的模拟脚本与调度记账可以在 CPU 上验证，但真实验证 kernel 的性能与数值行为无法在本机证明。

## 代码：draft-verify 模拟的真实运行

`ml/vllm/code/16_spec_decode_sim.py` 是纯 Python 脚本，包含 A–E 五段：解析加速比、收益边界、拒绝采样蒙特卡洛、回退记账、故意改错。运行：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/16_spec_decode_sim.py
```

### A. 解析加速比：K 的收益边界（真实输出，节选）

```
A. 解析加速比：speedup(K, p) = E[accepted+bonus] / (1 + (alpha+beta)*K)
   alpha=0.08（验证每多 1 行 +8% 时间）, beta=0.10（草稿每 token 10% 时间）
 p\K |     0     1     2     3     4     5     6     7     8 | best K / speedup
-------------------------------------------------------------------------------
 0.2 |  1.00  1.02  0.91  0.81  0.73  0.66  0.60  0.55  0.51 | K=1, 1.02x
 0.3 |  1.00  1.10  1.02  0.92  0.83  0.75  0.69  0.63  0.59 | K=1, 1.10x
 0.5 |  1.00  1.27  1.29  1.22  1.13  1.04  0.95  0.88  0.82 | K=2, 1.29x
 0.7 |  1.00  1.44  1.61  1.64  1.61  1.55  1.47  1.39  1.31 | K=3, 1.64x
 0.9 |  1.00  1.61  1.99  2.23  2.38  2.47  2.51  2.52  2.51 | K=7, 2.52x
  注意 p=0.3 时 K=3 已跌破 1.0；低接受率下多提 draft 只会变慢。
```

这里的 `alpha=0.08`、`beta=0.10` 是脚本设定的教学线性成本，不是任何硬件的实测系数。读法：

- `p=0.5` 时最优 K=2（1.29x），K=5 已回落到 1.04x；
- `p=0.7` 时最优 K=3（1.64x）；
- `p=0.9` 时 K=7 才到峰值 2.52x；
- `p=0.3` 且 K 较大时加速比跌破 1.0：此时多提草稿不仅无益，反而拖慢。

### B. 收益边界：接受率与草稿成本共同决定（真实输出，节选）

脚本还跑了几组 `(alpha, beta, p)` 组合，模拟「低并发/小 draft」「高并发（目标前向变 compute-bound）」「draft 模型较大」等 regime：

```
- 低并发、小 draft 模型、高接受: best K=4, speedup=1.95x -> 有收益
- 低并发、小 draft 模型、中接受: best K=2, speedup=1.29x -> 有收益
- 高并发（目标前向变 compute-bound）、高接受: best K=1, speedup=1.12x -> 有收益
- 高并发、中接受: best K=0, speedup=1.00x -> 无收益（<=1.0x）
- draft 模型较大（beta=0.5）、高接受: best K=1, speedup=1.14x -> 有收益
- draft 模型较大、中接受: best K=0, speedup=1.00x -> 无收益（<=1.0x）
```

这组输出解释了三件事：高并发时 `alpha` 上升，最优 K 会从 4 降到 1 甚至 0；draft 模型太大（`beta=0.5`）时，中等接受率也无法回本；「有收益」不是方法的固有属性，而是负载与成本曲线的交点。这也对应文档里的动态投机解码与自适应验证动机。

### C. 拒绝采样：分布无偏与错误回退（真实输出，节选）

脚本用蒙特卡洛（8 万步、K=3）验证拒绝采样。目标分布 `p = [0.5, 0.25, 0.15, 0.07, 0.03]`，草稿 `q = [0.2, 0.4, 0.2, 0.1, 0.1]`：

```
理论接受率 sum(min(p,q)) = 0.7000  (TV(p,q) = 0.3000)
残差分布 norm(max(0, p - q)) = [1.0, 0.0, 0.0, 0.0, 0.0]

正确回退 norm(max(0,p-q)): 经验分布=[0.5005, 0.2503, 0.1495, 0.0699, 0.0298]
    TV 距离=0.0008, 每次提议接受率=0.6996, 每步平均产出=2.532 tokens
错误回退 直接从 p 采样:    经验分布=[0.371, 0.3152, 0.1884, 0.0878, 0.0376]
    TV 距离=0.1290, 每次提议接受率=0.6996, 每步平均产出=2.532 tokens
```

正确回退的经验分布与 `p` 的 TV 距离只有 0.0008（蒙特卡洛误差量级）；错误回退虽然接受率与平均产出看起来一样，但经验分布偏离 `p` 达 0.1290，目标分布被破坏。这个例子说明了为什么「拒绝后随便从目标分布采一个」是错误实现：它把目标分布中高概率区域重复计算了。

### D. 拒绝回退的记账边界（真实输出）

K=3、`num_sampled=1`、bonus 位总是产出一个 token 时，不同接受长度对应的记账：

```
情形             accepted rejected     本步产出   computed 回退
全部接受                  3        0        4             0
接受 2 个后拒绝             2        1        3             1
接受 1 个后拒绝             1        2        2             2
第一个就拒绝                0        3        1             3
```

规律是：产出 token 数 = accepted + 1（修正/bonus）；`num_rejected = K - accepted`；这些被拒绝位置在下一步必须从 `num_computed_tokens` 里减掉。下一节会把这张表与调度器源码逐行对上。

### E. 故意改错：`q(token)=0` 与词表越界（真实报错）

脚本模拟两种错误：草稿分布把某个 token 的概率设为 0 却仍拿它做 `p/q` 除法；以及草稿列表比目标词表短却按目标索引访问：

```
E. 故意改错：draft / target 词表不对齐或 q(token)=0 的真实报错
  ZeroDivisionError: division by zero
  IndexError: list index out of range
```

第一个错误说明实现中必须处理 `q(x)==0` 的分支（`q(x)==0` 的 token 不可能由 `q` 采样，按数学定义接受概率可取 1，但绝不能直接除零）；第二个错误在真实加载阶段由 `verify_equal_vocab_size_if_draft_model()` 提前拦截，避免运行期越界。脚本底部打印的修复提示也指向同一处校验。

## 底层机制：接受记账、回退与边界

### 调度器如何回滚被拒绝的草稿

`Scheduler.update_from_output()` 在拿到 `ModelRunnerOutput` 后，对每个有 `scheduled_spec_decode_tokens` 的请求做如下记账（`vllm/v1/core/sched/scheduler.py:2517-2532`）：

```python
# vllm/v1/core/sched/scheduler.py:2521-2532（源码摘录，12 行）
                num_sampled = self.num_sampled_tokens_per_step
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
                num_rejected = len(scheduled_spec_token_ids) - num_accepted
                # Rejections roll back num_computed_tokens (and, under async
                # scheduling, num_output_placeholders, which covers the spec
                # tokens). A stale rejection count predates the preemption
                # rollback and must not apply.
                if not output_is_stale:
                    if request.num_computed_tokens > 0:
                        request.num_computed_tokens -= num_rejected
                    if request.num_output_placeholders > 0:
                        request.num_output_placeholders -= num_rejected
```

把这段和 `_update_after_schedule()` 连起来看：

1. `schedule()` 返回前会调用 `_update_after_schedule()`，它把本步调度的所有 token（包括草稿位置）乐观地加进 `num_computed_tokens` 与 `num_in_flight_tokens`（`scheduler.py:1935-1945`）。源码注释写明：如果后续有 spec token 被拒绝，会在 `update_from_output()` 里调整。
2. 模型返回后，`update_from_output()` 从 `generated_token_ids` 里扣掉普通采样数 `num_sampled`（通常为 1），剩下的就是被接受的草稿数 `num_accepted`；`len(scheduled_spec_token_ids) - num_accepted` 就是本步不能提交的草稿位置数 `num_rejected`。
3. 若输出不是过期的（`not output_is_stale`），就把 `num_computed_tokens` 与异步调度下的 `num_output_placeholders` 各减去 `num_rejected`。这样下一步 `num_new_tokens = num_tokens_with_spec + placeholders - computed` 会重新覆盖这些位置；如果忘记回滚，调度器会误以为这些位置已经算过，生成上下文就会缺 token。

为什么有 `output_is_stale`？抢占或恢复可能发生在模型执行期间；此时输出对应的调度状态已经被重置，旧输出里的拒绝计数可能早于抢占回滚，不能再次套用（源码注释 `scheduler.py:2524-2527`）。这与 [Ch 14 — 抢占与恢复](./14-preemption-and-recovery.md) 的延迟释放与 stale output 处理是一致的。

### 统计口径：proposed、verified、accepted 不是一回事

0.35.0 的每次验证步统计使用三个不同口径（见 `docs/features/speculative_decoding/acceptance_metrics.md`）：

- `num_draft_tokens`：草稿总共提出的 token 数（包含被 grammar 拒绝或被 adaptive verification 跳过的草稿）；
- `num_verified_draft_tokens`：目标模型真正做了前向的草稿数，可能小于 `num_draft_tokens`；
- `num_accepted_draft_tokens`：最终被接受的草稿数（不含 bonus token）。

三者满足 `num_draft_tokens >= num_verified_draft_tokens >= num_accepted_draft_tokens`（总量与每步都成立）。`update_from_output()` 里，如果 runner 上报了 `num_drafted_tokens_per_req` 与 `num_verified_tokens_per_req`，就用这些精确值；否则退回 `len(scheduled_spec_token_ids)`（`scheduler.py:2514-2520`）。这也解释了为什么在开启语法约束或自适应验证时，只看 `len(scheduled_spec_token_ids)` 会高估成本。

对外的聚合指标定义：

- `mean_acceptance_length = 1 + num_accepted_draft_tokens / num_spec_steps`，范围 1.0 到 `num_spec_tokens + 1`；
- `draft_acceptance_rate = num_accepted_draft_tokens / num_draft_tokens`；
- `acceptance_histogram` 长度为 `num_spec_tokens + 1`，下标 j 表示「恰好接受 j 个草稿」的验证步数，不包含总是产出的 bonus。

0.35.0 还提供按请求的实验性指标 `metrics.speculative_decoding`，用 `--per-request-spec-decode-metrics none|summary|detailed` 开启（默认 `none`），仅对单序列请求（`n == 1`）返回；详细模式额外给出每步的 `per_step_accepted`、`per_step_drafted`、`per_step_verified`。接口被标为 experimental，结构可能变化。

### 与 chunked prefill、结构化输出的交叉

- **chunked prefill**：非最终 prefill chunk 不采样 token，因此不会验证草稿。调度器在 `update_draft_token_ids()` 里忽略并清空这类请求的草稿（`scheduler.py:3150-3156`），`_drafts_unused()` 也据此让 runner 跳过本步草稿前向。
- **结构化输出**：草稿必须符合 grammar 才可能被接受。调度器在 `update_draft_token_ids()` 调用 `trim_spec_tokens()`（`scheduler.py:3157-3159`），先去掉 `-1` padding，再按 grammar 的 `validate_tokens()` 截掉非法后缀；grammar 已终止时直接截断。在验证阶段，`RejectionSampler` 仍会处理非法位置，因此统计里的 `num_draft_tokens` 可能大于 `num_verified_draft_tokens`。Ch 17 会展开 `trim_spec_tokens()` 与 bitmask 多行布局。
- **`max_model_len`**：running 段的 `num_new_tokens` 会被 `max_model_len - num_computed_tokens - num_sampled_tokens_per_step` 截断（`scheduler.py:856-863`）；新 decode padding 也只在 `num_computed_tokens + padded + sampled <= max_model_len` 时启用（`scheduler.py:1394-1404`），避免验证位置越过模型上下文上限。

## 对比与取舍

| 维度 | 较小 K | 较大 K | 取舍依据 |
| --- | --- | --- | --- |
| 单步期望产出 | 靠近 1 + p | 理论上更高，但 `p^i` 衰减 | 接受率低时增大 K 无益甚至变慢 |
| 草稿与验证成本 | 低 | 线性上升 | `beta` 大（草稿模型大）或 `alpha` 高（高并发）时压缩最优 K |
| 延迟 vs 吞吐 | 低并发更看重单请求延迟，小到中 K 有价值 | 高并发更看重总吞吐 | 动态 SD 随 batch 增大把 K 降到 0；自适应验证按成本模型裁剪槽位 |
| 草稿来源 | n-gram/suffix 无额外模型，轻量 | EAGLE/MTP/draft model 需权重或额外前向 | 低 QPS、重复性高的内容先试轻量方法；模型自带 MTP 优先考虑原生路径 |
| 显存 | n-gram/suffix 几乎不占模型显存 | draft model 需 KV cache 与权重；EAGLE 需额外状态 | 显存紧张时轻量方法更稳；具体节省需实测（`guided`） |
| 输出分布 | 拒绝采样保持目标分布 | 贪心草稿 target-only 变体在贪心/匹配分支下更简单 | 概率草稿与贪心草稿不要混用接受公式；文档用 `draft_sample_method` 区分 |
| 可复现性与隔离 | suffix 共享语料会影响接受率 | n-gram 取决于 prompt/历史 | 请求间需要隔离或 seeded sampling 可复现时，关闭共享语料与 adaptive |

再强调两个工程取舍：

1. **延迟与吞吐不是同一个目标**。低 QPS 服务通常希望降低 token 间延迟，此时 GPU 余量多，投机解码像「用空闲算力换更少步数」；高 QPS 时目标前向本身可能已经 compute-bound，草稿 token 会和真实 token 抢算力。动态 K 与自适应验证就是把这个取舍交给运行时。
2. **草稿质量比草稿数量更重要**。`p` 从 0.5 提到 0.7 时，最优加速比从 1.29x 提到 1.64x；而把 K 从 3 提到 7 在 `p=0.5` 时只会从 1.22x 掉到 0.88x。与其盲目加 K，不如选与目标模型分布更接近的草稿来源（或训练更好的 EAGLE/MTP 草稿）。

## 踩雷集锦

1. **错误直觉**：投机解码总能加速，K 设得越大越快。  
   **正确认识**：加速比取决于接受率、草稿成本、验证额外行与当前并发。解析表里 `p=0.3`、K≥3 已跌破 1.0x；高并发且中接受率时最优 K=0，草稿模型过大时同样无收益。先用 `num_speculative_tokens_per_batch_size` 或自适应验证确认负载区间。

2. **错误直觉**：投机解码只是采样器的事，调度器不需要改。  
   **正确认识**：V1 调度器要计算 `draft_slots`、在 `input_budget` 里预留草稿槽位、生成 `scheduled_spec_decode_tokens`、为新 decode 请求做 `[-1]` padding、在 `update_from_output()` 回滚 `num_computed_tokens`，还要在 `update_draft_token_ids()` 里与 structured output 配合。只改 sampler 无法得到正确的调度与上下文。

3. **错误直觉**：草稿被拒绝后，已经调度的位置照常算进 `num_computed_tokens`，无需回退。  
   **正确认识**：被拒绝的草稿位置没有进入已提交上下文。`num_accepted = max(len(generated_token_ids) - num_sampled, 0)`，`num_rejected = len(scheduled_spec_token_ids) - num_accepted`，非 stale 输出要执行 `request.num_computed_tokens -= num_rejected`（`scheduler.py:2521-2532`）。漏掉回退会让下一步少算 token，生成结果错位。

4. **错误直觉**：草稿模型可以用任意词表，采样时映射一下即可。  
   **正确认识**：`verify_equal_vocab_size_if_draft_model()` 会在加载时校验目标与草稿词表大小（`vllm/config/speculative.py:2063-2079`），不一致直接抛 `ValueError`；实现中的 `p/q` 接受概率还要处理 `q(x)==0` 的除零边界。词表不一致或缺少守卫会得到 `IndexError` / `ZeroDivisionError` 一类运行期错误。

5. **错误直觉**：suffix / n-gram 没有草稿模型，所以没有共享状态，seeded sampling 也一定可复现。  
   **正确认识**：suffix decoding 默认维护最多 100 万 token 的共享语料，跨请求、跨 `cache_salt` 与 LoRA 共享；文档明确说 seeded sampling 在 suffix decoding 下不可复现，需要隔离或可复现时设 `suffix_decoding_corpus_tokens: 0` 并关闭 adaptive verification（`docs/features/speculative_decoding/suffix.md`）。n-gram 还受 prompt/历史内容影响，接受率不是固定值。

6. **错误直觉**：本机 CPU 上跑通了模拟，就等于验证了 GPU rejection sampler 的性能。  
   **正确认识**：本章模拟只验证数学与调度记账；真实的 `RejectionSampler` / `rejection_sample` 是 GPU 路径（`vllm/v1/worker/gpu/spec_decode/`），本机 GTX 1050 不满足 compute capability 要求且 torch 为 CPU 版，相关性能与 kernel 行为均标 `guided`，需要用兼容 GPU 实测。

## 进阶：再往深一层

- **自适应验证的槽位竞争**：`adaptive_verification.md` 描述的不是「每请求固定 K」，而是每个（请求，位置）算一个存活概率，再按全局预算挑选得分最高的槽位；位置 5 的高置信请求可以排在位置 1 的低置信请求之前。成本模型来自启动时的形状 profile，因此要求 full cudagraph；启用前先确认注意力后端支持设备侧决定 query 长度，且没有 LoRA/PP 限制。
- **动态 SD 的查表语义**：`build_dynamic_sd_schedule_lookup()` 把区间配置展开成以 batch size 为下标（从 1 开始）的密集数组，要求区间不重叠、按起点排序且第一段从 1 开始；调度器在 `len(num_scheduled_tokens)` 上取 K（`scheduler.py:1790-1793`）。DP MoE 下各 rank 独立调度会让不同 rank 选到不同 K，引发集合通信分歧，因此运行时回退到静态 K（`dynamic_speculative_decoding.md`）。
- **精准统计**：若你要在服务指标里区分「提了多少草稿」与「真正验证了多少」，需要同时看 `num_draft_tokens`、`num_verified_draft_tokens` 与 `num_accepted_draft_tokens`；0.35.0 的 per-request `metrics.speculative_decoding`（`summary`）与 `/metrics` 的 `vllm:spec_decode_*` 计数器可以对照。接口仍是 experimental，升级前要锁定版本。
- **与 prefix caching、chunked prefill 的组合**：草稿 token 也走 `allocate_slots()` 的 KV 分配与 `max_model_len` 检查；前缀缓存命中会改变新请求的 `num_computed_tokens` 与验证起点。读调度器时把这些状态放在同一张 `num_new_tokens` 公式里核对，比按功能孤立理解更可靠。
- **GPU 验证的更多变体（`guided`）**：`rejection_sampler_utils.py` 还包含 block verification、FLy window、watermarking、`skip_masked_vocab_blocks` 等参数；这些路径只有在具备兼容 GPU 的环境中才能做数值与性能验证，本章不展开其 kernel 细节。

## 动手练习

1. **画收益边界**：修改 `16_spec_decode_sim.py`，扫描 `alpha in [0.02, 0.08, 0.20, 0.50]`、`beta in [0.05, 0.10, 0.30]`、`p in [0.3, 0.5, 0.7, 0.9]`，输出每组的 `best K` 与对应加速比。找出在 `beta=0.30` 时 `p` 至少要到多少，K=1 才开始有正收益。
2. **给模拟加自适应接受率**：把 `draft_verify_step` 改成「每个位置有不同的接受概率 `p_i`」（例如 `p_0=0.9, p_1=0.6, p_2=0.3`），验证理论产出 `1 + p_0 + p_0 p_1 + p_0 p_1 p_2` 与蒙特卡洛均值一致；再改成「第一个位置接受后，第二个位置的拒绝对分布的影响」并检查经验分布 TV。
3. **复现回退记账**：写一个最小调度账本模拟：请求已有 `num_tokens=10`、`num_computed_tokens=9`、K=3；本步调度 `num_new_tokens=4`，分别假设接受 0/1/2/3 个草稿，按 `scheduler.py:2521-2532` 的公式计算 `num_rejected` 与下一步的 `num_computed_tokens`。把结果与脚本 D 段表格对照，解释为什么「全部接受」时 `num_computed_tokens` 恰好推进 4 个 token。

## 本章重点整理

- **核心权衡**：投机解码用「草稿 + 验证」换取更少的目标前向步数；期望加速比约为 `E(K,p) / (1 + (alpha+beta)K)`，接受率、草稿成本与并发共同决定最优 K；高并发或大草稿模型时可能没有收益。
- **方法地图**：n-gram / suffix 轻量但收益中等；draft model 需词表一致与额外 KV；EAGLE/MTP 基于目标模型信号；动态 SD 按 batch size 调 K；adaptive verification 按槽位存活概率与成本模型裁剪验证；DP MoE 下动态 SD 自动禁用。
- **调度接入**：`SchedulerOutput.scheduled_spec_decode_tokens` 携带每请求草稿；`draft_slots` 预留输入预算（自回归草稿模型为 1，DFlash/DSpark 为 0）；新 decode 请求可按 `1+K` padding 并用 `-1` 占位以对齐 cudagraph，受 `max_model_len` 约束。
- **验证**：概率草稿按 `min(1, p/q)` 接受，拒绝后从 `norm(max(0,p-q))` 重采样；全部接受时采 bonus；至少产出 1 个 token、最多 K+1 个。贪心草稿走 target-only 变体，接受公式不能混用。
- **记账**：`_update_after_schedule()` 乐观增加 `num_computed_tokens`；`update_from_output()` 计算 `num_accepted / num_rejected` 并在非 stale 输出上回退 `num_computed_tokens` 与 `num_output_placeholders`。漏掉回退会造成上下文错位。
- **交叉边界**：prefill chunk 不验证草稿；`trim_spec_tokens()` 去掉 `-1` 与 grammar 非法草稿；`num_draft_tokens >= num_verified_draft_tokens >= num_accepted_draft_tokens`；suffix 共享语料影响隔离与可复现性。
- **实测边界**：本章模拟全部在 CPU 上真跑；GPU rejection sampler、EAGLE/MTP/FLy 等执行路径标 `guided`。

## 自我检核

- [ ] 不看源码，写出一次 K=3 验证步在「接受 2 个后拒绝」时的产出 token 数、`num_accepted`、`num_rejected`，以及 `num_computed_tokens` 应回退多少。
- [ ] 为什么概率草稿的拒绝回退要用 `norm(max(0, p - q))` 而不是直接对 `p` 采样？用总变差距离解释总接受率公式。
- [ ] V1 调度器为什么要维护 `draft_slots`？自回归 draft model 与 DFlash/DSpark 在这个值上有什么不同？它在哪三处预算检查里生效？
- [ ] 新 decode 请求的 `[-1] * num_spec_tokens` padding 为什么存在？它受哪两个上限约束？
- [ ] `scheduled_spec_decode_tokens` 在 running 段如何根据 `num_new_tokens` 截断？假设预算只能调度 2 个 token，草稿列表长度 3，会送出几个草稿？
- [ ] `num_draft_tokens`、`num_verified_draft_tokens`、`num_accepted_draft_tokens` 分别在什么情况下不相等？`mean_acceptance_length` 的范围为什么是 `1.0` 到 `K+1`？
- [ ] dynamic speculative decoding 在 DP MoE 下为什么被禁用？adaptive verification 对 cudagraph、LoRA、PP 有哪些限制（可查文档）？
- [ ] 本机为什么不能对 `RejectionSampler` 做真实性能与数值验证？本章哪些结论来自模拟、哪些来自源码？

## 延伸阅读

1. **vLLM v0.35.0 Speculative Decoding 总览**  
   读哪里：<https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/speculative_decoding/README.md>。学什么：各方法的定位、低/高 QPS 选择表、`draft_sample_method`、配置字段说明；把本章的方法地图与官方选型表对齐。前提：先读本章「方法地图」与「先建立直觉」。

2. **Dynamic Speculative Decoding 与 Adaptive Verification（v0.35.0 文档）**  
   读哪里：<https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/speculative_decoding/dynamic_speculative_decoding.md>、<https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/speculative_decoding/adaptive_verification.md>。学什么：按 batch size 配置 K 的语法、DP MoE 下自动禁用的原因、槽位存活概率与成本模型、cudagraph/LoRA/PP 限制。前提：理解本章的 `E(K,p)` 成本-收益框架。

3. **Per-Request Acceptance Metrics（v0.35.0 文档）**  
   读哪里：<https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/speculative_decoding/acceptance_metrics.md>。学什么：`mean_acceptance_length`、`draft_acceptance_rate`、直方图的精确定义；`num_draft_tokens`、`num_verified_draft_tokens`、`num_accepted_draft_tokens` 三者关系；与 Prometheus 指标的对应。前提：读过本章「统计口径」小节。

4. **Fast Inference from Transformers via Speculative Decoding（Leviathan 等，ICML 2023）**  
   读哪里：<https://arxiv.org/abs/2211.17192>。学什么：投机解码的原始形式、接受率与加速比的理论分析、为什么分布保持无偏。前提：知道自回归 decode 与拒绝采样；可与本章 A/C 两段模拟对照。

5. **Accelerating Large Language Model Decoding with Speculative Sampling（Chen 等，2023）**  
   读哪里：<https://arxiv.org/abs/2302.01318>。学什么：拒绝采样在多 token 草稿上的扩展、残差分布修正；这是本章 `min(1, p/q)` 与 `norm(max(0,p-q))` 的直接来源。前提：先读上一项或本章「一次验证步与拒绝采样」。

6. **EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty（Li 等，2024）**  
   读哪里：<https://arxiv.org/abs/2401.15077>。学什么：用目标模型隐藏状态与特征不确定性训练草稿头的方法，理解为什么 EAGLE 类方法通常比独立小模型草稿更强。前提：读过本章方法地图；不需要先读源码实现（GPU 部分标 `guided`）。

→ [Ch 17 — 结构化输出与 logits processor](./17-structured-output-and-logits.md)
