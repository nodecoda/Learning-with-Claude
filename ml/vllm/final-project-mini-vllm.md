# Final Project — mini-vLLM：在 CPU 上复刻 vLLM V1 的推理内核

> **目标**：把全课 34 章里散落的机制收束成一个可运行、可对拍、可验收的推理内核：分页键值缓存（KV cache）管理、自动前缀缓存（automatic prefix caching，APC）、连续批处理（continuous batching）、分块预填充（chunked prefill）、重算（recompute）式抢占（preemption）、分页注意力（PagedAttention）、小模型模型执行器（ModelRunner）与流式输出（streaming）。路线 A 的最终交付物是一个约 900 行的纯 PyTorch CPU 包 `ml/vllm/code/mini_vllm/`，以及 26 个 pytest 验收用例和 1 个演示脚本；贪心（greedy）采样输出必须与无 KV cache 的朴素基线逐 token 一致（bit-exact）。
>
> **环境**：`/data/Learning-with-Claude/.scratch/vllm-env/bin/python`（Python 3.14.4，torch 2.14.0+cpu，numpy 2.4.6，pytest 9.2.0）。本机为 i7-7700（AVX2，无 AVX512）、15.02 GiB RAM，GTX 1050 的 compute capability 6.1 低于 vLLM 0.35.0 要求的 7.5，因此本页全部在 CPU 上完成，**不启动 vLLM 引擎**；吞吐（throughput）数字来自共享机器，仅作演示，每次运行都会变化。
>
> **版本对照**：机制与默认值以 vLLM v0.35.0（commit `4cc0dd4`，源码在 `.scratch/vllm-src-v0.35.0/`）为准；参考实现只依赖 torch 与标准库，教学包内 `block_size=4` 是为了手算与快速测试，不代表真实默认值（真实配置默认 64，CPU 平台默认 128，见下文映射表）。

## 背景与范围

学完 Ch 00–33 后，很多人能复述“PagedAttention 消除碎片、连续批处理提高利用率、chunked prefill 降低首 token 延迟（time to first token，TTFT）”，但说不清：一次调度（step）里 `SchedulerOutput` 到底带了哪些字段、`slot_mapping` 怎么从块表算出来、前缀命中为什么总少算最后一个 token、抢占后请求从哪个位置重算、贪心解码在分页路径下是否仍与朴素实现一致。Final Project 要求把这些接口亲手接起来，并用**真实可执行的验收**回答上面的问题。

### 两条路线

| 路线 | 内容 | 交付物 | 本页 |
|---|---|---|---|
| **A（推荐）** | 在 CPU 上实现/整合 mini-vLLM：BlockManager + 前缀缓存 + 连续批处理调度器（含 chunked prefill 与抢占）+ 分页 attention + 小模型 ModelRunner + 流式输出 API | `ml/vllm/code/mini_vllm/` 包、`final_project_acceptance.py`、`final_project_tests.py` | 主体内容与参考实现 |
| **B（可选）** | 给真实 vLLM 0.35.0 做一个端到端 feature（自定义 `LogitsProcessor` / 插件 / 调度策略 patch），提交 PR 级 patch 与测试 | patch + 测试 + 真实运行证据（引擎/GPU 部分标 `guided`） | 仅给任务与验收要点（见后文） |

路线 A 的边界要写清楚：

- **做**：块池（block pool）与引用计数（reference count，refcount）、链式块哈希与驱逐（eviction）、块表（block table）与槽位映射（slot_mapping）、分组查询注意力（grouped-query attention，GQA）的因果注意力、running/waiting 两段调度、令牌预算（token budget）、chunked prefill、recompute 抢占、贪心采样、逐 token 流式事件、吞吐与 KV 字节统计、非法输入与负例验收。
- **不做**：HTTP/OpenAI 兼容服务、分词器与增量反分词（incremental detokenization）、CUDA/Triton kernel、张量并行/流水并行/专家并行（TP/PP/EP）、量化（quantization）、投机解码（speculative decoding）、结构化输出与 `logits_processors`、`torch.compile` 与 CUDA graph、混合 KV（hybrid KV）与分布式（distributed）。前四项之外，其余都在“延伸挑战”里给出方向；Ch 22/23/24/30 的机制在本机属于 `guided`，本页不伪造输出。

### 与练习 B/C/D 及 `mini_vllm/` 包的关系

| 文件 | 角色 | 与 Final 的关系 |
|---|---|---|
| `ml/vllm/code/practice_b_mini_vllm_block_manager.py` | 练习 B 的独立 BlockManager 教学实现 | 概念同源、接口不同；Final 使用包内 `mini_vllm/block_manager.py`（加入 hash 链、满块缓存与驱逐计数） |
| `ml/vllm/code/practice_c_mini_vllm_scheduler.py` | 练习 C 的独立调度器（含 FCFS/priority/abort） | 概念同源；Final 的调度器聚焦 FCFS + chunked prefill + recompute 抢占，并与真实 KV 池/块表联动 |
| `ml/vllm/code/mini_vllm/` | 练习 D 整合出的 6 文件包（约 900 行） | **Final 的参考实现**，由练习 D 并行维护；本 Final 不修改包内文件，只通过公开导入验收 |
| `ml/vllm/code/final_project_acceptance.py` | M1–M6 端到端演示脚本 | 本 Final 新增；把每个里程碑跑成可读输出，并包含故意改错与失败验收反例 |
| `ml/vllm/code/final_project_tests.py` | 26 个 pytest 验收用例 | 本 Final 新增；锁定期望行为，包含 2 个判别力负例 |

> 如果你还没读练习 B/C/D，建议先回看 [练习 B — mini-vLLM 的 BlockManager 与分页 attention](./practice-b-mini-vllm-block-manager.md)、[练习 C — mini-vLLM 调度器](./practice-c-mini-vllm-scheduler.md) 与 [练习 D — mini-vLLM 端到端生成](./practice-d-mini-vllm-end-to-end.md)。本 Final 假定你理解块表、引用计数与调度器的基本词汇。

### 一条数据流

```text
add_request(prompt_ids, max_tokens)
        │
        ▼
MiniScheduler.waiting ──find_prefix(all_token_ids)──▶ BlockManager（链式 hash 查满块）
        │                                                    │ 命中则 acquire_prefix_blocks
        ▼                                                    ▼
schedule()：running 先扫 → waiting 准入 → token budget 切分（chunked prefill）
        │  块不足：victim=running[-1] → _preempt_request（清空计算进度、回 waiting 队首）
        ▼
SchedulerOutput：每个请求的 (request_id, num_scheduled_tokens, num_computed_before)
        │
        ▼
MiniModelRunner.build_forward_specs()：positions / block_table / slot_mapping
        │
        ▼
MiniGPT.forward_paged()：写当前 chunk 的 K/V → 按 block_table gather 历史 K/V
        │                     → causal_attention（GQA + causal mask）→ logits
        ▼
Engine.step()：argmax → cache_full_blocks(满块) → update_from_output(追加/结束)
        │
        ▼
TokenEvent(request_id, token_id, token_index, step, finished) ──▶ generate() 流式 yield
```

## 全课概念覆盖映射

下表把 6 个里程碑钉到章节与验收信号上。直接落到代码或验收的共有 27/34 章（约 79%，超过“≥70% 核心概念”的要求）；其中 Ch 00 与 Ch 05 只作为环境与基线证据引用，不重复启动引擎。

| 里程碑 | 模块 | 核心概念 | 对应章节 | 实测验收信号 |
|---|---|---|---|---|
| M1 | `block_manager.py`、`build_slot_mapping` | 物理块、引用计数、空闲队列、链式哈希、前缀命中与驱逐、写保护 | Ch 06 / 07 / 08 / 10 / 11 | 12 token 命中；驱逐后命中归零；重复释放与写缓存块报错 |
| M2 | `attention.py`、`MiniBlock.forward_paged` | 块表、slot_mapping、物理 KV 池、GQA、因果掩码、未写槽位 NaN 守卫 | Ch 09 / 18 / 20 | 分页前向与全序列前向 `max_abs_diff=7.451e-08`、argmax 相同 |
| M3 | `scheduler.py` | running/waiting 两段扫描、令牌预算、chunked prefill、连续批处理、recompute 抢占、请求状态 | Ch 12 / 13 / 14 / 15 / 16 / 17 | 20 token 切成 8+8+4；两请求同 batch；抢占 1 次后 bit-exact |
| M4 | `model_runner.py`、`engine.py` | prefill/decode、KV 账本、ModelRunner 输入组装、模型适配、贪心采样 | Ch 01 / 02 / 18 / 19 / 21 | 3 组 prompt 与朴素基线逐 token 相同；前缀命中后仍相同 |
| M5 | `engine.py::TokenEvent`、`generate()` | 请求生命周期（request lifecycle）、输出处理、流式返回、请求追踪 | Ch 15 / 21 / 25 / 26 | 6 个事件按 step 产出；每请求 `token_index=0,1,2` |
| M6 | `EngineStats`、验收脚本 | 指标与统计、吞吐口径、容量规划、故障与非法输入、性能模型 | Ch 27 / 28 / 29 / 33 | 32 token / 9 step / 76 调度 token；KV 512 B/token；真实异常 |
| 贯穿 | 包结构与测试 | V1 全局架构、源码阅读、改动实战、基准与负例意识 | Ch 03 / 04 / 31 / 32 | 源码锚点核对；验收脚本与 pytest 均可复现 |

未纳入核心实现的 7 章：Ch 10（混合 KV）、Ch 16（投机解码）、Ch 17（结构化输出与 logits processor）留作延伸挑战；Ch 22（并行化）、Ch 23（量化）、Ch 24（编译与图捕获）、Ch 30（分布式）属于 `guided`，本机不做伪实现。

### 关键机制与 vLLM 0.35.0 源码锚点

| 机制 | vLLM 0.35.0 源码锚点 | `mini_vllm/` 对应 | 验收方式 |
|---|---|---|---|
| 链式块哈希 | `vllm/v1/core/kv_cache_utils.py:747`（`hash_block_tokens`） | `block_manager.py:9`（`default_block_hash`） | M1 `find_prefix` 12 token |
| 命中保留最后一个 token | `vllm/v1/core/kv_cache_manager.py:345-351`；`vllm/v1/request.py:357` | `block_manager.py:102`（`(len-1)//block_size`） | 12 token prompt 命中 12 而非 16 |
| 块可写判据 | `vllm/v1/core/block_pool.py:808-810`（`is_block_writable`） | `block_manager.py:161`（`assert_writable`） | 写缓存块抛 `RuntimeError` |
| 空闲队列与缓存驱逐 | `vllm/v1/core/kv_cache_utils.py:248`（`FreeKVCacheBlockQueue`） | `block_manager.py:81`（`free`：未缓存放队头、缓存放队尾） | 4 块压力下命中 8→0 |
| 块表驱动槽位映射 | `vllm/v1/worker/gpu/block_table.py:420-427`（`slot_ids = block_numbers * kv_block_size + block_offsets`） | `attention.py:13`（`build_slot_mapping`） | `[12,13,14,15,4,5,...]` |
| 令牌预算 | `vllm/v1/core/sched/scheduler.py:764`（`input_budget`） | `scheduler.py:135`（`token_budget`） | 预算 8 切 20 token |
| 抢占 victim 选择 | `vllm/v1/core/sched/scheduler.py:939-944` | `scheduler.py:135`（FCFS 取 `running.pop()`） | 6 块触发 B 被抢占 |
| 抢占清空进度并回 waiting | `vllm/v1/core/sched/scheduler.py:1877-1900` | `scheduler.py:118`（`_preempt_request`） | B `preemptions=1`，重算后 bit-exact |
| 配置校验 | `vllm/config/scheduler.py:403-419` | `scheduler.py:67`（`max_num_batched_tokens >= max_num_seqs`） | 非法预算抛 `ValueError` |
| 默认块大小 64 / CPU 128 | `vllm/config/cache.py:185`、`:487`；`vllm/platforms/cpu.py:586-589` | 教学包默认 `block_size=4` | 手算与测试用；不改变真实默认 |
| 引擎 step | `vllm/v1/engine/core.py:710`（`EngineCore.step`） | `engine.py:96`（`MiniVLLMEngine.step`） | M1–M6 全链路 |

## 里程碑

每个里程碑都按“目标 → 交付物 → 验收命令 → 完成标准”组织。命令均在仓库根目录 `/data/Learning-with-Claude` 执行，`PY=.scratch/vllm-env/bin/python`。

### M1 — BlockManager、refcount 与链式前缀缓存

**目标**：实现物理块池的生命周期：从空闲队列分配、按引用计数释放、把满块登记进链式前缀缓存、只读探测最长命中、命中时共享（必要时从空闲队列摘出）、容量压力下驱逐；实现 `slot_mapping = block_table[pos // block_size] * block_size + pos % block_size`，越界与重复槽位必须报错。

**交付物**：
- `ml/vllm/code/mini_vllm/block_manager.py`：`Block`、`BlockManager`、`default_block_hash`、`find_prefix`、`acquire_prefix_blocks`、`cache_full_blocks`、`assert_writable`、`assert_invariants`。
- `ml/vllm/code/mini_vllm/attention.py::build_slot_mapping`。
- 测试：`test_block_manager_prefix_cache_and_refcount`、`test_block_manager_eviction_under_pressure`、`test_slot_mapping_formula_and_bounds`、`test_block_manager_rejects_double_free_and_cached_write`。

**验收命令**：

```bash
PY=.scratch/vllm-env/bin/python
$PY -m pytest -q ml/vllm/code/final_project_tests.py -k "block_manager or slot_mapping"
```

**完成标准**：上述命令 4 项通过；写入 12 token 的 3 个满块并释放后，用 13 token（共享 12 + 尾部 1）查询 `find_prefix` 返回 `matched=[0,1,2]`、`cached_tokens=12`，而用同一个 12 token 查询只命中 8（保留最后 token）；4 块池驱逐后命中从 8 降为 0；重复释放抛 `DoubleFreeError`，写已缓存块抛 `RuntimeError`；`block_table=[3,1,5]`、位置 `0..9` 的槽位为 `[12,13,14,15,4,5,6,7,20,21]`。

### M2 — PagedKVCache 与分页注意力对拍

**目标**：用物理 KV 池 `[num_layers, num_blocks * block_size, num_kv_heads, head_dim]` 承载 K/V：按 `slot_mapping` 写入当前 chunk，按 `block_table` 顺序 gather 历史 K/V，用绝对位置做因果掩码（causal mask）与 GQA；未写槽位填 NaN，gather 读到 NaN 必须报错。最后把分页前向与无 KV cache 的全序列前向对拍。

**交付物**：
- `ml/vllm/code/mini_vllm/attention.py`：`PagedKVCache`、`causal_attention`、`cdiv`。
- `ml/vllm/code/mini_vllm/model_runner.py`：`MiniBlock.forward_paged`、`MiniGPT.forward_paged`、`MiniModelRunner`。
- 测试：`test_paged_forward_matches_full_forward`、`test_paged_kv_write_and_gather_roundtrip`、`test_paged_kv_gather_nan_guard`、`test_causal_attention_position_zero_sees_only_first_key`。

**验收命令**：

```bash
PY=.scratch/vllm-env/bin/python
$PY -m pytest -q ml/vllm/code/final_project_tests.py -k "paged or causal_attention"
```

**完成标准**：4 项通过；13 token prompt 在物理块表 `[3,1,5,7]` 下，分页前向与 `forward_full` 的最后位置 logits `max_abs_diff < 1e-6`（实测 `7.451e-08`）、argmax 相同；位置 0 的查询只看到 key 0（GQA 头复制正确）；读未写槽位抛 `RuntimeError: gather read an unwritten slot (NaN guard)`。

### M3 — MiniScheduler：chunked prefill、连续批处理与抢占

**目标**：实现 running 优先、waiting 准入受 `max_num_seqs` 与令牌预算约束的调度器；用 `gap = num_tokens - num_computed_tokens` 统一表达 prefill 与 decode；预算不足时切 chunk，prompt 未算完不采样；分配失败时选 `running[-1]` 作为 victim，释放其块、清零 `num_computed_tokens`、放回 waiting 队首；发生抢占的 step 跳过 waiting；请求再次准入时先查前缀缓存。

**交付物**：
- `ml/vllm/code/mini_vllm/scheduler.py`：`RequestStatus`、`Request`、`ScheduledRequest`、`SchedulerOutput`、`UpdateResult`、`MiniScheduler.schedule`、`update_from_output`、`_preempt_request`、`_allocate_for`。
- `ml/vllm/code/mini_vllm/engine.py::step`（调度 → 前向 → 采样 → 更新 → 事件）。
- 测试：`test_chunked_prefill_splits_budget`、`test_continuous_batching_merges_two_requests`、`test_preemption_recompute_and_recovery`、`test_scheduler_rejects_budget_less_than_seqs`、`test_scheduler_requires_unfinished_requests`、`test_negative_preemption_capacity_needs_enough_blocks`。

**验收命令**：

```bash
PY=.scratch/vllm-env/bin/python
$PY -m pytest -q ml/vllm/code/final_project_tests.py \
  -k "chunked or continuous_batching or preemption or scheduler"
```

**完成标准**：6 项通过；20 token prompt 在预算 8 下调度序列为 `[(8, 0), (8, 0), (4, 1), (1, 1), (1, 1)]`（前一列为调度 token 数，后一列为该 step 采样事件数）；两条 6 token prompt 在同一 step 进入 batch；`num_blocks=6`、两条 9 token prompt + 6 输出触发 1 次抢占（B 被抢占，A 不抢占），B 重新调度时前缀命中 8 token，两者输出都与 `naive_greedy` 相同；`max_num_batched_tokens < max_num_seqs` 抛 `ValueError`。

### M4 — MiniModelRunner、MiniGPT 与贪心 bit-exact

**目标**：实现一个固定随机种子的 2 层小 GPT（`vocab_size=97`、`d_model=64`、4 个 query 头 / 2 个 KV 头、`head_dim=16`、`d_ff=128`、`max_position_embeddings=256`），通过 `MiniModelRunner` 把 `SchedulerOutput` 翻译成 `ForwardSpec`（`input_ids`、`positions`、`slot_mapping`、`block_table`、`seq_len`）；贪心采样取 logits 的 argmax；用无 KV cache、每步重算整段序列的 `naive_greedy` 作为正确性基线。

**交付物**：
- `ml/vllm/code/mini_vllm/model_runner.py`：`MiniGPTConfig`、`MiniGPT`、`MiniModelRunner`、`ForwardSpec`、`ModelRunnerOutput`、`naive_greedy`。
- `ml/vllm/code/mini_vllm/engine.py`：`MiniVLLMEngine.step` 中的 argmax 采样与 `cache_full_blocks`。
- 测试：`test_greedy_bit_exact_varied_prompts`（3 组参数）、`test_prefix_hit_bit_exact_with_shared_prefix`、`test_naive_greedy_rejects_bad_inputs`、`test_deterministic_rerun_same_seed`。

**验收命令**：

```bash
PY=.scratch/vllm-env/bin/python
$PY -m pytest -q ml/vllm/code/final_project_tests.py -k "greedy or prefix_hit or deterministic"
```

**完成标准**：6 项通过；长度 5、9、17 的三组 prompt 各生成 6 token，与 `naive_greedy` 逐 token 相同；共享前 12 token 的两个 prompt 中，第二个请求 `prefix_cached_tokens=12` 且输出仍 bit-exact；同 seed 两次运行的 token 序列相同；空 prompt 或 `max_tokens<=0` 调 `naive_greedy` 抛 `ValueError`。

### M5 — 流式输出 API

**目标**：把引擎做成生成器：每次采样产出 `TokenEvent(request_id, token_id, token_index, step, finished, finish_reason)`；prefill 未完成时不产出事件；`run()` 消费生成器并返回每个请求的 `GenerationResult`。这一步对应真实 vLLM 中 `OutputProcessor` → 增量反分词（incremental detokenization）→ SSE/`RequestOutput` 的链路，本实现把 token 事件直接暴露给调用方。

**交付物**：
- `ml/vllm/code/mini_vllm/engine.py`：`TokenEvent`、`GenerationResult`、`StepResult`、`generate()`、`run()`。
- 测试：`test_streaming_events_order_and_token_index`、`test_streaming_only_after_prompt_complete`。

**验收命令**：

```bash
PY=.scratch/vllm-env/bin/python
$PY -m pytest -q ml/vllm/code/final_project_tests.py -k "streaming"
```

**完成标准**：2 项通过；两条 6 token prompt 各生成 3 token，共 6 个事件；每请求的 `(token_index, step)` 为 `[(0,1), (1,2), (2,3)]`，最后一条 `finished=True`；20 token prompt 在预算 8 下只在前 2 步 prefill 完成后产出事件，事件序列为 `[(3,0), (4,1)]`。

### M6 — 吞吐/KV 账本统计、故障与负例

**目标**：记录 `EngineStats`（`steps`、`total_preemptions`、`prefix_hit_tokens`、`scheduled_tokens`、`max_batch_size`）；给出可复算的 KV 字节账本；演示真实异常与“故意改错”；并用负例证明验收断言有判别力（关掉前缀缓存或给足块容量时，对应断言必须失败）。

**交付物**：
- `ml/vllm/code/final_project_acceptance.py`：M1–M6 演示，含 `[故意改错]` 与 `[失败验收反例]`。
- 测试：`test_throughput_stats_shapes`、`test_kv_memory_accounting`、`test_engine_rejects_bad_inputs`、`test_negative_prefix_cache_disabled_fails_acceptance`（`test_negative_preemption_capacity_needs_enough_blocks` 同时被 M3 的 `preemption` 过滤命中）。
- 负例：`enable_prefix_cache=False` 时命中为 0，验收断言失败；`num_blocks=10` 时无抢占，`total_preemptions == 1` 的断言失败。

**验收命令**：

```bash
PY=.scratch/vllm-env/bin/python
$PY -m pytest -q ml/vllm/code/final_project_tests.py \
  -k "throughput or kv_memory or engine_rejects or negative_prefix"
$PY ml/vllm/code/final_project_acceptance.py
```

**完成标准**：`EngineStats` 在 4 个请求、12 token prompt、8 token 输出下为 `steps=9`、`scheduled_tokens=76`、`max_batch_size=4`，共生成 32 token 且全部 bit-exact；MiniGPT 的 KV 账本为 512 B/token、64 块 × 4 槽 = 131,072 B（128 KiB），与张量实际字节数一致；对照 opt-125m（12 层 / 12 KV 头 / `head_dim=64` / FP16）为 36,864 B/token、`block_size=128` 时 4,718,592 B/块、135,552 token 对应约 4.654 GiB；5 类非法输入与写已缓存块均抛真实异常；脚本中的失败验收反例与 pytest 的 2 个负例按预期失败。

## 验收标准

### 一键验收命令

在仓库根目录执行（不启动 vLLM 引擎，不使用 GPU）：

```bash
cd /data/Learning-with-Claude
PY=.scratch/vllm-env/bin/python

# 0) 语法与导入检查
$PY -m py_compile ml/vllm/code/mini_vllm/*.py \
  ml/vllm/code/final_project_acceptance.py \
  ml/vllm/code/final_project_tests.py

# 1) 26 个 pytest 验收用例
$PY -m pytest -q ml/vllm/code/final_project_tests.py

# 2) 端到端演示（M1-M6 + 故意改错 + 失败验收反例）
$PY ml/vllm/code/final_project_acceptance.py
```

### 验收判定表

| 验收项 | 判定标准 | 测试 / 脚本 | 实测结果 |
|---|---|---|---|
| 前缀命中 | 12 token prompt 命中 12 token；最后 1 token 重算 | `test_prefix_hit_bit_exact_with_shared_prefix`、脚本 M1/M4 | 通过，`prefix_cached_tokens=12` |
| 前缀驱逐 | 4 块池压力下命中 8 → 0，`evictions=1` | `test_block_manager_eviction_under_pressure`、脚本 M1 | 通过 |
| 分页 attention | 分页与全序列前向 argmax 相同，`max_abs_diff < 1e-6` | `test_paged_forward_matches_full_forward`、脚本 M2 | 通过，`7.451e-08` |
| chunked prefill | 20 token 按预算 8 切为 8+8+4，前两步不采样 | `test_chunked_prefill_splits_budget`、脚本 M3 | 通过 |
| 连续批处理 | 两请求同 step 进入 batch，`num_running=2` | `test_continuous_batching_merges_two_requests`、脚本 M3 | 通过 |
| 抢占恢复 | `num_blocks=6` 触发 1 次抢占，B 重算后 bit-exact | `test_preemption_recompute_and_recovery`、脚本 M3 | 通过，B `preemptions=1`、`prefix_cached=8` |
| 贪心 bit-exact | 3 组 prompt + 批量 + 前缀命中均与 `naive_greedy` 相同 | `test_greedy_bit_exact_varied_prompts` 等 | 通过 |
| 流式输出 | 每请求 `token_index` 连续、按 step 产出、末事件 `finished` | `test_streaming_events_order_and_token_index`、脚本 M5 | 通过 |
| 吞吐与 KV 统计 | 32 token / 9 step / 76 调度 token / `max_batch=4`；KV 字节自洽 | `test_throughput_stats_shapes`、`test_kv_memory_accounting` | 通过 |
| 非法输入 | 空 prompt、越界 token、超长、重复 id、预算冲突均报错 | `test_engine_rejects_bad_inputs`、脚本 M6 | 通过 |
| 负例判别力 | 关闭前缀缓存、给足块容量时对应断言失败 | 2 个 `test_negative_*`、脚本 M6 | 通过（真实 `AssertionError`） |

### 实测输出：pytest

```text
$ .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/final_project_tests.py
..........................                                               [100%]
26 passed in 1.10s
```

分里程碑验收（真实运行，合计 4+4+6+6+2+4=26）：

```text
$ .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/final_project_tests.py -k "block_manager or slot_mapping"
4 passed, 22 deselected in 0.93s
$ .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/final_project_tests.py -k "paged or causal_attention"
4 passed, 22 deselected in 0.91s
$ .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/final_project_tests.py -k "chunked or continuous_batching or preemption or scheduler"
6 passed, 20 deselected in 0.98s
$ .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/final_project_tests.py -k "greedy or prefix_hit or deterministic"
6 passed, 20 deselected in 0.96s
$ .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/final_project_tests.py -k "streaming"
2 passed, 24 deselected in 0.93s
$ .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/final_project_tests.py -k "throughput or kv_memory or engine_rejects or negative_prefix"
4 passed, 22 deselected in 0.98s
```

### 实测输出：验收脚本

以下为本机一次真实运行（共享机器，吞吐数字每次会变；其余确定性字段应一致）：

```text
$ .scratch/vllm-env/bin/python ml/vllm/code/final_project_acceptance.py

== M1 BlockManager：refcount / 链式前缀缓存 / 驱逐 ==
allocate(3)=[0, 1, 2] cached_full_blocks=3 -> free=8
find_prefix(12+1 tokens) -> matched=[0, 1, 2] cached_tokens=12
acquire_prefix_blocks -> ref_cnt=1 free=5
eviction: free_queue=[1, 2] before=8 allocate(2)=[3, 0] after=0 evictions=1

== M2 PagedAttention：slot_mapping、物理 KV 池、与朴素前向对拍 ==
block_size=4 block_table=[3, 1, 5, 7] slots[:6]=[12, 13, 14, 15, 4, 5] slots[-3:]=[22, 23, 28]
forward_full vs forward_paged: max_abs_diff=7.451e-08 argmax=(47,47)
NaN guard: RuntimeError: gather read an unwritten slot (NaN guard)

== M3 MiniScheduler：chunked prefill / 连续批处理 / recompute 抢占 ==
chunked prefill plan (step, [(req, n, before)], sampled_events): [(1, [('P', 8, 0)], 0), (2, [('P', 8, 8)], 0), (3, [('P', 4, 16)], 1), (4, [('P', 1, 20)], 1), (5, [('P', 1, 21)], 1)]
chunked prefill output == naive_greedy: True
batch step 1: [('A', 6), ('B', 6)] num_running=2 max_batch=2
preemption: total=1 A.preemptions=0 B.preemptions=1 B.prefix_cached=8 steps=9
preemption recovery bit-exact vs naive_greedy: True

== M4 ModelRunner + MiniGPT：多 prompt 贪心 bit-exact ==
prompt[0] len=5 steps=6 tokens=[41, 9, 53, 41, 90, 45] bit_exact=True
prompt[1] len=9 steps=7 tokens=[7, 68, 72, 81, 47, 7] bit_exact=True
prompt[2] len=17 steps=8 tokens=[6, 69, 75, 30, 66, 69] bit_exact=True
prefix hit: cached_tokens=12 bit_exact=True

== M5 流式输出：TokenEvent 生成器逐 token yield ==
events=[('A', 64, 0, 1, False), ('B', 43, 0, 1, False), ('A', 19, 1, 2, False), ('B', 18, 1, 2, False), ('A', 3, 2, 3, True), ('B', 93, 2, 3, True)]
per-request (token_index, step): {'A': [(0, 1), (1, 2), (2, 3)], 'B': [(0, 1), (1, 2), (2, 3)]}
chunked stream (step, token_index)=[(3, 0), (4, 1)]

== M6 吞吐 / KV 账本统计 + 故意改错与失败验收反例 ==
batch=4 prompt=12 gen=8: generated=32 steps=9 max_batch=4 scheduled_tokens=76
throughput: 32 tokens / 22.0 ms = 1456.1 tok/s (共享机器，仅作演示，每次运行会变)
KV 账本 MiniGPT: layers=2 kv_heads=2 head_dim=16 dtype=float32 -> 512 B/token
KV 池: 64 blocks x 4 slots x 512 B = 131072 B (128.0 KiB); tensor actual=131072 B
对照 opt-125m FP16: 36864 B/token; block_size=128 -> 4718592 B/block; 135552 tokens -> 4.654 GiB
[故意改错] 空 prompt -> ValueError: prompt_token_ids must be non-empty
[故意改错] token 越界 -> ValueError: prompt token id outside vocab_size=97
[故意改错] 超 max_model_len -> ValueError: prompt + max_tokens exceeds max_model_len
[故意改错] 重复 request_id -> ValueError: duplicate request_id: r0
[故意改错] 预算 < max_num_seqs -> ValueError: max_num_batched_tokens must be >= max_num_seqs
[故意改错] 写已缓存块 -> RuntimeError: block 0 not writable (ref_cnt=1, cached=True)
[失败验收反例] AssertionError: prefix cache disabled: got 0

== 验收总结 ==
M1-M6 全部通过：前缀命中、抢占恢复、贪心 bit-exact、流式输出、吞吐/KV 统计均有真实输出。
故意改错与失败验收反例已按预期报错（见上方 [故意改错] / [失败验收反例]）。
```

### 失败验收反例说明

两条负例证明验收测试不是“永远为真”的摆设：

1. **关掉前缀缓存**：`enable_prefix_cache=False` 时，同样两次共享前缀的请求得到 `prefix_cached_tokens=0`；此时断言“命中 > 0”抛出 `AssertionError: prefix cache disabled: got 0`。对应 `test_negative_prefix_cache_disabled_fails_acceptance`。
2. **给足块容量**：`num_blocks=10` 时两条 9+6 token 的请求都能放下，`total_preemptions=0`；此时断言“抢占数 == 1”失败。对应 `test_negative_preemption_capacity_needs_enough_blocks`。

另外，`[故意改错]` 行是真实抛出的异常（空 prompt、越界 token、超 `max_model_len`、重复 id、预算冲突、写已缓存块），不是手写字符串。需要留意的一点：真实 vLLM 在关闭 chunked prefill 时会校验 `max_num_batched_tokens >= max_model_len`（`vllm/config/scheduler.py:403-412`），教学包只校验了预算与 `max_num_seqs`；如果读者把 `enable_chunked_prefill=False` 且 prompt 长度大于预算，调度器会反复无法准入。这是包的教学简化，也是 M6 可以补充的校验点。

## 评分表（100 分）

路线 A 按下面 8 个分项评分；90 分及以上为优秀，80–89 为良好，70–79 为合格，低于 70 建议返工后再提交。

| 分项 | 分值 | 满分标准 | 常见扣分 |
|---|---:|---|---|
| M1 BlockManager 与前缀缓存 | 15 | refcount、空闲队列顺序、链式哈希、满块缓存、命中共享与驱逐均正确；写保护与重复释放有真实异常 | 命中未排除最后 token；驱逐顺序错误；缺少不变量检查 |
| M2 PagedAttention 与 KV 池 | 15 | `slot_mapping` 公式正确；分页前向与全序列前向 argmax 一致且 `max_abs_diff < 1e-6`；NaN 守卫生效 | 把 token 下标当物理槽位；GQA 头复制错误；静默读未写槽位 |
| M3 调度器 | 20 | running/waiting 两段扫描；预算切分与 chunked prefill 正确；抢占释放块、清零进度、回 waiting 队首；抢占 step 跳过 waiting | 抢占后未回滚预算；未清空计算进度；chunk 中间采样 |
| M4 ModelRunner 与贪心正确性 | 15 | 3 组 prompt、批量与前缀命中场景全部与 `naive_greedy` 逐 token 一致；固定 seed 可复现 | 位置编码错位；块表长度不足；仅在单请求下验证 |
| M5 流式输出 | 10 | 生成器逐 token yield；`token_index`、`step`、`finished` 语义正确；prefill 未完成不产出 | 一次性返回全部 token；事件字段缺失或乱序 |
| M6 统计与 KV 账本 | 10 | `EngineStats` 字段可核对；KV 字节公式与张量实际字节一致；吞吐口径说明清楚且承认共享机器波动 | 编造吞吐数字；只给结论不给公式；无对照账本 |
| 测试与负例 | 10 | pytest 覆盖正常/边界/非法；至少有能失败的负例与故意改错的真实异常 | 只测 happy path；负例没有判别力；贴手写“输出” |
| 文档与可复现 | 5 | 命令可直接复制；源码锚点经核对；文件职责与边界清晰；`guided` /未实测标注诚实 | 命令缺前置；行号漂移；把未跑内容写成实测 |

**路线 B 折算**（同样 100 分，另加最多 10 分延伸）：patch 正确性与最小改动 30 分、真实引擎/CPU 验收证据 25 分、测试覆盖 20 分、边界与负例 10 分、文档与源码锚点 10 分、可复现命令 5 分。

## 参考实现

<details><summary>点开参考实作</summary>

参考实现位于 `ml/vllm/code/mini_vllm/`，由练习 D 维护并已通过练习 D 的测试；Final 的 `final_project_acceptance.py` 与 `final_project_tests.py` 只通过公开导入使用它。下面是包结构、关键职责、核心代码摘录与可直接复制运行的验收命令；完整源码以包内文件为准。

### 包结构与职责

```text
ml/vllm/code/mini_vllm/
├── __init__.py       约 10 行   公开导出（BlockManager、MiniVLLMEngine、MiniScheduler 等）
├── block_manager.py  约 175 行  物理块、refcount、空闲队列、链式 hash、命中/共享/驱逐/写保护
├── attention.py      约 132 行  cdiv、slot_mapping、因果 GQA attention、PagedKVCache 物理池
├── scheduler.py      约 234 行  Request/RequestStatus、两段扫描、token budget、chunked、抢占
├── model_runner.py   约 205 行  MiniGPTConfig/MiniGPT（2 层 GQA）、MiniModelRunner、naive_greedy
└── engine.py         约 144 行  step 编排、argmax 采样、cache_full_blocks、TokenEvent 流式输出
```

一次 `MiniVLLMEngine.step()` 的顺序（对应 `engine.py:96`）：

1. `MiniScheduler.schedule()` 产出 `SchedulerOutput`（哪些请求、各调度多少 token、抢占谁）。
2. `_validate_writable()` 检查本步要写的块都未被缓存、且被当前请求独占。
3. `MiniModelRunner.build_forward_specs()` 把调度结果翻译成 `positions`、`block_table`、`slot_mapping`。
4. `MiniGPT.forward_paged()` 写当前 chunk 的 K/V，按块表 gather 历史 K/V，做因果 attention 与 MLP。
5. `cache_full_blocks()` 把已经算满的块登记进链式前缀缓存，供后续请求命中。
6. 对拿到 logits 的请求取 argmax，`update_from_output()` 追加 token、判断结束并释放块。
7. 每个新采样的 token 生成一个 `TokenEvent`，由 `generate()` 立即 yield。

### 摘录 1：前缀命中保留最后一个 token（`block_manager.py:102`）

```python
def find_prefix(self, token_ids: Sequence[int]) -> tuple[list[int], int]:
    """只读探测完整块前缀命中；总留最后一个 token 重算以拿 logits。"""
    if not self.enable_prefix_cache:
        return [], 0
    token_tuple = tuple(token_ids)
    n_full = (len(token_tuple) - 1) // self.block_size
    matched: list[int] = []
    parent: BlockHash | None = None
    for i in range(max(0, n_full)):
        chunk = token_tuple[i * self.block_size : (i + 1) * self.block_size]
        h = self.hash_fn(parent, chunk)
        block_id = self.hash_to_block_id.get(h)
        if block_id is None:
            break
        block = self._get(block_id)
        if block.block_hash != h or block.tokens != chunk:
            break
        matched.append(block_id)
        parent = h
    return matched, len(matched) * self.block_size
```

`(len - 1) // block_size` 对应 vLLM 的注释“最后一个 token 必须重算以产生 logits”（`vllm/v1/core/kv_cache_manager.py:345-351`）。因此 12 token prompt、`block_size=4` 时，即便 3 个满块都在缓存里，`find_prefix` 也只回报 2 个块（8 token）——但实际请求的 12 token 前缀在 M4 用例中命中 12，因为请求 prompt 是 13 token（共享 12 + 尾部 1）：`(13-1)//4 = 3` 块。两种调用对比正好说明“命中上限是 prompt 长度减 1”。

### 摘录 2：槽位映射（`attention.py:13`）

```python
def build_slot_mapping(
    positions: Sequence[int], block_table: Sequence[int], block_size: int, num_blocks: int
) -> list[int]:
    """slot = block_table[pos // block_size] * block_size + pos % block_size。"""
    if block_size <= 0 or num_blocks <= 0:
        raise ValueError("block_size and num_blocks must be positive")
    slots: list[int] = []
    for pos in positions:
        if pos < 0:
            raise ValueError(f"position must be non-negative, got {pos}")
        logical = pos // block_size
        if logical >= len(block_table):
            raise IndexError(f"logical block {logical} not mapped by block_table")
        phys = block_table[logical]
        if phys < 0 or phys >= num_blocks:
            raise IndexError(f"physical block {phys} outside [0, {num_blocks})")
        slots.append(phys * block_size + pos % block_size)
    if len(set(slots)) != len(slots):
        raise ValueError(f"duplicate physical slot in mapping: {slots}")
    return slots
```

`block_table=[3,1,5]`、`block_size=4`、位置 `0..9` 得到 `[12,13,14,15,4,5,6,7,20,21]`；逻辑块 2 映射到物理块 5，偏移 `0..1`。真实 vLLM 在 Triton kernel 里用同一条公式 `block_numbers * kv_block_size + block_offsets`（`vllm/v1/worker/gpu/block_table.py:420-427`）。

### 摘录 3：抢占与 waiting 准入（`scheduler.py:118`、`:167`）

```python
def _preempt_request(self, req: Request) -> None:
    self._release_blocks(req)
    req.num_computed_tokens = 0
    req.status = RequestStatus.PREEMPTED
    req.num_preemptions += 1
    self.total_preemptions += 1
    self.waiting.appendleft(req)
```

```python
# 第二段：本步有抢占则跳过 waiting；waiting 分配失败不抢占 running。
if not preempted:
    while self.waiting and token_budget > 0 and len(self.running) < self.max_num_seqs:
        req = self.waiting[0]
        old_hit = req.prefix_cached_tokens
        if not req.block_table and req.num_computed_tokens == 0:
            cand_blocks, cand_tokens = self.block_manager.find_prefix(req.all_token_ids)
        else:
            cand_blocks, cand_tokens = [], req.num_computed_tokens
        gap = req.num_tokens - (cand_tokens if not req.block_table else req.num_computed_tokens)
        if not self.enable_chunked_prefill and gap > token_budget:
            break
        n = min(gap, token_budget)
        if cand_blocks:
            self.block_manager.acquire_prefix_blocks(cand_blocks)
            req.block_table = list(cand_blocks)
            req.num_computed_tokens = cand_tokens
            req.prefix_cached_tokens += cand_tokens
        if self._allocate_for(req, req.num_computed_tokens + n) is None:
            if cand_blocks:
                self.block_manager.free(cand_blocks)
                req.block_table.clear()
                req.num_computed_tokens, req.prefix_cached_tokens = 0, old_hit
            break
        self.waiting.popleft()
        req.status = RequestStatus.RUNNING
        self.running.append(req)
        scheduled.append(ScheduledRequest(req.request_id, n, req.num_computed_tokens, True))
        token_budget -= n
```

（摘录为便于阅读做过合并与省略，运行时以包内文件为准。）抢占把 `num_computed_tokens` 清零，但已算满的前缀块仍在缓存里；B 重新入队后先 `find_prefix`，命中 2 个满块 = 8 token，于是不必从头重算所有 prompt，输出仍保持 bit-exact。

### 摘录 4：step 编排与流式生成（`engine.py:96`、`:130`）

```python
sched_out = self.scheduler.schedule()
self._validate_writable(sched_out)
runner_out = self.runner.execute(sched_out, self.scheduler.requests)
for s in sched_out.scheduled:
    req = self.scheduler.requests[s.request_id]
    self.scheduler.block_manager.cache_full_blocks(
        req.block_table, req.all_token_ids, req.num_computed_tokens
    )
sampled = {req_id: int(torch.argmax(logits).item())
           for req_id, logits in runner_out.logits.items()}
update = self.scheduler.update_from_output(sched_out, sampled)
# 每个 sampled token 生成 TokenEvent；generate() 逐个 yield
```

```python
def generate(self) -> Iterator[TokenEvent]:
    """生成器流式输出：每采样一个 token 立即 yield。"""
    while self.scheduler.has_unfinished_requests:
        yield from self.step().events
```

### 摘录 5：朴素基线（`model_runner.py:195`）

```python
def naive_greedy(model: MiniGPT, prompt_token_ids: Sequence[int], max_tokens: int) -> list[int]:
    """无 KV cache、无分页：每步重算整段序列并取 argmax。"""
    if not prompt_token_ids or max_tokens <= 0:
        raise ValueError("prompt must be non-empty and max_tokens positive")
    seq, generated = list(prompt_token_ids), []
    with torch.inference_mode():
        for _ in range(max_tokens):
            next_token = int(torch.argmax(model.forward_full(seq)[-1]).item())
            generated.append(next_token)
            seq.append(next_token)
    return generated
```

### 复制即跑

```bash
cd /data/Learning-with-Claude
PY=.scratch/vllm-env/bin/python

# 练习 D 的端到端演示（同一包的测试在 practice_d_tests.py）
$PY ml/vllm/code/practice_d_mini_vllm.py

# 本 Final 的 M1-M6 演示与 26 个验收测试
$PY ml/vllm/code/final_project_acceptance.py
$PY -m pytest -q ml/vllm/code/final_project_tests.py

# 若把包复制到别处，指定导入路径即可
PYTHONPATH=ml/vllm/code $PY -c "from mini_vllm import MiniVLLMEngine, MiniGPT; print(MiniGPT(seed=7).config)"
```

最后一条命令的真实输出为：

```text
MiniGPTConfig(vocab_size=97, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_position_embeddings=256)
```

</details>

## 路线 B：给真实 vLLM 0.35.0 做端到端 feature

路线 B 适合已经读完 Ch 17、Ch 31、Ch 32 与练习 E 的读者。任务是在真实 vLLM 0.35.0 上做一个可合入的端到端改动，三选一：（1）实现一个自定义 `LogitsProcessor`（例如禁止某个 token 或按规则强制输出），通过 `SamplingParams.logits_processors` 传给引擎，在 CPU 的 `facebook/opt-125m` 上验证生效，并写单元测试覆盖可调用对象；（2）实现一个调度策略/插件原型：基于 `.scratch/vllm-src-v0.35.0/` 的 `Scheduler.schedule` 与 `RequestQueue`，加一个开关或策略类，配套模拟测试；（3）在源码树里做最小 patch（例如新增调度配置开关），跑通 `tests/v1/core/test_scheduler.py` 的相关用例。参考 [Ch 17 — 结构化输出与 logits processor](./17-structured-output-and-logits.md)、[Ch 32 — 改动实战：从定位到提交](./32-contribution-workflow.md) 与 [练习 E — 给真实 vLLM 做一个小改动](./practice-e-vllm-patch.md)。

验收要求：提交 patch 文件与测试文件；单元测试可在纯 Python 或 CPU 上复现；如果需要启动真实引擎或 GPU，命令与预期结果标 `guided`，并保留真实报错或日志；至少要有一个负例（例如禁用 processor 后行为回到基线，或非法参数抛 `ValueError`）。评分按上面的“路线 B 折算”执行；改动要遵循先例优先、最小 diff、NFC 与功能改动分离的原则。

本机不启动引擎，因此路线 B 的引擎级验证在这里不做；练习 E 已给出 opt-125m CPU 上 `logits_processors` 的可运行路径（需要 `LD_PRELOAD` 与 `TRITON_DEFAULT_BACKEND=cpu`，见 Ch 00/Ch 05）。如果你只完成路线 A，同样达到 Final 的核心目标。

## 延伸挑战

1. **优先级与 abort（Ch 15）**：把 `MiniScheduler` 的 waiting 队列换成 FCFS/priority 两种策略，加入 `abort_request` 释放块并移出队列；验收：priority 模式抢占最低优先级请求，abort 后 `num_free` 恢复，测试覆盖未知 id 与重复 abort。
2. **部分块写时复制（Ch 07）**：让未满块也能被共享（例如两个请求共享同一前缀的最后一个部分块），写入前检查 `ref_cnt > 1` 并复制到新块；验收：共享请求生成不同后缀时互不污染，`num_cows` 计数正确。
3. **前缀缓存指标与淘汰策略（Ch 08 / 27）**：记录块命中、驱逐、重用率，支持 LRU/偶发 touch；验收：构造 3 组共享前缀，打印每请求命中 token 与全局命中率，并与手算一致。
4. **采样参数（Ch 21）**：在 `MiniModelRunner` 后加入温度、top-k、top-p、重复惩罚与每请求 seed；验收：温度 0 时与贪心 bit-exact，固定 seed 可复现，参数非法抛 `ValueError`。
5. **增量反分词与 stop 字符串（Ch 21 / 26）**：把 `TokenEvent` 接到一个简化的字节级 detokenizer，处理 UTF-8/汉字边界与 stop 序列；验收：多字节字符不被截断，stop 命中后停止并设置 `finish_reason`。
6. **投机解码草案（Ch 16）**：在调度器里加入 draft token 的调度与拒绝采样；验收：greedy 等价性测试、接受率统计、拒绝时 KV 回滚。
7. **HTTP/SSE 包装与 `/metrics`（Ch 25 / 26 / 27）**：用标准库 `http.server` 或 `asyncio` 暴露流式接口与 Prometheus 文本；验收：两个并发请求的 SSE 顺序与统计字段正确（不引入新依赖）。
8. **chunked prefill 关闭时的配置校验（Ch 13 / 29）**：补齐 `max_num_batched_tokens >= max_model_len` 校验（`vllm/config/scheduler.py:403-412`），让非法配置在构造期报错而不是空转。

## 自我检核

- [ ] 为什么 `find_prefix` 用 `(len(token_ids) - 1) // block_size` 而不是 `len // block_size`？13 token、`block_size=4` 时命中多少？
- [ ] 块可写的三个条件是什么？写一个 `ref_cnt=2` 或已有 `block_hash` 的块会发生什么？
- [ ] 为什么空闲队列中未缓存块放队头、缓存块放队尾？这对命中率意味着什么？
- [ ] `slot_mapping` 的公式是什么？`block_table=[3,1,5]`、位置 9 对应哪个物理槽位？
- [ ] 一次 `schedule()` 为什么先扫 running 再扫 waiting？本 step 发生抢占后为什么跳过 waiting？
- [ ] recompute 抢占做了哪四件事？B 被抢占后为什么仍能命中 8 token 前缀？
- [ ] 20 token prompt、预算 8、`max_tokens=3` 时，调度序列与采样事件分别是什么？
- [ ] 分页前向与全序列前向的差异来自哪里？为什么最终 greedy token 仍要求 bit-exact？
- [ ] 流式 API 为什么在 prefill chunk 期间没有事件？如何判断一个请求已经结束？
- [ ] MiniGPT 的 KV 账本怎么算（2 层、2 个 KV 头、`head_dim=16`、float32）？opt-125m 的 36,864 B/token 又怎么来？
- [ ] 关掉前缀缓存或加大块池后，哪两条验收断言会失败？这说明了什么？
- [ ] 本实现故意没有覆盖哪 7 章？其中哪些是 `guided`，哪些可以当作延伸挑战？

## 延伸阅读

- **[vLLM v0.35.0 源码](https://github.com/vllm-project/vllm/tree/v0.35.0)**：读 `vllm/v1/core/sched/scheduler.py`、`vllm/v1/core/block_pool.py`、`vllm/v1/core/kv_cache_utils.py`、`vllm/v1/worker/gpu/block_table.py`；本页所有 `file:line` 的最终依据。前提：会读 Python，先看本页“关键机制与源码锚点”表。
- **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)**（Kwon et al., SOSP 2023）：读分页 KV 与 block table 的动机、内部/外部碎片分析；对应 M1/M2 的设计来源。前提：了解注意力与 KV cache 的基本形状。
- **[vLLM V1: A Major Upgrade to vLLM's Core Architecture](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)**：读 V1 为什么重写调度器、为什么把 prefill 与 decode 统一到 token budget；对应 M3 与“一条数据流”。前提：读过 Ch 04。
- **[vLLM 架构总览（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/arch_overview.md)**：读 EngineCore、Executor、Worker 的进程边界与 step 循环；对照本页 `MiniVLLMEngine.step` 的简化版。前提：知道进程、队列与 RPC 的基本概念。
- **[Prefix Caching 设计文档（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/prefix_caching.md)**：读块哈希、命中、缓存淘汰与多租户注意事项；对应 M1 与“保留最后一个 token”。前提：读过 Ch 08。
- **[vLLM 指标设计（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/metrics.md)**：读指标命名与语义，对照 M6 的 `EngineStats`；前提：读过 Ch 27。
- **[vLLM 官方文档](https://docs.vllm.ai/)**：查配置项、特性开关与平台差异；与 CPU/GPU 默认值相关的结论仍需回到 v0.35.0 源码核对。

→ [返回课程首页 README](./README.md)
