# Ch 33 — 全课串联与性能模型

> **目标**：把 Ch 00–32 的概念收束成一张“请求 → token”的数据流图，建立 decode 吞吐 / prefill 计算 / KV 容量的直觉模型，知道每个调优旋钮作用在哪个变量上，并能对“吞吐低 / TTFT 高 / OOM”给出有依据的排查顺序。

> **环境**：本章的性能计算由 `ml/vllm/code/33_roofline_playground.py` 在纯 Python 中完成（无引擎启动）；带宽/算力输入为显式假设，不是本机 benchmark。模型账本沿用本机 `facebook/opt-125m` 与 Ch 00 日志（`135,552` KV tokens、`block_size=128`、FP16 KV `36,864 B/token`）；GPU 专属调优结论以 v0.35.0 文档与源码为准，相关实测标 `guided`。

## 为什么需要这个？

学完 34 章后，脑子里可能有一堆各自正确的局部结论：PagedAttention 消除碎片、chunked prefill 改善 ITL、prefix caching 减少重复计算、KV 量化省显存、投机解码提高吞吐、`max_num_seqs` 控制并发……但这些结论如果不在同一张图上，做题和面试时会互相打架：

- 为什么把 `max_num_batched_tokens` 调大，吞吐可能上去、TTFT 可能下降，但 ITL 变差？
- 为什么 batch 调大后，decode 吞吐不按线性增长？
- 为什么 OOM 有时发生在启动、有时发生在运行中，却表现出“请求卡住/被抢占”而不是直接崩溃？
- 为什么 `kv_cache_dtype=fp8` 能多放请求，却不一定让每条请求都更快？

系统性能不是单点开关，而是**一条由容量、带宽、算力、调度延迟共同约束的链**。这一章做三件事：把 34 章的概念钉在同一张数据流图上；用一个可算、可解释的性能直觉模型把变量关系写出来；再把“旋钮 → 变量 → 症状”对应起来，形成排查手册。

## 先建立直觉

先回忆 LLM 推理的两段生命周期（Ch 01/02）：

```
一次请求：
  prompt tokens ──prefill──▶ 填满 KV cache，产出第 1 个 token（TTFT 的主要部分）
                                │
                                ▼
                   decode step 1: 读 W + KV，产 1 token
                   decode step 2: 读 W + KV，产 1 token
                   ...
                   decode step N: 直到 EOS / max_tokens / stop
                   （TPOT / ITL 的主要部分）

prefill 的特征：一次处理很多 token（prompt），算力密集（compute-bound）
decode 的特征：每请求每 step 只产 1 个 token，权重读一次被 batch 分摊，访存密集（memory-bound）
```

vLLM 的核心贡献，是把这段生命周期从“一个请求独占一条流水线”改成“每 step 重新组 batch”（Ch 03/12）：prefill 和 decode 可以同处一个 batch、请求可以在 step 边界进出、KV cache 按 block 管理（Ch 06/07/09）、相同前缀可以共享 block（Ch 08）。

再往外看一层：**服务系统的性能由四个量共同决定**：

| 量 | 含义 | 主要由什么决定 | 对应章节 |
|---|---|---|---|
| 容量 `C` | 同时能容纳多少 token / 请求 | 显存总量 − 权重 − 激活/预留；KV 每 token 字节；`gpu_memory_utilization`、`max_model_len`、`kv_cache_dtype` | Ch 02/06/11/23 |
| 带宽 `BW` | 每秒能从显存读多少字节 | GPU 显存带宽、有效利用率、KV 读取量、batch 大小 | Ch 02/21/28 |
| 算力 `F` | 每秒能算多少 FLOPs | prefill token 数、模型参数量、attention 长度、量化/内核 | Ch 02/22/23/24 |
| 延迟 `L` | 排队 + 调度 + kernel 启动 + 首 token 等待 | `max_num_batched_tokens`、chunked prefill、抢占、prefix hit、batch 组成 | Ch 13/14/28/29 |

后面所有调优，本质都是在问：**此刻哪一项是瓶颈？我把旋钮拧向让这一项变大，会不会把别的项挤坏？**

## 一张图串起 34 章

下面这张图按“一个请求从进入到吐出 token”的顺序排布，方括号里是章号。读图时建议用手指沿箭头走一遍，每经过一个框，回忆那一章要解决的核心问题。

```
                         ┌──────────────────────────────┐
  HTTP / OpenAI API ───▶ │ [25] vllm serve / API server │
  (client 请求/SSE)      │ [26] request trace / render  │
                         └──────────────┬───────────────┘
                                        │ tokenize / validate / render
                                        ▼
                         ┌──────────────────────────────┐
                         │ [17] structured outputs /    │
                         │      logits processors       │
                         │ [26] InputProcessor          │
                         └──────────────┬───────────────┘
                                        │ add_request (Request)
                                        ▼
┌───────────────────────────────────────────────────────────────────────┐
│ [04] EngineCore.step()                    [31] 源码入口              │
│   ├─ [12,13,15] Scheduler.schedule()                                  │
│   │     ├─ waiting 队列：FCFS / priority / admission [15]             │
│   │     ├─ token budget: max_num_batched_tokens / max_num_seqs [13,28]│
│   │     ├─ prefix lookup: get_computed_blocks() [08]                  │
│   │     ├─ KV allocation: KVCacheManager → BlockPool [06,07,10,11]    │
│   │     ├─ chunked prefill + continuous batching [12,13]              │
│   │     ├─ preemption: 无空闲 block 时回退 waiting [14]               │
│   │     └─ spec decode draft tokens / grammar bitmask [16,17]         │
│   │           └──▶ SchedulerOutput（req_id → token 数、block ids 等）  │
│   │                                                                    │
│   ├─ [18,19,22,24] Executor → Worker → ModelRunner.prepare_inputs()   │
│   │     ├─ positions / seq_lens / block_tables / slot_mapping [18]    │
│   │     ├─ model adapter: load_weights / forward [19]                 │
│   │     ├─ [09,20] AttentionBackend + AttentionMetadata + kernel      │
│   │     ├─ [22,30] TP / PP / DP / EP、KV connector                 │
│   │     ├─ [23] MoE / quantization / FP8 KV                            │
│   │     ├─ [24] torch.compile / CUDA graph（GPU guided）              │
│   │     └─ [21] Sampler: top-k/top-p/penalties/grammar [17]           │
│   │           └──▶ ModelRunnerOutput（sampled token ids、logprobs）   │
│   │                                                                    │
│   └─ [13,14,21] Scheduler.update_from_output()                        │
│         ├─ append token / finish（EOS、stop、max_tokens）             │
│         ├─ preemption / cache block 回收 [07,08,14]                   │
│         └──▶ EngineCoreOutputs                                        │
└───────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
                         ┌──────────────────────────────┐
                         │ [21,25,26] OutputProcessor → │
                         │ incremental detokenizer →    │
                         │ SSE / JSON / RequestOutput   │
                         └──────────────┬───────────────┘
                                        │
                                        ▼
                         ┌──────────────────────────────┐
                         │ [27] metrics / logs / traces │
                         │ [28] benchmark & tuning      │
                         │ [29] troubleshooting         │
                         │ [30] distributed scale-out   │
                         │ [31] source map / [32] patch │
                         │ [33] 本章：把因果串起来      │
                         └──────────────────────────────┘
```

图外的地基与首条链路也在这里钉住：**[00]** 环境与证据基线 → **[01]** 自回归/prefill+decode → **[02]** KV 账本与 TTFT/TPOT/吞吐 → **[03]** 为什么 vLLM → **[05]** 第一条生成链路。后面的 [04]–[33] 都建立在这五章的概念上。

把这张图压缩成一句话：**请求在后端被调度，调度结果变成模型输入，模型输入由 attention/KV/并行/量化/编译共同执行，执行输出回到调度器改变请求状态，最后由输出栈和指标栈呈现给用户与运维。**

一个常见的误解是“图里每个框都是独立模块，可以分别调优”。实际上它们是强耦合的：

- `max_num_batched_tokens` 既决定 prefill chunk 大小，也影响 decode 的 ITL（Ch 13/28）。
- KV 分配失败会触发抢占（Ch 14），抢占又会重算 prefill（更多算力与 KV 压力），形成正反馈（Ch 14/29）。
- prefix caching 减少重复计算，但保留的 block 会占用 KV 容量，逼走正在运行的请求（Ch 08/11）。
- spec decode 增加每次 target forward 的验证 token 数，也增加 draft 模型/KV 与调度预算，收益取决于接受率（Ch 16/28）。

## 性能模型：decode 吞吐与 prefill 计算

### 直觉公式与它的严格版本

从最简的 roofline 直觉开始：decode 每生成一个 token，需要把模型权重（`W` 字节）从显存读一遍；一个 batch 有 `B` 条请求，权重读一次被 `B` 个 token 分摊，所以在“权重流量主导、算力充足、kernel 开销可忽略”的假设下：

```text
decode 吞吐（tokens/s）≈ B × BW_eff / W
                        = (1 + (B - 1)) × (BW_eff / W)
```

这里 `BW_eff` 是**有效**显存带宽（不是厂商标称峰值），`W` 是权重字节数。这个式子的含义很直接：单条请求的 decode 速度受 `BW_eff / W` 限制；增加 batch 把权重读取成本摊薄，吞吐近似线性增长，但单条请求的延迟（TPOT）并不会同步变好。

但必须把假设补上，否则会错误预测长上下文和大 batch。decode 每 step 还要读取每条请求的 KV cache：若 `KV` 是每 token KV 字节数，上下文长度为 `L`，则 `B` 条请求一次 step 读取的 KV 总量是 `B × KV × L`。因此更完整的访存模型是：

```text
T_step ≈ (W + B × KV × L) / BW_eff          （假设 memory-bound，忽略计算与 kernel 开销）
throughput = B / T_step
           = B × BW_eff / (W + B × KV × L)
```

什么时候能退回简式？当 `B × KV × L << W` 时，分母近似为 `W`。对长上下文、大 batch、小模型（如 125M）或 KV 读放大的场景，KV 项不能忽略。更进一步，实际 step 时间还要加上：

- 计算下界：`T_compute = FLOPs_per_step / F_eff`；decode 每 token 前向约 `2 × params` FLOPs（乘加算 2 次）再加 attention 项；
- 调度/通信/启动开销：小 batch 或小 kernel 下，kernel launch、进程间通信（TP）、Python/调度器开销会显著；
- 实际 `BW_eff` 远低于标称带宽，受 occupancy、读写混合、L2 命中、并发争用影响；
- batch 内请求长短不一致时，padding、block 碎片、attention 掩码会造成额外浪费。

因此上式是**直觉模型与上限估计，不是 benchmark**。它的用途是判断“哪个变量在主导”，再用 Ch 28 的实测确认。

### 用真实账本跑一遍

`33_roofline_playground.py` 把 opt-125m 的结构参数、KV 账本和假设带宽代入模型。先看脚本的前两部分真实输出（假设 `BW_eff = 1000 GB/s`，纯属示例，非本机实测吞吐）：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/33_roofline_playground.py
```

```text
== 1) OPT-125M 与 KV cache 账本 ==
model=facebook/opt-125m layers=12 hidden=768 heads=12 kv_heads=12 head_dim=64
params_derived=125,239,296  (OPT 结构公式；与 transformers 实例化结果 125,239,296 对齐)
weights_fp16=250,478,592 B = 250.48 MB = 238.88 MiB
kv_token_fp16=36,864 B/token; kv_token_fp8=18,432 B/token
log_kv=135,552 tokens -> 4.6538 GiB (约 4.65 GiB)
block_size=128 -> block_bytes=4,718,592 B; blocks=1,059
concurrency_at_256_tokens=blocks/(256/128)=529.50x

== 2) decode 带宽模型（假设有效带宽 BW_eff=1000 GB/s，FP16 权重）==
公式: naive_tps = B*BW/W ; kv_aware_tps = B*BW/(W + B*KV_per_token*L)
  B    ctx    KV_GB  total_GB  naive_tok/s  kv_aware_tok/s  step_ms
  1    512    0.019     0.269       3992.4          3712.6    0.269
  1   4096    0.151     0.401       3992.4          2490.8    0.401
  8    512    0.151     0.401      31938.9         19926.6    0.401
  8   4096    1.208     1.458      31938.9          5485.3    1.458
 32    512    0.604     0.854     127755.4         37450.6    0.854
 32   4096    4.832     5.082     127755.4          6296.3    5.082
```

这张表值得逐行读懂：

- 账本部分与 Ch 00/02 对上：每 token KV `36,864 B`，日志的 `135,552` tokens 对应 `1,059` 个 128-token block、`529.50x` 并发（`135,552 / 256 = 529.5`）。这说明 Ch 00 日志不是黑盒，而是由 KV 公式、block size、可用内存共同推出来的。
- `naive_tok/s` 只随 `B` 线性增长，在相同 `B` 下不随 `L` 变化；这正是“只看权重”的盲点。
- `kv_aware_tok/s` 随上下文长度明显下降；`B=32, L=4096` 时，KV 读取 `4.832 GB` 已经远大于权重 `0.250 GB`，`naive` 给出的 `127,755 tok/s` 比考虑 KV 的 `6,296 tok/s` 高约 20 倍。**长上下文 + 大 batch 时，KV 读取代替权重成为主要访存流量。**
- 当 `B=1` 时，`L` 从 512 增到 4096，`kv_aware` 从 `3,712.6` 降到 `2,490.8`；单条请求变慢，但大 batch 的聚合吞吐仍可能更高。

为什么 125M 小模型上 KV 这么显眼？因为 `W` 只有 250 MB，而 `B × KV × L` 随 batch 和上下文线性涨。对 7B/70B 模型，`W` 大得多，在较短上下文下权重项更主导；但 `B` 和 `L` 增大后，KV 项仍会追上（Ch 02 的 GQA/量化讨论正是为了压低这一项）。

### prefill 是另一套账：计算为主

prefill 一次处理 `L` 个 prompt token，线性层 FLOPs 约为 `2 × params × L`；attention 的 QK^T 与 AV 随 `L^2` 增长，在因果掩码下每层约 `2 × hidden × L^2` FLOPs。脚本第 4 部分（真实输出）：

```text
== 4) prefill 计算量粗分：线性层 vs 注意力（单条 prompt，因果掩码）==
linear_flops ≈ 2*params*tokens ; attn_flops ≈ 2*layers*hidden*L^2
prompt_L  linear_GFLOP  attn_GFLOP  attn/linear
     512         128.2         4.8         3.8%
    2048         513.0        77.3        15.1%
    8192        2051.9      1237.0        60.3%
```

含义：短 prompt 的 prefill 主要由线性层权重算力决定；长 prompt 到 8K 时，attention 的计算量已接近线性层的 60%，并且还要读写更长的 KV。真实系统里还要加上：

- 每个 token 的 KV 写入；
- chunked prefill 把长 prompt 切成多段，切分本身与调度带来额外步骤；
- prefix caching 命中后，已缓存前缀的 prefill 计算可跳过（Ch 08），实际要算的 token 数变小；
- 多卡 TP/PP 会引入通信开销（Ch 22/30），FlashAttention/Triton 等内核会改变常数因子（Ch 20/24）。

所以 prefill 侧的关键不是“背一个公式”，而是理解：**TTFT 由排队等待 + 实际要算的 prefill token 数 / 有效算力 + 首 token 后处理构成**。这也解释了为什么优化 TTFT 的手段（提高 prefill 预算、prefix 命中、优先级、PD 分离）和优化 decode 吞吐的手段不总是一致。

## 旋钮 → 变量映射

下表以 v0.35.0 的配置语义为准（可对照 `vllm/config/scheduler.py`、`vllm/config/cache.py`、`vllm/config/speculative.py` 与 `docs/configuration/optimization.md`）。同一个旋钮经常同时影响多个变量，表里列出主要矛盾。

| 旋钮 | 直接作用的变量 | 调大 / 开启的效果 | 代价、边界与联动 | 章节 |
|---|---|---|---|---|
| `max_num_batched_tokens` | 每 step 的 token budget（prefill chunk + decode 的总预算） | 更大：单 step 处理更多 prefill token，TTFT 更好、prefill 吞吐更高；文档建议大模型/大 GPU 上吞吐可 >8192 | 更大：decode 被 prefill 挤压时 ITL/TPOT 变差；激活/调度开销上升。较小：ITL 改善但 chunk 变多、TTFT 变差。chunked prefill 关闭时还要求 ≥ `max_model_len` | Ch 13/28 |
| `max_num_seqs` | 单 step 最多并发序列数 `B`；也决定 runner 的 per-request 缓冲区上限 | 更大：权重读被更多 token 摊薄，decode 吞吐上升（直到带宽/KV/抢占饱和） | 更大：KV 需求 `B × KV × L` 上升，preemption 风险增加，TPOT 可能变差；受 `gpu_memory_utilization`/KV block 数限制 | Ch 13/14/28 |
| `gpu_memory_utilization` | 设备内存中给 vLLM 的预算比例 → 权重/激活后可用于 KV 的内存 `C` | 更大：KV block 数增加，可容纳更多并发/更长上下文（在估计式 sizing 的平台） | CUDA/ROCm 上 v0.35.0 的 extensible KV 默认 1.0，调低会把内存留给 KV 之外；其他平台/估计式 sizing 默认 0.92，调低直接减少 KV。过大在启动/共驻时 OOM；过小 KV 不足→抢占（本机 CPU 0.9 会触发 Ch 00 的可用内存报错，课程统一 0.4） | Ch 11/28/29 |
| `kv_cache_dtype` | 每元素 KV 字节数（FP16=2B，FP8=1B）→ 每 token KV 字节 `KV` 与总容量 | FP8：`KV` 减半、同样显存可多放约 2 倍 KV token、KV 读取流量减半（理想模型下长上下文吞吐可提升，脚本示例中 `B=32,L=4096` 从 6,296 → 12,001 tok/s） | 依赖后端/设备支持与精度影响；不是所有平台/模型都支持或等价；不改变权重 `W` 与算力下界；需验证精度与内核支持 | Ch 23/28 |
| chunked prefill | 是否把长 prompt 切片并让 decode 与 prefill 同 batch；每 step 的 chunk 大小由 token budget 决定 | 开启（V1 默认在适用时启用）：decode 优先，减少长 prefill 阻塞，提升混合 batch 利用率 | chunk 太小：prompt 被切成很多 step，TTFT 变差、元数据开销增加；budget 太大：decode 被拖慢、ITL 变差。与 `max_num_batched_tokens` 强耦合 | Ch 13/28 |
| APC（`enable_prefix_caching`） | 缓存命中后**需要重算的 prompt token 数**、可复用的 KV block、block hash 查找开销 | 命中时跳过已算前缀，TTFT 与 prefill 算力下降；相同前缀的并发请求可共享 block，KV 容量利用率提高 | 缓存 block 会占用显存/保留更久，可能挤压运行中请求；hash 计算与 lookup 有开销；低共享率或高并发换入换出时收益有限；多租户要注意 hash 选择与安全（Ch 08） | Ch 08/11 |
| 投机解码（`speculative_config`） | 每个 target step 被接受的新 token 数（接受长度）与额外 draft/verify 计算、KV/slot 需求 | 接受率高时，同样的 target forward 产出更多 token，decode 吞吐提高；短输出/高预测性任务更可能受益 | draft 模型/草稿计算、额外 KV 与调度预算；接受率低时变慢；不等于所有请求都加速。v0.35.0 的 `max_num_scheduled_tokens` / draft slots 会参与预算分配 | Ch 16/28 |

补充两个常被忽略的旋钮：

- `enforce_eager`：跳过编译与 CUDA graph 捕获（`docs/configuration/optimization.md` 的 Faster Startup），启动快、稳态 decode 变慢；用于开发/启动时间验证，而不是吞吐优化（Ch 24/28，GPU guided）。
- `max_model_len`：决定单请求可接受的最大上下文，既影响 admission（超长直接拒绝），也影响 KV 需求上限；设得过大会让 KV 容量评估偏悲观/或让长请求挤占并发（Ch 11/15/29）。

## 三种真实调优 case

下面的 case 是“根据指标和账本走排查树”的示范，数字与条件相关；不要背结论，要背**顺序**与**看哪个证据**。

### Case A：吞吐低（tokens/s 上不去）

**症状**：请求不报错，但总吞吐低；可能 `vllm:num_requests_running` 一直很小，或多个请求在 waiting。

**先查**：

1. **并发是否被容量卡住**：看 `vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:kv_cache_usage_perc`。若 KV usage 很高、running 小、waiting 多，瓶颈是 KV 容量而不是模型算力。用 Ch 11 的方法算：可用 block 数 / 每请求 block 数；对照 `max_model_len` 与平均总长度。
2. **是否在频繁抢占**：看 `vllm:num_preemptions`（`loggers.py:753`）、`vllm:request_num_preemptions`；抢占后请求回 waiting 并重算 prefill（Ch 14），吞吐会掉。降低 `max_num_seqs`、减少 `max_model_len`、提高可用 KV（`gpu_memory_utilization`/TP）能缓解。
3. **batch 是否足够大**：若 `max_num_seqs` 很小或请求并发本身不足，decode 每 step 读一次权重却只产出很少 token，带宽利用率低。对比性能模型：`B` 小则 `B × BW / W` 上不去；增加并发/`max_num_seqs`（在 KV 允许的前提下）能摊薄权重。
4. **长上下文 KV 是否在拖带宽**：按上表算 `B × KV × L` 与 `W` 的比例。若 KV 主导，优化方向是 GQA/MQA、FP8 KV、缩短上下文、APC 复用（Ch 02/08/23），而不是继续加 batch。
5. **prefill 是否在抢时间**：若长 prompt 多且 `max_num_batched_tokens` 很大，prefill 占用大量 token budget，decode 的 step 变慢；看 `vllm:request_prefill_time_seconds` 与 `vllm:inter_token_latency_seconds`。吞吐和延迟要一起看，防止把 ITL 拖坏。
6. **内核/编译/并行**：确认是否 `enforce_eager`、是否启用了编译/CUDA graph、TP 通信是否过重（`guided`，Ch 22/24/28）。

**动作示例**：一个 256-token 上限、opt-125m、`gpu_memory_utilization=0.4` 的 CPU 环境（Ch 00 基线）受内存限制，并发上限由 `1,059 blocks / 2 = 529.5` 推出；如果你的实例只有几十个 block 可用，先解决 KV 容量（内存/利用率/长度），再谈 batch。对 GPU 上的大模型，则先确认是否被 `max_num_seqs`、KV 或 preemption 限制。

### Case B：TTFT 高（首 token 等待久）

**症状**：`vllm:time_to_first_token_seconds` 高，用户感觉“点了很久才出第一个字”；但 decode 阶段不慢。

**拆解**：`TTFT ≈ 请求排队时间 + 实际 prefill 计算时间 + 首 token 后处理/传输`。分别对应指标：

- `vllm:request_queue_time_seconds`（在 waiting 中的等待）；
- `vllm:request_prefill_time_seconds`（prefill 计算）；
- `vllm:time_to_first_token_seconds`（端到端）。

**排查顺序**：

1. **排队**：若 queue time 高，说明请求在 waiting。可能是并发已满（KV/`max_num_seqs`）、admission control 拒绝/排队、或前序超长 prefill 占着 budget。先看 running/waiting、KV usage、admission rejections（`vllm:admission_rejections`）。提高容量或限制单请求长度/并发，避免一个大 prompt 堵住所有人；服务侧可考虑优先级（Ch 15）或 PD 分离（Ch 30，`guided`）。
2. **prefill 计算**：若 queue time 低而 prefill time 高，看 prompt 长度与 `max_num_batched_tokens`。chunked prefill 开启时，小 budget 会把长 prompt 切成很多 chunk（脚本第 5 部分：8192 token 在 budget=512 时要 16 chunk，budget=8192 时 1 chunk），TTFT 随之上升。适当提高 `max_num_batched_tokens`、减少 prompt 长度，或使用 APC 让相同前缀免算。
3. **APC 是否命中**：看 `vllm:prefix_cache_queries` 与 `vllm:prefix_cache_hits`（`loggers.py:676/687`）。若共享前缀多但命中率低，检查 block size、hash 算法/额外 key、请求前缀是否完全一致（Ch 08）。注意：缓存未命中时，APC 的 hash/lookup 也会产生额外开销。
4. **模型加载/启动冷启动**：只发生在首次请求时，看启动日志与编译/捕获耗时；不要把冷启动算进稳态 TTFT（Ch 24/28，`guided`）。
5. **预算冲突**：提高 `max_num_batched_tokens` 改善 TTFT，但可能让已经在 decode 的请求 ITL 变差。必须同时观察 TTFT 和 ITL/TPOT，用 Ch 28 的 benchmark 在目标混合负载上取平衡。

### Case C：OOM / KV cache 不足

先分清两种“内存问题”：

| 现象 | 发生阶段 | 常见原因 | 诊断入口 |
|---|---|---|---|
| 启动/加载阶段 OOM 或 “Available memory ... less than requested memory for kv” | 初始化/profiling/分配 KV | `gpu_memory_utilization` 过高、其他进程占用显存、`max_model_len`/模型权重过大、CPU 内存不足（本机 CPU：0.9 默认会报错） | 启动日志、`vllm:kv_cache_usage_perc`、Ch 11/29；本机用 0.4 或 `VLLM_CPU_KVCACHE_SPACE` |
| 运行中 KV block 不足 → 抢占/排队，甚至请求失败 | 运行期 | `max_num_seqs`/上下文/输出长度让 KV 需求超过容量；prefix block 保留过多；并发突增 | `vllm:num_preemptions`、`vllm:kv_cache_usage_perc`、waiting/running、Ch 14/29 |
| 模型执行/编译阶段 OOM（CUDA graph、激活峰值） | 启动/warmup/捕获阶段 | 编译/CUDA graph 内存、batch 峰值、`max_num_batched_tokens` 过大 | 日志中的 graph capture/profile 阶段，`enforce_eager` 对照（`guided`，Ch 24） |

**动态 KV 不足的排查**：

1. 看 `vllm:kv_cache_usage_perc` 是否接近 1，`vllm:num_preemptions` 是否上升；
2. 按 Ch 11 计算：可用 KV bytes ÷ 每 token KV bytes = 可用 token；对照 `max_num_seqs` 与平均 `prompt + output` 长度、block 向上取整浪费（`ceil((prompt+output)/block_size)`）；
3. 调整顺序：降低 `max_num_seqs`（减少并发 KV 需求）→ 缩短 `max_model_len`（降低单请求上限）→ 提高 `gpu_memory_utilization` 或 TP 并行（增加 KV 容量，`guided`）→ 检查 APC 保留的 block 是否过多/命中率是否太低（Ch 08）→ KV 量化（Ch 23）；
4. 本机 CPU 上还有特殊约束：`gpu_memory_utilization=0.4`、`LD_PRELOAD`、`TRITON_DEFAULT_BACKEND=cpu` 与 main guard（Ch 00/29）；启动失败时先对照这些，而不是把问题归因到调度器。

**不能靠调参解决的 OOM**：模型权重本身超过设备内存、KV 理论容量为零、GPU 被其他进程占用、CUDA 工具链不匹配。这些需要换硬件/并行/模型精度或清理进程，不能靠“多开几个请求”解决。

## 底层机制：旋钮为什么互相打架

### 1) KV 容量与并发的守恒

给定 KV 预算 `C` 字节、每 token KV 字节 `k`、block size `b`，最多 KV token 数为 `C / k`，block 数为 `floor(C / (k × b))`。一个请求总长度 `L_req = prompt + output` 需要 `ceil(L_req / b)` 个 block；前缀共享可以降低新增 block，但共享 block 仍计引用计数、可能被保留不释放（Ch 07/08）。所以：

```text
有效并发 ≈ 可用 block 数 /（平均每请求 block 数 − 可共享 block 数）
```

增大 `max_num_seqs`、增大 `max_model_len`、开启更多缓存保留、增大平均输出长度，都会让右侧需求上升；而 `gpu_memory_utilization`、KV 量化（减小 `k`）、TP（分摊权重、增加总容量）、GQA（模型结构减小 KV 头数）是在左侧加容量。**一侧加需求、另一侧不加上限，就会触发 preemption 或排队。**

### 2) token budget 与两种延迟

`max_num_batched_tokens` 是每 step 的总 token budget；scheduler 先给 decode 排（优先保障 ITL），剩余预算给 prefill chunk（`docs/configuration/optimization.md` 的 Chunked Prefill 一节）。所以：

- budget 小 → 每 step 新算的 prefill token 少 → 长 prompt 要多个 step 才完成 → TTFT 上升，但已经在 decode 的请求每 step 被挤占得少 → ITL 更稳；
- budget 大 → prefill 推进快 → TTFT 下降，但每一步花在 prefill 上的时间变多 → decode 请求的 TPOT/ITL 变差，也可能让更多激活/临时张量进入显存峰值。

这是同一枚硬币的两面，不能只看一个指标。正确做法是固定输入长度分布，用 `vllm bench` 或真实流量同时看 TTFT、TPOT、throughput、preemption（Ch 28）。

### 3) prefill 与 decode 混排的收益边界

chunked prefill 的直觉是“把 compute-bound 的 prefill 和 memory-bound 的 decode 混在一个 step，提升硬件利用率”。但混合仅在两者都还有 token 预算时成立；如果 batch 已经全是 decode、KV 读取主导带宽，再塞入 prefill 只会让 decode 等更久。反之，纯 prefill 会把 GPU 算力用满但 KV 带宽闲置。**收益来自负载形状与预算匹配，不是无条件开启就更快。**

### 4) 投机解码的期望收益

设 target 一次 forward 验证 `1 + k` 个候选（接受 `a` 个），理想情况下每个 target step 产出 `1 + E[a]` 个 token；但 draft 生成与验证增加计算/KV/调度成本。当接受率高、输出可预测、batch 不太大时收益明显；低接受率或高并发下，额外 draft 开销可能抵消收益。v0.35.0 的调度预算还要为 draft tokens 预留 slot（`SchedulerOutput.scheduled_spec_decode_tokens` / `num_spec_tokens_to_schedule`，Ch 16）。

## 对比与取舍

| 目标 | 优先选择 | 代价/反作用 | 什么时候不要选 |
|---|---|---|---|
| 提升吞吐（不关心延迟） | 增大并发与 batch（在 KV 允许下），提高 effective token budget，开启编译/CUDA graph（GPU） | ITL/TPOT 变差；KV 压力、抢占、OOM | 实时聊天/交互式低延迟服务；KV 已经饱和 |
| 降低 TTFT | 提高 prefill budget、APC 命中、限制超长 prompt、PD 分离（`guided`） | decode ITL 被挤压；APC 占用 KV；PD 增加系统复杂度 | 纯离线批量吞吐场景；TTFT 不是 SLA |
| 提升并发容量 | KV 量化、GQA/MQA、TP/PP、提高可用 KV、缩短 `max_model_len` | 精度风险、通信开销、硬件要求、模型改动 | 模型精度敏感且无验证；网络/通信成为瓶颈 |
| 降低 decode 延迟 | 小 batch/低并发、减少抢占、优化 attention/kernel、缩短上下文 | 总吞吐下降；GPU 利用率低 | 离线高吞吐场景；硬件带宽已饱和 |
| 减少重复 prefill | APC（prefix caching） | 缓存占用、hash 开销、多租户安全/碰撞考虑 | 前缀几乎不共享；KV 容量极紧且运行请求会被挤走 |
| 提高 decode 效率 | 投机解码 | draft 成本；接受率低时负收益；调度更复杂 | 草稿模型与目标分布差异大；高并发小显存 |
| 降低启动时间（开发） | `enforce_eager`、复用编译缓存、`--kv-cache-memory`（文档） | 稳态吞吐/首 token 变慢或容量固定风险 | 生产性能调优；KV 容量需要按硬件自动 profile |

## 踩雷集锦

1. **错误直觉：“decode 吞吐 = batch × 单请求速度，会一直线性增长。”**
   **正确认识**：只在 `B × KV × L << W`、算力不瓶颈、无调度/通信开销时近似成立。长上下文/大 batch 时 KV 读取主导，脚本示例中 `B=32, L=4096` 的 `naive` 比 `kv_aware` 高约 20 倍；实际还会被 preemption、padding、kernel launch 与通信进一步拉低。

2. **错误直觉：“`max_num_batched_tokens` 越大越好，吞吐和 TTFT 都会好。”**
   **正确认识**：它提升 prefill 进度（TTFT 收益），但 decode 优先策略下大 budget 会让 decode 每一步更慢（ITL/TPOT 变差），还增加激活峰值；chunked prefill 关闭时甚至要求它 ≥ `max_model_len`。需按 SLA 同时看 TTFT/ITL/throughput。

3. **错误直觉：“OOM 就是 KV cache 太少，加 `gpu_memory_utilization` 就行。”**
   **正确认识**：要区分启动期分配失败、运行期 KV block 耗尽导致抢占、以及模型/编译/CUDA graph 峰值 OOM。本机 CPU 上把 `gpu_memory_utilization` 调回 0.9 会在 startup 报可用内存小于 KV 请求量（Ch 00/29）；GPU 上把它往上调可能抢走共驻进程或让启动 OOM。先看阶段与日志，再决定是加容量还是减需求。

4. **错误直觉：“开启 prefix caching 总是更快。”**
   **正确认识**：命中率低时，它仍消耗 hash/lookup 与保留 block；缓存块占用显存，可能让正在运行的请求被挤出并触发 preemption（Ch 08/11/14）。需要看 `vllm:prefix_cache_hits / queries` 与实际负载的共享率。

5. **错误直觉：“投机解码一定加速，尤其对低延迟场景。”**
   **正确认识**：收益取决于接受率、draft 开销和 batch 形状；低接受率时它增加额外计算/调度/KV 压力。它还受 `speculative_config` 与调度预算影响，应按真实流量 benchmark（Ch 16/28）。

6. **错误直觉：“KV cache 量化（FP8）只有好处。”**
   **正确认识**：KV 量化减小 `KV` 字节，理想上降低流量、增加容量（脚本中长上下文示例吞吐可近 2 倍），但可能影响精度、需要后端支持，且不改变权重 `W` 与算力下界；某些平台/后端不支持对应 dtype（Ch 23/28，GPU guided）。

7. **错误直觉：“chunked prefill 一定降低 TTFT。”**
   **正确认识**：chunked prefill 让 decode 优先、改善混合负载利用率，但小 budget 会把长 prompt 切成更多 chunk，反而拖长 TTFT（脚本示例 8192 tokens 在 budget=512 时需要 16 个 chunk）；必须与 `max_num_batched_tokens` 联合调。

8. **错误直觉：“性能公式给出的数字可以直接写进生产报告。”**
   **正确认识**：本章公式含 `BW_eff`、算力、调度假设；表中的 `1000 GB/s` 是示例输入。生产结论必须来自同模型/硬件/流量的 benchmark（Ch 28），并记录环境与共享机器条件。

## 进阶：下一步路线

vLLM 已经给了你一套“服务引擎”的骨架；往下钻可以按兴趣选支线，每条都与本课某一章衔接：

| 方向 | 学什么 / 与本课关系 | 入口与已有课程 | 前提 |
|---|---|---|---|
| **SGLang** | 另一套高吞吐 LLM 服务引擎，重点在 RadixAttention / 前缀树复用、结构化生成 DSL；对照 vLLM 的 prefix cache、scheduler、serving 设计（Ch 08/13/25） | 官方仓库 <https://github.com/sgl-project/sglang> | 读完 Ch 00–13、至少跑过一次服务；会读 Python 服务代码 |
| **TensorRT-LLM** | NVIDIA 的推理优化栈，重点在编译/图优化/量化 kernel、in-flight batching；对照 vLLM 的 ModelRunner、quantization、compile（Ch 19/23/24） | 官方仓库 <https://github.com/NVIDIA/TensorRT-LLM> | 有 NVIDIA GPU 与 CUDA 基础（`guided`）；理解 decode 访存瓶颈 |
| **FlashAttention** | IO-aware exact attention 的算法与 CUDA 实现，解释 vLLM 的 paged attention 后端为何受限于 KV 布局与 block table（Ch 09/20）；阅读原始论文与实现 | 论文 <https://arxiv.org/abs/2205.14135>；课程 [`parallel/gpu_cuda/41-flash-attention.md`](../../parallel/gpu_cuda/41-flash-attention.md) | 熟悉 attention 公式（Ch 01）与 GPU 内存层级；不需要先会写 CUDA（写 kernel 再学） |
| **Triton** | 用 Python 写 GPU kernel 的编译器/语言；vLLM 的 `triton_attn`、采样/RoPE 等后端使用 Triton；理解 JIT、block、autotune（Ch 20/21/24） | 课程 [`compilers/triton_source_deep_dive`](../../compilers/triton_source_deep_dive/README.md)；仓库 <https://github.com/triton-lang/triton> | 有 GPU 或能读 kernel 代码；懂 PyTorch tensor 与基本的 GPU 并行 |
| **TorchInductor** | `torch.compile` 的图捕获、lowering、代码生成与融合；解释 vLLM 的 compile/CUDA graph 边界（Ch 24） | 课程 [`compilers/inductor_deep_dive`](../../compilers/inductor_deep_dive/README.md)；PyTorch 源码 <https://github.com/pytorch/pytorch/tree/main/torch/_inductor> | 读过 Ch 24 与 [`ml/pytorch`](../pytorch/README.md)；了解 PyTorch 调度器基础 |
| **MLIR / 编译器基础设施** | 多面 dialect、IR 变换与 lowering 方法论；对应 `mlir_core` / `ai_compiler` 课程，用来理解算子编译器如何把高层图降到硬件（与 vLLM 编译/内核链路互补） | 课程 [`compilers/mlir_core`](../../compilers/mlir_core/README.md)；文档 <https://mlir.llvm.org/docs/> | 有编译器前端/IR 基础；能从 Python/PyTorch 代码看一层 lowering |

优先级建议：想继续做**服务引擎/调度/性能工程**，先读 SGLang 的 scheduler 与 prefix cache，再对照 vLLM；想做**推理内核/编译**，先补 FlashAttention 与 Triton，再看 Inductor/MLIR。不要同时开三条线；每条线都要求你先能解释本课的性能模型。

## 面试自测（18 题）

先遮住“要点”，用 1 分钟口述答案，再对照要点与章号。

1. **Q：为什么 prefill 通常算力密集，而 decode 通常访存密集？**
   **要点**：prefill 一次处理 `L` 个 prompt token，矩阵乘规模大，算术强度高；decode 每请求每 step 只产 1 token，要读一遍权重（和 KV），每字节只贡献很少 FLOPs。**翻**：Ch 01/02。
2. **Q：写一下 decode 的带宽模型，什么时候它退化为 `B × BW / W`？**
   **要点**：`T_step ≈ (W + B·KV·L)/BW_eff`，吞吐 `B·BW_eff/(W+B·KV·L)`；当 `B·KV·L << W` 时退化。假设 memory-bound、忽略计算/开销、`BW_eff` 为有效带宽。**翻**：Ch 33（本节）/Ch 02。
3. **Q：PagedAttention 到底解决了什么问题？**
   **要点**：KV cache 按固定大小 block 分页管理，逻辑 block 通过 block table 映射到物理 block，避免连续预分配造成的碎片/预留浪费，并支持按 block 共享（prefix）与回收；attention 读 KV 时按 block table 与 slot_mapping 访问。**翻**：Ch 03/06/09。
4. **Q：block_size=128 的取舍是什么？**
   **要点**：小 block 减少尾部浪费、提高细粒度共享/回收，但 block 数增多，block table/metadata 与管理开销增大；大 block 反过来。示例子 135,552 tokens / 128 = 1,059 blocks，每 block 4,718,592 B ≈ 4.5 MiB（opt-125m，FP16 KV）。**翻**：Ch 06/11。
5. **Q：连续批处理（continuous batching）与静态 batch 的区别？**
   **要点**：静态 batch 要等整批最长请求结束，padding 与等待浪费；连续批处理在 iteration/step 级重组 batch，完成的请求退出、新请求进入，提高 GPU 利用率并降低短请求等待；代价是调度/状态管理更复杂。**翻**：Ch 03/12。
6. **Q：V1 的 `Scheduler.schedule()` 一个 step 做什么？**
   **要点**：以 `num_computed_tokens` 追赶 `num_tokens_with_spec` 为统一模型；按 token budget 从 running/waiting 分配 token；处理 chunked prefill、prefix cache 命中、KV block 分配、spec tokens、preemption；返回 `SchedulerOutput`（元数据，非 token 文本）。**翻**：Ch 13/31。
7. **Q：抢占（preemption）为什么 V1 默认重算（recompute）而不是 swap？代价是什么？**
   **要点**：V1 中 recompute 开销低于 swap 的 KV 搬运/管理开销；抢占时请求回 waiting、`num_computed_tokens=0`，之后重新 prefill，浪费已算算力与时间；频繁抢占会显著拉低吞吐。缓解：增加 KV、降低并发/长度、避免缓存挤压。**翻**：Ch 14/28。
8. **Q：prefix cache 的 hash 为什么要链式包含父 block 的 hash？**
   **要点**：同一 token 序列出现在不同上下文中，其前缀不同；`hash_block_tokens(hash_fn, parent_block_hash, token_ids, extra_keys)` 把父 hash + 当前 block token（+ extra key如 LoRA/多模态等）一起哈希，保证只有完整前缀一致才命中，避免跨上下文误共享。**翻**：Ch 08/11。
9. **Q：`gpu_memory_utilization` 在不同平台的行为有什么区别？**
   **要点**：CUDA/ROCm 上 v0.35.0 的 extensible KV 默认 1.0，按实际可用内存 sizing；其他/估计式 sizing 默认 0.92，并作为内存比例上限；调低通常会减少可用 KV（或留给共驻），调太高会 OOM。本机 CPU 课程用 0.4（默认 0.9 可能报可用内存不足）。**翻**：Ch 11/29。
10. **Q：`max_num_batched_tokens` 与 `max_num_seqs` 分别影响什么？**
    **要点**：前者是每 step 总 token 预算（prefill chunk + decode，影响 TTFT/ITL 平衡）；后者是并发序列数上限（影响 batch 宽度、权重摊销、KV 与 preemption 风险、runner buffer）。二者相互制约。**翻**：Ch 13/28。
11. **Q：chunked prefill 如何影响 TTFT 与 ITL？为什么 decode 优先？**
    **要点**：把长 prefill 切 chunk 与 decode 混排；decode 优先保障 ITL 不被长 prefill 阻塞，小 budget 让 ITL 更稳但 TTFT 变差，大 budget 反之；V1 在适用时默认开启。**翻**：Ch 13/28。
12. **Q：KV cache 量化（FP8）省的是什么？不省什么？**
    **要点**：省每元素字节数（2B→1B），从而减半每 token KV 字节、提高容量、降低 KV 访存；不减少模型权重 `W`、不自动提高算力或精度；需后端支持并验证精度。**翻**：Ch 23/28。
13. **Q：投机解码在什么条件下有收益？如何估算？**
    **要点**：draft 生成候选、target 一次验证；理想每 target step 产出 `1+E[accepted]` 个 token。接受率高、输出可预测、draft 开销低时收益大；接受率低或高并发下额外计算/KV/调度开销可能抵消。**翻**：Ch 16/28。
14. **Q：logits processor 与结构化输出在链路哪一环生效？**
    **要点**：在采样前修改 logits / 约束 mask；结构化输出由 grammar 在调度器/runner 间传 `grammar_output` / bitmask，采样器应用约束；它们不改变调度器分配 token 数与 KV 管理。**翻**：Ch 17/21。
15. **Q：AttentionBackend 的接口为什么需要 metadata builder 与能力校验？**
    **要点**：不同后端（CPU attn、FlashAttention、FlashInfer、Triton、MLA）对 head size、dtype、block size、sliding window、KV layout 支持不同；selector 按平台/配置选后端并校验，builder 把 `CommonAttentionMetadata`（seq_lens、block table 等）变成该后端需要的 metadata，kernel 才能正确读分页 KV。**翻**：Ch 09/20。
16. **Q：TP / PP / DP / EP 各切什么？对 decode 吞吐与 KV 的影响？**
    **要点**：TP 切层内张量（每卡权重少、KV 可增，通信频繁）；PP 切层（跨卡流水线，延迟/气泡）；DP 复制模型处理不同请求（吞吐扩展，需服务路由/负载均衡）；EP 切 MoE 专家。TP/PP 减少每卡权重、可能腾出 KV，但通信与同步有成本。**翻**：Ch 22/30。
17. **Q：`vllm serve` 的进程模型是什么？请求跨哪些边界？**
    **要点**：API server（HTTP/FastAPI/AsyncLLM）→ EngineCoreClient（消息/ZMQ）→ EngineCore 进程（Scheduler + Executor）→ Worker 进程（CPU/GPU runner）；请求经 tokenize/InputProcessor、调度、runner、OutputProcessor/Detokenizer 返回 SSE/JSON。进程数随 DP/TP/PP 与 `api_server_count` 变化（见 `docs/design/arch_overview.md`）。**翻**：Ch 04/25/30。
18. **Q：一个线上实例吞吐低、TTFT 高，你怎么用指标和模型定位？**
    **要点**：先看 running/waiting、KV usage、preemptions、TTFT 拆成 queue time + prefill time；再按账本判断是容量、带宽、prefill budget/长度、APC 命中还是调度抢占；最后用同条件 benchmark 验证调整（同时看 ITL、精度、未验证项）。**翻**：Ch 27/28/29/33。

## 动手练习

1. 运行 `33_roofline_playground.py`，把 `--bw-gbs` 改成 500 和 2000，观察 `naive` 与 `kv_aware` 的差距是否同比例变化；再想一个问题：如果硬件带宽翻倍但 KV 读取也翻倍（更长上下文），吞吐会怎样？
2. 用脚本计算：在你的目标模型上（自己填 `layers/num_kv_heads/head_dim/dtype`），当 `B × KV × L = W` 时的临界上下文长度 `L* = W / (B × KV)`。对 opt-125m 与 `B=32`，`L*` 约是多少？解释为什么小模型长上下文更容易被 KV 拖慢。
3. 用 Ch 00 的 `135,552` KV tokens、block_size=128，计算当平均每请求总长度为 128、256、512、1024 token 时的最大并发 block 数（考虑向上取整）。把结果和 7.28x 之类的“线性估计”对比，说明 block 取整浪费。
4. 设计一个吞吐低排查清单：列出至少 4 个指标/日志字段、每个字段对应的可能原因、下一步动作。要求区分“容量瓶颈”“preemption”“prefill 挤压”“batch 太小”。
5. 针对 Case B，给一个真实服务写一段 8 行以内的调优计划：输入长度分布、TTFT/ITL 目标、`max_num_batched_tokens` 试验值、如何确认不是 APC 或排队问题。不要伪造 benchmark 数字。
6. 选一个方向（SGLang / FlashAttention / Triton / Inductor / MLIR / TensorRT-LLM），用 5 句话说明它与你已学的哪三章相连、下一步先读哪个文件/章节、需要什么前置。

## 本章重点整理

- 一张图：请求从 `[25] vllm serve` 进入 → `[26] tokenize/InputProcessor` → `[13] Scheduler.schedule()`（budget/队列/APC/KV/preemption/spec）→ `[18] ModelRunner`（输入/模型/attention/并行/量化/编译/采样）→ `[13] update_from_output` → `[21] detokenizer/输出` → `[27] 指标` → `[28] 调优` / `[29] 排障`。
- decode 直觉模型：`throughput = B·BW_eff / (W + B·KV·L)`，在 `B·KV·L << W` 时退化为 `B·BW_eff / W`；假设是 memory-bound，不是 benchmark。prefill 是计算主导，线性层 `2·params·L`，attention 随 `L^2` 增长。
- 本机 opt-125m 账本：`W=250,478,592 B`，FP16 KV `36,864 B/token`，日志 `135,552 tokens → 1,059 blocks → 529.50x@256`；示例带宽下 `B=32,L=4096` 的 KV 流量已超权重，naive 高估约 20 倍。
- 旋钮与变量：`max_num_batched_tokens`（token budget/TTFT vs ITL）、`max_num_seqs`（并发 B 与 KV 需求）、`gpu_memory_utilization`（KV 容量）、`kv_cache_dtype`（KV 字节/流量）、chunked prefill（混合与延迟平衡）、APC（要算的 token 与保留 block）、spec decode（接受 token/额外开销）。
- 三种调优 case：吞吐低先看 KV/preemption/batch 与 KV 流量；TTFT 高把排队、prefill、budget、APC 拆开；OOM 分清启动分配、运行期 KV 抢占与编译/峰值内存。
- 下一步：按兴趣去 SGLang、TensorRT-LLM、FlashAttention、Triton、Inductor、MLIR；每条都以本课的账本与数据流为前提。

## 自我检核

- [ ] 不看图，能否在纸上画出从 HTTP 到 SSE 的 8 个关键节点，并在每个节点标出对应的章号？
- [ ] 写出 decode 吞吐的两个版本（忽略 KV 与包含 `B·KV·L`），解释各自成立条件与失效场景。
- [ ] 为什么 prefill 的 attention FLOPs 是 `L^2` 级，而 decode 的每 step 通常只看长 `L` 的 KV？这对 chunked prefill 与长上下文调度意味着什么？
- [ ] 给定 `B=32, L=4096, opt-125m`，为什么“权重读一次”模型会高估吞吐约 20 倍？如果换成 70B 模型，结论会在什么条件下改变？
- [ ] `max_num_batched_tokens` 与 `max_num_seqs` 分别该在什么指标变差时调整？它们会不会互相抵消？
- [ ] 三种 OOM/内存不足场景怎么从日志和指标区分？分别给出第一处理动作。
- [ ] 什么情况下开启 APC 反而害你？什么情况下开启 KV 量化没有收益甚至有风险？
- [ ] 如果面试官问“vLLM 为什么快”，你能否用 2 分钟内说完：调度 + 分页 KV + 连续批处理 + 内核/并行 + 量化/编译，并各配一个代价？
- [ ] 你会用哪三个指标判断“TTFT 高”是排队、prefill 计算还是 APC 未命中？对应哪一章？
- [ ] 面对一个未知的新引擎（SGLang/TensorRT-LLM），你会先找哪三类入口和哪两个账本（KV 容量、token/带宽）？

## 延伸阅读

1. **[Efficient Memory Management for Large Language Model Serving with PagedAttention（arXiv:2309.06180）](https://arxiv.org/abs/2309.06180)**
   - **读哪里**：第 2–4 节（KV cache 内存瓶颈、PagedAttention 与 block table、vLLM 系统设计）以及评测中关于吞吐/共享的图。
   - **能学到什么**：把 Ch 03/06/07/09 的分页 KV 设计还原为原始问题与系统实现，理解 block 共享与碎片分析。
   - **前提知识**：能读懂 attention 与 KV cache 基本公式（Ch 01/02）；知道 GPU 显存容量与带宽的概念。

2. **[Orca: A Distributed Serving System for Transformer-Based Generative Models（OSDI 2022）](https://www.usenix.org/conference/osdi22/presentation/yu)**
   - **读哪里**：iteration-level scheduling 与 continuous batching 的动机、请求调度设计、实验部分。
   - **能学到什么**：Ch 03/12/13 的思想来源：为什么静态 batch 浪费、iteration 级调度怎么提高吞吐与公平性。
   - **前提知识**：了解自回归解码流程与 batching 基本概念（Ch 01/03）；不要求读过 OSDI 论文。

3. **[vLLM 配置与优化文档（v0.35.0 `docs/configuration/optimization.md`）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/configuration/optimization.md)**
   - **读哪里**：Optimization Levels、GPU Memory Utilization、Chunked Prefill、Parallelism Strategies 与 Preemption 相关小节。
   - **能学到什么**：官方对 `max_num_batched_tokens`、chunked prefill、preemption 的建议；对照本章旋钮映射与三种调优 case。
   - **前提知识**：熟悉 Ch 11/13/14/28 的术语；最好跑过一次 `vllm serve` 或 benchmark（Ch 25/28）。

4. **[vLLM V1 架构与指标设计（v0.35.0 `docs/design/arch_overview.md` / `docs/design/metrics.md`）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/arch_overview.md)**
   - **读哪里**：`arch_overview.md` 的进程架构与主循环；`metrics.md` 的指标语义、命名与统计时机。
   - **能学到什么**：解释 `EngineCore/Worker/API server` 进程边界和 `vllm:num_requests_running`、`kv_cache_usage_perc`、TTFT 等指标为什么这样定义；支撑本章 case 排查的指标依据。
   - **前提知识**：读完 Ch 04/25/27；了解 Prometheus 指标类型的基本概念。

5. **[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness（arXiv:2205.14135）](https://arxiv.org/abs/2205.14135)**
   - **读哪里**：摘要、引言与 IO-aware/分块算法部分，先看它解决的内存读写问题，不必一开始啃全部证明。
   - **能学到什么**：Ch 09/20 的 attention backend 为什么关心 block/IO；为下一步读 FlashAttention/Triton 实现做准备。
   - **前提知识**：熟悉 attention 计算（Ch 01）与 GPU 内存层级；完全没写过 CUDA 也能先读算法动机。

→ [Final Project：mini-vLLM / vLLM 扩展](./final-project-mini-vllm.md)
