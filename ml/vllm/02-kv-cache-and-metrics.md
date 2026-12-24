# Ch 02 — KV cache 显存账本与推理指标

> **目标**：把「一个 token 的 KV cache 占多少字节、能放多少 token、能并发多少请求」算成可核对的账本；理解 MHA/GQA/MQA、padding 与预分配浪费；分清 TTFT、TPOT、ITL 与吞吐，并用 `facebook/opt-125m` 的真实 config 对照 vLLM 0.35.0+cpu 启动日志。
>
> **环境**：vLLM 0.35.0+cpu、`torch 2.14.0+cpu`、`transformers 5.25.1`、Python 3.14.4，Linux x86_64（i7-7700，AVX2，15 GiB RAM）。opt-125m 的 `config.json` 从本机 Hugging Face 缓存读取；日志事实来自 [Ch 00](./00-environment-setup.md) 的 CPU 基线（`max_model_len=256`、`gpu_memory_utilization=0.4`）。本章脚本不启动 vLLM 引擎。

## 为什么需要这个？

部署 LLM 时，模型权重只是显存账本的第一页。`facebook/opt-125m` 约 1.25 亿参数，按 FP16 每参数 2 字节粗算权重约 250 MB（十进制；忽略 embedding 共享与少量 buffer）；而 Ch 00 的日志显示，同一台机器上 vLLM 为 KV cache 留出了 **135,552 个 token 槽位**，按本章公式换算约 **4.65 GiB**。KV cache 比权重还大一个数量级，并且在长上下文与高并发下继续线性增长。

如果不会算这本账，会同时失去三种能力：

- **容量规划**：给 512 个并发、每个 4K 上下文，KV cache 够不够？会不会 OOM？调 `max_model_len`、batch 上限、KV dtype 分别省下多少？
- **看懂指标**：为什么 TTFT 涨了、TPOT 没涨？为什么 batch 加大吞吐上去了但每个请求变慢？吞吐的分母到底是什么？
- **判断优化方向**：GQA、KV 量化、分页、前缀缓存、KV offload 各自动的是公式里的哪个因子？不该动的因子有没有被误改？

这一章先把「静态账本」算清楚，Ch 03 再讲为什么固定预留/静态批处理会浪费，Ch 06 以后讲分页和共享如何把浪费压下去。

## 先建立直觉

把每个 token 的 KV cache 想成一张按层、按 KV 头保存的表格：

```text
一个 token 的 KV 账本（opt-125m，MHA，FP16）
┌─────────────────────────────────────────────────────────┐
│ layer 0                                                 │
│   K: 12 个 KV 头 × 每头 64 维 × 2 字节 = 1,536 B        │
│   V: 12 个 KV 头 × 每头 64 维 × 2 字节 = 1,536 B        │
│   layer 0 小计 = 3,072 B                                │
├─────────────────────────────────────────────────────────┤
│ layer 1 ... layer 11：同样各 3,072 B                     │
└─────────────────────────────────────────────────────────┘
所有层合计：12 × 3,072 B = 36,864 B / token
```

为什么有 `2`？因为每层要分别存 Key 和 Value。为什么不是 `hidden_size = 768`？因为注意力在 `num_kv_heads` 个头、每头 `head_dim = 64` 的子空间里计算；MHA 下 `12 × 64 = 768` 只是恰好等于 hidden，换成 GQA 后 KV 头数会变小，不能拿 hidden 代替。

再往上叠两个维度：

- **序列长度**：一条 256 token 的请求要 `256 × 36,864 = 9,437,184 B = 9 MiB`（`256 / 1024` 之外按 MiB 算：9,437,184 / 1,048,576 = 9.0 MiB）。
- **并发请求数**：vLLM 把空余显存切成固定大小的 block，每条请求按需占用若干个 block。日志里的 `135,552 tokens` 是**全部可缓存的 token 槽位**，不是请求数；要换算并发，需要除以每条请求的最大序列长度并考虑 block 取整。

## 核心公式：一个 token 的 KV 字节数

对标准多头注意力（不含 MLA、滑动窗口等变体），单 token 的 KV cache 字节数是：

```text
KV_bytes_per_token = 2 × num_layers × num_kv_heads × head_dim × bytes_per_elem
```

| 因子 | 含义 | 从哪里来 |
|---|---|---|
| `2` | Key 与 Value 各一份 | 注意力需要 K 和 V |
| `num_layers` | Transformer 层数 | 每层都有自己的 K/V |
| `num_kv_heads` | KV 头数 | MHA 等于 Q 头数；GQA/MQA 更小 |
| `head_dim` | 每头维度 | 通常 `hidden_size / num_attention_heads` |
| `bytes_per_elem` | KV dtype 的每元素字节数 | FP16/BF16 为 2，FP32 为 4，FP8 为 1（需硬件支持） |

对 `facebook/opt-125m`，本机缓存 config 给出：`num_hidden_layers=12`、`num_attention_heads=12`、`hidden_size=768`、`torch_dtype=float16`。OPT 没有单独的 `num_key_value_heads` 字段，按 MHA 取 `num_kv_heads = num_attention_heads = 12`，`head_dim = 768 / 12 = 64`：

```text
每层每 token = 2 × 12 × 64 × 2 = 3,072 B
每 token 总计 = 12 × 3,072 = 36,864 B
```

这就是 `36,864 B/token` 的完整推导。注意单位：`36,864 B = 36 KiB`，不是 36 KB；做显存账时统一用二进制单位（KiB/MiB/GiB）或全部换成字节，避免差 7.4%。

把脚本跑一遍（从仓库根目录；纯 Python，不启动 vLLM 引擎）：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/02_kv_budget.py
```

真实输出（2026-12-24，本机；`cfg_source: huggingface_cache` 表示读到了本地缓存的 opt-125m config）：

```text
cfg_source: huggingface_cache
opt-125m: layers=12 q_heads=12 kv_heads=12 head_dim=64 dtype=float16 (2 B/elem)
bytes_per_token_per_layer: 3072
bytes_per_token: 36864
formula: 2 * 12 layers * 12 kv_heads * 64 head_dim * 2 B = 36864

-- vLLM 日志对照 --
tokens * bytes_per_token: 135,552 * 36,864 = 4,996,988,928 B (4.6538 GiB, 4.997 GB)
cpu block geometry: block_size=128 num_blocks=1059 block_bytes=4,718,592 (4.50 MiB)
concurrency: 135,552 tokens / 256 = 529.50x; blocks: 1059 / 2 = 529.50x; log=529.50x match=True
block_size=64 check: num_blocks=2118 concurrency=529.50x

-- block 粒度与 max_model_len --
max_len | blocks/req | max_concurrency | useful_tokens | block_util
     64 |          1 |         1059.00 |       67776.0 |    50.00%
    100 |          1 |         1059.00 |      105900.0 |    78.12%
    128 |          1 |         1059.00 |      135552.0 |   100.00%
    129 |          2 |          529.50 |       68305.5 |    50.39%
    256 |          2 |          529.50 |      135552.0 |   100.00%
    512 |          4 |          264.75 |      135552.0 |   100.00%
note: useful_tokens = max_concurrency * max_len；cap 总量是 135,552

-- GQA / MQA：保持 12 个 Q heads，改变 KV heads --
kv_heads | q_per_kv | bytes/token | vs MHA | saving
      12 |        1 |      36,864 |   1.00x |   0.0%
       6 |        2 |      18,432 |   2.00x |  50.0%
       4 |        3 |      12,288 |   3.00x |  66.7%
       2 |        6 |       6,144 |   6.00x |  83.3%
       1 |       12 |       3,072 |  12.00x |  91.7%

-- 假设的大模型配置：80 层、hidden 8192、64 Q heads、head_dim 128、FP16 --
kv_heads | bytes/token | 4096-token KV/request
      64 |   2,621,440 |  10.00 GiB
       8 |     327,680 |   1.25 GiB
       1 |      40,960 |   0.16 GiB

-- padding / 预分配浪费 --
static prompt pad: lengths=[16, 48, 112, 256] padded_slots=1024 useful=432 waste=592 (57.8%)
static prompt pad bytes: padded=36.00 MiB useful=15.19 MiB
max_model_len=256 prealloc for 8 tokens: waste=96.9% reserved=9,437,184 B useful=294,912 B
internal fragmentation (seq_len=130, block=128): slots=256 waste=49.2%
static decode tail: out_lens=[4, 8, 32, 6] reserved_slot_steps=128 useful=50 waste=60.9%

-- 延迟/吞吐公式示例（假设值，不是本机实测） --
ttft=0.4s tpot=0.02s n_out=100 -> e2e=2.38s, single_stream_output_tps=42.02
hypothetical batch=16 e2e=3.0s -> aggregate_output_tps=533.3 req/s=5.3

-- 故意写错配置，看校验报错 --
hidden 不能被 heads 整除: ValueError: hidden_size (770) 必须能被 num_attention_heads (12) 整除
kv_heads 大于 q_heads: ValueError: num_kv_heads 必须在 1..12 之间，收到 16
```

## 对照 vLLM 日志：135,552 tokens 到底是多少

Ch 00 的启动日志写着：

```text
CPU KV cache size: 135,552 tokens, Maximum concurrency for 256 tokens per request: 529.50x
```

先把 token 容量换成字节：

```text
135,552 × 36,864 B = 4,996,988,928 B
                   = 4.6538 GiB（除以 2^30）
                   ≈ 4.997 GB（除以 10^9）
                   ≈ 4.65–4.66 GiB（不同四舍五入口径）
```

再把 token 容量换算成 block 数。vLLM 的 `CacheConfig.DEFAULT_BLOCK_SIZE` 在 `vllm/config/cache.py:185` 是 64；但 CPU 平台在用户未显式设置时会把 128 传给后端选择逻辑（`vllm/platforms/cpu.py:586-589`），而 CPU attention backend 支持 `MultipleOf(32)` 的块大小（`vllm/v1/attention/backends/cpu_attn.py:64-65`）。因此本机 CPU 基线使用 `block_size=128`（仅凭日志的 `529.50x` 不能区分 64 与 128，因为 256 同时整除两者；但 CPU 平台传 128，且 135,552 能被 128 整除）：

```text
135,552 tokens / 128 tokens per block = 1,059 blocks
每 block 全层字节 = 128 × 36,864 B = 4,718,592 B = 4.50 MiB
1,059 × 4.50 MiB = 4,765.5 MiB = 4.6538 GiB
```

每条请求的 `max_model_len=256`，需要 `ceil(256/128)=2` 个 block；于是并发上限是：

```text
1,059 blocks / 2 blocks per request = 529.5 requests
```

这正好对应日志的 `529.50x`。vLLM 的计算与打印逻辑在 `vllm/v1/core/kv_cache_utils.py:1146-1171` 和 `:1207-1225`：

```python
# vllm/v1/core/kv_cache_utils.py:1157-1165（节选，get_max_concurrency_for_kv_cache_config）
    num_blocks_per_request = 0
    host_blocks_per_request = 0
    for group in kv_cache_config.kv_cache_groups:
        required = group.max_allocated_blocks_per_request(vllm_config)
        if group.host_resident:
            host_blocks_per_request += required
        else:
            num_blocks_per_request += required
    limits = [kv_cache_config.num_blocks / num_blocks_per_request]
```

日志中的 `135,552` 是 `max_concurrency × max_model_len` 取整得到的：`529.5 × 256 = 135,552`（`kv_cache_utils.py:1191-1199`），所以 tokens 和并发两个数在日志里是同一份容量的两种表达。**135,552 tokens 不等于 135,552 个并发请求**；只有在每条请求都只用 1 个 token 时才是那个量级，而真实请求还要按 block 取整。

如果按固定 token 容量折算成 `block_size=64`，`135,552/64=2,118` 个 block，每条 256-token 请求需要 4 个 block，并发仍是 `2118/4=529.5`。`256` 同时是 64 和 128 的整数倍，所以这种折算只改变分配粒度，不改变 token 容量；对不是 block 整数倍的 `max_model_len`，结果会不同，下一节会看到。更精确地说，若真的用 `--block-size 64` 重跑，同样的 5,000,053,607 B 预算在 128 口径下剩了 3,064,679 B 余量，够多切一个 2,359,296 B 的 64-token block，于是会得到 2,119 blocks、135,616 tokens、529.75x（Ch 11 会重算这个口径）。

## GQA 与 MQA：动的是 `num_kv_heads`

多头注意力（Multi-Head Attention, MHA）里每个 Q 头有自己独立的 K/V 头，`num_kv_heads = num_attention_heads`。但 KV cache 只跟 KV 头数有关，Q 头可以共享同一个 K/V 头：

- **多查询注意力（Multi-Query Attention, MQA）**：所有 Q 头共享 1 个 KV 头，`num_kv_heads = 1`；Ainslie 等人的 GQA 论文将其作为极端情形讨论，Shazeer 2019 从解码访存角度提出。
- **分组查询注意力（Grouped-Query Attention, GQA）**：把 Q 头分成组，每组共享一个 KV 头；例如 12 个 Q 头、4 个 KV 头，则每组 3 个 Q 头共享 1 个 KV 头，`num_kv_heads = 4`。

在 opt-125m 的维度上（12 Q heads、head_dim 64、12 层、FP16），只改 KV 头数：

| KV 头数 | 每个 KV 头服务几个 Q 头 | bytes/token | 相对 MHA 节省 |
|---:|---:|---:|---:|
| 12（MHA） | 1 | 36,864 | 0% |
| 6 | 2 | 18,432 | 50.0% |
| 4 | 3 | 12,288 | 66.7% |
| 2 | 6 | 6,144 | 83.3% |
| 1（MQA） | 12 | 3,072 | 91.7% |

这个表来自 [`02_kv_budget.py`](./code/02_kv_budget.py) 的实际输出；公式始终没变，只是 `num_kv_heads` 从 12 降到 1，所以每 token 字节数从 36,864 变成 3,072，正好 12 倍。

再看一个量级更大的假设配置：80 层、`hidden_size=8192`、64 个 Q 头、`head_dim=128`、FP16（每 token 的 Q/K 头维度仍是 64×128，KV 头数可变）。这只是用于展示缩放关系的假想配置，不是某个具体模型的部署基准：

| KV 头数 | bytes/token | 4,096 token 上下文单请求 KV |
|---:|---:|---:|
| 64（MHA） | 2,621,440 | 10.00 GiB |
| 8（GQA） | 327,680 | 1.25 GiB |
| 1（MQA） | 40,960 | 0.16 GiB |

这些数字的推导同样直接：例如 8 个 KV 头时，每层每 token `2 × 8 × 128 × 2 = 4,096 B`，80 层就是 `327,680 B/token`；乘 4,096 token 得 `1,342,177,280 B = 1.25 GiB`。

GQA/MQA 的收益与代价要分开看：

- **省的是 KV 存储与读取**：`num_kv_heads` 降低后，KV cache 字节数、注意力读取 KV 的带宽都按比例下降。
- **不省的是 Q 与大部分模型权重**：Q 头数量、MLP、输出投影都没变；注意力输出仍要算。
- **代价在模型质量与训练**：共享 KV 头会降低表示自由度，通常需要在预训练或继续训练阶段适配（GQA 论文的核心就是如何从 MHA checkpoint 训练/转换到 GQA）。推理引擎不能把一个 MHA 模型「配置成 GQA」就得到同样效果；`num_kv_heads` 是模型结构/权重决定的。
- **引擎侧要做映射**：vLLM 从模型 config 读取总 KV 头数（`vllm/config/model.py:1905-1907`），在张量并行时按 TP size 切分 KV 头，并在 KV 头少于 TP size 时至少为每个 rank 保留 1 个头（`vllm/config/model.py:1923-1929`）。并行切分留给 Ch 22。

## padding、预分配与 block 内部碎片

KV 账本还有三类常见浪费，它们的来源不同，不要混为一谈。

### 1. 静态 batch 的输入 padding

一个静态 batch 里各条 prompt 长度不同，通常要左侧填充到最长 prompt 的长度，才能拼成一个矩形张量。取长度 `[16, 48, 112, 256]` 的四条 prompt：

```text
按最长 256 填充：4 × 256 = 1,024 个 slot
实际有用 prompt：16 + 48 + 112 + 256 = 432 个 slot
浪费：592 / 1,024 = 57.8%
字节：36.00 MiB 中只有 15.19 MiB 有用
```

（`1,024 × 36,864 = 37,748,736 B = 36.00 MiB`；`432 × 36,864 = 15,925,248 B = 15.19 MiB`。）padding slot 在计算时仍会参与（通常靠 mask 屏蔽），但显存/计算槽位已经占了。

### 2. 为短请求按 `max_model_len` 连续预分配

假设实现为每条请求预留完整 `max_model_len=256` 的连续 KV 区域，而这条请求实际只生成 8 个 token 就不再需要增长：

```text
预留：256 × 36,864 B = 9,437,184 B
有用：  8 × 36,864 B =   294,912 B
浪费：248 / 256 = 96.9%
```

这就是 Ch 03 要对比的「连续预分配」问题：输出长度在开始时未知，预留少了会溢出/搬移，预留多了绝大多数槽位空转。

### 3. 固定 block 粒度的内部碎片

即使按需分配，分配单位是一个个 block。假设 `block_size=128`，一条实际长度 130 的序列需要 `ceil(130/128)=2` 个 block，共 256 个 token 槽位，其中 `126` 个空着，浪费 `49.2%`。这和操作系统里「按页分配、最后一页没用满」是同一类内部碎片（internal fragmentation）。

在 Ch 00 的 1,059 个 block 容量下，不同 `max_model_len` 的几何后果（按固定 `block_size=128` 推算；实际 vLLM 会按后端/配置选块大小，以运行时日志为准）：

| `max_model_len` | 每请求 block 数 | 最大并发（请求数） | 有用 token 槽位 | block 槽位利用率 |
|---:|---:|---:|---:|---:|
| 64 | 1 | 1059.00 | 67,776.0 | 50.00% |
| 100 | 1 | 1059.00 | 105,900.0 | 78.12% |
| 128 | 1 | 1059.00 | 135,552.0 | 100.00% |
| 129 | 2 | 529.50 | 68,305.5 | 50.39% |
| 256 | 2 | 529.50 | 135,552.0 | 100.00% |
| 512 | 4 | 264.75 | 135,552.0 | 100.00% |

表格的 `useful_tokens = max_concurrency × max_model_len`：129-token 请求需要 2 个 128-block，却只用 129 个 token，所以槽位利用率掉到 50.39%；256 和 512 因为正好是 block 整数倍，利用率回到 100%。这说明**并发上限不只看总 token 容量，还看请求长度与 block 边界的对齐**；而 `max_model_len` 越小，块内部碎片和可并发数之间的平衡越敏感。

### 4. 静态解码的长尾

解码阶段也有长尾：四条请求分别输出 `[4, 8, 32, 6]` 个 token，静态 batching 要一起跑到第 32 步：

```text
占用槽位-步数：4 × 32 = 128
有用输出 token-步数：4 + 8 + 32 + 6 = 50
浪费：78 / 128 = 60.9%
```

已结束的请求在这 32 步里仍占着 batch 槽位，不能释放让新请求进来；这正是 Ch 03 的 continuous batching 要处理的问题。

## 推理指标：TTFT、TPOT、ITL 与吞吐

先看一条请求的时间线。这里把「到达」和「被调度」分开，因为二者之间的排队时间常被忽略：

```text
请求到达              开始调度                第 1 个 token 输出          最后 1 个 token
   |------ queue ------|------ prefill + 采样 -------|------ decode 若干步 ------|
   |<------------------- TTFT --------------------->|
                                                   |<-- ITL -->|<-- ITL -->|
   |<------------------------- e2e latency ---------------------------------->|
```

vLLM 0.35.0 的指标设计在 `docs/design/metrics.md`；实现中的时间戳计算在 `vllm/v1/metrics/stats.py`：

- **TTFT（Time To First Token，首 token 延迟）**：请求到达至收到第一个输出 token 的时间。在当前 vLLM 实现里，`first_token_latency = _time_since(req_stats.arrival_time)`（`vllm/v1/metrics/stats.py:550-551`），因此包含排队和 prefill；另有 `prefill_time = first_token_ts - scheduled_ts`（`:629`）与 `queued_time = scheduled_ts - queued_ts`（`:625`）可拆开看。**比较 TTFT 时先确认起算点是到达还是开始执行**，不同 benchmark 可能不同。
- **TPOT（Time Per Output Token，每输出 token 时间）**：每个请求在首 token 之后，平均每生成一个输出 token 花费的时间。vLLM 的 `mean_time_per_output_token` 定义为 `decode_time / (num_generation_tokens - 1)`，其中 `decode_time = last_token_ts - first_token_ts`（`vllm/v1/metrics/stats.py:631-644`）；与文档公式 `(e2e_latency - TTFT) / (num_output_tokens - 1)` 一致（`docs/design/metrics.md:55`）。只生成 0 或 1 个 token 的请求，TPOT 记为 0。
- **ITL（Inter-Token Latency，token 间延迟）**：相邻两次流式输出之间的墙钟间隔，`vllm:inter_token_latency_seconds`。一次输出只含 1 个 token 时，它近似 TPOT；如果一次输出打包了多个 token（例如投机解码）或统计加权方式不同，两者会偏离（`docs/design/metrics.md:54-56`）。
- **端到端延迟（e2e latency）**：请求到达至最后一个输出 token 的时间。只生成 1 个 token 时，e2e 约等于 TTFT；多 token 时 `e2e ≈ TTFT + (N_out - 1) × TPOT`。
- **吞吐（throughput）**：必须说清分子分母。常见口径有输出 token/s、总 token/s（输入 + 输出）和请求/s。例如 `输出 token/s = 全部请求生成的输出 token 总数 / 统计时间窗口`。把不同口径混用时，比较容易得出矛盾结论。

用一组明确标注为**假设值**的数字走一遍公式（不是本机基准）：

```text
TTFT = 0.40 s, TPOT = 0.02 s, N_out = 100
e2e = 0.40 + (100 - 1) × 0.02 = 2.38 s
单流输出吞吐 = 100 / 2.38 ≈ 42.0 tokens/s

假设 batch=16，整个 batch 的 e2e = 3.0 s
聚合输出吞吐 = 16 × 100 / 3.0 ≈ 533.3 tokens/s
请求吞吐 ≈ 16 / 3.0 ≈ 5.3 req/s
```

注意批量请求的 e2e 不一定等于单请求 e2e，因为批内请求互相等待、调度器可能混合 prefill/decode；这里只是示范「延迟」和「聚合吞吐」如何换算。

### 为什么 batch 越大吞吐越高，什么时候不再涨

解码阶段的一步可以近似成一个资源约束问题。设：

- `B`：当前在跑的请求数（解码 batch 大小）；
- `W`：模型权重字节数（FP16 时约 `2N`，`N` 为参数量）；
- `S`：平均上下文长度；
- `K = KV_bytes_per_token`；
- `BW`：有效显存/内存带宽；`F`：有效算力。

解码一步需要读权重一次（近似 `W` 字节），并读各请求的历史 K/V（近似 `B·S·K` 字节），同时做约 `2N·B` 次浮点运算（只算权重矩阵乘，忽略注意力与开销）。于是：

```text
t_step ≥ max( (W + B·S·K) / BW,  (2N·B) / F )
tokens_per_s = B / t_step
```

这是忽略激活、调度和 kernel 开销的一阶模型，但足以解释三个区间：

1. **权重读取占主导**（`B`、`S` 小，`W >> B·S·K`）：`t_step ≈ W/BW` 与 `B` 关系小，`tokens_per_s ≈ B·BW/W` 随 `B` 增长，batch 接近线性提升吞吐。
2. **KV 读取占主导**（长上下文、大 batch）：`t_step ≈ B·S·K/BW`，`tokens_per_s ≈ BW/(S·K)`，继续加 batch 的吞吐收益趋近饱和，还要付出延迟。
3. **计算占主导**（例如 prefill 一次处理 `T` 个 token，或 GPU 算力不足）：`tokens_per_s` 受 `F/(2N)` 限制；prefill 的算术强度约为 `T` FLOP/byte（权重读一次、算 `T` 个 token），比 decode 更偏计算受限。因此 prefill 和 decode 的最优 batch/调度策略不同，这也是 Ch 12 的 chunked prefill 与 Ch 13 的混合调度要处理的问题。

性能和容量不能只看「吞吐」：增加 `B` 往往提高总吞吐，却抬高每个请求的排队与 TPOT；`max_model_len`、KV dtype、GQA 决定 KV 容量，从而决定 `B` 的上限。实际调参时把这几个变量分开测，比只盯一个 `tokens/s` 数字更有用。

## 底层机制：vLLM 如何把公式变成 page

在 vLLM 的 KV cache 抽象中，一个 block 不止包含一个 token；`AttentionSpec` 的 page 大小按「每个 KV 头 × block 内 token 数 × K/V 内容字节」计算。`vllm/v1/kv_cache_interface.py:500-508` 给出（每层视角）：

```python
    @property
    def state_content_size_bytes(self) -> int:
        """Bytes per (head slot, stored state) cell of the page."""
        if self.state_content_bytes is not None:
            return self.state_content_bytes
        return (self.head_size + self.head_size_v) * get_dtype_size(self.dtype)

    @property
    def unpadded_page_size_bytes(self) -> int:
        return self.num_heads * self.num_states * self.state_content_size_bytes
```

对标准注意力：`num_heads` 是 `num_kv_heads`，`num_states = block_size`（因为一个位置一个状态），`head_size_v = head_size`，所以每层每个 block 的字节数是：

```text
per_layer_block_bytes = num_kv_heads × block_size × (head_dim + head_dim) × bytes_per_elem
                      = 2 × num_kv_heads × block_size × head_dim × bytes_per_elem
```

乘上 `num_layers` 就是整块（跨层）的字节数。代入 opt-125m、`block_size=128`：`2×12×128×64×2 = 393,216 B` per layer；再乘 12 层得到 `4,718,592 B = 4.50 MiB`，与前面的 `128 × 36,864` 完全一致。`vllm/v1/attention/backends/cpu_attn.py:419-424` 的 CPU backend 把单个 KV 张量看作 `[num_blocks, num_kv_heads, block_size, 2 * head_size]` 再切成 K/V；注意力元数据里同时带 `block_table_tensor` 与 `slot_mapping`（`cpu_attn.py:218-219`），前者告诉 kernel 每个逻辑位置在哪个物理 block，后者告诉它新 token 写到哪个槽位。分页管理细节留给 Ch 06、Ch 07、Ch 09。

## 对比与取舍

| 维度 | 选择 A | 选择 B | 关键权衡 |
|---|---|---|---|
| KV 头 | MHA（`H_kv=H_q`） | GQA/MQA（`H_kv<H_q`） | KV 字节按头数线性下降；模型表达力/训练适配成本上升 |
| KV dtype | FP16/BF16（2 B） | FP8（1 B） | 显存与带宽减半；需要硬件支持（CPU 后端要求 AMX 或 AVX-512，`cpu_attn.py:68-74`），且可能影响精度。本机 i7-7700 只有 AVX2，FP8 路径未实测，属 `guided` |
| KV 分配 | 连续预留最大长度 | 按 block 按需分配 | 连续分配实现直观但有外部碎片/预留浪费；分页限制内部碎片、支持共享，但需要块表和元数据 |
| block 大小 | 小 block（如 16） | 大 block（如 64/128） | 小 block 减少内部碎片，但块表/元数据/调度开销增大；CPU attention 支持 `MultipleOf(32)`，实际取值受后端限制 |
| 批大小 | 小 batch | 大 batch | 大 batch 摊薄权重读取、提高聚合吞吐；但 KV 容量、TPOT、排队延迟和调度干扰都会增加 |
| 缓存存放 | 留在显存/内存 | 预取/换出到主机或远端 | 省显存但多一次传输；分块预取与带宽/延迟需要权衡（Ch 30） |

## 踩雷集锦

1. **错误直觉：KV cache 大小 = `2 × layers × hidden_size × seq_len × bytes`。**
   **正确认识**：必须用 `num_kv_heads × head_dim`，不是 `hidden_size`；MHA 下二者恰好相等只是特例。对 GQA/MQA，把 `hidden_size` 当 KV 维度会把容量高估 `H_q / H_kv` 倍；漏掉 `2` 会少算一半；漏掉层数会只剩一层的量级。

2. **错误直觉：opt-125m 有 12 个注意力头，所以每个头的向量是 768 维。**
   **正确认识**：`head_dim = hidden_size / num_attention_heads = 768 / 12 = 64`；768 是 12 个头拼回去后的总维度。每头 64 维、12 头、K 与 V、12 层、FP16，乘出来才是 36,864 B/token。

3. **错误直觉：日志里的 135,552 tokens 就是最多 135,552 个并发请求。**
   **正确认识**：它是 token 槽位数，不是请求数；并发请求上限约为 `num_blocks / ceil(max_model_len / block_size)`。本机 `max_model_len=256`、`block_size=128` 时是 `1059 / 2 = 529.5x`；请求平均长度更短时可以并发更多，但短请求长度不是 block 整数倍时也会因内部碎片损失槽位。

4. **错误直觉：TTFT 就是 prefill 时间，排队时间不算在首 token 延迟里。**
   **正确认识**：vLLM 当前实现从请求 `arrival_time` 起算 TTFT（`vllm/v1/metrics/stats.py:550-551`），包含排队与 prefill；另有 `request_queue_time_seconds` 和 `request_prefill_time_seconds` 可供拆分（`docs/design/metrics.md:59-64`）。看 benchmark 报告时先确认起算点，否则不可直接比较。

5. **错误直觉：TPOT 的分母是输出 token 总数。**
   **正确认识**：TPOT 衡量「首 token 之后每个输出 token 的平均间隔」，分母是 `N_out - 1`（`vllm/v1/metrics/stats.py:639-644` 用 `num_generation_tokens - 1`）；生成 0 或 1 个 token 时记为 0。把 `N_out` 当分母会在短输出上明显低估 TPOT。

6. **错误直觉：batch 改为 2 倍，吞吐就一定变为 2 倍。**
   **正确认识**：只有权重读取占主导、且 KV 与算力仍有富余时，吞吐才接近线性增长。按 roofline 近似，KV 读取或计算成为瓶颈后，`tokens_per_s` 会趋于饱和，同时每个请求的 TPOT 可能上升；必须结合 `B`、上下文长度和硬件实测判断。

## 进阶：再往深一层

- **共享前缀能再省一截**：如果多条请求有共同 system prompt，它们的 KV block 可以共享同一份物理块（写时复制/引用计数），实际容量需求不再是「每条请求独立乘以长度」。这是 prefix caching（前缀缓存）与 Ch 08 的主题，也是 PagedAttention 论文强调的额外收益。
- **块大小不是孤立参数**：它同时影响内部碎片、块表条目数、调度器检查开销、attention kernel 的向量化效率。vLLM 的注意力后端可以声明支持的块大小，CPU `CPU_ATTN` 要求 32 的倍数（`cpu_attn.py:64-65`）；设计新后端时要先读 Ch 20 的接口约定。
- **KV 量化/压缩**：把 KV dtype 从 FP16 换成 FP8/INT8 或做低秩压缩，直接改变公式中的 `bytes_per_elem`；代价是精度、反量化开销和硬件支持。FP8 路径在本机 CPU 上未实测，不能把 GPU/AMX 的数字直接套到 AVX2 机器。
- **把容量规划变成概率问题**：真实请求长度是分布而不是固定 `max_model_len`；只按最坏长度算并发会过于保守。可结合请求长度分布、目标排队概率与 block 取整，估算 95 分位并发与 KV 占用。需要实测吞吐/延迟时，回到 Ch 28 的基准方法。

## 动手练习

1. 运行 `02_kv_budget.py`，把 `num_kv_heads` 改为 4 后重新推导：每 token 字节、135,552 个 token 能装多少 GiB、`max_model_len=256` 时并发请求数变为多少？验证相对 MHA 是否正好 3 倍。
2. 把 `max_model_len` 依次改为 128、129、256、512，先手算 block 数与并发，再对照脚本的 `block 粒度与 max_model_len` 表；解释 129 为什么会造成约一半的块槽位浪费。
3. 用本章公式算一个你自己关心的模型：32 层、32 个 Q 头、8 个 KV 头、`head_dim=128`、FP16。问：单 token 多少字节？一条 4,096-token 请求要多少 MiB？如果 KV 容量是 8 GiB，大约能放多少 token？再算 MHA（32 KV 头）的同一组数字，比较差距。
4. 给定 TTFT=0.30s、TPOT=0.015s、`N_out=50`，求 e2e 与单流输出 tokens/s；再求 `N_out=1` 时的 TPOT 与 e2e 关系。把结果和 `docs/design/metrics.md:54-56` 的公式逐项核对。
5. 把一段代码改成「为每条请求固定预留 `max_model_len`」，用 100 条随机长度（1..256）的请求算平均预留利用率，对比按 block 按需分配的利用率。这个实验会和 Ch 03 的模拟形成呼应。
6. 读 `vllm/v1/metrics/stats.py:620-650`，列出 `e2e_latency`、`queued_time`、`prefill_time`、`decode_time` 的起止时间戳；说明 `e2e` 与 `queued + prefill + decode` 之间是否还差 `arrival_time` 到 `queued_ts` 的一段，以及在什么条件下三者相加等于 e2e（注意 prefill 和 decode 的时间边界）。

## 本章重点整理

- KV cache 公式：`2 × L × H_kv × d_head × bytes_per_elem × seq_len`；opt-125m（12 层、12 KV 头、head_dim 64、FP16）是 `36,864 B/token`。
- 135,552 tokens = `135,552 × 36,864 B = 4,996,988,928 B ≈ 4.65 GiB`；在 CPU `block_size=128` 下是 1,059 个 block，每 256-token 请求占 2 个 block，得到 `529.50x` 并发，与启动日志一致。
- GQA/MQA 通过降低 `num_kv_heads` 线性减少 KV；opt-125m 维度下 MQA 可降到 1/12。它不改变 Q 头数与模型权重规模，通常需要训练/适配。
- 浪费来自三处：静态 padding（示例 57.8%）、按 `max_model_len` 连续预留（8 个 token 占 256 的例子浪费 96.9%）、block 内部碎片（130 对 128 浪费 49.2%）；静态解码还有 60.9% 的长尾槽位浪费。
- 指标口径：TTFT 从到达起算（含排队），TPOT 用 `decode_time/(N_out-1)`，ITL 是相邻流式输出间隔，吞吐要说清分子（输出 token / 总 token / 请求）与时间窗口。
- 解码近似受内存带宽约束；`t_step ≥ max((W + B·S·K)/BW, 2NB/F)`。batch 增大只在权重读取占主导时带来接近线性的吞吐提升，之后会因 KV 读取或算力饱和而收益递减，且延迟可能上升。
- vLLM 的 page 大小按每层 KV 头 × block 内 token 数 × `(head_dim + head_dim_v)` × dtype 字节计算；块表和 `slot_mapping` 决定实际读写位置（Ch 06/09 展开）。

## 自我检核

- [ ] 不看公式表，能独立写出 KV cache 字节数公式，并说明每一项的物理含义；能指出把 `hidden_size` 当 `head_dim`、漏掉 `2`、漏掉层数分别会错多少。
- [ ] 给定 opt-125m config 和 `block_size=128`，能手算 36,864 B/token、每 block 4.5 MiB、135,552 tokens 的 GiB 数和 529.50x 并发的来历。
- [ ] 能解释 GQA/MQA 为什么能省 KV 却不能靠推理开关把 MHA 模型直接变成 GQA，并说出一个额外的代价。
- [ ] 能区分 padding 浪费、按 `max_model_len` 预分配浪费、block 内部碎片和静态解码长尾，并各举一个数值例子。
- [ ] 能用时间线解释 TTFT、TPOT、ITL、e2e 与吞吐的关系；知道为什么 `N_out=1` 时 TPOT 是 0，以及为什么 ITL 和 TPOT 可能不一致。
- [ ] 能用 roofline 的 `W + B·S·K` 项解释「为什么 batch 大了吞吐先涨后平」，并说明 prefill 和 decode 的瓶颈差异。
- [ ] 如果面试官问「vLLM 启动日志里的 135,552 tokens 和 529.50x 是怎么算出来的」，你能从 config、公式、block size 到日志逐项推出来。

## 延伸阅读

- **[Efficient Memory Management for Large Language Model Serving with PagedAttention（arXiv:2309.06180）](https://arxiv.org/abs/2309.06180)**
  - **读哪里**：§2 背景（KV cache 随序列与 batch 增长）、§4 PagedAttention、§5 内存管理；重点是论文对 KV 显存浪费的分类与实验口径。
  - **能学到什么**：本章公式和浪费分类的论文来源；理解 PagedAttention 为什么同时改善显存利用率与吞吐，而不只是「换一种分配器」。
  - **前提**：读完 Ch 01，知道 K/V 是什么；会做字节与 GiB 换算。
- **[vLLM v0.35.0 — Metrics design](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/metrics.md)**
  - **读哪里**：`v1 Metrics`、`Grafana Dashboard` 小节中 TTFT、ITL、TPOT 的定义与差异说明，以及 `request_queue_time_seconds` / `request_prefill_time_seconds`。
  - **能学到什么**：把本章的指标公式和 vLLM 真实暴露的 Prometheus 指标逐项对上，尤其理解 ITL 与 TPOT 为什么不同。
  - **前提**：理解平均值、直方图和分位数的基本概念；知道请求生命周期的 prefill/decode 两阶段。
- **[vLLM v0.35.0 — Paged Attention design note](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/paged_attention.md)**
  - **读哪里**：开头关于「历史文档、当前实现已搬进 attention backend」的 warning，以及 `Block` 的定义与内存布局小节。
  - **能学到什么**：理解 block 粒度与 KV 物理布局的历史来源；避免把论文里的 kernel 细节误当成 v0.35.0 当前代码。
  - **前提**：读完本章的 block 字节推导；对 GPU 线程/共享内存没有要求，可先看概念小节。
- **[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints（arXiv:2305.13245）](https://arxiv.org/abs/2305.13245)**
  - **读哪里**：摘要与 §2 方法（把 MHA checkpoint 转换为 GQA 的 uptraining 过程）。
  - **能学到什么**：GQA 为什么能省 KV、如何从已有 MHA 模型得到，以及质量与 KV 头数的权衡依据。
  - **前提**：知道 Q/K/V 和多头注意力的形状；不要求读过 Transformer 训练细节。
- **[Fast Transformer Decoding: One Write-Head is All You Need（arXiv:1911.02150）](https://arxiv.org/abs/1911.02150)**
  - **读哪里**：摘要与关于增量解码访存瓶颈的分析（MQA 的由来）。
  - **能学到什么**：理解「decode 受内存带宽限制，减少 KV 头/读写量为什么能加速」的原始直觉，和本章 roofline 模型相互印证。
  - **前提**：读完 Ch 01 与本章的 KV 字节公式；知道矩阵乘和内存带宽概念即可。

→ [Ch 03 从 HF generate 到 vLLM：问题与解法](./03-why-vllm.md)
