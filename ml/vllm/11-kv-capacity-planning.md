# Ch 11 — KV cache 初始化与容量规划

> **目标**：把 vLLM 启动时的「可用内存 → KV cache 预算 → block 数 → 并发与 token 容量」链路算成可复现的账本；理解 CPU 与 GPU 在内存探测上的差异、`block_size` 解析为什么可以是 128 而不是配置默认的 64、`max_model_len` 与容量检查如何拦截不可行配置，并能独立规划任意模型/机器的 KV 容量。

> **环境**：vLLM 0.35.0（V1 引擎，源码 commit `4cc0dd4`）、Python 3.14.4、`torch 2.14.0+cpu`、Linux x86_64、i7-7700、15.02 GiB RAM。CPU 日志事实来自 [Ch 00 — 环境搭建与证据基线](./00-environment-setup.md) 的实测；本章脚本 `ml/vllm/code/11_capacity_plan.py` 读取真实 `ModelConfig`、NUMA 内存信息与 vLLM 容量函数，不启动引擎。GPU 内存 profile 公式来自源码，因本机 GTX 1050（CC 6.1）不支持 vLLM 0.35.0，相关执行路径标 `guided`。

## 为什么需要这个？

Ch 00 的 CPU 启动日志里有一行常被略过的数字：

```text
CPU KV cache size: 135,552 tokens, Maximum concurrency for 256 tokens per request: 529.50x
```

它同时依赖模型几何、dtype、块大小、宿主内存总量、`gpu_memory_utilization`、worker 启动时的进程 RSS 和 block 取整规则。任何一个因子变化，日志都会变；如果不理解整条推导链，就会在容量规划时犯三类常见错误：

- **把 token 容量当并发请求数**：`135,552 tokens` 是「所有可缓存 token 槽位」，不是「135,552 条请求」。每条 `max_model_len=256` 的请求要占 2 个 block（256 slots），所以并发是 `1059 / 2 = 529.50x`。
- **用显示值反推精确值**：日志里的 `Auto set (4.66/15.02) GiB` 经过 `round(..., 2)` 展示，`1.35 GiB` 的 non-KV 消耗也经过同样舍入；从两位小数无法唯一反推出精确字节数。复现精确日志需要知道 vLLM 用的是 `ceil(total × util)`、`floor(kv_budget / bytes_per_block)` 与 `int(concurrency × max_model_len)`，而不是先把 GiB 数四舍五入再除。
- **误解 CPU 的参数名**：`--gpu-memory-utilization` 在 CPU backend 上控制的是**宿主 RAM 的预留比例**（`cpu_worker.py:74-78` 与 `:229-233` 的报错都明确提示了这点），不是 GPU 显存比例；`--kv-cache-memory-bytes` / `VLLM_CPU_KVCACHE_SPACE` 才会绕过自动估算。

容量规划也是 OOM 与启动失败的诊断起点。`ValueError: To serve at least one request ... estimated maximum model length is ...`、`User-specified max_model_len ... is greater than the derived ...`、`Auto set ... consumed by non-kv usages` 这些信息都在告诉你：当前失败的是「模型最大长度」「KV 预算」「block 粒度」还是「进程基线内存」。读懂它们，比调大一个参数更可靠。

## 先建立直觉

### CPU 启动内存账本的瀑布图

把本章实测的数值按顺序画成一条瀑布：

```text
节点 0 总内存                       15.02 GiB (16,130,134,016 B)
  × gpu_memory_utilization=0.4
  ceil()
  预留总额 requested                 6.01 GiB (6,452,053,607 B)
   减去 worker 进程已占用 RSS        1.35 GiB (日志显示值)
   = KV cache 预算                  4.66 GiB (约 5,000,053,607 B)
   每个 block (128 token, 12 层)     4.50 MiB (4,718,592 B)
   floor 后得到 block 数            1059 块（余 3,064,679 B，不足 1 块）
   每条 256-token 请求需             cdiv(256, 128) = 2 块
   最大并发 = 1059 / 2              529.50x
   token 容量 = int(529.5 × 256)    135,552 tokens
```

两个关键的取整方向：

- **向上取整**出现在「总内存 × 利用率」（`math.ceil`）与「每请求块数」（`cdiv` / `ceil`）。预留多一点、保证请求有足够槽位。
- **向下取整**出现在「预算能切出几个完整 block」（`budget // bytes_per_block`）与「能容纳几条完整请求」（`num_blocks // blocks_per_request`）。物理池不能分出半个块，整请求也不能超过并发上限。

浮点并发 `529.50x` 的含义是「容量上还能容纳 0.5 条满长度请求的 KV」，并非真的能调度半条请求；所以日志下方还有整数计入的 `full_requests=529`、`full_request_tokens=135,424`。这半条请求对应 1 个多余 block（128 个 token 槽位），因为 1059 个 block 去掉 529 条请求占用的 1058 个，还剩 1 个。

### `block_size` 的三层来源

配置、平台倍率与 backend 约束会依次改写块大小。对 `facebook/opt-125m` 的 CPU 启动，链路是：

```text
CacheConfig.block_size 默认值         64（vllm/config/cache.py:185）
        │ 用户未显式指定（user_specified_block_size=False）
        ▼
CpuPlatform.update_block_size_for_backend()
  调用 _preferred_block_size_for_backends(..., 128)
                                        （vllm/platforms/cpu.py:575-589）
        ▼
CPUAttentionBackend.get_preferred_block_size(128) → 128
  且 supports_block_size 接受 MultipleOf(32)
                                        （cpu_attn.py:64-65）
        ▼
最终生效 block_size = 128
```

这条链解释了为什么直接构造 `CacheConfig()` 看到 `block_size=64`，而启动日志与真实分块按 128 算：`CacheConfig` 的默认值只是「用户没填时的初始配置」，平台会在 `update_block_size_for_backend` 里根据 backend 能力和偏好重新解析。Ch 08 的探针也验证了这一点：`CacheConfig().block_size=64`，但真正运行时的 `resolved block_size=128`。

除了 CPU 的 128，v0.35.0 还有两类硬覆盖，读源码或配置日志时需要留神：

- **CPU MLA 路径**强制 `block_size=16`；如果用户显式指定了其他值，会打印 warning 并覆盖。见 `vllm/platforms/cpu.py:308-326` 的 `reference_cpu_mla_enabled` 分支。
- **DeepSeek-V4 CPU 路径**强制 `block_size=256`；用户显式指定其他值时同样 warning 覆盖（`vllm/platforms/cpu.py:316-326`）。
- **用户显式设置的 block_size** 若不是 32 的倍数，CPU 平台会打印「multiples of 32」的性能提示，但不会在偏好选择阶段直接替换用户值；是否通过 backend 校验由后续 `supports_block_size` 与配置检查决定。

所以做容量规划前，先确定「最终生效 block_size」，不能只看 `CacheConfig` 默认值或 CLI 没填就直接取 64。本章脚本第 1 节会实际打印这些字段与 backend 能力。

### GPU 的账本形状（`guided`）

GPU 路径与 CPU 同样有「预留总额 → 非 KV 消耗 → KV 预算 → block 数」四步，但「非 KV 消耗」来自显存 profiling，而非 RSS：

```text
requested_memory = ceil(initial_total_memory × resolved_gpu_memory_utilization)
available_kv_cache_memory =
    requested_memory
    - profile_result.non_kv_cache_memory
    - cudagraph_memory_estimate
num_blocks = floor(available_kv_cache_memory / bytes_per_block)
```

源码锚点：`vllm/v1/worker/utils.py:800-801` 计算 `requested_memory`；`vllm/v1/worker/gpu_worker.py:744` 的 `determine_available_memory` 做 profile run；`:847-850` 计算 `available_kv_cache_memory_bytes`。本机 GPU 不可用，这里只写公式与源码依据；脚本第 6 节的 24 GiB / 0.9 / 4 GiB / 0.5 GiB 示例是**假设输入**的算术演示，标 `guided`，不是实测输出。

## 复现本机 135,552 tokens / 529.50x

### 第 1 步：读模型几何与单层页

`facebook/opt-125m` 的本机缓存 config 与 `AttentionSpec` 计算在脚本第 1 节输出：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/11_capacity_plan.py
```

离线且本地缓存没有权重时，脚本可能向 stderr 打印一条 `safetensors metadata` 获取警告，不影响配置读取与容量计算；下文只摘录 stdout。实测输出（第 1 节节选）：

```text
== 1. 真实配置默认值与 opt-125m 几何 ==
CacheConfig().block_size=64 (DEFAULT_BLOCK_SIZE 配置默认) | CPU_ATTN kernel block sizes=[MultipleOf(32)] | CPU preferred(128)=128
CPU fp8 supported=False | amx=False avx512=False
opt-125m: layers=12 heads=12 hidden=768 head_dim=64 dtype=torch.float16 dtype_bytes=2
kv_bytes_per_token = 2 * 12 * 12 * 64 * 2 = 36864
AttentionSpec(block_size=128).page_size_bytes=393216 B (per layer) | 12 层合计=4718592 B
```

推导与 Ch 02 保持一致：

- 每层每 token：`2(K/V) × 12(kv_heads) × 64(head_dim) × 2(FP16 bytes) = 3,072 B`。
- 12 层合计：`12 × 3,072 = 36,864 B/token`。
- 单层 `block_size=128` 的 `page_size_bytes`：`128 × 3,072 = 393,216 B`。
- 12 层合计的组页大小：`12 × 393,216 = 4,718,592 B = 4.50 MiB`。同一 group 的 12 层共享一张 block table，因此一个物理 block 覆盖 12 层各 128 个 token 槽位。

注意 `AttentionSpec.page_size_bytes` 是**单层**页大小；`KVCacheGroup.page_size_bytes` 才是模型实际分配时按「组内层数」累加后的组页大小。脚本中 `get_kv_cache_groups` 构造出 1 个 group，`groups[0].page_size_bytes` 恰好是 4,718,592 B。

### 第 2 步：从字节预算推到 block 数

本机真实总量 `get_memory_node_info(0).total_memory = 16,130,134,016 B`，`format_gib` 显示 15.02 GiB。按 `utilization=0.4`：

```text
requested = ceil(16,130,134,016 × 0.4) = 6,452,053,607 B  (显示 6.01 GiB)
consumed  = 1,452,000,000 B（用于复现日志 1.35 GiB 的代表性精确值）
kv_budget = 6,452,053,607 - 1,452,000,000 = 5,000,053,607 B (显示 4.66 GiB)
bytes_per_block = 4,718,592 B
num_blocks = floor(5,000,053,607 / 4,718,592) = 1059
leftover = 5,000,053,607 - 1059 × 4,718,592 = 3,064,679 B (< 4,718,592)
blocks_per_request = cdiv(256, 128) = 2
max_concurrency = 1059 / 2 = 529.5
kv_tokens = int(529.5 × 256) = 135,552
```

脚本第 2 节实测输出：

```text
== 2. 本机 CPU 容量推导（复现 135,552 tokens / 529.50x） ==
total=16130134016 B (15.02 GiB)
requested=ceil(total*0.4)=6452053607 B (6.01 GiB)
consumed=1452000000 B (1.35 GiB)
kv_budget=requested-consumed=5000053607 B (4.66 GiB)  # 日志显示 4.66
bytes_per_block=4718592 B (4.50 MiB)
num_blocks=1059 leftover=3064679 B (< 1 block=4718592 B -> True)
blocks_per_request=ceil(256/128)=2 max_concurrency=1059/2=529.50x
kv_tokens=int(529.5*256)=135552 full_requests=529 full_request_tokens=135424
vLLM 校验: groups=1 group_page=4718592 B max_concurrency=529.5 -> get_kv_cache_capacity=(135552, 529.5)
```

这里必须说明口径：Ch 00 的启动日志只打印了 `consumed` 的两位小数（`1.35 GiB`），没有打印精确字节数。为了独立复现，脚本取 `1,452,000,000 B` 作为落在这一显示区间的代表性输入；它不是从日志反推的唯一真值。只要真实 RSS 落在能产生相同取整结果的区间内，`kv_budget` 切出的 `num_blocks` 与日志就一致。关键是验证了 vLLM 的公式和函数：脚本最后用真实 `get_kv_cache_groups` 与 `get_kv_cache_capacity` 复核，返回 `(135552, 529.5)`，与本机日志逐项吻合。

另一个容易误读的舍入点是容量 GiB 与预算 GiB 的含义：1059 个块实际占用 `1059 × 4,718,592 = 4,996,988,928 B`，折合 `4.6538 GiB`；按 token 公式 `135,552 × 36,864` 也得到同一数字（Ch 02 的「约 4.65 GiB」来自这里）。而 `kv_budget` 为 `4.66 GiB`，其中包含最后剩余、无法再切出一个块的 `3,064,679 B`。启动日志的两处 4.66 GiB 分别描述「内存预留预算」，4.65 GiB 描述「已切成块的 token 容量」，两者不矛盾。

### 第 3 步：为什么日志是 135,552 而不是 135,424

`vllm/v1/core/kv_cache_utils.py:1191` 的 `get_kv_cache_capacity` 实现只有几行：

```python
# vllm/v1/core/kv_cache_utils.py:1191-1199（节选）
def get_kv_cache_capacity(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> tuple[int, float]:
    """Get the group-aware KV cache token capacity and max concurrency."""
    max_model_len = vllm_config.model_config.max_model_len
    max_concurrency = get_max_concurrency_for_kv_cache_config(
        vllm_config, kv_cache_config
    )
    return int(max_concurrency * max_model_len), max_concurrency
```

- `max_concurrency = num_blocks / blocks_per_request = 529.5`，是浮点容量指标。
- `num_tokens = int(max_concurrency * max_model_len) = int(135,552) = 135,552`，是把浮点并发乘满长度后取整得到的**槽位容量**。
- 若按整数完整请求计算，`full_requests = floor(1059 / 2) = 529`，`529 × 256 = 135,424`；余下 128 个 token 槽位来自 1058 个块之外的 1 个剩余块。

两个数字都在说同一件事：**池里有 1059 个 block，每个 128 token；可容纳 529 条满长度请求，另剩 128 个 token 槽位**。日志选用 `int(concurrency × max_model_len)`，它适合描述「总 token 容量」，而调度器实际按整请求与 block 分配时，要用 `num_blocks // blocks_per_request` 判断完整请求数。规划时把两者区分开，就不会出现「135,552 个槽位，为什么 256 token 的请求只能并发 529 条」的困惑。

## 同一字节预算下的变体：block_size 与 max_model_len

脚本第 3 节固定第 2 节推出的 `5,000,053,607 B` KV 预算，改变 `block_size` 与 `max_model_len`，输出如下：

```text
== 3. 同一字节预算下变化 block_size / max_model_len ==
block | max_len | bytes/blk | blocks | blk/req | concurrency | kv_tokens | full_req_tokens | slot_util
  128 |     256 |   4718592 |   1059 |       2 |      529.50 |    135552 |          135424 |   100.00%
   64 |     256 |   2359296 |   2119 |       4 |      529.75 |    135616 |          135424 |   100.00%
  128 |     200 |   4718592 |   1059 |       2 |      529.50 |    105900 |          105800 |    78.12%
  128 |     129 |   4718592 |   1059 |       2 |      529.50 |     68305 |           68241 |    50.39%
  128 |     128 |   4718592 |   1059 |       1 |     1059.00 |    135552 |          135552 |   100.00%
  128 |     512 |   4718592 |   1059 |       4 |      264.75 |    135552 |          135168 |   100.00%
```

### `block_size=64`：两种口径为什么差 1 块

若只看第二节的 token 容量 `135,552`，直接做 `135,552 / 64 = 2,118` 个块，每请求 4 块，并发仍是 `2118/4 = 529.50x`。这正是「按固定 token 容量反推」的口径（Ch 02 演示过这一算法）。

但在同一**字节预算**下重算，实际是：

```text
bytes_per_block = 64 × 36,864 = 2,359,296 B
num_blocks = floor(5,000,053,607 / 2,359,296) = 2119
leftover = 705,383 B
concurrency = 2119 / 4 = 529.75x
kv_tokens = int(529.75 × 256) = 135,616
```

多出的 1 个块来自 128 口径留下的 `3,064,679 B` 余量：它虽然不足一个 `4,718,592 B` 的 128-token block，却足以切出一个 `2,359,296 B` 的 64-token block（`3,064,679 > 2,359,296`）。因此：

- **按已算出的 token 容量做算术缩放**：`135,552 / 64 = 2,118` 块、`529.50x`，保持 token 容量不变，适合解释「同一池改用更小块能装多少槽位」。
- **按同一字节预算重新向下取整**：`2119` 块、`529.75x`、`135,616 tokens`，更贴近真实初始化时 `num_blocks = budget // bytes_per_block` 的结果。

两种口径都自洽，只是起点不同；做实际容量规划时，应以**字节预算**为起点重新计算，避免把「token 容量」当成不能被更小块切分的硬上限。

### `max_model_len` 不是 block 或 token 容量的整数因子时

`max_model_len=200` 时，`blocks_per_request = cdiv(200, 128) = 2`，每请求仍占 2 个完整块（256 个槽位），其中 56 个槽位是该长度的尾部碎片：

- `kv_tokens = int(529.5 × 200) = 105,900`：vLLM 日志口径，用浮点并发乘以最大长度。
- `full_request_tokens = 529 × 200 = 105,800`：整数完整请求口径。
- `slot_util = 200 / 256 = 78.125%`：池中每个逻辑块平均只有 78.12% 的槽位对应最大长度请求。

`max_model_len=129` 更极端：仍需 2 个块（256 槽），槽位利用率 50.39%；`max_model_len=128` 只需 1 块，相同 block 数下并发翻倍到 1059x；`max_model_len=512` 时每请求 4 块，并发降到 264.75x。这个表说明：**改变 `max_model_len` 会改变每请求占用的 block 数与尾部碎片，不只是线性地改变 token 容量**。如果线上请求实际长度方差大，规划并发时应按真实长度分布估块数，而不是只看日志的满长度并发。

## `--calc`：可复用的容量规划命令行

脚本带有一个轻量计算器入口，适合把任意机器/任意模型几何代入：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/11_capacity_plan.py \
  --calc --total-gib 15 --util 0.4 --consumed-gib 1.35 \
  --block-size 64 --max-model-len 256
```

实测输出：

```text
total=15.0 GiB util=0.4 requested=6.0 GiB consumed=1.35 GiB kv_budget=4.65 GiB
block_size=64 bytes/token=36864 bytes/block=2359296 num_blocks=2116 leftover=629146 B
max_model_len=256 blocks/req=4 concurrency=529.00x kv_tokens=135424 full_requests=529 full_request_tokens=135424 slot_util=100.00%
```

这次输出的 `15.0 GiB` 是命令显式传入的整数 GiB，`1.35 GiB` 也按 `1.35 × 2^30` 精确换算，和本机实际的 `15.02 GiB` 与显示舍入后的 RSS 并不相等，于是得到 `2116` 块 / `529.00x`。这个差异是一个好练习：**容量数字对输入精度和取整顺序非常敏感**，做规划时必须写清楚用的是「显示值」还是「精确字节数」。真实初始化里的 `total_memory` 来自 `get_memory_node_info` 的精确字节与 `ceil`，而不是日志中的两位小数。

`--calc` 也支持修改 `--bytes-per-token`（例如换成 GQA/FP8 假设）和 `--max-model-len`，适合做「如果换成 8 KV 头会怎样」「如果上下文从 256 升到 1024 会怎样」的快速敏感性分析。

## 底层机制：KV cache 初始化的完整流水线

### `EngineCore._initialize_kv_caches`

`vllm/v1/engine/core.py:297` 的 `_initialize_kv_caches` 是启动时 KV 配置的收口点，核心顺序可以概括为：

```text
1. 收集每层 KVCacheLayerConfig
   （get_kv_cache_layer_configs，包含 spec 与 manager）
2. 解析 KV cache layout 与 global KV cache groups
3. 让 executor/worker 探测可用内存：
   available = model_executor.determine_available_memory()
4. get_kv_cache_configs(vllm_config, layer_configs, available, groups)
   → 每个 worker 的 KVCacheConfig（num_blocks、tensors、groups）
5. update_kv_cache_capacity() 记录并打印
   "CPU KV cache size: ..., Maximum concurrency ..."
```

对应源码：入口 `core.py:297`，内存探测与 `get_kv_cache_configs` 调用约在 `core.py:321-366`；`get_kv_cache_configs` 在 `vllm/v1/core/kv_cache_planning.py:1339`；容量日志在 `vllm/v1/core/kv_cache_utils.py:1207-1225`。这解释了为什么「KV cache size」日志总是在 worker 初始化完成后才出现：它依赖 `determine_available_memory` 的实际探测结果，不是单凭 `ModelConfig` 静态算出来的。

### CPUWorker：自动估算与显式指定

`vllm/v1/worker/cpu_worker.py:185` 的 `determine_available_memory` 有两套分支：

1. **显式指定**：`cache_config.kv_cache_memory_bytes` 不为 `None` 时，检查它不超过当前 NUMA 节点的 `available_memory`，直接采用该值，并打印 `Explicitly set (...) GiB for KV cache on node ...`。`VLLM_CPU_KVCACHE_SPACE` 环境变量会被 `CpuPlatform` 转成 `kv_cache_memory_bytes = value × GiB`（`cpu.py:358-361`）；命令行 `--kv-cache-memory-bytes` 也走同一字段。
2. **自动估算**：没有显式指定时，`CPUWorker` 先算 `requested_cpu_memory = ceil(total_memory × memory_fraction)`（`:74-78`），再读取当前进程 RSS 作为 non-KV 消耗，`requested_memory_for_kv = int(requested_cpu_memory - consumed_memory)`（`:216-217`）。如果该值 ≤ 0，报错提示 worker 自身已占满预留；如果该值大于节点 `available_memory`，报错提示其他进程占用了内存；否则采用差值并打印 `Auto set (...)`。

源码摘录（`cpu_worker.py:216-222`，关键分支）：

```python
# vllm/v1/worker/cpu_worker.py:216-222（节选）
            consumed_memory = psutil.Process(os.getpid()).memory_info().rss
            requested_memory_for_kv = int(self.requested_cpu_memory - consumed_memory)
            if requested_memory_for_kv <= 0:
                # The worker's own footprint already fills its reservation, so
                # freeing memory elsewhere cannot help: only a larger
                # reservation or an explicit KV cache size can.
```

这里再次强调 `gpu_memory_utilization` 的命名坑：CPU 上它控制 `memory_fraction`（`resolved_gpu_memory_utilization`），是整机/节点的预留比例；默认值 `0.92` 在 15 GiB 机器上会预留约 13.8 GiB，若模型加载与运行时占用不足，可能因与系统其他进程争抢内存而波动。Ch 00 与本章基线使用 `0.4`，即预留约 6 GiB，让出空间给系统、编译与其他 agent。

### `get_kv_cache_configs` 与内存检查

`vllm/v1/core/kv_cache_planning.py:1339` 的 `get_kv_cache_configs` 会按 `available_memory` 与实际 group 页大小计算每个 worker 的 `num_blocks`，并在 `_check_enough_kv_cache_memory`（`:99`）里检查是否至少能容纳一条 `max_model_len` 请求。检查公式是：

```text
needed_memory = 一条 max_model_len 请求在各 group 所需块数 × 对应 group page_size
if needed_memory > available_memory:
    → 尝试估算当前内存能支持的最大 max_model_len
    → 抛 ValueError("To serve at least one request with the model's max seq len ...")
```

若 `max_model_len` 设置为 `-1`（自动适配），`_auto_fit_max_model_len`（`kv_cache_planning.py:1146`）会用二分搜索寻找能放进可用内存的最大长度；若用户显式给了一个放不下的长度，则直接报错并建议降低 `max_model_len` 或增加内存。脚本第 4 节的真实报错来自 `_check_enough_kv_cache_memory` 与 `ModelConfig` 校验，下面是关键行。

### `max_model_len` 上限与校验

`ModelConfig` 会从 HF config 推导 `derived_max_model_len`，用户指定值不能超过它（除非使用 `VLLM_ALLOW_LONG_MAX_MODEL_LEN` 等显式覆盖）。`vllm/config/model.py:2929` 附近的校验对 `opt-125m`（`max_position_embeddings=2048`）设置 `max_model_len=4096` 会直接抛出 ValidationError。这防止模型在超出训练位置编码范围后产生 NaN 或越界访问。实际运行时，模型的最大长度受两重约束：

- 模型的 `max_position_embeddings` / `model_max_length`（通常由 HF config 决定，可用环境变量谨慎覆盖）；
- KV 容量能否至少容纳一条该长度的请求（由 `_check_enough_kv_cache_memory` 检查）。

这两重约束在规划时的作用不同：前者是模型能力上限，后者是硬件/预算上限。

### GPU 路径对照（`guided`）

对 GPU worker，`determine_available_memory` 在 `gpu_worker.py:744` 会在显存上跑一次 `profile_run`，测出模型权重、activation 峰值等 non-KV 消耗，再算：

```text
available_kv_cache_memory_bytes =
    requested_memory - profile_result.non_kv_cache_memory - cudagraph_memory_estimate
```

源码见 `gpu_worker.py:763`（显式 `kv_cache_memory_bytes` 时仍会 profile 以编译模型）、`:847-850`，以及 `vllm/v1/worker/utils.py:800-801` 的 `requested_memory = ceil(init_snapshot.total_memory × gpu_memory_utilization)`。与 CPU 不同，GPU 的 `gpu_memory_utilization` 确实按显存总量比例算，且 non-KV 消耗通过真实前向 profile 获得，包含峰值 activation 与 CUDA graph 捕获成本。本机没有可用的 vLLM GPU 环境，以上只作源码阅读与公式说明（`guided`）。

## `cache_dtype`、硬件能力与 FP8 演练

v0.35.0 的 `CacheConfig.cache_dtype` 默认是 `"auto"`（`vllm/config/cache.py:249`），命令行参数是 `--kv-cache-dtype`。`auto` 表示使用模型 dtype（opt-125m 是 FP16）；若显式指定 `float16` / `bfloat16`，必须与模型 dtype 匹配；FP8（`fp8` / `fp8_e4m3` / `fp8_e5m2`）需要硬件能力支持。

CPU 的 `CPUAttentionBackend.supports_kv_cache_dtype`（`cpu_attn.py:68-74`）明确：`None/auto/bfloat16/float16` 始终允许；FP8 需要 AMX tile 或 AVX-512 支持（`torch.cpu._is_amx_tile_supported()` 或 `torch.cpu._is_avx512_supported()`）。本机 i7-7700 只有 AVX2、无 AVX512 与 AMX，所以脚本第 5 节实测：

```text
== 5. kv_cache_dtype：本机 CPU 只支持 2 字节，FP8 为假设演示 ==
CPU_ATTN supports: auto=True float16=True fp8=False
假设 FP8 可用（1 B/elem，未在本机实测）: bytes/token=18432 num_blocks=2119 concurrency=1059.50x kv_tokens=271232
FP16 基线: bytes/token=36864 num_blocks=1059 concurrency=529.50x kv_tokens=135552
```

FP8 那一行是**假设性算术**：若把每 token 字节从 36,864 降到 18,432，同一预算能切出 2119 块，满长度并发翻倍到 1059.50x（约 2 倍）；但本机不支持 FP8，因此这是 `guided` / 未实测结果，不能当作本机可运行配置。实际使用 `--kv-cache-dtype fp8` 时，backend 的能力校验会拒绝不支持的硬件，或需要在支持 FP8 的 GPU/CPU ISA 上实测。

## 故意改错：容量不足和配置越界的真实报错

脚本第 4 节使用真实 vLLM 函数与配置对象触发错误，实测输出节选（脚本为便于阅读截断到 260 字符）：

```text
== 4. 故意改错：真实 vLLM 报错 ==
可用 KV 只有 1 块（4,718,592 B）时仍要求 max_model_len=256 -> ValueError: To serve at least one request with the model's max seq len (256), (0.01 GiB KV cache is needed, which is larger than the available KV cache memory (0.0 GiB). Based on the available memory, the estimated maximum model length is 128. ...
max_model_len=4096 超过 opt-125m 的 2048 -> ValidationError: 1 validation error for ModelConfig Value value, User-specified max_model_len (4096) is greater than the derived max_model_len (max_position_embeddings=2048.0 or model_max_length=None in model's config.json). ...
block_size=0 -> ValidationError: 1 validation error for CacheConfig block_size Input should be greater than 0 [type=greater_than, input_value=0, input_type=int] ...
计算器拦截：预算 < 一个请求所需块数 -> ValueError: not enough KV cache for one request at max_model_len=256: need 2 blocks (9437184 B), but budget 4718592 B only fits 1 blocks (4718592 B)
```

这四条错误覆盖了四类诊断信号：

- **内存不足型**：`To serve at least one request...`，给出了当前 `max_model_len`、KV 需要量、可用量与估算的最大支持长度；应降低 `max_model_len`、减少并发目标或增加内存。
- **模型长度上限型**：`User-specified max_model_len (4096) is greater than the derived ...`，说明 `max_position_embeddings=2048`；除非模型确实支持更长位置（且清楚风险），否则不要调高。
- **配置值非法**：`block_size=0` 被 Pydantic 的 `gt=0` 校验拦截；同类还有负值、非法 `cache_dtype` 等启动前错误，比运行中排错更早暴露。
- **求解器/计算器自检**：本章 `plan_capacity` 的 `ValueError` 给出「需要 2 块、9,437,184 B；预算 4,718,592 B 只够 1 块」，与 vLLM 的 `_check_enough_kv_cache_memory` 语义一致，便于在不启动引擎的情况下做规划。

`max_model_len` 的正式 ValueError 还可以通过 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` 绕过（前提是模型实现支持长位置或能接受风险），但这不是推荐做法；如果位置编码是 RoPE，超过训练长度可能出现 NaN；若是绝对位置编码，可能触发越界。本章脚本没有开启该环境变量，所以展示了默认的拒绝行为。

## `11_capacity_plan.py` 的测试覆盖

配套 pytest 在仓库根目录运行：

```bash
.scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/11_capacity_plan_tests.py
```

实测结果（共享机器，耗时仅作示例）：

```text
14 passed in 11.37s
```

测试覆盖：

- `cdiv` 与 `kv_bytes_per_token` 的正常/非法输入；
- 本机基线 1059 块、529.50x、135,552 tokens 与 135,424 完整请求 tokens；
- `block_size=64` 得 2119 块、529.75x、135,616 tokens，以及 `128 口径 token 容量 /64=2118` 的差异；
- `max_model_len ∈ {200,129,128,512}` 的块数、并发、完整请求 tokens 与槽位利用率；
- 显式预算刚好够 1 条请求 / 少 1 字节 / 要求“不强制容纳请求”时的边界；
- 正负数、零值、非正预算等非法参数；
- 真实 `CacheConfig` 默认 64、`CPUAttentionBackend` 的 128 偏好与 block size 支持；
- 真实 `get_kv_cache_groups` + `get_kv_cache_capacity` 返回 `(135552, 529.5)`；
- `--calc` 子进程入口的参数传递与输出（15 GiB、64 block、256 max length → 2116 块 / 529.00x）。

## 对比与取舍

| 规划/配置选择 | 收益 | 代价/风险 | 建议 |
|---|---|---|---|
| CPU 自动估算（`gpu_memory_utilization`） | 自动随总内存缩放，无需记字节数 | 受进程 RSS 与其他进程波动影响；参数名易误解为 GPU 显存 | 共享机器用较小比例（如 0.4）；需稳定复现时用显式字节 |
| `--kv-cache-memory-bytes` / `VLLM_CPU_KVCACHE_SPACE` | 精确控制 KV 预算，便于容量实验 | 仍需确保不超过节点 `available_memory`，否则报错 | 性能实验/多实例部署优先显式预算 |
| 增大 `block_size`（如 128） | 块表更短，管理开销更低，block 数更少 | 尾部内部碎片更大；小页/大页对齐需满足 backend 支持 | 跟随平台/后端默认；先算 `max_model_len` 与 `block_size` 的余数 |
| 减小 `block_size`（如 64） | 尾部碎片小，可能多切出块 | 块表更宽，管理/调度开销增加；hash 对齐要求更多 | 需要细粒度长尾长度时评估；以字节预算重算，不直接除 token 容量 |
| 缩短 `max_model_len` | 每条请求更少 block，并发更高；更易通过内存检查 | 超过长度的输入被拒或需截断 | 以业务最长实际请求和 P99 为基准设置，而非盲目拉满模型上限 |
| KV dtype FP16/BF16（CPU） | 本机 CPU 唯一可用的 2 字节路径，精度充足 | 每 token 字节是 FP8 假设的 2 倍 | 本机保持 `auto`（即模型 FP16）；FP8 只在支持硬件上评估 |
| KV dtype FP8（GPU/支持 ISA） | 理论减半 KV 字节、约 2 倍 KV 容量 | 需要硬件支持，量化误差影响输出质量 | `guided`：在支持 FP8 的 GPU 上做精度与吞吐基准，不用本机数字宣称 |

一个常见的误区是把 CPU 的 `gpu_memory_utilization` 当成「GPU 显存越大越好」来调高到 0.9。在 CPU 上这会把 15 GiB 中的 13.5 GiB 都划给 worker 预留，导致系统与并行任务争抢内存，反而引发 `Available memory ... less than requested` 或系统 OOM。共享 CPU 环境中，先看 `get_memory_node_info` 的可用内存，再决定预留比例或显式 KV 字节，是更稳妥的做法。

## 踩雷集锦

1. **错误直觉：日志里的 `135,552 tokens` 就是最多 135,552 条并发请求。** → 正确认识：它是 token 槽位总容量；每条 `max_model_len=256` 的请求要 2 个 block，所以并发是 `1059/2=529.50x`；完整请求数是 529，剩余 1 块（128 槽位）。

2. **错误直觉：`CacheConfig().block_size` 是 64，所以本机 vLLM 实际按 64 分块。** → 正确认识：64 只是 `DEFAULT_BLOCK_SIZE`；CPU 平台在用户未显式指定时调用 `update_block_size_for_backend`，传 128 给 `_preferred_block_size_for_backends`，CPU_ATTN 支持 `MultipleOf(32)` 且偏好 128，所以本机生效值是 128。MLA 16 与 DeepSeek-V4 256 又是另外的硬覆盖。

3. **错误直觉：CPU 上的 `--gpu-memory-utilization` 没有意义。** → 正确认识：它在 CPU 上控制 `requested_cpu_memory = ceil(total_memory × fraction)`，即宿主 RAM 的预留比例；只有 `kv_cache_memory_bytes` / `VLLM_CPU_KVCACHE_SPACE` 是显式 KV 预算。参数名是历史遗留，不代表 CPU 上无效。

4. **错误直觉：日志显示 4.66 GiB，那么直接 `4.66 GiB / 4.5 MiB` 就是准确块数；`1.35 GiB` 溢出也不会影响结果。** → 正确认识：显示值经过 `round(2)`，真实流程用精确字节做 `ceil`/`floor`；用两位小数重算可能得到不同块数（例如 `--calc --total-gib 15` 得 2116 块，而不是本机的 1059 块的 128 口径或 2119 的 64 口径）。做规划前应拿精确字节或把显示误差当作区间。

5. **错误直觉：`max_model_len` 只是一个软限制，设大一点没关系；内存不够会自动缩短请求。** → 正确认识：`max_model_len` 同时受模型位置上限与 `_check_enough_kv_cache_memory` 约束，超过 `max_position_embeddings` 直接 ValidationError；内存不足以容纳一条 max-length 请求时启动报 `To serve at least one request...`，不会默默按更短长度运行，除非显式启用 auto-fit（`max_model_len=-1`）。

6. **错误直觉：换 `block_size=64` 后，KV 容量一定还是 135,552 tokens、并发一定还是 529.50x。** → 正确认识：按固定 token 容量反推是 2118 块、529.50x；按同一字节预算重新切块是 2119 块、529.75x、135,616 tokens，因为原 128 口径的余量足够多切一个 64-token 块；实际初始化走字节预算路径。

## 进阶：再往深一层

### Auto-fit `max_model_len` 与二分搜索

当用户把 `max_model_len` 设为 `-1`（或在某些配置下自动适配）时，初始化没有固定长度可用，`_auto_fit_max_model_len`（`kv_cache_planning.py:1146`）会在可用内存与模型上限之间做二分搜索：每个候选长度需要计算各 group 的每请求块数、页大小和总和，再检查是否 ≤ 可用内存。它还会处理 hybrid group（每请求块数是各 group 块数之和）、host pool 与 device pool 分开限制（`get_max_concurrency_for_kv_cache_config`，`kv_cache_utils.py:1146`），并在 CUDA graph/warmup 之后重新拟合，避免实际捕获 graph 后可用显存变化导致的 OOM。GPU 路径下 auto-fit 结果还要同步给已启动的 worker（`core.py:359-364`）。

### `kv_tokens` 是抽象容量，不是整数请求槽位

v0.35.0 的 `CacheConfig.kv_cache_size_tokens` 文档明确说它用于展示「group-aware KV cache capacity tokens」，`get_kv_cache_capacity` 返回 `int(max_concurrency × max_model_len)`。对于 hybrid 模型，一条请求会从多个 group 各占块，`num_blocks` 是共享池块数，不能直接用 `num_blocks × block_size` 得到「每 token 容量」；`get_max_concurrency_for_kv_cache_config` 要按各 group 的 `max_allocated_blocks_per_request` 求和再用 `min` 计算并发，`get_kv_cache_capacity` 用浮点并发乘 `max_model_len` 得出展示用 token 容量（见 `kv_cache_utils.py:1146-1199` 的 docstring 与实现）。本章的简单模型只有一个 group，所以公式退化为 `num_blocks / blocks_per_request`，但读日志时不能把这个特例直接套到 hybrid 模型上。

### 显式预算与 profile run 的边界

GPU 上即使设置了 `kv_cache_memory_bytes`，`GPUWorker.determine_available_memory`（`gpu_worker.py:759-765`）仍会在内部做一次 `profile_run`：因为需要编译模型、确定 max_num_batched_tokens 与捕获前所需的工作区；只是不再用 profile 结果决定 KV 大小。CPU 上显式预算会跳过自动扣减 RSS 的逻辑，只在 `explicit_kv_cache_size > available_memory` 时报错，不检查「当前进程 RSS 叠加后是否超出总内存」之外的预留余量。两者在显式预算语义上不同，跨平台迁移时要以源码为准。

### 容量、吞吐与延迟不是同一个旋钮

提高 `gpu_memory_utilization` 或 KV 预算会增加可并发请求数，但并发上限还受 `max_num_seqs`、`max_num_batched_tokens`、调度器的 token budget 与模型前向/显存带宽限制。把 `max_model_len` 减半会让并发翻倍，但如果请求平均长度很短、只是偶尔有长请求，实际收益可能不如优化调度或前缀缓存。容量规划解决的是「不 OOM、能容纳目标并发」，调度与性能优化见 Ch 12–17 与 Ch 27–28。

## 动手练习

1. 运行完整脚本，记录第 2 节的 `requested / consumed / kv_budget / bytes_per_block / num_blocks / max_concurrency / kv_tokens`，并解释 `full_request_tokens` 与 `kv_tokens` 的差值来源。

   ```bash
   .scratch/vllm-env/bin/python ml/vllm/code/11_capacity_plan.py
   ```

2. 运行 `--calc` 命令，把 `--block-size` 从 128 改为 64，比较 `num_blocks`、`concurrency` 与 `kv_tokens`；再改为 32，观察尾部余量与块数的变化。

   ```bash
   .scratch/vllm-env/bin/python ml/vllm/code/11_capacity_plan.py --calc --total-gib 15 --util 0.4 --consumed-gib 1.35 --block-size 32 --max-model-len 256
   ```

3. 用 `--calc --max-model-len 129` 与 `--max-model-len 200` 计算 `slot_util`，解释为什么 `kv_tokens` 与 `full_request_tokens` 不相等；把 `--max-model-len` 改成 256 后验证 200 时的 100-token 差异消失，但仍需解释 `kv_tokens=135,552` 与 `full_request_tokens=135,424` 之间 128 个槽位的来源。

4. 在单元测试中构造 `total_bytes = 100 GiB`、`utilization=0.5`、`consumed=0`、`bytes_per_token=36_864`、`block_size=128`、`max_model_len=1024` 的算例，手算 block 数、每请求块数与并发，再与 `plan_capacity` 输出比对。

5. 故意把 `11_capacity_plan.py` 中的 `num_blocks = budget // bytes_per_block` 改成 `round(budget / bytes_per_block)`，运行脚本观察基线断言与实际 `--calc` 输出如何变化，再改回 `//` 并解释为什么物理分配必须向下取整。

6. 运行 pytest，并尝试新增一个 `max_model_len=1` 的用例，验证 `blocks_per_request=1`、并发为 `1059.0x`、`kv_tokens=1059`，以及 `slot_util=0.78%`（`1/128`）的含义。

   ```bash
   .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/11_capacity_plan_tests.py
   ```

7. 阅读 `vllm/v1/worker/cpu_worker.py:185-255`：假设同机有另一个进程占用 2 GiB，写出在 `util=0.4` 时 `requested_memory_for_kv` 会减少多少、会走哪条 `if` 分支、报错文本怎么提示。

## 本章重点整理

- 容量推导链：`requested = ceil(total × util)` → `kv_budget = requested - consumed` → `num_blocks = floor(kv_budget / group_page_size)` → `blocks_per_request = cdiv(max_model_len, block_size)` → `max_concurrency = num_blocks / blocks_per_request` → `kv_tokens = int(max_concurrency × max_model_len)`。
- 本机 opt-125m：12 层、12 KV 头、head_dim 64、FP16 → 36,864 B/token；生效 `block_size=128` → 单层页 393,216 B，12 层组页 4,718,592 B；1059 块，2 块/请求，529.50x，135,552 tokens。
- 日志里的 135,552 是 `int(concurrency × max_model_len)` 的展示容量；完整 256-token 请求数是 `floor(1059/2)=529`，完整请求 tokens 是 135,424。
- `CacheConfig.DEFAULT_BLOCK_SIZE=64` 是配置默认；CPU 平台在未显式指定时按 backend 偏好解析为 128（CPU_ATTN 支持 `MultipleOf(32)`）；MLA 16、DeepSeek-V4 256 是平台硬覆盖。
- `--gpu-memory-utilization` 在 CPU 上控制宿主节点内存的预留比例；CPU 自动估算 KV = `requested_cpu_memory - RSS`；显式 `--kv-cache-memory-bytes` / `VLLM_CPU_KVCACHE_SPACE` 绕过该自动扣减。
- GPU 路径按 profile 测 non-KV 消耗并扣除 CUDA graph 估算，公式见 `gpu_worker.py:744-850` 与 `worker/utils.py:792-801`（`guided`，本机未实测）。
- `max_model_len` 受模型 `max_position_embeddings` 与 KV 检查双约束；放不下时报 `To serve at least one request...` 并估算最大长度；非法值（如 `block_size=0`）由 Pydantic/配置校验拦截。
- `cache_dtype="auto"` 使用模型 dtype（opt-125m FP16）；CPU_ATTN 的 FP8 需要 AMX 或 AVX512，本机 `supports_kv_cache_dtype("fp8")` 为 False；FP8 容量翻倍只是假设演练（`guided`）。
- Block 大小变化会改变块数与尾部碎片：按固定 token 容量反推与按同一字节预算重新取整会产生不同结果（如 64 块的 2118 vs 2119），规划应以精确字节预算为准。
- 容量规划不是单一数字：要看平均/尾部长度的块占用、槽位利用率 `max_model_len / (blocks_per_request × block_size)`、以及 `max_num_seqs`/token budget 等其他并发上限。

## 自我检核

- [ ] 能不看脚本，从 15.02 GiB、0.4、1.35 GiB、36,864 B/token、block_size=128 一步步算出 1059 块、529.50x、135,552 tokens，并指出每一步向上或向下取整的理由。
- [ ] 能解释 135,552 与 135,424 两个数字分别对应什么口径，剩余 128 个 token 槽位从哪里来。
- [ ] 能说明为什么 `CacheConfig().block_size` 是 64 而本机实际使用 128，并指出 MLA 16 与 DeepSeek-V4 256 的覆盖来源。
- [ ] 能说出 CPU 上 `gpu_memory_utilization` 与 `kv_cache_memory_bytes`/`VLLM_CPU_KVCACHE_SPACE` 的分工，以及自动估算报错的两个主要分支。
- [ ] 能复述 GPU 的 `available_kv_cache_memory = requested - non_kv - cudagraph` 公式，并说明本机为何只标 `guided`。
- [ ] 给定 `max_model_len=200` 与 `block_size=128`，能算出 `blocks_per_request=2`、`slot_util=78.125%`、`kv_tokens=105900` 与 `full_request_tokens=105800` 的差异。
- [ ] 能解释为什么换 `block_size=64` 后，按字节预算得 2119 块（529.75x），而按固定 token 容量反推得 2118 块（529.50x）。
- [ ] 能指出 `max_model_len=4096` 在 opt-125m 上失败的真实原因，以及该限制与 KV 容量不足是两类不同错误。
- [ ] 能说明本机 CPU 上 `cache_dtype="auto"` 的含义，以及 FP8 演练为何不能当成本机可用配置。
- [ ] 能列出至少三种 KV 容量/OOM 诊断信号（日志字段、异常文本、`--calc` 结果），并给出对应的排查动作。

## 延伸阅读

- **[vLLM v0.35.0 文档：Conserving Memory](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/configuration/conserving_memory.md)**：读哪里——`gpu_memory_utilization`、`max_model_len`、`max_num_seqs`、`kv_cache_memory_bytes` 等内存相关参数的说明与权衡；能学到什么——官方视角下的内存节省手段及其副作用；前提——先读本章的容量公式与 CPU/GPU 差异，再把文档里的参数对回源码。
- **[vLLM v0.35.0 文档：CPU 安装与运行](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/installation/cpu.md)**：读哪里——CPU wheel、`LD_PRELOAD`/OpenMP、`VLLM_CPU_KVCACHE_SPACE` 与 CPU backend 注意事项；能学到什么——本机 CPU 环境下为什么需要这些启动前置与内存参数；前提——已按 Ch 00 配好环境，能运行纯 Python/CPU 脚本。
- **[vLLM V1 Alpha 发布博客](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)**：读哪里——V1 重写动机、统一 KV cache manager 与调度/内存管理的设计方向；能学到什么——为什么容量初始化与 KV manager 在 V1 中被统一到 `EngineCore._initialize_kv_caches` 一条链路；前提——了解 Ch 04 的 V1 架构图，无需 GPU。
- **[PagedAttention 原始论文（arXiv:2309.06180）](https://arxiv.org/abs/2309.06180)**：读哪里——论文中对内存浪费、block 分配与并发容量的分析；能学到什么——KV 容量公式与分页管理为何能提升并发，以及论文里的实验设定与当前代码的差别；前提——先读 Ch 02 的 KV 账本和本章的 block 推导，论文中的 kernel 细节作为历史背景。
- **[vLLM v0.35.0 源码：CPU worker 内存探测](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/cpu_worker.py)**：读哪里——`CPUWorker.determine_available_memory`（约 `:185-255`）与初始化流程；能学到什么——自动/显式 KV 预算的真实分支与报错原文；前提——能读 Python 与 `psutil`/NUMA 基本概念，对照本章脚本的真实输出。
- **[vLLM v0.35.0 源码：GPU worker 内存探测](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu_worker.py)**：读哪里——`GPUWorker.determine_available_memory`（约 `:744-860`）与 profile run 的调用；能学到什么——GPU 侧 non-KV 消耗与 CUDA graph 估算如何扣除；前提——本机 GTX 1050 不支持 vLLM 0.35.0，本节为 `guided` 源码阅读，需在支持 CC ≥ 7.5 的 GPU 上实践。

→ [练习 B — mini-vLLM 的 BlockManager 与分页 attention](./practice-b-mini-vllm-block-manager.md)
