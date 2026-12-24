# Ch 03 — 从 HF generate 到 vLLM：问题与解法

> **目标**：理解为什么「把 batch 调大、调用一次 `generate`」不适合在线推理；分清静态批处理（static batching）、连续批处理（continuous batching）和分页注意力（PagedAttention）各自解决什么问题；用可复现模拟比较连续预分配与分页的显存利用率；知道 vLLM 论文、V1 重写与 V0 弃用的历史位置。
>
> **环境**：vLLM 0.35.0（V1 引擎），Python 3.14.4，Linux x86_64（i7-7700，AVX2，15 GiB RAM）。本章模拟脚本是纯 Python，不启动 vLLM 引擎、不需要 GPU；涉及 vLLM 行为处给 v0.35.0 源码行号或官方文档链接。GPU 专属的 kernel 性能不在这里实测。

## 为什么需要这个？

在 notebook 里，用 Hugging Face `transformers` 的 `model.generate(prompts, ...)` 跑几条 prompt 完全够用：输入一个矩形 batch，等它把所有序列生成完，再一次性拿结果。这个用法在离线评测里没有问题；它和「在线推理服务」的约束不同：

- 请求随时到达、长度差异大，不能等凑齐一个固定 batch 再开始；
- 一条请求可能在 8 步后结束，另一条要跑 200 步；先结束的请求不能释放槽位、新请求也不能插进来，就会产生长尾空闲；
- prompt 要 padding 到同一长度，decode 也要一起推进到最长输出，padding 槽位照样占显存、照样参与计算；
- KV cache 的大小随序列长度与并发线性增长。如果按最大长度连续预留，预留空间远大于实际使用；如果按实际长度动态扩展，又面临重分配、拷贝和外部碎片。

vLLM 的两项核心设计正是针对这些结构性问题：**连续批处理**把调度粒度从「一个 batch」降到「一次解码迭代」，让完成的请求立刻离开、新请求立刻补位；**PagedAttention** 把 KV cache 切成固定大小的 block，用块表（block table）把逻辑序列映射到不连续的物理块，从而减少预留浪费、限制内部碎片，并支持共享。Ch 04 会给出 V1 的完整架构；本章先回答「为什么需要它」。

## 先建立直觉

先看静态批处理的时间线。四条请求在同一 batch 里，输出长度分别是 4、8、32、6 步：

```text
静态批处理：batch 的成员和结束时间绑死
step   0    4    8         24        32
A      ████
B      ████████
C      ████████████████████████████████
D      ██████
       |<--------- batch 必须一起跑到 32 步 --------->|
       A/B/D 结束后槽位与 KV 仍被占用，新请求只能等下一批
```

连续批处理把时钟切成一个个解码迭代（iteration）。每一步只决定「这一小步给哪些请求多少 token」，完成者立即退出，等待者只要 token 预算与 KV 块够就可以进入：

```text
连续批处理：每一步重新组成运行集合
step   0    1    2    3    4    5   ...  32
A      ████
B      ████████
C      ██████████ ... 完成于 32
D      ██████
E           ███████     ← 请求 E 在 step 2 补位
F                ██████ ← 请求 F 在 A/D 完成后进入
```

再看显存分配。把 KV cache 想象成一排固定大小的客栈房间，每个房间正好放若干 token 的 KV：

```text
连续预分配（按 max_model_len=256 给每位客人留房）
[ A: 256 格 ][ B: 256 格 ][ C: 256 格 ][ D: 256 格 ]
  实际只住 20 格  实际只住 30 格 ... 大量空格不能给别的客人用

分页按需分配（模拟取 block_size=16 以放大碎片差异）
物理块池：[A0][B0][C0][A1][D0][B1][E0][D1][F0][...]
逻辑序列：A -> block table [A0, A1]；B -> [B0, B1]；...
  需要多少块才拿多少块；结束时按块归还；块不必连续
```

操作系统里，进程看到连续的虚拟地址空间，物理内存被切成页帧，由页表（page table）映射；进程只有最后一页可能没用满，不会因为要申请 1 MB 就预定一整段物理内存。PagedAttention 把同样的思路搬到了 KV cache。但两者并不完全相同，后面会专门列类比的边界。

## 静态批处理的浪费：padding、长尾与固定成员

先讨论离线 `generate` 式用法背后的调度模型：一个 batch 的请求同时进入、同时推进、同时退出。

### 输入 padding

在 Ch 02 已经算过一组数字：prompt 长度 `[8, 12, 20, 6]` 要左填充到最长 20，才能组成一个矩形 batch；四条请求的 prompt 槽位是 `4 × 20 = 80`，有用的是 `8 + 12 + 20 + 6 = 46`，仅 prompt 阶段就浪费了 `(80-46)/80 = 42.5%` 的槽位。因为算力按矩形张量执行，padding 位置也要走一遍前向（即使 attention mask 把它屏蔽）。

### 解码长尾

同样的四条请求分别生成 `[4, 8, 32, 6]` 个输出 token。静态 batch 要一起跑到第 32 个输出步：

```text
decode 槽位-步数 = 4 × 32 = 128
有用输出 token-步数 = 4 + 8 + 32 + 6 = 50
浪费 = (128 - 50) / 128 = 60.9%
```

如果在 prompt 与 decode 两个阶段合并计算，脚本给出 `total_waste=53.8%`（prompt 槽位 80 中 46 有用，decode 槽位 128 中 50 有用，总预留 208、总有用 96）。数字随长度分布变化，但结论稳定：**batch 内请求的尾部差异越大，静态批处理的空闲槽位越多**。

### 为什么 HF `generate` 会把问题放大

`transformers` 的 `generate` 是为离线生成设计的 API：调用方一次传入一组 prompt，函数内部循环直到所有序列遇到 EOS 或达到 `max_new_tokens`。不同版本对 KV cache 的实现细节（例如 `DynamicCache` 如何增长、是否预分配）可能不同，**不要把本节模拟的具体分配器当成 HF 内部实现**；但服务场景里有三个结构性事实：

1. 一次 `generate` 调用就是一个静态 batch 的生命周期；新请求不能插进正在解码的 batch，已完成请求只在逻辑上被 mask，batch 槽位仍占着；
2. 同时推进的请求需要 padding 到一致形状，`attention_mask` 能让 padding 不参与注意力，却不能让它不占显存、不占计算槽位；
3. 如果你在 `generate` 之外自己写服务循环，为了管理 KV cache，常见朴素做法是给每条请求按 `max_model_len` 预留连续空间；这就引入 Ch 02 算过的「8 个 token 占 256 格、浪费 96.9%」。

所以「离线 `generate` 慢」不全是 Python 循环的锅：即使把 Python 开销消掉，只要调度粒度仍是整个 batch、KV 仍按最大长度预留，显存利用率和队列周转就受限。反过来，`generate` 在离线批量评测里依然是好工具：请求同批到达、结果一次消费，连续调度能带来的收益相对小。

## 连续批处理：把调度粒度降到一次解码迭代

历史脉络值得记住。早期 Transformer 生成服务通常以请求为调度单位：一个 batch 里的请求一起 prefill、一起 decode，直到最慢的请求结束。2022 年 OSDI 的 Orca 系统提出按迭代（iteration-level）调度的思路，让生成模型在解码过程中动态加入/移除请求；2023 年 SOSP 的 vLLM 论文把 PagedAttention 与连续批处理结合，进一步解决 KV 显存管理问题。Ch 04 会看到 vLLM V1 如何把这种思路工程化。

连续批处理的核心动作可以写成：

```text
每一步：
1. 已完成的请求移出运行集合，释放它的 KV 块；
2. 从等待队列按策略（FCFS/优先级等）挑选请求，考虑 token 预算与 KV 块是否足够；
3. 给运行中的请求分配本步要计算的 token 数；
4. 把本步的请求拼成一个（可能混合 prefill 与 decode 的）batch 前向；
5. 采样新 token，更新请求状态，回到第 1 步。
```

vLLM V1 的调度器把「prefill 阶段」和「decode 阶段」的硬边界取消了。`vllm/v1/core/sched/scheduler.py:735` 的 `schedule()` 上方注释写得很直接（节选 `:737-746`）：

```python
# vllm/v1/core/sched/scheduler.py:737-738
# NOTE(woosuk) on the scheduling algorithm:
# There's no "decoding phase" nor "prefill phase" in the scheduler.
```

注释接着解释：每个请求维护 `num_computed_tokens` 与 `num_tokens_with_spec`（等于 prompt token 数、已生成输出 token 数与投机 token 数之和）；每一步调度器尝试给请求分配 token，让 `num_computed_tokens` 追上 `num_tokens_with_spec`。这种统一描述覆盖 chunked prefill、prefix caching、speculative decoding 以及未来的 jump decoding（`scheduler.py:739-746`）。

对应的 V1 用户指南也说明：统一调度器把 prompt token 和 output token 一视同仁，用「每条请求本步分到多少 token」的字典动态分配固定的 token 预算，因此 chunked prefill、prefix caching、speculative decoding 不需要两套阶段逻辑（`docs/usage/v1_guide.md:72-77`）。调度器的两个预算入口在 `scheduler.py:761-764`：`token_budget = self.max_num_scheduled_tokens` 与 `input_budget = self.scheduler_config.max_num_batched_tokens`。前者管本步总计算量，后者限制输入侧预算；后续 Ch 13 会逐行追踪它们怎么花。

连续批处理带来的收益，在脚本模拟里可以直观看到：同一个 workload、同一个 1024-token KV 池，连续预分配只能同时跑 4 条请求（每条占 256 个 slot），而按 block 分页在 `block_size=16`（模拟取值；本机 CPU 实际生效值是 Ch 02 的 128）时可以同时跑 14 条，`makespan` 从 86 步降到 52 步；资源-时间利用率从 12.34% 升到 80.78%。这里 `makespan` 是模拟步数，不是真实延迟；真实系统的收益取决于请求长度分布、调度策略、prefill/decode 混合比例与硬件。

连续批处理不是没有代价：

- **prefill 与 decode 混合会互相干扰**：长 prefill 占用本步 token 预算和计算，正在 decode 的请求可能等待更久，导致 TPOT 抖动；这就是 chunked prefill 与预算控制要解决的问题（Ch 12）。
- **调度与元数据更复杂**：每一步都要重新分配 token、检查 KV 块、构造输入张量与注意力元数据；V1 的一大目标是降低这部分 CPU 开销（后面 V1 重写会讲）。
- **公平性与抢占**：KV 块不足时，调度器可能要抢占运行中的请求（preemption），把块让给更紧急或更能推进的请求；恢复策略（重算或换出）会影响延迟，见 Ch 14。
- **单请求延迟与吞吐的权衡**：连续批处理优化的是整体资源利用率与吞吐，不保证每条请求的 e2e 延迟都变低；如果系统已经空闲，batch 里多塞请求反而可能让单条请求变慢。

## PagedAttention：把 KV cache 变成 OS 风格的分页内存

### 逻辑块、物理块与块表

一条请求的 KV 序列在逻辑上是连续的：token 0、1、2、…。PagedAttention 不要求它们在物理显存中连续，而是：

- 把逻辑序列按 `block_size` 切成逻辑块（logical block）：例如 20 个 token、`block_size=16`，需要逻辑块 0（token 0..15）和逻辑块 1（token 16..19）；
- 物理显存池被切成同样大小的物理块（physical block），每个块有一个整数 id；
- 每条请求维护一张块表（block table）：`逻辑块 i -> 物理块 id`；
- 分配时从自由块池取块，写入时用 `slot_mapping` 计算每个 token 在物理块内的槽位；注意力读取时按块表把各物理块里的 K/V gather 出来。

对 Ch 02 的 opt-125m 配置，`block_size=16` 时一个物理块存 16 个 token 的 KV：`16 × 36,864 B = 589,824 B = 576 KiB`（跨 12 层）；`block_size=128` 时是 `4.50 MiB`。块越小，最后一页内部碎片越小，但块表条目数、分配元数据和 attention kernel 的间接寻址开销越大。这是 Ch 06、Ch 07 会展开的核心权衡，也是工程上 block size 常取 16/32/64/128 而不取 1 的原因。

### OS 分页类比：哪些地方像，哪些地方不像

| 操作系统分页 | vLLM PagedAttention | 相似点与边界 |
|---|---|---|
| 虚拟页（virtual page） | 请求的逻辑 KV 块 | 都按固定大小切分，逻辑连续 |
| 物理页帧（physical frame） | KV 块池中的物理块 | 都从共享池分配，不要求连续 |
| 页表（page table） | 每条请求的块表（block table） | 都负责逻辑→物理映射 |
| 缺页/换出（page fault / swap） | 抢占重算或 KV offload（Ch 14、Ch 30） | vLLM 没有硬件 MMU 自动缺页；由调度器显式决策 |
| 写时复制（copy-on-write） | 共享前缀/束搜索的块共享 | 通过引用计数与复制实现；见 Ch 07、Ch 08 |
| 最后一页内部碎片 | 最后一个未填满的 KV block | 都存在；block 越大内部碎片越大 |

类比的边界要讲清楚：GPU/CPU 没有给 KV cache 提供真正的虚拟内存页表硬件，注意力 kernel 必须显式读取块表并做地址计算；「缺页」不会自动发生，而是由调度器和 KV 管理器提前决定是抢占、重算还是换出。因此 PagedAttention 的收益不仅来自省显存，也来自**让不连续的 KV 块能被 attention backend 正确寻址**。vLLM 0.35.0 中这套寻址信息通过注意力元数据传递：CPU backend 的元数据里有 `block_table_tensor` 和 `slot_mapping`（`vllm/v1/attention/backends/cpu_attn.py:218-219`），Ch 09 会看其他 backend。

### vLLM 里的分页实体

vLLM V1 把管理逻辑拆成几层：

- **`BlockPool`**（`vllm/v1/core/block_pool.py:107`）管理所有物理块：`free_block_queue` 按淘汰顺序保存空闲/可驱逐块，`cached_block_hash_to_block` 支持按前缀 hash 命中缓存块（prefix caching 的基础）。`get_new_blocks()`（`vllm/v1/core/block_pool.py:681`）从自由队列取块，块不够时抛 `ValueError: Cannot get N free blocks from the pool`；`free_blocks()`（`vllm/v1/core/block_pool.py:812`）按引用计数归还块，未缓存块走 LIFO 以改善局部性，缓存块走 FIFO 以近似 LRU。
- **`KVCacheManager`**（`vllm/v1/core/kv_cache_manager.py`）把「请求需要多少新 token」翻译成「需要哪些块、有没有前缀命中」；`allocate_slots()`（`vllm/v1/core/kv_cache_manager.py:428`）是请求追加 token 时申请槽位的入口，`free()`（`vllm/v1/core/kv_cache_manager.py:693`）释放请求的块。
- **调度器**在 `schedule()` 里决定本步哪些请求要 token，并调用 KV 管理器分配/释放；**ModelRunner** 用这些映射构造 `input_ids`、`positions`、`slot_mapping`、`block_table`，再交给注意力 backend 读写物理 KV。

这套拆分的直接结果是：一条请求的 KV 块可以在物理池里任意分散，只在块表里保持顺序；请求结束时按块归还，不需要移动其他请求的 KV；多个请求共享同一前缀块时，可用引用计数避免重复存储。最后一点由 Ch 08 的前缀缓存展开。

### 一个模拟：连续预分配 vs 分页

`ml/vllm/code/03_batching_and_paging.py` 用一个离散时间模拟对比两种分配策略。先明确模型假设，避免把模拟数字当实测：

- 总 KV 容量 `capacity_tokens=1024`（相当于 64 个 16-token block），`max_model_len=256`；
- 20 条合成请求，每 5 个 step 成批到达 4 条，prompt/output 长度在 4..48 之间，具体 trace 见脚本；
- 每条请求在准入 step 做一次 prefill（占 `prompt_len` 个 KV slot，产出第 1 个输出 token），之后每 step 生成 1 个 token，并追加前一个 token 的 1 个 KV slot；生成满 `output_len` 后在 step 末释放；
- **contiguous 模式**：准入时一次性预留 `max_model_len=256` 个 slot，完成即释放；容量只允许同时 4 条；
- **paged 模式**：按 `ceil(kv_len/block_size)` 从共享池分配 block，跨块边界时追加，完成即归还；
- 利用率定义为 `sum(useful KV tokens over steps) / sum(reserved slots over steps)`，即资源-时间加权利用率；`makespan` 是所有请求完成所需的模拟步数。

运行命令与真实输出（2026-12-24，本机；纯 Python）：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/03_batching_and_paging.py
```

```text
-- 静态 batching 的 padding / 长尾浪费（合成 4 请求） --
prompts: [8, 12, 20, 6] outputs: [4, 8, 32, 6]
max_prompt=20 max_output=32 prompt_slots=46/80 decode_slots=50/128 total_waste=53.8%

-- 同一 workload：连续预分配 vs 分页（capacity=1024, max_model_len=256） --
mode       | completed makespan peak_conc peak_reserved useful/reserved util  stalls
contiguous | completed=20 makespan= 86 peak_conc= 4 peak_reserved=1024 useful/reserved=10236/82944 util=12.34% stalls=0
[block_size= 16] paged      | completed=20 makespan= 52 peak_conc=14 peak_reserved= 464 useful/reserved=10236/12672 util=80.78% stalls=0
[block_size= 64] paged      | completed=20 makespan= 52 peak_conc=14 peak_reserved= 896 useful/reserved=10236/21440 util=47.74% stalls=0
[block_size=128] paged      | completed=20 makespan= 58 peak_conc= 8 peak_reserved=1024 useful/reserved=10236/41472 util=24.68% stalls=0

paged(block=16) vs contiguous: util 80.78% vs 12.34% (6.55x), makespan 52 vs 86 (1.65x faster in sim)
note: makespan 是模拟步数，不是真实延迟；仅用于说明资源利用率与周转差异。

-- 故意写错配置，看校验报错 --
capacity 不是 block 整数倍: ValueError: capacity_tokens 必须是 block_size 的整数倍
contiguous 容量小于 max_model_len: ValueError: contiguous 模式至少需要 capacity_tokens >= max_model_len，收到 128 < 256
```

怎么读这组数字：

- **contiguous 的利用率 12.34%**：`useful/reserved = 10,236 / 82,944`。每条请求无论实际用 10 还是 60 个 KV slot，都扣掉 256 个；每步最多 4 条并发，资源周转也受限。`peak_reserved=1024` 吃满整个池，但其中大部分是预留空洞。
- **paged(block=16) 的利用率 80.78%**：同样总工作量 `10,236`，预留槽位-步数只有 `12,672`；最后一页最多浪费 15 个 slot，且按需增长让更多请求同时运行（`peak_conc=14`），`makespan` 从 86 降到 52 步。
- **block_size 的影响**：16 → 64 → 128 时，利用率从 80.78% 降到 47.74% 再到 24.68%，`peak_conc` 从 14 降到 8，`makespan` 从 52 增到 58。大 block 让短请求也占很大一块：例如 20-token 的 KV 在 block=128 时占 128 个 slot，浪费 84.4%；同时物理池只有 8 个 128-token block，并发被块数卡死。
- **6.55x 与 1.65x 来自这份合成 trace 和假设**：不能直接当成 vLLM 在任何负载上的加速比。真实系统里 block size 受后端约束（CPU `CPU_ATTN` 要求 32 的倍数，`vllm/v1/attention/backends/cpu_attn.py:64-65`；`CacheConfig.DEFAULT_BLOCK_SIZE=64`，CPU 基线选 128），调度器还会混合 prefill/decode、处理前缀命中与抢占。
- **`stalls=0`**：这份 trace 下 paged 没有因为块不够而卡住运行中的请求；真实负载中池耗尽会触发等待或抢占，Ch 14 会讲。

脚本最后打印的两条 `ValueError` 是故意写错配置的验证：`capacity_tokens=1000` 不能被 16 整除，以及 contiguous 模式容量 128 小于 `max_model_len=256` 时根本无法接纳任何请求。模拟器先做输入校验，避免静默产生错误结论；这也是写性能模型时该有的纪律。

### 为什么不让逻辑块动态变长、占多少给多少

最直接的想法是「按实际长度给连续内存，不够再 realloc」。问题在于：

1. **长度未知**：生成长度由模型决定，开始时不知道会到 64 还是 4K；每次扩容都可能在显存里搬移整段 KV。
2. **外部碎片**：不同长度的连续块被释放后，剩下的空洞可能放不下新请求，即使总空闲字节足够。
3. **无法共享**：两个请求共享 system prompt 时，如果 KV 是连续整段，无法只共享前缀部分再各自分叉；分页后可以共享前缀物理块，再在新块中做写时复制。
4. **注意力寻址**：固定 block 大小让块表宽度可预测，kernel 可以并行读取块内连续数据；长度变化会破坏这种规则布局。

代价是块表和间接寻址：每个 token 多了一次「逻辑位置 → 块表 → 物理块 + 块内偏移」的换算，调度器要维护块的引用计数与空闲队列。这是 Ch 06、Ch 07、Ch 09 的全部主题。

### 两个正交维度：调度策略与内存分配

读到这里容易把「连续批处理」和「分页」当成同一个东西。它们是两个可以独立组合的维度：

- **调度策略**回答「这一迭代让哪些请求跑、各跑多少 token」：静态批处理按 batch 生命周期固定成员；连续批处理按迭代动态进出。
- **内存分配策略**回答「每条请求的 KV 存在哪里、怎么增长和释放」：连续预分配按最大长度留一段连续内存；分页按固定 block 从共享池按需取块。

组合起来看：

| 调度策略 \ KV 分配 | 连续预分配 | 分页按需分配 |
|---|---|---|
| 静态 batch | 朴素离线/教学实现：长尾空等 + 预留浪费 + padding 浪费 | 仍省空间，但完成者占着 batch 槽位，长尾与排队问题还在 |
| 连续 batch | 请求能动态进出，但每条仍预留 `max_model_len`，显存利用率低 | vLLM 的组合：动态进出与按需分页一起发挥作用 |

因此两项技术不能互相替代：只做分页不做连续调度，batch 里的短请求仍要等长请求跑完；只做连续调度不做分页，`max_model_len=256` 的预留空洞仍会让池子只能塞进少量请求。本章的模拟把两者都打开后才得到 80.78% 的利用率；把其中任何一项关掉，结果都会退回对应的低效格子。实际系统还要在这两个维度之上叠加前缀共享、抢占、chunked prefill 等机制，复杂度随之上升，这也是 Ch 04 要先建立全景图的原因。

## V1 重写与 V0 弃用：为什么现在只读一条代码路径

vLLM V0 曾支持大量模型和硬件，但随着新功能各自独立开发，系统复杂度上升、技术债累积，集成新能力越来越难（`docs/usage/v1_guide.md:9-15`）。V1 保留了模型、GPU kernel 和工具等稳定部分，重写核心系统：调度器、KV cache 管理器、worker、采样器和 API server。官方列出的目标包括（`docs/usage/v1_guide.md:17-22`）：

- 简单、模块化、便于改动的代码库；
- 接近零的 CPU 开销；
- 把关键优化纳入统一架构；
- 默认启用优化，减少配置项。

其中和本章最相关的是统一调度器：V1 不再严格区分 prefill 和 decode 阶段，而用「每条请求的 `num_computed_tokens` 追上 `num_tokens_with_spec`」来统一描述 prompt、输出、chunked prefill 和投机 token（`scheduler.py:737-746`、`docs/usage/v1_guide.md:72-77`）。这直接简化了连续批处理的实现：调度器不必维护两套队列和两套预算规则，状态机也更统一。

版本状态必须说清：

- `docs/usage/v1_guide.md:3-7` 顶部公告写着 **V0 已被完全弃用**（We have fully deprecated V0），并指向 [RFC #18571](https://github.com/vllm-project/vllm/issues/18571)；
- RFC #18571 的标题是 `[RFC]: Deprecating vLLM V0`，状态为 closed，正文说明 V1 已经默认运行一段时间并计划从代码库移除 V0 实现；
- 2025-01-27 的 vLLM 官方博客 [vLLM V1: A Major Upgrade to vLLM's Core Architecture](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html) 介绍了 V1 的重写动机与目标；`docs/usage/v1_guide.md:28-29` 也指向这篇博客。

本课钉死 vLLM 0.35.0：读源码时只有 V1 主线，不需要在 V0/V1 两个引擎之间切换；遇到旧博客或旧 issue 里的 V0 行为，只当作历史背景。旧版特性的去留以 `docs/usage/v1_guide.md` 的 Feature Support 表为准，比如 `best_of`、per-request logits processors 等在 V1 中已移除或有新的替代路径（见该文 `Removed Features` 小节）。

## 底层机制：一次 V1 迭代的数据流

把前面的概念串成一次具体的 serve 迭代，就能看清 vLLM 各组件为什么存在：

```text
                  ┌──────────────────────────────────────┐
                  │ Scheduler.schedule()                 │
                  │  选请求、算本步 token 预算、做抢占决策 │
                  └───────────────┬──────────────────────┘
                                  │ SchedulerOutput
                                  ▼
                  ┌──────────────────────────────────────┐
                  │ KVCacheManager / BlockPool           │
                  │  分配新块、查前缀命中、记录块表        │
                  └───────────────┬──────────────────────┘
                                  │ block ids / slot mapping
                                  ▼
                  ┌──────────────────────────────────────┐
                  │ ModelRunner                          │
                  │  拼 input_ids/positions/block_table   │
                  │  调模型前向 + attention backend       │
                  └───────────────┬──────────────────────┘
                                  │ hidden states / logits
                                  ▼
                  ┌──────────────────────────────────────┐
                  │ Sampler                              │
                  │  采样新 token，更新请求状态            │
                  └───────────────┬──────────────────────┘
                                  │ 完成/未完成
                                  ▼
                  释放完成请求的块 → 下一个 iteration
```

细节会在 Ch 04 展开：`vllm/v1/core/sched/scheduler.py:735` 的 `schedule()` 负责第一步；`vllm/v1/core/kv_cache_manager.py:428` 的 `allocate_slots()` 负责块分配；`vllm/v1/attention/backends/cpu_attn.py:218-219` 说明注意力元数据携带块表和槽位映射；`vllm/v1/worker/cpu/standalone_model_runner.py:995-996` 与 `vllm/v1/worker/cpu/standalone_model_runner.py:1172-1173` 分别是前向和采样入口（Ch 01 已看过它们的 `@torch.inference_mode()`）。

一个容易忽略的事实：vLLM 论文与 `docs/design/paged_attention.md` 里描述的 PagedAttention CUDA kernel 是历史实现。当前 v0.35.0 文档开头明确写「这是基于原论文的历史文档，不再描述今天的 vLLM 代码」，并说明 PagedAttention 现在实现在各 attention backend 中，由 KV manager 构造块表（`docs/design/paged_attention.md:3-16`）。因此读源码时，不要把论文里的 kernel 伪代码当成 v0.35.0 的入口；Ch 09 会对照 backend 接口。

## 对比与取舍

| 方案或维度 | 静态批处理 + 连续预分配 | 连续批处理 + 分页分配 | 关键取舍 |
|---|---|---|---|
| 调度粒度 | 一个 batch 生命周期 | 每次解码迭代重新调度 | 连续调度提高利用率，但调度器、元数据、抢占逻辑复杂 |
| KV 分配 | 每条请求预留 `max_model_len` 连续空间 | 固定大小 block 按需分配、块表映射 | 分页减少预留/外部碎片，付出块表与间接寻址开销 |
| 显存利用率 | 本模拟 12.34% | 本模拟 80.78%（block=16） | 取决于长度分布与 block size；不是固定倍率 |
| 长尾请求 | 先完成者占着槽位 | 完成即释放，等待者可补位 | 缩短队列周转，但可能引入混合 prefill/decode 干扰 |
| 前缀共享 | 难（整段连续） | 支持块级共享/引用计数 | 需要 hash、引用计数、写时复制策略（Ch 07/08） |
| 适用场景 | 离线批量评测、简单脚本 | 在线服务、高并发、多租户 | `generate` 仍适合离线；serving 需要连续调度 |
| 引擎版本 | V0 仅历史 | v0.35.0 只保留 V1 | V0 已完全弃用；不要把旧博客当现状 |

两个容易混在一起的「分页」概念也要分开：**PagedAttention 的 block 是 KV cache 的逻辑/物理块，不是 GPU 线程块（thread block）**。`docs/design/paged_attention.md:18-23` 专门提醒了这一点；读源码时看到 `block_size` 先确认它是 KV block 大小还是 CUDA thread block 的维度。

### 三个不要混用的「batch」

| 概念 | 含义 | 在 vLLM 中对应什么 |
|---|---|---|
| request batch | 一批共同提交/共同返回的请求 | 离线 `generate` 的输入列表；线上多次请求的集合 |
| token batch | 一次模型前向处理的 token 集合与总数 | 调度器的 `max_num_batched_tokens` 预算、`num_scheduled_tokens`、ModelRunner 的 `input_ids` |
| decode iteration | 一次「调度 → 前向 → 采样 → 状态更新」循环 | `EngineCore.step()` 的一步；连续批处理的时间粒度 |

静态批处理把「request batch」和「整个生命周期」绑在一起：同一个 request batch 里的请求一起跑很多个 decode iteration。连续批处理只把「token batch」和「哪一步给哪些请求多少 token」绑定；request batch 可以跨多次调用，decode iteration 的成员每步都可以变化。读调度器源码时，看到 `batch` 先确认它指 request batch、token batch 还是 iteration，否则容易把三个概念混成一个。

## 踩雷集锦

1. **错误直觉：连续批处理就是把 batch size 调大。**
   **正确认识**：连续批处理改变的是**调度单位**：每一步重新决定哪些请求进入、哪些退出，完成的请求释放 KV 块，新请求可在任意迭代补位。把固定 batch 从 8 改成 32 仍是静态批处理，长尾浪费和等待问题都在，只是占更多显存。

2. **错误直觉：PagedAttention 只是把显存省下来，计算模型不变。**
   **正确认识**：不连续存储意味着注意力 kernel 必须按块表读取碎片化的 K/V，`block_table` 与 `slot_mapping` 成为注意力元数据的一部分；同时块级引用计数让共享前缀/写时复制成为可能。它的收益同时作用于显存容量、访存和调度，不只是「分配器换实现」。

3. **错误直觉：block size 越小越好，反正只是分页粒度。**
   **正确认识**：block 越小，最后一页内部碎片越小，但块表项、调度检查、元数据和 kernel 间接寻址都增加；后端还会限制支持的粒度。本机 CPU attention 只接受 `MultipleOf(32)`（`vllm/v1/attention/backends/cpu_attn.py:64-65`），`CacheConfig.DEFAULT_BLOCK_SIZE=64`，CPU 基线实际用了 128。模拟也显示 block=16 比 block=128 利用率高，但那是在没有计入元数据/内核效率的简化模型里。

4. **错误直觉：vLLM 论文里的 PagedAttention kernel 就是 v0.35.0 的代码。**
   **正确认识**：`docs/design/paged_attention.md:3-16` 明确标注其为历史文档，原 CUDA kernel 已不存在；当前 PagedAttention 实现散落在各个 attention backend 中，利用调度器 KV manager 生成的块表。读论文用于理解思想，读 backend 源码用于确认真实行为（Ch 09/20）。

5. **错误直觉：v0.35.0 里还能切换 V0 引擎，只是默认 V1。**
   **正确认识**：`docs/usage/v1_guide.md:3-7` 公告 V0 已完全弃用，RFC #18571 标题就是 `[RFC]: Deprecating vLLM V0`。课程以 v0.35.0 为准，讨论 V0 只放在历史背景里，不提供 V0/V1 双引擎配置。

6. **错误直觉：连续批处理一定降低每条请求的延迟。**
   **正确认识**：连续批处理提高资源利用率与总吞吐，但一条请求可能和其他请求共享一步计算、被长 prefill 阻塞、或在 KV 不足时被抢占重算；这些都会增加单请求 TPOT/尾延迟。是否更快取决于负载、调度策略和 SLO 目标。

7. **错误直觉：HF `generate` 慢完全是因为 Python 循环开销大。**
   **正确认识**：Python 开销确实存在，但更关键的是静态 batch 的 padding、长尾等待、无法连续补位与朴素 KV 预留；即使换成 C++ 调度循环，只要调度粒度仍是固定 batch，服务场景的利用率损失依然存在。反过来，离线批量评测用 `generate` 很合适。

## 进阶：再往深一层

- **抢占与恢复**：KV 池耗尽、或高优先级请求需要资源时，调度器要抢占运行中的请求；恢复可以重算已生成 token 的 KV，或把 KV 换出再换回。这是 PagedAttention 的「缺页处理」在 vLLM 中的真实形态，见 Ch 14。
- **chunked prefill**：长 prompt 的 prefill 可以拆成多个 chunk 与 decode 混合调度，控制单步 token 预算，减少长 prefill 对 decode 尾延迟的阻塞。Ch 12 会讲机制，Ch 13 会对应到 V1 调度器源码。
- **前缀缓存与共享**：块表 + 内容 hash 让相同前缀的请求共享物理块；共享块只读，需要修改时做写时复制。Ch 08 会讲 hash 构造、引用计数与命中统计。
- **更深的历史与替代设计**：Orca 的迭代级调度、vLLM 的 PagedAttention、SGLang 的 RadixAttention、TensorRT-LLM 的 in-flight batching，都在不同层面处理连续批处理与 KV 管理；读它们的论文/文档可以对比设计空间，而不是只记 vLLM 一种答案。相关阅读在延伸阅读里。

## 动手练习

1. 运行 `03_batching_and_paging.py`，不改变代码，先复述输出中 `useful/reserved` 和 `peak_conc` 每一列对应模拟里的什么事件；再改变 `TRACE`，让 20 条请求全部在 step 0 到达，观察 `makespan`、`peak_conc` 与利用率怎样变化。为什么利用率可能几乎不变而 `makespan` 变化很大？
2. 把 `block_size` 依次改成 16、32、64、128，记录 paged 的利用率、peak 并发和 makespan；再数一数每种设置下 64 个物理块能支撑多少条短请求（例如每条只用 20 个 KV token），解释大 block 对短请求的浪费。
3. 把 `capacity_tokens` 改成 512，先手算 contiguous 的并发上限，再运行脚本对比。把 `max_model_len` 改成 128 后再跑一次 contiguous，观察利用率变化，并说明「预留因子」如何影响结果。
4. 在模拟器里把 `contiguous` 模式改成「只预留 `prompt_len + output_len` 的精确长度」（假设提前知道输出长度），重新比较利用率。这个实验说明连续分配的理想上界是什么，以及为什么真实系统不知道输出长度时达不到它。
5. 读 `vllm/v1/core/sched/scheduler.py:735-900` 与 `vllm/v1/core/block_pool.py:107-160`、`:681-705`、`:812-855`，各写三句话：`schedule()` 在什么情况下给请求分配 token？`get_new_blocks()` 不够时会怎样？`free_blocks()` 为什么区分 cached/uncached 块？不需要读懂每个字段，先定位主干。
6. 拿一个你熟悉的服务场景（例如 80% 请求 128 token、20% 请求 2K token），手算静态 batch 与连续批处理的槽位/队列差异，列出需要哪些额外指标才能验证你的判断（提示：TTFT、TPOT、queue time、KV 使用率、preemption 次数）。

## 本章重点整理

- 静态批处理的三大浪费：输入 padding（示例 prompt 阶段 42.5%）、decode 长尾（示例 60.9%）、成员固定导致的等待与槽位占用；合并示例总浪费 53.8%。
- 连续批处理把调度粒度降到一次解码迭代：完成请求立刻释放 KV 块、等待请求按预算和块容量补位；V1 调度器不再硬分 prefill/decode 阶段，统一用 `num_computed_tokens` 与 `num_tokens_with_spec` 追赶（`scheduler.py:735-746`、`docs/usage/v1_guide.md:72-77`）。
- PagedAttention 用固定大小 KV block、每条请求的块表和自由块池，把逻辑连续序列映射到物理不连续块；减少预留/外部碎片、支持共享与写时复制，代价是块表和间接寻址。
- OS 分页类比在「固定块、页表、共享、最后一页内部碎片」上成立；边界是 KV cache 没有硬件 MMU，抢占/换出由调度器显式处理，attention kernel 用块表寻址。
- 模拟结果（合成 20 请求、1024-token 池、`max_model_len=256`）：contiguous 利用率 12.34%、makespan 86；paged(block=16) 利用率 80.78%、makespan 52；block=64/128 利用率降到 47.74%/24.68%。这些是模型结果，不是通用加速比。
- vLLM 论文（SOSP 2023）提出 PagedAttention；Orca（OSDI 2022）提供迭代级调度先例；vLLM V1 重写核心系统并于 2025-01-27 发布博客，V0 在 v0.35.0 中已完全弃用（RFC #18571）。本课只读 V1 主线。

## 自我检核

- [ ] 不看笔记，能画出静态批处理与连续批处理的二维时间线，并指出至少两处空闲槽位/等待发生的位置。
- [ ] 能解释为什么输入 padding 和 decode 长尾是两种不同的浪费，并各给出一个计算例子。
- [ ] 能用一句话说清连续批处理的调度单位是什么，为什么它不同于「把 batch size 调大」；能说出它的两个代价。
- [ ] 能画出 OS 分页与 PagedAttention 的对应表，并至少说出一个类比的失效边界（例如没有硬件缺页）。
- [ ] 能解释块表、`slot_mapping`、自由块池、引用计数分别解决什么问题，以及它们如何让 KV 块不连续但注意力仍能正确读取。
- [ ] 能写出模拟里 contiguous 与 paged 的利用率公式，解释为什么 block=16 比 block=128 利用率高，以及为什么不能把 80.78% 当成生产环境的固定收益。
- [ ] 能说出版本事实：本课为什么只读 V1；V0 弃用公告和 RFC 在哪里；论文里的 PagedAttention kernel 与当前源码是什么关系。

## 延伸阅读

- **[Efficient Memory Management for Large Language Model Serving with PagedAttention（arXiv:2309.06180）](https://arxiv.org/abs/2309.06180)**
  - **读哪里**：§2 背景与 KV cache 内存瓶颈、§4 PagedAttention 与块表/写时复制设计、§5 内存管理、§6 实验设置与负载。
  - **能学到什么**：本章「静态批处理浪费 → 分页 + 连续批处理」的论文来源；理解 PagedAttention 为什么同时关注显存利用率、共享与吞吐，而不只是一个分配器。
  - **前提**：读完 Ch 01/02；知道 Q/K/V、prefill/decode、KV cache 公式和基本排队直觉。
- **[Orca: A Distributed Serving System for Transformer-Based Generative Models — OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)**
  - **读哪里**：摘要、引言里关于 request-level batching 与 iteration-level scheduling 的对比，以及系统设计中的 selective batching 小节。
  - **能学到什么**：连续批处理的早期系统来源；理解在 vLLM 之前，生成模型 serving 如何处理动态到达与批处理。
  - **前提**：知道 Transformer 生成是按 token 迭代的；不要求读过分布式系统论文。
- **[vLLM V1: A Major Upgrade to vLLM's Core Architecture（vLLM Blog, 2025-01-27）](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)**
  - **读哪里**：开头的重写动机、V1 架构目标（模块化、低 CPU 开销、统一优化、默认配置）以及与 V0 的行为差异概述。
  - **能学到什么**：V1 为什么重写调度器、KV 管理与 worker；把本章的连续批处理、块管理放到 V1 工程背景里。
  - **前提**：读完 Ch 01/02；知道 prefill/decode 与 KV cache 的基本概念。
- **[vLLM v0.35.0 — V1 User Guide](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/v1_guide.md)**
  - **读哪里**：顶部 V0 弃用公告、`Differences from V0` 中的 Chunked Prefill、`Feature Support` 里的统一调度器说明与 `Removed Features` 小节。
  - **能学到什么**：v0.35.0 的准确版本事实：V0 已弃用、V1 默认启用哪些优化、哪些旧特性被移除，避免照旧博客操作。
  - **前提**：能读英文技术文档；了解 vLLM 的基本使用方式。
- **[RFC #18571: Deprecating vLLM V0](https://github.com/vllm-project/vllm/issues/18571)**
  - **读哪里**：TL;DR 与弃用时间线/原因；看它如何描述 V1 的采用情况与移除 V0 的计划。
  - **能学到什么**：V0 弃用是一次有明确依据的工程决策，而非「换个默认值」；理解为什么学习材料不应再围绕 V0/V1 双路径组织。
  - **前提**：读过 `docs/usage/v1_guide.md` 顶部公告即可。
- **[vLLM v0.35.0 — Paged Attention design note](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/paged_attention.md)**
  - **读哪里**：开头的历史文档 warning、`Block` 与内存布局/共享的直觉小节；不必逐行读 CUDA 线程映射。
  - **能学到什么**：PagedAttention 的历史实现与当前 backend 实现的关系；理解块大小、块表与 KV 读取方式。
  - **前提**：读完本章的分页类比与 `block_size` 讨论；对 CUDA 线程块没有硬性要求。

→ [Ch 04 vLLM V1 全景架构](./04-v1-architecture-map.md)
