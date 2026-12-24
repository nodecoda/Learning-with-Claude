# Ch 09 — PagedAttention 计算与后端接口

> **目标**：理解 PagedAttention 如何把「按逻辑 token 顺序做 attention」翻译成「按 block table 去物理块里取 K/V」；用纯 PyTorch 写出可对拍的分页 attention 参考实现，分清算术公式、metadata 构建与后端执行三层职责，并读清 vLLM 0.35.0 中 `AttentionBackend`、`AttentionMetadata` 与 `AttentionImpl` 的接口边界。

> **环境**：vLLM 0.35.0（V1 引擎，源码 commit `4cc0dd4`）、Python 3.14.4、`torch 2.14.0+cpu`、Linux x86_64。本章脚本 `ml/vllm/code/09_paged_attention_ref.py` 是纯 PyTorch CPU 参考实现，不启动引擎；`09_paged_attention_tests.py` 用 pytest 对拍。历史 CUDA kernel 文档与 GPU backend 只做源码导读，相关执行路径标 `guided`。

## 为什么需要这个？

[Ch 06 — 分页内存模型](./06-paged-memory-model.md) 说明了分页 KV cache 的地址翻译：一条逻辑 token 序列被切成固定大小的逻辑块，每个逻辑块通过 block table 映射到一个物理块；[Ch 08 — 前缀缓存（APC）](./08-prefix-caching.md) 又让不同请求可以共享同一物理块。于是，模型前向拿到的 KV cache 不再是一块「按序列连续排列」的张量，而是一池**物理块编号和逻辑顺序不一致**的内存。

问题随之出现：attention 的数学定义要求第 `i` 个 query 看到位置 `0..i` 的 K/V；但物理内存里，位置 `0..3` 可能在 28 号槽位，位置 `4..7` 可能在 8 号槽位。如果仍然按连续地址做点积，算出来的就不是同一条序列的 attention。

PagedAttention 要解决的正是这层「逻辑语义与物理布局之间的翻译」：

```text
逻辑 token 位置:   0   1   2   3 | 4   5   6   7 | 8   9
逻辑块:          [    block 0    |    block 1    | block 2 ]
block table:             7               2            0
物理 KV 块:           phys 7          phys 2       phys 0
物理槽位:         28 29 30 31 |  8  9 10 11 |  0  1  2  3
```

这里的关键分离是：

- **内存管理**关心块怎么分配、共享、回收（Ch 06–08）。
- **attention 计算**关心按什么顺序把逻辑 token 对应的 K/V 找出来、怎么写进新槽位、怎么用 mask 保证因果性。
- **backend 接口**负责在调度器/模型执行器与具体硬件 kernel 之间传递 block table、slot mapping、序列长度、query 起点等 metadata。

如果只会背「PagedAttention 把 KV cache 分块」，读源码时会卡在三个地方：为什么 `slot_mapping` 只描述写、`block_table` 同时描述读写？为什么 `query_start_loc` 和 `seq_lens` 是分开的？为什么 `vllm/v1/attention/ops/paged_attn.py` 里看不到 attention 计算？本章用一份可运行参考实现把这些问号落到可验证的公式和输出上。

## 先建立直觉

把一次 paged attention 拆成四步：

1. **写入 K/V**：当前批次的每个新 token 有一个位置 `pos`，它落在逻辑块 `pos // block_size` 的块内偏移 `pos % block_size`。用 block table 查出物理块号，得到物理槽位 `slot`，把 K/V 写到 `cache[slot]`。
2. **构造查询元数据**：本批有多少个 query token？每个请求的 query 在 batch 张量里从哪里开始（`query_start_loc`）？每条请求的完整上下文长度是多少（`seq_lens`）？每个请求的 block table 有多宽？
3. **按块读取历史 K/V**：对于每条请求，按逻辑块顺序查 block table，从对应物理块中取出已写入的 token；最后一个逻辑块可能只写了前几个槽位。
4. **做 causal attention**：把逻辑位置转成 mask，确保 query 位置只能看到不大于它的 key 位置。decode 阶段通常只有 1 个 query token，但仍要看完整历史。

用公式表达地址翻译：

```text
logical_block = pos // block_size
block_offset  = pos %  block_size
physical_block = block_table[logical_block]
slot           = physical_block * block_size + block_offset
```

注意两个容易混淆的量：

- **`block_size`** 是每个块容纳的 token 数，本机 CPU 默认解析为 128。
- **物理槽位** 是「块内位置」的一维编号；一个物理块有 `block_size` 个槽位。若物理 KV 张量形状是 `[num_blocks * block_size, num_kv_heads, head_dim]`，槽位就是第一维下标。

### prefill 与 decode 在分页世界里长什么样

假设 `block_size=4`，请求 A 的 10 个 token 分三步到达：

```text
阶段           query 位置     需读取的上下文       写入的 slot
prefill 0..5   [0,1,2,3,4,5]  [0..5]               0..5 对应的 6 个槽位
chunk 6..9     [6,7,8,9]      [0..9]               6..9 对应的 4 个槽位
decode 10      [10]           [0..10]（含刚写入）   10 对应的 1 个槽位
```

分页地址只关心「位置号」，不关心这条序列是在 prefill 还是 decode。区别在于：prefill 的 query 往往有多个 token，要在一个因果矩阵里计算块内与跨块的可见性；decode 的 query 只有 1 个 token，注意力是对整段历史做一次加权和。两种形态共用同一套 `block_table` 与 `slot_mapping` 规则。

### 为什么参考实现要有两条路径

本章代码写了两条等价路径：

- **gather 路径**：按 block table 把整段 K/V 收集成连续的 `[seq_len, kv_heads, head_dim]`，再调用朴素 attention。它最接近数学定义，适合对拍。
- **online 路径**：逐块读取 K/V，在块内计算分数并用 online softmax 累积输出，不物化完整的 K/V。它更接近 kernel 的访存方式。

两条路径都要给出与朴素 attention 一致的数值结果；如果用朴素 attention 本身来「验证」自己，就失去了参考意义。因此测试使用随机非连续物理块、GQA 头数、非整除 `block_size` 和前缀共享等情形进行交叉对拍。

## 纯 PyTorch 参考实现

### 路径约定与运行命令

脚本在仓库根目录运行：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/09_paged_attention_ref.py
```

这个脚本不加载模型、不启动 `LLM` 或 `EngineCore`，所有张量都在 CPU 上随机生成。它依次演示：

1. 正常路径：GQA、`block_size=4`、10 个 token 的 prefill 与 1 个 token 的 decode；
2. 边界路径：`block_size` 不能整除序列长度、最后一块只剩少量有效 token、空 query；
3. 前缀共享：两条请求的 block table 共享同一个物理块，验证另一条序列的 attention 不受共享块影响；
4. 故意改错：短 block table、越界块号、重复物理块、`block_size=0`、query 范围不一致、gather 读到未写槽位等。

### slot mapping：写入地址的唯一公式

`build_slot_mapping` 只做一件事：对每个 token 位置算出物理槽位。源码摘录（节选）：

```python
# ml/vllm/code/09_paged_attention_ref.py:63-86（节选）
def build_slot_mapping(
    positions: Sequence[int],
    block_table: Sequence[int],
    block_size: int,
    num_blocks: int | None = None,
) -> list[int]:
    slots: list[int] = []
    for pos in positions:
        if pos < 0:
            raise ValueError(f"position must be non-negative, got {pos}")
        logical = pos // block_size
        if logical >= len(block_table):
            raise IndexError(
                f"logical block {logical} not mapped: block_table has "
                f"{len(block_table)} entries (token position {pos}, "
                f"block_size={block_size})"
            )
        phys = block_table[logical]
        ...
        slots.append(phys * block_size + pos % block_size)
    return slots
```

中间省略的是 `block_size <= 0` 与物理块越界校验；完整实现不会把非法块号悄悄写进缓存。实际 vLLM 中，`slot_mapping` 由调度器/KV cache manager 在分配块后生成，再由模型执行器传给 backend；本章为了自包含，把翻译过程写成了一个独立函数。

### PagedKVCache：先写槽位，再按逻辑顺序 gather

参考实现把每层（或简化成一组 KV 头）的物理池展平成 `[num_blocks * block_size, num_kv_heads, head_dim]`。物理块可以乱序分配，逻辑顺序由 block table 决定。`gather` 的核心是先把槽位按逻辑 token 顺序展开，再检查未写槽位：

```python
# ml/vllm/code/09_paged_attention_ref.py:175-187（节选）
    def gather(
        self, block_table: Sequence[int], seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        slots = self.slots_for_request(block_table, seq_len)
        k = self.k_cache[slots]
        v = self.v_cache[slots]
        if torch.isnan(k).any() or torch.isnan(v).any():
            bad = int(torch.isnan(k).any(dim=(1, 2)).nonzero()[0].item())
            raise RuntimeError(
                "paged gather read an unwritten slot (NaN); first bad token "
                f"index={bad}, seq_len={seq_len}, block_size={self.block_size}"
            )
        return k, v
```

初始化为 `NaN` 是故意的：最后一个块里超出 `seq_len` 的槽位没有被写入，如果 gather 的范围错了，NaN 会让错误立即暴露，而不是混进 `0` 里给出一个看似正常的输出。`slots_for_request` 用 `arange(block_size)` 展开完整块，再截断到 `seq_len`，因此不会读到最后一个块中未写的尾部。

### 正常路径：GQA、乱序块与 prefill/decode 对拍

脚本设置两个 query 头组（`num_heads=4, num_kv_heads=2`），序列长度 10，`block_size=4`，块表为 `[7, 2, 0]`。实测输出（节选）：

```text
== 1. 正常路径：GQA + 非连续物理块 + prefill/decode ==
block_size=4 seq_len=10 blocks_needed=3
block_table=[7, 2, 0] slots[:6]=[28, 29, 30, 31, 8, 9] slots[-2:]=[0, 1]
未写入槽位保持 NaN: [True, True]
prefill  max|paged-naive|=0.000e+00 max|online-naive|=2.980e-07
decode slot=[2] max|paged-naive|=0.000e+00 max|online-naive|=1.788e-07
```

读法：

- 逻辑块 0 映射到物理块 7，槽位是 `7×4 + 0..3 = 28..31`；逻辑块 1 映射到物理块 2，槽位 8..11；逻辑块 2 只用了前两个槽位 0、1，`2、3` 保持 NaN。
- `slots[:6]` 展示前 6 个 token 的物理槽位，`slots[-2:]` 展示最后两个已写槽位。
- gather 路径与朴素 attention 的最大差为 `0.000e+00`；online 路径因分块顺序和浮点加法次序，出现 `1e-7` 量级误差，这是预期结果。
- GQA 下，每个 KV 头对应 `num_heads / num_kv_heads = 2` 个 query 头。参考实现用 `repeat_interleave(groups, dim=1)` 展开 K/V，或者让 online 路径在块内重复后计算。

### 边界：块大小非整除与空 query

`seq_len=10, block_size=3` 时，最后一块只有 1 个有效 token，块内剩 2 个未写槽位；`seq_len=3, block_size=8` 时，1 个块里只有 3 个有效槽位、5 个未写槽位；`seq_len=8, block_size=4` 时，正好消费完 2 个整块。实测输出：

```text
== 2. 边界：block_size 非整除 / 单块短序列 / 空 query ==
seq_len=10 block_size=3 blocks=4 last_block_valid=1 unused_in_last=2 max_diff=0.000e+00
seq_len=3 block_size=8 blocks=1 last_block_valid=3 unused_in_last=5 max_diff=0.000e+00
seq_len=8 block_size=4 blocks=2 last_block_valid=4 unused_in_last=0 max_diff=0.000e+00
空 query: block_table=[] seq_len=0 -> output shape=(0, 2, 4)
```

空 query 时形状是 `(0, num_heads, head_dim)`，不应访问 KV cache；空序列的 block table 可以是空列表。边界测试的意义在于验证：**块数向上取整，但有效数据只到 `seq_len`**。如果把 `slot_mapping` 按整块长度生成，把尾部 NaN 槽位也写进去，模型输出的某些位置就会变成 NaN；如果 gather 不截断，就会把上一请求或未初始化内容读进来。

### 前缀共享：同一物理块被两个请求复用

两条逻辑序列共享前 4 个 token 的物理块 5，但尾部各自占用不同块：

```text
table_a = [5, 3, 1]    物理块 5 放公共前缀，块 3、1 放 A 的尾部
table_b = [5, 2, 0]    物理块 5 放公共前缀，块 2、0 放 B 的尾部
```

实测输出：

```text
== 3. 前缀共享：两个请求复用同一物理块 ==
table_a=[5, 3, 1] table_b=[5, 2, 0] shared_block=5
max|A-naive|=0.000e+00 max|B-naive|=0.000e+00
物理块占用: 共享=1 + 尾部 A=2 + 尾部 B=2 = 5 块；独立分配需 6 块
```

共享是「只读复用」：请求 A 和 B 的 block table 都可以指向物理块 5，但各自写入新 token 时使用自己的尾部块。反过来，如果共享块被某个请求覆盖写入，前缀缓存和语义就都错了。这也是 Ch 07 的引用计数与 Ch 08 的块哈希必须共同保证的约束。

### 故意改错：真实异常路径

脚本第 4 节使用非法输入触发真实异常，输出节选：

```text
== 4. 故意改错：真实异常 ==
block_table 过短 -> IndexError: logical block 1 not mapped: block_table has 1 entries, but 5 tokens at block_size=4 need 2 blocks
物理块越界 -> IndexError: logical block 1 maps to physical block 99, outside [0, 8)
block_table 重复物理块 -> ValueError: block_table has duplicate physical blocks: [3, 3]
block_size=0 -> ValueError: block_size must be positive, got 0
query_start + q_len != seq_len -> ValueError: query_start (0) + q_len (2) must equal seq_len (3)
write 的 token 数与 positions 不一致 -> ValueError: keys has 2 tokens but positions has 1
gather 读到未写入槽位 -> RuntimeError: paged gather read an unwritten slot (NaN); first bad token index=0, seq_len=1, block_size=4
```

这些错误不是装饰性的断言，而是 paged attention 最常见的三类 bug：

1. **映射表长度与逻辑块数不匹配**：序列变长后忘了分配新块，或者 block table 只包含已分配的宽表。
2. **物理块越界/重复**：块号来自分配器，越界代表分配/回收生命周期有 bug；重复物理块在同一 block table 内会让两个逻辑块指向同一状态，写入互相污染。
3. **写槽位与查询范围不一致**：`slot_mapping` 生成的位置集合与 `query_start`/`seq_len` 不一致，或者 gather 读到了未初始化槽位。

### 用 pytest 锁定行为

除了直接运行演示，脚本配套的 pytest 覆盖参数化矩阵：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/09_paged_attention_tests.py
```

测试覆盖 `seq_len ∈ {1,2,5,10,17}`、`block_size ∈ {1,3,4,8,16}`、GQA 三种头比、`q_len ∈ {1, 全长}`，并将 gather 路径与 online 路径同时对拍朴素 attention；另有未写槽位 NaN、空 query、前缀共享和 7 类错误断言。实测结果（共享机器，耗时仅作示例）：

```text
154 passed in 1.61s
```

把测试数量看作组合覆盖的结果：它不是 154 个互不相关的功能，而是少量不变量（地址翻译、mask、GQA 映射、边界截断）在多种形状下的交叉验证。

## 底层机制：AttentionBackend 与 metadata

参考实现解决的是「数学上应该怎么算」。实际 vLLM 里，同一件事被拆成三个接口层：backend 描述能力和配置，metadata builder 把本批运行状态整理成张量，impl 执行具体 kernel。

### `AttentionBackend`：能力和配置的声明面

`vllm/v1/attention/backend.py:57` 定义抽象基类 `AttentionBackend`。它回答的是：

- 支持哪些 dtype、哪些 KV cache dtype（`supports_kv_cache_dtype`）；
- 支持哪些 block size、偏好什么 block size（`get_supported_kernel_block_sizes`、`get_preferred_block_size`、`supports_block_size`）；
- 支持哪些 KV cache 布局和 head size；
- 能否在 `forward` 内同时更新 KV cache；
- 怎么构造 metadata builder 和 attention impl。

这些类方法在启动阶段参与「配置校验与后端选择」，而不是在每个 token 的 forward 里运行。CPU 平台对 `block_size` 的偏好、`src` 模块中的 dtype 限制，都会先在这里被检查，再进入实际执行。

### `CommonAttentionMetadata`：跨 backend 的公共批次描述

`vllm/v1/attention/backend.py:410` 定义 `CommonAttentionMetadata`，字段包括：

| 字段 | 含义 | 为什么需要 |
|---|---|---|
| `query_start_loc` | 每条请求的 query 在 batch 张量里的起始位置（前缀和） | 把拼接后的 query 切回各请求 |
| `seq_lens` | 每条请求当前完整上下文长度 | 决定读多少 KV、causal mask 边界 |
| `num_reqs` / `num_actual_tokens` | 请求数与实际 token 数 | 处理 padding、warmup 与空批 |
| `max_query_len` / `max_seq_len` | 批次内最大 query/上下文长度 | 分配/校验 kernel 工作区 |
| `block_table_tensor` | 二维块表（可带 padding 宽度） | 把逻辑块映射到物理块 |
| `slot_mapping` | 本批 token 的写入槽位 | 把新 K/V 写入分页池 |
| `causal` | 是否因果，或每个 token 的动态因果标记 | 支持双向 encoder、投机解码等 |

注意 `query_start_loc` 与 `seq_lens` 的区别：前者回答「query 在本批张量里位于哪里」，后者回答「这条请求的历史总长度是多少」。在 decode 阶段，每条请求的 `query_len` 通常为 1，`query_start_loc[i+1] - query_start_loc[i] = 1`，但 `seq_lens[i]` 可能是 256；在 chunked prefill 中，二者都可能大于 1，并且 `seq_lens` 还包含尚未计算的未来 token 上限。

`vllm/v1/attention/backend.py:603` 的 `AttentionMetadataBuilder` 接收公共 metadata，构造每个 backend 专用的 metadata。`build` 在 `:703` 声明。它的输入包含 `common_prefix_len`（兼容旧接口，文档明确标注 deprecated 且传 0）与 `CommonAttentionMetadata`，输出 `M`。这一步通常做的是：把通用张量转换成 kernel 所需的布局、补齐块表宽度、预计算 scheduling metadata、把 `query_start_loc` 等字段放在设备上。

### CPU attention 的 metadata 与 forward

CPU backend 的实现可以直接对照：

- `vllm/v1/attention/backends/cpu_attn.py:48`：`CPUAttentionBackend`；
- `:64-65`：`get_supported_kernel_block_sizes` 返回 `[MultipleOf(32)]`；
- `:118`：`CPUAttentionMetadata`，包含 `query_start_loc`、`seq_lens`、`block_table`、`slot_mapping` 等字段；
- `:139`：`CPUAttentionMetadataBuilder`；
- `:206`：`build`；
- `:352`：`CPUAttentionBackendImpl.forward`；
- `:448`：实际调用 `ops.cpu_attention_with_kv_cache(...)`。

CPU forward 的 `kv_cache` 形状在 docstring 中写明为 `[num_blocks, num_kv_heads, block_size, 2 * head_size]`。与本参考实现不同，CPU backend 把 K 和 V 放在同一个块的最后维上；forward 在调用 kernel 前把 `kv_cache` view 成 `[num_blocks, num_kv_heads, 2 * block_size, head_size]`，再沿 dim=2 用 `chunk(2, ...)` 切成 `key_cache` 与 `value_cache`（`cpu_attn.py:419-424`）。它的布局约束是 `KVCacheLayout.LBHNC`（`cpu_attn.py:81-83`），对应逻辑形状 `[L, B, H, N, C]` 的 stride permutation，块内轴顺序为 `[H, N, C]`（头 → token → content，head-major）；这也解释了为什么本机 Ch 08 探针里看到的是 block 级分配，而 Ch 02 的 block size 默认值必须结合 backend 支持范围一起理解。

### `paged_attn.py` 为什么没有 attention 计算

在 vLLM 0.35.0 中，`vllm/v1/attention/ops/paged_attn.py:15` 的 `PagedAttention` 类只剩两类方法：

- `split_kv_cache`（约 `:17`）：把交错布局的 KV cache view 成 key/value 两份；
- `write_to_paged_cache`（约 `:32`）：调用 `ops.reshape_and_cache` 等写缓存算子。

它不包含 attention 的数学计算。实际计算在各个 attention backend 里，例如 CPU 的 `cpu_attention_with_kv_cache`、Triton 的 `TritonAttentionImpl`、FlashAttention/FlashInfer 的对应实现；GPU 路径在这里只做源码导读，不作为本机执行结果：

```python
# vllm/v1/attention/backends/triton_attn.py（结构导读，非本机运行）
# :63  class TritonAttentionMetadata
# :96  class TritonAttentionMetadataBuilder(AttentionMetadataBuilder[TritonAttentionMetadata])
# :233 build(...)
# :306 class TritonAttentionBackend(AttentionBackend)
# :409 class TritonAttentionImpl(AttentionImpl)
# :596 forward(...)
```

`docs/design/paged_attention.md` 开头有明确的过期警告，原文大意是：该文档基于 PagedAttention 原始论文，描述的是当时的 `csrc/attention/attention_kernels.cu`，该文件已不在当前代码库中；今天的 paged attention 直接在各个 attention backend 中实现，`ops/paged_attn.py` 只提供布局辅助。读这篇历史文档可以学「按块读取 K/V」的设计直觉，但不能把它当成 v0.35.0 的当前调用路径。

### `AttentionImpl.forward` 的输入输出契约

`vllm/v1/attention/backend.py:885` 的 `AttentionImpl` 继承 `AttentionImplBase`，`:912` 声明 `forward`。通用参数包括：

- `query`: `[num_tokens, num_heads, head_size]`
- `key` / `value`: `[num_tokens, num_kv_heads, head_size]`
- `kv_cache`: 由具体 backend 解释的物理池张量
- `attn_metadata`: 当前 backend 的 metadata
- `output`: 写入结果的张量

注意 `forward` 的 `query` 是整个 batch 拼接后的张量，不是一个请求的二维矩阵；`query_start_loc` 和 `seq_lens` 共同告诉 kernel 如何按请求切分。写完输出后，调用方再按 `logits_indices` 等字段取需要的 token 位置。这个「拼接 batch + 偏移数组」的设计，与 Ch 12 的 token budget 调度和 Ch 18 的 ModelRunner 输入准备是同一套约定。

## 对比与取舍

| 方案 | 读到什么 | 额外显存/带宽 | 适用场景 | 代价 |
|---|---|---|---|---|
| gather 后做 dense attention | 整段连续 K/V | 需要物化完整 K/V 或临时副本 | 数学参考、CPU/小规模测试 | 大规模时复制开销高 |
| 按块 online softmax | 每次一块的 K/V | 不物化完整 K/V | 流式 kernel、长上下文 | 需要维护 running max/sum，数值顺序影响末位 |
| 融合 paged attention kernel | 直接按块地址读池 | 无额外连续副本 | GPU 推理主路径 | 实现复杂，受布局/ISA/block size 约束 |

参考实现选择先写 gather 路径，再写 online 路径，是因为两者的误差来源不同：gather 主要验证地址翻译与 mask；online 还验证分块 softmax 的归并公式。`paged_attention` 的结果应与朴素 attention 在一个 `atol/rtol` 内一致，而不要期待逐位相等；不同浮点归并顺序会造成 `1e-7` 到 `1e-5` 级别的差异，具体取决于 dtype、序列长度与硬件。

另一个取舍是**块大小**：块越大，block table 越短、管理开销越低，但最后一块的内部碎片越大；块越小，碎片越小，但 block table 更宽、管理条目更多。Ch 02 与 Ch 11 会把块大小对容量和并发的影响算成账本；本章只关注一个结论：只要 block table 记录的是逻辑到物理的映射，attention 计算就不依赖「物理块必须连续」。

## 踩雷集锦

1. **错误直觉：物理块号就是逻辑块号，attention 直接按顺序切池就行。** → 正确认识：物理块由分配器乱序给出，并且可能被多个请求共享。必须经 `block_table[logical_block]` 翻译成物理块，再计算槽位；参考实现特意用 `[7, 2, 0]` 这类乱序块表验证了这一点。

2. **错误直觉：`slot_mapping` 只用于写入，attention 只要 `seq_lens` 就够。** → 正确认识：paged attention 读取历史 K/V 需要 block table；`seq_lens` 决定读多少 token，block table 决定从哪里读，`query_start_loc` 决定当前 query 在 batch 里的位置。三者缺一不可。

3. **错误直觉：块内尾部未用槽位可以填 0，反正不会影响结果。** → 正确认识：只在正确范围内 truncation，未写槽位才不会被读到；若 gather 范围多算，填 0 会把噪声混入 softmax。参考实现填 NaN，让越界读取立刻报错。

4. **错误直觉：GQA 下直接把 KV 头当作 query 头复制就行，头顺序无所谓。** → 正确认识：GQA 是「每 `num_heads / num_kv_heads` 个 query 头共享一个 KV 头」，展开时必须保持组的顺序；错误顺序会让注意力头对错键，输出形状对但数值错。

5. **错误直觉：`ops/paged_attn.py` 里没有 attention 计算，说明 vLLM 已经不用 paged attention 了。** → 正确认识：它只保留了布局辅助与写缓存函数；计算已经迁移到各 backend 的 `AttentionImpl.forward`。同样，`docs/design/paged_attention.md` 是历史文档，不能按它找当前 CUDA 路径。

6. **错误直觉：decode 只有一个 query token，所以只需读块表的第一块。** → 正确认识：decode 的 query 长度是 1，但上下文长度可能是成百上千 token，必须读完整条历史上所有已写块；`query_start` 表示新 query 在全序列中的位置，而不是块表长度。

## 进阶：再往深一层

### online softmax 的归并公式

对一块 key 计算 `scores = q·k / sqrt(d)` 后，标准 softmax 需要全序列的 max 与 denominator。逐块读取时，只能维护三个量：`running_max`、`running_sum`、`acc`。设新块最大值为 `block_max`，新的全局最大值 `new_max = max(running_max, block_max)`，则：

```text
alpha = exp(running_max - new_max)
p     = exp(scores - new_max)
sum   = sum * alpha + sum(p)
acc   = acc * alpha + p @ V
```

当 `new_max` 为 `-inf`（整块被 causal mask 遮挡）时，`safe_max` 用 0 防止 `inf - inf` 产生 NaN。这一技巧是 FlashAttention/FlashInformer 等 kernel 的基础，也是为什么 online 路径可以避免保存整段 K/V。

### causal mask 的块内边界

prefill 中 query 与 key 的因果矩阵不是按块对齐的：一块内有 128 个位置，query 位置 130 只应看到 key 0..130，但块表的最后一块可能有 4 个有效 key、124 个未写槽位；query 位置 130 和 131 的可见范围又不同。因此 kernel 必须同时知道：

- 当前 query 的全局起点 `query_start`；
- 当前 key 块的全局起点 `logical_block * block_size`；
- 每个 query 在其块内的偏移；
- `seq_len` 对最后一块的截断。

参考实现在每个块里构造 `k_pos = blk_start + arange(valid)`，再用 `k_pos > q_pos` 的布尔矩阵做 `masked_fill(-inf)`；这就是块内 mask 的最小正确形式。

### block table width、padding 与 `block_table_tensor`

实际 batch 中不同请求的上下文长度不同，block table 通常是二维张量 `[num_reqs, max_num_blocks_per_req]`，短请求的尾部会有 padding 块号（常填 0 或无效值）。所以 kernel 不能把整张表的每一列都当作有效数据：必须用 `seq_lens` 算出每条请求需要的块数，再按 `ceil(seq_len / block_size)` 截断。若未截断，padding 列上的块号可能指向其他请求的真实物理块，按错误地址读出污染，按错误块多写则破坏引用计数。

### 参考实现与真实 kernel 的边界

本章的参考实现直接使用了 PyTorch 张量索引，便于观察每一步；真实 kernel 还要考虑：

- 块内 K/V 的物理布局（`LBHNC`、HND、交错 view 等）；
- 向量化访存与缓存合并；
- 每个线程块处理多少 query/key；
- 是否拆分 KV 分区（split-KV）以及跨分区归并；
- 与 `reshape_and_cache`、`slot_mapping` 的同步关系。

这些属于 Ch 20 的 attention backend 体系与外部 GPU/CUDA 课程；本章给出的地址公式、metadata 字段和数值对拍，是读懂那些实现的共同前置。

## 动手练习

1. 运行正常与边界示例，记录 `block_table=[7, 2, 0]` 对应的全部物理槽位，并解释为什么最后一个块有两个未写槽位。

   ```bash
   .scratch/vllm-env/bin/python ml/vllm/code/09_paged_attention_ref.py
   ```

2. 把脚本或测试里的 `block_size` 改为 3，令 `seq_len=10`，验证块数变为 4、最后块有效 token 数为 1，并确认 `max|paged-naive|` 仍为 0。

3. 故意把 `slots_for_request` 改成按整块返回（不截断到 `seq_len`），运行脚本，观察 gather 在未写槽位处抛出的真实 `RuntimeError`，再改回来。

4. 在测试中新增一个 `block_size > seq_len` 的用例（如 `seq_len=2, block_size=8`），并断言最后一块有 6 个 NaN 槽位且输出与朴素 attention 一致。

5. 用 `query_start` 做 chunked prefill：同一序列分两次处理，第一次 `seq_len=6, q_len=6`，第二次 `seq_len=10, q_len=4, query_start=6`，验证第二次输出与一次性 `seq_len=10` 的对应位置一致。

6. 运行 pytest，并解释为什么测试把 `block_size=1` 和 GQA `(4,1)` 纳入参数矩阵：这两者分别压测「每 token 一块」和「12 个 query 头共享 1 个 KV 头」的极端路径。

   ```bash
   .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/09_paged_attention_tests.py
   ```

## 本章重点整理

- Paged attention 的核心地址公式：`slot = block_table[pos // block_size] * block_size + pos % block_size`。
- `slot_mapping` 描述写入，`block_table` 描述逻辑块到物理块的映射，`query_start_loc`/`seq_lens` 决定查询范围与上下文长度。
- 块数按 `ceil(seq_len / block_size)` 计算，但有效数据只到 `seq_len`，最后一块的尾部槽位不得参与读取或写入。
- prefill、chunked prefill 与 decode 共用同一套地址翻译；差异只在 query 长度、mask 和读取的历史范围。
- GQA 通过 `num_heads / num_kv_heads` 的组共享 KV 头，展开顺序必须与 query 头分组一致。
- 参考实现用 gather 与 online softmax 两条路径对拍，能同时验证地址映射、因果 mask、数值归并和错误边界。
- vLLM 的计算不在 `ops/paged_attn.py`，而在各 attention backend 的 `AttentionImpl.forward`；`backend.py` 定义公共 metadata 与 builder/impl 契约。
- `docs/design/paged_attention.md` 是历史文档；v0.35.0 执行路径以源码为准，GPU/Triton 路径需在支持 CUDA 的机器上验证（`guided`）。

## 自我检核

- [ ] 给定 `block_size=128`、`block_table=[9, 1, 4]` 和位置 `pos=300`，能算出逻辑块、块内偏移、物理块与物理槽位。
- [ ] 能解释 `query_start_loc` 与 `seq_lens` 的区别，并说明 decode 和 chunked prefill 下它们各自如何取值。
- [ ] 能手写一个 `ceil(seq_len / block_size)` 的例子，说明最后一块最多浪费多少个槽位，以及为什么不能读取它们。
- [ ] 能说清 `PagedKVCache.gather` 用 NaN 哨兵的目的，以及删除 NaN 检查会引入什么类型的静默错误。
- [ ] 能解释 GQA 下 `repeat_interleave(groups, dim=1)` 的方向，并判断把 `dim=1` 改成 `dim=0` 会产生什么后果。
- [ ] 能画出从调度器产生 `block_table`/`slot_mapping`，到 builder 构造 `CommonAttentionMetadata`，再到 `AttentionImpl.forward` 的数据流。
- [ ] 能指出 `vllm/v1/attention/ops/paged_attn.py` 剩下的职责，以及为什么历史文档不再描述当前实现。
- [ ] 能解释 online softmax 的三个状态量，并说明为什么块被完全 mask 时要处理 `-inf`。
- [ ] 能区分「数学上 paged attention 的结果」与「kernel 的浮点误差」，知道用什么 tolerance 对拍。
- [ ] 能列出至少三种真实错误路径（短块表、越界块号、未写槽位），并说出对应的真实异常类型。

## 延伸阅读

- **[PagedAttention 原始论文（arXiv:2309.06180）](https://arxiv.org/abs/2309.06180)**：读哪里——论文第 3–4 节的 block table、逻辑/物理块与内存回收；能学到什么——PagedAttention 最初的问题定义、OS 分页类比与调度效果；前提——先读本章的地址公式与 Ch 06 的分页模型，再区分论文中的 V0 kernel 与当前 vLLM 实现。
- **[vLLM v0.35.0 设计文档：Paged Attention（历史）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/paged_attention.md)**：读哪里——文档顶部的过期警告与 kernel 参数/块布局说明；能学到什么——旧版 CUDA kernel 如何按块读 K/V，以及为什么它被 backend 体系替代；前提——阅读时先看警告，不要把它当作 v0.35.0 的调用链。
- **[vLLM v0.35.0 源码：attention backend 接口](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backend.py)**：读哪里——`AttentionBackend`、`CommonAttentionMetadata`、`AttentionMetadataBuilder` 与 `AttentionImpl`；能学到什么——v0.35.0 的 metadata 字段为何这样设计，builder 与 impl 的职责如何分离；前提——先读本章的对拍脚本，再对照 `cpu_attn.py` 的 `forward`。
- **[vLLM v0.35.0 设计文档：Attention Backends](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/attention_backends.md)**：读哪里——backend 选择、能力校验与不同后端的分工；能学到什么——PagedAttention 计算如何由 backend 实现，以及为什么 CPU/GPU 的支持范围不同；前提——了解 vLLM 的后端选择器与 `VllmConfig`，GPU 部分按 `guided` 阅读。
- **[vLLM V1 Alpha 发布博客](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)**：读哪里——V1 重写与统一 attention backend 的动机；能学到什么——为什么旧 CUDA kernel 文档与当前代码路径会出现时间差；前提——知道 V0 已弃用，本文只作历史背景。

→ [Ch 10 — 混合 KV cache 与非均匀内存管理](./10-hybrid-kv-cache.md)
