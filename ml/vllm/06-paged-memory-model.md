# Ch 06 — 分页内存模型：从 token 序列到物理块

> **目标**：把「KV cache 按块管理」从一句口号变成可手算的映射：给定 token 序列，能写出它的块表（block table）、每个 token 的槽位映射（slot_mapping），并说清 block、page、physical block 在 vLLM 0.35.0 里分别对应哪个数据结构、哪个字段。

> **环境**：vLLM 0.35.0（V1 引擎，CPU wheel），Python 3.14.4，`torch 2.14.0+cpu`，Linux x86_64。本章脚本 `ml/vllm/code/06_block_table_sim.py` 只读取配置与数据结构，不启动推理引擎，直接运行即可。

## 为什么需要这个？

[Ch 02 — KV cache 显存账本与推理指标](./02-kv-cache-and-metrics.md) 算过一笔账：opt-125m 有 12 层、12 个 KV 头、每头 64 维、FP16 存储，于是每个 token 的 KV cache 是

```
2 (K 和 V) × 12 层 × 12 个 KV 头 × 64 维 × 2 字节 = 36,864 字节
```

这不是小数。一条 2,048 token 的请求要占 `2048 × 36,864 B = 75,497,472 B`，约 72 MiB。若同时服务 100 条这样的请求，KV cache 需求约 7.03 GiB，已经接近本机 15 GiB 内存的一半；而模型加载占用远小于它（opt-125m 的 FP16 权重约 0.25 GiB；本机日志的 `Model loading took` 随运行环境在 0.47–0.86 GiB 之间，Ch 00 基线是 `0.47 GiB`，另一次实测是 `0.86 GiB`）。

问题不在于「KV cache 大」，而在于传统做法**按整条序列连续预留**。想象一个静态 batching 的服务：每条请求进来先按 `max_model_len` 留一块连续显存。若 `max_model_len=256`，预留 256 个 token 的 KV，但请求实际只有 6 个 token，剩下 250 个 token 的槽位就空着。Ch 03 已经用小模拟看过这种浪费；本章要回答的是：vLLM 怎么把「连续预留」拆成「按块取用」，以及这套拆法在源码里长什么样。

拆成块带来三个直接收益：

1. **按需分配**：序列长到哪，块就分到哪；最后一块最多浪费 `block_size - 1` 个 token 的槽位。
2. **可共享**：两个请求的前缀相同，它们的块表可以指向同一组物理块，KV 只存一份（Ch 08）。
3. **可回收**：请求结束，块回到空闲队列；之后再分配给别的请求（Ch 07）。

代价是：读取 KV 时不再是一个连续数组，而是「查表 + 拼装」。这个代价由分页注意力（PagedAttention）的 kernel 承担，Ch 09 会展开；本章先把「表」讲清楚。

## 先建立直觉

操作系统里的虚拟内存是这套设计最接近的类比（PagedAttention 论文也明确用了这个类比）：

```
进程 A 的虚拟地址                页表                    物理内存帧
[虚拟页 0][虚拟页 1][虚拟页 2] -> [帧 5, 帧 2, 帧 9] ->   帧 5: ...
                                                          帧 2: ...
                                                          帧 9: ...
```

vLLM 的 KV cache 把这层关系搬到了 token 上：

```
请求的 token 序列
[0..63][64..127][128..149]      逻辑块 0, 1, 2
        │
        ▼  block table = [17, 42, 93]
物理块 17, 42, 93 里的 KV 槽位
        │
        ▼
slot 17*64+0 .. 17*64+63, 42*64+0 .., 93*64+0 .. 93*64+21
```

对应关系如下：

| 操作系统 | vLLM V1 |
| --- | --- |
| 虚拟页（virtual page） | 逻辑块（logical block），下标 = `token_pos // block_size` |
| 物理页帧（physical frame） | 物理块（physical block），编号 = `block_id` |
| 页表（page table） | 块表（block table），每条序列一份 |
| 页内偏移（offset） | 块内偏移，`token_pos % block_size` |
| 物理地址 | 槽位（slot），`block_id * block_size + offset` |
| 页表项无效 / 缺页异常 | 这里没有「缺页换入」：块必须在调度时先分配好 |

这个类比在三个地方**不成立**，需要先钉死，避免后面形成错误心智模型：

- **没有按需换页和缺页中断**。调度器在把请求放进 batch 之前，先向 KV cache 管理器申请足够的块；申请不到时请求就等（或被抢占），不会在 attention 计算中途触发「缺页」。
- **没有换出到磁盘**。块在 GPU（或 CPU）显存里分配，释放后回到池子；KV connector/offload 是另一层机制（见 Ch 30），不在本章模型里。
- **共享是显式的**。OS 共享内存页靠页表项指向同一帧；vLLM 里同样靠块表指向同一 `block_id`，但额外的生命周期规则靠引用计数（refcount）维护，不是硬件自动的。

还有一个容易忽略的边界：**块是分配单位，不是计算单位**。一个块 64 个 token，attention 仍然按 token 计算；块只是让「逻辑位置 → 物理槽位」的翻译变简单。

## 把 token 序列切成块：logical block 与 physical block

先把两个最容易混的词定义清楚：

- **逻辑块（logical block）**：站在某条请求的角度，把它的 token 序列从 0 开始每 `block_size` 个切一片。第 `i` 个逻辑块覆盖 token 位置 `[i*block_size, (i+1)*block_size)`。
- **物理块（physical block）**：KV cache 池里实际存 KV 数据的一个槽位组，编号 `block_id` 从 `0` 到 `num_blocks - 1`。

一条请求的**块表（block table）**是一个整数数组，第 `i` 项写「逻辑块 i 放在哪个物理块」。给定 token 位置 `p`：

```
逻辑块下标  logical = p // block_size
块内偏移    offset  = p % block_size
物理块编号  phys    = block_table[logical]
槽位映射    slot    = phys * block_size + offset
```

最后一个公式就是源码里 slot 映射的核心。CPU 路径的 `vllm/v1/worker/cpu/block_table.py:156` 里 `compute_slot_mappings()` 调用 `ops.compute_slot_mapping_cpu(...)` 批量算出这张映射；GPU 路径在 `vllm/v1/worker/gpu/block_table.py:416-427` 有同样的结构。**guided**：本段未在本机 GPU 实测（本机 `torch.cuda.is_available()` 为 `False`），仅作 v0.35.0 源码对照：

```python
# vllm/v1/worker/gpu/block_table.py:416-427（节选）
local_positions = virtual_block_indices * kv_block_size + local_offsets
...
block_indices = tl.where(mapping_enabled, local_positions // kv_block_size, 0)
block_offsets = local_positions % kv_block_size
block_numbers = tl.load(
    block_table_ptr + req_state_idx * block_table_stride + block_indices,
    mask=is_local & is_real_req,
    other=0,
)
slot_ids = block_numbers * kv_block_size + block_offsets
```

这里有三层下标：位置 `positions` → `block_indices`（逻辑块）→ 查 `block_table` 得到 `block_numbers`（物理块）→ 加 `block_offsets` 得 `slot_ids`。注意 `positions` 是 token 在序列中的绝对位置，不是它在当前 batch 里的偏移；所以 decode 时新 token 的位置可能落在很靠后的逻辑块。

### 一个 150 token 的例子

默认 `block_size=64`（稍后解释为什么源码里是 64、CPU 上却可能是 128）。一条 150 token 的请求需要多少块？

```
ceil(150 / 64) = 3 块
```

前两块是**满块（full block）**，各 64 token；第三块只有 `150 - 128 = 22` 个 token，是**部分块（partial block）**。若三块被分到物理块 `[0, 1, 2]`，则：

- token 0..63 → slot 0..63
- token 64..127 → slot 64..127
- token 128..149 → slot 128..149
- slot 150..191 没有被使用（第三块剩下的 42 个槽位）

这 42 个槽位就是**内部碎片（internal fragmentation）**：块已经分给请求，但还没有 token 填进去。它在上限上受 `block_size - 1 = 63` 约束，而不是随 `max_model_len` 线性放大。

## vLLM 源码里的三个对象：KVCacheBlock、CacheConfig、KVCacheSpec

分页模型在 vLLM 0.35.0 里不是抽象概念，而是三个可以 import 的对象。先看块本身：`vllm/v1/core/kv_cache_utils.py:160` 定义 `KVCacheBlock`，实际字段如下（已对照源码核对；旧资料里写 `_block_hash`，在当前版本里字段名就是 `block_hash`）：

```python
# vllm/v1/core/kv_cache_utils.py:159-184（节选）
@dataclass(slots=True)
class KVCacheBlock:
    """KV-cache block metadata."""

    # Block ID, ranging from 0 to num_gpu_blocks - 1.
    block_id: int
    # Reference count.
    ref_cnt: int = 0
    # Deferred frees may contain blocks from multiple pools. Weak to avoid ref cycles.
    pool: "weakref.ref[BlockPool] | None" = field(
        default=None, repr=False, compare=False, kw_only=True
    )
    # The hash key (block hash + group id) of the block, only available
    # when the block is full and cached.
    block_hash: BlockHashWithGroupId | None = None
    # Number of prefix tokens covered by block_hash. For full blocks this is
    # the full block boundary; partial entries can end inside a cache block.
    block_hash_num_tokens: int | None = None

    # Used to construct a doubly linked list for free blocks.
    # These two attributes should only be manipulated by FreeKVCacheBlockQueue.
    prev_free_block: "KVCacheBlock | None" = None
    next_free_block: "KVCacheBlock | None" = None

    # Whether the block is a null block that should never be cached.
    is_null: bool = False
```

字段可以按职责分四组：

| 字段 | 作用 | 谁维护 |
| --- | --- | --- |
| `block_id` | 物理块编号，0 到 `num_gpu_blocks - 1` | 构造时固定 |
| `ref_cnt` | 有多少请求正在使用该块（共享计数） | `BlockPool.touch` / `free_blocks`（Ch 07） |
| `block_hash` / `block_hash_num_tokens` | 块满且进入前缀缓存后的内容指纹与覆盖 token 数 | `BlockPool.cache_full_blocks` / 驱逐逻辑（Ch 08） |
| `prev_free_block` / `next_free_block` | 空闲队列的双向链表指针 | `FreeKVCacheBlockQueue`（Ch 07） |

这说明 `KVCacheBlock` **不关心**自己的 KV 数据长什么样、有多少层、头数多少；它只是一条元数据记录。真正的 KV 张量在 KV cache 的共享内存里，按 `block_id` 与层/头/偏移定位。把元数据和数据分开，才能让「同一物理块被多条请求的块表同时指向」成为可能。

### block_size 的默认值与真实生效值

`CacheConfig` 在 `vllm/config/cache.py:185` 给出类常量：

```python
# vllm/config/cache.py:181-189（节选）
@config
class CacheConfig:
    """Configuration for the KV cache."""

    DEFAULT_BLOCK_SIZE: ClassVar[int] = 64
    DEFAULT_GPU_MEMORY_UTILIZATION: ClassVar[float] = 0.92

    block_size: int = Field(default=None, gt=0)  # type: ignore[assignment]
```

`block_size` 默认写 `None`，由 `_apply_block_size_default` 在 `vllm/config/cache.py:480-489` 解析成 `DEFAULT_BLOCK_SIZE = 64`（若用户显式传参则置 `user_specified_block_size=True`）。所以**配置层的默认值是 64**。

但在 CPU 平台，`vllm/platforms/cpu.py:575-589` 的 `update_block_size_for_backend()` 会在用户没有显式指定时，把 `cache_config.block_size` 改为 `_preferred_block_size_for_backends(backend_classes, 128, vllm_config)`。对 OPTForCausalLM 这种单 backend（`CPU_ATTN`）模型，基类 `get_preferred_block_size(default_block_size)` 返回传入的 128。于是实际运行日志里会看到：

```text
# 在 Ch 08 的 opt-125m CPU 实测（08_apc_opt125m_probe.py）中真实看到：
CacheConfig().block_size (config 默认) = 64
enable_prefix_caching= True | resolved block_size= 128 | prefix_caching_hash_algo= sha256
```

这是本章第一个「读数时别只读配置类」的坑：**`CacheConfig.DEFAULT_BLOCK_SIZE=64` 是配置默认值，不等于所有平台的生效值**。CPU 默认 128；MLA backend 在 CPU 上要求 16（`vllm/platforms/cpu.py:309-315`），DeepSeek-V4 的 CPU backend 要求 256（`:318-326`）。后面计算示例时，我们会同时给出 64 与 128 两种块大小，因为本章模拟脚本为了可读性用 4 和 64。

### KVCacheSpec：一个块描述了一种 KV 布局

`KVCacheSpec` 在 `vllm/v1/kv_cache_interface.py:190`，是各种 KV 布局规格的基类。它关心的不是「某个块有没有被分配」，而是「一个块里每个 token 的 KV 有多少字节、怎么排」。基类给出 `block_size` 等通用字段；attention 路径的具体规格是 `AttentionSpec`（`:457`），字段包括 `num_kv_heads`、`head_size`、`dtype`、`head_size_v` 等，并实现：

- `state_content_size_bytes`（`:500`）：一个 head slot 的字节数，默认 `(head_size + head_size_v) * element_size`。
- `num_states`（基类 `:242`）：一个块有多少个状态槽位；对标准 attention 就是 `block_size`。
- `page_size_bytes`（`:511`）：一个物理块（一页）在一层里的字节数。

对 opt-125m 与 `block_size=64`，可以手算并和实测对上：

```
state_content_size_bytes = (64 + 64) × 2 = 256 B
page_size_bytes = 64 tokens × 12 heads × 256 B = 196,608 B = 192 KiB（每层每块）
12 层每块合计 = 12 × 196,608 B = 2,359,296 B = 2.25 MiB
```

脚本 `06_block_table_sim.py` 的真实输出正是：

```text
AttentionSpec(opt-125m, block_size=64).page_size_bytes = 196608 bytes = 192 KiB (每层每块)
单层每 token 字节 = 3072 | 12 层每 token 字节 = 36864
```

若按 CPU 生效的 `block_size=128` 算，每层每块就是 `128 × 12 × 256 = 393,216 B = 384 KiB`，每块覆盖 128 个 token。为什么 page size 很重要？Ch 07 会看到，物理 KV cache 张量就是按「块 × 层/头/页内位置」组织的；Ch 11 算 KV 容量时会用到 `num_blocks = kv_bytes / 所有层的 page_size_bytes`：单层 `AttentionSpec.page_size_bytes` 要先乘层数，或直接使用 `KVCacheGroup.page_size_bytes`（它把组内各层的规格相加）；多组时再按组累加。

## 动手跑：block table 与 slot_mapping 的双向映射

`ml/vllm/code/06_block_table_sim.py` 把上面的规则写成了可运行模拟。运行：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/06_block_table_sim.py
```

核心函数只有三个，先看它们的约定：

```python
def build_block_table(token_ids, block_size, allocator):
    num_blocks = (len(token_ids) + block_size - 1) // block_size
    return allocator.allocate(num_blocks)

def build_slot_mapping(token_ids, block_table, block_size):
    slots = []
    for pos in range(len(token_ids)):
        logical_block = pos // block_size
        if logical_block >= len(block_table):
            raise IndexError(
                f"logical block {logical_block} not mapped: "
                f"block_table has {len(block_table)} entries"
            )
        offset = pos % block_size
        slots.append(block_table[logical_block] * block_size + offset)
    return slots
```

注意向上取整 `(len + block_size - 1) // block_size`：150 token 不能被 64 整除，仍然要分 3 块。若忘记这个，最后不足一块的 token 会没有物理位置。

### 正常路径：6 个 token、block_size=4

脚本把块大小调成 4 方便手算，序列为 `[101, 202, 303, 404, 505, 606]`。真实输出：

```text
== 2. 6 个 token、block_size=4：block table 与 slot_mapping ==
tokens      = [101, 202, 303, 404, 505, 606]
block_table = [0, 1]  (逻辑块 0,1 -> 物理块)
slot_mapping= [0, 1, 2, 3, 4, 5]
restored    = [(0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 0, 3), (4, 1, 0), (5, 1, 1)]
```

`invert_slot_mapping()` 从每个 slot 做 `divmod(slot, block_size)` 得到 `(物理块, 块内偏移)`，再用反向表验证它对应的逻辑块正好是 `pos // block_size`。这一步是在检验「映射没有写错」：如果块表是 `[0, 1]`，第 4 个 token（pos=4）必须落在逻辑块 1，也就是物理块 1 的偏移 0。

### 前缀共享：两条序列共用一个物理块

脚本第 4 段构造两条 10 token 序列：前 8 个 token 相同，最后 2 个不同。前 8 个 token 正好填满两块，因此两条序列可以共享两个物理块：

```text
A tokens = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
A table  = [0, 1, 2] | A slots = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
B tokens = [11, 12, 13, 14, 15, 16, 17, 18, 99, 98]
B table  = [0, 1, 3] | B slots = [0, 1, 2, 3, 4, 5, 6, 7, 12, 13]
共享前 8 token 的 slot 相同: True
不同尾部 2 token 的 slot 不同: True
独立分配需 6 块；共享后实际 4 块，节省 2 块 = 33.3%
```

看 `slot_mapping` 的差异：A 与 B 的前 8 个 slot 完全相同（`0..7`），因为它们的块表前两项都是 `[0,1]`。第 9 个 token 开始，A 用逻辑块 2 → 物理块 2（slot 8、9），B 用逻辑块 2 → 物理块 3（slot 12、13）。**共享发生在块粒度，不在 token 粒度**：只要块内有一个 token 不同，这个块就不能共享，Ch 08 的哈希链就是用来判断「这个块和之前是否完全一样」的。

### 内部碎片与容量对比

脚本第 5 段把一个 batch 的三条序列长度设为 `[6, 11, 13]`，block_size=4：

```text
seq_lens=[6, 11, 13], block_size=4 -> 9 blocks, 36 slots, used=30, wasted=6, util=83.3%
若每条请求连续预留 max_model_len=256: 768 slots, util=3.9%
```

推导：6 → 2 块，11 → 3 块，13 → 4 块，共 9 块 = 36 槽位；实际 token 30 个，空 6 个槽位（`(2*4-6)+(3*4-11)+(4*4-13)=2+1+3=6`），利用率 `30/36 = 83.3%`。若仍按 `max_model_len=256` 给每条请求连续预留，则是 `3 × 256 = 768` 槽位，利用率 `30/768 = 3.9%`。这里没有考虑 KV 占用随 decode 增长，也没有考虑真实调度；它是一个纯粹由分配粒度造成的对照。

### 故意改错：错误路径真会怎么报

脚本第 7 段跑了三个错误，并保留真实异常类型与消息（来自我们模拟脚本的显式检查；第一句文案刻意与 vLLM `BlockPool.get_new_blocks` 保持一致）：

```text
超分配 -> ValueError : Cannot get 5 free blocks from the pool
block_table 过短 -> IndexError : logical block 1 not mapped: block_table has 1 entries
slot 指向未映射物理块 -> ValueError : slot 999 points to physical block 249, not present in block_table [0]
```

第一条对应 KV cache 池耗尽：需要 5 个块但池里只有 4 个。真实 vLLM 中该异常在 `vllm/v1/core/block_pool.py:693-694` 抛出（`Cannot get {num_blocks} free blocks from the pool`），调度器会转成「未分配成功、本轮不调度」或被抢占流程处理（Ch 14），而不是把服务打挂。第二条是「token 序列长到逻辑块没有块表项」；真实系统里调度器会先申请足够块，所以这类越界是编程错误而非正常路径。第三条是 `slot_mapping` 与 `block_table` 不一致，属于 kernel 或 metadata 构造错误，应当早失败。

## 底层机制：为什么 block table 是 append-only

读 `docs/design/prefix_caching.md` 的「Duplicated blocks」一节，会看到一个反直觉的设计：同一段 token 的完整块可能被缓存两次。文档里的例子是 block_size=4、请求 1 输出 `G,H,I`。请求 2 再次发送相同 prompt，在 decode 到第 8 个 token 时也产生 `[E,F,G,H]`，其哈希与请求 1 的块 1 相同。vLLM V0 会检测重复并让请求 2 复用块 1；**vLLM V1 保留追加了一个新的物理块**，等请求结束释放时才消除重复。

为什么 V1 不改成去重？因为 V1 的块表与 metadata 是 append-only 的：请求一旦分配了逻辑块 `i` 的物理块，就要把它记进块表；attention metadata、GPU block table、slot_mapping 都已经按这个物理块算好。如果中途把逻辑块改成另一个 `block_id`，等于回滚已经发出的块表和已写入的 KV 槽位，复杂度与同步代价远高于「多占一个块，等释放时回收」。

这就是分页模型的边界：

- **分配单位固定为块**，所以共享与回收都以块为单位，元数据仅需记录 `block_id`；
- **块表追加写入**，不原地重排；重复块是允许的临时状态，由 Ch 07 的 `BlockHashToBlockMap`（`vllm/v1/core/block_pool.py:38`）和驱逐流程处理；
- **共享的前提是内容指纹完全一致**，Ch 08 会用哈希链来判定。

正因为块表 append-only，注意力 kernel 拿到的 `block_table` 行可以直接按逻辑块顺序索引，不需要处理「块表被压缩或移动」；同时 `slot_mapping` 也只在分配新块或新 token 时写入。这个取舍换来了 kernel 与调度器的简单性。

## 对比与取舍

| 方案 | 分配粒度 | 内部碎片 | 前缀共享 | 寻址方式 | 代价 |
| --- | --- | --- | --- | --- | --- |
| 连续预留（静态 batching） | 每条请求 `max_model_len` | 极大，随预留长度线性增长 | 需要显式复制 KV 或共享整段 | 直接按 token 偏移 | 显存利用率低，长短请求互等 |
| 分页块（vLLM V1） | `block_size` 个 token | 最多 `block_size - 1` | 块表指向同一 `block_id` | 查块表 + 偏移 | kernel 与 metadata 多一层间接寻址 |
| 更大块（如 128/256） | 更大块 | 更大（最坏 127/255 token） | 粒度更粗，块内部分匹配无法命中 | 查表项更少 | 需要 backend 支持；CPU/CUDA kernel 的页大小约束 |
| 更小块（如 16） | 更小块 | 更小 | 粒度更细，更多共享机会 | 查表项更多，块表更长 | 每 token 的元数据与 kernel 调度开销上升 |

这里没有「越小越好」。`block_size` 的选择通常受 attention backend 的 kernel 几何、页大小和内存对齐影响：`vllm/platforms/cpu.py:575-589` 让 CPU 默认用 128，`:309-326` 又对 MLA/DeepSeek-V4 强制 16/256；CUDA 上的 FlashAttention 等 backend 也有自己的 `get_preferred_block_size()`（如 `vllm/v1/attention/backends/flash_attn.py:467-472`）。用户可以用 `--block-size` 覆盖（`vllm/config/cache.py:486-489` 会标记 `user_specified_block_size=True`），但 backend 若不支持该值，启动时可能被对齐或报错（`vllm/platforms/cpu.py:309-331` 有警告与覆盖逻辑）。

另一个取舍是「块表存哪」。在 CPU 路径，块表是 `torch.Tensor`（`vllm/v1/worker/cpu/block_table.py:40-48` 的 `self.block_tables` 与 `block_tables_np`）；在 GPU 路径，块表拷贝到设备端供 kernel 读取，并在每一步为活跃请求 gather（`vllm/v1/worker/gpu/block_table.py` 的 `BlockTables`）。块表本身比 KV 数据小得多：每个逻辑块占一个 int32（4 字节），均摊到每个 token 是 `4 / block_size` 字节（`block_size=128` 时为 0.03125 B/token/序列）；但块表大小随并发数 × 最大块数增长，Ch 11 计算 `max_num_seqs` 时会在意它。

## 踩雷集锦

1. **「block_size 默认 64，任何环境都是 64」→ 错。**
   `CacheConfig.DEFAULT_BLOCK_SIZE = 64` 是配置类默认值（`vllm/config/cache.py:185`），但 `vllm/platforms/cpu.py:575-589` 会在未显式指定时把 CPU 的生效值改成 128；MLA/DeepSeek-V4 又有 16/256 的覆盖（`vllm/platforms/cpu.py:309-326`）。写容量计算或读日志时，以 `llm.llm_engine.vllm_config.cache_config.block_size` 或启动日志为准。本章 Ch 08 的真实 opt-125m CPU 探针就打印了 `resolved block_size= 128`。

2. **「slot_mapping 里装的是 block_id」→ 错。**
   `slot` 是扁平化 KV cache 的下标：`block_id * block_size + offset`。以 block_size=64、物理块 17、块内第 5 个 token 为例，slot 是 `17*64 + 5 = 1093`，不是 `17`。kernel 用 `slot` 直接定位要写入/读取的 KV 行。源码里 `slot_ids = block_numbers * kv_block_size + block_offsets`（`vllm/v1/worker/gpu/block_table.py:427`）就是证明。

3. **「块表里第 p 项对应第 p 个 token」→ 错。**
   块表的索引是**逻辑块下标** `p // block_size`，不是 token 位置；第 `i` 块覆盖 `block_size` 个 token。把 token 位置直接当块表下标，会在 `pos >= block_size` 时读到别的逻辑块，或者越界（脚本里的 `block_table has 1 entries` 报错就是这种错）。

4. **「分页分配没有碎片」→ 错。**
   分页把碎片从「每条请求最多 `max_model_len - len`」压到了「每条请求最后一块最多 `block_size - 1`」，并有块表/内核的额外开销。它有内部碎片，只是上限可控；若请求长度恰好是 `block_size` 的整数倍，碎片为 0（脚本第 6 段的 4 token 例子），这只是边界，不是常态。

5. **「前缀共享就是复制一份更省事」→ 错。**
   共享的收益在于**不复制 KV**，而是让两条请求的块表指向同一个 `block_id`，并用 `ref_cnt` 管理生命周期。若复制，显存占用不会下降，且共享块被修改时需要写时复制（Copy-on-Write）等额外机制；Ch 07 会看到 vLLM 对共享块的写入约束（`is_block_writable()` 只允许 `ref_cnt == 1` 且未缓存时写，见 `vllm/v1/core/block_pool.py:808-810`）。

6. **「块表可以随时重排去除重复块」→ 错。**
   V1 的块表是 append-only 的，重复的缓存块要等请求释放时才回收，原因见上面 `docs/design/prefix_caching.md` 的 Duplicated blocks 小节。若你按「总能去重」的假设去推导显存占用，会在高并发 decode 时低估块数。

## 进阶：再往深一层

- **`KVCacheBlock` 为什么用 `slots=True` 和 `pool` 弱引用**：一个较大的 KV cache 池可能有数万到数十万个块——例如 100 GiB KV、block_size=16、36,864 B/token 时约 `100*2^30 / (16*36864) ≈ 182,044` 块；本章 CPU 探针的 4.654 GiB 则对应 `135,552 / 128 = 1059` 块。每个块对象都省掉一个 `__dict__`，能减少元数据的 Python 对象开销。`pool` 用 `weakref.ref` 是因为块对象引用池、池又持有块对象，直接引用会形成循环，弱引用让 GC 能正常回收（`vllm/v1/core/kv_cache_utils.py:167-170` 注释）。
- **`null_block` 与块 0**：真实 `BlockPool.__init__` 会先从空闲队列弹出第一个块作为 `null_block` 并置 `is_null=True`（`vllm/v1/core/block_pool.py:164-165`），所以 `num_gpu_blocks=5` 的池只有 4 个可用块；脚本 `07_block_lifecycle.py` 会在输出里印证 `queue=[1,2,3,4]`，`block_id=0` 不参与分配。null block 用来占位（例如滑动窗口/混合 KV 中不需要的块位置），它永远不进缓存，`ref_cnt` 也不维护。
- **`block_hash_num_tokens`**：为什么块哈希还要记覆盖多少 token？因为除了满块哈希，前缀缓存还支持部分哈希边界（`prefix_match_unit` / fine-grained matching），一个物理块可能对应多个哈希条目；`KVCacheBlock` 用 `set_block_hash()`/`reset_hash()` 维护，Ch 10 的混合 KV cache 与更细粒度匹配会用到。
- **多组 KV cache**：`KVCacheSpec` 不是只有一种。`MLAAttentionSpec`（`vllm/v1/kv_cache_interface.py:526`）把 K/V 压成一个 latent，`MambaSpec`（`:551`）存状态而不是 token 序列；一个模型可以有多组 KV cache group，各有自己的 `block_size` 与 `page_size_bytes`。本章的单一 block table 是基础模型；Ch 10 会讲多组 coordinator 如何把不同规格的块表串起来。
- **CPU 上的 `compute_slot_mapping_cpu`**：CPU block table 的 `compute_slot_mappings()`（`vllm/v1/worker/cpu/block_table.py:156-178`）按 group 循环调用 `ops.compute_slot_mapping_cpu`，把 `idx_mapping`、`query_start_loc`、`positions` 与 `block_tables` 交给 C++ 算子；padding 位置会写成 `PAD_SLOT_ID`（本章不展开的常量），这与脚本里只对真实 token 算 slot 不同。读源码时看到多出来的 `PAD_SLOT_ID` 不必惊讶，它是为 kernel 对齐填充的哨兵值。

## 动手练习

1. **改 block_size 观察碎片**：把 `06_block_table_sim.py` 里的 `block_size=4` 依次改成 8、16、64，保持 `seq_lens=[6,11,13]` 与 `max_model_len=256`，记录 `blocks`、`slots`、`wasted`、`util_pct` 的变化。再解释：为什么 block_size=64 时三条序列的块数变成 `[1,1,1]`，利用率却下降到 `30/192 = 15.6%`？这和外碎片/内部碎片的区别是什么？
2. **实现 `slot_to_token_pos` 的反查**：给一个 `block_table=[5, 2]`、`block_size=4`、序列长度 7，写一个函数输入任意合法 slot，输出它对应的 `(token_pos, logical_block, offset)`；再输入一个未分配的 slot（例如 `5*4+3 = 23` 对应第 8 个 token，超出序列长度 7），让你的函数抛出明确错误。检查 `5*4+3` 是否落在「已分配但不属于该序列」的槽位，并说明为什么这种越界在真实内核里会读脏数据。
3. **多序列块表合并**：给定三条序列的块表 `[0,1]`、`[0,2]`、`[0,1,3]`，block_size=4，手算：
   - 哪些物理块被多条序列共享？各被几个请求引用？
   - 若三条序列同时活跃，物理块 0 的 `ref_cnt` 应该是多少？
   - 若其中一条结束，`ref_cnt` 变成多少？什么时候它才能回到空闲队列？
   （第 3 问的完整规则在 Ch 07；先凭本章的块表与共享直觉给出你的答案，再对照。）

## 本章重点整理

- 分页模型把每条请求的 token 序列按 `block_size` 切成逻辑块；块表把逻辑块映射到物理块；token 位置 `p` 的 slot 是 `block_table[p // block_size] * block_size + p % block_size`。
- `block_size` 的配置默认值是 64（`vllm/config/cache.py:185`），但 CPU 平台会解析成 128（`vllm/platforms/cpu.py:575-589`），MLA/DeepSeek-V4 CPU 另有 16/256 覆盖；一切以生效配置和日志为准。
- `KVCacheBlock`（`vllm/v1/core/kv_cache_utils.py:160`）是元数据：`block_id`、`ref_cnt`、`block_hash`、`block_hash_num_tokens`、free 链表指针、`is_null`。它不保存 KV 数据本身。
- `KVCacheSpec`（`vllm/v1/kv_cache_interface.py:190`）与 `AttentionSpec`（`:457`）描述一个块的布局和字节数；opt-125m 在 block_size=64 时每层每块 196,608 B（192 KiB）。
- 分页分配把浪费从 `max_model_len` 量级压到每序列最多 `block_size - 1` 个槽位；前缀共享按块复用物理块；代价是查表与 kernel 间接寻址。
- V1 的块表是 append-only，重复缓存块允许暂时存在，等请求释放后回收（`docs/design/prefix_caching.md`）。

## 自我检核

- [ ] 不看笔记，画出一条长度 150、block_size=64 的序列如何变成 3 个逻辑块，并写出第 130 个 token 的 `logical`、`offset`、`slot` 计算式。
- [ ] 解释为什么 block_size 在配置类里是 64，而 CPU 实测日志却是 128；两条源码依据各是什么？
- [ ] 用一句话区分 `KVCacheBlock.block_id` 与 `slot`，并说明为什么 kernel 需要后者。
- [ ] 如果没有 prefix caching（只有纯分页），两条请求还可能共享物理块吗？为什么？
- [ ] 为什么同样长度的 150 token 请求，分页分配比连续预留少浪费，但仍不是「零碎片」？
- [ ] 若把 `block_size` 从 64 调到 16，哪些收益会变好、哪些代价会变高？至少各说两点。
- [ ] 面试问「PagedAttention 的 block table 和 OS 页表有什么相同和不同」，你会怎样用 30 秒回答？

## 延伸阅读

1. **PagedAttention 论文（Kwon et al., SOSP 2023）** — <https://arxiv.org/abs/2309.06180>
   - 读哪里：第 3 节 Memory Management 与第 4 节 PagedAttention；重点看 Figure 2、Figure 3 与「logical block / physical block / block table」的定义。
   - 能学到什么：为什么按块管理能把 KV 利用率从约 20–38% 提升到更高，以及论文对内部碎片与共享的定量分析；本章的映射公式就是论文 §3.1 的形式化。
   - 前提：读过本课 [Ch 02](./02-kv-cache-and-metrics.md) 的 KV 字节公式与 [Ch 03](./03-why-vllm.md) 的连续预留浪费模拟。
2. **vLLM 源码：`vllm/v1/core/kv_cache_utils.py` 与 `vllm/v1/kv_cache_interface.py`（v0.35.0）** — <https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_utils.py>、<https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py>
   - 读哪里：`kv_cache_utils.py:160-241` 的 `KVCacheBlock`；`kv_cache_interface.py:190-270` 的 `KVCacheSpec` 与 `:457-525` 的 `AttentionSpec`。
   - 能学到什么：字段的实际类型、`set_block_hash` / `reset_hash` 的前置条件、`page_size_bytes` 与 `state_content_size_bytes` 如何定义；对照本章表格检查自己有没有把元数据想成数据。
   - 前提：能读 Python dataclass 与 property；已理解 `block_id` 与 `block_table` 的区别。
3. **vLLM V1 前缀缓存设计文档（v0.35.0）** — <https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/prefix_caching.md>
   - 读哪里：Data Structure 与 Operations 两节，尤其「Duplicated blocks」和「Free」「Eviction (LRU)」。
   - 能学到什么：append-only 块表的理由、单请求块为何逆序释放、LRU 驱逐顺序；本章末尾的「为什么不去重」就是从这节展开的。
   - 前提：知道 `ref_cnt` 与 `block_hash` 两个字段（Ch 07 会讲它们的操作）。
4. **OSTEP《Operating Systems: Three Easy Pieces》第 18–20 章（Paging）** — <https://pages.cs.wisc.edu/~remzi/OSTEP/vm-paging.pdf>（全书页面：<https://pages.cs.wisc.edu/~remzi/OSTEP/>）
   - 读哪里：第 18 章 Paging: Introduction 的页表/页帧图示，第 19 章 TLB，第 20 章 Swapping。
   - 能学到什么：页表、页大小、内部碎片、TLB 与换页的经典推理；把本章「OS 类比在哪里失效」放回操作系统语境里理解，能帮你辨认真实系统为什么没有需求分页。
   - 前提：有基本的 CPU 内存寻址直觉；不要求写过内核或驱动。
5. **vLLM 官方设计文档：Paged Attention（v0.35.0）** — <https://docs.vllm.ai/en/v0.35.0/design/paged_attention.html>（对应源码文档 `docs/design/paged_attention.md`）
   - 读哪里：注意这份文档描述的是历史实现（已删除的 `csrc/attention/attention_kernels.cu` 与 V0 路径），先读「为什么按 block 存」「如何用 block table 取 K/V」两段，再看「当前 V1 backend 在哪」。
   - 能学到什么：分页注意力的原始思路与现在 backend 抽象（Ch 09、Ch 20）的差别，避免把旧 CUDA kernel 细节套到 V1。
   - 前提：读完本章的 block table/slot_mapping，知道 `block_size` 可变。

→ [Ch 07 BlockPool 与引用计数](./07-block-pool-and-refcount.md)
