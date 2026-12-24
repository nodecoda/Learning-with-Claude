# Ch 10 — 混合 KV cache 与非均匀内存管理

> **目标**：理解一个模型同时含 full attention、sliding-window attention（SWA）或 Mamba 层时，vLLM 0.35.0 如何用统一的物理块池和多个 KV cache group 管理不同保留策略；能复算 full 与 SW 的块需求、解释页大小统一（page-size unification）的分组与 padding 规则，并分清 KV cache 与 encoder cache 的边界。

> **环境**：vLLM 0.35.0（V1 引擎，源码 commit `4cc0dd4`）、Python 3.14.4、`torch 2.14.0+cpu`。脚本 `ml/vllm/code/10_hybrid_budget.py` 直接调用 vLLM 0.35.0 的 `KVCacheSpec`、分组与页统一函数，在 CPU 上运行，不启动引擎。多模态 encoder cache 与多卡/稀疏注意力路径仅作源码导读，未启动多模态模型实测。

## 为什么需要这个？

[Ch 02 — KV cache 显存账本与推理指标](./02-kv-cache-and-metrics.md) 的账本默认所有层都保存全部 token 的 KV，[Ch 06 — 分页内存模型](./06-paged-memory-model.md) 也假设一条 block table 可以服务所有层。但近年模型不再只用一种注意力：

- **Gemma 2 / Gemma 3** 把 sliding-window attention 与 full attention 交替排列；同一条序列里，局部层只关心最近一个窗口，全局层要看到全部历史。
- **GPT-OSS 一类混合注意力模型** 在同一个模型里使用不同窗口或全局层组合，层间比例与位置也不完全规整。
- **Mamba / 混合 SSM 模型** 与 attention 混用：每层维护固定大小的 recurrent state，而不是随序列线性增长的 token KV。
- **多模态模型** 还有独立的 encoder 输出缓存，其复用规则与语言模型的 KV cache 不同。

如果给所有层都按 full attention 预留 KV，sliding-window 层会保存大量再也不会被 attend 的旧 token。以 `sliding_window=6, block_size=4` 为例：只保留最近 5 个已算 token 所需的历史，在 `seq_len=16` 时 SW 层只需 2 个 block 的物理容量，而 full 层要 4 个；按层数加权后，hybrid 模型比全 full 配置节省 37.5%。序列越长、层数越多，差距越接近「full 层占比」与「SW 窗口 / 序列长度」的比值。

但只按层分别开内存池会带来另一个问题：不同层、不同组的块大小不同，物理分配器与引用计数如何统一？Ch 07 的 `BlockPool` 按固定块大小切分 free queue，Ch 08 的哈希链按固定块大小找前缀命中；如果模型里同时出现 4.5 MiB 和 1.5 MiB 的页，单个池无法高效回收与复用。vLLM 0.35.0 的 hybrid 设计因此围绕两个约束展开：

1. **所有 KV cache group 的物理页大小必须一致**，才能从同一个池中分配 block id。
2. **每个 group 可以有独立的 block table 与保留策略**，同一组的层共享一张逻辑块表并按规律重复映射到各层。

这两个约束共同决定了本章的算法：先按层类型和页大小分组，再把页大小不等的 spec 统一到最大页，最后用 `KVCacheCoordinator` 协调多个 `SingleTypeKVCacheManager` 的分配、释放与前缀缓存。

## 先建立直觉

### 两种保留策略：full 与 sliding window

先只看单层、单个序列的 token 保留范围：

```text
full attention（L=16, block_size=4）：保留全部 4 个块

逻辑块:    [ 块 0 ][ 块 1 ][ 块 2 ][ 块 3 ]
token:      0..3    4..7    8..11   12..15
状态:      保留     保留     保留     保留

sliding window（W=6, L=16, 只保留最近 W-1=5 个已算 token）：
下一 token 位置 16 的窗口是 11..15（5 个历史 token）

逻辑块:    [ 块 0 ][ 块 1 ][ 块 2 ][ 块 3 ]
token:      0..3    4..7    8..11   12..15
保留:      释放     释放     保留     保留
                             ↑ 包含 11
```

SW 层真正需要的是「最近 `W-1` 个已计算 token」的 K/V：当下一个 token 要 attend 时，它的窗口覆盖这些 token。因为物理分配与释放以块为单位，窗口起点不一定落在块边界，于是会出现「块内多留」：

```text
W=6（保留 5 个 token），block_size=4，L=10：
最近 5 个 token = 位置 5..9
块 1: [4,5,6,7]  要保留 token 5..7，块 0 的 0..3 可释放，但物理上必须保留整块 1
块 2: [8,9,_,_]  只写了 2 个槽位，但整块 2 仍被持有
```

因此「有效 token 数」和「物理块数」始终是两本账：

- 有效窗口 token 数：`min(L, W - 1)`。
- 实际持有块数：从窗口起点所在块到最后一个块，向上取整。

### 页大小与 group：为什么不能一层一个独立池

设单层每 token 的 KV 字节数为 `h`，块大小为 `B`，则单层一个页面的字节数是 `B × h`。若模型有 30 层、`B=128`、每层每 token `h=1536 B`，单层页大小为 `196,608 B`；若把 10 层放一组共享一个页，组页大小变为 `10 × 196,608 B`。

vLLM 的 `KVCacheLayerConfig` 把两件事分开：

```text
KVCacheLayerConfig
├── manager_config: 用哪个 Manager、保留策略是什么（例如 sliding_window=6）
└── spec:           物理布局是什么（num_kv_heads、head_size、dtype、block_size、page_size_bytes）
```

这里的 **manager** 负责「哪些块能释放、前缀命中怎么查、准入上界是多少」；**spec** 负责「一个块有多少字节、张量怎么排」。同一组层共享 `KVCacheLayerConfig` 的 manager 策略与 spec，因此共享一张 block table。不同组的页大小必须对齐，才能共用 `BlockPool` 的 block id。

### 一个 3 full + 9 SW 的玩具模型

以本章脚本为例：每个单层 `AttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=float16)` 的 `page_size_bytes = 4 × 2 × 8 × 2 × 2 = 256 B`。模型有 3 个 full 层和 9 个 SW 层，层比例是 `1:3`。

分组后共有 4 个 group，每组 3 层：

```text
group 0: 3 个 full 层      → FullAttentionManager,     group page = 3 × 256 = 768 B
group 1: 3 个 SW 层        → SlidingWindowManager,     group page = 3 × 256 = 768 B
group 2: 3 个 SW 层        → SlidingWindowManager,     group page = 3 × 256 = 768 B
group 3: 3 个 SW 层        → SlidingWindowManager,     group page = 3 × 256 = 768 B
```

注意 9 个 SW 层没有直接塞进 1 个 9 层 group，而是拆成 3 个 3 层 group：否则 SW 组页大小会是 `9 × 256 = 2304 B`，与 full 组的 `768 B` 不相等，物理池无法统一。这个拆分由 `_get_kv_cache_groups_uniform_page_size` 的 group size 规则完成，后面再细读源码。

## 核心对象：v0.35.0 里实际有哪些 spec 与 manager

写这一章前需要在源码里确认类名，因为 vLLM 在设计演进中调整过命名。**vLLM v0.35.0 没有独立的 `FullAttentionSpec` 或 `SlidingWindowSpec` 类**：`vllm/v1/kv_cache_interface.py` 中的 `KVCacheSpec` 家族是：

| 源码位置 | 类 | 作用 |
|---|---|---|
| `vllm/v1/kv_cache_interface.py:190` | `KVCacheSpec` | 物理缓存规格基类：block_size、page_size_bytes、dtype、对齐等 |
| `:457` | `AttentionSpec` | attention KV 布局规格；full 与 sliding-window 的物理布局都用它 |
| `:526` | `MLAAttentionSpec` | MLA（multi-head latent attention）专用，支持 row 对齐与特殊页填充 |
| `:551` | `MambaSpec` | Mamba/SSM state 布局，页大小由 state shapes 与 dtypes 决定 |
| `:658` | `KVCacheLayerConfig` | 把 `ManagerConfig`（策略）与 `KVCacheSpec`（布局）绑到一层 |
| `:683` | `KVCacheGroup` | 共享 block table 的层集合及其组页大小 |
| `:836` | `KVCacheConfig` | 全部 group、block 数、KV 张量分配方案的总配置 |

「是不是 sliding window」不记录在 spec 类名里，而记录在 `ManagerConfig` 中：

- full 层用 `FullAttentionManager + FullAttentionManager.Params()`（`vllm/v1/core/single_type_kv_cache_manager.py:879`）。
- Sliding-window 层用 `SlidingWindowManager + SlidingWindowManager.Params(sliding_window=W, extra_retained_tokens=0, bounded_replay=False, rebuilt_by_replay=False)`（`single_type_kv_cache_manager.py:1072-1087`）。
- Mamba 层用 `MambaManager + MambaManager.Params(...)`（`:1852`）。

这个命名在配置层面带来一个直接后果：当一个 `AttentionSpec` 同时携带 `num_kv_heads/head_size` 时，多个层能否共享同一份布局取决于 spec 是否相等；而一个 full 层和一个 SW 层只要参数相同，spec 可以相等，但 manager 策略不同，因此必须分到不同 group。**物理页大小相同不代表可以合并 group；保留语义不同就必须分开管理块表。**

### SW manager 的保留参数

`SlidingWindowManager.Params` 中与本章最相关的是 `sliding_window` 与 `extra_retained_tokens`：

```python
# vllm/v1/core/single_type_kv_cache_manager.py:1072-1087（节选）
class SlidingWindowManager(SingleTypeKVCacheManager):
    @dataclass(frozen=True, slots=True)
    class Params(SingleTypeKVCacheManager.Params):
        sliding_window: int
        extra_retained_tokens: int = 0
        """The trailing edge of the window is extended ..."""
        bounded_replay: bool = False
        rebuilt_by_replay: bool = False
```

- `sliding_window` 是注意力窗口大小 W；可读到的历史 token 数为 `W - 1`。
- `extra_retained_tokens` 默认 0，给多模块投机解码增加尾部保留，不在基础上影响本章的账本。
- `bounded_replay` / `rebuilt_by_replay` 是 DeepSeek-V4.1 等模型的回放优化参数；它们还可能让 SW group 不参与普通前缀缓存，见 `prefix_cacheable`（`:1089-1093`）。本章的通用模拟保持默认 False。

## 动手跑：full vs sliding-window 块需求

### 运行命令与真实输出

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/10_hybrid_budget.py
```

脚本不启动引擎，但会真实调用 vLLM 0.35.0 的分组、页统一与 manager 方法。实测输出节选（第 1–2 节）：

```text
== 1. 3 层 full + 9 层 sliding-window：真实分组结果 ==
group 0: layers=3 manager=FullAttentionManager block_size=4 page_size=768 B reach=0 members=['full.0', 'full.1']...
group 1: layers=3 manager=SlidingWindowManager block_size=4 page_size=768 B reach=5 members=['sw.0', 'sw.3']...
group 2: layers=3 manager=SlidingWindowManager block_size=4 page_size=768 B reach=5 members=['sw.1', 'sw.4']...
group 3: layers=3 manager=SlidingWindowManager block_size=4 page_size=768 B reach=5 members=['sw.2', 'sw.5']...
单层 page_size=256 B；每 group 3 层 -> group page_size=768 B；组数=4

== 2. full vs sliding-window 的块需求（block_size=4, window=6） ==
    L | full_blk | sw_blk/each | hybrid_blk | hybrid_B | all_full_B | saving
    4 |        1 |           1 |          4 |     3072 |       3072 |   0.0%
    8 |        2 |           2 |          8 |     6144 |       6144 |   0.0%
   12 |        3 |           2 |          9 |     6912 |       9216 |  25.0%
   16 |        4 |           2 |         10 |     7680 |      12288 |  37.5%
   24 |        6 |           2 |         12 |     9216 |      18432 |  50.0%
   32 |        8 |           2 |         14 |    10752 |      24576 |  56.2%
per_layer_page=256 B, group_page=768 B, all_full_group_page=3072 B
```

输出里的 `members=[...]...` 只列出每组前两个成员并加省略号，`layers=3` 才是组内完整层数。

解释表中的数字：

- `full_blk = ceil(L / 4)`：full 层每 4 个 token 需要一个块。
- `sw_blk/each`：每个 SW 层持有的块数。W=6 时，保留 5 个已算 token；`L=12` 时只保留位置 7..11，落在块 1 与块 2 内，所以持 2 块；`L=16` 时保留位置 11..15，落在块 2 与块 3，仍是 2 块。
- `hybrid_blk` 是**所有 group 的块数之和**：1 个 full group 占 `full_blk`，3 个 SW group 各占 `sw_blk/each`。所以 `L=16` 时为 `4 + 3×2 = 10` 块。
- `hybrid_B = hybrid_blk × group_page = 10 × 768 = 7,680 B`；全 full 时 4 个 group 各占 4 块，共 `4 × 4 × 768 = 12,288 B`。
- 节省比例 `1 - hybrid_B / all_full_B`；`L=16` 时为 `1 - 10/16 = 37.5%`。

这不是理论上的「每个 SW 层省 5 个 token」：物理块粒度会让 SW 层在窗口刚跨块边界时多留部分块。L=8 时全 full 与 hybrid 都是 2 块/层，所以节省为 0%；L=4 时保留 3 个历史 token，仍需 1 块；直到序列变长、旧完整块多到能被释放，hybrid 的优势才显现。

### 逐 token 扫描：窗口外但块内保留的部分

脚本第 3 节逐长度展示 SW 的 skipped token、skipped block、持有槽位与「块内多留」：

```text
== 3. 滑动窗口逐 token 扫描：块粒度造成的窗口外保留 ==
    L | full_blk | skipped_tok | skipped_blk | sw_blk | sw_slots | 需要保留(W-1) | 块内多留
    1 |        1 |           0 |           0 |      1 |        4 |             1 |       3
    4 |        1 |           0 |           0 |      1 |        4 |             4 |       0
    5 |        2 |           0 |           0 |      2 |        8 |             5 |       3
    6 |        2 |           1 |           0 |      2 |        8 |             5 |       3
    7 |        2 |           2 |           0 |      2 |        8 |             5 |       3
    8 |        2 |           3 |           0 |      2 |        8 |             5 |       3
   10 |        3 |           5 |           1 |      2 |        8 |             5 |       3
   12 |        3 |           7 |           1 |      2 |        8 |             5 |       3
   16 |        4 |          11 |           2 |      2 |        8 |             5 |       3
```

这里要区分三层口径：

1. **`skipped_tok = max(0, L - (W-1))`**：逻辑上不在窗口内的已算 token 数。
2. **`skipped_blk = skipped_tok // block_size`**：这些 token 中能完整释放的块数。只有整块都在窗口之外才释放；窗口起点落在一个块中间时，该块仍必须保留。
3. **`sw_blk = ceil(L / block_size) - skipped_blk`**：当前持有的物理块数。它对应 `SlidingWindowManager.get_num_skipped_tokens` 的语义：`skipped_tokens = max(0, num_computed_tokens - num_retained_tokens)`，其中 `num_retained_tokens = W - 1 + extra_retained_tokens`（`single_type_kv_cache_manager.py:1317-1349`）。

`sw_slots = sw_blk × block_size`，`块内多留 = sw_slots - min(L, W-1)`。因此 `L=10` 时逻辑上要保留 5 个 token，物理上占了 8 个槽位；这不是 bug，而是块粒度下的内部碎片。它也是 Ch 02 所说「block size 在碎片与管理开销之间取舍」在 SW 层的具体表现。

### L=16 的 block id 分配与前缀命中

脚本第 4 节用连续块号模拟 `BlockPool` 的分配结果：

```text
== 4. L=16 的 block id 分配与 SW 前缀缓存边界 ==
group 0 (FullAttentionManager, 3 layers): blocks=4 ids=[0, 1, 2, 3]
group 1 (SlidingWindowManager, 3 layers): blocks=2 ids=[4, 5]
group 2 (SlidingWindowManager, 3 layers): blocks=2 ids=[6, 7]
group 3 (SlidingWindowManager, 3 layers): blocks=2 ids=[8, 9]
总 block id 数 = 10（full 4 + SW 3 组 × 2）
SW 前缀命中所需连续块 = cdiv(window-1, block_size) = cdiv(5, 4) = 2（只覆盖最近 5 个 token）
full 前缀命中在 L=16 时需要 4 个块
SW admission 上界（window=6, in_flight=4, max_model_len=64）= 4 块；稳态持有 = 2 块
```

物理池只有 10 个 block id 被这本账占用，而 group 1/2/3 的 9 个 SW 层各占 2 个块，并通过各自 group 的 block table 共享同一组块号。这说明 hybrid 内存管理不是「为每层单独分配」，而是「同一组多层共享一张 block table，把块 id 用模板重复到组内各层」。

前缀缓存方面，full 层要命中 L=16 的前缀，必须所有 4 个块都在缓存中；SW 层的目标阈值是最近的 `cdiv(W-1, B) = 2` 个连续满块（`SlidingWindowManager.find_longest_cache_hit`，`single_type_kv_cache_manager.py:1159-1242`，从右向左搜索并在凑够 `sliding_window_contiguous_blocks` 后截断；未达到阈值时源码也可能返回更短的连续命中，最终复用长度受 coordinator 对齐与原前缀条件约束）。这解释了为什么 SWA 层的缓存命中更宽松，也解释了 hybrid 前缀命中为什么需要各 group 的命中结果取协调，而不是单看 full 层。

## 页大小统一：`unify_kv_cache_spec_page_size`

### 为什么页大小必须相同

`BlockPool` 的 free queue 只认一个 block id 集合；`KVCacheCoordinator` 为每个 group 分配块时，都从这个共享池取块。如果 group A 的页大小是 512 B、group B 是 256 B，同一个 block id 在两个 group 中代表的字节数不同，回收与复用就无法用一个 free list 管理。因此 `vllm/v1/core/kv_cache_planning.py:214` 的 `unify_kv_cache_spec_page_size` 会把所有层的 `spec.page_size_bytes` 统一到最大值。

### 三种情形与真实输出

脚本第 5 节覆盖三类输入。运行输出（节选）：

```text
== 5. 页大小统一（unify_kv_cache_spec_page_size）与 Mamba ==
倍数页大小: before a=256 B b=512 B -> after a=512 B (block_size=8) b=512 B
非倍数补齐: a=256 B c=256 B (c block_size=2, padded=256)
Mamba 页: 原始=64 B -> 对齐后=256 B (state=64 B)
Mamba max_allocated_blocks_per_request: 无前缀缓存=1 有前缀缓存=2
```

对应源码规则（`kv_cache_planning.py:238-275`）：

1. **页大小是最大页的整数倍**：保持 `block_size` 不变，把较小页层的 `block_size` 乘以 `max_page_size // layer_page_size`。例：a 的 `block_size=4, page=256`，b 的 `block_size=4, page=512`；a 的块大小变为 8，页大小变为 512。这样同一逻辑 token 数与物理页覆盖关系在字节层面对齐，且不浪费 padding。
2. **非 MLA 的 attention 页大小不能整除最大页**：用 `page_size_padded=max_page_size` 把物理页补到最大页；读取时通过 strided view 跳过填充字节。例中 c 的 `block_size=2`、3 个 KV 头、head_dim 8、FP16，原始页为 `2 × 3 × 8 × 2 × 2 = 192 B`，不能整除最大页 256，故用 `page_size_padded=256` 补齐；原始有效字节仍由 `real_page_size_bytes` 表示。
3. **Mamba state 页**：`MambaSpec` 的页大小由 `shapes` 与 `dtypes` 共同决定，不随 `block_size` 缩放（`vllm/v1/kv_cache_interface.py:551-620`）。因此无法通过增大块大小对齐，只能给较小页 `page_size_padded` 补到最大页。脚本里 Mamba state 原始 64 B，经 `unify_kv_cache_spec_page_size` 补到 256 B。
4. **MLA 不能任意补齐**：`MLAAttentionSpec` 的稀疏读取按整 token 行索引，只允许按自身的 `alignment` 做行对齐，不能用任意最大页 padding。页大小不整除且不能补齐时抛 `NotImplementedError`。

### 故意改错：真实异常

脚本第 6 节触发四类错误，实测输出：

```text
== 6. 故意改错：真实异常 ==
sliding_window=0 -> ValueError: sliding_window must be positive, got 0
block_size=0 -> ValueError: divisor must be positive, got 0
max_admission block_size=0 -> ValueError: sliding_window and block_size must be positive
MLA 128 B vs attention 192 B 页大小不整除 -> NotImplementedError: Layer mla: page size is not divisible by the maximum page size and cannot be padded. Padding is only supported for non-MLA attention layers.
```

最后一条说明了一个实践中会遇到的配置组合：MLA 层（128 B 页）与普通 attention 层（192 B 页）放在同一 hybrid model 中，而两者页大小不互为整数倍时，v0.35.0 的页统一会失败。`get_kv_cache_groups` 捕获这个异常后会调用 `_try_get_full_allocation_fallback_groups`（`kv_cache_planning.py:659-695`）：只有模型同时含 MLA 与 SWA 层时，才尝试把 local 层提升为 full 分配并合并成单个 group（SWA 计算保持不变）；否则重新抛出 `NotImplementedError`。try/except 入口在 `kv_cache_planning.py:980-986`。

### Mamba 的前缀缓存与块数上界

Mamba 的每个 block 保存固定大小的 recurrent state，单一序列通常只占 1 个 block 保存「当前状态」；开启前缀缓存时，`MambaManager.max_allocated_blocks_per_request` 返回 `2 + num_speculative_blocks + num_prefill_checkpoint_blocks`（无前缀缓存时为 `1 + num_speculative_blocks`），见 `single_type_kv_cache_manager.py:1883-1896`。这也解释了脚本中「无前缀缓存=1、有前缀缓存=2」的输出：第二个块给前缀状态保存与恢复留出空间。Mamba 的 state 不按 token 线性增长，因此用「每请求最多多少块」而不是「每 token 多少块」来描述容量。

## 底层机制：分组、协调器与 manager 的职责链

### `get_kv_cache_groups`：从层配置到 group

`vllm/v1/core/kv_cache_planning.py:927` 的 `get_kv_cache_groups` 是入口，流程可以概括为：

```text
layer_configs (layer_name -> KVCacheLayerConfig)
        │
        ├─ 若 disable_hybrid_kv_cache_manager: unify_hybrid_kv_cache_specs()
        │
        ├─ 若 can_share_block_table(): 所有层一个 group
        │
        ├─ 尝试 block-outermost 的 packed groups（_get_packed_kv_cache_groups）
        │
        └─ 否则 unify_kv_cache_spec_page_size() + _get_kv_cache_groups_uniform_page_size()
                 │
                 └─ 再按 manager 类型/参数与页大小分组，必要时补齐层数
```

对于常规 hybrid 模型，走的是页统一 + uniform-page-size 分组。`_get_kv_cache_groups_uniform_page_size`（`kv_cache_planning.py:280-413`）重要假设是：每个 group 的页大小相同、每个 group 的层数相同；实现上先按「能否共享 block table」把层分成 bucket，再用最小层数作为 group size，把较大的 bucket 拆成多个等大小 group；若不规则，允许对最后一个 group 补 padding 层。3 full + 9 SW 的例子正是 `min(3,9)=3`，于是 9 个 SW 层被切成 3 个 3 层 group。

这里还有一个有趣的特例：若某只有 draft 的 bucket 是 sliding-window，且它会让目标模型 full 层的 padding 代价增大，代码会用 `_is_windowed_draft_bucket` 排除它，避免不必要的层数对齐开销（`:361-373`）。这属于 speculative decoding 场景的细节，先记住「group size 的选择是在 padding 与 group 数之间取舍」即可。

### `KVCacheCoordinator`：多 group 的统一门面

单类型模型只有一个 group，直接用 `UnitaryKVCacheCoordinator`；hybrid 模型有多个 group，用 `HybridKVCacheCoordinator`；无前缀缓存时用 `KVCacheCoordinatorNoPrefixCache`。选择逻辑在 `vllm/v1/core/kv_cache_coordinator.py:832-880`：

- `not enable_caching` → `KVCacheCoordinatorNoPrefixCache`（`:450`）；
- 只有一个 group → `UnitaryKVCacheCoordinator`（`:495`）；
- 多个 group → `HybridKVCacheCoordinator`（`:560`）。

`HybridKVCacheCoordinator` 的初始化会对所有参与前缀缓存的 group 检查 `block_size % hash_block_size == 0`（`kv_cache_coordinator.py:600-613`），否则 prefix hash 无法按统一粒度对齐。这保证了 Ch 08 的哈希链在 hybrid 模型里仍有准确定义的块边界。

### `SingleTypeKVCacheManager` 家族

`vllm/v1/core/single_type_kv_cache_manager.py` 里，`SingleTypeKVCacheManager`（`:48`）管理一类 KV cache 的块分配、释放、前缀查询；三个关键子类共享它的大部分基础设施：

| Manager | 源码位置 | 保留语义 | 每请求块数上界 |
|---|---|---|---|
| `FullAttentionManager` | `:879` | 保留全部 token | `ceil(max_model_len / block_size)` |
| `SlidingWindowManager` | `:1072` | 保留最近 `W-1 + extra` 个已算 token | `cdiv(min(W-1+extra+in_flight, max_model_len), B) + 1` |
| `MambaManager` | `:1852` | 固定 recurrent state | 无前缀缓存 `1+spec`，有前缀缓存 `2+spec` |

SW 的准入上界公式在 `single_type_kv_cache_manager.py:1108-1134`：

```python
# vllm/v1/core/single_type_kv_cache_manager.py:1122-1134（节选）
        params = config.params
        assert isinstance(params, SlidingWindowManager.Params)
        num_tokens = min(
            params.sliding_window
            - 1
            + params.extra_retained_tokens
            + max_in_flight_tokens,
            max_model_len,
        )
        # +1 because the sliding window may not start from the beginning of
        # the block. E.g. block size 4 and num_token 4 needs two blocks
        # [XXCD][EF] to store the 6-token window [CDEF].
        return cdiv(num_tokens, block_size) + 1
```

`+1` 不是随手加的余量：窗口起点可能落在块中间，需要多占一个块来覆盖窗口前段；注释给出的 `block_size=4`、6-token 窗口需要 2 块的例子就是最小构造。脚本用 `W=6, block_size=4, in_flight=4, max_model_len=64` 算出 `cdiv(5+4,4)+1 = cdiv(9,4)+1 = 3+1 = 4` 块，而稳态请求只持有 2 块：上界用于「chunked prefill 时尚未释放的在飞 token」与准入判断，不能当作稳态内存占用。

### SW 的 skipped token 与释放时机

`SlidingWindowManager.get_num_skipped_tokens` 的 docstring（`single_type_kv_cache_manager.py:1317-1349`）给出了 token 视角：

```text
sliding_window=4, num_computed_tokens=7
Tokens:   [ 0  1  2  3  4  5  6  7 ]
          | ---- computed -----|
                                  ^ next token to be computed
                        |-----------| sliding window for next token
          |--skipped---|
```

当前窗口包含 4..7，token 0..3 在下次 attention 中被跳过，所以 `get_num_skipped_tokens(7) = 4`。但块管理器知道块是 4 个 token 一块：当 `skipped_tokens=4` 时，块 0 整个可以释放；当 `skipped_tokens=5` 时，块 0 释放，块 1 还含有仍可能用到的 token，必须保留。这与前面 `skipped_blk = skipped_tok // block_size` 的模拟一致。

## Encoder cache：不是 KV cache 的另一本账

多模态模型（如 LLaVA 一类 vision-language model）还有一套 `EncoderCacheManager`，其源码在 `vllm/v1/core/encoder_cache_manager.py:25`。它与本章的 hybrid KV cache 管理有三点关键区别：

1. **缓存对象不同**：它缓存的是图像等 encoder 输出的 embedding（multimodal embeddings），不是每一层的 K/V。
2. **粒度不同**：docstring 明确写「以 individual multimodal input items 为单位，而不是 encoder tokens」（`:39-53`）；输入序列在图像 embedding 之间夹着的文本/break token 不计入 cache size。
3. **复用键不同**：按 multimodal 数据的 hash 共享相同图片的 embedding；同一张图在多个请求或不同处理阶段出现时可复用，不依赖 token 前缀链。

vLLM 0.35.0 还提供 `EncoderDecoderCacheManager`（`encoder_cache_manager.py:470`），用于 encoder-decoder 模型对 encoder KV 的管理；它与 language model 的 `KVCacheCoordinator` 分开。读源码时要留意：多模态请求同时存在「encoder cache（图片 embedding）」与「language model KV cache（由 `block_table` 管理的各层 KV）」，两者容量约束与生命周期不同，不能把 `encoder_cache_size` 当成 KV block 数。本章没有在本机启动多模态模型，以上为源码与源码 docstring 依据，未做多模态实测。

## 对比与取舍

| 选择 | 收益 | 代价 | 适用场景 |
|---|---|---|---|
| 全 full attention 统一管理 | 实现简单、单 group、单 block table | SW 层保留大量无用历史 token，浪费内存 | 纯 full attention 模型、极小序列 |
| Hybrid + 多 group | SW 层按窗口释放块，Mamba 按 state 持有；显著节省 KV | 需多 group 协调、前端页统一、前缀查询更复杂 | Gemma 2/3、GPT-OSS、Mamba 混合模型 |
| 页大小统一：倍数块 | 无 padding 浪费、保持原有 `block_size` 语义 | 不同组 block_size 不同，hash 对齐需满足整除 | 层间页大小成整数倍 |
| 页大小统一：padding | 支持非倍数 attention 与 Mamba | 物理页有内部 padding、有效容量下降 | 页大小不整除但非 MLA |
| `--disable-hybrid-kv-cache-manager` | 把 local/SW 层提升为 full，统一运算路径，降低实现复杂度 | 保留 KV 的量变多；计算上仍按 SW 执行 | 调试、兼容性、不会 OOM 的小模型 |

`unify_hybrid_kv_cache_specs`（`kv_cache_planning.py:698-723`）在 `--disable-hybrid-kv-cache-manager` 时会调用 `_promote_local_kv_cache_specs`（`:601`），把 local attention 层的 spec 改为 full，并打印 warning：hybrid KV cache manager 被禁用，因此不再享受「丢弃窗口外 KV」等节省内存的优化，但 SW 层的计算优化仍然保留。换句话说，这个开关省的是**实现分支与调度协调成本**，不是显存；如果模型本身 SW 层很多且上下文很长，打开它会让 KV 占用接近全 full。

页统一也有取舍：按倍数增大 `block_size` 不会浪费字节，但会让小页组的块粒度变粗，可能增加最后一个块的内部碎片和块表管理复杂度；padding 会让物理容量中出现未用字节，尤其 Mamba 的固定状态页需按最大页对齐时。v0.35.0 选择在 `unify_kv_cache_spec_page_size` 中尽量减少 padding，并把失败留给上层 fallback，这是在「通用性」与「极端配置可用性」之间的折中。

## 踩雷集锦

1. **错误直觉：v0.35.0 里有一个 `SlidingWindowSpec` 类，SW 的窗口大小存在 spec 上。** → 正确认识：v0.35.0 的 spec 家族只有 `KVCacheSpec`、`AttentionSpec`、`MLAAttentionSpec`、`MambaSpec` 等；`sliding_window` 存在 `SlidingWindowManager.Params`，由 `KVCacheLayerConfig.manager_config` 携带。读源码时若 grep 不到 `SlidingWindowSpec`，不要以为源码缺实现。

2. **错误直觉：sliding window 层的 KV 占用就是「窗口 token 数 × 每 token 字节」，不用考虑块边界。** → 正确认识：释放以完整块为单位，窗口起点落在块中间时整块必须保留。脚本中 `W=6, block_size=4, L=10` 时窗口只保留 5 个 token，却仍占 2 个块、8 个槽位。

3. **错误直觉：所有 SW 层可以合并成一个 group，层数越多越省管理开销。** → 正确认识：一个 group 共享一张 block table 且页大小等于「组层数 × 单层页」；若把 9 个 SW 层放一组，组页大小 2304 B 会与 3 层 full 组的 768 B 不一致，无法共用 `BlockPool`。脚本因此把它们拆成 3 个 3 层 group。

4. **错误直觉：SW 的准入上界 `max_admission_blocks` 就是稳态占用的块数，多出来的 `+1` 是冗余。** → 正确认识：上界包含 in-flight token 与窗口起点跨块的余量，用于 chunked prefill 期间尚未释放的块；稳态请求在窗口滑动后可能只持有 `cdiv(W-1, B)` 块。

5. **错误直觉：Mamba 层也按 token 线性增长，所以可以照搬 `ceil(L/block_size)` 计算。** → 正确认识：Mamba 的 state 是固定形状的 recurrent state，页大小由 `MambaSpec.shapes/dtypes` 决定，而非按 token 缩放；每请求通常只占 1 块状态（开启前缀缓存时按 `2 + spec + checkpoint` 上界）。

6. **错误直觉：`EncoderCacheManager` 管理的就是多模态模型的 KV cache，容量参数可以直接和 KV block 数互换。** → 正确认识：它缓存的是图片等 encoder 输出的 multimodal embeddings，粒度是输入项而非 encoder token，且按输入项 hash 共享；language model 的 KV cache 仍由 `KVCacheCoordinator` 按 block 管理。

## 进阶：再往深一层

### Hybrid 前缀缓存为什么需要 group 间交集

在纯 full 模型里，前缀命中长度由哈希链决定；在 hybrid 模型里，每个 group 的 manager 对「最长可复用前缀」的定义不同：

- full group 要求从序列开头起连续命中，直到第一个缺失块（链式哈希使后续全失效）。
- SW group 只要求尾部最近 `cdiv(W-1, B)` 个满块连续命中，甚至可以从窗口区域的中间开始查找。
- Mamba group 对 recurrent state 的检查点与可重放边界有独立规则。

所以 `HybridKVCacheCoordinator` 需要把各 group 的命中结果组合成一个请求级可复用长度，确保所有组都同意复用的前缀 token 数一致。读 `vllm/v1/core/kv_cache_coordinator.py` 的 hybrid 部分时，重点找「各 group 的 `find_longest_cache_hit` 如何取交集」以及 `block_size % hash_block_size` 对齐检查。

### Chunked prefill 与 SW 的交互

SW 层的块释放发生在 `allocate_slots` 每次处理 chunk 之前（`max_admission_blocks` 注释中提到 `remove_skipped_blocks` 在 chunk 的 `get_num_blocks_to_allocate` 之前运行）。这保证 chunked prefill 过程中，已被窗口覆盖过的旧块可以及时释放；但为了后续 chunk 的 attention 仍能读到窗口边界，必须保留「窗口起点所在块」以及尾部 extra retained token 所在的块。理解这一点后，就能解释为什么 SW 的 `max_admission_blocks` 依赖 `max_in_flight_tokens` 和 `max_model_len`：它必须为尚未完成的所有 chunk 预留足够的块。

### 稀疏/分页扩展与 packed groups

v0.35.0 的 `get_kv_cache_groups` 在 `can_share_block_table` 不成立时，会先尝试 `_get_packed_kv_cache_groups`（`kv_cache_planning.py:760`），支持非 uniform page size 的 block-outermost packing；这涉及 MoE/稀疏注意力等新路径。`HybridKVCacheCoordinator` 还支持 host group、DCP 分片、`host_resident` 组与 MLA 等复杂组合，约束比 toy 模型多得多。学习顺序建议是：先掌握本章的 uniform 页模型与 3 种 manager，再读 `kv_cache_planning.py` 的 fallback、packed 与 `host_resident` 与 `hisparse` 分支，避免一开始就陷入边角条件。

### 近似分组与 padding 的边界

`_approximate_gcd` 等辅助函数在 packed/块布局中用于减少 padding；而在 uniform 分组里，层数比例不规整会带来 padding 层。例如 `gpt-oss` 的 12 sw + 13 full，若 group size 取 12 会把 full 层补到 24 层，白白多占 full KV；代码启发式在 `max_num_layers < min_num_layers * 1.5` 时改用较大层数为 group size，以较少 padding 换取稍多 group。这是一项工程折中，具体数字应以你读到的 v0.35.0 源码与模型配置为准。

## 动手练习

1. 运行混合预算脚本，对 `L=12` 与 `L=16` 手算 `full_blk`、`sw_blk`、`hybrid_blk` 与 `saving`，并与脚本输出核对。

   ```bash
   .scratch/vllm-env/bin/python ml/vllm/code/10_hybrid_budget.py
   ```

2. 把脚本里的 SW 层数从 9 改为 6（比例 3 full : 6 SW），重新调用分组函数，预测 group 数与每 group 层数，并解释 `group_size` 如何由最小值决定。

3. 修改 `sliding_window` 从 6 到 4（`W-1=3`），重新观察 `L=10` 时 `sw_blk` 是否从 2 变成 2 或其他值，并说明「块内多留」如何随窗口变化。

4. 在测试里构造页大小 `a=256 B`、`b=768 B`，验证 `unify_kv_cache_spec_page_size` 将 a 的 `block_size` 变成 3 倍而无需 padding；再构造 `a=256 B`、`c=384 B`，验证 c 被 `page_size_padded=256` 补齐。

5. 运行 pytest，并故意把 `sw_blocks` 中的 `skipped_blocks` 改为按 `cdiv` 计算，观察哪些长度与独立 oracle 不一致。

   ```bash
   .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/10_hybrid_budget_tests.py
   ```

6. 阅读 `HybridKVCacheCoordinator` 的初始化断言，构造一个 `block_size=4`、`hash_block_size=8` 的非法组合，解释为什么它在前缀缓存开启时必须失败。

## 本章重点整理

- v0.35.0 的 KV cache 规格类：`KVCacheSpec`、`AttentionSpec`、`MLAAttentionSpec`、`MambaSpec`；SW 语义由 `SlidingWindowManager.Params` 表达，不是独立 spec 类。
- full 层保留全部 token；SW 层保留最近 `W-1+extra` 个已算 token，但因块粒度，物理持有块数可能比有效窗口多。
- `sw_skipped_tokens = max(0, num_computed - (W-1+extra))`；可释放块数为 `skipped_tokens // block_size`，窗口起点所在块不能释放。
- SW 前缀命中只需最近 `cdiv(W-1, block_size)` 个连续满块；full 前缀命中需要从开头起的整条链。
- SW 准入上界 `cdiv(min(W-1+extra+in_flight, max_model_len), block_size) + 1`，其中的 `+1` 处理窗口起点跨块与 chunked prefill 在飞 token。
- Mamba 的页大小由 state shapes/dtypes 决定，不能按 token 线性缩放；每请求块数上界来自 `MambaManager.max_allocated_blocks_per_request`。
- hybrid 分组要求所有 group 页大小一致；页统一优先倍增块大小，非倍数 attention 与 Mamba 用 padding，MLA 不能任意 padding。
- `HybridKVCacheCoordinator` 在缓存开启时要求每个可缓存 group 的 `block_size` 能被 `hash_block_size` 整除。
- `--disable-hybrid-kv-cache-manager` 会把 local/SW spec 提升为 full，省的是实现与调度复杂度，不省 KV 内存。
- `EncoderCacheManager` 缓存多模态输入项的 encoder embedding，与按 token/block 的 KV cache 是两套账。

## 自我检核

- [ ] 能说出 v0.35.0 中 full、SW、MLA、Mamba 分别由什么 spec 和什么 manager 表达；能解释为什么没有 `SlidingWindowSpec`。
- [ ] 给定 `L=16, W=6, B=4`，能算出 full 块数、SW 持有块数、skipped token/block 与「块内多留」槽位数。
- [ ] 能解释为什么 3 full + 9 SW 会形成 4 个 group，而不是 2 个 group；说出页大小一致与层数对齐各起什么作用。
- [ ] 能推导 `max_admission_blocks` 的公式，并解释其中的 `+1` 与 `max_in_flight_tokens` 分别解决什么问题。
- [ ] 能说明 `unify_kv_cache_spec_page_size` 在「页大小整除」「非整除非 MLA」「Mamba」「MLA」四种情况下各自做什么。
- [ ] 能说出 MLA 页大小无法整除时抛出的异常类型，以及上层可能采取的 fallback。
- [ ] 能解释 `prefix_cacheable`、`bounded_replay`、`rebuilt_by_replay` 对 SW group 参与前缀缓存的影响（源码口径）。
- [ ] 能区分 `Sw` 层的「有效窗口 token」与「物理持有槽位」，并解释为什么释放以整块进行。
- [ ] 能说明 `--disable-hybrid-kv-cache-manager` 是否节省 KV 内存，为什么文档说它仍保留 SW 计算优化。
- [ ] 能说出 `EncoderCacheManager` 的缓存粒度、共享键与容量语义，不会把它与 KV block 混为一谈。
- [ ] 能指出 `HybridKVCacheCoordinator` 的块对齐断言，以及不满足时为什么前缀命中不可靠。

## 延伸阅读

- **[vLLM v0.35.0 设计文档：Hybrid KV Cache Manager（早期设计）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hybrid_kv_cache_manager.md)**：读哪里——文档开头的过期警告、single memory pool、page size 与 Case 1–5、prefix caching 的 full/SW 差异；能学到什么——hybrid 管理的原始设计动机与图示；前提——文档自述基于旧 commit、仍处早期阶段，读完后以本章与 v0.35.0 源码的类名/行为为准。
- **[Gemma 2: Improving Open Language Models at a Practical Size（arXiv:2408.00118）](https://arxiv.org/abs/2408.00118)**：读哪里——模型架构中 alternating local/global attention 与 sliding window 的描述；能学到什么——为什么真实模型会在层间交错 full 与 SW，以及窗口/全局比例怎样影响内存账本；前提——先读本章的 full vs SW 块表，再对照模型的层配置。
- **[Gemma 3 Technical Report（arXiv:2503.19786）](https://arxiv.org/abs/2503.19786)**：读哪里——架构章节对 5:1 local/global attention 模式与长上下文的说明；能学到什么——现代混合注意力模型的层比例如何落到 `KVCacheGroup` 分组与页统一；前提——了解 Gemma 2 的基本结构，关注 spec 与 manager 的分离。
- **[Mamba: Linear-Time Sequence Modeling with Selective State Spaces（arXiv:2312.00752）](https://arxiv.org/abs/2312.00752)**：读哪里——状态空间模型与传统 attention 在序列状态上的差异；能学到什么——为什么 Mamba 用固定形状 state 而不是逐 token 增长的 KV cache；前提——会读基本线性代数与状态空间递推，再对照 `MambaSpec` 的 shapes/dtypes。
- **[vLLM v0.35.0 源码：KV cache 规划与页统一](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_planning.py)**：读哪里——`unify_kv_cache_spec_page_size`、`_get_kv_cache_groups_uniform_page_size`、`get_kv_cache_groups` 与 fallback；能学到什么——从层配置到 group 与页对齐的真实分支；前提——先读本章脚本与 `KVCacheLayerConfig`/`KVCacheGroup` 定义。
- **[vLLM v0.35.0 源码：EncoderCacheManager](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/encoder_cache_manager.py)**：读哪里——类 docstring 的粒度与共享说明、`allocate`/`free` 逻辑；能学到什么——多模态 encoder embedding 缓存与 KV cache 的边界；前提——了解多模态模型中 encoder 与 decoder 的分工，本机未启动多模态模型，仅作源码阅读（`guided`）。

→ [Ch 11 — KV cache 初始化与容量规划](./11-kv-capacity-planning.md)
