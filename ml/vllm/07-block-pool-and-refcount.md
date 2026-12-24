# Ch 07 — BlockPool 与引用计数：块的分配、共享与回收

> **目标**：理解 `BlockPool` 如何管理物理块的生命周期：`get_new_blocks` 怎么取块、`free_blocks` 怎么还块、`touch` 怎么处理前缀命中的共享、`_maybe_evict_cached_block` 什么时候驱逐，以及引用计数（refcount）为什么是共享块的命脉。读完后你能画出块在 FREE / ALLOCATED / CACHED_FREE / CACHED_IN_USE 之间的状态机，并解释 vLLM 在重复 free 或超分配时的真实行为。

> **环境**：vLLM 0.35.0（V1 引擎，CPU wheel），Python 3.14.4。本章脚本 `ml/vllm/code/07_block_lifecycle.py` 同时运行纯 Python 状态机和真实的 `vllm.v1.core.block_pool.BlockPool`，不启动引擎模型。

## 为什么需要这个？

[Ch 06 — 分页内存模型](./06-paged-memory-model.md) 只解决了「怎么翻译地址」：逻辑块 → 块表 → 物理块 → slot。它留下三个问题没有回答：

1. **物理块从哪来？** 一块被分配后，什么时候能再给别的请求？
2. **共享时谁负责释放？** 请求 A 和请求 B 的块表都指向物理块 17，如果 A 结束就把 17 放回空闲队列，B 还在读它，数据会被覆盖。
3. **前缀缓存里的块到底算不算空闲？** 块内容还在、能被命中，但已经没有请求引用它；它应该优先被复用，还是优先被淘汰？

这三个问题都指向同一个抽象：**块池（BlockPool）**。它把物理块看成一种需要计数的资源，用引用计数（reference count，简称 refcount，字段 `ref_cnt`）记录「当前有多少个活跃请求在使用它」，用空闲队列（free queue）维护可分配/可淘汰的顺序，用哈希索引（`cached_block_hash_to_block`）支持前缀缓存命中。

先对比两种朴素做法，就能理解为什么不能只用一个空闲列表：

- **只维护空闲列表、不计数**：请求 A 释放块 17 时直接入队；请求 B 仍在使用它，下一轮分配就可能把 17 给请求 C，B 的 KV 被覆盖。要避免这一点，释放时得遍历所有请求的块表查是否还被引用，复杂度与错误率都高。
- **完全不缓存、释放即可复用**：每次请求结束立刻把块的 hash 清掉，前缀缓存命中率归零；多轮对话、系统提示复用、few-shot 共享前缀都没有收益。

`BlockPool` 的做法是两者结合：**refcount 决定「现在能不能被覆盖」；hash 决定「空闲后还能不能被命中」**。一个块可以 `ref_cnt == 0`（没有请求正在用，在空闲队列里）但仍然带着 `block_hash`（可被新请求命中）。这就是它状态机里最关键的一格。

## 先建立直觉

把每个物理块想成一个带标签的储物格：

- `ref_cnt` 是「正在使用这个格子的请求数」；
- `block_hash` 是「格子里的东西的内容指纹」，只有格子装满时才贴标签；
- 空闲队列决定「要先腾哪一格」。

四个状态（加上保留的 null 块）可以画成：

```
              get_new_blocks(n)                cache_full_blocks()
     FREE ───────────────────────► ALLOCATED ─────────────────────► CACHED_IN_USE
      ▲                              ▲                                 │
      │ free_blocks() 无 hash         │                                 │ free_blocks()
      │ prepend 到队头（LIFO）         │ evict 清 hash                    │ 有 hash，append 到队尾
      │                              │                                 ▼
      └──────────────────────────────┴─────────────────────────── CACHED_FREE
                                 get_new_blocks(n) 从队头弹出          │
                                                                       │ touch()：remove、ref 0→1
                                                                       ▼
                                                                 回到 CACHED_IN_USE
```

五条转移分别由这些调用触发：

- **FREE → ALLOCATED**：`get_new_blocks(n)` 从队头取块；没有 hash 的块在释放时被 `prepend` 到队头，期望近期再次用到，利于 GPU/CPU 缓存局部性。
- **ALLOCATED → FREE**：请求释放尚未满块/未缓存的块，`free_blocks()` 把 `ref_cnt` 减到 0 并放回队头。
- **ALLOCATED → CACHED_IN_USE**：完整满块登记哈希，`cache_full_blocks()` 写入 `block_hash`，但引用仍在（`ref_cnt > 0`）。
- **CACHED_IN_USE → CACHED_FREE**：最后一个引用释放，`free_blocks()` 把带 hash 的块 `append` 到队尾（近似 LRU）。
- **CACHED_FREE → ALLOCATED**：`get_new_blocks(n)` 从队头弹出时调用 `_maybe_evict_cached_block` 清掉 hash，再作为新块分配；**CACHED_FREE → CACHED_IN_USE** 则由新请求命中后 `touch()` 完成（从队列 `remove` 并置 `ref_cnt=1`）。若块已在 `CACHED_IN_USE`，再次命中只增加 `ref_cnt`，状态不变。

这里有两个方向相反的顺序：无 hash 的 `FREE` 块从队头复用（LIFO），带 hash 的 `CACHED_FREE` 块从队尾排队等待淘汰（近似 LRU）。但真正决定缓存块何时驱逐的是「它何时被分到队头」；只要还有未缓存的空闲块排在前面，缓存块就暂时不会被淘汰。

状态与字段的对照：

| 状态 | `ref_cnt` | `block_hash` | 在 `free_queue` 中 | 含义 |
| --- | --- | --- | --- | --- |
| `NULL` | 0（不维护） | 无 | 否 | `block_id=0` 的保留占位块，永不缓存、永不分配 |
| `FREE` | 0 | `None` | 是 | 干净空闲块；下次分配优先从队头拿 |
| `ALLOCATED` | ≥1 | `None` | 否 | 活跃使用中，尚未满块/未进缓存 |
| `CACHED_FREE` | 0 | 有 | 是（队尾段） | 内容可被前缀命中，但当前无请求引用；被分配时驱逐 |
| `CACHED_IN_USE` | ≥1 | 有 | 否 | 内容满块且进缓存，同时有请求在用；可被其他请求命中并 `touch` |

## BlockPool 在 V1 里的位置

`BlockPool` 定义在 `vllm/v1/core/block_pool.py:107`。它不直接参与调度决策，而是被 `KVCacheCoordinator` 创建并交给各个 `SingleTypeKVCacheManager` 共享。`vllm/v1/core/kv_cache_coordinator.py:110-125` 里可以看到：

```python
# vllm/v1/core/kv_cache_coordinator.py:110-125（节选）
self.block_pool = BlockPool(
    num_gpu_blocks=kv_cache_config.num_blocks,
    enable_caching=enable_caching,
    hash_block_size=hash_block_size,
    enable_kv_cache_events=enable_kv_cache_events,
    metrics_collector=metrics_collector,
    num_hash_lookahead_tokens=num_hash_lookahead_tokens,
)
```

`BlockPool.__init__`（`vllm/v1/core/block_pool.py:129` 起）建立四份核心状态：

```python
# vllm/v1/core/block_pool.py:147-165（节选）
self.blocks: list[KVCacheBlock] = [
    KVCacheBlock(idx, pool=self._weak_self) for idx in range(num_gpu_blocks)
]
self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)
self.cached_block_hash_to_block: BlockHashToBlockMap = BlockHashToBlockMap(
    self.blocks
)
...
self.null_block = self.free_block_queue.popleft()
self.null_block.is_null = True
```

四个决定值得记住：

- **块对象在初始化时一次性创建**（`range(num_gpu_blocks)`），运行期不再新建 `KVCacheBlock`。这避免了每次分配时的 Python 对象分配开销，也让块身份稳定（见 `docs/design/prefix_caching.md` 的 Data Structure 一节）。
- **空闲队列用双向链表**（`FreeKVCacheBlockQueue`，`vllm/v1/core/kv_cache_utils.py:248`），指针直接存在 `KVCacheBlock.prev_free_block` / `next_free_block` 上。
- **哈希索引是 `BlockHashToBlockMap`**（`vllm/v1/core/block_pool.py:38`），单独记录「哈希 → 块 id」；块本身不持有哈希表。
- **`block_id=0` 被保留为 null block**：初始化时先从空闲队列 `popleft()` 出来并置 `is_null=True`。所以 `num_gpu_blocks=N` 时可用块是 `N-1` 个。`get_usage()`（`:937-948`）的公式 `1 - free / (num_gpu_blocks - 1)` 也是扣掉这个 null 块后的比例。

如果 `N=5`，真实 `BlockPool(num_gpu_blocks=5, enable_caching=True, hash_block_size=4)` 的初始队列是 `[1, 2, 3, 4]`，空闲块数 4。本章脚本的真实输出会显示这一点。

## 引用计数：共享块的生命线

`ref_cnt` 的规则可以总结为三句话：

1. **分配时置 1**：`get_new_blocks(n)` 取出的每个块，在返回前 `block.ref_cnt = 1`（`:714-715` 的 `assert block.ref_cnt == 0` 之后 `block.ref_cnt = 1`；带 metrics 的分支在 `:706-707`）。
2. **命中共享时 +1**：`touch(blocks)`（`:788-806`）对每个块：如果 `ref_cnt == 0`（它当时在空闲队列里），先 `free_block_queue.remove(block)` 把它从队列摘掉；然后 `ref_cnt += 1`。如果它本来就被别人用着（`ref_cnt > 0`），只做加一。null 块直接跳过，因为它的 `ref_cnt` 不维护。
3. **释放时 -1，归零才回队列**：`free_blocks(ordered_blocks)`（`:812`）逐个 `block.ref_cnt -= 1`；只有变成 0 的块才按「是否有 hash」决定放队头还是队尾。

按这些规则，两条请求共享同一块 prefix 时，生命周期是：

```
请求 A 分配块 7，ref=1，填满后 cache_block(hash) → CACHED_IN_USE
请求 B 命中同一 hash：get_cached_block 返回块 7；touch → ref=2
请求 A 结束：free_blocks → ref=1（仍在用，不回队列）
请求 B 结束：free_blocks → ref=0，hash 仍在 → 放队尾 CACHED_FREE
之后某次分配把它从队头弹出 → _maybe_evict_cached_block 清 hash → ref=1
```

**共享块在 `ref_cnt > 1` 时不能写**。`BlockPool.is_block_writable()`（`vllm/v1/core/block_pool.py:808-810`）的定义是：

```python
def is_block_writable(self, block: KVCacheBlock) -> bool:
    """Return whether a block can be mutated by its sole owner."""
    return not block.is_null and block.ref_cnt == 1 and block.block_hash is None
```

这个条件比「`ref_cnt == 1`」更严格：**一个已经进缓存的块，即使只有当前请求在用（`ref_cnt == 1`），也不能原地写**，因为它可能被其他请求通过 `get_cached_block` 看到（在它被分配之前曾是 CACHED_FREE）。要往满块后追加 token，调度器会分配新块，而不是改写已缓存的满块。这条约束是前缀缓存不需要写时复制（Copy-on-Write）就能保证正确性的基础：**已经缓存的内容保持不可变**。

`cache_full_blocks()`（`vllm/v1/core/block_pool.py:203`）会在请求的块被填满时，把这些块写入 `cached_block_hash_to_block`。同一请求里已经缓存的块用 `num_cached_blocks` 标记，函数只处理 `blocks[num_cached_blocks:num_full_blocks]`，并跳过 `is_null` 或被 `block_mask` 屏蔽的块。哈希本身由 `Request` 在创建和追加 token 时算好（`request.block_hashes`），`cache_full_blocks` 只负责登记，不负责算链——这是 Ch 08 的内容。

## 空闲队列：FreeKVCacheBlockQueue 为什么用双向链表

`FreeKVCacheBlockQueue` 在 `vllm/v1/core/kv_cache_utils.py:248`。它的类文档写了两条排序规则，读源码时很值得逐字对照：

1. 最近最少使用（LRU）的块在队头；
2. 如果两个块最后访问时间相同（同一个序列分配的），**哈希 token 更多（块链更靠后）的排在队头**，先被淘汰。

实现上它自己维护 `num_free_blocks`，操作的是块上的 `prev_free_block` / `next_free_block`，并加上 `fake_free_list_head` / `fake_free_list_tail` 两个哨兵节点减少边界分支。关键方法：

| 方法 | 作用 | 复杂度 | 谁调用 |
| --- | --- | --- | --- |
| `popleft()` / `popleft_n(n)` | 从队头取块 | O(1) / O(n) | `BlockPool.get_new_blocks` |
| `remove(block)` | 从队列中间摘掉一个块 | O(1) | `BlockPool.touch`、`deprioritize_blocks` |
| `prepend(blocks)` / `prepend_n` | 放到队头（优先复用） | O(k) | `free_blocks` 的无 hash 块 |
| `append(block)` / `append_n` | 放到队尾（LRU 淘汰） | O(k) | `free_blocks` 的带 hash 块 |
| `insert_before_cached(blocks)` | 插在队尾缓存段之前 | O(k) | `deprioritize_blocks`（把块降级到缓存块前） |

为什么不用 Python 的 `collections.deque`？`deque` 的 `remove(x)` 需要按值查找，复杂度 O(n)，而 `touch` 在每次前缀命中时都要把块从队列中间摘出来；最坏情况下每个 prefix 块都做一次线性扫描。vLLM 用双向链表把 `remove` 做到 O(1)，代价是队列逻辑写在 `KVCacheBlock` 的两个字段上，模块边界更紧（注释里明确说这两个属性「只应由 `FreeKVCacheBlockQueue` 操作」）。

### 释放顺序为什么是逆序

`KVCacheManager.free()`（`vllm/v1/core/kv_cache_manager.py:693-702`）的文档写明「按逆序释放，使尾部块在启用缓存时先被淘汰」。原因在 `free_blocks()` 的入队规则：

- 一个请求的块按分配顺序是 `[b0, b1, b2, ..., bk]`；`bk` 是最后一块，哈希覆盖的 token 最多，最不可能被其他请求复用。
- 若按分配顺序调用 `free_blocks([b0, b1, ...])`，带 hash 的块会按顺序 `append`，于是 `b0` 排在缓存段最前面，最先被淘汰——恰好淘汰了最可能被复用的前缀块。
- 反过来调用 `free_blocks(reversed(blocks))`，`bk` 先 append 到队尾段，等前面所有块被分配后才轮到它，但它在缓存段内部是**第一个**被弹出的：先淘汰尾部块，保留前缀块。

脚本里 `pool.free_blocks(list(reversed(a_blocks)))` 后队列是 `[3, 4, 2, 1]`：无 hash 的 3、4 在队头；有 hash 的块 2（更深的尾部块）排在块 1 前，所以它先被淘汰。`docs/design/prefix_caching.md` 的 Free 一节有同一规则的图示。

## 动手跑：07_block_lifecycle.py

运行：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/07_block_lifecycle.py
```

脚本分两半：`SimBlockPool` 是纯 Python 状态机，带 `verify()` 不变量检查；`demo_real()` 用真实 `BlockPool` 回放同一组操作。先看模拟部分的真实输出（节选）：

```text
-- A 逆序释放后：uncached 在队头，cached 追加到队尾（更深的尾块 2 排在块 1 前） --
queue: [3, 4, 2, 1]
  block 0: state=NULL          ref_cnt=0 hash=-
  block 1: state=CACHED_FREE   ref_cnt=0 hash=hA0
  block 2: state=CACHED_FREE   ref_cnt=0 hash=hA1
  block 3: state=FREE          ref_cnt=0 hash=-
  block 4: state=FREE          ref_cnt=0 hash=-

-- B 命中 hA0 后 touch，再分配 1 块 --
queue: [4, 2]
  block 0: state=NULL          ref_cnt=0 hash=-
  block 1: state=CACHED_IN_USE ref_cnt=1 hash=hA0
  block 2: state=CACHED_FREE   ref_cnt=0 hash=hA1
  block 3: state=ALLOCATED     ref_cnt=1 hash=-
  block 4: state=FREE          ref_cnt=0 hash=-

-- B/C 释放后：cached 块 1、2 依次排队（块 1 更早释放，先被淘汰） --
queue: [4, 1, 2]
...

-- 分配 2 块：拿到 FREE 的 4 与 CACHED_FREE 的 1（1 被 evict hA0） --
queue: [2]
  block 1: state=ALLOCATED     ref_cnt=1 hash=-
  block 2: state=CACHED_FREE   ref_cnt=0 hash=hA1
...
未缓存块 LIFO 复用：释放顺序 3 -> 4，下一次分配到 4
```

逐段解读：

- **初始化**：5 块中 0 是 null，空闲 `[1,2,3,4]`。分配 2 块得到 1、2，写入 `hA0`/`hA1` 后逆序释放，队列变为 `[3,4,2,1]`。
- **命中与 touch**：B 命中 `hA0`（块 1），`touch` 把块 1 从 `free_queue`（当时是 `[3,4,2,1]`）中 `remove` 掉，`ref_cnt` 变为 1，队列变 `[3,4,2]`。随后 B 分配 1 块拿 3，队列 `[4,2]`。块 1 已不在队列里，不会被分配给别人。
- **CACHED_FREE 的淘汰**：另一请求 C 命中 `hA1`（块 2），随后 B、C 释放后块 1、2 回到队尾（`[4,1,2]`）。下一次 `get_new_blocks(2)` 从队头取 4（FREE）和 1（CACHED_FREE）；取 1 时触发 `_maybe_evict_cached_block`，清掉 `hA0`，再置 `ref_cnt=1`。块 2 的 `hA1` 仍在缓存中。
- **LIFO 复用**：未缓存的块 3 先释放、4 后释放，`prepend` 使 4 排在 3 前，所以下一次分配拿到 4。这与缓存块的 FIFO/LRU 行为相反，是源码 `free_blocks()` 里两组列表（`blocks_to_evict_first` / `blocks_to_evict_last`）的直接结果。
- **错误用例**：超分配得到 `ValueError: Cannot get 99 free blocks from the pool`；模拟层的重复 free 被显式 `RuntimeError: double free: block 3 has ref_cnt=0` 拦住，且 `verify()` 确认状态仍一致。

再看真实 `BlockPool` 的回放输出（节选）：

```text
====== 2. 真实 BlockPool 回放（vllm 0.35.0，5 块）======
初始化: num_gpu_blocks=5, null_block_id= 0 num_free= 4 queue= [1, 2, 3, 4]
get_new_blocks(2) -> [1, 2] queue= [3, 4]
cache_full_blocks 后: block_hash_num_tokens= [4, 8]
free_blocks(reversed) -> queue= [3, 4, 2, 1]
get_cached_block(h0) -> [1] touch 后 ref_cnt= 1 queue= [3, 4, 2]
再 get_new_blocks(3) -> [3, 4, 2] queue= []
h0 仍命中: True | h1 已被 evict: True

-- 真实错误：超分配 --
ValueError: Cannot get 10 free blocks from the pool

-- 真实错误：重复 free（没有即时检查，后面才炸）--
重复 free 后: block_id= 1 ref_cnt= -1 get_num_free_blocks()= 2 queue= [1, 2]
下一次 get_new_blocks(1) 才触发 AssertionError（assert block.ref_cnt == 0）
```

真实 `BlockPool` 用 `cache_full_blocks`（传入 `SimpleNamespace(block_hashes=[h0, h1])` 作为 request，`num_cached_blocks=0, num_full_blocks=2`）登记哈希后，`block_hash_num_tokens` 分别是 4 和 8，对应两个满块覆盖 4、8 个 token。随后 `touch` 把块 1 从队列里摘掉；再分配 3 块时，队头是 3、4（未缓存），第三个弹出的是 2（CACHED_FREE），于是 `h1` 被驱逐，而正在被请求使用的块 1 和它的 `h0` 保留。这个「共享块在用时不被驱逐，未共享的缓存块先走」的行为，就是对 `ref_cnt` 与队列位置共同作用最直观的展示。

最后是重复 free 的真实后果，也是本章最值得记的一条：`BlockPool.free_blocks` **没有**检查 `ref_cnt <= 0`；它在 `vllm/v1/core/block_pool.py:838` 直接做 `block.ref_cnt -= 1`。因此重复释放会把 `ref_cnt` 变成 `-1`，`get_num_free_blocks()` 仍显示 2、队列里块 1 仍在（`[1, 2]`），看起来「没坏」；等到下一次 `get_new_blocks(1)` 弹出块 1 时，才在 `vllm/v1/core/block_pool.py:714` 的 `assert block.ref_cnt == 0` 崩溃。这是典型的「错误被延迟暴露」：调用方不变量被破坏后，错误会在无关的时刻以断言出现，调试时应优先怀疑上层有重复 free 或错误 `touch`。

## 底层机制：cache_full_blocks 与缓存表

前缀缓存的登记发生在 `cache_full_blocks()`（`vllm/v1/core/block_pool.py:203`）。它的签名和关键行：

```python
# vllm/v1/core/block_pool.py:203-270（节选）
def cache_full_blocks(
    self,
    request: Request,
    blocks: list[KVCacheBlock],
    num_cached_blocks: int,
    num_full_blocks: int,
    block_size: int,
    kv_cache_group_id: int,
    block_mask: list[bool] | None = None,
) -> None:
    if num_cached_blocks >= num_full_blocks:
        return
    new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
    ...
    for i, blk in enumerate(new_full_blocks):
        if blk.is_null or (block_mask is not None and not block_mask[i]):
            continue
        block_hash = new_block_hashes[i]
        ...
        block_hash_with_group_id = BlockHashWithGroupId(block_hash + group_suffix)
        ...
        self._insert_block_hash(
            block_hash_with_group_id,
            blk,
            num_tokens=num_hash_tokens,
        )
```

几个细节：

- **只缓存满块**。`num_full_blocks` 由调用方（`KVCacheManager.allocate_slots` 的 `cache_blocks`）按已 commit 的 token 数算出；部分块不会进哈希表。这也是 Ch 08 里「只缓存 full block」在代码中的落点。
- **每个 KV cache group 都有独立的哈希键**：`block_hash + group_suffix`（`make_block_hash_with_group_id`），因为不同 group 的块可能 block_size 不同或内容布局不同；查缓存时要对 `kv_cache_group_ids` 里的每个组都命中才算命中（`get_cached_block`，`:175-201`）。
- **null / masked 块跳过**：滑动窗口或 Mamba 中永远不会作为前缀命中边界的块不写入缓存表，减少无效条目还避免错误复用。
- **`_insert_block_hash`（`:641-661`）不检查重复内容**：如果哈希表里已经有同一个键，`BlockHashToBlockMap.insert()`（`:78-83`）把新块 id 记进 `_dup_ids`，`_cache` 仍指向第一次插入的块。`get_one_block()`（`:66-69`）返回 `_cache` 里记录的块 id；`pop()`（`:84-98`）弹出一个 id 时，如果弹的是主 id，就从 `_dup_ids` 里取下一个成为新的主 id。
- **驱逐时 `_maybe_evict_cached_block`（`:765-786`）** 调用 `_remove_cached_block_hashes`（`:605-624`）把该块从所有哈希条目里摘掉并 `block.reset_hash()`；如果块没有任何哈希条目（从未满块或已被驱逐），则 `_maybe_evict_cached_block` 返回 `False`。`get_new_blocks` 在 `block.block_hash is not None` 时调用它（`:712-713`），所以驱逐动作发生在「块被重新分配」的时刻，而不是「进入空闲队列」的时刻。

为什么不立即驱逐？因为块刚释放时（`ref_cnt` 刚变 0）往往还会被连续到达的请求命中；如果释放即清 hash，前缀缓存几乎只能命中「同时活跃」的请求，多轮请求间的复用就消失了。**延迟驱逐**让空闲块同时扮演「可淘汰缓存」的角色，直到真正要被复用才让位。这是 `CACHED_FREE` 这个状态存在的全部意义。

### BlockHashToBlockMap 的重复块语义

`BlockHashToBlockMap`（`vllm/v1/core/block_pool.py:38-105`）不是简单的 `dict[hash] -> block_id`。它的注释（`:47-53`）解释了两个设计点：**不去重**，以及**只保存 block id 而不保存块对象引用**。实现上：

```python
# vllm/v1/core/block_pool.py:56-98（节选）
def __init__(self, blocks: list[KVCacheBlock]):
    self._blocks = blocks
    self._cache: dict[BlockHashWithGroupId, int] = gc_untrack({})
    self._dup_ids: dict[BlockHashWithGroupId, dict[int, None]] = {}

def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
    block_id = self._cache.get(key)
    return None if block_id is None else self._blocks[block_id]

def insert(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> None:
    block_id = self._cache.setdefault(key, block.block_id)
    if block_id != block.block_id:
        self._dup_ids.setdefault(key, {block_id: None})[block.block_id] = None

def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
    dup_ids = self._dup_ids.get(key)
    if dup_ids is None:
        if self._cache.get(key) != block_id:
            return None
        del self._cache[key]
    else:
        if dup_ids.pop(block_id, False) is False:
            return None
        self._cache[key] = next(iter(dup_ids))
        if len(dup_ids) == 1:
            del self._dup_ids[key]
    return self._blocks[block_id]
```

读法：`_cache[key]` 存 `key` 的主块 id；同一 `key` 再有新块插入时，`_cache` 不变，新块 id 进 `_dup_ids[key]`（一个保持插入顺序的 dict，当作有序集合用）。`get_one_block` 总返回主块；`pop(key, block_id)` 若弹出主块，就把 `_dup_ids` 里下一个 id 提升为新的 `_cache[key]`。这解释了 `docs/design/prefix_caching.md` 里「重复块」为什么会存在，以及重复块被驱逐时缓存表仍然保持可用的原因：共享同一 hash 的两个块互相备份，只要还有一个没被弹出，后续请求就能继续命中。

为什么不在 `insert` 时发现重复就丢弃新块？因为 V1 的块表是 append-only 的（Ch 06 底层机制）：当前请求已经按新块 id 写好了块表和 slot_mapping，临时把它的块表项改成旧块 id 会破坏 append-only 与正在进行的计算。让重复块留在缓存表里、等到释放自然回收，是更小的复杂度代价。

### 脚本里的不变量检查覆盖了什么

`SimBlockPool.verify()` 在每次操作后检查三条：

1. 非 null 且 `ref_cnt > 0` 的块不在 `free_queue`；
2. 非 null 且 `ref_cnt == 0` 的块一定在 `free_queue`；
3. `free_queue` 没有重复项，且长度等于按 `ref_cnt == 0` 统计出的空闲块数。

这三条把「引用计数」与「队列位置」绑在一起：任何只改了 `ref_cnt` 却忘了 `remove`/入队的实现错误都会在下一步被 `AssertionError` 抓住。真实 `BlockPool` 不会在每个操作后跑这么重的检查（性能原因），而是依赖调用方不变量和局部 `assert`（如 `get_new_blocks` 里的 `assert block.ref_cnt == 0`）。这也解释了为什么真实代码的重复 free 能潜伏到第二次分配才暴露：它没有像 `SimBlockPool` 这样在 `free_blocks` 入口做 `ref_cnt <= 0` 的防御检查。写自己的 KV 管理器或改动调度逻辑时，这类检查的成本在测试阶段完全可以接受，值得保留。

## 对比与取舍

| 设计选择 | vLLM 的做法 | 替代方案 | 取舍 |
| --- | --- | --- | --- |
| 共享生命周期 | 显式 `ref_cnt` 计数 | 标记-清除（mark-sweep）遍历所有请求块表 | 计数 O(1) 精确；代价是每个调用点都必须成对 `touch`/`free`，出错（如重复 free）不会立即报错 |
| 空闲顺序 | 双向链表，无 hash 队头 LIFO、有 hash 队尾 FIFO/LRU | `deque` 或数组 | 链表 `remove` O(1)，避免命中时 O(n) 查找；代价是指针字段与手工链表逻辑 |
| 缓存驱逐时机 | 延迟到 `get_new_blocks` 弹出时 | 释放时立即清 hash | 空闲块可继续命中，提高复用；代价是哈希表保留更多条目，且驱逐时要做清理 |
| 共享块写入 | 已缓存块不可写（`is_block_writable` 要求 hash 为 None） | 写时复制（COW） | 不需要为共享块复制 KV，节省显存；代价是满块后必须分配新块而不是原地追加 |
| 队列维护 | 块内嵌 `prev/next`，单池一个队列 | 每块一个队列对象/堆 | 内存布局与访问更集中；代价是 `BlockPool` 与队列类耦合 |

还有一个工程上的取舍：`BlockPool` 把 null block（id 0）保留出来，意味着传 `num_gpu_blocks=N` 时实际可用 N-1 块。这个损失对上千块来说很小，却让混合 KV（滑动窗口需要「跳过」前缀块）、Mamba 等场景可以用一个统一哨兵表示「这里没有块」，而不必到处传 `None` 或负数。Ch 10 会看到 null block 在混合块表里的使用。

## 踩雷集锦

1. **「重复 free 会立刻抛错」→ 错。**
   真实 `BlockPool.free_blocks`（`vllm/v1/core/block_pool.py:812-846`）只做 `ref_cnt -= 1`，没有下界检查。踩脚本实测：同一个块 free 两次后 `ref_cnt = -1`、`get_num_free_blocks()` 不变，下一次 `get_new_blocks(1)` 才触发 `AssertionError`（`:714`）。调试时的现象往往是「后面的请求莫名其妙触发 assert」，根因却在更早的重复释放。写模拟或改动时，应在自己的抽象层加防御（本章 `SimBlockPool` 的 `RuntimeError: double free`）。

2. **「`ref_cnt == 0` 说明块内容没用了」→ 错。**
   `ref_cnt == 0` 只说明它现在没有请求引用，可能正带着 `block_hash` 排在 `CACHED_FREE` 段。`get_cached_block()` 仍能返回它，新请求必须 `touch()` 把它从空闲队列摘掉并加引用，才能安全读取/复用。反过来，直接拿一个 `ref_cnt==0` 的缓存块当新块写，会覆盖别的请求可能命中的内容。

3. **「`touch` 就是 `ref_cnt += 1`」→ 不完整。**
   `touch` 还必须在 `ref_cnt == 0` 时把块从空闲队列中 `remove`；否则块会同时出现在「使用中」和「空闲队列」里，后续 `get_new_blocks` 可能把它再分出去。`BlockPool.touch` 的代码（`:788-806`）先把 `if block.ref_cnt == 0: self.free_block_queue.remove(block)` 放在加一之前，顺序不能反。

4. **「释放顺序无所谓，反正都进空闲队列」→ 错。**
   带 hash 的块 `append` 到队尾后，队头是最早进入缓存的块；若按分配顺序释放，前缀块反而最先被淘汰。`KVCacheManager.free()` 文档（`vllm/v1/core/kv_cache_manager.py:693-702`）明确要求逆序释放。Ch 08 的 LRU 效果与这个顺序直接相关。

5. **「缓存块只要还有 hash 就能被命中，不看 group」→ 错。**
   哈希键带 `group_id` 后缀（`BlockHashWithGroupId`），`get_cached_block(block_hash, kv_cache_group_ids)` 要求请求涉及的每个 group 都命中才返回（`vllm/v1/core/block_pool.py:175-201`）。只命中一部分组会被当成 miss；混合 KV 模型（Ch 10）的组间一致性靠这里保证。

6. **「null block 也会被 free 计数」→ 错。**
   `free_blocks` 开头 `if block.is_null: continue`，`touch` 开头也跳过 null 块；`get_usage` 扣除 null 块。null block 的 `ref_cnt` 不做维护，不要把它当作普通块传进 `free_blocks` 或 `touch` 并期待计数变化。

7. **「`get_new_blocks` 会顺便帮我去查前缀缓存」→ 错。**
   文档明确写「Note that we do not check block cache in this function」（`vllm/v1/core/block_pool.py:684`）。查前缀缓存是 `get_cached_block`/`KVCacheManager.get_computed_blocks` 的职责；`get_new_blocks` 只从空闲队列取块，并在需要时驱逐其旧 hash。把「分配」和「查询」混在一起会重复逻辑，也会破坏上层对 `touch` 时机的控制。

## 进阶：再往深一层

- **deferred free / `unpin_blocks`**：某些场景（如 KV connector 异步读取块）需要在释放引用后仍保证内容可读一小段时间。`BlockPool.unpin_blocks`（`vllm/v1/core/block_pool.py:730-749`）把块放到队列尾部，并登记 `_reuse_watchers`；下次 `get_new_blocks` 取到该块时，先回调 watcher 通知调用方「内容即将被复用」，再分配。这比把块留在 `ref_cnt>0` 状态更精确，也避免阻塞整个池。
- **deprioritize / `_cached_head`**：`FreeKVCacheBlockQueue` 维护 `_cached_head` 指向第一个通过 `append/append_n` 加入的缓存块（`vllm/v1/core/kv_cache_utils.py:291` 起）。`deprioritize_blocks`（`vllm/v1/core/block_pool.py:751` 起）可以把某些缓存块插到 `_cached_head` 之前，使它们比普通 LRU 缓存块更早被淘汰，用于「这些块内容优先级低」的场景。`insert_before_cached` 就是为这个 O(1) 插入准备的。
- **多池与弱引用**：`BlockPool.free_blocks` 开头检查 `block.pool is not self._weak_self`，若是别的池的块就转交给对应 `pool.free_blocks`（`:826-837`）。这说明一个 `KVCacheBlock` 知道自己属于哪个池；延迟释放队列可以混放来自不同池的块（注释里说 `pool` 用弱引用避免循环引用）。阅读时不要假设所有块都属于当前 `BlockPool`。
- **`evict_blocks` 与 `reset_prefix_cache`**：`BlockPool.evict_blocks(block_ids)`（`:855-873`）可以按块 id 只驱逐缓存条目而不释放块引用（用于 KV connector / 外部失效）；`reset_prefix_cache()`（`:875-916`）要求除 null 块外都已释放，随后清空哈希表/块哈希并调用 `reset_cached_head()`，用于 RLHF 更新权重后失效缓存或基准测试清场。Ch 08 的 `--prefix-caching-hash-algo` 与 Ch 30 的 KV offload 会回到这些接口。
- **metrics collector**：`BlockPool` 的多个方法（`get_new_blocks`、`touch`、`_maybe_evict_cached_block`）会在 `metrics_collector` 非空时回调 `on_block_allocated` / `on_block_accessed` / `on_block_evicted`，用于 KV cache 事件与监控。默认离线路径没有 collector，所以脚本里看不到这些回调；线上观测章节（Ch 27）会看到对应指标。

## 动手练习

1. **给 `SimBlockPool` 加不变量测试**：写一个 `assert_invariants(pool)`，检查 (a) 非 null 且 `ref_cnt > 0` 的块不在 `free_queue`；(b) `ref_cnt == 0` 的非 null 块一定在 `free_queue`；(c) `free_queue` 无重复块；(d) 空闲队列长度 == `num_free`。随机执行 10,000 次 `get_new_blocks` / `touch` / `free_blocks` / `cache_block`，每次操作后调用它，看看能否触发不一致（提示：注意 `cache_block` 只在 `ref_cnt>0` 时调用）。
2. **改变释放顺序**：把 `demo_sim()` 中的 `pool.free_blocks(list(reversed(a_blocks)))` 改成 `pool.free_blocks(a_blocks)`，重新运行并观察缓存块的队列顺序和后续被淘汰的 hash。用本章的「逆序释放」规则解释差异，并说明为什么 `KVCacheManager.free()` 要逆序。
3. **复现真实双 free**：写一个 10 行的独立脚本，用 `BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=4)` 复现 `free_blocks` 两次后的 `ref_cnt=-1` 和下一次 `get_new_blocks` 的 `AssertionError`。再给 `free_blocks` 写一个 monkeypatch 版本（在调用前检查 `ref_cnt > 0`，否则抛 `RuntimeError`），验证它能提前报错。
4. **观察共享时不可写**：构造两条请求共享一个满块，使得 `ref_cnt == 2`；检查 `pool.is_block_writable(block)` 返回 `False`，并分别尝试在 `ref_cnt == 1, hash != None` 与 `ref_cnt == 1, hash == None` 下调用，确认 `is_block_writable` 只有在 `ref_cnt == 1 and block_hash is None` 时才为 `True`。这对应源码 `vllm/v1/core/block_pool.py:808-810`。

## 本章重点整理

- `BlockPool` 在 `vllm/v1/core/block_pool.py:107`；由 `KVCacheCoordinator` 创建，所有 KV cache group manager 共享同一个池（`kv_cache_coordinator.py:110-125`）。
- 初始化时一次性创建 `num_gpu_blocks` 个 `KVCacheBlock`；`block_id=0` 先被取作 `null_block`，实际可用块数为 `num_gpu_blocks - 1`。
- 四个状态：FREE、ALLOCATED、CACHED_FREE、CACHED_IN_USE；加上保留的 NULL。`ref_cnt` 决定能否被覆盖，`block_hash` 决定空闲后能否被命中。
- 引用计数规则：`get_new_blocks` 置 1；`touch` 在 `ref_cnt==0` 时先从队列移除再加一；`free_blocks` 减一，归零时无 hash 放队头（LIFO）、有 hash 放队尾（FIFO/LRU）。
- `FreeKVCacheBlockQueue`（`vllm/v1/core/kv_cache_utils.py:248`）用双向链表实现 O(1) 的中间删除；请求释放应逆序调用，让尾部块先被淘汰。
- `cache_full_blocks` 只登记满块；`get_new_blocks` 在弹出带 hash 的块时调用 `_maybe_evict_cached_block` 延迟驱逐；哈希键带 group id，多组必须全部命中。
- 真实 `free_blocks` 不检查重复释放，可能把 `ref_cnt` 减成负数，错误延迟到后续 `assert block.ref_cnt == 0` 才暴露。

## 自我检核

- [ ] 不看源码，画出 FREE / ALLOCATED / CACHED_FREE / CACHED_IN_USE 四个状态和它们之间的触发操作，标出每个状态下 `ref_cnt`、`block_hash` 与「是否在 free queue」。
- [ ] 两条请求共享 3 个物理块，A 的块表是 `[1,2,3]`，B 的块表是 `[1,2,4]`。A 与 B 都结束时，块 1、2、4 的 `ref_cnt` 分别是多少？它们按什么顺序进入 free queue，谁先被淘汰？
- [ ] 为什么 `touch` 必须在 `ref_cnt == 0` 时先 `remove` 再 `+= 1`？把顺序反过来会发生什么？
- [ ] `get_new_blocks` 为什么不在返回前「顺便」查前缀缓存？查缓存和分配分别由谁负责？
- [ ] 为什么已缓存的块即使 `ref_cnt == 1` 也禁止原地写？如果没有这条规则，前缀缓存会出什么正确性问题？
- [ ] 真实 vLLM 中重复 free 一个块后，为什么第一次 `free_blocks` 没有报错、第二次也没有立刻报错，而是在下一次 `get_new_blocks` 才 `AssertionError`？如何从日志/调用栈定位真正的重复释放点？
- [ ] 面试问「vLLM 的 BlockPool 怎么管理空闲块和引用计数」，用 30 秒说清数据结构、队列顺序和至少两个边界情况。

## 延伸阅读

1. **vLLM 源码：`vllm/v1/core/block_pool.py`（v0.35.0）** — <https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/block_pool.py>
   - 读哪里：`:107-170` 初始化；`:203-330` 的 `cache_full_blocks`；`:681-873` 的 `get_new_blocks` / `_maybe_evict_cached_block` / `touch` / `free_blocks` / `evict_blocks`。
   - 能学到什么：每个方法的断言与调用顺序、`metrics_collector` 和 `_reuse_watchers` 的分支、`other_pools` 的处理；对照本章模拟脚本能看出真实实现多出来的工程细节。
   - 前提：读完本章的状态机与 Ch 06 的 `KVCacheBlock` 字段。
2. **vLLM 源码：`vllm/v1/core/kv_cache_utils.py` 的 `FreeKVCacheBlockQueue` 与 `KVCacheBlock`（v0.35.0）** — <https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_utils.py>
   - 读哪里：`:160-240` 的 `KVCacheBlock`；`:248-540` 的 `FreeKVCacheBlockQueue` 全部方法（`popleft_n`、`remove`、`prepend_n`、`append_n`、`insert_before_cached`）。
   - 能学到什么：哨兵头尾节点如何消掉边界分支、`_cached_head` 的维护、为什么 `remove` 可以从任意位置 O(1) 摘除；这些是只看本章伪代码补不上的。
   - 前提：知道双向链表的基本操作；最好先跑过 `07_block_lifecycle.py` 并改过释放顺序。
3. **vLLM 设计文档：Automatic Prefix Caching（v0.35.0）** — <https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/prefix_caching.md>
   - 读哪里：Data Structure、Operations 的 Block Allocation / Free / Eviction 三节，以及 Duplicated blocks 示例。
   - 能学到什么：块池、空闲队列、缓存表与请求块表四者的分工；逆序释放与 LRU 驱逐的图示；为什么 V1 的块表是 append-only。
   - 前提：本章的引用计数和队列顺序；下一章会接着读哈希链。
4. **vLLM 设计文档：Hybrid KV Cache Manager（v0.35.0）** — <https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/hybrid_kv_cache_manager.md>
   - 读哪里：开头的「Motivation」与 Block Pool / null block 相关段落，再扫一眼「Metadata」与 manager 分工。
   - 能学到什么：为什么一个模型会有多个 KV cache group、为什么需要 null block 表示「不占物理块的逻辑位置」；这些正是本章进阶里提到的多池/多组机制的背景。
   - 前提：本章状态机 + Ch 06 的 `KVCacheSpec` 概念；不要求先读 Ch 10。
5. **vLLM V1 发布博客（2025-01-27）** — <https://blog.vllm.ai/2025/01/27/v1-alpha-release.html>
   - 读哪里：介绍 V1 核心架构重写与 KV cache manager 设计的段落，重点看它如何描述「更简单的块管理与 prefix caching」。
   - 能学到什么：为什么 V1 需要重做旧 KV 管理、块表 append-only 与 prefix caching 在 V1 中的位置；把它当作本章设计决策的历史背景。
   - 前提：了解 V0/V1 的基本背景（Ch 03、Ch 04）。

→ [Ch 08 前缀缓存（APC）](./08-prefix-caching.md)
