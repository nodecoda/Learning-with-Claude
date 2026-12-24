# 练习 B — mini-vLLM 的 BlockManager 与分页 attention

> **目标**：实现一个能通过测试的 `BlockManager`（物理块池、引用计数（reference count，refcount）、前缀缓存（prefix caching，vLLM 中常称 automatic prefix caching，APC）、淘汰（eviction）、写时复制（Copy-on-Write，COW）与共享块只读保护），再用块表驱动纯 PyTorch 分页注意力（PagedAttention），与朴素 attention 对拍。

## 背景与动机

vLLM V1 把键值缓存（KV cache）切成固定大小的物理块，用块表（block table）把请求的逻辑块（logical block）映射到物理块（physical block），槽位（slot）编号为 `block_id * block_size + offset`。核心池实现在 `vllm/v1/core/block_pool.py:107` 的 `BlockPool`；前缀缓存用链式哈希（hash）区分“同内容、不同前缀”的块（`vllm/v1/core/kv_cache_utils.py:747` 的 `hash_block_tokens`）；空闲队列是 `vllm/v1/core/kv_cache_utils.py:248` 的 `FreeKVCacheBlockQueue`。块可写判定在 `vllm/v1/core/block_pool.py:808`：仅由当前请求独占（`ref_cnt == 1`）、未进缓存（`block_hash is None`）且不是 null 块的块才能原地修改。

配置默认 `block_size=64`（`vllm/config/cache.py:185`），但 CPU 平台在用户未显式指定时会改成 128（`vllm/platforms/cpu.py:586-589`）。本练习为了手算与测试用 `block_size=4`，机制与真实值无关：块越大，块表越短；块越小，内部碎片越少、表越长。

参照源码与教学模型的边界要说清：真实 `BlockPool` 有预留空块（null block）、双向链表和指标收集器，前缀匹配由 `KVCacheManager` 协调；本练习省略 null block，把 token 内容存在 `Block` 元数据里，用于精确判定 hash 碰撞，并把“命中/共享/写保护/淘汰”收进一个可读的类。

## 任务规格

实现 `ml/vllm/code/practice_b_mini_vllm_block_manager.py`（完整可运行）与测试 `ml/vllm/code/practice_b_tests.py`。必须包含以下行为：

1. **池与生命周期**：`BlockManager(num_blocks, block_size, enable_prefix_cache=True, hash_fn=None)`；块状态为 `FREE`、`ALLOCATED`、`CACHED_FREE`、`CACHED_IN_USE`。`allocate(n)` 从空闲队头取块并置 `ref_cnt=1`，不够时抛 `OutOfBlocksError`；`free(block_ids)` 逐个减引用，归零后：无 hash 的块回队头（后进先出，LIFO，优先复用），有 hash 的块放队尾（近似最近最少使用，LRU，让缓存多留一会）。重复释放抛 `DoubleFreeError`。
2. **前缀缓存**：`default_block_hash(parent_hash, tokens)` 用 `hash(parent, tokens)` 生成链式 hash；`cache_full_block(block_id, parent_hash)` 只接受满块；`lookup_prefix(token_ids)` 按完整块逐段匹配（与 V1 一致，最多命中 `(len(token_ids) - 1) // block_size` 块，保留最后一个 token 重算 logits），命中后对块调用“触达”（touch）（`ref_cnt += 1`，必要时移出空闲队列），返回命中的块 id 与 token 数。命中内容不一致时记一次碰撞并停止，写缓存遇碰撞抛 `HashCollisionError`。
3. **共享与 COW**：`share_block` 与 `lookup_prefix` 命中时增加引用计数；`write_tokens` 只允许向“独占且未缓存”的块追加，否则抛 `BlockNotWritableError`；`ensure_writable` 在共享或已缓存时分配新块并复制内容，旧块引用减一，完成写时复制。
4. **块表驱动 attention**：`PagedKVCache(num_blocks, block_size, num_kv_heads, head_dim)` 暴露 `write_slots`、`copy_block`、`gather`；`paged_attention` 通过块表 gather K/V 后做分组查询注意力（GQA, grouped-query attention）、缩放点积与因果掩码（causal mask），并与 `naive_attention` 输出对齐。未写槽位填 NaN，gather 读到未写槽位时抛错，避免静默错误。
5. **异常与不变量**：非法参数、越界块、重复 free、写共享块、非满块缓存、hash 碰撞、块表过短都有明确异常；每次变更后调用 `assert_invariants()` 检查队列、引用计数与 hash 索引一致。

## 期望输出范例

运行 `.scratch/vllm-env/bin/python ml/vllm/code/practice_b_mini_vllm_block_manager.py`（本机真实输出）：

```text
== 1. 池 / refcount / 释放顺序 ==
allocate(2)=[0, 1] share(0)->ref=2 free(1)->FREE free(0)一次->ref=1
free(0)二次->state=FREE 再allocate(2)=[0, 1]

== 2. 前缀缓存：链式 hash 命中 ==
h0=448edc656326... h1=932f49c81ea1... A释放后 free_queue=[2, 3, 4, 5, 1, 0]
B(10 tokens)->table=[0, 1, 2] cached_tokens=8 hits=2 free=3

== 3. 驱逐：缓存块放队尾，按 LRU 淘汰 ==
释放后队列=[2, 3, 1, 0] allocate(3)=[2, 3, 1] evictions=1
lookup_prefix -> matched=[0] cached=4
归还后再allocate(1)=[0] evictions=2 再查->[],0

== 4. 共享块只读保护 + COW + 分页 attention 对拍 ==
直接写共享块 -> BlockNotWritableError: block 0 is not writable (ref_cnt=2, cached=False); call ensure_writable() first
x=0->(10, 11, 12, 14) y=1->(10, 11, 12, 13) num_cows=1 hx!=hy=True
A max|paged-naive|=0.000e+00 B max|paged-naive|=0.000e+00
不做 COW 时 A 被污染: max|bad_ref|=7.652e-01

== 5. 故意改错：真实异常 ==
[超配] OutOfBlocksError: Cannot get 3 free blocks from the pool (only 2 free)
[重复释放] DoubleFreeError: double free: block 0 has ref_cnt=0
[写共享块] BlockNotWritableError: block 0 is not writable (ref_cnt=2, cached=False); call ensure_writable() first
[缓存非满块] ValueError: only full blocks can be cached: block 0 has 3 tokens, block_size=4
[hash 碰撞（写缓存）] HashCollisionError: hash collision on constant-has...: block 0 has tokens (1, 2, 3, 4), block 1 has tokens (5, 6, 7, 8)
[hash 碰撞（读命中）] lookup -> matched=[] cached=0 collisions=1
[block_size=0] ValueError: num_blocks (4) and block_size (0) must be positive
[释放越界块] IndexError: block_id 99 outside [0, 3)
[block_table 过短] IndexError: block_table has 0 entries, but seq_len=1 at block_size=4 needs 1
[gather 读到未写槽位] RuntimeError: gather read an unwritten slot (NaN guard)

全部断言通过。
```

## 如果你卡住了

- 先把 `Block` 的四个状态画成 `ref_cnt` 与 `block_hash` 的真值表，再写 `allocate`/`free`；不要同时改队列和引用计数。
- 前缀 hash 必须把 `parent_hash` 串进去：先手算 8 个 token 的两个块 hash，确认第二块 hash 依赖第一块。
- COW 的触发条件就是 `not is_writable(block)`；检查 `ref_cnt > 1` 与 `block_hash is not None` 两种情况，并确认旧块的引用计数减一。
- attention 对拍先固定 `q_len=1` 的 decode，再扩展到整段 query；若误差非零，检查因果掩码用的是绝对位置还是 query 内相对位置。

## 实作步骤建议

- **Step 1**：写 `Block` / `BlockManager` 构造、`allocate`、`free`、`share_block` 与 `assert_invariants`，先跑池与引用计数小例子。
- **Step 2**：加入 `cache_full_block`、`lookup_prefix`、`_evict_cached_block`，用同一前缀的两条请求验证 hit/touch 与 LRU 淘汰顺序。
- **Step 3**：加入 `write_tokens`、`is_writable`、`ensure_writable`，验证共享块写入被拒绝、COW 后双方互不污染。
- **Step 4**：实现 `PagedKVCache` 的 `write_slots` / `copy_block` / `gather`，再写 `paged_attention` 并与 `naive_attention` 比较。
- **Step 5**：补 `demo_*` 输出与 pytest，覆盖正常、边界、非法输入，并在每次变更后检查不变量。

## 完整参考解答

以下代码与 `ml/vllm/code/practice_b_mini_vllm_block_manager.py` 一致；测试文件位于 `ml/vllm/code/practice_b_tests.py`。代码关键设计：队列放入口决定复用/淘汰策略，块内保存 token 元数据用于碰撞校验，attention 路径只通过块表访问数据。

<details><summary>点开参考实作</summary>

```python
"""练习 B 参考实现：BlockManager 与分页 attention 对拍。

运行：.scratch/vllm-env/bin/python ml/vllm/code/practice_b_mini_vllm_block_manager.py
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass

import torch

BlockHash = str


def cdiv(a: int, b: int) -> int:
    if b <= 0 or a < 0:
        raise ValueError(f"cdiv requires a>=0, b>0, got a={a}, b={b}")
    return (a + b - 1) // b if a > 0 else 0


def default_block_hash(parent_hash: BlockHash | None, tokens: tuple[int, ...]) -> BlockHash:
    """链式 hash：hash(parent_hash, 当前满块的 token 元组)，同 vLLM hash_block_tokens。"""
    return hashlib.sha256(f"{parent_hash or ''}|{','.join(map(str, tokens))}".encode()).hexdigest()


class OutOfBlocksError(ValueError): ...
class DoubleFreeError(RuntimeError): ...
class BlockNotWritableError(RuntimeError): ...
class HashCollisionError(ValueError): ...


@dataclass
class Block:
    block_id: int; ref_cnt: int = 0; block_hash: BlockHash | None = None
    tokens: tuple[int, ...] = (); in_free_queue: bool = True


class BlockManager:
    """物理块池 + refcount + 前缀缓存索引；省略 vLLM 预留的 null block 0。"""

    def __init__(self, num_blocks, block_size, enable_prefix_cache=True, hash_fn=None):
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError(f"num_blocks ({num_blocks}) and block_size ({block_size}) must be positive")
        self.num_blocks, self.block_size, self.enable_prefix_cache = num_blocks, block_size, enable_prefix_cache
        self.hash_fn = hash_fn or default_block_hash
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_queue = deque(range(num_blocks))
        self.hash_to_block_id = {}
        self.num_hits = self.num_evictions = self.num_cows = self.num_collisions = 0

    @property
    def num_free(self): return len(self.free_queue)
    def free_order(self): return list(self.free_queue)

    def block_state(self, block_id):
        b = self._get_block(block_id)
        if b.ref_cnt > 0:
            return "CACHED_IN_USE" if b.block_hash is not None else "ALLOCATED"
        return "CACHED_FREE" if b.block_hash is not None else "FREE"

    def _get_block(self, block_id):
        if not isinstance(block_id, int) or isinstance(block_id, bool):
            raise TypeError(f"block_id must be int, got {type(block_id).__name__}")
        if not 0 <= block_id < self.num_blocks:
            raise IndexError(f"block_id {block_id} outside [0, {self.num_blocks})")
        return self.blocks[block_id]

    def assert_invariants(self):
        free_ids = list(self.free_queue)
        if len(set(free_ids)) != len(free_ids):
            raise AssertionError(f"free_queue has duplicates: {free_ids}")
        free_set = set(free_ids)
        for b in self.blocks:
            if b.ref_cnt < 0:
                raise AssertionError(f"block {b.block_id} has negative ref_cnt")
            if (b.ref_cnt == 0) != b.in_free_queue or (b.block_id in free_set) != (b.ref_cnt == 0):
                raise AssertionError(f"block {b.block_id} queue/ref mismatch")
            if b.block_hash is not None and (
                self.hash_to_block_id.get(b.block_hash) != b.block_id or len(b.tokens) != self.block_size
            ):
                raise AssertionError(f"cached block {b.block_id} inconsistent")
        if self.num_free + sum(b.ref_cnt > 0 for b in self.blocks) != self.num_blocks:
            raise AssertionError("free + in_use != num_blocks")

    def allocate(self, n):
        """从队头取 n 块并置 ref_cnt=1；带 hash 的块被驱逐。"""
        if not isinstance(n, int) or isinstance(n, bool):
            raise TypeError(f"n must be int, got {type(n).__name__}")
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}")
        if n > len(self.free_queue):
            raise OutOfBlocksError(f"Cannot get {n} free blocks from the pool (only {len(self.free_queue)} free)")
        out = []
        for _ in range(n):
            block_id = self.free_queue.popleft()
            b = self.blocks[block_id]
            if b.ref_cnt != 0 or not b.in_free_queue:
                raise AssertionError(f"block {block_id} in free_queue is not free")
            if b.block_hash is not None:
                self._evict_cached_block(b)
            b.tokens, b.in_free_queue, b.ref_cnt = (), False, 1
            out.append(block_id)
        self.assert_invariants()
        return out

    def free(self, block_ids):
        """逐个减引用；归零后回队列：无 hash 放队头（LIFO），有 hash 放队尾（LRU）。"""
        first, last = [], []
        for block_id in block_ids:
            b = self._get_block(block_id)
            if b.ref_cnt <= 0:
                raise DoubleFreeError(f"double free: block {block_id} has ref_cnt={b.ref_cnt}")
            b.ref_cnt -= 1
            if b.ref_cnt == 0:
                if b.in_free_queue:
                    raise AssertionError(f"block {block_id} already in free_queue")
                b.in_free_queue = True
                (last if b.block_hash is not None and self.enable_prefix_cache else first).append(block_id)
        self.free_queue.extendleft(reversed(first))
        self.free_queue.extend(last)
        self.assert_invariants()

    def share_block(self, block_id):
        b = self._get_block(block_id)
        if b.ref_cnt <= 0:
            raise ValueError(f"cannot share free block {block_id}; allocate or lookup it first")
        b.ref_cnt += 1
        self.assert_invariants()
        return block_id

    def is_writable(self, block):
        """镜像 BlockPool.is_block_writable（block_pool.py:808-810）：独占且未缓存。"""
        return block.ref_cnt == 1 and block.block_hash is None

    def write_tokens(self, block_id, offset, tokens):
        b = self._get_block(block_id)
        if len(tokens) == 0:
            raise ValueError("tokens must be non-empty")
        if b.ref_cnt <= 0:
            raise ValueError(f"block {block_id} is not allocated (ref_cnt=0)")
        if not self.is_writable(b):
            raise BlockNotWritableError(f"block {block_id} is not writable (ref_cnt={b.ref_cnt}, cached={b.block_hash is not None}); call ensure_writable() first")
        if offset != len(b.tokens):
            raise ValueError(f"write must be append-only: offset {offset} != len(tokens) {len(b.tokens)}")
        if offset + len(tokens) > self.block_size:
            raise ValueError(f"write exceeds block_size={self.block_size}: {offset} + {len(tokens)} > {self.block_size}")
        b.tokens = b.tokens + tuple(tokens)
        self.assert_invariants()

    def ensure_writable(self, block_id):
        """独占且未缓存则原样返回；否则分配新块拷贝内容（COW），旧块这份引用减 1。"""
        b = self._get_block(block_id)
        if b.ref_cnt <= 0:
            raise ValueError(f"block {block_id} is not allocated (ref_cnt=0)")
        if len(b.tokens) >= self.block_size:
            raise ValueError(f"block {block_id} is full ({len(b.tokens)}/{self.block_size} tokens); append needs a fresh block instead of CoW")
        if self.is_writable(b):
            return block_id
        new_id = self.allocate(1)[0]
        self.blocks[new_id].tokens = b.tokens
        b.ref_cnt -= 1
        if b.ref_cnt == 0:
            b.in_free_queue = True
            (self.free_queue.append if b.block_hash is not None and self.enable_prefix_cache else self.free_queue.appendleft)(block_id)
        self.num_cows += 1
        self.assert_invariants()
        return new_id

    def cache_full_block(self, block_id, parent_hash=None):
        b = self._get_block(block_id)
        if self.enable_prefix_cache is False:
            return None
        if b.ref_cnt <= 0:
            raise ValueError(f"cannot cache free block {block_id}")
        if len(b.tokens) != self.block_size:
            raise ValueError(f"only full blocks can be cached: block {block_id} has {len(b.tokens)} tokens, block_size={self.block_size}")
        h = self.hash_fn(parent_hash, b.tokens)
        if b.block_hash == h:
            return h
        existing = self.hash_to_block_id.get(h)
        if existing is not None:
            other = self.blocks[existing]
            if other.tokens != b.tokens:
                self.num_collisions += 1
                raise HashCollisionError(f"hash collision on {h[:12]}...: block {existing} has tokens {other.tokens}, block {block_id} has tokens {b.tokens}")
            return None
        b.block_hash = h
        self.hash_to_block_id[h] = block_id
        self.assert_invariants()
        return h

    def lookup_prefix(self, token_ids):
        """按链式 hash 匹配最长完整块前缀；命中的块 ref_cnt += 1。

        与 vLLM V1 一致，最多命中 (len(token_ids) - 1) // block_size 个块：
        至少保留最后一个 token 重新计算，否则无法得到它的 logits。
        """
        if not self.enable_prefix_cache:
            return [], 0
        max_blocks = (len(token_ids) - 1) // self.block_size
        matched, parent = [], None
        for i in range(max_blocks):
            chunk = tuple(token_ids[i * self.block_size : (i + 1) * self.block_size])
            h = self.hash_fn(parent, chunk)
            block_id = self.hash_to_block_id.get(h)
            if block_id is None:
                break
            b = self.blocks[block_id]
            if b.tokens != chunk:
                self.num_collisions += 1  # hash 碰撞：不能把内容不同的块交出去
                break
            if b.ref_cnt == 0:
                self.free_queue.remove(block_id)
                b.in_free_queue = False
            b.ref_cnt += 1
            matched.append(block_id)
            parent = h
        self.num_hits += len(matched)
        self.assert_invariants()
        return matched, len(matched) * self.block_size

    def _evict_cached_block(self, b):
        if b.block_hash is None:
            raise AssertionError("evict called on uncached block")
        if self.hash_to_block_id.get(b.block_hash) == b.block_id:
            del self.hash_to_block_id[b.block_hash]
        b.block_hash, b.tokens = None, ()
        self.num_evictions += 1


def prepare_request(manager, token_ids):
    """先查前缀缓存，再为剩余 token 补齐物理块；返回 (block_table, cached_tokens)。"""
    matched, cached_tokens = manager.lookup_prefix(token_ids)
    extra = cdiv(len(token_ids), manager.block_size) - len(matched)
    return (matched + manager.allocate(extra) if extra > 0 else matched), cached_tokens


class PagedKVCache:
    """物理 KV 池 [num_blocks, block_size, num_kv_heads, head_dim]；未写槽位填 NaN。"""

    def __init__(self, num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32):
        if num_blocks <= 0 or block_size <= 0 or num_kv_heads <= 0 or head_dim <= 0:
            raise ValueError("num_blocks / block_size / num_kv_heads / head_dim must be positive")
        self.num_blocks, self.block_size = num_blocks, block_size
        self.num_kv_heads, self.head_dim, self.dtype = num_kv_heads, head_dim, dtype
        shape = (num_blocks, block_size, num_kv_heads, head_dim)
        self.k = torch.full(shape, float("nan"), dtype=dtype)
        self.v = torch.full(shape, float("nan"), dtype=dtype)

    def write_slots(self, block_table, positions, k, v):
        if k.shape != v.shape or k.shape[0] != len(positions):
            raise ValueError(f"positions length {len(positions)} != k.shape[0] {k.shape[0]} or k/v mismatch")
        if k.shape[1:] != (self.num_kv_heads, self.head_dim):
            raise ValueError(f"k shape {tuple(k.shape[1:])} != ({self.num_kv_heads}, {self.head_dim})")
        slots = []
        for i, pos in enumerate(positions):
            if pos < 0:
                raise ValueError(f"position must be non-negative, got {pos}")
            logical = pos // self.block_size
            if logical >= len(block_table):
                raise IndexError(f"logical block {logical} not mapped: block_table has {len(block_table)} entries (position {pos}, block_size={self.block_size})")
            phys = block_table[logical]
            if phys < 0 or phys >= self.num_blocks:
                raise IndexError(f"logical block {logical} maps to physical block {phys}, outside [0, {self.num_blocks})")
            off = pos % self.block_size
            slots.append(phys * self.block_size + off)
            self.k[phys, off], self.v[phys, off] = k[i], v[i]
        if len(set(slots)) != len(slots):
            raise ValueError(f"duplicate physical slot in write: {slots}")

    def copy_block(self, src, dst):
        for name, block_id in (("src", src), ("dst", dst)):
            if not 0 <= block_id < self.num_blocks:
                raise IndexError(f"{name} block {block_id} outside [0, {self.num_blocks})")
        if src == dst:
            raise ValueError(f"copy_block src == dst == {src}")
        self.k[dst], self.v[dst] = self.k[src].clone(), self.v[src].clone()

    def gather(self, block_table, seq_len):
        if seq_len < 0:
            raise ValueError(f"seq_len must be non-negative, got {seq_len}")
        needed = cdiv(seq_len, self.block_size)
        if needed > len(block_table):
            raise IndexError(f"block_table has {len(block_table)} entries, but seq_len={seq_len} at block_size={self.block_size} needs {needed}")
        used = list(block_table[:needed])
        for logical, phys in enumerate(used):
            if not 0 <= phys < self.num_blocks:
                raise IndexError(f"logical block {logical} maps to physical block {phys}, outside [0, {self.num_blocks})")
        if len(set(used)) != len(used):
            raise ValueError(f"block_table has duplicate physical blocks: {used}")
        if seq_len == 0:
            empty = torch.empty((0, self.num_kv_heads, self.head_dim), dtype=self.dtype)
            return empty, empty.clone()
        parts = [(self.k[phys, : min(self.block_size, seq_len - i * self.block_size)], self.v[phys, : min(self.block_size, seq_len - i * self.block_size)]) for i, phys in enumerate(used)]
        k, v = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        if torch.isnan(k).any() or torch.isnan(v).any():
            raise RuntimeError("gather read an unwritten slot (NaN guard)")
        return k, v


def _attention_core(q, k, v, query_start, scale=None):
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q/k/v must be 3-D [tokens, heads, head_dim]")
    q_len, num_heads, head_dim = q.shape
    seq_len, num_kv_heads, _ = k.shape
    if v.shape != k.shape or k.shape[2] != head_dim:
        raise ValueError("q/k/v head_dim or seq_len mismatch")
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads={num_heads} must be a multiple of num_kv_heads={num_kv_heads}")
    if query_start < 0 or query_start + q_len > seq_len:
        raise ValueError(f"query range [{query_start}, {query_start + q_len}) exceeds seq_len={seq_len}")
    if q_len == 0:
        return torch.empty((0, num_heads, head_dim), dtype=q.dtype)
    if num_heads != num_kv_heads:
        k = k.repeat_interleave(num_heads // num_kv_heads, dim=1)
        v = v.repeat_interleave(num_heads // num_kv_heads, dim=1)
    scale = (1.0 / math.sqrt(head_dim)) if scale is None else scale
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    keys = torch.arange(seq_len).unsqueeze(0)
    queries = torch.arange(query_start, query_start + q_len).unsqueeze(1)
    probs = torch.softmax(scores.masked_fill(~(keys <= queries).unsqueeze(0), float("-inf")), dim=-1)
    return torch.einsum("hqk,khd->qhd", probs, v.float()).to(q.dtype)


def paged_attention(q, cache, block_table, seq_len, query_start=None, scale=None):
    """先按 block table gather，再做因果 attention。"""
    if q.ndim != 3:
        raise ValueError("q must be 3-D [tokens, heads, head_dim]")
    query_start = seq_len - q.shape[0] if query_start is None else query_start
    if query_start < 0 or query_start + q.shape[0] > seq_len:
        raise ValueError(f"query range [{query_start}, {query_start + q.shape[0]}) exceeds seq_len={seq_len}")
    k, v = cache.gather(block_table, seq_len)
    return _attention_core(q, k, v, query_start, scale)


def naive_attention(q, k, v, query_start=None, scale=None):
    return _attention_core(q, k, v, k.shape[0] - q.shape[0] if query_start is None else query_start, scale)


def demo_pool_and_prefix():
    print("== 1. 池 / refcount / 释放顺序 ==")
    m = BlockManager(6, 4)
    a = m.allocate(2); m.share_block(a[0]); ref = m.blocks[0].ref_cnt
    m.free([a[1]]); m.free([a[0]])
    print(f"allocate(2)={a} share(0)->ref={ref} free(1)->{m.block_state(1)} free(0)一次->ref={m.blocks[0].ref_cnt}")
    m.free([a[0]]); state = m.block_state(0); reused = m.allocate(2)
    print(f"free(0)二次->state={state} 再allocate(2)={reused}")
    assert reused == a and state == "FREE"
    print("\n== 2. 前缀缓存：链式 hash 命中 ==")
    m = BlockManager(6, 4); toks = [1, 2, 3, 4, 5, 6, 7, 8]; blocks = m.allocate(2)
    m.write_tokens(blocks[0], 0, toks[:4]); h0 = m.cache_full_block(blocks[0], None)
    m.write_tokens(blocks[1], 0, toks[4:]); h1 = m.cache_full_block(blocks[1], h0)
    m.free(list(reversed(blocks))); freed = m.free_order()
    table, cached = prepare_request(m, toks + [9, 10])
    print(f"h0={h0[:12]}... h1={h1[:12]}... A释放后 free_queue={freed}")
    print(f"B(10 tokens)->table={table} cached_tokens={cached} hits={m.num_hits} free={m.num_free}")
    assert cached == 8 and table[:2] == blocks and len(table) == 3


def demo_eviction():
    print("\n== 3. 驱逐：缓存块放队尾，按 LRU 淘汰 ==")
    m = BlockManager(4, 4); toks = [1, 2, 3, 4, 5, 6, 7, 8]; blocks = m.allocate(2)
    m.write_tokens(blocks[0], 0, toks[:4]); h0 = m.cache_full_block(blocks[0], None)
    m.write_tokens(blocks[1], 0, toks[4:]); m.cache_full_block(blocks[1], h0)
    m.free(list(reversed(blocks))); freed = m.free_order(); got = m.allocate(3); matched, cached = m.lookup_prefix(toks)
    print(f"释放后队列={freed} allocate(3)={got} evictions={m.num_evictions}")
    print(f"lookup_prefix -> matched={matched} cached={cached}")
    assert got == [2, 3, 1] and cached == 4 and matched == [blocks[0]]
    m.free(matched); evicted = m.allocate(1); matched2, cached2 = m.lookup_prefix(toks)
    print(f"归还后再allocate(1)={evicted} evictions={m.num_evictions} 再查->{matched2},{cached2}")
    assert cached2 == 0 and not m.hash_to_block_id


def demo_cow_and_attention():
    print("\n== 4. 共享块只读保护 + COW + 分页 attention 对拍 ==")
    torch.manual_seed(0); bs, nb, nh, kvh, hd = 4, 6, 4, 2, 4
    mgr, kv = BlockManager(nb, bs), PagedKVCache(nb, bs, kvh, hd)
    x = mgr.allocate(1)[0]; mgr.write_tokens(x, 0, [10, 11, 12])
    shared_k, shared_v = torch.randn(3, kvh, hd), torch.randn(3, kvh, hd)
    kv.write_slots([x], [0, 1, 2], shared_k, shared_v); mgr.share_block(x)
    try:
        mgr.write_tokens(x, 3, [13])
    except BlockNotWritableError as e:
        print(f"直接写共享块 -> {type(e).__name__}: {e}")
    y = mgr.ensure_writable(x); mgr.write_tokens(y, 3, [13]); kv.copy_block(x, y)
    k13, v13 = torch.randn(1, kvh, hd), torch.randn(1, kvh, hd)
    kv.write_slots([y], [3], k13, v13)
    mgr.write_tokens(x, 3, [14])
    k14, v14 = torch.randn(1, kvh, hd), torch.randn(1, kvh, hd)
    kv.write_slots([x], [3], k14, v14)
    hx, hy = mgr.cache_full_block(x, None), mgr.cache_full_block(y, None)
    print(f"x={x}->{mgr.blocks[x].tokens} y={y}->{mgr.blocks[y].tokens} num_cows={mgr.num_cows} hx!=hy={hx != hy}")
    q_a, q_b = torch.randn(1, nh, hd), torch.randn(1, nh, hd)
    k_a, v_a = torch.cat([shared_k, k14]), torch.cat([shared_v, v14])
    k_b, v_b = torch.cat([shared_k, k13]), torch.cat([shared_v, v13])
    out_a = paged_attention(q_a, kv, [x], seq_len=4, query_start=3)
    out_b = paged_attention(q_b, kv, [y], seq_len=4, query_start=3)
    ref_a, ref_b = naive_attention(q_a, k_a, v_a, 3), naive_attention(q_b, k_b, v_b, 3)
    diff = lambda a, b: (a.float() - b.float()).abs().max().item()
    print(f"A max|paged-naive|={diff(out_a, ref_a):.3e} B max|paged-naive|={diff(out_b, ref_b):.3e}")
    assert torch.allclose(out_a, ref_a, atol=1e-5) and torch.allclose(out_b, ref_b, atol=1e-5)
    bad = PagedKVCache(nb, bs, kvh, hd)
    bad.write_slots([x], [0, 1, 2], shared_k, shared_v); bad.write_slots([x], [3], k13, v13)
    bad_diff = diff(paged_attention(q_a, bad, [x], seq_len=4, query_start=3), ref_a)
    print(f"不做 COW 时 A 被污染: max|bad_ref|={bad_diff:.3e}")
    assert bad_diff > 1e-2


def expect_error(label, fn, exc_type):
    try:
        fn()
    except exc_type as e:
        print(f"[{label}] {type(e).__name__}: {e}")
    else:
        raise AssertionError(f"{label}: expected {exc_type.__name__}")


def demo_errors():
    print("\n== 5. 故意改错：真实异常 ==")
    m = BlockManager(3, 4); m.allocate(1)
    expect_error("超配", lambda: m.allocate(3), OutOfBlocksError)
    m2 = BlockManager(2, 4); b = m2.allocate(1); m2.free(b)
    expect_error("重复释放", lambda: m2.free(b), DoubleFreeError)
    m3 = BlockManager(3, 4); x = m3.allocate(1)[0]; m3.write_tokens(x, 0, [1, 2]); m3.share_block(x)
    expect_error("写共享块", lambda: m3.write_tokens(x, 2, [3]), BlockNotWritableError)
    m4 = BlockManager(3, 4); z = m4.allocate(1)[0]; m4.write_tokens(z, 0, [1, 2, 3])
    expect_error("缓存非满块", lambda: m4.cache_full_block(z), ValueError)
    collide = lambda parent, tokens: "constant-hash"
    m5 = BlockManager(4, 4, hash_fn=collide); b0, b1 = m5.allocate(2)
    m5.write_tokens(b0, 0, [1, 2, 3, 4]); m5.cache_full_block(b0, None)
    m5.write_tokens(b1, 0, [5, 6, 7, 8])
    expect_error("hash 碰撞（写缓存）", lambda: m5.cache_full_block(b1, None), HashCollisionError)
    m6 = BlockManager(4, 4, hash_fn=collide); b0 = m6.allocate(1)[0]
    m6.write_tokens(b0, 0, [1, 2, 3, 4]); m6.cache_full_block(b0, None); m6.free([b0])
    matched, cached = m6.lookup_prefix([9, 10, 11, 12, 13])
    print(f"[hash 碰撞（读命中）] lookup -> matched={matched} cached={cached} collisions={m6.num_collisions}")
    expect_error("block_size=0", lambda: BlockManager(4, 0), ValueError)
    expect_error("释放越界块", lambda: m.free([99]), IndexError)
    kv = PagedKVCache(4, 4, 2, 4); q = torch.randn(1, 4, 4)
    expect_error("block_table 过短", lambda: paged_attention(q, kv, [], seq_len=1), IndexError)
    expect_error("gather 读到未写槽位", lambda: paged_attention(q, kv, [0], seq_len=1, query_start=0), RuntimeError)


def main():
    demo_pool_and_prefix()
    demo_eviction()
    demo_cow_and_attention()
    demo_errors()
    print("\n全部断言通过。")


if __name__ == "__main__":
    main()
```

</details>

## 测试用例

运行 `.scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/practice_b_tests.py`，本机结果：`47 passed in 1.34s`（共享机器上耗时可变）。

| 类别 | 测试点 | 期望 |
| --- | --- | --- |
| 正常 | 分配、共享、释放、重复分配；链式前缀命中与 touch；LRU 淘汰顺序 | 引用计数正确，命中块保持存活，空闲队列顺序确定 |
| 正常 | COW 后父子内容隔离；分页 attention 与 naive 对拍（多组 `seq_len`/`block_size`/`q_len`） | 误差在容差内（demo 为 0）；不写共享块；各组合输出一致 |
| 边界 | 前缀只命中一个完整块、未满块不缓存、缓存关闭、空 query、块表恰好容纳、COW 时池空 | 返回部分命中/空结果或抛 `OutOfBlocksError`，不误读 NaN |
| 非法输入 | 超配、重复 free、写共享/缓存块、非满块缓存、hash 碰撞、越界块、块表过短、gather 未写槽位、非法参数 | 分别抛 `OutOfBlocksError`、`DoubleFreeError`、`BlockNotWritableError`、`HashCollisionError`、`IndexError`、`ValueError`、`RuntimeError` |

## 延伸挑战（加分）

- 支持“批量释放 + 驱逐优先级”，把无缓存块放队头、缓存块放队尾，比较不同释放顺序对缓存命中率的影响。
- 给 `BlockManager` 加简单统计：命中块数、淘汰次数、COW 次数、碰撞次数，并输出一份 trace 报告。
- 实现变长块（prefix sharing 的 partial block）或在 attention 中加入 `query_start` 分块，验证 chunked prefill 场景下的数值一致性。
- 用随机操作序列做 fuzz（随机 allocate/share/free/cache/lookup），每步检查不变量并找出最短的失败序列。

## 自我检核

- [ ] 能解释为什么 `free` 时无 hash 块放队头、有 hash 块放队尾，以及这和 LRU/复用率的关系。
- [ ] 能说明链式 hash 为什么要带 `parent_hash`，以及碰撞时为什么不能直接返回旧块。
- [ ] 能写出块状态迁移表，并解释 `is_writable` 的三个条件各防什么问题。
- [ ] 能推导 `slot = block_id * block_size + offset`，并解释 `block_table` 如何把逻辑位置映射到物理槽位。
- [ ] 能说明本练习与真实 `BlockPool` / `KVCacheManager` 的差异，以及哪些差异影响生产语义。

## 延伸阅读

- **[vLLM v0.35.0 `block_pool.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/block_pool.py)** — 读 `BlockPool`、`get_new_blocks`、`free_blocks`、`touch` 与 `is_block_writable`；对照本练习的空闲队列与写保护。前提：会读 Python 类与引用计数。
- **[vLLM v0.35.0 `prefix_caching.md`](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/prefix_caching.md)** — 读前缀缓存的 hash、块复用与淘汰设计；与本练习的链式 hash 和 LRU 队列互证。前提：了解 KV cache 的块划分。
- **[vLLM v0.35.0 `scheduler.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py)** — 读调度器如何申请/释放块与触发抢占；为练习 C 做接口准备。前提：读完本练习的生命周期与不变量。
- **[PagedAttention 论文（arXiv:2309.06180）](https://arxiv.org/abs/2309.06180)** — 读第 3–4 节的分页 KV cache 与前缀共享动机；理解为什么块表能把显存碎片压到块内。前提：知道 attention 的 K/V 形状。

→ [Ch 12 — 连续批处理与 iteration 级调度](./12-continuous-batching.md)
