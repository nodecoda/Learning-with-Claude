"""物理块池：refcount、空闲队列、链式前缀哈希与完整块缓存。"""
from __future__ import annotations
import hashlib
from collections import deque
from dataclasses import dataclass
from typing import Callable, Sequence
BlockHash = str

def default_block_hash(parent_hash: BlockHash | None, tokens: tuple[int, ...]) -> BlockHash:
    """链式块 hash：父块 hash + 当前满块 token 决定内容身份。"""
    return hashlib.sha256(
        f"{parent_hash or ''}|{','.join(map(str, tokens))}".encode("utf-8")
    ).hexdigest()

class DoubleFreeError(RuntimeError):
    pass

class HashCollisionError(ValueError):
    pass

@dataclass
class Block:
    block_id: int
    ref_cnt: int = 0
    block_hash: BlockHash | None = None
    tokens: tuple[int, ...] = ()
    in_free_queue: bool = True

class BlockManager:
    """教学版 BlockPool：refcount 管生命周期，hash 管复用，队列管淘汰。"""
    def __init__(
        self, num_blocks: int, block_size: int, enable_prefix_cache: bool = True,
        hash_fn: Callable[[BlockHash | None, tuple[int, ...]], BlockHash] | None = None,
    ) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks, self.block_size = num_blocks, block_size
        self.enable_prefix_cache = enable_prefix_cache
        self.hash_fn = hash_fn or default_block_hash
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_queue: deque[int] = deque(range(num_blocks))
        self.hash_to_block_id: dict[BlockHash, int] = {}
        self.num_allocated = self.num_freed = self.num_hits = self.num_evictions = 0
    @property
    def num_free(self) -> int:
        return len(self.free_queue)
    def _get(self, block_id: int) -> Block:
        if not isinstance(block_id, int) or isinstance(block_id, bool):
            raise TypeError(f"block_id must be int, got {type(block_id).__name__}")
        if block_id < 0 or block_id >= self.num_blocks:
            raise IndexError(f"block_id {block_id} outside [0, {self.num_blocks})")
        return self.blocks[block_id]
    def _evict(self, block: Block) -> None:
        if block.block_hash is None or block.ref_cnt != 0:
            raise RuntimeError(f"cannot evict active block {block.block_id}")
        if self.hash_to_block_id.get(block.block_hash) == block.block_id:
            del self.hash_to_block_id[block.block_hash]
        block.block_hash, block.tokens = None, ()
        self.num_evictions += 1
    def allocate(self, n: int) -> list[int] | None:
        """从空闲队列队头取 n 块；不够时返回 None，由调度器等待或抢占。"""
        if not isinstance(n, int) or isinstance(n, bool):
            raise TypeError("n must be int")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        if n == 0:
            return []
        if n > len(self.free_queue):
            return None
        out: list[int] = []
        for _ in range(n):
            block = self.blocks[self.free_queue.popleft()]
            if block.ref_cnt != 0 or not block.in_free_queue:
                raise RuntimeError(f"free queue contains active block {block.block_id}")
            if block.block_hash is not None:
                self._evict(block)
            block.tokens, block.in_free_queue, block.ref_cnt = (), False, 1
            self.num_allocated += 1
            out.append(block.block_id)
        return out
    def free(self, block_ids: Sequence[int]) -> None:
        """归零的未缓存块放队头，缓存块放队尾，形成近似 LRU 驱逐顺序。"""
        front: list[int] = []
        back: list[int] = []
        for block_id in block_ids:
            block = self._get(block_id)
            if block.ref_cnt <= 0:
                raise DoubleFreeError(f"double free: block {block_id} ref_cnt={block.ref_cnt}")
            block.ref_cnt -= 1
            self.num_freed += 1
            if block.ref_cnt == 0:
                if block.in_free_queue:
                    raise RuntimeError(f"block {block_id} already in free queue")
                block.in_free_queue = True
                if block.block_hash is not None and self.enable_prefix_cache:
                    back.append(block_id)
                else:
                    front.append(block_id)
                    block.tokens = ()
        self.free_queue.extendleft(reversed(front))
        self.free_queue.extend(back)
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
    def acquire_prefix_blocks(self, block_ids: Sequence[int]) -> None:
        """命中共享：从空闲队列摘出或仅增加 refcount。"""
        for block_id in block_ids:
            block = self._get(block_id)
            if block.block_hash is None:
                raise ValueError(f"block {block_id} is not cached")
            if block.ref_cnt == 0:
                self.free_queue.remove(block_id)
                block.in_free_queue = False
            block.ref_cnt += 1
            self.num_hits += 1
    def cache_full_blocks(
        self, block_table: Sequence[int], token_ids: Sequence[int], num_computed_tokens: int
    ) -> int:
        """登记已算满的块；同内容已有缓存时保留既有索引。"""
        if not self.enable_prefix_cache or num_computed_tokens < self.block_size:
            return 0
        n_full = num_computed_tokens // self.block_size
        if len(block_table) < n_full or len(token_ids) < n_full * self.block_size:
            raise ValueError("block_table or token_ids shorter than full blocks")
        newly, parent = 0, None
        for i in range(n_full):
            chunk = tuple(token_ids[i * self.block_size : (i + 1) * self.block_size])
            h = self.hash_fn(parent, chunk)
            block = self._get(block_table[i])
            if block.ref_cnt <= 0:
                raise RuntimeError(f"cannot cache free block {block.block_id}")
            if block.block_hash is None:
                existing = self.hash_to_block_id.get(h)
                if existing is None:
                    block.block_hash, block.tokens = h, chunk
                    self.hash_to_block_id[h] = block.block_id
                    newly += 1
                elif self.blocks[existing].tokens != chunk:
                    raise HashCollisionError(f"hash collision on {h[:12]}...")
            elif block.block_hash != h or block.tokens != chunk:
                raise RuntimeError(f"cached block {block.block_id} mismatches token history")
            parent = h
        return newly
    def assert_writable(self, block_ids: Sequence[int]) -> None:
        """写前守卫：只有未缓存且被请求独占的块可接收新 KV。"""
        for block_id in block_ids:
            block = self._get(block_id)
            if block.ref_cnt <= 0 or block.block_hash is not None or block.in_free_queue:
                raise RuntimeError(
                    f"block {block_id} not writable (ref_cnt={block.ref_cnt}, "
                    f"cached={block.block_hash is not None})"
                )
    def assert_invariants(self) -> None:
        if len(set(self.free_queue)) != len(self.free_queue):
            raise AssertionError("free_queue has duplicates")
        for block in self.blocks:
            if block.in_free_queue != (block.ref_cnt == 0):
                raise AssertionError(f"block {block.block_id} queue/refcnt mismatch")
