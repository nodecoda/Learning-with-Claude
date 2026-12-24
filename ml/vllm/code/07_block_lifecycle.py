"""Ch 07 BlockPool 与引用计数：生命周期状态机、free queue 顺序与错误用例。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/07_block_lifecycle.py

前半部分是纯 Python 状态机（含显式不变量检查），后半部分用真实
vllm.v1.core.block_pool.BlockPool 回放同一组操作并对照其真实报错。
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash


@dataclass(eq=False)
class SimBlock:
    block_id: int
    ref_cnt: int = 0
    block_hash: str | None = None
    is_null: bool = False


class SimBlockPool:
    """镜像 vllm/v1/core/block_pool.py 的核心规则，但队列用 list 便于观察。

    真实 BlockPool 用双向链表（FreeKVCacheBlockQueue）把 remove 做到 O(1)；
    这里用 list，教学上更直观，复杂度差异会在章节里说明。
    """

    def __init__(self, num_gpu_blocks: int, enable_caching: bool = True) -> None:
        if num_gpu_blocks <= 0:
            raise ValueError("num_gpu_blocks must be positive")
        self.enable_caching = enable_caching
        self.blocks = [SimBlock(i) for i in range(num_gpu_blocks)]
        # 与真实 BlockPool.__init__ 一致：block 0 被保留为 null_block
        self.null_block = self.blocks[0]
        self.null_block.is_null = True
        self.free_queue: list[SimBlock] = self.blocks[1:]
        # hash -> [block_id, ...]：保留重复项，get_one_block 取第一个
        self.hash_to_ids: dict[str, list[int]] = {}
        self.op_log: list[str] = []

    # ---------- 观察辅助 ----------
    @property
    def num_free(self) -> int:
        return len(self.free_queue)

    def queue_ids(self) -> list[int]:
        return [b.block_id for b in self.free_queue]

    def state(self, block: SimBlock) -> str:
        if block.is_null:
            return "NULL"
        if block.ref_cnt > 0:
            return "CACHED_IN_USE" if block.block_hash else "ALLOCATED"
        return "CACHED_FREE" if block.block_hash else "FREE"

    def verify(self) -> None:
        """每次操作后检查不变量；真实实现没有这么密的检查，靠调用方保证。"""
        for b in self.blocks:
            if b.is_null:
                assert b.ref_cnt == 0
                assert b not in self.free_queue
                continue
            in_queue = b in self.free_queue
            if b.ref_cnt < 0:
                raise AssertionError(f"block {b.block_id} has negative ref_cnt {b.ref_cnt}")
            if b.ref_cnt == 0:
                assert in_queue, f"free block {b.block_id} missing from free queue"
            else:
                assert not in_queue, f"in-use block {b.block_id} still in free queue"
        assert len(set(self.free_queue)) == len(self.free_queue)
        assert self.num_free == sum(1 for b in self.blocks if not b.is_null and b.ref_cnt == 0)

    # ---------- 生命周期操作 ----------
    def get_new_blocks(self, n: int) -> list[SimBlock]:
        if n > self.num_free:
            raise ValueError(f"Cannot get {n} free blocks from the pool")
        ret = self.free_queue[:n]
        del self.free_queue[:n]
        for block in ret:
            assert block.ref_cnt == 0, f"allocating block {block.block_id} with ref_cnt={block.ref_cnt}"
            if self.enable_caching and block.block_hash is not None:
                self._evict_hash(block)
            block.ref_cnt = 1
        self.op_log.append(f"get_new_blocks({n}) -> {[b.block_id for b in ret]}")
        self.verify()
        return ret

    def touch(self, blocks: list[SimBlock]) -> None:
        for block in blocks:
            if block.is_null:
                continue
            if block.ref_cnt == 0:
                self.free_queue.remove(block)
            block.ref_cnt += 1
        self.op_log.append(f"touch({[b.block_id for b in blocks]})")
        self.verify()

    def free_blocks(self, ordered_blocks: list[SimBlock]) -> None:
        to_evict_first: list[SimBlock] = []
        to_evict_last: list[SimBlock] = []
        for block in ordered_blocks:
            if block.is_null:
                continue
            if block.ref_cnt <= 0:
                raise RuntimeError(
                    f"double free: block {block.block_id} has ref_cnt={block.ref_cnt}"
                )
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                if block.block_hash is None or not self.enable_caching:
                    to_evict_first.append(block)  # LIFO：放队头，优先复用
                else:
                    to_evict_last.append(block)  # FIFO：放队尾，按 LRU 淘汰
        self.free_queue[0:0] = to_evict_first
        self.free_queue.extend(to_evict_last)
        self.op_log.append(
            f"free_blocks({[b.block_id for b in ordered_blocks]}) -> "
            f"queue={self.queue_ids()}"
        )
        self.verify()

    def cache_block(self, block: SimBlock, block_hash: str) -> None:
        assert block.ref_cnt > 0 and block.block_hash is None
        block.block_hash = block_hash
        self.hash_to_ids.setdefault(block_hash, []).append(block.block_id)
        self.verify()

    def get_cached_block(self, block_hash: str) -> SimBlock | None:
        ids = self.hash_to_ids.get(block_hash)
        if not ids:
            return None
        return self.blocks[ids[0]]

    def _evict_hash(self, block: SimBlock) -> bool:
        assert block.block_hash is not None
        ids = self.hash_to_ids.get(block.block_hash)
        if ids and block.block_id in ids:
            ids.remove(block.block_id)
            if not ids:
                del self.hash_to_ids[block.block_hash]
        block.block_hash = None
        return True

    def lookup_and_touch(self, block_hash: str) -> SimBlock | None:
        block = self.get_cached_block(block_hash)
        if block is None:
            return None
        self.touch([block])
        return block


def print_state(pool: SimBlockPool, title: str) -> None:
    print(f"\n-- {title} --")
    print("queue:", pool.queue_ids())
    for b in pool.blocks:
        h = b.block_hash if b.block_hash else "-"
        print(
            f"  block {b.block_id}: state={pool.state(b):<13} "
            f"ref_cnt={b.ref_cnt} hash={h}"
        )


def demo_sim() -> None:
    print("====== 1. 纯 Python 生命周期模拟（5 块，block 0 为 null_block）======")
    pool = SimBlockPool(num_gpu_blocks=5, enable_caching=True)
    print_state(pool, "初始：4 个 FREE 块")

    # 请求 A 拿 2 块，填满后写入 hash，然后逆序释放
    a_blocks = pool.get_new_blocks(2)
    pool.cache_block(a_blocks[0], "hA0")
    pool.cache_block(a_blocks[1], "hA1")
    pool.free_blocks(list(reversed(a_blocks)))
    print_state(pool, "A 逆序释放后：uncached 在队头，cached 追加到队尾（更深的尾块 2 排在块 1 前）")
    assert pool.queue_ids() == [3, 4, 2, 1]
    assert pool.state(pool.blocks[2]) == "CACHED_FREE"

    # 请求 B 命中 hA0：touch 把块 1 移出 free queue，ref_cnt=1
    hit = pool.lookup_and_touch("hA0")
    assert hit is pool.blocks[1]
    b_new = pool.get_new_blocks(1)
    print_state(pool, "B 命中 hA0 后 touch，再分配 1 块")
    assert pool.queue_ids() == [4, 2]
    assert pool.state(pool.blocks[1]) == "CACHED_IN_USE"
    assert b_new[0].block_id == 3

    # 请求 C 命中 hA1：块 2 也被 touch
    hit2 = pool.lookup_and_touch("hA1")
    assert hit2 is pool.blocks[2]
    assert pool.queue_ids() == [4]

    # B、C 结束：块 1、2 回到队尾（cached FIFO）
    pool.free_blocks([pool.blocks[1]])
    pool.free_blocks([pool.blocks[2]])
    print_state(pool, "B/C 释放后：cached 块 1、2 依次排队（块 1 更早释放，先被淘汰）")
    assert pool.queue_ids() == [4, 1, 2]

    # 分配 1 块拿未缓存的 4；再分配 1 块拿队头缓存块 1，触发 evict
    alloc = pool.get_new_blocks(2)
    assert [b.block_id for b in alloc] == [4, 1]
    print_state(pool, "分配 2 块：拿到 FREE 的 4 与 CACHED_FREE 的 1（1 被 evict hA0）")
    assert pool.get_cached_block("hA0") is None
    assert pool.get_cached_block("hA1") is pool.blocks[2]

    # 释放未缓存块展示 LIFO：块 3 后释放反而排在队头
    pool.free_blocks([pool.blocks[3]])
    pool.free_blocks([pool.blocks[4]])
    assert pool.queue_ids() == [4, 3, 2]
    alloc2 = pool.get_new_blocks(1)
    print("未缓存块 LIFO 复用：释放顺序 3 -> 4，下一次分配到", alloc2[0].block_id)
    assert alloc2[0].block_id == 4

    # 错误 1：超分配
    print("\n-- 错误用例：超分配 --")
    try:
        pool.get_new_blocks(99)
    except ValueError as exc:
        print("ValueError:", exc)
        assert str(exc) == "Cannot get 99 free blocks from the pool"

    # 错误 2：重复 free（模拟层有防御检查）
    print("\n-- 错误用例：重复 free --")
    blk = pool.get_new_blocks(1)[0]
    pool.free_blocks([blk])
    try:
        pool.free_blocks([blk])
    except RuntimeError as exc:
        print("RuntimeError:", exc)
        assert "double free" in str(exc)
    print_state(pool, "重复 free 被模拟层拦截后状态仍一致")


def queue_ids_real(pool: BlockPool) -> list[int]:
    out: list[int] = []
    cur = pool.free_block_queue.fake_free_list_head.next_free_block
    tail = pool.free_block_queue.fake_free_list_tail
    while cur is not None and cur is not tail:
        out.append(cur.block_id)
        cur = cur.next_free_block
    return out


def demo_real() -> None:
    print("\n====== 2. 真实 BlockPool 回放（vllm 0.35.0，5 块）======")
    pool = BlockPool(num_gpu_blocks=5, enable_caching=True, hash_block_size=4)
    print(
        "初始化: num_gpu_blocks=5, null_block_id=",
        pool.null_block.block_id,
        "num_free=",
        pool.get_num_free_blocks(),
        "queue=",
        queue_ids_real(pool),
    )
    blocks = pool.get_new_blocks(2)
    print("get_new_blocks(2) ->", [b.block_id for b in blocks], "queue=", queue_ids_real(pool))

    # 用真实 cache_full_blocks 写入两个 hash（只关心元数据，不需要 GPU）
    h0 = BlockHash(b"hA0")
    h1 = BlockHash(b"hA1")
    fake_request = SimpleNamespace(block_hashes=[h0, h1])
    pool.cache_full_blocks(
        request=fake_request,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=4,
        kv_cache_group_id=0,
    )
    print(
        "cache_full_blocks 后: block_hash_num_tokens=",
        [b.block_hash_num_tokens for b in blocks],
    )

    # 逆序释放：模拟请求 A 结束
    pool.free_blocks(list(reversed(blocks)))
    print("free_blocks(reversed) -> queue=", queue_ids_real(pool))

    # lookup + touch
    cached = pool.get_cached_block(h0, [0])
    assert cached is not None
    pool.touch(cached)
    print(
        "get_cached_block(h0) ->",
        [b.block_id for b in cached],
        "touch 后 ref_cnt=",
        cached[0].ref_cnt,
        "queue=",
        queue_ids_real(pool),
    )

    # 连续分配 3 块：3、4（未缓存），然后 2（cached -> evict h1）
    got = pool.get_new_blocks(3)
    print(
        "再 get_new_blocks(3) ->",
        [b.block_id for b in got],
        "queue=",
        queue_ids_real(pool),
    )
    print(
        "h0 仍命中:",
        pool.get_cached_block(h0, [0]) is not None,
        "| h1 已被 evict:",
        pool.get_cached_block(h1, [0]) is None,
    )
    assert pool.get_cached_block(h0, [0]) is not None
    assert pool.get_cached_block(h1, [0]) is None

    # 错误 1：真实超分配
    print("\n-- 真实错误：超分配 --")
    try:
        pool.get_new_blocks(10)
    except ValueError as exc:
        print("ValueError:", exc)

    # 错误 2：真实重复 free 的后果
    print("\n-- 真实错误：重复 free（没有即时检查，后面才炸）--")
    p2 = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=4)
    b = p2.get_new_blocks(1)[0]
    p2.free_blocks([b])
    p2.free_blocks([b])  # 故意重复 free
    print(
        "重复 free 后: block_id=",
        b.block_id,
        "ref_cnt=",
        b.ref_cnt,
        "get_num_free_blocks()=",
        p2.get_num_free_blocks(),
        "queue=",
        queue_ids_real(p2),
    )
    assert b.ref_cnt == -1
    try:
        p2.get_new_blocks(1)
    except AssertionError as exc:
        print("下一次 get_new_blocks(1) 才触发 AssertionError（assert block.ref_cnt == 0）")

    print("\n全部断言通过。")


if __name__ == "__main__":
    demo_sim()
    demo_real()
