"""Ch 06 分页内存模型：token 序列 -> block table -> slot_mapping 的可运行模拟。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/06_block_table_sim.py

本脚本不启动 vLLM 引擎；只读取 CacheConfig/KVCacheBlock/AttentionSpec 的真实默认值，
其余分页映射用纯 Python 复刻 vLLM V1 的 block table 逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from vllm.config.cache import CacheConfig
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import AttentionSpec


@dataclass
class BlockAllocator:
    """极简物理块分配器：只演示 block_id 的分配与耗尽，不含 refcount/cache。"""

    block_size: int
    num_blocks: int
    free_ids: list[int] = field(init=False)

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {self.num_blocks}")
        self.free_ids = list(range(self.num_blocks))

    @property
    def num_free(self) -> int:
        return len(self.free_ids)

    def allocate(self, n: int = 1) -> list[int]:
        if n > len(self.free_ids):
            # 与 vllm/v1/core/block_pool.py:691 的报错文案保持同构
            raise ValueError(f"Cannot get {n} free blocks from the pool")
        return [self.free_ids.pop(0) for _ in range(n)]

    def release(self, ids: list[int]) -> None:
        self.free_ids.extend(ids)


def build_block_table(
    token_ids: list[int], block_size: int, allocator: BlockAllocator
) -> list[int]:
    """为一条 token 序列分配物理块，返回 block table（逻辑块下标 -> 物理块 id）。"""
    num_blocks = (len(token_ids) + block_size - 1) // block_size
    return allocator.allocate(num_blocks)


def build_slot_mapping(
    token_ids: list[int], block_table: list[int], block_size: int
) -> list[int]:
    """把每个 token 的位置映射到 KV cache 扁平化的 slot 下标。

    公式：slot = block_table[token_pos // block_size] * block_size
                 + token_pos % block_size
    """
    slots: list[int] = []
    for pos in range(len(token_ids)):
        logical_block = pos // block_size
        if logical_block >= len(block_table):
            raise IndexError(
                f"logical block {logical_block} not mapped: "
                f"block_table has {len(block_table)} entries"
            )
        offset = pos % block_size
        physical_block = block_table[logical_block]
        slots.append(physical_block * block_size + offset)
    return slots


def invert_slot_mapping(
    slot_mapping: list[int], block_table: list[int], block_size: int
) -> list[tuple[int, int, int]]:
    """由 slot_mapping 还原 (token_pos, physical_block, offset)。"""
    physical_to_logical = {phys: idx for idx, phys in enumerate(block_table)}
    restored: list[tuple[int, int, int]] = []
    for pos, slot in enumerate(slot_mapping):
        physical_block, offset = divmod(slot, block_size)
        if physical_block not in physical_to_logical:
            raise ValueError(
                f"slot {slot} points to physical block {physical_block}, "
                f"not present in block_table {block_table}"
            )
        expected_logical = pos // block_size
        actual_logical = physical_to_logical[physical_block]
        if actual_logical != expected_logical:
            raise ValueError(
                f"token {pos} maps to logical block {actual_logical}, "
                f"expected {expected_logical}"
            )
        if offset != pos % block_size:
            raise ValueError(
                f"token {pos} has offset {offset}, expected {pos % block_size}"
            )
        restored.append((pos, physical_block, offset))
    return restored


def paged_stats(lengths: list[int], block_size: int) -> dict[str, float]:
    """按分页分配统计块数、slot 数、内部碎片。"""
    blocks = [(n + block_size - 1) // block_size for n in lengths]
    total_blocks = sum(blocks)
    slots = total_blocks * block_size
    used = sum(lengths)
    return {
        "blocks": total_blocks,
        "slots": slots,
        "used": used,
        "wasted": slots - used,
        "util_pct": 100.0 * used / slots if slots else 0.0,
    }


def main() -> None:
    print("== 1. 真实默认值（读取已安装的 vllm 0.35.0，不启动引擎）==")
    cache_cfg = CacheConfig()
    print(
        "CacheConfig.block_size =",
        cache_cfg.block_size,
        "| enable_prefix_caching =",
        cache_cfg.enable_prefix_caching,
        "| prefix_caching_hash_algo =",
        cache_cfg.prefix_caching_hash_algo,
    )
    blk = KVCacheBlock(7)
    print("KVCacheBlock(7) =", repr(blk))
    print("KVCacheBlock.__slots__ =", KVCacheBlock.__slots__)

    # opt-125m: 12 层、12 个 KV 头、head_dim 64、FP16
    attn_spec = AttentionSpec(
        block_size=cache_cfg.block_size,
        num_kv_heads=12,
        head_size=64,
        dtype=torch.float16,
    )
    print(
        "AttentionSpec(opt-125m, block_size=64).page_size_bytes =",
        attn_spec.page_size_bytes,
        "bytes =",
        attn_spec.page_size_bytes // 1024,
        "KiB (每层每块)",
    )
    print(
        "单层每 token 字节 =",
        attn_spec.state_content_size_bytes * attn_spec.num_heads,
        "| 12 层每 token 字节 =",
        attn_spec.state_content_size_bytes * attn_spec.num_heads * 12,
    )

    print("\n== 2. 6 个 token、block_size=4：block table 与 slot_mapping ==")
    block_size = 4
    allocator = BlockAllocator(block_size=block_size, num_blocks=8)
    tokens = [101, 202, 303, 404, 505, 606]
    table = build_block_table(tokens, block_size, allocator)
    slots = build_slot_mapping(tokens, table, block_size)
    restored = invert_slot_mapping(slots, table, block_size)
    print("tokens      =", tokens)
    print("block_table =", table, " (逻辑块 0,1 -> 物理块)")
    print("slot_mapping=", slots)
    print("restored    =", restored)
    assert slots == [0, 1, 2, 3, 4, 5]
    assert [pos for pos, _, _ in restored] == list(range(len(tokens)))
    assert allocator.num_free == 6

    print("\n== 3. 默认 block_size=64、150 token 的块数与内部碎片 ==")
    n_tokens = 150
    n_blocks = (n_tokens + 63) // 64
    allocated_slots = n_blocks * 64
    print(
        f"150 token -> {n_blocks} blocks -> {allocated_slots} slots, "
        f"有效 {n_tokens}, 空槽 {allocated_slots - n_tokens}"
    )
    assert n_blocks == 3 and allocated_slots == 192

    print("\n== 4. 前缀共享：两条序列复用物理块 ==")
    alloc2 = BlockAllocator(block_size=4, num_blocks=8)
    a_tokens = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]  # 10 个 token
    b_tokens = [11, 12, 13, 14, 15, 16, 17, 18, 99, 98]  # 前 8 个相同，后 2 个不同
    a_table = build_block_table(a_tokens, 4, alloc2)  # 3 块
    b_table = a_table[:2] + alloc2.allocate(1)  # 前 2 块共享，新分配 1 块
    a_slots = build_slot_mapping(a_tokens, a_table, 4)
    b_slots = build_slot_mapping(b_tokens, b_table, 4)
    print("A tokens =", a_tokens)
    print("A table  =", a_table, "| A slots =", a_slots)
    print("B tokens =", b_tokens)
    print("B table  =", b_table, "| B slots =", b_slots)
    print("共享前 8 token 的 slot 相同:", a_slots[:8] == b_slots[:8])
    print("不同尾部 2 token 的 slot 不同:", a_slots[8:] != b_slots[8:])
    print(
        "独立分配需 6 块；共享后实际 4 块，节省 2 块 =",
        f"{2 / 6 * 100:.1f}%",
    )
    assert a_slots[:8] == b_slots[:8]
    assert a_slots[8:] != b_slots[8:]
    assert len(set(a_table) | set(b_table)) == 4

    print("\n== 5. 三条不等长序列的 batch：分页 vs 连续预留 max_model_len ==")
    seq_lens = [6, 11, 13]
    stats = paged_stats(seq_lens, block_size=4)
    max_model_len = 256
    contiguous_slots = len(seq_lens) * max_model_len
    print(
        f"seq_lens={seq_lens}, block_size=4 -> {stats['blocks']} blocks, "
        f"{stats['slots']} slots, used={stats['used']}, wasted={stats['wasted']}, "
        f"util={stats['util_pct']:.1f}%"
    )
    print(
        f"若每条请求连续预留 max_model_len={max_model_len}: "
        f"{contiguous_slots} slots, util={100.0 * sum(seq_lens) / contiguous_slots:.1f}%"
    )
    assert stats["blocks"] == 9 and stats["slots"] == 36
    assert stats["wasted"] == 6

    print("\n== 6. 边界：空序列与恰好整块 ==")
    alloc3 = BlockAllocator(block_size=4, num_blocks=4)
    print("空序列 block_table =", build_block_table([], 4, alloc3))
    print("空序列 slot_mapping =", build_slot_mapping([], [], 4))
    t4 = [1, 2, 3, 4]
    tb4 = build_block_table(t4, 4, alloc3)
    print("4 token (整块) table =", tb4, "slots =", build_slot_mapping(t4, tb4, 4))
    assert len(tb4) == 1

    print("\n== 7. 故意改错：超分配与 block_table 过短 ==")
    try:
        BlockAllocator(block_size=4, num_blocks=4).allocate(5)
    except ValueError as exc:
        print("超分配 ->", type(exc).__name__, ":", exc)
    try:
        build_slot_mapping([1, 2, 3, 4, 5, 6], [0], 4)
    except IndexError as exc:
        print("block_table 过短 ->", type(exc).__name__, ":", exc)
    try:
        invert_slot_mapping([999], [0], 4)
    except ValueError as exc:
        print("slot 指向未映射物理块 ->", type(exc).__name__, ":", exc)

    print("\n全部断言通过。")


if __name__ == "__main__":
    main()
