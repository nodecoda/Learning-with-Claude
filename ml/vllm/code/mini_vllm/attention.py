"""分页 attention：slot_mapping、物理 KV 池与 block table gather。"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Sequence
import torch

def cdiv(a: int, b: int) -> int:
    if b <= 0 or a < 0:
        raise ValueError("cdiv requires a >= 0 and b > 0")
    return (a + b - 1) // b if a > 0 else 0

def build_slot_mapping(
    positions: Sequence[int], block_table: Sequence[int], block_size: int, num_blocks: int
) -> list[int]:
    """slot = block_table[pos // block_size] * block_size + pos % block_size。"""
    if block_size <= 0 or num_blocks <= 0:
        raise ValueError("block_size and num_blocks must be positive")
    slots: list[int] = []
    for pos in positions:
        if pos < 0:
            raise ValueError(f"position must be non-negative, got {pos}")
        logical = pos // block_size
        if logical >= len(block_table):
            raise IndexError(f"logical block {logical} not mapped by block_table")
        phys = block_table[logical]
        if phys < 0 or phys >= num_blocks:
            raise IndexError(f"physical block {phys} outside [0, {num_blocks})")
        slots.append(phys * block_size + pos % block_size)
    if len(set(slots)) != len(slots):
        raise ValueError(f"duplicate physical slot in mapping: {slots}")
    return slots

def causal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    query_positions: Sequence[int], scale: float | None = None,
) -> torch.Tensor:
    """q 的绝对位置只看到 key_pos <= query_pos；k/v 覆盖 0..seq_len-1。"""
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q/k/v must be 3-D [tokens, heads, head_dim]")
    q_len, heads, dim = q.shape
    seq_len, kv_heads, kv_dim = k.shape
    if v.shape != k.shape or dim != kv_dim or len(query_positions) != q_len:
        raise ValueError("k/v/query_positions shape mismatch")
    if heads % kv_heads != 0:
        raise ValueError("num_heads must be a multiple of num_kv_heads")
    if q_len == 0:
        return torch.empty((0, heads, dim), dtype=q.dtype)
    if query_positions[-1] >= seq_len:
        raise ValueError(f"query position {query_positions[-1]} >= seq_len {seq_len}")
    if heads != kv_heads:
        k = k.repeat_interleave(heads // kv_heads, dim=1)
        v = v.repeat_interleave(heads // kv_heads, dim=1)
    scale = scale if scale is not None else 1.0 / math.sqrt(dim)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
    q_pos = torch.tensor(list(query_positions), dtype=torch.long)
    allowed = torch.arange(seq_len).unsqueeze(0) <= q_pos.unsqueeze(1)
    scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
    return torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v.float()).to(q.dtype)

@dataclass
class PagedKVCache:
    """物理 KV 池，形状 [num_layers, num_blocks * block_size, kv_heads, head_dim]。"""
    num_layers: int
    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype = torch.float32
    def __post_init__(self) -> None:
        if min(self.num_layers, self.num_blocks, self.block_size,
               self.num_kv_heads, self.head_dim) <= 0:
            raise ValueError("all PagedKVCache dimensions must be positive")
        shape = (self.num_layers, self.num_blocks * self.block_size,
                 self.num_kv_heads, self.head_dim)
        self.k = torch.full(shape, float("nan"), dtype=self.dtype)
        self.v = torch.full(shape, float("nan"), dtype=self.dtype)
    def write_layer(
        self, layer: int, slot_mapping: Sequence[int],
        keys: torch.Tensor, values: torch.Tensor,
    ) -> None:
        """把本层当前 query 的 K/V 写入 slot_mapping 指向的物理槽位。"""
        if layer < 0 or layer >= self.num_layers:
            raise IndexError(f"layer {layer} outside [0, {self.num_layers})")
        if keys.shape != values.shape or keys.ndim != 3 or keys.shape[1:] != (
            self.num_kv_heads, self.head_dim
        ):
            raise ValueError(f"k/v shape {tuple(keys.shape)} does not match KV cache")
        if keys.shape[0] != len(slot_mapping):
            raise ValueError("k token count must equal len(slot_mapping)")
        slots = list(slot_mapping)
        if not slots:
            return
        if any(s < 0 or s >= self.num_blocks * self.block_size for s in slots):
            raise IndexError("slot_mapping outside KV cache slots")
        if len(set(slots)) != len(slots):
            raise ValueError(f"duplicate physical slot in write: {slots}")
        idx = torch.tensor(slots, dtype=torch.long)
        self.k[layer, idx] = keys.to(self.dtype)
        self.v[layer, idx] = values.to(self.dtype)
    def slots_for_request(self, block_table: Sequence[int], seq_len: int) -> list[int]:
        """返回前 seq_len 个逻辑位置的物理槽位，顺序即 token 顺序。"""
        if seq_len < 0:
            raise ValueError(f"seq_len must be non-negative, got {seq_len}")
        needed = cdiv(seq_len, self.block_size)
        if needed > len(block_table):
            raise IndexError(f"block_table has {len(block_table)} entries, need {needed}")
        used = list(block_table[:needed])
        if any(p < 0 or p >= self.num_blocks for p in used):
            raise IndexError(f"physical block outside [0, {self.num_blocks}): {used}")
        if len(set(used)) != len(used):
            raise ValueError(f"block_table has duplicate physical blocks: {used}")
        slots: list[int] = []
        for logical, phys in enumerate(used):
            valid = min(self.block_size, seq_len - logical * self.block_size)
            slots.extend(range(phys * self.block_size, phys * self.block_size + valid))
        return slots
    def gather_layer(
        self, layer: int, block_table: Sequence[int], seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """按 block table gather 本层 0..seq_len-1 的 K/V，并做 NaN 未写槽位守卫。"""
        if layer < 0 or layer >= self.num_layers:
            raise IndexError(f"layer {layer} outside [0, {self.num_layers})")
        slots = self.slots_for_request(block_table, seq_len)
        if not slots:
            empty = torch.empty((0, self.num_kv_heads, self.head_dim), dtype=self.dtype)
            return empty, empty.clone()
        idx = torch.tensor(slots, dtype=torch.long)
        k, v = self.k[layer, idx], self.v[layer, idx]
        if torch.isnan(k).any() or torch.isnan(v).any():
            raise RuntimeError("gather read an unwritten slot (NaN guard)")
        return k, v
