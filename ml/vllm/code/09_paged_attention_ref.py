"""Ch 09 PagedAttention 参考实现：block table -> gather K/V -> attention -> 与朴素 attention 对拍。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/09_paged_attention_ref.py

不启动 vLLM 引擎；纯 PyTorch CPU 实现。包含：
  - PagedKVCache：按 (block_id, block_size) 展平的物理 KV 池与 slot_mapping 写入
  - paged_attention：按 block table 逐块 gather 后做 causal attention（数学参考）
  - paged_attention_online：按块 online softmax（贴近 kernel 的读法，不物化完整 K/V）
  - 与朴素 attention 对拍：GQA、block_size 非整除、空块/空 query、前缀共享与故意报错
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch


def cdiv(a: int, b: int) -> int:
    """向上取整除法：ceil(a / b)，要求 b > 0、a >= 0。"""
    if b <= 0:
        raise ValueError(f"divisor must be positive, got {b}")
    if a < 0:
        raise ValueError(f"dividend must be non-negative, got {a}")
    return (a + b - 1) // b if a > 0 else 0


def validate_block_table(
    block_table: Sequence[int],
    num_tokens: int,
    block_size: int,
    num_blocks: int,
) -> int:
    """校验 block table 覆盖 num_tokens，返回需要的逻辑块数。"""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
    if num_blocks <= 0:
        raise ValueError(f"num_blocks must be positive, got {num_blocks}")
    needed = cdiv(num_tokens, block_size)
    if len(block_table) < needed:
        raise IndexError(
            f"logical block {len(block_table)} not mapped: block_table has "
            f"{len(block_table)} entries, but {num_tokens} tokens at "
            f"block_size={block_size} need {needed} blocks"
        )
    used = list(block_table[:needed])
    for logical, phys in enumerate(used):
        if phys < 0 or phys >= num_blocks:
            raise IndexError(
                f"logical block {logical} maps to physical block {phys}, "
                f"outside [0, {num_blocks})"
            )
    if len(set(used)) != len(used):
        raise ValueError(f"block_table has duplicate physical blocks: {used}")
    return needed


def build_slot_mapping(
    positions: Sequence[int],
    block_table: Sequence[int],
    block_size: int,
    num_blocks: int | None = None,
) -> list[int]:
    """pos -> logical block -> physical block -> 物理槽位。

    slot = block_table[pos // block_size] * block_size + (pos % block_size)
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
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
        if phys < 0 or (num_blocks is not None and phys >= num_blocks):
            raise IndexError(
                f"logical block {logical} maps to physical block {phys}, "
                f"outside [0, {num_blocks})"
            )
        slots.append(phys * block_size + pos % block_size)
    if len(set(slots)) != len(slots):
        raise ValueError(f"duplicate physical slot in write: {slots}")
    return slots


@dataclass
class PagedKVCache:
    """物理 KV 池：扁平化为 [num_blocks * block_size, num_kv_heads, head_dim]。

    未写入的槽位刻意填成 NaN：只要 gather 越界读到块内未使用槽位，输出就会变成
    NaN，比较立刻失败。这比“悄悄读到 0”更接近真实 kernel 的越界风险。
    """

    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if self.num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {self.num_blocks}")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.num_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("num_kv_heads and head_dim must be positive")
        self.k_cache = torch.full(
            (self.num_blocks * self.block_size, self.num_kv_heads, self.head_dim),
            float("nan"),
            dtype=self.dtype,
        )
        self.v_cache = torch.full_like(self.k_cache, float("nan"))

    @property
    def num_slots(self) -> int:
        return self.num_blocks * self.block_size

    def write(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        positions: Sequence[int],
        block_table: Sequence[int],
    ) -> list[int]:
        """按 slot_mapping 把新算出的 K/V 写入物理池。"""
        if keys.shape != values.shape:
            raise ValueError(
                f"keys shape {tuple(keys.shape)} != values shape {tuple(values.shape)}"
            )
        if keys.ndim != 3:
            raise ValueError(f"keys must be [n, kv_heads, head_dim], got {tuple(keys.shape)}")
        if keys.shape[0] != len(positions):
            raise ValueError(
                f"keys has {keys.shape[0]} tokens but positions has {len(positions)}"
            )
        if keys.shape[1] != self.num_kv_heads or keys.shape[2] != self.head_dim:
            raise ValueError(
                f"keys shape {tuple(keys.shape)} does not match cache "
                f"(kv_heads={self.num_kv_heads}, head_dim={self.head_dim})"
            )
        slots = build_slot_mapping(
            positions, block_table, self.block_size, num_blocks=self.num_blocks
        )
        idx = torch.tensor(slots, dtype=torch.long)
        self.k_cache[idx] = keys.to(self.dtype)
        self.v_cache[idx] = values.to(self.dtype)
        return slots

    def slots_for_request(
        self, block_table: Sequence[int], seq_len: int
    ) -> torch.Tensor:
        """返回前 seq_len 个 token 的扁平槽位下标，顺序即 token 位置顺序。"""
        needed = validate_block_table(
            block_table, seq_len, self.block_size, self.num_blocks
        )
        if seq_len == 0:
            return torch.empty(0, dtype=torch.long)
        phys = torch.tensor(list(block_table[:needed]), dtype=torch.long)
        offsets = torch.arange(self.block_size, dtype=torch.long)
        slots = (phys[:, None] * self.block_size + offsets[None, :]).reshape(-1)
        return slots[:seq_len]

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


def _check_gqa(q_heads: int, kv_heads: int) -> int:
    if kv_heads <= 0 or q_heads % kv_heads != 0:
        raise ValueError(
            f"num_heads ({q_heads}) must be a positive multiple of "
            f"num_kv_heads ({kv_heads})"
        )
    return q_heads // kv_heads


def naive_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_start: int = 0,
    causal: bool = True,
) -> torch.Tensor:
    """朴素 dense attention：query/context 都已是连续 token 顺序。

    query: [q_len, num_heads, head_dim]
    key/value: [kv_len, num_kv_heads, head_dim]
    query_start: query[0] 在整条序列中的 token 位置（prefill 为 0，decode 为 seq_len-1）
    """
    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
        raise ValueError("query/key/value must be 3-D tensors")
    q_len, num_heads, head_dim = query.shape
    kv_len, num_kv_heads, kv_dim = key.shape
    if kv_dim != head_dim or value.shape != key.shape:
        raise ValueError("key/value shape mismatch")
    groups = _check_gqa(num_heads, num_kv_heads)
    if query_start < 0:
        raise ValueError(f"query_start must be non-negative, got {query_start}")
    if q_len == 0:
        return query.new_empty((0, num_heads, head_dim))
    if query_start + q_len > kv_len:
        raise ValueError(
            f"query positions [{query_start}, {query_start + q_len}) exceed "
            f"context length {kv_len}"
        )
    k = key.repeat_interleave(groups, dim=1) if groups > 1 else key
    v = value.repeat_interleave(groups, dim=1) if groups > 1 else value
    scores = torch.einsum("qhd,khd->hqk", query, k) / math.sqrt(head_dim)
    if causal:
        q_pos = torch.arange(query_start, query_start + q_len)
        k_pos = torch.arange(kv_len)
        mask = k_pos[None, :] > q_pos[:, None]
        scores = scores.masked_fill(mask[None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hqk,khd->qhd", probs, v)


def paged_attention(
    query: torch.Tensor,
    cache: PagedKVCache,
    block_table: Sequence[int],
    seq_len: int,
    query_start: int = 0,
    causal: bool = True,
) -> torch.Tensor:
    """数学参考实现：按 block table gather 出连续 K/V，再做 dense attention。"""
    q_len = query.shape[0]
    if query_start < 0 or seq_len < 0:
        raise ValueError("query_start and seq_len must be non-negative")
    if query_start + q_len != seq_len:
        raise ValueError(
            f"query_start ({query_start}) + q_len ({q_len}) must equal "
            f"seq_len ({seq_len})"
        )
    k, v = cache.gather(block_table, seq_len)
    return naive_attention(query, k, v, query_start=query_start, causal=causal)


def paged_attention_online(
    query: torch.Tensor,
    cache: PagedKVCache,
    block_table: Sequence[int],
    seq_len: int,
    query_start: int = 0,
    causal: bool = True,
) -> torch.Tensor:
    """按块读取 + online softmax：不物化完整 K/V，贴近 kernel 的实际读法。"""
    q_len, num_heads, head_dim = query.shape
    if query_start + q_len != seq_len:
        raise ValueError(
            f"query_start ({query_start}) + q_len ({q_len}) must equal "
            f"seq_len ({seq_len})"
        )
    if q_len == 0:
        return query.new_empty((0, num_heads, head_dim))
    groups = _check_gqa(num_heads, cache.num_kv_heads)
    n_blocks = validate_block_table(
        block_table, seq_len, cache.block_size, cache.num_blocks
    )
    scale = 1.0 / math.sqrt(head_dim)
    q_perm = query.permute(1, 0, 2)  # [H, q_len, D]
    q_pos = torch.arange(query_start, query_start + q_len)

    running_max = torch.full((num_heads, q_len), float("-inf"), dtype=query.dtype)
    running_sum = torch.zeros((num_heads, q_len), dtype=query.dtype)
    acc = torch.zeros((num_heads, q_len, head_dim), dtype=query.dtype)
    offsets = torch.arange(cache.block_size, dtype=torch.long)

    for logical in range(n_blocks):
        blk_start = logical * cache.block_size
        valid = min(cache.block_size, seq_len - blk_start)
        phys = block_table[logical]
        slots = phys * cache.block_size + offsets[:valid]
        k_blk = cache.k_cache[slots]  # [valid, Hkv, D]
        v_blk = cache.v_cache[slots]
        if torch.isnan(k_blk).any() or torch.isnan(v_blk).any():
            raise RuntimeError(f"paged online attention read NaN in block {logical}")
        if groups > 1:
            k_blk = k_blk.repeat_interleave(groups, dim=1)
            v_blk = v_blk.repeat_interleave(groups, dim=1)
        k_perm = k_blk.permute(1, 0, 2)  # [H, valid, D]
        v_perm = v_blk.permute(1, 0, 2)
        scores = torch.einsum("hqd,hkd->hqk", q_perm, k_perm) * scale
        if causal:
            k_pos = blk_start + torch.arange(valid)
            mask = k_pos[None, :] > q_pos[:, None]
            scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        block_max = scores.max(dim=-1).values
        new_max = torch.maximum(running_max, block_max)
        safe_max = torch.where(torch.isfinite(new_max), new_max, torch.zeros_like(new_max))
        alpha = torch.exp(running_max - safe_max)
        p = torch.exp(scores - safe_max.unsqueeze(-1))
        running_sum = running_sum * alpha + p.sum(dim=-1)
        acc = acc * alpha.unsqueeze(-1) + torch.einsum("hqk,hkd->hqd", p, v_perm)
        running_max = new_max

    out = acc / running_sum.unsqueeze(-1)
    return out.permute(1, 0, 2)


def _max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0 and b.numel() == 0:
        return 0.0
    return float((a - b).abs().max().item())


def expect_error(label: str, fn, expected: type[BaseException]) -> None:
    try:
        fn()
    except expected as exc:
        msg = str(exc).splitlines()[0]
        print(f"{label} -> {type(exc).__name__}: {msg}")
        return
    raise AssertionError(f"{label}: expected {expected.__name__}, but no error was raised")


def demo_basic_and_decode() -> None:
    torch.manual_seed(2026)
    num_heads, num_kv_heads, head_dim = 4, 2, 8
    block_size, num_blocks = 4, 12
    seq_len = 10
    block_table = [7, 2, 0]  # 故意打乱物理块顺序

    q = torch.randn(seq_len + 1, num_heads, head_dim)
    k = torch.randn(seq_len + 1, num_kv_heads, head_dim)
    v = torch.randn(seq_len + 1, num_kv_heads, head_dim)
    cache = PagedKVCache(num_blocks, block_size, num_kv_heads, head_dim)

    slots = cache.write(k[:seq_len], v[:seq_len], range(seq_len), block_table)
    print("== 1. 正常路径：GQA + 非连续物理块 + prefill/decode ==")
    print(f"block_size={block_size} seq_len={seq_len} blocks_needed={cdiv(seq_len, block_size)}")
    print(f"block_table={block_table} slots[:6]={slots[:6]} slots[-2:]={slots[-2:]}")
    last_phys = block_table[2]
    unused = [last_phys * block_size + 2, last_phys * block_size + 3]
    print(f"未写入槽位保持 NaN: {[bool(torch.isnan(cache.k_cache[i]).all()) for i in unused]}")

    out_ref = paged_attention(q[:seq_len], cache, block_table, seq_len=seq_len)
    out_naive = naive_attention(q[:seq_len], k[:seq_len], v[:seq_len])
    out_online = paged_attention_online(q[:seq_len], cache, block_table, seq_len=seq_len)
    print(f"prefill  max|paged-naive|={_max_diff(out_ref, out_naive):.3e} "
          f"max|online-naive|={_max_diff(out_online, out_naive):.3e}")
    assert torch.allclose(out_ref, out_naive, atol=1e-5)
    assert torch.allclose(out_online, out_naive, atol=1e-5)

    # decode：追加第 11 个 token（位置 10，逻辑块 2 偏移 2）
    decode_slots = cache.write(k[10:11], v[10:11], [10], block_table)
    dec_ref = paged_attention(q[10:11], cache, block_table, seq_len=11, query_start=10)
    dec_online = paged_attention_online(q[10:11], cache, block_table, seq_len=11, query_start=10)
    dec_naive = naive_attention(q[10:11], k[:11], v[:11], query_start=10)
    print(f"decode slot={decode_slots} max|paged-naive|={_max_diff(dec_ref, dec_naive):.3e} "
          f"max|online-naive|={_max_diff(dec_online, dec_naive):.3e}")
    assert torch.isfinite(dec_ref).all()
    assert torch.allclose(dec_ref, dec_naive, atol=1e-5)
    assert torch.allclose(dec_online, dec_naive, atol=1e-5)


def demo_nondivisible_and_empty() -> None:
    torch.manual_seed(7)
    print("\n== 2. 边界：block_size 非整除 / 单块短序列 / 空 query ==")
    for seq_len, block_size in [(10, 3), (3, 8), (8, 4)]:
        num_heads, num_kv_heads, head_dim = 2, 1, 4
        needed = cdiv(seq_len, block_size)
        block_table = [5, 1, 6, 2][:needed]
        cache = PagedKVCache(8, block_size, num_kv_heads, head_dim)
        q = torch.randn(seq_len, num_heads, head_dim)
        k = torch.randn(seq_len, num_kv_heads, head_dim)
        v = torch.randn(seq_len, num_kv_heads, head_dim)
        cache.write(k, v, range(seq_len), block_table)
        out = paged_attention(q, cache, block_table, seq_len=seq_len)
        ref = naive_attention(q, k, v)
        last_valid = (seq_len - 1) % block_size + 1
        print(f"seq_len={seq_len} block_size={block_size} blocks={needed} "
              f"last_block_valid={last_valid} unused_in_last={block_size - last_valid} "
              f"max_diff={_max_diff(out, ref):.3e}")
        assert torch.allclose(out, ref, atol=1e-5)

    cache = PagedKVCache(4, 4, 1, 4)
    empty_q = torch.randn(0, 2, 4)
    out = paged_attention(empty_q, cache, [], seq_len=0)
    print(f"空 query: block_table=[] seq_len=0 -> output shape={tuple(out.shape)}")
    assert out.shape == (0, 2, 4)


def demo_prefix_sharing() -> None:
    torch.manual_seed(11)
    print("\n== 3. 前缀共享：两个请求复用同一物理块 ==")
    num_heads, num_kv_heads, head_dim = 2, 1, 4
    block_size, shared_len, total_len = 4, 4, 9
    cache = PagedKVCache(8, block_size, num_kv_heads, head_dim)
    shared_k = torch.randn(shared_len, num_kv_heads, head_dim)
    shared_v = torch.randn(shared_len, num_kv_heads, head_dim)
    # 共享前缀是满块（4 token），放在物理块 5；两条请求尾部各自占块 3/1 与 2/0
    table_a, table_b = [5, 3, 1], [5, 2, 0]
    cache.write(shared_k, shared_v, range(shared_len), table_a)
    k_a = torch.cat([shared_k, torch.randn(total_len - shared_len, num_kv_heads, head_dim)])
    v_a = torch.cat([shared_v, torch.randn(total_len - shared_len, num_kv_heads, head_dim)])
    k_b = torch.cat([shared_k, torch.randn(total_len - shared_len, num_kv_heads, head_dim)])
    v_b = torch.cat([shared_v, torch.randn(total_len - shared_len, num_kv_heads, head_dim)])
    cache.write(k_a[shared_len:], v_a[shared_len:], range(shared_len, total_len), table_a)
    cache.write(k_b[shared_len:], v_b[shared_len:], range(shared_len, total_len), table_b)
    qa = torch.randn(1, num_heads, head_dim)
    qb = torch.randn(1, num_heads, head_dim)
    out_a = paged_attention(qa, cache, table_a, seq_len=total_len, query_start=total_len - 1)
    out_b = paged_attention(qb, cache, table_b, seq_len=total_len, query_start=total_len - 1)
    ref_a = naive_attention(qa, k_a[:total_len], v_a[:total_len], query_start=total_len - 1)
    ref_b = naive_attention(qb, k_b[:total_len], v_b[:total_len], query_start=total_len - 1)
    print(f"table_a={table_a} table_b={table_b} shared_block={table_a[0]}")
    print(f"max|A-naive|={_max_diff(out_a, ref_a):.3e} max|B-naive|={_max_diff(out_b, ref_b):.3e}")
    print(f"物理块占用: 共享={1} + 尾部 A={2} + 尾部 B={2} = 5 块；独立分配需 6 块")
    assert torch.allclose(out_a, ref_a, atol=1e-5)
    assert torch.allclose(out_b, ref_b, atol=1e-5)


def demo_errors() -> None:
    print("\n== 4. 故意改错：真实异常 ==")
    cache = PagedKVCache(8, 4, 2, 4)
    q2 = torch.randn(2, 4, 4)
    q5 = torch.randn(5, 4, 4)
    expect_error(
        "block_table 过短",
        lambda: paged_attention(q5, cache, [3], seq_len=5),
        IndexError,
    )
    expect_error(
        "物理块越界",
        lambda: paged_attention(q5, cache, [3, 99], seq_len=5),
        IndexError,
    )
    expect_error(
        "block_table 重复物理块",
        lambda: paged_attention(q5, cache, [3, 3], seq_len=5),
        ValueError,
    )
    expect_error(
        "block_size=0",
        lambda: PagedKVCache(4, 0, 2, 4),
        ValueError,
    )
    expect_error(
        "query_start + q_len != seq_len",
        lambda: paged_attention(q2, cache, [3], seq_len=3, query_start=0),
        ValueError,
    )
    k = torch.randn(2, 2, 4)
    v = torch.randn(2, 2, 4)
    expect_error(
        "write 的 token 数与 positions 不一致",
        lambda: cache.write(k, v, [0], [3]),
        ValueError,
    )
    # 未写就 gather 会撞上 NaN 守卫
    fresh = PagedKVCache(4, 4, 2, 4)
    expect_error(
        "gather 读到未写入槽位",
        lambda: paged_attention(torch.randn(1, 4, 4), fresh, [0], seq_len=1),
        RuntimeError,
    )


def main() -> None:
    demo_basic_and_decode()
    demo_nondivisible_and_empty()
    demo_prefix_sharing()
    demo_errors()
    print("\n全部断言通过。")


if __name__ == "__main__":
    main()
