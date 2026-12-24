"""pytest tests for 09_paged_attention_ref.py.

运行（仓库根目录）：
  .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/09_paged_attention_tests.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


paged = _load("paged_attention_ref", "09_paged_attention_ref.py")


def _make_case(seq_len, block_size, num_heads, num_kv_heads, head_dim, seed=0):
    g = torch.Generator().manual_seed(seed)
    needed = paged.cdiv(seq_len, block_size)
    num_blocks = needed + 4
    # 打乱物理块编号，证明块表间接层真正生效
    perm = torch.randperm(num_blocks, generator=g).tolist()
    block_table = perm[:needed]
    q = torch.randn(seq_len, num_heads, head_dim, generator=g)
    k = torch.randn(seq_len, num_kv_heads, head_dim, generator=g)
    v = torch.randn(seq_len, num_kv_heads, head_dim, generator=g)
    cache = paged.PagedKVCache(num_blocks, block_size, num_kv_heads, head_dim)
    cache.write(k, v, range(seq_len), block_table)
    return cache, block_table, q, k, v


@pytest.mark.parametrize("seq_len", [1, 2, 5, 10, 17])
@pytest.mark.parametrize("block_size", [1, 3, 4, 8, 16])
@pytest.mark.parametrize("q_heads,kv_heads", [(4, 1), (4, 2), (4, 4)])
@pytest.mark.parametrize("q_len", [1, None])
def test_paged_and_online_match_naive(seq_len, block_size, q_heads, kv_heads, q_len):
    if q_len is None:
        q_len = seq_len
    cache, block_table, q, k, v = _make_case(seq_len, block_size, q_heads, kv_heads, 8)
    start = seq_len - q_len
    out_ref = paged.paged_attention(
        q[start:], cache, block_table, seq_len=seq_len, query_start=start
    )
    out_online = paged.paged_attention_online(
        q[start:], cache, block_table, seq_len=seq_len, query_start=start
    )
    out_naive = paged.naive_attention(q[start:], k, v, query_start=start)
    torch.testing.assert_close(out_ref, out_naive, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_online, out_naive, atol=1e-5, rtol=1e-5)


def test_partial_block_unused_slots_are_nan_but_never_read():
    seq_len, block_size = 10, 3
    cache, block_table, q, k, v = _make_case(seq_len, block_size, 2, 1, 4)
    needed = paged.cdiv(seq_len, block_size)
    last_phys = block_table[needed - 1]
    written_in_last = (seq_len - 1) % block_size + 1
    unused = [
        last_phys * block_size + offset
        for offset in range(written_in_last, block_size)
    ]
    assert unused and all(bool(torch.isnan(cache.k_cache[i]).all()) for i in unused)
    out = paged.paged_attention(q, cache, block_table, seq_len=seq_len)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, paged.naive_attention(q, k, v), atol=1e-5, rtol=1e-5)


def test_empty_query_and_empty_sequence():
    cache = paged.PagedKVCache(4, 4, 1, 4)
    slots = cache.slots_for_request([], 0)
    assert slots.numel() == 0
    out = paged.paged_attention(torch.empty(0, 2, 4), cache, [], seq_len=0)
    assert out.shape == (0, 2, 4)
    online = paged.paged_attention_online(torch.empty(0, 2, 4), cache, [], seq_len=0)
    assert online.shape == (0, 2, 4)


def test_prefix_sharing_with_two_tables():
    torch.manual_seed(5)
    bs, shared, total = 4, 4, 9
    kvh, hd, nh = 1, 4, 2
    cache = paged.PagedKVCache(8, bs, kvh, hd)
    sk = torch.randn(shared, kvh, hd)
    sv = torch.randn(shared, kvh, hd)
    ta, tb = [5, 3, 1], [5, 2, 0]
    cache.write(sk, sv, range(shared), ta)
    ka = torch.cat([sk, torch.randn(total - shared, kvh, hd)])
    va = torch.cat([sv, torch.randn(total - shared, kvh, hd)])
    kb = torch.cat([sk, torch.randn(total - shared, kvh, hd)])
    vb = torch.cat([sv, torch.randn(total - shared, kvh, hd)])
    cache.write(ka[shared:], va[shared:], range(shared, total), ta)
    cache.write(kb[shared:], vb[shared:], range(shared, total), tb)
    qa = torch.randn(1, nh, hd)
    qb = torch.randn(1, nh, hd)
    oa = paged.paged_attention(qa, cache, ta, seq_len=total, query_start=total - 1)
    ob = paged.paged_attention(qb, cache, tb, seq_len=total, query_start=total - 1)
    ra = paged.naive_attention(qa, ka, va, query_start=total - 1)
    rb = paged.naive_attention(qb, kb, vb, query_start=total - 1)
    torch.testing.assert_close(oa, ra, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ob, rb, atol=1e-5, rtol=1e-5)


def test_errors():
    cache = paged.PagedKVCache(8, 4, 2, 4)
    q5 = torch.randn(5, 4, 4)
    q2 = torch.randn(2, 4, 4)
    with pytest.raises(IndexError, match="not mapped"):
        paged.paged_attention(q5, cache, [3], seq_len=5)
    with pytest.raises(IndexError, match="outside"):
        paged.paged_attention(q5, cache, [3, 99], seq_len=5)
    with pytest.raises(ValueError, match="duplicate"):
        paged.paged_attention(q5, cache, [3, 3], seq_len=5)
    with pytest.raises(ValueError, match="block_size"):
        paged.PagedKVCache(4, 0, 2, 4)
    with pytest.raises(ValueError, match="must equal"):
        paged.paged_attention(q2, cache, [3], seq_len=3, query_start=0)
    fresh = paged.PagedKVCache(4, 4, 2, 4)
    with pytest.raises(RuntimeError, match="unwritten slot"):
        paged.paged_attention(torch.randn(1, 4, 4), fresh, [0], seq_len=1)
