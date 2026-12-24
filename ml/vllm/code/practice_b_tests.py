"""练习 B 的 pytest 测试：正常 / 边界 / 非法输入。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/practice_b_tests.py
"""

from __future__ import annotations

import importlib.util
import random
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


mini = _load("practice_b_mini", "practice_b_mini_vllm_block_manager.py")


# ---------- BlockManager：正常路径 ----------
def test_lifecycle_and_refcount():
    m = mini.BlockManager(num_blocks=5, block_size=4)
    assert m.free_order() == [0, 1, 2, 3, 4]
    a = m.allocate(2)
    assert a == [0, 1]
    assert m.num_free == 3 and m.blocks[0].ref_cnt == 1 and m.blocks[1].ref_cnt == 1

    m.share_block(0)
    assert m.blocks[0].ref_cnt == 2

    m.free([1])
    assert m.blocks[1].ref_cnt == 0
    assert m.block_state(1) == "FREE"
    assert m.free_order()[0] == 1  # 干净块放队头

    m.free([0])
    assert m.blocks[0].ref_cnt == 1
    assert 0 not in m.free_order()  # 仍有引用，不回队列

    m.free([0])
    assert m.blocks[0].ref_cnt == 0
    assert m.free_order()[0] == 0
    m.assert_invariants()


def test_prefix_cache_hit_chain():
    m = mini.BlockManager(num_blocks=6, block_size=4)
    blocks = m.allocate(2)
    m.write_tokens(blocks[0], 0, [1, 2, 3, 4])
    h0 = m.cache_full_block(blocks[0], None)
    m.write_tokens(blocks[1], 0, [5, 6, 7, 8])
    h1 = m.cache_full_block(blocks[1], h0)
    assert h0 and h1 and h0 != h1
    assert m.block_state(blocks[0]) == "CACHED_IN_USE"

    m.free(list(reversed(blocks)))
    assert m.block_state(blocks[0]) == "CACHED_FREE"
    table, cached = mini.prepare_request(m, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert cached == 8
    assert table[:2] == blocks and len(table) == 3
    assert m.blocks[blocks[0]].ref_cnt == 1  # 命中即 touch
    assert len(m.hash_to_block_id) == 2
    m.assert_invariants()


def test_prefix_cache_miss_and_partial_lookup():
    m = mini.BlockManager(num_blocks=4, block_size=4)
    b = m.allocate(1)[0]
    m.write_tokens(b, 0, [1, 2, 3, 4])
    m.cache_full_block(b)
    m.free([b])

    matched, cached = m.lookup_prefix([9, 2, 3, 4, 5])  # 首块 token 不同（5 token → 可查 1 块）
    assert matched == [] and cached == 0
    assert m.lookup_prefix([1, 2, 3]) == ([], 0)  # 不足一整块，不查缓存
    m.assert_invariants()


def test_eviction_lru_order():
    m = mini.BlockManager(num_blocks=4, block_size=4)
    blocks = m.allocate(2)
    m.write_tokens(blocks[0], 0, [1, 2, 3, 4])
    h0 = m.cache_full_block(blocks[0], None)
    m.write_tokens(blocks[1], 0, [5, 6, 7, 8])
    m.cache_full_block(blocks[1], h0)
    m.free(list(reversed(blocks)))  # 逆序释放：先淘汰链尾块
    assert m.free_order() == [2, 3, 1, 0]

    got = m.allocate(3)
    assert got == [2, 3, 1]
    assert m.num_evictions == 1 and m.free_order() == [0]
    matched, cached = m.lookup_prefix([1, 2, 3, 4, 5, 6, 7, 8])
    assert matched == [blocks[0]] and cached == 4

    m.free(matched)
    m.allocate(1)
    assert m.num_evictions == 2 and m.hash_to_block_id == {}
    assert m.lookup_prefix([1, 2, 3, 4, 5, 6, 7, 8]) == ([], 0)


def test_cache_disabled():
    m = mini.BlockManager(num_blocks=3, block_size=4, enable_prefix_cache=False)
    b = m.allocate(1)[0]
    m.write_tokens(b, 0, [1, 2, 3, 4])
    assert m.cache_full_block(b) is None
    m.free([b])
    assert m.block_state(b) == "FREE"
    assert m.lookup_prefix([1, 2, 3, 4]) == ([], 0)


# ---------- 边界与保护 ----------
def test_cow_and_shared_read_only():
    m = mini.BlockManager(num_blocks=4, block_size=4)
    x = m.allocate(1)[0]
    m.write_tokens(x, 0, [10, 11, 12])
    m.share_block(x)
    assert m.blocks[x].ref_cnt == 2

    with pytest.raises(mini.BlockNotWritableError, match="not writable"):
        m.write_tokens(x, 3, [13])

    y = m.ensure_writable(x)
    assert y != x
    assert m.blocks[y].tokens == (10, 11, 12)
    assert m.blocks[x].ref_cnt == 1 and m.blocks[y].ref_cnt == 1
    assert m.num_cows == 1

    m.write_tokens(y, 3, [13])
    m.write_tokens(x, 3, [14])  # x 此时独占，可写
    assert m.blocks[x].tokens == (10, 11, 12, 14)
    assert m.blocks[y].tokens == (10, 11, 12, 13)
    with pytest.raises(ValueError, match="full"):
        m.ensure_writable(x)
    m.assert_invariants()

    # 已缓存块即使 ref_cnt == 1 也不可写（镜像 is_block_writable）
    m2 = mini.BlockManager(num_blocks=4, block_size=4)
    z = m2.allocate(1)[0]
    m2.write_tokens(z, 0, [1, 2, 3, 4])
    m2.cache_full_block(z)
    assert m2.blocks[z].ref_cnt == 1 and not m2.is_writable(m2.blocks[z])
    with pytest.raises(mini.BlockNotWritableError):
        m2.write_tokens(z, 4, [5])


def test_cow_out_of_blocks():
    m = mini.BlockManager(num_blocks=1, block_size=4)
    x = m.allocate(1)[0]
    m.write_tokens(x, 0, [1, 2])
    m.share_block(x)
    with pytest.raises(mini.OutOfBlocksError):
        m.ensure_writable(x)
    assert m.blocks[x].ref_cnt == 2  # 失败时引用计数不变


# ---------- 非法输入与碰撞 ----------
def test_invalid_allocate_and_double_free():
    with pytest.raises(ValueError, match="num_blocks"):
        mini.BlockManager(0, 4)
    with pytest.raises(ValueError, match="block_size"):
        mini.BlockManager(4, 0)

    m = mini.BlockManager(num_blocks=2, block_size=4)
    with pytest.raises(ValueError, match="positive"):
        m.allocate(0)
    with pytest.raises(ValueError, match="positive"):
        m.allocate(-1)
    a = m.allocate(2)
    with pytest.raises(mini.OutOfBlocksError, match="Cannot get 1 free blocks"):
        m.allocate(1)
    m.free(a)
    with pytest.raises(mini.DoubleFreeError, match="double free"):
        m.free(a)
    with pytest.raises(IndexError, match="outside"):
        m.free([99])
    with pytest.raises(IndexError, match="outside"):
        m.share_block(-1)
    with pytest.raises(ValueError, match="free block"):
        m.share_block(0)


def test_write_validation():
    m = mini.BlockManager(num_blocks=2, block_size=4)
    b = m.allocate(1)[0]
    with pytest.raises(ValueError, match="non-empty"):
        m.write_tokens(b, 0, [])
    with pytest.raises(ValueError, match="append-only"):
        m.write_tokens(b, 1, [1])
    m.write_tokens(b, 0, [1, 2])
    with pytest.raises(ValueError, match="exceeds"):
        m.write_tokens(b, 2, [3, 4, 5])
    with pytest.raises(ValueError, match="only full blocks"):
        m.cache_full_block(b)
    m.free([b])
    with pytest.raises(ValueError, match="not allocated"):
        m.write_tokens(b, 0, [1])


def test_hash_collision_guard():
    def collide(parent, tokens):
        return "same-hash"

    m = mini.BlockManager(num_blocks=4, block_size=4, hash_fn=collide)
    b0, b1 = m.allocate(2)
    m.write_tokens(b0, 0, [1, 2, 3, 4])
    m.cache_full_block(b0, None)
    m.write_tokens(b1, 0, [5, 6, 7, 8])
    with pytest.raises(mini.HashCollisionError, match="hash collision"):
        m.cache_full_block(b1, None)
    assert m.num_collisions == 1
    assert m.hash_to_block_id == {"same-hash": b0}

    # 读侧碰撞：hash 命中但 token 不同 → 当 miss 处理，不 touch
    m2 = mini.BlockManager(num_blocks=4, block_size=4, hash_fn=collide)
    x = m2.allocate(1)[0]
    m2.write_tokens(x, 0, [1, 2, 3, 4])
    m2.cache_full_block(x)
    m2.free([x])
    matched, cached = m2.lookup_prefix([9, 9, 9, 9, 9])
    assert matched == [] and cached == 0
    assert m2.num_collisions == 1
    assert m2.blocks[x].ref_cnt == 0 and x in m2.free_queue


def test_random_operations_keep_invariants():
    rng = random.Random(20261224)
    m = mini.BlockManager(num_blocks=6, block_size=4)
    holds: list[int] = []
    for _ in range(120):
        op = rng.choice(["alloc", "free", "share", "write"])
        if op == "alloc":
            n = rng.randint(1, 2)
            if m.num_free >= n:
                ids = m.allocate(n)
                holds.extend(ids)
                for bid in ids:
                    m.write_tokens(bid, 0, [rng.randint(0, 99)])
            else:
                with pytest.raises(mini.OutOfBlocksError):
                    m.allocate(n)
        elif op == "free" and holds:
            bid = holds.pop(rng.randrange(len(holds)))
            m.free([bid])
        elif op == "share" and holds:
            bid = rng.choice(holds)
            m.share_block(bid)
            holds.append(bid)
        elif op == "write" and holds:
            bid = rng.choice(holds)
            b = m.blocks[bid]
            if m.is_writable(b) and len(b.tokens) < m.block_size:
                m.write_tokens(bid, len(b.tokens), [rng.randint(0, 99)])
        m.assert_invariants()
    for bid in holds:
        m.free([bid])
    m.assert_invariants()
    assert m.num_free == m.num_blocks


# ---------- 分页 attention ----------
@pytest.mark.parametrize("seq_len", [1, 5, 10, 17])
@pytest.mark.parametrize("block_size", [1, 3, 4, 8])
@pytest.mark.parametrize("q_len", [1, None])
def test_paged_attention_matches_naive(seq_len, block_size, q_len):
    torch.manual_seed(seq_len * 1000 + block_size)
    num_heads, num_kv_heads, head_dim = 4, 2, 4
    needed = mini.cdiv(seq_len, block_size)
    num_blocks = needed + 3
    table = torch.randperm(num_blocks).tolist()[:needed]  # 打乱物理块号
    kv = mini.PagedKVCache(num_blocks, block_size, num_kv_heads, head_dim)
    k = torch.randn(seq_len, num_kv_heads, head_dim)
    v = torch.randn(seq_len, num_kv_heads, head_dim)
    kv.write_slots(table, range(seq_len), k, v)

    ql = seq_len if q_len is None else q_len
    start = seq_len - ql
    q = torch.randn(ql, num_heads, head_dim)
    out = mini.paged_attention(q, kv, table, seq_len=seq_len, query_start=start)
    ref = mini.naive_attention(q, k, v, query_start=start)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_partial_block_unused_slots_are_nan_but_never_read():
    seq_len, block_size = 10, 4
    kv = mini.PagedKVCache(4, block_size, 2, 4)
    k = torch.randn(seq_len, 2, 4)
    v = torch.randn(seq_len, 2, 4)
    table = [3, 1, 0]
    kv.write_slots(table, range(seq_len), k, v)
    assert torch.isnan(kv.k[table[-1], 2:]).all()  # 10 = 2*4 + 2，后两槽未写
    q = torch.randn(seq_len, 4, 4)
    out = mini.paged_attention(q, kv, table, seq_len=seq_len, query_start=0)
    ref = mini.naive_attention(q, k, v, query_start=0)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    fresh = mini.PagedKVCache(2, block_size, 2, 4)
    with pytest.raises(RuntimeError, match="unwritten slot"):
        mini.paged_attention(torch.randn(1, 4, 4), fresh, [0], seq_len=1, query_start=0)


def test_empty_query():
    kv = mini.PagedKVCache(4, 4, 2, 4)
    q = torch.empty(0, 4, 4)
    out = mini.paged_attention(q, kv, [], seq_len=0)
    assert out.shape == (0, 4, 4)


def test_cow_paged_attention_scenario():
    torch.manual_seed(1)
    bs, nb, nh, kvh, hd = 4, 6, 4, 2, 4
    m = mini.BlockManager(nb, bs)
    kv = mini.PagedKVCache(nb, bs, kvh, hd)
    x = m.allocate(1)[0]
    m.write_tokens(x, 0, [10, 11, 12])
    shared_k = torch.randn(3, kvh, hd)
    shared_v = torch.randn(3, kvh, hd)
    kv.write_slots([x], [0, 1, 2], shared_k, shared_v)

    m.share_block(x)
    y = m.ensure_writable(x)
    m.write_tokens(y, 3, [13])
    assert torch.isnan(kv.k[x, 3]).all()
    kv.copy_block(x, y)
    assert torch.isnan(kv.k[y, 3]).all()
    k13 = torch.randn(1, kvh, hd)
    v13 = torch.randn(1, kvh, hd)
    kv.write_slots([y], [3], k13, v13)

    m.write_tokens(x, 3, [14])
    k14 = torch.randn(1, kvh, hd)
    v14 = torch.randn(1, kvh, hd)
    kv.write_slots([x], [3], k14, v14)

    assert m.blocks[x].tokens == (10, 11, 12, 14)
    assert m.blocks[y].tokens == (10, 11, 12, 13)
    q_a = torch.randn(1, nh, hd)
    q_b = torch.randn(1, nh, hd)
    k_a = torch.cat([shared_k, k14], dim=0)
    v_a = torch.cat([shared_v, v14], dim=0)
    k_b = torch.cat([shared_k, k13], dim=0)
    v_b = torch.cat([shared_v, v13], dim=0)
    out_a = mini.paged_attention(q_a, kv, [x], seq_len=4, query_start=3)
    out_b = mini.paged_attention(q_b, kv, [y], seq_len=4, query_start=3)
    torch.testing.assert_close(out_a, mini.naive_attention(q_a, k_a, v_a, query_start=3), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_b, mini.naive_attention(q_b, k_b, v_b, query_start=3), atol=1e-5, rtol=1e-5)

    # 不做 COW 的坏路径：B 的尾部 token 写进共享块，A 的结果被污染
    bad_kv = mini.PagedKVCache(nb, bs, kvh, hd)
    bad_kv.write_slots([x], [0, 1, 2], shared_k, shared_v)
    bad_kv.write_slots([x], [3], k13, v13)
    bad_out_a = mini.paged_attention(q_a, bad_kv, [x], seq_len=4, query_start=3)
    assert (bad_out_a - mini.naive_attention(q_a, k_a, v_a, query_start=3)).abs().max() > 1e-2


def test_paged_attention_errors():
    kv = mini.PagedKVCache(4, 4, 2, 4)
    q5 = torch.randn(5, 4, 4)
    with pytest.raises(IndexError, match="needs 2"):
        mini.paged_attention(q5, kv, [3], seq_len=5, query_start=0)
    with pytest.raises(IndexError, match="outside"):
        mini.paged_attention(q5, kv, [3, 99], seq_len=5, query_start=0)
    with pytest.raises(ValueError, match="duplicate"):
        mini.paged_attention(q5, kv, [3, 3], seq_len=5, query_start=0)
    with pytest.raises(ValueError, match="exceeds"):
        mini.paged_attention(torch.randn(2, 4, 4), kv, [3], seq_len=3, query_start=2)
    with pytest.raises(ValueError, match="multiple"):
        mini._attention_core(torch.randn(1, 4, 4), torch.randn(1, 3, 4), torch.randn(1, 3, 4), 0)
    with pytest.raises(ValueError, match="block_size"):
        mini.PagedKVCache(2, 0, 2, 4)
    with pytest.raises(ValueError, match="non-negative"):
        kv.write_slots([0], [-1], torch.randn(1, 2, 4), torch.randn(1, 2, 4))
    with pytest.raises(ValueError, match="duplicate physical slot"):
        kv.write_slots([0, 0], [0, 4], torch.randn(2, 2, 4), torch.randn(2, 2, 4))
    with pytest.raises(ValueError, match="positions length"):
        kv.write_slots([0], [0, 1], torch.randn(1, 2, 4), torch.randn(1, 2, 4))
    with pytest.raises(IndexError, match="src"):
        kv.copy_block(-1, 0)
    with pytest.raises(ValueError, match="src == dst"):
        kv.copy_block(0, 0)
