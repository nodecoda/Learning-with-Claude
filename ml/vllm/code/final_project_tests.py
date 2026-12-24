"""Final Project 路线 A 的 pytest 验收测试。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/final_project_tests.py

测试对象：ml/vllm/code/mini_vllm/ 包（BlockManager、PagedKVCache、MiniScheduler、
MiniModelRunner + MiniGPT、MiniVLLMEngine）。全部在 CPU 上运行，无 vLLM 引擎启动。
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mini_vllm import (  # noqa: E402
    BlockManager,
    MiniGPT,
    MiniScheduler,
    MiniVLLMEngine,
    PagedKVCache,
    build_slot_mapping,
    causal_attention,
    naive_greedy,
)
from mini_vllm.block_manager import DoubleFreeError  # noqa: E402


# ---------- 公共夹具 ----------

@pytest.fixture(scope="module")
def model() -> MiniGPT:
    return MiniGPT(seed=7)


def run_single(model: MiniGPT, prompt: list[int], max_tokens: int, **kwargs) -> tuple[list[int], MiniVLLMEngine]:
    defaults = dict(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=2,
    )
    defaults.update(kwargs)
    eng = MiniVLLMEngine(**defaults)
    eng.add_request("req", prompt, max_tokens)
    result = eng.run()["req"]
    return list(result.token_ids), eng


# ---------- M1：BlockManager / prefix cache / slot mapping ----------

def test_block_manager_prefix_cache_and_refcount() -> None:
    bm = BlockManager(num_blocks=8, block_size=4)
    blocks = bm.allocate(3)
    assert blocks == [0, 1, 2]
    tokens = list(range(100, 112))
    assert bm.cache_full_blocks(blocks, tokens, num_computed_tokens=12) == 3
    bm.free(blocks)
    assert bm.num_free == 8

    matched, cached = bm.find_prefix(tokens + [999])
    assert matched == [0, 1, 2] and cached == 12
    bm.acquire_prefix_blocks(matched)
    assert bm.num_free == 5
    assert [bm.blocks[b].ref_cnt for b in matched] == [1, 1, 1]

    bm.free(matched)
    assert bm.num_free == 8
    bm.assert_invariants()


def test_block_manager_eviction_under_pressure() -> None:
    bm = BlockManager(num_blocks=4, block_size=4)
    blocks = bm.allocate(4)
    assert blocks is not None
    tokens = list(range(12))
    bm.cache_full_blocks(blocks, tokens, 12)
    bm.free(blocks)
    # 缓存块按近似 LRU 放队尾；未缓存块（第 4 块）在队头
    assert list(bm.free_queue) == [3, 0, 1, 2]
    assert bm.find_prefix(tokens) == ([0, 1], 8)

    taken = bm.allocate(2)
    assert taken == [3, 0]
    assert bm.num_evictions == 1
    assert bm.find_prefix(tokens) == ([], 0)
    bm.assert_invariants()


def test_slot_mapping_formula_and_bounds() -> None:
    slots = build_slot_mapping(range(10), [3, 1, 5], block_size=4, num_blocks=8)
    assert slots == [12, 13, 14, 15, 4, 5, 6, 7, 20, 21]
    with pytest.raises(IndexError, match="not mapped"):
        build_slot_mapping([10], [3, 1], block_size=4, num_blocks=8)
    with pytest.raises(IndexError, match="outside"):
        build_slot_mapping([0], [9], block_size=4, num_blocks=8)
    with pytest.raises(ValueError, match="duplicate"):
        build_slot_mapping([1, 1], [0], block_size=4, num_blocks=8)
    with pytest.raises(ValueError, match="non-negative"):
        build_slot_mapping([-1], [0], block_size=4, num_blocks=8)


def test_block_manager_rejects_double_free_and_cached_write() -> None:
    bm = BlockManager(num_blocks=4, block_size=4)
    blocks = bm.allocate(1)
    assert blocks is not None
    bm.cache_full_blocks(blocks, [1, 2, 3, 4], 4)
    with pytest.raises(RuntimeError, match="not writable"):
        bm.assert_writable(blocks)
    bm.free(blocks)
    with pytest.raises(DoubleFreeError, match="double free"):
        bm.free(blocks)
    with pytest.raises(IndexError, match="outside"):
        bm.free([9])


# ---------- M2：PagedKVCache 与分页 attention ----------

def test_paged_forward_matches_full_forward(model: MiniGPT) -> None:
    cfg = model.config
    prompt = [5, 17, 23, 41, 9, 60, 12, 33, 7, 88, 21, 4, 55]
    block_table = [3, 1, 5, 7]
    slots = build_slot_mapping(range(len(prompt)), block_table, 4, 16)
    kv = PagedKVCache(cfg.n_layers, 16, 4, cfg.n_kv_heads, cfg.head_dim)
    with torch.inference_mode():
        full = model.forward_full(prompt)[-1]
        paged = model.forward_paged(
            prompt, list(range(len(prompt))), slots, block_table, kv, len(prompt)
        )
    assert int(full.argmax()) == int(paged.argmax())
    assert float((full - paged).abs().max()) < 1e-6


def test_paged_kv_write_and_gather_roundtrip() -> None:
    kv = PagedKVCache(1, 4, 4, 2, 3)
    slots = build_slot_mapping(range(6), [2, 0], 4, 4)
    keys = torch.arange(6 * 2 * 3, dtype=torch.float32).reshape(6, 2, 3)
    values = keys + 100.0
    kv.write_layer(0, slots, keys, values)
    got_k, got_v = kv.gather_layer(0, [2, 0], 6)
    assert torch.equal(got_k, keys) and torch.equal(got_v, values)


def test_paged_kv_gather_nan_guard() -> None:
    kv = PagedKVCache(1, 4, 4, 1, 2)
    with pytest.raises(RuntimeError, match="NaN guard"):
        kv.gather_layer(0, [0], 3)


def test_causal_attention_position_zero_sees_only_first_key() -> None:
    q = torch.arange(4 * 4, dtype=torch.float32).reshape(1, 4, 4)
    k = torch.arange(5 * 2 * 4, dtype=torch.float32).reshape(5, 2, 4)
    v = torch.arange(5 * 2 * 4, dtype=torch.float32).reshape(5, 2, 4) + 1.0
    out = causal_attention(q, k, v, query_positions=[0])
    # q_len=1 且位置 0 只看 key 0；GQA 把 2 个 KV 头复制到 4 个 query 头
    expected = v[0].repeat_interleave(2, dim=0).unsqueeze(0)
    assert torch.allclose(out, expected)


# ---------- M3：调度器 / chunked prefill / 抢占 ----------

def test_chunked_prefill_splits_budget(model: MiniGPT) -> None:
    prompt = [3 + i for i in range(20)]
    eng = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=2, enable_chunked_prefill=True,
    )
    eng.add_request("P", prompt, 3)
    plan: list[tuple[int, int]] = []
    while eng.scheduler.has_unfinished_requests:
        step = eng.step()
        s = step.scheduler_output.scheduled[0]
        plan.append((s.num_scheduled_tokens, len(step.events)))
    assert plan == [(8, 0), (8, 0), (4, 1), (1, 1), (1, 1)]
    assert list(eng.scheduler.requests["P"].output_token_ids) == naive_greedy(model, prompt, 3)


def test_continuous_batching_merges_two_requests(model: MiniGPT) -> None:
    eng = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=16, max_num_seqs=2,
    )
    p_a, p_b = [1, 2, 3, 4, 5, 6], [11, 12, 13, 14, 15, 16]
    eng.add_request("A", p_a, 4)
    eng.add_request("B", p_b, 4)
    first = eng.step()
    assert [(s.request_id, s.num_scheduled_tokens) for s in first.scheduler_output.scheduled] == [
        ("A", 6), ("B", 6)
    ]
    assert first.scheduler_output.num_running == 2
    results = eng.run()
    assert eng.stats.max_batch_size == 2
    assert list(results["A"].token_ids) == naive_greedy(model, p_a, 4)
    assert list(results["B"].token_ids) == naive_greedy(model, p_b, 4)


def test_preemption_recompute_and_recovery(model: MiniGPT) -> None:
    eng = MiniVLLMEngine(
        model=model, num_blocks=6, block_size=4,
        max_num_batched_tokens=16, max_num_seqs=2,
    )
    p_a, p_b = list(range(1, 10)), list(range(31, 40))
    eng.add_request("A", p_a, 6)
    eng.add_request("B", p_b, 6)
    results = eng.run()
    assert eng.stats.total_preemptions == 1
    assert results["A"].preemptions == 0 and results["B"].preemptions == 1
    # B 被抢占后重新入 waiting；重新调度时前缀缓存仍复用 2 个满块 = 8 token
    assert results["B"].prefix_cached_tokens == 8
    assert list(results["A"].token_ids) == naive_greedy(model, p_a, 6)
    assert list(results["B"].token_ids) == naive_greedy(model, p_b, 6)


def test_scheduler_rejects_budget_less_than_seqs() -> None:
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        MiniScheduler(max_num_batched_tokens=2, max_num_seqs=4)


def test_scheduler_requires_unfinished_requests() -> None:
    sched = MiniScheduler(max_num_batched_tokens=8, max_num_seqs=2)
    with pytest.raises(RuntimeError, match="no unfinished"):
        sched.schedule()


# ---------- M4：贪心 bit-exact ----------

@pytest.mark.parametrize(
    "prompt",
    [
        [1, 2, 3, 4, 5],
        [7, 11, 13, 17, 19, 23, 29, 31, 37],
        [(i * 7 + 3) % 90 for i in range(17)],
    ],
)
def test_greedy_bit_exact_varied_prompts(model: MiniGPT, prompt: list[int]) -> None:
    got, eng = run_single(model, prompt, 6)
    assert got == naive_greedy(model, prompt, 6)
    assert eng.stats.steps == math.ceil(len(prompt) / 8) + 6 - 1


def test_prefix_hit_bit_exact_with_shared_prefix(model: MiniGPT) -> None:
    eng = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=4,
    )
    prefix = list(range(1, 13))
    eng.add_request("warm", prefix + [40], 4)
    eng.run()
    eng.add_request("hit", prefix + [77], 4)
    hit = eng.run()["hit"]
    assert hit.prefix_cached_tokens == 12
    assert list(hit.token_ids) == naive_greedy(model, prefix + [77], 4)


def test_naive_greedy_rejects_bad_inputs(model: MiniGPT) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        naive_greedy(model, [], 1)
    with pytest.raises(ValueError, match="positive"):
        naive_greedy(model, [1], 0)


# ---------- M5：流式输出 ----------

def test_streaming_events_order_and_token_index(model: MiniGPT) -> None:
    eng = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=16, max_num_seqs=2,
    )
    eng.add_request("A", [1, 2, 3, 4, 5, 6], 3)
    eng.add_request("B", [11, 12, 13, 14, 15, 16], 3)
    events = list(eng.generate())
    assert len(events) == 6
    for req_id in ("A", "B"):
        own = [e for e in events if e.request_id == req_id]
        assert [e.token_index for e in own] == [0, 1, 2]
        assert [e.step for e in own] == [1, 2, 3]
        assert own[-1].finished is True
        assert list(own_tokens(own)) == naive_greedy(
            model, [1, 2, 3, 4, 5, 6] if req_id == "A" else [11, 12, 13, 14, 15, 16], 3
        )


def own_tokens(events) -> list[int]:
    return [e.token_id for e in events]


def test_streaming_only_after_prompt_complete(model: MiniGPT) -> None:
    eng = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=1,
    )
    eng.add_request("P", [3 + i for i in range(20)], 2)
    assert [(e.step, e.token_index) for e in eng.generate()] == [(3, 0), (4, 1)]


# ---------- M6：吞吐 / KV 统计 / 负例 ----------

def test_throughput_stats_shapes(model: MiniGPT) -> None:
    eng = MiniVLLMEngine(
        model=model, num_blocks=64, block_size=4,
        max_num_batched_tokens=32, max_num_seqs=8,
    )
    prompts = [[(k * 13 + i) % 90 for i in range(12)] for k in range(4)]
    for k, prompt in enumerate(prompts):
        eng.add_request(f"r{k}", prompt, 8)
    started = time.perf_counter()
    results = eng.run()
    elapsed = time.perf_counter() - started
    generated = sum(len(r.token_ids) for r in results.values())
    assert generated == 32
    assert eng.stats.steps == 9
    assert eng.stats.scheduled_tokens == 76
    assert eng.stats.max_batch_size == 4
    assert elapsed > 0 and generated / elapsed > 0
    for k, prompt in enumerate(prompts):
        assert list(results[f"r{k}"].token_ids) == naive_greedy(model, prompt, 8)


def test_kv_memory_accounting(model: MiniGPT) -> None:
    cfg = model.config
    per_token = cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * 2 * 4  # float32, K+V
    assert per_token == 512
    eng = MiniVLLMEngine(model=model, num_blocks=64, block_size=4)
    kv = eng.kv_cache
    actual = (
        kv.k.numel() * kv.k.element_size()
        + kv.v.numel() * kv.v.element_size()
    )
    assert actual == per_token * 64 * 4 == 131072
    # 全课账本对照：opt-125m，12 层 / 12 KV 头 / head_dim 64 / FP16
    assert 12 * 12 * 64 * 2 * 2 == 36864


def test_deterministic_rerun_same_seed() -> None:
    m1, m2 = MiniGPT(seed=7), MiniGPT(seed=7)
    prompt = [4, 8, 15, 16, 23, 42]
    a, _ = run_single(m1, prompt, 5)
    b, _ = run_single(m2, prompt, 5)
    assert a == b == naive_greedy(m1, prompt, 5)


def test_engine_rejects_bad_inputs(model: MiniGPT) -> None:
    eng = MiniVLLMEngine(model=model, num_blocks=8, block_size=4)
    with pytest.raises(ValueError, match="non-empty"):
        eng.add_request("x", [], 1)
    with pytest.raises(ValueError, match="outside vocab_size"):
        eng.add_request("x", [model.config.vocab_size], 1)
    with pytest.raises(ValueError, match="max_tokens"):
        eng.add_request("x", [1, 2], 0)
    with pytest.raises(ValueError, match="max_model_len"):
        eng.add_request("x", [1] * 250, 10)
    eng.add_request("dup", [1, 2], 1)
    with pytest.raises(ValueError, match="duplicate"):
        eng.add_request("dup", [3, 4], 1)
    with pytest.raises(ValueError, match="either model or cfg"):
        MiniVLLMEngine(model=model, cfg=model.config)


def test_negative_prefix_cache_disabled_fails_acceptance(model: MiniGPT) -> None:
    """负例：关掉 prefix cache 后，“前缀命中 > 0”的验收断言必须失败。"""
    eng = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=4, enable_prefix_cache=False,
    )
    prefix = list(range(1, 13))
    eng.add_request("warm", prefix + [40], 4)
    eng.run()
    eng.add_request("hit", prefix + [77], 4)
    hit = eng.run()["hit"]
    assert hit.prefix_cached_tokens == 0
    with pytest.raises(AssertionError):
        assert hit.prefix_cached_tokens > 0, "prefix cache disabled: got 0"


def test_negative_preemption_capacity_needs_enough_blocks(model: MiniGPT) -> None:
    """负例：块足够时不发生抢占，验收“抢占数 == 1”的断言必须失败。"""
    eng = MiniVLLMEngine(
        model=model, num_blocks=10, block_size=4,
        max_num_batched_tokens=16, max_num_seqs=2,
    )
    eng.add_request("A", list(range(1, 10)), 6)
    eng.add_request("B", list(range(31, 40)), 6)
    eng.run()
    assert eng.stats.total_preemptions == 0
    with pytest.raises(AssertionError):
        assert eng.stats.total_preemptions == 1
