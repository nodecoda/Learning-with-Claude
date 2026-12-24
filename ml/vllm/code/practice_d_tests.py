"""练习 D 验收测试：mini_vllm 端到端、分页 attention、调度与非法输入。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/practice_d_tests.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mini_vllm import (  # noqa: E402
    BlockManager,
    MiniGPT,
    MiniGPTConfig,
    MiniModelRunner,
    MiniScheduler,
    MiniVLLMEngine,
    PagedKVCache,
    RequestStatus,
    build_slot_mapping,
    causal_attention,
    cdiv,
    naive_greedy,
)
from mini_vllm.block_manager import DoubleFreeError  # noqa: E402


@pytest.fixture(scope="module")
def model() -> MiniGPT:
    cfg = MiniGPTConfig(
        vocab_size=97, d_model=64, n_layers=2, n_heads=4,
        n_kv_heads=2, d_ff=128, max_position_embeddings=256,
    )
    return MiniGPT(cfg, seed=11)


def test_single_request_streaming_and_naive_exact(model: MiniGPT) -> None:
    prompt = [3, 1, 4, 1, 5, 9, 2, 6]
    engine = MiniVLLMEngine(
        model, num_blocks=32, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=4,
    )
    engine.add_request("A", prompt, max_tokens=5)
    events = list(engine.generate())
    got = [event.token_id for event in events]
    assert got == naive_greedy(model, prompt, 5)
    assert [e.token_index for e in events] == [0, 1, 2, 3, 4]
    assert [e.step for e in events] == [1, 2, 3, 4, 5]
    assert all(e.request_id == "A" for e in events)
    assert [e.finished for e in events] == [False, False, False, False, True]
    assert events[-1].finish_reason == "length"
    assert engine.stats.steps == 5
    assert engine.stats.scheduled_tokens == 12
    assert engine.stats.max_batch_size == 1
    assert engine.stats.total_preemptions == 0


def test_paged_forward_matches_full_forward(model: MiniGPT) -> None:
    prompt = [3, 1, 4, 1, 5, 9, 2, 6]
    manager = BlockManager(num_blocks=8, block_size=4)
    block_table = manager.allocate(cdiv(len(prompt), 4))
    assert block_table is not None
    cache = PagedKVCache(
        model.config.n_layers, 8, 4, model.config.n_kv_heads, model.config.head_dim
    )
    positions = list(range(len(prompt)))
    slots = build_slot_mapping(positions, block_table, 4, 8)
    paged_logits = model.forward_paged(
        prompt, positions, slots, block_table, cache, seq_len=len(prompt)
    )
    assert paged_logits is not None
    full_logits = model.forward_full(prompt)[-1]
    assert torch.allclose(paged_logits, full_logits, atol=1e-6, rtol=0.0)
    assert torch.argmax(paged_logits).item() == torch.argmax(full_logits).item()


def test_chunked_prefill_emits_token_only_when_prefill_completes(model: MiniGPT) -> None:
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    engine = MiniVLLMEngine(
        model, num_blocks=16, block_size=4,
        max_num_batched_tokens=4, max_num_seqs=2,
        enable_chunked_prefill=True,
    )
    engine.add_request("chunk", prompt, max_tokens=2)
    step1, step2 = engine.step(), engine.step()
    assert step1.scheduler_output.total_scheduled_tokens == 4
    assert step2.scheduler_output.total_scheduled_tokens == 4
    assert step1.events == () and step2.events == ()
    assert engine.scheduler.requests["chunk"].output_token_ids == []
    step3, step4 = engine.step(), engine.step()
    assert step3.scheduler_output.total_scheduled_tokens == 2
    assert len(step3.events) == 1 and step3.events[0].token_index == 0
    assert not step3.events[0].finished
    assert len(step4.events) == 1 and step4.events[0].token_index == 1
    assert step4.events[0].finished
    got = [step3.events[0].token_id, step4.events[0].token_id]
    assert got == naive_greedy(model, prompt, 2)
    assert engine.stats.steps == 4
    assert engine.stats.scheduled_tokens == 11


def test_chunked_prefill_disabled_waits_for_whole_prompt(model: MiniGPT) -> None:
    scheduler = MiniScheduler(
        max_num_batched_tokens=5, max_num_seqs=1, block_size=4,
        num_blocks=8, enable_chunked_prefill=False,
    )
    scheduler.add_request("too_long", [1, 2, 3, 4, 5, 6, 7], max_tokens=1)
    out = scheduler.schedule()
    assert out.scheduled == ()
    assert out.total_scheduled_tokens == 0
    assert out.num_waiting == 1 and out.num_running == 0
    assert scheduler.requests["too_long"].status == RequestStatus.WAITING


def test_batch_continuous_batching_exact(model: MiniGPT) -> None:
    prompts = {
        "A": [3, 1, 4, 1, 5, 9, 2, 6],
        "B": [7, 2, 5],
        "C": [8, 8, 1, 3, 4, 6, 7],
    }
    engine = MiniVLLMEngine(
        model, num_blocks=40, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=4,
    )
    for request_id, prompt in prompts.items():
        engine.add_request(request_id, prompt, max_tokens=4)
    results = engine.run()
    assert set(results) == set(prompts)
    for request_id, prompt in prompts.items():
        assert results[request_id].token_ids == tuple(naive_greedy(model, prompt, 4))
        assert results[request_id].finish_reason == "length"
    assert engine.stats.max_batch_size == 3
    assert engine.stats.steps == 6
    assert engine.stats.scheduled_tokens == 27


def test_max_num_seqs_limits_admission(model: MiniGPT) -> None:
    scheduler = MiniScheduler(
        max_num_batched_tokens=4, max_num_seqs=2, block_size=4,
        num_blocks=8, enable_prefix_cache=False,
    )
    for request_id in ("A", "B", "C"):
        scheduler.add_request(request_id, [1], max_tokens=2)
    out = scheduler.schedule()
    assert [s.request_id for s in out.scheduled] == ["A", "B"]
    assert out.num_running == 2 and out.num_waiting == 1
    assert out.total_scheduled_tokens == 2  # 两个请求各 1 token，C 被 max_num_seqs 挡住


def test_prefix_sharing_reuses_full_blocks_exact(model: MiniGPT) -> None:
    shared = [1, 2, 3, 4, 5, 6, 7, 8]
    prompt_a, prompt_b = shared + [9, 10], shared + [11, 12]
    engine = MiniVLLMEngine(
        model, num_blocks=32, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=4,
    )
    engine.add_request("P1", prompt_a, max_tokens=3)
    result_a = engine.run()["P1"]
    assert result_a.prefix_cached_tokens == 0
    assert result_a.token_ids == tuple(naive_greedy(model, prompt_a, 3))

    engine.add_request("P2", prompt_b, max_tokens=3)
    result_b = engine.run()["P2"]
    assert result_b.prefix_cached_tokens == 8
    assert result_b.token_ids == tuple(naive_greedy(model, prompt_b, 3))
    assert engine.scheduler.block_manager.num_hits == 2
    assert engine.stats.prefix_hit_tokens == 8


def test_prefix_probe_keeps_last_token_recompute() -> None:
    manager = BlockManager(num_blocks=8, block_size=4)
    blocks = manager.allocate(2)
    assert blocks is not None
    shared8 = tuple(range(8))
    assert manager.cache_full_blocks(blocks, shared8, num_computed_tokens=8) == 2

    hit_exact, tokens_exact = manager.find_prefix(shared8)
    assert (hit_exact, tokens_exact) == (blocks[:1], 4)
    assert manager.num_hits == 0  # 探测只读

    hit_extra, tokens_extra = manager.find_prefix(shared8 + (99,))
    assert (hit_extra, tokens_extra) == (blocks, 8)
    manager.acquire_prefix_blocks(hit_extra)
    assert manager.num_hits == 2
    for block_id in blocks:
        assert manager.blocks[block_id].ref_cnt == 2


def test_preemption_recompute_generates_exact_tokens(model: MiniGPT) -> None:
    prompts = {
        "A": [1, 2, 3, 4, 5],
        "B": [6, 7, 8, 9, 10],
        "C": [11, 12, 13, 14, 15],
    }
    engine = MiniVLLMEngine(
        model, num_blocks=6, block_size=4,
        max_num_batched_tokens=3, max_num_seqs=3,
        enable_prefix_cache=False,
    )
    for request_id, prompt in prompts.items():
        engine.add_request(request_id, prompt, max_tokens=10)

    preempted_ids: list[str] = []
    while engine.scheduler.has_unfinished_requests:
        step = engine.step()
        for victim_id in step.preempted_req_ids:
            preempted_ids.append(victim_id)
            victim = engine.scheduler.requests[victim_id]
            assert victim.status == RequestStatus.PREEMPTED
            assert victim.num_computed_tokens == 0
            assert victim.block_table == []
            assert victim.status != RequestStatus.FINISHED_LENGTH_CAPPED
    assert preempted_ids and set(preempted_ids) == {"B", "C"}
    results = engine.run()  # 已无未完成请求，仅整理结果
    for request_id, prompt in prompts.items():
        result = results[request_id]
        assert result.token_ids == tuple(naive_greedy(model, prompt, 10))
        assert result.finish_reason == "length"
    assert sum(r.preemptions for r in results.values()) == engine.stats.total_preemptions
    assert engine.stats.total_preemptions == 2
    assert engine.stats.steps == 26
    assert engine.stats.scheduled_tokens == 55
    engine.scheduler.block_manager.assert_invariants()


def test_block_manager_allocate_free_and_double_free() -> None:
    manager = BlockManager(num_blocks=3, block_size=4)
    first = manager.allocate(2)
    assert first == [0, 1] and manager.num_free == 1
    manager.free([1])
    assert manager.num_free == 2 and manager.free_queue[0] == 1
    assert manager.allocate(1) == [1]
    manager.free(first)
    assert manager.num_free == 3
    with pytest.raises(DoubleFreeError, match="double free"):
        manager.free([0])
    with pytest.raises(DoubleFreeError, match="double free"):
        manager.free([1])
    manager.assert_invariants()


def test_slot_mapping_math_and_nondivisible_positions() -> None:
    assert cdiv(0, 4) == 0 and cdiv(5, 4) == 2
    assert build_slot_mapping([3, 4, 7, 8], [2, 0, 1], 4, 8) == [11, 0, 3, 4]


def test_causal_attention_gqa_mask_and_empty_query() -> None:
    q = torch.ones((1, 4, 4))
    k = torch.zeros((2, 2, 4))
    v = torch.ones((2, 2, 4))
    v[1] = 100.0
    out = causal_attention(q, k, v, [0])
    assert out.shape == (1, 4, 4)
    assert torch.allclose(out, torch.ones_like(out))
    empty = causal_attention(torch.empty((0, 4, 4)), k, v, [])
    assert empty.shape == (0, 4, 4)
    with pytest.raises(ValueError, match="multiple"):
        causal_attention(q, torch.zeros((2, 3, 4)), torch.zeros((2, 3, 4)), [0])


def test_paged_kv_cache_write_gather_and_nan_guard() -> None:
    cache = PagedKVCache(1, num_blocks=2, block_size=4, num_kv_heads=2, head_dim=4)
    with pytest.raises(RuntimeError, match="NaN guard"):
        cache.gather_layer(0, [0], seq_len=1)
    keys = torch.full((1, 2, 4), 2.0)
    values = torch.full((1, 2, 4), 3.0)
    cache.write_layer(0, [0], keys, values)
    gathered_k, gathered_v = cache.gather_layer(0, [0], seq_len=1)
    assert torch.equal(gathered_k, keys) and torch.equal(gathered_v, values)
    assert cache.slots_for_request([0, 1], seq_len=5) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="duplicate physical blocks"):
        cache.slots_for_request([0, 0], seq_len=5)
    with pytest.raises(IndexError, match="need 2"):
        cache.slots_for_request([0], seq_len=5)


def test_engine_input_validation(model: MiniGPT) -> None:
    engine = MiniVLLMEngine(model, num_blocks=8, block_size=4)
    for prompt in ([], [-1], [97], [True]):
        with pytest.raises((ValueError, TypeError)):
            engine.add_request("bad", prompt, max_tokens=2)
    for max_tokens in (0, -1, True):
        with pytest.raises((ValueError, TypeError)):
            engine.add_request("bad", [1], max_tokens=max_tokens)
    engine.add_request("ok", [1, 2], max_tokens=2)
    with pytest.raises(ValueError, match="duplicate request_id"):
        engine.add_request("ok", [1, 2], max_tokens=2)
    empty_engine = MiniVLLMEngine(model, num_blocks=8, block_size=4)
    with pytest.raises(RuntimeError, match="no unfinished"):
        empty_engine.step()


def test_engine_rejects_prompt_plus_generation_over_max_model_len(model: MiniGPT) -> None:
    engine = MiniVLLMEngine(model, num_blocks=8, block_size=4, max_model_len=6)
    with pytest.raises(ValueError, match="exceeds max_model_len"):
        engine.add_request("long", [1, 2, 3, 4, 5], max_tokens=3)
    engine.add_request("edge", [1, 2, 3, 4, 5], max_tokens=2)
    assert engine.scheduler.requests["edge"].max_tokens == 2


def test_scheduler_validation_and_chunk_sampling_contract() -> None:
    with pytest.raises(ValueError, match=">= max_num_seqs"):
        MiniScheduler(max_num_batched_tokens=2, max_num_seqs=4)
    with pytest.raises(ValueError, match="positive"):
        MiniScheduler(max_num_batched_tokens=0, max_num_seqs=0)
    scheduler = MiniScheduler(
        max_num_batched_tokens=4, max_num_seqs=1, block_size=4,
        num_blocks=8, enable_prefix_cache=False,
    )
    scheduler.add_request("chunk", [1, 2, 3, 4, 5, 6], max_tokens=1)
    out = scheduler.schedule()
    assert out.total_scheduled_tokens == 4
    with pytest.raises(ValueError, match="unexpected sampled token"):
        scheduler.update_from_output(out, {"chunk": 3})


def test_slot_mapping_and_cache_validation() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        build_slot_mapping([-1], [0], 4, 8)
    with pytest.raises(IndexError, match="not mapped"):
        build_slot_mapping([0, 4], [0], 4, 8)
    with pytest.raises(IndexError, match="outside"):
        build_slot_mapping([0], [8], 4, 8)
    with pytest.raises(ValueError, match="duplicate physical slot"):
        build_slot_mapping([1, 1], [0], 4, 8)
    with pytest.raises(ValueError, match="positive"):
        build_slot_mapping([0], [0], 0, 8)

    cache = PagedKVCache(1, num_blocks=2, block_size=4, num_kv_heads=2, head_dim=4)
    keys = torch.zeros((2, 2, 4))
    with pytest.raises(ValueError, match="duplicate physical slot"):
        cache.write_layer(0, [0, 0], keys, keys)
    with pytest.raises(IndexError, match="outside KV cache"):
        cache.write_layer(0, [8], keys[:1], keys[:1])
    with pytest.raises(IndexError, match="layer"):
        cache.write_layer(1, [0], keys[:1], keys[:1])
    with pytest.raises(ValueError, match="positive"):
        PagedKVCache(0, 2, 4, 2, 4)


def test_config_and_model_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        MiniGPTConfig(vocab_size=0)
    with pytest.raises(ValueError, match="must be 0"):
        MiniGPTConfig(d_model=63, n_heads=4, n_kv_heads=2)
    with pytest.raises(ValueError, match="must be 0"):
        MiniGPTConfig(d_model=64, n_heads=3, n_kv_heads=2)
    model = MiniGPT(MiniGPTConfig(vocab_size=32, d_model=32, n_layers=1,
                                  n_heads=4, n_kv_heads=2, d_ff=64,
                                  max_position_embeddings=16), seed=3)
    with pytest.raises(ValueError, match="empty or outside"):
        model.forward_full([])
    with pytest.raises(ValueError, match="empty or outside"):
        model.forward_full([32])
    cache = PagedKVCache(1, 4, 4, 2, 8)
    with pytest.raises(ValueError, match="contiguous"):
        model.forward_paged([1, 2], [0, 2], [0, 1], [0], cache, seq_len=3)
    with pytest.raises(ValueError, match="does not match"):
        MiniModelRunner(model, PagedKVCache(1, 4, 4, 2, 4), 4)


def test_block_manager_free_and_writable_guards() -> None:
    manager = BlockManager(num_blocks=4, block_size=4)
    blocks = manager.allocate(1)
    assert blocks is not None
    with pytest.raises(IndexError, match="outside"):
        manager.free([9])
    assert manager.cache_full_blocks(blocks, [1, 2, 3, 4], 4) == 1
    with pytest.raises(RuntimeError, match="not writable"):
        manager.assert_writable(blocks)
    with pytest.raises(ValueError, match="not cached"):
        manager.acquire_prefix_blocks([3])
    manager.free(blocks)
    assert manager.num_free == 4
    manager.assert_invariants()
