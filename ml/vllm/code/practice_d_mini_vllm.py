"""练习 D 演示：单请求、批量、前缀共享、抢占恢复、流式输出与朴素贪心对拍。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/practice_d_mini_vllm.py

不启动 vLLM 引擎；只依赖 torch + 标准库，CPU 上毫秒级完成。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mini_vllm import (  # noqa: E402
    BlockManager,
    MiniGPT,
    MiniGPTConfig,
    MiniScheduler,
    MiniVLLMEngine,
    PagedKVCache,
    build_slot_mapping,
    cdiv,
    naive_greedy,
)


def demo_single_and_logits(model: MiniGPT) -> None:
    print("== 1. 单请求流式生成、logits 对拍与朴素贪心对拍 ==")
    prompt = [3, 1, 4, 1, 5, 9, 2, 6]
    engine = MiniVLLMEngine(
        model, num_blocks=32, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=4,
    )
    engine.add_request("A", prompt, max_tokens=5)
    events = list(engine.generate())
    naive = naive_greedy(model, prompt, 5)
    engine_tokens = [event.token_id for event in events]
    stream_view = [
        (e.step, e.token_index, e.token_id, e.finished) for e in events
    ]
    print(f"prompt={prompt}")
    print(f"stream (step, index, token, finished)={stream_view}")
    print(f"engine_tokens={engine_tokens}")
    print(f"naive_tokens ={naive} exact={engine_tokens == naive}")
    print(f"single_request_stats={engine.stats}")

    # 同一步 prefill：直接比较分页 forward 与无缓存 full forward 的最后位置 logits
    block_table = BlockManager(8, 4).allocate(cdiv(len(prompt), 4))
    assert block_table is not None
    kv_cache = PagedKVCache(
        model.config.n_layers, 8, 4, model.config.n_kv_heads, model.config.head_dim
    )
    positions = list(range(len(prompt)))
    slots = build_slot_mapping(positions, block_table, 4, 8)
    paged_logits = model.forward_paged(
        prompt, positions, slots, block_table, kv_cache, seq_len=len(prompt)
    )
    full_logits = model.forward_full(prompt)[-1]
    assert paged_logits is not None
    max_diff = (paged_logits - full_logits).abs().max().item()
    paged_argmax = int(torch.argmax(paged_logits).item())
    full_argmax = int(torch.argmax(full_logits).item())
    print(
        f"paged_vs_full max_abs_diff={max_diff:.3e} "
        f"argmax={paged_argmax}/{full_argmax} same={paged_argmax == full_argmax}"
    )


def demo_batch(model: MiniGPT) -> None:
    print("\n== 2. 批量请求：连续批处理与逐 token 对拍 ==")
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
    for request_id, prompt in prompts.items():
        got = results[request_id].token_ids
        expected = tuple(naive_greedy(model, prompt, 4))
        print(
            f"{request_id}: prompt_len={len(prompt)} tokens={list(got)} "
            f"exact={got == expected} finish={results[request_id].finish_reason}"
        )
    print(
        f"batch_stats steps={engine.stats.steps} "
        f"max_batch_size={engine.stats.max_batch_size} "
        f"scheduled_tokens={engine.stats.scheduled_tokens}"
    )


def demo_prefix_sharing(model: MiniGPT) -> None:
    print("\n== 3. 前缀共享：共享 2 个完整块（8 token） ==")
    shared = [1, 2, 3, 4, 5, 6, 7, 8]
    prompt_a = shared + [9, 10]
    prompt_b = shared + [11, 12]
    engine = MiniVLLMEngine(
        model, num_blocks=32, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=4,
    )
    engine.add_request("P1", prompt_a, max_tokens=3)
    result_a = engine.run()["P1"]
    engine.add_request("P2", prompt_b, max_tokens=3)
    result_b = engine.run()["P2"]
    naive_b = tuple(naive_greedy(model, prompt_b, 3))
    print(
        f"P1 tokens={list(result_a.token_ids)} prefix_cached_tokens="
        f"{result_a.prefix_cached_tokens}"
    )
    print(
        f"P2 tokens={list(result_b.token_ids)} prefix_cached_tokens="
        f"{result_b.prefix_cached_tokens} exact={result_b.token_ids == naive_b}"
    )
    print(
        f"stats prefix_hit_tokens={engine.stats.prefix_hit_tokens} "
        f"block_hits={engine.scheduler.block_manager.num_hits} "
        f"block_size=4"
    )


def demo_preemption(model: MiniGPT) -> None:
    print("\n== 4. 抢占与 recompute 后继续生成（6 块，block_size=4，预算=3） ==")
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
    preemption_steps: list[tuple[int, tuple[str, ...]]] = []
    while engine.scheduler.has_unfinished_requests:
        step_result = engine.step()
        if step_result.preempted_req_ids:
            preemption_steps.append((step_result.step, step_result.preempted_req_ids))
    results = engine.run()  # 已无未完成请求，仅整理 GenerationResult
    print(f"preemption_steps={preemption_steps}")
    for request_id, prompt in prompts.items():
        got = results[request_id].token_ids
        expected = tuple(naive_greedy(model, prompt, 10))
        print(
            f"{request_id}: preemptions={results[request_id].preemptions} "
            f"tokens={list(got)} exact={got == expected}"
        )
    print(
        f"preempt_stats total_preemptions={engine.stats.total_preemptions} "
        f"steps={engine.stats.steps} scheduled_tokens={engine.stats.scheduled_tokens}"
    )


def demo_errors(model: MiniGPT) -> None:
    print("\n== 5. 非法输入：真实异常 ==")
    engine = MiniVLLMEngine(model, num_blocks=8, block_size=4)
    cases = [
        ("empty prompt", lambda: engine.add_request("bad1", [], 3)),
        ("token out of vocab", lambda: engine.add_request("bad2", [999], 3)),
        (
            "budget < max_num_seqs",
            lambda: MiniScheduler(max_num_batched_tokens=2, max_num_seqs=4),
        ),
        ("short block_table", lambda: build_slot_mapping([0, 4], [0], 4, 8)),
    ]
    for label, fn in cases:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - 演示真实异常类型与消息
            print(f"{label} -> {type(exc).__name__}: {exc}")


def main() -> None:
    print(f"torch={torch.__version__}")
    cfg = MiniGPTConfig(
        vocab_size=97, d_model=64, n_layers=2, n_heads=4,
        n_kv_heads=2, d_ff=128, max_position_embeddings=256,
    )
    model = MiniGPT(cfg, seed=11)
    print(
        f"model: layers={cfg.n_layers} d_model={cfg.d_model} "
        f"heads={cfg.n_heads} kv_heads={cfg.n_kv_heads} "
        f"head_dim={cfg.head_dim} vocab={cfg.vocab_size}"
    )
    demo_single_and_logits(model)
    demo_batch(model)
    demo_prefix_sharing(model)
    demo_preemption(model)
    demo_errors(model)


if __name__ == "__main__":
    main()
