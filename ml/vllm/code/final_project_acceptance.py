"""Final Project 路线 A 的验收/演示脚本：mini-vLLM 全链路。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/final_project_acceptance.py

覆盖里程碑：
  M1 BlockManager / refcount / 链式前缀缓存 / 槽位映射
  M2 PagedKVCache 与分页 attention 对拍
  M3 MiniScheduler：chunked prefill / 连续批处理 / recompute 抢占
  M4 MiniModelRunner + MiniGPT：贪心输出与朴素基线 bit-exact
  M5 流式输出 API：TokenEvent 生成器
  M6 吞吐与 KV 账本统计 + 故意改错/失败验收反例

脚本只做 CPU 上的轻量计算（2 层小 GPT，float32），不启动 vLLM 引擎。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from mini_vllm import (  # noqa: E402
    BlockManager,
    MiniGPT,
    MiniScheduler,
    MiniVLLMEngine,
    PagedKVCache,
    build_slot_mapping,
    naive_greedy,
)

F32_BYTES = torch.tensor([], dtype=torch.float32).element_size()


def rule(title: str) -> None:
    print(f"\n== {title} ==")


def m1_block_manager() -> None:
    rule("M1 BlockManager：refcount / 链式前缀缓存 / 驱逐")
    bm = BlockManager(num_blocks=8, block_size=4)
    blocks = bm.allocate(3)
    assert blocks is not None and len(blocks) == 3
    tokens = list(range(100, 112))  # 3 个满块 = 12 token
    bm.cache_full_blocks(blocks, tokens, num_computed_tokens=12)
    bm.free(blocks)
    assert bm.num_free == 8
    matched, cached_tokens = bm.find_prefix(tokens + [999])
    print(f"allocate(3)={blocks} cached_full_blocks=3 -> free={bm.num_free}")
    print(f"find_prefix(12+1 tokens) -> matched={matched} cached_tokens={cached_tokens}")
    assert (matched, cached_tokens) == (blocks, 12)

    bm.acquire_prefix_blocks(matched)
    assert bm.num_free == 5 and bm.blocks[matched[0]].ref_cnt == 1
    print(f"acquire_prefix_blocks -> ref_cnt={bm.blocks[matched[0]].ref_cnt} free={bm.num_free}")
    bm.free(matched)
    bm.assert_invariants()

    # 容量压力：缓存块放队尾（近似 LRU）；新分配先从队头取，必要时驱逐缓存块
    small = BlockManager(num_blocks=4, block_size=4)
    full = small.allocate(4)
    assert full is not None
    small.cache_full_blocks(full, tokens, num_computed_tokens=12)
    small.free(full)
    before, before_tokens = small.find_prefix(tokens)
    take = small.allocate(2)
    after, after_tokens = small.find_prefix(tokens)
    print(f"eviction: free_queue={list(small.free_queue)} before={before_tokens} "
          f"allocate(2)={take} after={after_tokens} evictions={small.num_evictions}")
    assert before_tokens == 8 and after_tokens == 0 and small.num_evictions == 1
    small.assert_invariants()


def m2_paged_attention() -> None:
    rule("M2 PagedAttention：slot_mapping、物理 KV 池、与朴素前向对拍")
    model = MiniGPT(seed=7)
    cfg = model.config
    block_size, num_blocks = 4, 16
    prompt = [5, 17, 23, 41, 9, 60, 12, 33, 7, 88, 21, 4, 55]
    block_table = [3, 1, 5, 7]
    slots = build_slot_mapping(range(len(prompt)), block_table, block_size, num_blocks)
    print(f"block_size={block_size} block_table={block_table[:4]} "
          f"slots[:6]={slots[:6]} slots[-3:]={slots[-3:]}")
    assert slots[:4] == [12, 13, 14, 15] and slots[4] == 4

    kv = PagedKVCache(cfg.n_layers, num_blocks, block_size, cfg.n_kv_heads, cfg.head_dim)
    with torch.inference_mode():
        full_logits = model.forward_full(prompt)[-1]
        paged_logits = model.forward_paged(
            prompt, list(range(len(prompt))), slots, block_table, kv, len(prompt)
        )
    diff = float((full_logits - paged_logits).abs().max().item())
    print(f"forward_full vs forward_paged: max_abs_diff={diff:.3e} "
          f"argmax=({int(full_logits.argmax())},{int(paged_logits.argmax())})")
    assert int(full_logits.argmax()) == int(paged_logits.argmax())
    assert diff < 1e-6

    # 未写槽位填 NaN；gather 读到未写槽位必须报错，避免静默算错
    fresh = PagedKVCache(1, 4, 4, 1, 2)
    try:
        fresh.gather_layer(0, [0], 3)
    except RuntimeError as exc:
        print(f"NaN guard: RuntimeError: {exc}")
    else:  # pragma: no cover
        raise AssertionError("unwritten slot must raise")


def m3_scheduler() -> None:
    rule("M3 MiniScheduler：chunked prefill / 连续批处理 / recompute 抢占")
    model = MiniGPT(seed=7)

    # 1) chunked prefill：20 token prompt 在预算 8 下切成 8 + 8 + 4
    eng = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=2, enable_chunked_prefill=True,
    )
    prompt = [3 + i for i in range(20)]
    eng.add_request("P", prompt, 3)
    plan: list[tuple[int, list[tuple[str, int, int]], int]] = []
    while eng.scheduler.has_unfinished_requests:
        step = eng.step()
        plan.append((
            step.step,
            [(s.request_id, s.num_scheduled_tokens, s.num_computed_before)
             for s in step.scheduler_output.scheduled],
            len(step.events),
        ))
    print(f"chunked prefill plan (step, [(req, n, before)], sampled_events): {plan}")
    assert [plan[i][1][0][1] for i in range(3)] == [8, 8, 4]
    assert plan[0][2] == 0 and plan[1][2] == 0  # prompt 未算完不采样
    assert [plan[i][2] for i in (2, 3, 4)] == [1, 1, 1]
    assert list(eng.scheduler.requests["P"].output_token_ids) == naive_greedy(model, prompt, 3)
    print("chunked prefill output == naive_greedy: True")

    # 2) 连续批处理：两个已到请求同一 step 拼进一个 batch
    eng2 = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=16, max_num_seqs=2,
    )
    eng2.add_request("A", [1, 2, 3, 4, 5, 6], 4)
    eng2.add_request("B", [11, 12, 13, 14, 15, 16], 4)
    first = eng2.step()
    print(f"batch step 1: {[(s.request_id, s.num_scheduled_tokens) for s in first.scheduler_output.scheduled]} "
          f"num_running={first.scheduler_output.num_running} max_batch={eng2.stats.max_batch_size}")
    assert [s.request_id for s in first.scheduler_output.scheduled] == ["A", "B"]
    res2 = eng2.run()
    assert list(res2["A"].token_ids) == naive_greedy(model, [1, 2, 3, 4, 5, 6], 4)
    assert list(res2["B"].token_ids) == naive_greedy(model, [11, 12, 13, 14, 15, 16], 4)

    # 3) 抢占：6 块 × 4 slot 装不下两条 9+6 token 的请求，触发 recompute 抢占
    eng3 = MiniVLLMEngine(
        model=model, num_blocks=6, block_size=4,
        max_num_batched_tokens=16, max_num_seqs=2,
    )
    a_prompt, b_prompt = list(range(1, 10)), list(range(31, 40))
    eng3.add_request("A", a_prompt, 6)
    eng3.add_request("B", b_prompt, 6)
    res3 = eng3.run()
    print(f"preemption: total={eng3.stats.total_preemptions} "
          f"A.preemptions={res3['A'].preemptions} B.preemptions={res3['B'].preemptions} "
          f"B.prefix_cached={res3['B'].prefix_cached_tokens} steps={eng3.stats.steps}")
    assert eng3.stats.total_preemptions == 1
    assert res3["B"].preemptions == 1 and res3["A"].preemptions == 0
    assert list(res3["A"].token_ids) == naive_greedy(model, a_prompt, 6)
    assert list(res3["B"].token_ids) == naive_greedy(model, b_prompt, 6)
    print("preemption recovery bit-exact vs naive_greedy: True")


def m4_greedy_bit_exact() -> None:
    rule("M4 ModelRunner + MiniGPT：多 prompt 贪心 bit-exact")
    model = MiniGPT(seed=7)
    prompts = [
        [1, 2, 3, 4, 5],
        [7, 11, 13, 17, 19, 23, 29, 31, 37],
        [(i * 7 + 3) % 90 for i in range(17)],
    ]
    for i, prompt in enumerate(prompts):
        eng = MiniVLLMEngine(
            model=model, num_blocks=32, block_size=4,
            max_num_batched_tokens=8, max_num_seqs=2,
        )
        eng.add_request(f"p{i}", prompt, 6)
        result = eng.run()[f"p{i}"]
        naive = naive_greedy(model, prompt, 6)
        same = list(result.token_ids) == naive
        print(f"prompt[{i}] len={len(prompt)} steps={eng.stats.steps} "
              f"tokens={list(result.token_ids)} bit_exact={same}")
        assert same

    # prefix 命中后结果仍一致：warm 请求写入缓存，hit 请求共享前 12 个 token
    eng = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=4,
    )
    prefix = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    eng.add_request("warm", prefix + [40], 4)
    eng.run()
    eng.add_request("hit", prefix + [77], 4)
    hit = eng.run()["hit"]
    same = list(hit.token_ids) == naive_greedy(model, prefix + [77], 4)
    print(f"prefix hit: cached_tokens={hit.prefix_cached_tokens} bit_exact={same}")
    assert hit.prefix_cached_tokens == 12 and same


def m5_streaming() -> None:
    rule("M5 流式输出：TokenEvent 生成器逐 token yield")
    model = MiniGPT(seed=7)
    eng = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=16, max_num_seqs=2,
    )
    eng.add_request("A", [1, 2, 3, 4, 5, 6], 3)
    eng.add_request("B", [11, 12, 13, 14, 15, 16], 3)
    stream: list[tuple[str, int, int, int, bool]] = []
    for event in eng.generate():
        stream.append((event.request_id, event.token_id, event.token_index,
                       event.step, event.finished))
    print(f"events={stream}")
    assert len(stream) == 6
    per_req: dict[str, list[tuple[int, int]]] = {"A": [], "B": []}
    for req_id, _token, idx, step, _fin in stream:
        per_req[req_id].append((idx, step))
    print(f"per-request (token_index, step): {per_req}")
    for req_id, seq in per_req.items():
        assert [idx for idx, _ in seq] == [0, 1, 2]
        assert len({step for _, step in seq}) == 3  # 每个 token 在不同 step 产出
    assert stream[-2][4] or stream[-1][4]

    # chunked prefill 期间不产出 token；只在采样时 yield
    eng2 = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4,
        max_num_batched_tokens=8, max_num_seqs=1,
    )
    eng2.add_request("P", [3 + i for i in range(20)], 2)
    stream_steps: list[tuple[int, int]] = []
    for event in eng2.generate():
        stream_steps.append((event.step, event.token_index))
    print(f"chunked stream (step, token_index)={stream_steps}")
    assert stream_steps == [(3, 0), (4, 1)]


def m6_stats_and_failures() -> None:
    rule("M6 吞吐 / KV 账本统计 + 故意改错与失败验收反例")
    model = MiniGPT(seed=7)
    cfg = model.config
    num_blocks, block_size = 64, 4
    eng = MiniVLLMEngine(
        model=model, num_blocks=num_blocks, block_size=block_size,
        max_num_batched_tokens=32, max_num_seqs=8,
    )
    prompts = [[(k * 13 + i) % 90 for i in range(12)] for k in range(4)]
    for k, prompt in enumerate(prompts):
        eng.add_request(f"r{k}", prompt, 8)
    started = time.perf_counter()
    results = eng.run()
    elapsed = time.perf_counter() - started
    generated = sum(len(r.token_ids) for r in results.values())
    throughput = generated / elapsed
    exact = all(
        list(results[f"r{k}"].token_ids) == naive_greedy(model, prompts[k], 8)
        for k in range(4)
    )
    print(f"batch=4 prompt=12 gen=8: generated={generated} steps={eng.stats.steps} "
          f"max_batch={eng.stats.max_batch_size} scheduled_tokens={eng.stats.scheduled_tokens}")
    print(f"throughput: {generated} tokens / {elapsed*1000:.1f} ms = {throughput:.1f} tok/s "
          f"(共享机器，仅作演示，每次运行会变)")
    assert generated == 32 and exact and throughput > 0

    per_token = cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * 2 * F32_BYTES
    pool_bytes = per_token * num_blocks * block_size
    kv_actual = (
        eng.kv_cache.k.numel() * eng.kv_cache.k.element_size()
        + eng.kv_cache.v.numel() * eng.kv_cache.v.element_size()
    )
    print(f"KV 账本 MiniGPT: layers={cfg.n_layers} kv_heads={cfg.n_kv_heads} "
          f"head_dim={cfg.head_dim} dtype=float32 -> {per_token} B/token")
    print(f"KV 池: {num_blocks} blocks x {block_size} slots x {per_token} B = "
          f"{pool_bytes} B ({pool_bytes / 1024:.1f} KiB); tensor actual={kv_actual} B")
    assert kv_actual == pool_bytes
    opt_per_token = 12 * 12 * 64 * 2 * 2  # 12 层, 12 KV 头, head_dim 64, K+V, FP16
    print(f"对照 opt-125m FP16: {opt_per_token} B/token; block_size=128 -> "
          f"{opt_per_token * 128} B/block; 135552 tokens -> "
          f"{135552 * opt_per_token / 1024**3:.3f} GiB")
    assert opt_per_token == 36864

    # 故意改错 1：非法输入与配置冲突，全部是真异常
    bad_cases = [
        ("空 prompt", lambda: eng.add_request("x", [], 1)),
        ("token 越界", lambda: eng.add_request("x", [cfg.vocab_size], 1)),
        ("超 max_model_len", lambda: eng.add_request("x", [1] * 250, 10)),
        ("重复 request_id", lambda: eng.add_request("r0", [1, 2], 1)),
        ("预算 < max_num_seqs",
         lambda: MiniVLLMEngine(model=model, max_num_batched_tokens=2, max_num_seqs=4)),
    ]
    for label, fn in bad_cases:
        try:
            fn()
        except (ValueError, TypeError) as exc:
            print(f"[故意改错] {label} -> {type(exc).__name__}: {exc}")
        else:  # pragma: no cover
            raise AssertionError(f"{label} 应当报错")

    # 故意改错 2：写共享/已缓存块被写保护拦截
    bm = BlockManager(4, 4)
    blocks = bm.allocate(1)
    assert blocks is not None
    bm.cache_full_blocks(blocks, [1, 2, 3, 4], 4)
    try:
        bm.assert_writable(blocks)
    except RuntimeError as exc:
        print(f"[故意改错] 写已缓存块 -> RuntimeError: {exc}")
    else:  # pragma: no cover
        raise AssertionError("cached block must be read-only")

    # 失败验收反例：关掉 prefix cache 后，“命中 token 数 > 0”这条验收必须失败
    no_cache = MiniVLLMEngine(
        model=model, num_blocks=24, block_size=4, max_num_batched_tokens=8,
        max_num_seqs=4, enable_prefix_cache=False,
    )
    no_cache.add_request("warm", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 40], 4)
    no_cache.run()
    no_cache.add_request("hit", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 77], 4)
    hit = no_cache.run()["hit"]
    try:
        assert hit.prefix_cached_tokens > 0, (
            f"prefix cache disabled: got {hit.prefix_cached_tokens}"
        )
    except AssertionError as exc:
        print(f"[失败验收反例] AssertionError: {exc}")
    else:  # pragma: no cover
        raise AssertionError("negative check must fail when prefix cache is disabled")


def main() -> None:
    m1_block_manager()
    m2_paged_attention()
    m3_scheduler()
    m4_greedy_bit_exact()
    m5_streaming()
    m6_stats_and_failures()
    rule("验收总结")
    print("M1-M6 全部通过：前缀命中、抢占恢复、贪心 bit-exact、流式输出、吞吐/KV 统计均有真实输出。")
    print("故意改错与失败验收反例已按预期报错（见上方 [故意改错] / [失败验收反例]）。")


if __name__ == "__main__":
    main()
