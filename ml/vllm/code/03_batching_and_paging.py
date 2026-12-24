"""Ch 03 为什么需要 vLLM：静态 batching 的浪费，以及连续预分配 vs 分页模拟。

运行（从仓库根目录；纯 Python，不启动 vLLM 引擎）：
  .scratch/vllm-env/bin/python ml/vllm/code/03_batching_and_paging.py

模拟模型（离散时间，非真实引擎计时）：
- 总 KV 容量 capacity_tokens=1024（相当于 64 个 16-token block）。
- 每个请求在准入 step 做一次 prefill（占 prompt_len 个 KV token，并产出第 1 个输出 token）；
  之后每个 step 生成 1 个 token，同时把上一 token 的 KV 追加 1 个 slot；
  生成满 output_len 后在该 step 末立即释放（最后一个输出 token 的 KV 不需要再存）。
- 连续预分配（contiguous）: 准入时一次性预留 max_model_len=256 slots，完成即释放；
  FCFS，容量不足就等待。
- 分页（paged）: 准入时按 ceil(prompt_len/block_size) 分配 block，decode 跨越 block 边界时再追加；
  block 从共享池取，完成即归还；容量不足就等待或该 step stall。
- 同一 trace、同一容量，比较资源-时间利用率 = sum(useful KV tokens) / sum(reserved slots)。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ReqSpec:
    rid: int
    arrival: int
    prompt_len: int
    output_len: int


@dataclass
class ActiveReq:
    spec: ReqSpec
    generated: int
    kv_len: int
    blocks: int = 0


@dataclass(frozen=True)
class SimResult:
    mode: str
    completed: int
    makespan: int
    peak_concurrency: int
    peak_reserved_tokens: int
    useful_token_steps: int
    reserved_token_steps: int
    stalled_request_steps: int

    @property
    def utilization(self) -> float:
        return self.useful_token_steps / self.reserved_token_steps


# 20 个合成请求：每 5 step 成批到达 4 个、长度差异明显，便于观察预留浪费与动态准入
TRACE: list[ReqSpec] = [
    ReqSpec(0, 0, 12, 4),
    ReqSpec(1, 0, 20, 10),
    ReqSpec(2, 0, 8, 24),
    ReqSpec(3, 0, 32, 6),
    ReqSpec(4, 5, 16, 32),
    ReqSpec(5, 5, 24, 8),
    ReqSpec(6, 5, 12, 16),
    ReqSpec(7, 5, 28, 48),
    ReqSpec(8, 10, 16, 12),
    ReqSpec(9, 10, 20, 20),
    ReqSpec(10, 10, 8, 6),
    ReqSpec(11, 10, 24, 16),
    ReqSpec(12, 15, 12, 28),
    ReqSpec(13, 15, 20, 8),
    ReqSpec(14, 15, 16, 12),
    ReqSpec(15, 15, 28, 36),
    ReqSpec(16, 20, 12, 10),
    ReqSpec(17, 20, 20, 24),
    ReqSpec(18, 20, 8, 8),
    ReqSpec(19, 20, 16, 16),
]


def static_batch_waste(
    prompts: list[int], outputs: list[int]
) -> dict[str, float | int]:
    """静态 batch：prompt 左填充到最长 prompt，decode 一起跑到最长输出。"""
    max_prompt = max(prompts)
    max_output = max(outputs)
    prompt_reserved = len(prompts) * max_prompt
    prompt_useful = sum(prompts)
    decode_reserved = len(outputs) * max_output
    decode_useful = sum(outputs)
    return {
        "max_prompt": max_prompt,
        "max_output": max_output,
        "prompt_reserved": prompt_reserved,
        "prompt_useful": prompt_useful,
        "decode_reserved": decode_reserved,
        "decode_useful": decode_useful,
        "reserved_total": prompt_reserved + decode_reserved,
        "useful_total": prompt_useful + decode_useful,
        "waste_pct": 100.0
        * (1 - (prompt_useful + decode_useful) / (prompt_reserved + decode_reserved)),
    }


def validate(capacity_tokens: int, max_model_len: int, block_size: int, mode: str) -> None:
    if capacity_tokens <= 0 or max_model_len <= 0 or block_size <= 0:
        raise ValueError("capacity_tokens、max_model_len、block_size 必须为正数")
    if capacity_tokens % block_size != 0:
        raise ValueError("capacity_tokens 必须是 block_size 的整数倍")
    if mode == "contiguous" and capacity_tokens < max_model_len:
        raise ValueError(
            f"contiguous 模式至少需要 capacity_tokens >= max_model_len，"
            f"收到 {capacity_tokens} < {max_model_len}"
        )


def simulate(
    mode: str,
    *,
    capacity_tokens: int = 1024,
    max_model_len: int = 256,
    block_size: int = 16,
    trace: list[ReqSpec] = TRACE,
) -> SimResult:
    if mode not in ("contiguous", "paged"):
        raise ValueError(f"未知 mode: {mode}")
    validate(capacity_tokens, max_model_len, block_size, mode)

    pool_blocks = capacity_tokens // block_size
    if mode == "contiguous":
        pool_blocks = capacity_tokens // max_model_len  # 等价于 256-token 的大槽位数

    waiting = sorted(trace, key=lambda r: (r.arrival, r.rid))
    active: list[ActiveReq] = []
    completed_at: dict[int, int] = {}
    useful_token_steps = 0
    reserved_token_steps = 0
    stalled_request_steps = 0
    peak_concurrency = 0
    peak_reserved_tokens = 0
    step = 0

    def apply_admission(req: ActiveReq) -> bool:
        if mode == "contiguous":
            if len(active) >= capacity_tokens // max_model_len:
                return False
            active.append(req)
            return True
        need_blocks = math.ceil(req.spec.prompt_len / block_size)
        if need_blocks > free_blocks[0]:
            return False
        free_blocks[0] -= need_blocks
        req.blocks = need_blocks
        active.append(req)
        return True

    free_blocks = [pool_blocks]
    safety = 10_000
    while (waiting or active) and step < safety:
        # 1) FCFS 准入：因为等待队列按到达顺序，遇到第一个放不下的就停止
        while waiting and waiting[0].arrival <= step:
            spec = waiting[0]
            req = ActiveReq(spec=spec, generated=1, kv_len=spec.prompt_len)
            if not apply_admission(req):
                break
            waiting.pop(0)
        # 2) 已在运行的请求做 decode（准入 step 的 prefill 已产出第 1 个 token）
        for req in active:
            if req.generated >= req.spec.output_len:
                continue
            next_kv_len = req.kv_len + 1
            if mode == "paged":
                need_blocks = math.ceil(next_kv_len / block_size)
                if need_blocks > req.blocks:
                    if free_blocks[0] < need_blocks - req.blocks:
                        stalled_request_steps += 1
                        continue
                    free_blocks[0] -= need_blocks - req.blocks
                    req.blocks = need_blocks
            req.kv_len = next_kv_len
            req.generated += 1
        # 3) 记录这一步末（释放完成请求之前）的资源状态
        reserved = sum(max_model_len for _ in active) if mode == "contiguous" else sum(
            r.blocks * block_size for r in active
        )
        useful = sum(r.kv_len for r in active)
        useful_token_steps += useful
        reserved_token_steps += reserved
        peak_concurrency = max(peak_concurrency, len(active))
        peak_reserved_tokens = max(peak_reserved_tokens, reserved)
        # 4) 完成的请求在 step 末释放，供下一步准入
        still_active: list[ActiveReq] = []
        for req in active:
            if req.generated >= req.spec.output_len:
                completed_at[req.spec.rid] = step
                if mode == "paged":
                    free_blocks[0] += req.blocks
            else:
                still_active.append(req)
        active = still_active
        step += 1

    if waiting or active:
        raise RuntimeError("模拟超过安全步数，未收敛")
    if len(completed_at) != len(trace):
        raise RuntimeError("存在未完成请求")
    return SimResult(
        mode=mode,
        completed=len(completed_at),
        makespan=step,
        peak_concurrency=peak_concurrency,
        peak_reserved_tokens=peak_reserved_tokens,
        useful_token_steps=useful_token_steps,
        reserved_token_steps=reserved_token_steps,
        stalled_request_steps=stalled_request_steps,
    )


def print_result(r: SimResult) -> None:
    print(
        f"{r.mode:10s} | completed={r.completed:2d} makespan={r.makespan:3d} "
        f"peak_conc={r.peak_concurrency:2d} peak_reserved={r.peak_reserved_tokens:4d} "
        f"useful/reserved={r.useful_token_steps:5d}/{r.reserved_token_steps:5d} "
        f"util={r.utilization:6.2%} stalls={r.stalled_request_steps}"
    )


def main() -> None:
    print("-- 静态 batching 的 padding / 长尾浪费（合成 4 请求） --")
    prompts = [8, 12, 20, 6]
    outputs = [4, 8, 32, 6]
    w = static_batch_waste(prompts, outputs)
    print("prompts:", prompts, "outputs:", outputs)
    print(
        f"max_prompt={w['max_prompt']} max_output={w['max_output']} "
        f"prompt_slots={w['prompt_useful']}/{w['prompt_reserved']} "
        f"decode_slots={w['decode_useful']}/{w['decode_reserved']} "
        f"total_waste={w['waste_pct']:.1f}%"
    )

    print("\n-- 同一 workload：连续预分配 vs 分页（capacity=1024, max_model_len=256） --")
    print("mode       | completed makespan peak_conc peak_reserved useful/reserved util  stalls")
    contig = simulate("contiguous", capacity_tokens=1024, max_model_len=256, block_size=16)
    print_result(contig)
    paged_results = []
    for block_size in (16, 64, 128):
        r = simulate("paged", capacity_tokens=1024, max_model_len=256, block_size=block_size)
        paged_results.append((block_size, r))
        print(f"[block_size={block_size:3d}]", end=" ")
        print_result(r)

    best = paged_results[0][1]
    print(
        f"\npaged(block=16) vs contiguous: "
        f"util {best.utilization:.2%} vs {contig.utilization:.2%} "
        f"({best.utilization / contig.utilization:.2f}x), "
        f"makespan {best.makespan} vs {contig.makespan} "
        f"({contig.makespan / best.makespan:.2f}x faster in sim)"
    )
    print("note: makespan 是模拟步数，不是真实延迟；仅用于说明资源利用率与周转差异。")

    print("\n-- 故意写错配置，看校验报错 --")
    bad_cases = [
        ("capacity 不是 block 整数倍", dict(mode="paged", capacity_tokens=1000, block_size=16)),
        ("contiguous 容量小于 max_model_len", dict(mode="contiguous", capacity_tokens=128, max_model_len=256)),
    ]
    for label, kwargs in bad_cases:
        try:
            simulate(**kwargs)
        except ValueError as exc:
            print(f"{label}: ValueError: {exc}")


if __name__ == "__main__":
    main()
