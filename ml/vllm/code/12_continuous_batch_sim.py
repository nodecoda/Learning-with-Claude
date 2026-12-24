"""Ch 12 连续批处理模拟：静态批处理 vs 连续批处理。

运行（从仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/12_continuous_batch_sim.py

说明：这是教学用离散事件模拟，不是 GPU 实测。时间单位是自定的「单位」，
每次迭代（step）耗时按下面的常数表计算；常数只用于放大调度结构差异。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 教学用代价模型：一次迭代有固定开销，预填充 token 是计算受限，解码 token
# 是访存受限（同一步里增加一行 decode 的边际成本低于一个 prefill token）。
STEP_OVERHEAD = 1.0
PREFILL_UNIT = 0.025
DECODE_UNIT = 0.004


@dataclass(frozen=True)
class RequestSpec:
    req_id: str
    prompt_len: int
    output_len: int


@dataclass
class RequestRuntime:
    spec: RequestSpec
    computed: int = 0  # 已计算的 token 数（对应 num_computed_tokens）
    generated: int = 0  # 已产出的 token 数
    status: str = "WAITING"
    finish_time: float = 0.0
    steps: int = 0

    @property
    def num_tokens(self) -> int:
        """已存在的 token 总数 = prompt + 已生成输出。"""
        return self.spec.prompt_len + self.generated

    @property
    def gap(self) -> int:
        return self.num_tokens - self.computed

    def sample_one(self) -> bool:
        """模型算出 logits 后采一个 token；返回请求是否完成。"""
        self.generated += 1
        return self.generated >= self.spec.output_len


def step_duration(
    prefill_tokens: int,
    decode_tokens: int,
    *,
    step_overhead: float = STEP_OVERHEAD,
    prefill_unit: float = PREFILL_UNIT,
    decode_unit: float = DECODE_UNIT,
) -> float:
    return (
        step_overhead
        + prefill_unit * prefill_tokens
        + decode_unit * decode_tokens
    )


class BudgetExceededError(RuntimeError):
    """调度结果超出 token budget；真实 Scheduler 在末尾用 assert 拦住同类错误。"""


def check_budget(total_scheduled: int, budget: int) -> None:
    # 对应 vllm/v1/core/sched/scheduler.py:1706-1707 的 assert
    if total_scheduled > budget:
        raise BudgetExceededError(
            f"total_num_scheduled_tokens={total_scheduled} > max_num_batched_tokens={budget}"
        )


@dataclass
class StaticResult:
    finish_time: float
    per_request_finish: dict[str, float]
    total_tokens: int
    useful_tokens: int
    padded_tokens: int
    steps: int
    trace: list[str] = field(default_factory=list)


def simulate_static(
    specs: list[RequestSpec],
    *,
    batch_size: int = 4,
    step_overhead: float = STEP_OVERHEAD,
    prefill_unit: float = PREFILL_UNIT,
    decode_unit: float = DECODE_UNIT,
) -> StaticResult:
    """静态批处理：固定 batch，padding 到最长 prompt 与最长输出；批内请求全部
    结束后才能开下一批，已完成请求的槽位保持占用。"""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    clock = 0.0
    total_useful = 0
    total_padded = 0
    total_steps = 0
    per_request_finish: dict[str, float] = {}
    trace: list[str] = []

    for wave_index, start in enumerate(range(0, len(specs), batch_size), 1):
        batch = specs[start : start + batch_size]
        max_prompt = max(r.prompt_len for r in batch)
        max_output = max(r.output_len for r in batch)

        # 1. 一个 prefill 步：所有请求 padding 到 max_prompt 后一起算。
        padded_prefill = len(batch) * max_prompt
        useful_prefill = sum(r.prompt_len for r in batch)
        cost = step_duration(
            padded_prefill, 0, step_overhead=step_overhead,
            prefill_unit=prefill_unit, decode_unit=decode_unit,
        )
        clock += cost
        total_steps += 1
        total_padded += padded_prefill - useful_prefill
        total_useful += useful_prefill
        trace.append(
            f"  wave {wave_index} step {total_steps:>2}: "
            f"prefill padded={padded_prefill} useful={useful_prefill} "
            f"padding={padded_prefill - useful_prefill} cost={cost:.3f}"
        )

        # 第一个输出 token 在 prefill 末尾采样；之后每个 decode 步为整个 batch
        # 跑一次前向（哪怕某些请求已经生成完，它的槽位仍在 batch 里 padding）。
        for decode_step in range(1, max_output):
            padded_decode = len(batch)
            cost = step_duration(
                0, padded_decode, step_overhead=step_overhead,
                prefill_unit=prefill_unit, decode_unit=decode_unit,
            )
            clock += cost
            total_steps += 1
            active = sum(1 for r in batch if r.output_len > decode_step)
            total_useful += active
            total_padded += padded_decode - active
            trace.append(
                f"  wave {wave_index} step {total_steps:>2}: "
                f"decode rows={padded_decode} useful={active} "
                f"padding={padded_decode - active} cost={cost:.3f}"
            )

        # 整批结束才释放槽位，因此批内所有请求的完成时间都是本批结束时刻。
        for r in batch:
            per_request_finish[r.req_id] = clock

    return StaticResult(
        finish_time=clock,
        per_request_finish=per_request_finish,
        total_tokens=total_useful + total_padded,
        useful_tokens=total_useful,
        padded_tokens=total_padded,
        steps=total_steps,
        trace=trace,
    )


@dataclass
class ContinuousResult:
    finish_time: float
    per_request_finish: dict[str, float]
    total_useful_tokens: int
    total_steps: int
    budget_used: list[int]
    trace: list[str] = field(default_factory=list)


def simulate_continuous(
    specs: list[RequestSpec],
    *,
    max_num_batched_tokens: int,
    max_num_seqs: int,
    max_model_len: int = 256,
    chunked_prefill: bool = True,
    buggy_ignore_chunking: bool = False,
    step_overhead: float = STEP_OVERHEAD,
    prefill_unit: float = PREFILL_UNIT,
    decode_unit: float = DECODE_UNIT,
) -> ContinuousResult:
    """连续批处理：每个 step 重新填 token budget；running 先拿 token，再准入 waiting。"""
    if max_num_batched_tokens < 1:
        raise ValueError("max_num_batched_tokens must be >= 1")
    if max_num_seqs < 1:
        raise ValueError("max_num_seqs must be >= 1")
    # 对应 vllm/config/scheduler.py:415-420 的校验
    if max_num_batched_tokens < max_num_seqs:
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) must be "
            f"greater than or equal to max_num_seqs ({max_num_seqs})"
        )
    # 对应 vllm/config/scheduler.py:401-413 的校验
    if (
        max_num_batched_tokens < max_model_len
        and not chunked_prefill
    ):
        raise ValueError(
            f"max_num_batched_tokens ({max_num_batched_tokens}) is smaller "
            f"than max_model_len ({max_model_len}). This effectively limits "
            "the maximum sequence length to max_num_batched_tokens and makes "
            "vLLM reject longer sequences."
        )

    waiting = [RequestRuntime(spec) for spec in specs]
    running: list[RequestRuntime] = []
    per_request_finish: dict[str, float] = {}
    clock = 0.0
    total_useful = 0
    budget_used: list[int] = []
    trace: list[str] = []
    step = 0

    while waiting or running:
        step += 1
        budget = max_num_batched_tokens
        scheduled: dict[str, int] = {}
        prefill_tokens = 0
        decode_tokens = 0
        running_snapshot = list(running)

        # ---- 第一阶段：running 请求（对应 scheduler.py:813-1028）----
        for req in running_snapshot:
            if budget <= 0:
                break
            gap = req.gap
            if gap <= 0:
                continue
            # 故意改错：忽略 token budget，按整个 gap 调度
            n = gap if buggy_ignore_chunking else min(gap, budget)
            if not buggy_ignore_chunking:
                budget -= n
            scheduled[req.spec.req_id] = n
            before = req.computed
            req.computed += n
            # 统计这一步里有多少是 prompt 区 token（prefill），多少是 decode
            prompt_tokens_in_step = max(0, min(n, req.spec.prompt_len - before))
            prefill_tokens += prompt_tokens_in_step
            decode_tokens += n - prompt_tokens_in_step

        # ---- 第二阶段：waiting 请求（对应 scheduler.py:1072-1697）----
        admitted: list[RequestRuntime] = []
        while waiting and budget > 0 and len(running) + len(admitted) < max_num_seqs:
            req = waiting[0]
            gap = req.gap
            if not chunked_prefill and gap > budget:
                # 对应 scheduler.py:1411-1418：禁用 chunked prefill 时直接 break
                break
            n = gap if buggy_ignore_chunking else min(gap, budget)
            if not buggy_ignore_chunking:
                budget -= n
            waiting.pop(0)
            admitted.append(req)
            scheduled[req.spec.req_id] = n
            before = req.computed
            req.computed += n
            prompt_tokens_in_step = max(0, min(n, req.spec.prompt_len - before))
            prefill_tokens += prompt_tokens_in_step
            decode_tokens += n - prompt_tokens_in_step

        total = sum(scheduled.values())
        if total == 0 and waiting:
            raise RuntimeError(
                "调度停滞：waiting 非空但本步没有任何请求被调度；"
                "检查 chunked_prefill 与 max_num_batched_tokens 是否矛盾"
            )
        check_budget(total, max_num_batched_tokens)
        budget_used.append(total)

        cost = step_duration(
            prefill_tokens, decode_tokens, step_overhead=step_overhead,
            prefill_unit=prefill_unit, decode_unit=decode_unit,
        )
        clock += cost
        total_useful += total

        if admitted:
            for req in admitted:
                req.status = "RUNNING"
            running.extend(admitted)

        # ---- 输出阶段：本步算完的请求采样一个 token ----
        finished: list[RequestRuntime] = []
        for req in running:
            if scheduled.get(req.spec.req_id, 0) == 0:
                continue
            req.steps += 1
            # computed 追上 num_tokens 才能采样（chunk 未结束的 prefill 不采样）
            if req.computed == req.num_tokens:
                done = req.sample_one()
                if done:
                    req.status = "FINISHED"
                    req.finish_time = clock
                    per_request_finish[req.spec.req_id] = clock
                    finished.append(req)
        if finished:
            done_ids = {r.spec.req_id for r in finished}
            running = [r for r in running if r.spec.req_id not in done_ids]

        trace.append(
            f"  step {step:>2}: {scheduled} total={total:>2}/{max_num_batched_tokens} "
            f"prefill={prefill_tokens} decode={decode_tokens} "
            f"running={len(running)} waiting={len(waiting)} cost={cost:.3f}"
        )

    return ContinuousResult(
        finish_time=clock,
        per_request_finish=per_request_finish,
        total_useful_tokens=total_useful,
        total_steps=step,
        budget_used=budget_used,
        trace=trace,
    )


def summarize_static(specs: list[RequestSpec], res: StaticResult) -> None:
    n = len(specs)
    useful = res.useful_tokens
    padded = res.padded_tokens
    total = res.total_tokens
    avg_latency = sum(res.per_request_finish.values()) / n
    print(f"[静态批处理] batch_size=4，{n} 个请求（固定 batch，padding 到最长）")
    for line in res.trace:
        print(line)
    print(
        f"  完成时间(全部)={res.finish_time:.3f} 单位 | 平均请求延迟={avg_latency:.3f} | "
        f"steps={res.steps}"
    )
    print(
        f"  有效 token={useful} / 计算 token={total} "
        f"(padding 浪费 {padded}, {padded / total * 100:.1f}%) | "
        f"吞吐={useful / res.finish_time:.2f} useful tok/单位"
    )
    print("  各请求完成时间:", ", ".join(
        f"{s.req_id}={res.per_request_finish[s.req_id]:.3f}" for s in specs
    ))


def summarize_continuous(
    specs: list[RequestSpec], res: ContinuousResult, budget: int, max_num_seqs: int
) -> None:
    n = len(specs)
    avg_latency = sum(res.per_request_finish.values()) / n
    total_budget = res.total_steps * budget
    util = res.total_useful_tokens / total_budget * 100
    print(
        f"[连续批处理] max_num_batched_tokens={budget}, max_num_seqs={max_num_seqs}"
    )
    for line in res.trace:
        print(line)
    print(
        f"  完成时间(全部)={res.finish_time:.3f} 单位 | 平均请求延迟={avg_latency:.3f} | "
        f"steps={res.total_steps}"
    )
    print(
        f"  有效 token={res.total_useful_tokens} / 预算容量={total_budget} "
        f"(token-budget 利用率 {util:.1f}%) | "
        f"吞吐={res.total_useful_tokens / res.finish_time:.2f} useful tok/单位"
    )
    print("  各请求完成时间:", ", ".join(
        f"{s.req_id}={res.per_request_finish[s.req_id]:.3f}" for s in specs
    ))


def main() -> None:
    specs = [
        RequestSpec("R0", prompt_len=12, output_len=6),
        RequestSpec("R1", prompt_len=4, output_len=10),
        RequestSpec("R2", prompt_len=20, output_len=3),
        RequestSpec("R3", prompt_len=8, output_len=8),
        RequestSpec("R4", prompt_len=6, output_len=4),
    ]
    budget = 16
    max_num_seqs = 4
    print("=== 正常路径：同一个请求集合，静态 vs 连续 ===")
    print(
        "代价模型: 每步耗时 = "
        f"{STEP_OVERHEAD} + {PREFILL_UNIT}*prefill_tokens + {DECODE_UNIT}*decode_tokens"
    )
    static_res = simulate_static(specs, batch_size=max_num_seqs)
    summarize_static(specs, static_res)
    print()
    cont_res = simulate_continuous(
        specs, max_num_batched_tokens=budget, max_num_seqs=max_num_seqs
    )
    summarize_continuous(specs, cont_res, budget, max_num_seqs)

    print("\n=== 边界：max_num_seqs=1 时 token budget 大量闲置 ===")
    tight = simulate_continuous(
        specs, max_num_batched_tokens=budget, max_num_seqs=1
    )
    print(
        f"  steps={tight.total_steps}, 利用率="
        f"{tight.total_useful_tokens / (tight.total_steps * budget) * 100:.1f}%, "
        f"完成时间={tight.finish_time:.3f}"
    )

    print("\n=== 对比：关闭 chunked prefill 时的队头阻塞（预算 16，max_model_len 16）===")
    no_chunk_specs = [
        RequestSpec("A", prompt_len=12, output_len=4),
        RequestSpec("B", prompt_len=4, output_len=4),
        RequestSpec("C", prompt_len=15, output_len=2),
        RequestSpec("D", prompt_len=4, output_len=2),
    ]
    no_chunk = simulate_continuous(
        no_chunk_specs, max_num_batched_tokens=16, max_num_seqs=4,
        max_model_len=16, chunked_prefill=False,
    )
    with_chunk = simulate_continuous(
        no_chunk_specs, max_num_batched_tokens=16, max_num_seqs=4,
        max_model_len=16, chunked_prefill=True,
    )
    print(f"  chunked_prefill=False: steps={no_chunk.total_steps}, "
          f"完成时间={no_chunk.finish_time:.3f}")
    print(f"  chunked_prefill=True : steps={with_chunk.total_steps}, "
          f"完成时间={with_chunk.finish_time:.3f}")
    print("  False 的 step 2:", no_chunk.trace[1].strip())
    print("  True  的 step 2:", with_chunk.trace[1].strip())

    print("\n=== 失败案例 1：故意不按 budget 切分，触发预算断言 ===")
    try:
        simulate_continuous(
            specs, max_num_batched_tokens=budget, max_num_seqs=max_num_seqs,
            buggy_ignore_chunking=True,
        )
    except BudgetExceededError as exc:
        print(f"  {type(exc).__name__}: {exc}")

    print("\n=== 失败案例 2：非法参数组合 max_num_batched_tokens < max_num_seqs ===")
    try:
        simulate_continuous(specs, max_num_batched_tokens=2, max_num_seqs=4)
    except ValueError as exc:
        print(f"  {type(exc).__name__}: {exc}")

    print("\n=== 失败案例 3：关闭 chunked prefill 且预算小于 max_model_len ===")
    try:
        simulate_continuous(
            no_chunk_specs, max_num_batched_tokens=16, max_num_seqs=4,
            max_model_len=24, chunked_prefill=False,
        )
    except ValueError as exc:
        print(f"  {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
