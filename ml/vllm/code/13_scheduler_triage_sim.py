"""Ch 13 V1 Scheduler triage 模拟：3 个请求按源码顺序走完 running -> waiting。

运行（从仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/13_scheduler_triage_sim.py

这份模拟复刻 vLLM 0.35.0 的关键字段与调度顺序（不含 KV cache、encoder、
spec decode、KV connector 等分支），用于把 scheduler.py 的阅读顺序落到可观察输出上。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum


class RequestStatus(IntEnum):
    """对应 vllm/v1/request.py:427-443。值的顺序决定 is_finished 的判断。"""

    WAITING = 1
    WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR = 2
    WAITING_FOR_REMOTE_KVS = 3
    WAITING_FOR_STREAMING_REQ = 4
    RUNNING = 5
    PREEMPTED = 6
    FINISHED_STOPPED = 7
    FINISHED_LENGTH_CAPPED = 8
    FINISHED_ABORTED = 9
    FINISHED_IGNORED = 10
    FINISHED_ERROR = 11
    FINISHED_REPETITION = 12

    @staticmethod
    def is_finished(status: "RequestStatus") -> bool:
        # 对应 request.py:449-450：因为 IntEnum 的顺序，直接比较大小
        return status > RequestStatus.PREEMPTED


@dataclass
class MiniRequest:
    """只保留 Request(vllm/v1/request.py:63) 里与调度 triage 相关的字段。"""

    index: int
    request_id: str
    prompt_len: int
    max_tokens: int
    priority: int = 0
    arrival_time: float = 0.0
    status: RequestStatus = RequestStatus.WAITING
    num_computed_tokens: int = 0
    output_tokens: list[int] = field(default_factory=list)
    num_preemptions: int = 0
    is_prefill_chunk: bool = False
    total_scheduled_tokens: int = 0

    @property
    def num_tokens(self) -> int:
        return self.prompt_len + len(self.output_tokens)

    @property
    def num_tokens_with_spec(self) -> int:
        # 本模拟不启用投机解码，所以 spec_token_ids 为空
        return self.num_tokens

    def append_output_token(self, token_id: int) -> None:
        self.output_tokens.append(token_id)

    @property
    def is_finished(self) -> bool:
        return RequestStatus.is_finished(self.status)


@dataclass
class SchedulerOutput:
    """对应 vllm/v1/core/sched/output.py:245 的核心字段。"""

    scheduled_new_reqs: list[str]
    scheduled_cached_reqs: list[str]
    num_scheduled_tokens: dict[str, int]
    total_num_scheduled_tokens: int
    preempted_req_ids: set[str] = field(default_factory=set)
    finished_req_ids: set[str] = field(default_factory=set)


class MiniScheduler:
    """复刻 Scheduler.__init__ / schedule / _update_after_schedule / update_from_output
    的主干控制流。行号注释均指向 vllm/v1/core/sched/scheduler.py（v0.35.0）。"""

    def __init__(
        self,
        requests: list[MiniRequest],
        *,
        max_num_batched_tokens: int = 8,
        max_num_seqs: int = 3,
        max_model_len: int = 256,
        chunked_prefill: bool = True,
        long_prefill_token_threshold: int = 0,
    ) -> None:
        if max_num_batched_tokens < 1:
            raise ValueError("max_num_batched_tokens must be >= 1")
        # 对应 config/scheduler.py:415-420
        if max_num_batched_tokens < max_num_seqs:
            raise ValueError(
                f"max_num_batched_tokens ({max_num_batched_tokens}) must be "
                f"greater than or equal to max_num_seqs ({max_num_seqs})"
            )
        # 对应 config/scheduler.py:401-413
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

        self.max_num_scheduled_tokens = max_num_batched_tokens
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_running_reqs = max_num_seqs  # scheduler.py:149
        self.max_num_active_reqs = max_num_seqs  # scheduler.py:152-156
        self.max_model_len = max_model_len
        self.chunked_prefill = chunked_prefill
        self.long_prefill_token_threshold = long_prefill_token_threshold
        self.num_sampled_tokens_per_step = 1

        # scheduler.py:258-269：waiting 是请求队列，running 是 list
        self.waiting: deque[MiniRequest] = deque(requests)
        self.running: list[MiniRequest] = []
        self.requests: dict[str, MiniRequest] = {
            r.request_id: r for r in requests
        }
        self.finished_req_ids: set[str] = set()  # scheduler.py:275
        self.reset_preempted_req_ids: set[str] = set()  # scheduler.py:278
        self.current_step = 0  # scheduler.py:736

    def schedule(self) -> SchedulerOutput:
        self.current_step += 1
        self._last_prefill_scheduled = False

        # scheduler.py:748-750
        scheduled_new_reqs: list[MiniRequest] = []
        scheduled_running_reqs: list[MiniRequest] = []
        preempted_reqs: list[MiniRequest] = []  # 本模拟不触发抢占

        num_scheduled_tokens: dict[str, int] = {}
        # scheduler.py:761-764
        token_budget = self.max_num_scheduled_tokens
        input_budget = self.max_num_batched_tokens

        # ============ 第一段：先调度 RUNNING（scheduler.py:813-1069） ============
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            if input_budget <= 0:  # scheduler.py:817（无 spec decode 时 draft_slots=0）
                break

            # scheduler.py:845-849
            num_new_tokens = (
                request.num_tokens_with_spec - request.num_computed_tokens
            )
            # 只有在 chunked prefill 打开且不止一个候选请求时，长 prefill 阈值才生效
            if 0 < self.long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = self.long_prefill_token_threshold
            # scheduler.py:852-854
            num_new_tokens = min(num_new_tokens, token_budget, input_budget)
            # scheduler.py:858-863：为采样留一个位置
            num_new_tokens = min(
                num_new_tokens,
                self.max_model_len
                - request.num_computed_tokens
                - self.num_sampled_tokens_per_step,
            )
            if num_new_tokens <= 0:
                # scheduler.py:897-915：注意这里是 continue 不是 break
                req_index += 1
                continue

            # （源码此处先 allocate_slots；本模拟没有 KV 容量约束）
            scheduled_running_reqs.append(request)
            self._last_prefill_scheduled |= request.is_prefill_chunk
            req_id = request.request_id
            num_scheduled_tokens[req_id] = num_new_tokens
            token_budget -= num_new_tokens  # scheduler.py:1023
            input_budget -= num_new_tokens  # scheduler.py:1024
            req_index += 1

        # ============ 第二段：再调度 WAITING（scheduler.py:1072-1697） ============
        if not preempted_reqs:
            while (
                self.waiting
                and token_budget > 0
                and len(self.running) < self.max_num_active_reqs
            ):
                request = self.waiting[0]
                # scheduler.py:1641-1645：只有 WAITING / PREEMPTED 能从这里入 running
                if request.status not in (
                    RequestStatus.WAITING,
                    RequestStatus.PREEMPTED,
                ):
                    raise RuntimeError(
                        f"Invalid request status: {request.status.name}"
                    )

                request_token_budget = min(token_budget, input_budget)
                # scheduler.py:1380：用 num_tokens 而不是 num_prompt_tokens，
                # 这样 PREEMPTED 恢复时把已生成的输出也算进重算范围。
                num_new_tokens = request.num_tokens - request.num_computed_tokens
                if 0 < self.long_prefill_token_threshold < num_new_tokens:
                    num_new_tokens = self.long_prefill_token_threshold

                # scheduler.py:1411-1418：关闭 chunked prefill 时，放不下就 break，
                # 队头长请求会挡住后面的短请求。
                if (
                    not self.chunked_prefill
                    and num_new_tokens > request_token_budget
                ):
                    break
                num_new_tokens = min(num_new_tokens, request_token_budget)
                if num_new_tokens <= 0:
                    break

                self.waiting.popleft()
                self.running.append(request)  # scheduler.py:1631
                request.status = RequestStatus.RUNNING  # scheduler.py:1656
                scheduled_new_reqs.append(request)
                num_scheduled_tokens[request.request_id] = num_new_tokens
                token_budget -= num_new_tokens
                input_budget -= num_new_tokens

        total = sum(num_scheduled_tokens.values())
        # scheduler.py:1706-1707
        if total > self.max_num_scheduled_tokens:
            raise AssertionError(
                f"total_num_scheduled_tokens={total} > "
                f"max_num_scheduled_tokens={self.max_num_scheduled_tokens}"
            )

        # scheduler.py:1795-1822
        output = SchedulerOutput(
            scheduled_new_reqs=[r.request_id for r in scheduled_new_reqs],
            scheduled_cached_reqs=[r.request_id for r in scheduled_running_reqs],
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total,
            preempted_req_ids=set(self.reset_preempted_req_ids),
            finished_req_ids=set(self.finished_req_ids),
        )
        self._update_after_schedule(output)  # scheduler.py:1855
        return output

    def _update_after_schedule(self, output: SchedulerOutput) -> None:
        """对应 scheduler.py:1925-1962。"""
        for req_id, num_scheduled in output.num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled
            request.total_scheduled_tokens += num_scheduled
            # scheduler.py:1943-1945
            request.is_prefill_chunk = (
                request.num_computed_tokens < request.num_tokens
            )
        # scheduler.py:1961-1962：清掉这一步已经带出去的 ID 集合
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()

    def update_from_output(
        self, output: SchedulerOutput
    ) -> tuple[dict[str, int], list[str], list[str]]:
        """对应 scheduler.py:2397 的主循环与 finished 清理。

        返回 (本步采样到的 token, 本步完成的请求, 本步清理的请求)。
        """
        sampled: dict[str, int] = {}
        finished: list[str] = []
        freed: list[str] = []

        for req_id, _ in output.num_scheduled_tokens.items():
            request = self.requests[req_id]
            # 若 computed 还没追上 num_tokens，说明只是 prefill 的一个 chunk，
            # 模型不会采样输出 token（EngineCore 也不返回部分 prefill 输出）。
            if request.num_computed_tokens < request.num_tokens:
                continue

            token_id = 1000 + request.index * 100 + len(request.output_tokens)
            request.append_output_token(token_id)
            sampled[req_id] = token_id

            # 对应 vllm/v1/core/sched/utils.py:114-119 的 check_stop：
            # num_tokens 触达 max_model_len 或输出数触达 max_tokens 都按 length 停止
            if (
                request.num_tokens >= self.max_model_len
                or len(request.output_tokens) >= request.max_tokens
            ):
                request.status = RequestStatus.FINISHED_LENGTH_CAPPED
                finished.append(req_id)

        # scheduler.py:2724-2730：从 running 移除已停止请求
        if finished:
            finished_set = set(finished)
            self.running = [
                r for r in self.running if r.request_id not in finished_set
            ]
            # scheduler.py:2654-2656 -> _free_request(request)
            for req_id in finished:
                self._free_request(self.requests[req_id])
                freed.append(req_id)

        return sampled, finished, freed

    def _free_request(self, request: MiniRequest) -> None:
        # 对应 scheduler.py:3312-3352：登记 finished_req_ids，释放块并删 entries
        self.finished_req_ids.add(request.request_id)
        self.requests.pop(request.request_id, None)

    def has_requests(self) -> bool:
        return bool(self.waiting or self.running)


def run_triage_demo(
    requests: list[MiniRequest],
    *,
    max_num_batched_tokens: int,
    max_num_seqs: int,
    chunked_prefill: bool = True,
) -> dict[str, MiniRequest]:
    scheduler = MiniScheduler(
        requests,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        chunked_prefill=chunked_prefill,
    )
    print(
        f"配置: max_num_batched_tokens={max_num_batched_tokens}, "
        f"max_num_seqs={max_num_seqs}, chunked_prefill={chunked_prefill}"
    )
    step = 0
    while scheduler.has_requests():
        step += 1
        output = scheduler.schedule()
        computed_state = ", ".join(
            f"{req_id}:{scheduler.requests[req_id].num_computed_tokens}"
            f"/{scheduler.requests[req_id].num_tokens}"
            + ("(chunk)" if scheduler.requests[req_id].is_prefill_chunk else "")
            for req_id in output.num_scheduled_tokens
        )
        sampled, finished, freed = scheduler.update_from_output(output)
        print(f"step {step}:")
        print(
            f"  schedule: new={output.scheduled_new_reqs} "
            f"cached={output.scheduled_cached_reqs} "
            f"num_scheduled={output.num_scheduled_tokens} "
            f"total={output.total_num_scheduled_tokens}"
        )
        print(
            f"  after_schedule: {computed_state} | "
            f"output.finished_req_ids={sorted(output.finished_req_ids)}"
        )
        print(
            f"  update_from_output: sampled={sampled} finished={finished} "
            f"freed={freed}"
        )
    return {r.request_id: r for r in requests}


def main() -> None:
    print("=== 正常路径：3 个请求，budget=8，chunked prefill 开启 ===")
    reqs = [
        MiniRequest(0, "R0", prompt_len=6, max_tokens=4, arrival_time=0.0),
        MiniRequest(1, "R1", prompt_len=10, max_tokens=3, arrival_time=0.1),
        MiniRequest(2, "R2", prompt_len=4, max_tokens=2, arrival_time=0.2),
    ]
    stats = run_triage_demo(
        reqs, max_num_batched_tokens=8, max_num_seqs=3, chunked_prefill=True
    )
    print("\n各请求最终状态:")
    for rid in ("R0", "R1", "R2"):
        r = stats[rid]
        print(
            f"  {rid}: prompt={r.prompt_len} outputs={r.output_tokens} "
            f"finish_reason=length scheduled_tokens={r.total_scheduled_tokens} "
            f"status={r.status.name}"
        )

    print("\n=== 对比：关闭 vs 开启 chunked prefill（budget=12, max_model_len=12）===")
    chunk_specs = [
        ("A", 6, 2),
        ("B", 9, 2),
        ("C", 4, 2),
        ("D", 3, 2),
    ]
    for chunked in (False, True):
        reqs2 = [
            MiniRequest(i, rid, prompt_len=p, max_tokens=o)
            for i, (rid, p, o) in enumerate(chunk_specs)
        ]
        scheduler = MiniScheduler(
            reqs2, max_num_batched_tokens=12, max_num_seqs=4,
            max_model_len=12, chunked_prefill=chunked,
        )
        print(f"  chunked_prefill={chunked}")
        step = 0
        while scheduler.has_requests():
            step += 1
            if step > 30:
                raise RuntimeError("模拟步数超限，可能存在调度停滞")
            output = scheduler.schedule()
            print(
                f"    step {step}: num_scheduled={output.num_scheduled_tokens} "
                f"total={output.total_num_scheduled_tokens}/12 "
                f"running={[r.request_id for r in scheduler.running]}"
            )
            scheduler.update_from_output(output)

    print("\n=== 失败案例 1：非法参数，budget 小于 max_num_seqs ===")
    try:
        MiniScheduler([], max_num_batched_tokens=2, max_num_seqs=4)
    except ValueError as exc:
        print(f"  {type(exc).__name__}: {exc}")

    print("\n=== 失败案例 2：把 RUNNING 请求塞回 waiting，触发状态断言 ===")
    bad = MiniRequest(0, "BAD", prompt_len=4, max_tokens=2)
    bad.status = RequestStatus.RUNNING
    try:
        MiniScheduler([bad], max_num_batched_tokens=8, max_num_seqs=2).schedule()
    except RuntimeError as exc:
        print(f"  {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
