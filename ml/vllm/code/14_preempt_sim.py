"""Ch 14 抢占与恢复模拟：V1 recompute 式抢占（无 swap）。

运行（从仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/14_preempt_sim.py

模拟对象：FCFS policy、chunked prefill 开启、固定 KV block 池。
KV 容量单位是 block（block_size 个 token 共享一个 block），不做前缀缓存。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum


class RequestStatus(IntEnum):
    """对应 vllm/v1/request.py:427-443；> PREEMPTED 即 finished。"""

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
        return status > RequestStatus.PREEMPTED


@dataclass
class MiniRequest:
    index: int
    request_id: str
    prompt_len: int
    max_tokens: int
    status: RequestStatus = RequestStatus.WAITING
    num_computed_tokens: int = 0
    output_tokens: list[int] = field(default_factory=list)
    num_blocks: int = 0
    num_preemptions: int = 0
    lost_computed_tokens: int = 0
    recompute_tokens: int = 0
    total_scheduled_tokens: int = 0
    finish_step: int | None = None
    is_prefill_chunk: bool = False

    @property
    def num_tokens(self) -> int:
        return self.prompt_len + len(self.output_tokens)

    @property
    def gap(self) -> int:
        return self.num_tokens - self.num_computed_tokens

    def append_output_token(self, token_id: int) -> None:
        self.output_tokens.append(token_id)


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


class KVBlockPool:
    """极简 block 池：只追踪某请求当前占几个 block，以及池内已用块数。"""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        # 对应 scheduler.py:238 的断言
        assert num_blocks is not None and num_blocks > 0, (
            "num_gpu_blocks must be > 0"
        )
        assert block_size > 0
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.used_blocks = 0

    def blocks_for(self, num_tokens: int) -> int:
        return cdiv(num_tokens, self.block_size)

    def allocate_slots(self, request: MiniRequest, num_new_tokens: int) -> int | None:
        """若池里还有空间，给 request 补足 block 并返回它占用的总块数；否则 None。"""
        required_total = self.blocks_for(
            request.num_computed_tokens + num_new_tokens
        )
        extra = max(0, required_total - request.num_blocks)
        if self.used_blocks + extra > self.num_blocks:
            return None
        self.used_blocks += extra
        request.num_blocks = required_total
        return required_total

    def free(self, request: MiniRequest) -> None:
        self.used_blocks -= request.num_blocks
        request.num_blocks = 0
        assert self.used_blocks >= 0


@dataclass
class SchedulerOutput:
    scheduled_new_reqs: list[str]
    scheduled_cached_reqs: list[str]
    num_scheduled_tokens: dict[str, int]
    total_num_scheduled_tokens: int
    preempted_req_ids: set[str] = field(default_factory=set)
    finished_req_ids: set[str] = field(default_factory=set)


class PreemptingScheduler:
    """只保留抢占相关的 V1 Scheduler 分支（FCFS、chunked prefill 开启）。"""

    def __init__(
        self,
        requests: list[MiniRequest],
        *,
        num_blocks: int,
        block_size: int = 4,
        max_num_batched_tokens: int = 8,
        max_num_seqs: int = 4,
        max_model_len: int = 32,
    ) -> None:
        self.kv = KVBlockPool(num_blocks, block_size)
        if max_num_batched_tokens < max_num_seqs:
            raise ValueError(
                f"max_num_batched_tokens ({max_num_batched_tokens}) must be "
                f"greater than or equal to max_num_seqs ({max_num_seqs})"
            )
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.max_model_len = max_model_len

        self.waiting: deque[MiniRequest] = deque(requests)
        self.running: list[MiniRequest] = []
        self.requests: dict[str, MiniRequest] = {
            r.request_id: r for r in requests
        }
        self.finished_req_ids: set[str] = set()
        self.reset_preempted_req_ids: set[str] = set()
        self._num_preempted_reqs = 0  # scheduler.py:281；make_stats 里清空
        self.current_step = 0

    def _preempt_request(self, request: MiniRequest) -> None:
        """对应 scheduler.py:1877-1923 的 FCFS 路径（无 KV connector/encoder）。"""
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        # scheduler.py:1895：_free_request_blocks -> kv_cache_manager.free(request)
        self.kv.free(request)
        # 被抢占前已经算过的 token 全部作废；但不是所有都立刻重算，
        # 因此分开记录「浪费了多少」与「恢复时要重算多少」。
        request.lost_computed_tokens += request.num_computed_tokens
        request.recompute_tokens += request.num_tokens
        request.status = RequestStatus.PREEMPTED  # scheduler.py:1899
        request.num_computed_tokens = 0  # scheduler.py:1900
        request.num_preemptions += 1  # scheduler.py:1916
        self._num_preempted_reqs += 1  # scheduler.py:1918
        # scheduler.py:1922：放回 waiting 队首（FCFS 的 prepend_request）
        self.waiting.appendleft(request)
        self.reset_preempted_req_ids.add(request.request_id)

    def schedule(self) -> SchedulerOutput:
        self.current_step += 1
        scheduled_new_reqs: list[MiniRequest] = []
        scheduled_running_reqs: list[MiniRequest] = []
        preempted_reqs: list[MiniRequest] = []
        num_scheduled_tokens: dict[str, int] = {}

        token_budget = self.max_num_batched_tokens
        input_budget = self.max_num_batched_tokens

        # ===== 第一段：running 循环，allocate_slots 失败时抢占（scheduler.py:813-1028） =====
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            if input_budget <= 0:
                break
            num_new_tokens = request.gap
            num_new_tokens = min(num_new_tokens, token_budget, input_budget)
            num_new_tokens = min(
                num_new_tokens,
                self.max_model_len - request.num_computed_tokens - 1,
            )
            if num_new_tokens <= 0:
                req_index += 1
                continue

            # scheduler.py:918-1001：分配失败就循环抢占 victim，再重试
            while True:
                new_blocks = self.kv.allocate_slots(request, num_new_tokens)
                if new_blocks is not None:
                    break
                # FCFS: victim = self.running[-1]（scheduler.py:944）
                # PRIORITY: max(key=(priority, arrival_time))（scheduler.py:939-942）
                victim = self.running[-1]
                victim_index = len(self.running) - 1
                self.running.pop(victim_index)  # 方法外弹出（docstring 1882）
                if victim_index < req_index:
                    req_index -= 1
                self._preempt_request(victim)
                preempted_reqs.append(victim)
                if victim is request:
                    # scheduler.py:999-1001：把自己抢占了，本步无法调度它
                    break

            if new_blocks is None:
                # 当前请求无法调度；FCFS 下只有自抢占会走到这里
                break

            scheduled_running_reqs.append(request)
            num_scheduled_tokens[request.request_id] = num_new_tokens
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens
            req_index += 1

        # ===== 第二段：waiting 循环，只有本步没发生抢占才准入（scheduler.py:1073） =====
        if not preempted_reqs:
            while (
                self.waiting
                and token_budget > 0
                and len(self.running) < self.max_num_seqs
            ):
                request = self.waiting[0]
                if request.status not in (
                    RequestStatus.WAITING,
                    RequestStatus.PREEMPTED,
                ):
                    raise RuntimeError(
                        f"Invalid request status: {request.status.name}"
                    )
                # scheduler.py:1380：num_tokens 含已生成输出，恢复时一起重算
                num_new_tokens = min(
                    request.num_tokens - request.num_computed_tokens,
                    token_budget,
                    input_budget,
                )
                if num_new_tokens <= 0:
                    break
                # scheduler.py:1521-1547：waiting 分配失败直接 break，不抢占 running
                new_blocks = self.kv.allocate_slots(request, num_new_tokens)
                if new_blocks is None:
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
        if total > self.max_num_batched_tokens:
            raise AssertionError(
                f"total_num_scheduled_tokens={total} > "
                f"max_num_batched_tokens={self.max_num_batched_tokens}"
            )

        output = SchedulerOutput(
            scheduled_new_reqs=[r.request_id for r in scheduled_new_reqs],
            scheduled_cached_reqs=[r.request_id for r in scheduled_running_reqs],
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total,
            preempted_req_ids=set(self.reset_preempted_req_ids),
            finished_req_ids=set(self.finished_req_ids),
        )
        self._update_after_schedule(output)
        return output

    def _update_after_schedule(self, output: SchedulerOutput) -> None:
        # 对应 scheduler.py:1925-1962
        for req_id, num_scheduled in output.num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled
            request.total_scheduled_tokens += num_scheduled
            request.is_prefill_chunk = (
                request.num_computed_tokens < request.num_tokens
            )
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()

    def update_from_output(
        self, output: SchedulerOutput
    ) -> tuple[dict[str, int], list[str], list[str]]:
        # 对应 scheduler.py:2397 的主循环与结束清理
        sampled: dict[str, int] = {}
        finished: list[str] = []
        freed: list[str] = []
        for req_id in output.num_scheduled_tokens:
            request = self.requests[req_id]
            if request.num_computed_tokens < request.num_tokens:
                continue  # prefill chunk，不采样
            token_id = 2000 + request.index * 100 + len(request.output_tokens)
            request.append_output_token(token_id)
            sampled[req_id] = token_id
            # 对应 vllm/v1/core/sched/utils.py:114-119 的 check_stop
            if (
                request.num_tokens >= self.max_model_len
                or len(request.output_tokens) >= request.max_tokens
            ):
                request.status = RequestStatus.FINISHED_LENGTH_CAPPED
                request.finish_step = self.current_step
                finished.append(req_id)
        for req_id in finished:
            request = self.requests[req_id]
            self.running.remove(request)
            self._free_request(request)
            freed.append(req_id)
        return sampled, finished, freed

    def _free_request(self, request: MiniRequest) -> None:
        # 对应 scheduler.py:3312-3352：free blocks、登记 finished_req_ids、删 entries
        self.kv.free(request)
        self.finished_req_ids.add(request.request_id)
        self.requests.pop(request.request_id, None)

    @property
    def num_preempted_reqs(self) -> int:
        return self._num_preempted_reqs

    def has_requests(self) -> bool:
        return bool(self.waiting or self.running)


def run_scenario(
    *,
    num_blocks: int,
    block_size: int = 4,
    max_num_batched_tokens: int = 8,
    max_num_seqs: int = 4,
    max_model_len: int = 32,
    verbose: bool = False,
) -> tuple[list[MiniRequest], dict[str, int | float]]:
    requests = [
        MiniRequest(0, "A", prompt_len=8, max_tokens=6),
        MiniRequest(1, "B", prompt_len=8, max_tokens=6),
        MiniRequest(2, "C", prompt_len=6, max_tokens=4),
    ]
    scheduler = PreemptingScheduler(
        requests,
        num_blocks=num_blocks,
        block_size=block_size,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
    )
    step = 0
    while scheduler.has_requests():
        step += 1
        if step > 100:
            raise RuntimeError(
                "模拟超过 100 步：可能是 KV 池连单个请求的 prompt 都放不下"
            )
        output = scheduler.schedule()
        if verbose:
            states = ", ".join(
                f"{rid}:{scheduler.requests[rid].num_computed_tokens}/"
                f"{scheduler.requests[rid].num_tokens}"
                + ("(chunk)" if scheduler.requests[rid].is_prefill_chunk else "")
                for rid in output.num_scheduled_tokens
            )
            print(
                f"  step {step}: new={output.scheduled_new_reqs} "
                f"cached={output.scheduled_cached_reqs} "
                f"num_scheduled={output.num_scheduled_tokens} "
                f"total={output.total_num_scheduled_tokens}/{max_num_batched_tokens} "
                f"blocks={scheduler.kv.used_blocks}/{num_blocks} "
                f"preempted={sorted(output.preempted_req_ids)}"
            )
            print(f"    after_schedule: {states}")
        sampled, finished, freed = scheduler.update_from_output(output)
        if verbose:
            print(
                f"    update_from_output: sampled={sampled} finished={finished} "
                f"freed={freed} waiting={[r.request_id for r in scheduler.waiting]} "
                f"running={[r.request_id for r in scheduler.running]}"
            )

    useful_tokens = sum(r.prompt_len + r.max_tokens - 1 for r in requests)
    scheduled_tokens = sum(r.total_scheduled_tokens for r in requests)
    summary = {
        "steps": step,
        "preemptions": scheduler.num_preempted_reqs,
        "c_preemptions": requests[2].num_preemptions,
        "c_lost": requests[2].lost_computed_tokens,
        "c_recompute": requests[2].recompute_tokens,
        "useful_tokens": useful_tokens,
        "scheduled_tokens": scheduled_tokens,
        "recompute_waste": scheduled_tokens - useful_tokens,
        "finish_steps": {r.request_id: r.finish_step for r in requests},
        "finish_tokens": {
            r.request_id: len(r.output_tokens) for r in requests
        },
    }
    return requests, summary


def main() -> None:
    print("=== 正常路径：num_blocks=8, block_size=4, token budget=8 ===")
    requests, summary = run_scenario(num_blocks=8, verbose=True)
    print("最终状态:")
    for r in requests:
        print(
            f"  {r.request_id}: prompt={r.prompt_len} outputs={r.output_tokens} "
            f"status={r.status.name} preemptions={r.num_preemptions} "
            f"lost_computed={r.lost_computed_tokens} "
            f"recompute_tokens={r.recompute_tokens} "
            f"scheduled_tokens={r.total_scheduled_tokens} "
            f"finish_step={r.finish_step}"
        )
    print(
        f"汇总: steps={summary['steps']}, preemptions={summary['preemptions']}, "
        f"useful_tokens={summary['useful_tokens']}, "
        f"scheduled_tokens={summary['scheduled_tokens']}, "
        f"recompute_waste={summary['recompute_waste']} "
        f"({summary['recompute_waste'] / summary['useful_tokens'] * 100:.1f}% 额外计算)"
    )
    print(
        "  useful token 推导: A(8+6-1) + B(8+6-1) + C(6+4-1) = "
        f"{summary['useful_tokens']}"
    )

    print("\n=== 对比：改变 KV 池大小 / token budget（同一组 3 个请求）===")
    print("  blocks | budget | steps | preemptions | C finish | scheduled | waste")
    for blocks in (6, 8, 10, 12):
        _, s = run_scenario(num_blocks=blocks)
        print(
            f"  {blocks:>6} | {8:>6} | {s['steps']:>5} | {s['preemptions']:>11} | "
            f"{s['finish_steps']['C']:>8} | {s['scheduled_tokens']:>9} | "
            f"{s['recompute_waste']:>5}"
        )
    for budget in (4, 6):
        _, s = run_scenario(num_blocks=8, max_num_batched_tokens=budget)
        print(
            f"  {8:>6} | {budget:>6} | {s['steps']:>5} | {s['preemptions']:>11} | "
            f"{s['finish_steps']['C']:>8} | {s['scheduled_tokens']:>9} | "
            f"{s['recompute_waste']:>5}"
        )

    print("\n=== 失败案例 1：num_gpu_blocks=0，触发初始化断言 ===")
    try:
        run_scenario(num_blocks=0)
    except AssertionError as exc:
        print(f"  {type(exc).__name__}: {exc}")

    print("\n=== 失败案例 2：V1 没有 V0 的 swap_out / swap_in 路径 ===")
    try:
        scheduler = PreemptingScheduler(
            [MiniRequest(0, "X", prompt_len=4, max_tokens=2)],
            num_blocks=4, max_num_seqs=1,
        )
        scheduler.swap_out(scheduler.waiting[0])  # type: ignore[attr-defined]
    except AttributeError as exc:
        print(f"  {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
