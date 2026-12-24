"""MiniScheduler：running/waiting 两段扫描、token budget、chunked prefill 与 recompute 抢占。"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Sequence
from .attention import cdiv
from .block_manager import BlockManager

class RequestStatus(IntEnum):
    WAITING = 1
    RUNNING = 5
    PREEMPTED = 6
    FINISHED_LENGTH_CAPPED = 8
    @staticmethod
    def is_finished(status: "RequestStatus") -> bool:
        return status > RequestStatus.PREEMPTED

@dataclass(eq=False)
class Request:
    request_id: str
    prompt_token_ids: tuple[int, ...]
    max_tokens: int
    status: RequestStatus = RequestStatus.WAITING
    num_computed_tokens: int = 0
    output_token_ids: list[int] = field(default_factory=list)
    block_table: list[int] = field(default_factory=list)
    num_preemptions: int = 0
    prefix_cached_tokens: int = 0
    finish_reason: str | None = None
    finish_step: int | None = None
    @property
    def all_token_ids(self) -> tuple[int, ...]:
        return self.prompt_token_ids + tuple(self.output_token_ids)
    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)
    @property
    def gap(self) -> int:
        return self.num_tokens - self.num_computed_tokens

@dataclass(frozen=True)
class ScheduledRequest:
    request_id: str
    num_scheduled_tokens: int
    num_computed_before: int
    is_new: bool

@dataclass(frozen=True)
class SchedulerOutput:
    step: int
    scheduled: tuple[ScheduledRequest, ...]
    preempted_req_ids: tuple[str, ...]
    total_scheduled_tokens: int
    token_budget_remaining: int
    num_running: int
    num_waiting: int
    num_free_blocks: int

@dataclass(frozen=True)
class UpdateResult:
    sampled_tokens: dict[str, int]
    finished_req_ids: tuple[str, ...]

class MiniScheduler:
    """教学版 V1 FCFS 调度器：先 running，未发生抢占时再 waiting。"""
    def __init__(
        self, *, max_num_batched_tokens: int = 8, max_num_seqs: int = 4,
        block_size: int = 4, num_blocks: int = 16,
        enable_chunked_prefill: bool = True, enable_prefix_cache: bool = True,
    ) -> None:
        if max_num_batched_tokens <= 0 or max_num_seqs <= 0:
            raise ValueError("token budget and max_num_seqs must be positive")
        if max_num_batched_tokens < max_num_seqs:
            raise ValueError("max_num_batched_tokens must be >= max_num_seqs")
        self.max_num_batched_tokens, self.max_num_seqs = max_num_batched_tokens, max_num_seqs
        self.block_size, self.enable_chunked_prefill = block_size, enable_chunked_prefill
        self.block_manager = BlockManager(num_blocks, block_size, enable_prefix_cache)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.requests: dict[str, Request] = {}
        self.step = self.total_preemptions = 0
    @property
    def has_unfinished_requests(self) -> bool:
        return bool(self.running or self.waiting)
    def add_request(
        self, request_id: str, prompt_token_ids: Sequence[int], max_tokens: int
    ) -> Request:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
        if request_id in self.requests:
            raise ValueError(f"duplicate request_id: {request_id}")
        prompt = tuple(prompt_token_ids)
        if not prompt:
            raise ValueError("prompt_token_ids must be non-empty")
        if any(not isinstance(t, int) or isinstance(t, bool) for t in prompt):
            raise TypeError("prompt token ids must be integers")
        if any(t < 0 for t in prompt):
            raise ValueError("prompt token ids must be non-negative")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
            raise TypeError("max_tokens must be int")
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        req = Request(request_id, prompt, max_tokens)
        self.requests[request_id] = req
        self.waiting.append(req)
        return req
    def _release_blocks(self, req: Request) -> None:
        if req.block_table:
            self.block_manager.free(req.block_table)
            req.block_table.clear()
    def _finish(self, req: Request) -> None:
        self._release_blocks(req)
        if req in self.running:
            self.running.remove(req)
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
        req.finish_reason, req.finish_step = "length", self.step
    def _preempt_request(self, req: Request) -> None:
        self._release_blocks(req)
        req.num_computed_tokens = 0
        req.status = RequestStatus.PREEMPTED
        req.num_preemptions += 1
        self.total_preemptions += 1
        self.waiting.appendleft(req)
    def _allocate_for(self, req: Request, target_total: int) -> list[int] | None:
        extra = cdiv(target_total, self.block_size) - len(req.block_table)
        if extra < 0:
            raise RuntimeError("block table shrank unexpectedly")
        if extra == 0:
            return []
        blocks = self.block_manager.allocate(extra)
        if blocks is not None:
            req.block_table.extend(blocks)
        return blocks
    def schedule(self) -> SchedulerOutput:
        if not self.has_unfinished_requests:
            raise RuntimeError("schedule() called with no unfinished requests")
        self.step += 1
        token_budget = self.max_num_batched_tokens
        scheduled: list[ScheduledRequest] = []
        preempted: list[str] = []
        # 第一段：running。FCFS 的 victim=running[-1] 在游标之后或就是当前请求，
        # 不会抢占本步已发出的调度；分配失败时释放 victim、放入 waiting 队首再重试。
        i = 0
        while i < len(self.running) and token_budget > 0:
            req = self.running[i]
            if req.status != RequestStatus.RUNNING or req.gap < 0:
                raise RuntimeError(f"bad running request {req.request_id}")
            if req.gap == 0:
                i += 1
                continue
            n = min(req.gap, token_budget)
            self_preempted = False
            while self._allocate_for(req, req.num_computed_tokens + n) is None:
                victim = self.running.pop()
                self._preempt_request(victim)
                preempted.append(victim.request_id)
                if victim is req:
                    self_preempted = True
                    break
            if self_preempted:
                continue
            scheduled.append(ScheduledRequest(req.request_id, n, req.num_computed_tokens, False))
            token_budget -= n
            i += 1
        # 第二段：本步有抢占则跳过 waiting；waiting 分配失败不抢占 running。
        if not preempted:
            while self.waiting and token_budget > 0 and len(self.running) < self.max_num_seqs:
                req = self.waiting[0]
                if req.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                    raise RuntimeError(f"bad waiting request {req.request_id}")
                old_hit = req.prefix_cached_tokens
                if not req.block_table and req.num_computed_tokens == 0:
                    cand_blocks, cand_tokens = self.block_manager.find_prefix(req.all_token_ids)
                else:
                    cand_blocks, cand_tokens = [], req.num_computed_tokens
                projected = cand_tokens if not req.block_table else req.num_computed_tokens
                gap = req.num_tokens - projected
                if gap <= 0:
                    raise RuntimeError(f"waiting request {req.request_id} has gap <= 0")
                if not self.enable_chunked_prefill and gap > token_budget:
                    break
                n = min(gap, token_budget)
                acquired: list[int] = []
                if not req.block_table and cand_blocks:
                    self.block_manager.acquire_prefix_blocks(cand_blocks)
                    acquired, req.block_table = list(cand_blocks), list(cand_blocks)
                    req.num_computed_tokens = cand_tokens
                    req.prefix_cached_tokens += cand_tokens
                if self._allocate_for(req, req.num_computed_tokens + n) is None:
                    if acquired:
                        self.block_manager.free(acquired)
                        req.block_table.clear()
                        req.num_computed_tokens, req.prefix_cached_tokens = 0, old_hit
                    break
                self.waiting.popleft()
                req.status = RequestStatus.RUNNING
                self.running.append(req)
                scheduled.append(ScheduledRequest(req.request_id, n, req.num_computed_tokens, True))
                token_budget -= n
        total = sum(s.num_scheduled_tokens for s in scheduled)
        if total > self.max_num_batched_tokens:
            raise AssertionError(f"scheduled {total} tokens > budget")
        output = SchedulerOutput(
            self.step, tuple(scheduled), tuple(preempted), total, token_budget,
            len(self.running), len(self.waiting), self.block_manager.num_free,
        )
        for s in output.scheduled:
            self.requests[s.request_id].num_computed_tokens += s.num_scheduled_tokens
        return output
    def update_from_output(
        self, output: SchedulerOutput, sampled_tokens: dict[str, int]
    ) -> UpdateResult:
        sampled: dict[str, int] = {}
        finished: list[str] = []
        for s in output.scheduled:
            req = self.requests[s.request_id]
            if req.status != RequestStatus.RUNNING:
                raise RuntimeError(f"request {req.request_id} is not RUNNING")
            reached_end = req.num_computed_tokens == req.num_tokens
            if s.request_id in sampled_tokens:
                if not reached_end:
                    raise ValueError(f"unexpected sampled token for {s.request_id}")
                token = sampled_tokens[s.request_id]
                if not isinstance(token, int) or isinstance(token, bool):
                    raise TypeError("sampled token must be int")
                req.output_token_ids.append(token)
                sampled[s.request_id] = token
                if len(req.output_token_ids) >= req.max_tokens:
                    self._finish(req)
                    finished.append(s.request_id)
            elif reached_end:
                raise KeyError(f"missing sampled token for {s.request_id}")
        return UpdateResult(sampled, tuple(finished))
