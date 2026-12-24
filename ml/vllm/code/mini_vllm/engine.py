"""端到端 mini-VLLM：调度 → 分页前向 → 贪心采样 → 流式事件。"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterator, Sequence
import torch
from .attention import PagedKVCache
from .model_runner import MiniGPT, MiniGPTConfig, MiniModelRunner
from .scheduler import MiniScheduler, RequestStatus, SchedulerOutput

@dataclass(frozen=True)
class TokenEvent:
    request_id: str
    token_id: int
    token_index: int
    step: int
    finished: bool
    finish_reason: str | None

@dataclass(frozen=True)
class GenerationResult:
    request_id: str
    token_ids: tuple[int, ...]
    finish_reason: str
    preemptions: int
    prefix_cached_tokens: int
    finish_step: int | None

@dataclass
class EngineStats:
    steps: int = 0
    total_preemptions: int = 0
    prefix_hit_tokens: int = 0
    scheduled_tokens: int = 0
    max_batch_size: int = 0

@dataclass(frozen=True)
class StepResult:
    step: int
    scheduler_output: SchedulerOutput
    events: tuple[TokenEvent, ...]
    slot_mappings: dict[str, list[int]]
    preempted_req_ids: tuple[str, ...]

class MiniVLLMEngine:
    """可复用的迷你 V1 引擎：批量、前缀共享、抢占与生成器流式输出。"""
    def __init__(
        self, model: MiniGPT | None = None, *, cfg: MiniGPTConfig | None = None,
        seed: int = 7, num_blocks: int = 16, block_size: int = 4,
        max_num_batched_tokens: int = 8, max_num_seqs: int = 4,
        enable_chunked_prefill: bool = True, enable_prefix_cache: bool = True,
        max_model_len: int | None = None,
    ) -> None:
        if model is not None and cfg is not None:
            raise ValueError("pass either model or cfg, not both")
        self.model = model if model is not None else MiniGPT(cfg, seed=seed)
        self.config, self.block_size = self.model.config, block_size
        self.max_model_len = min(
            max_model_len or self.config.max_position_embeddings,
            self.config.max_position_embeddings,
        )
        self.scheduler = MiniScheduler(
            max_num_batched_tokens=max_num_batched_tokens, max_num_seqs=max_num_seqs,
            block_size=block_size, num_blocks=num_blocks,
            enable_chunked_prefill=enable_chunked_prefill,
            enable_prefix_cache=enable_prefix_cache,
        )
        self.kv_cache = PagedKVCache(
            self.config.n_layers, num_blocks, block_size,
            self.config.n_kv_heads, self.config.head_dim,
        )
        self.runner = MiniModelRunner(self.model, self.kv_cache, block_size)
        self.stats = EngineStats()
    def add_request(
        self, request_id: str, prompt_token_ids: Sequence[int], max_tokens: int
    ) -> None:
        prompt = tuple(prompt_token_ids)
        if not prompt:
            raise ValueError("prompt_token_ids must be non-empty")
        if any(not isinstance(t, int) or isinstance(t, bool) for t in prompt):
            raise TypeError("prompt token ids must be integers")
        if any(t < 0 or t >= self.config.vocab_size for t in prompt):
            raise ValueError(f"prompt token id outside vocab_size={self.config.vocab_size}")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
            raise TypeError("max_tokens must be int")
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        if len(prompt) + max_tokens - 1 > self.max_model_len:
            raise ValueError("prompt + max_tokens exceeds max_model_len")
        self.scheduler.add_request(request_id, prompt, max_tokens)
    def _validate_writable(self, output: SchedulerOutput) -> None:
        for s in output.scheduled:
            req = self.scheduler.requests[s.request_id]
            first = s.num_computed_before // self.block_size
            last = (s.num_computed_before + s.num_scheduled_tokens - 1) // self.block_size
            self.scheduler.block_manager.assert_writable(req.block_table[first : last + 1])
    def step(self) -> StepResult:
        if not self.scheduler.has_unfinished_requests:
            raise RuntimeError("step() called with no unfinished requests")
        sched_out = self.scheduler.schedule()
        self._validate_writable(sched_out)
        runner_out = self.runner.execute(sched_out, self.scheduler.requests)
        for s in sched_out.scheduled:
            req = self.scheduler.requests[s.request_id]
            self.scheduler.block_manager.cache_full_blocks(
                req.block_table, req.all_token_ids, req.num_computed_tokens
            )
        sampled = {
            req_id: int(torch.argmax(logits).item())
            for req_id, logits in runner_out.logits.items()
        }
        update = self.scheduler.update_from_output(sched_out, sampled)
        events: list[TokenEvent] = []
        for req_id, token in update.sampled_tokens.items():
            req = self.scheduler.requests[req_id]
            events.append(TokenEvent(
                req_id, token, len(req.output_token_ids) - 1, sched_out.step,
                req.status == RequestStatus.FINISHED_LENGTH_CAPPED, req.finish_reason,
            ))
        self.stats.steps += 1
        self.stats.total_preemptions = self.scheduler.total_preemptions
        self.stats.prefix_hit_tokens = sum(
            r.prefix_cached_tokens for r in self.scheduler.requests.values()
        )
        self.stats.scheduled_tokens += sched_out.total_scheduled_tokens
        self.stats.max_batch_size = max(self.stats.max_batch_size, len(sched_out.scheduled))
        return StepResult(
            sched_out.step, sched_out, tuple(events), runner_out.slot_mappings,
            sched_out.preempted_req_ids,
        )
    def generate(self) -> Iterator[TokenEvent]:
        """生成器流式输出：每采样一个 token 立即 yield。"""
        while self.scheduler.has_unfinished_requests:
            yield from self.step().events
    def run(self) -> dict[str, GenerationResult]:
        for _ in self.generate():
            pass
        return {
            req_id: GenerationResult(
                req_id, tuple(req.output_token_ids), req.finish_reason or "length",
                req.num_preemptions, req.prefix_cached_tokens, req.finish_step,
            )
            for req_id, req in self.scheduler.requests.items()
            if req.status == RequestStatus.FINISHED_LENGTH_CAPPED
        }
