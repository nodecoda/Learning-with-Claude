"""小 GPT、分页 forward 与朴素无 KV cache 的贪心基线。"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import PagedKVCache, build_slot_mapping, causal_attention, cdiv
from .scheduler import Request, SchedulerOutput

@dataclass(frozen=True)
class MiniGPTConfig:
    vocab_size: int = 97
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 128
    max_position_embeddings: int = 256
    def __post_init__(self) -> None:
        vals = (self.vocab_size, self.d_model, self.n_layers, self.n_heads,
                self.n_kv_heads, self.d_ff, self.max_position_embeddings)
        if min(vals) <= 0:
            raise ValueError("MiniGPTConfig fields must be positive")
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("d_model % n_heads and n_heads % n_kv_heads must be 0")
    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

class MiniBlock(nn.Module):
    def __init__(self, cfg: MiniGPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        hd = cfg.head_dim
        self.norm1, self.norm2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * hd, cfg.d_model, bias=False)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
    def _split(self, x: torch.Tensor, heads: int) -> torch.Tensor:
        return x.view(x.shape[0], heads, self.cfg.head_dim)
    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm2(x))))
    def forward_full(self, x: torch.Tensor, positions: Sequence[int]) -> torch.Tensor:
        h = self.norm1(x)
        q = self._split(self.q_proj(h), self.cfg.n_heads)
        k = self._split(self.k_proj(h), self.cfg.n_kv_heads)
        v = self._split(self.v_proj(h), self.cfg.n_kv_heads)
        attn = causal_attention(q, k, v, positions)
        x = x + self.o_proj(attn.reshape(x.shape[0], -1))
        return x + self._mlp(x)
    def forward_paged(
        self, layer: int, x: torch.Tensor, positions: Sequence[int],
        slot_mapping: Sequence[int], block_table: Sequence[int],
        kv_cache: PagedKVCache, seq_len: int,
    ) -> torch.Tensor:
        h = self.norm1(x)
        q = self._split(self.q_proj(h), self.cfg.n_heads)
        k_new = self._split(self.k_proj(h), self.cfg.n_kv_heads)
        v_new = self._split(self.v_proj(h), self.cfg.n_kv_heads)
        kv_cache.write_layer(layer, slot_mapping, k_new, v_new)
        k_all, v_all = kv_cache.gather_layer(layer, block_table, seq_len)
        attn = causal_attention(q, k_all, v_all, positions)
        x = x + self.o_proj(attn.reshape(x.shape[0], -1))
        return x + self._mlp(x)

class MiniGPT(nn.Module):
    """固定 seed 随机初始化的 2 层 GQA 小 GPT；float32 CPU 上毫秒级前向。"""
    def __init__(self, config: MiniGPTConfig | None = None, *, seed: int = 7) -> None:
        super().__init__()
        self.config = config or MiniGPTConfig()
        cfg = self.config
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_position_embeddings, cfg.d_model)
        self.blocks = nn.ModuleList([MiniBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                self.apply(self._init_weights)
        self.requires_grad_(False)
        self.eval()
    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    def _check_ids(self, token_ids: Sequence[int]) -> None:
        if not token_ids or min(token_ids) < 0 or max(token_ids) >= self.config.vocab_size:
            raise ValueError("token_ids empty or outside vocab_size")
    def forward_full(self, token_ids: Sequence[int]) -> torch.Tensor:
        """朴素路径：无 KV cache，一次算完整序列，返回 [T, vocab]。"""
        self._check_ids(token_ids)
        if len(token_ids) > self.config.max_position_embeddings:
            raise ValueError("sequence exceeds max_position_embeddings")
        positions = list(range(len(token_ids)))
        x = self.token_emb(torch.tensor(list(token_ids))) + self.pos_emb(
            torch.tensor(positions)
        )
        for block in self.blocks:
            x = block.forward_full(x, positions)
        return self.lm_head(self.norm(x))
    def forward_paged(
        self, token_ids: Sequence[int], positions: Sequence[int],
        slot_mapping: Sequence[int], block_table: Sequence[int],
        kv_cache: PagedKVCache, seq_len: int, *, return_logits: bool = True,
    ) -> torch.Tensor | None:
        """分页路径：写当前 chunk 的 K/V，再按 block table gather 历史 K/V。"""
        self._check_ids(token_ids)
        if not (len(token_ids) == len(positions) == len(slot_mapping)):
            raise ValueError("token_ids/positions/slot_mapping lengths differ")
        if list(positions) != list(range(positions[0], positions[0] + len(positions))):
            raise ValueError("positions must be contiguous")
        if positions[-1] + 1 != seq_len or seq_len > self.config.max_position_embeddings:
            raise ValueError("invalid seq_len for positions")
        x = self.token_emb(torch.tensor(list(token_ids))) + self.pos_emb(
            torch.tensor(list(positions))
        )
        for layer, block in enumerate(self.blocks):
            x = block.forward_paged(
                layer, x, positions, slot_mapping, block_table, kv_cache, seq_len
            )
        return self.lm_head(self.norm(x[-1:]))[0] if return_logits else None

@dataclass(frozen=True)
class ForwardSpec:
    request_id: str
    input_ids: tuple[int, ...]
    positions: tuple[int, ...]
    slot_mapping: tuple[int, ...]
    block_table: tuple[int, ...]
    seq_len: int
    need_logits: bool

@dataclass(frozen=True)
class ModelRunnerOutput:
    logits: dict[str, torch.Tensor]
    slot_mappings: dict[str, list[int]]

class MiniModelRunner:
    """把 SchedulerOutput 翻译成 input_ids/positions/block_table/slot_mapping 并执行。"""
    def __init__(self, model: MiniGPT, kv_cache: PagedKVCache, block_size: int) -> None:
        cfg = model.config
        cache_cfg = (kv_cache.num_layers, kv_cache.block_size,
                     kv_cache.num_kv_heads, kv_cache.head_dim)
        if block_size <= 0 or cache_cfg != (
            cfg.n_layers, block_size, cfg.n_kv_heads, cfg.head_dim
        ):
            raise ValueError("kv_cache does not match model config or block_size")
        self.model, self.kv_cache, self.block_size = model, kv_cache, block_size
    def build_forward_specs(
        self, scheduler_output: SchedulerOutput, requests: Mapping[str, Request]
    ) -> tuple[ForwardSpec, ...]:
        specs: list[ForwardSpec] = []
        for s in scheduler_output.scheduled:
            req = requests[s.request_id]
            start, end = s.num_computed_before, s.num_computed_before + s.num_scheduled_tokens
            if req.num_computed_tokens != end or end > req.num_tokens:
                raise RuntimeError(f"request {req.request_id} computed/accounting mismatch")
            positions = tuple(range(start, end))
            block_table = tuple(req.block_table[: cdiv(end, self.block_size)])
            slot_mapping = tuple(build_slot_mapping(
                positions, block_table, self.block_size, self.kv_cache.num_blocks
            ))
            specs.append(ForwardSpec(
                req.request_id, req.all_token_ids[start:end], positions, slot_mapping,
                block_table, end, end == req.num_tokens,
            ))
        return tuple(specs)
    def execute(
        self, scheduler_output: SchedulerOutput, requests: Mapping[str, Request]
    ) -> ModelRunnerOutput:
        specs = self.build_forward_specs(scheduler_output, requests)
        logits, slot_mappings = {}, {}
        with torch.inference_mode():
            for spec in specs:
                out = self.model.forward_paged(
                    spec.input_ids, spec.positions, spec.slot_mapping,
                    spec.block_table, self.kv_cache, spec.seq_len,
                    return_logits=spec.need_logits,
                )
                if spec.need_logits:
                    if out is None:
                        raise RuntimeError(f"missing logits for {spec.request_id}")
                    logits[spec.request_id] = out
                slot_mappings[spec.request_id] = list(spec.slot_mapping)
        return ModelRunnerOutput(logits, slot_mappings)

def naive_greedy(model: MiniGPT, prompt_token_ids: Sequence[int], max_tokens: int) -> list[int]:
    """无 KV cache、无分页：每步重算整段序列并取 argmax。"""
    if not prompt_token_ids or max_tokens <= 0:
        raise ValueError("prompt must be non-empty and max_tokens positive")
    seq, generated = list(prompt_token_ids), []
    with torch.inference_mode():
        for _ in range(max_tokens):
            next_token = int(torch.argmax(model.forward_full(seq)[-1]).item())
            generated.append(next_token)
            seq.append(next_token)
    return generated
