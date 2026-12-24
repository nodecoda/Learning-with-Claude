"""Ch 01 最小自回归推理：2 层玩具 Transformer、因果注意力与 KV cache 对照。

运行（从仓库根目录；不启动 vLLM，因此不需要 LD_PRELOAD / TRITON_DEFAULT_BACKEND）：
  .scratch/vllm-env/bin/python ml/vllm/code/01_inference_basics.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class TinyConfig:
    """刻意选小的演示配置，不是任何真实模型的超参。"""

    vocab_size: int = 32
    d_model: int = 16
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 32
    max_len: int = 64
    seed: int = 3


class TinyBlock(nn.Module):
    def __init__(self, cfg: TinyConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")
        self.cfg = cfg
        self.head_dim = cfg.d_model // cfg.n_heads
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [T, d_model] -> [n_heads, T, head_dim]
        t = x.shape[0]
        return x.view(t, self.cfg.n_heads, self.head_dim).transpose(0, 1)

    def forward(
        self,
        x: torch.Tensor,
        kv_layer: dict[str, torch.Tensor] | None,
        positions: torch.Tensor,
        use_causal: bool = True,
    ) -> torch.Tensor:
        t_new = x.shape[0]
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q, k, v = (self._split_heads(z) for z in (q, k, v))

        if kv_layer is not None:
            if "k" in kv_layer:
                k = torch.cat([kv_layer["k"], k], dim=1)
                v = torch.cat([kv_layer["v"], v], dim=1)
            kv_layer["k"] = k
            kv_layer["v"] = v

        total_len = k.shape[1]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if use_causal:
            key_pos = torch.arange(total_len, device=x.device)
            # [T_new, total_len]：只允许 query 看见 key_pos <= query_pos
            mask = key_pos.unsqueeze(0) > positions.unsqueeze(1)
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(weights, v)
        attn_out = attn_out.transpose(0, 1).contiguous().view(t_new, self.cfg.d_model)

        x = x + self.proj(attn_out)
        x = x + self.fc2(F.relu(self.fc1(self.ln2(x))))
        return x


class TinyCausalLM(nn.Module):
    def __init__(self, cfg: TinyConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.layers = nn.ModuleList([TinyBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: list[dict[str, torch.Tensor]] | None = None,
        positions: torch.Tensor | None = None,
        use_causal: bool = True,
    ) -> torch.Tensor:
        if input_ids.ndim != 1:
            raise ValueError("这个玩具模型只接受一维 [T] token id")
        t_new = input_ids.shape[0]
        if positions is None:
            past = 0
            if kv_cache is not None and "k" in kv_cache[0]:
                past = kv_cache[0]["k"].shape[1]
            positions = torch.arange(past, past + t_new, device=input_ids.device)

        x = self.token_emb(input_ids) + self.pos_emb(positions)
        for layer_idx, layer in enumerate(self.layers):
            kv_layer = None if kv_cache is None else kv_cache[layer_idx]
            x = layer(x, kv_layer, positions, use_causal=use_causal)
        return self.lm_head(self.norm(x))


def build_model(cfg: TinyConfig) -> TinyCausalLM:
    torch.manual_seed(cfg.seed)
    model = TinyCausalLM(cfg)
    return model.eval()


def greedy_no_cache(
    model: TinyCausalLM,
    prompt: torch.Tensor,
    n_new: int,
    use_causal: bool = True,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """每步都把当前完整序列重新喂给模型。"""
    ids = prompt.clone()
    token_positions = 0
    last_logits = torch.empty(0)
    with torch.inference_mode():
        for _ in range(n_new):
            logits = model(ids, use_causal=use_causal)
            token_positions += ids.shape[0]
            last_logits = logits[-1]
            next_id = int(logits[-1].argmax())
            ids = torch.cat([ids, torch.tensor([next_id])])
    return ids, token_positions, last_logits


def greedy_with_cache(
    model: TinyCausalLM,
    prompt: torch.Tensor,
    n_new: int,
    use_causal: bool = True,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """prefill 一次，之后每步只喂新 token，并把 K/V 追加到 cache。"""
    ids = prompt.clone()
    cache: list[dict[str, torch.Tensor]] = [{} for _ in range(model.cfg.n_layers)]
    token_positions = 0
    last_logits = torch.empty(0)
    with torch.inference_mode():
        positions = torch.arange(prompt.shape[0])
        logits = model(ids, kv_cache=cache, positions=positions, use_causal=use_causal)
        token_positions += prompt.shape[0]
        last_logits = logits[-1]
        next_id = int(logits[-1].argmax())
        ids = torch.cat([ids, torch.tensor([next_id])])

        for step in range(1, n_new):
            pos = prompt.shape[0] + step - 1
            logits = model(
                torch.tensor([next_id]),
                kv_cache=cache,
                positions=torch.tensor([pos]),
                use_causal=use_causal,
            )
            token_positions += 1
            last_logits = logits[-1]
            next_id = int(logits[-1].argmax())
            ids = torch.cat([ids, torch.tensor([next_id])])
    return ids, token_positions, last_logits


def mask_invariance_demo(model: TinyCausalLM, prompt: torch.Tensor) -> tuple[float, float]:
    mutated = prompt.clone()
    mutated[-1] = (mutated[-1] + 1) % model.cfg.vocab_size
    with torch.inference_mode():
        causal_a = model(prompt, use_causal=True)
        causal_b = model(mutated, use_causal=True)
        leaked_a = model(prompt, use_causal=False)
        leaked_b = model(mutated, use_causal=False)
    diff_causal = (causal_a[0] - causal_b[0]).abs().max().item()
    diff_leaked = (leaked_a[0] - leaked_b[0]).abs().max().item()
    return diff_causal, diff_leaked


def wrong_mask_shape_demo() -> None:
    # 故意写错：T_new=1、总 key 长度=6，却拿 [T_new, T_new] 的 mask 去加
    scores = torch.zeros(2, 1, 6)  # [n_heads, T_new, T_total]
    wrong_mask = torch.zeros(1, 1, 2, dtype=torch.bool)
    try:
        scores.masked_fill(wrong_mask, float("-inf"))
    except RuntimeError as exc:
        print("wrong_mask_shape RuntimeError:", exc)


def inference_mode_demo(model: TinyCausalLM, prompt: torch.Tensor) -> None:
    with torch.enable_grad():
        grad_logits = model(prompt)
    print("grad_enabled logits.requires_grad:", grad_logits.requires_grad)
    with torch.inference_mode():
        infer_logits = model(prompt)
    print("inference_mode logits.requires_grad:", infer_logits.requires_grad)
    try:
        infer_logits.sum().backward()
    except RuntimeError as exc:
        print("inference_mode backward RuntimeError:", exc)


def main() -> None:
    cfg = TinyConfig()
    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print("cfg:", cfg)
    print("parameters:", n_params)
    print("head_dim:", cfg.d_model // cfg.n_heads)

    prompt = torch.tensor([1, 4, 7, 2, 9, 3, 5, 8], dtype=torch.long)
    n_new = 6
    print("prompt_ids:", prompt.tolist())

    with torch.inference_mode():
        cache: list[dict[str, torch.Tensor]] = [{} for _ in range(cfg.n_layers)]
        prefill_logits = model(prompt, kv_cache=cache, positions=torch.arange(prompt.shape[0]))
        first_next = int(prefill_logits[-1].argmax())
        decode_logits = model(
            torch.tensor([first_next]),
            kv_cache=cache,
            positions=torch.tensor([prompt.shape[0]]),
        )
        print("prefill_logits_shape:", tuple(prefill_logits.shape))
        print("decode_logits_shape:", tuple(decode_logits.shape))
        print("layer0_cached_k_shape:", tuple(cache[0]["k"].shape))

    full_ids, full_positions, full_last = greedy_no_cache(model, prompt, n_new)
    cache_ids, cache_positions, cache_last = greedy_with_cache(model, prompt, n_new)
    print("no_cache_ids:", full_ids.tolist())
    print("with_cache_ids:", cache_ids.tolist())
    print("ids_equal:", torch.equal(full_ids, cache_ids))
    print("last_logits_max_abs_diff:", (full_last - cache_last).abs().max().item())
    print("computed_token_positions: no_cache=", full_positions, "with_cache=", cache_positions)
    print("recompute_ratio:", round(full_positions / cache_positions, 3))

    diff_causal, diff_leaked = mask_invariance_demo(model, prompt)
    print("future_token_mutation_logit_diff: causal=", diff_causal, "no_mask=", round(diff_leaked, 6))

    inference_mode_demo(model, prompt)
    wrong_mask_shape_demo()


if __name__ == "__main__":
    main()
