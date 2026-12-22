"""Ch 28 — 手写 causal attention 的 KV cache：prefill 与逐 token decode。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/28_03_kv_cache.py
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class TinyCausalAttention(nn.Module):
    def __init__(self, d_model: int = 16, n_heads: int = 2) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        causal: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, seqlen, d_model = x.shape
        heads, d_head = self.n_heads, self.d_head
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch, seqlen, heads, d_head).transpose(1, 2)
        k = k.view(batch, seqlen, heads, d_head).transpose(1, 2)
        v = v.view(batch, seqlen, heads, d_head).transpose(1, 2)

        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_head)
        if cache is None and causal:
            mask = torch.triu(torch.ones(seqlen, seqlen, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        attn = scores.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(batch, seqlen, d_model)
        return self.proj(out), (k, v)


def main() -> None:
    torch.manual_seed(0)
    model = TinyCausalAttention().eval()
    x = torch.randn(1, 6, 16)

    with torch.inference_mode():
        full, _ = model(x)

        prefill, cache = model(x[:, :4])
        print("prefill out:", tuple(prefill.shape), "cache K/V:", tuple(cache[0].shape), tuple(cache[1].shape))
        cache_bytes = sum(t.numel() * t.element_size() for t in cache)
        print("cache bytes (fp32):", cache_bytes)

        outs = [prefill]
        current = cache
        for pos in (4, 5):
            step_out, current = model(x[:, pos : pos + 1], cache=current)
            print(
                f"decode pos={pos}: out={tuple(step_out.shape)} "
                f"cache K={tuple(current[0].shape)} V={tuple(current[1].shape)}"
            )
            outs.append(step_out)

        cached = torch.cat(outs, dim=1)
        print("cached out:", tuple(cached.shape))
        print("max abs diff vs full:", (cached - full).abs().max().item())
        torch.testing.assert_close(cached, full, rtol=1e-4, atol=1e-5)
        print("assert_close passed")

        leaky, _ = model(x[:, :4], causal=False)
        print("no-causal prefill diff at pos 0:", (leaky[:, 0] - prefill[:, 0]).abs().max().item())


if __name__ == "__main__":
    main()
