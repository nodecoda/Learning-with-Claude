from __future__ import annotations

import warnings

import torch
import torch.nn.functional as F
from torch import nn


def r1(t: torch.Tensor) -> list[float]:
    return [round(v, 4) for v in t.tolist()]


def r2(t: torch.Tensor) -> list[list[float]]:
    return [[round(v, 4) for v in row] for row in t.tolist()]


def main() -> None:
    x = torch.tensor([-1.0, 0.0, 2.0], requires_grad=True)
    relu_out = F.relu(x)
    print(
        "relu:",
        r1(relu_out),
        "x unchanged:",
        r1(x.detach()),
        "same ptr:",
        relu_out.data_ptr() == x.data_ptr(),
    )
    plain = torch.tensor([-1.0, 0.0, 2.0])
    inplace_out = F.relu(plain, inplace=True)
    print(
        "relu inplace:",
        r1(plain),
        "same ptr:",
        inplace_out.data_ptr() == plain.data_ptr(),
    )
    try:
        F.relu(x, inplace=True)
    except Exception as exc:
        print("relu leaf inplace:", type(exc).__name__, str(exc).splitlines()[0])

    probs = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        implicit = F.softmax(probs)
    warning = str(caught[0].message) if caught else "none"
    print("softmax warning:", warning)
    print("softmax implicit:", r2(implicit))
    explicit = F.softmax(probs, dim=-1)
    print("softmax explicit:", r2(explicit), "row sums:", r1(explicit.sum(dim=-1)))
    print("softmax dim=0 first row:", r1(F.softmax(probs, dim=0)[0]))

    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    target = torch.tensor([0, 2], dtype=torch.long)
    loss = F.cross_entropy(logits, target)
    print("cross_entropy:", round(loss.item(), 4), "shape:", tuple(loss.shape))
    try:
        F.cross_entropy(logits, torch.tensor([0.0, 2.0]))
    except Exception as exc:
        print("cross_entropy float target:", type(exc).__name__, str(exc).splitlines()[0])

    torch.manual_seed(0)
    batch, length, embed, heads = 2, 5, 8, 2
    mha = nn.MultiheadAttention(embed, heads, dropout=0.0, batch_first=True)
    q = torch.randn(batch, length, embed)
    k = torch.randn(batch, length, embed)
    v = torch.randn(batch, length, embed)
    attn_out, weights = mha(q, k, v, need_weights=False)
    print(
        "mha:",
        tuple(attn_out.shape),
        "weights:",
        weights,
        "params:",
        sum(p.numel() for p in mha.parameters()),
    )
    _, averaged = mha(q, k, v, need_weights=True)
    print("mha avg weights:", tuple(averaged.shape), "row sums:", r1(averaged.sum(-1)[0]))

    qh = q.reshape(batch, length, heads, embed // heads).transpose(1, 2)
    kh = k.reshape(batch, length, heads, embed // heads).transpose(1, 2)
    vh = v.reshape(batch, length, heads, embed // heads).transpose(1, 2)
    sdpa_out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
    causal_out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
    print("sdpa:", tuple(sdpa_out.shape), "causal shape:", tuple(causal_out.shape))
    print("causal changes output:", not torch.allclose(sdpa_out, causal_out))


if __name__ == "__main__":
    main()
