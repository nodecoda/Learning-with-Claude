from __future__ import annotations

import torch
from torch import nn


def r1(t: torch.Tensor) -> list[float]:
    return [round(v, 4) for v in t.tolist()]


def r2(t: torch.Tensor) -> list[list[float]]:
    return [[round(v, 4) for v in row] for row in t.tolist()]


def main() -> None:
    bn = nn.BatchNorm1d(2)
    data = torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
    print("bn train:", r2(bn(data)))
    print(
        "bn stats:",
        r1(bn.running_mean),
        r1(bn.running_var),
        bn.num_batches_tracked.item(),
    )
    bn.eval()
    print("bn eval:", r2(bn(data)))
    print(
        "bn stats after eval:",
        r1(bn.running_mean),
        r1(bn.running_var),
        bn.num_batches_tracked.item(),
    )

    bn2 = nn.BatchNorm2d(1)
    volume = torch.arange(8.0).reshape(1, 1, 2, 4)
    print(
        "bn2 shapes:",
        tuple(volume.shape),
        tuple(bn2(volume).shape),
        tuple(bn2.running_mean.shape),
    )

    ln = nn.LayerNorm(4)
    batch = torch.tensor([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]])
    normalized = ln(batch)
    print("layer norm:", r2(normalized))
    print(
        "row mean/std:",
        r1(normalized.mean(dim=-1)),
        r1(normalized.std(dim=-1, unbiased=False)),
        "params:",
        sum(p.numel() for p in ln.parameters()),
    )

    emb = nn.Embedding(10, 4)
    idx = torch.tensor([[1, 2], [1, 9]], dtype=torch.long)
    emb_out = emb(idx)
    print(
        "embedding:",
        tuple(emb.weight.shape),
        tuple(emb_out.shape),
        "row 1 shared:",
        torch.equal(emb_out[0, 0], emb_out[1, 0]),
        "is weight[1]:",
        torch.equal(emb_out[0, 0], emb.weight[1]),
    )
    try:
        emb(torch.tensor([1.0]))
    except Exception as exc:
        print("embedding float idx:", type(exc).__name__, str(exc).splitlines()[0])

    torch.manual_seed(1)
    dropout = nn.Dropout(0.5)
    z = torch.ones(6)
    print("dropout train:", r1(dropout(z)))
    dropout.eval()
    print("dropout eval:", r1(dropout(z)))


if __name__ == "__main__":
    main()
