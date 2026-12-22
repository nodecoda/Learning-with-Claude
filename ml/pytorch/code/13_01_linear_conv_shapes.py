from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def r1(t: torch.Tensor) -> list[float]:
    return [round(v, 4) for v in t.detach().flatten().tolist()]


def main() -> None:
    torch.manual_seed(0)
    linear = nn.Linear(3, 2)
    x = torch.tensor([[1.0, 2.0, 3.0]])
    y = linear(x)
    manual = x @ linear.weight.T + linear.bias
    print("linear weight/bias:", tuple(linear.weight.shape), tuple(linear.bias.shape))
    print("linear out:", tuple(y.shape), "manual close:", torch.allclose(y, manual))
    print("linear values:", r1(y))
    print("linear params:", sum(p.numel() for p in linear.parameters()))
    print("F.linear close:", torch.allclose(y, F.linear(x, linear.weight, linear.bias)))
    no_bias = nn.Linear(3, 2, bias=False)
    print(
        "bias=False:",
        no_bias.bias,
        "params:",
        sum(p.numel() for p in no_bias.parameters()),
    )

    conv = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)
    image = torch.arange(2 * 3 * 7 * 5, dtype=torch.float32).reshape(2, 3, 7, 5)
    out = conv(image)
    h_out = (7 + 2 * 1 - 1 * (3 - 1) - 1) // 2 + 1
    w_out = (5 + 2 * 1 - 1 * (3 - 1) - 1) // 2 + 1
    print("conv weight/bias:", tuple(conv.weight.shape), tuple(conv.bias.shape))
    print("conv out:", tuple(out.shape), "formula:", (h_out, w_out))
    print("conv params:", sum(p.numel() for p in conv.parameters()))
    print("flattened:", tuple(out.flatten(1).shape))


if __name__ == "__main__":
    main()
