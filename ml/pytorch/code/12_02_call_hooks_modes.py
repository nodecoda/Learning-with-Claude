from __future__ import annotations

import torch
from torch import nn

trace: list[str] = []


class HookedScale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trace.append("forward")
        return x * self.scale


def r1(t: torch.Tensor) -> list[float]:
    return [round(v, 4) for v in t.tolist()]


def r2(t: torch.Tensor) -> list[list[float]]:
    return [[round(v, 4) for v in row] for row in t.tolist()]


def main() -> None:
    model = HookedScale()
    pre = model.register_forward_pre_hook(
        lambda m, args: trace.append(f"forward_pre:{args[0].tolist()}")
    )
    fwd = model.register_forward_hook(
        lambda m, args, out: trace.append(f"forward_hook:{out.tolist()}")
    )
    bwd = model.register_full_backward_hook(
        lambda m, gi, go: trace.append(
            f"full_backward_hook:gi={gi[0].tolist()},go={go[0].tolist()}"
        )
    )
    x = torch.tensor([3.0], requires_grad=True)
    y = model(x)
    y.sum().backward()
    print("hooks:", trace)
    print("grads:", {"x": x.grad.tolist(), "scale": model.scale.grad.item()})

    trace.clear()
    model.forward(x)
    print("direct forward:", trace)

    for handle in (pre, fwd, bwd):
        handle.remove()
    trace.clear()
    y = model(x)
    y.sum().backward()
    print("hooks removed:", trace)

    torch.manual_seed(0)
    dropout = nn.Dropout(p=0.5)
    z = torch.ones(6)
    print("dropout train:", r1(dropout(z)), "training:", dropout.training)
    dropout.eval()
    print("dropout eval:", r1(dropout(z)), "training:", dropout.training)

    bn = nn.BatchNorm1d(2)
    data = torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
    bn.train()
    train_out = bn(data)
    print("bn train:", [r1(row) for row in train_out])
    print(
        "bn running:",
        r1(bn.running_mean),
        r1(bn.running_var),
        bn.num_batches_tracked.item(),
    )
    bn.eval()
    eval_out = bn(data)
    print("bn eval:", [r1(row) for row in eval_out])
    print(
        "bn after eval:",
        r1(bn.running_mean),
        r1(bn.running_var),
        bn.num_batches_tracked.item(),
    )

    linear = nn.Linear(2, 1)
    linear.eval()
    out = linear(torch.ones(1, 2, requires_grad=True))
    print("eval mode:", linear.training, "output requires_grad:", out.requires_grad)

    seq = nn.Sequential(nn.Dropout(0.5), nn.Linear(2, 1))
    seq.eval()
    print("child modes:", [m.training for m in seq.modules()])


if __name__ == "__main__":
    main()
