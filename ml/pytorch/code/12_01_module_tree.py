from __future__ import annotations

import torch
from torch import nn


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor([1.0, 2.0]))
        self.plain = torch.tensor([3.0, 4.0])
        self.register_buffer("running", torch.zeros(2))
        self.register_buffer("tmp", torch.ones(2), persistent=False)
        self.lin = nn.Linear(2, 1, bias=False)
        self.stack = nn.Sequential(nn.Linear(2, 2), nn.ReLU())
        with torch.no_grad():
            self.lin.weight.copy_(torch.tensor([[1.0, -1.0]]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) + self.w.sum()


class ListParts(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.python_list = [nn.Linear(2, 2), nn.Linear(2, 2)]
        self.module_list = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])


def zero_bias(module: nn.Module) -> None:
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


def main() -> None:
    net = TinyNet()
    print("parameters:", [(n, tuple(p.shape)) for n, p in net.named_parameters()])
    print("buffers:", [n for n, _ in net.named_buffers()])
    print("state keys:", list(net.state_dict()))
    print("children:", [n for n, _ in net.named_children()])
    print("modules:", [n for n, _ in net.named_modules()])
    print("plain registered:", any(p is net.plain for p in net.parameters()))
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print("total/trainable:", total, trainable)

    parts = ListParts()
    print("list modules:", list(parts._modules))
    print("list state:", list(parts.state_dict()))

    net.stack[0].requires_grad_(False)
    frozen = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print("trainable after freeze:", frozen)
    net.apply(zero_bias)
    print(
        "biases after apply:",
        [m.bias.tolist() for m in net.modules() if isinstance(m, nn.Linear) and m.bias is not None],
    )


if __name__ == "__main__":
    main()
