"""Ch 31 — 三个跨章故障模式：零梯度、eval 模式、compile graph break。"""
from __future__ import annotations

import contextlib
import io

import torch
from torch import nn


def missing_zero_grad() -> None:
    torch.manual_seed(0)
    model = nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.tensor([[1.0, 2.0]])
    target = torch.tensor([[1.0]])
    loss1 = nn.functional.mse_loss(model(x), target)
    loss1.backward()
    grad1 = model.weight.grad.clone()
    loss2 = nn.functional.mse_loss(model(x), target)
    loss2.backward()
    grad2 = model.weight.grad.clone()
    print("grad1:", grad1.tolist())
    print("grad2:", grad2.tolist())
    print("grad2 == 2 * grad1:", torch.allclose(grad2, 2 * grad1))


def dropout_train_vs_eval() -> None:
    torch.manual_seed(11)
    dropout = nn.Dropout(p=0.5)
    x = torch.ones(4)
    dropout.train()
    print("train draw 1:", dropout(x).tolist())
    print("train draw 2:", dropout(x).tolist())
    dropout.eval()
    print("eval draw:", dropout(x).tolist())


def compile_graph_break() -> None:
    class Branch(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.sum().item() > 0:
                return x + 1.0
            return x - 1.0

    with contextlib.redirect_stderr(io.StringIO()):
        explanation = torch._dynamo.explain(Branch())(torch.tensor([-1.0, 2.0]))
    print("graph_count:", explanation.graph_count)
    print("graph_break_count:", explanation.graph_break_count)
    print("reason:", explanation.break_reasons[0].reason.splitlines()[0])


def main() -> None:
    print("=== missing zero_grad ===")
    missing_zero_grad()
    print("=== dropout train/eval ===")
    dropout_train_vs_eval()
    print("=== compile graph break ===")
    compile_graph_break()


if __name__ == "__main__":
    main()
