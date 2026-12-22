"""Ch 09 — retain_graph、saved tensors 释放与 saved_tensors_hooks。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/09_02_retain_and_saved.py
"""
from __future__ import annotations

import torch


def main() -> None:
    x = torch.tensor([2.0], requires_grad=True)
    y = x * x
    y.sum().backward()
    print("first backward x.grad:", x.grad.tolist())
    try:
        y.sum().backward()
    except RuntimeError as exc:
        print("second backward:", type(exc).__name__, str(exc))
    print("grad after failed second backward:", x.grad.tolist())

    x_retain = torch.tensor([2.0], requires_grad=True)
    y_retain = x_retain * x_retain
    y_retain.sum().backward(retain_graph=True)
    print("retain_graph first x.grad:", x_retain.grad.tolist())
    y_retain.sum().backward()
    print("retain_graph second x.grad:", x_retain.grad.tolist())

    x_grad = torch.tensor([2.0], requires_grad=True)
    y_grad = x_grad * x_grad
    (g1,) = torch.autograd.grad(y_grad.sum(), x_grad)
    print("grad first:", g1.tolist(), "x_grad.grad:", x_grad.grad)
    try:
        torch.autograd.grad(y_grad.sum(), x_grad)
    except RuntimeError as exc:
        print("grad second held:", type(exc).__name__, str(exc).splitlines()[0])
    x_grad2 = torch.tensor([2.0], requires_grad=True)
    y_grad2 = x_grad2 * x_grad2
    (ga,) = torch.autograd.grad(y_grad2.sum(), x_grad2, retain_graph=True)
    (gb,) = torch.autograd.grad(y_grad2.sum(), x_grad2)
    print("grad retained:", ga.tolist(), gb.tolist(), "x_grad2.grad:", x_grad2.grad)

    x_saved = torch.tensor([2.0, 3.0], requires_grad=True)
    events = []

    def pack(tensor: torch.Tensor):
        events.append(("pack", tuple(tensor.shape)))
        return tensor.detach().clone()

    def unpack(tensor: torch.Tensor):
        events.append(("unpack", tuple(tensor.shape)))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        y_saved = (x_saved * x_saved).sum()
    print("saved events after forward:", events)
    y_saved.backward()
    print("saved events after backward:", events)
    print("saved x.grad:", x_saved.grad.tolist())


if __name__ == "__main__":
    main()
