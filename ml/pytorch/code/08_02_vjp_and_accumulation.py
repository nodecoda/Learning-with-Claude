"""Ch 08 — VJP、梯度累积、retain_grad 与 autograd.grad。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/08_02_vjp_and_accumulation.py
"""
from __future__ import annotations

import torch


def main() -> None:
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    y = x * x
    v = torch.tensor([2.0, 3.0])
    (vjp,) = torch.autograd.grad(y, x, grad_outputs=v)
    print("VJP tuple result:", vjp.tolist())

    y2 = x.detach().clone().requires_grad_(True)
    out2 = y2 * y2
    out2.backward(v)
    print("backward(gradient=v) result:", y2.grad.tolist())

    try:
        z = torch.tensor([1.0, 2.0], requires_grad=True)
        (z * 2.0).backward()
    except RuntimeError as exc:
        print("non-scalar backward:", type(exc).__name__, str(exc))

    leaf = torch.tensor([3.0], requires_grad=True)
    for step in range(2):
        loss = (leaf * leaf).sum()
        loss.backward()
        print(f"accumulation step {step}: leaf.grad={leaf.grad.tolist()}")
    leaf.grad.zero_()
    print("after zero_:", leaf.grad.tolist())

    leaf2 = torch.tensor([2.0], requires_grad=True)
    h = leaf2 * 3.0
    h.retain_grad()
    (h * h).backward()
    print("retained intermediate h.grad:", h.grad.tolist())

    leaf3 = torch.tensor([2.0], requires_grad=True)
    loss3 = (leaf3 * leaf3).sum()
    (g3,) = torch.autograd.grad(loss3, leaf3)
    print("autograd.grad result:", g3.tolist(), "leaf3.grad:", leaf3.grad)


if __name__ == "__main__":
    main()
