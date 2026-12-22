"""Ch 08 — 动态计算图、手算梯度与 autograd.grad。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/08_01_dynamic_graph.py
"""
from __future__ import annotations

import warnings

import torch


def main() -> None:
    x = torch.tensor([[1.0, 2.0]])
    w1 = torch.tensor([[0.5, -1.0], [2.0, 0.5]], requires_grad=True)
    b1 = torch.tensor([0.1, -0.2], requires_grad=True)
    w2 = torch.tensor([[1.5], [-0.5]], requires_grad=True)

    h = x @ w1 + b1
    out = h @ w2
    loss = out.sum()

    print("x:", x.tolist(), "is_leaf:", x.is_leaf)
    print(
        "h:",
        h.detach().tolist(),
        "grad_fn:",
        type(h.grad_fn).__name__,
        "is_leaf:",
        h.is_leaf,
    )
    print("out:", out.detach().tolist(), "grad_fn:", type(out.grad_fn).__name__)
    print("loss:", loss.item(), "grad_fn:", type(loss.grad_fn).__name__)
    print(
        "loss.next_functions:",
        [
            (type(fn).__name__ if fn is not None else None, nr)
            for fn, nr in loss.grad_fn.next_functions
        ],
    )
    print("before backward grads:", [p.grad for p in (w1, b1, w2)])

    # 手算：h = [4.6, -0.2]，loss = 7.0
    # dL/dW2 = h^T * 1，dL/db1 = dL/dh = W2^T，dL/dW1 = x^T * dL/dh
    expected_w1 = torch.tensor([[1.5, -0.5], [3.0, -1.0]])
    expected_b1 = torch.tensor([1.5, -0.5])
    expected_w2 = torch.tensor([[4.6], [-0.2]])

    loss.backward()
    print("after backward w1.grad:", w1.grad.tolist())
    print("after backward b1.grad:", b1.grad.tolist())
    print("after backward w2.grad:", w2.grad.tolist())
    print(
        "matches hand:",
        torch.allclose(w1.grad, expected_w1, atol=1e-6),
        torch.allclose(b1.grad, expected_b1, atol=1e-6),
        torch.allclose(w2.grad, expected_w2, atol=1e-6),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        h_grad = h.grad
    print(
        "h.grad before retain_grad:",
        h_grad,
        "warning:",
        caught[0].category.__name__ if caught else None,
    )

    w1g = w1.detach().clone().requires_grad_(True)
    b1g = b1.detach().clone().requires_grad_(True)
    w2g = w2.detach().clone().requires_grad_(True)
    loss_g = ((x @ w1g + b1g) @ w2g).sum()
    grads = torch.autograd.grad(loss_g, (w1g, b1g, w2g))
    print("autograd.grad type/count:", type(grads).__name__, len(grads))
    print("autograd.grad shapes:", [tuple(g.shape) for g in grads])
    print(
        "autograd.grad matches:",
        torch.allclose(grads[0], expected_w1, atol=1e-6),
        torch.allclose(grads[1], expected_b1, atol=1e-6),
        torch.allclose(grads[2], expected_w2, atol=1e-6),
    )
    print("autograd.grad leaves .grad:", [p.grad for p in (w1g, b1g, w2g)])


if __name__ == "__main__":
    main()
