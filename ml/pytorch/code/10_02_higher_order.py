"""Ch 10 — create_graph、二阶导与 torch.autograd.functional。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/10_02_higher_order.py
"""
from __future__ import annotations

import warnings

import torch


def scalar_fn(z: torch.Tensor) -> torch.Tensor:
    return (z * z).sum()


def vector_fn(z: torch.Tensor) -> torch.Tensor:
    return torch.stack([z[0] * z[1], z[1] * z[2]])


def main() -> None:
    x = torch.tensor(2.0, requires_grad=True)
    y = x**3
    (first,) = torch.autograd.grad(y, x, create_graph=True)
    (second,) = torch.autograd.grad(first, x)
    print(
        "create_graph: first=",
        first.item(),
        "requires_grad=",
        first.requires_grad,
        "grad_fn=",
        type(first.grad_fn).__name__,
    )
    print("second=", second.item(), "x.grad=", x.grad)

    x2 = torch.tensor(2.0, requires_grad=True)
    y2 = x2**3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y2.backward(create_graph=True)
    print(
        "backward(create_graph=True) warning:",
        caught[0].category.__name__,
        str(caught[0].message).splitlines()[0],
    )
    print(
        "x2.grad:",
        x2.grad.item(),
        "requires_grad:",
        x2.grad.requires_grad,
        "grad_fn:",
        type(x2.grad.grad_fn).__name__,
    )
    (from_backward,) = torch.autograd.grad(x2.grad, x2)
    print("second from backward graph:", from_backward.item())
    x2.grad = None

    v = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    jac = torch.autograd.functional.jacobian(vector_fn, v)
    hess = torch.autograd.functional.hessian(scalar_fn, v)
    vjp_out, vjp_vec = torch.autograd.functional.vjp(
        vector_fn, v, v=torch.tensor([1.0, 1.0])
    )
    jvp_out, jvp_vec = torch.autograd.functional.jvp(
        vector_fn, v, v=torch.tensor([1.0, 0.0, 0.0])
    )
    print("jacobian shape/values:", tuple(jac.shape), jac.tolist())
    print("hessian:", hess.tolist())
    print("vjp:", (vjp_out.tolist(), vjp_vec.tolist()))
    print("jvp:", (jvp_out.tolist(), jvp_vec.tolist()))


if __name__ == "__main__":
    main()
