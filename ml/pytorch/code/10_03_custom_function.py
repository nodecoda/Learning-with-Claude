"""Ch 10 — 自定义 torch.autograd.Function、needs_input_grad 与 gradcheck。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/10_03_custom_function.py
"""
from __future__ import annotations

import torch


NEEDS_INPUT_GRAD = []


class Cube(torch.autograd.Function):
    @staticmethod
    def forward(x: torch.Tensor) -> torch.Tensor:
        return x**3

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        (x,) = inputs
        ctx.save_for_backward(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_output * 3.0 * x * x


class ScaleShift(torch.autograd.Function):
    @staticmethod
    def forward(x: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return x * scale + bias

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        x, scale, bias = inputs
        ctx.save_for_backward(x, scale)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, scale = ctx.saved_tensors
        NEEDS_INPUT_GRAD.append(tuple(ctx.needs_input_grad))
        grad_x = grad_output * scale if ctx.needs_input_grad[0] else None
        grad_scale = grad_output * x if ctx.needs_input_grad[1] else None
        grad_bias = grad_output if ctx.needs_input_grad[2] else None
        return grad_x, grad_scale, grad_bias


class Pair(torch.autograd.Function):
    @staticmethod
    def forward(x: torch.Tensor, y: torch.Tensor):
        return x * y, x.detach().clone()

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        x, y = inputs
        ctx.save_for_backward(x, y)
        ctx.mark_non_differentiable(output[1])
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_aux):
        x, y = ctx.saved_tensors
        print("pair backward grad_aux is None:", grad_aux is None)
        return grad_out * y, grad_out * x


def main() -> None:
    x = torch.tensor([2.0, -1.0], requires_grad=True)
    y = Cube.apply(x)
    print("Cube result:", y.tolist(), "grad_fn:", type(y.grad_fn).__name__)
    y.sum().backward()
    print("Cube x.grad:", x.grad.tolist())

    xd = torch.tensor([0.5, -1.2], dtype=torch.double, requires_grad=True)
    print("gradcheck:", torch.autograd.gradcheck(Cube.apply, (xd,)))
    print("gradgradcheck:", torch.autograd.gradgradcheck(Cube.apply, (xd,)))

    sx = torch.tensor([2.0], requires_grad=True)
    scale = torch.tensor([3.0])
    bias = torch.tensor([4.0], requires_grad=True)
    sy = ScaleShift.apply(sx, scale, bias)
    sy.sum().backward()
    print(
        "ScaleShift:",
        "needs_input_grad=",
        NEEDS_INPUT_GRAD[0],
        "grads=",
        sx.grad.tolist(),
        scale.grad,
        bias.grad.tolist(),
    )

    a = torch.tensor([2.0], requires_grad=True)
    b = torch.tensor([3.0], requires_grad=True)
    out, aux = Pair.apply(a, b)
    print(
        "Pair outputs:",
        out.tolist(),
        aux.tolist(),
        "aux requires_grad/grad_fn:",
        aux.requires_grad,
        aux.grad_fn,
    )
    out.sum().backward()
    print("Pair grads:", a.grad.tolist(), b.grad.tolist())


if __name__ == "__main__":
    main()
