"""Ch 10 — 自定义 Function 与梯度检查的失败路径。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/10_04_function_errors.py
"""
from __future__ import annotations

import warnings

import torch


class BadSave(torch.autograd.Function):
    @staticmethod
    def forward(x: torch.Tensor, scale: float) -> torch.Tensor:
        return x * scale

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        _x, scale = inputs
        ctx.save_for_backward(scale)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class WrongArity(torch.autograd.Function):
    @staticmethod
    def forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return x * y

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        pass

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output


class BadStatic(torch.autograd.Function):
    def forward(x: torch.Tensor) -> torch.Tensor:
        return x * 2.0

    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output * 2.0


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


def main() -> None:
    try:
        BadSave.apply(torch.tensor([1.0], requires_grad=True), 2.0)
    except Exception as exc:
        print("save non-tensor:", type(exc).__name__, str(exc))

    try:
        x = torch.tensor([1.0], requires_grad=True)
        y = torch.tensor([2.0], requires_grad=True)
        WrongArity.apply(x, y).sum().backward()
    except Exception as exc:
        print("wrong arity:", type(exc).__name__, str(exc).splitlines()[0])

    try:
        BadStatic.apply(torch.tensor([1.0], requires_grad=True))
    except Exception as exc:
        print("non-static:", type(exc).__name__, str(exc))

    x = torch.tensor([1.0], requires_grad=True)
    with torch.no_grad():
        y = x * x
    print("no_grad output:", y.requires_grad, y.grad_fn)
    try:
        y.sum().backward()
    except Exception as exc:
        print("no_grad backward:", type(exc).__name__, str(exc))

    x32 = torch.tensor([0.5], dtype=torch.float32, requires_grad=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            torch.autograd.gradcheck(Cube.apply, (x32,))
        except Exception as exc:
            print(
                "float32 gradcheck:",
                caught[0].category.__name__ if caught else None,
                type(exc).__name__,
                str(exc).splitlines()[0],
            )


if __name__ == "__main__":
    main()
