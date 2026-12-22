"""Ch 29 — torch.fx.symbolic_trace vs make_fx，以及 dispatch/function mode。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/29_02_fx_and_dispatch.py
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.fx.experimental.proxy_tensor import make_fx
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode


class Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 3)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.fc(x))


class Branching(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.sum() > 0:
            return x + 1
        return x - 1


class LogDispatch(TorchDispatchMode):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls.append(str(func))
        return func(*args, **(kwargs or {}))


class LogFunction(TorchFunctionMode):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.calls.append(getattr(func, "__name__", str(func)))
        return func(*args, **(kwargs or {}))


class LoggedTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        print("  subclass saw:", getattr(func, "__name__", func))
        return super().__torch_function__(func, types, args, kwargs or {})


def main() -> None:
    torch.manual_seed(0)
    model = Toy().eval()
    x = torch.randn(2, 4)

    gm = torch.fx.symbolic_trace(model)
    print("== symbolic_trace ==")
    print(gm.graph)
    print("code:")
    print(gm.code)
    print("matches eager:", torch.allclose(gm(x), model(x)))

    try:
        torch.fx.symbolic_trace(Branching())
    except Exception as exc:  # noqa: BLE001
        print("control-flow trace error:", type(exc).__name__, exc)

    def fn(t: torch.Tensor) -> torch.Tensor:
        return torch.relu(t @ torch.ones(4, 3)) + 1.0

    print("== make_fx (real) ==")
    print(make_fx(fn)(x).graph)

    def dynamic_shape(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(t.shape[0], -1).sum(dim=1)

    print("== make_fx (symbolic) ==")
    print(make_fx(dynamic_shape, tracing_mode="symbolic")(torch.randn(3, 4)).graph)

    def data_dependent(t: torch.Tensor) -> torch.Tensor:
        return t * t.sum().item()

    try:
        make_fx(data_dependent)(x)
    except Exception as exc:  # noqa: BLE001
        print("make_fx data-dependent:", type(exc).__name__, str(exc)[:220])

    print("== TorchDispatchMode ==")
    y = torch.randn(4, 2)
    dispatch_mode = LogDispatch()
    with dispatch_mode:
        _ = (x @ y).relu() + 1.0
    print("dispatch calls:", dispatch_mode.calls)

    print("== TorchFunctionMode ==")
    function_mode = LogFunction()
    with function_mode:
        _ = (x @ y).relu() + 1.0
    print("function calls:", function_mode.calls)

    print("== Tensor subclass __torch_function__ ==")
    logged = LoggedTensor(torch.randn(2, 2))
    result = logged + 1
    print("result type:", type(result).__name__)


if __name__ == "__main__":
    main()
