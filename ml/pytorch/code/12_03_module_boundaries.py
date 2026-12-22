from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


def show_error(label: str, fn: Callable[[], object]) -> None:
    try:
        fn()
    except Exception as exc:
        print(f"{label}: {type(exc).__name__}: {exc}")


def main() -> None:
    def missing_super() -> None:
        class Broken(nn.Module):
            def __init__(self) -> None:
                self.w = nn.Parameter(torch.ones(1))

        Broken()

    def tensor_for_parameter() -> None:
        class Holder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.ones(2))

        holder = Holder()
        holder.w = torch.zeros(2)

    def bad_buffer() -> None:
        class BrokenBuffer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("counter", 3)

        BrokenBuffer()

    def bad_parameter_name() -> None:
        class BrokenName(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_parameter("a.b", nn.Parameter(torch.ones(2)))

        BrokenName()

    show_error("missing super().__init__", missing_super)
    show_error("plain Tensor into parameter slot", tensor_for_parameter)
    show_error("non-tensor buffer", bad_buffer)
    show_error("dotted parameter name", bad_parameter_name)


if __name__ == "__main__":
    main()
