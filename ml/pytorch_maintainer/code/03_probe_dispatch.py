#!/usr/bin/env python3
"""Trace a small tensor expression through TorchDispatchMode and inspect registrations."""
from __future__ import annotations

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class LogDispatch(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        print(f"  dispatch: {func} types={[t.__name__ for t in types]}")
        return func(*args, **(kwargs or {}))


def main() -> None:
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    print("torch:", torch.__version__)
    print("dispatch keys of x:", torch._C._dispatch_keys(x))
    print("\n== TorchDispatchMode trace ==")
    with LogDispatch():
        y = (x * 2 + 1).relu()
    print("y:", y)

    print("\n== dispatch table: aten::relu ==")
    dump = torch._C._dispatch_dump_table("aten::relu")
    lines = [line for line in dump.splitlines() if line.strip()]
    print("registered entries:", len(lines))
    print("\n".join(lines[:14]))

    print("\n== has kernel on CPU / Meta ==")
    for name in ("aten::add.Tensor", "aten::relu"):
        print(name, "CPU:", torch._C._dispatch_has_kernel_for_dispatch_key(name, "CPU"),
              "Meta:", torch._C._dispatch_has_kernel_for_dispatch_key(name, "Meta"))


if __name__ == "__main__":
    main()
