"""Ch 30 — 从 `torch.add` 的绑定追到 schema 与生成注册表。"""
from __future__ import annotations

import pathlib

import torch


def main() -> None:
    torch_root = pathlib.Path(torch.__file__).parent
    print("torch.add type:", type(torch.add).__name__, "module:", torch.add.__module__)
    print("has torch._C._VariableFunctions:", hasattr(torch._C, "_VariableFunctions"))
    print("same object:", torch.add is torch._C._VariableFunctions.add)
    init_lines = (torch_root / "__init__.py").read_text().splitlines()
    for number in (2656, 2667, 2670, 2671):
        print(f"torch/__init__.py:{number}: {init_lines[number - 1]}")
    op = torch.ops.aten.add.Tensor
    print("offline op:", op)
    print("schema:", op._schema)
    lines = torch._C._dispatch_dump("aten::add.Tensor").splitlines()
    print("dispatch_dump lines:", len(lines))
    for line in lines[:12]:
        print(line)


if __name__ == "__main__":
    main()
