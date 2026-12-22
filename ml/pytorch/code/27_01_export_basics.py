"""Ch 27 — torch.export 基础：ExportedProgram 的图、状态与可运行模块。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/27_01_export_basics.py
"""
from __future__ import annotations

import inspect

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(x)))


def main() -> None:
    torch.manual_seed(0)
    model = MLP().eval()
    x = torch.randn(4, 8)

    strict_default = inspect.signature(torch.export.export).parameters["strict"].default
    print("export strict default:", strict_default)

    ep = torch.export.export(model, (x,))
    print("type:", type(ep).__name__)
    print("graph:")
    print(ep.graph)
    print("graph_module.code:")
    print(ep.graph_module.code)
    print("graph_module type:", type(ep.graph_module).__name__)
    print("module() type:", type(ep.module()).__name__)
    print("range_constraints:", ep.range_constraints)
    print("state_dict keys:", list(ep.state_dict.keys()))
    print("graph_signature:")
    print(ep.graph_signature)

    with torch.inference_mode():
        eager = model(x)
        exported = ep.module()(x)
    print("max abs diff:", (eager - exported).abs().max().item())
    torch.testing.assert_close(exported, eager)
    print("assert_close passed")


if __name__ == "__main__":
    main()
