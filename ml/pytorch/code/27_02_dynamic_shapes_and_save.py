"""Ch 27 — 动态 shape（Dim）、run_decompositions 与 .pt2 保存/加载。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/27_02_dynamic_shapes_and_save.py
"""
from __future__ import annotations

import os
import tempfile
import zipfile

import torch
import torch.nn as nn


class GELUMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def main() -> None:
    torch.manual_seed(0)
    model = GELUMLP().eval()
    x = torch.randn(4, 8)

    ep = torch.export.export(model, (x,))
    print("== before run_decompositions ==")
    print(ep.graph)
    decomposed = ep.run_decompositions()
    print("== after run_decompositions ==")
    print(decomposed.graph)
    with torch.inference_mode():
        torch.testing.assert_close(decomposed.module()(x), model(x))
    print("decomposed output matches eager")

    print("== dynamic shape ==")
    batch = torch.export.Dim("batch", min=1, max=16)
    ep_dyn = torch.export.export(model, (x,), dynamic_shapes={"x": {0: batch}})
    print("range_constraints:", ep_dyn.range_constraints)
    for size in (1, 7, 16):
        with torch.inference_mode():
            out = ep_dyn.module()(torch.randn(size, 8))
        print(f"run batch={size}: ok, out shape={tuple(out.shape)}")
    try:
        with torch.inference_mode():
            ep_dyn.module()(torch.randn(20, 8))
    except Exception as exc:  # noqa: BLE001 - show the real failure mode
        print(f"run batch=20: {type(exc).__name__}: {exc}")

    print("== dynamic_shapes key must match forward arg name ==")
    linear = nn.Linear(8, 3).eval()
    try:
        torch.export.export(linear, (x,), dynamic_shapes={"x": {0: batch}})
    except Exception as exc:  # noqa: BLE001
        print(type(exc).__name__, str(exc).splitlines()[0])

    print("== save / load ==")
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "exported_program.pt2")
        torch.export.save(ep_dyn, path)
        print("file size:", os.path.getsize(path), "is_zip:", zipfile.is_zipfile(path))
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                print(f"  {info.file_size:7d}  {info.filename}")
        loaded = torch.export.load(path)
        print("loaded type:", type(loaded).__name__)
        print("loaded range_constraints:", loaded.range_constraints)
        with torch.inference_mode():
            torch.testing.assert_close(loaded.module()(x), model(x))
        print("loaded output matches eager")


if __name__ == "__main__":
    main()
