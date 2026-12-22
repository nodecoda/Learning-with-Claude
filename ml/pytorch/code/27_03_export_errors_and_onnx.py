"""Ch 27 — 导出失败边界、TorchScript 现状与 ONNX 导出实测。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/27_03_export_errors_and_onnx.py
"""
from __future__ import annotations

import inspect
import os
import tempfile
import warnings

import torch
import torch.nn as nn


class DataDependent(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.sum() > 0:
            return x + 1
        return x - 1


class ItemGraph(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x.sum().item()


class DropoutTrain(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.drop = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(x)


class MutatingCounter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("count", torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.count += 1
        return x + self.count


def export_error(model: nn.Module, x: torch.Tensor, label: str) -> None:
    print(f"== {label} ==")
    try:
        ep = torch.export.export(model, (x,))
        print("export OK")
        print(ep.graph)
    except Exception as exc:  # noqa: BLE001 - report exact error class/message
        print(type(exc).__name__)
        print(str(exc)[:700])
        print("...")


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(4)

    export_error(DataDependent(), x, "data-dependent if")
    export_error(ItemGraph(), x, "item() that stays in the graph")
    export_error(DropoutTrain(), torch.ones(6, 4), "dropout left in train mode")
    export_error(MutatingCounter(), x, "mutating buffer")

    print("== dropout train-mode export is nondeterministic ==")
    drop_ep = torch.export.export(DropoutTrain(), (torch.ones(6, 4),))
    print(drop_ep.graph)
    with torch.inference_mode():
        first = drop_ep.module()(torch.ones(6, 4))
        second = drop_ep.module()(torch.ones(6, 4))
    print("first row:", first[0].tolist())
    print("second row:", second[0].tolist())
    print("equal:", torch.equal(first, second))

    print("== torch.jit status ==")
    print("has torch.jit:", hasattr(torch, "jit"))
    print("has trace:", hasattr(torch.jit, "trace"))
    print("has script:", hasattr(torch.jit, "script"))
    print("jit file:", torch.jit.__file__.split("site-packages/")[-1])

    print("== ONNX ==")
    print("onnx.export dynamo default:", inspect.signature(torch.onnx.export).parameters["dynamo"].default)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3)).eval()
    sample = torch.randn(4, 8)

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            torch.onnx.export(model, (sample,), os.path.join(tmpdir, "default.onnx"))
        except Exception as exc:  # noqa: BLE001
            print("dynamo=True (default):", type(exc).__name__, exc)

        onnx_path = os.path.join(tmpdir, "legacy.onnx")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.onnx.export(
                model,
                (sample,),
                onnx_path,
                dynamo=False,
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=20,
            )
        for w in caught:
            print(f"warning: {w.category.__name__}: {str(w.message).splitlines()[0][:140]}")
        print("legacy file size:", os.path.getsize(onnx_path))

        import onnx

        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("onnx.checker: OK")
        print("opset:", [(o.domain, o.version) for o in onnx_model.opset_import])
        print("nodes:", [n.op_type for n in onnx_model.graph.node])
        print(
            "inputs:",
            [
                (i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
                for i in onnx_model.graph.input
            ],
        )
        print(
            "outputs:",
            [
                (o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim])
                for o in onnx_model.graph.output
            ],
        )
        inferred = onnx.shape_inference.infer_shapes(onnx_model)
        print("shape_inference value_info:", len(inferred.graph.value_info))

    try:
        import onnxruntime  # noqa: F401

        print("onnxruntime available")
    except Exception as exc:  # noqa: BLE001
        print("onnxruntime:", type(exc).__name__, exc)


if __name__ == "__main__":
    main()
