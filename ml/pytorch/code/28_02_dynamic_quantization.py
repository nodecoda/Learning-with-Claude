"""Ch 28 — 动态量化 quantize_dynamic：体积、误差、引擎与耗时实测。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/28_02_dynamic_quantization.py
"""
from __future__ import annotations

import io
import statistics
import time
import warnings

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(128, 256)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(self.relu(self.fc2(self.relu(self.fc1(x)))))


class ConvNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.fc = nn.Linear(4 * 4 * 4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.relu(self.conv(x)).flatten(1))


def state_dict_bytes(model: nn.Module) -> int:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue())


def bench_ms(fn, x: torch.Tensor, warmup: int = 10, iters: int = 50) -> tuple[float, float]:
    with torch.inference_mode():
        for _ in range(warmup):
            fn(x)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), min(times)


def main() -> None:
    torch.manual_seed(0)
    model = MLP().eval()
    x = torch.randn(32, 128)

    with torch.inference_mode():
        ref = model(x)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        qmodel = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    seen_warnings = set()
    for w in caught:
        first = str(w.message).splitlines()[0]
        if first in seen_warnings:
            continue
        seen_warnings.add(first)
        print(f"warning: {w.category.__name__}: {first}")
    warnings.filterwarnings("ignore")

    print("quantized fc1 type:", type(qmodel.fc1).__name__)
    weight = qmodel.fc1.weight()
    print("fc1 weight:", weight.dtype, tuple(weight.shape), "qscheme:", weight.qscheme())
    with torch.inference_mode():
        out = qmodel(x)
    print("max abs diff vs float:", (out - ref).abs().max().item())
    print("allclose default:", torch.allclose(out, ref))

    print("float state_dict bytes:", state_dict_bytes(model))
    print("quant state_dict bytes:", state_dict_bytes(qmodel))
    print("size ratio:", round(state_dict_bytes(qmodel) / state_dict_bytes(model), 3))

    print("== engines ==")
    for engine in ("x86", "fbgemm", "qnnpack", "onednn"):
        try:
            torch.backends.quantized.engine = engine
            q = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
            with torch.inference_mode():
                qout = q(x)
            print(f"{engine:8s} max_abs_diff={float((qout - ref).abs().max()):.6f}")
        except Exception as exc:  # noqa: BLE001
            print(f"{engine:8s} FAIL {type(exc).__name__}: {exc}")
    torch.backends.quantized.engine = "x86"

    print("== only Linear/LSTM style modules are converted ==")
    conv_model = ConvNet().eval()
    qconv = torch.ao.quantization.quantize_dynamic(conv_model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8)
    print("conv type:", type(qconv.conv).__name__, "| fc type:", type(qconv.fc).__name__)

    print("== latency (default threads) ==")
    print("threads:", torch.get_num_threads(), "input:", tuple(x.shape))
    f_med, f_min = bench_ms(model, x)
    q_med, q_min = bench_ms(qmodel, x)
    print(f"float median={f_med:.3f} ms min={f_min:.3f} ms")
    print(f"quant median={q_med:.3f} ms min={q_min:.3f} ms")


if __name__ == "__main__":
    main()
