"""Ch 28 — torch.compile 推理：首调用编译开销与稳态耗时。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/28_04_compile_inference.py
"""
from __future__ import annotations

import statistics
import time

import torch
import torch.nn as nn


def bench_us(fn, x: torch.Tensor, warmup: int = 10, iters: int = 50) -> tuple[float, float]:
    with torch.inference_mode():
        for _ in range(warmup):
            fn(x)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn(x)
            times.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(times), min(times)


def main() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4)).eval()
    x = torch.randn(8, 16)

    compiled = torch.compile(model)
    t0 = time.perf_counter()
    with torch.inference_mode():
        first = compiled(x)
    t1 = time.perf_counter()
    with torch.inference_mode():
        second = compiled(x)
    t2 = time.perf_counter()
    print("compiled type:", type(compiled).__name__)
    print("first call (includes compile):", round((t1 - t0) * 1000, 1), "ms")
    print("second call:", round((t2 - t1) * 1000, 2), "ms")
    with torch.inference_mode():
        torch.testing.assert_close(first, model(x))
    print("compiled matches eager")

    print("threads:", torch.get_num_threads())
    e_med, e_min = bench_us(model, x)
    c_med, c_min = bench_us(compiled, x)
    print(f"eager    median={e_med:.1f} us min={e_min:.1f} us")
    print(f"compiled median={c_med:.1f} us min={c_min:.1f} us")


if __name__ == "__main__":
    main()
