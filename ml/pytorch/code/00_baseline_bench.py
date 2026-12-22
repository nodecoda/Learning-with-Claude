"""Ch 00 — 基线 benchmark：warmup、多轮、线程数对照。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/00_baseline_bench.py
"""
from __future__ import annotations

import statistics
import time

import torch


def bench(fn, n_warmup: int = 5, n_iters: int = 20) -> tuple[float, float]:
    for _ in range(n_warmup):
        fn()
    times_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times_ms), min(times_ms)


def main() -> None:
    torch.manual_seed(0)
    a = torch.randn(1024, 1024)
    b = torch.randn(1024, 1024)

    for threads in (1, 2, 4, 8):
        torch.set_num_threads(threads)
        median_ms, best_ms = bench(lambda: a @ b)
        print(
            f"threads={threads}: median={median_ms:7.2f} ms  "
            f"min={best_ms:7.2f} ms  out[0,0]={float((a @ b)[0, 0]):.6f}"
        )


if __name__ == "__main__":
    main()
