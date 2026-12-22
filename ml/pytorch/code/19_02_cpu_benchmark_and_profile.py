"""Ch 19 — CPU benchmark 协议与 profiler 实测。

用法：
    .scratch/pytorch-env/bin/python ml/pytorch/code/19_02_cpu_benchmark_and_profile.py

计时数字只代表本次运行（shape、dtype、线程数、warmup、轮数均打印在输出里）；
机器有并发负载时，应以中位数和完整条件一起解读，不能把一次数字当性能结论。
"""
from __future__ import annotations

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.benchmark import Timer


def measure(stmt: str, globs: dict[str, torch.Tensor], threads: int) -> tuple[float, float, int]:
    timer = Timer(stmt, globals=globs, num_threads=threads)
    result = timer.blocked_autorange(min_run_time=0.3)
    return result.median * 1e3, min(result.times) * 1e3, len(result.times)


def main() -> None:
    torch.manual_seed(0)
    n = 1024
    a = torch.randn(n, n)
    b = torch.randn(n, n)
    torch.set_num_threads(4)
    print(f"matmul shape=({n}, {n}) dtype=float32 warmup=3 min_run_time=0.3s")
    for _ in range(3):
        _ = a @ b

    print("== thread scaling ==")
    for threads in (1, 2, 4, 8):
        median_ms, min_ms, runs = measure("a @ b", {"a": a, "b": b}, threads)
        print(f"threads={threads}: median={median_ms:.3f} ms min={min_ms:.3f} ms runs={runs}")

    print("== layout: contiguous vs transpose vs strided view ==")
    bt = b.t()
    b_strided = torch.randn(n, 2 * n)[:, ::2]
    b_contig = b_strided.contiguous()
    layouts = [
        ("a @ b (contiguous)", "a @ b", {"a": a, "b": b}),
        ("a @ b.t() (transposed view)", "a @ bt", {"a": a, "bt": bt}),
        ("a @ b_strided (step=2 view)", "a @ b_strided", {"a": a, "b_strided": b_strided}),
        ("a @ b_contig (copy)", "a @ b_contig", {"a": a, "b_contig": b_contig}),
    ]
    for label, stmt, globs in layouts:
        median_ms, min_ms, runs = measure(stmt, globs, 4)
        print(f"{label}: median={median_ms:.3f} ms min={min_ms:.3f} ms runs={runs}")
    print(
        "strides:",
        "b", b.stride(), "b.t()", bt.stride(), "b_strided", b_strided.stride(),
    )

    print("== CPU profiler table (warmup=2, profiled calls=3) ==")
    pa = torch.randn(512, 512)
    pb = torch.randn(512, 512)
    for _ in range(2):
        _ = torch.relu(pa @ pb)
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        for _ in range(3):
            _ = torch.relu(pa @ pb)
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=8))


if __name__ == "__main__":
    main()
