"""Ch 30 实时性能测量：编译 C 微基准（-O0/-O2/-O3）+ NumPy FFT + Amdahl。

数字只代表本机（Linux x86_64），不代表雷达 SoC；MCU 上要用 DWT/PMU 实测。
跑法：
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/30_bench.py
"""
from __future__ import annotations

import os
import platform
import re
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "30_bench.c"


def gcc_version() -> str:
    out = subprocess.run(["gcc", "--version"], capture_output=True, text=True, check=True)
    return out.stdout.splitlines()[0]


def compile_c(opt_flag: str, out: Path) -> None:
    cmd = ["gcc", opt_flag, "-std=c11", "-w", "-o", str(out), str(SRC)]
    subprocess.run(cmd, check=True)


def run_bench(binary: Path) -> dict[str, tuple[float, float, float, float]]:
    out = subprocess.run([str(binary)], capture_output=True, text=True, check=True).stdout
    rows: dict[str, tuple[float, float, float, float]] = {}
    for line in out.splitlines()[1:]:
        name, *vals = line.split(",")
        rows[name] = tuple(float(v) for v in vals)  # type: ignore[assignment]
    return rows


def part_c(opt_flags: list[str]) -> dict[str, dict[str, tuple[float, float, float, float]]]:
    print("== C 微基准（min/median/mean/max，单位 us）==")
    results: dict[str, dict[str, tuple[float, float, float, float]]] = {}
    for flag in opt_flags:
        tag = flag.replace("-", "") or "O0"
        binp = Path(f"/tmp/radar30_bench_{tag}")
        compile_c(flag, binp)
        res = run_bench(binp)
        results[flag] = res
        print(f"-- gcc {flag} --")
        print(f"{'kernel':<16} {'min':>9} {'median':>9} {'mean':>9} {'max':>9}")
        for name, (mn, med, mean, mx) in res.items():
            print(f"{name:<16} {mn:9.1f} {med:9.1f} {mean:9.1f} {mx:9.1f}")
    # 逐项对比 -O0 与 -O3 中位数
    o0, o3 = results.get("-O0"), results.get("-O3")
    if o0 and o3:
        print("-- speedup (median, -O3 / -O0) --")
        for name in o0:
            print(f"{name:<16} {o0[name][1] / o3[name][1]:6.2f}x")
    # cache 访问模式比值
    for flag in opt_flags:
        r = results[flag]
        print(f"{flag:<4} sum_cols/sum_rows = {r['sum_cols_16M'][1] / r['sum_rows_16M'][1]:.2f}x, "
              f"ijk/blocked = {r['matmul_ijk'][1] / r['matmul_blocked'][1]:.2f}x")
    return results


def part_python() -> None:
    print("== Python/NumPy：向量化、预热与尾延迟 ==")
    n = 4096
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    xs = x.real.tolist()

    # 纯 Python 循环 vs NumPy
    t0 = time.perf_counter_ns()
    total = 0.0
    for _ in range(50):
        total = sum(v * v for v in xs)
    loop_us = (time.perf_counter_ns() - t0) / 50e3
    t0 = time.perf_counter_ns()
    for _ in range(200):
        total_np = float(np.sum(x.real ** 2))
    np_us = (time.perf_counter_ns() - t0) / 200e3
    print(f"sum-of-squares n={n}: python loop={loop_us:.1f} us, numpy={np_us:.1f} us, "
          f"speedup={loop_us / np_us:.1f}x (sink={total:.1f}/{total_np:.1f})")

    # FFT 预热：第一次调用 vs 稳态
    t_first = time.perf_counter_ns()
    _ = np.fft.fft(x)
    first_us = (time.perf_counter_ns() - t_first) / 1e3
    samples = []
    for _ in range(300):
        t0 = time.perf_counter_ns()
        _ = np.fft.fft(x)
        samples.append((time.perf_counter_ns() - t0) / 1e3)
    samples_sorted = sorted(samples)
    p50 = statistics.median(samples)
    p99 = samples_sorted[int(len(samples_sorted) * 0.99) - 1]
    print(f"fft n={n}: first={first_us:.1f} us, median={p50:.1f} us, "
          f"mean={statistics.mean(samples):.1f} us, p99={p99:.1f} us, max={max(samples):.1f} us")


def part_amdahl() -> None:
    print("== Amdahl：并行/加速分部占比决定上限 ==")
    print(f"{'p':>5} {'s=2':>8} {'s=4':>8} {'s=8':>8} {'s=16':>8}")
    for p in (0.5, 0.75, 0.9, 0.95, 0.99):
        vals = [1.0 / ((1.0 - p) + p / s) for s in (2, 4, 8, 16)]
        print(f"{p:5.2f} " + " ".join(f"{v:8.2f}" for v in vals))
    print("例：某雷达处理链 20 ms 帧预算，FFT 占 60% 时间。若 FFT 加速 4x，"
          "理论帧时间 = 20*(0.4 + 0.6/4) = 11.0 ms，而不是 5.0 ms。")


def main() -> None:
    print(f"host: {platform.platform()}  {platform.machine()}  cpu_count={os.cpu_count()}")
    print(f"python: {platform.python_version()}  numpy: {np.__version__}  gcc: {gcc_version()}")
    print("注意：以下耗时只代表本机 host，不能直接搬到 Cortex-R5F/C66x；MCU 侧需 DWT/PMU 实测。")
    print()
    part_c(["-O0", "-O2", "-O3"])
    print()
    part_python()
    print()
    part_amdahl()


if __name__ == "__main__":
    main()
