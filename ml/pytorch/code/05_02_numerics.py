"""Ch 05 — 数值边界：整数回绕、浮点舍入、fp16 溢出、NaN/Inf、
float32_matmul_precision 与 CPU 上 fp16 matmul 的实测示例。

用法（仓库根目录）：
    .scratch/pytorch-env/bin/python ml/pytorch/code/05_02_numerics.py
"""
from __future__ import annotations

import statistics
import time

import torch


def main() -> None:
    torch.set_num_threads(4)

    print("-- integer overflow / wraparound --")
    i8 = torch.tensor([127], dtype=torch.int8)
    print("int8(127) + 1 =", (i8 + 1).item(), (i8 + 1).dtype)
    print("int8(100) + 200 =", (torch.tensor([100], dtype=torch.int8) + 200).item())
    u8 = torch.tensor([255], dtype=torch.uint8)
    print("uint8(255) + 1 =", (u8 + 1).item())
    i64max = torch.tensor([2**63 - 1], dtype=torch.int64)
    print("int64(max) + 1 =", (i64max + 1).item())
    try:
        torch.tensor([2**63], dtype=torch.int64)
    except Exception as exc:
        print(f"int64 literal 2**63: {type(exc).__name__}: {exc}")

    print("\n-- bool arithmetic --")
    t = torch.tensor([True, True])
    f = torch.tensor([True, False])
    print("bool + bool:", (t + f).tolist(), (t + f).dtype)
    print("bool * bool:", (t * f).tolist(), (t * f).dtype)
    print("bool + 1:", (t + 1).tolist(), (t + 1).dtype)

    print("\n-- integer division --")
    a = torch.tensor([7, -7, 7])
    b = torch.tensor([2, 2, -2])
    print("a / b:", (a / b).dtype, (a / b).tolist())
    print("a // b:", (a // b).dtype, (a // b).tolist())
    print("div rounding_mode='trunc':",
          torch.div(a, b, rounding_mode="trunc").tolist())
    print("div rounding_mode='floor':",
          torch.div(a, b, rounding_mode="floor").tolist())

    print("\n-- float32 vs float64 rounding --")
    s32 = torch.tensor(0.1) + torch.tensor(0.2)
    s64 = torch.tensor(0.1, dtype=torch.float64) + torch.tensor(0.2, dtype=torch.float64)
    print("float32 0.1 + 0.2 =", s32.item())
    print("float64 0.1 + 0.2 =", s64.item())
    print("float32 sum == tensor(0.3):", bool(s32 == torch.tensor(0.3)))
    print("sum.item() == Python 0.3:", s32.item() == 0.3)
    print("0.1 stored f32:", torch.tensor(0.1).item())
    print("0.1 stored f64:", torch.tensor(0.1, dtype=torch.float64).item())

    print("\n-- float16 / bfloat16 range and precision --")
    f16_max = torch.finfo(torch.float16).max
    big = torch.tensor([60000.0], dtype=torch.float16)
    print("f16 max:", f16_max, "60000 + 10000:",
          (big + torch.tensor([10000.0], dtype=torch.float16)).item())
    print("tensor([70000.0], f16):",
          torch.tensor([70000.0], dtype=torch.float16).item())
    print("f16 0.1 ->", torch.tensor([0.1], dtype=torch.float16).item())
    print("bf16 0.1 ->", torch.tensor([0.1], dtype=torch.bfloat16).item())
    print("bf16 max:", torch.finfo(torch.bfloat16).max)

    print("\n-- NaN / Inf --")
    print("sqrt(-1):", torch.sqrt(torch.tensor([-1.0])).item())
    print("log(0):", torch.log(torch.tensor([0.0])).item())
    vals = torch.tensor([0.0, 1.0, -1.0, float("nan"), float("inf")])
    print("isfinite:", torch.isfinite(vals).tolist())
    print("isnan:", torch.isnan(vals).tolist())
    print("isinf:", torch.isinf(vals).tolist())
    nan = torch.tensor(float("nan"))
    print("nan == nan:", bool(nan == nan), "nan != nan:", bool(nan != nan))

    print("\n-- .item() --")
    scalar = torch.tensor(3.14)
    print("tensor(3.14).item() =", scalar.item())
    print("type:", type(scalar.item()).__name__)
    try:
        torch.tensor([1.0, 2.0]).item()
    except Exception as exc:
        print(f"2-element .item(): {type(exc).__name__}: {exc}")

    print("\n-- float32_matmul_precision on CPU --")
    torch.manual_seed(0)
    ma = torch.randn(512, 512)
    mb = torch.randn(512, 512)
    reference = None
    for mode in ("highest", "high", "medium"):
        torch.set_float32_matmul_precision(mode)
        out = ma @ mb
        if reference is None:
            reference = out
        print(
            f"{mode:7s} get={torch.get_float32_matmul_precision():7s} "
            f"equal_to_highest={torch.equal(out, reference)} "
            f"max_abs_diff={(out - reference).abs().max().item():.3e}"
        )
    torch.set_float32_matmul_precision("highest")

    print("\n-- fp16 vs fp32 matmul on CPU (示例计时) --")
    torch.manual_seed(0)
    a32 = torch.randn(256, 256)
    b32 = torch.randn(256, 256)
    a16 = a32.half()
    b16 = b32.half()
    for name, aa, bb in (("float32", a32, b32), ("float16", a16, b16)):
        for _ in range(2):
            aa @ bb
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            out = aa @ bb
            times.append((time.perf_counter() - t0) * 1000.0)
        print(f"{name:7s} median={statistics.median(times):7.2f} ms dtype={out.dtype}")

    print("\n-- set_default_dtype is process-global --")
    print("default before:", torch.get_default_dtype())
    torch.set_default_dtype(torch.float64)
    try:
        print("ones(2):", torch.ones(2).dtype)
        print("tensor([0.1]):", torch.tensor([0.1]).dtype)
        print("arange(3):", torch.arange(3).dtype)
    finally:
        torch.set_default_dtype(torch.float32)
    print("default after restore:", torch.get_default_dtype())


if __name__ == "__main__":
    main()
