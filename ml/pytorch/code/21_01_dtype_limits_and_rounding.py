"""Ch 21 — 低精度 dtype 的表示范围、舍入、溢出与 FP8 CPU 边界。

用法：
    .scratch/pytorch-env/bin/python ml/pytorch/code/21_01_dtype_limits_and_rounding.py
"""
from __future__ import annotations

import warnings

import torch


def main() -> None:
    print("== torch.finfo ==")
    for name in (
        "float64",
        "float32",
        "float16",
        "bfloat16",
        "float8_e4m3fn",
        "float8_e5m2",
    ):
        info = torch.finfo(getattr(torch, name))
        print(
            f"{name:>16}: bits={info.bits:>2} eps={info.eps:<12.6g} "
            f"max={info.max:<12.6g} tiny={info.tiny:<12.6g}"
        )

    print("== rounding near 1.0 ==")
    for value in (1.0, 1.001, 1.0039, 1.004, 1.01, 1.015, 16777216.0):
        source = torch.tensor(value, dtype=torch.float32)
        bf16 = source.to(torch.bfloat16).float().item()
        fp16 = source.to(torch.float16).float().item()
        print(f"{value:>12g} -> bf16={bf16:<14.8g} fp16={fp16:<14.8g}")

    a_bf16 = torch.tensor(1.0, dtype=torch.bfloat16)
    b_bf16 = torch.tensor(0.004, dtype=torch.bfloat16)
    a_fp32 = torch.tensor(1.0, dtype=torch.float32)
    b_fp32 = torch.tensor(0.004, dtype=torch.float32)
    print("bf16 1.0 + 0.004:", (a_bf16 + b_bf16).float().item())
    print("fp32 1.0 + 0.004:", (a_fp32 + b_fp32).item())

    print("== fp16 overflow and underflow ==")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        overflow = torch.tensor(65504.0, dtype=torch.float16) * 2
        print("fp16 65504 * 2:", overflow.item(), "warnings:", len(caught))
    print("fp32 65504 * 2:", (torch.tensor(65504.0) * 2).item())
    print(
        "1e-39 cast:",
        "fp16=", torch.tensor(1e-39, dtype=torch.float16).item(),
        "bf16=", torch.tensor(1e-39, dtype=torch.bfloat16).item(),
    )

    print("== float8 on CPU ==")
    values = torch.tensor([0.0, 0.5, 1.0, 2.0, 448.0], dtype=torch.float32)
    for name in ("float8_e4m3fn", "float8_e5m2"):
        dtype = getattr(torch, name)
        quantized = values.to(dtype)
        print(name, "cast round-trip:", quantized.float().tolist())
        for op_name, fn in (
            ("add", lambda q=quantized: q + q),
            ("matmul", lambda q=quantized: q @ q),
        ):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - 记录真实 CPU 缺失实现
                first_line = str(exc).splitlines()[0]
                print(f"{name} {op_name}: {type(exc).__name__}: {first_line}")

    print("== float8 autocast on CPU ==")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.autocast(device_type="cpu", dtype=torch.float8_e4m3fn):
            enabled = torch.is_autocast_enabled("cpu")
            out = values[:4].reshape(2, 2) @ values[:4].reshape(2, 2)
        first_warning = str(caught[0].message).splitlines()[0] if caught else "none"
        print(
            "autocast_enabled=", enabled,
            "out_dtype=", out.dtype,
            "warnings=", len(caught),
            "first_warning=", first_warning,
        )

    print("== set_float32_matmul_precision on CPU (512x512) ==")
    torch.manual_seed(0)
    a = torch.randn(512, 512)
    b = torch.randn(512, 512)
    reference = (a.double() @ b.double()).float()
    for mode in ("highest", "high", "medium"):
        torch.set_float32_matmul_precision(mode)
        out = a @ b
        diff = (out - reference).abs()
        print(
            f"{mode:>7}: max_abs_diff={diff.max().item():.9g} "
            f"mean_abs_diff={diff.mean().item():.9g}"
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.set_float32_matmul_precision("invalid")
        message = str(caught[0].message) if caught else "no warning"
        print("invalid mode:", torch.get_float32_matmul_precision(), "warning:", message)
    torch.set_float32_matmul_precision("highest")


if __name__ == "__main__":
    main()
