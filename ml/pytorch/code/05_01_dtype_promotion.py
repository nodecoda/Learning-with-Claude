"""Ch 05 — dtype 家族、tensor 构造时的 dtype 猜测、类型提升与 cast。

用法（仓库根目录）：
    .scratch/pytorch-env/bin/python ml/pytorch/code/05_01_dtype_promotion.py
"""
from __future__ import annotations

import torch


def main() -> None:
    print("-- dtype inventory --")
    dtypes = [
        torch.float32,
        torch.float64,
        torch.float16,
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.bool,
        torch.complex64,
        torch.complex128,
    ]
    for dt in dtypes:
        t = torch.empty(0, dtype=dt)
        print(
            f"{str(dt):22s} itemsize={t.element_size()} "
            f"floating={dt.is_floating_point} complex={dt.is_complex} "
            f"signed={dt.is_signed}"
        )

    print("\n-- finfo / iinfo --")
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        info = torch.finfo(dt)
        print(
            f"{str(dt):16s} max={info.max:g} min={info.min:g} "
            f"eps={info.eps:g} smallest_normal={info.smallest_normal:g} "
            f"resolution={info.resolution:g}"
        )
    f8 = torch.finfo(torch.float8_e4m3fn)
    print(f"float8_e4m3fn     max={f8.max:g} min={f8.min:g} eps={f8.eps:g}")
    for dt in (torch.int8, torch.uint8, torch.int64):
        info = torch.iinfo(dt)
        print(f"{str(dt):16s} min={info.min} max={info.max} bits={info.bits}")

    print("\n-- tensor() dtype guessing --")
    cases = [
        ("tensor([1, 2])", torch.tensor([1, 2])),
        ("tensor([1, 2.0])", torch.tensor([1, 2.0])),
        ("tensor([True, False])", torch.tensor([True, False])),
        ("tensor([])", torch.tensor([])),
        ("tensor(1)", torch.tensor(1)),
        ("tensor(1.0)", torch.tensor(1.0)),
        ("arange(3)", torch.arange(3)),
        ("zeros(2)", torch.zeros(2)),
    ]
    for label, t in cases:
        print(f"{label:24s} -> {t.dtype}")

    print("\n-- promote_types (dtype pairs) --")
    pairs = [
        (torch.float32, torch.float64),
        (torch.float16, torch.bfloat16),
        (torch.int32, torch.int64),
        (torch.int32, torch.float32),
        (torch.int64, torch.float16),
        (torch.bool, torch.uint8),
        (torch.complex64, torch.float64),
        (torch.float32, torch.complex64),
    ]
    for a, b in pairs:
        print(f"promote_types({str(a):16s}, {str(b):16s}) -> {torch.promote_types(a, b)}")

    print("\n-- result_type (tensors / scalars / 0-dim) --")
    f32 = torch.tensor([1.0, 2.0], dtype=torch.float32)
    f16 = torch.tensor([1.0, 2.0], dtype=torch.float16)
    i32 = torch.tensor([1, 2], dtype=torch.int32)
    i64 = torch.tensor([1, 2], dtype=torch.int64)
    s_float64 = torch.tensor(0.1, dtype=torch.float64)
    show = [
        ("result_type(f32, f64)", torch.result_type(f32, f32.to(torch.float64))),
        ("result_type(f32, i64 tensor)", torch.result_type(f32, i64)),
        ("result_type(f32, 1.0)", torch.result_type(f32, 1.0)),
        ("result_type(f32, 1)", torch.result_type(f32, 1)),
        ("result_type(i32, 1.5)", torch.result_type(i32, 1.5)),
        ("result_type(i32, f16 tensor)", torch.result_type(i32, f16)),
        ("result_type(f16, 0.1)", torch.result_type(f16, 0.1)),
        ("result_type(f16, 0-dim f64)", torch.result_type(f16, s_float64)),
        ("result_type(bool, 1)", torch.result_type(torch.tensor([True]), 1)),
    ]
    for label, dt in show:
        print(f"{label:30s} -> {dt}")

    print("\n-- concrete promotion behavior --")
    print("f32 + 1.0:", (f32 + 1.0).dtype, (f32 + 1.0).tolist())
    print("f16 + 0.1:", (f16 + 0.1).dtype, (f16 + 0.1).tolist())
    print("f16 + 0-dim f64:", (f16 + s_float64).dtype, (f16 + s_float64).tolist())
    print("f16 0-dim + f64 0-dim:",
          (torch.tensor(1.0, dtype=torch.float16) + s_float64).dtype)
    print("i32 + 1.5:", (i32 + 1.5).dtype, (i32 + 1.5).tolist())
    print("i32 + f16 tensor:", (i32 + f16).dtype)
    print("bool + 1:", (torch.tensor([True]) + 1).dtype,
          (torch.tensor([True]) + 1).tolist())
    print("bool + 1.0:", (torch.tensor([True]) + 1.0).dtype)

    print("\n-- casts --")
    x = torch.tensor([1.9, -1.9, 0.5])
    print("x:", x.tolist(), x.dtype)
    print("x.to(int64):", x.to(torch.int64).tolist(), x.to(torch.int64).dtype)
    print("x.int():", x.int().tolist())
    print("x.bool():", x.bool().tolist())
    print("x.to(float64):", x.to(torch.float64).dtype)
    print("x.float():", x.float().dtype, "same object:", x.float() is x)
    print("x.half():", x.half().dtype, "x.bfloat16():", x.bfloat16().dtype)
    print("x.half() is x:", x.half() is x)
    print("tensor([300]).to(int8):", torch.tensor([300]).to(torch.int8).tolist())
    print("tensor([130]).to(int8):", torch.tensor([130]).to(torch.int8).tolist())
    print("tensor([127.9]).to(int8):", torch.tensor([127.9]).to(torch.int8).tolist())
    print("tensor([0.1], f16):", torch.tensor([0.1], dtype=torch.float16).item())
    print("tensor([0.1], bf16):", torch.tensor([0.1], dtype=torch.bfloat16).item())
    print("float8 500 ->", torch.tensor([500.0]).to(torch.float8_e4m3fn).item())
    print("float8 1.1 ->", torch.tensor([1.1]).to(torch.float8_e4m3fn).item())
    f8 = torch.tensor([1.0, 2.0]).to(torch.float8_e4m3fn)
    print("float8 .float():", f8.float().tolist())
    try:
        f8 + f8
    except Exception as exc:
        print(f"float8 add on CPU: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
