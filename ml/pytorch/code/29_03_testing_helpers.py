"""Ch 29 — torch.testing.assert_close vs torch.allclose、默认容差与 make_tensor。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/29_03_testing_helpers.py
"""
from __future__ import annotations

import torch


def main() -> None:
    print("allclose doc signature line:")
    print(" ", (torch.allclose.__doc__ or "").strip().splitlines()[0])

    print("== shape broadcast ==")
    a = torch.ones(2, 2)
    b = torch.ones(1)
    print("allclose((2,2), (1)):", torch.allclose(a, b))
    try:
        torch.testing.assert_close(a, b)
    except AssertionError as exc:
        print("assert_close shape:", str(exc).splitlines()[0])

    print("== tolerance boundary near 1.0 ==")
    a = torch.tensor([1.0])
    b = torch.tensor([1.000011])
    print("diff:", (b - a).item())
    print("allclose:", torch.allclose(a, b))
    try:
        torch.testing.assert_close(a, b)
        print("assert_close: passed")
    except AssertionError as exc:
        print("assert_close failed:", [line for line in str(exc).splitlines() if "allowed" in line])

    print("== dtype mismatch ==")
    integer = torch.tensor([1, 2, 3])
    floating = torch.tensor([1.0, 2.0, 3.0])
    try:
        torch.allclose(integer, floating)
    except Exception as exc:  # noqa: BLE001
        print("allclose:", type(exc).__name__, exc)
    try:
        torch.testing.assert_close(integer, floating)
    except AssertionError as exc:
        print("assert_close:", str(exc).splitlines()[0])

    print("== NaN ==")
    nan1 = torch.tensor([float("nan")])
    nan2 = torch.tensor([float("nan")])
    print("allclose default:", torch.allclose(nan1, nan2))
    try:
        torch.testing.assert_close(nan1, nan2)
    except AssertionError as exc:
        print("assert_close default:", str(exc).splitlines()[0])
    torch.testing.assert_close(nan1, nan2, equal_nan=True)
    print("assert_close equal_nan=True: passed")

    print("== partial tolerance ==")
    try:
        torch.testing.assert_close(a, b, rtol=1e-3)
    except Exception as exc:  # noqa: BLE001
        print(type(exc).__name__, exc)

    print("== default tolerances revealed by failures ==")
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        base = torch.ones(3, dtype=dtype)
        other = base + 0.25
        try:
            torch.testing.assert_close(base, other)
        except AssertionError as exc:
            import re

            limits = re.findall(r"\(up to ([^)]+) allowed\)", str(exc))
            print(dtype, "->", limits)

    print("== torch.testing.make_tensor ==")
    torch.manual_seed(0)
    t = torch.testing.make_tensor((2, 3), dtype=torch.float32, device="cpu")
    print("float:\n", t)
    i = torch.testing.make_tensor((2, 3), dtype=torch.int64, device="cpu", low=-2, high=3)
    print("int low=-2 high=3:\n", i)
    nc = torch.testing.make_tensor((2, 3), dtype=torch.float32, device="cpu", noncontiguous=True)
    print("noncontiguous stride:", nc.stride(), "is_contiguous:", nc.is_contiguous())
    torch.manual_seed(7)
    t1 = torch.testing.make_tensor((2, 2), dtype=torch.float32, device="cpu")
    torch.manual_seed(7)
    t2 = torch.testing.make_tensor((2, 2), dtype=torch.float32, device="cpu")
    print("same manual_seed reproduces:", torch.equal(t1, t2))


if __name__ == "__main__":
    main()
