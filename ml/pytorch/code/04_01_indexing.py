"""Ch 04 — 索引语义：basic view、advanced copy、mask 与 where。

用法（仓库根目录）：
    .scratch/pytorch-env/bin/python ml/pytorch/code/04_01_indexing.py
"""
from __future__ import annotations

import warnings

import torch


def main() -> None:
    x = torch.arange(12).reshape(3, 4)
    print("x:")
    print(x)
    print(f"x shape={tuple(x.shape)} stride={x.stride()} offset={x.storage_offset()}")
    x_storage = x.untyped_storage().data_ptr()
    print(f"x storage_ptr={x_storage} nbytes={x.untyped_storage().nbytes()}")

    print("\n-- basic indexing: views --")
    row = x[1]
    col = x[:, 1]
    sub = x[1:, 2:]
    for name, t in [("x[1]", row), ("x[:, 1]", col), ("x[1:, 2:]", sub)]:
        print(
            f"{name:10s} shape={tuple(t.shape)} stride={t.stride()} "
            f"offset={t.storage_offset()} shared_storage="
            f"{t.untyped_storage().data_ptr() == x_storage}"
        )
    print("x[1]:", row.tolist())
    print("x[:, 1]:", col.tolist())
    print("x[1:, 2:]:", sub.tolist())

    print("\n-- None / Ellipsis / negative --")
    print("x[None, :, 1:3].shape:", tuple(x[None, :, 1:3].shape))
    print("x[..., -1]:", x[..., -1].tolist())
    scalar = x[-1, -2]
    print("x[-1, -2]:", scalar.item(), "ndim=", scalar.ndim, "shape=", tuple(scalar.shape))

    print("\n-- advanced indexing: copies --")
    rows = torch.tensor([0, 2])
    adv = x[rows]
    print("x[rows]:")
    print(adv)
    print(
        f"adv shape={tuple(adv.shape)} contiguous={adv.is_contiguous()} "
        f"shared_storage={adv.untyped_storage().data_ptr() == x_storage}"
    )
    adv[0, 0] = 999
    print("after adv[0, 0] = 999, x[0, 0] =", x[0, 0].item())

    mask = x > 5
    picked = x[mask]
    print("mask dtype:", mask.dtype, "mask numel:", mask.numel())
    print("x[x > 5]:", picked.tolist(), "dtype:", picked.dtype)
    print(
        "masked copy shared_storage:",
        picked.untyped_storage().data_ptr() == x_storage,
    )

    print("\n-- mixed basic + advanced --")
    print("x[rows, 1]:", x[rows, 1].tolist())
    print("x[1:, rows].shape:", tuple(x[1:, rows].shape))
    x3 = torch.arange(24).reshape(2, 3, 4)
    idx0 = torch.tensor([0, 1])
    idx2 = torch.tensor([1, 2])
    print("x3[idx0, :, idx2].shape:", tuple(x3[idx0, :, idx2].shape))
    print("x3[[0, 1], :, [1, 2]]:")
    print(x3[[0, 1], :, [1, 2]])

    print("\n-- indexing errors --")
    for label, fn in [
        ("int tensors shape mismatch", lambda: x[[0, 1], [0, 1, 2]]),
        ("bool mask shape mismatch", lambda: x[torch.tensor([True, False])]),
        ("float tensor index", lambda: x[torch.tensor([0.0, 1.0])]),
        ("index out of bounds", lambda: x[torch.tensor([0, 12])]),
    ]:
        try:
            fn()
        except Exception as exc:
            print(f"{label}: {type(exc).__name__}: {exc}")

    print("\n-- uint8 mask deprecation --")
    flat = torch.arange(6)
    uint8_mask = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.uint8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out_u8 = flat[uint8_mask]
    print("flat[uint8_mask]:", out_u8.tolist())
    for w in caught:
        print("warning:", str(w.message).splitlines()[0])

    print("\n-- integer index dtypes --")
    for dt in (torch.int8, torch.int16, torch.int32, torch.int64):
        try:
            res = flat[torch.tensor([0, 1], dtype=dt)].tolist()
            print(f"{dt}: ok {res}")
        except Exception as exc:
            print(f"{dt}: {type(exc).__name__}: {exc}")

    print("\n-- index_select / gather / where --")
    src = torch.arange(12).reshape(3, 4)
    print("index_select rows [2, 0]:")
    print(torch.index_select(src, 0, torch.tensor([2, 0])))
    gidx = torch.tensor([[0, 2], [1, 3], [0, 3]])
    print("gather(dim=1):")
    print(torch.gather(src, 1, gidx))
    a = torch.tensor([1.0, -2.0, 3.0])
    print("where(a > 0, a, 0):", torch.where(a > 0, a, 0.0).tolist())
    print("where(a > 0, 1.0, -1.0):", torch.where(a > 0, 1.0, -1.0).tolist())
    try:
        torch.where(a, 0.0, 1.0)
    except Exception as exc:
        print(f"float condition: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
