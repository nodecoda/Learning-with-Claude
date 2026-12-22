"""Ch 06 — stride、contiguity、view / reshape / contiguous、detach 与 as_strided。

用法（仓库根目录）：
    .scratch/pytorch-env/bin/python ml/pytorch/code/06_01_views_and_contiguity.py
"""
from __future__ import annotations

import torch


def main() -> None:
    x = torch.arange(12).reshape(3, 4)
    x_storage = x.untyped_storage().data_ptr()
    print("x:")
    print(x)
    print(f"shape={tuple(x.shape)} stride={x.stride()} "
          f"contiguous={x.is_contiguous()} offset={x.storage_offset()}")
    print(f"storage_ptr={x_storage} storage_bytes={x.untyped_storage().nbytes()}")

    print("\n-- transpose / permute / T: strides, same storage --")
    try:
        torch.zeros(2, 3, 4).t()
    except Exception as exc:
        print(f"t() on 3D: {type(exc).__name__}: {exc}")
    t = x.t()
    p = x.permute(1, 0)
    print("x.t():", tuple(t.shape), t.stride(), "contiguous=", t.is_contiguous())
    print("x.permute(1, 0):", tuple(p.shape), p.stride())
    print("shared_storage:", t.untyped_storage().data_ptr() == x_storage)
    print("t.T contiguous:", t.T.is_contiguous(), t.T.stride())
    print("t.tolist() first row:", t[0].tolist())

    print("\n-- view on non-contiguous fails --")
    try:
        t.view(-1)
    except Exception as exc:
        print(f"t.view(-1): {type(exc).__name__}: {exc}")
    r = t.reshape(-1)
    print("t.reshape(-1):", r.shape, r.stride(),
          "copied=", r.untyped_storage().data_ptr() != x_storage)
    print(r.tolist())
    c = t.contiguous()
    print("t.contiguous():", tuple(c.shape), c.stride(),
          "contiguous=", c.is_contiguous(),
          "copied=", c.untyped_storage().data_ptr() != x_storage)
    print(c)

    print("\n-- view / reshape on contiguous tensor share storage --")
    v = x.view(2, 6)
    r0 = x.reshape(2, 6)
    print("x.view(2, 6):", tuple(v.shape), v.stride(),
          "shared=", v.untyped_storage().data_ptr() == x_storage)
    print("x.reshape(2, 6):", tuple(r0.shape), r0.stride(),
          "shared=", r0.untyped_storage().data_ptr() == x_storage)
    print("x.view(-1):", tuple(x.view(-1).shape), "x.view(4, -1):", tuple(x.view(4, -1).shape))

    print("\n-- contiguous is idempotent / returns self when already contiguous --")
    c2 = x.contiguous()
    c3 = c.contiguous()
    print("x.contiguous() is x:", c2 is x)
    print("t.contiguous() is t:", c.contiguous() is t)
    print("c.contiguous() is c:", c3 is c)
    print("t.contiguous() stride:", t.contiguous().stride())

    print("\n-- squeeze / unsqueeze / flatten --")
    s = torch.arange(4).reshape(1, 2, 2)
    print("s:", tuple(s.shape), s.stride())
    print("squeeze():", tuple(s.squeeze().shape))
    print("squeeze(0):", tuple(s.squeeze(0).shape))
    print("squeeze(1):", tuple(s.squeeze(1).shape))
    print("unsqueeze(0):", tuple(s.unsqueeze(0).shape), s.unsqueeze(0).stride())
    print("flatten():", tuple(x.flatten().shape),
          "shared=", x.flatten().untyped_storage().data_ptr() == x_storage)
    print("t.flatten():", tuple(t.flatten().shape),
          "shared=", t.flatten().untyped_storage().data_ptr() == x_storage)
    try:
        s.squeeze(5)
    except Exception as exc:
        print(f"squeeze(5): {type(exc).__name__}: {exc}")

    print("\n-- select / narrow are views --")
    sel = x.select(0, 1)
    nar = x.narrow(1, 1, 2)
    print("x.select(0, 1):", tuple(sel.shape), sel.stride(),
          "offset=", sel.storage_offset(),
          "shared=", sel.untyped_storage().data_ptr() == x_storage)
    print("x.narrow(1, 1, 2):", tuple(nar.shape), nar.stride(),
          "offset=", nar.storage_offset(),
          "shared=", nar.untyped_storage().data_ptr() == x_storage)

    print("\n-- detach shares storage; .data bypasses version counter --")
    y = torch.tensor([1.0, 2.0], requires_grad=True)
    out = (y * y).sum()
    d = y.detach()
    print("detach shares storage:", d.untyped_storage().data_ptr() == y.untyped_storage().data_ptr())
    print("d.requires_grad:", d.requires_grad)
    d[0] = 5.0
    print("after d[0] = 5.0: y =", y.tolist(), "y._version =", y._version)
    try:
        out.backward()
    except Exception as exc:
        print(f"backward after detach write: {type(exc).__name__}: {str(exc).splitlines()[0]}")

    y2 = torch.tensor([1.0, 2.0], requires_grad=True)
    out2 = (y2 * y2).sum()
    y2.data[0] = 5.0
    print("after y2.data[0] = 5.0: y2 =", y2.tolist(), "y2._version =", y2._version)
    out2.backward()
    print("backward after .data write succeeded; y2.grad =", y2.grad.tolist())

    print("\n-- as_strided --")
    base = torch.arange(6)
    view = base.as_strided((2, 3), (3, 1))
    print("base.as_strided((2, 3), (3, 1)):")
    print(view)
    print("shared=", view.untyped_storage().data_ptr() == base.untyped_storage().data_ptr())
    overlap = base.as_strided((2, 2), (1, 1), storage_offset=1)
    print("overlap as_strided((2, 2), (1, 1), offset=1):")
    print(overlap)
    try:
        base.as_strided((4,), (1,), storage_offset=4)
    except Exception as exc:
        print(f"out of bounds: {type(exc).__name__}: {exc}")

    print("\n-- empty_strided --")
    es = torch.empty_strided((2, 3), (1, 2))
    print("shape=", tuple(es.shape), "stride=", es.stride(),
          "contiguous=", es.is_contiguous())

    print("\n-- contiguity edge cases --")
    empty = torch.empty(0, 3)
    print("empty(0, 3): shape=", tuple(empty.shape), "stride=", empty.stride(),
          "contiguous=", empty.is_contiguous())
    print("(2, 1, 4) stride (4, 77, 1) contiguous:",
          torch.empty_strided((2, 1, 4), (4, 77, 1)).is_contiguous())
    print("(2, 1, 4) stride (99, 77, 1) contiguous:",
          torch.empty_strided((2, 1, 4), (99, 77, 1)).is_contiguous())

    print("\n-- view(dtype): reinterpret bytes --")
    iv = torch.arange(4)
    fv = iv.view(torch.float32)
    print("int64(4) -> float32:", tuple(fv.shape), fv.dtype)
    print(fv.tolist())


if __name__ == "__main__":
    main()
