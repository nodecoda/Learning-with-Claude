"""Ch 04 — 广播规则、expand / repeat 与广播错误。

用法（仓库根目录）：
    .scratch/pytorch-env/bin/python ml/pytorch/code/04_02_broadcasting.py
"""
from __future__ import annotations

import torch


def main() -> None:
    print("-- 2D broadcast: (3, 1) + (1, 4) --")
    a = torch.arange(3).reshape(3, 1)
    b = torch.arange(4).reshape(1, 4)
    c = a + b
    print(f"a shape={tuple(a.shape)} stride={a.stride()}")
    print(f"b shape={tuple(b.shape)} stride={b.stride()}")
    print(f"c shape={tuple(c.shape)} stride={c.stride()}")
    print(c)

    print("\n-- broadcast_shapes --")
    print("(3, 1) + (1, 4) ->", torch.broadcast_shapes((3, 1), (1, 4)))
    print("(2, 3, 1) + (4,) ->", torch.broadcast_shapes((2, 3, 1), (4,)))
    print("(8, 1, 6, 1) + (7, 1, 5) ->", torch.broadcast_shapes((8, 1, 6, 1), (7, 1, 5)))
    try:
        torch.broadcast_shapes((2, 3), (3, 2))
    except Exception as exc:
        print(f"mismatch: {type(exc).__name__}: {exc}")

    print("\n-- expand: stride-0 view --")
    v = torch.tensor([1.0, 2.0, 3.0])
    v_storage = v.untyped_storage().data_ptr()
    e = v.expand(2, 3)
    print(f"v shape={tuple(v.shape)} stride={v.stride()}")
    print(f"e shape={tuple(e.shape)} stride={e.stride()}")
    print("shared_storage:", e.untyped_storage().data_ptr() == v_storage)
    print("e[0].data_ptr == e[1].data_ptr:",
          e[0].data_ptr() == e[1].data_ptr())
    print(e)
    print("expand(2, -1):", tuple(v.expand(2, -1).shape))
    target = torch.zeros(4, 3)
    print("expand_as(target):", tuple(v.expand_as(target).shape))
    bt = torch.broadcast_to(v, (2, 3))
    print("broadcast_to stride:", bt.stride())

    print("\n-- expand is not a copy --")
    v2 = torch.tensor([1.0, 2.0, 3.0])
    e2 = v2.expand(2, 3)
    e2[0, 0] = 9.0
    print("after e2[0, 0] = 9.0: v2 =", v2.tolist())
    print("e2 =")
    print(e2)
    try:
        e2 += 1
    except Exception as exc:
        print(f"e2 += 1 -> {type(exc).__name__}: {exc}")
    try:
        v2.expand(2, 4)
    except Exception as exc:
        print(f"expand(2, 4) -> {type(exc).__name__}: {exc}")

    print("\n-- repeat: materialized copy --")
    r = v.repeat(2, 1)
    print(f"r shape={tuple(r.shape)} stride={r.stride()}")
    print("shared_storage:", r.untyped_storage().data_ptr() == v.untyped_storage().data_ptr())
    r[0, 0] = 77.0
    print("after r[0, 0] = 77.0: r[0] =", r[0].tolist(), "v =", v.tolist())
    print("v.repeat(2, 2):")
    print(v.repeat(2, 2))

    print("\n-- in-place broadcast mismatch --")
    out = torch.zeros(2, 3)
    try:
        out += torch.arange(4)
    except Exception as exc:
        print(f"out += arange(4) -> {type(exc).__name__}: {exc}")

    print("\n-- implicit materialization --")
    p = torch.ones(512, 1)
    q = torch.ones(1, 512)
    z = p + q
    nbytes = z.numel() * z.element_size()
    print(f"z shape={tuple(z.shape)} numel={z.numel()} bytes={nbytes} ({nbytes / 1024:.0f} KiB)")
    print(f"p numel={p.numel()} q numel={q.numel()} z numel={z.numel()}")

    print("\n-- where with broadcast --")
    score = torch.tensor([[1.0, -1.0, 2.0], [-3.0, 0.5, 4.0]])
    threshold = torch.tensor([0.0, 1.0, 3.0])
    keep = (score > threshold).to(torch.float32)
    print("score > threshold:")
    print(score > threshold)
    print("keep (broadcast mask cast to float):")
    print(keep)


if __name__ == "__main__":
    main()
