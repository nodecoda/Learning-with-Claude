"""Ch 06 — memory format：channels_last / channels_last_3d 与 contiguous 变体。

用法（仓库根目录）：
    .scratch/pytorch-env/bin/python ml/pytorch/code/06_02_memory_formats.py
"""
from __future__ import annotations

import torch


def main() -> None:
    torch.manual_seed(0)
    nchw = torch.randn(2, 3, 4, 5)
    print("-- NCHW default (contiguous_format) --")
    print("shape=", tuple(nchw.shape), "stride=", nchw.stride())
    print("is_contiguous():", nchw.is_contiguous())
    print("is_contiguous(channels_last):",
          nchw.is_contiguous(memory_format=torch.channels_last))
    print("nbytes:", nchw.numel() * nchw.element_size())

    print("\n-- convert to channels_last --")
    cl = nchw.contiguous(memory_format=torch.channels_last)
    print("cl stride=", cl.stride())
    print("is_contiguous():", cl.is_contiguous())
    print("is_contiguous(channels_last):",
          cl.is_contiguous(memory_format=torch.channels_last))
    print("copied:", cl.untyped_storage().data_ptr() != nchw.untyped_storage().data_ptr())
    print("same values:", torch.equal(nchw, cl))

    print("\n-- idempotence and copies --")
    cl2 = cl.contiguous(memory_format=torch.channels_last)
    print("cl.contiguous(memory_format=channels_last) is cl:", cl2 is cl)
    cl_nchw = cl.contiguous()
    print("cl.contiguous() stride:", cl_nchw.stride(),
          "copied:", cl_nchw.untyped_storage().data_ptr() != cl.untyped_storage().data_ptr())
    to_cl = nchw.to(memory_format=torch.channels_last)
    print("nchw.to(cl) stride:", to_cl.stride(),
          "copied:", to_cl.untyped_storage().data_ptr() != nchw.untyped_storage().data_ptr())
    to_preserve = cl.to(memory_format=torch.preserve_format)
    print("cl.to(preserve) is cl:", to_preserve is cl)

    print("\n-- empty_like honors memory_format --")
    like_cl = torch.empty_like(nchw, memory_format=torch.channels_last)
    print("empty_like(cl) stride:", like_cl.stride())

    print("\n-- view / reshape / flatten on channels_last --")
    try:
        cl.view(-1)
    except Exception as exc:
        print(f"cl.view(-1): {type(exc).__name__}: {exc}")
    r = cl.reshape(-1)
    print("cl.reshape(-1):", tuple(r.shape),
          "copied:", r.untyped_storage().data_ptr() != cl.untyped_storage().data_ptr())
    f = cl.flatten()
    print("cl.flatten():", tuple(f.shape),
          "copied:", f.untyped_storage().data_ptr() != cl.untyped_storage().data_ptr())

    print("\n-- contiguous(memory_format=preserve_format) --")
    try:
        cl.contiguous(memory_format=torch.preserve_format)
    except Exception as exc:
        print(f"cl.contiguous(preserve_format): {type(exc).__name__}: {exc}")

    print("\n-- channels_last_3d --")
    vol = torch.randn(2, 3, 4, 5, 6)
    cl3 = vol.contiguous(memory_format=torch.channels_last_3d)
    print("stride:", cl3.stride())
    print("is_contiguous():", cl3.is_contiguous())
    print("is_contiguous(channels_last_3d):",
          cl3.is_contiguous(memory_format=torch.channels_last_3d))


if __name__ == "__main__":
    main()
