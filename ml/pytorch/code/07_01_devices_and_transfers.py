"""Ch 07 — 设备对象、`.to()` 与 CPU 上可实测的设备语义。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/07_01_devices_and_transfers.py
"""
from __future__ import annotations

import torch


def show_device_objects() -> None:
    for spec in ("cpu", "cpu:0", "cuda", "cuda:0", "meta"):
        d = torch.device(spec)
        print(f"torch.device({spec!r}): type={d.type!r} index={d.index!r} str={str(d)!r}")
    print(
        "device('cpu') == device('cpu:0'):",
        torch.device("cpu") == torch.device("cpu:0"),
    )


def show_to_semantics() -> None:
    x = torch.tensor([1.0, 2.0])
    print("x.device:", x.device, "x.dtype:", x.dtype)

    same_device = x.to("cpu")
    print("x.to('cpu') is x:", same_device is x)
    print("x.cpu() is x:", x.cpu() is x)
    print("x.to(torch.device('cpu')) is x:", x.to(torch.device("cpu")) is x)
    print("x.to('cpu', non_blocking=True) is x:", x.to("cpu", non_blocking=True) is x)

    to_f64 = x.to(torch.float64)
    print(
        "x.to(float64) is x:",
        to_f64 is x,
        "-> dtype:",
        to_f64.dtype,
        "same storage:",
        to_f64.data_ptr() == x.data_ptr(),
    )

    copied = x.to("cpu", copy=True)
    print(
        "x.to('cpu', copy=True) is x:",
        copied is x,
        "same storage:",
        copied.data_ptr() == x.data_ptr(),
    )

    indexed = x.to("cpu:0")
    print(
        "x.to('cpu:0') is x:",
        indexed is x,
        "device:",
        indexed.device,
        "same storage:",
        indexed.data_ptr() == x.data_ptr(),
    )

    target = torch.tensor([1, 2], dtype=torch.int64)
    converted = x.to(target)
    print("x.to(other_tensor):", converted.dtype, converted.device)

    grad_x = torch.tensor([1.0, 2.0], requires_grad=True)
    print("float->int drops requires_grad:", grad_x.to(torch.int64).requires_grad)


def show_default_device() -> None:
    print("initial default device:", torch.tensor([1.0]).device)
    try:
        torch.set_default_device("meta")
        print("default after set_default_device('meta'):", torch.ones(2).device)
    finally:
        torch.set_default_device("cpu")
    print("default after reset to 'cpu':", torch.ones(1).device)

    try:
        torch.set_default_device("bogus")
    except Exception as exc:  # noqa: BLE001 - 演示真实异常类型与消息
        print("set_default_device('bogus') ->", type(exc).__name__, ":", exc)
    finally:
        torch.set_default_device(None)

    try:
        torch.set_default_device("cuda")
        try:
            torch.ones(2)
        except Exception as exc:  # noqa: BLE001
            print("create tensor under default cuda ->", type(exc).__name__, ":", exc)
    finally:
        torch.set_default_device("cpu")


def show_meta_and_pin() -> None:
    x = torch.tensor([1.0, 2.0])
    meta = x.to("meta")
    print("meta.device:", meta.device, "is_meta:", meta.is_meta, "data_ptr:", meta.data_ptr())
    try:
        meta.to("cpu")
    except Exception as exc:  # noqa: BLE001
        print("meta.to('cpu') ->", type(exc).__name__, ":", exc)
    try:
        meta.tolist()
    except Exception as exc:  # noqa: BLE001
        print("meta.tolist() ->", type(exc).__name__, ":", exc)

    print("x.is_pinned():", x.is_pinned())
    try:
        x.pin_memory()
    except Exception as exc:  # noqa: BLE001
        print("x.pin_memory() ->", type(exc).__name__, ":", exc)
    try:
        torch.empty(2, pin_memory=True)
    except Exception as exc:  # noqa: BLE001
        print("torch.empty(2, pin_memory=True) ->", type(exc).__name__, ":", exc)


def show_accelerator_api() -> None:
    print("torch.accelerator.is_available():", torch.accelerator.is_available())
    print("torch.accelerator.device_count():", torch.accelerator.device_count())
    print("torch.accelerator.current_accelerator():", torch.accelerator.current_accelerator())
    for name in ("synchronize", "current_stream", "memory_allocated"):
        try:
            getattr(torch.accelerator, name)()
        except Exception as exc:  # noqa: BLE001
            print(f"torch.accelerator.{name}() ->", type(exc).__name__, ":", exc)


def main() -> None:
    print("== device objects ==")
    show_device_objects()
    print("== .to() semantics ==")
    show_to_semantics()
    print("== default device ==")
    show_default_device()
    print("== meta device and pin_memory ==")
    show_meta_and_pin()
    print("== torch.accelerator ==")
    show_accelerator_api()


if __name__ == "__main__":
    main()
