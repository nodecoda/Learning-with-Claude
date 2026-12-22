"""Ch 07 — CPU-only build 上的 CUDA 能力探测与真实报错。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/07_02_cuda_error_probes.py

本脚本在无 GPU / CPU-only wheel 上也能直接运行，用真实异常说明
「编译期没有 CUDA backend」与「运行期没有可用 GPU」两类边界。
"""
from __future__ import annotations

import torch


def probe(label: str, fn) -> None:
    try:
        value = fn()
    except Exception as exc:  # noqa: BLE001 - 演示真实异常类型与消息
        print(f"{label}: {type(exc).__name__}: {exc}")
    else:
        print(f"{label}: OK -> {value!r}")


def main() -> None:
    print("== build-level capability ==")
    print("torch.version.cuda:", torch.version.cuda)
    print("torch.cuda.is_available():", torch.cuda.is_available())
    print("torch.cuda.device_count():", torch.cuda.device_count())
    print("torch.backends.cuda.is_built():", torch.backends.cuda.is_built())
    print("torch.cuda.is_initialized():", torch.cuda.is_initialized())
    print("torch.cuda.get_arch_list():", torch.cuda.get_arch_list())

    print("== device construction vs capability ==")
    print("torch.device('cuda:0'):", torch.device("cuda:0"))
    x = torch.tensor([1.0, 2.0])
    probe("torch.ones(2, device='cuda')", lambda: torch.ones(2, device="cuda"))
    probe("x.cuda()", lambda: x.cuda())
    probe("x.to('cuda')", lambda: x.to("cuda"))

    print("== streams / events / device queries ==")
    probe("torch.cuda.synchronize()", lambda: torch.cuda.synchronize())
    probe("torch.cuda.current_stream()", lambda: torch.cuda.current_stream())
    probe("torch.cuda.default_stream()", lambda: torch.cuda.default_stream())
    probe("torch.cuda.Stream()", lambda: torch.cuda.Stream())
    probe("torch.cuda.Event()", lambda: torch.cuda.Event())
    probe("torch.cuda.current_device()", lambda: torch.cuda.current_device())
    probe("torch.cuda.get_device_name(0)", lambda: torch.cuda.get_device_name(0))
    probe("torch.cuda.set_device(0)", lambda: torch.cuda.set_device(0))
    probe("torch.cuda.get_device_capability(0)", lambda: torch.cuda.get_device_capability(0))

    print("== pinned memory ==")
    probe("x.is_pinned()", lambda: x.is_pinned())
    probe("x.pin_memory()", lambda: x.pin_memory())
    probe("torch.empty(2, pin_memory=True)", lambda: torch.empty(2, pin_memory=True))

    print("== memory allocator queries (silent zeros / partial errors) ==")
    probe("torch.cuda.memory_allocated()", lambda: torch.cuda.memory_allocated())
    probe("torch.cuda.memory_reserved()", lambda: torch.cuda.memory_reserved())
    probe("torch.cuda.max_memory_allocated()", lambda: torch.cuda.max_memory_allocated())
    probe("torch.cuda.memory_stats()", lambda: torch.cuda.memory_stats())
    probe("torch.cuda.empty_cache()", lambda: torch.cuda.empty_cache())
    probe("torch.cuda.memory_summary()", lambda: torch.cuda.memory_summary()[:40])
    probe("torch.cuda.reset_peak_memory_stats()", lambda: torch.cuda.reset_peak_memory_stats())
    probe("torch.cuda.get_allocator_backend()", lambda: torch.cuda.get_allocator_backend())

    print("== exception classes ==")
    print("torch.cuda.OutOfMemoryError:", torch.cuda.OutOfMemoryError)
    print("is torch.OutOfMemoryError:", torch.cuda.OutOfMemoryError is torch.OutOfMemoryError)
    print("issubclass RuntimeError:", issubclass(torch.cuda.OutOfMemoryError, RuntimeError))


if __name__ == "__main__":
    main()
