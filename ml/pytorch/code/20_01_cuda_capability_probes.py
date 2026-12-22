"""Ch 20 — CPU-only wheel 上可实测的 CUDA 边界探测。

用法：
    .scratch/pytorch-env/bin/python ml/pytorch/code/20_01_cuda_capability_probes.py

这些是真实的 CPU 侧错误/空结果，用来区分「build 不包含 CUDA」「运行期无设备」
和「allocator 查询在未初始化/无 CUDA 时返回什么」。真正的 CUDA 行为见
20_02_cuda_semantics_guided.py（需要 CUDA 机器，本机未实测）。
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
    print("== build capability ==")
    print("torch:", torch.__version__)
    print("torch.version.cuda:", torch.version.cuda)
    print("torch.cuda.is_available():", torch.cuda.is_available())
    print("torch.cuda.device_count():", torch.cuda.device_count())
    print("torch.backends.cuda.is_built():", torch.backends.cuda.is_built())
    print("torch.cuda.is_initialized():", torch.cuda.is_initialized())
    print("get_arch_list():", torch.cuda.get_arch_list())

    print("== device descriptor vs device operation ==")
    print("torch.device('cuda:0'):", torch.device("cuda:0"))
    x = torch.tensor([1.0, 2.0])
    probe("torch.ones(2, device='cuda')", lambda: torch.ones(2, device="cuda"))
    probe("x.to('cuda')", lambda: x.to("cuda"))

    print("== streams, events, graphs ==")
    probe("torch.cuda.synchronize()", lambda: torch.cuda.synchronize())
    probe("torch.cuda.current_stream()", lambda: torch.cuda.current_stream())
    probe("torch.cuda.Stream()", lambda: torch.cuda.Stream())
    probe("torch.cuda.Event()", lambda: torch.cuda.Event())
    probe("torch.cuda.CUDAGraph()", lambda: torch.cuda.CUDAGraph())
    probe("is_current_stream_capturing()", lambda: torch.cuda.is_current_stream_capturing())

    print("== pinned memory ==")
    probe("x.is_pinned()", lambda: x.is_pinned())
    probe("x.pin_memory()", lambda: x.pin_memory())
    probe("torch.empty(2, pin_memory=True)", lambda: torch.empty(2, pin_memory=True))

    print("== allocator queries ==")
    probe("memory_allocated()", lambda: torch.cuda.memory_allocated())
    probe("memory_reserved()", lambda: torch.cuda.memory_reserved())
    probe("memory_stats()", lambda: torch.cuda.memory_stats())
    probe("empty_cache()", lambda: torch.cuda.empty_cache())
    probe("memory_summary()", lambda: torch.cuda.memory_summary())
    probe("get_allocator_backend()", lambda: torch.cuda.get_allocator_backend())

    print("== OOM exception class ==")
    print("torch.cuda.OutOfMemoryError:", torch.cuda.OutOfMemoryError)
    print("is torch.OutOfMemoryError:", torch.cuda.OutOfMemoryError is torch.OutOfMemoryError)
    print("issubclass RuntimeError:", issubclass(torch.cuda.OutOfMemoryError, RuntimeError))


if __name__ == "__main__":
    main()
