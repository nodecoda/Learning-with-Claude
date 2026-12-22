"""Ch 20 — CUDA streams / events / allocator / pinned memory / graph 演示（guided）。

用法：
    .scratch/pytorch-env/bin/python ml/pytorch/code/20_02_cuda_semantics_guided.py

本机无 GPU，脚本会走 guard 分支并退出；下面的 CUDA 分支需要在安装 CUDA wheel
且有 NVIDIA GPU 的机器上运行。本机未实测该分支，不提供伪造输出。
"""
from __future__ import annotations

import torch
import torch.nn as nn


def demo_streams_and_event(device: torch.device) -> None:
    a = torch.randn(1024, 1024, device=device)
    side = torch.cuda.Stream(device=device)

    # 默认流生产 a，side stream 消费 a：先建立依赖，再告知 allocator 跨流使用。
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        b = a @ a
    torch.cuda.current_stream(device).wait_stream(side)
    a.record_stream(side)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    c = b @ b
    end.record()
    end.synchronize()
    elapsed_ms = start.elapsed_time(end)
    print(f"stream result shape={tuple(c.shape)} event_elapsed={elapsed_ms:.3f} ms")


def demo_allocator(device: torch.device) -> None:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    size_bytes = 64 * 1024 * 1024  # 64 MiB = 64 * 1024 * 1024 bytes
    before_allocated = torch.cuda.memory_allocated(device)
    before_reserved = torch.cuda.memory_reserved(device)

    x = torch.empty(size_bytes // 4, dtype=torch.float32, device=device)
    print(
        "allocator live:",
        "allocated_delta_mib=", (torch.cuda.memory_allocated(device) - before_allocated) / 2**20,
        "reserved_mib=", torch.cuda.memory_reserved(device) / 2**20,
    )
    del x
    torch.cuda.synchronize()
    print(
        "after del: allocated_mib=", torch.cuda.memory_allocated(device) / 2**20,
        "reserved_mib=", torch.cuda.memory_reserved(device) / 2**20,
        "before_reserved_mib=", before_reserved / 2**20,
    )
    torch.cuda.empty_cache()
    print("after empty_cache: reserved_mib=", torch.cuda.memory_reserved(device) / 2**20)


def demo_pinned_copy(device: torch.device) -> None:
    host = torch.randn(1 << 20)
    pinned = host.pin_memory()
    gpu = pinned.to(device, non_blocking=True)
    torch.cuda.synchronize()
    print("pinned copy:", "is_pinned=", pinned.is_pinned(), "gpu_shape=", tuple(gpu.shape))


def demo_cuda_graph(device: torch.device) -> None:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 16),
    ).to(device).eval()
    static_x = torch.randn(32, 64, device=device)

    # 官方建议：先在 side stream 上 warmup，覆盖 allocator 与 kernel 初始化。
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = model(static_x)
    torch.cuda.current_stream(device).wait_stream(side)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = model(static_x)

    new_x = torch.randn_like(static_x)
    expected = model(new_x)
    static_x.copy_(new_x)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_y, expected)
    print("cuda graph replay ok, output_shape=", tuple(static_y.shape))


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA 不可用：guided CUDA 演示分支跳过（本机未实测）。")
        return
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    demo_streams_and_event(device)
    demo_allocator(device)
    demo_pinned_copy(device)
    demo_cuda_graph(device)


if __name__ == "__main__":
    main()
