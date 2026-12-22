"""Ch 07 — CUDA stream / event / non_blocking 演示（guided）。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/07_03_cuda_streams_guided.py

本脚本在无 CUDA 的机器上会走 guard 分支并立即退出；下面 CUDA 分支需要在
装有 CUDA wheel + NVIDIA GPU 的机器上运行，本机未实测（章节中标 guided）。
"""
from __future__ import annotations

import time

import torch


def run_cuda_demo() -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    a = torch.randn(2048, 2048, device=device)
    b = torch.randn(2048, 2048, device=device)
    torch.cuda.synchronize()

    # 1) 不 synchronize 的 wall-clock 只测到 kernel 入队耗时。
    t0 = time.perf_counter()
    _ = a @ b
    unsynced_ms = (time.perf_counter() - t0) * 1000.0
    torch.cuda.synchronize()

    # 2) 用 Event 在 stream 上计时，避免 CPU 侧等待抖动。
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    _ = a @ b
    end.record()
    end.synchronize()
    print(f"launch-only wall clock (no sync): {unsynced_ms:.3f} ms")
    print(f"event elapsed_time: {start.elapsed_time(end):.3f} ms")

    # 3) 第二条 stream 上的工作必须显式建立依赖。
    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.default_stream(device))
    with torch.cuda.stream(s):
        c = torch.sum(a)
    s.synchronize()
    print("side-stream sum:", float(c))

    # 4) host->device 异步拷贝需要 pinned memory 才能与计算重叠。
    host = torch.randn(1 << 20, pin_memory=True)
    host.to(device, non_blocking=True)
    torch.cuda.synchronize()
    print("pinned non_blocking copy ok; host.is_pinned():", host.is_pinned())

    # 5) 查看 allocator 状态（字节）。
    print("memory_allocated:", torch.cuda.memory_allocated())
    print("memory_reserved:", torch.cuda.memory_reserved())
    torch.cuda.empty_cache()
    print("memory_reserved after empty_cache:", torch.cuda.memory_reserved())


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA 不可用：本机未运行 guided 演示分支（见章节 guided 说明）。")
        return
    run_cuda_demo()


if __name__ == "__main__":
    main()
