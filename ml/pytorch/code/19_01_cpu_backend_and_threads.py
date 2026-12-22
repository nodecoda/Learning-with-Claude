"""Ch 19 — CPU 后端、线程数与分配对齐探测。

用法：
    .scratch/pytorch-env/bin/python ml/pytorch/code/19_01_cpu_backend_and_threads.py
"""
from __future__ import annotations

import os

import torch


def show_error(label: str, fn) -> None:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - 演示真实异常类型与消息
        print(f"{label}: {type(exc).__name__}: {exc}")


def main() -> None:
    print("== runtime state ==")
    print("torch:", torch.__version__)
    print("threads:", torch.get_num_threads(), "interop:", torch.get_num_interop_threads())
    print("OMP_NUM_THREADS:", os.environ.get("OMP_NUM_THREADS"))
    print("MKL_NUM_THREADS:", os.environ.get("MKL_NUM_THREADS"))
    print("mkldnn available/enabled:", torch.backends.mkldnn.is_available(), torch.backends.mkldnn.enabled)
    print("mkl available:", torch.backends.mkl.is_available())
    print("openmp available:", torch.backends.openmp.is_available())

    print("== torch.__config__.show() ==")
    print(torch.__config__.show())

    print("== torch.__config__.parallel_info() ==")
    print(torch.__config__.parallel_info())

    print("== thread controls ==")
    torch.set_num_threads(2)
    print("after set_num_threads(2):", torch.get_num_threads())
    show_error("set_num_threads(0)", lambda: torch.set_num_threads(0))
    torch.set_num_threads(4)

    torch.set_num_interop_threads(2)
    print("after set_num_interop_threads(2):", torch.get_num_interop_threads())
    show_error(
        "second set_num_interop_threads(3)",
        lambda: torch.set_num_interop_threads(3),
    )

    print("== CPU allocation alignment ==")
    for n in (0, 1, 1024, 100_000):
        x = torch.empty(n, dtype=torch.float32)
        mod = None if x.data_ptr() == 0 else x.data_ptr() % 64
        print(f"numel={n:>6} data_ptr_is_null={x.data_ptr() == 0} mod64={mod}")


if __name__ == "__main__":
    main()
