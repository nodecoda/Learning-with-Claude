"""Ch 00 — 环境与基线探测脚本。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/00_env_probe.py
"""
from __future__ import annotations

import os
import platform
import sys

import torch


def main() -> None:
    print(f"python: {sys.version.split()[0]}")
    print(f"executable: {sys.executable}")
    print(f"platform: {platform.platform()}")
    print(f"machine: {platform.machine()}")
    print(f"cpu_count: {os.cpu_count()}")
    print(f"torch: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"torch.cuda.is_available: {torch.cuda.is_available()}")
    print(f"torch.__file__: {torch.__file__}")
    print(f"num_threads: {torch.get_num_threads()}")
    print(f"num_interop_threads: {torch.get_num_interop_threads()}")
    print(f"default_dtype: {torch.get_default_dtype()}")
    print(f"float32_matmul_precision: {torch.get_float32_matmul_precision()}")
    print(f"deterministic: {torch.are_deterministic_algorithms_enabled()}")
    print(f"mkldnn: {torch.backends.mkldnn.is_available()}")
    print(f"openmp: {torch.backends.openmp.is_available()}")
    print(f"OMP_NUM_THREADS: {os.environ.get('OMP_NUM_THREADS')}")
    print(f"MKL_NUM_THREADS: {os.environ.get('MKL_NUM_THREADS')}")

    x = torch.tensor([1.0, 2.0, 3.0])
    print(f"x: {x.tolist()} dtype={x.dtype} device={x.device} stride={x.stride()}")
    print(f"torch.add type: {type(torch.add)}")
    print(f"aten.add.Tensor schema: {torch.ops.aten.add.Tensor._schema}")


if __name__ == "__main__":
    main()
