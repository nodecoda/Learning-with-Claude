"""Ch 00 环境探测：确认解释器、CPU/GPU、vLLM 版本与平台选择。

运行（从仓库根目录）：
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so TRITON_DEFAULT_BACKEND=cpu \
    .scratch/vllm-env/bin/python ml/vllm/code/00_env_probe.py
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys

import psutil


def cpu_flags() -> dict[str, bool]:
    flags = set()
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                break
    return {"avx2": "avx2" in flags, "avx512f": "avx512f" in flags}


def nvidia_summary() -> str:
    if shutil.which("nvidia-smi") is None:
        return "nvidia-smi not found"
    out = subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True, text=True, check=False
    )
    return (out.stdout or out.stderr).strip().splitlines()[0] if (out.stdout or out.stderr).strip() else "empty"


def main() -> None:
    print("python:", sys.version.split()[0], "|", sys.executable)
    print("platform:", platform.platform())
    print("cpu_count logical:", os.cpu_count())
    print("cpu_flags:", cpu_flags())
    total_gib = psutil.virtual_memory().total / 1024**3
    avail_gib = psutil.virtual_memory().available / 1024**3
    print(f"ram: total={total_gib:.2f} GiB available={avail_gib:.2f} GiB")
    print("gpu:", nvidia_summary())

    import torch

    print("torch:", torch.__version__, "| cuda_available:", torch.cuda.is_available())
    print("torch num_threads:", torch.get_num_threads())

    import vllm
    from vllm.platforms import current_platform

    print("vllm:", vllm.__version__)
    print(
        "platform:",
        type(current_platform).__name__,
        "| device_type:",
        current_platform.device_type,
    )
    print("LD_PRELOAD:", os.environ.get("LD_PRELOAD", "<unset>"))
    print("TRITON_DEFAULT_BACKEND:", os.environ.get("TRITON_DEFAULT_BACKEND", "<unset>"))
    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"))


if __name__ == "__main__":
    main()
