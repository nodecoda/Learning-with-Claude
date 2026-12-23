#!/usr/bin/env python3
"""Ch 00：检查 PD 充电器课程的本机工具链。"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys


def cmd_version(argv: list[str]) -> str:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=5)
        out = (p.stdout or p.stderr).strip().splitlines()
        return out[0] if out else "unknown"
    except Exception as exc:  # pragma: no cover - 环境相关
        return f"unavailable ({type(exc).__name__})"


def main() -> None:
    import numpy
    import pytest

    print(f"python={sys.version.split()[0]} numpy={numpy.__version__} pytest={pytest.__version__}")
    print(f"platform={platform.system()} {platform.machine()}")
    print(f"gcc={cmd_version(['gcc', '--version'])}")
    print(f"arm-none-eabi-gcc={cmd_version(['arm-none-eabi-gcc', '--version'])}")
    print(f"qemu-system-arm={cmd_version(['qemu-system-arm', '--version'])}")
    print("simulation_route=python+numpy, host-C, Cortex-M firmware on QEMU, virtual PD/power pipelines")
    print("hardware_lab=guided (示波器/电子负载/协议分析仪/温箱需实物环境)")


if __name__ == "__main__":
    main()
