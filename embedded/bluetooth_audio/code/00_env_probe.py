#!/usr/bin/env python3
"""Ch 00：检查蓝牙/音频仿真课程的本机工具链。"""
from __future__ import annotations

import platform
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

    print(f"python={sys.version.split()[0]} numpy={numpy.__version__}")
    print(f"platform={platform.system()} {platform.machine()}")
    print(f"gcc={cmd_version(['gcc', '--version'])}")
    print(f"arm-none-eabi-gcc={cmd_version(['arm-none-eabi-gcc', '--version'])}")
    print(f"qemu-system-arm={cmd_version(['qemu-system-arm', '--version'])}")
    print("simulation_route=python+numpy, host-C, Cortex-M firmware on QEMU, virtual BLE/audio pipelines")
    print("vendor_sdk=guided (Nordic/TI/FRECHIP/BES/Airoha/CSR require SDK, probe, and board)")


if __name__ == "__main__":
    main()
