#!/usr/bin/env python3
"""Ch 26：HardFault 栈帧解码、CFSR 位解释与调试证据清单。"""
from __future__ import annotations

import struct

CFSR_BITS = [
    (0, "IACCVIOL"), (1, "DACCVIOL"), (3, "MUNSTKERR"), (4, "MSTKERR"),
    (5, "MLSPERR"), (7, "MMARVALID"), (8, "IBUSERR"), (9, "PRECISERR"),
    (10, "IMPRECISERR"), (11, "UNSTKERR"), (12, "STKERR"), (13, "LSPERR"),
    (15, "BFARVALID"), (16, "UNDEFINSTR"), (17, "INVSTATE"), (18, "INVPC"),
    (19, "NOCP"), (24, "UNALIGNED"), (25, "DIVBYZERO"),
]


def decode_cfsr(value: int) -> list[str]:
    return [name for bit, name in CFSR_BITS if (value >> bit) & 1]


def decode_stacked_frame(words: list[int]) -> dict[str, int]:
    if len(words) < 8:
        raise ValueError("Cortex-M exception frame has 8 words: r0-r3,r12,lr,pc,xpsr")
    r0, r1, r2, r3, r12, lr, pc, xpsr = words[:8]
    return {"r0": r0, "r1": r1, "r2": r2, "r3": r3, "r12": r12, "lr": lr, "pc": pc, "xpsr": xpsr}


def main() -> None:
    # 构造一个示例：PC=0x08001234, LR=0x0800ABCD, xPSR=0x61000000
    words = [0x00000001, 0x20000100, 0xDEADBEEF, 0x00000000, 0x00000000,
             0x0800ABCD, 0x08001234, 0x61000000]
    frame = decode_stacked_frame(words)
    print("stacked frame:", {k: f"0x{v:08X}" for k, v in frame.items()})
    cfsr = (1 << 9) | (1 << 15) | (1 << 25)  # PRECISERR + BFARVALID + DIVBYZERO
    print(f"CFSR=0x{cfsr:08X} -> {decode_cfsr(cfsr)}")
    print(f"fault PC=0x{frame['pc']:08X} LR=0x{frame['lr']:08X} BFAR=0x20000010 -> 查 map: 0x08001234 所在函数，反汇编该 PC 前后指令")
    print("debug order: 复现条件 → 看 HardFault 栈帧/CFSR/BFAR → map 定位函数 → 检查栈溢出/空指针/对齐/未使能时钟 → 逻辑分析仪/SWO/RTT 看时序")
    print("tooling: SWD+J-Link/ST-Link, RTT/SWO, UART shell, 逻辑分析仪(SPI/I2C/I2S), BLE sniffer, 音频分析仪/示波器")


if __name__ == "__main__":
    main()
