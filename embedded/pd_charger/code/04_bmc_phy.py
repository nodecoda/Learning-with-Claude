#!/usr/bin/env python3
"""Ch 04：PD 物理层——BMC、SOP 类型、CRC-32 与报文时长估算。

本模型实现 BMC 0/1 与 CRC-32；前导/SOP*/EOP 的真实波形与电气参数
（上下拉、边沿速率、冲突检测）需按 PD spec 与示波器实测，标为 guided。
"""
from __future__ import annotations

from pd_core import (
    DATA_SOURCE_CAP, FixedPDO, PDMessage, bmc_decode, bmc_encode,
    bmc_waveform, crc32_pd, make_data,
)

BMC_BIT_RATE_KBPS = 270.0  # PD 规范 BMC 位速率（约 270 kbps，容差按规范）


def frame_us(n_bytes: int, bit_rate_kbps: float = BMC_BIT_RATE_KBPS) -> float:
    return n_bytes * 8 * 1000.0 / bit_rate_kbps


def main() -> None:
    print("== CRC-32 校验 ==")
    print(f"crc32('123456789') = {crc32_pd(b'123456789'):#010x}")
    msg = make_data(DATA_SOURCE_CAP, [FixedPDO(5000, 3000).encode()],
                    power_role="source", data_role="dfp", msg_id=0)
    raw = msg.encode()
    print(f"Source_Capabilities(1 PDO) bytes={raw.hex(' ')}")
    print(f"payload={len(raw)-4}B crc={int.from_bytes(raw[-4:], 'little'):#010x}")

    print("\n== BMC 波形（10 bit） ==")
    bits = "10110010"
    levels = bmc_encode(bits)
    print(f"bits     : {bits}")
    print(f"levels   : {''.join(str(x) for x in levels)}")
    print(f"waveform : {bmc_waveform(bits)}")
    print(f"decoded  : {bmc_decode(levels)}")

    print("\n== 位时间与报文时长 ==")
    bit_us = 1000.0 / BMC_BIT_RATE_KBPS
    print(f"bit_rate={BMC_BIT_RATE_KBPS:.0f} kbps -> bit_time={bit_us:.3f} us")
    for n in (6, 10, 26):
        print(f"{n:>2} bytes -> {frame_us(n):.1f} us (不含前导/SOP*/EOP)")
    print(f"CRC/长度字段：header 2B + data objects 4B each + CRC 4B")

    print("\n== 错误注入：翻转 CRC 最低位 ==")
    corrupt = raw[:-1] + bytes([raw[-1] ^ 1])
    try:
        from pd_core import PDMessage
        PDMessage.decode(corrupt)
        print("unexpected: accepted")
    except ValueError as exc:
        print(f"rejected: {exc}")

    print("\n== SOP 类型（协议层标签，真实波形 guided） ==")
    for sop, peer in [("SOP", "端口对端 Source<->Sink"),
                      ("SOP'", "线缆近端 e-marker/plug"),
                      ("SOP''", "线缆远端（如适用）")]:
        print(f"{sop:<5} -> {peer}")


if __name__ == "__main__":
    main()
