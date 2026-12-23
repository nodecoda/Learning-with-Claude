#!/usr/bin/env python3
"""Ch 13/21：I2C/SPI/UART/I2S 的帧、时序与电气近似。"""
from __future__ import annotations

import math


def i2c_pullup_max_ohm(rise_time_ns: float, bus_cap_pf: float) -> float:
    # 常用近似 t_r ≈ 0.8473 * R * C（30%-70% 附近），仅作选型起点
    return rise_time_ns * 1e-9 / (0.8473 * bus_cap_pf * 1e-12)


def uart_frame_bits(data_bits: int, parity: bool, stop_bits: int) -> int:
    return 1 + data_bits + (1 if parity else 0) + stop_bits


def uart_baud_error_pct(baud: int, oversample: int, actual_clock: int) -> float:
    ideal_div = actual_clock / (oversample * baud)
    used_div = round(ideal_div)
    actual_baud = actual_clock / (oversample * used_div)
    return (actual_baud - baud) / baud * 100.0


def i2s_clocks(sample_rate: int, bits: int, channels: int = 2) -> dict[str, int]:
    bclk = sample_rate * bits * channels
    mclk = sample_rate * 256
    return {"bclk": bclk, "mclk": mclk, "bit_clk_khz": bclk // 1000}


def main() -> None:
    print("I2C pull-up max (rise_time=300ns):")
    for cap in (50, 100, 200):
        print(f"  Cbus={cap:>3}pF -> Rmax≈{i2c_pullup_max_ohm(300, cap)/1000:.1f}kΩ")
    print("SPI modes: CPOL/CPHA -> sample edge")
    for cpol in (0, 1):
        for cpha in (0, 1):
            print(f"  mode{cpol*2+cpha}: CPOL={cpol} CPHA={cpha} sample={'rising' if (cpol==0)==(cpha==0) else 'falling'}")
    print("UART 8N1 frame bits=", uart_frame_bits(8, False, 1), "8E1=", uart_frame_bits(8, True, 1))
    err = uart_baud_error_pct(115200, 16, 64_000_000)
    print(f"UART 64MHz oversample16 115200 baud error={err:+.2f}% (需小于约 ±2%~3%)")
    for sr, bits in [(8000, 16), (16000, 16), (48000, 24)]:
        c = i2s_clocks(sr, bits)
        print(f"I2S {sr}Hz {bits}bit stereo -> BCLK={c['bclk']//1000}kHz MCLK={c['mclk']//1000}kHz")


if __name__ == "__main__":
    main()
