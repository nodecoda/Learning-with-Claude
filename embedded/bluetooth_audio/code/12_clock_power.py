#!/usr/bin/env python3
"""Ch 12/25：STM32 时钟树计算、低频晶振漂移与低功耗唤醒预算。"""
from __future__ import annotations


def stm32f4_pll(hse_mhz: float, m: int, n: int, p: int, q: int) -> dict[str, float]:
    vco = hse_mhz / m * n
    return {"vco_mhz": vco, "sysclk_mhz": vco / p, "usb48_mhz": vco / q}


def ble_clock_drift_us(interval_ms: float, ppm_sleep: float, ppm_radio: float) -> float:
    # 两个独立时钟累计误差按平方和开方（粗略，假设无温度相关性）
    total_ppm = (ppm_sleep**2 + ppm_radio**2) ** 0.5
    return interval_ms * 1000.0 * total_ppm * 1e-6


def main() -> None:
    pll = stm32f4_pll(8.0, 8, 336, 2, 7)
    print(f"STM32F4 HSE=8MHz M=8 N=336 P=2 Q=7 -> VCO={pll['vco_mhz']:.0f}MHz SYS={pll['sysclk_mhz']:.0f}MHz USB={pll['usb48_mhz']:.0f}MHz")
    print("power modes (量级示例，非某型号 datasheet 实测):")
    for mode, run_ua, wake_us in [("Run 64MHz", 6000, 0), ("Sleep", 2500, 1), ("Stop", 100, 10), ("Standby", 5, 1000)]:
        print(f"  {mode:<10} I~{run_ua:>5}uA wake~{wake_us:>5}us")
    for interval in (7.5, 30.0, 100.0):
        drift = ble_clock_drift_us(interval, 20.0, 50.0)
        print(f"interval={interval:>5.1f}ms 50ppm+20ppm drift~{drift:.2f}us before window widening")
    print("wake budget: 20ms audio frame -> Stop 唤醒 10us + DMA 启动 5us + 处理 1ms，余量充足；但每 1ms 唤醒会毁掉平均电流")


if __name__ == "__main__":
    main()
