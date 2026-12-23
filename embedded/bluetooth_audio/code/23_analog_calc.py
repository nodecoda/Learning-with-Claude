#!/usr/bin/env python3
"""Ch 23：分压采样、LDO/降压效率、RC 滤波与 LED 限流。"""
from __future__ import annotations

import math


def divider(v_in: float, r_top: float, r_bottom: float) -> tuple[float, float]:
    v_out = v_in * r_bottom / (r_top + r_bottom)
    i = v_in / (r_top + r_bottom)
    return v_out, i


def rc_cutoff_hz(r_ohm: float, c_farad: float) -> float:
    return 1.0 / (2 * math.pi * r_ohm * c_farad)


def main() -> None:
    for vbat in (6.0, 7.4, 8.4):
        v, i = divider(vbat, 100e3, 47e3)
        code = int(v / 3.3 * 4095)
        print(f"2S vbat={vbat:.1f}V divider 100k/47k -> vadc={v:.3f}V i={i*1e6:.1f}uA adc12={code}")
    for vin, vout, i in [(5.0, 3.3, 0.1), (5.0, 3.3, 0.3), (4.2, 3.3, 0.15)]:
        p_loss = (vin - vout) * i
        print(f"LDO {vin:.1f}->{vout:.1f}V @{i*1000:.0f}mA: loss={p_loss*1000:.0f}mW efficiency={vout/vin*100:.1f}%")
    print(f"Buck 4.2->1.8V @90%: input current for 0.3A load = {1.8*0.3/(0.9*4.2)*1000:.0f}mA")
    for r, c in [(1e3, 100e-9), (10e3, 100e-9), (10e3, 1e-6)]:
        print(f"RC R={r/1e3:.0f}k C={c*1e9:.0f}nF -> fc={rc_cutoff_hz(r,c):.1f}Hz")
    vf, vdd, i_led = 2.0, 3.3, 0.01
    print(f"LED Vf={vf}V Vdd={vdd}V I={i_led*1000:.0f}mA -> R={(vdd-vf)/i_led:.0f}Ω P_R={(vdd-vf)*i_led*1000:.0f}mW")
    print("layout/circuit rules: 去耦 100nF 靠近每个电源脚；音频地/RF 地单点汇合；2.4GHz 走线短且 50Ω；I2C 上拉按总线电容算")


if __name__ == "__main__":
    main()
