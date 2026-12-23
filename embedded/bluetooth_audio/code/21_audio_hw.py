#!/usr/bin/env python3
"""Ch 21：I2S/PDM 时钟、DAC 位数、功放功率与耦合电容高通。"""
from __future__ import annotations

import math


def rc_highpass_hz(r_ohm: float, c_farad: float) -> float:
    return 1.0 / (2 * math.pi * r_ohm * c_farad)


def main() -> None:
    fs = 48_000
    for bits in (16, 24, 32):
        print(f"I2S {fs}Hz {bits}bit stereo -> BCLK={fs*bits*2/1e6:.3f}MHz")
    print(f"PDM 64x oversampling -> PDM_CLK={fs*64/1e6:.3f}MHz (单 bit 位流，需 CIC/抽取滤波)")
    for v_rms in (0.2, 0.5, 0.8):
        p = v_rms**2 / 32.0
        print(f"amp into 32Ω Vrms={v_rms:.1f}V -> P={p*1000:.1f}mW")
    for c_uf in (10, 47, 100, 220):
        fc = rc_highpass_hz(32.0, c_uf * 1e-6)
        print(f"output coupling C={c_uf:>3}uF + 32Ω load -> high-pass fc={fc:.1f}Hz")
    print("pop/click: 上电/使能功放前先建立 DAC 偏置与静音，关断时先 mute 再断电；RF TX 时注意 2.4GHz 耦合到音频地")


if __name__ == "__main__":
    main()
