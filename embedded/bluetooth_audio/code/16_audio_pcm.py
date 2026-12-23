#!/usr/bin/env python3
"""Ch 16：PCM 采样、量化位深、Nyquist 与混叠。"""
from __future__ import annotations

import math
import tempfile
import wave

import numpy as np


def sine(freq: float, fs: int, seconds: float, amp: float = 0.8) -> np.ndarray:
    t = np.arange(int(fs * seconds), dtype=np.float64) / fs
    return amp * np.sin(2 * np.pi * freq * t)


def quantize_snr_db(x: np.ndarray, bits: int) -> tuple[float, float]:
    levels = 2 ** (bits - 1)
    q = np.round(x * (levels - 1)) / (levels - 1)
    noise = q - x
    signal_power = float(np.mean(x**2))
    noise_power = float(np.mean(noise**2))
    snr = 10 * math.log10(signal_power / noise_power)
    return snr, float(np.max(np.abs(q - x)))


def main() -> None:
    fs = 48_000
    x = sine(997, fs, 0.1)
    print("quantization at 48kHz 997Hz amp=0.8:")
    for bits in (8, 12, 16, 24):
        snr, maxerr = quantize_snr_db(x, bits)
        expected = 6.02 * bits + 1.76 + 20 * math.log10(0.8)
        print(f"  {bits:>2}bit: SQNR={snr:6.2f} dB max_err={maxerr:.6f} (统计模型~{expected:.1f} dB @amp0.8)")
    fs_low = 8_000
    f_in = 9_000
    alias = abs(f_in - round(f_in / fs_low) * fs_low)
    print(f"alias demo: fs={fs_low}Hz f_in={f_in}Hz -> aliased frequency={alias}Hz")
    # 量化到 16-bit 写一个 WAV，验证标准 PCM 容器
    pcm = np.round(x * 32767).astype(np.int16)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        with wave.open(tmp.name, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(fs)
            w.writeframes(pcm.tobytes())
        size = tmp.tell() if hasattr(tmp, "tell") else 0
    print(f"pcm16_100ms={len(pcm)} samples bytes={pcm.nbytes} (stereo 48k 16bit = {fs*16*2//1000}kbit/s)")
    print("rule: fs > 2*fmax 只是采样条件；ADC 前端仍需抗混叠滤波，DAC 后端需重建滤波")


if __name__ == "__main__":
    main()
