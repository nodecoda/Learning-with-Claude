#!/usr/bin/env python3
"""Ch 20：抖動緩衝、丢包隐藏（PLC）与 AGC 音頻管線模擬。"""
from __future__ import annotations

import math

import numpy as np

FS = 48_000
FRAME_MS = 10
FRAME_N = FS * FRAME_MS // 1000


def frame_signal(n_frames: int) -> np.ndarray:
    t = np.arange(n_frames * FRAME_N) / FS
    # 两个音 + 包络，模拟语音/音乐混合
    return 0.5 * np.sin(2 * np.pi * 440 * t) + 0.25 * np.sin(2 * np.pi * 1760 * t)


def jitter_buffer(frames: list[np.ndarray | None], target_depth: int, plc: str) -> tuple[np.ndarray, int, int]:
    """按帧到达时间模拟：target_depth 帧预缓冲，丢包用零/线性/上一帧重复。"""
    out_frames: list[np.ndarray] = []
    underruns = 0
    prev = np.zeros(FRAME_N)
    for frame in frames:
        if frame is None:
            if plc == "zero":
                out_frames.append(np.zeros(FRAME_N))
            elif plc == "repeat":
                out_frames.append(prev.copy())
            else:  # fade：保留波形但线性衰减到 0，避免硬切 click
                out_frames.append(prev * np.linspace(1.0, 0.0, FRAME_N))
        else:
            prev = frame
            out_frames.append(frame)
    return np.concatenate(out_frames), underruns, len(frames) - sum(f is not None for f in frames)


def agc(x: np.ndarray, target_rms: float = 0.2) -> tuple[np.ndarray, float]:
    rms = float(np.sqrt(np.mean(x**2)))
    if rms < 1e-9:
        return x, 1.0
    gain = min(8.0, target_rms / rms)
    return np.clip(x * gain, -1.0, 1.0), gain


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    err = test - ref
    return 10 * math.log10(float(np.mean(ref**2)) / max(1e-12, float(np.mean(err**2))))


def main() -> None:
    src = frame_signal(12)
    frames = [src[i * FRAME_N : (i + 1) * FRAME_N].copy() for i in range(12)]
    # 模拟 20ms 抖动：第 4、5 帧丢失，第 6 帧晚到 3 帧
    recv: list[np.ndarray | None] = [frames[0], frames[1], frames[2], frames[3], None, None] + frames[6:]
    for plc in ("zero", "repeat", "fade"):
        y, _, lost = jitter_buffer(recv, target_depth=3, plc=plc)
        n = min(len(src), len(y))
        print(f"plc={plc:<6} lost={lost} SNR={snr_db(src[:n], y[:n]):6.2f} dB peak={float(np.max(np.abs(y))):.3f} rms={float(np.sqrt(np.mean(y**2))):.3f}")
    y_agc, gain = agc(src * 0.1)
    print(f"AGC input_rms={float(np.sqrt(np.mean((src*0.1)**2))):.3f} gain={gain:.2f} output_rms={float(np.sqrt(np.mean(y_agc**2))):.3f} peak={float(np.max(np.abs(y_agc))):.3f}")
    print(f"latency: target_depth=3 frames -> {3*FRAME_MS} ms jitter buffer + codec/DSP + RF; 20ms 包需更大缓冲但抗抖动更强")


if __name__ == "__main__":
    main()
