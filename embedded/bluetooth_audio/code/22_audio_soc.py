#!/usr/bin/env python3
"""Ch 22/30：MCU+DSP 双核流水线与 TWS 主从时钟漂移补偿。"""
from __future__ import annotations


def simulate_tws(frames: int = 300_000, ppm: float = 20.0, compensate: bool = True) -> dict[str, int]:
    # 每 10ms 一帧；slave 时钟比 master 快 ppm（正=消耗更快），初始缓冲 4 帧
    depth = 2
    max_depth = 2
    underruns = 0
    overruns = 0
    corrections = 0
    consume_budget = 0.0
    for _ in range(frames):
        depth += 1  # master 发来一帧
        consume_budget += 1.0 + ppm * 1e-6
        while consume_budget >= 1.0:
            consume_budget -= 1.0
            if depth > 0:
                depth -= 1
            else:
                underruns += 1
        if compensate and ppm > 0 and depth <= 1:
            depth += 1  # slave 少消耗/插值一帧
            consume_budget -= 1.0
            corrections += 1
        if compensate and ppm < 0 and depth >= 6:
            depth -= 1  # slave 丢一帧/重采样压缩
            corrections += 1
        max_depth = max(max_depth, depth)
        if depth > 6:
            overruns += 1
            depth = 6
    return {"max_depth": max_depth, "underruns": underruns, "overruns": overruns, "corrections": corrections, "final_depth": depth}


def main() -> None:
    print("dual-core task split (typical):")
    print("  MCU core : BLE host/controller events, UI, power, sensor, OTA, flash")
    print("  DSP core : LC3/SBC codec, EQ/ANC/ENC, mixer, resampler, audio DMA")
    for ppm in (20.0, -20.0):
        for comp in (False, True):
            r = simulate_tws(ppm=ppm, compensate=comp)
            print(f"TWS drift {ppm:+.0f}ppm compensate={str(comp):<5} -> {r}")
    print("同步原则：音频帧按 10ms/20ms 定时；主从用同一时间基准；漂移用丢/补一帧或异步重采样，绝不让缓冲无限增长")


if __name__ == "__main__":
    main()
