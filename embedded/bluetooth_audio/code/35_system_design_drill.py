#!/usr/bin/env python3
"""Ch 35：蓝牙耳机系统设计估算模板（吞吐、延迟、内存、功耗、风险）。"""
from __future__ import annotations


def design(bitrate_kbps: int = 96, frame_ms: int = 10, battery_mah: int = 250) -> dict[str, float]:
    frame_bytes = bitrate_kbps * frame_ms // 8
    frames_per_s = 1000 // frame_ms
    audio_bw_kbps = bitrate_kbps * 2  # 双耳两条流
    # 延迟预算：采集/编码 + 传输+抖动缓冲 + 解码 + DAC/功放
    latency_ms = frame_ms + 3 * frame_ms + frame_ms + 2
    avg_ma = 4.0 + 12.0 + 0.6
    life_h = battery_mah / avg_ma
    return {
        "frame_bytes": frame_bytes,
        "frames_per_s": frames_per_s,
        "audio_bw_kbps": audio_bw_kbps,
        "latency_ms": latency_ms,
        "life_h": life_h,
    }


def main() -> None:
    r = design()
    print(f"LC3 96kbps 10ms -> frame={r['frame_bytes']:.0f}B frames/s={r['frames_per_s']:.0f} 双耳={r['audio_bw_kbps']:.0f}kbps")
    print(f"latency budget ~{r['latency_ms']:.0f}ms (编码+抖动缓冲+解码+DAC/功放), 比 A2DP 100-250ms 低")
    print(f"battery 250mAh @~16.6mA -> {r['life_h']:.1f}h (估算，需实测)")
    print("system design answer structure: 需求/指标 → 架构与分工(MCU+DSP+RF) → 协议/状态机 → 延迟/吞吐/功耗预算 → 容错/DFU/产测 → 验证计划与风险")


if __name__ == "__main__":
    main()
