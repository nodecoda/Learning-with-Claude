#!/usr/bin/env python3
"""Ch 25：BLE 连接事件与音频播放的平均电流/续航估算（假设值明确标注）。"""
from __future__ import annotations


def ble_avg_ua(sleep_ua: float, tx_ma: float, event_ms: float, interval_ms: float) -> float:
    """简化：每连接事件只算一次 TX，忽略 RX、MCU 唤醒与 IFS。"""
    duty = event_ms / interval_ms
    return sleep_ua + (tx_ma * 1000.0) * duty


def battery_hours(capacity_mah: float, avg_ma: float) -> float:
    return capacity_mah / avg_ma


def main() -> None:
    print("assumptions: sleep=2uA, radio TX=8mA, event=2ms, battery=200mAh, no audio")
    for interval in (7.5, 15.0, 30.0, 100.0):
        avg_ua = ble_avg_ua(2.0, 8.0, 2.0, interval)
        print(f"  interval={interval:>5.1f}ms avg={avg_ua:7.1f}uA life={battery_hours(200, avg_ua/1000):8.1f}h")
    print("audio playback assumptions: DSP/codec 4mA + amp 12mA + BLE avg ~0.6mA = ~16.6mA")
    print(f"  200mAh playback life ≈ {battery_hours(200, 16.6):.1f}h (音量/码率/ANC 会显著改变)")
    print(f"  400mAh playback life ≈ {battery_hours(400, 16.6):.1f}h")
    print("优化顺序：降低 RF 占空比(连接间隔/延迟容忍) → 降低音频功耗(LC3 码率/放大器效率/喇叭阻抗) → MCU 深睡 → 只在需要时开 ANC/EQ")


if __name__ == "__main__":
    main()
