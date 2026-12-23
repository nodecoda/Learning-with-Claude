#!/usr/bin/env python3
"""Ch 33: ADAS 域控传感器接入的带宽与端到端延迟预算（纯估算，非实测硬件）。

所有输入都是显式假设；改 --help 里的参数即可做敏感性分析。
运行：.scratch/radar-env/bin/python embedded/mmwave_radar/code/33_domain_budget.py
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass
class Stream:
    name: str
    payload_bytes: int      # 每帧/每个样本有效载荷
    rate_hz: float          # 帧率/采样率
    count: int = 1          # 同类传感器数量
    overhead: float = 1.15  # 以太网/IP/UDP/应用头开销系数（估算）

    @property
    def wire_mbps(self) -> float:
        return self.payload_bytes * 8 * self.rate_hz * self.count * self.overhead / 1e6


def build_streams(radar_points: int, camera_mode: str) -> list[Stream]:
    streams = [
        # 点云：每点 3xfloat16 坐标 + 1xfloat16 多普勒/强度 = 8 B，另加帧头
        Stream("radar_pointcloud", payload_bytes=32 + radar_points * 8, rate_hz=30.0, count=5),
        # 目标列表：每目标 16 B（id/位置/速度/协方差简化）+ 64 B 帧头
        Stream("radar_object_list", payload_bytes=64 + 200 * 16, rate_hz=30.0, count=5),
        Stream("lidar_pointcloud", payload_bytes=1_200_000, rate_hz=10.0, count=1, overhead=1.05),
        Stream("imu", payload_bytes=64, rate_hz=200.0, count=1, overhead=1.2),
        Stream("gnss", payload_bytes=128, rate_hz=20.0, count=1, overhead=1.2),
    ]
    if camera_mode == "raw":
        # 2 MP (1920x1080) YUV420 = 3.11 MB/帧，30 fps，典型 raw 像素链路
        streams.append(Stream("camera_raw_nv12", payload_bytes=1920 * 1080 * 3 // 2, rate_hz=30.0, count=4, overhead=1.0))
    else:
        # 压缩后码流：按 8 Mbit/s/路估算，用于说明“上以太网的是压缩流”
        streams.append(Stream("camera_h264", payload_bytes=1_000_000, rate_hz=1.0, count=4, overhead=1.15))
    return streams


def ethernet_wire_time_us(payload_bytes: int, link_mbps: int) -> float:
    """单帧在一条链路上的串行化时间（不含排队/交换）。"""
    frame_bits = (payload_bytes + 64) * 8  # +64B 以太网/IP/UDP 头简化
    return frame_bits / (link_mbps * 1e6) * 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--radar-points", type=int, default=2000, help="单颗雷达每帧点数")
    ap.add_argument("--camera-mode", choices=["raw", "compressed"], default="raw")
    ap.add_argument("--link-gbps", type=float, default=10.0, help="域控上联/交换链路速率")
    ap.add_argument("--radar-processing-ms", type=float, default=25.0)
    ap.add_argument("--switch-us", type=float, default=120.0, help="车载以太网交换机单跳延迟")
    ap.add_argument("--fusion-ms", type=float, default=8.0)
    ap.add_argument("--planning-ms", type=float, default=12.0)
    args = ap.parse_args()

    streams = build_streams(args.radar_points, args.camera_mode)
    print("== 1) 传感器流带宽（假设值；overhead 为应用/传输头系数）==")
    total = 0.0
    for s in streams:
        mbps = s.wire_mbps
        total += mbps
        print(f"{s.name:22s} {s.count} x {s.payload_bytes:>9,d} B @ {s.rate_hz:>6.1f} Hz "
              f"-> {mbps:9.2f} Mbit/s")
    print(f"{'TOTAL':22s} {'':>34s} -> {total:9.2f} Mbit/s")
    cap = args.link_gbps * 1000.0
    print(f"链路容量 {cap:.0f} Mbit/s；峰值占用 {total/cap*100:5.1f}% ；"
          f"加 30% 余量后 {total*1.3/cap*100:5.1f}%")

    print("\n== 2) 雷达单帧在链路上的串行化时间（单跳，不含排队）==")
    for name, mbps in [("100BASE-T1", 100), ("1000BASE-T1", 1000), ("10GBASE-T1", 10000)]:
        point_cloud_bytes = 32 + args.radar_points * 8
        obj_bytes = 64 + 200 * 16
        print(f"{name:11s}: 点云({point_cloud_bytes} B) "
              f"{ethernet_wire_time_us(point_cloud_bytes, mbps):7.1f} us | "
              f"目标列表({obj_bytes} B) {ethernet_wire_time_us(obj_bytes, mbps):7.2f} us")

    print("\n== 3) 端到端延迟预算（雷达 -> 域控 -> 规划）==")
    # 雷达侧：采集(帧周期的一半，按最坏相位) + 信号处理 + 打包
    frame_period_ms = 1000.0 / 30.0
    acquisition_ms = frame_period_ms / 2.0
    radar_serialize_ms = ethernet_wire_time_us(32 + args.radar_points * 8, int(args.link_gbps * 1000)) / 1000.0
    switch_ms = args.switch_us / 1000.0
    rows = [
        ("雷达采集等待（最坏半帧, 30 Hz 假设）", acquisition_ms),
        ("雷达信号处理/点云生成（假设）", args.radar_processing_ms),
        (f"以太网串行化（{args.link_gbps:g} Gbps, 点云）", radar_serialize_ms),
        ("交换机转发（假设单跳）", switch_ms),
        ("域控接入/解包/时间对齐", 1.5),
        ("多传感器融合（假设）", args.fusion_ms),
        ("规划/控制（假设）", args.planning_ms),
    ]
    acc = 0.0
    for label, ms in rows:
        acc += ms
        print(f"{label:36s} {ms:7.3f} ms  (累计 {acc:7.2f} ms)")
    print(f"端到端合计: {acc:.2f} ms  (其中纯链路+交换机 {radar_serialize_ms + switch_ms:.3f} ms)")

    print("\n== 4) 时间不同步的影响（不是 ToF 误差，是传感器对齐误差）==")
    for sync_ms in [1.0, 0.1, 0.001]:
        for speed in [30.0, 100.0]:
            print(f"同步误差 {sync_ms:>6.3f} ms, 目标速度 {speed:5.1f} m/s -> "
                  f"空间错位 {speed * sync_ms:7.3f} mm")
    print("\n注：以上都是公式推算的规划值，不是域控硬件实测。")


if __name__ == "__main__":
    main()
