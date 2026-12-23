#!/usr/bin/env python3
"""Ch 18：Classic Bluetooth A2DP 状态机、SBC RTP 包与码率。"""
from __future__ import annotations

from dataclasses import dataclass

ALLOWED = {
    "IDLE": {"connect"},
    "CONNECTED": {"negotiate", "disconnect"},
    "NEGOTIATED": {"start", "disconnect"},
    "STREAMING": {"suspend", "disconnect"},
    "SUSPENDED": {"start", "disconnect"},
}


@dataclass
class A2dpSession:
    state: str = "IDLE"
    codec: str = "none"
    log: list[str] | None = None

    def __post_init__(self) -> None:
        self.log = []

    def event(self, name: str, **kw) -> None:
        if name not in ALLOWED[self.state]:
            raise ValueError(f"invalid {name} in {self.state}")
        if name == "negotiate":
            self.codec = kw.get("codec", "SBC")
            self.state = "NEGOTIATED"
        elif name == "start":
            self.state = "STREAMING"
        elif name == "suspend":
            self.state = "SUSPENDED"
        elif name == "connect":
            self.state = "CONNECTED"
        elif name == "disconnect":
            self.state = "IDLE"
        self.log.append(f"{name}[{self.state}/{self.codec}]")


def main() -> None:
    s = A2dpSession()
    for ev, kw in [("connect", {}), ("negotiate", {"codec": "SBC"}), ("start", {}), ("suspend", {}), ("start", {}), ("disconnect", {})]:
        s.event(ev, **kw)
    print("timeline:", " -> ".join(s.log or []))
    # SBC: 16 blocks x 8 subbands = 128 samples/frame; A2DP packet ~20ms
    fs = 44_100
    samples_per_packet = int(fs * 0.020)
    sbc_frames = -(-samples_per_packet // 128)
    sbc_payload = sbc_frames * 119  # 典型 328kbps/SBC 中质量每帧量级，仅作打包演示
    print(f"A2DP 20ms: samples={samples_per_packet} sbc_frames={sbc_frames} payload~{sbc_payload}B -> {sbc_payload*8/0.020/1000:.0f} kbps")
    print("codec nominal bitrate (kbps, 取决于配置不是保证值):")
    for name, rate, codec_delay in [("SBC", 328, "~25ms"), ("AAC", 256, "~30-60ms"), ("aptX", 352, "~32ms"), ("LDAC 990", 990, "~50-100ms"), ("Opus", 96, "~20-40ms")]:
        print(f"  {name:<9} {rate:>4} kbps ≈{codec_delay.lstrip('~')}")


if __name__ == "__main__":
    main()
