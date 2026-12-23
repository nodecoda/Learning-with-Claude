#!/usr/bin/env python3
"""Ch 30：TWS 耳机主从状态、多点连接、ANC 与电量路由。"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TwsEarbud:
    name: str
    connected: list[str] = field(default_factory=list)
    anc: str = "OFF"
    battery: int = 100
    log: list[str] = field(default_factory=list)

    def connect(self, device: str) -> None:
        if device not in self.connected:
            self.connected.append(device)
        self.log.append(f"connect:{device} -> {self.connected}")

    def disconnect(self, device: str) -> None:
        if device in self.connected:
            self.connected.remove(device)
        self.log.append(f"disconnect:{device} -> {self.connected}")

    def set_anc(self, mode: str) -> None:
        if mode not in ("OFF", "ANC", "TRANSPARENCY"):
            raise ValueError("bad ANC mode")
        self.anc = mode
        self.log.append(f"anc:{mode}")

    def drain(self, pct: int) -> None:
        self.battery = max(0, self.battery - pct)
        self.log.append(f"battery:{self.battery}%")
        if self.battery <= 5:
            self.log.append("low_battery:prompt+reduce ANC")


def main() -> None:
    e = TwsEarbud("L")
    e.connect("Phone")
    e.connect("Laptop")
    e.disconnect("Phone")
    e.set_anc("ANC")
    e.drain(96)
    print("timeline:", " | ".join(e.log))
    print(f"state: connected={e.connected} anc={e.anc} battery={e.battery}%")
    print("TWS sync: master 产 10/20ms 音频帧；slave 跟随时钟漂移；左右耳都维护同一首包序号与 PLC；多点切换要防音频路由抖动")


if __name__ == "__main__":
    main()
