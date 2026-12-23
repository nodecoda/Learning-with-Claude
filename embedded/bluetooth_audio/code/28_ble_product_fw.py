#!/usr/bin/env python3
"""Ch 28/29：BLE+音频产品事件驱动状态机（广告、连接、音频、低电、DFU、故障）。"""
from __future__ import annotations

from dataclasses import dataclass, field

TRANSITIONS = {
    ("INIT", "boot_ok"): "ADVERTISING",
    ("ADVERTISING", "connect"): "CONNECTED",
    ("CONNECTED", "start_audio"): "STREAMING",
    ("STREAMING", "stop_audio"): "CONNECTED",
    ("STREAMING", "low_battery"): "CONNECTED",
    ("CONNECTED", "disconnect"): "ADVERTISING",
    ("CONNECTED", "enter_dfu"): "DFU",
    ("ADVERTISING", "enter_dfu"): "DFU",
    ("DFU", "dfu_done"): "INIT",
    ("ANY", "fault"): "FAULT",
    ("FAULT", "fault_clear"): "INIT",
}


@dataclass
class ProductFw:
    state: str = "INIT"
    battery_pct: int = 100
    audio_active: bool = False
    log: list[str] = field(default_factory=list)

    def event(self, ev: str) -> None:
        old = self.state
        if ev == "low_battery" and self.battery_pct > 15:
            self.log.append(f"{ev}:ignored battery={self.battery_pct}%")
            return
        key = (self.state, ev)
        if key not in TRANSITIONS:
            key = ("ANY", ev)
        nxt = TRANSITIONS.get(key)
        if nxt is None:
            self.log.append(f"{ev}:invalid in {self.state}")
            return
        if ev in ("start_audio", "stop_audio", "low_battery", "disconnect", "enter_dfu", "fault"):
            self.audio_active = ev == "start_audio"
        self.state = nxt
        self.log.append(f"{old}--{ev}-->{nxt}")

    def tick_battery(self, pct: int) -> None:
        self.battery_pct = max(0, min(100, pct))
        if self.battery_pct <= 15 and self.state == "STREAMING":
            self.event("low_battery")


def main() -> None:
    fw = ProductFw()
    for ev in ["boot_ok", "connect", "start_audio"]:
        fw.event(ev)
    fw.tick_battery(12)
    print("timeline1:", " | ".join(fw.log))
    print(f"state={fw.state} audio={fw.audio_active} battery={fw.battery_pct}%")
    fw.event("enter_dfu")
    fw.event("dfu_done")
    fw.event("boot_ok")
    fw.event("fault")
    fw.event("fault_clear")
    print("timeline2:", " | ".join(fw.log[4:]))
    print("design: 广播态可低功耗慢广播；连接后按需启音频；低电先停音频保连接/提示；DFU 与音频互斥；故障进入安全态并记录原因")


if __name__ == "__main__":
    main()
