#!/usr/bin/env python3
"""Ch 27：产线终测（RF/音频/MAC/校准）状态机与 PASS/FAIL 判定。"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FactoryTest:
    serial: str
    steps: list[tuple[str, bool, str]] = field(default_factory=list)

    def run(self, name: str, ok: bool, detail: str) -> None:
        self.steps.append((name, ok, detail))

    @property
    def passed(self) -> bool:
        return all(ok for _, ok, _ in self.steps)

    def report(self) -> str:
        lines = [f"SN={self.serial} PASS={self.passed}"]
        for name, ok, detail in self.steps:
            lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name:<16} {detail}")
        return "\n".join(lines)


def main() -> None:
    t = FactoryTest("BT-2026-0001")
    t.run("power", True, "3.30V idle=1.8mA")
    t.run("flash_id", True, "JEDEC=0xEF4016")
    t.run("bt_addr", True, "C1:B2:A3:B4:C5:D6 written+readback")
    t.run("rf_tx", True, "2440MHz 0dBm ±1.2dB, freq offset +8kHz")
    t.run("rf_rx", True, "sensitivity -94dBm @1M")
    t.run("audio_loop", True, "1kHz SNR=71.2dB THD=-62dB")
    t.run("mic_bias", True, "2.2V 3.1mA")
    t.run("charge", True, "charging current 180mA, NTC 10k")
    t.run("ble_conn", True, "connect 45ms, MTU 247, notify 20ms")
    print(t.report())
    bad = FactoryTest("BT-2026-0002")
    bad.run("power", True, "3.30V idle=1.7mA")
    bad.run("rf_rx", False, "sensitivity -86dBm @1M (limit -92dBm)")
    bad.run("audio_loop", True, "SNR=69dB")
    print(bad.report())
    print("工位：PCBA 半成品（RF 传导）→ 整机（OTA 暗室/耦合板）→ 音频声学耦合箱；不良品记录 SN/工位/仪器值，可追溯")


if __name__ == "__main__":
    main()
