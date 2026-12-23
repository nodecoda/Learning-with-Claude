#!/usr/bin/env python3
"""Ch 09：传统快充与多协议共存——BC1.2 / QC2/3 / AFC / SCP / UFCS 的兼容性思路。

说明：QC/AFC/SCP/UFCS 的完整握手属于厂商/协会规范，公开细节有限；
本脚本只模拟公开的 D+/D- 电压档位与协议优先级，不编造私有协议细节。
"""
from __future__ import annotations

from dataclasses import dataclass

# BC1.2 端口类型与电流上限（规范定义）
BC12_PORTS = {
    "SDP": 900,   # Standard Downstream Port；USB 2.0 为 500mA，USB 3.x 可 900mA
    "CDP": 1500,  # Charging Downstream Port（可同时传数据）
    "DCP": 1500,  # Dedicated Charging Port（D+ 与 D- 短接，不传数据）
}

# QC2.0 常见 D+/D- 电压组合（示意；不同实现/版本以实测为准）
QC2_TABLE = {
    5: (0.6, 0.6),
    9: (0.6, 2.0),
    12: (0.6, 2.7),
    20: (0.6, 3.3),
}


@dataclass
class PortProbe:
    d_plus_v: float
    d_minus_v: float
    d_short: bool = False

    def bc12(self) -> str:
        if self.d_short:
            return "DCP"
        # 简化：有数据线活动/分压视为 SDP 或 CDP；这里只区分 DCP vs 非 DCP
        return "SDP"


def qc2_voltage(d_plus_v: float, d_minus_v: float) -> int | None:
    for mv, (dp, dm) in QC2_TABLE.items():
        if abs(d_plus_v - dp) < 0.15 and abs(d_minus_v - dm) < 0.15:
            return mv
    return None


def choose_protocol(pd_ok: bool, device_legacy: tuple[str, ...],
                    charger_legacy: tuple[str, ...], probe: PortProbe) -> dict:
    """充电器的协议优先级（教学策略）：PD -> QC -> AFC/SCP -> BC1.2/5V。"""
    if pd_ok:
        return {"protocol": "PD", "reason": "PD negotiated is preferred; keep D+/D- untouched"}
    common = [p for p in device_legacy if p in charger_legacy]
    if "QC2" in common or "QC3" in common:
        v = qc2_voltage(probe.d_plus_v, probe.d_minus_v)
        if v is not None:
            return {"protocol": "QC2", "voltage_v": v, "reason": "D+/D- QC signature matched"}
    if common:
        return {"protocol": common[0], "reason": "legacy protocol intersection"}
    return {"protocol": "BC1.2", "port": probe.bc12(),
            "current_ma": BC12_PORTS[probe.bc12()], "reason": "fallback 5V"}


def main() -> None:
    print("== BC1.2 端口能力 ==")
    for p, ma in BC12_PORTS.items():
        print(f"{p}: {ma}mA")

    print("\n== QC2 D+/D- 电压档位 ==")
    for mv, (dp, dm) in QC2_TABLE.items():
        print(f"request {mv:>2}V -> D+={dp:.1f}V D-={dm:.1f}V -> decode={qc2_voltage(dp, dm)}V")

    print("\n== 协议优先级决策 ==")
    cases = [
        ("PD 成功", True, ("QC3",), ("QC3", "AFC"), PortProbe(0.6, 2.0)),
        ("PD 失败 + QC 签名", False, ("QC3",), ("QC3", "AFC"), PortProbe(0.6, 2.0)),
        ("PD 失败 + 无匹配", False, ("SCP",), ("QC3", "AFC"), PortProbe(0.0, 0.0, d_short=True)),
        ("PD 失败 + SCP 交集", False, ("SCP", "QC3"), ("SCP", "AFC"), PortProbe(0.2, 0.2)),
    ]
    for label, pd_ok, dev, chg, probe in cases:
        print(f"{label:<20} -> {choose_protocol(pd_ok, dev, chg, probe)}")

    print("\n== 兼容性风险清单（面试常问） ==")
    for item in [
        "PD 协商成功时不要继续拉 D+/D-（会破坏 USB 数据或其他协议）",
        "PPS 设备可能只接受特定电压/电流范围，需要 quirk/灰名单",
        "线缆 e-marker 缺失时 5A/EPR 必须降级，不能只看 PDO",
        "传统快充与 PD 切换要有超时和回退，避免两个协议同时占用 D+/D-",
        "UFCS 等国产融合快充公开资料有限，以实际兼容测试为准",
    ]:
        print("-", item)


if __name__ == "__main__":
    main()
