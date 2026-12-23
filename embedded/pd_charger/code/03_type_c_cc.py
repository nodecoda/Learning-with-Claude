#!/usr/bin/env python3
"""Ch 03：USB Type-C CC 逻辑——Rp/Rd/Ra、电流广播、方向、VCONN、dead battery。

边界：这里的电阻分压只是帮助建立直觉的简化模型；真实 Type-C 规范使用
电流源/上拉与规范电压阈值表，做硬件设计必须以 USB Type-C Spec 为准。
"""
from __future__ import annotations

from dataclasses import dataclass

# USB Type-C 常见的 Rp / Rd / Ra 阻值（Type-C Spec 定义）
RP_TABLE = {
    "default": (56_000, 900),    # 56k -> Default USB（500mA/900mA，按端口类型）
    "1.5A": (22_000, 1500),      # 22k -> 1.5A
    "3.0A": (10_000, 3000),      # 10k -> 3.0A
}
RD_OHM = 5_100
RA_OHM = 1_000


@dataclass(frozen=True)
class CcResult:
    attached: bool
    orientation: str
    current_ma: int
    cc_mv: int


def detect_cc(cc1_ohm: int | None, cc2_ohm: int | None,
              rp_kind: str = "3.0A", v_pull_mv: int = 5000) -> CcResult:
    """简化：Source 端把 Rp 上拉到 5V；Sink 端 Rd 下拉到 GND。

    - 只有一端接 Rd（5.1k）时，对应 CC 有分压 -> 判断方向；
    - 两端都接 Rd：可能是音频附件/调试附件，或非标线缆；
    - 悬空：未连接。
    """
    rp, current = RP_TABLE[rp_kind]

    def v(rd: int | None) -> int:
        if rd is None:
            return v_pull_mv
        return int(v_pull_mv * rd / (rp + rd))

    if cc1_ohm is not None and cc2_ohm is None:
        return CcResult(True, "CC1", current, v(cc1_ohm))
    if cc1_ohm is None and cc2_ohm is not None:
        return CcResult(True, "CC2", current, v(cc2_ohm))
    if cc1_ohm is not None and cc2_ohm is not None:
        return CcResult(True, "BOTH", current, min(v(cc1_ohm), v(cc2_ohm)))
    return CcResult(False, "NONE", 0, v_pull_mv)


def vconn_budget(cable: str, e_marked: bool) -> dict:
    """VCONN 给 e-marker/主动线缆供电；普通被动线缆不需要 VCONN。"""
    if cable == "passive":
        need = e_marked  # 5A/EPR 被动线缆通常仍带 e-marker
    elif cable == "active":
        need = True
    else:
        raise ValueError(cable)
    return {"e_marked": e_marked, "vconn_needed": need,
            "vconn_ma": 100 if need else 0, "vconn_voltage_mv": 5000 if need else 0}


def main() -> None:
    print("== Rp 电流广播 ==")
    for name, (rp, ma) in RP_TABLE.items():
        print(f"{name:<8} rp={rp:>5}Ω -> advertised_current={ma}mA")

    print("\n== CC 方向检测（简化分压模型） ==")
    for cc1, cc2 in [(RD_OHM, None), (None, RD_OHM), (RD_OHM, RD_OHM), (None, None)]:
        r = detect_cc(cc1, cc2, "3.0A")
        print(f"cc1={cc1} cc2={cc2} -> attached={r.attached} orientation={r.orientation} "
              f"current={r.current_ma}mA cc_mv={r.cc_mv}")

    print("\n== Rp 类型对 CC 分压的影响（Rd=5.1k） ==")
    for kind in RP_TABLE:
        r = detect_cc(RD_OHM, None, kind)
        print(f"rp={kind:<8} -> {r.current_ma}mA, simplified_cc_mv={r.cc_mv}")

    print("\n== VCONN 预算 ==")
    for cable, em in [("passive", False), ("passive", True), ("active", True)]:
        print(f"cable={cable:<7} e_marked={em} -> {vconn_budget(cable, em)}")

    print("\n== Dead battery ==")
    print("Sink 无电池时，CC 上仍有 Rd；Source 先给 vSafe5V，Sink 才能上电并开始 PD 协商")
    print("dead_battery_5v_available=True, pd_ready_after_boot=True")


if __name__ == "__main__":
    main()
