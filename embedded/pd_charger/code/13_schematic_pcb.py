#!/usr/bin/env python3
"""Ch 13：原理图阅读清单、TVS/ESD、MOSFET 选型、地平面与 EMI 布局检查。

说明：
- 本章输出是“教学检查表 + 参数化选型估算”，不是实测结果，也不是 EDA DRC；
- TVS/MOSFET 的数值是示例参数，真实选型必须核对 datasheet、降额准则和安规距离；
- 效率、温升、浪涌、ESD 与 EMI 最终都需要硬件实验室验证（hardware_lab=guided）。
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@dataclass
class TVS:
    name: str
    vrwm_v: float
    vbr_v: float
    vc_v: float
    ipp_a: float
    cap_pf: float
    use: str

    def check(self, vbus_max_v: float, downstream_abs_max_v: float,
              cap_limit_pf: float | None = None) -> list[str]:
        issues: list[str] = []
        if self.vrwm_v < vbus_max_v:
            issues.append(f"Vrwm {self.vrwm_v}V < {vbus_max_v}V")
        if self.vc_v > downstream_abs_max_v:
            issues.append(f"Vc {self.vc_v}V > abs_max {downstream_abs_max_v}V")
        if cap_limit_pf is not None and self.cap_pf > cap_limit_pf:
            issues.append(f"C {self.cap_pf}pF > {cap_limit_pf}pF")
        return issues


@dataclass
class MOSFET:
    name: str
    vds_v: float
    id_a: float
    rds_on_mohm: float
    vgs_max_v: float
    vgs_th_v: float
    qg_nc: float
    rth_ja_c_per_w: float
    rds_temp_coeff: float = 0.004

    def rds_hot_mohm(self, tj_c: float) -> float:
        return self.rds_on_mohm * (1.0 + self.rds_temp_coeff * (tj_c - 25.0))

    def conduction_loss_w(self, i_a: float, tj_c: float) -> float:
        return i_a * i_a * self.rds_hot_mohm(tj_c) / 1000.0

    def gate_loss_w(self, vgs_v: float, f_hz: float) -> float:
        return self.qg_nc * 1e-9 * vgs_v * f_hz

    def evaluate(self, i_a: float, vds_stress_v: float, vgs_v: float,
                 f_hz: float, ambient_c: float) -> dict:
        tj_c = ambient_c
        raw_tj = ambient_c
        p_cond = p_gate = 0.0
        for _ in range(4):
            p_cond = self.conduction_loss_w(i_a, min(tj_c, 200.0))
            p_gate = self.gate_loss_w(vgs_v, f_hz)
            raw_tj = ambient_c + (p_cond + p_gate) * self.rth_ja_c_per_w
            tj_c = min(raw_tj, 200.0)
            if raw_tj > 200.0:
                break
        issues: list[str] = []
        if self.vds_v < vds_stress_v / 0.8:
            issues.append(f"Vds {self.vds_v}V < 1.25x{_fmt(vds_stress_v)}V")
        if self.id_a < i_a * 1.5:
            issues.append(f"Id {self.id_a}A < 1.5x{_fmt(i_a)}A")
        if vgs_v > self.vgs_max_v:
            issues.append(f"Vgs {vgs_v}V > max {self.vgs_max_v}V")
        if vgs_v < self.vgs_th_v + 2.5:
            issues.append("Vgs drive margin < 2.5V")
        if raw_tj > 200.0:
            issues.append("Tj > 200C (thermal runaway in linear model)")
        elif tj_c > 100.0:
            issues.append(f"Tj {tj_c:.1f}C > 100C target")
        return {
            "rds_hot_mohm": round(self.rds_hot_mohm(tj_c), 2),
            "p_cond_w": round(p_cond, 3),
            "p_gate_w": round(p_gate, 3),
            "tj_c": round(tj_c, 1),
            "issues": issues,
        }


def _fmt(value: float) -> str:
    return f"{value:g}"
SCHEMATIC_CHECKLIST = [
    ("AC 输入", "保险丝/压敏/X-Y 电容/泄放电阻，额定电压与安规距离"),
    ("PFC/母线", "母线电容耐压与纹波电流，启动/浪涌路径"),
    ("反激变压器", "同名端、匝比、漏感尖峰吸收（RCD/钳位）、隔离带"),
    ("同步整流", "SR 控制器供电、Vds 检测、死区与反向电流防止"),
    ("buck-boost", "输入/输出电容、电感饱和电流、SW 节点、栅极驱动"),
    ("VBUS 开关", "背靠背 MOSFET、体二极管方向、软启动与泄放"),
    ("CC/PD", "CC1/CC2 串阻与 ESD、Rp/Rd、VCONN 开关、ADC 采样"),
    ("反馈/环路", "分压/基准、补偿网络、采样点 Kelvin 连接"),
    ("保护", "OVP/UVP/OCP/OTP/SCP 阈值、去抖、锁存与恢复"),
    ("测试点", "VBUS/CC/SW/栅极/地弹、可测性与调试接口"),
]

GROUND_CHECKLIST = [
    ("地平面完整性", "功率热回路下方不切槽；按电流路径分区/单点连接"),
    ("采样地", "VBUS/电流采样走 Kelvin 差分，远离 SW 节点"),
    ("散热地", "MOSFET/电感散热焊盘 via 阵列与铜面积"),
    ("连接器地", "Type-C 外壳/屏蔽地与信号地按 ESD/EMI 策略连接"),
    ("大电流回流", "输入/输出电容回流路径最短，避免共阻抗耦合"),
]

EMI_LAYOUT_CHECKLIST = [
    ("热回路面积", "bulk cap - MOS - 变压器/SW - 地回流最小化"),
    ("SW 节点铜皮", "短而小，避免天线效应；必要时加 RC 吸收"),
    ("栅极驱动环路", "驱动电阻靠近 MOS，减小 dv/dt 与振铃"),
    ("输入滤波", "共模电感、X/Y 电容、差模电感靠近输入端"),
    ("变压器/电感", "屏蔽/磁芯方向，下方禁布高频走线"),
    ("Y 电容", "跨接隔离带，容量/耐压满足漏电流与安规"),
    ("时钟/数字", "远离功率区，地平面完整，接口滤波"),
    ("ESD 路径", "TVS 靠近连接器，先经过 TVS 再进芯片"),
]

def main() -> None:
    print("== 1. TVS/ESD 选型检查（VBUS max=21V，下游 abs max=30V） ==")
    tvs_candidates = [
        TVS("VBUS-20V-standoff", 20.0, 22.2, 32.4, 18.5, 1000.0, "VBUS"),
        TVS("VBUS-24V-standoff", 24.0, 26.7, 38.9, 15.4, 1000.0, "VBUS"),
        TVS("VBUS-24V-lowclamp", 24.0, 26.7, 29.5, 12.0, 800.0, "VBUS"),
    ]
    for tvs in tvs_candidates:
        issues = tvs.check(21.0, 30.0)
        print(f"{tvs.name:<22} Vrwm={tvs.vrwm_v:4.1f}V Vbr={tvs.vbr_v:4.1f}V "
              f"Vc={tvs.vc_v:4.1f}V C={tvs.cap_pf:6.1f}pF issues={issues or 'none'}")

    print("\n== 2. 信号线 ESD（CC/D+/D-，5.5V，USB2 HS 电容上限 1pF） ==")
    signal_tvs = [
        TVS("SIG-5.5V-lowcap", 5.5, 6.5, 12.0, 5.0, 0.3, "CC/D+/D-"),
        TVS("SIG-5.5V-highcap", 5.5, 6.5, 12.0, 5.0, 5.0, "CC only"),
    ]
    for tvs in signal_tvs:
        issues = tvs.check(5.5, 12.0, cap_limit_pf=1.0)
        print(f"{tvs.name:<20} Vrwm={tvs.vrwm_v:4.1f}V Vc={tvs.vc_v:4.1f}V "
              f"C={tvs.cap_pf:4.1f}pF issues={issues or 'none'}")

    print("\n== 3. VBUS MOSFET 选型（I=5A，Vds stress=30V，Vgs=10V，f=300kHz，Ta=45C） ==")
    mosfets = [
        MOSFET("40V-DFN5x6-2.5m", 40.0, 50.0, 2.5, 20.0, 1.6, 30.0, 40.0),
        MOSFET("30V-DFN-2.0m", 30.0, 60.0, 2.0, 20.0, 1.5, 35.0, 45.0),
        MOSFET("40V-SOT23-8m", 40.0, 5.0, 8.0, 20.0, 1.8, 12.0, 120.0),
        MOSFET("20V-SOT23-40m", 20.0, 2.5, 40.0, 12.0, 1.0, 4.0, 250.0),
    ]
    for m in mosfets:
        r = m.evaluate(5.0, 30.0, 10.0, 300_000.0, 45.0)
        print(f"{m.name:<16} Vds={m.vds_v:4.0f}V Id={m.id_a:4.1f}A "
              f"Rds_hot={r['rds_hot_mohm']:5.2f}mOhm Pcond={r['p_cond_w']:.3f}W "
              f"Pgate={r['p_gate_w']:.3f}W Tj={r['tj_c']:5.1f}C issues={r['issues'] or 'none'}")

    print("\n== 4. 原理图阅读清单（逐项核对，不是实测） ==")
    for block, item in SCHEMATIC_CHECKLIST:
        print(f"[{block:<10}] {item}")

    print("\n== 5. 地平面检查表 ==")
    for item, why in GROUND_CHECKLIST:
        print(f"[CHECK] {item:<10} {why}")

    print("\n== 6. EMI 布局检查表（实测需 spectrum/EMC chamber） ==")
    for item, why in EMI_LAYOUT_CHECKLIST:
        print(f"[CHECK] {item:<10} {why}")
    print(f"summary: schematic={len(SCHEMATIC_CHECKLIST)} ground={len(GROUND_CHECKLIST)} "
          f"emi={len(EMI_LAYOUT_CHECKLIST)} items; hardware_lab=guided for measurements")


if __name__ == "__main__":
    main()
