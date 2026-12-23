#!/usr/bin/env python3
"""Ch 10：AC-DC / 反激 / 同步整流 / buck-boost 拓扑与 PD 角色（教学模型）。

覆盖：
- AC-DC（PFC）→ 反激 → 同步整流 → buck-boost → VBUS 开关的效率预算；
- 反激 CCM 占空比、buck/boost 占空比与电感纹波；
- 同步整流替代肖特基二极管的损耗收益；
- MOSFET 开关损耗随频率变化、VBUS 开关导通损耗与压降；
- Source / Sink / DRP 三种 PD 角色与 Source_Capabilities 规则检查。

边界：所有效率、Rth、结电容/开关时间是显式假设的理想化估算，不是 SPICE 仿真。
真实效率、温升与 EMI 必须在硬件实验室用功率计、示波器、电子负载验证（hardware_lab=guided）。
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from charger_power import PowerStage
from pd_core import FixedPDO, standard_source_pdos, validate_source_pdos


@dataclass
class EfficiencyChain:
    """AC 输入到 VBUS 输出的效率预算链（教学假设，非实测）。"""

    pfc_eff: float = 0.97
    flyback_eff: float = 0.97
    sr_eff: float = 0.985
    buckboost_eff: float = 0.96
    vbus_switch_eff: float = 0.995

    def total(self) -> float:
        return (self.pfc_eff * self.flyback_eff * self.sr_eff
                * self.buckboost_eff * self.vbus_switch_eff)

    def breakdown(self, p_out_w: float) -> tuple[list[tuple[str, float, float]], float]:
        """从输出功率反推每一级的输入功率与损耗，返回 (rows, p_wall_w)。"""
        stages = [
            ("vbus_switch", self.vbus_switch_eff),
            ("buckboost", self.buckboost_eff),
            ("sr", self.sr_eff),
            ("flyback", self.flyback_eff),
            ("pfc", self.pfc_eff),
        ]
        p = p_out_w
        rows: list[tuple[str, float, float]] = []
        for name, eff in stages:
            p_in = p / eff
            rows.append((name, p_in, p_in - p))
            p = p_in
        return list(reversed(rows)), p


def flyback_duty(vin_v: float, vout_v: float, n_ps: float = 8.0) -> float:
    """反激 CCM 占空比：D = Vout*Nps / (Vin + Vout*Nps)，Nps = Np/Ns。"""
    return (vout_v * n_ps) / (vin_v + vout_v * n_ps)


def switching_loss(vds_v: float, i_a: float, trf_s: float, f_hz: float,
                   qg_nc: float = 0.0, vgs_v: float = 0.0) -> tuple[float, float]:
    """返回 (交叠开关损耗 W, 栅极驱动损耗 W)；trf 为开通+关断交叠时间。"""
    p_sw = 0.5 * vds_v * i_a * trf_s * f_hz
    p_gate = qg_nc * 1e-9 * vgs_v * f_hz
    return p_sw, p_gate


def rectifier_loss(i_a: float, vf_v: float = 0.45, rds_mohm: float = 4.0,
                   f_hz: float = 300_000.0, qg_nc: float = 30.0) -> tuple[float, float]:
    """5V 输出整流：肖特基二极管 vs 同步整流 MOSFET 的损耗对比。"""
    diode_w = i_a * vf_v
    sr_w = i_a * i_a * rds_mohm / 1000.0 + qg_nc * 1e-9 * 5.0 * f_hz
    return diode_w, sr_w


def main() -> None:
    print("== 1. 反激 CCM 占空比（Vin=380V DC，Np/Ns=8） ==")
    for vout in (12.0, 24.0, 48.0):
        d = flyback_duty(380.0, vout, n_ps=8.0)
        print(f"vout={vout:5.1f}V -> D={d:.4f}  primary_peak~{vout * 8.0:.0f}V reflected")

    print("\n== 2. 65W 效率预算（各值与总效率为教学假设） ==")
    chain = EfficiencyChain()
    rows, p_wall = chain.breakdown(65.0)
    for name, p_in, loss in rows:
        print(f"{name:<12} p_in={p_in:6.2f}W loss={loss:5.2f}W")
    print(f"total_eff={chain.total():.4f} p_wall={p_wall:.2f}W "
          f"total_loss={p_wall - 65.0:.2f}W")

    print("\n== 3. 同步整流 vs 肖特基（5V 输出，I=5A，f=300kHz） ==")
    diode_w, sr_w = rectifier_loss(5.0)
    print(f"diode_loss={diode_w:.3f}W sr_loss={sr_w:.3f}W "
          f"saving={diode_w - sr_w:.3f}W ({(1 - sr_w / diode_w) * 100:.1f}%)")

    print("\n== 4. buck-boost 工作点（前级 DC bus=24V） ==")
    stage = PowerStage(vin_mv=24000, inductance_uh=10.0, freq_khz=300.0, efficiency=0.96)
    for vout_mv, iload_ma in ((5000, 3000), (9000, 3000), (15000, 3000), (20000, 3250)):
        op = stage.operate(vout_mv, iload_ma)
        print(f"vout={vout_mv:5d}mV i={iload_ma:4d}mA mode={op['mode']:<10} "
              f"D={op['duty']:.4f} dI_L={op['ripple_ma']:6.1f}mA "
              f"p_out={op['p_out_w']:5.2f}W loss={op['p_loss_w']:.2f}W "
              f"eff={op['eff']:.3f} Tj={op['tj_c']:.1f}C")

    boost_stage = PowerStage(vin_mv=12000, inductance_uh=10.0, freq_khz=300.0, efficiency=0.96)
    op = boost_stage.operate(20000, 3250)
    print(f"boost example: vin=12000mV vout=20000mV i=3250mA mode={op['mode']} "
          f"D={op['duty']:.4f} dI_L={op['ripple_ma']:6.1f}mA p_out={op['p_out_w']:5.2f}W "
          f"loss={op['p_loss_w']:.2f}W")

    print("\n== 5. MOSFET 开关损耗随频率变化（Vds=24V, I=3.25A, trf=20ns, Qg=8nC） ==")
    for f_khz in (150, 300, 600):
        p_sw, p_gate = switching_loss(24.0, 3.25, 20e-9, f_khz * 1000.0,
                                      qg_nc=8.0, vgs_v=5.0)
        print(f"f={f_khz:4d}kHz p_sw={p_sw:.3f}W p_gate={p_gate:.3f}W "
              f"total={p_sw + p_gate:.3f}W")

    print("\n== 6. VBUS 开关（背靠背 MOSFET，I=5A） ==")
    for rds_mohm in (5.0, 10.0, 20.0):
        p_cond = 5.0 * 5.0 * rds_mohm / 1000.0
        drop_mv = 5.0 * rds_mohm
        print(f"Rds_on={rds_mohm:4.1f}mOhm -> drop={drop_mv:5.1f}mV "
              f"p_cond={p_cond:.3f}W (双管背靠背约 2x)")

    print("\n== 7. PD 角色与 Source_Capabilities 检查 ==")
    roles = [
        ("Source", "Rp pull-up", "广播 Source_Capabilities，供电并监控 OVP/OCP"),
        ("Sink", "Rd pull-down", "发送 Request/RDO，取电并跟踪合同"),
        ("DRP", "Rp/Rd 交替", "接入后先尝试 Source，可做角色切换"),
    ]
    for name, cc, desc in roles:
        print(f"{name:<6} CC={cc:<13} {desc}")
    pdos = standard_source_pdos("65w")
    errs = validate_source_pdos(pdos)
    dual = [p.describe() for p in pdos if isinstance(p, FixedPDO) and p.dual_role]
    print(f"65W PDO count={len(pdos)} validate_errs={errs or 'none'}")
    print(f"dual_role PDOs={dual}")
    print("boundary: efficiency/thermal/EMI numbers are teaching estimates; hardware_lab=guided")


if __name__ == "__main__":
    main()
