#!/usr/bin/env python3
"""Ch 27：PD 充电器性能优化（握手预算/效率/热/PWM 精度/BOM 权衡）。

所有数值来自显式教学假设与 charger_power.PowerStage 解析模型；优化前后
输入参数不同，中间量全部实算。真实产品需按认证规范、实测温升/效率/BOM
报价复核（硬件实验为 guided）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from charger_power import PowerStage
from pd_core import PD_TIMING_MS

STANDBY_HOURS_PER_YEAR = 365 * 24
LOAD_HOURS_PER_YEAR = 4 * 365


def handshake_budget(stages: list[tuple[str, float, str | None]]) -> dict:
    total = sum(ms for _, ms, _ in stages)
    violations = []
    for name, ms, key in stages:
        if key and ms > PD_TIMING_MS[key]:
            violations.append(f"{name} {ms:.0f}ms > {key}={PD_TIMING_MS[key]}ms")
    return {"stages": stages, "total_ms": round(total, 1), "violations": violations}


def pwm_resolution(bits: int, vin_mv: int, vout_mv: int, fsw_khz: float) -> dict:
    steps = 1 << bits
    k = round((vout_mv / vin_mv) * steps)
    actual = k / steps
    v_step = vin_mv / steps
    return {"bits": bits, "steps": steps, "vout_step_mv": round(v_step, 2),
            "max_err_mv": round(v_step / 2.0, 2),
            "vout_actual_mv": round(actual * vin_mv, 2),
            "err_mv": round(actual * vin_mv - vout_mv, 2),
            "timer_mhz_needed": round(steps * fsw_khz / 1000.0, 1),
            "pps_20mv_ok": v_step / 2.0 <= 10.0}


def bom_table() -> list[dict]:
    rows = [
        {"design": "baseline_discrete", "ctrl": 1.20, "power": 4.80, "sense": 0.60,
         "passive": 1.10, "parts": 142, "eff_pct": 90.0, "area_mm2": 1800},
        {"design": "cost_cut_8bit", "ctrl": 0.80, "power": 4.70, "sense": 0.50,
         "passive": 0.60, "parts": 134, "eff_pct": 88.5, "area_mm2": 1700},
        {"design": "optimized_integrated", "ctrl": 1.90, "power": 4.00, "sense": 0.35,
         "passive": 0.65, "parts": 96, "eff_pct": 94.5, "area_mm2": 1250},
    ]
    for row in rows:
        row["total_usd"] = round(row["ctrl"] + row["power"] + row["sense"] + row["passive"], 2)
        row["usd_per_w"] = round(row["total_usd"] / 65.0, 4)
    return rows


def main() -> None:
    print("== 1. 握手时间预算（attach → 合同建立） ==")
    before = handshake_budget([
        ("桥接/上电", 20, None),
        ("Request→Accept", 35, "tSenderResponse"),
        ("Accept→PS_RDY", 620, "tPSTransition"),
        ("PS_RDY→PPS 首调", 40, None),
    ])
    after = handshake_budget([
        ("桥接/上电", 2, None),
        ("Request→Accept", 4, "tSenderResponse"),
        ("Accept→PS_RDY", 500, "tPSTransition"),
        ("PS_RDY→PPS 首调", 10, None),
    ])
    for label, budget in (("before", before), ("after", after)):
        print(f"  {label:<6} total={budget['total_ms']:.0f}ms violations={budget['violations']}")
        print("         " + " + ".join(f"{n}={ms:.0f}" for n, ms, _ in budget["stages"]))
    retry_ms = PD_TIMING_MS["tSenderResponse"]
    print(f"  最坏单次重试(+tSenderResponse={retry_ms}ms): before={before['total_ms']+retry_ms:.0f}ms "
          f"after={after['total_ms']+retry_ms:.0f}ms")
    print(f"  提速: {before['total_ms'] - after['total_ms']:.0f}ms "
          f"({100.0 * (before['total_ms'] - after['total_ms']) / before['total_ms']:.1f}%)")

    print("\n== 2. 效率与待机功耗 ==")
    ps_b = PowerStage(vin_mv=24000, efficiency=0.90, rth_c_per_w=12.0, pcb_ripple_mv=80.0)
    ps_a = PowerStage(vin_mv=24000, efficiency=0.945, rth_c_per_w=7.0, pcb_ripple_mv=35.0)
    op_b, op_a = ps_b.operate(20000, 3250), ps_a.operate(20000, 3250)
    print(f"  20V/3.25A before={op_b}")
    print(f"  20V/3.25A after ={op_a}")
    light_b, light_a = ps_b.operate(5000, 500), ps_a.operate(5000, 500)
    print(f"  5V/0.5A 轻载 eff: before={light_b['eff']*100:.1f}% after={light_a['eff']*100:.1f}%")
    sb_mw = (180.0, 45.0)
    kwh = (sb_mw[0] * STANDBY_HOURS_PER_YEAR / 1e6, sb_mw[1] * STANDBY_HOURS_PER_YEAR / 1e6)
    print(f"  待机 {sb_mw[0]:.0f}mW→{sb_mw[1]:.0f}mW: 年耗电 {kwh[0]:.2f}→{kwh[1]:.2f} kWh "
          f"(-{100.0 * (1 - kwh[1] / kwh[0]):.0f}%)")
    loss_saved_w = op_b["p_loss_w"] - op_a["p_loss_w"]
    annual_saved_kwh = loss_saved_w * LOAD_HOURS_PER_YEAR / 1000.0
    print(f"  65W 满载损耗 {op_b['p_loss_w']:.2f}W→{op_a['p_loss_w']:.2f}W，"
          f"4h/天年省 {annual_saved_kwh:.2f} kWh（@$0.15/kWh=${annual_saved_kwh*0.15:.2f}/年）")

    print("\n== 3. 热设计（25C 与 45C 环境） ==")
    print(f"  ambient=25C tj: before={op_b['tj_c']}C (derate={op_b['derate']}) "
          f"after={op_a['tj_c']}C (derate={op_a['derate']})")
    hot_b = PowerStage(vin_mv=24000, efficiency=0.90, rth_c_per_w=12.0, ambient_c=45.0).operate(20000, 3250)
    hot_a = PowerStage(vin_mv=24000, efficiency=0.945, rth_c_per_w=7.0, ambient_c=45.0).operate(20000, 3250)
    print(f"  ambient=45C tj: before={hot_b['tj_c']}C (derate={hot_b['derate']}) "
          f"after={hot_a['tj_c']}C (derate={hot_a['derate']})")
    print("  说明：before 在 45C 已触顶降额；after 留出热余量，支撑持续 65W。")

    print("\n== 4. PWM 精度（Vin=24V, Vout=20V, fsw=300kHz；PPS 20mV 步进需 MaxErr<=10mV） ==")
    pwm = {bits: pwm_resolution(bits, 24000, 20000, 300.0) for bits in (8, 10, 12)}
    for bits, r in pwm.items():
        print(f"  {bits:>2}-bit: vout_step={r['vout_step_mv']:6.2f}mV max_err={r['max_err_mv']:5.2f}mV "
              f"actual={r['vout_actual_mv']:.2f}mV err={r['err_mv']:+.2f}mV "
              f"timer_needed={r['timer_mhz_needed']:.1f}MHz pps_ok={r['pps_20mv_ok']}")
    print("  权衡：12-bit 精度足但 300kHz 下需 ~1.2GHz 定时器 -> 需高分辨率定时器/抖动/降 fsw。")

    print("\n== 5. BOM 成本与器件数量权衡 ==")
    boms = bom_table()
    for r in boms:
        print(f"  {r['design']:<20} total=${r['total_usd']:.2f} (${r['usd_per_w']:.4f}/W) "
              f"parts={r['parts']:>3} eff={r['eff_pct']:.1f}% area={r['area_mm2']}mm2")
    base, cut, opt = boms
    print(f"  optimized vs baseline: cost {opt['total_usd']-base['total_usd']:+.2f}USD, "
          f"parts {opt['parts']-base['parts']:+d}, eff {opt['eff_pct']-base['eff_pct']:+.1f}pt, "
          f"area {opt['area_mm2']-base['area_mm2']:+d}mm2")
    print(f"  cost_cut vs baseline:  cost {cut['total_usd']-base['total_usd']:+.2f}USD, "
          f"parts {cut['parts']-base['parts']:+d}, eff {cut['eff_pct']-base['eff_pct']:+.1f}pt（省成本但掉效率）")

    print("\n== 6. 优化前后汇总 ==")
    rows = [
        ("handshake_total_ms", before["total_ms"], after["total_ms"]),
        ("handshake_violations", len(before["violations"]), len(after["violations"])),
        ("eff_65w_pct", op_b["eff"] * 100, op_a["eff"] * 100),
        ("loss_65w_w", op_b["p_loss_w"], op_a["p_loss_w"]),
        ("tj_25c_c", op_b["tj_c"], op_a["tj_c"]),
        ("tj_45c_c", hot_b["tj_c"], hot_a["tj_c"]),
        ("standby_mw", sb_mw[0], sb_mw[1]),
        ("pwm_max_err_mv", pwm[8]["max_err_mv"], pwm[12]["max_err_mv"]),
        ("bom_usd", base["total_usd"], opt["total_usd"]),
        ("parts", base["parts"], opt["parts"]),
    ]
    print(f"  {'metric':<22} {'before':>10} {'after':>10} {'delta':>10}")
    for name, b, a in rows:
        print(f"  {name:<22} {b:>10.2f} {a:>10.2f} {a - b:>+10.2f}")
    print("限制：模型为解析近似，未含开关损耗/EMI/安规/认证与真实 BOM 报价（guided）。")


if __name__ == "__main__":
    main()
