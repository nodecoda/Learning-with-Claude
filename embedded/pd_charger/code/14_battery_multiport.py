#!/usr/bin/env python3
"""Ch 14：1S/2S 电池 CC/CV、多口 65W/100W 分配、热折返与端口降级。

覆盖：
- 1S（4.2V）与 2S（8.4V）5000mAh 电池的预充 → CC → CV → DONE 曲线；
- 多口 65W/100W 预算：先按需求比例分配，再向下对齐常见 PDO 功率档；
- 端口降级：适配器上限、3A 线缆上限、非 PDO 档位取整；
- 热折返：按 Rth/环境温度求可持续总功率，并重新分配多口预算。

边界：电池 OCV 为线性近似，Rth/效率为教学假设；真实充电曲线、温升、
多口策略需按电芯规格书与硬件实测验证（hardware_lab=guided）。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from charger_power import Battery, PortRequest, PowerStage, allocate_power

PDO_TIERS_W = (5.0, 10.0, 15.0, 18.0, 20.0, 27.0, 30.0, 36.0, 45.0, 60.0, 65.0, 100.0)


def snap_down(w: float) -> float:
    """向下对齐到最近的常见 PDO 功率档。"""
    tiers = [t for t in PDO_TIERS_W if t <= w + 1e-9]
    return tiers[-1] if tiers else 0.0


def allocate_tiers(total_w: float, requests: list[PortRequest]) -> dict:
    """比例分配 + 向下对齐 + 按请求上限贪心回补，返回各口功率与余量。"""
    base = allocate_power(total_w, requests)
    alloc = {name: snap_down(w) for name, w in base.items()}
    used = sum(alloc.values())
    changed = True
    while changed:
        changed = False
        for r in requests:
            cur = alloc[r.name]
            room = total_w - used
            higher = [t for t in PDO_TIERS_W
                      if cur + 1e-9 < t <= r.requested_w + 1e-9 and t - cur <= room + 1e-9]
            if higher:
                nxt = min(higher)
                alloc[r.name] = nxt
                used += nxt - cur
                changed = True
    return {"alloc": {k: round(v, 1) for k, v in alloc.items()},
            "used_w": round(used, 1), "leftover_w": round(total_w - used, 1)}


def run_battery(label: str, cells: int, v_empty_mv: int, v_full_mv: int,
                soc0: float = 0.0, dt_s: int = 30, max_steps: int = 600) -> dict:
    bat = Battery(capacity_mah=5000, soc_pct=soc0, cells=cells,
                  v_full_mv=v_full_mv, v_empty_mv=v_empty_mv,
                  v_precharge_mv=v_empty_mv, i_cc_ma=3000,
                  r_internal_mohm=80.0 * cells)
    samples = bat.run(v_full_mv, 3000, dt_s=dt_s, max_steps=max_steps)
    transitions = []
    for s in samples:
        if not transitions or transitions[-1][0] != s["mode"]:
            transitions.append((s["mode"], s["soc_pct"], s["v_term_mv"], s["i_ma"]))
    max_v = max(s["v_term_mv"] for s in samples)
    energy_wh = (v_empty_mv + v_full_mv) / 2000.0 * 5.0
    print(f"-- {label}: pack={v_empty_mv}-{v_full_mv}mV cells={cells} "
          f"energy~{energy_wh:.1f}Wh p_charge_max={v_full_mv * 3.0 / 1000.0:.1f}W")
    for mode, soc, v_term, i_ma in transitions:
        print(f"  mode={mode:<9} soc={soc:6.2f}% v_term={v_term}mV "
              f"v_cell={v_term / cells:6.1f}mV i={i_ma}mA")
    print(f"  steps={len(samples)} duration={(len(samples) * dt_s) / 60.0:.1f}min "
          f"final_soc={samples[-1]['soc_pct']}% max_cell={max_v / cells:.1f}mV")
    return {"steps": len(samples), "minutes": (len(samples) * dt_s) / 60.0,
            "energy_wh": energy_wh, "final_soc": samples[-1]["soc_pct"]}


def degrade_port(requested_w: float, adapter_w: float, *,
                 cable_3a_20v: bool = False) -> dict:
    budget = min(requested_w, adapter_w)
    reasons: list[str] = []
    if requested_w > adapter_w:
        reasons.append(f"adapter_cap={adapter_w:g}W")
    if cable_3a_20v and budget > 60.0:
        budget = 60.0
        reasons.append("3A_cable_cap=60W")
    snapped = snap_down(budget)
    if snapped < budget - 1e-9:
        reasons.append(f"pdo_snap={budget:g}->{snapped:g}W")
    return {"requested_w": requested_w, "adapter_w": adapter_w,
            "granted_w": snapped, "reasons": reasons or ["none"]}


def foldback_w(stage: PowerStage, total_w: float, vout_mv: int = 20000) -> tuple[float, dict]:
    lo, hi = 0.0, total_w
    for _ in range(30):
        mid = (lo + hi) / 2.0
        i_ma = mid * 1_000_000.0 / vout_mv
        if stage.operate(vout_mv, int(i_ma))["tj_c"] <= stage.derate_tj_c:
            lo = mid
        else:
            hi = mid
    op = stage.operate(vout_mv, int(lo * 1_000_000.0 / vout_mv))
    return round(lo, 1), op


def main() -> None:
    print("== 1. 1S / 2S 电池 CC/CV（5000mAh，3A） ==")
    r1 = run_battery("1S", 1, 3000, 4200)
    print()
    r2 = run_battery("2S", 2, 6000, 8400)
    print(f"2S pack energy={r2['energy_wh']:.1f}Wh vs 1S={r1['energy_wh']:.1f}Wh; "
          "2S 需要 BMS/均衡，单节电压仍需 <= 4.2V")
    print("note: Battery 的 v_term 快照使用更新后的 OCV + 本拍电流，max_cell 可能高出 "
          "CV 设定约一个采样步长（~6mV）")

    print("\n== 2. 多口分配（65W / 100W，含 PDO 档位对齐） ==")
    scenarios = [
        ("65W", 65.0, [PortRequest("laptop", 65.0)]),
        ("65W", 65.0, [PortRequest("laptop", 65.0), PortRequest("phone", 20.0)]),
        ("65W", 65.0, [PortRequest("laptop", 65.0), PortRequest("phone", 20.0),
                       PortRequest("watch", 5.0)]),
        ("100W", 100.0, [PortRequest("laptop", 100.0)]),
        ("100W", 100.0, [PortRequest("laptop", 100.0), PortRequest("phone", 30.0)]),
        ("100W", 100.0, [PortRequest("laptop", 100.0), PortRequest("phone", 30.0),
                         PortRequest("watch", 5.0)]),
        ("100W", 100.0, [PortRequest("laptop_a", 65.0), PortRequest("laptop_b", 65.0)]),
    ]
    for adapter, total_w, reqs in scenarios:
        raw = allocate_power(total_w, reqs)
        res = allocate_tiers(total_w, reqs)
        names = "+".join(r.name for r in reqs)
        print(f"{adapter:<4} {names:<24} raw={raw} -> tiers={res['alloc']} "
              f"used={res['used_w']}W leftover={res['leftover_w']}W")

    print("\n== 3. 端口降级（适配器 / 线缆 / PDO 档位） ==")
    degradation_cases = [
        (100.0, 65.0, False, "100W 设备接 65W 适配器"),
        (100.0, 100.0, True, "100W 设备 + 3A 线缆"),
        (65.0, 65.0, True, "65W 设备 + 3A 线缆"),
        (24.0, 65.0, False, "非 PDO 档位请求 24W"),
        (30.0, 65.0, False, "30W 请求"),
    ]
    for req_w, ad_w, cable, label in degradation_cases:
        r = degrade_port(req_w, ad_w, cable_3a_20v=cable)
        print(f"{label:<26} req={req_w:5.1f}W -> granted={r['granted_w']:5.1f}W "
              f"reasons={r['reasons']}")

    print("\n== 4. 热折返（20V 等效负载，Tj 降额点 95C） ==")
    for rth, ambient in ((8.0, 25.0), (8.0, 45.0), (18.0, 45.0), (18.0, 60.0)):
        stage = PowerStage(vin_mv=27000, rth_c_per_w=rth, ambient_c=ambient)
        for requested_w in (65.0, 100.0):
            fb_w, op = foldback_w(stage, requested_w)
            print(f"Rth={rth:4.1f}C/W Ta={ambient:4.1f}C request={requested_w:5.1f}W "
                  f"-> sustain={fb_w:5.1f}W Tj={op['tj_c']:5.1f}C")
    hot = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=45.0)
    fb_w, _ = foldback_w(hot, 65.0)
    reqs = [PortRequest("laptop", 65.0), PortRequest("phone", 20.0)]
    res = allocate_tiers(fb_w, reqs)
    print(f"hot 65W scenario: sustained={fb_w}W -> {res['alloc']} (thermal foldback)")
    print("boundary: OCV/thermal/PDO tiers are teaching models; hardware_lab=guided")


if __name__ == "__main__":
    main()
