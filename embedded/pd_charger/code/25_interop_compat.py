#!/usr/bin/env python3
"""Ch 25：设备/线缆互操作矩阵与已知 quirk 统计（modeled evidence）。

覆盖手机/笔记本/平板/掌机/充电器/线缆。数值来自 practice_d_compat 的
确定性教学仿真（modeled evidence），不是实物兼容性认证结果。
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pd_core import FixedPDO
from practice_a_pd_sim import Cable
from practice_d_compat import (
    DeviceProfile, cables, chargers, devices, run_compat,
)

LEGACY_PROTOCOLS = {"QC3", "QC4", "AFC", "SCP", "UFCS"}

CATEGORY = {
    "phone_pps": "手机", "phone_legacy": "手机", "phone_pps_quirk": "手机",
    "laptop_65w": "笔记本", "laptop_100w": "笔记本", "laptop_epr": "笔记本",
    "tablet_pd": "平板", "tablet_no_pps": "平板",
    "handheld_15v": "掌机", "basic_device": "基础设备",
}


def interop_devices() -> dict[str, DeviceProfile]:
    base = devices()
    return {
        "phone_pps": base["android_pps"],
        "phone_legacy": base["legacy_phone"],
        "phone_pps_quirk": base["pps_quirk_phone"],
        "laptop_65w": base["laptop_65w"],
        "laptop_100w": base["laptop_100w"],
        "laptop_epr": base["laptop_epr"],
        "tablet_pd": DeviceProfile("tablet_pd", 15000, 3000),
        "tablet_no_pps": DeviceProfile("tablet_no_pps", 15000, 3000,
                                       prefer_pps=True, quirks=("no_pps",)),
        "handheld_15v": DeviceProfile("handheld_15v", 15000, 3000, prefer_pps=True,
                                      pps_min_mv=5000, pps_max_mv=15000, pps_current_ma=3000),
        "basic_device": base["basic_device"],
    }


def cell(r) -> str:
    if not r.ok:
        return "NO"
    tag = {"PD Fixed": "F", "PD PPS": "P"}.get(r.protocol, r.protocol)
    return f"{tag}{r.voltage_mv // 1000}V/{r.current_ma / 1000:.1f}A" + ("*" if r.limited_by_cable else "")


def collect_rows() -> list[dict]:
    devs, chs, cbs = interop_devices(), chargers(), cables()
    rows = []
    for dk, dev in devs.items():
        for ck, ch in chs.items():
            for cbk, cb in cbs.items():
                rows.append({"device": dk, "category": CATEGORY[dk], "charger": ck,
                             "cable": cbk, "dev": dev, "res": run_compat(ch, dev, cb)})
    return rows


def print_capabilities() -> None:
    print("== 充电器能力（modeled） ==")
    for ck, ch in chargers().items():
        max_w = max((getattr(p, "power_w", lambda: 0.0)() for p in ch.pdos), default=0.0)
        print(f"  {ck:<11} pdos={len(ch.pdos)} max_power={max_w:5.1f}W legacy={ch.legacy}")
    print("\n== 线缆能力（modeled） ==")
    for ck, cb in cables().items():
        eff_i = 3000 if not cb.e_marked else min(5000, cb.rated_current_ma)
        epr = cb.e_marked and cb.epr_capable
        print(f"  {ck:<5} e_marked={cb.e_marked!s:<5} rated={cb.rated_current_ma}mA "
              f"effective={eff_i}mA epr={epr}")


def print_matrix(rows: list[dict]) -> None:
    print("\n== 兼容矩阵（固定 3A 线缆 c3a；F=PD Fixed P=PD PPS *=线缆受限） ==")
    chs = list(chargers())
    print(f"{'device (类别)':<24}" + "".join(f"{c:<12}" for c in chs))
    by_key = {(r["device"], r["charger"]): r["res"] for r in rows if r["cable"] == "c3a"}
    for dk, dev in interop_devices().items():
        line = f"{dk} ({CATEGORY[dk]})"
        print(f"{line:<24}" + "".join(f"{cell(by_key[(dk, c)]):<12}" for c in chs))


def print_cable_sensitivity() -> None:
    print("\n== 线缆敏感性（同一 charger/device，换 c3a/c5a/epr5a） ==")
    devs, chs, cbs = interop_devices(), chargers(), cables()
    for dk, ck in [("laptop_100w", "100w"), ("laptop_epr", "240w"), ("handheld_15v", "65w")]:
        parts = []
        for cbk, cb in cbs.items():
            r = run_compat(chs[ck], devs[dk], cb)
            parts.append(f"{cbk}={cell(r)}")
        print(f"  {dk + '@' + ck:<22} " + "  ".join(parts))


def quirk_report(rows: list[dict]) -> None:
    print("\n== 已知 quirk 统计（modeled） ==")
    declared = {r["device"]: r["dev"].quirks for r in rows if r["dev"].quirks}
    for dk in sorted(declared):
        print(f"  declared {dk:<16} quirks={list(declared[dk])}")
    applied = Counter()
    for r in rows:
        if r["device"] == "phone_pps_quirk" and any(
                "quirk pps_max_15v applied" in n for n in r["res"].notes):
            applied["pps_max_15v"] += 1
        if r["device"] == "tablet_no_pps" and r["res"].protocol == "PD Fixed":
            applied["no_pps"] += 1
    for q in ("pps_max_15v", "no_pps", "no_pps_above_15v"):
        print(f"  applied  {q:<16} {applied.get(q, 0):>3}/{len(rows)} combos")
    print("  注：no_pps_above_15v 仅在 DeviceProfile 中声明，practice_d_compat 未实现该谓词 -> 需实测确认。")


def print_summary(rows: list[dict]) -> None:
    ok = sum(r["res"].ok for r in rows)
    failed = len(rows) - ok
    fallback = sum(r["res"].fallback for r in rows)
    legacy = sum(r["res"].protocol in LEGACY_PROTOCOLS for r in rows)
    cable_lim = sum(r["res"].limited_by_cable for r in rows)
    quirk_combos = sum(bool(r["dev"].quirks) for r in rows)
    print("\n== 汇总（150 组合 = 10 设备 × 5 充电器 × 3 线缆） ==")
    print(f"  total={len(rows)} ok={ok} failed={failed} ok_rate={100.0 * ok / len(rows):.1f}%")
    print(f"  fallback={fallback} legacy_fallback={legacy} cable_limited={cable_lim} "
          f"quirk_device_combos={quirk_combos}")
    by_cat = defaultdict(lambda: [0, 0])
    for r in rows:
        by_cat[r["category"]][1] += 1
        by_cat[r["category"]][0] += int(r["res"].ok)
    for cat, (c_ok, total) in by_cat.items():
        print(f"  category {cat:<5} ok={c_ok:>3}/{total:<3} ({100.0 * c_ok / total:.1f}%)")
    by_charger = defaultdict(lambda: [0, 0])
    for r in rows:
        by_charger[r["charger"]][1] += 1
        by_charger[r["charger"]][0] += int(r["res"].ok)
    for ck, (c_ok, total) in by_charger.items():
        print(f"  charger  {ck:<11} ok={c_ok:>3}/{total:<3} cable_limited="
              f"{sum(1 for r in rows if r['charger'] == ck and r['res'].limited_by_cable)}")


def main() -> None:
    print_capabilities()
    rows = collect_rows()
    print_matrix(rows)
    print_cable_sensitivity()
    quirk_report(rows)
    print_summary(rows)
    print("\n== Evidence 分类 ==")
    print(f"  [modeled] {len(rows)}/{len(rows)} 行由 practice_d_compat.run_compat 确定性仿真生成。")
    print("  [bench-required] e-marker 实际读取、PPS 精度、线缆 IR 压降、热降额与真实设备灰名单。")
    print("  结论：本矩阵只证明模型行为与 quirk 逻辑，不代表实物兼容性认证。")


if __name__ == "__main__":
    main()
