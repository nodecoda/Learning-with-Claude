#!/usr/bin/env python3
"""Practice D：兼容性矩阵、线缆能力、PPS quirk 与故障注入。

真实产品里“协议握手成功”只是一半；另一半是：
- 线缆 e-marker / 电流 / EPR 能力；
- 设备 PPS 偏好与 quirk（灰名单）；
- 私有快充（QC/AFC/SCP/UFCS）与 PD 的优先级；
- 异常注入（GoodCRC 丢失、CRC 错误）后的恢复。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from pd_core import (
    FixedPDO, PDSimulator, PPSAPDO, standard_source_pdos,
)
from practice_a_pd_sim import Cable


@dataclass
class DeviceProfile:
    name: str
    max_voltage_mv: int = 20000
    max_current_ma: int = 3250
    prefer_pps: bool = False
    pps_min_mv: int = 3300
    pps_max_mv: int = 11000
    pps_current_ma: int = 3000
    epr: bool = False
    legacy: tuple[str, ...] = ()
    quirks: tuple[str, ...] = ()


@dataclass
class ChargerProfile:
    name: str
    pdos: list
    legacy: tuple[str, ...] = ()
    fault_drop_goodcrc: tuple[int, ...] = ()


@dataclass
class CompatResult:
    charger: str
    device: str
    cable: str
    ok: bool
    protocol: str
    contract: str
    fallback: bool
    limited_by_cable: bool
    voltage_mv: int = 5000
    current_ma: int = 0
    notes: list[str] = field(default_factory=list)

    def brief(self) -> dict:
        return {
            "ok": self.ok,
            "protocol": self.protocol,
            "contract": self.contract,
            "fallback": self.fallback,
            "cable_limited": self.limited_by_cable,
            "notes": self.notes,
        }


def _cable_rating(cable: Cable, epr_needed: bool) -> tuple[int, bool]:
    """返回 (最大电流 mA, 是否支持 EPR)。"""
    if cable.e_marked and cable.rated_current_ma >= 5000:
        max_i = 5000
    elif cable.e_marked:
        max_i = cable.rated_current_ma
    else:
        max_i = min(3000, cable.rated_current_ma)
    supports_epr = cable.e_marked and cable.epr_capable
    if epr_needed and not supports_epr:
        return max_i, False
    return max_i, supports_epr


def _effective_pdos(charger: ChargerProfile, cable: Cable) -> tuple[list, list[bool], list[str]]:
    """按线缆能力裁剪 PDO 表，返回 (pdos, clamped_flags, notes)。"""
    notes: list[str] = []
    max_i, epr_ok = _cable_rating(cable, epr_needed=False)
    out: list = []
    clamped: list[bool] = []
    for pdo in charger.pdos:
        if isinstance(pdo, FixedPDO):
            v = pdo.voltage_mv
            i = pdo.max_current_ma
            if v > 20000 and not epr_ok:
                notes.append(f"drop {v}mV PDO: cable not EPR")
                continue
            flag = i > max_i
            if flag:
                notes.append(f"clamp {v}mV PDO {i}->{max_i}mA by cable")
                pdo = FixedPDO(v, max_i, dual_role=pdo.dual_role, usb_comm=pdo.usb_comm,
                               data_swap=pdo.data_swap)
            out.append(pdo)
            clamped.append(flag)
        elif isinstance(pdo, PPSAPDO):
            flag = pdo.max_current_ma > max_i
            if flag:
                notes.append(f"clamp PPS {pdo.max_current_ma}->{max_i}mA by cable")
            i = min(pdo.max_current_ma, max_i)
            vmax = min(pdo.max_voltage_mv, 21000)
            out.append(PPSAPDO(pdo.min_voltage_mv, vmax, i))
            clamped.append(flag)
        else:
            out.append(pdo)
            clamped.append(False)
    return out, clamped, notes


def run_compat(charger: ChargerProfile, device: DeviceProfile,
               cable: Cable, *, drop_goodcrc: tuple[int, ...] = ()) -> CompatResult:
    pdos, clamped, notes = _effective_pdos(charger, cable)
    epr_limited = device.epr and not any(
        isinstance(p, FixedPDO) and p.voltage_mv > 20000 for p in pdos)
    common_legacy = [p for p in device.legacy if p in charger.legacy]
    # 选一个最优合同：设备 prefer_pps 时优先 PPS，否则按功率选固定档。
    pps_candidates: list[tuple[float, int, str, int, int, bool]] = []
    fixed_candidates: list[tuple[float, int, str, int, int, bool]] = []
    for idx, pdo in enumerate(pdos, 1):
        flag = clamped[idx - 1] if idx - 1 < len(clamped) else False
        if isinstance(pdo, FixedPDO):
            if pdo.voltage_mv <= device.max_voltage_mv:
                cur = min(pdo.max_current_ma, device.max_current_ma)
                if pdo.voltage_mv == 5000:
                    cur = min(cur, 3000)
                if cur > 0:
                    fixed_candidates.append((pdo.voltage_mv * cur / 1e6, idx, "fixed",
                                             pdo.voltage_mv, cur, flag))
        elif isinstance(pdo, PPSAPDO) and device.prefer_pps and "no_pps" not in device.quirks:
            vmax = min(pdo.max_voltage_mv, device.pps_max_mv)
            vmin = max(pdo.min_voltage_mv, device.pps_min_mv)
            if "pps_max_15v" in device.quirks:
                vmax = min(vmax, 15000)
            if vmax >= vmin:
                v = (vmax // 20) * 20
                cur = min(pdo.max_current_ma, device.pps_current_ma)
                if cur > 0:
                    pps_candidates.append((v * cur / 1e6, idx, "pps", v, cur, flag))

    candidates = pps_candidates if (device.prefer_pps and pps_candidates) else fixed_candidates
    best = max(candidates, key=lambda x: x[0]) if candidates else None
    need_legacy = (best is None) or (best[2] == "fixed" and best[3] == 5000 and device.max_voltage_mv > 5000)
    if best and not need_legacy:
        _p, idx, kind, v, i, flag = best
        sim = PDSimulator(pdos, drop_goodcrc=drop_goodcrc)
        if not sim.attach():
            return CompatResult(charger.name, device.name, cable.name, False, "PD",
                                "default pdo#0 5000mV/0mA", False, flag, 5000, 0, notes)
        res = sim.request_pps(idx, v, i) if kind == "pps" else sim.request_fixed(idx, i)
        if res.ok:
            if "pps_max_15v" in device.quirks and kind == "pps":
                notes.append("quirk pps_max_15v applied")
            return CompatResult(charger.name, device.name, cable.name, True,
                                f"PD {'PPS' if kind == 'pps' else 'Fixed'}",
                                res.contract.describe(), False, flag or epr_limited,
                                res.contract.voltage_mv, res.contract.current_ma, notes)
    # 传统快充回退
    if common_legacy:
        proto = common_legacy[0]
        return CompatResult(charger.name, device.name, cable.name, True,
                            proto, f"legacy {proto} 9000mV/2000mA", True,
                            False, 9000, 2000, notes + ["fallback to legacy protocol"])
    # 最后：PD 5V 基础供电或 BC1.2
    sim = PDSimulator(pdos, drop_goodcrc=drop_goodcrc)
    ok_attach = sim.attach()
    if ok_attach and pdos:
        res = sim.request_fixed(1, min(1500, device.max_current_ma))
        if res.ok:
            return CompatResult(charger.name, device.name, cable.name, True, "PD Fixed",
                                res.contract.describe(), True, False,
                                res.contract.voltage_mv, res.contract.current_ma,
                                notes + ["fallback to 5V default"])
    return CompatResult(charger.name, device.name, cable.name, False, "none",
                        "no contract", True, False, 5000, 0,
                        notes + ["no usable protocol"])


# ---------------------------------------------------------------------------
# 预置设备 / 充电器 / 线缆
# ---------------------------------------------------------------------------
def chargers() -> dict[str, ChargerProfile]:
    return {
        "65w": ChargerProfile("65w", standard_source_pdos("65w"), legacy=("QC3", "AFC")),
        "100w": ChargerProfile("100w", standard_source_pdos("100w"), legacy=("QC4", "SCP")),
        "240w": ChargerProfile("240w", standard_source_pdos("240w"), legacy=("QC4",)),
        "5v_only": ChargerProfile("5v_only", [FixedPDO(5000, 1500)]),
        "legacy_only": ChargerProfile("legacy_only", [FixedPDO(5000, 1500)], legacy=("QC3", "AFC")),
    }


def devices() -> dict[str, DeviceProfile]:
    return {
        "android_pps": DeviceProfile("android_pps", 11000, 3000, prefer_pps=True,
                                     pps_max_mv=11000, pps_current_ma=3000, legacy=("QC3",)),
        "laptop_65w": DeviceProfile("laptop_65w", 20000, 3250),
        "laptop_100w": DeviceProfile("laptop_100w", 20000, 5000),
        "laptop_epr": DeviceProfile("laptop_epr", 48000, 5000, epr=True),
        "legacy_phone": DeviceProfile("legacy_phone", 9000, 2000, legacy=("QC3",)),
        "pps_quirk_phone": DeviceProfile("pps_quirk_phone", 20000, 3000, prefer_pps=True,
                                         pps_max_mv=21000, pps_current_ma=3000,
                                         quirks=("pps_max_15v", "no_pps_above_15v")),
        "basic_device": DeviceProfile("basic_device", 5000, 1500),
    }


def cables() -> dict[str, Cable]:
    return {
        "c3a": Cable("c3a", e_marked=False, rated_current_ma=3000),
        "c5a": Cable("c5a", e_marked=True, rated_current_ma=5000, epr_capable=False),
        "epr5a": Cable("epr5a", e_marked=True, rated_current_ma=5000, epr_capable=True),
    }


SCENARIOS = [
    "android_pps",
    "laptop_65w",
    "laptop_100w_cable5a",
    "laptop_100w_cable3a",
    "epr_240w_good_cable",
    "epr_240w_bad_cable",
    "legacy_phone",
    "pps_quirk",
    "basic_5v",
    "goodcrc_retry_compat",
    "matrix",
]


def _run(charger: str, device: str, cable: str, *, drop=()) -> CompatResult:
    return run_compat(chargers()[charger], devices()[device], cables()[cable],
                      drop_goodcrc=drop)


def scenario(name: str) -> dict:
    if name == "android_pps":
        return _run("65w", "android_pps", "c3a").brief()
    if name == "laptop_65w":
        return _run("65w", "laptop_65w", "c3a").brief()
    if name == "laptop_100w_cable5a":
        return _run("100w", "laptop_100w", "c5a").brief()
    if name == "laptop_100w_cable3a":
        return _run("100w", "laptop_100w", "c3a").brief()
    if name == "epr_240w_good_cable":
        return _run("240w", "laptop_epr", "epr5a").brief()
    if name == "epr_240w_bad_cable":
        return _run("240w", "laptop_epr", "c5a").brief()
    if name == "legacy_phone":
        return run_compat(chargers()["legacy_only"], devices()["legacy_phone"],
                          Cable("legacy-a", e_marked=False, rated_current_ma=3000)).brief()
    if name == "pps_quirk":
        return _run("100w", "pps_quirk_phone", "c3a").brief()
    if name == "basic_5v":
        return _run("5v_only", "basic_device", "c3a").brief()
    if name == "goodcrc_retry_compat":
        return _run("65w", "laptop_65w", "c3a", drop=(2,)).brief()
    if name == "matrix":
        rows = []
        for cname, ch in chargers().items():
            for dname, dev in devices().items():
                for cable in ("c3a", "c5a", "epr5a"):
                    r = run_compat(ch, dev, cables()[cable])
                    rows.append({"charger": cname, "device": dname, "cable": cable,
                                 "ok": r.ok, "protocol": r.protocol,
                                 "contract": r.contract, "cable_limited": r.limited_by_cable})
        return {"total": len(rows), "ok": sum(r["ok"] for r in rows),
                "cable_limited": sum(r["cable_limited"] for r in rows), "rows": rows}
    raise KeyError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    args = ap.parse_args()
    names = SCENARIOS if args.scenario == "all" else [args.scenario]
    for name in names:
        r = scenario(name)
        if name == "matrix":
            print(f"SCENARIO matrix total={r['total']} ok={r['ok']} cable_limited={r['cable_limited']}")
            for row in r["rows"][:6]:
                print("  ", row)
        else:
            print(f"SCENARIO {name:<24} {r}")


if __name__ == "__main__":
    main()
