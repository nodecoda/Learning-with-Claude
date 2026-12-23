#!/usr/bin/env python3
"""Practice B：充电器功率级 / 充电曲线 / 保护 / 多口预算仿真。"""
from __future__ import annotations

import argparse

from charger_power import (
    Battery, PortRequest, PowerStage, ProtectionMonitor, allocate_power,
    quantize_avs, quantize_pps,
)

SCENARIOS = [
    "pps_quantization",
    "power_65w",
    "power_epr_240w",
    "thermal_limit",
    "battery_curve",
    "protection_ovp",
    "protection_ocp",
    "protection_otp",
    "protection_scp",
    "multiport_65w",
]


def thermal_limited_current(ps: PowerStage, vout_mv: int, requested_ma: int) -> int:
    """二分查找：在不触发降额（Tj <= derate_tj_c）前提下的最大电流。"""
    lo, hi = 0, requested_ma
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ps.operate(vout_mv, mid)["tj_c"] <= ps.derate_tj_c:
            lo = mid
        else:
            hi = mid - 1
    return lo


def run_pps_quantization() -> dict:
    samples = []
    for v, i in [(9003, 3010), (21001, 3500), (3000, 500), (15000, 2000)]:
        qv, qi = quantize_pps(v, i)
        samples.append((v, i, qv, qi))
    avs = quantize_avs(48333, 5010)
    return {"pps": samples, "avs": avs}


def run_power_65w() -> dict:
    ps = PowerStage(vin_mv=24000)
    op = ps.operate(20000, 3250)
    return {"mode": op["mode"], "p_out_w": op["p_out_w"], "eff": op["eff"],
            "p_loss_w": op["p_loss_w"], "tj_c": op["tj_c"], "ripple_ma": op["ripple_ma"]}


def run_power_epr_240w() -> dict:
    ps = PowerStage(vin_mv=54000, rth_c_per_w=4.0, ambient_c=25.0)
    op = ps.operate(48000, 5000)
    return {"mode": op["mode"], "p_out_w": op["p_out_w"], "eff": op["eff"],
            "p_loss_w": op["p_loss_w"], "tj_c": op["tj_c"], "p_in_w": op["p_in_w"]}


def run_thermal_limit() -> dict:
    hot = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=45.0)
    raw = hot.operate(20000, 5000)
    safe_i = thermal_limited_current(hot, 20000, 5000)
    safe = hot.operate(20000, safe_i)
    return {"raw_tj_c": raw["tj_c"], "raw_derate": raw["derate"],
            "safe_current_ma": safe_i, "safe_p_out_w": safe["p_out_w"],
            "safe_tj_c": safe["tj_c"], "safe_derate": safe["derate"]}


def run_battery_curve() -> dict:
    bat = Battery(capacity_mah=5000, soc_pct=0)
    samples = bat.run(4200, 3000, dt_s=60, max_steps=400)
    modes: list[str] = []
    for s in samples:
        if not modes or modes[-1] != s["mode"]:
            modes.append(s["mode"])
    return {
        "modes": modes,
        "steps": len(samples),
        "final_soc": samples[-1]["soc_pct"],
        "terminated": samples[-1]["terminated"],
    }


def _protection(vbus_mv: int, ibus_ma: int, tj_c: float) -> dict:
    mon = ProtectionMonitor(debounce_ms=5)
    tripped = None
    for _ in range(8):
        f = mon.sample(vbus_mv, ibus_ma, tj_c)
        if f is not None:
            tripped = f.code
            break
    return {"fault": tripped, "latched": bool(mon.tripped)}


def run_protection_ovp() -> dict:
    return _protection(22000, 2000, 60.0)


def run_protection_ocp() -> dict:
    return _protection(20000, 3500, 60.0)


def run_protection_otp() -> dict:
    return _protection(20000, 2000, 115.0)


def run_protection_scp() -> dict:
    return _protection(200, 800, 40.0)


def run_multiport_65w() -> dict:
    reqs = [PortRequest("laptop", 65.0), PortRequest("phone", 20.0)]
    return allocate_power(65.0, reqs)


DISPATCH = {
    "pps_quantization": run_pps_quantization,
    "power_65w": run_power_65w,
    "power_epr_240w": run_power_epr_240w,
    "thermal_limit": run_thermal_limit,
    "battery_curve": run_battery_curve,
    "protection_ovp": run_protection_ovp,
    "protection_ocp": run_protection_ocp,
    "protection_otp": run_protection_otp,
    "protection_scp": run_protection_scp,
    "multiport_65w": run_multiport_65w,
}


def scenario(name: str) -> dict:
    return DISPATCH[name]()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    args = ap.parse_args()
    names = SCENARIOS if args.scenario == "all" else [args.scenario]
    for name in names:
        print(f"SCENARIO {name:<20} {scenario(name)}")


if __name__ == "__main__":
    main()
