#!/usr/bin/env python3
"""Final Project：端到端 USB PD 充电器仿真。

整合：
- Type-C/PD Source/Sink 协商（Practice A / pd_core）
- 线缆 e-marker / 3A/5A / EPR 能力（Practice A/D）
- 充电器功率级、效率、热与保护（Practice B / charger_power）
- 电池预充/CC/CV/截止曲线（Practice B）
- 多协议回退（QC/BC1.2）与兼容性 quirk（Practice D）
- 故障注入：GoodCRC 丢失/耗尽、Hard Reset 恢复、OVP 安全态、热降额

边界：所有功率/温度数字来自公开参数化的教学模型，不是实测；
真实产品需用示波器、电子负载、协议分析仪和温箱验证（guided）。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

from charger_power import Battery, PowerStage, ProtectionMonitor, allocate_power, PortRequest
from pd_core import FixedPDO, PDSimulator, standard_source_pdos
from practice_a_pd_sim import Cable
from practice_d_compat import ChargerProfile, DeviceProfile, run_compat

SCENARIOS = [
    "normal_20v",
    "pps_charge",
    "avs_adjust",
    "epr_48v",
    "cable_3a_fallback",
    "goodcrc_retry",
    "hard_reset_recovery",
    "ovp_safe_state",
    "thermal_derate",
    "legacy_qc",
    "multi_port",
]


def _ps_for(voltage_mv: int) -> PowerStage:
    if voltage_mv > 20000:
        # 240W EPR 级：假设前级 DC bus 54V，Rth 更低（教学假设）
        return PowerStage(vin_mv=54000, rth_c_per_w=4.0, ambient_c=25.0)
    return PowerStage(vin_mv=24000, rth_c_per_w=8.0, ambient_c=25.0)


@dataclass
class FinalReport:
    scenario: str
    ok: bool
    info: dict

    def line(self) -> str:
        state = "PASS" if self.ok else "FAIL"
        return f"SCENARIO {self.scenario:<20} {state} {self.info}"


def _compat(charger: str, device: str, cable: str, drop=()) -> tuple[ChargerProfile, DeviceProfile, Cable]:
    from practice_d_compat import cables, chargers, devices
    return chargers()[charger], devices()[device], cables()[cable]


def _run_compat(charger: str, device: str, cable: str, drop=()):
    ch, dev, cab = _compat(charger, device, cable)
    return run_compat(ch, dev, cab, drop_goodcrc=drop)


def _battery_metrics(voltage_mv: int, current_ma: int, *, soc0: float = 20.0,
                     dt_s: int = 60, steps: int = 30) -> dict:
    bat = Battery(capacity_mah=5000, soc_pct=soc0)
    samples = bat.run(max(voltage_mv, 4200), min(current_ma, 3000), dt_s=dt_s, max_steps=steps)
    return {
        "battery_mode": samples[-1]["mode"],
        "battery_soc": samples[-1]["soc_pct"],
        "battery_steps": len(samples),
    }


def scenario_normal_20v() -> FinalReport:
    r = _run_compat("65w", "laptop_65w", "c3a")
    ps = _ps_for(r.voltage_mv) if r.ok else _ps_for(5000)
    op = ps.operate(r.voltage_mv, max(1, r.current_ma))
    ok = r.ok and r.voltage_mv == 20000 and r.current_ma == 3000 and r.limited_by_cable
    info = {"protocol": r.protocol, "contract": r.contract,
            "p_out_w": op["p_out_w"], "eff": op["eff"], "tj_c": op["tj_c"],
            "cable_limited": r.limited_by_cable}
    return FinalReport("normal_20v", ok, info)


def scenario_pps_charge() -> FinalReport:
    r = _run_compat("100w", "android_pps", "c3a")
    ps = _ps_for(r.voltage_mv) if r.ok else _ps_for(5000)
    op = ps.operate(r.voltage_mv, max(1, r.current_ma))
    bat = _battery_metrics(r.voltage_mv, r.current_ma, soc0=30.0)
    ok = r.ok and r.protocol == "PD PPS" and r.voltage_mv == 11000
    info = {"protocol": r.protocol, "contract": r.contract, "p_out_w": op["p_out_w"],
            "tj_c": op["tj_c"], **bat}
    return FinalReport("pps_charge", ok, info)


def scenario_avs_adjust() -> FinalReport:
    # EPR 240W 适配器，笔记本请求 AVS 28V/5A；演示 AVS 100mV/50mA 量化
    from charger_power import quantize_avs
    from pd_core import EPRAVSAPDO, decode_pdo
    pdo = EPRAVSAPDO(15000, 48000, 240)
    dec = decode_pdo(pdo.encode())
    v, i = quantize_avs(28003, 5010, min_mv=dec.min_voltage_mv, max_mv=dec.max_voltage_mv)
    ps = _ps_for(v)
    op = ps.operate(v, i)
    ok = (v, i) == (28000, 5000) and op["p_out_w"] == 140.0
    info = {"pdo": dec.describe(), "avs_request": (v, i),
            "p_out_w": op["p_out_w"], "eff": op["eff"], "tj_c": op["tj_c"]}
    return FinalReport("avs_adjust", ok, info)


def scenario_epr_48v() -> FinalReport:
    r = _run_compat("240w", "laptop_epr", "epr5a")
    ps = _ps_for(r.voltage_mv) if r.ok else _ps_for(5000)
    op = ps.operate(r.voltage_mv, max(1, r.current_ma))
    ok = r.ok and r.voltage_mv == 48000 and r.current_ma == 5000
    info = {"protocol": r.protocol, "contract": r.contract, "p_out_w": op["p_out_w"],
            "p_in_w": op["p_in_w"], "eff": op["eff"], "tj_c": op["tj_c"]}
    return FinalReport("epr_48v", ok, info)


def scenario_cable_3a_fallback() -> FinalReport:
    r = _run_compat("100w", "laptop_100w", "c3a")
    ok = r.ok and r.voltage_mv == 20000 and r.current_ma == 3000 and r.limited_by_cable
    info = {"protocol": r.protocol, "contract": r.contract, "cable_limited": r.limited_by_cable,
            "notes": r.notes}
    return FinalReport("cable_3a_fallback", ok, info)


def scenario_goodcrc_retry() -> FinalReport:
    r = _run_compat("65w", "laptop_65w", "c3a", drop=(2,))
    ok = r.ok and r.voltage_mv == 20000
    info = {"protocol": r.protocol, "contract": r.contract, "recovered": r.ok}
    return FinalReport("goodcrc_retry", ok, info)


def scenario_hard_reset_recovery() -> FinalReport:
    # 1) 第一次 Request 的 3 次尝试都丢 GoodCRC -> 触发 Hard Reset
    bad = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2, 3, 4))
    assert bad.attach()
    first = bad.request_fixed(4, 3250)
    # 2) 重新插入后，重新 attach 并走 5V 安全合同，验证能恢复而不是死机
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    res = sim.request_fixed(1, 1500)
    ok = (not first.ok) and first.hard_resets == 1 and res.ok and res.contract.voltage_mv == 5000
    info = {"first_ok": first.ok, "first_hard_resets": first.hard_resets,
            "recovery_contract": res.contract.describe(),
            "state": res.final_state}
    return FinalReport("hard_reset_recovery", ok, info)


def scenario_ovp_safe_state() -> FinalReport:
    mon = ProtectionMonitor(debounce_ms=5)
    fault = None
    for _ in range(8):
        fault = mon.sample(22500, 2000, 55.0)
        if fault is not None:
            break
    ok = fault is not None and fault.code == "OVP" and mon.tripped is not None
    info = {"fault": fault.code if fault else None, "latched": bool(mon.tripped),
            "vbus": 0, "state": "SAFE_STATE"}
    return FinalReport("ovp_safe_state", ok, info)


def scenario_thermal_derate() -> FinalReport:
    # 高温环境下，闭环把电流从 5A 降到可持续值
    hot = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=45.0)
    lo, hi = 0, 5000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if hot.operate(20000, mid)["tj_c"] <= hot.derate_tj_c:
            lo = mid
        else:
            hi = mid - 1
    op = hot.operate(20000, lo)
    ok = 0 < lo < 5000 and op["tj_c"] <= 95.0 and op["p_out_w"] < 100.0
    info = {"requested_ma": 5000, "derated_ma": lo, "p_out_w": op["p_out_w"],
            "tj_c": op["tj_c"], "derate": op["derate"]}
    return FinalReport("thermal_derate", ok, info)


def scenario_legacy_qc() -> FinalReport:
    r = _run_compat("legacy_only", "legacy_phone", "c3a")
    ok = r.ok and r.protocol == "QC3" and r.fallback
    info = {"protocol": r.protocol, "contract": r.contract, "fallback": r.fallback}
    return FinalReport("legacy_qc", ok, info)


def scenario_multi_port() -> FinalReport:
    alloc = allocate_power(65.0, [PortRequest("laptop", 65.0), PortRequest("phone", 20.0)])
    ok = round(alloc["laptop"] + alloc["phone"], 1) == 65.0 and alloc["laptop"] >= 45.0
    info = {"allocation_w": alloc, "total_w": sum(alloc.values()), "limit_w": 65.0}
    return FinalReport("multi_port", ok, info)


DISPATCH = {
    "normal_20v": scenario_normal_20v,
    "pps_charge": scenario_pps_charge,
    "avs_adjust": scenario_avs_adjust,
    "epr_48v": scenario_epr_48v,
    "cable_3a_fallback": scenario_cable_3a_fallback,
    "goodcrc_retry": scenario_goodcrc_retry,
    "hard_reset_recovery": scenario_hard_reset_recovery,
    "ovp_safe_state": scenario_ovp_safe_state,
    "thermal_derate": scenario_thermal_derate,
    "legacy_qc": scenario_legacy_qc,
    "multi_port": scenario_multi_port,
}


def run_scenario(name: str) -> FinalReport:
    return DISPATCH[name]()


def run_all() -> list[FinalReport]:
    return [run_scenario(name) for name in SCENARIOS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    args = ap.parse_args()
    reports = run_all() if args.scenario == "all" else [run_scenario(args.scenario)]
    for r in reports:
        print(r.line())
    if args.scenario == "all":
        print(f"FINAL SUMMARY scenarios={len(reports)} pass={all(r.ok for r in reports)}")


if __name__ == "__main__":
    main()
