#!/usr/bin/env python3
"""Ch 28：自动化 HIL（pytest 夹具模型 / 仪器抽象 / 故障注入 / 回归矩阵）。

PSU/电子负载/协议分析仪均为内存模型；真实 CI HIL 需接仪器、安全联锁与校准。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from charger_power import PowerStage, ProtectionMonitor
from pd_core import PDSimulator, standard_source_pdos
from practice_d_compat import cables, chargers, devices, run_compat

class ProgrammablePSU:
    def __init__(self, voltage_mv: int = 24000, current_limit_ma: int = 5000):
        self.voltage_mv, self.current_limit_ma = voltage_mv, current_limit_ma
        self.enabled, self.fault = True, None
    def inject(self, fault: str | None) -> None: self.fault = fault
    def output(self) -> tuple[int, int]:
        if not self.enabled or self.fault == "dropout": return 0, 0
        if self.fault == "ovp_glitch": return int(self.voltage_mv * 1.3), self.current_limit_ma
        return self.voltage_mv, self.current_limit_ma
    def reset(self) -> None: self.fault, self.enabled = None, True

class ElectronicLoad:
    def __init__(self, set_ma: int = 0, mode: str = "CC"):
        self.set_ma, self.mode, self.enabled, self.fault = set_ma, mode, False, None
    def inject(self, fault: str | None) -> None: self.fault = fault
    def read(self, vbus_mv: int, contract_i_ma: int, cable_limit_ma: int = 5000) -> tuple[int, int]:
        if not self.enabled: return vbus_mv, 0
        if self.fault == "short": return 0, min(6000, contract_i_ma)
        return vbus_mv, min(self.set_ma, contract_i_ma, cable_limit_ma)
    def reset(self) -> None: self.fault, self.enabled, self.set_ma = None, False, 0

class ProtocolAnalyzer:
    """协议分析仪抽象：封装 PDSimulator 并记录抓包 trace。"""
    def __init__(self, pdos, *, drop_goodcrc=(), bad_crc=()):
        self.pdos = list(pdos)
        self.faults = {"drop_goodcrc": tuple(drop_goodcrc), "bad_crc": tuple(bad_crc)}
        self.sim = PDSimulator(self.pdos, **self.faults); self.capture: list[str] = []
    def _call(self, name: str, *args):
        res = getattr(self.sim, name)(*args); self.capture = list(self.sim.trace); return res
    def attach(self): return self._call("attach")
    def fixed(self, i: int, ma: int): return self._call("request_fixed", i, ma)
    def pps(self, i: int, mv: int, ma: int): return self._call("request_pps", i, mv, ma)
    def soft_reset(self, sender: str = "sink"): return self._call("soft_reset", sender)
    def stats(self) -> dict:
        s = self.sim
        return {"tx": s.tx_index, "retries": s.retries, "hard_resets": s.hard_resets, "soft_resets": s.soft_resets}
    def reset(self) -> None:
        self.sim = PDSimulator(self.pdos, **self.faults); self.capture = []

class HILHarness:
    def __init__(self):
        self.psu, self.load = ProgrammablePSU(), ElectronicLoad()
        self.analyzer: ProtocolAnalyzer | None = None
    def __enter__(self): self.psu.reset(); self.load.reset(); return self
    def __exit__(self, *exc): self.teardown()
    def attach_analyzer(self, pdos, **faults) -> ProtocolAnalyzer:
        self.analyzer = ProtocolAnalyzer(pdos, **faults); return self.analyzer
    def teardown(self) -> None:
        self.psu.reset(); self.load.reset()
        if self.analyzer: self.analyzer.reset()

PYTEST_FIXTURES = [("hil_psu", "function", [], "psu.output_off"), ("hil_load", "function", [], "load.disable"),
                   ("hil_analyzer", "function", [], "analyzer.reset"),
                   ("hil_harness", "function", ["hil_psu", "hil_load", "hil_analyzer"], "harness.teardown")]

def c_attach_fixed20(h: HILHarness):
    a = h.attach_analyzer(standard_source_pdos("65w")); r = a.fixed(4, 3250) if a.attach() else None
    ok = bool(r and r.ok and r.contract.voltage_mv == 20000 and r.contract.current_ma == 3250)
    return ok, f"contract={r.contract.describe()} tx={a.stats()['tx']}"

def c_pps_9v3a(h: HILHarness):
    a = h.attach_analyzer(standard_source_pdos("100w")); a.attach(); r = a.pps(5, 9000, 3000)
    return r.ok and r.contract.voltage_mv == 9000 and r.contract.current_ma == 3000, \
        f"contract={r.contract.describe()} retries={a.stats()['retries']}"

def c_goodcrc_retry(h: HILHarness):
    a = h.attach_analyzer(standard_source_pdos("65w"), drop_goodcrc=(2,)); a.attach()
    r, st = a.fixed(4, 3250), a.stats()
    return r.ok and st["retries"] == 1 and st["hard_resets"] == 0, \
        f"retries={st['retries']} hard_resets={st['hard_resets']}"

def c_goodcrc_exhaust(h: HILHarness):
    a = h.attach_analyzer(standard_source_pdos("65w"), drop_goodcrc=(2, 3, 4)); a.attach()
    r, st = a.fixed(4, 3250), a.stats()
    return (not r.ok) and st["hard_resets"] == 1, f"ok={r.ok} hard_resets={st['hard_resets']}"

def c_ocp_trip_latch(h: HILHarness):
    mon = ProtectionMonitor(debounce_ms=5)
    for _ in range(6): mon.sample(20000, 3600, 60.0)
    tripped = mon.tripped.code if mon.tripped else None
    latched = bool(mon.tripped and mon.tripped.latched)
    fresh = ProtectionMonitor(debounce_ms=5)
    for _ in range(10): fresh.sample(20000, 1000, 60.0)
    return tripped == "OCP" and latched and fresh.tripped is None, \
        f"trip={tripped} latched={latched} power_cycle_clear={fresh.tripped is None}"

def c_ovp_injection(h: HILHarness):
    h.psu.inject("ovp_glitch"); v, _ = h.psu.output(); mon = ProtectionMonitor()
    for _ in range(6): mon.sample(v, 1000, 45.0)
    h.psu.reset(); tripped = mon.tripped.code if mon.tripped else None
    return tripped == "OVP" and v > 21500, f"psu={v}mV trip={tripped}"

def c_cable_3a_limit(h: HILHarness):
    r = run_compat(chargers()["100w"], devices()["laptop_100w"], cables()["c3a"])
    return r.ok and r.limited_by_cable and r.current_ma <= 3000, \
        f"contract={r.contract} cable_limited={r.limited_by_cable}"

def c_thermal_derate(h: HILHarness):
    op = PowerStage(vin_mv=27000, efficiency=0.90, rth_c_per_w=18.0, ambient_c=45.0).operate(20000, 5000)
    return op["tj_c"] >= 95.0 and op["derate"] < 1.0, \
        f"tj={op['tj_c']}C derate={op['derate']} eff={op['eff']}"

def c_soft_reset(h: HILHarness):
    a = h.attach_analyzer(standard_source_pdos("65w")); a.attach(); r = a.fixed(4, 3250)
    before = r.contract.describe(); ok = a.soft_reset("sink"); after = a.sim.contract.describe()
    return ok and before == after and a.stats()["soft_resets"] == 1, \
        f"contract={before} soft_resets={a.stats()['soft_resets']}"

CASES = [("attach_fixed20", c_attach_fixed20, True), ("pps_9v3a", c_pps_9v3a, True),
         ("goodcrc_retry", c_goodcrc_retry, True), ("goodcrc_exhaust", c_goodcrc_exhaust, True),
         ("ocp_trip_latch", c_ocp_trip_latch, True), ("ovp_injection", c_ovp_injection, True),
         ("cable_3a_limit", c_cable_3a_limit, False), ("thermal_derate", c_thermal_derate, False),
         ("soft_reset", c_soft_reset, False)]

CI_STAGES = [("1_lint_type", "ruff + mypy/pyright", "static 0 error"),
             ("2_unit", "pd_core/practice 测试 + 6 脚本 smoke", "100% pass"),
             ("3_hil_smoke", "attach + 20V/3.25A + PPS 9V/3A", "100% pass"),
             ("4_regression", "全回归 + 故障注入", "critical_failures == 0"),
             ("5_report", "发布报告 + 与基线 diff", "无 >5% 时序/效率回退")]

PASS_CRITERIA = [
    "critical cases 100% pass（attach/fixed/PPS/GoodCRC/OCP/OVP）",
    "GoodCRC retry: retries <= 1 且 hard_resets == 0",
    "GoodCRC exhaust: hard_resets == 1 且无失控重试",
    "握手时序满足 tSenderResponse / tPSTransition 预算", "标称用例无非预期 OVP/OCP/OTP 跳闸",
    "65W 效率 >= 90%，待机 <= 50mW（设计目标）",
]

def main() -> int:
    print("== 1. pytest 夹具模型 ==")
    for name, scope, deps, td in PYTEST_FIXTURES:
        print(f"  {name:<13} scope={scope:<8} deps={deps} teardown={td}")
    print("  依赖链: hil_psu + hil_load + hil_analyzer -> hil_harness（每用例 setup/teardown）")
    print("\n== 2. 仪器抽象自检（模拟） ==")
    with HILHarness() as h:
        h.psu.inject("dropout"); drop_v = h.psu.output()[0]
        h.psu.reset(); h.psu.inject("ovp_glitch"); ovp_v = h.psu.output()[0]
        h.load.enabled, h.load.set_ma = True, 3000
        lv, li = h.load.read(20000, 3250, 3000)
    print(f"  PSU dropout -> vbus={drop_v}mV；OVP glitch -> vbus={ovp_v}mV")
    print(f"  Load 3A + cable 3A limit -> vbus={lv}mV ibus={li}mA")
    print("  故障注入: dropout / ovp_glitch / short / drop_goodcrc / bad_crc / 3A 线缆 / 高热阻")
    print("\n== 3. 回归矩阵（模拟 HIL） ==")
    results = []
    with HILHarness() as h:
        for cid, fn, critical in CASES:
            ok, evidence = fn(h); h.teardown(); results.append((cid, ok, critical, evidence))
            print(f"  {'PASS' if ok else 'FAIL'} {cid:<18} critical={str(critical):<5} {evidence}")
    passed = sum(ok for _, ok, _, _ in results)
    crit_fail = sum(1 for _, ok, crit, _ in results if crit and not ok)
    print("\n== 4. CI 流程与通过判据 ==")
    for name, what, gate in CI_STAGES:
        print(f"  {name:<13} {what:<34} gate: {gate}")
    for i, crit in enumerate(PASS_CRITERIA, 1):
        print(f"  criterion {i}: {crit}")
    verdict = "PASS" if crit_fail == 0 and passed == len(results) else "FAIL"
    print("\n== 模拟 HIL 运行报告（simulated, not hardware） ==")
    print(f"  total={len(results)} pass={passed} fail={len(results) - passed} "
          f"pass_rate={100.0 * passed / len(results):.1f}% critical_failures={crit_fail} verdict={verdict}")
    print("  限制：仪器与固件均为内存模型；真实 HIL 需安全联锁、真实仪器与校准。")
    return 0 if verdict == "PASS" else 1

if __name__ == "__main__":
    sys.exit(main())
