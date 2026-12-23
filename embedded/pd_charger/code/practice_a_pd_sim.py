#!/usr/bin/env python3
"""Practice A：Type-C/PD 报文与 Source/Sink 状态机仿真。

场景：
- fixed_20v：65W 适配器给笔记本 20V/3.25A
- pps_charge：100W 适配器给手机先 PPS 9V/3A，再降到 5V/2A
- reject_overcurrent：Sink 在 3.25A PDO 上请求 5A，被 Reject
- goodcrc_retry：第一次 Request 的 GoodCRC 丢失，重试成功
- goodcrc_exhaust：Request 连续 3 次 GoodCRC 丢失，触发 Hard Reset
- soft_reset：握手后 Soft Reset，保功率合同但重置 Message ID
- get_source_cap：握手后重新读取 Source_Capabilities
- cable_3a_limit：3A 线缆上请求 5A，被线缆能力限制到 3A
- epr_48v_cable_check：240W 48V/5A 需要 EPR e-marker 线缆
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

from pd_core import (
    FixedPDO, PPSAPDO, PDSimulator, PD_REV_30, Contract,
    standard_source_pdos, validate_source_pdos, decode_rdo_fixed,
)

SCENARIOS = [
    "fixed_20v",
    "pps_charge",
    "reject_overcurrent",
    "goodcrc_retry",
    "goodcrc_exhaust",
    "soft_reset",
    "get_source_cap",
    "cable_3a_limit",
    "epr_48v_cable_check",
]


@dataclass
class Cable:
    """把线缆能力从协议栈里独立出来：协议协商成功 ≠ 线缆允许。"""

    name: str = "passive-3a"
    e_marked: bool = False
    rated_current_ma: int = 3000
    epr_capable: bool = False

    def limit(self, voltage_mv: int, current_ma: int) -> tuple[int, int, bool]:
        """返回实际可提供的 (voltage_mv, current_ma, limited)。"""
        limited = False
        v = voltage_mv
        i = current_ma
        if i > 3000 and not (self.e_marked and self.rated_current_ma >= i):
            i = min(i, 3000)
            limited = True
        if i > self.rated_current_ma:
            i = self.rated_current_ma
            limited = True
        if v > 20000 and not (self.e_marked and self.epr_capable):
            v = 20000
            limited = True
        return v, i, limited


def _summary(res, **extra) -> dict:
    out = {
        "ok": res.ok,
        "contract": res.contract.describe(),
        "voltage_mv": res.contract.voltage_mv,
        "current_ma": res.contract.current_ma,
        "final_state": res.final_state,
        "tx": res.messages_sent,
        "retries": res.retries,
        "hard_resets": res.hard_resets,
        "soft_resets": res.soft_resets,
    }
    out.update(extra)
    return out


def run_fixed_20v() -> dict:
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    res = sim.request_fixed(4, 3250)
    return _summary(res, trace=res.trace)


def run_pps_charge() -> dict:
    sim = PDSimulator(standard_source_pdos("100w"))
    assert sim.attach()
    r1 = sim.request_pps(5, 9000, 3000)
    first = Contract(**r1.contract.__dict__)
    r2 = sim.request_pps(5, 5000, 2000)
    return {
        "ok": r1.ok and r2.ok,
        "step1": first.describe(),
        "step2": r2.contract.describe(),
        "voltage_mv": r2.contract.voltage_mv,
        "current_ma": r2.contract.current_ma,
        "tx": sim.tx_index,
        "trace": sim.trace,
    }


def run_reject_overcurrent() -> dict:
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    res = sim.request_fixed(4, 5000)  # PDO #4 是 20V/3.25A
    return _summary(res, trace=res.trace)


def run_goodcrc_retry() -> dict:
    # tx_index=1 是 Source_Capabilities，=2 是第一次 Request
    sim = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2,))
    assert sim.attach()
    res = sim.request_fixed(4, 3250)
    return _summary(res, trace=res.trace)


def run_goodcrc_exhaust() -> dict:
    # Request 最多 3 次尝试（max_retries=2）：tx=2,3,4 全部丢 GoodCRC
    sim = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2, 3, 4))
    assert sim.attach()
    res = sim.request_fixed(4, 3250)
    return _summary(res, trace=res.trace)


def run_soft_reset() -> dict:
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    res = sim.request_fixed(4, 3250)
    before = res.contract.describe()
    ok = sim.soft_reset("sink")
    after = sim.contract.describe()
    return {
        "ok": ok and before == after,
        "before": before,
        "after": after,
        "soft_resets": sim.soft_resets,
        "src_msg_id": sim.source_msg_id,
        "snk_msg_id": sim.sink_msg_id,
        "trace": sim.trace,
    }


def run_get_source_cap() -> dict:
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    r = sim.request_fixed(4, 3250)
    ok = sim.get_source_cap()
    caps = sum(1 for line in sim.trace if "Source_Capabilities" in line)
    return {
        "ok": r.ok and ok,
        "contract": r.contract.describe(),
        "source_cap_frames": caps,
        "trace": sim.trace,
    }


def run_cable_3a_limit() -> dict:
    cable = Cable("passive-3a", e_marked=False, rated_current_ma=3000)
    v, i, limited = cable.limit(20000, 5000)
    sim = PDSimulator(standard_source_pdos("100w"))
    assert sim.attach()
    res = sim.request_fixed(4, min(5000, i))
    return _summary(res, cable=(v, i), cable_limited=limited, trace=res.trace)


def run_epr_48v_cable_check() -> dict:
    good = Cable("epr-5a", e_marked=True, rated_current_ma=5000, epr_capable=True)
    bad = Cable("passive-3a", e_marked=False, rated_current_ma=3000, epr_capable=False)
    gv, gi, gl = good.limit(48000, 5000)
    bv, bi, bl = bad.limit(48000, 5000)
    return {
        "good_cable": (gv, gi, gl),
        "bad_cable": (bv, bi, bl),
        "good_ok": (gv, gi) == (48000, 5000),
        "bad_limited": bl and bv == 20000 and bi == 3000,
    }


DISPATCH = {
    "fixed_20v": run_fixed_20v,
    "pps_charge": run_pps_charge,
    "reject_overcurrent": run_reject_overcurrent,
    "goodcrc_retry": run_goodcrc_retry,
    "goodcrc_exhaust": run_goodcrc_exhaust,
    "soft_reset": run_soft_reset,
    "get_source_cap": run_get_source_cap,
    "cable_3a_limit": run_cable_3a_limit,
    "epr_48v_cable_check": run_epr_48v_cable_check,
}


def scenario(name: str) -> dict:
    return DISPATCH[name]()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    args = ap.parse_args()
    names = SCENARIOS if args.scenario == "all" else [args.scenario]
    for name in names:
        r = scenario(name)
        brief = {k: v for k, v in r.items() if k != "trace"}
        print(f"SCENARIO {name:<22} {brief}")


if __name__ == "__main__":
    main()
