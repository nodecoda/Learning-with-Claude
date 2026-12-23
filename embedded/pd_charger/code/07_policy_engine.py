#!/usr/bin/env python3
"""Ch 07：PD 策略引擎——Source/Sink 状态机、Accept/PS_RDY、超时/重试/复位。"""
from __future__ import annotations

from pd_core import PDSimulator, standard_source_pdos


def show(title: str, sim: PDSimulator, result) -> None:
    print(f"\n== {title} ==")
    print(f"ok={result.ok} state={result.final_state} contract={result.contract.describe()} "
          f"tx={result.messages_sent} retries={result.retries} hard_resets={result.hard_resets}")
    for line in result.trace:
        print("  " + line)


def main() -> None:
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    r = sim.request_fixed(4, 3250)
    show("65W -> 20V/3.25A 固定档", sim, r)

    sim = PDSimulator(standard_source_pdos("100w"))
    assert sim.attach()
    r1 = sim.request_pps(5, 9000, 3000)
    r2 = sim.request_pps(5, 5000, 2000)
    show("100W -> PPS 9V/3A -> PPS 5V/2A", sim, r2)
    print("  first:", r1.contract.describe(), "second:", r2.contract.describe())

    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    r = sim.request_fixed(4, 5000)
    show("请求 5A 超过 PDO 3.25A -> Reject", sim, r)

    sim = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2,))
    assert sim.attach()
    r = sim.request_fixed(4, 3250)
    show("第一次 Request GoodCRC 丢失 -> 重试成功", sim, r)

    sim = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2, 3, 4))
    assert sim.attach()
    r = sim.request_fixed(4, 3250)
    show("连续三次 GoodCRC 丢失 -> Hard Reset", sim, r)

    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    r = sim.request_fixed(4, 3250)
    ok = sim.soft_reset("sink")
    print("\n== Soft Reset ==")
    print(f"ok={ok} contract_kept={sim.contract.describe()} "
          f"src_msg_id={sim.source_msg_id} snk_msg_id={sim.sink_msg_id} soft_resets={sim.soft_resets}")


if __name__ == "__main__":
    main()
