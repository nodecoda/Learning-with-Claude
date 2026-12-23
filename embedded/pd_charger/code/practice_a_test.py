from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from practice_a_pd_sim import Cable, SCENARIOS, scenario


def test_all_scenarios_deterministic() -> None:
    a = {name: scenario(name) for name in SCENARIOS}
    b = {name: scenario(name) for name in SCENARIOS}
    assert a == b


def test_fixed_20v_contract() -> None:
    r = scenario("fixed_20v")
    assert r["ok"] and r["voltage_mv"] == 20000 and r["current_ma"] == 3250
    assert r["final_state"] == "SRC_READY" and r["tx"] == 4 and r["retries"] == 0


def test_pps_two_steps() -> None:
    r = scenario("pps_charge")
    assert r["ok"]
    assert r["step1"] == "pps pdo#5 9000mV/3000mA"
    assert r["step2"] == "pps pdo#5 5000mV/2000mA"
    assert r["tx"] == 7


def test_reject_overcurrent_stays_at_5v() -> None:
    r = scenario("reject_overcurrent")
    assert not r["ok"] and r["voltage_mv"] == 5000 and r["current_ma"] == 0
    assert r["final_state"] == "SRC_CAPABILITY"
    assert any("Reject" in line for line in r["trace"])


def test_goodcrc_retry_success() -> None:
    r = scenario("goodcrc_retry")
    assert r["ok"] and r["retries"] == 1 and r["voltage_mv"] == 20000


def test_goodcrc_exhaust_triggers_hard_reset() -> None:
    r = scenario("goodcrc_exhaust")
    assert not r["ok"] and r["retries"] == 2 and r["hard_resets"] == 1
    assert r["contract"] == "default pdo#0 5000mV/0mA"
    assert r["final_state"] == "SRC_DISABLED"


def test_soft_reset_keeps_contract_and_resets_ids() -> None:
    r = scenario("soft_reset")
    assert r["ok"] and r["before"] == r["after"]
    assert r["soft_resets"] == 1 and r["src_msg_id"] == 0 and r["snk_msg_id"] == 0


def test_get_source_cap_reports_twice() -> None:
    r = scenario("get_source_cap")
    assert r["ok"] and r["source_cap_frames"] == 2


def test_cable_3a_limit() -> None:
    r = scenario("cable_3a_limit")
    assert r["ok"] and r["voltage_mv"] == 20000 and r["current_ma"] == 3000
    assert r["cable_limited"] is True


def test_epr_cable_requirement() -> None:
    r = scenario("epr_48v_cable_check")
    assert r["good_ok"] and r["bad_limited"]
    assert r["good_cable"] == (48000, 5000, False)
    assert r["bad_cable"] == (20000, 3000, True)


def test_cable_limit_direct() -> None:
    c3 = Cable("3a", e_marked=False, rated_current_ma=3000)
    assert c3.limit(20000, 3250) == (20000, 3000, True)
    c5 = Cable("5a", e_marked=True, rated_current_ma=5000, epr_capable=True)
    assert c5.limit(48000, 5000) == (48000, 5000, False)
