from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from final_pd_charger import SCENARIOS, run_scenario


def test_all_scenarios_pass() -> None:
    for name in SCENARIOS:
        r = run_scenario(name)
        assert r.ok, (name, r.info)


def test_normal_20v_metrics() -> None:
    r = run_scenario("normal_20v")
    assert r.info["contract"] == "fixed pdo#4 20000mV/3000mA"
    assert r.info["p_out_w"] == 60.0 and r.info["cable_limited"] is True
    assert r.info["tj_c"] < 95.0


def test_pps_and_avs_metrics() -> None:
    p = run_scenario("pps_charge")
    assert p.info["protocol"] == "PD PPS" and p.info["contract"] == "pps pdo#5 11000mV/3000mA"
    assert p.info["battery_mode"] == "CC" and p.info["battery_soc"] > 50.0
    a = run_scenario("avs_adjust")
    assert a.info["avs_request"] == (28000, 5000) and a.info["p_out_w"] == 140.0


def test_epr_240w() -> None:
    r = run_scenario("epr_48v")
    assert r.info["contract"] == "fixed pdo#7 48000mV/5000mA"
    assert r.info["p_out_w"] == 240.0 and r.info["p_in_w"] > 240.0


def test_fault_scenarios() -> None:
    ovp = run_scenario("ovp_safe_state")
    assert ovp.info["fault"] == "OVP" and ovp.info["state"] == "SAFE_STATE"
    hr = run_scenario("hard_reset_recovery")
    assert hr.info["first_hard_resets"] == 1 and hr.info["recovery_contract"].startswith("fixed pdo#1 5000mV")
    th = run_scenario("thermal_derate")
    assert th.info["derated_ma"] < th.info["requested_ma"] and th.info["tj_c"] <= 95.0


def test_compat_and_multiport() -> None:
    c = run_scenario("cable_3a_fallback")
    assert c.info["contract"] == "fixed pdo#4 20000mV/3000mA" and c.info["cable_limited"]
    l = run_scenario("legacy_qc")
    assert l.info["protocol"] == "QC3" and l.info["fallback"]
    m = run_scenario("multi_port")
    assert m.info["total_w"] == 65.0 and m.info["allocation_w"]["laptop"] > m.info["allocation_w"]["phone"]


def test_deterministic() -> None:
    assert [run_scenario(n).info for n in SCENARIOS] == [run_scenario(n).info for n in SCENARIOS]


def test_invalid_scenario() -> None:
    with pytest.raises(KeyError):
        run_scenario("does_not_exist")
