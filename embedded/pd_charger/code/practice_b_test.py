from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from practice_b_charger import SCENARIOS, scenario, thermal_limited_current
from charger_power import PowerStage


def test_all_scenarios_deterministic() -> None:
    assert {n: scenario(n) for n in SCENARIOS} == {n: scenario(n) for n in SCENARIOS}


def test_pps_and_avs_quantization() -> None:
    r = scenario("pps_quantization")
    assert r["pps"][0] == (9003, 3010, 9000, 3000)
    assert r["pps"][1] == (21001, 3500, 21000, 3000)
    assert r["pps"][2] == (3000, 500, 3300, 500)
    assert r["avs"] == (48000, 5000)


def test_power_65w_and_240w() -> None:
    r65 = scenario("power_65w")
    assert r65["mode"] == "buck" and r65["p_out_w"] == 65.0
    assert r65["eff"] == 0.93 and r65["p_loss_w"] > 0
    r240 = scenario("power_epr_240w")
    assert r240["mode"] == "buck" and r240["p_out_w"] == 240.0
    assert r240["p_in_w"] > 240.0


def test_thermal_derating_finds_safe_current() -> None:
    r = scenario("thermal_limit")
    assert r["raw_tj_c"] > 125.0 and r["raw_derate"] == 0.0
    assert 0 < r["safe_current_ma"] < 5000
    assert r["safe_tj_c"] <= 95.0
    ps = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=45.0)
    assert thermal_limited_current(ps, 20000, 5000) == r["safe_current_ma"]


def test_battery_curve_modes() -> None:
    r = scenario("battery_curve")
    assert r["modes"] == ["PRECHARGE", "CC", "CV", "DONE"]
    assert r["terminated"] and r["final_soc"] > 95.0


def test_protections() -> None:
    assert scenario("protection_ovp") == {"fault": "OVP", "latched": True}
    assert scenario("protection_ocp") == {"fault": "OCP", "latched": True}
    assert scenario("protection_otp") == {"fault": "OTP", "latched": True}
    assert scenario("protection_scp") == {"fault": "SCP", "latched": True}


def test_multiport_budget() -> None:
    r = scenario("multiport_65w")
    assert r["laptop"] + r["phone"] == 65.0
    assert r["laptop"] > r["phone"] > 0
