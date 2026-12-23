from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from practice_d_compat import SCENARIOS, scenario


def test_all_scenarios_deterministic() -> None:
    assert {n: scenario(n) for n in SCENARIOS} == {n: scenario(n) for n in SCENARIOS}


def test_android_pps() -> None:
    r = scenario("android_pps")
    assert r["ok"] and r["protocol"] == "PD PPS"
    assert r["contract"] == "pps pdo#5 11000mV/3000mA"
    assert r["cable_limited"] is False


def test_laptop_65w_cable3a_limits_to_3a() -> None:
    r = scenario("laptop_65w")
    assert r["ok"] and r["contract"] == "fixed pdo#4 20000mV/3000mA"
    assert r["cable_limited"] is True


def test_laptop_100w_cable_variants() -> None:
    r5 = scenario("laptop_100w_cable5a")
    assert r5["contract"] == "fixed pdo#4 20000mV/5000mA" and not r5["cable_limited"]
    r3 = scenario("laptop_100w_cable3a")
    assert r3["contract"] == "fixed pdo#4 20000mV/3000mA" and r3["cable_limited"]


def test_epr_200v_cable() -> None:
    good = scenario("epr_240w_good_cable")
    assert good["contract"] == "fixed pdo#7 48000mV/5000mA" and not good["cable_limited"]
    bad = scenario("epr_240w_bad_cable")
    assert bad["contract"] == "fixed pdo#4 20000mV/5000mA" and bad["cable_limited"]
    assert any("cable not EPR" in n for n in bad["notes"])


def test_legacy_fallback() -> None:
    r = scenario("legacy_phone")
    assert r["protocol"] == "QC3" and r["fallback"] is True


def test_pps_quirk_clamps_to_15v() -> None:
    r = scenario("pps_quirk")
    assert r["protocol"] == "PD PPS" and r["contract"] == "pps pdo#5 15000mV/3000mA"
    assert any("pps_max_15v" in n for n in r["notes"])


def test_basic_5v_and_retry() -> None:
    r = scenario("basic_5v")
    assert r["contract"] == "fixed pdo#1 5000mV/1500mA" and r["ok"]
    r2 = scenario("goodcrc_retry_compat")
    assert r2["ok"] and r2["contract"] == "fixed pdo#4 20000mV/3000mA"


def test_matrix_shape() -> None:
    m = scenario("matrix")
    assert m["total"] == 105 and m["ok"] == 105
    assert 0 < m["cable_limited"] < m["total"]
