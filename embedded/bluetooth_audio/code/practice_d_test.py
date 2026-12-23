from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from practice_d_device import Device, scenario

SCENARIOS = ["normal", "rf_fault", "audio_fault", "low_battery", "ota_ok", "ota_bad"]


def test_all_scenarios_pass() -> None:
    for name in SCENARIOS:
        ok, info = scenario(name)
        assert ok, (name, info)


def test_normal_event_trace() -> None:
    d = Device()
    assert d.boot()
    d.connect(185); d.configure(); d.start_audio()
    s = d.stream(frames=4, loss={1})
    d.stop_audio(); d.disconnect()
    assert s == {"frames": 4, "gaps": 1}
    assert d.mtu == 185
    assert "POST rf=PASS" in d.events
    assert "OTA" not in " ".join(d.events)
    assert d.state == "ADVERTISING"


def test_invalid_transitions_rejected() -> None:
    d = Device()
    try:
        d.connect()
    except RuntimeError:
        pass
    else:
        raise AssertionError("connect before boot should fail")
    d.boot()
    try:
        d.start_audio()
    except RuntimeError:
        pass
    else:
        raise AssertionError("audio before configure should fail")


def test_fault_safe_state_and_recover() -> None:
    d = Device(rf_ok=False)
    assert d.boot() is False
    assert d.state == "SAFE_STATE" and d.dtcs == ["C1001"]
    d.recover()
    assert d.state == "SAFE_STATE"  # 故障源未清除，不允许硬恢复
    d.rf_ok = True
    d.recover()
    assert d.state == "ADVERTISING" and d.dtcs == []


def test_ota_rollback() -> None:
    d = Device(); d.boot()
    d.stage_ota(b"good" * 8, "1.1.0")
    assert d.ota_commit(False) is False
    assert d.version == "1.0.0" and d.active_slot == "A"


def test_deterministic() -> None:
    assert [scenario(n) for n in SCENARIOS] == [scenario(n) for n in SCENARIOS]
