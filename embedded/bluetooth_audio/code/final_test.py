from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from final_bt_device import (
    BtAudioDevice, OtaManager, SCENARIOS, TwsStream, scenario,
)


def test_all_final_scenarios_pass() -> None:
    for name in SCENARIOS:
        ok, info = scenario(name)
        assert ok, (name, info)


def test_normal_stream_metrics() -> None:
    d = BtAudioDevice()
    assert d.boot()
    d.connect(); d.configure_audio(); assert d.start_audio()
    m = d.stream_audio(frames=25, loss={5, 17})
    assert m["underruns"] == 2
    assert m["fade_snr"] > 5.0
    assert m["tws"]["underruns"] == 0
    assert d.codec == "LC3" and d.bitrate_kbps == 96 and d.frame_ms == 10


def test_ota_verify_and_rollback() -> None:
    o = OtaManager()
    img = b"FW-1.1.0" * 10
    o.download(img, "1.1.0")
    assert o.verify()
    assert o.trial_boot() is True
    assert o.active == "B" and o.version == "1.1.0"
    o2 = OtaManager()
    o2.download(img, "1.1.0")
    o2.pending["crc"] ^= 1
    assert o2.trial_boot() is False
    assert o2.active == "A" and o2.version == "1.0.0"


def test_powerloss_during_trial_keeps_active() -> None:
    d = BtAudioDevice(); d.boot()
    res = d.ota_update(b"FW-1.2.0" * 8, "1.2.0", power_loss=True)
    assert res == "rollback_powerloss"
    assert d.ota.active == "A" and d.ota.version == "1.0.0"


def test_mic_fault_degrades_without_dropping_ble() -> None:
    d = BtAudioDevice(); d.boot(); d.connect(); d.configure_audio(); d.start_audio()
    d.mic_fault()
    assert d.connected_to == "Phone"
    assert d.audio_on is False
    assert d.state == "CONNECTED"
    assert "C2001" in d.dtcs


def test_tws_compensation_prevents_underrun() -> None:
    bad = TwsStream(ppm=20.0).run(frames=300_000, compensate=False)
    good = TwsStream(ppm=20.0).run(frames=300_000, compensate=True)
    assert bad["underruns"] > 0
    assert good["underruns"] == 0 and good["corrections"] > 0


def test_invalid_operations_raise() -> None:
    d = BtAudioDevice()
    for fn in (d.connect, d.start_audio, d.stream_audio):
        try:
            fn()
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"{fn.__name__} should fail before boot")


def test_deterministic() -> None:
    assert [scenario(n) for n in SCENARIOS] == [scenario(n) for n in SCENARIOS]
