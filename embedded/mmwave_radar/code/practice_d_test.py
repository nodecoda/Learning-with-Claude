"""练习 D 参考实现的 pytest 验收测试（全部使用内存或 pytest 临时目录）。"""
from __future__ import annotations

from pathlib import Path

import pytest

import practice_d_ecu as d


def _package(version: str = "1.1.0", size: int = 39) -> bytes:
    payload = (b"RADAR-FW-" + version.encode("ascii") + bytes(range(size)))[:size]
    return d.make_package(version, payload)


def test_normal_boot_reaches_run() -> None:
    ecu = d.RadarEcu(config=d.FaultConfig(ambient_temp_c=25.0),
                     calibration=d.factory_calibration())
    assert ecu.start() is True
    assert ecu.state is d.EcuState.RUN
    assert ecu.radar_available is True
    assert [r.name for r in ecu.bist_report.results] == ["memory", "registers", "adc", "rf"]
    assert ecu.bist_report.watchdog_feeds == 3
    assert ecu.read_dtcs() == []
    result = ecu.run_operation(frames=3, temp_c=45.0)
    assert result == {"state": "RUN", "safety": "NORMAL", "frames_emitted": 3}
    assert any("phase_comp=+1.20deg" in event.message for event in ecu.events)


def test_calibration_missing_enters_safe_state() -> None:
    ecu = d.RadarEcu()
    assert ecu.start() is False
    assert ecu.state is d.EcuState.SAFE_STATE
    assert ecu.radar_available is False
    assert [x.code for x in ecu.read_dtcs()] == ["U0301"]
    assert any("A=missing" in event.message for event in ecu.events)


def test_calibration_corrupt_active_falls_back_to_backup() -> None:
    ecu = d.RadarEcu()
    ecu.cal_store.write(d.CalibrationRecord(cal_version=3))
    ecu.cal_store.write(d.CalibrationRecord(cal_version=4))
    ecu.cal_store.corrupt("B")
    assert ecu.start() is True
    assert ecu.state is d.EcuState.RUN
    assert ecu.calibration is not None and ecu.calibration.cal_version == 3
    assert "fallback B->A" in ecu.cal_store.events


def test_both_calibration_banks_corrupt_fails_safe() -> None:
    ecu = d.RadarEcu()
    ecu.cal_store.write(d.CalibrationRecord(cal_version=3))
    ecu.cal_store.write(d.CalibrationRecord(cal_version=4))
    ecu.cal_store.corrupt("A")
    ecu.cal_store.corrupt("B")
    assert ecu.start() is False
    assert ecu.state is d.EcuState.SAFE_STATE
    assert [x.code for x in ecu.read_dtcs()] == ["U0301"]


@pytest.mark.parametrize(
    ("config", "expected_code", "failed_test"),
    [
        (d.FaultConfig(adc_stuck=True), "C1002", "adc"),
        (d.FaultConfig(rf_pll_unlock=True), "C1003", "rf"),
    ],
)
def test_bist_failure_fails_safe(config: d.FaultConfig, expected_code: str,
                                 failed_test: str) -> None:
    ecu = d.RadarEcu(config=config, calibration=d.factory_calibration())
    assert ecu.start() is False
    assert ecu.state is d.EcuState.SAFE_STATE
    assert ecu.radar_available is False
    assert [x.code for x in ecu.read_dtcs()] == [expected_code]
    assert ecu.bist_report.first_fail is not None
    assert ecu.bist_report.first_fail.name == failed_test
    assert all(event.state != "RUN" for event in ecu.events)


def test_fault_debounce_threshold_and_dtc_confirmation() -> None:
    fm = d.FaultManager()
    fm.start_operation_cycle()
    fm.sample("OVERTEMP", True, {"frame": 1, "temp_c": 105.0})
    fm.sample("OVERTEMP", True, {"frame": 2, "temp_c": 105.0})
    rec = fm.records["OVERTEMP"]
    assert rec.debounce == 2
    assert rec.fault_active is False
    assert rec.status & d.TF == 0
    assert fm.safety == "NORMAL"
    assert fm.read_dtcs() == []

    fm.sample("OVERTEMP", True, {"frame": 3, "temp_c": 105.0})
    assert rec.fault_active is True
    assert rec.status & d.TF
    assert fm.safety == "DEGRADED"
    fm.finish_cycle()
    entries = fm.read_dtcs()
    assert len(entries) == 1
    assert entries[0].code == "C1005"
    assert entries[0].status & d.CDTC
    assert entries[0].active is True


def test_runtime_overtemp_degrades_and_channel_fault_safes() -> None:
    warm = d.RadarEcu(calibration=d.factory_calibration())
    assert warm.start()
    out = warm.run_operation(frames=6, temp_c=105.0, overtemp_at=1)
    assert out["state"] == "DEGRADED" and out["safety"] == "DEGRADED"
    assert [x.code for x in warm.read_dtcs()] == ["C1005"]
    assert warm.frames_emitted == 6

    channel = d.RadarEcu(calibration=d.factory_calibration())
    assert channel.start()
    out2 = channel.run_operation(frames=6, temp_c=65.0, channel_fault_at=2)
    assert out2["state"] == "SAFE_STATE"
    assert channel.radar_available is False
    assert [x.code for x in channel.read_dtcs()] == ["C1006"]
    assert channel.frames_emitted == 4


def test_dtc_read_clear_preserves_live_fault_isolation() -> None:
    fm = d.FaultManager()
    fm.start_operation_cycle()
    for frame in range(3):
        fm.sample("OVERTEMP", True, {"frame": frame, "temp_c": 108.0})
    fm.finish_cycle()
    assert [x.code for x in fm.read_dtcs()] == ["C1005"]
    assert fm.safety == "DEGRADED"
    assert fm.clear_dtcs() == bytes([0x54])
    assert fm.read_dtcs(mask=d.TF | d.PDTC | d.CDTC | d.TFSLC | d.WIR) == []
    assert fm.records["OVERTEMP"].status == d.TNCSLC | d.TNCTOC
    assert fm.records["OVERTEMP"].fault_active is True
    assert fm.safety == "DEGRADED"

    for _ in range(2):
        fm.sample("OVERTEMP", False)
    assert fm.records["OVERTEMP"].fault_active is False
    assert fm.safety == "NORMAL"


def test_ota_success_switches_slot_after_trial_boot(tmp_path: Path) -> None:
    m = d.OtaManager(tmp_path)
    assert m.describe().startswith("active=A(1.0.0)")
    info = m.download(_package("1.1.0"))
    assert info["target"] == "B"
    assert m.meta["pending"] == {"slot": "B", "version": "1.1.0"}
    assert m.meta["active"] == "A"
    assert m.trace.index("verify signature ok") < next(
        i for i, line in enumerate(m.trace) if "eraseRoutine" in line
    ) < len(m.trace) - 1
    assert m.boot(healthy=True) == {"result": "confirmed", "active": "B", "version": "1.1.0"}
    assert m.meta["pending"] is None and m.meta["active"] == "B"

    reopened = d.OtaManager(tmp_path)
    assert reopened.boot(healthy=True) == {"result": "boot_active", "active": "B", "version": "1.1.0"}


def test_ota_mid_download_power_loss_keeps_old_version(tmp_path: Path) -> None:
    pkg = _package("1.1.0")
    m = d.OtaManager(tmp_path)
    with pytest.raises(d.PowerLoss, match="mid_download"):
        m.download(pkg, crash_stage="mid_download")
    assert (tmp_path / "slot_B.tmp").exists()
    assert not (tmp_path / "slot_B.bin").exists()

    reopened = d.OtaManager(tmp_path)
    assert reopened.meta["active"] == "A"
    assert reopened.meta["pending"] is None
    assert reopened.boot(healthy=True) == {"result": "boot_active", "active": "A", "version": "1.0.0"}
    # 残留 tmp 不阻止下一次下载成功。
    assert reopened.download(pkg)["target"] == "B"


def test_ota_trial_power_loss_persists_attempts_and_rolls_back(tmp_path: Path) -> None:
    m = d.OtaManager(tmp_path, max_attempts=3)
    m.download(_package("1.1.0"))
    with pytest.raises(d.PowerLoss, match="during_trial_boot"):
        m.boot(healthy=True, crash_stage="during_trial_boot")

    reopened = d.OtaManager(tmp_path)
    assert reopened.meta["boot_attempts"] == 1
    assert reopened.boot(healthy=False)["attempt"] == 2
    assert reopened.boot(healthy=False)["attempt"] == 3
    result = reopened.boot(healthy=True)
    assert result["result"] == "rollback"
    assert result["active"] == "A"
    assert reopened.meta["pending"] is None
    assert reopened.meta["slots"]["B"] is None
    assert not (tmp_path / "slot_B.bin").exists()
    assert reopened.boot(healthy=True)["version"] == "1.0.0"


def test_bad_signature_rejected_and_old_version_boots(tmp_path: Path) -> None:
    m = d.OtaManager(tmp_path)
    bad_pkg = d.make_package("1.1.0", b"RADAR-FW-1.1.0", key=b"attacker-key")
    with pytest.raises(d.OtaError, match="signature"):
        m.download(bad_pkg)
    assert m.meta["pending"] is None
    assert m.meta["slots"]["B"] is None
    assert not (tmp_path / "slot_B.bin").exists()
    assert not (tmp_path / "slot_B.tmp").exists()
    assert m.trace[-1] == "verify signature: FAILED (no erase, no write)"
    assert m.boot(healthy=True) == {"result": "boot_active", "active": "A", "version": "1.0.0"}


@pytest.mark.parametrize("version", ["0.9.0", "1.0.0"])
def test_version_downgrade_or_same_rejected(tmp_path: Path, version: str) -> None:
    m = d.OtaManager(tmp_path)
    with pytest.raises(d.OtaError, match="anti-downgrade"):
        m.download(_package(version))
    assert m.meta["pending"] is None
    assert not (tmp_path / "slot_B.bin").exists()
    assert m.boot(healthy=True)["version"] == "1.0.0"


def test_corrupt_staged_image_rolls_back_on_boot(tmp_path: Path) -> None:
    m = d.OtaManager(tmp_path)
    m.download(_package("1.1.0"))
    slot_b = tmp_path / "slot_B.bin"
    data = bytearray(slot_b.read_bytes())
    data[10] ^= 0x01
    slot_b.write_bytes(bytes(data))

    reopened = d.OtaManager(tmp_path)
    result = reopened.boot(healthy=True)
    assert result["result"] == "rollback"
    assert result["active"] == "A"
    assert reopened.meta["slots"]["B"] is None
    assert reopened.boot(healthy=True)["version"] == "1.0.0"


def test_power_loss_after_slot_write_keeps_old_slot_bootable(tmp_path: Path) -> None:
    pkg = _package("1.1.0")
    m = d.OtaManager(tmp_path)
    with pytest.raises(d.PowerLoss, match="after_slot_write"):
        m.download(pkg, crash_stage="after_slot_write")
    assert (tmp_path / "slot_B.bin").exists()
    reopened = d.OtaManager(tmp_path)
    assert reopened.meta["pending"] is None
    assert reopened.meta["slots"]["B"] is None
    assert reopened.boot(healthy=True) == {"result": "boot_active", "active": "A", "version": "1.0.0"}
    assert reopened.download(pkg)["target"] == "B"


def test_power_loss_after_pending_commit_resumes_trial_boot(tmp_path: Path) -> None:
    m = d.OtaManager(tmp_path)
    with pytest.raises(d.PowerLoss, match="after_pending_commit"):
        m.download(_package("1.1.0"), crash_stage="after_pending_commit")
    reopened = d.OtaManager(tmp_path)
    assert reopened.meta["pending"] == {"slot": "B", "version": "1.1.0"}
    assert reopened.meta["active"] == "A"
    assert reopened.boot(healthy=True) == {"result": "confirmed", "active": "B", "version": "1.1.0"}
    assert reopened.boot(healthy=True)["version"] == "1.1.0"
