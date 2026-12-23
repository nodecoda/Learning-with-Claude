"""Final Project 验收测试：端到端雷达 ECU 仿真的 pytest 套件。

运行：
    .scratch/radar-env/bin/pytest -q embedded/mmwave_radar/code/final_test.py

所有用例使用独立随机 virtual CAN channel 与临时目录，可重复运行。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_ecu_sim as F  # noqa: E402


def test_normal_end_to_end_detections_and_uds() -> None:
    res = F.run_scenario("normal", frames=4)
    assert res.passed, res.checks
    assert res.state == "RUN"
    assert res.frames == 4 and res.frames_dropped == 0
    assert res.detections == 12
    assert res.detections_per_frame == pytest.approx(3.0)
    assert res.dtcs == [] and res.uds_dtcs == []
    assert res.active_partition == "A" and res.version == "1.0.0"
    assert res.uds_version == "RDR-01.00.00"
    assert res.cal_bank == "A" and res.cal_version == 3
    assert res.bist_ok is True
    assert res.q15_match is True
    assert res.q15_sqnr_db is not None and res.q15_sqnr_db > 80.0
    assert res.can_tx == 4
    assert res.deadline_slack_us > 40_000.0
    # 多帧 VIN 响应与 BIST 例程结果都在日志里出现。
    assert any("req=22 F1 90" in line and "62 F1 90" in line for line in res.log)
    assert any("req=31 01 02 01" in line and "resp=71 01 02 01 00" in line for line in res.log)


def test_uds_query_version_dtc_and_clear_isolation() -> None:
    with F.RadarEcuSim("fault_rf") as sim:
        assert sim.boot() is False
        sim.start_uds()

        ver = sim.uds(b"\x22\xF1\x95")
        assert ver.ok and ver.final == b"\x62\xF1\x95" + b"RDR-01.00.00"

        dtc = sim.uds(b"\x19\x02\x08")
        assert dtc.ok and dtc.final is not None
        assert dtc.final[:3] == b"\x59\x02\xFF"
        entry = sim.ecu.read_dtcs()[0]
        assert entry.code == "C1003"
        assert dtc.final[3:7] == b"\xC1\x00\x03" + bytes([entry.status])

        count = sim.uds(b"\x19\x01\x08")
        assert count.final == b"\x59\x01\xFF\x01\x00\x01"

        assert sim.uds(b"\x10\x03").final == b"\x50\x03"
        locked = sim.uds(b"\x14\xFF\xFF\xFF")
        assert locked.nrc == 0x33
        assert sim.unlock_security() is True
        assert sim.uds(b"\x14\xFF\xFF\xFF").final == b"\x54"

        after_clear = sim.uds(b"\x19\x02\x08")
        assert after_clear.final == b"\x59\x02\xFF"
        # 清除 DTC 不等于解除物理故障隔离。
        assert sim.ecu.faults.safety == "SAFE_STATE"
        assert sim.ecu.radar_available is False

        routine = sim.uds(b"\x31\x01\x02\x01")
        assert routine.final == b"\x71\x01\x02\x01\x01"


def test_fault_rf_enters_safe_state_with_dtc() -> None:
    res = F.run_scenario("fault_rf")
    assert res.passed, res.checks
    assert res.state == "SAFE_STATE"
    assert res.frames == 0 and res.detections == 0
    assert res.can_tx == 0
    assert res.dtcs == ["C1003"] and res.uds_dtcs == ["C1003"]
    assert res.cal_bank == "A"
    assert res.bist_ok is False
    assert res.active_partition == "A" and res.version == "1.0.0"


def test_missing_cal_rejects_boot() -> None:
    res = F.run_scenario("missing_cal")
    assert res.passed, res.checks
    assert res.state == "SAFE_STATE"
    assert res.frames == 0 and res.detections == 0
    assert res.dtcs == ["U0301"] and res.uds_dtcs == ["U0301"]
    assert res.cal_version is None
    assert res.bist_ok is False
    assert res.uds_version == "RDR-01.00.00"


def test_ota_ok_switches_active_partition_and_version() -> None:
    res = F.run_scenario("ota_ok")
    assert res.passed, res.checks
    assert res.ota_result == "confirmed"
    assert res.active_partition == "B" and res.version == "1.1.0"
    assert res.uds_version == "RDR-01.01.00"
    assert res.state == "RUN"
    assert res.frames == 4 and res.detections == 12 and res.can_tx == 4
    assert res.dtcs == []
    assert "active=B(1.1.0)" in res.ota_describe
    assert "A=1.0.0" in res.ota_describe


def test_ota_bad_signature_rejected_old_version_available() -> None:
    with F.RadarEcuSim("ota_bad_sig") as sim:
        res = F.execute_scenario(sim)
        assert not (sim.dir / "slot_B.bin").exists()
        assert not (sim.dir / "slot_B.tmp").exists()
    assert res.passed, res.checks
    assert res.ota_result == "rejected"
    assert res.active_partition == "A" and res.version == "1.0.0"
    assert res.uds_version == "RDR-01.00.00"
    assert res.state == "RUN"
    assert res.frames == 4 and res.detections == 12
    assert "B=empty" in res.ota_describe


def test_ota_powerloss_rolls_back_and_old_slot_boots() -> None:
    with F.RadarEcuSim("ota_powerloss") as sim:
        res = F.execute_scenario(sim)
        assert not (sim.dir / "slot_B.bin").exists()
        assert not (sim.dir / "slot_B.tmp").exists()
        assert sim.ota.meta["pending"] is None
        assert sim.ota.meta["active"] == "A"
    assert res.passed, res.checks
    assert res.ota_result == "rollback"
    assert res.active_partition == "A" and res.version == "1.0.0"
    assert res.uds_version == "RDR-01.00.00"
    assert res.state == "RUN"
    assert res.frames == 4 and res.detections == 12
    assert "B=empty" in res.ota_describe and "pending=None" in res.ota_describe


def test_long_run_no_crash_and_drop_statistics() -> None:
    res = F.run_scenario("normal", frames=48)
    assert res.passed, res.checks
    assert res.frames == 48 and res.frames_dropped == 0
    assert res.detections == 144
    assert res.can_tx == 48
    assert res.q15_match is True

    normal = F.pipeline_stats(48)
    assert normal["done"] == 48 and normal["drops"] == 0
    overload = F.pipeline_stats(100, overload_factor=100.0)
    assert overload["drops"] > 0
    assert overload["done"] < 100
    assert overload["done"] + overload["drops"] == 100


def test_runtime_overtemp_degrades_and_channel_fault_safes() -> None:
    hot = F.run_scenario("normal", frames=6, overtemp_at=1)
    assert hot.passed, hot.checks
    assert hot.state == "DEGRADED"
    assert hot.dtcs == ["C1005"] and hot.uds_dtcs == ["C1005"]
    assert hot.frames == 6 and hot.detections == 18
    assert any("DEGRADED" in line for line in hot.log)

    chan = F.run_scenario("normal", frames=6, channel_fault_at=2)
    assert chan.passed, chan.checks
    assert chan.state == "SAFE_STATE"
    assert chan.dtcs == ["C1006"] and chan.uds_dtcs == ["C1006"]
    assert chan.frames == 4 and chan.detections == 12
    assert chan.can_tx == 4


def test_cli_all_json_and_repeatable_channels(capsys: pytest.CaptureFixture[str]) -> None:
    rc = F.main(["--scenario", "all", "--frames", "2", "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert len(data) == 6
    assert all(item["passed"] for item in data)
    by_name = {item["scenario"]: item for item in data}
    assert by_name["normal"]["detections"] == 6
    assert by_name["fault_rf"]["state"] == "SAFE_STATE"
    assert by_name["ota_ok"]["active_partition"] == "B"
    assert by_name["ota_ok"]["version"] == "1.1.0"
    assert by_name["ota_bad_sig"]["ota_result"] == "rejected"
    assert by_name["ota_powerloss"]["ota_result"] == "rollback"
    assert by_name["missing_cal"]["dtcs"] == ["U0301"]

    channels: list[str] = []
    for _ in range(2):
        assert F.main(["--scenario", "normal", "--json"]) == 0
        run = json.loads(capsys.readouterr().out)[0]
        assert run["detections"] == 12
        channels.append(run["channel"])
    assert channels[0] != channels[1]
