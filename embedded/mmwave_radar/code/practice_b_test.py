"""Practice B pytest suite：虚拟 CAN 上的 UDS 诊断节点。

运行：
    .scratch/radar-env/bin/pytest -q embedded/mmwave_radar/code/practice_b_test.py
所有用例使用独立随机 channel，避免 virtual 总线互相干扰。
"""
from __future__ import annotations

import importlib.util
import time
import uuid
from pathlib import Path

import can
import pytest

NODE_PATH = Path(__file__).with_name("practice_b_uds_node.py")
_spec = importlib.util.spec_from_file_location("practice_b_uds_node", NODE_PATH)
assert _spec and _spec.loader
pb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pb)

VIN = b"LSVAM4187C2184321"
SW_VERSION = b"RDR-01.04.02"
UID = uuid.uuid4().hex


@pytest.fixture
def node():
    channel = f"pb_test_{UID}_{uuid.uuid4().hex[:8]}"
    srv = pb.UdsDiagnosticNode(
        channel=channel,
        fd=True,
        timeout=0.5,
        pending_delay_s=0.08,
        lockout_s=0.15,
    )
    srv.start()
    bus = can.Bus(interface="virtual", channel=channel)
    client = pb.UdsClient(
        pb.CanFdIsoTpTransport(bus, pb.REQ_ID, pb.RESP_ID, fd=True, timeout=0.5)
    )
    try:
        yield srv, client
    finally:
        bus.shutdown()
        srv.stop()


def enter_extended(client) -> None:
    r = client.request(b"\x10\x03")
    assert r.ok and r.final == b"\x50\x03"


def unlock(client) -> bytes:
    seed_res = client.request(b"\x27\x01")
    assert seed_res.ok and seed_res.final is not None
    seed = seed_res.final[2:6]
    key_res = client.request(b"\x27\x02" + pb.toy_key(seed))
    assert key_res.ok and key_res.final == b"\x67\x02"
    return seed


def enter_extended_unlocked(client) -> None:
    enter_extended(client)
    unlock(client)


def drain(bus: can.BusABC) -> list[can.Message]:
    out = []
    while True:
        msg = bus.recv(timeout=0.02)
        if msg is None:
            return out
        out.append(msg)


def test_default_session_rejects_protected_services(node):
    _, client = node
    assert client.request(b"\x3E\x00").final == b"\x7E\x00"
    assert client.request(b"\x22\xF1\x90").ok

    protected = [
        b"\x27\x01",
        b"\x2E\x01\x00\x03\x01\x00\x64",
        b"\x14\xFF\xFF\xFF",
        b"\x31\x01\x02\x01",
        b"\x3D\x14\x20\x00\x00\x10\x04\xDE\xAD\xBE\xEF",
    ]
    for req in protected:
        res = client.request(req)
        assert res.nrc == 0x7F, (req, res.final)


def test_session_control_switch_invalid_and_suppressed(node):
    _, client = node
    assert client.request(b"\x10\x03").final == b"\x50\x03"
    assert client.request(b"\x10\x04").nrc == 0x12
    assert client.request(b"\x10").nrc == 0x13
    assert client.request(b"\x10\x01").final == b"\x50\x01"
    assert client.request(b"\x27\x01").nrc == 0x7F

    # 抑制正响应：总线没有帧，但服务端已经切到扩展会话
    res = client.request(b"\x10\x83", timeout=0.1)
    assert res.final is None and "timeout" in (res.error or "")
    seed_res = client.request(b"\x27\x01")
    assert seed_res.ok and seed_res.final is not None and seed_res.final[:2] == b"\x67\x01"


def test_security_access_success_and_failure(node):
    _, client = node
    enter_extended(client)

    assert client.request(b"\x27\x02" + b"\x00" * 4).nrc == 0x24
    assert client.request(b"\x27\x03").nrc == 0x12
    assert client.request(b"\x27\x02\x00").nrc == 0x13

    seed_res = client.request(b"\x27\x01")
    assert seed_res.ok and seed_res.final is not None
    seed = seed_res.final[2:6]
    wrong_key = bytes(b ^ 0xFF for b in pb.toy_key(seed))
    assert client.request(b"\x27\x02" + wrong_key).nrc == 0x35

    # 失败后种子作废，必须重新 27 01；直接发旧 key 是顺序错误
    assert client.request(b"\x27\x02" + pb.toy_key(seed)).nrc == 0x24

    seed2_res = client.request(b"\x27\x01")
    assert seed2_res.ok and seed2_res.final is not None
    seed2 = seed2_res.final[2:6]
    assert seed2 != seed
    assert client.request(b"\x27\x02" + pb.toy_key(seed2)).final == b"\x67\x02"
    assert client.request(b"\x2E\x01\x00\xAA\xBB\xCC\xDD").final == b"\x6E\x01\x00"


def test_security_lockout_attempts_and_delay(node):
    _, client = node
    enter_extended(client)
    for _ in range(3):
        seed_res = client.request(b"\x27\x01")
        assert seed_res.ok and seed_res.final is not None
        seed = seed_res.final[2:6]
        res = client.request(b"\x27\x02" + bytes(b ^ 0xFF for b in pb.toy_key(seed)))
        assert res.nrc == 0x35

    assert client.request(b"\x27\x02" + b"\x00" * 4).nrc == 0x36
    assert client.request(b"\x27\x01").nrc == 0x37
    time.sleep(0.25)
    seed_res = client.request(b"\x27\x01")
    assert seed_res.ok and seed_res.final is not None and seed_res.final[:2] == b"\x67\x01"


def test_read_did_existing_missing_and_length(node):
    _, client = node
    r = client.request(b"\x22\xF1\x90")
    assert r.ok and r.final == b"\x62\xF1\x90" + VIN
    r = client.request(b"\x22\xF1\x95")
    assert r.ok and r.final == b"\x62\xF1\x95" + SW_VERSION
    assert client.request(b"\x22\xAB\xCD").nrc == 0x31
    assert client.request(b"\x22\xF1").nrc == 0x13
    assert client.request(b"\x22\xF1\x90\x00").nrc == 0x13


def test_multiframe_read_vin_uses_ff_and_cf(node):
    srv, client = node
    spy = can.Bus(interface="virtual", channel=srv.channel)
    try:
        drain(spy)
        r = client.request(b"\x22\xF1\x90")
        assert r.ok and r.final == b"\x62\xF1\x90" + VIN
        frames = [m for m in drain(spy) if m.arbitration_id == pb.RESP_ID]
    finally:
        spy.shutdown()

    assert [m.data[0] for m in frames] == [0x10, 0x21, 0x22]
    assert frames[0].data[:2] == b"\x10\x14"  # FF_DL = 20
    assert all(m.is_fd for m in frames)


def test_write_did_permissions_conditions_and_readback(node):
    srv, client = node
    enter_extended(client)
    assert client.request(b"\x2E\x01\x00\x03\x01\x00\x64").nrc == 0x33

    unlock(client)
    assert client.request(b"\x2E\x01\x00\x03\x01\x00\x64").final == b"\x6E\x01\x00"
    assert client.request(b"\x22\x01\x00").final == b"\x62\x01\x00\x03\x01\x00\x64"

    assert client.request(b"\x2E\xF1\x95" + b"X" * 12).nrc == 0x31  # 只读 DID
    assert client.request(b"\x2E\xAB\xCD\x00").nrc == 0x31  # 不存在 DID
    assert client.request(b"\x2E\x01\x00\x01\x02").nrc == 0x13  # 长度不匹配

    srv.speed_kph = 30
    assert client.request(b"\x2E\x01\x00\x03\x01\x00\x64").nrc == 0x22
    srv.speed_kph = 0
    assert client.request(b"\x2E\x01\x00\x03\x01\x00\x64").final == b"\x6E\x01\x00"


def test_multiframe_write_vin_and_readback(node):
    srv, client = node
    enter_extended_unlocked(client)
    new_vin = b"LSVAM4187C9999999"
    spy = can.Bus(interface="virtual", channel=srv.channel)
    try:
        drain(spy)
        r = client.request(b"\x2E\xF1\x90" + new_vin)
        assert r.ok and r.final == b"\x6E\xF1\x90"
        frames = [m for m in drain(spy) if m.arbitration_id == pb.REQ_ID]
    finally:
        spy.shutdown()

    assert [m.data[0] for m in frames] == [0x10, 0x21, 0x22]
    assert frames[0].data[:2] == b"\x10\x14"  # 20B 请求：FF_DL=20
    assert all(m.is_fd for m in frames)
    assert client.request(b"\x22\xF1\x90").final == b"\x62\xF1\x90" + new_vin


def test_dtc_read_count_and_clear(node):
    _, client = node
    enter_extended_unlocked(client)

    r = client.request(b"\x19\x02\x08")
    assert r.ok
    assert r.final == (
        b"\x59\x02\xFF"
        b"\xC1\x00\x01\x09"
        b"\xC1\x00\x02\x2F"
        b"\xC1\x00\x03\x08"
    )
    r = client.request(b"\x19\x01\x08")
    assert r.final == b"\x59\x01\xFF\x01\x00\x03"
    r = client.request(b"\x19\x02\x04")
    assert r.final == b"\x59\x02\xFF\xC1\x00\x02\x2F"
    assert client.request(b"\x19\x02\x00").final == b"\x59\x02\xFF"

    assert client.request(b"\x14\xFF\xFF\xFF").final == b"\x54"
    assert client.request(b"\x19\x02\x08").final == b"\x59\x02\xFF"
    r = client.request(b"\x19\x02\x10")
    assert r.final == (
        b"\x59\x02\xFF"
        b"\xC1\x00\x01\x50"
        b"\xC1\x00\x02\x50"
        b"\xC1\x00\x03\x50"
    )
    assert client.request(b"\x14\xFF\xFF\xFE").nrc == 0x31
    assert client.request(b"\x19\x03\x08").nrc == 0x12
    assert client.request(b"\x19\x02").nrc == 0x13


def test_routine_control_start_results_and_errors(node):
    _, client = node
    enter_extended(client)
    assert client.request(b"\x31\x01\x02\x01").final == b"\x71\x01\x02\x01\x00"
    assert client.request(b"\x31\x03\x02\x01").final == b"\x71\x03\x02\x01\x00"
    assert client.request(b"\x31\x01\x02\x02").nrc == 0x33  # 校准需解锁
    unlock(client)
    assert client.request(b"\x31\x01\x02\x02").final == b"\x71\x01\x02\x02\x00"
    assert client.request(b"\x31\x02\x02\x01").nrc == 0x12
    assert client.request(b"\x31\x01\x99\x99").nrc == 0x31
    assert client.request(b"\x31\x01\x02").nrc == 0x13


def test_pending_0x78_then_final_response(node):
    srv, client = node
    enter_extended(client)
    t0 = time.monotonic()
    r = client.request(b"\x31\x01\xFF\x00", timeout=0.5)
    elapsed = time.monotonic() - t0
    assert r.ok and r.final == b"\x71\x01\xFF\x00\x00"
    assert r.pending == [b"\x7F\x31\x78"]
    assert elapsed >= srv.pending_delay_s * 0.9


def test_write_memory_by_address_0x3d(node):
    srv, client = node
    enter_extended(client)
    req = b"\x3D\x14" + (0x20000010).to_bytes(4, "big") + b"\x04\xDE\xAD\xBE\xEF"
    assert client.request(req).nrc == 0x33
    unlock(client)
    assert client.request(req).final == b"\x7D\x14"
    assert srv.read_memory(0x20000010, 4) == b"\xDE\xAD\xBE\xEF"

    assert client.request(b"\x3D\x14" + (0x20000010).to_bytes(4, "big") + b"\x04\x01\x02").nrc == 0x13
    assert client.request(b"\x3D\x13" + (0x20000010).to_bytes(4, "big") + b"\x01\xAA").nrc == 0x13
    out_of_range = b"\x3D\x14" + (0x20000100).to_bytes(4, "big") + b"\x01\xAA"
    assert client.request(out_of_range).nrc == 0x31


def test_ecu_reset_and_tester_present_suppress(node):
    srv, client = node
    enter_extended_unlocked(client)
    assert client.request(b"\x11\x01").final == b"\x51\x01"
    assert client.request(b"\x27\x01").nrc == 0x7F  # 复位回默认会话

    assert client.request(b"\x3E\x00").final == b"\x7E\x00"
    res = client.request(b"\x3E\x80", timeout=0.1)
    assert res.final is None and "timeout" in (res.error or "")
    assert client.request(b"\x3E\x00").final == b"\x7E\x00"
    assert client.request(b"\x11\x02").nrc == 0x12
    assert client.request(b"\x11").nrc == 0x13
    assert srv.session == 0x01


def test_full_nrc_set_reachable(node):
    srv, client = node
    seen: set[int] = set()

    def expect(req: bytes, code: int) -> None:
        res = client.request(req)
        assert res.nrc == code, (req, res.final)
        seen.add(code)

    expect(b"\x27\x01", 0x7F)
    expect(b"\x99", 0x11)
    expect(b"\x10\x04", 0x12)
    expect(b"\x22\xF1", 0x13)
    enter_extended(client)
    expect(b"\x2E\x01\x00\x03\x01\x00\x64", 0x33)
    expect(b"\x27\x02" + b"\x00" * 4, 0x24)
    expect(b"\x22\xAB\xCD", 0x31)

    for _ in range(3):
        seed = client.request(b"\x27\x01").final[2:6]
        expect(b"\x27\x02" + bytes(b ^ 0xFF for b in pb.toy_key(seed)), 0x35)
    expect(b"\x27\x02" + b"\x00" * 4, 0x36)
    expect(b"\x27\x01", 0x37)

    time.sleep(0.25)
    seed = client.request(b"\x27\x01").final[2:6]
    assert client.request(b"\x27\x02" + pb.toy_key(seed)).ok
    srv.speed_kph = 10
    expect(b"\x2E\x01\x00\x03\x01\x00\x64", 0x22)
    srv.speed_kph = 0
    pending_res = client.request(b"\x31\x01\xFF\x00", timeout=0.5)
    assert pending_res.ok and len(pending_res.pending) == 1
    seen.add(pending_res.pending[0][2])

    expected = {0x11, 0x12, 0x13, 0x22, 0x24, 0x31, 0x33, 0x35, 0x36, 0x37, 0x78, 0x7F}
    assert expected <= seen


def test_timeout_and_retry_without_server():
    channel = f"pb_empty_{UID}_{uuid.uuid4().hex[:8]}"
    bus = can.Bus(interface="virtual", channel=channel)
    try:
        client = pb.UdsClient(
            pb.CanFdIsoTpTransport(bus, 0x7E1, 0x7E9, fd=True, timeout=0.1)
        )
        t0 = time.monotonic()
        res = client.request(b"\x3E\x00", timeout=0.1, retries=1)
        elapsed = time.monotonic() - t0
        assert res.final is None
        assert res.attempts == 2
        assert "timeout" in (res.error or "")
        assert elapsed >= 0.18

        res0 = client.request(b"\x3E\x00", timeout=0.05, retries=0)
        assert res0.final is None and res0.attempts == 1
    finally:
        bus.shutdown()
