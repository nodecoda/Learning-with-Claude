from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from practice_a_ble_sim import (
    ATT_ERROR, ATT_MTU_REQ, ATT_READ_REQ, ATT_WRITE_REQ, BlePeripheral,
    crc24_ble, decode_adv_pdu, encode_adv_pdu, oob_passkey, whiten,
)


def test_crc24_check_value() -> None:
    assert crc24_ble(b"123456789") == 0xC25A56


def test_whitening_is_involution() -> None:
    data = bytes.fromhex("D6BE898E020106")
    for ch in (37, 38, 39, 0, 36):
        assert whiten(whiten(data, ch), ch) == data


def test_adv_pdu_roundtrip() -> None:
    raw = encode_adv_pdu(bytes.fromhex("C1B2A3B4C5D6"), "BT-Audio-01")
    dec = decode_adv_pdu(raw)
    assert dec["address"] == bytes.fromhex("C1B2A3B4C5D6")
    assert dec["ad"].startswith(bytes([1 + 1 + len("BT-Audio-01"), 0x09]))
    assert b"BT-Audio-01" in dec["ad"]


def test_mtu_exchange_and_read() -> None:
    p = BlePeripheral()
    p.connect()
    rsp = p.att_request(bytes([ATT_MTU_REQ]) + (185).to_bytes(2, "little"))
    assert rsp == bytes([0x03]) + (185).to_bytes(2, "little")
    r = p.att_request(bytes([ATT_READ_REQ]) + (0x0018).to_bytes(2, "little"))
    assert r[0] == 0x0B and r[1:] == b"BT-Audio-01"


def test_write_control_point_and_notify_fragmentation() -> None:
    p = BlePeripheral()
    p.connect()
    w = p.att_request(bytes([ATT_WRITE_REQ]) + (0x0015).to_bytes(2, "little") + bytes([0xAA, 0xBB]))
    assert w == b"\x13"
    assert p.values[0x0015] == bytes([0xAA, 0xBB])
    chunks = p.notify(0x0015, bytes(range(40)))
    assert len(chunks) == 2
    assert [len(c) - 3 for c in chunks] == [20, 20]


def test_unknown_handle_returns_att_error() -> None:
    p = BlePeripheral()
    p.connect()
    rsp = p.att_request(bytes([ATT_READ_REQ]) + (0xFFFF).to_bytes(2, "little"))
    assert rsp[0] == ATT_ERROR and rsp[1:3] == b"\xFF\xFF" and rsp[3] == 0x02


def test_pairing_success_and_failure() -> None:
    p = BlePeripheral()
    nonce = b"\x01\x02\x03\x04"
    key = oob_passkey(p.secret, nonce)
    assert len(key) == 6 and key.isdigit()
    assert p.pair(nonce, key) is True
    assert p.pair(nonce, "000000" if key != "000000" else "111111") is False


def test_full_demo_counts() -> None:
    p = BlePeripheral()
    r = p.run_demo()
    assert r["mtu"] == 185
    assert r["name"] == "BT-Audio-01"
    assert r["write_ok"] is True
    assert r["notify_chunks"] == 1  # 60B < MTU-3=182B after MTU 185
    assert r["paired"] is True


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-v"]))
