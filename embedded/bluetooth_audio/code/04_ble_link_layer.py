#!/usr/bin/env python3
"""Ch 04：BLE 广播 PDU、CRC24、数据白化与信道映射。"""
from __future__ import annotations

from dataclasses import dataclass


def crc24_ble(data: bytes) -> int:
    """CRC-24/BLE 的 LSB-first 软件实现。

    Core Spec 的 24-bit LFSR 初值 0x555555 在 LSB-first 循环中对应
    位反转初值 0xAAAAAA；多项式 0x00065B 的反射形式为 0xDA6000。
    检查值 crc24_ble(b"123456789") == 0xC25A56。
    """
    crc = 0xAAAAAA
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xDA6000
            else:
                crc >>= 1
    return crc & 0xFFFFFF


def whiten(data: bytes, channel: int) -> bytes:
    """BLE 数据白化：x^7+x^4+1，7-bit LFSR，初值 channel|0x40，LSB-first。

    该操作是异或流；对同一 channel 再做一次可还原原文。
    """
    if not 0 <= channel <= 39:
        raise ValueError("channel must be 0..39")
    lfsr = (channel & 0x3F) | 0x40
    out = bytearray()
    for byte in data:
        value = 0
        for bit_index in range(8):
            bit = (byte >> bit_index) & 1
            bit ^= lfsr & 1
            value |= bit << bit_index
            feedback = lfsr & 1
            lfsr >>= 1
            if feedback:
                lfsr ^= 0x44
        out.append(value)
    return bytes(out)


@dataclass(frozen=True)
class AdvPdu:
    pdu_type: int          # 4-bit
    tx_add: int            # 0=public, 1=random
    rx_add: int
    payload: bytes

    def encode(self) -> bytes:
        if len(self.payload) > 37:
            raise ValueError("legacy advertising payload <= 37 bytes")
        header0 = self.pdu_type & 0x0F
        header1 = ((self.tx_add & 1) << 6) | ((self.rx_add & 1) << 7) | len(self.payload)
        return bytes((header0, header1)) + self.payload


def decode_adv_pdu(raw: bytes) -> AdvPdu:
    if len(raw) < 2:
        raise ValueError("PDU too short")
    pdu_type = raw[0] & 0x0F
    tx_add = (raw[1] >> 6) & 1
    rx_add = (raw[1] >> 7) & 1
    length = raw[1] & 0x3F
    if len(raw) != 2 + length:
        raise ValueError("length field mismatch")
    return AdvPdu(pdu_type, tx_add, rx_add, raw[2:])


def build_adv_ind(adv_addr: bytes, adv_data: bytes) -> bytes:
    if len(adv_addr) != 6:
        raise ValueError("AdvA must be 6 bytes")
    if len(adv_data) > 31:
        raise ValueError("legacy AdvData <= 31 bytes")
    # AD structure: length, type=0xFF manufacturer specific, company id + payload
    return AdvPdu(0, 0, 0, adv_addr + adv_data).encode()


def channel_map_used(mask: bytes) -> list[int]:
    if len(mask) != 5:
        raise ValueError("channel map is 5 bytes")
    value = int.from_bytes(mask, "little")
    return [ch for ch in range(37) if (value >> ch) & 1]


def main() -> None:
    print(f"crc24_check_123456789=0x{crc24_ble(b'123456789'):06X}")
    raw = bytes.fromhex("D6BE898E") + bytes.fromhex("020106")
    # 这里直接做 CRC/白化演示，不把 AA 当 PDU 头解析
    print(f"demo_pdu={raw.hex().upper()} crc=0x{crc24_ble(raw):06X}")
    w = whiten(raw, 37)
    print(f"whiten_ch37={w.hex().upper()} roundtrip={whiten(w, 37) == raw}")
    adv = build_adv_ind(bytes.fromhex("C1B2A3B4C5D6"), bytes.fromhex("020106FF3412A1B2"))
    decoded = decode_adv_pdu(adv)
    print(f"adv_len={len(adv)} type={decoded.pdu_type} payload_len={len(decoded.payload)}")
    print(f"adv_raw={adv.hex().upper()}")
    mask = bytes.fromhex("FF07000000")
    used = channel_map_used(mask)
    print(f"channel_map_used={len(used)} first={used[:8]} last={used[-3:]}")


if __name__ == "__main__":
    main()
