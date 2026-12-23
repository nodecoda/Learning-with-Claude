#!/usr/bin/env python3
"""Practice A：BLE 广播、连接、MTU、GATT 读写、通知分片与 OOB 配对仿真。"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field

ATT_ERROR = 0x01
ATT_MTU_REQ = 0x02
ATT_MTU_RSP = 0x03
ATT_READ_REQ = 0x0A
ATT_READ_RSP = 0x0B
ATT_WRITE_REQ = 0x12
ATT_WRITE_RSP = 0x13
ATT_NOTIFY = 0x1B


def crc24_ble(data: bytes) -> int:
    """CRC-24/BLE（LSB-first 写法），check("123456789") == 0xC25A56。"""
    crc = 0xAAAAAA
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc >> 1) ^ 0xDA6000) if (crc & 1) else (crc >> 1)
    return crc & 0xFFFFFF


def whiten(data: bytes, channel: int) -> bytes:
    lfsr = (channel & 0x3F) | 0x40
    out = bytearray()
    for byte in data:
        v = 0
        for i in range(8):
            bit = ((byte >> i) & 1) ^ (lfsr & 1)
            v |= bit << i
            fb = lfsr & 1
            lfsr >>= 1
            if fb:
                lfsr ^= 0x44
        out.append(v)
    return bytes(out)


def encode_adv_pdu(addr: bytes, name: str) -> bytes:
    if len(addr) != 6:
        raise ValueError("advertising address must be 6 bytes")
    ad = bytes([1 + 1 + len(name), 0x09]) + name.encode()
    payload = addr + ad
    if len(payload) > 37:
        raise ValueError("legacy adv payload too long")
    header = bytes([0x00, ((0 << 6) | (0 << 7) | len(payload))])
    return header + payload


def decode_adv_pdu(raw: bytes) -> dict:
    if len(raw) < 2:
        raise ValueError("short adv PDU")
    length = raw[1] & 0x3F
    if len(raw) != 2 + length:
        raise ValueError("length mismatch")
    payload = raw[2:]
    return {
        "type": raw[0] & 0x0F,
        "tx_add": (raw[1] >> 6) & 1,
        "rx_add": (raw[1] >> 7) & 1,
        "address": payload[:6],
        "ad": payload[6:],
        "crc": crc24_ble(raw),
    }


def oob_passkey(secret: bytes, nonce: bytes) -> str:
    digest = hmac.new(secret, b"OOB" + nonce, hashlib.sha256).digest()
    return f"{int.from_bytes(digest[:4], 'big') % 1_000_000:06d}"


@dataclass
class BlePeripheral:
    name: str = "BT-Audio-01"
    addr: bytes = bytes.fromhex("C1B2A3B4C5D6")
    secret: bytes = b"demo-oob-secret"
    state: str = "ADVERTISING"
    mtu: int = 23
    paired: bool = False
    events: list[str] = field(default_factory=list)
    values: dict[int, bytes] = field(default_factory=lambda: {
        0x0012: bytes([87]),        # battery
        0x0015: bytes([0x00, 0x10, 0x00]),  # audio control
        0x0018: b"BT-Audio-01",     # name
    })

    def adv_pdu(self) -> bytes:
        return encode_adv_pdu(self.addr, self.name)

    def connect(self) -> None:
        if self.state != "ADVERTISING":
            raise RuntimeError(f"cannot connect in {self.state}")
        self.state = "CONNECTED"
        self.events.append("connect")

    def pair(self, nonce: bytes, shown_passkey: str) -> bool:
        ok = hmac.compare_digest(oob_passkey(self.secret, nonce), shown_passkey)
        if ok:
            self.paired = True
            self.events.append("pair_ok")
        else:
            self.events.append("pair_fail")
        return ok

    def att_request(self, pdu: bytes) -> bytes:
        if len(pdu) == 0:
            return bytes([ATT_ERROR, 0, 0, 0x04])
        op = pdu[0]
        if op == ATT_MTU_REQ:
            if len(pdu) != 3:
                return bytes([ATT_ERROR, 0, 0, 0x04])
            client_mtu = int.from_bytes(pdu[1:3], "little")
            self.mtu = min(max(23, client_mtu), 247)
            self.events.append(f"mtu={self.mtu}")
            return bytes([ATT_MTU_RSP]) + self.mtu.to_bytes(2, "little")
        if op == ATT_READ_REQ:
            if len(pdu) != 3:
                return bytes([ATT_ERROR, 0, 0, 0x04])
            handle = int.from_bytes(pdu[1:3], "little")
            if handle not in self.values:
                return bytes([ATT_ERROR]) + pdu[1:3] + bytes([0x02])
            return bytes([ATT_READ_RSP]) + self.values[handle][: self.mtu - 1]
        if op == ATT_WRITE_REQ:
            if len(pdu) < 3:
                return bytes([ATT_ERROR, 0, 0, 0x04])
            handle = int.from_bytes(pdu[1:3], "little")
            if handle not in self.values:
                return bytes([ATT_ERROR]) + pdu[1:3] + bytes([0x02])
            self.values[handle] = pdu[3:]
            self.events.append(f"write:0x{handle:04X}")
            return bytes([ATT_WRITE_RSP])
        return bytes([ATT_ERROR, 0, 0, 0x06])

    def notify(self, handle: int, value: bytes) -> list[bytes]:
        if self.state != "CONNECTED" and self.state != "STREAMING":
            raise RuntimeError("not connected")
        if handle not in self.values:
            raise KeyError(handle)
        chunk = self.mtu - 3
        out = [bytes([ATT_NOTIFY]) + handle.to_bytes(2, "little") + value[i : i + chunk]
               for i in range(0, len(value), chunk)]
        self.events.append(f"notify:0x{handle:04X}:{len(out)}")
        return out

    def run_demo(self) -> dict:
        self.connect()
        mtu_rsp = self.att_request(bytes([ATT_MTU_REQ]) + (185).to_bytes(2, "little"))
        name_rsp = self.att_request(bytes([ATT_READ_REQ]) + (0x0018).to_bytes(2, "little"))
        write_rsp = self.att_request(bytes([ATT_WRITE_REQ]) + (0x0015).to_bytes(2, "little") + bytes([1, 2, 3]))
        frames = self.notify(0x0015, bytes(range(60)))
        nonce = bytes.fromhex("01020304")
        key = oob_passkey(self.secret, nonce)
        paired = self.pair(nonce, key)
        self.state = "STREAMING"
        return {
            "mtu": int.from_bytes(mtu_rsp[1:3], "little"),
            "name": name_rsp[1:].decode(),
            "write_ok": write_rsp == bytes([ATT_WRITE_RSP]),
            "notify_chunks": len(frames),
            "notify_lens": [len(f) - 3 for f in frames],
            "paired": paired,
            "events": len(self.events),
        }


def main() -> None:
    p = BlePeripheral()
    raw = p.adv_pdu()
    dec = decode_adv_pdu(raw)
    print(f"adv_len={len(raw)} addr={dec['address'][::-1].hex(':').upper()} crc=0x{dec['crc']:06X}")
    print(f"whiten_roundtrip={whiten(whiten(raw, 37), 37) == raw}")
    result = p.run_demo()
    print(f"demo={result}")
    print("events=" + " | ".join(p.events))


if __name__ == "__main__":
    main()
