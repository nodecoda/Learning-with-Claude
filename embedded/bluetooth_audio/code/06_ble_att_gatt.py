#!/usr/bin/env python3
"""Ch 06：ATT 操作码、MTU 协商、GATT 通知分片。"""
from __future__ import annotations

from dataclasses import dataclass

ATT_ERROR_RSP = 0x01
ATT_MTU_REQ = 0x02
ATT_MTU_RSP = 0x03
ATT_READ_REQ = 0x0A
ATT_READ_RSP = 0x0B
ATT_WRITE_REQ = 0x12
ATT_WRITE_RSP = 0x13
ATT_NOTIFY = 0x1B
ATT_HANDLE_VALUE_NTF = 0x1B


def encode_mtu_req(client_rx_mtu: int) -> bytes:
    return bytes((ATT_MTU_REQ,)) + client_rx_mtu.to_bytes(2, "little")


def decode_mtu_req(pdu: bytes) -> int:
    if len(pdu) != 3 or pdu[0] != ATT_MTU_REQ:
        raise ValueError("bad MTU request")
    return int.from_bytes(pdu[1:3], "little")


def encode_mtu_rsp(server_rx_mtu: int) -> bytes:
    return bytes((ATT_MTU_RSP,)) + server_rx_mtu.to_bytes(2, "little")


def encode_read_req(handle: int) -> bytes:
    return bytes((ATT_READ_REQ,)) + handle.to_bytes(2, "little")


def encode_read_rsp(value: bytes, mtu: int) -> bytes:
    if len(value) > mtu - 1:
        raise ValueError("value longer than ATT MTU - 1")
    return bytes((ATT_READ_RSP,)) + value


def encode_write_req(handle: int, value: bytes) -> bytes:
    return bytes((ATT_WRITE_REQ,)) + handle.to_bytes(2, "little") + value


def encode_notify(handle: int, value: bytes) -> bytes:
    return bytes((ATT_HANDLE_VALUE_NTF,)) + handle.to_bytes(2, "little") + value


@dataclass
class GattCharacteristic:
    handle: int
    uuid: str
    value: bytes
    notify: bool = False


class MiniGattServer:
    def __init__(self) -> None:
        self.chars = {
            0x0012: GattCharacteristic(0x0012, "battery-level", bytes((87,)), notify=True),
            0x0015: GattCharacteristic(0x0015, "audio-state", bytes((0x00, 0x10, 0x00)), notify=True),
            0x0018: GattCharacteristic(0x0018, "device-name", b"BTAudio-01"),
        }
        self.mtu = 23

    def handle(self, pdu: bytes) -> bytes | None:
        opcode = pdu[0]
        if opcode == ATT_MTU_REQ:
            client_mtu = decode_mtu_req(pdu)
            self.mtu = min(client_mtu, 247)
            return encode_mtu_rsp(self.mtu)
        if opcode == ATT_READ_REQ:
            if len(pdu) != 3:
                return bytes((ATT_ERROR_RSP,)) + pdu[1:3] + bytes((0x03,))
            handle = int.from_bytes(pdu[1:3], "little")
            ch = self.chars.get(handle)
            if ch is None:
                return bytes((ATT_ERROR_RSP,)) + pdu[1:3] + bytes((0x02,))
            return encode_read_rsp(ch.value, self.mtu)
        if opcode == ATT_WRITE_REQ:
            if len(pdu) < 3:
                return bytes((ATT_ERROR_RSP,)) + b"\x00\x00" + bytes((0x04,))
            handle = int.from_bytes(pdu[1:3], "little")
            ch = self.chars.get(handle)
            if ch is None:
                return bytes((ATT_ERROR_RSP,)) + pdu[1:3] + bytes((0x02,))
            ch.value = pdu[3:]
            return bytes((ATT_WRITE_RSP,))
        return bytes((ATT_ERROR_RSP, 0x00, 0x00, 0x06))


def notifications_for(handle: int, value: bytes, mtu: int) -> list[bytes]:
    """ATT 通知最大净荷 MTU-3；更长数据由应用层自己分片。"""
    if mtu < 23:
        raise ValueError("ATT MTU >= 23")
    chunk_size = mtu - 3
    return [encode_notify(handle, value[i : i + chunk_size]) for i in range(0, len(value), chunk_size)]


def main() -> None:
    srv = MiniGattServer()
    req = encode_mtu_req(185)
    rsp = srv.handle(req)
    print(f"mtu_req={req.hex().upper()} rsp={rsp.hex().upper()} negotiated={srv.mtu}")
    for handle in (0x0012, 0x0015, 0x0018):
        r = srv.handle(encode_read_req(handle))
        print(f"read handle=0x{handle:04X} req={encode_read_req(handle).hex().upper()} rsp={r.hex().upper()}")
    w = encode_write_req(0x0015, bytes((0x01, 0x20, 0x00)))
    print(f"write req={w.hex().upper()} rsp={srv.handle(w).hex().upper()}")
    big = bytes(range(40))
    frags = notifications_for(0x0015, big, srv.mtu)
    print(f"notify_value=40B mtu={srv.mtu} chunks={len(frags)} lens={[len(f)-3 for f in frags]}")
    print(f"first_chunk={frags[0].hex().upper()}")


if __name__ == "__main__":
    main()
