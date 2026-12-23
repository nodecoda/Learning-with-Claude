"""Ch 23 UDS server（ISO 14229-1 演示子集）：0x10/0x11/0x14/0x19/0x22/0x27/0x2E/0x31/0x3E。

运行：由 23_uds_client.py 在进程内启动（python-can virtual 总线只在进程内共享）。
也可单独监听真实 SocketCAN（guided）：python 23_uds_server.py --interface socketcan --channel vcan0
"""
from __future__ import annotations

import argparse
import hmac
import importlib.util
import struct
import threading
import time
from pathlib import Path

import can


def _load_isotp():
    path = Path(__file__).with_name("22_isotp.py")
    spec = importlib.util.spec_from_file_location("ch22_isotp", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_ISOTP = _load_isotp()
IsoTpTransport = _ISOTP.IsoTpTransport

NRC = {
    0x11: "serviceNotSupported",
    0x12: "subFunctionNotSupported",
    0x13: "incorrectMessageLengthOrInvalidFormat",
    0x22: "conditionsNotCorrect",
    0x24: "requestSequenceError",
    0x31: "requestOutOfRange",
    0x33: "securityAccessDenied",
    0x35: "invalidKey",
    0x36: "exceedNumberOfAttempts",
    0x37: "requiredTimeDelayNotExpired",
    0x78: "requestCorrectlyReceivedResponsePending",
    0x7E: "subFunctionNotSupportedInActiveSession",
    0x7F: "serviceNotSupportedInActiveSession",
}


def toy_key(seed: bytes) -> bytes:
    """玩具级 4 字节变换，仅为讲清 seed/key 状态机；不是密码学安全算法。"""
    v = int.from_bytes(seed, "big")
    v = ((v * 0x9E3779B1) & 0xFFFFFFFF) ^ 0xA5A5A5A5
    v ^= v >> 13
    return (v & 0xFFFFFFFF).to_bytes(4, "big")


def neg(sid: int, code: int) -> bytes:
    return bytes([0x7F, sid, code])


class UdsServer:
    def __init__(
        self,
        *,
        interface: str = "virtual",
        channel: str = "radar_uds",
        req_id: int = 0x7E0,
        resp_id: int = 0x7E8,
        timeout: float = 0.5,
    ) -> None:
        self.bus = can.Bus(interface=interface, channel=channel)
        self.transport = IsoTpTransport(self.bus, resp_id, req_id, timeout=timeout)
        self.req_id = req_id
        self.resp_id = resp_id
        self.dids: dict[int, bytes] = {
            0xF190: b"LSVAM4187C2184321",  # VIN, 17 bytes
            0xF18C: b"RDR24A0000123456",  # ECU serial, read-only
            0xF195: b"01.04.02",  # SW version
            0x0100: bytes([0x01, 0x02, 0x00, 0x64]),  # radar config (writable)
        }
        self.writable_width = {0xF190: 17, 0x0100: 4}
        self.dtcs: list[list[int | bytes]] = [
            [bytes([0xC1, 0x00, 0x01]), 0x09],
            [bytes([0xC1, 0x00, 0x02]), 0x2F],
            [bytes([0xC1, 0x00, 0x03]), 0x08],
        ]
        self.session = 0x01  # 01=default, 03=extended
        self.unlocked = False
        self.seed: bytes | None = None
        self.seed_counter = 0
        self.key_attempts = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---------- 服务处理 ----------
    def _next_seed(self) -> bytes:
        self.seed_counter += 1
        value = (0x1234ABCD + self.seed_counter * 0x01010301) & 0xFFFFFFFF
        return struct.pack(">I", value)

    def _svc_session(self, req: bytes) -> list[bytes]:
        sid = 0x10
        if len(req) != 2:
            return [neg(sid, 0x13)]
        suppress = bool(req[1] & 0x80)
        sub = req[1] & 0x7F
        if sub not in (0x01, 0x03):
            return [neg(sid, 0x12)]
        self.session = sub
        self.unlocked = False
        self.seed = None
        self.key_attempts = 0
        return [] if suppress else [bytes([0x50, sub])]

    def _svc_reset(self, req: bytes) -> list[bytes]:
        sid = 0x11
        if len(req) != 2:
            return [neg(sid, 0x13)]
        suppress = bool(req[1] & 0x80)
        sub = req[1] & 0x7F
        if sub not in (0x01, 0x03):
            return [neg(sid, 0x12)]
        self.session = 0x01
        self.unlocked = False
        self.seed = None
        self.key_attempts = 0
        return [] if suppress else [bytes([0x51, sub])]

    def _svc_security(self, req: bytes) -> list[bytes]:
        sid = 0x27
        if self.session != 0x03:
            return [neg(sid, 0x7F)]
        if len(req) < 2:
            return [neg(sid, 0x13)]
        sub = req[1]
        if sub == 0x01:
            if len(req) != 2:
                return [neg(sid, 0x13)]
            if self.key_attempts >= 3:
                return [neg(sid, 0x36)]
            self.seed = self._next_seed()
            self.unlocked = False
            return [bytes([0x67, 0x01]) + self.seed]
        if sub == 0x02:
            if len(req) != 6:
                return [neg(sid, 0x13)]
            if self.seed is None:
                return [neg(sid, 0x24)]
            expected = toy_key(self.seed)
            self.seed = None
            if hmac.compare_digest(req[2:6], expected):
                self.unlocked = True
                self.key_attempts = 0
                return [bytes([0x67, 0x02])]
            self.key_attempts += 1
            return [neg(sid, 0x35)]
        return [neg(sid, 0x12)]

    def _svc_read_did(self, req: bytes) -> list[bytes]:
        sid = 0x22
        if len(req) != 3:
            return [neg(sid, 0x13)]
        did = int.from_bytes(req[1:3], "big")
        if did not in self.dids:
            return [neg(sid, 0x31)]
        return [bytes([0x62]) + req[1:3] + self.dids[did]]

    def _svc_write_did(self, req: bytes) -> list[bytes]:
        sid = 0x2E
        if len(req) < 4:
            return [neg(sid, 0x13)]
        if self.session != 0x03:
            return [neg(sid, 0x7F)]
        did = int.from_bytes(req[1:3], "big")
        if did not in self.writable_width:
            return [neg(sid, 0x31)]
        if not self.unlocked:
            return [neg(sid, 0x33)]
        payload = req[3:]
        if len(payload) != self.writable_width[did]:
            return [neg(sid, 0x13)]
        self.dids[did] = payload
        return [bytes([0x6E]) + req[1:3]]

    def _svc_read_dtc(self, req: bytes) -> list[bytes]:
        sid = 0x19
        if len(req) != 3:
            return [neg(sid, 0x13)]
        if req[1] != 0x02:
            return [neg(sid, 0x12)]
        mask = req[2]
        resp = bytearray([0x59, 0x02, 0xFF])  # 0xFF: 所有 DTC 状态都可用
        for dtc, status in self.dtcs:
            assert isinstance(dtc, bytes)
            if status & mask:
                resp.extend(dtc)
                resp.append(status)
        return [bytes(resp)]

    def _svc_clear_dtc(self, req: bytes) -> list[bytes]:
        sid = 0x14
        if len(req) != 4:
            return [neg(sid, 0x13)]
        if self.session != 0x03:
            return [neg(sid, 0x7F)]
        if not self.unlocked:
            return [neg(sid, 0x33)]
        if req[1:4] != b"\xFF\xFF\xFF":
            return [neg(sid, 0x31)]
        for entry in self.dtcs:
            entry[1] = 0x00
        return [bytes([0x54])]

    def _svc_routine(self, req: bytes) -> list[bytes]:
        sid = 0x31
        if len(req) < 4:
            return [neg(sid, 0x13)]
        sub = req[1]
        rid = int.from_bytes(req[2:4], "big")
        if sub not in (0x01, 0x03):
            return [neg(sid, 0x12)]
        if self.session != 0x03:
            return [neg(sid, 0x7F)]
        if rid == 0x0201:  # radar self-test
            if sub == 0x01:
                return [bytes([0x71, 0x01, 0x02, 0x01, 0x00])]
            return [bytes([0x71, 0x03, 0x02, 0x01, 0x00])]
        if rid == 0xFF00 and sub == 0x01:  # 慢例程：先发 0x78 再给最终响应
            return [neg(sid, 0x78), bytes([0x71, 0x01, 0xFF, 0x00, 0x00])]
        return [neg(sid, 0x31)]

    def _svc_tester_present(self, req: bytes) -> list[bytes]:
        sid = 0x3E
        if len(req) != 2:
            return [neg(sid, 0x13)]
        suppress = bool(req[1] & 0x80)
        sub = req[1] & 0x7F
        if sub != 0x00:
            return [neg(sid, 0x12)]
        return [] if suppress else [bytes([0x7E, 0x00])]

    def dispatch(self, req: bytes) -> list[bytes]:
        if not req:
            return []
        sid = req[0]
        handlers = {
            0x10: self._svc_session,
            0x11: self._svc_reset,
            0x14: self._svc_clear_dtc,
            0x19: self._svc_read_dtc,
            0x22: self._svc_read_did,
            0x27: self._svc_security,
            0x2E: self._svc_write_did,
            0x31: self._svc_routine,
            0x3E: self._svc_tester_present,
        }
        handler = handlers.get(sid)
        if handler is None:
            return [neg(sid, 0x11)]
        try:
            out = handler(req)
        except Exception:  # noqa: BLE001 - demo: 不把内部异常泄漏到总线
            return [neg(sid, 0x22)]
        return out

    # ---------- 服务循环 ----------
    def serve_once(self, timeout: float = 0.05) -> bool:
        req = self.transport.recv(timeout=timeout)
        if req is None:
            return False
        responses = self.dispatch(req)
        for idx, resp in enumerate(responses):
            if idx > 0:
                time.sleep(0.15)  # 模拟 0x78 之后服务端处理耗时
            self.transport.send(resp)
        return True

    def serve_forever(self) -> None:
        while not self._stop.is_set():
            self.serve_once()

    def start(self) -> None:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        assert self._thread is not None

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.bus.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ch 23 UDS server (ISO-TP over CAN)")
    parser.add_argument("--interface", default="virtual", choices=["virtual", "socketcan"])
    parser.add_argument("--channel", default="radar_uds")
    parser.add_argument("--seconds", type=float, default=0.0, help="0=forever")
    args = parser.parse_args()
    srv = UdsServer(interface=args.interface, channel=args.channel)
    print(f"UDS server: interface={args.interface} channel={args.channel} req=0x{srv.req_id:03X} resp=0x{srv.resp_id:03X}")
    try:
        if args.seconds > 0:
            end = time.monotonic() + args.seconds
            while time.monotonic() < end:
                srv.serve_once()
        else:
            srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
