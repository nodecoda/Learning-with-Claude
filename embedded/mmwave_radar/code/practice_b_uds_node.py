"""Practice B: virtual-CAN UDS diagnostic node (radar ECU simulation).

复用 Ch 22 ISO-TP（SF/FF/CF/FC、BS/STmin、超时）与 Ch 23 的 toy_key/NRC/UdsClient；
CAN FD 帧按 TX_DL=8 承载经典分段，便于观察多帧。
运行：.scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_b_uds_node.py
"""
from __future__ import annotations

import argparse
import hmac
import importlib.util
import struct
import threading
import time
import uuid
from pathlib import Path

import can


def _load(name: str, filename: str):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_ISOTP = _load("pb_ch22_isotp", "22_isotp.py")
_CH23 = _load("pb_ch23_uds_server", "23_uds_server.py")
_CLIENT = _load("pb_ch23_uds_client", "23_uds_client.py")
IsoTpError = _ISOTP.IsoTpError
NRC = _CH23.NRC
neg = _CH23.neg
toy_key = _CH23.toy_key
UdsClient = _CLIENT.UdsClient
UdsResult = _CLIENT.UdsResult

REQ_ID = 0x7E0
RESP_ID = 0x7E8
MEM_BASE = 0x20000000
MEM_SIZE = 0x100
DEFAULT_STATUS = 0x50  # TNCSLC | TNCTOC：清除后测试尚未完成


class CanFdIsoTpTransport(_ISOTP.IsoTpTransport):
    """Ch 22 ISO-TP 状态机 + 可选 CAN FD 帧（TX_DL=8，PCI 仍是经典 SF/FF/CF）。"""

    def __init__(self, bus: can.BusABC, tx_id: int, rx_id: int, *, fd: bool = True, **kwargs) -> None:
        super().__init__(bus, tx_id, rx_id, **kwargs)
        self.fd = fd

    def _send_frame(self, frame: bytes | bytearray) -> None:
        self.bus.send(
            can.Message(
                arbitration_id=self.tx_id,
                data=_ISOTP._pad8(frame),
                is_extended_id=self.is_extended,
                is_fd=self.fd,
            )
        )


class UdsDiagnosticNode:
    """雷达 ECU 诊断服务端：会话/安全/DID/DTC/例程/内存写入。"""

    DID_TABLE = {
        0xF190: ("VIN", 17, True),
        0xF195: ("SW_VERSION", 12, False),
        0x0100: ("RADAR_CONFIG", 4, True),
    }
    ALL_SERVICES = {0x10, 0x11, 0x14, 0x19, 0x22, 0x27, 0x2E, 0x31, 0x3D, 0x3E}
    SESSION_SERVICES = {
        0x01: {0x10, 0x11, 0x19, 0x22, 0x3E},
        0x03: ALL_SERVICES,
    }

    def __init__(
        self,
        *,
        interface: str = "virtual",
        channel: str | None = None,
        req_id: int = REQ_ID,
        resp_id: int = RESP_ID,
        fd: bool = True,
        timeout: float = 0.5,
        pending_delay_s: float = 0.15,
        lockout_s: float = 0.2,
        max_key_attempts: int = 3,
        speed_kph: int = 0,
    ) -> None:
        self.channel = channel or f"radar_pb_{uuid.uuid4().hex[:8]}"
        self.interface = interface
        self.req_id = req_id
        self.resp_id = resp_id
        self.fd = fd
        self.timeout = timeout
        self.pending_delay_s = pending_delay_s
        self.lockout_s = lockout_s
        self.max_key_attempts = max_key_attempts
        self.speed_kph = speed_kph

        self.bus = can.Bus(interface=interface, channel=self.channel)
        self.transport = CanFdIsoTpTransport(
            self.bus, resp_id, req_id, fd=fd, timeout=timeout
        )
        self.dids: dict[int, bytes] = {
            0xF190: b"LSVAM4187C2184321",
            0xF195: b"RDR-01.04.02",
            0x0100: bytes([0x01, 0x02, 0x00, 0x64]),
        }
        self.dtcs: list[list[bytes | int]] = [
            [bytes([0xC1, 0x00, 0x01]), 0x09],  # RF_PLL_UNLOCK
            [bytes([0xC1, 0x00, 0x02]), 0x2F],  # CAN_TX_TIMEOUT
            [bytes([0xC1, 0x00, 0x03]), 0x08],  # SPI_CRC_ERR
        ]
        self.memory = bytearray(MEM_SIZE)
        self.session = 0x01
        self.unlocked = False
        self.seed: bytes | None = None
        self.seed_counter = 0
        self.key_attempts = 0
        self.lockout_until = 0.0

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None
        self._handlers = {
            0x10: self._svc_session,
            0x11: self._svc_reset,
            0x14: self._svc_clear_dtc,
            0x19: self._svc_read_dtc,
            0x22: self._svc_read_did,
            0x27: self._svc_security,
            0x2E: self._svc_write_did,
            0x31: self._svc_routine,
            0x3D: self._svc_write_memory,
            0x3E: self._svc_tester_present,
        }

    # ---------- 状态与存储 ----------
    def _reset_session_state(self) -> None:
        self.session = 0x01
        self.unlocked = False
        self.seed = None
        self.key_attempts = 0
        self.lockout_until = 0.0

    def _next_seed(self) -> bytes:
        self.seed_counter += 1
        value = (0xA5C30000 + self.seed_counter * 0x01010301) & 0xFFFFFFFF
        return struct.pack(">I", value)

    def read_memory(self, address: int, size: int) -> bytes:
        if not (MEM_BASE <= address and address + size <= MEM_BASE + MEM_SIZE):
            raise ValueError("address out of simulated memory")
        off = address - MEM_BASE
        return bytes(self.memory[off : off + size])

    # ---------- 10 / 11 / 3E ----------
    def _svc_session(self, req: bytes) -> list[bytes]:
        if len(req) != 2:
            return [neg(0x10, 0x13)]
        suppress, sub = bool(req[1] & 0x80), req[1] & 0x7F
        if sub not in (0x01, 0x03):
            return [neg(0x10, 0x12)]
        self._reset_session_state()
        self.session = sub
        return [] if suppress else [bytes([0x50, sub])]

    def _svc_reset(self, req: bytes) -> list[bytes]:
        if len(req) != 2:
            return [neg(0x11, 0x13)]
        suppress, sub = bool(req[1] & 0x80), req[1] & 0x7F
        if sub not in (0x01, 0x03):
            return [neg(0x11, 0x12)]
        self._reset_session_state()
        return [] if suppress else [bytes([0x51, sub])]

    def _svc_tester_present(self, req: bytes) -> list[bytes]:
        if len(req) != 2:
            return [neg(0x3E, 0x13)]
        suppress, sub = bool(req[1] & 0x80), req[1] & 0x7F
        if sub != 0x00:
            return [neg(0x3E, 0x12)]
        return [] if suppress else [b"\x7E\x00"]

    # ---------- 27 安全访问 ----------
    def _svc_security(self, req: bytes) -> list[bytes]:
        if len(req) < 2:
            return [neg(0x27, 0x13)]
        sub = req[1]
        if sub == 0x01:
            if len(req) != 2:
                return [neg(0x27, 0x13)]
            now = time.monotonic()
            if self.key_attempts >= self.max_key_attempts:
                if now < self.lockout_until:
                    return [neg(0x27, 0x37)]
                self.key_attempts = 0
                self.lockout_until = 0.0
            self.seed = self._next_seed()
            self.unlocked = False
            return [bytes([0x67, 0x01]) + self.seed]
        if sub == 0x02:
            if len(req) != 6:
                return [neg(0x27, 0x13)]
            if self.key_attempts >= self.max_key_attempts:
                return [neg(0x27, 0x36)]
            if self.seed is None:
                return [neg(0x27, 0x24)]
            expected = toy_key(self.seed)
            self.seed = None
            if hmac.compare_digest(req[2:6], expected):
                self.unlocked = True
                self.key_attempts = 0
                self.lockout_until = 0.0
                return [b"\x67\x02"]
            self.key_attempts += 1
            if self.key_attempts >= self.max_key_attempts:
                self.lockout_until = time.monotonic() + self.lockout_s
            return [neg(0x27, 0x35)]
        return [neg(0x27, 0x12)]

    # ---------- 22 / 2E DID ----------
    def _svc_read_did(self, req: bytes) -> list[bytes]:
        if len(req) != 3:
            return [neg(0x22, 0x13)]
        did = int.from_bytes(req[1:3], "big")
        if did not in self.dids:
            return [neg(0x22, 0x31)]
        return [bytes([0x62]) + req[1:3] + self.dids[did]]

    def _svc_write_did(self, req: bytes) -> list[bytes]:
        if len(req) < 4:
            return [neg(0x2E, 0x13)]
        did = int.from_bytes(req[1:3], "big")
        entry = self.DID_TABLE.get(did)
        if entry is None or not entry[2]:
            return [neg(0x2E, 0x31)]
        if len(req) - 3 != entry[1]:
            return [neg(0x2E, 0x13)]
        if not self.unlocked:
            return [neg(0x2E, 0x33)]
        if self.speed_kph > 0:
            return [neg(0x2E, 0x22)]
        self.dids[did] = req[3:]
        return [bytes([0x6E]) + req[1:3]]

    # ---------- 19 / 14 DTC ----------
    def _svc_read_dtc(self, req: bytes) -> list[bytes]:
        if len(req) != 3:
            return [neg(0x19, 0x13)]
        sub, mask = req[1], req[2]
        if sub == 0x02:
            resp = bytearray([0x59, 0x02, 0xFF])
            for dtc, status in self.dtcs:
                assert isinstance(dtc, bytes)
                if status & mask:
                    resp.extend(dtc)
                    resp.append(status)
            return [bytes(resp)]
        if sub == 0x01:
            count = sum(1 for _, status in self.dtcs if status & mask)
            return [bytes([0x59, 0x01, 0xFF, 0x01]) + struct.pack(">H", count)]
        return [neg(0x19, 0x12)]

    def _svc_clear_dtc(self, req: bytes) -> list[bytes]:
        if len(req) != 4:
            return [neg(0x14, 0x13)]
        if not self.unlocked:
            return [neg(0x14, 0x33)]
        if req[1:4] != b"\xFF\xFF\xFF":
            return [neg(0x14, 0x31)]
        for entry in self.dtcs:
            entry[1] = DEFAULT_STATUS
        return [b"\x54"]

    # ---------- 31 例程 ----------
    def _svc_routine(self, req: bytes) -> list[bytes]:
        if len(req) < 4:
            return [neg(0x31, 0x13)]
        sub = req[1]
        rid = int.from_bytes(req[2:4], "big")
        if sub not in (0x01, 0x03):
            return [neg(0x31, 0x12)]
        if rid not in (0x0201, 0x0202, 0xFF00):
            return [neg(0x31, 0x31)]
        if len(req) != 4:
            return [neg(0x31, 0x13)]
        if rid == 0x0202 and not self.unlocked:
            return [neg(0x31, 0x33)]
        if rid == 0xFF00 and sub == 0x01:
            return [neg(0x31, 0x78), bytes([0x71, 0x01, 0xFF, 0x00, 0x00])]
        return [bytes([0x71, sub, rid >> 8, rid & 0xFF, 0x00])]

    # ---------- 3D 写内存 ----------
    def _svc_write_memory(self, req: bytes) -> list[bytes]:
        if len(req) < 7 or req[1] != 0x14:
            return [neg(0x3D, 0x13)]
        address = int.from_bytes(req[2:6], "big")
        size = req[6]
        data = req[7:]
        if size == 0 or len(data) != size:
            return [neg(0x3D, 0x13)]
        if not self.unlocked:
            return [neg(0x3D, 0x33)]
        if address < MEM_BASE or address + size > MEM_BASE + MEM_SIZE:
            return [neg(0x3D, 0x31)]
        off = address - MEM_BASE
        self.memory[off : off + size] = data
        return [b"\x7D\x14"]

    # ---------- 分派与服务循环 ----------
    def dispatch(self, req: bytes) -> list[bytes]:
        if not req:
            return []
        sid = req[0]
        if sid not in self.ALL_SERVICES:
            return [neg(sid, 0x11)]
        if sid not in self.SESSION_SERVICES[self.session]:
            return [neg(sid, 0x7F)]
        return self._handlers[sid](req)

    def serve_once(self, timeout: float = 0.05) -> bool:
        req = self.transport.recv(timeout=timeout)
        if req is None:
            return False
        responses = self.dispatch(req)
        for idx, resp in enumerate(responses):
            if idx > 0:
                time.sleep(self.pending_delay_s)
            self.transport.send(resp)
        return True

    def serve_forever(self) -> None:
        while not self._stop.is_set():
            try:
                self.serve_once()
            except can.CanError:
                if self._stop.is_set():
                    break
                time.sleep(0.01)
            except Exception as exc:  # noqa: BLE001 - 服务端不因坏帧退出
                self.last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.01)

    def start(self) -> None:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.bus.shutdown()


def fmt(data: bytes) -> str:
    return " ".join(f"{b:02X}" for b in data)


class Reporter:
    def __init__(self) -> None:
        self.n = 0

    def show(self, label: str, res: UdsResult) -> UdsResult:
        self.n += 1
        parts = [f"[{self.n:02d}] {label}: req={fmt(res.req)} ->"]
        for p in res.pending:
            parts.append(f"pending={fmt(p)} |")
        if res.final is not None:
            tail = f"resp={fmt(res.final)} ({len(res.final)}B)"
            if res.nrc in NRC:
                tail += f" NRC={NRC[res.nrc]}"
            parts.append(tail)
        else:
            parts.append(f"<{res.error}, attempts={res.attempts}>")
        print(" ".join(parts), flush=True)
        return res


def unlock(client: UdsClient) -> bytes:
    seed_res = client.request(b"\x27\x01")
    assert seed_res.ok and seed_res.final is not None
    seed = seed_res.final[2:6]
    key_res = client.request(b"\x27\x02" + toy_key(seed))
    assert key_res.ok and key_res.final == b"\x67\x02"
    return seed


def run_demo(
    *,
    interface: str = "virtual",
    channel: str | None = None,
    fd: bool = True,
    timeout: float = 0.5,
    pending_delay_s: float = 0.15,
) -> None:
    srv = UdsDiagnosticNode(
        interface=interface,
        channel=channel,
        fd=fd,
        timeout=timeout,
        pending_delay_s=pending_delay_s,
    )
    srv.start()
    frame = "FD(TX_DL=8)" if fd else "classic(8B)"
    print(
        f"== Practice B UDS node: python-can {can.__version__}, interface={interface}, "
        f"channel={srv.channel}, frame={frame} =="
    )
    print(f"server: req=0x{srv.req_id:03X} resp=0x{srv.resp_id:03X} session=0x{srv.session:02X}")

    bus = can.Bus(interface=interface, channel=srv.channel)
    client = UdsClient(CanFdIsoTpTransport(bus, srv.req_id, srv.resp_id, fd=fd, timeout=timeout))
    rep = Reporter()
    try:
        rep.show("TesterPresent (default)", client.request(b"\x3E\x00"))
        r = rep.show("ReadDID 0xF190 VIN (multi-frame response)", client.request(b"\x22\xF1\x90"))
        assert r.ok and r.final is not None and r.final[3:] == b"LSVAM4187C2184321"
        rep.show("WriteDID 0xF190 in default session", client.request(b"\x2E\xF1\x90" + b"X" * 17))
        rep.show("SecurityAccess in default session", client.request(b"\x27\x01"))
        rep.show("ReadDID 0xF195 SW version", client.request(b"\x22\xF1\x95"))
        rep.show("SessionControl extended 0x03", client.request(b"\x10\x03"))

        seed_res = rep.show("RequestSeed", client.request(b"\x27\x01"))
        assert seed_res.final is not None
        seed = seed_res.final[2:6]
        wrong = bytes(b ^ 0xFF for b in toy_key(seed))
        rep.show(f"SendKey wrong ({fmt(wrong)})", client.request(b"\x27\x02" + wrong))
        seed_res = rep.show("RequestSeed retry", client.request(b"\x27\x01"))
        assert seed_res.final is not None
        key = toy_key(seed_res.final[2:6])
        rep.show(f"SendKey correct ({fmt(key)})", client.request(b"\x27\x02" + key))

        new_vin = b"LSVAM4187C9999999"
        rep.show(
            "WriteDID 0xF190 new VIN (multi-frame request)",
            client.request(b"\x2E\xF1\x90" + new_vin),
        )
        r = rep.show("ReadDID 0xF190 readback", client.request(b"\x22\xF1\x90"))
        assert r.ok and r.final is not None and r.final[3:] == new_vin
        rep.show("WriteDID 0x0100 radar config (4B)", client.request(b"\x2E\x01\x00\x03\x01\x00\x64"))
        rep.show("WriteDID 0xF195 read-only", client.request(b"\x2E\xF1\x95" + b"X" * 12))
        rep.show("ReadDID unknown 0xABCD", client.request(b"\x22\xAB\xCD"))

        r = rep.show("ReadDTC 0x19 02 08", client.request(b"\x19\x02\x08"))
        assert r.ok and r.final is not None and len(r.final) == 15
        rep.show("RoutineControl 0x0201 self-test", client.request(b"\x31\x01\x02\x01"))
        r = rep.show("RoutineControl 0xFF00 slow (0x78 pending)", client.request(b"\x31\x01\xFF\x00"))
        assert r.ok and r.final == b"\x71\x01\xFF\x00\x00" and len(r.pending) == 1
        rep.show(
            "WriteMemoryByAddress 0x3D (multi-frame request)",
            client.request(b"\x3D\x14\x20\x00\x00\x10\x04\xDE\xAD\xBE\xEF"),
        )
        assert srv.read_memory(0x20000010, 4) == b"\xDE\xAD\xBE\xEF"
        rep.show("ClearDTC 0x14 0xFFFFFF", client.request(b"\x14\xFF\xFF\xFF"))
        rep.show("ReadDTC after clear (mask 0x08)", client.request(b"\x19\x02\x08"))
        rep.show("ReadDTC mask 0x10 (status stays 0x50)", client.request(b"\x19\x02\x10"))

        srv.speed_kph = 50
        rep.show("WriteDID while speed=50", client.request(b"\x2E\x01\x00\x01\x02\x00\x64"))
        srv.speed_kph = 0
        rep.show("WriteDID after speed=0", client.request(b"\x2E\x01\x00\x01\x02\x00\x64"))
        rep.show("ECUReset hardReset 0x11 01", client.request(b"\x11\x01"))
        rep.show("SecurityAccess after reset", client.request(b"\x27\x01"))
        rep.show("TesterPresent suppressed 3E 80", client.request(b"\x3E\x80", timeout=0.1))
        rep.show("TesterPresent after suppressed", client.request(b"\x3E\x00"))
        rep.show("Unsupported service 0x99", client.request(b"\x99"))
    finally:
        bus.shutdown()
        srv.stop()

    empty_channel = f"{srv.channel}_nobody"
    tbus = can.Bus(interface="virtual", channel=empty_channel)
    try:
        tclient = UdsClient(
            CanFdIsoTpTransport(tbus, 0x7E1, 0x7E9, fd=fd, timeout=0.1)
        )
        t0 = time.monotonic()
        res = tclient.request(b"\x3E\x00", timeout=0.1, retries=1)
        elapsed = (time.monotonic() - t0) * 1e3
        rep.show(
            f"No-response address 0x7E1 (timeout=100ms, retries=1, elapsed={elapsed:.0f}ms)",
            res,
        )
        assert res.final is None and res.attempts == 2
    finally:
        tbus.shutdown()


def run_client_role(args: argparse.Namespace) -> None:
    if not args.channel:
        raise SystemExit("--role client 需要 --channel")
    bus = can.Bus(interface=args.interface, channel=args.channel)
    try:
        client = UdsClient(
            CanFdIsoTpTransport(bus, args.req_id, args.resp_id, fd=not args.classic, timeout=args.timeout)
        )
        rep = Reporter()
        rep.show("TesterPresent", client.request(b"\x3E\x00"))
        rep.show("ReadDID 0xF190", client.request(b"\x22\xF1\x90"))
    finally:
        bus.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Practice B UDS diagnostic node (virtual CAN / guided SocketCAN)")
    parser.add_argument("--role", choices=["both", "server", "client"], default="both")
    parser.add_argument("--interface", default="virtual", choices=["virtual", "socketcan"])
    parser.add_argument("--channel", default=None)
    parser.add_argument("--req-id", type=lambda x: int(x, 0), default=REQ_ID)
    parser.add_argument("--resp-id", type=lambda x: int(x, 0), default=RESP_ID)
    parser.add_argument("--classic", action="store_true", help="classic CAN 帧（默认 CAN FD 帧，TX_DL=8）")
    parser.add_argument("--timeout", type=float, default=0.5)
    parser.add_argument("--pending-ms", type=float, default=150.0)
    parser.add_argument("--lockout-ms", type=float, default=200.0)
    parser.add_argument("--seconds", type=float, default=0.0, help="server 模式运行秒数；0=永久")
    args = parser.parse_args()

    if args.role == "client":
        run_client_role(args)
        return
    if args.role == "both":
        run_demo(
            interface=args.interface,
            channel=args.channel,
            fd=not args.classic,
            timeout=args.timeout,
            pending_delay_s=args.pending_ms / 1000.0,
        )
        return

    srv = UdsDiagnosticNode(
        interface=args.interface,
        channel=args.channel,
        req_id=args.req_id,
        resp_id=args.resp_id,
        fd=not args.classic,
        timeout=args.timeout,
        pending_delay_s=args.pending_ms / 1000.0,
        lockout_s=args.lockout_ms / 1000.0,
    )
    print(
        f"UDS server: interface={args.interface} channel={srv.channel} "
        f"req=0x{srv.req_id:03X} resp=0x{srv.resp_id:03X}",
        flush=True,
    )
    try:
        if args.seconds > 0:
            end = time.monotonic() + args.seconds
            while time.monotonic() < end and not srv._stop.is_set():
                srv.serve_once()
        else:
            srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
