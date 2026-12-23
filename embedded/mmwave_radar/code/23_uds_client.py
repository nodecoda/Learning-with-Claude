"""Ch 23 UDS client：驱动 23_uds_server.py 的 UDS server，走 python-can virtual 总线。

运行：.scratch/radar-env/bin/python embedded/mmwave_radar/code/23_uds_client.py
"""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import can


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SRV = _load("ch23_uds_server", Path(__file__).with_name("23_uds_server.py"))
IsoTpTransport = _SRV.IsoTpTransport
toy_key = _SRV.toy_key
NRC = _SRV.NRC


def fmt(data: bytes) -> str:
    return " ".join(f"{b:02X}" for b in data)


class UdsResult:
    def __init__(self, req: bytes, final: bytes | None, pending: list[bytes], attempts: int, error: str | None = None):
        self.req = req
        self.final = final
        self.pending = pending
        self.attempts = attempts
        self.error = error

    @property
    def ok(self) -> bool:
        return self.final is not None and not self.final.startswith(b"\x7F")

    @property
    def nrc(self) -> int | None:
        if self.final is not None and len(self.final) >= 3 and self.final[0] == 0x7F:
            return self.final[2]
        return None


class UdsClient:
    def __init__(self, transport) -> None:
        self.transport = transport

    def request(self, req: bytes, timeout: float = 0.3, retries: int = 0) -> UdsResult:
        pending: list[bytes] = []
        for attempt in range(1, retries + 2):
            self.transport.send(req)
            deadline = time.monotonic() + timeout
            pending = []
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                resp = self.transport.recv(timeout=remaining)
                if resp is None:
                    break
                if len(resp) >= 3 and resp[0] == 0x7F and resp[2] == 0x78:
                    pending.append(resp)
                    deadline = time.monotonic() + timeout  # P2* 延长等待
                    continue
                return UdsResult(req, resp, pending, attempt)
        return UdsResult(req, None, pending, retries + 1, f"timeout after {timeout*1e3:.0f} ms")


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
        print(" ".join(parts))
        return res


def unlock(client: UdsClient, rep: Reporter, label: str) -> None:
    seed_res = rep.show(f"{label}: RequestSeed", client.request(b"\x27\x01"))
    assert seed_res.ok and seed_res.final is not None
    seed = seed_res.final[2:6]
    key = toy_key(seed)
    rep.show(f"{label}: SendKey (key={fmt(key)})", client.request(b"\x27\x02" + key))


def main() -> None:
    print(f"== Ch 23 UDS demo: python-can {can.__version__}, interface=virtual ==")
    srv = _SRV.UdsServer(channel="radar_uds_ch23", timeout=0.5)
    srv.start()
    print(f"server: req=0x{srv.req_id:03X} resp=0x{srv.resp_id:03X} session=0x{srv.session:02X}")

    bus = can.Bus(interface="virtual", channel="radar_uds_ch23")
    client = UdsClient(IsoTpTransport(bus, 0x7E0, 0x7E8, timeout=0.5))
    rep = Reporter()
    try:
        rep.show("TesterPresent (default session)", client.request(b"\x3E\x00"))

        r = rep.show("ReadDataByIdentifier 0xF190 (VIN)", client.request(b"\x22\xF1\x90"))
        assert r.ok and r.final[3:] == b"LSVAM4187C2184321"

        rep.show(
            "WriteDataByIdentifier 0xF190 in default session",
            client.request(b"\x2E\xF1\x90" + b"X" * 17),
        )
        rep.show("SecurityAccess in default session", client.request(b"\x27\x01"))
        rep.show("DiagnosticSessionControl extended (0x03)", client.request(b"\x10\x03"))

        seed_res = rep.show("RequestSeed (extended)", client.request(b"\x27\x01"))
        assert seed_res.ok and seed_res.final is not None
        seed = seed_res.final[2:6]
        wrong_key = bytes(b ^ 0xFF for b in toy_key(seed))
        rep.show(f"SendKey wrong ({fmt(wrong_key)})", client.request(b"\x27\x02" + wrong_key))
        unlock(client, rep, "Retry")

        new_vin = b"LSVAM4187C9999999"
        rep.show(
            "WriteDID 0xF190 new VIN (multi-frame request)",
            client.request(b"\x2E\xF1\x90" + new_vin),
        )
        r = rep.show("ReadDID 0xF190 readback", client.request(b"\x22\xF1\x90"))
        assert r.ok and r.final[3:] == new_vin
        rep.show("WriteDID 0x0100 radar config (4B)", client.request(b"\x2E\x01\x00\x03\x01\x00\x64"))
        rep.show("ReadDID 0xF18C serial", client.request(b"\x22\xF1\x8C"))
        rep.show("WriteDID 0xF18C read-only", client.request(b"\x2E\xF1\x8C" + b"A" * 8))
        rep.show("RoutineControl 0x0201 radar self-test", client.request(b"\x31\x01\x02\x01"))
        rep.show(
            "RoutineControl 0xFF00 slow (expect 0x78 pending)",
            client.request(b"\x31\x01\xFF\x00", timeout=0.5),
        )
        r = rep.show("ReadDTCInformation 0x02 mask=0x08", client.request(b"\x19\x02\x08"))
        assert r.ok and len(r.final) == 3 + 3 * 4

        rep.show("SessionControl default (0x01)", client.request(b"\x10\x01"))
        rep.show("ClearDTC in default session", client.request(b"\x14\xFF\xFF\xFF"))
        rep.show("SessionControl extended (0x03)", client.request(b"\x10\x03"))
        unlock(client, rep, "ClearDTC")
        rep.show("ClearDTC 0xFFFFFF (extended+unlocked)", client.request(b"\x14\xFF\xFF\xFF"))
        rep.show("ReadDTCInformation after clear", client.request(b"\x19\x02\x08"))
        rep.show("ReadDID unknown 0xABCD", client.request(b"\x22\xAB\xCD"))
        rep.show("Unsupported service 0x99", client.request(b"\x99"))

        rep.show("ECUReset hardReset (0x11 0x01)", client.request(b"\x11\x01"))
        rep.show("SecurityAccess after reset (session back to default)", client.request(b"\x27\x01"))
        rep.show("TesterPresent suppressed (0x3E 0x80)", client.request(b"\x3E\x80", timeout=0.1))
        rep.show("TesterPresent after suppressed", client.request(b"\x3E\x00"))
    finally:
        bus.shutdown()
        srv.stop()

    # 超时重试：0x7E1 上没有任何 server
    tbus = can.Bus(interface="virtual", channel="radar_uds_ch23")
    try:
        tclient = UdsClient(IsoTpTransport(tbus, 0x7E1, 0x7E9, timeout=0.3))
        t0 = time.monotonic()
        res = tclient.request(b"\x3E\x00", timeout=0.1, retries=1)
        rep.show(
            f"No-response address 0x7E1 (timeout=100ms, retries=1, elapsed={(time.monotonic()-t0)*1e3:.0f}ms)",
            res,
        )
        assert res.final is None and res.attempts == 2
    finally:
        tbus.shutdown()


if __name__ == "__main__":
    main()
