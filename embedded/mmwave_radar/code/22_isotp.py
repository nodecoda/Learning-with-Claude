"""Ch 22 ISO-TP（ISO 15765-2）：SF/FF/CF/FC、BS/STmin、超时与异常用例（经典 CAN 8 字节帧）。"""
from __future__ import annotations

import threading
import time

import can

FC_CTS, FC_WAIT, FC_OVFLW = 0x00, 0x01, 0x02
PAD = 0xCC


class IsoTpError(RuntimeError):
    pass


def decode_stmin(value: int) -> float:
    """返回秒。0x00-0x7F: ms；0xF1-0xF9: 100-900 us；其余为保留值。"""
    if 0x00 <= value <= 0x7F:
        return value / 1000.0
    if 0xF1 <= value <= 0xF9:
        return (value - 0xF0) * 100e-6
    raise IsoTpError(f"reserved STmin 0x{value:02X}")


def encode_stmin(ms: int) -> int:
    if not 0 <= ms <= 127:
        raise IsoTpError("demo STmin 只支持 0..127 ms")
    return ms


def _pad8(frame: bytes | bytearray) -> bytes:
    if len(frame) > 8:
        raise IsoTpError(f"frame > 8 bytes: {len(frame)}")
    return bytes(frame) + bytes([PAD]) * (8 - len(frame))


def _expect_frame(bus: can.BusABC, arb_id: int, timeout: float) -> bytes | None:
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        msg = bus.recv(timeout=remaining)
        if msg is None:
            return None
        if msg.arbitration_id == arb_id and not msg.is_error_frame and not msg.is_remote_frame:
            return bytes(msg.data)


class IsoTpTransport:
    """单向请求-响应风格的 ISO-TP 端点：send() 发多帧并等 FC，recv() 收多帧并发 FC。"""

    def __init__(
        self,
        bus: can.BusABC,
        tx_id: int,
        rx_id: int,
        *,
        timeout: float = 0.5,
        block_size: int = 0,
        stmin_ms: int = 0,
        max_wait_fc: int = 3,
        max_payload: int = 4095,
        is_extended: bool = False,
    ) -> None:
        self.bus = bus
        self.tx_id = tx_id
        self.rx_id = rx_id
        self.timeout = timeout
        self.block_size = block_size
        self.stmin_ms = stmin_ms
        self.max_wait_fc = max_wait_fc
        self.max_payload = max_payload
        self.is_extended = is_extended
        self.last_stats: dict[str, int] = {}

    def _send_frame(self, frame: bytes | bytearray) -> None:
        self.bus.send(
            can.Message(
                arbitration_id=self.tx_id,
                data=_pad8(frame),
                is_extended_id=self.is_extended,
                is_fd=False,
            )
        )

    def _recv_frame(self, timeout: float) -> bytes | None:
        return _expect_frame(self.bus, self.rx_id, timeout)

    def _send_fc(self, fs: int, bs: int = 0, stmin: int = 0) -> None:
        self._send_frame(bytes([0x30 | fs, bs, stmin]))

    def _wait_fc(self) -> tuple[int, float, int]:
        waits = 0
        cts = 0
        while True:
            frame = self._recv_frame(self.timeout)
            if frame is None:
                raise TimeoutError(f"FC timeout after {self.timeout*1e3:.0f} ms")
            if frame[0] & 0xF0 != 0x30:
                raise IsoTpError(f"expected FC, got PCI 0x{frame[0]:02X}")
            fs = frame[0] & 0x0F
            if fs == FC_WAIT:
                waits += 1
                if waits > self.max_wait_fc:
                    raise IsoTpError(f"N_WFT_R exceeded ({self.max_wait_fc})")
                continue
            if fs == FC_OVFLW:
                raise IsoTpError("FC overflow: receiver buffer too small")
            if fs != FC_CTS:
                raise IsoTpError(f"invalid FC FS 0x{fs:X}")
            cts += 1
            return frame[1], decode_stmin(frame[2]), waits  # type: ignore[return-value]

    def send(self, payload: bytes) -> dict[str, int]:
        if not 1 <= len(payload) <= 4095:
            raise IsoTpError("classic ISO-TP 单次 payload 长度范围 1..4095")
        stats = {"frames_tx": 0, "cf": 0, "fc_rx": 0, "wait_rx": 0, "bytes": len(payload)}
        if len(payload) <= 7:
            self._send_frame(bytes([len(payload)]) + payload)
            stats["frames_tx"] = 1
            self.last_stats = stats
            return stats

        total = len(payload)
        self._send_frame(bytes([0x10 | ((total >> 8) & 0x0F), total & 0xFF]) + payload[:6])
        stats["frames_tx"] += 1
        offset = 6
        seq = 1
        last_cf_time: float | None = None
        while offset < total:
            bs, stmin_s, waits = self._wait_fc()
            stats["fc_rx"] += 1
            stats["wait_rx"] += waits
            sent_in_block = 0
            while offset < total and (bs == 0 or sent_in_block < bs):
                if last_cf_time is not None:
                    gap = stmin_s - (time.monotonic() - last_cf_time)
                    if gap > 0:
                        time.sleep(gap)
                chunk = payload[offset : offset + 7]
                self._send_frame(bytes([0x20 | seq]) + chunk)
                last_cf_time = time.monotonic()
                offset += len(chunk)
                sent_in_block += 1
                seq = (seq + 1) & 0x0F
                stats["cf"] += 1
                stats["frames_tx"] += 1
        self.last_stats = stats
        return stats

    def recv(self, timeout: float | None = None) -> bytes | None:
        tmo = self.timeout if timeout is None else timeout
        stats = {"frames_rx": 0, "cf": 0, "fc_tx": 0, "bytes": 0}
        frame = self._recv_frame(tmo)
        if frame is None:
            self.last_stats = stats
            return None
        pci = frame[0] & 0xF0
        if pci == 0x00:
            sf_len = frame[0] & 0x0F
            if sf_len == 0:
                raise IsoTpError("CAN FD escape SF (0x00) 不在经典 ISO-TP 范围内")
            if sf_len > 7:
                raise IsoTpError(f"classic SF_DL={sf_len} > 7 invalid")
            stats["frames_rx"] = 1
            stats["bytes"] = sf_len
            self.last_stats = stats
            return frame[1 : 1 + sf_len]
        if pci != 0x10:
            raise IsoTpError(f"expected SF or FF, got PCI 0x{frame[0]:02X}")
        total = ((frame[0] & 0x0F) << 8) | frame[1]
        if total == 0:
            raise IsoTpError("32-bit FF_DL（CAN FD ISO 15765-2:2016）不在经典 demo 范围内")
        if total < 8:
            raise IsoTpError(f"FF_DL={total} < 8 invalid (应使用 SF)")
        if total > self.max_payload:
            self._send_fc(FC_OVFLW)
            stats["fc_tx"] += 1
            self.last_stats = stats
            raise IsoTpError(f"payload {total} > receiver buffer {self.max_payload}")
        buf = bytearray(frame[2:8])
        stats["frames_rx"] = 1
        expected_seq = 1
        cf_in_block = 0
        self._send_fc(FC_CTS, self.block_size, encode_stmin(self.stmin_ms))
        stats["fc_tx"] += 1
        while len(buf) < total:
            nxt = self._recv_frame(tmo)
            if nxt is None:
                self.last_stats = stats
                raise TimeoutError(f"CF timeout after {tmo*1e3:.0f} ms")
            if nxt[0] & 0xF0 != 0x20:
                raise IsoTpError(f"expected CF, got PCI 0x{nxt[0]:02X}")
            seq = nxt[0] & 0x0F
            if seq != expected_seq:
                raise IsoTpError(f"CF sequence: expected {expected_seq} got {seq}")
            buf.extend(nxt[1:8])
            stats["frames_rx"] += 1
            stats["cf"] += 1
            cf_in_block += 1
            expected_seq = (expected_seq + 1) & 0x0F
            if (
                len(buf) < total
                and self.block_size > 0
                and cf_in_block >= self.block_size
            ):
                self._send_fc(FC_CTS, self.block_size, encode_stmin(self.stmin_ms))
                stats["fc_tx"] += 1
                cf_in_block = 0
        stats["bytes"] = total
        self.last_stats = stats
        return bytes(buf[:total])


def transfer(
    payload: bytes,
    *,
    bs: int = 4,
    stmin_ms: int = 0,
    timeout: float = 0.5,
    rx_max_payload: int = 4095,
    chan: str,
) -> tuple[dict | None, bytes | None, str | None, str | None]:
    tx_bus = can.Bus(interface="virtual", channel=chan)
    rx_bus = can.Bus(interface="virtual", channel=chan)
    sender = IsoTpTransport(tx_bus, 0x700, 0x708, timeout=timeout, block_size=bs)
    receiver = IsoTpTransport(
        rx_bus, 0x708, 0x700, timeout=timeout, block_size=bs, stmin_ms=stmin_ms, max_payload=rx_max_payload
    )
    got: dict[str, object] = {}

    def rx_loop() -> None:
        try:
            got["payload"] = receiver.recv()
            got["stats"] = receiver.last_stats.copy()
        except Exception as exc:  # noqa: BLE001 - demo 捕获并记录
            got["error"] = f"{type(exc).__name__}: {exc}"

    thread = threading.Thread(target=rx_loop, daemon=True)
    thread.start()
    tx_stats: dict | None = None
    tx_err: str | None = None
    try:
        tx_stats = sender.send(payload)
    except Exception as exc:  # noqa: BLE001
        tx_err = f"{type(exc).__name__}: {exc}"
    thread.join(timeout + 0.5)
    tx_bus.shutdown()
    rx_bus.shutdown()
    return tx_stats, got.get("payload"), got.get("error"), tx_err  # type: ignore[return-value]


def demo_basic() -> None:
    print("== 正常路径：SF / FF+CF / 多块 FC / 序列号回绕 ==")
    cases = [
        ("7B (SF)", bytes(range(7)), 4),
        ("8B (FF+1CF)", bytes(range(8)), 4),
        ("63B (9CF, BS=4)", bytes((i * 7) & 0xFF for i in range(63)), 4),
        ("120B (17CF, seq wrap)", bytes((i * 3) & 0xFF for i in range(120)), 4),
        ("4095B (585CF, BS=0)", bytes((i * 11) & 0xFF for i in range(4095)), 0),
    ]
    for idx, (name, payload, bs) in enumerate(cases):
        t0 = time.monotonic()
        tx, rx, rx_err, tx_err = transfer(payload, bs=bs, chan=f"iso_{idx}")
        dt = (time.monotonic() - t0) * 1e3
        ok = rx == payload and tx_err is None and rx_err is None
        print(
            f"{name:22s} ok={ok} tx_frames={tx['frames_tx'] if tx else '-'} "
            f"cf={tx['cf'] if tx else '-'} fc_rx={tx['fc_rx'] if tx else '-'} "
            f"elapsed={dt:.1f}ms err={tx_err or rx_err}"
        )


def demo_errors() -> None:
    print("== 边界与错误路径 ==")
    # 1) 4096 字节超 12-bit FF 长度
    tx_bus = can.Bus(interface="virtual", channel="iso_toolong")
    sender = IsoTpTransport(tx_bus, 0x700, 0x708, timeout=0.1)
    try:
        sender.send(bytes(4096))
    except IsoTpError as exc:
        print(f"4096B: {exc}")
    tx_bus.shutdown()

    # 2) 接收端缓冲 64B，FF 声明 100B -> FC overflow
    _, _, rx_err, tx_err = transfer(bytes(100), bs=0, timeout=0.2, rx_max_payload=64, chan="iso_ovf")
    print(f"overflow: sender='{tx_err}' receiver='{rx_err}'")

    # 3) 发送端等 FC 超时（无接收节点）
    lonely = can.Bus(interface="virtual", channel="iso_nofc")
    sender = IsoTpTransport(lonely, 0x700, 0x708, timeout=0.1)
    t0 = time.monotonic()
    try:
        sender.send(bytes(range(8)))
    except TimeoutError as exc:
        print(f"no receiver: {exc} elapsed={(time.monotonic()-t0)*1e3:.0f}ms")
    lonely.shutdown()

    # 4) 序列号错误：手工在 FC 后发 seq=2 的 CF
    s_bus = can.Bus(interface="virtual", channel="iso_badseq")
    r_bus = can.Bus(interface="virtual", channel="iso_badseq")
    receiver = IsoTpTransport(r_bus, 0x708, 0x700, timeout=0.2)
    got: dict[str, str] = {}

    def rx_bad_seq() -> None:
        try:
            receiver.recv()
        except Exception as exc:  # noqa: BLE001
            got["error"] = f"{type(exc).__name__}: {exc}"

    th = threading.Thread(target=rx_bad_seq, daemon=True)
    th.start()
    s_bus.send(can.Message(arbitration_id=0x700, data=_pad8(bytes([0x10, 0x08]) + bytes(6)), is_extended_id=False))
    fc = _expect_frame(s_bus, 0x708, 0.3)
    print(f"manual sender got FC: {fc[:3].hex() if fc else None}")
    s_bus.send(can.Message(arbitration_id=0x700, data=_pad8(bytes([0x22]) + bytes(7)), is_extended_id=False))
    th.join(0.5)
    print(f"bad sequence: {got.get('error')}")
    s_bus.shutdown()
    r_bus.shutdown()


def demo_stmin_and_wait() -> None:
    print("== STmin 与 FC WAIT ==")
    t0 = time.monotonic()
    tx, rx, rx_err, tx_err = transfer(bytes(range(20)), bs=0, stmin_ms=5, chan="iso_stmin")
    dt = (time.monotonic() - t0) * 1e3
    print(f"STmin=5ms: ok={rx == bytes(range(20))} cf={tx['cf'] if tx else '-'} elapsed={dt:.1f}ms err={tx_err or rx_err}")

    s_bus = can.Bus(interface="virtual", channel="iso_wait")
    r_bus = can.Bus(interface="virtual", channel="iso_wait")
    sender = IsoTpTransport(s_bus, 0x700, 0x708, timeout=0.5)
    got: dict[str, object] = {}
    payload = bytes(range(20))

    def manual_rx_with_wait() -> None:
        ff = _expect_frame(r_bus, 0x700, 0.5)
        if ff is None:
            got["error"] = "no FF"
            return
        total = ((ff[0] & 0x0F) << 8) | ff[1]
        buf = bytearray(ff[2:8])
        seq = 1
        for _ in range(2):
            r_bus.send(can.Message(arbitration_id=0x708, data=_pad8(bytes([0x31, 0x00, 0x00])), is_extended_id=False))
            time.sleep(0.01)
        r_bus.send(can.Message(arbitration_id=0x708, data=_pad8(bytes([0x30, 0x00, 0x00])), is_extended_id=False))
        while len(buf) < total:
            cf = _expect_frame(r_bus, 0x700, 0.5)
            if cf is None:
                got["error"] = "no CF"
                return
            if (cf[0] & 0x0F) != seq:
                got["error"] = f"seq {seq} got {cf[0] & 0x0F}"
                return
            buf.extend(cf[1:8])
            seq = (seq + 1) & 0x0F
        got["payload"] = bytes(buf[:total])

    th = threading.Thread(target=manual_rx_with_wait, daemon=True)
    th.start()
    stats = sender.send(payload)
    th.join(1.0)
    print(
        f"FC WAIT x2 then CTS: ok={got.get('payload') == payload} "
        f"frames_tx={stats['frames_tx']} cf={stats['cf']} fc_rx={stats['fc_rx']} wait_rx={stats['wait_rx']} err={got.get('error')}"
    )
    s_bus.shutdown()
    r_bus.shutdown()


def demo_stmin_decode() -> None:
    print("== STmin 编码解码 ==")
    for code in (0x00, 0x05, 0x7F, 0xF1, 0xF9):
        print(f"0x{code:02X} -> {decode_stmin(code)*1e6:.0f} us")
    try:
        decode_stmin(0x80)
    except IsoTpError as exc:
        print(f"0x80 -> {exc}")


def main() -> None:
    print(f"python-can {can.__version__} / virtual bus")
    demo_stmin_decode()
    demo_basic()
    demo_stmin_and_wait()
    demo_errors()


if __name__ == "__main__":
    main()
