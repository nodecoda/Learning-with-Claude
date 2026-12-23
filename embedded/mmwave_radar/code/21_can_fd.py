"""Ch 21 CAN 与 CAN FD：位填充、CRC-15、仲裁、位定时、错误计数与虚拟总线收发。"""
from __future__ import annotations

import can


class StuffError(ValueError):
    pass


# ---------- 位级工具 ----------
def bits_from_bytes(data: bytes) -> list[int]:
    out: list[int] = []
    for byte in data:
        for shift in range(7, -1, -1):
            out.append((byte >> shift) & 1)
    return out


def bits_to_int(bits: list[int]) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | b
    return v


def crc15_can(bits: list[int]) -> int:
    """CRC-15/CAN：poly=0x4599, init=0, 无反射、无最终异或。输入为去填充 bit 流。"""
    crc = 0
    for b in bits:
        nxt = ((crc >> 14) & 1) ^ b
        crc = (crc << 1) & 0x7FFF
        if nxt:
            crc ^= 0x4599
    return crc


def stuff_bits(bits: list[int]) -> tuple[list[int], list[int]]:
    """连续 5 个相同 bit 后插入相反 bit。返回 (填充后位流, 插入位置列表)。"""
    out: list[int] = []
    positions: list[int] = []
    run = 0
    last = -1
    for b in bits:
        if run == 5:
            positions.append(len(out))
            out.append(1 - last)
            last = 1 - last
            run = 1
        out.append(b)
        if b == last:
            run += 1
        else:
            last = b
            run = 1
    return out, positions


def unstuff_bits(bits: list[int]) -> tuple[list[int], int]:
    """还原位流；在应出现填充位的位置遇到相同 bit 时抛 StuffError。"""
    out: list[int] = []
    run = 0
    last = -1
    i = 0
    removed = 0
    while i < len(bits):
        b = bits[i]
        if run == 5:
            if b == last:
                raise StuffError(f"pos {i}: 连续 6 个相同 bit（{b}），缺少 stuff bit")
            removed += 1
            run = 0
            last = -1
            i += 1
            continue
        out.append(b)
        if b == last:
            run += 1
        else:
            last = b
            run = 1
        i += 1
    return out, removed


def classic_data_frame_bits(std_id: int, data: bytes) -> list[int]:
    if not 0 <= std_id <= 0x7FF:
        raise ValueError("标准帧 ID 超出 11-bit")
    if len(data) > 8:
        raise ValueError("经典 CAN 数据最多 8 字节")
    sof = [0]
    arb = [(std_id >> i) & 1 for i in range(10, -1, -1)]
    ctrl = [0, 0, 0] + [((len(data) >> i) & 1) for i in range(3, -1, -1)]  # RTR,IDE,r0,DLC
    raw = sof + arb + ctrl + bits_from_bytes(data)
    crc = crc15_can(raw)
    crc_bits = [(crc >> i) & 1 for i in range(14, -1, -1)]
    return raw + crc_bits  # 动态填充范围：SOF .. CRC sequence


def demo_crc_and_stuffing() -> None:
    print("== CRC-15/CAN 与位填充 ==")
    check = crc15_can(bits_from_bytes(b"123456789"))
    print(f"crc15 check('123456789') = 0x{check:04X} (标准校验值 0x059E)")
    assert check == 0x059E

    std_id, data = 0x123, bytes([0xFF, 0x00, 0xFF, 0x0F])
    raw = classic_data_frame_bits(std_id, data)
    crc_rx = bits_to_int(raw[-15:])
    stuffed, positions = stuff_bits(raw)
    print(f"frame: id=0x{std_id:03X} data={data.hex()} dlc={len(data)}")
    print(f"destuffed bits(SOF..CRC)={len(raw)} crc=0x{crc_rx:04X} crc_bits={''.join(map(str, raw[-15:]))}")
    print(f"stuff bits inserted={len(positions)} at {positions[:8]}{'...' if len(positions) > 8 else ''}")
    print(f"stuffed length={len(stuffed)} head={''.join(map(str, stuffed[:36]))}")
    back, removed = unstuff_bits(stuffed)
    print(f"unstuff roundtrip_ok={back == raw} removed={removed}")

    # 错误例：把一个 stuff bit 删掉，接收端会看到 6 个连续相同 bit
    pos = positions[0]
    bad = stuffed[:pos] + stuffed[pos + 1 :]
    try:
        unstuff_bits(bad)
    except StuffError as exc:
        print(f"negative case: {exc}")


# ---------- 仲裁 ----------
def arbitration_bits(arb_id: int, extended: bool) -> list[int]:
    if not extended:
        if not 0 <= arb_id <= 0x7FF:
            raise ValueError("标准帧 ID 超出 11-bit")
        return [(arb_id >> i) & 1 for i in range(10, -1, -1)] + [0]  # RTR=0
    if not 0 <= arb_id <= 0x1FFFFFFF:
        raise ValueError("扩展帧 ID 超出 29-bit")
    base = arb_id >> 18
    ext = arb_id & 0x3FFFF
    return (
        [(base >> i) & 1 for i in range(10, -1, -1)]
        + [1, 1]  # SRR=1, IDE=1
        + [(ext >> i) & 1 for i in range(17, -1, -1)]
        + [0]  # RTR=0
    )


def arbitrate(node_a: tuple[int, bool], node_b: tuple[int, bool]) -> str:
    a = arbitration_bits(*node_a)
    b = arbitration_bits(*node_b)
    for idx, (ba, bb) in enumerate(zip(a, b)):
        bus = ba & bb  # 线与：0(dominant) 胜出
        if ba != bb:
            winner = "A" if ba == bus else "B"
            fmt = lambda nid, ext: f"0x{nid:X}{'(ext)' if ext else '(std)'}"
            return f"A={fmt(*node_a)} B={fmt(*node_b)} diff@{idx} bus={bus} winner={winner}"
    if len(a) != len(b):
        # 相同 ID 前 11 bit 后，标准帧 RTR(0) 与扩展帧 SRR(1) 已在逐位比较中分出胜负
        return "unreachable"
    return "same frame (both stay)"


def demo_arbitration() -> None:
    print("== 仲裁（ID 越小越优先，0=dominant 胜出）==")
    print(" " + arbitrate((0x123, False), (0x124, False)))
    print(" " + arbitrate((0x123, False), (0x123 << 18, True)))
    # 逐位打印第一组
    a = arbitration_bits(0x123, False)
    b = arbitration_bits(0x124, False)
    print(" arb bits 0x123 (ID+RTR):", "".join(map(str, a)))
    print(" arb bits 0x124 (ID+RTR):", "".join(map(str, b)))
    print(f" wired-AND bus : {''.join(str(x & y) for x, y in zip(a, b))}")


# ---------- 位定时 ----------
def bit_timing(
    f_clock_hz: int,
    bitrate: int,
    prescaler: int,
    prop_seg_tq: int,
    phase1_tq: int,
    phase2_tq: int,
    sjw_tq: int,
) -> dict[str, float | int]:
    total_tq = 1 + prop_seg_tq + phase1_tq + phase2_tq
    actual = f_clock_hz / (prescaler * total_tq)
    sample_point = (1 + prop_seg_tq + phase1_tq) / total_tq
    if sjw_tq > min(phase1_tq, phase2_tq):
        raise ValueError("SJW 不能大于 min(phase1, phase2)")
    if not 0.75 <= sample_point <= 0.90:
        raise ValueError(f"采样点 {sample_point:.1%} 超出仲裁相位 75%-90% 经验范围")
    if abs(actual - bitrate) / bitrate > 0.005:
        raise ValueError(f"实际波特率 {actual:.0f} 与目标 {bitrate} 偏差 >0.5%")
    return {
        "tq_ns": 1e9 * prescaler / f_clock_hz,
        "total_tq": total_tq,
        "actual": actual,
        "sample_point": sample_point,
    }


def demo_bit_timing() -> None:
    print("== 位定时（f_clock=80 MHz）==")
    cases = [
        ("arbitration 500k", 500_000, 10, 8, 5, 2, 2),
        ("data phase 2M", 2_000_000, 4, 5, 2, 2, 2),
    ]
    for name, rate, psc, prop, p1, p2, sjw in cases:
        t = bit_timing(80_000_000, rate, psc, prop, p1, p2, sjw)
        print(
            f"{name:16s} psc={psc:2d} tq={t['tq_ns']:.1f}ns tq/bit={t['total_tq']} "
            f"actual={t['actual']/1e6:.3f}Mbps sample={t['sample_point']:.1%} sjw={sjw}"
        )
    try:
        bit_timing(80_000_000, 500_000, 10, 3, 2, 10, 2)
    except ValueError as exc:
        print(f"bad config: {exc}")


# ---------- 错误计数与状态机 ----------
class CanErrorModel:
    def __init__(self) -> None:
        self.tec = 0
        self.rec = 0

    @property
    def state(self) -> str:
        if self.tec > 255:
            return "bus-off"
        if self.tec > 127 or self.rec > 127:
            return "error-passive"
        return "error-active"

    def tx_error(self) -> None:
        self.tec = min(256, self.tec + 8)

    def rx_error(self) -> None:
        self.rec = min(256, self.rec + 1)

    def tx_ok(self) -> None:
        self.tec = max(0, self.tec - 1)

    def rx_ok(self) -> None:
        if self.rec > 127:
            self.rec = 119  # ISO 11898-1：error-passive 收到正确帧后回到 119
        else:
            self.rec = max(0, self.rec - 1)

    def bus_off_recover(self, bitrate: int) -> float:
        self.tec = 0
        self.rec = 0
        return 128 * 11 / bitrate


def demo_error_counters() -> None:
    print("== TEC/REC 与 error state ==")
    node = CanErrorModel()
    print(f"init: tec={node.tec} rec={node.rec} state={node.state}")
    for _ in range(16):
        node.tx_error()
    print(f"after 16 tx errors: tec={node.tec} state={node.state}")
    for _ in range(16):
        node.tx_error()
    print(f"after 16 more tx errors: tec={node.tec} state={node.state}")
    wait_s = node.bus_off_recover(500_000)
    print(f"bus-off recovery: 128*11 bits @500k = {wait_s*1e3:.3f} ms -> tec={node.tec} state={node.state}")
    rx = CanErrorModel()
    for _ in range(128):
        rx.rx_error()
    print(f"rx errors=128: rec={rx.rec} state={rx.state}")
    rx.rx_ok()
    print(f"one good rx frame: rec={rx.rec} state={rx.state}")


# ---------- CAN FD DLC、BRS/ESI ----------
FD_DLC = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64]


def demo_fd_dlc() -> None:
    print("== CAN FD DLC 编码（4-bit 码值 -> 字节数）==")
    print(" ".join(f"{i}:{n}" for i, n in enumerate(FD_DLC)))
    print("BRS=1: 仲裁段用标称速率，数据段切到 data bitrate；ESI=1: 发送节点处于 error-passive")


# ---------- 虚拟总线 ----------
def demo_virtual_bus() -> None:
    print("== python-can virtual bus 两节点收发 ==")
    bus_a = can.Bus(interface="virtual", channel="radar_ch21")
    bus_b = can.Bus(interface="virtual", channel="radar_ch21")
    try:
        classic = can.Message(
            arbitration_id=0x123, data=bytes([0xDE, 0xAD, 0xBE, 0xEF]), is_extended_id=False
        )
        bus_a.send(classic)
        rx = bus_b.recv(timeout=1.0)
        print(
            f"classic rx: id=0x{rx.arbitration_id:03X} dlc={rx.dlc} len={len(rx.data)} "
            f"data={rx.data.hex()} match={rx.data == classic.data}"
        )

        payload = bytes(range(64))
        fd = can.Message(
            arbitration_id=0x321,
            data=payload,
            is_extended_id=False,
            is_fd=True,
            bitrate_switch=True,
            error_state_indicator=True,
            dlc=15,
        )
        bus_a.send(fd)
        rx = bus_b.recv(timeout=1.0)
        print(
            f"fd rx: id=0x{rx.arbitration_id:03X} dlc_field={rx.dlc} len={len(rx.data)} "
            f"fd={rx.is_fd} brs={rx.bitrate_switch} esi={rx.error_state_indicator} match={rx.data == payload}"
        )
    finally:
        bus_a.shutdown()
        bus_b.shutdown()

    lonely = can.Bus(interface="virtual", channel="radar_ch21_nopeer")
    try:
        lonely.send(can.Message(arbitration_id=0x555, data=b"\x01", is_extended_id=False))
        got = lonely.recv(timeout=0.05)
        print(f"no-peer send returned ok; recv={got} (virtual bus 不模拟 ACK/仲裁/错误帧)")
    finally:
        lonely.shutdown()


def main() -> None:
    demo_crc_and_stuffing()
    demo_arbitration()
    demo_bit_timing()
    demo_error_counters()
    demo_fd_dlc()
    demo_virtual_bus()


if __name__ == "__main__":
    main()
