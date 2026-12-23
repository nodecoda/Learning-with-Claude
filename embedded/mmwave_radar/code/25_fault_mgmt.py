"""Ch 25 诊断与故障管理：故障注入 -> debounce -> DTC 生命周期 -> 安全状态 -> 读取/清除。

简化版的 DEM（Diagnostic Event Manager）：不是 AUTOSAR DEM 全量实现，只保留教学需要的
状态位、防抖、pending/confirmed、freeze frame、安全状态联动、黑匣子环形日志与复位原因。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

# ISO 14229-1 DTC status byte
TF = 0x01       # testFailed
TFTOC = 0x02    # testFailedThisOperationCycle
PDTC = 0x04     # pendingDTC
CDTC = 0x08     # confirmedDTC
TNCSLC = 0x10   # testNotCompletedSinceLastClear
TFSLC = 0x20    # testFailedSinceLastClear
TNCTOC = 0x40   # testNotCompletedThisOperationCycle
WIR = 0x80      # warningIndicatorRequested

SAFETY_RANK = {"NORMAL": 0, "DEGRADED": 1, "SAFE_STATE": 2}

STATUS_BITS = [
    (TF, "TF"), (TFTOC, "TFTOC"), (PDTC, "PDTC"), (CDTC, "CDTC"),
    (TNCSLC, "TNCSLC"), (TFSLC, "TFSLC"), (TNCTOC, "TNCTOC"), (WIR, "WIR"),
]


def status_str(s: int) -> str:
    names = [name for bit, name in STATUS_BITS if s & bit]
    return f"0x{s:02X}[{','.join(names) if names else '-'}]"


@dataclass(frozen=True)
class FaultDef:
    name: str
    dtc: bytes
    critical: bool
    confirm_cycles: int
    debounce: int
    heal: int
    warn: bool


@dataclass
class FaultRecord:
    defn: FaultDef
    status: int = TNCSLC | TNCTOC
    debounce: int = 0
    heal: int = 0
    fault_active: bool = False
    pending_cycles: int = 0
    occurrences: int = 0
    freeze_frame: dict | None = None
    cycle_failed: bool = False
    counted_this_cycle: bool = False


FAULTS = {
    "RF_PLL_UNLOCK": FaultDef("RF_PLL_UNLOCK", bytes([0xC1, 0x00, 0x01]), True, 1, 3, 3, True),
    "CAN_TX_TIMEOUT": FaultDef("CAN_TX_TIMEOUT", bytes([0xC1, 0x00, 0x02]), False, 2, 2, 2, True),
    "SPI_CRC_ERR": FaultDef("SPI_CRC_ERR", bytes([0xC1, 0x00, 0x03]), False, 1, 2, 2, False),
}


class BlackBox:
    """固定容量环形日志：满时丢最旧条目并计数，保证故障路径不阻塞。"""

    def __init__(self, capacity: int = 8) -> None:
        self.capacity = capacity
        self.buf: deque[str] = deque()
        self.total = 0
        self.dropped = 0

    def push(self, event: str) -> None:
        if len(self.buf) >= self.capacity:
            self.buf.popleft()
            self.dropped += 1
        self.buf.append(event)
        self.total += 1


class Dem:
    def __init__(self, bb_capacity: int = 8) -> None:
        self.records: dict[str, FaultRecord] = {name: FaultRecord(d) for name, d in FAULTS.items()}
        self.cycle = 0
        self.safety = "NORMAL"
        self.safety_latch = "NORMAL"  # ECC/CRC 等外部监控的安全状态锁存，复位才清
        self.bb = BlackBox(bb_capacity)
        self.reset_reason = "POWER_ON"
        self.boot_count = 1
        self.bb.push("boot reason=POWER_ON")

    # ---------- 采样 / 周期 ----------
    def start_operation_cycle(self) -> None:
        self.cycle += 1
        for rec in self.records.values():
            rec.status &= ~TFTOC
            rec.status |= TNCTOC
            rec.cycle_failed = False
            rec.counted_this_cycle = False
        self.bb.push(f"cycle {self.cycle} start")

    def inject(self, name: str, failed: bool, context: dict | None = None) -> None:
        rec = self.records[name]
        if failed:
            rec.heal = 0
            rec.debounce = min(rec.defn.debounce, rec.debounce + 1)
            if rec.debounce >= rec.defn.debounce:
                if not rec.fault_active:
                    rec.fault_active = True
                    rec.occurrences += 1
                    if rec.freeze_frame is None:
                        rec.freeze_frame = {"cycle": self.cycle, **(context or {})}
                    self.bb.push(f"{name} debounced ON cycle={self.cycle} occ={rec.occurrences}")
                rec.status |= TF | TFTOC | TFSLC
                rec.cycle_failed = True
        else:
            rec.debounce = 0
            if rec.fault_active:
                rec.heal = min(rec.defn.heal, rec.heal + 1)
                if rec.heal >= rec.defn.heal:
                    rec.fault_active = False
                    rec.heal = 0
                    rec.status &= ~TF
                    self.bb.push(f"{name} debounced OFF cycle={self.cycle}")
            # 未触发防抖的毛刺不应改变状态位
        self._update_safety("sample")

    def finish_test_cycle(self) -> None:
        for name, rec in self.records.items():
            rec.status &= ~(TNCTOC | TNCSLC)
            if rec.cycle_failed:
                rec.status |= TFTOC | TFSLC | PDTC
                if not rec.counted_this_cycle:
                    rec.pending_cycles += 1
                    rec.counted_this_cycle = True
                if rec.pending_cycles >= rec.defn.confirm_cycles and not (rec.status & CDTC):
                    rec.status |= CDTC
                    self.bb.push(f"{name} confirmedDTC cycle={self.cycle}")
            else:
                rec.pending_cycles = 0
                rec.status &= ~PDTC
            if rec.defn.warn and (rec.status & (TF | PDTC | CDTC)):
                rec.status |= WIR
            else:
                rec.status &= ~WIR
        self._update_safety(f"end cycle {self.cycle}")

    # ---------- 安全状态 ----------
    def _update_safety(self, event: str) -> None:
        critical = any(
            r.defn.critical and (r.fault_active or (r.status & CDTC))
            for r in self.records.values()
        )
        degraded = any(
            (not r.defn.critical) and (r.fault_active or (r.status & (PDTC | CDTC | WIR)))
            for r in self.records.values()
        )
        target = "SAFE_STATE" if critical else ("DEGRADED" if degraded else "NORMAL")
        if SAFETY_RANK[self.safety_latch] > SAFETY_RANK[target]:
            target = self.safety_latch
        if target != self.safety:
            self.bb.push(f"safety {self.safety}->{target} ({event})")
            self.safety = target

    def force_safety(self, level: str, reason: str) -> None:
        if SAFETY_RANK[level] > SAFETY_RANK[self.safety_latch]:
            self.safety_latch = level
        if SAFETY_RANK[self.safety_latch] > SAFETY_RANK[self.safety]:
            self.bb.push(f"safety {self.safety}->{self.safety_latch} ({reason})")
            self.safety = self.safety_latch
        else:
            self.bb.push(f"safety stays {self.safety} ({reason})")

    # ---------- UDS 接口 ----------
    def uds_read_dtc(self, mask: int = 0xFF) -> bytes:
        resp = bytearray([0x59, 0x02, 0xFF])  # 0xFF: DTCStatusAvailabilityMask
        for rec in self.records.values():
            if rec.status & mask:
                resp.extend(rec.defn.dtc)
                resp.append(rec.status)
        return bytes(resp)

    def uds_clear_dtc(self) -> bytes:
        for rec in self.records.values():
            rec.status = TNCSLC | TNCTOC
            rec.pending_cycles = 0
            rec.occurrences = 0
            rec.freeze_frame = None
            rec.cycle_failed = False
            rec.counted_this_cycle = False
            # 注意：不清 fault_active / debounce；物理故障仍在时安全状态必须保持隔离
        self.bb.push("UDS 0x14 clearDTC")
        self._update_safety("clearDTC")
        return bytes([0x54])

    def read_freeze_frame(self, name: str) -> dict | None:
        return self.records[name].freeze_frame

    def record_watchdog_reset(self, reason: str) -> None:
        self.reset_reason = "WATCHDOG"
        self.boot_count += 1
        self.safety = "NORMAL"
        self.safety_latch = "NORMAL"
        self.bb.push(f"WATCHDOG reset: {reason}")


class IntegrityMonitor:
    """ECC（SEC/DED）与通信 CRC 错误计数：作为独立健康监控输入，超阈值影响安全状态。"""

    def __init__(self, dem: Dem, *, window: int = 4, sec_threshold: int = 3, crc_threshold: int = 3) -> None:
        self.dem = dem
        self.window: deque[int] = deque(maxlen=window)
        self.sec_window = window
        self.sec_threshold = sec_threshold
        self.crc_threshold = crc_threshold
        self.ecc_sec_total = 0
        self.ecc_ded_total = 0
        self.crc_frames = 0
        self.crc_errors = 0

    def sample_ecc(self, sec: int = 0, ded: int = 0) -> None:
        self.ecc_sec_total += sec
        self.ecc_ded_total += ded
        self.window.append(sec)
        if ded > 0:
            self.dem.bb.push(f"ECC DED={ded} total={self.ecc_ded_total}")
            self.dem.force_safety("SAFE_STATE", f"ECC DED={ded}")
        elif sum(self.window) >= self.sec_threshold:
            self.dem.bb.push(f"ECC SEC {sum(self.window)}/{self.sec_window} samples")
            self.dem.force_safety("DEGRADED", f"ECC SEC rate {sum(self.window)}/{self.sec_window}")

    def sample_crc(self, ok: bool) -> None:
        self.crc_frames += 1
        if ok:
            return
        self.crc_errors += 1
        self.dem.bb.push(f"CRC error count={self.crc_errors}/{self.crc_frames}")
        if self.crc_errors >= self.crc_threshold:
            self.dem.force_safety("DEGRADED", f"CRC errors {self.crc_errors}/{self.crc_frames}")


def fmt_hex(data: bytes) -> str:
    return " ".join(f"{b:02X}" for b in data)


def dump_table(dem: Dem) -> None:
    for name, rec in dem.records.items():
        print(
            f"  {name:15s} status={status_str(rec.status)} db={rec.debounce}/{rec.defn.debounce} "
            f"active={rec.fault_active} pending_cycles={rec.pending_cycles} occ={rec.occurrences}"
        )
    print(f"  safety={dem.safety}")


def main() -> None:
    dem = Dem(bb_capacity=8)
    print(f"== Ch 25 DEM / fault management demo == safety={dem.safety} reset_reason={dem.reset_reason} boot={dem.boot_count}")

    print("\n-- cycle 1: 单点毛刺 vs 持续 RF_PLL_UNLOCK --")
    dem.start_operation_cycle()
    dem.inject("RF_PLL_UNLOCK", True, {"temp_c": 78, "speed_kmh": 60, "voltage_mv": 12400})
    dem.inject("RF_PLL_UNLOCK", False)
    print(f"one-sample glitch: RF_PLL_UNLOCK status={status_str(dem.records['RF_PLL_UNLOCK'].status)} active={dem.records['RF_PLL_UNLOCK'].fault_active}")

    for _ in range(4):
        dem.inject("RF_PLL_UNLOCK", True, {"temp_c": 78, "speed_kmh": 60, "voltage_mv": 12400, "rf_bist": 0x3})
    print(f"after sustained fault: RF_PLL_UNLOCK status={status_str(dem.records['RF_PLL_UNLOCK'].status)} safety={dem.safety}")
    print(f"freeze frame: {dem.read_freeze_frame('RF_PLL_UNLOCK')}")
    dem.finish_test_cycle()
    dump_table(dem)

    for _ in range(3):
        dem.inject("RF_PLL_UNLOCK", False)
    print(f"\nhealed RF_PLL_UNLOCK but confirmed latched: status={status_str(dem.records['RF_PLL_UNLOCK'].status)} safety={dem.safety}")

    print("\n-- cycle 2 & 3: CAN_TX_TIMEOUT 需要连续 2 个 operation cycle 才 confirmed --")
    dem.start_operation_cycle()
    for _ in range(2):
        dem.inject("CAN_TX_TIMEOUT", True, {"bus_load_pct": 92, "tx_err": 17})
    dem.finish_test_cycle()
    print("after cycle 2:")
    dump_table(dem)
    dem.start_operation_cycle()
    for _ in range(2):
        dem.inject("CAN_TX_TIMEOUT", True, {"bus_load_pct": 95, "tx_err": 31})
    dem.finish_test_cycle()
    print("after cycle 3:")
    dump_table(dem)

    print("\n-- UDS 0x19 读取与 0x14 清除（CAN_TX_TIMEOUT 仍处于物理故障中）--")
    resp = dem.uds_read_dtc(0x08)
    print(f"0x19 0x02 mask=0x08 -> {fmt_hex(resp)}")
    print(f"0x14 clear -> {fmt_hex(dem.uds_clear_dtc())}")
    print(f"after clear while CAN_TX_TIMEOUT still active: safety={dem.safety} (live fault still isolated)")
    dump_table(dem)
    resp2 = dem.uds_read_dtc(0x08)
    print(f"0x19 0x02 mask=0x08 after clear -> {fmt_hex(resp2)}")

    print("\n-- cycle 4: 故障修复后再清/再运行 --")
    dem.start_operation_cycle()
    for _ in range(2):
        dem.inject("CAN_TX_TIMEOUT", False)
    dem.finish_test_cycle()
    dump_table(dem)
    print(f"0x14 clear -> {fmt_hex(dem.uds_clear_dtc())}")
    dump_table(dem)

    print("\n-- ECC / CRC 错误计数 --")
    integ = IntegrityMonitor(dem)
    integ.sample_crc(True)
    integ.sample_crc(False)
    integ.sample_crc(False)
    print(f"crc after 3 frames (2 errors): crc_errors={integ.crc_errors}/{integ.crc_frames} safety={dem.safety}")
    integ.sample_crc(False)
    print(f"crc after 4th frame: crc_errors={integ.crc_errors}/{integ.crc_frames} safety={dem.safety}")
    integ.sample_ecc(sec=1)
    integ.sample_ecc(sec=1)
    print(f"ecc sec window sum={sum(integ.window)}/{integ.sec_window} safety={dem.safety}")
    integ.sample_ecc(sec=1)
    print(f"ecc sec threshold reached: sec_total={integ.ecc_sec_total} safety={dem.safety}")
    integ.sample_ecc(ded=1)
    print(f"ecc ded: ded_total={integ.ecc_ded_total} safety={dem.safety}")

    print("\n-- reset reason / watchdog / black box --")
    dem.record_watchdog_reset("adaptive task missed 2 deadlines")
    print(f"after reboot: reset_reason={dem.reset_reason} boot_count={dem.boot_count} safety={dem.safety}")
    print(f"blackbox: capacity={dem.bb.capacity} stored={len(dem.bb.buf)} total={dem.bb.total} dropped={dem.bb.dropped}")
    for line in list(dem.bb.buf)[-4:]:
        print(f"  last: {line}")


if __name__ == "__main__":
    main()
