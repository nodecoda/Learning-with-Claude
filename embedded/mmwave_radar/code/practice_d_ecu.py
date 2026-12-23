"""练习 D 参考实现：校准 A/B、POST/BIST、去抖 DTC 与 OTA A/B 回滚（纯仿真）。

运行示例：
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_d_ecu.py --scenario all
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_d_ecu.py --scenario runtime-fault

注意：HMAC-SHA256 只是教学用“带密钥校验”，不是量产安全启动方案；量产应使用
HSM/安全岛中的非对称签名（如 ECDSA P-256 / Ed25519）与只读信任根。
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import struct
import tempfile
import zlib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

DEMO_KEY = b"practice-d-demo-key-not-for-production"
OTA_MAX_IMAGE = 4096
OTA_CHUNK = 32


class CalibrationError(RuntimeError):
    """校准缺失、格式错误或 CRC 不匹配。"""


class OtaError(RuntimeError):
    """OTA 包被拒绝、分区不完整或当前槽损坏。"""


class PowerLoss(RuntimeError):
    """在指定持久化阶段模拟掉电。"""

    def __init__(self, stage: str) -> None:
        super().__init__(f"power loss at {stage}")
        self.stage = stage


def version_tuple(version: str) -> tuple[int, ...]:
    try:
        parts = tuple(int(x) for x in version.split("."))
    except (AttributeError, ValueError) as exc:
        raise OtaError(f"bad version string {version!r}") from exc
    if not parts or any(p < 0 for p in parts):
        raise OtaError(f"bad version string {version!r}")
    return parts


# --------------------------------------------------------------------------- 校准
@dataclass(frozen=True)
class CalibrationRecord:
    """带 schema、版本、温度参考与 CRC 的 ECU 校准记录。"""

    cal_version: int = 3
    schema_version: int = 1
    temp_ref_c: float = 25.0
    range_scale: float = 1.0
    range_bias_m: float = 0.0
    phase_slope_deg_per_c: float = 0.06
    channels: int = 8
    gain_corr: tuple[float, ...] = (1.0,) * 8

    def validate(self) -> None:
        if self.schema_version != 1:
            raise CalibrationError(f"unsupported schema {self.schema_version}")
        if self.cal_version <= 0 or self.channels != 8:
            raise CalibrationError("bad calibration version or channel count")
        if len(self.gain_corr) != self.channels:
            raise CalibrationError("gain_corr length mismatch")
        values = (self.temp_ref_c, self.range_scale, self.range_bias_m,
                  self.phase_slope_deg_per_c, *self.gain_corr[:1])
        if not all(math.isfinite(float(v)) for v in values):
            raise CalibrationError("non-finite calibration value")
        if not (0.95 <= self.range_scale <= 1.05) or abs(self.range_bias_m) > 2.0:
            raise CalibrationError("calibration coefficient out of range")

    def temperature_compensation(self, temp_c: float) -> float:
        """返回当前温度相对参考温度的相位补偿量（度）。"""
        return self.phase_slope_deg_per_c * (temp_c - self.temp_ref_c)

    def to_bytes(self) -> bytes:
        self.validate()
        payload = json.dumps(
            {
                "cal_version": self.cal_version,
                "temp_ref_c": self.temp_ref_c,
                "range_scale": self.range_scale,
                "range_bias_m": self.range_bias_m,
                "phase_slope_deg_per_c": self.phase_slope_deg_per_c,
                "channels": self.channels,
                "gain_corr": list(self.gain_corr),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        body = b"RCAL" + struct.pack("<H", self.schema_version) + payload
        return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)

    @classmethod
    def from_bytes(cls, blob: bytes) -> "CalibrationRecord":
        if len(blob) < 14 or blob[:4] != b"RCAL":
            raise CalibrationError("bad calibration magic or length")
        body, crc = blob[:-4], struct.unpack("<I", blob[-4:])[0]
        if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
            raise CalibrationError("crc mismatch")
        schema = struct.unpack("<H", body[4:6])[0]
        if schema != 1:
            raise CalibrationError(f"unsupported schema {schema}")
        try:
            data = json.loads(body[6:].decode("utf-8"))
            data["gain_corr"] = tuple(float(x) for x in data["gain_corr"])
            rec = cls(schema_version=schema, **data)
        except (KeyError, TypeError, ValueError, UnicodeDecodeError) as exc:
            raise CalibrationError(f"malformed payload: {exc}") from exc
        rec.validate()
        return rec


def factory_calibration() -> CalibrationRecord:
    return CalibrationRecord(cal_version=3, temp_ref_c=25.0, phase_slope_deg_per_c=0.06)


class CalibrationStore:
    """A/B 校准 bank：写入非活动 bank，读时校验 magic/schema/CRC，坏 bank 自动回退。"""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else None
        self.banks: dict[str, bytes | None] = {"A": None, "B": None}
        self.active = "A"
        self.events: list[str] = []
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            self._reload_files()

    def _reload_files(self) -> None:
        for bank in ("A", "B"):
            p = self.root / f"cal_{bank}.bin"
            self.banks[bank] = p.read_bytes() if p.exists() else None
        meta = self.root / "cal_meta.json"
        if meta.exists():
            try:
                self.active = json.loads(meta.read_text(encoding="utf-8")).get("active", "A")
            except (json.JSONDecodeError, OSError):
                self.active = "A"

    def _save_meta(self) -> None:
        if self.root is None:
            return
        tmp = self.root / "cal_meta.json.tmp"
        tmp.write_text(json.dumps({"active": self.active}, sort_keys=True), encoding="utf-8")
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, self.root / "cal_meta.json")
        self._fsync_dir()

    def _fsync_dir(self) -> None:
        if self.root is None:
            return
        fd = os.open(self.root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def write(self, record: CalibrationRecord, target: str | None = None) -> str:
        blob = record.to_bytes()
        if target is None:
            if self.banks["A"] is None and self.banks["B"] is None:
                target = "A"
            else:
                target = "B" if self.active == "A" else "A"
        if target not in ("A", "B"):
            raise CalibrationError(f"bad bank {target!r}")
        if self.root is not None:
            tmp = self.root / f"cal_{target}.tmp"
            with tmp.open("wb") as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.root / f"cal_{target}.bin")
            self._fsync_dir()
        self.banks[target] = blob
        old = self.active
        self.active = target
        self._save_meta()
        self.events.append(f"write bank {target} v{record.cal_version} (active {old}->{target})")
        return target

    def corrupt(self, bank: str | None = None) -> None:
        bank = bank or self.active
        blob = self.banks.get(bank)
        if blob is None:
            raise CalibrationError(f"bank {bank} is empty")
        data = bytearray(blob)
        data[len(data) // 2] ^= 0xFF
        self.banks[bank] = bytes(data)

    def read(self) -> tuple[CalibrationRecord, str]:
        order = [self.active, "B" if self.active == "A" else "A"]
        errors: list[str] = []
        for bank in order:
            blob = self.banks.get(bank)
            if blob is None:
                errors.append(f"{bank}=missing")
                continue
            try:
                rec = CalibrationRecord.from_bytes(blob)
            except CalibrationError as exc:
                errors.append(f"{bank}={exc}")
                continue
            if bank != self.active:
                self.events.append(f"fallback {self.active}->{bank}")
                self.active = bank
                self._save_meta()
            return rec, bank
        raise CalibrationError("no valid calibration (" + ", ".join(errors) + ")")


# --------------------------------------------------------------------------- DTC
TF, TFTOC, PDTC, CDTC = 0x01, 0x02, 0x04, 0x08
TNCSLC, TFSLC, TNCTOC, WIR = 0x10, 0x20, 0x40, 0x80


@dataclass(frozen=True)
class FaultDef:
    name: str
    code: str
    critical: bool
    debounce: int
    heal: int
    confirm_cycles: int = 1
    warn: bool = True


FAULT_DEFS: dict[str, FaultDef] = {
    "CAL_INVALID": FaultDef("CAL_INVALID", "U0301", True, 1, 1),
    "ADC_BIST": FaultDef("ADC_BIST", "C1002", True, 1, 1),
    "RF_BIST": FaultDef("RF_BIST", "C1003", True, 1, 1),
    "RF_PLL_UNLOCK": FaultDef("RF_PLL_UNLOCK", "C1004", True, 3, 3),
    "OVERTEMP": FaultDef("OVERTEMP", "C1005", False, 3, 2, warn=True),
    "CHANNEL_GAIN_DROP": FaultDef("CHANNEL_GAIN_DROP", "C1006", True, 3, 3),
}


@dataclass
class FaultRecord:
    definition: FaultDef
    status: int = TNCSLC | TNCTOC
    debounce: int = 0
    heal_count: int = 0
    fault_active: bool = False
    pending_cycles: int = 0
    occurrences: int = 0
    freeze_frame: dict[str, Any] | None = None
    cycle_failed: bool = False
    counted_this_cycle: bool = False


@dataclass(frozen=True)
class DtcEntry:
    name: str
    code: str
    status: int
    active: bool

    def format(self) -> str:
        bits = [n for b, n in ((TF, "TF"), (TFTOC, "TFTOC"), (PDTC, "PDTC"),
                               (CDTC, "CDTC"), (TNCSLC, "TNCSLC"), (TFSLC, "TFSLC"),
                               (TNCTOC, "TNCTOC"), (WIR, "WIR")) if self.status & b]
        return (f"{self.code}({self.name}) status=0x{self.status:02X}"
                f"[{','.join(bits) if bits else '-'}] active={self.active}")


class FaultManager:
    """简化 DEM：样本去抖、操作循环确认、DTC 状态字节、读取/清除与安全状态联动。"""

    def __init__(self) -> None:
        self.records = {name: FaultRecord(d) for name, d in FAULT_DEFS.items()}
        self.safety = "NORMAL"
        self.events: list[str] = []

    def start_operation_cycle(self) -> None:
        for rec in self.records.values():
            rec.status &= ~TFTOC
            rec.status |= TNCTOC
            rec.cycle_failed = False
            rec.counted_this_cycle = False
        self.events.append("operation cycle start")
        self._update_safety()

    def sample(self, name: str, failed: bool, context: dict[str, Any] | None = None) -> None:
        rec = self.records[name]
        d = rec.definition
        if failed:
            rec.heal_count = 0
            rec.debounce = min(d.debounce, rec.debounce + 1)
            if rec.debounce >= d.debounce:
                if not rec.fault_active:
                    rec.fault_active = True
                    rec.occurrences += 1
                    if rec.freeze_frame is None:
                        rec.freeze_frame = dict(context or {})
                    self.events.append(f"{name} debounced ON occ={rec.occurrences}")
                rec.status |= TF | TFTOC | TFSLC
                rec.cycle_failed = True
        else:
            rec.debounce = 0
            if rec.fault_active:
                rec.heal_count = min(d.heal, rec.heal_count + 1)
                if rec.heal_count >= d.heal:
                    rec.fault_active = False
                    rec.heal_count = 0
                    rec.status &= ~TF
                    self.events.append(f"{name} debounced OFF")
        self._update_safety()

    def finish_cycle(self) -> None:
        for rec in self.records.values():
            d = rec.definition
            rec.status &= ~(TNCTOC | TNCSLC)
            if rec.cycle_failed:
                rec.status |= TFTOC | TFSLC | PDTC
                if not rec.counted_this_cycle:
                    rec.pending_cycles += 1
                    rec.counted_this_cycle = True
                if rec.pending_cycles >= d.confirm_cycles:
                    rec.status |= CDTC
            else:
                rec.pending_cycles = 0
                rec.status &= ~PDTC
            if d.warn and (rec.status & (TF | PDTC | CDTC)):
                rec.status |= WIR
            else:
                rec.status &= ~WIR
        self._update_safety()

    def raise_fault(self, name: str, context: dict[str, Any] | None = None) -> None:
        """启动期硬失败：直接确认 DTC；实时故障仍由 fault_active 保持隔离。"""
        rec = self.records[name]
        d = rec.definition
        rec.debounce = d.debounce
        rec.fault_active = True
        rec.occurrences += 1
        rec.freeze_frame = dict(context or {})
        rec.cycle_failed = True
        rec.counted_this_cycle = True
        rec.pending_cycles = max(rec.pending_cycles, d.confirm_cycles)
        rec.status = TF | TFTOC | PDTC | CDTC | TFSLC | (WIR if d.warn else 0)
        self.events.append(f"{name} forced DTC {d.code}")
        self._update_safety()

    def _update_safety(self) -> None:
        critical = any(r.definition.critical and (r.fault_active or (r.status & CDTC))
                       for r in self.records.values())
        degraded = any((not r.definition.critical) and
                       (r.fault_active or (r.status & (PDTC | CDTC | WIR)))
                       for r in self.records.values())
        self.safety = "SAFE_STATE" if critical else ("DEGRADED" if degraded else "NORMAL")

    def read_dtcs(self, mask: int = CDTC) -> list[DtcEntry]:
        return [
            DtcEntry(r.definition.name, r.definition.code, r.status, r.fault_active)
            for r in self.records.values() if r.status & mask
        ]

    def clear_dtcs(self) -> bytes:
        for rec in self.records.values():
            rec.status = TNCSLC | TNCTOC
            rec.pending_cycles = 0
            rec.occurrences = 0
            rec.freeze_frame = None
            rec.cycle_failed = False
            rec.counted_this_cycle = False
            # 有意不清 fault_active/debounce：物理故障仍在时安全隔离必须保持。
        self.events.append("UDS 0x14 clearDTC")
        self._update_safety()
        return bytes([0x54])


# --------------------------------------------------------------------------- POST/BIST
@dataclass
class FaultConfig:
    ambient_temp_c: float = 25.0
    adc_stuck: bool = False
    rf_pll_unlock: bool = False


@dataclass
class BistResult:
    name: str
    passed: bool
    detail: str
    ticks: int
    fault: str | None = None


@dataclass
class BistReport:
    results: list[BistResult]
    passed: bool
    first_fail: BistResult | None
    watchdog_feeds: int


class _Watchdog:
    def __init__(self, timeout: int = 8, feed_interval: int = 4) -> None:
        self.timeout = timeout
        self.feed_interval = feed_interval
        self.elapsed = 0
        self.feeds = 0
        self.expired = False

    def advance(self, ticks: int) -> None:
        for _ in range(ticks):
            if self.expired:
                return
            self.elapsed += 1
            if self.elapsed >= self.timeout:
                self.expired = True
            elif self.elapsed >= self.feed_interval:
                self.elapsed = 0
                self.feeds += 1


class PowerOnSelfTest:
    """按依赖顺序跑 memory -> registers -> ADC -> RF；长测试按节奏喂看门狗。"""

    PLAN = (("memory", 2), ("registers", 1), ("adc", 5), ("rf", 6))

    def __init__(self, config: FaultConfig | None = None) -> None:
        self.config = config or FaultConfig()

    def _memory(self) -> BistResult:
        mem = [0] * 16
        for i in range(16):
            pattern = (0xA5A5 ^ (i * 0x0101)) & 0xFFFF
            mem[i] = pattern
            if mem[i] != pattern:
                return BistResult("memory", False, f"addr 0x{i:02X} mismatch", 2, "RF_BIST")
        return BistResult("memory", True, "16 words x 4 patterns ok", 2)

    def _registers(self) -> BistResult:
        regs = [0] * 16
        for bit in range(16):
            p = 1 << bit
            regs[4] = p
            if regs[4] != p:
                return BistResult("registers", False, f"bit{bit} stuck", 1, "RF_BIST")
        return BistResult("registers", True, "walking-1 over 16 bits ok", 1)

    def _adc(self) -> BistResult:
        if self.config.adc_stuck:
            return BistResult("adc", False, "stuck code 0x7F0, ramp not monotonic", 5, "ADC_BIST")
        last = -1
        for i in range(101):
            code = round((i / 100.0) * 4095)
            if code < last or abs(code - round(i / 100.0 * 4095)) > 8:
                return BistResult("adc", False, f"ramp error at v={i/100:.2f}", 5, "ADC_BIST")
            last = code
        return BistResult("adc", True, "ramp monotonic, max_err=0 LSB <= 8", 5)

    def _rf(self) -> BistResult:
        if self.config.rf_pll_unlock:
            return BistResult("rf", False, "PLL lock timeout", 6, "RF_BIST")
        return BistResult("rf", True, "pll=locked chirps=24 tx_power=12.5 dBm", 6)

    def run(self) -> BistReport:
        tests = {"memory": self._memory, "registers": self._registers,
                 "adc": self._adc, "rf": self._rf}
        wdt = _Watchdog()
        results: list[BistResult] = []
        for name, ticks in self.PLAN:
            wdt.advance(ticks)
            if wdt.expired:
                res = BistResult(name, False, "watchdog expired during POST", ticks, "RF_BIST")
                results.append(res)
                return BistReport(results, False, res, wdt.feeds)
            res = tests[name]()
            res.ticks = ticks
            results.append(res)
            if not res.passed:
                return BistReport(results, False, res, wdt.feeds)
        return BistReport(results, True, None, wdt.feeds)


# --------------------------------------------------------------------------- ECU 状态机
class EcuState(str, Enum):
    POWER_ON = "POWER_ON"
    CAL_LOAD = "CAL_LOAD"
    POST_BIST = "POST_BIST"
    RUN = "RUN"
    DEGRADED = "DEGRADED"
    SAFE_STATE = "SAFE_STATE"
    SHUTDOWN = "SHUTDOWN"


@dataclass(frozen=True)
class EcuEvent:
    tick_ms: int
    state: str
    message: str


class RadarEcu:
    """从校准加载、POST/BIST 到运行、故障降级/安全状态的顶层状态机。"""

    def __init__(self, workdir: Path | None = None, config: FaultConfig | None = None,
                 calibration: CalibrationRecord | None = None) -> None:
        self.workdir = Path(workdir) if workdir is not None else None
        self.config = config or FaultConfig()
        self.cal_store = CalibrationStore(self.workdir)
        if calibration is not None:
            self.cal_store.write(calibration)
        self.faults = FaultManager()
        self.state = EcuState.POWER_ON
        self.tick_ms = 0
        self.events: list[EcuEvent] = []
        self.calibration: CalibrationRecord | None = None
        self.bist_report: BistReport | None = None
        self.radar_available = False
        self.frames_emitted = 0
        self._log("reset; entering power-on sequence")

    def _log(self, message: str) -> None:
        self.events.append(EcuEvent(self.tick_ms, self.state.value, message))

    def _transition(self, state: EcuState, message: str) -> None:
        old = self.state
        self.state = state
        self._log(f"{old.value}->{state.value} | {message}")

    def start(self) -> bool:
        self._transition(EcuState.CAL_LOAD, "read calibration A/B banks")
        try:
            rec, bank = self.cal_store.read()
        except CalibrationError as exc:
            self.faults.raise_fault("CAL_INVALID", {"stage": "CAL_LOAD", "reason": str(exc)})
            self._transition(EcuState.SAFE_STATE, f"calibration invalid: {exc}")
            return False
        self.calibration = rec
        phase = rec.temperature_compensation(self.config.ambient_temp_c)
        self._log(f"cal v{rec.cal_version} loaded from bank {bank}; temp_ref={rec.temp_ref_c:.0f}C")
        self._transition(
            EcuState.POST_BIST,
            f"POST/BIST start; temp={self.config.ambient_temp_c:.0f}C phase_comp={phase:+.2f}deg",
        )
        self.bist_report = PowerOnSelfTest(self.config).run()
        for res in self.bist_report.results:
            self._log(f"BIST {res.name}: {'PASS' if res.passed else 'FAIL'} | {res.detail}")
        if not self.bist_report.passed:
            fail = self.bist_report.first_fail
            assert fail is not None
            self.faults.raise_fault(fail.fault or "RF_BIST",
                                    {"stage": "POST_BIST", "test": fail.name, "detail": fail.detail})
            self._transition(EcuState.SAFE_STATE, f"BIST failed at {fail.name}; RF TX disabled")
            return False
        self.faults.start_operation_cycle()
        self.radar_available = True
        self._transition(EcuState.RUN, f"wdt_feeds={self.bist_report.watchdog_feeds}; radar available")
        return True

    def run_operation(self, frames: int = 6, temp_c: float = 25.0,
                      channel_fault_at: int | None = None,
                      overtemp_at: int | None = None) -> dict[str, Any]:
        if self.state not in (EcuState.RUN, EcuState.DEGRADED) or self.calibration is None:
            raise RuntimeError(f"ECU not operational: {self.state.value}")
        phase = self.calibration.temperature_compensation(temp_c)
        self._log(f"run frames={frames} temp={temp_c:.0f}C phase_comp={phase:+.2f}deg")
        for frame in range(frames):
            self.tick_ms += 20
            if overtemp_at is not None:
                self.faults.sample("OVERTEMP", frame >= overtemp_at,
                                   {"frame": frame, "temp_c": temp_c})
            if channel_fault_at is not None:
                self.faults.sample("CHANNEL_GAIN_DROP", frame >= channel_fault_at,
                                   {"frame": frame, "temp_c": temp_c, "channel": 3})
            if self.faults.safety == "SAFE_STATE":
                self.radar_available = False
                if self.state != EcuState.SAFE_STATE:
                    self._transition(EcuState.SAFE_STATE,
                                     f"frame {frame}: critical fault; stop TX and output invalid")
                break
            if self.faults.safety == "DEGRADED" and self.state != EcuState.DEGRADED:
                self._transition(EcuState.DEGRADED, f"frame {frame}: degraded output (flag=1)")
            self.frames_emitted += 1
            self._log(f"frame {frame}: temp={temp_c:.0f}C points=8 state={self.state.value}")
        self.faults.finish_cycle()
        if self.faults.safety == "SAFE_STATE" and self.state != EcuState.SAFE_STATE:
            self.radar_available = False
            self._transition(EcuState.SAFE_STATE, "confirmed critical DTC; output invalid")
        elif self.faults.safety == "DEGRADED" and self.state != EcuState.DEGRADED:
            self._transition(EcuState.DEGRADED, "confirmed non-critical DTC; degraded output")
        return {"state": self.state.value, "safety": self.faults.safety,
                "frames_emitted": self.frames_emitted}

    def read_dtcs(self, mask: int = CDTC) -> list[DtcEntry]:
        return self.faults.read_dtcs(mask)

    def clear_dtcs(self) -> bytes:
        return self.faults.clear_dtcs()

    def stop(self) -> None:
        if self.state != EcuState.SAFE_STATE:
            self._transition(EcuState.SHUTDOWN, "key-off / power down")


# --------------------------------------------------------------------------- OTA
def make_package(version: str, image: bytes, key: bytes = DEMO_KEY) -> bytes:
    version_tuple(version)
    if not image:
        raise OtaError("empty image")
    body = version.encode("ascii") + b"\x00" + image
    tag = hmac.new(key, body, hashlib.sha256).digest()
    return struct.pack(">I", len(body)) + body + tag


def verify_package(pkg: bytes, key: bytes = DEMO_KEY) -> tuple[str, bytes]:
    if len(pkg) < 4 + 1 + 32:
        raise OtaError("package too short")
    (body_len,) = struct.unpack(">I", pkg[:4])
    if body_len > OTA_MAX_IMAGE + 64 or len(pkg) != 4 + body_len + 32:
        raise OtaError("package length mismatch")
    body, tag = pkg[4:4 + body_len], pkg[4 + body_len:]
    expect = hmac.new(key, body, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expect):
        raise OtaError("signature verification failed")
    if b"\x00" not in body:
        raise OtaError("package header malformed")
    ver_b, image = body.split(b"\x00", 1)
    try:
        version = ver_b.decode("ascii")
    except UnicodeDecodeError as exc:
        raise OtaError("version not ASCII") from exc
    version_tuple(version)
    if not image:
        raise OtaError("empty image")
    return version, image


class OtaManager:
    """A/B OTA：先验签、再写非活动槽、回读校验、最后原子提交 pending；启动失败可回滚。"""

    def __init__(self, workdir: Path, initial_version: str = "1.0.0",
                 max_attempts: int = 3, key: bytes = DEMO_KEY) -> None:
        self.dir = Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / "ota_meta.json"
        self.key = key
        self.trace: list[str] = []
        if self.meta_path.exists():
            self._reload()
        else:
            image = b"RADAR-APP " + initial_version.encode("ascii") + bytes(32)
            slot = self.dir / "slot_A.bin"
            with slot.open("wb") as f:
                f.write(image)
                f.flush()
                os.fsync(f.fileno())
            self._fsync_dir()
            self.meta = {
                "active": "A",
                "slots": {"A": self._slot_info(initial_version, image), "B": None},
                "pending": None,
                "boot_attempts": 0,
                "max_boot_attempts": max_attempts,
            }
            self._persist(self.meta)

    @staticmethod
    def _slot_info(version: str, data: bytes) -> dict[str, Any]:
        return {
            "version": version,
            "size": len(data),
            "crc32": zlib.crc32(data) & 0xFFFFFFFF,
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    def _fsync_dir(self) -> None:
        fd = os.open(self.dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _reload(self) -> None:
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

    def _persist(self, meta: dict[str, Any]) -> None:
        tmp = self.dir / "ota_meta.json.tmp"
        data = json.dumps(meta, indent=2, sort_keys=True).encode("utf-8")
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.meta_path)
        self._fsync_dir()
        self.meta = meta

    def slot_path(self, slot: str) -> Path:
        return self.dir / f"slot_{slot}.bin"

    def describe(self) -> str:
        active = self.meta["active"]
        slots = self.meta["slots"]
        other = "B" if active == "A" else "A"
        other_desc = f"{other}={slots[other]['version']}" if slots[other] else f"{other}=empty"
        pend = self.meta["pending"]
        pend_desc = (f"pending={pend['slot']}({pend['version']}),"
                     f"attempts={self.meta['boot_attempts']}/{self.meta['max_boot_attempts']}"
                     if pend else "pending=None")
        return f"active={active}({slots[active]['version']}) {other_desc} {pend_desc}"

    def download(self, pkg: bytes, crash_stage: str | None = None) -> dict[str, Any]:
        self._reload()
        self.trace = []
        if self.meta["pending"] is not None:
            raise OtaError("update already pending")
        try:
            version, image = verify_package(pkg, self.key)
        except OtaError:
            self.trace.append("verify signature: FAILED (no erase, no write)")
            raise
        self.trace.append("verify signature ok")
        current = self.meta["slots"][self.meta["active"]]["version"]
        if version_tuple(version) <= version_tuple(current):
            raise OtaError(f"anti-downgrade: {version} <= active {current}")
        if len(image) > OTA_MAX_IMAGE:
            raise OtaError(f"image {len(image)}B > slot capacity {OTA_MAX_IMAGE}B")
        target = "B" if self.meta["active"] == "A" else "A"
        tmp = self.dir / f"slot_{target}.tmp"
        if tmp.exists():
            tmp.unlink()
        self.trace.append(f"0x34 requestDownload size={len(image)} max_chunk={OTA_CHUNK}")
        self.trace.append(f"0x31 eraseRoutine slot={target}")
        with tmp.open("wb") as f:
            chunks = [image[i:i + OTA_CHUNK] for i in range(0, len(image), OTA_CHUNK)]
            for idx, chunk in enumerate(chunks, 1):
                f.write(chunk)
                f.flush()
                self.trace.append(f"0x36 transferData chunk{idx}({len(chunk)}B)")
                if crash_stage == "mid_download" and idx == 1:
                    raise PowerLoss("mid_download")
            os.fsync(f.fileno())
        os.replace(tmp, self.slot_path(target))
        self._fsync_dir()
        if crash_stage == "after_slot_write":
            raise PowerLoss("after_slot_write")
        stored = self.slot_path(target).read_bytes()
        if stored != image:
            raise OtaError("readback mismatch")
        crc = zlib.crc32(stored) & 0xFFFFFFFF
        sha = hashlib.sha256(stored).hexdigest()
        self.trace.append(f"0x31 checkMemory crc32=0x{crc:08X}")
        meta = json.loads(json.dumps(self.meta))
        meta["slots"][target] = self._slot_info(version, stored)
        meta["pending"] = {"slot": target, "version": version}
        meta["boot_attempts"] = 0
        self._persist(meta)
        self.trace.append(f"commit pending slot={target} version={version}")
        if crash_stage == "after_pending_commit":
            raise PowerLoss("after_pending_commit")
        return {"target": target, "version": version, "size": len(stored),
                "crc32": crc, "sha256": sha[:16]}

    def _rollback(self, reason: str) -> dict[str, Any]:
        pending = self.meta["pending"]
        bad_slot = pending["slot"] if pending else None
        self.meta["pending"] = None
        self.meta["boot_attempts"] = 0
        if bad_slot:
            self.meta["slots"][bad_slot] = None
        self._persist(self.meta)
        if bad_slot:
            bad_file = self.slot_path(bad_slot)
            if bad_file.exists():
                bad_file.unlink()
                self._fsync_dir()
        self.trace.append(f"rollback: {reason}")
        return {"result": "rollback", "active": self.meta["active"], "reason": reason}

    def boot(self, healthy: bool = True, crash_stage: str | None = None) -> dict[str, Any]:
        self._reload()
        meta = self.meta
        pending = meta["pending"]
        if pending is not None:
            slot = pending["slot"]
            info = meta["slots"].get(slot)
            max_attempts = meta["max_boot_attempts"]
            if meta["boot_attempts"] >= max_attempts:
                return self._rollback(f"trial attempts exhausted ({meta['boot_attempts']}/{max_attempts})")
            meta["boot_attempts"] += 1
            self._persist(meta)
            if crash_stage == "during_trial_boot":
                raise PowerLoss("during_trial_boot")
            path = self.slot_path(slot)
            data = path.read_bytes() if path.exists() else b""
            ok = (info is not None and len(data) == info["size"]
                  and (zlib.crc32(data) & 0xFFFFFFFF) == info["crc32"]
                  and hashlib.sha256(data).hexdigest() == info["sha256"])
            if not ok:
                return self._rollback("staged image integrity mismatch")
            if healthy:
                meta["active"] = slot
                meta["pending"] = None
                meta["boot_attempts"] = 0
                self._persist(meta)
                self.trace.append(f"confirmed slot={slot} version={info['version']}")
                return {"result": "confirmed", "active": slot, "version": info["version"]}
            return {"result": "trial_failed", "slot": slot, "version": pending["version"],
                    "attempt": meta["boot_attempts"], "max": max_attempts}
        active = meta["active"]
        info = meta["slots"][active]
        path = self.slot_path(active)
        data = path.read_bytes() if path.exists() else b""
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise OtaError("active slot corrupt and no pending slot")
        return {"result": "boot_active", "active": active, "version": info["version"]}


# --------------------------------------------------------------------------- CLI 场景
def _print_ecu(ecu: RadarEcu) -> None:
    for e in ecu.events:
        print(f"{e.tick_ms:4d} ms [{e.state:<10}] {e.message}")


def scenario_normal_boot() -> None:
    print("== 场景 1：正常启动（校准 A/B -> POST/BIST -> RUN）==")
    ecu = RadarEcu(config=FaultConfig(ambient_temp_c=25.0), calibration=factory_calibration())
    ok = ecu.start()
    if ok:
        ecu.run_operation(frames=2, temp_c=45.0)
        ecu.stop()
    _print_ecu(ecu)
    print(f"final: state={ecu.state.value} available={ecu.radar_available} "
          f"frames={ecu.frames_emitted} dtcs={[d.code for d in ecu.read_dtcs()]}")


def scenario_calibration_fault() -> None:
    print("== 场景 2：校准缺失 / 活动 bank 损坏回退 ==")
    missing = RadarEcu()
    missing.start()
    print("missing:", missing.state.value, [d.code for d in missing.read_dtcs()])
    for e in missing.events[-2:]:
        print(f"  {e.tick_ms:4d} ms [{e.state:<10}] {e.message}")
    fallback = RadarEcu()
    fallback.cal_store.write(CalibrationRecord(cal_version=3))
    fallback.cal_store.write(CalibrationRecord(cal_version=4))
    fallback.cal_store.corrupt("B")
    ok = fallback.start()
    print("corrupt-active:", "RUN" if ok else "SAFE_STATE",
          "bank_events=", [x for x in fallback.cal_store.events if "fallback" in x])
    for e in fallback.events[:4]:
        print(f"  {e.tick_ms:4d} ms [{e.state:<10}] {e.message}")


def scenario_bist_fault() -> None:
    print("== 场景 3：ADC / RF BIST 失败 -> SAFE_STATE + DTC ==")
    for title, cfg, code in (
        ("adc-stuck", FaultConfig(adc_stuck=True), "C1002"),
        ("rf-pll", FaultConfig(rf_pll_unlock=True), "C1003"),
    ):
        ecu = RadarEcu(config=cfg, calibration=factory_calibration())
        ecu.start()
        dtcs = ecu.read_dtcs()
        print(f"{title}: state={ecu.state.value} available={ecu.radar_available} "
              f"dtc={[d.code for d in dtcs]} expected={code}")
        for e in ecu.events[-4:]:
            print(f"  {e.tick_ms:4d} ms [{e.state:<10}] {e.message}")


def scenario_runtime_fault() -> None:
    print("== 场景 4：运行中温度/通道故障去抖 -> DTC -> 安全状态 ==")
    warm = RadarEcu(config=FaultConfig(ambient_temp_c=25.0), calibration=factory_calibration())
    warm.start()
    out = warm.run_operation(frames=6, temp_c=105.0, overtemp_at=1)
    print("overtemp:", out, "dtc=", [d.format() for d in warm.read_dtcs()])
    print("freeze_frame(before clear):", warm.faults.records["OVERTEMP"].freeze_frame)
    print("clear 0x14 ->", warm.clear_dtcs().hex(), "safety_after_clear=", warm.faults.safety,
          "live_active=", warm.faults.records["OVERTEMP"].fault_active,
          "freeze_frame_after_clear=", warm.faults.records["OVERTEMP"].freeze_frame)
    chan = RadarEcu(config=FaultConfig(ambient_temp_c=25.0), calibration=factory_calibration())
    chan.start()
    out2 = chan.run_operation(frames=6, temp_c=65.0, channel_fault_at=2)
    print("channel:", out2, "dtc=", [d.format() for d in chan.read_dtcs()])
    for e in chan.events[-4:]:
        print(f"  {e.tick_ms:4d} ms [{e.state:<10}] {e.message}")


def scenario_ota_success() -> None:
    print("== 场景 5：OTA 正常升级 A(1.0.0) -> B(1.1.0) ==")
    with tempfile.TemporaryDirectory() as td:
        m = OtaManager(Path(td))
        pkg = make_package("1.1.0", b"RADAR-FW-1.1.0:" + bytes(range(24)))
        print("init    :", m.describe())
        info = m.download(pkg)
        print("download:", info)
        print("trace   :", " -> ".join(m.trace))
        print("pre-boot:", m.describe())
        print("trial   :", m.boot(healthy=True))
        print("final   :", m.describe())


def scenario_ota_bad_signature() -> None:
    print("== 场景 6a：坏签名拒绝，旧版本仍可启动 ==")
    with tempfile.TemporaryDirectory() as td:
        m = OtaManager(Path(td))
        bad = make_package("1.1.0", b"RADAR-FW-1.1.0", key=b"attacker-key")
        try:
            m.download(bad)
        except OtaError as exc:
            print("rejected:", exc)
        print("trace   :", m.trace)
        print("status  :", m.describe())
        print("boot    :", m.boot(healthy=True))


def scenario_ota_power_loss() -> None:
    print("== 场景 6b：下载中掉电与 trial 失败回滚 ==")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        m = OtaManager(d)
        pkg = make_package("1.1.0", b"RADAR-FW-1.1.0:" + bytes(range(24)))
        try:
            m.download(pkg, crash_stage="mid_download")
        except PowerLoss as exc:
            print("power_loss:", exc.stage, "trace_tail=", m.trace[-2:])
        print("tmp_exists=", (d / "slot_B.tmp").exists(), "slot_B_exists=", (d / "slot_B.bin").exists())
        m2 = OtaManager(d)
        print("after_reset:", m2.describe(), "boot=", m2.boot(healthy=True))

        m3 = OtaManager(d)
        m3.download(pkg)
        print("pending :", m3.describe())
        try:
            m3.boot(healthy=True, crash_stage="during_trial_boot")
        except PowerLoss as exc:
            print("power_loss:", exc.stage)
        m4 = OtaManager(d)
        print("after_reset:", m4.describe())
        print("boot1   :", m4.boot(healthy=False))
        print("boot2   :", m4.boot(healthy=False))
        print("boot3   :", m4.boot(healthy=True))
        print("final   :", m4.describe(), "boot=", m4.boot(healthy=True))


SCENARIOS = {
    "normal-boot": scenario_normal_boot,
    "calibration-fault": scenario_calibration_fault,
    "bist-fault": scenario_bist_fault,
    "runtime-fault": scenario_runtime_fault,
    "ota-success": scenario_ota_success,
    "ota-bad-signature": scenario_ota_bad_signature,
    "ota-power-loss": scenario_ota_power_loss,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Practice D radar ECU simulation")
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    args = parser.parse_args()
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    for i, name in enumerate(names):
        if i:
            print()
        SCENARIOS[name]()


if __name__ == "__main__":
    main()
