"""Final Project 参考实现：端到端雷达 ECU 仿真（纯仿真，无硬件依赖）。

把全课主线拼成一条可重复的运行链：
- FMCW 信号链 + Q15 定点回环（复用 practice_a_radar.py / Ch 29）
- 校准 A/B NVM、POST/BIST、故障去抖/DTC、OTA A/B 回滚（复用 practice_d_ecu.py）
- python-can virtual 总线上的 CAN FD / ISO-TP / UDS（复用 practice_b_uds_node.py）
- 20 fps 帧预算与丢帧统计（复用 20_pipeline_timing.py）

用法：
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/final_ecu_sim.py --scenario all
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/final_ecu_sim.py --scenario normal --frames 8
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/final_ecu_sim.py --scenario all --json

注意：OTA 包验签复用练习 D 的 HMAC-SHA256 教学模型，不是量产安全启动方案。
量产应使用 HSM/安全岛中的非对称签名（ECDSA P-256 / Ed25519）与只读信任根。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import struct
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import can
import numpy as np

# ---------------------------------------------------------------- 复用既有章节模块
_CODE_DIR = Path(__file__).resolve().parent


def _load(code_name: str, filename: str) -> Any:
    """按文件路径加载章节脚本；先注册 sys.modules，Python 3.14 dataclass 才能解析。"""
    if code_name in sys.modules:
        return sys.modules[code_name]
    path = _CODE_DIR / filename
    spec = importlib.util.spec_from_file_location(code_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[code_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(code_name, None)
        raise
    return mod


PA = _load("final_practice_a_radar", "practice_a_radar.py")
PD = _load("final_practice_d_ecu", "practice_d_ecu.py")
PB = _load("final_practice_b_uds_node", "practice_b_uds_node.py")
CH20 = _load("final_ch20_pipeline_timing", "20_pipeline_timing.py")

# ---------------------------------------------------------------- 固定参数与映射
DEFAULT_FRAMES = 4
DEFAULT_SEED = 7
DEFAULT_TEMP_C = 25.0
FRAME_PERIOD_MS = 50.0  # 20 fps，与 Ch 20 / practice_a_radar 的 64 chirp x 40 us 一致
OUTPUT_RANGE_ID = 0x210
VIN = b"LSVAM4187C2184321"
Q15_SCALE = 32767.0
SCENARIOS = ("normal", "fault_rf", "ota_ok", "ota_bad_sig", "ota_powerloss", "missing_cal")

# 3 字节 DTC 编码：与 practice_b_uds_node.py 的 C1 xx 编码保持一致。
DTC_BYTES: dict[str, bytes] = {
    "U0301": bytes([0xD0, 0x03, 0x01]),  # CAL_INVALID
    "C1002": bytes([0xC1, 0x00, 0x02]),  # ADC_BIST
    "C1003": bytes([0xC1, 0x00, 0x03]),  # RF_BIST
    "C1004": bytes([0xC1, 0x00, 0x04]),  # RF_PLL_UNLOCK
    "C1005": bytes([0xC1, 0x00, 0x05]),  # OVERTEMP
    "C1006": bytes([0xC1, 0x00, 0x06]),  # CHANNEL_GAIN_DROP
}
DTC_CODE_BY_BYTES = {blob: code for code, blob in DTC_BYTES.items()}


def encode_dtc(code: str) -> bytes:
    return DTC_BYTES.get(code, code.encode("ascii", "replace")[:3].ljust(3, b"\x00"))


def format_version_did(version: str) -> bytes:
    """把 OTA 语义化版本映射成 12 字节 UDS DID：1.1.0 -> RDR-01.01.00。"""
    parts = [int(x) for x in version.split(".")]
    parts += [0] * (3 - len(parts))
    text = f"RDR-{parts[0]:02d}.{parts[1]:02d}.{parts[2]:02d}"
    return text.encode("ascii")[:12].ljust(12, b"\x00")


def version_did_str(version: str) -> str:
    return format_version_did(version).decode("ascii").rstrip("\x00")


# ---------------------------------------------------------------- 信号链 + 定点 + 实时
def q15_roundtrip(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """模拟 Ch 29 的 Q15 量化/反量化，返回重建帧与 SQNR（dB）。"""
    q = np.clip(np.round(frame * Q15_SCALE), -32768, 32767).astype(np.int16)
    recon = q.astype(np.float64) / Q15_SCALE
    sig = float(np.sum(frame * frame))
    err = float(np.sum((frame - recon) ** 2))
    sqnr = 10.0 * math.log10(sig / max(err, 1e-30)) if sig > 0.0 else float("inf")
    return recon, sqnr


@dataclass
class FrameRunStats:
    frames: int
    detections: int
    dropped: int
    max_latency_ms: float
    avg_latency_ms: float
    q15_sqnr_db: float | None
    q15_match: bool | None


class SignalChain:
    """FMCW 帧生成 + 检测 + Q15 回环验证 + 帧预算。"""

    def __init__(self, *, seed: int = DEFAULT_SEED, targets_name: str = "demo") -> None:
        self.seed = seed
        self.targets = PA.scenario_targets(targets_name)
        self.stages, self.proc_us = CH20.compute_stages()
        self.period_us = FRAME_PERIOD_MS * 1000.0
        self.acq_us = float(CH20.ACQ_US)
        self.deadline_slack_us = self.period_us - self.acq_us - self.proc_us

    def run_frame(
        self, index: int
    ) -> tuple[np.ndarray, list[dict[str, Any]], float, bool | None]:
        frame = PA.simulate_frame(self.targets, seed=self.seed + index)
        detections = PA.detect(frame)
        recon, sqnr = q15_roundtrip(frame)
        match: bool | None = None
        if index == 0:
            q_dets = PA.detect(recon)
            match = len(q_dets) == len(detections) and all(
                abs(a["range_m"] - b["range_m"]) < 0.2
                and abs(a["velocity_mps"] - b["velocity_mps"]) < 0.2
                for a, b in zip(detections, q_dets)
            )
        return frame, detections, sqnr, match


def pipeline_stats(
    frames: int,
    *,
    overload_factor: float = 1.0,
    capacity: int = 2,
    policy: str = "drop_oldest",
) -> dict[str, Any]:
    """复用 Ch 20 的离散事件队列模型；overload_factor>1 用于验证丢帧统计。"""
    if frames <= 0:
        return {
            "done": 0,
            "drops": 0,
            "avg_lat_ms": 0.0,
            "max_lat_ms": 0.0,
            "min_lat_ms": 0.0,
            "max_queue": 0,
        }
    _, proc_us = CH20.compute_stages()
    result = CH20.simulate(
        FRAME_PERIOD_MS,
        (proc_us / 1000.0) * overload_factor,
        frames,
        capacity,
        policy,
    )
    result["done"] = int(result["done"])
    result["drops"] = int(result["drops"])
    return result


# ---------------------------------------------------------------- UDS 适配层
@dataclass
class RuntimeContext:
    """ECU/OTA 的可变引用；OTA 重启后替换 ecu/ota 对象，UDS 服务端自动看到新状态。"""

    ecu: Any = None
    ota: Any = None
    vin: bytes = VIN
    temp_c: float = DEFAULT_TEMP_C


class EcuUdsNode(PB.UdsDiagnosticNode):
    """在练习 B 的 ISO-TP/UDS 服务端上，把 DID/DTC/例程接到真实 ECU 状态机。"""

    def __init__(self, ctx: RuntimeContext, **kwargs: Any) -> None:
        self.ctx = ctx
        super().__init__(**kwargs)
        if self.interface == "socketcan":
            # practice_b 的默认 Bus 构造未开启 FD；socketcan 分支显式开启。
            try:
                self.bus.shutdown()
            except Exception:
                pass
            self.bus = can.Bus(interface=self.interface, channel=self.channel, fd=self.fd)
            self.transport = PB.CanFdIsoTpTransport(
                self.bus, self.resp_id, self.req_id, fd=self.fd, timeout=self.timeout
            )

    def _active_version(self) -> str:
        meta = self.ctx.ota.meta
        return str(meta["slots"][meta["active"]]["version"])

    def _svc_read_did(self, req: bytes) -> list[bytes]:
        if len(req) != 3:
            return [PB.neg(0x22, 0x13)]
        did = int.from_bytes(req[1:3], "big")
        if did == 0xF190:
            return [b"\x62" + req[1:3] + self.ctx.vin]
        if did == 0xF195:
            return [b"\x62" + req[1:3] + format_version_did(self._active_version())]
        if did == 0x0100:
            base = bytes(self.dids[0x0100])
            if self.ctx.ecu is not None and not self.ctx.ecu.radar_available:
                base = base[:3] + bytes([0x00])
            return [b"\x62" + req[1:3] + base]
        return super()._svc_read_did(req)

    def _svc_read_dtc(self, req: bytes) -> list[bytes]:
        if len(req) != 3:
            return [PB.neg(0x19, 0x13)]
        sub, mask = req[1], req[2]
        entries = (
            self.ctx.ecu.read_dtcs(mask=mask)
            if (self.ctx.ecu is not None and mask != 0)
            else []
        )
        if sub == 0x02:
            resp = bytearray([0x59, 0x02, 0xFF])
            for entry in entries:
                resp.extend(encode_dtc(entry.code))
                resp.append(entry.status & 0xFF)
            return [bytes(resp)]
        if sub == 0x01:
            count = len(entries)
            return [bytes([0x59, 0x01, 0xFF, 0x01]) + struct.pack(">H", count)]
        return [PB.neg(0x19, 0x12)]

    def _svc_clear_dtc(self, req: bytes) -> list[bytes]:
        if len(req) != 4:
            return [PB.neg(0x14, 0x13)]
        if not self.unlocked:
            return [PB.neg(0x14, 0x33)]
        if req[1:4] != b"\xFF\xFF\xFF":
            return [PB.neg(0x14, 0x31)]
        if self.ctx.ecu is None:
            return [PB.neg(0x14, 0x22)]
        return [self.ctx.ecu.clear_dtcs()]

    def _svc_routine(self, req: bytes) -> list[bytes]:
        if len(req) >= 4:
            sub = req[1]
            rid = int.from_bytes(req[2:4], "big")
            if rid == 0x0201:
                if sub not in (0x01, 0x03):
                    return [PB.neg(0x31, 0x12)]
                if len(req) != 4:
                    return [PB.neg(0x31, 0x13)]
                report = self.ctx.ecu.bist_report if self.ctx.ecu is not None else None
                ok = report is not None and report.passed
                return [bytes([0x71, sub, 0x02, 0x01, 0x00 if ok else 0x01])]
        return super()._svc_routine(req)


# ---------------------------------------------------------------- 场景执行器
def expected_outcome(
    scenario: str,
    *,
    frames: int,
    overtemp_at: int | None = None,
    channel_fault_at: int | None = None,
) -> dict[str, Any]:
    """每个场景的成功判据：状态 / 帧数 / 每帧检测数 / DTC / 活动分区 / 版本 / OTA。"""
    if scenario == "fault_rf":
        return {
            "state": "SAFE_STATE",
            "frames_expected": 0,
            "dets_per_frame": 0,
            "dtcs": ["C1003"],
            "active": "A",
            "version": "1.0.0",
            "ota": "none",
        }
    if scenario == "missing_cal":
        return {
            "state": "SAFE_STATE",
            "frames_expected": 0,
            "dets_per_frame": 0,
            "dtcs": ["U0301"],
            "active": "A",
            "version": "1.0.0",
            "ota": "none",
        }
    exp: dict[str, Any] = {
        "state": "RUN",
        "frames_expected": frames,
        "dets_per_frame": 3,
        "dtcs": [],
        "active": "A",
        "version": "1.0.0",
        "ota": "none",
    }
    if scenario == "ota_ok":
        exp.update(active="B", version="1.1.0", ota="confirmed")
    elif scenario == "ota_bad_sig":
        exp.update(ota="rejected")
    elif scenario == "ota_powerloss":
        exp.update(ota="rollback")
    if channel_fault_at is not None:
        failures = max(0, frames - channel_fault_at)
        emitted = frames if failures < 3 else min(frames, channel_fault_at + 2)
        exp.update(state="SAFE_STATE", frames_expected=emitted, dtcs=["C1006"])
    elif overtemp_at is not None:
        exp.update(state="DEGRADED", frames_expected=frames, dtcs=["C1005"])
    return exp


@dataclass
class ScenarioResult:
    scenario: str
    state: str
    frames: int
    frames_dropped: int
    detections: int
    detections_per_frame: float
    dtcs: list[str]
    active_partition: str
    version: str
    ota_result: str
    uds_version: str
    uds_dtcs: list[str]
    cal_bank: str | None
    cal_version: int | None
    bist_ok: bool
    deadline_slack_us: float
    max_latency_ms: float
    can_tx: int
    q15_sqnr_db: float | None
    q15_match: bool | None
    channel: str
    ota_describe: str
    checks: dict[str, bool]
    passed: bool
    log: list[str] = field(default_factory=list)

    def to_dict(self, *, include_log: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if not include_log:
            data.pop("log", None)
        return data


class RadarEcuSim:
    """可 import 的端到端仿真对象；也可用 `with RadarEcuSim(...) as sim:`。"""

    def __init__(
        self,
        scenario: str = "normal",
        *,
        workdir: Path | str | None = None,
        keep: bool = False,
        frames: int = DEFAULT_FRAMES,
        seed: int = DEFAULT_SEED,
        temp_c: float = DEFAULT_TEMP_C,
        interface: str = "virtual",
        channel: str | None = None,
        verbose: bool = False,
    ) -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; choose from {', '.join(SCENARIOS)}")
        if interface not in ("virtual", "socketcan"):
            raise ValueError(f"unsupported interface {interface!r}")
        if interface == "socketcan" and not channel:
            raise ValueError("--channel is required with --interface socketcan")
        if frames < 0:
            raise ValueError("--frames must be >= 0")
        self.scenario = scenario
        self.frames = frames
        self.seed = seed
        self.temp_c = temp_c
        self.interface = interface
        self.verbose = verbose
        self.channel = channel or f"radar_final_{uuid.uuid4().hex[:10]}"
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self.dir = self._make_workdir(workdir, keep)

        self.ctx = RuntimeContext(
            ota=PD.OtaManager(self.dir, initial_version="1.0.0", max_attempts=3),
            vin=VIN,
            temp_c=temp_c,
        )
        self.ota = self.ctx.ota
        self.ecu: Any = None
        self.signal = SignalChain(seed=seed)

        self.uds_node: EcuUdsNode | None = None
        self.uds_client: Any = None
        self.uds_bus: can.BusABC | None = None
        self.raw_bus: can.BusABC | None = None

        self.logs: list[str] = []
        self.uds_records: list[dict[str, Any]] = []
        self.uds_ok = False
        self.uds_version = ""
        self.uds_dtcs: list[str] | None = None
        self.ota_result = "none"
        self.tick_ms = 0
        self.frames_processed = 0
        self.detections_total = 0
        self.frames_dropped = 0
        self.can_tx = 0
        self.max_latency_ms = 0.0
        self.q15_sqnr_db: float | None = None
        self.q15_match: bool | None = None
        self.boot_ok = False

    # ---------- 生命周期与日志 ----------
    def _make_workdir(self, workdir: Path | str | None, keep: bool) -> Path:
        if workdir is None:
            if keep:
                return Path(tempfile.mkdtemp(prefix=f"radar_final_{self.scenario}_"))
            self._tmpdir = tempfile.TemporaryDirectory(prefix=f"radar_final_{self.scenario}_")
            return Path(self._tmpdir.name)
        base = Path(workdir)
        base.mkdir(parents=True, exist_ok=True)
        if keep:
            return Path(tempfile.mkdtemp(prefix=f"{self.scenario}_", dir=base))
        self._tmpdir = tempfile.TemporaryDirectory(prefix=f"{self.scenario}_", dir=base)
        return Path(self._tmpdir.name)

    def __enter__(self) -> "RadarEcuSim":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.uds_node is not None:
            try:
                self.uds_node.stop()
            finally:
                self.uds_node = None
        if self.raw_bus is not None and self.raw_bus is not self.uds_bus:
            try:
                self.raw_bus.shutdown()
            finally:
                self.raw_bus = None
        if self.uds_bus is not None:
            try:
                self.uds_bus.shutdown()
            finally:
                self.uds_bus = None
        self.uds_client = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def log(self, stage: str, message: str, *, tick_ms: int | None = None) -> None:
        tick = self.tick_ms if tick_ms is None else tick_ms
        line = f"[{tick:05d} ms] {stage:<8} {message}"
        self.logs.append(line)
        if self.verbose:
            print(line, flush=True)

    # ---------- 启动：校准 + POST/BIST ----------
    def boot(self, *, reboot: bool = False) -> bool:
        calibration = None
        config = PD.FaultConfig(ambient_temp_c=self.temp_c)
        if not reboot:
            if self.scenario != "missing_cal":
                calibration = PD.factory_calibration()
            if self.scenario == "fault_rf":
                config = PD.FaultConfig(ambient_temp_c=self.temp_c, rf_pll_unlock=True)
        ecu = PD.RadarEcu(workdir=self.dir, config=config, calibration=calibration)
        ok = ecu.start()
        self.ecu = ecu
        self.ctx.ecu = ecu
        self.boot_ok = ok
        for ev in ecu.events:
            if "->" in ev.message or "cal v" in ev.message:
                self.log("ECU", f"t={ev.tick_ms} state={ev.state} {ev.message}", tick_ms=ev.tick_ms)
        if ecu.calibration is not None:
            phase = ecu.calibration.temperature_compensation(self.temp_c)
            self.log(
                "CAL",
                f"bank={ecu.cal_store.active} v{ecu.calibration.cal_version} "
                f"temp_ref={ecu.calibration.temp_ref_c:.0f}C phase_comp={phase:+.2f}deg",
            )
        else:
            self.log("CAL", "no valid calibration loaded (A=missing, B=missing)")
        if ecu.bist_report is not None:
            parts = " ".join(
                f"{r.name}={'PASS' if r.passed else 'FAIL'}" for r in ecu.bist_report.results
            )
            self.log(
                "BIST",
                f"{parts} wdt_feeds={ecu.bist_report.watchdog_feeds} "
                f"passed={ecu.bist_report.passed}",
            )
        else:
            self.log("BIST", "skipped (calibration load failed)")
        self.log(
            "STATE",
            f"state={ecu.state.value} radar_available={ecu.radar_available} safety={ecu.faults.safety}",
        )
        dtcs = [d.code for d in ecu.read_dtcs()]
        if dtcs:
            self.log("DTC", f"after_boot dtcs={dtcs} safety={ecu.faults.safety}")
        return ok

    # ---------- UDS 通道 ----------
    def start_uds(self) -> None:
        if self.uds_node is not None:
            return
        self.uds_node = EcuUdsNode(
            self.ctx,
            interface=self.interface,
            channel=self.channel,
            fd=True,
            timeout=0.5,
            pending_delay_s=0.02,
            lockout_s=0.1,
        )
        self.uds_node.start()
        bus_kwargs: dict[str, Any] = {"interface": self.interface, "channel": self.channel}
        if self.interface == "socketcan":
            bus_kwargs["fd"] = True
        self.uds_bus = can.Bus(**bus_kwargs)
        self.uds_client = PB.UdsClient(
            PB.CanFdIsoTpTransport(
                self.uds_bus, PB.REQ_ID, PB.RESP_ID, fd=True, timeout=0.5
            )
        )
        if self.interface == "virtual":
            self.raw_bus = can.Bus(interface=self.interface, channel=self.channel)
        else:
            self.raw_bus = self.uds_bus

    def uds(self, req: bytes, *, timeout: float = 0.5) -> Any:
        if self.uds_client is None:
            self.start_uds()
        res = self.uds_client.request(req, timeout=timeout)
        record = {
            "req": req.hex(),
            "final": res.final.hex() if res.final is not None else None,
            "nrc": res.nrc,
            "error": res.error,
            "pending": len(res.pending),
        }
        self.uds_records.append(record)
        if res.final is not None:
            text = res.final.hex(" ").upper()
            if len(text) > 72:
                text = text[:69] + "..."
            extra = f" NRC=0x{res.nrc:02X}" if res.nrc is not None else ""
            self.log("UDS", f"req={req.hex(' ').upper()} -> resp={text}{extra}")
        else:
            self.log("UDS", f"req={req.hex(' ').upper()} -> <{res.error}>")
        return res

    def unlock_security(self) -> bool:
        seed_res = self.uds(b"\x27\x01")
        if not seed_res.ok or seed_res.final is None or len(seed_res.final) < 6:
            return False
        seed = seed_res.final[2:6]
        key_res = self.uds(b"\x27\x02" + PB.toy_key(seed))
        return bool(key_res.ok and key_res.final == b"\x67\x02")

    def finalize_uds(self) -> None:
        """解析最后一次 0x22 F195 与 0x19 02 08 响应，供摘要表核对。"""
        version_resp = None
        dtc_resp = None
        for rec in self.uds_records:
            if rec["req"] == "22f195" and rec["final"] is not None:
                version_resp = bytes.fromhex(rec["final"])
            elif rec["req"] == "190208" and rec["final"] is not None:
                dtc_resp = bytes.fromhex(rec["final"])
        self.uds_ok = False
        if version_resp is not None and len(version_resp) >= 15 and version_resp[:3] == b"\x62\xF1\x95":
            self.uds_version = version_resp[3:15].decode("ascii", "replace").rstrip("\x00")
            self.uds_ok = True
        else:
            self.uds_version = ""
        if dtc_resp is not None and len(dtc_resp) >= 3 and dtc_resp[:3] == b"\x59\x02\xFF":
            codes: list[str] = []
            body = dtc_resp[3:]
            for i in range(0, len(body) - 3, 4):
                blob = body[i : i + 3]
                codes.append(DTC_CODE_BY_BYTES.get(blob, blob.hex().upper()))
            self.uds_dtcs = codes
        else:
            self.uds_dtcs = None

    # ---------- 帧处理 ----------
    def _send_pointcloud_frame(self, index: int, detections: list[dict[str, Any]]) -> None:
        state_code = {"RUN": 0, "DEGRADED": 1, "SAFE_STATE": 2}.get(self.ecu.state.value, 3)
        first = detections[0] if detections else None
        range_cm = int(round(first["range_m"] * 100.0)) if first else 0
        vel_cms = int(round(first["velocity_mps"] * 100.0)) if first else 0
        angle_u8 = int(round(first["angle_deg"] + 128.0)) if first else 0
        data = bytes(
            [
                state_code,
                index & 0xFF,
                len(detections) & 0xFF,
                range_cm & 0xFF,
                (range_cm >> 8) & 0xFF,
                vel_cms & 0xFF,
                (vel_cms >> 8) & 0xFF,
                angle_u8 & 0xFF,
            ]
        )
        if self.raw_bus is not None:
            self.raw_bus.send(
                can.Message(
                    arbitration_id=OUTPUT_RANGE_ID,
                    is_extended_id=False,
                    is_fd=True,
                    data=data,
                )
            )
            self.can_tx += 1
        self.log("CAN", f"id=0x{OUTPUT_RANGE_ID:03X} fd len={len(data)} data={data.hex(' ').upper()}")

    def run_frames(
        self,
        n: int | None = None,
        *,
        temp_c: float | None = None,
        overtemp_at: int | None = None,
        channel_fault_at: int | None = None,
    ) -> FrameRunStats:
        n = self.frames if n is None else n
        temp = self.temp_c if temp_c is None else temp_c
        if self.ecu is None:
            raise RuntimeError("ECU not booted")
        if self.ecu.state not in (PD.EcuState.RUN, PD.EcuState.DEGRADED):
            self.log(
                "FRAME",
                f"skipped n={n} state={self.ecu.state.value} radar_available={self.ecu.radar_available}",
            )
            return FrameRunStats(0, 0, 0, 0.0, 0.0, self.q15_sqnr_db, self.q15_match)

        self.ecu.faults.start_operation_cycle()
        emitted = 0
        det_total = 0
        first_sqnr: float | None = None
        first_match: bool | None = None
        for i in range(n):
            self.ecu.tick_ms += 50
            self.tick_ms += 50
            if overtemp_at is not None:
                self.ecu.faults.sample(
                    "OVERTEMP", i >= overtemp_at, {"frame": i, "temp_c": temp}
                )
            if channel_fault_at is not None:
                self.ecu.faults.sample(
                    "CHANNEL_GAIN_DROP",
                    i >= channel_fault_at,
                    {"frame": i, "temp_c": temp, "channel": 3},
                )
            if self.ecu.faults.safety == "SAFE_STATE":
                self.ecu.radar_available = False
                self.ecu.state = PD.EcuState.SAFE_STATE
                self.log("STATE", f"frame={i} critical fault -> SAFE_STATE; TX disabled")
                break
            if self.ecu.faults.safety == "DEGRADED" and self.ecu.state != PD.EcuState.DEGRADED:
                self.ecu.state = PD.EcuState.DEGRADED
                self.log("STATE", f"frame={i} non-critical fault -> DEGRADED (output flagged)")

            _, dets, sqnr, match = self.signal.run_frame(i)
            if i == 0:
                first_sqnr, first_match = sqnr, match
            self.ecu.frames_emitted += 1
            emitted += 1
            det_total += len(dets)
            self._send_pointcloud_frame(i, dets)
            sample = "; ".join(
                f"{d['range_m']:.2f}m {d['velocity_mps']:+.2f}m/s {d['angle_deg']:+.1f}deg"
                for d in dets
            )
            self.log(
                "FRAME",
                f"idx={i} state={self.ecu.state.value} dets={len(dets)} "
                f"[{sample}] q15_sqnr={sqnr:.2f}dB",
            )

        self.ecu.faults.finish_cycle()
        safety = self.ecu.faults.safety
        if safety == "SAFE_STATE":
            self.ecu.radar_available = False
            self.ecu.state = PD.EcuState.SAFE_STATE
        elif safety == "DEGRADED":
            self.ecu.state = PD.EcuState.DEGRADED
        self.log(
            "DTC",
            f"cycle_end safety={safety} state={self.ecu.state.value} "
            f"dtcs={[d.code for d in self.ecu.read_dtcs()]}",
        )
        stats = pipeline_stats(emitted, capacity=2, policy="drop_oldest")
        self.frames_processed += emitted
        self.detections_total += det_total
        self.frames_dropped += int(stats["drops"])
        self.max_latency_ms = max(self.max_latency_ms, float(stats["max_lat_ms"]))
        self.log(
            "PIPELINE",
            f"frames={emitted} drops={stats['drops']} "
            f"avg_lat_ms={stats['avg_lat_ms']:.2f} max_lat_ms={stats['max_lat_ms']:.2f} "
            f"proc_us={self.signal.proc_us:.1f} slack_us={self.signal.deadline_slack_us:.1f}",
        )
        if self.q15_sqnr_db is None and first_sqnr is not None:
            self.q15_sqnr_db = first_sqnr
            self.q15_match = first_match
        return FrameRunStats(
            emitted,
            det_total,
            int(stats["drops"]),
            float(stats["max_lat_ms"]),
            float(stats["avg_lat_ms"]),
            first_sqnr,
            first_match,
        )

    # ---------- OTA 场景 ----------
    def _sample_package(self, version: str = "1.1.0", *, key: bytes = PD.DEMO_KEY) -> bytes:
        image = (f"RADAR-FW-{version}:").encode("ascii") + bytes(range(24))
        return PD.make_package(version, image, key=key)

    def _log_ota_trace(self) -> None:
        for line in self.ota.trace:
            self.log("OTA", f"trace: {line}")

    def _reload_ota(self) -> None:
        self.ota = PD.OtaManager(self.dir, initial_version="1.0.0", max_attempts=3)
        self.ctx.ota = self.ota

    def _reboot_after_ota(self) -> None:
        self._reload_ota()
        self.log("RESET", "power cycle ECU; OTA metadata reloaded from disk")
        self.boot(reboot=True)

    def ota_ok(self) -> None:
        pkg = self._sample_package("1.1.0")
        self.log("OTA", f"requestDownload version=1.1.0 package={len(pkg)}B target=inactive")
        info = self.ota.download(pkg)
        self.log(
            "OTA",
            f"download target={info['target']} size={info['size']} "
            f"crc32=0x{info['crc32']:08X} sha256={info['sha256']}...",
        )
        self._log_ota_trace()
        boot_res = self.ota.boot(healthy=True)
        self.log("OTA", f"trial boot -> {boot_res}")
        self.ota_result = str(boot_res["result"])
        self._reboot_after_ota()

    def ota_bad_sig(self) -> None:
        bad_pkg = self._sample_package("1.1.0", key=b"attacker-key")
        self.log("OTA", "requestDownload version=1.1.0 signed by untrusted key")
        try:
            self.ota.download(bad_pkg)
            self.ota_result = "accepted_unexpectedly"
        except PD.OtaError as exc:
            self.ota_result = "rejected"
            self.log("OTA", f"download rejected: {exc}")
            self._log_ota_trace()
        boot_res = self.ota.boot(healthy=True)
        self.log("OTA", f"old slot boot -> {boot_res}")
        self._reboot_after_ota()

    def ota_powerloss(self) -> None:
        pkg = self._sample_package("1.1.0")
        self.log("OTA", "phase1: power loss during download")
        try:
            self.ota.download(pkg, crash_stage="mid_download")
        except PD.PowerLoss as exc:
            self.log(
                "OTA",
                f"power loss stage={exc.stage} slot_B.bin={(self.dir / 'slot_B.bin').exists()} "
                f"slot_B.tmp={(self.dir / 'slot_B.tmp').exists()}",
            )
        self._reload_ota()
        boot0 = self.ota.boot(healthy=True)
        self.log("OTA", f"recovered after download power loss -> {boot0}")

        self.log("OTA", "phase2: clean download then power loss during trial boot")
        self.ota.download(pkg)
        try:
            self.ota.boot(healthy=True, crash_stage="during_trial_boot")
        except PD.PowerLoss as exc:
            self.log("OTA", f"power loss stage={exc.stage}")
        self._reload_ota()
        self.log(
            "OTA",
            f"after reset pending={self.ota.meta['pending']} "
            f"attempts={self.ota.meta['boot_attempts']}/{self.ota.meta['max_boot_attempts']}",
        )
        result: dict[str, Any] | None = None
        for _ in range(3):
            result = self.ota.boot(healthy=False)
            self.log("OTA", f"trial boot failed -> {result}")
            if result.get("result") == "rollback":
                break
        if result is not None and result.get("result") == "rollback":
            self.ota_result = "rollback"
        else:
            self.ota_result = "unexpected"
        self._reload_ota()
        boot_old = self.ota.boot(healthy=True)
        self.log("OTA", f"old slot boot after rollback -> {boot_old}")
        self._reboot_after_ota()

    # ---------- 结果汇总 ----------
    def build_result(
        self,
        *,
        frames: int | None = None,
        overtemp_at: int | None = None,
        channel_fault_at: int | None = None,
    ) -> ScenarioResult:
        if self.ecu is None:
            raise RuntimeError("ECU not booted")
        n = self.frames if frames is None else frames
        meta = self.ota.meta
        active = str(meta["active"])
        version = str(meta["slots"][active]["version"])
        ecu_dtcs = [d.code for d in self.ecu.read_dtcs(mask=PD.CDTC)]
        dtcs = self.uds_dtcs if (self.uds_ok and self.uds_dtcs is not None) else ecu_dtcs
        state = self.ecu.state.value
        expected = expected_outcome(
            self.scenario,
            frames=n,
            overtemp_at=overtemp_at,
            channel_fault_at=channel_fault_at,
        )
        expected_dets = expected["frames_expected"] * expected["dets_per_frame"]
        checks = {
            "state": state == expected["state"],
            "frames": self.frames_processed == expected["frames_expected"],
            "detections": self.detections_total == expected_dets,
            "dtcs": sorted(dtcs) == sorted(expected["dtcs"]),
            "active": active == expected["active"],
            "version": version == expected["version"],
            "ota": self.ota_result == expected["ota"],
            "drops": self.frames_dropped == 0,
            "uds_version": self.uds_version == version_did_str(version),
            "cal": (self.ecu.calibration is not None) == (self.scenario != "missing_cal"),
            "bist": (self.ecu.bist_report is not None and self.ecu.bist_report.passed)
            == (self.scenario not in ("fault_rf", "missing_cal")),
        }
        per_frame = (
            self.detections_total / self.frames_processed if self.frames_processed else 0.0
        )
        return ScenarioResult(
            scenario=self.scenario,
            state=state,
            frames=self.frames_processed,
            frames_dropped=self.frames_dropped,
            detections=self.detections_total,
            detections_per_frame=per_frame,
            dtcs=dtcs,
            active_partition=active,
            version=version,
            ota_result=self.ota_result,
            uds_version=self.uds_version,
            uds_dtcs=list(self.uds_dtcs) if self.uds_dtcs is not None else [],
            cal_bank=self.ecu.cal_store.active if self.ecu.calibration is not None else None,
            cal_version=self.ecu.calibration.cal_version
            if self.ecu.calibration is not None
            else None,
            bist_ok=bool(self.ecu.bist_report and self.ecu.bist_report.passed),
            deadline_slack_us=self.signal.deadline_slack_us,
            max_latency_ms=self.max_latency_ms,
            can_tx=self.can_tx,
            q15_sqnr_db=self.q15_sqnr_db,
            q15_match=self.q15_match,
            channel=self.channel,
            ota_describe=self.ota.describe(),
            checks=checks,
            passed=all(checks.values()),
            log=list(self.logs),
        )


# ---------------------------------------------------------------- 场景编排
def execute_scenario(
    sim: RadarEcuSim,
    *,
    frames: int | None = None,
    overtemp_at: int | None = None,
    channel_fault_at: int | None = None,
) -> ScenarioResult:
    """按场景跑完整链路：启动 -> UDS -> 帧处理 -> OTA（如适用）-> 最终诊断 -> 摘要。"""
    n = sim.frames if frames is None else frames
    sim.log(
        "BOOT",
        f"scenario={sim.scenario} channel={sim.channel} interface={sim.interface} "
        f"workdir={sim.dir}",
    )
    sim.boot()
    sim.start_uds()
    # 所有场景都先做一次诊断查询，安全状态下 UDS 也必须可用。
    sim.uds(b"\x22\xF1\x95")
    sim.uds(b"\x19\x02\x08")

    if sim.scenario == "normal":
        sim.uds(b"\x22\xF1\x90")  # 20 B VIN -> ISO-TP FF + CF
        sim.uds(b"\x10\x03")
        if sim.unlock_security():
            sim.uds(b"\x14\xFF\xFF\xFF")
        sim.uds(b"\x31\x01\x02\x01")
        sim.uds(b"\x3E\x00")
        sim.run_frames(
            n, overtemp_at=overtemp_at, channel_fault_at=channel_fault_at
        )
    elif sim.scenario in ("fault_rf", "missing_cal"):
        sim.uds(b"\x10\x03")
        sim.uds(b"\x31\x01\x02\x01")
        sim.run_frames(
            n, overtemp_at=overtemp_at, channel_fault_at=channel_fault_at
        )
    elif sim.scenario == "ota_ok":
        sim.ota_ok()
        sim.run_frames(
            n, overtemp_at=overtemp_at, channel_fault_at=channel_fault_at
        )
    elif sim.scenario == "ota_bad_sig":
        sim.ota_bad_sig()
        sim.run_frames(
            n, overtemp_at=overtemp_at, channel_fault_at=channel_fault_at
        )
    elif sim.scenario == "ota_powerloss":
        sim.ota_powerloss()
        sim.run_frames(
            n, overtemp_at=overtemp_at, channel_fault_at=channel_fault_at
        )

    # 最终状态再查一次版本与 DTC，作为摘要与验收证据。
    sim.uds(b"\x22\xF1\x95")
    sim.uds(b"\x19\x02\x08")
    sim.finalize_uds()
    return sim.build_result(
        frames=n, overtemp_at=overtemp_at, channel_fault_at=channel_fault_at
    )


def run_scenario(
    scenario: str,
    *,
    frames: int = DEFAULT_FRAMES,
    seed: int = DEFAULT_SEED,
    temp_c: float = DEFAULT_TEMP_C,
    overtemp_at: int | None = None,
    channel_fault_at: int | None = None,
    workdir: Path | str | None = None,
    keep: bool = False,
    interface: str = "virtual",
    channel: str | None = None,
    verbose: bool = False,
) -> ScenarioResult:
    with RadarEcuSim(
        scenario,
        workdir=workdir,
        keep=keep,
        frames=frames,
        seed=seed,
        temp_c=temp_c,
        interface=interface,
        channel=channel,
        verbose=verbose,
    ) as sim:
        return execute_scenario(
            sim, frames=frames, overtemp_at=overtemp_at, channel_fault_at=channel_fault_at
        )


# ---------------------------------------------------------------- CLI
def _fmt_dtcs(dtcs: list[str]) -> str:
    return ",".join(dtcs) if dtcs else "-"


def print_summary_table(results: list[ScenarioResult]) -> None:
    print("\n==================== FINAL SUMMARY ====================")
    header = (
        f"{'scenario':<13} {'state':<10} {'frames':>6} {'drops':>5} {'dets':>5} "
        f"{'dtcs':<7} {'active':<6} {'version':<7} {'ota':<10} {'uds_version':<12} result"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.scenario:<13} {r.state:<10} {r.frames:>6} {r.frames_dropped:>5} "
            f"{r.detections:>5} {_fmt_dtcs(r.dtcs):<7} {r.active_partition:<6} "
            f"{r.version:<7} {r.ota_result:<10} {r.uds_version:<12} "
            f"{'PASS' if r.passed else 'FAIL'}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Final Project: end-to-end radar ECU simulation (pure Python, virtual CAN)"
    )
    parser.add_argument(
        "--scenario",
        choices=[*SCENARIOS, "all"],
        default="all",
        help="场景名或 all（默认 all）",
    )
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="运行帧数（默认 4）")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="噪声随机种子")
    parser.add_argument("--temp", type=float, default=DEFAULT_TEMP_C, help="环境温度 C")
    parser.add_argument("--workdir", default=None, help="仿真工件父目录（每次在下面建新子目录）")
    parser.add_argument("--keep", action="store_true", help="保留仿真工件目录（不自动清理）")
    parser.add_argument(
        "--interface",
        choices=["virtual", "socketcan"],
        default="virtual",
        help="python-can 接口（默认 virtual；socketcan 需 --channel 且属 guided）",
    )
    parser.add_argument("--channel", default=None, help="CAN 通道名（virtual 可省略；socketcan 必填）")
    parser.add_argument(
        "--overtemp-at",
        type=int,
        default=None,
        help="从第 N 帧起注入 OVERTEMP（仅单场景）",
    )
    parser.add_argument(
        "--channel-fault-at",
        type=int,
        default=None,
        help="从第 N 帧起注入 CHANNEL_GAIN_DROP（仅单场景）",
    )
    parser.add_argument("--json", action="store_true", help="只输出 JSON 摘要（不打印日志）")
    args = parser.parse_args(argv)

    if args.frames < 0:
        parser.error("--frames must be >= 0")
    if args.scenario == "all" and (
        args.overtemp_at is not None or args.channel_fault_at is not None
    ):
        parser.error("--overtemp-at/--channel-fault-at require a single scenario")
    if args.interface == "socketcan" and not args.channel:
        parser.error("--channel is required with --interface socketcan")

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    results: list[ScenarioResult] = []
    for idx, name in enumerate(names):
        channel = args.channel
        if channel and len(names) > 1:
            channel = f"{channel}_{name}"
        if not args.json:
            if idx:
                print()
            print(f"===== SCENARIO {name} =====")
        result = run_scenario(
            name,
            frames=args.frames,
            seed=args.seed,
            temp_c=args.temp,
            overtemp_at=args.overtemp_at,
            channel_fault_at=args.channel_fault_at,
            workdir=args.workdir,
            keep=args.keep,
            interface=args.interface,
            channel=channel,
            verbose=not args.json,
        )
        results.append(result)

    if args.json:
        print(
            json.dumps(
                [r.to_dict(include_log=False) for r in results],
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print_summary_table(results)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
