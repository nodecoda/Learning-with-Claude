#!/usr/bin/env python3
"""Final Project：端到端蓝牙音频设备仿真（BLE 控制 + LE Audio + TWS + OTA + 故障）。"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib.util
import zlib
from dataclasses import dataclass, field
from pathlib import Path

# 复用 Practice C 的真实音频管线指标（IMA ADPCM + 抖动缓冲 + PLC）
_spec = importlib.util.spec_from_file_location("practice_c_audio", Path(__file__).with_name("practice_c_audio.py"))
assert _spec and _spec.loader
_audio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_audio)

OTA_KEY = b"factory-ota-signing-key-demo"


def sign(image: bytes) -> str:
    return hmac.new(OTA_KEY, image, hashlib.sha256).hexdigest()[:16]


def crc32(image: bytes) -> int:
    return zlib.crc32(image) & 0xFFFFFFFF


@dataclass
class OtaManager:
    active: str = "A"
    version: str = "1.0.0"
    slots: dict[str, bytes] = field(default_factory=lambda: {"A": b"FW-1.0.0", "B": b""})
    pending: dict | None = None
    log: list[str] = field(default_factory=list)

    def download(self, image: bytes, version: str) -> None:
        slot = "B" if self.active == "A" else "A"
        self.pending = {"slot": slot, "image": image, "version": version, "crc": crc32(image), "sig": sign(image)}
        self.log.append(f"download slot={slot} version={version} crc={self.pending['crc']:#010x}")

    def verify(self) -> bool:
        if not self.pending:
            return False
        p = self.pending
        return crc32(p["image"]) == p["crc"] and hmac.compare_digest(sign(p["image"]), p["sig"])

    def trial_boot(self, valid: bool = True, power_loss: bool = False) -> bool:
        if not self.pending:
            return False
        if power_loss:
            self.log.append("powerloss during trial -> keep active")
            self.pending = None
            return False
        if not valid or not self.verify():
            self.log.append("trial verify fail -> rollback")
            self.pending = None
            return False
        p = self.pending
        self.slots[p["slot"]] = p["image"]
        self.active = p["slot"]
        self.version = p["version"]
        self.pending = None
        self.log.append(f"trial PASS -> active={self.active} version={self.version}")
        return True


@dataclass
class TwsStream:
    ppm: float = 20.0
    depth: int = 4
    max_depth: int = 4
    underruns: int = 0
    overruns: int = 0
    corrections: int = 0

    def run(self, frames: int = 300_000, compensate: bool = True) -> dict:
        consume = 0.0
        depth = self.depth
        for _ in range(frames):
            depth += 1
            consume += 1.0 + self.ppm * 1e-6
            while consume >= 1.0:
                consume -= 1.0
                if depth > 0:
                    depth -= 1
                else:
                    self.underruns += 1
            if compensate and self.ppm > 0 and depth <= 1:
                depth += 1
                consume -= 1.0
                self.corrections += 1
            if compensate and self.ppm < 0 and depth >= 6:
                depth -= 1
                self.corrections += 1
            self.max_depth = max(self.max_depth, depth)
            if depth > 6:
                self.overruns += 1
                depth = 6
        return {"max_depth": self.max_depth, "underruns": self.underruns, "overruns": self.overruns, "corrections": self.corrections}


@dataclass
class BtAudioDevice:
    rf_ok: bool = True
    mic_ok: bool = True
    flash_ok: bool = True
    state: str = "BOOT"
    battery: int = 86
    connected_to: str | None = None
    codec: str = "LC3"
    frame_ms: int = 10
    bitrate_kbps: int = 96
    mtu: int = 247
    phy: str = "2M"
    interval_ms: float = 15.0
    audio_on: bool = False
    dtcs: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    ota: OtaManager = field(default_factory=OtaManager)

    def emit(self, s: str) -> None:
        self.log.append(s)

    def boot(self) -> bool:
        post = {"memory": True, "flash": self.flash_ok, "rf": self.rf_ok, "mic": self.mic_ok}
        for k, v in post.items():
            self.emit(f"POST {k}={'PASS' if v else 'FAIL'}")
        if not all(post.values()):
            failed = next(k for k, v in post.items() if not v)
            code = {"rf": "C1001", "mic": "C2001", "flash": "C3001"}.get(failed, "C0001")
            self.dtcs.append(code)
            self.state = "SAFE_STATE"
            self.emit(f"SAFE_STATE reason={failed.upper()}_FAIL dtc={code}")
            return False
        self.state = "ADVERTISING"
        self.emit(f"BLE ADV interval=100ms addr=C1B2A3B4C5D6")
        return True

    def connect(self, phone: str = "Phone") -> None:
        if self.state != "ADVERTISING":
            raise RuntimeError(f"connect in {self.state}")
        self.connected_to = phone
        self.state = "CONNECTED"
        self.emit(f"BLE CONNECT phone={phone} mtu={self.mtu} phy={self.phy} interval={self.interval_ms}ms")

    def configure_audio(self, codec: str = "LC3", bitrate_kbps: int = 96, frame_ms: int = 10) -> None:
        if self.state != "CONNECTED":
            raise RuntimeError("configure before connect")
        self.codec, self.bitrate_kbps, self.frame_ms = codec, bitrate_kbps, frame_ms
        self.emit(f"AUDIO CONFIG codec={codec} bitrate={bitrate_kbps}kbps frame={frame_ms}ms")

    def start_audio(self) -> bool:
        if self.state not in ("CONNECTED",):
            raise RuntimeError("start_audio before configure/connect")
        if self.battery <= 10:
            self.emit("AUDIO REFUSED battery<=10%")
            return False
        self.audio_on = True
        self.state = "STREAMING"
        self.emit("AUDIO START tws=master/slave")
        return True

    def stream_audio(self, frames: int = 25, loss: set[int] | None = None) -> dict:
        if not self.audio_on:
            raise RuntimeError("not streaming")
        loss = loss or set()
        metrics = _audio.run_pipeline(drop=loss)
        tws = TwsStream(ppm=20.0).run(frames=300_000, compensate=True)
        self.emit(f"AUDIO STREAM frames={frames} loss={sorted(loss)} fade_snr={metrics['fade_snr']:.2f}dB tws_corr={tws['corrections']}")
        return metrics | {"tws": tws}

    def low_battery(self, pct: int) -> None:
        self.battery = pct
        self.emit(f"BATTERY {pct}%")
        if pct <= 10 and self.audio_on:
            self.audio_on = False
            if self.state == "STREAMING":
                self.state = "CONNECTED"
            self.emit("LOW_BATTERY stop_audio notify")

    def mic_fault(self) -> None:
        self.mic_ok = False
        self.audio_on = False
        self.dtcs.append("C2001")
        if self.state == "STREAMING":
            self.state = "CONNECTED"
        self.emit("FAULT mic_i2s_timeout -> audio degraded (BLE stays up)")

    def rf_fault(self) -> None:
        self.rf_ok = False
        self.audio_on = False
        self.connected_to = None
        self.dtcs.append("C1001")
        self.state = "SAFE_STATE"
        self.emit("FAULT rf_pll_unlock -> SAFE_STATE radio_off")

    def enter_dfu(self) -> None:
        self.audio_on = False
        self.connected_to = None
        self.state = "DFU"
        self.emit("ENTER DFU audio_off")

    def ota_update(self, image: bytes, version: str, bad_crc: bool = False, power_loss: bool = False) -> str:
        self.enter_dfu()
        self.ota.download(image, version)
        if bad_crc and self.ota.pending:
            self.ota.pending["crc"] ^= 0x1
        if power_loss:
            self.ota.trial_boot(valid=True, power_loss=True)
            result = "rollback_powerloss"
        elif not self.ota.trial_boot(valid=True):
            result = "rollback_verify"
            self.dtcs.append("C4001")
        else:
            result = "confirmed"
        if result == "confirmed":
            self.state = "ADVERTISING"
            self.emit(f"OTA {result} slot={self.ota.active} version={self.ota.version}")
        else:
            self.state = "ADVERTISING"
            self.emit(f"OTA {result} active={self.ota.active} version={self.ota.version}")
        return result


def scenario(name: str) -> tuple[bool, dict]:
    if name == "normal":
        d = BtAudioDevice(); ok = d.boot()
        d.connect(); d.configure_audio(); started = d.start_audio()
        m = d.stream_audio(frames=25, loss={5, 17})
        ok = ok and started and m["underruns"] == 2 and m["fade_snr"] > 5.0 and m["tws"]["underruns"] == 0
        return ok, {"state": d.state, "snr": round(m["fade_snr"], 2), "underruns": m["underruns"], "tws_corr": m["tws"]["corrections"]}
    if name == "rf_fail":
        d = BtAudioDevice(rf_ok=False); booted = d.boot()
        return (not booted) and d.state == "SAFE_STATE" and "C1001" in d.dtcs, {"state": d.state, "dtc": d.dtcs[0]}
    if name == "mic_fail":
        d = BtAudioDevice(); d.boot(); d.connect(); d.configure_audio(); d.start_audio(); d.mic_fault()
        ok = (not d.audio_on) and d.state == "CONNECTED" and "C2001" in d.dtcs and d.connected_to == "Phone"
        return ok, {"state": d.state, "audio": d.audio_on, "ble": d.connected_to}
    if name == "low_batt":
        d = BtAudioDevice(); d.boot(); d.connect(); d.configure_audio(); d.start_audio(); d.low_battery(8)
        ok = (not d.audio_on) and d.state == "CONNECTED" and d.battery == 8
        return ok, {"state": d.state, "audio": d.audio_on, "battery": d.battery}
    if name == "ota_ok":
        d = BtAudioDevice(); d.boot(); res = d.ota_update(b"FW-1.2.0" * 64, "1.2.0")
        ok = res == "confirmed" and d.ota.active == "B" and d.ota.version == "1.2.0"
        return ok, {"result": res, "slot": d.ota.active, "version": d.ota.version}
    if name == "ota_bad":
        d = BtAudioDevice(); d.boot(); res = d.ota_update(b"FW-bad" * 32, "9.9.9", bad_crc=True)
        ok = res == "rollback_verify" and d.ota.active == "A" and d.ota.version == "1.0.0" and "C4001" in d.dtcs
        return ok, {"result": res, "slot": d.ota.active, "version": d.ota.version}
    if name == "ota_powerloss":
        d = BtAudioDevice(); d.boot(); res = d.ota_update(b"FW-1.3.0" * 64, "1.3.0", power_loss=True)
        ok = res == "rollback_powerloss" and d.ota.active == "A" and d.ota.version == "1.0.0"
        return ok, {"result": res, "slot": d.ota.active, "version": d.ota.version}
    if name == "tws_drift":
        bad = TwsStream(ppm=20.0).run(frames=300_000, compensate=False)
        good = TwsStream(ppm=20.0).run(frames=300_000, compensate=True)
        ok = bad["underruns"] > 0 and good["underruns"] == 0 and good["corrections"] > 0
        return ok, {"no_comp_underruns": bad["underruns"], "comp_corrections": good["corrections"]}
    raise ValueError(name)


SCENARIOS = ["normal", "rf_fail", "mic_fail", "low_batt", "ota_ok", "ota_bad", "ota_powerloss", "tws_drift"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=["all"] + SCENARIOS)
    args = ap.parse_args()
    names = SCENARIOS if args.scenario == "all" else [args.scenario]
    all_ok = True
    for n in names:
        ok, info = scenario(n)
        all_ok &= ok
        print(f"SCENARIO {n:<14} {'PASS' if ok else 'FAIL'} {info}")
    if args.scenario == "all":
        print(f"FINAL SUMMARY scenarios={len(names)} pass={all_ok}")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
