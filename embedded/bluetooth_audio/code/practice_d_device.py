#!/usr/bin/env python3
"""Practice D：把 BLE 控制、音频流、低电、OTA 与故障安全态拼成一台设备。"""
from __future__ import annotations

import argparse
import zlib
from dataclasses import dataclass, field


@dataclass
class Device:
    rf_ok: bool = True
    codec_ok: bool = True
    flash_ok: bool = True
    state: str = "BOOT"
    active_slot: str = "A"
    version: str = "1.0.0"
    inactive_image: bytes | None = None
    inactive_version: str = "0.0.0"
    battery: int = 87
    connected: bool = False
    audio: bool = False
    mtu: int = 23
    dtcs: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)

    def emit(self, msg: str) -> None:
        self.events.append(msg)

    def boot(self) -> bool:
        checks = {"memory": True, "flash": self.flash_ok, "rf": self.rf_ok, "codec": self.codec_ok}
        for name, ok in checks.items():
            self.emit(f"POST {name}={'PASS' if ok else 'FAIL'}")
        if not all(checks.values()):
            failed = next(k for k, v in checks.items() if not v)
            dtc = {"rf": "C1001", "codec": "C2001", "flash": "C3001"}.get(failed, "C0001")
            self.dtcs.append(dtc)
            self.state = "SAFE_STATE"
            self.emit(f"SAFE_STATE reason={failed.upper()}_FAIL dtc={dtc}")
            return False
        self.state = "ADVERTISING"
        self.emit("ADV ch=37,38,39 interval=100ms")
        return True

    def connect(self, mtu: int = 185) -> None:
        if self.state != "ADVERTISING":
            raise RuntimeError(f"connect in {self.state}")
        self.state = "CONNECTED"
        self.connected = True
        self.mtu = min(max(mtu, 23), 247)
        self.emit(f"CONNECT mtu={self.mtu}")

    def configure(self, codec: str = "LC3", frame_ms: int = 10) -> None:
        if self.state != "CONNECTED":
            raise RuntimeError(f"configure in {self.state}")
        self.emit(f"CONFIG codec={codec} frame_ms={frame_ms}")
        self.state = "CONFIGURED"

    def start_audio(self) -> None:
        if self.state != "CONFIGURED":
            raise RuntimeError(f"audio in {self.state}")
        if self.battery <= 10:
            self.emit("AUDIO refused: battery<=10%")
            return
        self.audio = True
        self.state = "STREAMING"
        self.emit("AUDIO start")

    def stream(self, frames: int = 5, loss: set[int] | None = None) -> dict:
        loss = loss or set()
        if not self.audio:
            raise RuntimeError("not streaming")
        gaps = 0
        for i in range(frames):
            if i in loss:
                gaps += 1
                self.emit(f"FRAME {i} lost -> PLC fade")
            else:
                self.emit(f"FRAME {i} ok")
        self.emit(f"STREAM done frames={frames} gaps={gaps}")
        return {"frames": frames, "gaps": gaps}

    def stop_audio(self) -> None:
        self.audio = False
        if self.state == "STREAMING":
            self.state = "CONNECTED"
        self.emit("AUDIO stop")

    def low_battery(self, pct: int) -> None:
        self.battery = pct
        self.emit(f"BATTERY {pct}%")
        if pct <= 10:
            self.stop_audio()
            self.emit("LOW_BATTERY notify+disable ANC")

    def disconnect(self) -> None:
        self.connected = False
        self.audio = False
        self.state = "ADVERTISING"
        self.emit("DISCONNECT -> ADV")

    def stage_ota(self, image: bytes, version: str) -> None:
        self.inactive_version = version
        self.inactive_image = image
        self.emit(f"OTA staged version={version} crc=0x{zlib.crc32(image)&0xFFFFFFFF:08X}")

    def ota_commit(self, valid_crc: bool = True) -> bool:
        if self.inactive_image is None:
            raise RuntimeError("no staged image")
        if not valid_crc:
            self.dtcs.append("C4001")
            self.emit("OTA reject bad_crc rollback")
            self.inactive_image = None
            return False
        slot = "B" if self.active_slot == "A" else "A"
        self.active_slot = slot
        self.version = self.inactive_version
        self.inactive_image = None
        self.emit(f"OTA trial PASS confirm slot={slot} version={self.version}")
        return True

    def recover(self) -> None:
        if self.state == "SAFE_STATE" and self.rf_ok and self.codec_ok and self.flash_ok:
            self.state = "ADVERTISING"
            self.dtcs.clear()
            self.emit("RECOVER -> ADV")


def scenario(name: str) -> tuple[bool, dict]:
    if name == "normal":
        d = Device()
        assert d.boot()
        d.connect(185)
        d.configure()
        d.start_audio()
        s = d.stream(frames=5, loss={2})
        d.stop_audio()
        d.disconnect()
        ok = s["frames"] == 5 and s["gaps"] == 1 and d.state == "ADVERTISING" and not d.dtcs
        return ok, {"state": d.state, "version": d.version, "gaps": s["gaps"]}
    if name == "rf_fault":
        d = Device(rf_ok=False)
        ok = not d.boot() and d.state == "SAFE_STATE" and "C1001" in d.dtcs and not d.audio
        return ok, {"state": d.state, "dtc": d.dtcs[0] if d.dtcs else "-"}
    if name == "audio_fault":
        d = Device(codec_ok=False)
        ok = not d.boot() and d.state == "SAFE_STATE" and "C2001" in d.dtcs
        return ok, {"state": d.state, "dtc": d.dtcs[0] if d.dtcs else "-"}
    if name == "low_battery":
        d = Device()
        d.boot(); d.connect(); d.configure(); d.start_audio(); d.low_battery(8)
        ok = not d.audio and d.state == "CONNECTED" and d.battery == 8
        return ok, {"state": d.state, "audio": d.audio, "battery": d.battery}
    if name == "ota_ok":
        d = Device(); d.boot()
        d.stage_ota(b"FW-1.1.0" * 32, "1.1.0")
        ok = d.ota_commit(True) and d.version == "1.1.0" and d.active_slot == "B"
        return ok, {"slot": d.active_slot, "version": d.version}
    if name == "ota_bad":
        d = Device(); d.boot()
        d.stage_ota(b"broken" * 16, "9.9.9")
        ok = (not d.ota_commit(False)) and d.version == "1.0.0" and d.active_slot == "A" and "C4001" in d.dtcs
        return ok, {"slot": d.active_slot, "version": d.version, "dtc": d.dtcs[0]}
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=["all", "normal", "rf_fault", "audio_fault", "low_battery", "ota_ok", "ota_bad"])
    args = ap.parse_args()
    names = ["normal", "rf_fault", "audio_fault", "low_battery", "ota_ok", "ota_bad"] if args.scenario == "all" else [args.scenario]
    all_ok = True
    for n in names:
        ok, info = scenario(n)
        all_ok &= ok
        print(f"SCENARIO {n:<12} {'PASS' if ok else 'FAIL'} {info}")
    if args.scenario == "all":
        print(f"SUMMARY all_pass={all_ok} scenarios={len(names)}")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
