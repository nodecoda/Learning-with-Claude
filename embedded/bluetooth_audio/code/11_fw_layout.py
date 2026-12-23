#!/usr/bin/env python3
"""Ch 11：双 Bank 固件布局、CRC 与 trial boot 状态机。"""
from __future__ import annotations

import zlib

FLASH_SIZE = 1024 * 1024
BOOTLOADER_SIZE = 32 * 1024
META_SIZE = 4 * 1024
SLOT_SIZE = (FLASH_SIZE - BOOTLOADER_SIZE - 2 * META_SIZE) // 2


def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


class DualBankBoot:
    def __init__(self) -> None:
        self.active = "A"
        self.versions = {"A": "1.0.0", "B": "0.0.0"}
        self.image_crc = {"A": crc32(b"A-1.0.0"), "B": 0}
        self.pending: dict | None = None
        self.trial_attempts = 0

    def stage_update(self, data: bytes, version: str) -> None:
        slot = "B" if self.active == "A" else "A"
        self.versions[slot] = version
        self.image_crc[slot] = crc32(data)
        self.pending = {"slot": slot, "crc": crc32(data), "version": version}
        self.trial_attempts = 0

    def boot(self) -> dict:
        if self.pending:
            slot = self.pending["slot"]
            self.trial_attempts += 1
            if self.image_crc.get(slot) != self.pending["crc"]:
                self.pending = None
                return {"result": "reject_bad_crc", "active": self.active}
            if self.trial_attempts > 3:
                self.pending = None
                return {"result": "rollback", "active": self.active}
            return {"result": "trial", "slot": slot, "attempt": self.trial_attempts}
        return {"result": "normal", "active": self.active}

    def confirm(self) -> None:
        if self.pending:
            self.active = self.pending["slot"]
            self.pending = None
            self.trial_attempts = 0

    def fail_trial(self) -> None:
        if self.pending:
            self.pending = None
            self.trial_attempts = 0


def main() -> None:
    print(f"flash={FLASH_SIZE//1024}KiB bootloader={BOOTLOADER_SIZE//1024}KiB meta={META_SIZE//1024}KiB slot={SLOT_SIZE//1024}KiB")
    print(f"layout: 0x000000 bootloader | 0x{BOOTLOADER_SIZE:06X} metaA | 0x{BOOTLOADER_SIZE+META_SIZE:06X} metaB | 0x{BOOTLOADER_SIZE+2*META_SIZE:06X} slotA | 0x{BOOTLOADER_SIZE+2*META_SIZE+SLOT_SIZE:06X} slotB")
    boot = DualBankBoot()
    image = b"BT-AUDIO-FW-1.1.0" * 100
    print("normal boot:", boot.boot())
    boot.stage_update(image, "1.1.0")
    print("stage B crc=0x%08X" % crc32(image))
    print("trial1:", boot.boot())
    print("trial2:", boot.boot())
    print("trial3:", boot.boot())
    print("trial4:", boot.boot())
    boot.stage_update(image, "1.2.0")
    print("new trial:", boot.boot())
    boot.confirm()
    print("confirmed active:", boot.active, "version:", boot.versions[boot.active])
    print("bad image crc ->", end=" ")
    boot.stage_update(b"ok", "1.3.0")
    boot.image_crc[boot.pending["slot"]] ^= 0x1
    print(boot.boot())


if __name__ == "__main__":
    main()
