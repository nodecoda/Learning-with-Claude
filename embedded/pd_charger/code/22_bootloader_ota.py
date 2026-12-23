#!/usr/bin/env python3
"""Ch 22：Bootloader / OTA——双 Bank、trial boot、CRC/签名、回滚、校准参数双副本与产测。

签名用 HMAC-SHA256 共享密钥仅作演示；量产需非对称安全启动（ECDSA/Ed25519/RSA）
+ OTP 公钥/哈希 + 防回滚计数器 + 掉电原子元数据。
"""
from __future__ import annotations
import hashlib
import hmac
import struct
import zlib
from dataclasses import dataclass

OTA_KEY = b"pd-charger-ota-demo-key"
MAX_TRIAL_ATTEMPTS, BANK_CAPACITY = 3, 64 * 1024

def crc_sig(data: bytes) -> tuple[int, str]:
    crc = zlib.crc32(data) & 0xFFFFFFFF
    sig = hmac.new(OTA_KEY, data, hashlib.sha256).hexdigest()[:16]
    return crc, sig

@dataclass
class ImageMeta:
    version: str
    size: int
    crc32: int
    sig: str
    state: str = "TRIAL"
    attempts: int = 0

@dataclass
class Bank:
    name: str
    capacity: int = BANK_CAPACITY
    data: bytes = b""
    meta: ImageMeta | None = None

class Bootloader:
    def __init__(self):
        self.banks = [Bank("A"), Bank("B")]
        self.active = 0
        self.factory_flag = 0
    def verify(self, idx: int) -> tuple[bool, str]:
        bank, meta = self.banks[idx], self.banks[idx].meta
        if meta is None or not bank.data:
            return False, "empty bank"
        crc, sig = crc_sig(bank.data)
        if len(bank.data) != meta.size: return False, f"size {len(bank.data)} != {meta.size}"
        if crc != meta.crc32:
            return False, f"CRC mismatch got=0x{crc:08X} meta=0x{meta.crc32:08X}"
        if not hmac.compare_digest(sig, meta.sig):
            return False, "signature mismatch"
        return True, "ok"
    def stage(self, idx: int, version: str, data: bytes, *,
              corrupt_crc: bool = False, bad_sig: bool = False) -> tuple[bool, str]:
        bank = self.banks[idx]
        if len(data) > bank.capacity:
            return False, f"size {len(data)} > bank {bank.capacity}"
        crc, sig = crc_sig(data)
        if corrupt_crc:
            crc ^= 0x1
        if bad_sig:
            sig = "0" * 16
        bank.data = data
        bank.meta = ImageMeta(version, len(data), crc, sig, state="TRIAL", attempts=0)
        ok, why = self.verify(idx)
        if not ok:
            bank.meta.state = "INVALID"
            return False, why
        return True, f"staged bank {bank.name} v{version} TRIAL"
    def boot(self) -> tuple[int, str]:
        if self.factory_flag == 0xFA570001:
            self._factory_test()
            self.factory_flag = 0
            return -1, "FACTORY"
        trials = [i for i, b in enumerate(self.banks) if b.meta and b.meta.state == "TRIAL"]
        confirmed = [i for i, b in enumerate(self.banks)
                     if b.meta and b.meta.state == "CONFIRMED" and i not in trials]
        for idx in trials + confirmed:
            meta = self.banks[idx].meta
            ok, why = self.verify(idx)
            if not ok:
                meta.state = "INVALID"
                print(f"  [BOOT] bank {self.banks[idx].name} verify FAIL: {why}")
                continue
            if meta.state == "TRIAL":
                meta.attempts += 1
                if meta.attempts > MAX_TRIAL_ATTEMPTS:
                    meta.state = "INVALID"
                    print(f"  [BOOT] bank {self.banks[idx].name} trial {meta.attempts} > "
                          f"{MAX_TRIAL_ATTEMPTS} -> rollback")
                    continue
                self.active = idx
                print(f"  [BOOT] select {self.banks[idx].name} v{meta.version} TRIAL "
                      f"attempt={meta.attempts}/{MAX_TRIAL_ATTEMPTS}")
                return idx, "TRIAL"
            self.active = idx
            print(f"  [BOOT] select {self.banks[idx].name} v{meta.version} CONFIRMED")
            return idx, "CONFIRMED"
        raise RuntimeError("no bootable image")
    def confirm(self, idx: int) -> None:
        meta = self.banks[idx].meta; assert meta is not None
        meta.state, meta.attempts = "CONFIRMED", 0
        for i, bank in enumerate(self.banks):
            if i != idx and bank.meta and bank.meta.state in ("CONFIRMED", "BACKUP"):
                bank.meta.state = "BACKUP"
        self.active = idx
    def _factory_test(self) -> None:
        print("  [FACTORY] magic=0xFA570001 -> production test mode")
        for name, ok in (("VBUS off", True), ("ADC offset", True),
                         ("I2C TCPC@0x22", True), ("UART loopback", True)):
            print(f"  [FACTORY] {name:<16} {'PASS' if ok else 'FAIL'}")
        print("  [FACTORY] result stored in calibration area; flag cleared")
    def summary(self) -> str:
        parts = []
        for b in self.banks:
            parts.append(f"{b.name}:{b.meta.state} v{b.meta.version} try={b.meta.attempts}"
                         if b.meta else f"{b.name}:EMPTY")
        return " | ".join(parts) + f" | active={self.banks[self.active].name}"

def write_cal(slots: list[bytes], slot: int, seq: int, gain_permille: int,
              offset_ma: int) -> None:
    body = struct.pack("<IHh", seq, gain_permille, offset_ma)
    slots[slot] = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)

def read_cal(slots: list[bytes]) -> tuple[int, int, int, int] | None:
    best = None
    for i, blob in enumerate(slots):
        if len(blob) != 12: continue
        body, crc = blob[:8], int.from_bytes(blob[8:], "little")
        if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
            print(f"  [CAL] slot{i} CRC bad -> skip")
            continue
        seq, gain, offset = struct.unpack("<IHh", body)
        if best is None or seq > best[0]:
            best = (seq, gain, offset, i)
    return best

def main() -> None:
    print("== 1. 双 Bank 与 trial boot ==")
    bl = Bootloader()
    print("factory image ->", bl.stage(0, "1.0.0", b"PD-FW-1.0.0" + bytes(range(256))))
    bl.confirm(0)
    print("normal boot:", bl.boot(), "|", bl.summary())
    print("\n== 2. OTA 到 B：stage -> trial boot -> selftest -> confirm ==")
    print("stage B:", bl.stage(1, "2.0.0", b"PD-FW-2.0.0" + bytes(range(256))))
    bl.boot(); print("app selftest PASS -> confirm B"); bl.confirm(1)
    print("summary:", bl.summary())
    print("\n== 3. Trial boot 失败回滚（A 连续 3 次自检失败）==")
    print("stage A:", bl.stage(0, "3.0.0", b"PD-FW-3.0.0-bad" + bytes(range(256))))
    for attempt in range(1, 5):
        idx, mode = bl.boot()
        if idx == 0:
            print(f"  [APP] A v3.0.0 selftest FAIL (boot {attempt}) -> reboot")
        else:
            print(f"  [APP] fallback to {bl.banks[idx].name} v{bl.banks[idx].meta.version}"
                  f" mode={mode}")
            break
    print("summary:", bl.summary())
    print("\n== 4. 拒绝坏镜像：CRC 错 / 签名错 ==")
    print("bad CRC:", bl.stage(0, "4.0.0", b"PD-FW-4.0.0" + bytes(range(256)), corrupt_crc=True))
    print("bad sig:", bl.stage(0, "4.0.0", b"PD-FW-4.0.0" + bytes(range(256)), bad_sig=True))
    print("active unchanged:", bl.summary())
    print("\n== 5. 校准参数区：双副本 + CRC + 序号 ==")
    slots = [b"", b""]
    write_cal(slots, 0, seq=1, gain_permille=1000, offset_ma=-12)
    write_cal(slots, 1, seq=2, gain_permille=1005, offset_ma=-8)
    print("read cal (both valid):", read_cal(slots))
    slots[1] = slots[1][:3] + bytes([slots[1][3] ^ 0xFF]) + slots[1][4:]
    print("corrupt slot1 -> fallback:", read_cal(slots))
    write_cal(slots, 1, seq=2, gain_permille=1005, offset_ma=-8)  # 修复
    print("repaired slot1:", read_cal(slots))
    print("\n== 6. 产测模式（boot flag / 测试点）==")
    bl.factory_flag = 0xFA570001
    print("factory boot:", bl.boot()); print("next normal boot:", bl.boot(), "|", bl.summary())
    print("\n局限：HMAC 为共享密钥演示；量产需非对称验签 + OTP 公钥 + 防回滚版本号 + "
          "元数据双副本/掉电原子提交；bank 切换前应校验 VBus 关闭（PS_RDY 安全边界）。")

if __name__ == "__main__":
    main()
