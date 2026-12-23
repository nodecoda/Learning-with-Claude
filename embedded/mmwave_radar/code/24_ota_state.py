"""Ch 24 OTA 与 Bootloader：A/B 分区、元数据原子提交、签名/哈希校验、断电注入与回滚。

注意：HMAC-SHA256 在这里只是玩具级的“同密钥校验”，用于演示“先验签、再擦写、再提交”的顺序；
量产安全启动应使用非对称签名（密钥在 HSM/离线）+ 只读信任根，不能把对称密钥放在应用镜像里。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import struct
import tempfile
import zlib
from pathlib import Path

DEMO_KEY = b"demo-hmac-key-not-a-secret"
MAX_IMAGE = 4096
CHUNK = 32


class OtaError(RuntimeError):
    pass


class PowerLoss(RuntimeError):
    def __init__(self, stage: str) -> None:
        super().__init__(f"power loss at {stage}")
        self.stage = stage


def version_tuple(v: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in v.split("."))
    except ValueError as exc:
        raise OtaError(f"bad version string {v!r}") from exc


def make_package(version: str, image: bytes, key: bytes = DEMO_KEY) -> bytes:
    body = version.encode("ascii") + b"\x00" + image
    tag = hmac.new(key, body, hashlib.sha256).digest()
    return struct.pack(">I", len(body)) + body + tag


def verify_package(pkg: bytes, key: bytes = DEMO_KEY) -> tuple[str, bytes]:
    if len(pkg) < 4 + 1 + 32:
        raise OtaError("package too short")
    (n,) = struct.unpack(">I", pkg[:4])
    if n > MAX_IMAGE + 64 or len(pkg) != 4 + n + 32:
        raise OtaError("package length mismatch")
    body, tag = pkg[4 : 4 + n], pkg[4 + n :]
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
    if not image:
        raise OtaError("empty image")
    return version, image


class OtaManager:
    def __init__(self, workdir: Path, initial_version: str = "1.0.0", max_attempts: int = 3) -> None:
        self.dir = Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / "meta.json"
        self.trace: list[str] = []
        if self.meta_path.exists():
            self._load()
        else:
            image = b"RADAR-APP " + initial_version.encode() + bytes(40)
            slot_file = self.dir / "slot_A.bin"
            slot_file.write_bytes(image)
            self._fsync_dir()
            self.meta = {
                "active": "A",
                "slots": {
                    "A": {
                        "version": initial_version,
                        "size": len(image),
                        "crc32": zlib.crc32(image) & 0xFFFFFFFF,
                        "sha256": hashlib.sha256(image).hexdigest(),
                    },
                    "B": None,
                },
                "pending": None,
                "boot_attempts": 0,
                "max_boot_attempts": max_attempts,
            }
            self._persist(self.meta)

    # ---------- 持久化 ----------
    def _load(self) -> None:
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

    def _fsync_dir(self) -> None:
        fd = os.open(self.dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _persist(self, meta: dict) -> None:
        tmp = self.dir / "meta.json.tmp"
        data = json.dumps(meta, indent=2, sort_keys=True).encode("utf-8")
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.meta_path)
        self._fsync_dir()

    def slot_path(self, slot: str) -> Path:
        return self.dir / f"slot_{slot}.bin"

    def status(self) -> str:
        active = self.meta["active"]
        slots = self.meta["slots"]
        a_info = slots[active]
        other = "B" if active == "A" else "A"
        o_info = slots[other]
        other_desc = f"{other}={o_info['version']}" if o_info else f"{other}=empty"
        pend = self.meta["pending"]
        if pend:
            pend_desc = f"pending={pend['slot']}({pend['version']}),attempts={self.meta['boot_attempts']}/{self.meta['max_boot_attempts']}"
        else:
            pend_desc = "pending=None"
        return f"active={active}({a_info['version']}) {other_desc} {pend_desc}"

    # ---------- 下载 / 校验 / 提交 ----------
    def download(self, pkg: bytes, crash_stage: str | None = None) -> dict:
        self._load()
        self.trace = []
        if self.meta["pending"] is not None:
            raise OtaError("update already pending; finish boot or rollback first")
        try:
            version, image = verify_package(pkg)
        except OtaError:
            self.trace.append("verify signature: FAILED (no erase, no write)")
            raise
        self.trace.append("verify signature ok")
        current = self.meta["slots"][self.meta["active"]]["version"]
        if version_tuple(version) <= version_tuple(current):
            raise OtaError(f"anti-downgrade: {version} <= active {current}")
        if len(image) > MAX_IMAGE:
            raise OtaError(f"image {len(image)}B > slot capacity {MAX_IMAGE}B")
        target = "B" if self.meta["active"] == "A" else "A"
        slot_file = self.slot_path(target)
        tmp = self.dir / f"slot_{target}.tmp"
        if tmp.exists():
            tmp.unlink()

        self.trace.append(f"0x34 requestDownload size={len(image)} max_chunk={CHUNK}")
        self.trace.append(f"0x31 eraseRoutine slot={target}")
        with tmp.open("wb") as f:
            chunks = [image[i : i + CHUNK] for i in range(0, len(image), CHUNK)]
            for idx, chunk in enumerate(chunks, 1):
                f.write(chunk)
                f.flush()
                self.trace.append(f"0x36 transferData chunk{idx}({len(chunk)}B)")
                if crash_stage == "mid_download" and idx == 1:
                    raise PowerLoss("mid_download")
            os.fsync(f.fileno())
        self.trace.append("0x37 requestTransferExit")
        os.replace(tmp, slot_file)
        self._fsync_dir()
        if crash_stage == "after_write_before_verify":
            raise PowerLoss("after_write_before_verify")

        stored = slot_file.read_bytes()
        if stored != image:
            raise OtaError("readback mismatch")
        crc = zlib.crc32(stored) & 0xFFFFFFFF
        sha = hashlib.sha256(stored).hexdigest()
        self.trace.append(f"0x31 checkMemory crc32=0x{crc:08X}")
        if crash_stage == "after_verify_before_commit":
            raise PowerLoss("after_verify_before_commit")

        meta = dict(self.meta)
        meta["slots"] = dict(self.meta["slots"])
        meta["slots"][target] = {
            "version": version,
            "size": len(stored),
            "crc32": crc,
            "sha256": sha,
        }
        meta["pending"] = {"slot": target, "version": version}
        meta["boot_attempts"] = 0
        self._persist(meta)
        self.meta = meta
        self.trace.append(f"commit pending slot={target} version={version}")
        if crash_stage == "after_pending_commit":
            raise PowerLoss("after_pending_commit")
        return {"target": target, "version": version, "size": len(stored), "crc32": crc, "sha256": sha[:16]}

    # ---------- bootloader ----------
    def _rollback(self, meta: dict, reason: str) -> None:
        pending = meta["pending"]
        bad_slot = pending["slot"] if pending else None
        meta["pending"] = None
        meta["boot_attempts"] = 0
        if bad_slot:
            meta["slots"][bad_slot] = None
        self._persist(meta)
        if bad_slot:
            bad_file = self.slot_path(bad_slot)
            if bad_file.exists():
                bad_file.unlink()
                self._fsync_dir()
        self.trace.append(f"rollback: {reason}")

    def boot(self, healthy: bool = True, crash_stage: str | None = None) -> dict:
        self._load()
        meta = self.meta
        if meta["pending"] is not None:
            pend = meta["pending"]
            slot = pend["slot"]
            info = meta["slots"].get(slot)
            max_attempts = meta["max_boot_attempts"]
            if meta["boot_attempts"] >= max_attempts:
                reason = f"trial attempts exhausted ({meta['boot_attempts']}/{max_attempts})"
                self._rollback(meta, reason)
                return {"result": "rollback", "active": meta["active"], "reason": reason}
            meta["boot_attempts"] += 1
            self._persist(meta)
            if crash_stage == "during_trial_boot":
                raise PowerLoss("during_trial_boot")
            slot_file = self.slot_path(slot)
            data = slot_file.read_bytes() if slot_file.exists() else b""
            integrity_ok = (
                info is not None
                and len(data) == info["size"]
                and (zlib.crc32(data) & 0xFFFFFFFF) == info["crc32"]
                and hashlib.sha256(data).hexdigest() == info["sha256"]
            )
            if not integrity_ok:
                reason = "staged image integrity mismatch"
                self._rollback(meta, reason)
                return {"result": "rollback", "active": meta["active"], "reason": reason}
            if healthy:
                meta["active"] = slot
                meta["pending"] = None
                meta["boot_attempts"] = 0
                self._persist(meta)
                return {"result": "confirmed", "active": slot, "version": info["version"]}
            return {
                "result": "trial_failed",
                "slot": slot,
                "version": pend["version"],
                "attempt": meta["boot_attempts"],
                "max": max_attempts,
            }

        active = meta["active"]
        info = meta["slots"][active]
        data = self.slot_path(active).read_bytes()
        if hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise OtaError("active slot corrupt and no pending slot")
        return {"result": "boot_active", "active": active, "version": info["version"]}


def scenario(title: str, fn) -> None:
    print(f"\n== {title} ==")
    fn()


def good_update() -> None:
    with tempfile.TemporaryDirectory() as td:
        m = OtaManager(Path(td))
        print("init   :", m.status())
        pkg = make_package("1.1.0", b"RADAR-FW-1.1.0" + bytes(range(48)))
        info = m.download(pkg)
        print("download:", info)
        print("trace  :", " -> ".join(m.trace))
        print("pre-boot:", m.status())
        print("boot   :", m.boot(healthy=True))
        print("final  :", m.status())
        assert m.meta["active"] == "B"


def bad_signature() -> None:
    with tempfile.TemporaryDirectory() as td:
        m = OtaManager(Path(td))
        pkg = make_package("1.1.0", b"RADAR-FW-1.1.0", key=b"attacker-key")
        try:
            m.download(pkg)
        except OtaError as exc:
            print("rejected:", exc)
        print("trace  :", m.trace)
        print("status :", m.status())
        print("boot   :", m.boot())


def downgrade() -> None:
    with tempfile.TemporaryDirectory() as td:
        m = OtaManager(Path(td))
        for ver in ("1.0.0", "0.9.0"):
            try:
                m.download(make_package(ver, b"RADAR-FW-" + ver.encode()))
            except OtaError as exc:
                print(f"{ver}: rejected: {exc}")
        print("status :", m.status())


def power_loss_mid_download() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        m = OtaManager(d)
        try:
            m.download(make_package("1.1.0", b"RADAR-" + bytes(range(80))), crash_stage="mid_download")
        except PowerLoss as exc:
            print("power loss:", exc.stage)
        print("trace  :", " -> ".join(m.trace))
        tmp = d / "slot_B.tmp"
        print(f"after reset: tmp_exists={tmp.exists()} tmp_bytes={tmp.stat().st_size if tmp.exists() else 0}")
        m2 = OtaManager(d)
        print("status :", m2.status())
        print("boot   :", m2.boot())


def power_loss_before_pending_commit() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        m = OtaManager(d)
        try:
            m.download(make_package("1.1.0", b"RADAR-" + bytes(range(80))), crash_stage="after_verify_before_commit")
        except PowerLoss as exc:
            print("power loss:", exc.stage)
        print("trace  :", " -> ".join(m.trace))
        m2 = OtaManager(d)
        print(f"slot_B_file_exists={m2.slot_path('B').exists()} meta_pending={m2.meta['pending']}")
        print("boot   :", m2.boot())
        print("status :", m2.status())


def power_loss_after_pending_commit() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        m = OtaManager(d)
        try:
            m.download(make_package("1.1.0", b"RADAR-" + bytes(range(80))), crash_stage="after_pending_commit")
        except PowerLoss as exc:
            print("power loss:", exc.stage)
        m2 = OtaManager(d)
        print("after reset:", m2.status())
        print("boot   :", m2.boot(healthy=True))
        print("final  :", m2.status())


def power_loss_during_trial_boot() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        m = OtaManager(d)
        m.download(make_package("1.1.0", b"RADAR-" + bytes(range(80))))
        try:
            m.boot(healthy=True, crash_stage="during_trial_boot")
        except PowerLoss as exc:
            print("power loss:", exc.stage)
        m2 = OtaManager(d)
        print("after reset:", m2.status())
        print("boot   :", m2.boot(healthy=True))
        print("final  :", m2.status())


def unhealthy_trial_rollback() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        m = OtaManager(d)
        m.download(make_package("1.1.0", b"RADAR-" + bytes(range(80))))
        print("pre-boot:", m.status())
        for i in range(1, 5):
            res = m.boot(healthy=False)
            print(f"boot{i}  : {res} | {m.status()}")
        print("boot   :", m.boot(healthy=True))
        print("final  :", m.status())


def corrupt_staged_image() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        m = OtaManager(d)
        m.download(make_package("1.1.0", b"RADAR-" + bytes(range(80))))
        slot_b = m.slot_path("B")
        data = bytearray(slot_b.read_bytes())
        data[10] ^= 0x01
        slot_b.write_bytes(bytes(data))
        print("injected: flip 1 bit in slot_B.bin")
        m2 = OtaManager(d)
        print("boot   :", m2.boot(healthy=True))
        print("final  :", m2.status())


def main() -> None:
    scenario("1) 正常 OTA：A(1.0.0) -> B(1.1.0)，trial boot 成功后切 active", good_update)
    scenario("2) 坏签名：Verify 失败，不擦写 B", bad_signature)
    scenario("3) 版本降级：1.0.0 与 0.9.0 均被拒绝", downgrade)
    scenario("4) 下载一半断电：临时文件残留，旧 A 正常启动", power_loss_mid_download)
    scenario("5) 写完未提交 pending 就断电：新文件在但无 pending 标记", power_loss_before_pending_commit)
    scenario("6) 提交 pending 后断电：重启后 bootloader 继续 trial", power_loss_after_pending_commit)
    scenario("7) trial boot 中途复位：boot_attempts 已持久化", power_loss_during_trial_boot)
    scenario("8) 新镜像连续启动失败 3 次：回滚到 A", unhealthy_trial_rollback)
    scenario("9) staged 镜像位翻转：完整性校验失败，回滚", corrupt_staged_image)


if __name__ == "__main__":
    main()
