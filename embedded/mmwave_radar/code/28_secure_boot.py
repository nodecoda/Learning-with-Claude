"""Ch 28 安全启动 + 玩具级 FMEDA 指标演示。

注意：这里的 hash/HMAC/RSA 仅用于演示“哈希链 + 签名 + 防回滚”的校验流程，
不是生产密码学：RSA 模数只有 188 bit、无 padding、密钥在源码里。
真实项目使用 HSM/SE 内的 ECDSA P-256 / Ed25519 或 RSA-3072 + 安全启动 ROM。

跑法：
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/28_secure_boot.py
"""
from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass

# ---------------------------------------------------------------- 玩具密码学
# 两个已知梅森素数；188-bit 模数只够教学，很容易被分解。
P = (1 << 127) - 1
Q = (1 << 61) - 1
N = P * Q
E = 65537
PHI = (P - 1) * (Q - 1)
assert PHI % E != 0, "e must be coprime to phi"
D = pow(E, -1, PHI)


def digest(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def toy_sign(data: bytes) -> int:
    """textbook RSA（无 padding）：sig = H(data)^d mod n。仅教学。"""
    h = int.from_bytes(digest(data)[:16], "big")
    return pow(h, D, N)


def toy_verify(data: bytes, sig: int, pubkey: tuple[int, int]) -> bool:
    e, n = pubkey
    if not (0 <= sig < n):
        return False
    h = int.from_bytes(digest(data)[:16], "big")
    return pow(sig, e, n) == h


def hmac_tag(key: bytes, data: bytes) -> str:
    return hmac.new(key, data, hashlib.sha256).hexdigest()[:16]


# ---------------------------------------------------------------- 启动镜像
@dataclass
class Image:
    name: str
    version: int
    payload: bytes


@dataclass
class Manifest:
    version: int
    images: dict[str, str]          # name -> sha256 hex
    signature: int = 0

    def canonical(self) -> bytes:
        body = {
            "version": self.version,
            "images": dict(sorted(self.images.items())),
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def build_manifest(images: list[Image], version: int) -> Manifest:
    return Manifest(version=version, images={im.name: digest(im.payload).hex() for im in images})


@dataclass
class Otp:
    """模拟一次性可编程保险丝/信任根。"""
    root_pubkey_hash: str
    min_version: int


def make_otp(pubkey: tuple[int, int], min_version: int) -> Otp:
    pk_bytes = f"{pubkey[0]}:{pubkey[1]}".encode()
    return Otp(root_pubkey_hash=digest(pk_bytes).hex(), min_version=min_version)


def pubkey_hash(pubkey: tuple[int, int]) -> str:
    return digest(f"{pubkey[0]}:{pubkey[1]}".encode()).hex()


# ---------------------------------------------------------------- 安全启动
def verify_boot(manifest: Manifest, images: list[Image], otp: Otp,
                pubkey: tuple[int, int], *, check_sig: bool = True) -> tuple[bool, str]:
    # 1) 信任根：公钥必须与 OTP 里烧录的指纹一致
    if pubkey_hash(pubkey) != otp.root_pubkey_hash:
        return False, "root pubkey not trusted (OTP hash mismatch)"
    # 2) 防回滚：版本号不能低于熔丝里的最小版本
    if manifest.version < otp.min_version:
        return False, f"rollback rejected: version {manifest.version} < min {otp.min_version}"
    # 3) 签名：覆盖整个 manifest（版本 + 所有镜像哈希）
    if check_sig and not toy_verify(manifest.canonical(), manifest.signature, pubkey):
        return False, "manifest signature invalid"
    # 4) 每个镜像的哈希必须与已签名 manifest 一致
    for im in images:
        want = manifest.images.get(im.name)
        got = digest(im.payload).hex()
        if want != got:
            return False, f"image hash mismatch: {im.name}"
    # 5) 不允许 manifest 里出现未加载/多余项
    if set(manifest.images) != {im.name for im in images}:
        return False, "manifest image set mismatch"
    return True, f"boot accepted: version={manifest.version}, images={sorted(manifest.images)}"


def boot_chain() -> None:
    print("== 启动校验链（示意）==")
    print("ROM(BootROM) --verify SBL hash+sig--> SBL --verify App/Cal hash+sig--> App")
    print("  信任根: OTP 中的公钥指纹 + min_version；SBL 不信任任何未签名镜像")


def scenarios() -> None:
    pubkey = (E, N)
    otp = make_otp(pubkey, min_version=3)
    images = [
        Image("sbl", 4, b"SBL-v4: init clocks, MMIO, flash driver"),
        Image("app", 4, b"APP-v4: radar control + signal chain"),
        Image("cal", 4, b"CAL-v4: range/angle calibration blob"),
    ]
    man = build_manifest(images, version=4)
    man.signature = toy_sign(man.canonical())

    print("== 安全启动场景 ==")
    cases = []

    ok, msg = verify_boot(man, images, otp, pubkey)
    cases.append(("valid v4 image", ok, msg))

    tampered = [Image(im.name, im.version, im.payload + b"!") if im.name == "app" else im
                for im in images]
    ok, msg = verify_boot(man, tampered, otp, pubkey)
    cases.append(("app 1-byte tamper", ok, msg))

    man2 = build_manifest(images, version=4)
    man2.signature = (toy_sign(man2.canonical()) + 1) % N
    ok, msg = verify_boot(man2, images, otp, pubkey)
    cases.append(("bad signature", ok, msg))

    other_pubkey = (E, N - 2)   # 与 OTP 指纹不匹配的另一把公钥
    ok, msg = verify_boot(man, images, otp, other_pubkey)
    cases.append(("untrusted root key", ok, msg))

    old_images = [Image(im.name, 2, im.payload + b"-old") for im in images]
    old_man = build_manifest(old_images, version=2)
    old_man.signature = toy_sign(old_man.canonical())
    ok, msg = verify_boot(old_man, old_images, otp, pubkey)
    cases.append(("validly signed v2 (rollback)", ok, msg))

    man3 = build_manifest(images, version=4)
    man3.version = 5  # 签名后又改版本号
    man3.signature = toy_sign(man3.canonical())
    man3.version = 6
    ok, msg = verify_boot(man3, images, otp, pubkey)
    cases.append(("version edited after signing", ok, msg))

    for name, ok, msg in cases:
        print(f"{name:<30} {'ACCEPT' if ok else 'REJECT':<7} {msg}")

    print("\n== HMAC 对比（对称密钥，用于调试口/诊断解锁，不是安全启动）==")
    key = b"device-key-in-HSM"
    for label, payload in [("original", b"unlock-level-2"), ("tampered", b"unlock-level-3")]:
        tag = hmac_tag(key, payload)
        expect = hmac_tag(key, b"unlock-level-2")
        print(f"{label:<9} tag={tag} match={hmac.compare_digest(tag, expect)}")


# ---------------------------------------------------------------- 玩具 FMEDA
def fmeda() -> None:
    print("== 玩具 FMEDA：安全机制覆盖率决定指标（合成数字，非真实项目）==")
    # 单位 FIT（10^-9/h）；总数只是教学举例
    total = 1000
    safe = 300
    detected = 450
    single_point = 150
    residual = 100
    spfm = 1 - (single_point + residual) / total
    lfm = 1 - residual / (safe + detected + residual)
    print(f"baseline: total={total} safe={safe} detected={detected} "
          f"SPF={single_point} residual={residual}")
    print(f"  SPFM={spfm*100:.1f}%  LFM={lfm*100:.1f}%  (ASIL C 目标: SPFM>=97%, LFM>=80%)")
    # 加 ECC + lockstep + watchdog 后，把 140 个 SPF 变成 detected，50 个 residual 变成 detected
    d2 = detected + 140
    spf2 = single_point - 140
    res2 = residual - 50
    spfm2 = 1 - (spf2 + res2) / total
    lfm2 = 1 - res2 / (safe + d2 + res2)
    print(f"with lockstep+ECC+WDT: detected={d2} SPF={spf2} residual={res2}")
    print(f"  SPFM={spfm2*100:.1f}%  LFM={lfm2*100:.1f}%")
    print("  -> 机制不是万能的：剩余未覆盖故障必须靠安全状态/降级/FTTI 论证")


def main() -> None:
    boot_chain()
    print()
    scenarios()
    print()
    fmeda()


if __name__ == "__main__":
    main()
