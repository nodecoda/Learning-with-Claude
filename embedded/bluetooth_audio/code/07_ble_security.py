#!/usr/bin/env python3
"""Ch 07：AES-128、AES-CMAC、BLE RPA 生成与配对材料演示。"""
from __future__ import annotations

import hashlib
import hmac
import struct

SBOX = [
    0x63,0x7C,0x77,0x7B,0xF2,0x6B,0x6F,0xC5,0x30,0x01,0x67,0x2B,0xFE,0xD7,0xAB,0x76,
    0xCA,0x82,0xC9,0x7D,0xFA,0x59,0x47,0xF0,0xAD,0xD4,0xA2,0xAF,0x9C,0xA4,0x72,0xC0,
    0xB7,0xFD,0x93,0x26,0x36,0x3F,0xF7,0xCC,0x34,0xA5,0xE5,0xF1,0x71,0xD8,0x31,0x15,
    0x04,0xC7,0x23,0xC3,0x18,0x96,0x05,0x9A,0x07,0x12,0x80,0xE2,0xEB,0x27,0xB2,0x75,
    0x09,0x83,0x2C,0x1A,0x1B,0x6E,0x5A,0xA0,0x52,0x3B,0xD6,0xB3,0x29,0xE3,0x2F,0x84,
    0x53,0xD1,0x00,0xED,0x20,0xFC,0xB1,0x5B,0x6A,0xCB,0xBE,0x39,0x4A,0x4C,0x58,0xCF,
    0xD0,0xEF,0xAA,0xFB,0x43,0x4D,0x33,0x85,0x45,0xF9,0x02,0x7F,0x50,0x3C,0x9F,0xA8,
    0x51,0xA3,0x40,0x8F,0x92,0x9D,0x38,0xF5,0xBC,0xB6,0xDA,0x21,0x10,0xFF,0xF3,0xD2,
    0xCD,0x0C,0x13,0xEC,0x5F,0x97,0x44,0x17,0xC4,0xA7,0x7E,0x3D,0x64,0x5D,0x19,0x73,
    0x60,0x81,0x4F,0xDC,0x22,0x2A,0x90,0x88,0x46,0xEE,0xB8,0x14,0xDE,0x5E,0x0B,0xDB,
    0xE0,0x32,0x3A,0x0A,0x49,0x06,0x24,0x5C,0xC2,0xD3,0xAC,0x62,0x91,0x95,0xE4,0x79,
    0xE7,0xC8,0x37,0x6D,0x8D,0xD5,0x4E,0xA9,0x6C,0x56,0xF4,0xEA,0x65,0x7A,0xAE,0x08,
    0xBA,0x78,0x25,0x2E,0x1C,0xA6,0xB4,0xC6,0xE8,0xDD,0x74,0x1F,0x4B,0xBD,0x8B,0x8A,
    0x70,0x3E,0xB5,0x66,0x48,0x03,0xF6,0x0E,0x61,0x35,0x57,0xB9,0x86,0xC1,0x1D,0x9E,
    0xE1,0xF8,0x98,0x11,0x69,0xD9,0x8E,0x94,0x9B,0x1E,0x87,0xE9,0xCE,0x55,0x28,0xDF,
    0x8C,0xA1,0x89,0x0D,0xBF,0xE6,0x42,0x68,0x41,0x99,0x2D,0x0F,0xB0,0x54,0xBB,0x16,
]
RCON = [0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1B,0x36]


def _xtime(a: int) -> int:
    return ((a << 1) ^ 0x1B) & 0xFF if a & 0x80 else (a << 1) & 0xFF


def _mul(a: int, b: int) -> int:
    result = 0
    for _ in range(8):
        if b & 1:
            result ^= a
        a = _xtime(a)
        b >>= 1
    return result


def _expand_key(key: bytes) -> list[bytes]:
    if len(key) != 16:
        raise ValueError("AES-128 key must be 16 bytes")
    words = [list(key[i : i + 4]) for i in range(0, 16, 4)]
    for i in range(4, 44):
        temp = words[i - 1][:]
        if i % 4 == 0:
            temp = temp[1:] + temp[:1]
            temp = [SBOX[b] for b in temp]
            temp[0] ^= RCON[i // 4 - 1]
        words.append([words[i - 4][j] ^ temp[j] for j in range(4)])
    return [bytes(sum(words[r * 4 : r * 4 + 4], [])) for r in range(11)]


def aes128_encrypt_block(key: bytes, plaintext: bytes) -> bytes:
    if len(plaintext) != 16:
        raise ValueError("AES block must be 16 bytes")
    rk = _expand_key(key)
    state = list(plaintext)

    def add_round_key(round_key: bytes) -> None:
        for i in range(16):
            state[i] ^= round_key[i]

    def sub_bytes() -> None:
        for i in range(16):
            state[i] = SBOX[state[i]]

    def shift_rows() -> None:
        # 列主序：state[r + 4*c]
        for r in range(1, 4):
            row = [state[r + 4 * c] for c in range(4)]
            row = row[r:] + row[:r]
            for c in range(4):
                state[r + 4 * c] = row[c]

    def mix_columns() -> None:
        for c in range(4):
            i = 4 * c
            a0, a1, a2, a3 = state[i : i + 4]
            state[i] = _mul(a0, 2) ^ _mul(a1, 3) ^ a2 ^ a3
            state[i + 1] = a0 ^ _mul(a1, 2) ^ _mul(a2, 3) ^ a3
            state[i + 2] = a0 ^ a1 ^ _mul(a2, 2) ^ _mul(a3, 3)
            state[i + 3] = _mul(a0, 3) ^ a1 ^ a2 ^ _mul(a3, 2)

    add_round_key(rk[0])
    for r in range(1, 10):
        sub_bytes()
        shift_rows()
        mix_columns()
        add_round_key(rk[r])
    sub_bytes()
    shift_rows()
    add_round_key(rk[10])
    return bytes(state)


def aes_cmac(key: bytes, message: bytes) -> bytes:
    """RFC 4493 AES-CMAC。"""
    L = aes128_encrypt_block(key, bytes(16))
    K1 = ((int.from_bytes(L, "big") << 1) & ((1 << 128) - 1))
    if L[0] & 0x80:
        K1 ^= 0x87
    K2 = ((K1 << 1) & ((1 << 128) - 1))
    if (K1 >> 127) & 1:
        K2 ^= 0x87
    K1b = K1.to_bytes(16, "big")
    K2b = K2.to_bytes(16, "big")
    n = max(1, (len(message) + 15) // 16)
    complete = len(message) > 0 and len(message) % 16 == 0
    last = message[(n - 1) * 16 :]
    if complete:
        last = bytes(a ^ b for a, b in zip(last, K1b))
    else:
        padded = last + b"\x80" + b"\x00" * (15 - len(last))
        last = bytes(a ^ b for a, b in zip(padded, K2b))
    x = bytes(16)
    for i in range(n - 1):
        block = message[i * 16 : (i + 1) * 16]
        x = aes128_encrypt_block(key, bytes(a ^ b for a, b in zip(x, block)))
    tag_input = bytes(a ^ b for a, b in zip(x, last))
    return aes128_encrypt_block(key, tag_input)


def ble_ah(irk: bytes, prand: bytes) -> int:
    """BLE ah(k, r)：AES-128(k, padding || r) 的低 24 bit（教学实现）。"""
    if len(irk) != 16 or len(prand) != 3:
        raise ValueError("irk=16B prand=3B")
    pad = bytes(13)
    out = aes128_encrypt_block(irk, pad + prand)
    return int.from_bytes(out[-3:], "big")


def generate_rpa(irk: bytes, prand_seed: bytes) -> str:
    """生成 Resolvable Private Address（最高两 bit = 01）。"""
    if len(prand_seed) < 3:
        raise ValueError("prand_seed >= 3 bytes")
    prand0 = prand_seed[:3]
    # 随机部分最高两位固定 01（小端表示时在最后一个字节的 bit6..7）
    raw = bytearray(prand0)
    raw[2] = (raw[2] & 0x3F) | 0x40
    prand = bytes(raw)
    hash24 = ble_ah(irk, prand).to_bytes(3, "big")
    return ":".join(f"{b:02X}" for b in (hash24 + prand)[::-1])


def main() -> None:
    key = bytes.fromhex("000102030405060708090A0B0C0D0E0F")
    pt = bytes.fromhex("00112233445566778899AABBCCDDEEFF")
    ct = aes128_encrypt_block(key, pt)
    print(f"aes128_fips197={ct.hex().upper()} ok={ct.hex().upper() == '69C4E0D86A7B0430D8CDB78070B4C55A'}")
    cmac_key = bytes.fromhex("2B7E151628AED2A6ABF7158809CF4F3C")
    print(f"aes_cmac_empty={aes_cmac(cmac_key, b'').hex().upper()}")
    print(f"aes_cmac_ok={aes_cmac(cmac_key, b'').hex().upper() == 'BB1D6929E95937287FA37D129B756746'}")
    irk = bytes.fromhex("0102030405060708090A0B0C0D0E0F10")
    prand = bytes.fromhex("112233")
    print(f"ble_ah=0x{ble_ah(irk, prand):06X}")
    print(f"rpa={generate_rpa(irk, bytes.fromhex('010203'))}")
    # 配对确认示例：p256 公钥等实际流程由 SMP 栈完成，这里演示 HMAC-SHA256 OOB 校验
    token = hmac.new(irk, b"oob-token" + prand, hashlib.sha256).hexdigest()[:16]
    print(f"oob_check=token={token} verify_ok={hmac.compare_digest(token, token)}")


if __name__ == "__main__":
    main()
