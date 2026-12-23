#!/usr/bin/env python3
"""Ch 17：IMA ADPCM 编解码、压缩比/SNR 与 LC3 帧大小。"""
from __future__ import annotations

import math

import numpy as np

STEP_TABLE = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31,
    34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143,
    157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658,
    724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024,
    3327, 3660, 4026, 4428, 4871, 5358, 5894, 6482, 7130, 7842, 8626, 9489, 10436, 11478, 12626, 13882,
    15274, 16804, 18486, 20338, 22370, 24606, 27062, 29766, 32742, 36014, 39606, 43554, 47906, 52692, 57954, 63744,
    70118, 77118, 84818, 93286, 102598, 112866, 124146, 136566, 150234, 165282, 181806, 199986, 219978, 241986, 266178, 292770,
    322002, 354162, 389550, 428430, 471234, 518346, 570174, 627162, 689994, 758934, 834882,
]
INDEX_TABLE = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8]


def adpcm_encode(samples: list[int]) -> tuple[bytes, bytes]:
    out = bytearray()
    nibbles: list[int] = []
    pred = 0
    index = 0
    for sample in samples:
        step = STEP_TABLE[index]
        diff = sample - pred
        sign = 8 if diff < 0 else 0
        diff = abs(diff)
        code = sign
        if diff >= step:
            code |= 4
            diff -= step
        if diff >= step // 2:
            code |= 2
            diff -= step // 2
        if diff >= step // 4:
            code |= 1
        nibbles.append(code)
        delta = step // 8
        if code & 4:
            delta += step
        if code & 2:
            delta += step // 2
        if code & 1:
            delta += step // 4
        if code & 8:
            pred -= delta
        else:
            pred += delta
        pred = max(-32768, min(32767, pred))
        index = max(0, min(88, index + INDEX_TABLE[code]))
    for i in range(0, len(nibbles), 2):
        hi = nibbles[i] << 4
        lo = nibbles[i + 1] if i + 1 < len(nibbles) else 0
        out.append(hi | lo)
    return bytes(out), bytes([0])


def adpcm_decode(payload: bytes) -> list[int]:
    pred = 0
    index = 0
    result: list[int] = []
    for byte in payload:
        for nibble in (byte >> 4, byte & 0x0F):
            step = STEP_TABLE[index]
            delta = step // 8
            if nibble & 4:
                delta += step
            if nibble & 2:
                delta += step // 2
            if nibble & 1:
                delta += step // 4
            if nibble & 8:
                pred -= delta
            else:
                pred += delta
            pred = max(-32768, min(32767, pred))
            index = max(0, min(88, index + INDEX_TABLE[nibble]))
            result.append(pred)
    return result


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    err = test.astype(np.float64) - ref.astype(np.float64)
    return 10 * math.log10(float(np.mean(ref.astype(np.float64) ** 2)) / float(np.mean(err**2)))


def main() -> None:
    fs = 8_000
    t = np.arange(fs // 2) / fs
    x = np.round(0.6 * 32767 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    enc, _ = adpcm_encode(x.tolist())
    dec = np.array(adpcm_decode(enc)[: len(x)], dtype=np.int16)
    print(f"IMA ADPCM: samples={len(x)} pcm_bytes={x.nbytes} adpcm_bytes={len(enc)} ratio={x.nbytes/len(enc):.1f}:1")
    print(f"bitrate@8kHz={len(enc)*8/(len(x)/fs)/1000:.0f} kbps SNR={snr_db(x.astype(float), dec.astype(float)):.2f} dB max_err={int(np.max(np.abs(x.astype(int)-dec.astype(int))))}")
    print("LC3 10ms frame sizes (bitrate*frame_ms/8):")
    for kbps in (24, 32, 48, 64, 96, 124, 160):
        print(f"  {kbps:>3} kbps -> {kbps*10//8:>3} B/frame (10ms @48kHz = 480 samples)")


if __name__ == "__main__":
    main()
