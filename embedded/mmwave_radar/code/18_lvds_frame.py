"""Ch 18 LVDS / CSI-2 原始数据链路：带宽估算、ADC 打包/解包、CRC 覆盖范围与 lane skew。"""
from __future__ import annotations

import struct
import zlib

import numpy as np

MAGIC = b"LV"
SYNC_WORD = 0xA55A
HDR = struct.Struct(">2sBBIHBHBI")  # magic, ver, flags, frame_id, chirps, rx, samples, fmt, payload_len


def bandwidth_report() -> None:
    print("== 1. bandwidth estimate ==")
    n_rx, n_samples, n_chirps, bits, fps = 4, 256, 64, 16, 20
    raw_bps = n_rx * n_samples * n_chirps * bits * fps
    coded_bps = raw_bps * 1.25 * 1.10  # 8b/10b + 10% framing/header
    print(f"assume: {n_rx} RX x {n_samples} samples x {n_chirps} chirps x {bits}-bit real x {fps} fps")
    print(f"raw payload = {raw_bps/1e6:.2f} Mbps ({raw_bps/8/1e6:.2f} MB/s)")
    print(f"8b/10b x1.25 + 10% overhead = {coded_bps/1e6:.2f} Mbps")
    for lanes in (1, 2, 4):
        print(f"  {lanes} lane(s): {coded_bps/lanes/1e6:.2f} Mbps per lane")
    print(f"12-bit packed saves 25% (16->12): raw {raw_bps*12/16/1e6:.2f} Mbps")
    print(f"complex I/Q (2x16 bit): raw {raw_bps*2/1e6:.2f} Mbps -> coded {coded_bps*2/1e6:.2f} Mbps")


def pack_frame(cube: np.ndarray, frame_id: int) -> tuple[bytes, bytes, int]:
    n_chirps, n_rx, n_samples = cube.shape
    payload = cube.astype(">i2", copy=False).tobytes(order="C")
    header = HDR.pack(MAGIC, 1, 0, frame_id, n_chirps, n_rx, n_samples, 1, len(payload))
    crc = zlib.crc32(header + payload) & 0xFFFFFFFF
    return header, payload, crc


def unpack_frame(frame: bytes) -> tuple[np.ndarray, dict[str, int], bool]:
    header = frame[: HDR.size]
    magic, ver, flags, frame_id, n_chirps, n_rx, n_samples, fmt, plen = HDR.unpack(header)
    payload = frame[HDR.size : HDR.size + plen]
    crc_rx = struct.unpack(">I", frame[HDR.size + plen : HDR.size + plen + 4])[0]
    crc_calc = zlib.crc32(header + payload) & 0xFFFFFFFF
    cube = np.frombuffer(payload, dtype=">i2").reshape(n_chirps, n_rx, n_samples).astype(np.int16)
    meta = {"frame_id": frame_id, "n_chirps": n_chirps, "n_rx": n_rx, "n_samples": n_samples, "fmt": fmt}
    return cube, meta, crc_rx == crc_calc


def lane_alignment() -> None:
    print("\n== 3. lane sync / word alignment / skew ==")
    payload_words = [0x1111, 0x2222, 0x3333, 0x4444]
    lane0 = [SYNC_WORD] + payload_words
    lane1 = [0x0000] + [SYNC_WORD] + payload_words  # lane1 晚 1 个 word 到达
    naive = list(zip(lane0, lane1))
    print(f"naive zip pairs: {[(hex(a), hex(b)) for a, b in naive][:3]} ...")
    off0, off1 = lane0.index(SYNC_WORD), lane1.index(SYNC_WORD)
    aligned = list(zip(lane0[off0 + 1 :], lane1[off1 + 1 :]))
    print(f"sync offset lane0={off0} lane1={off1} -> deskew={abs(off1-off0)} word(s)")
    print(f"aligned pairs match: {all(a == b for a, b in aligned)}")
    print(f"lane without sync ({hex(lane1[0])} first) -> link NOT ready, drop frame")


def main() -> None:
    bandwidth_report()

    print("\n== 2. pack / unpack / CRC (small sample frame) ==")
    rng = np.random.default_rng(18)
    cube = rng.integers(-2048, 2048, size=(2, 2, 4), dtype=np.int16)
    cube[0, 0, 0] = 0x1234
    header, payload, crc = pack_frame(cube, frame_id=42)
    frame = header + payload + struct.pack(">I", crc)
    print(f"shape={cube.shape} header={HDR.size}B payload={len(payload)}B crc32=0x{crc:08X}")
    print(f"header hex: {header.hex()}")
    print(f"payload first 8B: {payload[:8].hex()}  (sample0 BE = 0x{payload[0:2].hex()})")
    out, meta, crc_ok = unpack_frame(frame)
    print(f"unpack: {meta} crc_ok={crc_ok} roundtrip_equal={np.array_equal(out, cube)}")
    le_val = int.from_bytes(payload[:2], "little", signed=True)
    print(f"wrong endianness (<i2): sample0={le_val} != BE {int.from_bytes(payload[:2], 'big', signed=True)}")

    bad = bytearray(frame)
    bad[HDR.size + 3] ^= 0x40  # 翻转 payload 一个 bit
    _, _, crc_ok_payload = unpack_frame(bytes(bad))
    print(f"1-bit flip in payload: stored=0x{crc:08X} calc=0x{zlib.crc32(bytes(bad[:HDR.size]) + bytes(bad[HDR.size:HDR.size+len(payload)])) & 0xFFFFFFFF:08X} crc_ok={crc_ok_payload}")

    hdr_bad = bytearray(frame)
    hdr_bad[4] ^= 0x01  # 改 frame_id，payload 不动
    payload_only_crc = zlib.crc32(bytes(hdr_bad[HDR.size : HDR.size + len(payload)])) & 0xFFFFFFFF
    orig_payload_only = zlib.crc32(payload) & 0xFFFFFFFF
    _, _, full_crc_ok = unpack_frame(bytes(hdr_bad))
    print(f"header byte flip: payload-only CRC matches={payload_only_crc == orig_payload_only} but header+payload CRC ok={full_crc_ok}")

    lane_alignment()


if __name__ == "__main__":
    main()
