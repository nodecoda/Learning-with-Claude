#!/usr/bin/env python3
"""Practice C：音频帧、抖动重排、抖動缓冲与丢包隐藏（PLC）。"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("codec17", Path(__file__).with_name("17_audio_codec.py"))
assert _spec and _spec.loader
_codec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_codec)
adpcm_encode = _codec.adpcm_encode
adpcm_decode = _codec.adpcm_decode

FS = 16_000
FRAME_MS = 20
FRAME_N = FS * FRAME_MS // 1000  # 320 samples
BUFFER_DEPTH = 3  # 预缓冲 3 帧 = 60ms


def make_signal(frames: int) -> np.ndarray:
    n = frames * FRAME_N
    t = np.arange(n) / FS
    return 0.45 * np.sin(2 * np.pi * 440 * t) + 0.25 * np.sin(2 * np.pi * 880 * t)


def encode_frame(frame: np.ndarray) -> bytes:
    """单帧独立 ADPCM 编码；真实流式 codec 也可能每帧重置以抗丢包。"""
    pcm = np.clip(np.round(frame * 32767), -32768, 32767).astype(np.int16)
    payload, _ = adpcm_encode(pcm.tolist())
    return payload


def decode_frame(payload: bytes, n_samples: int = FRAME_N) -> np.ndarray:
    pcm = np.array(adpcm_decode(payload)[:n_samples], dtype=np.int16)
    return pcm.astype(np.float64) / 32768.0


def simulate_channel(frames: list[np.ndarray], drop: set[int], jitter: list[int]) -> list[tuple[int, int, np.ndarray]]:
    """返回 (到达时隙, 序号, 帧)。jitter[i] 表示第 i 帧晚到 i+jitter 个时隙。"""
    arrivals: list[tuple[int, int, np.ndarray]] = []
    for seq, frame in enumerate(frames):
        if seq in drop:
            continue
        arrival = seq + (jitter[seq % len(jitter)] if jitter else 0)
        arrivals.append((arrival, seq, frame))
    return arrivals


def jitter_playout(
    arrivals: list[tuple[int, int, np.ndarray]],
    n_frames: int,
    depth: int = BUFFER_DEPTH,
    mode: str = "fade",
) -> tuple[np.ndarray, int]:
    ordered = sorted(arrivals, key=lambda x: (x[0], x[1]))
    buffered: dict[int, np.ndarray] = {}
    out: list[np.ndarray] = []
    prev = np.zeros(FRAME_N)
    underruns = 0
    idx = 0
    for play_t in range(depth, depth + n_frames):
        # 把截至当前时隙到达的包全部放进按序号索引的缓冲区
        while idx < len(ordered) and ordered[idx][0] <= play_t:
            _, seq, frame = ordered[idx]
            buffered[seq] = frame
            idx += 1
        seq = play_t - depth
        frame = buffered.pop(seq, None)
        if frame is None:
            underruns += 1
            if mode == "zero":
                out.append(np.zeros(FRAME_N))
            elif mode == "repeat":
                out.append(prev.copy())
            else:
                out.append(prev * np.linspace(1.0, 0.0, FRAME_N))
        else:
            prev = frame
            out.append(frame)
    return np.concatenate(out), underruns


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    n = min(len(ref), len(test))
    err = test[:n] - ref[:n]
    return 10 * math.log10(float(np.mean(ref[:n] ** 2)) / max(1e-12, float(np.mean(err**2))))


def run_pipeline(drop: set[int] | None = None, depth: int = BUFFER_DEPTH) -> dict:
    if drop is None:
        drop = {5, 6, 17}
    frames = 25
    src = make_signal(frames)
    chunks = [src[i * FRAME_N : (i + 1) * FRAME_N].copy() for i in range(frames)]
    arrivals = simulate_channel(chunks, drop, [0, 1, 0, 0, 2])
    results = {}
    for mode in ("zero", "repeat", "fade"):
        y, underruns = jitter_playout(arrivals, frames, depth=depth, mode=mode)
        results[mode] = (snr_db(src, y), underruns)
    adpcm_sizes = [len(encode_frame(c)) for c in chunks]
    codec_y = np.concatenate([decode_frame(encode_frame(c)) for c in chunks])
    return {
        "fs": FS,
        "frame_ms": FRAME_MS,
        "frames": frames,
        "pcm_bytes": int(src.size * 2),
        "adpcm_bytes": sum(adpcm_sizes),
        "codec_snr": snr_db(src, codec_y),
        "dropped": sorted(drop),
        "jitter_depth": depth,
        "zero_snr": results["zero"][0],
        "repeat_snr": results["repeat"][0],
        "fade_snr": results["fade"][0],
        "underruns": results["fade"][1],
        "jitter_ms": depth * FRAME_MS,
        "latency_ms": (depth + 1) * FRAME_MS,
    }


def main() -> None:
    r = run_pipeline()
    print(f"audio: fs={r['fs']} frame_ms={r['frame_ms']} frames={r['frames']} pcm_bytes={r['pcm_bytes']} adpcm_bytes={r['adpcm_bytes']} ratio={r['pcm_bytes']/r['adpcm_bytes']:.1f}:1")
    print(f"codec: frame-independent IMA ADPCM SNR={r['codec_snr']:.2f} dB (每帧重置状态，便于丢包恢复)")
    print(f"channel: dropped={r['dropped']} jitter_depth={r['jitter_depth']} underruns={r['underruns']} jitter_ms={r['jitter_ms']} total_latency_ms={r['latency_ms']}")
    print(f"plc: zero_snr={r['zero_snr']:.2f} dB repeat_snr={r['repeat_snr']:.2f} dB fade_snr={r['fade_snr']:.2f} dB")
    print("note: 播放端先按序号重排再播放；零填充 SNR 可能不差但会有 click，fade/repeat 更重听感；真实 PLC 用基音延拓/舒适噪声")


if __name__ == "__main__":
    main()
