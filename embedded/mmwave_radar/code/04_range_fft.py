"""Ch 04 距离维处理：DC offset、Hann 窗 range FFT、窗函数对比与零填充。"""
from __future__ import annotations

import numpy as np

C = 299_792_458.0
B_HZ = 1e9
TC_S = 40e-6
FS_HZ = 10e6
N = 400
SLOPE = B_HZ / TC_S
T = np.arange(N) / FS_HZ
BIN_M = C * FS_HZ / (2 * SLOPE * N)
RANGE_RES_M = C / (2 * B_HZ)
MAX_RANGE_M = C * FS_HZ / (4 * SLOPE)


def target_beat(targets: list[tuple[float, float]], dc: float, noise: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    beat = np.full(N, dc)
    for r_m, amp in targets:
        beat += amp * np.cos(2 * np.pi * (2 * SLOPE * r_m / C) * T)
    if noise:
        beat += rng.normal(0.0, noise, size=N)
    return beat


def top_peaks(mag: np.ndarray, k: int, skip_low: int = 3) -> list[int]:
    peaks = [
        i
        for i in range(max(1, skip_low), mag.size - 1)
        if mag[i] > mag[i - 1] and mag[i] > mag[i + 1]
    ]
    return sorted(sorted(peaks, key=lambda i: mag[i], reverse=True)[:k])


def part_targets() -> None:
    print("== DC offset 与两目标 range FFT ==")
    beat = target_beat([(9.0, 1.0), (10.2, 0.5)], dc=1.5, noise=0.01, seed=4)
    raw = np.abs(np.fft.rfft(beat))
    print(f"raw_argmax_bin={int(np.argmax(raw))} (DC 把 0 m 顶成假峰，mag={raw[0]:.1f})")

    beat_ac = beat - beat.mean()
    M = np.abs(np.fft.rfft(beat_ac * np.hanning(N)))
    M[:3] = 0.0
    for i in sorted(top_peaks(M, 2)):
        print(f"peak_bin={i:3d} freq={i*FS_HZ/N/1e6:.3f} MHz range={i*BIN_M:.2f} m mag={M[i]:.1f}")
    print(f"bin_spacing={BIN_M:.4f} m range_res={RANGE_RES_M:.4f} m max_range={MAX_RANGE_M:.2f} m")


def window_metrics(w: np.ndarray, null_bins: int) -> tuple[float, float, float]:
    n = np.arange(N)
    on_grid = np.abs(np.fft.fft(w * np.exp(2j * np.pi * 40 * n / N), n=N))
    off_bin = np.abs(np.fft.fft(w * np.exp(2j * np.pi * 40.5 * n / N), n=N))
    over = np.abs(np.fft.fft(w * np.exp(2j * np.pi * 40.5 * n / N), n=N * 16))
    peak = int(np.argmax(over))
    peak_v = over[peak]
    lo = peak
    while lo > 0 and over[lo - 1] >= peak_v / np.sqrt(2.0):
        lo -= 1
    hi = peak
    while hi < over.size - 1 and over[hi + 1] >= peak_v / np.sqrt(2.0):
        hi += 1
    width_bins = (hi - lo + 1) / 16.0
    guard = null_bins * 16
    mask = np.ones(over.size, dtype=bool)
    mask[max(0, peak - guard) : min(over.size, peak + guard + 1)] = False
    psl_db = 20 * np.log10(over[mask].max() / peak_v)
    scallop_db = 20 * np.log10(off_bin.max() / np.sum(w))
    return width_bins, psl_db, scallop_db


def part_windows() -> None:
    print("== 窗函数对比（单音 0.5 bin 偏置，16x 过采样测连续响应）==")
    cases = [
        ("rect", np.ones(N), 1),
        ("hann", np.hanning(N), 2),
        ("blackman", np.blackman(N), 3),
    ]
    print(f"{'window':<9} {'3dB_width_bins':>14} {'3dB_width_m':>11} {'PSL_dB':>8} {'scallop_dB':>10}")
    for name, w, null_bins in cases:
        width_bins, psl_db, scallop_db = window_metrics(w, null_bins)
        print(
            f"{name:<9} {width_bins:14.2f} {width_bins*BIN_M:11.3f} "
            f"{psl_db:8.2f} {scallop_db:10.2f}"
        )


def part_zero_pad() -> None:
    print("== 零填充：峰位置更细，物理分辨率不变 ==")
    r_m = 9.04
    tone = np.cos(2 * np.pi * (2 * SLOPE * r_m / C) * T)
    w = np.hanning(N)
    for nfft in (N, N * 8):
        mag = np.abs(np.fft.rfft(tone * w, n=nfft))
        peak = int(np.argmax(mag))
        f_peak = peak * FS_HZ / nfft
        est = C * f_peak / (2 * SLOPE)
        print(
            f"nfft={nfft:4d} bin_spacing={BIN_M*N/nfft:.4f} m "
            f"peak_bin={peak:4d} range_est={est:.3f} m peak_mag={mag[peak]:.1f}"
        )


def part_clipping() -> None:
    print("== ADC 削顶（clip ±0.8）对距离谱的影响 ==")
    beat = target_beat([(9.0, 1.0), (10.2, 0.5)], dc=0.05, noise=0.01, seed=4)
    clipped = np.clip(beat, -0.8, 0.8)
    results = {}
    for name, sig in (("clean", beat), ("clip", clipped)):
        mag = np.abs(np.fft.rfft((sig - sig.mean()) * np.hanning(N)))
        mag[:3] = 0.0
        results[name] = (mag, int(np.argmax(mag)))
    clean_mag, clean_peak = results["clean"]
    clip_mag, clip_peak = results["clip"]
    spurious = [
        i
        for i in range(3, clip_mag.size - 1)
        if clip_mag[i] > clip_mag[i - 1]
        and clip_mag[i] > clip_mag[i + 1]
        and abs(i - clean_peak) > 6
        and abs(i - 68) > 3
    ]
    sp = max(spurious, key=lambda i: clip_mag[i]) if spurious else -1
    print(
        f"clean_peak: bin={clean_peak} mag={clean_mag[clean_peak]:.1f} "
        f"noise_med={np.median(clean_mag[100:]):.2f}"
    )
    print(
        f"clip_peak:  bin={clip_peak} mag={clip_mag[clip_peak]:.1f} "
        f"noise_med={np.median(clip_mag[100:]):.2f}"
    )
    if sp >= 0:
        print(f"clip_spurious: bin={sp} range={sp * BIN_M:.2f} m mag={clip_mag[sp]:.1f}")


if __name__ == "__main__":
    part_targets()
    part_windows()
    part_zero_pad()
    part_clipping()
