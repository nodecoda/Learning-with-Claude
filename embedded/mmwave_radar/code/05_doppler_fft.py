"""Ch 05 速度维处理：range-Doppler 2D FFT、速度模糊、TDM MIMO 相位与窗函数。"""
from __future__ import annotations

import numpy as np

C = 299_792_458.0
FC = 77e9
LAMBDA = C / FC
B_HZ = 1e9
TC_S = 40e-6
FS_HZ = 10e6
N = 400
SLOPE = B_HZ / TC_S
N_CHIRP = 64
T_FRAME = N_CHIRP * TC_S

RANGE_BIN_M = C * FS_HZ / (2 * SLOPE * N)
V_RES = LAMBDA / (2 * T_FRAME)
V_MAX = LAMBDA / (4 * TC_S)
T_FAST = np.arange(N) / FS_HZ


def simulate_beat(
    targets: list[tuple[float, float, float]],
    n_chirp: int = N_CHIRP,
    noise: float = 0.02,
    dc: float = 0.15,
    seed: int = 1,
) -> np.ndarray:
    """返回实数 beat 数据矩阵 (n_chirp, N)。v>0 表示目标远离雷达（距离增大）。"""
    rng = np.random.default_rng(seed)
    m = np.arange(n_chirp)[:, None]
    t = T_FAST[None, :]
    beat = np.full((n_chirp, N), dc, dtype=float)
    for r_m, v_mps, amp in targets:
        f_beat = 2.0 * SLOPE * r_m / C
        slow_phase = 4.0 * np.pi * v_mps * m * TC_S / LAMBDA
        beat += amp * np.cos(2.0 * np.pi * f_beat * t + slow_phase)
    if noise:
        beat += rng.normal(0.0, noise, size=beat.shape)
    return beat


def process_range_doppler(
    beat: np.ndarray,
    fast_win: bool = True,
    slow_win: bool = True,
    use_ifft: bool = False,
) -> np.ndarray:
    """per-chirp 去 DC → 距离 FFT → 慢时间 FFT → fftshift。返回复数 RD map。"""
    x = beat - beat.mean(axis=1, keepdims=True)
    if fast_win:
        x = x * np.hanning(N)[None, :]
    rd = np.fft.rfft(x, axis=1)
    if slow_win:
        rd = rd * np.hanning(beat.shape[0])[:, None]
    op = np.fft.ifft if use_ifft else np.fft.fft
    rd = op(rd, axis=0)
    return np.fft.fftshift(rd, axes=0)


def quad_offset(y_m: float, y_0: float, y_p: float) -> float:
    denom = y_m - 2.0 * y_0 + y_p
    if abs(denom) < 1e-12:
        return 0.0
    return float(0.5 * (y_m - y_p) / denom)


def find_peaks_2d(
    mag: np.ndarray, threshold_ratio: float = 0.15, nms_r: int = 2, nms_d: int = 2
) -> list[tuple[int, int, float]]:
    nr, nd = mag.shape
    thresh = mag.max() * threshold_ratio
    cand: list[tuple[int, int, float]] = []
    for r in range(1, nr - 1):
        for d in range(1, nd - 1):
            v = mag[r, d]
            if v < thresh:
                continue
            patch = mag[max(0, r - 1) : r + 2, max(0, d - 1) : d + 2]
            if v >= patch.max():
                cand.append((r, d, float(v)))
    cand.sort(key=lambda x: x[2], reverse=True)
    picked: list[tuple[int, int, float]] = []
    for r, d, v in cand:
        if all(abs(r - pr) > nms_r or abs(d - pd) > nms_d for pr, pd, _ in picked):
            picked.append((r, d, v))
    return picked


def peak_to_range_velocity(mag: np.ndarray, r: int, d: int) -> tuple[float, float]:
    nr, nd = mag.shape
    lm = np.log(np.clip(mag, 1e-12, None))
    dr = 0.0
    if 0 < r < nr - 1:
        dr = quad_offset(lm[r - 1, d], lm[r, d], lm[r + 1, d])
    dd = 0.0
    if 0 < d < nd - 1:
        dd = quad_offset(lm[r, d - 1], lm[r, d], lm[r, d + 1])
    f_bin = r + dr
    k_dop = (d + dd) - nd // 2
    return f_bin * RANGE_BIN_M, k_dop * V_RES


def part_rd_map() -> None:
    print("== range-Doppler map（3 目标：15m +8m/s, 24m -12m/s, 24m +5m/s）==")
    targets = [(15.0, 8.0, 1.0), (24.0, -12.0, 0.8), (24.0, 5.0, 0.6)]
    beat = simulate_beat(targets, seed=7)
    rd = process_range_doppler(beat)
    mag = np.abs(rd).T  # (range_bin, doppler_bin)
    peaks = find_peaks_2d(mag, threshold_ratio=0.12)
    print(f"rd_shape={mag.shape}  range_bin={RANGE_BIN_M:.4f} m  v_bin={V_RES:.4f} m/s")
    print(f"v_max_single_tx={V_MAX:.2f} m/s ({V_MAX*3.6:.1f} km/h)")
    for i, (r, d, _m) in enumerate(peaks[:5], 1):
        rng_est, v_est = peak_to_range_velocity(mag, r, d)
        print(
            f"peak{i}: r_bin={r:3d} d_bin={d:2d} range={rng_est:6.2f} m "
            f"v={v_est:+7.2f} m/s mag={mag[r, d]:6.1f}"
        )
    # 符号约定：同一数据用 IFFT 处理会翻转多普勒符号
    rd_ifft = process_range_doppler(beat, use_ifft=True)
    mag_i = np.abs(rd_ifft).T
    peaks_i = find_peaks_2d(mag_i, threshold_ratio=0.12)
    r0, d0, _ = peaks_i[0]
    _, v_ifft = peak_to_range_velocity(mag_i, r0, d0)
    print(f"same_data_with_ifft_first_peak_v={v_ifft:+.2f} m/s (符号翻转)")


def part_resolution_ambiguity() -> None:
    print("== 速度分辨率、盲速与 TDM 折中 ==")
    print(f"single-TX: n_chirp={N_CHIRP} T_frame={T_FRAME*1e3:.2f} ms v_res={V_RES:.3f} m/s v_max={V_MAX:.2f} m/s")
    for n_tx in (2, 3, 4):
        n_loops = 64 // n_tx
        t_eff = n_tx * TC_S
        t_frame = n_loops * t_eff
        v_res = LAMBDA / (2.0 * t_frame)
        v_max = LAMBDA / (4.0 * t_eff)
        print(
            f"TDM {n_tx}TX ({n_loops} loops): T_frame={t_frame*1e3:.2f} ms "
            f"v_res={v_res:.3f} m/s v_max={v_max:.2f} m/s ({v_max*3.6:.1f} km/h)"
        )

    # 高速目标在单 TX 下发生速度模糊
    v_true = 30.0
    beat = simulate_beat([(18.0, v_true, 1.0)], seed=3)
    mag = np.abs(process_range_doppler(beat)).T
    peaks = find_peaks_2d(mag, threshold_ratio=0.2)
    r, d, _ = peaks[0]
    _, v_alias = peak_to_range_velocity(mag, r, d)
    wrapped = ((v_true + V_MAX) % (2.0 * V_MAX)) - V_MAX
    print(f"v_true={v_true:+.2f} m/s -> aliased_est={v_alias:+.2f} m/s (analytic_wrap={wrapped:+.2f})")


def part_tdm_phase() -> None:
    print("== TDM MIMO 多普勒相位偏移与补偿（v=+10 m/s, Tc=40us）==")
    v = 10.0
    dphi = 4.0 * np.pi * v * TC_S / LAMBDA
    print(f"dphi_per_one_chirp={dphi:.4f} rad ({np.degrees(dphi):.2f} deg)")
    n_loops = 32
    m_loop = np.arange(n_loops)[:, None]
    # 一个 loop 内：chirp 0 由 TX0 发，chirp 1 由 TX1 发，二者相差 1 个 Tc
    phase_tx0 = 4.0 * np.pi * v * (2.0 * m_loop) * TC_S / LAMBDA
    phase_tx1 = 4.0 * np.pi * v * (2.0 * m_loop + 1.0) * TC_S / LAMBDA
    diff = np.angle(np.exp(1j * (phase_tx1 - phase_tx0)))
    dphi_est = float(np.mean(diff))
    corrected = phase_tx1 - dphi_est
    residual = float(np.max(np.abs(np.angle(np.exp(1j * (corrected - phase_tx0))))))
    print(f"tx1_minus_tx0_phase_mean={np.degrees(dphi_est):+.2f} deg  residual_after_comp={np.degrees(residual):.3e} deg")


def window_metrics(w: np.ndarray, guard_bins: float, tone_k: float = 10.5) -> tuple[float, float, float]:
    n_chirp = w.size
    m = np.arange(n_chirp)
    tone = np.exp(1j * 2.0 * np.pi * tone_k * m / n_chirp)
    nfft = 1024
    spec = np.abs(np.fft.fftshift(np.fft.fft(tone * w, n=nfft)))
    peak_idx = int(np.argmax(spec))
    peak = spec[peak_idx]
    half = peak / np.sqrt(2.0)
    lo = peak_idx
    while lo > 0 and spec[lo - 1] >= half:
        lo -= 1
    hi = peak_idx
    while hi < nfft - 1 and spec[hi + 1] >= half:
        hi += 1
    width_bins = (hi - lo + 1) * n_chirp / nfft
    guard = int(round(guard_bins * nfft / n_chirp))
    mask = np.ones(nfft, dtype=bool)
    mask[max(0, peak_idx - guard) : min(nfft, peak_idx + guard + 1)] = False
    psl_db = 20.0 * np.log10(spec[mask].max() / peak)
    coarse = np.abs(np.fft.fft(tone * w))  # 64 点 FFT 网格上的峰 -> scalloping loss
    loss_db = 20.0 * np.log10(coarse.max() / np.sum(w))
    return width_bins, psl_db, loss_db


def part_windows() -> None:
    print("== Doppler 窗函数对比（单音 10.5 bin，1024 点过采样）==")
    print(f"{'window':<9} {'3dB_width_bins':>14} {'PSL_dB':>8} {'offbin_loss_dB':>14}")
    for name, w, guard in (
        ("rect", np.ones(N_CHIRP), 1.0),
        ("hann", np.hanning(N_CHIRP), 2.0),
        ("hamming", np.hamming(N_CHIRP), 2.0),
        ("blackman", np.blackman(N_CHIRP), 3.0),
    ):
        width, psl, loss = window_metrics(w, guard)
        print(f"{name:<9} {width:14.2f} {psl:8.2f} {loss:14.2f}")


if __name__ == "__main__":
    part_rd_map()
    part_resolution_ambiguity()
    part_tdm_phase()
    part_windows()
