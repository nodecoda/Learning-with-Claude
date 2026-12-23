"""Practice A 参考实现：FMCW 信号处理链（仿真 → range/Doppler/CFAR/angle → detections）。

固定参数与 Ch 03–07 一致：77 GHz、B=1 GHz、Tc=40 us、Fs=10 MHz、
N_range=256、N_chirp=64、1TX×4RX ULA（d=λ/2）。所有量走真实仿真，
无硬件依赖。

跑法：
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_a_radar.py
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_a_radar.py --scenario dual
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_a_radar.py --scenario demo --export /tmp/frame.bin
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- 雷达参数
C = 299_792_458.0
FC_HZ = 77e9
LAMBDA_M = C / FC_HZ
B_HZ = 1e9
TC_S = 40e-6
FS_HZ = 10e6

N_RANGE = 256
N_CHIRP = 64
N_RX = 4
D_LAMBDA = 0.5

SLOPE_HZ_S = B_HZ / TC_S
RANGE_BIN_M = C * FS_HZ / (2.0 * SLOPE_HZ_S * N_RANGE)
RANGE_RES_M = C / (2.0 * B_HZ)
MAX_RANGE_M = C * FS_HZ / (4.0 * SLOPE_HZ_S)
R_BINS = N_RANGE // 2 + 1
V_RES_MPS = LAMBDA_M / (2.0 * N_CHIRP * TC_S)
V_MAX_MPS = LAMBDA_M / (4.0 * TC_S)
T_FRAME_S = N_CHIRP * TC_S

NFFT_ANGLE = 256
CFAR_GUARD = (2, 2)
CFAR_TRAIN = (4, 6)
CFAR_N_TRAIN = (2 * (CFAR_GUARD[0] + CFAR_TRAIN[0]) + 1) * (2 * (CFAR_GUARD[1] + CFAR_TRAIN[1]) + 1) - (2 * CFAR_GUARD[0] + 1) * (2 * CFAR_GUARD[1] + 1)
DEFAULT_PFA = 1e-5
NOISE_SIGMA = 0.02
DC_OFFSET = 0.06
DEFAULT_SEED = 7

W_RANGE = np.blackman(N_RANGE)
W_CHIRP = np.blackman(N_CHIRP)
R_TICKS = np.arange(N_RANGE) / FS_HZ
M_TICKS = np.arange(N_CHIRP)
RX_POS = np.arange(N_RX) * D_LAMBDA


@dataclass(frozen=True)
class Target:
    """单个点目标：距离 m、径向速度 m/s（正=远离）、方位角 deg、回波幅度。"""

    range_m: float
    velocity_mps: float
    angle_deg: float
    amplitude: float


SCENARIOS: dict[str, tuple[Target, ...]] = {
    "demo": (
        Target(8.0, 7.0, -12.0, 0.28),
        Target(14.0, -5.0, 20.0, 0.25),
        Target(22.0, 4.0, 4.0, 0.22),
    ),
    "single": (Target(9.0, 7.0, 12.0, 0.40),),
    "dual": (
        Target(8.0, 4.0, -15.0, 0.30),
        Target(9.2, 4.0, 18.0, 0.28),
    ),
    "velocity": (
        Target(10.0, 8.0, -10.0, 0.30),
        Target(18.0, -5.0, 15.0, 0.30),
    ),
    "alias": (Target(12.0, 30.0, 0.0, 0.40),),
    "noise": (),
    "weak": (Target(12.0, 6.0, 10.0, 0.001),),
}


# ---------------------------------------------------------------- 仿真
def simulate_frame(
    targets: tuple[Target, ...] | list[Target],
    *,
    noise_sigma: float = NOISE_SIGMA,
    dc_offset: float = DC_OFFSET,
    seed: int = DEFAULT_SEED,
    n_rx: int = N_RX,
    n_chirp: int = N_CHIRP,
    n_range: int = N_RANGE,
) -> np.ndarray:
    """生成一帧实采样 beat 数据，形状 (n_rx, n_chirp, n_range)，范围 [-1, 1]。

    每个目标：cos(2π f_b t + 4π v m Tc/λ + 2π n d sinθ/λ)。
    正速度（远离）在慢时间产生正相位斜率，经 FFT 落在正 Doppler 半边。
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_range) / FS_HZ
    m = np.arange(n_chirp, dtype=float)
    n = np.arange(n_rx, dtype=float)
    frame = np.full((n_rx, n_chirp, n_range), dc_offset, dtype=float)
    for tgt in targets:
        f_beat = 2.0 * SLOPE_HZ_S * tgt.range_m / C
        slow = 4.0 * np.pi * tgt.velocity_mps * m * TC_S / LAMBDA_M
        spatial = 2.0 * np.pi * n * D_LAMBDA * math.sin(math.radians(tgt.angle_deg))
        phase = 2.0 * np.pi * f_beat * t[None, :] + slow[:, None] + spatial[:, None, None]
        frame += tgt.amplitude * np.cos(phase)
    if noise_sigma:
        frame += rng.normal(0.0, noise_sigma, size=frame.shape)
    return np.clip(frame, -1.0, 1.0)


# ---------------------------------------------------------------- 距离/多普勒维
def range_doppler_map(frame: np.ndarray) -> np.ndarray:
    """per-chirp 去 DC → Hann range FFT → Hann Doppler FFT + fftshift。

    返回复数 RD map，形状 (n_rx, R_BINS, n_chirp)，Doppler 索引 0..N/2-1 为负、
    N/2 为零、N/2+1..N-1 为正。
    """
    x = frame - frame.mean(axis=2, keepdims=True)
    x = x * W_RANGE[None, None, :]
    rfft = np.fft.rfft(x, axis=2)                     # (rx, chirp, range_bin)
    rfft = rfft * W_CHIRP[None, :, None]
    rd = np.fft.fft(rfft, axis=1)                     # Doppler FFT
    rd = np.fft.fftshift(rd, axes=1)                  # 0 Hz 移到 N/2
    return np.transpose(rd, (0, 2, 1))                # (rx, range_bin, doppler_bin)


def power_map(rd: np.ndarray) -> np.ndarray:
    """对 RX 做非相干积分：sum_rx |RD|²，形状 (R_BINS, n_chirp)。"""
    return np.sum(np.abs(rd) ** 2, axis=0)


# ---------------------------------------------------------------- CFAR
def cfar_alpha(pfa: float, n_train: int = CFAR_N_TRAIN) -> float:
    return n_train * (pfa ** (-1.0 / n_train) - 1.0)


def cfar_2d_ca(
    power: np.ndarray,
    *,
    guard: tuple[int, int] = CFAR_GUARD,
    train: tuple[int, int] = CFAR_TRAIN,
    pfa: float = DEFAULT_PFA,
) -> tuple[np.ndarray, np.ndarray, float]:
    """2D CA-CFAR（valid 边缘：只检测拥有完整训练窗的内部 cell）。

    返回 (det_mask, noise_map, alpha)。noise_map 在边缘为 0。
    """
    R, D = power.shape
    gr, gd = guard
    tr, td = train
    off_r, off_d = gr + tr, gd + td
    n_train = (2 * off_r + 1) * (2 * off_d + 1) - (2 * gr + 1) * (2 * gd + 1)
    alpha = cfar_alpha(pfa, n_train)
    I = np.zeros((R + 1, D + 1), dtype=float)
    I[1:, 1:] = np.cumsum(np.cumsum(power, axis=0), axis=1)
    det = np.zeros((R, D), dtype=bool)
    noise = np.zeros((R, D), dtype=float)
    dd = np.arange(off_d, D - off_d)
    if dd.size == 0 or R - 2 * off_r <= 0:
        return det, noise, alpha
    for r in range(off_r, R - off_r):
        outer = (I[r + off_r + 1, dd + off_d + 1] - I[r - off_r, dd + off_d + 1]
                 - I[r + off_r + 1, dd - off_d] + I[r - off_r, dd - off_d])
        inner = (I[r + gr + 1, dd + gd + 1] - I[r - gr, dd + gd + 1]
                 - I[r + gr + 1, dd - gd] + I[r - gr, dd - gd])
        est = (outer - inner) / n_train
        noise[r, dd] = est
        det[r, dd] = power[r, dd] > alpha * est
    return det, noise, alpha


def nms_peaks(mask: np.ndarray, power: np.ndarray, win_r: int = 2, win_d: int = 2) -> list[tuple[int, int]]:
    """在 CFAR mask 内取局部最大（同功率按索引小者优先），返回 (r, d) 列表。"""
    R, D = mask.shape
    peaks: list[tuple[int, int]] = []
    for r, d in np.argwhere(mask):
        r, d = int(r), int(d)
        p = power[r, d]
        is_peak = True
        for rr in range(max(0, r - win_r), min(R, r + win_r + 1)):
            for dd in range(max(0, d - win_d), min(D, d + win_d + 1)):
                if (rr == r and dd == d) or not mask[rr, dd]:
                    continue
                pn = power[rr, dd]
                if pn > p or (pn == p and (rr, dd) < (r, d)):
                    is_peak = False
                    break
            if not is_peak:
                break
        if is_peak:
            peaks.append((r, d))
    return peaks


# ---------------------------------------------------------------- 角度与参数估计
def parabolic_offset(ym: float, y0: float, yp: float) -> float:
    """三点二次插值，返回相对中心 bin 的偏移，范围 [-0.5, 0.5]。"""
    den = ym - 2.0 * y0 + yp
    if abs(den) < 1e-15:
        return 0.0
    off = 0.5 * (ym - yp) / den
    return float(np.clip(off, -0.5, 0.5))


def estimate_angle_deg(rd_cell: np.ndarray, d_lambda: float = D_LAMBDA, nfft: int = NFFT_ANGLE) -> float:
    """对单个 range-Doppler cell 的 RX 复数快照做零填充 angle FFT + 二次插值。"""
    spec = np.fft.fftshift(np.fft.fft(rd_cell, n=nfft))
    p = np.abs(spec) ** 2
    k = int(np.argmax(p))
    off = 0.0
    if 0 < k < nfft - 1:
        off = parabolic_offset(float(p[k - 1]), float(p[k]), float(p[k + 1]))
    sin_theta = (k + off - nfft // 2) / (nfft / 2.0) / (2.0 * d_lambda)
    return float(np.degrees(np.arcsin(np.clip(sin_theta, -1.0, 1.0))))


def detect(
    frame: np.ndarray,
    *,
    pfa: float = DEFAULT_PFA,
    guard: tuple[int, int] = CFAR_GUARD,
    train: tuple[int, int] = CFAR_TRAIN,
) -> list[dict]:
    """完整链路：RD map → CFAR → NMS → 距离/速度/角度/SNR 估计。"""
    rd = range_doppler_map(frame)
    power = power_map(rd)
    mask, noise_map, _alpha = cfar_2d_ca(power, guard=guard, train=train, pfa=pfa)
    detections: list[dict] = []
    for r, d in nms_peaks(mask, power):
        y0 = float(power[r, d])
        r_off = 0.0
        if 0 < r < power.shape[0] - 1:
            r_off = parabolic_offset(float(power[r - 1, d]), y0, float(power[r + 1, d]))
        d_off = 0.0
        if 0 < d < power.shape[1] - 1:
            d_off = parabolic_offset(float(power[r, d - 1]), y0, float(power[r, d + 1]))
        range_m = (r + r_off) * RANGE_BIN_M
        k_dop = (d - power.shape[1] // 2) + d_off
        velocity_mps = k_dop * V_RES_MPS
        angle_deg = estimate_angle_deg(rd[:, r, d])
        noise = float(noise_map[r, d])
        snr_db = 10.0 * math.log10(max(y0, 1e-30) / max(noise, 1e-30))
        detections.append({
            "r_bin": r,
            "d_bin": d,
            "range_m": range_m,
            "velocity_mps": velocity_mps,
            "angle_deg": angle_deg,
            "snr_db": snr_db,
        })
    detections.sort(key=lambda x: (x["r_bin"], x["d_bin"]))
    return detections


def scenario_targets(name: str) -> tuple[Target, ...]:
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {', '.join(SCENARIOS)}")
    return SCENARIOS[name]


def export_fixed_input(frame: np.ndarray, path: str | Path) -> None:
    """把 (n_rx, n_chirp, n_range) 帧量化成 Q15 int16 小端二进制，供 C 定点程序读取。"""
    q = np.clip(np.round(frame * 32767.0), -32768, 32767).astype("<i2")
    Path(path).write_bytes(q.tobytes(order="C"))


# ---------------------------------------------------------------- CLI
def _print_result(name: str, detections: list[dict], pfa: float) -> None:
    print(
        f"FRAME scenario={name} rx={N_RX} chirp={N_CHIRP} range={N_RANGE} "
        f"pfa={pfa:.1e} range_bin_m={RANGE_BIN_M:.4f} v_bin_mps={V_RES_MPS:.4f} "
        f"vmax_mps={V_MAX_MPS:.2f} detections={len(detections)}"
    )
    for det in detections:
        print(
            f"DET r_bin={det['r_bin']} d_bin={det['d_bin']} "
            f"range_m={det['range_m']:.3f} velocity_mps={det['velocity_mps']:.3f} "
            f"angle_deg={det['angle_deg']:.2f} snr_db={det['snr_db']:.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Practice A FMCW signal chain (Python reference)")
    parser.add_argument("--scenario", default="demo", choices=sorted(SCENARIOS))
    parser.add_argument("--pfa", type=float, default=DEFAULT_PFA)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--noise", type=float, default=NOISE_SIGMA)
    parser.add_argument("--dc", type=float, default=DC_OFFSET)
    parser.add_argument("--export", metavar="FILE", help="write Q15 int16 frame for practice_a_fixed")
    parser.add_argument("--json", action="store_true", help="print detections as JSON")
    args = parser.parse_args(argv)

    targets = scenario_targets(args.scenario)
    frame = simulate_frame(targets, noise_sigma=args.noise, dc_offset=args.dc, seed=args.seed)
    detections = detect(frame, pfa=args.pfa)
    if args.export:
        export_fixed_input(frame, args.export)
    if args.json:
        print(json.dumps({
            "scenario": args.scenario,
            "pfa": args.pfa,
            "targets": [asdict(t) for t in targets],
            "detections": detections,
        }, ensure_ascii=False, indent=2))
    else:
        _print_result(args.scenario, detections, args.pfa)
        if args.export:
            print(f"EXPORT file={args.export} bytes={Path(args.export).stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
