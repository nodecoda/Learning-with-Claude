"""Ch 03 FMCW 仿真：两目标 beat 频谱 + 跨 chirp 多普勒相位与速度参数。"""
from __future__ import annotations

import numpy as np

C = 299_792_458.0
FC = 77e9
LAMBDA = C / FC


def range_part() -> None:
    print("== 2-target beat spectrum ==")
    b_hz = 1e9
    tc_s = 40e-6
    fs_hz = 10e6
    n = 400
    slope = b_hz / tc_s
    t = np.arange(n) / fs_hz
    targets = [(15.0, 1.0), (24.0, 0.6)]
    rng = np.random.default_rng(7)

    beat = np.full(n, 0.05)  # DC offset
    for r_m, amp in targets:
        beat += amp * np.cos(2 * np.pi * (2 * slope * r_m / C) * t)
    beat += rng.normal(0.0, 0.02, size=n)

    mag = np.abs(np.fft.rfft(beat))
    mag[:3] = 0.0
    bins = np.arange(mag.size)
    local_peaks = [
        i for i in range(1, mag.size - 1) if mag[i] > mag[i - 1] and mag[i] > mag[i + 1]
    ]
    top = sorted(local_peaks, key=lambda i: mag[i], reverse=True)[:2]
    f_bin = fs_hz / n
    for i in sorted(top):
        f_beat = i * f_bin
        r_est = C * f_beat / (2 * slope)
        print(f"bin={i:3d} f_beat={f_beat/1e6:.3f} MHz range_est={r_est:.2f} m mag={mag[i]:.1f}")
    print(f"range_resolution={C/(2*b_hz):.3f} m  max_range={C*fs_hz/(4*slope):.1f} m")


def doppler_part() -> None:
    print("== Doppler phase and velocity ==")
    tc_s = 40e-6
    for v_mps in (10.0, -5.0):
        f_d = 2 * v_mps / LAMBDA
        dphi = 2 * np.pi * f_d * tc_s
        # 8 个 chirp 在目标距离 bin 上的复幅度（无噪声）
        m = np.arange(8)
        series = np.exp(1j * 2 * np.pi * f_d * m * tc_s)
        est_dphi = float(np.angle(series[1] * np.conj(series[0])))
        v_est = est_dphi * C / (4 * np.pi * FC * tc_s)
        print(
            f"v_true={v_mps:+5.1f} m/s  f_d={f_d:+8.1f} Hz  dphi={np.degrees(dphi):+7.2f} deg  "
            f"v_est={v_est:+5.1f} m/s  phase_after_7={np.degrees(np.angle(series[7])):+7.2f} deg"
        )

    tx = 3
    n_chirp = 64
    t_eff = tx * tc_s
    print(f"lambda={LAMBDA*1e3:.4f} mm")
    print(f"single-TX v_max={LAMBDA/(4*tc_s):.2f} m/s ({LAMBDA/(4*tc_s)*3.6:.1f} km/h)")
    print(f"3-TX TDM  v_max={LAMBDA/(4*t_eff):.2f} m/s ({LAMBDA/(4*t_eff)*3.6:.1f} km/h)")
    print(f"single-TX T_frame={n_chirp*tc_s*1e3:.2f} ms v_res={LAMBDA/(2*n_chirp*tc_s):.3f} m/s")
    print(f"3-TX TDM  T_frame={n_chirp*t_eff*1e3:.2f} ms v_res={LAMBDA/(2*n_chirp*t_eff):.3f} m/s")

    theta_deg = 30.0
    d_over_lambda = 0.5
    dphi_angle = 2 * np.pi * d_over_lambda * np.sin(np.radians(theta_deg))
    print(f"angle: theta={theta_deg:.0f} deg d=lambda/2 -> dphi={np.degrees(dphi_angle):.1f} deg")


if __name__ == "__main__":
    range_part()
    doppler_part()
