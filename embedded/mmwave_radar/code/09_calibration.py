"""Ch 09 雷达校准：通道幅相 LS 校准、角度 LUT、距离偏差、温度补偿、NVM 与在线自校准。"""
from __future__ import annotations

import struct
import zlib

import numpy as np

C = 299_792_458.0
FC = 77e9
LAMBDA = C / FC
N = 8
D_LAMBDA = 0.5
NFFT = 16384
NOISE_SIGMA = 0.02
REF_ANGLES = np.array([-30.0, 0.0, 30.0])
N_REF_SNAP = 16


def steering(theta_deg: float, pos_lambda: np.ndarray | None = None) -> np.ndarray:
    if pos_lambda is None:
        pos_lambda = np.arange(N) * D_LAMBDA
    return np.exp(1j * 2.0 * np.pi * pos_lambda * np.sin(np.radians(theta_deg)))


def draw_gains(rng: np.random.Generator, amp_sigma_db: float = 0.6, phase_sigma_deg: float = 12.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    amp_db = rng.normal(0.0, amp_sigma_db, size=N)
    phase_deg = rng.normal(0.0, phase_sigma_deg, size=N)
    return 10.0 ** (amp_db / 20.0) * np.exp(1j * np.radians(phase_deg)), amp_db, phase_deg


def cnoise(rng: np.random.Generator, sigma: float, shape) -> np.ndarray:
    return sigma * (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.0)


def estimate_angle_fft(x: np.ndarray, d_lambda: float = D_LAMBDA, nfft: int = NFFT) -> float:
    spec = np.abs(np.fft.fftshift(np.fft.fft(x, n=nfft)))
    k = int(np.argmax(spec))
    dk = 0.0
    if 0 < k < nfft - 1:
        y0, y1, y2 = np.log(np.clip(spec[k - 1 : k + 2], 1e-15, None))
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            dk = float(0.5 * (y0 - y2) / denom)
    signed = (k + dk) - nfft // 2
    sin_theta = (signed / nfft) / d_lambda
    return float(np.degrees(np.arcsin(np.clip(sin_theta, -1.0, 1.0))))


def measure_reference_gain(gains: np.ndarray, rng: np.random.Generator, noise_sigma: float = NOISE_SIGMA) -> np.ndarray:
    """用已知角度的参考目标做每通道 LS：x_i(theta,k)=g_i*a_i(theta)+n。"""
    A = np.stack([steering(th) for th in REF_ANGLES], axis=1)  # (N, R)
    X = gains[:, None, None] * A[:, :, None] + cnoise(rng, noise_sigma, (N, len(REF_ANGLES), N_REF_SNAP))
    num = np.sum(X * A.conj()[:, :, None], axis=(1, 2))
    den = len(REF_ANGLES) * N_REF_SNAP
    return num / den


def part_channel_calibration() -> None:
    print("== 通道幅相误差与 LS 校准（8 元 ULA，参考目标 -30°/0°/+30°）==")
    rng = np.random.default_rng(101)
    g_true, amp_db_true, phase_deg_true = draw_gains(rng)
    g_hat = measure_reference_gain(g_true, rng)
    amp_est = 20.0 * np.log10(np.abs(g_hat))
    phase_res = np.degrees(np.angle(g_hat / g_true))
    print(f"{'ch':>3} {'true_amp_dB':>12} {'est_amp_dB':>11} {'true_phase_deg':>15} {'residual_phase_deg':>19}")
    for i in range(4):
        print(f"{i:3d} {amp_db_true[i]:12.2f} {amp_est[i]:11.2f} {phase_deg_true[i]:15.2f} {phase_res[i]:19.2f}")

    test_angles = np.array([-45.0, -20.0, 0.0, 20.0, 45.0])
    print(f"{'angle':>7} {'before_err_deg':>15} {'after_err_deg':>14}")
    for th in test_angles:
        x = g_true * steering(th) + cnoise(rng, NOISE_SIGMA, N)
        e_before = estimate_angle_fft(x) - th
        e_after = estimate_angle_fft(x / g_hat) - th
        print(f"{th:7.1f} {e_before:15.2f} {e_after:14.2f}")

    # 蒙特卡洛：200 次随机通道误差
    errs_before = []
    errs_after = []
    for _ in range(200):
        g, _, _ = draw_gains(rng)
        gh = measure_reference_gain(g, rng)
        for th in test_angles:
            x = g * steering(th) + cnoise(rng, NOISE_SIGMA, N)
            errs_before.append(estimate_angle_fft(x) - th)
            errs_after.append(estimate_angle_fft(x / gh) - th)
    eb = np.array(errs_before)
    ea = np.array(errs_after)
    print(f"MC 200 trials: before RMSE={np.sqrt(np.mean(eb**2)):.3f}° max={np.max(np.abs(eb)):.3f}°")
    print(f"MC 200 trials: after  RMSE={np.sqrt(np.mean(ea**2)):.3f}° max={np.max(np.abs(ea)):.3f}°")


def part_angle_lut() -> None:
    print("== 角度校准表（LUT）修正残留角度相关偏差 ==")

    def bias_deg(theta: float) -> float:
        return 1.8 * np.sin(np.radians(theta)) + 0.6 * np.sin(np.radians(2.0 * theta))

    cal_angles = np.arange(-60.0, 60.01, 10.0)
    rng = np.random.default_rng(202)
    lut = np.array([bias_deg(a) + rng.normal(0.0, 0.05) for a in cal_angles])
    test_angles = np.array([-55.0, -25.0, 5.0, 25.0, 55.0])
    print(f"{'angle':>7} {'raw_err_deg':>12} {'lut_corr_deg':>13} {'residual_deg':>13}")
    res = []
    for th in test_angles:
        raw = bias_deg(th) + rng.normal(0.0, 0.05)
        corr = float(np.interp(th, cal_angles, lut))
        residual = raw - corr
        res.append(residual)
        print(f"{th:7.1f} {raw:12.2f} {corr:13.2f} {residual:13.2f}")
    print(f"LUT test residual: RMSE={np.sqrt(np.mean(np.array(res)**2)):.3f}° (raw bias RMS={np.sqrt(np.mean([bias_deg(a)**2 for a in test_angles])):.3f}°)")


def part_range_bias() -> None:
    print("== 距离偏差校准（斜率 + 偏置）==")
    rng = np.random.default_rng(303)
    true_a, true_b = 1.003, 0.15
    ref_r = np.array([5.0, 10.0, 20.0, 30.0])
    meas = []
    for r in ref_r:
        for _ in range(5):
            meas.append(true_a * r + true_b + rng.normal(0.0, 0.03))
    meas = np.array(meas)
    y = np.repeat(ref_r, 5)
    A = np.stack([y, np.ones_like(y)], axis=1)
    coef, *_ = np.linalg.lstsq(A, meas, rcond=None)
    a_hat, b_hat = float(coef[0]), float(coef[1])
    print(f"true: r_meas = {true_a:.4f}*r + {true_b:+.4f} m")
    print(f"fit : r_meas = {a_hat:.4f}*r + {b_hat:+.4f} m")
    print(f"{'true_r':>7} {'raw_err_m':>10} {'cal_err_m':>10}")
    for r in (7.5, 15.0, 25.0, 40.0):
        raw = true_a * r + true_b + rng.normal(0.0, 0.03)
        cal = (raw - b_hat) / a_hat
        print(f"{r:7.1f} {raw - r:+10.3f} {cal - r:+10.3f}")


def part_temperature_comp() -> None:
    print("== 温度漂移与温度补偿（标定 25°C，工作 85°C，MC 100 次）==")
    rng = np.random.default_rng(404)
    temps = np.array([-40.0, 25.0, 85.0])
    test_angle = 20.0
    errs_25 = []
    errs_85_raw = []
    errs_85_comp = []
    for _ in range(100):
        g25, _, _ = draw_gains(rng)
        k_amp = rng.normal(0.04, 0.01, size=N)   # dB/°C
        k_phase = rng.normal(0.30, 0.08, size=N)  # deg/°C

        def gains_at(temp_c: float) -> np.ndarray:
            dt = temp_c - 25.0
            return g25 * 10.0 ** (k_amp * dt / 20.0) * np.exp(1j * np.radians(k_phase * dt))

        g_hat_25 = measure_reference_gain(gains_at(25.0), rng)
        # 温箱三点测幅相斜率
        amp_meas = []
        phase_meas = []
        for t in temps:
            gm = measure_reference_gain(gains_at(t), rng)
            amp_meas.append(20.0 * np.log10(np.abs(gm)))
            phase_meas.append(np.degrees(np.angle(gm)))
        amp_meas = np.stack(amp_meas, axis=0)  # (3, N)
        phase_meas = np.unwrap(np.radians(np.stack(phase_meas, axis=0)), axis=0)
        phase_meas = np.degrees(phase_meas)
        slope_amp = np.array([np.polyfit(temps, amp_meas[:, i], 1)[0] for i in range(N)])
        slope_phase = np.array([np.polyfit(temps, phase_meas[:, i], 1)[0] for i in range(N)])

        def eval_at(temp_c: float, gain_corr: np.ndarray) -> float:
            x = gains_at(temp_c) * steering(test_angle) + cnoise(rng, NOISE_SIGMA, N)
            return estimate_angle_fft(x / gain_corr) - test_angle

        errs_25.append(eval_at(25.0, g_hat_25))
        errs_85_raw.append(eval_at(85.0, g_hat_25))
        g_hat_85 = g_hat_25 * 10.0 ** (slope_amp * 60.0 / 20.0) * np.exp(1j * np.radians(slope_phase * 60.0))
        errs_85_comp.append(eval_at(85.0, g_hat_85))

    for label, arr in (
        ("25°C, EOL cal", np.array(errs_25)),
        ("85°C, no temp comp", np.array(errs_85_raw)),
        ("85°C, temp comp", np.array(errs_85_comp)),
    ):
        print(f"{label:<22}: angle_RMSE={np.sqrt(np.mean(arr**2)):.3f}° max_abs={np.max(np.abs(arr)):.3f}°")


def part_nvm_record() -> None:
    print("== 校准 NVM 记录：版本 + CRC + 结构打包 ==")
    MAGIC = b"RCL1"
    VERSION = 3
    payload_fmt = "<4sHHBB8f8f2f9f"
    payload_fields = (
        MAGIC, VERSION, 25, N, 0,
        1.0, 1.01, 0.99, 1.0, 1.0, 1.0, 1.0, 1.0,
        0.1, -0.2, 0.05, -0.05, 0.15, -0.1, 0.02, -0.02,
        1.003, 0.15,
        0.0, 0.5, 0.9, 1.2, 1.4, 1.2, 0.9, 0.5, 0.0,
    )
    payload = struct.pack(payload_fmt, *payload_fields)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    blob = payload + struct.pack("<I", crc)
    print(f"record_bytes={len(blob)} payload_bytes={len(payload)} version={VERSION} crc32=0x{crc:08X}")

    def validate(buf: bytes) -> str:
        if len(buf) < struct.calcsize(payload_fmt) + 4:
            return "bad length"
        p = buf[:-4]
        c = struct.unpack("<I", buf[-4:])[0]
        magic, version = struct.unpack("<4sH", p[:6])
        if magic != MAGIC:
            return "bad magic"
        if version != VERSION:
            return f"version mismatch ({version} != {VERSION})"
        if zlib.crc32(p) & 0xFFFFFFFF != c:
            return "crc mismatch"
        return "OK"

    print(f"validate(original)={validate(blob)}")
    corrupted = bytearray(blob)
    corrupted[20] ^= 0xFF
    print(f"validate(corrupted byte 20)={validate(bytes(corrupted))}")
    bad = bytearray(payload)
    struct.pack_into("<H", bad, 4, 99)
    bad_blob = bytes(bad) + struct.pack("<I", zlib.crc32(bytes(bad)) & 0xFFFFFFFF)
    print(f"validate(version=99, crc recomputed)={validate(bad_blob)}")


def part_online_and_farfield() -> None:
    print("== 在线自校准（固定参考目标 0°，通道相位线性漂移 0.01°/element/frame）==")
    pos = np.arange(N) - (N - 1) / 2.0
    slope_rate = 0.01  # deg / element / frame
    alphas = [0.0, 0.02, 0.1, 0.3]
    checkpoints = [50, 100, 150, 199]
    rows = {a: {} for a in alphas}
    for alpha in alphas:
        rng = np.random.default_rng(600)
        g_hat = np.ones(N, dtype=complex)
        ref_steer = steering(0.0)
        test_steer = steering(20.0)
        for fi in range(200):
            g_true = np.exp(1j * np.radians(slope_rate * pos * fi))
            x_ref = g_true * ref_steer + cnoise(rng, 0.005, N)
            if alpha > 0:
                g_hat = (1.0 - alpha) * g_hat + alpha * (x_ref / ref_steer)
            if fi in checkpoints:
                x_t = g_true * test_steer + cnoise(rng, 0.005, N)
                rows[alpha][fi] = estimate_angle_fft(x_t / g_hat) - 20.0
    header = "frame " + " ".join(f"alpha={a:.2f}" for a in alphas)
    print(header)
    for fi in checkpoints:
        print(f"{fi:5d} " + " ".join(f"{rows[a][fi]:11.3f}" for a in alphas))
    print("== 参考目标远场距离 2D^2/λ（77 GHz）==")
    for D in (0.05, 0.10, 0.20):
        print(f"aperture_D={D:.2f} m -> far_field={2*D*D/LAMBDA:.2f} m")

if __name__ == "__main__":
    part_channel_calibration()
    part_angle_lut()
    part_range_bias()
    part_temperature_comp()
    part_nvm_record()
    part_online_and_farfield()
