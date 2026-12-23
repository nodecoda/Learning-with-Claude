"""Ch 06 角度维与 MIMO：ULA angle FFT、DBF/MUSIC/ESPRIT、虚拟阵列、TDM 相位与栅瓣。"""
from __future__ import annotations

import numpy as np

C = 299_792_458.0
FC = 77e9
LAMBDA = C / FC
TC_S = 40e-6
D_LAMBDA = 0.5
N_RX = 8
N_TX = 2
N_VIRT = N_RX * N_TX
NFFT = 4096


def steering(theta_deg: float, n: int, d_lambda: float = D_LAMBDA, pos_lambda: np.ndarray | None = None) -> np.ndarray:
    if pos_lambda is None:
        pos_lambda = np.arange(n) * d_lambda
    return np.exp(1j * 2.0 * np.pi * pos_lambda * np.sin(np.radians(theta_deg)))


def multi_sources(thetas: list[float], n: int, k_snap: int, noise_sigma: float, rng: np.random.Generator, d_lambda: float = D_LAMBDA) -> np.ndarray:
    A = np.stack([steering(t, n, d_lambda) for t in thetas], axis=1)
    S = (rng.normal(size=(len(thetas), k_snap)) + 1j * rng.normal(size=(len(thetas), k_snap))) / np.sqrt(2.0)
    Nmat = noise_sigma * (rng.normal(size=(n, k_snap)) + 1j * rng.normal(size=(n, k_snap))) / np.sqrt(2.0)
    return A @ S + Nmat


def angle_fft_spectrum(x: np.ndarray, d_lambda: float = D_LAMBDA, nfft: int = NFFT) -> tuple[np.ndarray, np.ndarray]:
    n = x.size
    spec = np.fft.fftshift(np.fft.fft(x, n=nfft))
    k = np.arange(nfft) - nfft // 2
    sin_theta = (k / nfft) / d_lambda
    valid = np.abs(sin_theta) <= 1.0
    theta_deg = np.degrees(np.arcsin(np.clip(sin_theta[valid], -1.0, 1.0)))
    mag = np.abs(spec[valid])
    # 保持原始 fftshift 顺序对应的角度单调递增
    return theta_deg, mag


def avg_angle_fft_spectrum(X: np.ndarray, d_lambda: float = D_LAMBDA, nfft: int = NFFT) -> tuple[np.ndarray, np.ndarray]:
    """对多快拍做周期图平均：mean_k |FFT(x_k)|^2，输出角度网格与功率。"""
    nfft_actual = max(nfft, X.shape[0])
    spec = np.fft.fftshift(np.fft.fft(X, n=nfft_actual, axis=0), axes=0)
    power = np.mean(np.abs(spec) ** 2, axis=1)
    k = np.arange(nfft_actual) - nfft_actual // 2
    sin_theta = (k / nfft_actual) / d_lambda
    valid = np.abs(sin_theta) <= 1.0
    return np.degrees(np.arcsin(np.clip(sin_theta[valid], -1.0, 1.0))), power[valid]


def find_angle_peaks(theta: np.ndarray, mag: np.ndarray, n_peaks: int, min_sep_deg: float = 1.0, rel: float = 0.05) -> list[tuple[float, float]]:
    idx = [i for i in range(1, mag.size - 1) if mag[i] > mag[i - 1] and mag[i] > mag[i + 1] and mag[i] > rel * mag.max()]
    idx.sort(key=lambda i: mag[i], reverse=True)
    picked: list[tuple[float, float]] = []
    for i in idx:
        if all(abs(theta[i] - t) > min_sep_deg for t, _ in picked):
            picked.append((float(theta[i]), float(mag[i])))
        if len(picked) == n_peaks:
            break
    return picked


def dbf_power(x: np.ndarray, grid_deg: np.ndarray, d_lambda: float = D_LAMBDA, pos_lambda: np.ndarray | None = None) -> np.ndarray:
    if pos_lambda is None:
        pos_lambda = np.arange(x.size) * d_lambda
    A = np.exp(1j * 2.0 * np.pi * np.outer(pos_lambda, np.sin(np.radians(grid_deg))))
    return np.abs(A.conj().T @ x) ** 2 / x.size


def dbf_power_avg(X: np.ndarray, grid_deg: np.ndarray, d_lambda: float = D_LAMBDA, pos_lambda: np.ndarray | None = None) -> np.ndarray:
    """多快拍 Bartlett 波束形成：mean_k |a^H x_k|^2 / N。"""
    if pos_lambda is None:
        pos_lambda = np.arange(X.shape[0]) * d_lambda
    A = np.exp(1j * 2.0 * np.pi * np.outer(pos_lambda, np.sin(np.radians(grid_deg))))
    return np.mean(np.abs(A.conj().T @ X) ** 2, axis=1) / X.shape[0]


def find_grid_peaks(grid_deg: np.ndarray, power: np.ndarray, n_peaks: int, min_sep_deg: float = 1.0, rel: float = 0.05) -> list[tuple[float, float]]:
    idx = [i for i in range(1, power.size - 1) if power[i] > power[i - 1] and power[i] > power[i + 1] and power[i] > rel * power.max()]
    idx.sort(key=lambda i: power[i], reverse=True)
    picked: list[tuple[float, float]] = []
    for i in idx:
        if all(abs(grid_deg[i] - t) > min_sep_deg for t, _ in picked):
            picked.append((float(grid_deg[i]), float(power[i])))
        if len(picked) == n_peaks:
            break
    return picked


def music_spectrum(X: np.ndarray, n_sources: int, grid_deg: np.ndarray, d_lambda: float = D_LAMBDA) -> np.ndarray:
    n = X.shape[0]
    R = (X @ X.conj().T) / X.shape[1]
    _, eigvecs = np.linalg.eigh(R)
    En = eigvecs[:, : n - n_sources]
    A = np.exp(1j * 2.0 * np.pi * d_lambda * np.outer(np.arange(n), np.sin(np.radians(grid_deg))))
    proj = A.conj().T @ En
    denom = np.sum(np.abs(proj) ** 2, axis=1)
    return 1.0 / np.clip(denom, 1e-15, None)


def esprit_angles(X: np.ndarray, n_sources: int, d_lambda: float = D_LAMBDA) -> list[float]:
    n = X.shape[0]
    R = (X @ X.conj().T) / X.shape[1]
    _, eigvecs = np.linalg.eigh(R)
    Es = eigvecs[:, -n_sources:]
    Psi = np.linalg.pinv(Es[:-1, :]) @ Es[1:, :]
    eig = np.linalg.eigvals(Psi)
    sin_theta = np.angle(eig) / (2.0 * np.pi * d_lambda)
    return sorted(float(np.degrees(np.arcsin(np.clip(s, -1.0, 1.0)))) for s in sin_theta)


def part_two_target_doa() -> None:
    print("== 2 目标 DOA：-15° 与 +25°（8 元 ULA, d=λ/2）==")
    rng = np.random.default_rng(11)
    X = multi_sources([-15.0, 25.0], N_RX, 64, 0.15, rng)
    grid = np.arange(-70.0, 70.001, 0.05)
    th, mag = avg_angle_fft_spectrum(X)
    peaks_fft = find_angle_peaks(th, mag, 2, min_sep_deg=2.0, rel=0.1)
    peaks_dbf = find_grid_peaks(grid, dbf_power_avg(X, grid), 2, min_sep_deg=2.0, rel=0.1)
    pm = music_spectrum(X, 2, grid)
    peaks_music = find_grid_peaks(grid, pm, 2, min_sep_deg=2.0, rel=0.01)
    esp = esprit_angles(X, 2)
    print(f"angle_fft (64-snap avg): {[round(float(a),2) for a,_ in peaks_fft]}")
    print(f"dbf       (64-snap avg): {[round(float(a),2) for a,_ in peaks_dbf]}")
    print(f"music     (64 snaps)  : {[round(a,2) for a,_ in peaks_music]}")
    print(f"esprit    (64 snaps)  : {[round(a,2) for a in esp]}")


def part_resolution() -> None:
    print("== 角度分辨率 vs 波束宽度：8° 间隔目标（0°/8° vs 60°/68°）==")
    rng = np.random.default_rng(5)
    grid = np.arange(-80.0, 80.001, 0.05)
    for pair in ([0.0, 8.0], [60.0, 68.0]):
        X = multi_sources(pair, N_VIRT, 64, 0.05, rng)
        th, mag = avg_angle_fft_spectrum(X, nfft=8192)
        fft_peaks = find_angle_peaks(th, mag, 2, min_sep_deg=1.0, rel=0.3)
        pm = music_spectrum(X, 2, grid)
        music_peaks = find_grid_peaks(grid, pm, 2, min_sep_deg=1.0, rel=0.01)
        bw = np.degrees(1.0 / (N_VIRT * 0.5 * np.cos(np.radians(np.mean(pair)))))
        print(
            f"pair={pair}: broadside_bw_at_mean={bw:.2f}°  "
            f"fft_peaks={[round(float(a),1) for a,_ in fft_peaks]}  music_peaks={[round(float(a),1) for a,_ in music_peaks]}"
        )


def part_method_rmse() -> None:
    print("== DOA 方法 RMSE（-15°/+25°，64 快拍，复噪声 σ=0.15，100 次蒙特卡洛）==")
    rng = np.random.default_rng(2026)
    true = np.array([-15.0, 25.0])
    grid = np.arange(-60.0, 60.001, 0.05)
    errs = {"fft": [], "dbf": [], "music": [], "esprit": []}
    for _ in range(100):
        X = multi_sources(true.tolist(), N_RX, 64, 0.15, rng)
        th, mag = avg_angle_fft_spectrum(X, nfft=4096)
        p = find_angle_peaks(th, mag, 2, min_sep_deg=2.0, rel=0.1)
        if len(p) == 2:
            errs["fft"].append(np.sort([a for a, _ in p]) - true)
        p = find_grid_peaks(grid, dbf_power_avg(X, grid), 2, min_sep_deg=2.0, rel=0.1)
        if len(p) == 2:
            errs["dbf"].append(np.sort([a for a, _ in p]) - true)
        p = find_grid_peaks(grid, music_spectrum(X, 2, grid), 2, min_sep_deg=2.0, rel=0.01)
        if len(p) == 2:
            errs["music"].append(np.sort([a for a, _ in p]) - true)
        e = np.sort(esprit_angles(X, 2)) - true
        errs["esprit"].append(e)
    for name in ("fft", "dbf", "music", "esprit"):
        arr = np.array(errs[name])
        rmse = float(np.sqrt(np.mean(arr ** 2)))
        print(f"{name:<6}: trials={len(arr):3d} rmse={rmse:.3f}° max_abs={np.max(np.abs(arr)):.3f}°")


def part_virtual_array() -> None:
    print("== TDM MIMO 虚拟阵列与相位补偿（2TX × 8RX = 16 虚拟阵元）==")
    aperture_m = (N_VIRT - 1) * D_LAMBDA * LAMBDA
    bw_virt = np.degrees(LAMBDA / (N_VIRT * D_LAMBDA * LAMBDA))
    bw_rx = np.degrees(LAMBDA / (N_RX * D_LAMBDA * LAMBDA))
    print(f"virtual_elements={N_VIRT}  aperture={aperture_m*1e3:.1f} mm  bw_broadside: 1TX={bw_rx:.2f}° -> 2TX={bw_virt:.2f}°")
    print(f"{'config':<10} {'N_virt':>6} {'aperture(mm)':>13} {'res@0°(deg)':>12} {'vmax_TDM(m/s)':>14}")
    for n_tx, n_rx in ((1, 8), (2, 8), (3, 4), (4, 4)):
        nv = n_tx * n_rx
        ap = (nv - 1) * D_LAMBDA * LAMBDA
        res = np.degrees(LAMBDA / (nv * D_LAMBDA * LAMBDA))
        vmax = LAMBDA / (4.0 * n_tx * TC_S)
        print(f"{n_tx}TXx{n_rx}RX   {nv:6d} {ap*1e3:13.1f} {res:12.2f} {vmax:14.2f}")

    theta = 15.0
    v = 10.0
    dphi = 4.0 * np.pi * v * TC_S / LAMBDA
    x_ideal = steering(theta, N_VIRT, D_LAMBDA)
    x_tdm = x_ideal.copy()
    x_tdm[N_RX:] *= np.exp(1j * dphi)  # TX1 比 TX0 晚 1 个 Tc
    th, mag_raw = angle_fft_spectrum(x_tdm, nfft=NFFT)
    p_raw = find_angle_peaks(th, mag_raw, 1)
    x_comp = x_tdm.copy()
    x_comp[N_RX:] *= np.exp(-1j * dphi)
    th2, mag_comp = angle_fft_spectrum(x_comp, nfft=NFFT)
    p_comp = find_angle_peaks(th2, mag_comp, 1)
    print(f"doppler_phase(TX1-TX0)={np.degrees(dphi):.2f}°")
    print(f"angle_peak_without_comp={p_raw[0][0]:+.2f}°  with_comp={p_comp[0][0]:+.2f}°")


def part_grating_lobe() -> None:
    print("== 阵元间距与栅瓣（8 元 ULA，目标 30°）==")
    grid = np.arange(-89.9, 90.0, 0.1)
    for d_lambda in (0.4, 0.5, 0.8):
        x = steering(30.0, 8, d_lambda)
        pos = np.arange(8) * d_lambda
        power = dbf_power(x, grid, pos_lambda=pos)
        peaks = find_grid_peaks(grid, power, 3, min_sep_deg=3.0, rel=0.15)
        fov = np.degrees(np.arcsin(min(1.0, 0.5 / d_lambda)))
        bw = np.degrees(1.0 / (8 * d_lambda))
        print(
            f"d={d_lambda:.1f}λ: unambiguous_fov=±{fov:5.2f}°  bw@0°={bw:5.2f}°  "
            f"beam_peaks={[(round(float(a),1), round(float(m/power.max()),2)) for a,m in peaks]}"
        )


def part_nonuniform_and_calibration() -> None:
    print("== 非均匀阵：FFT 假设均匀会错，DBF 用真实位置才对 ==")
    pos = np.array([0.0, 0.5, 1.0, 2.2, 2.7, 3.2, 4.8, 5.3])  # 单位 λ，非均匀
    x = steering(20.0, 8, pos_lambda=pos)
    th, mag = angle_fft_spectrum(x, d_lambda=0.5, nfft=NFFT)
    p_fft = find_angle_peaks(th, mag, 1)
    grid = np.arange(-70.0, 70.001, 0.05)
    p_dbf = find_grid_peaks(grid, dbf_power(x, grid, pos_lambda=pos), 1)
    print(f"true=20.0°  naive_fft_peak={float(p_fft[0][0]):+.2f}°  dbf_true_pos_peak={float(p_dbf[0][0]):+.2f}°")

    print("== 通道幅相误差对角度估计的影响（16 元阵，目标 20°，200 次）==")
    rng = np.random.default_rng(9)
    grid = np.arange(-60.0, 60.001, 0.05)
    errs = []
    for _ in range(200):
        amp_db = rng.normal(0.0, 0.6, size=N_VIRT)
        phase_deg = rng.normal(0.0, 12.0, size=N_VIRT)
        g = 10.0 ** (amp_db / 20.0) * np.exp(1j * np.radians(phase_deg))
        noise = 0.02 * (rng.normal(size=N_VIRT) + 1j * rng.normal(size=N_VIRT)) / np.sqrt(2.0)
        x_bad = g * steering(20.0, N_VIRT) + noise
        p = find_grid_peaks(grid, dbf_power(x_bad, grid), 1)[0][0]
        errs.append(p - 20.0)
    arr = np.array(errs)
    print(f"amp_sigma=0.6dB phase_sigma=12°: angle_rmse={np.sqrt(np.mean(arr**2)):.2f}° max_abs={np.max(np.abs(arr)):.2f}°")


if __name__ == "__main__":
    part_two_target_doa()
    part_resolution()
    part_method_rmse()
    part_virtual_array()
    part_grating_lobe()
    part_nonuniform_and_calibration()
