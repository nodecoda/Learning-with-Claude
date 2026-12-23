"""Ch 07 CFAR 与目标检测：CA/OS/GO/SO、Pfa 标定、1D/2D CFAR 与边缘处理。"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

GUARD = 2
TRAIN = 16
N_TRAIN = 2 * TRAIN
PFA = 1e-3


def noise_power(n: int, rng: np.random.Generator) -> np.ndarray:
    z = (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2.0)
    return np.abs(z) ** 2


def ca_alpha(pfa: float, n_train: int = N_TRAIN) -> float:
    return n_train * (pfa ** (-1.0 / n_train) - 1.0)


def sidebar_means(power: np.ndarray, guard: int = GUARD, train: int = TRAIN) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    off = guard + train
    L = power.size
    centers = np.arange(off, L - off)
    cs = np.concatenate(([0.0], np.cumsum(power)))
    left = (cs[centers - guard] - cs[centers - guard - train]) / train
    right = (cs[centers + guard + train + 1] - cs[centers + guard + 1]) / train
    return centers, left, right


def cfar_noise_1d(power: np.ndarray, mode: str, guard: int = GUARD, train: int = TRAIN, k_frac: float = 0.75):
    centers, left, right = sidebar_means(power, guard, train)
    if mode == "ca":
        noise = 0.5 * (left + right)
    elif mode == "so":
        noise = np.minimum(left, right)
    elif mode == "go":
        noise = np.maximum(left, right)
    elif mode == "os":
        win = sliding_window_view(power, 2 * (guard + train) + 1)
        cols = np.concatenate((np.arange(0, train), np.arange(2 * (guard + train) + 1 - train, 2 * (guard + train) + 1)))
        train_mat = win[:, cols]
        k = int(round(k_frac * 2 * train))
        noise = np.partition(train_mat, k - 1, axis=1)[:, k - 1]
    else:
        raise ValueError(mode)
    return centers, noise


def calibrate_scale(mode: str, pfa: float, rng: np.random.Generator, n_cells: int = 200_000):
    p = noise_power(n_cells, rng)
    centers, noise = cfar_noise_1d(p, mode)
    ratio = p[centers] / noise
    return float(np.quantile(ratio, 1.0 - pfa))


def measure_pfa(mode: str, scale: float, rng: np.random.Generator, n_cells: int = 200_000) -> float:
    p = noise_power(n_cells, rng)
    centers, noise = cfar_noise_1d(p, mode)
    return float(np.mean(p[centers] > scale * noise))


def part_pfa_calibration() -> None:
    print("== 1D CFAR：Pfa 标定与实测（guard=2, train=16, N_train=32, target Pfa=1e-3）==")
    rng = np.random.default_rng(42)
    print("CA threshold factor alpha(N_train=32): " + ", ".join(f"Pfa={p:.0e}->{ca_alpha(p):.3f}" for p in (1e-2, 1e-3, 1e-4)))
    scales = {}
    print(f"{'mode':<6} {'scale':>9} {'measured_Pfa':>14} {'note':<38}")
    for mode in ("ca", "so", "go", "os"):
        if mode == "ca":
            scale = ca_alpha(PFA)
            note = f"analytic alpha={scale:.4f}"
        else:
            scale = calibrate_scale(mode, PFA, rng)
            note = "empirical quantile on 200k noise cells"
        meas = measure_pfa(mode, scale, rng, n_cells=400_000)
        scales[mode] = scale
        print(f"{mode:<6} {scale:9.4f} {meas:14.5f} {note:<38}")
    # CA 解析公式在更大的纯噪声样本上核对
    p = noise_power(1_000_000, rng)
    centers, noise = cfar_noise_1d(p, "ca")
    meas_big = float(np.mean(p[centers] > ca_alpha(PFA) * noise))
    print(f"CA analytic alpha={ca_alpha(PFA):.4f} on 1M cells -> measured Pfa={meas_big:.6e}")


def part_ca_vs_os() -> None:
    print("== 多目标场景：CUT=bin200(SNR15dB)，干扰=bin210(SNR25dB，落在右训练窗) ==")
    rng = np.random.default_rng(7)
    L = 400
    n = (rng.normal(size=L) + 1j * rng.normal(size=L)) / np.sqrt(2.0)
    n[200] += np.sqrt(10 ** (15 / 10))
    n[210] += np.sqrt(10 ** (25 / 10))
    power = np.abs(n) ** 2

    # 用同一批噪声标定 scale（Pfa=1e-3）
    scales = {"ca": ca_alpha(PFA)}
    for mode in ("so", "go", "os"):
        scales[mode] = calibrate_scale(mode, PFA, np.random.default_rng(100 + len(mode)))

    idx = np.where(np.arange(L) == 200)[0]
    print(f"{'mode':<6} {'noise_est':>10} {'threshold':>10} {'cut_power':>10} {'detect':>7}")
    for mode in ("ca", "so", "go", "os"):
        centers, noise = cfar_noise_1d(power, mode)
        pos = int(np.where(centers == 200)[0][0])
        ne = float(noise[pos])
        thr = scales[mode] * ne
        cut = float(power[200])
        print(f"{mode:<6} {ne:10.2f} {thr:10.2f} {cut:10.2f} {str(cut > thr):>7}")


def part_edge_1d() -> None:
    print("== 1D 边缘处理：zero-pad（固定分母）vs valid（只测有完整训练窗的内部） ==")
    rng = np.random.default_rng(21)
    n_profiles = 1500
    L = 512
    off = GUARD + TRAIN
    alpha = ca_alpha(PFA)
    fa_zero_border = fa_zero_inner = fa_valid_border = fa_valid_inner = 0
    total_profiles = n_profiles
    for _ in range(total_profiles):
        p = noise_power(L, rng)
        # valid interior
        centers, noise = cfar_noise_1d(p, "ca")
        det = p[centers] > alpha * noise
        inside = (centers >= off) & (centers < L - off)
        fa_valid_inner += int(np.sum(det & inside))
        # zero-pad: 训练窗越界处补 0，分母仍为 2*TRAIN
        pp = np.pad(p, (off, off), mode="constant")
        cs = np.concatenate(([0.0], np.cumsum(pp)))
        orig = np.arange(L)
        cpad = orig + off
        left = (cs[cpad - GUARD] - cs[cpad - GUARD - TRAIN]) / TRAIN
        right = (cs[cpad + GUARD + TRAIN + 1] - cs[cpad + GUARD + 1]) / TRAIN
        noise_z = 0.5 * (left + right)
        det_z = p > alpha * noise_z
        border = (orig < off) | (orig >= L - off)
        fa_zero_border += int(np.sum(det_z & border))
        fa_zero_inner += int(np.sum(det_z & ~border))
    valid_cells = (L - 2 * off) * total_profiles
    border_cells = 2 * off * total_profiles
    print(f"valid interior: cells={valid_cells} FA={fa_valid_inner} Pfa={fa_valid_inner/valid_cells:.3e}  border: blind (不检测)")
    print(f"zero-pad      : inner_cells={valid_cells} FA={fa_zero_inner} Pfa={fa_zero_inner/valid_cells:.3e}")
    print(f"zero-pad      : border_cells={border_cells} FA={fa_zero_border} Pfa={fa_zero_border/border_cells:.3e}")


def part_pd_curve() -> None:
    print("== CA-CFAR 检测率 vs SNR 与 Pfa（Swerling I 目标，1000 次/点，guard=2, train=16）==")
    rng = np.random.default_rng(33)
    pfas = (1e-2, 1e-3, 1e-4)
    snrs = (8.0, 10.0, 12.0, 15.0, 18.0)
    alphas = {pfa: ca_alpha(pfa) for pfa in pfas}
    L = 128
    target = 64
    trials = 1000
    centers = np.arange(GUARD + TRAIN, L - GUARD - TRAIN)
    pos = int(np.where(centers == target)[0][0])
    header = "SNR(dB) " + " ".join(f"Pfa={pfa:.0e}" for pfa in pfas)
    print(header)
    for snr_db in snrs:
        snr_lin = 10 ** (snr_db / 10.0)
        hit = {pfa: 0 for pfa in pfas}
        for _ in range(trials):
            p = noise_power(L, rng)
            p[target] = rng.exponential(1.0 + snr_lin)  # Swerling I: 指数分布均值 1+SNR
            cs = np.concatenate(([0.0], np.cumsum(p)))
            left = (cs[centers - GUARD] - cs[centers - GUARD - TRAIN]) / TRAIN
            right = (cs[centers + GUARD + TRAIN + 1] - cs[centers + GUARD + 1]) / TRAIN
            noise = 0.5 * (left + right)
            for pfa in pfas:
                if p[target] > alphas[pfa] * noise[pos]:
                    hit[pfa] += 1
        print(f"{snr_db:7.1f} " + " ".join(f"{hit[pfa]/trials:10.3f}" for pfa in pfas))


def cfar_2d_ca(power: np.ndarray, guard: tuple[int, int], train: tuple[int, int], pfa: float, edge: str = "valid"):
    """2D CA-CFAR。guard=(gr,gd), train=(tr,td) 均为每侧单元数。返回检测 mask 与 alpha。"""
    R, D = power.shape
    gr, gd = guard
    tr, td = train
    off_r = gr + tr
    off_d = gd + td
    outer_area = (2 * off_r + 1) * (2 * off_d + 1)
    inner_area = (2 * gr + 1) * (2 * gd + 1)
    n_train = outer_area - inner_area
    alpha = n_train * (pfa ** (-1.0 / n_train) - 1.0)
    det = np.zeros_like(power, dtype=bool)
    if edge == "valid":
        rr = np.arange(off_r, R - off_r)
        dd = np.arange(off_d, D - off_d)
        rr_for_I = rr
        dd_for_I = dd
        I = np.zeros((R + 1, D + 1))
        I[1:, 1:] = np.cumsum(np.cumsum(power, axis=0), axis=1)
    elif edge == "zero_pad":
        P = np.pad(power, ((off_r, off_r), (off_d, off_d)), mode="constant")
        Rp, Dp = P.shape
        I = np.zeros((Rp + 1, Dp + 1))
        I[1:, 1:] = np.cumsum(np.cumsum(P, axis=0), axis=1)
        rr_for_I = np.arange(R) + off_r
        dd_for_I = np.arange(D) + off_d
    else:
        raise ValueError(edge)

    def rect(r0, r1, d0, d1):
        return I[r1][:, d1] - I[r0][:, d1] - I[r1][:, d0] + I[r0][:, d0]

    r0o = rr_for_I - off_r
    r1o = rr_for_I + off_r + 1
    d0o = dd_for_I - off_d
    d1o = dd_for_I + off_d + 1
    r0i = rr_for_I - gr
    r1i = rr_for_I + gr + 1
    d0i = dd_for_I - gd
    d1i = dd_for_I + gd + 1
    outer = rect(r0o, r1o, d0o, d1o)
    inner = rect(r0i, r1i, d0i, d1i)
    noise = (outer - inner) / n_train
    cut = power[np.ix_(rr_for_I if edge == "valid" else np.arange(R), dd_for_I if edge == "valid" else np.arange(D))]
    local_det = cut > alpha * noise
    if edge == "valid":
        det[np.ix_(rr_for_I, dd_for_I)] = local_det
    else:
        det[:, :] = local_det
    return det, alpha, n_train


def part_2d_cfar() -> None:
    print("== 2D CA-CFAR（range-Doppler map 128×64，guard=(2,2)，train=(4,6)）==")
    R, D = 128, 64
    guard = (2, 2)
    train = (4, 6)
    pfa = 1e-4
    n_train = (2 * (guard[0] + train[0]) + 1) * (2 * (guard[1] + train[1]) + 1) - (2 * guard[0] + 1) * (2 * guard[1] + 1)
    print(f"N_train={n_train} alpha={n_train*(pfa**(-1/n_train)-1):.4f}")
    rng = np.random.default_rng(55)
    z = (rng.normal(size=(R, D)) + 1j * rng.normal(size=(R, D))) / np.sqrt(2.0)
    targets = [(40, 20, 20.0), (95, 40, 15.0)]
    for r, d, snr_db in targets:
        z[r, d] += np.sqrt(10 ** (snr_db / 10.0))
    power = np.abs(z) ** 2
    det, alpha, n_train = cfar_2d_ca(power, guard, train, pfa, edge="valid")
    cells = [(int(r), int(d)) for r, d in np.argwhere(det)]
    target_cells = {(r, d) for r, d, _ in targets}
    hits = [c for c in cells if c in target_cells]
    false_alarms = [c for c in cells if c not in target_cells]
    print(f"targets={[(r, d, snr) for r, d, snr in targets]}")
    print(f"detected_targets={hits} noise_false_alarms={false_alarms}")

    # 2D Pfa 实测（200 张噪声图）
    n_maps = 200
    fa = 0
    valid_cells = 0
    for _ in range(n_maps):
        p = noise_power(R * D, rng).reshape(R, D)
        ddet, _, _ = cfar_2d_ca(p, guard, train, pfa, edge="valid")
        fa += int(ddet.sum())
        valid_cells += int(((R - 2 * (guard[0] + train[0])) * (D - 2 * (guard[1] + train[1]))))
    print(f"2D homogeneous noise: maps={n_maps} cells={valid_cells} FA={fa} measured_Pfa={fa/valid_cells:.3e}")

    # 2D 边缘：zero-pad vs valid
    fa_zero_border = fa_zero_inner = fa_valid = 0
    border_cells = inner_cells = 0
    off_r = guard[0] + train[0]
    off_d = guard[1] + train[1]
    for _ in range(50):
        p = noise_power(R * D, rng).reshape(R, D)
        d_valid, _, _ = cfar_2d_ca(p, guard, train, pfa, edge="valid")
        d_zero, _, _ = cfar_2d_ca(p, guard, train, pfa, edge="zero_pad")
        interior = np.zeros((R, D), dtype=bool)
        interior[off_r : R - off_r, off_d : D - off_d] = True
        fa_valid += int(d_valid.sum())
        fa_zero_inner += int(np.sum(d_zero & interior))
        fa_zero_border += int(np.sum(d_zero & ~interior))
        inner_cells += int(interior.sum())
        border_cells += int((~interior).sum())
    print(f"2D edge valid   : inner FA={fa_valid} interior_Pfa={fa_valid/inner_cells:.3e} border=blind")
    print(f"2D edge zero-pad: inner FA={fa_zero_inner} interior_Pfa={fa_zero_inner/inner_cells:.3e}")
    print(f"2D edge zero-pad: border FA={fa_zero_border} border_Pfa={fa_zero_border/border_cells:.3e}")


if __name__ == "__main__":
    part_pfa_calibration()
    part_ca_vs_os()
    part_edge_1d()
    part_pd_curve()
    part_2d_cfar()
