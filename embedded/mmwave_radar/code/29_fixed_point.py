"""Ch 29 定点化仿真：Q 格式、舍入/饱和、定点 FFT 与 CFAR，对比浮点参考。

纯 Python + NumPy，Q1.15 用 int16 模拟，乘法用 int32 中间量。
跑法：
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/29_fixed_point.py
"""
from __future__ import annotations

import math

import numpy as np

FB = 15                     # Q1.15 小数位
Q_MIN, Q_MAX = -(1 << 15), (1 << 15) - 1
Q_SCALE = 1 << FB


# ---------------------------------------------------------------- 基础算子
def sat16(v: int) -> int:
    return Q_MIN if v < Q_MIN else Q_MAX if v > Q_MAX else v


def rshift_even(v: int, s: int) -> int:
    """有符号整数右移 s 位，round-to-nearest-even。"""
    if s <= 0:
        return v << (-s)
    q = v >> s                      # Python 的 >> 对负数是 floor
    r = v - (q << s)
    half = 1 << (s - 1)
    if r > half or (r == half and (q & 1)):
        q += 1
    return q


def rshift_trunc(v: int, s: int) -> int:
    """算术右移（向 -inf 截断），演示偏差用。"""
    return v >> s


def to_q15(x: float, *, round_even: bool = True) -> int:
    scaled = x * Q_SCALE
    if round_even:
        return sat16(int(round(scaled)))    # Python round 是 half-to-even
    return sat16(int(scaled))               # 向 0 截断


def from_q15(v: int) -> float:
    return v / Q_SCALE


def qmul(a: int, b: int, *, mode: str = "even") -> int:
    p = a * b                                   # Q2.30，在 int32 内
    q = rshift_even(p, FB) if mode == "even" else rshift_trunc(p, FB)
    return sat16(q)


def qadd(a: int, b: int) -> int:
    return sat16(a + b)


# ---------------------------------------------------------------- Q 格式
def part_q_format() -> None:
    print("== Q 格式与量化误差 ==")
    x = 0.70710678
    q = to_q15(x)
    print(f"x={x:.8f}  Q1.15={q} (0x{q & 0xFFFF:04x})  decode={from_q15(q):.8f}  "
          f"err={from_q15(q)-x:+.3e}")
    for name, bits, frac in [("Q1.15", 16, 15), ("Q1.31", 32, 31), ("Q8.24", 32, 24)]:
        lsb = 2.0 ** (-frac)
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        full = hi / (1 << frac)
        theo = 6.02 * bits + 1.76
        print(f"{name:<6} range=[{lo/(1<<frac):+.10f}, {full:+.10f}]  "
              f"LSB={lsb:.3e}  full-scale sine SQNR~{theo:.1f} dB")
    # 实测：0.5 幅度单音量化 SQNR（满幅低 6 dB）
    n = 4096
    t = np.arange(n)
    sig = 0.5 * np.sin(2 * np.pi * 17 * t / n)
    qsig = np.array([to_q15(float(v)) for v in sig]) / Q_SCALE
    err = qsig - sig
    sqnr_meas = 10 * np.log10(np.mean(sig ** 2) / np.mean(err ** 2))
    print(f"measured 0.5-amp sine SQNR={sqnr_meas:.2f} dB (full-scale formula - 6.02 = "
          f"{6.02*16+1.76-6.02:.2f} dB)")


# ---------------------------------------------------------------- 舍入/溢出
def part_round_overflow() -> None:
    print("== 乘法舍入偏差与溢出 ==")
    rng = np.random.default_rng(1)
    a = rng.integers(-30000, 30000, 4096)
    b = rng.integers(-30000, 30000, 4096)
    for mode in ("even", "trunc"):
        errs = [qmul(int(x), int(y), mode=mode) - (int(x) * int(y)) / Q_SCALE for x, y in zip(a, b)]
        e = np.array(errs)
        print(f"mul mode={mode:<5} mean_err={e.mean():+.4f} LSB  max_abs={np.abs(e).max():.4f} LSB")

    x = to_q15(0.9)
    y = to_q15(0.9)
    wrap = sat16((x + y) & 0xFFFF) if False else ((x + y + 32768) % 65536) - 32768
    print(f"0.9+0.9: wrap={from_q15(wrap):+.5f}  saturate={from_q15(qadd(x, y)):+.5f}")
    # 乘法中间量宽度：int32 vs int16 回绕；以及忘记右移 15 位
    a, b = to_q15(0.9), to_q15(0.9)
    good = qmul(a, b)
    prod_wrap = ((a * b + 32768) % 65536) - 32768       # 模拟 int16 存乘积
    no_shift = sat16(a * b)                              # 模拟 Q15*Q15 后忘了 >>15
    print(f"0.9*0.9: int32 中间量={from_q15(good):+.5f}  int16 回绕={from_q15(prod_wrap):+.5f}  "
          f"忘记>>15={from_q15(no_shift):+.5f}")
    # Q 格式混用：同一整数按不同格式解码，差 65536 倍
    q15_val = to_q15(0.25)
    print(f"Q1.15 的 0.25 = {q15_val}; 若误当 Q1.31 解码 -> {q15_val / (1 << 31):.9f}")
    # 小系数除法放大误差
    for alpha in (0.5, 1 / 16, 3e-4):
        qa = to_q15(alpha)
        rel = abs(from_q15(qa) - alpha) / alpha if alpha else 0
        print(f"alpha={alpha:.6f} -> Q1.15={qa} decode={from_q15(qa):.6f} rel_err={rel*100:.2f}%")


# ---------------------------------------------------------------- 定点 FFT
def make_twiddles(n: int) -> tuple[list[int], list[int]]:
    wr = [to_q15(math.cos(-2 * math.pi * k / n)) for k in range(n // 2)]
    wi = [to_q15(math.sin(-2 * math.pi * k / n)) for k in range(n // 2)]
    return wr, wi


def fft_q15(xr_in: list[int], xi_in: list[int]) -> tuple[list[int], list[int]]:
    """radix-2 DIT FFT，Q1.15 twiddle，每级 /2 缩放（块浮点简化）。结果 = FFT/N。"""
    n = len(xr_in)
    xr = list(xr_in)
    xi = list(xi_in)
    # bit reversal
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            xr[i], xr[j] = xr[j], xr[i]
            xi[i], xi[j] = xi[j], xi[i]
    wr, wi = make_twiddles(n)
    length = 2
    while length <= n:
        half = length // 2
        step = n // length
        for i in range(0, n, length):
            for k in range(half):
                u_r, u_i = xr[i + k], xi[i + k]
                v_r, v_i = xr[i + k + half], xi[i + k + half]
                t_r = qmul(v_r, wr[k * step]) - qmul(v_i, wi[k * step])
                t_i = qmul(v_r, wi[k * step]) + qmul(v_i, wr[k * step])
                # 每级除 2，用 round-half-even 防溢出
                xr[i + k] = sat16(rshift_even(u_r + t_r, 1))
                xi[i + k] = sat16(rshift_even(u_i + t_i, 1))
                xr[i + k + half] = sat16(rshift_even(u_r - t_r, 1))
                xi[i + k + half] = sat16(rshift_even(u_i - t_i, 1))
        length <<= 1
    return xr, xi


def part_fft() -> None:
    print("== 定点 FFT (N=64, Q1.15) vs 浮点参考 ==")
    n = 64
    rng = np.random.default_rng(7)
    f1, f2 = 7, 19
    sig = (0.5 * np.cos(2 * np.pi * f1 * np.arange(n) / n)
           + 0.25 * np.cos(2 * np.pi * f2 * np.arange(n) / n)
           + rng.normal(0, 0.01, n))
    xr = [to_q15(float(v)) for v in sig]
    xi = [to_q15(0.0) for v in sig]
    fr, fi = fft_q15(xr, xi)
    ref = np.fft.fft(sig) / n                       # 与每级 /2 的总 1/N 对齐
    fixed = np.array([complex(from_q15(a), from_q15(b)) for a, b in zip(fr, fi)])
    # 只比较幅度谱（相位有量化误差，更敏感）
    mag_ref = np.abs(ref)
    mag_fix = np.abs(fixed)
    # 在峰值附近把幅度换算成“原始 FFT 量纲”比较误差
    scale = n
    err = mag_fix * scale - mag_ref * scale
    sqnr = 10 * np.log10(np.sum((mag_ref * scale) ** 2) / np.sum(err ** 2))
    bins_fix = np.argsort(mag_fix)[-4:][::-1]
    bins_ref = np.argsort(mag_ref)[-4:][::-1]
    print(f"float top bins : {sorted(bins_ref.tolist())}")
    print(f"fixed top bins : {sorted(bins_fix.tolist())}")
    print(f"magnitude SQNR = {sqnr:.2f} dB  max_abs_err = {np.abs(err).max():.4f} (FFT raw units)")
    for k in (f1, f2):
        print(f"bin {k:2d}: float={mag_ref[k]*scale:.4f} fixed={mag_fix[k]*scale:.4f} "
              f"err={(mag_fix[k]-mag_ref[k])*scale:+.4f}")
    # 溢出演示：不缩放 / 不舍入，直接加
    big = [to_q15(0.8)] * n
    print(f"0.8 quantized={big[0]} (0x{big[0]&0xFFFF:04x}); "
          f"若不用 int32 累加/缩放，16-bit 加法会溢出: 0.8+0.8 -> "
          f"{from_q15(sat16(big[0]+big[0])):.4f} (饱和) vs "
          f"{from_q15(((big[0]*2+32768)%65536)-32768):.4f} (回绕)")


# ---------------------------------------------------------------- 定点 CFAR
def ca_cfar_power(power: np.ndarray, n_ref: int, n_guard: int, alpha: float) -> np.ndarray:
    """1D CA-CFAR（不含边界处理），返回检测 mask。"""
    n = power.size
    det = np.zeros(n, dtype=bool)
    half = n_ref // 2
    for i in range(n_guard + half, n - n_guard - half):
        left = power[i - n_guard - half:i - n_guard]
        right = power[i + n_guard + 1:i + n_guard + 1 + half]
        noise = np.mean(np.concatenate([left, right]))
        det[i] = power[i] > alpha * noise
    return det


def part_cfar() -> None:
    print("== 定点 CA-CFAR vs 浮点 ==")
    n = 64
    rng = np.random.default_rng(11)
    sig = (0.6 * np.cos(2 * np.pi * 5 * np.arange(n) / n)
           + 0.35 * np.cos(2 * np.pi * 23 * np.arange(n) / n)
           + rng.normal(0, 0.08, n))
    xr = [to_q15(float(v)) for v in sig]
    xi = [to_q15(0.0) for v in sig]
    fr, fi = fft_q15(xr, xi)
    # 定点功率：re/im 是 Q15 -> 平方和是 Q30
    p_fix_q30 = np.array([a * a + b * b for a, b in zip(fr, fi)], dtype=np.int64)
    ref = np.fft.fft(sig) / n
    p_ref = np.abs(ref) ** 2
    n_ref, n_guard = 16, 2
    pfa = 1e-4
    alpha = n_ref * (pfa ** (-1.0 / n_ref) - 1.0)
    # alpha 量化到 Q16.16
    alpha_q16 = int(round(alpha * (1 << 16)))
    det_ref = ca_cfar_power(p_ref, n_ref, n_guard, alpha)
    det_fix = np.zeros(n, dtype=bool)
    half = n_ref // 2
    for i in range(n_guard + half, n - n_guard - half):
        left = p_fix_q30[i - n_guard - half:i - n_guard]
        right = p_fix_q30[i + n_guard + 1:i + n_guard + 1 + half]
        noise_q30 = int(np.sum(np.concatenate([left, right]))) // n_ref
        # threshold = alpha_q16 * noise_q30 >> 16
        thresh = (alpha_q16 * noise_q30) >> 16
        det_fix[i] = int(p_fix_q30[i]) > thresh
    print(f"alpha={alpha:.4f} -> Q16.16={alpha_q16} decode={alpha_q16/(1<<16):.4f} "
          f"rel_err={abs(alpha_q16/(1<<16)-alpha)/alpha*100:.3f}%")
    print(f"float detections : {np.flatnonzero(det_ref).tolist()}")
    print(f"fixed detections : {np.flatnonzero(det_fix).tolist()}")
    print(f"match={np.array_equal(det_ref, det_fix)}  "
          f"mismatch={np.flatnonzero(det_ref ^ det_fix).tolist()}")


def main() -> None:
    part_q_format()
    print()
    part_round_overflow()
    print()
    part_fft()
    print()
    part_cfar()


if __name__ == "__main__":
    main()
