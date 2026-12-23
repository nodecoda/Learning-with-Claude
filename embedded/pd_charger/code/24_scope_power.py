#!/usr/bin/env python3
"""Ch 24：示波器/电源测量计算（教学模型）。

覆盖：差分探头/CMRR、纹波、负载瞬态、效率、PF/THD、BMC 位时间、采样率/带宽。
边界：波形为确定性合成样本；真实测量需示波器/电子负载/功率计校准（guided）。
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pd_core import bmc_encode

BMC_BIT_RATE_KBPS = 270.0

@dataclass
class DifferentialProbe:
    attenuation: float = 10.0
    bandwidth_mhz: float = 100.0
    cmrr_db: float = 60.0
    max_diff_mv: float = 8000.0
    max_cm_mv: float = 60000.0

    def measure(self, v_diff_mv: float, v_cm_mv: float = 0.0) -> dict:
        cm_err = v_cm_mv / (10 ** (self.cmrr_db / 20.0))
        scope_v = (v_diff_mv + cm_err) / 1000.0 / self.attenuation
        return {"scope_v": round(scope_v, 4), "cm_error_mv": round(cm_err, 3),
                "reported_mv": round(scope_v * self.attenuation * 1000.0, 2),
                "in_range": abs(v_diff_mv) <= self.max_diff_mv and abs(v_cm_mv) <= self.max_cm_mv}

def ripple_stats(samples_mv: list[float]) -> dict:
    if not samples_mv:
        raise ValueError("empty samples")
    mean = sum(samples_mv) / len(samples_mv)
    ac_rms = math.sqrt(sum((x - mean) ** 2 for x in samples_mv) / len(samples_mv))
    return {"mean_mv": round(mean, 2),
            "vpp_mv": round(max(samples_mv) - min(samples_mv), 2),
            "ac_rms_mv": round(ac_rms, 2)}

def transient_droop(samples_mv: list[float], t_us: list[float],
                    nominal_mv: float, tol_pct: float = 0.5) -> dict:
    if not samples_mv or len(samples_mv) != len(t_us):
        raise ValueError("samples/time axis mismatch")
    lo = min(samples_mv); i_min = samples_mv.index(lo)
    tol = nominal_mv * tol_pct / 100.0
    rec = next((round(t_us[j] - t_us[i_min], 2) for j in range(i_min, len(samples_mv))
                if abs(samples_mv[j] - nominal_mv) <= tol), None)
    return {"droop_mv": round(nominal_mv - lo, 2), "min_mv": round(lo, 2),
            "recover_us": rec, "tol_mv": round(tol, 1)}

def droop_model(i_step_ma: float, esr_mohm: float, c_out_uf: float,
                t_response_us: float) -> dict:
    esr_mv = i_step_ma * esr_mohm / 1000.0
    cap_mv = (i_step_ma / 1000.0) * (t_response_us * 1e-6) / (c_out_uf * 1e-6) * 1000.0
    return {"esr_mv": round(esr_mv, 2), "cap_mv": round(cap_mv, 2),
            "total_mv": round(esr_mv + cap_mv, 2)}

def efficiency(vout_mv: int, iout_ma: float, vin_mv: int, iin_ma: float) -> dict:
    p_out = vout_mv * iout_ma / 1e6
    p_in = vin_mv * iin_ma / 1e6
    return {"p_out_w": round(p_out, 3), "p_in_w": round(p_in, 3),
            "loss_w": round(p_in - p_out, 3),
            "eff_pct": round(100.0 * p_out / p_in, 2) if p_in else 0.0}

def synth_waveforms(n: int = 2000, fs_hz: float = 10000.0, f0_hz: float = 50.0,
                    phase_deg: float = 30.0,
                    harmonics: tuple[tuple[int, float], ...] = ((3, 0.30), (5, 0.15))):
    v, i = [], []
    phi = math.radians(phase_deg)
    for k in range(n):
        w = 2.0 * math.pi * f0_hz * k / fs_hz
        v.append(230.0 * math.sqrt(2) * math.sin(w))
        val = math.sin(w - phi) + sum(a * math.sin(h * w) for h, a in harmonics)
        i.append(10.0 * math.sqrt(2) * val)
    return v, i

def estimate_pf_thd(v: list[float], i: list[float], f0_hz: float, fs_hz: float) -> dict:
    n = len(v)
    if n != len(i) or n < 16:
        raise ValueError("need equal-length waveforms with >=16 samples")
    vm, im = sum(v) / n, sum(i) / n
    v = [x - vm for x in v]; i = [x - im for x in i]
    vrms = math.sqrt(sum(x * x for x in v) / n); irms = math.sqrt(sum(x * x for x in i) / n)
    p = sum(a * b for a, b in zip(v, i)) / n
    step = 2.0 * math.pi * f0_hz / fs_hz

    def coeff(sig: list[float], h: int) -> tuple[float, float]:
        c = 2.0 / n * sum(sig[k] * math.cos(h * step * k) for k in range(n))
        s = 2.0 / n * sum(sig[k] * math.sin(h * step * k) for k in range(n))
        return c, s

    a1, b1 = coeff(i, 1); i1 = math.hypot(a1, b1)
    harm = sum(c * c + s * s for c, s in (coeff(i, h) for h in range(2, 16)))
    thd = math.sqrt(harm) / i1 if i1 else 0.0
    av1, bv1 = coeff(v, 1)
    p1 = 0.5 * (av1 * a1 + bv1 * b1)
    s1 = (math.hypot(av1, bv1) / math.sqrt(2)) * (i1 / math.sqrt(2))
    return {"vrms": round(vrms, 2), "irms": round(irms, 2), "p_w": round(p, 2),
            "pf": round(p / (vrms * irms), 4) if vrms * irms else 0.0,
            "thd_pct": round(thd * 100.0, 2), "displacement_pf": round(p1 / s1, 4) if s1 else 0.0}

def measure_bmc_bit_time(bits: str, samples_per_bit: int = 10,
                         sample_rate_hz: float = 2_700_000.0) -> dict:
    if samples_per_bit % 2:
        raise ValueError("samples_per_bit must be even (2 levels per bit)")
    levels = [lv for lv in bmc_encode(bits) for _ in range(samples_per_bit // 2)]
    edges = [k for k in range(1, len(levels)) if levels[k] != levels[k - 1]]
    if len(edges) < 2:
        raise ValueError("not enough transitions to measure bit time")
    period_us = 1e6 / sample_rate_hz
    half_bit = min(edges[k] - edges[k - 1] for k in range(1, len(edges))) * period_us
    bit_us = 2.0 * half_bit; kbps = 1000.0 / bit_us
    return {"edges": len(edges), "half_bit_us": round(half_bit, 4),
            "bit_time_us": round(bit_us, 4), "bit_rate_kbps": round(kbps, 2),
            "error_pct": round(100.0 * (kbps - BMC_BIT_RATE_KBPS) / BMC_BIT_RATE_KBPS, 2)}

def bandwidth_plan(tr_ns: float | None = None, max_freq_mhz: float | None = None, oversample: float = 5.0) -> dict:
    if tr_ns is not None:
        bw_mhz = 0.35 / (tr_ns * 1e-9) / 1e6
    elif max_freq_mhz is not None:
        bw_mhz = max_freq_mhz
    else:
        raise ValueError("need rise time or max frequency")
    return {"min_bw_mhz": round(bw_mhz, 3),
            "recommended_bw_mhz": round(2.0 * bw_mhz, 3),
            "recommended_fs_msa": round(oversample * bw_mhz, 3)}

def main() -> None:
    print("== 1. 差分探头 ==")
    probe = DifferentialProbe(attenuation=10.0, bandwidth_mhz=100.0, cmrr_db=60.0)
    print(f"10x/100MHz/CMRR=60dB diff=20V cm=1V -> {probe.measure(20000.0, 1000.0)}")
    hv = DifferentialProbe(attenuation=100.0, bandwidth_mhz=50.0, cmrr_db=80.0,
                           max_diff_mv=100000.0)
    print(f"100x/50MHz/CMRR=80dB diff=20V cm=1V -> {hv.measure(20000.0, 1000.0)}")

    print("\n== 2. 纹波（5MSa/s 合成样本，含 300kHz 基波与 600kHz 谐波） ==")
    ripple = [20000.0 + 55.0 * math.sin(2 * math.pi * 300e3 * k / 5e6)
              + 8.0 * math.sin(2 * math.pi * 600e3 * k / 5e6) for k in range(200)]
    print(ripple_stats(ripple))

    print("\n== 3. 负载瞬态压降 ==")
    t_us = [0, 10, 20, 30, 40, 50, 60, 70, 80]
    wave = [20000, 20000, 19820, 19860, 19930, 19980, 19995, 20000, 20000]
    meas = transient_droop(wave, t_us, 20000.0, tol_pct=0.5)
    model = droop_model(i_step_ma=2000, esr_mohm=25, c_out_uf=470, t_response_us=30)
    print(f"measured={meas}")
    print(f"model={model} error_vs_measured="
          f"{100.0 * (meas['droop_mv'] - model['total_mv']) / model['total_mv']:.2f}%")

    print("\n== 4. 效率（20V/3.25A 输出，24.1V/2.85A 输入） ==")
    print(efficiency(20000, 3250, 24100, 2850))

    print("\n== 5. 功率因数 / THD 估算（50Hz，230Vrms，电流含 3/5 次谐波） ==")
    v, i = synth_waveforms()
    print(estimate_pf_thd(v, i, 50.0, 10000.0))
    print("提示：PF = 位移因数 / sqrt(1+THD^2)；非线性负载 THD 高会拉低 PF。")

    print("\n== 6. BMC 位时间测量（2.7MSa/s，10 采样/bit） ==")
    bmc = measure_bmc_bit_time("1011001011100101")
    print(bmc)
    print(f"目标 {BMC_BIT_RATE_KBPS:.0f} kbps -> bit={1000.0/BMC_BIT_RATE_KBPS:.4f} us，"
          f"实测误差 {bmc['error_pct']:+.2f}%")

    print("\n== 7. 采样率 / 带宽要求 ==")
    for name, kw in [("BMC 270kbps (tr=100ns)", {"tr_ns": 100.0}),
                     ("BMC 270kbps (half-bit=1.85us)", {"max_freq_mhz": 0.54}),
                     ("Buck 纹波 300kHz (5次谐波=1.5MHz)", {"max_freq_mhz": 1.5}),
                     ("负载瞬态 tr=20us", {"tr_ns": 20000.0})]:
        print(f"{name:<34} {bandwidth_plan(**kw)}")
    print("公式：BW≈0.35/tr；推荐采样率≈5×BW；存储深度 = 采样率×捕获窗口。")
    print("限制：BMC 位时间为合成波形；真实边沿抖动/探头负载效应需示波器实测（guided）。")

if __name__ == "__main__":
    main()
