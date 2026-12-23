#!/usr/bin/env python3
"""Ch 11：CC/CV、PPS/AVS 量化、环路误差/纹波/负载瞬态与采样/PWM 分辨率。

覆盖：
- PPS 20mV/50mA 与 AVS 100mV/50mA 的向下量化、钳位与最坏误差；
- 1S 电池 CC → CV → DONE 曲线（复用 charger_power.Battery）；
- ADC 采样分辨率、PWM/DAC 步进与 20mV PPS 步进的关系；
- 静态误差预算、输出纹波与负载阶跃跌落/恢复（一阶近似）；
- 环路带宽与瞬态恢复时间的教学折中。

边界：环路为一阶线性近似，不是小信号 AC 扫描或实际补偿网络设计；
瞬态、纹波与稳定性必须用示波器/电子负载/环路分析仪实测（hardware_lab=guided）。
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from charger_power import Battery, quantize_avs, quantize_pps


@dataclass
class LoopPlant:
    """简化的可编程输出级 + ADC/PWM 分辨率模型。"""

    bandwidth_hz: float = 20_000.0
    zout_mohm: float = 20.0
    ripple_mv_pkpk: float = 24.0
    adc_bits: int = 12
    adc_vref_v: float = 3.3
    adc_divider: float = 8.0
    pwm_bits: int = 12
    vout_range_mv: int = 21_000

    def adc_lsb_mv(self) -> float:
        """折算到 VBUS 侧的 ADC 1 LSB（Vref/(2^N) * 分压比）。"""
        return self.adc_vref_v * 1000.0 / (2 ** self.adc_bits) * self.adc_divider

    def pwm_step_mv(self) -> float:
        """PWM/DAC 每个码对应的输出电压步进（满量程 21V）。"""
        return self.vout_range_mv / (2 ** self.pwm_bits - 1)

    def step_response(self, v_set_mv: float, i_step_ma: float, *,
                      settle_mv: float = 5.0, dt_us: float = 5.0,
                      max_ms: float = 5.0) -> dict:
        """负载阶跃 i_step_ma 下的跌落与一阶闭环恢复。"""
        droop = i_step_ma * self.zout_mohm / 1000.0
        v = v_set_mv - droop
        alpha = 1.0 - math.exp(-2.0 * math.pi * self.bandwidth_hz * dt_us * 1e-6)
        peak = droop
        settle_ms = None
        t_ms = 0.0
        for _ in range(int(max_ms * 1000.0 / dt_us)):
            v += alpha * (v_set_mv - v)
            t_ms += dt_us / 1000.0
            peak = max(peak, abs(v - v_set_mv))
            if settle_ms is None and abs(v - v_set_mv) <= settle_mv:
                settle_ms = t_ms
        return {
            "droop_mv": round(droop, 2),
            "peak_mv": round(peak, 2),
            "settle_ms": None if settle_ms is None else round(settle_ms, 3),
            "final_error_mv": round(v_set_mv - v, 3),
        }


def main() -> None:
    print("== 1. PPS 20mV/50mA 量化（向下取整 + 范围钳位） ==")
    for req_v, req_i in ((9003, 3010), (9019, 3049), (2000, 500), (22000, 5000)):
        v, i = quantize_pps(req_v, req_i, max_ma=5000)
        print(f"req={req_v:5d}mV/{req_i:4d}mA -> pps={v:5d}mV/{i:4d}mA "
              f"err=({v - req_v:+d}mV,{i - req_i:+d}mA)")

    print("\n== 2. AVS 100mV/50mA 量化（PD 3.1 EPR） ==")
    for req_v, req_i in ((28003, 5010), (15049, 5049), (14000, 500), (49000, 6000)):
        v, i = quantize_avs(req_v, req_i)
        print(f"req={req_v:5d}mV/{req_i:4d}mA -> avs={v:5d}mV/{i:4d}mA "
              f"err=({v - req_v:+d}mV,{i - req_i:+d}mA)")

    print("\n== 3. CC/CV 曲线：1S 5000mAh，充电器 4200mV/3000mA ==")
    bat = Battery(capacity_mah=5000, soc_pct=10.0, cells=1,
                  v_full_mv=4200, i_cc_ma=3000, r_internal_mohm=80.0)
    samples = bat.run(4200, 3000, dt_s=30, max_steps=600)
    transitions = []
    for s in samples:
        if not transitions or transitions[-1][0] != s["mode"]:
            transitions.append((s["mode"], s["soc_pct"], s["v_term_mv"], s["i_ma"]))
    for mode, soc, v_term, i_ma in transitions:
        print(f"mode={mode:<9} soc={soc:6.2f}% v_term={v_term}mV i={i_ma}mA")
    cv_errs = [abs(s["v_term_mv"] - s["v_set_mv"]) for s in samples if s["mode"] == "CV"]
    print(f"steps={len(samples)} final_mode={samples[-1]['mode']} "
          f"final_soc={samples[-1]['soc_pct']}% cv_max_err={max(cv_errs) if cv_errs else 0}mV")

    print("\n== 4. 采样与 PWM/DAC 分辨率 vs PPS 20mV 步进 ==")
    for bits in (10, 12, 14):
        plant = LoopPlant(adc_bits=bits, pwm_bits=bits)
        lsb = plant.adc_lsb_mv()
        step = plant.pwm_step_mv()
        verdict = "OK" if max(lsb, step) < 20.0 else "INSUFFICIENT"
        print(f"bits={bits:2d} adc_lsb={lsb:5.2f}mV pwm_step={step:5.2f}mV "
              f"20mV_codes={20.0 / step:5.2f} verdict={verdict}")

    print("\n== 5. 静态误差预算（12-bit ADC/PWM，1S 环路） ==")
    plant = LoopPlant()
    budget = {
        "pps_quant_half_step": 10.0,
        "adc_quant_half_lsb": round(plant.adc_lsb_mv() / 2.0, 2),
        "pwm_quant_half_step": round(plant.pwm_step_mv() / 2.0, 2),
        "ripple_half_pkpk": round(plant.ripple_mv_pkpk / 2.0, 2),
    }
    for k, v in budget.items():
        print(f"{k:<22} {v:5.2f}mV")
    print(f"static_total={sum(budget.values()):.2f}mV "
          f"ripple={plant.ripple_mv_pkpk:.1f}mVpp")
    for avg in (1, 4, 16):
        print(f"adc_avg={avg:2d} noise_reduction={math.sqrt(avg):.2f}x "
              f"(quantization unchanged)")

    print("\n== 6. 负载瞬态：0 -> 1500mA 阶跃，Zout=20mOhm，目标 20V ==")
    for fc in (2_000, 20_000, 100_000):
        p = LoopPlant(bandwidth_hz=fc)
        r = p.step_response(20_000, 1_500, settle_mv=5.0)
        print(f"fc={fc / 1000:5.0f}kHz droop={r['droop_mv']:5.1f}mV "
              f"peak={r['peak_mv']:5.1f}mV settle_5mV={r['settle_ms']}ms "
              f"final_err={r['final_error_mv']}mV")
    print("boundary: first-order loop model; stability/transient/ripple need scope measurement "
          "(hardware_lab=guided)")


if __name__ == "__main__":
    main()
