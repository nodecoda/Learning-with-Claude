#!/usr/bin/env python3
"""Ch 12：ADC 采样、OVP/UVP/OCP/OTP/SCP 去抖、NTC、软启动与热降额。

覆盖：
- 12-bit ADC 读 VBUS（7:1 分压）的分辨率与换算；
- NTC 分压（10k / β=3950）随温度变化，硬件比较器阈值与软件查表；
- ProtectionMonitor 的 5ms 去抖：瞬态尖峰不跳闸，持续故障才跳闸；
- 软启动对输出电容浪涌电流的抑制（限流斜坡）；
- 结温降额：给定 Rth / 环境温度求可持续电流；
- 硬件比较器快速关断 + 软件确认锁存的分工。

边界：保护阈值、热阻、软启动时间均为参数化教学假设；真实整定需按器件规格书、
安规要求和示波器/电子负载/温箱测量完成（hardware_lab=guided）。
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from charger_power import PowerStage, ProtectionMonitor

VREF_V = 3.3
ADC_BITS = 12
VBUS_DIVIDER = 7.0


def vbus_to_code(vbus_mv: float, divider: float = VBUS_DIVIDER,
                 vref_v: float = VREF_V, bits: int = ADC_BITS) -> int:
    raw = round((vbus_mv / 1000.0 / divider) / vref_v * (2 ** bits - 1))
    return max(0, min(2 ** bits - 1, raw))


def code_to_vbus(code: int, divider: float = VBUS_DIVIDER,
                 vref_v: float = VREF_V, bits: int = ADC_BITS) -> float:
    return code / (2 ** bits - 1) * vref_v * 1000.0 * divider


def ntc_r_ohm(temp_c: float, r25_ohm: float = 10_000.0, beta: float = 3950.0) -> float:
    t_k = temp_c + 273.15
    return r25_ohm * math.exp(beta * (1.0 / t_k - 1.0 / 298.15))


def ntc_divider_mv(temp_c: float, r_series_ohm: float = 10_000.0,
                   vref_v: float = VREF_V) -> float:
    """Vref -- R_series -- NODE -- NTC -- GND；温度升高时 NODE 电压下降。"""
    r_ntc = ntc_r_ohm(temp_c)
    return vref_v * 1000.0 * r_ntc / (r_series_ohm + r_ntc)


def check_debounce(vbus_mv: int, ibus_ma: int, tj_c: float) -> dict:
    """2ms 尖峰后恢复正常，应不跳闸；持续 6ms 故障应在 5ms 去抖后跳闸。"""
    spike_mon = ProtectionMonitor(debounce_ms=5)
    for _ in range(2):
        spike_mon.sample(vbus_mv, ibus_ma, tj_c, dt_ms=1)
    spike_cleared = (spike_mon.tripped is None
                     and spike_mon.sample(5000, 500, 40.0, dt_ms=1) is None)

    sustained = ProtectionMonitor(debounce_ms=5)
    trip_ms = None
    code = None
    for ms in range(1, 7):
        f = sustained.sample(vbus_mv, ibus_ma, tj_c, dt_ms=1)
        if f is not None and code is None:
            code, trip_ms = f.code, ms
    return {"spike_rejected": spike_cleared, "fault_code": code, "trip_ms": trip_ms,
            "latched": sustained.tripped is not None}


def inrush_peak_a(cap_uf: float, vout_v: float, rise_ms: float) -> float:
    return cap_uf * 1e-6 * vout_v / (rise_ms * 1e-3)


def soft_start(cap_uf: float, vout_v: float, target_ms: float, *,
               i_limit_a: float = 3.0, dt_ms: float = 0.1) -> tuple[float, float]:
    """返回 (实际到达时间 ms, 峰值电流 A)；超过限流时按恒流斜坡延长。"""
    c = cap_uf * 1e-6
    dv_per_ms = vout_v / target_ms
    i_needed = c * dv_per_ms * 1000.0
    i_applied = min(i_needed, i_limit_a)
    v = 0.0
    elapsed = 0.0
    while v < vout_v - 1e-9 and elapsed < 1000.0:
        v = min(vout_v, v + i_applied * (dt_ms * 1e-3) / c)
        elapsed += dt_ms
    return elapsed, i_applied


def max_current_for_derate(stage: PowerStage, vout_mv: int,
                           i_max_ma: int = 5000) -> int:
    lo, hi = 0, i_max_ma
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if stage.operate(vout_mv, mid)["tj_c"] <= stage.derate_tj_c:
            lo = mid
        else:
            hi = mid - 1
    return lo


def main() -> None:
    print("== 1. VBUS ADC 采样（12-bit，Vref=3.3V，分压 7:1） ==")
    lsb_mv = VREF_V * 1000.0 / (2 ** ADC_BITS - 1) * VBUS_DIVIDER
    print(f"full_scale={VREF_V * VBUS_DIVIDER:.2f}V lsb={lsb_mv:.2f}mV")
    for vbus in (5000, 9000, 15000, 20000, 21000, 23000):
        code = vbus_to_code(vbus)
        print(f"vbus={vbus:5d}mV -> code={code:4d} -> decoded={code_to_vbus(code):8.1f}mV")

    print("\n== 2. NTC 分压（R25=10k, β=3950, R_series=10k, Vref=3.3V） ==")
    otp_threshold_mv = ntc_divider_mv(110.0)
    print(f"software OTP threshold at 110C: V_ntc={otp_threshold_mv:.1f}mV")
    for temp_c in (25, 60, 85, 100, 110, 125):
        r = ntc_r_ohm(temp_c)
        mv = ntc_divider_mv(temp_c)
        code = round(mv / (VREF_V * 1000.0) * (2 ** ADC_BITS - 1))
        print(f"T={temp_c:3d}C R_ntc={r:8.1f}Ohm V_ntc={mv:6.1f}mV "
              f"code={code:4d} hardware_otp={mv <= otp_threshold_mv}")

    print("\n== 3. 故障去抖（debounce=5ms；2ms 尖峰 vs 6ms 持续） ==")
    cases = [
        ("OVP", 22000, 2000, 55.0),
        ("UVP", 4000, 200, 55.0),
        ("OCP", 20000, 3600, 55.0),
        ("OTP", 20000, 2000, 112.0),
        ("SCP", 100, 1000, 55.0),
    ]
    for name, vbus, ibus, tj in cases:
        r = check_debounce(vbus, ibus, tj)
        print(f"{name:<3} spike_rejected={r['spike_rejected']} "
              f"trip_code={r['fault_code']} trip_ms={r['trip_ms']} latched={r['latched']}")

    print("\n== 4. 软启动浪涌抑制（Cout=470uF, Vout=20V, 限流 3A） ==")
    for target_ms in (1.0, 5.0, 20.0):
        i_need = inrush_peak_a(470.0, 20.0, target_ms)
        elapsed, i_peak = soft_start(470.0, 20.0, target_ms)
        print(f"target_rise={target_ms:4.1f}ms i_needed={i_need:6.2f}A "
              f"limited={i_peak:5.2f}A actual_rise={elapsed:5.1f}ms")

    print("\n== 5. 热降额（20V 输出，Tj 降额点 95C，最大 125C） ==")
    hot = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=45.0)
    op5a = hot.operate(20000, 5000)
    derated_ma = max_current_for_derate(hot, 20000)
    op_d = hot.operate(20000, derated_ma)
    print(f"ambient=45C request=5000mA -> Tj={op5a['tj_c']}C derate={op5a['derate']} "
          f"p_out={op5a['p_out_w']}W")
    print(f"derated_to={derated_ma}mA -> p_out={op_d['p_out_w']}W Tj={op_d['tj_c']}C")
    for ambient_c in (25, 35, 45, 55):
        st = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=ambient_c)
        imax = max_current_for_derate(st, 20000)
        op = st.operate(20000, imax)
        print(f"ambient={ambient_c:2d}C -> max_i={imax:4d}mA p_out={op['p_out_w']:5.1f}W "
              f"Tj={op['tj_c']:5.1f}C")

    print("\n== 6. 硬件比较器 vs 软件确认（教学时序） ==")
    timing = [
        ("OVP/SCP 硬件比较器", "<=1us", "直接关断 gate driver / VBUS 开关"),
        ("OCP 逐周期比较器", "<=1us", "逐周期限流或锁存"),
        ("MCU ADC 轮询 10kHz", "100us/次", "软件滤波 + 状态机确认"),
        ("5 点软件去抖", "500us", "锁存故障、记录日志、按策略重试"),
    ]
    for name, latency, action in timing:
        print(f"{name:<20} {latency:<10} {action}")
    print("策略：比较器先保安全，软件再去抖确认并在恢复条件满足后解锁。")
    print("boundary: thresholds/timing are teaching values; hardware_lab=guided for real trips")


if __name__ == "__main__":
    main()
