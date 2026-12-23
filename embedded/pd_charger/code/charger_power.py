#!/usr/bin/env python3
"""充电器功率级教学模型：buck-boost 占空比、PPS 量化、效率/热、保护、电池曲线、多口预算。

重要边界：
- 这是用于理解机制的理想化模型，不是电源仿真器（SPICE/PLECS 级）。
- 所有物理参数（效率、Rth、电感、阈值）都是显式传入的教学假设；
  真实产品必须用示波器、电子负载、温箱和功率计实测（本课标为 guided）。
"""
from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# PPS/AVS 量化
# ---------------------------------------------------------------------------
def quantize_pps(voltage_mv: int, current_ma: int, *,
                 min_mv: int = 3300, max_mv: int = 21000,
                 max_ma: int = 3000) -> tuple[int, int]:
    """把 PPS 目标值按 20mV / 50mA 步进量化并钳位到 APDO 范围。"""
    v = max(min_mv, min(max_mv, voltage_mv))
    i = max(0, min(max_ma, current_ma))
    v = (v // 20) * 20
    i = (i // 50) * 50
    return v, i


def quantize_avs(voltage_mv: int, current_ma: int, *,
                 min_mv: int = 15000, max_mv: int = 48000,
                 max_ma: int = 5000) -> tuple[int, int]:
    """AVS 目标值按 100mV / 50mA 步进量化（PD 3.1 EPR AVS）。"""
    v = max(min_mv, min(max_mv, voltage_mv))
    i = max(0, min(max_ma, current_ma))
    v = (v // 100) * 100
    i = (i // 50) * 50
    return v, i


# ---------------------------------------------------------------------------
# 功率级 / 热模型
# ---------------------------------------------------------------------------
@dataclass
class PowerStage:
    """理想化的可编程 buck-boost 功率级。

    输入：前级 DC bus 电压 vin_mv、目标输出 vout_mv、负载电流 iload_ma。
    输出：占空比、电感纹波、效率、损耗、结温、纹波与压降。
    """

    vin_mv: int = 24000
    inductance_uh: float = 10.0
    freq_khz: float = 300.0
    efficiency: float = 0.93
    rth_c_per_w: float = 8.0
    ambient_c: float = 25.0
    max_tj_c: float = 125.0
    derate_tj_c: float = 95.0
    pcb_ripple_mv: float = 30.0

    def mode(self, vout_mv: int) -> str:
        if vout_mv < self.vin_mv:
            return "buck"
        if vout_mv > self.vin_mv:
            return "boost"
        return "buck-boost"

    def duty(self, vout_mv: int) -> float:
        """理想 CCM 占空比：buck D=Vout/Vin；boost D=1-Vin/Vout。"""
        if vout_mv <= 0:
            raise ValueError("vout must be positive")
        if vout_mv < self.vin_mv:
            return vout_mv / self.vin_mv
        if vout_mv > self.vin_mv:
            return 1.0 - self.vin_mv / vout_mv
        return 0.5

    def inductor_ripple_ma(self, vout_mv: int) -> float:
        """理想 CCM 电感纹波电流（A -> mA）。

        buck:  ΔI = (Vin - Vout) * D / (L * f)
        boost: ΔI = Vin * D / (L * f)
        """
        period_us = 1_000_000.0 / (self.freq_khz * 1000.0)  # us
        if vout_mv < self.vin_mv:
            d = vout_mv / self.vin_mv
            volt_sec = (self.vin_mv - vout_mv) * period_us * d * 1e-9  # mV * us -> V*s
        else:
            d = 1.0 - self.vin_mv / vout_mv
            volt_sec = self.vin_mv * period_us * d * 1e-9
        ripple_a = volt_sec / (self.inductance_uh * 1e-6)
        return ripple_a * 1000.0

    def operate(self, vout_mv: int, iload_ma: int) -> dict:
        """按负载计算输出功率、输入功率、损耗、结温与降额系数。"""
        vout_mv = int(vout_mv)
        iload_ma = max(0, int(iload_ma))
        p_out_w = vout_mv * iload_ma / 1_000_000.0
        # 轻载效率下降是常见现象；用简单教学模型：30% 以下线性降低。
        load_frac = iload_ma / 3000.0 if iload_ma else 0.0
        eff = self.efficiency
        if load_frac < 0.3:
            eff = self.efficiency * (0.75 + 0.25 * (load_frac / 0.3))
        eff = max(0.5, min(0.99, eff))
        p_in_w = p_out_w / eff if p_out_w else 0.0
        p_loss_w = p_in_w - p_out_w
        tj_c = self.ambient_c + p_loss_w * self.rth_c_per_w
        if tj_c <= self.derate_tj_c:
            derate = 1.0
        elif tj_c >= self.max_tj_c:
            derate = 0.0
        else:
            span = self.max_tj_c - self.derate_tj_c
            derate = (self.max_tj_c - tj_c) / span
        return {
            "mode": self.mode(vout_mv),
            "duty": round(self.duty(vout_mv), 4),
            "ripple_ma": round(self.inductor_ripple_ma(vout_mv), 1),
            "p_out_w": round(p_out_w, 2),
            "p_in_w": round(p_in_w, 2),
            "p_loss_w": round(p_loss_w, 2),
            "eff": round(eff, 4),
            "tj_c": round(tj_c, 1),
            "derate": round(derate, 3),
            "ripple_mv": self.pcb_ripple_mv,
        }


# ---------------------------------------------------------------------------
# 保护
# ---------------------------------------------------------------------------
@dataclass
class ProtectionFault:
    code: str
    name: str
    detail: str
    latched: bool = True


@dataclass
class ProtectionMonitor:
    ovp_mv: int = 21500
    uvp_mv: int = 4500
    ocp_ma: int = 3300
    otp_c: float = 110.0
    scp_mv: int = 500
    scp_ma: int = 500
    debounce_ms: int = 5
    recover_ms: int = 2000
    tripped: ProtectionFault | None = None
    _count_ms: int = 0
    _clear_ms: int = 0

    def sample(self, vbus_mv: int, ibus_ma: int, tj_c: float, dt_ms: int = 1) -> ProtectionFault | None:
        """输入一次采样；持续 debounce_ms 才跳闸（模拟硬件比较器 + 软件确认）。"""
        if self.tripped is not None:
            if not self.tripped.latched:
                self._clear_ms += dt_ms
                if self._clear_ms >= self.recover_ms and self._in_range(vbus_mv, ibus_ma, tj_c):
                    self.tripped = None
                    self._clear_ms = 0
                    self._count_ms = 0
            return self.tripped

        fault = self._classify(vbus_mv, ibus_ma, tj_c)
        if fault is None:
            self._count_ms = 0
            return None
        self._count_ms += dt_ms
        if self._count_ms >= self.debounce_ms:
            self.tripped = fault
            self._count_ms = 0
            self._clear_ms = 0
            return fault
        return None

    def _in_range(self, vbus_mv: int, ibus_ma: int, tj_c: float) -> bool:
        return (self.uvp_mv <= vbus_mv <= self.ovp_mv and ibus_ma <= self.ocp_ma
                and tj_c < self.otp_c)

    def _classify(self, vbus_mv: int, ibus_ma: int, tj_c: float) -> ProtectionFault | None:
        if vbus_mv <= self.scp_mv and ibus_ma >= self.scp_ma:
            return ProtectionFault("SCP", "SHORT_CIRCUIT", f"vbus={vbus_mv}mV ibus={ibus_ma}mA")
        if vbus_mv > self.ovp_mv:
            return ProtectionFault("OVP", "OVERVOLTAGE", f"vbus={vbus_mv}mV > {self.ovp_mv}mV")
        if ibus_ma > self.ocp_ma:
            return ProtectionFault("OCP", "OVERCURRENT", f"ibus={ibus_ma}mA > {self.ocp_ma}mA")
        if vbus_mv < self.uvp_mv:
            return ProtectionFault("UVP", "UNDERVOLTAGE", f"vbus={vbus_mv}mV < {self.uvp_mv}mV")
        if tj_c >= self.otp_c:
            return ProtectionFault("OTP", "OVERTEMPERATURE", f"tj={tj_c}°C >= {self.otp_c}°C")
        return None


# ---------------------------------------------------------------------------
# 电池充电曲线
# ---------------------------------------------------------------------------
@dataclass
class Battery:
    capacity_mah: float = 5000.0
    soc_pct: float = 20.0
    cells: int = 1
    v_full_mv: int = 4200
    v_empty_mv: int = 3000
    v_precharge_mv: int = 3000
    i_cc_ma: int = 3000
    r_internal_mohm: float = 80.0
    mode: str = "IDLE"
    terminated: bool = False
    samples: list[dict] = field(default_factory=list)

    @property
    def v_ocv_mv(self) -> int:
        # 线性 OCV 近似，用于教学曲线（真实 Li-ion OCV 是查表/曲线）
        return int(self.v_empty_mv + (self.v_full_mv - self.v_empty_mv) * self.soc_pct / 100.0)

    @property
    def v_terminal_mv(self) -> int:
        return int(self.v_ocv_mv + self.i_charge_ma * self.r_internal_mohm / 1000.0)

    i_charge_ma: int = 0

    def _cc_terminal_mv(self) -> int:
        return int(self.v_ocv_mv + self.i_cc_ma * self.r_internal_mohm / 1000.0)

    def step(self, dt_s: int, charger_v_mv: int, charger_i_ma: int) -> dict:
        if self.terminated or self.soc_pct >= 100.0:
            self.mode = "DONE"
            self.i_charge_ma = 0
            return self._snapshot(dt_s, 0, 0)
        if self.v_ocv_mv <= self.v_precharge_mv and self.soc_pct < 10.0:
            self.mode = "PRECHARGE"
            i_target = self.i_cc_ma // 10
        else:
            # CV 判断：CC 电流下的端电压达到充电器设定电压，进入 CV
            if self._cc_terminal_mv() >= charger_v_mv - 20:
                self.mode = "CV"
                i_target = int((charger_v_mv - self.v_ocv_mv) / max(1e-6, self.r_internal_mohm / 1000.0))
            else:
                self.mode = "CC"
                i_target = self.i_cc_ma
        i = max(0, min(i_target, charger_i_ma))
        if self.mode == "CV" and i < self.i_cc_ma // 10:
            self.terminated = True
            self.mode = "DONE"
            i = 0
        self.i_charge_ma = i
        capacity_ah = self.capacity_mah / 1000.0
        self.soc_pct = min(100.0, self.soc_pct + (i / 1000.0) * (dt_s / 3600.0) / capacity_ah * 100.0)
        return self._snapshot(dt_s, charger_v_mv, i)

    def _snapshot(self, dt_s: int, v_set_mv: int, i_ma: int) -> dict:
        return {
            "mode": self.mode,
            "soc_pct": round(self.soc_pct, 2),
            "v_ocv_mv": self.v_ocv_mv,
            "v_term_mv": int(self.v_ocv_mv + i_ma * self.r_internal_mohm / 1000.0),
            "i_ma": i_ma,
            "v_set_mv": v_set_mv,
            "terminated": self.terminated,
            "dt_s": dt_s,
        }

    def run(self, charger_v_mv: int, charger_i_ma: int, *, dt_s: int = 60,
            max_steps: int = 240) -> list[dict]:
        self.samples = []
        for _ in range(max_steps):
            s = self.step(dt_s, charger_v_mv, charger_i_ma)
            self.samples.append(s)
            if s["terminated"]:
                break
        return self.samples


# ---------------------------------------------------------------------------
# 多口功率预算
# ---------------------------------------------------------------------------
@dataclass
class PortRequest:
    name: str
    requested_w: float
    min_w: float = 5.0


def allocate_power(total_w: float, requests: list[PortRequest]) -> dict[str, float]:
    """按“保最小、按比例、向下取整到 PDO 常见档位”的方式分配总功率。

    注意：这是教学用分配策略，不是任何厂商的专有算法。
    """
    if total_w <= 0:
        raise ValueError("total_w must be positive")
    alloc = {r.name: 0.0 for r in requests}
    remaining = total_w
    # 1) 先满足每口最小值
    for r in requests:
        give = min(r.min_w, remaining)
        alloc[r.name] = give
        remaining -= give
    # 2) 按剩余需求比例分配
    while remaining > 1e-6:
        demands = {r.name: max(0.0, r.requested_w - alloc[r.name]) for r in requests}
        total_demand = sum(demands.values())
        if total_demand <= 1e-6:
            break
        for r in requests:
            share = remaining * (demands[r.name] / total_demand)
            alloc[r.name] += share
        remaining = 0.0
    # 3) 取整到 0.5W，便于展示
    return {k: round(min(v, total_w), 1) for k, v in alloc.items()}


def main() -> None:
    print("== PPS 量化 ==")
    for req_v, req_i in [(5000, 3000), (9003, 3010), (21001, 3500), (3000, 500)]:
        v, i = quantize_pps(req_v, req_i)
        print(f"request {req_v}mV/{req_i}mA -> PPS {v}mV/{i}mA")

    print("\n== 功率级 20V/3.25A (65W) ==")
    ps = PowerStage(vin_mv=24000)
    op = ps.operate(20000, 3250)
    print(op)
    print("== 功率级 5V/2A 轻载 ==")
    print(ps.operate(5000, 2000))
    print("== 功率级 20V/5A 过热降额 ==")
    ps_hot = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=45.0)
    print(ps_hot.operate(20000, 5000))

    print("\n== 保护跳闸 ==")
    mon = ProtectionMonitor(debounce_ms=5)
    for ms in range(1, 8):
        f = mon.sample(22000, 2000, 60.0)
        print(f"t={ms}ms fault={f.code if f else None}")
    print("latched:", mon.tripped)

    print("\n== 1S 5000mAh 电池 CC/CV 曲线（充电器 4200mV/3000mA） ==")
    bat = Battery(capacity_mah=5000, soc_pct=20)
    samples = bat.run(4200, 3000, dt_s=60, max_steps=240)
    seen = []
    for s in samples:
        if not seen or seen[-1][0] != s["mode"]:
            seen.append((s["mode"], s["soc_pct"], s["v_term_mv"], s["i_ma"]))
    for mode, soc, v, i in seen:
        print(f"mode={mode:<9} soc={soc:6.2f}% v_term={v}mV i={i}mA")
    print(f"steps={len(samples)} final={samples[-1]}")

    print("\n== 65W 双口分配 ==")
    reqs = [PortRequest("laptop", 65.0), PortRequest("phone", 20.0)]
    print(allocate_power(65.0, reqs))


if __name__ == "__main__":
    main()
