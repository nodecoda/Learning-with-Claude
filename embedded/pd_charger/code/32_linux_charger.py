#!/usr/bin/env python3
"""Ch 32：Linux 充电栈概念模型（power_supply / charger IC / fuel gauge / thermal / DT-ACPI / 策略）。

概念模型 + 数据流图：不访问真实内核接口。power_supply 属性名与单位按内核 ABI 文档理解，
但具体节点名、DT binding 与 ACPI 方法随平台/驱动变化，均需在目标机核实（guided）。
"""
from __future__ import annotations
import os, sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from charger_power import Battery, PowerStage  # noqa: E402

DATAFLOW = """\
  AC/DC 或 USB-C VBUS
        │
        ├─[PD/TCPM 合同: 5V/9V/15V/20V, Ilim]──┐
        │                                      ▼
        │                         ┌──────────────────────────┐
        │                         │ Charger IC (buck/boost)  │──VBAT/IBAT──▶ Battery
        │                         │ 输入限流/CC-CV/终止/看门狗 │◀──I2C/ADC──── Fuel Gauge
        │                         └───────────┬──────────────┘                │
        │                                     │ Tj/IRQ                        │ OCV/SOC/Temp
        ▼                                     ▼                               ▼
  power_supply(USB/MAINS)           thermal framework              power_supply(BATTERY)
  online/voltage_now/current_now    zone trips / cooling                capacity/temp/status
        │                                     │                               │
        └──────────────▶ Charging Policy（内核驱动或用户态守护进程）◀──────────┘
                                   │
                                   ▼  sysfs / uevent / 日志 / 调试节点
"""

@dataclass
class ChargerPolicy:
    """充电策略教学模型：CC/CV + 温度折返 + PD 输入功率上限。"""
    v_charge_mv: int = 4200
    i_cc_ma: int = 3000
    temp_warn_c: float = 40.0
    temp_cutoff_c: float = 55.0
    system_load_w: float = 5.0

    def current_limit(self, temp_c: float, contract_w: float) -> tuple[int, str]:
        if temp_c >= self.temp_cutoff_c:
            return 0, f"thermal cutoff ({temp_c:.1f}C >= {self.temp_cutoff_c:g}C)"
        if temp_c > self.temp_warn_c:
            frac = (self.temp_cutoff_c - temp_c) / (self.temp_cutoff_c - self.temp_warn_c)
            i_lim = int(500 + frac * (self.i_cc_ma - 500))
            reason = f"thermal derate ({temp_c:.1f}C)"
        else:
            i_lim, reason = self.i_cc_ma, "full CC"
        p_avail = max(0.0, contract_w * 0.90 - self.system_load_w)  # 90%=教学效率假设
        i_input = int(p_avail * 1_000_000 / self.v_charge_mv)
        if i_input < i_lim:
            i_lim, reason = i_input, f"PD input power limit ({contract_w:g}W)"
        i_lim = max(0, (i_lim // 50) * 50)
        return min(i_lim, self.i_cc_ma), reason

@dataclass
class ChargerSimResult:
    ambient_c: float
    rows: list[dict] = field(default_factory=list)
    transitions: list[dict] = field(default_factory=list)

def simulate(ambient_c: float, contract_w: float = 65.0, *, steps: int = 100) -> ChargerSimResult:
    """简单热容模型：I2R 温升 T_target = ambient + 5*I(A)，一阶滞后 0.3/步。"""
    bat, pol = Battery(capacity_mah=5000, soc_pct=20), ChargerPolicy()
    ps = PowerStage(vin_mv=20000, rth_c_per_w=8.0, ambient_c=ambient_c)
    temp_c, res, prev = ambient_c, ChargerSimResult(ambient_c), None
    for step in range(steps):
        i_lim, reason = pol.current_limit(temp_c, contract_w)
        s = bat.step(60, pol.v_charge_mv, i_lim)
        temp_c += (ambient_c + 5.0 * (s["i_ma"] / 1000.0) - temp_c) * 0.3
        op = ps.operate(pol.v_charge_mv, max(1, s["i_ma"]))
        row = {"step": step, "mode": s["mode"], "soc": s["soc_pct"], "i_ma": s["i_ma"],
               "v_term": s["v_term_mv"], "temp_c": round(temp_c, 1), "limit_ma": i_lim,
               "reason": reason, "p_out_w": op["p_out_w"], "tj_c": op["tj_c"]}
        res.rows.append(row)
        key = (row["mode"], row["reason"])
        if key != prev:
            res.transitions.append(row)
            prev = key
        if s["terminated"]:
            break
    return res

def power_supply_view(row: dict, contract_w: float) -> list[str]:
    """把内部状态映射为 power_supply class 概念视图（单位按 ABI 文档，节点名 guided）。"""
    vbus_mv = 20000 if contract_w >= 65 else (9000 if contract_w >= 18 else 5000)
    i_in_ma = int(row["p_out_w"] / 0.90 * 1_000_000 / vbus_mv) if vbus_mv else 0
    status = "Charging" if row["i_ma"] > 0 else "Not charging"
    if row["mode"] == "DONE":
        status = "Full"
    return [
        f"/sys/class/power_supply/<usb>/    (节点名 guided)  type=USB status={status} online=1 "
        f"voltage_now={vbus_mv * 1000} current_now={i_in_ma * 1000} usb_type=PD",
        f"/sys/class/power_supply/<battery>/ (节点名 guided) type=BATTERY status={status} "
        f"capacity={int(row['soc'])} voltage_now={row['v_term'] * 1000} "
        f"current_now={row['i_ma'] * 1000} temp={int(row['temp_c'] * 10)}",
        f"说明：voltage_now 单位 µV、current_now 单位 µA、temp 单位 0.1°C（ABI 文档）；"
        f"实际属性名与单位以目标内核驱动为准（guided）",
    ]

def main() -> None:
    print("== 1. Linux 充电数据流（概念模型） ==")
    print(DATAFLOW)

    print("== 2. power_supply class 角色（概念） ==")
    roles = [
        ("USB/MAINS", "适配器/端口供电能力与在线状态", "online, voltage_now, current_now, usb_type"),
        ("BATTERY", "电池状态与电量计结果", "status, capacity, voltage_now, current_now, temp"),
        ("charger IC", "驱动常注册充电器对象或通过 USB/MAINS 汇总", "status, charge_type, constant_charge_current_max"),
        ("thermal", "独立 thermal zone / cooling device 与 charger 联动", "/sys/class/thermal/ 下 zone 名 platform-specific"),
    ]
    for who, role, props in roles:
        print(f"  {who:<11} {role:<34} 关键属性：{props}")
    print("  注意：/sys/class/power_supply/ 是稳定类目录；节点名/属性实现依驱动，未实测均 guided。")

    print("\n== 3. 输入功率上限映射（PD 合同 -> 可充电电流，教学效率 90%，系统负载 5W） ==")
    for label, w in [("5V/3A", 15.0), ("9V/2A", 18.0), ("15V/3A", 45.0), ("20V/3.25A", 65.0)]:
        pol = ChargerPolicy()
        i_lim, reason = pol.current_limit(25.0, w)
        print(f"  {label:<9} {w:5.1f}W -> I_charge<={i_lim}mA ({reason})")

    print("\n== 4. 常温 25C 充电（20% SOC, 5000mAh, 4.2V/3A CC-CV） ==")
    r25 = simulate(25.0)
    for t in r25.transitions:
        print(f"  step={t['step']:3d} mode={t['mode']:<9} soc={t['soc']:5.1f}% "
              f"i={t['i_ma']:4d}mA v_term={t['v_term']}mV T={t['temp_c']}C ({t['reason']})")
    last25 = r25.rows[-1]
    print(f"  final: soc={last25['soc']}% mode={last25['mode']} steps={len(r25.rows)} "
          f"T={last25['temp_c']}C P_out={last25['p_out_w']}W")

    print("\n== 5. 高温 38C 热折返充电（同一电池/策略） ==")
    r38 = simulate(38.0)
    for t in r38.transitions:
        print(f"  step={t['step']:3d} mode={t['mode']:<9} soc={t['soc']:5.1f}% "
              f"i={t['i_ma']:4d}mA T={t['temp_c']}C ({t['reason']})")
    last38 = r38.rows[-1]
    print(f"  final: soc={last38['soc']}% mode={last38['mode']} steps={len(r38.rows)} "
          f"T={last38['temp_c']}C")

    print("\n== 6. 高温 58C 截止保护 ==")
    r58 = simulate(58.0, steps=20)
    print(f"  steps={len(r58.rows)} final_mode={r58.rows[-1]['mode']} "
          f"i={r58.rows[-1]['i_ma']}mA limit={r58.rows[-1]['limit_ma']}mA reason={r58.rows[-1]['reason']}")

    print("\n== 7. power_supply 快照（概念映射） ==")
    mid = r38.rows[len(r38.rows) // 2]
    for line in power_supply_view(mid, 65.0):
        print(" ", line)

    print("\n== 8. DT / ACPI 概念片段（property 名/方法随 binding 与平台变化, guided） ==")
    print("""\
  /* Device Tree 示意：实际 compatible/reg/interrupts 以目标板 DT 与 binding 文档为准 */
  charger@6b {
      compatible = "<vendor>,<charger>";   /* 占位，需核对 binding */
      reg = <0x6b>;
      interrupts = <...>;                  /* GPIO/IRQ 由板级决定 */
      monitored-battery = <&battery>;      /* 常见 power_supply 关联方式之一（以 binding 为准） */
  };
  ACPI 平台：AC adapter / battery 由 ACPI AC/Battery 驱动暴露；充电 IC 可走 I2C/ACPI 设备节点，
  控制充电的 _DSM/厂商 method 因平台而异，需查 DSDT/SSDT 与厂商文档（guided）。""")

    print("\n== 9. 结论 ==")
    print("Linux 充电 = power_supply 统一暴露 + charger IC/fuel gauge/thermal 协作 + 策略层限流。")
    print("调试顺序：确认 PD 合同 -> 输入限流 -> charger 寄存器/状态 -> gauge/thermal -> 策略日志（guided）。")

if __name__ == "__main__":
    main()
