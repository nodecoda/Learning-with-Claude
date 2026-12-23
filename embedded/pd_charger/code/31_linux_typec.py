#!/usr/bin/env python3
"""Ch 31：Linux Type-C/PD 栈概念模型（typec class / TCPM / TCPCI / FUSB302 / UCSI / mux / altmode）。

本脚本只模拟拓扑、事件与寄存器视图，不依赖真实内核或硬件：
- 路径/属性名以 Linux Documentation/ABI/testing/sysfs-class-typec 与 driver-api 文档为概念依据；
- FUSB302 寄存器名、debugfs 入口和具体 sysfs 节点名随内核版本/驱动/平台变化，
  本机无 Type-C 硬件，所有未实测项均标 guided，需在目标机核实。
"""
from __future__ import annotations
import os, sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pd_core import PD_TIMING_MS, PDSimulator, standard_source_pdos  # noqa: E402

TOPOLOGY = """\
[SoC / AP]                                [TCPC / PHY]                [USB-C Connector]
  typec class  <--- sysfs / uevent --->                                   CC1 / CC2
  TCPM 状态机   <--- I2C / TCPCI ----->  FUSB302 / TCPCI 寄存器          VBUS / GND
  typec mux    <--- GPIO / I2C ------>   lane mux (SS/USB2/DP)  ------> USB2 / SuperSpeed / DP
  altmode bus  <--- VDM (PD 报文) ---->   DP Alt Mode 协商
  power_supply <--- ADC / fuel gauge ->   VBUS 电压电流
  UCSI 可选路径: SoC UCSI <-> EC/PD controller <-> Connector（与 TCPM 二选一，依平台）"""

GUIDED_CHECKS = [
    "ls -l /sys/class/typec/",
    "cat /sys/class/typec/port0/{orientation,power_role,data_role,vconn_role}",
    "lsmod | grep -E 'tcpm|tcpci|fusb302|ucsi|typec'",
    "dmesg | grep -iE 'tcpm|typec|fusb302|tcpci|ucsi'",
    "find /sys/kernel/debug -maxdepth 2 \\( -iname '*tcpm*' -o -iname '*typec*' \\) 2>/dev/null",
    "ls /sys/class/power_supply/ && udevadm info -q property -p /sys/class/typec/port0",
]

@dataclass
class TypecEvent:
    t_ms: int
    layer: str
    text: str

@dataclass
class TypecStackModel:
    """TCPM/TCPC/typec class/mux/altmode 的概念联调模型。"""
    pdos: list = field(default_factory=lambda: standard_source_pdos("65w"))
    orientation: str = "none"
    power_role: str = "unattached"
    data_role: str = "unattached"
    vconn_role: str = "none"
    mux_state: str = "safe(no lanes)"
    altmode: str = "none"
    contract: str = "none"
    vbus_mv: int = 0
    current_ma: int = 0
    regs: dict[str, dict[str, str]] = field(default_factory=dict)
    events: list[TypecEvent] = field(default_factory=list)

    def log(self, t_ms: int, layer: str, text: str) -> None:
        self.events.append(TypecEvent(t_ms, layer, text))

    def plug_and_negotiate(self, t0: int = 0) -> PDSimulator:
        # 1) CC attach 中断 + 去抖 + 读 TCPC 状态寄存器
        self.regs["INTERRUPTA"] = {"I_CC": "1 (attach)", "I_BC_LVL": "1"}
        self.log(t0, "TCPC", "IRQ: CC attach detected (CC1/CC2 comparator)")
        self.log(t0 + PD_TIMING_MS["tCCDebounce"], "TCPM",
                 f"tCCDebounce={PD_TIMING_MS['tCCDebounce']}ms -> attached")
        self.regs["STATUS0A"] = {"BC_LVL": "3 (3A Rp)", "COMP": "1"}
        self.regs["SWITCHES0"] = {"PU_EN": "1 (Rp)", "CC1": "on", "CC2": "off"}
        self.regs["SWITCHES1"] = {"POWERROLE": "source", "AUTO_CRC": "1"}
        self.orientation, self.power_role = "normal (CC1)", "source"
        self.data_role, self.vconn_role = "host", "source"
        self.vbus_mv = 5000
        self.mux_state = "usb2 + usb3(SS, orientation=normal)"
        self.log(t0 + 120, "typec-class",
                 f"port0: orientation={self.orientation} power_role={self.power_role} "
                 f"data_role={self.data_role} vconn_role={self.vconn_role}")
        # 2) TCPM 状态机 + PD 协商（复用 pd_core 的 Source/Sink 简化仿真）
        sim = PDSimulator(self.pdos)
        sim.attach()
        res = sim.request_fixed(4, 3250)
        self.contract = res.contract.describe()
        self.vbus_mv, self.current_ma = res.contract.voltage_mv, res.contract.current_ma
        self.regs["INTERRUPTA"] = {"I_TXSENT": "1", "I_CRC_CHK": "1"}
        self.log(t0 + 200, "TCPM", f"SRC_CAPABILITY -> Request/Accept/PS_RDY: {self.contract}")
        self.log(t0 + 210, "power_supply", f"VBUS {self.vbus_mv}mV/{self.current_ma}mA online")
        # 3) mux + DP Alt Mode 概念流程（VDM 细节见 Ch 08）
        self.altmode = "DisplayPort (4 lanes or 2 lanes, 依线缆/端口能力)"
        self.mux_state = "usb2 + DP altmode"
        for i, msg in enumerate(("Discover Identity(SOP'/SOP)", "Discover SVIDs(0xFF01=DP)",
                                 "Discover Modes", "Enter_Mode(DP) -> mux=DP")):
            self.log(t0 + 260 + i * 20, "altmode", msg)
        return sim

    def unplug(self, t0: int) -> None:
        self.log(t0, "TCPC", "IRQ: detach (CC open / Rd removed)")
        self.orientation, self.power_role, self.data_role = "none", "unattached", "unattached"
        self.vconn_role, self.altmode, self.contract = "none", "none", "none"
        self.mux_state, self.vbus_mv, self.current_ma = "safe(no lanes)", 0, 0
        self.log(t0 + 100, "TCPM", "SRC_UNATTACHED: VBUS 0V, mux safe, altmode exit, typec attrs cleared")

    def register_rows(self) -> list[tuple[str, str]]:
        base = [
            ("DEVICE_ID", "TCPC 型号/版本（如 FUSB302 类 PHY；概念）"),
            ("CONTROL0", "HOST_CUR / INT_MASK（主机电流与中断屏蔽）"),
            ("SWITCHES0", "PU_EN(Rp/Rd) / CC1 / CC2 开关"),
            ("SWITCHES1", "POWERROLE / AUTO_CRC / TX_CC"),
            ("CONTROL3", "SEND_HARD_RESET / AUTO_RETRY"),
            ("MASK", "M_BC_LVL / M_CRC_CHK / M_RX_EMPTY 等中断屏蔽"),
            ("STATUS0A/1A", "BC_LVL / COMP / TOGDONE / RXSOP"),
            ("INTERRUPTA/B", "I_CC / I_BC_LVL / I_TXSENT / I_CRC_CHK"),
            ("FIFO", "TX/RX 报文 FIFO（BMC 字节流）"),
        ]
        return [(name, f"{desc} | live={self.regs.get(name.split('/')[0], '未写入/概念')}")
                for name, desc in base]

    def sysfs_view(self) -> list[str]:
        return [
            "/sys/class/typec/        [类目录，ABI 文档有定义；具体节点名随硬件/驱动变化, guided]",
            f"  port0/                 orientation={self.orientation} power_role={self.power_role} "
            f"data_role={self.data_role} vconn_role={self.vconn_role}",
            "  port0-partner/         对端 identity/PD 对象（若驱动导出；节点存在性 guided）",
            f"  PD 合同视图（概念）     {self.contract} | VBUS={self.vbus_mv}mV/{self.current_ma}mA",
            "  /sys/class/power_supply/ VBUS/充电节点名因平台而异（guided）",
        ]

    def debugfs_view(self) -> list[str]:
        host = "存在" if os.path.isdir("/sys/class/typec") else "不存在（本机无 Type-C sysfs，未实测）"
        return [
            f"host /sys/class/typec: {host}",
            "debugfs: tcpm/typec 调试入口的目录与文件名随内核版本/配置变化（guided，不声明具体路径）",
            "核实方式：mount | grep debugfs; find /sys/kernel/debug -maxdepth 2 -iname '*tcpm*' 2>/dev/null",
            "说明：debugfs 不是稳定 ABI，生产诊断优先用 tracing/动态调试与 dmesg（guided）",
        ]

def main() -> None:
    print("== 1. Linux Type-C/PD 栈拓扑（概念） ==")
    print(TOPOLOGY)
    print("\n职责：TCPM=端口策略状态机；TCPC=PHY/寄存器；TCPCI=统一寄存器接口；")
    print("      UCSI=平台固件/EC 接口；typec class=sysfs 用户态入口；mux/altmode=数据通道。")

    print("\n== 2. 事件序列：插入 -> 去抖 -> PD 合同 -> mux/DP Alt Mode ==")
    model = TypecStackModel()
    model.plug_and_negotiate(t0=0)
    for ev in model.events:
        print(f"t={ev.t_ms:4d}ms [{ev.layer:<11}] {ev.text}")

    print("\n== 3. TCPC 寄存器视图（教学简化；地址/位域以 datasheet 与 Linux fusb302.c 为准, guided） ==")
    for name, desc in model.register_rows():
        print(f"  {name:<13} {desc}")

    print("\n== 4. sysfs / typec class 视图（概念） ==")
    for line in model.sysfs_view():
        print(" ", line)

    print("\n== 5. debugfs 视图与未实测提示（guided） ==")
    for line in model.debugfs_view():
        print(" ", line)

    print("\n== 6. 拔出清理 ==")
    model.unplug(t0=3000)
    for ev in model.events[-2:]:
        print(f"t={ev.t_ms:4d}ms [{ev.layer:<11}] {ev.text}")
    print("  结果:", model.sysfs_view()[1].strip(), "| mux=", model.mux_state)

    print("\n== 7. 目标机核实命令（guided） ==")
    for cmd in GUIDED_CHECKS:
        print("  $", cmd)

    print("\n== 8. 结论 ==")
    print("Linux 侧：TCPM 管策略，TCPC 管寄存器/PHY，typec class 暴露角色与连接，mux/altmode 管数据通道。")
    print("不要把 debugfs 当稳定接口；移植/调试前先确认内核版本、驱动与平台固件路径（guided）。")

if __name__ == "__main__":
    main()
