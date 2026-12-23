#!/usr/bin/env python3
"""Ch 34：系统设计全流程 + 65W 双口 PD 充电器方案评审模拟。

流程：需求 -> 器件选型 -> 架构 -> 状态机 -> 测试 -> 量产。
所有指标/选型为教学示例（非具体产品实测）；真实项目需按目标市场法规、器件 datasheet、
线缆/设备兼容性矩阵与实验室数据逐项确认（guided）。
"""
from __future__ import annotations
from dataclasses import dataclass, field

REQUIREMENTS = [
    ("REQ-01", "输入 90-264Vac / 47-63Hz，满足目标市场安规与 EMC", "电网模拟器 + EMC/安规实验室"),
    ("REQ-02", "双口总功率 65W：单口 20V/3.25A；双口 45W+20W", "电子负载 + 功率分析仪"),
    ("REQ-03", "PDO：5V/9V/15V/20V Fixed + PPS 3.3-21V/3A；BC1.2 回退", "PD 协议分析仪/合规套件"),
    ("REQ-04", "效率 >= 89% @ 20V/3.25A；待机 < 0.21W（按目标市场核对）", "功率分析仪 + 能耗法规核对"),
    ("REQ-05", "25C 满载可长期工作；45C 降额；115C OTP 保护", "温箱 + 热电偶 + 满载老化"),
    ("REQ-06", "OVP/OCP/OTP/SCP；VBUS 放电到 vSafe0V；故障可诊断", "故障注入 + 示波器"),
    ("REQ-07", "安规/EMC：如 EN 62368-1、EN 55032 Class B（按市场）", "第三方认证预测试"),
    ("REQ-08", "热插拔、3A/5A 线缆、dead-battery 5V 启动、插拔寿命", "兼容性矩阵 + 插拔循环"),
    ("REQ-09", "固件：看门狗、故障日志、产线校准与升级接口", "FCT/HIL + 故障注入"),
    ("REQ-10", "BOM/体积/散热目标与第二来源（具体数值由项目定义）", "成本表 + DFM 评审"),
]

BOM = [
    ("AC-DC 级", "65-75W 反激 + 同步整流 + 安规器件", "单路隔离输出，成本/效率平衡；EMI 与变压器需实测"),
    ("中间母线", "24V 母线（+ 母线电容/泄放）", "高于 20V 输出；需验证输入跌落与瞬态余量"),
    ("输出功率级", "双路同步 buck + 每口 VBUS load switch", "每口独立调压/限流/关断；若 20V 余量不足改 buck-boost"),
    ("协议控制", "MCU（2x UCPD 或 MCU + 2x TCPC）", "单 UCPD 实例不够双口；外挂 TCPC 便于复用协议栈"),
    ("采样保护", "每口电流采样 + 独立硬件 OVP/OCP + NTC", "软件失效时硬件兜底；阈值由电阻/基准决定"),
    ("放电/热管理", "VBUS 放电开关 + 变压器/功率管/PCB NTC", "detach/故障快速泄放；热折返采集最热点"),
]

TEST_PLAN = [
    ("T-01", "PD 合规", "PD 协议分析仪/合规套件跑 PDO、Request/Accept/PS_RDY、Soft/Hard Reset、PPS", "全部通过", "EVT/DVT"),
    ("T-02", "PPS 精度", "20mV/50mA 步进、负载瞬态、纹波、不同线缆", "误差/纹波在规格内", "DVT"),
    ("T-03", "保护", "OVP/OCP/OTP/SCP/短路/反接/线缆短路故障注入", "按规格关断/锁存/恢复", "EVT/DVT"),
    ("T-04", "热与降额", "25C/45C 满载 4h + 温升 + OTP 触发/恢复", "不超温，降额符合曲线", "DVT/PVT"),
    ("T-05", "效率/待机", "20V/3.25A、5V/3A、空载、待机功耗", "满足 REQ-04", "DVT"),
    ("T-06", "兼容性", "笔记本/手机/平板/游戏机 + 3A/5A/EPR 线 + 100+ 插拔", "无死机/掉压/误判", "DVT/PVT"),
    ("T-07", "EMC/安规", "传导/辐射、ESD、浪涌、hi-pot、温升/异常测试", "取得预认证通过", "DVT/PVT"),
    ("T-08", "量产测试", "ICT/FCT、校准上下限、看门狗、固件升级/回滚", "直通率与一致性达标", "PVT/MP"),
]

PRODUCTION = [
    "DFM/DFT：测试点、ICT/FCT 夹具、烧录与校准工位、可维修性",
    "校准：VBUS/IBUS 两点校准（增益+偏置）、OVP/OCP 阈值、PPS 精度抽检",
    "追溯：SN 条码绑定固件版本、测试记录、关键器件批次；异常品隔离",
    "可靠性：老化/burn-in、HALT、ORT 抽检、插拔寿命与跌落",
    "认证与变更：USB-IF/安规/EMC 证书；PCN/ECN 与固件签名/回滚策略",
]

REVIEW = [
    ("架构", "单个 UCPD 外设管不了双口 -> 明确 2x UCPD 或 MCU+2x TCPC，按键位与成本二选一"),
    ("电源", "24V 母线在输入跌落/满载时可能逼近 20V 输出 -> 验证母线最低电压，预留 buck-boost 方案"),
    ("协议", "双口插入时先降 A 再升 B；重协商顺序错会触发 OCP/VBUS 跌落 -> 固件状态机强制顺序 + 软启动"),
    ("热", "OTP 锁存还是自动恢复 -> 采用锁存到重新插拔（安全优先），并保留 10C 回差测试项"),
    ("规格", "PPS 上限 3A，21V 时约 63W，不宣称 65W PPS -> 规格书如实标注 PPS 范围"),
    ("范围", "240W EPR 不在 65W 项目范围 -> 明确 out of scope，记录下一代升级路径"),
]

INTERVIEW = [
    ("为什么用 24V 母线 + 双 buck？", "每口独立调压、限流和故障隔离，便于双口动态分配；代价是双路 BOM/面积，需验证母线余量。"),
    ("双口插入如何避免 VBUS 跌落/过流？", "先重协商高优先级口降功率，再给低优先级口升功率；配合软启动/限流/电流前馈和 OCP 验证，遵守 PD 时序。"),
    ("PPS 与 Fixed PDO 的区别？", "Fixed 是固定电压档；PPS APDO 支持 20mV/50mA 连续调压，RDO 带目标电压/电流，对环路、ADC/DAC 精度要求更高。"),
    ("MCU 死机如何保证安全？", "独立硬件 OVP/OCP/OTP 比较器 + 栅极关断 + VBUS 放电 + 看门狗 + 安全锁存，并用 FMEA 验证单点故障。"),
    ("怎么做兼容性/协议测试？", "充电器 x 设备 x 线缆矩阵 + 负例注入 + 协议抓包（PDO/RDO/trace）+ 长时老化，输出兼容性报告与 quirk 列表。"),
    ("3A/5A 线缆怎么处理？", "5A 需 e-marker 线；请求超出线缆能力必须降流（如 20V/3A），无 e-marker 时不得宣称 5A。"),
    ("量产如何保证 20mV 精度？", "VBUS 采样两点校准 + 温度补偿 + 产线上下限判定 + 批次抽检与统计过程控制。"),
    ("下一代 240W EPR 要改什么？", "48V/5A 功率级与耐压/安规、EPR e-marker、PD3.1 Enter_EPR/KeepAlive、热与保护重新评估、重新认证。"),
]

@dataclass
class DualPort65WModel:
    ports: dict[str, str] = field(default_factory=lambda: {"A": "", "B": ""})
    contracts: dict[str, str] = field(default_factory=lambda: {"A": "OFF", "B": "OFF"})
    state: str = "IDLE"
    temp_c: float = 25.0
    t_ms: int = 0
    trace: list[str] = field(default_factory=list)

    def _log(self, text: str) -> None:
        self.trace.append(f"t={self.t_ms:5d}ms [{self.state:<11}] {text}")

    def _apply_contracts(self, reason: str) -> None:
        a_on, b_on = bool(self.ports["A"]), bool(self.ports["B"])
        if self.state == "FAULT_SAFE" or not (a_on or b_on):
            self.contracts = {"A": "OFF", "B": "OFF"}
            self._log(f"{reason}: A=OFF B=OFF")
            return
        if a_on and not b_on:
            self.contracts = {"A": "20V/3.25A (65W)", "B": "OFF"}
        elif b_on and not a_on:
            self.contracts = {"A": "OFF", "B": "9V/2.22A (20W)"}
        elif self.temp_c <= 80:
            self.contracts = {"A": "15V/3A (45W)", "B": "9V/2.22A (20W)"}
        elif self.temp_c <= 95:
            self.contracts = {"A": "15V/2.96A (44.4W)", "B": "5V/1A (5W)"}
        elif self.temp_c <= 105:
            self.contracts = {"A": "15V/2.26A (33.9W)", "B": "5V/1A (5W)"}
        else:
            self.contracts = {"A": "9V/2.26A (20.3W)", "B": "5V/1A (5W)"}
        self._log(f"{reason}: A={self.contracts['A']} B={self.contracts['B']}")

    def plug(self, port: str, device: str) -> None:
        if self.state == "FAULT_SAFE":
            self._log(f"plug {port}={device} rejected: FAULT_SAFE latched; cool + reset required")
            return
        self.ports[port] = device
        self.state = "ACTIVE_DUAL" if all(self.ports.values()) else "ACTIVE_SINGLE"
        self.t_ms += 100
        self._log(f"CC attach {port}={device}, tCCDebounce=100ms; Source_Capabilities -> Request/Accept/PS_RDY")
        self._apply_contracts("contract")

    def set_temp(self, temp_c: float) -> None:
        self.temp_c = temp_c
        if temp_c >= 115:
            self.state, self.t_ms = "FAULT_SAFE", self.t_ms + 5
            self._apply_contracts(f"OTP {temp_c}C -> VBUS off + latch")
        else:
            self.state, self.t_ms = "RENEGOTIATE", self.t_ms + 25
            self._apply_contracts(f"foldback {temp_c}C: renegotiate")

    def unplug(self, port: str) -> None:
        self.ports[port], self.t_ms = "", self.t_ms + 100
        if self.state == "FAULT_SAFE":
            self._log(f"detach {port} while FAULT_SAFE latched")
            self._apply_contracts("safe state")
            return
        self.state = "ACTIVE_SINGLE" if any(self.ports.values()) else "IDLE"
        self._log(f"detach {port}; VBUS discharge; re-advertise Source_Capabilities")
        self._apply_contracts("renegotiate")

    def recover(self, temp_c: float) -> None:
        self.ports, self.state, self.temp_c, self.t_ms = {"A": "", "B": ""}, "IDLE", temp_c, self.t_ms + 500
        self._log(f"latch cleared after cool to {temp_c}C; replug required")
        self._apply_contracts("safe idle")

def main() -> None:
    print("== 1. 需求（65W 双口 PD 充电器，教学示例） ==")
    for rid, req, verify in REQUIREMENTS:
        print(f"  {rid} {req}\n       验证：{verify}")
    print("\n== 2. 器件选型 ==")
    for block, choice, why in BOM:
        print(f"  {block:<10} {choice:<38} {why}")
    print("\n== 3. 架构框图 ==")
    print("""  AC ─▶ EMI/保险丝 ─▶ 整流 ─▶ 65-75W 反激 ─▶ 24V 母线 ─┬─▶ Sync Buck A ─▶ Load SW A ─▶ USB-C A
                                                    └─▶ Sync Buck B ─▶ Load SW B ─▶ USB-C B
  MCU(协议+策略) ─ I2C/GPIO ─▶ TCPC/UCPD x2、功率级 PWM、电流采样、NTC、放电开关
  保护：每口硬件 OVP/OCP + 母线/变压器 OTP；VBUS 放电；PD 合同来自 TCPM/TCPC""")
    print("\n== 4. 状态机与方案评审模拟 ==")
    m = DualPort65WModel()
    for port, dev in [("A", "laptop"), ("B", "phone")]:
        m.plug(port, dev)
    for tj in (95, 105, 118):
        m.set_temp(tj)
    m.unplug("A"); m.unplug("B")
    m.plug("A", "laptop")          # FAULT_SAFE 锁存期间应被拒绝
    m.recover(40)
    m.plug("A", "laptop")
    for line in m.trace:
        print(" ", line)
    print("  状态集：IDLE / ACTIVE_SINGLE / ACTIVE_DUAL / RENEGOTIATE / FAULT_SAFE")
    print("\n== 5. 测试计划 ==")
    for tid, item, method, criteria, stage in TEST_PLAN:
        print(f"  {tid} {item:<8} [{stage:<7}] {method} | 通过标准：{criteria}")
    print("\n== 6. 量产要点 ==")
    for item in PRODUCTION:
        print("  -", item)
    print("\n== 7. 评审意见与结论（Conditional PASS） ==")
    for who, finding in REVIEW:
        print(f"  [{who}] {finding}")
    print("  结论：条件通过；EVT 前关闭：双口 UCPD/TCPC 选型、24V 母线最低电压、重协商顺序与 OCP 验证。")
    print("\n== 8. Interview 题与答案要点 ==")
    for q, a in INTERVIEW:
        print(f"  Q: {q}\n     A: {a}")
    print("\n== 9. 结论 ==")
    print("评审把需求/选型/架构/状态机/测试/量产串成闭环；所有指标必须由实测与认证数据回填（guided）。")

if __name__ == "__main__":
    main()
