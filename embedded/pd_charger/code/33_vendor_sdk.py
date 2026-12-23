#!/usr/bin/env python3
"""Ch 33：厂商/方案对比与选型评分（STM32G0/G4 UCPD、TI TPS25750、Infineon CCG、FUSB302/TCPC、国产协议芯片）。

重要边界：
- 下方“事实摘要”为公开资料的概括，不保证覆盖所有子型号/固件版本/勘误；
- 所有 1-5 分均为教学打分，不是厂商基准测试结果；
- 选型前必须按 datasheet、SDK/许可、Linux 上游驱动、样品实测与供货情况逐项核实（guided）。
"""
from __future__ import annotations

CRITERIA = [
    ("epr", "EPR/PD3.1 与 48V 能力"),
    ("pps", "PPS/AVS 细调压与环路控制"),
    ("drp", "Source/Sink/DRP 角色与协议栈成熟度"),
    ("fw", "固件开放度/可定制性"),
    ("linux", "Linux 上游支持（TCPM/TCPC/UCSI）"),
    ("bom", "集成度与 BOM/面积"),
    ("tools", "SDK/工具链/文档"),
    ("supply", "供货、生命周期与第二来源"),
]
WEIGHTS = {"epr": 0.15, "pps": 0.15, "drp": 0.10, "fw": 0.15,
           "linux": 0.10, "bom": 0.10, "tools": 0.10, "supply": 0.15}

PLATFORMS = [
    {
        "name": "STM32G0 + UCPD",
        "summary": "Cortex-M0+ MCU 带 UCPD 外设，适合 Source/DRP 与功率级控制；UCPD 实例数与 PD 库/EPR 支持按具体型号核实。",
        "scores": {"epr": 3, "pps": 4, "drp": 5, "fw": 5, "linux": 1, "bom": 4, "tools": 5, "supply": 5},
    },
    {
        "name": "STM32G4 + UCPD",
        "summary": "Cortex-M4F + 高分辨率定时器/ADC/运放 + UCPD，适合数字电源与 PPS 精细控制；EPR/实例数需核对。",
        "scores": {"epr": 4, "pps": 5, "drp": 5, "fw": 5, "linux": 1, "bom": 4, "tools": 5, "supply": 4},
    },
    {
        "name": "TI TPS25750",
        "summary": "独立 Type-C/PD 控制器，集成度高、配置式开发；PD 版本、EPR、Source/Sink 能力与固件可定制度需查 TI 文档。",
        "scores": {"epr": 3, "pps": 4, "drp": 5, "fw": 2, "linux": 2, "bom": 5, "tools": 4, "supply": 4},
    },
    {
        "name": "Infineon CCG 系列",
        "summary": "EZ-PD CCG3/CCG5/CCG7/CCG8 等独立控制器，覆盖充电器/主机/扩展坞；型号间 PD 版本、EPR、端口数差异大。",
        "scores": {"epr": 4, "pps": 4, "drp": 5, "fw": 3, "linux": 2, "bom": 4, "tools": 4, "supply": 4},
    },
    {
        "name": "FUSB302 + Linux TCPM",
        "summary": "Type-C/PD PHY（CC 逻辑 + BMC PHY）配 Linux tcpm/tcpci；适合 SoC/笔记本/主机，EPR 取决于内核与 PHY 能力。",
        "scores": {"epr": 3, "pps": 4, "drp": 4, "fw": 3, "linux": 5, "bom": 3, "tools": 3, "supply": 3},
    },
    {
        "name": "FUSB302 + MCU 自研栈",
        "summary": "PHY 灵活但需自实现 TCPM/策略；协议一致性、认证与维护成本高，适合有协议积累的团队。",
        "scores": {"epr": 3, "pps": 4, "drp": 4, "fw": 5, "linux": 1, "bom": 3, "tools": 2, "supply": 3},
    },
    {
        "name": "国产协议芯片（占位）",
        "summary": "SC/IP/IW/SW 等系列型号众多，消费类快充常见；协议版本、PPS/AVS/EPR、固件开放度、Linux 支持差异极大。",
        "scores": {"epr": 3, "pps": 4, "drp": 5, "fw": 3, "linux": 1, "bom": 5, "tools": 3, "supply": 3},
    },
]

SCENARIO_WEIGHTS = {
    "65W 双口充电器（成本优先）": {"epr": 0.05, "pps": 0.10, "drp": 0.10, "fw": 0.20,
                                     "linux": 0.05, "bom": 0.15, "tools": 0.15, "supply": 0.20},
    "240W EPR 充电器（PD3.1）": {"epr": 0.30, "pps": 0.15, "drp": 0.10, "fw": 0.15,
                                   "linux": 0.05, "bom": 0.10, "tools": 0.10, "supply": 0.05},
    "Linux 主机/笔记本 Type-C": {"epr": 0.15, "pps": 0.10, "drp": 0.15, "fw": 0.10,
                                    "linux": 0.35, "bom": 0.05, "tools": 0.05, "supply": 0.05},
    "Turnkey 快速上市": {"epr": 0.04, "pps": 0.04, "drp": 0.04, "fw": 0.04,
                           "linux": 0.04, "bom": 0.50, "tools": 0.20, "supply": 0.10},
}

VERIFY_CHECKLIST = [
    "PD 版本与 EPR/AVS 支持：按具体子型号 datasheet、勘误与 SDK 版本确认（不要用系列名推断）",
    "角色：Source only / Sink only / DRP，是否支持 PR_Swap、Try.SRC/Try.SNK 与双端口",
    "PPS/AVS 精度与步进：20mV/50mA、EPR AVS 25mV RDO、环路与 ADC 分辨率",
    "48V 域安全：VBUS 耐压、隔离/驱动、OVP/OCP/OTP、故障锁存与放电",
    "固件开放度：SDK 许可、配置工具、补丁/源码可改范围、安全启动与升级",
    "Linux 支持：内核版本、驱动（tcpm/tcpci/fusb302/ucsi）、DT/ACPI 绑定、上游状态",
    "供应链：第二来源、生命周期、封装/热、MOQ/交期与授权代理",
    "合规与测试：USB-IF/PD 认证、EMC/安规、预认证报告与参考设计",
]


def weighted(scores: dict[str, int], weights: dict[str, float]) -> float:
    total = sum(weights.values())
    return round(sum(scores[k] * weights[k] for k in weights) / total, 2)


def rank(weights: dict[str, float]) -> list[tuple[str, float]]:
    return sorted(((p["name"], weighted(p["scores"], weights)) for p in PLATFORMS),
                  key=lambda x: x[1], reverse=True)


def main() -> None:
    print("== 0. 边界声明 ==")
    print("事实摘要 = 公开资料概括；1-5 分为教学打分，非实测/非厂商对比结论；选型前逐项核实（guided）。")

    print("\n== 1. 方案事实摘要（需按具体型号/版本核实） ==")
    for p in PLATFORMS:
        print(f"- {p['name']}: {p['summary']}")

    print("\n== 2. 评分维度与权重（通用综合） ==")
    for key, label in CRITERIA:
        print(f"  {key:<6} {WEIGHTS[key]:.2f}  {label}")

    print("\n== 3. 综合加权评分表（1-5 教学分） ==")
    header = f"{'方案':<24}" + "".join(f"{k:>7}" for k, _ in CRITERIA) + f"{'总分':>7}"
    print(header)
    for name, score in rank(WEIGHTS):
        p = next(x for x in PLATFORMS if x["name"] == name)
        row = f"{name:<24}" + "".join(f"{p['scores'][k]:>7}" for k, _ in CRITERIA)
        print(row + f"{score:>7.2f}")

    print("\n== 4. 场景加权排序（Top 3；权重随场景变化） ==")
    for scenario, weights in SCENARIO_WEIGHTS.items():
        top = rank(weights)[:3]
        line = " | ".join(f"{n} {s:.2f}" for n, s in top)
        print(f"  {scenario:<24}: {line}")

    print("\n== 5. 场景化建议（需结合核实清单，不构成选型结论） ==")
    advice = [
        ("65W 双口充电器", "优先评估 STM32G0/G4（固件可控、PPS 灵活）与高集成国产/CCG 方案；双端口确认 UCPD 实例数或外挂 TCPC。"),
        ("240W EPR 充电器", "只考虑明确支持 PD3.1 EPR 的子型号；先核实 48V 功率级、EPR e-marker 与 Enter_EPR/KeepAlive 测试，勿凭系列名选型。"),
        ("Linux 主机/笔记本", "优先 Linux 上游 TCPM 路径（FUSB302/TCPCI 或 UCSI）；确认内核版本、DT/ACPI 与 mux/altmode 支持。"),
        ("快速上市", "优先 Turnkey（TPS25750/CCG/国产成熟型号）；接受配置式开发对可定制性的限制，并准备第二来源。"),
    ]
    for title, text in advice:
        print(f"  [{title}] {text}")

    print("\n== 6. 选型前必须核实清单（guided） ==")
    for idx, item in enumerate(VERIFY_CHECKLIST, 1):
        print(f"  {idx}. {item}")

    print("\n== 7. 结论 ==")
    print("没有“通用最优”方案：65W 双口看固件/成本/双口资源；240W 看 EPR 实证；Linux 看上游驱动；量产看供货与工具链。")
    print("评分为教学决策框架，请用样片、协议分析仪、电子负载和温箱数据替换（guided）。")

if __name__ == "__main__":
    main()
