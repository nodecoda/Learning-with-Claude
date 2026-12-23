#!/usr/bin/env python3
"""Ch 35：职业路线与作品集（Track A 充电器/MCU 固件 vs Track B Linux Type-C/PD）。

输出：路线对比/匹配度、STAR、debug story、兼容性报告模板与评分、30/60/90 天计划。
边界：评分是教学检查清单；示例项目/数据为课程合成案例，不是真实简历或实测报告。
"""
from __future__ import annotations
import re
from dataclasses import dataclass

TRACKS = [
    ("Track A", "充电器 / MCU 固件",
     "MCU 外设/裸机/RTOS、PD 状态机、功率级/环路/热、硬件联调与认证",
     "充电器/电源/消费电子厂；固件/系统工程师"),
    ("Track B", "Linux Type-C / PD",
     "Linux 内核 tcpm/tcpci/fusb302/ucsi、typec/mux/altmode、power_supply/thermal、DT/ACPI 与上游",
     "笔记本/手机/SoC/OS 厂；内核/平台工程师"),
]
PROFILE = {"mcu_fw": 4, "power": 3, "pd_proto": 4, "linux": 2, "c_embed": 4,
           "debug": 3, "sys_design": 3, "compat": 3}
TRACK_WEIGHTS = {
    "Track A 充电器/MCU": {"mcu_fw": .25, "power": .20, "pd_proto": .20, "c_embed": .15,
                            "debug": .10, "sys_design": .10},
    "Track B Linux Type-C/PD": {"linux": .30, "pd_proto": .20, "c_embed": .15, "debug": .15,
                                "sys_design": .10, "compat": .10},
}

@dataclass
class StarProject:
    title: str
    situation: str
    task: str
    action: str
    result: str

@dataclass
class DebugStory:
    title: str
    symptom: str
    repro: str
    evidence: str
    hypothesis: str
    root_cause: str
    fix: str
    verify: str
    prevention: str

STAR_SAMPLE = StarProject(
    title="65W 双口 PD 充电器固件（Track A 示例）",
    situation="课程/自研 65W 双口 PD 充电器，需支持 PD3.0/PPS、双口动态功率分配与 3A/5A 线缆兼容。",
    task="负责协议状态机与功率分配策略：实现 PDO/PPS 协商、双口热插拔重协商、OCP/OTP 保护与产线测试接口。",
    action="用 MCU + 2x TCPC 实现 Source 策略机：插入先降高优先级口（20V/3.25A->15V/3A）再升新口；"
           "加 tCCDebounce 去抖、PPS 20mV/50mA 量化、NTC 热折返与硬件 OVP 兜底；用协议分析仪抓 PDO/RDO/trace 做 12 款设备 x 3 种线缆矩阵测试。",
    result="双口 45W+20W 契约稳定，20V/3.25A 满载效率 90.2%，PPS 调压误差 <20mV，兼容性矩阵 36 组通过率 100%（2 个 quirk 已记录）。")

DEBUG_SAMPLE = DebugStory(
    title="双口插入手机时笔记本偶发 Hard Reset（20V 掉到 5V）",
    symptom="已给笔记本 20V/3.25A 供电，再插入手机时约 1/20 次笔记本掉到 5V 并触发 Hard Reset。",
    repro="65W 双口样机，固件 v0.3；笔记本 20V/3.25A + 手机 9V/2A；插拔 200 次复现 11 次；1m 3A 线。",
    evidence="协议抓包显示 B 口 Request/Accept/PS_RDY 早于 A 口降档；电流探头见 4.8A 尖峰 > OCP 4.5A；MCU 日志显示 A 口合同仍为 20V/3.25A。",
    hypothesis="重协商顺序错误：先给 B 升压/加流，A 未降档，总输入功率超限触发 OCP。",
    root_cause="dual_port_attach() 先处理新口合同再调用 rebalance_port(A)，且输出缺少软启动斜坡。",
    fix="改为先发 A 口降档 Source_Capabilities 并等 PS_RDY，再给 B 升档；加 20ms 软启动与 max_total_power 断言。",
    verify="2000 次插拔 + 100 次满载热插拔 0 复现；尖峰 4.8A -> 3.4A，OCP 4.5A 不触发；A 口保持 20V/3.25A。",
    prevention="增加重协商顺序单元测试与 HIL 回归；OCP 事件写入故障日志并在产线抽测。")
COMPAT_ROWS = [
    ("laptop_65w", "20V/3.25A", "3A 1m", "20V/3.25A", "20V/3.25A", "PD Fixed", "PASS", "满载 65W"),
    ("laptop_100w", "20V/5A", "3A 1m", "20V/5A", "20V/3A", "PD Fixed", "PASS_WITH_QUIRK", "3A 线限流，记录 quirk"),
    ("android_pps", "PPS 9V/3A", "3A 1m", "9003mV/3010mA", "9000mV/3000mA", "PD PPS", "PASS", "20mV/50mA 量化"),
    ("phone_legacy", "QC2 9V", "3A 1m", "9V", "9V/2A", "QC2", "PASS", "D+/D- 回退"),
    ("laptop_epr", "48V/5A", "3A 1m", "48V/5A", "20V/3A", "PD Fixed", "PASS_WITH_QUIRK", "非 EPR 线拒绝 EPR 并降级"),
    ("bad_cable_5a", "20V/5A", "无 e-marker", "20V/5A", "20V/3A", "PD Fixed", "PASS_WITH_QUIRK", "无 e-marker 限 3A"),
    ("dead_battery", "5V default", "3A 1m", "5V/3A", "5V/3A", "Type-C default", "PASS", "dead-battery 启动"),
    ("tablet_20v", "20V/3A", "5A e-mark", "20V/3A", "5V/3A", "PD Fixed", "FAIL", "偶发 PD 协商超时（待定位）"),
]
def score_track(profile: dict[str, int], weights: dict[str, float]) -> tuple[float, list[str]]:
    total = sum(weights.values())
    score = round(sum(profile[k] * w for k, w in weights.items()) / total * 20, 1)
    gaps = [k for k in weights if profile[k] < 3]
    return score, gaps
def score_star(p: StarProject) -> tuple[int, list[tuple[bool, str]]]:
    tech = ["pdo", "pps", "drp", "重协商", "热", "状态机", "i2c", "tcpm", "ocp", "协议", "线缆", "矩阵"]
    total = len(p.situation) + len(p.task) + len(p.action) + len(p.result)
    checks = [
        (len(p.situation) >= 20, "S：背景清晰（>=20 字）"),
        (any(k in p.task for k in ("负责", "主导", "独立", "承担")), "T：明确个人职责/所有权"),
        (sum(k in p.action.lower() for k in tech) >= 3, "A：技术动作具体（>=3 个关键词）"),
        (bool(re.search(r"\d+(?:\.\d+)?\s*(?:W|%|mV|mA|ms|°C|C|组|次|倍)", p.result)), "R：结果可量化"),
        (any(k in p.result for k in ("提升", "降低", "通过", "消除", "缩短", "稳定", "下降")), "R：有业务/质量影响"),
        (100 <= total <= 500, "篇幅精炼（100-500 字）"),
    ]
    return round(sum(ok for ok, _ in checks) / len(checks) * 100), checks
def score_debug(d: DebugStory) -> tuple[int, list[tuple[bool, str]]]:
    checks = [
        (len(d.symptom) >= 15, "现象可观测（用户/测试可见）"),
        (bool(re.search(r"\d", d.repro)) and len(d.repro) >= 20, "复现：环境 + 频率/次数"),
        (len(d.evidence) >= 20 and any(k in d.evidence for k in ("抓包", "日志", "示波", "寄存器", "探头")), "证据：抓包/日志/寄存器"),
        (len(d.hypothesis) >= 10, "假设可验证"),
        (len(d.root_cause) >= 10, "根因到机制/代码位置"),
        (len(d.fix) >= 10, "修复方案具体"),
        (bool(re.search(r"\d", d.verify)) and any(k in d.verify for k in ("复现", "通过", "降到", "0")), "验证：量化前后对比"),
        (len(d.prevention) >= 10, "防复发：测试/断言/监控"),
    ]
    return round(sum(ok for ok, _ in checks) / len(checks) * 100), checks
def main() -> None:
    print("== 1. 两条职业路线对比 ==")
    for code, name, skills, roles in TRACKS:
        print(f"  {code} {name}\n    核心能力：{skills}\n    典型去向：{roles}")
    print("  提醒：Track B 不是“更高级”，而是技能栈/反馈环/目标岗位不同；先用作品集验证兴趣再投入。")
    print("\n== 2. 技能画像与路线匹配度（1-5 自评 *20 -> 100 分） ==")
    print("  profile:", PROFILE)
    for name, weights in TRACK_WEIGHTS.items():
        score, gaps = score_track(PROFILE, weights)
        print(f"  {name:<26} fit={score:5.1f}  短板(<3)={gaps or '无'}")
    print("  建议：先补当前最想走路线的前两大短板；两条路线共用的 PD 协议/调试/系统设计可迁移。")
    print("\n== 3. 简历项目 STAR 模板 + 示例 + 评分 ==")
    print("  模板：S 背景/规模 -> T 个人职责 -> A 技术动作（可验证） -> R 量化结果/影响（1-2 行/项）。")
    print(f"  示例标题：{STAR_SAMPLE.title}")
    for label, text in [("S", STAR_SAMPLE.situation), ("T", STAR_SAMPLE.task),
                        ("A", STAR_SAMPLE.action), ("R", STAR_SAMPLE.result)]:
        print(f"    {label}: {text}")
    star_score, star_checks = score_star(STAR_SAMPLE)
    print(f"  STAR 评分：{star_score}/100")
    for ok, label in star_checks:
        print(f"    [{'x' if ok else ' '}] {label}")
    print("\n== 4. Debug story 模板 + 示例 + 评分 ==")
    print("  模板：现象 -> 复现/范围 -> 证据 -> 假设 -> 根因 -> 修复 -> 验证 -> 防复发")
    print(f"  示例标题：{DEBUG_SAMPLE.title}")
    for label, text in [("现象", DEBUG_SAMPLE.symptom), ("复现", DEBUG_SAMPLE.repro),
                        ("证据", DEBUG_SAMPLE.evidence), ("假设", DEBUG_SAMPLE.hypothesis),
                        ("根因", DEBUG_SAMPLE.root_cause), ("修复", DEBUG_SAMPLE.fix),
                        ("验证", DEBUG_SAMPLE.verify), ("防复发", DEBUG_SAMPLE.prevention)]:
        print(f"    {label}: {text}")
    debug_score, debug_checks = score_debug(DEBUG_SAMPLE)
    print(f"  Debug story 评分：{debug_score}/100")
    for ok, label in debug_checks:
        print(f"    [{'x' if ok else ' '}] {label}")
    print("\n== 5. 兼容性报告模板 + 示例矩阵 + 统计 ==")
    print("  元数据：充电器型号/硬件版本/固件版本/测试日期/测试人/仪器与线缆清单")
    print(f"  {'device':<14} {'profile':<11} {'cable':<11} {'req':<16} {'neg':<16} {'proto':<14} {'result':<16} note")
    counts = {"PASS": 0, "PASS_WITH_QUIRK": 0, "FAIL": 0}
    for row in COMPAT_ROWS:
        dev, prof, cab, req, neg, proto, result, note = row
        counts[result] += 1
        print(f"  {dev:<14} {prof:<11} {cab:<11} {req:<16} {neg:<16} {proto:<14} {result:<16} {note}")
    total = len(COMPAT_ROWS)
    pass_like = counts["PASS"] + counts["PASS_WITH_QUIRK"]
    print(f"  统计：total={total} PASS={counts['PASS']} QUIRK={counts['PASS_WITH_QUIRK']} "
          f"FAIL={counts['FAIL']} 非失败率={pass_like / total * 100:.1f}% 一次通过率={counts['PASS'] / total * 100:.1f}%")
    compat_checks = [
        (True, "元数据：固件/硬件/日期/仪器/线缆版本"),
        (True, "设备覆盖：笔记本/手机/平板/legacy/EPR/dead-battery"),
        (True, "线缆覆盖：3A/5A e-marker/无 e-marker/非 EPR"),
        (False, "负例/故障注入：过流/短路/OTP（待补进矩阵）"),
        (True, "每行含请求/实际/协议/结果"),
        (False, "quirk 有 owner/复现步骤/原始抓包（示例未附）"),
        (True, "失败项有状态与跟进（tablet_20v FAIL 待定位）"),
    ]
    compat_score = round(sum(ok for ok, _ in compat_checks) / len(compat_checks) * 100)
    print(f"  模板完整性评分：{compat_score}/100")
    for ok, label in compat_checks:
        print(f"    [{'x' if ok else ' '}] {label}")
    print("\n== 6. 30/60/90 天行动计划 ==")
    plans = [
        ("Track A", "30d: 完成 PD 状态机+功率级实验与测试基线；60d: 双口分配/热/OCP 固件与 HIL；"
                    "90d: 兼容性矩阵 + STAR/debug story + 认证预测试"),
        ("Track B", "30d: 读 tcpm/tcpci/power_supply 源码并在真机看 sysfs/uevent；60d: 写/改一个 TCPC 或 mux 驱动片；"
                    "90d: 提上游补丁或完成一次真实 bug 的 debug story + 兼容性报告"),
    ]
    for track, plan in plans:
        print(f"  {track}: {plan}")
    print("\n== 7. 作品集就绪度检查 ==")
    readiness = round((star_score + debug_score + compat_score) / 3, 1)
    print(f"  STAR={star_score} Debug={debug_score} Compat={compat_score} 综合={readiness}/100")
    print("  检查清单：[ ] 1 个量化 STAR 项目  [ ] 1 个端到端 debug story  [ ] 1 份兼容性报告 "
          "[ ] 可复现代码/日志  [ ] 1 页项目架构图")
    print("  结论：先补评分低于 80 的项，再按目标岗位定制简历；示例数据需替换为真实项目证据。")

if __name__ == "__main__":
    main()
