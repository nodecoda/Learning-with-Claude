#!/usr/bin/env python3
"""Ch 15：USB-IF / IEC 62368-1 / CE / FCC / EMC 认证清单、测试矩阵与预兼容检查。

说明：
- 本脚本是教学清单 + desk 级预兼容检查，不是认证结论；
- 标准版本、限值与测试等级随地区和产品类别变化，量产前必须核对最新标准原文
  并由认可实验室出具报告；
- 需要示波器、电子负载、温箱、hi-pot、ESD/EFT/浪涌发生器或 EMC 暗室的项目
  统一标为 hardware_lab=guided，不能用 Python 仿真替代。
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from charger_power import PowerStage, ProtectionMonitor, quantize_avs, quantize_pps
from pd_core import standard_source_pdos, validate_source_pdos


@dataclass(frozen=True)
class ChecklistItem:
    standard: str
    area: str
    check: str
    evidence: str
    hardware_lab: str


@dataclass(frozen=True)
class TestRow:
    test: str
    standard: str
    sample: str
    method: str
    hardware_lab: str
    criterion: str


CHECKLIST = [
    ChecklistItem("USB-IF", "PD 协议一致性", "PD Compliance / PDA 测试计划", "协议分析仪 + 认证实验室", "guided"),
    ChecklistItem("USB-IF", "Source_Capabilities", "vSafe5V、PDO 数量/范围/5V 电流规则", "validate_source_pdos + 抓包", "desk"),
    ChecklistItem("USB-IF", "PPS/AVS 调压", "20mV/50mA、100mV/50mA 步进与定时器", "协议分析仪 + 电子负载", "guided"),
    ChecklistItem("USB-IF", "Reset 恢复", "Hard/Soft Reset、GoodCRC 重试与回退", "状态机仿真 + 协议分析仪", "guided"),
    ChecklistItem("USB-IF", "线缆 e-marker", "3A/5A、EPR、被动/主动线缆降级", "多线缆实测", "guided"),
    ChecklistItem("USB-IF", "互操作性 IOP", "手机/笔记本/充电器交叉矩阵", "IOP 设备矩阵", "guided"),
    ChecklistItem("USB-IF", "注册与标识", "Vendor ID、Test ID、USB-IF Logo 使用", "合规档案", "desk"),
    ChecklistItem("IEC 62368-1", "能量源分类", "ES1/ES2/PS1/PS2 与可触及能量", "电路分析 + 限值测量", "guided"),
    ChecklistItem("IEC 62368-1", "绝缘与间距", "爬电/电气间隙、耐压（hi-pot）", "结构检查 + 耐压仪", "guided"),
    ChecklistItem("IEC 62368-1", "温升与异常", "正常/异常温升、故障器件短路", "温箱 + 热电偶/红外", "guided"),
    ChecklistItem("IEC 62368-1", "防火外壳", "外壳材料可燃性等级与开孔", "材料证书 + 结构审查", "desk"),
    ChecklistItem("IEC 62368-1", "接触电流", "泄漏电流、保护接地连续性", "泄漏电流测试仪", "guided"),
    ChecklistItem("IEC 62368-1", "电容放电", "X/Y 电容断电后残压与插拔安全", "示波器 + 计时", "guided"),
    ChecklistItem("IEC 62368-1", "电池安全", "若含电池：电芯规格书、BMS/均衡保护", "电芯认证 + 电池测试", "guided"),
    ChecklistItem("CE", "LVD 2014/35/EU", "AC 50-1000V 设备的安全符合性", "技术文件 + 耐压/温升", "guided"),
    ChecklistItem("CE", "EMC 2014/30/EU", "发射与抗扰度符合性", "EMC 测试报告", "guided"),
    ChecklistItem("CE", "RoHS 2011/65/EU", "BOM 与材料声明", "供应商声明 + BOM", "desk"),
    ChecklistItem("CE", "ErP/能效", "空载功耗与平均效率", "功率计 + 能效测试", "guided"),
    ChecklistItem("CE", "技术文件/DoC", "风险评估、原理图、BOM、测试报告", "文档包评审", "desk"),
    ChecklistItem("FCC", "Part 15B", "无意辐射（传导/辐射发射）", "EMC 暗室", "guided"),
    ChecklistItem("FCC", "Part 15C", "若含无线模块：射频测试与认证", "射频实验室", "guided"),
    ChecklistItem("FCC", "SDoC/标签", "合规声明与标签", "文档/样机审查", "desk"),
    ChecklistItem("EMC", "EN 55032", "CISPR 32 传导/辐射发射", "暗室 + 频谱仪/LISN", "guided"),
    ChecklistItem("EMC", "EN 55035", "抗扰度综合评估", "EMC 实验室", "guided"),
    ChecklistItem("EMC", "IEC 61000-4-2", "ESD（接触/空气等级按产品标准）", "ESD 枪", "guided"),
    ChecklistItem("EMC", "IEC 61000-4-4", "EFT 快速瞬变脉冲群", "EFT 发生器", "guided"),
    ChecklistItem("EMC", "IEC 61000-4-5", "浪涌（AC 端口/信号端口）", "浪涌发生器", "guided"),
    ChecklistItem("EMC", "IEC 61000-4-6", "传导抗扰度", "CDN + 信号源", "guided"),
    ChecklistItem("EMC", "IEC 61000-4-11", "电压暂降/中断", "可编程 AC 源", "guided"),
]

TEST_MATRIX = [
    TestRow("PDO 规则", "USB-IF PD", "3", "Python desk + 抓包", "desk", "0 条校验错误"),
    TestRow("PPS/AVS 量化", "USB-IF PD", "3", "协议分析仪 + 电子负载", "guided", "步进/范围/定时正确"),
    TestRow("保护阈值", "IEC 62368-1", "3", "程控电源 + 电子负载", "guided", "OVP/OCP/OTP 去抖后锁存"),
    TestRow("纹波/瞬态", "设计规格", "3", "示波器 + 负载阶跃", "guided", "纹波/跌落/恢复达标"),
    TestRow("效率/空载", "CoC/DoE", "3", "功率计", "guided", "满足目标能效"),
    TestRow("ESD/EFT/浪涌", "IEC 61000-4-x", "3", "EMC 实验室", "guided", "无损坏/误动作/重启"),
    TestRow("传导/辐射发射", "EN 55032", "3", "EMC 暗室", "guided", "低于限值并留余量"),
    TestRow("耐压/泄漏", "IEC 62368-1", "3", "hi-pot + 泄漏仪", "guided", "无击穿，泄漏达标"),
    TestRow("温升/热折返", "IEC 62368-1", "3", "温箱 + 热电偶", "guided", "温升达标且能折返"),
    TestRow("互操作 IOP", "USB-IF", "5+", "设备矩阵", "guided", "全设备正常协商"),
    TestRow("线缆/EPR", "USB-IF", "3+", "多线缆实测", "guided", "3A/5A/EPR 正确降级"),
]


def precompat_checks() -> list[tuple[str, bool | None, str]]:
    results: list[tuple[str, bool | None, str]] = []
    for profile in ("65w", "100w"):
        pdos = standard_source_pdos(profile)
        errs = validate_source_pdos(pdos)
        results.append((f"PDO_{profile}", not errs,
                        f"count={len(pdos)} errs={errs or 'none'}"))
    pps_v, pps_i = quantize_pps(9003, 3010, max_ma=5000)
    results.append(("PPS_STEP", (pps_v, pps_i) == (9000, 3000)
                    and pps_v % 20 == 0 and pps_i % 50 == 0,
                    f"9003/3010 -> {pps_v}mV/{pps_i}mA"))
    avs_v, avs_i = quantize_avs(28003, 5010)
    results.append(("AVS_STEP", (avs_v, avs_i) == (28000, 5000)
                    and avs_v % 100 == 0 and avs_i % 50 == 0,
                    f"28003/5010 -> {avs_v}mV/{avs_i}mA"))
    mon = ProtectionMonitor(debounce_ms=5)
    fault = None
    for _ in range(6):
        fault = mon.sample(22000, 2000, 55.0, dt_ms=1)
    results.append(("OVP_TRIP", fault is not None and fault.code == "OVP" and mon.tripped is not None,
                    f"code={fault.code if fault else None} latched={mon.tripped is not None}"))
    stage = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=45.0)
    op5 = stage.operate(20000, 5000)
    lo, hi = 0, 5000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if stage.operate(20000, mid)["tj_c"] <= stage.derate_tj_c:
            lo = mid
        else:
            hi = mid - 1
    results.append(("THERMAL_FOLDBACK", op5["derate"] == 0.0 and 0 < lo < 5000,
                    f"5A Tj={op5['tj_c']}C derate={op5['derate']} safe_i={lo}mA"))
    results.append(("SAFE_5V", standard_source_pdos("65w")[0].voltage_mv == 5000
                    and standard_source_pdos("65w")[0].max_current_ma <= 3000,
                    "PDO #1 is 5V <=3A"))
    results.append(("EPR_GATE", None, "EPR 48V/5A requires e-marker + separate EPR validation (guided)"))
    results.append(("FW_SELF_TEST", None, "review: watchdog / brownout / fault log / recovery (desk review)"))
    return results


def main() -> None:
    print("== 1. 认证清单（hardware_lab 标记是否需要实物实验室） ==")
    for item in CHECKLIST:
        print(f"[{item.standard:<12}] {item.area:<20} hardware_lab={item.hardware_lab:<6} "
              f"{item.check} | evidence={item.evidence}")

    print("\n== 2. 测试矩阵 ==")
    for row in TEST_MATRIX:
        print(f"{row.test:<16} {row.standard:<16} n={row.sample:<3} "
              f"hardware_lab={row.hardware_lab:<6} method={row.method:<20} "
              f"criterion={row.criterion}")

    print("\n== 3. 预兼容 desk 检查（Python 模型，仅覆盖可计算项） ==")
    for name, ok, detail in precompat_checks():
        status = "REVIEW" if ok is None else ("PASS" if ok else "FAIL")
        print(f"{status:<6} {name:<18} {detail}")

    print("\n== 4. 统计 ==")
    by_std: dict[str, int] = {}
    by_lab: dict[str, int] = {}
    for item in CHECKLIST:
        by_std[item.standard] = by_std.get(item.standard, 0) + 1
        by_lab[item.hardware_lab] = by_lab.get(item.hardware_lab, 0) + 1
    print(f"checklist_total={len(CHECKLIST)} by_standard={by_std} by_lab={by_lab}")
    print(f"matrix_total={len(TEST_MATRIX)} guided={sum(1 for r in TEST_MATRIX if r.hardware_lab == 'guided')}")
    print("boundary: desk checks are pre-compliance only; certification requires accredited lab evidence "
          "(hardware_lab=guided)")


if __name__ == "__main__":
    main()
