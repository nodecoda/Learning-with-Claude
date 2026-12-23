#!/usr/bin/env python3
"""Ch 26：PD 充电器故障诊断树（教学模型）。

覆盖：无输出、反复重启、握手失败、调压振荡、误过流、热保护、CC 短路/浮空。
输入症状+观测值，输出排查路径、最可能根因与建议；阈值/权重为教学先验，
非真实故障统计；真实定位需示波器/电子负载/协议分析仪/热成像（guided）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SYMPTOMS = {"no_output": "无输出", "repeated_reboot": "反复重启", "handshake_failure": "握手失败",
            "pps_oscillation": "调压振荡", "false_ocp": "误过流", "thermal_protection": "热保护",
            "cc_short_or_float": "CC 短路/浮空"}


def v(o: dict, k: str, d=None):
    return o.get(k, d)


TREES = {
    "no_output": {
        "checks": [
            ("CC 电平", "0.4-2.0V 分压或 5V 上拉", lambda o: v(o, "cc_attached", False) or v(o, "cc1_mv", 0) + v(o, "cc2_mv", 0) > 0, "CC 无电平 -> 查线缆/座子/CC 走线"),
            ("输入级", "保险与 PSU 正常", lambda o: v(o, "fuse_ok", True) and v(o, "psu_ok", True), "输入级无电 -> 查保险/整流/PSU"),
            ("VBUS 开关", "附着后 VBUS >= 4500mV", lambda o: v(o, "vbus_mv", 0) >= 4500, "有附着无 VBUS -> 查 VBUS MOS/策略/负载短路"),
        ],
        "causes": [
            ("cc_open", "CC 线/座子开路或虚焊", lambda o: 90 if v(o, "cc1_mv", 0) <= 100 and v(o, "cc2_mv", 0) <= 100 else 0, "换线并用示波器查 CC 到 Rd/Rp；补焊/检查座子"),
            ("input_stage", "输入保险/整流/PSU 故障", lambda o: 88 if not (v(o, "fuse_ok", True) and v(o, "psu_ok", True)) else 0, "测输入整流与保险；确认 PSU 输出"),
            ("vbus_switch", "VBUS 开关管/策略未使能", lambda o: 80 if v(o, "cc_attached", False) and v(o, "vbus_mv", 0) < 4500 else 0, "查 VBUS MOS 驱动与 Accept/PS_RDY 状态"),
        ],
    },
    "repeated_reboot": {
        "checks": [
            ("重启计数", "restart_count < 2", lambda o: v(o, "restart_count", 0) < 2, "反复重启 -> 查保护/看门狗"),
            ("VBUS 跌落", "vbus_min >= 4500mV", lambda o: v(o, "vbus_min_mv", 5000) >= 4500, "VBUS 跌落 -> UVP/过载/线缆压降"),
            ("结温", "temp < 95C", lambda o: v(o, "temp_c", 25) < 95, "过温循环 -> 查散热/降额"),
            ("握手响应", "goodcrc_ok 且 t_response <= 27ms", lambda o: v(o, "goodcrc_ok", True) and v(o, "t_response_ms", 20) <= 27, "握手超时 -> 查 PHY/干扰"),
        ],
        "causes": [
            ("otp_cycle", "热保护循环触发", lambda o: 88 if v(o, "temp_c", 25) >= 95 else 0, "降载复测并加强散热/降额"),
            ("uvp_or_overload", "过载/UVP 导致重启", lambda o: 85 if v(o, "vbus_min_mv", 5000) < 4500 or v(o, "restart_count", 0) >= 3 else 0, "负载步进测 UVP；查线缆压降与限流"),
            ("hard_reset_loop", "GoodCRC 超时触发 Hard Reset 循环", lambda o: 82 if not v(o, "goodcrc_ok", True) or v(o, "t_response_ms", 20) > 27 else 0, "抓 CC trace 查 GoodCRC/CRC 错误与干扰"),
            ("firmware_watchdog", "固件看门狗/异常复位", lambda o: 40, "查复位源寄存器与喂狗时序"),
        ],
    },
    "handshake_failure": {
        "checks": [
            ("CC 附着", "cc_attached=True", lambda o: v(o, "cc_attached", False), "未附着 -> 查 CC/线缆/端口"),
            ("GoodCRC", "收到 GoodCRC", lambda o: v(o, "goodcrc_ok", False), "GoodCRC 缺失 -> 查 PHY/时序/干扰"),
            ("tSenderResponse", "t_response <= 27ms", lambda o: v(o, "t_response_ms", 0) <= 27, "响应超时 -> 查策略引擎/中断延迟"),
            ("CRC 错误", "crc_errors == 0", lambda o: v(o, "crc_errors", 0) == 0, "CRC 错误 -> 查信号完整性/边沿"),
        ],
        "causes": [
            ("signal_integrity", "CC 信号完整性差导致 CRC 错误", lambda o: 90 if v(o, "crc_errors", 0) >= 3 else 0, "缩短 CC 走线、调串阻/ESD 电容，示波器看眼图"),
            ("phy_goodcrc_loss", "PHY 未正确回 GoodCRC", lambda o: 85 if not v(o, "goodcrc_ok", False) and v(o, "crc_errors", 0) < 3 else 0, "查 BMC 收发切换与 GoodCRC 自动回应"),
            ("timing_timeout", "tSenderResponse 超时", lambda o: 80 if v(o, "t_response_ms", 0) > 27 else 0, "优化中断优先级/策略任务，按规范核对定时"),
            ("policy_reject", "策略层拒绝 Request/Accept", lambda o: 75 if v(o, "cc_attached", False) and v(o, "goodcrc_ok", False) and not v(o, "accept_seen", False) else 0, "抓 Request/Accept 报文并核对 PDO/RDO 字段"),
        ],
    },
    "pps_oscillation": {
        "checks": [
            ("PPS 纹波", "ripple < 100mV", lambda o: v(o, "ripple_mv", 0) < 100, "纹波大 -> 环路补偿/输出电容"),
            ("调压步进偏差", "pps_delta <= 40mV", lambda o: v(o, "pps_delta_mv", 0) <= 40, "步进偏差大 -> 反馈采样噪声/量化错误"),
            ("负载阶跃", "load_step <= 2000mA", lambda o: v(o, "load_step_ma", 0) <= 2000, "大阶跃 -> 环路带宽/输出电容不足"),
        ],
        "causes": [
            ("loop_compensation", "PPS 电压环路补偿不足", lambda o: 88 if v(o, "ripple_mv", 0) > 150 or v(o, "pps_delta_mv", 0) > 200 else 0, "重调补偿网络，降低带宽并留相位裕度"),
            ("adc_noise", "反馈 ADC/分压采样噪声", lambda o: 78 if 40 < v(o, "pps_delta_mv", 0) <= 200 and v(o, "ripple_mv", 0) <= 150 else 0, "加 RC/均值滤波，校准 ADC 参考与量化"),
            ("output_cap", "输出电容/ESR 不足", lambda o: 72 if v(o, "load_step_ma", 0) > 2000 and v(o, "ripple_mv", 0) > 100 else 0, "增大输出电容或降低 ESR，复测瞬态"),
        ],
    },
    "false_ocp": {
        "checks": [
            ("实际负载", "load <= OCP 阈值", lambda o: v(o, "load_ma", 0) <= v(o, "ocp_limit_ma", 3300), "真实过流 -> 查负载/线缆"),
            ("电流尖峰", "无 > 阈值的窄脉冲", lambda o: v(o, "current_spike_ma", 0) <= v(o, "ocp_limit_ma", 3300), "尖峰误触发 -> 查采样/比较器"),
            ("去抖时间", "debounce >= 5ms", lambda o: v(o, "ocp_debounce_ms", 5) >= 5, "去抖不足 -> 软件确认窗口过短"),
        ],
        "causes": [
            ("real_overcurrent", "负载真实过流", lambda o: 95 if v(o, "load_ma", 0) > v(o, "ocp_limit_ma", 3300) else 0, "降载并核对线缆/负载规格"),
            ("ocp_debounce", "OCP 去抖不足被尖峰误触发", lambda o: 88 if v(o, "load_ma", 0) <= v(o, "ocp_limit_ma", 3300) and v(o, "current_spike_ma", 0) > v(o, "ocp_limit_ma", 3300) and v(o, "ocp_debounce_ms", 5) < 5 else 0, "增加比较器/软件去抖（>=5ms），示波器验证尖峰"),
            ("current_sense_noise", "电流采样链路噪声", lambda o: 78 if v(o, "load_ma", 0) <= v(o, "ocp_limit_ma", 3300) and v(o, "current_spike_ma", 0) > v(o, "ocp_limit_ma", 3300) and v(o, "ocp_debounce_ms", 5) >= 5 else 0, "改进开尔文采样、加 RC 滤波并校准增益"),
            ("ocp_threshold_sensitivity", "OCP 阈值/比较器失调", lambda o: 35, "校准阈值并做高低温漂移测试"),
        ],
    },
    "thermal_protection": {
        "checks": [
            ("结温", "temp < OTP 阈值", lambda o: v(o, "temp_c", 25) < v(o, "otp_limit_c", 110), "过温 -> 降额/散热"),
            ("环境温度", "ambient <= 45C", lambda o: v(o, "ambient_c", 25) <= 45, "环境过高 -> 降低环温/风道"),
            ("热阻余量", "Rth <= 10 C/W", lambda o: v(o, "rth_c_per_w", 8) <= 10, "热阻偏大 -> 散热设计不足"),
        ],
        "causes": [
            ("thermal_design", "散热/Rth 设计不足", lambda o: 88 if v(o, "temp_c", 25) >= v(o, "otp_limit_c", 110) and v(o, "ambient_c", 25) <= 45 else 0, "增大铜箔/散热片或降额；量测真实 Rth"),
            ("ambient_high", "环境温度过高", lambda o: 84 if v(o, "ambient_c", 25) > 45 else 0, "改善风道/降低环温后复测"),
            ("overload_thermal", "满载过热导致降额", lambda o: 76 if v(o, "load_ma", 0) > 3000 and v(o, "temp_c", 25) >= v(o, "otp_limit_c", 110) - 10 else 0, "核对持续功率与降额曲线"),
        ],
    },
    "cc_short_or_float": {
        "checks": [
            ("CC 分压", "活跃 CC 在 0.4-2.0V", lambda o: 400 <= max(v(o, "cc1_mv", 0), v(o, "cc2_mv", 0)) <= 2000, "不在分压窗口 -> 短路/浮空/损坏"),
            ("对地短路", "CC 不接近 0V", lambda o: min(v(o, "cc1_mv", 0), v(o, "cc2_mv", 0)) > 100, "CC 接近 0V -> 对地短路/ESD 损坏"),
            ("浮空", "CC 不接近 5V", lambda o: max(v(o, "cc1_mv", 0), v(o, "cc2_mv", 0)) < 4500, "CC 接近 5V -> 缺 Rd / 开路"),
        ],
        "causes": [
            ("cc_short", "CC 对地短路/座子连锡", lambda o: 92 if any(0 < x <= 100 for x in (v(o, "cc1_mv", 0), v(o, "cc2_mv", 0))) else 0, "断电测 CC 对地阻抗，检查座子连锡/ESD 器件"),
            ("cc_floating", "CC 浮空/缺 Rd 或线缆断芯", lambda o: 88 if max(v(o, "cc1_mv", 0), v(o, "cc2_mv", 0)) >= 4500 else 0, "查 Rd 电阻/线缆通断，示波器看 Rp 上拉"),
            ("cc_asymmetric", "单边 CC 异常（座子/ESD 单路损坏）", lambda o: 60 if max(v(o, "cc1_mv", 0), v(o, "cc2_mv", 0)) >= 4500 and min(v(o, "cc1_mv", 0), v(o, "cc2_mv", 0)) == 0 else 0, "交叉换线复测并检查 CC1/CC2 对称性"),
        ],
    },
}


def diagnose(symptom: str, obs: dict) -> dict:
    if symptom not in TREES:
        raise KeyError(f"unknown symptom {symptom!r}")
    tree = TREES[symptom]
    path = [{"probe": p, "expected": e, "ok": bool(fn(obs)), "hint": "" if fn(obs) else h}
            for p, e, fn, h in tree["checks"]]
    ranked = [{"key": k, "desc": d, "score": round(float(s(obs)), 1), "fix": f}
              for k, d, s, f in tree["causes"]]
    ranked.sort(key=lambda x: x["score"], reverse=True)
    return {"label": SYMPTOMS[symptom], "path": path, "ranked": ranked, "root": ranked[0]}


CASES = [
    {"name": "no_output_cc_open", "symptom": "no_output", "expect": "cc_open",
     "obs": {"cc1_mv": 0, "cc2_mv": 0, "cc_attached": False, "vbus_mv": 0, "fuse_ok": True, "psu_ok": True}},
    {"name": "repeated_reboot_uvp", "symptom": "repeated_reboot", "expect": "uvp_or_overload",
     "obs": {"restart_count": 7, "vbus_min_mv": 4300, "temp_c": 62, "goodcrc_ok": True, "t_response_ms": 20}},
    {"name": "handshake_crc_errors", "symptom": "handshake_failure", "expect": "signal_integrity",
     "obs": {"cc_attached": True, "goodcrc_ok": False, "crc_errors": 5, "t_response_ms": 45, "accept_seen": False}},
    {"name": "pps_loop_oscillation", "symptom": "pps_oscillation", "expect": "loop_compensation",
     "obs": {"ripple_mv": 350, "pps_delta_mv": 600, "load_step_ma": 1500}},
    {"name": "false_ocp_debounce", "symptom": "false_ocp", "expect": "ocp_debounce",
     "obs": {"load_ma": 2100, "ocp_limit_ma": 2500, "current_spike_ma": 4200, "ocp_debounce_ms": 0}},
    {"name": "thermal_design", "symptom": "thermal_protection", "expect": "thermal_design",
     "obs": {"temp_c": 112, "otp_limit_c": 110, "ambient_c": 28, "rth_c_per_w": 14, "load_ma": 3000}},
    {"name": "cc_short", "symptom": "cc_short_or_float", "expect": "cc_short",
     "obs": {"cc1_mv": 40, "cc2_mv": 45, "cc_attached": False}},
    {"name": "cc_floating", "symptom": "cc_short_or_float", "expect": "cc_floating",
     "obs": {"cc1_mv": 4950, "cc2_mv": 4920, "cc_attached": False}},
]


def main() -> None:
    print("== 支持症状 ==")
    print("  " + " / ".join(f"{k}={name}" for k, name in SYMPTOMS.items()))
    matched = 0
    for idx, case in enumerate(CASES, 1):
        res = diagnose(case["symptom"], case["obs"])
        root = res["root"]
        ok = root["key"] == case["expect"]
        matched += int(ok)
        print(f"\nCASE {idx:02d} {case['name']} | 症状={res['label']} | root={root['key']} "
              f"(score={root['score']})")
        print("  排查路径:")
        for s in res["path"]:
            tail = f" -> {s['hint']}" if s["hint"] else ""
            print(f"    [{'PASS' if s['ok'] else 'FAIL'}] {s['probe']}: 期望 {s['expected']}{tail}")
        print(f"  最可能根因: {root['key']} — {root['desc']}")
        print(f"  建议: {root['fix']}")
        print("  次选根因: " + ", ".join(f"{r['key']}={r['score']}" for r in res["ranked"][1:3]))
        print(f"  verdict: {'MATCH' if ok else 'MISMATCH'} (expected={case['expect']})")
    print(f"\n== 汇总 ==\ncases={len(CASES)} match={matched} mismatch={len(CASES) - matched}")
    print("说明：路径与根因按教学规则打分排序；阈值/权重为假设，非真实故障统计。")
    print("限制：真实诊断需示波器/电子负载/协议分析仪/热成像与原理图（guided）。")


if __name__ == "__main__":
    main()
