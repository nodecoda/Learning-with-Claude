#!/usr/bin/env python3
"""Ch 33/34：Track A（BLE/MCU 固件）与 Track B（蓝牙音频产品）转岗路线。"""
from __future__ import annotations

import argparse

TRACK_A = [
    ("W1", "BLE 协议栈：广播/扫描/连接/GATT + 抓包思维"),
    ("W2", "Cortex-M 裸机：启动/中断/DMA/低功耗 + QEMU"),
    ("W3", "RTOS：任务/队列/互斥/优先级反转/栈测量"),
    ("W4", "外设：SPI/I2C/UART/USB + 传感器驱动 + 电源"),
    ("W5", "BLE 产品固件：GATT 服务、连接参数、DFU/OTA、低功耗"),
    ("W6", "调试：HardFault、逻辑分析仪、BLE sniffer、功耗"),
    ("W7-8", "项目：BLE 传感器节点 + 电池续航报告"),
    ("W9-10", "Nordic/TI/FRECHIP/STM32WB SDK 迁移（guided）"),
    ("W11-12", "面试：协议题 + 项目复盘 + 现场 debug 演练"),
]
TRACK_B = [
    ("W1", "数字音频：PCM/I2S/采样率/位深/量化/抗混叠"),
    ("W2", "音频链路：ADC/MIC→DSP→Codec→DAC/AMP→喇叭"),
    ("W3", "Classic 蓝牙音频：A2DP/AVRCP/HFP/SCO + SBC"),
    ("W4", "LE Audio：LC3/CIS/BIS/BAP/CAP/Auracast"),
    ("W5", "DSP 基础：EQ/AGC/AEC/ANR/PLC/延迟预算"),
    ("W6", "TWS：主从同步、时钟漂移、多点、ANC/通透"),
    ("W7", "硬件：I2S/PDM、DAC/AMP、电源、RF 共存、声学"),
    ("W8", "SDK：BES/Airoha/CSR BlueLab 结构与调试（guided）"),
    ("W9-10", "项目：LE Audio/TWS 仿真 + 音频指标报告"),
    ("W11-12", "面试：音频指标 + 功耗/延迟 + 现场 debug"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["a", "b", "both"], default="both")
    args = ap.parse_args()
    if args.track in ("a", "both"):
        print("Track A — BLE/MCU firmware")
        for w, t in TRACK_A:
            print(f"  {w:<5} {t}")
    if args.track in ("b", "both"):
        print("Track B — Bluetooth audio product")
        for w, t in TRACK_B:
            print(f"  {w:<5} {t}")
    print("deliverable checklist: 1 firmware/demo, 1 measurable report (latency/power/SNR), 1 debug story, 1 protocol trace")


if __name__ == "__main__":
    main()
