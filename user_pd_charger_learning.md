---
name: pd-charger-course-scope
description: PD 充电器协议开发完整转岗课（2026-12）— 36 章 + 4 练习 + Final，纯仿真路线（Python、host C、QEMU Cortex-M），覆盖充电器/MCU 固件与 Linux Type-C/PD 两条方向
metadata:
  type: project
---

`embedded/pd_charger/` 是一套面向有强 Linux 编程 / 内核 / C·C++ / 网络背景工程师的「PD 充电器协议开发」转岗教材：不重复教 C/C++，而是把 JD 里的 PD 协议、快充兼容、MCU/外设、I2C/UART、电路理解与测试验证拆成可运行、可测量、可回归的机制，并分叉到充电器/MCU 固件（JD 主目标）与 Linux Type-C/PD（差异化）两条方向。

**Why:** 使用者有很强的 Linux 编程、Linux 内核、C/C++ 与网络编程经验，对嵌入式开发有基本了解；目标是完整转岗 PD 充电器协议开发工程师（JD：PD 协议与快充标准、MCU 开发流程、协议层代码、I2C/UART、电路理解、跨职能调试与验证）。用户确认：① 全部做完；② 无硬件条件下走纯仿真路线；③ 以充电器/MCU 固件为主目标，同时保留 Linux Type-C/PD 差异化方向。

**How to apply:**
- 文件结构：README + Ch 00–35（36 章）+ 练习 A–D（4 个）+ Final Project，共 42 篇；可运行脚本放 `code/`。
- Part 0（00–02）环境、JD 技能地图、USB-C/PD 充电器系统架构。
- Part 1（03–09）CC 检测、BMC/PHY、消息层、PDO/RDO、策略引擎、e-marker/Alt Mode、传统快充；练习 A。
- Part 2（10–15）功率拓扑/损耗、CC/CV/PPS/AVS、保护/热、原理图/PCB/EMI、电池/多口、认证/安规；练习 B。
- Part 3（16–22）Cortex-M 启动、外设、TCPC I2C、协议栈架构、C 实现、RTOS/低功耗、Bootloader/OTA；练习 C（QEMU 裸机 PD Source）。
- Part 4（23–28）协议分析、示波器/功率测量、互操作矩阵、故障诊断、性能优化、自动化 HIL；练习 D（兼容性矩阵）。
- Part 5（29–35）多口/DRP、EPR/AVS、Linux Type-C、Linux 充电、厂商方案、系统设计、职业路线；Final Project。
- 刻意不涵盖：重新教 C/C++ 语法、完整 PCB 画板与变压器设计、逐条法规认证代办、厂商 SDK 寄存器级 API（明确标 `guided`）、私有协议未公开细节。
- 证据纪律：`实测` = 本机 Linux x86_64、Python 3.14.4 + NumPy 2.5.5、gcc 15.2.0、arm-none-eabi-gcc 14.2.1、qemu-system-arm 10.2.1 真实运行的输出；`源码依据` = USB-IF 规范、Linux `include/linux/usb/pd.h`、Chromium EC 等；`guided` = 需要仪器/硬件/厂商 SDK/认证实验室，只给步骤与预期。
- 重点实测：CRC-32 0xCBF43926、BMC 270kbps/3.704µs、65W/240W PDO/RDO、GoodCRC 重试与 Hard Reset、PPS/AVS 量化、CC/CV 曲线、OVP/UVP/OCP/OTP/SCP 去抖锁存、热降额二分、多口分配、105 行兼容矩阵、QEMU Cortex-M3 裸机 PD Source（正常/OVP/I2C 故障）。

**状态：** ✅ 全部完成 (2026-12-23)：42 篇 16,851 行；`pytest -q embedded/pd_charger/code/*_test.py` → 54 passed；`final_pd_charger.py` → `FINAL SUMMARY scenarios=11 pass=True`；host C（gcc `-Wall -Wextra -Werror`）`bitfield_match=1`；QEMU Cortex-M3 正常 / OVP / I2C 故障三种镜像实测通过。根 README 与 MEMORY 已同步；真实硬件/仪器/厂商 SDK/认证实验室部分标 `guided`。
