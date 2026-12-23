---
name: mmwave-radar-course-scope
description: 车载毫米波雷达嵌入式软件完整转岗课（2026-12）— 36 章 + 4 练习 + Final，纯仿真路线（Python/NumPy、host C、QEMU Cortex-M、虚拟 CAN），覆盖雷达 SoC 固件与 ADAS 域控/Linux SoC 两条方向
metadata:
  type: project
---

`embedded/mmwave_radar/` 是一套面向 Linux 内核 / 驱动 / 网络 / C·C++ 背景工程师「完整转岗车载毫米波雷达嵌入式软件」的教材：不求重讲 C/C++，求把 FMCW 雷达信号链、嵌入式实时固件、外设与高速数据链路、CAN FD/UDS/OTA 诊断、校准/BIST/功能安全/定点优化讲透，并分叉到雷达 SoC 固件与 ADAS 域控/Linux SoC 两条就业方向。

**Why:** 使用者有很强 Linux 编程、Linux 内核、C/C++ 与网络编程经验，对嵌入式有基本了解；目标是完整转岗江门车载毫米波雷达嵌入式软件岗（JD：MCU/DSP/雷达 SoC、SPI/LVDS/CAN/Ethernet、采集/配置/校准/BIST/故障诊断、信号处理移植/定点化/实时优化、CAN FD/UDS/OTA、联调路测）。用户确认：① 完整转岗版；② 无硬件，走纯仿真路线（Python/NumPy + host C + QEMU Cortex-M + 虚拟 CAN）；③ 雷达 SoC 固件与 ADAS 域控/Linux SoC 两个方向都写。

**How to apply:**
- 文件结构：README + Ch 00–35（36 章）+ 练习 A–D（4 个）+ Final Project，共 42 篇；可运行脚本放 `code/`。
- Part 0（00–02）岗位全景、雷达 ECU 数据流与仿真环境。
- Part 1（03–09）FMCW 原理、距离/速度/角度 MIMO、CFAR、点云跟踪、校准。
- Part 2（10–15）Cortex-M/R、启动/链接、MMIO、中断、DMA/cache、RTOS/实时性。
- Part 3（16–20）SPI 配雷达、I2C/UART 调试、LVDS/CSI-2、车载以太网、数据采集流水线。
- Part 4（21–26）CAN/CAN FD、ISO-TP/UDS、OTA/bootloader、故障管理、DoIP/SOME-IP。
- Part 5（27–30）BIST、ISO 26262/21434、定点化、实时性能优化。
- Part 6（31–32）方向 A：雷达 SoC 平台与固件工程（TI AWR / NXP S32R / Infineon AURIX+CTRX）。
- Part 7（33–34）方向 B：ADAS 域控架构与 Linux SoC BSP/雷达接入。
- Part 8（35）面试、系统设计与项目叙事。
- 刻意不涵盖：硬件射频/天线设计、Web/云、完整 AUTOSAR 规范逐条读、重新教 C/C++ 语法。
- 证据纪律：Python/NumPy 与 host C 示例本机实测后贴输出；QEMU Cortex-M 与虚拟 CAN 示例在安装工具链后实测；无法本机验证的厂商 SDK/硬件路径明确标 `guided`，不伪造输出。

**状态：** ✅ 全部完成 (2026-12-23)：42 篇 14,738 行；pytest 56 passed；Final ECU 仿真 6 个场景全部 PASS；QEMU Cortex-M3 裸机固件已实测启动并输出检测结果；host C 定点/性能示例与虚拟 CAN 示例已实测，厂商 SDK/真实硬件路径明确标 guided。
