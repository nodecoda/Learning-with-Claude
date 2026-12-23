---
name: bluetooth-audio-course-scope
description: 蓝牙软件工程师完整转岗课（2026-12）— 36 章 + 4 练习 + Final，纯仿真路线（Python/NumPy、host C、QEMU Cortex-M），覆盖 BLE/MCU 固件与蓝牙音频产品两条方向
metadata:
  type: project
---

`embedded/bluetooth_audio/` 是一套面向有强 Linux 编程 / 内核 / C·C++ / 网络背景工程师「完整转岗蓝牙软件工程师」的教材：不重复教 C/C++，而是把 JD 里的 BLE SDK、STM32/Keil/IAR、UART/USB/I2C/SPI、多线程、蓝牙音频 BASE/BES/Airoha/CSR、硬件基础拆成可运行、可测量、可验证的机制，并分叉到 BLE/MCU 固件与蓝牙音频产品两条就业方向。

**Why:** 使用者有很强的 Linux 编程、Linux 内核、C/C++ 与网络编程经验，对嵌入式开发有基本了解；目标是完整转岗蓝牙软件工程师（JD：Nordic/TI/富芮坤 FRECHIP/STM32WB，BLE/音频产品，BES/Airoha/CSR BlueLab，Keil/IAR，UART/USB/IIC/SPI 外设，多线程通信，数字/模拟电路基础）。用户确认：① 完整转岗版；② 无硬件条件下走纯仿真路线；③ BLE/MCU 固件（Track A）与蓝牙音频产品（Track B）两条方向都写。

**How to apply:**
- 文件结构：README + Ch 00–35（36 章）+ 练习 A–D（4 个）+ Final Project，共 42 篇；可运行脚本放 `code/`。
- Part 0（00–02）环境、JD 技能地图、蓝牙系统架构（Classic/BLE/LE Audio、Controller/Host/HCI、音频 SoC）。
- Part 1（03–09）BLE 协议栈：PHY/2.4GHz、Link Layer/CRC/白化、GAP/连接参数、L2CAP/ATT/GATT、SMP/安全、SDK 架构、Profile/产品状态机；练习 A。
- Part 2（10–15）Cortex-M 与 MCU 平台、启动/链接/DFU、时钟/低功耗/看门狗、GPIO/I2C/SPI/UART/USB/I2S、中断/DMA/cache、RTOS/并发；练习 B（QEMU 裸机 BLE 节点）。
- Part 3（16–22）数字音频/PCM/I2S/PDM、音频 codec、A2DP/HFP、LE Audio/LC3、音频管线/PLC/AGC、音频硬件接口、音频 SoC/SDK/TWS 同步；练习 C。
- Part 4（23–27）原理图与模拟基础、RF/天线/共存、电源/电池/热、工具链/调试仪器、产测与认证；练习 D。
- Part 5（28–35）BLE 产品固件、吞吐/延迟/功耗优化、TWS 产品固件、常见 Bug、厂商 SDK 对比、Track A/B 路线、面试与系统设计；Final Project。
- 刻意不涵盖：重新教 C/C++ 语法、完整 MISRA-C 逐条、PCB 画板/射频匹配实操、完整法规认证代办、私有厂商 SDK API 细节（明确标 `guided`）。
- 证据纪律：`实测` = 本机 Linux x86_64、Python 3.14.4 + NumPy 2.5.5、gcc 15.2.0、arm-none-eabi-gcc 14.2.1、qemu-system-arm 10.2.1 真实运行的输出；`guided` = 需要厂商 SDK/开发板/射频/声学仪器，只给步骤与预期，绝不伪造厂商寄存器/API/仪器结果。
- 重点实测：BLE CRC24 check、白化对合、ATT/GATT 仿真；IMA ADPCM/抖动缓冲/PLC SNR；TWS ppm 漂移补偿；双 Bank OTA 校验与断电回滚；QEMU Cortex-M3 裸机启动/POST/SysTick/通知/故障安全态。

**状态：** ✅ 全部完成 (2026-12-23)：42 篇 5,094 行；pytest 33 passed；Final 8 场景全部 PASS；QEMU Cortex-M3 正常/故障裸机固件实测；厂商 SDK/真实 RF/声学/功耗仪器路径明确标 `guided`。
