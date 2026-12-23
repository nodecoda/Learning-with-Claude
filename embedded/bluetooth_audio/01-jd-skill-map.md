# Ch 01 — JD 技能地图：把岗位要求拆成可练的能力

> **目标**：逐条拆解这份蓝牙软件工程师 JD，识别显性要求与隐藏门槛；把 Linux/C/C++/网络背景映射到可迁移能力，并确定 Track A / Track B 的学习优先级。

## 为什么需要这个？

JD 写得像“清单”，面试却按“系统能力”打分。只会 STM32 点灯、只会调 Nordic API，都不够。先把每个要求翻译成：

1. **知识**：协议/架构/硬件原理；
2. **技能**：能写/能调/能测；
3. **证据**：作品、指标、debug 故事、协议 trace。

否则会陷入“学了很多 SDK 名字，但说不出为什么”的假学习。

## JD 逐条拆解

| JD 原话 | 真实含义 | 对应章节 | 可验证产出 |
|---|---|---|---|
| 2 年以上 M3/M4 蓝牙 SDK 产品开发 | 不是会点灯，要独立做 BLE 产品固件与量产问题 | Ch 10–15, 28–29 | QEMU 裸机 BLE 节点 + BLE 吞吐/功耗报告 |
| 独立完成单片机项目 | 能自己拆任务、选方案、调硬件、写文档 | Ch 10–15, 23–27 | 从启动到 DFU 的完整固件 |
| Nordic / TI / 富芮坤 FRECHIP | 至少熟一类 BLE SoC 的 SDK、协议栈和工具链 | Ch 08, 32 | SDK 架构对比 + 迁移清单 |
| BLE / 音频类产品 | BLE 数据产品与音频产品是两条能力线 | Ch 03–09 / Ch 16–22 | Track A / Track B 作品 |
| C/C++、Keil/IAR/BES/Airoha/CSR BlueLab | C 是主语言；音频 SoC SDK 是另一套生态 | Ch 08, 22, 32 | 可移植的架构层 + SDK 阅读笔记 |
| STM32/STM8、IAR/Keil | 能读手册、配时钟、调外设、用调试器 | Ch 10–14, 26 | 寄存器/中断/DMA 级代码 |
| UART/USB/IIC/SPI 外设 | 会写驱动、看波形、处理异常 | Ch 13, 14, 26 | 总线时序计算 + 逻辑分析仪计划 |
| 多线程与线程间通信 | RTOS 任务/队列/信号量/互斥/优先级继承 | Ch 15, 31 | 优先级反转复现与修复 |
| 数字/模拟电路基础，参与硬件设计评估 | 看得懂原理图、电源、分压、I2S/功放、RF 天线 | Ch 21, 23–25 | 原理图审查清单 + 功耗预算 |

## 隐藏要求（JD 没写但面试必问）

- **BLE 协议栈细节**：广播包格式、CRC/白化、连接参数、ATT MTU、GATT 句柄、配对/绑定、隐私 RPA。
- **低功耗**：连接间隔、事件占空比、sleep clock ppm、STOP/Standby 唤醒、平均电流测量。
- **音频指标**：采样率/位深、I2S/PDM、codec 延迟、抖动缓冲、PLC、SNR/THD、爆音/底噪。
- **调试方法**：HardFault 栈帧、map 文件、栈溢出、DMA/cache、I2C 死锁、BLE Sniffer、逻辑分析仪。
- **产品化**：OTA/DFU、双 Bank 回滚、MAC 地址、产测、认证、可追溯性。
- **硬件协作**：原理图审查、RF 匹配、地平面、去耦、天线净空、音频地与 RF 地。

## 你的背景如何映射

| 你的能力 | 可直接迁移到 | 需要补的“翻译层” |
|---|---|---|
| 强 Linux 编程 | 构建/脚本/测试/协议分析 | Keil/IAR、MCU 裸机、无 OS 环境 |
| 熟悉 Linux 内核 | 中断/并发/内存屏障/DMA/cache 心智 | Cortex-M NVIC、RTOS 任务/队列、HardFault |
| 丰富 C/C++ | 固件/驱动/音频管线/主机工具 | 嵌入式 C 约束、volatile、静态内存、MISRA 风格 |
| 网络编程 | BLE ATT/GATT、L2CAP、吞吐计算、抓包 | 2.4GHz RF、连接事件、链路层状态机 |
| 对嵌入式基本了解 | 上手快、能读手册 | 蓝牙协议栈、音频、硬件电路与 RF |

**结论**：你不是“从零转行”，而是“带着系统/协议/并发能力，补蓝牙域 + MCU 实时性 + 音频/硬件”。学习重点排序：

1. BLE 协议与状态机（Ch 03–09）；
2. Cortex-M + RTOS 实时性（Ch 10–15）；
3. 音频链路（Ch 16–22）；
4. 硬件/调试/产测（Ch 23–27）；
5. 产品架构与 SDK（Ch 28–35）。

## 两条就业方向

### Track A — BLE / MCU 固件
- **目标岗位**：Nordic/TI/FRECHIP/STM32WB 的 BLE 节点、穿戴、传感器、HID、Mesh、工业网关。
- **核心**：BLE 协议栈 + RTOS + 外设 + 低功耗 + DFU。
- **面试高频**：广播包、连接参数、GATT、MTU、低功耗、HardFault、优先级反转。

### Track B — 蓝牙音频产品
- **目标岗位**：BES/Airoha/CSR BlueLab 的 TWS 耳机、头戴、音箱、LE Audio 产品。
- **核心**：A2DP/HFP、LE Audio/LC3、I2S/Codec/DSP、TWS 同步、电源/声学。
- **面试高频**：A2DP vs LE Audio、SBC/LC3、延迟预算、抖动缓冲、TWS 漂移、爆音/底噪。

两条线共用 Ch 00–15 的地基；Ch 16–22 偏 Track B，Ch 28–29 偏 Track A，Ch 30 偏 Track B。**不要只学 SDK 名字**，要用本课代码把机制跑出来。

## 12 周怎么排

参考 `code/33_career_roadmap.py`：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/33_career_roadmap.py --track both
```

实测输出（节选）：

```text
Track A — BLE/MCU firmware
  W1    BLE 协议栈：广播/扫描/连接/GATT + 抓包思维
  W2    Cortex-M 裸机：启动/中断/DMA/低功耗 + QEMU
  W3    RTOS：任务/队列/互斥/优先级反转/栈测量
...
Track B — Bluetooth audio product
  W1    数字音频：PCM/I2S/采样率/位深/量化/抗混叠
  W2    音频链路：ADC/MIC→DSP→Codec→DAC/AMP→喇叭
...
deliverable checklist: 1 firmware/demo, 1 measurable report (latency/power/SNR), 1 debug story, 1 protocol trace
```

## 动手练习

1. 用一张表把你自己的经历映射到 JD 的 8 条要求；每条写“已有证据/缺口/补法”。
2. 选 Track A 或 Track B，写出你的 3 个项目标题（不要写“学习 XX”，要写可演示产物）。
3. 找一个真实 BLE 产品（手环/耳机），列出它可能使用的 3 个 GATT 服务和 2 个连接参数。

## 本章重点整理

- JD 的核心是 **BLE + 音频 + MCU 实时性 + 硬件调试**，C 语言只是基础。
- Linux 背景能迁移协议/并发/调试能力，但要补 Cortex-M、RTOS、RF、音频时钟。
- 用“知识 → 技能 → 证据”组织学习，面试才有东西讲。

## 自我检核

- [ ] 能不看 JD 说出 6 项核心能力
- [ ] 能解释 Track A 与 Track B 的差异和共用地基
- [ ] 能说出自己最强的 2 个可迁移能力和最缺的 2 个域知识
- [ ] 有一个可演示作品清单，而不是“学过某 SDK”

## 延伸阅读

- **[Bluetooth Core Specification](https://www.bluetooth.com/specifications/specs/core-specification/)** — SIG
  - **读哪里**：Vol 6 Part B 与 Vol 3 Part F；对应 JD 的 BLE SDK 与协议栈能力。
- **[Zephyr Bluetooth](https://docs.zephyrproject.org/latest/connectivity/bluetooth/bluetooth.html)** — 开源 BLE 栈文档
  - **读哪里**：Overview、GATT、LE Audio；适合对照 Nordic/TI SDK 的概念。
- **[FreeRTOS Documentation](https://www.freertos.org/Documentation/02-Kernel/02-Kernel-features/00-RTOS-fundamentals)** — FreeRTOS
  - **读哪里**：Task/Queue/Mutex；对应 JD 的“多线程与线程间通信”。

→ [Ch 02 蓝牙系统架构](./02-bluetooth-system-architecture.md)
