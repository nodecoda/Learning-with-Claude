# 蓝牙软件工程师转岗课：BLE 协议栈、蓝牙音频与 MCU 固件工程

> 给有强 Linux 编程 / 内核 / C·C++ / 网络背景、想完整转岗蓝牙嵌入式软件工程师的工程师。

这门课不要求先买 Nordic / TI / 富芮坤 / BES / Airoha / CSR 开发板。我们用 **Python 仿真 BLE 空中包、状态机、抖动缓冲与音频管线，host C 做 MCU/RTOS/环形缓冲，`arm-none-eabi-gcc + QEMU Cortex-M3` 跑裸机 BLE 传感器节点**，把 JD 里的 BLE SDK、音频产品、STM32/Keil/IAR、UART/USB/I2C/SPI、多线程与硬件联调拆成可动手的机制。覆盖两条就业方向：

- **Track A — BLE / MCU 固件**：Nordic nRF52/53、TI CC26xx、富芮坤 FRECHIP、STM32WB/STM8 一类平台，主打 BLE 协议栈、RTOS、低功耗、外设、DFU/OTA。
- **Track B — 蓝牙音频产品**：BES、Airoha、CSR BlueLab 等音频 SoC SDK，主打 Classic A2DP/HFP、LE Audio/LC3、TWS 同步、DSP/Codec、电源与声学硬件联调。

全课 **36 章 + 4 个练习 + 1 个 Final + README，共 42 篇**；可运行脚本都在 [`code/`](./code/)。

> **证据约定**：`实测` = 在本机（Linux x86_64、Python 3.14.4 + NumPy 2.5.5、gcc 15、arm-none-eabi-gcc 14.2.1、qemu-system-arm 10.2.1）真实跑出的输出；`guided` = 需要厂商 SDK / 开发板 / 射频仪器，只给步骤与预期，不伪造输出。厂商 SDK 章节不编造寄存器值与 API 返回值。

## 为什么学这个？

- **JD 的门槛不是 C 语言，而是“BLE + 音频 + MCU + 硬件”四件套**：会写 C/C++ 只是入场券；真正区分候选人的是能不能解释广播包、连接参数、GATT 状态机、RTOS 抢占、I2S/Codec、低功耗和断连定位。
- **Linux 背景是优势，但要会翻译**：中断/并发/内存屏障/协议栈/抓包这些经验，直接对应 ISR、RTOS、BLE 空中包和 HardFault 调试；缺的是裸机资源约束、2.4GHz RF、音频时钟和厂商 SDK。
- **两条方向共用 60% 地基**：BLE 协议、Cortex-M、RTOS、外设、低功耗、调试、产测；后段再分叉到 BLE 传感器固件或 TWS/LE Audio 产品。
- **纯仿真也能形成闭环**：BLE 广播/CRC/白化/GATT、音频 ADPCM/抖动缓冲/PLC、TWS 漂移、QEMU 裸机启动与 SysTick、DFU 回滚都能本机跑出真实数字。

## 先修知识

| 领域 | 需要到什么程度 | 不要求 |
|---|---|---|
| C | 指针、结构体、位运算、volatile、链接 | MISRA-C、寄存器手册经验（会讲） |
| C++ | 能读类/模板/RAII 写主机工具 | 嵌入式 C++ 框架 |
| Linux | 编译、gdb、socket、脚本、并发 | 内核驱动经验（有更好） |
| 数学 | 复数、dB、采样定理直觉 | 通信/声学专业背景 |
| 硬件 | 知道电压/电流/电阻/电容 | 画过 PCB 或调过 RF |

## 课程地图

### Part 0 — 岗位全景与仿真环境（Ch 00–02）
- [Ch 00 环境搭建](./00-environment-setup.md)：Python/NumPy、gcc、arm-none-eabi-gcc、QEMU、测试运行方式
- [Ch 01 JD 技能地图](./01-jd-skill-map.md)：逐条拆解 JD、你的 Linux 背景如何映射、两条方向怎么选
- [Ch 02 蓝牙系统架构](./02-bluetooth-system-architecture.md)：Classic/BLE/LE Audio、Controller/Host/HCI、音频 SoC 与产品数据流

### Part 1 — BLE 协议栈（Ch 03–09）
- [Ch 03 BLE PHY 与 2.4GHz 射频](./03-ble-phy-radio.md)：信道、GFSK、1M/2M/Coded、链路预算
- [Ch 04 BLE Link Layer](./04-ble-link-layer.md)：广播 PDU、CRC24、白化、信道映射、连接事件
- [Ch 05 GAP 与连接参数](./05-ble-gap-connection.md)：广播/扫描/连接、interval/latency/timeout、吞吐
- [Ch 06 L2CAP/ATT/GATT](./06-ble-att-gatt.md)：ATT MTU、句柄、读写/通知、分片
- [Ch 07 BLE 安全与 SMP](./07-ble-security-smp.md)：配对、绑定、AES-CMAC、RPA、密钥存储
- [Ch 08 BLE SDK 架构](./08-ble-sdk-architecture.md)：SoftDevice/Zephyr/SimpleLink/FRECHIP、事件循环与延迟回调
- [Ch 09 BLE Profile 与产品](./09-ble-profiles-products.md)：电池/设备信息/HID/自定义服务、产品状态机
- [练习 A：BLE 链路与 GATT 仿真](./practice-a-ble-link-gatt-sim.md)

### Part 2 — Cortex-M、RTOS 与固件地基（Ch 10–15）
- [Ch 10 Cortex-M 与 MCU 平台](./10-cortex-m-and-mcu-families.md)：异常、NVIC、SysTick、栈、常见 BLE MCU
- [Ch 11 启动、链接与 DFU](./11-boot-linker-dfu.md)：向量表、.data/.bss、双 Bank、trial boot
- [Ch 12 时钟、低功耗与看门狗](./12-clock-power-watchdog.md)：PLL、32.768kHz、sleep clock、wake latency
- [Ch 13 GPIO 与外设总线](./13-gpio-bus-protocols.md)：I2C/SPI/UART/USB/I2S 帧、时序与电气
- [Ch 14 中断、DMA 与 cache](./14-interrupts-dma-cache.md)：NVIC、ISR、环形缓冲、cache 一致性
- [Ch 15 RTOS 与并发](./15-rtos-concurrency.md)：任务、队列、互斥、优先级反转、栈测量
- [练习 B：QEMU Cortex-M BLE 传感器节点](./practice-b-cortex-m-ble-node.md)

### Part 3 — 音频链路与蓝牙音频（Ch 16–22）
- [Ch 16 数字音频基础](./16-digital-audio-basics.md)：采样、量化、PCM/I2S/PDM、时钟域
- [Ch 17 音频 Codec](./17-audio-codecs.md)：SBC/AAC/aptX/LC3/Opus、IMA ADPCM 实测
- [Ch 18 Classic 蓝牙音频](./18-classic-bt-audio.md)：A2DP/AVRCP/HFP/SCO、SBC RTP 打包
- [Ch 19 LE Audio](./19-le-audio.md)：LC3、CIS/BIS、BAP/CAP、Auracast
- [Ch 20 音频管线与 DSP](./20-audio-pipeline-dsp.md)：AEC/NS/AGC、抖动缓冲、PLC、延迟预算
- [Ch 21 音频硬件接口](./21-audio-hardware-interface.md)：I2S/PDM、DAC/AMP、耦合电容、pop 音
- [Ch 22 音频 SoC SDK](./22-audio-soc-sdk.md)：MCU+DSP 双核、TWS 同步、BES/Airoha/CSR 架构
- [练习 C：音频管线与丢包隐藏](./practice-c-audio-pipeline-sim.md)

### Part 4 — 硬件、电源、调试与产测（Ch 23–27）
- [Ch 23 原理图与模拟基础](./23-schematic-analog-basics.md)：分压、LDO/Buck、RC、LED、去耦
- [Ch 24 RF、天线与共存](./24-rf-antenna-coexistence.md)：链路预算、VSWR、PCB 天线、Wi-Fi 共存
- [Ch 25 电源与电池](./25-power-battery-thermal.md)：BLE/音频平均电流、续航、充电与热
- [Ch 26 工具链与调试仪器](./26-toolchain-debug-instrumentation.md)：Keil/IAR/GCC、SWD、RTT、逻辑分析仪、Sniffer
- [Ch 27 产测与认证](./27-manufacturing-test-certification.md)：RF/音频/地址/校准、SIG/FCC/CE
- [练习 D：BLE+音频产品集成仿真](./practice-d-calibration-bist-ota.md)

### Part 5 — 产品工程与双方向（Ch 28–35）
- [Ch 28 BLE 产品固件架构](./28-ble-product-firmware.md)：事件驱动、状态机、低电、DFU、故障
- [Ch 29 吞吐、延迟与功耗优化](./29-throughput-latency-power.md)：MTU/PHY/interval/能耗模型
- [Ch 30 TWS 音频产品固件](./30-tws-audio-product-fw.md)：主从、漂移、多点、ANC、电量
- [Ch 31 常见 Bug 与调试](./31-common-bugs-debugging.md)：HardFault、竞态、死锁、爆音、断连
- [Ch 32 厂商 SDK 对比](./32-vendor-sdk-comparison.md)：Nordic/TI/FRECHIP/STM32WB/BES/Airoha/CSR
- [Ch 33 Track A：BLE/MCU 工程师路线](./33-track-a-ble-mcu-engineer.md)
- [Ch 34 Track B：蓝牙音频产品工程师路线](./34-track-b-audio-product-engineer.md)
- [Ch 35 面试与系统设计](./35-interview-system-design.md)
- [Final Project：端到端蓝牙音频设备仿真](./final-project-bt-audio-device.md)

## 学习方式建议

1. **先跑再读**：每章先运行 `code/NN_*.py`，看到真实输出再回读机制。
2. **按 JD 反查**：Ch 01 的表格就是面试清单，每学完一个 Part 回来打勾。
3. **故意弄坏**：改 MTU、丢更多音频包、把连接间隔设成 7.5ms、把优先级反转打开，观察指标变化。
4. **两条线都保留**：Track A 的 BLE/RTOS/低功耗是 Track B 的地基；Track B 的音频/时钟/电源反哺 Track A。

## 精选资料

- **Bluetooth Core Specification**（SIG）：Vol 6 Part B（Link Layer）、Vol 3 Part F/G（ATT/GATT）、Vol 6 Part H（SMP）。
- **Bluetooth Low Energy: The Developer's Handbook** — Robin Heydon：BLE 协议栈心智模型。
- **The SBC Specification / A2DP Technical Specification**：Classic 音频打包。
- **LC3 Specification / Basic Audio Profile (BAP)**：LE Audio 架构与帧。
- **FreeRTOS 官方文档**：任务/队列/互斥/优先级继承。
- **Nordic Infocenter / Zephyr Bluetooth 文档 / TI SimpleLink Academy**：厂商 SDK 的公开入口。
- **《Making Embedded Systems》** — Elecia White：嵌入式工程习惯与调试。

> 学完本课你应能：解释 BLE 从广播到通知的全链路；写一个 QEMU 裸机 BLE 传感器节点；量化音频丢包/延迟/功耗；说清 A2DP 与 LE Audio 差异；在面试里定位 HardFault、断连、爆音与续航问题。
