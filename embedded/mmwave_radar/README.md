# 车载毫米波雷达嵌入式软件：从 FMCW 信号链到雷达 SoC 与 ADAS 域控

> 给有 Linux 内核 / 驱动 / 网络 / C·C++ 底子、想完整转岗车载毫米波雷达嵌入式软件的工程师。

这门课不要求买雷达开发板。我们用 **Python/NumPy 仿真雷达信号链、host C 做定点与实时预算、arm-none-eabi + QEMU Cortex-M 跑裸机固件、Linux 虚拟 CAN（SocketCAN vcan / Python 虚拟总线）跑诊断协议**，把一辆车上的雷达 ECU 从天线到 CAN 帧完整搭一遍。覆盖两条就业方向：**A. 雷达 SoC 固件（TI/NXP/Infineon 一类平台，C + RTOS/AUTOSAR + HIL）**；**B. ADAS 域控 / Linux SoC（Yocto/BSP、车载以太网、传感器接入与性能调优）**。

全课 **36 章 + 4 个练习 + 1 个 Final Project + 本 README，共 42 篇**；可运行脚本放在 [`code/`](./code/)。

> **证据约定**：`实测` = 在本机（Linux x86_64、Python 3.14.4 + NumPy 2.5.5、gcc 15、arm-none-eabi-gcc + qemu-system-arm）真实跑出的输出；`源码依据` = 对照官方 spec / TRM / 源码；`guided` = 需要额外硬件或厂商 SDK，只给步骤与预期，不伪造输出。

## 为什么学这个？

- **岗位缺口不在 C 语言，而在“雷达域 + 实时固件 + 车载协议”**：JD 写的是 MCU/DSP/雷达 SoC、SPI/LVDS/CAN/Ethernet、校准/BIST/故障诊断、定点化/实时优化、CAN FD/UDS/OTA。会写 C 只是入场券。
- **Linux 背景是差异化优势，但要会翻译**：MMIO、DMA、中断、cache 一致性、内存屏障、perf/ftrace 这些经验，对应到裸机/RTOS 就是确定性、WCET、ISR 延迟和现场定位能力。
- **仿真路线足以形成完整闭环**：FMCW 数学可以仿真，定点误差可以量化，裸机启动/中断/DMA 可以在 QEMU 上跑，CAN/UDS/OTA 可以在 Linux vcan 上跑。没有硬件也能做出可演示、可面试的项目。
- **两条方向共用 80% 地基**：雷达信号链、实时固件、车载通信、诊断与安全是两条路都要的；后 4 章分别补 Radar SoC 固件与 ADAS 域控/Linux SoC 的平台差异。

## 先修知识

| 领域 | 需要到什么程度 | 不要求 |
|---|---|---|
| C | 指针、结构体、位运算、volatile、链接过程 | MISRA-C 经验（本课会讲） |
| C++ | 会读类/模板/RAII，能写主机侧工具 | 嵌入式 C++ 框架经验 |
| Linux | 会编译、gdb、perf、socket、脚本 | 内核驱动开发经验（有更好） |
| 数学 | 复数、傅里叶变换直觉、矩阵乘法 | 雷达/通信专业背景 |
| 嵌入式 | 知道寄存器、中断、RTOS 是什么 | 买过开发板或做过量产项目 |

## 课程地图

### Part 0 — 岗位全景与仿真环境（Ch 00–02）

- [Ch 00 环境搭建：Python、C、QEMU Cortex-M 与虚拟 CAN](./00-environment-setup.md)：把整门课的仿真工具链一次装好并跑通
- [Ch 01 雷达 ECU 软件岗位地图](./01-radar-ecu-software-map.md)：JD 逐条拆解、Tier1/SoC/域控分工、两条方向怎么选
- [Ch 02 车载毫米波雷达系统架构](./02-radar-system-architecture.md)：天线→MMIC→ADC→SoC→DSP/HWA→MCU→CAN/Ethernet 的数据流

### Part 1 — 雷达物理与信号处理（Ch 03–09）

- [Ch 03 FMCW 原理](./03-fmcw-principles.md)：chirp、beat frequency、距离/速度/角度公式与模糊
- [Ch 04 距离维处理](./04-range-processing.md)：ADC 采样、窗函数、range FFT、距离分辨率与最大距离
- [Ch 05 速度维处理](./05-doppler-processing.md)：chirp/frame、Doppler FFT、速度分辨率、TDM 与速度模糊
- [Ch 06 角度维与 MIMO](./06-angle-mimo.md)：虚拟阵列、angle FFT、DOA、波束成形与 MIMO 体制
- [Ch 07 CFAR 与目标检测](./07-cfar-detection.md)：噪声估计、CA/OS-CFAR、门限、虚警与漏检
- [Ch 08 点云、聚类与跟踪](./08-tracking-and-pointcloud.md)：点云输出、聚类、卡尔曼滤波、航迹关联
- [Ch 09 雷达校准](./09-radar-calibration.md)：幅相/角度/距离/温度校准、EOL 下线校准与在线自校准

### Part 2 — 嵌入式实时软件地基（Ch 10–15）

- [Ch 10 ARM Cortex-M/R 架构](./10-arm-cortex-m-r.md)：异常模型、寄存器、栈、内存映射、特权级与 lockstep
- [Ch 11 启动代码与链接脚本](./11-boot-and-linker.md)：reset vector、向量表、.data/.bss、链接脚本、clock 初始化
- [Ch 12 MMIO 与寄存器驱动](./12-mmio-and-register-drivers.md)：volatile、位操作、read-modify-write、内存屏障、寄存器手册阅读法
- [Ch 13 中断与 ISR](./13-interrupts-and-isr.md)：NVIC/GIC、优先级、中断延迟、deferred work、可重入与栈
- [Ch 14 DMA 与 cache 一致性](./14-dma-and-cache-coherency.md)：ping-pong buffer、clean/invalidate、对齐、barrier 与数据搬运
- [Ch 15 RTOS 与实时性](./15-rtos-and-real-time.md)：FreeRTOS/AUTOSAR OS、任务/队列/信号量、优先级反转、WCET、看门狗

### Part 3 — 外设与高速数据链路（Ch 16–20）

- [Ch 16 SPI 与雷达 MMIC 配置](./16-spi-radar-config.md)：模式、时序、DMA、寄存器配置序列与错误恢复
- [Ch 17 I2C / UART 与调试链路](./17-i2c-uart-debug.md)：传感器总线、日志、命令 shell、错误注入与现场诊断
- [Ch 18 LVDS / CSI-2 与原始数据链路](./18-lvds-csi2-raw-data.md)：串行/解串、lane sync、CRC、ADC 原始数据打包
- [Ch 19 车载以太网](./19-automotive-ethernet.md)：100BASE-T1/1000BASE-T1、VLAN、TSN、DoIP/SOME-IP 概览
- [Ch 20 雷达数据采集流水线](./20-radar-data-acquisition-pipeline.md)：ADC→DMA→ping-pong→FFT→HWA 的端到端时序与时间戳

### Part 4 — 车载通信与诊断（Ch 21–26）

- [Ch 21 CAN 与 CAN FD](./21-can-and-canfd.md)：仲裁、位定时、错误帧、bus-off、FD/BRS 与 SocketCAN 实操
- [Ch 22 ISO-TP 与 UDS 基础](./22-iso-tp-and-uds-basics.md)：多帧传输、会话、安全访问、DID、DTC、例程控制
- [Ch 23 UDS 实战](./23-uds-hands-on.md)：在虚拟 CAN 上实现 0x10/0x27/0x22/0x2E/0x19/0x31/0x3E
- [Ch 24 OTA 与 Bootloader](./24-ota-and-bootloader.md)：A/B 分区、回滚、签名校验、断电保护与升级状态机
- [Ch 25 诊断与故障管理](./25-diagnostics-and-fault-management.md)：DTC/DEM、故障隔离、reset reason、日志与黑匣子
- [Ch 26 DoIP 与 SOME/IP](./26-doip-and-someip.md)：车载以太网诊断、服务发现与序列化、与 CAN 诊断的边界

### Part 5 — 校准、自检、功能安全与优化（Ch 27–30）

- [Ch 27 BIST 与自检](./27-bist-and-self-test.md)：POST、MBIST、LBIST、RF BIST、ADC BIST、看门狗与 ECC
- [Ch 28 功能安全与信息安全基础](./28-functional-safety-and-security.md)：ISO 26262、ASIL/FTTI、安全状态、lockstep、FMEDA；ISO/SAE 21434 与 secure boot
- [Ch 29 定点化优化](./29-fixed-point-optimization.md)：Q 格式、饱和/舍入、动态范围、SQNR、定点 FFT/CFAR
- [Ch 30 实时性能优化](./30-real-time-performance-tuning.md)：cycle budget、profiling、intrinsics、HWA/SPT、内存带宽、DMA 与计算重叠

### Part 6 — 方向 A：雷达 SoC 固件（Ch 31–32）

- [Ch 31 雷达 SoC 平台架构](./31-radar-soc-architecture.md)：TI AWR / NXP S32R / Infineon AURIX+CTRX 的核、HWA/SPT、IPC 与启动链
- [Ch 32 雷达 SoC 固件工程](./32-radar-soc-firmware-engineering.md)：SPI 配置、校准 NVM、BIST、诊断、AUTOSAR MCAL/BSW 集成与现场定位

### Part 7 — 方向 B：ADAS 域控 / Linux SoC（Ch 33–34）

- [Ch 33 ADAS 域控架构](./33-adas-domain-controller-architecture.md)：SoC+MCU、传感器接入、SOME-IP/DDS、时间同步与安全分区
- [Ch 34 Linux SoC BSP 与雷达接入](./34-linux-soc-bsp-and-radar-integration.md)：Yocto/BSP、设备树、驱动、PREEMPT_RT、启动/OTA 与雷达数据接入

### Part 8 — 综合与面试（Ch 35）

- [Ch 35 面试、系统设计与项目叙事](./35-interview-and-system-design.md)：高频题、白板系统设计、故障排查与简历项目表达

### 练习与 Final

- [练习 A：FMCW 信号处理链（Python → C 定点）](./practice-a-fmcw-signal-chain.md)
- [练习 B：虚拟 CAN 上的 UDS 诊断节点](./practice-b-uds-diagnostic-node.md)
- [练习 C：QEMU Cortex-M 裸机雷达采集](./practice-c-baremetal-radar-acquisition.md)
- [练习 D：校准、BIST 与 OTA 故障注入](./practice-d-calibration-bist-ota.md)
- [Final Project：端到端雷达 ECU 仿真](./final-project-radar-ecu-simulation.md)

## 学习方式建议

1. **每章先跑再读**：把 `code/` 里对应的脚本跑一遍，改一个参数看输出怎么变，再回头看公式。
2. **两条方向先共用、后分叉**：Ch 00–30 是共同地基；Ch 31–34 再按目标岗位补平台差异。不要一开始就纠结选 TI 还是 NXP。
3. **仿真不是玩具**：每个仿真都在复现量产代码会遇到的约束——定点溢出、DMA 对齐、ISR 延迟、CAN 位定时、UDS 超时、OTA 断电。
4. **把踩雷当素材**：每章的“踩雷集锦”和练习里的故障注入，都是面试里“你遇到过最难的问题”的答案来源。

## 精选资料库

### 必读基础

- **《Introduction to Radar Systems》** — Merrill I. Skolnik（McGraw-Hill）
  - 雷达系统经典；第 3 章 FMCW、第 4 章检测、第 10 章跟踪，对应 Part 1 的大部分概念。
- **《Principles of Modern Radar: Basic Principles》** — Mark A. Richards 等（SciTech）
  - 现代雷达信号处理最系统的教材；距离/多普勒/CFAR/DOA 的数学推导比多数博客可靠。
- **[TI mmWave Training / Radar Academy](https://www.ti.com/sitesearch/en-us/docs/universal-search.html?q=mmwave%20training)**
  - 面向 FMCW 与 AWR 平台的官方课程；Ch 03–09、Ch 20、Ch 31 的直接参考。
- **[NXP S32R Radar SDK / Reference Manual](https://www.nxp.com/products/processors-and-microcontrollers/s32-automotive-platform/s32r-radar-processing)**
  - S32R 的 SPT、雷达信号链与 AUTOSAR 集成文档；Ch 31–32 的平台参考。

### 规范与官方文档

- **[ISO 11898-1:2015 CAN / CAN FD](https://www.iso.org/standard/63648.html)**
  - CAN 数据链路层与 CAN FD 帧格式的权威定义；Ch 21 的仲裁/错误处理以它为准。
- **[ISO 14229-1 UDS](https://www.iso.org/standard/72439.html)**
  - 统一诊断服务的服务定义；Ch 22–23 的 0x10/0x27/0x22/0x2E/0x19/0x31 都来自这里。
- **[ISO 15765-2 ISO-TP](https://www.iso.org/standard/66574.html)**
  - 基于 CAN 的多帧传输；Ch 22 的 FF/CF/FC 与流控参数。
- **[AUTOSAR Classic Platform Specs](https://www.autosar.org/standards/classic-platform/)**
  - MCAL/OS/RTE/DCM/DEM/NvM 的官方规范；Ch 15、Ch 25、Ch 32 的边界参考。
- **[ISO 26262:2018](https://www.iso.org/standard/68383.html)**
  - 道路车辆功能安全；Ch 28 只取 ASIL/FTTI/安全状态等岗位常用概念。

### 推荐论文与文章

- **[FMCW Radar Signal Processing (TI Application Report)](https://www.ti.com/lit/an/swra581b/swra581b.pdf)**
  - 从 chirp 到 range/Doppler/angle 的工程推导，适合配合 Ch 03–06 读。
- **[Understanding the Fundamentals of FMCW Radar](https://www.ti.com/lit/wp/spyy005/spyy005.pdf)**
  - 更短的入门白皮书，先建立直觉再读上面的应用报告。
- **[CAN Bus Explained — A Simple Intro (CSS Electronics)](https://www.csselectronics.com/pages/can-bus-simple-intro-tutorial)**
  - 图解 CAN 仲裁/位定时/错误帧，配合 Ch 21 的 SocketCAN 实验。
- **[UDS Explained — A Simple Intro (CSS Electronics)](https://www.csselectronics.com/pages/uds-protocol-tutorial-unified-diagnostic-services)**
  - UDS 服务与会话的图解；Ch 22 的第一遍读物。

### 读完之后

- **《Real-Time Systems》** — Jane W. S. Liu（Prentice Hall）
  - 把 Ch 15 的 WCET、优先级反转、调度理论推深。
- **《Making Embedded Systems》** — Elecia White（O'Reilly）
  - 补嵌入式软件工程习惯、调试与功耗，适合转岗第一年。
- **[Linux Kernel Documentation — DMA-API / memory-barriers](https://docs.kernel.org/core-api/dma-api.html)**
  - 把 Ch 14 的 cache 一致性与 barrier 与内核实现对照。
