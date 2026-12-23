# PD 充电器协议开发：从 USB-C/PD 协议到功率级、MCU 固件与 Linux Type-C

> 给有 Linux 内核 / 驱动 / 网络 / C·C++ 底子、想转岗 PD 充电器协议开发的工程师。

这门课不要求先买开发板。我们用 **Python 仿真 PD 协议/功率级/兼容矩阵、host C 验证位域与内存预算、arm-none-eabi + QEMU Cortex-M 跑裸机 PD Source 固件**，把一款 65W/100W/240W USB-C PD 充电器从 CC 引脚到 VBUS 合同完整搭一遍。覆盖两条就业方向：**A. 充电器 / MCU 固件（JD 主目标）**；**B. Linux Type-C / PD 与充电管理（你的差异化优势）**。

全课 **36 章 + 4 个练习 + 1 个 Final Project + 本 README，共 42 篇**；可运行脚本放在 [`code/`](./code/)。

> **证据约定**：`实测` = 在本机（Linux x86_64、Python 3.14.4 + NumPy 2.5.5、gcc 15、arm-none-eabi-gcc 14.2.1、qemu-system-arm 10.2.1）真实跑出的输出；`源码依据` = 对照 USB PD/Type-C 规范、Linux `include/linux/usb/pd.h`、Chromium EC `include/usb_pd.h` 等；`guided` = 需要示波器/电子负载/协议分析仪/温箱/厂商 SDK 或认证实验室，只给步骤与预期，不伪造输出。

## 为什么学这个？

JD 要的是完整闭环（方案/兼容/调试/性能/协作），只背 spec 会在「线缆 3A 降级」「GoodCRC 超时」「20V/5A 热降额」上卡住；你的 Linux 协议栈、并发与 power_supply/thermal 经验可直接迁移到 Policy Engine 与 Type-C/TCPM，需补 CC 物理层、功率电子直觉和裸机工程。Ch 00–30 是共同地基，Ch 31–32 接 Linux 内核，Ch 34–35 收束到系统设计、面试与作品集。

## 先修知识

| 领域 | 需要到什么程度 | 不要求 |
|---|---|---|
| C / C++ | 指针、结构体、位运算、volatile、链接过程 | MISRA-C 经验 |
| Linux | 编译、gdb、脚本、内核驱动/子系统基本概念 | 做过 Type-C/电源驱动 |
| 网络/协议 | 握手、超时、重试、抓包分析 | 做过 USB PD 协议栈 |
| 嵌入式/电路 | 寄存器、中断、RTOS 概念；欧姆定律、MOSFET/电感基础 | 量产经验、变压器设计 |

## 课程地图

### Part 0 — 岗位全景与仿真实验室（Ch 00–02）

- [Ch 00 环境搭建：Python、host C、Cortex-M/QEMU 与虚拟 PD 实验室](./00-environment-setup.md)：工具链、证据约定、三层实验结构
- [Ch 01 JD 技能地图与学习路线](./01-jd-skill-map.md)：JD 逐条拆解、你的背景映射、Track A/B 路线与能力自评
- [Ch 02 USB-C 与 PD 充电器系统架构](./02-type-c-pd-architecture.md)：墙插→AC-DC→DC-DC→VBUS→USB-C 的功率链与协议链

### Part 1 — USB-C 与 PD 协议核心（Ch 03–09）

- [Ch 03 Type-C 连接器、CC 检测与角色协商](./03-type-c-connector-cc.md)：CC1/CC2、Rp/Rd/Ra、方向、VCONN、dead battery、DRP
- [Ch 04 PD 物理层：BMC、SOP 与 CRC-32](./04-pd-phy-bmc.md)：BMC 编解码、SOP/SOP'/SOP''、前导/EOP、CRC、帧时长
- [Ch 05 PD 消息层：Header、MessageID、GoodCRC 与重试](./05-pd-message-layer.md)：Header 位域、Control/Data/Extended、GoodCRC、重试、Soft/Hard Reset、定时器
- [Ch 06 PDO/RDO 与供电规则：Fixed、PPS、AVS](./06-pdo-rdo-power-rules.md)：位域编码、65W/240W PDO 表、RDO 合法性、步进约束
- [Ch 07 策略引擎与状态机：Source/Sink/DRP 协商](./07-policy-engine-state-machine.md)：Attach→Capabilities→Request→Accept→PS_RDY、Reject、重试、复位
- [Ch 08 线缆 e-marker、VDM 与 Alt Mode](./08-cable-emarker-altmode.md)：SOP'、Discover Identity/SVID/Mode、5A/EPR 线缆要求
- [Ch 09 传统快充与多协议共存](./09-legacy-fast-charge.md)：BC1.2、QC2/3、AFC/SCP/UFCS 的优先级与回退边界
- [练习 A：PD 协议与故障注入仿真](./practice-a-pd-sim.md)：9 场景、11 项 pytest、GoodCRC/线缆/EPR 故障注入

### Part 2 — 充电器功率级与硬件基础（Ch 10–15）

- [Ch 10 充电器系统拓扑与损耗预算](./10-charger-system-topology.md)：反激/同步整流/buck-boost、占空比、效率链、VBUS 开关
- [Ch 11 CC/CV、PPS/AVS 调压环路与精度](./11-cv-loop-pps-avs.md)：CC/CV、20mV/100mV 步进、PWM/ADC 分辨率、负载瞬态
- [Ch 12 采样、保护与热管理](./12-protection-thermal.md)：ADC/NTC、OVP/UVP/OCP/OTP/SCP、去抖、软启动、热降额
- [Ch 13 原理图、PCB、器件选型与 EMI](./13-schematic-pcb-emi.md)：TVS/ESD、MOSFET、地平面、EMI 检查表
- [Ch 14 电池充电与多口功率分配](./14-battery-multiport.md)：1S/2S CC/CV、65W/100W 多口、热折返、降级
- [Ch 15 认证、安规与 EMC](./15-certification-safety.md)：USB-IF、IEC 62368-1、CE/FCC/EMC 清单与测试矩阵
- [练习 B：充电器功率、保护与多口仿真](./practice-b-charger-sim.md)：10 场景、7 项 pytest、热降额二分与保护锁存

### Part 3 — MCU 固件与协议栈实现（Ch 16–22）

- [Ch 16 Cortex-M 启动与 MCU 平台](./16-mcu-boot-platform.md)：向量表、链接脚本、.data/.bss、栈/堆、看门狗、MCU 选型
- [Ch 17 外设：定时器、PWM、ADC、DMA 与中断](./17-peripherals-timer-adc-i2c.md)：SysTick、PWM 分辨率、ADC 采样、环形缓冲、NVIC
- [Ch 18 TCPC 与 I2C](./18-tcpc-i2c.md)：寄存器模型、FUSB302 风格、CC 状态、FIFO、中断与错误恢复
- [Ch 19 PD 协议栈架构](./19-pd-stack-architecture.md)：PHY/Protocol/Policy/DPM、事件队列、静态内存、单线程事件循环
- [Ch 20 协议层 C 实现](./20-protocol-c-impl.md)：Header/PDO/RDO/CRC-32 位操作、GoodCRC/重试、与 Python 对照
- [Ch 21 RTOS、并发与低功耗](./21-rtos-lowpower.md)：superloop vs RTOS、优先级反转、队列、看门狗、sleep/wake、栈
- [Ch 22 Bootloader、OTA 与校准](./22-bootloader-ota-calibration.md)：双 Bank、trial boot、CRC/签名、回滚、校准参数、产测
- [练习 C：QEMU Cortex-M 裸机 PD Source](./practice-c-cortex-m-pd-source.md)：裸机启动/PD 握手/PPS/OVP/I2C 故障安全态

### Part 4 — 调试、兼容性、性能与自动化（Ch 23–28）

- [Ch 23 协议分析仪与 CC trace 解析](./23-protocol-analyzer-trace.md)：消息流、CRC 实算、GoodCRC 缺失、tSenderResponse 超时、重试统计
- [Ch 24 示波器、功率与纹波测量](./24-scope-power-measure.md)：差分探头、纹波、瞬态、效率、PF/THD、BMC 位时间、带宽
- [Ch 25 互操作与兼容性矩阵](./25-interop-compat.md)：设备/线缆/充电器组合、quirk、线缆限制、modeled evidence 边界
- [Ch 26 故障诊断与调试](./26-fault-debug.md)：无输出、重启、握手失败、调压振荡、误过流、热保护、CC 短路/浮空
- [Ch 27 性能优化](./27-performance-optimization.md)：握手时延、效率、待机、热、PWM 精度、BOM 取舍
- [Ch 28 自动化 HIL 与 CI](./28-automation-hil.md)：PSU/电子负载/协议分析仪抽象、故障注入、回归矩阵、通过判据
- [练习 D：兼容性矩阵与故障注入](./practice-d-compat-test.md)：105 行矩阵、PPS quirk、线缆 3A/5A/EPR、GoodCRC 重试

### Part 5 — 进阶系统、Linux 与职业（Ch 29–35）

- [Ch 29 多口、DRP 与共享功率级](./29-multiport-drp.md)：功率重协商、角色切换、Try.SRC、热折返、OTP
- [Ch 30 EPR 与 AVS](./30-epr-avs.md)：48V/240W、EPR/SPR AVS、e-marker 门槛、Enter_EPR/KeepAlive、降级与安全
- [Ch 31 Linux Type-C 与 PD](./31-linux-typec-pd.md)：typec class、TCPM、TCPCI、FUSB302/UCSI、mux/altmode
- [Ch 32 Linux 充电与电源管理](./32-linux-charger-power.md)：power_supply、charger IC、fuel gauge、thermal、DT/ACPI
- [Ch 33 厂商方案与芯片选型](./33-vendor-sdk.md)：STM32 UCPD、TPS25750、Infineon CCG、FUSB302/TCPC、国产协议芯片
- [Ch 34 系统设计与面试](./34-system-design-interview.md)：65W 双口方案评审、状态机、测试矩阵、量产与面试题
- [Ch 35 职业路线与项目作品集](./35-career-portfolio.md)：Track A/B、STAR、debug story、兼容性报告、30/60/90 天计划
- [Final Project：端到端 PD 充电器仿真](./final-project-pd-charger.md)：11 场景整合，从协议握手到热/保护/多口/传统快充

## 学习方式建议

1. **先跑再读**：每章先运行 `code/NN_*.py`，看到真实输出再回读机制。
2. **按 JD 反查**：Ch 01 的表格就是面试清单，每学完一个 Part 回来更新能力自评。
3. **故意弄坏**：把 CRC 改错、把 GoodCRC 丢掉、把线缆改成非 e-marker、把热阻调到 18°C/W，观察系统如何失败与恢复。
4. **两条线都保留，证据要守纪律**：Track A 的协议/功率/MCU 是地基，Track B 是差异化；`实测` 必须真跑，`guided` 必须明说，不伪造仪器/厂商 SDK 结果。

## 核心资料（每章末尾另有精选延伸阅读）

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF：PD 位域、状态机、PDO/RDO、EPR/AVS、定时器最终权威。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/document-library/usb-type-c-cable-connector-specification-revision-21)** — USB-IF：CC 引脚、Rp/Rd/Ra、VCONN、e-marker、Alt Mode。
- **[Linux PD 头文件](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/usb/pd.h)**、**[Type-C](https://docs.kernel.org/driver-api/usb/typec.html)** 与 **[Power Supply](https://docs.kernel.org/power/power_supply_class.html)** 文档 — Track B 入口；**[Chromium EC USB PD](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** 为开源固件参考。
- **书籍与合规**：《Fundamentals of Power Electronics》补功率电子，《Making Embedded Systems》补裸机工程；**[USB-IF Compliance](https://www.usb.org/compliance)** 为 Ch 15 延伸。

> 学完本课你应能：解释 USB-C/PD 从 CC 到合同的完整链路；手算 PDO/RDO 与功率/热预算；写一个 QEMU Cortex-M 裸机 PD Source；设计保护、兼容矩阵与 HIL 回归；并能在面试中把 Linux Type-C 与充电器固件讲成一条完整故事。
