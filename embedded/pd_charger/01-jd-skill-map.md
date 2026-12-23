# Ch 01 — JD 技能地图：PD 充电器协议开发到底要会什么

> **目标**：把「PD 充电器协议开发」这份 JD 逐条拆成可学习、可验证、可面试的能力项；结合你的 Linux 内核 / C·C++ / 网络编程背景，找出「已经会但需要翻译」和「必须从零补」的部分，并确定 Track A / Track B 的学习顺序。

## 为什么需要这个？

很多人看到「PD 协议开发」会以为只要会读 spec、会发 `Source_Capabilities` 就能上岗。真实岗位是**协议 + 功率 + MCU 固件 + 兼容性 + 测试**的交叉体：

- 协议层：Type-C CC 检测、BMC、PD Header/PDO/RDO、GoodCRC、重试、Hard Reset、PPS/AVS、EPR。
- 功率层：AC-DC/DC-DC、buck-boost、VBUS 开关、采样、保护、热降额、电池曲线。
- 固件层：Cortex-M 启动、SysTick、ADC/PWM/DMA/中断、I2C/TCPC、RTOS/超级循环、看门狗、Bootloader/OTA。
- 兼容层：不同手机/笔记本/充电器/线缆的 quirk、传统快充回退、PPS 调压、e-marker。
- 验证层：协议分析仪、示波器、电子负载、温箱、EMI/认证、自动化回归。

如果只学其中一块，面试时很容易被一个「为什么线缆不对就上不了 5A」「为什么 27ms 内没回 Accept 就超时」「为什么 20V/5A 时结温超了」问住。所以先把 JD 拆成地图，再按地图逐章补齐。

## JD 逐条拆解

### 岗位职责

| JD 原文 | 真实含义 | 对应能力 | 本课章节 |
|---|---|---|---|
| 负责 PD 协议相关产品的方案设计与技术开发 | 能从需求选到充电器架构、MCU、PD 控制器、功率级，并写协议层代码 | 系统架构、器件选型、协议状态机、固件工程 | Ch 02、Ch 10–13、Ch 16–22、Ch 34 |
| 参与快充协议的兼容性分析与实现，完成协议交互逻辑开发 | 不止 PD，还包括 PPS、AVS、EPR、QC/AFC/SCP 等回退，以及设备 quirk | PD 消息/PDO/RDO、策略引擎、线缆 e-marker、兼容矩阵 | Ch 04–09、Ch 25、Ch 29–30、练习 D |
| 负责产品在不同设备间的通信调试与性能优化 | 手机/笔记本/平板都能稳定握手，调压不振荡、响应及时、效率与热达标 | 协议分析、示波器、故障诊断、时序/效率/热/功耗优化 | Ch 23–28 |
| 配合硬件及测试团队完成产品功能验证与问题排查 | 能和硬件/测试用同一套语言定位：是协议、功率、采样、保护还是兼容 | 原理图阅读、保护/热、认证、HIL/产测、跨团队协作 | Ch 10–15、Ch 24、Ch 28、Ch 33 |

### 任职要求

| JD 原文 | 拆出来的知识点 | 你要达到的水平 | 本课怎么练 |
|---|---|---|---|
| 具备嵌入式系统开发经验，熟悉 PD 协议及相关快充标准 | USB-C/PD 物理层、协议层、策略引擎、PPS/AVS/EPR、BC1.2/QC 等 | 能口述完整握手流程，能手算 PDO/RDO 位域，能解释超时/重试/复位 | Ch 03–09、Ch 29–30、练习 A/D |
| 掌握单片机或 MCU 开发流程，能独立完成协议层代码编写 | 启动/链接、时钟、GPIO、定时器、ADC、PWM、DMA、中断、I2C/UART、看门狗、RTOS | 能在裸机/RTOS 上写事件驱动状态机，不依赖 HAL 也能读寄存器手册 | Ch 16–22、练习 C |
| 熟悉 I2C、UART 等常用通信接口，具备良好的电路理解能力 | I2C 时序/地址/中断、UART 日志、TCPC 寄存器、原理图阅读、MOSFET/电感/电容/保护器件 | 能用逻辑分析仪/示波器抓 I2C/UART，能看懂电源树与保护电路 | Ch 13、Ch 17–18、Ch 24 |
| 具备较强的分析和解决问题能力，能够高效协同跨职能团队工作 | 故障树、日志/波形/协议 trace 联合分析、复现与验证、和硬件/测试/产品沟通 | 能把「充不上电」拆成 CC/协议/功率/保护/线缆五类，并用证据收敛 | Ch 23–26、Ch 28、Ch 34–35 |

### 从 JD 反推的知识图谱

```text
PD 充电器协议开发
├── 1. 物理连接与线缆
│   ├── USB-C 引脚、CC1/CC2、Rp/Rd/Ra、方向、VCONN
│   ├── e-marker、3A/5A、EPR 线缆
│   └── Alt Mode / VDM（PD 侧协商）
├── 2. PD 协议
│   ├── BMC、SOP/SOP'/SOP''、CRC-32、前导/EOP
│   ├── Message Header、Control/Data/Extended Message
│   ├── Fixed/PPS/AVS PDO、Fixed/PPS/AVS RDO
│   ├── GoodCRC、MessageID、重试、Soft Reset、Hard Reset
│   └── Source/Sink/DRP Policy Engine、定时器
├── 3. 快充兼容
│   ├── PPS 20mV/50mA、AVS、EPR 48V/240W
│   ├── BC1.2、QC2/3、AFC/SCP/UFCS（公开资料有限）
│   └── 设备 quirk、线缆降级、协议优先级
├── 4. 充电器功率级
│   ├── AC-DC/反激/同步整流、buck-boost、VBUS 开关
│   ├── 占空比、电感纹波、效率、损耗、热
│   ├── CC/CV、PPS 调压环路、负载瞬态
│   └── OVP/UVP/OCP/OTP/SCP、软启动、NTC
├── 5. MCU 固件
│   ├── Cortex-M 启动/链接/内存、时钟/低功耗/看门狗
│   ├── SysTick/定时器/PWM/ADC/DMA/中断
│   ├── I2C/UART、TCPC（FUSB302 类）、中断与恢复
│   ├── 协议栈分层、事件队列、静态内存
│   └── RTOS/超级循环、Bootloader/OTA/校准/产测
├── 6. 调试与验证
│   ├── 协议分析仪 trace、示波器/电子负载/温箱
│   ├── 兼容矩阵、故障诊断树、性能优化
│   └── HIL/CI、认证（USB-IF/IEC 62368-1/CE/FCC/EMC）
└── 7. 平台与职业
    ├── 厂商方案：STM32 UCPD、TPS25750、CCG、FUSB302
    ├── Linux：Type-C class/TCPM/TCPCI、power_supply、thermal
    └── 系统设计、简历项目、面试叙事
```

## 你的背景如何映射到这张图

你已经有很强的 Linux 编程、Linux 内核、C/C++、网络编程经验，对嵌入式有基本了解。这意味着你的学习曲线**不是从零开始**，而是把已有能力翻译到新域，再补少数真正陌生的部分。

| 你已有的能力 | 在 PD 充电器里对应的能力 | 需要补的差异 |
|---|---|---|
| C 指针/结构体/位操作/内存布局 | PD Header/PDO/RDO 位域、CRC-32、环形缓冲、DMA buffer | 嵌入式 `volatile`、对齐、`packed`、静态内存预算、无 malloc 约束 |
| Linux 内核驱动/中断/并发 | TCPC I2C 驱动、中断上半部/下半部、工作队列、锁 | Cortex-M NVIC 优先级、ISR 短小、裸机事件循环、看门狗 |
| 网络协议栈（TCP/IP、抓包、状态机） | PD Protocol/Policy Engine、超时/重试/消息 ID、抓包分析 | PD 是**主从半双工**、27ms 响应、GoodCRC 逐包确认、硬复位语义 |
| 内核电源管理/热/设备树 | Linux Type-C/TCPM/power_supply/thermal | Type-C Connector Class、UCSI、mux/altmode 的框架与 ABI |
| 用户态工具/脚本/测试 | Python 仿真、pytest 回归、HIL 自动化 | 硬件在环、示波器/电子负载/协议分析仪、认证流程 |
| 系统调试/perf/ftrace | 协议 trace + 波形 + 日志联合定位 | 模拟量（纹波、瞬态、温升）与数字协议的相关性分析 |

### 你已经会的（可以快速通过）

- C/C++：直接读 `pd_core.py` 与 `practice_c_firmware/pd_protocol.c`，把 Python 位域翻译成 C 结构体/宏。
- 状态机/协议：把 TCP 握手、重传、超时类比到 PD 的 `Source_Capabilities → Request → Accept → PS_RDY`，但注意 PD 的 GoodCRC 与 MessageID 规则。
- Linux 内核：Ch 31–32 的 Type-C/TCPM/power_supply 是你的差异化优势，读文档和源码会比纯 MCU 背景的人快。
- 调试方法：日志、计数器、最小复现、二分定位，这些在 PD 故障诊断里同样有效。

### 你必须补的（重点投入）

1. **USB-C 物理层与 CC 逻辑**：Rp/Rd/Ra、方向、VCONN、dead battery、e-marker。Linux 内核很少让你直接碰 CC 电平，但充电器固件天天碰。
2. **PD 协议细节**：Header 位域、PDO/RDO 编码、GoodCRC/重试、Soft/Hard Reset、定时器。网络协议经验有帮助，但 PD 的「每包 GoodCRC」和「MessageID 翻转」是新的。
3. **功率电子直觉**：buck-boost 占空比、电感纹波、效率/损耗/热、CC/CV、保护阈值。不需要会画变压器，但要能和硬件工程师讨论。
4. **MCU 裸机工程**：启动/链接脚本、SysTick、ADC/PWM/DMA、I2C TCPC、看门狗、RTOS/超级循环。QEMU 练习能帮你把概念落地。
5. **兼容性与认证**：线缆降级、PPS quirk、传统快充回退、EMC/安规。这部分靠矩阵测试和现场经验，不能只靠读 spec。

## 两条路线：Track A 与 Track B

### Track A：充电器 / MCU 固件工程师（JD 主目标，约 70%）

- **目标**：能独立负责一款 65W/100W/240W PD 充电器的协议层与 MCU 固件。
- **核心章节**：Ch 03–30、练习 A–C、Final。
- **产出**：PD 状态机、PPS/AVS/EPR、保护与热降额、兼容矩阵、QEMU 裸机 PD Source、测试报告。
- **面试抓手**：能讲清一次 20V 握手、GoodCRC 丢失恢复、线缆 3A 降级、OVP 保护与 Hard Reset 的区别。

### Track B：Linux Type-C / PD 与充电管理（差异化，约 30%）

- **目标**：能做 Linux 侧 Type-C/PD 驱动、充电策略、热管理与调试。
- **核心章节**：Ch 31–32 + Track A 地基（不理解 PD 协议，读 TCPM 只会背 API）。
- **产出**：能读懂 `typec` class、TCPM/TCPCI、`power_supply`、thermal 的数据流；能设计一个 Linux 充电策略与调试方案。
- **面试抓手**：把内核的 driver model、sysfs/debugfs、power_supply 属性与 PD 状态机连起来讲。

### 推荐顺序

```text
Ch 00–02  环境 + JD 地图 + 系统架构
   ↓
Ch 03–09  Type-C/CC → BMC/PHY → 消息层 → PDO/RDO → 策略引擎 → 线缆/AltMode → 传统快充
   ↓
练习 A    协议仿真（9 场景）
   ↓
Ch 10–15  功率拓扑 → CC/CV/PPS → 保护/热 → 原理图/PCB/EMI → 电池/多口 → 认证
   ↓
练习 B    功率与保护仿真（10 场景）
   ↓
Ch 16–22  MCU 启动 → 外设 → TCPC I2C → 协议栈 → C 实现 → RTOS/低功耗 → Bootloader/OTA
   ↓
练习 C    QEMU Cortex-M 裸机 PD Source（含 OVP/I2C 故障）
   ↓
Ch 23–28  协议分析 → 示波器/功率测量 → 互操作 → 故障诊断 → 性能 → HIL/自动化
   ↓
练习 D    兼容性矩阵与故障注入（105 行矩阵）
   ↓
Ch 29–35  多口/DRP → EPR/AVS → Linux Type-C → Linux 充电 → 厂商方案 → 系统设计 → 职业
   ↓
Final     端到端 PD 充电器（11 场景）
```

## 岗位能力自评表（面试前用）

给自己 0–3 分（0 不会、1 听过、2 能讲清、3 能独立做），每学完一个 Part 回来更新：

| 能力项 | 0 | 1 | 2 | 3 | 证据 |
|---|---|---|---|---|---|
| 讲清 USB-C CC 检测与 Rp/Rd/Ra |  |  |  |  | Ch 03 输出 |
| 手算 Fixed/PPS/AVS PDO/RDO 位域 |  |  |  |  | Ch 06 输出 |
| 解释 GoodCRC/重试/Hard Reset |  |  |  |  | Ch 05/07 输出 |
| 画 Source/Sink 策略引擎状态机 |  |  |  |  | Ch 07 输出 |
| 解释 e-marker/5A/EPR 线缆限制 |  |  |  |  | Ch 08 + 练习 D |
| 算 buck-boost 占空比/纹波/损耗/结温 |  |  |  |  | Ch 10–12 输出 |
| 设计 OVP/UVP/OCP/OTP/SCP 保护 |  |  |  |  | 练习 B |
| 写 Cortex-M 启动与裸机事件循环 |  |  |  |  | 练习 C |
| 读懂 TCPC I2C 寄存器与中断 |  |  |  |  | Ch 18 |
| 用协议 trace + 波形定位故障 |  |  |  |  | Ch 23–26 |
| 设计兼容矩阵与 HIL 回归 |  |  |  |  | 练习 D + Ch 28 |
| 讲 Linux Type-C/TCPM/power_supply |  |  |  |  | Ch 31–32 |

## 常见面试问题（本课会逐个回答）

1. **「PD 一次完整握手有哪些消息？分别谁发？」**
   - 答：Source 发 `Source_Capabilities` → Sink 发 `Request` → Source 回 `Accept` → Source 调压后发 `PS_RDY`；每条消息收到后都要回 `GoodCRC`。详见 Ch 05–07。
2. **「GoodCRC 丢了会怎样？」**
   - 答：发送方在 `tSenderResponse` 内没收到 GoodCRC 会重试；超过重试次数触发 Hard Reset（或按规范进入错误恢复）。本课 `pd_core.py` 演示了丢 1 次恢复、连续丢 3 次 Hard Reset。
3. **「为什么 5A 线缆需要 e-marker？」**
   - 答：超过 3A 的电流需要线缆明确标识 5A/EPR 能力；没有 e-marker 或能力不匹配时，Source 必须按 3A 降级，不能只看 PDO。详见 Ch 08、Ch 30。
4. **「PPS 和 Fixed 的 RDO 有什么不同？」**
   - 答：Fixed RDO 选 PDO 索引 + 电流；PPS RDO 选 PDO 索引 + 20mV 步进电压 + 50mA 步进电流；AVS RDO 用 25mV 步进。详见 Ch 06。
5. **「20V/5A 时怎么保证不烧？」**
   - 答：功率级效率/损耗/结温预算 + 采样与保护（OVP/OCP/OTP/SCP）+ 软启动 + 热降额 + 线缆/PDO 限制 + 硬件比较器与软件确认。详见 Ch 10–12、Ch 27。
6. **「I2C 读 TCPC 失败怎么排查？」**
   - 答：先看供电/复位/地址/上拉，再看 ACK/NACK、时钟拉伸、中断、寄存器状态；固件要有超时与恢复，必要时进入安全态。详见 Ch 18、Ch 26。
7. **「怎么证明你的充电器兼容性好？」**
   - 答：设备×线缆×充电器矩阵、关键设备真机、协议 trace、PPS 调压/瞬态/保护/热测试、回归自动化与问题库。详见 Ch 25、Ch 28、练习 D。

## JD 背后的面试流程与考察点

同样的 JD，不同公司的面试流程略有差异，但考察逻辑高度一致。把流程拆开看，你会知道每一章该在什么阶段用上：

| 阶段 | 面试官在看什么 | 对应的课程证据 | 准备方式 |
|---|---|---|---|
| 简历筛选 | 关键词是否匹配：USB PD、Type-C、MCU、I2C、开关电源、C | 练习 C 的 QEMU 输出、Final 的 11 场景 | 简历项目栏写「实现 PD 3.1 Source 策略引擎，支持 PPS/AVS，QEMU Cortex-M3 回归」 |
| 电话/视频初筛 | 你是否真的做过协议，而不是只会背概念 | Ch 05–07 的消息流、Ch 18 的 TCPC 寄存器 | 准备 3 分钟项目自述：问题→方案→数据→结果 |
| 技术面一（协议） | PDO/RDO 位域、GoodCRC 重试、状态机迁移、定时器 | `pd_core.py`、`06`/`07` 章 | 能手推 65W 的 5 个 PDO 与一个 RDO 位域 |
| 技术面二（硬件/功率） | 拓扑、效率、热降额、保护、EMI 常识 | Ch 10–13、`charger_power.py` | 能解释 20V/5A 的损耗与 1847mA 降额来源 |
| 技术面三（嵌入式） | 启动流程、中断、I2C 时序、看门狗、低功耗 | Ch 16–18、Ch 21、练习 C | 能讲 `Reset_Handler` 到 `main` 发生了什么 |
| 项目深挖 | 你遇到的最难 bug、怎么定位、怎么验证 | Ch 23、Ch 26、Ch 28 | 用 STAR + trace 截图/日志讲一次 GoodCRC 丢失排查 |
| 手撕/白板 | C 位操作、环形缓冲、状态机、CRC | `pd_protocol_host.c`、Ch 20 | 现场写 `get_bits`/`set_bits` 与 CRC 表驱动 |
| 反问环节 | 你是否理解岗位边界与产品形态 | Ch 34、Ch 35 | 问团队产品是充电器、车充、Hub 还是笔记本主板 |

一个常见误区是只准备「协议」。

JD 第 3、4 条明确要求「通信调试与性能优化」「配合硬件及测试团队」。面试官往往用一道开放题检查跨职能能力，例如：「客户说某笔记本插上只能 45W，你怎么查？」——正确回答不是直接改代码，而是先分线缆、PDO、e-marker、热降额、BOM 五条线定位，再决定改固件还是改硬件。

## 跨职能协作场景对照

| 场景 | 你（固件）负责 | 硬件工程师负责 | 测试/认证负责 | 你要交付的证据 |
|---|---|---|---|---|
| 新 PDO 配置上线 | 改 PDO 表、校验位域、跑状态机 | 确认功率级能覆盖电压/电流 | 兼容矩阵回归 | diff + 回归报告 |
| 某手机不握手 | 抓 trace、查 GoodCRC/Request | 测 CC 波形、VBUS 纹波 | 复现设备与线缆组合 | 协议 trace + 结论 |
| 温升降额误触发 | 调 NTC 采样与滤波、降额曲线 | 核对 NTC 位置与热阻 | 高温箱复测 | 温度-电流曲线 |
| 认证 EMI 不过 | 调 PWM 频率/展频、软启动 | 改吸收电路、布局 | 送实验室 | 改前/改后波形 |
| 量产校准 | 写校准流程与存储校验 | 提供基准源与夹具 | 产线抽检 | 校准日志与良率 |

这些场景的共同点是：**固件不能单独闭环，必须用可复现的数据和硬件/测试对齐**。本课在 Ch 26–28 把「抓 trace → 定位 → 回归」串成一条线，建议你在练习 D 里亲自写一次问题记录。

## 把 JD 关键词翻译成简历与作品集语言

| JD 原词 | 不建议的写法 | 更好的写法 |
|---|---|---|
| 熟悉 PD 协议 | 「了解 USB PD」 | 「实现 PD 3.1 Source 策略引擎，覆盖 Source_Capabilities/Request/PS_RDY 与 GoodCRC 重试」 |
| 熟悉快充兼容性 | 「做过兼容性测试」 | 「构建 105 组设备×线缆×充电器矩阵，定位 15 组 5A 线缆降级」 |
| 掌握 MCU 开发 | 「会 STM32」 | 「在 Cortex-M3 上完成向量表、启动、I2C TCPC 驱动与看门狗，QEMU 回归通过」 |
| 熟悉 I2C/UART | 「用过 I2C」 | 「实现 TCPC I2C 读写、NACK 重试与 2000µs 超时恢复」 |
| 跨职能协作 | 「沟通能力强」 | 「用协议 trace 与硬件/测试共同定位 GoodCRC 丢失，形成可复现问题单」 |

写简历时，每一条都尽量带上**可验证的数字或产物**：PDO 数量、功率、矩阵行数、测试通过数、QEMU 场景数。没有真机时不要写「真机验证」，写「仿真 + QEMU 验证，真机验证计划见 Ch 28」更可信。

## 8 周学习计划（按你的背景定制）

你有 Linux/C/C++/网络背景，不需要从「什么是单片机」开始。建议 8 周、每周 8–10 小时：

| 周 | 内容 | 交付物 | 检查点 |
|---|---|---|---|
| 第 1 周 | Ch 00–04 + 练习 A 前半 | 跑通环境、BMC/CRC、CC 检测 | 能解释 Rp/Rd/Ra 与 1688mV 分压 |
| 第 2 周 | Ch 05–09 + 练习 A | PD 消息/PDO/RDO/状态机完整运行 | 能口述 65W 握手 + GoodCRC 重试 |
| 第 3 周 | Ch 10–13 + 练习 B 前半 | 功率拓扑、CC/CV、保护/热 | 能算 65W 效率/损耗/结温 |
| 第 4 周 | Ch 14–15 + 练习 B | 多口、认证、完整 pytest | 能解释 49W/16W 与 1847mA 降额 |
| 第 5 周 | Ch 16–18 + 练习 C 前半 | Cortex-M 启动、外设、TCPC | 能在 QEMU 看到 `[BOOT]`/`[POST]` |
| 第 6 周 | Ch 19–22 + 练习 C | 协议栈、C 实现、RTOS、OTA | 能解释 dual-bank 回滚与 C 位域 |
| 第 7 周 | Ch 23–28 + 练习 D | trace、示波器、兼容矩阵、HIL | 能用 trace 定位 GoodCRC 缺失 |
| 第 8 周 | Ch 29–35 + Final | 多口/EPR/Linux/系统设计/简历 | 能讲 11 场景 + 一份 STAR |

如果你只有 4 周：合并第 3–4 周、第 7–8 周，优先完成 Ch 03–12、Ch 16–18、练习 A/B/C 与 Final；Linux 章节（Ch 31–32）可留到面试前突击。

如果你目标是 Linux Type-C 岗：把第 5–6 周替换为 Ch 31–32 的精读 + 内核源码阅读，但协议地基（Ch 03–08）不能跳。

## 学习节奏与卡点处理

按上面的 8 周计划推进时，最常见的卡点不是「看不懂」，而是「停在原地反复读」。建议用下面的规则约束自己：

1. **每章先跑再读**：脚本输出是锚点。看不懂某个数字时，先在代码里搜它，再回文档看解释。
2. **允许「暂时不懂」但必须记录**：建一个 `pd-questions.md`，把卡住的问题写成「哪章、哪个数、我猜为什么、如何验证」。很多问题学到后面会自然解开。
3. **每章结束做一次费曼复述**：合上文档，用 3 句话讲清「这一章解决什么问题、关键机制是什么、边界在哪」。讲不出就回到 ASCII 图。
4. **每两周做一次交叉验证**：把前面章节的公式用后面章节的脚本重新算一遍，例如用 Ch 12 的热模型验证练习 B 的 1847mA。
5. **不要为了追进度跳过练习**：练习 A–D 是把章节串起来的唯一环节。只读不做，面试时会在「你怎么验证的」上露馅。

如果你只有周末时间，把每周拆成「周六读 2 章 + 跑脚本、周日做练习 + 写复述」。不要在一次连续 4 小时的阅读里塞进 5 章——PD 的位域和时序需要间隔重复。

遇到工具链或环境问题时，先回到 Ch 00 的排障表；遇到概念问题时，优先查 USB-IF 规范对应章节和本课「延伸阅读」，不要一开始就依赖论坛二手结论。

## 一句话记住这张地图

**协议决定「怎么谈」，功率决定「谈成后怎么安全地给」，MCU 决定「在芯片上怎么跑起来」，兼容与测试决定「能不能卖给真实用户」。** 四层缺一层，产品就停在 demo 阶段。

## 动手练习

1. 把上面的 JD 表格改写成你自己的「能力差距表」：每项写「我现在的水平 / 目标 / 证据」。
2. 选 3 个你熟悉的 Linux 内核概念（如 `workqueue`、`power_supply`、`device tree`），写出它们在 PD 充电器里的对应物。
3. 用 `practice_d_compat.py` 跑一遍矩阵，找出一台设备为什么被线缆限制到 3A，并用一句话解释给「非嵌入式」的同事听。

## 本章重点整理

- JD 的核心不是单点协议，而是「协议 + 功率 + MCU + 兼容 + 测试」的闭环。
- 你的 Linux/C/C++/网络背景能快速迁移到协议状态机、内核 Type-C、驱动与调试；真正要补的是 CC 物理层、PD 位域/时序、功率电子直觉和裸机工程。
- Track A（充电器/MCU 固件）覆盖 JD 主目标，Track B（Linux Type-C/PD）是你的差异化加分项。
- 每学完一个 Part，用能力自评表和面试题检查自己是否能「讲清 + 跑出证据」。

## 自我检核

- [ ] 不看书写出 PD 一次完整握手的 5 类消息与方向
- [ ] 能说出「协议/功率/MCU/兼容/测试」各自对应 JD 哪一条
- [ ] 能区分 Track A 与 Track B 的目标岗位与共同地基
- [ ] 能把你已有的 Linux 内核经验映射到至少 3 个 PD 充电器能力项

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：Chapter 2/3/4 的协议层与策略引擎、Chapter 6 的 PDO/RDO、Appendix 的定时器表。
  - **为什么读**：JD 里「熟悉 PD 协议」的最终定义；本课 Ch 04–07 是它的可运行简化模型。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/document-library/usb-type-c-cable-connector-specification-revision-21)** — USB-IF
  - **读哪里**：CC 引脚、Rp/Rd/Ra、VCONN、e-marker、Alt Mode。
  - **为什么读**：解释「为什么线不对就谈不成」，是兼容性问题的根。
- **[Linux Kernel Type-C and Power Supply Documentation](https://docs.kernel.org/driver-api/usb/typec.html)** — Linux 内核文档
  - **读哪里**：Type-C class、TCPM、TCPCI、mux/altmode；对应 Track B。
  - **为什么读**：把你已有的内核经验接到 PD 生态，形成差异化。
- **[Chromium EC USB PD Source](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC
  - **读哪里**：PD 消息类型、定时器、RDO/PDO 宏、状态机枚举。
  - **为什么读**：真实开源充电器固件的协议层参考，可与 Linux `pd.h` 对照。
- **《Making Embedded Systems》** — Elecia White（O'Reilly，2nd ed. 2023）
  - **读哪里**：嵌入式开发流程、调试、功耗与工程习惯。
  - **为什么读**：补齐从 Linux 应用/内核到 MCU 项目的心智模型。

> 下一章先建立整机视角：从墙插到 USB-C 口，PD 充电器由哪些模块组成，协议层在系统里的位置在哪里。

→ [Ch 02 USB-C 与 PD 充电器系统架构](./02-type-c-pd-architecture.md)
