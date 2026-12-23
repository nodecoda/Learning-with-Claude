# Ch 02 — USB-C 与 PD 充电器系统架构：从墙插到 VBUS 的完整数据流

> **目标**：建立整机心智模型：一个 USB-C PD 充电器由哪些模块组成、协议层和功率级如何互相约束、Source/Sink/DRP 的角色如何切换，以及为什么「协议握手成功」不等于「产品可用」。

## 为什么需要这个？

如果你只盯着 `Source_Capabilities` 这一条消息，会把它当成一个孤立的协议；但真实产品里，这条消息是**系统能力的声明**：

- 它能给出 20V/5A，前提是前级 AC-DC 和 DC-DC 能输出 100W，电感/开关管/同步整流能承受，散热能压住；
- 它敢声明 5A，前提是线缆 e-marker 支持 5A，VBUS 开关和路径能过 5A；
- 它在 20V 时会限制电流，前提是采样/保护/热降额能及时动作；
- 它能在 27ms 内回 `Accept`，前提是 MCU 固件没有被别的任务阻塞，I2C 读 TCPC 没有超时。

所以先建立系统架构，再进入协议细节。后面每学一个模块，你都能把它挂到这张图上。

## 一个 65W 单口 PD 充电器的物理链路

```text
墙插 AC 85–264V
   │
   ├─ EMI 滤波 + 整流桥 + PFC（视功率与方案）
   │
   ├─ 隔离 AC-DC（反激 / LLC / ACF 等）
   │      ├─ 变压器：隔离 + 变压
   │      ├─ 同步整流（SR）控制器 + MOSFET：降低副边损耗
   │      └─ 光耦/反馈或原副边数字通信
   │
   ├─ DC bus（例如 24V/27V/36V，取决于拓扑）
   │
   ├─ DC-DC buck-boost（4.5–21V 或 5–48V 可编程输出）
   │      ├─ 电感、开关管、驱动
   │      ├─ 电流/电压采样
   │      └─ 反馈/补偿网络（电压环 + 电流环）
   │
   ├─ VBUS 开关 / 负载开关 / 保护
   │      ├─ 背靠背 MOSFET（防倒灌、双向阻断）
   │      ├─ TVS/ESD、过流/过压保护
   │      └─ 电流采样电阻 + 比较器/ADC
   │
   ├─ USB-C 母座
   │      ├─ VBUS / GND
   │      ├─ CC1 / CC2（PD 通信 + 角色检测）
   │      ├─ D+ / D-（USB 2.0 / 传统快充）
   │      └─ TX/RX（USB3/Alt Mode，PD 侧只做协商）
   │
   └─ PD 控制器 / MCU
          ├─ CC 模拟前端（BMC 收发、Rp/Rd/Ra、VCONN）
          ├─ PD Protocol + Policy Engine
          ├─ ADC/PWM/比较器（电压/电流/温度）
          ├─ I2C/UART（TCPC、显示、调试）
          └─ 安全/看门狗/保护
```

注意这张图里有两个「大脑」：

1. **PD 协议控制器**：可能集成在 MCU 里（如 STM32 UCPD、国产协议芯片），也可能是独立 TCPC（如 FUSB302）由 MCU 通过 I2C 控制。
2. **功率级控制器**：可能是模拟/数字 LLC 控制器、DC-DC 控制器，或由 MCU 输出 PWM/ DAC 控制。

两者必须通过「目标电压/电流」和「保护状态」协同，否则就会出现协议说 20V、功率级还在 5V，或者功率级已经过流、协议还在发 `Accept` 的灾难。

## 协议层在系统中的位置

```text
┌───────────────────────────────────────────────────────────┐
│                        Application                        │
│  充电策略、热管理、多口分配、LED/显示、产测、OTA、故障记录     │
├───────────────────────────────────────────────────────────┤
│                    Policy Engine / DPM                    │
│  状态机：Attach → Source_Cap → Request → Accept → PS_RDY    │
│  定时器、重试、Soft/Hard Reset、PPS/AVS/EPR、角色切换        │
├───────────────────────────────────────────────────────────┤
│                      Protocol Layer                       │
│  Header/PDO/RDO 编解码、MessageID、GoodCRC、重试、分包      │
├───────────────────────────────────────────────────────────┤
│                     Physical Layer                        │
│  BMC 编解码、SOP/SOP'/SOP''、CRC-32、CC 模拟前端、e-marker   │
├───────────────────────────────────────────────────────────┤
│                  Hardware / TCPC Interface                │
│  CC 引脚、VBUS 开关、ADC、PWM、比较器、I2C/UART、GPIO       │
└───────────────────────────────────────────────────────────┘
```

- **Physical Layer**：把 bit 变成 CC 线上的 BMC 波形，识别 SOP/SOP'/SOP''，校验 CRC-32。
- **Protocol Layer**：把 bit 流组装成 PD Message，检查 MessageID、回 GoodCRC、处理重试与分包。
- **Policy Engine**：决定「现在该发什么消息」，维护 Source/Sink 状态机、定时器、合同。
- **DPM（Device Policy Manager）**：更高层的策略：多口怎么分功率、热了怎么降、电池怎么充、设备 quirk 怎么处理。

Linux 内核里的 `typec` / TCPM / TCPCI 也是类似分层，只是把 Physical/Protocol 放进 TCPC 硬件或驱动，把 Policy Engine 放在 TCPM，把策略放在用户态/charging framework。

## Source、Sink、DRP：谁给谁供电

USB-C 端口有三种角色：

| 角色 | 含义 | CC 上的行为 | 典型产品 |
|---|---|---|---|
| Source | 供电方（DFP） | 在 CC 上呈现 Rp，向 Sink 发 `Source_Capabilities` | 充电器、移动电源输出口、笔记本供电口 |
| Sink | 受电方（UFP） | 在 CC 上呈现 Rd，向 Source 发 `Request` | 手机、笔记本、耳机、灯 |
| DRP | 双角色（可切换） | 在 Rp/Rd 间切换，按连接结果决定角色 | 移动电源、笔记本 USB-C、扩展坞 |

一个常见误解是「Source 一定是 DFP、Sink 一定是 UFP」。在 PD 里，**Power Role（供电/受电）和 Data Role（DFP/UFP）可以独立交换**（PR_Swap / DR_Swap）。所以：

- 笔记本通过 USB-C 给手机充电：Power Role=Source，Data Role 可能是 DFP 或 UFP。
- 充电器插手机：Power Role=Source，Data Role 通常 DFP（用于 USB 2.0 数据）。
- 两个 DRP 对接：先按 CC 电阻分压决定初始角色，再通过 PR_Swap 调整。

## 一次 20V/3.25A 合同建立的端到端流程

```text
[物理连接]
  1. 插入 USB-C，CC 上 Rp/Rd 分压 → Source 检测 attach，方向（CC1/CC2）确定
  2. Source 打开 vSafe5V（默认 5V），Sink 上电；若 Sink 无电池（dead battery），先靠 5V 启动
  3. 等待 tCCDebounce（约 100ms）确认连接稳定

[PD 协商]
  4. Source 发 Source_Capabilities（例如 5V/3A, 9V/3A, 15V/3A, 20V/3.25A, PPS）
  5. Sink 回 GoodCRC；Source 收到后确认消息送达
  6. Sink 发 Request（选 PDO #4，20V，3.25A），带 RDO
  7. Source 检查 PDO 是否存在、电流是否超限、线缆是否支持 → 发 Accept
  8. Source 调整 DC-DC 到 20V（tPSTransition 内完成），确认 VBUS 到位
  9. Source 发 PS_RDY
 10. Sink 回 GoodCRC；合同生效，Sink 开始按 20V/3.25A 取电

[持续运行]
 11. 采样 VBUS/IBUS/温度，执行 OVP/OCP/OTP/SCP 保护与热降额
 12. 若 Sink 要 PPS 调压，发新的 Request，走 Accept → 调压 → PS_RDY
 13. 异常：GoodCRC 丢失→重试；多次失败→Hard Reset；拔出→detach→VBUS 关闭
```

这里每一步都有定时器和错误分支，后面 Ch 05–07 会逐个拆开。现在只要记住：**协议是一条有严格时间约束的请求-确认流水线，功率级是它的执行器，保护是它的安全边界。**

## 65W 充电器的功率与热预算（教学模型）

我们用 `charger_power.py` 的 `PowerStage` 做一次预算。它把前级 DC bus 设为 24V，效率 0.93，热阻 8°C/W，环境 25°C：

```python
from charger_power import PowerStage
ps = PowerStage(vin_mv=24000)
print(ps.operate(20000, 3250))
```

实测输出（Python 3.14.4）：

```text
{'mode': 'buck', 'duty': 0.8333, 'ripple_ma': 1111.1, 'p_out_w': 65.0, 'p_in_w': 69.89, 'p_loss_w': 4.89, 'eff': 0.93, 'tj_c': 64.1, 'derate': 1.0, 'ripple_mv': 30.0}
```

解释每个数字：

- `mode=buck`：24V bus 降到 20V，工作在 buck。
- `duty=0.8333`：理想 CCM 占空比 `Vout/Vin = 20/24`。
- `ripple_ma=1111.1`：在 10µH、300kHz 下的理想电感纹波（后面 Ch 10 推导公式）。
- `p_out_w=65.0`：20V × 3.25A。
- `p_in_w=69.89`：考虑 93% 效率后的输入功率。
- `p_loss_w=4.89`：损耗，变成热。
- `tj_c=64.1`：25°C + 4.89W × 8°C/W；还没到降额阈值 95°C。
- `derate=1.0`：当前不需要降额。

如果环境 45°C、热阻 18°C/W、输出 20V/5A（100W），模型会给出明显更高的结温和降额。这说明：**PDO 表不是随便写的，它必须由功率级和热设计反推。**

## 「协议—功率—固件—测试」四层如何协作

| 层 | 输入 | 输出 | 失败表现 |
|---|---|---|---|
| 协议层 | CC 事件、Header/PDO/RDO | 合同（V/I）、状态机事件 | 不握手、Reject、超时、Hard Reset |
| 功率层 | 目标 V/I、前级 bus、负载 | 实际 VBUS/IBUS、损耗、温升 | 调压慢、纹波大、过冲、效率低 |
| 固件层 | 中断、定时器、I2C/ADC 采样 | 控制 PWM、发消息、保护动作 | 响应超时、看门狗复位、I2C 卡死 |
| 测试层 | 设备/线缆/仪器/故障注入 | 兼容矩阵、波形、trace、报告 | 漏测、误判、量产一致性差 |

一个真实故障往往是跨层的：例如「某手机 PPS 充电到 80% 后反复掉回 5V」。可能是：

- 协议层：手机发新 Request，固件没在 27ms 内回 Accept；
- 功率层：电流环振荡触发 OCP；
- 固件层：I2C 读 TCPC 超时导致状态机卡住；
- 兼容层：该手机 PPS 只接受特定电压/电流范围，需要 quirk。

所以后面每章都会问三个问题：**这个模块在系统中的位置？它和谁交互？它失败时上层看到什么现象？**

## 命名与术语速查

| 术语 | 含义 | 容易混淆的点 |
|---|---|---|
| DFP / UFP | Downstream/Upstream Facing Port（数据角色） | 与 Source/Sink 不同，可独立交换 |
| Source / Sink | 供电方/受电方（电源角色） | PR_Swap 可交换 |
| PDO | Power Data Object，Source 声明的供电能力 | Fixed/PPS/AVS/Battery 等类型 |
| RDO | Request Data Object，Sink 的选择 | Fixed/PPS/AVS 的位域不同 |
| Contract | 双方同意的 V/I 组合 | 以 PS_RDY 完成为准 |
| GoodCRC | 每个消息的链路层确认 | 不是应用层 ACK；不代表 Accept |
| Hard Reset | 重置协议与 VBUS | 与 Soft Reset 不同，会掉 VBUS |
| TCPC | Type-C Port Controller | 可能是独立芯片，也可能集成 |
| TCPM | Type-C Port Manager | 跑策略引擎的一侧（MCU 或 Linux） |

## 常见拓扑与选型取舍

同样是 65W，不同拓扑的成本、效率、EMI 和体积差异很大。作为协议/固件工程师，你不需要画变压器，但要能和硬件一起做取舍：

| 拓扑 | 典型功率 | 优点 | 缺点 | 适合场景 |
|---|---|---|---|---|
| 反激（Flyback） | 5–65W | 简单、成本低、隔离成熟 | 效率/功率受限、变压器体积大 | 入门 20–65W 充电器、小体积适配器 |
| ACF（有源钳位反激） | 30–100W | 效率高于普通反激、EMI 可控 | 控制复杂、成本更高 | 65W 高功率密度适配器 |
| LLC 谐振 | 65–240W+ | 高效率、软开关、适合大功率 | 设计复杂、轻载/宽范围控制难 | 100W/240W 适配器、GaN 方案 |
| Buck-Boost（后级） | 5–240W | 宽输出电压、PPS/AVS 调压方便 | 开关损耗/电感/EMI、成本 | USB-C PD 可编程输出级 |
| 电荷泵/直通 | 手机内部 | 高效率、小体积 | 输入输出比受限、需多级 | 手机快充（电池侧，不是充电器） |

### 前级 + 后级的分工

大多数 65W+ PD 充电器采用「隔离 AC-DC 前级 + 非隔离 buck-boost 后级」：

```text
AC 85–264V → EMI/整流 → 反激/ACF/LLC → DC bus（24V/27V/36V/54V）
                                         → buck-boost → 5–21V（或 5–48V）
                                         → VBUS 开关 → USB-C
```

为什么不让 AC-DC 直接调压？因为：

- 隔离前级调压慢、环路复杂，宽范围（5–48V）很难兼顾效率；
- buck-boost 后级可以快速跟踪 PPS/AVS 的 20mV/100mV 步进，动态响应更好；
- 前级固定在最佳工作点（如 24V/54V），效率更高，EMI 更容易优化。

### VBUS 路径与保护

VBUS 不是一根导线，而是一条有开关、采样和保护的路径：

```text
DC-DC 输出 ──┬── 电流采样电阻 ──┬── 背靠背 MOSFET ──┬── VBUS
             │                  │                    │
             │                  │                    ├── TVS/ESD
             │                  │                    ├── 母线电容
             │                  │                    └── 端口
             │                  │
             └── 电压反馈       └── 比较器/ADC → 保护/固件
```

- **背靠背 MOSFET**：防止电流倒灌、实现 VBUS 开关与反向阻断；必须选足够低的 `Rds_on` 和足够高的 `Vds`（48V EPR 要更高）。
- **电流采样**：分流电阻 + 运放/比较器 + ADC；既用于闭环限流，也用于 OCP/SCP。
- **TVS/ESD**：插拔浪涌、静电、线缆电感引起的尖峰；要选低钳位电压、合适 standoff、低结电容。
- **母线电容**：抑制纹波与瞬态；但太大影响软启动/短路电流，太小纹波超标。

### 为什么 240W 需要不同的前级与热设计

240W/48V 输出时：

- 前级 DC bus 需要 54V 级，器件耐压、变压器/电感、同步整流都要重新选；
- 电流 5A，线缆/连接器/PCB 铜厚/温升成为瓶颈；
- 损耗 18W 左右，若 Rth=8°C/W 结温会飙到 170°C；必须更低热阻（如 4°C/W）+ 更大散热/风道；
- EPR 线缆必须 e-marker 且 `epr_capable=True`，否则只能降级到 20V/5A=100W。

所以 PDO 表里的 48V/5A 不是「软件写个数字」，而是整条功率链、热设计、线缆和安规共同决定的结果。

## 踩雷集锦

1. **把 Source 当成 DFP**：Power Role 与 Data Role 独立，PR_Swap/DR_Swap 后组合会变；固件里必须分别维护。
2. **以为发了 Accept 就完事**：Accept 之后还要调压、等待稳定、发 PS_RDY；Sink 在收到 PS_RDY 前不应按新电压取电。
3. **只看 PDO 不看线缆**：PDO 写了 5A，但线缆没有 e-marker 或只支持 3A，必须降级；否则可能烧线/触发保护。
4. **忽略前级与热**：PDO 表写 100W，但 24V bus + 效率 93% + 热阻 18°C/W 时结温可能超限，必须降额或加大散热。
5. **把 GoodCRC 当业务确认**：GoodCRC 只说明「消息收到了且 CRC 对」，不代表对方接受 Request；业务确认是 Accept/Reject。

## 动手练习

1. 用 `PowerStage` 计算 5V/2A、9V/3A、15V/3A、20V/3.25A 四种合同的 `p_out_w`、`p_loss_w`、`tj_c`，画出输出功率与结温的关系。
2. 把 `rth_c_per_w` 从 8 改到 18，观察 20V/5A 时 `derate` 如何变化；解释为什么多口充电器需要热折返。
3. 画出「手机插充电器 → 20V 握手 → 拔出」的完整时序，标出每一个你可能在固件里加超时/日志的位置。
4. 找一个你手边的 USB-C 充电器铭牌（5V/3A、9V/3A、15V/3A、20V/3.25A 等），尝试反推它的 PDO 表和可能的前级拓扑。

## 本章重点整理

- PD 充电器是「AC-DC → DC-DC → VBUS 开关 → USB-C」的功率链 +「PHY → Protocol → Policy → DPM」的协议链。
- Source/Sink 是电源角色，DFP/UFP 是数据角色，DRP 可以切换；不要混为一谈。
- 一次合同建立要经过 `Source_Capabilities → Request → Accept → PS_RDY`，并有严格定时器与保护边界。
- PDO 表是功率级、线缆、热设计与协议共同约束的结果，不是随便写的数字。
- 故障定位要同时看协议、功率、固件、测试四层，不能只盯一条日志。

## 自我检核

- [ ] 能画出 65W 单口充电器从 AC 到 USB-C 的功率链路
- [ ] 能区分 Source/Sink、DFP/UFP、DRP 三个概念
- [ ] 能解释为什么「发了 Accept」还不算完成合同
- [ ] 能用功率预算解释「为什么 PDO 不能随便标 5A/100W」
- [ ] 能说出一个跨层故障的至少两种可能根因

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：Architecture Overview、Policy Engine、Source/Sink state machines、PDO/RDO 章节。
  - **为什么读**：本章的层次划分与状态机名字都来自 spec；后续章节会反复引用。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/document-library/usb-type-c-cable-connector-specification-revision-21)** — USB-IF
  - **读哪里**：Source/Sink/DRP 的 CC 电阻模型、VCONN、线缆 e-marker。
  - **为什么读**：解释角色检测与线缆能力，是 PD 系统的物理前提。
- **[Linux Kernel Type-C Documentation](https://docs.kernel.org/driver-api/usb/typec.html)** — Linux 内核文档
  - **读哪里**：Type-C class、port/partner/cable 的抽象、角色切换、mux/altmode。
  - **为什么读**：把本章的 Source/Sink/DRP 映射到 Linux 的 `typec_role`、`typec_data_role`、`typec_power_role`。
- **[Chromium EC USB PD Documentation](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/docs/)** — Chromium OS EC
  - **读哪里**：PD 架构、TCPC、状态机与策略引擎相关文档。
  - **为什么读**：开源充电器固件的真实架构，适合对照本章的协议栈分层。
- **《Fundamentals of Power Electronics》** — Robert W. Erickson, Dragan Maksimović（Springer）
  - **读哪里**：Buck/Boost/Buck-Boost 章节、损耗与热设计入门。
  - **为什么读**：Ch 10–12 的功率级公式来自这里；需要时查推导，不必一次读完。

> 下一章进入 PD 的物理入口：USB-C 的 CC 引脚、Rp/Rd/Ra、方向检测、VCONN 与 dead battery。

→ [Ch 03 Type-C 连接器、CC 检测与角色协商](./03-type-c-connector-cc.md)
