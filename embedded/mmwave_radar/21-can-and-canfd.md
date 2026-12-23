# Ch 21 — CAN 与 CAN FD

> **目标**：从位级理解 CAN（Controller Area Network）的物理层、帧格式、非破坏性仲裁、位定时、位填充、CRC 与错误计数状态机；能用 `python-can` 的 virtual 总线收发经典帧和 CAN FD 帧，并知道哪些行为 virtual 总线不会替你模拟。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4 + `python-can 4.7.0`）。本章脚本走 `interface="virtual"`，不需要 root、vcan 或真实收发器；SocketCAN `vcan` 实操标为 `guided`（需 `vcan` 内核模块与创建 link 的权限，本机未实测）。

## 为什么需要这个？

一辆车上有几十到上百个 ECU。早期做法是点对点拉线：刹车 ECU 要读轮速传感器，就单独拉一根线；雷达 ECU 要把目标列表发给 ADAS 域控，再拉一组线。线束重量、接插件数量和故障点都随功能线性增长。

Bosch 在 1986 年给出另一条路：所有节点挂在同一对差分线上，任意节点在总线空闲时都能发起发送，靠**电气层的仲裁**决定谁先走，不设 master。这个设计留下三个对车载至关重要的性质：

- **非破坏性仲裁**：两个节点同时发，ID 小的赢，输的那个退到接收状态，赢家的帧一个 bit 都不丢。高优先级事件（碰撞预警、急刹）可以立刻抢占。
- **差分抗扰**：`CAN_H` 与 `CAN_L` 的差值承载信息，共模噪声被相减消掉；加上 CRC、位填充、ACK 和错误计数器，适合发动机舱与整车线束这种噪声环境。
- **故障隔离**：某个节点收发器坏掉或持续发错，TEC 计数上升，最终进入 bus-off 自己退出总线，不会把整条总线拖死。

雷达 ECU 在整车里的位置很具体：它周期性输出目标列表（距离、速度、方位、RCW 等）和状态/故障码，接收车身姿态、车速与诊断请求。毫米波雷达点云原始数据量远超 CAN，不会走 CAN；但**经过检测/跟踪后的目标列表、诊断、标定、OTA 触发**长期走 CAN 或 CAN FD。CAN FD（Flexible Data-rate CAN）把单帧数据从 8 字节扩到 64 字节，并允许数据段切到更高速率，让标定参数、长诊断报文和更大的目标列表能塞进一帧。读不懂位定时和错误状态机，现场遇到“偶发丢帧、bus-off、采样点不对”就只能猜。

## 先建立直觉

把 CAN 总线想成一根**所有人都能拉低的弹簧线**：平时由终端电阻拉到隐性电平（逻辑 1）；任何一个节点只要导通，就把线拉成显性（逻辑 0）。显性压过隐性，这个物理规则就是“线与”。

```text
终端 120Ω                                              终端 120Ω
  │                                                       │
  ├── CAN_H ──────────────────────────────────────────────┤
  │        │                 │                 │          │
  │     [雷达 ECU]        [ADAS 域控]       [网关]        │
  │        │                 │                 │          │
  ├── CAN_L ──────────────────────────────────────────────┤
  │                                                       │
 读法：一个节点发 1(隐性)，另一个发 0(显性) → 总线读到 0
      → 发 1 的节点发现“读回值 ≠ 自己发的值”，立刻停止发送（仲裁失败）
      → 发 0 的节点继续，帧完整发完，不用重传
```

仲裁不是“谁先到谁赢”，而是**逐 bit 比较 ID**：ID 的二进制越靠前出现 0（显性），优先级越高，所以数值越小优先级越高。`0x123` 会赢 `0x124`，`0x0A0` 会赢 `0x100`。这也不是以太网的 CSMA/CD：CAN 的发送方**边发边听**，发现不一致就主动退出（变成接收方），不会把已发出的帧撞坏后全员重传。

物理层还有两个常被忽略的约束：

| 项 | 规则与原因 |
|---|---|
| 终端电阻 | 总线两端各 120Ω，并联后约 60Ω。作用是匹配双绞线特征阻抗、吸收反射；只在两端装，中间节点不装。实际可用 `CAN_H-CAN_L` 断电电阻粗查是否约 60Ω。 |
| 拓扑与支线 | 总线型（或短支线星型），高速 CAN 常规上限 1 Mbit/s；支线过长会引入反射与地偏移，车载线束要求按 OEM 规范控制支线长度。 |
| 收发器 | 控制器（MCU 内 CAN 外设）产生 TX/RX 数字逻辑；收发器把单端逻辑转成差分电平，并负责总线驱动与保护。控制器和收发器供电/故障要分开看。 |
| 逻辑电平 | 显性（0）：`CAN_H` 约 3.5V、`CAN_L` 约 1.5V，差值约 2V；隐性（1）：两线约 2.5V，差值约 0V。这是高速 CAN 收发器的大致量级，具体以你选用的收发器数据手册为准。 |

## 经典 CAN 帧格式：从 SOF 到 EOF

CAN 2.0A（标准帧）与 2.0B（扩展帧）的字段差异在仲裁段和控制段。下面按**发送顺序**画一帧经典数据帧：

```text
SOF  Arbitration Field        Control      Data         CRC        ACK    EOF
 0   ID[10:0] RTR              IDE r0 DLC  0..8 bytes   15b + DEL  slot+DEL  7x1
     └ 11-bit ID ┘            0   0  4b                 CRC-15
```

| 字段 | 位宽 | 说明 |
|---|---|---|
| SOF | 1 | 显性 0，通知所有节点帧开始 |
| Standard ID | 11 | 标准帧 ID（0..0x7FF）；数值越小优先级越高 |
| RTR | 1 | 数据帧为 0，远程帧为 1（远程帧无数据段，现代车载基本不用） |
| IDE | 1 | 标准帧为 0；扩展帧为 1 |
| r0 | 1 | 保留位，标准帧发送 0（显性） |
| DLC | 4 | 经典 CAN 数据长度为 0..8；CAN FD 中 0..15 映射到 0..64 字节 |
| Data | 0..64 | 经典帧 0..8 字节；CAN FD 由 DLC 决定字节数 |
| CRC | 15/17/21 | 经典帧 CRC-15，多项式 `0x4599`；CAN FD 用 CRC-17 或 CRC-21 |
| CRC Delimiter | 1 | 隐性 1，不属于动态位填充范围 |
| ACK Slot | 1 | 发送方发隐性 1；任一正确接收的节点发显性 0 覆盖，发送方读回 0 即确认有人收到 |
| ACK Delimiter | 1 | 隐性 1 |
| EOF | 7 | 连续 7 个隐性 1，帧结束 |

**扩展帧（29-bit ID）** 在 11 位基本 ID 后插入 SRR（Substitute Remote Request，固定为隐性 1）和 IDE（1），再跟 18 位扩展 ID 与 RTR。因为标准帧的 RTR 是显性 0，扩展帧的 SRR 是隐性 1，如果标准帧和扩展帧的前 11 位相同，标准帧会在 SRR 位置赢——这是标准帧优先的电气原因，设计 ID 分配表时要知道这件事。

## CAN FD：更大的负载与两段速率

CAN FD 不是“CAN 2.0 的非官方补丁”，而是 ISO 11898-1:2015 纳入的标准。它在控制段里增加了 FDF、res、BRS、ESI 等位，把数据长度扩到 64 字节，并允许数据段使用更高的 bitrate：

```text
经典帧控制段:  IDE r0 DLC[3:0]                          Data(0..8)
CAN FD 控制段: IDE FDF res BRS ESI DLC[3:0]             Data(0..64)
                    1   0   1   1
FDF=1：本帧是 FD 帧；BRS=1：数据段切到 data bitrate；ESI=1：发送节点处于 error-passive
```

CAN FD 的 DLC 是 4 位编码，不再等于字节数，这是第一次读规范最容易卡住的地方：

| DLC 码值 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 字节数 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 12 | 16 | 20 | 24 | 32 | 48 | 64 |

其他 FD 变化：

- **CRC 升级**：数据超过 16 字节时用 CRC-21（多项式 `0x102899`），不超过 16 字节用 CRC-17（`0x1685B`）；FD 帧还在 CRC 前插入 3-bit Gray 编码的 stuff count 与 1-bit parity，CRC 域使用固定填充位而非动态填充。
- **位填充范围差异**：经典帧从 SOF 到 CRC 序列结束（含 CRC 序列）做动态填充；FD 帧从 SOF 到数据段结束做动态填充，CRC 域用固定 stuff bit。Delimiter、ACK、EOF 都是固定格式字段，不参与填充。
- **收发器与时钟**：FD 需要支持 FD 的收发器（环路延迟更小）和足够精确的时钟；数据段速率越高，对采样点、SJW 和 TDC（Transmitter Delay Compensation）越敏感。

## 位定时与采样点

CAN 每一位由若干个时间份额（time quantum，tq）组成，标称位时间划分为：

```text
| Sync_Seg | Prop_Seg | Phase_Seg1 | Phase_Seg2 |
|   1 tq   |  ...     |   ...      |    ...     |
                          ↑ 采样点 = (1 + Prop + Phase1) / 总 tq 数
<------------------- bit time = (1 + Prop + Phase1 + Phase2) * tq ------------------->
tq = prescaler / f_clock
bitrate = f_clock / (prescaler * total_tq)
```

- 采样点（sample point）通常取在 75%–90% 之间（面向仲裁相位的一条经验范围，具体按收发器、线束长度与节点间时钟容差调整）。
- SJW（Synchronization Jump Width）允许接收端在一次边沿上调整相位，用来吸收各节点晶振偏差；SJW 不应超过 `min(Phase1, Phase2)`。
- 同一个总线上所有节点的**标称 bitrate 必须一致**；CAN FD 还要求各节点对 data bitrate、采样点与 TDC 配置协调。

本章脚本 `21_can_fd.py` 用 80 MHz 时钟算了两组示例：仲裁段 500 kbit/s 取 prescaler=10、16 tq/bit、采样点 87.5%；数据段 2 Mbit/s 取 prescaler=4、10 tq/bit、采样点 80%。同时故意给一组采样点 37.5% 的配置，看函数怎样拒绝它。

## 动手：跑脚本看输出

脚本在 `embedded/mmwave_radar/code/21_can_fd.py`，运行：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/mmwave_radar/code/21_can_fd.py
```

**实测输出**（2026-12-23，本机 `.scratch/radar-env`，`python-can 4.7.0`）：

```text
== CRC-15/CAN 与位填充 ==
crc15 check('123456789') = 0x059E (标准校验值 0x059E)
frame: id=0x123 data=ff00ff0f dlc=4
destuffed bits(SOF..CRC)=66 crc=0x6A3D crc_bits=110101000111101
stuff bits inserted=4 at [24, 33, 42, 55]
stuffed length=70 head=000100100011000010011111011100000100
unstuff roundtrip_ok=True removed=4
negative case: pos 24: 连续 6 个相同 bit（1），缺少 stuff bit
== 仲裁（ID 越小越优先，0=dominant 胜出）==
 A=0x123(std) B=0x124(std) diff@8 bus=0 winner=A
 A=0x123(std) B=0x48C0000(ext) diff@11 bus=0 winner=A
 arb bits 0x123 (ID+RTR): 001001000110
 arb bits 0x124 (ID+RTR): 001001001000
 wired-AND bus : 001001000000
== 位定时（f_clock=80 MHz）==
arbitration 500k psc=10 tq=125.0ns tq/bit=16 actual=0.500Mbps sample=87.5% sjw=2
data phase 2M    psc= 4 tq=50.0ns tq/bit=10 actual=2.000Mbps sample=80.0% sjw=2
bad config: 采样点 37.5% 超出仲裁相位 75%-90% 经验范围
== TEC/REC 与 error state ==
init: tec=0 rec=0 state=error-active
after 16 tx errors: tec=128 state=error-passive
after 16 more tx errors: tec=256 state=bus-off
bus-off recovery: 128*11 bits @500k = 2.816 ms -> tec=0 state=error-active
rx errors=128: rec=128 state=error-passive
one good rx frame: rec=119 state=error-active
== CAN FD DLC 编码（4-bit 码值 -> 字节数）==
0:0 1:1 2:2 3:3 4:4 5:5 6:6 7:7 8:8 9:12 10:16 11:20 12:24 13:32 14:48 15:64
BRS=1: 仲裁段用标称速率，数据段切到 data bitrate；ESI=1: 发送节点处于 error-passive
== python-can virtual bus 两节点收发 ==
classic rx: id=0x123 dlc=4 len=4 data=deadbeef match=True
fd rx: id=0x321 dlc_field=15 len=64 fd=True brs=True esi=True match=True
no-peer send returned ok; recv=None (virtual bus 不模拟 ACK/仲裁/错误帧)
```

先读几个关键行：

1. `crc15 check('123456789') = 0x059E`：CRC-15/CAN 的标准校验值，用于确认 `crc15_can()` 的多项式、位序、初值没写错。`0x123/ff00ff0f` 这帧去填充的 SOF..CRC 共 66 bit，CRC 为 `0x6A3D`。
2. `stuff bits inserted=4 at [24, 33, 42, 55]`：0xFF 先给出 8 个连续 1，必然触发填充；删除第一个 stuff bit 后，接收端在位置 24 看到 6 个连续 1，抛 `StuffError`。
3. 仲裁行：`0x123` 与 `0x124` 在 0-based 索引 8 的仲裁 bit（从左数第 9 位）分出胜负；标准帧 `0x123` 与“基本 ID 相同、扩展 ID 为 0 的扩展帧 `0x48C0000`”在索引 11（从左数第 12 位，标准帧 RTR=0 对扩展帧 SRR=1）分出胜负。
4. `after 16 tx errors: tec=128 state=error-passive`：每次发送错误 TEC 加 8，16 次到 128；再过 16 次到 256，进入 bus-off。
5. Bus-off 恢复等待 128 次“11 个连续隐性 bit”，在 500 kbit/s 下位时间 2 µs，共 `128 × 11 × 2 µs = 2.816 ms`；这还不含等待总线空闲与软件重初始化时间。
6. `dlc_field=15 len=64`：构造 FD 帧时 `data` 给 64 字节，并显式 `dlc=15`。在 `python-can 4.7.0` 的 virtual 总线上，如果不传 `dlc` 给 64 字节数据，`Message.dlc` 会显示 64（不是线上 4-bit 码值）；接真实 SocketCAN 时要按驱动要求让 DLC 码值与数据长度匹配。

virtual 总线的边界要单独强调：它只在进程内按 channel 广播 `can.Message`，**不模拟仲裁、ACK、错误帧、bus-off、位定时**。脚本最后一行 `no-peer send returned ok; recv=None` 就是证据：总线上没有接收者，发送依然成功；真实 CAN 发送方在 ACK Slot 读回隐性 1，会产生 ACK Error、重发，并按错误计数规则升级状态。要测试这些，需用真实控制器或支持错误注入的硬件（`guided`）。

## 错误检测与故障界定（fault confinement）

CAN 用五种方式检查错误，不同节点看到的错误类型可能不同：

| 错误类型 | 谁检测 | 触发条件 | 典型原因 |
|---|---|---|---|
| Bit Error | 发送节点 | 回读电平与自己发送的 bit 不同 | 仲裁外发送被干扰、收发器 TX/RX 环路坏 |
| Stuff Error | 接收节点 | 5 个相同 bit 后第 6 个仍是相同值 | 时钟偏差、噪声、发送端填充逻辑错 |
| CRC Error | 接收节点 | 重算 CRC 与帧内 CRC 不一致 | 数据位翻转、CRC 实现错 |
| Form Error | 接收节点 | 固定格式字段出现非法电平（如 CRC Delimiter 为显性） | 帧格式损坏、错误帧时序冲突 |
| ACK Error | 发送节点 | ACK Slot 仍为隐性 | 总线上没有其他节点正确接收（单节点、断开、波特率不匹配） |

每个节点维护两个计数器：

- **TEC（Transmit Error Counter）**：发送错误一般加 8；成功发送一帧减 1（有若干例外，完整规则见 ISO 11898-1）。
- **REC（Receive Error Counter）**：接收错误一般加 1；成功接收减 1；当 REC 大于 127 且成功接收一帧时，按经典规则置为 119（我们的教学模型实现了这条）。

状态机：

```text
error-active  (TEC ≤ 127 且 REC ≤ 127)  正常收发，错误标志 6 个显性 bit
      │ TEC > 127 或 REC > 127
      ▼
error-passive (TEC ≤ 255 且 REC ≤ 127)  仍可收发，但错误标志 6 个隐性 bit，不再破坏总线
      │ TEC > 255
      ▼
bus-off       停止收发，节点退出总线
      │ 128 次连续 11 个隐性 bit（等待总线空闲）后
      ▼
error-active（计数器清零，重新加入）
```

注意“fault confinement”不等于“故障消失”：bus-off 恢复只说明节点重新满足总线空闲条件，软件仍要查原因、限制重试频率，并按系统需求决定是否记录 DTC（见 Ch 25）。现实中频繁 bus-off 多半是终端电阻、线束、电源或波特率/采样点问题，而不是“CAN 控制器脾气不好”。

## 底层机制：它是怎么运作的？

把一帧的发送过程按时间顺序展开：

1. 节点检测总线空闲（连续 3 个隐性 bit 的 intermission 之后），发 SOF=0。
2. 发送仲裁段（ID + RTR/IDE 等）时，每个 bit 回读总线：自己发 1 却读到 0，说明有更高优先级节点在发，立即切换为接收，停止驱动 TX。
3. 胜出的节点继续发控制段、数据段与 CRC 序列。发送前由发送逻辑做位填充：每出现 5 个连续相同 bit，就插入一个相反 bit。
4. 接收节点按同一规则去填充、累计 CRC、检查格式与填充错误；所有正确接收的节点在 ACK Slot 驱动显性 0。
5. 发送节点在 ACK Slot 读回显性 0 才算发送成功；读回隐性 1 说明无人确认，产生 ACK Error 并重发。
6. 任一节点发现错误，会在当前帧的错误位置之后发 Error Flag（error-active 节点发 6 个连续显性 bit），通知全总线丢弃该帧；发送方据此调整 TEC 并安排重发。

这就是为什么**错误帧会打断正常帧**：发错误标志的节点必须等总线恢复空闲才能重新参与；如果多个节点同时检测到错误，它们的显性错误标志叠加，总线进入 error passive 后错误标志变成隐性，不会无限锁死总线。

## 对比与取舍

| 维度 | 经典 CAN | CAN FD | LIN |
|---|---|---|---|
| 总线 | 双绞差分，多主 | 双绞差分，多主 | 单线，单主多从 |
| 仲裁段速率 | ≤ 1 Mbit/s | 标称段 ≤ 1 Mbit/s，数据段可到 2–5 Mbit/s（受收发器/拓扑约束） | 通常 ≤ 20 kbit/s |
| 单帧数据 | 0–8 B | 0–64 B | 0–8 B |
| 仲裁/冲突 | 逐 bit 非破坏性仲裁 | 同左（仲裁段） | 主节点调度，无仲裁 |
| 成本/复杂度 | 低 | 中等（FD 控制器、收发器、时钟） | 最低 |
| 典型用法 | 动力/底盘/车身控制、诊断 | 更大标定/诊断/目标列表、网关 | 车窗、座椅、雨刮等低速车身 |
| 与雷达 ECU 关系 | 目标列表、诊断、唤醒 | 诊断/标定/大目标列表 | 通常不接雷达主通信 |

“CAN FD 更快所以全车都换 FD”是错误结论：FD 与经典 CAN 节点在同一段总线上**不能直接互通**。经典控制器收到 FD 帧会在 FDF 位报 Form Error，并发出错误帧，把 FD 帧打断；FD 节点若没配置正确也会报错。工程上要么整段升级为 FD 网络，要么用网关隔离，要么在同一总线上只发经典帧（失去 FD 的意义）。

## 踩雷集锦

- **错误直觉：CAN 也是“先听后说，撞了再退避重传”的 CSMA/CD。**
  正确认识：CAN 是逐 bit 仲裁，发送方边发边回读，输家立即转为接收，赢家的帧不受破坏；没有“碰撞后随机退避”这一层。真正的错误帧由检测到传输错误时主动发出。
- **错误直觉：波特率对了就行，采样点随便设。**
  正确认识：500 kbit/s 的位时间 2 µs，采样点若落在 37.5%，节点在仲裁/同步边沿后的采样时机太早，晶振偏差和线束延迟会直接把 bit 采错。同一总线的采样点、SJW、FD data 段速率要一起配，并用示波器/控制器诊断确认。
- **错误直觉：总线上既有经典节点又有 FD 节点，各发各的没事。**
  正确认识：经典控制器不认识 FD 帧，会在 FDF 位发 Form Error/错误帧打断它；FD 网络要么全网 FD，要么通过网关隔离，并确认收发器支持 FD。
- **错误直觉：virtual 总线能收发，说明我的 CAN 配置没问题。**
  正确认识：`python-can` 的 virtual 接口不模拟仲裁、ACK、错误帧、位定时和 bus-off。没接第二个节点时 `send()` 照样返回成功；真实 CAN 会 ACK Error。要验证 ACK/错误状态，用真实节点、硬件在环或支持错误注入的控制器。
- **错误直觉：DLC 字段值 9 就是 9 字节，15 就是 15 字节。**
  正确认识：CAN FD 的 DLC 是 4-bit 编码：9→12、10→16、11→20、12→24、13→32、14→48、15→64。经典 CAN 只有 0–8。写驱动或解析 `candump` 时按码表转换，别拿码值当长度。

## 进阶：再往深一层

- **CAN FD 的 CRC 与固定填充**：数据长度 >16 字节用 CRC-21，≤16 用 CRC-17；CRC 前有 stuff count（3-bit Gray 码）和 parity；CRC 域内每 4 bit 插一个固定 stuff bit。实现 FD 控制器时，CRC 计算范围与固定填充位置必须按 ISO 11898-1:2015 对齐。
- **TDC 与数据段速率**：数据段 2 Mbit/s 以上时，收发器环路延迟会吃掉位时间。许多控制器提供 TDC（Transmitter Delay Compensation）测量 TX 到 RX 的延迟并调整二次采样点；这是“原理图能通、高速 FD 偶发 CRC 错”的常见排查点。
- **ISO CAN FD vs non-ISO CAN FD**：早期 Bosch 非 ISO FD 与 ISO 11898-1:2015 的 CRC 字段不同，不能互通。新项目直接按 ISO FD 设计，选型时确认控制器与收发器都标 ISO CAN FD。
- **SocketCAN 实操（guided）**：真实 Linux 上可用 `vcan` 验证 SocketCAN 编程，但 `vcan` 仍不模拟位定时与错误帧。需要内核模块与 root 权限，本课环境未执行：

  ```bash
  sudo modprobe vcan
  sudo ip link add dev vcan0 type vcan
  sudo ip link set up vcan0
  # python-can 里 interface="socketcan", channel="vcan0"
  # can-utils（若已安装）：candump vcan0 / cansend vcan0 123#DEADBEEF
  ```

  真实 CAN 接口用 `ip link set can0 type can bitrate 500000 sample-point 0.875`（以及 `dbitrate ...` 配置 FD）；改配置前先 `ip link set can0 down`，并用 `ip -details -statistics link show can0` 看 `berr-counter` 与状态。以上命令因环境缺少 `vcan`/硬件未在本机实测。
- **CAN XL 与 10BASE-T1S**：CAN FD 之后还有 CAN XL（更大负载、与以太网隧道）与 10BASE-T1S（车载多节点以太网）。它们解决的是不同层次的问题，面试里能做边界对比就够，不必背帧格式细节。

## 动手练习

1. 改 `21_can_fd.py` 里的 `data`（例如 `FF FF 00 00 FF 0F`），记录 stuff bit 数量与位置；解释为什么有些 0xFF 只触发一次填充而连续 0xFF 会连续触发。
2. 把 80 MHz、500 kbit/s 的 prescaler 从 10 改成 8 或 12，观察实际波特率偏差；再把采样点调到 70%，看脚本拒绝的原因。
3. 给 `CanErrorModel` 增加“成功发送 5 帧”的恢复过程，打印 TEC 从 128 回到 123 的每一步，说明为什么 error-passive 节点仍能恢复。
4. 用两个 `can.Bus(interface="virtual", channel="...")` 实例构造 12 字节与 64 字节 FD 帧，检查接收端 `len(rx.data)`、`is_fd`、`bitrate_switch`、`error_state_indicator` 是否保留；再故意不传 `dlc`，记录 `Message.dlc` 的差异。
5. （`guided`）在有 `vcan0` 或真实 CAN 的 Linux 上，用 `candump` 与 `python-can` socketcan 接口重做收发；观察单节点发送时是否报 ACK Error，并把 `ip -details -statistics link show` 的 `berr-counter` 抄下来。

## 本章重点整理

- CAN 是多主、差分、逐 bit 非破坏性仲裁的总线：显性 0 覆盖隐性 1，ID 越小优先级越高；仲裁失败方转为接收，不破坏赢家帧。
- 物理层三件套：双绞差分、两端各 120Ω 终端电阻、CAN 收发器；控制器只产生逻辑位流，收发器负责差分电平与保护。
- 经典帧：11-bit/29-bit ID、RTR/IDE、4-bit DLC（0..8）、CRC-15（`0x4599`）、ACK Slot、EOF；FD 帧新增 FDF/BRS/ESI，DLC 码值映射到 0..64 字节，CRC-17/21。
- 位定时：`bitrate = f_clock / (prescaler * total_tq)`，采样点在仲裁阶段常取 75%–90%；FD 数据段要单独配 data bitrate、采样点与 TDC。
- 位填充：SOF 到 CRC 序列之间，每 5 个连续相同 bit 插一个相反 bit；接收端去填充，发现 6 个连续相同即 Stuff Error。
- 错误处理：Bit/Stuff/CRC/Form/ACK 五类；TEC/REC 计数决定 error-active / error-passive / bus-off；bus-off 需 128 次连续 11 个隐性 bit 后恢复。
- `python-can` virtual 总线能验证编解码与多帧逻辑，但不模拟 ACK、仲裁、错误帧与位定时；真实协议行为需要 SocketCAN `vcan`（也不模拟错误帧）或硬件/错误注入。

## 自我检核

- [ ] 不看笔记，能画出经典 CAN 数据帧从 SOF 到 EOF 的字段顺序，并标出哪些字段参与位填充。
- [ ] 能解释 `0x123` 为什么赢 `0x124`，以及前 11 位相同时标准帧为什么赢扩展帧。
- [ ] 能说出 CAN FD 的 DLC 码值 9、12、15 分别对应多少字节，以及 BRS/ESI 各表示什么。
- [ ] 给定 `f_clock=80 MHz`、`prescaler=10`、各位段 tq 数，能手算 bitrate 与采样点；采样点 37.5% 时能说明风险。
- [ ] 能解释五种错误检测分别由谁检测、触发条件是什么；TEC 到 128 与 256 时状态如何变化。
- [ ] 能说明 `python-can` virtual 总线上“无接收者发送成功”为何不代表真实 CAN 能工作。
- [ ] 能说出至少三个“为什么不用 CAN 传雷达原始点云”的理由，并给出替代链路（见 Ch 18–20）。

## 延伸阅读

- **[ISO 11898-1:2015 — Road vehicles — Controller area network (CAN) — Part 1: Data link layer and physical signalling](https://www.iso.org/standard/63648.html)**
  - **读哪里**：帧格式、位定时、位填充、错误界定（fault confinement）与 bit timing 章节。
  - **能学到什么**：本章简化模型的权威来源，尤其是 TEC/REC 例外规则、FD 的 CRC 与 stuff count 细节。
  - **前提**：先跑完本章脚本，知道 SOF/仲裁/CRC/ACK 的位置。
- **[CSS Electronics — CAN Bus Explained: A Simple Intro](https://www.csselectronics.com/pages/can-bus-simple-intro-tutorial)**
  - **读哪里**：仲裁、位定时、错误帧、CAN FD 的图解部分。
  - **能学到什么**：把本章位级规则和波形/帧截图对应起来，适合面试前快速复盘。
  - **前提**：能读懂十六进制 ID 与 DLC。
- **[Linux Kernel Documentation — SocketCAN](https://docs.kernel.org/networking/can.html)**
  - **读哪里**：SocketCAN 用户接口、虚拟 CAN、错误帧接收与 `can_err` 相关说明。
  - **能学到什么**：把 `python-can` 的 `interface="socketcan"` 对到内核 socket API 上；理解 `vcan` 能验证什么、不能验证什么。
  - **前提**：有 Linux socket 编程基础；需要 `vcan` 的实操标为 `guided`。
- **[linux-can/can-utils](https://github.com/linux-can/can-utils)**
  - **读哪里**：`candump`、`cansend`、`cansniffer`、`canbusload` 的 README 与用法示例。
  - **能学到什么**：真实车载/台架调试的常用命令与过滤语法；配合 `vcan0` 做 SocketCAN 实验。
  - **前提**：已能创建 `vcan0` 或接入真实 CAN 接口（本机未实测）。
- **Bosch CAN Specification 2.0（1991，Bosch 公开文档，可通过 Bosch 半导体文档页检索标题）**
  - **读哪里**：Part A/B 的帧格式与错误处理章节（在 Bosch 半导体文档/公开存档中检索标题）。
  - **能学到什么**：CAN 2.0A/2.0B 的历史原始定义，理解标准帧/扩展帧为什么这样设计。
  - **前提**：读前先了解本章的 ASCII 帧结构；这是历史规范，工程实现以 ISO 11898-1 为准。

下一章把单帧 8 字节的限制跨过去：诊断报文、VIN 和 DTC 列表怎样在一帧装不下时可靠地分段、流控与重组。

→ [Ch 22 ISO-TP 与 UDS 基础](./22-iso-tp-and-uds-basics.md)
