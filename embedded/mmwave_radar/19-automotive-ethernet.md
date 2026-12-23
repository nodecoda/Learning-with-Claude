# Ch 19 — 车载以太网

> **目标**：理解车载以太网与办公室以太网的差别：100BASE-T1/1000BASE-T1 单对线 PHY、VLAN 标签、TSN（802.1Qbv/802.1AS）、gPTP、DoIP 与 SOME/IP 的定位；能在雷达 ECU 场景下配置 VLAN、估算带宽/延迟并排查常见链路问题。
> **环境**：Linux x86_64，Python 3.14.4 + NumPy 2.5.5，`gcc 15.2.0`；运行 `.scratch/radar-env/bin/python` 下的纯仿真脚本。带宽/延迟为模型估算，真实数值取决于 PHY、交换机、调度和帧长。

## 为什么需要这个？

ADAS 域控和雷达 ECU 之间不再只靠 CAN。一帧雷达原始数据或点云动辄几十 Mbps，CAN FD 也只有几 Mbps 到十几 Mbps；同时车上还要跑诊断（UDS/DoIP）、时间同步（gPTP）、服务发现（SOME-IP SD）和控制流量。车载以太网把这些流量放到同一个物理网络里，再用 VLAN 隔离、用 TSN 调度、用 gPTP 对齐时间：

```text
雷达 ECU                         车载交换机                        ADAS 域控 / SoC
┌──────────────┐  100BASE-T1   ┌──────────────────────┐  1000BASE-T1  ┌─────────────────┐
│ MAC + PHY    │◄─────────────►│ VLAN-aware switch    │◄─────────────►│ MAC + PHY       │
│ radar stream │  单对双绞线    │  - VLAN 100: radar   │  单对双绞线    │ Linux kernel    │
│ gPTP / diagn │               │  - VLAN 200: control │               │ tc / ptp / UDP  │
└──────────────┘               │  - gPTP TC/BC        │               └─────────────────┘
                               │  - mirror port 抓包   │
                               └──────────────────────┘
```

对 Linux 网络背景的读者，最大的认知陷阱是把它当成“换成车载线缆的普通 Ethernet”：普通 1000BASE-T 用 4 对线、RJ45、100 m；车载 100BASE-T1/1000BASE-T1 用 **单对双绞线、全双工、短距离**，PHY 不通用。另一个陷阱是只算 payload 带宽，忽略 VLAN 标签、前导码/IFG、交换机排队和 TSN 门控窗口，导致“理论 20 Mbps 很空，实际延迟抖动却超标”。

## 先建立直觉

先看一个 802.1Q VLAN 标签插在帧的哪个位置：

```text
未打标签 Ethernet II：
┌──────────┬──────────┬──────────┬───────────────────┬──────┐
│ Dst MAC  │ Src MAC  │ EtherType│      Payload      │ FCS  │
│  6 B     │  6 B     │   2 B    │   46–1500 B       │ 4 B  │
└──────────┴──────────┴──────────┴───────────────────┴──────┘

802.1Q 标签（4 B）插在 Src MAC 和 EtherType 之间：
┌──────────┬──────────┬──────────────┬──────────┬─────────────┬──────┐
│ Dst MAC  │ Src MAC  │ TPID = 0x8100│   TCI    │ Inner Type  │  …   │
│  6 B     │  6 B     │     2 B      │   2 B    │    2 B      │      │
└──────────┴──────────┴──────────────┴──────────┴─────────────┴──────┘
                                      │
                                      ├─ PCP[2:0] : 3 bit 优先级（映射到交换机队列）
                                      ├─ DEI      : 1 bit drop eligible
                                      └─ VID[11:0]: 12 bit VLAN ID（1–4094）
```

再看 TSN 时间感知调度（802.1Qbv）想解决的问题：

```text
周期 T（例如 1 ms）
┌──────────────┬──────────────┬──────────────┬──────────────┐
│ 保护带宽/门关 │   雷达窗口    │ 控制/诊断窗口 │   其他流量    │
│  （避免冲突） │  Qbv 门开     │  Qbv 门开     │  Qbv 门开     │
└──────────────┴──────────────┴──────────────┴──────────────┘
       ▲                ▲                ▲
       │                │                └─ 时间表由交换机（及端口的 Gate Control List）配置
       └────────────────┴─ 所有参与节点共享 gPTP 时间基准（802.1AS）
```

如果所有节点对“现在几点”理解不一致 10 µs，按时间窗开门的 TSN 调度就会错位；如果雷达流量和诊断/组播流量混在一个队列，突发的组播风暴会把雷达帧的排队延迟拉高。VLAN + PCP + TSN + gPTP 是配套使用的。

## 车载以太网与普通以太网的差别

### MAC / PHY 分工与接口

| 层 | 职责 | 雷达 ECU 中的体现 |
|---|---|---|
| MAC | 帧封装/解封、FCS（CRC-32）、流控、DMA 描述符 | SoC 内建 MAC 或外挂 MAC；Linux 看到的是 `netdev` |
| PHY | PCS/PMA、编码、差分驱动、链路训练、时钟恢复 | 外置 T1 PHY，通过 RGMII/SGMII 等接口连 MAC，用 MDIO 管理 |
| 介质 | 单对双绞线（T1） | 车规连接器/线束，通常不是 RJ45 |

`100BASE-T1`（IEEE 802.3bw）与 `1000BASE-T1`（IEEE 802.3bp）都是**单对双绞线、全双工**，靠回声消除在同一对线上同时收发；调制方式为 PAM3，链路是点对点（雷达 ECU ↔ 交换机端口），不是办公室那种多端口共享/自动 MDI-X 场景。PHY 可能需要主从角色配置和链路训练；具体寄存器/流程看 PHY 手册。

| 对比项 | 100BASE-T1 | 1000BASE-T1 | 100BASE-TX / 1000BASE-T（办公室） |
|---|---|---|---|
| 线对 | 1 对双绞线 | 1 对双绞线 | 100BASE-TX：2 对；1000BASE-T：4 对 |
| 速率 | 100 Mbps | 1 Gbps | 100 Mbps / 1 Gbps |
| 双工 | 全双工（回声消除） | 全双工（回声消除） | 全双工，但 4 对线同时收发 |
| 距离/线缆 | 车内短距，按标准/线束规范 | 车内短距，按标准/线束规范 | 典型 100 m、RJ45 |
| 连接器 | 车规连接器（非 RJ45） | 车规连接器（非 RJ45） | RJ45 |
| 典型用途 | 雷达/摄像头/区域控制器接入 | 域控骨干、交换机上行 | 办公/家用网络 |

**不要用办公室 PHY 直接对接 T1**：不仅接头和线缆不同，PAM3 编码、回声消除、主从/训练机制也不同。实验室调试通常需要 T1 Media Converter（T1 ↔ 普通以太网）或带 T1 端口的交换机/抓包工具。

## VLAN：把多路流量隔在同一个物理端口

802.1Q 标签的 4 个字节插入在源 MAC 和 EtherType 之间：

- **TPID = 0x8100**：标识这是一个 802.1Q 标签；QinQ 外层可能是 `0x88A8`；
- **PCP（3 bit）**：优先级 0–7，交换机据此映射到硬件队列；具体映射是项目/交换机配置，不是标准强制；
- **DEI（1 bit）**：Drop Eligible Indicator，拥塞时优先丢弃；
- **VID（12 bit）**：VLAN ID 1–4094（0 和 4095 保留）。

VLAN 配置的工程要点：

1. **标签占 4 字节，改变了最大帧长**：普通以太网 MTU 1500 时，L2 帧是 `14 + 1500 + 4 = 1518 B`；加 802.1Q 后是 `18 + 1500 + 4 = 1522 B`。IP 层 MTU 仍是 1500，标签在 L2，不计入 IP MTU。交换机/网卡要支持 1522 B（或更大）的帧，否则会丢大包。
2. **Linux 侧接口**：通常创建一个 VLAN 子接口（如 `eth0.100`），IP 配置在子接口上；`mtu 1500` 仍指 L3 MTU。是否在硬件做 VLAN offload、是否保留 tag，取决于驱动和 `ethtool` 配置（具体命令因驱动而异，本章不把未实测命令当保证）。
3. **交换机端口模式**：接雷达的端口通常配置为 access/trunk 并指定 native VLAN/允许列表；雷达只应看到自己的 VLAN，诊断口通过 mirror/镜像抓取，不要把雷达原始流泛洪到所有端口。
4. **PCP 到队列**：脚本里的映射（PCP=5 雷达、PCP=6 gPTP/控制、0 best effort、7 network control）是**示例配置**；真实项目要把 PCP 映射写进交换机 QoS 配置，和 TSN 门控表一起验证。

## TSN 与时间同步：Qbv、AS、gPTP

### 802.1Qbv：时间感知整形（Time-Aware Shaper）

Qbv 给每个队列一个**门**（gate），由 Gate Control List（GCL）按时间打开/关闭。典型配置是一个周期（例如 1 ms）划分若干窗口：雷达窗口只让雷达队列开门，控制窗口只让控制队列开门，窗口之间留保护带宽（guard band）防止大帧跨窗口。这样做的目标是**有界延迟和抖动**，而不是提高平均带宽。

实现 Qbv 需要：

- 交换机（以及需要参与调度的端节点）支持 Qbv 和硬件定时器；
- 全网共享准确时间（802.1AS/gPTP）；
- 流量分类（VLAN/PCP 或流过滤）与队列映射；
- 周期、窗口、guard band 的合理规划：窗口太短装不下最大帧，窗口太长浪费带宽。

### 802.1AS / gPTP：统一时间基准

gPTP 是 IEEE 802.1AS 定义的 PTP 剖面，运行在 L2（EtherType `0x88F7`），典型报文：

```text
Sync（主时钟 → 从时钟，携带时间戳）──► Follow_Up（携带 Sync 的精确发送时间戳）
                                       │
                                       ▼
                          从时钟计算 offset / 调整本地时钟

Pdelay_Req ─► Pdelay_Resp ─► Pdelay_Resp_Follow_Up   （测量相邻链路传播延迟）
```

关键点：

- **Grandmaster** 由 BMCA（Best Master Clock Algorithm）选出；802.1AS 使用 gPTP 域和邻居延迟测量，不是普通 NTP 的层级。
- **时间戳在哪打**：理想情况在 MAC/PHY 的硬件时间戳点；如果在应用层用 `clock_gettime` 打时间戳，协议栈调度、内核中断、队列都会引入几十微秒级的抖动。硬件时间戳能力要看 PHY/MAC/驱动，Linux 侧用 `SO_TIMESTAMPING`/`ptp4l`/`phc2sys` 等工具链（具体可用性因网卡而异）。
- **精度受什么影响**：时间戳点、PHY 收发延迟及其不对称、链路速率、时钟伺服参数、交换机驻留时间。单跳、硬件时间戳条件下常能做到亚微秒量级；软件时间戳或跨多跳排队时，可能退化到几十微秒甚至更大——**不要只看规格书上的“µs 级”就假设你的系统一定达到**，要实测 offset/jitter。
- **和雷达的关系**：雷达帧时间戳如果来自 SoC 本地时钟，要与 gPTP 时间域对齐（或由 gPTP 校时），否则多传感器融合会出现时间偏差。帧时间戳应在采集起点锁存，而不是处理完再取（见 [Ch 20](./20-radar-data-acquisition-pipeline.md)）。

### 其他 TSN 机制（概览）

| 标准 | 作用 | 和雷达场景的关系 |
|---|---|---|
| 802.1Qav | Credit-Based Shaper（信用整形） | 平滑突发，降低对高优先级流量的冲击；比 Qbv 简单但延迟界不如时间窗严格 |
| 802.1Qbv | Time-Aware Shaper（门控时间表） | 给雷达/控制流量分配确定时隙 |
| 802.1AS | gPTP 时间同步 | 给 Qbv、多传感器融合、日志对齐提供统一时间 |
| 802.1Qci | 每流过滤/监管 | 限制某条流过量注入，防组播/异常发送端打爆交换机 |
| 802.1Qbu + 802.3br | 帧抢占 | 长帧被高优先级帧打断，减少高优先级等待；需端到端支持 |

## DoIP、SOME/IP 与车载交换机

### DoIP：诊断上 IP

DoIP（Diagnostics over IP，ISO 13400-2）把 UDS 诊断服务承载在 IP 上，典型端口是 **UDP/TCP 13400**：

- UDP 用于车辆发现/公告、路由激活等；
- TCP 用于诊断消息（UDS PDU）传输；
- 需要路由激活、逻辑地址等步骤，常用于产线诊断、OTA、售后。

DoIP 的定位是**诊断/刷写**，不是雷达原始数据流。因为诊断链路通常优先级低、吞吐和实时性都不适合高帧率传感器数据；把 DoIP 和雷达流混在一个高优先级队列里，会让诊断突发影响雷达实时性。

### SOME/IP：面向服务的通信

SOME/IP（AUTOSAR）是车载面向服务通信的常用协议，典型 16 字节头部：

```text
┌──────────────┬──────────────┬───────────┬───────────┬──────────┬───────────┬──────────┬────────────┐
│  Message ID  │    Length    │ Client ID │ Session ID│ Proto Ver│ Iface Ver │ Msg Type │ Return Code│
│ Service|Method│  payload+8   │   2 B     │   2 B     │   1 B    │   1 B     │   1 B    │    1 B     │
└──────────────┴──────────────┴───────────┴───────────┴──────────┴───────────┴──────────┴────────────┘
  ↑ 16 bit Service ID + 16 bit Method ID（或 event）
```

- **序列化**：网络字节序（big-endian）、按接口定义对齐；跨语言/跨平台时不要用主机结构体直接 `memcpy`。
- **服务发现（SD）**：通常用 UDP 组播 30490，周期广播 offer/subscribe；组播流量在 100 Mbps 链路上可能很可观，要配合 VLAN/IGMP snooping/风暴抑制。
- **大负载**：超过 MTU 时用 SOME/IP-TP 分片；雷达原始流通常不走 SOME/IP（吞吐/延迟不划算），点云/目标列表等可以用 SOME/IP 或 DDS。
- **和 DoIP 的区别**：DoIP 是诊断传输（UDS over IP），SOME/IP 是服务通信；两者可以共存于车载以太网，但 VLAN/优先级/队列应分开。

### 车载交换机

雷达 ECU 通常接在车载交换机端口上，交换机不是“透明网线”：

- **VLAN-aware 转发**：按 VID 隔离，只向属于该 VLAN 的端口转发；trunk 端口携带 tag；
- **存储转发 vs 直通**：存储转发收完整帧、校验 FCS 再转发，延迟更高但能丢弃坏帧；直通在收到目的 MAC 后就开始转发，延迟低但可能传播坏帧；
- **镜像端口**：把雷达端口流量复制到抓包口，用于 Wireshark/tshark 分析；量产时注意镜像会翻倍带宽；
- **gPTP 角色**：交换机可作为 boundary/transparent clock（TC/BC），把驻留时间补偿到 PTP 报文里；不支持时多跳精度会下降；
- **风暴控制/端口限速**：广播/组播/未知单播风暴会占满队列，导致雷达帧延迟抖动。

## 底层机制：它是怎么运作的？

### 1. 从帧到线速：开销怎么算

一个 VLAN 雷达帧在线上包含：前导码 7 B + SFD 1 B + 目的/源 MAC 12 B + VLAN 标签 4 B + EtherType 2 B + payload + FCS 4 B + IFG 12 B。以脚本的 1200 B payload 为例：

```text
L2 帧 = 12 + 4 + 2 + 1200 + 4 = 1222 B
线上字节 = 1222 + 前导码/SFD(8) + IFG(12) = 1242 B
```

所以“20.97 Mbps payload”对应的线上速率不是 20.97 Mbps，而是 `20.97 × 1242/1200 ≈ 21.71 Mbps`。如果 payload 更小（例如 256 B），每帧固定开销 42 B 的占比更高，线速会明显上升；这就是为什么小包更容易打满链路。

### 2. 延迟从哪来

单跳延迟至少包括：

1. **串行化延迟**：`wire_bytes × 8 / line_rate`；
2. **交换机存储转发**：等整帧收完再发，至少再叠加一帧的串行化时间；
3. **排队延迟**：高优先级帧/控制帧/组播帧在前面时，要等它们发完；
4. **PHY/MAC 处理**：编码、FEC、时钟恢复等，通常远小于 1 µs 但取决于器件；
5. **端侧调度/处理**：Linux qdisc、DMA 中断、应用线程。

脚本估算（1200 B payload，1242 B 线上，3 帧已在队列前面）：

| 链路 | 线上利用率（20.97 Mbps 流） | 单帧串行化 | 存储转发单跳最小 | +3 帧排队 |
|---|---:|---:|---:|---:|
| 100BASE-T1 | 21.71% | 99.36 µs | ≥ 198.72 µs | ≥ 496.80 µs |
| 1000BASE-T1 | 2.17% | 9.94 µs | ≥ 19.87 µs | ≥ 49.68 µs |

这些数字是**单跳、无其他流量、交换机存储转发**的下界；加上多跳、TSN 保护带、Linux 调度、雷达 DSP 处理，端到端延迟会更高。把“串行化时间”当成“系统延迟”是常见误判。

### 3. 交换机转发与 VLAN 过滤

交换机收到帧后：

1. 检查 FCS（存储转发模式）；
2. 查目的 MAC 表，确定出端口；
3. 若带 VLAN tag，按 VID/端口成员关系过滤（trunk 携带 tag，access 可能去掉 tag）；
4. 按 PCP/队列映射入队，等待调度（Qav/Qbv 在这里生效）；
5. 出队、发送，若端口是镜像口则额外复制一份。

如果 VID 配置错、端口不允许该 VLAN，帧会被丢弃且通常只在交换机计数器里体现（`rx/tx drop`、VLAN filter drop），Linux 抓包口看不到——这就是为什么“雷达说发了、域控说没收到”时要把交换机端口统计一起看。

### 4. gPTP 时间戳为什么难

gPTP 的精度取决于“时间戳到底在哪一刻打的”：

```text
应用层 clock_gettime ──► 内核协议栈 ──► MAC ──► PHY ──► 线缆
        ▲ 抖动几十 µs  ▲ 队列/中断   ▲ 硬件时间戳点（理想）
```

Linux 支持通过 socket 选项请求硬件收发时间戳（`SO_TIMESTAMPING`），PTP 守护进程（如 `ptp4l`/`phc2sys`）配合网卡 PHC（PTP Hardware Clock）使用。没有硬件时间戳时，PTP 仍能工作，但精度和稳定性差很多；怀疑同步问题时，先确认 `ethtool -T`/驱动是否真的启用了硬件时间戳，再看 offset 曲线。

## 对比与取舍

| 方案 A | 方案 B | 取舍 |
|---|---|---|
| 100BASE-T1 | 1000BASE-T1 | 100M 成本低、线束简单，适合雷达/摄像头接入；1G 适合骨干/域控上行，PHY/功耗/成本更高 |
| 普通 1000BASE-T | 1000BASE-T1 | 普通 4 对线、100 m、RJ45，生态成熟；T1 单对线、车规、短距，不能直接互连 |
| VLAN 隔离 | 物理端口隔离 | VLAN 省线束/端口，灵活但配置复杂；物理隔离干净但成本和重量高 |
| Qbv 时间窗 | Qav 信用整形 | Qbv 延迟界更确定，但要全网时间同步和周期规划；Qav 配置简单，极端排队下界不如 Qbv |
| DoIP | SOME/IP | DoIP 面向 UDS 诊断/刷写；SOME/IP 面向服务/事件通信，两者端口、协议和用途不同 |
| 存储转发交换机 | 直通交换机 | 存储转发可丢坏帧、支持 Qbv 队列，延迟高；直通延迟低但坏帧可能传播、排队控制弱 |
| 硬件时间戳 | 软件时间戳 | 硬件时间戳精度高、需要网卡/PHY 支持；软件时间戳通用但抖动大，不适合 Qbv/融合 |

## 跑一遍：VLAN 帧与带宽/延迟估算

脚本：[`code/19_vlan_frame.py`](./code/19_vlan_frame.py)。执行：

```bash
.scratch/radar-env/bin/python embedded/mmwave_radar/code/19_vlan_frame.py
```

实测输出（Linux x86_64，Python 3.14.4）：

```text
== 1. build / parse 802.1Q VLAN frame ==
payload=15B  L2 frame=37B  TCI=0xA064  FCS=0x282D83BE
head hex: 0200000000010200000000028100a06488b552414441  (dst6 src6 8100 TCI 88B5)
parse: dst=02:00:00:00:00:01 src=02:00:00:00:00:02 tagged=True pcp=5 dei=0 vid=100 inner=0x88B5 fcs_ok=True
payload roundtrip=True
1-bit flip in payload: fcs_ok=False (MAC drops frame)

== 2. VLAN tag vs MTU / wire size ==
untagged    : L2=1518B  wire(+preamble8+IFG12)=1538B
802.1Q      : L2=1522B  wire(+preamble8+IFG12)=1542B
802.1Q+QinQ : L2=1526B  wire(+preamble8+IFG12)=1546B
untagged frame parsed as VLAN? tagged=False ethertype=0x88B5

== 3. bandwidth / latency (radar stream, modeled) ==
stream=20.97 Mbps, payload=1200B -> L2=1222B wire=1242B, frames/s=2184.5
wire rate=21.71 Mbps (VLAN+Ethernet+FCS+preamble+IFG)
100BASE-T1 : utilization=21.71%  serialization= 99.36 us  store-fwd 1-hop>=198.72 us  +3 queued>=496.80 us
1000BASE-T1: utilization= 2.17%  serialization=  9.94 us  store-fwd 1-hop>= 19.87 us  +3 queued>= 49.68 us

== 4. PCP -> traffic class mapping (example) ==
PCP=5 -> radar raw / video
PCP=6 -> gPTP + control
PCP=0 -> best effort diagnostics
PCP=7 -> network control
```

输出里的几个关键点：

- 帧头 hex 中 `8100` 是 TPID，`A064` 是 TCI（PCP=5 → bits[15:13]=101，VID=100=0x064）；解析器能同时验证 `tagged/pcp/vid` 和 FCS。
- 改 payload 一位后 FCS 校验失败，说明 MAC 会丢帧；VLAN 解析器自己也要检查 TPID 和长度，不能对未打标签的帧硬解。
- 1522 B 是 802.1Q 下的最大 L2 帧（无前导码/FCS 之外的扩展）；QinQ 会到 1526 B，交换机必须支持对应 max frame。
- 100BASE-T1 下 20.97 Mbps 流只占 21.71%，但 3 帧排队就能把单跳延迟推到约 0.5 ms；1G 下则约 50 µs。评估 TSN 窗口时要把这个量级放进预算。

## 踩雷集锦

1. **错误直觉：车载以太网就是普通 1000BASE-T 换个车规 RJ45 接头** → **正确认识**：100BASE-T1/1000BASE-T1 是单对双绞线、PAM3、全双工回声消除、车内短距，PHY 与办公室 4 对线 PHY 不兼容。实验室直连办公室网卡不会 link，需要 T1 Media Converter 或 T1 交换机端口。
2. **错误直觉：VLAN 标签是 IP 层的事，MTU 设 1500 就完了** → **正确认识**：802.1Q 标签在 L2，4 字节使 L2 最大帧从 1518 变 1522；Linux 的 `mtu 1500` 只管 L3 payload。交换机/网卡 max frame 不够会丢大包，VLAN 子接口/端口允许列表没配好则帧直接被过滤。
3. **错误直觉：组播/广播流量不大，随便发** → **正确认识**：SOME/IP-SD、ARP、未知单播在交换机里可能泛洪到所有端口；100 Mbps 链路上一次组播风暴就能占满队列，雷达帧延迟抖动飙升。要用 VLAN 隔离、IGMP snooping/风暴抑制、每流监管（802.1Qci）并监控端口计数器。
4. **错误直觉：gPTP 开了就能做到亚微秒，软件打时间戳也一样** → **正确认识**：精度取决于时间戳点和链路；应用层/软件时间戳有几十 µs 级抖动，Qbv 时间窗和多传感器融合会被破坏。要确认 PHY/MAC/驱动支持硬件时间戳，并实测 offset/jitter，而不是只看协议开关。
5. **错误直觉：DoIP 端口 13400 能通，雷达数据也可以走 DoIP** → **正确认识**：DoIP 是 ISO 13400-2 的诊断传输（UDS over IP），面向发现/路由激活/诊断消息；雷达原始流/点云应走专用流（SOME/IP、DDS 或自定义 UDP），并和诊断流量分 VLAN/队列，避免诊断突发干扰实时链路。

## 进阶：再往深一层

- **Qbv 时间表怎么排**：先算每个流量类的最大帧长、周期和截止时间，再决定窗口长度与 guard band；窗口太短会让最大帧跨窗，太长会浪费带宽。用交换机的 GCL 配置工具或 `tc-taprio`（需网卡/驱动支持，属 `guided` 范畴）做实验，但最终要在目标硬件上测抖动。
- **帧抢占（802.1Qbu/802.3br）**：允许高优先级帧打断正在发送的长帧，降低高优先级等待；需要 MAC/PHY 和交换机端到端支持，且会增加分片/重组复杂度。
- **gPTP 多跳与交换机驻留时间**：普通交换机转发会引入可变驻留时间，transparent clock 会把驻留时间写进 correctionField；如果交换机不支持，跨多跳的精度会随排队抖动恶化。
- **Linux 侧工具链**：`ip link` 配置 VLAN 子接口、`tc` 配置队列/整形、`ethtool` 查链路和硬件时间戳能力、`ptp4l`/`phc2sys` 跑 gPTP；这些命令是否可用取决于内核配置和网卡驱动，建议在目标板上逐项验证并记录版本（本章不把未实测命令当保证）。
- **与 SOME/IP、DDS 的取舍**：SOME/IP 适合 AUTOSAR 服务化架构和诊断/控制；DDS 在自动驾驶域控中常用于高吞吐发布订阅。雷达原始数据走哪种，要看带宽、延迟、序列化和工具链支持，不要只看“车载常用”。

## 动手练习

1. 运行 `19_vlan_frame.py`，把 `vid=100` 改成 `vid=4094`、`pcp=7`，检查 TCI 和解析结果；再尝试 `vid=4095`，解释为什么标准不允许。
2. 把 payload 从 15 B 改成 1200 B，重新构造帧并观察 FCS、L2 长度；再计算未打标签、802.1Q、QinQ 三种情况下的 wire size。
3. 修改 `bandwidth_latency()` 里的 `payload_b` 为 256、1200、1500，记录 wire rate 和 100BASE-T1 利用率；解释为什么小包更容易打满链路。
4. 把排队帧数从 3 改成 10，重算 100BASE-T1 的单跳延迟下界；再讨论 Qbv 窗口/guard band 应该如何设置才能容纳这个最大帧。
5. 给脚本加一个解析函数：输入一个未打标签的帧，要求返回 `tagged=False` 并打印 EtherType；再输入一个被截断的帧，要求抛出明确错误。思考 VLAN 驱动在收包路径上应该在哪一步做这个检查。

## 本章重点整理

- 车载 T1 以太网是单对双绞线、全双工（回声消除）、点对点短距，PHY 与办公室 4 对线 RJ45 PHY 不兼容；MAC 负责帧/FCS，PHY 负责编码/链路。
- 802.1Q 标签 4 字节：TPID `0x8100` + TCI（PCP/DEI/VID）；标签在 L2，MTU 1500 下 L2 最大帧为 1522 B（QinQ 1526 B）。
- 带宽估算要加上 VLAN/以太网头、FCS、前导码/SFD 和 IFG；小包固定开销占比高，更容易打满链路。
- 延迟 = 串行化 + 交换机存储转发 + 排队 + PHY/MAC + 端侧调度；不要把单帧串行化时间当成端到端延迟。
- TSN 用 802.1Qbv 时间窗、802.1AS gPTP、Qav/Qci/Qbu 等机制提供有界延迟/抖动；它们依赖统一的硬件时间基准和正确的 VLAN/队列配置。
- DoIP 是 UDS 诊断 over IP（端口 13400），SOME/IP 是面向服务通信（16 字节头、SD 组播 30490）；雷达数据流应与诊断/组播流量隔离。
- gPTP 精度取决于时间戳点：硬件时间戳通常能到亚微秒量级，软件时间戳常有几十 µs 级抖动；必须实测而不是假设。

## 自我检核

- [ ] 不看笔记，能画出 802.1Q 标签在 Ethernet 帧中的位置，并说出 TPID/PCP/DEI/VID 各占多少位。
- [ ] 能解释 100BASE-T1 与 100BASE-TX/1000BASE-T 在线对、距离、连接器和 PHY 上的差别，为什么不能直接直连办公室网卡。
- [ ] 给定 payload 大小和帧率，能算出 VLAN 帧的 L2 大小、线上字节数和 100BASE-T1 的利用率，并说明条件。
- [ ] 能解释存储转发与直通、Qbv 与 Qav 的取舍，以及为什么 TSN 离不开 gPTP。
- [ ] 能说清 DoIP 和 SOME/IP 各自的用途、典型端口/报文结构，以及为什么雷达原始流不应走 DoIP。
- [ ] 如果域控收不到雷达帧，你会按什么顺序检查 VLAN 配置、交换机端口统计、MTU/max frame、PCP 队列和镜像端口？
- [ ] 能解释硬件时间戳与软件时间戳的精度差异来源，以及如何验证系统实际达到的 gPTP offset/jitter。

## 延伸阅读

- **[IEEE 802.1 TSN 标准与项目页](https://www.ieee802.org/1/pages/tsn.html)** — 读哪里：TSN 标准列表与 802.1Qbv/802.1AS/802.1Qav 的说明入口；学什么：时间同步、门控调度、帧抢占各自解决什么问题；关联：本章 TSN 概览的标准来源，后续做调度设计时按标准条款核对。
- **[IEEE 802.3bw（100BASE-T1）项目页](https://www.ieee802.org/3/bw/)** — 读哪里：项目目标、PHY 需求与标准文档入口；学什么：100BASE-T1 单对线、全双工、PAM3 的规范背景；关联：理解本章“T1 不是办公室 PHY”的物理层依据。
- **[IEEE 802.3bp（1000BASE-T1）项目页](https://www.ieee802.org/3/bp/)** — 读哪里：1000BASE-T1 的目标与 PHY 规范入口；学什么：1 Gbps 单对线车载链路的约束与演进；关联：域控骨干/交换机上行选型时对照。
- **[Linux Kernel Documentation — Timestamping](https://docs.kernel.org/networking/timestamping.html)** — 读哪里：`SO_TIMESTAMPING` 的硬件/软件时间戳选项与语义；学什么：Linux 如何把网卡/PHY 时间戳交给 PTP 守护进程，软件时间戳为何抖动大；关联：本章 gPTP 精度与硬件时间戳讨论的内核接口。
- **Kirsten Matheus & Thomas Königseder《Automotive Ethernet》（Cambridge University Press）** — 读哪里：车载以太网物理层、100BASE-T1/1000BASE-T1、交换机与时间同步章节；学什么：把车载以太网从需求到物理层/协议层的完整工程脉络；关联：本章 T1、VLAN、TSN 与车载网络架构的系统化背景。

车载以太网解决的是“把数据送出去”和“网络里谁先走、几点走”的问题；下一章回到雷达 SoC 内部：从 ADC 到跟踪的整条采集流水线如何与采集、DMA、处理预算和时间戳配合。

→ [Ch 20 雷达数据采集流水线](./20-radar-data-acquisition-pipeline.md)
