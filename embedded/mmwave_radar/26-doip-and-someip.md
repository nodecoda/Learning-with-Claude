# Ch 26 — DoIP 与 SOME/IP

> **目标**：理解车载以太网上的两类通信：DoIP（Diagnostics over IP，ISO 13400-2）怎样承载 UDS 诊断，SOME/IP 与 SOME/IP-SD 怎样做面向服务的请求/响应、通知与服务发现；能用 Python 构造/解析 DoIP 头部与诊断消息、在 TCP loopback 上验证流式重组、解析/构造 SOME/IP 与 SD 报文，并知道 CAN、DoIP、SOME/IP、DDS、gRPC 的适用边界。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4，脚本只用标准库 `socket`/`struct`/`threading`）。DoIP TCP 演示绑定 `127.0.0.1` 的临时端口，不占用标准端口 `13400`；SOME/IP-SD 只构造/解析报文，**未在真实多播网络发送**。TLS、多节点网络、交换机 VLAN/TSN、真实 SOME/IP 中间件、SOME/IP-TP 标为 `guided`/未实测。

## 为什么需要这个？

CAN/CAN FD 适合控制与诊断，但带宽和拓扑有上限：整车 OTA、雷达原始/高密度目标数据、域控之间的服务调用、以及诊断大数据（日志、标定、刷写）都需要更高的吞吐。车载以太网（100BASE-T1/1000BASE-T1，见 Ch 19）把链路带到 100 Mbit/s 或 1 Gbit/s，但链路只解决“怎么传 bit”，还需要上层协议回答：

- **诊断怎么过以太网？** 传统 UDS 跑在 CAN + ISO-TP 上；换了以太网，需要新的传输/寻址/发现机制——这就是 DoIP（ISO 13400-2）。它把 UDS 报文装进 TCP 流，用逻辑地址（Tester/Entity）与路由激活管理连接。
- **域控之间怎么调服务？** 传统 CAN 是“按 ID 广播信号”；在面向服务架构（SOA）里，ADAS 域控、雷达、网关、云端代理之间更像“客户端调用服务/订阅事件”。SOME/IP（Scalable service-Oriented MiddlewarE over IP）提供方法调用（method）、事件（event）、字段（field）与服务发现（SD），是 AUTOSAR 生态里的常见选择。
- **什么时候不用 SOME/IP？** 高频率、多对多、带丰富 QoS 的发布订阅（如部分 ADAS 感知/融合链路）常用 DDS；研发/云端/非实时接口常用 gRPC/HTTP；车内硬实时控制仍大量使用 CAN/CAN FD。选型错误会让系统复杂度或实时性都不合适。

这一章把“报文层”跑通：DoIP 头为什么有版本取反、长度字段怎么排；SOME/IP 的 length 为什么是 `8+payload` 而不是 `16+payload`；SD 报文里 16 字节的 OfferService 条目和 IPv4 Endpoint 选项长什么样。看懂字节，后面读 Wireshark 抓包、vsomeip 日志或 AUTOSAR 配置才不会玄学。

## 先建立直觉

把三条路并排画出来：

```text
CAN 诊断（Ch 22/23）:
  UDS 22 F1 90  ──ISO-TP(FF/CF/FC)──►  CAN 帧 8B  ──►  CAN 总线

DoIP over Ethernet（ISO 13400-2）:
  UDP 13400: 车辆识别请求/应答（广播/多播发现，车端回 VIN/EID/GID）
  TCP 13400: RoutingActivationRequest → Response(0x10)
             DiagnosticMessage(SA=0x0E80, TA=0x2001, UDS=22 F1 90) → ACK
             DiagnosticMessage(SA=0x2001, TA=0x0E80, UDS=62 F1 90 ...)
  读法: TCP 是字节流，DoIP 的 8B 头（含 4B payload length）负责切帧；
        DoIP 里直接放 UDS，不需要 ISO-TP（大报文靠 TCP 分段 + DoIP 长度）

SOME/IP（面向服务，UDP/TCP）:
  [16B header: message ID | length | request ID | proto | iface | type | ret]
  REQUEST(method) → RESPONSE/ERROR；NOTIFICATION(event) 单向推送
  服务发现（SOME/IP-SD）: UDP 30490 多播 224.224.224.245
      OfferService(service/instance/TTL) + IPv4 Endpoint option(IP/port/proto)
      客户端据 TTL 缓存服务位置，过期重新发现；订阅 eventgroup 另有条目
```

三条路的“地址”概念完全不同：

- CAN 用 11/29-bit 帧 ID，ISO-TP 再配一对请求/响应 ID。
- DoIP 用逻辑地址 `SA/TA`（2 字节）+ `RoutingActivation` 绑定来源地址；TCP 连接本身也有 IP/端口。
- SOME/IP 用 `Service ID + Instance ID + Method/Event ID`，通过 SD 把“服务实例”映射到 IP 端点（option 里带地址和端口）。

## 底层机制：它是怎么运作的？

### DoIP：UDS over TCP/IP

#### 通用头与消息类型

DoIP 通用头固定 8 字节（大端）：

```text
 0               1               2               3
+---------------+---------------+---------------+---------------+
| protocol ver  | inverse ver   |        payload type (2B)      |
+---------------+---------------+---------------+---------------+
|                    payload length (4B, 大端)                   |
+---------------------------------------------------------------+
|                    payload (0..N 字节)                         |
```

- `protocol version=0x02`，`inverse=0xFD`（`0x02 ^ 0xFF = 0xFD`）。接收端同时校验两者，能尽早发现版本/字节序错位；本脚本固定这组值，其他版本/安全扩展按 ISO 13400-2 与项目实现核对。
- `payload type` 常见取值：

| 值 | 名称 | 方向/用途 | Payload 要点 |
|---|---|---|---|
| `0x0001` | VehicleIdentificationRequest | Tester → 网络（UDP） | 空；广播/多播发现车辆 |
| `0x0002/0x0003` | VehicleIdentificationRequestWithEID/VIN | Tester → 网络 | 按 EID/VIN 定向查询 |
| `0x0004` | VehicleAnnouncement/Response | 车端 → Tester | VIN(17B，不足补/截断按规范) + EID(6B)+GID(6B)+FurtherAction(1B)+SyncStatus(1B) |
| `0x0005` | RoutingActivationRequest | Tester → 车端（TCP） | SourceAddress(2B)+ActivationType(1B)+Reserved(4B)（OEM 特定类型可追加 4B） |
| `0x0006` | RoutingActivationResponse | 车端 → Tester | TesterAddress(2B)+EntityAddress(2B)+ResponseCode(1B)+Reserved(4B)+OEM(4B) |
| `0x0007/0x0008` | AliveCheckRequest/Response | 双向 | 检测连接活性 |
| `0x8001` | DiagnosticMessage | 双向 | SourceAddress(2B)+TargetAddress(2B)+UDS 数据 |
| `0x8002` | DiagnosticMessagePositiveAck | 接收方 → 发送方 | SA(2B)+TA(2B)+AckCode(1B)；`0x00` 成功 |
| `0x8003` | DiagnosticMessageNegativeAck | 接收方 → 发送方 | SA(2B)+TA(2B)+NackCode(1B) |

- **端口**：UDP/TCP 默认 `13400`。UDP 用于车辆发现/公告；**诊断会话走 TCP**：先 RoutingActivation，再 DiagnosticMessage。不要把 RoutingActivation 发到 UDP，也不要在没激活路由时直接发诊断消息（车端通常回 NACK/拒绝）。
- **TCP 是字节流**：一次 `recv()` 可能只拿到半个 DoIP 头或半条消息；必须按“读满 8B 头 → 解析 length → 读满 payload”重组。脚本 `recv_doip_frame()` 演示了这一点，并故意把 RoutingActivation 请求拆成 5B + 10B 两次发送。
- **大报文**：DoIP 的 4B `payload length` 理论上很大，实际受 TCP 缓冲、ECU 内存、DoIP 实体实现上限与 MTU 影响；接收端必须有长度上限检查（脚本设 16 MiB 保护），不能拿不可信长度直接 `malloc`。
- **安全**：ISO 13400-2:2019 起包含 TLS 等安全扩展（证书、双向认证、访问策略），OEM 还会叠加 IPsec、VLAN 隔离、诊断防火墙与激活线/车辆状态条件。本章脚本只做明文 DoIP 报文，**不涉及 TLS 握手/证书配置**；量产部署细节需按标准与项目规范核对（未实测）。

#### 为什么 DoIP 里不需要 ISO-TP

ISO-TP 是为 8 字节 CAN 帧设计的分段/流控层。DoIP 运行在 TCP 上：TCP 自己提供按序、可靠、重传与字节流重组；DoIP 头再给出消息边界和长度。所以 DoIP 的 DiagnosticMessage 直接携带 UDS（例如 `22 F1 90`），不需要 FF/CF/FC。反过来说，DoIP 也不是“CAN 诊断的透明网桥”：逻辑地址、路由激活、ACK/NACK、TCP 连接管理和超时都要单独处理。

#### 路由激活与诊断事务

```text
Tester                                   DoIP Entity（雷达 ECU / 网关）
  │ TCP connect  <vehicle-ip>:13400             │
  │ ── RoutingActivationRequest(SA=0x0E80) ────►│  校验来源地址/激活类型/连接数/车辆状态
  │ ◄── RoutingActivationResponse(code=0x10) ───│  0x10: Routing successfully activated
  │ ── DiagnosticMessage(SA=0x0E80,TA=0x2001,  │
  │       UDS=22 F1 90) ───────────────────────►│
  │ ◄── PositiveAck(SA=0x0E80,TA=0x2001,0x00) ──│  先确认收到
  │ ◄── DiagnosticMessage(SA=0x2001,TA=0x0E80,  │
  │       UDS=62 F1 90 + VIN) ──────────────────│  再返回 UDS 响应
```

注意 ACK 的方向与字段：诊断消息的接收方先回 PositiveAck（或 NegativeAck），但该 ACK 表示“DoIP 层收到报文”，**不代表 UDS 服务成功**；UDS 的正/负响应是随后的另一条 `0x8001` DiagnosticMessage。诊断仪不能拿 ACK 当 UDS 响应，也不能在收到 ACK 后就认为事务结束。

### SOME/IP：面向服务的报文

#### 头部 16 字节

SOME/IP 头固定 16 字节，全部大端：

```text
 0                   1                   2                   3
+-------------------+-------------------+-------------------+-------------------+
|                       Message ID (4B: Service ID 16 | Method ID 16)          |
+-------------------+-------------------+-------------------+-------------------+
|                       Length (4B: = 8 + payload length, 不含前 8B)            |
+-------------------+-------------------+-------------------+-------------------+
|                       Request ID (4B: Client ID 16 | Session ID 16)           |
+-------------------+-------------------+-------------------+-------------------+
| Protocol(1B)=1 | Interface(1B) | Message Type(1B) | Return Code(1B)         |
+-------------------+-------------------+-------------------+-------------------+
|                              Payload (0..N 字节)                              |
+-------------------------------------------------------------------------------+
```

最常被写错的是 `Length`：它是**从 Request ID 开始的字节数**，即 `8 + payload_len`，不是 `16 + payload_len`，也不包括前 8 字节（Message ID + Length 本身）。脚本 `someip_pack()` 用 `length = 8 + len(payload)`，解析时校验 `len(data) == 8 + length`（因为总长 = 8B 前半头 + length 字节）。

消息类型：

| 值 | 名称 | 语义 |
|---|---|---|
| `0x00` | REQUEST | 需要响应的方法调用 |
| `0x01` | REQUEST_NO_RETURN | 发出去不管响应（fire-and-forget） |
| `0x02` | NOTIFICATION | 事件/通知（单向推送） |
| `0x80` | RESPONSE | 对 REQUEST 的正响应 |
| `0x81` | ERROR | 对 REQUEST 的错误响应，`Return Code` 说明原因 |

Return Code 常见值：`0x00` OK、`0x01` Not OK、`0x02` UnknownService、`0x03` UnknownMethod、`0x04` NotReady 等（值域随规范版本扩充，解析时按规范表处理未知值）。响应/错误的消息 ID 与 Request ID 通常复用原请求的 Message ID 与 Request ID，便于匹配。

#### 序列化：大端、紧凑、由接口约定

脚本的雷达目标结构体：

```python
def encode_radar_target(target_id, distance_m, azimuth_deg, velocity_mps, flags):
    return struct.pack(">HfhhB", target_id, distance_m,
                       int(round(azimuth_deg * 100)),
                       int(round(velocity_mps * 100)), flags)
```

字段依次是 `uint16 target_id` + `float32 distance_m` + `int16 azimuth(0.01°)` + `int16 velocity(0.01 m/s)` + `uint8 flags`，共 11 字节。`struct` 的 `>` 表示大端且不插对齐填充；相机/雷达的浮点用 `float32` 会有精度误差（脚本回读 12.51 是二进制 float32 的近似值），展示目标字段的量化与精度决定要在 IDL 里写清楚。

SOME/IP 的序列化规则要点（以规范与你们 IDL 为准）：

- 基本类型大端；结构体按字段顺序序列化。**不要假设某种自动 padding**：有些工具链/IDL 会对齐或加填充，通信双方的序列化配置必须来自同一份 IDL/ARXML。
- 字符串/数组/变长字段用长度前缀（`uint32` 等，是否带终止符、长度是字节还是元素个数，由规范与 IDL 决定）；本 demo 只用定长结构体，不涉及字符串。
- 字段（field）是 getter/setter/notification 的组合，通知事件也用 NOTIFICATION；事件有 Event ID，订阅通过 SD 的 eventgroup 完成，不是“发个请求就自动订阅”。
- 传输层：SOME/IP 常见跑 UDP，也可按项目选择 TCP；UDP 下大消息涉及分片或 SOME/IP-TP，TCP 下是字节流需要长度切帧。本 demo 只做单报文构造/解析，没有真实传输。

#### SOME/IP-SD：服务发现

SOME/IP-SD 不是“另一个 RPC 服务”，而是一条特殊的 SOME/IP 通知：服务 `0xFFFF`、方法 `0x8100`、Message Type `NOTIFICATION`，默认 UDP 端口 `30490`，多播地址 `224.224.224.245`。它的 payload 结构：

```text
| flags(1B) | reserved(3B) | entries length(4B) | entries ... | options length(4B) | options ... |
flags: bit7=Reboot, bit6=Unicast（还有显式初始化等位）
OfferService entry (16B):
  type=0x01 | idx_1st_opt | idx_2nd_opt | #options(高4位 first, 低4位 second)
  | Service ID(2B) | Instance ID(2B) | Major Version(1B) | TTL(3B) | Minor Version(4B)
IPv4 Endpoint option (11B):
  length=0x09 | type=0x04 | reserved(1B) | IPv4(4B) | reserved(1B) | L4 proto(1B: 0x11 UDP/0x06 TCP) | port(2B)
```

- 服务端周期/启动时发 OfferService，客户端缓存 `(service, instance) → (endpoint, TTL)`；TTL 过期后要重新发现。`Reboot` 标志告诉接收者“我重启过，清掉旧缓存”；`Unicast` 标志影响应答方式。
- 其他条目：`0x06` SubscribeEventgroup、`0x07` SubscribeEventgroupAck；它们也是 16 字节条目，但字段布局与 OfferService 不同（含 Reserved/Counter/Eventgroup ID）。本章脚本只构造/解析 OfferService + IPv4 Endpoint，订阅条目按同一思路扩展（`guided`）。
- **安全边界**：SOME/IP-SD 默认没有认证，多播域里任何节点都能伪造 OfferService 或订阅；量产要考虑 VLAN 隔离、IPsec/TLS、服务端授权、SD 报文速率限制与异常检测。加密/认证不会由 SD 自动提供，应用层/平台层要设计。

## 跑脚本：DoIP 与 SOME/IP 实测

脚本在 `embedded/mmwave_radar/code/26_doip_someip.py`：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/mmwave_radar/code/26_doip_someip.py
```

**实测输出**（2026-12-23，本机 `.scratch/radar-env`，Python 3.14.4）：

```text
== DoIP header / UDP 消息构造与解析 ==
vehicle id request: 02 fd 00 01 00 00 00 00 -> VehicleIdentificationRequest len=0
announcement frame len=39 type=VehicleAnnouncement/Response payload_len=31
  parsed: {'vin': 'LSVAM4187C2184321', 'eid': '00 11 22 33 44 55', 'gid': '66 77 88 99 aa bb', 'further_action': 0, 'sync_status': 0}
routing activation req (15B): 02 fd 00 05 00 00 00 07 0e 80 00 00 00 00 00
bad inverse byte: protocol version/inverse mismatch: 02 00
truncated frame: length mismatch: header=31 actual_payload=30
little-endian length would read 520093696 (>16MiB guard -> reject)

== DoIP over TCP loopback（临时端口；标准端口 13400/TCP）==
sent routing activation in 2 TCP writes (5B+10B)
routing activation response: tester=0x0E80 entity=0x2001 code=0x10
ack: DiagnosticMessagePositiveAck sa=0x0E80 ta=0x2001 code=0x00
diag resp: DiagnosticMessage src=0x2001 tgt=0x0E80 uds=62 f1 90... (20B)
server parsed: activation_src=0x0E80 atype=0x00 diag_uds=22 f1 90

== SOME/IP method request / response / error ==
request bytes (27B): 12 34 00 01 00 00 00 13 00 01 00 01 01 01 00 00 00 07 41 48 00 00 fe bb 00 d2 05
parsed: service=0x1234 method=0x0001 client=0x0001 session=0x0001 type=REQUEST length=19 (=8+11)
target: id=7 dist=12.50m az=-3.25deg vel=2.10m/s flags=0x05
response: type=RESPONSE return=0x00(OK) target id=7 dist=12.51m vel=2.12m/s
error: type=ERROR return=0x03(UnknownMethod) payload=0B
truncated message: length mismatch: header length=19, total=26B
byte order: big-endian float32=12.50 vs little-endian misread=2.592e-41

== SOME/IP-SD OfferService（UDP 30490 多播 224.224.224.245）==
sd frame len=55 service=0xFFFF method=0x8100 type=NOTIFICATION
sd payload hex: c0 00 00 00 00 00 00 10 01 00 00 10 12 34 00 01 01 00 00 03 00 00 00 00 00 00 00 0b 09 04 00 c0 a8 01 0a 00 11 77 25
parsed: flags=0xC0 reboot=True unicast=True
  offer: service=0x1234 instance=0x0001 major=1 minor=0 ttl=3s options=1/0
  endpoint: UDP 192.168.1.10:30501
```

逐块读：

1. **DoIP 头**：`02 fd 00 01 00 00 00 00` = version 2、inverse 0xFD、type 0x0001、length 0；车辆公告 8B 头 + 31B payload = 39B，payload 里 VIN 17B、EID 6B、GID 6B、FurtherAction 1B、SyncStatus 1B。RoutingActivation 请求 8+7=15B，payload `0e 80 00 00 00 00 00` = SA=0x0E80、type 0、reserved 4B。
2. **负例**：改坏 inverse 字节（`02 00`）被拒；截断 1B 被长度校验拒；把 length 用小端读会得到 520093696（0x1F000000 量级），说明小端解析会把一条 39B 报文误判成几百 MB 的巨型 payload，必须有保护上限与版本/长度校验。
3. **TCP loopback**：客户端把 15B 的 RoutingActivation 请求拆成 5B + 10B 两次 `sendall`，服务端按 8B 头 + length 读满；响应 code=0x10；随后 `22 F1 90` 收到 PositiveAck（SA/TA 回显请求方与车端）与最终 DiagnosticMessage（SA=0x2001、TA=0x0E80、UDS 20B）。
4. **SOME/IP**：27B 请求 = 16B 头 + 11B target；`length=0x13=19`（8+11）。Message ID `0x12340001` 拆成 service 0x1234/method 0x0001；Request ID `0x00010001` 拆成 client 1/session 1。响应/错误复用 Message ID 与 Request ID；错误 `return=0x03` 表示 UnknownMethod。
5. **负例**：截断 1B 后 `len(data) != 8 + length` 被拒；把 float32 的 4 字节 `41 48 00 00` 当小端读得到 `2.592e-41`，与正确的 12.50 天差地别。
6. **SD**：总长 55B（16B SOME/IP 头 + 39B SD payload）；SD payload 前 4B flags=`c0`（Reboot+Unicast）+ 3B reserved，entries length=0x10（16B OfferService），options length=0x0b（11B）；OfferService 的 #options 字节 `0x10` 表示 1 个 first option；IPv4 Endpoint 解析出 `UDP 192.168.1.10:30501`。

## 对比与取舍

### 诊断：DoIP vs CAN UDS

| 维度 | UDS over CAN + ISO-TP | UDS over DoIP（ISO 13400-2） |
|---|---|---|
| 链路 | CAN/CAN FD，8/64B 帧 | 车载以太网（100/1000BASE-T1） |
| 分段/流控 | ISO-TP FF/CF/FC、BS/STmin、12/32-bit 长度 | TCP 可靠流 + 4B DoIP length；无 ISO-TP |
| 发现/寻址 | CAN ID 对（0x7E0/0x7E8）、物理/功能寻址 | UDP 13400 发现 + 逻辑地址 SA/TA + RoutingActivation |
| 吞吐 | 经典 CAN 约 1 Mbit/s，FD 数据段数 Mbit/s | 100 Mbit/s / 1 Gbit/s，适合 OTA/大日志/刷写 |
| 连接与超时 | CAN 无连接；N_Bs/N_Cr + P2/P2* | TCP 连接、AliveCheck、路由激活、P2/P2*、DoIP ACK/NACK |
| 安全 | 网关/诊断防火墙、CAN 网络隔离 | 可选 TLS、IPsec、VLAN、访问控制（项目定义；本章脚本未含 TLS） |
| 典型场景 | 发动机/底盘/车身诊断、雷达 ECU 常规诊断 | 域控/网关/中央计算、OTA、大数据量诊断与刷写 |

### 服务通信：SOME/IP、DDS、gRPC

| 维度 | SOME/IP / SOME/IP-SD | DDS | gRPC |
|---|---|---|---|
| 模型 | method request/response、event、field；SD 发现 | 以发布/订阅为主，rich QoS（reliability/deadline/ownership 等） | RPC（HTTP/2 + Protobuf），支持流式 |
| 发现 | SOME/IP-SD（UDP 30490 多播，Offer/Subscribe + TTL） | 内置发现（SPDP/SEDP），可配置 | 通常靠服务注册/DNS/配置，不是车载局域网发现重点 |
| 实时/QoS | 轻量，QoS 依赖传输层/项目实现 | 原生 QoS 丰富，常用于 ADAS/机器人/分布式实时 | 面向服务/云/跨语言，非确定性实时通常不是强项 |
| 生态 | AUTOSAR Classic/Adaptive、vsomeip 等 | 多种厂商实现，车载/工业/机器人 | 云原生、调试/开发接口、跨语言 |
| 安全 | 协议本身无认证；靠 VLAN/IPsec/TLS/SecOC 等 | 取决实现与安全插件（DDS Security） | TLS、认证拦截器，成熟但开销/栈不同 |
| 典型场景 | 车内 ECU 服务调用、事件通知、AUTOSAR SOA | 感知/融合/多对多实时分布、QoS 敏感数据流 | 研发/云端/诊断工具接口、非硬实时服务 |

### 什么时候用 CAN，什么时候用以太网

| 需求 | 首选 | 理由 |
|---|---|---|
| 10–100 Hz 周期控制信号、故障码、简单诊断 | CAN / CAN FD | 成本低、成熟、总线仲裁可保证高优先级延迟；雷达目标列表/诊断足够 |
| 大参数标定、大数据量诊断、整车 OTA | 车载以太网 + DoIP | 吞吐高几个数量级，TCP 可靠传输，DoIP 直接承载 UDS |
| 域控之间服务调用、事件订阅 | SOME/IP（或按架构选 DDS） | 服务发现/序列化/方法事件模型；带宽与拓扑适合 SOA |
| 高频多对多感知数据、QoS 严格 | DDS 或专用高速链路（Ch 18/33） | DDS QoS/发现成熟；雷达原始 ADC/点云可能走 LVDS/CSI-2/专用以太网 |
| 混合架构 | 网关（CAN ↔ Ethernet） | 网关做协议转换（UDS 路由、信号到服务）、安全隔离与速率适配 |

## 踩雷集锦

- **错误直觉：DoIP 和 SOME/IP 都是“车载以太网”，端口和用法可以混着配。**
  正确认识：DoIP 用 `13400`（UDP 发现、TCP 诊断），SOME/IP-SD 用 UDP `30490` 多播 `224.224.224.245`，SOME/IP 服务端点由 SD 的 IPv4 Endpoint option 指定（脚本示例 30501）。RoutingActivation 走 TCP 且必须在发诊断消息前完成；把它发到 UDP、或把 SOME/IP SD 发到 13400，都不会工作。
- **错误直觉：网络字节序是“一般大端”，但结构体字段/整型按主机字节序也行。**
  正确认识：DoIP 与 SOME/IP 都是大端（network byte order）。把小端解析用在 length 上，39B 的 DoIP 帧会被读成 520093696；把 SOME/IP 的 float32 反向后 12.50 变成 `2.592e-41`。Python 用 `struct` 的 `>`，C 用 `htons/htonl/ntohl/ntohs` 或统一序列化库；混合架构里每个字段都按 IDL 对齐。
- **错误直觉：SOME/IP-SD 多播就是“找到服务”，发出去总会有人回；TTL/网卡无所谓。**
  正确认识：SD 是带 TTL 的缓存与刷新机制，TTL 过期后端点失效；多播要绑定正确网卡/接口、VLAN 与组播组，容器/多网卡环境下常常发错接口或收不到。SD 默认无认证，必须考虑伪造 Offer/Subscribe 与风暴防护；测试多播的脚本本机未实测（`guided`）。
- **错误直觉：TCP 收到一次 `recv` 就是一条完整消息；UDP 大消息靠 IP 自动分片没问题。**
  正确认识：TCP 是字节流，必须按 DoIP 8B 头 + length（或 SOME/IP 16B 头 + length）读满/拆包；`recv(4096)` 可能拿到半条或两条拼在一起。UDP 超过路径 MTU 会触发 IP 分片，丢一个分片整条丢失；SOME/IP 大消息要么走 TCP，要么用 SOME/IP-TP 分段（并注意接收端重组缓冲与超时）。脚本的 loopback 只验证了 TCP 半包重组与内存解析，没有验证真实 MTU/分片。
- **错误直觉：SOME/IP 是完整的 RPC 框架，自带重试、超时、安全、服务治理。**
  正确认识：SOME/IP 只是报文协议 + SD 发现；没有内置认证/加密、没有自动重试/熔断/限流、UDP 上不保证可靠。可靠传输、超时重试、会话/请求 ID 复用、事件组订阅、服务版本兼容、安全（TLS/IPsec/SecOC）需要应用/中间件/平台层自己设计。把 SOME/IP 当“车内的 gRPC 全家桶”会在异常处理与安全审计时踩坑。

## 进阶：再往深一层

- **SOME/IP-TP 与 MTU**：SOME/IP 大 payload 在 UDP 上可用 SOME/IP-TP 分段（Message Type 带 TP 标志，payload 中有 TP 头：offset、more segments 等），接收端按 offset 重组；或者项目选择 SOME/IP over TCP，靠 TCP 字节流 + 头长度切帧。两者对接收缓冲、乱序/超时/重复段处理要求不同；本章脚本未实现 TP。
- **SOME/IP-SD 的订阅与事件组**：Eventgroup 订阅用 `0x06 SubscribeEventgroup`（含 Service/Instance/Eventgroup、TTL、Counter 等）与 `0x07 SubscribeEventgroupAck`；服务端按订阅列表推送 NOTIFICATION。事件组还涉及 initial events（订阅后先推一批当前值）、多播/单播端点选项、TTL 续订与故障恢复；读 AUTOSAR SOME/IP-SD 规范与 vsomeip 实现可对照。
- **车辆发现与诊断路由**：DoIP 的车辆识别/公告、AliveCheck、EntityStatus/PowerMode 查询、网关路由（外部测试设备 → 网关 → 车内 ECU）以及 TLS 连接建立；诊断仪可能拿到的是网关逻辑地址，再由网关把 DiagnosticMessage 路由到车内 CAN/以太网 ECU。链路超时、TCP 断线重连、并发诊断连接数限制要在状态机里处理。
- **时间同步与 TSN**：SOME/IP/DoIP 本身不解决时间同步；ADAS 域控常用 gPTP（IEEE 802.1AS）做时间基准，配合 TSN（802.1Qbv 等，见 Ch 19）保障关键流量时延；雷达传感器时间戳与域控融合时间基准要对齐。
- **E2E 与安全**：SOME/IP 服务若承载安全相关数据，常见做法是叠加 AUTOSAR E2E（CRC/计数器/DataID）防丢帧/重复/乱序；车内安全通信用 SecOC（MAC + 新鲜度计数器）或 TLS/IPsec，具体取决于域/链路与 OEM 规范（Ch 28 会继续）。

## 动手练习

1. 修改 `doip_someip.py` 的 `demo_doip_tcp()`，把 DiagnosticMessage 拆成三次 TCP 写入（头 3B、头剩余 5B、payload 分段），确认 `recv_exact` 仍能重组；再把某段用错长度字段，观察服务端抛错。
2. 给 DoIP 增加 `0x0007/0x0008 AliveCheck` 与 `0x8003 NegativeAck` 的构造/解析；在 loopback 服务端对未知目标地址回 NACK（例如 code=0x03），客户端打印 NACK 码。
3. 给 SOME/IP 序列化增加一个变长字段（`uint32 count` + count 个 `float32` 距离数组），约定长度按字节还是按元素，并写解析校验；讨论如果两端对 padding/长度单位理解不同会发生什么。
4. 构造 OfferService 后，把 flags 的 Reboot/Unicast 位、TTL 改成 0 或过期值、options 的 L4 proto 改为 TCP 0x06，解析并解释客户端缓存行为；实现一个简单的“TTL 过期删除服务”的字典。
5. 写一个 `someip_dispatch()`：收到 REQUEST 后按 `(service, method)` 查表，UnknownService→0x02、UnknownMethod→0x03、正常→RESPONSE；再用不同 client/session 并发发 3 个请求，验证 Request ID 能正确匹配响应。
6. （`guided`）在装有 Wireshark 的机器上抓取 loopback/vcan 之外的以太网 SOME/IP 或 DoIP 包（或导入公开 pcap），用 `doip`/`someip` 过滤器查看头部字段；若有多播环境，用 `tcpdump -i <iface> udp port 30490` 看 SD Offer 周期与 TTL（本课环境未做多播实测）。

## 本章重点整理

- DoIP（ISO 13400-2）：UDP/TCP 默认 13400；UDP 用于车辆识别/公告，TCP 用于路由激活（0x0005/0x0006）与诊断消息（0x8001，SA/TA+UDS）及 ACK（0x8002/0x8003）；头部 8B 大端，version=0x02/inverse=0xFD 与 length 必须校验。
- DoIP 在 TCP 上不需要 ISO-TP：TCP 提供字节流与可靠传输，DoIP 头负责消息边界；TLS 是可选安全层（标准/项目相关，本章脚本未实现，TLS 细节未实测）。
- SOME/IP 头 16B 大端：Message ID、Length（=8+payload）、Request ID、Protocol/Interface Version、Message Type、Return Code；REQUEST/RESPONSE/ERROR/NOTIFICATION 与 Return Code 0x03 UnknownMethod 等。
- 序列化按 IDL/规范大端组织，不能假设自动对齐 padding；float32 有精度限制；截断/长度不符必须拒绝。
- SOME/IP-SD：UDP 30490、多播 224.224.224.245；小端无、全大端；flags、16B OfferService（service/instance/major/minor/TTL）、11B IPv4 Endpoint option；SD 无认证，需网络隔离/安全机制。
- 选型：控制/诊断用 CAN/CAN FD；大数据诊断/OTA 用 DoIP；域控服务调用/事件用 SOME/IP（QoS 丰富 pub/sub 可考虑 DDS）；CAN 与以太网通过网关共存，不是简单替代。

## 自我检核

- [ ] 不看笔记，能画出 DoIP 8B 头，并说出 UDP 13400 与 TCP 13400 各承载什么、RoutingActivation 为什么必须在 DiagnosticMessage 之前。
- [ ] 能解释 DoIP ACK 与 UDS 响应的区别，以及 DoIP 为什么不需要 ISO-TP。
- [ ] 能写出 SOME/IP 16B 头的字段与长度关系（length=8+payload），并解释 Message ID/Request ID 如何拆成 service/method/client/session。
- [ ] 能说明 SOME/IP 的 REQUEST/RESPONSE/ERROR/NOTIFICATION 以及 Return Code 的含义；为什么不能把 SOME/IP 当完整 RPC 框架。
- [ ] 能画出 SD 的 OfferService 16B 条目与 IPv4 Endpoint 11B 选项，解释 TTL、Reboot/Unicast 标志的作用。
- [ ] 能说出至少三个误用字节序/长度/端口的现场故障表现，以及如何用十六进制/抓包定位。
- [ ] 能给一个“雷达 ECU + ADAS 域控 + 网关 + OTA”的系统画出 CAN、DoIP、SOME/IP/DDS 的边界，并说出选择理由。

## 延伸阅读

- **ISO 13400-2 — Road vehicles — Diagnostic communication over Internet Protocol (DoIP)（在 ISO 官方目录检索对应年份版本）**
  - **读哪里**：通用头与 payload types、车辆识别/公告、RoutingActivation、DiagnosticMessage 与 ACK/NACK、AliveCheck、安全（2019 版 TLS/访问控制）章节。
  - **能学到什么**：本章 DoIP 报文与路由激活的规范依据；做车端/诊断仪互通时字段、状态码与安全扩展以它和 OEM 规范为准。
  - **前提**：先跑通 `26_doip_someip.py`，并了解 UDS（Ch 22/23）。
- **[AUTOSAR Classic Platform — Specification 文档集（SOME/IP Protocol & SOME/IP-SD、DoIP 相关模块）](https://www.autosar.org/standards/classic-platform/)**
  - **读哪里**：SOME/IP 协议规范（序列化、消息类型、Return Code、TP）与 SD 规范（entries/options、订阅与 TTL）。
  - **能学到什么**：本章手写字节对应的正式规范与 AUTOSAR 模块边界；实现/配置量产中间件时的字段定义。
  - **前提**：先掌握本章 SOME/IP 头与 SD 布局；规范较长，按章节检索。
- **[COVESA vSomeIP](https://github.com/COVESA/vsomeip)**
  - **读哪里**：README、配置示例与 `implementation/` 下的序列化/SD 源码（例如 endpoint、offer/stop offer、事件订阅）。
  - **能学到什么**：一个开源 SOME/IP 实现怎样把 SD、服务注册、事件通知与 socket 收发接起来；对照本章字节布局读源码。
  - **前提**：会 C++、了解本章 SOME/IP 基本概念；GitHub 在本机网络下偶有访问不稳定，源码可按仓库镜像/本地克隆阅读。
- **[Wireshark User's Guide 与内置 DoIP/SOME/IP 解析器](https://www.wireshark.org/docs/)**
  - **读哪里**：Wireshark 抓包/显示过滤器基础，以及 DoIP、SOME/IP、SOME/IP-SD 的解析字段。
  - **能学到什么**：用抓包验证协议字段、定位端口/字节序/长度问题；把本章十六进制输出和解析树一一对应。
  - **前提**：有基础网络抓包概念；需要能运行 Wireshark 或读取 pcap 的环境（本机未实测多播抓包）。
- **[ISO 14229-1:2020 — Unified diagnostic services (UDS) Part 1](https://www.iso.org/standard/72439.html)**
  - **读哪里**：UDS 服务与 NRC、会话/安全访问；DoIP 承载的正是这些请求/响应。
  - **能学到什么**：把 Ch 23 的 UDS 服务放进 DoIP 诊断消息里理解：DoIP 负责传输与寻址，UDS 负责服务语义。
  - **前提**：已理解 Ch 23 的 UDS server/client 与 DoIP 报文。

下一章从“通信与诊断”转向雷达 SoC 自身的健康：BIST 与自检怎样在上电和运行中检查存储器、射频前端与数字逻辑。

→ [Ch 27 BIST 与自检](./27-bist-and-self-test.md)
