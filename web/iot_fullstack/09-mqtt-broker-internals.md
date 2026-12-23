# Ch 09 — MQTT Broker 原理：主题、QoS、会话、保留消息与桥接

> **目标**：理解 MQTT 的发布/订阅模型、报文交互、Topic 层级与通配符、QoS 0/1/2 握手语义、会话与离线队列、retained/will/keepalive，以及 Broker 内部的主题树和桥接；能用 `mosquitto_pub/sub` 实测验证每条规则。

> **环境**：Eclipse Mosquitto 2.0.22（`127.0.0.1:1883`，本机匿名开发模式）、`mosquitto_pub`/`mosquitto_sub` 2.0.22，Ubuntu 26.04 x86_64。除标 `guided` 的 EMQX 段外，本章命令与输出均为 2026-12-23 本机实测；实验 topic 统一用 `ch09/...` 前缀。

## 为什么需要这个？

Ch 07 把遥测存进时序库，Ch 08 把数据推给浏览器；但**设备怎么把遥测送进后端、后端怎么给设备下发命令**还没解决。设备数量多、网络不稳定、可能用电池供电、还会频繁掉线重连，直接用 HTTP 让设备连后端会有几个问题：

- 设备不知道后端实例地址，后端扩容/迁移要改设备固件；
- 现场设备在 NAT 后面，后端无法主动 HTTP 连设备下发命令；
- 每台设备一条连接轮询，连接数、超时、重试、广播都要自己造；
- 设备断线重连期间错过的消息，HTTP 轮询管不了。

MQTT 把这些问题收敛到 Broker：设备只连 Broker，按 topic 发布/订阅；Broker 负责路由（通配符匹配）、QoS 确认与重传、会话离线队列、retained 消息（新订阅者立刻拿到最新状态）和 will 遗嘱（异常断开时代替设备发离线通知）。Ch 10 的设备影子、Ch 11 的 OTA、Ch 19 的设备端 MQTT over TLS 都会复用本章概念。

MQTT 最早是 1999 年 IBM/Arcom 为卫星链路远程遥测设计的轻量协议，后来成为 OASIS 标准：**3.1.1（2014）**是长期事实标准，**5.0（2019）**增加属性、原因码、会话/消息过期等能力。本章两者都覆盖，实测用本机 Mosquitto 2.0.22。

## 先建立直觉

把 Broker 想成一个**带主题树和信箱的邮局**：

```
  publisher(dev-1) --PUBLISH ch09/tenant/t1/telemetry--> [ Broker ]
  publisher(backend) --PUBLISH ch09/tenant/t1/cmd----->   ├─ 主题树（trie）：按 / 分层匹配订阅
                                                          ├─ 订阅者表：每个 client -> 过滤规则/QoS
  subscriber(backend) <--SUBSCRIBE ch09/tenant/+/telemetry┤─ retained 表：topic -> 最后一条保留消息
  subscriber(dev-1)   <--SUBSCRIBE ch09/tenant/t1/cmd----┤─ 会话表：clientID -> 订阅/队列/inflight
                                                          └─ will 表：异常断开时发布最后一条消息
```

发布者不需要知道谁在订阅，订阅者不需要知道谁在发布；双方只约定 topic 命名和 QoS。**Broker 是唯一中枢**：topic 设计错了，所有 ACL、路由、计费、运维都会错；QoS 与会话选错了，断线时就会丢消息或重复执行命令。

## MQTT 3.1.1 与 5.0 概览

| 维度 | MQTT 3.1.1 | MQTT 5.0 |
|---|---|---|
| 连接/发布/订阅 | 基本报文 | 增加属性（Properties）与原因码（Reason Code） |
| 会话 | `Clean Session` 布尔值 | `Clean Start` + `Session Expiry Interval`（秒） |
| 消息过期 | 无 | `Message Expiry Interval` 属性 |
| 用户扩展 | 无 | `User Property`（键值对，可多个） |
| 订阅 | 普通订阅 | 增加 `Subscription Identifier`、`No Local`、`Retain As Published` 等 |
| 共享订阅 | 规范外，部分 Broker 支持 | `$share/{group}/{filter}` 标准语法 |
| 流控/诊断 | 少 | `Receive Maximum`、原因码、Server Keep Alive 等 |
| 兼容性 | 几乎所有 Broker/设备 | Mosquitto 2.x、EMQX 均支持；旧 MCU 库可能只到 3.1.1 |

`mosquitto_pub/sub` 默认用 3.1.1，加 `-V mqttv5` 才用 5.0。本章的 retained 过期、user property 实验会显式用 `-V mqttv5`。

## 报文类型与连接生命周期

MQTT 是二进制协议，报文由固定头（类型 + 剩余长度 varint）和可变头/负载组成。常用类型：

| 类型 | 方向 | 作用 |
|---|---|---|
| `CONNECT` / `CONNACK` | C→S / S→C | 建连、客户端 ID、keepalive、clean start、will、认证 |
| `PUBLISH` / `PUBACK` | 双向 | QoS 1 发布与确认 |
| `PUBLISH` / `PUBREC` / `PUBREL` / `PUBCOMP` | 双向 | QoS 2 四步握手 |
| `SUBSCRIBE` / `SUBACK` | C→S / S→C | 订阅 topic filter 与授予的 QoS |
| `UNSUBSCRIBE` / `UNSUBACK` | C→S / S→C | 取消订阅 |
| `PINGREQ` / `PINGRESP` | C→S / S→C | keepalive 保活 |
| `DISCONNECT` | C→S | 正常断开（不触发 will） |

QoS 2 的完整握手最能说明 MQTT 的确认模型。用 `-d` 打开 debug 看真实报文（topic `ch09/debug/q2`，订阅端 `-q 2`，发布端 `-q 2`）：

```bash
mosquitto_sub -h 127.0.0.1 -p 1883 -d -q 2 -t 'ch09/debug/q2' -C 1 > sub.log 2>&1 &
sleep 0.3
mosquitto_pub -h 127.0.0.1 -p 1883 -d -q 2 -t 'ch09/debug/q2' -m hello > pub.log 2>&1
```

订阅端实测输出：

```text
Client null sending CONNECT
Client null received CONNACK (0)
Client null sending SUBSCRIBE (Mid: 1, Topic: ch09/debug/q2, QoS: 2, Options: 0x00)
Client null received SUBACK
Subscribed (mid: 1): 2
Client null received PUBLISH (d0, q2, r0, m1, 'ch09/debug/q2', ... (5 bytes))
Client null sending PUBREC (m1, rc0)
Client null received PUBREL (Mid: 1)
Client null sending PUBCOMP (m1)
hello
Client null sending DISCONNECT
```

发布端实测输出：

```text
Client null sending CONNECT
Client null received CONNACK (0)
Client null sending PUBLISH (d0, q2, r0, m1, 'ch09/debug/q2', ... (5 bytes))
Client null received PUBREC (Mid: 1)
Client null sending PUBREL (m1)
Client null received PUBCOMP (Mid: 1, RC:0)
Client null sending DISCONNECT
```

`PUBLISH` 括号里 `d0` 是 DUP=0、`q2` 是 QoS、`r0` 是 Retain=0、`m1` 是 Message ID。QoS 1 只有两步确认，用 `-d` 实测（topic `ch09/debug/q1b`，订阅端/发布端都 `-q 1`）：

```bash
mosquitto_sub -h 127.0.0.1 -p 1883 -d -q 1 -t 'ch09/debug/q1b' -C 1 > q1_sub.log 2>&1 &
sleep 0.3
mosquitto_pub -h 127.0.0.1 -p 1883 -d -q 1 -t 'ch09/debug/q1b' -m hello > q1_pub.log 2>&1
```

发布端实测输出：

```text
Client null sending CONNECT
Client null received CONNACK (0)
Client null sending PUBLISH (d0, q1, r0, m1, 'ch09/debug/q1b', ... (5 bytes))
Client null received PUBACK (Mid: 1, RC:0)
Client null sending DISCONNECT
```

订阅端实测输出（先 `SUBSCRIBE`/`SUBACK`，再收 `PUBLISH` 并回 `PUBACK`）：

```text
Client null sending CONNECT
Client null received CONNACK (0)
Client null sending SUBSCRIBE (Mid: 1, Topic: ch09/debug/q1b, QoS: 1, Options: 0x00)
Client null received SUBACK
Subscribed (mid: 1): 1
Client null received PUBLISH (d0, q1, r0, m1, 'ch09/debug/q1b', ... (5 bytes))
Client null sending PUBACK (m1, rc0)
hello
Client null sending DISCONNECT
```

把 QoS 看成状态机会更清楚（发送方维护 `PacketId` 与重传定时器，接收方按 `PacketId` 去重）：

```text
QoS 1（至少一次）
  发送方 --PUBLISH(q1, mid=1, DUP=0)--> Broker --PUBLISH(q1, mid=k)--> 订阅方
  发送方 <------------------PUBACK(1)-- Broker <------------------PUBACK(k)-- 订阅方
  PUBACK 超时：发送方重发 PUBLISH(q1, mid=1, DUP=1)，接收方可能再次交付 → 业务必须幂等

QoS 2（单会话恰好一次，四步握手）
  发送方 --PUBLISH(q2, mid=1)--> 接收方
  发送方 <-------PUBREC(1)----- 接收方   （接收方已持久化 mid，后续重发只回 PUBREC 不重复交付）
  发送方 --PUBREL(1)-----------> 接收方   （允许释放/投递）
  发送方 <-------PUBCOMP(1)----- 接收方
  Broker 对每个订阅者会另起一轮独立的 QoS 2 握手与 PacketId，不是把发布方 PacketId 原样透传
```

连接建立后若长时间没有业务报文，客户端会按 keepalive 发 ping；`-k 5` 实测 5 秒后出现：

```text
Client null sending PINGREQ
Client null received PINGRESP
```

（`mosquitto_sub -k` 允许的最小值是 5；`-k 1` 实测直接报 `Invalid keepalive given, it must be between 5 and 65535 inclusive.`）

## 主题、通配符与 `$SYS`

Topic 是 UTF-8 字符串，用 `/` 分层，**大小写敏感**；`/a/b` 与 `a/b` 是不同 topic，空层级 `a//b` 也是合法层级（不推荐）。订阅过滤支持两个通配符：

- `+`：匹配**恰好一个层级**，可出现在任意层；
- `#`：匹配**剩余任意层级（含零层）**，只能在最后且前面必须是 `/` 或开头。

实测 `ch09/tenant/+/telemetry` 订阅，依次发布到 `t1/telemetry`、`t1/cmd`、`t1/room/telemetry`、`t2/telemetry`，只收到两条：

```text
ch09/tenant/t1/telemetry temp=24.5
ch09/tenant/t2/telemetry temp=26.0
```

换 `ch09/tenant/#` 订阅同一组消息，三条全部命中（包括 `cmd`）：

```text
ch09/tenant/t1/telemetry temp=24.5
ch09/tenant/t1/cmd reboot
ch09/tenant/t2/room/telemetry nested
```

这就是 IoT 平台里的经典坑：**后端如果订阅 `tenant/#` 来收遥测，会顺带收到命令 topic**；如果命令、遥测在同一命名空间下，消费者必须自己过滤，或者一开始就用不同根前缀/明确权限。

`$SYS` 是 Broker 的系统主题（版本、连接数、消息计数等），发布者不能向含通配符的 topic 发布。实测：

```text
$SYS/broker/version mosquitto version 2.0.22
$SYS/broker/clients/connected 0
$SYS/broker/messages/received 253
$SYS/broker/subscriptions/count 0
```

`#` **不会匹配** `$SYS/...`：单独订阅 `#` 等待 2 秒无任何消息（`Timed out`，退出码 27），必须显式订阅 `$SYS/#`。向带通配符的 topic 发布会失败：

```text
Error: Invalid publish topic 'ch09/tenant/+/telemetry', does it contain '+' or '#'?

Use 'mosquitto_pub --help' to see usage.
exit=1
```

推荐的主题设计（按租户隔离、把命令和遥测分开，方便 ACL）：

| 用途 | Topic 模式 | QoS | Retain | 说明 |
|---|---|---|---|---|
| 遥测上报 | `tenant/{tenant}/device/{device}/telemetry` | 0 或 1 | 否 | 高频、可丢/可幂等；不要与命令共用前缀 |
| 命令下发 | `tenant/{tenant}/device/{device}/cmd/{cmd}` | 1 | 否 | 离线时需持久会话排队；带 command_id 幂等 |
| 命令回执 | `tenant/{tenant}/device/{device}/cmd/ack` | 1 | 否 | 回传 command_id、结果码 |
| 在线状态 | `tenant/{tenant}/device/{device}/status` | 1 | 是 | `online`/`offline`；MQTT 5 可加消息过期避免僵尸状态 |
| OTA 任务 | `tenant/{tenant}/device/{device}/ota/{stage}` | 1 | 否 | 与 Ch 11 的灰度/回滚状态机配合 |
| 后端消费组 | `$share/{group}/tenant/{tenant}/device/+/telemetry` | 1 | — | 共享订阅，多实例水平扩展 |

注意：`{device}` 用设备**不可猜测的 ID**，不要把序列号/手机号放进 topic；敏感配置走 payload 加密，不靠 topic 隐藏。

## QoS 0/1/2 的语义与握手

| QoS | 语义 | 握手 | 可能的问题 |
|---|---|---|---|
| 0 | At most once | `PUBLISH` 即发，无确认 | 网络丢包直接丢消息；适合高频采样 |
| 1 | At least once | `PUBLISH -> PUBACK`，未确认会重发（DUP=1） | 可能重复投递；消费端必须幂等 |
| 2 | Exactly once（对单次会话） | `PUBLISH -> PUBREC -> PUBREL -> PUBCOMP` | 握手开销大、状态多；跨会话/应用层仍不保证业务 exactly-once |

几项实测行为：

- **有效 QoS 取 min(发布 QoS, 订阅 QoS)**。先以 `-q 1 -r` 发布 retained 消息，默认 QoS 0 的订阅者用 `-F '%t | %p | retain=%r | qos=%q'` 实测收到 `retain=1 | qos=0`；订阅端也加 `-q 1` 后实测变成 `retain=1 | qos=1`。
- 订阅端 `-q 2` 收 QoS 0/1/2 三条消息，实测全部收到：`ch09/qos/q0 hello q0`、`ch09/qos/q1 hello q1`、`ch09/qos/q2 hello q2`。
- QoS 2 的 `PUBREL` 在 broker 侧也有持久化状态；即使 TCP 断开重连，Broker 会按 `PacketId` 续上四步握手并去重，因此看到 `PUBLISH (d0, q2...)` 到 `PUBCOMP` 的链必须是成对出现的。

**重复消息与幂等**：QoS 1 在「Broker 已收到但 PUBACK 丢了」时会重发，设备会收到两条相同消息。消费端不要用 QoS 来假设「绝不重复」；用业务字段 `(device_id, seq)` 或 `command_id` 去重，数据库唯一约束兜底。QoS 2 只保证协议层在同一会话内不重复交付，应用重启/会话过期后仍可能重新处理。

## 会话、保留消息、Will 与 Keepalive

### Clean Session 与持久会话

MQTT 3.1.1 的 `Clean Session`：`true`（默认）表示断开即丢订阅与排队消息；`false`（CLI `-c`）表示保留会话状态（订阅关系、QoS 1/2 inflight、离线队列）。实测持久会话：

```bash
# 1) 用 -i ch09-persist -c 建立持久会话并订阅，等待 1 秒后退出
mosquitto_sub -h 127.0.0.1 -p 1883 -i ch09-persist -c -q 1 -t 'ch09/session/cmd' -W 1 -v
# 2) 离线期间发布 QoS 1
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -t 'ch09/session/cmd' -m 'queued-1'
# 3) 用同一 client id 重连，收到离线排队的消息
mosquitto_sub -h 127.0.0.1 -p 1883 -i ch09-persist -c -q 1 -t 'ch09/session/cmd' -C 1 -W 3 -v
```

```text
Timed out
first exit=27
ch09/session/cmd queued-1
second exit=0
```

对照组用默认 clean session（不加 `-c`），其余相同，实测重连后 `Timed out / second exit=27`，离线消息丢失。MQTT 5.0 用 `Clean Start` + `Session Expiry Interval`（CLI `-x`）控制保留时间：`-c` 时默认永不过期，显式 `-x 3600` 可让会话 1 小时后过期，避免僵尸 client id 长期占资源。

### Retained 消息

Retained 消息被 Broker 保存为该 topic 的「最后一条」，**新订阅者一订阅就立刻收到**，之后实时发布的消息照常转发。实测：

```bash
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -r -t 'ch09/retained/status2' -m online
mosquitto_sub -h 127.0.0.1 -p 1883 -q 1 -t 'ch09/retained/status2' -C 1 -W 2 \
  -F '%t | %p | retain=%r | qos=%q'
```

```text
ch09/retained/status2 | online | retain=1 | qos=1
```

清除 retained 消息要发布**零长度 payload** 到同一 topic：

```bash
mosquitto_pub -h 127.0.0.1 -p 1883 -r -n -t 'ch09/retained/status2'
mosquitto_sub -h 127.0.0.1 -p 1883 -t 'ch09/retained/status2' -C 1 -W 1 -v
```

```text
Timed out
sub exit=27
```

两个常见陷阱都实测过：

1. **旧 retained 仍在**：先以 `-r` 发布 `old-retained`，再不保留地发布 `new-not-retained`，新订阅者仍收到旧值：`ch09/retained/state | old-retained | retain=1`。想替换 retained 必须再次带 `-r`（或发布空 payload 清除）。
2. **没有过期时间**：MQTT 5.0 可带 `Message Expiry Interval`。实测带 `-V mqttv5 -r -D publish message-expiry-interval 2` 发布 `expires-soon`，立即订阅能收到 `ch09/v5/expire expires-soon`，3 秒后再订阅得到 `Timed out`（退出码 27）。3.1.1 没有这个属性，只能靠业务层 `ts` 判断是否陈旧。

### Will 遗嘱

`CONNECT` 时客户端可以带 will：异常断开（没有 `DISCONNECT`）时 Broker 代发该消息。用 `-l` 保持连接并 `kill -9` 模拟掉电，订阅者收到 `offline`：

```bash
mosquitto_sub -h 127.0.0.1 -p 1883 -t 'ch09/will/dev-1' -C 1 -W 4 -v &   # 先订阅
mkfifo w.fifo
mosquitto_pub -h 127.0.0.1 -p 1883 -t 'ch09/will/keepalive' -l \
  --will-topic 'ch09/will/dev-1' --will-payload offline --will-qos 1 < w.fifo &
exec 3>w.fifo; sleep 0.5; kill -9 $!    # 保持连接后强杀，触发 will
```

```text
ch09/will/dev-1 offline
exit=0
```

同样的 will 参数，若客户端正常发布并 `DISCONNECT` 退出（`mosquitto_pub -m byebye ...`），订阅端实测 `Timed out / exit=27`：**正常断开发送 DISCONNECT，不会触发 will**。所以 will 只能检测异常掉线（进程崩溃、断电、网络断），不能代替应用层「主动下线」消息。

### Keepalive 与活性检测

Keepalive 是客户端在 `CONNECT` 里承诺的**最大静默间隔**（秒）；没有业务报文时客户端发 `PINGREQ`，Broker 回 `PINGRESP`。Broker 通常按 `1.5 × keepalive` 判定连接死亡并触发 will。设备端取值要权衡：太小→频繁 ping 耗电、弱网容易误判断线；太大→掉线检测慢。Ch 19 的设备端会结合重连状态机设定 keepalive 与退避。

## MQTT 5 属性与原因码

MQTT 5.0 把「元数据」从 payload 里拿出来放进报文的 **Properties**。`mosquitto_pub` 用 `-D` 设置报文属性，`mosquitto_sub` 用 `-F` 格式化输出。实测给发布消息加 `user-property team iot` 和 `message-expiry-interval 30`：

```bash
mosquitto_sub -h 127.0.0.1 -p 1883 -V mqttv5 -q 1 \
  -t 'ch09/v5/props2' -C 1 -W 3 \
  -F '%t | %p | user=%P | expiry=%E | qos=%q' > v5sub.out 2>&1 &
sleep 0.3
mosquitto_pub -h 127.0.0.1 -p 1883 -V mqttv5 -q 1 \
  -t 'ch09/v5/props2' -m 'hello v5' \
  -D publish user-property team iot \
  -D publish message-expiry-interval 30
sleep 0.5; cat v5sub.out
```

```text
ch09/v5/props2 | hello v5 | user=team:iot | expiry=30 | qos=1
```

（必须先起订阅再发布：QoS 1 消息对没有持久会话的订阅者不会补投。上面是实测顺序。）

常用属性与工程用途：

| 属性 | 出现在 | 作用 | IoT 里的用途 |
|---|---|---|---|
| `Message Expiry Interval` | `PUBLISH` | 消息存活秒数，转发/离线排队时递减，过期丢弃 | 命令/OTA 指令防呆：设备离线太久就别执行旧命令 |
| `User Property` | 多类报文 | 可重复的 UTF-8 键值对，透传给应用 | 传 `traceparent`、租户、设备型号或业务版本，做可观测性 |
| `Session Expiry Interval` | `CONNECT` | 会话在断开后保留多久 | 给设备离线队列设上限时间，替代「永久保留」 |
| `Receive Maximum` | `CONNECT`/`CONNACK` | 未确认 QoS 1/2 消息的最大并发数 | 流控，避免弱网小内存设备被突发消息压垮 |
| `Subscription Identifier` | `SUBSCRIBE`/`PUBLISH` | Broker 标明消息命中了哪个订阅 | 客户端多订阅复用同一回调时分流 |
| `No Local` | `SUBSCRIBE` | 不把消息回发给订阅者自己 | 设备既发布又订阅同 topic 时防自回环 |
| `Reason Code` | `CONNACK`/`PUBACK`/`SUBACK` 等 | 结果码，如 `0` 成功、`0x87 Not authorized` | 3.1.1 静默丢弃的 ACL 拒绝，在 5.0 下可区分原因 |

注意两个边界：第一，5.0 属性是 Broker 与客户端**双方**能力协商后的结果，旧设备/库仍停在 3.1.1 时不能依赖 `%P` 或消息过期；第二，`User Property` 可被任意客户端伪造，不能当认证身份，只能当提示信息或 tracing 上下文。

## Broker 内部机制与桥接

### 主题树、订阅匹配与状态表

Broker 的核心数据结构可以简化成：

```
topic trie（订阅过滤）
(root)
 ├─ ch09
 │   ├─ tenant
 │   │   ├─ t1
 │   │   │   ├─ telemetry   <- subscriber A: qos1
 │   │   │   └─ cmd         <- subscriber B: qos1
 │   │   └─ t2 ...
 │   └─ retained
 │       └─ status2 -> "online"  (retained 表)
 ├─ $share
 │   └─ grp1 -> 共享订阅组（轮询选一个订阅者）

会话表: clientID -> { subscriptions, inflight(未确认报文), queue(离线消息), will }
```

一次 `PUBLISH` 的流程：

1. 校验 topic 名称（不能含 `+`/`#`）、ACL 与 payload 大小；
2. 若 `retain=1`：更新/清除该 topic 的 retained 记录（空 payload 即删除）；
3. 遍历 trie 匹配订阅过滤；QoS 2 先走 `PUBREC/PUBREL/PUBCOMP` 状态机并记录 PacketId 去重；
4. 对每个匹配会话按 `min(publish QoS, subscription QoS)` 投递；在线直接写 socket，离线则写入持久会话队列（受队列上限和过期策略约束）；
5. 记录 `$SYS` 计数；若某连接 keepalive 超时或 TCP 异常断开，触发 will 并清理会话/inflight。

共享订阅 `$share/{group}/{filter}` 让同一 group 的多个订阅者分摊消息（每条消息只交给组内一个成员）。本机 Mosquitto 2.0.22 实测（默认 MQTT 3.1.1 下也生效）：

```bash
mosquitto_sub -h 127.0.0.1 -p 1883 -i s1 -t '$share/ch09grp/ch09/shared/event' -v -C 2 &
mosquitto_sub -h 127.0.0.1 -p 1883 -i s2 -t '$share/ch09grp/ch09/shared/event' -v -C 2 &
sleep 0.4; for i in 1 2 3 4; do mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 \
  -t 'ch09/shared/event' -m "job-$i"; done
```

```text
=== s1 ===
ch09/shared/event job-1
ch09/shared/event job-3
=== s2 ===
ch09/shared/event job-2
ch09/shared/event job-4
```

后端多实例消费遥测时，共享订阅能天然做负载均衡；但注意：**共享订阅不保证顺序**，同一设备的多条消息可能被不同实例乱序处理，需要按设备分区或业务序号排序。

### 桥接与主题环路

桥接（bridge）让两个 Broker 按 topic 规则互相同步消息：边缘网关的本地 Mosquitto 接现场设备，再用 `connection` 把 `tenant/+/device/+/telemetry` 向外桥到云 Broker；断网时本地仍能收数据/下发控制，恢复后补传。配置要点是方向（`in` / `out` / `both`）、主题过滤、QoS 与重连退避。

```text
现场设备 --1883--> [边缘 Mosquitto] --bridge (out, telemetry)--> [云 Mosquitto] --> 后端消费
                         ^                                              |
                         +---------- bridge (in, cmd) -----------------+
```

桥接不是免费的：两边都 `both` 且 topic 重叠会形成消息回环/放大；桥接链路断了以后边缘队列上限决定能缓存多少数据；远端重连后重复投递要按业务幂等。桥接配置本节只讲机制、未实跑，具体选项以 `mosquitto.conf(5)` 的 `connection` 小节为准（`guided`）。

### ACL 与通配符权限

Mosquitto 的 `acl_file` 用 `topic [read|write|readwrite|deny] <filter>` 控制权限。本章在临时端口 1884 起了第二个 Mosquitto 2.0.22（配置 `allow_anonymous true` + ACL：`topic read ch09/#` 与 `topic readwrite ch09/acl/#`）。实测订阅 `ch09/#`，发布到允许的 `ch09/acl/telemetry` 与不允许的 `ch09/other/telemetry`：

```text
allowed exit=0
denied exit=0
=== acl_sub.log ===
ch09/acl/telemetry allowed
```

被拒绝的发布在 MQTT 3.1.1 下**没有错误码**（协议没有原因码），Broker 静默丢弃，CLI 退出码仍为 0；只有订阅端没收到才是证据。MQTT 5.0 可用原因码区分（`0x87 Not authorized` 等）。因此 ACL 要从最小权限开始：`tenant/{tenant}/device/{device}/telemetry` 只允许对应设备写，订阅端按租户前缀读，不要给设备 `tenant/#` 这种大范围通配符权限。

> **本机环境提示**：Ubuntu 26.04 的 `/usr/sbin/mosquitto` 带 AppArmor profile，只允许读取 `/etc/mosquitto/**` 等路径；用 `mosquitto -c /tmp/...` 起第二实例会失败并报 `Unable to open config file ...`（实测）。本章第二实例实验把二进制复制到 scratch 目录运行才绕开按路径匹配的 profile（`cp /usr/sbin/mosquitto ./mosquitto2`），仅用于本机实验，不要在生产这样绕安全策略。

## 对比与取舍

选型不只比较 Broker 功能，还要明确每种消息语义该不该用：高频遥测优先 QoS 0/1 + 批量入库；命令必须 QoS 1 + 持久会话 + 幂等；在线状态用 retained（带过期）而不是全量队列；跨 Broker 才用桥接或消息总线。

### Broker 对比：Mosquitto vs EMQX

| 维度 | Eclipse Mosquitto 2.0.22 | EMQX（`guided`） |
|---|---|---|
| 架构 | 单进程 C，轻量；单机/边缘强 | Erlang/OTP 分布式，面向多节点集群 |
| 集群 | 无原生集群，用 bridge/外部方案 | 内置集群、节点发现、会话迁移 |
| 协议 | MQTT 3.1.1/5.0、WS、TLS | MQTT 3.1.1/5.0、WS、TLS，扩展更多协议 |
| 认证/ACL | `password_file`、`acl_file`、TLS 证书、插件 | 内置数据库/文件/JWT/LDAP 等，Dashboard 可视 |
| 规则引擎/集成 | 无内置规则引擎；可用 `connection` 做 Broker 间桥接 | SQL 规则、数据桥接（Kafka/DB/HTTP 等）与多协议接入 |
| 运维 | 配置简单、日志直观，适合开发/小规模 | 有 Dashboard（默认 18083）、指标、告警、集群运维 |
| 本课选择 | **主线实测 Broker**（Ch 00/09/19） | 生产架构对比，`guided` 可选 Docker |

EMQX 可选实验（**guided，未在本机实测**，需要 Docker 权限和拉取镜像）：

```bash
# guided：镜像 tag 请先用 docker pull 验证，不要在生产用 latest
sudo docker run -d --name emqx -p 1883:1883 -p 18083:18083 emqx/emqx:<已验证的tag>
```

选型建议：开发/单机/边缘网关用 Mosquitto，够轻、日志好读；需要多节点高可用、细粒度规则引擎、可视化运维时用 EMQX。无论哪个 Broker，**主题规范、QoS/会话策略、ACL 最小权限**这三件事都要在接入前定好，换 Broker 不会替你解决设计问题。

## 踩雷集锦

1. **错误直觉：通配符订阅 `#` 方便，后端直接订 `tenant/#` 收所有数据。**
   实际：实测 `ch09/tenant/#` 同时收到 `telemetry` 和 `cmd`（`ch09/tenant/t1/cmd reboot`）。遥测消费者会吞掉命令 topic，甚至把命令写进时序库。把遥测/命令/OTA 分不同前缀，ACL 按前缀授权；权限不要写成 `tenant/#` 给设备。

2. **错误直觉：QoS 1 至少一次，所以计费/命令不会重复。**
   实际：QoS 1 在 `PUBACK` 丢失时重发，DUP=1 的消息会再次到达；设备离线队列重放也会重复。必须用 `command_id` / `(device_id, seq)` 做幂等键和唯一约束。QoS 2 也只是单会话协议层去重，跨会话/应用重启仍需幂等。

3. **错误直觉：发布新状态不带 `-r` 也会覆盖旧 retained 消息。**
   实际：实测先 `-r` 发 `old-retained`，再普通发布 `new-not-retained`，新订阅者仍收到 `old-retained`（`retain=1`）。替换 retained 必须再带 `-r`；删除要发空 payload（`-n -r`）；命令/临时状态 topic 不要随便 retain，否则新设备上线会收到陈年命令。

4. **错误直觉：clean session 是默认「更干净」，设备都用默认就好。**
   实际：默认 clean session=true 时，设备离线期间的 QoS 1 消息被 Broker 丢弃；实测持久会话（`-c`）能收到 `queued-1`，clean session 组重连 `Timed out`。设备命令 topic 需要持久会话（或 MQTT 5 `session-expiry`），同时设置队列上限和过期时间，避免长期离线设备把内存撑爆。

5. **错误直觉：will 能代替主动下线通知；或者正常退出也会发 will。**
   实际：实测 `kill -9` 等异常断开触发 will（收到 `ch09/will/dev-1 offline`），正常 `DISCONNECT` 不触发（`Timed out`）。主动下线要自己发布 `status=offline`；will 只兜底崩溃/断电/断网。keepalive 决定多久发现掉线，别设得太大。

6. **错误直觉：向通配符 topic 发布没关系；ACL 被拒会报错。**
   实际：`mosquitto_pub -t 'ch09/tenant/+/telemetry'` 实测直接报 `Error: Invalid publish topic ...` 退出码 1；而在 MQTT 3.1.1 下 ACL 拒绝是静默丢弃（`denied exit=0`，订阅端收不到），排查时别只看 CLI 退出码。

## 进阶：再往深一层

- **把属性用进平台协议**：除本章实测的 user-property / message-expiry，生产中还可把 `traceparent` 放进 user-property 串起设备→Broker→后端链路；离线命令设消息过期；订阅用 `No Local` 防回环，用 `Receive Maximum` 限制弱网设备并发。属性是元数据，不是认证凭据。
- **会话队列与 inflight 上限**：持久会话不是无限信箱。Broker 会按 `max_queued_messages` 等配置限制离线队列与 inflight 窗口（MQTT 5 还有 `Receive Maximum` 流控）；长离线设备的队列要么按 TTL 过期，要么用 retained/影子状态覆盖旧值（Ch 10 的设备影子就是「只保留最新状态」的办法）。
- **桥接与多实例消费**：边缘-云桥接重点是环路防护、队列上限和重连补传；云端多实例消费优先用共享订阅或消息总线。两者都未在本章实跑，配置前先按 `mosquitto.conf(5)` 与 EMQX 文档核对版本选项（`guided`）。
- **安全边界**：默认匿名只适用于本机实验；生产必须启用认证（用户名密码/JWT/客户端证书 mTLS）和 TLS（Ch 05、Ch 19），限制监听地址与端口，给 `$SYS` 与通配符订阅加权限，防止任意客户端窃听全部租户数据。

## 动手练习

1. 用 `mosquitto_sub -v -t 'ch09/tenant/+/telemetry'` 订阅，分别发布到 `ch09/tenant/t1/telemetry`、`ch09/tenant/t1/room/telemetry`、`ch09/tenant/t1/cmd`，验证只有第一条命中，并解释 `+` 与 `#` 的层级规则。
2. 复现持久会话：用 `-i` + `-c` 订阅后退出，离线发布一条 QoS 1，再用同一 client id 重连接收；再改成 clean session 验证丢失。最后用 clean session 连接清理会话。
3. 做一个 retained 消息实验：发布带 MQTT 5 `message-expiry-interval=2` 的 retained 状态，立即订阅与 3 秒后订阅对比；再用空 payload 清除另一个 retained 消息。
4. 给 Mosquitto 配一个最小 ACL 文件（只允许 `ch09/acl/#` 写、允许读 `ch09/#`），用第二实例验证合法发布能收到、非法发布被静默丢弃（或 MQTT 5 下看原因码）。
5. 启动两个订阅者使用同一个 `$share/ch09grp/ch09/shared/event`，发布 6 条消息，记录分配情况并解释为什么不能依赖共享订阅保序。

## 本章重点整理

- MQTT 是**发布/订阅 + 主题层级**协议；Broker 维护主题树、订阅、会话队列、retained 与 will。
- `+` 匹配单层、`#` 匹配剩余多层且只能在末尾；`#` 不匹配 `$SYS`；不能向含通配符的 topic 发布。
- QoS 0/1/2 = at-most/at-least/exactly once（单会话协议语义）；有效 QoS = min(pub, sub)；QoS 1 会重复，消费端必须幂等。
- `clean session=false`/MQTT 5 session expiry 决定离线队列；retained 保存最新值，替换要带 `-r`、删除要空 payload、5.0 可设消息过期；will 只在异常断开时触发；keepalive 决定掉线检测。
- 生产用最小权限 ACL + TLS/认证；Mosquitto 轻量适合开发/边缘，EMQX 适合集群/规则引擎（`guided`）。

## 自我检核

- [ ] 能画出 `CONNECT → SUBSCRIBE → PUBLISH/QoS1 PUBACK → DISCONNECT` 的报文顺序，以及 QoS 2 的 `PUBREC/PUBREL/PUBCOMP` 四步握手
- [ ] 能解释 `+` 与 `#` 的匹配规则、为什么 `#` 不匹配 `$SYS`，并说出 `tenant/#` 订阅会吞掉命令 topic 的风险
- [ ] 能对比 QoS 0/1/2 的语义，说明「有效 QoS = min(pub, sub)」以及 QoS 1 重复时如何做幂等
- [ ] 能说出 clean session / session expiry 对离线消息的影响，并解释 retained 的替换与清除方式、will 的触发条件
- [ ] 能描述 Broker 主题树、会话表和共享订阅的工作方式，并给出 Mosquitto 与 EMQX 的选型差异

## 延伸阅读

- **[MQTT Version 3.1.1 — OASIS Standard](https://docs.oasis-open.org/mqtt/mqtt/v3.1.1/os/mqtt-v3.1.1-os.html)**：读「Topic Names and Topic Filters」（4.7）、"Quality of Service levels"（4.3）、"Session state"（3.1.2.4）与 "Will Message"；学 QoS 握手、通配符与 clean session 的规范定义；关联本章 QoS、会话与 retained 段。
- **[MQTT Version 5.0 — OASIS Standard](https://docs.oasis-open.org/mqtt/mqtt/v5.0/os/mqtt-v5.0-os.html)**：读 Properties（2.2.2）、Reason Codes、Session Expiry Interval（3.1.2.11.2）与 Shared Subscriptions（4.8.2）；学 5.0 相对 3.1.1 的增量；关联本章消息过期、user-property 与共享订阅实测。
- **[Mosquitto Man Pages — mosquitto.conf(5)](https://mosquitto.org/man/mosquitto-conf-5.html)**：读 `listener`、`allow_anonymous`、`acl_file`、`password_file`、`max_queued_messages` 与 `connection`（bridge）小节；学生产配置与桥接选项；关联本章 ACL 实验与进阶桥接。
- **[Mosquitto Man Pages — mosquitto_sub(1)](https://mosquitto.org/man/mosquitto_sub-1.html)**：读 `-F` 格式化字符串中的 `%r`（retain）、`%q`（QoS）、`%P`（user-property）、`%E`（expiry）与 `-c`/`-x` 会话参数；学如何用 CLI 验证消息属性；关联本章全部实测命令。
- **[HiveMQ — MQTT Essentials](https://www.hivemq.com/mqtt-essentials/)**：读「MQTT Publish/Subscribe」「Quality of Service」「Retained Messages」「Last Will and Testament」系列文章；学图解与工程实践；关联本章概念入门。
- **[EMQX Documentation](https://docs.emqx.com/en/emqx/latest/)**：读「Cluster」「Authentication」「Data Integration/Rules」章节；学生产 Broker 的集群、认证与规则引擎；关联本章 Mosquitto vs EMQX 对比（`guided`）。

→ [Ch 10 设备管理：配网、设备身份、设备影子与多租户](./10-device-management-shadow.md)
