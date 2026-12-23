# Ch 30 — IoT 测试台：千台设备模拟、故障注入、soak/chaos 与 AI 日志归因

> **目标**：能搭一个可重复的 IoT 测试台：用 Go 模拟多设备 MQTT 流量，统计连接/吞吐/延迟/丢弃，按矩阵注入重复与断连等故障，设计 soak 与 chaos 实验，并用规则版日志归因脚本把海量日志收敛成异常簇；理解 AI/embedding 在归因中的位置与边界。

> **环境**：Ubuntu 26.04 x86_64（8 vCPU / 15 GiB），Go 1.26.8，`github.com/eclipse/paho.mqtt.golang` v1.5.0，Mosquitto 2.0.22（systemd，127.0.0.1:1883，未重启/未 kill），Python 3.14.4。实验目录 `.scratch/iot_fullstack/agent-b5/ch30/`；200 台设备压测与日志归因均为 2026-12-23 本机实测。故障矩阵中除「重复消息、断连重连」外的项目标为 `guided`（需要隔离 Broker、网络命名空间或专用测试库，本章未在共享环境执行）。

## 为什么需要这个？

单设备模拟器能证明「协议通了」：一条遥测发得出去、一条命令收得回来。但 IoT 平台的故障几乎都是**群体级**的：

- 200 台设备同时重连，Broker 连接数和认证请求瞬间打满；
- QoS 1 的重投递让消费端收到重复消息，幂等没做好就重复扣费/重复落库；
- 数据库慢查询让 consumer 堆积，延迟从 10 ms 涨到几秒，但平均延迟看起来还行；
- 日志里每条单独看都正常，几千条混在一起时没人知道该先查哪一类。

测试台（test harness）就是把「设备群 + Broker + 被测服务 + 数据库 + 故障注入 + 观测 + 断言」组合成一个**可重复的实验装置**。它解决的问题不是「再多跑几个单元测试」，而是回答：系统在规模、故障和长时间运行下，是否还保持我们声称的不变量？

AI 在这里有两类用途：一是帮助生成测试场景与故障矩阵，二是帮助**归因**（把日志/指标聚成异常簇、提出假设）。但归因必须建立在结构化日志与 `trace_id` 上；没有这些，LLM 只能对着噪声编故事。

## 先建立直觉

把测试台想成一个飞控风洞：设备模拟器是风，Broker 和被测服务是模型，故障注入器是改变风况的挡板，观测与断言是传感器。

```
 ┌──────────────────────┐        ┌──────────────────────┐
 │ 设备模拟器群          │ MQTT   │ Mosquitto            │
 │ N × goroutine/client │───────▶│ 127.0.0.1:1883       │
 │ seed / rate / 状态机  │        │ topic: ch30/sim/...  │
 └──────┬───────────────┘        └──────────┬───────────┘
        │ 注入：重复、断连、乱序…              │ 订阅
        │                                   ▼
        │                        ┌──────────────────────┐
        │                        │ 被测服务 ingest       │
        │                        │ 幂等 / 限流 / 背压    │
        │                        └──────────┬───────────┘
        │                                   │ SQL
        │                        ┌──────────▼───────────┐
        │                        │ PostgreSQL           │
        │                        │ ch30_* 测试表         │
        │                        └──────────┬───────────┘
        ▼                                   ▼
 ┌──────────────────────────────────────────────────────┐
 │ 观测：JSON 日志(trace_id) / 指标 / 语料 / 延迟样本     │
 │ 断言与报告：QPS、p95、丢弃、重复、重连、内存/FD 趋势    │
 └──────────────────────────────────────────────────────┘
```

关键直觉：**测试台自己也是被测系统的一部分**。如果模拟器每台设备都同步打日志、每条消息都 `json.Marshal` 后落盘，或者订阅端单线程处理不过来，测出来的「瓶颈」可能是测试台自己。所以压测结果要同时观察发送端和接收端，并明确哪一侧先饱和。

## 测试台架构：七个部件

| 部件 | 职责 | 设计要点 | 常见错误 |
|---|---|---|---|
| 设备模拟器群 | 生成连接、遥测、命令响应、状态转移 | 确定性 seed；每设备独立 client ID；速率可控 | 所有设备共用一条连接，测不到真实连接数 |
| Broker | 消息路由、QoS、会话、保留消息 | 开发用 Mosquitto；生产形态 EMQX（Ch 09） | 压测时复用共享 Broker 并随意重启 |
| 被测服务 | 订阅、解析、幂等、写库、限流 | 暴露健康检查与指标；背压要计数 | 只测 HTTP 入口，不测 MQTT 消费链 |
| 数据库 | 保存设备/遥测/状态 | 测试表带章节前缀；结束后清理 | 压测数据写进生产库 |
| 故障注入器 | 按时间/比例注入断连、重复、延迟等 | 故障可重复、可停止、作用域明确 | 人工 `kill -9`，无法复现 |
| 日志/指标收集 | JSON 日志、trace_id、延迟直方图 | 字段固定；device_id 放日志不放高基数 label | 只有自由文本日志，无法聚合 |
| 断言与报告 | 判断是否通过、输出证据 | 区分「错误」与「性能退化」；保存 seed | 只看 QPS，不看 p95/丢弃/重复 |

范围边界要提前写清楚：测试台验证的是**协议行为、容量趋势、故障下的不变量**，不验证真实射频、电池、天线时序；那些属于 HIL（Ch 22）和实板测试。

## 千台设备模拟：连接、速率、seed 与指标

### 模型：一台设备一个 goroutine + 一个 MQTT client

最直接的模拟方式是「一台设备 = 一个 goroutine + 一个 MQTT 连接」。好处是连接数、client ID、会话状态、断连重连都与真实设备一一对应；代价是连接和内存随设备数线性增长。本章用 200 台设备在 8 vCPU 机器上跑 5 秒，避免把共享 Broker 和本机资源打满；扩展到 1000 台时优先分进程/分机器，而不是在一个进程里无限加 goroutine。

核心数据结构与订阅端统计（`sim/main.go` 节选）：

```go
type payload struct {
	Device string  `json:"device"`
	Seq    int64   `json:"seq"`
	SentNS int64   `json:"sent_ns"`
	TempC  float64 `json:"temp_c"`
}

func (c *collector) onMessage(_ mqtt.Client, msg mqtt.Message) {
	var p payload
	if err := json.Unmarshal(msg.Payload(), &p); err != nil {
		return
	}
	key := fmt.Sprintf("%s/%d", p.Device, p.Seq)
	now := time.Now().UnixNano()
	c.mu.Lock()
	c.recvTotal++
	if _, ok := c.seen[key]; ok {
		c.dups++
	} else {
		c.seen[key] = struct{}{}
		c.recvUniq++
		c.delivery = append(c.delivery, float64(now-p.SentNS)/1e6)
	}
	c.mu.Unlock()
}
```

订阅端用 `(device, seq)` 去重：`recv_total` 统计所有到达消息（含重复），`recv_unique` 统计唯一消息，`dups` 就是重复投递数。延迟用发送时写入的 `sent_ns` 与接收时刻相减，单位毫秒。

发送端的关键逻辑：每台设备独立的随机源（由全局 seed + 设备序号派生）、固定速率 ticker、可选的重复发布与断连重连（节选）：

```go
r := rand.New(rand.NewSource(*seed + int64(idx)))
client := mqtt.NewClient(opts)
// ... connect() 成功后：
ticker := time.NewTicker(time.Second / time.Duration(*rate))
for seq := int64(0); seq < int64(*messages); seq++ {
	<-ticker.C
	if *dropEvery > 0 && idx%*dropEvery == 0 && seq == int64(*messages)/2 {
		client.Disconnect(100)
		time.Sleep(50 * time.Millisecond)
		if !connect() { return }
		reconnects.Add(1)
	}
	p := payload{Device: devName, Seq: seq, SentNS: time.Now().UnixNano(), TempC: 20 + r.Float64()*0.5}
	b, _ := json.Marshal(p)
	sendOnce := func() bool {
		t0 := time.Now()
		tok := client.Publish("ch30/sim/"+devName+"/telemetry", 1, false, b)
		if !tok.WaitTimeout(3*time.Second) || tok.Error() != nil {
			pubFail.Add(1)
			return false
		}
		c.addAck(time.Since(t0))
		return true
	}
	if sendOnce() { sentTotal.Add(1); sentUniq.Add(1) }
	if *dupEvery > 0 && seq%int64(*dupEvery) == int64(*dupEvery)-1 {
		if sendOnce() { sentTotal.Add(1) } // 同一 payload 再发一次，制造重复
	}
}
```

几个设计点：

- **QoS 1**：`Publish(..., 1, false, b)` 等 PUBACK，因此 `ack_latency` 是「客户端到 Broker 的确认延迟」；QoS 0 的「发送成功」没有确认，更容易把丢包误判为成功。
- **重复注入**：每 20 条重发一次同一 payload（同 `device`/`seq`），订阅端因此能区分 `recv_total` 与 `recv_unique`。
- **断连注入**：`idx%10==0` 的设备在中点断开、等 50 ms、重连后继续；这会产生连接抖动与重连风暴的缩略版。
- **速率控制**：每台设备一个 ticker，`rate=10/s` 时 200 台理论 2000 msg/s；实际 `elapsed` 从启动算起包含连接建立时间，因此 QPS 略高于稳态速率时要注意口径。

### 命令行参数：把场景写成可复现输入

模拟器的参数全部来自命令行，`go run ./sim -h` 实测输出（节选，省略 Usage 行）：

```text
  -broker string
    	MQTT broker (default "tcp://127.0.0.1:1883")
  -devices int
    	number of simulated devices (default 200)
  -disconnect-every int
    	every Nth device disconnects mid-run (0=off) (default 10)
  -dup-every int
    	every Nth message is published twice (0=off) (default 20)
  -messages int
    	messages per device (default 50)
  -rate int
    	messages per second per device (default 10)
  -seed int
    	deterministic seed (default 20261223)
```

压测场景的最小 manifest 就是这组参数加断言语阈值。不要用「大概 200 台、随便跑几秒」描述实验；写死 `devices/rate/messages/seed/dup-every/disconnect-every`，别人才能重放。

### 实测：200 台设备、5 秒、重复与断连

```bash
go run ./sim -devices 200 -rate 10 -messages 50 -seed 20261223
```

真实输出（2026-12-23，本机 Mosquitto 2.0.22）：

```text
seed=20261223 devices=200 rate=10/s messages_per_device=50
connected=200 reconnects=20 pub_fail=0
sent_total=10400 sent_unique=10000 recv_total=10400 recv_unique=10000 dup_delivered=400 dropped_unique=0
elapsed=5.04s qps=2064
ack_latency_ms p50=2.89 p95=6.60 p99=9.84 n=10400
delivery_latency_ms p50=9.95 p95=18.03 p99=38.61 n=10000
```

逐项读：

- `connected=200`：200 个 client 全部连上；`reconnects=20` 与 `disconnect-every=10` 对应（20 台设备各断连重连一次）。
- `sent_total=10400`、`sent_unique=10000`：每台 50 条唯一消息共 10000 条，每 20 条重发一次共多 400 条。
- `dup_delivered=400`：订阅端确实收到 400 条重复（QoS 1 下重复也可能来自网络重投；本实验里主要由注入产生）。`dropped_unique=0`：没有唯一消息丢失。
- `qps=2064`：用 `sent_total / elapsed` 计算，5.04 秒包含连接建立阶段，所以略高于 2000 的稳态发送速率。
- `ack_latency p95=6.60 ms`、`delivery p95=18.03 ms`：p95 明显高于 p50（2.89 / 9.95 ms），这就是为什么不能只看平均延迟。
- `pub_fail=0`：本程序把连接失败和发布超时/错误都计入 `pub_fail`，是背压的第一道信号；更完整的测试台应拆成 `connect_fail`、`publish_timeout`、`in_flight` 等独立指标。

分位数与报告输出也是测试台的一部分（`sim/main.go` 节选）：

```go
func pct(xs []float64, p float64) float64 {
	if len(xs) == 0 { return 0 }
	sort.Float64s(xs)
	i := int(math.Ceil(p*float64(len(xs)))) - 1
	if i < 0 { i = 0 }
	if i >= len(xs) { i = len(xs) - 1 }
	return xs[i]
}

drop := sentUniq.Load() - recvUniq
fmt.Printf("connected=%d reconnects=%d pub_fail=%d\n", connected.Load(), reconnects.Load(), pubFail.Load())
fmt.Printf("sent_total=%d sent_unique=%d recv_total=%d recv_unique=%d dup_delivered=%d dropped_unique=%d\n",
	sentTotal.Load(), sentUniq.Load(), recvTotal, recvUniq, dups, drop)
fmt.Printf("ack_latency_ms p50=%.2f p95=%.2f p99=%.2f n=%d\n",
	pct(acks, 0.50), pct(acks, 0.95), pct(acks, 0.99), len(acks))
```

### 指标口径与通过标准

把输出转成比率，才能跨场景比较：

| 指标 | 公式 | 回答的问题 | 注意 |
|---|---|---|---|
| QPS | `sent_total / elapsed` | 吞吐是否达标 | 含连接建立阶段；稳态应另算窗口 |
| 唯一丢弃率 | `dropped_unique / sent_unique` | 是否丢数据 | 依赖消费等待时间，需等水位稳定 |
| 重复率 | `dup_delivered / recv_total` | 幂等层压力多大 | QoS 1 与注入都会贡献 |
| 重连率 | `reconnects / connected` | 连接是否稳定 | 要和故障注入时间表对齐 |
| ack p95 | 排序后第 `ceil(0.95*n)` 个 | 发送端到 Broker 确认的长尾 | 受模拟器调度影响 |
| delivery p95 | `recv_ts - sent_ts` 的 p95 | 端到端链路的长尾 | 发送端与接收端必须同机/同步时钟 |

一个可执行的通过标准示例（阈值按业务设定，不是本章实测值）：`dropped_unique == 0`、`pub_fail / sent_total < 0.1%`、`ack p95 < 20 ms`、`delivery p95 < 50 ms`，且注入的重复数应被订阅端 100% 识别。没有阈值的压测输出只是数字，不能自动判定通过/失败。

**口径提醒**：`dropped_unique = sent_unique - recv_unique` 假设订阅端最终消费完（这里等 1.5 秒）；如果等待时间不足，会把「还在队列里」误算成丢弃。生产级测试台应等待消费水位稳定或设置最大等待时间，并把 `in_flight` 一起报告。

### 从 200 台到 1000 台：先做线性估算，再验证

本次实测 200 台设备、每台 10 msg/s、5.04 秒发送 10400 条，折算约 2064 msg/s（含连接阶段）。按同样每台速率线性外推到 1000 台，稳态约为 `1000 × 10 = 10000 msg/s`，连接数 1000；这只是**容量假设**，不是实测结论——连接建立、Broker 单线程事件循环、JSON 解码与订阅端锁竞争都会让实际曲线偏离线性。正确做法是先测 200、再测 400，观察 p95 与 CPU 是否按线性增长，找到拐点后再决定 1000 台的部署形态。

### 扩到 1000 台时要改什么

- **连接与 FD**：1000 个 MQTT 连接意味着 1000 个 socket；单个进程先检查 `ulimit -n`，必要时分多个进程/机器，每进程 200–300 台设备。
- **Broker 配置**：检查 Mosquitto 的 `max_connections`、`max_queued_messages`、日志级别；默认配置适合开发，不代表生产容量。
- **重连风暴**：1000 台设备同时断连后立刻重连会打满 accept 队列；应加随机抖动与指数退避（Ch 18 的状态机思路），并把重连延迟作为指标。
- **模拟器开销**：每个设备独立 goroutine、JSON 编解码与 `time.Ticker` 都有成本。压测前先测空载模拟器自身 CPU；如果发送端 CPU 先满，结论只能说明「模拟器到极限了」，不能说明 Broker 容量。
- **确定性**：规模变大后仍保留 seed；把设备数、速率、故障比例写成场景 manifest，结果可复现。

## 故障注入矩阵

测试台的故障注入要满足三条：**可重复（seed/时间/作用域）、可观测（有指标/日志能看出来）、可恢复（实验结束能回到基线）**。

| 故障 | 注入方式 | 预期现象 | 关键观测 | 本机状态 |
|---|---|---|---|---|
| 断网/断连 | client `Disconnect`；或隔离网络命名空间 | 重连、会话重建、短暂消息积压 | `reconnects`、Broker 日志、consumer lag | 断连重连已实测（20 次） |
| 延迟/丢包 | TCP 代理加延迟/丢包；`tc netem` | p95/p99 上升、重传、超时 | 端到端延迟分布、超时计数 | `guided`（需隔离网络） |
| Broker 重启 | 在**独立端口**启动测试 Broker 后重启 | 连接断开、QoS 1 重投、会话状态丢失 | 重连风暴、重复率、恢复时间 | `guided`（不要动共享 1883） |
| DB 慢查询 | 测试库注入 `pg_sleep` 或代理延迟 | 连接池耗尽、写入排队、超时 | 池等待时间、DB p99、队列深度 | `guided`（需专用测试库） |
| 证书过期 | 生成短有效期测试证书或调测试时钟 | TLS 握手失败、设备离线 | 握手错误类型、按设备统计 | `guided`（需 PKI 夹具） |
| 时钟漂移 | 虚机时钟偏移 / libfaketime | 乱序时间戳、窗口聚合错位 | `ts` 偏差、乱序计数 | `guided` |
| 重复消息 | 同 `(device, seq)` 重发（本实验已做） | 重复投递、幂等压力 | `recv_total - recv_unique`、去重命中 | 已实测（400 条重复） |
| 乱序 | 并发发送/延迟不同分组 | 乱序到达、状态更新倒退 | 序号逆序计数、按设备乱序率 | `guided`（本实验单设备串行，未注入乱序） |
| 磁盘满 | 独立 loop 设备/配额写满测试分区 | 写失败、WAL 增长、服务降级 | 写入错误、磁盘使用率、队列积压 | `guided`（不要写满宿主） |

注意：测试台的故障注入必须限制爆炸半径。共享的 systemd Mosquitto 在 1883 上服务其它章节和实验，**不能用 `systemctl restart mosquitto` 来模拟重启**；正确做法是另起一个隔离端口/容器的 Broker 作为被测对象，或使用网络命名空间。数据库同理，使用独立的测试库/表前缀。

## Soak 测试与 chaos 实验

### Soak：长时间稳定运行，专门抓「慢慢坏」

Soak（浸泡）测试是在中等负载下持续运行数小时到数天，观察是否会泄漏或退化。重点不是峰值 QPS，而是**趋势**：

- 进程 RSS / Go heap 是否持续上升（`runtime.MemStats`、`pprof`）；
- goroutine 数是否随连接/设备增加而单向增长（泄漏）；
- 打开的文件描述符数是否只增不减（FD 泄漏，常见于未关连接/文件）；
- 延迟 p95/p99 是否随时间漂移；
- 测试库表大小、WAL、索引膨胀是否超出预期；
- 重连次数、重复率、错误率是否出现阶跃。

Soak 的通过标准要写成断言，而不是「跑完没挂」：例如「2 小时内 p95 不超过基线 1.5 倍、RSS 斜率不显著为正、goroutine 数回到基线 ±5%」。如果只看进程还活着，内存泄漏 10 小时后才 OOM 也能叫通过。

### Chaos：假设 → 注入 → 观测 → 结论

Chaos engineering 不是随机破坏，而是用受控实验验证系统韧性假设。一个实验模板：

```
假设：当 10% 设备同时断连并重连时，系统在 30 秒内恢复；
      唯一消息丢弃率 < 0.1%，p95 写入延迟 < 200ms。
稳态指标：错误率、consumer lag、DB 连接池使用率、p95。
注入：选择 20/200 台设备，t=10s 时断开 2s，带随机抖动重连。
观测：错误分类、重连耗时、重复率、丢弃、恢复时间。
停止条件：错误率 > 5% 或 DB 连接池持续打满 60s，立即停止注入。
结论：保留/修复/降级设计；记录 seed、场景、指标和日志片段。
```

与 Ch 12 的故障注入演练接上：Ch 12 关注单服务可观测性和最小注入，本章把它扩展到设备群和长时间窗口。Chaos 实验必须可重复（同一场景重跑结论一致）且可停止（有熔断条件），否则它会变成事故制造机。

## AI 日志归因：规则、embedding 与 LLM 的分工

### 先有结构化日志，再谈归因

日志归因的前提是字段固定且可关联：`ts`、`level`、`service`、`trace_id`、`device_id`、`msg`、`err`。如果日志只有 `fmt.Printf("timeout happened")`，再强的模型也只能猜。`trace_id` 要跨服务传播（HTTP header / MQTT payload / context），否则一次请求在 api、mqtt-ingest、db-writer 的日志无法串起来（见 Ch 12）。

### 规则版 triage：先跑确定性基线

规则版脚本做四件事：**规范化（去数字/UUID）→ 分类（按 err 关键词）→ 按 (service, level, category, template) 聚簇 → 用 trace_id 看跨服务链路**。实验目录 `ch30/tools/triage.py` 核心逻辑节选：

```python
RULES = [
    ("TLS_CERT", re.compile(r"certificate|x509", re.I)),
    ("DB_DUPLICATE", re.compile(r"duplicate key|unique constraint", re.I)),
    ("DB_TIMEOUT", re.compile(r"waiting for connection", re.I)),
    ("BROKER_DOWN", re.compile(r"connection refused", re.I)),
    ("NET_RESET", re.compile(r"connection reset|broken pipe", re.I)),
    ("TIMEOUT", re.compile(r"deadline exceeded|timeout", re.I)),
    ("AUTH_EXPIRED", re.compile(r"token is expired|jwt", re.I)),
]

def normalize(msg):
    msg = re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27,}", "<uuid>", msg, flags=re.I)
    msg = re.sub(r"\b\d+(?:\.\d+)?\b", "<n>", msg)
    return msg.lower().strip()
```

对 2113 行模拟日志（800 个 trace，约 72% 正常、28% 带错误/告警）运行：

```bash
python3 tools/triage.py logs/ingest.jsonl
```

真实输出（节选）：

```text
file=logs/ingest.jsonl lines=2113 error_or_warn=223
window_ts=1766500000..1766500032

== top clusters ==
  57  mqtt-ingest error TIMEOUT       publish ack timeout
        trace=tr-20261223-0027 dev=dev-080 err='context deadline exceeded'
        top_devices=[('dev-132', 3), ('dev-017', 2)]
  42  db-writer   error DB_DUPLICATE  insert failed
        trace=tr-20261223-0005 dev=dev-161 err='duplicate key value violates unique constraint'
        top_devices=[('dev-195', 2), ('dev-053', 2)]
  38  mqtt-ingest warn  NET_RESET     client disconnected
        trace=tr-20261223-0052 dev=dev-064 err='connection reset by peer'
  30  db-writer   error DB_TIMEOUT    query timeout
  25  auth        error AUTH_EXPIRED  jwt verify failed
  19  mqtt-ingest error BROKER_DOWN   broker connection refused
  12  ota-worker  error TLS_CERT      download failed

== trace correlation ==
traces=800 traces_spanning_multiple_services=800
  tr-20261223-0000: api -> db-writer -> mqtt-ingest
  tr-20261223-0003: api -> db-writer -> mqtt-ingest
```

读法：先看簇大小（57 条 publish ack timeout 是第一优先），再看 `top_devices` 是单设备异常还是全局问题，最后看 trace 链路判断根因位置。规则版优点是可解释、可审计、零外部依赖；缺点是同义表达（例如 `x509 expired` 和 `certificate verify failed`）会被拆成不同簇，需要维护正则。

### Embedding 与 LLM 的位置（guided）

- **Embedding 聚类**：把规范化后的 `msg + err` 向量化（本地模型或外部 embedding API），用余弦相似度/DBSCAN/HNSW 聚类，把语义相近但字面不同的错误合到一簇；簇内再保留原始样本和 `trace_id` 供人工核对。**不要把 device_id/token/用户数据直接送外部 embedding**，先脱敏（Ch 31）。
- **LLM 摘要**：把每个簇的 Top N 样本（已脱敏）、时间分布、服务链路、相关指标摘要给 LLM，要求输出「可能根因假设 + 证据引用 + 下一步排查命令 + 置信度」，并明确所有结论需人工验证。
- **防幻觉**：要求引用具体日志行/`trace_id`；禁止在没有日志证据时断言根因；把 LLM 输出标为 `hypothesis`，由规则和指标验证。
- **评估**：用带标签的故障注入（例如我们明确知道这次注入了 Broker 断开、DB 慢查询）做 ground truth，衡量聚类纯度、归因 Top-1/Top-3 命中率，而不是看摘要像不像专家。

**本章没有调用外部模型或 embedding 服务；以上 LLM/embedding 流程为 `guided`，规则脚本输出为实测。**

## 底层机制：背压、QoS 与测试台瓶颈从哪里来

一次 MQTT QoS 1 发布在系统里要穿过至少六层缓冲，每层都会「先吸收、再暴露」：

```
paho Publish() 返回 token ─▶ 客户端发送缓冲 ─▶ TCP 发送缓冲
       ▲                                              │
       │ PUBACK                                       ▼
  Broker 事件循环/路由 ─▶ 订阅者 TCP 缓冲 ─▶ paho 回调 ─▶ collector 锁
```

- **QoS 1 确认点**：`Publish` 调用返回不等于 Broker 已确认；`token.WaitTimeout` 等到 PUBACK 才算成功。Broker 只有在收到 SUBSCRIBE 匹配的订阅后才会转发，因此 `delivery` 延迟 = 发送延迟 + Broker 排队 + 订阅端回调排队。
- **重复从哪里来**：QoS 1 语义是「至少一次」。发送端在超时后重发、Broker 在会话恢复后重投、订阅端处理慢导致重传，都会产生重复。本章显式重发同一 `(device, seq)` 是最可控的重复来源；`SetCleanSession(true)` 则意味着不测持久会话恢复，真实设备断网场景需要 `CleanSession(false)` 的另一组用例。
- **背压的可见位置**：`pub_fail` 在客户端等待 PUBACK 超时时才增加；如果 Broker 或用例队列还能吸收，错误率仍为 0，但 p95 已经上升。完整测试台应在每层记 `in_flight`、队列深度、等待时间与丢弃，而不是只记最终成功数。
- **模拟器为什么会先满**：每个设备一个 goroutine + 独立 client 的连接/心跳/JSON 编解码/互斥锁回调都有 CPU 与内存成本；订阅端一个全局 `sync.Mutex` 保护 `seen` map，吞吐高时这把锁就是串行点。`seen` 记录还会随消息数增长，长时 soak 会变成内存泄漏。压测前先测空载发送端 CPU 与订阅端锁等待，才能区分「被测系统到顶」与「测试台到顶」。
- **ticker 与 coordinated omission**：用 ticker 固定周期发送，如果某次发送卡顿，下一轮会立刻补发，导致测出的延迟低估了「按计划发送时刻」的等待；严格延迟测试应记录 scheduled timestamp，用 `now - scheduled` 计算延迟。

## 进一步用法：把测试台做成可重复的断言流水线

测试台要从「跑一次看数字」变成「读 manifest → 执行 → 断言 → 报告」。一个场景 manifest 可以把本章所有参数和阈值固定下来：

```json
{
  "name": "200-devices-dup-disconnect",
  "seed": 20261223,
  "devices": 200,
  "rate_per_sec": 10,
  "messages_per_device": 50,
  "faults": {"dup_every": 20, "disconnect_every": 10},
  "assert": {
    "dropped_unique_max": 0,
    "drop_rate_max": 0.0,
    "ack_p95_ms_max": 20,
    "delivery_p95_ms_max": 50,
    "reconnects_min": 20
  }
}
```

执行器读取 manifest 后生成运行参数，采集输出并逐条断言；失败时保存 manifest、seed、原始输出和日志片段，成功时也保存一份摘要用于趋势对比。CI 里可以只跑短场景（例如 20 台、5 秒）做快速回归，nightly 跑 200–1000 台与长时 soak/chaos。

报告至少包含四类信息：

| 区块 | 内容 | 用途 |
|---|---|---|
| 场景 | seed、设备数、速率、故障表、代码版本 | 复现实验 |
| 结果 | 连接、QPS、p50/p95/p99、重复、丢弃、重连 | 判断是否达标 |
| 断言 | 每条阈值的实际值/期望值/通过与否 | CI 阻断依据 |
| 证据 | 错误日志簇、trace 示例、指标快照路径 | 归因与复盘 |

把测试台接进 Ch 27 的验证闭环、Ch 12 的可观测性、Ch 31 的数据边界：manifest 进仓库、结果进制品库、原始日志按保留期脱敏保存，LLM 只读取脱敏后的聚合簇。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用 |
|---|---|---|---|
| 一台设备一个 goroutine/client | 连接/会话/断连与真实设备一致 | 连接与内存随设备数线性增长 | 200–1000 台、协议与故障行为验证 |
| 少量连接复用多设备 topic | 资源省、能快速打高吞吐 | 测不到连接数与每设备会话/认证 | 只测 Broker 吞吐或消费者处理能力 |
| 多进程/多机模拟器 | 可扩展到万级设备 | 编排、日志汇总、时钟同步复杂 | 容量与重连风暴压测 |
| 进程内注入（重复/断连） | 可重复、无需特权 | 不覆盖真实网络丢包/分区 | CI 快速回归 |
| 代理/`tc netem`/命名空间 | 接近真实网络故障 | 需要权限与隔离环境 | 隔离环境下的延迟/丢包/分区 |
| 规则归因 | 可解释、稳定、零成本 | 同义表达拆簇、规则要维护 | 第一层基线、CI 告警 |
| Embedding 聚类 | 合并语义相近错误 | 需模型/向量库，可能漂移 | 大规模日志、规则难以覆盖 |
| LLM 归因 | 能综合多源假设、生成排查步骤 | 幻觉、隐私、成本、不可复现 | 人工辅助，不作为唯一裁决 |

## 踩雷集锦

1. **错误直觉：压测 QPS 上不去，一定是 Broker/服务不行。**
   实际：压测器自己会成为瓶颈——每设备 goroutine、JSON 序列化、回调里加锁、同步写日志都会先饱和。应同时采集模拟器 CPU、接收端 lag、`pub_fail` 和 p95；先证明发送端没满，再谈被测系统容量。
2. **错误直觉：没有报错就说明没有背压。**
   实际：缓冲区/队列会吸收短时积压，错误率在队列满之前一直是 0。必须统计 in-flight、队列深度、发布超时、consumer lag、等待时间，否则「0 error」只是还没溢出。
3. **错误直觉：故障注入随便 `kill` 一下、断一下就行。**
   实际：不可重复的注入无法归因，也无法回归；更危险的是在共享环境中重启了别人的 Broker/数据库。故障必须有 seed、时间、作用域、停止条件，并在隔离实例上执行。
4. **错误直觉：延迟看平均值就够了。**
   实际：本章实测 ack 平均在几毫秒，但 p99 是 p50 的 3 倍以上（9.84 vs 2.89 ms）；长尾会被平均值掩盖。IoT 平台还要看 p95/p99 和尾延迟随负载的变化。
5. **错误直觉：日志里有时间、级别和消息就能做归因。**
   实际：没有 `trace_id` 和 `device_id`，跨服务链路无法拼接，只能在单条日志上猜。先统一结构化字段与传播，再谈聚类/LLM。
6. **错误直觉：把 `device_id` 塞进 Prometheus label 就能按设备看指标。**
   实际：设备数 × 指标数会让时间序列基数爆炸（Ch 12）。设备维度放日志/trace 或预聚合表，指标 label 只用 `tenant`、`result`、`topic_type` 等有限枚举。
7. **错误直觉：压测数据可以直接写生产库，反正会删。**
   实际：测试流量会污染真实指标/告警，甚至触发自动扩缩容或计费；压测必须用隔离库、表前缀和独立凭据。

## 进阶：再往深一层

- **Coordinated omission**：本章用 ticker 固定节奏，若某次发送卡顿，后续消息会立刻补发，测出的延迟低估了「按计划应发送时刻」的等待。严格延迟测试应记录计划发送时间（scheduled timestamp），用 `now - scheduled` 计算，或使用支持 HdrHistogram 的负载工具。
- **连接风暴与退避**：真实设备断网恢复后会同时重连。测试台应支持重连抖动（jitter）与指数退避，并测量「恢复时间分布」，而不是只看最终连接数。
- **确定性回放**：把场景写成 manifest（设备数、seed、速率、故障时间表、断言阈值），测试台读取 manifest 执行；失败时保存完整场景，任何人可重放同一实验。
- **有界内存的重复检测**：本章 `seen` map 保存所有 `(device, seq)`，长时 soak 会无限增长。生产测试台应使用时间窗口/布隆过滤器/外部存储，并记录去重表大小，避免测试台自己内存泄漏。
- **AI 归因评测**：构造带已知故障标签的数据集（Broker 断连、DB 慢查询、证书过期、重复消息），评测规则、embedding、LLM 三种方案的 Top-1 命中率、误报率、成本和延迟；没有评测就不要把 LLM 放进自动告警链。
- **与 Ch 31 的边界**：日志可能含租户/设备敏感信息；外部 embedding/LLM 前要脱敏、最小化字段、记录数据流向与保留期。

## 动手练习

1. 把 `sim/main.go` 改成 `-devices 1000 -rate 2 -messages 5`，先检查 `ulimit -n` 与 Mosquitto 连接上限；观察 `connected`、`pub_fail`、p95 与模拟器 CPU，记录瓶颈出现在哪一侧。
2. 给模拟器加 `-out-of-order` 开关：每台设备按随机种子打乱部分消息顺序，订阅端统计逆序数量；验证消费端是否按 `seq` 做幂等/窗口处理。
3. 给 `triage.py` 增加一条规则：同一 `trace_id` 在 1 秒内跨 ≥2 个 service 出现 error 时，输出「传播链」；用现有 `logs/ingest.jsonl` 跑一遍并解释结果。
4. 设计一个 chaos 实验 manifest：20 台设备在 t=5s 断连 2s、重连带 200–800ms 抖动，断言恢复时间 < 15s、唯一消息丢失 0、p95 < 200ms。先在隔离 Broker（非 1883）上执行，再写清停止条件。

## 本章重点整理

- 测试台 = 设备模拟器群 + Broker + 被测服务 + 数据库 + 故障注入 + 日志/指标 + 断言报告；测试台本身也要被观测，避免发送端先饱和。
- 多设备模拟用「一台设备一个 goroutine/client」保留连接与会话语义；扩到 1000+ 台要分进程/机器、调 FD/Broker 限制、加抖动退避。
- 指标至少包含连接数、吞吐（QPS）、延迟分位（p50/p95/p99）、丢弃/重复、失败/超时；只看平均值会掩盖长尾和背压。
- 故障注入必须可重复（seed/场景 manifest）、可观测、可恢复，并在隔离实例上执行；共享 1883 的 Mosquitto 不能随意重启。
- Soak 看趋势（RSS/goroutine/FD/延迟漂移/表增长），不是「没挂就算过」；chaos 是带假设、稳态指标和停止条件的受控实验。
- 日志归因先结构化（trace_id/device_id/service），规则版做可解释基线，embedding 合并语义相近簇，LLM 只产出带证据的假设；外部调用标 `guided`。

## 自我检核

- [ ] 能画出测试台七个部件，并说明压测器自己成为瓶颈时如何发现
- [ ] 能解释 `sent_total`、`sent_unique`、`recv_total`、`recv_unique`、`dup_delivered`、`dropped_unique` 的区别
- [ ] 能说出至少 6 种故障注入方式及其观测指标，并知道哪些必须在隔离环境做
- [ ] 能区分 soak 测试和 chaos 实验的目标与通过标准
- [ ] 能解释 p95/p99 比平均值多告诉了你什么，以及 coordinated omission 的含义
- [ ] 能说明规则归因、embedding 聚类、LLM 归因各自的优缺点和适用位置
- [ ] 能解释为什么 `device_id` 不应作为 Prometheus label

## 延伸阅读

- **[OASIS MQTT 5.0 规范](https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html)**
  - **读哪里**：QoS 1/2 的投递语义、Session State、Keep Alive 与重连相关章节；
  - **学什么**：为什么 QoS 1 会重复、断连后会话如何恢复，以及这些语义如何影响测试断言；
  - **关联**：本章 QoS 1 压测、重复消息注入与 `dup_delivered` 统计。
- **[Eclipse Mosquitto — mosquitto.conf(5)](https://mosquitto.org/man/mosquitto-conf-5.html)**
  - **读哪里**：`max_connections`、`max_queued_messages`、`listener`、`persistence` 等配置说明；
  - **学什么**：Broker 的连接/队列限制与持久化行为，压测前该检查哪些参数；
  - **关联**：本章扩到 1000 台设备时的 Broker 配置与重连风暴。
- **[paho.mqtt.golang 文档](https://pkg.go.dev/github.com/eclipse/paho.mqtt.golang)**
  - **读哪里**：`ClientOptions`（`SetAutoReconnect`、`SetCleanSession`、超时）、`Token`、`Publish`；
  - **学什么**：客户端连接/发布/确认的生命周期，如何正确等待 QoS 1 的 PUBACK；
  - **关联**：本章模拟器的 `connect`、`Publish`、`WaitTimeout` 与 `ack_latency`。
- **[Principles of Chaos Engineering](https://principlesofchaos.org/)**
  - **读哪里**：Chaos Engineering 的定义、稳态假设、实验与减少爆炸半径的原则；
  - **学什么**：为什么 chaos 是受控实验而不是随机破坏，如何定义稳态与停止条件；
  - **关联**：本章 soak/chaos 章节与故障注入矩阵。
- **[Jepsen — Analyses](https://jepsen.io/analyses)**
  - **读哪里**：任选一篇数据库/消息系统分析，重点看其故障注入方式、历史记录与一致性检查；
  - **学什么**：如何把故障注入、可观测性与可验证不变量组合成一份可信的系统报告；
  - **关联**：本章测试台的断言/报告设计与「可重复故障」要求。
- **[The Tail at Scale](https://research.google/pubs/pub40801/)** — Dean & Barroso, CACM 2013
  - **读哪里**：关于尾延迟放大、p95/p99 与慢节点影响的章节；
  - **学什么**：为什么平均值会骗人，为什么大规模系统要针对尾延迟设计；
  - **关联**：本章 p50/p95/p99 输出与「只测平均延迟」踩雷。
- **[OpenTelemetry — Context Propagation](https://opentelemetry.io/docs/concepts/context-propagation/)**
  - **读哪里**：Context 传播、trace context 的跨进程传递方式；
  - **学什么**：如何让 `trace_id` 跨 HTTP/MQTT/异步任务传递，支撑日志归因；
  - **关联**：本章结构化日志与 trace correlation。

→ [Ch 31 AI 使用边界：密钥、Prompt Injection、数据合规、成本与评测](./31-ai-boundaries-safety-cost.md)
