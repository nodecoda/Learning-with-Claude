# Ch 12 — 可观测性与可靠性：日志、指标、追踪、告警与故障注入

> **目标**：给 IoT 平台装上可验证的"眼睛"和"刹车"：用结构化日志定位单条设备事件，用 Prometheus 指标回答聚合趋势，用 OpenTelemetry trace 还原调用链，以 SLI/SLO 和错误预算设计告警，并用可复现的故障注入演练验证系统在延迟、断网、Broker 重启和 DB 慢查询下的行为。

> **环境**：Ubuntu 26.04 x86_64，Go 1.26.8、OpenTelemetry Go SDK v1.48.0、paho.mqtt.golang 1.5.0、PostgreSQL 18.7、Mosquitto 2.0.22。Prometheus server 抓取、OTLP Collector 与 Grafana 为 `guided`（需要额外服务）；其余代码与输出均为 2026-12-23 本机实测。

## 为什么需要这个？

IoT 平台一出问题就是"多个进程 + 网络 + 设备"的组合故障：设备离线可能是 Wi-Fi、Broker、Go 消费者、PostgreSQL 或数据库连接池；你说"系统慢了"，可能是 Broker 堆积、下载限速、DB 慢查询或某租户的异常设备刷数据。只盯 CPU/内存会得到"机器很闲，但设备数据全丢了"的假绿。

可观测性解决的是**在没见过的故障里快速提出并验证假设**，不是装一个仪表盘：日志记录离散事实（谁、何时、对哪台设备、发生了什么），指标记录聚合趋势（成功率、延迟分布、在线率），追踪记录一次请求经过哪些组件、各花多久。可靠性则把"健康"定义成可度量的 SLI/SLO，用错误预算决定何时告警、何时暂停发布（Ch 11）、何时回滚（Ch 13）。

## 先建立直觉

把一次遥测写入看成一条穿过平台的旅程，三支柱分别回答不同问题：

```
设备 --MQTT--> Broker --订阅--> Go ingest --SQL--> PostgreSQL
                                       |
        request_id / device_id / trace_id 一起往下传
                                       |
   ┌───────────────────────────────────┼───────────────────────────────────┐
   │ logs（一条条事件，带字段）        │ metrics（聚合数字）               │ traces（一次链路） │
   │ "10:03:02 dev-001 写库失败        │ ingest_requests_total{result=     │ mqtt.receive      │
   │  request_id=req-4 err=timeout"    │  "error"} 1；p95=300ms            │  └─ db.insert 5ms │
   └───────────────────────────────────┴───────────────────────────────────┴───────────────────┘
```

排障时的分工：**"到底哪台设备哪条消息出事了？"看日志；"多大比例、持续多久、有没有超预算？"看指标；"慢在哪一段、是谁调的？"看追踪。** 反过来用（拿日志算全局错误率、拿指标查单台设备、拿追踪做长期统计）都会在规模上来后付出惨重成本。

## 三支柱在 IoT 平台的落点

| 支柱 | 回答的问题 | 典型数据 | 关键风险 | 本课做法 |
|---|---|---|---|---|
| Logs | 单条事件发生了什么 | JSON 行：`request_id`、`device_id`、`tenant`、`status`、`err` | 打敏感信息；无关联字段成孤岛；量大成本高 | `log/slog` JSON handler，固定字段，采样/分级 |
| Metrics | 聚合趋势与告警 | counter/gauge/histogram，带低基数 label | 高基数 label 爆炸；分位数算错 | 手写 Prometheus 文本格式，label 只用 `result`/`tenant` |
| Traces | 一次调用链的耗时与依赖 | trace/span：`mqtt.receive` → `db.insert` | 全量采样开销大；上下文不传播 | OTel SDK 本地 span 实测，Collector/尾部采样为 `guided` |

IoT 的特殊点是**设备维度天然高基数**：每台设备都有 `device_id`，把它塞进 Prometheus label 会让时间序列数 = 设备数 × 指标数；所以 `device_id` 只进日志/trace 的 attribute，指标只按 `tenant`、`result`、`topic_type` 等有限枚举聚合。需要"单设备视图"时用日志查询或物化到业务表，而不是新建指标 label。

## 结构化日志与指标暴露：一个可运行进程

下面的 `obs.go` 同时做两件事：`/ingest` 用 `log/slog` 输出 JSON 日志（带 `request_id`、`device_id`、`status`、`took_ms`），并更新手写 Prometheus 指标（counter、gauge、histogram）；`/metrics` 按 Prometheus 文本暴露格式输出。`sleep_ms` 与 `fail=1` 还是后文故障注入的入口。

```go
package main

import (
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

type histogram struct {
	bounds []float64
	counts []int
	sum    float64
	n      int
}

func (h *histogram) observe(v float64) {
	h.n++
	h.sum += v
	for i, b := range h.bounds {
		if v <= b {
			h.counts[i]++
		}
	}
}

func (h *histogram) write(w io.Writer, name string) {
	fmt.Fprintf(w, "# HELP %s End-to-end ingest latency\n# TYPE %s histogram\n", name, name)
	for i, b := range h.bounds {
		fmt.Fprintf(w, "%s_bucket{le=\"%g\"} %d\n", name, b, h.counts[i])
	}
	fmt.Fprintf(w, "%s_bucket{le=\"+Inf\"} %d\n%s_sum %.6f\n%s_count %d\n", name, h.n, name, h.sum, name, h.n)
}

func main() {
	logger := slog.New(slog.NewJSONHandler(os.Stdout, nil))
	var mu sync.Mutex
	ok, bad, seq := 0, 0, atomic.Int64{}
	h := &histogram{bounds: []float64{0.005, 0.01, 0.05, 0.1, 0.5}, counts: make([]int, 5)}

	mux := http.NewServeMux()
	mux.HandleFunc("/ingest", func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		id := seq.Add(1)
		if ms, _ := strconv.Atoi(r.URL.Query().Get("sleep_ms")); ms > 0 {
			time.Sleep(time.Duration(ms) * time.Millisecond)
		}
		fail := r.URL.Query().Get("fail") == "1"
		status := http.StatusOK
		if fail {
			status = http.StatusServiceUnavailable
		}
		dur := time.Since(start)
		mu.Lock()
		if fail {
			bad++
		} else {
			ok++
		}
		h.observe(dur.Seconds())
		mu.Unlock()
		attrs := []any{
			slog.String("request_id", fmt.Sprintf("req-%d", id)),
			slog.String("device_id", r.URL.Query().Get("device")),
			slog.Int("status", status),
			slog.Float64("took_ms", float64(dur.Microseconds())/1000),
		}
		if fail {
			logger.Error("ingest failed", append(attrs, slog.String("err", "downstream unavailable"))...)
		} else {
			logger.Info("ingest ok", attrs...)
		}
		w.WriteHeader(status)
	})
	mux.HandleFunc("/metrics", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		mu.Lock()
		defer mu.Unlock()
		fmt.Fprintln(w, "# HELP iot_ingest_requests_total HTTP ingest requests by result")
		fmt.Fprintln(w, "# TYPE iot_ingest_requests_total counter")
		fmt.Fprintf(w, "iot_ingest_requests_total{result=\"ok\"} %d\n", ok)
		fmt.Fprintf(w, "iot_ingest_requests_total{result=\"error\"} %d\n", bad)
		fmt.Fprintln(w, "# HELP iot_devices_online Devices with heartbeat within 90s")
		fmt.Fprintln(w, "# TYPE iot_devices_online gauge")
		fmt.Fprintln(w, "iot_devices_online{tenant=\"acme\"} 2")
		h.write(w, "iot_ingest_duration_seconds")
	})
	fmt.Println("listening on 127.0.0.1:18091")
	_ = http.ListenAndServe("127.0.0.1:18091", mux)
}
```

测四类请求（10ms、100ms、300ms 正常路径 + 一个失败）并抓取 `/metrics`：

```bash
go build -o obs obs.go
./obs & sleep 0.5
curl -s -o /dev/null "http://127.0.0.1:18091/ingest?device=acme/dev-001&sleep_ms=10"
curl -s -o /dev/null "http://127.0.0.1:18091/ingest?device=acme/dev-001&sleep_ms=100"
curl -s -o /dev/null "http://127.0.0.1:18091/ingest?device=acme/dev-002&sleep_ms=300"
curl -s -o /dev/null "http://127.0.0.1:18091/ingest?device=acme/dev-003&fail=1"
curl -s http://127.0.0.1:18091/metrics
```

真实日志输出（每行一条 JSON，字段可被 `jq`/Loki 直接过滤）：

```text
listening on 127.0.0.1:18091
{"time":"2026-12-23T15:50:43.021669084Z","level":"INFO","msg":"ingest ok","request_id":"req-1","device_id":"acme/dev-001","status":200,"took_ms":10.135}
{"time":"2026-12-23T15:50:43.128560992Z","level":"INFO","msg":"ingest ok","request_id":"req-2","device_id":"acme/dev-001","status":200,"took_ms":100.223}
{"time":"2026-12-23T15:50:43.43515705Z","level":"INFO","msg":"ingest ok","request_id":"req-3","device_id":"acme/dev-002","status":200,"took_ms":300.417}
{"time":"2026-12-23T15:50:43.441038291Z","level":"ERROR","msg":"ingest failed","request_id":"req-4","device_id":"acme/dev-003","status":503,"took_ms":0.002,"err":"downstream unavailable"}
```

`/metrics` 真实输出：

```text
# HELP iot_ingest_requests_total HTTP ingest requests by result
# TYPE iot_ingest_requests_total counter
iot_ingest_requests_total{result="ok"} 3
iot_ingest_requests_total{result="error"} 1
# HELP iot_devices_online Devices with heartbeat within 90s
# TYPE iot_devices_online gauge
iot_devices_online{tenant="acme"} 2
# HELP iot_ingest_duration_seconds End-to-end ingest latency
# TYPE iot_ingest_duration_seconds histogram
iot_ingest_duration_seconds_bucket{le="0.005"} 1
iot_ingest_duration_seconds_bucket{le="0.01"} 1
iot_ingest_duration_seconds_bucket{le="0.05"} 2
iot_ingest_duration_seconds_bucket{le="0.1"} 2
iot_ingest_duration_seconds_bucket{le="0.5"} 4
iot_ingest_duration_seconds_bucket{le="+Inf"} 4
iot_ingest_duration_seconds_sum 0.410779
iot_ingest_duration_seconds_count 4
```

逐项读这个输出：

- **Counter 单调递增**，按 `result` 拆分，得到成功率 `3/4=75%`；不要再用 label 拆 `device_id`，否则每台设备每个 result 都是一条新时间序列。
- **Gauge 是瞬时值**，本例固定为 2 台在线设备；真实实现由心跳时间计算或定时刷新，不随每次请求抖动。
- **Histogram 的 bucket 是累计计数**：`le="0.5"` 为 4，`le="+Inf"` 必须等于 `_count`；`_sum` 是观测值总和（秒）。`le="0.005"` 的 1 来自那个失败请求（0.002ms），说明失败请求也会进入延迟统计——这是有意为之，但要看业务定义是否只统计成功请求。
- **不要平均 p99**：多个实例/时间窗的 p99 不能做算术平均；PromQL 用 `histogram_quantile(0.95, sum by (le) (rate(iot_ingest_duration_seconds_bucket[5m])))` 聚合 bucket。启动 Prometheus server 抓取 `127.0.0.1:18091/metrics` 的 scrape 配置与告警求值属于 `guided`（需要 Prometheus 进程）。

## OpenTelemetry：最小 trace 实测

OpenTelemetry 的核心模型：一次请求是一个 **trace**（同一个 `trace_id`），内部由 **span** 组成树（`span_id` + `parent_span_id`），每个 span 有名称、起止时间、属性（attributes）和状态；跨进程通过 W3C `traceparent` 头/MQTT user property 传播上下文。IoT 里常见的 span 划分是：`mqtt.receive`（Broker 消费）→ `db.insert`（落库）→ `redis.publish`/`ws.push`（Ch 08）。

下面的最小程序用 OTel Go SDK 建两个父子 span，并用内存 exporter 导出（不依赖外部 Collector）；`go get` 解析到 `go.opentelemetry.io/otel v1.48.0`：

```go
package main

import (
	"context"
	"fmt"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
)

func main() {
	exp := tracetest.NewInMemoryExporter()
	tp := sdktrace.NewTracerProvider(
		sdktrace.WithSyncer(exp),
		sdktrace.WithSampler(sdktrace.AlwaysSample()),
	)
	defer tp.Shutdown(context.Background())
	otel.SetTracerProvider(tp)

	tr := tp.Tracer("iot-ingest")
	ctx, root := tr.Start(context.Background(), "mqtt.receive")
	root.SetAttributes(
		attribute.String("device.id", "acme/dev-001"),
		attribute.String("messaging.system", "mqtt"),
	)
	time.Sleep(3 * time.Millisecond)
	_, db := tr.Start(ctx, "db.insert")
	db.SetAttributes(
		attribute.String("db.system", "postgresql"),
		attribute.String("db.operation", "INSERT"),
	)
	time.Sleep(5 * time.Millisecond)
	db.End()
	root.End()

	for _, s := range exp.GetSpans() {
		parent := "-"
		if s.Parent.IsValid() {
			parent = s.Parent.SpanID().String()
		}
		fmt.Printf("name=%-12s trace_id=%s span_id=%s parent=%s dur=%s\n",
			s.Name, s.SpanContext.TraceID(), s.SpanContext.SpanID(), parent,
			s.EndTime.Sub(s.StartTime).Round(time.Millisecond))
		for _, kv := range s.Attributes {
			fmt.Printf("  attr %s=%v\n", kv.Key, kv.Value.AsInterface())
		}
	}
}
```

```bash
go mod init iotlab/otel
go get go.opentelemetry.io/otel go.opentelemetry.io/otel/sdk
go mod tidy && go run .
```

真实输出（trace/span id 每次随机；重点看同 trace 与父子关系）：

```text
name=db.insert    trace_id=ab0d8e58a649daadc374151a4bfac010 span_id=28cf17ee1f8823fc parent=e9b57ff8c87b67e1 dur=5ms
  attr db.system=postgresql
  attr db.operation=INSERT
name=mqtt.receive trace_id=ab0d8e58a649daadc374151a4bfac010 span_id=e9b57ff8c87b67e1 parent=- dur=8ms
  attr device.id=acme/dev-001
  attr messaging.system=mqtt
```

`db.insert` 的 `parent` 等于 `mqtt.receive` 的 `span_id`，说明上下文正确传播。生产部署要接 OTLP exporter（`otlphttp`/`otlpgrpc`）把 span 发到 Collector，并在 Collector 做批处理、尾部采样与多后端导出；这部分需要 Collector 进程，本课标 `guided`。日志侧应把同一个 `trace_id` 写进 slog 字段，才能从日志跳到 trace。

## SLI / SLO / 错误预算与告警设计

先定义 **SLI（指标化的服务质量）**，再定 **SLO（目标值 + 时间窗口）**，错误预算 = `1 - SLO`。IoT 平台建议至少覆盖四条用户旅程：

| SLI | 计算 | 示例 SLO（30 天） | 预算 |
|---|---|---|---|
| 遥测写入成功率 | 成功 ingest / 总 ingest | 99.9% | 43.2 分钟不可用 |
| 写入延迟 | 成功请求 P95/P99（histogram） | P95 < 200ms，P99 < 500ms | 超出窗口比例 |
| 设备在线率 | 90s 内有心跳设备 / 应在线设备 | ≥ 99% | 允许约 7.2 小时/月不达标 |

错误预算换算示例（30 天 = 43200 分钟）：99.9% → 43.2 分钟；99.95% → 21.6 分钟；99.5% → 216 分钟（3 小时 36 分）。SLO 不是越严越好：预算耗尽时要有明确策略（冻结发布/只修可靠性，见 Ch 13 的变更闸门），否则 SLO 只是墙上的数字。

告警不要"每个阈值越线就叫"：单点抖动会造成告警风暴。用**多窗口 + 持续时间 + 聚合**区分"正在快速烧预算"和"慢性劣化"：

| 告警类型 | 例子 | 窗口/条件 | 动作 | 误报控制 |
|---|---|---|---|---|
| 快速燃烧（Page） | ingest 错误率骤升 | 5 分钟错误率 > 5% 且 1 小时错误率 > 1% | 立即呼人/回滚 | 双窗确认，`for: 2m`，按 tenant 聚合 |
| 慢性燃烧（Ticket） | P95 连续超标 | 6 小时 P95 > 200ms | 工作时间处理 | 长窗口平滑，排除计划维护 |
| 设备离线 | 在线率低于 SLO | 在线率 < 99% 持续 15m | 运维排查 | 按租户/区域聚合，排除批量配网窗口 |

## 故障注入演练：延迟、断网、Broker 重启、DB 慢查询

**1）延迟与错误注入（应用层）**：复用前面的 `obs.go`，用 `sleep_ms` 模拟下游变慢、`fail=1` 模拟依赖错误，观察 `/ingest` 的 `curl` 耗时与指标：

```bash
curl -s -o /dev/null -w 'normal  status=%{http_code} time=%{time_total}s\n' 'http://127.0.0.1:18091/ingest?device=acme/dev-001'
curl -s -o /dev/null -w 'sleep300 status=%{http_code} time=%{time_total}s\n' 'http://127.0.0.1:18091/ingest?device=acme/dev-001&sleep_ms=300'
curl -s -o /dev/null -w 'fail503  status=%{http_code} time=%{time_total}s\n' 'http://127.0.0.1:18091/ingest?device=acme/dev-001&fail=1'
```

```text
normal  status=200 time=0.000403s
sleep300 status=200 time=0.300883s
fail503  status=503 time=0.000284s
```

**2）断网与 Broker 重启（网络/基础设施层）**：为了不碰系统共享 Broker，实验起一个私有 Mosquitto（18884）和一个本地 TCP 故障代理（18885 → 18884，`/outage?on=1` 会关闭现存连接并拒绝新连接，模拟设备侧断网）。MQTT 客户端带 `AutoReconnect`，每 250ms 发一条 QoS 1 遥测；运维脚本在 1.5s 时断网 2s，再在恢复后 1.5s `kill -9` Broker 并重启。先建模块并编译：`go mod init iotlab/fault && go get github.com/eclipse/paho.mqtt.golang@v1.5.0 && go mod tidy && go build -o proxy proxy.go && go build -o client client.go`。

```go
// proxy.go：监听 18885，转发到 18884；/outage?on=1 关闭所有连接并拒绝新连接
package main

import (
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"strconv"
	"sync"
	"sync/atomic"
)

func main() {
	var down atomic.Bool
	var mu sync.Mutex
	conns := map[net.Conn]bool{}
	ln, err := net.Listen("tcp", "127.0.0.1:18885")
	if err != nil { log.Fatal(err) }
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil { return }
			if down.Load() { c.Close(); continue }
			u, err := net.Dial("tcp", "127.0.0.1:18884")
			if err != nil { c.Close(); continue }
			mu.Lock()
			conns[c], conns[u] = true, true
			mu.Unlock()
			go func() { _, _ = io.Copy(u, c); c.Close(); u.Close() }()
			go func() { _, _ = io.Copy(c, u); c.Close(); u.Close() }()
		}
	}()
	http.HandleFunc("/outage", func(w http.ResponseWriter, r *http.Request) {
		on, _ := strconv.ParseBool(r.URL.Query().Get("on"))
		down.Store(on)
		n := 0
		if on {
			mu.Lock()
			for c := range conns { c.Close(); n++ }
			conns = map[net.Conn]bool{}
			mu.Unlock()
		}
		fmt.Fprintf(w, "outage=%v dropped=%d\n", on, n)
	})
	log.Fatal(http.ListenAndServe("127.0.0.1:18093", nil))
}
```

```go
// client.go：通过故障代理连接，启用自动重连与退避，持续发布遥测
package main

import (
	"fmt"
	"sync/atomic"
	"time"

	mqtt "github.com/eclipse/paho.mqtt.golang"
)

func main() {
	var ok, fail, lost, connects atomic.Int64
	opts := mqtt.NewClientOptions().AddBroker("tcp://127.0.0.1:18885").
		SetClientID("ch12-fault").SetAutoReconnect(true).SetConnectRetry(true).
		SetMaxReconnectInterval(500 * time.Millisecond).
		SetOnConnectHandler(func(mqtt.Client) { fmt.Printf("[client] connected #%d\n", connects.Add(1)) }).
		SetConnectionLostHandler(func(_ mqtt.Client, err error) {
			lost.Add(1)
			fmt.Printf("[client] connection lost: %v\n", err)
		})
	c := mqtt.NewClient(opts)
	if tok := c.Connect(); tok.Wait() && tok.Error() != nil { panic(tok.Error()) }
	defer c.Disconnect(100)
	tick, end := time.NewTicker(250*time.Millisecond), time.After(10*time.Second)
	for seq := 1; ; seq++ {
		select {
		case <-end:
			fmt.Printf("[client] done ok=%d failed=%d lost=%d connects=%d\n",
				ok.Load(), fail.Load(), lost.Load(), connects.Load())
			return
		case <-tick.C:
			tok := c.Publish("acme/dev-001/telemetry", 1, false, []byte(fmt.Sprintf(`{"seq":%d}`, seq)))
			if !tok.WaitTimeout(200*time.Millisecond) || tok.Error() != nil { fail.Add(1) } else { ok.Add(1) }
		}
	}
}
```

```bash
mosquitto -p 18884 -v > broker.log 2>&1 & BROKER=$!
./proxy & PROXY=$!
sleep 0.5; ./client & CLIENT=$!
sleep 1.5; curl -s 'http://127.0.0.1:18093/outage?on=1'     # 断网
sleep 2.2; curl -s 'http://127.0.0.1:18093/outage?on=0'     # 网络恢复
sleep 1.5; kill -9 $BROKER; sleep 1.8                        # Broker 崩溃
mosquitto -p 18884 -v >> broker.log 2>&1 & BROKER2=$!        # Broker 重启
wait $CLIENT; kill $PROXY $BROKER2 2>/dev/null
```

真实输出（客户端日志；两次 `connection lost: EOF` 分别是断网与 Broker 被杀）：

```text
outage=true dropped=2
outage=false dropped=0
[client] connected #1
[client] connection lost: EOF
[client] connected #2
[client] connection lost: EOF
[client] connected #3
[client] done ok=24 failed=16 lost=2 connects=3
```

**3）DB 慢查询与超时（数据层）**：用 `pg_sleep` 模拟慢 SQL，再用 `statement_timeout` 做故障隔离，避免一行慢查询拖垮连接池：

```sql
\timing on
SELECT pg_sleep(0.5);
SET statement_timeout = '100ms';
SELECT pg_sleep(0.5);
RESET statement_timeout;
```

```text
Timing is on.
 pg_sleep 
----------
 
(1 row)

Time: 502.133 ms
SET
Time: 0.516 ms
ERROR:  canceling statement due to statement timeout
Time: 100.809 ms
RESET
Time: 0.548 ms
```

## 底层机制：指标拉取、上下文传播与告警求值

```
设备 --MQTT--> Broker --> Go ingest --SQL--> PostgreSQL
                              |  request_id / device_id / trace_id
                              +--> stdout JSON logs（按字段检索）
                              +--> /metrics 内存累计 <-- Prometheus 定时拉取
                              +--> span 结束 --> exporter --> Collector（采样）
Prometheus 规则定时求值 --> 连续 for 满足 --> Alertmanager --> 抑制/路由 --> 值班
```

1. **为什么指标是拉取**：进程只在内存累加 counter/histogram，`/metrics` 暴露当前快照；Prometheus 每 15s 抓一次，`rate()`/`increase()` 用相邻样本算增量，进程重启导致 counter 归零由 `rate` 自动处理。
2. **trace 如何跨组件**：`context.Context` 在进程内传递父 span；跨进程把 `traceparent` 放进 HTTP header 或 MQTT user property，接收端解析后创建子 span；导出前由头采样或 Collector 尾采样决定保留。
3. **告警如何求值**：规则按周期对 PromQL 求值，条件连续满足 `for` 指定时长才触发；双窗口规则同时要求短窗和长窗越界，避免单点抖动；`trace_id` 写进日志即可从告警下钻到具体请求。

## 进一步用法与真实场景

- **生产栈**：Prometheus 抓指标 + Alertmanager 路由/抑制 + Loki/ES 存日志 + Tempo/Jaeger 存 trace，Grafana 在一个面板里下钻；采集与脱敏放 OTel Collector，Prometheus 远程写做长期存储（外部服务均为 `guided`）。
- **IoT 专属视图**：按租户看 ingest 成功率/P95/在线率，按 `hw_model` 看 OTA 成功率与重试，按 Broker/DB 实例看饱和度；面板与告警共用同一 SLI 定义，避免"面板绿、告警红"。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用情境 |
|---|---|---|---|
| `slog` JSON + 字段规范 | 可检索、可关联、易接 Loki/ES | 需要字段命名与脱敏纪律；量大要采样 | 默认选择（本课方案） |
| 手工 Prometheus 文本 / `client_golang` | 无外部依赖/标准库即可；格式透明 | 手写 histogram 易错；生产建议 `client_golang` | 教学与轻量服务；生产用官方库 |
| OTel SDK + Collector | 厂商中立、trace/log/metric 关联、尾部采样 | 组件与配置多；上下文传播要覆盖 MQTT/HTTP | 多服务/多后端，Ch 13 部署阶段 |

## 踩雷集锦

1. **错误直觉：`device_id`、`request_id` 都放进 Prometheus label，定位更方便。** → **实际行为**：每个 label 取值组合都是一条独立时间序列；10 万台设备 × 多个指标直接把 TSDB 内存和抓取成本打爆。`device_id`/`request_id` 放日志与 trace attribute，指标只保留 `tenant`、`result` 等有限枚举。
2. **错误直觉：日志里把请求头、MQTT 密码、JWT 原文打出来，便于排查。** → **实际行为**：日志系统往往权限更宽、保留更久，token/证书私钥/手机号会长期泄漏；还可能被日志注入伪造行。用 allowlist 字段，敏感值脱敏/哈希，永不记录 `Authorization`、密码、私钥与完整 payload 中的隐私字段。
3. **错误直觉：每个设备一个告警，阈值越线就立刻 page。** → **实际行为**：一次 Broker 抖动或批量配网会造成成千上万条告警，值班人被淹没而漏掉真正根因。按 tenant/设备组聚合、使用多窗口燃烧率、`for` 持续时间与抑制规则（inhibition），单设备异常走工单/日志。
4. **错误直觉：CPU/内存没满，系统就是健康的。** → **实际行为**：连接池等待、Broker 队列积压、DB 慢查询会让业务成功率暴跌但 CPU 仍很低；只看资源指标会得到假绿。告警第一层必须基于业务 SLI（写入成功率、P95 延迟、设备在线率、OTA 成功率）。

## 进阶：再往深一层

- **日志-指标-追踪三者关联**：在 slog 字段里写 `trace_id`，Grafana/Loki 可从日志跳 Tempo/Jaeger；在 span 上记录 `request_id` 与 `tenant`，告警面板可从指标下钻到具体 trace 和日志行。
- **SLO 工程化**：用燃烧率（burn rate）而非静态阈值：短窗（5m）抓快速故障，长窗（1h/6h）抓慢性劣化；错误预算政策写进变更流程——预算耗尽时自动停止非必要发布（衔接 Ch 13 的 CI/CD 闸门）。
- **混沌工程原则**：先写稳态假设（如"1 分钟内 ingest 成功率 ≥ 99.5%"），控制爆炸半径（单租户/单实例/私有 Broker），准备自动中止条件，再做实验并记录结论。本章的代理与 `sleep_ms` 是可控最小实验；生产用 Toxiproxy/Chaos Mesh/iptables（`guided`）。

## 动手练习

1. **制造高基数事故**：给 `iot_ingest_requests_total` 增加 `device_id` label，发 100 个不同 device 的请求，数一数 `/metrics` 里出现多少条时间序列；再改成 `tenant`+`result`，对比序列数与查询复杂度。
2. **日志脱敏**：在 `obs.go` 的日志里故意加入 `token` 字段，模拟一次泄漏；再写一个 `ReplaceAttr` 或字段 allowlist 去掉它，并用 `grep` 验证输出中不再出现。
3. **多窗口告警演练**：用 `fail=1` 持续 30 秒制造错误率尖峰，按本章表格设计一条"5m > 5% 且 1h > 1%"的双窗规则（可先用脚本/伪 PromQL 实现），比较单窗阈值与双窗的触发次数。

## 本章重点整理

- 三支柱分工：日志查单事件（带 `request_id`/`device_id`），指标看聚合趋势与告警（低基数 label），trace 还原调用链（`trace_id`/`span_id`/parent）。
- Prometheus 文本格式：counter 单调、gauge 瞬时、histogram bucket 累计且 `+Inf == _count`；分位数用 bucket 聚合后 `histogram_quantile`，不要平均 p99。
- SLI 从用户旅程定义（写入成功率、P95 延迟、设备在线率、OTA 成功率），SLO 配错误预算；告警用多窗口燃烧率 + 聚合 + 持续时间，避免按单设备 page。
- 故障注入要覆盖延迟、断网、Broker 重启、DB 慢查询，并同时观察日志/指标/trace 与 SLO 是否越界；先写稳态假设、控制爆炸半径。
- 高基数 label、日志泄密、告警风暴、只看资源指标不看业务 SLI，是上线后最常见的四类可观测性事故。

## 自我检核

- [ ] 能说出 logs/metrics/traces 各自回答什么问题，以及为什么 `device_id` 不该进 Prometheus label
- [ ] 能手写一个 counter/gauge/histogram 的 Prometheus 暴露片段，并解释 bucket 累计值与 `_sum`/`_count` 的关系
- [ ] 能给"遥测写入成功率 99.9%"算出 30 天错误预算，并设计一条双窗口告警规则

## 延伸阅读

- **[Google SRE Book — Service Level Objectives](https://sre.google/sre-book/service-level-objectives/)** — 读哪里：SLI/SLO/错误预算与"用户旅程"小节；学什么：如何从业务定义 SLI，避免把系统指标当 SLO；关联：本章 SLI/SLO 表与错误预算换算。
- **[Google SRE Workbook — Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)** — 读哪里：多窗口多燃烧率告警的设计与误报权衡；学什么：为什么不要按静态阈值告警、如何选窗口；关联：本章告警设计表与踩雷 3。
- **[Prometheus Documentation — Histograms and summaries](https://prometheus.io/docs/practices/histograms/)** — 读哪里：bucket、`histogram_quantile`、聚合分位数的陷阱；学什么：为什么不能平均分位数、如何设计 bucket；关联：本章 `/metrics` 输出与踩雷 5。
- **[OpenTelemetry Documentation — Traces](https://opentelemetry.io/docs/concepts/signals/traces/)** — 读哪里：trace/span、context propagation、sampling 概念；学什么：如何把 MQTT 消费到 DB 写入串成一条链路；关联：本章 OTel 最小示例与 Collector `guided` 部分。

→ [Ch 13 部署与交付：Docker Compose、CI/CD 与 Kubernetes 基础](./13-deployment-cicd.md)
