# 练习 A — 后端 API + MQTT 设备接入

> **目标**：把 Ch 03–09 的 Go HTTP、校验、PostgreSQL/TimescaleDB、MQTT 订阅与幂等写入拼成一个能端到端演示的后端：HTTP 和 MQTT 两条入口共用同一套校验和入库逻辑，最后用 `curl`、`mosquitto_pub`、`psql` 验证。

> **环境**：Go 1.26.8、PostgreSQL 18.7 + TimescaleDB 2.25.1（`postgres://iot:iot@127.0.0.1:5432/iotlab`）、Mosquitto 2.0.22（`127.0.0.1:1883`）。本练习命令与输出均为 2026-12-23 本机实测。

## 背景与动机

真实 IoT 平台里，一条遥测可能从 HTTP（测试工具、网关转发）或 MQTT（设备直连）进来。两条路如果各写一套逻辑，很快会出现：HTTP 能校验温度范围、MQTT 忘了；HTTP 会去重、MQTT 重复消息会写两遍；最后面板看到的“最新值”取决于谁先到。

本练习把后端切成三个清晰角色：

```
HTTP POST /api/v1/telemetry ─┐
                             ├─→ validateTelemetry → ingest（同一事务）
MQTT devices/+/telemetry ────┘                              ↓
                                              practice_a_dedup（幂等）
                                              practice_a_telemetry（时序表）
Device registry: practice_a_devices ← 外键约束设备必须已登记
```

设备必须先在 `practice_a_devices` 登记，否则返回 `404 unknown_device`。这是设备管理（Ch 10）的最小雏形：先有身份，再收数据。

## 任务规格

### 功能范围

实现一个 Go 服务，同时提供 HTTP API 和 MQTT 订阅：

1. `POST /api/v1/telemetry`：接收 JSON 遥测，校验后入库；重复 `(device_id, msg_id)` 返回 200 且不重复写。支持 `Content-Type: application/json`。
2. `GET /api/v1/devices/{id}/latest`：返回某设备最新一条遥测；未知设备与“设备存在但没有遥测”要返回不同错误。
3. `GET /healthz`：数据库可连接且 MQTT 已连接时返回 200，否则 503。
4. 订阅 `devices/+/telemetry`，QoS 1；主题中的设备 ID 必须与 payload 的 `device_id` 一致。
5. 用表 `practice_a_devices`、`practice_a_telemetry`（TimescaleDB hypertable）、`practice_a_dedup`；所有表名以 `practice_a_` 开头，结束后可整体清理。
6. HTTP 与 MQTT 共用同一校验函数与同一入库事务；`source` 字段记录 `http` 或 `mqtt`。

### JSON 格式与校验规则

```json
{
  "device_id": "dev-001",
  "msg_id": "m-20261223-001",
  "time": "2026-12-23T15:45:00Z",
  "temperature": 24.1,
  "humidity": 47.5
}
```

| 字段 | 类型 | 规则 | 失败处理 |
|---|---|---|---|
| `device_id` | string | 匹配 `^[a-zA-Z0-9_-]{3,32}$`，且已在设备表登记 | 格式错 422；未登记 404 |
| `msg_id` | string | 匹配 `^[a-zA-Z0-9_.:-]{1,64}$`，同一设备内唯一 | 格式错 422 |
| `time` | string | RFC3339，不能为零值，不能超过当前时间 5 分钟 | 格式/范围错 422 |
| `temperature` | number | `[-40, 85]`，单位 °C | 越界 422 |
| `humidity` | number | `[0, 100]`，单位 %RH | 越界 422 |

此外：请求体上限 4096 字节（超过 413）；未知字段、非法 JSON、尾随垃圾一律 400。`msg_id` 是幂等键，**同一个逻辑事件重发必须复用同一个 `msg_id`**；如果设备把新测量错误地复用旧 `msg_id`，会被当作重复丢弃。

### HTTP 状态码

| 接口 | 状态 | 响应体示例 | 含义 |
|---|---|---|---|
| `POST /api/v1/telemetry` | 201 | `{"status":"accepted","duplicate":false,...}` | 首次写入 |
| 同上 | 200 | `{"status":"duplicate","duplicate":true,...}` | 幂等命中，未新增行 |
| 同上 | 400 | `{"error":"invalid_json"}` | 非法 JSON / 未知字段 |
| 同上 | 413 | `{"error":"payload_too_large"}` | 超过 4096 字节 |
| 同上 | 422 | `{"error":"validation_failed","detail":"..."}` | 字段规则不通过 |
| 同上 | 404 | `{"error":"unknown_device"}` | 设备未登记 |
| `GET .../latest` | 200 | `{"device_id":...,"source":"mqtt",...}` | 最新一条 |
| 同上 | 404 | `{"error":"unknown_device"}` 或 `{"error":"no_telemetry"}` | 设备不存在 / 尚无数据 |
| `GET /healthz` | 200 / 503 | `{"status":"ok","db":"ok","mqtt":"connected"}` | 依赖状态 |

### MQTT 约定

- Topic：`devices/{device_id}/telemetry`，订阅通配 `devices/+/telemetry`，QoS 1。
- Payload：与 HTTP 相同的 JSON 结构；`device_id` 必须等于 topic 第二段。
- QoS 1 是 **at least once**：Broker 可能重复投递。服务用 `practice_a_dedup(device_id, msg_id)` 主键去重；重复消息只记日志，不写第二行。
- 开发期匿名连接 `127.0.0.1:1883`；生产认证/TLS 在 Ch 05、Ch 19，不在本练习范围内。

### 数据模型

- `practice_a_devices(id text primary key, name text not null, created_at timestamptz)`：设备注册表。
- `practice_a_telemetry(time timestamptz, device_id text, msg_id text, temperature float8, humidity float8, source text, received_at timestamptz)`：Timestamps 作为 hypertable 分区键，按 `(device_id, time desc)` 建索引。
- `practice_a_dedup(device_id text, msg_id text, primary key(device_id, msg_id))`：幂等键。和外键一起保证“设备存在才写数据、重复消息不写两行”。

### 验收标准

1. 服务启动后自动建表，`timescaledb_information.hypertables` 能看到 `practice_a_telemetry`。
2. HTTP 正常入库 201；同一 `msg_id` 重发 200 duplicate；数据库只多一行。
3. `mosquitto_pub -q 1` 发同一 payload 两次，数据库只多一行；`latest` 返回 MQTT 来源且时间最新的一条。
4. 非法 JSON、未知设备、越界温度、超大 body、无遥测设备分别得到规格中的状态码。
5. 服务结束后用 SQL 清理三张 `practice_a_*` 表，不影响库中其它数据。

## 期望输出示例

一次完整验收的关键输出（真实结果）：

```text
$ curl -sS -i -X POST http://127.0.0.1:18080/api/v1/telemetry \
  -H 'Content-Type: application/json' \
  -d '{"device_id":"dev-001","msg_id":"http-1","time":"2026-12-23T15:40:00Z","temperature":23.4,"humidity":48.2}'
HTTP/1.1 201 Created
{"device_id":"dev-001","duplicate":false,"msg_id":"http-1","status":"accepted"}

# 同一 payload 再发一次
HTTP/1.1 200 OK
{"device_id":"dev-001","duplicate":true,"msg_id":"http-1","status":"duplicate"}

$ curl -sS http://127.0.0.1:18080/api/v1/devices/dev-001/latest
{"device_id":"dev-001","msg_id":"mqtt-1","time":"2026-12-23T15:45:00Z","temperature":24.1,"humidity":47.5,"source":"mqtt"}
```

## 如果你卡住了

1. **HTTP 201 之后马上查不到**：检查事务是不是忘了 `Commit`；`defer tx.Rollback` 在 commit 后执行是安全的，但 commit 之前不能把连接还给 pool。
2. **MQTT 回调收不到消息**：先确认订阅在 Connect 成功之后完成；`OnConnect` 回调里订阅能同时覆盖重连。再看 topic 是否精确匹配 `devices/+/telemetry`。
3. **重复消息写了两行**：不要在业务代码里“先 SELECT 再 INSERT”，并发下会竞态；用 `INSERT ... ON CONFLICT DO NOTHING` 加 `RowsAffected()` 判断。
4. **`latest` 返回旧值**：按 `time DESC` 排，并用 `received_at DESC` 做同时间的稳定次序；不要按自增 ID 拍脑袋。
5. **设备不存在却报 500**：外键错误要显式检查，或者先在同一事务里查设备是否存在；不要把所有数据库错误都当 500。

## 实现步骤建议

- **Step 1：建模块与最小 HTTP 服务**：`go mod init iotlab/practicea`，先让 `GET /healthz` 能监听 18080，再逐步加依赖。
- **Step 2：建表与设备注册**：写 `initSchema` 建 `practice_a_devices`、`practice_a_telemetry`、索引和 `practice_a_dedup`；用 `create_hypertable(..., if_not_exists => TRUE)`，再用 psql 插入 `dev-001`。
- **Step 3：共享校验与入库**：`ingest(ctx, msg, source)` 在一个事务里查设备、插 dedup、插 telemetry；HTTP/MQTT 只负责解析传输层。
- **Step 4：接 HTTP 端点**：`MaxBytesReader` + `DisallowUnknownFields`，区分 400/413/422/404；`latest` 先查设备，再查最新一条。
- **Step 5：接 MQTT 并验收**：`OnConnect` 里订阅 `devices/+/telemetry` QoS 1，校验 topic 设备 ID 与 payload 一致；按输出示例跑 HTTP、MQTT、重复与异常输入。

## 完整参考解答

**写完后再看**，否则你会只学到抄代码。

<details>
<summary>点开参考实作</summary>

```go
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"os/signal"
	"regexp"
	"strings"
	"syscall"
	"time"

	mqtt "github.com/eclipse/paho.mqtt.golang"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

const maxBody = 4096

var (
	deviceIDPattern = regexp.MustCompile(`^[a-zA-Z0-9_-]{3,32}$`)
	msgIDPattern    = regexp.MustCompile(`^[a-zA-Z0-9_.:-]{1,64}$`)
)

type telemetry struct {
	DeviceID    string    `json:"device_id"`
	MsgID       string    `json:"msg_id"`
	Time        time.Time `json:"time"`
	Temperature float64   `json:"temperature"`
	Humidity    float64   `json:"humidity"`
}

type app struct {
	pool *pgxpool.Pool
	mqtt mqtt.Client
}

type ingestResult struct {
	Duplicate bool
}

func main() {
	dsn := os.Getenv("DATABASE_URL")
	if dsn == "" {
		dsn = "postgres://iot:iot@127.0.0.1:5432/iotlab"
	}
	mqttURL := os.Getenv("MQTT_URL")
	if mqttURL == "" {
		mqttURL = "tcp://127.0.0.1:1883"
	}
	addr := os.Getenv("HTTP_ADDR")
	if addr == "" {
		addr = "127.0.0.1:18080"
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	pool, err := pgxpool.New(ctx, dsn)
	if err != nil {
		log.Fatalf("connect db: %v", err)
	}
	defer pool.Close()
	if err := initSchema(ctx, pool); err != nil {
		log.Fatalf("init schema: %v", err)
	}

	a := &app{pool: pool}
	a.mqtt = newMQTTClient(mqttURL, a.handleMQTT)
	if token := a.mqtt.Connect(); !token.WaitTimeout(5*time.Second) || token.Error() != nil {
		log.Fatalf("mqtt connect: %v", token.Error())
	}
	defer a.mqtt.Disconnect(250)

	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", a.healthz)
	mux.HandleFunc("POST /api/v1/telemetry", a.postTelemetry)
	mux.HandleFunc("GET /api/v1/devices/{id}/latest", a.latestTelemetry)

	srv := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()
	log.Printf("listening on %s, mqtt=%s", addr, mqttURL)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(err)
	}
}

func initSchema(ctx context.Context, pool *pgxpool.Pool) error {
	_, err := pool.Exec(ctx, `
CREATE TABLE IF NOT EXISTS practice_a_devices (
  id text PRIMARY KEY,
  name text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS practice_a_telemetry (
  time timestamptz NOT NULL,
  device_id text NOT NULL REFERENCES practice_a_devices(id) ON DELETE CASCADE,
  msg_id text NOT NULL,
  temperature double precision NOT NULL,
  humidity double precision NOT NULL,
  source text NOT NULL CHECK (source IN ('http', 'mqtt')),
  received_at timestamptz NOT NULL DEFAULT now()
);
SELECT create_hypertable('practice_a_telemetry', 'time', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS practice_a_telemetry_device_time_idx
  ON practice_a_telemetry (device_id, time DESC);
CREATE TABLE IF NOT EXISTS practice_a_dedup (
  device_id text NOT NULL,
  msg_id text NOT NULL,
  PRIMARY KEY (device_id, msg_id)
);`)
	return err
}

func newMQTTClient(rawURL string, handler mqtt.MessageHandler) mqtt.Client {
	opts := mqtt.NewClientOptions().
		AddBroker(rawURL).
		SetClientID("practice-a-ingest").
		SetCleanSession(false).
		SetAutoReconnect(true).
		SetConnectRetry(true).
		SetConnectRetryInterval(time.Second).
		SetOnConnectHandler(func(c mqtt.Client) {
			token := c.Subscribe("devices/+/telemetry", 1, handler)
			if !token.WaitTimeout(5*time.Second) || token.Error() != nil {
				log.Printf("mqtt subscribe: %v", token.Error())
			} else {
				log.Printf("mqtt subscribed: devices/+/telemetry qos=1")
			}
		})
	return mqtt.NewClient(opts)
}

func (a *app) healthz(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()
	if err := a.pool.Ping(ctx); err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "degraded", "db": "error"})
		return
	}
	mqttStatus := "connected"
	if !a.mqtt.IsConnected() {
		mqttStatus = "disconnected"
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "degraded", "db": "ok", "mqtt": mqttStatus})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok", "db": "ok", "mqtt": mqttStatus})
}

func (a *app) postTelemetry(w http.ResponseWriter, r *http.Request) {
	var msg telemetry
	if err := decodeStrictJSON(w, r.Body, &msg); err != nil {
		var maxErr *http.MaxBytesError
		switch {
		case errors.As(err, &maxErr):
			writeJSON(w, http.StatusRequestEntityTooLarge, map[string]string{"error": "payload_too_large"})
		default:
			writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid_json"})
		}
		return
	}
	if reason := validateTelemetry(msg); reason != "" {
		writeJSON(w, http.StatusUnprocessableEntity, map[string]string{"error": "validation_failed", "detail": reason})
		return
	}
	res, err := a.ingest(r.Context(), msg, "http")
	switch {
	case errors.Is(err, errUnknownDevice):
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "unknown_device"})
	case err != nil:
		log.Printf("ingest http: %v", err)
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "storage_error"})
	case res.Duplicate:
		writeJSON(w, http.StatusOK, map[string]any{"status": "duplicate", "duplicate": true, "device_id": msg.DeviceID, "msg_id": msg.MsgID})
	default:
		writeJSON(w, http.StatusCreated, map[string]any{"status": "accepted", "duplicate": false, "device_id": msg.DeviceID, "msg_id": msg.MsgID})
	}
}

func (a *app) latestTelemetry(w http.ResponseWriter, r *http.Request) {
	deviceID := r.PathValue("id")
	var exists bool
	if err := a.pool.QueryRow(r.Context(), `SELECT EXISTS(SELECT 1 FROM practice_a_devices WHERE id=$1)`, deviceID).Scan(&exists); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "storage_error"})
		return
	}
	if !exists {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "unknown_device"})
		return
	}
	var out struct {
		DeviceID    string    `json:"device_id"`
		MsgID       string    `json:"msg_id"`
		Time        time.Time `json:"time"`
		Temperature float64   `json:"temperature"`
		Humidity    float64   `json:"humidity"`
		Source      string    `json:"source"`
	}
	err := a.pool.QueryRow(r.Context(), `
SELECT device_id, msg_id, time, temperature, humidity, source
FROM practice_a_telemetry
WHERE device_id=$1
ORDER BY time DESC, received_at DESC
LIMIT 1`, deviceID).Scan(&out.DeviceID, &out.MsgID, &out.Time, &out.Temperature, &out.Humidity, &out.Source)
	if errors.Is(err, pgx.ErrNoRows) {
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "no_telemetry"})
		return
	}
	if err != nil {
		log.Printf("latest: %v", err)
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "storage_error"})
		return
	}
	writeJSON(w, http.StatusOK, out)
}

func (a *app) handleMQTT(_ mqtt.Client, m mqtt.Message) {
	parts := strings.Split(m.Topic(), "/")
	if len(parts) != 3 || parts[0] != "devices" || parts[2] != "telemetry" {
		log.Printf("mqtt reject topic %q", m.Topic())
		return
	}
	topicDevice := parts[1]
	if len(m.Payload()) > maxBody {
		log.Printf("mqtt reject %s: payload_too_large", m.Topic())
		return
	}
	var msg telemetry
	dec := json.NewDecoder(bytes.NewReader(m.Payload()))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&msg); err != nil {
		log.Printf("mqtt reject %s: invalid_json", m.Topic())
		return
	}
	if msg.DeviceID != topicDevice {
		log.Printf("mqtt reject %s: device_id mismatch (%q)", m.Topic(), msg.DeviceID)
		return
	}
	if reason := validateTelemetry(msg); reason != "" {
		log.Printf("mqtt reject %s: %s", m.Topic(), reason)
		return
	}
	res, err := a.ingest(context.Background(), msg, "mqtt")
	if errors.Is(err, errUnknownDevice) {
		log.Printf("mqtt reject %s: unknown_device", m.Topic())
		return
	}
	if err != nil {
		log.Printf("mqtt ingest %s: %v", m.Topic(), err)
		return
	}
	log.Printf("mqtt stored device=%s msg_id=%s duplicate=%v", msg.DeviceID, msg.MsgID, res.Duplicate)
}

var errUnknownDevice = errors.New("unknown device")

func (a *app) ingest(ctx context.Context, msg telemetry, source string) (ingestResult, error) {
	tx, err := a.pool.Begin(ctx)
	if err != nil {
		return ingestResult{}, err
	}
	defer tx.Rollback(ctx)

	var exists bool
	if err := tx.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM practice_a_devices WHERE id=$1)`, msg.DeviceID).Scan(&exists); err != nil {
		return ingestResult{}, err
	}
	if !exists {
		return ingestResult{}, errUnknownDevice
	}
	tag, err := tx.Exec(ctx, `
INSERT INTO practice_a_dedup (device_id, msg_id) VALUES ($1, $2)
ON CONFLICT (device_id, msg_id) DO NOTHING`, msg.DeviceID, msg.MsgID)
	if err != nil {
		return ingestResult{}, err
	}
	if tag.RowsAffected() == 0 {
		if err := tx.Commit(ctx); err != nil {
			return ingestResult{}, err
		}
		return ingestResult{Duplicate: true}, nil
	}
	_, err = tx.Exec(ctx, `
INSERT INTO practice_a_telemetry (time, device_id, msg_id, temperature, humidity, source)
VALUES ($1, $2, $3, $4, $5, $6)`,
		msg.Time, msg.DeviceID, msg.MsgID, msg.Temperature, msg.Humidity, source)
	if err != nil {
		return ingestResult{}, err
	}
	if err := tx.Commit(ctx); err != nil {
		return ingestResult{}, err
	}
	return ingestResult{}, nil
}

func validateTelemetry(msg telemetry) string {
	switch {
	case !deviceIDPattern.MatchString(msg.DeviceID):
		return "device_id must match ^[a-zA-Z0-9_-]{3,32}$"
	case !msgIDPattern.MatchString(msg.MsgID):
		return "msg_id must match ^[a-zA-Z0-9_.:-]{1,64}$"
	case msg.Time.IsZero():
		return "time is required (RFC3339)"
	case msg.Time.After(time.Now().Add(5 * time.Minute)):
		return "time is too far in the future"
	case math.IsNaN(msg.Temperature) || msg.Temperature < -40 || msg.Temperature > 85:
		return "temperature must be within [-40, 85]"
	case math.IsNaN(msg.Humidity) || msg.Humidity < 0 || msg.Humidity > 100:
		return "humidity must be within [0, 100]"
	default:
		return ""
	}
}

func decodeStrictJSON(w http.ResponseWriter, body io.ReadCloser, dst any) error {
	dec := json.NewDecoder(http.MaxBytesReader(w, body, maxBody))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	if dec.More() {
		return fmt.Errorf("trailing data")
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return fmt.Errorf("trailing data")
	}
	return nil
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
```

**解答说明**：HTTP 与 MQTT 共用 `validateTelemetry` 和 `ingest`，校验/幂等不会分叉；事务里先查设备、再插入 `practice_a_dedup`，只有 dedup 插入成功才写 `practice_a_telemetry`。MQTT 用固定 ClientID + `CleanSession(false)`，重连后 Broker 重投时仍由 `msg_id` 去重。

### 在本机跑通（实测）

```bash
mkdir practice-a && cd practice-a
go mod init iotlab/practicea    # 粘贴上面的 main.go
go mod tidy && go build -o practice-a .
```

```text
go: creating new go.mod: module iotlab/practicea
go: found github.com/eclipse/paho.mqtt.golang in github.com/eclipse/paho.mqtt.golang v1.5.2
go: found github.com/jackc/pgx/v5 in github.com/jackc/pgx/v5 v5.13.0
```

终端 1 起服务，终端 2 登记设备并检查（输出节选）：

```bash
export DATABASE_URL='postgres://iot:iot@127.0.0.1:5432/iotlab'
./practice-a
# 另一个终端
psql "$DATABASE_URL" -c "INSERT INTO practice_a_devices (id,name) VALUES ('dev-001','Lab sensor');"
curl -sS http://127.0.0.1:18080/healthz
```

```text
listening on 127.0.0.1:18080, mqtt=tcp://127.0.0.1:1883
{"db":"ok","mqtt":"connected","status":"ok"}
```

异常输入实测（状态码与 body）：

```bash
curl -sS -i -X POST http://127.0.0.1:18080/api/v1/telemetry -H 'Content-Type: application/json' -d '{"device_id":"dev-001",'
# 未知设备、越界温度、5000 字节 body 分别用 dev-999、temperature=99、@/tmp/oversize.json
```

```text
HTTP/1.1 400 Bad Request
{"error":"invalid_json"}

HTTP/1.1 404 Not Found
{"error":"unknown_device"}

HTTP/1.1 422 Unprocessable Entity
{"detail":"temperature must be within [-40, 85]","error":"validation_failed"}

HTTP/1.1 413 Request Entity Too Large
{"error":"payload_too_large"}
```

MQTT QoS 1 重投与入库结果：

```bash
MSG='{"device_id":"dev-001","msg_id":"mqtt-1","time":"2026-12-23T15:45:00Z","temperature":24.1,"humidity":47.5}'
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -t devices/dev-001/telemetry -m "$MSG"
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -t devices/dev-001/telemetry -m "$MSG"
curl -sS http://127.0.0.1:18080/api/v1/devices/dev-001/latest
psql "$DATABASE_URL" -Atqc "SELECT (SELECT count(*) FROM practice_a_telemetry), (SELECT count(*) FROM practice_a_dedup);"
```

```text
{"device_id":"dev-001","msg_id":"mqtt-1","time":"2026-12-23T15:45:00Z","temperature":24.1,"humidity":47.5,"source":"mqtt"}
2|2
2026/12/23 15:50:14 mqtt stored device=dev-001 msg_id=mqtt-1 duplicate=false
2026/12/23 15:50:14 mqtt stored device=dev-001 msg_id=mqtt-1 duplicate=true
```

`2|2` 是 `http-1` 与 `mqtt-1` 各一行、重复 `mqtt-1` 未新增的结果。

清理（只删本练习的表）：

```bash
psql "$DATABASE_URL" -c 'DROP TABLE IF EXISTS practice_a_telemetry, practice_a_dedup, practice_a_devices CASCADE;'
```

</details>

## 测试用例

| 输入 | 预期输出 | 说明 |
|---|---|---|
| 正常 HTTP，温度 23.4 | 201 `accepted`，表内 1 行 | 正常路径 |
| 温度 -40/85、湿度 0/100 | 201 `accepted` | 闭区间边界 |
| 同一 `device_id`+`msg_id` 重发 | 200 `duplicate:true`，行数不变 | 幂等 |
| MQTT 同一 payload 发两次（QoS 1） | `duplicate=false` 后 `duplicate=true`，行数不变 | at-least-once 去重 |
| 非法 JSON | 400 `invalid_json` | 解析失败 |
| 未登记设备 `dev-999` | 404 `unknown_device` | 注册表约束 |
| 温度 99 / 湿度 150 | 422 `validation_failed` | 范围校验 |
| 5000 字节 body | 413 `payload_too_large` | 资源保护 |
| 已登记但无遥测的设备 | 404 `no_telemetry` | 与未知设备区分 |
| MQTT topic 与 payload 设备不一致 | 拒绝并记日志，不写库 | 防串设备 |

## 延伸挑战（加分）

- **批量写入**：`POST /api/v1/telemetry/batch`，最多 100 条，整批一个事务；说明“部分失败回滚”还是“逐条报告”。
- **去重窗口**：当前 `msg_id` 永久去重；改成 24 小时内去重并分析存储增长。
- **告警阈值**：温度 > 60°C 或湿度 > 90% 写 `practice_a_alerts`，同设备 5 分钟内只告警一次。
- **压测**：并发打 HTTP，观察 `pgxpool` 连接数、P99 与重复请求是否仍幂等。
- **设备注册 API**：加 `POST/GET /api/v1/devices`，并补上名称长度校验。

## 自我检核

- [ ] 能画出 HTTP/MQTT 到同一 `ingest` 的调用路径，并解释为什么不能各写一套校验
- [ ] 能说明 QoS 1 为什么可能重复，以及 `practice_a_dedup` 如何保证只写一行
- [ ] 能解释“先 SELECT 再 INSERT”的并发竞态，以及 `ON CONFLICT DO NOTHING` 如何避免
- [ ] 能说清楚 `unknown_device` 与 `no_telemetry` 为什么是两个不同的 404
- [ ] 能用日志和 psql 计数证明重复 MQTT 消息没有产生重复行

下一章从前端视角接入这些 API：先补齐 TypeScript 类型系统与 React 渲染心智模型，再做实时面板。

→ [Ch 14 给后端工程师的 TypeScript + React 心智模型](./14-typescript-react-mental-model.md)
