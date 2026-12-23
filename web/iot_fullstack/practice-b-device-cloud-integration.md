# 练习 B — 设备端 + 模拟器 + 云端联调

> **目标**：把一个可断网、可重连、可幂等的 Go 设备模拟器接到最小云端（MQTT + PostgreSQL + HTTP 查询），跑通设备注册 → MQTT 连接 → 周期遥测 → 命令应答 → 离线缓存补发 → OTA 状态上报，并用 psql/curl/日志证明每一步。

> **环境**：Ubuntu 26.04 x86_64（8 vCPU / 15 GiB），Go 1.26.8，PostgreSQL 18.7（库 `iotlab`，DSN `postgres://iot:iot@127.0.0.1:5432/iotlab`），Mosquitto 2.0.22（`127.0.0.1:1883`，匿名开发配置）。HTTP 服务使用 `127.0.0.1:18221`。本练习不依赖 ESP32 实板；本章输出为 2026-12-23 本机实测。

## 背景与动机

Ch 09/10/11 给了你云端侧的主题/QoS、设备身份/影子、OTA 状态机；Ch 17–22 给了设备侧任务模型、Wi-Fi 重连、MQTT 断网缓存、OTA/NVS、掉电恢复和测试方法。现在把它们放进同一条时间线：设备先注册，连上 MQTT，周期上报；中途断网/重启，恢复后补发；云端下发命令并检查 ack；最后推一次 OTA，状态从 `downloading` 走到 `success`。

现实里最常坏的不是单个接口，而是边界：设备离线时命令被直接丢掉、重连后旧序号覆盖新状态、重复 QoS 1 消息写两行、OTA 状态乱序、模拟器没有真正走 MQTT。这个练习故意把“断网 10 条积压 + 命令超时 + 重复 `seq` + 非法 JSON + OTA 状态流”放在一次运行里，要求你用数据库行数、HTTP 响应和日志同时证明。

## 任务规格

实现一个 Go 程序 `practiceb`，两个子命令：`cloud` 最小云端、`sim` 设备模拟器。可以复用 Practice A 的 Go 服务，也可以按本练习实现最小云端；不要求 React、认证或完整 OTA 下载器。

### 功能范围

1. `./practiceb cloud`：连接 PostgreSQL 与 Mosquitto，自动建 `practice_b_*` 表；提供 `POST /api/v1/devices` 与 `GET /api/v1/devices/{id}/telemetry`；订阅 telemetry、cmd/ack、ota/status 三个主题；定时把超时 pending 命令标为 `timeout`。
2. `./practiceb sim register NAME`：向云端 HTTP 注册设备，重复注册幂等（首次 201，后续 200）。
3. `./practiceb sim offline N`：不连 MQTT，连续追加 N 条遥测到 JSONL 缓冲；`seq` 从已有最大序号继续；`SPOOL_MAX` 默认 100，达到上限必须显式失败，不能静默丢数据。
4. `./practiceb sim online N LISTEN`：读入缓冲、连接 MQTT、订阅命令；先逐条补发缓冲（全部成功后清空），再每 200ms 上报 N 条实时遥测；处理 `set_interval` 与 `ota` 命令并在 `cmd/ack` 上应答。
5. 命令路径：先向 `practice_b_commands` 插入 `pending` 记录，再用 `mosquitto_pub` 发布命令；设备 ack 把记录改成 `acked`；`CMD_TIMEOUT_S` 秒内无 ack 则后台扫描改成 `timeout`。
6. OTA 路径：收到 `ota` 命令后 ack `ok`，依次发布 `downloading → verifying → applying → success`，云端写入 `practice_b_ota_events`，同一 `(device_id,version,state)` 去重。

> 说明：为了把重点放在设备—云协议闭环，最小云端只提供注册与查询 HTTP API；命令由 psql 登记 `pending` 记录，再用 `mosquitto_pub` 模拟控制面发布（这是题目允许的最小范围）。生产平台应把“写 pending + 发布”做成同一控制面 API/事务；把这套流程收成控制面 API 是自然扩展。

### MQTT 主题与 JSON 契约

| 主题 | 方向 | QoS | 用途 |
|---|---|---|---|
| `practice-b/devices/{id}/telemetry` | 设备 → 云 | 1 | 遥测 |
| `practice-b/devices/{id}/cmd` | 云 → 设备 | 1 | 命令 |
| `practice-b/devices/{id}/cmd/ack` | 设备 → 云 | 1 | 命令应答 |
| `practice-b/devices/{id}/ota/status` | 设备 → 云 | 1 | OTA 状态 |

```json
{"device_id":"demo-001","seq":1,"ts":"2026-12-23T17:30:56Z","temperature":21,"humidity":46}
{"request_id":"req-2001","type":"ota","params":{"version":"1.3.0"}}
{"device_id":"demo-001","request_id":"req-2001","status":"ok"}
{"device_id":"demo-001","version":"1.3.0","state":"downloading"}
```

校验规则：`device_id` 必须与 topic 第二段一致；`seq > 0`；`ts` 非零；`temperature ∈ [-40,85]`；`humidity ∈ [0,100]`；非法 JSON/字段直接拒绝并记日志。

### 数据模型

- `practice_b_devices(device_id PK, name, created_at)`：设备注册表，遥测/命令/OTA 都以外键约束设备必须先登记。
- `practice_b_telemetry(device_id, seq, ts, temperature, humidity, PK(device_id,seq))`：`ON CONFLICT DO NOTHING` 保证重复 `seq` 不写第二行。
- `practice_b_commands(request_id PK, device_id, type, status CHECK, created_at, acked_at)`：状态机 `pending → acked|failed|timeout`。
- `practice_b_ota_events(id, device_id, version, state, created_at, UNIQUE(device_id,version,state))`：记录 OTA 阶段，供 `string_agg` 检查顺序。

### 验收标准

1. 模拟器注册后 `practice_b_devices` 有 `demo-001`；响应 201（首次）或 200（重复），不是手动跳过外键。
2. 离线 10 条后 spool 恰好 10 行；在线补发加 2 条实时数据后，`curl` 返回 `seq=1..12` 共 12 条，数据库计数一致。
3. 重复 `seq=12` 的 MQTT 消息不新增行；非法 JSON 被拒绝；`SELECT count(*),min(seq),max(seq)` 得到 `12|1|12`。
4. 离线期间 `req-timeout-1` 超时为 `timeout`；在线 `set_interval`（`req-1001`）与 `ota`（`req-2001`）按 `request_id` 更新为 `acked`，`psql` 可查状态。
5. OTA 状态聚合成 `downloading>verifying>applying>success`，不能倒序或重复。
6. `SPOOL_MAX=3` 时离线写第 4 条失败，spool 保持 3 行；全部测试结束后清理 `practice_b_*` 表并释放 18221 端口。

## 期望输出示例

关键验收输出应类似下面这样（完整真实运行片段见参考解答）：

```text
2026/12/23 17:32:51 device registered device_id=demo-001 status=201
10 ./spool-demo-001.jsonl
req-timeout-1|timeout
req-1001|acked
req-2001|acked
1.3.0|downloading>verifying>applying>success
telemetry_count|12|1|12
```

## 如果你卡住了：5 个卡点

1. **先注册再发遥测**：`practice_b_telemetry` 有外键，没注册就入库会被拒绝。先让 `sim register` 调 HTTP，确认返回 200/201，再用 psql 查 `practice_b_devices`。
2. **序号断了**：离线模式每次启动都要 `loadSpool` 找最大 `seq`，在线补发后再从 `maxSeq+1` 继续；不要每次从 1 开始，否则会与数据库主键冲突。
3. **缓冲清了但消息没发完**：不能一开始就 `os.Truncate`；只有所有缓冲消息都发布成功后才清空。中途失败保留 spool，重连后重发由 `(device_id,seq)` 幂等兜底。
4. **命令 ack 查不到命令**：先插入 `practice_b_commands` 再 `mosquitto_pub`，否则 ack 的 `UPDATE ... WHERE request_id=...` 影响 0 行。设备侧记得先订阅 `cmd` 再开始发数据。
5. **超时没触发**：超时扫描用的 `CMD_TIMEOUT_S` 要设小（实验用 2 秒），并让 `status='pending'` 的命令 `created_at` 早于 `now()-timeout`；用 `psql` 看 `created_at` 和 `status`，不要只盯日志。

## 实现步骤建议

### Step 1：建最小云端与表结构
写 `cloud` 子命令：连接 PostgreSQL，执行 `initSchema`，启动 HTTP `POST /api/v1/devices` 与 `GET /api/v1/devices/{id}/telemetry`；先验证注册 201/重复注册 200。

### Step 2：接 MQTT 消费与落库
订阅 `telemetry`、`cmd/ack`、`ota/status` 三主题；遥测用 `INSERT ... ON CONFLICT DO NOTHING`；启动每 500ms 扫描一次 `pending` 命令超时。

### Step 3：设备模拟器离线模式
实现 `sim register` 与 `sim offline N`：JSONL 追加并 `Sync`，从已有文件续 `seq`，超过 `SPOOL_MAX` 显式报错；此时不创建 MQTT 连接。

### Step 4：在线补发、命令与 OTA
实现 `sim online N LISTEN`：连接并订阅 `cmd`，先 flush spool，再周期上报；处理 `set_interval`/`ota` 并发布 ack，OTA 按顺序发四个状态。

### Step 5：端到端验收
起云端，跑注册、离线 10 条、离线命令超时、在线补发、在线命令、OTA、重复 `seq`、非法 JSON；最后用 `curl` 和 `psql` 核对，并清理 `practice_b_*`。

## 完整参考解答

**写完再看！不要偷看**，否则模拟器和云端哪个在“演”你都分不清。

<details>
<summary>展开完整参考实现与实测输出</summary>

固定模块与依赖版本（本机 Go 1.26.8 已实测可编译）：

```bash
mkdir -p practice-b && cd practice-b
go mod init iotlab/practiceb
go get github.com/eclipse/paho.mqtt.golang@v1.5.0 github.com/jackc/pgx/v5/pgxpool@v5.7.6
go build -o practiceb .
```

```go
// main.go
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	mqtt "github.com/eclipse/paho.mqtt.golang"
	"github.com/jackc/pgx/v5/pgxpool"
)

type telemetry struct {
	DeviceID    string    `json:"device_id"`
	Seq         int64     `json:"seq"`
	TS          time.Time `json:"ts"`
	Temperature float64   `json:"temperature"`
	Humidity    float64   `json:"humidity"`
}
type command struct {
	RequestID string         `json:"request_id"`
	Type      string         `json:"type"`
	Params    map[string]any `json:"params"`
}
type cloud struct {
	pool    *pgxpool.Pool
	mqtt    mqtt.Client
	timeout int
}
type simulator struct {
	device, spool string
	client        mqtt.Client
	ready         chan struct{}
}

func main() {
	if len(os.Args) < 2 { log.Fatal("usage: practiceb cloud|sim ...") }
	switch os.Args[1] {
	case "cloud":
		runCloud()
	case "sim":
		runSim(os.Args[2:])
	default:
		log.Fatalf("unknown command %q", os.Args[1])
	}
}
func env(k, def string) string {
	if v := os.Getenv(k); v != "" { return v }
	return def
}

// ---------- cloud ----------
func runCloud() {
	dsn := env("DATABASE_URL", "postgres://iot:iot@127.0.0.1:5432/iotlab")
	mqttURL := env("MQTT_URL", "tcp://127.0.0.1:1883")
	addr := env("HTTP_ADDR", "127.0.0.1:18221")
	timeout := 30
	if v, _ := strconv.Atoi(os.Getenv("CMD_TIMEOUT_S")); v > 0 { timeout = v }
	ctx := context.Background()
	pool, err := pgxpool.New(ctx, dsn)
	if err != nil { log.Fatalf("db: %v", err) }
	defer pool.Close()
	if err := initSchema(ctx, pool); err != nil { log.Fatalf("schema: %v", err) }
	c := &cloud{pool: pool, timeout: timeout}
	opts := mqtt.NewClientOptions().AddBroker(mqttURL).
		SetClientID(fmt.Sprintf("practice-b-cloud-%d", os.Getpid())).SetAutoReconnect(true).
		SetOnConnectHandler(func(cl mqtt.Client) {
			for _, f := range []string{"practice-b/devices/+/telemetry", "practice-b/devices/+/cmd/ack", "practice-b/devices/+/ota/status"} {
				cl.Subscribe(f, 1, c.handleMQTT)
			}
			log.Printf("mqtt subscribed: telemetry/ack/ota qos=1")
		})
	c.mqtt = mqtt.NewClient(opts)
	if tok := c.mqtt.Connect(); !tok.WaitTimeout(5*time.Second) || tok.Error() != nil {
		log.Fatalf("mqtt: %v", tok.Error())
	}
	defer c.mqtt.Disconnect(250)
	go c.timeoutLoop(ctx)
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/v1/devices", c.registerDevice)
	mux.HandleFunc("GET /api/v1/devices/{id}/telemetry", c.getTelemetry)
	log.Printf("cloud listening on %s mqtt=%s cmd_timeout=%ds", addr, mqttURL, timeout)
	if err := http.ListenAndServe(addr, mux); err != nil { log.Fatal(err) }
}

func initSchema(ctx context.Context, pool *pgxpool.Pool) error {
	_, err := pool.Exec(ctx, `
CREATE TABLE IF NOT EXISTS practice_b_devices (
  device_id text PRIMARY KEY, name text NOT NULL, created_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS practice_b_telemetry (
  device_id text NOT NULL REFERENCES practice_b_devices(device_id) ON DELETE CASCADE,
  seq bigint NOT NULL, ts timestamptz NOT NULL, temperature double precision NOT NULL,
  humidity double precision NOT NULL, PRIMARY KEY (device_id, seq));
CREATE TABLE IF NOT EXISTS practice_b_commands (
  request_id text PRIMARY KEY, device_id text NOT NULL REFERENCES practice_b_devices(device_id) ON DELETE CASCADE,
  type text NOT NULL, status text NOT NULL DEFAULT 'pending'
  CHECK (status IN ('pending','acked','failed','timeout')), created_at timestamptz NOT NULL DEFAULT now(), acked_at timestamptz);
CREATE TABLE IF NOT EXISTS practice_b_ota_events (
  id bigserial PRIMARY KEY, device_id text NOT NULL REFERENCES practice_b_devices(device_id) ON DELETE CASCADE,
  version text NOT NULL, state text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (device_id, version, state));`)
	return err
}
func (c *cloud) timeoutLoop(ctx context.Context) {
	go func() {
		for range time.Tick(500 * time.Millisecond) {
			tag, _ := c.pool.Exec(ctx, `UPDATE practice_b_commands SET status='timeout'
				WHERE status='pending' AND created_at < now() - ($1 * interval '1 second')`, c.timeout)
			if tag.RowsAffected() > 0 { log.Printf("command timeout count=%d", tag.RowsAffected()) }
		}
	}()
}

func (c *cloud) handleMQTT(_ mqtt.Client, msg mqtt.Message) {
	p := strings.Split(msg.Topic(), "/")
	if len(p) < 4 || p[0] != "practice-b" || p[1] != "devices" { return }
	id, kind := p[2], strings.Join(p[3:], "/")
	switch kind {
	case "telemetry":
		var t telemetry
		if json.Unmarshal(msg.Payload(), &t) != nil || t.DeviceID != id || t.Seq <= 0 || t.TS.IsZero() ||
			t.Temperature < -40 || t.Temperature > 85 || t.Humidity < 0 || t.Humidity > 100 {
			log.Printf("reject telemetry device=%s err=invalid", id); return
		}
		tag, err := c.pool.Exec(context.Background(), `INSERT INTO practice_b_telemetry(device_id,seq,ts,temperature,humidity)
			VALUES ($1,$2,$3,$4,$5) ON CONFLICT (device_id,seq) DO NOTHING`,
			t.DeviceID, t.Seq, t.TS, t.Temperature, t.Humidity)
		if err != nil { log.Printf("reject telemetry device=%s err=%v", id, err); return }
		log.Printf("telemetry stored device=%s seq=%d duplicate=%v", id, t.Seq, tag.RowsAffected() == 0)
	case "cmd/ack":
		var a struct {
			DeviceID  string `json:"device_id"`
			RequestID string `json:"request_id"`
			Status    string `json:"status"`
		}
		if json.Unmarshal(msg.Payload(), &a) != nil || a.DeviceID != id || a.RequestID == "" ||
			(a.Status != "ok" && a.Status != "failed") {
			log.Printf("reject ack device=%s err=invalid", id); return
		}
		status := map[string]string{"ok": "acked", "failed": "failed"}[a.Status]
		tag, err := c.pool.Exec(context.Background(),
			`UPDATE practice_b_commands SET status=$1,acked_at=now() WHERE request_id=$2 AND device_id=$3`,
			status, a.RequestID, id)
		if err != nil || tag.RowsAffected() == 0 {
			log.Printf("reject ack device=%s request_id=%s err=%v", id, a.RequestID, err); return
		}
		log.Printf("command ack device=%s request_id=%s status=%s", id, a.RequestID, a.Status)
	case "ota/status":
		var e struct {
			DeviceID string `json:"device_id"`
			Version  string `json:"version"`
			State    string `json:"state"`
		}
		if json.Unmarshal(msg.Payload(), &e) != nil || e.DeviceID != id || e.Version == "" {
			log.Printf("reject ota device=%s err=invalid", id); return
		}
		switch e.State {
		case "downloading", "verifying", "applying", "success", "failed":
		default:
			log.Printf("reject ota device=%s err=invalid_state", id); return
		}
		if _, err := c.pool.Exec(context.Background(), `INSERT INTO practice_b_ota_events(device_id,version,state)
			VALUES ($1,$2,$3) ON CONFLICT (device_id,version,state) DO NOTHING`,
			e.DeviceID, e.Version, e.State); err != nil {
			log.Printf("reject ota device=%s err=%v", id, err); return
		}
		log.Printf("ota event device=%s version=%s state=%s", id, e.Version, e.State)
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
func fail(w http.ResponseWriter, status int, err any) { writeJSON(w, status, map[string]any{"error": err}) }

func (c *cloud) registerDevice(w http.ResponseWriter, r *http.Request) {
	var req struct {
		DeviceID string `json:"device_id"`
		Name     string `json:"name"`
	}
	if json.NewDecoder(r.Body).Decode(&req) != nil || strings.TrimSpace(req.DeviceID) == "" || strings.TrimSpace(req.Name) == "" {
		fail(w, 400, "invalid_registration"); return
	}
	tag, err := c.pool.Exec(r.Context(), `INSERT INTO practice_b_devices(device_id,name) VALUES ($1,$2)
		ON CONFLICT (device_id) DO NOTHING`, req.DeviceID, req.Name)
	if err != nil { fail(w, 500, err.Error()); return }
	created, status := tag.RowsAffected() == 1, 200
	if created { status = 201 }
	writeJSON(w, status, map[string]any{"device_id": req.DeviceID, "created": created})
}

func (c *cloud) getTelemetry(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var raw []byte
	err := c.pool.QueryRow(r.Context(), `SELECT COALESCE(json_agg(t ORDER BY t.seq),'[]'::json) FROM (
		SELECT seq,ts,temperature,humidity FROM practice_b_telemetry
		WHERE device_id=$1 ORDER BY seq DESC LIMIT 100) t`, id).Scan(&raw)
	if err != nil { fail(w, 500, err.Error()); return }
	w.Header().Set("Content-Type", "application/json")
	fmt.Fprintf(w, `{"device_id":%q,"telemetry":%s}`+"\n", id, raw)
}

// ---------- simulator ----------
func runSim(args []string) {
	if len(args) < 2 { log.Fatal("usage: sim register NAME | sim offline COUNT | sim online COUNT LISTEN") }
	device, spool, mode := env("DEVICE_ID", "demo-001"), env("SPOOL", "./spool.jsonl"), args[0]
	if mode == "register" { registerDevice(device, args[1]); return }
	n, _ := strconv.Atoi(args[1])
	if mode == "offline" {
		_, maxSeq := loadSpool(spool)
		for i := 0; i < n; i++ {
			t := makeTelemetry(device, maxSeq+int64(i)+1)
			if err := appendSpool(spool, t); err != nil { log.Fatalf("offline buffer: %v", err) }
			log.Printf("offline buffered seq=%d spool=%s", t.Seq, spool)
		}
		return
	}
	listen, _ := time.ParseDuration(args[2])
	if listen == 0 { listen = 8 * time.Second }
	s := &simulator{device: device, spool: spool, ready: make(chan struct{}, 1)}
	buf, maxSeq := loadSpool(spool)
	opts := mqtt.NewClientOptions().AddBroker("tcp://127.0.0.1:1883").
		SetClientID("practice-b-sim-" + device).SetCleanSession(true).SetAutoReconnect(true).
		SetOnConnectHandler(func(cl mqtt.Client) {
			cl.Subscribe("practice-b/devices/"+device+"/cmd", 1, s.onCommand)
			log.Printf("connected subscribed cmd qos=1")
			s.ready <- struct{}{}
		})
	s.client = mqtt.NewClient(opts)
	if tok := s.client.Connect(); !tok.WaitTimeout(5*time.Second) || tok.Error() != nil {
		log.Fatalf("mqtt connect: %v", tok.Error())
	}
	defer s.client.Disconnect(250)
	<-s.ready
	if len(buf) > 0 { log.Printf("spool loaded count=%d max_seq=%d", len(buf), maxSeq); s.flushSpool() }
	for i := 0; i < n; i++ {
		s.publishTelemetry(makeTelemetry(device, maxSeq+int64(i)+1))
		time.Sleep(200 * time.Millisecond)
	}
	time.Sleep(listen)
	log.Printf("simulator stopping")
}

func registerDevice(device, name string) {
	body, _ := json.Marshal(map[string]string{"device_id": device, "name": name})
	url := env("CLOUD_HTTP", "http://127.0.0.1:18221") + "/api/v1/devices"
	resp, err := http.Post(url, "application/json", bytes.NewReader(body))
	if err != nil { log.Fatalf("register: %v", err) }
	defer resp.Body.Close()
	if resp.StatusCode != 200 && resp.StatusCode != 201 {
		b, _ := io.ReadAll(resp.Body); log.Fatalf("register status=%d body=%s", resp.StatusCode, b)
	}
	log.Printf("device registered device_id=%s status=%d", device, resp.StatusCode)
}

func makeTelemetry(device string, seq int64) telemetry {
	return telemetry{DeviceID: device, Seq: seq, TS: time.Now().UTC().Truncate(time.Second),
		Temperature: 20 + float64(seq%7), Humidity: 45 + float64(seq%10)}
}

func loadSpool(path string) ([]telemetry, int64) {
	f, err := os.Open(path)
	if os.IsNotExist(err) { return nil, 0 }
	if err != nil { log.Fatalf("open spool: %v", err) }
	defer f.Close()
	var out []telemetry
	var maxSeq int64
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var t telemetry
		if len(sc.Bytes()) > 0 && json.Unmarshal(sc.Bytes(), &t) == nil {
			out = append(out, t); maxSeq = max(maxSeq, t.Seq)
		}
	}
	return out, maxSeq
}

func appendSpool(path string, t telemetry) error {
	limit := 100
	if v, _ := strconv.Atoi(os.Getenv("SPOOL_MAX")); v > 0 { limit = v }
	if items, _ := loadSpool(path); len(items) >= limit {
		return fmt.Errorf("spool full limit=%d", limit)
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil { return err }
	defer f.Close()
	b, _ := json.Marshal(t)
	if _, err := f.Write(append(b, '\n')); err != nil { return err }
	return f.Sync()
}

func (s *simulator) publish(topic string, payload []byte) bool {
	tok := s.client.Publish(topic, 1, false, payload)
	return tok.WaitTimeout(2*time.Second) && tok.Error() == nil
}
func (s *simulator) publishTelemetry(t telemetry) {
	b, _ := json.Marshal(t)
	if !s.client.IsConnected() || !s.publish("practice-b/devices/"+s.device+"/telemetry", b) {
		_ = appendSpool(s.spool, t); log.Printf("buffered offline seq=%d", t.Seq); return
	}
	log.Printf("telemetry published seq=%d", t.Seq)
}
func (s *simulator) flushSpool() {
	items, _ := loadSpool(s.spool)
	if len(items) == 0 { return }
	log.Printf("flushing spool count=%d", len(items))
	for _, t := range items {
		b, _ := json.Marshal(t)
		if !s.publish("practice-b/devices/"+s.device+"/telemetry", b) {
			log.Printf("flush interrupted seq=%d", t.Seq); return
		}
		log.Printf("flushed buffered seq=%d", t.Seq)
	}
	if err := os.Truncate(s.spool, 0); err != nil { log.Printf("clear spool: %v", err); return }
	log.Printf("spool cleared count=%d", len(items))
}

func (s *simulator) onCommand(_ mqtt.Client, msg mqtt.Message) {
	var cmd command
	if json.Unmarshal(msg.Payload(), &cmd) != nil || cmd.RequestID == "" {
		log.Printf("ignore bad command"); return
	}
	log.Printf("command received request_id=%s type=%s", cmd.RequestID, cmd.Type)
	switch cmd.Type {
	case "set_interval":
		s.ack(cmd.RequestID, "ok")
	case "ota":
		version, _ := cmd.Params["version"].(string)
		if version == "" { version = "0.0.0" }
		s.ack(cmd.RequestID, "ok")
		for _, state := range []string{"downloading", "verifying", "applying", "success"} {
			b, _ := json.Marshal(map[string]any{"device_id": s.device, "version": version, "state": state})
			if s.publish("practice-b/devices/"+s.device+"/ota/status", b) {
				log.Printf("ota status published version=%s state=%s", version, state)
			}
			time.Sleep(100 * time.Millisecond)
		}
	default:
		s.ack(cmd.RequestID, "failed")
	}
}
func (s *simulator) ack(requestID, status string) {
	b, _ := json.Marshal(map[string]any{"device_id": s.device, "request_id": requestID, "status": status})
	if s.publish("practice-b/devices/"+s.device+"/cmd/ack", b) {
		log.Printf("ack published request_id=%s status=%s", requestID, status)
	}
}
```

**设计说明**：

- `runCloud` 用 `pgxpool` 管理连接；`handleMQTT` 只做协议校验、幂等写入和日志，不把业务逻辑塞进回调。
- 遥测幂等依赖 `PRIMARY KEY(device_id,seq)` + `ON CONFLICT DO NOTHING`，日志里 `duplicate=true` 表示重复消息到达但未新增行。
- `sim offline` 只写 JSONL（`Sync` 落盘），`sim online` 先连 MQTT 再 flush；只有全部发布成功才清空 spool，失败保留以便重试。

**端到端实测**：以下命令可在一个脚本中按顺序运行（起云端、注册、离线、超时、补发、命令、OTA、重复/非法消息、清理）：

```bash
# 在 practice-b 目录执行；先 build 出 ./practiceb
export DATABASE_URL='postgres://iot:iot@127.0.0.1:5432/iotlab'
export DEVICE_ID=demo-001 SPOOL=./spool-demo-001.jsonl
: > "$SPOOL"
psql "$DATABASE_URL" -q -c 'DROP TABLE IF EXISTS practice_b_ota_events, practice_b_commands, practice_b_telemetry, practice_b_devices CASCADE;'
HTTP_ADDR=127.0.0.1:18221 CMD_TIMEOUT_S=2 ./practiceb cloud >cloud.log 2>&1 &
CLOUD_PID=$!
trap 'kill $CLOUD_PID 2>/dev/null || true' EXIT
sleep 1
./practiceb sim register 'Demo sensor'
./practiceb sim offline 10
wc -l "$SPOOL"
psql "$DATABASE_URL" -q -c "INSERT INTO practice_b_commands(request_id,device_id,type) VALUES ('req-timeout-1','demo-001','set_interval');"
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -t 'practice-b/devices/demo-001/cmd' -m '{"request_id":"req-timeout-1","type":"set_interval","params":{"seconds":5}}'
sleep 3
psql "$DATABASE_URL" -Atqc "SELECT request_id,status FROM practice_b_commands WHERE request_id='req-timeout-1';"
./practiceb sim online 2 8s >sim.log 2>&1 &
SIM_PID=$!
for i in $(seq 1 60); do
  n=$(curl -fsS http://127.0.0.1:18221/api/v1/devices/demo-001/telemetry | python3 -c 'import json,sys; print(len(json.load(sys.stdin)["telemetry"]))' 2>/dev/null || echo 0)
  [ "$n" -ge 12 ] && break
  sleep 0.2
done
psql "$DATABASE_URL" -q -c "INSERT INTO practice_b_commands(request_id,device_id,type) VALUES ('req-1001','demo-001','set_interval');"
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -t 'practice-b/devices/demo-001/cmd' -m '{"request_id":"req-1001","type":"set_interval","params":{"seconds":2}}'
psql "$DATABASE_URL" -q -c "INSERT INTO practice_b_commands(request_id,device_id,type) VALUES ('req-2001','demo-001','ota');"
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -t 'practice-b/devices/demo-001/cmd' -m '{"request_id":"req-2001","type":"ota","params":{"version":"1.3.0"}}'
sleep 1
curl -fsS http://127.0.0.1:18221/api/v1/devices/demo-001/telemetry
psql "$DATABASE_URL" -Atqc "SELECT request_id,status FROM practice_b_commands WHERE device_id='demo-001' ORDER BY created_at;"
psql "$DATABASE_URL" -Atqc "SELECT version,string_agg(state,'>' ORDER BY id) FROM practice_b_ota_events WHERE device_id='demo-001' GROUP BY version;"
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -t 'practice-b/devices/demo-001/telemetry' -m '{"device_id":"demo-001","seq":12,"ts":"2026-12-23T16:00:00Z","temperature":22,"humidity":50}'
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -t 'practice-b/devices/demo-001/telemetry' -m '{"device_id":'
sleep 1
psql "$DATABASE_URL" -Atqc "SELECT 'telemetry_count',count(*),min(seq),max(seq) FROM practice_b_telemetry WHERE device_id='demo-001';"
wait "$SIM_PID"
grep -E 'spool loaded|flushing|spool cleared|command received|ota status' sim.log
grep -E 'command timeout|command ack|ota event|duplicate=true|reject telemetry' cloud.log
psql "$DATABASE_URL" -q -c 'DROP TABLE IF EXISTS practice_b_ota_events, practice_b_commands, practice_b_telemetry, practice_b_devices CASCADE;'
echo DONE
```

真实输出（2026-12-23 实测；省略重复的逐条缓冲/遥测与部分日志行，`curl` 的 JSON 只贴首尾）：

```text
2026/12/23 17:32:51 device registered device_id=demo-001 status=201
...
10 ./spool-demo-001.jsonl
req-timeout-1|timeout
...
{"device_id":"demo-001","telemetry":[{"seq":1,"ts":"2026-12-23T17:32:51+00:00","temperature":21,"humidity":46},
 ...
 {"seq":12,"ts":"2026-12-23T17:32:54+00:00","temperature":25,"humidity":47}]}
req-timeout-1|timeout
req-1001|acked
req-2001|acked
1.3.0|downloading>verifying>applying>success
telemetry_count|12|1|12
2026/12/23 17:32:54 spool cleared count=10
...
2026/12/23 17:32:53 command timeout count=1
2026/12/23 17:32:54 command ack device=demo-001 request_id=req-1001 status=ok
2026/12/23 17:32:54 command ack device=demo-001 request_id=req-2001 status=ok
2026/12/23 17:32:55 telemetry stored device=demo-001 seq=12 duplicate=true
2026/12/23 17:32:55 reject telemetry device=demo-001 err=invalid
DONE
```

真实的 `curl` 响应包含从 `seq=1` 到 `seq=12` 的 12 个对象；`telemetry_count|12|1|12` 证明重复 `seq=12` 与非法 JSON 都没有新增行。`spool cleared count=10` 出现在全部补发成功后；若中途发布失败，代码会保留 spool 并在下次重连重发。

离线缓冲上限实测（`SPOOL_MAX=3`）：

```text
2026/12/23 17:25:04 offline buffered seq=3 spool=./cap.jsonl
2026/12/23 17:25:04 offline buffer: spool full limit=3
exit=1 lines=3
```

清理用 `DROP TABLE IF EXISTS practice_b_ota_events, practice_b_commands, practice_b_telemetry, practice_b_devices CASCADE;`；进程退出后确认 18221 无监听。

</details>

## 测试用例

| 场景 | 输入 / 操作 | 预期结果 |
|---|---|---|
| 正常注册与上报 | `sim register 'Demo sensor'`，在线 2 条 | 201；2 行遥测；HTTP 返回 2 条 |
| 重复 `seq` | `mosquitto_pub` 重发 `seq=12` | `duplicate=true`；`count(*)` 不变 |
| 断网 10 条积压 | `sim offline 10` 后 `sim online` | 补发 10 条 + 2 条实时，seq=1..12 |
| 非法 JSON | 发布 `{"device_id":` | 拒绝并记日志，不写库 |
| 命令超时 | 离线时发 `req-timeout-1`，`CMD_TIMEOUT_S=2` | 3 秒后 `status=timeout` |
| 命令应答 | 在线发 `set_interval`、`ota` | 两行均 `acked`，ack 日志匹配 `request_id` |
| OTA 状态流 | `ota` 命令带 `version=1.3.0` | `downloading>verifying>applying>success` |
| 缓冲上限 | `SPOOL_MAX=3 sim offline 5` | 第 4 条报 `spool full`，退出码 1，文件 3 行 |

## 延伸挑战（加分）

- **千台并发**：起 1000 个模拟器（每台唯一 `clientID`/`device_id`），观察 Mosquitto 连接数、Postgres 写入吞吐和 `pgxpool` 大小；对比单进程顺序发布与 worker pool 的延迟分布。
- **TLS/mTLS**：按 Ch 05/19 在 Mosquitto 配 8883 证书，模拟器用 `tls.Config` 校验 CA/客户端证书；增加错误 CA、过期证书、错误 SNI 的负向测试。
- **混沌注入**：随机 kill 云端、丢 MQTT 连接、写坏 spool 一行、延迟命令 ack、篡改系统时钟；验证重启后幂等、缓冲不丢、OTA 状态可恢复。

## 自我检核

- [ ] 能画出“注册 → MQTT 连接 → 遥测 → 命令 ack → 离线补发 → OTA 状态”的完整时序
- [ ] 能用 psql 证明重复 `seq` 没写第二行，而不是只看设备日志
- [ ] 能解释 spool 为什么要先全部发布成功再清空，以及失败重发为什么安全
- [ ] 能解释命令为什么必须先写 `pending` 再发布，ack 为什么要带 `request_id`
- [ ] 能用 `SPOOL_MAX=3` 证明缓冲上限生效，且知道生产环境应掉最旧还是拒绝新数据
- [ ] 能清理 `practice_b_*` 表、停止后台进程并确认 18221 无残留

设备端链路跑通后，下一步补齐产品视角，避免只会“实现需求”而不会定义需求。

→ [Ch 23 产品思维：需求 → PRD → MVP → 指标 → 优先级](./23-product-thinking-prd-mvp.md)
