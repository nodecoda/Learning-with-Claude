# Ch 19 — 设备端 MQTT over TLS：证书、断网缓存、命令与遥测

> **目标**：把设备端 MQTT 做成可认证、可恢复、可去重的生产组件：TLS 校验 Broker、mTLS 证明设备身份；断网时有界缓存遥测并在重连后补发；对 QoS 1 重复命令按 `request_id` 幂等；理解 ESP-IDF `esp-mqtt`/`esp_tls` 的配置边界。

> **环境**：Ubuntu 26.04 x86_64，Go 1.26.8，paho.mqtt.golang v1.5.2，Mosquitto 2.0.22，OpenSSL 3.6.5，Python 3.14.4。主机实验用**独立临时 Broker（127.0.0.1:18201）**，不碰 systemd 的 1883。ESP-IDF 代码标 `guided（需要 ESP-IDF 环境 + ESP32 开发板）`；其余输出为 2026-12-23 本机实测。

## 为什么需要这个？

- **明文 MQTT 等于把设备身份交给网络**：同网段能伪造 Broker 下发重启，也能伪造设备上报。至少上 TLS；高价值设备再加 mTLS 让 Broker 验证设备证书。
- **设备没有“点信任”按钮，也没有稳定时钟**：CA 必须预置；ESP32 掉电后时钟从 1970 开始，2026 年签发的证书会直接报 “not yet valid”。校时必须发生在 TLS 之前。
- **Broker 离线队列与设备端缓存方向相反**：持久会话缓存 **Broker → 设备** 的下行消息；设备断网时产生的遥测在 **设备 → Broker** 方向，Broker 根本没收到，只能由设备本地缓存并在重连后补发。
- **QoS 1 是 at-least-once**：PUBACK 丢失、重连重投都会让同一条命令再次到达；没有 `request_id` 幂等，“重启”会执行两次。
- **重连风暴与无界缓存**：Broker 恢复时所有设备同时重连/补发；队列没有上限会写满 RAM/Flash。必须有退避、抖动、限速与明确丢弃策略。

## 先建立直觉

把设备端 MQTT 想成一条**带安检的邮局通道**：先证明对方是银行（TLS 校验 Broker），再出示自己的证件（mTLS），然后才谈业务（MQTT CONNECT）。断网时信件放进有编号的邮袋（环形队列），恢复后按编号补寄；柜台命令带业务单号（`request_id`），同一单号只办一次。

```
Wi-Fi GOT_IP → SNTP 校时 → TLS（校 CA/SAN/有效期 + 出示 mTLS 证书）
  → MQTT CONNECT(client_id, keepalive, will, session_expiry)
  → SUBSCRIBE cmd/{id} QoS1 → READY
在线：PUBLISH telemetry seq=N QoS1 → PUBACK
离线：ring.push(seq=N)（有界，满时 drop-oldest）
重连：TLS + CONNECT → 按 seq flush → 命令按 request_id 去重
```

三条不变量：

1. **TLS 校验先于任何应用数据**：证书链、SAN/主机名、有效期、用途；永远不要 `InsecureSkipVerify` 或跳过主机名校验。
2. **上行缓存必须有界且可解释**：容量按字节/条数定死，写清满时丢哪类（遥测丢旧、告警优先、关键事件落 Flash）。
3. **命令幂等靠 `request_id`，不靠 QoS**：QoS 1 只保证“至少一次”，重复是正常现象。

> Broker 端会话、QoS 握手、retained 语义见 [Ch 09](./09-mqtt-broker-internals.md)；X.509 与 mTLS 基础见 [Ch 05](./05-auth-oauth-jwt-mtls.md)。本章只讲设备端落地。

## 会话生命周期：连接、心跳、遗嘱与重连

设备端状态比 connected/disconnected 更细：`DISCONNECTED → TLS_HANDSHAKE → CONNECTING → READY → (断线) → BACKOFF`。每层失败的处理策略不同：

| 阶段 | 典型失败 | 设备动作 |
|---|---|---|
| TLS 握手 | 未知 CA、主机名不匹配、证书过期、缺客户端证书 | 记录具体 x509/TLS 错误；时钟问题先校时；配置问题告警，不要毫秒级重试 |
| MQTT CONNECT | 用户名/密码错、ACL 拒绝、client_id 冲突 | 认证/配置错误不做指数退避重试；上报等待修复 |
| SUBSCRIBE | SUBACK 返回 `0x80` | 检查 topic 与 Broker ACL，别假装订阅成功 |
| PUBLISH QoS 1 | PUBACK 超时 | 消息留队列/重发；应用层按 `seq` 去重 |
| Keepalive | 约 1.5×keepalive 收不到包 | Broker 断开并触发遗嘱；设备检测到 TCP 断开后重连 |

**Keepalive**：客户端承诺无其他报文时至少每 keepalive 秒发 PINGREQ；Broker 在约 1.5 倍时间内没收到任何包就断开。30–60 秒适合多数设备；太短费电且增加 NAT 负担，太长则“半开连接”发现慢（`esp-mqtt` 默认 120 秒）。**遗嘱（LWT）**只在非正常断开（断电、TCP 超时、崩溃）时由 Broker 代发；正常 `DISCONNECT` 不触发，所以正常关机仍应主动发布 offline。 **重连**复用 Ch 18 的指数退避 + 抖动（断开后进入 `BACKOFF`，成功后 `attempt` 清零），恢复后按 `seq` 限速 flush，避免 Broker 刚恢复就被全量设备同时重连与补发打满。

**MQTT 3.1.1 clean session vs MQTT 5 session expiry**：`clean_session=1`（MQTT5 `clean_start=1` 且 `session_expiry_interval=0`）每次新建会话，Broker 丢弃旧订阅与离线队列；`clean_session=0` 或 `session_expiry_interval>0` 按稳定 `client_id` 保留订阅、未完成 QoS 1/2 与离线队列直到过期。随机 `client_id` 会让持久会话失效；Broker 会话只缓存下行，设备遥测必须由上行环形队列负责。

## TLS 1.2/1.3、服务器证书校验与 mTLS

TLS 1.2/1.3 都可用于 MQTT over TLS（通常 8883，本章实验用 18201）。TLS 1.3 握手 1-RTT、证书等握手内容加密、只用 AEAD；TLS 1.2 仍广泛存在于旧 Broker 和受限设备。最低版本设 1.2，能协商 1.3 就 1.3。ESP32 实际协商版本取决于 ESP-IDF/mbedTLS 编译配置，部署前在实板确认，不要照搬主机结果。

设备校验 Broker 证书的四个检查，缺一不可：**① 证书链**能追到设备预置的受信 CA；**② 主机名/SAN** 与连接地址一致（连 `127.0.0.1` 就要有 `IP:127.0.0.1`，连域名就要有对应 DNS SAN，SNI 要匹配）；**③ 有效期** `notBefore ≤ now ≤ notAfter`；**④ 用途** 服务器证书带 `serverAuth`，客户端证书带 `clientAuth`。

**mTLS** 在此基础上让 Broker 验证设备：`require_certificate true` + 设备 CA，CN 映射为 MQTT 用户名（Mosquitto 的 `use_identity_as_username true`），再交给 ACL。设备私钥放在加密 NVS、Flash 加密后的只读分区或安全元件，不要提交到 Git；证书泄露等同于设备可被克隆。

**CA 预置与轮换**：根 CA（或中间 CA）烧进只读分区/加密 NVS，OTA 不能把它换成攻击者的 CA；用 `esp_crt_bundle` 时要知道 bundle 里有哪些根证书，生产更推荐只信自己的私有 CA。轮换必须留**重叠期**：设备先信任 `old+new`，Broker 再切新 CA 签发的服务器证书，最后逐步换发设备证书；直接换 CA 会让旧设备同时失联。设备证书应短有效期（如 90–365 天）并在过期前续签；注意“证书过期后无法用 mTLS 申请新证书”的鸡蛋问题，需保留长期 bootstrap 身份或产线重注入。吊销在 Broker 侧做（CRL/OCSP 或短证书+定期轮换）。

**时间同步**：ESP32 无电池 RTC 时，上电时间接近 1970，2026 年的证书会报 “certificate is not yet valid”。正确顺序：`IP_EVENT_STA_GOT_IP → SNTP（esp_netif_sntp_init + esp_netif_sntp_sync_wait）→ 时间合理 → MQTT/TLS`。NTP 不认证，篡改时间不能伪造签名，但能把设备时间推进证书有效期或造成 DoS；校时失败应退避重试，不能关闭有效期校验来“绕过”。

## 实验环境：独立 TLS Broker 与证书

在实验目录生成两套 CA（正常 + 用于验证未知 CA 失败）、服务器证书和设备/后端客户端证书。以下命令均在本机执行过：

```bash
mkdir -p ch19/{pki,data} && cd ch19
openssl req -x509 -newkey rsa:2048 -nodes -keyout pki/ca.key -sha256 -days 3650 -subj "/CN=iotlab-ch19-ca" -out pki/ca.crt
openssl req -x509 -newkey rsa:2048 -nodes -keyout pki/other-ca.key -sha256 -days 3650 -subj "/CN=other-ca" -out pki/other-ca.crt
openssl req -newkey rsa:2048 -nodes -keyout pki/server.key -subj "/CN=localhost" -out pki/server.csr
printf 'subjectAltName=DNS:localhost,IP:127.0.0.1\nextendedKeyUsage=serverAuth\n' > pki/server.ext
openssl x509 -req -in pki/server.csr -CA pki/ca.crt -CAkey pki/ca.key -CAcreateserial -out pki/server.crt -days 3650 -sha256 -extfile pki/server.ext
printf 'extendedKeyUsage=clientAuth\n' > pki/client.ext
for id in device-001 backend; do
  openssl req -newkey rsa:2048 -nodes -keyout pki/$id.key -subj "/CN=$id" -out pki/$id.csr
  openssl x509 -req -in pki/$id.csr -CA pki/ca.crt -CAkey pki/ca.key -CAcreateserial -out pki/$id.crt -days 3650 -sha256 -extfile pki/client.ext
done
cat > mosquitto-tls.conf <<'EOF'
listener 18201 127.0.0.1
allow_anonymous false
cafile pki/ca.crt
certfile pki/server.crt
keyfile pki/server.key
require_certificate true
use_identity_as_username true
persistence true
persistence_location ./data/
log_dest stdout
EOF
```

1883 上的 systemd Mosquitto 是本课其它章节共用的开发 Broker，本实验不碰它。Ubuntu 的 AppArmor 可能禁止 `/usr/sbin/mosquitto` 读实验目录的配置（本机实测 `Unable to open config file`），把二进制复制到实验目录再跑（本机即如此）：`cp /usr/sbin/mosquitto ./mosquitto-tls`，然后 `./mosquitto-tls -c mosquitto-tls.conf &`。

## 主机实验程序：TLS 探针 + 断网缓存 + 命令幂等

下面的 `lab/main.go` 是本章全部主机实测用的完整程序，三种模式：`-mode tls` 做 TLS 握手并打印协商版本/套件/对端 CN（`-no-cert`、`-sni`、`-fake-time` 用于构造失败）；`-mode dev` 在线发 `seq=1` 后进入断网窗口，发不出去的进环形队列、重连补发；`-mode cmd` 订阅命令并按 `request_id` 缓存回复。

构建：`go mod init iotlab/ch19 && go get github.com/eclipse/paho.mqtt.golang@v1.5.2 && go build -o ch19lab .`。

```go
package main
import (
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"flag"
	"fmt"
	"net"
	"os"
	"sync"
	"sync/atomic"
	"time"
	mqtt "github.com/eclipse/paho.mqtt.golang"
)
const (
	addr       = "127.0.0.1:18201"
	broker     = "ssl://127.0.0.1:18201"
	telemetryT = "ch19/telemetry/dev-001"
	cmdT       = "ch19/cmd/dev-001"
	replyT     = "ch19/cmd_reply/dev-001"
)
func must(err error) { if err != nil { fmt.Fprintln(os.Stderr, "fatal:", err); os.Exit(1) } }
func tlsConfig(ca, sni, fakeTime string, noCert bool) *tls.Config {
	pem, err := os.ReadFile(ca); must(err)
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(pem) { must(fmt.Errorf("bad CA PEM: %s", ca)) }
	cfg := &tls.Config{RootCAs: pool, ServerName: sni, MinVersion: tls.VersionTLS12}
	if !noCert {
		cert, err := tls.LoadX509KeyPair("pki/device-001.crt", "pki/device-001.key"); must(err)
		cfg.Certificates = []tls.Certificate{cert}
	}
	if fakeTime != "" {
		t, err := time.Parse(time.RFC3339, fakeTime); must(err)
		cfg.Time = func() time.Time { return t }
	}
	return cfg
}
func tlsProbe(cfg *tls.Config) {
	conn, err := tls.DialWithDialer(&net.Dialer{Timeout: 2 * time.Second}, "tcp", addr, cfg)
	if err != nil { fmt.Printf("TLS FAILED: %v\n", err); os.Exit(1) }
	st := conn.ConnectionState()
	fmt.Printf("TLS OK: %s %s peer-CN=%s\n", tls.VersionName(st.Version),
		tls.CipherSuiteName(st.CipherSuite), st.PeerCertificates[0].Subject.CommonName)
	// 发一个残缺 MQTT CONNECT，让服务端完成证书检查并把告警带回来
	_ = conn.SetDeadline(time.Now().Add(2 * time.Second))
	_, _ = conn.Write([]byte{0x10, 0x00})
	var b [1]byte
	if _, err := conn.Read(b[:]); err != nil { fmt.Printf("post-handshake: %v\n", err) }
	_ = conn.Close()
}
func newClient(id string, cfg *tls.Config, clean bool, online *atomic.Bool, onConn func(mqtt.Client)) mqtt.Client {
	o := mqtt.NewClientOptions().AddBroker(broker).SetClientID(id).SetTLSConfig(cfg).
		SetCleanSession(clean).SetKeepAlive(5 * time.Second).SetAutoReconnect(true).
		SetConnectRetry(true).SetConnectRetryInterval(300 * time.Millisecond).SetOrderMatters(true)
	o.OnConnect = func(c mqtt.Client) {
		online.Store(true); fmt.Printf("[%s] connected\n", id)
		if onConn != nil { onConn(c) }
	}
	o.OnConnectionLost = func(_ mqtt.Client, err error) {
		online.Store(false); fmt.Printf("[%s] connection lost: %v\n", id, err)
	}
	return mqtt.NewClient(o)
}
type telemetry struct {
	Seq  int    `json:"seq"`
	Temp int    `json:"temp_c"`
	Msg  string `json:"msg"`
}
// ring 满时丢最旧（drop-oldest），避免断网期间无限吃 RAM/Flash。
type ring struct { buf []telemetry; head, n int }
func newRing(capacity int) *ring { return &ring{buf: make([]telemetry, capacity)} }
func (r *ring) len() int         { return r.n }
func (r *ring) pop() (telemetry, bool) {
	if r.n == 0 { return telemetry{}, false }
	t := r.buf[r.head]; r.head = (r.head + 1) % len(r.buf); r.n--
	return t, true
}
func (r *ring) push(t telemetry) *telemetry {
	if r.n == len(r.buf) {
		old := r.buf[r.head]; r.buf[r.head] = t; r.head = (r.head + 1) % len(r.buf)
		return &old
	}
	r.buf[(r.head+r.n)%len(r.buf)] = t; r.n++
	return nil
}
func pub(c mqtt.Client, topic string, payload []byte) error {
	tok := c.Publish(topic, 1, false, payload)
	if !tok.WaitTimeout(800 * time.Millisecond) { return fmt.Errorf("publish timeout") }
	return tok.Error()
}
func runDev(cfg *tls.Config, total, capacity int, pause, resume string) {
	var online atomic.Bool
	c := newClient("ch19-dev-001", cfg, true, &online, nil)
	if tok := c.Connect(); !tok.WaitTimeout(3*time.Second) || tok.Error() != nil {
		must(fmt.Errorf("connect: %v", tok.Error()))
	}
	first, _ := json.Marshal(telemetry{Seq: 1, Temp: 24, Msg: "online"})
	must(pub(c, telemetryT, first))
	fmt.Println("[dev] online publish seq=1 ack")
	if pause != "" { // 通知外部脚本：此刻可停 Broker
		must(os.WriteFile(pause, []byte("ready\n"), 0644))
		for { if _, err := os.Stat(resume); err == nil { break }; time.Sleep(30 * time.Millisecond) }
	}
	q := newRing(capacity)
	for seq := 2; seq <= total; seq++ {
		t := telemetry{Seq: seq, Temp: 24 + seq%5, Msg: "offline"}
		payload, _ := json.Marshal(t)
		if online.Load() && pub(c, telemetryT, payload) == nil {
			fmt.Printf("[dev] online publish seq=%d ack\n", seq)
			time.Sleep(150 * time.Millisecond); continue
		}
		old := q.push(t); note := ""
		if old != nil { note = fmt.Sprintf(" drop-oldest seq=%d", old.Seq) }
		fmt.Printf("[dev] offline enqueue seq=%d (q=%d/%d)%s\n", seq, q.len(), capacity, note)
		time.Sleep(150 * time.Millisecond)
	}
	fmt.Printf("[dev] buffered=%d, waiting for reconnect\n", q.len())
	deadline := time.Now().Add(15 * time.Second)
	for !online.Load() {
		if time.Now().After(deadline) { must(fmt.Errorf("reconnect timeout")) }
		time.Sleep(50 * time.Millisecond)
	}
	time.Sleep(800 * time.Millisecond) // 等订阅端/下行通道恢复再冲队列
	fmt.Printf("[dev] reconnected, flushing %d buffered message(s)\n", q.len())
	for {
		t, ok := q.pop(); if !ok { break }
		payload, _ := json.Marshal(t)
		must(pub(c, telemetryT, payload))
		fmt.Printf("[dev] flush seq=%d ack\n", t.Seq)
	}
	time.Sleep(500 * time.Millisecond); c.Disconnect(200)
}
func runCmd(cfg *tls.Config) {
	var online atomic.Bool
	var mu sync.Mutex
	seen := map[string][]byte{}
	execs := 0
	c := newClient("ch19-cmddev-001", cfg, false, &online, func(cl mqtt.Client) {
		cl.Subscribe(cmdT, 1, func(_ mqtt.Client, m mqtt.Message) {
			var req struct {
				RequestID string `json:"request_id"`
				Cmd       string `json:"cmd"`
			}
			if err := json.Unmarshal(m.Payload(), &req); err != nil {
				fmt.Printf("[cmd] bad json: %v\n", err); return
			}
			mu.Lock()
			reply, dup := seen[req.RequestID]
			if !dup {
				execs++
				reply = []byte(fmt.Sprintf(`{"request_id":%q,"status":"ok","exec_count":%d}`, req.RequestID, execs))
				seen[req.RequestID] = reply
			}
			mu.Unlock()
			if dup {
				fmt.Printf("[cmd] duplicate request_id=%s -> resend cached reply (exec_count=%d)\n", req.RequestID, execs)
				_ = pub(cl, replyT, reply); return
			}
			time.Sleep(50 * time.Millisecond)
			fmt.Printf("[cmd] execute request_id=%s cmd=%s -> exec_count=%d\n", req.RequestID, req.Cmd, execs)
			_ = pub(cl, replyT, reply)
		}).Wait()
		fmt.Printf("[cmd] subscribed %s\n", cmdT)
	})
	if tok := c.Connect(); !tok.WaitTimeout(3*time.Second) || tok.Error() != nil {
		must(fmt.Errorf("connect: %v", tok.Error()))
	}
	select {}
}
func main() {
	mode := flag.String("mode", "dev", "tls|dev|cmd")
	ca := flag.String("ca", "pki/ca.crt", "CA cert")
	sni := flag.String("sni", "localhost", "TLS ServerName")
	noCert := flag.Bool("no-cert", false, "omit client certificate")
	fakeTime := flag.String("fake-time", "", "override validation clock (RFC3339)")
	total := flag.Int("total", 6, "telemetry messages")
	capacity := flag.Int("cap", 8, "ring capacity")
	pause := flag.String("pause", "", "dev: touch after seq=1")
	resume := flag.String("resume", "", "dev: continue after this file exists")
	flag.Parse()
	cfg := tlsConfig(*ca, *sni, *fakeTime, *noCert)
	switch *mode {
	case "tls": tlsProbe(cfg)
	case "dev": runDev(cfg, *total, *capacity, *pause, *resume)
	case "cmd": runCmd(cfg)
	default: must(fmt.Errorf("unknown mode %q", *mode))
	}
}
```

关键选择：`SetOrderMatters(true)` 保持同连接内的回调/ACK 顺序；`dev` 用 `SetCleanSession(true)`（本地队列负责补发），`cmd` 用 `false` 让 Broker 在短断线时保留订阅与未确认消息；`Publish(..., qos=1)` 后 `WaitTimeout(800ms)` 等 PUBACK，超时入队；`ring.push` 满时覆盖最旧一项（drop-oldest）。

### 实测一：TLS 成功、证书链失败、mTLS 无客户端证书

先启动临时 Broker：`./mosquitto-tls -c mosquitto-tls.conf >/dev/null 2>&1 &`。三条命令及真实输出：

```text
$ ./ch19lab -mode tls
TLS OK: TLS 1.3 TLS_AES_256_GCM_SHA384 peer-CN=localhost
post-handshake: EOF
$ ./ch19lab -mode tls -ca pki/other-ca.crt
TLS FAILED: tls: failed to verify certificate: x509: certificate signed by unknown authority
$ ./ch19lab -mode tls -no-cert
TLS OK: TLS 1.3 TLS_AES_256_GCM_SHA384 peer-CN=localhost
post-handshake: remote error: tls: certificate required
```

- 成功握手协商 **TLS 1.3 + TLS_AES_256_GCM_SHA384**；随后程序故意发一个残缺 MQTT CONNECT，Broker 断开，所以看到 `post-handshake: EOF`。
- `other-ca.crt` 在握手阶段报 `x509: certificate signed by unknown authority`：预置 CA 不对，TLS 不会继续。
- 省略客户端证书时，**TLS 1.3 客户端本地先握手成功**，服务端随后发 `certificate required` 告警并断开；所以“客户端握手 OK”不能证明 mTLS 成功，必须看后续读写/服务端日志。`tlsProbe` 读一个字节就是为了暴露它。

另外两项实测（`tls.out`）：`-sni wrong.example` 报 `tls: failed to verify certificate: x509: certificate is valid for localhost, not wrong.example`；`-fake-time 2020-01-01T00:00:00Z` 报 `certificate has expired or is not yet valid: current time 2020-01-01T00:00:00Z is before 2026-12-23T17:54:57Z`（你的 `notBefore` 会是生成证书的时刻）。

### 实测二：断网缓存、重连补发与丢弃策略

驱动脚本：先结束上节你启动的临时 Broker（`kill <PID>`，只按 PID 杀，不碰 1883）→ 起 Broker → 设备发 `seq=1` 后写 `pause` → 停 Broker → 设备继续发 `seq=2..6` 全部入队 → 重启 Broker → 订阅者收 5 条补发。`dev` 重连后等 800ms 再 flush，给订阅端留重连窗口。

```bash
#!/usr/bin/env bash
set -u
rm -f pause resume dev.log sub.log data/mosquitto.db
./mosquitto-tls -c mosquitto-tls.conf >/dev/null 2>&1 & B=$!; sleep 0.4
./ch19lab -mode dev -total 6 -cap 8 -pause pause -resume resume > dev.log 2>&1 & D=$!
while [ ! -f pause ]; do sleep 0.05; done
kill -TERM "$B"; wait "$B" 2>/dev/null; touch resume; sleep 2
./mosquitto-tls -c mosquitto-tls.conf >/dev/null 2>&1 & B=$!; sleep 0.4
timeout 10 mosquitto_sub -h 127.0.0.1 -p 18201 --cafile pki/ca.crt --cert pki/backend.crt --key pki/backend.key -i ch19-sub -t 'ch19/telemetry/#' -q 1 -C 5 > sub.log 2>&1
wait "$D"; kill -TERM "$B" 2>/dev/null; wait "$B" 2>/dev/null
echo "===== dev.log ====="; cat dev.log; echo "===== sub.log ====="; cat sub.log
```

```text
===== dev.log =====
[ch19-dev-001] connected
[dev] online publish seq=1 ack
[ch19-dev-001] connection lost: EOF
[dev] offline enqueue seq=2 (q=1/8)
[dev] offline enqueue seq=3 (q=2/8)
[dev] offline enqueue seq=4 (q=3/8)
[dev] offline enqueue seq=5 (q=4/8)
[dev] offline enqueue seq=6 (q=5/8)
[dev] buffered=5, waiting for reconnect
[ch19-dev-001] connected
[dev] reconnected, flushing 5 buffered message(s)
[dev] flush seq=2 ack
[dev] flush seq=3 ack
[dev] flush seq=4 ack
[dev] flush seq=5 ack
[dev] flush seq=6 ack
===== sub.log =====
{"seq":2,"temp_c":26,"msg":"offline"}
{"seq":3,"temp_c":27,"msg":"offline"}
{"seq":4,"temp_c":28,"msg":"offline"}
{"seq":5,"temp_c":24,"msg":"offline"}
{"seq":6,"temp_c":25,"msg":"offline"}
```

`seq=2..6` 在 Broker 停止期间全部入队（`q=1/8`..`5/8`），重连后依次 PUBACK。订阅端在 Broker 重启后才连接仍能收到 5 条，说明是设备主动补发，不是 Broker 替设备缓存。把容量改为 3、总消息改为 8（`-cap 3 -total 8`），`seq=2..5` 会被依次 `drop-oldest`，最终只补发 `seq=6,7,8`（真实输出节选）：

```text
[dev] offline enqueue seq=8 (q=3/3) drop-oldest seq=5
[dev] flush seq=6 ack
{"seq":6,"temp_c":25,"msg":"offline"}
{"seq":8,"temp_c":27,"msg":"offline"}
```

### 实测三：命令下行、应答与 `request_id` 幂等

`cmd` 模式收到同一 `request_id` 的两次 QoS 1 命令，只执行一次（`exec_count=1`），第二次重发缓存回复：

```text
===== cmddev.log =====
[ch19-cmddev-001] connected
[cmd] subscribed ch19/cmd/dev-001
[cmd] execute request_id=req-1001 cmd=reboot -> exec_count=1
[cmd] duplicate request_id=req-1001 -> resend cached reply (exec_count=1)
===== reply.log =====
{"request_id":"req-1001","status":"ok","exec_count":1}
{"request_id":"req-1001","status":"ok","exec_count":1}
```

QoS 1 不能阻止重复：PUBACK 丢失会重发，Broker 重连后也可能重投。设备端必须按 `request_id` 幂等并缓存执行结果（覆盖云端重试窗口；重启敏感的幂等记录要存 NVS），否则一次网络抖动会让设备重启两遍。

### 实测四：MQTT 5 session expiry 与 retained 的误用

MQTT 5 用 `session_expiry_interval` 控制会话保留。先定义公共 TLS 参数 `ARGS=(-h 127.0.0.1 -p 18201 --cafile pki/ca.crt --cert pki/backend.crt --key pki/backend.key)`；客户端用同一 `client_id` 加 `-c`（disable clean session，启用持久客户端模式）重连。`-x 60` 的持久会话保留 60 秒内 QoS 1 离线消息，`-x 1` 并等 2 秒后消息已丢弃：

```text
$ mosquitto_sub "${ARGS[@]}" -V mqttv5 -c -i ch19-v5-sub -x 60 -q 1 -t 'ch19/v5/offline' -E
$ mosquitto_pub "${ARGS[@]}" -V mqttv5 -q 1 -t 'ch19/v5/offline' -m 'offline-qos1-a'
$ mosquitto_pub "${ARGS[@]}" -V mqttv5 -q 1 -t 'ch19/v5/offline' -m 'offline-qos1-b'
$ timeout 4 mosquitto_sub "${ARGS[@]}" -V mqttv5 -c -i ch19-v5-sub -x 60 -q 1 -t 'ch19/v5/offline' -C 2
offline-qos1-a
offline-qos1-b
$ mosquitto_sub "${ARGS[@]}" -V mqttv5 -c -i ch19-v5-exp -x 1 -q 1 -t 'ch19/v5/exp' -E
$ sleep 2
$ mosquitto_pub "${ARGS[@]}" -V mqttv5 -q 1 -t 'ch19/v5/exp' -m 'sent-after-expiry'
$ timeout 2 mosquitto_sub "${ARGS[@]}" -V mqttv5 -c -i ch19-v5-exp -x 1 -q 1 -t 'ch19/v5/exp' -C 1; echo $?
124
```

retained 是 Broker 为每个 topic 保存的“最后一条”。存 shadow（最后状态）合理，存命令很危险：

```text
$ mosquitto_pub "${ARGS[@]}" -q 1 -r -t 'ch19/shadow/dev-001' -m '{"online":false,"fw":"1.4.0"}'
$ mosquitto_sub "${ARGS[@]}" -t 'ch19/shadow/dev-001' -C 1
{"online":false,"fw":"1.4.0"}
$ mosquitto_pub "${ARGS[@]}" -q 1 -r -t 'ch19/cmd/dev-001' -m '{"request_id":"stale-req","cmd":"reboot"}'
$ mosquitto_sub "${ARGS[@]}" -t 'ch19/cmd/dev-001' -C 1
{"request_id":"stale-req","cmd":"reboot"}
```

第二组说明：任何后来订阅 `ch19/cmd/dev-001` 的客户端都会立刻收到这条 `reboot`，哪怕它是一小时前的。**命令 topic 不要 retained**；必须用 retained 传目标状态（desired state）时要带 `version/expires_at` 并让设备拒绝陈旧版本。shadow 状态应 retained，并带单调递增 `version` 或时间戳。

## 底层机制

**TLS 是分层状态机**。TLS 1.3 的服务端在 ClientHello 后一次发送密钥交换、证书与 Finished；客户端验完证书才发自己的 Finished（mTLS 时含客户端证书）。客户端证书验证发生在服务端收到 Finished 之后，所以客户端本地可能先看到 `TLS handshake OK`，再在第一次读时收到 `certificate required` alert——`-no-cert` 输出正是这个机制；服务端日志通常有 `peer did not return a certificate`。

**MQTT 会话状态以 `client_id` 索引**：订阅表 + QoS 1/2 未确认 inflight + 离线队列。过期由 `session_expiry_interval`（MQTT5）或 `clean_session=0`（3.1.1）控制；Broker 重启后能否恢复还取决于 `persistence true`。retained 是另一张表：每 topic 一条，零长度 payload 删除，订阅建立时立刻投递。

**QoS 1 的重复来源有三处**：发布端 PUBACK 超时重发（DUP=1）、Broker 转发时连接中断重发、订阅端 ACK 丢失重发。端到端“有效一次”只能靠应用层幂等：遥测用单调 `seq`，后端用 `(device_id, seq)` 唯一约束；命令用 `request_id` 缓存结果并返回同样回复。命令超时重发要复用同一个 `request_id`；对 `reboot` 等不可重复动作，先持久化在途记录再执行，重启后能识别这是同一条命令。

**环形队列**是 O(1) 有界结构：`head` 指最旧，`n` 是长度，满时覆盖 `head` 并推进。它只在 RAM，掉电即失；跨重启需落 Flash（NVS blob、专用分区或日志队列），并考虑磨损均衡、CRC、原子写入（双缓冲/日志头）和写一半掉电后的恢复。不要每次 push 都写 Flash（写放大与寿命），应批量/定时 flush，并用 `seq` 去重。

## 进一步用法：ESP-IDF `esp-mqtt` + `esp_tls`（guided）

`guided（需要 ESP-IDF 环境 + ESP32 开发板）`。与主机实验同构：先校时，再配 CA + 客户端证书（mTLS）、MQTT 5 持久会话、遗嘱，连接后订阅命令并补发队列。`esp-mqtt` 在底层用 `esp-tls`/mbedTLS 完成握手与证书校验，应用只负责正确填写校验字段和证书来源。证书 PEM 通过 embedding 放在只读分区，私钥放加密 NVS/受保护分区，不能明文随 OTA 更新。

```c
// guided（需要 ESP-IDF 环境 + ESP32 开发板）
#include "esp_mqtt_client.h"
#include "esp_netif_sntp.h"

extern const char ca_pem_start[] asm("_binary_ca_pem_start");
extern const char client_cert_start[] asm("_binary_client_crt_start");
extern const char client_key_start[] asm("_binary_client_key_start");

static void on_mqtt(void *arg, esp_event_base_t base, int32_t id, void *data) {
    esp_mqtt_event_handle_t e = data;
    if (e->event_id == MQTT_EVENT_CONNECTED) {
        esp_mqtt_client_subscribe(e->client, "ch19/cmd/dev-001", 1);
        flush_ring_to_mqtt(e->client);                  // 按 seq 补发 QoS 1
    } else if (e->event_id == MQTT_EVENT_DATA) {
        handle_command(e->client, e->topic, e->data, e->data_len); // request_id 去重
    } else if (e->event_id == MQTT_EVENT_ERROR) {
        log_mqtt_tls_error(e->error_handle);            // 证书/时钟/网络
    }
}

void app_main(void) {
    // 前提：Wi-Fi 已从 IP_EVENT_STA_GOT_IP 拿到地址
    esp_sntp_config_t sntp = ESP_NETIF_SNTP_DEFAULT_CONFIG("pool.ntp.org");
    ESP_ERROR_CHECK(esp_netif_sntp_init(&sntp));
    if (esp_netif_sntp_sync_wait(pdMS_TO_TICKS(10000)) != ESP_OK) return; // 退避，不跳过校验
    const esp_mqtt_client_config_t cfg = {
        .broker.address.uri = "mqtts://broker.example.com:8883",
        .broker.verification.certificate = ca_pem_start,
        .credentials.client_id = "dev-001",
        .credentials.authentication.certificate = client_cert_start,
        .credentials.authentication.key = client_key_start,
        .session.protocol_ver = MQTT_PROTOCOL_V_5,
        .session.keepalive = 30,
        .session.disable_clean_session = true,
        .session.last_will = {.topic = "ch19/status/dev-001", .msg = "offline", .qos = 1, .retain = true},
        .network.reconnect_timeout_ms = 5000,
        .outbox.limit = 32 * 1024,
    };
    esp_mqtt_client_handle_t c = esp_mqtt_client_init(&cfg);
    esp_mqtt_client_register_event(c, ESP_EVENT_ANY_ID, on_mqtt, c);
    esp_mqtt_client_start(c);
}
```

- `broker.verification.certificate` 是**验证 Broker 的 CA PEM**；`skip_cert_common_name_check` 默认 `false`，别打开。文档明确提醒：verification 字段不设置时 Broker 身份不被验证——TLS 加密了，但没防 MITM。
- 客户端证书/私钥放 `credentials.authentication.certificate` / `.key`，不要硬编码；用分区或 NVS 注入，并配合 Ch 20 的 Flash 加密与 Secure Boot。
- MQTT 5 的 `session_expiry_interval` 通过 `esp_mqtt5_client_set_connect_property()` 的 `esp_mqtt5_connection_property_config_t` 设置，需在 `esp_mqtt_client_start()` 前调用。
- `esp-mqtt` 有自动重连（`network.reconnect_timeout_ms`）与 QoS 1 outbox 重传（`session.message_retransmit_timeout`、`outbox.limit`），但不替你做 `seq`/`request_id` 幂等，也不替你做设备端持久化队列。

## 对比与取舍

| 决策 | 方案 A | 方案 B | 取舍与建议 |
|---|---|---|---|
| TLS 版本 | TLS 1.2 | TLS 1.3 | 1.3 更快、握手加密；旧 Broker/受限 mbedTLS 可能只支持 1.2。设 min=1.2，能 1.3 就 1.3 |
| 身份认证 | 仅服务器证书 | mTLS 客户端证书 | 仅服务器证书防 MITM；mTLS 才防设备伪造，但增加证书生命周期管理成本 |
| 设备离线缓存 | RAM 环形队列 | Flash/NVS 持久队列 | RAM 快、无磨损但掉电丢；Flash 抗掉电但有写放大/寿命/掉电一致性成本。遥测可丢，告警与命令结果应持久化 |
| Broker 离线会话 | clean session | 持久会话 + expiry | clean 简单但离线下行全丢；持久会话要求稳定 client_id，且只解决下行 |
| 命令可靠性 | QoS 1 + 幂等 | QoS 2 | QoS 2 握手开销大，仍替代不了业务幂等；QoS 1 + `request_id` 去重更实用 |
| 状态同步 | retained shadow | retained 命令 | shadow 存最后状态合理；命令 retained 每次重连重放，必须禁用或带版本/过期 |

## 踩雷集锦

1. **错误直觉：设备时钟不准没关系，TLS 只看证书内容。**
   **实际行为**：证书校验包含有效期。ESP32 冷启动时钟在 1970 年，遇 2026 年证书直接报 `certificate has expired or is not yet valid`（`-fake-time 2020-01-01T00:00:00Z` 实测复现）。必须 `GOT_IP → SNTP → TLS`，校时失败退避重试。
2. **错误直觉：开发时先把证书校验关掉，上线再打开；或只配 CA 不配主机名。**
   **实际行为**：`InsecureSkipVerify` / `skip_cert_common_name_check=true` 会接受任意中间人证书；`esp-mqtt` 不设置 `broker.verification` 时根本不验证 Broker 身份。`-sni wrong.example` 实测会被 SAN 校验拒绝——校验是有效的，别在发布版关掉。
3. **错误直觉：QoS 1 会保证命令只执行一次。**
   **实际行为**：QoS 1 是 at-least-once。PUBACK 丢失或重连都会重投；本章实测同一 `request_id` 到达两次，去重后 `exec_count=1`，但回复发了两次。没有幂等键，设备会执行两次“重启/开锁”。
4. **错误直觉：断网时把所有遥测都存起来，恢复后一起发。**
   **实际行为**：断网可能持续数小时，无界队列会吃光 RAM/Flash。必须定容量、定丢弃策略、定 flush 速率；`-cap 3 -total 8` 实测最终只补发 `seq=6,7,8`。
5. **错误直觉：把命令 topic 设成 retained，设备一上线就能收到命令。**
   **实际行为**：Broker 会在每次订阅时重放最后一条 retained 命令；实测旧 `reboot` 被新客户端立刻收到。命令应非 retained、带 `request_id` 和过期时间；retained 只用于 shadow 并带版本号。
6. **错误直觉：Broker 持久会话能替代设备端缓存。**
   **实际行为**：持久会话缓存的是 Broker 发给设备的下行消息；设备离线时发出的遥测在到达 Broker 前就丢了。上行靠设备队列，下行靠 Broker 会话，方向相反。

## 进阶

- **TLS 会话恢复（session ticket）**：减少重连握手开销；mTLS 与证书轮换时要确认恢复不会绕过新的证书校验。
- **双 CA 灰度轮换**：信任 `old+new`，Broker 先切新证书，再逐步重签设备证书；按 CA 版本监控握手失败率。
- **Flash 环形日志**：消息 + CRC + seq 写入日志结构分区，双写/原子提交防掉电撕裂；启动扫描重建 head/tail，定期擦旧扇区。
- **命令语义与背压**：区分至少一次/最多一次；不可重复动作先持久化 `request_id` 在途状态，执行后写结果再回包。断网时对高频遥测聚合，把容量留给告警。
- **证书生命周期**：短有效期 + 自动续期 + Broker 侧吊销 + 安全元件存私钥；设备身份与租户/ACL 绑定（Ch 10）。

## 动手练习

1. 把 `ring` 改成 drop-newest，重跑 `-cap 3 -total 8`，说明哪种策略更适合遥测、哪种更适合告警。
2. 在 `cmd` 模式里模拟“执行后、回复前断电”：把 `seen` 持久化到文件，重启后同一 `request_id` 应返回缓存结果而不是再次执行。
3. 用 `openssl` 生成 `notBefore` 在未来的证书（或继续用 `-fake-time`）观察失败，再校时验证恢复。
4. 把队列改为按字节容量限制并加入“告警不丢”优先级；构造 10 条大消息 + 1 条告警，验证丢弃顺序。
5. **guided**：在 ESP32 上烧录骨架，停 Broker 或拔 AP，观察 `MQTT_EVENT_DISCONNECTED` 与重连 flush；用 `esp_tls` 错误码定位一次时钟/证书错误。

## 本章重点整理

- TLS 校验四件事：证书链到预置 CA、SAN/主机名、有效期、用途；mTLS 再加客户端证书校验与 CN→身份映射。
- 设备时钟与证书有效期强耦合：`GOT_IP → SNTP → TLS`，校时失败退避，不关闭校验。
- 上行断网缓存靠设备内有界环形队列；下行离线消息靠 Broker 持久会话（MQTT 5 `session_expiry_interval`），方向不同。
- QoS 1 = at-least-once：遥测用 `seq` 去重，命令用 `request_id` 幂等并缓存回复。
- retained 适合 shadow 状态，不适合命令；命令必须非 retained 且带过期/版本控制。
- ESP-IDF 用 `broker.verification.certificate`、`credentials.authentication.certificate/key`、`session.*`、`network.reconnect_timeout_ms`、`outbox.limit` 配齐 TLS、会话、遗嘱与重连边界。

## 自我检核

- [ ] 能画出 `Wi-Fi GOT_IP → SNTP → TLS → MQTT READY` 的顺序，并说出每步失败时重试还是告警
- [ ] 能解释 TLS 1.3 下为什么“客户端握手成功”仍可能被 mTLS 拒绝，以及如何观测
- [ ] 能说出 CA 预置、证书轮换重叠期和时钟同步各自解决什么问题
- [ ] 能区分 Broker 持久会话与设备端环形队列分别缓存哪个方向的消息
- [ ] 能解释 QoS 1 为什么产生重复命令，并用 `request_id` 设计幂等流程
- [ ] 能说明 retained shadow 与 retained command 的差异，以及为什么后者危险

## 延伸阅读

- **[ESP-IDF v5.5 — MQTT Client](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32/api-reference/protocols/mqtt.html)**：读 “Verification / Events / MQTT Message Retransmission / Configuration” 中 `broker.verification`、`credentials.authentication`、`session`、`network`、`outbox`；学 esp-mqtt 的 TLS/mTLS、事件、QoS 1 重传与自动重连边界；关联本章 guided 代码。
- **[MQTT Version 5.0 — OASIS Standard](https://docs.oasis-open.org/mqtt/mqtt/v5.0/os/mqtt-v5.0-os.html)**：读 §3.1.2.11 Session Expiry Interval、§3.3.1.3 RETAIN、§4.3.2 QoS 1 delivery；学持久会话、retained 与重复消息的规范语义；关联本章 `-x` 与 retained 实测。
- **[RFC 8446 — TLS 1.3](https://www.rfc-editor.org/rfc/rfc8446)**：读 §4 Handshake、§4.4.2 Certificate、§4.4.3 Certificate Verify；学握手时序、证书验证与 mTLS 认证位置；关联 `-no-cert` 的“本地握手成功、随后被拒”。
- **[Mosquitto — mosquitto-tls(7)](https://mosquitto.org/man/mosquitto-tls-7.html) / [mosquitto.conf(5)](https://mosquitto.org/man/mosquitto-conf-5.html)**：读 `require_certificate`、`cafile`、`certfile`、`keyfile`、`use_identity_as_username`、`persistence`；学临时 Broker 的 mTLS 校验；关联 `certificate required` 复现。

→ [Ch 20 设备端 OTA、Secure Boot、Flash 加密与 NVS](./20-ota-secure-boot-flash.md)
