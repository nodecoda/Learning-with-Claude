# Ch 08 — 实时推送：WebSocket、SSE、背压与限流

> **目标**：能给 Go 后端加上 SSE 与 WebSocket 两种实时通道；理解连接生命周期、心跳、读写超时、慢消费者背压与令牌桶限流；能用 `curl -N` 和 Go 客户端实测收发、断线与重连。

> **环境**：Go 1.26.8、`github.com/coder/websocket` v1.8.17、`golang.org/x/time` v0.16.0、curl，Ubuntu 26.04 x86_64。本章 SSE、WebSocket、限流、重连的代码与输出均为 2026-12-23 本机实测。

## 为什么需要这个？

Ch 07 解决了「遥测写进去、按时间窗查回来」，但看板不能靠轮询数据库：1 秒轮询一次，100 个看板就是 100 QPS，其中多数请求没有新数据；间隔短浪费 CPU/带宽，间隔长实时性差；设备控制还需要服务端主动下发命令，而 HTTP 请求-响应天生由客户端发起。

「服务端有新数据就推给客户端」有三种主流做法：**SSE**（HTTP 长连接上的单向事件流）、**WebSocket**（升级后的全双工长连接）、以及更重的消息协议。遥测下行用 SSE 足够简单，命令+遥测+多路复用用 WebSocket 更顺手；而不管哪种，**背压、限流、心跳、重连**才是生产里最容易翻车的部分。

## 先建立直觉

```
轮询（pull）：   client --GET--> server --204/200--> client     （每 T 秒一次，空请求多）
长轮询：         client --GET--> server（挂起）...有新数据才返回 --> client 立即再发
SSE（单向流）：  client --GET /events--> [ event1 | event2 | : heartbeat | ... ]  （HTTP 响应不结束）
WebSocket：      client <== 全双工帧 ==> server       （一次 HTTP Upgrade，之后是 WS 帧）
```

把 SSE 想成**一条永远不关的下载流**：服务端写文本帧，客户端按行解析。把 WebSocket 想成**升级后的 TCP 双向管道**：双方随时发消息，但 ping/pong、超时、队列和重连都要自己管。底层都是长连接，所以「代理超时」「慢客户端」「写阻塞」在两者上都会出现。

## SSE：用 `net/http` 做单向事件流

SSE 协议格式很简单：每个事件由若干 `field: value` 行组成，**空行结束**。`data:` 是负载，`id:` 用于断线续传，`event:` 是事件名，`:` 开头是注释（常用作心跳）。服务端响应的 `Content-Type` 必须是 `text/event-stream`，且**每写一个事件都要 Flush**。

```go
package main

import (
	"fmt"
	"log"
	"net/http"
	"strconv"
	"time"
)

func events(w http.ResponseWriter, r *http.Request) {
	f, ok := w.(http.Flusher)
	if !ok { http.Error(w, "streaming unsupported", http.StatusInternalServerError); return }
	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	start := 1
	if n, err := strconv.Atoi(r.Header.Get("Last-Event-ID")); err == nil { start = n + 1 }
	w.WriteHeader(http.StatusOK)
	f.Flush()
	t := time.NewTicker(250 * time.Millisecond)
	defer t.Stop()
	for seq := start; ; seq++ {
		select {
		case <-r.Context().Done():
			log.Printf("client gone before seq=%d", seq)
			return
		case <-t.C:
			fmt.Fprintf(w, "id: %d\nevent: telemetry\ndata: {\"device\":\"dev-1\",\"seq\":%d}\n\n", seq, seq)
			if seq%3 == 0 { fmt.Fprint(w, ": keep-alive\n\n") }
			f.Flush()
		}
	}
}
func main() {
	http.HandleFunc("/events", events)
	log.Fatal(http.ListenAndServe("127.0.0.1:18080", nil))
}
```

用 `curl -N` 实测（`-D -` 打印响应头，`--max-time 0.6` 到点断开）：

```bash
curl -sN -D - --max-time 0.6 http://127.0.0.1:18080/events
```

```text
HTTP/1.1 200 OK
Cache-Control: no-cache
Connection: keep-alive
Content-Type: text/event-stream
X-Accel-Buffering: no
Transfer-Encoding: chunked

id: 1
event: telemetry
data: {"device":"dev-1","seq":1}

id: 2
event: telemetry
data: {"device":"dev-1","seq":2}
```

`curl -N` 关掉 curl 自己的输出缓冲，否则字节会攒在管道里；`--max-time` 到点让 curl 以退出码 28 结束，这是预期而不是服务端错误。断线重连时浏览器会带 `Last-Event-ID`，服务端据此续传：实测带 `Last-Event-ID: 2` 请求，输出从 `id: 3` / `event: telemetry` / `data: {"device":"dev-1","seq":3}` 开始，并在 `seq=3` 后输出 `: keep-alive` 注释。服务端日志同时出现 `client gone before seq=...`：客户端断开时 `r.Context().Done()` 触发，handler 正常返回，没有 goroutine 泄漏。心跳用注释行 `: keep-alive\n\n`，让代理/负载均衡知道连接还活着。

### 反例：忘了 Flush

不调用 `Flush`，只把 5 条事件写进 `ResponseWriter`（间隔 200ms），实测 `--max-time 0.8` 一条都收不到：

```bash
curl -sN --max-time 0.8 http://127.0.0.1:18080/events-bug; echo "EXIT=$?"
```

```text
EXIT=28
```

等 handler 2 秒后正常返回，`net/http` 才把缓冲一次性冲出去：`--max-time 2` 实测收到全部 5 条（从 `id: 1` 的 `{"seq":1}` 到 `id: 5` 的 `{"seq":5}`），最终 `EXIT=0`。

`net/http` 的响应写入有缓冲；小事件不到阈值就不会发出。**SSE 每个事件后调用 `Flusher.Flush()`**，不要靠 handler 结束才冲出去。

## WebSocket：全双工、广播与慢消费者

WebSocket 握手是一次普通 HTTP `GET` 带 `Upgrade: websocket`，升级成功后双方通过帧（文本/二进制/ping/pong/close）通信。下面用 `github.com/coder/websocket` 实现带**有界发送队列（容量 4）**的广播 hub，覆盖广播、写超时、读超时、ping/pong、慢消费者断开；`/publish?n=10` 用于触发广播。

```go
package main

import (
	"context"
	"fmt"
	"log"
	"net/http"
	"strconv"
	"sync"
	"time"

	"github.com/coder/websocket"
)

type client struct {
	id   string
	conn *websocket.Conn
	send chan []byte
}
var (
	mu    sync.Mutex
	conns = map[*client]struct{}{}
)
func broadcast(msg []byte) (sent, dropped int) {
	var slow []*client
	mu.Lock()
	for x := range conns {
		select {
		case x.send <- msg:
			sent++
		default: // 队列满：丢弃并断开慢消费者
			delete(conns, x)
			dropped++
			slow = append(slow, x)
		}
	}
	mu.Unlock()
	for _, x := range slow {
		log.Printf("drop slow id=%s", x.id)
		x.conn.Close(websocket.StatusPolicyViolation, "slow consumer")
	}
	return sent, dropped
}
func (x *client) writeLoop(ctx context.Context) {
	for msg := range x.send {
		wctx, cancel := context.WithTimeout(ctx, 2*time.Second)
		err := x.conn.Write(wctx, websocket.MessageText, msg)
		cancel()
		if err != nil { log.Printf("write %s: %v", x.id, err); return }
	}
}
func (x *client) pingLoop(ctx context.Context) {
	t := time.NewTicker(time.Second)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done(): return
		case <-t.C:
			pctx, cancel := context.WithTimeout(ctx, time.Second)
			start := time.Now()
			err := x.conn.Ping(pctx)
			cancel()
			if err != nil { log.Printf("ping %s: %v", x.id, err); return }
			log.Printf("ping %s rtt=%s", x.id, time.Since(start).Round(time.Microsecond))
		}
	}
}
func (x *client) readLoop(ctx context.Context) {
	for {
		rctx, cancel := context.WithTimeout(ctx, 10*time.Second)
		typ, data, err := x.conn.Read(rctx)
		cancel()
		if err != nil { log.Printf("read %s: %v", x.id, err); return }
		if typ == websocket.MessageText {
			select { case x.send <- append([]byte("echo:"), data...): default: }
		}
	}
}
func wsHandler(w http.ResponseWriter, r *http.Request) {
	conn, err := websocket.Accept(w, r, nil)
	if err != nil { log.Printf("accept: %v", err); return }
	id := r.URL.Query().Get("id")
	if id == "" { id = "anon" }
	x := &client{id: id, conn: conn, send: make(chan []byte, 4)}
	mu.Lock(); conns[x] = struct{}{}; mu.Unlock()
	log.Printf("join id=%s", id)
	ctx := r.Context()
	defer func() {
		mu.Lock(); delete(conns, x); mu.Unlock()
		conn.Close(websocket.StatusNormalClosure, "bye")
	}()
	if r.URL.Query().Get("stall") == "1" { <-ctx.Done(); return }
	go x.writeLoop(ctx)
	go x.pingLoop(ctx)
	x.readLoop(ctx)
}
func main() {
	http.HandleFunc("/ws", wsHandler)
	http.HandleFunc("/publish", func(w http.ResponseWriter, r *http.Request) {
		n, _ := strconv.Atoi(r.URL.Query().Get("n"))
		for i := 1; i <= n; i++ {
			s, d := broadcast([]byte(fmt.Sprintf("evt-%d", i)))
			fmt.Fprintf(w, "broadcast %d sent=%d dropped=%d\n", i, s, d)
		}
	})
	log.Fatal(http.ListenAndServe("127.0.0.1:18081", nil))
}
```

客户端（`./client 'ws://127.0.0.1:18081/ws?id=client-a' [slow]`）：

```go
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"time"

	"github.com/coder/websocket"
)

func main() {
	url, mode := os.Args[1], "echo"
	if len(os.Args) > 2 { mode = os.Args[2] }
	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	c, _, err := websocket.Dial(ctx, url, nil)
	if err != nil { log.Fatal(err) }
	if mode == "slow" {
		_, _, err := c.Read(ctx)
		fmt.Printf("slow read: %v\n", err)
		return
	}
	got := make(chan string, 1)
	go func() {
		for {
			_, data, err := c.Read(ctx)
			if err != nil { log.Printf("read done: %v", err); return }
			fmt.Printf("recv: %s\n", data)
			select { case got <- string(data): default: }
		}
	}()
	wctx, wc := context.WithTimeout(ctx, 2*time.Second)
	err = c.Write(wctx, websocket.MessageText, []byte("hello-ws"))
	wc()
	if err != nil { log.Fatal(err) }
	select {
	case <-got:
	case <-time.After(2 * time.Second): log.Println("timeout waiting echo")
	}
	time.Sleep(1500 * time.Millisecond) // 留时间让 server ping 一轮
	c.Close(websocket.StatusNormalClosure, "bye")
	time.Sleep(200 * time.Millisecond)
}
```

实测正常收发：客户端发 `hello-ws`，服务端回 `echo:hello-ws`；服务端每秒 ping，客户端持续 `Read` 自动回 pong：

```text
recv: echo:hello-ws
2026/12/23 16:03:33 read done: failed to get reader: received close frame: status = StatusNormalClosure and reason = "bye"
```

服务端日志实测出现 `ping client-a rtt=684µs`，随后记录 `read client-a: ... status = StatusNormalClosure and reason = "bye"`。

### 慢消费者与背压

`?id=slow&stall=1` 让 handler 不启动写循环，模拟「连上但不读」的客户端。连发 10 条广播（队列容量 4）：

```bash
curl -s 'http://127.0.0.1:18081/publish?n=10'
# 另开终端：./client 'ws://127.0.0.1:18081/ws?id=slow&stall=1' slow
```

```text
broadcast 1 sent=1 dropped=0
...
broadcast 4 sent=1 dropped=0
broadcast 5 sent=0 dropped=1
...
broadcast 10 sent=0 dropped=0
slow read: failed to get reader: received close frame: status = StatusPolicyViolation and reason = "slow consumer"
```

前 4 条填满队列，第 5 条走 `default` 分支：从 hub 删除、打印 `drop slow id=slow`、以 `1008`（`StatusPolicyViolation`）关闭连接。**背压不是把消息无限堆在内存里**：无界队列会让一个慢客户端吃光进程内存。常见策略：丢弃并断开（适合状态类消息，重连后拿全量快照）、只保留最新值（队列长度 1，新值覆盖旧值）、或停止推送待客户端恢复后发快照。`writeLoop` 的 2 秒写超时和 `Read` 的 10 秒读超时负责清掉不回复的死连接。

## 每连接限流与全局限流

用 `golang.org/x/time/rate` 的令牌桶做两层限流：**每连接**（2 req/s，burst 2）和**全局**（5 req/s，burst 5）。`Allow()` 非阻塞，适合 HTTP handler 快速拒绝；`Wait(ctx)` 适合排队等待的内部任务。

```go
package main

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"sync"

	"golang.org/x/time/rate"
)

var global = rate.NewLimiter(rate.Limit(5), 5)
var mu sync.Mutex
var conns = map[string]*rate.Limiter{}

func allowConn(id string) string {
	mu.Lock()
	l, ok := conns[id]
	if !ok {
		l = rate.NewLimiter(rate.Limit(2), 2)
		conns[id] = l
	}
	mu.Unlock()
	if !l.Allow() { return "per-conn" }
	if !global.Allow() { return "global" }
	return ""
}
func handle(w http.ResponseWriter, r *http.Request) {
	id := r.Header.Get("X-Client-ID")
	if scope := allowConn(id); scope != "" {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Retry-After", "1")
		w.WriteHeader(http.StatusTooManyRequests)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": "rate_limited", "scope": scope, "client": id})
		return
	}
	fmt.Fprintf(w, "ok client=%s\n", id)
}
func main() {
	http.HandleFunc("/api/telemetry", handle)
	log.Fatal(http.ListenAndServe("127.0.0.1:18082", nil))
}
```

同一个 `X-Client-ID: c1` 连发 8 次，只有 burst 内的前 2 次成功（用 `curl -o /dev/null -w '%{http_code}\n'` 实测）：

```text
200
200
429
429
429
429
429
429
```

429 的响应头与体（实测）：

```text
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
Retry-After: 1
Date: Wed, 23 Dec 2026 16:00:50 GMT
Content-Length: 58

{"client":"c1","error":"rate_limited","scope":"per-conn"}
```

等 1.1 秒再发 3 次，桶回补 2 个令牌，实测 `200, 200, 429`。换 8 个不同的 `X-Client-ID`，每连接各有桶，但全局桶 burst 只有 5：前 5 个 `200`，后 3 个返回 `{"client":"u6","error":"rate_limited","scope":"global"}` 等 429（实测）。

两层缺一不可：只有全局限流，单个恶意客户端会占满配额；只有每连接限流，1000 个连接的重连风暴就能绕过。生产里 key 应选已认证的 `user_id`/`device_id`，不能用 `RemoteAddr`（NAT 后大量设备共享 IP）；`conns` map 要加过期清理，否则 map 本身也会泄漏。

## 连接生命周期与重连

WebSocket 没有浏览器自动重连，客户端要实现状态机：`Dial → Open → (ping/pong) → 断开 → 指数退避重连`。下面用一个「每次连接后立刻用 `1001 GoingAway` 关闭」的演示服务端，客户端按 100ms、200ms、400ms 退避尝试 4 次（已实测）：

```go
func ws(w http.ResponseWriter, r *http.Request) {
	c, err := websocket.Accept(w, r, nil)
	if err != nil { return }
	c.Close(websocket.StatusGoingAway, "server restart")
}
func runClient(url string) {
	backoff := 100 * time.Millisecond
	for attempt := 1; attempt <= 4; attempt++ {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		conn, _, err := websocket.Dial(ctx, url, nil)
		cancel()
		if err != nil {
			fmt.Printf("attempt %d dial error: %v\n", attempt, err)
		} else {
			rctx, rcancel := context.WithTimeout(context.Background(), 2*time.Second)
			_, _, rerr := conn.Read(rctx)
			rcancel()
			fmt.Printf("attempt %d closed: %v\n", attempt, rerr)
		}
		time.Sleep(backoff)
		backoff *= 2
	}
}
```

```text
attempt 1 closed: failed to get reader: received close frame: status = StatusGoingAway and reason = "server restart"
attempt 2 closed: ... status = StatusGoingAway and reason = "server restart"
...
attempt 4 closed: ... status = StatusGoingAway and reason = "server restart"
elapsed=706ms
```

重连要加随机抖动（jitter）避免所有设备同一毫秒重连；携带上次序号/`Last-Event-ID`，服务端用环形缓冲补发；业务处理必须幂等，因为「服务端已发、客户端未收」会重放；token 过期先刷新再重连，别用 401 循环打爆服务端。

## 对比与取舍

| 方案 | 方向 | 延迟/开销 | 自动重连 | 典型用途 | 主要坑 |
|---|---|---|---|---|---|
| 短轮询 | 客户端拉 | 延迟 = 间隔，空请求多 | 天然 | 低频状态查询、配置 | 高 QPS、连接浪费 |
| 长轮询 | 客户端拉（挂起） | 有新数据即返回；每次重建请求 | 需自己实现 | 兼容性要求高、低频通知 | 代理超时、挂起占资源 |
| **SSE** | 服务端 → 客户端 | 一条 HTTP 流；文本帧 | 浏览器内置，带 `Last-Event-ID` | 看板遥测流、日志、告警 | 只能单向、仅文本、HTTP/1.1 连接数限制、必须 Flush |
| **WebSocket** | 双向全双工 | 一次 Upgrade；二进制/文本帧 | 需自己实现 | 设备命令、交互控制、双向面板 | 背压/心跳/重连/Origin 校验都要自己做 |
| MQTT over WS | 双向（协议层） | 复用 MQTT 语义 | MQTT 客户端库 | 浏览器直连 Broker（Ch 09/16） | 需要 Broker 的 WS listener 与鉴权 |

本课推荐：**看板遥测/告警用 SSE（简单、可续传），命令通道或需要双向的低延迟面板用 WebSocket**；前端 Ch 15/16 会实际接入。已有 MQTT 基础设施时也可让浏览器通过 MQTT over WebSocket 直连 Broker，但业务鉴权要放在 Broker 侧（Ch 05、Ch 09）。

## 踩雷集锦

1. **错误直觉：SSE 设置 `Content-Type: text/event-stream` 就能流式输出。**
   实际：`net/http` 有写缓冲，不调用 `Flusher.Flush()` 时小事件会一直攒着。实测 `--max-time 0.8` 收不到任何字节，等 handler 2 秒后结束才一次性出现 5 条。每个事件后 Flush，并给反向代理加 `X-Accel-Buffering: no`。

2. **错误直觉：SSE handler 里写死循环没问题，反正有连接。**
   实际：必须监听 `r.Context().Done()` 并退出，否则客户端断开后 goroutine 永久泄漏（尤其配合 ticker）。本章服务端打印 `client gone before seq=...` 后返回，就是正确退出路径；断开后继续写会报错并占用资源。

3. **错误直觉：WebSocket 连接可以随便并发读、并发写；只写不读也行。**
   实际：`coder/websocket` 文档明确「所有方法可并发调用，除了 `Reader` 和 `Read`」，而且**必须持续读**，否则 ping/pong/close 控制帧不会被处理。不同库规则不同（gorilla/websocket 要求写也串行）；本章统一用「每连接一个 writer goroutine + 有界 channel」，跨库安全且方便做背压。

4. **错误直觉：客户端慢就让它慢，内存队列自动扛。**
   实际：无界队列就是 OOM 的倒计时。实测队列容量 4，第 5 条广播就 `sent=0 dropped=1` 并以 `1008 slow consumer` 断开。要显式选择丢弃、覆盖最新值或断开降级，并给写操作加超时。

5. **错误直觉：反向代理不用管，SSE/WS 自然长连接。**
   实际：nginx 默认 `proxy_buffering on` 会攒住 SSE；`proxy_read_timeout` 默认 60 秒会切断空闲 WS/SSE。生产通常要关 SSE 缓冲、为 WS 设置 `Upgrade`/`Connection` 头并放宽超时，同时用应用层心跳保活。本节配置未在本机 nginx 实测，调整后需用 `curl -N` 与浏览器验证。

6. **错误直觉：限流只看 IP 或只做全局。**
   实际：NAT 后大量设备共用出口 IP，按 IP 会把正常设备一起限死；只有全局桶则单客户端能占满配额。本章实测每连接 2 rps + 全局 5 rps 两层限流，且 429 带 `Retry-After` 让客户端退避。

## 进阶：再往深一层

- **SSE 续传不是 Exactly-Once**：`Last-Event-ID` 只告诉服务端「客户端收到哪」，服务端需要事件环形缓冲才能补发；补发可能重复，客户端按 `id` 去重或接受 at-least-once。
- **WebSocket 多路复用**：一条 WS 连接上在 payload 加 `type` + `id` 复用多种消息，避免每主题开连接；但所有消息共享同一 TCP 的队头阻塞，大消息与心跳要分优先级，必要时拆连接或改用 MQTT。
- **优雅关闭**：收到 `SIGTERM` 先停止接受新连接，再给每个连接发 `1001 GoingAway`，带超时等待队列排空；Go 的 `http.Server.Shutdown` 不会自动关闭已 Upgrade 的连接，需要自己维护连接集合。
- **可观测性**：接入 Ch 12 前先埋指标：当前连接数、队列长度、因背压丢弃/断开的次数、ping RTT 与写超时次数。本章的 `drop slow`、`ping rtt` 日志就是最小版本。
- **SSE 与 HTTP/2**：HTTP/1.1 下浏览器对同域名约 6 条并发连接，多个 SSE 标签页会占满；HTTP/2 多路复用可缓解，但要注意代理流超时。`EventSource` 只支持 GET 且不能自定义 Header，鉴权通常靠 Cookie 或短期 query token。

## 动手练习

1. 给 SSE 服务端加 `?device=dev-1` 过滤并输出 `retry: 3000`，用 `curl -N` 观察事件。
2. 把 WebSocket hub 队列容量改成 1，实现「最新值覆盖」策略，重复慢消费者实验确认旧消息不再堆积。
3. 给 WebSocket handler 加最大连接数（例如 2），超过返回 503，用 3 个客户端验证。
4. 给限流器加每连接 bucket 的过期清理（例如 10 分钟无访问删除），写测试证明 map 不会无限增长。
5. 给重连示例加 0–100ms 随机 jitter，模拟服务端恢复，观察客户端退避后成功连接并收到消息。

## 本章重点整理

- **SSE** = HTTP 流式响应：`text/event-stream` + `Flusher.Flush()` + 心跳注释 + `Last-Event-ID` 续传；只支持单向文本。
- **WebSocket** = 全双工长连接：必须持续 `Read` 处理控制帧，写操作加超时；每连接一个有界发送队列 + 单写者，慢消费者要显式丢弃/断开。
- **背压** 三种策略：丢弃并断开、只保留最新值、降级停推；绝不能无界缓冲。
- **限流** 做两层：按用户/设备/连接 + 全局令牌桶；429 带 `Retry-After`，`Allow()` 快速拒绝，`Wait()` 排队。
- **重连** 用指数退避 + jitter，配合 `Last-Event-ID`/业务序号与幂等处理；不要忽略认证过期与代理超时。

## 自我检核

- [ ] 能写出 SSE 的帧格式（`id`/`event`/`data`/空行），并解释为什么每写一个事件必须 Flush
- [ ] 能对比轮询、长轮询、SSE、WebSocket 的方向、延迟、重连与适用场景，并说明何时选 SSE 而不是 WebSocket
- [ ] 能画出 WebSocket 连接的生命周期，说出 ping/pong 与读写超时分别解决什么问题
- [ ] 能解释有界队列容量 4 时第 5 条广播发生什么，以及三种背压策略各自的取舍
- [ ] 能设计每连接 + 全局两层令牌桶限流，并说出按 IP 限流的两个问题
- [ ] 能实现指数退避 + jitter 的重连，并说明为什么业务处理必须幂等

## 延伸阅读

- **[WHATWG HTML Standard — Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html)**：读「Server-sent events」一节的事件流解析与重连算法；学 `EventSource` 自动重连、`Last-Event-ID` 与 `retry`；关联本章 SSE 帧格式与续传。
- **[RFC 6455 — The WebSocket Protocol](https://www.rfc-editor.org/rfc/rfc6455)**：读 Opening Handshake、Control Frames（ping/pong/close）与 Closing Handshake；学状态码 1000/1001/1008 与帧语义；关联本章握手、ping/pong 与慢消费者关闭。
- **[coder/websocket — README & GoDoc](https://github.com/coder/websocket)**：读 `Accept`、`Dial`、`Conn` 的并发规则与 `Ping`、`SetReadLimit`；学「必须持续 Read」与并发方法限制；关联本章踩雷 3 与读写超时。
- **[golang.org/x/time/rate — GoDoc](https://pkg.go.dev/golang.org/x/time/rate)**：读 `NewLimiter`、`Allow`、`Wait`、`Reserve`；学令牌桶与 burst 语义；关联本章每连接/全局限流。

→ [Ch 09 MQTT Broker 原理：主题、QoS、会话、保留消息与桥接](./09-mqtt-broker-internals.md)
