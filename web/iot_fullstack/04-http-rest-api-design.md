# Ch 04 — HTTP/REST API 设计与 OpenAPI
> **目标**：能为一组 IoT 资源设计稳定的 HTTP 语义（方法、状态码、幂等、缓存），用 Go 1.22+ 的 `net/http` 路由写出可运行的设备 CRUD 服务，并用 OpenAPI 3.1 把契约固化成可校验的文件。
> **环境**：Go 1.26.8 linux/amd64，curl 8.18.0，`kin-openapi` 的 `validate`（`go install github.com/getkin/kin-openapi/cmd/validate@latest`）。除标注外，命令与输出均为 2026-12-23 本机实测；实验目录 `.scratch/iot_fullstack/agent-a2/ch04/`。

## 为什么需要这个？
设备接入、运维面板、OTA、第三方集成最终都落在 HTTP API 上。API 不是「把 struct 转成 JSON」：设备断网重试会重复发送同一请求，客户端会按分页拉列表，网关会缓存 GET，前端会把状态码当控制流，队友会照 OpenAPI 生成 SDK。任何一个语义含糊，都会变成重复建连、误报成功或线上难排障。REST 把资源（这里是 `/api/v1/devices/{id}`）与标准方法、标准状态码绑定，让通用基础设施无需读你的代码，就能判断请求是否安全、能否重试、能否缓存。

## 先建立直觉
```
客户端 (curl / React / 设备管理服务)
   │  HTTP/1.1: METHOD /api/v1/devices/{id} + headers + JSON body
   v
+---------------------- Go HTTP Server ------------------------+
| 解析请求行/头/体；ServeMux 按 method + path pattern 匹配      |
| handler: 查 Content-Type → 解码 JSON → 校验 → 加锁改 store   |
| 响应: 状态码 + Location/ETag/Cache-Control + JSON 错误体      |
+--------------------------------------------------------------+
   v
状态码说“结果”，响应体说“数据或错误”；重试前先看方法是否幂等
```
**GET 读取且安全**、**POST 创建（非幂等，靠幂等键补）**、**PUT 整体替换（幂等）**、**PATCH 局部更新（按设计幂等）**、**DELETE 删除（效果幂等）**。安全（safe）指不改服务端状态，幂等（idempotent）指重复执行与执行一次效果相同——两者不是一回事。

## HTTP 语义：方法、状态码、幂等与缓存
| 方法 | 安全 | 幂等 | 本服务的语义 | 典型状态码 |
|---|---|---|---|---|
| `GET /api/v1/devices` | 是 | 是 | 分页、过滤列表 | 200、400 |
| `POST /api/v1/devices` | 否 | 否（可加幂等键） | 创建；缺省 `status=provisioned` | 201、400、409、415、422 |
| `GET /api/v1/devices/{id}` | 是 | 是 | 读取单个设备，带 ETag | 200、304、404 |
| `PUT /api/v1/devices/{id}` | 否 | 是 | 全量替换 `name/model/status` | 200、400、404 |
| `PATCH /api/v1/devices/{id}` | 否 | 是（设计上） | 只改出现字段 | 200、400、404 |
| `DELETE /api/v1/devices/{id}` | 否 | 是（效果） | 删除；再次删除返回 404 | 204、404 |

状态码按「谁需要采取动作」选：200/201/204 成功；304 缓存仍新鲜；400 请求格式/校验错；404 资源不存在；405 方法不对；409 唯一性冲突；415 媒体类型不对；422 语义冲突（同一幂等键换了载荷）；429 限流（Ch 08 展开）；5xx 才是服务端故障。**永远不要用 200 包一个 `{"ok":false}` 当失败**，否则重试、监控、SDK 和网关缓存全部失效。

缓存与条件请求：`GET` 单设备返回 `ETag: "dev-001-v1"` 和 `Cache-Control: private, max-age=0, must-revalidate`；客户端带 `If-None-Match` 命中时返回 **304 无响应体**，写请求不应被缓存。幂等键给非幂等 POST 打补丁：客户端生成唯一键，服务端首次执行并保存结果，重放同一键返回同一响应（`Idempotency-Replayed: true`）；同键不同载荷返回 422。限流按租户/设备/API key 做令牌桶，超限返回 429 和 `Retry-After`，实现与背压细节见 [Ch 08](./08-realtime-websocket-sse.md)。

## 底层机制：Go 1.22+ `net/http` 路由、方法/路径模式与请求生命周期
从 Go 1.22 起，`http.ServeMux` 原生支持 `"GET /api/v1/devices/{id}"` 这样的方法与路径模式：`r.PathValue("id")` 取路径参数，方法不匹配时标准库返回 405 并带 `Allow`。但它的 404/405 默认是 `text/plain`，会破坏统一 JSON 错误契约；下面用「方法无关模式」兜底：更具体的带方法模式优先匹配，剩下的方法落到 JSON 405 handler，`"/"` 兜底 404。注意模式有优先级（更具体者胜出）；以 `/` 结尾的模式会匹配子树，想让末尾精确匹配（如 `/b/{$}` 只匹配 `/b/`、不匹配 `/b/x`）要用 `{$}`。

下面是完整可运行服务（内存存储 + `sync.Mutex`），覆盖 CRUD、错误体、分页过滤、ETag/304、幂等键与 JSON 405/404：

```go
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"log"
	"mime"
	"net/http"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

const apiPrefix = "/api/v1"

var (
	deviceIDRe  = regexp.MustCompile(`^[a-z0-9][a-z0-9-]{2,31}$`)
	validStatus = map[string]bool{"provisioned": true, "online": true, "offline": true, "disabled": true}
)

type Device struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Model     string `json:"model"`
	Status    string `json:"status"`
	Version   int    `json:"version"`
	UpdatedAt string `json:"updated_at"`
}

type Input struct { // nil 表示 PATCH 中未出现的字段
	ID     *string `json:"id"`
	Name   *string `json:"name"`
	Model  *string `json:"model"`
	Status *string `json:"status"`
}

type idemRec struct {
	hash     string
	location string
	body     []byte
}

type API struct {
	mu      sync.Mutex
	devices map[string]*Device
	idem    map[string]idemRec
}

func str(p *string) string {
	if p == nil { return "" }
	return strings.TrimSpace(*p)
}
func writeRaw(w http.ResponseWriter, status int, body []byte) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}
func writeJSON(w http.ResponseWriter, status int, v any) {
	b, _ := json.Marshal(v)
	writeRaw(w, status, b)
}
func writeErr(w http.ResponseWriter, status int, code, msg string, details map[string]string) {
	e := map[string]any{"code": code, "message": msg}
	if len(details) > 0 { e["details"] = details }
	writeJSON(w, status, map[string]any{"error": e})
}
func decodeJSON(w http.ResponseWriter, r *http.Request, dst any) ([]byte, bool) {
	if mt, _, err := mime.ParseMediaType(r.Header.Get("Content-Type")); err != nil || mt != "application/json" {
		writeErr(w, 415, "unsupported_media_type", "Content-Type must be application/json", nil)
		return nil, false
	}
	raw, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
	if err != nil {
		writeErr(w, 400, "invalid_body", err.Error(), nil)
		return nil, false
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		writeErr(w, 400, "invalid_json", err.Error(), nil)
		return nil, false
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		writeErr(w, 400, "invalid_json", "body must contain exactly one JSON object", nil)
		return nil, false
	}
	return raw, true
}

func (a *API) list(w http.ResponseWriter, r *http.Request) {
	q, errs := r.URL.Query(), map[string]string{}
	limit, offset := 20, 0
	if s := q.Get("limit"); s != "" {
		n, err := strconv.Atoi(s)
		if err != nil || n < 1 || n > 100 { errs["limit"] = "must be an integer in [1,100]" } else { limit = n }
	}
	if s := q.Get("offset"); s != "" {
		n, err := strconv.Atoi(s)
		if err != nil || n < 0 { errs["offset"] = "must be an integer >= 0" } else { offset = n }
	}
	status, model := q.Get("status"), q.Get("model")
	if status != "" && !validStatus[status] { errs["status"] = "must be one of provisioned|online|offline|disabled" }
	if len(errs) > 0 { writeErr(w, 400, "validation_failed", "invalid query parameters", errs); return }

	a.mu.Lock()
	all := make([]Device, 0, len(a.devices))
	for _, d := range a.devices {
		if (status == "" || d.Status == status) && (model == "" || d.Model == model) {
			all = append(all, *d)
		}
	}
	a.mu.Unlock()
	sort.Slice(all, func(i, j int) bool { return all[i].ID < all[j].ID })
	start, end := min(offset, len(all)), min(offset+limit, len(all))
	var next any
	if end < len(all) { next = end }
	writeJSON(w, 200, map[string]any{
		"items": all[start:end],
		"page":  map[string]any{"limit": limit, "offset": offset, "total": len(all), "next_offset": next},
	})
}

func (a *API) create(w http.ResponseWriter, r *http.Request) {
	var in Input
	raw, ok := decodeJSON(w, r, &in)
	if !ok { return }
	id, name, model, status := str(in.ID), str(in.Name), str(in.Model), str(in.Status)
	if status == "" { status = "provisioned" }
	errs := map[string]string{}
	if !deviceIDRe.MatchString(id) { errs["id"] = "must match ^[a-z0-9][a-z0-9-]{2,31}$" }
	if name == "" { errs["name"] = "required" }
	if model == "" { errs["model"] = "required" }
	if !validStatus[status] { errs["status"] = "must be one of provisioned|online|offline|disabled" }
	if len(errs) > 0 { writeErr(w, 400, "validation_failed", "invalid device payload", errs); return }

	key := r.Header.Get("Idempotency-Key")
	sum := sha256.Sum256(raw)
	hash := hex.EncodeToString(sum[:])
	a.mu.Lock()
	if key != "" {
		if rec, hit := a.idem[key]; hit {
			a.mu.Unlock()
			if rec.hash != hash { writeErr(w, 422, "idempotency_key_reused", "Idempotency-Key was used with a different payload", nil); return }
			w.Header().Set("Location", rec.location)
			w.Header().Set("Idempotency-Replayed", "true")
			writeRaw(w, 201, rec.body)
			return
		}
	}
	if _, exists := a.devices[id]; exists {
		a.mu.Unlock()
		writeErr(w, 409, "device_exists", "device "+id+" already exists", nil)
		return
	}
	d := &Device{ID: id, Name: name, Model: model, Status: status,
		Version: 1, UpdatedAt: time.Now().UTC().Format(time.RFC3339)}
	a.devices[d.ID] = d
	body, _ := json.Marshal(d)
	loc := apiPrefix + "/devices/" + d.ID
	if key != "" { a.idem[key] = idemRec{hash: hash, location: loc, body: body} }
	a.mu.Unlock()
	w.Header().Set("Location", loc)
	writeRaw(w, 201, body)
}

func (a *API) get(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	a.mu.Lock()
	d, ok := a.devices[id]
	var out Device
	if ok { out = *d }
	a.mu.Unlock()
	if !ok { writeErr(w, 404, "not_found", "device "+id+" not found", nil); return }
	etag := `"` + out.ID + `-v` + strconv.Itoa(out.Version) + `"`
	w.Header().Set("ETag", etag)
	w.Header().Set("Cache-Control", "private, max-age=0, must-revalidate")
	if r.Header.Get("If-None-Match") == etag { w.WriteHeader(304); return }
	writeJSON(w, 200, out)
}

// PUT 必须给全 name/model/status；PATCH 只改出现的字段；两者都只在内容变化时升版本。
func (a *API) update(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var in Input
	if _, ok := decodeJSON(w, r, &in); !ok { return }
	errs := map[string]string{}
	if in.ID != nil && str(in.ID) != id { errs["id"] = "must match URL path id" }
	if r.Method == http.MethodPut {
		for k, p := range map[string]*string{"name": in.Name, "model": in.Model, "status": in.Status} {
			if p == nil { errs[k] = "required in PUT" }
		}
	} else if in.Name == nil && in.Model == nil && in.Status == nil {
		errs["body"] = "at least one field is required"
	}
	if in.Name != nil && str(in.Name) == "" { errs["name"] = "required" }
	if in.Model != nil && str(in.Model) == "" { errs["model"] = "required" }
	if in.Status != nil && !validStatus[str(in.Status)] { errs["status"] = "must be one of provisioned|online|offline|disabled" }
	if len(errs) > 0 { writeErr(w, 400, "validation_failed", "invalid device payload", errs); return }
	a.mu.Lock()
	d, ok := a.devices[id]
	if !ok {
		a.mu.Unlock()
		writeErr(w, 404, "not_found", "device "+id+" not found", nil)
		return
	}
	changed := false
	if in.Name != nil && d.Name != str(in.Name) { d.Name, changed = str(in.Name), true }
	if in.Model != nil && d.Model != str(in.Model) { d.Model, changed = str(in.Model), true }
	if in.Status != nil && d.Status != str(in.Status) { d.Status, changed = str(in.Status), true }
	if changed {
		d.Version++
		d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	}
	out := *d
	a.mu.Unlock()
	writeJSON(w, 200, out)
}

func (a *API) del(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	a.mu.Lock()
	_, exists := a.devices[id]
	delete(a.devices, id)
	a.mu.Unlock()
	if !exists { writeErr(w, 404, "not_found", "device "+id+" not found", nil); return }
	w.WriteHeader(204)
}

func main() {
	a := &API{devices: map[string]*Device{}, idem: map[string]idemRec{}}
	mux := http.NewServeMux()
	mux.HandleFunc("GET "+apiPrefix+"/devices", a.list)
	mux.HandleFunc("POST "+apiPrefix+"/devices", a.create)
	mux.HandleFunc("GET "+apiPrefix+"/devices/{id}", a.get)
	mux.HandleFunc("PUT "+apiPrefix+"/devices/{id}", a.update)
	mux.HandleFunc("PATCH "+apiPrefix+"/devices/{id}", a.update)
	mux.HandleFunc("DELETE "+apiPrefix+"/devices/{id}", a.del)
	// 方法无关模式只做兜底：未匹配方法得到 JSON 405，而不是标准库默认的 text/plain。
	mux.HandleFunc(apiPrefix+"/devices", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Allow", "GET, POST")
		writeErr(w, 405, "method_not_allowed", "method "+r.Method+" is not allowed", nil)
	})
	mux.HandleFunc(apiPrefix+"/devices/{id}", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Allow", "GET, PUT, PATCH, DELETE")
		writeErr(w, 405, "method_not_allowed", "method "+r.Method+" is not allowed", nil)
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		writeErr(w, 404, "route_not_found", "no route for "+r.Method+" "+r.URL.Path, nil)
	})
	addr := os.Getenv("ADDR")
	if addr == "" { addr = "127.0.0.1:8080" }
	log.Printf("listening on http://%s", addr)
	log.Fatal((&http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 5 * time.Second}).ListenAndServe())
}
```
底层流程：`ServeMux` 只做 method+path 匹配；`decodeJSON` 用 `mime.ParseMediaType` 精确检查 `application/json`（`application/json; charset=utf-8` 可过、`text/plain` 415）、最多读 1 MiB（生产用 `http.MaxBytesReader` 显式返回 413）、`DisallowUnknownFields()` 防字段拼错、再检查尾随 token；handler 在锁内拷贝、校验、版本自增；`writeJSON` 统一 `Content-Type`。内存存储只适合本章演示，Ch 06 换成 PostgreSQL。

## 运行与 curl 实测
```bash
mkdir -p ~/iot-lab/ch04 && cd ~/iot-lab/ch04   # 把上面代码存为 main.go
go mod init example.com/ch04
go run .
```
```text
2026/12/23 15:59:13 listening on http://127.0.0.1:8080
```
另一终端执行（`-w` 把状态码拼在响应体后；`header{...}` 读响应头）：
```bash
B=http://127.0.0.1:8080
curl -sS -w ' [%{http_code}] loc=%header{location}\n' -X POST "$B/api/v1/devices" -H 'Content-Type: application/json' -d '{"id":"dev-001","name":"greenhouse-gw","model":"esp32-s3-devkit","status":"online"}'
curl -sS -w ' [%{http_code}]\n' -X POST "$B/api/v1/devices" -H 'Content-Type: application/json' -d '{"id":"dev-001","name":"greenhouse-gw","model":"esp32-s3-devkit"}'
curl -sS -w ' [%{http_code}]\n' -X POST "$B/api/v1/devices" -H 'Content-Type: application/json' -d '{"id":"Bad_ID","name":"","model":"esp32","status":"flying"}'
curl -sS -w ' [%{http_code}]\n' -X POST "$B/api/v1/devices" -d '{"id":"dev-009","name":"x","model":"y"}'
curl -sS -w ' [%{http_code}]\n' -X POST "$B/api/v1/devices" -H 'Content-Type: application/json' -d '{"id":"dev-002","name":"pump-controller","model":"esp32-devkit","status":"offline"}'
curl -sS -w ' [%{http_code}]\n' "$B/api/v1/devices?limit=1&offset=0"
curl -sS -w ' [%{http_code}]\n' "$B/api/v1/devices?limit=1&offset=1"
curl -sS -o /dev/null -w 'etag=%header{etag} cache=%header{cache-control}\n' "$B/api/v1/devices/dev-001"
curl -sS -o /dev/null -w 'status=%{http_code} etag=%header{etag}\n' -H 'If-None-Match: "dev-001-v1"' "$B/api/v1/devices/dev-001"
curl -sS -w ' [%{http_code}]\n' "$B/api/v1/devices/dev-404"
curl -sS -w ' [%{http_code}] replay=%header{idempotency-replayed} loc=%header{location}\n' -X POST "$B/api/v1/devices" -H 'Content-Type: application/json' -H 'Idempotency-Key: req-0001' -d '{"id":"dev-005","name":"sensor-05","model":"esp32-s3-devkit"}'
curl -sS -w ' [%{http_code}] replay=%header{idempotency-replayed} loc=%header{location}\n' -X POST "$B/api/v1/devices" -H 'Content-Type: application/json' -H 'Idempotency-Key: req-0001' -d '{"id":"dev-005","name":"sensor-05","model":"esp32-s3-devkit"}'
curl -sS -w ' [%{http_code}]\n' -X POST "$B/api/v1/devices" -H 'Content-Type: application/json' -H 'Idempotency-Key: req-0001' -d '{"id":"dev-006","name":"other","model":"esp32"}'
curl -sS -w ' [%{http_code}]\n' -X PUT "$B/api/v1/devices/dev-001" -H 'Content-Type: application/json' -d '{"name":"greenhouse-gw","model":"esp32-s3-devkit","status":"offline"}'
curl -sS -w ' [%{http_code}]\n' -X PUT "$B/api/v1/devices/dev-001" -H 'Content-Type: application/json' -d '{"name":"greenhouse-gw","model":"esp32-s3-devkit","status":"offline"}'
curl -sS -w ' [%{http_code}]\n' -X PATCH "$B/api/v1/devices/dev-001" -H 'Content-Type: application/json' -d '{"status":"online"}'
curl -sS -o /dev/null -w 'status=%{http_code}\n' -X DELETE "$B/api/v1/devices/dev-001"
curl -sS -w ' [%{http_code}]\n' -X DELETE "$B/api/v1/devices/dev-001"
curl -sS -w ' [%{http_code}] allow=%header{allow}\n' -X DELETE "$B/api/v1/devices"
```
```text
{"id":"dev-001","name":"greenhouse-gw","model":"esp32-s3-devkit","status":"online","version":1,"updated_at":"2026-12-23T15:59:13Z"} [201] loc=/api/v1/devices/dev-001
{"error":{"code":"device_exists","message":"device dev-001 already exists"}} [409]
{"error":{"code":"validation_failed","details":{"id":"must match ^[a-z0-9][a-z0-9-]{2,31}$","name":"required","status":"must be one of provisioned|online|offline|disabled"},"message":"invalid device payload"}} [400]
{"error":{"code":"unsupported_media_type","message":"Content-Type must be application/json"}} [415]
{"id":"dev-002","name":"pump-controller","model":"esp32-devkit","status":"offline","version":1,"updated_at":"2026-12-23T15:59:13Z"} [201]
{"items":[{"id":"dev-001","name":"greenhouse-gw","model":"esp32-s3-devkit","status":"online","version":1,"updated_at":"2026-12-23T15:59:13Z"}],"page":{"limit":1,"next_offset":1,"offset":0,"total":2}} [200]
{"items":[{"id":"dev-002","name":"pump-controller","model":"esp32-devkit","status":"offline","version":1,"updated_at":"2026-12-23T15:59:13Z"}],"page":{"limit":1,"next_offset":null,"offset":1,"total":2}} [200]
etag="dev-001-v1" cache=private, max-age=0, must-revalidate
status=304 etag="dev-001-v1"
{"error":{"code":"not_found","message":"device dev-404 not found"}} [404]
{"id":"dev-005","name":"sensor-05","model":"esp32-s3-devkit","status":"provisioned","version":1,"updated_at":"2026-12-23T15:59:13Z"} [201] replay= loc=/api/v1/devices/dev-005
{"id":"dev-005","name":"sensor-05","model":"esp32-s3-devkit","status":"provisioned","version":1,"updated_at":"2026-12-23T15:59:13Z"} [201] replay=true loc=/api/v1/devices/dev-005
{"error":{"code":"idempotency_key_reused","message":"Idempotency-Key was used with a different payload"}} [422]
{"id":"dev-001","name":"greenhouse-gw","model":"esp32-s3-devkit","status":"offline","version":2,"updated_at":"2026-12-23T15:59:13Z"} [200]
{"id":"dev-001","name":"greenhouse-gw","model":"esp32-s3-devkit","status":"offline","version":2,"updated_at":"2026-12-23T15:59:13Z"} [200]
{"id":"dev-001","name":"greenhouse-gw","model":"esp32-s3-devkit","status":"online","version":3,"updated_at":"2026-12-23T15:59:13Z"} [200]
status=204
{"error":{"code":"not_found","message":"device dev-001 not found"}} [404]
{"error":{"code":"method_not_allowed","message":"method DELETE is not allowed"}} [405] allow=GET, POST
```
两次 PUT 都停在 `version:2`，证明重复 PUT 没有副作用；PATCH 只发 `{"status":"online"}` 就够；DELETE 第二次返回 404，但「设备已不存在」的效果是幂等的。405 的 `Allow` 来自方法无关兜底；`curl -d` 不带 `Content-Type` 得到 415，因为 `-d` 默认发送 `application/x-www-form-urlencoded`。

## 进一步用法：JSON 编解码、错误体、分页与过滤
- 错误体固定 `{"error":{"code","message","details?"}}`：`code` 给机器分支、`message` 给人排障；本实现用 map 序列化，输出里 `code`/`details`/`message` 按字母序。生产可迁移到 RFC 9457 `application/problem+json`。
- `decodeJSON` 拒绝未知字段与多余 token；`PATCH {}` 返回 400；响应统一 `application/json; charset=utf-8`，不要在错误时回 HTML。
- 分页响应带 `page.limit/offset/total/next_offset`，`limit` 限 1–100、`offset >= 0`，`next_offset` 为 `null` 表示结束；过滤只白名单 `status`、`model`（字段要有索引）。深 offset 会越来越慢，生产换稳定排序的游标分页（`(updated_at, id)` 或 `id > last_id`，见 Ch 06）；排序键不唯一会导致重复/漏项。
- 幂等键生产要落 Postgres/Redis 并设 TTL（覆盖重试窗口），按租户隔离，存 `request_hash` 防同键换载荷，唯一约束防并发重复执行；本服务用内存 map 演示。

## 版本化、幂等键与限流
- **版本化**：URL 主版本 `/api/v1` 简单直观；兼容性新增字段/枚举值不算破坏；删字段、改语义、改必填才开 `/api/v2`，并用 `Deprecation`/`Sunset` 头通知下线时间。不要把版本藏在请求体里。
- **幂等键与限流**：只对非幂等写要求 `Idempotency-Key`，重放返回首次响应并加 `Idempotency-Replayed: true`，同键不同载荷 422；限流按租户/设备/API key 做令牌桶，在认证后执行，超限 429 + `Retry-After`（实现见 [Ch 08](./08-realtime-websocket-sse.md)）。

## OpenAPI 3.1：把设备 API 固化成契约
OpenAPI 3.1 的 Schema 对齐 JSON Schema 2020-12，所以可空整数写成 `type: [integer, 'null']`。下面 spec 与实现逐一对应（`NewDevice` 用于 POST、`DevicePut` 用于 PUT、`DevicePatch` 用于 PATCH）：
```yaml
openapi: 3.1.0
info: {title: IoT Device API, version: 1.0.0}
paths:
  /api/v1/devices:
    get:
      parameters: [{in: query, name: limit, schema: {type: integer, minimum: 1, maximum: 100}}, {in: query, name: offset, schema: {type: integer, minimum: 0}}, {in: query, name: status, schema: {$ref: '#/components/schemas/Status'}}]
      responses: {'200': {description: page, content: {application/json: {schema: {$ref: '#/components/schemas/Page'}}}}, '400': {$ref: '#/components/responses/Err'}}
    post:
      parameters: [{in: header, name: Idempotency-Key, schema: {type: string}}]
      requestBody: {required: true, content: {application/json: {schema: {$ref: '#/components/schemas/NewDevice'}}}}
      responses: {'201': {description: created, content: {application/json: {schema: {$ref: '#/components/schemas/Device'}}}}, '400': {$ref: '#/components/responses/Err'}, '409': {$ref: '#/components/responses/Err'}, '415': {$ref: '#/components/responses/Err'}, '422': {$ref: '#/components/responses/Err'}}
  /api/v1/devices/{id}:
    parameters: [{in: path, name: id, required: true, schema: {type: string, pattern: '^[a-z0-9][a-z0-9-]{2,31}$'}}]
    get:
      responses: {'200': {description: device, content: {application/json: {schema: {$ref: '#/components/schemas/Device'}}}}, '304': {description: not modified}, '404': {$ref: '#/components/responses/Err'}}
    put:
      requestBody: {required: true, content: {application/json: {schema: {$ref: '#/components/schemas/DevicePut'}}}}
      responses: {'200': {description: replaced, content: {application/json: {schema: {$ref: '#/components/schemas/Device'}}}}, '400': {$ref: '#/components/responses/Err'}, '404': {$ref: '#/components/responses/Err'}}
    patch:
      requestBody: {required: true, content: {application/json: {schema: {$ref: '#/components/schemas/DevicePatch'}}}}
      responses: {'200': {description: patched, content: {application/json: {schema: {$ref: '#/components/schemas/Device'}}}}, '400': {$ref: '#/components/responses/Err'}, '404': {$ref: '#/components/responses/Err'}}
    delete:
      responses: {'204': {description: deleted}, '404': {$ref: '#/components/responses/Err'}}
components:
  responses:
    Err: {description: error, content: {application/json: {schema: {$ref: '#/components/schemas/Error'}}}}
  schemas:
    Status: {type: string, enum: [provisioned, online, offline, disabled]}
    NewDevice: {type: object, additionalProperties: false, required: [id, name, model], properties: {id: {type: string, pattern: '^[a-z0-9][a-z0-9-]{2,31}$'}, name: {type: string, minLength: 1}, model: {type: string, minLength: 1}, status: {$ref: '#/components/schemas/Status'}}}
    DevicePut: {type: object, additionalProperties: false, required: [name, model, status], properties: {id: {type: string}, name: {type: string, minLength: 1}, model: {type: string, minLength: 1}, status: {$ref: '#/components/schemas/Status'}}}
    DevicePatch: {type: object, additionalProperties: false, minProperties: 1, properties: {name: {type: string, minLength: 1}, model: {type: string, minLength: 1}, status: {$ref: '#/components/schemas/Status'}}}
    Device: {type: object, required: [id, name, model, status, version, updated_at], properties: {id: {type: string}, name: {type: string}, model: {type: string}, status: {$ref: '#/components/schemas/Status'}, version: {type: integer, minimum: 1}, updated_at: {type: string, format: date-time}}}
    Page: {type: object, required: [items, page], properties: {items: {type: array, items: {$ref: '#/components/schemas/Device'}}, page: {type: object, required: [limit, offset, total, next_offset], properties: {limit: {type: integer}, offset: {type: integer}, total: {type: integer}, next_offset: {type: [integer, 'null']}}}}}
    Error: {type: object, required: [error], properties: {error: {type: object, required: [code, message], properties: {code: {type: string}, message: {type: string}, details: {type: object, additionalProperties: {type: string}}}}}}
```
用 `kin-openapi` 校验器实测（首次会下载模块）：
```bash
go install github.com/getkin/kin-openapi/cmd/validate@latest
~/go/bin/validate openapi.yaml
echo "exit=$?"
```
```text
exit=0
```
故意删掉 `info.title` 看它是否真报错：
```bash
sed 's/title: IoT Device API, //' openapi.yaml > /tmp/bad-openapi.yaml
~/go/bin/validate /tmp/bad-openapi.yaml
echo "exit=$?"
```
```text
2026/12/23 15:59:18 Validation error: invalid info: value of title must be a non-empty string
exit=1
```
校验通过只证明 spec 结构合法，不证明实现与 spec 一致；CI 还应拿真实响应按 spec 做契约测试（`kin-openapi` 的 `openapi3filter` 或 Schemathesis），否则契约会漂移。

## 对比与取舍：REST / RPC / GraphQL
| 方案 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|
| REST + JSON | 通用、可缓存、调试直观、HTTP 语义现成 | 复杂聚合要多请求；接口粒度靠人设计 | 设备 CRUD、运维 API、开放平台——**本课主线** |
| gRPC / RPC | 强类型 IDL、二进制、流式、延迟低 | 浏览器支持弱、代理/缓存不透明、排障需工具 | 内部服务、设备-网关高频调用（Ch 09/24 再看） |
| GraphQL | 客户端按需取字段、一次聚合多资源 | 缓存/限流复杂、N+1 风险、权限逐字段、学习成本高 | 字段多且前端多样的聚合层，不宜直接暴露设备控制 |

别把「用 REST」当教条：设备控制/遥测可以用 MQTT（Ch 09、Ch 19），内部管理面用 REST，实时面板用 WebSocket/SSE（Ch 08、Ch 15）。

## 踩雷集锦
1. **错误直觉：统一返回 200，body 里写 `success:false` 就行。** 实际：HTTP 状态码是缓存、重试、监控和 SDK 的公共信号。错误必须用 4xx/5xx 并配稳定的 `error.code`，否则 Prometheus 按 2xx 统计会把失败藏起来。
2. **错误直觉：PUT 和 PATCH 都每次都升版本才叫幂等。** 实际：幂等是「重复请求不改变结果」。两次相同 PUT 都停在 `version:2`；PATCH 只改提交字段；PUT 缺字段应 400，而不是悄悄清空。
3. **错误直觉：`curl -d '{"id":...}'` 就是发 JSON。** 实际：`curl -d` 默认 `application/x-www-form-urlencoded`，服务端应返回 415；要显式加 `-H 'Content-Type: application/json'`。服务端也不要用 `strings.HasPrefix` 判类型，`application/json-patch+json` 会误判，用 `mime.ParseMediaType`。
4. **错误直觉：分页边界差一个无所谓。** 实际：`limit=0`/负数/超大值、`offset > total` 都要处理；本服务做 clamp 和 `next_offset`，否则前端会多拉一页或死循环。
5. **错误直觉：时间用本地字符串或 Unix 秒都行。** 实际：JSON 时间统一 RFC 3339（如 `2026-12-23T15:59:13Z`，UTC），明确时区偏移，避免夏令时/设备时钟漂移；比对用 UTC，展示层再本地化。

## 进阶：再往深一层
- **乐观并发**：`If-Match: "dev-001-v2"` + 不匹配返回 412，把「读-改-写」竞争挡在服务端；本章 ETag 只做了缓存校验，还没做 `If-Match`。
- **幂等键持久化**：把 `(tenant_id, key) -> (request_hash, status, response_body, expires_at)` 存 Postgres/Redis，唯一约束防并发重复执行；重放前校验 hash，过期清理。
- **契约驱动**：把 `openapi.yaml` 放进仓库，CI 跑 lint + 真实响应校验 + 生成客户端，改 spec 的 PR 自动提醒前端。
- **限流与认证**：限流中间件按 token bucket 放行（Ch 08 给实现），认证/租户权限在 Ch 05；内存锁不是并发安全的持久层，Ch 06 起换数据库事务。

## 动手练习
1. 给设备加 `firmware` 字段，同步更新 OpenAPI，让 `validate` 通过，并确认响应 JSON 与 spec 一致。
2. 实现 `If-Match`：PUT 带过期 ETag 返回 412；先改设备再用旧 ETag 试一次，贴出真实输出。
3. 把 `limit/offset` 改成按 `id` 的游标分页，用两台设备验证翻页无重复、无遗漏。

## 本章重点整理
- REST 的可用性来自统一语义：方法安全/幂等、准确状态码、稳定错误体、可缓存 GET、可重试写请求。
- Go 1.22+ `ServeMux` 支持方法与路径模式；默认 404/405 是纯文本，生产要用兜底 handler 统一 JSON。
- 解码要查 `Content-Type`、限制体积、拒绝未知字段与多余 token；错误体给机器 `code` 和人话 `message`。
- 分页/过滤要有边界与稳定排序；幂等键解决 POST 重试；ETag 解决条件缓存；版本化用 `/api/v1`；OpenAPI 3.1 校验通过只是第一步，还要对真实响应做契约测试。

## 自我检核
- [ ] 不看资料说出 PUT 与 PATCH、安全与幂等的区别，并解释为什么第一次 DELETE 204、第二次 404 仍算幂等
- [ ] 能说出 `curl -d` 为何得到 415，以及服务端为什么要用 `mime.ParseMediaType`
- [ ] 能解释 ETag + `If-None-Match` 如何产生 304，304 为什么不带响应体
- [ ] 能画出请求从 ServeMux 到 store 再写 JSON 的流程，并指出锁保护的是什么
- [ ] 能说出 `next_offset` 为 null 的含义、深分页为什么慢，以及幂等键的持久化设计

## 延伸阅读
- **[RFC 9110 — HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110)**：读 §9 Methods、§13 Conditional Requests、§15 Status Codes；学安全/幂等/条件请求的规范定义；对应本章 PUT/PATCH 与 ETag。
- **[RFC 9457 — Problem Details for HTTP APIs](https://www.rfc-editor.org/rfc/rfc9457)**：读 §3 成员字段与 §4 扩展；学标准错误体设计；对比本例 `{"error":{...}}` 的取舍。
- **[OpenAPI Specification 3.1.1](https://spec.openapis.org/oas/v3.1.1.html)**：读 Paths、Components、Responses 与 Schema Object；学 3.1 与 JSON Schema 对齐（如 `type: [integer, 'null']`）；对应本章 spec。
- **[Go `net/http` — ServeMux](https://pkg.go.dev/net/http#ServeMux)**：读 pattern 语法、优先级与 `Request.PathValue`；学 Go 1.22 路由行为；解释本章 405 兜底。
- **[Stripe API — Idempotent requests](https://docs.stripe.com/api/idempotent_requests)**：读 Idempotency-Key 生命周期与参数不匹配处理；学生产幂等键设计；对应本章 `req-0001` 与 422。

→ [Ch 05 认证授权：OAuth2、OIDC、JWT、mTLS 与 RBAC](./05-auth-oauth-jwt-mtls.md)
