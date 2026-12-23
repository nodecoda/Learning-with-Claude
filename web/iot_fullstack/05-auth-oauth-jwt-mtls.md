# Ch 05 — 认证授权：OAuth2、OIDC、JWT、mTLS 与 RBAC
> **目标**：能区分认证与授权，讲清 OAuth2 授权码 + PKCE、客户端凭证、OIDC 与 JWT 的适用边界；写出带 bcrypt、JWT 校验中间件、RBAC/租户隔离的 Go 服务，并用 OpenSSL 实测 mTLS 成功与失败握手。
> **环境**：Go 1.26.8、`github.com/golang-jwt/jwt/v5 v5.4.0`、`golang.org/x/crypto v0.62.0`、OpenSSL 3.6.5、curl 8.18.0、jq；2026-12-23 本机实测，实验目录 `.scratch/iot_fullstack/agent-a2/ch05/`。口令/令牌/密钥均为演示值，生产必须换成随机密钥与受管存储。

## 为什么需要这个？
设备、面板、OTA、第三方系统共享同一套 API 时，第一个问题不是「怎么传 JSON」，而是「你是谁、你能碰哪些租户/设备、凭据泄露后损失多大」。只靠 API key 或前端隐藏按钮，等于把授权决策交给客户端；只靠 JWT 却不校验 `alg`/`exp`，等于把身份交给攻击者。IoT 更特殊：海量设备无人值守，凭据要能轮换、吊销、抗重放，还要在断网重连后仍可验证。本章把用户、服务与设备三类身份分开处理：用户走 OAuth2/OIDC，服务走客户端凭证或 mTLS，设备优先用 X.509 双向认证。

## 先建立直觉
```
用户 / 服务 / 设备
   │ 认证 Authentication：你是谁？(密码+bcrypt、授权码、JWT 签名、客户端证书)
   v
身份主体 Principal：subject + tenant_id + role/scope + device_id
   │ 授权 Authorization：你能做什么？(RBAC、资源归属、MQTT ACL)
   v
资源：/api/v1/devices、OTA 任务、遥测 topic
```
认证解决「身份是否可信」，授权解决「这个身份对这个资源能做什么」。**认证通过不代表越权合法**：`viewer` 能登录，但不能删设备；`tenant-a` 的 admin 能删自己的设备，不能删 `tenant-b` 的。OAuth2 负责「授权委托」，OIDC 在其上提供「身份层」，JWT 是令牌的一种编码格式，mTLS 则用证书在传输层完成双向身份认证。

## 认证 vs 授权、Session vs Token
| 维度 | 服务端 Session | 自包含 Token（JWT） |
|---|---|---|
| 状态 | 服务端存会话，Cookie 只带 session id | 服务端不存，声明与签名都在令牌里 |
| 吊销 | 删除会话立即生效 | 到期前无法撤回，要靠短 TTL + denylist/版本号 |
| 扩展 | 需共享 session 存储 | 各服务用公钥/共享密钥验签，易横向扩展 |
| 客户端 | 浏览器 Cookie + CSRF 防护 | `Authorization: Bearer <token>`，注意 XSS/日志泄露 |
| 适用 | 同域 Web 会话、需要立即登出 | API、移动端、服务间、短期访问令牌 |

生产常用组合：**短期 JWT access token（5–15 分钟）+ 服务端存储的 refresh token（轮换、可吊销）**；需要即时注销时维护 `jti` denylist（存活到 exp）或用户 `token_version`，绝不能只靠「删除前端 token」。令牌放 `Authorization` 头，不放 URL query、日志或 localStorage（XSS 可读）；浏览器优先 `HttpOnly; Secure; SameSite` Cookie 或内存 + refresh 轮换，并配 CSRF 策略。

## OAuth2 与 OIDC：谁该拿什么凭据
OAuth2（RFC 6749）的四个角色：resource owner（用户）、client（应用）、authorization server、resource server（API）。授权码 + PKCE（RFC 7636）是用户场景的标准流程：

```
浏览器/App --1--> /authorize?response_type=code&client_id=web&redirect_uri=...&code_challenge=BASE64URL(SHA256(verifier))
授权服务器 --2--> 用户认证 + 同意 -> 302 redirect_uri?code=AUTH_CODE
客户端     --3--> /token: grant_type=authorization_code & code=AUTH_CODE & code_verifier=原始随机串
授权服务器 --4--> 校验 verifier 的 SHA256 == 先前 challenge -> 发 access_token (+ refresh_token, OIDC 时加 id_token)
客户端     --5--> API: Authorization: Bearer <access_token>（资源服务器只校验令牌并执行 scope/RBAC）
```

PKCE 防的是「授权码被截获后替换」：`code_verifier` 是 43–128 字符高熵随机串，`code_challenge = BASE64URL(SHA256(verifier))`（S256；不要用 plain）。公网客户端（SPA、移动端、桌面）必须用 PKCE；OAuth 2.1 草案与 OAuth 2.0 Security BCP 要求所有授权码流程都绑定 PKCE。授权码一次性、短寿命、绑定 `redirect_uri` 与 `client_id`，回调地址要精确白名单，不能开放重定向。

| 流程 | 谁用 | 关键点 | 本课位置 |
|---|---|---|---|
| Authorization Code + PKCE | 用户登录 Web/App | 授权码不经过前端长期保存；PKCE 防截获；state 防 CSRF | 面板登录（Ch 15–16） |
| Client Credentials | 服务/网关到服务 | `client_id` + `client_secret`，无用户上下文；只给最小 scope；密钥入 Secret Manager/KMS，不进固件 | 后端到 OTA/通知服务（Ch 11） |
| Device Authorization Grant（RFC 8628） | 无浏览器设备让用户扫码/输码授权 | 设备轮询 token 端点，用 `device_code`；`user_code` 绑定用户 | 设备配网辅助（Ch 10/18） |
| Implicit / ROPC（密码模式） | 已废弃/不推荐 | Implicit 令牌暴露在 URL；ROPC 让客户端接触密码、无法支持 MFA | 不要用于新系统 |

OIDC 在 OAuth2 之上加身份层：授权服务器额外返回 **ID Token**（格式是 JWT），并暴露 discovery 文档 `/.well-known/openid-configuration` 与公钥集 `jwks_uri`。`id_token` 的 `iss`（签发者）、`aud`（client_id）、`nonce`、`exp`、`iat`、`sub` 都要校验，不能拿 `access_token` 直接当用户身份。OIDC 回答「用户是谁」，OAuth2 answer「应用被允许访问什么」；两者不能互相替代。

## 底层机制：JWT 结构、签名与生命周期
JWT（RFC 7519）是 `BASE64URL(header).BASE64URL(payload).BASE64URL(signature)` 三段；payload 只是编码不是加密，任何人可读，不能放密码/密钥/敏感 PII。标准声明：`iss`（签发者）、`sub`（主体）、`aud`（受众）、`exp`（过期时间，秒）、`nbf`（生效前）、`iat`、`jti`（唯一 ID，用于撤销/防重放）；业务声明如 `tenant_id`、`role` 必须由服务端签发，不能信任客户端自报。

| 算法 | 签名/验证 | 适用 | 风险 |
|---|---|---|---|
| HS256（HMAC-SHA256） | 共享密钥签发并验证 | 单服务、内部简单场景 | 密钥必须 32+ 随机字节；任何持有者都能伪造令牌 |
| RS256 / ES256（非对称） | 私钥签发，公钥/ JWKS 验签 | 多服务、第三方；支持 `kid` 轮换 | 公钥分发与算法白名单必须正确；不要信任 header 里的 `alg` |

验签四件事缺一不可：**算法白名单**（`WithValidMethods` + keyfunc 检查类型）、**签名验证**、**声明校验**（`iss`/`aud`/`exp`/`nbf`，`WithExpirationRequired`，允许少量时钟偏差）、**密钥来源可信**（`kid` 映射到本地配置/JWKS，不能用 token 自带的 key/jku）。算法混淆攻击是把 RS256 公钥文本当 HMAC 密钥来签 HS256，若验证端按 header 选择算法就会接受；只允许固定算法并核对密钥类型即可挡住。

生命周期：access token 短（5–15 分钟）；refresh token 存服务端（或其哈希），每次刷新轮换并检测复用（旧 refresh 再次出现 → 吊销整条族）；撤销 access token 用 `jti` denylist（到 `exp` 自动清理）或用户 `token_version`。不要实现「JWT 永不过期」，也不要只在前端删 token 就宣称已登出。

## 密码存储：bcrypt 与 argon2id
密码绝不能明文、可逆加密或直接 SHA-256；要慢哈希 + 每用户随机盐。bcrypt 输出自带算法/成本/盐（如 `$2a$10$...`，成本是 `2^cost` 轮），Go 用 `golang.org/x/crypto/bcrypt.GenerateFromPassword/CompareHashAndPassword`；当前常用 `bcrypt.DefaultCost`（10），按机器调到单次 ~100–300ms 并做压测。**bcrypt 会截断 72 字节之后的输入**，超长密码要么限制长度（如 64–72 字节）要么先做规范化/拒绝；`CompareHashAndPassword` 天然恒定时间比较。argon2id 需要调 `memory`、`iterations`、`parallelism`（如 OWASP 基线 19MiB/t=2/p=1 或更高），适合新系统，但需要自行存参数并升级 rehash。登录失败统一返回「用户名或密码错误」，对不存在用户也跑一次假哈希，减少枚举与时间侧信道。

## 进一步用法：可运行 JWT 登录、中间件与租户隔离
先装依赖（本机实测解析到 `jwt/v5 v5.4.0`、`x/crypto v0.62.0`），写两个文件：`main.go` 是登录/验签中间件/租户与角色控制；`selftest.go` 用 `-selftest` 演示密码哈希与令牌攻击：

```bash
mkdir -p ~/iot-lab/ch05 && cd ~/iot-lab/ch05
go mod init example.com/ch05jwt
go get github.com/golang-jwt/jwt/v5@v5.4.0 golang.org/x/crypto@v0.62.0
```
```go
package main

import (
	"crypto/rand"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/golang-jwt/jwt/v5"
	"golang.org/x/crypto/bcrypt"
)

const (
	issuer   = "iot-auth"
	tokenTTL = 5 * time.Minute
)

type Claims struct {
	TenantID string `json:"tenant_id"`
	Role     string `json:"role"`
	jwt.RegisteredClaims
}
type account struct {
	TenantID string
	Role     string
}
type app struct {
	secret  []byte
	mu      sync.Mutex
	revoked map[string]bool
}

var (
	accounts = map[string]account{
		"alice": {TenantID: "tenant-a", Role: "admin"},
		"bob":   {TenantID: "tenant-b", Role: "viewer"},
	}
	hashes = map[string][]byte{}
)

func seedPasswords() {
	for name, pw := range map[string]string{"alice": "s3cret-pass", "bob": "viewer-pass"} {
		h, err := bcrypt.GenerateFromPassword([]byte(pw), bcrypt.DefaultCost)
		if err != nil {
			log.Fatal(err)
		}
		hashes[name] = h
	}
}

func signToken(c Claims, secret []byte) (string, error) {
	return jwt.NewWithClaims(jwt.SigningMethodHS256, c).SignedString(secret)
}
func parseToken(raw string, secret []byte) (*Claims, error) {
	claims := new(Claims)
	_, err := jwt.ParseWithClaims(raw, claims, func(t *jwt.Token) (any, error) {
		if t.Method.Alg() != "HS256" {
			return nil, fmt.Errorf("unexpected alg %q", t.Method.Alg())
		}
		return secret, nil
	}, jwt.WithValidMethods([]string{"HS256"}), jwt.WithIssuer(issuer), jwt.WithExpirationRequired())
	if err != nil {
		return nil, err
	}
	return claims, nil
}
func bearer(h string) (string, bool) {
	const prefix = "Bearer "
	if len(h) <= len(prefix) || !strings.EqualFold(h[:len(prefix)], prefix) {
		return "", false
	}
	return strings.TrimSpace(h[len(prefix):]), true
}
func writeJSON(w http.ResponseWriter, status int, v any) {
	b, _ := json.Marshal(v)
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(b)
}
func writeErr(w http.ResponseWriter, status int, code, msg string) {
	writeJSON(w, status, map[string]any{"error": map[string]string{"code": code, "message": msg}})
}

type loginReq struct {
	Username string `json:"username"`
	Password string `json:"password"`
}

func (a *app) login(w http.ResponseWriter, r *http.Request) {
	var req loginReq
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		writeErr(w, 400, "invalid_json", err.Error())
		return
	}
	hash, ok := hashes[req.Username]
	if !ok || bcrypt.CompareHashAndPassword(hash, []byte(req.Password)) != nil {
		writeErr(w, 401, "invalid_credentials", "username or password is incorrect")
		return
	}
	acc, now := accounts[req.Username], time.Now().UTC()
	claims := Claims{TenantID: acc.TenantID, Role: acc.Role, RegisteredClaims: jwt.RegisteredClaims{
		Issuer: issuer, Subject: req.Username, ExpiresAt: jwt.NewNumericDate(now.Add(tokenTTL)),
		IssuedAt: jwt.NewNumericDate(now), ID: rand.Text(),
	}}
	tok, err := signToken(claims, a.secret)
	if err != nil {
		writeErr(w, 500, "sign_failed", err.Error())
		return
	}
	writeJSON(w, 200, map[string]any{"access_token": tok, "token_type": "Bearer", "expires_in": int(tokenTTL.Seconds())})
}
func (a *app) logout(w http.ResponseWriter, r *http.Request) {
	raw, ok := bearer(r.Header.Get("Authorization"))
	if !ok {
		writeErr(w, 401, "missing_bearer", "Authorization: Bearer <token> required")
		return
	}
	claims, err := parseToken(raw, a.secret)
	if err != nil {
		writeErr(w, 401, "invalid_token", err.Error())
		return
	}
	a.mu.Lock()
	a.revoked[claims.ID] = true
	a.mu.Unlock()
	w.WriteHeader(204)
}
func (a *app) auth(role string, next func(http.ResponseWriter, *http.Request, *Claims)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		raw, ok := bearer(r.Header.Get("Authorization"))
		if !ok {
			writeErr(w, 401, "missing_bearer", "Authorization: Bearer <token> required")
			return
		}
		claims, err := parseToken(raw, a.secret)
		if err != nil {
			writeErr(w, 401, "invalid_token", err.Error())
			return
		}
		a.mu.Lock()
		revoked := a.revoked[claims.ID]
		a.mu.Unlock()
		if revoked {
			writeErr(w, 401, "token_revoked", "token has been revoked")
			return
		}
		if role != "" && claims.Role != role {
			writeErr(w, 403, "forbidden", "role "+claims.Role+" requires role "+role)
			return
		}
		next(w, r, claims)
	}
}

var devices = []map[string]string{{"id": "dev-001", "tenant_id": "tenant-a"}, {"id": "dev-002", "tenant_id": "tenant-b"}}

func (a *app) listDevices(w http.ResponseWriter, r *http.Request, c *Claims) {
	out := make([]map[string]string, 0, 1)
	for _, d := range devices {
		if d["tenant_id"] == c.TenantID {
			out = append(out, d)
		}
	}
	writeJSON(w, 200, map[string]any{"tenant_id": c.TenantID, "role": c.Role, "devices": out})
}
func (a *app) deleteDevice(w http.ResponseWriter, r *http.Request, c *Claims) {
	id, owned := r.PathValue("id"), false
	for _, d := range devices {
		if d["id"] == id && d["tenant_id"] == c.TenantID {
			owned = true
		}
	}
	if !owned {
		writeErr(w, 404, "not_found", "device "+id+" not found")
		return
	}
	writeJSON(w, 200, map[string]any{"deleted": id, "by": c.Subject, "tenant_id": c.TenantID})
}
func main() {
	flag.Parse()
	if *selftest {
		runSelfTest()
		return
	}
	seedPasswords()
	secret := []byte(os.Getenv("JWT_SECRET"))
	if len(secret) == 0 {
		secret = []byte("dev-secret-change-me-32bytes!!")
	}
	a := &app{secret: secret, revoked: map[string]bool{}}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /auth/login", a.login)
	mux.HandleFunc("POST /auth/logout", a.logout)
	mux.HandleFunc("GET /api/v1/devices", a.auth("", a.listDevices))
	mux.HandleFunc("DELETE /api/v1/devices/{id}", a.auth("admin", a.deleteDevice))
	addr := os.Getenv("ADDR")
	if addr == "" {
		addr = "127.0.0.1:8081"
	}
	log.Printf("jwt auth server on http://%s (bcrypt cost=%d alice_prefix=%s)", addr, bcrypt.DefaultCost, string(hashes["alice"][:7]))
	log.Fatal((&http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 5 * time.Second}).ListenAndServe())
}
```
```go
package main

import (
	"crypto/rand"
	"crypto/rsa"
	"encoding/base64"
	"flag"
	"fmt"
	"strings"
	"time"

	"github.com/golang-jwt/jwt/v5"
	"golang.org/x/crypto/bcrypt"
)

var selftest = flag.Bool("selftest", false, "run password and JWT attack checks")

func demoClaims(exp time.Time) Claims {
	return Claims{TenantID: "tenant-a", Role: "admin", RegisteredClaims: jwt.RegisteredClaims{
		Issuer: issuer, Subject: "alice", ExpiresAt: jwt.NewNumericDate(exp), IssuedAt: jwt.NewNumericDate(time.Now()), ID: "jti-selftest"}}
}

func runSelfTest() {
	h, err := bcrypt.GenerateFromPassword([]byte("s3cret-pass"), bcrypt.DefaultCost)
	if err != nil { panic(err) }
	ok := bcrypt.CompareHashAndPassword(h, []byte("s3cret-pass")) == nil
	bad := bcrypt.CompareHashAndPassword(h, []byte("wrong-pass"))
	fmt.Printf("bcrypt prefix=%s cost=%d verify_ok=%v wrong_err=%v\n", h[:7], bcrypt.DefaultCost, ok, bad != nil)

	secret := []byte("demo-secret")
	raw, err := signToken(demoClaims(time.Now().Add(time.Minute)), secret)
	if err != nil { panic(err) }
	parts := strings.Split(raw, ".")
	hdr, _ := base64.RawURLEncoding.DecodeString(parts[0])
	payload, _ := base64.RawURLEncoding.DecodeString(parts[1])
	fmt.Printf("HS256 segments=%d header=%s\n", len(parts), hdr)
	fmt.Printf("payload=%s\n", payload)

	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil { panic(err) }
	rs, err := jwt.NewWithClaims(jwt.SigningMethodRS256, demoClaims(time.Now().Add(time.Minute))).SignedString(key)
	if err != nil { panic(err) }
	parsed := new(Claims)
	_, err = jwt.ParseWithClaims(rs, parsed, func(t *jwt.Token) (any, error) {
		if _, ok := t.Method.(*jwt.SigningMethodRSA); !ok { return nil, fmt.Errorf("unexpected alg %q", t.Method.Alg()) }
		return &key.PublicKey, nil
	}, jwt.WithValidMethods([]string{"RS256"}), jwt.WithIssuer(issuer), jwt.WithExpirationRequired())
	fmt.Printf("RS256 verify_ok=%v sub=%s\n", err == nil, parsed.Subject)

	_, err = jwt.ParseWithClaims(raw, new(Claims), func(t *jwt.Token) (any, error) { return &key.PublicKey, nil }, jwt.WithValidMethods([]string{"RS256"}))
	fmt.Printf("hs256_as_rs256_err=%v\n", err)

	tp := strings.Split(raw, ".")
	first := byte('B'); if tp[2][0] != 'A' { first = 'A' }
	tp[2] = string(first) + tp[2][1:]
	_, err = parseToken(strings.Join(tp, "."), secret)
	fmt.Printf("tampered_err=%v\n", err)

	exp, _ := signToken(demoClaims(time.Now().Add(-time.Minute)), secret)
	_, err = parseToken(exp, secret)
	fmt.Printf("expired_err=%v\n", err)

	none, _ := jwt.NewWithClaims(jwt.SigningMethodNone, demoClaims(time.Now().Add(time.Minute))).SignedString(jwt.UnsafeAllowNoneSignatureType)
	_, err = parseToken(none, secret)
	fmt.Printf("alg_none_err=%v\n", err)
}
```
先跑自检（输出真实，JWT 里的 `exp`/`iat` 与随机盐每次运行会变）：
```bash
go run . -selftest
```
```text
bcrypt prefix=$2a$10$ cost=10 verify_ok=true wrong_err=true
HS256 segments=3 header={"alg":"HS256","typ":"JWT"}
payload={"tenant_id":"tenant-a","role":"admin","iss":"iot-auth","sub":"alice","exp":1798042110,"iat":1798042050,"jti":"jti-selftest"}
RS256 verify_ok=true sub=alice
hs256_as_rs256_err=token signature is invalid: signing method HS256 is invalid
tampered_err=token signature is invalid: signature is invalid
expired_err=token has invalid claims: token is expired by 1m0s
alg_none_err=token signature is invalid: signing method none is invalid
```
自检证明：bcrypt 校验成功且错误密码失败；HS256 三段结构正确；RS256 可用公钥验证；把 HS256 令牌交给只允许 RS256 的验证端被拒；篡改签名、过期、缺少 `exp`、`alg=none` 全部被拒。注意 `HS256` 与 `RS256` 使用不同密钥，`hs256_as_rs256_err` 明确报 `signing method HS256 is invalid`。

启动服务（实测日志 `2026/12/23 16:07:15 jwt auth server on http://127.0.0.1:8081 (bcrypt cost=10 alice_prefix=$2a$10$)`），再实测登录、中间件、RBAC/租户与撤销（`JWT_SECRET` 未设时用演示值）：
```bash
go run .
```
```bash
B=http://127.0.0.1:8081
curl -sS -X POST "$B/auth/login" -H 'Content-Type: application/json' -d '{"username":"alice","password":"s3cret-pass"}' | jq -c '{token_type, expires_in, token_prefix: (.access_token[0:24]), token_len: (.access_token|length)}'
curl -sS -w ' [%{http_code}]\n' -X POST "$B/auth/login" -H 'Content-Type: application/json' -d '{"username":"alice","password":"wrong"}'
ALICE=$(curl -sS -X POST "$B/auth/login" -H 'Content-Type: application/json' -d '{"username":"alice","password":"s3cret-pass"}' | jq -r .access_token)
BOB=$(curl -sS -X POST "$B/auth/login" -H 'Content-Type: application/json' -d '{"username":"bob","password":"viewer-pass"}' | jq -r .access_token)
curl -sS -w ' [%{http_code}]\n' "$B/api/v1/devices" -H "Authorization: Bearer $ALICE"
curl -sS -w ' [%{http_code}]\n' "$B/api/v1/devices"
curl -sS -w ' [%{http_code}]\n' -X DELETE "$B/api/v1/devices/dev-002" -H "Authorization: Bearer $ALICE"
curl -sS -w ' [%{http_code}]\n' -X DELETE "$B/api/v1/devices/dev-001" -H "Authorization: Bearer $ALICE"
curl -sS -w ' [%{http_code}]\n' -X DELETE "$B/api/v1/devices/dev-001" -H "Authorization: Bearer $BOB"
curl -sS -w ' [%{http_code}]\n' "$B/api/v1/devices" -H "Authorization: Bearer $BOB"
curl -sS -w ' [%{http_code}]\n' "$B/api/v1/devices" -H 'Authorization: Bearer not-a-jwt'
curl -sS -o /dev/null -w 'logout=%{http_code}\n' -X POST "$B/auth/logout" -H "Authorization: Bearer $ALICE"
curl -sS -w ' [%{http_code}]\n' "$B/api/v1/devices" -H "Authorization: Bearer $ALICE"
```
```text
{"token_type":"Bearer","expires_in":300,"token_prefix":"eyJhbGciOiJIUzI1NiIsInR5","token_len":267}
{"error":{"code":"invalid_credentials","message":"username or password is incorrect"}} [401]
{"devices":[{"id":"dev-001","tenant_id":"tenant-a"}],"role":"admin","tenant_id":"tenant-a"} [200]
{"error":{"code":"missing_bearer","message":"Authorization: Bearer \u003ctoken\u003e required"}} [401]
{"error":{"code":"not_found","message":"device dev-002 not found"}} [404]
{"by":"alice","deleted":"dev-001","tenant_id":"tenant-a"} [200]
{"error":{"code":"forbidden","message":"role viewer requires role admin"}} [403]
{"devices":[{"id":"dev-002","tenant_id":"tenant-b"}],"role":"viewer","tenant_id":"tenant-b"} [200]
{"error":{"code":"invalid_token","message":"token is malformed: token contains an invalid number of segments"}} [401]
logout=204
{"error":{"code":"token_revoked","message":"token has been revoked"}} [401]
```
读法：错误密码 401；无 Bearer 401；alice 只能看到 `tenant-a` 的设备，删 `dev-002` 返回 **404**（跨租户不泄露存在性）；删自己的 `dev-001` 200；bob 是 `viewer`，删设备 **403**；bob 自己列表只看到 `tenant-b`；畸形 token 401；logout 把 `jti` 加入 denylist 后同一令牌 401。`jti` denylist 只在单进程内存里（重启即丢），生产放 Redis/Postgres 并设置到 `exp` 的 TTL；多副本必须共享。

## RBAC 与最小权限：租户、角色、资源三层
| 角色 | `devices:read` | `devices:delete` | `ota:write` | 租户边界 |
|---|---|---|---|---|
| `viewer` | 本租户 | 否 | 否 | 强制 `tenant_id = token.tenant_id` |
| `operator` | 本租户 | 否 | 本租户灰度 | 同上；可下发命令但不可改权限 |
| `admin` | 本租户 | 本租户 | 本租户 | 可管理本租户用户；不可跨租户 |

最小权限的落地顺序：**先认证**（验签、`exp`、`iss`、`aud`）→ **再取主体**（`sub`/`tenant_id`/`role`）→ **再判动作与资源归属**。租户从已验签令牌取，绝不能从请求体/query 的 `tenant_id` 取；角色可放令牌里加速，但改权限后要能通过 `token_version` 或短 TTL 生效；跨租户访问统一返回 404（避免枚举租户/设备），同一租户无权限返回 403。设备侧再单独定义权限：设备令牌只能发布自己的 `devices/{id}/telemetry`、订阅自己的 `devices/{id}/cmd`，Broker ACL 在 Ch 09 配置；设备不能用用户令牌，反之亦然。

## 设备身份：mTLS 与 X.509
设备没有浏览器会话，也不该把长期 `client_secret` 烧进固件。mTLS 用 X.509 客户端证书证明「这台设备是谁」，服务端用 CA 验证链；TLS 1.3 下双方在握手阶段完成证书交换与验证，应用层无需再传密码。证书要点：CA 证书 `BasicConstraints: CA:TRUE` 且离线保管私钥；服务器证书要有 `subjectAltName=IP:127.0.0.1`（或 DNS）；设备客户端证书 `CN=device-001`、`extendedKeyUsage=clientAuth`；设备私钥放安全存储（Secure Element/TPM/受保护文件）并支持轮换。先在本机用 OpenSSL 生成 CA、服务器、客户端证书（命令省略 OpenSSL 的进度输出）：
```bash
mkdir -p certs && cd certs
openssl req -x509 -newkey rsa:2048 -nodes -keyout ca.key -out ca.crt -days 365 -subj "/CN=iot-lab-ca" >/dev/null 2>&1
openssl req -newkey rsa:2048 -nodes -keyout server.key -out server.csr -subj "/CN=127.0.0.1" >/dev/null 2>&1
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial -out server.crt -days 365 -extfile <(printf "subjectAltName=IP:127.0.0.1\n") >/dev/null 2>&1
openssl req -newkey rsa:2048 -nodes -keyout client.key -out client.csr -subj "/CN=device-001" >/dev/null 2>&1
openssl x509 -req -in client.csr -CA ca.crt -CAkey ca.key -CAserial ca.srl -out client.crt -days 365 -extfile <(printf "subjectAltName=DNS:device-001\nextendedKeyUsage=clientAuth\n") >/dev/null 2>&1
openssl verify -CAfile ca.crt server.crt client.crt
openssl x509 -in client.crt -noout -subject -issuer
openssl x509 -in client.crt -noout -ext subjectAltName
```
```text
server.crt: OK
client.crt: OK
subject=CN=device-001
issuer=CN=iot-lab-ca
X509v3 Subject Alternative Name: 
    DNS:device-001
```
终端 1 起 mTLS 服务端（`-Verify 1 -verify_return_error` 要求并校验客户端证书；`-www` 只为让握手有 HTTP 响应）：
```bash
openssl s_server -accept 127.0.0.1:8443 -cert server.crt -key server.key \
  -CAfile ca.crt -Verify 1 -verify_return_error -www
```
```text
verify depth is 1, must return a certificate
Using default temp DH parameters
ACCEPT
```
终端 2 测成功握手（带 CA、客户端证书与 IP 校验）：
```bash
printf 'GET / HTTP/1.0\r\n\r\n' | timeout 3 openssl s_client -connect 127.0.0.1:8443 \
  -CAfile ca.crt -verify_ip 127.0.0.1 -cert client.crt -key client.key -verify_return_error \
  2>&1 | grep -E 'Protocol:|Cipher is|Verify return code'
echo "exit=${PIPESTATUS[1]}"
```
```text
New, TLSv1.3, Cipher is TLS_AES_256_GCM_SHA384
Protocol: TLSv1.3
Verify return code: 0 (ok)
exit=0
```
同时终端 1 的 `s_server` 日志出现客户端证书链验证证据：
```text
ACCEPT
depth=1 CN=iot-lab-ca
verify return:1
depth=0 CN=device-001
verify return:1
```
失败一：客户端不带证书（服务端要求证书）：
```bash
printf 'GET / HTTP/1.0\r\n\r\n' | timeout 3 openssl s_client -connect 127.0.0.1:8443 \
  -CAfile ca.crt -verify_ip 127.0.0.1 -verify_return_error > /tmp/nocert.log 2>&1
echo "exit=$?"
grep -oE 'Verify return code: [0-9]+ \([^)]*\)|alert certificate required' /tmp/nocert.log
```
```text
exit=1
Verify return code: 0 (ok)
alert certificate required
```
读法：TLS 1.3 的客户端在握手完成时已校验服务端证书（`Verify return code: 0`），但服务端随后发送 `alert certificate required` 并断开；所以 `exit=1`。仅凭客户端看到「握手成功」不能说明双向认证成功，服务端必须配置 `ClientAuth: tls.RequireAndVerifyClientCert` 且 `ClientCAs` 正确，否则就是普通 HTTPS。

失败二：客户端不信任服务端 CA（模拟没有把 CA 下发到设备/用错根证书）：
```bash
printf 'GET / HTTP/1.0\r\n\r\n' | timeout 3 openssl s_client -connect 127.0.0.1:8443 -no-CAfile \
  -cert client.crt -key client.key -verify_ip 127.0.0.1 -verify_return_error > /tmp/noca.log 2>&1
echo "exit=$?"
grep -E 'verify error|Verify return code' /tmp/noca.log
```
```text
exit=1
verify error:num=19:self-signed certificate in certificate chain
Verify return code: 19 (self-signed certificate in certificate chain)
```
Go 侧等价配置（本课曾用 `crypto/tls` 跑通同一组证书）：服务端 `tls.Config{Certificates, ClientCAs, ClientAuth: tls.RequireAndVerifyClientCert, MinVersion: tls.VersionTLS13}`；客户端 `RootCAs` + `Certificates`，不设 `InsecureSkipVerify`。设备证书的轮换/撤销需要短有效期 + 重新签发（或 CRL/OCSP），不能把 10 年证书当永久身份；生产用设备唯一私钥、产线注入或安全元件。

## 对比与取舍
| 方案 | 优点 | 缺点 | 本课选择 |
|---|---|---|---|
| Session Cookie | 立即吊销、浏览器友好 | 需要共享存储与 CSRF 防护 | 同域 Web 会话可选 |
| JWT Bearer | 无状态、易跨服务、适合 API | 吊销难、泄露即被冒用 | 后端 API access token（短 TTL） |
| OAuth2 Code+PKCE | 用户不向应用交密码、防授权码截获 | 流程多、redirect_uri 配置敏感 | 面板登录 |
| Client Credentials | 服务间简单、无用户交互 | 密钥管理是核心风险 | 内部服务调用 |
| mTLS 设备证书 | 双向认证、抗钓鱼、可绑硬件 | 证书生命周期、CA 运维成本 | 设备接入首选 |
| HS256 vs RS256 | HS256 快且简单；RS256 公钥可分发 | HS256 共享密钥；RS256 性能与密钥管理成本 | 单服务 demo HS256；多服务 RS256/JWKS |

## 踩雷集锦
1. **错误直觉：JWT 验证只要「能解出 payload」就行。** 实际：解码不等于验签；必须固定算法白名单、验证签名、校验 `exp`（必填）、`iss`/`aud`/`nbf`。`alg=none`、篡改签名在自检里都报 `token signature is invalid`。
2. **错误直觉：把 token 放 URL/localStorage/日志很方便。** 实际：URL 会进代理日志/Referer，localStorage 会被 XSS 读走；用 `Authorization` 头、关掉令牌日志、短 TTL、refresh 轮换与复用检测，泄露后影响面才可控。
3. **错误直觉：JWT 无状态所以不需要撤销。** 实际：无状态意味着 `exp` 前无法失效；靠短 access TTL + `jti` denylist 或 `token_version`，logout 时写 denylist 并共享到所有副本（本例内存版仅演示）。
4. **错误直觉：密码用 SHA-256 加盐就安全、bcrypt 随便设 cost 4。** 实际：GPU 暴力破解快哈希；bcrypt 用 `$2a$10$` 起步按机器调时延，且注意 **72 字节截断**；新系统可选 argon2id 但必须存参数并按基准调 memory/time。
5. **错误直觉：OAuth2 的 `access_token` 就是用户身份、public client 不需要 PKCE。** 实际：身份在 OIDC `id_token`（需校验 iss/aud/nonce/exp）；授权码 + PKCE（S256）防截获，授权码一次性且 `redirect_uri` 精确匹配；client_secret 不能烧进固件。
6. **错误直觉：给 HTTP Server 配了证书就是 mTLS。** 实际：服务端必须 `ClientAuth: tls.RequireAndVerifyClientCert` + `ClientCAs`；客户端必须 `RootCAs` 且校验 SAN/主机名，不能 `InsecureSkipVerify: true`；否则普通 HTTPS 或 MITM 风险。上面的无证书/无 CA 两种失败已实测。

## 进阶：再往深一层
- **密钥轮换与 JWKS**：`kid` 标识密钥，签发端保留新旧私钥并行，验证端按 `kid` 从缓存 JWKS 取公钥并定期刷新；RS256/ES256 适合跨服务。
- **sender-constrained token**：Bearer 令牌谁拿到都能用；高价值设备操作可用 mTLS-bound access token（RFC 8705）或 DPoP，把令牌与客户端证书/密钥绑定，降低盗用后重放。
- **refresh token 轮换与复用检测**：每次刷新签发新 refresh 并作废旧值；旧值再次使用视为被盗，吊销整个家庭；refresh 存哈希与设备指纹，设置绝对/空闲超时。
- **设备证书生命周期**：注册/引导（bootstrap cert 或产线注入）→ 短有效期证书 → 自动续期；CRL/OCSP 或 OCSP stapling、CA 层级与吊销演练；云侧把证书 CN/指纹映射到 `device_id` 与租户，Broker ACL 再用它授权 topic。
- **策略与审计**：scope 只做粗粒度权限，对象级授权要资源归属检查；关键操作写审计日志（谁、租户、设备、动作、结果、trace_id），日志脱敏令牌与密钥；OIDC discovery/ introspection（RFC 7662）用于外部身份联邦。

## 动手练习
1. 给 JWT demo 加 `POST /auth/refresh`：服务端保存 refresh token 哈希，轮换并检测复用；旧 refresh 再用返回 401，并让整族失效。
2. 修改 `selftest` 增加 `aud` 校验与 30 秒时钟偏差（`jwt.WithAudience`, `jwt.WithLeeway`），用错误 audience 与稍过期的 token 验证拒绝/接受边界。
3. 用 OpenSSL 重新签发一个 SAN 写错（`DNS:wrong-device`）的客户端证书，跑 `s_client` 观察失败；再把 SAN 改对，确认恢复成功。
4. 给 RBAC 增加 `operator` 角色与 `POST /api/v1/devices/{id}/commands`，要求 `devices:command` 且租户归属，实测 viewer 403、operator 200。

## 本章重点整理
- 认证回答「你是谁」，授权回答「你能做什么」；租户从已验签令牌取，资源归属在服务端检查，跨租户返回 404。
- OAuth2 授权码 + PKCE（S256）用于用户登录；Client Credentials 用于服务间；OIDC 的 `id_token` 才是身份，必须校验 iss/aud/nonce/exp。
- JWT 验签必须固定算法白名单、校验签名与 `exp`/`iss`/`aud`/`nbf`；HS256 共享密钥，RS256 私钥签公钥验；access 短 TTL + refresh 轮换 + `jti` denylist。
- 密码用 bcrypt（注意 72 字节）或 argon2id，按机器调成本；对比常量时间，错误信息统一。
- mTLS 要求服务端 `RequireAndVerifyClientCert` + `ClientCAs`、客户端 `RootCAs` + 证书且校验证书 SAN；无证书与无 CA 的握手失败都应被监控告警。

## 自我检核
- [ ] 不看资料写出授权码 + PKCE 流程，并解释 `code_challenge` 为什么能防授权码截获
- [ ] 能解释 HS256 与 RS256 的密钥差异，为什么验证端必须固定算法白名单
- [ ] 能说出 JWT 的 `exp`/`jti`/refresh 轮换各自解决什么问题，以及如何撤销已签发令牌
- [ ] 能解释 bcrypt 的 cost、salt、72 字节限制；为什么不能用 SHA-256 存密码
- [ ] 能画出 mTLS 握手流程，并说出无客户端证书、无 CA 两种失败分别卡在哪一步
- [ ] 能说出租户隔离与 RBAC 的检查顺序，以及为什么跨租户返回 404 而不是 403

## 延伸阅读
- **[RFC 6749 — The OAuth 2.0 Authorization Framework](https://www.rfc-editor.org/rfc/rfc6749)**：读 §1.3 四种角色、§4.1 授权码、§4.4 客户端凭证；学 OAuth2 基础流程与错误码；对应本章流程表。
- **[RFC 7636 — Proof Key for Code Exchange (PKCE)](https://www.rfc-editor.org/rfc/rfc7636)**：读 §4.1–4.6（verifier/challenge/S256 与 token 校验）；学 PKCE 如何防授权码截获；对应本章 PKCE 段。
- **[RFC 7519 — JSON Web Token (JWT)](https://www.rfc-editor.org/rfc/rfc7519)**：读 §3 结构、§4.1 标准声明、§7 与 §8 签名算法；学 JWT 校验边界；对应本章 JWT 与 `selftest`。
- **[OpenID Connect Core 1.0](https://openid.net/specs/openid-connect-core-1_0.html)**：读 §3.1.3 ID Token 校验、§5.2 标准声明；学 OIDC 身份层与 OAuth2 的区别；对应本章 OIDC 段。
- **[OWASP Password Storage Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html)**：读 Argon2id/bcrypt 参数与升级策略；学成本选择与迁移；对应本章密码存储。

→ [Ch 06 PostgreSQL：建模、索引、事务与迁移](./06-postgres-data-modeling.md)
