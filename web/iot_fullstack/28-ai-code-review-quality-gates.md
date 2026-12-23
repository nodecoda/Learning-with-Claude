# Ch 28 — AI 代码审查与质量闸：diff 审查、静态分析与测试缺口

> **目标**：把 AI 代码审查放进「人审 + 静态分析 + 测试 + CI 闸门」的证据链里：能对一个小 PR 做 diff 级审查，复现并修复并发写、忽略错误、SQL 注入三类缺陷，估算测试缺口，并设计阻断与告警分级的质量闸。

> **环境**：Ubuntu 26.04 x86_64，Go 1.26.8，`go vet`（随工具链），staticcheck 2026.1 (v0.7.0)，golangci-lint 2.16.0，PostgreSQL 18.7。本机 PATH 原本没有 staticcheck / golangci-lint，实测前装到 `.scratch/iot_fullstack/agent-b5/bin/`；除标 `guided` 的 AI 评论外，命令与输出均为 2026-12-23 本机实测。实验目录 `.scratch/iot_fullstack/agent-b5/ch28/`，表名 `ch28_*`，已清理。

## 为什么需要这个？

代码审查在 AI 出现之前就有老问题：**人只能看有限的行数和注意力**。一个 800 行的 PR，审查者先被格式、命名和无关 diff 消耗，再对并发、边界、错误路径草草扫过。AI 把「生成一个看似合理的 PR」的成本降到接近零，如果审查方式还是逐行读，结果只会是更多 LGTM 和更多漏网缺陷。

AI 代码审查真正能补的是**覆盖率**：它可以不厌烦地按清单扫每处 diff、提醒漏掉的 `err`、指出缺失测试。它补不了**事实**：这段代码运行时会不会并发写 map、这条 SQL 在真实数据上是否可注入、这个状态机在重试下是否幂等。这些必须靠编译器、静态分析、race detector、测试和真实执行来判定。

所以本章的立场不是「让 AI 审代码」，而是：

1. 用**确定性工具**先做低成本的机械检查（语法、已知坏模式、竞态、覆盖率）；
2. 用**AI 审查**做语义层的候选发现和测试缺口提示；
3. 用**人审**做决策：区分 must-fix / nit / question，决定是否合并；
4. 用 **CI 质量闸**固化「可执行证明」，而不是把模型输出当验收结论。

## 先建立直觉

把一次 PR 想成一条证据流水线：每一步都在缩小「有缺陷却合并」的概率，但没有哪一步能单独保证正确。

```
 developer diff
      │
      ▼
 ┌─────────────────────┐  秒级，确定性，低误报
 │ 机械闸：gofmt/vet   │  printf 错、锁拷贝、未使用变量…
 │ staticcheck/lint    │  errcheck、已知坏模式
 └──────────┬──────────┘
            ▼
 ┌─────────────────────┐  分钟级，需要测试真的覆盖到
 │ 行为闸：go test     │  race、错误路径、SQL 注入、幂等
 │ -race / coverage    │  用失败测试证明「它真的会坏」
 └──────────┬──────────┘
            ▼
 ┌─────────────────────┐  非确定性，适合找候选，不适合当裁决
 │ AI 审查：diff + 规格│  语义、边界、测试缺口、可读性
 │ 输出分级与证据      │  每条意见给 file:line 与理由
 └──────────┬──────────┘
            ▼
 ┌─────────────────────┐
 │ 人审 + CI 闸门      │  合并决定；阻断 vs 告警分级
 └─────────────────────┘
```

关键直觉只有一句：**AI 说「这里可能有问题」是线索；工具或测试跑失败才是证据。** 反向也成立：工具全绿不代表没问题，只代表它检查过的那部分没问题。

## 核心概念：审查清单与角色边界

### 七维审查清单

审查最怕「凭感觉看」。给 AI 和人同一张清单，才能比较输出质量，也才能避免只盯格式。

| 维度 | 重点看什么 | IoT 场景例子 |
|---|---|---|
| 正确性 | 是否符合规格、返回值与错误语义、状态机转移 | 设备从 `updating` 被 `disconnect` 直接打回 `offline` |
| 边界 | 空输入、最大长度、0/1 条记录、时间窗口边界 | 空租户名、`seq` 溢出、分页 `limit=0` |
| 并发 | 共享 map/slice、锁粒度、goroutine 泄漏、顺序假设 | 多个 HTTP handler 同时写设备状态 cache |
| 安全 | 认证授权、租户隔离、SQL 拼接、密钥与日志泄露 | `tenant` 拼进 SQL；日志打印 token |
| 可观测 | 关键路径有日志/指标/trace_id，错误可归因 | MQTT 消费失败只返回 500，没有 device_id |
| 性能 | N+1 查询、无界队列、锁内做 IO、热路径分配 | 每条遥测单独 `INSERT` 且每条都开事务 |
| 契约 | API/OpenAPI、MQTT topic/payload、DB migration 兼容 | 改字段名不升版本，旧设备解析失败 |

审查不要平均用力：**正确性、并发、安全、契约**出问题通常是线上事故；命名和注释是 nit。让 AI 输出时带维度与严重级别，人审才有可操作性。

### AI 审查补充人审，而不是替代人审

| 能力 | AI 审查更擅长 | 人审更擅长 |
|---|---|---|
| 覆盖面 | 每处 diff 按清单扫一遍，不疲劳 | 跨文件、跨系统理解与取舍 |
| 模式识别 | 常见坏味道、漏错误处理、缺测试 | 业务规则、租户/权限边界、历史包袱 |
| 运行事实 | 只能推断，不能证明 | 能要求作者补测试、复现、给压测数据 |
| 责任 | 不承担合并后果 | 对发布结果负责 |
| 不确定性 | 可能自信地编造不存在的调用 | 能问「这个假设从哪来」 |

AI 审查输出必须至少包含：**位置（file:line）、严重级别、依据（规范/调用链/测试缺口）、建议动作**。没有依据的「这里可能有问题」应当降级为 question，而不是 must-fix。

### diff 级审查工作流

1. **小 PR**：一个 PR 只做一件事。diff 越大，AI 和人越容易漏掉跨文件约束。
2. **给上下文**：不要只丢 diff。把相关接口、调用方、规格/Issue、已有测试一起给，否则 AI 会按「一般 Go 代码」猜意图。
3. **先跑机械闸**：`gofmt`、`go vet`、`staticcheck`、`golangci-lint` 先清格式与已知模式，避免噪声淹没语义问题。
4. **让测试说话**：对每个被指出的缺陷，先写能失败的测试（或用 `go test -race` 复现），再改代码。
5. **分级输出**：`must-fix`（错误结果/数据损坏/安全漏洞/竞态/破坏契约）、`should-fix`（可观测性、错误处理、明显性能风险）、`nit`（命名/注释/风格）、`question`（需作者确认意图）。
6. **二次审查**：修复后重跑工具与测试；AI 只审增量 diff，不重复已解决的问题。

## 缺陷样本：先让工具和测试跑起来

下面是最小 Go 包，故意放入三类典型缺陷：并发写 map、忽略 JSON 解码错误、SQL 字符串拼接。原始代码在 `.scratch/.../ch28/`：

```go
// cache.go（缺陷版）
type DeviceCache struct{ values map[string]string }
func NewDeviceCache() *DeviceCache { return &DeviceCache{values: make(map[string]string)} }
func (c *DeviceCache) Set(id, status string) { c.values[id] = status }
func (c *DeviceCache) Get(id string) string  { return c.values[id] }
```

```go
// command.go（缺陷版）
func ParseCommand(r io.Reader) (Command, error) {
	var cmd Command
	json.NewDecoder(r).Decode(&cmd) // 忽略了错误
	return cmd, nil
}
func WrapParseError(deviceID string, err error) error {
	return fmt.Errorf("device %d: %w", deviceID, err) // %d 配 string
}
```

```go
// store.go（缺陷版）
func FindByTenant(db *sql.DB, tenant string) (*sql.Rows, error) {
	query := "SELECT id, name FROM ch28_devices WHERE tenant = '" + tenant + "'"
	return db.Query(query)
}
```

### 第一轮：静态工具看到了什么

在 `ch28/` 下依次跑 `go vet ./...`、`../bin/staticcheck ./...`、`../bin/golangci-lint run ./...`。实测输出（合并节选）：

```text
# go vet
command.go:22:28: fmt.Errorf format %d has arg deviceID of wrong type string
# staticcheck
command.go:22:20: Printf format %d has arg #1 of wrong type string (SA5009)
# golangci-lint（默认 linter 集）
command.go:17:27: Error return value of `(*encoding/json.Decoder).Decode` is not checked (errcheck)
store_test.go:20:16: Error return value of `db.Close` is not checked (errcheck)
command.go:22:28: printf: fmt.Errorf format %d has arg deviceID of wrong type string (govet)
5 issues: errcheck 4, govet 1
```

注意两个事实：

- `go vet` 抓到 printf 类型错，但没报忽略的 `Decode`，也没报 SQL 拼接；
- `golangci-lint` 的 errcheck 抓到未检查错误（包括测试里的 `Close`），但前提是启用了对应 linter；本机单独开 `gosec`（`--enable-only=gosec`）后，对「先拼到变量再 `db.Query(query)`」和「内联拼接」两种写法都输出 `0 issues`（实测），不能把安全希望全押在单一 lint 上。

`go test` 默认也会跑 `go vet` 子集，所以原始版本首次测试直接被 printf 错挡住：

```text
# example.com/ch28
# [example.com/ch28]
./command.go:22:28: fmt.Errorf format %d has arg deviceID of wrong type string
FAIL	example.com/ch28 [build failed]
```

这是好消息：**能在测试前拦下的问题，不应留到人审**。先把格式错改成 `%s`，再让 race detector 和集成测试找另外两类问题。

### 第二轮：race detector 与 SQL 注入测试

用 8 个 goroutine 并发读写同一个 `DeviceCache`：

```go
func TestDeviceCacheConcurrent(t *testing.T) {
	c := NewDeviceCache()
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for j := 0; j < 2000; j++ {
				id := fmt.Sprintf("dev-%d-%d", worker, j%16)
				c.Set(id, "online")
				_ = c.Get(id)
			}
		}(i)
	}
	wg.Wait()
}
```

```bash
go test -race -run TestDeviceCacheConcurrent -count=1 .
```

真实输出（节选，重复栈帧与绝对路径已省略）：

```text
WARNING: DATA RACE
Write at 0x00c0000c5320 by goroutine 14:
  runtime.mapassign_faststr()
  example.com/ch28.(*DeviceCache).Set()
      .../ch28/cache.go:13 +0x207
Previous write at 0x00c0000c5320 by goroutine 17:
  runtime.mapassign_faststr()
  example.com/ch28.(*DeviceCache).Set()
      .../ch28/cache.go:13 +0x207
==================
fatal error: concurrent map writes
FAIL	example.com/ch28	0.019s
```

再跑连接 PostgreSQL 18.7 的注入测试：建 `ch28_devices`，插入 `acme`、`globex` 两行，把 `acme' OR '1'='1` 当租户传入，期望 0 行：

```text
=== RUN   TestFindByTenantInjection
    store_test.go:43: SQL injection: want 0 rows for tenant "acme' OR '1'='1", got 2
--- FAIL: TestFindByTenantInjection (0.01s)
FAIL	example.com/ch28	0.017s
```

两个失败都不是风格问题：一个会在并发流量下让进程崩溃，一个会让任意租户读走别的租户数据。都属于 must-fix。

## 修复 diff 与回归测试

修复保持最小：cache 加 `sync.RWMutex`，解析错误向上返回并校验必填字段，SQL 改参数化查询。

```diff
--- a/cache.go
+++ b/cache.go
 type DeviceCache struct {
+	mu     sync.RWMutex
 	values map[string]string
 }
 func (c *DeviceCache) Set(id, status string) {
+	c.mu.Lock()
+	defer c.mu.Unlock()
 	c.values[id] = status
 }
 func (c *DeviceCache) Get(id string) string {
+	c.mu.RLock()
+	defer c.mu.RUnlock()
 	return c.values[id]
 }
```

```diff
--- a/command.go
+++ b/command.go
 func ParseCommand(r io.Reader) (Command, error) {
 	var cmd Command
-	json.NewDecoder(r).Decode(&cmd)
+	if err := json.NewDecoder(r).Decode(&cmd); err != nil {
+		return Command{}, fmt.Errorf("decode command: %w", err)
+	}
+	if cmd.DeviceID == "" || cmd.Action == "" {
+		return Command{}, fmt.Errorf("%w: device_id and action are required", ErrBadCommand)
+	}
 	return cmd, nil
 }
 func WrapParseError(deviceID string, err error) error {
-	return fmt.Errorf("device %d: %w", deviceID, err)
+	return fmt.Errorf("device %s: %w", deviceID, err)
 }
```

```diff
--- a/store.go
+++ b/store.go
 func FindByTenant(db *sql.DB, tenant string) (*sql.Rows, error) {
-	query := "SELECT id, name FROM ch28_devices WHERE tenant = '" + tenant + "'"
-	return db.Query(query)
+	const query = "SELECT id, name FROM ch28_devices WHERE tenant = $1"
+	return db.Query(query, tenant)
 }
```

测试跟着补，而不是只改实现。表驱动测试覆盖正常 JSON、截断 JSON、缺字段三条路径，再加 `errors.Is(err, ErrBadCommand)` 确保错误可分类；注入测试保留为回归，并加正常租户查询，防止「修成永远返回 0 行」：

```go
tests := []struct {
	name    string
	body    string
	wantErr bool
}{
	{"valid", `{"device_id":"d1","action":"reboot"}`, false},
	{"malformed json", `{"device_id":`, true},
	{"missing action", `{"device_id":"d1"}`, true},
}
```

修复后完整跑一遍（含 PostgreSQL 集成测试、race 和覆盖率）：

```text
$ TEST_DATABASE_URL=postgres://iot:iot@127.0.0.1:5432/iotlab go test -race -count=1 -cover ./...
ok  	example.com/ch28	1.144s	coverage: 93.8% of statements
```

`go tool cover -func=cover.out` 里有一条很值得看：

```text
example.com/ch28/command.go:29:	WrapParseError	0.0%
total:				(statements)	93.8%
```

总覆盖率 93.8% 看起来不错，但 `WrapParseError` 覆盖率是 0%。这说明：**覆盖率是线索，不是质量结论**。它能告诉你「哪里根本没执行过」，不能告诉你「执行过的分支断言是否正确」。

## 底层机制：静态分析与 race detector 各自在查什么

- **`go vet` / staticcheck**：解析源码得到 AST 和类型信息，再跑一组 analyzer。printf 检查把格式串与参数类型匹配（`%d` 配 `string` 被 SA5009 抓到）；`copylocks` 检查值拷贝带锁结构体；`unreachable` 检查不可达代码。它们查**局部、可判定的模式**，不执行程序。
- **`golangci-lint`**：调度 govet、staticcheck、errcheck、unused、ineffassign 等 linter 并汇总格式。errcheck 从 AST 找「返回 error 的调用结果被丢弃」，但不理解业务上是否真的需要处理。
- **race detector**：编译时插桩，运行时记录内存访问和同步事件，用 happens-before 判断两个 goroutine 是否无同步地访问同一地址且至少一个写。Go 的 race detector 基于 ThreadSanitizer 运行时思想；它有开销，且**只报告实际执行到的竞态**——测试没有并发路径时它什么也看不到。
- **SQL 注入这类数据流问题**：需要追踪「不可信输入 → 字符串拼接 → SQL 执行」的污点传播；静态规则难覆盖变量中转、helper 封装、ORM 等写法，所以本机 gosec 没报不等于安全。**参数化查询 + 注入测试**才是可执行证明。
- **覆盖率的边界**：`go test -cover` 默认统计语句覆盖率；`-race` 时默认切到 `atomic`（见 `go help testflag`）。语句覆盖高只说明大部分语句跑过，不代表错误分支、并发交错、边界值都被验证。

## 进一步用法：migration lint 与 CI 质量闸

### SQL migration lint：把不可回滚的变更提前拦住

Ch 06 讲过 expand/contract。migration 文件也需要 lint，因为很多危险点是「语法正确但上线会锁表/全表改数据」。最小 Python 规则检查器（`ch28/sql_lint.py` 节选）：

```python
RULES = [
    ("ERROR", re.compile(r"ADD\s+COLUMN\b.*\bNOT\s+NULL\b(?!.*\bDEFAULT\b)", re.I),
     "NOT NULL without DEFAULT: 非空表会失败；先加 DEFAULT 或分两步 expand/contract"),
    ("WARN", re.compile(r"CREATE\s+(?:UNIQUE\s+)?INDEX\b(?!\s+CONCURRENTLY)", re.I),
     "CREATE INDEX without CONCURRENTLY: 会阻塞写入"),
    ("ERROR", re.compile(r"\b(UPDATE|DELETE)\b(?!.*\bWHERE\b)", re.I),
     "UPDATE/DELETE without WHERE: 可能改全表"),
]
```

拿一个危险 migration 实测（输出节选）：

```sql
ALTER TABLE ch28_devices ADD COLUMN firmware_version TEXT NOT NULL;
CREATE INDEX idx_ch28_devices_tenant ON ch28_devices (tenant);
UPDATE ch28_devices SET firmware_version = 'unknown';
```

```text
migrations/001_add_firmware.sql:1: ERROR: NOT NULL without DEFAULT: ...
migrations/001_add_firmware.sql:2: WARN: CREATE INDEX without CONCURRENTLY: 会阻塞写入
migrations/001_add_firmware.sql:3: ERROR: UPDATE/DELETE without WHERE: 可能改全表
```

安全版本给第 1 行加 `DEFAULT 'unknown'`、索引用 `CREATE INDEX CONCURRENTLY`、`UPDATE` 加 `WHERE firmware_version IS NULL`，lint 返回 `exit=0`。把它在真实 PostgreSQL 18.7 上执行也成功，查到该列 `is_nullable=NO`、`column_default='unknown'::text`。

这里踩到一个真实的 **lint 误报**：最初规则只匹配 `NOT NULL`，把 `NOT NULL DEFAULT 'unknown'` 也报错；加上 `DEFAULT` 负向前瞻后才正确。**规则本身也要有正反例测试**，否则质量闸会制造噪声。

### CI 质量闸：阻断、告警与增量

| 阶段 | 检查 | 级别 | 说明 |
|---|---|---|---|
| pre-commit | `gofmt -l`、`go vet` | 阻断（本地） | 秒级，不增加审查负担 |
| PR 快速闸 | `staticcheck`、`golangci-lint --new-from-rev=origin/main` | 阻断（只查新增） | 只对 diff 引入的问题负责，避免历史债淹没 PR |
| PR 行为闸 | `go test -race ./...`、迁移 lint、注入测试 | 阻断 | 用测试证明 race/错误路径/安全回归 |
| 覆盖率 | 新增行覆盖率 / 全量趋势 | 告警或按团队阈值阻断 | 必须先有 baseline |
| 安全 | 依赖漏洞扫描、secret scan | 高危阻断，低危告警 | 明文密钥和高危漏洞不能进主干 |
| 周期任务 | 长时 fuzz、soak、变异测试 | 告警 | 成本高，放 nightly / 周任务（Ch 29–30） |

落地原则：

- **阻断 vs 告警**：必须可复现、可修复、与正确性/安全直接相关的才阻断；主观风格和实验性规则先告警观察误报率。
- **增量检查**：老仓库常有几千条历史告警，全量阻断会逼人加 `//nolint` 或绕过 CI；用 `--new-from-rev` 只审新增，另设 burn-down 任务清旧账。
- **缓存**：缓存 Go module、build cache、golangci-lint 缓存，key 包含 `go.sum` 与工具版本；不要缓存「测试结果」本身，那会掩盖环境变化。
- **可诊断**：输出带 file:line、规则名、修复建议；CI 日志保留完整测试输出，方便本地复现。

### AI 审查提示词模板与误报抑制（guided）

下面是给外部模型的提示词模板。**本机没有调用外部模型，效果与评论均为 `guided`。**

```text
你是 Go 服务端代码审查者。只审查下面 diff 及给出的上下文，不评价未改动的代码。
输入：变更目标/Issue、相关接口与调用方、本次 diff、已有测试。
清单：正确性、边界、并发、安全、可观测、性能、契约。
输出：按 must-fix / should-fix / nit / question 分组；每条格式为
file:line | 级别 | 问题 | 证据（引用行或测试缺口）| 建议修复 | 应补测试。
要求：不重复静态分析已报问题；不确定标 question；指出共享对象与调用路径；
无法证明缺陷时不得标 must-fix。
```

误报抑制靠流程而不是祈祷：

- **要求证据**：每条 must-fix 必须对应代码行、调用路径或缺失测试；否则降为 question。
- **去重**：先跑 linter 形成已知集合，AI 再报同一问题不重复计入。
- **稳定性**：同一 diff 跑两次，结论不一致的条目单列为 question，不直接阻断。
- **人审裁决**：维护者记录接受/拒绝理由，作为后续 prompt 与规则校准数据。
- **评测集**：用历史真实 bug 做离线评测，统计召回率与误报率，而不是看一次评论「像不像专家」。

## 测试缺口识别：变更 → 风险 → 应加测试

| 变更类型 | 典型风险 | 应加的测试 | 工具/阈值 |
|---|---|---|---|
| 新增共享 map/cache | 并发读写、竞态崩溃 | 多 goroutine 并发读写测试 | `go test -race` 阻断 |
| 新增输入解析 | 截断 JSON、空字段、类型错、超长 | 表驱动错误路径 + fuzz | `go test -fuzz`（Ch 29） |
| 拼接 SQL/动态查询 | 注入、跨租户读取 | 注入 payload 返回 0 行 + 正常租户返回预期行 | 集成测试阻断 |
| 消费/重试逻辑 | 重复消息、乱序、幂等失败 | 同一消息投递两次、乱序、崩溃重放 | 幂等测试（Ch 19/30） |
| 状态机/OTA | 非法转移、卡死 | 合法/非法事件序列 + 模型对照 | 模型驱动测试（Ch 29） |
| DB migration | 锁表、全表更新、旧版本不兼容 | migration lint + 事务内试跑 + expand/contract | 阻断 ERROR / 告警 WARN |
| 新增 API 字段 | 契约破坏、旧客户端失败 | OpenAPI 校验、兼容性测试 | Ch 04 契约闸 |
| 错误处理分支 | 只测 happy path | 每个 `if err != nil` 至少一条错误注入测试 | 错误分支覆盖率 |

识别测试缺口时问三个问题：**这条新逻辑有哪些输入等价类？哪些错误路径没有测试触发？并发/重试下哪些交错没覆盖？** 回答不出，就别用「覆盖率 90%」安慰自己。

## 对比与取舍

| 手段 | 能发现什么 | 发现不了什么 | 成本 | 适合放在 |
|---|---|---|---|---|
| 人审 | 业务意图、跨系统契约、取舍 | 大规模机械检查、竞态 | 高（注意力稀缺） | 合并前决策 |
| AI 审查 | 语义候选、漏测试、可读性 | 运行事实、未知未知 | 中（需去重与校准） | PR 辅助 |
| go vet / staticcheck | 局部模式、类型/格式错 | 数据流、运行时竞态、业务错误 | 低 | pre-commit / 快速闸 |
| golangci-lint | 多 linter 汇总、增量检查 | 规则未覆盖的语义问题 | 低–中 | PR 阻断 |
| race detector | 实际执行到的数据竞态 | 没执行到的路径 | 中–高（运行开销） | PR 测试 / nightly |
| 单元/集成测试 | 规格行为、错误路径、安全回归 | 未想到的输入组合 | 中 | PR 阻断 |
| 覆盖率门禁 | 未执行代码 | 断言质量、边界正确性 | 低 | 趋势告警 |
| mutation testing | 测试是否真能抓住错误 | 规格本身是否错 | 高 | nightly（可选） |

## 踩雷集锦

1. **错误直觉：AI 评论说 LGTM，就可以合了。**
   实际：模型没运行代码，也没有生产上下文；它可能漏掉竞态、SQL 注入和非法状态转移。AI 评论是线索，合并依据仍是测试、工具和人的判断。
2. **错误直觉：审查就是看语法和风格。**
   实际：`gofmt` 能解决的格式问题不值得占审查注意力；真正致命的是语义缺陷——并发写、忽略错误、越权查询、重试不幂等。本章样本格式正确，但三类缺陷都能上线。
3. **错误直觉：开了静态分析就安全了。**
   实际：本机 golangci-lint 2.16.0 的 gosec 对 SQL 拼接两种写法都报 `0 issues`，`go vet` 也没报忽略的 Decode 错误。静态分析有明确盲区，必须用针对性测试补齐。
4. **错误直觉：覆盖率越高，测试越可靠。**
   实际：本章 93.8% 覆盖率下仍有 `WrapParseError` 0% 未测；即使 100% 语句覆盖，也可能只断言「不 panic」而没断言结果。应看新增代码的分支与错误路径，并检查断言质量。
5. **错误直觉：没有 baseline 就直接卡 80% 覆盖率。**
   实际：新仓库会被卡死，老仓库会因历史代码多而长期达标、掩盖新代码没测试。先建 baseline，用「新增行覆盖率 / 趋势」做增量门禁，再逐步提高。
6. **错误直觉：静态分析告警越多越好，全部阻断。**
   实际：噪声会让团队形成「狼来了」效应，最后习惯性忽略或加 `//nolint`。应按严重级别、误报率和是否新增分级，规则本身也要有正反例。

## 进阶：再往深一层

- **变异测试**：自动把 `>` 改 `>=`、删掉 `if err != nil`，看测试是否失败。存活变异多说明测试只覆盖语句没锁行为；适合 nightly，不建议每次 PR 全量跑。
- **差异审查**：对重构型 PR 用「行为是否等价」作主线，要求作者给等价性证据（对照测试、property test、旧新实现差分测试，见 Ch 29）。
- **安全审查前移**：把 secret scanning、依赖漏洞、SBOM 放进 CI；对租户隔离做专门测试（每个查询都带 tenant 条件，跨租户读取返回 0 行）。
- **AI 审查的离线评测**：收集 50–100 个历史缺陷 diff 组成评测集，统计召回/误报与人工处理时间。没有评测，就无法判断换模型或改 prompt 是变好还是变吵。
- **审查 SLA**：小 PR 24 小时内给首轮意见；超过一定行数要求拆分。AI 可以即时初筛，但人审响应时间仍要可度量。

## 动手练习

1. 在 `cache.go` 里故意去掉读锁（只留写锁），写包含 `Get` 和 `Set` 并发执行的测试，用 `go test -race` 复现；再补回读锁，确认 race 消失。
2. 给 `ParseCommand` 增加 `dec.DisallowUnknownFields()` 或大小限制，先写会失败的超长输入/未知字段测试，再改实现；比较改动前后覆盖率与错误路径覆盖。
3. 写一条 migration：给 `ch28_devices` 加 `NOT NULL` 列但不给 `DEFAULT`，先用 `sql_lint.py` 拦截，再在 PostgreSQL 上对空表/非空表各试一次，记录差异（先备份，不要在生产库做）。
4. 把本章 CI 表落成最小脚本：`gofmt -l`、`go vet`、`go test -race` 任一失败就非零退出；再加「新增行覆盖率」计算思路，说明如何避免无 baseline 的门禁。

## 本章重点整理

- AI 审查的定位是**补充人审**：扩大覆盖、提示候选，但不提供运行事实，也不承担合并责任。
- 审查按清单（正确性/边界/并发/安全/可观测/性能/契约）输出分级意见；must-fix 必须有 file:line 与证据。
- 静态分析查局部模式（printf、锁拷贝、未检查错误），race detector 查实际执行到的竞态，测试查行为与安全回归；三者盲区不同，不能互相替代。
- 测试缺口要从变更推导：共享状态→并发测试，输入解析→错误路径+fuzz，SQL→注入测试，状态机→模型测试，migration→lint+expand/contract。
- 覆盖率是线索不是结论；质量闸要区分阻断与告警，使用增量检查和缓存，并给 lint 规则本身写测试。
- 即使开了 gosec，SQL 拼接也可能漏报；参数化查询 + 注入回归测试才是硬保证。

## 自我检核

- [ ] 能说出 AI 审查、静态分析、race detector、单元测试各自能证明什么、不能证明什么
- [ ] 给定一个 diff，能列出至少 5 个审查维度和对应的 must-fix / nit 判定
- [ ] 能独立复现本章的并发 map 写、忽略 Decode 错误、SQL 注入三类缺陷，并写出失败测试
- [ ] 能解释为什么 `go vet` 抓不到 SQL 拼接，以及为什么 gosec 也不一定抓到
- [ ] 能设计一个带增量检查、缓存、阻断/告警分级的 CI 质量闸
- [ ] 能解释为什么「总覆盖率 93.8%」仍可能漏掉未测试函数，并知道如何设置 baseline

## 延伸阅读

- **[Go `go vet` 文档](https://pkg.go.dev/cmd/vet)**
  - **读哪里**：开头的检查列表与 `printf`、`copylocks`、`lostcancel` 说明；
  - **学什么**：哪些问题能在不执行程序时被机械发现，哪些必须靠测试；
  - **关联**：本章第一轮静态工具输出与 `go test` 默认跑 vet 的行为。
- **[Staticcheck checks](https://staticcheck.dev/docs/checks/)**
  - **读哪里**：`SA5009`（printf 格式）与 `SA` 系列中关于并发、错误处理、无用代码的条目；
  - **学什么**：每条检查的触发条件与误报/漏报边界；
  - **关联**：本章 staticcheck 报告 `SA5009`，以及「静态分析不是安全证明」的讨论。
- **[golangci-lint — Linters](https://golangci-lint.run/docs/linters/)**
  - **读哪里**：默认启用 linter 列表、`--new-from-rev` 增量参数、`gosec` 规则说明；
  - **学什么**：如何组合 linter、如何只检查新增代码、如何控制噪声；
  - **关联**：本章的 CI 增量闸门与 gosec 实测漏报。
- **[Go Race Detector](https://go.dev/doc/articles/race_detector)**
  - **读哪里**：「Data races are dangerous」「Using the race detector」「Options」；
  - **学什么**：happens-before 判定、运行开销、如何写并发测试触发竞态；
  - **关联**：本章 map 并发写的 `WARNING: DATA RACE` 与 `fatal error: concurrent map writes`。
- **[Google Engineering Practices — Code Review Developer Guide](https://google.github.io/eng-practices/review/reviewer/)**
  - **读哪里**：「The Standard of Code Review」「What to Look For In a Code Review」；
  - **学什么**：人审职责边界、小 PR 的价值、如何区分必须修复与建议；
  - **关联**：本章 diff 级审查、must-fix vs nit、AI 补充而非替代人审。

→ [Ch 29 AI 测试设计：属性测试、模型驱动测试、fuzz 与 oracle 设计](./29-ai-test-design.md)
