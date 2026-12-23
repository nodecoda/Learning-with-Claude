# Ch 29 — AI 测试设计：属性测试、模型驱动测试、fuzz 与 oracle 设计

> **目标**：能从规格而不是从实现出发设计测试：用等价类/边界/状态转移拆维度，写出 Go 属性测试、模型驱动测试与 fuzz target，理解 oracle（不变量、差分、蜕变关系）的构造与局限，并知道如何让 AI 帮忙列测试维度而不是替你决定正确答案。

> **环境**：Ubuntu 26.04 x86_64，Go 1.26.8，Python 3.14.4（仅对照阅读 Hypothesis 文档）。实验目录 `.scratch/iot_fullstack/agent-b5/ch29/`；属性测试、模型测试、fuzz 与蜕变测试的命令和输出均为 2026-12-23 本机实测。fuzz 结果来自某次运行，具体 execs 数字随机器负载变化，但 `testdata/fuzz/` 中保留的失败输入是确定的。

## 为什么需要这个？

示例测试只能验证你**想到的**输入。IoT 协议和设备状态机的麻烦在于：输入空间是组合的（字段缺失 × 分隔符 × 数值边界 × 非法枚举），状态空间是交错的（配网、上线、OTA、断线、失败、恢复），并发与重试还会把单次正确的操作变成重复或乱序。手写 `TestDecodeValid`、`TestDecodeEmpty` 这种用例，通常会漏掉「设备 ID 里带分号」「序列号溢出」「更新中收到断连」这类组合。

测试设计领域早就给出了系统的拆法：等价类划分、边界值分析、状态转移测试、组合覆盖。再往前一步是**自动生成输入 + 机械判定**：

- **属性测试（property-based testing）**：不写具体输入，而写「对所有合法输入都应成立的性质」，例如 `Decode(Encode(x)) == x`；
- **模型驱动测试（model-based testing）**：从规格写一个参考模型，随机生成事件序列，对比被测实现的状态与接受/拒绝行为；
- **fuzz**：以字节为输入，在覆盖率反馈下变异，专门找崩溃、越界、解析器边界；
- **oracle 设计**：决定「怎么判断结果对不对」。这是测试设计真正难的部分，也是 AI 最容易糊弄的部分。

AI 在测试上的正确用法，是让它帮你**穷举维度和候选关系**：有哪些等价类、边界值、状态转移、可能的蜕变关系、哪些错误路径没有测试？而不是让它直接生成一堆 `assert` 把当前实现输出抄下来。**测试的价值来自独立 oracle，不来自用例数量**。

## 先建立直觉

把一次测试拆成三段：生成器（输入）、被测系统（SUT）、判定器（oracle）。AI 可以帮你扩第一段和第三段的候选，但第三段必须由规格和独立推理支撑。

```
  规格 / 不变量                         被测系统 SUT
  (对哪些输入成立？)                    (Go 实现)
        │                                    │
        ▼                                    ▼
 ┌──────────────┐   输入 x    ┌────────────────────┐
 │ 生成器        │───────────▶│ Encode / Decode     │
 │ rand / fuzz  │            │ FSM / Aggregate     │
 │ corpus       │◀───────────│ 状态、返回值、错误   │
 └──────┬───────┘   输出 y    └─────────┬──────────┘
        │                               │
        └──────────────┬────────────────┘
                       ▼
              ┌─────────────────┐
              │ Oracle 判定      │  不变量？参考模型？ metamorphic？
              │ 独立于实现细节    │  差分？容差？守恒？
              └─────────────────┘
```

另一种直觉是 fuzz 的反馈回路：

```
 seed corpus ──▶ 变异器 ──▶ 执行 ──▶ 覆盖率反馈 ──▶ 保留「新覆盖」输入
                   ▲                                      │
                   └──────────── 下一轮变异 ◀─────────────┘
                              失败则写入 testdata/fuzz/
```

属性测试与 fuzz 的区别：属性测试的输入来自**结构化的随机生成器**，适合验证业务不变量；fuzz 的输入是**字节序列**，适合攻击解析器与边界。模型驱动测试则面向**有状态系统**。三者不是互斥的，一个解码器可以同时有属性测试和 fuzz target。

## 测试设计基础：先把输入拆开

在写代码之前，先用表格列出维度。以本章的 `Reading` 为例：

```go
type Reading struct {
	DeviceID string
	Seq      int64
	TempC    float64
}
```

| 维度 | 等价类 / 边界 | 预期 |
|---|---|---|
| DeviceID | 普通字符串 / 空字符串 / 含 `;` `=` `%` / 非 ASCII | 编码后应可无损还原；空串非法 |
| Seq | 0 / 正整数 / `math.MaxInt64` / 负数 / 非数字 | 合法值往返；非数字报错 |
| TempC | 正常范围 / 小数点 / 负数 / `NaN` / `Inf` / 溢出 | 有限浮点往返；非有限值拒绝 |
| 输入长度 | 空字节 / 单字段 / 多字段 / 超长 | 不 panic，返回明确错误 |
| 字段完整性 | 缺 `device` / 缺 `=` / 未知字段 / 重复字段 | 明确错误，不能静默给零值 |

这些维度直接决定了后面三条线：

- 属性测试：用随机生成器覆盖 DeviceID/Seq/TempC 的值域，断言往返与守恒；
- 模型测试：把 `Reading` 换成设备状态机，验证合法/非法事件序列；
- fuzz：直接对 `DecodeReading` 喂任意字节，寻找 panic 与往返破坏。

如果先写实现再想测试，你很容易只围绕已有分支设计用例，把实现的 bug 当成规格。**从规格列维度，再读实现**，是避免「同义反复」的第一道防线。

## 属性测试：把规格写成不变量

### 反例：编码器没有转义分隔符

先看一个朴素实现：用 `;` 分隔字段、`=` 分隔键值，`DeviceID` 直接拼接。属性测试用固定 seed 生成 500 组输入，其中 DeviceID 的字母表故意包含 `;`、`=`、`%`、空格和非 ASCII 字符：

```go
const idAlphabet = "abcXYZ0123-_=;%+ .é"

func randReading(r *rand.Rand) Reading {
	n := 1 + r.Intn(12)
	id := make([]byte, n)
	for i := range id {
		id[i] = idAlphabet[r.Intn(len(idAlphabet))]
	}
	return Reading{
		DeviceID: string(id),
		Seq:      r.Int63n(1_000_000),
		TempC:    -40 + r.Float64()*120,
	}
}

func TestPropertyRoundTrip(t *testing.T) {
	const seed int64 = 20261223
	r := rand.New(rand.NewSource(seed))
	for i := 0; i < 500; i++ {
		in := randReading(r)
		got, err := DecodeReading([]byte(EncodeReading(in)))
		if err != nil {
			t.Fatalf("seed=%d case=%d encode=%q decode err=%v", seed, i, EncodeReading(in), err)
		}
		if got != in {
			t.Fatalf("seed=%d case=%d round-trip mismatch:\n in=%+v\nencoded=%q\ngot=%+v", seed, i, in, EncodeReading(in), got)
		}
	}
}
```

实测失败输出：

```text
--- FAIL: TestPropertyRoundTrip (0.00s)
    reading_test.go:33: seed=20261223 case=1 encode="device=;Y;seq=59819;temp=44.686998619314366" decode err=missing device
FAIL
```

第 1 组随机输入就把 `DeviceID=";Y"` 拼进了字段分隔符，解码时 `device=` 被截成空串。这个缺陷靠手写「正常设备 ID」用例几乎发现不了，但属性测试在 500 次随机输入的第 2 次就抓到了。

### 修复：结构约束必须写进编码层

修复不能只加一条特殊判断，而是让编码可逆、解析严格：

```go
func EncodeReading(r Reading) string {
	return "device=" + url.QueryEscape(r.DeviceID) +
		";seq=" + strconv.FormatInt(r.Seq, 10) +
		";temp=" + strconv.FormatFloat(r.TempC, 'g', -1, 64)
}

func DecodeReading(b []byte) (Reading, error) {
	var r Reading
	for _, p := range strings.Split(string(b), ";") {
		kv := strings.SplitN(p, "=", 2)
		if len(kv) != 2 {
			return Reading{}, fmt.Errorf("%w: field %q has no '='", ErrMalformed, p)
		}
		// device: url.QueryUnescape；seq: ParseInt；temp: ParseFloat 且拒绝 NaN/Inf
		// 未知字段、空 device 都返回 ErrMalformed
	}
	return r, nil
}
```

这里的关键是：**属性测试暴露的是设计缺陷，不是「随机用例选得不好」**。修好之后 `go test -run TestPropertyRoundTrip -count=1 -v ./telemetry` 输出 `PASS`，同一个 seed 还能永久复现。

### 四类常用属性

写属性时优先找这四类：

| 属性 | 形式 | 本章例子 |
|---|---|---|
| 往返（round-trip） | `Decode(Encode(x)) == x` | Reading 编解码 |
| 幂等（idempotent） | `f(f(x)) == f(x)` | `Dedup(Dedup(xs)) == Dedup(xs)` |
| 单调（monotonic） | 有序输入产生有序输出 | 聚合桶 `Start` 严格递增 |
| 守恒（conservation） | 总量/总和不变 | 桶 `Count` 之和 == 输入条数 |

以样本去重与桶聚合为例（节选）：

```go
// 去重幂等
once := Dedup(in)
twice := Dedup(once)
if len(twice) != len(once) { t.Fatalf("not idempotent") }

// 守恒：所有桶的 Count 之和等于输入条数
count, sum := 0, 0.0
for _, b := range Aggregate(in, width) {
	count += b.Count
	sum += b.Sum
}
if count != len(in) { t.Fatalf("count=%d want=%d", count, len(in)) }
```

本章实测这两组属性在 200 组随机样本上通过：

```text
ok  	example.com/ch29/telemetry	0.004s
```

注意随机种子：`seed=20261223`、`seed=7`、`seed=11` 都写进了测试并在失败信息里打印。**不记录 seed 的随机测试等于不可复现的偶发测试**。Go 标准库 `testing/quick` 也能做简单属性检查（`quick.Check(f, &quick.Config{Rand: rand.New(rand.NewSource(seed))})`），但它只负责重复生成参数并返回失败输入，不提供 Hypothesis 那样的自动 shrink；自定义生成器能控制 ID 字母表这类领域边界，通常更实用。

## 模型驱动测试：参考模型 vs 被测实现

有状态系统不适合只测单个函数。设备在配网、离线、在线、更新、重启、失败、恢复之间转移，真正的事故常来自**非法转移被悄悄接受**：例如更新中收到断连，实现把它当成正常离线，导致 OTA 状态丢失。

做法是：从规格写一个**参考模型**（通常比实现简单得多的表或状态机），随机生成事件序列，每一步同时喂给模型和 SUT，比较三件事：

1. 模型接受还是拒绝该事件；
2. SUT 是否以相同方式接受/拒绝；
3. 转移后的状态是否一致。

```go
var referenceNext = map[State]map[Event]State{
	StateProvisioning: {EvProvision: StateOffline, EvFail: StateFailed},
	StateOffline:      {EvConnect: StateOnline, EvFail: StateFailed},
	StateOnline:       {EvDisconnect: StateOffline, EvStartOTA: StateUpdating, EvFail: StateFailed},
	StateUpdating:     {EvFinishOTA: StateRebooting, EvFail: StateFailed},
	StateRebooting:    {EvBootDone: StateOnline, EvFail: StateFailed},
	StateFailed:       {EvRecover: StateProvisioning},
}

func modelStep(state State, ev Event) (State, bool) {
	next, ok := referenceNext[state][ev]
	return next, ok
}

func TestModelBasedFSM(t *testing.T) {
	for seed := int64(1); seed <= 100; seed++ {
		r := rand.New(rand.NewSource(seed))
		dev := NewDevice()
		model := StateProvisioning
		var trace []string
		for step := 0; step < 60; step++ {
			ev := AllEvents[r.Intn(len(AllEvents))]
			trace = append(trace, fmt.Sprintf("%s--%s", model, ev))
			want, ok := modelStep(model, ev)
			err := dev.Apply(ev)
			if ok {
				if err != nil {
					t.Fatalf("seed=%d step=%d trace=%v: model allows %s, SUT error=%v", seed, step, trace, ev, err)
				}
				model = want
			} else if err == nil {
				t.Fatalf("seed=%d step=%d trace=%v: model rejects %s, SUT moved to %s", seed, step, trace, ev, dev.State())
			}
			if dev.State() != model {
				t.Fatalf("seed=%d step=%d trace=%v: state mismatch SUT=%s model=%s", seed, step, trace, dev.State(), model)
			}
		}
	}
}
```

在故意埋了「`StateUpdating` 允许 `EvDisconnect`」的实现上，实测立即失败：

```text
--- FAIL: TestModelBasedFSM (0.00s)
    fsm_model_test.go:41: seed=3 step=10 trace=[provisioning--provision offline--connect online--provision online--disconnect offline--connect online--start_ota updating--finish_ota rebooting--boot_done online--provision online--start_ota updating--disconnect]: model rejects disconnect, SUT moved to offline
FAIL
```

这条 trace 直接指出了不需要读代码就能理解的最小反例路径。删掉 SUT 里更新中的 `EvDisconnect` 分支后重跑：

```text
--- PASS: TestModelBasedFSM (0.00s)
PASS
ok  	example.com/ch29/devicestate	0.006s
```

模型驱动测试的三个设计要点：

- **模型与实现独立**：参考模型从规格/状态表写，SUT 用 switch 写；如果两边复制同一段代码，同一个错误会同时出现在两边，测试永远通过。
- **同时生成合法与非法事件**：只生成「应该成功」的序列会漏掉非法转移；随机从 `AllEvents` 里选，才能测拒绝路径。
- **记录 trace 与 seed**：失败时要有最短可复现序列。成熟工具会自动 shrink，手写版本至少保留 seed 和完整 trace。

## Fuzz：用字节攻击解析器

Go 1.18+ 内置覆盖率引导 fuzzing。fuzz target 的签名固定为 `func FuzzXxx(f *testing.F)`，先 `f.Add` 一些种子，再在 `f.Fuzz` 回调里拿 `[]byte` 或其他基本类型。

```go
func FuzzDecodeReading(f *testing.F) {
	f.Add([]byte("device=dev-1;seq=1;temp=21.5"))
	f.Add([]byte("device=dev-2;seq=2;temp=-3.25"))
	f.Fuzz(func(t *testing.T, data []byte) {
		r, err := DecodeReading(data)
		if err != nil {
			return
		}
		enc := EncodeReading(r)
		r2, err := DecodeReading([]byte(enc))
		if err != nil {
			t.Fatalf("re-encoded value not decodable: %v (enc=%q)", err, enc)
		}
		if r2 != r {
			t.Fatalf("round-trip mismatch: %+v vs %+v (enc=%q)", r, r2, enc)
		}
	})
}
```

在带缺陷的解析器上执行（`-run=^$` 跳过普通测试，只跑 fuzz）：

```bash
go test -run=^$ -fuzz=FuzzDecodeReading -fuzztime=5s ./telemetry
```

实测输出（栈帧节选）：

```text
fuzz: elapsed: 0s, gathering baseline coverage: 0/2 completed
fuzz: elapsed: 0s, gathering baseline coverage: 2/2 completed, now fuzzing with 8 workers
fuzz: elapsed: 0s, execs: 137 (5226/sec), new interesting: 0 (total: 2)
--- FAIL: FuzzDecodeReading (0.03s)
    testing.go:1927: panic: runtime error: index out of range [1] with length 1
        example.com/ch29/telemetry.DecodeReading(...)
            .../ch29/telemetry/reading.go:29
    Failing input written to testdata/fuzz/FuzzDecodeReading/16ad59fec92e2eac
FAIL	example.com/ch29/telemetry	0.029s
```

失败输入被自动写入语料库，文件内容是：

```text
go test fuzz v1
[]byte("seq")
```

原因很简单：`SplitN("seq", "=", 2)` 返回长度 1，代码直接取 `kv[1]`。这就是 fuzz 最擅长的一类问题：**输入形状不在手写用例里，但解析器边界会 panic**。修复版补上 `len(kv) != 2` 检查、校验 `ParseInt/ParseFloat` 错误、拒绝 `NaN/Inf`，并保留该失败输入作为回归语料。

修复后重跑 5 秒（这是某次运行的真实输出，execs 会随负载波动）：

```text
fuzz: elapsed: 0s, gathering baseline coverage: 0/3 completed
fuzz: elapsed: 0s, gathering baseline coverage: 3/3 completed, now fuzzing with 8 workers
fuzz: elapsed: 3s, execs: 325417 (108434/sec), new interesting: 112 (total: 115)
fuzz: elapsed: 6s, execs: 625263 (99959/sec), new interesting: 129 (total: 132)
fuzz: elapsed: 6s, execs: 625263 (0/sec), new interesting: 129 (total: 132)
PASS
ok  	example.com/ch29/telemetry	6.015s
```

也可以只重放那条失败语料：

```text
$ go test -run='FuzzDecodeReading/16ad59fec92e2eac' ./telemetry
ok  	example.com/ch29/telemetry	0.002s
```

fuzz 目标本身也有「幂等性」要求：如果你的 oracle 用 `r2 != r` 比较，而解码器接受 `NaN`，因为 `NaN != NaN`，就会产生假失败；如果编码包含时间戳或 map 遍历顺序，往返也不稳定。设计 fuzz oracle 时要先明确等价关系：拒绝非有限浮点、只比较语义字段、不把随机时间写进可回放结果。

## Oracle 设计：不变量、差分与蜕变关系

测试最难的不是生成输入，而是**判断输出是否正确**（test oracle problem）。常见四类 oracle：

| 类型 | 怎么判定 | 适用场景 | 风险 |
|---|---|---|---|
| 不变量 | 输出必须满足的性质（守恒、范围、单调） | 聚合、计数、排序 | 性质太弱会漏 bug |
| 参考模型 / 差分 | 与独立模型或旧实现比较 | 状态机、协议、重构 | 模型本身可能错；两边不能共享实现 |
| 蜕变（metamorphic） | 输入做已知变换，输出应满足对应关系 | 无精确 oracle 的数值/排序/单位换算 | 关系选错或精度/容差不合理 |
| 精确断言 | 已知输入的精确期望 | 小范围、边界 | 覆盖有限，易与实现耦合 |

本章用两个蜕变关系做演示（节选，完整实现见实验目录）：

```go
// 输入顺序不应改变聚合结果
func TestMetamorphicOrderInvariance(t *testing.T) {
	want := Aggregate(in, 100)
	reverse(in)
	got := Aggregate(in, 100)
	for i := range want {
		if got[i].Start != want[i].Start || got[i].Count != want[i].Count ||
			got[i].Min != want[i].Min || got[i].Max != want[i].Max {
			t.Fatalf("bucket %d differs: %+v vs %+v", i, got[i], want[i])
		}
		if math.Abs(got[i].Sum-want[i].Sum) > 1e-9 {
			t.Fatalf("bucket %d sum differs: %.12f vs %.12f", i, got[i].Sum, want[i].Sum)
		}
	}
}

// 温度加 10°C，华氏读数应加 18°F
c := -50 + r.Float64()*120
if delta := CelsiusToFahrenheit(c+10) - CelsiusToFahrenheit(c); math.Abs(delta-18) > 1e-9 {
	t.Fatalf("delta=%.12f, want 18", delta)
}
```

这里有一个真实教训。第一次写顺序不变性时我用 `got[i] != want[i]` 比较整个结构体，实测失败（输出节选，长行已折行）：

```text
--- FAIL: TestMetamorphicOrderInvariance (0.00s)
    metamorphic_test.go:27: bucket 11 differs after reorder:
    {Start:1500 Count:5 Sum:167.87563145266896 ...} vs
    {Start:1500 Count:5 Sum:167.87563145266898 ...}
```

差异只有 `2e-14`。原因不是聚合错了，而是浮点加法不满足结合律：输入顺序变化改变了累加顺序。**oracle 太严格会把正确实现判成失败**；把 `Sum` 改为容差比较、其余离散字段精确比较后，测试通过。反过来，容差也不能随手设成 `1e-3`，那会放过真正的精度 bug。容差要由数值范围、累加次数和业务精度共同决定。

## 用 AI 生成测试用例的正确用法

AI 很适合做「测试设计助手」，不适合做「oracle 裁决者」。推荐流程：

1. 给 AI 规格、接口、已有测试和约束，要求它**先列维度**：等价类、边界值、状态转移、组合、可能的属性/蜕变关系。
2. 人审维度表：删掉重复项，补业务特有边界（设备 ID 含分隔符、租户隔离、OTA 中断）。
3. 让 AI 按维度写生成器/测试骨架，但**oracle 由人写或人审**；明确要求「不要读取当前实现来决定期望值」。
4. 运行并观察失败：先判断是 SUT 错、规格不清，还是 oracle 错；把确认的回归用例固化。

一个可复用的提示词骨架（`guided`，本机未调用外部模型）：

```text
你在帮我做测试设计，不要读实现来推导期望值。
输入：规格 <...>，接口 <...>，已有测试 <...>。
请输出：
1) 等价类与边界值表（含空值、极值、非法格式、非 ASCII）；
2) 状态转移表（合法/非法事件）；
3) 候选属性：round-trip / 幂等 / 单调 / 守恒；
4) 候选 metamorphic 关系及其成立条件与容差；
5) 每条候选可能漏掉的 bug 类型。
不要生成大量重复断言；对不确定的期望值标 question。
```

| AI 在测试设计中的强项 | 弱项 / 需要人审 |
|---|---|
| 穷举维度、提醒遗漏的边界 | 不知道你的业务约束和历史事故 |
| 批量生成测试骨架与生成器 | 容易把当前实现行为当期望 |
| 提出属性/蜕变关系候选 | 可能提出同义反复或不成立的关系 |
| 解释失败日志、归类 flaky | 不能替你判断「这是 bug 还是规格变更」 |

## 底层机制：覆盖率反馈、生成器与 oracle 如何配合

- **随机生成不等于乱测**：`rand.NewSource(seed)` 是确定性伪随机序列，同一个 seed 在同一 Go 版本下产生同样的输入；把生成器约束在业务定义域内（如 ID 字母表含分隔符、温度有限浮点），才能在少量样本里命中边界。失败时如果不保存 seed 与生成器版本，就无法复现。
- **Go fuzz 的执行循环**：`go test -fuzz` 会编译带覆盖率插桩的 fuzz target，先跑 seed corpus 与 `testdata/fuzz/`（输出里的 `gathering baseline coverage`），再用多个 worker 并行变异字节；只有扩展了代码覆盖的输入才会被收进 `interesting` 语料。发现失败后引擎会尝试**最小化**失败输入（可用 `-fuzzminimizetime` 控制），再写入 `testdata/fuzz/`，所以本章得到的 `[]byte("seq")` 已经是缩小的最小反例。
- **`testing/quick` 的反射机制**：它用反射按参数类型生成任意值并反复调用 `f`，返回第一个让 `f` 为 false 的 `*CheckError`；它不负责按业务领域收缩生成器，也不提供 Hypothesis 式的自动 shrink，所以复杂领域通常自写生成器更可控。
- **oracle 与可执行性**：属性测试和 fuzz 都只回答「存在一个输入违反了你写的关系」。关系本身是否充分、是否独立于实现，决定了测试的上限；参考模型必须来自规格，蜕变关系必须连同成立条件和浮点/数值容差一起验证。

## 进一步用法：把属性测试与 fuzz 放进 CI

- **PR 阶段**：跑确定性的属性测试与模型测试（固定 seed，秒级）；短时 fuzz（例如每个 target 5–10 秒）作为告警或允许重跑，避免 PR 时长不可控。
- **nightly**：延长 fuzz 时间（几分钟到小时），保留 `testdata/fuzz/` 语料并提交到仓库；语料是持续积累的资产，不要每次 CI 从零开始。
- **seed 策略**：默认 seed 固定，另设一个 nightly job 轮换 seed（记录到日志），用来发现「固定 seed 没走到」的路径；任何失败都把 seed 写进 regression test。
- **shrink 与最小反例**：手写生成器不自动 shrink 时，可以在失败后做简单二分/逐字段删除；成熟的属性测试库（如 Python Hypothesis）自带 shrink，可作为设计参照。
- **覆盖率不是目标**：属性/fuzz 的目标是找到违反不变量的输入，不是把行覆盖率刷到 100%。两者结合看：覆盖率告诉你哪些代码没执行，属性告诉你执行到的路径是否保持语义。
- **给测试本身做评估**：用变异测试（故意改 SUT 的运算符/边界）检查属性测试是否能失败；如果变异存活，说明属性写得太弱或生成器没覆盖到。

## 对比与取舍

| 方法 | 输入来源 | 最擅长发现 | 主要成本 | 什么时候用 |
|---|---|---|---|---|
| 示例测试 | 人手写 | 已知需求、关键边界、回归 | 低 | 所有项目的基础 |
| 属性测试 | 随机生成器 + 不变量 | 编码/解码、守恒、幂等、边界组合 | 中（要设计生成器与属性） | 有清晰不变量的纯函数/数据转换 |
| 模型驱动测试 | 随机事件序列 + 参考模型 | 状态机非法转移、顺序问题 | 中–高（要维护模型） | 协议、设备/OTA/连接状态机 |
| Fuzz | 字节变异 + 覆盖率反馈 | panic、越界、解析器边界 | 中（需要语料与运行时间） | 解析器、协议编解码、不可信输入 |
| 蜕变测试 | 输入变换 + 输出关系 | 无精确 oracle 的数值/排序/单位 | 中（要证明关系） | 聚合、单位换算、排序、优化器 |
| 差分测试 | 两份独立实现 | 实现间行为偏差 | 高（维护两套） | 重构、跨语言/跨版本兼容 |

## 踩雷集锦

1. **错误直觉：fuzz 目标只要能跑就行，失败就是 bug。**
   实际：fuzz oracle 若不幂等，会产生假失败。比如接受 `NaN` 后用 `r2 != r` 比较，`NaN != NaN` 永远失败；编码里带当前时间戳或 map 遍历顺序也会导致往返不稳定。先定义等价关系，再让 fuzz 跑。
2. **错误直觉：属性测试就是多写几个 assert。**
   实际：如果只断言「不 panic」或把当前实现输出抄成期望，属性就是同义反复，抓不到任何缺陷。有效的属性来自规格：往返、幂等、单调、守恒、与独立模型一致。
3. **错误直觉：模型和实现可以共用一份状态转移代码。**
   实际：共用代码意味着同一个错误在两边同时出现，测试必然通过。参考模型要从规格/表格独立写，SUT 用另一套结构实现，差分才有意义。
4. **错误直觉：随机测试失败后重跑就行，不用记种子。**
   实际：不记录 seed 和输入，失败无法复现，也无法固化成回归。测试必须打印 seed/case/trace，fuzz 失败输入必须保留在 `testdata/fuzz/`。
5. **错误直觉：让 AI 生成 500 个测试用例就能提升质量。**
   实际：AI 很容易生成大量结构相同、只换常量的用例，覆盖的等价类没有增加；更糟的是它可能按当前实现写期望。让 AI 列维度与属性候选，人审 oracle，再用生成器覆盖组合。
6. **错误直觉：蜕变关系可以随便设，比较越严格越好。**
   实际：本章顺序不变性因浮点加法不满足结合律，精确比较把正确实现判失败。蜕变关系必须连同成立条件、容差和数值范围一起写清楚。

## 进阶：再往深一层

- **Shrinking**：失败输入越大越难定位。属性测试库会在保持失败的前提下逐步删字段/缩小数值；手写生成器可以针对领域做 shrink（例如删事件序列中的无关步骤、缩小字符串到最小触发串）。
- **Stateful property testing**：Hypothesis 的 `RuleBasedStateMachine` 用规则生成有状态序列；Go 里可以自己用参考模型实现，重点是「生成事件 + 校验模型」，而不是只测单函数。
- **Fuzz + race**：并发组件可以把 `go test -race` 与 fuzz 结合跑，专门找并发解析/缓存的竞态；成本更高，适合 nightly。
- **Differential testing**：新旧实现、Go 与 Python 参考实现、不同版本协议解析器互相对比。前提是两边独立，且输入空间有代表性。
- **Oracle 的元问题**：测试只能证明不满足某项性质，不能证明满足全部规格；属性与模型的选择本身就是对规格的理解。把「哪些规格没有被任何 oracle 覆盖」列出来，比单纯追求覆盖率更有价值。
- **AI 测试评测**：用历史 bug 和人工构造的缺陷集，衡量 AI 提出的测试维度能召回多少真实缺陷、误报多少；不要用「生成用例数量」当指标。

## 动手练习

1. 给 `Aggregate` 增加一条属性：每个桶的 `Min <= 平均 <= Max`，并且桶的 `Start` 落在 `[s.TS, s.TS+width)` 内。先让它在随机样本上通过，再故意把 `Max` 改成初始化为 0，观察属性是否能抓到负数场景的 bug。
2. 给设备状态机增加一个 `EvOTATimeout`：合法来源是 `StateUpdating`，目标是 `StateFailed`。先改参考模型，再写测试让 SUT 失败，最后修 SUT；确认固定 seed 能稳定复现。
3. 给 `DecodeReading` 写第二个 fuzz target，目标改为「任何不返回 error 的输入，重新编码后必须被解析且得到相同的 `DeviceID/Seq/TempC`」。故意让解码器接受 `Inf`，观察 fuzz 是否能找到往返破坏，再修正 oracle 或实现。
4. 选一个你觉得没法写精确断言的函数（例如时间窗口降采样或温度单位换算），写出至少两条 metamorphic 关系，并说明每条关系的容差与成立条件。

## 本章重点整理

- 测试由生成器 + SUT + oracle 组成；AI 可以扩展生成器和维度候选，但 oracle 必须来自规格或独立推理。
- 属性测试适合纯函数与数据转换：往返、幂等、单调、守恒；随机种子必须记录，失败要能复现。
- 模型驱动测试适合状态机：参考模型独立于实现，随机序列同时覆盖合法与非法转移，失败时打印 trace 与 seed。
- Fuzz 适合解析器与不可信字节：用覆盖率反馈找 panic/越界，失败语料写入 `testdata/fuzz/` 永久回归；先定义幂等/等价关系避免假失败。
- Oracle 有四类：不变量、参考模型/差分、蜕变关系、精确断言；本章浮点求和的真实失败说明容差也是 oracle 设计的一部分。
- 不要用同义反复、共享模型或海量重复用例制造「测试很多」的错觉。

## 自我检核

- [ ] 能对一个输入结构列出等价类、边界值和至少四类不变量属性
- [ ] 能解释属性测试、模型驱动测试、fuzz、蜕变测试各自解决哪类问题
- [ ] 能独立写出一个带固定 seed 的 Go 属性测试，并在失败时打印可复现的 counterexample
- [ ] 能解释为什么参考模型不能直接复用 SUT 的代码
- [ ] 能解释 fuzz 的失败语料如何保存与重放，以及为什么 oracle 必须定义等价关系
- [ ] 能举出一个「精确比较导致假失败」的例子，并说出如何选择容差
- [ ] 能说出至少三种让 AI 参与测试设计但不让它篡改 oracle 的做法

## 延伸阅读

- **[Go Fuzzing](https://go.dev/doc/fuzz/)**
  - **读哪里**：「Fuzzing fundamentals」「Running fuzz tests」「Fuzz target」与语料文件说明；
  - **学什么**：Go fuzz 的执行模型、`-fuzztime`、`testdata/fuzz/` 语料和失败复现；
  - **关联**：本章 `FuzzDecodeReading` 的 panic、失败语料与修复后重跑。
- **[Go `testing/quick` 文档](https://pkg.go.dev/testing/quick)**
  - **读哪里**：`Check`、`Config`、`Value` 的函数说明；
  - **学什么**：标准库的属性检查 API、随机源配置，以及它不提供 shrink 的边界；
  - **关联**：本章自写生成器与 `testing/quick` 的取舍。
- **[Hypothesis 文档](https://hypothesis.readthedocs.io/en/latest/)**
  - **读哪里**：「What is property-based testing?」与「Details and advanced features」中的 shrinking/strategies；
  - **学什么**：属性测试的生成、缩小反例、复现策略（语言不同，思想通用）；
  - **关联**：本章 seed、counterexample 与 shrink 的讨论。
- **[Hypothesis — Stateful testing](https://hypothesis.readthedocs.io/en/latest/stateful.html)**
  - **读哪里**：「Rule-based state machines」与状态机规则示例；
  - **学什么**：如何用参考状态机生成有状态测试序列并校验；
  - **关联**：本章 `Device` 状态机与参考模型对比。
- **[The Fuzzing Book](https://www.fuzzingbook.org/)**
  - **读哪里**：「Fuzzing: Breaking Things with Random Inputs」与「Coverage-Guided Fuzzing」；
  - **学什么**：随机 fuzz、覆盖率反馈、语料变异与崩溃分类的原理；
  - **关联**：本章 fuzz 的反馈回路与语料库机制。
- **[Metamorphic Testing: A Review of Challenges and Opportunities](https://doi.org/10.1145/3143561)** — Chen et al., ACM Computing Surveys, 2019
  - **读哪里**：第 2–4 节关于 metamorphic relation 的定义与构造方法；
  - **学什么**：没有精确 oracle 时如何设计输出关系、如何验证关系本身；
  - **关联**：本章排序不变性与温度换算两条蜕变关系。

→ [Ch 30 IoT 测试台：千台设备模拟、故障注入、soak/chaos 与 AI 日志归因](./30-iot-test-harness.md)
