# Ch 22 — 设备端测试：HIL、仿真器与协议一致性

> **目标**：把 IoT 设备测试拆成可分层执行的证据链：纯函数与协议编解码、状态机与假时钟、可批量启动的设备模拟器、协议一致性测试，以及实板 HIL；能设计故障开关、写出确定性测试，并知道模拟器能证明什么、不能证明什么。

> **环境**：Ubuntu 26.04 x86_64（8 vCPU / 15 GiB），Go 1.26.8，Mosquitto 2.0.22（`127.0.0.1:1883`），Python 3.14.4。本机无 ESP-IDF、ESP32 实板与继电器；主机 Go 测试和 Broker 命令为 2026-12-23 实测，HIL 与 `pytest-embedded` 段落标 `guided（需要 ESP32 实板、ESP-IDF、pytest-embedded 2.x 与可控电源）`。

## 为什么需要这个？

设备端测试最常见的失败方式不是“测试没写”，而是**测试放错了层次**：把所有希望都押在实板上，结果每跑一条用例要烧写、等 Wi-Fi、等 Broker、等 OTA，CI 每次 40 分钟，开发时没人愿意跑；于是大家只测正常路径，重复包、乱序、TLS 配错、断电恢复全留给现场。

另一头是“模拟器写得太假”：模拟器直接调用业务函数，绕过了 JSON 编码、主题拼装、QoS 处理与状态机，测试全绿，真机一上就因主题层级或时钟问题失败。正确的分工不是二选一，而是让**快测试覆盖确定性逻辑，让模拟器覆盖协议与故障，让 HIL 只验证硬件和集成边界**。

## 先建立直觉

先看一座测试金字塔：越往下越快、越便宜、数量越多；越往上越接近真实现场，但反馈越慢，越应该少而准。

```
        [ HIL / 实板 ] 串口、烧写、断电、射频（少）
      [ 模拟器 + 一致性 ] N 台、重复/乱序/丢包（中）
    [ 状态机 / 重连 / OTA ] 假时钟、故障注入（多）
  [ 纯函数：JSON/CRC/主题/限幅 ] 最快、最稳定
```

一个直觉判据：**如果一条测试不需要真实 GPIO、射频或 Flash，就不该放进 HIL。** 反过来，如果一条测试必须靠真实断电器才能暴露问题，模拟器写得再漂亮也只是自欺。

## 设备测试金字塔的变形

传统后端 pyramid 是单元测试 → 集成测试 → E2E；设备端多出两层：**协议编解码**和**设备模拟器**。

| 层 | 测什么 | 典型入口 | 速度 | 失败时看什么 |
|---|---|---|---|---|
| 纯函数 | CRC、JSON 校验、主题匹配、数值限幅 | `go test` / 主机可跑 | 毫秒 | 输入与输出 |
| 协议解析 | topic 与 payload 结构、字段非法、版本兼容 | 编解码单测、golden 文件 | 毫秒 | 原始字节与错误码 |
| 状态机 | 配网、重连、OTA 阶段、命令超时 | 假时钟 + 事件序列 | 毫秒~秒 | 状态迁移日志 |
| 模拟器 | 多设备并发、QoS 重投、乱序、断网补发 | Go/Python 进程 + Broker | 秒 | 主题、序号、响应 |
| HIL | 烧写、Wi-Fi 射频、Flash 掉电、GPIO、功耗 | 实板 + 串口 + 继电器 | 分钟 | 串口日志、复位原因 |

金字塔不是教条：安全关键路径（如 OTA 签名校验失败、Flash 掉电）必须上 HIL；而主题通配符、JSON 边界、重复 `seq` 不应浪费实板时间。

## 设备模拟器：把不确定性关进开关里

模拟器要同时做两件事：**像真设备一样说协议**，以及**比真设备更可控地制造故障**。设计时拆开四层：

1. **协议编解码**：只做 `Struct ↔ []byte` 和 topic 生成/解析，不碰网络。这样单测能直接比较字节。
2. **传输适配**：一个 `Publisher`/`Subscriber` 接口；模拟器实现为内存队列，生产实现为 MQTT client。测试不需要 Broker 也能跑。
3. **时钟与调度**：所有时间来自 `Clock` 或注入的 `now`，禁止在状态机深处调用 `time.Now()`。
4. **故障开关**：重复、丢失、乱序、延迟、坏 JSON、错误 topic 各自独立开关；默认全关，测试按需打开。

| 故障开关 | 模拟什么 | 应该在哪层断言 |
|---|---|---|
| `DuplicateEvery` | QoS 1 重传、网络重发 | 幂等键、重复计数 |
| `InvalidEvery` | 损坏帧、半包、非法 JSON | 拒绝计数、无脏数据 |
| `SwapPairs` | 并发/多路复用导致乱序 | 按 `seq` 更新最新值 |
| `Drop` / `Delay` | 弱网、Broker 拥塞 | 重连、超时、补发 |
| `WrongTopic` / `BadDevice` | 串设备、主题拼错 | 主题校验、隔离 |

批量起 N 台时不要复制粘贴一个循环：给每台设备独立 `device_id`、独立内存状态、独立 `seq`，但共用同一个确定性时钟和故障种子；并发度用 worker pool 限制，避免把测试机 CPU 或 Broker 连接数打满。

## 时间与时钟注入

设备测试最常见的 flaky 来源是“等 2 秒看看”。正确做法是抽一个最小接口：

- **逻辑层**：`Clock.Now()` 决定事件时间，测试用 `FixedClock` 或可推进的 `FakeClock`。
- **状态机层**：重连退避、命令超时、OTA 阶段等待都由可注入的 timer 驱动；单测推进假时间，不等真实秒数。
- **模拟器层**：默认用固定时钟保证批次可重放；只有在“真实网络时序”场景才启用 wall clock。
- **HIL 层**：时间不可完全消除，使用有上限的 `expect(..., timeout=...)`，并且不要在断言里写死时间戳。

Go 里不需要引入大框架：一个 `interface{ Now() time.Time }` 就够。关键是**边界外只调用一次**，把 `now` 传进纯逻辑；一旦内部多处调用 `time.Now()`，确定性就没了。

## 底层机制：协议一致性到底在验证什么

一致性测试不是“跑通一次发布订阅”，而是验证设备与 Broker/云端对协议语义的理解一致：

```
设备端代码 ──编码──> MQTT PUBLISH ──Broker──> 订阅者 ──解码──> 断言
     ^                    |                       |
     |              QoS 1 重传/乱序         主题通配符/权限
     +------ 失败注入：重复、坏 JSON、错误字段、TLS 握手失败 -----+
```

具体要覆盖四类语义：

- **主题通配符**：`+` 只匹配一层，`#` 只能在末尾并匹配零或多层；通配符不以 `$` 开头时不能匹配 `$SYS/...`。
- **QoS 1 至少一次**：PUBACK 丢失会重发，接收端必须能处理相同 payload 的第二次到达；幂等键通常是 `(device_id, seq)` 或 `msg_id`。
- **MQTT 5 属性**：`user-property`、`content-type`、`response-topic` 等要能透传或按需消费；不能用 MQTT 3.1.1 的字段假设去测 5.0。
- **TLS 握手失败**：明文端口收到 ClientHello 会断开，证书不匹配会握手失败；负向测试要断言明确的错误与退出码，而不是“连接超时”。

测试台还要记录**收到的原始主题与 payload**，否则只能看到“最终状态不对”，定位不到是编码、Broker 还是解析出错。

## 主机实测：10 台设备 + 一致性测试

下面是最小可运行结构：`device.go` 放确定性负载生成与入站校验，`device_test.go` 用 Go 标准测试驱动 10 台设备、故障注入和主题通配符。运行目录是 `.scratch`，不污染课程目录。

```bash
mkdir -p ch22 && cd ch22
cat > go.mod <<'EOF'
module iotlab/ch22

go 1.26.8
EOF
```

```go
// device.go
package device

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
)

type Clock interface{ Now() time.Time }
type FixedClock struct{ T time.Time }

func (c FixedClock) Now() time.Time { return c.T }

type Telemetry struct {
	DeviceID  string  `json:"device_id"`
	Seq       uint64  `json:"seq"`
	Timestamp int64   `json:"ts"`
	TempC     float64 `json:"temp_c"`
}
type Envelope struct {
	Topic   string
	Payload []byte
}
type Faults struct {
	DuplicateEvery, InvalidEvery int
	SwapPairs                    bool
}

// BuildBatch: 同一 clock/faults 必然生成完全相同的批次。
func BuildBatch(devices []string, steps int, clock Clock, faults Faults) []Envelope {
	out := make([]Envelope, 0, len(devices)*steps*2)
	now := clock.Now().UnixMilli()
	for di, id := range devices {
		group := make([]Envelope, 0, steps*2)
		for step := 1; step <= steps; step++ {
			b, _ := json.Marshal(Telemetry{id, uint64(step), now + int64(step)*1000, float64(18 + (di*3+step)%11)})
			env := Envelope{"devices/" + id + "/telemetry", b}
			group = append(group, env)
			tick := step*len(devices) + di + 1
			if faults.DuplicateEvery > 0 && tick%faults.DuplicateEvery == 0 {
				group = append(group, env) // QoS 1 重传：同 payload 再投一次
			}
			if faults.InvalidEvery > 0 && (tick+1)%faults.InvalidEvery == 0 {
				group = append(group, Envelope{env.Topic, []byte(`{"device_id":`)})
			}
		}
		if faults.SwapPairs {
			for i := 0; i+3 < len(group); i += 4 {
				group[i], group[i+2] = group[i+2], group[i] // 模拟网络乱序
				group[i+1], group[i+3] = group[i+3], group[i+1]
			}
		}
		out = append(out, group...)
	}
	return out
}

var (
	ErrBadJSON    = errors.New("bad json")
	ErrBadTopic   = errors.New("topic does not match")
	ErrUnknownDev = errors.New("unknown device")
	ErrBadField   = errors.New("bad field")
	ErrMismatch   = errors.New("device_id/topic mismatch")
	ErrDuplicate  = errors.New("duplicate seq")
)

type Ingestor struct {
	devices                                    map[string]bool
	seen                                       map[string]map[uint64]bool
	latest                                     map[string]Telemetry
	MaxSeq                                     map[string]uint64
	Accepted, Duplicates, Rejected, OutOfOrder int
}

func NewIngestor(devices []string) *Ingestor {
	s := &Ingestor{devices: map[string]bool{}, seen: map[string]map[uint64]bool{},
		latest: map[string]Telemetry{}, MaxSeq: map[string]uint64{}}
	for _, d := range devices {
		s.devices[d], s.seen[d] = true, map[uint64]bool{}
	}
	return s
}
func (s *Ingestor) reject(err error) error { s.Rejected++; return err }

// MatchTopic: + 匹配单层；# 只能在末尾且匹配零或多层；通配符不匹配 $SYS。
func MatchTopic(filter, topic string) bool {
	if strings.HasPrefix(topic, "$") && (filter == "#" || strings.HasPrefix(filter, "+")) {
		return false
	}
	f, t := strings.Split(filter, "/"), strings.Split(topic, "/")
	for i := range f {
		if f[i] == "#" && i == len(f)-1 {
			return true
		}
		if i >= len(t) || (f[i] != "+" && f[i] != t[i]) {
			return false
		}
	}
	return len(f) == len(t)
}
func (s *Ingestor) Apply(env Envelope) error {
	if !MatchTopic("devices/+/telemetry", env.Topic) {
		return s.reject(ErrBadTopic)
	}
	parts := strings.Split(env.Topic, "/")
	var m Telemetry
	if err := json.Unmarshal(env.Payload, &m); err != nil {
		return s.reject(fmt.Errorf("%w: %v", ErrBadJSON, err))
	}
	if !s.devices[m.DeviceID] {
		return s.reject(ErrUnknownDev)
	}
	if parts[1] != m.DeviceID {
		return s.reject(ErrMismatch)
	}
	if m.Seq == 0 || m.Timestamp <= 0 || m.TempC < -40 || m.TempC > 85 {
		return s.reject(ErrBadField)
	}
	if s.seen[m.DeviceID][m.Seq] {
		s.Duplicates++
		return ErrDuplicate
	}
	s.seen[m.DeviceID][m.Seq], s.Accepted = true, s.Accepted+1
	if m.Seq < s.MaxSeq[m.DeviceID] {
		s.OutOfOrder++
	}
	if m.Seq >= s.MaxSeq[m.DeviceID] {
		s.MaxSeq[m.DeviceID], s.latest[m.DeviceID] = m.Seq, m
	}
	return nil
}
func (s *Ingestor) Latest(id string) (Telemetry, bool) { v, ok := s.latest[id]; return v, ok }
```

```go
// device_test.go
package device

import (
	"errors"
	"reflect"
	"testing"
	"time"
)

func devices10() (out []string) {
	for i := 0; i < 10; i++ {
		out = append(out, "sim-"+string(rune('A'+i)))
	}
	return out
}
func TestTenDeviceSimulationIsDeterministic(t *testing.T) {
	clock := FixedClock{T: time.Date(2026, 12, 23, 12, 0, 0, 0, time.UTC)}
	faults := Faults{DuplicateEvery: 7, InvalidEvery: 11, SwapPairs: true}
	devs := devices10()
	run := func() (*Ingestor, int) {
		ing := NewIngestor(devs)
		batch, accepted := BuildBatch(devs, 5, clock, faults), 0
		for _, env := range batch {
			if ing.Apply(env) == nil {
				accepted++
			}
		}
		return ing, accepted
	}
	a, n1 := run()
	b, n2 := run()
	if !reflect.DeepEqual(a, b) || n1 != n2 {
		t.Fatalf("same seed/clock must produce identical state")
	}
	if a.Accepted != 50 || n1 != 50 {
		t.Fatalf("accepted=%d want 50", a.Accepted)
	}
	if a.Rejected == 0 || a.Duplicates == 0 || a.OutOfOrder == 0 {
		t.Fatalf("fault injection counts: dup=%d rej=%d ooo=%d", a.Duplicates, a.Rejected, a.OutOfOrder)
	}
	for _, d := range devs {
		latest, ok := a.Latest(d)
		if !ok || latest.Seq != 5 {
			t.Fatalf("%s latest=%+v ok=%v, want seq=5", d, latest, ok)
		}
		if latest.Timestamp != clock.T.UnixMilli()+5000 {
			t.Fatalf("%s ts=%d want %d (injected clock)", d, latest.Timestamp, clock.T.UnixMilli()+5000)
		}
	}
	t.Logf("devices=%d accepted=%d duplicates=%d rejected=%d out_of_order=%d first_latest=%+v",
		len(devs), a.Accepted, a.Duplicates, a.Rejected, a.OutOfOrder, a.latest[devs[0]])
}
func TestTopicWildcardConformance(t *testing.T) {
	cases := []struct {
		filter, topic string
		want          bool
	}{
		{"devices/+/telemetry", "devices/sim-A/telemetry", true},
		{"devices/+/telemetry", "devices/sim-A/telemetry/raw", false},
		{"devices/+/telemetry", "devices/sim-A/cmd", false},
		{"devices/#", "devices/sim-A/telemetry", true},
		{"devices/#", "devices", true},
		{"#", "$SYS/broker/version", false},
		{"$SYS/#", "$SYS/broker/version", true},
	}
	for _, tc := range cases {
		if got := MatchTopic(tc.filter, tc.topic); got != tc.want {
			t.Errorf("MatchTopic(%q,%q)=%v want %v", tc.filter, tc.topic, got, tc.want)
		}
	}
}
func TestRejectMalformedAndIdempotentDuplicate(t *testing.T) {
	ing := NewIngestor([]string{"sim-A"})
	good := Envelope{"devices/sim-A/telemetry",
		[]byte(`{"device_id":"sim-A","seq":1,"ts":1700000000000,"temp_c":22.5}`)}
	if err := ing.Apply(good); err != nil {
		t.Fatalf("good message: %v", err)
	}
	if err := ing.Apply(good); !errors.Is(err, ErrDuplicate) {
		t.Fatalf("duplicate err=%v", err)
	}
	bad := []struct {
		env  Envelope
		want error
	}{
		{Envelope{"devices/sim-A/telemetry", []byte(`{"device_id":`)}, ErrBadJSON},
		{Envelope{"devices/sim-X/telemetry", []byte(`{"device_id":"sim-X","seq":9,"ts":1700000000000,"temp_c":20}`)}, ErrUnknownDev},
		{Envelope{"devices/sim-B/telemetry", good.Payload}, ErrMismatch},
		{Envelope{"devices/sim-A/telemetry", []byte(`{"device_id":"sim-A","seq":2,"ts":1700000000000,"temp_c":99}`)}, ErrBadField},
	}
	for _, tc := range bad {
		if err := ing.Apply(tc.env); !errors.Is(err, tc.want) {
			t.Errorf("Apply(%s) err=%v want %v", tc.env.Topic, err, tc.want)
		}
	}
	if ing.Accepted != 1 || ing.Duplicates != 1 || ing.Rejected != 4 {
		t.Fatalf("counts accepted=%d dup=%d rejected=%d", ing.Accepted, ing.Duplicates, ing.Rejected)
	}
}
```

运行并观察真实输出（2026-12-23 本机）：

```bash
go test -count=1 -v ./...
```

```text
=== RUN   TestTenDeviceSimulationIsDeterministic
    device_test.go:50: devices=10 accepted=50 duplicates=7 rejected=4 out_of_order=17 first_latest={DeviceID:sim-A Seq:5 Timestamp:1798027205000 TempC:23}
--- PASS: TestTenDeviceSimulationIsDeterministic (0.00s)
=== RUN   TestTopicWildcardConformance
--- PASS: TestTopicWildcardConformance (0.00s)
=== RUN   TestRejectMalformedAndIdempotentDuplicate
--- PASS: TestRejectMalformedAndIdempotentDuplicate (0.00s)
PASS
ok  	iotlab/ch22	0.002s
```

读输出时抓四个证据：

1. `devices=10 accepted=50`：10 台 × 5 步 = 50 条合法遥测；故障没有把合法数据一起拒掉。
2. `duplicates=7 rejected=4 out_of_order=17`：重复、非法、乱序三类故障都真实触发，不是“开关摆设”。
3. `first_latest` 的 `Timestamp=1798027205000`：来自注入的 `FixedClock`（`2026-12-23T12:00:00Z` + 5s），不是机器当前时间。
4. 两次运行 `reflect.DeepEqual` 相同：同一时钟/故障配置必须得到同一状态，这是模拟器可重放的前提。

## 协议一致性：再打一次真实 Broker

Go 测试验证了本地逻辑，再用本机 Mosquitto 2.0.22 验证 MQTT 5 属性透传。`user-property trace-id` 是 MQTT 5 才有的属性，订阅端用 `-F '%t | %p | props=%P'` 打印：

```bash
(timeout 3 mosquitto_sub -h 127.0.0.1 -p 1883 -V mqttv5 -q 1 \
  -t 'ch22/conformance/props' -C 1 -W 2 -F '%t | %p | props=%P' &)
sleep 0.3
mosquitto_pub -h 127.0.0.1 -p 1883 -V mqttv5 -q 1 \
  -t 'ch22/conformance/props' -m 'hello' \
  -D publish user-property trace-id abc-123
sleep 0.7
```

```text
ch22/conformance/props | hello | props=trace-id:abc-123
```

负向测试：把 TLS 客户端指向明文端口，确认 Broker 不会把 ClientHello 当 MQTT 报文吞掉，客户端应快速失败而不是挂死：

```bash
mosquitto_pub -h 127.0.0.1 -p 1883 \
  --cafile /etc/ssl/certs/ca-certificates.crt \
  -t 'ch22/tls' -m x
```

```text
Error: The connection was lost.
exit=7
```

这两条测试合起来说明：**正向属性要能看到，负向握手要能明确失败。** 真正的 8883 TLS 场景在 Ch 19 的证书与 Broker 配置里跑；没有 8883 服务时，不要伪造“TLS 成功”的输出。

## HIL：pytest-embedded、串口与电源继电器（guided）

**guided（需要 ESP32 实板、ESP-IDF、pytest-embedded 2.x 与可控电源/继电器）**。本机未安装 ESP-IDF，也没有串口设备，以下只给框架与断言方式，不贴伪造运行结果。

`pytest-embedded` 的核心抽象是 `Dut`：它把串口、烧写、复位和 `expect` 封装起来；ESP-IDF 场景常用 `IdfDut`，能根据 `build/` 产物自动烧写并打开串口。官方 Quickstart 的最小形式是 `pip install -U 'pytest-embedded~=2.0'`，测试函数接收 `dut` fixture：

```python
from pytest_embedded import Dut  # guided：test_device_hil.py 需要 ESP32/ESP-IDF/pytest-embedded 2.x

def test_boot_mqtt_and_power_cycle(dut: Dut, power_relay):
    # power_relay 是项目自定义 fixture：驱动继电器或可控 USB Hub 断电再上电
    dut.expect_exact("WIFI_CONNECTED", timeout=20)
    dut.expect_exact("MQTT_CONNECTED", timeout=15)
    dut.expect(r"published seq=(\d+)", timeout=10)

    power_relay.cycle(off_seconds=2)
    dut.expect_exact("BOOT_COUNT=2", timeout=20)
    dut.expect_exact("MQTT_RECONNECTED", timeout=30)
    dut.expect(r"flushed buffered seq=1", timeout=15)
```

HIL 框架要落实五件事：

- **串口日志断言**：只断言设备主动打印的稳定事件（如 `MQTT_CONNECTED`、`seq=...`），不要断言毫秒时间戳或日志颜色；测试前清空串口缓冲，避免读到上一次启动的旧日志。
- **固件烧写**：CI 中先 `idf.py build`，再用 `pytest --embedded-services idf,esp` 或烧写脚本把产物落到板子；每次用例带固件哈希/版本，避免“测的是旧固件”。
- **电源循环**：继电器/可控 USB 电源切断的是整板供电，不是 `reset` 键；断言里区分 `ESP_RST_POWERON`、`ESP_RST_BROWNOUT` 与看门狗复位。
- **测试隔离**：每个用例使用唯一 `device_id` 与 topic 前缀，结束后清掉 MQTT retained 消息和持久会话，否则下一条用例会读到上一条的“幽灵状态”。
- **失败可复现**：保存串口全量日志、复位原因、电源切换时间线与 Broker 侧订阅日志；没有这些，HIL 失败只能靠猜。

## 进一步用法

- **把一致性测试做成套件**：把 `MatchTopic`、QoS 重复、非法 JSON、MQTT 5 属性、TLS 负向用例放进 `make conformance`，任何客户端实现都要过同一套用例。
- **模拟器与云端共用 schema**：模拟器生成的 JSON 必须来自与后端相同的结构体/校验逻辑，否则两边各自漂移。CI 中加一条“模拟器 payload 必须能通过云端 decoder”的测试。
- **确定性故障回放**：把故障种子、时钟起点、设备列表写进测试报告；失败时用同一组参数重跑，能稳定复现同一条消息序列。

## 对比与取舍

| 方案 | 能证明什么 | 不能证明什么 | 成本 | 建议占比 |
|---|---|---|---|---|
| 纯函数/编解码单测 | 校验、主题、序列化逻辑正确 | 网络与 Broker 行为 | 毫秒级 | 最多，60%~70% |
| 状态机 + 假时钟 | 重连、OTA、超时分支 | 真实无线/Flash 时序 | 毫秒~秒 | 20% |
| 设备模拟器 | 多设备、QoS、乱序、断网补发 | 射频、GPIO、真实掉电 | 秒级 | 10%~15% |
| QEMU/espemu（可选） | 部分固件逻辑与协议 | 真实射频、外设电气特性 | 分钟级 | 少量 |
| HIL 实板 | 串口、Wi-Fi、Flash、功耗、重启 | 大规模设备并发（不经济） | 分钟级 | 5%~10% |

## 踩雷集锦

1. **模拟器和真机各写一套协议**：模拟器直接调服务函数、跳过了真实 JSON 编码，测试全绿但真机主题少一层。正确做法是模拟器和固件共用 schema/编解码约定，并至少保留一条“模拟器 payload 过云端 decoder”的集成测试。
2. **测试依赖真实时间导致 flaky**：`time.Sleep(2*time.Second)` 在 CI 负载高时稳定失败。把时钟、超时、重试间隔注入；HIL 才用真实时钟，并且用带超时的条件等待而不是裸 sleep。
3. **只测正常路径**：只发合法 JSON、只连一次 MQTT、只做成功 OTA，等于没测。至少要覆盖重复 `seq`、非法 JSON、未知设备、乱序、命令超时、OTA 失败/回滚，以及 TLS 握手失败。
4. **没有清理 Broker 的 retained 与持久会话**：上一条用例的 `retained` 配置或 `clean_session=false` 会话会在下一条用例里“复活”。用唯一 topic 前缀、测试专用 Broker/端口，结束后显式清 retained 与 session。

## 进阶

- 用**属性测试**验证编解码：任意合法 `Telemetry` 经 `encode → decode` 应相等；任意非法数值必须被拒绝，而不是靠手写几个样例。
- 用**故障代理**在模拟器与 Broker 之间注入延迟、断连和重复 PUBACK 丢失，观察客户端的重试退避与云端幂等是否一致。
- 把真实固件的串口日志接入 pytest-embedded，在日志里加入 `boot_id`、`seq`、`reset_reason`，让 HIL 失败能直接定位到掉电/看门狗/网络阶段。
- 给 MQTT 5 属性做白名单治理：`user-property` 只允许已登记键，避免设备把敏感信息塞进日志或透传给不该看到的订阅者。

## 动手练习

1. 在 `Faults` 中加入 `DropEvery` 与 `DelayEvery`，并调整测试断言：丢失的 `seq` 不更新最新值，恢复后按 `seq` 补上。
2. 把 `MatchTopic` 扩展为拒绝 `foo/#/bar` 这类非法 filter，补一条在旧实现上会失败的负例。
3. 用本机 Mosquitto 发送一条带 `content-type=application/json` 的 MQTT 5 消息，确认 `mosquitto_sub -F '%P'` 的输出格式，并写进测试记录。
4. 把 10 台设备扩到 1000 台，观察耗时与 Broker 连接数；只保留一次确定性测试，不要每次 CI 都跑 1000 台。
5. `guided`：在 ESP32 上让固件输出 `boot_id`，用 `pytest-embedded` 做一次继电器断电恢复测试，验证 `flushed buffered seq=1` 只在重连后出现。

## 本章重点整理

- 设备测试金字塔的底座是纯函数与协议编解码，中间是状态机和可批量启动的模拟器，顶端才是 HIL；不要把可确定性验证的逻辑塞进实板。
- 模拟器要好用，必须同时具备协议编解码、时钟注入、确定性种子、故障开关和批量设备管理。
- 协议一致性要覆盖主题通配符、QoS 1 重传/幂等、MQTT 5 属性和 TLS 握手失败；正向能看到、负向能明确失败。
- HIL 的价值是不可替代的硬件与集成边界：真实烧写、射频、Flash、电源循环与串口日志；它应该少而精，并且可复现。

## 自我检核

- [ ] 能画出设备测试金字塔，并解释为什么主题通配符测试不该放在 HIL
- [ ] 能说出模拟器必须具备的五个能力：编解码、时钟注入、确定性、故障开关、批量启动
- [ ] 能解释 QoS 1 重传为什么要求 `(device_id, seq)` 或 `msg_id` 幂等
- [ ] 能写出 MQTT 5 `user-property` 的订阅/发布命令，并说明 `-V mqttv5` 的必要性
- [ ] 能说出 TLS 握手失败测试应该断言什么，而不是只看超时
- [ ] 能描述 `pytest-embedded` 的 `Dut`/`IdfDut`、串口断言、烧写和电源继电器各自负责什么
- [ ] 能列出至少三个导致 HIL 或模拟器测试 flaky 的原因并给出修法

## 延伸阅读

- **[pytest-embedded 官方文档](https://docs.espressif.com/projects/pytest-embedded/en/latest/)**
  - **读哪里/学什么/关联**：Quickstart、Extra Services（`serial`/`esp`/`idf`）与 `Dut`/`IdfDut` API；学串口断言、自动烧写与 fixture；对应本章 HIL。
- **[ESP-IDF — MQTT](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/protocols/mqtt.html)**
  - **读哪里/学什么/关联**：client 配置、事件回调、QoS/keepalive、重连与 TLS；学如何把连接状态和错误码暴露给测试日志；对应 QoS 重传与 HIL。
- **[MQTT Version 5.0 — OASIS Standard](https://docs.oasis-open.org/mqtt/mqtt/v5.0/os/mqtt-v5.0-os.html)**
  - **读哪里/学什么/关联**：§3.3 PUBLISH、§3.3.2.3.7 User Property、§4.7 Topic Names and Filters、QoS 1；学属性/通配符/重传权威规则；对应 `props=trace-id:abc-123` 与 `MatchTopic`。

→ [练习 B：设备端 + 模拟器 + 云端联调](./practice-b-device-cloud-integration.md)
