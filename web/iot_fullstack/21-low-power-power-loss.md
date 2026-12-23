# Ch 21 — 低功耗与掉电可靠性

> **目标**：能为电池供电的 IoT 设备估算功耗预算，理解 active / modem-sleep / light-sleep / deep-sleep 的保留域与唤醒代价，正确配合 MQTT keepalive 与休眠；并把“随机掉电”当作正常输入，用 NVS 原子写、WAL/双缓冲、看门狗与自恢复状态机保证配置和业务状态不丢、不坏。

> **环境**：本机 Ubuntu 26.04 x86_64（8 vCPU / 15 GiB），Go 1.26.8。ESP-IDF、ESP32 实板与功耗分析仪未安装/未连接，本章固件代码、menuconfig 路径与功耗模式细节标 **`guided（需要 ESP-IDF 环境 + ESP32 开发板；功耗需实测）`**。主机 WAL 模拟与输出为 2026-12-23 本机实测。

## 为什么需要这个？

电池设备最容易被低估的不是“睡得深不深”，而是**醒来时状态是否还正确**。一个传感器节点可能每 60 秒醒一次：上电/唤醒、读传感器、连 Wi-Fi、发 MQTT、等确认、写持久化，然后再次睡下。整个过程只有几秒，但其中任何一处掉电都会留下半条记录、半页 Flash、未确认的消息或错误的重传序号。更糟的是，设备恢复后还会继续运行，把坏状态当成好状态发给云端。

低功耗和掉电可靠性是同一个问题的两面：**你省的是时间，必须在有限的活动窗口里把状态推到持久介质；你不能靠“睡醒后 RAM 还在”来兜底，因为 deep-sleep 是 reset-like 的，真正的断电更不会给你任何保留。** 云端可以靠副本和事务，海量设备端通常只有一块 Flash 和几百字节 RTC memory；设计必须假设“任何一次写入都可能被拔电”。

## 先建立直觉

先看一张时间轴。设备大部分时间在睡觉，真正消耗能量的是**醒着的时间**和**射频发射**：

```
一次 60s 周期（假设值，非本机实测功耗）
0s     3s                    60s
|======|---------------------|======|---------------------|
 醒来   读传感器/连 Wi-Fi/发 MQTT   深睡 57s              下一次
 80mA   必须等 PUBACK 再落盘       0.02mA（假设）
```

再把它拆成两层来看：

- **能量层**：`平均电流 = (活动时间 × 活动电流 + 睡眠时间 × 睡眠电流) / 周期`；想延长续航，优先砍活动时间、减少无效连接、降低射频重试，最后才纠结睡眠电流的零点几微安。
- **状态层**：凡是“掉电后还要用”的东西都必须有**明确的持久化位置、校验和和版本号**。RAM 里的状态只是缓存；`RTC_DATA_ATTR` 只能扛 deep-sleep，扛不了真正断电；NVS/Flash 才扛完整断电，但写入本身也可能被撕裂。

## 低功耗模式：active、modem-sleep、light-sleep、deep-sleep

ESP32 的省电模式不是“一个开关”，而是不同电源域的组合。下面先按 ESP-IDF 文档的概念对比（具体电流必须看模块数据手册并用功耗分析仪实测）：

| 模式 | CPU / RAM | 射频与连接 | 唤醒方式 | 典型代价 | 适用场景 |
|---|---|---|---|---|---|
| Active | 全速运行 | Wi-Fi/BT 全开 | 无需唤醒 | 功耗最高，射频 TX 峰值大 | 采集、TLS 握手、MQTT 等待确认、OTA |
| Modem-sleep | CPU 可运行 | Wi-Fi/BT modem 按 DTIM/间隔休眠，关联可保持 | 射频事件/中断自动唤醒 | CPU 仍在耗电；需驱动配合 | 需要随时响应、不能断 TCP 的常电设备 |
| Light-sleep | CPU 暂停，RAM 保留 | 可配置保持 Wi-Fi 关联（自动 light-sleep） | timer、GPIO、UART、touch 等 | 醒来恢复快，但仍需维持部分电源域 | 秒级周期、需要保留内存上下文 |
| Deep-sleep | CPU 与大部分 RAM 掉电 | Wi-Fi/BT 断开，TCP 断开 | RTC timer、RTC GPIO ext0/ext1、touchpad 等 | 唤醒等同重启，堆/栈/连接全丢 | 分钟级周期、电池供电传感器 |

几个容易混淆的边界：

- **Modem-sleep 不是 deep-sleep**：前者主要关射频，CPU 和内存还在；后者会重启应用。
- **Deep-sleep 不是“保留现场”**：普通全局变量、堆分配、FreeRTOS 任务、socket、TLS session 都消失。能保留的是 RTC 慢速内存中的变量（例如 `RTC_DATA_ATTR`）以及 RTC 外设配置。
- **唤醒源也会影响保留域**：ESP-IDF 默认会关闭未被唤醒源需要的 RTC 电源域；`esp_sleep_pd_config()` 可覆盖，但会改变实际功耗。用 `esp_sleep_get_wakeup_cause()` 判断本次是 timer、ext0/ext1、touchpad 还是首次上电。
- **GPIO 唤醒分芯片**：ESP32 经典款上普通 GPIO 唤醒主要用于 light-sleep，deep-sleep 更常用 RTC GPIO 的 ext0/ext1；不同芯片/ESP-IDF 版本支持情况不同，选型时查对应芯片文档，不要照抄另一颗芯片的 API。

### 唤醒源：timer、GPIO、触摸

| 唤醒源 | 典型 API（guided） | 特点与约束 |
|---|---|---|
| Timer | `esp_sleep_enable_timer_wakeup(us)` | 最常用；周期采样、定时上报；时间单位是微秒，注意计数器位宽与慢时钟 |
| GPIO ext0 | `esp_sleep_enable_ext0_wakeup(gpio, level)` | 单个 RTC GPIO；需要 RTC 外设保持供电；与 ULP/touch 可能互斥 |
| GPIO ext1 | `esp_sleep_enable_ext1_wakeup(mask, mode)` | 多个 RTC GPIO，可用任意高/全低；RTC 外设可断电 |
| GPIO（light-sleep） | `esp_sleep_enable_gpio_wakeup()` | 任意数字 GPIO 可用于 light-sleep；核间/电源域行为按芯片核对 |
| Touchpad | `esp_sleep_enable_touchpad_wakeup()` | 触摸传感器中断唤醒；需先配置触摸通道；ESP32 上与 ext0/强制 RTC_PERIPH 有兼容性限制 |

### 最小深睡骨架（guided）

下面这段固件示意只做三件事：读取唤醒原因、在 RTC memory 中保存启动计数、设置 60 秒 timer 后进入 deep-sleep。它**未在本机编译**，需要 ESP-IDF 与 ESP32：

```c
#include "esp_sleep.h"
#include "esp_system.h"
#include "esp_log.h"
#include "esp_err.h"

static const char *TAG = "power";
RTC_DATA_ATTR static uint32_t g_boot_count;
RTC_DATA_ATTR static uint32_t g_unsent_seq;

void app_main(void) {
    esp_reset_reason_t rr = esp_reset_reason();
    esp_sleep_wakeup_cause_t cause = esp_sleep_get_wakeup_cause();
    if (rr == ESP_RST_BROWNOUT) {
        ESP_LOGW(TAG, "previous boot ended with brownout");
    }
    if (cause == ESP_SLEEP_WAKEUP_TIMER) {
        g_boot_count++;
        ESP_LOGI(TAG, "timer wake boots=%lu pending_seq=%lu",
                 (unsigned long)g_boot_count, (unsigned long)g_unsent_seq);
        // 真正的产品在这里先连网、补发 g_unsent_seq；收到 PUBACK 后再清持久状态。
    }
    // 采集/处理...
    ESP_ERROR_CHECK(esp_sleep_enable_timer_wakeup(60ULL * 1000000ULL));
    // 可选（guided）：选择 RTC GPIO 做按键唤醒；引脚需按板子原理图核对。
    // ESP_ERROR_CHECK(esp_sleep_enable_ext0_wakeup(GPIO_NUM_4, 0));
    esp_deep_sleep_start(); // 不返回；下次从复位入口重新启动
}
```

注意最后一行不是“函数返回”，而是触发深睡并在 timer 到期后从启动路径重新跑。因此 `app_main` 必须能在**没有“上次运行上下文”**的前提下重建状态。

## 占空比与功耗预算：公式与算例

不要凭“标称 10µA”算续航。用占空比公式把所有阶段放进去：

```text
I_avg  = (T_active × I_active + T_modem × I_modem + T_light × I_light + T_deep × I_deep) / T_period
E_day  = I_avg × 24h
Life   = Battery_mAh / E_day
```

**下面所有电流都是假设值**，只用于展示算法；真实值必须按模块 datasheet、供电电压、外设和实测波形替换：

| 阶段 | 假设电流 | 说明 |
|---|---:|---|
| Active（读传感器 + Wi-Fi + MQTT + 等 PUBACK） | 80 mA | 含平均发射开销；射频瞬时峰值可远高于此 |
| Modem-sleep（连接保持，CPU 仍跑） | 5.0 mA | 仅用于对比，不是推荐常开值 |
| Light-sleep（保留 RAM，可保持连接） | 0.8 mA | 外设/电源域不同会变化 |
| Deep-sleep（只留 RTC 唤醒） | 0.02 mA = 20µA | 假设；实际看模块、LDO、Flash 与 GPIO 漏电 |

假设周期 60s，每次醒 3s（其余 57s 深睡），理想 2000mAh 电池、无自放电/转换损耗：

```text
I_avg  = (3 × 80 + 57 × 0.02) / 60 = (240 + 1.14) / 60 = 4.019 mA
E_day  = 4.019 × 24 = 96.46 mAh/day
Life   = 2000 / 96.46 = 20.73 days
```

同一组假设下，把周期从 60s 改成 300s，活动时间仍 3s：

| 场景（假设） | 平均电流 | 每天耗电 | 2000mAh 理想续航 | 结论 |
|---|---:|---:|---:|---|
| 60s 周期、deep-sleep 57s | 4.019 mA | 96.46 mAh | 20.7 天 | 活动时间占主导 |
| 300s 周期、deep-sleep 297s | 0.820 mA | 19.68 mAh | 101.7 天 | 拉长周期最有效 |
| 60s 周期、light-sleep 0.8mA | 4.760 mA | 114.24 mAh | 17.5 天 | 只把睡眠换轻睡，收益有限 |
| 60s 周期、modem-sleep 5mA | 8.750 mA | 210.00 mAh | 9.5 天 | 常连但 CPU 活跃很耗电 |

读法：在这组假设里，**从 60s 改到 300s 周期，续航从 20.7 天变成 101.7 天；而只把 deep-sleep 换成 light-sleep，只从 20.7 天掉到 17.5 天。** 因为 80mA×3s 是 240mA·s，而 57s×0.02mA 只有 1.14mA·s——活动时间比睡眠电流重要一百倍。先优化“醒多久、连几次、重试几次”，再优化睡眠电流。真实设备还要加电池自放电、LDO 静态电流、温度与老化，因此实测续航通常比算出来的短。

## MQTT keepalive 与休眠的配合：不要在 deep-sleep 里等 QoS1 ACK

MQTT 5 规范 §3.1.2.10 规定：Keep Alive 非零时，如果 Broker 在 **1.5 × Keep Alive** 时间内没有收到客户端的任何控制报文，就必须把连接当作网络故障关闭。`PINGREQ`/`PINGRESP` 也是控制报文；keepalive 不是业务心跳，而是 TCP 连接活性检测。

睡眠设备的错误姿势是：

1. 发布一条 QoS 1 消息，不等待 `PUBACK`；
2. 立刻 `esp_deep_sleep_start()`，以为 Broker 会“帮忙送达”；
3. 几小时后醒来，连接已经死了，Broker 可能已经发布 Will，消息也可能只留在发送内存里消失。

正确做法是：

- **在醒着的窗口内完成关键发布并等 `PUBACK`**（带超时），或者先把消息写入持久 spool 再睡；不要指望 deep-sleep 期间任务还会运行。
- 若使用 QoS 1，记住语义是 at-least-once：设备上次收到 `PUBACK` 前掉电，重启后可能重发。消费端用 `(device_id, seq)` 幂等；设备端用持久 `seq` 和 spool，不要每次重启从 0 开始。
- 睡前要么发 `DISCONNECT` 正常断开（不会触发 Will），要么明确需要“异常离线”语义而保留 Will；别让 Broker 误以为设备一直在线。
- 如果设备睡几分钟，**不要把 keepalive 设得比睡眠周期还长然后指望连接活着**：Broker 会在 1.5×keepalive 后清理连接；要么醒来重连（最简单），要么用持久会话 + 合理 `Session Expiry Interval` + MQTT 5 消息过期，避免离线队列无限增长。
- 经验规则（不是协议要求）：在线保活时 keepalive 取预期最大静默间隔的 1/2～1/3；定时深睡设备通常不需要维持长连接，直接“醒来短连接 → 发完/确认 → 正常断开 → 深睡”更可控。

## 掉电可靠性：A/B 分区之外还要防“撕裂”

Ch 20 的 A/B OTA 解决的是**固件镜像**不会启动半新半旧；它不保护配置、业务计数、离线队列和命令执行状态。掉电点要逐个枚举：

| 掉电点 | 可能留下什么 | 恢复策略 |
|---|---|---|
| 写配置页中途 | 半页 / CRC 错的记录 | 双槽 A/B 记录：写非活动槽、`fsync`/`nvs_commit` 后切版本；启动时选最高有效版本 |
| 多个配置字段分多次写 | 新字段配旧字段的“混合状态” | 把一组相关字段编码成**单条带版本+CRC 的记录**，不要分散提交 |
| 发 MQTT QoS1 后、等 ACK 前 | 消息未确认；重发可能重复 | 先写 spool/seq，收到 ACK 再标记完成；服务端按 seq 幂等 |
| 命令执行后、ACK 发出前 | 设备已执行但云端不知 | 持久化 `request_id` 执行结果；重连后重发 ACK；命令按 `request_id` 去重 |
| OTA 下载/校验中 | 不完整镜像 | 下载到非活动分区，校验 hash/签名通过后才切换启动分区 |
| NVS 擦除/提交中 | 页布局不一致，极端时 `ESP_ERR_NVS_NO_FREE_PAGES` | 应用层记录带 CRC/版本；启动处理 NVS 初始化错误；按官方建议评估 `CONFIG_NVS_FLASH_VERIFY_ERASE` |

### NVS 的原子性边界

ESP-IDF NVS 不是“直接覆盖 Flash”：文档描述它是页/条目结构，每条记录带 CRC32；更新字符串/Blob 时通常先写新值，再擦除旧值，`nvs_set_*` 之后还要 `nvs_commit()` 才把缓冲数据提交。它比裸写 Flash 可靠，但仍有两个边界：

1. **一次 `nvs_commit` 不是任意多字段业务事务**：如果你分三次写 `setpoint`、`mode`、`seq`，掉电可能只完成前两次。相关字段必须打包成一个 blob，并在 blob 内自带 `version + seq + crc32`。
2. **NVS 也可能在极端掉电下出问题**：官方文档明确提到意外掉电可能耗尽 NVS 页并让初始化返回 `ESP_ERR_NVS_NO_FREE_PAGES`；某些版本可用 `CONFIG_NVS_FLASH_VERIFY_ERASE` 读回校验擦除结果。产品要有“NVS 初始化失败 → 备份/降级/恢复出厂”的明确路径，不能无限重启。

### WAL 还是双缓冲？

| 方案 | 写入方式 | 掉电恢复 | 适用 |
|---|---|---|---|
| 双缓冲快照 | 两槽固定大小；写非活动槽，完成并提交后切换 generation | 启动选 CRC 正确且 generation 最大的槽 | 配置、少量固定大小状态；实现简单 |
| 追加 WAL | 每条记录 `magic + seq + len + crc + payload` 追加；启动从头重放 | 遇到坏/截断尾部停止，丢弃未完成尾记录 | 离线队列、计数、事件日志；可截断尾部 |
| NVS blob | 应用把状态编码成一个 blob，`nvs_commit` | 依赖 NVS 自身校验 + 应用层 CRC/version | 小配置；注意多字段打包与初始化失败处理 |
| 直接写 / 裸 Flash | 覆盖原位置 | 掉电可能半写、CRC 错、旧值也丢了 | 不用于关键状态 |

## 主机实测：掉电日志与状态恢复

下面用 Go 写一个最小 WAL：每条记录是 `magic(4B) + seq(8B) + len(4B) + crc32(4B) + JSON payload`。`powerLoss()` 模拟四个窗口：写前断电、写页中途撕裂、整页写完但未 `fsync`（最坏情况下丢失）、`fsync` 提交后断电。`replay()` 从日志头重放，遇到截断/坏 CRC 就停在最后一条有效记录。

```go
package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"math/rand"
)

const magic uint32 = 0x57414c31 // "WAL1"

type State struct {
	Counter  uint64 `json:"counter"`
	Setpoint int    `json:"setpoint"`
	Mode     string `json:"mode"`
}

var oldState = State{Counter: 10, Setpoint: 22, Mode: "eco"}

func encode(seq uint64, st State) []byte {
	payload, err := json.Marshal(st)
	if err != nil {
		panic(err)
	}
	buf := make([]byte, 20+len(payload))
	binary.BigEndian.PutUint32(buf[0:4], magic)
	binary.BigEndian.PutUint64(buf[4:12], seq)
	binary.BigEndian.PutUint32(buf[12:16], uint32(len(payload)))
	binary.BigEndian.PutUint32(buf[16:20], crc32.ChecksumIEEE(payload))
	copy(buf[20:], payload)
	return buf
}

// Replay 从头扫描有效记录；遇到截断/坏 CRC 记录即停止，并返回被丢弃的尾部字节数。
func replay(log []byte) (State, int, int) {
	var st State
	valid, pos := 0, 0
	for pos < len(log) {
		if len(log)-pos < 20 {
			break
		}
		if binary.BigEndian.Uint32(log[pos:pos+4]) != magic {
			break
		}
		seq := binary.BigEndian.Uint64(log[pos+4 : pos+12])
		n := int(binary.BigEndian.Uint32(log[pos+12 : pos+16]))
		if n < 2 || n > 4096 || pos+20+n > len(log) {
			break
		}
		payload := log[pos+20 : pos+20+n]
		sum := binary.BigEndian.Uint32(log[pos+16 : pos+20])
		if crc32.ChecksumIEEE(payload) != sum {
			break
		}
		var next State
		if json.Unmarshal(payload, &next) != nil {
			break
		}
		st = next
		if seq != uint64(valid) {
			break
		}
		valid++
		pos += 20 + n
	}
	return st, valid, len(log) - pos
}

// powerLoss 模拟 flash 写与 fsync 的四个掉电窗口，返回掉电后的“持久镜像”。
func powerLoss(log []byte, rec []byte, window string, cut int) []byte {
	out := append([]byte(nil), log...)
	switch window {
	case "before_write":
		return out
	case "torn_page":
		if cut >= len(rec) {
			cut = len(rec) - 1
		}
		return append(out, rec[:cut]...)
	case "before_commit": // 页已写完但未 fsync；最坏情况下整页丢失
		return out
	default: // after_commit
		return append(out, rec...)
	}
}

func main() {
	rng := rand.New(rand.NewSource(42))
	windows := []string{"before_write", "torn_page", "before_commit", "after_commit"}
	base := encode(0, oldState)
	base = append(base, encode(1, State{Counter: 11, Setpoint: 23, Mode: "eco"})...)
	base = append(base, encode(2, State{Counter: 12, Setpoint: 24, Mode: "eco"})...)
	old, oldValid, _ := replay(base)
	if oldValid != 3 || old != (State{Counter: 12, Setpoint: 24, Mode: "eco"}) {
		panic("bad fixture")
	}

	counts := map[string]int{}
	var sampleTorn []string
	var sampleNew string
	for i := 0; i < 2000; i++ {
		next := State{Counter: 13 + uint64(i), Setpoint: 24 + i%3, Mode: "normal"}
		rec := encode(3, next)
		w := windows[rng.Intn(len(windows))]
		cut := 1 + rng.Intn(len(rec)) // 含 1 字节到整页边界
		log := powerLoss(base, rec, w, cut)
		got, valid, dropped := replay(log)
		counts[w]++
		if w == "after_commit" {
			if got != next || valid != 4 || dropped != 0 {
				panic(fmt.Sprintf("after_commit mismatch i=%d got=%+v valid=%d drop=%d", i, got, valid, dropped))
			}
			if sampleNew == "" {
				sampleNew = fmt.Sprintf("valid=%d dropped_tail=%dB state=%+v", valid, dropped, got)
			}
			continue
		}
		if got != old || valid != 3 {
			panic(fmt.Sprintf("%s mismatch i=%d got=%+v valid=%d drop=%d", w, i, got, valid, dropped))
		}
		if w == "torn_page" && len(sampleTorn) < 2 {
			sampleTorn = append(sampleTorn, fmt.Sprintf("cut=%d/%d valid=%d dropped_tail=%dB state=%+v", cut, len(rec), valid, dropped, got))
		}
	}
	fmt.Printf("trials=2000\n")
	fmt.Printf("windows: before_write=%d torn_page=%d before_commit=%d after_commit=%d\n",
		counts["before_write"], counts["torn_page"], counts["before_commit"], counts["after_commit"])
	fmt.Printf("uncommitted_recovered_old=%d\n", counts["before_write"]+counts["torn_page"]+counts["before_commit"])
	fmt.Printf("committed_recovered_new=%d\n", counts["after_commit"])
	fmt.Printf("old_state=%+v\n", old)
	for _, s := range sampleTorn {
		fmt.Println("sample_torn_page " + s)
	}
	fmt.Println("sample_after_commit " + sampleNew)
}
```

运行（在 scratch 目录，不改课程目录；本机 Go 1.26.8 实测）：

```bash
go mod init iotlab/ch21 && go run .
```

```text
trials=2000
windows: before_write=479 torn_page=488 before_commit=534 after_commit=499
uncommitted_recovered_old=1501
committed_recovered_new=499
old_state={Counter:12 Setpoint:24 Mode:eco}
sample_torn_page cut=12/64 valid=3 dropped_tail=12B state={Counter:12 Setpoint:24 Mode:eco}
sample_torn_page cut=9/64 valid=3 dropped_tail=9B state={Counter:12 Setpoint:24 Mode:eco}
sample_after_commit valid=4 dropped_tail=0B state={Counter:15 Setpoint:26 Mode:normal}
```

结果的含义：499 次 `after_commit` 全部恢复到新状态；其余 1501 次（写前/撕裂/未提交）全部恢复到旧状态，说明“未提交的尾部不参与业务状态”这一不变量成立。这个模拟验证的是**协议/恢复逻辑**，不能代替 ESP32 Flash 控制器和 NVS 的真实掉电测试；实板上要配合继电器反复切电并用 `esp_reset_reason()`/CRC 日志统计。

## 底层机制：看门狗、Brownout、RTC memory 与自恢复状态机

### TWDT 与 IWDT：两种“卡死检测”

| 看门狗 | 监控对象 | 触发原因 | 处理思路 |
|---|---|---|---|
| TWDT（Task Watchdog） | 任务是否按时喂狗；可监控 idle 任务 | 任务阻塞/忙等/死锁，长期不让出 CPU | 只有真正推进工作的任务负责喂狗；不要把喂狗塞到独立高优先级定时器里 |
| IWDT（Interrupt Watchdog） | 中断是否长时间关闭 / 中断处理是否跑太久 | ISR 里死循环、关中断过久、Flash 操作阻塞过久 | ISR 短小、`IRAM_ATTR`、避免在中断上下文打日志/做重活 |

ESP-IDF 的 TWDT 配置与订阅（guided，需 ESP-IDF 环境）：

```c
#include "esp_task_wdt.h"

void watchdog_init(void) {
    esp_task_wdt_config_t cfg = {
        .timeout_ms = 5000,      // 覆盖最坏阻塞；不是越短越好
        .idle_core_mask = 0,     // 0 表示不默认订阅 idle 任务；按产品策略调整
        .trigger_panic = true,   // 超时 panic，留下调用栈/复位原因
    };
    esp_err_t err = esp_task_wdt_reconfigure(&cfg);
    if (err == ESP_ERR_INVALID_STATE) {
        err = esp_task_wdt_init(&cfg);
    }
    ESP_ERROR_CHECK(err);
    ESP_ERROR_CHECK(esp_task_wdt_add(NULL)); // 订阅当前任务
    // 长循环/长阻塞里按实际进度调用 ESP_ERROR_CHECK(esp_task_wdt_reset());
}
```

看门狗不能修复数据损坏，它只负责把“卡死”变成可诊断的复位。喂狗必须绑定到**业务进展**：例如每处理完一批传感器数据喂一次，而不是开一个定时器无脑喂。

### Brownout 与复位原因

电源在射频发射峰值、电池低温或线缆压降时可能瞬间跌落，触发 Brownout reset。固件启动时读 `esp_reset_reason()`：看到 `ESP_RST_BROWNOUT` 时应记录计数/日志、检查供电与去耦，**不要把它当成普通深睡唤醒继续跑**。Brownout 检测阈值与配置随芯片/ESP-IDF 版本变化，选型和验证以对应芯片 datasheet 与实测为准。软件上能做的是：关键写操作前检查电压（若有 ADC/PMIC）、使用足够 bulk 电容、避免在低电压时开始 OTA/Flash 擦除，并把掉电恢复设计成幂等。

### RTC memory：能扛 deep-sleep，扛不了断电

`RTC_DATA_ATTR` 变量放在 RTC 慢速内存，deep-sleep 期间保持，唤醒后可直接读取；但**真正断电（拔电池）会清零或变成未初始化值**。因此：

- RTC memory 适合 `boot_count`、`last_wake_reason`、小型“刚才是否完成发送”标记；
- 关键业务计数/序号/离线队列仍需落 NVS/Flash，启动时与 RTC 值对账；
- RTC memory 容量有限，不要塞大缓冲；不要把 `malloc` 得到的指针当成跨 sleep 有效。

### 上电/唤醒自恢复状态机

```text
上电/复位
   │
   ├─ 读 esp_reset_reason() → brownout? panic? poweron?
   ├─ 读 RTC_DATA_ATTR（仅 deep-sleep 保留）
   ├─ 初始化 NVS/Flash；失败则按策略备份/降级/恢复出厂
   ├─ 读配置 A/B 槽（CRC+version）→ 取最高有效版本
   ├─ 重放 WAL / 检查 spool 尾部 → 截断坏尾、保留有效记录
   ├─ 检查 OTA 分区状态 → 校验未完成镜像，必要时回滚
   ├─ 连 Wi-Fi/MQTT → 先补发 spool（按 seq 幂等）→ 等 PUBACK/ack
   ├─ 执行业务采集/命令 → 持久化结果 → 正常 DISCONNECT
   └─ 设置唤醒源 → deep-sleep
```

这个状态机的关键不是“启动时多检查几项”，而是**每一步都定义“最坏掉电点”**：比如补发第 5 条时掉电，下次启动必须从第 5 条重发而不是从第 1 条或第 6 条开始；重发第 5 条产生重复时，云端必须按 `(device_id, seq)` 去重。

## 进一步用法

- **把 spool 做成有界环形队列**：容量 256/1024 条、每条带 `seq + crc + 长度`；满了以后明确选择“丢最旧”还是“停止采样”，并上报 `drop_count`。离线缓存不是越大越好，Flash 写放大和启动重放时间也是成本。
- **把发送、持久化、确认拆成三段**：`采集 → 写 spool（fsync/commit）→ MQTT publish（QoS1）→ 收到 PUBACK → 标记已发送/截断 spool`。三段之间任何一步掉电，恢复逻辑都能从最后一条有效记录继续。
- **配置版本用单调递增 generation**：A/B 槽写完后才切换；不要用“时间戳最新”判断，设备时钟可能倒退。校验失败回退旧槽，而不是把两个槽各取一半。
- **OTA 与业务状态分开**：OTA 镜像校验、启动分区切换属于 Ch 20；业务 spool/NVS 不应因 OTA 切换而丢失，版本迁移要能识别旧格式并升级。
- **测量而不是猜**：用功率分析仪/INA219 之类测每次 wake 的能量、Wi-Fi 重连次数、TLS 握手耗时；把 active 时间砍掉 20%，往往比把 deep-sleep 从 20µA 降到 10µA 更值钱。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用情境 |
|---|---|---|---|
| Modem-sleep 常连 | 低延迟、TCP 不断 | CPU 仍耗电；长周期仍不省 | 市电供电、需秒级命令 |
| Light-sleep | 唤醒快、RAM/连接可保留 | 仍需部分电源域；深睡收益更大 | 秒级周期、要保留上下文 |
| Deep-sleep | 睡眠电流最低、状态简单 | 唤醒重启、连接/堆全丢 | 分钟级周期的电池传感器 |
| 追加 WAL | 恢复简单、可重放、支持历史 | 日志会增长、需截断/压缩 | 离线队列、事件/计数 |
| 双缓冲快照 | 固定空间、启动快 | 只能保存最新状态、写入两槽 | 配置、标定参数 |
| NVS blob + 应用 CRC | 使用 ESP-IDF 现成存储 | 多字段不自动原子；可能需要处理初始化失败 | 小配置、设备身份/校准 |
| 等到 QoS1 PUBACK 再睡 | 消息语义清楚、可重试 | 活动时间增加；网络差时拖长唤醒 | 重要遥测/命令回执 |
| 先落 spool 再睡 | 唤醒窗口短、抗弱网 | 需要 seq 幂等与恢复逻辑 | 高频/弱网遥测 |

## 踩雷集锦

1. **错误直觉：deep-sleep 醒来后堆里的缓冲区和全局队列还在。**
   实际：deep-sleep 唤醒是 reset-like 重启，普通 RAM、堆、任务、socket、TLS 状态都丢了；只有 RTC 慢速内存中的 `RTC_DATA_ATTR` 等保留。醒来后必须从 NVS/Flash 重建状态，不能解引用睡前保存的指针。
2. **错误直觉：把计数变量声明成普通全局变量，或以为 `RTC_DATA_ATTR` 能扛拔电池。**
   实际：普通全局变量在深睡后重新初始化；`RTC_DATA_ATTR` 只扛 deep-sleep，真正断电会丢。关键计数要同时写 NVS/Flash 并在启动时与 RTC 值对账。
3. **错误直觉：NVS 有 CRC，所以一次 `nvs_commit` 里随便写多个 key 也原子。**
   实际：NVS 能处理单条记录/页的校验与复制写，但多次 `nvs_set_*` 构成的业务事务仍可能只完成一部分；极端掉电还可能导致 `ESP_ERR_NVS_NO_FREE_PAGES`。相关字段应打包成带 version+CRC 的单条记录，并处理初始化失败。
4. **错误直觉：keepalive 设成 300 秒，设备睡 10 分钟醒来还连着。**
   实际：Broker 在 1.5×keepalive 没收到控制报文就断开（规范 §3.1.2.10）；设备休眠时不会发 `PINGREQ`。定时深睡设备应醒来重连、正常断开或使用持久会话/过期策略，别假设 TCP 会等你。
5. **错误直觉：发完 QoS1 就可以马上 deep-sleep，等下次醒来再收 ACK。**
   实际：deep-sleep 后任务和网络栈都不再运行，未确认消息可能只在 RAM 中丢失；下次启动会从零开始。必须在醒着时等 `PUBACK`，或先写持久 spool 再睡并保证重发幂等。
6. **错误直觉：看门狗只要能定期喂就行，喂狗放独立定时器最省事。**
   实际：独立喂狗会掩盖主任务死锁，让设备永远不复位；喂狗要绑定真实业务进展，超时值要覆盖最坏阻塞而不是随便设 1 秒。

## 进阶：再往深一层

- **电源门控与漏电**：GPIO 悬空、上拉电阻、传感器未断电、Flash 未进 deep power-down 都可能吃掉几十到几百微安；设计原理图时就给外设加可控电源开关，并在软件里明确上下电顺序。
- **写放大与寿命**：每条遥测都写 Flash 会快速耗尽擦写寿命；把多条记录批量提交、使用环形日志、只在确认后截断，并关注 NVS 的页回收/磨损均衡。
- **时基与单调时钟**：设备睡眠期间 `time()` 可能被 NTP 校正跳变；超时/周期用单调毫秒计数，业务时间戳标明来源。RTC timer 的精度受慢时钟源影响，长周期要实测漂移。
- **掉电注入测试**：在实板上用继电器随机切电，统计“掉电点 × 结果”矩阵；至少覆盖写页中、提交前后、OTA 切换、MQTT 等 ACK 四个窗口，并断言启动后 CRC/版本/状态一致。

## 动手练习

1. 把本章 WAL 的 `before_commit` 改成“50% 概率整页已落盘、50% 丢失”，验证恢复结果仍只会是旧状态或新状态，不能出现半状态。
2. 给 `replay` 增加“截断坏尾”函数：恢复后把日志截断到最后一个有效记录末尾，再追加新记录；连续跑 1000 轮验证日志不会无限保留坏尾。
3. 在 `powerLoss` 中加入 `corrupt_crc` 窗口（写入完整但翻转一个比特），验证 CRC 能拒绝该记录，而不是把坏数据当新状态。
4. 用同一思路写一个双缓冲版本（A/B 两槽、generation、CRC），对比 WAL 与双缓冲的代码量和恢复结果。
5. （guided，需 ESP32）在实板上记录 `esp_reset_reason()` 与 `esp_sleep_get_wakeup_cause()`，用继电器切电 100 次，统计 brownout 次数与 RTC 计数丢失情况。

## 本章重点整理

- 低功耗先优化**活动时间/连接次数/重试**，再优化睡眠电流；用占空比公式和明确假设算预算，不靠标称微安猜。
- deep-sleep 是 reset-like：普通 RAM/堆/TCP 全丢；`RTC_DATA_ATTR` 只扛 deep-sleep，扛不了真正断电。
- MQTT keepalive 由 Broker 按 1.5× 超时断开；深睡设备不要等 QoS1 ACK，必须醒着确认或先持久化再幂等重发。
- A/B OTA 保护固件，不保护业务配置/队列；配置用单条 `version+CRC` 记录或双缓冲，队列用带 CRC 的 WAL。
- NVS 有校验和复制写，但多 key 业务事务不自动原子，且极端掉电可能耗尽页；必须处理初始化失败。
- TWDT 监控任务进展，IWDT 监控中断关闭；Brownout 通过 `esp_reset_reason()` 识别；自恢复状态机要逐点枚举掉电窗口。

## 自我检核

- [ ] 能画出一次“唤醒 → 采集 → 发布 → 等 ACK → 落盘 → 深睡”的时间轴，并指出每个掉电点的恢复结果
- [ ] 能用占空比公式算出一个 60s/300s 周期的平均电流与理论续航，并说明哪些数字是假设
- [ ] 能解释 deep-sleep、light-sleep、modem-sleep 的保留域差异，以及为什么 deep-sleep 后不能依赖堆状态
- [ ] 能说出 MQTT keepalive 的 1.5× 规则，并给出两种正确的深睡设备连接策略
- [ ] 能区分 NVS、WAL、双缓冲分别保护什么问题，以及 `RTC_DATA_ATTR` 的边界
- [ ] 能说出 TWDT/IWDT 的监控对象，以及为什么喂狗不能脱离业务进展

## 延伸阅读

- **[ESP-IDF — Sleep Modes](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/sleep_modes.html)**
  - **读哪里**：Sleep Modes、Wakeup Sources（Timer / ext0 / ext1 / GPIO / Touchpad）、Power-down Options、Checking Sleep Wakeup Cause；
  - **学什么**：各睡眠模式保留哪些电源域、唤醒源约束与 `esp_sleep_pd_config()` 的取舍；
  - **关联**：本章模式对比、唤醒源表与 guided 深睡骨架。
- **[ESP-IDF — Non-Volatile Storage Library](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/storage/nvs_flash.html)**
  - **读哪里**：Internals（页/条目/CRC32 结构）、`nvs_set_blob`、`nvs_commit`、关于 `ESP_ERR_NVS_NO_FREE_PAGES` 与 `CONFIG_NVS_FLASH_VERIFY_ERASE` 的说明；
  - **学什么**：NVS 的复制写与掉电边界，为什么多字段业务状态仍需应用层 CRC/version；
  - **关联**：本章“NVS 的原子性边界”与掉电点表。
- **[ESP-IDF — Watchdogs](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/wdts.html)**
  - **读哪里**：Hardware Watchdog Timers、Interrupt Watchdog Timer (IWDT)、Task Watchdog Timer (TWDT)、Timeout Stages、API Reference；
  - **学什么**：TWDT 与 IWDT 的分工、`esp_task_wdt_config_t`/reconfigure 用法、超时后为什么 panic；
  - **关联**：本章 TWDT guided 代码与看门狗踩雷。
- **[MQTT Version 5.0 — OASIS Standard](https://docs.oasis-open.org/mqtt/mqtt/v5.0/os/mqtt-v5.0-os.html)**
  - **读哪里**：§3.1.2.10 Keep Alive（1.5 倍超时与 `PINGREQ`）、§3.1.2.11.2 Session Expiry Interval、§3.3 QoS；
  - **学什么**：保活与离线会话的协议语义，避免“睡一觉连接其实早被 Broker 断开”；
  - **关联**：本章 MQTT keepalive 与休眠策略。
- **[ESP-IDF — Power Management](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/power_management.html)**
  - **读哪里**：Power Management 与所用模块 datasheet 的电流曲线、TX 峰值条件；
  - **学什么**：把假设电流替换为实测曲线，理解 TX 峰值、LDO/电池内阻与 Brownout；
  - **关联**：本章功耗预算与 Brownout 段落。

→ [Ch 22 设备端测试：HIL、仿真器与协议一致性](./22-device-testing-hil.md)
