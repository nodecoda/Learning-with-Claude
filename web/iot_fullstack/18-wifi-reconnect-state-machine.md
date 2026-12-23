# Ch 18 — Wi-Fi/BLE 联网与重连状态机

> **目标**：把“调 `esp_wifi_connect()` 直到成功”改造成可解释、可观测的联网状态机——区分认证失败/AP 不可达/信号弱/DHCP 超时，使用指数退避+抖动，连续失败后进入 `FAILED` 等待重新配网；理解 BLE 与 SoftAP 配网、Wi-Fi/BLE 共存，并用主机模拟器验证每条迁移。

> **环境**：Ubuntu 26.04 x86_64，Python 3.14.4；ESP-IDF v5.5 文档/API 核对。**本机没有 ESP-IDF 与 ESP32 实板**，所有固件代码均标 `guided（需要 ESP-IDF 环境 + ESP32 开发板）`，未在本机编译，也不伪造编译输出。主机模拟器输出为 2026-12-23 实测。

## 为什么需要这个？

把设备连上 Wi-Fi，看起来只是 SSID + 密码。真正上量后，以下几个问题会同时出现：

- **失败原因不同，处理方式完全不同**：密码错了重试一万次也没用；AP 暂时断电应该等一会儿再扫；DHCP 服务器没响应要重置链路；信号弱应换 AP 或换位置。全部当成“失败就重连”会把可诊断问题变成不可诊断。
- **无退避的重连会打爆 AP**：每台设备在 `WIFI_EVENT_STA_DISCONNECTED` 里直接 `esp_wifi_connect()`，形成毫秒级重连循环；几十台设备就能把 AP 的认证/关联表打满，电池也很快耗尽。
- **“关联成功”不等于“能通信”**：802.11 关联完成时还没有 IP。此时就打开 MQTT/TCP socket，会得到 DNS 失败或 `ENETUNREACH`；必须等 `IP_EVENT_STA_GOT_IP`。
- **配网方式影响产品形态**：没有屏幕/按键的设备怎么拿 SSID 和密码？BLE 配网和 SoftAP 配网在手机权限、用户体验、无线路由、功耗和安全性上完全不同。
- **Wi-Fi 与 BLE 共用一个 2.4 GHz 射频**：同时开 BLE 广播/连接和 Wi-Fi 扫描/连接，需要软件共存配置，否则 BLE 扫描会被打断、Wi-Fi 重连延迟飙升。


## 先建立直觉

把联网过程想成一个有明确站点的**换乘流程**：你在站外（OFF），先看站牌有没有目标线路（SCANNING），有车才上车（CONNECTING），车到站且拿到座位号（IP）才算到达（CONNECTED）；车坏了先等一会儿再排队（BACKOFF），连续失败太多次就停在“请重新买票”（FAILED），而不是在站台无限乱跑。

```
                    scan found AP                GOT_IP (DHCP 完成)
  OFF ──────► SCANNING ───────────► CONNECTING ─────────────────────► CONNECTED
               ▲   │                     │  ▲                              │
               │   │ NO_AP_FOUND         │  │ assoc ok, 等待 DHCP          │ disconnect
               │   ▼                     ▼  │                              │ (reason/rssi)
               │ BACKOFF ◄──── auth/handshake/DHCP 超时 ◄──────────────────┘
               │   │
               └───┘ timer 到期，attempt+1，delay = jitter(base * 2^n)
     attempts >= max 或 auth_fails >= 3 ────────────────► FAILED（等待重新配网/人工恢复）
```

先记住三条不变量：

1. **只有 `IP_EVENT_STA_GOT_IP` 才能进入 `CONNECTED`**；`WIFI_EVENT_STA_CONNECTED` 只是“关联成功，仍在 CONNECTING”。
2. **不是所有断线都走同一条路**：认证失败累计到阈值直接 `FAILED`；AP 不可达、信号弱、DHCP 超时按不同策略退避。
3. **`FAILED` 不是崩溃**：它是“需要外部动作”的终态——重新配网、恢复 AP、或人工按键 reset。设备不会在这里偷偷无限重试。

> 如果你对 FreeRTOS 事件循环、队列和定时器还不熟，先回看 [Ch 17 — ESP-IDF 与 FreeRTOS 任务模型](./17-esp-idf-freertos-tasks.md) 的“任务间通信”一节。

## 状态与断线原因分类

状态机只有六个状态，含义必须钉死：

| 状态 | 含义 | 进入条件 | 离开动作 |
|---|---|---|---|
| `OFF` | 射频关闭或用户主动断开 | `esp_wifi_stop()` / 用户关闭联网 | 收到 `start()` → `SCANNING` |
| `SCANNING` | 扫描目标 AP | 启动、退避结束、重试 | 找到 AP → `CONNECTING`；找不到 → `BACKOFF` |
| `CONNECTING` | 认证/关联/等待 DHCP | 发起 `esp_wifi_connect()` | 拿到 IP → `CONNECTED`；失败 → `BACKOFF` |
| `CONNECTED` | 链路 + IP 均就绪 | `IP_EVENT_STA_GOT_IP` | 断线 → `BACKOFF`；用户关闭 → `OFF` |
| `BACKOFF` | 等待退避定时器 | 任一失败 | 定时器到期 → `SCANNING`；达上限 → `FAILED` |
| `FAILED` | 需要重新配网或人工恢复 | 连续失败 / 连续认证失败 | 重新配网成功 → `OFF` 后重新启动 |

断线原因来自 `WIFI_EVENT_STA_DISCONNECTED` 的 `wifi_event_sta_disconnected_t`（字段 `reason`、`rssi`）。ESP-IDF v5.5 的 `esp_wifi_types_generic.h` 定义了这些常用值：

| 分类 | 典型 reason | 含义 | 策略 |
|---|---|---|---|
| 认证失败 | `WIFI_REASON_AUTH_FAIL`(202)、`WIFI_REASON_4WAY_HANDSHAKE_TIMEOUT`(15)、`WIFI_REASON_HANDSHAKE_TIMEOUT`(204)、`WIFI_REASON_CONNECTION_FAIL`(205) | 密码错、握手失败、AP 拒绝 | 累计 `auth_fails`；≥3 次直接 `FAILED`（提示重新配网） |
| AP 不可达 | `WIFI_REASON_NO_AP_FOUND`(201)、`WIFI_REASON_NO_AP_FOUND_IN_RSSI_THRESHOLD`(212) | 扫不到目标 SSID / 信号低于阈值 | 重新扫描 + 较长退避 |
| 信号弱 | `WIFI_REASON_BEACON_TIMEOUT`(200) 或 `rssi < -80` | 丢 beacon、边缘信号 | 重连，优先考虑换 BSSID/AP |
| DHCP 超时 | 关联成功但 N 秒内无 `GOT_IP`，或 `IP_EVENT_STA_LOST_IP` | AP 没分配地址、DHCP 池耗尽 | 断开链路 + 退避，先重置 DHCP 状态 |
| 常规断开 | `WIFI_REASON_AP_INITIATED`(47)、`WIFI_REASON_ASSOC_LEAVE`(8)、`WIFI_REASON_AUTH_EXPIRE`(2) | AP 重启、去认证、租约到期 | 正常退避重连，不需要重新配网 |

**退避公式**用“指数上限 + 抖动”：

```
ceiling = min(cap, base * 2^attempt)        # base=1s, cap=60s
delay   = ceiling/2 + rand(0, ceiling/2)    # equal jitter
```

为什么不是固定 1 秒？因为 100 台设备会永远同步重试。为什么不是纯随机？随机范围固定，收敛速度慢，也没有“越失败越慢”的压力。为什么用 equal jitter？它保证最短等待不低于上限的一半，又让同批设备分散开；另一个常见选择是 full jitter（`rand(0, ceiling)`），代价是偶尔会很快重试。`attempt` 只在“连续失败”期间增长，拿到 IP 后立即清零。

## 主机模拟：跑通状态机

下面这个 Python 模拟器用**逻辑时钟**（不真正 sleep）驱动同一个状态机，并把空口结果做成可注入的 `ok/fail` 事件，方便在主机上验证边界。它不模拟射频时序，只验证状态迁移、原因分类与退避计算。

```python
#!/usr/bin/env python3
"""Ch 18 Wi-Fi 状态机主机模拟（逻辑时钟 + 可注入链路结果）。"""
import random
REASON = {2: "AUTH_EXPIRE", 15: "4WAY_HANDSHAKE_TIMEOUT", 47: "AP_INITIATED",
          200: "BEACON_TIMEOUT", 201: "NO_AP_FOUND", 202: "AUTH_FAIL",
          203: "ASSOC_FAIL", 204: "HANDSHAKE_TIMEOUT", 205: "CONNECTION_FAIL"}
OFF, SCANNING, CONNECTING, CONNECTED, BACKOFF, FAILED = (
    "OFF", "SCANNING", "CONNECTING", "CONNECTED", "BACKOFF", "FAILED")
def classify(reason, rssi):
    if reason in (202, 15, 204, 205): return "AUTH_FAIL"
    if reason in (201, 212): return "AP_NOT_FOUND"
    if reason == 200 or rssi < -80: return "WEAK_SIGNAL"
    return "OTHER"
def ok(stay_ms=None, rssi=-60, drop_reason=None):
    return {"kind": "ok", "stay_ms": stay_ms, "rssi": rssi, "drop_reason": drop_reason}
def fail(kind, rssi=-70):
    return {"kind": kind, "rssi": rssi}
class WifiFSM:
    def __init__(self, rng, base_ms=1000, cap_ms=60000, max_attempts=6, auth_limit=3):
        self.rng, self.t, self.state = rng, 0, OFF
        self.base_ms, self.cap_ms = base_ms, cap_ms
        self.max_attempts, self.auth_limit = max_attempts, auth_limit
        self.attempts = self.auth_fails = 0
        self.log = []
    def emit(self, msg):
        self.log.append(f"t={self.t:6d}ms {self.state:10s} {msg}")
    def go(self, new, note):
        self.emit(f"-> {new:10s} {note}")
        self.state = new
    def backoff_and_wait(self):
        ceiling = min(self.cap_ms, self.base_ms * (2 ** self.attempts))
        half = ceiling // 2
        d = half + self.rng.randint(0, ceiling - half)   # equal jitter
        self.go(BACKOFF, f"attempt={self.attempts} delay={d}ms")
        self.t += d
        self.emit("timer expired")
        self.go(SCANNING, "retry")
    def run(self, outcomes, stop_after=1):
        self.go(SCANNING, "start() 触发首次扫描")
        connected = 0
        for o in outcomes:
            self.t += 150
            self.emit("scan: " + ("no target AP" if o["kind"] == "no_ap" else "AP found (iotlab-ap)"))
            if o["kind"] == "no_ap":
                self.emit("disconnect reason=201(NO_AP_FOUND) rssi=-95 class=AP_NOT_FOUND")
                self.attempts += 1
                if self.attempts >= self.max_attempts:
                    self.go(FAILED, f"attempts={self.attempts} >= {self.max_attempts}, 需重新配网"); break
                self.backoff_and_wait(); continue
            self.go(CONNECTING, "esp_wifi_connect()")
            self.t += 300
            if o["kind"] == "auth_fail":
                self.attempts += 1; self.auth_fails += 1
                self.emit(f"disconnect reason=202(AUTH_FAIL) rssi={o['rssi']} class=AUTH_FAIL")
                if self.auth_fails >= self.auth_limit:
                    self.go(FAILED, f"auth_fails={self.auth_fails}, 凭据疑似错误，停止重试"); break
                self.backoff_and_wait(); continue
            self.emit("associated, waiting for DHCP (仍属 CONNECTING)")
            self.t += 300
            if o["kind"] == "dhcp_timeout":
                self.attempts += 1; self.t += 3000
                self.emit("DHCP timeout after 3000ms -> class=DHCP_TIMEOUT")
                self.backoff_and_wait(); continue
            self.go(CONNECTED, f"GOT_IP 192.168.1.{40 + connected} (rssi={o['rssi']})")
            self.attempts = self.auth_fails = 0
            connected += 1
            if connected >= stop_after and o["stay_ms"] is None:
                break
            self.t += o["stay_ms"]
            reason = o["drop_reason"]
            if reason is not None and connected < stop_after:
                self.attempts += 1
                self.emit(f"disconnect reason={reason}({REASON.get(reason)}) rssi={o['rssi']} "
                          f"class={classify(reason, o['rssi'])}")
                self.backoff_and_wait()
        return self.log
def show(title, fsm, outcomes, stop_after=1):
    print(f"=== {title} ===")
    for line in fsm.run(outcomes, stop_after): print(line)
    print()
show("场景 1：单次断线 -> 重连成功", WifiFSM(random.Random(7)), [
    ok(stay_ms=2000, rssi=-78, drop_reason=200), ok(rssi=-62)], stop_after=2)
show("场景 2：连续失败（AP 不可达 / DHCP 超时 / 认证失败）后恢复", WifiFSM(random.Random(11)), [
    fail("no_ap"), fail("dhcp_timeout"), fail("auth_fail", rssi=-75), ok(rssi=-65)])
show("场景 3：AP 不可达 -> 连续 4 次失败进入 FAILED", WifiFSM(random.Random(3), max_attempts=4), [
    fail("no_ap")] * 4)
show("场景 4：认证连续失败 3 次 -> FAILED（需重新配网）", WifiFSM(random.Random(5), max_attempts=10), [
    fail("auth_fail")] * 3)
rng, devices, attempt, cap = random.Random(42), 8, 4, 60000
ceiling = min(cap, 1000 * (2 ** attempt))
half = ceiling // 2
no_jitter = [ceiling] * devices
jitter = [half + rng.randint(0, ceiling - half) for _ in range(devices)]
def max_bucket(xs, width=500):
    b = {}
    for x in xs: b[x // width] = b.get(x // width, 0) + 1
    return max(b.values())
print("=== 抖动统计：8 台设备，attempt=4，cap=16s ===")
print(f"无抖动      : min={min(no_jitter)}ms max={max(no_jitter)}ms spread=0ms "
      f"max_same_500ms_bucket={max_bucket(no_jitter)}")
print(f"equal jitter: min={min(jitter)}ms max={max(jitter)}ms "
      f"spread={max(jitter)-min(jitter)}ms max_same_500ms_bucket={max_bucket(jitter)}")
print(f"样本: {sorted(jitter)}")
```

真实输出（`python3 sim_ch18.py` 节选，省略场景 4；2026-12-23 本机实测）：

```text
=== 场景 1：单次断线 -> 重连成功 ===
t=     0ms OFF        -> SCANNING   start() 触发首次扫描
t=   150ms SCANNING   scan: AP found (iotlab-ap)
t=   150ms SCANNING   -> CONNECTING esp_wifi_connect()
t=   450ms CONNECTING associated, waiting for DHCP (仍属 CONNECTING)
t=   750ms CONNECTING -> CONNECTED  GOT_IP 192.168.1.40 (rssi=-78)
t=  2750ms CONNECTED  disconnect reason=200(BEACON_TIMEOUT) rssi=-78 class=WEAK_SIGNAL
t=  2750ms CONNECTED  -> BACKOFF    attempt=1 delay=1331ms
t=  4081ms BACKOFF    timer expired
t=  4081ms BACKOFF    -> SCANNING   retry
t=  4231ms SCANNING   scan: AP found (iotlab-ap)
t=  4231ms SCANNING   -> CONNECTING esp_wifi_connect()
t=  4531ms CONNECTING associated, waiting for DHCP (仍属 CONNECTING)
t=  4831ms CONNECTING -> CONNECTED  GOT_IP 192.168.1.41 (rssi=-62)

=== 场景 2：连续失败（AP 不可达 / DHCP 超时 / 认证失败）后恢复 ===
t=     0ms OFF        -> SCANNING   start() 触发首次扫描
t=   150ms SCANNING   scan: no target AP
t=   150ms SCANNING   disconnect reason=201(NO_AP_FOUND) rssi=-95 class=AP_NOT_FOUND
t=   150ms SCANNING   -> BACKOFF    attempt=1 delay=1463ms
t=  1613ms BACKOFF    timer expired
t=  1613ms BACKOFF    -> SCANNING   retry
t=  1763ms SCANNING   scan: AP found (iotlab-ap)
t=  1763ms SCANNING   -> CONNECTING esp_wifi_connect()
t=  2063ms CONNECTING associated, waiting for DHCP (仍属 CONNECTING)
t=  5363ms CONNECTING DHCP timeout after 3000ms -> class=DHCP_TIMEOUT
t=  5363ms CONNECTING -> BACKOFF    attempt=2 delay=3773ms
t=  9136ms BACKOFF    timer expired
t=  9136ms BACKOFF    -> SCANNING   retry
t=  9286ms SCANNING   scan: AP found (iotlab-ap)
t=  9286ms SCANNING   -> CONNECTING esp_wifi_connect()
t=  9586ms CONNECTING disconnect reason=202(AUTH_FAIL) rssi=-75 class=AUTH_FAIL
t=  9586ms CONNECTING -> BACKOFF    attempt=3 delay=6292ms
t= 15878ms BACKOFF    timer expired
t= 15878ms BACKOFF    -> SCANNING   retry
t= 16028ms SCANNING   scan: AP found (iotlab-ap)
t= 16028ms SCANNING   -> CONNECTING esp_wifi_connect()
t= 16328ms CONNECTING associated, waiting for DHCP (仍属 CONNECTING)
t= 16628ms CONNECTING -> CONNECTED  GOT_IP 192.168.1.40 (rssi=-65)

=== 场景 3：AP 不可达 -> 连续 4 次失败进入 FAILED ===
t=     0ms OFF        -> SCANNING   start() 触发首次扫描
t=   150ms SCANNING   scan: no target AP
t=   150ms SCANNING   disconnect reason=201(NO_AP_FOUND) rssi=-95 class=AP_NOT_FOUND
t=   150ms SCANNING   -> BACKOFF    attempt=1 delay=1243ms
t=  1393ms BACKOFF    timer expired
t=  1393ms BACKOFF    -> SCANNING   retry
t=  1543ms SCANNING   scan: no target AP
t=  1543ms SCANNING   disconnect reason=201(NO_AP_FOUND) rssi=-95 class=AP_NOT_FOUND
t=  1543ms SCANNING   -> BACKOFF    attempt=2 delay=3213ms
t=  4756ms BACKOFF    timer expired
t=  4756ms BACKOFF    -> SCANNING   retry
t=  4906ms SCANNING   scan: no target AP
t=  4906ms SCANNING   disconnect reason=201(NO_AP_FOUND) rssi=-95 class=AP_NOT_FOUND
t=  4906ms SCANNING   -> BACKOFF    attempt=3 delay=6229ms
t= 11135ms BACKOFF    timer expired
t= 11135ms BACKOFF    -> SCANNING   retry
t= 11285ms SCANNING   scan: no target AP
t= 11285ms SCANNING   disconnect reason=201(NO_AP_FOUND) rssi=-95 class=AP_NOT_FOUND
t= 11285ms SCANNING   -> FAILED     attempts=4 >= 4, 需重新配网

=== 抖动统计：8 台设备，attempt=4，cap=16s ===
无抖动      : min=16000ms max=16000ms spread=0ms max_same_500ms_bucket=8
equal jitter: min=8204ms max=14074ms spread=5870ms max_same_500ms_bucket=2
样本: [8204, 8912, 9143, 9828, 10006, 10253, 13238, 14074]
```

读输出时注意四件事：

- **场景 1** 中，断线后 `attempt` 变 1，等 1331ms 才扫描；重连成功后 `attempt` 清零，所以下次再断不会从 8 秒起步。
- **场景 2** 中，`BACKOFF` 的 delay 随失败次数从 1463ms → 3773ms → 6292ms 增长；DHCP 超时没有被当成 `CONNECTED`，而是退回 `BACKOFF`。
- **场景 3** 展示了“连续 4 次找不到 AP”进入 `FAILED`；模拟器还定义了连续 3 次 `AUTH_FAIL` 进入 `FAILED` 的场景（本次输出未展开；密码被改或 AP 换了安全模式时不应无限重试）。
- **抖动统计** 里，8 台设备无抖动时全部落在同一个 500ms 桶内（`max_same_500ms_bucket=8`），加 equal jitter 后最多 2 台同桶，重试被摊开到 8.2s–14.1s。

## 底层机制：ESP-IDF 的 Wi-Fi 事件、DHCP 与状态机

ESP-IDF 的 Wi-Fi 连接不是一次函数调用，而是驱动、`esp_event` 事件循环、`esp_netif` 与 lwIP DHCP 客户端协作的过程：

```
esp_wifi_connect()
   │  scan -> auth -> assoc -> 4-way handshake
   ├─► WIFI_EVENT_STA_CONNECTED      (802.11 关联完成，还没有 IP)
   │        └─ esp_netif 启动 DHCP: DISCOVER/OFFER/REQUEST/ACK
   ├─► IP_EVENT_STA_GOT_IP           (L3 就绪，才能建 TCP/MQTT)
   └─► WIFI_EVENT_STA_DISCONNECTED   (reason/rssi；任何阶段失败都走这里)
```

几个容易搞错的点：

- **事件回调运行在默认事件循环任务上**。如果在 `WIFI_EVENT_STA_DISCONNECTED` 回调里直接 `vTaskDelay()` 或做长耗时操作，会阻塞同一循环上的其他事件（包括 IP 事件）。正确做法是回调里只把事件丢进队列，由专门的状态机任务处理；退避用 `esp_timer` 一次性定时器，而不是在回调里 sleep。
- **`WIFI_EVENT_STA_CONNECTED` 不是联网成功**。它只表示 802.11 层关联完成。DHCP 可能因为地址池耗尽、DHCP 服务器故障或 VLAN 配置错误而永远不返回；必须给它设超时（例如 5 秒），超时后 `esp_wifi_disconnect()`，让状态机走统一的断线退避。
- **`IP_EVENT_STA_LOST_IP` 是另一个信号**：租约丢失/接口重置时可能先收到它而没有立刻收到 `DISCONNECTED`。状态机里应把它等同于链路失效，回到 `BACKOFF` 或重新触发 DHCP。
- **注销事件处理器**：用 `esp_event_handler_instance_register()` 返回的 `instance`，在停止 Wi-Fi/反初始化/重新配网前调用 `esp_event_handler_instance_unregister()`。只注册不注销，重新初始化后会叠加两份 handler，一次断线触发两次 `esp_wifi_connect()`。
- **凭据存在 NVS**：`esp_wifi_set_config()` + `esp_wifi_start()` 后，Wi-Fi 驱动默认把配置存进 NVS（`nvs.net80211` 命名空间）。如果调用 `esp_wifi_set_storage(WIFI_STORAGE_RAM)` 或从未 set_config，重启后就没有凭据，表现为永远连不上或扫描不到目标。NVS 初始化失败（`ESP_ERR_NVS_NO_FREE_PAGES` / `ESP_ERR_NVS_NEW_VERSION_FOUND`）时要先 `nvs_flash_erase()` 再 `nvs_flash_init()`，但这会清掉配网信息，必须配合重新配网流程。

## 进一步用法：ESP-IDF 状态机骨架（guided）

下面是与主机模拟器同构的固件骨架，省略了板级初始化和日志 Tag 定义；它演示“事件回调只入队、状态机任务处理、`esp_timer` 退避、DHCP 超时看门狗”四个关键点。**`guided（需要 ESP-IDF 环境 + ESP32 开发板）`**，未在本机编译。

```c
// guided（需要 ESP-IDF 环境 + ESP32 开发板）
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_random.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

typedef enum { EV_ASSOC, EV_GOT_IP, EV_DISC, EV_DHCP_TO, EV_RETRY } ev_t;
typedef struct { ev_t id; uint8_t reason; int8_t rssi; } wifi_msg_t;
enum { S_OFF, S_SCANNING, S_CONNECTING, S_CONNECTED, S_BACKOFF, S_FAILED };
static QueueHandle_t s_q;
static esp_timer_handle_t s_retry_timer, s_dhcp_timer;
static int s_attempts, s_auth_fails, s_state = S_SCANNING;

static void retry_cb(void *arg) { wifi_msg_t m = {.id = EV_RETRY}; xQueueSend(s_q, &m, 0); }
static void dhcp_cb(void *arg)  { wifi_msg_t m = {.id = EV_DHCP_TO}; xQueueSend(s_q, &m, 0); }

static void on_wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    wifi_msg_t m = {0};
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        wifi_event_sta_disconnected_t *e = data;
        m.id = EV_DISC; m.reason = e->reason; m.rssi = e->rssi;
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_CONNECTED) {
        m.id = EV_ASSOC;
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        m.id = EV_GOT_IP;
    } else {
        return;
    }
    xQueueSend(s_q, &m, 0);   // 回调只入队，不做阻塞操作
}

static void fsm_task(void *arg)
{
    wifi_msg_t m;
    while (xQueueReceive(s_q, &m, portMAX_DELAY) == pdTRUE) {
        switch (m.id) {
        case EV_ASSOC:   // 关联成功 ≠ 有 IP：启动 DHCP 超时看门狗
            esp_timer_stop(s_dhcp_timer);
            esp_timer_start_once(s_dhcp_timer, 5 * 1000000);
            break;
        case EV_GOT_IP:
            esp_timer_stop(s_dhcp_timer);
            s_attempts = s_auth_fails = 0;
            s_state = S_CONNECTED;
            break;
        case EV_DHCP_TO:
            s_state = S_CONNECTING;
            esp_wifi_disconnect();   // 触发 EV_DISC，统一走退避
            break;
        case EV_DISC: {
            bool auth = (m.reason == WIFI_REASON_AUTH_FAIL ||
                         m.reason == WIFI_REASON_4WAY_HANDSHAKE_TIMEOUT ||
                         m.reason == WIFI_REASON_HANDSHAKE_TIMEOUT);
            s_auth_fails = auth ? s_auth_fails + 1 : 0;
            s_attempts++;
            if (s_auth_fails >= 3 || s_attempts >= 6) {
                s_state = S_FAILED;   // 提示用户重新配网，不再自动重试
                break;
            }
            int ceiling = 1000;
            for (int i = 0; i < s_attempts && ceiling < 60000; i++) ceiling *= 2;
            if (ceiling > 60000) ceiling = 60000;
            int delay_ms = ceiling / 2 + (esp_random() % (ceiling / 2 + 1));
            s_state = S_BACKOFF;
            esp_timer_stop(s_retry_timer);
            esp_timer_start_once(s_retry_timer, (uint64_t)delay_ms * 1000);
            break;
        }
        case EV_RETRY:
            s_state = S_SCANNING;
            esp_wifi_connect();
            break;
        }
    }
}
```

初始化沿用官方 station 示例的固定顺序：`esp_netif_init()` → `esp_event_loop_create_default()` → `esp_netif_create_default_wifi_sta()` → `esp_wifi_init()` → `esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, ...)` + `esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, ...)` → `esp_wifi_set_mode(WIFI_MODE_STA)` → `esp_wifi_set_config(WIFI_IF_STA, &cfg)` → `esp_wifi_start()`。退出/重新配网时先 `esp_wifi_disconnect()` / `esp_wifi_stop()`，再 `esp_event_handler_instance_unregister()`，最后才 `esp_wifi_deinit()`。

## 配网：BLE provisioning vs SoftAP

设备没有键盘屏幕时，需要一种“把 SSID/密码交给设备”的通道。ESP-IDF 的 `wifi_provisioning` 组件把传输层（BLE / SoftAP / 串口）与安全协议（protocomm）解耦，提供 `wifi_prov_mgr` 统一入口。

| 维度 | BLE 配网 | SoftAP 配网 |
|---|---|---|
| 传输方式 | BLE GATT 服务，手机 App 直接连设备 | 设备开热点，手机连设备 AP，浏览器/App 访问 HTTP 服务 |
| 手机端 | 需要专用 App（或支持 BLE 的小程序），要蓝牙权限 | 浏览器即可，无需装 App |
| 是否需要外网 | 不需要；手机可保持 Wi-Fi 上网 | 手机切到设备热点，配网期间通常断外网 |
| 安全性 | Security 1：X25519 + PoP + AES-CTR；Security 2：AES-GCM + QR | 同样支持 Security 1/2；SoftAP 本身可加 WPA2 密码 |
| 与 Wi-Fi 的关系 | 配网时设备不需要开 AP；成功后关闭 BLE | 设备 SoftAP 与 STA 共用射频，配网完成后需切换模式 |
| 体验与失败模式 | 蓝牙权限/定位权限、手机兼容性、距离 | 手机自动切回原 Wi-Fi、 captive portal 探测差异、热点名冲突 |
| 功耗与资源 | BLE 栈常驻会占 RAM；配网后必须彻底关闭 | 热点广播功耗高，但配网完成后可关 |
| 典型场景 | 消费类/电池设备、无屏设备、需要 App | 工业现场、浏览器配网、无 App 团队 |

ESP-IDF v5.5 的 `wifi_prov_mgr` 最小流程（**guided**）：

```c
// guided（需要 ESP-IDF 环境 + ESP32 开发板）
wifi_prov_mgr_config_t prov = {
    .scheme = wifi_prov_scheme_ble,   // 换 wifi_prov_scheme_softap 即切换传输
    .scheme_event_handler = WIFI_PROV_SCHEME_BLE_EVENT_HANDLER_FREE_BTDM,
};
ESP_ERROR_CHECK(wifi_prov_mgr_init(prov));

bool provisioned = false;
ESP_ERROR_CHECK(wifi_prov_mgr_is_provisioned(&provisioned));
if (!provisioned) {
    // BLE: service_key 传 NULL；SoftAP: 第 4 个参数是热点密码
    ESP_ERROR_CHECK(wifi_prov_mgr_start_provisioning(
        WIFI_PROV_SECURITY_1, "abcd1234", "PROV_DEV", NULL));
    wifi_prov_mgr_wait();   // 阻塞到配网完成或失败
}
wifi_prov_mgr_deinit();
// 之后按普通 STA 读取 NVS 中的凭据，启动 Ch 18 的状态机
```

`scheme_event_handler` 选 `WIFI_PROV_SCHEME_BLE_EVENT_HANDLER_FREE_BTDM` 会在配网结束后释放蓝牙内存；如果用的是 SoftAP scheme，则用 `WIFI_PROV_EVENT_HANDLER_NONE`。配网管理器会监听 `WIFI_PROV_EVENT`：`WIFI_PROV_START`、`WIFI_PROV_CRED_RECV`、`WIFI_PROV_CRED_FAIL`、`WIFI_PROV_CRED_SUCCESS`、`WIFI_PROV_END`。凭据写入后，设备会实际尝试连接 AP 并拿到 IP，才认为配网完成；如果失败，`WIFI_PROV_CRED_FAIL` 会带上失败原因（认证失败/AP 不可达），应提示用户重输而不是无限等待。

如果要自己写 BLE 配网（不经过 `wifi_prov_mgr`），才会直接用到 BLE 协议栈 API（以下均为 `guided`，需要 ESP-IDF 环境 + ESP32 开发板）：`esp_ble_gap_set_device_name()`、`esp_ble_gap_config_adv_data()`、`esp_ble_gap_start_advertising()` 负责广播；`esp_ble_gatts_app_register()`、`esp_ble_gatts_create_service()`、`esp_ble_gatts_start_service()` 负责 GATT 服务；`esp_ble_gatt_set_local_mtu()` 调整 MTU。注意这些是 Bluedroid 的 API，若工程用 NimBLE，头文件和函数名不同；`esp_ble_gap_start_scanning()` 则是 BLE 扫描端（手机/网关）用的，不是配网设备端。**除非产品有自定义协议需求，否则优先用 `wifi_prov_mgr`，不要自己重写会话密钥交换和 PoP 校验。**

Wi-Fi/BLE 共存是射频层问题：ESP32 只有一个 2.4 GHz 收发链路，Wi-Fi、BLE、802.15.4 通过时分复用共享。ESP-IDF 中要打开 `CONFIG_ESP_COEX_SW_COEXIST_ENABLE`（menuconfig 的软件共存），并把 Wi-Fi 任务与蓝牙控制器/主机任务放到不同核心（例如 `CONFIG_ESP_WIFI_TASK_CORE_ID` 与 `CONFIG_BT_BLUEDROID_PINNED_TO_CORE_CHOICE` / NimBLE 对应选项）。按 v5.5 文档的共存矩阵，STA 的扫描/连接/已连接与 BLE 扫描/广播/连接是稳定支持的；但 **SoftAP 与 BLE 同时工作属于 C1（支持但性能不稳定）**，产品设计时应避免配网热点和 BLE 长连接同时跑。`esp_coex_preference_set()` 在 v5.5 已标记 deprecated，优先使用 `esp_coex_status_bit_set()/clear()`，不要照抄旧教程。

## 对比与取舍

| 重连策略 | 优点 | 缺点 | 适用 |
|---|---|---|---|
| 立即重连（DISCONNECTED 里直接 connect） | 代码最短，恢复看似最快 | 重连风暴、AP 表满、耗电；故障时几乎不可用 | 仅限实验桌 |
| 固定间隔（每 5s 重试） | 简单、可预测 | 所有设备同步；长故障时一直打扰 AP | 少量设备、短时抖动 |
| 指数退避 + 抖动（本章） | 故障时压力收敛；多设备错峰；可解释 | 需要维护 attempt/定时器，恢复时间变长 | **生产默认** |
| 指数退避 + 原因分类 + FAILED | 能区分“等一等”和“要重新配网” | 状态更多，需要持久化/上报 | 无人值守设备 |

| 能力 | `WIFI_EVENT_STA_CONNECTED` | `IP_EVENT_STA_GOT_IP` |
|---|---|---|
| 802.11 关联 | 是 | 是 |
| 有可用 IP | 不一定（DHCP 可能失败） | 是 |
| 能建 TCP/MQTT | 否（可能 `ENETUNREACH`） | 是 |
| 本章状态 | 仍在 `CONNECTING`（启动 DHCP 计时器） | `CONNECTED` |

## 踩雷集锦

1. **错误直觉：断线后马上再 `esp_wifi_connect()` 恢复最快。**
   **实际行为**：`WIFI_EVENT_STA_DISCONNECTED` 会在每次失败后立刻再来；直接重连等于零间隔忙等，AP 认证失败时会形成几十到几百次/秒的循环，多设备同时故障会把 AP 的关联表/认证日志打爆。实测模拟中无退避的 8 台设备会落在同一个 500ms 桶（`max_same_500ms_bucket=8`），equal jitter 后最多 2 台同桶。必须在 `BACKOFF` 里用定时器等待。

2. **错误直觉：`WIFI_EVENT_STA_CONNECTED` 就代表 Wi-Fi 好了，可以连 MQTT。**
   **实际行为**：这个事件只表示 802.11 关联/四步握手完成，DHCP 还没走完。此时 `esp_netif` 还没有 IP，DNS 解析和 TCP connect 会失败。只有 `IP_EVENT_STA_GOT_IP` 才是 L3 就绪。反过来，关联成功但 DHCP 不响应时，如果没设超时，设备会永远卡在“看起来已连接”的状态；本章模拟器把这种输入映射为 `DHCP_TIMEOUT` 并退回 `BACKOFF`。

3. **错误直觉：事件处理器注册一次就行，不用管注销；重新配网/重启 Wi-Fi 也没关系。**
   **实际行为**：每次 `esp_event_handler_instance_register()` 都会新增一个 handler。重新初始化 Wi-Fi 前不调用 `esp_event_handler_instance_unregister()`，旧 handler 仍在事件循环里；一次断线会被处理多次，触发多个 `esp_wifi_connect()`/定时器，表现为重连风暴或状态机错乱。用返回的 `instance` 成对注销，或只在应用生命周期内注册一次。

4. **错误直觉：Wi-Fi 和 BLE 各跑各的，开两个任务就行。**
   **实际行为**：ESP32 的 Wi-Fi/BLE 共用 2.4 GHz 射频和天线，必须开 `CONFIG_ESP_COEX_SW_COEXIST_ENABLE` 并合理分配核心；否则 BLE 扫描窗口会被 Wi-Fi 抢走，Wi-Fi 重连也会被 BLE 广播拖慢。v5.5 文档明确标出 SoftAP + BLE 同时工作是 C1（不稳定）；对配网场景，应在配网完成后彻底关闭 BLE 或 SoftAP。

5. **错误直觉：SSID/密码设置过一次就会自动保存，NVS 不用管。**
   **实际行为**：如果用了 `WIFI_STORAGE_RAM`、只在代码里硬编码 `wifi_config` 而没 `esp_wifi_set_config()`，或者 NVS 初始化因 `ESP_ERR_NVS_NO_FREE_PAGES` 失败后没有 `nvs_flash_erase()` + 重试，重启后凭据就没了。另一个方向：擦除 NVS 会把配网信息一起清掉，此时设备应回到配网流程，而不是无限 `NO_AP_FOUND`。


## 进阶：再往深一层

- **按原因分层退避**：AP 不可达用更长初始延迟（例如 2s 起），弱信号用较短延迟（1s 起）并优先扫描更强的 BSSID；认证失败不进入普通重试，直接进 `FAILED`。把 `attempt` 按原因分桶，可以避免“DHCP 偶发失败一次就把下次重试拖到 32 秒”。
- **AP 重启检测**：如果大量设备几乎同时收到 `AP_INITIATED`/`BEACON_TIMEOUT`，说明 AP 可能重启了；给首次重试加一个额外随机延迟（例如 5–15s），避免 AP 刚起来就被全量设备打满。
- **状态与计数上报**：把 `state`、最近一次 `reason`、`attempts`、`auth_fails`、上次 `GOT_IP` 时间写到 NVS 或通过 MQTT 上报（Ch 19），现场排障时不用连串口。注意状态写 NVS 要限频，别每 150ms 写一次 Flash。
- **配网安全**：PoP（Proof of Possession）不要用固定 `12345678`；量产设备可用二维码/标签一次性 PoP，配网成功后关闭配网服务并清除 PoP；Security 2 的 AES-GCM 适合对配网通道有更高要求的场景。配网阶段本身也要防重放和暴力尝试（限速/锁定）。
- **与低功耗的交互**：重连扫描是功耗大头。电池设备应拉长退避上限、降低扫描占空比、在 `CONNECTED` 后开 modem sleep（Ch 21 展开）；不要用“永不 sleep + 1 秒重连”换可用性。

## 动手练习

1. 修改模拟器：把 `base_ms` 改成 2000、`cap_ms` 改成 120000、`max_attempts` 改成 8，跑 20 次 `no_ap`，记录每次 `delay`，确认在 cap 处封顶且 `attempt` 不会溢出。
2. 把 equal jitter 改成 full jitter（`delay = rng.randint(0, ceiling)`），再跑 8 台设备抖动统计；比较 `min`、`spread` 与 `max_same_500ms_bucket`，说明哪种策略更容易出现“几乎立刻重试”。
3. **guided**：把本章固件骨架接进 ESP-IDF 工程，在实板上分别制造“错密码”“AP 断电”“DHCP 关闭”三种故障，串口打印状态迁移；重点确认重新初始化后没有重复 handler（每次断线只打印一次 `esp_wifi_connect()`）。
4. **guided**：用 `wifi_prov_mgr` 做一次 BLE 配网，配网成功后关闭 BLE 并打印 `esp_get_free_heap_size()` 变化；再换成 SoftAP scheme，对比配网时手机是否断网、耗时和安全性差异。

## 本章重点整理

- 联网状态机固定为 `OFF/SCANNING/CONNECTING/CONNECTED/BACKOFF/FAILED`；**只有 `IP_EVENT_STA_GOT_IP` 才是 `CONNECTED`**，关联成功仍在 `CONNECTING`。
- 断线原因要分类：认证失败累计到阈值直接 `FAILED`；AP 不可达、弱信号、DHCP 超时分别退避；`attempt` 在成功后清零。
- 退避采用 `ceiling = min(cap, base * 2^attempt)` + equal/full jitter；抖动把同批设备的重试摊开，避免重连风暴。
- ESP-IDF 侧事件回调只入队，状态机任务处理，退避用 `esp_timer`；记得注销 `esp_event_handler_instance`，处理 NVS 初始化错误与凭据持久化。
- BLE 配网适合无屏/App 场景，SoftAP 配网适合浏览器/工业现场；两者都要考虑安全（PoP/Security 2）和 Wi-Fi/BLE 共存（`CONFIG_ESP_COEX_SW_COEXIST_ENABLE`、分核、避免 SoftAP+BLE 同时跑）。

## 自我检核

- [ ] 能不看书画出六个状态和两条失败路径（认证失败 vs AP 不可达），并说出每条的退出条件
- [ ] 能解释为什么 `WIFI_EVENT_STA_CONNECTED` 不能直接当 `CONNECTED`，以及 DHCP 超时如何回到统一退避
- [ ] 能手算 `base=1s, cap=60s, attempt=3` 的 `ceiling` 与 equal jitter 的取值范围，并说明抖动对重连风暴的作用
- [ ] 能说出至少三种断线 reason 对应的分类与处理策略
- [ ] 能对比 BLE 配网与 SoftAP 配网在权限、网络、功耗和共存上的差异
- [ ] 能解释为什么认证失败多次后应进入 `FAILED` 而不是继续重试

## 延伸阅读

- **[ESP-IDF v5.5 — Wi-Fi Driver](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32/api-reference/network/esp_wifi.html)**
  - **读哪里**：Station 模式、`WIFI_EVENT_STA_*` / `IP_EVENT_STA_*` 事件、`esp_wifi_set_config`、`esp_wifi_set_storage`、RSSI 阈值相关 API；
  - **学什么**：事件顺序、配置持久化到 NVS 的机制、扫描与连接 API 的精确语义；
  - **关联**：本章状态机、`GOT_IP` 判定与 NVS 踩雷。
- **[ESP-IDF v5.5 — Wi-Fi Provisioning](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32/api-reference/provisioning/wifi_provisioning.html)**
  - **读哪里**：Unified Provisioning 的 “Typical Provisioning Process”“BLE/SoftAP transport”“Security 1/2 schemes” 与 `wifi_prov_mgr_*` API；
  - **学什么**：配网状态机、`WIFI_PROV_EVENT`、PoP 与两种安全方案；
  - **关联**：本章 BLE vs SoftAP 对比与 guided 配网代码。
- **[ESP-IDF v5.5 — RF Coexistence](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32/api-guides/coexist.html)**
  - **读哪里**：“Supported Features of Wi-Fi and BLE Coexistence” 表格、“Coexistence Mechanism and Policy”“How to Use the Coexistence Feature”；
  - **学什么**：单射频时分复用的优先级、C1 不稳定组合、Kconfig 与分核配置；
  - **关联**：本章 Wi-Fi/BLE 共存段落与 SoftAP+BLE 取舍。
- **[AWS Architecture Blog — Exponential Backoff And Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/)**（Marc Brooker）
  - **读哪里**：全文，重点看 “Full Jitter”“Equal Jitter”“Decorrelated Jitter” 的对比实验；
  - **学什么**：为什么固定间隔会产生同步重试，以及不同 jitter 策略对完成时间和冲突率的影响；
  - **关联**：本章退避公式与抖动统计。

→ [Ch 19 设备端 MQTT over TLS：证书、断网缓存、命令与遥测](./19-mqtt-tls-device-client.md)
