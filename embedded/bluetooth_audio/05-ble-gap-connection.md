# Ch 05 — GAP 与连接参数：广播、扫描、连接与吞吐

> **目标**：理解 GAP 角色、广播/扫描类型、连接参数（interval/latency/timeout）、有效延迟与吞吐；能按产品需求选参数并解释代价。

> **环境**：`.scratch/radar-env/bin/python`，脚本 [`code/05_ble_gap.py`](./code/05_ble_gap.py) 已实测。

## 为什么需要这个？

连接间隔、slave latency、supervision timeout 是 BLE 产品最容易“参数拍脑袋”的地方：

- interval 太小：功耗高、射频占空比大；
- interval 太大：延迟高、按键/音频控制卡；
- latency 太大：设备响应慢，甚至被手机判超时；
- timeout 太短：干扰/遮挡就断连；
- timeout 太长：真断连后重连慢。

面试常问：“既要低功耗又要低延迟，怎么选？”答案不是背数字，而是算约束。

## GAP 角色与广播类型

| 角色 | 作用 |
|---|---|
| Advertiser | 发广播，等待连接 |
| Scanner | 扫描广播（主动/被动） |
| Central/Initiator | 发起连接，连接后管连接参数/信道 map |
| Peripheral | 接受连接，跟随连接事件 |
| Broadcaster/Observer | 只广播/只扫描（Beacon） |

常见广播 PDU：`ADV_IND`（可连接、可扫描）、`ADV_DIRECT_IND`（定向快速重连）、`ADV_NONCONN_IND`（不可连接 Beacon）、`ADV_SCAN_IND`、扩展广播（`ADV_EXT_IND`）。

## 连接参数与约束

```text
有效连接间隔 = interval × (1 + slave_latency)
监督超时条件：timeout > 2 × 有效连接间隔，且 timeout ≤ 32s
```

Core 规定最小 interval 7.5ms（1.25ms 步进）；实际手机/系统还会限制最小/最大 interval。slave latency 允许 Peripheral 跳过 N 个事件（不发包），但 Central 仍按 interval 发。

脚本实测：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/05_ble_gap.py
```

```text
interval_ms latency eff_interval_ms timeout_ok
       7.5       0             7.5       True
       7.5       4            37.5       True
      15.0       4            75.0       True
      30.0       4           150.0       True
      30.0       4           150.0       True
      30.0       4           150.0      False
throughput_kbps: MTU x interval x PHY (填满连接事件, 不含 IFS)
  mtu= 23 interval= 7.5ms  1M=  661.3  2M= 1322.7
  mtu= 23 interval=15.0ms  1M=  661.3  2M= 1333.3
  mtu= 23 interval=30.0ms  1M=  666.7  2M= 1333.3
  mtu=247 interval= 7.5ms  1M=  780.8  2M= 1821.9
  mtu=247 interval=15.0ms  1M=  910.9  2M= 1821.9
  mtu=247 interval=30.0ms  1M=  910.9  2M= 1886.9
```

注意：这是“填满连接事件、不含 IFS/协议栈调度”的上界；真实吞吐受 stack、手机、事件长度、重传影响。

## 扫描与发现

| 参数 | 影响 |
|---|---|
| scan interval/window | window/interval 越大发现越快、越耗电 |
| active scan | 发 SCAN_REQ 拿 Scan Response（名称等） |
| passive scan | 只听广播，省电但信息少 |
| filter policy | 白名单/地址过滤减少处理 |
| duplicate filter | 抑制重复上报，省 Host CPU |

广播包只有 31B（legacy），名称/服务 UUID 放不下时靠 Scan Response 或 GATT 读取；不要把所有信息塞广播导致发现失败。

## 连接建立后的参数协商

- Central 发起连接后，Peripheral 可发 `Connection Parameter Update Request`（LL/L2CAP）或由 Central 主动更新；
- 手机 OS 对 interval/latency/timeout 有接受范围，可能拒绝或改为自己的值；
- 连接后还可以做 PHY Update（1M↔2M/Coded）、Data Length Extension（DLE）、ATT MTU Exchange；
- 监听超时必须满足 Core 约束，否则连接建立/保持报错。

## 底层机制：一个连接事件发生什么

```text
Central 在锚点唤醒，按 channel map 选信道
  → 发 LL packet（可能带数据/空包）
  → Peripheral 在短窗口内收到并回包
  → 双方更新 SN/NESN，清/置重传
  → 若还有时间，继续下一对包
  → 事件结束，双方睡眠到下一个 interval
```

slave latency 让 Peripheral 不必每个事件都回；但如果 Central 有数据，Peripheral 必须响应。supervision timeout 是“多久没收到有效包就断”。

## 踩雷集锦

1. **把 latency 当“延迟毫秒数”**：它是跳过事件数，有效间隔 = interval×(1+latency)。
2. **timeout 设太短**：干扰/遮挡就断；必须大于 2×有效间隔。
3. **只看 interval 不看事件长度**：一个事件可传多包，吞吐不只由 interval 决定。
4. **以为手机一定接受 7.5ms**：iOS/Android 有各自策略，产品要兼容并实测。
5. **广播/扫描 window 全开**：发现快但功耗高，电池产品要折中。

## 动手练习

1. 给一个 200mAh 的传感器选 interval/latency/timeout：要求按键响应 <100ms、续航 >6 个月，写出计算与取舍。
2. 用脚本算 MTU=247、1M、interval=30ms 的理论吞吐；再加 150µs IFS 粗估实际值。
3. 解释为什么 `timeout=250ms, interval=30ms, latency=4` 不合法。

## 本章重点整理

- GAP 角色：Advertiser/Scanner/Central/Peripheral；广播类型决定可连接/可扫描。
- 连接参数：interval、slave latency、supervision timeout；timeout > 2×(1+latency)×interval。
- 吞吐由 MTU、PHY、每事件包数、IFS、调度共同决定，不是单一参数。
- 参数选择是延迟/功耗/可靠性三角折中。

## 自我检核

- [ ] 能解释 latency 与有效连接间隔
- [ ] 能检查一组 interval/latency/timeout 是否合法
- [ ] 能说出扫描 window/interval 的功耗取舍
- [ ] 能解释 PHY Update、DLE、MTU Exchange 的差别

## 延伸阅读

- **[Bluetooth Core Specification, Vol 6 Part B §4.5](https://www.bluetooth.com/specifications/specs/core-specification/)** — SIG
  - **读哪里**：Connection state、connection events、supervision timeout；参数约束的权威来源。
- **[Bluetooth Core Specification, Vol 6 Part A](https://www.bluetooth.com/specifications/specs/core-specification/)** — SIG
  - **读哪里**：GAP 角色、广播/扫描、advertising types。
- **[Apple/Android BLE guidance](https://developer.android.com/develop/connectivity/bluetooth/ble/connection-parameters)** — Android Developers
  - **读哪里**：Android 连接参数与功耗建议；产品调参必看平台限制。

→ [Ch 06 L2CAP/ATT/GATT](./06-ble-att-gatt.md)
