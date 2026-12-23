# Ch 29 — 吞吐、延迟与功耗优化：MTU、PHY、连接间隔的三角权衡

> **目标**：理解 MTU、PHY（1M/2M）、连接间隔如何影响每事件包数、吞吐、延迟与能耗；会读简化模型并在真机上用抓包/功耗仪验证；能针对产品场景做参数取舍。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/29_ble_optimization.py`](./code/29_ble_optimization.py) 已实测。模型只算净荷/空口近似，未包含 ACK、重传、协议栈调度、连接事件长度限制等，结论用于趋势比较，不是芯片规格书。

## 为什么需要这个？

BLE 参数最容易被“拍脑袋”：

- MTU 从 23 提到 247，吞吐上去了，但每包更长、RAM 更多、弱信号下重传代价更大；
- PHY 从 1M 改 2M，空口时间减半，但覆盖/灵敏度/抗干扰可能变化；
- 连接间隔 7.5ms 延迟低，但功耗/共存压力大；100ms 省电，但交互变慢；
- 只提高 MTU 不提高每事件包数，吞吐可能没变；
- 音频/传感器对抖动、吞吐、功耗的优先级不同。

JD 的“实时性优化”不是把 CPU 调快，而是理解无线时隙、包大小、缓冲与调度的系统权衡。

## 底层机制

### 1. 空口时间近似

```text
airtime ≈ (preamble + access_address + LL_header + payload + CRC) × 8 / PHY_rate
```

脚本用 `1+4+2+payload+3` 字节近似包头+CRC，PHY 1M/2M 分别按 1/0.5 µs/bit；每包再加 150µs IFS/间隔近似。每事件能塞多少包受连接事件长度、协议栈/芯片限制和调度影响。

### 2. MTU 与有效载荷

ATT MTU 包含 ATT 头（普通读/通知 3 字节），脚本取 `att = mtu - 3`，再加 L2CAP 4 字节，形成 LL PDU 载荷估算。MTU 23 时每包有效数据约 20B；MTU 247 时约 244B，包数量下降，包头开销占比下降。大 MTU 需要双方协商，且要考虑手机兼容性、RAM 缓冲和长包在干扰下的重传成本。

### 3. PHY 与连接间隔

- 1M PHY：兼容性最好、距离/灵敏度通常更稳，空口时间是 2M 的两倍；
- 2M PHY：同样数据空口时间减半，适合高吞吐/低延迟，但需要双方支持，链路预算/抗干扰需实测；
- 连接间隔：决定事件频率、延迟和平均功耗；`effective interval = interval × (1 + latency)` 只适用于 slave 可跳过事件的规则，实际还受 supervision timeout 约束（Ch 05）。

### 4. 延迟、吞吐、功耗不能同时最优

- 高吞吐 + 低延迟：短 interval、大 MTU、2M PHY → 功耗/共存压力大；
- 低功耗：长 interval、latency、少量数据 → 延迟变大；
- 抗干扰：更多重传/更小包/1M PHY → 吞吐下降或功耗上升；
- 音频：要按 10/20ms 帧的 deadline 保证缓冲水位，不能只看平均吞吐。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/29_ble_optimization.py
```

```text
MTU interval PHY  pkt/event  kbps   J/MB(simple)
 23    7.5ms 1M         17   362.7      0.56
 23    7.5ms 2M         26   554.7      0.38
 23   15.0ms 1M         35   373.3      0.56
 23   15.0ms 2M         52   554.7      0.38
 23   30.0ms 1M         71   378.7      0.56
 23   30.0ms 2M        104   554.7      0.38
247    7.5ms 1M          3   780.8      0.24
247    7.5ms 2M          6  1561.6      0.13
247   15.0ms 1M          6   780.8      0.24
247   15.0ms 2M         12  1561.6      0.13
247   30.0ms 1M         13   845.9      0.24
247   30.0ms 2M         25  1626.7      0.13
结论：大 MTU + 2M PHY 降低包头/空口占比；连接间隔决定延迟与功耗权衡；吞吐受限于每事件包数、IFS 与协议栈调度
```

这个模型里 247/7.5ms/2M 的 `pkt/event=6`、吞吐约 1.56Mbps 只是理想上限；真实产品要减去 ACK、重传、协议栈处理、连接事件长度和手机侧调度，且 J/MB 未计 RX、MCU 唤醒和 DC-DC 损耗。

## 调参方法

1. 明确业务：传感器周期上报、OTA、音频流、HID 交互，各自的延迟/吞吐/功耗目标；
2. 抓包确认实际连接参数、MTU、PHY、每事件包数与重传；
3. 用固定场景测真机吞吐/延迟/平均电流，不要只跑理论公式；
4. 一次改一个变量（MTU/PHY/interval/latency），记录副作用与兼容性；
5. 对手机兼容矩阵做回归，保留 fallback（例如 2M 不支持回 1M，MTU 协商失败回 23）。

## 踩雷集锦

1. **把 MTU 当吞吐**：每事件包数、PHY、调度和重传同样关键。
2. **忽略手机侧限制**：不同手机对 MTU/2M/连接参数支持不同，需协商与 fallback。
3. **连接参数违反约束**：supervision timeout 太短会误断连；latency 太大导致响应慢。
4. **只看平均吞吐不看抖动**：音频/控制需要 deadline 与缓冲水位，平均够不代表不卡。
5. **J/MB 当真实能耗**：没算 RX、MCU、功放和电源效率，必须整机测量。

## 动手练习

1. 手算 MTU=185、interval=15ms、2M PHY 的每包负载与一事件理论包数。
2. 把脚本的每事件包数减半，观察吞吐/J/MB 如何变化，解释对应真实因素（ACK/重传/调度）。
3. 为一个 BLE 传感器和一台 TWS 耳机分别选参数，并写出取舍理由。

## 本章重点整理

- 吞吐由 MTU×每事件包数/interval 与 PHY 共同决定；包头/ACK/重传/调度会吃掉理想值。
- 2M PHY 降空口时间，大 MTU 降包头占比，但都有兼容性和弱信号代价。
- 连接间隔同时影响延迟、功耗、共存；必须按产品场景折中。
- 优化必须用抓包 + 真机吞吐/延迟/功耗验证，并保留 fallback。

## 自我检核

- [ ] 能算 ATT MTU 对应的有效数据与每包开销
- [ ] 能解释 2M PHY 的收益与风险
- [ ] 能画出吞吐/延迟/功耗三角关系
- [ ] 能说出至少 3 个模型未覆盖的真实开销

## 延伸阅读

- **[Bluetooth Core Specification — Link Layer](https://www.bluetooth.com/specifications/specs/core-specification/)** — Bluetooth SIG
  - **读哪里**：1M/2M PHY、连接事件、数据包格式与重传。
- **[Nordic Throughput and Power Optimization](https://docs.nordicsemi.com/)** — Nordic
  - **读哪里**：MTU、PHY、连接参数对吞吐/功耗的影响与测量方法。
- **[TI BLE Connection Parameters](https://www.ti.com/lit/an/)** — TI
  - **读哪里**：连接间隔、latency、timeout 的约束与功耗权衡。

→ [Ch 30 TWS 音频产品固件](./30-tws-audio-product-fw.md)
