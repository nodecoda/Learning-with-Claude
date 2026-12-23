# Ch 03 — BLE PHY 与 2.4GHz 射频

> **目标**：理解 BLE 的 40 个信道、GFSK 调制、1M/2M/Coded PHY、链路预算与距离；能用 dBm/dBi 算链路余量，并知道 WiFi 共存为什么会影响广播/连接。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4），脚本 [`code/03_ble_phy.py`](./code/03_ble_phy.py) 已实测。

## 为什么需要这个？

BLE 软件工程师最容易把射频问题误判成协议问题：手机搜不到，可能不是广播格式，而是天线/匹配/信道干扰；距离短，不一定是“SDK 没调好”，可能是 2M PHY、发射功率、PCB 天线净空或 WiFi 共存。

你不需要设计天线，但要能：

- 算链路余量，判断“理论上够不够”；
- 知道 1M/2M/Coded 的取舍；
- 看懂 RSSI、TX power、灵敏度、路径损耗；
- 和硬件工程师用同一套语言讨论天线与匹配。

## BLE 信道地图

BLE 使用 2.4GHz ISM 频段，共 40 个 2MHz 宽信道：

| 信道 | 频率 | 用途 |
|---|---|---|
| 37 | 2402 MHz | 广播信道 |
| 38 | 2426 MHz | 广播信道 |
| 39 | 2480 MHz | 广播信道 |
| 0–36 | 2404–2478 MHz（跳过 2426） | 数据信道 |

广播只在 37/38/39 上发，所以广播包被 WiFi 占用信道 1/6 打中时，手机可能一直发现不了设备；连接后 Link Layer 会在数据信道跳频，并可用 channel map 避开坏信道。

运行脚本：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/03_ble_phy.py
```

实测输出：

```text
adv_channels=37:2402MHz, 38:2426MHz, 39:2480MHz
data_channels_edge=ch0:2404MHz ch10:2424MHz ch11:2428MHz ch36:2478MHz
fspl_1m_2440MHz=40.2 dB
fspl_10m_2440MHz=60.2 dB
link_margin d=   1m extra_loss=6dB sens=-95dBm -> +48.8 dB
link_margin d=  10m extra_loss=6dB sens=-95dBm -> +28.8 dB
link_margin d=  30m extra_loss=6dB sens=-95dBm -> +19.3 dB
airtime_us: adv_39B_PDU / conn_253B_PDU
  1M       adv=376.0 us  conn=2088.0 us
  2M       adv=188.0 us  conn=1044.0 us
  CODED_S8 adv=3008.0 us  conn=16704.0 us
```

## 调制与 PHY

- **GFSK**：把 0/1 映射为频率偏移；BLE 1M 是 1 Msym/s、2M 是 2 Msym/s。
- **Coded PHY（S=2/S=8）**：重复编码换灵敏度/距离，速率降低；S=8 约 1/8 速率，适合远距/可靠场景。
- **前导/接入地址**：接收机靠前导做 AGC/同步，靠 Access Address 识别连接；2M 的前导更长（16 bit）以补偿同步。
- **空中时间**：1M 下广播 39B PDU（含 preamble+AA+CRC 共 47B）约 376 µs；2M 约减半；Coded S8 约 8 倍。

## 链路预算：为什么“标称 100 米”不可信

自由空间路径损耗：

```text
FSPL(dB) = 20log10(d_km) + 20log10(f_MHz) + 32.44
Rx(dBm)  = Tx(dBm) + Gtx(dBi) + Grx(dBi) - FSPL - extra_loss
margin   = Rx - sensitivity
```

脚本里 0 dBm、0 dBi、6 dB 额外损耗、-95 dBm 灵敏度：

- 1 m：FSPL 40.2 dB，余量 +48.8 dB；
- 10 m：FSPL 60.2 dB，余量 +28.8 dB；
- 30 m：FSPL 69.7 dB，余量 +19.3 dB。

这些是**自由空间**数字；真实环境还要扣人体、墙体、天线效率、PCB 失配、外壳、干扰。所以“理论 276 m”只是上界，不是产品承诺。

## 1M / 2M / Coded 取舍

| PHY | 速率 | 距离/鲁棒性 | 典型用途 |
|---|---|---|---|
| 1M | 基准 | 中等 | 默认、兼容性最好 |
| 2M | 2× | 灵敏度通常略差 | 高吞吐 OTA/日志/音频控制 |
| Coded S2 | 1/2 | 更远 | 远距传感器 |
| Coded S8 | 1/8 | 最远/最稳 | 恶劣环境、长距信标 |

**2M 不是“升级就更好”**：它提升空口速率，可能降低链路预算。音频/OTA 需要吞吐时用 2M，远距或干扰大时回 1M/Coded。

## 与 WiFi/其他 2.4GHz 共存

WiFi 20MHz 信道 1 覆盖 2401–2423 MHz、6 覆盖 2426–2448、11 覆盖 2451–2473。BLE 广播信道 37（2402）和 38（2426）正好落在 WiFi 1/6 内；39（2480）通常在 11 之外。产品上常见处理：

- 信道 map 避开被占用的数据信道（连接后）；
- WiFi/BT 共存仲裁（PTA）或分时；
- 天线隔离、滤波、布局；
- 广播间隔/时长与功耗折中。

## 底层机制：从数字包到空口

```text
PDU (header+payload)
  → CRC24 追加
  → 白化（按信道）
  → GFSK 调制
  → 前导 + Access Address + PDU + CRC
  → PA → 匹配网络 → 天线
接收：LNA → 下变频 → 解调 → 去白化 → CRC 校验 → Link Layer
```

链路层按 connection event 在约定信道发/收；每个事件从信道 map 里选一个信道。RSSI 是链路质量的一个粗略指标，不是“误包率”本身。

## 踩雷集锦

1. **把 dBm 当线性功率**：+3 dB 才是 2 倍功率；+6 dB 是 4 倍。
2. **认为 2M 既快又远**：2M 提高速率，距离通常更差；远距要 1M/Coded。
3. **忽略天线净空/外壳**：金属外壳、手、电池都会改变天线阻抗与效率。
4. **只看 TX 功率**：接收灵敏度、天线增益、匹配损耗同样决定链路余量。
5. **广播信道被 WiFi 打中却怪 GATT**：先看 37/38/39 是否被占，再查广播包与广播间隔。

## 动手练习

1. 修改 `link_margin_db` 的 `tx_dbm` 为 +4，计算 100m 余量。
2. 假设灵敏度从 -95 恶化到 -88 dBm，距离大约缩短多少？（自由空间按 20log10(d) 反推）
3. 查你身边路由器 WiFi 信道，判断它和 BLE 37/38/39 的重叠关系。

## 本章重点整理

- BLE 40 信道：37/38/39 广播，0–36 数据（跳过 2426）。
- 链路预算 = TX + 天线增益 - 路径损耗 - 额外损耗 - 灵敏度；自由空间距离只是上界。
- 1M 默认、2M 高吞吐、Coded 远距；2M 不等于更远。
- 2.4GHz 共存会直接影响广播发现与连接稳定性。

## 自我检核

- [ ] 能背出 37/38/39 的频率与用途
- [ ] 能算 10m 的 FSPL 与链路余量
- [ ] 能解释 2M、Coded S8 的取舍
- [ ] 能说出 WiFi 信道 1/6/11 与 BLE 广播信道的重叠

## 延伸阅读

- **[Bluetooth Core Specification, Vol 6 Part B](https://www.bluetooth.com/specifications/specs/core-specification/)** — SIG
  - **读哪里**：PHY、信道、调制、发射/接收特性；本章公式与信道表的权威来源。
- **[TI RF Basics](https://www.ti.com/lit/an/swra351b/swra351b.pdf)** — Texas Instruments
  - **读哪里**：dBm、链路预算、天线基础；适合补齐 RF 直觉。
- **[Nordic: Beacons and BLE range](https://docs.nordicsemi.com/)** — Nordic Semiconductor
  - **读哪里**：TX power/RSSI/range 应用笔记；对照真实产品调参。

→ [Ch 04 BLE Link Layer](./04-ble-link-layer.md)
