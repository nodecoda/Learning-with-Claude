# Ch 02 — 蓝牙系统架构：从 Controller 到音频喇叭

> **目标**：建立一张整机心智图：BLE/Classic/LE Audio 各层怎么分工、Controller 与 Host 怎么通信、音频从麦克风到喇叭经过哪些芯片与时钟域，以及为什么厂商 SDK 长成那样。

## 为什么需要这个？

面试问“BLE 连接断了怎么查”，如果脑子里只有“调 API”，就只会重启。真正的定位路径是：

```text
手机 ↔ RF/天线 ↔ Controller(Link Layer) ↔ HCI ↔ Host(GAP/GATT) ↔ 应用状态机
                                                    ↕
                                        I2S/Codec/DSP/AMP ↔ 喇叭/麦克风
```

知道每一层负责什么，才知道该看 Sniffer、HCI log、UART log、逻辑分析仪还是示波器。

## 三种“蓝牙”先分清

| 名称 | 频段/调制 | 典型用途 | 关键点 |
|---|---|---|---|
| Classic Bluetooth (BR/EDR) | 2.4GHz GFSK/π/4-DQPSK/8DPSK | A2DP 音乐、HFP 通话、SPP | 连接型、经典音频生态成熟 |
| BLE (Bluetooth Low Energy) | 2.4GHz GFSK 1M/2M/Coded | 穿戴、传感器、HID、控制 | 广播/连接事件、低功耗、GATT |
| LE Audio | BLE 之上的等时音频 | TWS、助听器、Auracast | LC3、CIS/BIS、BAP/CAP |

双模（Dual Mode）芯片可同时跑 Classic + BLE；很多 TWS 是 Classic 音频 + BLE 控制（或 LE Audio 双模）。JD 同时写 BLE 与音频 SDK，正对应这两条线。

## BLE 协议栈分层

```text
应用/Profile: Battery, DIS, HID, 自定义服务, 音频控制
        │
GATT / ATT  (服务/特征/句柄；MTU；读写/通知)
        │
L2CAP       (复用通道、分片/重组、CID)
        │
GAP         (广播/扫描/连接/角色/参数)
        │
SMP         (配对、加密、绑定、隐私)
        │
Link Layer  (广播/连接事件、CRC、白化、重传、跳频、信道映射)
        │
PHY         (GFSK 1M/2M/Coded；2.4GHz 信道 0–39)
        │
RF / 天线
```

Controller 通常实现 PHY/Link Layer（有时含部分 L2CAP），Host 实现 GAP/GATT/应用；二者通过 HCI（UART/SPI/USB/共享内存）通信。Nordic SoftDevice、TI ROM BLE stack、Zephyr Controller 都是这种分工的不同切法。

## 经典音频与 LE Audio 的数据流

### Classic A2DP 播放

```text
手机音乐 → SBC/AAC 编码 → L2CAP/RTP → BR/EDR ACL → 耳机 Controller
   → 耳机 Host/应用 → 解码 → DSP(EQ/ANC) → I2S → DAC → AMP → 喇叭
```

HFP 通话则走 SCO/eSCO 链路（CVSD/mSBC），与 A2DP 并行，带宽和调度冲突要处理。

### LE Audio

```text
手机/源端 → LC3 编码 → ISO( CIS 点对点 / BIS 广播 ) → BLE LL
   → 耳机 LC3 解码 → 左右耳同步 → DSP → DAC/AMP
```

LE Audio 把“控制”（GATT/BAP）与“音频等时流”（ISO）分开；CIS 用于 TWS 左右耳，BIS 用于 Auracast 广播。

## 一台蓝牙音频产品里有什么

```text
         ┌─────────────── 蓝牙 SoC ───────────────┐
麦克风 → ADC/PDM → DSP(降噪/EQ/AGC) → Codec(LC3/SBC) → RF
   ↑                                      │
   │                                      ↓
触控/按键 → MCU(状态机/电源/OTA) ←── 共享内存/IPC ──→ DSP
   │                                      │
电池/充电 → PMU/LDO/Buck                 I2S → DAC → AMP → 喇叭
```

- **MCU 核**：BLE 事件、UI、电源、传感器、OTA、Flash。
- **DSP 核**：codec、EQ/ANC/ENC、重采样、混音、音频 DMA。
- **RF/PMU**：2.4GHz 收发、匹配网络、天线；电池充电、LDO/Buck、电量计。
- **音频前端**：MIC 偏置、ADC/PDM、I2S、DAC/AMP、耦合电容、喇叭/耳机。

Track A 的 BLE 传感器节点是这张图的简化版；Track B 的 TWS 是完整版。

## 实时性从哪里来

| 事件 | 典型周期 | 错过后果 |
|---|---|---|
| BLE 连接事件 | 7.5–100 ms | 断连/延迟、supervision timeout |
| BLE 广播事件 | 20–1000 ms | 手机发现慢/耗电 |
| 音频帧 | 10/20 ms | 爆音、underrun、延迟增大 |
| 按键/触控 | 异步 | 响应慢 |
| 电量/温度 | 100 ms–1 s | 低电保护不及时 |

所以固件必须是**事件驱动 + 有界延迟**：ISR 短、重活 defer、音频优先、BLE 协议栈回调不阻塞、Flash 写不卡音频。

## 为什么厂商 SDK 差异大

- **Controller 归属**：ROM 固化（TI/Nordic SoftDevice）vs 可编译开源（Zephyr）vs 闭源库。
- **音频架构**：BES/Airoha/CSR 是 MCU+DSP 双核，SDK 把音频链路、TWS、ANC 做成专有框架；Nordic/TI 更偏通用 BLE MCU，音频需外挂 codec/DSP。
- **工具链**：Keil/IAR/GCC + 厂商插件；音频 SDK 常配套专用烧录/调音工具。
- **抽象层**：能移植的是 BLE 状态机、GATT 设计、RTOS 模式、电源策略；不能移植的是寄存器/API 细节。本课先学不变的部分，再看厂商差异（Ch 32）。

## 踩雷集锦

1. **“BLE 连接参数就是 interval”**：错。还有 latency、supervision timeout、PHY、MTU、connection event length，彼此约束。
2. **“2M PHY 一定更好”**：速率翻倍但抗噪/距离可能变差；远距或干扰环境 1M/Coded 更稳。
3. **“音频延迟只算 codec”**：还有采集、分包、抖动缓冲、TWS 转发、DSP、DAC/AMP。
4. **“厂商 SDK 是黑盒，不能改”**：至少能改配置、回调、任务优先级、buffer 大小；要会找入口和内存图。
5. **“BLE 和 Classic 是同一个栈”**：双模芯片两套链路/协议，资源与共存要一起考虑。

## 动手练习

1. 画一张你自己的“手机 → 耳机”数据流图，标出 BLE 控制面与音频面。
2. 在 `09_ble_profiles.py` 输出里挑 2 个服务，说明它们的数据由哪个任务产生、多久更新一次。
3. 假设耳机播放 10ms LC3 帧，列出从麦克风到喇叭的 6 个延迟来源，并估计量级。

## 本章重点整理

- BLE 是分层协议：PHY/Link Layer → L2CAP → ATT/GATT → 应用；Controller/Host 通过 HCI 协作。
- Classic 音频与 LE Audio 是两条音频路径；LE Audio 用 LC3 + ISO（CIS/BIS）。
- 蓝牙产品是 MCU + DSP + RF + 音频模拟前端的实时系统，延迟/功耗/状态机必须整体设计。

## 自我检核

- [ ] 能画出 BLE 协议栈 5 层并说出每层职责
- [ ] 能区分 Classic A2DP、HFP、BLE GATT、LE Audio
- [ ] 能说出 MCU 核与 DSP 核各负责什么
- [ ] 能列出至少 4 个音频延迟来源

## 延伸阅读

- **[Bluetooth Core Specification](https://www.bluetooth.com/specifications/specs/core-specification/)** — SIG
  - **读哪里**：Vol 6 Part B（Link Layer）、Vol 3 Part F/G（ATT/GATT）、Vol 6 Part H（SMP）。
- **[Bluetooth Low Energy: The Developer's Handbook](https://www.bluetooth.com/)** — Robin Heydon
  - **读哪里**：BLE 架构、GAP、GATT 章节；建立协议栈心智模型。
- **[Zephyr Bluetooth Architecture](https://docs.zephyrproject.org/latest/connectivity/bluetooth/bluetooth.html)** — Zephyr
  - **读哪里**：Host/Controller 分层、GATT、LE Audio；对照厂商 SDK。

→ [Ch 03 BLE PHY 与 2.4GHz 射频](./03-ble-phy-radio.md)
