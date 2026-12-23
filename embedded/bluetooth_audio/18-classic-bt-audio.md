# Ch 18 — Classic 蓝牙音频：A2DP、AVRCP、HFP 与 SCO

> **目标**：理解 BR/EDR 与 A2DP/AVRCP/HFP/HSP 的职责、A2DP 协商与 SBC 打包、SCO/eSCO 通话链路，以及经典音频的延迟/兼容性取舍。

> **环境**：`.scratch/radar-env/bin/python`，脚本 [`code/18_a2dp_sim.py`](./code/18_a2dp_sim.py) 已实测；真实芯片 profile 栈为 `guided`。

## 为什么需要这个？

BES/Airoha/CSR BlueLab 的音箱/耳机/车载产品，绝大多数仍在跑 Classic 音频：

- 为什么手机连上后没声音？A2DP 没连/没选对 codec/没 start。
- 为什么音乐好但通话没声？HFP/SCO 没建立或麦克风通路没开。
- 为什么切歌/音量不同步？AVRCP 没注册或事件没处理。
- 为什么延迟 200ms？缓冲 + SBC + 重传 + 多 profile 调度。

## Classic 与 BLE 的差异

| 项 | Classic (BR/EDR) | BLE |
|---|---|---|
| 典型连接 | 点对点 piconet、微微网 | 广播/连接事件 |
| 音频 | A2DP、HFP/HSP、SCO/eSCO | LE Audio（CIS/BIS） |
| 控制 | AVRCP、HID/SPP | GATT/GAP |
| 功耗 | 较高 | 低 |
| 生态 | 成熟、强制兼容 | 新、手机支持逐步普及 |

双模芯片可同时跑 Classic 音频 + BLE 控制/配对；资源/共存要统一规划。

## 主要 Profile

| Profile | 作用 | 依赖 |
|---|---|---|
| A2DP | 单向高质量音乐流 | L2CAP、AVDTP、SBC 等 codec |
| AVRCP | 播放/暂停/切歌/音量/元数据 | A2DP 控制通道 |
| HFP | 通话/免提/拨号/音量 | SCO/eSCO 音频承载 |
| HSP | 老式耳机/麦克风 | SCO |
| SPP | 串口透传 | RFCOMM |

## A2DP 状态机

```text
IDLE --connect--> CONNECTED --negotiate(codec)--> NEGOTIATED
  --start--> STREAMING --suspend--> SUSPENDED --start--> STREAMING
  --disconnect--> IDLE
```

脚本实测：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/18_a2dp_sim.py
```

```text
timeline: connect[CONNECTED/none] -> negotiate[NEGOTIATED/SBC] -> start[STREAMING/SBC] -> suspend[SUSPENDED/SBC] -> start[STREAMING/SBC] -> disconnect[IDLE/SBC]
A2DP 20ms: samples=882 sbc_frames=7 payload~833B -> 333 kbps
codec nominal bitrate (kbps, 取决于配置不是保证值):
  SBC        328 kbps ≈25ms
  AAC        256 kbps ≈30-60ms
  aptX       352 kbps ≈32ms
  LDAC 990   990 kbps ≈50-100ms
  Opus        96 kbps ≈20-40ms
```

- SBC 帧 128 samples；44.1k×20ms=882 samples → 7 帧，约 833B/packet。
- A2DP 走 L2CAP/AVDTP，媒体包通常 20ms；端到端延迟还包括手机编码、耳机缓冲、DSP/功放。
- `start/suspend` 是 AVDTP 流控；断开/重连要清理 jitter buffer。

## HFP/SCO 通话链

```text
手机 ↔ RFCOMM/HFP 控制（AT 命令/状态） ↔ 耳机
手机 ↔ SCO/eSCO 同步语音通道 ↔ 耳机（CVSD/mSBC）
```

- SCO/eSCO 是同步通道，带宽固定（CVSD 64kbps 量级），与 A2DP 抢 RF 时间。
- 通话时通常暂停 A2DP，保留 HFP；麦克风采集/降噪/回声消除在耳机 DSP。
- 来电/去电/音量/麦静音由 HFP AT 命令协商；蓝牙标准与手机实现差异要兼容测试。

## 延迟与兼容性

- Classic 音频端到端延迟常见 100–250ms（SBC/AAC + 缓冲）；游戏模式用低延迟 codec/小缓冲。
- 手机厂商对 codec 支持不同（AAC/aptX/LDAC），产品要 fallback 到 SBC。
- 多点连接（手机+电脑）切换要处理 A2DP/AVRCP/HFP 状态与音频路由。
- 认证/蓝牙商标需 SIG qualification；射频/EMC 另做 FCC/CE/SRRC。

## 踩雷集锦

1. **只连 A2DP 不连 AVRCP**：手机控制/音量不同步。
2. **以为 HFP 一定走 A2DP 通道**：通话走 SCO/eSCO，另一条链路。
3. **codec 协商失败不 fallback**：直接无声；必须先 SBC。
4. **忽略 20ms 包与抖动缓冲**：延迟大或断音。
5. **多点切换不清理状态**：两个设备声音混/路由错。

## 动手练习

1. 把 `18_a2dp_sim.py` 的包长从 20ms 改到 10ms，算 SBC 帧数与码率。
2. 画出“来电时 A2DP→HFP→挂断回 A2DP”的状态与音频路由。
3. 列一个 A2DP 无声排查清单：连接状态、codec、流状态、音量、路由、日志。

## 本章重点整理

- Classic 音频 = A2DP（音乐）+ AVRCP（控制）+ HFP（通话）+ SCO/eSCO（语音承载）。
- A2DP 是状态机：连接→协商→start/suspend；SBC 是强制 fallback。
- 通话与音乐走不同链路，切换要暂停/恢复与路由管理。
- 延迟/兼容性/多点/认证是产品化重点。

## 自我检核

- [ ] 能说出 A2DP/AVRCP/HFP 各自职责
- [ ] 能解释 SCO/eSCO 与 A2DP 的差异
- [ ] 能算 20ms SBC 包帧数/码率
- [ ] 能列出 A2DP 无声的 4 个检查点

## 延伸阅读

- **[A2DP Specification](https://www.bluetooth.com/specifications/specs/advanced-audio-distribution-profile-1-4/)** — Bluetooth SIG
  - **读哪里**：codec 协商、AVDTP、SBC 配置。
- **[HFP Specification](https://www.bluetooth.com/specifications/specs/hands-free-profile-1-8/)** — Bluetooth SIG
  - **读哪里**：HFP 状态、SCO 建立、AT 命令。
- **[AVRCP Specification](https://www.bluetooth.com/specifications/specs/audio-video-remote-control-profile-1-6-2/)** — Bluetooth SIG
  - **读哪里**：播放控制、音量、元数据。

→ [Ch 19 LE Audio](./19-le-audio.md)
