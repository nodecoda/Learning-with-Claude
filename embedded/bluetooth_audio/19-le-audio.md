# Ch 19 — LE Audio：LC3、CIS/BIS、BAP/CAP 与 Auracast

> **目标**：理解 LE Audio 的架构与关键概念：LC3 帧、ISO 等时通道（CIS/BIS）、BAP/CAP/PACS/ASCS/BASS、Auracast 广播与 TWS 多流同步；能比较 Classic 与 LE Audio 的延迟/功耗/能力。

> **环境**：`.scratch/radar-env/bin/python`，脚本 [`code/19_le_audio.py`](./code/19_le_audio.py) 已实测；真实 LE Audio 栈/手机兼容性为 `guided`。

## 为什么需要这个？

LE Audio 是蓝牙音频的下一代数：手机、TWS、助听器、Auracast 广播都在切。面试会问：

- CIS 和 BIS 有什么区别？
- LC3 为什么比 SBC 适合 LE Audio？
- BAP/CAP 是什么关系？
- Auracast 怎么工作？
- LE Audio 为什么延迟/功耗更好？

## LE Audio 架构

```text
Application/Profile: CAP (Common Audio Profile) / BAP (Basic Audio Profile)
                     / PACS / ASCS / BASS / VCP / MICP ...
        │
GATT 控制面：服务发现、codec 能力、流控制、状态通知
        │
ISO 音频面：CIS（点对点）/ BIS（广播）
        │
BLE Link Layer / PHY
        │
LC3 Codec（10ms 帧，24–320kbps）
```

- **控制面**走 GATT（发现能力、配置流、启停）；
- **音频面**走 ISO 等时通道，按固定间隔传 LC3 帧；
- **BAP** 定义单播/广播音频的基本互操作；**CAP** 把多个 BAP 流组合成“听音乐/通话”等用例；
- **PACS** 暴露 codec 能力；**ASCS** 控制音频流；**BASS** 管理广播源。

## CIS 与 BIS

| 类型 | 拓扑 | 典型 | 特点 |
|---|---|---|---|
| CIS | 点对点等时连接 | TWS 左右耳、助听器 | 每个 CIS 独立时序，可同步 |
| BIS | 广播等时流 | Auracast | 无连接，任何接收者都可听 |

TWS 常见两条 CIS（左/右），或一条 CIS 带双声道；主从同步、丢包恢复要一起设计。Auracast 用 BIS 广播，场馆/电视/机场可同时给无限接收者。

## BAP 状态流程

脚本模拟：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/19_le_audio.py
```

```text
timeline: adv:ADVERTISING(adv) | connect:CONNECTED(connect) | enable_stream:STREAMING(enable CAP/BAP) | suspend:SUSPENDED(suspend) | enable_stream:STREAMING(resume)
cis=2 frame_ms=10 @48kHz samples/frame=480 payload=120B seq_first=[1, 2, 3]
two CIS payload per 10ms = 240 B -> 192 kbps (plus ISO/LL overhead)
Auracast: BIS 广播一条/多条流，无连接；CIS 是点对点等时通道；两者都靠大 ACL 区间承载
comparison (nominal, 以实际配置/芯片为准):
  Classic A2DP: 20ms SBC 包, 约 200-350kbps, 端到端 100-250ms
  LE Audio LC3: 10ms 帧, 24-320kbps, 端到端 30-100ms, 多流同步/助听器/广播天然支持
```

- 96kbps LC3、10ms 帧 → 120B/帧；左右双 CIS → 192kbps + 协议开销。
- ISO 间隔常见 10ms；一个 CIS 可以有多个子事件/重传，抗干扰靠调度。
- 低延迟/低功耗来自 LC3 低码率 + 10ms 小帧 + ISO 调度，但实际取决于芯片/手机。

## 与 Classic A2DP 对比

| 维度 | Classic A2DP | LE Audio |
|---|---|---|
| Codec | SBC 强制，AAC/aptX 可选 | LC3 强制 |
| 帧长 | 20ms 常见 | 10ms（或 7.5ms） |
| 多流 | 通常单流/TWS 私有转发 | 原生多 CIS/BIS |
| 广播 | 无 | Auracast |
| 助听器 | 不友好 | 设计目标之一 |
| 功耗 | 较高 | 更低（目标） |
| 兼容 | 极好 | 需手机/耳机支持 |

## 踩雷集锦

1. **把 CIS 当 BIS**：CIS 点对点，BIS 广播；配置/API 完全不同。
2. **以为 LE Audio 一定低延迟**：抖动缓冲/手机/芯片/多流会拉高。
3. **忽略 ISO 调度与重传**：干扰下丢包/延迟抖动；要看链路预算与事件长度。
4. **控制面/音频面混淆**：GATT 配流 ≠ 音频数据在 GATT 里。
5. **手机支持不完整**：协议对了也可能没声音；要查手机/芯片兼容矩阵。

## 动手练习

1. 算 48kbps、10ms、双 CIS 的每帧字节数与总码率。
2. 画出 TWS 左右耳两条 CIS 的同步关系（主时钟、ISO 间隔、重传）。
3. 列 3 个 Classic → LE Audio 迁移风险：手机、codec、TWS、产测。

## 本章重点整理

- LE Audio = GATT 控制面 + ISO 音频面 + LC3 codec。
- CIS 点对点（TWS/助听器），BIS 广播（Auracast）；多流同步是核心能力。
- BAP/CAP/PACS/ASCS/BASS 分别负责基础音频、用例、能力、流控制、广播源。
- 延迟/功耗改善来自 LC3 小帧/低码率/ISO 调度，但需实测。

## 自我检核

- [ ] 能解释 CIS 与 BIS 的差异
- [ ] 能说出 BAP/CAP/PACS/ASCS/BASS 的职责
- [ ] 能算 LC3 帧大小/双 CIS 码率
- [ ] 能列出 LE Audio vs A2DP 的 4 个差异

## 延伸阅读

- **[Basic Audio Profile (BAP)](https://www.bluetooth.com/specifications/specs/basic-audio-profile-1-0/)** — Bluetooth SIG
  - **读哪里**：单播/广播音频、codec 配置、流状态。
- **[LC3 Specification](https://www.bluetooth.com/specifications/specs/low-complexity-communication-codec-1-0/)** — Bluetooth SIG
  - **读哪里**：10ms 帧、码率、PLC。
- **[Auracast / Broadcast Audio](https://www.bluetooth.com/auracast/)** — Bluetooth SIG
  - **读哪里**：BIS/BASS、广播源/接收者；产品场景参考。

→ [Ch 20 音频管线与 DSP](./20-audio-pipeline-dsp.md)
