# Ch 17 — 音频 Codec：SBC、AAC、aptX、LC3 与 ADPCM 实测

> **目标**：理解波形/感知/混合编码的差异与延迟/码率/复杂度取舍；能用 IMA ADPCM 实测压缩比与 SNR，能估算 LC3 帧大小并解释为什么蓝牙音频选这些 codec。

> **环境**：`.scratch/radar-env/bin/python` + NumPy，脚本 [`code/17_audio_codec.py`](./code/17_audio_codec.py) 已实测。

## 为什么需要这个？

音频产品面试高频：

- A2DP 为什么默认 SBC？音质差在哪？
- aptX/LDAC 更高码率，为什么延迟不一定更低？
- LE Audio 为什么用 LC3？和 SBC 比强在哪？
- 通话为什么用 CVSD/mSBC，而不是 A2DP 的 codec？
- 丢包/抖动时 codec 怎么影响听感？

## 编码器分类

| 类型 | 思路 | 例子 | 特点 |
|---|---|---|---|
| 波形编码 | 直接逼近 PCM 波形 | PCM、ADPCM、CVSD | 简单、低延迟、码率高 |
| 感知编码 | 利用听觉掩蔽 | MP3、AAC、LC3、Opus | 码率低、延迟/复杂度高 |
| 混合/专用 | 预测+变换+熵编码 | aptX、LDAC | 蓝牙生态专用、授权/兼容性 |

## IMA ADPCM 实测

ADPCM 用差分+自适应步长，4bit/样本，压缩 4:1。脚本在 8kHz、440Hz 正弦上实测：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/17_audio_codec.py
```

```text
IMA ADPCM: samples=4000 pcm_bytes=8000 adpcm_bytes=2000 ratio=4.0:1
bitrate@8kHz=32 kbps SNR=25.29 dB max_err=19072
LC3 10ms frame sizes (bitrate*frame_ms/8):
   24 kbps ->  30 B/frame (10ms @48kHz = 480 samples)
   32 kbps ->  40 B/frame (10ms @48kHz = 480 samples)
   48 kbps ->  60 B/frame (10ms @48kHz = 480 samples)
   64 kbps ->  80 B/frame (10ms @48kHz = 480 samples)
   96 kbps -> 120 B/frame (10ms @48kHz = 480 samples)
  124 kbps -> 155 B/frame (10ms @48kHz = 480 samples)
  160 kbps -> 200 B/frame (10ms @48kHz = 480 samples)
```

- 8kHz 语音 32kbps 的 ADPCM 可接受；音乐需要更高码率/感知编码。
- 逐帧重置状态利于丢包恢复，但会牺牲压缩质量；流式 codec 需权衡状态延续/独立帧。

## 常见蓝牙 codec 对比

| Codec | 典型码率 | 延迟（量级） | 特点 |
|---|---|---|---|
| SBC | 128–345kbps | 20–40ms | A2DP 强制，兼容性最好 |
| AAC | 128–256kbps | 30–60ms | 苹果生态好，授权/实现差异 |
| aptX | 352kbps | ~32ms | 高通生态，低延迟变体 |
| LDAC | 330/660/990kbps | 50–100ms | 高码率，干扰敏感 |
| LC3 | 24–320kbps | 10ms 帧，~20–30ms | LE Audio 强制，低功耗/低延迟 |
| Opus | 6–510kbps | 20–40ms | 通用互联网/低延迟，蓝牙非默认 |
| CVSD/mSBC | 64kbps 左右 | 低 | HFP 通话 |

码率/延迟是“配置相关”的典型值，不是保证值；产品要实测兼容性和端到端延迟。

## LC3 为什么适合 LE Audio

- 10ms 帧（也支持 7.5ms），帧长小 → 延迟低、抗丢包；
- 24–320kbps 可调，低码率下音质/功耗平衡好；
- 丢包隐藏/PLC 与 LC3 帧结构配合；
- 支持单播 CIS（TWS）与广播 BIS（Auracast），多流同步。

## 打包与丢包

```text
PCM 帧(10/20ms) → codec 帧 → RTP/ISO 包头 → BLE/ACL 包 → 空中
```

- 每包要有 sequence/timestamp，接收端按序重排；
- 丢包时 PLC 用前一帧/基音延拓/舒适噪声，不能直接静音；
- 帧太小 → 包头占比高；帧太大 → 延迟/丢包影响大。

## 踩雷集锦

1. **把码率当音质唯一指标**：编码器、内容、耳机、音量、干扰都影响听感。
2. **只看 codec 延迟不看抖动缓冲**：端到端延迟大头常在缓冲/调度。
3. **忽略逐帧状态重置**：ADPCM 等预测编码每帧重置会降低 SNR。
4. **以为 LC3 一定比 SBC 省电**：要看码率、实现、DSP 负载、射频占空比。
5. **丢包直接静音**：click/听感断裂，需要 PLC/交叉淡化。

## 动手练习

1. 改 `17_audio_codec.py` 的输入为 16kHz/两音，观察 SNR。
2. 算 LC3 48kbps、10ms 帧的帧字节数；再算 20ms 包的速率/延迟。
3. 给一个 TWS 产品选码率：48kbps vs 96kbps，列出音质/功耗/抗干扰差异。

## 本章重点整理

- Codec = 压缩算法；码率/延迟/复杂度/兼容性/授权要一起评估。
- SBC 兼容、AAC 生态、aptX/LDAC 高码率、LC3 低功耗低延迟、CVSD 通话。
- 帧大小与丢包恢复/抖动缓冲/PLC 直接相关。
- 实测压缩比/SNR 比背参数更能建立直觉（ADPCM 25.29dB @32kbps）。

## 自我检核

- [ ] 能区分波形/感知/混合编码
- [ ] 能算 LC3 帧大小与码率
- [ ] 能比较 SBC/LC3/CVSD 的用途
- [ ] 能说出丢包时 PLC 为什么重要

## 延伸阅读

- **[LC3 Specification](https://www.bluetooth.com/specifications/specs/low-complexity-communication-codec-1-0/)** — Bluetooth SIG
  - **读哪里**：帧结构、码率、PLC；LE Audio 核心 codec。
- **[A2DP Specification](https://www.bluetooth.com/specifications/specs/advanced-audio-distribution-profile-1-4/)** — Bluetooth SIG
  - **读哪里**：SBC 强制、codec 协商、RTP 承载。
- **[Opus Codec](https://opus-codec.org/)** — Xiph.Org
  - **读哪里**：低延迟/可变码率设计；对比 LC3/SBC 的取舍。

→ [Ch 18 Classic 蓝牙音频](./18-classic-bt-audio.md)
