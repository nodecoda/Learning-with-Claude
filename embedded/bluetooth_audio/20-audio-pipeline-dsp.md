# Ch 20 — 音频管线与 DSP：抖动缓冲、PLC、AGC 与延迟预算

> **目标**：把“麦克风 → ADC/DSP/codec → 无线 → 抖动缓冲 → 解码 → DAC/AMP”串成一条可测量管线；理解抖动、丢包隐藏、AGC、延迟预算与 clock drift 的相互影响。

> **环境**：`.scratch/radar-env/bin/python` + NumPy，脚本 [`code/20_audio_pipeline.py`](./code/20_audio_pipeline.py) 已实测。

## 为什么需要这个？

音频产品“能出声”与“好听/稳定”之间隔着一条管线：

- 网络/BLE 抖动 → 抖动缓冲；
- 丢包 → PLC（重复/淡出/基音延拓/舒适噪声）；
- 音量差异 → AGC/限幅；
- 时钟漂移 → underrun/overrun；
- 延迟太大 → 通话/游戏体验差。

只会调 codec API，不会设计管线，就无法定位爆音、断续、延迟。

## 典型管线

```text
MIC/ADC → 采样(I2S/PDM) → AEC/NS/AGC/EQ → codec 编码 → 打包/发送
手机/对端 → BLE/ISO → 抖动缓冲 → 解码 → PLC → 混音/EQ → DAC → AMP → 喇叭
```

- **采集侧**：降噪/回声消除需要参考信号（播放数据）；AGC 防削波，但要留 headroom。
- **传输侧**：包序号/时间戳；抖动缓冲按目标深度预缓冲。
- **播放侧**：PLC 补丢包；resampler 处理时钟差；limiter 防爆音。

## 抖动缓冲与 PLC 实测

脚本构造 12 帧 10ms 信号，丢第 4/5 帧，比较 zero/repeat/fade（线性衰减）三种 PLC：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/20_audio_pipeline.py
```

```text
plc=zero   lost=2 SNR=  7.69 dB peak=0.716 rms=0.360
plc=repeat lost=2 SNR=  3.81 dB peak=0.716 rms=0.395
plc=fade   lost=2 SNR=  5.69 dB peak=0.716 rms=0.373
AGC input_rms=0.040 gain=5.06 output_rms=0.200 peak=0.362
latency: target_depth=3 frames -> 30 ms jitter buffer + codec/DSP + RF; 20ms 包需更大缓冲但抗抖动更强
```

结论不是“zero 最好”，而是：

- zero 的 SNR 在该正弦上不差，但会硬切产生 click；
- repeat 若相位不连续，SNR 更差且可能听到重复音；
- fade 更平滑但能量/SNR 下降；
- 真实 PLC 会用基音延拓/舒适噪声/交叉淡化，按语音/音乐调参。

## AGC 与限幅

```text
rms_measure → target_rms/rms → gain clamp → multiply → clip
```

- 输入太小放大，太大压缩；要有 attack/release，避免泵音。
- 先留 headroom，再 limiter；不要靠硬 clip。
- 麦克风偏置/增益/ADC 满幅要硬件+软件一起调。

## 延迟预算

```text
采集缓冲 + codec 编码 + 打包 + 无线/重传 + 抖动缓冲 + 解码 + DSP + DAC/AMP
```

- 10ms 帧：codec+传输约 20–40ms；20ms 帧：再加 10–20ms。
- 抖动缓冲 2–3 帧（20–60ms）是常见起点；丢包多/网络差要加深，但延迟增加。
- 通话还要 AEC 尾长/双讲检测，延迟预算更紧。

## 时钟漂移与缓冲水位

- 发送/接收时钟 ppm 差会累积：10ms 帧、20ppm → 每 5000 帧差 1 帧。
- 缓冲水位高 → 加延迟；水位低 → underrun；需要漂移补偿（丢/补帧、异步重采样）。
- TWS 左右耳还要互相同步；主从音频帧序号要一致。

## 踩雷集锦

1. **只看 SNR 不听 click**：zero 填充 SNR 可能更高但听感更差。
2. **抖动缓冲太小**：抖动一来就 underrun；太大延迟超预算。
3. **AGC 没 attack/release**：音量泵动/呼吸噪声。
4. **忽略采集/播放时钟域**：越播越漂，最后 underrun/overrun。
5. **PLC 直接重复整帧**：相位突变/重复音；要交叉淡化/基音延拓。

## 动手练习

1. 把 `20_audio_pipeline.py` 的丢包改成连续 4 帧，比较三种 PLC。
2. 算 10ms 帧、目标延迟 60ms 下，抖动缓冲/编码/传输各分多少。
3. 设计一个 AGC：目标 RMS、最大增益、attack/release、clip 限幅。

## 本章重点整理

- 音频管线是采集→DSP/codec→传输→抖动缓冲→解码/PLC→DAC/AMP 的实时链。
- 抖动缓冲/PLC 是抗丢包/抖动的核心，SNR 不是唯一指标（click/听感同样重要）。
- AGC/limiter/headroom 决定音量与失真；时钟漂移决定缓冲水位。
- 延迟预算要覆盖整条链路，不能只算 codec。

## 自我检核

- [ ] 能画出完整音频管线并标出延迟
- [ ] 能解释 zero/repeat/fade PLC 的听感差异
- [ ] 能算抖动缓冲深度与总延迟
- [ ] 能说出时钟漂移导致的两种故障

## 延伸阅读

- **[WebRTC Audio Processing](https://webrtc.googlesource.com/src/)** — WebRTC
  - **读哪里**：AEC/NS/AGC、jitter buffer、PLC；工业级实现参考。
- **[ITU-T G.711/G.722](https://www.itu.int/rec/T-REC-G/en)** — ITU
  - **读哪里**：语音 codec 与丢包隐藏；理解 PLC 标准做法。
- **[LC3 PLC](https://www.bluetooth.com/specifications/specs/low-complexity-communication-codec-1-0/)** — Bluetooth SIG
  - **读哪里**：LC3 丢包隐藏；LE Audio 产品必读。

→ [Ch 21 音频硬件接口](./21-audio-hardware-interface.md)
