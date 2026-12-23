# Ch 16 — 数字音频基础：采样、量化、PCM、I2S 与 PDM

> **目标**：掌握采样率/位深/量化噪声/SQNR、PCM/WAV、I2S/TDM/PDM、时钟域与延迟；能解释抗混叠、爆音、位深与采样率为何不能乱选。

> **环境**：`.scratch/radar-env/bin/python` + NumPy 2.5.5，脚本 [`code/16_audio_pcm.py`](./code/16_audio_pcm.py) 已实测。

## 为什么需要这个？

蓝牙音频工程师面试必问：

- 48kHz 和 44.1kHz 差在哪？为什么通话用 8/16kHz？
- 16bit 和 24bit 的 SQNR 差多少？为什么 24bit 不代表“听得更响”？
- 采样率低于 2×信号频率会发生什么？抗混叠滤波器在哪里？
- I2S 的 BCLK/LRCLK/MCLK 怎么算？谁做主时钟？
- 为什么会有爆音/滴答声？（时钟、缓冲、路由、上电顺序）

## 采样与 Nyquist

连续信号 → 采样 → 量化 → PCM 码流。Nyquist：采样率 `Fs` 只能无混叠表示 `f < Fs/2` 的频率；超过部分会折叠到带内。

脚本实测混叠：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/16_audio_pcm.py
```

```text
quantization at 48kHz 997Hz amp=0.8:
   8bit: SQNR= 47.74 dB max_err=0.003937 (统计模型~48.0 dB @amp0.8)
  12bit: SQNR= 71.93 dB max_err=0.000244 (统计模型~72.1 dB @amp0.8)
  16bit: SQNR= 96.11 dB max_err=0.000015 (统计模型~96.1 dB @amp0.8)
  24bit: SQNR=144.27 dB max_err=0.000000 (统计模型~144.3 dB @amp0.8)
alias demo: fs=8000Hz f_in=9000Hz -> aliased frequency=1000Hz
pcm16_100ms=4800 samples bytes=9600 (stereo 48k 16bit = 1536kbit/s)
rule: fs > 2*fmax 只是采样条件；ADC 前端仍需抗混叠滤波，DAC 后端需重建滤波
```

- 9kHz 用 8kHz 采样，折叠到 `|9000 - 8000| = 1000Hz`，听起来变成 1kHz 音。
- 16bit 满幅理论 SQNR ≈ 98.1dB；amp=0.8 时约减 1.9dB。24bit 理论约 146dB，受模拟前端/时钟/电源限制，实际远达不到。
- 脚本样例是单声道 100ms：48000×0.1=4800 个采样，16bit → 9600 字节；若做立体声 48k/16bit，码率是 48000×16×2 = 1.536Mbps。脚本括号按 `48000×16bit×2 声道 / 1000` 给出 1536kbit/s；不要把“单声道 100ms 字节数”和立体声码率混为一谈，真实配置要按声道数与位深逐项算。

## PCM 与 WAV

- PCM：每个采样点按位深存 2/3/4 字节；16bit 常用 signed little-endian。
- WAV：RIFF 头 + fmt + data；采样率/声道/位深写在头里。
- 蓝牙音频包：SBC/LC3 等把一段 PCM 帧编码后放进 RTP/ISO 包；接收端再解码回 PCM。
- 增益/削波：0dBFS 是数字满幅；超过会 clipping，产生谐波。

## I2S / TDM / PDM

| 接口 | 线 | 特点 | 典型 |
|---|---|---|---|
| I2S | BCLK/LRCLK/DIN/DOUT | 左右声道交替，位时钟=Fs×位宽×2 | codec/DAC/AMP |
| TDM | BCLK/FSYNC/DATA | 多声道时隙复用 | 多麦克风/阵列 |
| PDM | CLK/DATA | 1-bit 脉冲密度，需抽取滤波 | MEMS 麦克风 |

I2S 公式：`BCLK = Fs × 位宽 × 声道数`；MCLK 常见 `256×Fs`。主从方向必须匹配：codec 做 master 时 MCU 收 BCLK/LRCLK；否则反过来。

## 时钟域与延迟

```text
ADC/MIC → I2S/PDM → DSP(采集) → codec → BLE → 对端 codec → DSP → I2S → DAC/AMP
```

- 采集/播放时钟可能不同源，需要异步重采样或帧丢弃/补偿。
- 音频帧周期 10/20ms 决定基本延迟；抖动缓冲再加 20–60ms。
- 时钟漂移（ppm）会累积；TWS 左右耳/手机都要同步。

## 踩雷集锦

1. **只满足 fs>2f 不加抗混叠滤波**：带外噪声折叠进带内。
2. **把 24bit 当“更响”**：位深是动态范围/噪声底，不是音量。
3. **I2S 主从配反**：没有 BCLK/LRCLK 或数据错位。
4. **MCLK/BCLK 比例不匹配**：codec 不工作或采样率偏。
5. **上电/切路由不 mute**：爆音/click 直接进喇叭。

## 动手练习

1. 算 16kHz/16bit 单声道 20ms 一帧的 PCM 字节数。
2. 给 48kHz 24bit 立体声算 BCLK/MCLK，并查你目标 codec 的 MCLK 要求。
3. 解释 9kHz→8kHz 采样的 1kHz 混叠，并设计一个抗混叠滤波器截止频率。

## 本章重点整理

- 采样率决定可表示带宽，位深决定量化噪声/动态范围；两者不是一回事。
- PCM/WAV 是容器/编码；I2S/TDM/PDM 是传输接口；clock domain 是产品稳定性关键。
- 16bit 满幅 SQNR ~98dB，24bit ~146dB 理论但受模拟限制。
- 抗混叠/重建滤波、主从时钟、mute 顺序决定有没有爆音/底噪。

## 自我检核

- [ ] 能算量化 SQNR 与 PCM 码率
- [ ] 能解释混叠与抗混叠滤波
- [ ] 能算 I2S BCLK/MCLK 并说清主从
- [ ] 能列出 3 个音频爆音/底噪来源

## 延伸阅读

- **[Nyquist–Shannon Sampling Theorem](https://en.wikipedia.org/wiki/Nyquist%E2%80%93Shannon_sampling_theorem)** — 基础理论
  - **读哪里**：采样/混叠/重建；配合本章脚本理解。
- **[I2S Bus Specification](https://www.nxp.com/docs/en/data-sheet/I2SBUS.pdf)** — Philips/NXP
  - **读哪里**：BCLK/LRCLK/数据格式、主从时序。
- **[PDM Microphone Interface](https://www.st.com/resource/en/application_note/)** — ST/TI 应用笔记
  - **读哪里**：PDM 时钟、抽取滤波、MEMS 麦克风；对照 I2S。

→ [Ch 17 音频 Codec](./17-audio-codecs.md)
