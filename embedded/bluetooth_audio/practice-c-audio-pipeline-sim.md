# 练习 C — 音频管线与丢包隐藏仿真

## 目标

把 16kHz/20ms 的 PCM 音频经过 ADPCM 编码、丢包/抖动信道、按序重排、抖动缓冲和三种 PLC（zero/repeat/fade）播放，量化码率、SNR、underrun 与总延迟。

## 背景与动机

音频产品的真实问题不是“codec 压缩比多少”单独一项，而是“丢包 + 抖动 + 缓冲深度 + PLC + 延迟”的组合。这个练习让你用 NumPy 跑一条可重复的端到端管线，观察同一份音频在不同 PLC 策略下的 SNR 和听感取舍，并理解 20ms 帧、3 帧缓冲（60ms）如何变成 80ms 基础延迟。

## 任务规格

1. 生成 25 帧、每帧 20ms、16kHz 的双音信号（440Hz + 880Hz）；
2. 用 Ch 17 的 IMA ADPCM 编码/解码做逐帧独立压缩（每帧重置状态，模拟更容易丢包恢复的流式策略）；
3. 信道：给定丢包序号集合 `drop` 和抖动表 `jitter`，按到达时隙排序并支持乱序；
4. 播放：深度 `depth` 帧的抖动缓冲；缺失帧按 `zero`/`repeat`/`fade` 三种 PLC 补齐；
5. 指标：PCM 字节、ADPCM 字节、压缩比、codec SNR、三种 PLC 的 SNR、underrun 数、抖动缓冲 ms、总延迟 ms；
6. 写 pytest 验证帧大小/编解码回环、丢包重排、PLC 填满、管线指标与确定性。

## 如果你卡住了

- 帧长：`16000 × 20ms = 320 samples`；16bit PCM 每帧 640B，25 帧 16000B；ADPCM 约 4:1 → 4000B；
- 抖动缓冲深度 3 帧 = 60ms；首帧要等 3 帧才播，基础延迟约 `(depth+1)×20ms = 80ms`（含编码/解码/播放语义的简化）；
- 丢包时 `zero` 填零、`repeat` 重复上一帧、`fade` 把上一帧线性淡出；真实 PLC 还会用基音延拓/舒适噪声/交叉淡化；
- SNR 只反映与原始信号的误差，不能完全代表听感：zero 可能 SNR 不差但会硬切 click，repeat 可能相位不连续；
- `simulate_channel` 返回 `(到达时隙, 序号, 帧)`；播放时先按到达时隙排序，再按 seq 索引缓冲。

## 完整参考解答

代码：[`code/practice_c_audio.py`](./code/practice_c_audio.py)，测试：[`code/practice_c_test.py`](./code/practice_c_test.py)。

运行：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/practice_c_audio.py
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/bluetooth_audio/code/practice_c_test.py
```

实测输出：

```text
audio: fs=16000 frame_ms=20 frames=25 pcm_bytes=16000 adpcm_bytes=4000 ratio=4.0:1
codec: frame-independent IMA ADPCM SNR=16.22 dB (每帧重置状态，便于丢包恢复)
channel: dropped=[5, 6, 17] jitter_depth=3 underruns=3 jitter_ms=60 total_latency_ms=80
plc: zero_snr=9.19 dB repeat_snr=5.64 dB fade_snr=7.51 dB
note: 播放端先按序号重排再播放；零填充 SNR 可能不差但会有 click，fade/repeat 更重听感；真实 PLC 用基音延拓/舒适噪声
```

测试结果：`5 passed`（练习 C）。

关键点：

- 3 个丢包对应 3 次 underrun（PLC 填充）；抖动/丢包模型是可复现的，便于对比策略；
- `fade_snr` 低于 `zero_snr` 并不表示 fade 更差：zero 在该正弦上能量误差可能小，但硬切会有 click；真实产品要听感+指标一起评估；
- 若把 `depth` 增大，underrun 可能减少但延迟线性增加，这是 Ch 20 的缓冲权衡。

## 验收标准

- [ ] 25 帧、20ms、16kHz 的 PCM 为 16000B，ADPCM 为 4000B（4:1）；
- [ ] `drop={5,6,17}` 产生 3 次 underrun，`jitter_ms=60`、`total_latency_ms=80`；
- [ ] 编解码回环 SNR > 10dB，三种 PLC 均能填满 25 帧输出；
- [ ] 信道模拟能覆盖乱序/抖动并保持帧序号；
- [ ] `pytest` 5 项全过，重复运行结果一致。

## 指标解读

- **codec SNR**：只衡量波形压缩误差，不代表听感；约 16dB 的 4:1 ADPCM 是可接受的教学压缩比。
- **PLC SNR**：zero 可能在该正弦上“看起来”比 fade 高，但硬切会带来 click；fade 的能量下降换来了平滑。
- **underrun**：本模型把“缺失帧”直接计为 underrun；真实播放器会用重传/PLC/缓冲水位共同判断。
- **总延迟**：`(depth+1)×frame_ms` 是简化语义，真实链路还要加采集、编码、传输、解码、DAC/功放。

## 数据流与帧布局

```text
PCM 25帧(320 samples/帧) → 每帧 ADPCM 编码 → 信道(丢包/抖动/乱序)
  → 到达表(时隙, seq, frame) → 按 seq 放抖动缓冲 → 按播放时隙取帧
  → 缺帧：zero / repeat / fade → 拼接输出 → 与原始 PCM 算 SNR
```

- 一帧 PCM = 320 samples × 2 bytes = 640B；一帧 ADPCM ≈ 160B；25 帧分别为 16000B/4000B；
- 播放时隙 `play_t = depth + seq`，先收齐到达时隙 ≤ `play_t` 的帧，再按 seq 取；
- 丢包时 `underruns += 1`，然后按所选 PLC 填一帧；
- 如果要做真实蓝牙音频仿真，可把 `FRAME_MS` 改 10ms、`FS` 改 48kHz，观察帧字节与缓冲延迟变化。
- 记住：缓冲区深度是延迟与抗抖动之间的旋钮，不是越大越好。

## 扩展挑战

1. 把 `jitter` 改成随机分布并做 100 次蒙特卡洛，统计 underrun/延迟分布；
2. 实现“重复+交叉淡化”PLC，比较 SNR 与边界突变；
3. 加一个简化的 LC3 码率模型：`frame_bytes = bitrate × frame_ms / 8`，比较 48/96/160kbps 下的缓冲/延迟。

## 自我检核

- [ ] 能算 PCM/ADPCM 帧字节与压缩比
- [ ] 能解释 3 帧抖动缓冲为什么产生 80ms 基础延迟
- [ ] 能比较 zero/repeat/fade 的 SNR 与听感风险
- [ ] 能说出 underrun 与丢包/缓冲深度的关系

→ [Ch 23 原理图与模拟基础](./23-schematic-analog-basics.md)
