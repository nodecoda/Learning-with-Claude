# Ch 21 — 音频硬件接口：I2S/PDM、DAC/功放与爆音控制

> **目标**：看懂音频 SoC 到麦克风/Codec/功放/喇叭的接口与电气约束；会算 I2S/PDM 时钟、功放输出功率和耦合电容高通截止频率；能解释 pop/click 的硬件与软件成因。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/21_audio_hw.py`](./code/21_audio_hw.py) 已在 Linux x86_64 实测。硬件数值是计算模型，不是某颗 Codec/功放的数据手册实测。

## 为什么需要这个？

蓝牙音频产品大量“软件看起来没问题”的故障，实际发生在音频接口：

- I2S 的 BCLK/LRCLK 主从配反：没有时钟、声道错位、变调；
- PDM 麦克风只给时钟不做抽取滤波：采样率不对、底噪大；
- 功放增益/喇叭阻抗不匹配：声音小、削波、烧喇叭；
- 输出耦合电容太小：低频被切掉，低音发虚；
- 上下电/切路由顺序不对：每次连接/断开都有“啪”一声。

JD 要求“懂数字/模拟电路基础、参与硬件评估”。软件工程师至少要能和硬件工程师一起看原理图、算时钟与功率、定位接口时序。

## 底层机制

### 1. I2S/TDM/PDM 的时钟关系

I2S 的位时钟必须覆盖两个声道和每个样本的位宽：

```text
BCLK = Fs × 位宽 × 声道数
MCLK = 256 × Fs（常见，具体看 Codec/SoC 数据手册）
LRCLK = Fs
```

48kHz、16bit、立体声 → BCLK 为 48k×16×2 = 1.536MHz；24bit 则 2.304MHz，32bit 则 3.072MHz。PDM 麦克风输出 1bit 脉冲密度流，常以 64×Fs 过采样，再在 SoC/Codec 侧做 CIC + 抽取滤波得到 PCM。

### 2. 功放输出与负载

对纯阻性近似：

```text
P = Vrms² / R
```

32Ω 耳机负载上，0.2Vrms 约 1.3mW，0.5Vrms 约 7.8mW，0.8Vrms 约 20mW。实际还要看功放供电、THD、削波、效率、喇叭灵敏度；不能只看“标称 20mW”就认为听感足够。

### 3. 输出耦合电容与低频

单端输出常用隔直电容加负载构成高通：

```text
fc = 1 / (2π × R_load × C_coupling)
```

32Ω 负载下，10µF 截止约 497Hz，会明显切掉低音；47µF 约 106Hz；100µF 约 50Hz；220µF 约 23Hz。电容越大低频越好，但体积/成本/浪涌也增加。若用差分/无电容架构，约束不同，仍要检查 DC 偏置与共模范围。

### 4. 上电/关断与 pop 音

典型顺序：先建立 DAC/Codec 偏置和静音状态 → 使能功放 → 缓慢解除 mute → 播放；关断时先 mute → 关功放 → 停 DAC/时钟。RF 发射、功放电源切换、地线回流也会耦合到音频地；需要去耦、分地、屏蔽与走线隔离。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/21_audio_hw.py
```

```text
I2S 48000Hz 16bit stereo -> BCLK=1.536MHz
I2S 48000Hz 24bit stereo -> BCLK=2.304MHz
I2S 48000Hz 32bit stereo -> BCLK=3.072MHz
PDM 64x oversampling -> PDM_CLK=3.072MHz (单 bit 位流，需 CIC/抽取滤波)
amp into 32Ω Vrms=0.2V -> P=1.3mW
amp into 32Ω Vrms=0.5V -> P=7.8mW
amp into 32Ω Vrms=0.8V -> P=20.0mW
output coupling C= 10uF + 32Ω load -> high-pass fc=497.4Hz
output coupling C= 47uF + 32Ω load -> high-pass fc=105.8Hz
output coupling C=100uF + 32Ω load -> high-pass fc=49.7Hz
output coupling C=220uF + 32Ω load -> high-pass fc=22.6Hz
pop/click: 上电/使能功放前先建立 DAC 偏置与静音，关断时先 mute 再断电；RF TX 时注意 2.4GHz 耦合到音频地
```

## 接口检查表

| 检查项 | 软件/固件要确认什么 | 常见错误 |
|---|---|---|
| I2S 主从 | 谁产生 BCLK/LRCLK，格式是 I2S 左对齐还是 TDM | 两边都做主/都做从 |
| 采样率 | MCLK/BCLK 比例、PLL 能否整除 | 48k 输出实际 44.1k，变调 |
| 位宽/声道 | 16/24/32bit、slot 数、左右声道映射 | 声道交换、低 8 位错位 |
| PDM | 时钟频率、抽取滤波、麦克风 L/R 选择 | 只给时钟不做滤波 |
| 功放 | 供电、增益、静音脚、限流/热保护 | 开机顺序反了导致 pop |
| 隔直 | 输出是单端/差分、负载阻抗、截止频率 | 10µF 切低音或电容耐压不足 |

## 踩雷集锦

1. **只看 BCLK 不算 MCLK**：Codec 需要 256×Fs 的 MCLK，主控给不出来就不工作。
2. **功放先开、DAC 后开**：上电瞬间 DC 跳变直接“啪”一声。
3. **输出电容按“越大越好”无脑选**：体积、成本、浪涌和关断时间都会受影响。
4. **把 32Ω 当恒定电阻**：真实耳机是复合负载，频响和相位随频率变化。
5. **RF 与音频地随意共用**：2.4GHz 突发电流耦合进麦克风/功放，出现底噪或断续。

## 动手练习

1. 算 44.1kHz、24bit、立体声的 BCLK；若 Codec 要求 MCLK=256×Fs，MCLK 是多少？
2. 把输出耦合电容从 47µF 改到 100µF，算截止频率并说明低音变化。
3. 写一个上电/关断顺序伪代码，要求任何异常复位都先让功放静音。

## 本章重点整理

- I2S 看 BCLK/LRCLK/MCLK 与主从；PDM 看过采样与抽取滤波。
- 功放功率用 `Vrms²/R` 估算，实际还要看效率、失真、喇叭灵敏度。
- 隔直电容与负载构成高通，电容值直接决定低频下限。
- pop/click 多半是偏置、mute、电源与地回流顺序问题，不是“软件音量没调好”。

## 自我检核

- [ ] 能算 48kHz/24bit 立体声的 BCLK 与 MCLK
- [ ] 能解释 PDM 为什么要抽取滤波
- [ ] 能算 32Ω 负载上的输出功率与耦合电容截止频率
- [ ] 能列出上电/关断防 pop 的顺序

## 延伸阅读

- **[I2S Bus Specification](https://www.nxp.com/docs/en/data-sheet/I2SBUS.pdf)** — NXP
  - **读哪里**：BCLK/LRCLK/数据对齐、主从时序。
- **[PDM Microphone Interface](https://www.st.com/resource/en/application_note/)** — ST/TI 应用笔记
  - **读哪里**：PDM 时钟、CIC/抽取滤波、麦克风布局。
- **[Audio Amplifier Design Basics](https://www.ti.com/lit/an/sloa)** — TI 应用笔记
  - **读哪里**：功放效率、输出功率、pop/click 抑制与 PCB 地线。

→ [Ch 22 音频 SoC 与 SDK](./22-audio-soc-sdk.md)
