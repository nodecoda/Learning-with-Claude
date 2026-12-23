# Ch 34 — Track B：蓝牙音频产品工程师路线

> **目标**：把数字音频、A2DP/HFP、LE Audio/LC3、DSP 管线、TWS 同步、电源/声学与音频 SDK 串成 Track B 求职路线；明确纯仿真可验证与厂商板级必须 `guided` 的边界。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/33_career_roadmap.py --track b`](./code/33_career_roadmap.py) 已实测（Track B 复用该脚本，无单独 34 脚本）。BES/Airoha/CSR SDK、声学箱/音频分析仪为 `guided`。

## 为什么需要这个？

Track B 岗位（BES/Airoha/CSR BlueLab 的 TWS 耳机、头戴、音箱、LE Audio 产品）与 Track A 共享 BLE/MCU 地基，但面试重点转向：

- 数字音频基础：采样率/位深/量化、I2S/PDM、码率；
- Classic 蓝牙音频：A2DP/AVRCP/HFP/SCO、SBC；
- LE Audio：LC3、CIS/BIS、BAP/CAP、Auracast；
- 音频管线：抖动缓冲、PLC、AGC/EQ/AEC/ANC、延迟预算；
- TWS：主从同步、漂移、左右耳一致性、多点；
- 硬件：功放/喇叭/麦克风、电源、RF 共存、声学与产测。

只会“调 codec API”不够：面试会问为什么 10ms 帧、为什么 underrun、为什么爆音、为什么左右耳漂移、为什么 A2DP 延迟高、为什么 ANC 功耗大。

## 底层机制

### 1. 音频能力地图

| 能力 | 对应章节 | 面试会问 | 你的证据 |
|---|---|---|---|
| PCM/采样/量化 | Ch 16 | Nyquist、SQNR、混叠、位深 | 量化/混叠实测 |
| Codec | Ch 17 | SBC/AAC/aptX/LC3/Opus 取舍 | 帧大小/码率/SNR 对比 |
| Classic 音频 | Ch 18 | A2DP/AVRCP/HFP/SCO | 状态机 + SBC 打包计算 |
| LE Audio | Ch 19 | LC3/CIS/BIS/BAP/CAP/Auracast | 双 CIS/广播场景计算 |
| 音频管线/DSP | Ch 20 | 抖动缓冲/PLC/AGC/延迟 | 管线仿真 + PLC SNR |
| 音频硬件 | Ch 21 | I2S/PDM/DAC/AMP/耦合电容 | 时钟/功率/截止频率计算 |
| TWS/SoC | Ch 22, 30 | 主从/漂移/多点/ANC | TWS 漂移模型 + 状态机 |
| 电源/RF/调试/产测 | Ch 23–27 | 续航、共存、产测、认证 | 功耗模型 + 产测报告 |

### 2. Track B 项目建议

**项目 1：LE Audio/TWS 音频管线仿真（Practice C / Final 扩展）**

- 16kHz/20ms 帧，ADPCM 或简化 LC3 模型；
- 丢包/乱序/抖动信道，比较 zero/repeat/fade PLC；
- 抖动缓冲深度与总延迟、TWS 漂移补偿；
- 输出 SNR/underrun/延迟/码率报告。

**项目 2：蓝牙音频设备状态机（Practice D / Final 扩展）**

- BLE 控制面 + 音频流 + 低电 + 双 Bank OTA + 故障安全态；
- 遥测/日志/DTC 与测试场景；
- 扩展按键/多点/ANC 路由，做 8+ 场景回归。

**项目 3：音频硬件/功耗评估报告**

- 算 I2S/PDM 时钟、功放功率、耦合电容、电池续航、链路预算；
- 设计产测项与判据；
- 写明哪些是计算/仿真，哪些必须用开发板/音频分析仪验证。

### 3. 12 周路线

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/33_career_roadmap.py --track b
```

实测输出：

```text
Track B — Bluetooth audio product
  W1    数字音频：PCM/I2S/采样率/位深/量化/抗混叠
  W2    音频链路：ADC/MIC→DSP→Codec→DAC/AMP→喇叭
  W3    Classic 蓝牙音频：A2DP/AVRCP/HFP/SCO + SBC
  W4    LE Audio：LC3/CIS/BIS/BAP/CAP/Auracast
  W5    DSP 基础：EQ/AGC/AEC/ANR/PLC/延迟预算
  W6    TWS：主从同步、时钟漂移、多点、ANC/通透
  W7    硬件：I2S/PDM、DAC/AMP、电源、RF 共存、声学
  W8    SDK：BES/Airoha/CSR BlueLab 结构与调试（guided）
  W9-10 项目：LE Audio/TWS 仿真 + 音频指标报告
  W11-12 面试：音频指标 + 功耗/延迟 + 现场 debug
deliverable checklist: 1 firmware/demo, 1 measurable report (latency/power/SNR), 1 debug story, 1 protocol trace
```

### 4. 厂商 SDK 上手（guided）

W8 的 SDK 目标不是背 API，而是读五层结构：Boot/BSP → BT Stack → Audio Framework → DSP/Algorithms → App。至少在开发板上验证：

- 音乐播放（A2DP/SBC 或 LE Audio/LC3）与暂停/恢复；
- 麦克风采集/通话或回环；
- 音量/静音/EQ/ANC 切换，听是否有 pop/底噪；
- 双耳 TWS 连接/断开/主从切换/左右耳同步；
- 低电提示、OTA、产测模式；
- 用电流表/音频分析仪/逻辑分析仪采集证据。

不同厂商 SDK 的 API 与工具链差异大，具体操作以原厂文档/FAE 为准；不要把本课仿真输出当成 SDK 实测。

## 踩雷集锦

1. **只背 codec 名称**：说不出帧长、码率、延迟、丢包恢复和适用场景。
2. **把平均 SNR 当音质**：click、底噪、失真、频响、声道同步、延迟都影响听感。
3. **忽略 TWS 时钟漂移**：单耳仿真正常，双耳播放一段时间就 underrun/overrun。
4. **不懂硬件边界**：I2S 主从/功放增益/耦合电容/地线问题，软件永远调不好。
5. **把厂商 SDK 结果写成仿真结果**：没有开发板/仪器却报“实测”，面试一问就穿帮。

## 动手练习

1. 给 Track B 写一页作品集：3 个项目各列“问题/架构/指标/证据/限制”。
2. 选 1 个 TWS 场景，做延迟预算表：采集/codec/传输/抖动缓冲/解码/DAC/功放各多少 ms。
3. 列出 5 个音频 debug story：爆音、底噪、断音、左右耳不同步、续航短，各写证据与修复。

## 本章重点整理

- Track B 主线：数字音频 → Classic/LE Audio → DSP 管线 → TWS/SoC → 硬件/电源/声学 → 调试/产测。
- 面试重指标与机制：帧长/码率/延迟/SNR/underun/漂移/功耗，不是只会调 API。
- 纯仿真可以量化音频管线与状态机；厂商 SDK/声学/射频必须 `guided` 实测。
- 作品集要有代码、指标报告、debug story 和清晰的验证边界。

## 自我检核

- [ ] 能说出 Track B 的 8 项能力与对应章节
- [ ] 能画完整音频链路并标出延迟来源
- [ ] 能解释 TWS 漂移/PLC/抖动缓冲的关系
- [ ] 能区分仿真证据与厂商 SDK/声学实测

## 延伸阅读

- **[LC3 Specification](https://www.bluetooth.com/specifications/specs/low-complexity-communication-codec-1-0/)** — Bluetooth SIG
  - **读哪里**：10ms 帧、码率、PLC 与实现要求。
- **[A2DP / HFP Specifications](https://www.bluetooth.com/specifications/specs/)** — Bluetooth SIG
  - **读哪里**：Classic 音频协商、SBC、SCO/eSCO 通话链。
- **[Audio Precision / Listen Inc. Measurement Guides](https://www.ap.com/)** — 音频测试仪器厂商
  - **读哪里**：SNR/THD/频响/延迟/声学测试基础；按实际仪器文档使用。
- **[BES / Airoha / Qualcomm 官方资料](https://www.bestechnic.com/)** — 厂商
  - **读哪里**：TWS/LE Audio SDK、ANC、产测与参考设计；需申请/FAE 支持。

→ [Ch 35 面试与系统设计](./35-interview-system-design.md)
