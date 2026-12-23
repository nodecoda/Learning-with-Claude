# Ch 25 — 电源、电池与热：平均电流、续航与低功耗优化

> **目标**：会把连接事件/音频播放拆成平均电流；能算电池续航并解释实际偏差；知道怎样用仪器验证低功耗、怎样按产品场景排序优化项。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/25_power_budget.py`](./code/25_power_budget.py) 已实测。脚本使用明确假设值（sleep=2µA、TX=8mA、event=2ms、200mAh），不是某型号数据手册结论；实测需功耗分析仪/电流探头（`guided`）。

## 为什么需要这个？

“续航 12 小时”不是写出来的，是每个连接事件、每帧音频、每次唤醒累加出来的：

- 连接间隔 7.5ms 的 BLE 传感器可能比 100ms 更耗电；
- 音频播放里 DSP/codec/功放占大头，BLE 不是主要功耗；
- 深睡 2µA 但每秒醒 1000 次，平均电流照样高；
- 功放效率、喇叭阻抗、音量、ANC 模式都改变续航；
- 电池容量随温度/放电倍率/老化下降，标称 mAh 不是可用 mAh。

软件工程师要能算预算、能被测量数据证伪、能按收益排序优化。

## 底层机制

### 1. BLE 平均电流模型

简化：每个连接事件有固定 TX/RX 活跃时间和瞬时电流，其余时间睡眠：

```text
duty = event_time / interval
I_avg = I_sleep + (I_tx × duty)
```

脚本用 2ms event、8mA TX、2µA sleep：7.5ms 间隔约 2135µA，15ms 约 1069µA，30ms 约 535µA，100ms 约 162µA。真实还要加 RX、MCU 唤醒、协议栈处理、DC-DC/LDO 效率和连接事件延长/重传。

### 2. 电池续航

```text
T_hours = Capacity_mAh / I_avg_mA
```

200mAh、平均 16.6mA（DSP/codec 4mA + 功放 12mA + BLE 0.6mA）约 12.0 小时；400mAh 约 24.1 小时。实际可用容量考虑温度、放电倍率、老化、保护板截止电压、转换效率，常按 70–90% 折减；低电量时功耗/提示音/充电策略也要考虑。

### 3. 低功耗模式与唤醒

- Sleep/Stop/Standby/Deep Sleep 的电流与唤醒延迟不同；BLE 连接期间通常不能无限深睡；
- 音频播放时 DSP/Codec/DMA 必须保持低延迟时钟；蓝牙空闲时可关功放/Codec；
- 唤醒源要能唤醒但别误触发；唤醒后快速恢复时钟、DMA、Radio 调度；
- 看门狗必须继续喂，不能让深睡把系统变成“永远不醒”。

### 4. 热与充电

- LDO 损耗、功放、充电 IC、射频 PA 是主要热源；小体积 TWS 热阻高；
- 充电曲线 CC/CV、NTC 温度保护、低电保护、耳机仓充电管理都要与软件状态机配合；
- 高温会加速电池老化/降低容量，软件可在过温时降音量、禁 ANC/快充或提示。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/25_power_budget.py
```

```text
assumptions: sleep=2uA, radio TX=8mA, event=2ms, battery=200mAh, no audio
  interval=  7.5ms avg= 2135.3uA life=    93.7h
  interval= 15.0ms avg= 1068.7uA life=   187.1h
  interval= 30.0ms avg=  535.3uA life=   373.6h
  interval=100.0ms avg=  162.0uA life=  1234.6h
audio playback assumptions: DSP/codec 4mA + amp 12mA + BLE avg ~0.6mA = ~16.6mA
  200mAh playback life ≈ 12.0h (音量/码率/ANC 会显著改变)
  400mAh playback life ≈ 24.1h
优化顺序：降低 RF 占空比(连接间隔/延迟容忍) → 降低音频功耗(LC3 码率/放大器效率/喇叭阻抗) → MCU 深睡 → 只在需要时开 ANC/EQ
```

## 功耗测量与验证（guided）

1. 串入电流表/功耗分析仪，尽量在电池端测整机电流，不只看芯片引脚；
2. 用高动态范围仪器分开看 sleep（µA）、Radio 事件（mA）、功放（几十 mA）；
3. 测场景矩阵：广播、连接空闲、音频播放、ANC/通透、充电、低电、OTA；
4. 用平均电流×时间积分算 mAh，和软件模型逐项对照；
5. 查“长期不掉电”的异常唤醒源：GPIO 漏电、未关外设、定时器、UART RX、看门狗。

## 踩雷集锦

1. **只看 datasheet sleep 电流**：产品还要算连接事件和 MCU 唤醒，否则续航差一个数量级。
2. **连接间隔无脑拉长**：延迟、重连、音频卡顿/体验变差，要按产品用例折中。
3. **忽略功放/喇叭效率**：同样响度不同效率差很多；软件音量不是线性功耗。
4. **电池 mAh 当可用容量**：低温/大倍率/老化让实际续航显著缩水。
5. **深睡不关外设**：以为睡了其实 LED/传感器/上拉一直在漏电。

## 动手练习

1. 若事件时长从 2ms 变成 4ms，重算 30ms 间隔的平均电流与 200mAh 续航。
2. 给“播放 2 小时 + 待机 22 小时”的混合场景算日耗 mAh。
3. 设计一份低功耗验证表：场景/时长/平均电流/理论 mAh/差值/可能原因。

## 本章重点整理

- 平均电流由占空比和活跃电流决定；连接间隔、事件长度、音频功放/Codec 是主要项。
- 续航 = 容量 / 平均电流，但实际要折减温度/老化/效率。
- 优化先看大头：RF 占空比、音频功放/LC3 码率、MCU 深睡、按需 ANC。
- 低功耗结论必须用整机电流测量确认，软件模型是起点不是证据。

## 自我检核

- [ ] 能算不同连接间隔下的平均电流
- [ ] 能算 200mAh 电池在两个场景下的续航
- [ ] 能说出 4 个低功耗优化项及副作用
- [ ] 能列出功耗测量要覆盖的场景

## 延伸阅读

- **[Bluetooth Core Specification — Connection Events](https://www.bluetooth.com/specifications/specs/core-specification/)** — Bluetooth SIG
  - **读哪里**：连接间隔、latency、supervision timeout 与连接事件。
- **[Nordic Power Profiler / PPK 文档](https://docs.nordicsemi.com/)** — Nordic
  - **读哪里**：低功耗测量方法、电流波形与平均电流计算。
- **[Battery University](https://batteryuniversity.com/)** — Battery University
  - **读哪里**：锂电充放电特性、温度/老化/倍率对容量的影响。

→ [Ch 26 工具链、调试与仪器](./26-toolchain-debug-instrumentation.md)
