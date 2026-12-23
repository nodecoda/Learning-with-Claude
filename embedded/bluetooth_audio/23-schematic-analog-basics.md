# Ch 23 — 原理图与模拟基础：分压、电源、RC 与限流

> **目标**：能读懂蓝牙/音频产品原理图中的电池分压、LDO/Buck、RC 滤波、LED 限流；会做数量级计算并能和硬件工程师讨论选型；知道哪些量必须用仪器/数据手册复核。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/23_analog_calc.py`](./code/23_analog_calc.py) 已实测。所有值是理想模型/典型假设，实际以器件数据手册和板级测量为准。

## 为什么需要这个？

JD 写明“具有数字和模拟电路基础知识，能够参与硬件电路设计与评估”。软件工程师不需要画完整 PCB，但必须能判断：

- 电池电压采样会不会超 ADC 量程、耗电是否可接受；
- LDO 从 5V 降到 3.3V 在大电流下会不会过热；
- 按键 RC 去抖/滤波时间常数是否合理；
- LED、上拉、功放使能脚的限流电阻是否正确；
- 去耦、地平面、模拟/射频分区会不会影响音频底噪。

不懂这些，硬件评审只能点头，遇到“为什么待机电流大/为什么 ADC 读数漂/为什么发热”就无法一起定位。

## 底层机制

### 1. 电阻分压与 ADC 采样

```text
Vadc = Vbat × Rbottom / (Rtop + Rbottom)
I_divider = Vbat / (Rtop + Rbottom)
```

100k/47k 分压：6.0V → 1.918V，7.4V → 2.366V，8.4V → 2.686V；分压电流约 41–57µA。分压电阻太小费电，太大又受 ADC 采样电容/输入漏电/噪声影响；通常还要在 ADC 脚加 100nF 左右滤波并留软件校准。

### 2. LDO 与 Buck 的效率

线性 LDO 的损耗近似为 `(Vin - Vout) × Iload`，效率约 `Vout/Vin`（忽略静态电流）；压差越大、电流越大越热。Buck 是开关变换，理想输入电流约 `Vout×Iout/(η×Vin)`，效率高但带来开关噪声和电感布局问题。5V→3.3V/300mA 的 LDO 损耗 510mW，必须看封装热阻；4.2V 电池直接给 1.8V/0.3A 时 Buck 输入约 143mA（η=90%）。

### 3. RC 时间常数与滤波

一阶 RC 截止频率：`fc = 1/(2πRC)`。1k+100nF 约 1.6kHz，10k+100nF 约 159Hz，10k+1µF 约 15.9Hz。按键去抖常用 10–50ms（10k+1µF 量级），音频耦合要看负载而不是只看 R；ADC 采样脚 RC 还要保证采样窗口内建立完成。

### 4. LED/使能脚限流与地

LED 限流：`R=(Vdd-Vf)/Iled`。3.3V、Vf=2.0V、10mA → 130Ω，电阻功耗 13mW。蓝牙/音频板还要注意：每个电源脚 100nF 去耦靠近引脚；模拟地/射频地/数字地按设计单点或分区汇合；2.4GHz 走线 50Ω、天线净空；功放地回流不要穿过麦克风地。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/23_analog_calc.py
```

```text
2S vbat=6.0V divider 100k/47k -> vadc=1.918V i=40.8uA adc12=2380
2S vbat=7.4V divider 100k/47k -> vadc=2.366V i=50.3uA adc12=2935
2S vbat=8.4V divider 100k/47k -> vadc=2.686V i=57.1uA adc12=3332
LDO 5.0->3.3V @100mA: loss=170mW efficiency=66.0%
LDO 5.0->3.3V @300mA: loss=510mW efficiency=66.0%
LDO 4.2->3.3V @150mA: loss=135mW efficiency=78.6%
Buck 4.2->1.8V @90%: input current for 0.3A load = 143mA
RC R=1k C=100nF -> fc=1591.5Hz
RC R=10k C=100nF -> fc=159.2Hz
RC R=10k C=1000nF -> fc=15.9Hz
LED Vf=2.0V Vdd=3.3V I=10mA -> R=130Ω P_R=13mW
layout/circuit rules: 去耦 100nF 靠近每个电源脚；音频地/RF 地单点汇合；2.4GHz 走线短且 50Ω；I2C 上拉按总线电容算
```

## 原理图评审清单

| 模块 | 看什么 | 软件要问的问题 |
|---|---|---|
| 电池采样 | 分压比、ADC 量程、输入阻抗、滤波 | 采样时间够不够？校准点在哪？ |
| 电源 | LDO/Buck 压差、电流、热、去耦 | 低电阈值怎么测？电流表串哪里？ |
| 复位/看门狗 | 复位脚、上拉、按键、看门狗使能 | 看门狗窗口、喂狗任务优先级？ |
| 音频 | 隔直、偏置、功放使能、地回流 | mute 顺序、增益寄存器、底噪来源？ |
| 射频 | 匹配网络、天线净空、屏蔽/地 | 如何测传导/OTA？如何切换测试模式？ |
| 接口 | 上拉/串阻、ESD、电平域 | I2C 地址、SPI 模式、热插拔保护？ |

## 踩雷集锦

1. **ADC 分压电阻太大**：省电但采样保持电容充不满，读数跳；要按 ADC 输入阻抗和采样时间核算。
2. **只看 LDO 效率不看热阻**：300mA 损耗 510mW，小封装可能烫到保护/漂移。
3. **把 RC 当万能滤波**：电阻太大会增加采样建立时间，也可能把有用信号切掉。
4. **去耦电容离电源脚太远**：高频回流路径长，射频/音频噪声上来。
5. **忽略测试点**：没有电源/复位/SWD/UART/I2S 测试点，量产和调试都很痛苦。

## 动手练习

1. 把分压改成 200k/100k，算 8.4V 时的 Vand、分压电流与 ADC 12bit 码值；说明为什么可能影响采样。
2. 给 5V→3.3V/200mA 的 LDO 算损耗和效率；若热阻 100°C/W，估算温升。
3. 为按键选 RC：要求 20ms 去抖，选常见 10k 电阻并算电容值。

## 本章重点整理

- 分压、LDO/Buck、RC、LED 限流都是数量级判断，先把公式和单位算对。
- 省电与信号完整性有矛盾：分压电阻、滤波电容、ADC 采样时间要一起折中。
- 蓝牙/音频板的地线、去耦、RF 50Ω 与音频回流是系统级问题。
- 软件工程师要能读原理图并把“引脚/时序/量程/测试点”与驱动配置对上。

## 自我检核

- [ ] 能算电池分压与 ADC 码值
- [ ] 能算 LDO 损耗、Buck 输入电流
- [ ] 能算 RC 截止频率与 LED 限流电阻
- [ ] 能列出 5 项原理图评审问题

## 延伸阅读

- **[The Art of Electronics](https://www.cambridge.org/highereducation/books/the-art-of-electronics/)** — Horowitz & Hill
  - **读哪里**：分压、RC、电源、噪声与接地基础。
- **[Making Embedded Systems](https://www.oreilly.com/library/view/making-embedded-systems/9781449308889/)** — Elecia White
  - **读哪里**：硬件/固件协作、调试与系统设计习惯。
- **[STM32 ADC Application Notes](https://www.st.com/resource/en/application_note/)** — ST
  - **读哪里**：采样时间、输入阻抗、抗混叠与校准。

→ [Ch 24 RF、天线与共存](./24-rf-antenna-coexistence.md)
