# Ch 13 — GPIO 与外设总线：I2C、SPI、UART、USB 与 I2S

> **目标**：理解 GPIO 电气模式与 I2C/SPI/UART/USB/I2S 的帧、时序、电气约束；能算上拉/波特率/时钟，并能用逻辑分析仪定位常见问题。

> **环境**：`.scratch/radar-env/bin/python`，脚本 [`code/13_bus_protocols.py`](./code/13_bus_protocols.py) 已实测。

## 为什么需要这个？

JD 明确写 UART/USB/IIC/SPI 外设应用编程。真实产品中：

- I2C 上拉太弱 → 上升沿慢、通信随机失败；
- SPI CPOL/CPHA 配错 → 数据整体移位/错位；
- UART 波特率误差大 → 偶发帧错误；
- USB 枚举失败 → 描述符/端点/时钟/阻抗问题；
- I2S 位时钟/帧时钟不对 → 音频变调/噪声。

## GPIO 电气模式

| 模式 | 用途 | 注意 |
|---|---|---|
| 推挽输出 | LED、片选、时钟 | 驱动能力/短路 |
| 开漏输出 | I2C、电平转换 | 必须外部/内部上拉 |
| 输入浮空 | 外部有确定电平 | 悬空会乱跳 |
| 输入上拉/下拉 | 按键、默认电平 | 功耗/去抖 |
| 模拟 | ADC/DAC/比较器 | 关闭数字输入缓冲 |

## I2C：开漏 + 上拉 + 仲裁

- 地址 7-bit + R/W；ACK/NACK；起始/停止条件。
- SDA/SCL 开漏，靠上拉电阻拉高；上升时间近似 `t_r ≈ 0.8473 × R × C_bus`。
- 多主机仲裁：谁发 1 谁被拉低谁退出；从机可 clock stretching。
- 上拉选择：400kHz 快速模式要求更小 R（更大电流）；但 R 太小功耗高、低电平 VOL 可能不达标。

脚本实测（300ns 上升时间估算）：

```text
I2C pull-up max (rise_time=300ns):
  Cbus= 50pF -> Rmax≈7.1kΩ
  Cbus=100pF -> Rmax≈3.5kΩ
  Cbus=200pF -> Rmax≈1.8kΩ
```

实际选型要结合 VDD、VOL、总线电容、走线长度；常见 2.2k–10k，不能盲目抄。

## SPI：四种模式

CPOL 决定空闲时钟电平，CPHA 决定采样沿：

```text
mode0: CPOL=0 CPHA=0 sample=rising
mode1: CPOL=0 CPHA=1 sample=falling
mode2: CPOL=1 CPHA=0 sample=falling
mode3: CPOL=1 CPHA=1 sample=rising
```

- 全双工 MOSI/MISO/SCLK/CS；CS 极性/建立/保持时间要满足从机。
- 高速 SPI 注意走线、地回流、串联电阻；长线/多从机要降速。
- BLE SoC 的 SPI 常用于外挂 Flash、屏幕、codec；DMA 驱动时注意对齐与 cache（Ch 14）。

## UART：帧与波特率误差

```text
空闲高 → start(0) → data(LSB first) → parity(可选) → stop(1)
8N1 = 1 start + 8 data + 1 stop = 10 bit
```

脚本算 64MHz、16x 过采样、115200：

```text
UART 8N1 frame bits= 10 8E1= 11
UART 64MHz oversample16 115200 baud error=-0.79% (需小于约 ±2%~3%)
```

- 波特率分频取整会引入误差；误差累积到帧尾可能导致采样错位。
- 高波特率时还要考虑时钟源精度、线缆、电平（TTL/RS232/RS485）。
- 硬件流控 RTS/CTS 用于大数据/OTA；调试日志要避免在 ISR 里阻塞打印。

## USB 与 I2S 速览

- **USB**：设备枚举（描述符）、端点/传输类型（控制/中断/批量/等时）、CDC/HID/UAC 类；差分走线 90Ω、VBUS/ESD、时钟精度（全速 48MHz ±0.25%）。
- **I2S**：BCLK = Fs × bits × channels；MCLK 常为 256×Fs；脚本实测：

```text
I2S 8000Hz 16bit stereo -> BCLK=256kHz MCLK=2048kHz
I2S 16000Hz 16bit stereo -> BCLK=512kHz MCLK=4096kHz
I2S 48000Hz 24bit stereo -> BCLK=2304kHz MCLK=12288kHz
```

主从时钟方向、数据格式（Philips/left-justified）、位宽、MCLK 必须在 codec 和 MCU 两边一致。

## 底层机制：一次 I2C 读寄存器

```text
START → addr+W → ACK → reg → ACK → repeated START → addr+R → ACK → data → NACK → STOP
```

任何一步 NACK/超时都要有恢复策略（重试、总线复位、重新初始化），不能死等。BLE 传感器读温湿度/电量经常走这条路径。

## 踩雷集锦

1. **I2C 上拉照抄 4.7k**：总线电容大/速率高时上升沿不够，需重算。
2. **SPI CPOL/CPHA 配错**：数据看起来像右移/左移；用逻辑分析仪对波形。
3. **UART 波特率误差临界**：115200 能跑，921600 就偶发错误。
4. **ISR 里 `printf`/等 UART TX**：高优先级中断被拖死；日志要环形缓冲/DMA。
5. **I2S 时钟/格式不一致**：变调、爆音、声道交换；先量 BCLK/LRCLK。

## 动手练习

1. 用 `i2c_pullup_max_ohm` 算 100kHz 下 `t_r=1000ns, Cbus=150pF` 的 Rmax。
2. 用逻辑分析仪/仿真工具抓一次 SPI 读，标出 CPOL/CPHA 与采样沿。
3. 给 48kHz 24bit 立体声算 BCLK/MCLK，并判断你选的 MCU PLL 能否生成。

## 本章重点整理

- GPIO 模式决定电气行为；I2C 必须开漏+上拉，SPI 四模式要匹配。
- UART 波特率误差来自分频取整；高波特率/长线更敏感。
- USB 看描述符/端点/阻抗/时钟；I2S 看 BCLK/MCLK/格式。
- 所有总线都要有超时、重试、错误恢复，不能在 ISR 里阻塞。

## 自我检核

- [ ] 能画 I2C 起始/地址/ACK/数据/停止
- [ ] 能区分 SPI mode0–3 的采样沿
- [ ] 能算 UART 帧位数与波特率误差
- [ ] 能算 I2S BCLK/MCLK 并解释主从时钟

## 延伸阅读

- **[NXP UM10204 I2C-bus specification](https://www.nxp.com/docs/en/user-guide/UM10204.pdf)** — NXP
  - **读哪里**：电气特性、上拉、仲裁、时钟延展；本章上拉公式来源。
- **[STM32 Reference Manual: USART/SPI/I2C](https://www.st.com/resource/en/reference_manual/)** — ST
  - **读哪里**：波特率计算、SPI 模式、I2C 时序；寄存器实现参考。
- **[USB 2.0 Specification](https://www.usb.org/document-library/usb-20-specification)** — USB-IF
  - **读哪里**：描述符、端点、传输类型；USB 设备枚举基础。

→ [Ch 14 中断、DMA 与 cache](./14-interrupts-dma-cache.md)
