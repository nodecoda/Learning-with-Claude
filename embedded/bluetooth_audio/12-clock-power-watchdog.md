# Ch 12 — 时钟、低功耗与看门狗

> **目标**：理解 PLL/时钟树、32.768kHz 睡眠时钟、BLE 时钟漂移、低功耗模式与唤醒延迟；能估算 sleep clock ppm 对连接事件的影响，并设计看门狗策略。

> **环境**：`.scratch/radar-env/bin/python`，脚本 [`code/12_clock_power.py`](./code/12_clock_power.py) 已实测；功耗电流为量级示例，不是某型号 datasheet 实测。

## 为什么需要这个？

BLE 产品一半的现场问题与时钟/低功耗有关：

- 用内部 RC 当睡眠时钟，ppm 太大，连接事件窗口对不上；
- Stop 模式唤醒太慢，错过 Radio 事件；
- 看门狗在 Flash 写/OTA 时没喂，升级变砖；
- 以为“睡眠电流 2µA”就是续航，忽略每次唤醒的 MCU/Radio 能量；
- RTC/32.768kHz 没校准，时间越走越偏。

## 时钟树：从晶振到系统时钟

以 STM32F4 为例（脚本）：

```text
HSE 8MHz → /M → PLL → ×N → VCO → /P → SYSCLK 168MHz
                              └─ /Q → 48MHz USB/SDIO
```

脚本实测：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/12_clock_power.py
```

```text
STM32F4 HSE=8MHz M=8 N=336 P=2 Q=7 -> VCO=336MHz SYS=168MHz USB=48MHz
power modes (量级示例，非某型号 datasheet 实测):
  Run 64MHz  I~ 6000uA wake~    0us
  Sleep      I~ 2500uA wake~    1us
  Stop       I~  100uA wake~   10us
  Standby    I~    5uA wake~ 1000us
interval=  7.5ms 50ppm+20ppm drift~0.40us before window widening
interval= 30.0ms 50ppm+20ppm drift~1.62us before window widening
interval=100.0ms 50ppm+20ppm drift~5.39us before window widening
wake budget: 20ms audio frame -> Stop 唤醒 10us + DMA 启动 5us + 处理 1ms，余量充足；但每 1ms 唤醒会毁掉平均电流
```

## BLE 睡眠时钟与漂移

BLE 设备在连接事件之间睡眠；睡眠时钟通常是 32.768kHz 晶振或内部 RC：

- 晶振典型 ±20/±50 ppm；内部 RC 可能 ±几百 ppm。
- 连接间隔 30ms、总时钟误差 70ppm → 约 1.62µs 漂移；看起来小，但多个事件累积/窗口收窄会显著。
- 实际协议栈会用 **window widening**（按 ppm 扩大监听窗口）补偿，代价是功耗。
- 若睡眠时钟质量差，连接稳定性下降、重连/丢包增加。

## 低功耗模式与唤醒

| 模式 | 保留 | 典型唤醒 | 适用 |
|---|---|---|---|
| Run | 全部 | 立即 | 音频/Radio 活跃 |
| Sleep | CPU 停，外设/中断可醒 | µs | 等待短事件 |
| Stop | 时钟/部分电源关 | 10–100µs | BLE 间隔、传感器 |
| Standby | 仅备份域 | ms | 长待机/关机 |

关键不是“睡得深”，而是**占空比**：每 1ms 醒来 10µs 的 Stop，平均电流可能比 100ms 醒一次 Run 更高。用事件驱动 + 批量处理 + 长连接间隔（在延迟允许时）降低唤醒频率。

## 看门狗与低功耗的配合

- 看门狗窗口：喂太频繁=丧失保护；喂太慢=正常长任务也复位。
- Flash 写/OTA 时：看门狗超时要按最大页擦除/写入时间设计，或在 Bootloader 中安全处理。
- 睡眠前：确认唤醒源（RTC/Radio/GPIO）已使能；否则 WFI 永久睡死。
- 调试暂停时：部分 MCU 有 DBGMCU 看门狗冻结；量产不能依赖。

## 底层机制：连接事件的时钟链

```text
32.768kHz 睡眠时钟 → RTC/计数器 → 连接事件锚点
                    ↑ 误差 ppm 累积 → window widening
高频晶振 → Radio 本振 → 收发定时（精确）
```

睡眠时钟负责“什么时候醒”，高频晶振负责“醒来后怎么收”。两者误差要分别评估。

## 踩雷集锦

1. **用内部 RC 当 BLE 睡眠时钟**：ppm 太大，连接不稳/功耗高。
2. **只算睡眠电流不算唤醒能量**：频繁短唤醒让平均电流远高于预期。
3. **OTA/Flash 写时看门狗复位**：现场升级变砖。
4. **睡眠前没使能唤醒源**：WFI 后永远不醒。
5. **调试器暂停导致看门狗行为变化**：调试正常、脱机复位。

## 动手练习

1. 把 `ble_clock_drift_us` 的 ppm 改成 500/500，算 30ms 连接间隔的漂移。
2. 给一个 20ms 音频帧设计 Stop/Sleep 策略：唤醒时间、处理时间、余量。
3. 写一份 OTA 期间看门狗策略：Bootloader 与 App 各多久喂一次。

## 本章重点整理

- 时钟树决定 CPU/外设/Radio 频率；BLE 睡眠时钟 ppm 直接影响连接稳定性。
- 低功耗看平均电流与唤醒占空比，不只看单次睡眠电流。
- 看门狗要覆盖 Flash/OTA/低功耗唤醒，调试与量产行为不同。
- Stop 唤醒 10µs 量级，但频率高会毁掉续航。

## 自我检核

- [ ] 能算 PLL 输出频率与 SysTick reload
- [ ] 能解释睡眠时钟 ppm 与 window widening
- [ ] 能比较 Run/Sleep/Stop/Standby 的取舍
- [ ] 能设计一个不会在 OTA 期间误复位的看门狗策略

## 延伸阅读

- **[STM32F4 Reference Manual: RCC/PWR](https://www.st.com/resource/en/reference_manual/)** — ST
  - **读哪里**：时钟树、PLL、低功耗模式、唤醒源。
- **[Nordic: Low power and sleep clock](https://docs.nordicsemi.com/)** — Nordic
  - **读哪里**：SoftDevice 时钟配置、32.768kHz 要求、连接事件功耗。
- **[ARM Cortex-M: WFI/WFE](https://developer.arm.com/documentation/)** — Arm
  - **读哪里**：Sleep-on-exit、WFI/WFE、事件唤醒；理解低功耗指令。

→ [Ch 13 GPIO 与外设总线](./13-gpio-bus-protocols.md)
