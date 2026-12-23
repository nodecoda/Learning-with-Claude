# Ch 10 — Cortex-M 与 MCU 平台：异常、NVIC、SysTick 与选型

> **目标**：掌握 Cortex-M0/M3/M4/M7 的核心寄存器/异常模型、NVIC 优先级、SysTick、栈与 MPU；理解 STM32/nRF/TI/富芮坤等 BLE MCU 的共性与差异。

> **环境**：host gcc 15.2.0；脚本 [`code/10_cortex_m_regs.c`](./code/10_cortex_m_regs.c) 已实测，亦可 `arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -c`。

## 为什么需要这个？

蓝牙 SoC 里出问题，很多不是 BLE 协议，而是：

- 中断优先级配错，Radio/音频 ISR 被别的中断压住；
- 栈溢出，HardFault 却看不出原因；
- SysTick/定时器 tick 不准，连接事件/音频帧漂移；
- NVIC 优先级位宽/分组理解错，抢占行为与预期不符；
- 低功耗模式唤醒源没配对，设备“睡死”。

## Cortex-M 核心模型

```text
寄存器：R0–R12, SP(MSP/PSP), LR, PC, xPSR, PRIMASK, FAULTMASK, BASEPRI, CONTROL
模式：Thread（可特权/非特权） / Handler（总是特权）
异常：Reset, NMI, HardFault, MemManage, BusFault, UsageFault, SVC, PendSV, SysTick, 外部 IRQ
```

- 向量表第 0 项是初始 MSP，第 1 项是 Reset_Handler（Thumb 地址 bit0=1）。
- 异常入栈自动保存 8 个字（r0-r3,r12,lr,pc,xpsr）；HardFault 定位靠栈帧 + CFSR/BFAR。
- `MSP` 用于启动/中断，`PSP` 常用于 RTOS 任务栈；`CONTROL.SPSEL` 选择 Thread 用哪个。
- 优先级数值越小越高；优先级位宽由芯片实现（如 4 bit），低位读回 0。

## NVIC、SysTick 与位带

脚本实测：

```bash
gcc -Wall -Wextra -Werror -std=c11 embedded/bluetooth_audio/code/10_cortex_m_regs.c -o /tmp/10_regs && /tmp/10_regs
```

```text
exceptions:
   0 Thread       vector=0x00
   1 Reset        vector=0x04
   2 NMI          vector=0x08
   3 HardFault    vector=0x0C
   4 MemManage    vector=0x10
   5 BusFault     vector=0x14
   6 UsageFault   vector=0x18
   7 Reserved7    vector=0x1C
...
  14 PendSV       vector=0x38
  15 SysTick      vector=0x3C
systick 64MHz/1kHz reload=63999 (counts 1000, 1ms)
systick 64MHz/20kHz reload=3199 (50us audio tick)
nvic priority bits=4: raw prio 5 -> 0x50; raw 0x50 -> implemented bits 0x00
bitband peripheral 0x40020014 bit5 -> alias 0x42400294
msp=0x20020000 psp=0x20010000 control.SPSEL selects Thread stack
```

- SysTick reload = `CPU_HZ / tick_hz - 1`；1ms/1kHz = 63999 @64MHz。
- NVIC 优先级寄存器只保留高 N bit；写 `prio` 时通常左移 `(8-N)`。
- 位带把单 bit 映射成 32-bit alias 地址（M3/M4 支持；M0 不支持位带）。
- PendSV 常用于 RTOS 任务切换；SVC 用于系统调用。

## BLE MCU 平台对比

| 平台 | 内核 | BLE 栈形态 | 音频能力 | 典型方向 |
|---|---|---|---|---|
| Nordic nRF52/53 | M4F/M33 | SoftDevice / Zephyr | 外挂 codec / LE Audio（53） | Track A |
| TI CC26xx/CC27xx | M4F/M33 | ROM BLE stack | 外挂 codec | Track A |
| 富芮坤 FRECHIP | M0/M4 | 厂商 SDK | 部分音频 SoC | Track A/国产替代 |
| STM32WB/WBA | M4+M0+ | 协处理器 + Cube | 外挂 codec | 工业/通用 |
| BES/Airoha/CSR | MCU+DSP | 专用音频 SDK | 强（A2DP/LE Audio/ANC） | Track B |

选型不只看主频：要看 BLE 栈成熟度、RAM/Flash、低功耗、音频外设（I2S/PDM）、RF、工具链、生态/供货。

## 内存、栈与 MPU

- Flash：Bootloader + 协议栈 + 应用 + DFU 双 Bank；RAM：协议栈 + 连接缓冲 + 音频 DMA + 栈。
- 任务栈按最坏调用链估算：函数局部数组 + 中断嵌套压栈 + RTOS 上下文 + 余量（30–50%）。
- MPU 可保护栈/协议栈内存，或把 Flash 设为只读；M7 还有 cache（见 Ch 14）。
- 不要把大数组放栈；用静态/全局或 DMA 对齐 buffer。

## 踩雷集锦

1. **中断里调用浮点/长函数**：M4F 懒压栈 + 长执行，实时性崩。
2. **栈太小**：HardFault 随机发生，先看 CFSR/栈帧。
3. **NVIC 优先级写全 8 bit**：低位被忽略，抢占关系与预期不符。
4. **以为 M0 有位带**：M0 没有位带/TZ，移植代码要改。
5. **低功耗唤醒源没使能**：WFI 后永远不醒，看门狗复位。

## 动手练习

1. 用 `10_cortex_m_regs.c` 的公式算 48MHz/20kHz 的 SysTick reload。
2. 把 4-bit 优先级改为 3-bit，重算 `raw prio 5` 的寄存器值。
3. 给你选的 MCU 写一页内存预算：Flash/RAM/栈/DMA/协议栈/DFU。

## 本章重点整理

- Cortex-M 异常/向量表/栈帧/NVIC 优先级是调试与实时性的基础。
- SysTick 是 RTOS/音频/连接调度的时基；reload 计算必须准确。
- 选 MCU 要看栈/生态/低功耗/音频外设，不只看主频。
- 栈、优先级、位带、低功耗唤醒是最常见的移植坑。

## 自我检核

- [ ] 能画异常入栈的 8 个字
- [ ] 能算 SysTick reload 与 NVIC 优先级寄存器值
- [ ] 能说出 MSP/PSP 与 CONTROL.SPSEL 的关系
- [ ] 能比较至少 3 个 BLE MCU 平台

## 延伸阅读

- **[ARM Cortex-M3/M4 Technical Reference Manual](https://developer.arm.com/documentation/)** — Arm
  - **读哪里**：Exception model、NVIC、SysTick、MPU；本章寄存器行为的权威来源。
- **[STM32 Reference Manual (RM0090/RM0433)](https://www.st.com/resource/en/reference_manual/)** — ST
  - **读哪里**：NVIC、SysTick、时钟树；对照 STM32 实现。
- **[FreeRTOS Cortex-M Port](https://www.freertos.org/FreeRTOS_Support_Forum_Archive/)** — FreeRTOS
  - **读哪里**：PendSV/SVC 上下文切换、栈初始化；理解 RTOS 如何用 Cortex-M 异常。

→ [Ch 11 启动、链接与 DFU](./11-boot-linker-dfu.md)
