# Ch 26 — 工具链、调试与仪器：从 HardFault 栈帧到 BLE Sniffer

> **目标**：掌握 Cortex-M HardFault 的栈帧/CFSR/BFAR 解码思路；知道 Keil/IAR/GCC 的调试手段映射；能制定“离线日志 + 在线调试 + 逻辑分析仪 + BLE 抓包 + 音频测试”的证据链。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/26_debug_tools.py`](./code/26_debug_tools.py) 已实测。Keil/IAR/厂商 IDE、J-Link/ST-Link、逻辑分析仪、BLE Sniffer、音频分析仪为 `guided`，操作以实际设备/版本为准。

## 为什么需要这个？

JD 要求“熟练使用 Keil/IAR 调试、具备代码调试能力、参与系统联调与问题定位”。现场问题往往不是“报错行”，而是：

- HardFault 只给一个异常，没告诉你哪条指针/栈/对齐出错；
- BLE 断连，日志只有“disconnected”，分不清是超时、射频、看门狗还是手机主动断；
- 音频爆音，串口日志看不出是 DMA underrun、I2C 死锁还是功放 pop；
- 功耗高，代码里找不到谁在偷偷唤醒。

调试能力 = 知道“用什么证据排除哪一类假设”，而不是只会打断点。

## 底层机制

### 1. Cortex-M HardFault 栈帧

异常进入时，Cortex-M 自动把 8 个字压栈：`R0,R1,R2,R3,R12,LR,PC,xPSR`。从 PSP/MSP 取出栈帧，就能看到触发异常时的 PC/LR 和寄存器；再查 map/反汇编定位函数。注意栈指针选择（MSP/PSP）、栈是否溢出/破坏、Thumb 位 bit0。

### 2. CFSR 与 BFAR

CFSR 的位告诉你是谁触发的：`IACCVIOL`（取指）、`DACCVIOL`（数据访问）、`PRECISERR`（精确总线错误）、`IMPRECISERR`（不精确）、`UNSTKERR`（异常返回出栈）、`STKERR`（入栈）、`BFARVALID`（BFAR 有效）、`UNDEFINSTR`、`INVSTATE`、`INVPC`、`NOCP`、`UNALIGNED`、`DIVBYZERO` 等。BFAR 是出错地址，MMFAR 类似；配合 map 文件可判断是空指针、野指针、外设时钟没开、栈溢出还是对齐问题。

### 3. 工具链与证据

| 工具/手段 | 典型用途 | 注意 |
|---|---|---|
| Keil MDK / IAR EWARM | 编译、下载、断点、watch、trace | 优化级别会影响变量可见性；用 `volatile` 标共享数据 |
| GCC + GDB / OpenOCD / pyOCD | 开源工具链、脚本化调试 | 需要正确 ELF/链接脚本/调试探针配置 |
| SWD + J-Link/ST-Link | 下载、单步、读寄存器/内存 | 保留 SWDIO/SWCLK/复位/地测试点 |
| RTT / SWO / UART shell | 低开销日志、任务/中断 trace | 日志本身会改变时序，注意缓冲区与等级 |
| 逻辑分析仪 / 示波器 | SPI/I2C/I2S/PWM/上电时序/电源纹波 | 先确认探头接地与采样率 |
| BLE Sniffer / 手机 HCI 日志 | 广播、连接参数、ATT、断连原因 | 与固件日志时间对齐 |
| 音频分析仪 / 声学箱 | SNR/THD/频响/延迟/底噪 | 需校准麦克风/负载/环境 |

### 4. 调试顺序

先复现 → 确认影响范围/版本/硬件 → 用日志/栈帧/寄存器缩小到模块 → 用波形/抓包验证时序 → 做最小修复 → 回归 + 留下证据。不要一上来改代码猜原因。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/26_debug_tools.py
```

```text
stacked frame: {'r0': '0x00000001', 'r1': '0x20000100', 'r2': '0xDEADBEEF', 'r3': '0x00000000', 'r12': '0x00000000', 'lr': '0x0800ABCD', 'pc': '0x08001234', 'xpsr': '0x61000000'}
CFSR=0x02008200 -> ['PRECISERR', 'BFARVALID', 'DIVBYZERO']
fault PC=0x08001234 LR=0x0800ABCD BFAR=0x20000010 -> 查 map: 0x08001234 所在函数，反汇编该 PC 前后指令
debug order: 复现条件 → 看 HardFault 栈帧/CFSR/BFAR → map 定位函数 → 检查栈溢出/空指针/对齐/未使能时钟 → 逻辑分析仪/SWO/RTT 看时序
tooling: SWD+J-Link/ST-Link, RTT/SWO, UART shell, 逻辑分析仪(SPI/I2C/I2S), BLE sniffer, 音频分析仪/示波器
```

### 一次 HardFault 的现场记录模板

```text
版本/板号/SN：
复现步骤/概率：
HardFault 时 MSP/PSP、栈帧 R0-R3/R12/LR/PC/xPSR：
CFSR/HFSR/MMFAR/BFAR：
map 定位函数/反汇编指令：
最近改动/外设状态/看门狗/电源：
验证：修复后回归场景 + 日志/波形证据
```

## 踩雷集锦

1. **HardFault 只看 PC 不看栈帧**：优化/异常嵌套时 PC 可能指向异常入口，必须按 MSP/PSP 取栈。
2. **日志太多改变时序**：串口打印阻塞 ISR/任务，偶发问题被“打印掉”或“打印没”。
3. **逻辑分析仪探头地没接好**：波形全是地弹，误判 SPI/I2S 时序。
4. **BLE 抓包与固件时钟不对齐**：需要记录连接事件/时间戳，否则定位不了断连。
5. **用 `printf` 调 HardFault**：半主机/阻塞/栈占用可能再次触发异常。

## 动手练习

1. 给 `26_debug_tools.py` 的 CFSR 加一个 `IMPRECISERR` 位，解释它和 `PRECISERR` 的差别。
2. 写一个 HardFault handler 伪代码：保存栈帧、记录 CFSR/BFAR、置故障标志、进入安全态。
3. 为“BLE 偶发断连”列证据表：固件日志、Sniffer、RSSI/PER、电流、手机日志各看什么。

## 本章重点整理

- HardFault 定位 = 栈帧（PC/LR/寄存器）+ CFSR/BFAR + map/反汇编 + 现场条件。
- Keil/IAR/GCC 只是工具形态，核心是 SWD、日志、波形、抓包和可复现证据。
- 调试要先缩小假设，再改代码；日志/仪器都会影响时序，要控制侵入性。
- 产品现场需要保留版本、故障码、复位原因和可追溯日志。

## 自我检核

- [ ] 能说出 Cortex-M 异常栈帧的 8 个字
- [ ] 能解释 PRECISERR/BFARVALID/DIVBYZERO 的含义
- [ ] 能列出至少 6 种调试工具及各自证据
- [ ] 能写出 HardFault 现场记录模板

## 延伸阅读

- **[ARM Cortex-M3/M4 Technical Reference Manual](https://developer.arm.com/documentation/)** — Arm
  - **读哪里**：Exception entry/return、stack frame、CFSR/HFSR/BFAR。
- **[FreeRTOS Debugging Guide](https://www.freertos.org/Documentation/03-Libraries/01-FreeRTOS/)** — FreeRTOS
  - **读哪里**：栈溢出检测、任务状态、trace 与调试技巧。
- **[SEGGER J-Link / RTT Documentation](https://www.segger.com/products/debug-probes/j-link/)** — SEGGER
  - **读哪里**：SWD、RTT、SWO trace 的配置与限制。

→ [Ch 27 产测与认证](./27-manufacturing-test-certification.md)
