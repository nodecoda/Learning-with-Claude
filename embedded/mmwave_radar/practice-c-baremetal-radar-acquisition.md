# 练习 C — QEMU Cortex-M 裸机雷达采集

> **目标**：把 Ch 10–15 的启动/链接器、MMIO、中断、DMA ping-pong、看门狗与 Ch 16 的雷达 SPI 配置拼成一条能在本机 QEMU 上真实运行的裸机采集链：复位 → POST → SPI 配雷达 → SysTick 帧中断 → DMA 双缓冲采集 → 定点 range 峰值检测 → UART0 输出点云/目标（[DET] 行）；再用一个编译期故障注入让 RF PLL 失锁，走 DTC 与安全状态。

> **环境**：Linux x86_64；`arm-none-eabi-gcc 14.2.1`、`qemu-system-arm 10.2.1`（`-M mps2-an385`）、`.scratch/radar-env/bin/python`（Python 3.14.4 + pytest 9.2.0）。本文正常/故障固件输出、ELF 布局和 pytest 结果均为本机实测；真机 SPI 控制器、DMA 控制器与 D-Cache 维护为 guided。

## 背景与动机

车载毫米波雷达 ECU 上电后不会直接开始发射。主控 MCU/SoC 要先确认时钟和 SRAM 可用，跑 POST/BIST，再通过 SPI 把 MMIC 从复位态配到可发射、可采样：写 RF 初始化、chirp profile、frame config、使能 RF、等待 PLL 锁定并读回核对。配置成功后，帧定时器按固定帧率触发采集；ADC 数据由 DMA 搬进 ping-pong 双缓冲，CPU 在 HT/TC 中断之间处理上一半数据。处理链做定点 range 维平方和/峰值检测，最后把检测结果从 UART（真机常是 CAN/Ethernet）发出。任何一步失败，都不能“继续跑看看”，而要记录 DTC、关闭 RF/TX、进入安全状态。

这个练习不假设你有雷达开发板。QEMU 的 `mps2-an385` 提供 Cortex-M3、4 MiB code SRAM、4 MiB data SRAM、可用的 CMSDK UART0 和 ARMv7-M SysTick；雷达 MMIC 与 DMA 数据源用 RAM 中的 mock 寄存器块和 SysTick 驱动的 mock DMA 模拟。这样你写的启动代码、向量表、`volatile` 标志、SysTick ISR、双缓冲所有权交接和故障路径都是真在 Cortex-M 机器码上执行的，不是 host 端假模拟。

```text
复位释放
  │ 向量表[0]=_estack, 向量表[1]=Reset_Handler
  ▼
Reset_Handler: 拷 .data -> 清 .bss -> SystemInit -> main
  │
  ▼
UART0 初始化 -> 打印 [BOOT]
  │
  ▼
POST：.data 哨兵 / .bss+SRAM 图案 / SPI 正常 CRC 读回 / 坏 CRC 必须 NACK
  │
  ▼
SPI 配置 mock 雷达：CHIP_ID -> RF_INIT -> PROFILE -> FRAME_CFG -> 读回 -> RF_EN
  │
  ▼
轮询 RF_STATUS.PLL_LOCK（SysTick 提供 ms 时基）
  ├─ 50 ms 超时（-DFAULT_RF_PLL=1）──► [FAULT] -> [DTC] -> [SAFE_STATE]
  │
  └─ 3 ms 锁定
       ▼
   SysTick 1 ms tick；每 20 ms 置 g_frame_due（50 Hz）
       ▼
   mock DMA：每 ms 写 64 个 Q12 样本；4 ms 填满 half0 -> HT；4 ms 填满 half1 -> TC
       ▼
   主循环：处理已就绪的 half（平方和累加），另一 half 仍归 DMA
       ▼
   一帧两半完成：局部峰值检测 -> UART0 输出 [DET]/[FRAME]
       ▼
   3 帧结束 -> [DONE]；否则继续下一帧
```

> 如果你对 `.data` 的 LMA/VMA、`volatile` 与内存屏障、NVIC/SysTick 或 DMA ping-pong 还不熟，先回看 [Ch 11](./11-boot-and-linker.md)、[Ch 12](./12-mmio-and-register-drivers.md)、[Ch 13](./13-interrupts-and-isr.md)、[Ch 14](./14-dma-and-cache-coherency.md) 与 [Ch 15](./15-rtos-and-real-time.md)。本练习不再重复这些概念的推导，而是把它们放进同一条可运行链路。

## 任务规格

### 1. 内存布局与向量表

QEMU `mps2-an385` 的两块内存与真实 MPS2 一致：code SRAM 从 `0x00000000` 起 4 MiB，data SRAM 从 `0x20000000` 起 4 MiB。链接脚本 `code/practice_c_firmware/linker.ld` 必须满足：

| 区域 | 地址/范围 | 大小 | 内容 |
|---|---|---|---|
| code SRAM（脚本里叫 `FLASH`） | `0x00000000`–`0x003FFFFF` | 4 MiB | `.isr_vector`、`.text`、`.rodata`、`.data` 的 LMA 副本 |
| data SRAM（`RAM`） | `0x20000000`–`0x203FFFFF` | 4 MiB | `.data` VMA、`.bss`、`.mock_regs`、栈 |
| 初始 MSP `_estack` | `0x20400000` | — | 向量表第 0 项，8 字节对齐 |
| UART0（真实外设） | `0x40004000` | 24 B 窗口 | DATA `+0x00`、STATE `+0x04`、CTRL `+0x08`、BAUDDIV `+0x10` |
| SysTick（真实核内外设） | `0xE000E010` | 16 B | CTRL `+0x00`、LOAD `+0x04`、VAL `+0x08`、CALIB `+0x0C` |

本机 `readelf -S` 实测的 section 布局（代码改动后地址可能小幅移动，`_estack` 固定）：

| section | 地址 | 大小 | 说明 |
|---|---|---|---|
| `.isr_vector` | `0x00000000` | `0x40` | 16 项向量表，128 B 对齐，`KEEP` 防止被回收 |
| `.text` | `0x00000040` | `0xfcc` | 启动、UART、mock 雷达、采集逻辑 |
| `.data` | `0x20000000`（LMA `0x0000100c`） | `0x04` | `g_boot_clock_sentinel`，启动时从 code SRAM 拷贝 |
| `.bss` | `0x20000020` | `0x56c` | 未初始化全局变量，启动时清零 |
| `.mock_regs` | `0x200005a0` | `0x40` | RAM 中的 mock 雷达寄存器块，NOLOAD，显式初始化 |

向量表是 `const vector_fn g_pfnVectors[16]`，放在 `.isr_vector` 段并 `aligned(128)`：

- 第 0 项是 `_estack`，不是函数指针；
- 第 1 项是 `Reset_Handler`（Thumb 地址 bit0=1）；
- 第 15 项（偏移 `0x3C`）是 `SysTick_Handler`；
- 其余异常和未用槽位用 weak alias 指向 `Default_Handler` 或 0；业务代码定义强符号 `SysTick_Handler` 覆盖弱符号。

### 2. 真实外设与 RAM mock 雷达

本练习**只把 UART0 和 SysTick 当作真实外设地址**，因为它们在 QEMU `mps2-an385` 上真实存在。雷达 MMIC 没有硬件，因此**不编造 `0x4001xxxx` 之类的假外设地址**，而是把寄存器模型放进 data SRAM 的 `.mock_regs` 段，用结构体加 `volatile` 和 `_Static_assert(offsetof(MockRadarRegs, RF_STATUS) == 0x08)` 访问；真机上只需把基址换成 SPI 控制器/雷达寄存器窗口，驱动语义不变。

| 偏移 | 名称 | 属性 | 作用 |
|---|---|---|---|
| `0x00` | `CHIP_ID` | RO | 芯片 ID，固定 `0x1630` |
| `0x04` | `RF_CTRL` | RW | bit0 `RF_EN`；未完成 `RF_INIT` 时写 1 返回 NACK |
| `0x08` | `RF_STATUS` | RO | bit0 `PLL_LOCK`，bit1 `PLL_FAULT` |
| `0x0C` | `RF_INIT` | RW | 写 `0x5A5A0001` 表示 RF 初始化完成 |
| `0x10` | `PROFILE` | RW | chirp profile，本练习写 `0x00400801`（64 bins / 8 chirps / rev 1） |
| `0x14` | `FRAME_CFG` | RW | 帧配置，本练习写 `0x00140100`（20 ms / 半缓冲 256 样本） |
| `0x18` | `SPI_STATUS` | RO | bit0 `NACK`，bit1 `CRC_ERR` |
| `0x1C` | `SPI_CMD` | RW | 最近一次 SPI 事务地址 |
| `0x20` | `SPI_DATA` | RW | 最近一次写数据/读回数据 |
| `0x24` | `DMA_CFG` | RW | DMA 配置（本练习保留未用） |
| `0x28` | `DMA_STATUS` | RO | DMA 状态（本练习保留未用） |

`.mock_regs` 是 `NOLOAD` 段，启动代码的 `.bss` 清零**不会**碰它；`mock_radar_init()` 必须把全部字段显式写成已知值。这也提醒你：真实芯片的寄存器复位值要查 TRM，不能假设为 0。

### 3. mock SPI 事务：CRC、NACK 与读回

mock SPI 把一次事务表示成 9 字节帧：1 字节写标志（写 1/读 0）+ 4 字节小端地址 + 4 字节小端数据，使用 CRC-8（多项式 `0x07`，初值 `0x00`）。`mock_spi_write()` / `mock_spi_read()` 计算 CRC 后交给 `mock_spi_transfer()`：

- CRC 不匹配：`SPI_STATUS = NACK | CRC_ERR`，事务失败，寄存器不被改写；
- 写只读地址（`CHIP_ID`、`RF_STATUS`、`SPI_STATUS`）或未知地址：返回 NACK；
- 未写 `RF_INIT` 就写 `RF_CTRL.RF_EN=1`：返回 NACK；
- 成功事务清 `SPI_STATUS`，读事务把值放入 `SPI_DATA` 供读回。

POST 会故意发一次坏 CRC 写 `PROFILE`，要求返回 NACK 且原值不变；配置阶段写完后读回 `PROFILE` 与 `FRAME_CFG` 并逐字比较，不一致则走 DTC/安全状态。真机的 SPI 控制器与雷达 MMIC 事务是 guided，这里验证的是配置顺序、CRC 校验、NACK 和读回契约本身。

### 4. SysTick 周期与帧率

- 系统时钟按 MPS2-AN385 的 25 MHz 计；`SYSTICK_RELOAD = 25_000_000 / 1000 - 1 = 24999`，即 **1 ms tick**。
- `FRAME_PERIOD_MS = 20`，即 **50 Hz 帧率**；共采集 `TARGET_FRAMES = 3` 帧。
- mock DMA 每个 SysTick 写 `DMA_SAMPLES_PER_TICK = 64` 个样本；一半 256 个样本需要 **4 ms**，整帧 512 个样本需要 **8 ms**，落在 20 ms 帧周期内，留出 12 ms 余量。
- SysTick 在雷达配置前就启动，先作为 PLL 超时/看门狗的时间基准；配置成功后主循环设置 `g_next_frame_ms = g_tick_ms + 20`，再打开 `g_acq_enabled`，避免配置阶段提前置 `g_frame_due`。

> QEMU 的 SysTick 是虚拟时钟驱动，测试验证的是顺序、状态和计数，不是硬实时 WCET。真机要用 DWT 周期计数器/逻辑分析仪测中断延迟与抖动（Ch 13）。

### 5. 缓冲区、采样格式与定点 range 处理

| 参数 | 值 | 说明 |
|---|---|---|
| `RANGE_BINS` | 64 | 每 chirp 的 range bin 数 |
| `CHIRPS_PER_FRAME` | 8 | 每帧 chirp 数；每半帧 4 个 |
| `HALF_SAMPLES` | 256 | 4 chirps × 64 bins；每样本 `uint16_t`，半缓冲 512 B |
| `FRAME_SAMPLES` | 512 | 整帧 1024 B；双缓冲 `g_dma_buf[2][256]` 共 2048 B |
| 对齐 | 32 B | `__attribute__((aligned(32)))`；DMA 缓冲不能放栈上 |
| 样本格式 | Q12，`0..4095` | mock ADC 12-bit 输出；超范围饱和到 4095 |
| 累加格式 | Q24，`uint32_t` | `s*s` 为 Q24；每 bin 累加 8 个 chirp，最大 `8×4095² = 134,152,200 < 2³²` |
| 距离刻度 | 234 mm/bin | 与 Ch 04 的 0.234 m 网格一致；`range_mm = bin × 234` |
| 检测门限 | `9,000,000`（Q24 整数） | 本合成场景标定值；真机应由噪声估计/CFAR 得出 |

处理流程：

1. 每半帧就绪后，主循环遍历 `CHIRPS_PER_HALF × RANGE_BINS`，对每个 bin 做 `range_power[b] += s*s`；
2. 两半都累加完后，对 `b = 1..62` 做局部峰值检测：`p >= 9_000_000 && p > p[b-1] && p >= p[b+1]`；
3. 输出 `[DET]` 行；3 帧共 6 个检测（合成场景在 bin 10 与 bin 27，即 2340 mm 与 6318 mm）；
4. 帧开始时清零 `g_range_power[]`；如果上一帧未完成又到 `g_frame_due`，`g_dma_drops++` 并丢弃新帧，而不是覆盖正在处理的半缓冲。

mock 采样源是确定性的：目标 1 在 bin 10、幅度 1800；目标 2 在 bin 27、幅度 1200；两侧相邻 bin 按 1/2、1/4 递减，噪声底 64，再加 `(chirp×37 + bin×13) % 17` 的确定性扰动。这样同一固件重复运行得到完全相同的 `[DET]` 行，测试可以断言精确 bin/range。

### 6. UART 输出格式

UART0 初始化：`BAUDDIV=16`、`CTRL=1`（TX enable）；发送字符前轮询 `STATE bit0`（TX full）为 0，再写 `DATA`。不使用 `printf`/libc，所有十进制/十六进制转换在固件内完成。正常固件与故障固件的完整真实输出见下一节「期望输出示例」；字段约定：

| 前缀 | 必需字段 | 说明 |
|---|---|---|
| `[BOOT]` | `mps2-an385 reset ok`、`mock_regs=0x200005A0` | 证明复位后进入 main；`mock_regs` 必须落在 `0x20000000`–`0x203FFFFF` |
| `[POST]` | `clock=OK`、`sram=OK`、`spi_crc=OK`、`spi_badcrc=NACK` | 启动拷贝、RAM、SPI CRC/NACK 四项自检 |
| `[SPI]` | `chip_id`、`profile`、`frame_cfg`、`readback=OK` | 配置值读回一致 |
| `[RF]` | `init=OK`、`pll_lock=OK` | RF 初始化与 PLL 锁定 |
| `[ACQ]` | `frame=N`、`samples=512`、`halves=2` | 帧开始，DMA 即将填两半 |
| `[DET]` | `frame`、`bin`、`range_mm`、`power_q24` | 定点检测结果 |
| `[FRAME]` | `frame`、`peaks`、`halves`、`dma_drops`、`wdg_fault` | 每帧汇总 |
| `[DONE]` | `frames`、`peaks`、`ht_events`、`tc_events`、`dma_drops`、`wdg_fault`、`wdg_services`、`dtc` | 正常结束；`wdg_services` 随宿主调度略有波动 |
| `[FAULT]` / `[DTC]` / `[SAFE_STATE]` | 见上 | 故障路径；DTC 状态 `0x09` = testFailed(bit0) + confirmed(bit3) |

`wdg_services` 依赖主循环被 SysTick 唤醒的次数，本机不同次运行可能观察到 66、71 或 72；`[DET]`、`[FRAME]` 和 `ht_events/tc_events` 是确定的。

### 7. 正常与故障场景、验收标准

**正常场景**：POST 全过 → SPI 配置并读回 → PLL 在 3 ms 内锁定 → 3 帧采集，每帧 2 个检测、2 个半帧、0 丢帧、看门狗不超时 → `[DONE]`。

**故障场景**：构建时加 `-DFAULT_RF_PLL=1`；`mock_radar_tick()` 永远不置 `PLL_LOCK`，50 ms 后主循环输出 `[FAULT]`，记录 DTC `0x0001`（状态 `0x09`），关闭 RF、停止 DMA 与 SysTick，输出 `[SAFE_STATE]` 后停在 `wfi`。故障固件不应出现任何 `[ACQ]`/`[DET]`/`[DONE]`。

**验收标准**：

- `make all` 同时生成 `build/radar_fw.elf` 与 `build/radar_fw_fault.elf`，无警告（`-Wall -Wextra -Werror`）；
- 正常固件：`[BOOT]`、`[POST]`、`[SPI]`、`[RF]`、3 组 `[ACQ]`、6 条 `[DET]`（每帧 bin 10/27，range 2340/6318 mm，power ≥ 9,000,000）、3 条 `[FRAME]`、`[DONE]`，且 `dma_drops=0`、`wdg_fault=0`、`dtc=0`；
- 故障固件：`[FAULT]`、`[DTC]`、`[SAFE_STATE]` 均出现，且无 `[DET]`/`[DONE]`；
- `embedded/mmwave_radar/code/practice_c_test.py` 至少 4 个测试全部通过，20 秒内结束，QEMU 进程在测试结束前被 `terminate()`/回收；
- 固件中唯一真实外设地址是 UART0 `0x40004000` 与 SysTick `0xE000E010`；雷达寄存器位于 RAM `.mock_regs` 段。

## 期望输出示例（本机实测）

用 `subprocess.Popen` 启动 QEMU，读到结束标记后 `terminate()`，因此不会出现 `timeout` 的 `terminating on signal 15` 行。正常固件真实输出：

```text
[BOOT] mps2-an385 reset ok mock_regs=0x200005A0
[POST] clock=OK sram=OK spi_crc=OK spi_badcrc=NACK
[SPI] chip_id=0x00001630 profile=0x00400801 frame_cfg=0x00140100 readback=OK
[RF] init=OK pll_lock=OK
[ACQ] frame=1 samples=512 halves=2
[DET] frame=1 bin=10 range_mm=2340 power_q24=28057740
[DET] frame=1 bin=27 range_mm=6318 power_q24=12959340
[FRAME] frame=1 peaks=2 halves=2 dma_drops=0 wdg_fault=0
[ACQ] frame=2 samples=512 halves=2
[DET] frame=2 bin=10 range_mm=2340 power_q24=28057740
[DET] frame=2 bin=27 range_mm=6318 power_q24=12959340
[FRAME] frame=2 peaks=2 halves=2 dma_drops=0 wdg_fault=0
[ACQ] frame=3 samples=512 halves=2
[DET] frame=3 bin=10 range_mm=2340 power_q24=28057740
[DET] frame=3 bin=27 range_mm=6318 power_q24=12959340
[FRAME] frame=3 peaks=2 halves=2 dma_drops=0 wdg_fault=0
[DONE] frames=3 peaks=6 ht_events=3 tc_events=3 dma_drops=0 wdg_fault=0 wdg_services=71 dtc=0
```

故障注入固件（`build/radar_fw_fault.elf`）真实输出：

```text
[BOOT] mps2-an385 reset ok mock_regs=0x200005A0
[POST] clock=OK sram=OK spi_crc=OK spi_badcrc=NACK
[SPI] chip_id=0x00001630 profile=0x00400801 frame_cfg=0x00140100 readback=OK
[FAULT] code=0x00000001 name=RF_PLL_LOCK_TIMEOUT waited_ms=50
[DTC] code=0x00000001 name=RF_PLL_LOCK_TIMEOUT status=0x00000009
[SAFE_STATE] rf_en=0 tx_inhibit=1 dma=0 reason=RF_PLL_LOCK_TIMEOUT
```

## 边界与异常

| 情况 | 预期行为 | 本实现/验证 |
|---|---|---|
| SPI 帧 CRC 错误 | 返回 NACK、置 `CRC_ERR`，寄存器保持原值 | POST 故意坏 CRC 写 `PROFILE`，断言 NACK 且读回仍是 `0x12345678` |
| 写只读/未知寄存器 | 返回 NACK | `radar_apply_write()` 的 default/只读分支 |
| 未写 `RF_INIT` 就置 `RF_EN` | NACK，RF 保持关闭 | `radar_apply_write()` 检查 `s_rf_init_done` |
| PROFILE/FRAME_CFG 读回不一致 | DTC `0x0002`，进入安全状态 | `radar_configure()` 返回 0，`[DTC]` + `[SAFE_STATE]` |
| RF PLL 失锁 | 50 ms 后 DTC `0x0001`、关闭 RF、停 DMA/SysTick | `-DFAULT_RF_PLL=1` 实测；`[FAULT]`/`[DTC]`/`[SAFE_STATE]` |
| 主循环长时间不服务看门狗 | 超过 100 ms 置 `g_wdg_fault`，DTC `0x0003` 安全状态 | `SysTick_Handler` 累加，主循环每次唤醒 `wdg_service()`；等待 PLL 时也服务 |
| CPU 处理慢于帧周期 | 不覆盖正在处理的半缓冲；`g_dma_drops++` 并丢帧 | `g_frame_due` 到达时若 `g_frame_active`，只计数不重启 DMA |
| 样本超过 12-bit 量程 | 饱和到 `4095`，不溢出成小值 | `mock_radar_next_sample()` 钳位 |
| 平方和溢出 `uint32_t` | 8×4095² = 134,152,200 < 2³²，不会溢出；若加长到 64 chirps 必须改 `uint64_t` 或右移 | 本实现每个 bin 只累加 8 chirp，边界计算已量化 |
| `.mock_regs` 未初始化 | 读到随机复位值，POST/配置失败 | 该段 NOLOAD，`mock_radar_init()` 显式写全字段 |
| 向量表/栈顶错 | 取指或首次压栈 HardFault/卡死 | `_estack=0x20400000`、向量表 128 B 对齐；`readelf -x .isr_vector` 验证第 0/1 字 |
| QEMU 参数误用 | `-nographic` 再加 `-serial stdio` 会报 `cannot use stdio by multiple character devices` | 只用 `-M mps2-an385 -nographic -kernel <elf>` |
| 测试超时/僵尸 QEMU | 测试拖慢或残留进程 | 测试用非阻塞读+`Popen.terminate()`，再 `wait(timeout=1)`，失败则 `kill()` |

## 如果你卡住了

1. **先确认能到 `main`，再谈雷达。** 用 `arm-none-eabi-readelf -S` 看 `.isr_vector` 是否在 `0x0`、128 B 对齐，用 `readelf -x .isr_vector` 看第 0 字是不是 `0x20400000`、第 1 字是不是 `Reset_Handler|1`。如果 UART 一个字符都没有，先检查 `Reset_Handler` 的 `.data/.bss` 循环、`main` 是否被链接进来、UART CTRL 是否开了 bit0。
2. **UART 卡死先查 STATE。** MPS2 CMSDK UART 的 `STATE bit0` 是 TX full：写 `DATA` 前必须等它变 0；`CTRL bit0` 不开，字符不会出来。`-nographic` 已经占用了 serial stdio，再加 `-serial stdio` 会直接报多字符设备错误。
3. **SysTick 不进 ISR 查三处。** `LOAD=24999`、`VAL=0`、`CTRL=7`（ENABLE|TICKINT|CLKSOURCE）；向量表第 15 项必须放 `SysTick_Handler`；`radar_ecu.c` 里的函数名必须与 `startup.c` 的 weak 符号同名。主循环里用 `wfi` 等中断时，ISR 只置 `volatile` 标志，不要在里面做 UART 输出或浮点重活。
4. **DMA ping-pong 的计数对不上。** 每半 256 样本、每 tick 64 样本，所以 4 个 tick 后置 `g_dma_ready[0]`，第 8 个 tick 后置 `g_dma_ready[1]`；每帧应看到一次 HT 与一次 TC，3 帧是 `ht_events=3 tc_events=3`。处理前清 `g_dma_ready[half]` 并加编译器屏障，别在 DMA 还在写同一半时提前读。
5. **故障固件没走故障分支。** 确认 Makefile 给 `build/radar_fw_fault.elf` 传了 `-DFAULT_RF_PLL=1`，且 `mock_radar.c` 的条件编译分支确实覆盖 `PLL_LOCK` 置位；另外 PLL 等待循环必须让 SysTick 继续跑（不要关中断忙等），否则 `mock_radar_now_ms()` 永远不前进。

## 实现步骤建议

### Step 1：链接脚本、启动代码与 UART 启动行

先写 `linker.ld`、`startup.c`，用 `arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -O2 -ffreestanding -nostdlib -T linker.ld` 链接一个只打印 `[BOOT]` 的最小 `main`。编译后用 `readelf` 确认 `.isr_vector` 128 B 对齐、`.data` 的 VMA/LMA 不同、`.bss` 为 NOBITS。QEMU 能稳定打印一行并停住，再继续加模块。

### Step 2：RAM mock 雷达 + SPI CRC/NACK + POST

在 `.mock_regs` 段定义 `MockRadarRegs`，用 `_Static_assert` 固化偏移；实现 CRC-8、`mock_spi_write/read`、只读/未初始化 NACK。写 POST：`.data` 哨兵、`.bss` 清零+SRAM 图案、正常 CRC 读回、坏 CRC 必须 NACK。运行后应看到 `[BOOT]` 与 `[POST] clock=OK sram=OK spi_crc=OK spi_badcrc=NACK`。

### Step 3：SysTick 与雷达配置/PLL 故障路径

配置 SysTick 1 ms，实现 `SysTick_Handler`（tick、`mock_radar_tick()`、watchdog、帧标志、DMA 驱动）。主循环按 `CHIP_ID → RF_INIT → PROFILE → FRAME_CFG → 读回 → RF_EN → 等 PLL_LOCK` 执行；等待时用 `wfi` 并服务看门狗。先分别构建正常与 `-DFAULT_RF_PLL=1`，确认正常打印 `[RF] init=OK pll_lock=OK`，故障打印 `[FAULT]/[DTC]/[SAFE_STATE]`。

### Step 4：DMA ping-pong、定点平方和与峰值检测

定义 `g_dma_buf[2][256]`（32 B 对齐）与两个 `volatile` ready 标志。mock DMA 每 tick 写 64 个 Q12 样本，半满置 `ready[0]`、全满置 `ready[1]`。主循环在 `g_frame_due` 时清 `range_power`、启动 DMA；在 ready 时处理对应半帧并将 `s*s` 累加到 `range_power[b]`；两半完成后做局部峰值检测并输出 `[DET]`/`[FRAME]`。确认每帧检测到 bin 10/27。

### Step 5：看门狗、安全状态与 pytest 编排

加上 100 ms mock 看门狗、DTC 状态字节与 `enter_safe_state()`（关 RF、停 DMA、停 SysTick、停在 `wfi`）。写 `practice_c_test.py`：先 `make all`，再用 `Popen` 启动正常/故障 QEMU，非阻塞读 stdout 直到 `dtc=0\n` 或 `reason=RF_PLL_LOCK_TIMEOUT\n`，随后 `terminate()`；断言启动、POST、SPI、6 条 DET、DONE、DTC/SAFE_STATE 与确定性。最后跑一次全套 pytest，确认 20 秒内结束。

## 完整参考解答

**写完再看。** 完整可编译文件在 `embedded/mmwave_radar/code/practice_c_firmware/`：`linker.ld`、`startup.c`、`mock_radar.h`、`mock_radar.c`、`radar_ecu.c`、`Makefile`。下面列出关键实现，与源码逻辑一致；为控制篇幅省略了部分重复的寄存器 switch 与 UART 格式化代码，完整可编译版本见上述目录。

<details>
<summary>点开参考实现</summary>

**链接脚本（`linker.ld`）**

```ld
ENTRY(Reset_Handler)
MEMORY
{
    FLASH (rx)  : ORIGIN = 0x00000000, LENGTH = 4M
    RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 4M
}
_estack = ORIGIN(RAM) + LENGTH(RAM);   /* 0x20400000 */
SECTIONS
{
    .isr_vector : { . = ALIGN(128); KEEP(*(.isr_vector)) . = ALIGN(4); } > FLASH
    .ARM.exidx  : { *(.ARM.exidx*) *(.ARM.extab*) } > FLASH
    .text       : {
        . = ALIGN(4); *(.text) *(.text*) *(.rodata) *(.rodata*) . = ALIGN(4);
    } > FLASH
    .data       : {
        . = ALIGN(4); _sdata = .; *(.data) *(.data*) . = ALIGN(4); _edata = .;
    } > RAM AT > FLASH
    _sidata = LOADADDR(.data);
    .bss (NOLOAD) : {
        . = ALIGN(4); _sbss = .; *(.bss) *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .;
    } > RAM
    .mock_regs (NOLOAD) : {
        . = ALIGN(32); _mock_regs = .; KEEP(*(.mock_regs)) . = ALIGN(4); _emock_regs = .;
    } > RAM
    . = ALIGN(4); end = .;
}
```

**启动代码（`startup.c` 核心）**

```c
extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;
typedef void (*vector_fn)(void);

__attribute__((section(".isr_vector"), used, aligned(128)))
const vector_fn g_pfnVectors[16] = {
    (vector_fn)&_estack, Reset_Handler, NMI_Handler, HardFault_Handler,
    MemManage_Handler, BusFault_Handler, UsageFault_Handler, 0, 0, 0, 0,
    SVC_Handler, DebugMon_Handler, 0, PendSV_Handler, SysTick_Handler,
};

void Reset_Handler(void) {
    uint32_t *src = &_sidata, *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;      /* .data: LMA -> VMA */
    dst = &_sbss;
    while (dst < &_ebss) *dst++ = 0;            /* .bss 清零 */
    SystemInit();                               /* weak 空桩；QEMU 时钟固定 */
    main();
    for (;;) __asm volatile ("wfi");
}

__attribute__((weak)) void SystemInit(void) { }
void Default_Handler(void) { for (;;) __asm volatile ("wfi"); }
/* NMI_Handler 到 SysTick_Handler 均为 weak alias("Default_Handler") */
```

**mock 雷达：CRC、SPI 事务与 PLL（`mock_radar.c` 核心）**

```c
__attribute__((section(".mock_regs"), used, aligned(32)))
volatile MockRadarRegs g_mock_radar;   /* 64 B，偏移用 _Static_assert 固化 */

static uint8_t crc8_step(uint8_t crc, uint8_t byte) {
    uint8_t c = (uint8_t)(crc ^ byte);
    for (unsigned i = 0; i < 8u; i++) {
        c = (uint8_t)((c & 0x80u) ? ((uint8_t)(c << 1) ^ 0x07u) : (uint8_t)(c << 1));
    }
    return c;
}

static uint8_t spi_frame_crc(uint32_t addr, uint32_t data, uint32_t is_write) {
    uint8_t crc = 0u;
    crc = crc8_step(crc, (uint8_t)is_write);
    for (unsigned i = 0; i < 4u; i++) crc = crc8_step(crc, (uint8_t)((addr >> (8u * i)) & 0xFFu));
    for (unsigned i = 0; i < 4u; i++) crc = crc8_step(crc, (uint8_t)((data >> (8u * i)) & 0xFFu));
    return crc;
}

static int mock_spi_transfer(uint32_t addr, uint32_t data, uint32_t is_write,
                             uint8_t crc, uint32_t *rdata) {
    volatile MockRadarRegs *r = &g_mock_radar;
    r->SPI_CMD = addr; r->SPI_DATA = data;
    if (crc != spi_frame_crc(addr, data, is_write)) {
        r->SPI_STATUS = RADAR_SPI_STATUS_NACK | RADAR_SPI_STATUS_CRC_ERR;
        if (rdata) *rdata = 0u;
        return 0;
    }
    if (is_write) {
        if (!radar_apply_write(addr, data)) {   /* 只读/未 RF_INIT 的 RF_EN -> NACK */
            r->SPI_STATUS = RADAR_SPI_STATUS_NACK;
            return 0;
        }
        r->SPI_STATUS = 0u;
        return 1;
    }
    uint32_t value = 0u;
    if (!radar_apply_read(addr, &value)) {      /* 只读状态/未知地址 -> NACK */
        r->SPI_STATUS = RADAR_SPI_STATUS_NACK;
        return 0;
    }
    r->SPI_DATA = value; r->SPI_STATUS = 0u;
    if (rdata) *rdata = value;
    return 1;
}

void mock_radar_tick(void) {
    volatile MockRadarRegs *r = &g_mock_radar;
    s_now_ms++;
    if ((r->RF_CTRL & RADAR_RF_CTRL_RF_EN) == 0u) return;
#if defined(FAULT_RF_PLL) && (FAULT_RF_PLL != 0)
    r->RF_STATUS &= ~RADAR_RF_STATUS_PLL_LOCK;
    if ((s_now_ms - s_rf_enable_ms) >= RADAR_PLL_TIMEOUT_MS)
        r->RF_STATUS |= RADAR_RF_STATUS_PLL_FAULT;
#else
    if ((s_now_ms - s_rf_enable_ms) >= RADAR_PLL_LOCK_DELAY_MS)
        r->RF_STATUS |= RADAR_RF_STATUS_PLL_LOCK;
#endif
}

uint16_t mock_radar_next_sample(void) {
    uint32_t v = 64u;  /* 噪声底 */
    for (unsigned t = 0; t < 2u; t++) {
        int32_t d = (int32_t)s_bin - (int32_t)k_targets[t].bin;
        if (d == 0) v += k_targets[t].amp;
        else if (d == 1 || d == -1) v += k_targets[t].amp / 2u;
        else if (d == 2 || d == -2) v += k_targets[t].amp / 4u;
    }
    v += (s_chirp * 37u + s_bin * 13u) % 17u;
    if (v > 4095u) v = 4095u;
    if (++s_bin == 64u) { s_bin = 0u; if (++s_chirp == 8u) s_chirp = 0u; }
    return (uint16_t)v;
}
/* k_targets[2] = {{10, 1800}, {27, 1200}}；完整 mock_radar_init() 显式清零所有字段 */
```

**采集核心：DMA 节拍、SysTick ISR、定点峰值与主循环（`radar_ecu.c` 核心）**

```c
static volatile uint16_t g_dma_buf[2][HALF_SAMPLES] __attribute__((aligned(32)));
static volatile uint8_t  g_dma_ready[2], g_dma_active, g_dma_half;
static volatile uint32_t g_dma_pos, g_ht_events, g_tc_events, g_dma_drops;

static void mock_dma_tick(void) {
    if (!g_dma_active) return;
    for (uint32_t i = 0; i < DMA_SAMPLES_PER_TICK; i++) {
        if (g_dma_pos < HALF_SAMPLES)
            g_dma_buf[g_dma_half][g_dma_pos++] = mock_radar_next_sample();
    }
    if (g_dma_pos >= HALF_SAMPLES) {
        if (g_dma_half == 0u) {
            g_dma_ready[0] = 1u; g_ht_events++; g_dma_half = 1u; g_dma_pos = 0u;
        } else {
            g_dma_ready[1] = 1u; g_tc_events++; g_dma_active = 0u;
        }
    }
}

void SysTick_Handler(void) {
    g_tick_ms++;
    mock_radar_tick();
    if (g_wdg_enabled && ++g_wdg_ticks > WDG_TIMEOUT_MS) g_wdg_fault = 1u;
    if (g_acq_enabled && (int32_t)(g_tick_ms - g_next_frame_ms) >= 0) {
        g_frame_due = 1u;
        g_next_frame_ms = g_tick_ms + FRAME_PERIOD_MS;
    }
    if (g_dma_active) mock_dma_tick();
}

static void process_half(uint32_t half) {
    const volatile uint16_t *buf = &g_dma_buf[half][0];
    for (uint32_t c = 0u; c < CHIRPS_PER_HALF; c++) {
        const volatile uint16_t *row = buf + c * RANGE_BINS;
        for (uint32_t b = 0u; b < RANGE_BINS; b++) {
            uint32_t s = (uint32_t)row[b];
            g_range_power[b] += s * s;  /* Q12*Q12=Q24；8 chirp 累加在 uint32 内 */
        }
    }
}

static void finish_frame(void) {
    uint32_t peaks = 0u;
    for (uint32_t b = 1u; b + 1u < RANGE_BINS; b++) {
        uint32_t p = g_range_power[b];
        if (p >= PEAK_THRESHOLD_Q24 && p > g_range_power[b - 1u] && p >= g_range_power[b + 1u]) {
            peaks++;
            uart_puts("[DET] frame="); uart_put_u32(g_current_frame);
            uart_puts(" bin="); uart_put_u32(b);
            uart_puts(" range_mm="); uart_put_u32(b * RANGE_RES_MM);
            uart_puts(" power_q24="); uart_put_u32(p); uart_puts("\n");
        }
    }
    g_total_peaks += peaks;
    uart_puts("[FRAME] frame="); uart_put_u32(g_current_frame);
    uart_puts(" peaks="); uart_put_u32(peaks);
    uart_puts(" halves=2 dma_drops="); uart_put_u32(g_dma_drops);
    uart_puts(" wdg_fault="); uart_put_u32(g_wdg_fault); uart_puts("\n");
}

void main(void) {
    uart_init(); mock_radar_init();
    uart_puts("[BOOT] mps2-an385 reset ok mock_regs=");
    uart_put_hex32((uint32_t)(uintptr_t)mock_radar_regs()); uart_puts("\n");
    post_run();                             /* 失败则 DTC 0x0004 + SAFE_STATE */
    systick_init(); wdg_enable();           /* 1 ms tick，先供 PLL 超时与看门狗 */
    if (!radar_configure())
        enter_safe_state(DTC_SPI_CONFIG_MISMATCH, "SPI_CONFIG_MISMATCH",
                         "SPI_CONFIG_MISMATCH");
    if (!radar_wait_pll())
        enter_safe_state(DTC_RF_PLL_LOCK_TIMEOUT, "RF_PLL_LOCK_TIMEOUT",
                         "RF_PLL_LOCK_TIMEOUT");
    g_next_frame_ms = g_tick_ms + FRAME_PERIOD_MS; g_acq_enabled = 1u;

    uint32_t frames_done = 0u;
    for (;;) {
        wdg_service();
        if (g_wdg_fault)
            enter_safe_state(DTC_WATCHDOG_TIMEOUT, "WATCHDOG_TIMEOUT",
                             "WATCHDOG_TIMEOUT");
        if (g_frame_due) {
            g_frame_due = 0u;
            if (g_frame_active) g_dma_drops++;
            else {
                g_frame_active = 1u; g_current_frame = frames_done + 1u;
                for (uint32_t b = 0u; b < RANGE_BINS; b++) g_range_power[b] = 0u;
                mock_dma_start_frame();
                uart_puts("[ACQ] frame="); uart_put_u32(g_current_frame);
                uart_puts(" samples=512 halves=2\n");
            }
        }
        if (g_dma_ready[0]) {
            g_dma_ready[0] = 0u; __asm volatile ("" ::: "memory"); process_half(0u);
        }
        if (g_dma_ready[1]) {
            g_dma_ready[1] = 0u; __asm volatile ("" ::: "memory"); process_half(1u);
            if (g_frame_active) {
                finish_frame(); g_frame_active = 0u; frames_done++;
                if (frames_done >= TARGET_FRAMES) break;
            }
        }
        __asm volatile ("wfi");
    }
    /* 打印 [DONE]（frames/peaks/ht/tc/drops/wdg_fault/wdg_services/dtc=0）后停 wfi */
}
```

**解答说明**：

- **`.data` 哨兵与 `.bss` 图案不是走形式**：`g_boot_clock_sentinel` 放 `.data` 验证链接脚本的 LMA→VMA 拷贝；`g_post_sram` 放 `.bss`，POST 先确认上电为 0 再写入/读回图案，能抓到启动代码漏清 `.bss` 的典型错误。
- **为什么 mock 雷达寄存器放 RAM**：没有雷达硬件时不伪造 `0x4001xxxx` 外设地址；`.mock_regs` 位于 data SRAM，`volatile` 保证编译器每次访问，`_Static_assert(offsetof)` 把偏移固化到编译期。真机把基址换成真实 SPI/MMIO 窗口即可复用驱动状态机。
- **为什么 `g_dma_buf`、`g_dma_ready` 要 `volatile`**：DMA/ISR 写、主循环读；没有 `volatile` 时 `-O2` 可能把 ready 检查提到循环外或缓存缓冲内容。`__asm volatile ("" ::: "memory")` 阻止编译器把 half 处理与 flag 清零重排。Cortex-M3 没有数据 cache，所以这里不需要 clean/invalidate；M7 上还必须按 Ch 14 做 cache 维护。
- **为什么 DMA 半满/全满用两个标志而不是一个计数器**：每个标志对应一块所有权明确的缓冲区；主循环一次只处理就绪的一半，另一块仍归 DMA。若主循环慢到下一帧到达，`g_frame_active` 仍为 1，直接丢帧并累计 `g_dma_drops`，不会让 DMA 覆盖正在处理的缓冲。
- **为什么 PLL 等待用 SysTick 而不是忙循环计数**：真实 ECU 的超时单位是毫秒；SysTick ISR 每 ms 推进 `mock_radar_tick()` 和看门狗，主循环用 `wfi` 让出 CPU，避免忙等时把看门狗饿死。故障固件不靠 `#ifdef` 特判输出，而是让同一套状态机在 50 ms 超时后自然进入 DTC/SAFE_STATE，这样故障路径和正常路径共用代码。
- **定点量纲**：ADC 样本视为 Q12；平方后是 Q24，8 个 chirp 累加仍是 Q24 整数且小于 2³²；`range_mm` 直接用 bin×234 的整数换算。没有 `float`/`libm`，因此 `-nostdlib` 链接也能在 Cortex-M3 上运行。

</details>

## 验收测试

进入固件目录构建并手工验证（`make` 两个目标）：

```bash
cd embedded/mmwave_radar/code/practice_c_firmware
make clean && make
arm-none-eabi-readelf -S build/radar_fw.elf | grep -E 'isr_vector|\.text|\.data|\.bss|mock_regs'
qemu-system-arm -M mps2-an385 -nographic -kernel build/radar_fw.elf
qemu-system-arm -M mps2-an385 -nographic -kernel build/radar_fw_fault.elf
```

自动化测试（在仓库根目录运行）：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python -m pytest embedded/mmwave_radar/code/practice_c_test.py -v
```

本机真实输出：

```text
============================= test session starts ==============================
platform linux -- Python 3.14.4, pytest-9.2.0, pluggy-1.7.0
rootdir: /data/Learning-with-Claude
collecting ... collected 6 items

embedded/mmwave_radar/code/practice_c_test.py::test_normal_boot_and_post PASSED [ 16%]
embedded/mmwave_radar/code/practice_c_test.py::test_spi_config_and_pll_lock PASSED [ 33%]
embedded/mmwave_radar/code/practice_c_test.py::test_fixed_point_range_detection PASSED [ 50%]
embedded/mmwave_radar/code/practice_c_test.py::test_dma_pingpong_watchdog_and_completion PASSED [ 66%]
embedded/mmwave_radar/code/practice_c_test.py::test_fault_injection_dtc_and_safe_state PASSED [ 83%]
embedded/mmwave_radar/code/practice_c_test.py::test_normal_and_fault_are_distinct_and_deterministic PASSED [100%]

============================== 6 passed in 0.40s ===============================
```

| 测试 | 输入/固件 | 验证点 |
|---|---|---|
| `test_normal_boot_and_post` | `radar_fw.elf` | `[BOOT]`、`mock_regs` 位于 data SRAM、POST 四项（clock/sram/spi_crc/spi_badcrc） |
| `test_spi_config_and_pll_lock` | 正常固件 | `CHIP_ID`、PROFILE/FRAME_CFG 读回、PLL 锁定、无 SAFE_STATE/DTC |
| `test_fixed_point_range_detection` | 正常固件 | 6 条 DET、每帧 bin 10/27、range 2340/6318 mm、power 门限与强弱关系 |
| `test_dma_pingpong_watchdog_and_completion` | 正常固件 | 3 帧、2 半/帧、`ht_events=tc_events=3`、无丢帧、看门狗服务次数 >0 |
| `test_fault_injection_dtc_and_safe_state` | `radar_fw_fault.elf` | `[FAULT]`、DTC `0x0001` 状态 `0x09`、`[SAFE_STATE]`、无 DET/DONE |
| `test_normal_and_fault_are_distinct_and_deterministic` | 正常 + 故障 | 两条路径互斥；正常固件重复运行 DET 行完全一致 |

测试用非阻塞 `os.read` + `selectors` 读取 QEMU stdout，看到 `dtc=0\n`（正常）或 `reason=RF_PLL_LOCK_TIMEOUT\n`（故障）后调用 `terminate()`，随后 `wait(timeout=1)`，超时则 `kill()`；因此不会留下 QEMU 进程，也不会被 `timeout` 的 signal 15 行污染断言。

## 延伸挑战（加分）

1. **把 mock DMA 做成真正循环（circular）模式**：一帧结束后自动回绕，用 CPU/DMA 所有权掩码拒绝覆盖未处理半缓冲；人为让 `process_half()` 变慢，观察 `overrun/drop` 计数并实现丢帧策略（Ch 14 的“CPU 慢于 DMA”）。
2. **加入双定时器与中断优先级**：用 CMSDK Timer 产生帧触发、SysTick 做 1 ms 系统 tick，设置不同 NVIC 优先级；在 ISR 里读 DWT `CYCCNT` 记录中断到达抖动，对比 `wfi` 与忙等。
3. **把 SPI mock 改成字节级状态机**：用 8-bit 传输逐字节模拟 MOSI/MISO/CS，校验 CS 建立/保持、burst 连续性与 CRC 重试（NACK 后退避重发 1 次），再对照 Ch 16 的配置状态机。
4. **扩展故障矩阵与 DTC 存储**：注入 RAM 图案错误、SPI 读回不一致、主循环卡死让看门狗超时（DTC `0x0002/0x0003/0x0004`），把 DTC 写入一个 RAM NVM mock 并在复位后保留，模拟 Ch 25 的 confirmed/pending 状态转换。
5. **定点性能与精度对照**：把平方和换成 Q15 幅度近似/移位加法，或用 16 点测距降采样；用 SysTick/DWT 统计处理周期，比较峰值位置与耗时的取舍（Ch 29）。

## 自我检核

- [ ] 能不看代码说出复位后 CPU 读的两个字、`_estack` 的值，以及 `.data` 从 LMA 拷到 VMA 的原因。
- [ ] 能解释为什么 `.mock_regs` 用 `NOLOAD` 且必须显式初始化，以及为什么它放在 `0x2000xxxx` 而不是编一个 `0x4001xxxx`。
- [ ] 能说出 mock SPI 事务的 CRC 覆盖哪些字节，以及坏 CRC 时 `SPI_STATUS` 和寄存器值分别发生什么。
- [ ] 能画出 20 ms 帧内“SysTick 填 half0 → HT → CPU 处理 half0 + DMA 填 half1 → TC → CPU 处理 half1”的时间线，并解释 `g_dma_buf` 为何要 `volatile` 与 32 B 对齐。
- [ ] 能算出 64 bins × 8 chirps × Q12 平方和在 `uint32_t` 下为什么安全；若改成 64 chirps 会在哪一步溢出。
- [ ] 能解释 `-DFAULT_RF_PLL=1` 为什么让同一个状态机在 50 ms 后进入 `[DTC]`/`[SAFE_STATE]`，以及看门狗超时 DTC 如何触发。
- [ ] 能说明测试为什么用 `Popen` 读到结束标记后 `terminate()`，而不是 `timeout` 或 `-serial stdio`。

## 延伸阅读

- **ARMv7-M Architecture Reference Manual（ARM DDI 0403）**：读 B1.5 异常模型与 B3.4 SysTick/NVIC 寄存器，核对向量表第 15 项、VTOR 128 B 对齐与 SysTick CTRL/LOAD/VAL 位定义；与 Ch 10/13 对照。
- **ARM MPS2 Technical Reference Manual（AN385）**：读 memory map 与 CMSDK APB UART 章节，核对 `0x00000000`/`0x20000000` 内存窗口、UART0 `0x40004000` 的 DATA/STATE/CTRL/BAUDDIV 偏移；本练习只使用该板在 QEMU 中真实建模的部分。
- **QEMU 文档 `docs/system/arm/mps2.rst` 与 `qemu-system-arm --version`**：确认 `mps2-an385` 是 Cortex-M3 且 `-kernel` 加载 ELF 到 `0x0`；版本钉定为 10.2.1，不同 QEMU 版本的外设建模可能有差异。
- **GNU ld 官方手册（Scripts / MEMORY / SECTIONS / LOADADDR / KEEP）**：配合 `readelf -lS` 核对 `.data` 的 VMA/LMA 与 `.bss`/`.mock_regs` 的 NOBITS；和 Ch 11 的链接脚本例子互为参照。
- **ISO 14229-1（UDS）DTC 状态字节与 ISO 26262 安全状态概念**：读 DTC status bit0/bit3 的定义以及“故障时禁止发射/进入安全状态”的安全目标；本练习的 `0x09` 与 `[SAFE_STATE]` 是简化映射，真机还需结合 Ch 25/28 的故障管理与 FTTI。
- **《The Definitive Guide to ARM Cortex-M3 and Cortex-M4 Processors》（Joseph Yiu）**：读异常进入/退出、SysTick、DMA 与低功耗章节，把本练习的 `wfi` 主循环、ISR 只置标志、看门狗服务理解成可上真机的工程习惯。

这条链跑通后，你已经能在 QEMU 上从复位一路定位到安全状态；下一步把校准/BIST 与 OTA 故障注入接进同一套 ECUs 生命周期。

→ [练习 D：校准、BIST 与 OTA 故障注入](./practice-d-calibration-bist-ota.md)
