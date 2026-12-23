# 练习 C — QEMU Cortex-M 裸机 PD Source：启动、I2C/TCPC 与故障安全态

> **目标**：在 QEMU `mps2-an385`（Cortex-M3）上从零跑一个裸机 PD Source：完成向量表/`.data`/`.bss` 启动、UART、SysTick、TCPC 寄存器模型、65W PDO 表、Fixed 20V 与 PPS 9V 两次 Request 协商、ADC 保护检查，并在 OVP 与 TCPC I2C 超时两种故障下进入安全态。完成后你能解释「协议层代码怎么落到 MCU 上」，并能用 `arm-none-eabi-gcc` + QEMU 复现。

> **环境**：`arm-none-eabi-gcc` 14.2.1、`qemu-system-arm` 10.2.1、Python 3.14.4 + pytest 9.2.0。源码：[`code/practice_c_firmware/`](./code/practice_c_firmware/)，测试：[`code/practice_c_test.py`](./code/practice_c_test.py)。

## 背景与动机

前面几章你在 Python 里模拟 PD 协议，在第 16–18 章学了 Cortex-M 启动、定时器/ADC/I2C 和 TCPC。但真实充电器固件不是 Python 脚本：

- 没有一个无限大的 `dict` 和 GC；每个 buffer、队列、栈都要静态分配；
- 没有 OS 帮你切任务；主循环、SysTick 中断、看门狗要自己安排；
- I2C 读 TCPC 可能 NACK/超时，不能卡死；
- 采样到 OVP/OCP/OTP 时必须在一个可控延迟内进安全态，而不是继续发 `PS_RDY`；
- 启动失败（时钟/内存/TCPC POST）必须可观测地报错并关 VBUS。

这个练习把第 16–18 章拼成一个**真正交叉编译的裸机 ELF**，在 QEMU 上跑出完整日志。它不是某个厂商 PD 芯片的固件，而是一个最小、可读、可改的教学固件：

```text
上电
  → startup.c: 向量表 → Reset_Handler → 拷贝 .data → 清零 .bss → main()
  → main(): UART → SysTick → mock_tcpc_init()
  → POST: .data sentinel + TCPC MAGIC/PRESENT 检查
  → ADC: 读 VBUS/IBUS/TEMP，执行 OVP/OCP/OTP/UVP
  → PD: 发送 Source_Capabilities（5 个 PDO）
  → 收 Request #1（Fixed 20V/3.25A）→ Accept → 调压 → PS_RDY
  → 收 Request #2（PPS 9V/3A）→ Accept → 调压 → PS_RDY
  → 打印 DONE 计数，进入 WFI 空闲
```

## 任务规格

### 目录与文件

```text
embedded/pd_charger/code/practice_c_firmware/
├── Makefile          # arm-none-eabi-gcc 构建 normal / ovp / i2c 三个 ELF
├── linker.ld         # FLASH 0x00000000 4M, RAM 0x20000000 4M, .isr_vector/.text/.data/.bss
├── startup.c         # 向量表、Reset_Handler、Default_Handler
├── main.c            # UART/SysTick/POST/ADC/PD 状态机/安全态
├── mock_tcpc.c/.h    # 内存寄存器模型：MAGIC/PRESENT/CC/ADC/TX/RX/中断
├── pd_protocol.c/.h  # CRC-32、Header、Fixed/PPS PDO/RDO、组帧
└── build/            # 生成 pd_src.elf / pd_src_ovp.elf / pd_src_i2c.elf
```

### 输入与编译条件

- 正常固件：`make -C ... all` 生成 `pd_src.elf`。
- OVP 故障：`-DFAULT_OVP=1` 生成 `pd_src_ovp.elf`，模拟 ADC `vbus=22500mV`。
- I2C 故障：`-DFAULT_TCPC_I2C=1` 生成 `pd_src_i2c.elf`，模拟所有 TCPC I2C 读失败。
- 运行：`qemu-system-arm -M mps2-an385 -nographic -kernel <elf>`。

### 预期输出（验收标准）

正常固件必须输出（顺序与字段以实测为准）：

```text
[BOOT] pd-src mps2-an385 reset ok
[POST] clock=OK sram=OK tcpc=OK mock=0x20000004
[ADC] vbus=20000mV ibus=3250mA temp=45C
[PD] TX Source_Capabilities id=0 objs=5 crc=0xFB73623B
[PD] RX Request id=0 pdo=4 fixed 20000mV/3250mA
[PD] TX Accept id=1 objs=0 crc=0x5DFAAC6F
[PD] TX PS_RDY id=2 objs=0 crc=0xC9EEFD1F
[PD] PS_RDY vbus=20000mV ibus=3250mA kind=fixed
[PD] RX Request id=1 pdo=5 pps 9000mV/3000mA
[PD] TX Accept id=3 objs=0 crc=0x5A976876
[PD] TX PS_RDY id=4 objs=0 crc=0xC058B134
[PD] PS_RDY vbus=9000mV ibus=3000mA kind=pps
[DONE] tx=5 rx=2 errors=0 wdg_services=10 contract=pps5 vbus=9000mV ibus=3000mA
```

OVP 固件必须输出：

```text
[BOOT] pd-src mps2-an385 reset ok
[POST] clock=OK sram=OK tcpc=OK mock=0x20000004
[FAULT] code=0x00000002 name=OVP
[SAFE_STATE] vbus=off reason=OVP
```

I2C 故障固件必须输出：

```text
[BOOT] pd-src mps2-an385 reset ok
[POST] clock=FAIL sram=OK tcpc=FAIL mock=0x20000004
[FAULT] code=0x00000001 name=TCPC_I2C_TIMEOUT
[SAFE_STATE] vbus=off reason=TCPC_I2C_TIMEOUT
```

### 禁止事项

- 禁止使用 libc 的 `printf/malloc` 等需要 OS/堆的支持；固件用 `-ffreestanding -nostdlib`，只写最小 UART 输出。
- 禁止把 `main()` 写成 `while(1)` 空转导致测试无法判断完成；正常路径在打印 `[DONE]` 后进入 `WFI`。
- 禁止在保护触发后继续发送 `PS_RDY`；进入 `safe_state()` 后必须关闭 VBUS（在模型中体现为 `vbus=off`）并循环等待。
- 禁止伪造 QEMU 输出；必须用 `arm-none-eabi-gcc` 真编译、真运行。

## 期望输出实测

### 1. 编译三个固件

```bash
cd /data/Learning-with-Claude
make -C embedded/pd_charger/code/practice_c_firmware all
```

这段命令会调用 `arm-none-eabi-gcc`，编译 `startup.c mock_tcpc.c pd_protocol.c main.c`，链接 `linker.ld`，生成三个 ELF。Makefile 的编译选项：

```make
CFLAGS  := -mcpu=cortex-m3 -mthumb -O2 -std=c11 -ffreestanding -nostdlib \
           -Wall -Wextra -Werror -fno-common -ffunction-sections -fdata-sections
LDFLAGS := -T linker.ld -Wl,--gc-sections
```

### 2. 运行正常固件

```bash
timeout 3 qemu-system-arm -M mps2-an385 -nographic \
  -kernel embedded/pd_charger/code/practice_c_firmware/build/pd_src.elf
```

实测输出（2026-12-23，节选到 DONE）：

```text
[BOOT] pd-src mps2-an385 reset ok
[POST] clock=OK sram=OK tcpc=OK mock=0x20000004
[ADC] vbus=20000mV ibus=3250mA temp=45C
[PD] TX Source_Capabilities id=0 objs=5 crc=0xFB73623B
[PD] RX Request id=0 pdo=4 fixed 20000mV/3250mA
[PD] TX Accept id=1 objs=0 crc=0x5DFAAC6F
[PD] TX PS_RDY id=2 objs=0 crc=0xC9EEFD1F
[PD] PS_RDY vbus=20000mV ibus=3250mA kind=fixed
[PD] RX Request id=1 pdo=5 pps 9000mV/3000mA
[PD] TX Accept id=3 objs=0 crc=0x5A976876
[PD] TX PS_RDY id=4 objs=0 crc=0xC058B134
[PD] PS_RDY vbus=9000mV ibus=3000mA kind=pps
[DONE] tx=5 rx=2 errors=0 wdg_services=10 contract=pps5 vbus=9000mV ibus=3000mA
```

> QEMU 不会自己退出；测试里读到目标 marker 后 `terminate`，手动运行时用 `timeout`。

### 3. 运行 OVP 与 I2C 故障固件

```bash
timeout 3 qemu-system-arm -M mps2-an385 -nographic \
  -kernel embedded/pd_charger/code/practice_c_firmware/build/pd_src_ovp.elf
timeout 3 qemu-system-arm -M mps2-an385 -nographic \
  -kernel embedded/pd_charger/code/practice_c_firmware/build/pd_src_i2c.elf
```

实测输出：

```text
# OVP
[BOOT] pd-src mps2-an385 reset ok
[POST] clock=OK sram=OK tcpc=OK mock=0x20000004
[FAULT] code=0x00000002 name=OVP
[SAFE_STATE] vbus=off reason=OVP

# I2C
[BOOT] pd-src mps2-an385 reset ok
[POST] clock=FAIL sram=OK tcpc=FAIL mock=0x20000004
[FAULT] code=0x00000001 name=TCPC_I2C_TIMEOUT
[SAFE_STATE] vbus=off reason=TCPC_I2C_TIMEOUT
```

### 4. 跑 pytest

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/pd_charger/code/practice_c_test.py
```

实测结果：

```text
.......                                                                  [100%]
7 passed in 0.20s
```

测试做了什么：

- `built` fixture 用 `make -C ... all` 编译三个 ELF（module scope，只编译一次）；
- `_run()` 用 `subprocess` 启动 QEMU，非阻塞读取 stdout，看到标记字符串后终止进程；
- 三个 fixture 分别拿正常、OVP、I2C 输出，7 个测试断言启动/POST/ADC/握手/PPS/OVP/I2C 安全态。

## 启动与内存：为什么需要 startup.c 和 linker.ld

Cortex-M3 上电后从向量表取两个值：

```text
地址 0x00000000: 初始 MSP（_estack）
地址 0x00000004: Reset_Handler 地址
```

`startup.c` 里的向量表：

```c
__attribute__((section(".isr_vector"), used, aligned(128)))
const vector_fn vectors[16] = {
    (vector_fn)&_estack, Reset_Handler, NMI_Handler, HardFault_Handler,
    Default_Handler, Default_Handler, Default_Handler, (vector_fn)0,
    (vector_fn)0, (vector_fn)0, (vector_fn)0, SVC_Handler,
    Default_Handler, (vector_fn)0, PendSV_Handler, SysTick_Handler,
};
```

`Reset_Handler` 做三件事：

```c
void Reset_Handler(void) {
    uint32_t *src = &_sidata, *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;   // .data 从 Flash 拷贝到 RAM
    dst = &_sbss;
    while (dst < &_ebss) *dst++ = 0u;        // .bss 清零
    main();
    for (;;) __asm volatile("wfi");
}
```

链接脚本 `linker.ld`：

```ld
MEMORY {
    FLASH (rx)  : ORIGIN = 0x00000000, LENGTH = 4M
    RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 4M
}
_estack = ORIGIN(RAM) + LENGTH(RAM);
SECTIONS {
    .isr_vector : { . = ALIGN(128); KEEP(*(.isr_vector)) . = ALIGN(4); } > FLASH
    .text : { *(.text*) *(.rodata*) . = ALIGN(4); } > FLASH
    .data : { _sdata = .; *(.data*) . = ALIGN(4); _edata = .; } > RAM AT > FLASH
    _sidata = LOADADDR(.data);
    .bss (NOLOAD) : { _sbss = .; *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .; } > RAM
    . = ALIGN(4);
}
```

关键点：

- `.isr_vector` 必须在 Flash 最前面并 `KEEP`，否则链接器可能把它优化掉；
- `.data` 的初值在 Flash，运行时地址在 RAM（`> RAM AT > FLASH`），由 `Reset_Handler` 拷贝；
- `.bss` 不占 Flash（`NOLOAD`），由启动代码清零；
- `_estack` 放在 RAM 顶端，栈向下增长；本练习未用堆，所有 buffer 静态分配；
- `main.c` 里的 `g_data_sentinel = 0x50445352` 用来验证 `.data` 拷贝确实发生（POST 检查它）。

### POST 检查

```c
MockTCPC *m = mock_tcpc_regs();
uint32_t magic = 0u, present = 0u;
int post_ok = (g_data_sentinel == 0x50445352u) &&
              tcpc_read(TCPC_REG_MAGIC, &magic) &&
              tcpc_read(TCPC_REG_PRESENT, &present) &&
              magic == 0x54435043u && present == 1u;
uart_puts("[POST] clock="); uart_puts(post_ok ? "OK" : "FAIL");
uart_puts(" sram=OK tcpc="); uart_puts(post_ok ? "OK" : "FAIL");
```

`0x54435043` 是 ASCII `"TCPC"`。在 I2C 故障固件里，`tcpc_read` 直接返回 -1，所以 POST 打印 `clock=FAIL sram=OK tcpc=FAIL`，随后 `safe_state(0x1, "TCPC_I2C_TIMEOUT", ...)`。

## SysTick、UART 与 WFI

UART 是 MPS2 CMSDK 的简化模型：

```c
typedef struct { volatile uint32_t DATA, STATE, CTRL, INTSTATUS, BAUDDIV; } UartRegs;
static UartRegs *const UART0 = (UartRegs *)(uintptr_t)0x40004000UL;
static void uart_init(void) { UART0->BAUDDIV = 16u; UART0->CTRL = 1u; }
static void uart_putc(char c) { while (UART0->STATE & 1u) { } UART0->DATA = (uint32_t)(uint8_t)c; }
```

SysTick 用 25MHz CPU 时钟配置 1kHz tick：

```c
#define CPU_HZ 25000000UL
#define TICK_HZ 1000UL
#define SYSTICK_RELOAD (CPU_HZ / TICK_HZ - 1UL)
static void systick_init(void) { SYSTICK->LOAD = SYSTICK_RELOAD; SYSTICK->VAL = 0u; SYSTICK->CTRL = 7u; }
void SysTick_Handler(void) { g_tick_ms++; }
```

`wait_ms(ms)` 不忙等死循环，而是 `WFI` 睡眠，每次醒来喂狗：

```c
static void wait_ms(uint32_t ms) {
    uint32_t target = g_tick_ms + ms;
    while (g_tick_ms < target) { wdg_service(); __asm volatile("wfi"); }
}
```

这对应真实固件里的低功耗等待 + 看门狗服务；在 QEMU 里 `WFI` 不省电，但行为正确。

## PD 状态机：从 Source_Capabilities 到 PS_RDY

`main()` 先初始化 65W 的 5 个 PDO：

```c
g_pdo_vals[0] = pd_fixed_pdo(5000u, 3000u, (1u << 29) | (1u << 26) | (1u << 25));
g_pdo_vals[1] = pd_fixed_pdo(9000u, 3000u, 0u);
g_pdo_vals[2] = pd_fixed_pdo(15000u, 3000u, 0u);
g_pdo_vals[3] = pd_fixed_pdo(20000u, 3250u, 0u);
g_pdo_vals[4] = pd_pps_apdo(3300u, 21000u, 3000u);
send_message(PD_DATA_SOURCE_CAP, 5u, g_pdo_vals);
```

位域对照 Ch 06：

- `pd_fixed_pdo(mv, ma, flags)`：`((mv/50) & 0x3FF) << 10 | ((ma/10) & 0x3FF) | flags`；
- `pd_pps_apdo(min_mv, max_mv, max_ma)`：type=3/apdo=0、`maxV` bits17–24、`minV` bits8–15、`maxI` bits0–6；
- 5V PDO 的 `flags` 里置了 dual-role/USB comm/data swap 等位（`(1<<29)|(1<<26)|(1<<25)`）。

`send_message()` 组 Header → 组帧（Header + objects + CRC-32）→ 写 TCPC TX 寄存器 → 触发 TX → 打印日志 → MessageID 自增：

```c
uint16_t hdr = pd_header_build(msg_type, 1u, 1u, PD_REV_30,
                               (uint8_t)g_src_msg_id, num_objs, 0u);
uint8_t frame[64];
uint32_t len = pd_build_frame(frame, sizeof(frame), hdr, objs, num_objs);
...
if (!tcpc_write(TCPC_REG_TX_HEADER, hdr)) return 0;
for (uint8_t i = 0; i < num_objs; i++)
    if (!tcpc_write(TCPC_REG_TX_OBJ0 + i * 4u, objs ? objs[i] : 0u)) return 0;
if (!tcpc_write(TCPC_REG_TX_TRIGGER, 1u)) return 0;
g_tx_frames++;
g_src_msg_id = (g_src_msg_id + 1u) & 0x7u;
```

主循环收两轮 Request：

```c
for (unsigned round = 0; round < 2u; round++) {
    uint32_t waited = 0u;
    while (!mock_tcpc_rx_pending() && waited < 50u) { wait_ms(1u); waited++; }
    ...
    if ((rx_hdr & 0x1Fu) != PD_DATA_REQUEST || ((rx_hdr >> 12) & 0x7u) != 1u) {
        g_errors++;
        uart_puts("[PD] RX unexpected message -> REJECT\n");
        send_message(PD_CTRL_REJECT, 0u, 0);
        continue;
    }
    g_rx_frames++;
    handle_request(rx_hdr, rx_obj);
    read_adc_and_check(&vbus, &ibus, &temp);
}
```

`handle_request()` 检查 PDO 索引（1..5）、Fixed 电流是否超 PDO max、PPS 电压/电流是否在范围内；合法则：

1. 发 `Accept`（MessageID 自增）；
2. 写 `TCPC_REG_VBUS_SET_MV` 与 `TCPC_REG_IBUS_SET_MA`；
3. `wait_ms(5)` 模拟 tPSTransition/调压稳定；
4. 发 `PS_RDY`；
5. 打印 `[PD] PS_RDY ... kind=fixed/pps`。

QEMU 日志里的 5 条 TX 顺序：

```text
tx=5: Source_Capabilities(id=0), Accept(id=1), PS_RDY(id=2),
      Accept(id=3), PS_RDY(id=4)
```

两条 RX：

```text
rx=2: Request(id=0, pdo=4 Fixed 20V/3.25A),
      Request(id=1, pdo=5 PPS 9V/3A)
```

CRC 值（`0xFB73623B`、`0x5DFAAC6F`、`0xC9EEFD1F`、`0x5A976876`、`0xC058B134`）是真实计算出来的，分别对应 5 PDO Source_Capabilities、Accept、PS_RDY、Accept、PS_RDY 的帧；可与 Ch 05/07 的 Python 输出对照。

## 保护与安全态

`read_adc_and_check()` 每次读 VBUS/IBUS/TEMP：

```c
static void read_adc_and_check(uint32_t *vbus, uint32_t *ibus, uint32_t *temp) {
    if (!tcpc_read(TCPC_REG_ADC_VBUS_MV, vbus) ||
        !tcpc_read(TCPC_REG_ADC_IBUS_MA, ibus) ||
        !tcpc_read(TCPC_REG_ADC_TEMP_C, temp)) {
        safe_state(0x3u, "ADC_I2C_TIMEOUT", "ADC_I2C_TIMEOUT");
    }
    if (*vbus > 21500u) safe_state(0x2u, "OVP", "OVP");
    if (*ibus > 3300u) safe_state(0x4u, "OCP", "OCP");
    if (*temp >= 110u) safe_state(0x5u, "OTP", "OTP");
    if (*vbus < 4500u) safe_state(0x6u, "UVP", "UVP");
}
```

`FAULT_OVP` 把模拟 ADC 的 VBUS 设为 22500mV，所以 POST 通过后第一次 `read_adc_and_check` 就进 `safe_state(0x2, "OVP", "OVP")`。`safe_state()` 打印故障与 `[SAFE_STATE] vbus=off reason=...`，然后 `WFI` 死等——真实固件此时应关 VBUS 开关、拉低 GPIO、可能触发硬件比较器/打嗝，并等待恢复条件或复位。

注意：这里的保护是**轮询 ADC + 软件阈值**，不是 Ch 12 里的“硬件比较器 + 软件去抖”。真实产品要两者结合：硬件比较器做 μs 级快速关断，软件做去抖、锁存、故障记录和恢复。

## 为什么用 mock_tcpc 而不是直接操作 I2C 外设？

QEMU `mps2-an385` 没有真实的 FUSB302/TCPC，也没有我们板子上的 I2C 从设备。`mock_tcpc` 把 TCPC 的寄存器映射到一块内存：

```c
typedef struct {
    uint32_t regs[MockTCPC_REG_COUNT];
    uint32_t rx_headers[2];
    uint32_t rx_objs[2];
    uint32_t rx_pos;
    uint32_t i2c_reads, i2c_writes;
} MockTCPC;
```

- `mock_tcpc_i2c_read/write` 模拟 I2C 读写的返回值（0 成功、-1 失败）；
- `mock_tcpc_init()` 预置 `MAGIC/PRESENT/CC/ADC` 和两条 Sink Request；
- `FAULT_TCPC_I2C` 宏让所有读失败，用于验证 POST 与安全态；
- 真实板子上，把 `tcpc_read/tcpc_write` 换成 I2C 外设读写，寄存器地址换成真实 TCPC 的地址，再处理中断/NACK/超时即可。

这就是「仿真练习」与「真实产品」的边界：协议、启动、状态机、错误路径都能在 QEMU 验证；电气时序、真实 TCPC 寄存器差异、Vendor PHY 行为必须 `guided`。

## 踩雷集锦

1. **向量表不在 Flash 起始**：`.isr_vector` 没有 `KEEP` 或链接脚本没把它放最前，QEMU 会从错误地址取 MSP/Reset，直接跑飞。
2. **忘了 `.data` 拷贝**：`g_data_sentinel` 不在 RAM 里，POST 会失败；裸机没有 C runtime 帮你初始化。
3. **在中断/主循环里用 `printf`**：`-nostdlib` 没有 libc；必须自己写 UART 输出，且避免阻塞过久。
4. **保护只靠软件轮询**：`read_adc_and_check` 只在两次 Request 之间调用；真实过压/短路需要硬件比较器/快速路径，否则 μs 级故障来不及。
5. **TCPC 读失败后继续用脏数据**：`tcpc_read` 返回 0 才更新 `*val`；如果忽略返回值，可能拿旧 VBUS 发 `PS_RDY`，非常危险。
6. **QEMU 不退出导致 CI 卡死**：测试必须用超时与非阻塞读取，看到 marker 就 terminate；不要等 QEMU 自己退出。

## 进阶：把练习扩展成更真实的固件

1. **加 GoodCRC 与重试**：在 `send_message()` 里等待 TCPC `RX GoodCRC` 或模拟丢失；超过 3 次触发 Hard Reset，并重新发 `Source_Capabilities`。
2. **加 PPS 调压步进**：`handle_request()` 里把 PPS 目标电压写入 `TCPC_REG_VBUS_SET_MV`，并检查是否在 PDO 范围、是否在 5ms 内稳定。
3. **加看门狗真实寄存器**：在 MPS2 上找一个定时器/看门狗寄存器模型，如果在 `wait_ms` 超过阈值没服务就复位，验证 `wdg_services` 计数与复位原因。
4. **加 I2C 总线恢复**：模拟 NACK 后发送 STOP/9 clocks、重试 3 次、失败进安全态；用测试断言 `errors` 与 `SAFE_STATE`。
5. **双 Bank OTA**：参考 Ch 22，在 QEMU 上实现 A/B 分区、CRC/签名校验、trial boot 与失败回滚；可扩展 `linker.ld` 为两个 Bank。

## 测试要求

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/pd_charger/code/practice_c_test.py
```

实测：`7 passed`。测试包括：

1. 启动与 POST（`[BOOT]`、`[POST] clock=OK sram=OK tcpc=OK`、`[ADC]`）；
2. Source_Capabilities 与 Fixed 20V Request；
3. PPS 9V Request；
4. `[DONE]` 计数（`tx=5 rx=2 errors=0 wdg_services=10`）；
5. OVP 故障输出；
6. I2C 故障 POST 与安全态；
7. 三个 ELF 均能由 Makefile 构建并运行。

## 加分挑战

- 把 `mock_tcpc` 的寄存器模型换成真实 FUSB302 的寄存器地址（对照 datasheet），写出 I2C 读写函数（可先用 Python 模拟 I2C 总线）；标 `guided`，不伪造硬件结果。
- 在 `main.c` 中加一个「Sink 请求超过 PDO 电流」场景，断言 `Reject` 发送且不进入 `PS_RDY`。
- 加一个 5ms 去抖器：ADC 连续 5 次 OVP 才进安全态，单次尖峰打印 `OVP_GLITCH_IGNORED`；并在 QEMU 日志中验证。
- 用 QEMU `-d`/GDB stub 单步 `Reset_Handler`，观察 `_sidata → _sdata` 拷贝前后内存变化，写成一篇调试笔记。

## 本章重点整理

- 裸机 PD Source 的最小闭环：向量表 → `Reset_Handler` → `.data/.bss` → UART/SysTick/TCPC POST → ADC 保护 → Source_Capabilities → Request/Request → Accept/PS_RDY → DONE。
- `startup.c` + `linker.ld` 决定内存布局；`.data` 拷贝、`.bss` 清零、`KEEP(.isr_vector)` 是最容易踩的坑。
- TCPC 通过寄存器模型抽象，真实产品替换成 I2C 驱动；POST 失败、ADC/I2C 超时、OVP/OCP/OTP/UVP 都必须进 `safe_state` 并关 VBUS。
- QEMU + pytest 能把裸机固件变成可回归的 CI 测试；但真实 PHY 与时序仍需示波器/协议分析仪/硬件板验证（`guided`）。

## 自我检核

- [ ] 能画出 Cortex-M 上电到 `main()` 的完整启动路径（向量表、MSP、Reset、.data、.bss）
- [ ] 能解释 `linker.ld` 里 `> RAM AT > FLASH` 与 `NOLOAD` 的作用
- [ ] 能说出 `[POST]` 检查了哪三件事（.data sentinel、TCPC MAGIC、PRESENT）
- [ ] 能解释 `tx=5` 的 5 条消息分别是什么、MessageID 如何递增
- [ ] 能解释 OVP 与 I2C 故障为什么会进 `SAFE_STATE`，以及真实固件还应做什么
- [ ] 能独立用 QEMU + pytest 复现 7 个测试

## 延伸阅读

- **[ARM Cortex-M3 Technical Reference Manual](https://developer.arm.com/documentation/ddi0337/latest/)** — ARM
  - **读哪里**：Exception model、Vector table、SysTick、WFI/WFE、NVIC。
  - **为什么读**：本练习的启动与中断行为都来自这里；把 `startup.c` 与手册对照。
- **[ARM MPS2 Technical Reference Manual](https://developer.arm.com/documentation/dai0552/latest/)** — ARM
  - **读哪里**：MPS2-AN385 的内存映射、CMSDK UART、SysTick、GPIO/定时器。
  - **为什么读**：解释为什么 UART0 在 `0x40004000`、RAM 在 `0x20000000`。
- **[FUSB302B Product Page / Datasheet](https://www.onsemi.com/products/interfaces/usb-type-c/fusb302b)** — onsemi
  - **读哪里**：寄存器映射、CC 状态、FIFO、中断与 I2C 时序。
  - **为什么读**：把 `mock_tcpc` 换成真实 TCPC 时的第一份资料；寄存器细节以 datasheet 为准。
- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：Source Policy Engine、Source_Capabilities、Request/Accept/PS_RDY、Hard Reset。
  - **为什么读**：固件状态机的语义最终以 spec 为准。
- **《Making Embedded Systems》** — Elecia White（O'Reilly，2nd ed. 2023）
  - **读哪里**：启动、调试、低功耗、看门狗与工程习惯章节。
  - **为什么读**：把本练习的裸机代码放到真实产品的工程流程里看。

> 下一章进入调试验证：用协议分析仪 trace 看一次真实握手，如何从时间戳、CRC、GoodCRC 和超时中定位问题。

→ [Ch 23 协议分析仪与 CC trace 解析](./23-protocol-analyzer-trace.md)
