# Ch 16 — Cortex-M 启动、链接布局、看门狗与 MCU 选型

> **目标**：把 PD 充电器固件从“上电后跑 `main()`”拆成可验证的底层链路：向量表、`Reset_Handler`、`.data` 拷贝、`.bss` 清零、链接脚本的 VMA/LMA、栈/堆预算、MPU 区域、IWDG/窗口看门狗，以及为什么数据手册上的 Flash/RAM 容量不能直接当成可用预算。

> **环境**：Linux x86_64，`python3`（标准库）重跑本章仿真；`arm-none-eabi-gcc 14.2.1` 与 `qemu-system-arm 10.2.1` 跑已有裸机固件 `embedded/pd_charger/code/practice_c_firmware/build/pd_src.elf`。本章脚本 [`code/16_mcu_boot.py`](./code/16_mcu_boot.py) 的输出已在本机重跑核对；真实芯片的 MPU/看门狗寄存器须对照芯片参考手册。

## 为什么需要这个？

PD 充电器固件最怕的不是“协议状态机写错一行”，而是**底层平台在关键时刻失效**：

- 上电后 `.data` 没从 Flash 拷到 RAM，`g_data_sentinel` 变成随机值，POST 误判硬件故障；
- `.bss` 没清零，协议状态机和缓冲区带着随机内容启动，偶发进入 `AttachWait` 或发错 `Source_Capabilities`；
- 栈顶地址写错，第一次异常压栈就踩进 `.bss`，或者直接写穿 SRAM；
- 看门狗喂得太早或太晚，产品在热插拔、OTA 或日志阻塞时反复复位；
- 选型只看“PDF 写 256KB Flash”，量产后才发现 Bootloader、双 Bank OTA、校准参数和保留区把空间吃光。

这些问题在 `main()` 里看不到，却会在现场以“偶发死机、随机变量、复位循环”出现。Ch 02 讲了系统架构，本章把 MCU 平台底座钉死；Ch 17 再往上接定时器、PWM、ADC 和中断。

## 先建立直觉

先看 Flash 和 SRAM 的关系：`.data` 的**运行地址**在 SRAM，但它的**初始值副本**必须留在 Flash；`.bss` 只占 SRAM 地址，不占 Flash 文件内容。

```text
Flash (从 0x00000000 起)                  SRAM (从 0x20000000 起)
+-------------------------------+         +-------------------------------+
| .isr_vector (128B 对齐)       |         | .data  VMA=0x20000000         |
| .text / .rodata               | --copy->|   初始值来自 Flash 的 LMA     |
| _sidata: .data 的初始值副本   |         | .bss   VMA=0x20000800 (清零)  |
| .data LMA 紧随 .text 之后     |         | stack/heap 预算区             |
+-------------------------------+         | _estack = RAM 顶端            |
                                          +-------------------------------+
```

再把复位执行流画出来。注意 `main()` 不是入口，CPU 先读向量表：

```text
上电/复位
  ├─ 读 [0x00000000] -> MSP = _estack
  ├─ 读 [0x00000004] -> PC  = Reset_Handler | 1 (Thumb 位)
  └─ Reset_Handler
       ├─ 把 _sidata.._edata 拷到 _sdata.._edata      (.data: Flash -> RAM)
       ├─ 把 _sbss.._ebss 清零                       (.bss)
       ├─ SystemInit(): 时钟/Flash wait state/VTOR/FPU
       └─ main()
            ├─ 时钟/GPIO/SysTick/UART/TCPC 初始化
            ├─ POST 自检（.data sentinel、TCPC DEVICE_ID）
            └─ superloop / 状态机 / 看门狗服务
```

这张图解释了四个常见问题：`_estack` 是栈顶不是函数指针；`Reset_Handler` 必须带 Thumb 位；`.data` 有两套地址；`.bss` 在镜像里不占字节，却必须在运行时清零。

## 核心概念：从复位到 main

### 1. 向量表与启动代码

`practice_c_firmware/startup.c` 用 16 项向量表覆盖 Cortex-M3 的异常入口，完整路径是 `embedded/pd_charger/code/practice_c_firmware/startup.c`：

```c
/* 节选：embedded/pd_charger/code/practice_c_firmware/startup.c */
__attribute__((section(".isr_vector"), used, aligned(128)))
const vector_fn vectors[16] = {
    (vector_fn)&_estack, Reset_Handler, NMI_Handler, HardFault_Handler,
    Default_Handler, Default_Handler, Default_Handler, (vector_fn)0,
    (vector_fn)0, (vector_fn)0, (vector_fn)0, SVC_Handler,
    Default_Handler, (vector_fn)0, PendSV_Handler, SysTick_Handler,
};

void Reset_Handler(void) {
    uint32_t *src = &_sidata, *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;
    dst = &_sbss;
    while (dst < &_ebss) *dst++ = 0u;
    main();
    for (;;) __asm volatile("wfi");
}
```

向量表前 16 项的命名与位置：

| 索引 | 地址偏移 | 含义 | 备注 |
|---:|---:|---|---|
| 0 | `0x00` | 初始 MSP | `_estack`，不是函数 |
| 1 | `0x04` | `Reset_Handler` | 最低位为 1 表示 Thumb |
| 2–6 | `0x08–0x18` | NMI/HardFault/MemManage/BusFault/UsageFault | 异常入口 |
| 11 | `0x2C` | `SVC_Handler` | 系统调用/RTOS 可用 |
| 14–15 | `0x38–0x3C` | `PendSV_Handler`、`SysTick_Handler` | RTOS 切换与 1ms tick |
| 16+ | `0x40+` | 外设 IRQ0..N | 数量由芯片中断表决定 |

ARMv7-M 的向量表至少 **128 字节对齐**（VTOR 低 7 位保留）。`used` 防止编译器删掉没有 C 代码引用的表，`KEEP(*(.isr_vector))` 防止 `--gc-sections` 回收；两者要一起用。

### 2. 链接脚本与 VMA/LMA

完整链接脚本在 `embedded/pd_charger/code/practice_c_firmware/linker.ld`：

```ld
ENTRY(Reset_Handler)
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

三个关键字决定内存语义：

- `> FLASH`：VMA 和 LMA 都在 Flash，代码上电后原地执行；
- `> RAM AT > FLASH`：VMA 在 RAM（运行时可写），LMA 在 Flash（掉电不丢初始值）；
- `NOLOAD`：`.bss` 不写入 ELF 文件内容，只保留地址和长度，启动代码负责清零。

`LOADADDR(.data)` 把 `.data` 的 LMA 赋给 `_sidata`，`Reset_Handler` 才能从正确位置拷贝。`KEEP` 保护向量表；`*(COMMON)` 兼容旧编译器产生的未初始化公共符号。

### 3. 运行脚本核对真实输出

完整脚本：`embedded/pd_charger/code/16_mcu_boot.py`。从仓库根目录运行：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/16_mcu_boot.py
```

实测输出（节选，已与 `.scratch/pd_samples/group2.txt` 逐行比对）：

```text
== 1. Cortex-M 启动流程（对齐 startup.c）==
vector[0] _estack      = 0x20400000  (初始 MSP)
vector[1] Reset_Handler= 0x00000080  (初始 PC)
vector[15] SysTick_Handler -> 位于 .text；表大小 64B，按 128B 对齐
[Reset_Handler] _sidata=0x0000C880 (Flash) -> _sdata=0x20000000 拷 2048B
[Reset_Handler] zero .bss 0x20000800..0x20002000 (6144B)
[main] 初始化时钟/GPIO/SysTick -> POST 自检 -> superloop / 启动调度器
[linker] .text/.rodata 末尾 0x0000C880，.data LMA 紧随其后，.bss NOLOAD 不占 Flash

== 2. 链接脚本/内存布局 ==
.isr_vector   VMA=0x00000000 LMA=0x00000000 size=0x000080 (  0.1 KB)
.text+rodata  VMA=0x00000080 LMA=0x00000080 size=0x00C800 ( 50.0 KB)
.data         VMA=0x20000000 LMA=0x0000C880 size=0x000800 (  2.0 KB)
.bss          VMA=0x20000800 LMA=0x20000800 size=0x001800 (  6.0 KB)
stack  0x20002000..0x20003000 (4KB) 朝低地址增长，溢出踩 .bss
heap   0x20003000..0x20003800 (2KB)；固件尽量静态分配、少用 malloc
```

这里有两个必须在报告里说清的“模型边界”：

1. 向量表占 16×4=64B，但脚本按 128B 对齐区间建模，所以打印 `Reset_Handler=0x00000080`。实际 `practice_c_firmware` 的 ELF 中 `.isr_vector` 起始地址按 128B 对齐、表长 64B，`.text` 从 `0x40` 开始，`readelf -h` 的入口是 `0x45`。**需要记住的是 128B 对齐规则，不是某一个固定字节地址。**
2. 脚本一边把 `_estack` 设为 MPS2 4MB SRAM 顶端 `0x20400000`，一边把 4KB 栈 + 2KB 堆作为“选型预算账本”画在 `.bss` 后。产品链接脚本必须让“预算用的栈区”和真实 MSP 的起始位置一致，不能只看账本不看 map。

用已编译 ELF 对照：

```bash
arm-none-eabi-readelf -h -l -S \
  embedded/pd_charger/code/practice_c_firmware/build/pd_src.elf
```

关键行：`.isr_vector` 地址 `0x00000000`、大小 `0x40`、对齐 128；`.text` 地址 `0x40`；入口 `0x45`；`.data` 的 VMA `0x20000000`、LMA `0x0000104c`；`.bss` 是 `NOBITS`。

### 4. 为什么 PDF 上的 256KB Flash 不等于你能全用

数据手册的 `256KB` 是**名义 Flash 容量**，不是应用可用空间。典型 256KB 方案要扣掉：

| 用途 | 示例占用 | 说明 |
|---|---:|---|
| Bootloader | 24KB | 上电校验、升级、回滚、通信 |
| OTA 元数据/双 Bank 头 | 8KB | 版本、CRC、trial 计数、bank 状态 |
| 校准/产测参数 | 16KB | ADC 零点、增益、VBUS 校准、序列号 |
| 保留/选项字节/厂商库 | 8KB | 芯片配置、错误日志、保留增长 |
| 应用名义可用 | 200KB | 256KB 扣除前四项后的上限 |
| 其中 20% 增长余量 | 40KB | 建议规划应用 ≤160KB，给协议栈/quirk/日志留余量 |

如果做双 Bank OTA，Flash 被分成两块 bank，应用镜像往往还要再受单 bank 大小限制：256KB 不是“能放 256KB 的 app”，而是“Bootloader + 两份镜像 + 元数据 + 校准”共同分。上表 200KB 名义应用空间里再留 20% 余量，规划镜像应控制在约 160KB；营销页上的 Flash 数字只能做初筛，最终必须按产品功能做**预算表**，并用链接器 map 文件核对。

### 5. MCU 选型预算（Flash/RAM 预算）

脚本把静态段和运行时栈/堆一起算进 RAM：

```text
Flash = .isr_vector 0.1KB + .text/.rodata 50.0KB + .data 2.0KB = 52.1KB
RAM   = .data 2.0KB + .bss 6.0KB + stack 4.0KB + heap 2.0KB = 14.0KB
```

实测选型表：

```text
MCU           Flash   RAM  Core  MHz     Flash余量    RAM余量  结论
STM32G071K8     64K   36K   M0+   64      11.9K    22.0K  能放但余量<20%
STM32G431CB    128K   32K   M4F  170      75.9K    18.0K  满足(余量>=20%)
STM32F103C8     64K   20K    M3   72      11.9K     6.0K  能放但余量<20%
STM32L072CZ    192K   20K   M0+   32     139.9K     6.0K  满足(余量>=20%)
GD32E230C8      64K    8K   M23   72      11.9K    -6.0K  不满足
```

逐行解释：

- **STM32G071K8（64K/36K）**：能放下，但 Flash 只剩 11.9KB（<20% 的 12.8KB），OTA/协议升级风险高。
- **STM32G431CB（128K/32K）**：Flash 余量 75.9KB、RAM 余量 18.0KB，两个都 ≥20%，满足；M4F 170MHz 也适合高分辨率 PWM/ADC 和快控制环。
- **STM32F103C8（64K/20K）**：64K Flash 和 20K RAM 都能放，但余量都不足 20%，且没有 FPU，长期维护困难。
- **STM32L072CZ（192K/20K）**：容量满足，但 32MHz M0+ 对 300kHz PWM + 快速保护环是否够用要另算；容量合格不代表实时性合格。
- **GD32E230C8（64K/8K）**：RAM 需求 14.0KB，剩 `-6.0KB`，直接不满足；8K RAM 适合极小协议板，不适合带缓冲/日志/双栈的 PD 固件。

选型不只是“容量比大小”，还要看：Flash 双 Bank、RAM 是否有保留区、ADC/PWM/比较器数量、UART/I2C 实例、看门狗时钟源、封装引脚、供货和认证。`STM32G431CB` 这类 128K/32K 的 M4F 是本章的“有余量”示例，不是唯一答案。

## 底层机制：栈、MPU 与看门狗

### 1. 栈/堆与溢出边界

Cortex-M 的 MSP 从 `_estack` 向低地址增长，满递减栈。异常进入时硬件自动压 8 个字（32B）；如果 FPU 活跃，还会压 26 个字（104B）。因此栈预算不能只算 `main()` 的局部变量：

```text
高地址  _estack
          │  ├─ 调用链局部变量
          │  ├─ 每层异常帧 32B / 104B
          │  ├─ ISR 局部变量与 callee-saved
          ▼  └─ 栈向下增长，越界先踩 heap/.bss
低地址  .bss 末尾 (_ebss)  <-- 必须低于 stack_base
```

脚本中的预算示例：`.data` 2KB + `.bss` 6KB + stack 4KB + heap 2KB = **14.0KB RAM**。`heap` 放 `0x20003000..0x20003800`。PD 充电器固件通常**静态分配优先**：缓冲区、状态机、日志环形队列都能在编译期确定；`malloc` 只用于产测或非关键路径，并且要明确失败策略。

`practice_c_firmware/main.c` 用 `.data sentinel` 验证启动拷贝：`static volatile uint32_t g_data_sentinel = 0x50445352u;`（ASCII `"PDSR"`）。POST 若读不到这个值，会进入 `TCPC_I2C_TIMEOUT` 安全态或直接报错；这比“变量随机但没人发现”可靠。

### 2. MPU 区域与 RASR 位域

Cortex-M 的 MPU 用区域编号 0..N，**低优先级编号先匹配**（编号小的优先）。`16_mcu_boot.py` 的 `mpu_rasr()` 直接按 ARMv7-M RASR 位域拼值：

| 位 | 字段 | 本章取值/含义 |
|---:|---|---|
| 28 | XN | 1=禁止取指；SRAM/外设/栈护区为 1 |
| 26:24 | AP | `0b110`=RO 特权/用户；`0b011`=RW；`0b000`=无访问 |
| 21:19 | TEX | 0（配合 C/B 形成普通内存/Device 属性） |
| 18:16 | S/C/B | `1/1/1` 或 `1/1/0`，决定可缓存/可缓冲属性 |
| 5:1 | SIZE | `log2(size)-1`，例如 256B -> 7，32KB -> 14 |
| 0 | ENABLE | 1=使能该区域 |

实测输出：

```text
== 3. MPU 区域（Cortex-M，低优先级编号先匹配）==
Flash 代码 base=0x00000000 size=0x00040000 RASR=0x06070023 align_ok=True  RO+X，禁止写
SRAM 数据  base=0x20000000 size=0x00008000 RASR=0x1307001D align_ok=True  RW+XN，禁止执行
外设       base=0x40000000 size=0x10000000 RASR=0x13070037 align_ok=True  Device 内存，XN
栈保护      base=0x20007F00 size=0x00000100 RASR=0x1007000F align_ok=True  guard，无访问权限 -> MemManage
```

四个区域的设计意图：

- **Flash 代码**：RO+X，禁止写；防止野指针改代码/常量。
- **SRAM 数据**：RW+XN，禁止执行；阻止数据区里的 shellcode 跑起来。
- **外设**：`0x40000000` 起的 256MB，Device 内存 + XN；防止把外设地址当普通可缓存内存使用。
- **栈保护**：`0x20007F00` 起的 256B guard，无访问权限；栈向下增长碰到它就触发 MemManage，而不是悄悄踩坏 `.bss`。

MPU 的 base 和 size 必须对齐：size 是 2 的幂，base 至少按 size 对齐，否则区域行为不可预测或配置寄存器直接拒绝。`RASR` 里的 SIZE 字段不是字节数，而是 `log2(size)-1`。若开启 `PRIVDEFENA`，未命中区域按默认背景映射走；不要让“未配置”变成“默认可写”。

### 3. IWDG 与窗口看门狗

独立看门狗（IWDG）通常由内部 LSI 驱动，超时近似：

```text
timeout = (reload + 1) * prescaler / f_LSI
reload  = f_LSI * timeout_ms / 1000 / prescaler - 1
```

脚本用 `LSI=32000Hz`、`prescaler=32`，实测：

```text
IWDG LSI=32000Hz /32 timeout=100ms -> reload=99
IWDG LSI=32000Hz /32 timeout=200ms -> reload=199
IWDG LSI=32000Hz /32 timeout=1000ms -> reload=999
```

关键不是 `99/199/999` 这三个数，而是**LSI 的容差**。章节模型按 `32kHz ±40%`，最坏 23kHz，名义 200ms 会缩到约 `200×23/32=144ms`。所以喂狗周期必须小于最坏超时的 50%，并留出 ISR 阻塞、Flash 擦写和日志时间；不要把 200ms 当精确值。

窗口看门狗（WWDG）多一个“不能太早”的约束。脚本实测：

```text
窗口看门狗：timeout=200ms，window=50ms，合法区间 (50, 200)
  [正常] t= 60ms -> OK
  [正常] t=120ms -> OK
  [过早] t= 20ms -> RESET 窗口内过早喂狗
  [正常] t=180ms -> OK
  [过晚] t=220ms -> RESET 超时未喂
```

为什么要有窗口狗：如果某个失控循环以极快速度反复调用 `feed()`，普通 IWDG 永远不超时；WWDG 把“喂太快”也判成故障，能抓住“任务没按节奏运行但还在乱刷狗”的软件跑飞。代价是喂狗时序必须严格对齐，低功耗休眠、启动自检、OTA 擦写都要专门设计窗口。

## 进一步用法：正常路径与失败边界

### 正常路径

1. 上电：硬件从向量表取 MSP/PC；
2. `Reset_Handler` 拷 `.data`、清 `.bss`；
3. `SystemInit()` 配置 HSE/PLL、Flash wait state、VTOR、FPU；
4. `main()` 初始化 UART、SysTick、模拟 TCPC、POST 自检；
5. 进入 superloop/状态机，在受监控任务里按节奏喂狗；
6. 发生故障时关 VBUS、记录 fault code、进入安全态，等待复位或明确恢复条件。

用 QEMU 跑已有裸机固件的实测输出（`timeout 5s` 会在固件进入 `wfi` 后终止进程）：

```bash
timeout 5s qemu-system-arm -M mps2-an385 -nographic \
  -kernel embedded/pd_charger/code/practice_c_firmware/build/pd_src.elf
```

```text
[BOOT] pd-src mps2-an385 reset ok
[POST] clock=OK sram=OK tcpc=OK mock=0x20000004
...
contract=pps5 vbus=9000mV ibus=3000mA
```

`mock=0x20000004` 与链接 map 中 `.bss` 里 `g_tcpc` 的地址对应；`.data` 里的 `g_data_sentinel` 与 `.bss` 清零都参与了 POST。QEMU 能证明启动/链接/MMIO mock 路径，但**不能替代真实芯片的时钟、Flash wait state、看门狗和电源时序验证**。

### 失败/边界路径

- **`.data` 没拷贝**：`g_data_sentinel != 0x50445352`，POST 失败；不要用“全局变量好像有值”判断启动正确。
- **`.bss` 没清零**：`g_tcpc`、状态机计数器残留随机值，可能出现“第一次上电正常、复位后偶发异常”。
- **栈溢出**：栈向下写到 `.bss` 或 heap；启用 MPU guard 后应触发 MemManage，再从 fault 寄存器定位。
- **看门狗过早/过晚**：WWDG 早喂会复位；IWDG 晚喂或 LSI 偏快会复位；产品要记录复位原因（IWDG/WWDG/HardFault/掉电）。
- **Flash 预算边界**：单应用镜像 52.1KB 能放进 64KB，但 OTA 元数据、校准、Bootloader 一加就超；所以“能编译”不是“能量产”。

## 对比与取舍表

| 方案 | 优点 | 代价/边界 |
|---|---|---|
| 单 Bank 小 Flash（64KB） | BOM 低、启动简单 | 没有回滚空间；升级失败可能变砖 |
| 双 Bank 128KB+ | 支持 A/B OTA、试运行、回滚 | 每个 bank 容量减半，链接脚本/启动选择更复杂 |
| 静态分配 + 固定栈 | 可预测、无碎片、容易做 MPU 保护 | 会浪费一点空间；要提前估算最坏栈 |
| `malloc` 动态堆 | 灵活、适合产测/非关键功能 | 碎片、失败路径、并发和生命周期难控 |
| MPU 开启 | 隔离代码/数据/外设，抓野指针 | 要多维护区域表，错误配置会立刻 fault |
| IWDG 独立看门狗 | 即使主时钟坏了也能复位 | LSI 容差大，超时不是精确值 |
| WWDG 窗口看门狗 | 抓“喂太快”的跑飞 | 窗口过窄会误复位，低功耗/OTA 要重新设计 |
| 只看 PDF 容量选型 | 快 | 忽略 Bootloader/OTA/校准/余量，量产返工 |

## 踩雷集锦

1. **错误直觉**：“数据手册写 256KB Flash，我就能放 256KB 应用。”  
   **正确认识**：要扣 Bootloader、双 Bank、OTA 元数据、校准、保留区和增长余量；最终以链接器 map 和实际分区表为准。
2. **错误直觉**：“`.bss` 在上电时自然是 0，不用清。”  
   **正确认识**：`.bss` 只是 NOLOAD 地址区间，RAM 上电内容不确定；`Reset_Handler` 必须显式清零，否则状态机/缓冲区带脏值。
3. **错误直觉**：“`_estack` 就是 `.bss` 结束地址，越界也没事。”  
   **正确认识**：`_estack` 是栈初始栈顶，栈向下增长；`.bss` 结束地址必须低于栈区，栈溢出会踩变量或触发 MPU fault。
4. **错误直觉**：“IWDG 设 200ms，就是精确 200ms。”  
   **正确认识**：IWDG 常由 LSI 驱动，容差可能到 ±40%；最坏情况会明显缩短，喂狗周期要按最坏超时留一半余量。
5. **错误直觉**：“看门狗放在任意任务里，能喂就行。”  
   **正确认识**：如果高优先级任务饿死整个系统，低优先级喂狗任务也跑不了；应把喂狗绑定到受监控任务的心跳/健康检查，并记录复位原因。
6. **错误直觉**：“MPU 区域随便写个 base/size，硬件会帮我取整。”  
   **正确认识**：MPU 要求 2 的幂大小且 base 对齐；SIZE 字段是 `log2(size)-1`。配置错可能拒绝或保护不到预期区域。

## 进阶：再往深一层

- **VTOR 与 Bootloader 跳转**：Bootloader 校验 App 后，关中断、设置 `SCB->VTOR = APP_VECTOR_ADDR`、把 MSP 设为 App 向量表第 0 项，再跳到第 1 项（bit0=1）。不要用普通函数调用，否则返回栈和异常表都错。
- **`.noinit` 与热复位保留**：复位原因、故障码、最后一条日志可放 `.noinit`，但必须加 magic/CRC；冷启动 RAM 随机，不能直接信。
- **Map 文件审计**：`arm-none-eabi-size` 看 text/data/bss；`-Wl,-Map=app.map` 看每个对象文件占段；`--gc-sections` 后检查向量表、初始化数组和中断向量是否被误删。
- **RAM 函数**：Flash 擦写/OTP 写入函数放 RAM 执行，避免在 Flash 忙时取指失败；用 `.ramfunc` 节 + 启动拷贝。
- **独立看门狗与低功耗**：STOP/STANDBY 前后要处理 IWDG 继续计数的问题；唤醒后先补喂，再恢复任务心跳。
- **真实芯片差异**：Cortex-M0/M0+ 没有 MPU/优先级分组，M3/M4/M7 的 MPU 区域数、Flash 等待周期和看门狗时钟源不同；换芯片必须重查参考手册。

## 动手练习

1. 修改 `practice_c_firmware/startup.c`，把 `.data` 拷贝那行注释掉，重新编译并在 QEMU 运行；观察 POST 的 `g_data_sentinel` 检查为什么失败。恢复后确认输出正常。
2. 在链接脚本中把 `.bss` 大小临时增加 8KB，重新看 map 和 `_ebss`；解释为什么 `.bss` 变大不一定让 ELF 文件变大，但一定会吃掉 RAM。
3. 用 `16_mcu_boot.py` 的 `mcu_selection()` 把 RAM 需求从 14.0KB 改成 18.0KB，重新评估五颗 MCU；说明哪一颗从“满足”变成“不满足”。
4. 给 MPU 增加一个 64B 的只读配置区，写出正确的 base/size/RASR，并用 `_Static_assert` 或脚本断言检查对齐。
5. 设计一个 256KB Flash 分区表：Bootloader、双 Bank App、校准、OTA 元数据、保留区，要求每个 Bank 至少留 20% 增长空间；写出结论并说明为什么单 Bank 方案更容易做。

<details>
<summary>参考思路（先自己做再看）</summary>

1. `.data` 不拷贝时，`g_data_sentinel` 读到 RAM 残留值，POST 的 sentinel 检查失败；这证明启动代码不是“形式主义”。
2. `.bss` 是 NOLOAD，ELF 的 FileSiz 不增加；RAM 的 MemSiz 增加，`.bss` 末尾与栈/堆预算随之冲突。
3. RAM 18KB 时，STM32G431CB 余量 14KB（≥6.4KB）仍满足；GD32E230C8 更负；STM32G071K8 余量 18KB 仍满足 RAM 余量，但 Flash 仍不足 20%。
4. 64B 的 SIZE=`log2(64)-1=5`；base 需 64B 对齐；AP 设 RO 或 RW 按用途，XN=1 若不需要执行。
5. 例如 256KB：Bootloader 24KB + 双 Bank 各 100KB + 校准 8KB + OTA 元数据 8KB + 保留 16KB；每个 Bank 可用 100KB，若 app 52.1KB 则余量 47.9KB（约 48%）。单 Bank 虽然可用更大，但无回滚。

</details>

## 本章重点整理

- Cortex-M 复位先读向量表：`[0]` 是 MSP=`_estack`，`[1]` 是 `Reset_Handler | 1`；向量表至少 128B 对齐，并用 `KEEP`/`used` 防回收。
- `Reset_Handler` 的核心三步：`.data` 从 Flash LMA 拷到 RAM VMA、`.bss` 清零、调用 `main()`；`main()` 不应返回。
- 链接脚本要同时表达 VMA/LMA：`.data > RAM AT > FLASH`、`_sidata = LOADADDR(.data)`、`.bss (NOLOAD)`；用 `readelf -S/-l` 和 map 核对。
- 栈从 `_estack` 向下长，异常帧 32B（FPU 104B）；栈溢出会踩 `.bss`/heap，MPU guard 可把它变成 MemManage。
- MPU 的 RASR 关键字段：XN(28)、AP(26:24)、TEX(21:19)、S/C/B(18:16)、SIZE(5:1)、ENABLE(0)；低编号区域先匹配，base/size 必须对齐。
- IWDG 超时由 LSI 和预分频决定，LSI 容差会让名义 200ms 缩到约 144ms；喂狗周期要小于最坏超时的一半。
- WWDG 合法窗口 `(window, timeout)`，过早/过晚都复位；它抓“喂太快”，IWDG 抓“没喂/太慢”。
- 选型不能只看容量：Flash 52.1KB/RAM 14.0KB 是本章基线；STM32G431CB（128K/32K）满足 ≥20% 余量，GD32E230C8（8K RAM）直接不满足。
- PDF 上的 256KB Flash 要扣 Bootloader、双 Bank OTA、校准、元数据、保留区和增长余量；真正可用空间以分区表和 map 为准。

## 自我检核

- [ ] 能画出 Cortex-M 从复位到 `main()` 的完整执行流，并标出向量表第 0/1 项。
- [ ] 能解释 `.data` 的 VMA/LMA 分别在哪里，为什么需要 `_sidata = LOADADDR(.data)`。
- [ ] 能解释 `.bss` 为什么用 `NOLOAD`，以及不清零会在 PD 固件里造成什么现象。
- [ ] 能说出栈向哪个方向增长、异常帧大小，以及 MPU guard 的作用。
- [ ] 能根据 `timeout、prescaler、LSI` 算 IWDG reload，并解释 LSI ±40% 的影响。
- [ ] 能区分 IWDG 与 WWDG，说明为什么“喂太快”也需要被检测。
- [ ] 能用 Flash/RAM 预算表解释为什么 STM32G431CB 满足、GD32E230C8 不满足。
- [ ] 能解释 256KB Flash 为什么不能全部给应用镜像，并举出至少三类扣除项。

## 延伸阅读

1. **ARM Cortex-M3 Technical Reference Manual（DDI 0337）** — <https://developer.arm.com/documentation/ddi0337/latest/>
   - **读哪里**：Exception Model、Vector Table、NVIC、MPU 与 SysTick 章节。
   - **学什么/关联**：核对向量表布局、异常压栈、MPU RASR 位域和优先级规则；本章的启动与 MPU 模型都能在这里找到硬件依据。
2. **ARM MPS2 Technical Reference Manual（DAI 0550）** — <https://developer.arm.com/documentation/dai0550/latest/>
   - **读哪里**：Memory Map、Cortex-M3 子系统、CMSDK UART/SysTick。
   - **学什么/关联**：解释 `0x00000000`/`0x20000000` 内存窗口和 QEMU `mps2-an385` 的地址；对照 `practice_c_firmware/linker.ld`。
3. **QEMU MPS2 Documentation** — <https://www.qemu.org/docs/master/system/arm/mps2.html>
   - **读哪里**：`mps2-an385` 的机器定义、加载方式与外设范围。
   - **学什么/关联**：知道 QEMU 能验证什么、不能替代什么；本章 QEMU 启动输出只证明 Cortex-M 代码与 mock 路径，不证明真实电源/CC 模拟前端。
4. **STMicroelectronics STM32G4 Series 官方页** — <https://www.st.com/en/microcontrollers-microprocessors/stm32g4-series.html>
   - **读哪里**：产品选型表、Flash/RAM 配置、参考手册与数据手册入口。
   - **学什么/关联**：把本章的 STM32G431CB（128K/32K、M4F、170MHz）与真实 SKU 对齐；进一步查 RM0440 的 Flash/时钟/看门狗章节。
5. **《The Definitive Guide to ARM Cortex-M3 and Cortex-M4 Processors》（Joseph Yiu，第 3 版，2013）**
   - **读哪里**：启动流程、向量表、MPU、异常与低功耗章节。
   - **学什么/关联**：把本章的 `Reset_Handler`、栈/异常帧、MPU guard 和看门狗设计串成工程实践；书中部分外设示例较旧，但内核机制仍适用。

下一章把 MCU 的基础时钟和外设接起来：SysTick 如何产生 1kHz、PWM 分辨率为什么不够 PPS 20mV、ADC 采样如何配合 DMA 与环形缓冲。

→ [Ch 17 外设时序：SysTick、PWM、ADC、DMA 与中断](./17-peripherals-timer-adc-i2c.md)
