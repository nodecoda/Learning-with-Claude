# Ch 11 — 启动代码与链接脚本

> **目标**：搞清楚 Cortex-M 从复位到 `main()` 的每一步：reset vector、向量表、`.data` 拷贝、`.bss` 清零、栈指针初始化、链接脚本的 `MEMORY/SECTIONS` 与 VMA/LMA、clock/PLL 初始化、scatter loading；能自己写出可编译的 startup C 与链接脚本，并用 `readelf` 验证 section 布局。

> **环境**：Linux x86_64，`gcc 15.2.0`、`clang 21.1.8`（`armv7m-none-eabi` + `ld.lld`）、`arm-none-eabi-gcc 14.2.1`、`qemu-system-arm 10.2.1`、`readelf 2.46`。clang+lld 与 arm-none-eabi-gcc 两种链接均实测；QEMU 用 `netduinoplus2`（Cortex-M4）实测启动；`gdb-multiarch` 未安装，GDB 断点流程标 **guided**。

## 为什么需要这个？

工程里的 `startup_stm32f4xx.s`、`STM32F407VGTx_FLASH.ld` 常是芯片厂模板，能跑就不敢动；一旦换芯片、加 bootloader、把关键函数放进 TCM/RAM，或者出现“未初始化全局变量偶尔是随机值”，问题就落在启动代码和链接脚本上。Linux 内核开发者熟悉 `vmlinux.lds.S` 与 `copy_bootdata`，但 Cortex-M 没有 bootloader（或只有很薄一层），`Reset_Handler` 要自己完成：

1. 硬件从向量表第 0 项装载 MSP，从第 1 项装载 PC；
2. 把有初值的全局变量从 Flash（LMA）拷到 SRAM（VMA）；
3. 把未初始化全局变量所在的 `.bss` 清零；
4. 初始化芯片（FPU、VTOR、PLL、flash wait state）；
5. 进入 `main()`，永不返回。

任何一步错，现象都可能很隐蔽：变量随机、向量表没对齐、`--gc-sections` 把 Reset_Handler 删了、栈顶不是 8 字节对齐导致第一次压栈就 HardFault。

## 先建立直觉

链接后的布局：Flash 同时放“运行时代码”和“.data 初始值副本”，SRAM 放运行期变量、堆和栈：

```
Flash (0x08000000)                       SRAM (0x20000000)
+-----------------------------+          +------------------------------+
| .isr_vector (128B aligned)  |          | .data (VMA, 可写)            |
| .text/.rodata/.ARM.exidx    | --copy-> | .bss  (VMA, 启动清零)        |
| _sidata: .data 的 LMA 副本  |          | heap -> ... / stack <- SP    |
+-----------------------------+          +------------------------------+
                                         _estack = 0x20020000 (RAM 顶)
```

启动后的执行流：

```
Reset 释放 → 硬件读 [0x0] 得 MSP=_estack，读 [0x4] 得 PC=Reset_Handler|1
Reset_Handler
  ├─ _sidata.._edata 拷到 _sdata.._edata     (.data: FLASH -> RAM)
  ├─ _sbss.._ebss 写 0                        (.bss: 清零)
  ├─ SystemInit(): FPU/CPACR、VTOR、PLL、flash wait state
  └─ main() → for(;;) wfi                    ← main 不应返回
```

核心概念是 **VMA（运行地址）** 与 **LMA（加载地址）**：`.data` 的 VMA 在 SRAM（要读写），LMA 在 Flash（掉电不丢）；启动代码按 `_sidata` 从 Flash 读到 `_sdata`。

## 核心概念：向量表、链接脚本与启动代码

### 向量表
向量表是函数指针数组，第 0 项特殊：

```
0x00  initial MSP (栈顶地址，不是函数指针)     0x04  Reset_Handler (Thumb, bit0=1)
0x08  NMI_Handler                              0x0C  HardFault_Handler
0x10–0x18  MemManage / BusFault / UsageFault   0x1C–0x28  reserved
0x2C–0x3C  SVC / DebugMon / reserved / PendSV / SysTick
0x40+  IRQ0, IRQ1, ... (长度由芯片中断数决定)
```

ARMv7-M 的 `VTOR` 低 7 位保留，所以向量表至少 **128 字节对齐**；链接脚本与 C 属性都用 `ALIGN(128)` / `aligned(128)` 双保险。启动后可通过写 `SCB->VTOR` 把向量表搬到 SRAM（bootloader 跳 App 时常用）。

### 链接脚本的 `MEMORY` 与 `SECTIONS`
- `MEMORY`：声明 Flash/RAM 的 `ORIGIN`/`LENGTH`，后续可用表达式引用。
- `> FLASH`：输出节放 Flash；`> RAM AT > FLASH`：VMA 在 RAM、LMA 在 Flash。
- `KEEP(*(.isr_vector))`：开 `--gc-sections` 也保留；向量表没有 C 代码引用，很容易被回收。
- `NOLOAD`：`.bss` 不写文件内容，只占内存地址；`Program Header` 中 `FileSiz=0`、`MemSiz>0`。
- `LOADADDR(.data)`：取得 `.data` 的 LMA，赋给 `_sidata`。

### 链接脚本（完整，`code/11_cortex_m.ld`）
```ld
ENTRY(Reset_Handler)
MEMORY
{
    FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 512K
    RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
}
_estack = ORIGIN(RAM) + LENGTH(RAM);   /* 栈从 RAM 顶端向下增长 */
SECTIONS
{
    .isr_vector : { . = ALIGN(128); KEEP(*(.isr_vector)) . = ALIGN(4); } > FLASH
    .ARM.exidx  : { *(.ARM.exidx*) *(.ARM.extab*) } > FLASH
    .text       : { . = ALIGN(4); *(.text) *(.text*) *(.rodata) *(.rodata*) . = ALIGN(4); } > FLASH
    .data       : { . = ALIGN(4); _sdata = .; *(.data) *(.data*) . = ALIGN(4); _edata = .; } > RAM AT > FLASH
    _sidata = LOADADDR(.data);
    .bss (NOLOAD) : {
        . = ALIGN(4); _sbss = .; *(.bss) *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .;
    } > RAM
    . = ALIGN(4); end = .;
}
```

`ENTRY(Reset_Handler)` 让 ELF 的入口点为 Reset_Handler；调试器/仿真器靠这个字段找入口，实际硬件复位仍走向量表第 1 项。

### Startup C 代码（核心，`code/11_startup.c`）
完整文件还包含 weak alias（未实现的 ISR 落到 `Default_Handler`）与 16 项向量表；核心如下：

```c
#include <stdint.h>
extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;
void Reset_Handler(void); void Default_Handler(void);
void SystemInit(void);    void main(void);
void NMI_Handler(void)       __attribute__((weak, alias("Default_Handler")));
void HardFault_Handler(void) __attribute__((weak, alias("Default_Handler")));
/* ... 其余系统异常同理 ... */
typedef void (*vector_fn)(void);
__attribute__((section(".isr_vector"), used, aligned(128)))
const vector_fn g_pfnVectors[16] = {
    (vector_fn)&_estack,               /* 0x00 初始 MSP */
    Reset_Handler,                     /* 0x04 Reset   */
    NMI_Handler, HardFault_Handler,    /* ... 其余 13 项 ... */
};
void Reset_Handler(void) {
    uint32_t *src = &_sidata;
    uint32_t *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;   /* .data: FLASH -> RAM */
    dst = &_sbss;
    while (dst < &_ebss) *dst++ = 0;         /* .bss: 清零 */
    SystemInit();                            /* FPU/VTOR/PLL */
    main();
    for (;;) { __asm volatile ("wfi"); }
}
__attribute__((weak)) void SystemInit(void) { }
void Default_Handler(void) { for (;;) { __asm volatile ("wfi"); } }
```

设计点：

- **weak + alias**：未实现的异常自动指向 `Default_Handler`；工程里定义同名强符号就覆盖（如 `void HardFault_Handler(void) {...}`）。
- **`used` + `.isr_vector`**：防止编译器按“无人引用”优化掉，同时让链接脚本按名字收集。
- **`aligned(128)`**：满足 VTOR 对齐；栈顶 `_estack=0x20020000` 天然 8 字节对齐。
- **`SystemInit()` 放在拷贝之后**：若它访问有初值的全局变量，`.data` 已就绪；有些厂商放在拷贝前且不依赖初值，要读代码确认。

## 编译与验证

### 用 clang+lld 实际链接（本机实测）
```bash
clang --target=armv7m-none-eabi -mcpu=cortex-m4 -mthumb -O2 \
  -ffreestanding -nostdlib -fno-asynchronous-unwind-tables -fno-unwind-tables \
  -fuse-ld=lld -Wl,-T,embedded/mmwave_radar/code/11_cortex_m.ld \
  -Wl,-Map=/tmp/11_boot.map \
  embedded/mmwave_radar/code/11_startup.c -o /tmp/11_boot.elf
```

实际 `readelf -S` / `-l` 输出（节选）：

```text
[ 1] .isr_vector PROGBITS  08000000 010000 000040 00 A  0 0 128
[ 2] .ARM.exidx  ARM_EXIDX 08000040 010040 000028 00 AL 3 0 4
[ 3] .text       PROGBITS  08000068 010068 0000d0 00 AX 0 0 4
[ 4] .data       PROGBITS  20000000 020000 000004 00 WA 0 0 4
[ 5] .bss        NOBITS    20000004 020004 000008 00 WA 0 0 4
LOAD 0x020000 0x20000000 0x08000138 0x00004 0x00004 RW 0x10000
LOAD 0x020004 0x20000004 0x20000004 0x00000 0x00008 RW 0x10000
```

两个关键证据：

1. `.data` 的 `VirtAddr=0x20000000`、`PhysAddr=0x08000138`，文件大小 4 字节；这 4 字节就是 LMA，符号 `_sidata=0x08000138`。
2. `.bss` 的 `FileSiz=0`、`MemSiz=8`：不占 Flash，只占 RAM，启动时必须清零。

向量表与 `.data` 内容：

```text
Hex dump of section '.isr_vector':
  0x08000000 00000220 6d000008 69000008 69000008
Hex dump of section '.data':
  0x20000000 78563412
0800006d Reset_Handler    20000000 g_initialized (4 B)
20000004 g_zeroed          20020000 _estack
08000138 _sidata           08000000 g_pfnVectors
```

- `00000220` 小端是 `0x20020000`（`_estack`）；`6d000008` 是 `0x0800006d`，最低位 1 是 Thumb 标志，实际指令在 `0x0800006c`。
- `.data` 的 `78563412` 是 `0x12345678` 的小端字节；`_sdata=0x20000000`、`_edata=0x20000004`，循环拷贝 1 个字。

### `arm-none-eabi-gcc`（本机实测）
```bash
arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -ffreestanding -nostdlib \
  -T embedded/mmwave_radar/code/11_cortex_m.ld \
  embedded/mmwave_radar/code/11_startup.c -o /tmp/11_boot.elf
arm-none-eabi-size /tmp/11_boot.elf && arm-none-eabi-objdump -h /tmp/11_boot.elf
```

实测：`text=192 data=4 bss=8`；`.isr_vector` `0x08000000`、`.text` `0x08000040`、`.data` VMA `0x20000000`/LMA `0x080000c0`、`.bss` VMA `0x20000004`。GCC 14 未生成 `.ARM.exidx`，布局语义与 clang+lld 一致。

### QEMU 实测启动（`netduinoplus2`）
```bash
qemu-system-arm -M netduinoplus2 -kernel /tmp/11_boot.elf \
  -display none -serial none -monitor stdio
# (qemu) xp /4wx 0x20000000
# (qemu) info registers
```

实测内存 `0x20000000: 0x12345678 0x00000000 0x12345678 0x00000000`：依次是 `g_initialized`、`g_zeroed`、`main` 算出的 `g_result`。`R15=0x080000b6` 正停在 `main` 的 `wfi` 循环，`R13=0x2001fff8`。`netduinoplus2` 是 STM32F405（Flash `0x08000000`/SRAM `0x20000000`）；不要用 `mps2-an385`，其 Flash 在 `0x00000000`，实测 Lockup。若要用 GDB 在 `main` 下断点，装 `gdb-multiarch` 后加 `-S -gdb tcp::1234`（本机未装，guided）。

## Host 可验证的 section 布局实验

`code/11_sections_host.c` 在 host 上定义四类数据：

```c
const unsigned int ro_table[4] = {10, 20, 30, 40};        /* .rodata */
unsigned int initialized = 0x12345678u;                    /* .data   */
unsigned int zeroed;                                       /* .bss    */
__attribute__((section(".custom_note"), used))
const char note[] = "radar-ch11";                          /* 自定义节 */
__attribute__((noinline)) unsigned int add_one(unsigned int x) { return x + 1; }
int main(void) {
    printf("initialized=0x%x zeroed=%u note=%s add_one=%u ro=%u\n",
           initialized, zeroed, note, add_one(41), ro_table[2]);
}
```

编译并观察（实测）：

```bash
gcc -std=c11 -O2 -no-pie -Wall -Wextra -o /tmp/11_sections_host embedded/mmwave_radar/code/11_sections_host.c
/tmp/11_sections_host
readelf -S /tmp/11_sections_host | grep -E "Name|\.text|\.rodata|\.custom_note|\.data|\.bss"
readelf -x .data /tmp/11_sections_host
```

```text
initialized=0x12345678 zeroed=0 note=radar-ch11 add_one=42 ro=30
  [13] .text         PROGBITS  0000000000401050 00001050
  [15] .rodata       PROGBITS  0000000000402000 00002000
  [16] .custom_note  PROGBITS  0000000000402050 00002050
  [26] .data         PROGBITS  0000000000404008 00003008
  [27] .bss          NOBITS    000000000040401c 0000301c
Hex dump of section '.data':
  0x00404018 78563412
```

- `.rodata` 只读、可映射到 Flash；`.data` 可写，初始内容仍在文件里；`.bss` 是 `NOBITS`，文件不占空间，由加载器清零。
- `initialized` 在 `0x404018`，对应 `.data` dump 的 `78563412`；`zeroed` 在 `.bss`（`0x404020`）。
- host 的 ELF loader 替我们做了拷贝/清零；Cortex-M 裸机没有 loader，所以 `Reset_Handler` 必须自己重复这两步。

## 底层机制：它是怎么运作的？
启动代码执行前，芯片还需要把时钟树与分散加载配置正确：
### 时钟/PLL 初始化顺序
芯片上电通常跑内部 RC（HSI），频率低、精度差；雷达采集与接口需要稳定时钟。以 STM32F4 为例（参数来自 RM0090，**未在硬件实测**）：

1. 打开外部晶振 HSE，等 `HSERDY`；
2. 设置 flash wait state（168 MHz 典型 5 WS，具体看供电电压与 RM）；
3. 配置 PLL：`f_VCO = f_in / M × N`，`f_SYSCLK = f_VCO / P`，`f_USB = f_VCO / Q`；
4. 切换 SYSCLK 到 PLL，更新 `SystemCoreClock`；
5. 配 AHB/APB 分频，再初始化外设；
6. 若用 FPU，写 `SCB->CPACR` 使能 CP10/CP11；若搬移向量表，写 `SCB->VTOR`。

8 MHz HSE、`M=8, N=336, P=2, Q=7` 的算术：

```text
f_VCO = 8 MHz / 8 × 336 = 336 MHz;  f_SYSCLK = 336 / 2 = 168 MHz;  f_USB = 336 / 7 = 48 MHz
```

这些不是魔法数：`M` 要满足 PLL 输入频率范围，`N` 让 VCO 落在允许区间，`P`/`Q` 由目标 SYSCLK/USB 决定。换芯片必须重查 TRM 的约束表。若 clock 没配好就访问外设，可能读到全 0 或总线 fault；若 flash wait state 没跟上频率，取指会出错——这是 Bring-up 第一检查项。

### Scatter loading（ARM 工具链）
ARM Compiler（armclang/armlink）用 `.scatter` 描述加载域与执行域：

```text
LR_IROM1 0x08000000 0x00080000 {
  ER_IROM1 0x08000000 0x00080000 { *.o (+RO) }
  RW_IRAM1 0x20000000 0x00020000 { *.o (+RW +ZI) }
  RW_TCM   0x00000000 0x00010000 { vectors.o (+RO), isr.o (+RO) }
}
```

它等价于 GNU ld 的 `MEMORY + SECTIONS + AT >`：`LR` 是加载视图，`ER`/`RW` 是执行地址。Cortex-R/M 的汽车项目常用 scatter 把 ISR 放进 TCM、把校准参数放进 NVM；GNU 用输出节 + `AT >` 或 `__attribute__((section("...")))` 实现。本机无 armclang，**scatter 示例未实测**，仅作概念对照。

## 对比与取舍表

| 选择 | 优点 | 代价 / 适用边界 |
|---|---|---|
| GNU ld 脚本（`MEMORY/SECTIONS`） | 开源、与 GCC/Clang 一致、可脚本化 | 语法难读；vendor 模板常带历史包袱 |
| ARM scatter 文件 | 语义直观、TCM/多加载域支持好 | 绑定 ARM Compiler；许可与工具链不同 |
| `.data` 拷贝到 RAM | 运行期可写，代码与数据统一 | 启动耗时、占 RAM |
| 单镜像直接启动 | 结构简单、启动快 | OTA/回滚需自己做 A/B 或 bootloader |
| 清零 `.bss` | C 标准保证未初始化全局为 0 | 大数组清零耗时；可用 `.noinit` 保留复位数据 |
| 栈放 RAM 顶部（满递减） | 与向量表第 0 项天然配合 | 栈溢出向下踩变量；需水位/MPU 保护 |

## 踩雷集锦

1. **错误直觉**：“`.bss` 不用清零，全局变量反正从 0 开始。”  
   **正确认识**：`.bss` 只占地址不占 Flash，上电 RAM 内容随机；必须显式清零。只清 `.bss` 忘了 `.data` 拷贝，`int x = 5;` 也会是随机值。
2. **错误直觉**：“`.data` 写在 RAM 就行，初始值自然在 Flash 里。”  
   **正确认识**：必须写 `> RAM AT > FLASH` 并定义 `_sidata = LOADADDR(.data)`；否则没有加载地址，或把初始值也塞进 RAM 镜像。
3. **错误直觉**：“向量表在代码里，链接器会保留。”  
   **正确认识**：开 `--gc-sections` 后没有代码引用的向量表可能被回收，启动直接跑飞；用 `KEEP(*(.isr_vector))` + `used` 双重保护。
4. **错误直觉**：“栈顶随便指一个 RAM 地址就行。”  
   **正确认识**：栈满递减，`_estack` 应在 RAM 顶端且至少 8 字节对齐；指向 RAM 底部会让第一次压栈写到 RAM 外。
5. **错误直觉**：“时钟没配好也能先跑 main，后面再调。”  
   **正确认识**：flash wait state、总线分频、外设时钟门控都会影响取指和外设访问；顺序错会 HardFault 或外设时序全错。

## 进阶：再往深一层

- **C++ 全局构造**：`.init_array` 需要 `__libc_init_array()` 在 `main` 前遍历；裸机用 C++ 时要处理 `.init_array`/`.fini_array`。
- **Map 文件**：`-Wl,-Map=app.map` 看对象文件占段、符号地址、被丢弃的 section；排查“代码变大/内存不够”的首选工具。
- **RAM 函数与 TCM**：用 `__attribute__((section(".ramfunc")))` 把 Flash 擦写函数拷到 RAM 运行；Cortex-R 可把 ISR 放 TCM。
- **Bootloader 跳转**：关中断、从 App 向量表第 0 项设 MSP、设 VTOR、跳到 App Reset_Handler（bit0=1）；不要用普通函数调用。

## 动手练习

1. 在 `code/11_startup.c` 新增 `int g_table[4] = {1,2,3,4};`，重新链接后用 `readelf -l` 与 `readelf -x .data` 验证它落 `.data` 且 LMA 在 Flash；再把 `g_zeroed` 改成 `= 7`，看 `.data`/`.bss` 大小变化。
2. 修改 `code/11_cortex_m.ld`，新增 `__attribute__((section(".ramfunc")))` 函数节，放 RAM、LMA 在 Flash；用 `readelf -S` 验证 VMA/LMA，再确认机器码在 Flash 的初始副本。
3. 把向量表扩成 32 项并保持 128 字节对齐；解释 `readelf -x .isr_vector` 的第 0/1 字分别应是什么。
4. 在 host 实验新增 `static int s_count;`，确认仍在 `.bss`；再用 `gcc -fno-common` 对比 `int tentative;` 的行为。

<details>
<summary>参考思路（先自己做再看）</summary>

- 新增初始化数组让 `.data` 增 16 字节，`_sidata` 随之后移；`.bss` 只在 RAM 增长。把 `g_zeroed` 改成 `= 7` 会从 `.bss` 移到 `.data`。
- `.ramfunc` 用 `> RAM AT > FLASH`；定义 `_ramfunc_load = LOADADDR(.ramfunc);` 并在启动时拷贝。注意跨节跳转与函数指针。
- 32 项向量表占 128 字节，仍满足对齐；第 0 字 `_estack`，第 1 字 `Reset_Handler | 1`。
- `-fno-common` 让未初始化全局进入 `.bss` 而非 COMMON；脚本已收集 `*(COMMON)` 兼容旧目标文件。

</details>

## 本章重点整理

- 复位：硬件从向量表取 MSP 与 PC；第 0 项是栈顶不是函数，第 1 项 bit0=1。
- 向量表至少 128 字节对齐（VTOR 低 7 位保留）；用 `KEEP` 防 `--gc-sections`。
- `.data`：VMA 在 RAM、LMA 在 Flash，启动拷贝；`.bss`：`NOLOAD`，启动清零。
- 链接脚本四件套：`MEMORY`、`SECTIONS`、`> region`、`AT > region`；`_sidata` 来自 `LOADADDR(.data)`。
- `Reset_Handler` 顺序：拷 `.data` → 清 `.bss` → `SystemInit()`（FPU/VTOR/PLL/wait state）→ `main()`。
- `readelf -S` 看节地址/文件偏移/NOBITS；`readelf -l` 看 VMA/LMA；`readelf -x` 看初始内容。
- Scatter 与 GNU ld 脚本是同一件事的两种方言；TCM/多加载域用 scatter 更直观。

## 自我检核

- [ ] 不看笔记，能说出复位后 CPU 读的两个 4 字节地址及各自含义。
- [ ] 能解释 `.isr_vector` 中 `0x0800006d` 的最低 1 是什么，以及为什么不能写 `0x0800006c`。
- [ ] 能写出 `Reset_Handler` 的最小四步，并说明为什么先拷 `.data` 再调 `SystemInit()`（或何时可反序）。
- [ ] 能解释 `> RAM AT > FLASH` 的含义，并说出 `readelf -l` 中哪两列对应 VMA/LMA。
- [ ] 能解释为什么 `.bss` 是 `NOBITS`、`FileSiz=0`，以及不手工清零会发生什么。
- [ ] 能说明 PLL 的 `M/N/P/Q` 各自约束，并指出漏掉 flash wait state 的后果。
- [ ] 能说明为什么 `KEEP` 与 `used` 要同时用，以及 `--gc-sections` 的回收逻辑。

## 延伸阅读

1. **GNU ld 官方手册，Scripts 章节**：重点读 `MEMORY`、`SECTIONS`、`Output Section Address`、`Output Section LMA`、`LOADADDR`、`KEEP`。这是链接脚本语法的第一手依据，配合 `ld --verbose` 看默认脚本。前提：了解编译/链接与 ELF 节。
2. **ARM Compiler `armlink` User Guide，Scatter-loading 章节**：读 load region/execution region、`.ANY`、`+RO/+RW/+ZI` 与多加载域示例。对照 GNU ld 写法，理解 TCM/RAM 函数/校准分区的做法。
3. **《The Definitive Guide to ARM Cortex-M3 and Cortex-M4 Processors》— Joseph Yiu（第 3 版，2013）**：读启动流程、向量表、链接脚本与栈初始化部分。补充硬件复位细节与散点加载的工程经验。
4. **STM32F4 Reference Manual（RM0090）RCC 与 Flash 章节**：读 PLL 寄存器（`PLLM/PLLN/PLLP/PLLQ`）、`FLASH_ACR` 等待周期与电压范围表。用于核对本章 168 MHz 示例的参数约束。前提：知道时钟树基本概念。

下一章进入寄存器世界：`volatile` 到底保证了什么、寄存器结构体怎么映射、W1C 与 read-modify-write 为什么会写错。

→ [Ch 12 MMIO 与寄存器驱动](./12-mmio-and-register-drivers.md)
