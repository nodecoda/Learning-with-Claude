# Ch 12 — MMIO 与寄存器驱动

> **目标**：理解 MMIO 的 `volatile` 语义、寄存器结构体映射、offset 与 bit mask、read-modify-write（RMW）、W1C、保留位、内存屏障、`volatile` 与原子性的区别、指针别名与对齐；能用 host mock 寄存器数组写出可验证的 UART/GPIO 驱动，并知道怎么读 TRM/datasheet、怎么对照 Linux 的 `readl/writel`。

> **环境**：Linux x86_64，`gcc 15.2.0`（`-std=c11 -O2 -pthread`）、`objdump`、`readelf`。`code/12_mmio_sim.c` 与 `code/12_volatile_opt.c` 已实测；ARM Device memory 的非对齐 fault、`DMB/DSB/ISB` 与真实外设副作用为 **理论/guided**，host 模型模拟这些语义。

## 为什么需要这个？

Linux 驱动里，外设寄存器大多已经由 `ioremap`、`readl()`、`writel()`、`regmap` 或框架封装好；你写的是 `writel(val, base + REG_OFF)`，很少直接面对“编译器把轮询优化成死循环”“写 1 清中断却越清越多”“两个执行流 RMW 同一个寄存器丢位”。裸机/RTOS 的雷达 ECU 没有这层保护：

- 一个 bit 写错，可能让 ADC 接口停摆、DMA 不触发、CAN 进 bus-off；
- 一次忘记 `volatile`，`-O2` 会把端口状态读成常量，轮询永不退出；
- 一次错误 RMW，会把其他中断 pending 位一起清掉，变成“偶发丢中断”；
- 一个未对齐的结构体访问，在 ARM Device memory 上直接 fault。

这章把“寄存器不是普通内存”拆成可验证的规则：哪些是编译器语义，哪些是 CPU 内存模型，哪些是外设硬件语义，哪些只是 Linux 帮你做了。

## 先建立直觉

MMIO 读写的本质是“内存映射的副作用端口”，不是算术：

```
CPU load/store  ──►  地址译码  ──►  外设寄存器/状态机
  *(volatile uint32_t *)0x40001008 = 'A'
        │
        └─► 不是“把 A 存进一个格子”，而是触发 UART 发送 FIFO 压栈、
            置 TXE=0、启动移位器、完成后重新置 TXE=1
```

一个典型寄存器字段长这样（UART STATUS）：

```
 bit 31          ...          8   7     6   5   4   3   2    1    0
+--------------------------------+------+---+---+---+---+----+----+----+
|          reserved              | BUSY | - | - | - | - |ORE |RXNE|TXE |
+--------------------------------+------+---+---+---+---+----+----+----+
  RO 只读                           RO   保留      W1C 清  W1C  RO 就绪
```

两种“写”完全不同：

- **普通 RW**：写入值，下次读回该值；可 RMW（读→改→写）。
- **W1C（write-1-to-clear）**：写 1 清对应位，写 0 不动；读回的是当前状态，不是上次写进去的掩码。写 1 到其他位也会清它们——所以不能先 `status &= ~mask` 再写回。
- **W1S/W1T（write-1-to-set/toggle）**：写 1 置位/翻转，常用于 GPIO 的 SET/CLR/TOGGLE 别名寄存器，避免 RMW。

## 寄存器结构体映射

把基址强转成结构体指针，是裸机驱动最常见的写法：

```c
typedef struct {
    volatile uint32_t CTRL;        /* 0x00 RW   */
    volatile uint32_t STATUS;      /* 0x04 RW1C + RO */
    volatile uint32_t TXDATA;      /* 0x08 WO   */
    volatile uint32_t RXDATA;      /* 0x0C RO   */
    volatile uint32_t BAUD;        /* 0x10 RW   */
    volatile uint32_t RESERVED[3]; /* 0x14..0x1C 保留 */
} UartRegs;

_Static_assert(sizeof(UartRegs) == 32, "UART register block is 32 bytes");
_Static_assert(offsetof(UartRegs, STATUS) == 0x04, "STATUS offset");
_Static_assert(offsetof(UartRegs, TXDATA) == 0x08, "TXDATA offset");
_Static_assert(offsetof(UartRegs, BAUD) == 0x10, "BAUD offset");

/* 真机写法：UART_BASE 通常是 (UartRegs *)0x40001000UL */
static UartRegs *const UART = (UartRegs *)(uintptr_t)UART_BASE;
```

要点：

- **每个字段 `volatile`**，否则编译器可缓存/删除访问；只读状态用 `const volatile`。
- **显式保留字段/填充**匹配 TRM 偏移；不要用 `__attribute__((packed))` 硬压一个不对齐的结构体去访问 MMIO。ARMv7-M 的 Device memory 不支持非对齐访问，会产 UsageFault/BusFault；手写偏移的函数（`reg_write(base, 0x10, v)`）在高频 or 跨芯片驱动中也常见。
- `_Static_assert(offsetof(...))` 把 TRM 偏移固化到编译期；芯片厂换了寄存器表，编译就报错。
- **指针别名**：一旦用 `volatile UartRegs *` 访问，不要再用非 volatile 指针或 `memcpy` 去碰同一块地址；C 的别名规则与优化器不以“你心里知道它是外设”为准。`-fno-strict-aliasing` 不是替代品，正确做法是类型和 `volatile` 一致。
- **访问宽度**：`uint32_t` 字段就是 32 位 `ldr/str`；某些外设要求 8/16 位访问（FIFO 数据寄存器），用错宽度会触发总线错误或读回错位。

## 底层机制：它是怎么运作的？
寄存器访问的底层机制由三件事决定：RMW 的原子性、W1C 的写语义、屏障的顺序保证。
### RMW 与写 1 别名

配置一个多位字段通常要读-改-写，并且**只改目标位**：

```c
static void gpio_set_dir(GpioRegs *g, unsigned pin, int is_output) {
    uint32_t dir = g->DIR;          /* 读 */
    uint32_t bit = 1u << pin;
    dir &= ~bit;                    /* 清目标位 */
    if (is_output) dir |= bit;      /* 置目标位 */
    g->DIR = dir;                   /* 写回；保留位保持 */
}
```

RMW 不是原子操作。如果中断、另一个任务或 DMA 在“读”和“写”之间改了同一个寄存器，就会丢更新。硬件提供 SET/CLR/TOGGLE 别名寄存器时，应优先用单次写：

```c
g->SET = (1u << 3) | (1u << 4);     /* 单次写，硬件原子置位 */
g->CLR = (1u << 3);                 /* 单次写，硬件原子清位 */
```

没有别名寄存器时，用短临界区（关中断/自旋锁）或 `LDREX/STREX` 保护 RMW，并在临界区内尽量不等待外设。

### W1C：写 1 清除，不是读改写

UART 的 `RXNE`/`ORE` 是 W1C。假设状态是 `0x07`（`TXE|RXNE|ORE`），要清 RXNE：

- 正确：`u->STATUS = UART_STATUS_RXNE;`（写 `0x02`，只清 RXNE）。
- 错误：`st = u->STATUS & ~RXNE; u->STATUS = st;`（读 `0x07`，清 bit1 得 `0x05`，写回后 bit2=1 反而把 ORE 清掉，RXNE 因为写 0 没被清）。

后者还有一个更隐蔽的版本：读状态→清某位→写回，会清掉读取瞬间所有为 1 的 W1C 位。中断密集时，“清一个中断”变成“清掉一批中断”，表现为随机丢事件。正确做法是**只写要清的位**，不要 RMW，且注意“读-清”之间新到的事件：先清 pending 再处理数据，或按 TRM 的顺序清外设源。

### 保留位

- TRM 标为 reserved 的位：RMW 时**保持原值**（读出来再写回去），不要随手写 0 或 1；有些寄存器要求保留位写 0，必须以 TRM 为准。
- 只读位写 1 可能被忽略，也可能触发 bus error；不要对只读寄存器做写操作。
- 复位值不是 0 的寄存器（时钟门控、引脚复用、校准寄存器）要先读再改，不能假设初值。

### 内存屏障

`volatile` 只约束编译器对**该对象**的访问，不提供 CPU 级顺序保证，也不是原子操作。三类屏障各管一层：

| 屏障 | 作用层 | 典型用途 |
|---|---|---|
| `asm volatile("" ::: "memory")` | 编译器 | 阻止编译器把普通内存访问跨过 MMIO 写重排 |
| `DMB`（Data Memory Barrier） | CPU | 保证前后的数据访问顺序对其他 master 可见 |
| `DSB`（Data Synchronization Barrier） | CPU | 等待前面的访问真正完成（如清完 cache、写完配置） |
| `ISB`（Instruction Sync Barrier） | CPU | 修改系统寄存器/MPU/VTOR 后刷新流水线 |
| `__atomic_thread_fence`（host） | 编译器和 CPU | 可移植的 C11 屏障，host 实测可用 |

典型场景：配置外设寄存器后、使能 DMA/外设前插 `DSB`；写外设命令寄存器后、读另一个寄存器确认前插 `DSB`；改 VTOR/MPU/ cache 控制后插 `DSB` + `ISB`。仅靠 `volatile` 不够：Cortex-M 允许部分总线写缓冲/重排，DMA 和其他 master 的可见性需要显式屏障。CMSIS 提供 `__DMB()`、`__DSB()`、`__ISB()`。

## Host 可跑的 mock 寄存器实验

`code/12_mmio_sim.c` 用普通对象模拟 UART/GPIO 寄存器数组，驱动代码保持真机写法（`u->STATUS = mask`、`g->SET = mask`），host 侧补做“硬件副作用”（FIFO、W1C 锁存、SET/CLR 对 OUT 的影响）：

```bash
gcc -std=c11 -O2 -Wall -Wextra -pthread -o /tmp/12_mmio_sim \
  embedded/mmwave_radar/code/12_mmio_sim.c
/tmp/12_mmio_sim
```

实测输出（volatile 竞争计数每次运行略有不同）：

```text
== register map offsets ==
UartRegs: size=32 STATUS=0x4 TXDATA=0x8 BAUD=0x10
GpioRegs: size=32 SET=0x8 CLR=0xC

== UART init + polling TX + W1C ==
CTRL after init = 0xA5000007 (reserved bits preserved)
BAUD after init = 0xDEAD0022
TX log = 'radar' (5 bytes)
STATUS before clear = 0x07 (TXE|RXNE|ORE)
after wrong RMW clear (wrote 0x05) = 0x03 (RXNE left set, ORE cleared!)
STATUS before clear = 0x07
after W1C write of RXNE only = 0x05 (ORE remains)
after W1C write of ORE = 0x01

== GPIO RMW and W1S/W1C aliases ==
DIR after setting pin3+pin4 output = 0x00FF0018
naive concurrent RMW DIR = 0x00FF0058 (pin5 lost)
OUT after W1S set pin3|pin4 = 0x00000018
OUT after W1C clear pin3 = 0x00000010

== volatile != atomic (2 threads x 200000 increments) ==
run 1: volatile=212162 (expected 400000)  atomic=400000 (expected 400000)
run 2: volatile=234475 (expected 400000)  atomic=400000 (expected 400000)
run 3: volatile=202114 (expected 400000)  atomic=400000 (expected 400000)
```

逐条看：

- `CTRL` 初始化前是 `0xA5000000`，初始化后是 `0xA5000007`：高 8 位保留位保持不变，低 3 位使能了 EN/TXEN/RXEN。
- `STATUS=0x07` 的错误 RMW 写回 `0x05`，实际结果是 `0x03`：ORE 被清、RXNE 还在——这就是 W1C 不能当普通位操作的原因。
- `DIR=0x00FF0018` 保留了高 16 位；两次“读-改-写”只改不同 pin，但后写覆盖前写，`pin5` 丢失，说明 RMW 不原子。
- `SET/CLR` 别名寄存器用单次写完成置位/清零，不存在读改写间隙。
- 两个线程各加 20 万次，`volatile` 只得到约 20–27 万（丢更新），`_Atomic` 稳定 400000。

### `volatile` 在 `-O2` 下到底保留了什么

`code/12_volatile_opt.c` 对比去掉/保留 `volatile` 的轮询函数：

```c
void bad_poll(uint32_t *status, uint32_t mask) {
    while (!(*status & mask)) { }   /* 普通指针：编译器可只读一次 */
}
void good_poll(volatile uint32_t *status, uint32_t mask) {
    while (!(*status & mask)) { }   /* 每次循环真实读 */
}
```

```bash
gcc -std=c11 -O2 -c -o /tmp/12_volatile_opt.o embedded/mmwave_radar/code/12_volatile_opt.c
objdump -d /tmp/12_volatile_opt.o
```

实测输出（节选，省略 `endbr64`/`nop`）：

```text
<bad_poll>:
   4: 23 37        and    (%rdi),%esi     ← 只读一次
   6: 74 01        je     9
   9: eb fe        jmp    9               ← 死循环，不再访问 status
<good_poll>:
  20: 8b 07        mov    (%rdi),%eax     ← 循环体每次重新 load
  22: 85 f0        test   %esi,%eax
  24: 74 fa        je     20
```

`bad_poll` 在 `-O2` 下把状态读提升到循环外，然后原地打转；`good_poll` 每次都发 load。注意这仍**不保证原子性**：如果状态是 32 位以外的字段、或“读-判断-清”跨多个寄存器，仍要临界区/硬件原子操作。

## 如何读 TRM / datasheet

读寄存器手册不要从第一页开始；按下面的顺序抽信息：

1. **Memory map / Register map**：确认外设基址、寄存器偏移、块大小、保留偏移。先看地址是否在 0x40000000 外设区间。
2. **寄存器表**：每个寄存器看 `Offset`、`Reset value`、`Access`（RO/RW/W1C/W1S/WO）、位字段图。把 `Access` 逐位标出来，尤其是 W1C 和保留位。
3. **字段含义与副作用**：像 `TXE` 是“可写 TXDATA”还是“移位器空”？读 `TXDATA` 是否清 RXNE？写 `CTRL.EN` 后要等 `STATUS.BUSY` 吗？这些决定驱动顺序。
4. **时钟/复位/引脚复用**：外设寄存器可访问前必须先开 clock gate、释放 reset、配置 pinmux；否则读到 0 或 bus fault。这是最容易漏的一步。
5. **时序与约束**：最小使能时间、FIFO 深度、波特率公式、必须等待的 flag、DMA 与寄存器访问的互斥条件。
6. **Errata**：芯片勘误表常有“某寄存器某位不可用”“必须写 0”“连续写需间隔”的条目；量产项目必须查。
7. **交叉验证**：对照厂商 SDK 头文件/CMSIS 定义、Linux 驱动（若有）与示波器/逻辑分析仪波形；SDK 也可能有 bug，以 TRM + 实测为准。

示例 UART STATUS 表（本课 mock 的约定，真实芯片以 TRM 为准）：

| 位 | 名称 | Access | 含义 |
|---|---|---|---|
| 0 | TXE | RO | 发送 FIFO 可写；写 TXDATA 后硬件清 0，移走后置 1 |
| 1 | RXNE | W1C | 收到一个字节；读 RXDATA 或向本位于写 1 清除 |
| 2 | ORE | W1C | 溢出；写 1 清除；不清会持续触发中断 |
| 7 | BUSY | RO | 移位器忙；复位/配置前等 0 |
| 31–8 | reserved | — | 保持复位值或写 0，按 TRM |

## 与 Linux `readl/writel` 对照

| 裸机 / 本课写法 | Linux 对应 | 说明 |
|---|---|---|
| `(volatile UartRegs *)0x40001000UL` | `ioremap()` + `__iomem` 指针 | Linux 必须先把物理地址映射进内核虚拟地址 |
| `u->STATUS` | `readl(base + OFF)` | `readl` 通常包含编译器屏障与 ARM 上的读顺序保证 |
| `u->CTRL = v` | `writel(v, base + OFF)` | `writel` 在 ARM 上通常带写屏障；确保写到外设 |
| 直接 `volatile` 访问 | `readl_relaxed()` / `writel_relaxed()` | 无额外屏障，适合高频且顺序不敏感的场景 |
| `_Static_assert(offsetof(...))` | `regmap` / 宏定义 + 寄存器头文件 | 内核常用 `regmap_read/write` 做统一访问 |
| `asm volatile("" ::: "memory")` | `barrier()` | 仅编译器屏障 |
| `__DMB()` / `__DSB()` | `dma_wmb()` / `wmb()` / `mb()` | 视体系结构与方向选择；`memory-barriers.txt` 是权威 |
| `PRIMASK/BASEPRI` 临界区 | `spin_lock_irqsave()` / `local_irq_save()` | 单核 MCU 无 SMP spinlock 语义；保护 RMW/共享状态 |
| `__atomic_*` / `LDREX/STREX` | `atomic_*` / `cmpxchg` | 原子位操作、无锁队列 |

要点：`writel` 不是“更慢的 `*(volatile*)`”，它在不同架构上语义不同；`readl` 也不是万能同步原语。Linux 的 `__iomem` 是 sparse 静态检查标记，避免把 I/O 地址当普通内存解引用；裸机没有这层，只能靠类型与纪律。Linux 里设备地址来自设备树/ACPI，裸机来自链接脚本或芯片头文件的固定基址。

## 对比与取舍表

| 方案 | 优点 | 代价 / 边界 |
|---|---|---|
| `volatile` 结构体映射 | 可读、偏移自文档化、`offsetof` 静态检查 | 需手写 padding；不要 `packed`；跨芯片要换类型 |
| 基址+偏移宏函数 | 访问宽度/对齐可控，易做 trace | 代码冗长，容易复制错偏移 |
| RMW 修改字段 | 保留其他位 | 非原子；中断/并发会丢位 |
| W1S/W1C 别名寄存器 | 单次写原子置位/清位 | 仅部分外设提供；W1C 不能 RMW |
| 轮询（polling） | 简单、无中断延迟/竞态 | 占 CPU；要设超时，避免死等 |
| 中断驱动 | CPU 可做别的事，响应及时 | 需要 ISR 设计、清标志、并发保护（Ch 13） |
| 编译器屏障 | 防止重排、零成本 | 不保证 CPU/设备顺序 |
| `DMB/DSB/ISB` | 保证 CPU 级顺序/完成 | 可能增加少量延迟；要放在正确位置 |
| `volatile` 当锁 | 编译器不缓存 | **完全错误**：volatile 不原子、不互斥、不保证多核 |
| Linux `readl/writel` | 封装好屏障与映射 | 需要内核环境；裸机用不了 |

## 踩雷集锦

1. **错误直觉**：“加了 `volatile` 就线程安全/中断安全，不会丢更新。”  
   **正确认识**：`volatile` 只阻止编译器缓存访问，`load-add-store` 仍可被中断打断；host 实测 volatile 计数远小于 400000。原子性要用 `_Atomic`/`LDREX-STREX`/关中断临界区。
2. **错误直觉**：“W1C 就是普通寄存器位，读出来清掉目标位再写回去。”  
   **正确认识**：W1C 写 1 清、写 0 不动；RMW 会把其他为 1 的 pending 位一起清掉，还会漏清目标位。只写要清的位。
3. **错误直觉**：“寄存器结构体加 `packed` 就能精准匹配手册偏移。”  
   **正确认识**：`packed` 让编译器生成非对齐访问；ARM Device memory 非对齐会 fault。用显式 padding/保留字段并 `_Static_assert(offsetof)`，保持 4 字节对齐。
4. **错误直觉**：“`volatile` 写就是内存屏障，写完外设立刻能看到。”  
   **正确认识**：需要编译器屏障防重排，需要 `DSB/DMB` 保证总线完成/顺序；配置完 DMA/外设再使能时尤其明显。
5. **错误直觉**：“外设地址固定，直接强转就行，时钟/复位不用管。”  
   **正确认识**：未开 clock gate、未释放 reset、pinmux 没配时，寄存器可能读 0 或访问 fault；先查 TRM 的时钟/复位/引脚章节。

## 进阶：再往深一层

- **Device memory 属性**：ARMv7-M 外设区默认 Device-nGnRnE（不聚合、不重排、不提前写、不缓存）；MPU 可把某些 buffer 设为 Normal non-cacheable/Write-through，影响 barrier 需求。
- **posted write 与读回**：桥/总线可能缓冲写；写完控制寄存器后读同一寄存器或状态寄存器可触发完成确认（read-back flush），比空等更可靠。
- **无锁寄存器更新**：`LDREX/STREX` 循环、原子位操作；注意 `LDREX` 与 `STREX` 之间不能有异常/睡眠，否则会失败重试。
- **寄存器访问追踪**：用 ETM/ITM 或 GPIO 翻转 + 逻辑分析仪观察“写之前/之后”的时序；比在 ISR 里 `printf` 更可靠（Ch 17 讲日志）。
- **Linux 侧**：`regmap` 的 `regmap_read/write`、`readl_relaxed`、`devm_ioremap_resource`、`Documentation/memory-barriers.txt`；对照本章语义，能解释为什么内核驱动能少写很多 barrier。

## 动手练习

1. 在 `code/12_mmio_sim.c` 增加一个 `UART_STATUS_TXE` 的 W1C 误写实验：假设 TXE 也是 W1C，写出“正确只清 RXNE”的掩码，并打印写入前后状态。
2. 给 GPIO 增加 `TOGGLE` 寄存器（写 1 翻转 OUT），实现 `gpio_toggle()`，并解释它相比 `OUT ^= mask` 的原子性优势。
3. 把 `12_volatile_opt.c` 的 `good_poll` 改成先 `uint32_t v = *status;` 再 `while (!(v & mask))`，用 `objdump` 验证它又退化成 `bad_poll` 的行为。
4. 不看本章，写一个 `uart_clear_irq(UartRegs *u, uint32_t mask)`，要求只清 mask 指定的 W1C 位、保留 RO 位、写 0 不影响其他位；再写一个错误版本并说明为什么会清掉 ORE。

<details>
<summary>参考思路（先自己做再看）</summary>

1. 清 RXNE 写 `0x02`；若 TXE 被误定义为 W1C，写 `0x03` 会试图清 TXE；正确做法是只写 `0x02`，TXE 是 RO 写 0/1 都不该影响。
2. `TOGGLE` 写 `mask` 由硬件原子翻转对应位；`OUT ^= mask` 是读-改-写，中断/DMA 可能插入丢更新。
3. 把 `*status` 提到循环外后，`good_poll` 只 load 一次，汇编会变成与 `bad_poll` 相同的 `and/test` + 原地 `jmp`。
4. 正确：`u->STATUS = mask & UART_W1C_MASK;`。错误 RMW 如 `st = u->STATUS; st &= ~mask; u->STATUS = st;` 会把读取时其他为 1 的 W1C 位一起清掉。

</details>

## 本章重点整理

- MMIO 寄存器是带副作用的端口：RW、RO、W1C、W1S/W1T、WO 语义不同，必须按 TRM 的 Access 列处理。
- `volatile` 保证编译器每次真实访问，但不提供原子性、互斥或 CPU 级顺序；`volatile` 变量不能当锁。
- 寄存器结构体映射要显式 padding、`_Static_assert(offsetof)`、避免 packed 与非对齐访问；保留位在 RMW 中保持。
- W1C 只写目标位，不能读-改-写；RMW 在中断/并发下会丢更新，优先用硬件 SET/CLR/TOGGLE 别名或短临界区。
- 屏障分层：编译器屏障、`DMB`、`DSB`、`ISB`；配置外设/使能 DMA/改 VTOR/MPU/cache 后按需使用。
- 读 TRM 的顺序：memory map → 寄存器表/Access/复位值 → 字段副作用 → 时钟/复位/pinmux → 时序/约束 → errata → 对照 SDK 与实测。
- Linux 的 `readl/writel` 包含映射与屏障语义；裸机要自己实现同样的访问协议，`__iomem` 与 `regmap` 是内核侧的组织手段。

## 自我检核

- [ ] 能用自己的话解释 `volatile` 保证什么、不保证什么，并举一个 `-O2` 下轮询失败的例子。
- [ ] 能写出一个带 `_Static_assert(offsetof(...))` 的寄存器结构体，并说明为什么不要 `packed`。
- [ ] 能解释 W1C 的“写 1 清、写 0 不动”，以及为什么 `status &= ~mask; status = st` 会清错位。
- [ ] 能区分编译器屏障、`DMB`、`DSB`、`ISB`，并各举一个使用场景。
- [ ] 能解释为什么 `volatile` 不是原子操作，并说出至少两种实现原子 RMW 的办法。
- [ ] 拿到一份陌生 SoC 的 TRM，能按顺序找到外设基址、寄存器偏移、Access、复位值、时钟门控与 errata。
- [ ] 能把本章裸机 UART 驱动逐行映射到 Linux 的 `ioremap`/`readl`/`writel`/`regmap` 写法。

## 延伸阅读

1. **ARMv7-M Architecture Reference Manual（ARM DDI 0403）**：读 A3 的 memory model/内存属性与 B3 的 System Address Map；重点看 Device memory 的访问限制、对齐要求与 `DMB/DSB/ISB` 语义。用于核对本章“非对齐 fault”“Device-nGnRnE”的断言。
2. **Linux kernel `Documentation/memory-barriers.txt`**：读 “Compiler Barriers”“Hardware Memory Barriers”“DMA and Memory Barriers” 三节。把内核的 `barrier()/wmb()/mb()` 与 ARM 的 `DMB/DSB` 对应起来；这是理解 volatile 不足的权威文本。前提：知道 CPU 乱序与缓存的基本概念。
3. **《Linux Device Drivers》第 3 版（Corbet, Rubini, Kroah-Hartman, 2005）第 9 章 “Communicating with Hardware”**：读 I/O 端口、内存映射、`readl/writel`、中断与 DMA 入口。虽然较老，`ioremap`/MMIO 访问协议仍适用；注意书中部分 API 已更新。
4. **STM32F4 Reference Manual（RM0090）USART 与 GPIO 章节**：读寄存器映射、`SR` 的 `TXE/RXNE/ORE`、`CR1` 的位字段、`BSRR`（SET/CLR 别名）与时钟使能。它是本章 mock 寄存器的现实对照，适合练习“按 TRM 写驱动”。
5. **《Making Embedded Systems》— Elecia White（第 2 版，2011/2024）**：读 GPIO/UART 外设与调试章节。补充上板 Bring-up、示波器/逻辑分析仪验证与工程习惯，和本章 host 模拟形成互补。

下一章把“寄存器”接到“中断”：硬件压栈、NVIC 抢占、ISR 规则、环形缓冲与延迟处理。

→ [Ch 13 中断与 ISR](./13-interrupts-and-isr.md)
