# Ch 10 — ARM Cortex-M/R 架构

> **目标**：建立 Cortex-M 的寄存器、Thumb-2、异常模型、NVIC、MSP/PSP、特权级与 MPU 心智模型；理解 Cortex-R（TCM、lockstep、GIC）与 Cortex-A 的定位差异；把 Linux 的进程/MMU/中断经验翻译成裸机与 RTOS 语言。

> **环境**：Linux x86_64，`gcc 15.2.0`、`clang 21.1.8`（`armv7m-none-eabi`）、`arm-none-eabi-gcc 14.2.1`、`qemu-system-arm 10.2.1`、`readelf 2.46`、Python 3.14.4。host 代码与 ARM 交叉编译/反汇编实测；完整启动在 QEMU 的执行验证见 Ch 11。

## 为什么需要这个？

从 Linux 转雷达 ECU，最容易犯的错不是 C 语法，而是把 Linux 抽象直接套到 MCU：

- Linux 每个进程有独立虚拟地址空间，靠 MMU 隔离；Cortex-M 没有 MMU，只有可选的 **MPU**（Memory Protection Unit，内存保护单元），地址是扁平物理地址。
- Linux 有进程、线程、内核栈；Cortex-M 只有 **Thread/Handler mode** 和 MSP/PSP 两个栈指针。RTOS 的“任务”是软件概念。
- Linux 缺页会变成 `SIGSEGV`；Cortex-M 直接进 **HardFault / MemManage / BusFault / UsageFault**，没有内核兜底。
- Linux 的 `local_irq_save()`、自旋锁、`readl/writel` 背后有通用内核层；裸机固件要自己处理 `PRIMASK/BASEPRI`、DMB/DSB 和寄存器位定义。

历史脉络解释了这套设计。ARM7TDMI 是 32 位 ARM + 16 位 Thumb 双状态，切换有开销；2004 年 ARMv7-M/Cortex-M3 合并为 **Thumb-2**，加入硬件压栈、固定向量表、NVIC 与位带，目标是以微控制器成本获得可预测的中断响应。Cortex-R 保留流水线/cache/TCM 并加 ECC 与 lockstep，面向存储、汽车底盘与雷达 SoC 的安全实时核；Cortex-A 靠 MMU、缓存、乱序与多核跑 Linux/Android。

## 先建立直觉

Cortex-M 的 4 GB 线性地址空间是固定的，芯片厂只填其中几段：

```
0xFFFFFFFF ┌──────────────────────────────┐
           │ vendor / system              │
0xE0000000 ├──────────────────────────────┤ ← PPB: NVIC/SCB/SysTick/MPU/Debug
0x60000000 ├──────────────────────────────┤ ← 外部 RAM / 外部设备
0x40000000 ├──────────────────────────────┤ ← 外设: UART/SPI/GPIO/DMA
0x20000000 ├──────────────────────────────┤ ← SRAM: 变量/栈/ping-pong buffer
0x00000000 └──────────────────────────────┘ ← Flash: 向量表/.text/.rodata
```

CPU 内部是“核心 + 异常控制器 + 保护单元”：

```
+---------------+   +-----------+   +---------------+
| Cortex-M core |-->| NVIC      |   | MPU           |
| R0-R12, SP/LR |   | pend/act  |   | AP/XN/fault   |
| xPSR, masks   |   | priority  |   | region match  |
+-------+-------+   +-----+-----+   +-------+-------+
        +-----------------+-----------------+
                          v
              I-Code / D-Code / System bus
```

关键直觉：**Cortex-M 把中断响应做成了硬件流水线**。中断到来时硬件自动把 8 个寄存器压到当前栈、查向量表、更新 IPSR，然后直接执行 ISR；没有 Linux 通用 IRQ 框架的可变开销，延迟更容易估算。

## 寄存器与执行状态

| 寄存器 | 作用 | 备注 |
|---|---|---|
| R0–R12 | 通用寄存器 | R0–R3 传参/返回值；R4–R11 被调者保存（AAPCS） |
| R13 / SP | 栈指针 | MSP 与 PSP 两个 banked 寄存器，由 CONTROL.SPSEL 选择 |
| R14 / LR | 链接寄存器 | 异常进入时保存 `EXC_RETURN` |
| R15 / PC | 程序计数器 | 始终指向 Thumb 指令 |
| xPSR | 组合程序状态 | APSR 条件码 + IPSR 异常号 + EPSR Thumb/对齐状态 |
| PRIMASK | 中断屏蔽 | 置 1 屏蔽所有可配置中断（NMI/HardFault 除外） |
| BASEPRI | 优先级屏蔽 | 屏蔽优先级数值 ≥ BASEPRI 的中断；0 不屏蔽 |
| FAULTMASK | 故障屏蔽 | 屏蔽 HardFault 以下所有异常（NMI 除外） |
| CONTROL | 控制 | bit0=nPRIV（0 特权/1 非特权），bit1=SPSEL（0 MSP/1 PSP），bit2=FPCA |

### Thumb-2 与“最低位为 1”
Cortex-M **只执行 Thumb 指令集**，没有 ARM 状态；Thumb-2 允许 16/32 位指令混排。指令地址按 2 字节对齐，bit0 用来标记 Thumb 状态：

- 函数指针取地址时，编译器自动 `addr | 1`；向量表的 handler 地址 bit0 必须为 1。
- 跳到 `0x0800006d` 实际从 `0x0800006c` 取指；写成 `0x0800006c`（bit0=0）会触发 UsageFault 的 INVSTATE。
- 手写汇编 `.word handler` 时，GNU as 与链接器通常自动处理；手填绝对地址要自己加 1。

### 内联汇编读 MSP/PSP/PRIMASK
取自 `code/10_cortex_m_regs.c` 的 ARM 分支与 host 栈探测：

```c
#if defined(__arm__)
uint32_t cm_read_msp(void) { uint32_t v; __asm volatile ("mrs %0, msp" : "=r"(v)); return v; }
uint32_t cm_read_psp(void) { uint32_t v; __asm volatile ("mrs %0, psp" : "=r"(v)); return v; }
void cm_disable_irq(void) { __asm volatile ("cpsid i" ::: "memory"); }
void cm_write_primask(uint32_t v) { __asm volatile ("msr primask, %0" :: "r"(v) : "memory"); }
#else
static inline uintptr_t host_read_sp(void) {
    uintptr_t sp; __asm volatile ("mov %%rsp, %0" : "=r"(sp)); return sp;
}
#endif
```

host 运行（`gcc -std=c11 -O2 -Wall -Wextra -o /tmp/10_host embedded/mmwave_radar/code/10_cortex_m_regs.c`，SP 每次运行可能不同）：

```text
== host stack pointer ==
main   SP = 0x7ffd79902510  (mod 16 = 0)
callee SP = 0x7ffd799024f0  (mod 16 = 0)
delta = -32 bytes (stack grows down)

== Cortex-M exception frame layout ==
core frame: 32 bytes (R0-R3,R12,LR,PC,xPSR)
  PC  offset=24  xPSR offset=28
FPU frame : 104 bytes (26 words, 8-byte aligned)

== NVIC priority field (prio_bits=4, 16 levels, 0 = highest) ==
active A: level=10 field=0xA0
B level=4  field=0x40 -> preempt=1
C level=10 field=0xA0 -> preempt=0 (same priority does not preempt)
B with PRIMASK=1 -> preempt=0
```

ARM 分支用 clang 交叉编译并反汇编（本机实测，输出节选并合并排版）：

```bash
clang --target=armv7m-none-eabi -mcpu=cortex-m4 -mthumb -O2 -ffreestanding -c embedded/mmwave_radar/code/10_cortex_m_regs.c -o /tmp/10_arm.o
/usr/bin/llvm-objdump-21 -d /tmp/10_arm.o
```

```text
00000000 <cm_read_msp>:     0: f3ef 8008  mrs r0, msp   4: 4770  bx lr
00000008 <cm_read_psp>:     8: f3ef 8009  mrs r0, psp   c: 4770  bx lr
00000018 <cm_disable_irq>: 18: b672       cpsid i       1a: 4770  bx lr
00000020 <cm_write_primask>:20: f380 8810  msr primask, r0
```

用 `arm-none-eabi-gcc` 交叉编译并反汇编（本机实测）：

```bash
arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -O2 -c embedded/mmwave_radar/code/10_cortex_m_regs.c -o /tmp/10_arm.o
arm-none-eabi-objdump -d /tmp/10_arm.o | head -20
```

输出编码与上面的 clang 结果一致（`f3ef 8008` 即 `mrs r0, MSP`，`b672` 即 `cpsid i`）。这些函数只有配合启动代码才能运行，QEMU 完整执行见 Ch 11。

## 异常模型与 NVIC

前 16 项是内核异常，之后是外设中断 IRQ0、IRQ1……：

| 异常号 | 名称 | 用途 |
|---|---|---|
| 1 | Reset | 上电/复位，读向量表第 0/1 项装载 MSP/PC |
| 2 | NMI | 不可屏蔽中断（看门狗、时钟安全、掉电预警） |
| 3 | HardFault | 未使能的 fault 或升级后的 fault |
| 4–6 | MemManage / BusFault / UsageFault | MPU 违规 / 总线错误 / 非法指令或未对齐 |
| 11 | SVCall | 系统调用；RTOS 用 `SVC` 启动任务或请求服务 |
| 14 | PendSV | 可悬起的系统异常，RTOS 用于上下文切换 |
| 15 | SysTick | 系统节拍定时器 |
| 16+N | IRQn | NVIC 管理的外设中断 |

NVIC 优先级字段是 8 位，芯片只实现高 N 位（常见 3–4 位）。实现 4 位时有 16 级，`0x00` 最高、`0xA0` 为级别 10：

```
8-bit priority field:  [ 高 4 位有效 ][ 低 4 位读回 0 ]
level 0 = 0x00（最高） ... level 4 = 0x40 ... level 10 = 0xA0（较低）
```

抢占规则：新中断优先级数值 **严格小于** 当前活动异常时才抢占；相同优先级不互相抢占。`PRIMASK=1` 屏蔽所有可配置中断；`BASEPRI` 只屏蔽数值 ≥ 阈值的中断，适合只挡低优先级中断的短临界区。Cortex-M3/M4/M7 的 `AIRCR.PRIGROUP` 把优先级位拆成“抢占优先级 + 子优先级”，子优先级不参与抢占；M0/M0+ 不支持优先级分组。

注意方向：NVIC 是 **0 最高**；FreeRTOS 与 AUTOSAR OS 的任务优先级是 **数字越大越高**。上下文切换时不要直接比数字。

### 异常进入与返回
以 Cortex-M3/M4 为例（典型值，随等待状态变化）：

1. 完成当前指令到可接受边界，硬件把 8 个字压到当前栈：`R0 R1 R2 R3 R12 LR PC xPSR`（32 B）；8 字节对齐需要填充时，xPSR bit9 记录填充字。
2. 若 FPU 活跃（CONTROL.FPCA=1），再压 18 个字：`S0–S15`、`FPSCR`、保留字（共 104 B）；惰性压栈只在真正用到 FPU 时发生。
3. 从 `VTOR + 4×异常号` 取 handler 地址装入 PC；LR 写入 `EXC_RETURN`（`0xFFFFFFF9`=返回 Thread/MSP，`0xFFFFFFFD`=返回 Thread/PSP）；更新 IPSR、置 active、清 pending。
4. 返回时执行 `BX LR`：若还有可抢占的 pending 异常，硬件**不弹栈再压栈**，直接进下一个 ISR（尾链，约 6 周期）；若压栈期间来了更高优先级中断，改为先服务它（late arrival）。

典型延迟：Cortex-M3/M4 无等待状态约 12 周期进入、10 周期返回。xPSR 与 LR 的压栈保证 ISR 改条件码不破坏被中断代码，返回地址可恢复。

## 双栈：MSP 与 PSP

- **MSP**：复位默认栈；Handler mode 永远用 MSP；内核与主循环通常也用 MSP。
- **PSP**：Thread mode 在 `CONTROL.SPSEL=1` 时使用；RTOS 给每个任务分配独立栈，任务运行时切到 PSP。

```
Thread privileged ── CONTROL.SPSEL=0 ──► MSP
Thread task       ── CONTROL.SPSEL=1 ──► PSP  ← 每任务独立栈
Handler (ISR/OS)  ── 固定 ────────────► MSP  ← 中断永远用 MSP
```

任务切换时，RTOS 保存当前任务的 R4–R11 与 PSP，把下一任务的 PSP 恢复；异常返回时硬件从新 PSP 弹出 R0–R3、R12、LR、PC、xPSR。栈是**满递减**：`_estack` 指向 RAM 顶端，压栈时 SP 减小；AAPCS 要求公共接口 8 字节对齐，异常入口也保持 8 字节对齐。估算任务栈时要把嵌套异常帧（32 B 或 104 B）和 ISR 局部变量算进去，不能只看任务函数局部变量。

## 特权级与 MPU

- Handler mode 永远是特权级；Thread mode 由 `CONTROL.nPRIV` 决定（0 特权，1 非特权）。
- 非特权代码不能访问 PPB（NVIC/SCB/MPU 寄存器）、不能执行 `CPSID`/`MSR` 等系统指令，但可访问 MPU 允许的内存。
- 进入非特权模式通常用 `SVC` 让内核代劳；RTOS 可把任务放进非特权模式并用 MPU 限制其 RAM 区间，近似“用户态沙箱”。

MPU 是区域模型，不是页表：

| 字段 | 含义 |
|---|---|
| BASE / SIZE | 区域基址按大小对齐；大小是 2 的幂，最小 32 字节（ARMv7-M 典型） |
| AP | 特权/非特权、只读/读写/不可访问 |
| XN | Execute Never，禁止取指 |
| TEX/S/C/B | 内存属性：Normal / Device 与 cache 策略 |
| SRD | 8 个子区域禁用位（子区域为区域大小的 1/8） |
| PRIVDEFENA | 未命中区域时，特权访问是否走默认背景映射 |
| ENABLE | MPU 总开关 |

ARMv7-M 典型实现 8 个区域（Cortex-M7 可到 16 个），ARMv8-M 可配置更多。违规访问触发 **MemManage fault**；MPU 或该 fault 未使能时升级为 HardFault。典型配置：

```
Region 0: 0x00000000..0x0007FFFF  Flash  RO  XN=0  特权/非特权只读
Region 1: 0x20000000..0x2000FFFF  SRAM   RW  XN=1  特权读写，非特权只读
Region 2: 0x20010000..0x2001FFFF  任务栈 RW  XN=1  非特权读写
Region 3: 0x40000000..0x4000FFFF  外设   RW  XN=1  仅特权
Region 4: 0xE0000000..0xE00FFFFF  PPB    RW  XN=1  仅特权（默认背景）
```

MPU 只阻止访问，不提供虚拟地址、分页、按需映射或写时复制；Cortex-M 没有地址翻译。

## 从 Linux 迁移：概念对照

| Linux 概念 | Cortex-M / RTOS 对应 | 关键差异 |
|---|---|---|
| 进程虚拟地址空间 | 扁平物理地址 + MPU 区域 | 无分页/地址翻译；MPU 粗粒度权限 |
| 用户态 / 内核态 | Thread 非特权 / 特权 / Handler | Handler 永远特权；非特权可用 SVC |
| 缺页 / SIGSEGV | MemManage / BusFault / UsageFault / HardFault | 无内核兜底；HardFault 常需现场转储 |
| 内核栈 / 用户栈 | MSP / PSP（每任务） | 中断自动用 MSP，任务用 PSP |
| 中断顶半部 / 底半部 | ISR / 主循环或 RTOS 任务延迟处理 | 无 tasklet/workqueue 通用层 |
| spinlock | 关中断临界区 / `LDREX/STREX` / RTOS mutex | 单核裸机无 SMP 锁语义 |
| `readl()` / `writel()` | 直接访问 `volatile` 结构体 / CMSIS 封装 | 无 `ioremap`，外设地址固定 |
| DMA-API | 显式 cache clean/invalidate + barrier | Cortex-M7 的 D-cache 通常不与 DMA 一致 |

## Cortex-M、Cortex-R 与 Cortex-A 对比

| 维度 | Cortex-M | Cortex-R | Cortex-A |
|---|---|---|---|
| 定位 | 微控制器、深嵌入、低功耗 | 硬实时、安全关键、汽车/存储 | 应用处理器、复杂 OS |
| 指令集 | Thumb-2（只有 Thumb） | ARM + Thumb-2 | ARM64 / AArch32 |
| 内存保护 | MPU（区域） | MPU（部分有 MMU 选项） | MMU（页表、虚拟内存） |
| 缓存 | 多数无 cache（M7 有 I/D cache） | cache + TCM | 多级 cache，乱序/多核 |
| 中断控制器 | NVIC（固定向量表） | GIC 或厂商 VIC | GIC（多核、SGI/PPI/SPI、虚拟化） |
| 确定性 | 高，异常延迟易估算 | 高，TCM 零等待 | 一般，为吞吐优化 |
| 功能安全 | lockstep 少见 | 双核 lockstep、ECC、parity 常见 | 取决于 SoC，有 split-lock |
| 典型软件 | 裸机、FreeRTOS、AUTOSAR OS | AUTOSAR OS、安全 RTOS、裸机 | Linux、Android、Hypervisor |
| 本课角色 | 雷达 ECU 控制/采集核 | 雷达 SoC 安全实时核 | ADAS 域控 Linux SoC |

Cortex-R 的要点：

- **TCM（Tightly Coupled Memory）**：紧耦合 SRAM，绕过 cache，延迟固定；常用于向量、关键 ISR、DMA buffer 或锁步检查数据。
- **Lockstep**：两个核跑同一指令流并比较输出，不一致时进 fault/安全状态；R5/R7/R8/R52 支持 split-lock。TCM/cache/总线常配 ECC/parity，属 ISO 26262 常见要求。
- **GIC**：多核中断分发，支持 SGI（核间软件中断）、PPI（私有外设中断）、SPI（共享外设中断），带 priority/affinity；编程模型是读 IAR 取中断号、写 EOIR 结束，而非 NVIC 的固定向量表。

Cortex-A 的 MMU、多级 cache、乱序、多核与虚拟化支撑 Linux 生态，但中断延迟、cache 行为与调度抖动难以做硬实时保证。雷达 SoC 通常把安全实时控制放在 Cortex-R/M 或 lockstep 核，把感知后处理、诊断和通信放在 Cortex-A 或 DSP/HWA。

## 底层机制：它是怎么运作的？

### 异常响应链路
```
外设中断线拉高 → NVIC 置 pending（若未屏蔽）
   │
   ├─ 优先级高于当前活动？ ──否──► 等待
   │ 是
   ▼
硬件压栈（MSP/PSP）→ 取向量表[VTOR + 4×异常号] → PC
   │
   ▼
ISR 执行（可被更高优先级嵌套）
   │
   ▼
BX LR / EXC_RETURN
   ├─ 有可抢占 pending？ ──是──► 尾链：不弹栈直接进下一个 ISR
   └─ 否 ──► 弹出 8/26 字，恢复 xPSR/PC/SP
```

### 优先级与活动状态
NVIC 为每个中断维护 pending 和 active：到来置 pending；开始执行置 active、清 pending；结束清 active。若同一中断在 active 期间再次到来，pending 再置位，当前 ISR 返回后会再次进入（同优先级不嵌套自己）。所以 ISR 必须清外设中断源，否则外设线一直有效，退出后立刻重入。

### MPU 权限检查与故障
每次取指/数据访问都匹配 MPU 区域，检查 AP 与 XN；不命中时看 `PRIVDEFENA` 与当前特权级。违规产生 MemManage fault；若 fault 处理程序自身违规或未使能，升级为 HardFault。HardFault 中读 `SCB->CFSR`、`HFSR`、`MMFAR`、`BFAR` 可区分 MPU、总线与用法错误——这是现场定位第一步。

### 总线接口
Cortex-M 把取指（I-Code）、代码区数据（D-Code）、SRAM/外设/PPB（System）分总线，取指与数据访问可并行。这解释了 Flash 放代码/常量、SRAM 放变量与外设 0x40000000 的布局为何同时影响性能与正确性。M7 的 D-cache 只缓存数据，指令走 I-cache；DMA 绕过 D-cache 的一致性问题见 Ch 14。

## 对比与取舍表

| 选择 | 优点 | 代价 / 边界 |
|---|---|---|
| 单栈（只用 MSP） | 简单，裸机足够 | RTOS 无法隔离任务栈；溢出易踩数据 |
| 双栈（MSP+PSP） | 任务栈独立，ISR 用 MSP | 需正确设置 CONTROL/PendSV/SVC，调试复杂 |
| 特权 Thread mode | 直接访问外设，代码简单 | 任务 bug 可破坏内核/外设 |
| 非特权 Thread + MPU | 任务隔离、限制越权 | 需 SVC 代理、MPU 区域规划、fault 处理 |
| Cortex-M | 低延迟、低成本、易用 | 无 MMU，地址空间小，难跑 Linux |
| Cortex-R | 硬实时 + cache/TCM + lockstep/ECC | 更复杂，功耗/成本高，生态偏 AUTOSAR |
| Cortex-A | 生态丰富、Linux、多核 | 硬实时难保证，启动链与软件栈复杂 |

## 踩雷集锦

1. **错误直觉**：“Cortex-M 和 Linux 一样靠 MMU 隔离进程，非法地址会缺页。”  
   **正确认识**：Cortex-M 无 MMU，只有 MPU 区域权限；违规走 MemManage/HardFault，没有内核修页表。非特权隔离需要 MPU + SVC。
2. **错误直觉**：“中断优先级数字越大越高，和 FreeRTOS 任务一样。”  
   **正确认识**：NVIC 是 **0 最高**；FreeRTOS/AUTOSAR OS 任务通常是数字越大越高。混用会让高优先级 ISR 被低优先级抢占。
3. **错误直觉**：“向量表里直接写 `0x0800006c` 就行。”  
   **正确认识**：Thumb 地址 bit0 必须为 1，正确值是 `0x0800006d`，硬件从偶数地址 `0x0800006c` 取指；bit0=0 触发 INVSTATE。
4. **错误直觉**：“Handler 和 Thread 共用一个栈，按函数局部变量算任务栈就够。”  
   **正确认识**：Handler 永远用 MSP，任务用 PSP；嵌套异常帧、FPU 帧（32/104 B）与 ISR 局部变量都要进栈预算。
5. **错误直觉**：“Cortex-M 没 cache，DMA 和内存天然一致。”  
   **正确认识**：M3/M4 通常无 cache，但 M7 有 D-cache；DMA 绕过 cache，必须 clean/invalidate + barrier（Ch 14）。无 cache 时编译器重排同样会破坏可见性。

## 进阶：再往深一层

- **ARMv8-M TrustZone**：安全/非安全状态、SAU、安全异常；密钥与校准数据放安全世界，普通任务在非安全世界。
- **Helium（MVE）与 DSP**：Cortex-M55/M85 的向量扩展适合滤波/FFT 前处理；PMU/ETM/ITM 提供周期计数与异常跟踪。
- **Cortex-R52 split-lock**：启动时由 fuse 选择锁步或独立双核；注意双核中断路由与 TCM 复制。
- **内存属性**：MPU 把 DMA buffer 设为 Normal non-cacheable 或 Device；Device 内存的 gather/reorder/early-write 影响外设寄存器顺序。

## 动手练习

1. 在 `code/10_cortex_m_regs.c` 里把 `prio_bits` 改为 3，重新算 `encode_prio(10,3)` 得到什么？为什么输入 10 会溢出字段？
2. 画一个 3 层嵌套异常栈：main → UART ISR → DMA ISR → HardFault。无 FPU、每层 ISR 局部变量 48 B，计算 MSP 至少需要多少字节；FPU 活跃时增加多少？
3. 用 `clang --target=armv7m-none-eabi -mcpu=cortex-m4` 编译并反汇编 `cpsid i`、`mrs`、`msr`；再把 `mrs %0, msp` 改成 `mrs %0, control`，确认是否合法。

<details>
<summary>参考思路（先自己算再看）</summary>

- `encode_prio(10,3)` 计算 `10 << 5 = 320`，截断为 8 位得 `0x40`（level 2）；3 位只能表示 0–7，应先做范围检查。
- 3 层异常帧 3×32=96 B；ISR 局部 3×48=144 B；无 FPU 共 240 B。FPU 每层多 104 B，共 312 B，合计 552 B，再加对齐/调用链余量。
- `mrs %0, control` 合法；特权模式可读，非特权模式读会 fault。

</details>

## 本章重点整理

- Cortex-M 只有 Thumb/Thumb-2；函数指针与向量表地址 bit0=1。
- 异常帧默认 8 字（32 B），FPU 活跃 26 字（104 B），8 字节对齐；`EXC_RETURN` 决定返回模式与栈。
- NVIC 优先级 0 最高；支持抢占、尾链、late arrival；M0/M0+ 无优先级分组。
- MSP 供 Handler/内核，PSP 供任务；RTOS 通过 PendSV/SVC 切换。
- Cortex-M 无 MMU；MPU 是区域权限检查，违规进 MemManage/HardFault。
- Cortex-R 用 TCM、ECC、lockstep、GIC 做硬实时/安全；Cortex-A 用 MMU、cache、多核跑 Linux。
- 迁移时逐项翻译：虚拟内存→MPU、进程→任务、IRQ 框架→NVIC、spinlock→临界区、DMA-API→显式 cache 维护。

## 自我检核

- [ ] 不看笔记，能说出异常进入时硬件压栈的 8 个寄存器，以及 FPU 活跃时多压哪些寄存器。
- [ ] 能解释为什么向量表第 0 项是 MSP 而不是函数，以及为什么函数地址最低位是 1。
- [ ] 能画出 MSP/PSP 在 Thread mode、Handler mode、RTOS 任务切换中的使用关系。
- [ ] 能说出 NVIC 优先级数值方向，并解释 PRIMASK、BASEPRI、FAULTMASK 的区别。
- [ ] 能不用翻书解释 MPU 与 Linux MMU 的三个本质区别（无地址翻译、区域粒度、无缺页）。
- [ ] 能给面试官讲清楚 Cortex-M、Cortex-R、Cortex-A 各自适合雷达 ECU 的哪一层，以及为什么。
- [ ] 能估算一个 2 层嵌套、带 FPU 的 ISR 栈需求，并说明还缺哪些余量。

## 延伸阅读

1. **ARMv7-M Architecture Reference Manual（ARM DDI 0403）**：读 Part A 的 Programmers' Model（寄存器、异常、PRIMASK/BASEPRI）与 Part B 的 System Address Map、MPU、NVIC 章节。它是寄存器位与异常行为的权威来源，配 `SCB->CFSR` 位定义做故障定位。前提：能读 ARM 汇编与寄存器表。
2. **《The Definitive Guide to ARM Cortex-M3 and Cortex-M4 Processors》— Joseph Yiu（第 3 版，2013）**：读异常模型、NVIC、MPU、启动与 RTOS 集成几章。比规范易读，把本章机制串成工程实践；部分外设示例是旧型号，概念仍适用。
3. **《ARM Cortex-M7 Processor Technical Reference Manual》（ARM DDI 0489）**：读 cache、TCM、ECC、异常与总线接口章节。解释 M7 实时性为何更依赖 cache 布局，是 Ch 14 的基础。
4. **《Cortex-R52 Processor Technical Reference Manual》与《Cortex-R Series Programmer's Guide》**：读 TCM、lockstep、GIC、ECC 与中断路由。理解雷达 SoC 安全实时核与 Cortex-M 的差异，尤其是 split-lock。
5. **《Cortex-A Series Programmer's Guide》（ARM DEN0013）**：读 MMU、cache、异常级别与 GIC 概览。把 Cortex-A 的虚拟内存/中断模型与 Cortex-M 对照，面向 ADAS 域控方向。

下一章从“上电第一刻”开始：向量表如何被链接脚本放到 Flash、`Reset_Handler` 如何把 `.data` 从 Flash 拷到 SRAM 并把 `.bss` 清零。

→ [Ch 11 启动代码与链接脚本](./11-boot-and-linker.md)
