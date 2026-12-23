# Ch 13 — 中断与 ISR

> **目标**：掌握 Cortex-M 异常进入/退出与硬件压栈、NVIC 优先级与抢占、中断延迟与抖动、ISR 编写规则、deferred work 与 SPSC 环形缓冲、可重入与临界区、栈估算；用 host 模拟验证抢占、延迟统计、环形缓冲溢出与栈高水位。

> **环境**：Linux x86_64，`gcc 15.2.0`（`-std=c11 -O2`）。`code/13_irq_sim.c` 实测；Cortex-M 异常周期、FPU 压栈、NVIC 寄存器行为来自 ARMv7-M 架构规范，**QEMU/真机执行未实测**（本章 ISR 行为由 host 模型验证；本机 QEMU 仅用于 Ch 11 启动验证）。GIC 部分为与 Cortex-A/R 的对照，**源码依据**为 ARM GIC 规范。

## 为什么需要这个？

雷达 ECU 的实时性往往由中断链路决定：ADC/DMA 半满与全满、chirp 定时器、CAN RX、SPI 配置完成、看门狗预警、故障引脚。中断处理慢 20 微秒，可能让下一帧采样溢出；ISR 里多等一个标志，可能让 CAN 报文错过 deadline。Linux 的顶半部/底半部、`request_irq`、NAPI、workqueue 经验能帮你理解分层，但 Cortex-M 有几个硬约束不同：

- 没有内核线程和调度器兜底；ISR 直接跑在 Handler mode，用 MSP。
- 硬件自动压栈，栈深由嵌套层数 × 帧大小 + ISR 局部变量决定，溢出就踩内存。
- NVIC 是固定向量表，优先级数字 0 最高；同优先级不抢占。
- 临界区靠 `PRIMASK/BASEPRI` 或 `LDREX/STREX`，没有自旋锁/睡眠锁。
- ISR 不能阻塞、不能 `printf`/`malloc`、不能等慢外设；重活必须 deferred。

这章把“ISR 为什么必须短”从口号变成可计算的延迟、栈和并发规则。

## 先建立直觉

看一条典型抢占时间线：主循环运行时 UART 中断到来，正在执行的 UART ISR 又被更高优先级的 DMA 中断抢占：

```
时间 →
main   ──┬──────────────┬──────────────
         │ UART IRQ     │  (UART ISR 继续)
         └──► UART ISR ──┼─┐
                          │ │ DMA IRQ（更高优先级）抢占
                          │ └──► DMA ISR ──┐
                          │                 │ 返回 UART
                          ◄─────────────────┘
```

- UART ISR 被抢占时，硬件再压一个异常帧到 MSP；DMA ISR 用更深的栈。
- DMA ISR 返回后，UART ISR 从断点继续，不需要软件保存 R0–R3/R12/LR/PC/xPSR。
- 如果 UART 与 DMA 共享全局数据，必须保证 ISR 之间可重入/原子；同优先级或嵌套都可能是竞态来源。

另一种常见结构是 **ISR 只搬数据，主循环做重活**：

```
外设 ──► ISR ──► SPSC ring buffer ──► main / RTOS task
          │         (head/tail)          │
          └─ 清中断源、记录时间戳         └─ 解析、滤波、打包、发 CAN
```

ISR 里不做解析/浮点/打印，只做“把事件或字节放进队列 + 清中断”；deferred work 在 Thread mode 处理。这样 ISR 时间可预测，也避免阻塞高优先级中断。

## 底层机制：它是怎么运作的？
### 异常进入与退出
1. 当前指令完成到可接受边界；若当前在 Thread mode 用 PSP，则压到 PSP；在 Handler mode 则压到 MSP。
2. 硬件压 8 字：`R0 R1 R2 R3 R12 LR PC xPSR`（32 B）；8 字节对齐需要填充时，xPSR bit9 标记。FPU 活跃时再压 18 字（`S0–S15`、`FPSCR`、保留字），共 104 B，惰性压栈。
3. 从 `VTOR + 4×异常号` 取 handler 地址；LR 写入 `EXC_RETURN`；更新 IPSR、置 active、清 pending。
4. ISR 执行；返回时 `BX LR` 弹出帧。若返回时有可抢占的 pending 异常，硬件尾链（约 6 周期）直接进下一个 ISR，不弹栈再压栈；压栈期间更高优先级到来则 late arrival。

Cortex-M3/M4 典型进入延迟约 12 周期、返回约 10 周期（无等待状态，随实现与 flash wait state 变化）。这些数字只覆盖“中断线有效到 ISR 首条指令”，不包括：

- 当前指令剩余执行时间（最长指令、除法、flash 等待、cache miss）；
- 之前已经关中断的临界区（`PRIMASK`/`BASEPRI`）；
- 更高优先级 ISR 的执行时间；
- 总线/DMA 争用造成的额外等待。

## NVIC 优先级、抢占与屏蔽

- 优先级字段 8 位，高 N 位有效（常见 3–4 位）；**数值越小越高**。
- 新中断只有在优先级 **严格小于** 当前活动异常（或当前无活动）时才抢占；同优先级等待当前 ISR 结束。
- `AIRCR.PRIGROUP` 把有效位拆成抢占优先级 + 子优先级；子优先级只决定同抢占级内的排队顺序，不抢占。M0/M0+ 没有该分组。
- `PRIMASK=1` 屏蔽所有可配置中断（NMI/HardFault 除外）；`BASEPRI=x` 只屏蔽数值 ≥ x 的中断；`FAULTMASK=1` 连 HardFault 也屏蔽（NMI 除外）。
- NVIC 每中断有 pending/active 位；active 期间再次到来只置 pending，当前 ISR 返回后再进入（同优先级不嵌套自己）。所以**必须清外设中断源**，否则退出后立刻重入。

```
优先级数值：0（最高） ... 4 ... 8 ... 15（最低）
BASEPRI=8：屏蔽 8..15，允许 0..7 抢占
PRIMASK=1：全部可配置中断都屏蔽
```

## ISR 规则

把 ISR 当成“内核最底层的实时回调”，规则围绕可预测性：

- **短**：只做必要的最小动作；把解析、浮点、格式化、协议状态机放 deferred。
- **不阻塞**：不等待外设/队列/信号量/延时；没有“睡眠”概念，忙等会拖住所有低优先级中断。
- **不 `printf`/日志**：stdio 可能拿锁、用堆、格式化耗时，且可能被重入；调试用环形缓冲/GPIO/ITM（Ch 17）。
- **不 `malloc/free`**：堆管理器通常非可重入，且时间不确定；用静态池/预分配。
- **共享标志用 `volatile`**：主循环轮询的 `bool` 不加 `volatile`，`-O2` 会提升/删除 load（与 Ch 12 的 `bad_poll` 同一机制）。
- **清中断源**：按 TRM 的顺序清外设 flag/写 W1C；先读状态再清还是先清再读，取决于是否会在处理期间产生新事件。最好“读数据寄存器自动清”或“先清 pending 再处理”，并在代码注释写清。
- **只碰自己的数据**：SPSC 队列用单写者/单读者；共享计数器用原子/临界区；不要从 ISR 调用非重入库函数。
- **返回前检查是否需要重调度**：RTOS 里用 `xQueueSendFromISR`/`portYIELD_FROM_ISR`，不要直接调阻塞 API。

## Deferred work 与 SPSC 环形缓冲

Host 模拟 `code/13_irq_sim.c` 实现了单生产者（ISR）/单消费者（main）环形缓冲：

```c
#define RB_SIZE 8u
#define RB_MASK (RB_SIZE - 1u)

typedef struct {
    uint16_t data[RB_SIZE];
    volatile uint32_t head; /* ISR 写 */
    volatile uint32_t tail; /* main 读 */
    uint32_t dropped;
} RingBuf;

static int rb_push(RingBuf *rb, uint16_t v) {
    uint32_t head = rb->head;
    uint32_t next = (head + 1u) & RB_MASK;
    if (next == rb->tail) { rb->dropped++; return 0; }  /* 满：丢新数据 */
    rb->data[head] = v;
    __atomic_thread_fence(__ATOMIC_RELEASE);            /* 发布 data 后再发布 head */
    rb->head = next;
    return 1;
}

static int rb_pop(RingBuf *rb, uint16_t *out) {
    uint32_t tail = rb->tail;
    if (tail == rb->head) return 0;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);            /* 读 head 后再读 data */
    *out = rb->data[tail];
    rb->tail = (tail + 1u) & RB_MASK;
    return 1;
}
```

为什么容量是 7 而不是 8：`head == tail` 表示空，`next == tail` 表示满，必须留一个空槽区分；若想利用全部 8 个槽，需要额外 `count` 或 mirror 位。溢出策略要明确：丢新数据并计数（实时控制常用）、覆盖最旧数据（日志常用）或背压（慢速链路）。

SPSC 的正确性依赖：

- 只有一个生产者写 `head`、一个消费者写 `tail`；多生产者/多消费者需要锁或原子队列。
- 数据先写、`head` 后发布；消费者先读 `head`、再读数据；release/acquire 防止编译器/CPU 重排（ARM 上对应 `DMB`）。
- `head`/`tail` 的读写本身在 Cortex-M 上 32 位对齐访问是原子的；若用 16 位或位域要确认总线原子性。
- main 侧把 `rb_pop` 放在 deferred 循环里批量处理；ISR 只 push + 清中断。

## 可重入、临界区与栈估算

### 可重入与临界区

- 同一异常在 active 时不会被自己抢占；但**不同优先级 ISR 可以嵌套**，共享函数/数据必须可重入或受保护。
- 共享状态若在 ISR 与 main 间读写，main 侧改多字段时要关中断或使用原子/队列协议；单字段 `uint32_t` 赋值在 Cortex-M 上是原子的，但 `+=`/结构体更新不是。
- 临界区尽量短：只包住“读-改-写”或“队列索引更新”，不要在里面等待外设、`printf`、调用可能阻塞的函数。
- 选择屏蔽范围：`PRIMASK` 影响所有中断（延迟最大）；`BASEPRI` 只挡低优先级（推荐给 RTOS 内核/高频控制）；`LDREX/STREX` 做无锁更新但要注意异常/ABORT 导致重试。
- 临界区里不能调用可能触发 fault 的代码；fault 处理程序会继承屏蔽状态，调试信息可能丢失。

### 栈估算

Cortex-M 的栈有多个消费方：

```
最坏栈 = 当前上下文局部变量/调用链
       + 每层嵌套异常帧 (32 B，或 FPU 104 B)
       + 每层 ISR 局部变量与 callee-saved 寄存器
       + RTOS 任务切换保存的 R4-R11/FPU 上下文
       + 对齐填充 (8 B)
```

`13_irq_sim.c` 用“栈 painting”模拟：先填 `0xA5`，逐层压入 frame/local/FPU，再扫描首个被改写的字节得到 high-water：

```c
memset(stack, 0xA5, sizeof(stack));    /* 1024 B，0xA5=未使用 */
size_t sp = sizeof(stack);
/* 依次 push: main locals 96, UART frame 32, UART locals 48,
   DMA frame 32, DMA locals 80, FPU lazy frame 104 */
sp -= bytes; memset(stack + sp, 0x11, bytes);
size_t first_used = 0;
while (first_used < sizeof(stack) && stack[first_used] == 0xA5) first_used++;
printf("high-water = %zu B, headroom = %zu B",
       sizeof(stack) - first_used, first_used);
```

实测：`high-water = 392 B, headroom = 632 B`（1024 B 栈）。注意 FPU 帧的 104 B 只在 FPU 上下文活跃时压栈，但如果高优先级 ISR 用了浮点，最坏情况必须算上；RTOS 任务还用 PSP 自己的栈，MSP 上的中断嵌套会叠加。

实践建议：给每个任务/中断留 30–50% 余量；用 `uxTaskGetStackHighWaterMark`（FreeRTOS）或 painting 定期检查；MPU 在栈底设 guard region；开启编译器的栈使用报告（`-fstack-usage`）辅助估算，但中断嵌套要手工加。

## Host 模拟：抢占、延迟与 jitter

`13_irq_sim.c` 用逐周期模型模拟 4 个中断（DMA 优先级 2、UART 5、CAN 8、SysTick 15）和一段 `PRIMASK` 临界区（t=34..43）：

```bash
gcc -std=c11 -O2 -Wall -Wextra -o /tmp/13_irq_sim \
  embedded/mmwave_radar/code/13_irq_sim.c
/tmp/13_irq_sim
```

实测输出（节选）：

```text
== SPSC ring buffer (size=8, usable=7) ==
burst 10 with no drain: dropped=3 (capacity reserves one slot)
drained: 0 1 2 3 4 5 6
two bursts of 4 with drain between: dropped=0

== preemptive timeline ('.'=main, D/U/C/S=ISR), mask=34..43 ==
t:      0         10        20        30        40        50        60
        .....UUUDDDDUUUCCCCCUUDDDDUUUUCCCCC.........DDDUUCC.....SS......

job irq      arr  start  finish  lat  resp
  1 UART       5     5     15    0   10
  2 DMA        8     8     12    0    4
  3 CAN       10    15     20    5   10
  4 UART      20     20     30    0   10
  5 DMA       22     22     26    0    4
  6 CAN       28     30     35    2    7
  7 UART      35     47     49   12   14
  8 DMA       36     44     47    8   11
  9 CAN       46     49     51    3    5
 10 SYSTICK   56     56     58    0    2

per-IRQ latency (cycles): irq  n  min  avg  max  jitter  worst_resp
  DMA      3    0   2.7    8    8      11
  UART     3    0   4.0   12   12      14
  CAN      3    2   3.3    5    3      10
  SYSTICK  1    0   0.0    0    0       2
```

读法：

- `D`（DMA）在 UART ISR 执行中抢占（t=8）；`C`（CAN）虽先到（t=10）但优先级低，只能等 DMA 与 UART 都让出 CPU。
- t=35 的 UART 到达时处于 `PRIMASK` 临界区（34..43），延迟 12 周期；t=36 的 DMA 延迟 8 周期。UART 的平均延迟 4.0 周期，但 max=12、jitter=12——**平均延迟掩盖了最坏情况**。
- 延迟定义为 `start - arrival`；`response = finish - arrival` 还包含 ISR 自身执行和被抢占时间。硬实时看 deadline 是否满足，不能只看平均值。

## NVIC 与 GIC 对照

| 维度 | NVIC（Cortex-M） | GIC（Cortex-A/R，如 GICv2/v3） |
|---|---|---|
| 向量方式 | 固定向量表，异常号 → 表项 | 读 IAR/ICC_IAR 取中断号，再跳软件分派 |
| 优先级 | 8 位字段，实现 N 位；0 最高 | 优先级字段，0 最高，可配置二进制点 |
| 中断类型 | 内核异常 + 外设 IRQ | SGI（核间）、PPI（私有）、SPI（共享） |
| 多核 | 通常单核 MCU | distributor 路由 affinity，支持多核 |
| 结束处理 | 异常返回自动清 active | 必须写 EOIR/ICC_EOIR 结束中断 |
| 虚拟化 | 无（v8-M 有安全扩展） | 支持虚拟中断（GICv2/v3） |
| 典型软件 | 裸机/FreeRTOS/AUTOSAR OS | Linux irqchip、Hypervisor |

对雷达 ECU 的启示：Cortex-M 的中断延迟容易算、软件层薄；Cortex-R/A 的 GIC 支持多核与虚拟化，但多了一层“读 IAR→分派→写 EOIR”的软件开销和路由配置，延迟分析要包含 GIC 与分派代码。

## 对比与取舍表

| 方案 | 优点 | 代价 / 边界 |
|---|---|---|
| 轮询（polling） | 实现简单、无并发 | 占 CPU；响应取决于轮询周期；高频事件易丢 |
| 中断 + ISR 直接处理 | 响应快、代码集中 | ISR 长会阻塞其他中断；复杂逻辑难维护 |
| 中断 + 主循环 deferred | ISR 短，主循环批量处理 | 主循环延迟决定最坏处理延迟；需队列 |
| 中断 + RTOS 任务 | 优先级/阻塞/同步完善 | 任务切换开销；需栈与 WCET 分析（Ch 15） |
| 单标志（`volatile bool`） | 极简 | 只能表达“有新事件”，会合并/丢事件 |
| SPSC 环形缓冲 | 无锁、可存多个事件、可统计溢出 | 容量有限；多生产者需锁；缓存行伪共享 |
| `PRIMASK` 临界区 | 简单，屏蔽一切 | 影响所有中断，增加延迟抖动 |
| `BASEPRI` 临界区 | 只挡低优先级，保高优先级 | 需规划优先级；0 表示不屏蔽 |
| 栈 painting/高水位 | 低成本、能发现趋势 | 只能看到已发生的最大使用；最坏嵌套需另算 |

## 踩雷集锦

1. **错误直觉**：“ISR 里忙等外设标志没关系，反正中断优先级高。”  
   **正确认识**：忙等期间同/低优先级中断全被挡住，高优先级还可能抢占；如果等的是另一个 ISR 置的标志，直接死锁。ISR 不等待，改为状态机/deferred。
2. **错误直觉**：“`bool flag` 主循环轮询就会看到 ISR 置位。”  
   **正确认识**：非 `volatile` 的 `flag` 在 `-O2` 下被提升到循环外（与 Ch 12 `bad_poll` 同机制），循环永不退出。用 `volatile` + 原子/屏障，必要时 `__atomic_load_n`。
3. **错误直觉**：“ISR 里可以直接 `printf`/`malloc`，方便调试。”  
   **正确认识**：stdio/heap 可能拿锁、不可重入、耗时且不可预测；ISR 里调用会拖垮实时性，甚至与被中断的 main 死锁。用环形日志、ITM 或 deferred task。
4. **错误直觉**：“优先级越高越安全，所有中断都设最高优先级。”  
   **正确认识**：全部同优先级意味着不能抢占，长 ISR 会挡住紧急事件；优先级反转会在“高优先级等低优先级资源”时出现。按 deadline/紧急度分配，短而高的中断优先。
5. **错误直觉**：“退出 ISR 前忘了清外设中断标志，最多多进一次。”  
   **正确认识**：外设线持续有效会立刻重入，形成 livelock，main 永远得不到 CPU；W1C/读数据寄存器清标志必须按 TRM 做，并检查清除后是否还有 pending 源。

## 进阶：再往深一层

- **尾链与 late arrival**：连续中断时硬件省去弹栈/压栈；用 GPIO 翻转 + 逻辑分析仪测“中断线到 ISR 首条指令”的真实延迟，比读手册更准。
- **中断延迟测量**：DWT->CYCCNT 或 SysTick 计数；注意测量代码本身会改变 cache/流水线，必要时在 ISR 入口打时间戳、在 deferred 里统计。
- **无锁与屏障**：SPSC 之外的多生产者队列、`LDREX/STREX`、`__atomic`；ARM `DMB` 与 C11 release/acquire 的映射。
- **RTOS 中断接入**：FreeRTOS `xQueueSendFromISR`、`portYIELD_FROM_ISR`、`configMAX_SYSCALL_INTERRUPT_PRIORITY`（BASEPRI 限制）；AUTOSAR OS 的 Category 1/2 ISR 与 `OsIf` 保护。
- **故障与调试**：HardFault 里读 `CFSR/HFSR/MMFAR/BFAR`、检查 EXC_RETURN 判断栈是 MSP 还是 PSP；用 ITM/SWO 输出而不占 UART。

## 动手练习

1. 修改 `code/13_irq_sim.c`，把 `RB_SIZE` 改成 16，观察 burst 10 是否还丢；再改成 4，看 usable 容量与丢弃数。解释为什么不是 `RB_SIZE-1` 之外的另一种满判据。
2. 把 `PRIMASK` 临界区从 34..43 改成 34..39，重新跑延迟统计；比较 UART 的 max/jitter，并解释为什么 DMA（更高优先级）在临界区打开后先于 UART 执行。
3. 在模拟里新增一个优先级 1 的 `FAULT` 中断在 t=36 到达，观察它如何插到 DMA（2）之前；估算最坏嵌套栈（每层 32 B + 局部变量）。
4. 写一个最小的 `volatile bool g_rx_ready` + 主循环轮询实验，分别用 `gcc -O2` 与 `-O0` 反汇编，确认非 volatile 版本被优化成死循环。

<details>
<summary>参考思路（先自己做再看）</summary>

1. `RB_SIZE=16` 可存 15，burst 10 不丢；`RB_SIZE=4` 可存 3，丢 7。满判据 `(head+1)&mask == tail` 必须留一个空槽区分空/满。
2. 临界区缩短后 UART 延迟下降；DMA 在 t=44 一解屏蔽就先运行，因为优先级 2 < 5；UART 等 DMA 结束。
3. FAULT 优先级 1 会在 t=36 抢占 DMA；嵌套栈 = main 局部 + 3 层异常帧 + 各层局部 +（若有 FPU）104 B。
4. 非 volatile 版本在 `-O2` 下会把 flag 的 load 提升/删除，循环只剩 `jmp`；加 `volatile` 后每次循环重新 load。

</details>

## 本章重点整理

- Cortex-M 异常进入硬件压 8 字（32 B），FPU 活跃 26 字（104 B）；返回用 `EXC_RETURN`，支持尾链与 late arrival。
- NVIC 优先级 0 最高，同优先级不抢占；active/pending 状态决定重入；必须清外设中断源。
- 延迟 = 指令完成 + 压栈/取向量 + 屏蔽时间 + 更高优先级 ISR + 总线等待；平均值不能替代最坏值/jitter。
- ISR 规则：短、不阻塞、不打印、不分配、共享标志 `volatile`、清标志、只做最小动作。
- deferred work 用 SPSC 环形缓冲/任务通知/RTOS 队列；SPSC 容量 N-1，靠 release/acquire 发布数据。
- 临界区用 `PRIMASK/BASEPRI` 或 `LDREX/STREX`；尽量短，只包住读-改-写，不等待外设。
- 栈估算 = 各层异常帧 + ISR 局部 + 调用链 + RTOS 上下文 + 对齐；用 painting/高水位/MPU guard 验证。
- NVIC 固定向量、单核、自动结束；GIC 读 IAR、多核路由、写 EOIR、支持虚拟化。

## 自我检核

- [ ] 能画出中断进入/退出时栈上的 8 个字顺序，并解释 xPSR bit9 与 FPU 26 字帧。
- [ ] 能解释为什么同优先级中断不能互相抢占，以及 active 期间再次到来会发生什么。
- [ ] 能说出至少 4 个中断延迟/抖动来源，并说明如何测量真实延迟而非只看手册。
- [ ] 能写出一个 SPSC 环形缓冲的 push/pop，并解释为什么容量少 1、release/acquire 放在哪里。
- [ ] 能解释 `volatile` 标志为什么必要，以及为什么它仍不够保证多字段共享数据的原子性。
- [ ] 能根据任务/ISR 嵌套预算估算 MSP 栈大小，并说出两种检测栈溢出的方法。
- [ ] 能对比 NVIC 与 GIC 的中断分派/结束流程，并解释对雷达 SoC（不同核）延迟分析的影响。

## 延伸阅读

1. **ARMv7-M Architecture Reference Manual（ARM DDI 0403）**：读 B1.5 Exception Model（进入/退出、EXC_RETURN、尾链、late arrival、FPU 压栈）与 B3.4 NVIC 寄存器。它是异常延迟与栈帧行为的权威依据；配合 `SCB->CFSR` 看 fault 状态。
2. **《The Definitive Guide to ARM Cortex-M3 and Cortex-M4 Processors》— Joseph Yiu（第 3 版，2013）**：读异常、NVIC、中断延迟与低功耗章节。补充向量表重定位、BASEPRI 与 RTOS 中断接入；书中示例可移植到本章模型。
3. **FreeRTOS 官方文档：Interrupt Management / Deferred Interrupt Processing**：读 `xQueueSendFromISR`、`portYIELD_FROM_ISR`、`configMAX_SYSCALL_INTERRUPT_PRIORITY` 与 binary semaphore 用法。把本章的“ISR + deferred”映射到真实 RTOS API。
4. **Linux kernel `Documentation/core-api/genericirq.rst` 与 LDD3 第 10 章 “Interrupt Handling”**：读顶半部/底半部、tasklet/workqueue、中断上下文限制。对照 Cortex-M ISR 规则，理解为什么内核也禁止在原子上下文睡眠。
5. **ARM GIC Architecture Specification（ARM IHI 0048，GICv2/v3）**：读 distributor/CPU interface、SGI/PPI/SPI、IAR/EOIR、优先级与路由。用于 Cortex-R/A 雷达 SoC 的中断规划，与 NVIC 模型对照。

下一章把中断与数据搬运结合：DMA 通道、ping-pong 双缓冲、cache clean/invalidate 与内存屏障。

→ [Ch 14 DMA 与 cache 一致性](./14-dma-and-cache-coherency.md)
