# Ch 15 — RTOS 与实时性

> **目标**：建立实时系统的基本量（任务、优先级、抢占、WCET、响应时间、抖动、CPU 利用率）；掌握 FreeRTOS 与 AUTOSAR OS 的任务/队列/信号量/互斥量/优先级继承差异；理解 rate-monotonic 调度、优先级反转、tickless、看门狗与栈溢出；用 Python 离散事件/逐 tick 模型验证 RMS、优先级反转与抖动。

> **环境**：Python 3.14.4（`.scratch/radar-env/bin/python`），`code/15_rtos_sched.py` 实测。FreeRTOS/AUTOSAR OS 的概念对照来自官方文档与规范（**源码/文档依据**，本机未跑真实 RTOS）；Cortex-M/FreeRTOS 的 QEMU 运行未实测（本机有 `qemu-system-arm`，但未构建真实 RTOS 镜像）。

## 为什么需要这个？

雷达 ECU 的软件不是“算得完就算完”，而是“每个 deadline 之前必须算完”：

- chirp 定时器要在精确时刻触发，不能因为一个日志任务迟到几毫秒；
- DMA 半满中断必须在下一半填满前处理完，否则丢采样；
- CAN 诊断响应有超时，UDS 会话有定时器；
- 看门狗必须在窗口内喂狗，又不能掩盖真的死锁；
- 功能安全要求能证明最坏情况下任务仍满足 deadline（WCET、干扰、栈）。

Linux 的 CFS 调度器和“平均延迟”经验在这里不够用：Linux 优化吞吐与公平，不承诺硬实时；裸机 superloop 简单但难以组织多个阻塞/异步任务；RTOS 提供优先级抢占与同步原语，但优先级反转、ISR 误用、栈溢出、看门狗饿死都会让系统在“平均看起来正常”时偶发失效。这章把实时性从“感觉很快”变成可计算、可模拟、可验证的工程量。

## 先建立直觉

先看一个抢占式时间线（数字越大优先级越高，单位 ms）：

```
时间 →  0    2    4    6    8   10   12   14   16   18
高 H    .    .    ██   ██
中 M    .    ████████████████████████████
低 L    ██████████████████
        ↑L 持锁          ↑H 等锁         ↑L 放锁
```

- 低优先级 L 持锁运行，中优先级 M 到达后抢占 L；
- 高优先级 H 到达后需要锁，只能等 L；但 L 又被 M 抢占，H 被间接阻塞——**优先级反转**；
- 没有继承时，H 要等 M 跑完、L 拿到 CPU 并放锁，响应时间被“中等优先级任务”无限拉长；
- 有优先级继承（priority inheritance）时，L 临时继承 H 的优先级，抢占 M，放锁后 H 立即运行。

再看调度可行性的直觉：CPU 是单核，任务周期越短通常越紧急。Rate-Monotonic（RM）按“周期越短优先级越高”分配优先级；CPU 利用率 `U = Σ C_i/T_i` 低于某个界时，所有任务一定能在 deadline 前完成（`U <= n(2^{1/n}-1)`，n 个任务，D=T）。

```
任务模型:
  T_i : 周期 (release every T_i)
  C_i : 最坏执行时间 (WCET)
  D_i : deadline (通常 = T_i)
  U   : Σ C_i / T_i
  R_i : 响应时间 (release -> finish)
  jitter = max(R_i) - min(R_i)
```

## 任务、优先级与抢占

- **任务状态**：ready、running、blocked（等队列/信号量/延时/事件）、suspended。
- **优先级**：FreeRTOS 与 AUTOSAR OS 通常数值越大优先级越高（与 NVIC 相反，见 Ch 10/13）；任务不能抢占同优先级（除非开启时间片轮转）。
- **抢占**：高优先级任务一旦就绪就抢占当前低优先级任务；RTOS 的调度时机在 tick、系统调用返回、ISR 退出等。
- **上下文切换开销**：保存/恢复 R4–R11、PSP、可能 FPU 上下文（S0–S15/FPSCR）；切换本身占用 WCET，频繁切换会显著降低有效算力。
- **队列**：任务间传值/传指针；ISR 用 `xQueueSendFromISR`/`xQueueReceiveFromISR`，退出时按需 `portYIELD_FROM_ISR`。
- **信号量**：二值/计数，用于同步/资源计数；**不继承优先级**。
- **互斥量（mutex）**：带优先级继承，保护共享资源（FreeRTOS mutex）；AUTOSAR OS 用 resource + priority ceiling。
- **事件组/任务通知**：轻量级同步（FreeRTOS event group / task notification）；AUTOSAR OS 用 event + alarm。
- **延时**：`vTaskDelay(n)` 是相对延时，会累积漂移；周期任务用 `vTaskDelayUntil(&last, period)` 以绝对时间为基准。

FreeRTOS 常见配置项（`FreeRTOSConfig.h`）：

```c
#define configUSE_PREEMPTION             1
#define configTICK_RATE_HZ               1000   /* 1 ms tick */
#define configMAX_PRIORITIES             8
#define configUSE_TICKLESS_IDLE          1      /* 端口支持时；2=自定义实现 */
#define configCHECK_FOR_STACK_OVERFLOW   2      /* method 2：再加栈末端填充检查 */
#define configSUPPORT_STATIC_ALLOCATION  1      /* 避免运行时堆碎片 */
#define configMAX_SYSCALL_INTERRUPT_PRIORITY (5 << (8 - 4)) /* 栈顶 4 位有效 */
```

注意 `configMAX_SYSCALL_INTERRUPT_PRIORITY`：NVIC 数值小于该阈值（更紧急，如 0–4）的中断不受 `BASEPRI` 屏蔽，不能调用 FreeRTOS API；数值 ≥ 阈值（5–15）的中断可被屏蔽，才允许 `FromISR` API。这直接对应 Ch 13 的 `BASEPRI` 与 NVIC 优先级方向（`configLIBRARY_MAX_SYSCALL_INTERRUPT_PRIORITY=5` 左移到 8 位字段高 4 位得 `0x50`）。

## 队列、信号量与互斥量：怎么选

| 原语 | 语义 | 是否继承优先级 | 典型用途 |
|---|---|---|---|
| 队列（queue） | 固定长度消息队列，阻塞读/写 | 等待者阻塞在队列上 | 任务间/ISR→任务传数据 |
| 二值信号量 | 0/1 计数，give/take | 否 | 事件通知、ISR 唤醒任务 |
| 计数信号量 | 计数资源池 | 否 | 管理 N 个 buffer/外设实例 |
| 互斥量（mutex） | 所有权 + 优先级继承（递归用 recursive mutex） | 是（FreeRTOS mutex） | 保护共享外设/数据 |
| 临界区（关中断） | 屏蔽中断 | — | 极短 RMW/队列索引保护 |
| AUTOSAR resource | 优先级天花板协议 | 天花板提升 | 保护共享资源（Osek/AUTOSAR OS） |
| 自旋锁（AUTOSAR spinlock） | 多核忙等 | 否 | 多核共享数据（单核 MCU 不用） |

规则：**保护共享资源用 mutex，不要用二值信号量**（信号量没有优先级继承，会制造反转）；**事件通知**可用二值信号量/任务通知；**传数据**用队列；**极短临界区**才关中断。不要用队列做“锁”，也不要在持有 mutex 时阻塞太久。

## 底层机制：它是怎么运作的？

### 调度与上下文切换

```
tick/系统调用/ISR 退出
      │
      ▼
检查最高优先级 ready 任务 vs 当前任务
      │ 需要切换
      ▼
保存当前任务 R4-R11、PSP（PendSV 里完成）
      │
      ▼
恢复下一任务 R4-R11、PSP；写 CONTROL.SPSEL
      │
      ▼
异常返回到新任务（硬件弹 R0-R3/R12/LR/PC/xPSR）
```

Cortex-M 常用 `PendSV` 做上下文切换：把 PendSV 设为最低优先级，确保它不会打断关键 ISR；SysTick 或系统调用只置 PendSV pending，真正切换在 ISR 退出后完成。`SVC` 用于启动第一个任务或内核服务。Handler mode 用 MSP，任务用 PSP，因此中断不会消耗任务栈。

### 优先级反转与继承

优先级反转的三个条件：高优先级任务等待低优先级任务持有的锁；中优先级任务可抢占低优先级任务；锁没有优先级继承/天花板。

- **优先级继承（FreeRTOS mutex）**：低优先级任务持锁时，若有更高优先级任务等锁，owner 的优先级临时提升到等待者中的最高优先级；释放锁后恢复。它只沿阻塞链传递，不能解决死锁。
- **优先级天花板（AUTOSAR OS resource）**：每个资源有 ceiling（可能访问它的最高任务优先级）；任务申请资源时提升到 ceiling，释放时恢复。它能防止死锁（若所有资源按协议使用）并把反转限制在一个天花板内；实现更静态、开销小。
- **两者都不是万能**：嵌套锁、多个 mutex 顺序不一致、ISR 与任务共享资源仍需设计；Windows 的 priority inheritance 也有边界。

### Rate-Monotonic 与响应时间分析

RM 优先级：周期越短，优先级越高。Liu & Layland 的利用率界：

```
U <= n (2^(1/n) - 1)
n=1: 1.000   n=2: 0.828   n=3: 0.780   n→∞: ln 2 ≈ 0.693
```

这是**充分条件**，不是必要条件；周期成谐波关系（如 10/20/40 ms）时 RM 在 U≤1 仍可调度。精确判定用响应时间分析（RTA），从 `R_i = C_i` 开始迭代：

```
R_i^(0) = C_i
R_i^(k+1) = C_i + Σ_{j ∈ hp(i)} ceil(R_i^(k) / T_j) * C_j
收敛到 R_i 且 R_i <= D_i 则可调度；超过 D_i 则失败
```

`code/15_rtos_sched.py` 同时实现逐 tick 模拟与 RTA；两者互相校验（模拟得到 max response，RTA 给出解析上界）。真实系统还要加中断/DMA 干扰、tick 开销、cache 影响与上下文切换时间。

### WCET、抖动与 tickless

- **WCET（Worst-Case Execution Time）**：任务在**最坏输入、最坏 cache/总线/中断干扰**下的执行时间上界。测量法（高水位、多次注入最坏场景）只能给下界；静态分析法（抽象解释/aiT）给上界但需要模型；工业上常混合并留安全余量。硬实时安全案例需要证据链，不能拿平均值。
- **响应时间抖动（jitter）**：同一任务多次执行的响应时间差 `max - min`；来源包括 tick 量化、释放相位、抢占干扰、cache/DMA 争用、时钟漂移。抖动对控制环（雷达跟踪/滤波）与通信周期都有影响。
- **tickless idle**：空闲时不产生周期 tick，按下一个唤醒事件编程定时器；省电、减少无意义中断，但要做 tick 补偿/时间漂移处理，且不是所有端口/硬件都支持。periodic tick 1 kHz 就是每秒 1000 次中断；tickless 在稀疏事件下可降到几次。

### 看门狗与栈溢出

- **看门狗**：独立看门狗（IWDG，独立低速时钟）或窗口看门狗（WWDG，必须在窗口内喂）。喂狗策略：由受监视任务上报心跳，监控任务检查所有心跳后才喂；不要在 ISR 里无脑喂，也不能让喂狗任务被高优先级任务饿死。
- **栈溢出**：FreeRTOS 栈大小以 `StackType_t` 为单位（Cortex-M 上 4 字节）；`configCHECK_FOR_STACK_OVERFLOW` 方法 1/2 + `vApplicationStackOverflowHook`；`uxTaskGetStackHighWaterMark()` 查历史最低余量；MPU 在栈底设 guard 让溢出立刻 fault。ISR 用 MSP，不占任务栈；FPU 上下文与嵌套中断要额外留空间。

## Python 模拟：RMS、优先级反转、看门狗

`code/15_rtos_sched.py` 用整数 tick 模拟抢占式固定优先级调度；任务优先级数值越大越高，RM 按周期排序。运行：

```bash
.scratch/radar-env/bin/python embedded/mmwave_radar/code/15_rtos_sched.py
```

关键实现（RTA 与逐 tick 模拟）：

```python
def response_time_analysis(tasks):
    order = sorted(tasks, key=lambda x: -x.priority)  # 高 -> 低
    result = []
    for idx, task in enumerate(order):
        higher = order[:idx]
        r = task.wcet
        while True:
            nxt = task.wcet + sum(math.ceil(r / h.period) * h.wcet for h in higher)
            if nxt == r:
                break
            if nxt > task.deadline or nxt > 10000:
                r = nxt
                break
            r = nxt
        result.append((task, r if r <= task.deadline else None))
    return result
```

实测输出（节选）：

```text
== Set A: schedulable radar tasks ==
hyperperiod=40 ms, n=3, U=0.500, RM bound=0.780, U<=bound: True
task      T    C  D  prio    U   jobs  min  avg  max  jitter misses
chirp      10    2 10    3  0.200     4    2  2.0    2     0     0
frame      20    3 20    2  0.150     2    5  5.0    5     0     0
can        40    6 40    1  0.150     1   13 13.0   13     0     0
exact RTA: chirp R=2<=10; frame R=5<=20; can R=13<=40

== Set B: low U, non-zero jitter ==
hyperperiod=150 ms, n=3, U=0.207, RM bound=0.780, U<=bound: True
chirp      10    1 10    3  0.100    15    1  1.0    1     0     0
frame      15    1 15    2  0.067    10    1  1.5    2     1     0
can        25    1 25    1  0.040     6    1  1.8    3     2     0

== Set C: U<1 but non-harmonic deadline miss ==
hyperperiod=120 ms, n=3, U=0.883, RM bound=0.780, U<=bound: False
chirp       6    2  6    3  0.333    20    2  2.0    2     0     0
frame       8    2  8    2  0.250    15    2  2.7    4     2     0
can        10    3 10    1  0.300    12    3  7.2   11     8     1
exact RTA: can MISS (R > D)

== priority inversion: L holds lock, M preempts, H waits ==
priority inheritance OFF: H response=16 ms
  |LMMMMMMMMM|MLLLLLHH
priority inheritance ON : H response= 7 ms
  |LMLLLLLHHM|MMMMMMMM

== watchdog: kicked by a low-priority task vs a monitor task ==
low-prio kick scheduled at 20 ms, CPU hogged until 150 ms
  -> no kick before 100 ms; watchdog resets at 100 ms
high-prio monitor checks every 20 ms, heartbeat timeout=80 ms
  -> heartbeat last updated at 0 ms; monitor stops kicking at 80 ms
  -> watchdog reset at 100 ms (bounded detection)

== ticker vs tickless (1 s window) ==
periodic tick @ 1000 Hz: 1000 timer interrupts/s
tickless with next events at [10, 20, 30] ms: 4 wakeups/s (last one wraps to 1000 ms)
```

读法：

- **Set A**：U=0.5 < 0.780，RM 可调度，模拟 max response 与 RTA 一致（2/5/13 ms），无抖动。
- **Set B**：U 只有 0.207，但响应时间随释放相位变化（frame jitter=1，can jitter=2）；低利用率不等于零抖动。
- **Set C**：U=0.883 < 1，但因周期非谐波，`can` 的 max response=11 ms > deadline 10 ms，平均 7.2 ms 完全掩盖了 miss；RTA 直接判 MISS。这就是为什么不能用平均延迟代替 WCET/最坏响应。
- **优先级反转**：OFF 时 H 响应 16 ms；ON 时 L 继承 H 优先级，H 在 7 ms 完成。注意时间线中 `|` 每 10 ms 一个。
- **看门狗**：低优先级喂狗任务被高优先级忙任务饿住 150 ms，100 ms 就复位；高优先级监控任务能看到心跳停在 0 ms，在 80 ms 停止喂狗，100 ms 触发复位——既不被饿死，也不无脑喂。

## FreeRTOS 与 AUTOSAR OS 概念对比

| 维度 | FreeRTOS | AUTOSAR OS（Classic Platform） |
|---|---|---|
| 来源/标准 | 开源实时内核，MIT 许可 | OSEK/VDX 演进，AUTOSAR 规范 |
| 配置方式 | `FreeRTOSConfig.h` + 运行时创建任务/队列 | OIL/ARXML 静态配置，工具生成代码 |
| 任务 | 动态/静态创建，优先级数值越大越高 | Basic/Extended task；可配置调度表/抢占 |
| 同步 | 队列、二值/计数信号量、mutex、事件组、任务通知 | Event、Alarm、Resource、IOC、Spinlock |
| 互斥 | mutex 优先级继承 | resource + priority ceiling protocol |
| 中断 | `FromISR` API + `configMAX_SYSCALL_INTERRUPT_PRIORITY` | Category 1（不调 OS API）/ Category 2（可调 OS API） |
| 内存 | heap_1..5 或静态分配 | 静态配置为主，无动态堆常见 |
| 调度 | 固定优先级抢占 + 可选时间片 | 固定优先级抢占、调度表、时间保护等 |
| 保护/安全 | MPU 端口支持、栈溢出检查 | OS-Application、内存/时间保护、ProtectionHook |
| 典型场景 | 通用 MCU、快速迭代、开源生态 | 汽车 ECU 量产、AUTOSAR 集成、安全认证 |

二者不是“谁替代谁”：FreeRTOS 上手快、资料多，适合原型与中小项目；AUTOSAR OS 配置复杂、工具链重，但提供静态可分析性、时间/内存保护、与 RTE/BSW 的标准集成，是量产 ECU 的主流。理解两者的共同抽象（任务、优先级、资源、事件、ISR 限制），切换时看差异即可。

## 裸机 superloop vs RTOS vs Linux

| 维度 | 裸机 superloop | RTOS（FreeRTOS/AUTOSAR OS） | Linux（含 PREEMPT_RT） |
|---|---|---|---|
| 执行模型 | 主循环顺序轮询 + 中断 | 多任务优先级抢占 + 阻塞原语 | 进程/线程 + CFS/RT 调度 |
| 硬实时/确定性 | 设计得好可很确定；长任务阻塞全部 | 可做 WCET/响应分析；有内核开销 | 通用 Linux 难承诺硬实时；RT 改善延迟但不等于认证 WCET |
| 并发/阻塞 | 靠状态机，不能阻塞 | 阻塞 API、队列/信号量/事件 | 睡眠锁、futex、完整网络/文件栈 |
| 隔离/保护 | 无（除非 MPU 手配） | RTOS 任务栈 + MPU（可选） | MMU 进程隔离、权限 |
| 开发复杂度 | 低（小系统）/高（功能一多） | 中；需理解调度/优先级/栈 | 高；驱动/内核/用户空间 |
| 生态 | 无/厂商库 | FreeRTOS、AUTOSAR MCAL/BSW | 庞大，适合感知后处理/诊断/通信 |
| 雷达 ECU 角色 | 小传感器/简单控制 | 雷达 SoC 控制核、安全实时 | ADAS 域控、后处理、诊断网关 |

雷达 SoC 常见组合是：Cortex-M/R 核跑 AUTOSAR OS/FreeRTOS 做 chirp 控制、DMA、CAN/UDS 安全逻辑；DSP/HWA 做 FFT/CFAR；Cortex-A 跑 Linux 做点云/跟踪/以太网。不要把 Linux 的“线程 + 平均延迟”思维直接带进硬实时核。

## 对比与取舍表

| 选择 | 优点 | 代价 / 边界 |
|---|---|---|
| superloop（轮询） | 简单、无调度开销、可预测 | 长任务拖垮全部；难做并发/阻塞；扩展性差 |
| 优先级抢占 RTOS | 响应快、可阻塞、模块化 | 优先级反转、栈/调度开销、需 WCET 分析 |
| 时间片轮转（同优先级） | 公平，防饿死 | 增加切换与抖动；硬实时通常不用 |
| 固定优先级 + RM | 简单、可分析、静态分配 | U 界保守；非谐波可能 miss；阻塞/资源需额外分析 |
| EDF（动态优先级） | 单核 D=T 理论最优 | 实现/验证复杂；过载行为难预测；汽车任务常用固定优先级 |
| mutex 优先级继承 | 防无界反转，通用 | 不能防死锁；嵌套/多锁仍复杂；只在支持该语义的原语上有效 |
| resource 优先级天花板 | 静态、防死锁、开销小 | 配置需完整；天花板设错会过度提升 |
| tickless idle | 省电、减少无效中断 | 实现复杂、时间补偿/驱动支持；事件密集时收益小 |
| 周期 tick | 简单、时间基准清晰 | 空闲也打断 CPU；1 kHz=1000 中断/秒 |
| 平均延迟做指标 | 容易测 | 会掩盖最坏响应/jitter；硬实时必须看 WCET/最大响应 |

## 踩雷集锦

1. **错误直觉**：“在 ISR 里调用 `xQueueReceive`/`vTaskDelay`/`printf` 没关系，反正能跑。”  
   **正确认识**：ISR 不能阻塞、不能调用非 `FromISR` 的 RTOS API；`vTaskDelay` 在 ISR 里会触发断言/死锁，`printf` 可能拿锁/用堆。ISR 用 `FromISR` 发送队列/通知，退出时 `portYIELD_FROM_ISR`，重活交给任务。
2. **错误直觉**：“共享资源用二值信号量保护就行，mutex 太复杂。”  
   **正确认识**：二值信号量没有优先级继承；高优先级任务等低优先级持有者时会被中优先级任务无限期拖延（本章模拟 16 ms vs 7 ms）。保护资源用 mutex（或 AUTOSAR OS resource + ceiling）。
3. **错误直觉**：“平均响应 7.2 ms，小于 10 ms deadline，所以任务没问题。”  
   **正确认识**：Set C 的 max response 11 ms > 10 ms，平均值把偶发 miss 掩盖了；硬实时要看 WCET/最坏响应和 jitter，必须做 RTA/最坏场景测量。
4. **错误直觉**：“看门狗放在低优先级任务里定时喂，或者干脆在 ISR 里喂，最省事。”  
   **正确认识**：低优先级喂狗会被高优先级任务饿死（本章模拟 100 ms 复位）；在 ISR 里喂狗则当主逻辑死锁时仍喂狗，失去保护意义。用高优先级监控任务检查各任务心跳，全部正常才喂；窗口看门狗还要避免过早喂。
5. **错误直觉**：“任务栈按函数局部变量大小给，溢出前加个 `printf` 就能发现。”  
   **正确认识**：栈要算嵌套异常帧、FPU 上下文、调用链、RTOS 保存寄存器；溢出会静默踩相邻内存，`printf` 本身也可能重入/占栈。用高水位、painting、`configCHECK_FOR_STACK_OVERFLOW`、MPU guard 组合检测。

## 进阶：再往深一层

- **Mixed-criticality 与时间分区**：同一多核 SoC 上把 ASIL-D 控制任务与 QM 感知任务隔离（hypervisor/时间分区调度表），防止低关键任务干扰高关键任务。
- **AUTOSAR OS 保护机制**：OS-Application、Memory/Time Protection、ProtectionHook、Spinlock 多核；与 FreeRTOS 的 MPU port 对比，理解“失效隔离”与“失效检测”的差别。
- **PREEMPT_RT**：线程化中断、`rt_mutex` 优先级继承、`PREEMPT_RT` 补丁主线化进展；它改善最坏延迟，但不提供 WCET 证书，也不能消除页错误/驱动长临界区。
- **Cache 相关的抢占延迟（CRPD）**：任务切换后 cache 冷启动、指令预取、共享 cache 被高优先级任务污染；WCET 分析要加 CRPD 预算。
- **WCET 工具与实践**：AbsInt aiT、基于测量的高水位、故障注入/最坏输入构造；安全标准要求可追溯证据链，不只是“跑了很多次”。

## 动手练习

1. 修改 `code/15_rtos_sched.py` 的 Set A，把 `can` 的 WCET 从 6 改成 12，重新跑模拟与 RTA；找出首次 deadline miss 的时间点，并解释为什么 RTA 与模拟都判失败。
2. 把 Set C 的周期改成谐波 `(6, 12, 24)`，保持相同利用率附近，观察 RM 是否仍 miss；用 Liu & Layland 界与 RTA 分别解释。
3. 修改 `simulate_inversion()`，让 M 只运行 3 ms 后主动阻塞；比较有无继承时 H 的响应差，并说明“M 短”是否能掩盖反转问题。
4. 给看门狗模拟增加“窗口看门狗”：喂狗早于 50 ms 也复位；设计高优先级监控任务的喂狗时刻表，使正常与故障两个场景都满足窗口。
5. 用 `freertos` 或 `AUTOSAR OS` 文档查一个真实 API，把本章的“ISR 发队列 → 任务处理”写成伪代码，标注 `FromISR`、`portYIELD_FROM_ISR` 与 `configMAX_SYSCALL_INTERRUPT_PRIORITY`。

<details>
<summary>参考思路（先自己再看）</summary>

1. 增大 `can` WCET 会抬高总 U，并改变高优先级任务对低优先级任务的干扰；RTA 中 `can` 的迭代 `R` 会超过 D=40，模拟也会在某个 release 的 deadline 处标 miss。
2. 谐波周期下 RM 可调度到 U≤1；Set C 的非谐波相位导致低优先级任务在最坏释放相位叠加，U=0.883 仍 miss。RM 界是充分条件：U≤0.780 一定可调度，U>0.780 要 RTA 精确判定。
3. M 阻塞后不再抢占 L，H 等待时间缩短；但若无继承，L 仍可能被其他中优先级任务抢占，反转并未消失，只是被场景掩盖。
4. 窗口 = [50 ms, 100 ms] 喂狗；监控任务每 20 ms 检查心跳，在 60/80 ms 喂狗；若心跳超时则停止喂狗，让 100 ms 后复位；避免在 20/40 ms 过早喂导致窗口复位。
5. 伪代码要点：ISR 调用 `xQueueSendFromISR(q, &msg, &woken)`；若 `woken` 为真调用 `portYIELD_FROM_ISR(pdTRUE)`；任务用 `xQueueReceive` 阻塞；中断优先级数值必须低于/等于 `configMAX_SYSCALL_INTERRUPT_PRIORITY`（即更不紧急）。

</details>

## 本章重点整理

- 实时性量：WCET、响应时间、deadline、jitter、CPU 利用率 `U=ΣC_i/T_i`、超周期。
- 优先级：RTOS 任务数值越大越高（与 NVIC 相反）；抢占式调度在 tick/系统调用/ISR 退出触发。
- 原语：队列传数据、信号量做同步（无继承）、mutex 保护资源（有继承）、临界区只做极短 RMW；AUTOSAR OS 用 resource + priority ceiling。
- 优先级反转三条件与两种解法（继承/天花板）；都不能自动解决死锁与嵌套锁。
- RM：周期越短优先级越高；利用率界 `n(2^(1/n)-1)` 是充分条件；精确判定用 RTA 迭代。
- WCET vs 平均：平均值会掩盖最坏响应与 jitter；安全关键要用最坏场景/静态分析 + 余量。
- tickless 减少空闲 tick 中断；看门狗应由高优先级监控任务按心跳服务；栈要算异常帧/FPU/调用链并用高水位/钩子/MPU 检测。
- FreeRTOS 轻量灵活；AUTOSAR OS 静态配置、资源天花板、OS-Application/保护、标准集成；按项目阶段与安全需求选。
- 雷达 SoC 常见分工：Cortex-M/R 实时核跑 RTOS 做控制/采集/通信，Cortex-A 跑 Linux 做后处理/诊断。

## 自我检核

- [ ] 能解释抢占式调度在 Cortex-M 上如何用 PendSV/SVC 实现，以及为什么 Handler 用 MSP、任务用 PSP。
- [ ] 能说出队列、二值信号量、mutex、临界区各自适用场景，并解释为什么保护资源不能用二值信号量。
- [ ] 能画出优先级反转时间线，并说明优先级继承与优先级天花板分别如何限制反转。
- [ ] 能写出 RM 利用率界，并用 RTA 判定一个 3 任务集合是否可调度。
- [ ] 能解释为什么平均响应时间不能代替 WCET/最坏响应，以及 jitter 的来源。
- [ ] 能设计一个看门狗喂狗策略，避免低优先级饿死与 ISR 无脑喂狗两种错误。
- [ ] 能列出任务栈估算的五类开销，并说出两种栈溢出检测方法。
- [ ] 能对比 FreeRTOS 与 AUTOSAR OS 在配置、互斥、中断与保护上的差异，并说明各自适合的项目阶段。

## 延伸阅读

1. **Liu, C. L.; Layland, J. W. “Scheduling Algorithms for Multiprogramming in a Hard-Real-Time Environment” (JACM, 1973)**：RM 与 EDF 的原始论文，读 RM 利用率界与可调度性证明（第 2–3 节）。这是本章 RM/`n(2^(1/n)-1)` 的第一手来源；前提：基础概率/调度概念。
2. **Jane W. S. Liu《Real-Time Systems》（Prentice Hall, 2000）**：读第 4–6 章（周期任务调度、RM/EDF、优先级反转/继承、优先级天花板）与第 7 章（资源协议）。把本章的模拟/公式推深；内容偏理论，适合配合代码读。
3. **FreeRTOS 官方文档：Tasks、Queues、Semaphores/Mutexes、Interrupt Management、Tickless Idle、Stack Overflow**：逐节读 API 语义与配置项（`configUSE_PREEMPTION`、`configUSE_TICKLESS_IDLE`、`configCHECK_FOR_STACK_OVERFLOW`、`FromISR` 约束）。直接对应本章的 FreeRTOS 部分与 ISR 规则。
4. **AUTOSAR Classic Platform Specification — Operating System (OS)**：读 Task/ISR/Alarm/Event/Resource、Category 1/2 ISR、priority ceiling、OS-Application 与保护章节。理解量产 ECU 的静态配置与安全机制；与 FreeRTOS 对照读。
5. **Giorgio C. Buttazzo《Hard Real-Time Computing Systems》（第 3 版, 2011）**：读资源协议、优先级反转、WCET 与实时调度章节。补足 RM 之外的 EDF、资源共享与抖动分析；前提：基本操作系统与调度概念。

下一章进入外设链路：SPI 模式、时序、DMA、寄存器配置序列与雷达 MMIC 配置错误恢复。

→ [Ch 16 SPI 与雷达 MMIC 配置](./16-spi-radar-config.md)
