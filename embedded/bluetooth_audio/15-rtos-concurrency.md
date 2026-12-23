# Ch 15 — RTOS 与并发：任务、队列、互斥与优先级反转

> **目标**：掌握任务/优先级/队列/信号量/互斥/事件组/定时器、优先级反转与继承、栈测量、tickless idle；能在 BLE/音频产品中设计任务划分与同步。

> **环境**：`.scratch/radar-env/bin/python`，脚本 [`code/15_rtos_sim.py`](./code/15_rtos_sim.py) 已实测；FreeRTOS/Zephyr API 为 `guided` 对照。

## 为什么需要这个？

JD 要求“多线程及线程间通信编程”。嵌入式 RTOS 与 Linux 线程最大差别：

- 不能随便阻塞高优先级任务；
- 栈是静态分配的，溢出一旦发生就是 HardFault；
- 中断与任务共享数据必须 ISR-safe；
- 优先级反转/死锁会让音频卡顿、BLE 断连；
- 动态内存碎片在长期运行产品里不可接受。

## 任务划分（BLE+音频产品）

| 任务 | 优先级 | 周期/触发 | 职责 |
|---|---|---|---|
| Radio/BLE event | 最高 | 事件 | 协议栈事件、连接/广播、GATT 回调 |
| Audio DMA/stream | 高 | 10/20ms | 音频帧、codec 调度、PLC |
| Sensor/control | 中 | 50–500ms | 电池/温度/按键、状态机 |
| UI/log/OTA | 低 | 异步 | 日志、Flash、DFU |
| Idle | 最低 | 持续 | WFI/低功耗 |

原则：**周期越硬、延迟越敏感，优先级越高**；但高优先级任务不能长时间占用 CPU。

## 队列、信号量、互斥、事件组

| 原语 | 用途 | 注意 |
|---|---|---|
| Queue | ISR→任务传数据/事件 | 拷贝/零拷贝、长度固定 |
| Binary semaphore | ISR 通知任务 | 不带数据、可能丢失多次事件 |
| Counting semaphore | 资源计数 | 上限/溢出 |
| Mutex | 保护共享资源 | 有优先级继承；ISR 不能用 |
| Event group | 多事件等待 | 清除/置位语义 |
| Timer | 软定时 | 回调要短 |

## 优先级反转：从 L/M/H 说起

场景：低优先级 L 持锁；中优先级 M 就绪并抢占 L；高优先级 H 到达后等 L 的锁。若没有优先级继承：

- M 一直跑 → L 无法释放锁 → H 被无限期阻塞（反转）。

`15_rtos_sim.py` 的确定性时间线：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/15_rtos_sim.py
```

```text
no PI : L[0-2] M[2-24] L[24-30] H[30-32] M[32-52]
        H 到达->完成 = 28 ms (t=4 -> t=32)
with PI: L[0-2] M[2-4] L[4-10, acquires PI] H[10-12] M[12-32]
        H 到达->完成 = 8 ms (t=4 -> t=12，继承后 L 先释放锁)
RTOS rules: ISR 不做阻塞/长拷贝；互斥量用带优先级继承的 mutex；队列/信号量不动态分配；栈按最坏调用链+中断帧留余量
```

修复：用带优先级继承的 mutex（FreeRTOS `xSemaphoreCreateMutex`、Zephyr mutex），并尽量缩短临界区。

## 栈大小与测量

- 每个任务栈：最坏调用链局部变量 + 函数调用开销 + 中断嵌套上下文 + RTOS 保存寄存器 + 余量（30–50%）。
- 测量：填充栈模式（0xA5）、运行最坏场景后检查 high-water mark；`uxTaskGetStackHighWaterMark`/Zephyr `k_thread_stack_space_get`。
- 中断用 MSP 还是 PSP？Cortex-M 中断默认用 MSP；RTOS 的任务栈与中断栈要分别留余量。
- 避免大数组在栈上；DMA/音频 buffer 用静态/全局。

## tickless idle 与低功耗

- 常规 tick 每 1ms 唤醒一次，对 100ms 连接间隔/待机很耗电；
- tickless idle：没有任务到期时把 SysTick 关掉/设到下一个事件，深睡；
- 注意：协议栈/音频定时、看门狗、RTC 都要能唤醒；调试时 tickless 可能改变时序。
- 低功耗模式与 RTOS 集成：`vPortSuppressTicksAndSleep`/Zephyr idle hook。

## 踩雷集锦

1. **ISR 里调用非 ISR-safe 的 RTOS API**：断言/崩溃；用 `FromISR` 版本。
2. **高优先级任务死循环**：低优先级永远跑不到；加阻塞/让出。
3. **用二值信号量传数据**：多次事件合并/丢失；需要数据用队列。
4. **互斥量用于 ISR**：不允许；ISR 只能用信号量/队列。
5. **栈按“感觉”给 512B**：尾部溢出破坏相邻变量；填模式测量。

## 动手练习

1. 把 `15_rtos_sim.py` 的 M 运行时间从 20ms 改到 50ms，观察无 PI 的 H 延迟。
2. 画出你的 BLE 传感器节点任务图：优先级、周期、栈、队列。
3. 用 FreeRTOS/Zephyr 文档查 `FromISR` API 与栈水位 API 名称。

## 本章重点整理

- RTOS 任务按实时性/周期分优先级；ISR 只通知，任务做重活。
- 队列传数据、信号量通知、mutex 保护共享资源（带优先级继承）。
- 优先级反转/死锁/栈溢出是产品最常见 RTOS bug。
- tickless idle 决定低功耗成败，但要让所有唤醒源可控。

## 自我检核

- [ ] 能画优先级反转时间线并解释 PI 如何修复
- [ ] 能区分 queue/semaphore/mutex 的适用场景
- [ ] 能估算任务栈并说出测量方法
- [ ] 能解释 tickless idle 对 BLE/音频定时器的影响

## 延伸阅读

- **[FreeRTOS Documentation](https://www.freertos.org/Documentation/02-Kernel/02-Kernel-features/00-RTOS-fundamentals)** — FreeRTOS
  - **读哪里**：Tasks、Queues、Semaphores、Mutexes、Priority Inheritance。
- **[Zephyr Kernel Services](https://docs.zephyrproject.org/latest/kernel/services/index.html)** — Zephyr
  - **读哪里**：Threads、Queues、Mutexes、Timers、Power Management。
- **[Real-Time Systems](https://www.pearson.com/)** — Jane W. S. Liu
  - **读哪里**：调度、优先级反转、WCET；把 Ch 15 理论推深。

→ [Ch 16 数字音频基础](./16-digital-audio-basics.md)
