# Ch 14 — 中断、DMA 与 cache 一致性

> **目标**：掌握 NVIC 抢占、ISR 设计规则、DMA ping-pong、环形缓冲与 M7 cache 一致性；能解释“为什么 ISR 要短、DMA buffer 为什么要对齐/加屏障”。

> **环境**：host gcc 15.2.0；脚本 [`code/14_dma_ring.c`](./code/14_dma_ring.c) 已实测；M7 cache 部分为原理 + 验证方法。

## 为什么需要这个？

高吞吐 BLE/音频产品离不开 DMA 与中断：

- 每字节中断一次 → CPU 被中断淹没，音频/Radio 延迟抖动；
- 环形缓冲区 head/tail 处理错 → 数据覆盖/丢包；
- M7 上有 D-cache，DMA 写 RAM 后 CPU 读到旧数据；
- ISR 里做长拷贝/打印 → 高优先级事件被阻塞；
- 共享变量没 volatile/屏障 → 编译器优化掉轮询。

## 中断优先级与抢占

Cortex-M NVIC：数值越小优先级越高；高优先级可抢占低优先级。设计原则：

1. **Radio/BLE 定时**、**音频 DMA** 优先级高；
2. **UART/日志**低；**Flash 写**不阻塞音频；
3. ISR 只做最小工作：清标志、搬几个样本、发信号量/置标志；
4. 重活放主循环/RTOS 任务（deferred work）。

```text
高优先级：Radio IRQ / Audio DMA half/full / 故障保护
中优先级：SysTick / 定时器 / SPI 完成
低优先级：UART / 按键 / 传感器轮询
```

## DMA 与环形缓冲

单生产者/单消费者（SPSC）环形缓冲：

```c
head = (head + 1) & (CAP - 1);   // 容量必须是 2 的幂
used = (head - tail) & (CAP - 1); // 单调无符号差取模
```

脚本实测：

```bash
gcc -Wall -Wextra -Werror -std=c11 embedded/bluetooth_audio/code/14_dma_ring.c -o /tmp/14_ring && /tmp/14_ring
```

```text
burst20: drops=5 used=15 (容量 16，留 1 个哨兵位)
drained_sum=105 empty=yes
steady40: drops=0 final_used=1
rule=head/tail 单调无符号差取模，容量为 2 的幂；SPSC 仍需 volatile + 内存屏障
```

- 容量 16 时可用 15：留一个空位区分 full/empty。
- 突发 20 个、消费者没跟上 → 丢 5 个；真实音频要监控 high-water/drop 计数。
- DMA ping-pong：半满中断处理前一半，全满中断处理后一半；处理时间必须小于填满一半的时间。

## 为什么 ISR 要短

| 行为 | 后果 |
|---|---|
| 在 ISR 里 `printf`/等 UART | 阻塞音频/BLE 中断 |
| 在 ISR 里 malloc/Flash 写 | 不可重入/超长 |
| 在 ISR 里浮点运算（M4F 不含 FPU 上下文） | 额外压栈/延迟 |
| 在 ISR 里调用协议栈非 ISR-safe API | 随机崩溃 |

正确模式：ISR → 置 `volatile` 标志/发队列 → 任务处理 → 清标志/确认。

## M7 cache 一致性

M7 有指令/数据 cache；DMA 绕过 CPU cache 直接读写 RAM：

```text
CPU 写 buffer → 还在 D-cache → 启动 DMA 发送 → 读到旧 RAM（错！）
DMA 写 buffer → 更新 RAM → CPU 读时命中旧 D-cache（错！）
```

处理：

- DMA buffer 对齐到 cache line（常 32B）；
- CPU→DMA：`SCB_CleanDCache_by_Addr`（写回）；
- DMA→CPU：`SCB_InvalidateDCache_by_Addr`（失效）；
- 注意不要 invalidate 到相邻变量所在 cache line（可能丢数据）；
- 或用 MPU 把 DMA 区域设为 non-cacheable。

## 内存屏障与 volatile

- `volatile` 只保证“每次访问都真的读写内存”，不保证原子性/顺序；
- 编译器/CPU 可能重排；DMA 前后用 `__DMB()`/`__DSB()` 或 CMSIS 宏；
- 多字节共享状态用临界区或原子操作；SPSC 环形缓冲可用 `atomic`/屏障实现无锁。

## 踩雷集锦

1. **ISR 里打印/长循环**：音频 underrun、BLE 断连。
2. **DMA 缓冲未对齐/跨 cache line**：invalidate 误伤相邻变量。
3. **`volatile` 当原子**：多字节撕裂/竞态；该关中断就关。
4. **环形缓冲容量非 2 的幂**：取模写错，覆盖/越界。
5. **M7 忘记 clean/invalidate**：DMA 数据“时好时坏”。

## 动手练习

1. 改 `14_dma_ring.c` 容量为 8/32，跑 burst20 看 drops。
2. 写一个“DMA 半满/全满”伪代码，标出 ISR/任务/缓冲区归属。
3. 在 M7 上设计一个 512B 音频 DMA 双缓冲，写出 clean/invalidate 时机。

## 本章重点整理

- NVIC 抢占 + 短 ISR + deferred work 是实时性的基础。
- DMA ping-pong/环形缓冲把 CPU 从逐字节中断里解放出来。
- 环形缓冲要处理 full/empty、溢出计数、并发访问。
- M7 cache 与 DMA 需要 clean/invalidate 或 non-cacheable 区域。

## 自我检核

- [ ] 能解释 ISR 为什么不能阻塞
- [ ] 能手算环形缓冲 used/full 与溢出
- [ ] 能说出 M7 DMA 的两种 cache 操作
- [ ] 能区分 volatile、原子、屏障

## 延伸阅读

- **[ARM Cortex-M7 Cache and DMA](https://developer.arm.com/documentation/)** — Arm
  - **读哪里**：D-cache、clean/invalidate、MPU non-cacheable；M7 一致性的权威说明。
- **[CMSIS Core Documentation](https://arm-software.github.io/CMSIS_6/)** — Arm
  - **读哪里**：`__DMB/__DSB/__ISB`、NVIC、SysTick API。
- **[Linux DMA-API](https://docs.kernel.org/core-api/dma-api.html)** — Linux Kernel
  - **读哪里**：DMA 映射/一致性/屏障；把内核经验翻译到裸机的好参照。

→ [Ch 15 RTOS 与并发](./15-rtos-concurrency.md)
