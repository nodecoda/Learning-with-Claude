# Ch 14 — DMA 与 cache 一致性

> **目标**：理解 DMA 通道/描述符、外设→内存搬运、ping-pong 双缓冲、对齐与突发、cache clean/invalidate、内存屏障、CPU 与 DMA 并发访问；掌握 Cortex-M7 D-cache 的维护方法，并能对照 Linux DMA-API；用 host 模拟验证半满/全满中断、cache 陈旧读/脏写与 false sharing。

> **环境**：Linux x86_64，`gcc 15.2.0`（`-std=c11 -O2 -no-pie`）。`code/14_dma_pingpong.c` 用“直接映射 cache 模型 + 绕过 cache 的 DMA 模型”实测；Cortex-M7 的 32 字节 cache line、`SCB_CleanDCache_by_Addr`/`SCB_InvalidateDCache_by_Addr`、`DMB/DSB` 行为来自 ARM 文档，**真机未实测**（无 Cortex-M7 硬件；QEMU 也不建模 M7 D-cache 的缓存/一致性副作用）。

## 为什么需要这个？

雷达采集链最典型的形态是：ADC 采样完成触发 DMA，DMA 把原始数据从 ADC 数据寄存器搬到 SRAM，CPU 在半满/全满中断里处理上一块数据，同时 DMA 继续填下一块。没有 DMA，CPU 每个采样都要进中断或忙轮询，算力全耗在搬运上；有了 DMA，又会引入三类新 bug：

- **时序/所有权 bug**：CPU 还在处理 buffer，DMA 已经回绕覆盖；或者 CPU 启动 DMA 时数据还没写完。
- **缓存一致性 bug**：Cortex-M7 有 D-cache，DMA 绕过 cache 直接读写 SRAM；CPU 读到旧数据（RX 忘 invalidate），或 DMA 发出旧数据（TX 忘 clean）。
- **对齐/共享 bug**：buffer 放在栈上、未按传输宽度或 cache line 对齐，DMA 截断地址或 CPU 刷新 cache 时把相邻半缓冲覆盖。

Linux 里 `dma_map_single()`/`dma_sync_single_for_cpu()` 帮你处理 cache 维护与 IOMMU；裸机/RTOS 在 Cortex-M7 上要自己写 clean/invalidate 和 barrier。这一章把“DMA 在跑、CPU 也在跑”的并发协议讲清楚。

## 先建立直觉

看雷达 ADC → DMA → 双缓冲 → CPU 的数据流：

```
ADC 采样完成 ──► DMA 通道 ──► SRAM
                    │            ├─ Buffer A (half0)  ──HT──► CPU 处理
                    │            └─ Buffer B (half1)  ──TC──► CPU 处理
                    │
                    └─ 描述符: src=ADC_DR, dst=buf, count=8, ctrl=CIRC|HTIE|TCIE
```

时间线（Cortex-M7 有 D-cache 时，注意箭头方向）：

```
DMA:  [---- 填 half0 ----][---- 填 half1 ----][---- 回绕填 half0 ----]
                                 │
                              HT/TC 中断
CPU:             [处理 half0][处理 half1][处理 half0]...
                   ↑ 先 invalidate half0       ↑ 先 invalidate half1
Cache:  CPU 读/写只经过 cache；DMA 直接读/写 SRAM
```

Cache 模型：CPU 与 SRAM 之间多了一层 cache line（Cortex-M7 典型 32 B）：

```
CPU ──load/store──► D-cache line (valid/dirty) ──evict/clean──► SRAM
                                                        ▲
DMA ────────────────── 直接读写 SRAM（绕过 D-cache）──────┘
```

两个核心操作方向相反：

- **RX（DMA 写内存，CPU 读）**：DMA 写完后，CPU 必须 **invalidate** 缓存行，否则可能读到上一次的旧值；如果 CPU 之前写过该 buffer（dirty），在启动 DMA 前应先 clean+invalidate，避免脏行之后写回覆盖 DMA 数据。
- **TX（CPU 写内存，DMA 读）**：CPU 写完 buffer 后必须 **clean**，把脏 cache 行写回 SRAM，否则 DMA 从 SRAM 读到旧内容。

Cortex-M7 的 L1 cache 典型为 32 B line，4-way，D-cache 大小 0–32 KB（具体看芯片型号与 TRM）；cache line 是维护最小单位，所以缓冲区最好按 cache line 对齐，并避免两个半缓冲共享同一行。

## DMA 通道、描述符与传输参数

一个 DMA 通道通常包含：

- **源/目的地址**：外设数据寄存器（固定地址，不递增）与 SRAM 地址（递增）。
- **传输宽度**：byte/halfword/word；外设 FIFO 与内存端宽度要匹配，否则会截断或触发错误。
- **传输次数**：count；达到后置 TC（Transfer Complete）。
- **地址递增模式**：外设端通常 fixed，内存端 increment。
- **循环模式（circular）**：回绕到起始地址，适合 ADC 连续流；HT（Half Transfer）在半数、TC 在全数触发。
- **中断使能**：HTIE/TCIE/TEIE/DMEIE；中断标志在状态寄存器里，通常 W1C。
- **优先级/仲裁**：多通道并发时的仲裁；雷达链路要给 ADC/DMA 高优先级。
- **描述符（scatter-gather）**：SoC DMA 常支持链表描述符，每个描述符描述一段 src/dst/count/next；适合多 chirp/多帧队列。

Mock 代码里的描述符：

```c
typedef struct {
    uintptr_t src;   /* 外设数据寄存器地址，例如 &ADC_DR */
    uintptr_t dst;   /* SRAM 目标半缓冲 */
    uint32_t  count; /* 传输次数（半缓冲样本数） */
    uint32_t  ctrl;  /* CIRC | HTIE | TCIE | 16-bit 等 */
} DmaDesc;
```

`src`/`dst` 与 `count` 必须在使能 DMA 前配置好，配完后插入编译器/内存屏障，再写使能位；不要在 DMA 运行中改描述符（除非硬件支持乒乓描述符且你按协议切换）。

## Ping-pong 双缓冲

Ping-pong（双缓冲）用两块内存交替工作：

- DMA 填 half0 时，CPU 处理上一次填好的 half1；
- half0 填满触发 **HT**（Half Transfer，在 circular 模式下也常对应“第一半完成”），CPU 处理 half0；
- DMA 继续填 half1，填满触发 **TC**（Transfer Complete），CPU 处理 half1，DMA 回绕到 half0。

有两个容易混淆的命名法，读文档时先确认：

1. **单一连续 buffer 的 circular 模式**：`HT` = 前半填满，`TC` = 后半填满并回绕；half0 = 前半，half1 = 后半，二者相邻。
2. **两个独立 buffer 的双描述符**：每个描述符完成触发一次 TC；软件用 descriptor 0/1 代表 ping/pong。

无论哪种，CPU 处理某个半缓冲前必须确认 DMA 已经离开它（HT/TC 中断或状态位），处理完再把它交还给 DMA；否则 DMA 回绕时会踩到正在读的数据。

Host 模拟 `code/14_dma_pingpong.c` 用 `HT`/`TC` 模拟 8 个样本的半缓冲，连续跑两圈：

```c
typedef struct {
    volatile uint16_t *half[2];
    uint16_t next_sample;
    unsigned pos;
    int active;
    int laps;
} DmaPP;

static void dma_run(DmaPP *d, unsigned samples, half_cb cb, void *ctx) {
    for (unsigned i = 0; i < samples; i++) {
        d->half[d->active][d->pos++] = d->next_sample++;
        if (d->pos == HALF_SAMPLES) {
            int done = d->active;
            d->pos = 0;
            d->active ^= 1;
            int lap = d->laps;
            if (d->active == 0) d->laps++;
            cb(done, lap, ctx);     /* HT 或 TC 回调 */
        }
    }
}
```

回调里先 invalidate 再读：

```c
static void on_half_ready(int half, int lap, void *arg) {
    volatile uint16_t *buf = (half == 0) ? g_half0 : g_half1;
    cache_invalidate_range((void *)buf, HALF_BYTES);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    print_half(half == 0 ? "HT" : "TC", half, lap, buf);
}
```

实测输出（`gcc -std=c11 -O2 -Wall -Wextra -no-pie -o /tmp/14_dma_pingpong embedded/mmwave_radar/code/14_dma_pingpong.c`，节选）：

```text
== alignment / descriptor ==
half0 addr mod 64 = 0, half1 addr mod 64 = 0
descriptor: src=0x00404020 dst=0x004041C0 count=8 ctrl=0x1013

== ping-pong: DMA fills one half while CPU processes the other ==
HT lap=0 half=0: 0 1 2 3 4 5 6 7
TC lap=0 half=1: 8 9 10 11 12 13 14 15
HT lap=1 half=0: 16 17 18 19 20 21 22 23
TC lap=1 half=1: 24 25 26 27 28 29 30 31
events=4 cache_inval_ops=2
...
== RX: cache warm from old frame, DMA writes new frame ==
CPU cached old frame: 100 101 ... 107
after DMA, CPU read w/o invalidate: 100 101 ... 107 (stale)
after invalidate, CPU read: 0 1 ... 7 (fresh)

== TX: CPU writes through cache, DMA reads memory ==
DMA read before clean: 0 1 (stale)
DMA read after clean : 0x100 0x101 (fresh)

== false sharing: two halves in one 32 B cache line ==
before clean: memory half1[0]=0xBEEF
after clean : memory half1[0]=0x8 (stale cache line overwrote DMA 0xBEEF)

== fixed: each half on its own cache line ==
h0 mod 64 = 0, h1 mod 64 = 0, distance = 64 B
after clean h0: memory h1[0]=0xBEEF (intact)

== misaligned DMA buffer check ==
misaligned addr mod 4 = 1, aligned addr mod 4 = 0
dma_transfer_size=2B requires addr mod 2 == 0; 4B burst requires mod 4 == 0
```

`cache_inval_ops=2` 是因为第一圈时 cache line 尚未有效（invalidate 空操作），第二圈需要真正失效两行。`false sharing` 里 `0x8` 是旧 cache line 中 half1 的旧值（初始化时 `fill_mem` 写 `0..15`，half1[0]=8），clean 把整行写回，覆盖了 DMA 写的 `0xBEEF`。

## 底层机制：它是怎么运作的？
### Cache clean / invalidate 的正确顺序

Cortex-M7 的 CMSIS 函数：

```c
SCB_InvalidateDCache_by_Addr((void *)buf, len);          /* 丢弃 cache 行，不写回 */
SCB_CleanDCache_by_Addr((void *)buf, len);               /* 脏行写回 SRAM */
SCB_CleanInvalidateDCache_by_Addr((void *)buf, len);     /* 先写回再丢弃 */
/* 底层寄存器：SCB->DCIMVAC / DCCMVAC / DCCIMVAC（按 MVA 操作） */
```

典型 DMA 流程（以 32 B cache line 为例）：

```
RX（外设 -> 内存，CPU 读）:
  1. 若 CPU 之前可能写过 buffer：clean+invalidate（防止脏行回写覆盖 DMA）
  2. 配置 DMA（dst=buf, count, CIRC/HTIE/TCIE）
  3. DSB（确保 cache 维护/寄存器写完成）
  4. 使能 DMA
  5. HT/TC 中断或轮询后：invalidate 对应 half（或整个 buffer）
  6. DMB/acquire 后再让 CPU 读数据

TX（CPU 写 -> 内存 -> 外设）:
  1. CPU 写好 buffer
  2. clean 对应范围
  3. DSB（确保写回完成）
  4. 使能 DMA 发送
  5. DMA 完成（TC）后再复用 buffer；若复用为 RX，先做第 1 步
```

注意两个细节：

- **不要对 RX 缓冲做“先 DMA 后 clean”**：如果 cache 里是旧数据，clean 会把旧数据写回 SRAM，覆盖 DMA 刚写入的新数据。
- **函数按范围操作，但硬件按 line 操作**：CMSIS 会对地址向下对齐、向上覆盖到 line 边界；若 buffer 与别的 DMA 数据共享 cache line，维护一个半缓冲会顺带影响另一个半缓冲（false sharing）。因此每个半缓冲按 cache line 对齐并隔离。

### 内存屏障与 CPU/DMA 并发

CPU 视角的顺序不等于 DMA/外设视角的顺序：

- **编译器屏障**：`asm volatile("" ::: "memory")` 阻止编译器把 `buf[i]` 的读写移到 DMA 使能写之后/之前；仅 `volatile` 不够，因为普通 buffer 通常不是 volatile。
- **`DSB`**：启动 DMA 前确保 cache clean 与描述符/寄存器写已经完成；`DMB` 保证内存访问顺序；`ISB` 在改系统配置后刷新流水线。
- **读回确认**：若写 DMA 使能后紧跟读取/清理状态，读回寄存器可触发 posted write 完成；必要时 `DSB` + read-back。
- **中断与轮询的可见性**：TC 中断表示 DMA 写入完成；在 ISR 里先清 DMA 标志、做 invalidate/barrier，再通知任务/队列。若用轮询，读状态位后同样需要 barrier。

CPU 与 DMA 并发访问同一 buffer 的规则：

1. **所有权协议**：任一时刻 buffer 只归 DMA 或 CPU 一方；用 HT/TC 标志/中断做所有权交接。
2. **不要 CPU 写 DMA 正在读的半缓冲**：DMA 读取期间 CPU 改动会导致撕裂；双缓冲正是为了把写/读分开。
3. **不要 CPU 读 DMA 正在写的半缓冲**：即使 cache 配置正确，数据仍在变化；必须等 HT/TC。
4. **伪共享**：即便逻辑上访问不同半缓冲，若它们在同一 cache line，CPU clean/invalidate 或写回仍会干扰 DMA 另一侧；按 line 对齐并隔开（`_Alignas(64)` 或 padding）。

## Linux DMA-API 对照

| 裸机 / Cortex-M7 写法 | Linux DMA-API | 说明 |
|---|---|---|
| 静态/对齐数组 + 手动 clean/invalidate | `dma_alloc_coherent(dev, size, &dma_handle, gfp)` | 分配一致性内存（通常 uncached），CPU/设备看到一致视图；适合长期共享 |
| 普通内存 + `dma_map_single()` | `dma_map_single(dev, vaddr, size, dir)` | 建立流式映射；内部做 cache 维护/IOMMU 映射 |
| 手动 cache clean | `dma_sync_single_for_device()` / `dma_map_single` | 交给设备（TX）前同步 |
| 手动 cache invalidate | `dma_sync_single_for_cpu()` / `dma_unmap_single` | 设备完成后交还 CPU（RX） |
| `DMB/DSB` | `dma_wmb()` / `dma_rmb()` / `dma_mb()` | 顺序保证；具体映射到架构 barrier |
| 物理地址直传 | `dma_addr_t`（`dma_handle`） | 不能把 `virt_to_phys()` 当 DMA 地址；需 API 返回的 dma_addr |
| 非缓存/写合并属性 | `dma_alloc_attrs(..., DMA_ATTR_NON_CONSISTENT/WRITE_COMBINE)` | 明确内存属性；减少 cache 维护 |
| 描述符链表 | `dma_map_sg()` / scatter-gather | 一次映射多段物理 buffer，适合网络/存储/高速采集 |
| 手动对齐到 32/64 B | `dma_alloc_coherent` 对齐 + 文档约束 | 设备 FIFO/line 对齐常是硬件要求 |
| 单核中断屏蔽 | `spin_lock_irqsave` + `dma_sync_*` | SMP 还要考虑多核一致性；IOMMU 隔离设备地址 |

核心原则：Linux 把 cache 维护、地址映射、IOMMU 和方向语义封装进 DMA-API；裸机必须自己维护“DMA 看到的内存”和“CPU 看到的 cache”这两个视图，并且方向（`TO_DEVICE`/`FROM_DEVICE`）决定先 clean 还是 invalidate。

## 对比与取舍表

| 方案 | 优点 | 代价 / 边界 |
|---|---|---|
| CPU 轮询搬运 | 简单、无对齐/一致性问题 | 占 CPU；高速 ADC 跟不上 |
| DMA + 单缓冲 | 实现简单 | CPU 处理期间 DMA 无法继续；吞吐低 |
| DMA + ping-pong/双缓冲 | 搬运与计算重叠，实时性好 | 需要所有权协议、cache 维护、双倍内存 |
| Circular 单 buffer | 描述符少，ADC 连续流常用 | half 划分与回绕语义要清楚；两半共享 cache line 风险 |
| 两个独立 buffer + 双描述符 | 内存隔离好，便于按 line 对齐 | 描述符/中断管理更复杂；注意两个 channel 优先级 |
| 普通缓存内存 + 显式 clean/invalidate | 吞吐高、CPU 访问快 | 维护代码多；漏一次就偶发脏数据 |
| MPU 配置 non-cacheable/Device 给 DMA buffer | 免 cache 维护、简单直接 | CPU 访问慢；需规划 MPU 区域；可能影响总线性能 |
| Linux `dma_alloc_coherent` | 驱动简单、跨平台 | 通常禁用 cache，CPU 访问慢；适合小/控制数据 |
| Linux streaming DMA-API | 高性能，按方向同步 | 生命周期/方向错误会踩 cache/IOMMU；需按 API 规则 sync |

## 踩雷集锦

1. **错误直觉**：“DMA 写完内存，CPU 直接读就行，cache 会自动更新。”  
   **正确认识**：DMA 绕过 D-cache；CPU 可能命中旧行。RX 在 DMA 完成后必须 invalidate（且启动前避免脏行回写），TX 发送前必须 clean。host 模拟里未 invalidate 读到 `100..107` 旧帧。
2. **错误直觉**：“DMA buffer 放局部数组/栈上没问题，函数没返回前一直在。”  
   **正确认识**：栈上 buffer 未对齐、大小难控，函数返回即失效；DMA 还在跑会写坏栈/其他数据。放静态/全局、按 cache line/传输宽度对齐，并考虑 MPU 保护。
3. **错误直觉**：“buffer 不是 `volatile`，但编译器不会动它。”  
   **正确认识**：普通 buffer 的 CPU 读写可被编译器重排/缓存到寄存器，尤其跨 DMA 使能/状态检查；需要编译器屏障，必要时 `volatile` 或 `__atomic`/DMA-API 的同步语义。仅 `volatile` 又不保证 CPU 级顺序与 cache。
4. **错误直觉**：“两个半缓冲放同一个数组，按 half 长度 clean/invalidate 就互不影响。”  
   **正确认识**：硬件按 32 B cache line 操作；两个 16 B 半缓冲共享一行，clean 一半会把另一行旧值写回、覆盖 DMA 数据。按 cache line 对齐并隔离，或合并为一次整行维护并明确所有权。
5. **错误直觉**：“DMA 配置完立刻使能，之后再补屏障。”  
   **正确认识**：clean/描述符/源地址必须在使能 DMA 前完成；缺少 `DSB`/编译器屏障可能让 DMA 看到旧配置或未写完的数据。顺序：准备数据 → clean → DSB → 使能 DMA → 等完成 → 清标志 → invalidate → barrier → CPU 使用。

## 进阶：再往深一层

- **MPU 给 DMA buffer 设 non-cacheable**：用 MPU 把 ping-pong buffer 区域设为 Normal non-cacheable（或 Device），从根上省掉 clean/invalidate，但 CPU 访问延迟上升；按数据吞吐与 CPU 使用权衡。
- **CCSIDR 查询 cache line 大小**：不同 Cortex-M7 实现/配置可能不同，运行时读 `SCB->CCSIDR`（或 CMSIS 常量）确认 line size，不要硬编码 32 假设到所有芯片。
- **Cache 维护的副作用**：`CleanInvalidateDCache_by_Addr` 对范围外同一行也会操作；按行对齐的 buffer 最小化误伤。DMA 描述符/数据分离可减少共享行。
- **Scatter-gather 与多通道**：SoC DMA 支持链表/多通道，雷达可按 chirp 排队；注意通道优先级、仲裁与内存带宽，避免高优先级 DMA 饿死 CPU 取指。
- **Linux 侧**：`CONFIG_DMA_API_DEBUG` 检查未同步的 DMA 映射；IOMMU/SMMU 提供设备地址隔离；`dma_alloc_coherent` 与 streaming API 的选择是驱动性能调优点。

## 动手练习

1. 在 `code/14_dma_pingpong.c` 的 `g_shared` 实验里，在 clean 前先 `cache_invalidate_range(g_shared, 32)`，观察 half1 是否还会被覆盖；解释为什么 invalidate 会丢掉 CPU 写入的 half0（若后再 clean 则无数据）。
2. 把 `HALF_SAMPLES` 改成 16（半缓冲 32 B），重新跑 false sharing 实验；为什么“共享一个 32 B 行”的结论会改变？对 `g_shared` 的对齐与总大小有什么要求？
3. 给 ping-pong 增加“CPU 处理 half0 耗时 10 个 tick、DMA 填 half1 只要 8 个 tick”的模型：当 CPU 还没处理完 half0，DMA 已回绕到 half0，记录溢出/覆盖次数；给出两种修复（加长 buffer、双缓冲 + 限速、丢帧）。
4. 把 `cache_clean_range` 改成只 clean 4 字节（`sizeof(uint16_t)*2`），在共享行场景下观察是否仍会写回整行；解释为什么 API 按地址范围请求、硬件按整行执行。

<details>
<summary>参考思路（先自己做再看）</summary>

1. 先 invalidate 会丢弃 cache 中脏的 half0，DMA 写的 half1 不再被覆盖；但 half0 的 `0xAAAA` 也没写回 SRAM，若需要保留 half0 应先 clean half0 所在独立行或分离布局。
2. 两个 32 B 半缓冲若不额外对齐，可能跨两行；`_Alignas(64)` 并加 padding 使每半各占一行，clean half0 不再碰 half1。总大小与对齐需让两半分别落在不同 line。
3. DMA 回绕会覆盖未处理的 half0；修复：增大 buffer/降低 ADC 速率、CPU 只看最新帧（丢帧计数）、用更多缓冲（三缓冲）或提高 CPU 处理优先级；必须显式设计 drop 策略。
4. CMSIS/硬件按 line 操作；即使请求 4 字节，clean 也会写回整条 32 B 行，因此共享行仍会被覆盖。布局隔离才是根治。

</details>

## 本章重点整理

- DMA 通道由 src/dst/count/宽度/递增/循环/中断/优先级描述；描述符机制用于 scatter-gather 与多缓冲。
- Ping-pong：DMA 填一半、CPU 处理另一半；HT/TC 中断做所有权交接；circular 模式下两半共享连续 buffer，要按 cache line 隔离。
- 对齐：传输宽度、FIFO/突发、cache line 都要对齐；buffer 不能放栈上；避免伪共享。
- Cache：RX 完成前/后按需要 clean/invalidate（防脏行回写 + 读新数据）；TX 发送前 clean；不要对 RX 做“DMA 后 clean”。
- 屏障：编译器屏障防重排，`DSB` 保证完成，`DMB` 保证顺序，`ISB` 刷新流水线；使能 DMA 前必须完成准备与 clean。
- CPU/DMA 并发靠所有权协议：半缓冲未交接前不碰；ISR 清标志后 invalidate 再通知。
- Linux DMA-API：`dma_alloc_coherent`（一致性内存）vs streaming `dma_map_*`/`dma_sync_*`（按方向同步）；`dma_wmb/rmb`；不要用 `virt_to_phys` 当 DMA 地址。

## 自我检核

- [ ] 能画出 ping-pong 的时间线，标出 HT/TC 时刻、CPU 处理的半缓冲与 DMA 正在写的半缓冲。
- [ ] 能解释 RX 与 TX 两个方向各需要 clean 还是 invalidate，以及“RX 先 DMA 后 clean”为什么错。
- [ ] 能说明为什么两个 16 B 半缓冲放在同一 32 B cache line 上会导致伪共享，以及如何修复。
- [ ] 能说出 `DMB`/`DSB`/`ISB` 与编译器屏障各自解决什么问题，并在 DMA 启动序列里放对位置。
- [ ] 能解释为什么 DMA buffer 不能放栈上，以及传输宽度/突发对齐错误会出现什么现象。
- [ ] 能把本章的裸机 cache 维护对应到 Linux 的 `dma_alloc_coherent`、`dma_map_single`、`dma_sync_single_for_cpu/device`。
- [ ] 能设计一个“CPU 处理慢于 DMA”的丢帧/覆盖策略，并说明如何统计丢帧。

## 延伸阅读

1. **《ARM Cortex-M7 Processor Technical Reference Manual》（ARM DDI 0489）与 Generic User Guide（DUI 0646）**：读 L1 cache、cache maintenance 操作（`DCCMVAC/DCIMVAC/DCCIMVAC`）、`CCSIDR`、DMB/DSB 章节。用于核对 Cortex-M7 cache line、clean/invalidate 语义与屏障要求；前提：了解 cache 基本概念。
2. **Linux kernel `Documentation/core-api/dma-api.rst` 与 `dma-api-howto.rst`**：读 coherent vs streaming DMA、`dma_map_single`/`dma_sync_single_for_cpu/device`、方向参数与 `DMA_ATTR_*`。把本章手工维护映射到内核标准 API；注意 `dma_alloc_coherent` 的 cache 语义。
3. **Linux kernel `Documentation/memory-barriers.txt`（DMA 与 IO 相关小节）**：读 `DMA and Memory Barriers`、`wmb`/`rmb`/`mb` 与 `dma_wmb`/`dma_rmb`。理解为什么 DMA 描述符/数据发布需要“先写数据、再写指针、再屏障”。
4. **《Linux Device Drivers》第 3 版第 15 章 “Memory Mapping and DMA”**：读 DMA 缓冲分配、流式映射与一致性内存。虽然 API 略有演进，解释了为什么裸机需要 clean/invalidate 而内核驱动用 DMA-API。
5. **STM32F7/H7 Reference Manual 的 DMA 与 cache 章节**：读 DMA 通道/流、FIFO、burst、circular 模式、HT/TC 标志与 D-cache 维护注意事项。可作为“Cortex-M7 + DMA”落地参考，对照本章模拟的 descriptor 与控制位。

下一章把 DMA/中断放进调度体系：RTOS 任务、优先级、信号量/互斥量、优先级反转、RM 调度、WCET、tickless 与看门狗。

→ [Ch 15 RTOS 与实时性](./15-rtos-and-real-time.md)
