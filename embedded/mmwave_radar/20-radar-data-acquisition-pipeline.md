# Ch 20 — 雷达数据采集流水线

> **目标**：把雷达 SoC 内部从 ADC 到跟踪的整条流水线串起来：DMA ping-pong、range/Doppler FFT、CFAR、angle、tracking 的职责与数据格式，HWA/DSP/CPU 分工，内存布局与带宽，帧时间戳、丢帧与背压；能建模处理时间预算并解释过载场景。
> **环境**：Linux x86_64，Python 3.14.4 + NumPy 2.5.5，`gcc 15.2.0`；运行 `.scratch/radar-env/bin/python` 下的纯仿真脚本。处理时间、HWA 吞吐和 CPU 倍率为模型假设，输出中已标注条件；真实数字需在目标芯片上实测。

## 为什么需要这个？

前面几章分别解决了：MMIC 怎么配（[Ch 16](./16-spi-radar-config.md)）、低速调试链路（[Ch 17](./17-i2c-uart-debug.md)）、原始数据怎么进来（[Ch 18](./18-lvds-csi2-raw-data.md)）、数据怎么发出去（[Ch 19](./19-automotive-ethernet.md)）。这一章把它们放进**同一个帧的时间轴**：

```text
ADC 采样 → DMA ping-pong → range FFT → Doppler FFT → CFAR → angle → tracking → 输出/CAN/Ethernet
```

在 PC 上写算法时，你关心的是“结果对不对”；在雷达 ECU 上，还必须回答：

- 这一帧有多少数据，要在多少毫秒内处理完？
- 哪些阶段放 HWA/DSP，哪些放 CPU？如果 CPU 也来跑 FFT 会怎样？
- 数据在内存里怎么摆，DMA/HWA 才能高效读写？每多一次整块拷贝要付多少带宽？
- 处理不过来时，是丢最旧的帧、丢最新的帧，还是让队列无限增长？
- 时间戳在哪个时刻打？帧率 20 fps 是否等于端到端延迟 50 ms？

这些问题答错，算法在离线数据上完美，上车后却表现为“帧率看着正常、目标延迟几百毫秒”“偶尔一帧距离谱全错”“CPU 占用不高但实时性崩了”。这一章用可运行的时间预算和丢帧模型，把这些量算清楚。

## 先建立直觉

先看一张端到端流水线图。注意 **采集（capture）和处理（process）是并行的**：ping-pong 缓冲让 ADC 写 A 缓冲时，处理单元读 B 缓冲。

```text
时间 →
ADC/MMIC      ┌── frame N capture ──┐          ┌── frame N+1 capture ──┐
              │ 64 chirps × 50 µs   │          │ 64 chirps × 50 µs      │
              ▼                     ▼          ▼                        ▼
ADC buffer    [======== bufA =======]         [======== bufB =========]
                                       │
处理流水线                             └─ range FFT → Doppler FFT → CFAR → angle → tracking
                                          （处理 frame N 时，frame N+1 已在写 bufB）

每帧固定节奏（20 fps）：
  0 ms ───────── capture N (3.2 ms) ──── 处理 N (~1 ms) ─────────────── 50 ms
  50 ms ──────── capture N+1 (3.2 ms) ── 处理 N+1 ───────────────────── 100 ms
```

再看数据格式的“变形记”。同一个帧，经过不同阶段后维度/类型都在变：

```text
ADC 原始（实数 int16）          range cube（复数 int16 / 4 B）        Doppler cube
[chirp][rx][sample]     ──FFT──► [rx][range][chirp] 或 [chirp][rx][range]  ──FFT──► 同尺寸复数
 4×64×256 = 128 KiB              4×256×64×4 B = 256 KiB                  CFAR → 检测点列表
                                                                               │
                                                                               ▼
                                                        angle FFT（跨 RX/虚拟阵）→ 点云/目标 → tracking
```

这里最重要的直觉：**每一级都在读写大块内存，带宽和布局比“算法复杂度”更早成为瓶颈**。range FFT 要读 128 KiB、写 256 KiB；Doppler FFT 再读写各 256 KiB；如果中间还做一次 dtype 转换或转置拷贝，带宽立刻翻倍。

## 端到端流水线与数据格式

### 各阶段输入/输出

| 阶段 | 输入 | 输出 | 典型格式 | 引擎 |
|---|---|---|---|---|
| ADC 采集 + DMA | MMIC 串行/CSI-2 帧 | ADC cube | `int16` 实数，`[chirp][rx][sample]` | ADC/串行接口 + DMA |
| Range FFT | ADC cube | range cube | 复数（I/Q 各 `int16` 或 `float32`） | HWA/DSP |
| Doppler FFT | range cube | Doppler cube | 复数，可与 range cube 同址/原地 | HWA/DSP |
| CFAR | Doppler cube 幅度/功率 | 检测单元列表（range/Doppler/幅度） | 小结构数组/位图 | HWA |
| Angle FFT | 检测单元 + 多 RX/虚拟阵数据 | 角度谱/DOA | 浮点/定点角度与置信度 | DSP/HWA |
| Tracking | 点云/检测 | 航迹（位置、速度、ID、时间戳） | 结构体数组 | CPU |

几个格式细节：

- **实数 vs 复数**：ADC 原始是实数 `int16`；做完 range FFT 后每个 range bin 是复数（I/Q 各一个数）。复数用 `int16 I + int16 Q` 占 4 B，或用 `float32` 占 8 B；后者精度/动态范围好但带宽翻倍，定点化取舍见 [Ch 29](./29-fixed-point-optimization.md)。
- **维度顺序**：`[chirp][rx][sample]` 是按采集顺序的“自然布局”；Doppler FFT 需要沿 chirp 维读取，若 chirp 不连续（stride 很大），cache/HWA 访存效率会下降。是否转置成 `[rx][range][chirp]` 要在“转置拷贝成本”和“Doppler 访存效率”之间权衡。
- **range cube 的“立方体”是逻辑概念**：物理上就是一块连续内存加 stride 描述；驱动、HWA 描述符和算法必须共享同一份 stride/维度约定，不能各算各的。
- **检测列表**：CFAR 后数据量骤降（几百个检测点 vs 几十万单元），后续 angle/tracking 的带宽很小；但检测列表要带 range/Doppler 索引和帧号，便于回溯。

### 内存占用示例

脚本按 4 RX、256 sample、64 chirp、复数 4 B 计算：

```text
ADC int16 cube        = 4 × 256 × 64 × 2 B = 128 KiB
complex range cube    = 4 × 256 × 64 × 4 B = 256 KiB
double-buffer ADC     = 2 × 128 KiB         = 256 KiB
+ 1 working cube      = 256 + 256           = 512 KiB
```

如果 range cube 和 Doppler cube 分开存，再加 256 KiB（总共 768 KiB）；如果 Doppler 原地做，可省下一块。实际 SoC 还要考虑 L2/DDR 分区、HWA 专用 RAM、对齐填充和共享内存，不能只看“数学上的字节数”。

## HWA / DSP / CPU 分工

雷达 SoC 通常有三种计算资源：

| 资源 | 强项 | 弱项 | 适合放什么 |
|---|---|---|---|
| HWA（硬件加速器） | 固定模式 FFT、CFAR、矩阵/相关运算，高吞吐低功耗 | 不灵活、描述符/内存布局约束多、调试困难 | range/Doppler FFT、CFAR、部分 angle 预计算 |
| DSP | 可编程、支持向量/定点指令、比 CPU 更适合信号处理 | 工具链/编程复杂，带宽受本地内存限制 | angle FFT、波束成形、复杂后处理、校准 |
| CPU（Cortex-M/R/A 等） | 灵活、控制流/协议/调度强 | 数值吞吐低、不适合大批量 FFT | tracking、关联、诊断、CAN/Ethernet 协议、状态机 |

脚本的模型假设 HWA 300 MHz、每 cycle 4 个 butterfly，range FFT 需要 256 个 256 点 FFT（每个 `128×8 = 1024` butterfly），Doppler 需要 `4×256 = 1024` 个 64 点 FFT（每个 `32×6 = 192` butterfly）。CFAR 假设 `4×256×64 = 65536` 个单元、每单元 2 cycle。结果：

| 阶段 | 引擎 | 模型耗时 |
|---|---|---:|
| range FFT（256×256pt） | HWA | 218.5 µs |
| Doppler FFT（1024×64pt） | HWA | 163.8 µs |
| CFAR（65536 cells） | HWA | 436.9 µs |
| angle FFT（64 det） | DSP | 5.6 µs |
| tracking（50 tracks） | CPU | 150.0 µs |
| **合计** | | **974.8 µs** |

采集本身占 `64 × 50 µs = 3200 µs`，帧周期 20 fps 是 50000 µs。处理约占帧周期的 1.9%，从采集结束到下一帧开始还有 45.8 ms 余量。**这个模型故意留了很大余量**，是为了让你先看清结构；真实系统里如果 HWA 要分时给多个雷达、或 CPU 还要跑 Linux/AUTOSAR 通信栈，余量会小得多。

如果把同样的 FFT/CFAR 全丢给 CPU（脚本按 HWA 阶段 ×20 的悲观倍率模拟，tracking 不变），服务时间变成 16.6 ms。20 fps 下还能跑，但到 50 fps（20 ms 周期）就只剩 3.4 ms 余量，到 100 fps（10 ms 周期）必然过载——这就是为什么雷达 SoC 要有 HWA/DSP。

## 内存布局、对齐与带宽

### 每帧搬多少字节

脚本按“最小必需流量”统计每个阶段的读写：

| 阶段 | 读 | 写 | 说明 |
|---|---:|---:|---|
| ADC DMA | — | 128 KiB | ADC 原始写入缓冲 |
| Range FFT | 128 KiB | 256 KiB | 读实数、写复数 range cube |
| Doppler FFT | 256 KiB | 256 KiB | 原地或分离都至少读写一遍 |
| CFAR | 256 KiB | ~1 KiB | 读 cube，写检测列表 |
| Angle/tracking | ~1 KiB | ~1 KiB | 只处理检测点 |
| **合计** | | **约 1282 KiB/帧** | 20 fps 下约 26.3 MB/s |

如果实现里在 range FFT 后复制一次 cube、在 Doppler 前又转置复制一次，每次整块拷贝是“读 256 KiB + 写 256 KiB”，两次额外拷贝就多 1024 KiB，总流量从 1282 KiB 涨到 2306 KiB（**+80%**），20 fps 下从 26.3 MB/s 涨到 47.2 MB/s。这还没算 cache miss、DMA 描述符和 HWA 重复读取。**能原地（in-place）就原地，能用 stride 描述就不要转置。**

### 对齐与 cache line

- 缓冲按 cache line（常见 32/64 B）和 DMA/HWA 要求对齐；脚本的 128 KiB/256 KiB 天然是 64 B 的倍数（`align64=True`）。
- 行/面尺寸也要看：一个 range bin 行 `256 × 4 B = 1024 B`，一个 RX 的 chirp 平面 `4 × 1024 = 4096 B`；如果增加 padding 让每行对齐，虽然多占内存，但能避免跨 cache line 的伪共享/拆分访问。
- 如果 ADC buffer 与 CPU/HWA 共享，必须明确“谁拥有缓冲”：DMA 写完后，CPU 读之前要 invalidate cache；CPU 写完描述符或数据交给 DMA/HWA 前要 clean cache，并加内存屏障。相关机制见 [Ch 14 DMA 与 cache 一致性](./14-dma-and-cache-coherency.md)。

### 布局选择的取舍

假设 `[chirp][rx][range]` 是 range FFT 的自然输出，那么 Doppler FFT 沿 chirp 方向访问，相邻 chirp 的同一 range bin 间隔为 `4 × 256 × 4 = 4096 B`（如果复数 4 B）。这会带来：

- 每次读一个 chirp 的同一 range 点，跨 4 KB stride，cache 行利用率低；
- HWA 的 gather/stride 能力若支持，可直接按 stride 读；若不支持，就得先转置。

另一种布局 `[rx][range][chirp]` 让 Doppler 连续，但 range FFT 写回时又变成跨 chirp 写（或需要重排）。没有“永远最优”的布局，只有“哪一级更贵、转置由谁做”的取舍。工程上常见做法是让 HWA 在 FFT 输出时直接按目标布局写（输出 stride 可配），从根源上避免一次整块转置。

## 帧同步、时间戳与丢帧/背压

### 帧同步与时间戳

帧同步链路由三部分组成：

1. **硬件触发**：chirp/frame 起始由定时器或 MMIC 触发，保证采样间隔稳定；
2. **帧号（frame_id）**：每帧递增，用于检测丢帧、重复帧和乱序；
3. **时间戳**：在 frame start（chirp 0）由硬件锁存，随帧元数据一路传递到 tracking 和输出（如 CAN/Ethernet 报文）。

为什么不能等处理完再取时间？脚本的第 4 节给出直观数字：frame N 在 0 µs 开始采集、3200 µs 采集结束、处理到 4175 µs 结束。如果此时才打时间戳，它已经比真实采集起点晚了 **4175 µs**；如果 100 fps 过载、队列里还压着 3 帧，晚得更多（+30 ms 量级）。下游融合/控制算法用这个时间戳做运动补偿时，会以为目标在“现在”，实际位置已经过时。

正确做法是把 `capture_start_ts` 和 `frame_id` 放在帧描述符/元数据里，处理每个阶段只传引用、不改时间戳；输出端用 `now - capture_start_ts` 计算数据年龄（age），用于监控延迟和丢弃过旧目标。

### 双缓冲、队列与背压

**双缓冲（ping-pong）** 解决的是“采集和处理并行”：

```text
bufA 所有权：  DMA 写（capture N） → 处理单元读（process N） → 归还 DMA（capture N+2）
bufB 所有权：  DMA 写（capture N+1） → 处理单元读（process N+1） → 归还 DMA（capture N+3）
```

缓冲归还前，处理必须完成；否则 DMA 会覆盖正在处理的数据（或处理读到半新半旧的帧）。因此“处理时间 + 中断延迟 + 排队抖动”必须小于缓冲复用周期。

**背压**在雷达链路里要小心：ADC/MMIC 不会因为你没处理完就停止采样，所以源端通常无法真正“暂停”。你能做的是：

| 策略 | 行为 | 结果 |
|---|---|---|
| 丢最旧（drop_oldest） | 队列满时丢最老、保留最新 | 延迟有界、数据最新；适合实时感知 |
| 丢最新（drop_newest） | 队列满时拒收新帧 | 保留已排队帧的完整性；延迟可能累积 |
| 不丢，扩大队列 | 队列无限/很大 | 不丢帧但延迟持续增长、内存耗尽；实时系统不可接受 |
| 流控（若链路支持） | 以太网 PAUSE/上层限速 | 只适用于可暂停的链路，不能暂停 ADC |

脚本的 `simulate()` 模拟了一个单处理器、队列容量 `cap`、到达间隔 `period`、服务时间 `service` 的事件系统，到达时刻是捕获完成（capture start + 3.2 ms）：

- 20/50/100 fps + HWA（服务 1 ms）：都不丢，平均/最大延迟 4.2 ms；
- 100 fps + CPU-only（服务 16.6 ms > 10 ms 周期）：50 帧里完成 31 帧、丢 19 帧（约 38%）；`drop_oldest` 平均/最大延迟 26.0/29.8 ms，`drop_newest` 为 32.1/36.4 ms；
- 100 fps + CPU-only + 队列容量 64：不丢帧，但队列最深 20，平均/最大延迟 182.7/345.5 ms——**帧率仍然是 100 fps 输入，但输出的是几百毫秒前的旧数据**。

这就是“帧率与延迟混淆”的量化版本：系统可以“不丢帧”，但完全不实时；也可以“保持实时”，但必须丢帧并让上层知道。量产设计通常选择有界队列（1–2 帧）+ 明确的丢帧策略 + 丢帧计数器/诊断，而不是无限队列。

## 底层机制：它是怎么运作的？

### 1. DMA 描述符与 ping-pong

DMA 不是“配一个源地址、目的地址就完事”。采集链路通常是描述符环（descriptor ring）：

```text
descriptor[0] → bufA (128 KiB) → 完成后中断/回写状态 → 处理占用
descriptor[1] → bufB (128 KiB) → 完成后中断/回写状态 → 处理占用
descriptor[2] → bufA ...
```

每个描述符包含缓冲地址、长度、所有权/状态位、可能的时间戳/帧号。CPU 在处理前检查状态位和帧号，处理完清状态/归还；如果处理慢于采集，描述符环会绕回正在使用的缓冲，造成覆盖——这时必须靠“处理 WCET < 帧周期”或硬件流控/丢弃来防。

### 2. Cache 一致性与所有权

DMA/HWA 和 CPU 共享内存时，cache 不会自动保持一致：

- **DMA 写、CPU 读**：DMA 写的是内存，CPU cache 里可能还是旧数据；CPU 读之前要 invalidate 对应 cache line（或把缓冲放在非 cacheable 区域）。
- **CPU 写、DMA/HWA 读**：CPU 的写可能还停在 cache 里；启动 DMA 前要 clean（写回）并保证顺序（memory barrier）。
- **HWA 写、CPU 读**：同理，HWA 的写完成后要做 cache 维护/屏障，再让 CPU 读。

如果缓冲放在 cacheable 内存里做 streaming DMA，按 [Ch 14](./14-dma-and-cache-coherency.md) 的 DMA-API 语义做 map/unmap 或显式 clean/invalidate；如果放在 TCM/专用 SRAM，访问快但容量小、可能需要手动搬运。不要用“我加了 `volatile`”代替 cache 维护——`volatile` 只阻止编译器优化，不会让 cache 失效。

### 3. HWA 描述符与流水线重叠

HWA 通常按“任务描述符”工作：输入地址、输出地址、FFT 点数、stride、窗函数、是否原位等。要让 HWA 持续忙，需要：

- 提前准备下一帧/下一阶段的描述符（双缓冲描述符队列）；
- 用完成中断或轮询状态位做同步，避免 CPU 在 HWA 忙时改同一块缓冲；
- 明确 HWA 的访存粒度/对齐/stride 限制，避免“算法上可行、硬件上不支持”的布局。

流水线级间也可以双缓冲：range 输出给 Doppler 时，Doppler 处理上一帧的 range cube，range 写当前帧的 cube；这能进一步重叠，但内存占用和同步复杂度更高。先用“帧级 ping-pong + 单帧内顺序处理”跑通，再考虑级间流水。

### 4. 时间戳域与对齐

雷达本地时钟、SoC 定时器、gPTP 时间（[Ch 19](./19-automotive-ethernet.md)）可能是不同的时间域。时间戳至少要有：

- 采集时刻（capture_start，硬件锁存）；
- 时钟源/域标识（本地定时器 or gPTP）；
- 帧号/序列号；
- 可选的处理完成时刻（用于测量处理延迟，不用于替代采集时刻）。

多传感器融合时，用 gPTP 把各雷达/摄像头时间戳对齐到同一时间域；如果只比较“谁先处理完”，会把处理负载误当成采集时间差。

## 对比与取舍

| 方案 A | 方案 B | 取舍 |
|---|---|---|
| HWA 做 FFT/CFAR | CPU 软件做 | HWA 吞吐高、功耗低，但布局/调试受限；CPU 灵活但 100 fps 下容易过载（脚本 16.6 ms > 10 ms） |
| DSP 做 angle/后处理 | HWA 做固定 angle | DSP 灵活、适合复杂算法；HWA 快但功能固定，改算法要改硬件/固件 |
| 原地 Doppler | 分离 range/Doppler cube | 原地省 256 KiB，但要注意输入输出重叠和 stride；分离更清晰但内存/带宽更高 |
| 转置成 `[rx][range][chirp]` | 保持 `[chirp][rx][range]` + stride | 转置让 Doppler 连续但多一次整块拷贝；保持布局省带宽，但 HWA/DSP 要支持 stride/gather |
| 队列深度 1 + 丢帧 | 大队列不丢帧 | 深队列保住每一帧但延迟可到几百 ms（脚本 345.5 ms）；实时系统要延迟有界，宁可丢帧并计数 |
| 处理结束后打时间戳 | 采集起点硬件锁存 | 结束后打实现简单但晚 4 ms 起、负载相关；采集起点锁存准确、需元数据传递 |

## 跑一遍：处理预算与丢帧仿真

脚本：[`code/20_pipeline_timing.py`](./code/20_pipeline_timing.py)。执行：

```bash
.scratch/radar-env/bin/python embedded/mmwave_radar/code/20_pipeline_timing.py
```

实测输出（Linux x86_64，Python 3.14.4）：

```text
== 1. memory footprint / bandwidth ==
ADC int16 cube = 131072 B (128 KiB), complex range/doppler cube = 262144 B (256 KiB)
double-buffer ADC 2x = 256 KiB; +1 working cube = 512 KiB; align64=True
ideal traffic/frame = 1282 KiB (1.25 MiB), @ 20 fps = 26.3 MB/s
with 2 extra cube copies = 2306 KiB/frame (+80%), @ 20 fps = 47.2 MB/s
in-place Doppler keeps footprint at 256 KiB but still reads+writes every element
HWA+CPU pipeline utilization = 1.9% of 50000 us frame period
== 2. per-frame processing budget (model) ==
  HWA range FFT (256x256pt)        218.5 us
  HWA Doppler FFT (1024x64pt)      163.8 us
  HWA CFAR (65536 cells)           436.9 us
  DSP angle FFT (64 det)             5.6 us
  CPU tracking (50 tracks)         150.0 us
  total processing = 974.8 us; acquisition = 3200 us; frame period = 50000 us
  deadline slack (capture end -> next frame start) = 45825.2 us

== 3. overload & drop policy (queue cap=1) ==
CPU-only service time model = HWA stages x20 + tracking = 16.6 ms
20 fps  HWA        period=  50ms service=  1.0ms cap=1  drop_oldest  -> done=50 drops= 0 lat avg/max=  4.2/  4.2 ms maxq=0
50 fps  HWA        period=  20ms service=  1.0ms cap=1  drop_oldest  -> done=50 drops= 0 lat avg/max=  4.2/  4.2 ms maxq=0
100 fps HWA        period=  10ms service=  1.0ms cap=1  drop_oldest  -> done=50 drops= 0 lat avg/max=  4.2/  4.2 ms maxq=0
100 fps CPU-only   period=  10ms service= 16.6ms cap=1  drop_oldest  -> done=31 drops=19 lat avg/max= 26.0/ 29.8 ms maxq=1
100 fps CPU-only   period=  10ms service= 16.6ms cap=1  drop_newest  -> done=31 drops=19 lat avg/max= 32.1/ 36.4 ms maxq=1
100 fps CPU-only   period=  10ms service= 16.6ms cap=64 drop_oldest  -> done=50 drops= 0 lat avg/max=182.7/345.5 ms maxq=20

== 4. ping-pong buffers and timestamp ==
frame N  : capture 0..3200 us -> bufA ; process 3200..4175 us (timestamp = capture start 0 us)
frame N+1: capture 50000..53200 us -> bufB ; process 53200..54175 us
end-of-processing timestamp on frame N would be 4175 us late; with 3 queued frames at 100 fps +30 ms more
consumer age = now - capture_ts; use capture_start latched by hardware at chirp 0
```

读输出时的正确姿势：

- 先看 `ideal traffic/frame` 与 `with 2 extra cube copies` 的 +80%：这是最容易被忽略的优化点；
- 再看 `total processing=974.8 us` 与 `frame period=50000 us`：20 fps 的余量很大，但不要把“余量大”当成“可以随便加拷贝/加队列”；
- 过载场景里，`cap=64` 的 `drops=0` 不是好事：最大延迟 345.5 ms 意味着输出严重过期；实时系统要看 average/max latency，而不是只看 drop 数；
- 时间戳示例中，采集起点 `0 us` 与处理结束 `4175 us` 的差异，就是为什么时间戳必须跟着帧元数据走。

## 踩雷集锦

1. **错误直觉：每级处理完把数据复制到下一块缓冲更清晰，多搬几 MB 无所谓** → **正确认识**：雷达数据是“大块、每帧重复”的，复制会被带宽放大。脚本里两次额外 cube 拷贝就让每帧流量从 1282 KiB 涨到 2306 KiB（+80%），20 fps 下 26.3→47.2 MB/s；用原地处理、可配 stride、zero-copy 描述符替代逐级拷贝。
2. **错误直觉：DMA 写完了 CPU 直接读就行，硬件内存是一致的** → **正确认识**：DMA/HWA 和 CPU 共享内存时 cache 不会自动同步。DMA 写后 CPU 读前要 invalidate，CPU 写后交给 DMA 前要 clean + 屏障；`volatile` 不能替代 cache 维护。放错顺序会出现“偶尔一帧旧数据/新老混合”。
3. **错误直觉：帧率正常（20 fps）就说明实时性没问题** → **正确认识**：帧率只表示“多久产出一帧”，不表示“这一帧有多旧”。脚本里 100 fps 输入、cap=64 时 drop=0，但最大延迟 345.5 ms；过载时要么丢帧保持低延迟，要么不丢帧但输出过期。要分别监控 fps、drop count 和 capture→output 延迟。
4. **错误直觉：时间戳可以等处理完再取，反正只差几毫秒** → **正确认识**：处理结束时间戳晚 4 ms 起，而且随负载/队列变化（+30 ms 量级）；融合和运动补偿会把它当成采集时刻。必须在 chirp 0/frame start 硬件锁存时间戳，随帧号/元数据传递，用 `now - capture_ts` 计算数据年龄。
5. **错误直觉：处理不过来就加大队列，反正不能丢数据** → **正确认识**：ADC 不会因队列满而停采；大队列只是把“丢帧”换成“延迟无限增长和内存压力”。实时系统要设队列上限和明确丢弃策略（通常 drop_oldest 保持最新），并统计丢帧数/原因，让上层知道数据不完整。

## 进阶：再往深一层

- **zero-copy 与 scatter-gather**：DMA/HWA 直接按描述符链读写多个分片，避免把数据拼成连续大块；代价是描述符管理和对齐要求更高，调试也更难。
- **级间双缓冲与流水线并行**：range、Doppler、CFAR 之间各放 ping-pong 缓冲，可让 HWA 同时处理不同帧的不同阶段；但内存占用、同步和 WCET 分析复杂度上升，先用帧级 ping-pong 跑稳再考虑。
- **定点化与精度**：range/Doppler cube 用 `int16` 复数可省一半带宽，但要注意溢出、缩放和 SQNR；定点 FFT/CFAR 的舍入/饱和策略见 [Ch 29 定点化优化](./29-fixed-point-optimization.md)。
- **实时调度与 WCET**：HWA 完成中断、DMA 中断、tracking 任务、通信任务的优先级和阻塞关系会直接影响“处理时间是否真的小于帧周期”；用 [Ch 15 RTOS 与实时性](./15-rtos-and-real-time.md) 的方法做 WCET/响应时间分析，别只看平均值。
- **性能测量**：用周期计数器/ETM/perf 分别测 DMA 完成、HWA 启动到完成、CPU 处理、排队等待，定位瓶颈到底在计算、内存带宽还是调度；相关方法见 [Ch 30 实时性能优化](./30-real-time-performance-tuning.md)。
- **端到端联调**：采集流水线的输出经 SOME/IP 或 CAN 发出（[Ch 19](./19-automotive-ethernet.md)/[Ch 21](./21-can-and-canfd.md)），时间戳要与 gPTP 域对齐；做 HIL 时把“帧号、采集时间戳、处理完成时间、输出时间”一起记录，才能定位延迟来自哪一段。

## 动手练习

1. 运行 `20_pipeline_timing.py`，把 `FPS` 从 20 改成 50 和 100，记录 HWA 场景的 utilization 和 deadline slack；再把它和 CPU-only 的 16.6 ms 对比，找出过载临界帧率。
2. 把 `N_RX` 从 4 改成 3、`N_SAMPLES` 改成 512，重新计算 ADC/cube 大小、每帧流量和 HWA 时间；说明哪些量线性增长、哪些随 `N log N` 增长。
3. 修改 `simulate()` 的 `cap` 为 2、4，分别在 100 fps CPU-only 下跑 `drop_oldest` 和 `drop_newest`，记录 drops、avg/max latency 和 maxq；画出“队列深度 vs 延迟/丢帧”的趋势。
4. 把脚本第 4 节的时间戳示例改成“处理结束后取时间戳”，计算在 20 fps 和 100 fps（含 3 帧排队）下时间戳误差；再说明如何用 `frame_id` 和 `capture_ts` 检测过期帧。
5. 在 `mem_report` 里增加“range cube 与 Doppler cube 分开 + 一次转置”的场景，计算额外流量与总带宽；讨论在你的目标芯片上应优先优化哪一段。

## 本章重点整理

- 雷达流水线：ADC 采样 → DMA ping-pong → range FFT → Doppler FFT → CFAR → angle → tracking；采集与处理通过双缓冲重叠。
- 数据格式：ADC 实数 `int16`，range/Doppler 为复数（4 B 定点或 8 B 浮点），CFAR 后变成小检测列表；维度/stride/字节序必须全链路一致。
- 内存与带宽：示例 ADC 128 KiB、复数 cube 256 KiB、双缓冲+工作区 512 KiB；理想流量约 1282 KiB/帧（26.3 MB/s@20fps），两次额外拷贝会 +80%（47.2 MB/s）。
- 分工：HWA 做固定高吞吐 FFT/CFAR，DSP 做灵活信号处理，CPU 做 tracking/协议/调度；CPU-only 在 100 fps 下 16.6 ms > 10 ms 会过载。
- 时间戳必须在采集起点（chirp 0）硬件锁存并随帧传递；处理结束再打时间戳会晚数毫秒到数十毫秒。
- 过载时增大队列只会增加延迟（脚本 cap=64 最大 345.5 ms）；实时设计要有界队列 + 明确丢帧策略 + drop/latency 监控。
- cache 一致性、描述符所有权、HWA stride/对齐是“算法正确但数据错”的高发区；相关机制见 Ch 14。

## 自我检核

- [ ] 不看笔记，能画出从 ADC 到 tracking 的完整流水线，并标出哪些阶段读/写多少字节、用 HWA/DSP/CPU 中的哪个。
- [ ] 给定 RX 数、sample 数、chirp 数、复数格式和帧率，能算出 ADC/range cube 大小与每帧读写流量。
- [ ] 能解释为什么两次额外的整块拷贝会让带宽 +80%，以及原地处理/stride/zero-copy 各自省在哪。
- [ ] 能说清 ping-pong 双缓冲的所有权转换，以及为什么处理必须在缓冲归还前完成。
- [ ] 能解释帧率、延迟、丢帧三者的区别，并用脚本的 cap=1 vs cap=64 结果说明“不丢帧不等于实时”。
- [ ] 能说出 DMA/HWA 与 CPU 共享缓冲时 clean/invalidate/屏障的使用时机，以及为什么 `volatile` 不够。
- [ ] 如果输出目标延迟突然变大但帧率仍是 20 fps，你会检查哪几处：队列深度、处理时间/WCET、时间戳位置、丢帧计数、协议发送排队？

## 延伸阅读

- **[Linux Kernel Documentation — DMA-API](https://docs.kernel.org/core-api/dma-api.html)** — 读哪里：streaming DMA、buffer ownership、`dma_map_single`/`dma_sync_single_for_cpu/device` 的语义；学什么：为什么“谁拥有缓冲”决定何时 clean/invalidate，以及 barrier 的位置；关联：本章 DMA/HWA 与 CPU 共享缓冲的 cache 维护规则。
- **[Linux Kernel Documentation — DMA-API HOWTO](https://docs.kernel.org/core-api/dma-api-howto.html)** — 读哪里：DMA 缓冲分配、对齐、cache 一致性与常见错误；学什么：对齐、coherent vs streaming 的取舍；关联：本章 128 KiB/256 KiB 对齐和 ping-pong 缓冲的工程做法。
- **[TI mmWave Radar Academy / Training](https://training.ti.com/mmwave-radar-training)** — 读哪里：雷达信号链、HWA/处理链、frame/chirp 采集与时间戳相关模块；学什么：真实雷达 SoC 如何把 ADC→DSP/HWA→tracking 映射到硬件；关联：本章流水线与 [Ch 31](./31-radar-soc-architecture.md) 的平台落地。
- **[TI Application Report — FMCW Radar Signal Processing（swra581b）](https://www.ti.com/lit/an/swra581b/swra581b.pdf)** — 读哪里：从 ADC 采样到 range/Doppler/angle 的处理推导；学什么：每级处理的数学和维度变化，帮助理解本章的 range/Doppler cube 布局；关联：[Ch 04](./04-range-processing.md)–[Ch 06](./06-angle-mimo.md) 与本章的数据格式。
- **Jane W. S. Liu《Real-Time Systems》（Prentice Hall）** — 读哪里：任务调度、响应时间分析、WCET 与排队/优先级反转相关章节；学什么：如何把“处理时间 < 帧周期”从平均值变成有保证的最坏情况分析；关联：本章时间预算、过载与丢帧模型的实时理论背景。

采集流水线和车载网络都打通后，下一章进入 Part 4 的车载通信与诊断：先从 CAN/CAN FD 的仲裁、位定时和错误处理开始。

→ [Ch 21 CAN 与 CAN FD](./21-can-and-canfd.md)
