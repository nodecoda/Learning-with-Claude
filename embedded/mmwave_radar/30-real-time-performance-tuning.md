# Ch 30 — 实时性能优化

> **目标**：用 cycle budget 和帧预算驱动优化；分清 CPU/DSP/HWA 的分工与 offload 成本；掌握 DWT、PMU、timer、host `perf` 等测量手段；理解 cache/TCM、内存带宽、DMA 重叠、向量化和编译选项的取舍；用最坏情况而不是平均延迟验收。

> **环境**：Linux x86_64（本机 Intel i7-7700，4 核 8 线程，L3 8 MiB），Python 3.14.4 + NumPy 2.5.5，gcc 15.2.0。MCU 侧 DWT/PMU 代码标 `guided`，未在目标板实测；host 基准数字只代表本机，不代表雷达 SoC。

## 为什么需要这个？

雷达是硬实时系统：帧周期固定（例如 50 Hz → 20 ms 一帧），ADC 采样、DMA 搬运、range/Doppler FFT、CFAR、跟踪、CAN 输出必须在下一帧来之前完成，并留出裕量。**平均延迟达标不等于实时达标**：偶尔一次 25 ms 的尾延迟就会丢帧、触发诊断甚至让域控收到过期目标。

更要命的是“优化错地方”：花两天把占 3% 的模块提速 2 倍，整体只快 1.5%；而占 60% 的 FFT 因为没管内存布局，带宽已经打满，换更快的核也没用。这一章的原则很朴素：**先算预算，再测，再改，再测**；每一次优化都要能回答“改的是不是热点、收益多少、代价是什么（精度/内存/功耗/可维护性）”。

## 先建立直觉

### 一帧的时间轴

把 20 ms 帧想成一条传送带，每个处理阶段占一段固定长度；传送带末端必须赶上下一帧的指针，中间还要留空给中断、DMA、诊断和抖动：

```
一帧 20 ms（50 Hz）的时间轴（示例预算，非实测）：
0 ms                                                        20 ms
├──┬────┬──────┬──────┬──────┬──────┬─────┬─────┬──────────┤
│采│DMA │range │Doppler│ CFAR │ 跟踪 │ 打包│ CAN │ 裕量/中断 │
│样│搬运│ FFT  │ FFT   │      │      │     │ TX  │ (预留 20%)│
└──┴────┴──────┴──────┴──────┴──────┴─────┴─────┴──────────┘
   ↑ ADC 连续写 ping-pong buffer     ↑ 必须在此前完成并出点
   └─ 若 HWA/DSP 与 DMA 重叠，某些阶段可并行
```

### 优化的循环

```
  预算（cycle/带宽） → 测量（min/median/p99/max + 分阶段）
        ↑                          │
        │                          ▼
  验证回归 ← 改动（一个变量） ← 定位热点（profiler/counter）
```

不要在没测过的情况下改代码；也不要把“平均值快了一点”当成优化成功。每一轮只改一个主要变量，记录原始数据。

## cycle budget：先算预算再写代码

基本公式：

```
可用周期数 = 时间预算 × 时钟频率
例：300 MHz 的 Cortex-R5F，20 ms 帧 → 300e6 × 0.02 = 6,000,000 cycles
例：1 GHz 的 C66x DSP，20 ms 帧 → 20,000,000 cycles
```

按阶段分配（**以下是用于练习的假设预算，不是某器件实测**）：

| 阶段 | 时间预算 | 300 MHz R5F 周期 | 放哪 |
|---|---|---|---|
| ADC 采样 + DMA | 与帧重叠 | 不占 CPU（DMA/中断） | ADC/DMA |
| Range FFT（256 点 × 4 RX × 64 chirp） | 6 ms | 1.8 M | HWA/DSP |
| Doppler FFT（64 点 × 256 range × 4 RX） | 6 ms | 1.8 M | HWA/DSP |
| CFAR + 点云 | 4 ms | 1.2 M | DSP/HWA 或 R5F |
| 跟踪 + CAN 打包 | 1 ms | 0.3 M | R5F |
| 诊断/监控/余量 | 3 ms | 0.9 M | R5F + 空闲 |

注意几个现实约束：

- **不是所有周期都能给算法**：中断、DMA 完成、watchdog 喂狗、诊断、AUTOSAR OS 调度、日志都要时间；工程上常留 20–50% 余量（安全关键项目更多）。
- **周期不等于时间**：cache miss、总线争用、DMA 抢占、频率降档都会让同样指令数变慢；所以预算要按最坏情况估计，再用实测校准。
- **HWA 的时间不按 CPU 周期算**：它有启动延迟、描述符处理、共享内存带宽和完成中断延迟；小任务 offload 可能比在 CPU 上做还慢。

## CPU / DSP / HWA 怎么分工

| 执行单元 | 擅长 | 不擅长 | 雷达里的典型任务 |
|---|---|---|---|
| 安全 MCU（R4F/R5F/TriCore） | 控制、诊断、通信、安全监控、确定性 | 大吞吐向量运算 | 启动/BIST、SPI 配雷达、CAN/UDS、看门狗、调度 |
| DSP（C674x/C66x/C7x） | 可编程信号处理、复杂算法、浮点/定点混合 | 功耗/面积高；共享内存带宽受限 | 跟踪、校准、复杂 CFAR、后处理、算法迭代 |
| HWA / SPT / 专用加速器 | 固定模式的 FFT、CFAR、点云、矩阵运算，能效高 | 功能固定、数据格式/对齐受限、调试难 | range/Doppler FFT、CFAR、波束形成等大吞吐热点 |

**offload 不是免费的**。把一段计算放到 HWA，要算：输入/输出数据搬运（DMA/共享 RAM 读写）、描述符准备、启动延迟、完成中断/轮询、格式转换/缩放、同步与错误处理。一个 20 µs 的小 FFT 如果启动+搬运要 15 µs，就不值得 offload。判断方法：分别测“CPU 直接算”“offload 含搬运”的端到端时间，而不是只看 HWA 吞吐。

## 底层机制：它是怎么运作的？

### 测量：profiling 工具箱

| 方法 | 分辨率/开销 | 能看到什么 | 适用 | 注意 |
|---|---|---|---|---|
| 软件打点/硬件定时器（读 timer 前后） | µs 级，开销小 | 阶段耗时、调用次数 | 快速定位 | 计时函数本身有开销；不要每样本打点 |
| GPIO 翻转 + 示波器/逻辑分析仪 | ns–µs，几乎无侵入 | 任务/ISR 时序、抖动、与外部事件对齐 | 硬件在环、ISR 延迟 | 需要硬件；翻转顺序别搞错 |
| DWT cycle counter（Cortex-M） | 1 cycle | 精确周期、函数/ISR 耗时 | MCU 性能分析 | 32 位会溢出；调试器可能占用 |
| PMU（Cortex-R/A、Linux perf） | 硬件事件 | cycles、instructions、cache miss、branch miss | 找热点/访存瓶颈 | 事件可用性依芯片；多路复用有误差 |
| 指令/跟踪（ETM/ITM/SWO） | cycle 级 | 指令流、分支、时间线 | 疑难时序/死锁 | 需要 trace 硬件与工具，数据量大 |
| 插桩/覆盖率/计数 | 高开销 | 调用频率、路径、最坏样本 | 找冷门慢路径 | 会改变时序，不能直接当性能数据 |

Host 上用 `perf` 的常用命令（本机安装了 perf，但容器内 `perf_event_paranoid` 限制导致 `perf stat` 报 “No supported events found”，所以下面按 `guided` 处理）：

```bash
perf stat -e cycles,instructions,cache-misses,branch-misses ./bench
perf record -g ./bench && perf report
```

在 Cortex-M 上用 DWT 需要先使能 trace（`DEMCR.TRCENA`）并清零 `CYCCNT`。下面代码是**guided，未在本机实测**，需在带 DWT 的 Cortex-M 目标板上编译运行：

```c
/* guided：Cortex-M DWT cycle counter 示例（需目标板；不同芯片 DWT 基址可能不同） */
#include <stdint.h>
#define DEMCR   (*(volatile uint32_t *)0xE000EDFCu)
#define DWT_CTRL (*(volatile uint32_t *)0xE0001000u)
#define DWT_CYCCNT (*(volatile uint32_t *)0xE0001004u)

static inline void dwt_init(void) {
    DEMCR |= (1u << 24);          /* TRCENA */
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1u;               /* CYCCNTENA */
}
static inline uint32_t cyc(void) { return DWT_CYCCNT; }
/* 用法：uint32_t t0 = cyc(); work(); uint32_t dt = cyc() - t0; */
```

注意：32 位 `CYCCNT` 在 300 MHz 下约 14.3 秒回绕，测量前后要用无符号减法；中断会算进时间，所以要么关中断测单个函数，要么同时记录中断次数。**不要**为了“精确”在热循环里频繁读 DWT，读计数器本身也有开销。

### cache / TCM 与内存带宽

CPU 快不等于数据来得快。雷达处理强依赖大数组（radar cube、FFT twiddle、CFAR 窗口），往往先撞上内存墙：

- **cache 行与步长**：顺序访问命中率高；按列遍历二维数组（stride 大）会反复 miss。本章 host 基准里，16M float（64 MiB）的 `sum_cols` 比 `sum_rows` 慢 **约 6.4x**（-O3），因为列访问每一步跨 16 KiB，cache/TLB 都不友好。
- **TCM（Tightly Coupled Memory）**：无 cache miss 的确定性内存，适合放中断栈、关键缓冲和需要稳定延迟的代码；容量小，要规划链接脚本。把热点数据放 TCM 之前先测是否真的受 cache miss 影响。
- **cache 污染**：DMA 写入大 buffer 会把有用的代码/数据挤出 cache；流式数据可用非临时/写穿属性或 cache 维护，避免污染。
- **DMA 一致性**：DMA 不经过 CPU cache。CPU 写的数据在 DMA 发出去前要 clean；DMA 写回的数据在 CPU 读之前要 invalidate；或者把 buffer 放非 cache 区/TCM。这是 Ch 14 的内容，做 overlap 时最容易忘。
- **内存布局**：AoS（`struct {range, vel, snr}` 交错）逐个字段访问效率低；SoA（分开的 `range[]`、`vel[]`）向量化更容易。FFT 也可用 split-complex（实部/虚部分开）提升 SIMD 效率，但接口和搬运要匹配。
- **减少拷贝**：零拷贝/原地处理/引用传递；每次 memcpy 16 MiB 在 20 ms 预算里可能就是 1–2 ms。先算带宽：`bytes / time = 所需 GB/s`，对照器件共享 RAM 带宽和总线竞争。

### DMA 与计算重叠

理想流水线是“采样第 N+1 帧的同时，计算第 N 帧”：

```
时间 →
ADC:    [frame N+1 采样................]
DMA:      [搬 N+1 → ping buffer]
HWA/DSP:        [处理 N: FFT → CFAR → 跟踪]
CPU:                  [N 的结果打包/CAN，同时配置下一轮描述符]
        ↑ 双缓冲：ping/pong 交替，避免 DMA 写正在算的 buffer
```

工程要点：

1. **ping-pong / 多缓冲**：至少双缓冲；DMA 写 A 时 CPU 算 B，下一次交换 A/B。多缓冲能吸收抖动，但增加内存和延迟。
2. **描述符与中断**：HWA/DMA 用链式描述符时，不要在传输中修改正在使用的描述符；完成中断要短，只做交换指针/置标志，重活放任务。
3. **overlap 的收益上限**：受最慢阶段限制（类似 Amdahl）；如果 DMA 搬运 12 ms、计算 10 ms，重叠后仍要 12 ms（不是 10 ms），还要算上启动/同步开销。
4. **同步与错误**：DMA 错误、HWA 超时、buffer overrun 要有计数和恢复路径；不要让一个卡住的 offload 把整个帧拖死。

### 向量化与 intrinsics

在改 intrinsics 之前，先看编译器能不能自动向量化：

```bash
gcc -O3 -fopt-info-vec -c embedded/mmwave_radar/code/30_bench.c -o /tmp/bench.o
```

本机实测会输出多处 `optimized: loop vectorized using 16 byte vectors`。自动向量化的常见条件：循环次数可判定、无跨迭代依赖、指针不别名（可用 `restrict` 告诉编译器）、数据对齐、内层循环连续访问。**但 `restrict` 不是魔法**：本章基准里 `dot_plain` 与 `dot_restrict` 在 -O3 下中位数是 1026.3 µs vs 1020.8 µs（差异在测量噪声内），因为编译器本来就能向量化这个简单循环。先看编译器报告和汇编，再决定是否手写 intrinsics。

需要手写时：

- ARM Cortex-M：CMSIS-DSP（`arm_fir_q15`、`arm_cfft_q15`）、`__SSAT`/`__QADD` 等；Cortex-M55/M85 有 MVE。
- ARM Cortex-R/A：NEON 或标量+编译器向量化；注意内存对齐和尾部处理。
- TI C66x/C7x：C6000 intrinsics、SIMD（SADD/MPY 等）、DMA 与 L1/L2 配置；C7x 支持更宽向量（查对应工具链指南）。
- 手写 intrinsics 的代价：可移植性差、调试难、可能破坏位精确性（尤其定点舍入/饱和），要有测试对照标量版本。

### 编译器 flags：有用，但不是许愿池

| flag | 作用 | 收益 | 风险/注意 |
|---|---|---|---|
| `-O0` | 不优化 | 调试方便 | 性能可能差 10–35x（本章实测 matmul_blocked 35x） |
| `-O2` | 常规优化 | 大多数场景的平衡点 | 某些循环展开/向量化不如 -O3 |
| `-O3` | 更激进向量化/展开 | 数值循环更快 | 代码变大、cache 压力、可能更慢；要实测 |
| `-Os` | 优化体积 | Flash 受限时 | 性能可能下降 |
| `-mcpu/-mfpu/-mfloat-abi` | 目标指令集/FPU | 用对硬件才有收益 | 配错直接 illegal instruction |
| `-flto` | 跨编译单元优化 | 内联/去虚化 | 链接时间变长；和 LTO 不兼容的代码要查 |
| `-ffast-math` | 放宽浮点语义 | 向量化/重排更快 | **改变数值结果**（NaN/Inf、结合律），安全关键代码慎用 |
| `-fstack-usage` / `-Wstack-usage` | 报告栈用量 | 防栈溢出 | 需要分析输出，不是自动修复 |
| `-fopt-info-vec` | 报告向量化 | 找没向量化的循环 | gcc 专有，输出多 |

本章 host 实测：从 -O0 到 -O3，`matmul_blocked` 中位数提速 **34.89x**，`matmul_ijk` 9.35x，`dot_plain` 2.24x；但对简单点积，-O2 已经接近 -O3（`dot_restrict` 1036.1 µs → 1020.8 µs，约 1.5%）。另一轮运行里 `sum_cols` 甚至出现 -O3（113823.8 µs）比 -O2（107993.6 µs）慢 5.4% 的情况。这不是说 -O3 不好，而是说**优化级别和代码形状、测量噪声、cache 状态相互作用，必须实测**，不能把 `-O3` 当开关。

### Amdahl 定律与最坏情况

### Amdahl：优化占比决定上限

如果程序里比例为 `p` 的部分被加速 `s` 倍，整体加速比：

```
Speedup = 1 / ((1 - p) + p / s)
```

脚本实测表格（节选）：

```text
    p      s=2      s=4      s=8     s=16
 0.50     1.33     1.60     1.78     1.88
 0.75     1.60     2.29     2.91     3.37
 0.90     1.82     3.08     4.71     6.40
 0.95     1.90     3.48     5.93     9.14
 0.99     1.98     3.88     7.48    13.91
```

例：20 ms 帧里 FFT 占 60%，FFT 加速 4 倍，理论帧时间 = `20 × (0.4 + 0.6/4) = 11 ms`，不是 5 ms。如果剩下的 8 ms 里还有 3 ms 是搬运/调度，继续只优化 FFT 收益越来越小；这时应该看内存带宽、DMA overlap 或把另一段也 offload。

### 最坏情况 vs 平均值

实时验收要看**分布**：至少记录 min / median / mean / p99 / max，并在最坏工况（满目标数、最大距离 bin、最高温度、CAN 总线繁忙、DMA 争用、cache 冷启动）下测。常见尾延迟来源：

- 中断风暴/高优先级任务抢占；
- cache miss、共享内存总线争用、DMA 突发；
- 最坏分支（目标数最多、CFAR 参考窗口边界、跟踪关联最复杂）；
- 频率降档/热保护、时钟抖动；
- 测量本身的开销（日志、GPIO、调试器停核）。

工程上给每阶段定 **budget + margin**（例如预算 8 ms、实测 p99 5 ms、留 3 ms 给中断/抖动），并在 HIL 上做长时间运行和故障注入。只报“平均 4.2 ms”在安全评审里通常过不了。

## 跑一遍：host 基准

```bash
.scratch/radar-env/bin/python embedded/mmwave_radar/code/30_bench.py
```

脚本会用 gcc 编译同一份 C 基准（-O0/-O2/-O3）并解析耗时，再跑 NumPy/Python 对比和 Amdahl 表。下面是一次本机实测（负载/温度会影响绝对值，多跑几次看趋势；**数字仅代表这台 Intel i7-7700 / 8 MiB L3 的 host，不代表雷达 SoC**）：

```text
-- gcc -O3 --
kernel                 min    median      mean       max
dot_plain           1019.6    1026.3    1032.3    1061.5
dot_restrict        1018.9    1020.8    1024.3    1050.7
sum_rows_16M       16838.8   17110.7   17145.1   17757.2
sum_cols_16M      108783.7  109125.1  109215.4  110076.9
matmul_ijk          1664.1    1741.9    1761.9    1955.7
matmul_ikj           706.0     755.2     744.9     766.5
matmul_blocked       508.9     540.1     540.1     571.9
```

关键读数：

- **cache 布局**：`sum_cols` 比 `sum_rows` 慢约 6.4 倍（109125.1 / 17110.7 µs），同样的浮点加法，只因为访问步长不同。
- **循环顺序/分块**：`matmul_ijk` 1741.9 µs → `matmul_ikj` 755.2 µs（2.31x）→ `matmul_blocked` 540.1 µs（相对 ijk 3.23x）。
- **优化级别**：`matmul_blocked` 从 -O0 的 18843.2 µs 到 -O3 的 540.1 µs，**34.89x**（相对 -O2 的 814.8 µs 也快 1.51x）；但简单点积 -O2→-O3 只快约 1.5%，说明收益依代码形状而定。
- **restrict 不保证提速**：`dot_plain` 与 `dot_restrict` 在 -O3 下差别很小（1026.3 vs 1020.8 µs），编译器已经能向量化；不要为了“看起来优化”到处加 `restrict`。

Python/NumPy 部分实测：

```text
sum-of-squares n=4096: python loop=117.4 us, numpy=4.6 us, speedup=25.6x (sink=4077.1/4077.1)
fft n=4096: first=1854.9 us, median=53.8 us, mean=54.5 us, p99=79.2 us, max=88.4 us
```

两个提醒：

1. **预热效应**：第一次 `np.fft.fft` 1854.9 µs，稳态中位数 53.8 µs，相差 **34.5 倍**（库初始化、plan、cache 冷）。如果只测第一次，会得出完全错误的结论；反过来，如果只测稳态，也可能漏掉启动时的最坏延迟。要明确你关心的是启动延迟还是稳态帧时间。
2. **尾延迟**：稳态中位数 53.8 µs，但 p99 79.2 µs、max 88.4 µs。实时系统要按 p99/最坏情况留预算，而不是只看中位数。

## 对比与取舍

| 优化手段 | 典型收益 | 代价/风险 | 什么时候用 |
|---|---|---|---|
| 改算法/减少计算量 | 最大（可能 2x+） | 可能影响精度/功能 | 永远先考虑 |
| 数据布局（SoA、对齐、连续） | 大（cache/带宽） | 接口改动、代码可读性 | 访存密集、列访问多 |
| 分块（tiling）/循环重排 | 大（cache 命中） | 代码复杂、边界处理 | 矩阵/FFT/CFAR 窗口 |
| DMA 与计算重叠 | 中–大（隐藏搬运） | 双缓冲/同步复杂度、内存 | 采样/搬运与计算可并行 |
| HWA offload | 大（吞吐/能效） | 启动/搬运/格式限制、调试难 | 固定大吞吐热点 |
| 编译器 flags | 小–大（依代码） | 可移植性、数值变化、代码膨胀 | 先在 -O2 测，再试 -O3 |
| 手写 intrinsics | 中（被自动向量化后常不大） | 可移植性差、维护成本 | 确认瓶颈且编译器没做好 |
| 降频/省电 | 省功耗 | 性能下降、延迟抖动 | 功耗受限且预算仍满足 |

## 踩雷集锦

1. **错误直觉：平均延迟 8 ms < 20 ms 预算，所以实时没问题。**
   **正确认识**：要盯 p99/max 和最坏工况；中断、DMA、cache miss、目标数最多、温度/频率变化都会拉长尾延迟。验收要写清“在什么工况下、多少帧、p99/max 多少、留多少 margin”，而不是一个均值。

2. **错误直觉：算力够就行，内存带宽不重要。**
   **正确认识**：很多雷达处理链是 memory-bound：同样的加法，列访问比行访问慢约 6.4 倍（本机实测）；共享 RAM 被 DSP/HWA/DMA 同时抢时，周期估计会失效。优化前先算字节/秒和访问模式，必要时用 TCM、SoA、分块、减少拷贝。

3. **错误直觉：编译选项直接上 -O3 + -ffast-math，肯定最快最省事。**
   **正确认识**：-O3 对简单循环收益可能很小（本章 -O2→-O3 点积只快约 1.5%，另一轮 `sum_cols` 甚至慢 5.4%），代码膨胀还会挤 cache；`-ffast-math` 会改变浮点结合律、NaN/Inf 行为，可能让定点/浮点对照和安全检查失效。要逐项实测、看汇编/向量化报告，并验证数值结果。

4. **错误直觉：基准里把计时、日志、首次调用都算进去，数据更真实。**
   **正确认识**：`printf`/UART/文件写入/每样本打点会严重扭曲耗时；首次调用包含初始化/预热，和稳态帧时间不是一回事。测量要区分冷启动与稳态，热路径不要放 I/O，必要时用内存环形日志、批处理，并报告测量本身的开销。

5. **错误直觉：先手写 intrinsics 把某个函数抠到极致，整体自然就快了。**
   **正确认识**：没 profile 就微优化，十有八九改错热点；即使热点对了，Amdahl 定律也限制收益（占 10% 的代码加速 10 倍，整体只快约 9%）。先测出热点和瓶颈类型（CPU/访存/等待/中断），再选算法、布局、overlap 或 offload，最后才轮到 intrinsics。

## 进阶：再往深一层

- **WCET（最坏执行时间）分析**：静态分析工具（如 aiT 类）结合硬件模型估算最坏路径，动态测量做校验；安全关键项目需要论证“测量覆盖了最坏情况”，而不是“跑了 1000 帧没超”。cache、分支预测、DMA 争用是 WCET 的主要难点。
- **cache 锁定与 TCM 规划**：把 ISR、调度器、关键循环放 TCM/锁定 cache，减少最坏情况抖动；代价是容量和灵活性。先用 PMU/counter 确认 cache miss 是瓶颈，再锁。
- **中断延迟与优先级**：测量从外设中断到 ISR 第一条指令、再到任务被唤醒的时间；注意优先级反转、关中断临界区、DMA 完成中断的延迟。Ch 13/15 的机制在这里兑现成数字。
- **Roofline 模型**：横轴算术强度（FLOP/Byte），纵轴性能；判断 kernel 是 compute-bound 还是 memory-bound，决定优化方向（提高并行/向量化 vs 减少搬运/提高复用）。
- **功耗/热与降频**：车规温度范围和功耗预算会影响持续性能；实验室冷机测得快，不等于 85°C/105°C 下仍满足帧预算。HIL 要覆盖温度/电压边界。
- **测量方法学**：固定 CPU 亲和性、关闭无关服务、重复多次取中位数/分位数、记录编译器版本和 flags、保留原始数据；host 基准用来验证算法/布局趋势，最终的 cycle 结论必须在目标板上用 DWT/PMU/GPIO 测。

## 动手练习

1. 跑 `code/30_bench.py`，把 `SUM_N` 从 4096 改成 1024/2048/8192，观察 `sum_cols/sum_rows` 比值如何随工作集大小变化，解释 cache 容量和 TLB 的影响。
2. 在 `30_bench.c` 里给 `matmul_blocked` 试 `BLK=8/16/32/64`，记录中位数，找出本机的最佳块大小；再解释为什么不是越大越好。
3. 写一个只测单帧的 Python 脚本，分别统计 `np.fft.fft` 第一次、稳态 median、p99、max；把 N 从 256 改到 8192，观察预热比例和尾延迟变化。
4. 用 Amdahl 公式算：若雷达帧 20 ms，DMA 搬运占 30%、FFT 占 50%、其余 20%。分别把 FFT 加速 4x、把搬运与计算完全重叠，理论帧时间各是多少？哪个更值得做？
5. **guided**：在 Cortex-M 目标板上用 DWT 测一个 64 点 Q15 FFT 的 cycles，记录 min/median/max，并与 PC 上的指令数估算对比；没有板子时，写出测量步骤、可能误差来源和需要的头文件/初始化代码。

## 本章重点整理

- 实时优化从预算开始：`可用周期 = 时间 × 频率`，按阶段分配并留足余量；周期不等于时间，要算内存/中断/DMA 争用。
- CPU/DSP/HWA 分工看任务形态；offload 要算搬运、启动、同步和格式转换的端到端成本。
- 测量工具各有边界：软件打点、GPIO+trace、DWT、PMU、perf、ETM；热路径避免 I/O 和频繁打点。
- cache/TCM/内存布局经常是真正的瓶颈；DMA 与计算 overlap 受最慢阶段和同步开销限制。
- 自动向量化优先于手写 intrinsics；`-O3`/`--fast-math` 不是万能，必须实测数值和性能。
- Amdahl 定律限制收益；实时验收看最坏工况的 p99/max 和余量，不看平均延迟。
- host 基准只验证趋势（本机数字不代表目标 SoC），最终结论要在目标板上测。

## 自我检核

- [ ] 给定 50 Hz 帧率和 400 MHz 主频，能算出每帧可用周期，并给出一条处理链的预算表（含余量）。
- [ ] 能解释为什么“DMA 搬运 12 ms + 计算 10 ms 完全重叠”后仍可能不是 10 ms，以及如何验证。
- [ ] 能说出 DWT、PMU、GPIO 翻转、软件打点各自的优缺点和适用场景。
- [ ] 能解释 cache 行、TCM、SoA/AoS、DMA 一致性如何影响雷达处理链的实测时间。
- [ ] 能根据 Amdahl 定律判断“继续优化 FFT”是否还值得，并给出下一步建议。
- [ ] 能设计一份实时性能验收报告：包含哪些工况、统计量（min/median/p99/max）、余量和测量开销说明。

## 延伸阅读

- **《Systems Performance: Enterprise and the Cloud》**（Brendan Gregg，第 2 版，Pearson，2020）：读前几章的 methodology、USE 方法和观测工具章节；把“先测再改、区分平均与尾延迟”的方法论迁移到嵌入式。
- **《Computer Architecture: A Quantitative Approach》**（John L. Hennessy、David A. Patterson，第 6 版，Morgan Kaufmann，2017）：读 memory hierarchy、cache、Amdahl 定律与数据级并行章节；补上本章内存带宽/分块/向量化的理论。
- **《What Every Programmer Should Know About Memory》**（Ulrich Drepper，2007，技术报告）：读 cache、TLB、内存带宽和 NUMA 相关章节；理解为什么 `sum_cols` 会比 `sum_rows` 慢数倍（本章实测约 6.4 倍）。虽然年代较早，cache 层次原理仍适用。
- **ARM Cortex-M/Cortex-R 技术参考手册（Arm 官网）**：读 DWT、ITM、PMU、CoreSight 相关章节；查 `CYCCNT`、事件计数器和 trace 的具体寄存器语义，按具体核型号确认。
- **Linux `perf` 文档与 man page（`perf-stat(1)`、`perf-record(1)`）**：读事件列表、`-e` 用法、采样与报告流程；在 host 上验证 cache miss、分支预测和热点定位，再到目标板找对应 PMU 事件。

性能测量回答了“快不快、稳不稳”，接下来把这套实时思维放到雷达 SoC 的具体架构上。

→ [Ch 31 雷达 SoC 平台架构](./31-radar-soc-architecture.md)
