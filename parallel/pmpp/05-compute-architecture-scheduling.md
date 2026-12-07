# Ch 5 — 计算架构与调度：SM、warp、block 与 occupancy

> **目标**：建立 GPU 执行模型的硬件层心智图：一个 SM 里有哪些资源、warp 怎么以 SIMT 方式执行、block 怎么被调度到 SM、warp divergence 为什么让同一段代码跑两遍、occupancy 由哪些资源共同决定。学完你能手算一个 block 的 occupancy 上限，能解释“为什么 100% 和 50% 可能一样快、25% 开始掉、3.1% 崩掉”，并能写一个微基准验证 divergence 的代价。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，640 FP32 lane，1455–1911 MHz，65536 寄存器/SM，96 KiB shared/SM，2048 thread/SM，64 warp/SM），CUDA 12.4.131。实验在 `/tmp/pmpp-lab/ch05/` 下编译运行；`07_occupancy` 数据引用课程基线并注明本次复跑。

---

## 为什么需要这个？

同样一个 kernel，block 从 256 改成 32，可能因为 block 槽位把 occupancy 压到 50%；再加 48 KiB shared memory，occupancy 掉到 3.1%，时间可能差一个数量级。这些不是“调参玄学”，而是 SM 里几种资源共同限制的结果。

如果不理解硬件，你会得到两种坏习惯：

- 看到某个 block size 快，就把它当万能配置；
- 看到 occupancy 低，就以为一定要把它拉满。

PMPP 第 4 章的作用，是把“kernel 代码”翻译成“SM 上真实发生的事”。这一章回答：

1. **SM 里有什么**：scheduler、register file、shared/L1 各自限制什么？
2. **warp 怎么跑**：32 个线程为什么共享一条指令流？divergence 的代价从哪来？
3. **block 怎么调度**：为什么 block 之间没有顺序保证？wave 和 tail 是什么？
4. **occupancy 怎么算**：线程、block、寄存器、shared memory 四个上限怎么取 min？

---

## 先建立直觉：SM 是一栋楼，warp 是班车

```
GPU（5 个 SM，本机 GTX 1050）
┌─────────┬─────────┬─────────┬─────────┬─────────┐
│  SM 0   │  SM 1   │  SM 2   │  SM 3   │  SM 4   │
└─────────┴─────────┴─────────┴─────────┴─────────┘

单个 SM（Pascal GP107）：
┌──────────────────────────────────────────────────────────┐
│  ┌───────────┐ ┌───────────┐ ┌───────────┐ ┌───────────┐ │
│  │scheduler 0│ │scheduler 1│ │scheduler 2│ │scheduler 3│ │
│  │ 32 FP32   │ │ 32 FP32   │ │ 32 FP32   │ │ 32 FP32   │ │
│  │ + LD/ST   │ │ + LD/ST   │ │ + LD/ST   │ │ + LD/ST   │ │
│  │ + SFU     │ │ + SFU     │ │ + SFU     │ │ + SFU     │ │
│  └───────────┘ └───────────┘ └───────────┘ └───────────┘ │
│                                                          │
│  register file：65536 × 32-bit                           │
│  shared memory：96 KiB/SM（block 上限 48 KiB）            │
│  常驻上限：64 warp = 2048 thread                          │
└──────────────────────────────────────────────────────────┘
```

本机 Pascal GP107 单个 SM 的关键数字（`cudaGetDeviceProperties` + 文档）：

| 资源 | 数值 | 直接限制什么 |
|---|---|---|
| FP32 lane | 128（4 scheduler × 32） | 每周期最多 128 个 FP32 运算 |
| warp 槽位 | 64 | 常驻 warp 上限 |
| thread 上限 | 2048 | 常驻线程上限 |
| 寄存器 | 65536 × 32-bit | 每线程寄存器数 × 线程数 |
| shared memory | 96 KiB/SM（block 上限 48 KiB） | 每 block 的 shared 预算 |
| block 槽位 | 32 | 小 block 的 occupancy 上限 |
| L2（全芯片） | 1 MiB | 跨 SM 的数据复用 |
| DRAM 带宽 | 112.1 GB/s | 带宽受限 kernel 的天花板 |

4 个 scheduler 每个周期可以各发一条 warp 指令，所以一个 SM 每周期最多发射 4 条 warp 指令（不等于 4 条线程指令；每条 warp 指令覆盖 32 个 lane）。这就是为什么“warp 数够多”能让 scheduler 总有活干。

把 SM 想成一栋楼：

- **scheduler** 是调度员，每个周期从“就绪的 warp”里挑一个，发一条指令；
- **register file** 是每个线程的私人储物柜，线程多了、每个线程用的寄存器多了，就装不下；
- **shared memory / L1** 是同楼层共享的白板，block 内线程可以读写，但容量有限；
- **warp** 是班车，32 个线程一起上车、一起执行同一条指令。

一个 block 被分配到某个 SM 后，它的线程被切成若干个 warp（每 32 个一组）。一个 SM 可以同时驻留多个 block，只要资源够。block 之间**没有**顺序保证，也**不能**用 `__syncthreads()` 跨 block 同步。

---

## 底层机制：warp、SIMT 与 lockstep

### warp 是调度单位

一个 warp 固定 32 个线程（sm_61）。硬件为每个 warp 维护一个程序计数器（PC）和一个 active mask；scheduler 每个周期选一个 warp，取一条指令，32 个 lane 同时执行。

```
warp 内的 32 个 lane：

lane:   0   1   2   3  ...  31
      ┌───┬───┬───┬───┬───┬───┐
      │ T │ T │ T │ T │...│ T │   同一个 PC，同一条指令
      └───┴───┴───┴───┴───┴───┘
```

这就是 **SIMT（Single Instruction, Multiple Threads）**：指令是单条的，线程是多份的。它和 CPU 的 SIMD 相似，但有区别：SIMT 的每个线程有自己的寄存器、自己的分支条件，硬件用 active mask 处理“哪些 lane 参与这条指令”。

“lockstep” 是常见说法：同一 warp 的 lane 在同一周期执行同一条指令。严格说，Pascal 上同一条指令的 32 个 lane 是一起发射的；不同 warp 之间完全独立，scheduler 可以交替发射。

### warp divergence：同一 warp 里的两条路

如果分支条件在 warp 内不一致：

```cuda
if (threadIdx.x & 1) {
  // path A：奇数 lane
} else {
  // path B：偶数 lane
}
```

Pascal 的 warp 只有一个 PC，不能同时跑两条路。硬件会：

1. 先让 active mask 只包含走 path A 的 lane，执行 path A；
2. 再让 active mask 只包含走 path B 的 lane，执行 path B；
3. 在汇合点恢复完整 mask。

```
divergent：                    warp-uniform：
lane 0..31                      lane 0..31
  ┌───── path A ─────┐            ┌───── path A ─────┐
  │ mask: 奇数 lane   │            │ mask: 全部 lane   │
  └───────────────────┘            └───────────────────┘
  ┌───── path B ─────┐            （只执行一条路）
  │ mask: 偶数 lane   │
  └───────────────────┘
  两条路串行 → 约 2× 时间          一条路 → 1× 时间
```

关键点：**divergence 的代价不是“线程数变少”，而是“两条路径的指令都被发射”**。如果两条路径各有 10 条指令，warp 要发射 20 条，而不是 10 条。

### block 调度与 wave

kernel launch 后，GigaThread 引擎把 block 分给 SM。分派顺序不保证是 `blockIdx.x` 从小到大，也不保证一个 block 固定在某个 SM。对程序员可见的只有两点：

- block 之间不能假设执行顺序；
- 每个 block 最终会被某个 SM 执行。

如果一个 SM 能同时驻留 8 个 block，5 个 SM 就是 40 个 block 一波（wave）。320 个 block 需要 8 波：

```
wave 0: block 0..39     （示意，实际顺序不保证）
wave 1: block 40..79
...
wave 7: block 280..319
```

最后一波如果只有 8 个 block，就有 32 个 block 的空位闲置，这叫 **tail effect**。N 很大时 tail 占比小；N 很小或 block 数刚好差一点时，tail 会明显拉低利用率。

### 实测：grid 大小与 wave 量化

用一个每线程 20,000 次依赖 FMA 的 kernel，block 固定 256，只改 grid：

```cuda
// /tmp/pmpp-lab/ch05/waves.cu（核心）
__global__ void work(float* out, int iters) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  float x = tid * 1e-7f;
#pragma unroll 8
  for (int k = 0; k < iters; ++k) x = fmaf(x, 1.0000001f, 1e-9f);
  if (x == 1e30f) out[0] = x;
}
```

本机实测（60 次中位数）：

```
 grid  waves    GFLOP  time(ms)    TFLOP/s
   40      1    0.410     0.259       1.58
   41      2    0.420     0.328       1.28
   80      2    0.819     0.527       1.55
   81      3    0.829     0.569       1.46
  160      4    1.638     1.056       1.55
  161      5    1.649     1.057       1.56
  320      8    3.277     2.073       1.58
```

40 个 block 刚好填满 5 SM × 8 block；41 个 block 只多 2.5% 的工作，时间却多了 27%（0.328 vs 0.259 ms），吞吐从 1.58 掉到 1.28 TFLOP/s。但注意：**它没有慢到 2×**。原因是 block 调度是动态的：第 41 个 block 不必等一整波结束，只要某个 SM 空出一个槽位就会开始，和剩余的 block 重叠。wave 模型给出的是“最坏情况的上界”，真实 tail 往往被这种重叠部分掩盖。81 与 80 相差约 8%，说明多出的 block 确实有代价；161 与 160 几乎相同，说明当每个 block 的工作足够长、调度重叠充分时，tail 可以被掩盖。

这个实验说明两件事：grid 刚好跨过 wave 边界时效率会掉；但不要用“ceil(block/40)”直接预测时间，实际调度比理想 wave 更灵活。

---

## 实验 1：divergence 微基准

目标：同一份“有效工作”，比较三种分支形态。

```cuda
// /tmp/pmpp-lab/ch05/divergence.cu（核心）
__device__ __forceinline__ float work_a(float x, int iters) {
#pragma unroll 8
  for (int k = 0; k < iters; ++k) x = fmaf(x, 1.0000001f, 1e-9f);
  return x;
}
__device__ __forceinline__ float work_b(float x, int iters) {
#pragma unroll 8
  for (int k = 0; k < iters; ++k) x = fmaf(x, 1.0000002f, 2e-9f);
  return x;
}

__global__ void uniform(float* out, int iters) {          // 全部走 A
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  out[tid] = work_a(tid * 1e-7f, iters);
}

__global__ void diverge(float* out, int iters) {          // warp 内一半 A、一半 B
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  float x = tid * 1e-7f;
  if (threadIdx.x & 1) x = work_b(x, iters);
  else                 x = work_a(x, iters);
  out[tid] = x;
}

__global__ void warp_uniform(float* out, int iters) {     // 整个 warp 走同一条
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  float x = tid * 1e-7f;
  if ((threadIdx.x >> 5) & 1) x = work_b(x, iters);
  else                        x = work_a(x, iters);
  out[tid] = x;
}
```

`total threads = 5 SM × 2048 × 8 waves = 81,920`，block 256，`iters = 50,000`，每个线程做 2×50,000 FLOP。event 计时，60 次取中位数：

```
SM=5, total threads=81920, block=256, grid=320, iters=50000
uniform      median   5.228 ms   useful  1.57 TFLOP/s
diverge      median  11.185 ms   useful  0.73 TFLOP/s
warp_uniform median   6.003 ms   useful  1.36 TFLOP/s
diverge / uniform = 2.14x
```

三个结果分别说明：

- `uniform`：1.57 TFLOP/s，接近本机 FP32 峰值 1.86 的 84%（`#pragma unroll 8` 摊薄了循环开销）。
- `diverge`：2.14× 时间，useful 吞吐减半。warp 内一半 lane 走 A、一半走 B，两条 FMA 链被串行发射。
- `warp_uniform`：1.36 TFLOP/s，接近 uniform。每个 warp 内部走同一条路，不同 warp 走不同路，不构成 warp divergence；多出的约 15% 来自分支与代码布局。

`useful TFLOP/s` 的分母是“每个线程 2×ITERS FLOP”，divergent 版本为了让同一 warp 的两条路都跑完，实际发射的指令数约为 2×，所以 useful 吞吐减半，而硬件发射量并没有减少。这正是 divergence 的成本。

并发占用 GPU 时，绝对吞吐会明显下降（本次复跑在另一任务占卡时得到 uniform 0.83 / diverge 0.40 TFLOP/s），但 `diverge / uniform` 仍稳定在 2.1× 左右。看 divergence 的代价时，比值比绝对 TFLOP/s 可靠。

补充两点：

- 编译器可能把短分支 if-convert 成 predication（两条路径都执行，用谓词屏蔽），这时的代价和 divergence 类似：两条指令流都占发射槽。
- Volta（sm_70）之后有 independent thread scheduling，warp 内不同 lane 可以有不同的 PC，divergence 的细节变了；本机 sm_61 是经典的“单 PC + active mask”模型，本章结论以此为准（Volta+ 的差异标 guided，不在本机验证）。

---

## 实验 2：occupancy 与延迟隐藏

### occupancy 的定义

**占用率（occupancy）** 是“每 SM 实际常驻的 warp 数”除以“每 SM 最大 warp 数”：

```
occupancy = active warps / 64        （本机 2048 thread/SM = 64 warp）
```

它衡量的是“SM 里有多少可切换的 warp 来掩盖延迟”，不是“GPU 有多忙”，也不是“性能一定高”。

### 四个上限取 min

一个 block 能在 SM 上驻留多少个，由四个资源共同限制：

```
active_blocks_per_sm = min(
    2048 / block_threads,                 // 线程上限
    32,                                   // block 槽位上限
    65536 / (regs_per_thread * block_threads),  // 寄存器上限
    96 KiB / smem_per_block               // shared memory 上限
)
occupancy = active_blocks_per_sm * block_threads / 2048
```

寄存器分配有粒度：sm_61 以 8 个寄存器为单位分配，35 个寄存器会按 40 个算。这个细节会让“纸面除法”和 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 的结果差一个 block。

### 手算一个 block 的 occupancy

以 256-thread block 为例：

| 配置 | 线程上限 | 寄存器上限 | shared 上限 | 实际 active/SM | occupancy |
|---|---|---|---|---|---|
| 256 thr, 0 KiB smem, 5 regs | 8 | 32 | 无限制 | 8 | 100% |
| 256 thr, 24 KiB smem | 8 | 32 | 96/24 = 4 | 4 | 50% |
| 256 thr, 48 KiB smem | 8 | 32 | 96/48 = 2 | 2 | 25% |
| 64 thr, 48 KiB smem | 32 | 32 | 2 | 2 | 6.25% |
| 32 thr, 48 KiB smem | 32（槽位） | 32 | 2 | 2 | 3.1% |

第一行的寄存器上限：5 个寄存器按 8 个分配，`8 × 256 = 2048`，`65536 / 2048 = 32`，不是瓶颈。线程上限 `2048/256 = 8` 先到，所以 8 个 block。

第二行：shared memory 先到，`96 KiB / 24 KiB = 4`，occupancy `4 × 256 / 2048 = 50%`。

第三行：`96/48 = 2`，`2 × 256 / 2048 = 25%`。

第四、五行：block 只有 64 或 32 个线程，shared 仍允许 2 个 block，于是只有 128 或 64 个线程常驻。32-thread block 即使没有 shared memory，也会被 32 个 block 槽位卡在 `32 × 32 = 1024` 线程，即 50% 上限。

### 寄存器受限的例子

一个刻意用 32 个累加器的 kernel：

```cuda
__global__ void reg_heavy(float* out, float seed) {
  float a[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) a[i] = seed + i;
#pragma unroll 1
  for (int k = 0; k < 2000; ++k) {
#pragma unroll
    for (int i = 0; i < 32; ++i) a[i] = fmaf(a[i], 1.0001f, 0.1f);
  }
  float s = 0;
#pragma unroll
  for (int i = 0; i < 32; ++i) s += a[i];
  if (s == 1e30f) out[0] = s;
}
```

`nvcc -Xptxas -v` 报告：

```
ptxas info    : Used 35 registers, 332 bytes cmem[0], 8 bytes cmem[2]
block=256 reg_heavy active/SM=6 occupancy=75.0%
```

手算：35 按 8 的粒度向上取整到 40；`40 × 256 = 10,240`；`65,536 / 10,240 = 6.4`，向下取整 6 个 block；`6 × 256 / 2048 = 75%`。寄存器压力把 occupancy 从 100% 拉到了 75%。

### 实测：occupancy 与吞吐

跑 `/tmp/pmpp-lab/ch05/occupancy.cu`（固定总线程 81,920，每个线程 20,000 次依赖 FMA）：

```
maxThreadsPerSM=2048, sharedPerSM=98304 B, regsPerSM=65536, maxBlocksPerSM=32
 block     smem   active   threads occupancy   time(ms)
   256       0K        8      2048    100.0%      2.464
   256      24K        4      1024     50.0%      2.193
   256      48K        2       512     25.0%      3.058
    64      48K        2       128      6.2%     10.398
    32      48K        2        64      3.1%     20.793
```

每个配置的总 FLOP 是 `2 × 20,000 × 81,920 = 3.277 GFLOP`。换算成吞吐：

| occupancy | 时间 | TFLOP/s | 观察 |
|---|---|---|---|
| 100% | 2.464 ms | 1.33 | 饱和 |
| 50% | 2.193 ms | 1.49 | 与 100% 基本持平（噪声范围内略快） |
| 25% | 3.058 ms | 1.07 | 开始下降 |
| 6.2% | 10.398 ms | 0.32 | 明显不足 |
| 3.1% | 20.793 ms | 0.16 | 约 1/8 吞吐 |

课程基线（`07_occupancy` 的多次测量）给的是：100% 约 2.361 ms / 1.4 TFLOP/s，50% 约 2.304 ms / 1.4，25% 约 3.151 ms / 1.0，3.1% 约 23.645 ms / 0.1。本次复跑的趋势一致；绝对值随 boost 时钟波动，不要死记毫秒数。

本章的 `divergence`、`occupancy`、`waves`、`reg_heavy` 都用 `compute-sanitizer --tool memcheck` 跑过，均为 `ERROR SUMMARY: 0 errors`（这些微基准只有一次 `out[...]` 写入，sanitizer 主要确认没有越界）。

### 边界实验：launch 配置本身就可能非法

occupancy 算的是“资源够不够住下”，但有些配置连 launch 都过不了：

```cuda
k<<<1, 2048>>>();                    // 每 block 超过 1024 thread
k<<<1, 1024, 64 * 1024>>>();         // 默认每 block shared 上限 48 KiB
```

本机输出：

```
block=2048 -> invalid configuration argument
block=1024, smem=64KiB -> invalid argument
```

这两类是同步错误：`cudaGetLastError()` 在 launch 后立刻就能拿到。它们和 Ch 3 的异步越界不同——配置错误不会让 kernel 跑一半再报，而是根本不启动。

### 为什么 100% 和 50% 可能一样快

FMA 的延迟只有几个周期。一个 scheduler 只要有足够多的就绪 warp 轮换，就能把延迟盖住：

- 100%：64 warp/SM，每个 scheduler 16 warp；
- 50%：32 warp/SM，每个 scheduler 8 warp；
- 25%：16 warp/SM，每个 scheduler 4 warp。

前两档都“够用”，所以吞吐饱和；25% 时每个 scheduler 只剩 4 个 warp，遇到依赖链和指令延迟开始露出空隙；3.1% 时只有 2 个 warp/SM，平均每个 scheduler 半个 warp，发射槽大量闲置。

这就是“occupancy 是手段，不是目标”的量化版本：**先保证够用的 occupancy，再用 profiling 找真正的瓶颈**。对内存受限的 kernel，所需 occupancy 可能更高，因为 DRAM 延迟是几百个周期；对计算密集、ILP 高的 kernel，较低 occupancy 也可能跑满。

---

## 对比与取舍：高 occupancy vs 高 ILP

| 策略 | 做法 | 优点 | 代价 | 适用 |
|---|---|---|---|---|
| 高 occupancy | 小 block、少寄存器、少 shared | 容易掩盖内存延迟 | 每线程可用寄存器少，可能 spill | 内存受限、分支多 |
| 高 ILP | 每线程多元素、多个累加器 | 单线程内重叠访存/计算 | 寄存器压力大，occupancy 降低 | 计算密集、访存规则 |
| 大 block | 256/512/1024 线程 | block 数少，调度开销低 | 资源碎片，tail 更明显 | 数据量大、资源充足 |
| 小 block | 32/64 线程 | 调度灵活，易填满 | 受 block 槽位限制，occupancy 上限低 | 资源紧张、不规则负载 |

PMPP 后面会反复出现这个取舍：Ch 6 的 tiling 用 shared memory 换带宽，Ch 7 用 ILP/向量化提高每线程工作量，Ch 12 的 reduction 用 warp shuffle 减少 shared memory 和同步。没有一种配置对所有 kernel 最优。

---

## 踩雷集锦

1. **认为 occupancy 越高一定越快** → 100% 和 50% 在本机可能基本一样快；25% 才明显下降。occupancy 只是“有没有足够的 warp 掩盖延迟”，不是性能本身。
2. **只用 block 数估 occupancy** → 寄存器、shared memory、block 槽位都会限制。用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 或 `-Xptxas -v` 手算。
3. **把 warp 当成 32 个独立线程** → Pascal 的 warp 共享 PC；分支在 warp 内不一致会串行执行两条路径。能改成 warp-uniform 的分支，尽量改。
4. **忽略寄存器分配粒度** → 35 个寄存器按 40 个算，`65536/(35×256)` 的纸面结果会和实际差一个 block。手算时先向上取整到 8 的倍数。
5. **假设 block 按 `blockIdx` 顺序执行** → 调度顺序不保证；不要写依赖 block 执行顺序的代码，也不要用一个 block 等另一个 block。
6. **以为 `__syncthreads()` 能跨 block** → 它只同步同一个 block 内的线程。跨 block 同步要用 kernel 边界、 cooperative groups 或原子/flag，且要非常小心。
7. **用 `-G` 编译的产物做 occupancy 结论** → 调试版会改变寄存器分配和优化，数字不可比。性能实验统一用 `-O3`。

---

## 进阶：再往深一层

**1. 延迟隐藏的 Little's law。** 要让 DRAM 跑满，需要“在途字节数 ≈ 延迟 × 带宽”。本机 112 GB/s × 约 500 ns ≈ 56 KB 在途；分到 5 个 SM，每个 SM 约 11 KB。2048 个线程每个一次 4 字节 load 只有 8 KB，所以需要 ILP（每线程多个独立 load）或向量化（`float4`）来增加在途请求。这解释了为什么“occupancy 够”不等于“带宽跑满”。

**2. `__launch_bounds__` 与寄存器上限。** 你可以告诉编译器“这个 kernel 最多 block 多少线程、至少驻留几个 block”，让 ptxas 在寄存器分配时做取舍：

```cuda
__global__ void __launch_bounds__(256, 4) k(...) { ... }
```

第二个参数是最小 block 数/SM；编译器可能因此降低寄存器用量，甚至 spill。用 `-Xptxas -v` 确认 spill，再决定值不值。

**3. warp-level primitives。** Ch 12 会用 `__shfl_down_sync` 在 warp 内做 reduction，避免 shared memory 和 `__syncthreads()`。它的前提是理解“warp 是一个 32-lane 的执行单元”；不理解本章，就看不懂 shuffle 为什么比 shared memory 快。

**4. Volta+ 的 independent thread scheduling（guided）。** sm_70 之后，warp 内不同 lane 可以有不同 PC，divergence 的调度更灵活，但“分支发散仍然有代价”这个结论不变。本机 sm_61 无法验证 Volta+ 的行为，这里只做概念提示。

**5. block 调度与 tail quantization。** 如果你的 grid 是 41 个 block，而一个 SM 只能驻留 8 个、5 个 SM 共 40 个，那么第 41 个 block 要等前面某个 block 结束，形成一个小 tail。数据量小的时候，tail 可能占总时间很大的比例；这时可以用 grid-stride 把 block 数压到一个波以内（Ch 3）。

---

## 动手练习

1. 复现 `occupancy.cu`，把 block 改成 128、512，重新手算 active/SM 和 occupancy，和 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 对答案。
2. 给 `reg_heavy` 加 `__launch_bounds__(256, 8)`，看 `-Xptxas -v` 的寄存器数和 spill 怎么变；再测时间，判断“为了 occupancy 牺牲寄存器”是否划算。
3. 把 `divergence.cu` 的 `if (threadIdx.x & 1)` 改成 `if (threadIdx.x < 16)`，观察时间是否仍约 2×；再改成 `if (blockIdx.x & 1)`，看是否回到 uniform。
4. 写一个“每线程 4 个独立 FMA 累加器”的 kernel，在相同 occupancy 下比较它与单累加器版本的吞吐，验证 ILP 的作用。
5. 手算：block 128、每线程 40 寄存器、每 block 16 KiB shared，active/SM 是多少？occupancy 是多少？再用 API 验证。

<details>
<summary>练习 5 的纸面推导</summary>

线程上限：`2048/128 = 16`。寄存器：40 按 8 的粒度仍是 40，`40×128 = 5120`，`65536/5120 = 12.8 → 12`。shared：`96/16 = 6`。block 槽位：32。取 min = 6 个 block；`6×128 = 768` 线程；occupancy `768/2048 = 37.5%`。寄存器不是瓶颈，shared 是。
</details>

---

## 本章重点整理

- 一个 SM 有 4 个 scheduler、128 个 FP32 lane、65536 个寄存器、96 KiB shared/L1、64 个 warp 槽位（本机 Pascal）。
- warp 是 32 个线程的调度单位；Pascal 上一个 warp 共享 PC，分支不一致时两条路径串行，divergence 约 2× 代价。
- 本机 divergence 微基准：uniform 1.57 TFLOP/s，diverge 0.73，warp_uniform 1.36；diverge/uniform = 2.14×。
- block 由 GigaThread 调度，顺序不保证；block 之间不能同步；wave 和 tail 会影响小规模负载。
- occupancy = active warps / 64，由线程、block 槽位、寄存器、shared memory 四个上限取 min。
- 手算示例：256 thr + 48 KiB smem → 2 block → 25%；35 寄存器（按 40 算）→ 6 block → 75%；32 thr + 48 KiB → 3.1%。
- 100% 和 50% 可能一样快；25% 开始掉；3.1% 约 1/8 吞吐。occupancy 是手段，不是目标。

## 自我检核

- [ ] 不看笔记，能画出 SM 的 scheduler、register file、shared/L1，并说出各自限制什么。
- [ ] 能用自己的话解释 SIMT、warp、active mask 和 divergence 的关系。
- [ ] 能解释为什么 warp 内一半线程走不同路径会让时间约 2×，而整 warp 走不同路径不会。
- [ ] 能默写 occupancy 的四个上限，并手算 256 thr + 24 KiB smem 的 occupancy。
- [ ] 能解释 35 个寄存器为什么按 40 个算，以及它对 active block 数的影响。
- [ ] 能用一句话回答“occupancy 100% 是不是一定比 50% 快”，并给出本机数据。
- [ ] 能说出 block 调度为什么不允许跨 block 同步，以及 tail effect 从哪来。

## 延伸阅读

- **PMPP 4th ed., Chapter 4 “Compute Architecture and Scheduling”**
  - 读什么：4.1–4.6 节，特别是 SM 结构、warp 执行、occupancy、block 调度。
  - 学到什么：本章的原始叙述；原书对 SIMT 和 divergence 的图示更完整。
  - 前提：读完本课 [Ch 4](./04-multidimensional-grids.md)。
- **CUDA C++ Programming Guide, “Hardware Implementation” 与 “Compute Capabilities”**
  - 读什么：SIMT architecture、warp、register/shared memory 限制、各 compute capability 的资源表。
  - 学到什么：本机数字的官方来源；换到 Ampere/Hopper 时知道哪些上限变了。
  - 前提：能写基本 kernel。
- **CUDA C++ Best Practices Guide, “Execution Configuration” 与 “Occupancy”**
  - 读什么：occupancy 的定义、occupancy calculator 的使用、block size 选择建议。
  - 学到什么：把本章的手算变成工程流程；理解 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 的返回值。
  - 前提：读完本章。
- **NVIDIA, “CUDA Occupancy Calculator” 文档与 spreadsheet**
  - 读什么：资源上限表、register allocation granularity、如何输入 block/register/shared 得到 occupancy。
  - 学到什么：不用写代码也能快速估算；和本章手算互相验证。
  - 前提：知道本机 SM 的资源数字。
- **Citadel, “Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking”**（arXiv:1804.06826, 2018）
  - 读什么：warp scheduler、register file、instruction latency 的微基准章节。
  - 学到什么：比本章更细的微架构测量方法；注意对象是 Volta，不是 Pascal，结论要区分架构。
  - 前提：读完本章，能读微基准表格。

> 下一章从“怎么调度”转到“数据放在哪”：global memory、shared memory、L1/L2 的层次，tiling 为什么能把矩阵乘法的带宽需求降下来，以及数据局部性怎么决定一个 kernel 的上限。

→ [Ch 6 内存层次与数据局部性：从 global 到 register](./06-memory-architecture-locality.md)
