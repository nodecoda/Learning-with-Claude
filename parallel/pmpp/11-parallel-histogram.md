# Ch 11 — 并行直方图：原子争用与私有化

> **目标**：理解直方图为什么是“原子操作压力测试”，能区分全局原子与共享原子两种争用来源；能把一个 `atomicAdd` 版本改写为 shared 私有化、再到多副本，并用偏斜数据判断优化是否真的有效；能在 bin 数超过共享内存预算时选择正确的降级方案。学完你能回答面试常问的“直方图为什么慢、怎么快、快多少”。

> **环境**：GTX 1050（5 SM，112.1 GB/s，shared 48 KiB/block），CUDA 12.4.131，`nvcc -O3 -arch=sm_61`。本章数字为本机实测，实验在 `/tmp/pmpp-lab/ch11`；GPU 频率会波动，相对加速比比绝对毫秒更可靠。

---

## 为什么需要这个？

直方图（histogram）是把数据按值分桶（bin）计数的操作：图像统计每个灰度级出现多少次、日志统计每个 HTTP 状态码的数量、数据库统计 group-by 的分组大小、推荐系统统计特征取值的分布。它是“按值聚合”这一整类计算的原子单元，几乎所有分析型 workload 都会用到。

它的计算量小到可以忽略：每个元素只做一次加一。可它经常比卷积还慢。矛盾就在“加一”上：

- 串行时，`count[bin]++` 是一条普通指令，读、加、写。
- 并行时，若两个线程同时执行 `count[bin]++`，它们可能都读到旧值、各自加一、再各自写回，结果只加了一次——丢更新（lost update）。
- 用原子操作（atomic operation）能保证正确，但原子请求会被硬件串行化；当成千上万线程砸向少数几个“热桶”时，排队就把时间吃光了。

所以直方图是理解**争用（contention）**的最佳载体。它的性能不由算术量决定，而由“有多少线程在同一时刻更新同一地址”决定。优化直方图，本质是把争用从昂贵的位置（全局显存）搬到便宜的位置（shared memory），再想办法把 shared 里的争用也拆开。

这一章的主线是一句话：**争用的位置决定了优化的方向**。全局地址争用用共享内存私有化消除；shared 内部争用靠副本或聚合消解；bin 数大到装不下时，换成每块私有的全局部分直方图。每一层都有本机实测数字。

---

## 先建立直觉：投票箱与三级争用

```
朴素做法：所有线程往同一个公开票箱里塞票
   thread0 ─┐
   thread1 ─┼──►  global hist[256]（一次只有一个线程能改同一个格子）
   thread2 ─┤        ▲
     ...    │        └── 上千线程抢 4 个热桶 → 排队
   threadN ─┘

私有化：每个 block 先往自己的小票箱投，散场后再汇总到大票箱
   block0 ──► shared hist0[256] ─┐
   block1 ──► shared hist1[256] ─┼──► 每块只在最后做 256 次全局原子 → global hist[256]
   block2 ──► shared hist2[256] ─┘
```

这个类比能解释大部分现象，但要精确，得把“争用”分成三级：

1. **块间争用**：几十个 block 都写同一份全局直方图。私有化让每个 block 先在 shared memory 里累加，只有最后一步（聚合，aggregation）才碰全局。
2. **块内跨 warp 争用**：同一个 block 的 8 个 warp 都写同一份 shared 直方图。多副本（replication）让每个 warp 或每组 warp 有自己的一份 shared 副本，最后再把副本相加。
3. **warp 内同地址争用**：一个 warp 的 32 个 lane 同时命中同一个 bin。这一级副本隔不开，需要 warp 聚合或硬件聚合。

直觉上“副本越多越快”，但实测会告诉你：在本机的偏斜数据下，第二级优化可能毫无收益，因为瓶颈在第三级。先记住这个悬念，后面用数据解释。

---

## 失败先看：非原子自增丢了多少

在讲正确做法之前，先看错误做法的代价。下面是一个**故意不加原子**的 kernel，`h[in[i]]++` 直接自增：

```cuda
__global__ void hist_racy(const uint8_t* in, int n, unsigned int* h) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, st = gridDim.x * blockDim.x;
  for (; i < n; i += st) h[in[i]]++;   // 非原子：read-modify-write 会丢更新
}
```

用 16 MiB 均匀随机输入、256 bins 跑三次，和 CPU 参考对拍：

```
racy (h[bin]++): counted 892665 of 16777216  missing 15884551 (94.68%), 256/256 bins wrong
racy (h[bin]++): counted 892251 of 16777216  missing 15884965 (94.68%), 256/256 bins wrong
racy (h[bin]++): counted 892594 of 16777216  missing 15884622 (94.68%), 256/256 bins wrong
```

三个事实同时成立：**计数丢了 94.68%**、**256 个桶全部错**、**三次运行结果互不相同**。丢更新是这样发生的——两个 lane 同时执行 `h[b]++`：

```
时间 →
lane0:  读 h[b]=10 ─────────────► 加一=11 ─► 写 h[b]=11
lane1:        读 h[b]=10 ─────────────► 加一=11 ─► 写 h[b]=11
                                       结果 h[b]=11，本该是 12：丢掉一次更新
```

`h[b]++` 拆成 load / add / store 三条指令，中间没有保护。GPU 上 lane 的调度是异步的，这种交错几乎必然发生。这就是为什么直方图离不开原子操作。记住这个 94.68%：它是“看起来能跑、结果全错”的典型，也是后面必须用 CPU 对拍的原因。

---

## 底层机制：一次 atomicAdd 到底做了什么

`atomicAdd(&hist[bin], 1u)` 在硬件上不是一条指令就完事，它是“读-改-写”的原子序列，由专用的原子单元（atomic unit）保证不可分割：

- **全局原子的地址在显存**。NVIDIA GPU 把全局原子单元放在 L2 附近；同一地址的原子请求会被串行化。热桶被上千线程命中时，这些请求排成一条长队。
- **共享原子的地址在 SM 内的 shared memory**。它比全局原子快得多，但同一 bank / 同一地址的请求仍要串行化。一个 block 内 8 个 warp 同时砸同一个热桶，照样排队。

把一次直方图拆成“字节账”能看清瓶颈不在内存。16 MiB、256 bins：

| 版本 | 读字节 | 写字节（有效） | 原子次数 | 本机时间 |
|---|---|---|---|---|
| 朴素全局原子 | 16 MiB | ~1 KiB | 16.7M 次全局 | 7.05 ms |
| shared 单副本 | 16 MiB | ~40×1 KiB | 16.7M 次 shared + 1 万次全局 | 0.66 ms |
| 只读基线（不写） | 16 MiB | 0 | 0 | 0.41 ms |

读的字节完全一样，时间差 17×，差别全在原子。朴素版每个元素一次全局原子；私有化把它变成每个元素一次 shared 原子，再加极少量全局聚合。全局原子相对 shared 原子的昂贵，是这 10× 的来源。

从 roofline 看更清楚：直方图每读一个元素只做 1 次加法，算术强度约 1 FLOP / 4 byte ≈ 0.25，远低于本机 ridge point 16.6。按带宽受限算，16 MiB 读到 112 GB/s 只需约 0.15 ms，而朴素版要 7 ms——瓶颈根本不在带宽，而在原子串行化。这也解释了一个常见误区：给朴素版提高 occupancy、换向量化读取都没用，因为排队的线程数一点没少。

用一个 wave 的视角看排队（5 SM × 8 block = 40 block，每 block 8 warp）：

```
wave t=0   40 block 同时启动，每个 warp 的 32 lane 里约 29 个命中 0..3 热桶
           ┌─ global 原子队列（每个热桶一条）────────────────┐
           │ bin0: lane...lane...lane...  → 串行消化          │
           │ bin1: lane...lane...lane...  → 串行消化          │
           └──────────────────────────────────────────────────┘
wave t=1   上一批还没消化完，下一批 grid-stride 元素又到了 → 队列越积越长
```

私有化把这条队列从“全局、跨 40 个 block”缩短成“每 block 一条 shared 队列、长度只由本块线程决定”，再靠聚合把 256 条队列合并成一次全局写。队列变短，时间就从 7 ms 掉到 0.66 ms。

本机一次对照（16 MiB、256 bins、强偏斜分布）已经能看出量级：

```
naive global atomic           7.047 ms      2.4 GB/s  ok
shared privatized             0.664 ms     25.3 GB/s  ok
```

从 7.0 ms 到 0.66 ms，约 **10.6×**。算法没变，变的是原子请求从“抢 256 个全局地址”变成“每个 block 抢自己的 shared 副本，最后只做 256 次全局聚合”。

> 计时说明：每个版本 warmup 3 次、正式测 9 次取中位数，且同一进程内交替运行各版本。共享 GPU 上单次测量受频率和其他进程影响，中位数 + A/B 交替能把噪声压到可比范围。

---

## 三种实现的映射

下面三个 kernel 都在 `/tmp/pmpp-lab/ch11/histogram.cu` 里。输入是 `uint8`（0–255），`BINS = 256`，`BLOCK = 256`，`GRID = 40`（5 SM × 8 block，填满 2048 线程/SM）。所有版本用同一份输入、同一套计时。

### 版本 1：朴素全局原子

```cuda
__global__ void hist_naive(const uint8_t* __restrict__ in, int n,
                           unsigned int* __restrict__ hist) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (; i < n; i += stride) atomicAdd(&hist[in[i]], 1u);
}
```

每个元素一次全局原子。线程数只有 10240，靠 grid-stride 循环覆盖 16M 元素——争用被循环次数放大：每个线程要处理约 1638 个元素，每个都可能撞同一个热桶。

### 版本 2：shared 私有化 + 聚合

```cuda
__global__ void hist_shared(const uint8_t* __restrict__ in, int n,
                            unsigned int* __restrict__ hist) {
  __shared__ unsigned int s[BINS];              // 每 block 一份 256 桶副本 (1 KiB)
  for (int b = threadIdx.x; b < BINS; b += blockDim.x) s[b] = 0;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (; i < n; i += stride) atomicAdd(&s[in[i]], 1u);   // 原子落在 shared
  __syncthreads();
  for (int b = threadIdx.x; b < BINS; b += blockDim.x)   // 聚合：每桶一次全局原子
    if (s[b]) atomicAdd(&hist[b], s[b]);
}
```

两个 `__syncthreads()` 不能省：第一个保证副本清零完成，第二个保证所有线程写完之后再聚合。聚合阶段每个 block 最多 256 次全局原子，40 个 block 合计一万次左右，相比 1600 万次全局原子可以忽略。`if (s[b])` 只是省掉零桶的原子，正确性不依赖它。

聚合循环写成 `for (int b = threadIdx.x; b < BINS; b += blockDim.x)`，而不是“一个线程认领一个桶”，是因为 `BINS` 可能大于也可能小于 `blockDim`。线程跨度写法在两种情况下都正确，还让聚合阶段本身并行：`BINS=256`、`blockDim=256` 时恰好一个线程一个桶；`BINS=8192` 时每个线程要循环 32 次。

### 版本 3：多副本

```cuda
template <int R>
__global__ void hist_replicated(const uint8_t* __restrict__ in, int n,
                                unsigned int* __restrict__ hist) {
  __shared__ unsigned int s[R][BINS];           // R 份副本
  for (int idx = threadIdx.x; idx < R * BINS; idx += blockDim.x)
    (&s[0][0])[idx] = 0;
  __syncthreads();
  int rep = (threadIdx.x >> 5) & (R - 1);       // 每个 warp 一个副本
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (; i < n; i += stride) atomicAdd(&s[rep][in[i]], 1u);
  __syncthreads();
  for (int b = threadIdx.x; b < BINS; b += blockDim.x) {
    unsigned int sum = 0;
#pragma unroll
    for (int r = 0; r < R; r++) sum += s[r][b];  // 先把 R 份相加
    if (sum) atomicAdd(&hist[b], sum);
  }
}
```

`R = 8` 时，256 线程正好 8 个 warp，每个 warp 独占一份 256 桶副本，共 8 KiB shared。直觉上跨 warp 争用应该消失。

### 实测：副本没有带来收益

```
== skewed input, N = 16777216 bytes (16 MiB), 256 bins ==
naive global atomic           7.047 ms      2.4 GB/s  ok
shared privatized             0.664 ms     25.3 GB/s  ok
shared replica R=2            0.668 ms     25.1 GB/s  ok
shared replica R=4            0.669 ms     25.1 GB/s  ok
shared replica R=8            0.668 ms     25.1 GB/s  ok
```

这是本章第一个反直觉结果：**从 1 份副本加到 8 份，时间没有变化**。要理解为什么，得看剩下那 0.66 ms 花在哪。

---

## 争用到底在哪：偏斜 vs 均匀，以及一个只读基线

先换一种数据分布看争用的影响。均匀分布下每个 bin 被命中的概率相同：

```
== uniform input, N = 16777216 bytes (16 MiB), 256 bins ==
naive global atomic           5.768 ms      2.9 GB/s  ok
shared privatized             0.566 ms     29.6 GB/s  ok
shared replica R=2            0.570 ms     29.4 GB/s  ok
shared replica R=4            0.573 ms     29.3 GB/s  ok
shared replica R=8            0.578 ms     29.0 GB/s  ok
```

均匀分布让朴素版从 7.05 ms 降到 5.77 ms——热桶少了，全局争用确实轻了。但私有化仍然是大约 10× 的提升，说明“跨 block 抢全局地址”才是主要矛盾；均匀分布只把全局争用从极端降到“仍然很痛”。

再看一个只读基线：同样读 16 MiB、只累加不写直方图。

```
read-only sum             0.411 ms   40.8 GB/s
shared 256t/40b           0.663 ms   25.3 GB/s
shared 512t/20b           0.675 ms   24.9 GB/s
shared 1024t/10b          0.711 ms   23.6 GB/s
```

这里要小心解读：40.8 GB/s 远低于 112.1 GB/s 的理论带宽，因为每个线程一次只读 1 个 `uint8`，标量字节访存本身就跑不满 DRAM。所以这 0.411 ms 是“字节标量读”的天花板，不是内存天花板。真正能说明问题的是：私有化版本 0.663 ms 只比只读基线慢约 **1.6×**——原子开销真实存在，但不再是 10× 的量级。私有化之后，你已经接近“读这些字节本来就该花的时间”。

那为什么副本没用？因为剩下的争用是**warp 内同地址争用**，而副本是按 warp 分的。一个 warp 的 32 个 lane 里，若 90% 都落在 0–3 这四个热桶，它们仍会撞同一个 shared 地址。副本能隔开不同 warp，却隔不开同一个 warp 内的 lane。`R=8` 让每个 warp 有自己的副本，但 warp 内部照样排队，所以时间不动。

> 一句话总结：**私有化消除块间争用（10× 收益），副本只能消除块内跨 warp 争用（本例≈0）**。真正能进一步压缩的是 warp 内的聚合，那需要 `__match_any_sync`，而它是 sm_70+ 指令，本机 Pascal 用不了（见“进阶”）。

顺带解释 block 大小那一行：`1024t/10b` 只比 `256t/40b` 略慢。线程总数都是 10240，填满占用率，差别来自大 block 的共享清零和聚合开销，不是关键变量。

---

## 多 bin 与大 bin：共享内存预算

bin 数一多，shared 副本就装不下了。本机每 block 上限 48 KiB，一个 `unsigned int` 桶 4 字节，所以单份副本最多约 12288 个 bin。下面是 8192 bins、`uint16` 键、32 MiB 输入的实测：

```
N = 16777216 uint16 keys (32 MiB), BINS = 8192, 32.0 KiB/copy
naive global atomic                   5.215 ms     6.4 GB/s  ok
shared privatized (32 KiB)            1.442 ms    23.3 GB/s  ok
block-private global partial          2.403 ms    14.0 GB/s  ok

hist_shared occupancy: 3 blocks/SM (shared limit) => 768 threads/SM
request R=2 dynamic shared = 64 KiB on sm_61 -> invalid argument
```

三个要点：

1. **单份共享副本仍然划算**：8192 bins 用 32 KiB，比朴素全局原子快约 **3.6×**。
2. **代价是占用率**：32 KiB/block 让每 SM 只能放 3 个 block（768 线程/SM，约 37.5% occupancy）。当 bin 数继续增大，occupancy 会先撑不住。
3. **两副本直接非法**：`R=2` 需要 64 KiB > 48 KiB/block，`cudaFuncSetAttribute` 返回 `invalid argument`。这是硬边界，不是调参能绕过的。

当 bin 数超过共享内存预算时，有两个现实方案：

- **每块私有的全局部分直方图（block-private partial）**：每 block 在显存里拥有自己的一段 `partial[blockId * BINS ...]`，块内原子写自己那段，天然没有跨 block 争用；最后用一个 reduction kernel 把各段相加。上表里它 2.403 ms，比朴素好（2.2×），但比 shared 差，因为部分直方图本身要占 `GRID × BINS × 4` 字节显存（这里是 40 × 8192 × 4 = 1.25 MiB），并且要额外一遍读写。它适合“bin 多到 shared 放不下”的场景。
- **多遍 / 分块 bin**：把 bin 空间切成几段，每段跑一遍输入。代价是输入被读多遍，适合输入能留在 L2 或 bin 段数很少的情况。

如果 bin 数只是中等（例如 2048），可以先把 shared 副本压到刚好放得下，再评估 occupancy 是否还够；bin 数和 occupancy 的平衡点要靠实测定，不要拍脑袋。

---

## 测量骨架与正确性对拍

直方图的“快”只有在“对”的前提下才有意义。下面这套骨架贯穿本章所有实验。

计时用 `cudaEvent`，warmup 后取中位数：

```cuda
template <typename F>
float timed(F launch, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) launch();      // 丢掉首个样本（模块加载/JIT）
  cudaDeviceSynchronize();
  std::vector<float> ts; GpuTimer t;
  for (int i = 0; i < iters; ++i) { t.start(); launch(); t.stop(); ts.push_back(t.ms()); }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];                       // 中位数，抗频率抖动
}
```

对拍用 CPU 逐桶计数，和 GPU 结果逐桶比较：

```cuda
std::vector<unsigned int> cpu(BINS, 0);
for (int i = 0; i < n; ++i) cpu[in[i]]++;
// ... 跑 kernel，把结果拷回 got ...
for (int b = 0; b < BINS; ++b)
  if (got[b] != cpu[b]) printf("bin %d: GPU %u vs CPU %u\n", b, got[b], cpu[b]);
```

边界也要跑：空输入与非 block 整数倍是 grid-stride 最容易翻车的地方。本机 `hist_shared`（每 block 私有化）的实测：

```
n=      0 -> ok (0 bad bins)
n=   1000 -> ok (0 bad bins)
n=16777216 -> ok (0 bad bins)
```

`n=0` 不崩，是因为 grid-stride 循环体一次都不执行，聚合加的全是零；`n=1000` 不是 256 的整数倍，靠 `for (; i < n; ...)` 的守卫挡住越界。常见的错误是假定 `n % BLOCK == 0`、省掉守卫，小输入就会越界读，而 `cudaGetLastError` 往往抓不到这种异步错误。

内存与竞争安全交给 `compute-sanitizer`。本章实测：

```
========= ERROR SUMMARY: 0 errors                      # memcheck：无越界、无未初始化读
========= RACECHECK SUMMARY: 0 hazards displayed ...   # racecheck：无 shared / atomic 竞争
```

racecheck 会报同一地址的读写竞争；shared 版本靠两个 `__syncthreads()` 把“清零 / 累加 / 聚合”三阶段隔开，所以 0 hazard。删掉任一 barrier 再跑，它就能报出来——这是练习 5 的内容。

## 对比与取舍

| 方案 | 16 MiB / 256 bins | 32 MiB / 8192 bins | 争用位置 | 额外成本 | 适用场景 |
|---|---|---|---|---|---|
| 朴素全局原子 | 7.05 ms / 2.4 GB/s | 5.22 ms / 6.4 GB/s | 全局地址（跨 block） | 无 | 极小输入、bin 极多且几乎不撞 |
| shared 单副本 | 0.66 ms / 25 GB/s | 1.44 ms / 23 GB/s | shared 地址（块内） | shared + 聚合 | 默认首选 |
| shared 多副本 | 0.67 ms（≈无收益） | 放不下（>48 KiB） | 仍是 warp 内 | 更多 shared、聚合更贵 | 跨 warp 争用主导时才有意义 |
| 块私有全局部分 | — | 2.40 ms / 14 GB/s | 块内全局原子 | 显存 + 二次归约 | bin 数超过 shared 预算 |

选型顺序：**先 shared 单副本**；只有 profiling 证明跨 warp 争用仍主导时才加副本；bin 数超预算时改块私有全局部分；最后才考虑多遍。

---

## 原子顺序与确定性

整数直方图有一个容易被忽略的性质：**结果是确定的**。`atomicAdd` 对整数加法满足交换律与结合律，无论线程以什么顺序执行，最终计数都一样。所以上面每个版本都能和 CPU 参考逐桶相等（输出里的 `ok`），而 racy 版本不仅错、还每次不同。

浮点不是这样。如果你做的是加权直方图（例如把 `float` 权重累加进桶），`atomicAdd(float*)` 的执行顺序会影响舍入，两次运行可能得到最后几位不同的结果。要可复现，就不能依赖“谁先到谁先加”，而应：

- 每 block 先在 shared / 寄存器里做确定性归约，再按固定顺序聚合；或
- 用整数定点数累加，最后再转浮点。

这不是理论洁癖：分布式训练里统计梯度直方图、科学计算里做加权 binning，都会遇到“同一份输入两次结果不一样”的排查成本。整数直方图可以放心用原子；浮点加权直方图要把“顺序不确定”当成设计约束。

---

## 踩雷集锦

1. **错误直觉：用 `hist[bin]++` 就行，反正快**。正确认识：非原子自增在并发下丢更新，本机实测丢 94.68%、256 桶全错、且每次结果不同。必须用原子或私有化，并做 CPU 对拍。
2. **错误直觉：加了 shared 私有化就一定更快**。正确认识：如果输入极小、bin 极多且几乎不撞，私有化的清零 + 聚合可能反超朴素版。用数据判断，不要凭直觉。
3. **错误直觉：副本越多越好**。正确认识：副本只隔开跨 warp 争用；本例 warp 内争用主导，R=2/4/8 与单副本持平甚至略慢（多占 shared、聚合更贵）。
4. **错误直觉：`__syncthreads()` 可有可无**。正确认识：清零后不 sync，别的 warp 可能读到未清零的副本；聚合前不 sync，会漏掉尚未写完的计数。两个 barrier 都不能省。
5. **错误直觉：bin 多就多开副本**。正确认识：副本受 48 KiB/block 限制，`R=2` 在 8192 bins 时直接 launch 失败；而且大 shared 会压低 occupancy。
6. **错误直觉：浮点直方图结果可复现**。正确认识：`atomicAdd(float*)` 顺序不定，结果不确定；要确定性就改成整数累加或确定性聚合。

---

## 进阶：再往深一层

**warp 聚合原子（warp-aggregated atomics）**：同一个 warp 内先把命中同一 bin 的 lane 聚合，只发一次原子。CUDA 提供了 `__match_any_sync`（返回同值的 lane 掩码）和 `__popc`，可以做到“每个唯一 bin 一次原子”。它在 sm_70+ 可用；本机 sm_61 不支持，所以本章没有实测，只作为方向：它针对的正是副本解决不了的 warp 内争用。

**寄存器直方图**：当 bin 数很少（例如 ≤ 32）且分布未知时，可以把每个 bin 的计数放进寄存器数组配合 `#pragma unroll`，完全避开 shared 原子，最后再写回。代价是寄存器压力和动态索引的展开成本。

**CUB / Thrust 的直方图**：生产代码通常直接用 CUB 的 `DeviceHistogram`，它内部会根据 bin 数、键类型、架构选择多级方案（shared 私有化、多副本、sort-based）。理解本章的手写版本，才能读懂它为什么这样选。

**sort-based 直方图**：当 bin 数极大（例如 2^20）、每个 bin 平均命中不到 1 次时，原子方案会退化成“几乎每个元素一次原子、还没有复用”。这时可以先按 bin 排序、再对有序数组做 run-length 计数，用一次全局扫描替代海量原子。代价是排序本身的开销，收益取决于 bin 数与输入的比值——这也是 CUB 在大 bin 场景会切换策略的原因。

**bin 数与 occupancy 的权衡**：shared 用量和 occupancy 是此消彼长的。Ch 7 讲过 occupancy 由寄存器、shared、线程三者共同限制；直方图把 shared 推到 32 KiB 时，occupancy 就从 100% 掉到 37.5%。调参时要同时看时间和占用率，不能只盯一个。

---

## 动手练习

1. 把 `histogram.cu` 的 `GRID` 从 40 改成 5、200，观察朴素版和 shared 版各自怎么变，解释为什么两者的敏感度不同。
2. 把输入分布从“90% 落在 4 个热桶”改成“50% 落在 16 个桶”，重跑 R=1/2/4/8，判断副本在什么偏斜度下开始有收益。
3. 给 `hist_shared` 加一个 `uchar4` 向量化读取版本（一次读 4 字节、做 4 次 shared 原子），和标量版对比，看读带宽是否成为新瓶颈。
4. 实现一个小 bin 数（BINS=16）的寄存器直方图，和 shared 版比时间。
5. 用 `compute-sanitizer --tool racecheck` 跑你的 shared 版本，确认 0 hazard；再故意删掉一个 `__syncthreads()`，看它能否报出竞争。

---

## 本章重点整理

- 直方图的性能由**争用的位置**决定：全局地址争用用私有化消除，shared 地址争用才轮到副本。
- 非原子自增在本机丢 94.68% 的更新，且每次结果不同——这是必须做 CPU 对拍的原因。
- 私有化把 16 MiB / 256 bins 的朴素版从 7.05 ms（2.4 GB/s）降到 0.66 ms（25.3 GB/s），约 10.6×。
- 多副本在偏斜数据的本机上与单副本持平：剩余争用是 warp 内同地址，副本按 warp 分，隔不开。
- 只读字节基线 0.411 ms，说明私有化后原子开销约 1.6×，不再是数量级问题。
- 8192 bins 需要 32 KiB shared，occupancy 降到 3 block/SM；两份副本要 64 KiB，直接 launch 失败。
- bin 数超预算时退回“块私有全局部分直方图”，实测 2.40 ms，比朴素好但不如 shared。
- 整数直方图结果确定；浮点 `atomicAdd` 顺序不定，结果不确定。

## 自我检核

- [ ] 不看笔记，能画出“朴素全局原子 / shared 私有化 / 多副本”三层的争用位置差异。
- [ ] 能解释为什么本机 8 副本没有比单副本快，以及什么架构特性可以进一步改善 warp 内争用。
- [ ] 能算出 8192 个 `unsigned int` bin 需要多少 shared、每 SM 能放几个 block。
- [ ] 能说出 `cudaFuncSetAttribute` 请求 64 KiB 为什么在 sm_61 上失败。
- [ ] 能对“加权（float）直方图”的结果不可复现给出原因和两种修复方案。
- [ ] 能解释非原子 `h[bin]++` 为什么丢更新，并用一个交错时间线说明。
- [ ] 拿到一个直方图 workload，能在 5 分钟内决定用哪一档方案并说明理由。

## 延伸阅读

- **PMPP 4th ed., Chapter 9 “Parallel Histogram”**
  - 读什么：9.1–9.5 节，重点是 atomic 操作、私有化、聚合三段式，以及书里对争用的讨论。
  - 学到什么：本章的骨架；书里用 T4 的数字，可与本机 5 SM 的结果对照。
  - 前提：读完本课 Ch 6（内存架构）与 Ch 7（性能考量）。
- **CUDA C++ Programming Guide, “Atomic Functions” 与 “Compute Capability” 表**
  - 读什么：`atomicAdd` 支持的类型与各计算能力的原子能力表（尤其 `__match_any_sync` 的起始版本）。
  - 学到什么：为什么 sm_61 用不了 warp 聚合，以及全局/共享原子的语义边界。
  - 前提：能读 CUDA 内建函数文档。
- **NVIDIA, “CUB DeviceHistogram” 文档**
  - 读什么：`DeviceHistogram` 的接口与“按 bin 数选择策略”的说明。
  - 学到什么：生产级实现如何把本章的多档方案组合成自适应选择。
  - 前提：理解本章三种实现。
- **Sanders & Kandrot, *CUDA by Example*, Chapter 9 “Atomics”**
  - 读什么：原子操作的入门示例与历史背景。
  - 学到什么：为什么原子是“最后手段”，以及它在早期 GPU 上的代价。
  - 前提：无。

> 下一章把“线程如何合作”推到极致：树形归约、divergence、shared memory 版、warp shuffle，以及为什么 work-efficient 的树不一定是墙上时间最快的。

→ [Ch 12 归约：树形、warp shuffle 与 work efficiency](./12-reduction.md)
