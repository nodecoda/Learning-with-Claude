# Ch 7 — 性能考量：coalescing、bank conflict、occupancy 与 roofline

> **目标**：把“访存模式”拆成四个可测量的旋钮：warp 内的合并访问（coalescing）、shared 的 bank conflict、占用率（occupancy）与指令级并行（ILP）、以及 roofline 与算术强度。学完你能看着一段 kernel 说出它大概卡在哪一侧，并用最小实验验证，而不是靠猜。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，1.86 TFLOP/s FP32@1455 MHz，112.1 GB/s，L2 1 MiB，32 bank shared），CUDA 12.4.131。本章实验在 `/tmp/pmpp-lab/ch07/` 用 `nvcc -O3 -arch=sm_61 -lineinfo` 编译运行，计时用 `cudaEvent`，输出为本机实测；GPU 会 boost 到 1911 MHz，绝对 TFLOP/s 可能高于 1.86。

本章代码在 `/tmp/pmpp-lab/ch07/`：`02_bandwidth.cu`、`03_transpose.cu`、`07_occupancy.cu`、`bank_padding.cu`、`ilp_occupancy.cu`、`roofline_sweep.cu`、`misalign.cu`。

---

## 为什么需要这个？

Ch 6 解决了“搬多少”：tiling 把全局读从 `2N³` 降到 `2N³/TILE`。但同样的字节数，访问方式不同，有效带宽能差 6 倍以上。本章开头先看两组本机数字：

```
stride=1 读 64 MiB：有用带宽 80.9 GB/s
stride=8 读同样多数据：有用带宽 12.7 GB/s，但 DRAM 流量仍是约 101.6 GB/s

transpose 4096²：naive 25.6 GB/s → tiled 49.2 GB/s → tiled+padding 73.6 GB/s
```

第一组说明：**DRAM 一直在满负荷搬运，只是搬来的大部分字节你没用**。第二组说明：**shared memory 不是免费的，bank conflict 会把它的带宽砍掉一个数量级**。性能工程的核心，不是记住“要合并、要 padding”，而是能算出“浪费了多少个 sector”“需要多少 warp 在飞”“算术强度落在 roofline 的哪一侧”。

这一章不重复 Ch 5 的 SM 结构；需要时回看 [Ch 5 — 计算架构与调度](./05-compute-architecture-scheduling.md)。

把这一章想成一次诊断，顺序比结论重要：

```
现象：kernel 比预期慢
  │
  ├─ 1. 算 AI：roofline 的哪一侧？带宽还是计算？
  ├─ 2. 带宽侧：sector 利用率？对齐？warp 内跨度？
  ├─ 3. 计算侧：占用率够不够？ILP 够不够？
  ├─ 4. shared 侧：bank conflict？同步次数？
  └─ 5. 每步只改一个变量，A/B 交替，取中位数
```

四个问题对应四个旋钮：coalescing 决定“每个 sector 有多少字节有用”，bank conflict 决定“shared 一次能服务多少个 lane”，occupancy/ILP 决定“有多少请求在飞”，roofline 决定“先修哪一侧”。顺序错了，就会在计算受限的 kernel 上拼命调 shared，或者在带宽受限的 kernel 上加寄存器。

---

## 先建立直觉：一条 128 字节的传送带

一个 warp 有 32 个线程。如果每个线程读一个 `float`，理想情况是 32 个连续地址，正好 128 字节：

```
lane:   0    1    2    3   ...   31
addr:  +0   +4   +8  +12  ...  +124
       └────────── 128 B = 4 个 32 B sector ──────────┘
                   一次 line，全部有用
```

如果线程的地址间隔是 8 个 float（32 字节），每个 lane 落在不同 sector：

```
lane:   0     1     2     3   ...   31
addr:  +0   +32   +64   +96  ...  +992
       │     │     │     │          │
     sector sector sector sector  sector   <- 32 个 sector，每个只用 4 B
       └────────── 1024 B 搬进来，128 B 有用（12.5%）──────────┘
```

DRAM 不会因为“你只用 4 字节”就少搬；它以 32 字节 sector 为单位。于是“有用带宽”塌了，但“DRAM 带宽”没塌——这就是 stride 实验的全部秘密。

shared memory 的直觉不同：它按 **bank** 并行，32 个 bank 各 4 字节宽，一个周期服务 32 个地址。如果 warp 的 32 个地址落在 32 个不同 bank，一次完成；如果全落在同一个 bank，硬件只能串行 32 次。padding 做的事，就是把“同一列”的访问错开到不同 bank。

把 bank 画出来：

```
bank:   0     1     2     3   ...   31
      ┌────┬────┬────┬────┬─────┬────┐
      │ 4B │ 4B │ 4B │ 4B │ ... │ 4B │   一个周期服务 32 个 bank
      └────┴────┴────┴────┴─────┴────┘
地址 word w 落在 bank = w mod 32

连续访问 w, w+1, ..., w+31  -> bank 0..31，各一次，无冲突
同列访问 (row*32 + c)        -> 全部 bank = c，32 路串行
padding 后 (row*33 + c)      -> bank = (row+c) mod 32，打散
```

注意一个例外：**同一个地址**被多个 lane 读（广播）不算 conflict。矩阵乘里 `As[ty][k]` 对同一行的 16 个线程是同一地址，硬件一次广播；conflict 只发生在“同一 bank 的不同地址”。

---

## 底层机制：sector、line 与一次访存的账

Pascal 的层次：

| 单位 | 大小 | 作用 |
|---|---:|---|
| sector | 32 B | L2 与 DRAM 之间的最小传输单位 |
| cache line | 128 B | L1 的分配/标记单位，含 4 个 sector |
| warp 访存 | 32 lane × 4 B = 128 B | 对齐且连续时正好一条 line |

一次 warp load 的步骤：

1. 32 个 lane 的地址被合并成若干个 sector 请求。
2. 每个 sector 32 字节；若一个 sector 里只有 1 个 lane 的数据被用，利用率 4/32 = 12.5%。
3. 未命中的 sector 从 L2/DRAM 取回；L2 命中与否决定延迟，但**不改变“取回多少 sector”**。
4. 返回后，每个 lane 从对应位置取自己的 4 字节。

所以“合并访问”不只是“地址连续”，还要看**对齐**和**warp 内跨度**。一个常见的边界：warp 的起始地址不是 128 字节对齐，32 个连续 float 会跨两条 line，变成 5 个 sector（多 25% 流量）。分配 `cudaMalloc` 的指针对齐到 256 字节，但 `A + 1` 这样的偏移就会破坏对齐。

对齐的账可以手算：

```
起始 +0：   [0..127]                 -> 4 个 sector，128 B 全有用
起始 +4：   [4..131]                 -> 跨 128 B 边界，5 个 sector，160 B 搬 128 B
起始 +16：  [16..143]                -> 同样是 5 个 sector
```

但理论上的 25% 开销不一定全部兑现，因为 L1/L2 会把相邻 warp 的请求合并。本机纯流式读 64 MiB：

```
  offset 时间(ms)         GB/s
       0      0.662        101.4
       1      0.707         95.0
       4      0.713         94.2
```

偏移 1 个 float 只慢了约 6%，不是 25%；缓存吸收了大部分跨界。但对“读+写+shared 中转”的 kernel，错位会叠加，实际损失更大。结论：**对齐是免费的，应该做；但不要用理论 overhead 直接预测时间**。

### 实验：固定 DRAM 流量，观察有用带宽

`02_bandwidth.cu` 用 grid-stride 读一个 64 MiB 数组，线程的地址是 `t * stride`：

```cuda
__global__ void strided_read(const float* __restrict__ in, float* __restrict__ sink,
                             long long n, int stride) {
  const long long step = (long long)gridDim.x * blockDim.x;
  float acc = 0.f;
  for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; t < n;
       t += step) {
    const long long idx = t * stride;
    if (idx >= n) break;
    acc += in[idx];
  }
  if (acc == 1.0e30f) sink[0] = acc;  // 防止被优化掉
}
```

本机输出（80 block × 256 线程）：

```
copy（读+写，参照）          5.326 ms       25.2 GB/s

stride   时间(ms)   有用GB/s   DRAM流量      DRAM GB/s
1           0.829         80.9       64.0 MiB         80.9
2           0.667         50.3       64.0 MiB        100.7
4           0.665         25.2       64.0 MiB        101.0
8           0.660         12.7       64.0 MiB        101.6
16          0.332         12.6       32.0 MiB        101.1
32          0.171         12.3       16.0 MiB         98.1
64          0.087         12.0        8.0 MiB         96.4
```

课程基线记录的 stride=1 是 79.9 GB/s、stride=8 是 12.9 GB/s、DRAM 约 103 GB/s，与本次复跑一致。

怎么读：

- stride=1..8 的时间几乎不变（0.66–0.83 ms），因为**读的元素少了，但每个被读的元素都独占一个 sector，DRAM 搬的字节数没变**。stride=8 时 32 个 lane 跨 1024 字节，正好 32 个 sector，只有 128 字节有用。
- 有用带宽从 80.9 掉到 12.7，约 6.4 倍；理论上是 8 倍，差额来自 L1/L2 对相邻访问的合并与缓存。
- stride≥16 时时间继续下降，是因为 `if (idx >= n) break` 让总读取元素数按 stride 减少，DRAM 总流量也随之减半；但**每个 sector 的利用率仍是 1/8**，有用带宽停在 12 GB/s 左右。
- copy 那行 25.2 GB/s 是刚开机、时钟还没 boost 的第一次测量；紧接的 stride=1 就到 80.9。这再次说明 warmup 的必要性（Ch 0）。

**边界例**：如果只看“有用字节 / 时间”，stride=8 的 12.7 GB/s 会让你以为“DRAM 很闲”；实际上 DRAM 在跑 101.6 GB/s，已经接近本机可达上限。优化方向不是“提高 DRAM 频率”，而是**让每个 sector 的 8 个 float 都被同一 warp 用上**。

---

## bank conflict：shared 的 32 路串行

shared memory 被组织成 32 个 bank，每个 bank 4 字节宽，一个周期可以服务 32 个 bank 各一个地址。一个 warp 的 32 个 lane 如果访问 32 个不同 bank，就是 1 个周期；如果多个 lane 命中同一 bank 的不同地址，就串行。

本机 microbench：同一列、不同行的 shared 读，PAD=0（stride 32）与 PAD=1（stride 33）：

```cuda
template <int PAD>
__global__ void bank_test(float* out, int iters) {
  __shared__ float buf[32][32 + PAD];
  const int lane = threadIdx.x & 31;
  for (int r = 0; r < 32; ++r) buf[r][lane] = r * 0.5f + lane;
  __syncthreads();
  volatile float* p = &buf[0][0];       // 强制每次真的读 shared
  const int stride = 32 + PAD;
  float acc = 0.f;
  for (int it = 0; it < iters; ++it) {
    const int row = (lane + it) & 31;   // 32 个 lane 落在 32 个不同行
    const int col = (it * 7 + 3) & 31;  // 同一列 -> PAD=0 时全部命中同一个 bank
    acc += p[row * stride + col];
  }
  if (acc == 1e30f) out[0] = acc;
}
```

输出：

```
shared 列访问 500000 次/lane, block=256, grid=40
PAD=0 (stride 32): 573.886 ms
PAD=1 (stride 33): 37.886 ms
冲突版本慢 15.15x；32 路 bank conflict 把一次 shared 访问拆成 32 个周期
```

为什么 PAD=1 有效：bank 编号是 `(word_address) mod 32`。PAD=0 时地址是 `row*32 + col`，`mod 32` 恒等于 `col`，32 个 lane 同 bank；PAD=1 时地址是 `row*33 + col`，`mod 32` 等于 `(row + col) mod 32`，row 随 lane 变化，32 个 lane 正好铺满 32 个 bank。

**不是 32 倍而是 15 倍**：串行化只是 shared 访问的一部分，循环里还有地址计算、加法、分支；而且 PAD=1 版本也不是零开销。比例会随 kernel 的指令混合变化，但“同一列访问在无 padding 下会灾难性变慢”是稳定的。

### 真实 kernel：transpose 的三级跳

`03_transpose.cu` 对 4096×4096 float 矩阵做转置，读合并、写按列。naive 版本的写是 stride 4096，每个 warp 的 32 个写落在 32 个不同 sector：

```
矩阵 4096x4096 (64 MiB)，TILE=32
naive（读合并、写按列）    5.243 ms       25.6 GB/s
tiled（无 padding）              2.727 ms       49.2 GB/s
tiled + padding                     1.824 ms       73.6 GB/s
错误元素: naive=0  tiled=0  tiled+pad=0
```

三级的原因：

1. **naive 25.6 GB/s**：读 `in[y*n+x]` 合并，写 `out[x*n+y]` 按列，warp 内地址间隔 `n*4=16 KiB`，每个 lane 一个 sector，写带宽塌掉。
2. **tiled 49.2 GB/s**：先把 tile 读进 shared（合并读），再从 shared 转置后写回（合并写）。全局写变连续，但 shared 的读 `tile[threadIdx.x][threadIdx.y+j]` 是同一列，32 路 bank conflict，吃掉了一部分收益。
3. **tiled + padding 73.6 GB/s**：`tile[32][33]` 把列访问错开到 32 个 bank，shared 不再串行，接近带宽上限的 65%。课程基线是 25.8 / 49.2 / 73.3 GB/s（2.8×），与本次一致。

padding 的代价是每行多一个 float：32×33×4 = 4224 字节，而不是 4096。多出来的 128 字节换来 1.5 倍的写带宽，这笔交易在 transpose 里非常划算。

还有一个容易忽略的细节：transpose 的 tile 读 `tile[threadIdx.x][threadIdx.y+j]` 是“同一列、不同行”，而写回 `out[y*n+x2]` 时线程的 x 维度连续。两种访问模式对 bank 的要求相反，所以 padding 只对其中一侧生效。如果 tile 的装载与写回都用同一布局，必须分别检查 bank 映射，不能只看“加了 padding 就没事”。

---

## 占用率 vs ILP：Little's law 决定需要多少 warp

占用率（occupancy）是“每 SM 实际驻留 warp 数 / 最大 warp 数”。它有用的唯一原因，是**用并发掩盖延迟**。用 Little's law 把这句话量化：

```
在飞请求数（bytes in flight） = 带宽 × 延迟

本机：112.1 GB/s × 400 ns ≈ 44.8 KiB（全 GPU）
每 SM：22.4 GB/s × 400 ns ≈ 8.96 KiB
一个 warp 一次 load 128 B -> 需要约 70 个 warp-load 在飞
满占用率 64 warp × 1 load = 8 KiB，刚好在临界；延迟稍高就不够
```

这解释了两件事：

- **带宽受限的 kernel 通常需要高占用率**：64 个 warp 各发一个 load，才勉强填满 400 ns 的管道；如果只有 16 个 warp（25%），在飞字节不够，DRAM 会空闲。
- **ILP 可以替代占用率**：如果一个 warp 同时发 4 个独立 load，16 个 warp 就能提供 64 个在飞请求。寄存器里多存几个中间值，换取更少的 warp 需求，这是 TILE=64 在 Ch 6 里以 37.5% 占用率取胜的另一面。

### 实验 1：依赖链上的占用率

`07_occupancy.cu` 让每个线程跑 20000 次**相互依赖**的 FMA（后一次依赖前一次），用动态 shared 压低每 SM 的 block 数。课程记录的本机实测：

```
  block     smem  active/SM 占用率 时间(ms)      TFLOP/s
    256       0K          8   100.0%      2.361          1.4
    256      24K          4    50.0%      2.304          1.4
    256      48K          2    25.0%      3.151          1.0
     32      48K          2     3.1%     23.645          0.1
```

50% 之前吞吐不变；25%（16 warp/SM）只慢 1.34 倍；3.1%（2 warp/SM）慢 10 倍。为什么 25% 还能撑住？Pascal 每个 SM 有 4 个调度器，16 warp 是每个调度器 4 个；依赖 FMA 的延迟约 6 个周期，4 个 warp 能填到约 2/3 的发射率，所以只损失三分之一。3.1% 时每个调度器只有 0.5 个 warp，发射率掉到 1/12，时间就崩了。

占用率的上限由四个约束共同决定，取最小值：

```
每 SM 上限 = min(
    2048 threads / block_size,                 // 线程
    65536 regs / (regs_per_thread * block),    // 寄存器
    96 KiB / shared_per_block,                 // shared（静态默认 48 KiB/block）
    32 blocks                                  // 硬件 block 上限
)
```

以 256 线程、40 寄存器、8 KiB shared 的 TILE=32 kernel 为例：线程给 8，寄存器给 `65536/(40*256)=6.4→6`，shared 给 `96/8=12`，block 上限 32；最小值是 6 个 block，即 1536 线程、75% 占用率。这也是 Ch 6 表格里 75% 的来源。

### 实验 2：ILP 把 25% 占用率救回来

`ilp_occupancy.cu` 把同样的总 FMA 数拆成 1/4/8 条独立链：

```
总 FMA/线程=20000，block=256，grid=160（约 40960 线程）
    smem 占用率    ILP 时间(ms)      TFLOP/s
      0K   100.0%      1     0.969          1.7
     24K    50.0%      1     0.949          1.7
     24K    50.0%      4     0.758          2.2
     48K    25.0%      1     1.296          1.3
     48K    25.0%      4     0.757          2.2
     48K    25.0%      8     0.794          2.1
```

25% 占用率、ILP=4 的时间（0.757 ms）已经追平 50%/100% 的 ILP=1 版本，甚至因为寄存器里 4 条链交错、发射更密，TFLOP/s 到 2.2（本机 boost 到 1911 MHz，理论峰值约 2.45，2.2 是 90%）。ILP=8 没有再涨，反而略慢：更多累加器带来寄存器压力和循环开销，收益饱和。

结论不是“占用率不重要”，而是：**占用率与 ILP 是同一枚硬币的两面，都是“在飞请求数”的来源**。先看 kernel 是延迟受限还是带宽受限，再决定加 warp 还是加 ILP。

---

## roofline：把 kernel 放到一张图上

roofline 模型：

```
可达性能 P ≤ min(P_peak, BW × AI)
AI = FLOP / byte（算术强度）
ridge point = P_peak / BW
```

本机（按 1455 MHz 的 1.86 TFLOP/s）：

```
ridge = 1.86e12 / 112.1e9 ≈ 16.6 FLOP/byte
```

用 `roofline_sweep.cu` 扫一遍：每个元素读 4 字节、写 4 字节，做 F 次 FMA，AI = 2F/8 = F/2：

```
N=16777216, 每元素读 4B + 写 4B；F=每元素 FMA 次数
    F       AI 时间(ms)         GB/s    GFLOP/s     受限
    0      0.0      1.503         89.3          -     带宽
    1      0.5      1.450         92.6       23.1     带宽
    2      1.0      1.761         76.2       38.1     带宽
    4      2.0      1.449         92.6       92.6     带宽
    8      4.0      1.443         93.0      186.0     带宽
   16      8.0      1.452         92.4      369.7     带宽
   32     16.0      1.464         91.7      733.3     带宽
   64     32.0      1.474         91.1     1457.4     计算
  128     64.0      2.389         56.2     1797.8     计算
```

怎么读：

- F=0..32（AI ≤ 16）时时间几乎固定在 1.45 ms，带宽约 92 GB/s，GFLOP/s 随 F 线性涨。这是**带宽平台**：算力有富余，DRAM 是瓶颈。
- F=64（AI=32）时时间仍是 1.47 ms，但 GFLOP/s 到 1457，达到 FP32 峰值 1.86 TFLOP/s 的约 78%；带宽也用掉 91 GB/s。此时算力和带宽都在吃力，正好在拐点附近。
- F=128（AI=64）时时间涨到 2.389 ms，带宽掉到 56 GB/s，GFLOP/s 1798——**计算受限**，算力接近 boost 后的峰值（2.45 TFLOP/s 的 73%）。
- 拐点在 AI 16–32 之间，和 ridge point 16.6 吻合。

先把常见 kernel 放进这张图（按每元素粗略估算，实际以流量账为准）：

| kernel | FLOP/元素 | 字节/元素 | AI | 本机位置 |
|---|---:|---:|---:|---|
| vector add | 1 | 12（读 x、读 y、写 y） | 0.08 | 远在带宽侧 |
| reduction | 1 | 4 | 0.25 | 带宽/延迟侧 |
| 5 点 stencil | 5 | 24（5 读 + 1 写） | 0.21 | 带宽侧 |
| GEMM TILE=32 | 64 | 8（tile 复用后） | 8 | 接近拐点 |
| GEMM TILE=64 | 128 | 8 | 16 | 拐点附近 |
| 本机 ridge | — | — | 16.6 | 分界线 |

这张表解释了为什么“优化 GEMM”和“优化 vector add”是两套方法：前者在拐点附近，tile 大小、ILP、shared 都重要；后者离拐点一个数量级，唯一值得做的是减少流量和提高 sector 利用率。拿 GEMM 的 register tiling 去套 vector add，只会增加代码复杂度。

roofline 的三个使用边界：

1. **峰值是频率相关的**。1.86 TFLOP/s 对应 1455 MHz；boost 到 1911 MHz 时是 2.45 TFLOP/s。用哪个值，要在图旁注明。
2. **AI 要按“实际 DRAM 流量”算**，不是“有用字节”。stride=8 的 kernel，AI 要除以 8 的 sector 浪费，否则会把它误判成计算受限。
3. **roofline 是上界，不是预测**。它假设完美的重叠、没有 bank conflict、没有指令开销；实际 kernel 落在屋顶下方，差距就是优化空间。

---

## 一个完整的诊断流程

把上面的工具串成可复用的步骤。假设你写了一个 kernel，比预期慢：

1. **固定 baseline**：同一数据规模、同一编译选项、warmup + 5 次中位数；记录时间、GB/s、GFLOP/s。
2. **算 AI**：用实际 DRAM 流量（不是有用字节），和本机 ridge 16.6 比；先判断带宽侧还是计算侧。
3. **带宽侧**：检查 warp 内地址是否连续、是否 128 B 对齐、每个 sector 用了几个 float；用 stride 实验或 `float4` 版本对照。
4. **计算侧**：用 `-Xptxas -v` 看寄存器/spill/shared，算占用率上限；用 ILP 版本（多累加器）和 occupancy 版本（动态 shared）分别做 A/B。
5. **shared 侧**：如果用了 shared，检查列访问是否 32 路冲突；加 padding 或改布局，单独测 shared 读写时间。
6. **正确性**：每次改完跑 `compute-sanitizer --tool memcheck`；有 shared 竞争时加 `racecheck`。
7. **只改一个变量**：同时改 tile size 和 block size，测出差异也无法归因。

这套流程不能替代 profiler，但在没有 ncu 的机器上能给出可解释的结论。Ch 28 会把它扩展成完整的性能工程方法论。

---

## 对比与取舍

| 现象 | 根因 | 手段 | 本机效果 | 代价 |
|---|---|---|---|---|
| stride 增大，有用带宽暴跌 | 每 sector 只用 1 个 float | warp 内连续地址、对齐 128 B、`float4` | 80.9 → 12.7 GB/s | 需要改数据布局 |
| transpose 写慢 | 按列写，sector 利用率 1/8 | shared tile 中转 | 25.6 → 49.2 GB/s | 多一次 shared 读写 + 同步 |
| shared 列访问慢 | 32 路 bank conflict | padding +1、重排索引 | 573.9 → 37.9 ms（15.15×） | 每行多 4 字节 |
| 低占用率延迟暴露 | 在飞请求 < 带宽×延迟 | 提高 occupancy 或 ILP | 2.36 → 23.6 ms（3.1%） | 寄存器/shared 压力 |
| ILP 替代占用率 | 一个 warp 多个独立 load | 多累加器、循环展开 | 25% + ILP4 = 100% 的吞吐 | 寄存器用量上升 |
| 算术强度低 | 每字节 FLOP 少 | tiling、融合、减少中间写 | 见 Ch 6 | 实现复杂度 |

这张表的用法：先定位“哪一行”，再选手段。不要同时改三件事，否则测出来不知道是谁的功劳。

---

## 踩雷集锦

1. **“地址连续就是合并”**：还要看 warp 内是否连续、是否 128 字节对齐、每个 lane 取多少字节。`A+1` 的连续访问会跨 line，32 个 float 变 5 个 sector；`float4` 连续访问每个 lane 16 字节，一个 warp 是 512 字节、4 条 line，仍然合并，但事务数不同。
2. **“shared 一定比 global 快”**：shared 的延迟低，但 bank conflict 能让它慢 15 倍。transpose 不加 padding 时，tiled 只比 naive 快 1.9 倍；加了 padding 才到 2.9 倍。
3. **“占用率必须 100%”**：100% 占用率、ILP=1 的依赖链是 1.7 TFLOP/s；25% 占用率、ILP=4 是 2.2 TFLOP/s。占用率是手段，在飞请求数才是目标。
4. **“roofline 是硬上限”**：它依赖峰值频率、实际 DRAM 流量和理想重叠。本机 1.86 TFLOP/s 是 1455 MHz 的值，boost 后能到 2.45；拿 1.86 当“不可超越”会低估自己的 kernel。
5. **用“有用字节”算带宽**：stride=8 的有用带宽是 12.7 GB/s，但 DRAM 在跑 101.6 GB/s。报告带宽时必须写清是“有用”还是“DRAM 流量”，否则优化方向会反。
6. **引用 ncu 的硬件计数器**：本机 Pascal 不支持 ncu（权限/架构限制）。没有计数器时，用 A/B 实验 + 手算 sector 数 + roofline 判断；不要编造 “L2 hit rate 87%” 这类数字。

---

## 进阶：再往深一层

- **向量化访存**：把每个 lane 的 4 字节读改成 `float4`（16 字节），一个 warp 一次取 512 字节，减少指令数与地址计算。前提是数据 16 字节对齐、连续；对 `struct of arrays` 布局要小心。
- **只读缓存 `__ldg`**：`const __restrict__` 指针上的 `__ldg` 走只读路径，减少与 shared 争 L1。它不是 tiling 的替代，只是让未被复用的读少抢资源。
- **异步拷贝（guided）**：sm_80+ 的 `cp.async` 可以把 global→shared 的搬运与计算重叠，sm_90 的 TMA 更进一步。本机 sm_61 无法运行，这里只标方向；在 Pascal 上只能用双缓冲 + 寄存器预取模拟。
- **L2 swizzle / block 调度**：改变 block 的执行顺序，让相邻 block 复用同一批 B tile。本机 L2 只有 1 MiB，效果有限；在大 L2 的卡上，swizzle 能把 GEMM 再推高几个百分点。
- **sector 与 line 的区分**：新架构仍然是 32 B sector、128 B line，但 L1 的合并策略、sector promotion 行为会变。写跨架构 kernel 时，不要假设“一个 warp 一定一条 line”，用对齐和连续作为不变量。
- **正确性闸门**：本章的 bandwidth、transpose、bank、ILP、roofline、misalign kernel 都跑过 `compute-sanitizer --tool memcheck`，0 errors；性能对比只在正确性通过后进行。
- **测量方法**：本章所有对比都先 warmup，再交替运行取中位数；GPU 频率波动会让单次结果差 20% 以上（Ch 0 有完整规范）。

---

## 动手练习

1. 跑 `02_bandwidth`，对每个 stride 手算“每个 sector 用了几个 float”，和输出里的有用带宽对照；解释为什么 stride=1..8 的时间几乎不变。
2. 把 transpose 的 TILE 改成 16、32、64，分别测无 padding 与有 padding 的带宽；找出本机的最佳组合，并解释 TILE=64 时 shared 容量与占用率的变化。
3. 把 `bank_padding` 的 PAD 改成 0、1、2、3，测时间；画出 PAD 与时间的关系，解释为什么 PAD=1 已经够用，PAD=2 不一定更好。
4. 用 Little's law 估算：如果你的 kernel 每个 warp 只发 1 个 128 B load，DRAM 延迟 500 ns，需要多少 warp/SM 才能跑满 112.1 GB/s？如果每个 warp 发 4 个独立 load 呢？
5. 拿 Ch 6 的 matmul，算它的 AI（按实际全局流量），在 roofline 上标出 naive 与 TILE=32/64 的位置；再用 `roofline_sweep` 的拐点验证你的估计。
6. 写一个“AI=16”的 kernel（每元素 32 次 FMA + 读写各 4 字节），预测它应该落在带宽平台还是计算平台，实测验证；误差超过 20% 时找原因。

<details>
<summary>练习 4 的参考计算</summary>

```
每 SM 带宽 = 112.1 / 5 = 22.42 GB/s
在飞字节 = 22.42e9 × 500e-9 = 11.21 KiB
每个 warp 1 个 128 B load -> 需要 11.21K / 128 ≈ 90 个 warp
本机每 SM 最多 64 warp -> 1 个 load/warp 不够，必须 ILP
每个 warp 4 个独立 load -> 需要约 22 个 warp，即 35% 占用率
```

这就是“带宽 kernel 要么高占用率、要么高 ILP”的定量来源。数字随延迟假设变化，但量级不变。

</details>

---

## 本章重点整理

- warp 的 32 个 lane 访问连续 128 字节且对齐时，一次 line 全有用；跨 sector 的稀疏访问会让有用带宽掉到 1/8。
- 本机 stride=1 有用带宽 80.9 GB/s，stride=8 只有 12.7 GB/s，但 DRAM 流量仍是约 101.6 GB/s；优化要看 sector 利用率。
- shared 有 32 个 bank；同一列访问在 stride=32 时是 32 路冲突，padding 到 33 后 bank 分散。microbench 差距 15.15 倍，transpose 从 49.2 提到 73.6 GB/s。
- 占用率的本质是“在飞请求数”；Little's law 给出 `带宽 × 延迟` 的目标，ILP 与 occupancy 都能填这个目标。
- 本机依赖链在 50% 占用率饱和；25% 只慢约 1.3 倍，3.1% 慢约 10 倍；25% + ILP=4 能追平 100% + ILP=1。
- roofline：`P ≤ min(P_peak, BW×AI)`，本机 ridge 约 16.6 FLOP/byte；AI 16–32 之间是拐点，AI=64 时计算受限。

## 自我检核

- [ ] 不看笔记，能画出 warp 连续访问与 stride=8 访问的 sector 图，并算出利用率。
- [ ] 能解释为什么 stride=8 的时间与 stride=2 差不多，但有用带宽差 4 倍。
- [ ] 能说出 32 个 bank 的编号规则，并解释 `tile[32][33]` 为什么能消除列访问冲突。
- [ ] 能默写 Little's law 的形式，并用本机带宽/延迟估算需要的 warp 数。
- [ ] 能解释 25% 占用率下 ILP=4 为什么能追平 100% 占用率，以及 ILP=8 为什么不再涨。
- [ ] 拿到一个 kernel，能判断它在 roofline 的哪一侧，并说出至少两条验证实验。
- [ ] 能说出“有用带宽”和“DRAM 带宽”的区别，以及报告时为什么要注明。

## 延伸阅读

- **PMPP 4th ed., Chapter 6 “Performance Considerations”**
  - 读什么：6.1–6.5 节，global memory coalescing、shared memory bank conflict、occupancy、roofline 的原始叙述。
  - 学到什么：本章机制的教科书版本；本课用本机数字补了量化与失败例。
  - 前提：读完 Ch 5 的 SM 基础与 Ch 6 的 tiling。
- **CUDA C++ Best Practices Guide, “Coalesced Access to Global Memory” 与 “Shared Memory Bank Conflicts” 小节**
  - 读什么：合并访问的判定、bank conflict 的例子与 padding 建议。
  - 学到什么：官方检查清单；本章 transpose 与 bank microbench 的规范来源。
  - 前提：能写基本 CUDA kernel。
- **CUDA C++ Programming Guide, “Device Memory Accesses” 与 “Memory Optimizations”**
  - 读什么：global/shared/local 的访问语义、向量化 load、`__ldg` 的说明。
  - 学到什么：硬件行为的权威定义；注意不同 compute capability 的差异。
  - 前提：读完本章。
- **Volkov & Demmel, “Benchmarking GPUs to Tune Dense Linear Algebra”, SC 2008**
  - 读什么：occupancy、ILP、memory latency 的实验设计与结论。
  - 学到什么：为什么低占用率 + 高 ILP 能跑满；本章实验 2 的论文背景。
  - 前提：线性代数与 CUDA 基础。
- **Williams, Waterman & Patterson, “Roofline: An Insightful Visual Performance Model”, CACM 2009**
  - 读什么：第 2–3 节，roofline 的构造、AI 的定义、拐点的意义。
  - 学到什么：把 kernel 分类的严格方法；本章 sweep 实验的理论依据。
  - 前提：知道 FLOP 与 byte 的换算。

> 下一章换一个维度：同样的访存和并行度，浮点数的舍入、求和顺序与原子操作会让结果“每次都不一样”。性能之外，还有正确性与可复现性。

→ [Ch 8 数值考量：IEEE 754、归约误差与原子操作的非确定性](./08-numerical-considerations.md)
