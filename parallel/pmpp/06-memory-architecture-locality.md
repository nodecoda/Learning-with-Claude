# Ch 6 — 内存层次与数据局部性：从 global 到 register

> **目标**：把 GPU 的内存层次拆开：global、L2、L1/shared、register 各自多大、多快、由谁管理；用矩阵乘法把“数据复用”变成可测量的加速；理解 tiling 为什么能把全局访存降一个数量级，以及 tile size 的取舍从哪里来。学完你能对一个 kernel 做数据流量预算，并判断它该不该用 shared memory。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，1.86 TFLOP/s FP32，112.1 GB/s，L2 1 MiB，shared 48 KiB/block、96 KiB/SM），CUDA 12.4.131。本章 CUDA 实验在 `/tmp/pmpp-lab/ch06/` 用 `nvcc -O3 -arch=sm_61 -lineinfo` 编译，计时用 `cudaEvent`，输出为本机实测。

本章的可运行代码在 `/tmp/pmpp-lab/ch06/`：`08_matmul.cu`（原始对比）、`matmul_tile_compare.cu`（TILE=16/32/64 + 资源账）、`tile_bounds.cu`（越界失败例）、`tile128.cu`（shared 超限）。所有输出都来自本机，改动参数后应能复现同一趋势。

---

## 为什么需要这个？

Ch 5 讲的是 SM 里有什么：warp、寄存器、调度器、执行单元。那一章回答“计算怎么发生”。这一章回答另一半问题：**计算单元吃的数据从哪里来，来不来得及**。

先看一次本机运行。同一个矩阵乘法，N=1024，FP32，计算量都是 2.15 GFLOP：

```
naive（每线程一个输出）        19.878 ms   108.0 GFLOP/s
tiled（32x32 tile，每线程 2x2）  3.658 ms   587.1 GFLOP/s   5.43x
```

FLOP 一个没少，结果逐位相同（最大差异 0），时间差 5.4 倍。差别只在“每个 FLOP 需要从 global memory 搬多少字节”。GPU 的算力不是均匀地喂得饱的：成熟的 GEMM 实现会把数据在寄存器、shared、L1 之间反复复用，让每个字节服务几十次乘加，才接近峰值。

PMPP 第 5 章的核心论断是：**现代 GPU 的性能瓶颈，多数时候不是算术，而是数据搬运**。这一章把这句话拆成可计算的账。

---

## 先建立直觉：厨房与冰箱

```
       容量        延迟（数量级）      谁管理          本机规模
  ┌──────────┐   ┌──────────────┐   ┌──────────┐   ┌────────────────┐
  │ register │   │ 1 cycle      │   │ 编译器    │   │ 64K × 32-bit/SM │
  ├──────────┤   ├──────────────┤   ├──────────┤   ├────────────────┤
  │ shared   │   │ ~20-30 cycle │   │ 程序员    │   │ 48 KiB/block    │
  │  / L1    │   │              │   │ 显式分配  │   │ 96 KiB/SM       │
  ├──────────┤   ├──────────────┤   ├──────────┤   ├────────────────┤
  │ L2       │   │ ~200 cycle   │   │ 硬件      │   │ 1 MiB（全 GPU） │
  ├──────────┤   ├──────────────┤   ├──────────┤   ├────────────────┤
  │ global   │   │ ~400-800 cyc │   │ 硬件+驱动 │   │ 2 GiB, 112 GB/s │
  └──────────┘   └──────────────┘   └──────────┘   └────────────────┘
```

把 SM 想成一张工作台：寄存器是你手边的便签，shared memory 是工作台中央的备料盘，L1/L2 是身后的货架，global memory 是楼下仓库。做一道菜，如果把仓库里的原料一次只拿一根、用完再下楼，时间全花在楼梯上；正确做法是一次搬一筐到备料盘，手边反复取。

这个类比有一个边界：GPU 的“搬”不是自动的缓存预取，**shared memory 要你亲自写代码搬**。L1/L2 是硬件缓存，你只能通过访存模式影响命中率；shared 是软件管理的 scratchpad，复用是确定性的。这是本章最重要的一条分界。

---

## 底层机制：一次 global load 的旅程

一个线程执行 `x = A[i]`，地址先到 L1（与 shared 共享同一块 SRAM），未命中再到 L2，仍未命中才到 DRAM。数据以 **cache line** 为单位进入 L1，Pascal 的 line 是 128 字节；L2 与 DRAM 之间以 **32 字节 sector** 为单位传输（Ch 7 会把 sector 与合并访问讲透）。

```
thread 0..31 的地址
   │
   ▼
┌─────────────┐   命中：~20-30 cycle
│ L1 / shared │──────────────────────────► 返回
└─────┬───────┘
      │ miss（按 128B line 取，按 32B sector 补）
      ▼
┌─────────────┐   命中：~200 cycle
│ L2 (1 MiB)  │──────────────────────────► 返回
└─────┬───────┘
      │ miss
      ▼
┌─────────────┐   ~400-800 cycle，带宽 112.1 GB/s
│ DRAM (2 GiB)│──────────────────────────► 返回
└─────────────┘
```

延迟这么长，为什么程序还能跑满？因为 SM 同时驻留几十个 warp，一个 warp 等数据时调度器切到另一个（Ch 5 的延迟隐藏）。但“能藏住”有上限：同时在飞的访存请求字节数，必须够覆盖“带宽 × 延迟”。Ch 7 会用 Little's law 把这条算清楚。

### 各层的关键约束

| 层次 | 作用域 | 本机容量 | 关键约束 | 谁分配 |
|---|---|---|---|---|
| register | 每线程 | 最多 255 个/线程，64K/SM | 超了会 spill 到 local memory（本质是 global） | 编译器 |
| shared | 每 block | 48 KiB/block，96 KiB/SM | 静态数组编译期定大小；bank conflict 会拖慢 | 程序员 |
| L1 | 每 SM | 与 shared 共用 SRAM | 命中率由访存模式决定，不可编程 | 硬件 |
| L2 | 全 GPU | 1 MiB | 所有 SM 共享；工作集超过它就失效 | 硬件 |
| global | 全 GPU | 2 GiB，112.1 GB/s | 延迟高、带宽有限；合并访问决定有效带宽 | 驱动/`cudaMalloc` |

两条容易忽略的事实：

1. **register spill 不是“免费的慢一点”**。spill 的变量被写到 local memory，每次读写都走 global 路径，还可能制造额外流量。`-Xptxas -v` 里看到 `spill stores` 就要警觉。
2. **L1 与 shared 抢同一块 SRAM**。Pascal 上把 48 KiB 配成 shared，留给 L1 的容量就更少；反过来，shared 用得多，普通 global load 的缓存命中率可能下降。这不是“加了 shared 一定赢”的保证。

---

## 数据局部性：时间与空间

局部性有两种：

- **时间局部性（temporal locality）**：同一个地址在短时间内被多次访问。矩阵乘里，`A[row][k]` 被这一行的所有输出列复用。
- **空间局部性（spatial locality）**：相邻地址被一起访问。一个 warp 连续读 `A[row][k..k+31]`，一次 line 取回 128 字节，32 个线程都用得上。

矩阵乘法的复用结构可以用一张图看清：

```
C[i][j] = Σ_k A[i][k] * B[k][j]

         k →
   A:  i 行 ────────────────►   每个 A[i][k] 被 j=0..N-1 复用 N 次
   B:  k 行 ────────────────►   每个 B[k][j] 被 i=0..N-1 复用 N 次
   C:  i,j 一个点               只写一次
```

朴素实现让每个线程独立算一个 `C[i][j]`，于是 `A` 的同一行被 N 个线程各读一遍，`B` 的同一列也被 N 个线程各读一遍。逻辑上总共 `2N³` 次全局读。N=1024 时是 21.5 亿次、8.0 GiB。硬件缓存能吸收一部分，但 1 MiB 的 L2 装不下 4 MiB 的 A 或 B，命中率有限。

**shared memory 的作用，是把“复用”从“碰运气的缓存”变成“确定性的搬运”**：一个 block 把一小块 A、一小块 B 搬到 shared，block 内所有线程反复使用，用完再搬下一块。

---

## 从 naive 到 tiled：把流量降一个数量级

### 第一步：朴素版本

```cuda
// /tmp/pmpp-lab/ch06/08_matmul.cu（节选）
__global__ void matmul_naive(const float* __restrict__ A, const float* __restrict__ B,
                             float* __restrict__ C, int n) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  float acc = 0.f;
  for (int k = 0; k < n; ++k) acc += A[(size_t)row * n + k] * B[(size_t)k * n + col];
  C[(size_t)row * n + col] = acc;
}
```

每个线程做 N 次乘加，读 A 的 N 个元素、B 的 N 个元素。block 内相邻线程共享 A 的同一行（warp 内是广播）和 B 的连续列（合并访问），所以它并不是“完全乱读”；真正的浪费是**每个 block 都把同一批 A/B 重新从 L2/DRAM 取一遍**。

把 warp 的访存摊开看，naive 版本并不是“随机乱读”，但复用发生在错误的层级：

```
一个 16x16 block（warp 覆盖两行）在固定 k 时：
  A[row][k]      同一行的 16 个线程读同一个地址 -> 广播，1 次事务
  B[k][col..col+15]  连续 16 个 float -> 合并，1-2 个 sector
  C[row][col]    每线程一个，最终写一次

问题不在单次访问，而在循环：k 从 0 到 N-1，
每个 block 都把 A 的 16 行、B 的 16 列完整走一遍，
下一轮 k 再走一遍时，数据早已被其他 block 挤出 L1/L2。
```

所以 naive 的瓶颈是**跨 block 的重复读取**，不是 warp 内的合并。tiling 把“每个 block 独立读完整行/列”改成“每个 block 只读自己那一小块，块内共享”。

### 第二步：tiled 版本

```cuda
// TILE=32，16x16=256 线程/block，每线程算 2x2 个输出
__global__ void matmul_tiled(const float* __restrict__ A, const float* __restrict__ B,
                             float* __restrict__ C, int n) {
  __shared__ float As[32][32];
  __shared__ float Bs[32][32];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * 32 + ty;
  const int col = blockIdx.x * 32 + tx;
  float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;

  for (int t = 0; t < n / 32; ++t) {
    // 256 个线程各搬 4 个元素，凑满 32x32 的 As/Bs
    As[ty][tx]       = A[(size_t)row * n + t * 32 + tx];
    As[ty][tx + 16]  = A[(size_t)row * n + t * 32 + tx + 16];
    As[ty + 16][tx]  = A[(size_t)(row + 16) * n + t * 32 + tx];
    As[ty + 16][tx + 16] = A[(size_t)(row + 16) * n + t * 32 + tx + 16];
    Bs[ty][tx]       = B[(size_t)(t * 32 + ty) * n + col];
    Bs[ty][tx + 16]  = B[(size_t)(t * 32 + ty) * n + col + 16];
    Bs[ty + 16][tx]  = B[(size_t)(t * 32 + ty + 16) * n + col];
    Bs[ty + 16][tx + 16] = B[(size_t)(t * 32 + ty + 16) * n + col + 16];
    __syncthreads();

    for (int k = 0; k < 32; ++k) {
      const float a0 = As[ty][k],      a1 = As[ty + 16][k];
      const float b0 = Bs[k][tx],      b1 = Bs[k][tx + 16];
      acc00 += a0 * b0;  acc01 += a0 * b1;
      acc10 += a1 * b0;  acc11 += a1 * b1;
    }
    __syncthreads();
  }
  C[(size_t)row * n + col]             = acc00;
  C[(size_t)row * n + col + 16]        = acc01;
  C[(size_t)(row + 16) * n + col]      = acc10;
  C[(size_t)(row + 16) * n + col + 16] = acc11;
}
```

两个 `__syncthreads()` 缺一不可：第一个保证 tile 搬完再算；第二个保证这一轮算完、没人还在读旧 tile 时才进入下一轮覆盖。少一个就是数据竞争（Ch 7 的踩雷会再提）。

### 为什么 tiled 能减少全局访存

算一笔账。对 TILE=T 的版本：

- 每个 block 处理 T×T 个输出，需要读 A 的 T×T 块和 B 的 T×T 块，共 `2T²` 个 float。
- 整个矩阵有 `(N/T)²` 个 block，所以全局读总量是 `(N/T)² × 2T² = 2N³/T`。
- 朴素版本是 `2N³`。**比值正好是 T**。

N=1024：

| 版本 | 全局读次数 | 读字节 | 相对 naive |
|---|---:|---:|---:|
| naive | 2.147 G | 8.00 GiB | 1× |
| TILE=16 | 0.134 G | 0.50 GiB | 1/16 |
| TILE=32 | 0.067 G | 0.25 GiB | 1/32 |
| TILE=64 | 0.034 G | 0.12 GiB | 1/64 |

这还没算 shared 内部的读取。tile 把“每个元素从 global 取 N 次”变成“从 global 取 N/T 次，其余从 shared 取”。shared 的带宽远高于 global，且延迟可控，于是计算单元不再饿肚子。

把复用写成“每 block 的预算”，更容易在写代码前判断收益。TILE=32 的 block：

```
输入：As 32x32 + Bs 32x32 = 2048 个 float = 8 KiB 全局读
计算：32x32x32 次 FMA = 65536 FLOP
输出：32x32 个 float = 4 KiB 全局写
shared 读：每个线程在 k 循环里读 4 个值，256 线程 x 32 次 = 32768 次读
```

也就是说，8 KiB 的全局流量换来 65536 FLOP，约 8 FLOP/byte；同时 shared 承担了 32768 次读，平均每个输入元素被 shared 服务 16 次。tile 越大，这个“每字节换多少 FLOP”越高，但 shared 容量与寄存器压力也越大。写 kernel 前先把这三行数字列出来，比直接调 tile 更快找到方向。

用算术强度看更直观。tile=32 时，每个 block 从 global 读 `2×32²` 个 float（A、B 各一半），做 `2×32³` 次 FLOP；两者相除得到 `2×32³ / (2×32²×4) = 32/4 = 8 FLOP/byte`。注意不能只数 A 的复用：A、B 各贡献一半流量，只算一边会把算术强度高估一倍。8 FLOP/byte 已经接近本机 ridge point 16.6 的量级；naive 只有约 0.25 FLOP/byte，牢牢卡在带宽侧（Ch 7 的 roofline）。

### 本机实测：tile=16 vs 32 vs 64

`matmul_tile_compare.cu` 用 16×16 线程、每线程 `R×R` 个输出（R = TILE/16），warmup 后交替跑 5 次取中位数：

```
N=1024, FLOP=2.15 GFLOP, warmup + 5 次交替取中位数
kernel                             时间(ms)      GFLOP/s 相对 naive
naive（每线程 1 输出）                 19.674        109.2    1.00x
tiled TILE=16, 1x1/thread              7.585        283.1    2.59x
tiled TILE=32, 2x2/thread              3.512        611.4    5.60x
tiled TILE=64, 4x4/thread              2.222        966.7    8.86x
```

同一份 08_matmul 连续跑三次，能看到时钟与调度带来的波动：

```
run 1: naive 19.878 ms / 108.0 GFLOP/s   tiled 3.658 ms / 587.1 GFLOP/s   5.43x
run 2: naive 38.284 ms /  56.1 GFLOP/s   tiled 5.924 ms / 362.5 GFLOP/s   6.46x
run 3: naive 19.160 ms / 112.1 GFLOP/s   tiled 3.564 ms / 602.5 GFLOP/s   5.38x
```

run 2 是刚开机、SM 还没升到 boost 频率时的结果；绝对时间翻倍，但加速比仍在 5–6.5 之间。这提醒我们：**比较优化时看比值和趋势，不要拿一次绝对时间下结论**。本章后面所有表格都取 warmup 后的中位数。

课程早期记录的 08_matmul 基线是 naive 20.098 ms（106.9 GFLOP/s）、tiled 32×32 + 2×2 3.977 ms（540.0 GFLOP/s）、5.05×；本次复跑落在同一量级（naive 19.878 ms / 108.0 GFLOP/s，tiled 3.658 ms / 587.1 GFLOP/s，5.43×）。GPU 频率会波动，绝对值有 5–10% 的漂移，但“tiled 快 5 倍以上”稳定。

资源账单（`-Xptxas -v`）：

| 版本 | 寄存器/线程 | shared/block | 常驻 block/SM | 占用率 |
|---|---:|---:|---:|---:|
| naive | 32 | 0 | 8（线程上限） | 100% |
| TILE=16 | 30 | 2 KiB | 8 | 100% |
| TILE=32 | 40 | 8 KiB | 6 | 75% |
| TILE=64 | 56 | 32 KiB | 3 | 37.5% |

这里出现了一个反直觉结果：**TILE=64 的占用率只有 37.5%，却最快**。原因有三条：

1. 全局读比 TILE=32 又少一半（0.12 GiB vs 0.25 GiB）。
2. 每线程 16 个累加器 + 4×4 输出，寄存器复用充分，ILP 高；一个 warp 有更多独立的 FMA 可发射，延迟被指令级并行盖住，不依赖 warp 数量。
3. 每个 block 的计算量更大，摊薄了 tile 装载与同步开销。

占用率是“隐藏延迟的手段”，不是目标。TILE=64 用更少的 warp、更高的 ILP 和更低的流量，赢过了 100% 占用率的 TILE=16。Ch 7 会把这条展开成 occupancy vs ILP 的定量讨论。

### 静态 shared 与动态 shared

上面的写法是静态分配：大小在编译期确定。

```cuda
__shared__ float As[32][32];   // 编译期 4 KiB
```

大小要运行时决定时，用动态 shared：

```cuda
extern __shared__ float smem[];          // 大小由 launch 的第三个参数给
float* As = smem;                        // 前 TILE*TILE 个 float
float* Bs = smem + TILE * TILE;          // 后 TILE*TILE 个
// launch:
matmul_dyn<<<grid, block, 2 * TILE * TILE * sizeof(float)>>>(A, B, C, N, TILE);
```

动态 shared 的常见坑：`sizeof(smem)` 得到的是指针大小（8），不是数组大小；容量要自己算，并且默认每 block 上限是 48 KiB。Pascal 支持通过 `cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` 申请到 96 KiB/SM 的上限，但超过 48 KiB 后每个 SM 只能驻留一个 block，占用率会骤降。

### 边界与失败例

**失败 1：N 不能被 TILE 整除**。把上面的 kernel 直接用在 N=1000、TILE=32 上，grid 取 `ceil(1000/32)=32`，线程会访问到第 1024 行/列：

```
========= Invalid __global__ read of size 4 bytes
=========     at matmul_tiled_noguard(...)+0x2f8 in tile_bounds.cu:18
=========     by thread (0,11,0) in block (0,31,0)
=========     Address ... is out of bounds
=========     and is 12001 bytes after the nearest allocation ... of size 4000000 bytes
```

`cudaGetLastError()` 在 launch 时可能返回成功；必须用 `compute-sanitizer --tool memcheck` 才能稳定抓到。正确做法是给每一次 global 读写加 `if (row < n && col < n)`，并让搬运循环对越界位置写 0（不是跳过，否则 shared 里是脏值）。

**失败 2：TILE 太大，shared 放不下**。把 TILE 改成 128，两个 128×128 的 float tile 需要 128 KiB：

```
ptxas error : Entry function '_Z8big_tilePf' uses too much shared data
              (0x20000 bytes, 0x18000 max)
```

0x20000 = 128 KiB，0x18000 = 96 KiB。这不是运行时错误，是编译期就拒绝。tile size 的上限首先由 shared 容量决定，其次由寄存器和占用率决定。
上面的 tiled kernel 通过 `compute-sanitizer --tool racecheck`（0 hazards）；`tile_bounds.cu` 的越界是故意保留的失败例，不能当作可运行代码。
即使改用动态 shared，96 KiB 也是每个 SM 的上限，不是每个 block 的默认额度；超过 48 KiB 要先调用 `cudaFuncSetAttribute`，而且此时一个 SM 只能放一个 block，占用率直接掉到 12.5%（256 线程 / 2048）。

---

## 对比与取舍

| 方案 | 全局读 | 复用方式 | 优点 | 代价 | 适用 |
|---|---:|---|---|---|---|
| naive | 8.0 GiB | 依赖 L1/L2 | 代码短，无同步 | 带宽受限，N 大时惨 | 教学、极小 N |
| TILE=16 | 0.50 GiB | shared 16×16 | 寄存器少、占用率高 | 流量仍是 32 的 2 倍 | 寄存器紧张、小 SM |
| TILE=32 | 0.25 GiB | shared 32×32 | 流量与占用率平衡 | 需要 2×2 寄存器块 | 通用起点 |
| TILE=64 | 0.12 GiB | shared 64×64 | 流量最低、ILP 高 | 32 KiB shared，占用率 37.5% | 大 N、算力充足 |
| TILE=128 | — | — | 理论流量更低 | 128 KiB > 96 KiB，编译失败 | 本机不可用 |

tile size 的选择不是“越大越好”，而是一个三维约束：

```
        全局流量 ∝ 1/TILE
                 ▲
                 │  越大越省带宽
                 │
  占用率 ∝ 1/(寄存器 × 线程数) 与 shared 容量
                 │  越大越低
                 ▼
        边界：shared ≤ 48 KiB/block（默认）
              寄存器 ≤ 255/线程
              总线程 ≤ 2048/SM
```

实用的选择顺序：先让 tile 装得下（shared 与寄存器），再保证每个 SM 至少能驻留 2–3 个 block（否则一个 block 的同步会让 SM 空转），最后在候选里测。TILE=64 在本机赢，不代表在 48 KiB shared、寄存器更紧的卡上也赢；要按 `-Xptxas -v` 和实测决定。

tile 的收益也不是线性的：从 16 到 32，全局读减半、时间从 7.585 ms 降到 3.512 ms；从 32 到 64，读再减半，时间只降到 2.222 ms（少了 37%），因为此时瓶颈开始从 global 转向 shared 带宽、寄存器压力和同步。继续加大 tile 的边际收益越来越小，直到 shared 容量把它一刀切断。优化的停止点，是“再改一个参数，收益小于测量噪声”。

还有一个容易被忽略的维度：**tile 大小要和 N、SM 数量一起看**。N=1024、TILE=64 时，grid 是 16×16=256 个 block；本机 5 SM、每 SM 驻留 3 个 block，共 15 个并发 block，需要约 17 波才能跑完。如果 N=128、TILE=64，grid 只有 2×2=4 个 block，连 5 个 SM 都填不满，再好的复用也救不了并行度。小矩阵更适合小 tile，或者退回 naive/单 block 方案；tile 不是无条件正确的。

反过来，N 很大时（例如 8192），tile 的收益接近理论上限，但中间矩阵 C 是 256 MiB，写回流量开始显著；这时要重新做整条链路的预算，不能只盯 A/B 的读。

---

## 踩雷集锦

1. **“用了 shared 就一定更快”**：shared 有装载成本、同步成本和 bank conflict。小 N（例如 N=64）时，tile 装载与 `__syncthreads()` 的开销可能超过省下的 global 流量；先用流量账判断复用是否足够。
2. **“占用率越高越好”**：TILE=64 只有 37.5% 占用率，却比 100% 的 TILE=16 快 3.4 倍。占用率是隐藏延迟的手段；有足够 ILP 时，低占用率也能跑满算力。
3. **少写一个 `__syncthreads()`**：第一个 sync 保证“搬完再算”，第二个保证“算完再覆盖”。少第二个，快线程会提前写下一轮 tile，慢线程还在读旧值，结果随机错。用 `compute-sanitizer --tool racecheck` 抓。
4. **只算读、不算写**：C 的写流量是 `N²×4` 字节，N=1024 时 4 MiB；相对 8 GiB 的 naive 读很小，但在带宽受限的小 kernel 里不能忽略。带宽账永远读写一起算。
5. **指望 L2 替代 shared**：本机 L2 只有 1 MiB，N=1024 的 A 是 4 MiB、B 是 4 MiB，工作集放不下。L2 能吸收部分复用，但不能提供 tile 级别的确定性。
6. **用 `int` 算 `row * n + col`**：N=46341 时 N² 超过 2³¹，索引溢出成负数。矩阵规模稍大就要用 `size_t` 或 `long long`；上面的代码全部用 `(size_t)` 强转。
7. **把静态 shared 开到 64 KiB 就以为能跑**：默认每 block 上限 48 KiB；超过要动态 shared + `cudaFuncSetAttribute`，而且每个 SM 的 96 KiB 上限会让占用率掉到 1 个 block。

---

## 进阶：再往深一层

- **register tiling**：TILE=64 的 4×4 输出块已经是寄存器分块。继续加大到 8×8（每线程 64 个累加器）会吃光寄存器并 spill，收益转负。经典 GEMM 用“shared tile + register tile”两级分块，让每个 float 从 shared 到寄存器后被复用多次。
- **double buffering**：把“搬下一块”和“算当前块”重叠。Pascal 没有 `cp.async`，常见做法是用两组 shared buffer + 寄存器预取，或把装载拆到计算循环里；需要小心同步。
- **`cp.async` / TMA（guided）**：sm_80+ 的异步拷贝可以把 global→shared 的搬运从寄存器路径解放出来，并由硬件管理完成顺序。本机 sm_61 无法运行，这里只标注方向，不给假输出。
- **L2 局部性**：block 的调度顺序影响 L2 命中。把相邻的 block 映射到相邻的 B 列/行（block swizzle），可以让同一批 B tile 在 L2 里多活一会儿。本机 L2 只有 1 MiB，效果有限，但在大 L2 的卡上明显。
- **`__ldg` 与只读缓存**：Pascal 的 `__ldg` 走只读数据路径，适合 `const __restrict__` 的输入。它不替代 tiling，只是让未被 tile 覆盖的读少抢一点 L1。
- **`const __restrict__` 的价值**：告诉编译器 A、B、C 不重叠，允许它把读提前、合并，并走只读缓存。它不是正确性要求，但在 tiled kernel 里通常能少几条指令。
- **`__launch_bounds__` 控制寄存器**：给 kernel 加 `__launch_bounds__(256, 2)` 会告诉编译器“每 block 256 线程、每 SM 至少 2 个 block”，它据此限制寄存器用量，可能避免 spill，也可能为了降寄存器而多算几条指令。这是一个显式的取舍开关，不是越多越好。
- **尾块与负载均衡**：N 不能被 TILE 整除时，最后一个 block 的有效工作更少；如果 grid 很大，尾块占比小，影响有限；如果 grid 很小（本机 5 SM），尾块可能让某些 SM 提前空转。可以用“主循环处理整 tile + 单独处理尾巴”的两段式 kernel。
- **测量方法**：本章所有对比都用“warmup + 交替 + 中位数”。第一次 launch 会受模块加载和时钟爬升影响；单次对比很容易把 20% 的噪声当成优化收益（Ch 0 已给出规范）。

---

## 动手练习

1. 把 `matmul_tile_compare.cu` 的 TILE 改成 16、32、64，用 `-Xptxas -v` 记录寄存器/shared，手算每个版本的常驻 block 数与占用率，和实测时间对照。
2. 给 tiled kernel 加边界检查，使 N=1000 也能正确运行；用 `compute-sanitizer --tool memcheck` 验证 0 error，并与 CPU 参考结果比较最大误差。提示：越界的 shared 位置要写 0，不能留脏值。
3. 写一个动态 shared 版本，TILE 由命令行参数传入；测试 TILE=32 与 48，观察 48 时占用率的变化。
4. 只改 naive 的 B 访问方式（例如把 B 转置后再乘），测时间变化，解释为什么“转置”能改善合并访问，以及它和 tiling 的区别。
5. 估算 N=2048 时 naive 与 TILE=32 的全局读字节，和 112.1 GB/s 的理论下限比较；预测时间，再实测验证。

<details>
<summary>练习 2 的参考思路（先自己写，再看）</summary>

```cuda
const bool valid = (row < n) && (col < n);
for (int t = 0; t < (n + 31) / 32; ++t) {
  const int gx = t * 32 + tx;
  const int gy = t * 32 + ty;
  As[ty][tx] = (row < n && gx < n) ? A[(size_t)row * n + gx] : 0.f;
  // ... 其余三个 As 元素同理
  Bs[ty][tx] = (gy < n && col < n) ? B[(size_t)gy * n + col] : 0.f;
  // ... 其余三个 Bs 元素同理
  __syncthreads();
  for (int k = 0; k < 32; ++k) { /* 累加 */ }
  __syncthreads();
}
if (valid) C[(size_t)row * n + col] = acc00;  // 其余三个输出同理
```

关键点：搬运阶段用 0 填充越界 tile，计算阶段所有线程都做完整 32 次乘加，最后只在有效输出位置写回。这样既没有越界，也不会把脏 shared 值算进去。

</details>

---

## 本章重点整理

- 内存层次的本机规模：register 64K/SM、shared 48 KiB/block（96 KiB/SM）、L2 1 MiB、global 2 GiB / 112.1 GB/s；越靠近计算越快越小。
- 性能问题先做流量账：naive GEMM 逻辑读 2N³ 次，tiled 降到 2N³/TILE，TILE=32 时少 32 倍。
- shared memory 是软件管理的 scratchpad，复用确定；L1/L2 是硬件缓存，只能通过访存模式影响。
- 本机 tile 对比：naive 19.674 ms；TILE=16 7.585 ms；TILE=32 3.512 ms；TILE=64 2.222 ms。TILE=64 占用率只有 37.5%，靠低流量和高 ILP 取胜。
- tile size 受 shared 容量、寄存器、占用率、并行度共同约束；TILE=128 在本机编译期就因 128 KiB > 96 KiB 失败。
- 边界检查不是可选项：N 不能被 TILE 整除时，无检查的 kernel 会越界，且 `cudaGetLastError()` 抓不到。
- 绝对时间会被时钟与并发干扰；报告优化收益时同时给加速比与测量条件（warmup、中位数、数据规模）。

## 自我检核

- [ ] 不看笔记，能画出 register → shared/L1 → L2 → global 的层次图，并说出每层在本机的容量与延迟量级。
- [ ] 能解释 tiled GEMM 的全局读为什么是 `2N³/TILE`，并手算 N=1024、TILE=32 的字节数。
- [ ] 能解释为什么 TILE=64 占用率更低却更快，至少给出两个原因。
- [ ] 能说出静态 shared 与动态 shared 的区别，以及动态 shared 超过 48 KiB 时要做什么。
- [ ] 拿到一个 N=1000 的 tiled kernel，能指出哪里会越界，并写出带 0 填充的修复。
- [ ] 能解释“L2 不能替代 shared”在本机上的具体原因（容量数字）。
- [ ] 能说出 tile 从 16→32→64 的边际收益为什么递减，以及停止优化的判据。

## 延伸阅读

- **PMPP 4th ed., Chapter 5 “Memory Architecture and Data Locality”**
  - 读什么：5.1–5.4 节，重点是 memory hierarchy、tiling 的动机、shared memory 的使用与 tile size 讨论。
  - 学到什么：本章机制的原始叙述与更多硬件细节；本课用本机数字补了量化。
  - 前提：读完 Ch 5 的 SM 基础（warp、寄存器、调度）。
- **CUDA C++ Programming Guide, “Memory Hierarchy” 与 “Shared Memory” 小节**
  - 读什么：device memory 的层次、shared 的声明方式、动态 shared、`__syncthreads()` 的语义。
  - 学到什么：官方 API 与语义边界；本章代码的规范来源。
  - 前提：能写基本 CUDA kernel。
- **Goto & van de Geijn, “Anatomy of High-Performance Matrix Multiplication”, ACM TOMS 34(3), 2008**
  - 读什么：blocking 的分层结构（L2 → L1 → register）与“为什么 GEMM 能达到峰值”。
  - 学到什么：tiling 的一般理论；本章只做了 shared 一层，论文把 register tiling 也讲透。
  - 前提：线性代数与 cache 基础。
- **Volkov & Demmel, “Benchmarking GPUs to Tune Dense Linear Algebra”, SC 2008**
  - 读什么：occupancy、ILP、memory latency 的实验方法。
  - 学到什么：为什么“低占用率 + 高 ILP”也能跑满；本章 TILE=64 的现象在论文里有系统解释。
  - 前提：读完本章。
- **CUDA C++ Best Practices Guide, “Memory Optimizations”**
  - 读什么：coalescing、shared memory、register pressure 的检查清单。
  - 学到什么：把本章的流量账落成工程检查项；Ch 7 会展开 coalescing 与 bank conflict。
  - 前提：无。

> 下一章把“访存模式”拆成四个可测量的旋钮：warp 内的合并访问、shared 的 bank conflict、占用率与 ILP 的平衡，以及 roofline。tiling 解决了“搬多少”，Ch 7 解决“怎么搬”。

→ [Ch 7 性能考量：coalescing、bank conflict、occupancy 与 roofline](./07-performance-considerations.md)
