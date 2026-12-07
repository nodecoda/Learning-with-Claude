# Ch 28 — 性能工程方法论与面试表达：五级 matmul 叙事

> **目标**：把前 27 章收成一套可重复的性能工程循环：测量 → 建模 → 假设 → 只改一个变量 → 验证 → 记录。学会用“五级 matmul”把 PMPP 的核心概念串成 30 分钟面试叙事，并能对每个数字做归因。学完你不只会优化 kernel，还能在面试里讲清楚为什么每一步有效、什么时候无效。

> **环境**：GTX 1050（sm_61），CUDA 12.4。基线数字来自本机实测；寄存器分块版本在 `/tmp/pmpp-lab/ch28/mm4.cu`，资源账单用 `-Xptxas -v`，计时用 `cudaEvent`。GPU 共享/降频会显著影响绝对值，本章会专门讲这个陷阱。

---

## 为什么需要这个？

面试里最容易被淘汰的回答不是“我不知道”，而是“我把它调快了 5 倍”却说不清哪 5 倍、为什么、在什么条件下成立。PMPP 给了你模式与模型，但面试官要听的是**归因链**：

```
现象（113.2 → 970.0 GFLOP/s）
  → 机制（全局访存从 2N³ 降到 2N³/TILE）
  → 证据（shared 复用、SASS 的 STS/LDS/BAR、带宽账）
  → 边界（tile 再大受 shared/occupancy 限制）
  → 下一步（寄存器分块 / 双缓冲 / Tensor Core）
```

这条链就是性能工程。本章把它拆成可练习的步骤，并给出一个能讲 30 分钟、经得起追问的 matmul 案例。

---

## 先建立直觉：性能工程是一个闭环，不是一次调参

```
        ┌──────────────────────────────────────────────┐
        │  1. 定义指标：时间 / GB/s / GFLOP/s / %峰值   │
        └───────────────────┬──────────────────────────┘
                            ▼
        ┌──────────────────────────────────────────────┐
        │  2. 建模：roofline、occupancy、流量账         │
        └───────────────────┬──────────────────────────┘
                            ▼
        ┌──────────────────────────────────────────────┐
        │  3. 假设：瓶颈是带宽 / 延迟 / 计算 / 同步     │
        └───────────────────┬──────────────────────────┘
                            ▼
        ┌──────────────────────────────────────────────┐
        │  4. 实验：只改一个变量，A/B 交替，取中位数    │
        └───────────────────┬──────────────────────────┘
                            ▼
        ┌──────────────────────────────────────────────┐
        │  5. 验证：正确性 + SASS/PTX + 复现            │
        └───────────────────┬──────────────────────────┘
                            ▼
        ┌──────────────────────────────────────────────┐
        │  6. 记录：版本、条件、数字、结论、下一步      │
        └───────────────────┬──────────────────────────┘
                            └──────────► 回到 1
```

闭环里最容易漏掉的是第 5 步和第 6 步。没有正确性验证，优化可能只是“算错了但更快”；没有记录，下一次会重复同样的实验。

---

## 第 1 步：定义指标——不要只报时间

同一组数字，至少有四种说法：

| 指标 | 公式 | 什么时候用 | 本机例子 |
|---|---|---|---|
| 时间 | `ms` | 端到端比较 | tiled matmul 3.55 ms |
| 带宽 | `bytes / time` | 带宽受限 kernel | vector add 96.2 GB/s |
| 吞吐 | `FLOP / time` | 计算受限 kernel | tiled matmul 605.4 GFLOP/s |
| 峰值占比 | `达成 / 理论峰值` | 判断还有多少空间 | 605.4 / 1860 ≈ 32.5% |

**只报时间的问题**：N 变了、字节数变了、机器变了，时间不可比。报“96.2 GB/s，占 112.1 GB/s 的 85.8%”，别人才知道你在谈 DRAM 带宽；报“605 GFLOP/s，占 FP32 峰值 32.5%”，别人才知道这不是 Tensor Core 的数字。

**计算账要写全**：

```
vector add: bytes = 3 × N × 4（读 a、读 b、写 c）
GEMM:       FLOP  = 2 × N³（乘 + 加）
transpose:  bytes = 2 × N² × 4（读 + 写）
reduction:  bytes = N × 4（读；输出忽略）
```

---

## 第 2 步：建模——先算上界，再看差距

### Roofline

```
可达性能 = min(峰值算力, 峰值带宽 × 算术强度)
算术强度 = FLOP / byte
```

本机：`1.86 TFLOP/s ÷ 112.1 GB/s ≈ 16.6 FLOP/byte`。

| kernel | 算术强度 | 受限 | 上界 | 本机实测 | 峰值占比 |
|---|---:|---|---:|---:|---:|
| vector add | 1 / 12 ≈ 0.08 | 带宽 | 112.1 GB/s | 96.2 GB/s | 85.8% |
| transpose | 0 | 带宽 | 112.1 GB/s | 73.3 GB/s | 65.4% |
| reduction | 1 / 4 = 0.25 | 带宽/延迟 | 112.1 GB/s | 102.3 GB/s | 91.3% |
| GEMM naive | ≈ 0.25 | 带宽 | ~112 GB/s | 113.2 GFLOP/s | 6.1% |
| GEMM tiled | ≈ 8 | 计算 | 1.86 TFLOP/s | 605.4 GFLOP/s | 32.5% |

注意 GEMM naive 的“峰值占比”用的是 FP32 峰值，但它的瓶颈是带宽；这就是为什么 roofline 要同时画两条线，而不是只看一个百分比。

### Occupancy 预算

```
每 SM 线程上限：2048
每 SM 寄存器：65536
每 SM shared：96 KiB
每 block 线程：256（例子）
```

tiled matmul（32 regs/thread，8 KiB smem/block）：

```
寄存器：65536 / (32 × 256) = 8 blocks
线程：  2048 / 256 = 8 blocks
shared：96 KiB / 8 KiB = 12 blocks
→ 上限 = 8 blocks = 2048 threads = 100% occupancy
```

寄存器分块版本（56 regs/thread，32 KiB smem/block，L3 用的配置）：

```
寄存器：65536 / (56 × 256) = 4.57 → 4 blocks
线程：  2048 / 256 = 8 blocks
shared：96 KiB / 32 KiB = 3 blocks
→ 上限 = 3 blocks = 768 threads = 37.5% occupancy
```

先算这个预算，再决定“要不要加寄存器分块”。如果配置更激进（例如 94 regs/thread、8 KiB smem），寄存器会把 occupancy 压到 25%；你必须用 ILP 补回来，补不回来就会更慢。

---

## 第 3 步：假设——瓶颈只有四类

| 瓶颈 | 症状 | 验证方法 | 优化方向 |
|---|---|---|---|
| 带宽 | 算术强度低；时间 ≈ bytes / 带宽 | 算 roofline；做只读/只写变体 | 合并访问、减少流量、复用 |
| 延迟 | occupancy 低；访存依赖链长 | 提高 occupancy/ILP 看是否变快 | 更多 warp、预取、双缓冲 |
| 计算 | 算术强度高；FMA 密度高 | 算 FLOP 峰值占比；看 SASS | 更多 ILP、Tensor Core、低精度 |
| 同步/控制 | `BAR.SYNC` 多；divergence 重 | 去掉同步/统一分支做 A/B | 减少同步、warp 原语、重排 |

**一个假设必须能被证伪**。例如“这个 kernel 是带宽受限”可以被证伪：如果把它改成只读不写，时间没有明显下降，说明瓶颈不在写带宽。

---

## 第 4 步：实验——只改一个变量

### 测量协议（复习 Ch 0）

1. warmup 5 次以上。
2. 重复 30–100 次，取中位数。
3. A/B 交替运行，避免温度/频率漂移只影响一个版本。
4. 固定 N、block、tile、编译选项。
5. 记录 GPU 型号、时钟、CUDA 版本、是否有其他进程。

### 一个真实的测量陷阱：同一份代码，370 vs 636 GFLOP/s

本机写了一个寄存器分块 matmul（64×64 block，16×16 线程，每线程 4×4 输出）。同一份二进制，在不同时间测：

```
安静窗口：  600–636 GFLOP/s
有其他 GPU 负载：338–370 GFLOP/s
```

差异不是代码，是 GPU 被别的进程共享、频率与 SM 占用变化。**如果你只报一个数字，别人无法判断它代表什么**。正确写法：

> “在 GPU 空闲、时钟 1.7–1.8 GHz 时，寄存器分块版本约 600–636 GFLOP/s；与其他 kernel 并发时降到 338–370。所有 A/B 对比都在同一进程内交替运行，结论只看相对趋势。”

这也是为什么本课前面章节的数字都注明“本机实测、会波动”。

### A/B 模板

```cuda
// 伪代码：同一进程内交替跑 A/B，取各自中位数
for (int round = 0; round < 5; ++round) {
  tA.push_back(bench([&]{ kernelA<<<...>>>(...); }));
  tB.push_back(bench([&]{ kernelB<<<...>>>(...); }));
}
printf("A median %.3f ms, B median %.3f ms, speedup %.2fx\n",
       median(tA), median(tB), median(tA) / median(tB));
```

---

## 第 5 步：验证——正确性、SASS、复现

### 正确性

- 每个新 kernel 先跑 `compute-sanitizer --tool memcheck`；有 shared/atomic 竞争加 `racecheck`。
- 和 CPU 参考实现比对，报告最大绝对误差/相对误差。
- 边界：非整除 N、非方形矩阵、空输入、极大规模（OOM）。

### SASS/PTX

- `-Xptxas -v` 看寄存器、spill、smem。
- `cuobjdump -sass` 看 `LDG`/`STS`/`BAR.SYNC`/`LDS`/`FFMA` 是否如预期。
- 如果 C++ 改了一行而 SASS 没变，说明编译器优化掉了或没进热路径。

### 复现

把命令、参数、环境写进实验记录。别人（或三个月后的你）能重跑，才算证据。

---

## 第 6 步：记录——优化台账

每一版都填一行：

| 版本 | 改动 | 时间 | 指标 | occupancy | regs/smem | 瓶颈假设 | 结论/下一步 |
|---|---|---|---:|---|---|---|---|
| L1 naive | 每线程 1 输出 | 18.96 ms | 113.2 GFLOP/s | 100% | 32 / 0 | 全局重复读 | 加 shared tiling |
| L2 tiled | 32×32 tile，2×2/thread | 3.55 ms | 605.4 GFLOP/s | 100% | 40 / 8 KiB | 计算/带宽 | 加大 tile/寄存器分块 |
| L3 reg-block | 64×64 tile，4×4/thread | 2.22 ms | 970.0 GFLOP/s | 37.5% | 56 / 32 KiB | 计算/带宽 | 双缓冲 |
| L4 double-buffer | 预取下一 tile | guided | — | — | — | 延迟 | sm_61 无 cp.async |
| L5 Tensor Core | MMA | guided | — | — | — | 计算 | 需 sm_70+ |

\* 受并发/频率影响，范围见上一节；不要在论文或简历里引用单一绝对值。

这张台账比“我优化到了 970 GFLOP/s”有说服力得多，因为它展示了**每一版的假设、证据和边界**。

---

## 五级 matmul 叙事

### L1 — Naive：先证明它为什么慢

```cuda
__global__ void mm_naive(const float* A, const float* B, float* C, int N) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  float acc = 0;
  for (int k = 0; k < N; ++k) acc += A[row * N + k] * B[k * N + col];
  C[row * N + col] = acc;
}
```

本机 N=1024：18.96 ms，113.2 GFLOP/s，占 FP32 峰值 6.1%。

归因：每个输出元素读 A 的一行和 B 的一列，共 `2N` 次全局读；总全局读 `2N³`。算术强度约 0.25 FLOP/byte，远低于 ridge point，带宽受限。注意 warp 内的 B 访问其实是合并的，真正的问题是**每个 block 重复读整行/整列**——这一点要说清楚，否则会被追问“naive 不是也有 coalescing 吗”。

### L2 — Shared tiling：把全局流量降一个数量级

32×32 tile，16×16 线程，每线程 2×2 输出：

- 每个 block 读 A 的 32×32 + B 的 32×32 = 8 KiB。
- 计算 32³ 次 FMA。
- 全局读总量从 `2N³` 降到 `2N³/32`。
- 本机：3.55 ms，605.4 GFLOP/s，5.34×。

SASS 证据：`LDG` → `STS` → `BAR.SYNC` → `LDS` → `FFMA`。`__syncthreads()` 出现两次（搬完、算完），少一个就有 race。

边界：tile 增大受 shared/寄存器限制；tile 太大导致 occupancy 下降，可能变慢。tile 不是越大越好。

### L3 — Register blocking：把复用推进寄存器

64×64 block，16×16 线程，每线程 4×4 输出，K 方向一次搬 64：

```cuda
template <int TILE>
__global__ void mm_reg(const float* A, const float* B, float* C, int N) {
  constexpr int R = TILE / 16;          // TILE=64 -> R=4
  __shared__ float As[TILE][TILE];      // 64x64 = 16 KiB
  __shared__ float Bs[TILE][TILE];      // 64x64 = 16 KiB
  int tx = threadIdx.x, ty = threadIdx.y;
  int row0 = blockIdx.y * TILE, col0 = blockIdx.x * TILE;
  float acc[R][R] = {0};

  for (int t = 0; t < N / TILE; ++t) {
    for (int i = 0; i < TILE; i += 16)
      for (int j = 0; j < TILE; j += 16) {
        As[ty + i][tx + j] = A[(row0 + ty + i) * N + t * TILE + tx + j];
        Bs[ty + i][tx + j] = B[(t * TILE + ty + i) * N + col0 + tx + j];
      }
    __syncthreads();
    for (int k = 0; k < TILE; ++k) {
      float a[R], b[R];
      for (int i = 0; i < R; ++i) a[i] = As[ty + i * 16][k];
      for (int j = 0; j < R; ++j) b[j] = Bs[k][tx + j * 16];
      for (int i = 0; i < R; ++i)
        for (int j = 0; j < R; ++j) acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }
  for (int i = 0; i < R; ++i)
    for (int j = 0; j < R; ++j)
      C[(row0 + ty + i * 16) * N + col0 + tx + j * 16] = acc[i][j];
}
```

资源账单（本机 `-Xptxas -v`）：

```
56 registers, 32768 bytes smem, 0 spill
```

occupancy：

```
寄存器：65536 / (56 × 256) = 4.57 → 4 blocks
线程：  2048 / 256 = 8 blocks
shared：96 KiB / 32 KiB = 3 blocks
→ 上限 = 3 blocks = 768 threads = 37.5% occupancy
```

本机实测（N=1024，warmup 后交替 5 次取中位数）：

```
naive                 18.96 ms   113.2 GFLOP/s   1.00x
tiled TILE=32, 2x2     3.55 ms   605.4 GFLOP/s   5.34x
tiled TILE=64, 4x4     2.22 ms   970.0 GFLOP/s   8.58x
```

**归因**：TILE 从 32 增到 64，全局读从 0.25 GiB 降到 0.12 GiB；每线程 16 个独立累加器，ILP 高；每个 k 只读 4+4 个 shared 值，做 16 次 FMA，shared 读/FMA 比从 1:1 降到 1:2；每个 block 的计算量更大，同步与装载开销被摊薄。占用率从 100% 降到 37.5%，但 ILP 和更低的流量把它补了回来。这正是 Volkov & Demmel 的结论：occupancy 不是目标，“在飞请求数”才是。

边界：32 KiB shared 已经让每 SM 只能放 3 个 block；TILE=128 需要 128 KiB，`ptxas` 直接报 `uses too much shared data`（本机编译期错误）。寄存器 56 还有余量，但 per-thread tile 再大（如 8×8）会让累加器吃满寄存器并 spill。调 tile 时要同时看 regs、smem、occupancy 三个预算。

**测量噪声**：同一个 TILE=64 版本在 GPU 空闲时是 966–971 GFLOP/s；换一个 94 寄存器、K-tile=16 的 4×4 变体，空闲时 771 GFLOP/s，与后台 kernel 并发时掉到 327–370 GFLOP/s。代码没有变，变的是环境。所有 A/B 结论都应在同一进程内交替测量，并注明 GPU 是否被共享。

### L4 — Double buffering / async copy：把延迟藏起来

思路：在计算第 `t` 个 tile 时，预取第 `t+1` 个 tile 到另一块 shared buffer。这样 `__syncthreads()` 等待数据的时间被计算覆盖。

- **sm_61**：没有 `cp.async`，只能用寄存器预取（load 到寄存器，再 `STS`），或依赖编译器调度。
- **sm_80+**：`cp.async` 让 global→shared 异步执行，不占寄存器；**sm_90** 的 TMA 把多维拷贝也交给硬件。
- 这部分在本机标 **guided**：给代码骨架与 PTX 说明，不给实测数字。

### L5 — Tensor Core：换计算单元

Tensor Core 用 `mma.sync` 一次做一个小矩阵乘（如 16×8×8），吞吐远高于 FMA。代价：

- 需要特定数据类型（FP16/BF16/TF32/FP8/FP4）与 layout。
- 需要 `ldmatrix` 等专用加载指令。
- sm_61 没有 Tensor Core；本机不能跑。
- 即使有，tile/layout/数值都要重新设计。

**面试表达**：不要只说“用 Tensor Core 就快了”；要说“它把计算从 FMA 流水线转到矩阵单元，前提是 tile 形状与精度匹配；如果 kernel 是带宽受限，Tensor Core 不会救它”。

---

## 30 分钟面试叙事大纲

| 时间 | 内容 | 关键句 |
|---|---|---|
| 0–2 min | 问题与 roofline | “N=1024 GEMM，2.15 GFLOP，ridge point 16.6；naive 算术强度 0.25，带宽受限。” |
| 2–5 min | 基线与测量 | “naive 113.2 GFLOP/s；event 计时、warmup、中位数；GPU 共享会让绝对值波动。” |
| 5–13 min | 五级演进 | L1→L2→L3，每级一句归因 + 一个数字 + 一个边界。 |
| 13–18 min | SASS/PTX 证据 | “tiled 版本 SASS 里是 LDG→STS→BAR→LDS→FFMA；寄存器 32，smem 8 KiB，occupancy 100%。” |
| 18–23 min | 寄存器分块与取舍 | “56 regs，32 KiB smem，occupancy 37.5%，970 GFLOP/s；并发测量会让绝对值大幅波动，所以只看同进程 A/B。” |
| 23–27 min | 下一步与边界 | “sm_61 没有 cp.async/Tensor Core；L4/L5 需要 sm_80+，先做双缓冲评估。” |
| 27–30 min | 反问与总结 | “如果目标是 cuBLAS 的 X%，先确认基准版本、精度、tile 配置，再谈差距。” |

---

## 20 个高频追问与答法

1. **为什么 vector add 是带宽受限？** 算术强度 0.08 FLOP/byte，远低于 ridge point 16.6；时间 ≈ 3N×4 / 带宽。
2. **tiled matmul 为什么减少全局访存？** 每 block 读 2T²，总 block 数 (N/T)²，总读 2N³/T；naive 是 2N³。
3. **shared memory tiling 一定更快吗？** 不一定；tile 太大导致 occupancy/shared 压力，或数据本来就在 L2 时，收益会消失。
4. **bank conflict 怎么算？** 32 个 bank，地址按 4 字节交错；同一 warp 内不同线程访问同一 bank 的不同地址会串行。padding 改变列跨度。
5. **occupancy 50% 和 100% 一样快，为什么？** 延迟已被 ILP/TLP 盖住；本机 50% 时 32 warp/SM 足够，3.1% 才崩。
6. **没有 ncu 怎么证明带宽受限？** 算 roofline + 做只读/只写变体 + 看时间是否接近 bytes/带宽。
7. **warp divergence 的代价是什么？** 同一 warp 的不同路径串行执行，利用率下降；可用 warp 原语/重排减少。
8. **reduction 为什么 warp shuffle 快？** 省 shared 读写与 `__syncthreads`；本机 34.8 → 102.3 GB/s。
9. **scan 的 Hillis-Steele 与 Blelloch 怎么选？** 前者 step 少但 work 多（O(n log n)），后者 work 最优（O(n)）但同步/常数大；小 n 可能前者更快。
10. **histogram 的 atomic 争用怎么解？** shared privatization、每 warp/block 多副本、aggregation；用偏斜数据测。
11. **SpMV 为什么利用率低？** 行长不均导致 warp 内线程工作量差异；用 ELL/merge-based/负载均衡。
12. **BFS 的 frontier 为什么重要？** 只处理当前层，避免全图扫描；方向优化在稠密层切换 push/pull。
13. **寄存器分块为什么可能变慢？** 寄存器压力降低 occupancy，ILP 补不回来就变慢（L3 的 37.5% occupancy 例子；更极端的 94-reg 变体会掉到 25%）。
14. **cp.async/TMA 放松了什么约束？** 搬数据不占寄存器/不占线程，允许更深流水线；tile 可以更大。
15. **Tensor Core 的前提是什么？** 形状/精度/layout 匹配；带宽受限 kernel 不会因它变快。
16. **FlashAttention 为什么快？** IO-aware：把 attention 分块在 on-chip 完成，避免把 N×N 矩阵写回 HBM；online softmax 保持数值稳定。
17. **streams 为什么不一定加速？** 受 PCIe 带宽、依赖关系、拷贝引擎数量限制；本机 4 流只有 1.32×。
18. **CDP 什么时候用？** 动态不规则并行（图、递归）；代价是 launch 开销与调度限制，能用 grid-stride 就别用。
19. **并行结果为什么和串行不同？** 浮点不满足结合律；原子顺序不确定；用 double/补偿求和/确定性归约。
20. **怎么选 tile 大小？** 先算 shared/寄存器/occupancy 可行域，再在可行域内测量；不要盲搜整个空间。

---

## 优化 checklist（可打印）

```
[ ] 指标：时间 + 带宽/吞吐 + 峰值占比，三个都报
[ ] 流量账：读/写字节数写全，单位十进制
[ ] 上界：roofline + occupancy 预算，先算再改
[ ] 基线：正确性对拍 + sanitizer + 多次测量
[ ] 一次只改一个变量；A/B 交替；记录环境
[ ] 资源：regs/spill/smem/occupancy 四个数
[ ] 证据：PTX/SASS 关键指令与预期一致
[ ] 边界：非整除、非方形、空输入、OOM
[ ] 台账：版本/改动/数字/假设/结论/下一步
[ ] 复现：命令、参数、环境写清楚
```

---

## 踩雷集锦

1. **只报时间**：没有字节/FLOP 账，别人无法判断你离峰值多远。时间只适合同一问题、同一规模的 A/B。
2. **用峰值算加速比**：GPU FP32 峰值是 CPU 单线程的几百倍，但 vector add 只快约 20 倍，因为它是带宽受限。峰值比不是应用加速比。
3. **忽略测量环境**：同一份 mm4 代码在并发时 370、安静时 636 GFLOP/s；不写环境条件的数字没有意义。
4. **一次改多个变量**：tile + block + unroll 一起改，无法归因。一次只改一个。
5. **不看 SASS 就宣称优化生效**：C++ 改了一行，编译器可能根本没生成你想要的指令。
6. **把 occupancy 当越高越好**：50% 可能已经足够；寄存器分块用 37.5%（甚至 25%）occupancy + 高 ILP 也可能更快。
7. **在错误规模上优化**：小 N 受 launch 开销主导，大 N 受带宽/thermal 影响；优化前先确认甜点区。

---

## 进阶：把“性能故事”变成可复用的文档

一份好的性能报告包含：

1. **问题与基线**：输入规模、精度、参考实现、测量环境。
2. **模型**：roofline 位置、occupancy 预算、流量账。
3. **演进**：每一版的改动、数字、归因、边界。
4. **证据**：SASS/PTX 片段、sanitizer 结果、误差。
5. **限制**：哪些结论依赖硬件、哪些没测。
6. **下一步**：最值得做的三个实验，按预期收益排序。

这份文档比“优化后的代码”更有价值，因为它让别人能复现你的判断，而不只是复用你的结果。

---

## 动手练习

1. 用 `/tmp/pmpp-lab/ch28/mm4.cu` 在 GPU 空闲时测三次，记录时间、GFLOP/s、时钟；再在跑一个后台 kernel 时测三次，比较差异并解释。
2. 给 L1/L2/L3 各画一张 roofline 落点图（手算即可），标出离峰值/带宽线的距离。
3. 把 L3 的 `As[64][17]` 改成 `As[64][16]`，测 bank conflict 的影响；如果数字没变，检查 SASS 的 `LDS` 偏移。
4. 用本章的 20 个问题做一次自测，录音回答；标出答不上来的三个，回到对应章节。
5. 写一份 2 页的性能报告，对象是一个你写过的 kernel；必须包含“限制”和“下一步”。

---

## 本章重点整理

- 性能工程是闭环：指标 → 建模 → 假设 → 单变量实验 → 验证 → 记录。
- 每个数字都要带字节/FLOP 账、峰值占比、测量环境；只报时间不可比。
- 先算 roofline 与 occupancy 预算，再决定优化方向；不要盲目调参。
- 五级 matmul 的叙事：naive 带宽受限 → tiling 降全局流量 → 寄存器分块提 ILP → 双缓冲藏延迟 → Tensor Core 换计算单元。
- 每一级都有边界：tile 受 shared/occupancy 限制，寄存器分块受 spill/occupancy 限制，Tensor Core 受精度/layout 限制。
- 测量环境会显著改变绝对值；A/B 交替、中位数、记录环境，结论只看相对趋势。
- 面试表达的核心是归因链，不是“我调快了 5 倍”。

## 自我检核

- [ ] 能对 vector add、transpose、reduction、GEMM 各算出算术强度与受限类型。
- [ ] 能默写 tiled matmul 的全局流量 `2N³/T`，并解释 T 的边界。
- [ ] 能算一个 block 的 occupancy 上限（寄存器/线程/shared 三者取最小）。
- [ ] 能解释寄存器分块为什么可能变慢，以及什么时候值得做。
- [ ] 能背出五级 matmul 的每一级、数字、归因与边界。
- [ ] 能在 30 分钟内讲完这套叙事，并回答至少 10 个追问。
- [ ] 能写一份包含“限制”和“下一步”的性能报告。

## 延伸阅读

- **PMPP 4th ed., Chapter 6 “Performance considerations”**
  - 读什么：整章，尤其是 roofline、occupancy、coalescing、bank conflict 的小节。
  - 学到什么：本章方法论的原始框架；书中的例子与本章的本机数字互相印证。
  - 前提：读完 Ch 5–7。
- **[Volkov & Demmel, “Benchmarking GPUs to Tune Dense Linear Algebra”](https://mc.stanford.edu/cgi-bin/images/6/65/SC08_Volkov_GPU.pdf)** — SC'08
  - 读什么：第 3–5 节，关于低 occupancy + ILP 的实验。
  - 学到什么：L3 寄存器分块的理论依据；为什么 37.5% occupancy 仍可能跑满计算。
  - 前提：知道 occupancy、ILP、FMA 流水线。
- **[How to Write a Fast Matrix Multiply](https://siboehm.com/articles/22/CUDA-MMM)** — Simon Boehm
  - 读什么：从 naive 到接近 cuBLAS 的逐级演进与每级数字。
  - 学到什么：工业级 GEMM 的优化顺序；与本章五级叙事对照。
  - 前提：能读 CUDA 与基本 GEMM。
- **[Roofline: An Insightful Visual Performance Model](https://dl.acm.org/doi/10.1145/1498765.1498785)** — Williams, Waterman, Patterson, CACM 2009
  - 读什么：第 2–4 节，roofline 的构造与多核/GPU 例子。
  - 学到什么：本章第 2 步的严格版本；理解“算术强度”与“可达性能”的定义。
  - 前提：知道 FLOP/byte 换算。
- **[CUTLASS: Fast Linear Algebra in CUDA C++](https://github.com/NVIDIA/cutlass)**
  - 读什么：`include/cutlass/gemm` 的 tile/policy 层次，以及 README 的 performance 部分。
  - 学到什么：L2–L5 在工业代码里的组织方式；下一步深入 GEMM 的入口。
  - 前提：熟悉 C++ 模板与 GEMM。

> 课程到这里结束。回到 [README](./README.md) 看课程地图，或从 [Ch 0](./00-environment-measurement.md) 重新校准你的测量环境。

→ [回到课程地图](./README.md)
