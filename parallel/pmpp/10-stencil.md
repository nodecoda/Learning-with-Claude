# Ch 10 — Stencil：halo、数据复用与分块

> **目标**：把 5 点/9 点 stencil 写成 naive 与 shared-tiled 两个版本，算清 halo 开销、寄存器复用与 roofline 位置；理解为什么在本机上 5/9 点 naive 反而更快，而 25 点 shared 才开始赢。学完你能对一个邻域更新 kernel 说出：它复用多少、halo 多少、该不该 tiling。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM / 640 FP32 lane / 112.1 GB/s / 1.86 TFLOP/s FP32 / shared 96 KiB per SM / L2 1 MiB），CUDA 12.4.131。编译命令 `nvcc -O3 -arch=sm_61 -lineinfo`。文内数字为本机实测；GPU 频率会波动，复现时看趋势与量级。

---

## 为什么需要这个？

Stencil（模板计算）是科学计算里最常见的一类更新：网格上每个点的新值，由它和邻居的旧值按固定权重算出。热传导、流体、电磁场、Jacobi 迭代、图像模糊，都是这个形状。

它和 Ch 9 的卷积是近亲，但有两个区别：

- **卷积**通常一个输入图、一个输出图，mask 是“外部”权重；**stencil** 通常是迭代更新，同一套系数反复作用在网格上，输入输出可能是同一块物理区域的两个 buffer。
- **卷积**的 K 可以到 5、7、11；**stencil** 常见的 5 点/9 点半径只有 1，但会跑几千次迭代，单次 kernel 的绝对时间不长，整体却主导仿真。

这两个区别决定了优化重点不同。卷积章关心“mask 放哪里”；stencil 章关心“halo 多大、tile 多大、寄存器能复用几行、迭代之间能不能复用”。

PMPP 第 8 章用 stencil 讲三件事：邻域复用的账、shared memory 的 halo、以及“tiling 不是自动更快”。这一章把第三件事用本机数据讲透。实验文件：`/tmp/pmpp-lab/ch10/stencil.cu`（5/9/25 点、shared、多行复用）；诊断版 `stencil_diag.cu`（故意去掉屏障，并含对齐变体）。

```bash
nvcc -O3 -arch=sm_61 -lineinfo stencil.cu -o stencil
./stencil
```

---

## 先建立直觉：每个格子问它的邻居

5 点 stencil 只看上下左右：

```
        N
        │
  W ── C ── E
        │
        S

out[y][x] = c0·C + cN·N + cS·S + cW·W + cE·E
```

9 点 stencil 把四个角也纳入：

```
  NW ── N ── NE
   │    │    │
   W ── C ── E
   │    │    │
  SW ── S ── SE

out[y][x] = Σ_{dy=-1..1} Σ_{dx=-1..1} w[dy+1][dx+1] · in[y+dy][x+dx]
```

如果每个线程算一个输出，它要读 5 个或 9 个输入。相邻输出共享大部分邻居：`out[y][x]` 和 `out[y][x+1]` 都用到了 `in[y][x]` 与 `in[y][x+1]`。这就是复用。

```
一个 4×4 输出 tile（5 点）需要 6×6 的输入 tile：

  ┌──────────────────┐
  │ halo ──────────┐ │
  │ ┌────────────┐ │ │
  │ │ 4×4 输出    │ │ │
  │ └────────────┘ │ │
  │ ────────────── halo │
  └──────────────────┘
       (BX+2)(BY+2)
```

halo 是 tile 外圈多读的一行/一列。它是 tiling 的固定税：tile 越小，税越重；tile 越大，税越轻，但 shared 用量、寄存器压力和尾部浪费会增加。

stencil 通常是 out-of-place 更新：读 `in`、写 `out`，下一次迭代交换两个 buffer。如果原地更新（`in` 和 `out` 是同一块内存），一个线程写过的值会被另一个线程当成邻居读走，结果依赖执行顺序；这是 stencil 最经典的并发放错误。

---

## 定义与计算量

5 点：

```
out[y][x] = c0·in[y][x]
          + cN·in[y-1][x] + cS·in[y+1][x]
          + cW·in[y][x-1] + cE·in[y][x+1]
```

9 点：

```
out[y][x] = Σ_{dy=-1}^{1} Σ_{dx=-1}^{1} w[(dy+1)*3 + (dx+1)] · in[y+dy][x+dx]
```

边界统一零填充：越界的邻居按 0 处理，输出与输入同尺寸。

每个输出的账：

| stencil | 乘加 | FLOP（按 FMA 计） | 逻辑字节（读+写） | 算术强度 |
|---|---|---|---|---|
| 5 点 | 5 | 10 | 8 | 1.25 FLOP/B |
| 9 点 | 9 | 18 | 8 | 2.25 FLOP/B |
| 25 点（5×5） | 25 | 50 | 8 | 6.25 FLOP/B |

本机 ridge point 是 16.6 FLOP/byte。三种都在左侧，都是**带宽受限**；区别只在“复用能不能把逻辑读流量压到接近 8 字节/像素”。

注意：逻辑字节假设每个输入只从 DRAM 读一次。naive 版本实际每个输出发 5/9/25 次读请求，靠 L1/L2 接住重复；shared 版本显式把 tile 搬进 shared，但 halo 让输入流量变成 `(1+halo)` 倍。两种账要分开算。

---

## naive 版本：一个线程一个输出

5 点版本把 N/S/E/W 写成四个条件读：

```cuda
__global__ void stencil5Naive(const float* __restrict__ in, float* __restrict__ out,
                              int H, int W) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  float c = in[y * W + x];
  float n = y > 0 ? in[(y - 1) * W + x] : 0.f;
  float s = y + 1 < H ? in[(y + 1) * W + x] : 0.f;
  float w = x > 0 ? in[y * W + x - 1] : 0.f;
  float e = x + 1 < W ? in[y * W + x + 1] : 0.f;
  out[y * W + x] = c_w5[0] * c + c_w5[1] * n + c_w5[2] * s + c_w5[3] * w + c_w5[4] * e;
}
```

9 点版本用双重循环，边界用 `continue`：

```cuda
__global__ void stencil9Naive(const float* __restrict__ in, float* __restrict__ out,
                              int H, int W) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  float acc = 0.f;
#pragma unroll
  for (int dy = -1; dy <= 1; ++dy) {
    int yy = y + dy;
    if (yy < 0 || yy >= H) continue;
#pragma unroll
    for (int dx = -1; dx <= 1; ++dx) {
      int xx = x + dx;
      if (xx < 0 || xx >= W) continue;
      acc += in[yy * W + xx] * c_w9[(dy + 1) * 3 + (dx + 1)];
    }
  }
  out[y * W + x] = acc;
}
```

两个 kernel 都用 `__constant__` 存权重（`c_w5[5]`、`c_w9[9]`）。原因和 Ch 9 一样：每个 warp 在同一轮迭代读同一个权重，constant memory 广播；如果权重很小且只读，这是最便宜的存放方式。

正确性用非方形和小图验证（节选）：

```
stencil 37x53 5pt naive          maxdiff=2.980e-08 PASS
stencil 37x53 9pt naive          maxdiff=2.980e-08 PASS
stencil 1x1 5pt naive            maxdiff=0.000e+00 PASS
stencil 5x7 9pt naive            maxdiff=1.490e-08 PASS
```

正确性闸门与内存检查：

```bash
compute-sanitizer --tool memcheck ./stencil q
# ========= ERROR SUMMARY: 0 errors
```

边界线程会跳过部分 N/S/E/W 读，warp 内出现 divergence；对 2048² 的图，边缘占比不到 0.2%，对吞吐影响有限。小图（如 37×53）边缘占比高，时间不能直接和大图比。

---

## 底层机制：shared tiling、halo 与寄存器复用

一个 block 负责 `BX×BY` 个输出，它需要 `(BX+2)×(BY+2)` 个输入（5 点）或 `(BX+4)×(BY+4)`（25 点）。把这些输入搬进 shared，block 内所有输出从 shared 读。

```cuda
template <int BX, int BY>
__global__ void stencil5Shared(const float* __restrict__ in, float* __restrict__ out,
                               int H, int W) {
  __shared__ float tile[BY + 2][BX + 2];
  int bx = blockIdx.x * BX;
  int by = blockIdx.y * BY;

  for (int ly = threadIdx.y; ly < BY + 2; ly += BY) {
    for (int lx = threadIdx.x; lx < BX + 2; lx += BX) {
      int gy = by + ly - 1;
      int gx = bx + lx - 1;
      tile[ly][lx] = (gx >= 0 && gx < W && gy >= 0 && gy < H) ? in[gy * W + gx] : 0.f;
    }
  }
  __syncthreads();

  int x = bx + threadIdx.x;
  int y = by + threadIdx.y;
  if (x >= W || y >= H) return;
  int tx = threadIdx.x + 1;
  int ty = threadIdx.y + 1;
  out[y * W + x] = c_w5[0] * tile[ty][tx] + c_w5[1] * tile[ty - 1][tx] +
                   c_w5[2] * tile[ty + 1][tx] + c_w5[3] * tile[ty][tx - 1] +
                   c_w5[4] * tile[ty][tx + 1];
}
```

32×8 是 256 线程，32×16 是 512 线程。5 点 shared 32×8/32×16 用 29 个寄存器、1.4–2.4 KiB shared，两者在本机都能到 100% occupancy；25 点 shared 与 rows8 的 shared 用量更大（3.2/4.5 KiB），但本机 96 KiB/SM 仍足够，occupancy 也到 100%。naive 用 12–13 个寄存器，同样是 100%。下面看到的差异来自访存与屏障，不是 occupancy。

halo 的账可以直接算：

```
halo 倍数 = (BX+2R)(BY+2R) / (BX·BY)
```

| tile | stencil | shared 大小 | halo 倍数 |
|---|---|---|---|
| 32×8 | 5 点 | 34×10×4 = 1360 B | 1.328 |
| 32×16 | 5 点 | 34×18×4 = 2448 B | 1.195 |
| 32×8 | 9 点 | 34×10×4 = 1360 B | 1.328 |
| 32×8 | 25 点 | 36×12×4 = 1728 B | 1.688 |
| 64×8 | 25 点 | 68×12×4 = 3264 B | 1.594 |

halo 倍数乘在输入流量上：5 点 32×8 的输入流量是 `4×1.328=5.31` 字节/像素，加上输出 4 字节，共 9.31 字节/像素，比理想的 8 字节多 16%。看起来不多，但 shared 还有屏障、tile load 的地址计算和阶段化延迟。

### 寄存器复用：每线程算多行

让一个线程算同一列的 `ROWS` 个连续输出，它需要的 `ROWS+2` 行可以一次读进寄存器，每行只保留 3 个值（左、中、右）。这样 shared 读次数从 `5×ROWS` 降到 `3×(ROWS+2)`：

```cuda
template <int ROWS, int BX, int BY>
__global__ void stencil5SharedRows(const float* __restrict__ in, float* __restrict__ out,
                                   int H, int W) {
  __shared__ float tile[ROWS * BY + 2][BX + 2];
  int bx = blockIdx.x * BX;
  int by = blockIdx.y * (ROWS * BY);
  // load tile：ly < ROWS*BY+2，gx/gy 与 stencil5Shared 相同
  __syncthreads();

  int x = bx + threadIdx.x;
  if (x >= W) return;
  int ly0 = threadIdx.y * ROWS;
  float a[ROWS + 2][3];
#pragma unroll
  for (int r = 0; r < ROWS + 2; ++r) {
    a[r][0] = tile[ly0 + r][threadIdx.x];
    a[r][1] = tile[ly0 + r][threadIdx.x + 1];
    a[r][2] = tile[ly0 + r][threadIdx.x + 2];
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    int y = by + ly0 + r;
    if (y >= H) break;
    out[y * W + x] = c_w5[0] * a[r + 1][1] + c_w5[1] * a[r][1] + c_w5[2] * a[r + 2][1] +
                     c_w5[3] * a[r + 1][0] + c_w5[4] * a[r + 1][2];
  }
}
```

`ROWS=8` 时，每线程把 10×3=30 个 shared 值读进寄存器，算 8 个输出；平均 3.75 次 shared 读/输出，而不是 5 次。同时 8 个输出提供 ILP，FMA 之间没有依赖。代价是寄存器压力和底部边界：最后一行 tile 可能超出 `H`，要 `break`。

---

## 实测：5 点、9 点、25 点

测试 2048×2048，5 点与 9 点用归一化权重，25 点用 5×5 高斯核。`GB/s` 按逻辑字节 `8×H×W` 计；`GFLOP/s` 按每输出 5/9/25 次 FMA 计。完整输出：

```
== performance: 2048x2048 ==
stencil 2048x2048 5pt naive          maxdiff=5.960e-08 PASS  0.428 ms  78.5 GB/s  98.1 GFLOP/s
stencil 2048x2048 5pt shared 32x8    maxdiff=5.960e-08 PASS  0.811 ms  41.4 GB/s  51.7 GFLOP/s
stencil 2048x2048 5pt shared 32x16   maxdiff=5.960e-08 PASS  0.802 ms  41.8 GB/s  52.3 GFLOP/s
stencil 2048x2048 5pt rows8 32x4     maxdiff=5.960e-08 PASS  0.495 ms  67.8 GB/s  84.8 GFLOP/s
stencil 2048x2048 9pt naive          maxdiff=5.960e-08 PASS  0.671 ms  50.0 GB/s  112.6 GFLOP/s
stencil 2048x2048 9pt shared 32x8    maxdiff=5.960e-08 PASS  0.847 ms  39.6 GB/s  89.2 GFLOP/s
stencil 2048x2048 9pt shared 32x16   maxdiff=5.960e-08 PASS  0.840 ms  40.0 GB/s  89.9 GFLOP/s
stencil 2048x2048 25pt naive         maxdiff=8.941e-08 PASS  1.207 ms  27.8 GB/s  173.7 GFLOP/s
stencil 2048x2048 25pt shared 32x8   maxdiff=8.941e-08 PASS  0.972 ms  34.5 GB/s  215.6 GFLOP/s
stencil 2048x2048 25pt shared 64x8   maxdiff=8.941e-08 PASS  0.999 ms  33.6 GB/s  209.9 GFLOP/s
```

把相对关系抽出来：

| 版本 | 5 点 | 9 点 | 25 点 |
|---|---|---|---|
| naive | **0.428 ms** | **0.671 ms** | 1.207 ms |
| shared 32×8 | 0.811 ms | 0.847 ms | **0.972 ms** |
| shared 32×16 | 0.802 ms | 0.840 ms | — |
| shared + rows8 | 0.495 ms | — | — |

结果和“shared 一定更快”的直觉相反：

- **5 点 naive 比 shared 快 1.9×**（0.428 vs 0.811）。
- **9 点 naive 比 shared 快 1.26×**（0.671 vs 0.847）。
- **25 点 shared 比 naive 快 1.24×**（0.972 vs 1.207），crossover 出现在复用足够大、tile 计算足够多的时候。

### 为什么 5/9 点 naive 赢

naive 每个输出发 5 或 9 次全局读，但相邻输出的窗口高度重叠；一个 warp 读同一行的 32 个连续值，L1 能接住大部分重复请求。它没有屏障、没有 halo、没有 tile load 的阶段化，warp 可以独立地往前跑，延迟被其他 warp 盖住。

shared 版本把全局读降到每 block 一次，但多了：

- halo：32×8 的 tile 读 340 个输入而不是 256 个，多 33%；
- 屏障：每个 block 一次 `__syncthreads()`，所有 warp 等最慢的 load；
- 阶段化：load 和 compute 分成两段，load 的延迟不能和 compute 重叠；
- 地址计算：每个 tile 元素都要算 `gy/gx` 和边界。

这些成本在 3 行窗口上摊不薄。5 点 rows8 把 halo 降到 1.13、把 shared 读降到 3.75 次/输出，时间从 0.811 降到 0.495，追回大部分差距，但仍比 naive 慢约 16%。这说明瓶颈不只是“shared 读太多”，还包括 tile load 与屏障的结构性成本。

### 不是 128B 对齐的锅

一个自然的猜测是：halo 从 `bx-1` 开始读，跨了 128B 边界（常见的 L1 line 粒度），所以慢。我们写了“interior 对齐 + halo 单独 load”的变体（`stencil_diag.cu`），结果反而更慢：

```
5pt aligned 32x8   0.946 ms
5pt aligned 64x8   0.953 ms
9pt aligned 32x8   0.978 ms
9pt aligned 64x8   0.989 ms
```

对齐没有救回来，说明主因不是单个 load 的 sector 数，而是 tile load 的阶段化、屏障与额外指令。这个反例值得记住：**性能归因要用实验排除，不要看到一个可能的机制就当成结论**。

### 25 点：shared 终于赢了

25 点每个输出 25 次乘加，复用 25 倍；tile 里每个输入被 25 个输出使用，halo 的固定税被摊薄。shared 32×8 的 halo 是 1.688，输入流量 `4×1.688=6.75` 字节/像素，加输出 4 字节，共 10.75 字节/像素；比 naive 的 25 次请求便宜得多。时间 0.972 ms，赢 naive 约 24%。

64×8 的 halo 更低（1.594），但时间 0.999 ms，略慢于 32×8。原因和 Ch 9 的 32×16 类似：tile 变大后，每 block 的输出变多、屏障变少，但尾部浪费、shared 用量与寄存器压力也在变；halo 公式只解释一部分。

### roofline 位置

| stencil | FLOP/像素 | 字节/像素 | 算术强度 | 实测点 |
|---|---|---|---|---|
| 5 点 naive | 10 | 8 | 1.25 | 78.5 GB/s，98.1 GFLOP/s |
| 9 点 naive | 18 | 8 | 2.25 | 50.0 GB/s，112.6 GFLOP/s |
| 25 点 shared | 50 | 8（逻辑） | 6.25 | 34.5 GB/s，215.6 GFLOP/s |

三个点都在 ridge point 16.6 的左侧，都是带宽受限。5 点 naive 的 78.5 GB/s 是理论峰值的 70%，已经不错；9 点 naive 的逻辑带宽只有 50 GB/s，但它每字节做的乘加更多，所以 GFLOP/s 更高；25 点 shared 的逻辑带宽 34.5 GB/s 看起来低，是因为 halo 让它实际搬的字节比逻辑字节多，且每像素 25 次乘加。

用逻辑 GB/s 比较不同 stencil 会误导；要么统一用“实际 DRAM 字节/时间”，要么用 GFLOP/s 加 roofline 位置。

---

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用 |
|---|---|---|---|
| naive | 无屏障、无 halo；L1 接住小窗口 | 每输出 K 次 load 指令；大半径时 L1 压力大 | 5/9 点、单次 kernel、小半径 |
| shared 32×8 | 输入复用确定；实现直接 | halo 1.33（5/9 点）/1.69（25 点）；屏障；小半径倒亏 | 半径 ≥2、复用 ≥25 |
| shared 32×16 | halo 更低（1.195，5/9 点） | 每 block 线程多；尾部浪费 | 大图、半径 1，但收益有限 |
| shared + rows8 | 寄存器复用；ILP；halo 1.13 | 寄存器压力；底部边界 | 想压 shared 版本开销 |
| 25 点 shared | 复用 25×，摊薄 halo | 实现复杂；tile 选择敏感 | 大半径 stencil、迭代仿真 |

tile 尺寸的经验规则：

- 半径 R 越大，halo 越贵，tile 应该越大；
- 但 tile 越大，shared/寄存器压力越大，尾部浪费越多；
- 先算 halo 倍数，再测 2–3 个 tile，不要只按公式选。

---

## 踩雷集锦

1. **原地更新（in-place）没有同步**。如果 `in` 和 `out` 是同一块内存，一个线程写的新值会被另一个线程当旧邻居读走，结果依赖 warp 调度。必须双 buffer；如果坚持原地更新，需要把整个网格的依赖关系排成波前或时间分块，不能只靠 block 内同步。我们在 `stencil_diag.cu` 里故意移除 `__syncthreads()`，诊断版本在 2048² 上曾得到 `maxdiff=6.851e-01`（race 结果不稳定，数值会变），`compute-sanitizer --tool racecheck` 报告：

   ```
   ========= RACECHECK SUMMARY: 7 hazards displayed (6 errors, 1 warning)
   ```

   移除屏障后时间只从 0.811 降到 0.735 ms（约 9%），所以“去掉屏障”既不正确，也不是 shared 落后的主因。

2. **halo 少一行/一列**。5 点 tile 必须是 `(BY+2)×(BX+2)`，25 点必须是 `(BY+4)×(BX+4)`；少一圈不会崩溃，只在 block 边界产生一条细缝。用 37×53、5×7 这种非整 tile 的图能抓住。

3. **把 `__syncthreads()` 放在可能提前 return 的分支后面**。shared 版本必须先 load、再同步、再判断输出边界。如果边界线程在屏障前 `return`，其余线程永远等不到屏障，kernel 挂起。本课的写法是 `load → __syncthreads() → if (x>=W||y>=H) return`。

4. **以为 shared 一定比 naive 快**。本机 5 点 naive 0.428 ms，shared 0.811 ms；naive 快 1.9×。tiling 的收益要超过 halo + 屏障 + 阶段化成本，5/9 点在本机没有超过。

5. **只算 interior 字节，忽略 halo**。32×8、5 点的 halo 是 1.328；如果按 8 字节/像素算实际流量，会低估 33% 的输入。25 点 32×8 的 halo 是 1.688，低估更多。

6. **grid 的 y 维按 `H/BY` 算，但每线程算 ROWS 行**。`stencil5SharedRows` 的 block 覆盖 `ROWS*BY` 行，grid 必须是 `ceil(H/(ROWS*BY))`；写成 `ceil(H/BY)` 会重复计算或越界。

7. **把 shared 版本的慢归因于 bank conflict**。5 点 compute 阶段，一个 warp 读同一行的连续 `x`，地址是 `row*SX+tx`，`tx` 连续，32 个 bank 各一次，没有冲突。慢在 halo、屏障和阶段化，不在 bank。

---

## 进阶：再往深一层

### 时间分块（temporal blocking）

单次 stencil 的复用只有 5/9/25 倍；如果连续跑很多次迭代，同一块 tile 在时间维度上也能复用。时间分块（time skewing）让一个 block 连续算多个时间步，把中间结果留在 shared/寄存器，减少每步的 DRAM 读写。代价是块间同步和波前（wavefront）调度，实现复杂度高。

```
空间 tile：一次迭代内复用邻居
时间 tile：多次迭代内复用同一块网格
```

对 5 点、几千次迭代的仿真，时间分块的收益可能远大于单次 kernel 的 tiling。这是生产 stencil 框架（如 Halide、Devito）的核心优化之一。

### 3D stencil

3D 7 点 stencil 的复用是 7 倍，但 halo 变成 3D 外壳，`(BX+2)(BY+2)(BZ+2)/(BX·BY·BZ)`；tile 越小，halo 越贵。3D 的 shared 用量增长快，通常要配合寄存器分块和 z 方向的时间分块。可以先把 2D 的账算熟，再扩展到 3D。

### 向量化与只读路径

`float4` load 对 interior 有效，边界退回标量；`__ldg` 在 Pascal 上与普通 load 差别很小（Ch 9 实测）。如果 stencil 的系数固定，放进 constant memory 或直接编译成立即数都可以；系数多、按材料变化时，constant 的广播条件就不再成立。

---

## 动手练习

1. 跑 `stencil.cu`，把 5 点的 tile 从 32×8 改成 16×16、64×8，算 halo 倍数，和实测时间对照；找出本机的最优 tile。
2. 实现 25 点 naive 与 shared，复现 0.972 vs 1.207 的 crossover；再把半径加到 3（7×7，49 点），看 shared 的领先是否扩大。
3. 故意删掉 `__syncthreads()`，跑 `compute-sanitizer --tool racecheck`，记录 hazard 数与 `maxdiff`；再把屏障加回去，确认归零。
4. 实现 `stencil5SharedRows<4>` 与 `<8>`，比较寄存器数（`-Xptxas -v`）和时间；解释为什么 rows8 没有赢 naive。
5. 把 5 点 stencil 改成 3D 7 点（例如 128³），算 3D halo 倍数；如果显存不够，降到 96³，并说明规模对结论的影响。

---

## 本章重点整理

- Stencil 是规则邻域更新，5/9/25 点的复用分别是 5/9/25 倍；三种在本机都是带宽受限。
- halo 倍数 `(BX+2R)(BY+2R)/(BX·BY)` 是 tiling 的固定税；tile 越小税越重。
- 5/9 点 naive 在本机更快：L1 接住小窗口，naive 没有屏障、halo 和阶段化成本。
- 25 点 shared 反超：复用 25 倍，halo 被摊薄；crossover 由“复用 × 每 tile 计算量”决定。
- 寄存器复用（rows8）能把 shared 从 0.811 压到 0.495，但仍慢于 naive 0.428。
- 缺 `__syncthreads()` 会 race；racecheck 报 7 hazards，`maxdiff≈0.685`；屏障只占约 9%，不是 shared 落后的主因。
- 逻辑 GB/s 不能跨 stencil 比较；用实际 DRAM 字节或 roofline 位置。

## 自我检核

- [ ] 能画出 5 点与 9 点的邻域，并写出零填充下的边界公式。
- [ ] 能算 32×8、5 点与 25 点的 halo 倍数，并说明它如何影响输入流量。
- [ ] 能解释为什么 5/9 点 naive 赢，而 25 点 shared 赢；crossover 由什么决定。
- [ ] 能说出 `stencil5SharedRows` 的寄存器复用账：30 次 shared 读 / 8 个输出，对比 5 次/输出。
- [ ] 能解释缺屏障的 shared 版本为什么会 race，racecheck 会报什么。
- [ ] 能判断一个 stencil 该不该 tiling，并给出至少两个要测的 tile 尺寸。
- [ ] 能说清逻辑 GB/s、实际 DRAM 字节、GFLOP/s 在三张账里的区别。

## 延伸阅读

- **PMPP 4th ed., Chapter 8 “Stencil”**
  - 读什么：8.1–8.4 节，5/9 点 stencil 的 shared tiling、halo 计算、寄存器复用。
  - 学到什么：本章的原始框架；本课用 GTX 1050 的实测补上了“naive 反超”的反例与 25 点 crossover。
  - 前提：读完本课 Ch 6 的 tiling 与 Ch 9 的卷积。
- **CUDA C++ Programming Guide, “Shared Memory” 与 “Execution Configuration”**
  - 读什么：shared memory 的声明、bank 宽度、`__syncthreads()` 的语义；block/grid 配置的限制。
  - 学到什么：halo tile 的边界条件与屏障语义；写 shared stencil 时的官方约束。
  - 前提：能写基本 CUDA kernel。
- **[Stencil Computation Optimization and Auto-tuning on State-of-the-Art Multicore Architectures](https://doi.org/10.1109/SC.2008.5222004)** — Datta et al., SC 2008
  - 读什么：第 3–5 节，空间/时间分块、auto-tuning 的搜索空间。
  - 学到什么：tile 尺寸、halo、时间分块如何共同影响性能；为什么“最优 tile”要测。
  - 前提：理解本章的 halo 与 shared tiling。
- **[Using Time Skewing to Eliminate Idle Time due to Memory Bandwidth and Network Limitations](https://doi.org/10.1109/IPDPS.2000.845979)** — Wonnacott, IPDPS 2000
  - 读什么：时间分块（time skewing）的核心思想与波前调度。
  - 学到什么：多次迭代之间如何复用数据；为 3D/长时间仿真的优化打基础。
  - 前提：读完本章的“进阶”节。

> Stencil 把“邻域复用”讲到了底：复用倍数、halo、屏障、寄存器，四个变量一起决定该不该 tiling。下一章换一个完全不同的瓶颈——直方图的原子操作与争用。你会看到，减少冲突比减少访存更难。

→ [Ch 11 并行直方图：原子操作、争用与 privatization](./11-parallel-histogram.md)
