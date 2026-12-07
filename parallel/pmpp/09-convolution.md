# Ch 9 — 卷积：constant memory、cache 与边界

> **目标**：从 1D 滑动窗口推出 2D 卷积，写出 naive、constant-memory、shared-tiling 三个版本，并用本机实测解释它们各自什么时候快、为什么快。学完你能回答：constant memory 的 broadcast 到底省了什么、shared tiling 的 halo 什么时候值得、为什么 3×3 和 5×5 的最优版本不是同一个。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM / 640 FP32 lane / 112.1 GB/s / 1.86 TFLOP/s FP32 / shared 96 KiB per SM / L2 1 MiB），CUDA 12.4.131。编译命令 `nvcc -O3 -arch=sm_61 -lineinfo`。文内数字为本机实测；GPU 频率会波动，复现时看趋势。

---

## 为什么需要这个？

卷积是图像处理、信号处理和深度学习共同的基本算子。它的形状极其简单：一个小的权重窗口（mask / filter）在输入上滑动，每个输出是窗口内输入与权重的加权和。但它的性能不简单，因为它同时具备两个特征：

- **计算量不大**：每个输出只有 `K×K` 次乘加，K 通常是 3、5、7。
- **复用潜力很大**：相邻输出共享大部分输入；一个输入会被 `K×K` 个输出用到。

这两个特征决定了卷积是典型的**带宽受限**算子。PMPP 第 7 章把它放在模式篇的第一章，不是为了教“怎么写一个卷积”，而是为了教“怎么把一个有复用潜力的访问模式映射到 GPU 的存储层次”：寄存器、constant memory、L1/L2、shared memory。

这一章把三种映射放在同一张图上比较：

```
naive      每个输出直接读 K×K 个全局输入 + K×K 个全局权重
constant   权重放进 constant memory，利用 warp 内广播
shared     每个 block 把输入 tile（含 halo）搬进 shared，block 内复用
```

三种版本都能算出正确结果，差别只在“谁承担了复用”。实验文件：`/tmp/pmpp-lab/ch09/conv.cu`（三个卷积版本）与 `/tmp/pmpp-lab/ch09/broadcast.cu`（constant 广播微基准）。

```bash
nvcc -O3 -arch=sm_61 -lineinfo conv.cu -o conv
./conv
```

---

## 先建立直觉：一盏灯扫过一张图

想象一张 5×5 的灰度图，你拿一个 3×3 的半透明模板从左上角开始，每次向右移动一格。模板盖住的 9 个像素按权重相加，写成一个输出像素；走完一行，下移一格。

```
输入 5×5                          3×3 mask              输出 5×5（零填充）
a00 a01 a02 a03 a04               w0 w1 w2              b00 b01 b02 b03 b04
a10 a11 a12 a13 a14               w3 w4 w5      ──►     b10 b11 b12 b13 b14
a20 a21 a22 a23 a24               w6 w7 w8              b20 b21 b22 b23 b24
a30 a31 a32 a33 a34                                     b30 b31 b32 b33 b34
a40 a41 a42 a43 a44                                     b40 b41 b42 b43 b44

b11 = a00*w0 + a01*w1 + a02*w2
    + a10*w3 + a11*w4 + a12*w5
    + a20*w6 + a21*w7 + a22*w8
```

这就是二维互相关（cross-correlation）。深度学习框架里叫它“卷积”（convolution），但实现通常不翻转 mask；数学上的卷积会把 mask 旋转 180°。本课采用框架约定：**不翻转**，下面所有公式与代码一致。

一维版本更容易看清边界。设 `x=[1,2,3,4,5]`，`w=[1,2,1]/4`，零填充，输出同样 5 个点：

```
y[2] = (x[1]*1 + x[2]*2 + x[3]*1) / 4
     = (2 + 6 + 4) / 4
     = 3.0
```

`y[0]` 只有右边有输入，左边补零：

```
y[0] = (0*1 + x[0]*2 + x[1]*1) / 4 = (0 + 2 + 2) / 4 = 1.0
```

边界处理不是“附加功能”，它决定了输出的形状和每个 block 的 halo。写 kernel 之前先把这两件事定下来：**输出是否与输入同尺寸**、**边界补零还是截断**。本课统一用零填充、同尺寸输出。

---

## 卷积的定义与计算量

二维卷积（互相关）的定义：

```
out[y][x] = Σ_{dy=-R}^{R} Σ_{dx=-R}^{R} in[y+dy][x+dx] * mask[dy+R][dx+R]
```

其中 `K = 2R+1`。如果 `y+dy` 或 `x+dx` 越界，该项按 0 处理。

每个输出像素：

- `K²` 次乘加，按 FMA 计 `2K²` FLOP；
- naive 版本读 `K²` 个输入值（不考虑 cache）；
- 写 1 个输出值。

以 1024×1024、3×3 为例：

```
输出像素数 = 1,048,576
FLOP       = 2 × 9 × 1,048,576 ≈ 18.9 MFLOP
逻辑字节   = (读 1 次输入 + 写 1 次输出) × 4 B = 8.4 MB
算术强度   = 18.9e6 / 8.4e6 ≈ 2.25 FLOP/byte
```

本机 ridge point 是 `1.86e12 / 112.1e9 ≈ 16.6 FLOP/byte`。2.25 远低于 16.6，所以卷积在 roofline 上落在左侧：**带宽受限**。优化的方向不是“多算”，而是“少搬”——让每个输入值在被换出 cache 之前被尽可能多的输出复用。

5×5 的算术强度升到约 6.25 FLOP/byte，仍然在左侧，但复用距离变大，tiling 的收益开始明显。

---

## naive 版本：一个线程一个输出

最直接的映射：每个线程算一个输出像素，沿 `dy, dx` 双重循环读全局内存。

```cuda
template <int R>
__global__ void convNaive(const float* __restrict__ in, float* __restrict__ out,
                          int H, int W, const float* __restrict__ mask) {
  constexpr int K = 2 * R + 1;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  float acc = 0.f;
  for (int dy = -R; dy <= R; ++dy) {
    int yy = y + dy;
    if (yy < 0 || yy >= H) continue;
    for (int dx = -R; dx <= R; ++dx) {
      int xx = x + dx;
      if (xx < 0 || xx >= W) continue;
      acc += in[yy * W + xx] * mask[(dy + R) * K + (dx + R)];
    }
  }
  out[y * W + x] = acc;
}
```

这个 kernel 有三个成本：

1. **每个输出读 K² 个输入**。相邻线程读的窗口高度重叠，但 naive 版本不显式利用；它依赖 L1/L2 把重复请求接住。
2. **每个输出读 K² 个 mask**。mask 很小，但每次读都是一条全局 load 指令。
3. **边界分支**。图像边缘的线程会跳过部分迭代，warp 内出现 divergence；对 1024² 的图，边缘只占约 0.4%，影响有限，但小图或大 K 时不能忽略。

正确性用非方形和小图验证（节选）：

```
conv 37x53 R=2 naive        maxdiff=2.980e-08 PASS
conv 1x1 R=1 naive          maxdiff=0.000e+00 PASS
conv 5x7 R=2 naive          maxdiff=1.490e-08 PASS
```

正确性闸门与内存检查：

```bash
compute-sanitizer --tool memcheck ./conv q
# ========= ERROR SUMMARY: 0 errors
```

`maxdiff` 来自 CPU 用 `double` 累加、GPU 用 `float` 累加的顺序差异；对 5×5、值域 [-0.5, 0.5] 的输入，`3e-8` 是正常的。

---

## 底层机制：constant memory 的 broadcast

mask 有两个特点：很小（3×3 或 5×5）、所有线程在同一轮迭代读同一个元素。这正好适合 constant memory。

constant memory 是全局可见的只读空间，大小 64 KiB；每个 SM 有一块 constant cache。它的关键行为不是“缓存”，而是**广播**：

```
一个 warp 的 32 个 lane 同时读 c_mask[4]
        │
        ▼
constant cache 只取一个 4 字节，广播给 32 个 lane
        │
        ▼
1 次请求，而不是 32 次
```

前提是 32 个 lane 读**同一个地址**。如果每个 lane 读不同地址，constant cache 会按唯一地址串行化：一个 warp 最多拆成 32 次请求。这个行为可以用一个微基准直接测出来：

```cuda
__constant__ float c_tab[32];

template <int MODE>
__global__ void reads(const float* __restrict__ g, float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float s = 0.f;
#pragma unroll
  for (int t = 0; t < 32; ++t) {
    int idx = (MODE == 0) ? t : ((threadIdx.x + t) & 31);
    s += (MODE == 2) ? g[idx] : c_tab[idx];
  }
  out[i] = s;
}
```

`MODE=0` 是 warp-uniform 的 constant 读；`MODE=1` 是每个 lane 读不同下标；`MODE=2` 是同样的发散下标，但读全局数组。1M 个线程、每个 32 次读，实测：

```
uniform constant     maxdiff=0.00e+00  0.051 ms  655.4 Gload/s
divergent constant   maxdiff=0.00e+00  6.190 ms  5.4 Gload/s
divergent global     maxdiff=0.00e+00  0.254 ms  132.1 Gload/s
```

发散 constant 比 uniform constant 慢 **约 122×**，甚至比“发散但合并”的全局读慢 **约 24×**。原因就是串行化：uniform 每轮 1 次请求，发散每轮最多 32 次。

这条实验给出 constant memory 的适用条件：

- 数据小，能放进 64 KiB；
- 只读，kernel 不写；
- 每个 warp 在同一时刻读同一个地址（或至少地址数量很少）；
- 不适合“每个线程有自己的权重表”“按 pixel 索引 mask”这类访问。

卷积的 mask 正好满足：`mask[(dy+R)*K+(dx+R)]` 只依赖循环变量，不依赖 `threadIdx`。边界线程会跳过部分迭代，但在仍然执行的那些迭代里，warp 内地址一致，广播成立。

把 mask 放进 constant memory 后，kernel 里只改 mask 的访问方式（签名也去掉 mask 参数）：

```cuda
__constant__ float c_mask[25];   // 最大 5×5；7×7 需要 49

template <int R>
__global__ void convConst(const float* __restrict__ in, float* __restrict__ out,
                          int H, int W) {
  constexpr int K = 2 * R + 1;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  float acc = 0.f;
  for (int dy = -R; dy <= R; ++dy) {
    int yy = y + dy;
    if (yy < 0 || yy >= H) continue;
    for (int dx = -R; dx <= R; ++dx) {
      int xx = x + dx;
      if (xx < 0 || xx >= W) continue;
      acc += in[yy * W + xx] * c_mask[(dy + R) * K + (dx + R)];
    }
  }
  out[y * W + x] = acc;
}
```

主机端用 `cudaMemcpyToSymbol` 拷贝：

```cuda
cudaMemcpyToSymbol(c_mask, h_mask.data(), K * K * sizeof(float));
```

第三个参数是**字节数**，不是元素数。这个参数写错是常见 bug：我们第一次跑广播实验时写成了 `sizeof(h_tab)`，而 `h_tab` 是 `std::vector<float>`，`sizeof` 只有 24 字节，结果只拷贝了前 6 个权重，`maxdiff` 变成 18.8；改成 `32 * sizeof(float)` 后归零。

---

## shared memory tiling：把 halo 一起搬进来

constant memory 解决了 mask 的读，但输入的 `K²` 次读还在。shared tiling 的思路：一个 block 负责 `BX×BY` 个输出，它需要 `(BX+2R)×(BY+2R)` 个输入；把这整块（含 halo）搬进 shared，block 内所有输出从 shared 读。

```
block 的输出区域            它需要的输入 tile（含 halo）
┌──────────────┐           ┌──────────────────┐
│              │           │  halo 一圈        │
│   BX × BY    │  ──────►  │  ┌────────────┐  │
│   输出       │           │  │ BX × BY    │  │
│              │           │  └────────────┘  │
└──────────────┘           └──────────────────┘
                              (BX+2R)(BY+2R)
```

```cuda
template <int R, int BX, int BY>
__global__ void convShared(const float* __restrict__ in, float* __restrict__ out,
                           int H, int W) {
  constexpr int K = 2 * R + 1;
  constexpr int SX = BX + 2 * R;
  constexpr int SY = BY + 2 * R;
  __shared__ float tile[SY][SX];
  int bx = blockIdx.x * BX;
  int by = blockIdx.y * BY;

  for (int ly = threadIdx.y; ly < SY; ly += BY) {
    for (int lx = threadIdx.x; lx < SX; lx += BX) {
      int gy = by + ly - R;
      int gx = bx + lx - R;
      tile[ly][lx] = (gx >= 0 && gx < W && gy >= 0 && gy < H) ? in[gy * W + gx] : 0.f;
    }
  }
  __syncthreads();

  int x = bx + threadIdx.x;
  int y = by + threadIdx.y;
  if (x >= W || y >= H) return;
  float acc = 0.f;
  for (int dy = -R; dy <= R; ++dy)
    for (int dx = -R; dx <= R; ++dx)
      acc += tile[threadIdx.y + dy + R][threadIdx.x + dx + R] * c_mask[(dy + R) * K + (dx + R)];
  out[y * W + x] = acc;
}
```

32×8 是 256 线程（8 warp），32×16 是 512 线程（16 warp）。两个版本都用 29 个寄存器、不超过 2.6 KiB shared，本机都能到 100% occupancy；所以下面的差异不是 occupancy 造成的。

tile 的 halo 开销是：

```
halo 倍数 = (BX+2R)(BY+2R) / (BX·BY)
```

| tile | R | shared 大小 | halo 倍数 |
|---|---|---|---|
| 32×8 | 1 | 34×10×4 = 1360 B | 1.328 |
| 32×16 | 1 | 34×18×4 = 2448 B | 1.195 |
| 32×8 | 2 | 36×12×4 = 1728 B | 1.688 |
| 32×16 | 2 | 36×18×4 = 2592 B | 1.266 |

shared 的 bank 行为同样要看 stride。`tile[SY][SX]` 的行 stride 是 `SX`。本课的线程布局是 `blockDim.x=32`，一个 warp 的 32 个 lane 读同一行的连续 `x`，地址是 `row*SX + tx`，bank 是 `(row*SX + tx) % 32`；`tx` 连续，所以 32 个 bank 各一次，没有冲突，和 `SX` 是不是 32 的倍数无关。会出问题的是“一个 warp 读同一列”的访问；卷积的 compute 阶段不是这种模式，但转置和矩阵乘法的 shared 布局要小心。

---

## 实测：3×3 与 5×5

测试图 1024×1024，mask 用归一化的 3×3 平滑核与 5×5 高斯核，每个版本与 CPU `double` 参考比较。`GB/s` 按**逻辑字节** `8×H×W` 计（读输入一次 + 写输出一次），不包含 mask、halo 与重复请求；`GFLOP/s` 按 `2K²×H×W` 计。完整输出：

```
== performance: 1024x1024 ==
conv 1024x1024 R=1 naive        maxdiff=5.960e-08 PASS  0.228 ms  36.7 GB/s  82.7 GFLOP/s
conv 1024x1024 R=1 naive+ldg    maxdiff=5.960e-08 PASS  0.228 ms  36.8 GB/s  82.9 GFLOP/s
conv 1024x1024 R=1 constant     maxdiff=5.960e-08 PASS  0.168 ms  50.0 GB/s  112.6 GFLOP/s
conv 1024x1024 R=1 shared 32x8  maxdiff=5.960e-08 PASS  0.211 ms  39.8 GB/s  89.5 GFLOP/s
conv 1024x1024 R=1 shared 32x16 maxdiff=5.960e-08 PASS  0.211 ms  39.8 GB/s  89.5 GFLOP/s
conv 1024x1024 R=2 naive        maxdiff=5.960e-08 PASS  0.485 ms  17.3 GB/s  108.0 GFLOP/s
conv 1024x1024 R=2 naive+ldg    maxdiff=5.960e-08 PASS  0.483 ms  17.4 GB/s  108.5 GFLOP/s
conv 1024x1024 R=2 constant     maxdiff=5.960e-08 PASS  0.306 ms  27.4 GB/s  171.2 GFLOP/s
conv 1024x1024 R=2 shared 32x8  maxdiff=5.960e-08 PASS  0.249 ms  33.7 GB/s  210.7 GFLOP/s
conv 1024x1024 R=2 shared 32x16 maxdiff=5.960e-08 PASS  0.258 ms  32.6 GB/s  203.6 GFLOP/s
```

把相对关系抽出来：

| 版本 | 3×3 | 5×5 | 相对 naive |
|---|---|---|---|
| naive | 0.228 ms | 0.485 ms | 1.00× |
| naive + `__ldg` | 0.228 ms | 0.483 ms | 1.00× |
| constant | **0.168 ms** | 0.306 ms | 3×3: 1.36×；5×5: 1.59× |
| shared 32×8 | 0.211 ms | **0.249 ms** | 3×3: 1.08×；5×5: 1.95× |
| shared 32×16 | 0.211 ms | 0.258 ms | 3×3: 1.08×；5×5: 1.88× |

两个反直觉的地方，正好是这一章最值得带走的内容。

### 3×3：constant 最快，shared 没有赢

3×3 的复用只有 9 倍，而且一个 warp 的邻域只有 3 行 × 34 列；重复请求很容易落在 L1，理想情况下每个输入只从 DRAM 读一次。shared 版本虽然把全局读降到每 block 一次，但多了三笔成本：

- halo：32×8 tile 要读 340 个输入，而不是 256 个，多 33%；
- `__syncthreads()`：每个 block 一次屏障，block 越小，屏障越多；
- tile load 的地址计算与边界判断。

constant 版本没有这些成本，只把 9 次 mask 读从“全局 load”换成“广播”，所以它赢了。

`__ldg` 与 naive 几乎一样。一个合理解释是 Pascal 上普通全局读已经走了只读 cache 路径；也可能是编译器把两者编成了相同的 load 指令。没有 ncu，不能进一步区分。能确定的是：`__ldg` 不是万能加速键。

### 5×5：shared 反超

5×5 的复用升到 25 倍，窗口跨 5 行；L1 要接住的邻域从 3 行变成 5 行，压力更大。shared 把每个输入在一个 block 内复用 25 次，halo 摊到 25 次乘加上，成本被摊薄。constant 仍然解决了 mask，但输入的 25 次全局读还在，所以 shared 以 0.249 ms 对 0.306 ms 赢约 23%。

这也解释了为什么 tile 不是越大越好：32×16 的 halo 更小（1.266 vs 1.688），但 5×5 时它比 32×8 略慢（0.258 vs 0.249）。tile 变大后，每 block 的输出变多，屏障变少，但 shared 用量、寄存器压力和尾部浪费也在变；最优点要测，不能只按 halo 公式选。

### 逻辑 GB/s 不是 DRAM 带宽

5×5 naive 的 17.3 GB/s 看起来“只用了 15% 带宽”，但这个数字是按逻辑字节算的。naive 每个输出发 25 次读请求，重复请求由 L1/L2 接住，理想情况下 DRAM 流量仍然接近 8 字节/像素；用 17.3 GB/s 去指责“带宽没用满”会得出错误结论。报告带宽时要写清楚：**逻辑字节、请求字节、DRAM 字节**是哪一种。

---

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用 |
|---|---|---|---|
| naive | 代码最短；L1 自动接住小窗口复用 | 每个输出 K² 条 load 指令；大 K 时 L1 压力大 | 教学、K≤3、快速原型 |
| naive + `__ldg` | 显式只读路径；语义清晰 | Pascal 上收益接近 0；不减少请求数 | 需要跨架构可读性的代码 |
| constant mask | warp 内广播；去掉 mask 的全局 load | 只适合小、只读、uniform 的权重；发散即串行化 | 卷积/滤波的 mask、系数表 |
| shared tiling | block 内复用输入；halo 可计算 | 屏障、halo、额外地址计算；小 K 时可能倒亏 | K≥5、复用距离大、L1 不够用时 |
| 多输出/线程 | 寄存器复用输入与 mask；提高 ILP | 寄存器压力；边界处理更复杂 | 生产 kernel 的下一步 |

---

## 踩雷集锦

1. **把“卷积”当成数学卷积**。深度学习框架的 `conv2d` 通常算的是互相关，不翻转 mask；如果你按数学定义翻转，再和框架结果比，会得到镜像的结果。先确认约定，再写代码。

2. **constant memory 里放 per-thread 索引的数据**。广播只在 warp 内地址一致时成立。我们的微基准里，发散 constant 比 uniform 慢 122×，比发散 global 慢 24×。mask 适合 constant，因为索引只依赖 `dy, dx`；如果索引依赖 `threadIdx` 或 pixel 坐标，换成 global/shared。

3. **`cudaMemcpyToSymbol` 的字节数写错**。第三个参数是字节数，不是元素数；把 `std::vector` 的 `sizeof` 传进去，只会拷贝 vector 对象本身。我们第一次跑广播实验时 `maxdiff=18.8`，改成 `32 * sizeof(float)` 才归零。

4. **halo 少一圈**。shared tile 的尺寸必须是 `BX+2R`、`BY+2R`，load 的起点是 `bx-R`、`by-R`；少一圈不会崩溃，只会在 block 边界产生一条细缝。用 37×53 这种非方形、非整 tile 的图，细缝会立刻暴露。

5. **在 `__syncthreads()` 之前 `return`**。shared 版本的边界线程必须在屏障之后才能退出；如果把 `if (x>=W||y>=H) return;` 放在 load 与 `__syncthreads()` 之间，部分线程提前退出，屏障永远等不到，kernel 挂起。本课的写法是先 load、再同步、再判断输出边界。

6. **用逻辑 GB/s 宣称 DRAM 利用率**。5×5 naive 的逻辑带宽只有 17.3 GB/s，但它每像素发 25 次读请求；逻辑带宽低不代表 DRAM 没被用满，也不代表还有 6 倍优化空间。把请求字节和 DRAM 字节分开算。

7. **mask 数组开小了**。`c_mask[25]` 只够 5×5；如果模板参数 R 改成 3（7×7），需要 49 个 float。数组越界在 constant memory 上不会报错，只会读到相邻常量或零，结果静默错误。

---

## 进阶：再往深一层

### 多输出 per thread

naive 的每个输出独立读窗口；如果让一个线程算同一行的 2 个或 4 个相邻输出，窗口重叠部分可以留在寄存器里。以 3×3、每线程 4 个输出为例：

```
线程负责 x0..x0+3
需要读 x0-1 .. x0+4 共 6 个值（每行），而不是 4×3=12 个
三行共 18 次读，替代 naive 的 36 次
```

配合 `float4` 写，能把写也合并成 16 字节。代价是边界处理：每行末尾的线程要单独处理不足 4 个输出的情况。生产卷积通常从这一步开始，而不是从 shared tiling 开始。

### 可分离卷积

高斯核（以及很多低通核）可以分解成两个一维核：

```
G(x,y) = Gx(x) · Gy(y)
5×5 2D 卷积 = 先做 5 次一维横向卷积，再做 5 次一维纵向卷积
每输出乘加：25 → 10
```

代价是要两趟 pass，中间结果要多读写一次内存。对 5×5，计算从 50 FLOP/像素降到 20 FLOP/像素，但两趟各读写一次，流量至少 16 字节/像素；在带宽受限的本机上，这通常会把计算收益吃掉。只有中间结果能留在 cache，或把两趟融合进一个 kernel 时，才值得。这是“减少计算”与“增加流量”的经典取舍，必须自己测。

### 纹理/只读 cache 与向量化

Pascal 的 L1 与 texture cache 统一，`__ldg` 走只读路径；本机测出来和普通 load 几乎一样。向量化 `float4` load 对 interior 有效，但边界要退回标量；如果边界占比高（小图），向量化的收益会被分支吃掉。

---

## 动手练习

1. 跑 `conv.cu`，把 `R` 从 1 改到 2、3，记录 naive/constant/shared 的时间；画出“K vs 最优版本”的表，找出 shared 开始赢的 K。
2. 把 shared tile 从 32×8 改成 64×8、64×16，算 halo 倍数，和实测时间对照；解释为什么 5×5 的 32×16 没有赢 32×8。
3. 实现“每线程 2 个输出”的 3×3 版本，和 naive/constant 比；注意行尾边界。
4. 实现可分离的 5×5 高斯卷积（两趟），和 2D shared 版比；分别报告时间和逻辑字节。
5. 给 `convShared` 加 `compute-sanitizer --tool memcheck`，再故意把 tile 尺寸改成 `BX+2R-1`，看越界是否被抓住。

---

## 本章重点整理

- 卷积是带宽受限的滑动窗口模式；优化核心是复用，不是减少 FLOP。
- constant memory 的收益来自 warp 内广播：uniform 地址 1 次请求，发散地址最多 32 次；实测发散比 uniform 慢 122×。
- shared tiling 把输入复用从“L1 碰运气”变成“block 内确定发生”，但引入 halo、屏障与地址计算。
- 3×3 时 constant 最快（0.168 ms），shared 没有赢；5×5 时 shared 反超（0.249 ms），因为 25 倍复用摊薄了 halo。
- 逻辑 GB/s、请求字节、DRAM 字节是三本账，不能混用。
- 边界、halo、`cudaMemcpyToSymbol` 的字节数是三个高频错误点。

## 自我检核

- [ ] 能不看代码写出二维卷积的定义，并说清零填充下 `out[0][0]` 用到哪些输入。
- [ ] 能解释 constant memory 的广播条件，以及为什么“每个线程不同下标”会让它变慢。
- [ ] 能算出 32×8、R=2 的 halo 倍数，并说明它如何影响 shared 版本的收益。
- [ ] 能解释为什么 3×3 的 shared 版没有赢 naive，而 5×5 赢了。
- [ ] 能区分逻辑 GB/s、请求字节、DRAM 字节，并说出 5×5 naive 的 17.3 GB/s 为什么不能直接和 112.1 比。
- [ ] 能说出至少三个卷积 kernel 的边界/正确性陷阱，并知道用哪种输入能抓住它们。

## 延伸阅读

- **PMPP 4th ed., Chapter 7 “Convolution: An Introduction to Constant Memory and Caching”**
  - 读什么：7.1–7.5 节，重点是 constant memory 的广播模型、shared tiling 的 halo 计算、以及作者对 3×3/5×5 的讨论。
  - 学到什么：本章的原始框架；本课用 GTX 1050 的实测补上了“什么时候 shared 不划算”的反例。
  - 前提：读完本课 Ch 6 的 shared memory 与 tiling。
- **CUDA C++ Programming Guide, “Device Memory Accesses” 与 “Constant Memory”**
  - 读什么：constant memory 的 64 KiB 限制、warp 内广播、以及 `__ldg` 的只读路径。
  - 学到什么：官方对广播与串行化的定义；写 mask/系数表时的边界条件。
  - 前提：能写基本 CUDA kernel。
- **[Using Shared Memory in CUDA C/C++](https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/)** — NVIDIA Technical Blog
  - 读什么：shared memory 的声明、bank conflict 例子、tiling 的动机。
  - 学到什么：bank 的可视化解释；和本章的 halo/stride 讨论互相补充。
  - 前提：知道 warp 与 shared memory 的基本语义。
- **Gonzalez & Woods, *Digital Image Processing*, 4th ed., Chapter 3 “Intensity Transformations and Spatial Filtering”**
  - 读什么：3.4–3.6 节，线性空间滤波、可分离核、边界处理。
  - 学到什么：可分离卷积的数学条件与边界约定；为什么高斯核能拆成一维。
  - 前提：基本的信号与卷积概念。

> 卷积和 stencil 是同一类“滑动窗口 + 邻域复用”的问题，但 stencil 的边界更规整、halo 更固定，适合把 tiling 的账算得更细。下一章把 5 点/9 点 stencil 拆开，看看为什么在本机上 naive 有时反而更快。

→ [Ch 10 Stencil：halo、数据复用与分块](./10-stencil.md)
