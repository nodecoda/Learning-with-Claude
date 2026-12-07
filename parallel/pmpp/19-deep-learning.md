# Ch 19 — 深度学习：从神经元到卷积网络与 GEMM

> **目标**：把神经网络拆成“线性代数 + 非线性 + 归约”三种基本形状；能手写 direct conv 与 im2col+GEMM 两个版本，用本机实测说明 im2col 的内存膨胀与 GEMM 复用各自什么时候划算；能解释 batch、NCHW/NHWC、cuDNN/PyTorch 在性能路径上的位置。学完你能拿到一个卷积层，先算 FLOP 与字节账，再决定直接卷积、im2col+GEMM 还是交给框架。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM / 640 FP32 lane / 112.1 GB/s / 1.86 TFLOP/s FP32 / shared 48 KiB per block / L2 1 MiB），CUDA 12.4.131。编译命令 `nvcc -O3 -arch=sm_61 -lineinfo`，计时用 `cudaEvent`。实验在 `/tmp/pmpp-lab/ch19`：`conv_im2col.cu`（direct conv、im2col+GEMM、池化与 softmax）与 `edge_fail.cu`（故意越界的 im2col）。文内数字为本机实测，取 GPU 预热后连续 5 轮的中位数；GPU 频率会波动，冷启动首轮可能慢约 2×，复现时看趋势与量级。

---

## 为什么需要这个？

2012 年 AlexNet 把 ImageNet 的错误率从 26% 降到 15%，靠的不是一个新算法，而是“卷积网络 + 两块 GPU + 足够大的数据”。从那以后，深度学习的性能问题就一直是 GPU 性能问题：训练一个大模型，绝大部分时间花在卷积、矩阵乘、归约和逐元素操作上。

但“深度学习”这个名字容易让人以为它需要一套全新的优化方法。拆开看，一层网络只有三种形状：

1. **线性层/卷积层**：乘加，落到 GEMM 或 direct conv。
2. **非线性**：ReLU、sigmoid、GELU，逐元素，带宽受限。
3. **归一化/池化/softmax**：归约、扫描或局部窗口，落到 Ch 12 的 reduction 与 Ch 9 的窗口模式。

真正的难点在“形状之间的连接”：一个卷积层有多少 FLOP、要搬多少字节、batch 放多大、数据布局怎么排、什么时候该把卷积展开成矩阵乘。这些问题答错了，写出来的 kernel 可能比朴素版还慢。

这一章用一个具体的卷积层走完整条路径。形状是 `B=4, C=16, H=W=128, K=32, 3×3, pad=1`：

```
输入   [4][16][128][128]     4.2 MB
权重   [32][16][3][3]        4.6 K float，18 KiB
输出   [4][32][128][128]     8.4 MB
FLOP   2 × 4 × 32 × 128² × 16 × 9 ≈ 604 MFLOP
```

`B` 是 batch，`C` 是输入通道，`K` 是输出通道。这个规模小到能在 2 GiB 显存里反复跑，又大到能看出 direct conv 与 im2col+GEMM 的差别。

---

## 先建立直觉：一层层函数复合

单个神经元做一件事：把输入向量和一个权重向量做点积，加偏置，再过非线性。

```
x0 ──w0──┐
x1 ──w1──┼──► Σ ──► +b ──► f(·) ──► y
x2 ──w2──┘
```

写成式子：

```
y = f( w·x + b )
```

一层神经元并排，就是矩阵乘：

```
y0 = f( w00·x0 + w01·x1 + ... + b0 )
y1 = f( w10·x0 + w11·x1 + ... + b1 )
...
```

把多个样本摞成矩阵 `X`，一层就变成 `Y = f(XW + b)`。`X` 的每一行是一个样本，`W` 的每一列是一个输出神经元。这一步把“神经元”翻译成了 Ch 6 的 GEMM。

卷积层换了一个假设：输入不再是一维向量，而是一张图；权重不再每个位置都不同，而是**整张图共享同一个窗口**。

```
输入特征图 C 张                一个 3×3 卷积核              输出特征图 K 张
┌──────────────┐              ┌─────┐                    ┌──────────────┐
│ 局部窗口      │  ──滑动──►   │ w00 w01 w02 │  ──►       │ 每个位置一个  │
│ 3×3 × C 通道  │              │ w10 w11 w12 │            │ 响应值        │
└──────────────┘              │ w20 w21 w22 │            └──────────────┘
                               └─────┘
```

这个“共享”是卷积省参数、省计算的根本：一个 3×3 核只有 9 个权重，却在 `H×W` 个位置上重复使用。代价是相邻输出共享输入，复用距离很近，优化时要同时考虑“权重广播”和“输入 tile”。

---

## 从神经元到 MLP：矩阵乘是主干

一个全连接层（fully connected layer，FC）把 `M` 个样本、`K` 维输入映射到 `N` 维输出：

```
Y[M][N] = X[M][K] · W[K][N] + b[N]
```

FLOP 数是 `2·M·N·K`（每个输出一次乘加算 2 FLOP）。当 `M=1` 时，它是一个矩阵-向量乘（GEMV），算术强度低，GPU 很难跑满；当 `M` 是几百到几千时，它才是 GEMM，tiling 才有意义。

这正是 batch 的第一个作用：**把 GEMV 变成 GEMM**。推理时如果 batch=1，很多层的形状是 `1×K`，GPU 的 640 个 FP32 lane 大部分闲着；把 batch 提到 32 或 64，`M` 变大，每个权重被更多样本复用，吞吐才上得来。

> 回看 [Ch 6 — 内存层次与数据局部性](./06-memory-architecture-locality.md) 的 matmul 实验：`N=1024` 的方阵乘，naive 18.96 ms / 113 GFLOP/s，TILE=64 + 4×4 per thread 2.22 ms / 970 GFLOP/s。差别不在 FLOP，而在每个字节被复用了多少次。全连接层和卷积层的优化，都是这句话的变体。

---

## 卷积层：权重共享的矩阵乘

二维卷积（框架里通常是互相关，不翻转核）的定义：

```
out[b][k][y][x] = Σ_{c=0}^{C-1} Σ_{dy=-R}^{R} Σ_{dx=-R}^{R}
                    in[b][c][y+dy][x+dx] · w[k][c][dy+R][dx+R]
```

对 `3×3`、`pad=1`、输出与输入同尺寸，`R=1`。每个输出值要做 `C·(2R+1)² = 16·9 = 144` 次乘加。

把循环顺序换一下，就能看出它和 GEMM 的关系。固定 `(b, y, x)`，输出通道 `k` 是行，输入通道与窗口偏移 `(c, dy, dx)` 是列：

```
            列 = (c, dy, dx)，共 C·9 = 144 个
          ┌────────────────────────────────────┐
行 = k    │ w[k][c][dy][dx]                    │   K × 144
          └────────────────────────────────────┘
                          ×
          ┌────────────────────────────────────┐
          │ in[b][c][y+dy][x+dx]               │   144 × (B·H·W)
          └────────────────────────────────────┘
                          =
          ┌────────────────────────────────────┐
          │ out[b][k][y][x]                    │   K × (B·H·W)
          └────────────────────────────────────┘
```

左边是权重矩阵，右边是“每个输出位置对应的输入窗口”。后者就是 im2col 要物化的东西。注意：**权重矩阵很小**（32×144），而右边很大（144×65536）。这个形状决定了后面 GEMM 的效率。

先算账：

```
FLOP        = 2 × B × K × H × W × C × 9
            = 2 × 4 × 32 × 16384 × 144
            ≈ 604 MFLOP
输入字节     = 4 × 16 × 16384 × 4 = 4.19 MB
输出字节     = 4 × 32 × 16384 × 4 = 8.39 MB
理想 DRAM   = 12.6 MB（每个输入/输出只碰一次）
算术强度     = 604e6 / 12.6e6 ≈ 48 FLOP/byte
```

本机 ridge point 是 `1.86e12 / 112.1e9 ≈ 16.6 FLOP/byte`。48 大于 16.6，所以**在理想复用下**这个卷积是计算受限的；理论上限是 `604e6 / 1.86e12 ≈ 0.325 ms`。实测 direct tiled 是 2.458 ms，只到理论值的 13%。差距来自指令开销、occupancy 和“理想复用并没有完全发生”，不是带宽不够。

---

## 底层机制：direct conv 怎么复用

最直接的映射是“一个线程算一个输出元素”。线程遍历 `c, dy, dx` 三个循环，每次读一个输入和一个权重：

```cuda
// 教学版：one thread per output element
__global__ void conv_naive(const float* in, const float* wt, float* out) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)B * K * H * W) return;
  int x = idx % W, t = idx / W;
  int y = t % H; t /= H;
  int k = t % K, b = t / K;
  float acc = 0.f;
  for (int c = 0; c < C; ++c)
    for (int dy = -1; dy <= 1; ++dy) {
      int yy = y + dy;
      if (yy < 0 || yy >= H) continue;
      for (int dx = -1; dx <= 1; ++dx) {
        int xx = x + dx;
        if (xx < 0 || xx >= W) continue;
        acc += in[((b*C + c)*H + yy)*W + xx] * wt[(k*C + c)*9 + (dy+1)*3 + (dx+1)];
      }
    }
  out[idx] = acc;
}
```

这个版本每个输出做 144 次乘加，但发 144 次输入 load 和 144 次权重 load。相邻线程的窗口高度重叠，L1 会接住一部分，但指令数摆在那里：256 个线程的 block，每个线程 288 次 load，instruction throughput 很快成为瓶颈。

实测：`5.084 ms`，`604/5.084 ≈ 119 GFLOP/s`。

第二个版本把输入 tile 搬进 shared memory。一个 block 负责 `16×16` 的输出空间位置、一个 batch、全部 32 个输出通道：

```
block (16×16 线程, b = blockIdx.z)
  shared: C × 18 × 18 float = 16 × 324 × 4 = 20.25 KiB
  每个线程: 算 32 个输出通道，每个 144 MAC → 4608 MAC
```

关键代码：

```cuda
#define BX 16
#define BY 16
__global__ void conv_tiled(const float* in, const float* wt, float* out) {
  __shared__ float s_in[C][BY+2][BX+2];       // 20.25 KiB
  int tx = threadIdx.x, ty = threadIdx.y;
  int ox = blockIdx.x * BX, oy = blockIdx.y * BY, b = blockIdx.z;

  for (int i = ty * blockDim.x + tx; i < C*(BY+2)*(BX+2); i += blockDim.x*blockDim.y) {
    int c = i / ((BY+2)*(BX+2));
    int r = i % ((BY+2)*(BX+2));
    int sy = r / (BX+2), sx = r % (BX+2);
    int gy = oy + sy - 1, gx = ox + sx - 1;
    s_in[c][sy][sx] = (gy>=0 && gy<H && gx>=0 && gx<W) ? in[((b*C+c)*H+gy)*W+gx] : 0.f;
  }
  __syncthreads();

  int y = oy + ty, x = ox + tx;
  if (y >= H || x >= W) return;
  for (int k = 0; k < K; ++k) {
    float acc = 0.f;
    for (int c = 0; c < C; ++c)
      for (int dy = 0; dy < 3; ++dy)
        for (int dx = 0; dx < 3; ++dx)
          acc += s_in[c][ty+dy][tx+dx] * __ldg(&wt[(k*C+c)*9 + dy*3 + dx]);
    out[((b*K+k)*H + y)*W + x] = acc;
  }
}
```

这个 kernel 的复用账：

- **输入**：每个 block 把 `C×18×18` 搬一次，block 内被 32 个输出通道、每个通道 256 个位置复用。全图输入只从 DRAM 读约一遍（4.2 MB），加上 halo 约 5.6 MB。
- **权重**：每个线程对每个 `k` 读 144 个权重，但同一 warp 的 32 个 lane 读的是同一个地址，`__ldg` 的只读路径把同地址请求合并成一次。权重总共 18 KiB，能放进 1 MiB 的 L2，命中率高。
- **输出**：每个输出写一次，8.4 MB。

实测：`2.458 ms`，`604/2.458 ≈ 246 GFLOP/s`，比 naive 快 `5.084/2.458 ≈ 2.1×`。

资源：20.25 KiB shared、32 个寄存器、256 线程/block。本机 96 KiB shared/SM，所以 shared 允许 4 个 block/SM，即 1024 线程，50% occupancy。这个 kernel 不是 occupancy 受限，而是 instruction 受限：每个线程 4608 次 FMA，加上 shared load 和地址计算，FP32 流水线很难一直满。

> 这里的 shared tile 和 [Ch 9 — 卷积](./09-convolution.md) 的 shared tiling 是同一件事：把 halo 一起搬进来，用 `__syncthreads()` 隔开 load 与 compute。区别只是 Ch 9 的输出是单通道图像，这里是多通道特征图，block 还要循环输出通道。

---

## im2col + GEMM：把卷积变成 Ch 6 的矩阵乘

direct conv 把“卷积”当成窗口循环。另一条路是先把每个输出位置的窗口摊开成一列，再调用一个普通的 GEMM：

```
输入 [B][C][H][W]
  │
  ├── im2col ──► cols[(C·9)][B·H·W]     37.7 MB
  │                每列是一个 3×3×C 的感受野
  │
  └── GEMM: out[K][B·H·W] = W[K][C·9] · cols[C·9][B·H·W]
```

im2col 的 kernel 很直白：一个线程写 `cols` 的一个元素，根据 `(c, dy, dx)` 和输出位置反推输入坐标，越界补零。

```cuda
__global__ void im2col(const float* in, float* cols) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)(C*9) * N) return;
  int n = idx % N;                 // N = B*H*W
  int kk = idx / N;                // kk = c*9 + (dy+1)*3 + (dx+1)
  int x = n % W, t = n / W;
  int y = t % H, b = t / H;
  int c = kk / 9, r = kk % 9;
  int dy = r / 3 - 1, dx = r % 3 - 1;
  int yy = y + dy, xx = x + dx;
  cols[(long)kk * N + n] =
      (yy >= 0 && yy < H && xx >= 0 && xx < W) ? in[((b*C+c)*H+yy)*W+xx] : 0.f;
}
```

矩阵形状：

```
M = K = 32                输出通道
N = B·H·W = 65536         每个 batch 的像素位置
Kdim = C·9 = 144          每个输出的感受野
```

GEMM 用 Ch 6 的 32×32 tiled 版本，一个线程一个输出，边界用 `if (row < M && ka < Kdim)` 保护。注意 `Kdim=144` 不是 32 的倍数，最后一个 k-tile 有 16 个有效元素，必须补零，否则会读越界。

实测：

```
im2col only      0.659 ms
gemm only        2.464 ms      604/2.464 ≈ 245 GFLOP/s
im2col + gemm    2.979 ms      604/2.979 ≈ 203 GFLOP/s
```

对比 direct tiled 的 2.458 ms，im2col+GEMM 慢了约 21%。原因不是 GEMM 写得差，而是两个成本同时出现：

1. **im2col 的物化流量**。`cols` 是 `144 × 65536 × 4 B = 37.7 MB`，是输入的 9 倍（每个输入像素被 3×3 窗口重复 9 次）。写一遍、GEMM 再读一遍，至少 75 MB 额外 DRAM 流量。
2. **GEMM 的形状太瘦**。`M=32` 只有一个 32×32 tile 高，`Kdim=144` 只有 4.5 个 tile 深。Ch 6 的 970 GFLOP/s 是在 1024³ 方阵上测的，那里每个 block 有大量 k-tile 可以流水；这里每个 block 的算术强度低，tile 的启动/收尾成本占比高。

`compute-sanitizer --tool memcheck ./conv_im2col quick` 报 `0 errors`；`edge_fail` 的故意越界则会被抓出来。

整个实验的 DRAM 账：

```
direct tiled   输入 4.2 + 输出 8.4 + halo ≈ 12.6 MB
im2col+GEMM    输入 4.2 + cols 写 37.7 + cols 读 37.7 + 输出 8.4 ≈ 88 MB
```

7 倍的流量差，解释了为什么在“小 `K`、小 `C`、3×3”的形状下，direct tiled 更快。

> 这不是说 im2col 没用。它的价值在于把卷积交给高度优化的 GEMM 库：当 `C·9` 很大（比如 256 或 512）、`K` 也很大（比如 256）、batch 很大时，GEMM 的 tile 复用能把 245 GFLOP/s 拉到接近峰值，im2col 的 9 倍膨胀就被摊薄了。框架里的 “implicit GEMM” 更进一步：不物化 `cols`，在 GEMM 的 tile 加载阶段直接算输入地址，省掉 75 MB 往返。这条路径本机不展开，Ch 22 会从 Tensor Core 的角度再看一次。

---

## 失败例：im2col 少了边界检查

把上面的 im2col 去掉 `yy/xx` 的 bounds check，跑一张 8×8 的小图：

```cuda
// 错误版本：没有边界检查
cols[kk * N + n] = in[(y + dy) * W + (x + dx)];
```

本机输出：

```
entries differing: 42 / 576
right edge, kk=5 (dy=0, dx=+1), n=5..8 (x=5..7 then next row):
  n=5 bad=     7.0 good=     7.0
  n=6 bad=     8.0 good=     8.0
  n=7 bad=     9.0 good=     0.0
  n=8 bad=    10.0 good=    10.0
```

`n=7` 是右边界 `x=7`，`dx=+1` 应该补零；错误版本读到下一行第一个元素（值 9）。576 个元素里有 42 个错，比例 7.3%。`compute-sanitizer --tool memcheck` 同时报出多处 `Invalid __global__ read ... out of bounds`。小图能把边界错误放大；128×128 时错误比例低，但同样存在，而且不会崩溃。

---

## pooling 与 softmax：降采样和归一化

最大池化（max pooling）是局部窗口归约。2×2、stride 2 把 `H×W` 降到 `H/2 × W/2`：

```cuda
__global__ void maxpool2x2(const float* in, float* out, int b, int k, int h, int w) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w/2 || y >= h/2) return;
  int z = blockIdx.z, bb = z / k, kk = z % k;
  const float* p = &in[((bb*k + kk)*h)*w];
  float m = -INFINITY;
  for (int dy = 0; dy < 2; ++dy)
    for (int dx = 0; dx < 2; ++dx)
      m = fmaxf(m, p[(2*y+dy)*w + 2*x+dx]);
  out[((bb*k + kk)*(h/2) + y)*(w/2) + x] = m;
}
```

本机 `0.111 ms`。读 8.4 MB、写 2.1 MB，约 `10.5 MB / 0.111 ms ≈ 95 GB/s`，接近带宽上限。池化没有复用，也没有算术，优化空间只在合并访存和向量化。

softmax 是另一个形状：对每个像素的 32 个类别做 `max → exp → sum → div`。数值稳定的写法必须先减最大值：

```
m = max_k logits[k]
p[k] = exp(logits[k] - m)
Z = Σ p[k]
prob[k] = p[k] / Z
```

如果直接 `exp(logits[k])`，当 logits 到 100 时 `exp(100)` 溢出成 `inf`，`inf/inf` 得到 `NaN`。本机用“一个 warp 管一个像素”的版本，32 个 lane 各持一个类别，用 `__shfl_xor_sync` 做 max 和 sum 两次归约。`0xffffffff` 是“32 个 lane 全参与”的活动掩码：

```cuda
float v = logits[p*32 + lane];
for (int off = 16; off > 0; off >>= 1)
  v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));  // 0xffffffff = 全 lane 参与
float e = expf(logits[p*32 + lane] - v);
float s = e;
for (int off = 16; off > 0; off >>= 1)
  s += __shfl_xor_sync(0xffffffff, s, off);
prob[p*32 + lane] = e / s;
```

65536 个像素 × 32 类，`0.244 ms`，读 8.4 MB、写 8.4 MB，约 `16.8 MB / 0.244 ms ≈ 69 GB/s`。正确性检查 `max |Σ prob - 1| = 1.82e-7`。这个 kernel 的主要成本是 `expf` 和两次 warp 归约，不是除法。

> softmax 的归约形状和 [Ch 12 — 归约](./12-reduction.md) 的 warp shuffle 版完全一样：32 个 lane、5 步 `__shfl_xor_sync`。区别只是这里有 65536 个独立的 32 元素归约，天然适合“一个 warp 一个像素”。

---

## 训练 vs 推理：同一层，不同瓶颈

| 维度 | 训练（training） | 推理（inference） |
|---|---|---|
| 前向 | 需要 | 需要 |
| 反向 | 需要：`dX` 与 `dW` | 不需要 |
| FLOP 量级 | 约 3× 前向（前向 + dX + dW） | 1× 前向 |
| 显存 | 要存 activation、梯度、优化器状态 | 只需输入/输出/权重 |
| batch | 大 batch 提高吞吐，受显存限制 | 可以 batch=1 追延迟，也可以大 batch 追吞吐 |
| 精度 | FP32/BF16/FP16 混合 | FP16/INT8 量化常见 |
| 主要瓶颈 | GEMM/卷积吞吐 + 显存容量 + 多卡通信 | 延迟、带宽、kernel launch、融合 |

训练的反向传播有两块 GEMM：`dX = dY · W^T` 和 `dW = X^T · dY`。所以一个卷积层的训练时间大约是前向的 3 倍；如果开了 activation checkpointing，还会用额外的前向换显存。

推理的优化方向不同：batch=1 时 GEMM 很瘦，`M=1` 退化成 GEMV，GPU 利用率低；这时更常见的是把 conv+BN+ReLU 融合成一个 kernel，减少中间 tensor 的读写。量化把 FP32 换成 INT8，带宽直接降 4 倍，但需要校准和额外的 scale 处理。

batch 对本章的卷积形状影响很直接：`N = B·H·W`。`B=4` 时 `N=65536`，GEMM 的 N 维已经有 2048 个 32-wide tile；`B=1` 时只剩 512 个，权重矩阵的加载次数不变，但每个 block 的收尾成本占比更高。batch 太小，GEMM 的 tile 利用率下降；batch 太大，显存和 L2 工作集又会溢出。

---

## 数据布局：NCHW vs NHWC

同一组 tensor，内存里的排列可以不同。两种主流布局：

```
NCHW:  [batch][channel][height][width]
       索引 = ((b*C + c)*H + y)*W + x
       同一个通道的像素连续；跨通道 stride = H*W

NHWC:  [batch][height][width][channel]
       索引 = ((b*H + y)*W + x)*C + c
       同一个像素的通道连续；跨通道 stride = 1
```

| 维度 | NCHW | NHWC |
|---|---|---|
| 通道访问 | 跨通道 stride 大，warp 内不连续 | 通道连续，适合向量化/张量核心 |
| 3×3 卷积 | 每个通道的 2D tile 连续，shared 好排 | 每个像素的 C 个通道连续，1×1 卷积友好 |
| GEMM/im2col | `cols` 的行是 `(c, dy, dx)`，读输入跨通道跳 | 每个感受野的通道连续，im2col 写更顺 |
| 框架默认 | 传统 PyTorch 默认 | `channels_last` / TensorFlow 默认 |
| 转换成本 | 一次全 tensor 重排，带宽约 2× 字节 | 同左 |

cuDNN 对两种布局都有 kernel，但同一个卷积在 NCHW 和 NHWC 下的最优算法可能不同。PyTorch 的 `memory_format=torch.channels_last` 会把 tensor 转成 NHWC，然后调用 cuDNN 的 NHWC kernel；在 Tensor Core 上，NHWC 通常是更好的选择，因为每个像素的通道向量可以直接喂给矩阵乘。

本机是 Pascal，没有 Tensor Core，NCHW 的 2D tile 更自然；但如果把同一段代码搬到 sm_80+，布局对性能的影响会比 tile size 更大。布局转换不是免费的：一个 `4×32×128×128` 的 tensor 转一次要读写 16.8 MB，按 112 GB/s 估算约 0.15 ms，加上转换开销约 0.2 ms 量级；如果转换发生在每个 layer 之间，收益会被吃掉。

---

## 框架的角色：cuDNN 与 PyTorch

PyTorch 的 `torch.nn.Conv2d` 最终会调到 cuDNN（NVIDIA GPU 上）或 oneDNN（CPU 上）。cuDNN 内部不是一个 kernel，而是一组算法：

| 算法 | 思路 | 适合 |
|---|---|---|
| implicit GEMM | 不物化 im2col，在 GEMM tile 加载时算地址 | 大多数形状，cuDNN 的主力 |
| direct conv | 直接滑窗，权重放寄存器/constant | 小 kernel、小通道 |
| Winograd | 用变换减少乘法次数（3×3 可降到 2.25×） | 3×3、stride=1、大 batch |
| FFT conv | 频域相乘 | 大 kernel（7×7 以上） |

cuDNN 会根据形状、布局、精度、可用 workspace 选算法。PyTorch 默认用 heuristic 模式；`torch.backends.cudnn.benchmark = True` 会让它在启动时实测几个候选，选最快的，但输入形状变化时会重新 benchmark。

框架帮你做了三件事：算法选择、tile/occupancy 调参、边界与布局处理。代价是黑盒：你无法控制它选哪个 kernel，也无法针对一个特殊形状做手工优化。理解 direct conv 与 im2col 的账，作用不是“自己写一个替代 cuDNN”，而是：

1. 知道为什么某个形状慢（是算法选错，还是形状本身不友好）。
2. 知道该调 batch、布局还是精度。
3. 在 cuDNN 没有覆盖的形状（自定义算子、稀疏卷积、量化）上自己写。

> guided：本机没有对 cuDNN 内部做 profiling，`ncu` 在 Pascal 上不可用。上面的算法分类来自 cuDNN 文档，具体选择策略随版本变化；本课不把它当成可复现的实测结论。

---

## 对比与取舍

| 版本 | 本机时间 | 有效 GFLOP/s | 额外显存 | 适用场景 |
|---|---|---|---|---|
| naive direct | 5.084 ms | 119 | 0 | 教学、极小规模、验证正确性 |
| shared direct | **2.458 ms** | **246** | 20.25 KiB/block | 小 `K`、小 `C`、3×3，复用主要来自输入 tile |
| im2col + GEMM | 2.979 ms | 203 | 37.7 MB `cols` | 大 `C·R²`、大 `K`、大 batch，GEMM 能跑满 |
| cuDNN implicit GEMM | 未测（guided） | — | 少量 workspace | 生产环境，形状标准、布局/精度可调 |

三条结论：

1. **direct conv 不是“朴素版”**。加上 shared tile 后，它已经是可用的实现；在本机的 3×3、`C=16`、`K=32` 形状上，它比 im2col+GEMM 快 21%。
2. **im2col 的收益来自 GEMM 的复用，不来自“矩阵乘一定更快”**。当 GEMM 形状瘦、`cols` 膨胀 9 倍时，物化成本会吃掉收益。
3. **框架的 implicit GEMM 是两者的折中**：保留 GEMM 的 tile 复用，但不物化 `cols`。这也是为什么生产代码通常不手写 im2col。

---

## 踩雷集锦

1. **忘记 padding，输出尺寸对不上**。`3×3, pad=0` 的输出是 `H-2`，`pad=1` 才是 `H`。如果 kernel 按 `H` 写、输入按 `H-2` 分配，边界线程会读越界。先写清楚 `out = (H + 2P - R)/S + 1`，再分配。

2. **im2col 的 `(b, k)` 顺序和输出布局不一致**。我们第一次跑 im2col+GEMM 时 `maxdiff=30`：GEMM 的输出是 `C[k][b·HW + i]`，而 direct conv 的输出是 `out[b][k][i]`。两个都是“正确”的卷积，但 flatten 后的索引不同。比较之前先统一布局，或者像本课一样按 `(b, k, i)` 逐元素映射。

3. **GEMM 的 K 维不是 tile 的整数倍，尾部越界**。`Kdim=144`，32-wide tile 的最后一块只有 16 个有效元素。如果 load 不写 `ka < Kdim ? A[...] : 0`，会读到 `A` 之外的内存；即使不崩溃，结果也会错。`compute-sanitizer` 能抓住这类越界，但只有在它真的跨出 allocation 时才报。

4. **softmax 不减最大值，exp 溢出**。`expf(100)` 是 `inf`，`inf/inf` 是 `NaN`。训练时 loss 变成 `NaN`，往往不是学习率问题，而是某个 logit 太大。先减 `max`，再 `exp`，这是数值稳定的硬要求。

5. **只报 GEMM 时间，不报 im2col 时间**。`gemm only 2.464 ms` 看起来比 direct 的 2.458 ms 只慢一点；加上 `im2col 0.659 ms`，总时间变成 2.979 ms。卷积的端到端成本必须包含布局转换/物化。

6. **batch=1 时用 GEMM 的吞吐数字**。`M=1` 是 GEMV，权重每个元素只用一次，算术强度低；拿 1024³ 的 970 GFLOP/s 去估推理延迟会严重高估。先看形状，再看峰值。

7. **NCHW/NHWC 混用索引**。`in[((b*C+c)*H+y)*W+x]` 是 NCHW；如果 tensor 实际是 NHWC，这个索引会读到别的通道/像素。布局错误不会崩溃，只会让结果“看起来像噪声”。

---

## 进阶：再往深一层

### implicit GEMM

im2col 的物化可以省掉。GEMM 的每个 block 在加载 `A`/`B` tile 时，按 `(c, dy, dx)` 直接算输入地址，把“窗口”映射到全局内存。这样既有 GEMM 的 tile 复用，又没有 37.7 MB 的 `cols`。代价是地址计算复杂、边界处理分散在 load 阶段；cuDNN 和 CUTLASS 的主力卷积 kernel 都是这个思路。

### Winograd

3×3、stride=1 的卷积可以用 Winograd 变换把每个输出 tile 的乘法从 36 次降到 16 次（2.25×）。代价是额外的变换加减法和数值误差；对 FP32 通常可接受，对 FP16 要小心。Winograd 对大 batch、小通道的形状收益明显，对本章这种 `C=16` 的小层不一定划算。

### 融合与量化

推理时常见的融合：conv + bias + BN + ReLU 在一个 kernel 里完成，中间结果不落 global。BN 在推理时可以折叠进卷积权重（`w' = w·γ/σ`，`b' = β - γμ/σ`），所以融合后的卷积形状不变，但少了一次逐元素读写。量化把 FP32 权重/激活换成 INT8，带宽降 4 倍，代价是校准和精度损失。

### Tensor Core

本章所有数字都是 FP32 CUDA core 的结果。Ch 22 会讲 Tensor Core 的 `m16n8k16` 形状、`wmma` API 和 `sm_80+` 的稀疏/低精度路径。那是一条独立的优化轴：同样的卷积，换成 TF32/FP16 Tensor Core 后，峰值和最优 tile 都会变。本章先把“卷积怎么变成 GEMM”搞清楚，Ch 22 再换硬件单元。

---

## 动手练习

1. 把 `K` 从 32 改到 64、128，重跑 `conv_im2col.cu`。记录 direct tiled 与 im2col+GEMM 的时间，找出 im2col 开始赢的 `K`。解释 GEMM 的 `M` 变大后 tile 复用怎么变。
2. 把 `C` 从 16 改到 64，`Kdim` 变成 576。im2col 的 `cols` 变成多少 MB？GEMM 的 GFLOP/s 是否接近 Ch 6 的方阵？direct conv 的 shared tile 还装得下吗？
3. 实现一个 implicit GEMM 版本（不物化 `cols`），和 im2col+GEMM 比。提示：在 GEMM 的 load 阶段用 `(c, dy, dx)` 算 `in` 的地址，边界补零。
4. 把 `conv_tiled` 的输出布局改成 NHWC（`out[b][y][x][k]`），重跑并比较写带宽。注意 warp 内 `k` 是否连续。
5. 把 batch 从 4 改成 1，重跑 direct 与 im2col+GEMM；用 `N = B·H·W` 解释 GEMM 的 tile 数变化。
6. 跑 `compute-sanitizer --tool memcheck ./edge_fail`，把 42 个错误元素和越界读对应起来；再把 `pad` 改成 0，看错误是否消失。

---

## 本章重点整理

- 一层网络 = 线性代数（GEMM/conv）+ 非线性（逐元素）+ 归约（pooling/softmax）；训练再加反向的两块 GEMM。
- 本章卷积形状 `B=4, C=16, H=W=128, K=32, 3×3` 是 604 MFLOP、12.6 MB 理想 DRAM、算术强度约 48 FLOP/byte；理论上计算受限，实测 direct tiled 只到 13% 峰值。
- direct conv 的优化核心是输入 tile 复用：shared 20.25 KiB、每个线程 32 个输出通道，2.458 ms / 246 GFLOP/s，比 naive 快 2.1×。
- im2col 把卷积变成 `K × (C·9)` 乘 `(C·9) × (B·H·W)` 的 GEMM；`cols` 膨胀 9 倍到 37.7 MB，总 DRAM 约 88 MB。
- 本机 im2col+GEMM 2.979 ms，比 direct tiled 慢 21%；原因是 `M=32` 的 GEMM 太瘦（245 GFLOP/s，远低于 Ch 6 方阵的 970 GFLOP/s）加上 75 MB 的物化往返。
- 布局（NCHW/NHWC）和 batch 会改变 GEMM 的形状与复用；框架的 cuDNN 用 implicit GEMM/Winograd/FFT 等算法自动选择。
- 边界检查、GEMM 尾部补零、softmax 减最大值是三个会静默出错的点。

## 自我检核

- [ ] 不看代码，写出 `out[b][k][y][x]` 的卷积公式，并算出本章形状的 FLOP 与理想 DRAM 字节。
- [ ] 能解释 direct tiled 的 shared tile 为什么是 `C×18×18`，halo 从哪里来。
- [ ] 能把本章卷积映射成 GEMM 的 `M/N/K` 三个维度，并说出 `cols` 的每一行/列是什么。
- [ ] 能解释为什么 im2col+GEMM 在本机反而比 direct tiled 慢；给出两个具体原因和对应的字节/形状数字。
- [ ] 能说出 softmax 为什么必须先减最大值，以及不减时会出现什么值。
- [ ] 能解释 batch 从 1 变到 64 时，GEMM 的 `N` 怎么变、tile 利用率为什么提高。
- [ ] 能说出 NCHW 与 NHWC 的索引差异，以及为什么 Tensor Core 更偏好 NHWC。

## 延伸阅读

- **PMPP 4th ed., Chapter 16 “Deep Learning”**
  - 读什么：16.1–16.5 节，卷积层、pooling、softmax、训练与推理的 GPU 映射。
  - 学到什么：本章的原始框架；本课用 GTX 1050 补了 direct conv 与 im2col+GEMM 的本机对照。
  - 前提：读完 Ch 6 的 GEMM tiling 与 Ch 9 的卷积。
- **Chetlur et al., “cuDNN: Efficient Primitives for Deep Learning”** — arXiv:1410.0759, 2014
  - 读什么：第 3–4 节的卷积算法分类（implicit GEMM、Winograd、FFT）与性能对比。
  - 学到什么：工业级库如何在多种算法间选择；为什么 implicit GEMM 成为主力。
  - 前提：理解卷积的 im2col 映射。
- **cuDNN Developer Guide, “Convolution Algorithms”**
  - 读什么：`CUDNN_CONVOLUTION_FWD_ALGO_*` 枚举、workspace 限制、算法选择建议。
  - 学到什么：框架背后的实际 API 与约束；调 `benchmark=True` 时发生了什么。
  - 前提：能读 CUDA C++ 与 PyTorch 的 dispatch 路径。
- **Sze et al., “Efficient Processing of Deep Neural Networks: A Tutorial and Survey”** — Proceedings of the IEEE, 2017（arXiv:1703.09039）
  - 读什么：第 4–6 节的卷积复用、数据流（weight stationary / output stationary）与 roofline。
  - 学到什么：把本章的 tile 复用放到更一般的“数据流”框架里；理解 TPU/加速器的设计取舍。
  - 前提：基本的计算机体系结构与 CNN 结构。
- **PyTorch 文档：`torch.nn.Conv2d` 与 `torch.channels_last`**
  - 读什么：`memory_format` 的语义、`channels_last` 的适用条件、`cudnn.benchmark` 的行为。
  - 学到什么：如何在框架层面控制布局与算法选择；避免无意的布局转换。
  - 前提：用过 PyTorch 训练一个小模型。

> 卷积把“局部复用”推到极致，但它的计算仍然是规则的矩阵乘。下一章离开规则网格，进入科学计算：MRI 的 FFT 与静电势的 stencil，看看“迭代收敛”如何成为新的性能边界。

→ [Ch 20 科学计算案例：MRI 重建与静电势](./20-scientific-case-studies.md)
