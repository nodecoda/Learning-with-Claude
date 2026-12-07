# Final Project — mini 深度学习 kernel 套件

> **目标**：用五个里程碑搭出一套可验证的深度学习算子库：conv（direct + shared/constant）、LayerNorm、softmax、attention（FMA 版，Tensor Core 标 guided）。每个阶段都要给出 CPU 对拍、边界输入、`cudaEvent` 计时、`-Xptxas -v` 资源和 roofline 归因。完成后你手里有一份能解释“为什么快、为什么慢、下一步改什么”的工程报告，而不是四个孤立的 kernel。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM / 640 FP32 lane / 2 GiB / 112.1 GB/s / 1.86 TFLOP/s FP32 / L2 1 MiB / shared 48 KiB per block、96 KiB per SM），CUDA 12.4.131。全部实验在 `/tmp/pmpp-lab/final/`，编译命令 `nvcc -O3 -arch=sm_61 -lineinfo dl_suite.cu -o dl_suite -Xptxas -v`。文内数字为本机实测（GPU 约 1.78 GHz）；频率波动时看趋势与相对加速比。Tensor Core、`cp.async`、TMA、sm_80+ 特性在本机无法运行，相关部分明确标 **guided**。

---

## 为什么需要这个？

PMPP 的 Part III 把深度学习拆成几个基本模式：卷积、归约、softmax、矩阵乘。分开看每个都成立，合起来做一个小型推理套件时，问题会集中暴露：

- **形状与布局**：conv 输出是 NCHW，LayerNorm 按最后一维归一化，attention 的 Q/K/V 是 `[B,S,D]`。同一个“行”在不同算子里的含义不同，索引一错，结果全错。
- **数值稳定性**：softmax 不减最大值，logits 到 1000 就溢出；attention 的 online softmax 如果忘记用 `alpha` 缩放已有输出，长序列会悄悄漂移。
- **资源与占用率**：shared tiling 不是免费加速。conv 每个 block 只算一个输出通道时，输入 tile 被重复加载，反而比 direct 慢；attention 的分块 tile 占 44 KiB shared，直接把每 SM 的 resident block 数压到 2。
- **归因**：一个 kernel 慢，可能是带宽、指令、同步、占用率、启动开销，或者根本是数据规模太小。没有 roofline 与手算，你只能猜。

这个 final project 模拟一个真实交付：给团队一套小算子库，附正确性证据、性能表、边界测试和一份能指导下一步优化的报告。它不要求达到 cuDNN 的性能；它要求你知道当前实现离硬件上限多远，以及为什么。

---

## 先建立直觉：一条最小的推理流水线

```
图像 batch
   │
   ▼
conv 3×3 + constant weights        [8,16,64,64]
   │  每个输出读 C×3×3 个输入；相邻输出共享输入
   ▼
LayerNorm over D=64                [4096,64]
   │  每行减均值、除标准差；行内归约
   ▼
softmax over D=64                  [4096,64]
   │  每行减最大值、exp、归一化
   ▼
attention: Q,K,V [8,512,64]        [8,512,64]
   │  score=QKᵀ/√D；softmax 按行；O=PV
   ▼
输出
```

四个算子的“行”不一样：

| 算子 | 行是什么 | 行内做什么 | 主要资源 |
|---|---|---|---|
| conv | 一个输出像素 | `C×R×S` 次乘加 | 输入复用、constant 广播 |
| LayerNorm | 一个 token 的 64 维特征 | 求和、平方和、归一化 | 行内归约、访存 |
| softmax | 一个 token 的 64 维 logits | 最大值、exp、求和 | 行内归约、exp 吞吐 |
| attention | 一个 query 对所有 key | 点积、softmax、加权和 | 分块、online softmax、shared |

先记住一个判断：**conv 的算术强度中等，LN/softmax 是带宽受限，attention 在长序列上是 compute-bound 但小规模时被并行度和同步拖住**。后面的数字都围绕这句话展开。

> 前置回看：conv 的 tiling 与 halo 见 [Ch 9 — 卷积](./09-convolution.md)；行内归约与 warp shuffle 见 [Ch 12 — 归约](./12-reduction.md)；roofline 与占用率见 [Ch 7 — 性能考量](./07-performance-considerations.md)；shared memory 与 bank conflict 见 [Ch 6 — 内存架构](./06-memory-architecture-locality.md)。

---

## 底层机制：形状、显存与算术强度

### 固定形状

| 阶段 | 形状 | 元素数 | 说明 |
|---|---|---|---|
| conv 输入 | `[8,16,64,64]` | 524,288 | NCHW，零填充 1 |
| conv 权重 | `[16,16,3,3]` | 2,304 | constant memory |
| conv 输出 | `[8,16,64,64]` | 524,288 | 同尺寸输出 |
| LayerNorm | `[4096,64]` | 262,144 | 4096 行，D=64 |
| softmax | `[4096,64]` | 262,144 | 4096 行，D=64 |
| attention Q/K/V/O | `[8,512,64]` | 262,144 each | B=8, S=512, D=64 |
| attention scores（若物化） | `[8,512,512]` | 2,097,152 | 8 MiB |

```
conv 4 MiB（输入+输出）+ 权重 9 KiB；LN/softmax 各 2 MiB；attention Q/K/V/O 4 MiB；score 8 MiB。
总计 < 20 MiB，2 GiB 显卡有充足余量。
```

真正的 OOM 风险不在这些 shape，而在长序列：`B=8, S=8192` 的 score 是 `8×8192×8192×4 = 2.00 GiB`，直接超过本机 1.95 GiB。这个边界会在里程碑 4 里实测。

### 构建与文件

```
/tmp/pmpp-lab/final/
├── dl_suite.cu     # 全部 kernel + host 对拍 + 计时 + roofline 表
├── dl_suite.out    # 正常运行输出
├── ptxas.out       # -Xptxas -v 报告
└── sanitizer.out   # compute-sanitizer 输出
```

```bash
nvcc -O3 -arch=sm_61 -lineinfo dl_suite.cu -o dl_suite -Xptxas -v 2> ptxas.out
./dl_suite | tee dl_suite.out
compute-sanitizer --tool memcheck ./dl_suite quick | tee sanitizer.out
```

`quick` 模式把 benchmark 的 warmup/迭代降到 0/1，并跳过故意的 OOM 探针；sanitizer 跑完整逻辑但只执行一次 kernel。正常性能数字必须来自非 quick 模式。

---

## 里程碑 0：工程骨架与验收口径

先写三样东西，后面每个 kernel 都复用：

1. **`CHECK` 宏**：把 `cudaError_t` 转成文件名+行号，避免静默失败。
2. **`bench` 模板**：warmup 3 次、正式 9 次、取中位数；每次 launch 用一对 `cudaEvent` 包住。
3. **CPU 参考与 `maxdiff`**：conv、LayerNorm、softmax、attention 各写一份 double 参考；GPU 结果与 CPU 比最大绝对误差。

```cuda
template <typename F>
static float bench(F launch, int warm, int iters) {
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  for (int i = 0; i < warm; ++i) launch();
  CHECK(cudaDeviceSynchronize());
  std::vector<float> t;
  for (int i = 0; i < iters; ++i) {
    CHECK(cudaEventRecord(a)); launch(); CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms; CHECK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms);
  }
  cudaEventDestroy(a); cudaEventDestroy(b);
  std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
```

验收口径在里程碑 0 就定死，后面不改：

- 正确性：conv/LN/attention 与 CPU double 的 `maxdiff < 1e-5`；softmax `< 1e-6`，且每行和 `1 ± 1e-4`。
- 性能：只报中位数；每个数字带 `ms`、逻辑字节、FLOP、GB/s 或 GFLOP/s。
- 资源：记录寄存器、shared、spill；spill 不为 0 要先解释。
- 安全：`compute-sanitizer --tool memcheck` 为 0 errors；attention 的 shared 版本再跑 `racecheck` 更稳。

---

## 里程碑 1：正确性基线（CPU + 朴素 GPU）

先写四个“能算对但不管性能”的版本：

- `conv_direct`：一个线程一个输出像素，沿 `C×R×S` 读全局输入与 constant 权重。
- `ln_naive`：一个 block 一行，256 线程做 shared 树形归约，求均值与方差。
- `softmax_naive`：一个 block 一行，先 shared 求最大值，再 exp、求和、归一化。
- `attention_naive`：一个 block 一个 `(batch, query)`，把整行 score 放进 shared（S=512 只占 2 KiB），做两遍 softmax，再乘 V。

conv 的核心：

```cuda
__constant__ float c_w[KH * CIN * KR * KS];   // 16×16×3×3

__global__ void conv_direct(const float* __restrict__ x, float* __restrict__ y,
                            int N, int H, int W) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = N * KH * H * W;
  if (idx >= total) return;
  int w = idx % W, h = (idx / W) % H, k = (idx / (W * H)) % KH, n = idx / (W * H * KH);
  float acc = 0.f;
  for (int c = 0; c < CIN; ++c)
    for (int r = 0; r < KR; ++r) {
      int ih = h + r - PAD;
      if (ih < 0 || ih >= H) continue;
      for (int s = 0; s < KS; ++s) {
        int iw = w + s - PAD;
        if (iw < 0 || iw >= W) continue;
        acc += x[((n * CIN + c) * H + ih) * W + iw] * c_w[((k * CIN + c) * KR + r) * KS + s];
      }
    }
  y[idx] = acc;
}
```

基线验收：

```
[conv] N=8 C=16 H=W=64 K=16 R=S=3 out=524288
  CPU vs direct maxerr=1.79e-07  CPU vs shared maxerr=1.79e-07
  direct   0.626 ms  shared_k1   0.920 ms  shared_k16   0.218 ms
```

`1.79e-07` 来自 float 累加顺序与 CPU double 的差异，远低于 `1e-5`。如果这里就超过阈值，先查索引布局（NCHW 的 `n,k,h,w` 顺序）和零填充边界，不要继续优化。

---

## 里程碑 2：conv 优化（constant + shared + 输出通道分块）

### 先失败一次：shared 只做空间 tiling

最直观的优化是“每个 block 把一个输入 tile 搬进 shared，算一个输出通道的一个 tile”。输入 tile 是 `C × (TH+2) × (TW+2)`，本实现 `TH=8, TW=32, C=16`，约 21.8 KiB shared。每个线程算一个输出像素。

这个版本在 C=3 时可能和 direct 打平；在 C=16 时反而更慢：

```
direct   0.626 ms
shared_k1 0.920 ms   // 0.68× direct
```

原因是每个 block 只算一个输出通道 `k`。输入 tile 被 `K=16` 个输出通道各加载一遍，shared 的复用只发生在空间维度，没有跨通道复用；同时 tile 加载、`__syncthreads` 和边界检查都是额外开销。direct 版本虽然读全局，但 L1/L2 已经把相邻输出的输入缓存住了。

### 再修一次：一个 block 复用同一个 tile 算 16 个输出通道

让一个 block 同时算 `KT=16` 个输出通道。输入 tile 只加载一次，16 组权重从 constant memory 广播，每个线程累加 16 个 `acc[q]`。

```
一个 block 的输入 tile（含 halo）
┌─────────────────────────────┐
│  C × (TH+2) × (TW+2)        │  只加载一次
└─────────────────────────────┘
        │
        ├── k=0  → 16 个 acc[0] 输出
        ├── k=1  ├── ...
        └── k=15 ┘
```

核心代码：

```cuda
static const int KT = 16;  // 一个 block 复用一个输入 tile，算全部 16 个输出通道

__global__ void conv_shared_kt(const float* __restrict__ x, float* __restrict__ y,
                               int N, int H, int W) {
  const int THP = TH + 2 * PAD, TWP = TW + 2 * PAD;
  __shared__ float tile[CIN][THP][TWP];
  int n = blockIdx.z / (KH / KT), kg = (blockIdx.z % (KH / KT)) * KT;
  int ox = blockIdx.x * TW, oy = blockIdx.y * TH;
  int tid = threadIdx.y * TW + threadIdx.x;
  for (int i = tid; i < CIN * THP * TWP; i += TW * blockDim.y) {
    int c = i / (THP * TWP), rem = i % (THP * TWP);
    int r = rem / TWP, s = rem % TWP;
    int ih = oy + r - PAD, iw = ox + s - PAD;
    tile[c][r][s] = (ih >= 0 && ih < H && iw >= 0 && iw < W)
        ? x[((n * CIN + c) * H + ih) * W + iw] : 0.f;
  }
  __syncthreads();
  int oh = oy + threadIdx.y, ow = ox + threadIdx.x;
  if (oh >= H || ow >= W) return;
  float acc[KT] = {0.f};
  for (int c = 0; c < CIN; ++c)
    for (int r = 0; r < KR; ++r)
      for (int s = 0; s < KS; ++s) {
        float v = tile[c][threadIdx.y + r][threadIdx.x + s];
        #pragma unroll
        for (int q = 0; q < KT; ++q)
          acc[q] += v * c_w[(((kg + q) * CIN + c) * KR + r) * KS + s];
      }
  #pragma unroll
  for (int q = 0; q < KT; ++q)
    y[((n * KH + kg + q) * H + oh) * W + ow] = acc[q];
}
```

实测：

```
direct     0.626 ms   241.1 GFLOP/s
shared_k1  0.920 ms   164.1 GFLOP/s   // 0.68× direct，失败版本
shared_k16 0.218 ms   692.3 GFLOP/s   // 2.87× direct
```

`-Xptxas -v`：

```
conv_direct:    Used 22 registers, 348 bytes cmem[0]
conv_shared:    Used 19 registers, 21760 bytes smem
conv_shared_kt: Used 40 registers, 21760 bytes smem
全部: 0 bytes spill stores, 0 bytes spill loads
```

为什么 k16 能赢：输入 tile 的全局加载从 16 次降到 1 次；每个线程的 16 个 accumulator 放在寄存器里，循环里只做 shared load + constant broadcast + FMA；21.8 KiB shared 允许每 SM 4 个 block（96 KiB / 21.8 KiB），40 个寄存器也不会成为第一限制。代价是每个 block 的输出通道数固定，换 `K` 不是 16 的倍数时要处理尾块。

验收标准：

- `conv_shared_kt` 与 CPU 的 `maxdiff < 1e-5`；
- 相对 direct ≥ 2×（本机 2.8–3.0×）；
- 非整除 `H/W/K` 的边界不越界；
- 解释 `shared_k1` 为什么失败，不能把失败版本删掉假装没发生。

---

## 里程碑 3：LayerNorm 与 softmax 的归约优化

### 失败基线：一个 block 一行，256 线程只有 64 个在干活

`ln_naive` 和 `softmax_naive` 都用一个 block 处理一行，D=64。归约本身是树形，但 256 个线程里只有 64 个元素可读，其余线程在第一次写 shared 后基本空闲；每层 `__syncthreads` 都要付一次 block 屏障。两个 kernel 各约 0.38–0.40 ms。

### warp shuffle：一个 warp 一行

把 8 个 warp 放进一个 block，每个 warp 负责一行；D=64，lane 处理 `d = lane` 与 `d = lane+32` 两个元素。归约用 `__shfl_down_sync`，没有 shared 往返，也没有 block 级同步。

```cuda
__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
  return v;
}

__global__ void ln_warp(const float* __restrict__ x, const float* __restrict__ g,
                        const float* __restrict__ b, float* __restrict__ y,
                        int rows, int D, float eps) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= rows) return;
  float s = 0.f, ss = 0.f;
  for (int d = lane; d < D; d += 32) { float v = x[row * D + d]; s += v; ss += v * v; }
  s = warp_sum(s); ss = warp_sum(ss);
  float mean = __shfl_sync(0xffffffffu, s, 0) / D;
  float var = __shfl_sync(0xffffffffu, ss, 0) / D - mean * mean;
  float rstd = rsqrtf(var + eps);
  for (int d = lane; d < D; d += 32)
    y[row * D + d] = (x[row * D + d] - mean) * rstd * g[d] + b[d];
}
```

softmax 的 warp 版同构：先 `warp_max`，再 exp 和 `warp_sum`，最后乘倒数。实测：

```
[layernorm] naive 0.382 ms  warp 0.034 ms  speedup 11.30×
[softmax]   naive 0.402 ms  warp 0.040 ms  speedup 10.08×
CPU vs warp maxerr: LN 9.54e-07, softmax 1.49e-08
```

两个 speedup 都接近 10×，原因不是“warp shuffle 比加法快”，而是：

- 去掉了每层 `__syncthreads` 和 shared 往返；
- 一个 block 从 1 行变成 8 行，grid 从 4096 个 block 降到 512 个，launch/调度开销下降；
- 每个 lane 处理 2 个元素，指令级并行足够填满流水线。

### 数值稳定性边界

`softmax_naive` 有一个 `stable` 参数。`stable=false` 时故意不减最大值：

```
edge x~1000: stable bad_rows=0  unstable non-finite=262144/262144 (expected failure)
```

这就是为什么 softmax 必须先减行最大值。注意：减最大值不是“让结果更精确”的可选优化，而是防止 `expf(1000)` 溢出成 `inf`、再 `inf/inf` 变成 NaN 的正确性要求。

验收标准：

- LN/softmax 与 CPU 的 `maxdiff` 分别 `< 1e-5`、`< 1e-6`；
- softmax 每行和 `1 ± 1e-4`；
- 相对 naive ≥ 5×；
- `stable=false` 在 logits≈1000 时必须产生非有限值，用来证明测试真的覆盖了失败路径。

---

## 里程碑 4：attention 的 IO-aware 分块与 online softmax

### 先看 naive 的代价

`attention_naive` 一个 block 处理一个 query：把 S=512 个 score 放进 shared，求最大值、exp、求和，再对 D=64 做加权和。S=512 时 score 只占 2 KiB，naive 已经很快：

```
naive  10.201 ms   52.6 GFLOP/s
```

但它有两个扩展性问题：

1. score 存在 shared/全局，S 增大时占用线性增长；S=8192 时全局 score 是 2.00 GiB。
2. 每个 query 都要把整行 K/V 读一遍，长序列下 K/V 的重复读取成为主要流量。

### online softmax 的三行公式

对一行 score，标准 softmax 是：

```
m = max_j s_j
l = Σ_j exp(s_j - m)
p_j = exp(s_j - m) / l
```

分块之后，每来一块新的 key，维护运行最大值 `m` 和运行分母 `l`。设旧状态为 `(m_old, l_old)`，新块的最大值是 `m_tile`，则：

```
m_new = max(m_old, m_tile)
alpha = exp(m_old - m_new)
l_new = l_old * alpha + Σ_j exp(s_j - m_new)
O_new = O_old * alpha + Σ_j exp(s_j - m_new) * V_j
```

`alpha` 是“旧输出需要缩放多少”。忘记乘 `alpha`，旧块贡献的比例就错了；把 `l` 的更新放在 `alpha` 之前，也会得到错误的分母。这是 online softmax 最常见的两个 bug。

### 分块布局

本实现 `BR=16` 个 query、`BC=64` 个 key，block 512 线程（16 warps，每 warp 一行）：

```
shared（44.2 KiB）
┌──────────────┬──────────────┬──────────────┐
│ Qs 16×64     │ Ks 64×64     │ Vs 64×64     │
│ 4 KiB        │ 16 KiB       │ 16 KiB       │
├──────────────┼──────────────┼──────────────┤
│ Ss 16×64 4K  │ Os 16×64 4K  │ m/l/alpha    │
└──────────────┴──────────────┴──────────────┘

for each key tile kt:
  1. load Ks, Vs（越界补 0）
  2. Ss = Qs × Ksᵀ × scale（越界 score = -inf）
  3. 每行 warp：tile max → m_new, alpha, p=exp(s-m_new), tile sum → l_new
  4. Os = Os * alpha + p × Vs
最后 Os /= l
```

核心代码（省略 host 侧的 launch 与 shared 大小计算）：

```cuda
static const int BR = 16, BC = 64, ATTN_THREADS = 512;

__global__ void attention_tiled(const float* __restrict__ Q, const float* __restrict__ K,
                                const float* __restrict__ V, float* __restrict__ O,
                                int B, int S, int D, float scale) {
  extern __shared__ float sm[];
  float* Qs = sm;                    // BR*D
  float* Ks = Qs + BR * D;           // BC*D
  float* Vs = Ks + BC * D;           // BC*D
  float* Ss = Vs + BC * D;           // BR*BC
  float* Os = Ss + BR * BC;          // BR*D
  float* mrun = Os + BR * D;         // BR
  float* lrun = mrun + BR;           // BR
  float* alpha = lrun + BR;          // BR
  int b = blockIdx.y, row0 = blockIdx.x * BR, tid = threadIdx.x;

  for (int idx = tid; idx < BR * D; idx += ATTN_THREADS) {
    int r = idx / D, d = idx % D, gi = row0 + r;
    Qs[idx] = (gi < S) ? Q[((size_t)b * S + gi) * D + d] : 0.f;
    Os[idx] = 0.f;
  }
  for (int r = tid; r < BR; r += ATTN_THREADS) {
    mrun[r] = (row0 + r < S) ? -CUDA_INF : 0.f;
    lrun[r] = (row0 + r < S) ? 0.f : 1.f;
  }
  __syncthreads();

  for (int kt = 0; kt < S; kt += BC) {
    for (int idx = tid; idx < BC * D; idx += ATTN_THREADS) {
      int j = idx / D, d = idx % D, gj = kt + j;
      Ks[idx] = (gj < S) ? K[((size_t)b * S + gj) * D + d] : 0.f;
      Vs[idx] = (gj < S) ? V[((size_t)b * S + gj) * D + d] : 0.f;
    }
    __syncthreads();

    for (int idx = tid; idx < BR * BC; idx += ATTN_THREADS) {
      int r = idx / BC, j = idx % BC, gj = kt + j;
      if (row0 + r >= S || gj >= S) { Ss[idx] = -CUDA_INF; continue; }
      float dot = 0.f;
      for (int d = 0; d < D; ++d) dot += Qs[r * D + d] * Ks[j * D + d];
      Ss[idx] = dot * scale;
    }
    __syncthreads();

    int warp = tid >> 5, lane = tid & 31;
    for (int r = warp; r < BR; r += ATTN_THREADS / 32) {
      float tmax = -CUDA_INF;
      for (int j = lane; j < BC; j += 32) tmax = fmaxf(tmax, Ss[r * BC + j]);
      tmax = warp_max(tmax);
      tmax = __shfl_sync(0xffffffffu, tmax, 0);
      float m_old = mrun[r];
      float m_new = fmaxf(m_old, tmax);
      float tsum = 0.f;
      for (int j = lane; j < BC; j += 32) {
        float s = Ss[r * BC + j];
        float p = (s == -CUDA_INF) ? 0.f : expf(s - m_new);
        Ss[r * BC + j] = p;
        tsum += p;
      }
      tsum = warp_sum(tsum);
      tsum = __shfl_sync(0xffffffffu, tsum, 0);
      if (lane == 0) {
        mrun[r] = m_new;
        alpha[r] = expf(m_old - m_new);
        lrun[r] = lrun[r] * alpha[r] + tsum;
      }
    }
    __syncthreads();

    for (int idx = tid; idx < BR * D; idx += ATTN_THREADS) {
      int r = idx / D, d = idx % D;
      Os[idx] *= alpha[r];
      float acc = 0.f;
      for (int j = 0; j < BC; ++j) acc += Ss[r * BC + j] * Vs[j * D + d];
      Os[idx] += acc;
    }
    __syncthreads();
  }

  for (int idx = tid; idx < BR * D; idx += ATTN_THREADS) {
    int r = idx / D, d = idx % D, gi = row0 + r;
    if (gi < S) O[((size_t)b * S + gi) * D + d] = Os[idx] / lrun[r];
  }
}
```

实测：

```
[attention] B=8 S=512 D=64 scale=0.1250
  CPU vs naive maxerr=3.81e-09  CPU vs tiled maxerr=1.66e-09
  naive  10.201 ms   tiled  17.759 ms   ratio 0.57×
  FLOP=536.9 MFLOP  ideal bytes=4.19 MB  naive 52.6 GFLOP/s  tiled 30.2 GFLOP/s
  shared: naive 3.0 KiB/block, tiled 44.2 KiB/block
```

**这个结果要诚实解释**：在 S=512、5 SM 的 GTX 1050 上，tiled 比 naive 慢 1.75×。原因不是 online softmax 算错了，而是：

- naive 每个 block 只有 2 KiB shared，4096 个 block 可以铺满 5 个 SM；tiled 每 block 44.2 KiB，每 SM 只能驻留 2 个 block（512 threads/block → 1024 threads/SM），并行度低；
- tiled 每个 key tile 有 3–4 次 `__syncthreads`，S=512 时有 8 个 key tile，同步开销累积；
- naive 的 score 行只有 2 KiB，完全放得下；它的“IO”已经很小，tiled 的 IO-aware 优势在这个规模体现不出来。

tiled 的价值在扩展性：shared 占用不随 S 增长（固定 44.2 KiB），score 不落到全局；naive 的 shared 随 S 线性增长，S 超过约 11k 时超过 48 KiB，且全局物化 score 在 S=8192 就要 2 GiB。这个取舍会在里程碑 5 的 roofline 与边界节里继续量化。

### 边界：非整除与数值稳定性

```
edge Q*=1000: unstable non-finite=262144/262144  stable non-finite=0 (expected 0)
edge S=500 (not divisible by 16): tiled vs naive maxerr=4.31e-09
```

- `S=500` 不是 `BR=16` 的倍数：最后一个 row tile 有 12 个空行，`gi < S` 保证不写越界；最后一个 key tile 有 12 个空 key，score 置 `-INF`，`exp(-INF-m)=0`，不污染分母。
- `Q*=1000` 时不减最大值的 naive 版本全部非有限；stable 版本 0 个非有限。这是 attention 版本的数值稳定性证据。
- `m_old=-INF` 与 `tmax=-INF` 同时出现会得到 `exp(-INF - -INF) = exp(NaN)`；代码在初始化时对越界行设 `m=0, l=1`，避免这个 NaN 路径。

验收标准：

- tiled 与 CPU 的 `maxdiff < 1e-5`（本机 1.66e-09）；
- `S=500` 与 naive 的 `maxdiff < 1e-5`；
- `stable=false` 在放大 Q 后必须产生非有限值；
- shared 用量 ≤ 48 KiB/block，sanitizer 0 errors；
- 能解释 tiled 在本机 S=512 为什么慢，以及它在什么条件下变成唯一可行方案。

---

## 里程碑 5：端到端 profiling 与 roofline 归因

把四个阶段的时间、逻辑字节、FLOP 汇总成一张表。ridge point 用 `1.86 TFLOP/s / 112.1 GB/s = 16.6 FLOP/byte`：

```
[roofline attribution] ridge point 16.6 FLOP/byte
  kernel                         ms    GFLOP/s       GB/s  FLOP/byte      bound
  conv direct                 0.626      241.1        6.7       35.9    compute
  conv shared k1              0.920      164.1        4.6       35.9    compute
  conv shared k16             0.218      692.3       19.3       35.9    compute
  layernorm naive             0.382        3.4        5.5        0.6     memory
  layernorm warp              0.034       38.8       62.1        0.6     memory
  softmax naive               0.402        2.6        5.2        0.5     memory
  softmax warp                0.040       26.3       52.5        0.5     memory
  attention naive            10.201       52.6        0.4      128.0    compute
  attention tiled            17.759       30.2        0.2      128.0    compute
```

逐行归因：

- **conv**：`AI=35.9`，在 ridge point 右侧，理论上是 compute-bound。但 `shared_k16` 只有 692 GFLOP/s，约标称峰值的 37%，说明它还没到 FP32 上限；小 shape、tile 加载、边界分支和 launch 开销都在摊薄。它已经比 direct 快 2.8×，下一步可以试 `KT=8` 的尾块处理、向量化加载或更大 tile，而不是盲目加 shared。
- **LayerNorm/softmax**：`AI=0.5–0.6`，明显 memory-bound。warp 版把有效带宽从 5.5 GB/s 提到 62.1 GB/s（LN）和 51.9 GB/s（softmax），约 46–55% 峰值。剩下的差距来自行数太多、每行只有 64 个元素，单次访存太短；可以试 `float4` 行加载与多行合并，但不要期待 100% 峰值。
- **attention**：`AI=128`，理论上是 compute-bound。naive 52.6 GFLOP/s、tiled 30.2 GFLOP/s，都远离 1.86 TFLOP/s。原因是 FP32 FMA、没有 Tensor Core、小矩阵、softmax 的 exp/同步开销，以及 tiled 的低占用率。这个阶段最值得做的不是继续抠 shared，而是换硬件路径（Tensor Core）或换算法（更大 tile、减少同步、warp-level 协作）。

编译资源（`-Xptxas -v`）：attention_tiled 56 regs；attention_naive 32；ln_warp 32；softmax_warp 30；conv_shared_kt 40 regs + 21.8 KiB smem；全部 0 spill。

sanitizer：

```
========= ERROR SUMMARY: 0 errors
```

本机没有 `ncu`，L2 命中率、DRAM 事务数、warp stall 原因无法验证；上面的 “compute/memory bound” 是 roofline 理论分类，不是计数器结论。验证 stall 需要在 sm_70+ 机器上复测。

---

## 失败与边界

| 场景 | 实际结果 | 处理方式 |
|---|---|---|
| conv 只做空间 tiling（k1） | 0.920 ms，0.68× direct | 保留为反例；改成 k16，2.8× |
| softmax 不减最大值，logits≈1000 | 262144/262144 非有限 | 必须减行最大值 |
| attention 不减最大值，Q×1000 | 262144/262144 非有限 | online/stable softmax |
| attention S=500 非整除 | tiled vs naive 4.31e-09 | 越界 row/key 补 `-INF`，输出判 `gi<S` |
| attention S=8192 物化 score | 2.00 GiB，`cudaMalloc` out of memory | 用 tiled/online，不落全局 score |
| tiled S=512 | 17.759 ms，0.57× naive | 解释占用率与同步；长序列才体现价值 |
| 归约缺 `__syncthreads` | CPU vs naive 1.86e-03 | 在 max 读取与 sum 覆写之间补同步，降到 3.81e-09 |
| `KT=16` 且 K 不是 16 的倍数 | 尾块越界/漏算 | host 侧补 `KT` 或单独处理尾块 |

最后一条是实际踩过的坑：`softmax_naive` / `attention_naive` 在读完 `red[0]` 的最大值后，直接让线程写 `red[tid]=sum`，部分线程还没读到旧值就被覆盖，导致 attention 的 CPU 误差一度是 `1.86e-03`。补一个 `__syncthreads()` 后降到 `3.81e-09`。这类错误不会触发 sanitizer 的越界报告，只能靠对拍和代码审查发现。

---

## 提交物清单

1. `dl_suite.cu`：四个算子 + CPU 参考 + 计时 + roofline 表，能一条命令编译运行。
2. `dl_suite.out`：正常运行输出，包含正确性、性能、边界与 OOM 探针。
3. `ptxas.out`：`-Xptxas -v` 报告，标出寄存器、shared、spill。
4. `sanitizer.out`：`compute-sanitizer --tool memcheck` 的 0 errors 输出。
5. `report.md`（或本章的“里程碑 5”一节）：roofline 表 + 每行归因 + 下一步建议。
6. 可选的 `attention_tc.cu`：Tensor Core 版本，标 guided，附 PTX/编译推演，不冒充本机实测。

---

## 总验收标准

| 项目 | 通过条件 |
|---|---|
| conv | 与 CPU double `maxdiff < 1e-5`；`shared_k16` ≥ 2× direct；解释 k1 的失败 |
| LN | `maxdiff < 1e-5`；warp 版 ≥ 5× naive |
| softmax | `maxdiff < 1e-6`，每行和 `1 ± 1e-4`；不减最大值时 logits≈1000 必须非有限 |
| attention 正确性 | 与 CPU `maxdiff < 1e-5`；S=500 与 naive 一致 |
| attention 稳定性 | Q×1000 时 stable 无非有限值 |
| attention 资源 | shared ≤ 48 KiB/block；sanitizer 0 errors |
| 报告 | 每个性能数字有公式、单位、数据规模、计时方式 |
| 归因 | 能区分 roofline 分类与硬件计数器；不编造 ncu 数据 |

---

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用情境 |
|---|---|---|---|
| conv direct | 简单、L1 友好、无 shared 开销 | 输入重复读，C 大时压力大 | 小 kernel、C 小、原型 |
| conv shared k1 | 空间复用，边界清晰 | 每个输出通道重载 tile，常更慢 | 教学反例 |
| conv shared k16 | 输入 tile 复用 16 次，2.8× | 尾块处理复杂，寄存器 40 | K 较大且能整除 |
| LN/softmax block 归约 | 语义直观，易对拍 | 256 线程只有 64 活跃，同步多 | 基线 |
| LN/softmax warp 归约 | 无 shared 往返，~10× | 要求 D 与 warp 映射匹配 | D≤128 的行归一化 |
| attention naive | 行内 score 放 shared，短序列快 | shared 随 S 增长，长序列 OOM | S≤2k、单头、小 batch |
| attention tiled online | shared 恒定，score 不落全局 | 同步多、占用率低，短序列慢 | 长序列、多头、显存受限 |
| Tensor Core（guided） | 矩阵乘吞吐高一个量级 | sm_61 无硬件；需要 sm_70+/80+ | 生产推理/训练 |

---

## 踩雷集锦

1. **“shared tiling 一定比 direct 快”**：conv k1 实测 0.68× direct。没有跨输出通道复用时，tile 加载和同步是纯开销。先问“这个 tile 被谁复用”，再决定要不要搬进 shared。
2. **“归约之间不需要同步”**：读完 `red[0]` 的最大值后立刻写 `red[tid]=sum`，会让还没读到旧值的线程拿到新数据。实测 attention 误差 1.86e-3；补 `__syncthreads()` 后 3.81e-9。
3. **“online softmax 只更新 l 就行”**：旧输出 `O` 也必须乘 `alpha=exp(m_old-m_new)`；否则旧块的权重没有按新最大值重新缩放，长序列结果会漂移。
4. **“`-INF` 参与 exp 是安全的”**：`exp(-INF - m)` 是 0，但 `-INF - -INF` 是 NaN。空行/空 key 要先初始化 `m=0,l=1` 或显式跳过，不能把 `-INF` 直接塞进公式。
5. **“tiled 一定更快”**：S=512 时 tiled 0.57× naive。44.2 KiB shared 把每 SM 的 block 数压到 2，同步次数又多；算法优势要被常数因子和占用率兑现。
6. **“softmax 减最大值只是精度优化”**：不减最大值在 logits≈1000 时全部非有限。它是正确性要求，不是可选优化。
7. **“Tensor Core 可以在 sm_61 上跑”**：GTX 1050 没有 Tensor Core；WMMA 需要 sm_70+，`mma.sync`/`wgmma` 需要更新架构。相关代码只能标 guided，不能贴一个“本机实测”的假数字。
8. **“2 GiB 显存可以随便物化 score”**：B=8,S=8192 的 score 正好 2.00 GiB，`cudaMalloc` 直接 out of memory。长序列必须用分块/online，不落全局 score。

---

## 进阶：再往深一层

1. **Tensor Core 版 attention（guided）**：本机 sm_61 无法运行。sm_80+ 上可用 `mma.sync` 或 WMMA 做 QKᵀ 与 PV；需要 `ldmatrix`、shared swizzle、`cp.async` 双缓冲，FP16/BF16 输入、FP32 累加。先在 sm_80 机器上验证数值，再谈性能；不要把 PTX 推演写成实测。
2. **`cp.async` 与流水线（guided）**：sm_80+ 的 `cp.async` 可以把 K/V tile 的全局→shared 拷贝与计算重叠；配合双缓冲，把 attention 的 tile 循环变成生产者-消费者流水线。sm_61 只能用同步拷贝，重叠收益有限。
3. **causal mask 与 multi-head**：把 `j > i` 的 score 置 `-INF`，可以省掉一半计算；multi-head 把 `D` 拆成 `H×D_h`，每个 head 独立做 attention，最后 concat。注意 head 维度的 batch 映射与 shared 复用。
4. **融合 LayerNorm + attention**：推理时 LN 的输出立即被 QKV 投影消费，可以把三者融成一个 kernel，减少中间 tensor 的全局往返。代价是寄存器压力与代码复杂度；先用 roofline 判断中间写回是不是瓶颈。
5. **CUDA Graphs 与 CUTLASS 对照**：固定 shape 推理可把 launch 序列捕获成 graph，去掉小 shape 下的主机瓶颈；用 CUTLASS 的 conv/GEMM 作为性能上界，读它的 tile 形状与 pipeline 策略，而不是把库当黑盒。

---

## 动手练习

1. 把 conv 的 `KT` 从 16 改成 8、4，测 `K=16` 与 `K=24` 两种形状；记录尾块处理代码、寄存器和时间。找出“复用收益”与“寄存器压力/尾块浪费”的交叉点。
2. 给 LayerNorm 加一个 `float4` 行加载版本，D=64 时每线程读 4 个 float；比较它与 warp shuffle 版的带宽。解释为什么行太短时向量化收益有限。
3. 把 attention 的 `BR/BC` 从 `16/64` 改成 `32/32`、`16/32`、`8/128`，记录 shared、占用率、时间与正确性；画出“tile 形状→时间”的表，找出本机最优点。
4. 在支持 `ncu` 的 sm_80 机器上复测本套件，采集 DRAM throughput、L2 hit rate、warp stall；把本机的 roofline 分类与硬件计数器结论对照，写出哪些推断被证实、哪些被推翻。

---

## 本章重点整理

- conv 的优化核心是“输入 tile 被多少输出通道复用”；k1 只做空间复用会失败，k16 把输入加载摊到 16 个输出通道，本机 2.8×。
- LayerNorm/softmax 是 bandwidth-bound；warp shuffle 去掉 shared 往返与 block 同步，本机约 10×。
- attention 的 online softmax 必须同时维护 `m`、`l`、`O` 与 `alpha`；任何一项漏更新都会在长序列上漂移。
- tiled attention 在 S=512 的 5-SM Pascal 上比 naive 慢 1.75×；它的价值在 shared 恒定、score 不落全局、长序列可扩展。
- roofline 只能给理论分类；没有 `ncu` 时，归因要靠逻辑账、事件计时、编译资源和微基准，不能编造硬件计数器。
- 正确性边界（S 非整除、logits 过大、OOM、归约缺同步）必须进测试；happy path 不能证明 kernel 可靠。

## 自我检核

- [ ] 能画出 conv direct / shared k1 / shared k16 的数据流，并解释 k1 为什么可能比 direct 慢。
- [ ] 能写出 LayerNorm 的均值/方差公式，并说明 warp shuffle 版省掉了哪些 shared 读写与同步。
- [ ] 能不看代码写出 online softmax 的 `m_new`、`alpha`、`l_new`、`O_new` 四行更新。
- [ ] 能解释 attention tiled 在 S=512 为什么慢，以及它在什么条件下变成唯一可行方案。
- [ ] 能构造一个非整除 S=500 的测试，并说明越界 row/key 分别怎么处理。
- [ ] 能解释 softmax 不减最大值时为什么会产生 NaN，而不是“精度差一点”。
- [ ] 能根据 `ms`、bytes、FLOP 手算 GB/s、GFLOP/s、arithmetic intensity，并判断 roofline 哪一侧。
- [ ] 知道本机没有 Tensor Core 与 `ncu`，能说清哪些结论只能标 guided。

## 延伸阅读

- **PMPP 4th ed., Deep Learning 与 Tensor Cores 两章**
  - 读哪里：Deep Learning 章的 conv/GEMM/softmax 小节；Tensor Cores 章的 WMMA、`mma.sync`、数据布局与精度。
  - 学到什么：本项目的 conv/attention 在教材中的完整优化路径，以及 Tensor Core 版本为什么需要不同的 tile 与数据格式。
  - 前提：读完本课的 Ch 9、Ch 12、Ch 19、Ch 22；知道 shared memory 与 warp 的基本用法。
- **[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)** — Dao et al., NeurIPS 2022
  - 读哪里：Section 3 的 tiling 与 online softmax、Section 4 的 IO 复杂度分析。
  - 学到什么：本里程碑 4 的 tiled/online 思路就是这篇的简化版；它解释了为什么“不物化 score”能把长序列的显存从 O(S²) 降到 O(S)。
  - 前提：理解 attention 的 QKᵀ/softmax/PV 三段计算。
- **[Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)** — Milakov & Gimelshein, 2018
  - 读哪里：第 2–3 节的 online max/sum 更新公式。
  - 学到什么：`m`、`l`、`alpha` 的推导；为什么分块 softmax 与一次性 softmax 在数学上等价。
  - 前提：知道 softmax 的数值稳定性问题。
- **[Layer Normalization](https://arxiv.org/abs/1607.06450)** — Ba, Kiros, Hinton, 2016
  - 读哪里：第 2 节的定义与第 3 节的训练稳定性讨论。
  - 学到什么：LayerNorm 的均值/方差、`gamma/beta` 的作用，以及它和 batch norm 的区别。
  - 前提：读完本里程碑 3。
- **[CUDA C++ Programming Guide, “WMMA” 与 “Asynchronous Data Copies”](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)**
  - 读哪里：WMMA 的 fragment 布局与 `load_matrix_sync`；`cp.async` 的 commit/wait 语义。
  - 学到什么：Tensor Core 版 attention/conv 的 guided 部分需要哪些 API 与硬件；本机 sm_61 为什么跑不了。
  - 前提：有 sm_70+ 或 sm_80+ 的实验环境；本机只能读文档与做静态检查。

> 到这里，Part IV 的并发、动态并行、性能归因与深度学习算子已经串成一条线。下一步回到课程地图，挑一个方向继续深入：编译器映射、性能工程面试，或者在你自己的项目里复现这套测量框架。
→ [返回课程地图](./README.md)
