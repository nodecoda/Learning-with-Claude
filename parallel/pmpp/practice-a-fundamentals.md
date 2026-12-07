# 练习 A — 从 vector add 到 tiled matmul：把 Part I 拼起来

> **目标**：独立写出并验证五个 kernel——grid-stride vector add、三种 transpose、tiled matmul——再用 occupancy 与 roofline 手算解释每个性能数字。完成后你手里有一套可复现的小型算子基准，能把“能跑”推进到“知道为什么是这个速度”。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM / 640 FP32 lane / 2 GiB / 112.1 GB/s / 1.86 TFLOP/s FP32 / L2 1 MiB），CUDA 12.4.131。编译命令统一为 `nvcc -O3 -arch=sm_61 -lineinfo`。文内输出均为本机实测；GPU 有约 5–15% 的波动，复现时看趋势与量级。

---

## 背景与动机

Part I 的每一章各讲一个维度：Ch 3 讲 grid-stride 与合并访存，Ch 4 讲二维索引与边界，Ch 5 讲 SM/warp/occupancy，Ch 6 讲 shared memory 与 tiling，Ch 7 讲 bank conflict、ILP 与 roofline，Ch 8 讲浮点误差。分开看每个概念都懂，合起来写一个算子时却容易在坐标、边界和计时上翻车。

这个练习模拟一个真实场景：你要给团队交一个“最小 GPU 算子库”，包含逐元素加法、矩阵转置、矩阵乘法，并附一份能解释性能的短报告。它也是 GPU 岗位 take-home 的常见形状：代码量不大，但评委只看三件事——结果对不对、边界全不全、数字能不能归因。

练习不要求你达到 cuBLAS 的性能。它要求你知道当前实现离硬件上限多远，以及下一步该改什么。

---

## 任务规格

### 文件与构建

在 `/tmp/pmpp-lab/practice-a/` 下创建 `practice_a.cu`，用下面的命令构建：

```bash
nvcc -O3 -arch=sm_61 -lineinfo practice_a.cu -o practice_a -Xptxas -v
./practice_a
```

允许使用 C++ 标准库做主机端分配与参考计算。禁止调用 cuBLAS、cuDNN、Thrust 或任何现成矩阵库；kernel 必须自己写。

参考实现位于 `/tmp/pmpp-lab/practice-a/reference_doc.cu`，与下面 `<details>` 中的代码一致；你可以把它改名为 `practice_a.cu` 后直接构建。

### 数据布局与接口

所有矩阵按行主序（row-major）存储，索引从 0 开始。`A` 是 `M×K`，`B` 是 `K×N`，`C` 是 `M×N`。

| 函数 | 签名 | 约束 |
|---|---|---|
| vector add | `vectorAdd(const float* a, const float* b, float* c, int n)` | `n >= 1`；grid-stride；任意 `n` |
| transpose naive | `transposeNaive(const float* in, float* out, int rows, int cols)` | 任意 `rows, cols >= 1`；输出 `cols×rows` |
| transpose tiled | `transposeTiled(...)` | 32×32 tile；shared `[32][32]` |
| transpose padded | `transposeTiledPad(...)` | 32×32 tile；shared `[32][33]` |
| matmul | `matmulTiled(const float* A, const float* B, float* C, int M, int N, int K)` | 任意 `M,N,K >= 1`；32×32 tile；K 不足补零 |

### 验收标准

1. **正确性**：每个 kernel 与 CPU 参考实现比较。vector add 与 transpose 要求 `maxdiff == 0`；matmul 允许 `maxdiff < 1e-3`（浮点累加顺序不同）。
2. **边界**：必须测试非整除（`n=1000`、`n=1000003`）、非方形（`1×37`、`37×53`、`17×19×23`）、小于一个 tile（`1×1`、`33×65×7`）。
3. **计时**：用 `cudaEvent`，warmup 至少 5 次，取 15 次的中位数；不要用 CPU 墙钟包 launch。
4. **报告**：对 4096×4096 transpose 与 1024³ matmul 给出 GB/s 或 GFLOP/s；对两个 kernel 给出寄存器、shared memory、occupancy 上限；给出本机带宽、FP32 峰值与 ridge point。
5. **资源检查**：编译时加 `-Xptxas -v`，记录寄存器、spill、shared 用量；最后跑一次 `compute-sanitizer --tool memcheck`。

带宽与吞吐的定义要写清楚：

```
vector add:  bytes = 3 × n × 4        （读 a、读 b、写 c）
transpose:   bytes = 2 × rows × cols × 4（读 in、写 out）
matmul:      FLOP  = 2 × M × N × K
```

单位用十进制 GB/s（`1e9` 字节/秒），不要用 GiB/s 混算。

---

## 期望输出

正确性部分（节选，完整 15 行都应为 PASS）：

```
== correctness ==
vectorAdd n=1        maxdiff=0.0e+00 PASS
vectorAdd n=1000     maxdiff=0.0e+00 PASS
vectorAdd n=1000003  maxdiff=0.0e+00 PASS
transpose naive         1x1    maxdiff=0.0e+00 PASS
transpose tiled         1x1    maxdiff=0.0e+00 PASS
transpose tiled+pad     1x1    maxdiff=0.0e+00 PASS
transpose naive         1x37   maxdiff=0.0e+00 PASS
transpose tiled         1x37   maxdiff=0.0e+00 PASS
transpose tiled+pad     1x37   maxdiff=0.0e+00 PASS
transpose naive        37x53   maxdiff=0.0e+00 PASS
transpose tiled        37x53   maxdiff=0.0e+00 PASS
transpose tiled+pad    37x53   maxdiff=0.0e+00 PASS
matmul    1x1   x1    maxdiff=0.0e+00 PASS
matmul   17x19  x23   maxdiff=1.2e-07 PASS
matmul   33x65  x7    maxdiff=8.9e-08 PASS
```

性能部分（一次代表性运行）：

```
== performance ==
vectorAdd n=16777216 maxdiff=0.0e+00 PASS  2.113 ms  95.3 GB/s
transpose naive      4096x4096 maxdiff=0.0e+00 PASS  3.919 ms  34.3 GB/s
transpose tiled      4096x4096 maxdiff=0.0e+00 PASS  3.085 ms  43.5 GB/s
transpose tiled+pad  4096x4096 maxdiff=0.0e+00 PASS  1.637 ms  82.0 GB/s
matmul 1024x1024x1024 maxdiff=4.8e-06 PASS  7.225 ms  297.2 GFLOP/s
transposeTiledPad  regs=8 smem=4224B  limits(t/r/s)=2/8/23  occ=100%
matmulTiled        regs=30 smem=8192B  limits(t/r/s)=2/2/12  occ=100%
BW=112.1 GB/s  FP32=1.862 TFLOP/s  ridge=16.6 FLOP/byte
```

> 这里的 transpose 用练习版配置（naive 32×32 block，tiled 每线程多行），与 Ch 7 的 `03_transpose`（32×4 block）不是同一份实现；绝对数字不可直接对比，但 naive < tiled < padded 的趋势一致。

先别急着对上每一个数字。你需要能解释三件事：

- 为什么 padded transpose 比 tiled 快接近一倍，而 tiled 只比 naive 快约 27%？
- vector add 的 95.3 GB/s 离 112.1 还有 15%，差在哪？
- matmul 的 297.2 GFLOP/s 只有峰值的 16%；它既没到带宽上界，也没到计算上界，瓶颈到底在哪？

---

## 如果你卡住了

1. **先把索引写在纸上，不要直接写代码**。转置的输入是 `in[y*cols+x]`，输出是 `out[x*rows+y]`。tiled 版本为了合并写，会让 `threadIdx.x` 对应输出列、`threadIdx.y` 对应输出行；这时两个边界检查分别该和 `rows` 还是 `cols` 比？用 `1×37` 和 `37×53` 各推一遍。
2. **shared 数组的第二维为什么是 33**。算一下 `tile[tx][ty]` 在 `float tile[32][32]` 下的 bank：地址是 `tx*32+ty`，一个 warp 的 `tx` 从 0 到 31，`(tx*32+ty)%32` 全等于 `ty%32`，32 个 lane 撞在同一 bank。把 stride 改成 33，bank 变成 `(tx*33+ty)%32 = (tx+ty)%32`，就散开了。
3. **matmul 的 K 不是 32 的倍数时，shared tile 必须补零**。`As` 与 `Bs` 的 load 都要有 `k < K` 判断，否则会读进上一轮的旧值或越界；循环次数是 `(K+31)/32`，不是 `K/32`。
4. **occupancy 不是“线程数除以 2048”**。分别算 threads、registers、shared 三个上限，取最小值。1024 线程时 threads 上限是 2；30 个寄存器时 `65536/(30*1024)=2`；8 KiB shared 时 `96KiB/8KiB=12`；所以是 2 个 block，100%。
5. **roofline 的横轴是算术强度，但要区分“算法理论值”和“本实现实际值”**。理想 matmul（A、B 各只读一次）的 AI 约 `2N³/(3N²×4)=N/6`；N=1024 时约 170.7 FLOP/byte，远高于 16.6。但练习里的 TILE=32、1 output/thread 实现，每个 block 仍要读 `2N³/32` 次全局数据，实际 AI 约 `2N³/(2N³/32×4)=8` FLOP/byte，落在 ridge 左侧。实测 297 GFLOP/s 远低于带宽上界 `112.1×8≈896 GFLOP/s`，说明它也不是带宽受限，而是**指令/延迟受限**：每做 1 次 FMA 要读 2 个 shared 值，累加器还有依赖链，发射槽被 LDS 占满。vector add 的 AI 是 `1/12≈0.083`，transpose 是 `1/8=0.125`，都在左侧。

---

## 实现步骤建议

### Step 1：主机 harness 与 vector add

先写 `fill`、`bench`、`maxDiff` 三个工具，再写 grid-stride vector add。测试 `n=1`、`n=1000`、`n=1000003`。这一步的重点不是 kernel，而是把“分配、拷贝、launch、同步、比对、计时”的骨架固定下来；后面三个 kernel 复用同一套骨架。

`grid` 取 `min((n+255)/256, 4096)`。256 线程是 8 个 warp，足以填满 SM 的 warp 槽；4096 只是防止小显卡上 launch 过多 block；grid-stride 保证任意 grid 都正确。

### Step 2：naive transpose

读是合并的：一个 warp 的 32 个 lane 读同一行的 32 个连续 float。写是跨步的：同一 warp 写到 32 个不同行的同一列，每次写落在不同的 128B 行。用 `1×37` 与 `37×53` 验证坐标，不要只用 4096²；方形矩阵会把“行列写反”这类错误完全掩盖。

### Step 3：tiled 与 padded transpose

把 32×32 的输入块读进 shared，同步后再按转置后的顺序写出。写出时让 `threadIdx.x` 对应输出列，保证合并。先跑 `[32][32]`，再改成 `[32][33]`，比较 4096² 的时间。你应该看到 padding 带来的提升远大于 tiling 本身——这正是 bank conflict 的代价。

### Step 4：tiled matmul

每个 block 算 32×32 个输出，沿 K 方向分块。每轮 load 两个 32×32 tile，同步，做 32 次 FMA，再同步。注意 `M/N/K` 三个方向都可能不是 32 的倍数：load 补零，store 判断边界。用 `17×19×23` 和 `33×65×7` 验证，再用 1024³ 测吞吐。

### Step 5：occupancy 与 roofline 报告

用 `cudaFuncGetAttributes` 拿寄存器和 shared，用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 拿实际常驻 block 数；同时手算 threads/regs/smem 三个上限，和 API 对一遍。最后用 `cudaGetDeviceProperties` 算带宽、FP32 峰值、ridge point，把三个 kernel 的 AI 和实测点画在同一张 roofline 图上（纸上画即可）。

---

## 完整参考解答

**写完再看。** 下面的代码就是本机编译运行的那一份，输出与上一节一致。

<details>
<summary>点开参考实现（约 200 行）</summary>

```cuda
// Practice A reference solution (document version). Build:
//   nvcc -O3 -arch=sm_61 -lineinfo reference_doc.cu -o reference_doc -Xptxas -v
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error: %s at line %d\n", cudaGetErrorString(e_), __LINE__); \
  std::exit(1); } } while (0)

static void fill(std::vector<float>& v, unsigned seed) {
  unsigned s = seed;
  for (float& x : v) { s = s * 1664525u + 1013904223u; x = (float)(s >> 8) / 16777216.0f - 0.5f; }
}

template <typename F>
static float bench(F launch, int warmup = 5, int iters = 15) {
  for (int i = 0; i < warmup; ++i) launch();
  CHECK(cudaDeviceSynchronize());
  cudaEvent_t a, b; CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
  std::vector<float> ts;
  for (int i = 0; i < iters; ++i) {
    CHECK(cudaEventRecord(a)); launch(); CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms; CHECK(cudaEventElapsedTime(&ms, a, b)); ts.push_back(ms);
  }
  CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    c[i] = a[i] + b[i];
}

constexpr int TILE = 32;

__global__ void transposeNaive(const float* in, float* out, int rows, int cols) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < cols && y < rows) out[x * rows + y] = in[y * cols + x];
}

__global__ void transposeTiled(const float* in, float* out, int rows, int cols) {
  __shared__ float tile[TILE][TILE];
  int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
  if (x < cols && y < rows) tile[threadIdx.y][threadIdx.x] = in[y * cols + x];
  __syncthreads();
  int xo = blockIdx.y * TILE + threadIdx.x;   // output column
  int yo = blockIdx.x * TILE + threadIdx.y;   // output row
  if (xo < rows && yo < cols) out[yo * rows + xo] = tile[threadIdx.x][threadIdx.y];
}

__global__ void transposeTiledPad(const float* in, float* out, int rows, int cols) {
  __shared__ float tile[TILE][TILE + 1];
  int x = blockIdx.x * TILE + threadIdx.x, y = blockIdx.y * TILE + threadIdx.y;
  if (x < cols && y < rows) tile[threadIdx.y][threadIdx.x] = in[y * cols + x];
  __syncthreads();
  int xo = blockIdx.y * TILE + threadIdx.x;
  int yo = blockIdx.x * TILE + threadIdx.y;
  if (xo < rows && yo < cols) out[yo * rows + xo] = tile[threadIdx.x][threadIdx.y];
}

__global__ void matmulTiled(const float* A, const float* B, float* C, int M, int N, int K) {
  __shared__ float As[TILE][TILE], Bs[TILE][TILE];
  int row = blockIdx.y * TILE + threadIdx.y, col = blockIdx.x * TILE + threadIdx.x;
  float acc = 0.f;
  for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
    int kA = t * TILE + threadIdx.x, kB = t * TILE + threadIdx.y;
    As[threadIdx.y][threadIdx.x] = (row < M && kA < K) ? A[row * K + kA] : 0.f;
    Bs[threadIdx.y][threadIdx.x] = (kB < K && col < N) ? B[kB * N + col] : 0.f;
    __syncthreads();
    for (int i = 0; i < TILE; ++i) acc += As[threadIdx.y][i] * Bs[i][threadIdx.x];
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = acc;
}

static float maxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

static void testVector(int n, bool perf) {
  std::vector<float> A(n), B(n), C(n), R(n);
  fill(A, 1); fill(B, 2);
  for (int i = 0; i < n; ++i) R[i] = A[i] + B[i];
  float *dA, *dB, *dC;
  CHECK(cudaMalloc(&dA, n * 4)); CHECK(cudaMalloc(&dB, n * 4)); CHECK(cudaMalloc(&dC, n * 4));
  CHECK(cudaMemcpy(dA, A.data(), n * 4, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dB, B.data(), n * 4, cudaMemcpyHostToDevice));
  int block = 256, grid = std::min((n + block - 1) / block, 4096);
  auto launch = [&] { vectorAdd<<<grid, block>>>(dA, dB, dC, n); };
  launch(); CHECK(cudaMemcpy(C.data(), dC, n * 4, cudaMemcpyDeviceToHost));
  float md = maxDiff(C, R);
  printf("vectorAdd n=%-8d maxdiff=%.1e %s", n, md, md == 0 ? "PASS" : "FAIL");
  if (perf) {
    float ms = bench(launch);
    printf("  %.3f ms  %.1f GB/s", ms, 12.0 * n / (ms * 1e6));
  }
  printf("\n");
  CHECK(cudaFree(dA)); CHECK(cudaFree(dB)); CHECK(cudaFree(dC));
}

static void cpuTranspose(const std::vector<float>& in, std::vector<float>& out, int rows, int cols) {
  for (int y = 0; y < rows; ++y)
    for (int x = 0; x < cols; ++x) out[x * rows + y] = in[y * cols + x];
}

static void testTranspose(int rows, int cols, bool perf) {
  std::vector<float> in((size_t)rows * cols), out(in.size()), ref(in.size());
  fill(in, 3); cpuTranspose(in, ref, rows, cols);
  float *dIn, *dOut;
  CHECK(cudaMalloc(&dIn, in.size() * 4)); CHECK(cudaMalloc(&dOut, in.size() * 4));
  CHECK(cudaMemcpy(dIn, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
  dim3 block(TILE, TILE), grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
  const char* names[3] = {"naive", "tiled", "tiled+pad"};
  for (int v = 0; v < 3; ++v) {
    auto launch = [&] {
      if (v == 0) transposeNaive<<<grid, block>>>(dIn, dOut, rows, cols);
      else if (v == 1) transposeTiled<<<grid, block>>>(dIn, dOut, rows, cols);
      else transposeTiledPad<<<grid, block>>>(dIn, dOut, rows, cols);
    };
    launch(); CHECK(cudaMemcpy(out.data(), dOut, out.size() * 4, cudaMemcpyDeviceToHost));
    float md = maxDiff(out, ref);
    printf("transpose %-10s %4dx%-4d maxdiff=%.1e %s", names[v], rows, cols, md,
           md == 0 ? "PASS" : "FAIL");
    if (perf) {
      float ms = bench(launch);
      printf("  %.3f ms  %.1f GB/s", ms, 8.0 * rows * cols / (ms * 1e6));
    }
    printf("\n");
  }
  CHECK(cudaFree(dIn)); CHECK(cudaFree(dOut));
}

static void testMatmul(int M, int N, int K, bool perf) {
  std::vector<float> A((size_t)M * K), B((size_t)K * N), C((size_t)M * N), R((size_t)M * N);
  fill(A, 4); fill(B, 5);
  std::fill(R.begin(), R.end(), 0.f);
  for (int i = 0; i < M; ++i)
    for (int k = 0; k < K; ++k) {
      float a = A[i * K + k];
      for (int j = 0; j < N; ++j) R[i * N + j] += a * B[k * N + j];
    }
  float *dA, *dB, *dC;
  CHECK(cudaMalloc(&dA, A.size() * 4)); CHECK(cudaMalloc(&dB, B.size() * 4));
  CHECK(cudaMalloc(&dC, C.size() * 4));
  CHECK(cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dB, B.data(), B.size() * 4, cudaMemcpyHostToDevice));
  dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
  auto launch = [&] { matmulTiled<<<grid, block>>>(dA, dB, dC, M, N, K); };
  launch(); CHECK(cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost));
  float md = maxDiff(C, R);
  printf("matmul %4dx%-4dx%-4d maxdiff=%.1e %s", M, N, K, md, md < 1e-3f ? "PASS" : "FAIL");
  if (perf) {
    float ms = bench(launch);
    printf("  %.3f ms  %.1f GFLOP/s", ms, 2.0 * M * N * K / (ms * 1e6));
  }
  printf("\n");
  CHECK(cudaFree(dA)); CHECK(cudaFree(dB)); CHECK(cudaFree(dC));
}

static void reportOccupancy() {
  cudaDeviceProp p{}; CHECK(cudaGetDeviceProperties(&p, 0));
  const void* fns[2] = {(const void*)transposeTiledPad, (const void*)matmulTiled};
  const char* names[2] = {"transposeTiledPad", "matmulTiled"};
  for (int i = 0; i < 2; ++i) {
    cudaFuncAttributes a{}; CHECK(cudaFuncGetAttributes(&a, fns[i]));
    int nb = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fns[i], 1024, 0));
    int byT = p.maxThreadsPerMultiProcessor / 1024;
    int byR = p.regsPerMultiprocessor / (a.numRegs * 1024);
    int byS = (int)(p.sharedMemPerMultiprocessor / a.sharedSizeBytes);
    printf("%-18s regs=%d smem=%zuB  limits(t/r/s)=%d/%d/%d  occ=%.0f%%\n", names[i],
           a.numRegs, a.sharedSizeBytes, byT, byR, byS,
           100.0 * nb * 1024 / p.maxThreadsPerMultiProcessor);
  }
  double bw = 2.0 * p.memoryClockRate * 1e3 * (p.memoryBusWidth / 8.0);
  double peak = (double)p.multiProcessorCount * 128 * p.clockRate * 1e3 * 2.0;
  printf("BW=%.1f GB/s  FP32=%.3f TFLOP/s  ridge=%.1f FLOP/byte\n",
         bw / 1e9, peak / 1e12, peak / bw);
}

int main() {
  puts("== correctness ==");
  testVector(1, false); testVector(1000, false); testVector(1000003, false);
  testTranspose(1, 1, false); testTranspose(1, 37, false); testTranspose(37, 53, false);
  testMatmul(1, 1, 1, false); testMatmul(17, 19, 23, false); testMatmul(33, 65, 7, false);
  puts("== performance ==");
  testVector(1 << 24, true); testTranspose(4096, 4096, true); testMatmul(1024, 1024, 1024, true);
  reportOccupancy();
  return 0;
}
```

</details>

几个值得注意的设计点：

- **transpose 的边界检查用的是输出维度**。`xo` 是输出列，上限是 `rows`；`yo` 是输出行，上限是 `cols`。方形矩阵下两者相等，所以只有非方形用例能抓住错误。
- **matmul 的 zero-fill 是正确性的一部分**。K 的尾块如果直接读 `A[row*K+kA]`，`kA >= K` 时会读到行外；补零后这些项对结果没有贡献。
- **occupancy 报告同时给手算与 API**。手算让你知道哪个资源是瓶颈；API 验证你没有漏掉架构限制（例如每 block 线程上限、shared 粒度）。
- **性能函数只测一次 `bench`**。如果把 `bench(launch)` 写两次，一次取时间、一次算 GB/s，两个数字来自不同样本，报告会自相矛盾。

---

## 测试用例

| 输入 | 预期输出 | 说明 |
|---|---|---|
| vector add, `n=1` | PASS, maxdiff=0 | 最小规模；grid 只有 1 个 block |
| vector add, `n=1000` | PASS | 不是 256 的倍数，最后一个 block 只有 232 个有效线程，另外 24 个线程在边界外 |
| vector add, `n=1000003` | PASS | 不是 2 的幂，也不是 256 的倍数 |
| transpose `1×1` | PASS | rows=cols=1，tile 边界全空 |
| transpose `1×37` | PASS | 输出 `37×1`；tiled 写只应发生在一列 |
| transpose `37×53` | PASS | 非方形、非 32 倍数；能抓住坐标互换 |
| transpose `4096×4096` | PASS, 约 1.64 ms / 82 GB/s | 性能用例；padded 应明显快于 tiled |
| matmul `1×1×1` | PASS | 最小矩阵；K 尾块只有 1 个有效元素 |
| matmul `17×19×23` | PASS, maxdiff≈1e-7 | 三个维度都不是 32 的倍数 |
| matmul `33×65×7` | PASS | M/N 跨 tile，K 小于一个 tile |
| matmul `1024×1024×1024` | PASS, 约 7.2 ms / 297 GFLOP/s | 性能用例；1 output/thread |
| `n=0` | 调用方应拒绝 | 本练习约定 `n>=1`；`grid=0` 是非法 launch |

表中的时间来自本机一次运行。换机器、换驱动、甚至同一台机器连续跑，都会有 5–15% 的波动；先看相对关系，再看绝对值。

---

## 对比与取舍

| 实现 | 实测 | 相对峰值 | 主要瓶颈 | 下一步 |
|---|---|---|---|---|
| vector add | 2.11 ms / 95.3 GB/s | 85% 带宽 | 读 + 写的总流量；尾部 block | `float4`、减少 launch 上限 |
| transpose naive | 3.92 ms / 34.3 GB/s | 31% 带宽 | 写跨 32 行，coalescing 差 | 先 tiling |
| transpose tiled | 3.09 ms / 43.5 GB/s | 39% 带宽 | shared 列访问的 bank conflict | padding 到 `[32][33]` |
| transpose padded | 1.64 ms / 82.0 GB/s | 73% 带宽 | 仍有一次读 + 一次写 | 64×64 tile、向量化 |
| matmul tiled | 7.23 ms / 297.2 GFLOP/s | 16% FP32 峰值 | 每线程 1 个输出；shared load:FMA ≈ 2:1，指令发射与依赖链受限 | 2×2 / 4×4 register tiling |

这张表是练习的“结论页”：同一个 4096² 转置，三种写法差 2.4×；同一个 1024³ matmul，离峰值还有 6×。数字不是用来背的，是用来决定下一步改什么的。

---

## 踩雷集锦

1. **只用方形矩阵测试 transpose**。我第一次跑 `4096×4096` 全 PASS，换成 `37×53` 立刻出现：

   ```
   transpose tiled        37x53   maxdiff=9.710e-01 FAIL
   transpose tiled+pad    37x53   maxdiff=9.710e-01 FAIL
   ```

   原因是写出时把 `xo < cols && yo < rows` 写反了；方形下 `rows == cols`，错误被完全掩盖。修复是 `xo < rows && yo < cols`，其中 `xo` 是输出列、`yo` 是输出行。这个例子说明：**测试用例的形状比数量重要**。

2. **用 CPU 墙钟包 kernel launch**。`auto t0=now(); kernel<<<...>>>(); auto t1=now();` 量到的是提交命令的时间；kernel 还在跑，CPU 已经走到下一行。必须 `cudaDeviceSynchronize()` 或用 event。

3. **忘记 K 尾块的 zero-fill**。`As`/`Bs` 在 `k >= K` 时保留上一轮的旧值，结果会随 tile 顺序变化；更糟的是 `kA` 可能越界。用 `(kA < K) ? ... : 0.f`，并用 `33×65×7` 这种 K 很小的用例验证。

4. **把 occupancy 等同于“线程数/2048”**。寄存器与 shared 也会限制常驻 block 数。本机 `matmulTiled` 用 30 个寄存器、8 KiB shared、1024 线程，三个上限是 2/2/12，最小是 2；如果寄存器涨到 40，上限会变成 1，occupancy 掉到 50%。

5. **带宽只算读、不算写**。vector add 是读 2 个数组、写 1 个数组，共 `3n×4` 字节；只算读会把 95 GB/s 报成 63 GB/s。transpose 同理，读 + 写各一次。

6. **把 `cudaGetLastError` 当正确性检查**。异步越界不会在 launch 时返回错误；先跑 `compute-sanitizer --tool memcheck`。本练习最终检查为 `ERROR SUMMARY: 0 errors`。

---

## 加分挑战

1. **matmul 2×2 register tiling**：每个线程算 2×2 个输出，复用 `As`/`Bs` 的寄存器值。目标是把 1024³ 从 297 GFLOP/s 推到 500 GFLOP/s 以上；本机 TILE=32 + 2×2 的基线约 605 GFLOP/s，TILE=64 + 4×4 约 970 GFLOP/s。提示：每轮 load 8 个 `As` 和 8 个 `Bs`，做 4 个累加器。
2. **transpose 64×64 tile**：shared 用量变成 `64×65×4=16.25 KiB`，每 block 线程数可以仍是 256（每个线程搬 16 个元素）。比较 32×32 与 64×64 在 4096² 上的差异，并解释为什么 tile 不是越大越好。
3. **vector add 的 float4 版本**：用 `float4` 一次读写 16 字节，n 不是 4 的倍数时用尾部标量循环。看 95 GB/s 能否推到 100 GB/s 以上。
4. **非方形 matmul 扫描**：固定 `M=N=1024`，让 `K` 从 1 到 4096 变化，画 GFLOP/s 曲线；解释 K 很小时为什么吞吐掉下来（tile 填充与 launch 开销）。
5. **用 `cudaOccupancyMaxPotentialBlockSize`** 自动选 block size，和手选的 256/1024 比较；注意它只优化 occupancy，不保证性能最好。

---

## 自我检核

- [ ] 不看代码，能画出 transpose 的输入/输出索引映射，并说清 `xo`、`yo` 各自该和哪个维度比较。
- [ ] 能解释 `[32][33]` 为什么消除 bank conflict；如果 stride 是 34，bank 会怎么分布？
- [ ] 能默写 matmul tiled 的循环结构，并说出两处 `__syncthreads()` 各自防止什么。
- [ ] 拿到一个 kernel，能用 threads/regs/smem 三个上限手算 occupancy，并与 API 结果对上。
- [ ] 能算 vector add、transpose、matmul 的算术强度，并判断各自落在 roofline 的哪一侧。
- [ ] 能解释为什么 297 GFLOP/s 只有峰值的 16%，且既不是带宽受限也不是计算受限，而是指令/延迟受限。
- [ ] 知道 `maxdiff == 0` 与 `maxdiff < 1e-3` 分别适用于什么类型的 kernel，以及为什么。

---

## 延伸阅读

- **PMPP 4th ed., Chapter 5 “Memory Architecture and Data Locality” 与 Chapter 6 “Performance Considerations”**
  - 读什么：5.3–5.5 节（tiling、shared memory、occupancy）与 6.2–6.4 节（coalescing、bank conflict、roofline）。
  - 学到什么：本练习各 kernel 的原始推导；尤其是 tiled matmul 的访存账。
  - 前提：读完本课 Ch 2–6，知道 warp 与 shared memory 的基本语义。
- **CUDA C++ Best Practices Guide, “Memory Optimizations” 与 “Execution Configuration”**
  - 读什么：coalesced access、shared memory bank conflict、occupancy 三节。
  - 学到什么：官方对“怎样算合并”“怎样算 bank conflict”的定义；和本机实测互相印证。
  - 前提：能写基本 CUDA kernel。
- **[Roofline: An Insightful Visual Performance Model](https://dl.acm.org/doi/10.1145/1498765.1498785)** — Williams, Waterman, Patterson, CACM 2009
  - 读什么：第 2–3 节（roofline 构造与例子）。
  - 学到什么：算术强度、ridge point、可达性能上界的严格定义；本练习报告部分的理论依据。
  - 前提：知道 FLOP 与 byte 的换算。
- **[How to Write a Fast Matrix Multiply](https://siboehm.com/articles/22/CUDA-MMM)** — Simon Boehm
  - 读什么：从 naive 到 register tiling、vectorized load 的逐步演进；重点看每一步的实测曲线。
  - 学到什么：297 GFLOP/s 之后下一步该改什么；为什么 2×2 / 4×4 register tiling 能显著提升。
  - 前提：读完本练习的 matmul 部分。

> 练习 A 把 Part I 的“单点技术”拼成了一个能跑、能测、能解释的小系统。下一章进入 Part II 的第一个模式：卷积。你会看到 constant memory 的 broadcast、shared tiling 的 halo，以及一个反直觉的结果——3×3 时 constant 版比 shared 版更快。

→ [Ch 9 卷积：constant memory、cache 与边界](./09-convolution.md)
