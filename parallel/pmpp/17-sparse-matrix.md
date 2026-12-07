# Ch 17 — 稀疏矩阵：COO/CSR/ELL、SpMV 与负载均衡

> **目标**：理解稀疏矩阵为什么要换存储格式，能根据行长度分布选择 COO、CSR 或 ELL；能写出正确的 CSR SpMV，并用字节账算出它离带宽上限多远；能解释“一个线程一行”在行长不均时为什么会浪费 warp lane，以及 merge-based SpMV 如何把工作量重新切平。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，640 FP32 lane，2 GiB，112.1 GB/s，L2 1 MiB），CUDA 12.4.131。实验在 `/tmp/pmpp-lab/ch17/`：完整程序 `spmv.cu`，核心代码 `spmv_core.cu`；编译命令 `nvcc -O3 -arch=sm_61 -lineinfo spmv_core.cu -o spmv_core`。本章输出为本机实测；并发占用 GPU 时绝对时间会变慢。

---

## 为什么需要这个？

科学计算、图分析和机器学习里的矩阵，绝大多数位置是 0。一个 1024×1024 网格上的五点差分矩阵有 1,048,576 行，每行只有 3–5 个非零元；如果按稠密矩阵存，需要 `2^20 × 2^20 × 4 B = 4 TiB`，而按 CSR 存只要 44 MiB。稠密 SpMV 会把 99.9995% 的带宽花在读取 0 上。

但稀疏也不是免费的。稠密矩阵的每一行长度相同，线程可以整齐地按列扫描；稀疏矩阵每行长度不同，线程的工作量和访存地址都不整齐。SpMV 的算术强度只有约 `2 FLOP / 8 B = 0.25 FLOP/B`，远低于本机 16.6 FLOP/B 的 ridge point，所以它一定是带宽受限；优化目标不是少算几次乘法，而是少读字节、读得合并、让每个 warp 的 lane 都有活干。

这一章用五点差分矩阵把三件事量化：格式的存储账、CSR SpMV 的真实带宽、行长不均对 warp 利用率的影响。

---

## 先建立直觉：矩阵就是一张图

把矩阵的每一行看成一个顶点，每个非零元看成一条有向边：`A[r][c] != 0` 表示从 `r` 到 `c` 有一条边，权重是 `val`。SpMV `y = A x` 就是“每个顶点把自己的值乘上边权，发给邻居，再求和”。

五点差分的二维网格：

```
        (i-1, j)
           │ -1
(i, j-1) ─ 4 ─ (i, j+1)
   -1      │      -1
        (i+1, j)
```

每一行最多 5 个非零元：自己（4）和上下左右（-1）。边界行少一个或两个邻居，所以行长度是 3、4 或 5。这个结构非常规则，适合用 CSR；如果行长度从 3 到 1000 不等（比如社交网络），CSR 的“一个线程一行”就会严重倾斜。

CSR 把矩阵压成三个数组：

```
rowPtr:  0   3   6   9   12        // 第 r 行的非零元在 col/val 的区间 [rowPtr[r], rowPtr[r+1])
col:     1   2   4 | 0   3   5 | 1 2 3 | ...
val:    -1  -1  -1 | -1  -1  -1 | ...
          row 0      row 1
```

`rowPtr` 有 `n+1` 个元素；`col` 和 `val` 各有 `nnz` 个元素。SpMV 的内层循环就是 `for k in [rowPtr[r], rowPtr[r+1]) y[r] += val[k] * x[col[k]]`。

---

## 三种格式：同一个矩阵，三种切法

| 格式 | 存什么 | 每 nnz 字节 | 额外开销 | 适合 | 主要问题 |
|---|---|---:|---|---|---|
| COO | `(row, col, val)` 三元组 | 12 | 无 | 组装阶段、元素可重复 | SpMV 要先排序/分段，否则无法按行求和 |
| CSR | `rowPtr[n+1]`, `col[nnz]`, `val[nnz]` | 8 | `4(n+1)` | 按行 SpMV、行切片 | 行长不均导致线程负载不均 |
| ELL | 按列槽位存 `col`/`val`，每行补到 `maxLen` | 8（含 padding） | `8·n·maxLen` | 行长度接近、访存要合并 | `maxLen` 由最长行决定，偏斜分布浪费巨大 |

三种格式的 ASCII 对照：

```
COO:  row  [0 0 0 1 1 1 2 ...]
      col  [1 2 4 0 3 5 1 ...]
      val  [-1 -1 -1 -1 -1 -1 ...]
            逐元素遍历，写 y 要 atomicAdd 或先分段

CSR:  rowPtr [0 3 6 9 ...]
      col    [1 2 4 | 0 3 5 | ...]
      val    [-1 -1 -1 | -1 -1 -1 | ...]
            一行一个连续区间，天然适合“一个线程/一行”

ELL:  slot0  slot1  slot2  slot3  slot4
      row0: c1 c2 c4  *  *
      row1: c0 c3 c5  *  *
      row2: c1 c2 c3 c4 *
            按 slot 跨行读，地址连续；* 是 padding
```

五点差分的 CSR 存储（本机实测）：

```
rows=1048576, nnz=5238784, avg row=4.996
rowPtr=4194308 B, col=20955136 B, val=20955136 B, total=43.97 MiB
row-length histogram: len3=4 len4=4088 len5=1044484
```

`len3=4` 是四个角，`len4=4088` 是四条边上的非角点，`len5=1,044,484` 是内部点。这个分布非常均匀，所以“一个线程一行”在本例里几乎不浪费 lane；换成幂律图，结论会完全不同。

---

## 底层机制：CSR SpMV 的字节账与访存

SpMV 的逻辑流量：

```
读 rowPtr:  4(n+1) B     （每个线程读两个边界，实际会被 cache 合并）
读 col:     4·nnz B
读 val:     4·nnz B
读 x:       4·n B        （邻居值，可能被 L2 复用）
写 y:       4·n B
```

主项是 `8·nnz`。本例 `nnz=5,238,784`，所以 `8·nnz ≈ 41.9 MB`，加 x/y 约 8.4 MB，总逻辑流量约 48 MB。实测 0.6054 ms，有效带宽 `47.97 MiB / 0.6054 ms ≈ 83.1 GB/s`，是本机 112.1 GB/s 的约 74%（同目录完整 `spmv.cu` 另一轮为 0.5965 ms / 84.3 GB/s）。剩下的差距来自：

1. **行首地址不整齐**：warp 内 32 个线程处理 32 行，每行的 `rowPtr[r]` 不同，`col[k]` 的起始地址不连续。即使每行内部是顺序读，跨 lane 的 32 个起点也会被拆成多个 128 B 事务。
2. **x 的间接访问**：`x[col[k]]` 的地址由 `col` 决定，五点差分里邻居索引有局部性，L2 能接住一部分；随机稀疏矩阵就没有这个便宜。
3. **rowPtr 的重复读**：每个线程读 `rowPtr[r]` 和 `rowPtr[r+1]`，相邻线程会重复读同一个边界；L1/L2 能合并，但它仍然占指令和事务。

一个容易犯的错是拿“逻辑字节 / 时间”当 DRAM 带宽。小矩阵（比如 128×128 网格，稀疏部分 700 KiB）整个装进 1 MiB L2，测到 133 GB/s 也不奇怪；这不是 DRAM 突破了 112.1 GB/s，而是数据在 L2 里。报带宽时必须说明数据规模和工作集。

---

## 实验：生成 5 点差分矩阵并跑 CSR SpMV

矩阵生成规则：`H=W=1024`，行号 `r = i*W + j`；对角线放 `4`，上/下/左/右存在时放 `-1`。这样 `rows=2^20`，`nnz=5,238,784`。host 侧先用同样的规则算一遍 CPU 参考值，再和 GPU 结果逐元素对拍。

核心 kernel 只有十几行：

```cuda
__global__ void spmv_csr(const int* rowPtr, const int* col,
                         const float* val, const float* x,
                         float* y, int rows) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float s = 0.f;
  for (int k = rowPtr[r]; k < rowPtr[r + 1]; ++k)
    s += val[k] * x[col[k]];
  y[r] = s;
}
```

核心实验代码在下面的 details 里，包含小矩阵对拍（1×1、2×2、3×5）、主矩阵对拍、计时、行长直方图和 warp 利用率模型；稠密对照由另一段基准单独跑。

<details>
<summary>点开核心实验代码（spmv_core.cu）</summary>

```cuda
// Ch17 experiment: 5-point stencil as CSR sparse matrix, SpMV
// Build: nvcc -O3 -arch=sm_61 -lineinfo spmv_core.cu -o spmv_core
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#define CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while(0)
struct CSR {
  int rows = 0, cols = 0;
  long long nnz = 0;
  std::vector<int> rowPtr, col;
  std::vector<float> val;
};
// Row-major H x W grid, 5-point Laplacian: diag 4, four neighbors -1.
CSR build_5point(int H, int W) {
  CSR A; A.rows = H * W; A.cols = H * W;
  A.rowPtr.resize(A.rows + 1);
  A.rowPtr[0] = 0;
  for (int r = 0; r < A.rows; ++r) {
    int i = r / W, j = r % W;
    int cnt = 1;
    if (i > 0) ++cnt;
    if (i + 1 < H) ++cnt;
    if (j > 0) ++cnt;
    if (j + 1 < W) ++cnt;
    A.rowPtr[r + 1] = A.rowPtr[r] + cnt;
  }
  A.nnz = A.rowPtr[A.rows];
  A.col.reserve(A.nnz); A.val.reserve(A.nnz);
  for (int r = 0; r < A.rows; ++r) {
    int i = r / W, j = r % W;
    if (i > 0)      { A.col.push_back(r - W); A.val.push_back(-1.f); }
    if (j > 0)      { A.col.push_back(r - 1); A.val.push_back(-1.f); }
    A.col.push_back(r); A.val.push_back(4.f);
    if (j + 1 < W)  { A.col.push_back(r + 1); A.val.push_back(-1.f); }
    if (i + 1 < H)  { A.col.push_back(r + W); A.val.push_back(-1.f); }
  }
  return A;
}
static void cpu_spmv(const CSR& A, const std::vector<float>& x, std::vector<float>& y) {
  y.assign(A.rows, 0.f);
  for (int r = 0; r < A.rows; ++r) {
    float s = 0.f;
    for (int k = A.rowPtr[r]; k < A.rowPtr[r + 1]; ++k) s += A.val[k] * x[A.col[k]];
    y[r] = s;
  }
}
__global__ void spmv_csr(const int* __restrict__ rowPtr, const int* __restrict__ col,
                         const float* __restrict__ val, const float* __restrict__ x,
                         float* __restrict__ y, int rows) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float s = 0.f;
  for (int k = rowPtr[r]; k < rowPtr[r + 1]; ++k) s += val[k] * x[col[k]];
  y[r] = s;
}
__global__ void spmv_dense_warp(const float* __restrict__ A, const float* __restrict__ x,
                                float* __restrict__ y, int n) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp >= n) return;
  const float* row = A + (long long)warp * n;
  float s = 0.f;
  for (int c = lane; c < n; c += 32) s += row[c] * x[c];
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
  if (lane == 0) y[warp] = s;
}
static bool verify(const CSR& A, const std::vector<float>& x, const std::vector<float>& ref,
                   const std::vector<float>& got, const char* tag) {
  double maxerr = 0.0;
  for (int r = 0; r < A.rows; ++r) maxerr = std::max(maxerr, (double)fabs(got[r] - ref[r]));
  printf("  %-18s rows=%-8d nnz=%-9lld max_abs_err=%.3e %s\n",
         tag, A.rows, A.nnz, maxerr, maxerr < 1e-4 ? "OK" : "FAIL");
  return maxerr < 1e-4;
}
static float bench_csr(const CSR& A, const std::vector<float>& hx,
                       int iters, float* ms_out) {
  int *dr, *dc; float *dv, *dx, *dy;
  CHECK(cudaMalloc(&dr, (A.rows + 1) * sizeof(int)));
  CHECK(cudaMalloc(&dc, A.nnz * sizeof(int)));
  CHECK(cudaMalloc(&dv, A.nnz * sizeof(float)));
  CHECK(cudaMalloc(&dx, A.cols * sizeof(float)));
  CHECK(cudaMalloc(&dy, A.rows * sizeof(float)));
  CHECK(cudaMemcpy(dr, A.rowPtr.data(), (A.rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dc, A.col.data(), A.nnz * sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dv, A.val.data(), A.nnz * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dx, hx.data(), A.cols * sizeof(float), cudaMemcpyHostToDevice));
  int block = 256, grid = (A.rows + block - 1) / block;
  for (int i = 0; i < 3; ++i) spmv_csr<<<grid, block>>>(dr, dc, dv, dx, dy, A.rows);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int i = 0; i < iters; ++i) spmv_csr<<<grid, block>>>(dr, dc, dv, dx, dy, A.rows);
  cudaEventRecord(e1); cudaEventSynchronize(e1);
  float ms; cudaEventElapsedTime(&ms, e0, e1); ms /= iters;
  cudaFree(dr); cudaFree(dc); cudaFree(dv); cudaFree(dx); cudaFree(dy);
  *ms_out = ms;
  return ms;
}
int main() {
  cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p, 0));
  printf("device: %s sm_%d%d SMs=%d\n", p.name, p.major, p.minor, p.multiProcessorCount);
  // small correctness cases, including non-square
  for (std::pair<int,int> hw : {std::pair<int,int>{1,1}, std::pair<int,int>{2,2}, std::pair<int,int>{3,5}}) {
    CSR A = build_5point(hw.first, hw.second);
  std::vector<float> x(A.cols);
    for (int i = 0; i < A.cols; ++i) x[i] = (float)(i % 7) - 3.f;
    std::vector<float> ref; cpu_spmv(A, x, ref);
    int *dr, *dc; float *dv, *dx, *dy;
    CHECK(cudaMalloc(&dr, (A.rows + 1) * sizeof(int))); CHECK(cudaMalloc(&dc, A.nnz * sizeof(int)));
    CHECK(cudaMalloc(&dv, A.nnz * sizeof(float))); CHECK(cudaMalloc(&dx, A.cols * sizeof(float)));
    CHECK(cudaMalloc(&dy, A.rows * sizeof(float)));
    CHECK(cudaMemcpy(dr, A.rowPtr.data(), (A.rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dc, A.col.data(), A.nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dv, A.val.data(), A.nnz * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, x.data(), A.cols * sizeof(float), cudaMemcpyHostToDevice));
    spmv_csr<<<(A.rows + 255) / 256, 256>>>(dr, dc, dv, dx, dy, A.rows);
    std::vector<float> got(A.rows); CHECK(cudaMemcpy(got.data(), dy, A.rows * sizeof(float), cudaMemcpyDeviceToHost));
    char tag[64]; snprintf(tag, sizeof(tag), "%dx%d", hw.first, hw.second);
    verify(A, x, ref, got, tag);
    cudaFree(dr); cudaFree(dc); cudaFree(dv); cudaFree(dx); cudaFree(dy);
  }
  // main: 1024 x 1024 grid => 2^20 rows
  const int H = 1024, W = 1024;
  CSR A = build_5point(H, W);
  printf("\n[matrix] %dx%d grid, rows=%d (2^%d), nnz=%lld, avg row=%.3f\n",
         H, W, A.rows, (int)lround(log2(A.rows)), A.nnz, (double)A.nnz / A.rows);
  int lenHist[8] = {0};
  for (int r = 0; r < A.rows; ++r) lenHist[A.rowPtr[r + 1] - A.rowPtr[r]]++;
  printf("  row-length histogram: ");
  for (int l = 0; l < 8; ++l) if (lenHist[l]) printf("len%d=%d ", l, lenHist[l]);
  printf("\n  storage: rowPtr=%zu B, col=%zu B, val=%zu B, total=%.2f MiB\n",
         A.rowPtr.size() * 4, A.col.size() * 4, A.val.size() * 4,
         (A.rowPtr.size() * 4 + A.col.size() * 4 + A.val.size() * 4) / 1048576.0);
  auto warp_util = [](const std::vector<int>& lens) {
    double work = 0.0, slots = 0.0;
    for (size_t r = 0; r < lens.size(); r += 32) {
      int mx = 0, sum = 0;
      for (size_t k = r; k < std::min(lens.size(), r + 32); ++k) { mx = std::max(mx, lens[k]); sum += lens[k]; }
      work += sum; slots += 32.0 * mx;
    }
    return work / slots;
  };
  std::vector<int> lens(A.rows);
  for (int r = 0; r < A.rows; ++r) lens[r] = A.rowPtr[r + 1] - A.rowPtr[r];
  std::vector<int> skew(A.rows);
  for (int r = 0; r < A.rows; ++r)
    skew[r] = 1 + (int)((((unsigned)r * 2654435761u) >> 16) % 64);
  printf("  warp lane utilization (model): 5-point=%.3f  skew(len 1..64)=%.3f\n",
         warp_util(lens), warp_util(skew));
  std::vector<float> x(A.cols);
  for (int i = 0; i < A.cols; ++i) x[i] = sinf(i * 0.001f);
  std::vector<float> ref; cpu_spmv(A, x, ref);
  // correctness at scale
  {
    int *dr, *dc; float *dv, *dx, *dy;
    CHECK(cudaMalloc(&dr, (A.rows + 1) * sizeof(int))); CHECK(cudaMalloc(&dc, A.nnz * sizeof(int)));
    CHECK(cudaMalloc(&dv, A.nnz * sizeof(float))); CHECK(cudaMalloc(&dx, A.cols * sizeof(float)));
    CHECK(cudaMalloc(&dy, A.rows * sizeof(float)));
    CHECK(cudaMemcpy(dr, A.rowPtr.data(), (A.rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dc, A.col.data(), A.nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dv, A.val.data(), A.nnz * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, x.data(), A.cols * sizeof(float), cudaMemcpyHostToDevice));
    spmv_csr<<<(A.rows + 255) / 256, 256>>>(dr, dc, dv, dx, dy, A.rows);
    std::vector<float> got(A.rows); CHECK(cudaMemcpy(got.data(), dy, A.rows * sizeof(float), cudaMemcpyDeviceToHost));
    verify(A, x, ref, got, "1024x1024");
    cudaFree(dr); cudaFree(dc); cudaFree(dv); cudaFree(dx); cudaFree(dy);
  }
  float ms; bench_csr(A, x, 30, &ms);
  double bytes = (double)A.nnz * 8.0 + (double)A.rows * 4.0 * 2.0;
  printf("\n[csr spmv] %.4f ms  logical bytes=%.2f MiB  effective=%.1f GB/s\n",
         ms, bytes / 1048576.0, bytes / ms / 1e6);
  double denseBytes = (double)A.rows * A.rows * 4.0;
  printf("  dense equivalent: %.2f TiB, at 112.1 GB/s one SpMV reads %.1f s (estimate)\n",
         denseBytes / 1099511627776.0, denseBytes / 112.1e9);
  return 0;
}
```

</details>

本机输出（`/tmp/pmpp-lab/ch17/core.log`，GPU 空闲窗口；稠密对照数字来自同目录完整 `spmv.cu` 的另一轮）：

```
device: NVIDIA GeForce GTX 1050 sm_61 SMs=5
  1x1                rows=1        nnz=1         max_abs_err=0.000e+00 OK
  2x2                rows=4        nnz=12        max_abs_err=0.000e+00 OK
  3x5                rows=15       nnz=59        max_abs_err=0.000e+00 OK

[matrix] 1024x1024 grid, rows=1048576 (2^20), nnz=5238784, avg row=4.996
  row-length histogram: len3=4 len4=4088 len5=1044484 
  storage: rowPtr=4194308 B, col=20955136 B, val=20955136 B, total=43.97 MiB
  warp lane utilization (model): 5-point=1.000  skew(len 1..64)=0.520
  1024x1024          rows=1048576  nnz=5238784   max_abs_err=0.000e+00 OK

[csr spmv] 0.6054 ms  logical bytes=47.97 MiB  effective=83.1 GB/s
  dense equivalent: 4.00 TiB, at 112.1 GB/s one SpMV reads 39.2 s (estimate)
```

连续跑三次，CSR SpMV 在 0.597–0.633 ms 之间（并发窗口会到 1.3 ms）；`compute-sanitizer --tool memcheck` 报 `0 errors`。

---

## 行长不均：warp 利用率为什么会掉

“一个线程一行”的映射很自然，但它把行的长度变成了线程的工作量。一个 warp 有 32 个 lane，只要有一个 lane 的行很长，整个 warp 就要等它做完；其他 lane 在后面的迭代里空转。

```
行长度： lane0=64, lane1=48, lane2=32, ..., lane31=4
时间 →
lane0  ████████████████████████████████████████████████████████████████
lane1  ████████████████████████████████████████████████
lane2  ████████████████████████████████
...
lane31 ████
       └── 所有 lane 一起发令，但只有长行的 lane 还在跑 ──┘
```

用“有效工作量 / 分配给 warp 的槽位”估算 lane 利用率：把 32 行分成一组，组内最长行是 `Lmax`，总非零元是 `sum(len)`，则

```
utilization ≈ sum(len) / (32 × Lmax)
```

本例五点差分：组内 `Lmax=5`，`sum≈160`，利用率 `1.000`。把行长度换成 1..64 的偏斜分布：`sum≈32×32.5`，`Lmax≈64`，利用率降到 `0.520`；也就是说，一半的 lane 槽位在等人的时候是空的。这个模型不考虑 cache 和指令级并行，但足以解释为什么“相同 nnz、相同字节数”的矩阵，SpMV 时间可以差一倍。

行长度不均还影响合并访存。短行让 warp 里每个 lane 只读几个元素，32 个 lane 的起始地址分散在 `col` 的不同位置；长行让一个 lane 连续读很多元素，但其他 lane 已经结束，内存事务的并行度下降。CSR 把“行内连续”给了单个线程，却没有把“跨线程连续”还给 warp。

---

## 稠密对照：4 TiB 不是可跑的基准

主矩阵的稠密等价是 `2^20 × 2^20` 的 `float` 矩阵，4.00 TiB；本机 2 GiB 显存连一行都放不下。按 112.1 GB/s 算，读一遍就要约 39.2 s，这还是一点计算都不做、完美合并的下界。所以“拿稠密 SpMV 和稀疏 SpMV 在 2^20 上对比”不是一个可跑的实验，只能做存储账。

可跑的对照是缩到 `n=16384`（128×128 网格）的同一五点算子：稠密矩阵 1.00 GiB，稀疏 CSR 只存 700 KiB。本机结果：

| 版本 | 时间 | 逻辑字节 | 有效带宽 | 说明 |
|---|---:|---:|---:|---|
| 稠密 warp-per-row | 11.4953 ms | 1024 MiB | 93.4 GB/s | 每行 16384 个 float，必须全部读 |
| 稀疏 CSR | 0.0059 ms | 764 KiB | 133.3 GB/s | 工作集在 1 MiB L2 内，带宽数字不能当 DRAM |
| 存储比 | — | — | — | 稠密/稀疏 = 1498× |

这个对照说明两件事：稀疏格式省的是**存储和流量**，不是“算得更快”；当矩阵小到能进 L2 时，稀疏版本的“有效带宽”会超过 DRAM 峰值，这是缓存效应，不是硬件突破。

---

## 负载均衡：从 row-based 到 merge-based

row-based SpMV 的工作单元是“一行”，工作量是行长度。merge-based SpMV 把工作单元改成“固定数量的非零元”：

```
rowPtr:  0    3    6    9    12
nnz 位置: 0 1 2 | 3 4 5 | 6 7 8 | 9 10 11
chunk:   [0 1 2 3][4 5 6 7][8 9 10 11]   // 每个线程固定 4 个 nnz
          └─ 跨行边界，需要 merge 找行号 ─┘
```

把 `rowPtr` 看成有序的“行边界”，把 chunk 边界看成另一个有序序列；两个序列做 merge，就能知道每个 nnz 属于哪一行。每个线程处理固定数量的 nnz，warp 内工作量接近相等；行内连续读 `col/val`，跨行时用原子或分段归约写 `y`。代价是：

1. 每个 chunk 要做一次 merge/二分查找，定位起始行；
2. 一个 chunk 可能跨多行，写 `y` 需要 `atomicAdd` 或先做 segmented reduction；
3. 行边界和 chunk 边界的分布决定 merge 的复杂度。

Bell & Garland 比较了 row-based、ELL、HYB 等格式；Merrill & Garland 把 merge-path 做成高吞吐的 GPU 实现。核心结论不是“merge 一定最快”，而是：**当行长度方差大时，按 nnz 切工作比按行切工作更稳**。五点差分行长几乎相同，row-based 已经接近最优；社交图、有限元、幂律矩阵才需要 merge-based。

---

## 对比与取舍

| 方案 | 负载均衡 | 合并访存 | 额外开销 | 适用 |
|---|---|---|---|---|
| row-based CSR | 差（行长不均时） | 行内好、跨 lane 差 | 低 | 行长度接近，如结构化网格 |
| warp-per-row | 中（长行好） | 行内好 | 短行浪费 lane | 长行、规则矩阵 |
| ELL | 好（按 slot 同步） | 好（跨行连续） | padding 可能爆炸 | 行长度接近且 `maxLen` 小 |
| merge-based | 好（按 nnz 切） | 好 | merge + 原子 | 行长度方差大 |
| 稠密 | 完美 | 完美 | 存储/流量 | 稠密或小到能进 cache |

选择顺序可以记成三问：

1. 矩阵有多稀疏？如果非零率接近一半，稠密/分块稠密可能更划算；CSR 的 `col` 索引和行指针不是免费的。
2. 行长度方差大不大？方差小用 CSR/ ELL；方差大用 merge-based 或 HYB（ELL 存常规行，COO 存超长行）。
3. 工作集能不能进 L2？能进 L2 时，带宽数字会“虚高”，优化重点变成减少指令和原子，而不是减少 DRAM 字节。

---

## 踩雷集锦

### 1. “稀疏一定比稠密快”

**错误直觉**：非零元少，SpMV 就一定快。

**正确认识**：CSR 每个 nnz 要读 `col` 和 `val` 共 8 B，稠密每个元素只读 4 B。非零率接近一半（忽略行指针开销）时，CSR 读的字节可能比稠密还多，还要加行指针和间接寻址。稀疏格式赢在**存储**和**流量**，不是赢在指令数。

### 2. “一个线程一行，简单又均匀”

**错误直觉**：每行一个线程，线程数就是行数，看起来很整齐。

**正确认识**：线程数整齐不等于工作量整齐。行长 3 和行长 1000 的线程在同一个 warp 里，短行线程早就结束，长行线程还在循环；warp 的 lane 利用率由最长行决定。本例五点差分利用率 1.000，偏斜分布只有 0.520。

### 3. “col 数组是连续的，所以访存一定合并”

**错误直觉**：`col[k]` 在行内连续，warp 里的 32 个线程应该能合并成一个大事务。

**正确认识**：行内连续只对**一个线程**成立；warp 里 32 个线程各自从不同的 `rowPtr[r]` 开始，32 个起点分散在 `col` 数组里。合并访存要求“同一 warp 的 lane 访问相邻地址”，CSR 的行优先布局不保证这一点。

### 4. “ELL 对所有稀疏矩阵都好”

**错误直觉**：ELL 按 slot 存，跨行访存连续，应该比 CSR 快。

**正确认识**：ELL 的每一行都补到 `maxLen`。如果矩阵有一行长度 10,000，其他行长度 5，ELL 要存 `n × 10,000` 个槽位，padding 能把显存吃光。ELL 适合行长度接近的矩阵；偏斜分布要用 HYB 或 merge-based。

### 5. “SpMV 是计算受限，应该优化乘法”

**错误直觉**：SpMV 每行做很多乘加，应该像 GEMM 一样优化计算。

**正确认识**：SpMV 的算术强度约 `2 FLOP / 8 B = 0.25 FLOP/B`，远低于本机 16.6 FLOP/B 的 ridge point，是彻底的带宽受限。优化方向是减少字节、提高合并度、平衡负载；把 `val[k] * x[col[k]]` 改成 FMA 不会改变瓶颈。

---

## 进阶：再往深一层

1. **BSR（block CSR）**：把矩阵切成 `b×b` 的小块，每个块用一个稠密子矩阵存。它减少 `col` 索引的数量，提高每个字节的浮点运算；适合有限元和结构化网格。代价是块内 0 也被存。
2. **SpMM（多向量）**：`Y = A X`，`X` 有 `k` 列。每读一次 `A` 的非零元，可以做 `k` 次乘加，算术强度随 `k` 上升；当 `k` 足够大时，SpMM 会从带宽受限转向计算受限。这是稀疏深度学习里 `k` 很小、仍然带宽受限的原因。
3. **矩阵重排序**：用 reverse Cuthill-McKee 或 METIS 重排行列，减少 `x[col[k]]` 的随机访问，让邻居落在相邻 cache line。重排序不改变非零元数量，但会改变访存局部性。
4. **混合精度**：`val` 用 FP16/BF16，`x/y` 用 FP32，减少一半 `val` 流量；但 SpMV 的精度对迭代求解器很敏感，必须做误差分析。
5. **生产库**：cuSPARSE 的 `cusparseSpMV` 支持 COO/CSR/BSR 和多种算法；SuiteSparse 提供真实矩阵集。先用库跑出基线，再决定是否手写专用 kernel。

---

## 动手练习

1. 把五点差分改成七点（三维 `64×64×64` 网格），重算 `nnz`、存储和逻辑字节；预测 SpMV 时间，再实测验证。
2. 把 `col` 的类型从 `int` 改成 `int16_t`（`nnz < 32767` 的小矩阵），观察存储和带宽变化；讨论什么时候可以用窄索引。
3. 实现一个 warp-per-row 的 CSR SpMV，在五点差分和偏斜矩阵上各跑一次；解释为什么它在长行上可能更快、在短行上更慢。
4. 用 `cusparseSpMV` 跑同一个矩阵，和手写 kernel 对比；记录 cuSPARSE 选择的算法和你的差异。
5. 构造一个行长度 1..64 的随机稀疏矩阵，计算它的 warp 利用率模型，并实测 row-based SpMV 的 GB/s；解释为什么“字节数相同”但时间不同。

---

## 本章重点整理

- 五点差分 `1024×1024` 网格：`rows=2^20`，`nnz=5,238,784`，CSR 存储 43.97 MiB；稠密等价 4 TiB。
- CSR SpMV 实测 0.6054 ms（另一轮 0.5965 ms），逻辑流量 47.97 MiB，有效带宽 83.1 GB/s，约为本机峰值的 74%。
- SpMV 算术强度约 0.25 FLOP/B，是带宽受限；优化目标是字节、合并和负载，不是乘法。
- 行长不均会让“一个线程一行”的 warp lane 利用率下降；五点差分 1.000，偏斜 1..64 分布 0.520。
- merge-based SpMV 按 nnz 切工作，负载更稳，代价是 merge 查找和跨行写 `y` 的原子/分段归约。
- 稠密对照必须在能放下的规模上做；2^20 行的稠密矩阵是 4 TiB，只能做存储账，不能假装跑过。

## 自我检核

- [ ] 能画出 CSR 的三个数组，并写出 `rowPtr`、`col`、`val` 的长度关系。
- [ ] 能根据 `rows`、`nnz`、`sizeof(int)`、`sizeof(float)` 手算 CSR 的存储字节。
- [ ] 能解释为什么 SpMV 是带宽受限，以及为什么“减少 FLOP”不是主要优化方向。
- [ ] 能用一个 32 行的例子算出 warp lane 利用率，并解释行长不均的代价。
- [ ] 能说出 ELL 在什么分布下会爆炸，以及 HYB/merge-based 如何补救。
- [ ] 能解释稠密对照为什么不能在主矩阵规模上直接跑。

## 延伸阅读

- **PMPP 4th ed., Chapter 14 “Sparse Matrix Computation”**
  - 读什么：14.1–14.4 节，COO/CSR/ELL 的存储与 SpMV 映射，以及 row-based 的负载问题。
  - 学到什么：原书如何从存储格式推到 kernel 结构；本章用五点差分补了本机字节账。
  - 前提：读完 Ch 6 的内存层次与 Ch 7 的 roofline。
- **Bell & Garland, “Implementing Sparse Matrix-Vector Multiplication on Throughput-Oriented Processors”** — SC 2009
  - 读什么：row-based、ELL、HYB、merge-based 的对比实验。
  - 学到什么：为什么“按行分”在偏斜矩阵上会输；merge-based 的原始动机。
  - 前提：理解 CSR 与 warp 执行模型。
- **Merrill & Garland, “Merge-based Parallel Sparse Matrix-Vector Multiplication”** — SC 2016
  - 读什么：merge-path 的无分支实现、工作切分和边界处理。
  - 学到什么：如何把“按 nnz 切”做成高吞吐 kernel；与本章的 merge 示意图对应。
  - 前提：能读 GPU kernel 的并行归约与扫描代码。
- **Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed.**
  - 读什么：第 3 章的稀疏存储格式，以及后续 Krylov 方法章节里的 SpMV。
  - 学到什么：CSR/COO/ELL 在数值线性代数里的标准定义；SpMV 为什么是迭代求解的核心。
  - 前提：线性代数基础。
- **[SuiteSparse Matrix Collection](https://sparse.tamu.edu/)** — Texas A&M University
  - 读什么：按行长度分布、非零率、对称性挑几个真实矩阵。
  - 学到什么：真实矩阵的偏斜程度远超课本例子；用它们验证你的负载均衡假设。
  - 前提：能读 Matrix Market 格式。

> 稀疏矩阵把“规则网格”变成了“不规则图”。下一章把同一套 CSR 思路用到图上，但图的 frontier 会随层数剧烈变化，负载均衡问题更极端。

→ [Ch 18 图遍历：CSR、frontier 与 direction-optimizing BFS](./18-graph-traversal.md)
