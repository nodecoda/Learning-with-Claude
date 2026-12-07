# 练习 B — 四个经典模式：reduction、scan、histogram、sort

> **目标**：把 Ch 9–16 的模式串成一个可复现的小型 GPU 基准套件：用 shared memory 与 warp shuffle 各写一遍 reduction，用 Hillis-Steele 与 Blelloch 各写一遍 scan，用全局原子与私有化各写一遍 histogram，再写一个 bitonic sort。完成后你能对同一组输入给出正确性证据、时间、有效带宽，并解释每个选择在什么条件下会翻车。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，640 FP32 lane，2 GiB，112.1 GB/s），CUDA 12.4.131。全部实验在 `/tmp/pmpp-lab/practice-b/` 编译运行，命令为 `nvcc -O3 -arch=sm_61 -lineinfo patterns.cu -o patterns`。本章输出均为本机实测；GPU 被其他进程占用时绝对时间会变慢，文中数字来自空闲窗口，并给出重复运行的范围。

---

## 为什么需要这个？

Part II 的每个模式都在回答一个不同的问题：reduction 把 N 个值压成 1 个，scan 把 N 个值变成 N 个前缀，histogram 把 N 个值散到 B 个桶，sort 把 N 个值排成有序。它们的代码都不长，但各自压的是不同资源：线程合作、依赖链、原子争用、数据移动。

把四个模式放在同一个练习里，目的不是再抄四遍代码，而是练一种迁移能力：拿到一个新 kernel，先判断它属于哪个模式、瓶颈是同步、原子还是带宽，再决定用 shared memory、warp shuffle、私有化还是多 pass。这个判断比记住某一行 CUDA 语法值钱。

真实场景里这四个模式经常一起出现。一个日志分析管线可能先 `reduction` 算总延迟，再 `scan` 算分位数的桶边界，再 `histogram` 统计错误码，最后 `sort` 输出最慢的请求。每一步的规模、数据分布和正确性要求都不同，优化手段也不能互换。

---

## 先建立直觉：四种“把数据变少/变形”的方式

```
输入 N 个元素
   │
   ├── reduction ──► 1 个值          树形归约，log N 步
   │
   ├── scan ──────► N 个前缀值       依赖前一个输出，不能完全独立
   │
   ├── histogram ─► B 个桶计数       多对一写入，撞同一个桶就争用
   │
   └── sort ──────► N 个有序值       比较并交换，数据在全局来回搬
```

四个模式的“并行度”不一样：

| 模式 | 输出规模 | 主要通信 | 典型瓶颈 | 本练习的对照 |
|---|---|---|---|---|
| reduction | 1 | 树形相加 | 同步 + 尾部的串行 | shared vs warp shuffle |
| scan | N | 前缀依赖 | 同步次数、work efficiency | Hillis-Steele vs Blelloch |
| histogram | B | 原子写同一地址 | 热点桶争用 | 全局原子 vs block 私有 |
| sort | N | 比较交换 | 全局内存往返 | 全局 bitonic（210 pass） |

scan 的每个输出都依赖前面的输入，不能像 reduction 那样把一半线程丢掉；histogram 的写入地址由数据决定，性能取决于分布；sort 的比较次数是 `O(N log²N)`，但真正的成本是每一 pass 都把整个数组读写一遍。

---

## 底层机制：同步、原子与数据移动

reduction 的通信是树形相加，代价是每层一次 block 同步；scan 的通信是前缀依赖，代价是 log T 层同步；histogram 的通信是多对一原子写，代价由热点桶决定；sort 的通信是比较交换，代价是每一 pass 的全局读写。选优化手段前，先判断主要通信是什么。

## 任务规格

实现下面七个 kernel，并写一个能自动对拍的 host 程序：

1. `reduce_shared`：每个 block 用 shared memory 做树形归约，最后每个 block 一次 `atomicAdd`。
2. `reduce_shuffle`：warp 内用 `__shfl_down_sync` 归约，warp 之间用 shared memory 收尾，每个 block 一次 `atomicAdd`。
3. `scan_hillis` / `scan_blelloch`：三层 scan——block 内做 1024 元素的 inclusive scan（Hillis 或 Blelloch），单 block 对 block sums 做 exclusive scan，最后把 offset 加回每个元素。
5. `hist_atomic`：全局 histogram，直接对 `hist[value]` 做 `atomicAdd`。
6. `hist_private`：每个 block 在 shared memory 里开一份 `B` 个桶的私有 histogram，block 结束后再合并到全局。
7. `bitonic_sort`：全局内存版 bitonic sort，要求输入长度补到 2 的幂，用 `+INF` 填充。

输入与验收：

- reduction/scan/sort 用 `float`；histogram 用 `uint32_t`，桶数 `B=256`。
- 所有 kernel 必须处理 `N` 不是 2 的幂的情况；scan 和 sort 允许在 host 侧补零/补 `+INF`，但补的元素不能进入结果。
- reduction 和 scan 必须和 CPU 的 `double` 参考值对拍，报告最大绝对误差。
- histogram 必须和 CPU 计数逐桶对拍，报告 L1 差。
- sort 必须和 `std::sort` 逐元素对拍；计时用 `cudaEvent`，warmup 后取中位数，报告逻辑字节数和 GB/s。
- 每个 kernel 跑 `compute-sanitizer --tool memcheck`；有原子/shared 竞争时再跑 `racecheck`。
- 不允许调用 CUB、Thrust 或 cuRAND；随机数用确定性的 xorshift。

---

## 期望输出范例

先用小输入把语义钉死。下面这些结果可以用纸笔或 CPU 验证：

```
输入：x = [1, 2, 3, 4]
reduction        -> 10
inclusive scan   -> [1, 3, 6, 10]
exclusive scan   -> [0, 1, 3, 6]

输入：histogram values = [0, 1, 1, 3], bins = 4
histogram        -> [1, 2, 0, 1]

输入：sort values = [4, 1, 3, 2]
bitonic sort     -> [1, 2, 3, 4]
```

边界输入：

```
reduction N=0        -> 0
scan N=1, x=[7]      -> [7]
histogram N=0        -> 全 0
sort N=1, x=[5]      -> [5]
sort N=3, x=[3,1,2]  -> 补到 4 个：[3,1,2,+INF] -> [1,2,3]
```

`scan N=1` 的 inclusive 是 `[7]`，exclusive 是 `[0]`；本练习两版最终都输出 inclusive。

---

## 如果你卡住了

1. **reduction 的 shared 版本结果不对**：先确认每个线程的 grid-stride 累加没有越界，再确认 `__syncthreads()` 在每一层树形归约之后都执行了。`if (tid < stride)` 里的线程会写 shared，其他线程必须等它们写完才能进入下一层。
2. **scan 的 block 内结果对了，整体不对**：把三层拆开打印。第一层每个 block 的最后一个元素是不是该 block 的 sum？第二层对 block sums 做的是 inclusive 还是 exclusive？第三层加的是不是 exclusive offset？三者只要有一个语义错，最后就会整体偏移。
3. **Blelloch 的 shared 越界**：Blelloch 不是“每层 `tid < d`”这么简单。上扫的配对索引是 `ai = tid * 2 * stride + stride - 1`，`bi = ai + stride`，并且 `tid < T/(2*stride)`。用 `tid < d` 会把 `ai` 算到数组外；`compute-sanitizer` 会直接报 `Invalid __shared__ read`。
4. **histogram 私有化没有变快**：确认 shared histogram 已清零、合并前有 `__syncthreads()`，并且每个 block 只对全局做 `B` 次原子。桶数远大于线程数时，初始化本身就会成为开销。
5. **bitonic sort 差几个元素**：检查补的是不是 `+INF`、方向位 `(i & k) == 0` 是否正确、每 pass 是否只让 `ixj > i` 的线程交换。

---

## 实作步骤建议

### Step 1：搭好对拍与计时框架

先写 CPU 参考实现和 `CHECK` 宏，保证每个 kernel 跑完都能拿到结果。计时统一用：

计时用 `cudaEventRecord` 包住多次 launch，最后 `cudaEventSynchronize` 再除以 `iters`；不要用 CPU 墙钟包异步 launch。

### Step 2：reduction 两版

先写 shared 版，确认 `N=2^24` 的结果和 CPU 一致；再把 warp 内归约换成 `__shfl_down_sync`。两版使用相同的 grid 和 block，才能把差异归因到“shared memory vs shuffle”。

### Step 3：scan 三层

第一层每个 block 处理 1024 个元素，写出 block sum；第二层用一个 block 对 block sums 做 exclusive scan；第三层把 offset 加回去。先只实现 Hillis 版，跑通 `N=2^20` 和 `N=1000003`，再把 block 内换成 Blelloch。

### Step 4：histogram

先写全局原子版，拿偏斜分布（70% 落在 8 个热点桶）跑一次，观察它有多慢；再加 shared 私有化。两版必须用同一份输入，逐桶对拍。

### Step 5：bitonic sort 与整合

bitonic 先在小 `N=1024` 上验证，再上 `N=2^20`。最后把七个 kernel 放进一个 `main`，统一输出时间、误差和边界结果，并跑 sanitizer。

---

## 完整参考解答

**写完再看！不要偷看**，否则学不到东西。下面的代码就是本机实际编译运行的那一份。

<details>
<summary>点开参考实作（patterns.cu）</summary>

```cuda
// Practice B: reduction / scan / histogram / bitonic sort
// Build: nvcc -O3 -arch=sm_61 -lineinfo patterns.cu -o patterns
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#define CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while(0)
static float ms_between(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0.f; cudaEventElapsedTime(&ms, a, b); return ms;
}
// ---------------- reduction ----------------
__global__ void reduce_shared(const float* __restrict__ x, float* out, int n) {
  __shared__ float s[256];
  int tid = threadIdx.x;
  float sum = 0.f;
  for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x)
    sum += x[i];
  s[tid] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, s[0]);
}
__device__ __forceinline__ float warp_reduce(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}
__global__ void reduce_shuffle(const float* __restrict__ x, float* out, int n) {
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float sum = 0.f;
  for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x)
    sum += x[i];
  sum = warp_reduce(sum);
  __shared__ float warps[8];
  if (lane == 0) warps[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < (blockDim.x >> 5)) ? warps[lane] : 0.f;
    v = warp_reduce(v);
    if (lane == 0) atomicAdd(out, v);
  }
}
// ---------------- scan ----------------
__device__ __forceinline__ void scan_hillis_inclusive(float* s, int tid, int T) {
  for (int off = 1; off < T; off <<= 1) {
    float v = (tid >= off) ? s[tid - off] : 0.f;
    __syncthreads();
    s[tid] += v;
    __syncthreads();
  }
}
__device__ __forceinline__ void scan_blelloch_exclusive(float* s, int tid, int T) {
  for (int stride = 1; stride < T; stride <<= 1) {
    int pairs = T / (2 * stride);
    if (tid < pairs) {
      int ai = tid * 2 * stride + stride - 1, bi = ai + stride;
      s[bi] += s[ai];
    }
    __syncthreads();
  }
  if (tid == 0) s[T - 1] = 0.f;
  __syncthreads();
  for (int stride = T >> 1; stride > 0; stride >>= 1) {
    int pairs = T / (2 * stride);
    if (tid < pairs) {
      int ai = tid * 2 * stride + stride - 1, bi = ai + stride;
      float t = s[ai]; s[ai] = s[bi]; s[bi] += t;
    }
    __syncthreads();
  }
}
template <bool HILLIS>
__global__ void scan_tile(const float* __restrict__ in, float* __restrict__ out,
                          float* __restrict__ blockSums, int n, int T) {
  __shared__ float s[1024];
  int tid = threadIdx.x, b = blockIdx.x;
  int i = b * T + tid;
  float orig = (i < n) ? in[i] : 0.f;
  s[tid] = orig;
  __syncthreads();
  if (HILLIS) scan_hillis_inclusive(s, tid, T);
  else { scan_blelloch_exclusive(s, tid, T); s[tid] += orig; }
  if (i < n) out[i] = s[tid];
  if (tid == T - 1) blockSums[b] = s[T - 1];
}
__global__ void scan_block_sums_exclusive(float* sums, float* offsets, int nb, int T) {
  __shared__ float s[1024];
  int tid = threadIdx.x;
  s[tid] = (tid < nb) ? sums[tid] : 0.f;
  __syncthreads();
  scan_blelloch_exclusive(s, tid, T);
  if (tid < nb) offsets[tid] = s[tid];
}
__global__ void scan_add_offsets(float* out, const float* __restrict__ offsets, int n, int T) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] += offsets[blockIdx.x / (T / blockDim.x)];
}
void run_scan(const float* d_in, float* d_out, float* d_sums, float* d_off, int n,
              bool hillis, int T, cudaEvent_t e0, cudaEvent_t e1, float* ms) {
  int nb = (n + T - 1) / T;
  cudaEventRecord(e0);
  if (hillis) scan_tile<true><<<nb, T>>>(d_in, d_out, d_sums, n, T);
  else        scan_tile<false><<<nb, T>>>(d_in, d_out, d_sums, n, T);
  scan_block_sums_exclusive<<<1, 1024>>>(d_sums, d_off, nb, 1024);
  scan_add_offsets<<<nb, T>>>(d_out, d_off, n, T);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  *ms = ms_between(e0, e1);
}
// ---------------- histogram ----------------
__global__ void hist_atomic(const uint32_t* __restrict__ x, uint32_t* hist, int n, int bins) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    atomicAdd(&hist[x[i] % bins], 1u);
}
__global__ void hist_private(const uint32_t* __restrict__ x, uint32_t* hist, int n, int bins) {
  extern __shared__ uint32_t sh[];
  for (int i = threadIdx.x; i < bins; i += blockDim.x) sh[i] = 0u;
  __syncthreads();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    atomicAdd(&sh[x[i] % bins], 1u);
  __syncthreads();
  for (int i = threadIdx.x; i < bins; i += blockDim.x) {
    if (sh[i]) atomicAdd(&hist[i], sh[i]);
  }
}
// ---------------- bitonic sort ----------------
__global__ void bitonic_pass(float* a, int n, int k, int j) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int ixj = i ^ j;
  if (ixj > i) {
    bool asc = ((i & k) == 0);
    float x = a[i], y = a[ixj];
    if ((x > y) == asc) { a[i] = y; a[ixj] = x; }
  }
}

void bitonic_sort(float* d_a, int n) {
  for (int k = 2; k <= n; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1)
      bitonic_pass<<<(n + 255) / 256, 256>>>(d_a, n, k, j);
}
// ---------------- host helpers ----------------
static uint32_t rng_state = 123456789u;
static uint32_t xorshift() {
  uint32_t x = rng_state; x ^= x << 13; x ^= x >> 17; x ^= x << 5; rng_state = x; return x;
}

int main() {
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  printf("device: ");
  cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p, 0));
  printf("%s sm_%d%d SMs=%d\n", p.name, p.major, p.minor, p.multiProcessorCount);
  // ---------- reduction ----------
  const int NR = 1 << 24;
  std::vector<float> hx(NR);
  double exact = 0.0;
  for (int i = 0; i < NR; ++i) { hx[i] = (float)((i % 17) - 8) * 0.25f; exact += hx[i]; }
  float *dx, *dout; CHECK(cudaMalloc(&dx, NR * sizeof(float)));
  CHECK(cudaMalloc(&dout, sizeof(float)));
  CHECK(cudaMemcpy(dx, hx.data(), NR * sizeof(float), cudaMemcpyHostToDevice));
  printf("\n[reduction] N=%d exact=%.6f\n", NR, exact);
  int grid = 256;
  for (int variant = 0; variant < 2; ++variant) {
    float zero = 0.f; CHECK(cudaMemcpy(dout, &zero, sizeof(float), cudaMemcpyHostToDevice));
    cudaEventRecord(e0);
    if (variant == 0) reduce_shared<<<grid, 256>>>(dx, dout, NR);
    else              reduce_shuffle<<<grid, 256>>>(dx, dout, NR);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float got; CHECK(cudaMemcpy(&got, dout, sizeof(float), cudaMemcpyDeviceToHost));
    printf("  %-13s %7.3f ms  sum=%.6f  rel.err=%.3e  eff=%.1f GB/s\n",
           variant == 0 ? "shared" : "warp_shuffle", ms_between(e0, e1), got,
           fabs((double)got - exact) / fabs(exact), NR * 4.0 / ms_between(e0, e1) / 1e6);
  }
  // non-power-of-two and empty
  for (int n : {1000003, 0}) {
    std::vector<float> h(n); double ex = 0; for (int i = 0; i < n; ++i) { h[i] = 1.0f; ex += 1; }
    float* d; CHECK(cudaMalloc(&d, std::max(n,1) * sizeof(float)));
    if (n) CHECK(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    float zero = 0.f; CHECK(cudaMemcpy(dout, &zero, sizeof(float), cudaMemcpyHostToDevice));
    if (n) reduce_shuffle<<<grid, 256>>>(d, dout, n);
    float got; CHECK(cudaMemcpy(&got, dout, sizeof(float), cudaMemcpyDeviceToHost));
    printf("  edge N=%-8d sum=%.1f expected=%.1f %s\n", n, got, ex, fabs(got - ex) < 1e-3 ? "OK" : "FAIL");
    cudaFree(d);
  }
  cudaFree(dx); cudaFree(dout);
  // ---------- scan ----------
  const int NS = 1 << 20;
  std::vector<float> hs(NS); for (int i = 0; i < NS; ++i) hs[i] = (float)((i % 13) - 6);
  float *din, *doutS, *dsum, *doff;
  CHECK(cudaMalloc(&din, NS * sizeof(float))); CHECK(cudaMalloc(&doutS, NS * sizeof(float)));
  int nb = (NS + 1023) / 1024;
  CHECK(cudaMalloc(&dsum, nb * sizeof(float))); CHECK(cudaMalloc(&doff, nb * sizeof(float)));
  CHECK(cudaMemcpy(din, hs.data(), NS * sizeof(float), cudaMemcpyHostToDevice));
  double run = 0; std::vector<double> cpu(NS); for (int i = 0; i < NS; ++i) { run += hs[i]; cpu[i] = run; }
  printf("\n[scan] N=%d T=1024 blocks=%d exact_total=%.1f\n", NS, nb, run);
  for (int variant = 0; variant < 2; ++variant) {
    float ms; run_scan(din, doutS, dsum, doff, NS, variant == 0, 1024, e0, e1, &ms);
    std::vector<float> got(NS); CHECK(cudaMemcpy(got.data(), doutS, NS * sizeof(float), cudaMemcpyDeviceToHost));
    double maxerr = 0; for (int i = 0; i < NS; ++i) maxerr = std::max(maxerr, fabs(got[i] - cpu[i]));
    printf("  %-13s %7.3f ms  last=%.1f  max_abs_err=%.1f  eff=%.1f GB/s\n",
           variant == 0 ? "hillis-steele" : "blelloch", ms, got[NS - 1], maxerr,
           (2.0 * NS * 4) / ms / 1e6);
  }
  // non-power-of-two scan
  for (int n : {1000003, 1}) {
    std::vector<float> h(n, 1.f); double rr = 0; std::vector<double> c(n); for (int i = 0; i < n; ++i) { rr += h[i]; c[i] = rr; }
    float *di, *do_, *ds, *df; CHECK(cudaMalloc(&di, n * sizeof(float))); CHECK(cudaMalloc(&do_, n * sizeof(float)));
    int bb = (n + 1023) / 1024; CHECK(cudaMalloc(&ds, bb * sizeof(float))); CHECK(cudaMalloc(&df, bb * sizeof(float)));
    CHECK(cudaMemcpy(di, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    float ms; run_scan(di, do_, ds, df, n, false, 1024, e0, e1, &ms);
    std::vector<float> g(n); CHECK(cudaMemcpy(g.data(), do_, n * sizeof(float), cudaMemcpyDeviceToHost));
    double me = 0; for (int i = 0; i < n; ++i) me = std::max(me, fabs(g[i] - c[i]));
    printf("  edge N=%-8d %s last=%.1f max_err=%.0f\n", n, me < 1e-3 ? "OK" : "FAIL", g[n-1], me);
    cudaFree(di); cudaFree(do_); cudaFree(ds); cudaFree(df);
  }
  cudaFree(din); cudaFree(doutS); cudaFree(dsum); cudaFree(doff);
  // ---------- histogram ----------
  const int NH = 1 << 24, BINS = 256;
  std::vector<uint32_t> hh(NH); std::vector<uint32_t> cpuHist(BINS, 0);
  for (int i = 0; i < NH; ++i) {
    uint32_t r = xorshift();
    uint32_t v = (r % 10 < 7) ? (r % 8) : ((r >> 8) % BINS);
    hh[i] = v; cpuHist[v]++;
  }
  uint32_t *dh, *dhist; CHECK(cudaMalloc(&dh, NH * sizeof(uint32_t))); CHECK(cudaMalloc(&dhist, BINS * sizeof(uint32_t)));
  CHECK(cudaMemcpy(dh, hh.data(), NH * sizeof(uint32_t), cudaMemcpyHostToDevice));
  printf("\n[histogram] N=%d bins=%d skew: 70%% in bins 0-7\n", NH, BINS);
  for (int variant = 0; variant < 2; ++variant) {
    CHECK(cudaMemset(dhist, 0, BINS * sizeof(uint32_t)));
    cudaEventRecord(e0);
    if (variant == 0) hist_atomic<<<256, 256>>>(dh, dhist, NH, BINS);
    else hist_private<<<256, 256, BINS * sizeof(uint32_t)>>>(dh, dhist, NH, BINS);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    std::vector<uint32_t> gh(BINS); CHECK(cudaMemcpy(gh.data(), dhist, BINS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    long long diff = 0; for (int i = 0; i < BINS; ++i) diff += llabs((long long)gh[i] - (long long)cpuHist[i]);
    printf("  %-13s %7.3f ms  total=%u  L1diff=%lld\n", variant == 0 ? "atomic" : "privatized",
           ms_between(e0, e1), gh[0] + gh[1], diff);
  }
  // empty histogram: kernel must be a no-op, output stays zero
  CHECK(cudaMemset(dhist, 0, BINS * sizeof(uint32_t)));
  hist_private<<<1, 256, BINS * sizeof(uint32_t)>>>(dh, dhist, 0, BINS);
  std::vector<uint32_t> eh(BINS); CHECK(cudaMemcpy(eh.data(), dhist, BINS * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  long long esum = 0; for (int i = 0; i < BINS; ++i) esum += eh[i];
  printf("  edge N=0        total=%lld %s\n", esum, esum == 0 ? "OK" : "FAIL");
  cudaFree(dh); cudaFree(dhist);
  // ---------- sort ----------
  for (int n : {1 << 20, 1000000}) {
    int np = 1; while (np < n) np <<= 1;
    std::vector<float> hv(np);
    for (int i = 0; i < n; ++i) hv[i] = (float)(xorshift() % 1000000) * 0.001f;
    for (int i = n; i < np; ++i) hv[i] = INFINITY;
    std::vector<float> ref(hv.begin(), hv.begin() + n); std::sort(ref.begin(), ref.end());
    float* da; CHECK(cudaMalloc(&da, np * sizeof(float)));
    CHECK(cudaMemcpy(da, hv.data(), np * sizeof(float), cudaMemcpyHostToDevice));
    cudaEventRecord(e0); bitonic_sort(da, np); cudaEventRecord(e1); cudaEventSynchronize(e1);
    std::vector<float> g(np); CHECK(cudaMemcpy(g.data(), da, np * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = true; for (int i = 0; i < n; ++i) if (g[i] != ref[i]) { ok = false; break; }
    printf("\n[sort] N=%d padded=%d passes=%d %7.3f ms  %s first=%.3f last=%.3f\n",
           n, np, (int)(log2(np) * (log2(np) + 1) / 2), ms_between(e0, e1),
           ok ? "OK" : "FAIL", g[0], g[n - 1]);
    cudaFree(da);
  }
  printf("\nall tests finished\n");
  return 0;
}
```

**解答说明**：

- reduction 的 shared 版在 block 内做完整的二叉树归约；shuffle 版先用 `__shfl_down_sync` 把每个 warp 压成一个值，再让 warp 0 用同样的 shuffle 处理 8 个 warp 的和。两版都只让每个 block 做一次全局原子。
- scan 的第一层把每个 tile 的 inclusive 结果写回 `out`，同时把 tile 的 sum 写进 `blockSums`；第二层对 `blockSums` 做 exclusive scan，得到每个 block 的 offset；第三层把 offset 加到 tile 的每个元素上。Blelloch 版本先在 block 内做 exclusive，再把原值加回去变成 inclusive，这样第三层可以完全复用。
- histogram 的私有化版本把 `B=256` 个桶放在 shared memory；每个 block 先清零，再用 shared 原子累加，最后只用 256 个线程对全局做一次合并。偏斜分布下，全局原子版会把 70% 的写操作压到 8 个地址上，私有化把这部分争用分散到 256 个 block 本地。
- bitonic sort 用全局内存 pass，每个 pass 只做一次比较交换。它不追求最快，而是把“方向位 `(i & k) == 0`”和“配对 `i ^ j`”讲清楚；真正的工程实现会用 shared memory tile + 多路归并，减少 210 次全局往返。

</details>

---

## 本机实测输出

下面是 `patterns` 在 GPU 空闲窗口的一次完整输出（`/tmp/pmpp-lab/practice-b/r4.log`）：

```
device: NVIDIA GeForce GTX 1050 sm_61 SMs=5

[reduction] N=16777216 exact=-2.000000
  shared          0.969 ms  sum=-2.000000  rel.err=0.000e+00  eff=69.3 GB/s
  warp_shuffle    0.777 ms  sum=-2.000000  rel.err=0.000e+00  eff=86.3 GB/s
  edge N=1000003  sum=1000003.0 expected=1000003.0 OK
  edge N=0        sum=0.0 expected=0.0 OK

[scan] N=1048576 T=1024 blocks=1024 exact_total=-18.0
  hillis-steele   0.600 ms  last=-18.0  max_abs_err=0.0  eff=14.0 GB/s
  blelloch        1.363 ms  last=-18.0  max_abs_err=0.0  eff=6.2 GB/s
  edge N=1000003  OK last=1000003.0 max_err=0
  edge N=1        OK last=1.0 max_err=0

[histogram] N=16777216 bins=256 skew: 70% in bins 0-7
  atomic          5.709 ms  total=2976947  L1diff=0
  privatized      0.880 ms  total=2976947  L1diff=0
  edge N=0        total=0 OK

[sort] N=1048576 padded=1048576 passes=210  16.682 ms  OK first=0.000 last=999.998

[sort] N=1000000 padded=1048576 passes=210  16.684 ms  OK first=0.000 last=999.999

all tests finished
```

同一份代码连续跑三次，关键数字的范围是：reduction shared 0.95–1.06 ms、shuffle 0.77–0.79 ms；scan Hillis 0.59–0.60 ms、Blelloch 1.36–1.37 ms；histogram atomic 5.71 ms、private 0.87–0.89 ms；sort 16.67–16.68 ms。绝对时间会随 GPU 时钟和其他进程波动，**相对趋势**比单个数字更可靠。

正确性工具：

```
$ compute-sanitizer --tool memcheck ./patterns
========= ERROR SUMMARY: 0 errors

$ compute-sanitizer --tool racecheck ./patterns
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
```

---

## 对比与取舍

| 对照 | 时间（本机） | 有效带宽/吞吐 | 结论 |
|---|---|---|---|
| reduction shared | 0.969 ms | 69.3 GB/s | 需要 shared memory + 两次 `__syncthreads()` 每层 |
| reduction warp shuffle | 0.777 ms | 86.3 GB/s | 少一层 shared 往返，约 1.25× |
| scan Hillis-Steele | 0.600 ms | 14.0 GB/s | 每层 2 次同步，但所有线程都参与 |
| scan Blelloch | 1.363 ms | 6.2 GB/s | 加法更少，但同步/空转更多，本机反而慢 2.3× |
| histogram 全局原子 | 5.709 ms | 11.8 GB/s | 热点桶把原子单元打爆 |
| histogram 私有化 | 0.880 ms | 76.4 GB/s | 争用分散到 block 本地，约 6.5× |
| bitonic sort | 16.682 ms | 105.6 GB/s（逻辑） | 210 个 pass，每次全数组读写，接近带宽上限 |

两个反直觉的结果值得记住：

1. **Blelloch 是 work-efficient，但在小 tile 上不一定更快**。Hillis-Steele 做 `N log N` 次加法，Blelloch 只做 `2N` 次；可是在 `T=1024`、只有 5 个 SM 的机器上，Blelloch 的每一层只有一部分线程工作，同步次数并没有减少（上扫 + 下扫各 `log T` 层），shared memory 的访问模式也更绕。结果就是 Hillis 0.600 ms、Blelloch 1.363 ms。work-efficient 只在“加法真的比同步贵”的规模上才赢；大数组、多 block 的 scan 里，Blelloch 的优势才会体现。
2. **bitonic 的“排序”成本几乎全是数据移动**。`N=2^20` 要 210 个 pass，每个 pass 读 4 MiB、写 4 MiB，总逻辑流量约 1.76 GB；16.68 ms 对应 105.6 GB/s，已经接近本机 112.1 GB/s 的 DRAM 峰值。想再快，必须减少 pass 数或把多个 pass 装进 shared memory，而不是微调比较语句。

---

## 踩雷集锦

### 1. “Blelloch 的每一层都是 `tid < d`，所以 `ai = tid * 2 * d`”

**错误直觉**：上扫的配对是 `(tid*2*d, tid*2*d+d)`，只要 `tid < d` 就不会越界。

**正确认识**：`d` 是当前层的 stride，配对数不是 `d`，而是 `T/(2*d)`。第一次实现时我写成 `if (tid < d) { ai = tid*2*d; ... }`，`compute-sanitizer` 直接报：

```
Invalid __shared__ read of size 4 bytes
    at scan_blelloch_exclusive(...)+0x158
    by thread (64,0,0) in block (0,0,0)
    Address 0x40000 is out of bounds
```

改成 `pairs = T/(2*stride)`、`ai = tid*2*stride + stride - 1` 之后才正确。这个错误很隐蔽，因为小 `T` 时可能刚好不越界；一定要用 sanitizer 跑。

### 2. “scan 的 block sum 和 offset 可以混着用”

**错误直觉**：第一层写完 block sum，第二层直接把它当 offset 加回去。

**正确认识**：block sum 是“这个 block 的总和”，offset 是“这个 block 之前所有 block 的总和”。第二层必须对 block sums 做 **exclusive** scan；如果做 inclusive，第 0 个 block 会多加自己的 sum，整个数组从第一个元素就开始错。判别方法：`N=1` 时 exclusive 结果必须是 0。

### 3. “histogram 用 shared memory 就一定会快”

**错误直觉**：把全局原子换成 shared 原子，争用就消失了。

**正确认识**：shared 原子只把争用限制在一个 block 内；如果 256 个线程仍然集中打 8 个热点桶，shared 原子也会排队。私有化真正省掉的是“跨 block 的全局原子”，并且合并阶段只做 `B` 次全局原子。另一个常见错误是忘记在合并前 `__syncthreads()`，导致读到还没写完的 shared 桶。

### 4. “bitonic sort 可以直接排非 2 的幂”

**错误直觉**：网络对任意 `N` 都能工作，最多最后几个元素不参与。

**正确认识**：bitonic 网络要求长度是 2 的幂。`N=1,000,000` 必须先补到 `1,048,576`，补 `+INF`；排序后只取前 `N` 个。补 0 会把 0 排到前面，结果错得很安静。

### 5. “空输入不用测，kernel 反正不会启动”

**错误直觉**：`N=0` 是无效输入，直接返回就行。

**正确认识**：`N=0` 时如果 grid 算成 0，launch 会失败；如果输出没有清零，调用者会读到垃圾。正确做法是 host 侧直接返回单位元（reduction 返回 0，histogram 保持全 0，scan/sort 不启动），并把这条路径写进测试。本练习的 reduction 和 histogram 都覆盖了 `N=0`。

---

## 进阶：再往深一层

1. **单 pass scan（decoupled look-back）**：本练习的三层 scan 需要 3 次 kernel launch 和一次 block sums 往返。Merrill & Garland 的 decoupled-lookback 让每个 block 在计算局部 scan 后，向前驱 block 查询已经聚合的 prefix，把多 pass 压成单 pass。难点是内存序与 `volatile`/fence 的正确使用。
2. **warp-aggregated histogram**：对热点桶，先在一个 warp 内用 `__match_any_sync` 把相同值的 lane 聚成一组，由 leader 做一次原子加。它把“每线程一次原子”变成“每组一次原子”，在极端偏斜下比 block 私有化更稳。
3. **radix sort**：bitonic 是 `O(N log²N)` 的比较网络；radix sort 按位分桶，`O(N * bits/digit_bits)`，每一轮只做稳定的 counting scatter。工程上常用 4–8 bit digit + 多 pass；难点是 prefix sum 和稳定性。
4. **CUB 的 DeviceReduce/DeviceScan/DeviceHistogram/DeviceRadixSort**：读它们的接口和 tuning 参数，理解生产库如何根据 `N`、元素类型、SM 数选择 kernel。不要在生产代码里重写这些轮子，除非你有明确的特殊约束。

---

## 动手练习

1. 把 reduction 的 grid 从 256 改成 64、128、512、1024，记录 shared 与 shuffle 两版的时间；解释为什么 grid 太小会让尾部原子占比变大，太大则会让每个线程的 grid-stride 循环太短。
2. 把 histogram 的桶数从 256 改成 16、64、1024，保持同一份数据；观察私有化版本的 shared memory 用量和初始化开销，找出本机的最优桶数。
3. 把 scan 的 tile 从 1024 改成 512、2048（2048 需要每 block 2048 线程，超过本机 1024 上限，改用每线程处理 2 个元素），比较 Hillis 与 Blelloch 的交叉点。
4. 给 bitonic sort 加一个 shared-memory tile 版本：每个 block 先排 1024 个元素，再做全局 merge；记录 pass 数和时间，和目标 2× 加速比比较。

---

## 本章重点整理

- reduction 的两版差异主要来自 shared memory 往返；warp shuffle 把 warp 内的通信变成寄存器交换，本机约 1.25×。
- scan 的 work-efficient 不等于更快；Blelloch 在小 tile、少 SM 的机器上可能被同步和空转拖慢，本机 Hillis 反而快 2.3×。
- histogram 的性能由数据分布决定；偏斜分布下，全局原子会被热点桶打爆，block 私有化本机约 6.5×。
- bitonic sort 的 210 个 pass 把成本压在全局内存往返上；逻辑带宽 105.6 GB/s，已经接近 DRAM 峰值。
- 正确性边界（`N=0`、非 2 的幂、偏斜分布）必须进测试，不能只跑 happy path。

## 自我检核

- [ ] 不看代码，能画出 reduction 的 shared 版和 shuffle 版的通信路径，并解释为什么后者少一层 shared 往返。
- [ ] 能用自己的话解释 Hillis-Steele 与 Blelloch 的 work complexity 差异，以及为什么本机 Blelloch 更慢。
- [ ] 能说出 histogram 私有化省掉了哪一类原子，以及它在什么分布下会失效。
- [ ] 能解释 bitonic sort 为什么要求 2 的幂，以及补 `+INF` 和补 0 的区别。
- [ ] 能写出 `N=0`、`N=1`、非 2 的幂三种边界输入的预期行为。
- [ ] 拿到一个新的 scan 实现，能在 5 分钟内判断它是 inclusive 还是 exclusive，并写出验证用例。

## 延伸阅读

- **PMPP 4th ed., Chapters 9–13**
  - 读什么：Ch 9 histogram、Ch 10 reduction、Ch 11 prefix sum、Ch 12 merge、Ch 13 sorting。
  - 学到什么：原书对每个模式的逐步优化；本练习把其中四个模式放进同一套计时与对拍框架。
  - 前提：读完 Part I 的线程/内存模型。
- **[Optimizing Parallel Reduction in CUDA](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)** — Mark Harris, NVIDIA
  - 读什么：七版 reduction 的演进，重点看 shared memory、warp unrolling、完全展开。
  - 学到什么：为什么“减少同步”和“减少活跃线程”要一起考虑；本练习的 shared vs shuffle 是它的简化版。
  - 前提：能写基本的 block 级 reduction。
- **[Efficient Parallel Scan Algorithms for GPUs](https://research.nvidia.com/publication/efficient-parallel-scan-algorithms-gpus)** — Sengupta, Harris, Zhang, Owens, NVIDIA
  - 读什么：block 级 scan、多 block scan、work-efficient 与 decoupled-lookback 的对比。
  - 学到什么：Blelloch 与 Hillis-Steele 在 GPU 上的真实取舍；为什么本机的“Blelloch 更慢”并不矛盾。
  - 前提：理解前缀和与树形归约。
- **Blelloch, “Prefix Sums and Their Applications”** — CMU-CS-90-190, 1990
  - 读什么：第 1–2 节的前缀和定义与 work-efficient 算法。
  - 学到什么：Blelloch 的原版推导；`2N` 次操作的来源。
  - 前提：基本的算法复杂度分析。

> 四个模式练完，下一步进入不规则数据：稀疏矩阵的行长不一、图的 frontier 大小变化，都会让“每个线程一个元素”的假设失效。

→ [Ch 17 稀疏矩阵：COO/CSR/ELL、SpMV 与负载均衡](./17-sparse-matrix.md)
