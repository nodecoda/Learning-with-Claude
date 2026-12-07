# Ch 12 — 归约：树形、warp shuffle 与 work efficiency

> **目标**：能把“一排数折叠成一个数”拆成 work（总工作量）与 step（依赖深度）两个维度；能手写发散树、非发散树、shared memory 版、warp shuffle 版、多级归约与 atomic 收尾六种归约，并用本机数据判断每一版的瓶颈；能解释为什么并行归约的结果和串行不同、误差从哪来。学完你能在面试里把“归约怎么优化”从“用 shared memory”讲到“warp shuffle + grid-stride + 单趟收尾”。

> **环境**：GTX 1050（5 SM，112.1 GB/s，warp 32，shared 48 KiB/block），CUDA 12.4.131，`nvcc -O3 -arch=sm_61`。本章数字为本机实测，实验在 `/tmp/pmpp-lab/ch12`；同时对照 `/data/nvgpu/src/04_reduction.cu` 的既有基线。

---

## 为什么需要这个？

归约（reduction）是把一个数组折叠成一个值：求和、求最大值、求点积、求范数、求 softmax 的分母、求 loss 的均值、LayerNorm 的均值与方差。它是深度学习与科学计算里出现频率最高的并行原语之一，几乎每个 kernel 的尾部都藏着一次归约。

归约的诱人之处在于它表面上很直接：把所有数加起来而已。但并行加法有两个绕不开的问题：

1. **结合律给了你重排的自由，也带来了误差**。`(a+b)+c` 和 `a+(b+c)` 在实数上相等，在浮点上不一定。并行归约改变了加法顺序，结果就和串行不同。
2. **折叠的依赖链很长**。串行求和是一条长链，每一步都依赖上一步；要并行，就得把链改成一棵树，而树会引入线程空闲（divergence）、共享内存同步、以及“做了多少无用功”的问题。

本机对同一个 64 MiB 数组做归约，不同实现的时间差了一个数量级：

```
shared-mem tree                     1.928 ms       34.8 GB/s
warp shuffle + grid-stride          0.656 ms      102.3 GB/s
```

读的字节完全一样，差距来自“怎么把线程组织起来”。这一章就把这条优化路径一步步走完，并用量化指标解释每一版为什么快或慢。

---

## 先建立直觉：把一排数折叠起来

串行求和像把一叠纸一张张放进盒子：

```
a0+a1+a2+a3+a4+a5+a6+a7
 └─┬─┘
  s01 ──┐
        s012 ──┐
               s0123 ──┐
                       ... 每一步都等上一步 → 依赖链长度 = N
```

树形归约像两两配对、层层合并：

```
step 1:  (a0+a1) (a2+a3) (a4+a5) (a6+a7)     4 个加法同时做
step 2:  (a0..a3)       (a4..a7)             2 个加法同时做
step 3:  (a0..a7)                            1 个加法
```

- **work**（总工作量）：两种方式都做 `N-1` 次加法，一样多。
- **step**（依赖深度 / 关键路径）：串行是 `N` 步，树形是 `log2(N)` 步。

GPU 有几千个 lane，但它不关心你“总共做了多少加法”，它关心“能不能同时做”。树形把 `N` 步的依赖链压成 `log N` 步，代价是同一时刻只有一部分线程在干活（step 1 用 N/2 个，step 2 用 N/4 个……）。这个“越往上越少线程”的形状，就是后面 divergence 与 work efficiency 讨论的源头。

对一个 block 256 线程：树只要 8 步就能把 256 个数折成 1 个，而串行要 256 步。差距是 32×，这就是并行的价值。

把 N=8 摊开数一遍，就能看清 work 与 step 的区别：

| 阶段 | 活跃线程 | 本步加法 | 剩余待合并 |
|---|---|---|---|
| step 1 | 4 | 4 | 4 |
| step 2 | 2 | 2 | 2 |
| step 3 | 1 | 1 | 1 |
| 合计 | — | 7 = N-1 | — |

8 个数 3 步合并完，总加法 7 次；串行是 7 步、7 次加法。**work 相同，step 从 7 降到 3**。但如果只有一个 block、256 个 lane，step 1 时 128 个 lane 干活、128 个闲着；step 8 时只剩 1 个。整棵树的平均活跃 lane 利用率不到 1/8——这就是“block 内树越往上越空”的代价，也是真实实现要让每个线程先串行累加很多元素、把树做小的原因。

---

## 底层机制：work、step 与 work efficiency

先把三个词钉死，后面每个版本都用它们对照。

- **work**：算法执行的基本操作总数。归约的加法总数约为 `N`（`N-1` 次合并）。
- **step**：依赖链的长度，也就是“如果并行度无限，最少要等多少轮”。
- **work efficiency**（工作有效率）：`串行 work / 并行 work`。理想是 1；如果并行版本做了更多加法（例如 Hillis-Steele 扫描，Ch 13 会见到），效率就小于 1。

归约的树形版本 work 仍是 `N-1`、step 是 `log N`，所以它是 **work-efficient** 的：没有做多余加法，只是把顺序重排了。这一点和 Ch 13 的 Hillis-Steele 扫描形成对照——后者 work 是 `N log N`，不 work-efficient。

但“work-efficient”不等于“墙上时间快”。归约的真正瓶颈往往不是加法数量，而是：

1. **有多少线程在同时干活**（并行度）；
2. **每个线程干了多少活**（摊薄启动与访存开销）；
3. **同步与共享内存的开销**（`__syncthreads` 是 block 级屏障，很贵）；
4. **访存是否合并**（coalescing，见 Ch 6）。

下面每一版都在这四个维度上做取舍。

---

## 第一版：交错索引的树，以及 divergence

最直观的树形写法是“交错索引”：步长从 1 开始翻倍，只让索引是 `2*stride` 倍数的线程参与。

```cuda
__global__ void reduce_divergent(const float* __restrict__ in, float* __restrict__ out) {
  __shared__ float s[BLOCK];                 // BLOCK = 256
  int i = blockIdx.x * BLOCK + threadIdx.x;
  s[threadIdx.x] = in[i];                    // 每个线程读 1 个元素
  __syncthreads();
  for (int stride = 1; stride < BLOCK; stride *= 2) {
    if ((threadIdx.x % (2 * stride)) == 0)   // 只有“岛”上的线程活跃
      s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = s[0];
}
```

问题出在 `threadIdx.x % (2 * stride) == 0`。在 `stride=1` 时，活跃的是 0、2、4、…，也就是**每个 warp 里每隔一个 lane 活跃**——同一 warp 内一半 lane 在等另一半，这就是 warp 发散（divergence）。活跃线程像一座座“岛”，散落在所有 warp 里。

修法是让活跃线程连续：从 `BLOCK/2` 往下折半，只让 `threadIdx.x < stride` 的线程参与。

```cuda
__global__ void reduce_nondiv(const float* __restrict__ in, float* __restrict__ out) {
  __shared__ float s[BLOCK];
  int i = blockIdx.x * BLOCK + threadIdx.x;
  s[threadIdx.x] = in[i];
  __syncthreads();
  for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)                // 活跃线程是连续的一段
      s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = s[0];
}
```

理论上 `tid < stride` 让低编号的整个 warp 先活跃、高编号的 warp 整块空闲，warp 内不再分裂。但本机实测两者几乎一样：

```
divergent tree (1 elem/thr)           3.755 ms      17.9 GB/s   rel.err 2.72e-05
non-divergent tree (1 elem/thr)       3.766 ms      17.8 GB/s   rel.err 1.17e-05
```

为什么“修了 divergence 却没变快”？因为这两版都还在**每个 block 只处理 256 个元素、启动 65536 个 block**。每 block 的工作是：读 1 KiB、做 8 次带 `__syncthreads` 的树步、写 1 个全局值。时间被三件事主导：

1. 65536 个 block 的调度与启动；
2. 每 block 8 次 `__syncthreads` 屏障；
3. 每 block 一次全局写。

divergence 只影响“每个树步里有多少 lane 闲着”，而这部分相对屏障与 block 开销很小。`__syncthreads` 是 block 级屏障，无论多少 lane 活跃，所有 warp 都要等——所以把活跃线程从“岛状”改成“连续”，在**有屏障**的树里几乎看不到收益。

> 这是一个重要的认识论教训：教科书说“避免 divergence”，是指“别让同一 warp 内执行不同路径”。但当屏障成本主导时，减少空闲 lane 并不能减少屏障次数。真正的收益来自**减少 block 数、增加每线程工作量**，也就是下一版。

用 `compute-sanitizer --tool memcheck` 跑这一版：`ERROR SUMMARY: 0 errors`，正确性没问题（rel.err ~1e-5，来源见“数值”一节）。

---

## 第二版：shared memory + 每线程多元素

04_reduction 的 shared 版让每个线程读 2 个元素，然后做非发散树。这样 block 数减半，每 block 处理 512 个元素。

```cuda
__global__ void reduce_shared2(const float* __restrict__ in, float* out, int n) {
  __shared__ float s[BLOCK];
  int tid = threadIdx.x;
  int i = blockIdx.x * (BLOCK * 2) + tid;    // 每线程负责 2 个元素
  s[tid] = 0.f;
  if (i < n)           s[tid] += in[i];      // 第一次读
  if (i + BLOCK < n)   s[tid] += in[i + BLOCK];  // 第二次读，错开 BLOCK 保证合并
  __syncthreads();
  for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}
```

两次读之间有 `BLOCK` 的偏移：第一个读访问 `[base, base+256)`，第二个读 `[base+256, base+512)`，各自都是连续 256 个 float，warp 内合并访存。**不要**写成 `in[2*tid]` 和 `in[2*tid+1]`，那样每个线程读相邻两个，warp 的访问跨度是 2，合并度变差。

注意两个 `if (i < n)` 守卫：N 不是 `BLOCK*2` 的整数倍时，最后一个 block 的第二次读（`i + BLOCK`）会越过数组末尾。省掉守卫就会越界读；Ch 13 会用一个真实的 25 条 memcheck 报错演示同类错误。归约的边界测试要覆盖“N 略大于 `BLOCK` 整数倍”的规模，而不只是 2 的幂。

实测：

```
shared 2-elem (04 baseline)           1.928 ms      34.8 GB/s   rel.err 1.68e-05
```

对比第一版的 3.75 ms，快了约 **1.95×**，几乎正好等于 block 数减半。这印证了上一节的判断：瓶颈是 block 粒度，不是 divergence。

但 34.8 GB/s 仍只有理论带宽的 31%。原因是每个 block 只读了 2 KiB 就结束，8 次屏障之后只写 1 个值；block 太多、每块太短，访存无法持续压满带宽。要再快，得让每个线程读更多、让 block 活得更久——这就是 grid-stride。

---

## 第三版：warp shuffle

shared memory 版在 block 内做树，每一步都要 `__syncthreads`。但如果归约发生在**一个 warp 内部**，根本不需要 shared memory，也不需要屏障：warp 的 32 个 lane 可以用寄存器直接交换数据。

`__shfl_down_sync(mask, v, offset)` 把 lane `i` 的值从 lane `i+offset` 取过来。5 步之后，lane 0 拿到整个 warp 的和：

```cuda
__device__ __forceinline__ float warp_reduce(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);   // 32 -> 16 -> 8 -> 4 -> 2 -> 1
  return v;
}
```

5 步的方向都是“往下取邻居”，lane 0 最后拿到全部 32 个之和：

```
lane:     0     1     2     3   ...   31
step16:  v0+=v16  v1+=v17 ...              (lane 0..15 更新)
step8:   v0+=v8   v1+=v9  ...              (lane 0..7 更新)
step4:   v0+=v4   ...
step2:   v0+=v2   ...
step1:   v0+=v1   →  lane 0 = 全部 32 个之和
```

每一步都是一条 `__shfl_down_sync` + 一条加法，全程在寄存器里，没有 shared 地址、没有 bank、没有屏障。

把它和 grid-stride 组合：每个线程先串行累加自己负责的一批元素，再在 warp 内 shuffle，最后每个 warp 的 lane 0 把结果写进 shared，交给第一个 warp 再做一次 warp_reduce。

```cuda
__global__ void reduce_warp(const float* __restrict__ in, float* out, int n, int gs) {
  float sum = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gs)
    sum += in[i];                                 // 每线程串行累加一批
  sum = warp_reduce(sum);
  __shared__ float s[32];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  if (lane == 0) s[wid] = sum;                    // 每 warp 一个部分和
  __syncthreads();
  if (wid == 0) {
    sum = (lane < nw) ? s[lane] : 0.f;
    sum = warp_reduce(sum);                       // 第一个 warp 再归约一次
    if (lane == 0) out[blockIdx.x] = sum;
  }
}
```

实测：

```
warp shuffle + grid-stride          0.656 ms     102.3 GB/s   rel.err 8.56e-07
```

从 1.928 ms 到 0.656 ms，约 **2.9×**；相对理论峰值 112.1 GB/s 达到 **91%**。这一次瓶颈终于变成了内存带宽：0.656 ms 对应 102 GB/s，而只读 64 MiB 的理论下界约 0.60 ms（`67108864 / 112.1e9`）。归约本身（约 1600 万次加法 + shuffle）已经被完全藏进访存里。

为什么 warp shuffle 这么快：

- **无 shared 流量**：warp 内交换走寄存器/硬件 shuffle 网络，不占 shared bank。
- **无 block 屏障**：warp 内 5 步 shuffle 不需要 `__syncthreads`；整个 kernel 只有一次 block 级 `__syncthreads`（把 8 个 warp 的部分和交给 warp 0）。
- **grid-stride 摊薄启动**：只用 80 个 block（5 SM × 16），每线程处理约 819 个元素，启动开销与 block 调度被摊薄。
- **合并访存**：连续线程读连续地址，warp 一次读 128 字节。

5 步 shuffle 的依赖深度是 `log2(32)=5`，比 shared 树在一个 block 内的 8 步更短，而且没有屏障。

---

## 多级归约与 atomic 收尾

上面的 warp 版把每 block 的结果写进 `out[blockIdx.x]`，还需要把 80 个部分和再归约一次。有两种收尾方式。

两级的结构是这样的：

```
第一级：80 个 block ──► 各 warp-shuffle 出一个部分和 ──► part[0..79]
第二级：1 个 block 读 part[0..79] ──► 再 warp-shuffle 一次 ──► out[0]
        （或者：80 个 block 的 lane 0 直接 atomicAdd(out, sum)）
```

**方式 A：第二个 kernel。** 一个 block 读 80 个部分和，做一次 warp shuffle：

```cuda
__global__ void finalize(const float* part, int m, float* out) {
  float sum = 0.f;
  for (int i = threadIdx.x; i < m; i += blockDim.x) sum += part[i];
  sum = warp_reduce(sum);
  // ... 同样写到 out[0] ...
}
```

**方式 B：atomicAdd 收尾。** 每个 block 的 lane 0 直接 `atomicAdd(out, sum)`，单 kernel 完成：

```cuda
if (lane == 0) atomicAdd(out, sum);   // 80 个 block => 80 次原子，可忽略
```

两版实测：

```
warp shuffle + 2nd kernel             0.657 ms     102.1 GB/s   rel.err 1.00e-06
warp shuffle + atomicAdd              0.662 ms     101.3 GB/s   rel.err 4.45e-07
```

几乎一样。原因在于：这里只有 80 个 block，最多 80 次全局原子；原子次数从 1600 万降到 80，串行化完全可以忽略。多级 kernel 多一次启动（约几微秒），atomic 收尾省掉这次启动但引入 80 次原子。在 0.65 ms 的量级上，两者都在噪声内。

选择建议：

- block 数少（几十到几百）→ atomic 收尾最省事，单 kernel，结果确定（整数）或近似确定（浮点，见“数值”）。
- block 数多（上万）→ 原子会重新变成瓶颈，用两 kernel 或树形二级归约。
- 需要可复现 → 两 kernel 的固定顺序比 atomic 更稳。

---

## 归约的字节账

先算清楚一个归约“至少该花多少时间”。N = 2^24 个 `float` 是 64 MiB = 67.1 MB。读一遍就是 67.1 MB；写出的结果只有 1 个值（或每 block 一个部分和，几千个值，可忽略）。所以带宽下界是：

```
67.1e6 byte / 112.1e9 byte/s ≈ 0.599 ms
```

| 版本 | 时间 | 相对下界 | 判断 |
|---|---|---|---|
| shared 2-elem | 1.928 ms | 3.2× | 不是带宽受限；受 block 粒度 / 屏障限制 |
| warp shuffle | 0.656 ms | 1.09× | 已到带宽上界附近，只剩 9% 余量 |

这张表决定了“还能不能优化”：shared 版还有 3.2× 的空间，但方向不是“减少加法”，而是“让访存连续、让 block 更持久”；warp 版只剩 9%，再优化加法几乎没用，只能向量化读取或提高 ILP 去挤最后一点带宽。**先算下界，再决定优化方向**，这就是 Ch 0 与 Ch 7 反复强调的方法。

## 完整实验骨架

本章所有版本共用一套计时与对拍骨架。计时用 `cudaEvent`，warmup 后取中位数；对拍用 `double` 串行和。

```cuda
template <typename F>
float timed(F launch, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) launch();      // 丢掉首个样本
  cudaDeviceSynchronize();
  std::vector<float> ts; GpuTimer t;
  for (int i = 0; i < iters; ++i) { t.start(); launch(); t.stop(); ts.push_back(t.ms()); }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

// 参考值：double 串行，避免把“并行误差”误判成 bug
double ref = 0.0;
for (int i = 0; i < N; ++i) ref += h[i];
// ... 跑 kernel、拷回结果 got ...
double rel = std::fabs(got - ref) / std::fabs(ref);
printf("rel.err %.2e\n", rel);
```

每个版本都跑 `compute-sanitizer --tool memcheck`，本章实测 `ERROR SUMMARY: 0 errors`。归约没有原子写（atomic 版除外），shared 树靠 `__syncthreads` 分阶段，正确性由 memcheck + CPU 对拍双重保证。

## 对比与取舍

| 版本 | 时间 | GB/s | work（加法） | step（依赖深度） | 主要瓶颈 |
|---|---|---|---|---|---|
| 发散树，1 elem/thr | 3.755 ms | 17.9 | ~N | 8 屏障 + 65536 block | block 调度 + 屏障 + 每块太短 |
| 非发散树，1 elem/thr | 3.766 ms | 17.8 | ~N | 8 屏障 + 65536 block | 同上（屏障主导，divergence 非主因） |
| shared 2-elem | 1.928 ms | 34.8 | ~N | 8 屏障 + 32768 block | block 数减半，仍未压满带宽 |
| warp shuffle + grid-stride | 0.656 ms | 102.3 | ~N + shuffle | 5 shuffle + 1 屏障 | 内存带宽（接近 91% 峰值） |
| + 第二 kernel 收尾 | 0.657 ms | 102.1 | 同上 + 80 | 同上 + 一次启动 | 可忽略 |
| + atomicAdd 收尾 | 0.662 ms | 101.3 | 同上 + 80 原子 | 同上 | 80 次原子，可忽略 |

读这张表的顺序：**先看瓶颈列**。前两版瓶颈是 block 粒度与屏障，所以减少 block 数（2-elem）立刻见效；warp 版瓶颈变成带宽，说明归约计算已经被隐藏，再优化加法没有意义，只能优化访存（向量化读取、更多 ILP）。

---

## 数值：为什么结果和串行不同

并行归约改变了加法顺序，浮点结果就和串行不同。本机以 `double` 串行和为参考，测相对误差：

```
shared 2-elem    rel.err 1.68e-05
warp shuffle     rel.err 8.56e-07
```

两个现象：

1. **误差量级在 1e-5 到 1e-6**，这是 float 累加 1600 万个 `sin` 值的正常范围，不是 bug。
2. **warp 版误差更小**（8.56e-7 vs 1.68e-5）。为什么？warp 版每个线程先串行累加约 819 个元素到寄存器，再做 5 步 shuffle 树；shared 版是每 512 个元素就做一次块内树。前者的“局部串行 + 浅树”让大数和小数相加的次数更少，舍入误差更小。这是数值上的意外收获：**更多每线程串行累加，往往同时提升带宽利用率和精度**。

更深的浮点误差分析（结合律、条件数、Kahan 求和、成对求和 pairwise summation）在 Ch 8（数值考量）展开。这里只需记住：**并行归约结果与串行不同是正常的；判断对错要用相对误差，不要用 `==`**。

> 一个实用习惯：基准测试里永远保留一个 `double` 串行参考，报告 `rel.err`。本机每个版本都打印了它，这是发现“看起来对、其实错”的唯一可靠手段。

---

## 实测复跑与 04 基线对照

`/data/nvgpu/src/04_reduction.cu` 是既有基线。本章用同样的 N=2^24、同样的两版实现复跑，对比如下（基线数字取自课程简报与本机复跑）：

| 实现 | 简报基线 | 本章复跑 | 相对误差（复跑） |
|---|---|---|---|
| shared 树 | 1.967 ms / 34.1 GB/s | 1.928 ms / 34.8 GB/s | 1.68e-5 |
| warp shuffle + grid-stride | 0.667 ms / 100.6 GB/s | 0.656 ms / 102.3 GB/s | 8.56e-7 |

两次测量在 ±3% 内一致，说明这套数字可复现。相对加速比 `1.928 / 0.656 ≈ 2.94×`，与简报的 `1.967 / 0.667 ≈ 2.95×` 吻合。GPU 频率会波动，但两个版本的比值稳定，这就是为什么要优先报告相对加速比。

---

## 踩雷集锦

1. **错误直觉：树形归约一定比串行快，所以 block 越碎越好**。正确认识：每 block 只处理 256 个元素、启动 65536 个 block 时，调度与屏障把收益吃光（3.75 ms，只有 18 GB/s）。增加每线程工作量才有效。
2. **错误直觉：把发散版改成非发散版就能大幅提速**。正确认识：在有 `__syncthreads` 的树里，屏障成本主导，本机两版几乎相同（3.755 vs 3.766 ms）。divergence 的收益要在“能让整个 warp 提前退出、且没有屏障”的场景才明显。
3. **错误直觉：`in[2*tid]`、`in[2*tid+1]` 读两个元素没问题**。正确认识：这会让 warp 的访存跨度变成 2，合并度下降；应写成 `in[i]` 与 `in[i+BLOCK]`，各自连续。
4. **错误直觉：warp shuffle 只是“少用 shared”，收益有限**。正确认识：它同时去掉了 warp 内屏障和 shared 流量，本机从 1.93 ms 降到 0.66 ms（2.9×），直接压到 91% 带宽。
5. **错误直觉：结果和串行不一样就是有 bug**。正确认识：浮点加法不满足结合律，误差 1e-5 是正常的；用 `double` 参考 + 相对误差判断，不要用 `==`。
6. **错误直觉：atomic 收尾一定慢**。正确认识：block 数少（80 个）时，80 次原子可忽略，atomic 版与两 kernel 版持平（0.662 vs 0.657 ms）；block 数上万时才会变慢。
7. **错误直觉：`__shfl_down_sync` 的 mask 随便填**。正确认识：mask 必须覆盖所有参与 lane（warp 满员是 `0xffffffff`），否则行为未定义或结果错误；Pascal 上仍需显式同步语义。

---

## 进阶：再往深一层

**单趟归约与 decoupled look-back**：两 kernel 方案要写一次部分和、再读一次。单趟方案（single-pass）让每个 block 在算完自己的部分和后，用原子/标志位与前序 block 通信，直接得到全局前缀并归约，省掉第二趟全局读写。CUB 的 `DeviceReduce` 在支持的架构上会用这类技术。它复杂但能把“两趟”压成“一趟”，适合超大数组。

**多累加器提升 ILP**：每个线程用 4 个独立累加器 `sum0..sum3`，循环里分别累加，最后再合并。这样打破了单一依赖链，让访存延迟被更多独立加法掩盖，通常能再挤出几个百分点带宽。代价是寄存器压力。

**多累加器的一个写法**：把一条长依赖链拆成四条，最后再合并。

```cuda
float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
for (int i = base; i + 3 * stride < n; i += 4 * stride) {
  s0 += in[i];
  s1 += in[i + stride];
  s2 += in[i + 2 * stride];
  s3 += in[i + 3 * stride];
}
float sum = (s0 + s1) + (s2 + s3);
```

四条链互相独立，GPU 可以在一条等待访存时推进另外三条，把延迟藏得更深。

**向量化读取**：用 `float4` 一次读 16 字节，四路累加。对纯带宽受限的归约，`float4` 往往能把 GB/s 再推高一点；但它要求对齐，且对已经饱和带宽的 kernel 收益有限。

**grid 大小怎么选**：grid 不必“填满”所有 SM。对带宽受限的归约，略多于 `SM 数 × 每 SM 常驻 block 数` 的 block 就够把访存压满；本机用 80 个 block（5 SM × 16）已经到 102 GB/s，再加 block 只会增加部分和与收尾成本。先用 occupancy 算出常驻上限，再取它的 1–2 倍做 grid-stride，通常比盲目开大 grid 更稳。

**cooperative groups 的 `reduce`**：`cg::reduce` 提供 block 级、warp 级的标准归约，内部就是本章的 shuffle + shared 组合。理解手写版本，才能判断什么时候该用它、什么时候该自己控制 ILP 和累加顺序。

**fp64 与混合精度**：`double` 归约的带宽账不同（每元素 8 字节），且 FP64 吞吐在消费级 GPU 上被大幅削减。做科学计算归约时，要分别算带宽受限和计算受限两条上界。

---

## 动手练习

1. 把 `reduce_shared2` 改成每线程 4 个元素（`in[i]`、`in[i+B]`、`in[i+2B]`、`in[i+3B]`），重跑，验证 block 数再减半是否继续提速，找出收益饱和点。
2. 实现 `reduce_nondiv_exit`：在 `stride < 32` 时用 `if (tid < 32)` 让其余 warp 直接 `return`（不参与屏障），对比它和带屏障版本的时间，验证“无屏障时 divergence 修复才有收益”。
3. 给 warp 版加 4 个累加器（ILP），测带宽是否超过 102 GB/s。
4. 用 `compute-sanitizer --tool racecheck` 跑 warp 版，确认 0 hazard；再故意把 `__syncthreads()` 删掉，看它能否报出竞争。
5. 把 N 从 2^24 改成 2^20，重跑所有版本，观察哪些版本对小 N 更敏感，解释 launch 开销与带宽的相对占比。

---

## 本章重点整理

- 归约的两个维度：work（总加法）与 step（依赖深度）；树形 work 仍是 N、step 是 log N。
- 本机四个关键数字：发散/非发散树约 3.75 ms（18 GB/s），shared 2-elem 1.93 ms（34.8 GB/s），warp shuffle 0.656 ms（102.3 GB/s，91% 峰值）。
- 归约慢常常不是加法慢，而是 block 太碎、每块太短、屏障太多；增加每线程工作量是第一步。
- 有屏障的树里，发散 vs 非发散的墙上时间几乎相同；divergence 的收益要在能整 warp 提前退出的场景才明显。
- warp shuffle 同时去掉 shared 流量和 warp 内屏障，是把归约压到带宽上界的关键。
- 多级 kernel 与 atomic 收尾在 block 数少时持平；block 数多时 atomic 会重新变成瓶颈。
- 并行归约结果与串行不同是正常的；误差 1e-5 量级，用 double 参考 + 相对误差判断。
- 本机复跑与 04_reduction 基线在 ±3% 内一致，相对加速比约 2.94×。

## 自我检核

- [ ] 不看笔记，能解释 work 与 step 的区别，并说出树形归约各是多少。
- [ ] 能解释为什么本机“非发散树”没有比“发散树”快，以及什么条件下会快。
- [ ] 能说出 shared 2-elem 版相对 1-elem 版快近 2× 的真正原因。
- [ ] 能手写 `warp_reduce`，并解释 5 步 shuffle 的依赖深度。
- [ ] 能解释为什么 warp 版误差（8.56e-7）比 shared 版（1.68e-5）更小。
- [ ] 能判断一个归约该用 atomic 收尾还是两 kernel 收尾，依据是什么。
- [ ] 能算出 64 MiB 归约的带宽下界，并判断某版本是否已经接近它。
- [ ] 能根据 occupancy 估算一个合理的 grid-stride block 数，并说明为什么不是越大越好。

## 延伸阅读

- **PMPP 4th ed., Chapter 10 “Reduction and Minimizing Divergence”**
  - 读什么：10.1–10.7 节，重点是交错寻址、divergence、shared memory 归约、warp shuffle 的引入。
  - 学到什么：本章的骨架；书里对“为什么这样折”的推导，可与本机数字对照。
  - 前提：读完本课 Ch 6（内存架构）与 Ch 7（性能考量）。
- **Mark Harris, “Optimizing Parallel Reduction in CUDA” (NVIDIA 技术报告, 2007)**
  - 读什么：从 naive 到 warp shuffle 的七版演进，尤其“每线程多元素 + 减少 block”的部分。
  - 学到什么：本章优化路径的经典出处；理解每一步为什么有效。
  - 前提：能读 CUDA kernel 与基本性能术语。
- **NVIDIA, “CUB DeviceReduce” 文档**
  - 读什么：`DeviceReduce::Sum` 的接口与“单趟 / 多趟”策略说明。
  - 学到什么：生产级归约如何处理 ILP、grid 配置与收尾。
  - 前提：理解本章 warp shuffle 版。
- **CUDA C++ Programming Guide, “Warp Shuffle Functions”**
  - 读什么：`__shfl_down_sync` / `__shfl_xor_sync` 的语义与 mask 要求。
  - 学到什么：shuffle 的精确行为与 sm_61 上的可用性。
  - 前提：知道 warp 与 lane 的概念（本课 Ch 5）。

> 下一章把“前缀”也算出来：inclusive / exclusive scan、Hillis-Steele 与 Blelloch 的 work 差异、多 block 三段式，以及为什么 work-efficient 的 Blelloch 在本机反而更慢。

→ [Ch 13 前缀和扫描：Hillis-Steele、Blelloch 与 work efficiency](./13-prefix-sum-scan.md)
