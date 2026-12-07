# Ch 14 — Merge：动态输入识别与 merge path

> **目标**：理解为什么归并（merge）是 Part II 里第一个不能用“输出 i 只读输入 i”来映射的模式；能写出朴素并行 merge 与 tiled merge path 两个版本；能用 co-rank 把“数据相关的切分”变成可并行计算；能解释负载均衡为什么必须按输出切、不能按输入切。学完你能对任意两个有序序列估算 merge 的 work/step 与瓶颈。

> **环境**：GTX 1050（GP107，sm_61，5 SM，112.1 GB/s），CUDA 12.4.131。本章所有数字为 `nvcc -O3 -arch=sm_61` 编译、`cudaEvent` 计时、两个长度 2^20 的有序数组实测。

---

## 为什么需要这个？

归并是“把两摞已经排好的牌合成一摞”的操作。它出现在 merge sort、数据库的 sort-merge join、倒排索引合并、时间序列对齐、外部排序的每一层。串行归并只有一次线性扫描，看起来是最容易并行的：每条输出做一次比较而已。

问题在于**每条输出读哪两个输入元素，取决于前面的值**。输出 `C[k]` 由 `A[i]` 和 `B[j]` 中较小的那个产生，而 `i` 和 `j` 是“已经消费了多少”的计数。这个计数是数据相关的：`A` 的元素整体偏小，前一半输出就全来自 `A`；`A` 整体偏大，前一半输出就全来自 `B`。

前几章的模式都建立在“静态映射”上：卷积的输出 `i` 读输入的固定邻域，stencil 的 halo 位置可以算出来，histogram 的每个输入独立决定桶。归并打破了这个假设，所以 PMPP 把它单独作为“动态输入识别（dynamic input data identification）”的引子。Ch 15 的排序、Ch 17 的稀疏矩阵、Ch 18 的图遍历都会用到同一套思路：**输出的下标是静态的，输入的读取位置要靠一次搜索或一次前缀和算出来**。

历史上，归并排序在串行时代就是“外部排序”的核心：数据大到装不进内存时，先在内存里排好一段写回磁盘，再做多路归并。磁盘的顺序带宽远高于随机访问，归并的线性扫描正好匹配这个成本模型。GPU 时代变的是并行度，不变的是“输出位置取决于值”这个约束：2000 年代中期的 GPU 排序研究反复碰到它；merge path 把切分本身变成一次二分搜索之后，归并才真正能在几千个核心上跑起来。


---

## 先建立直觉：两条有序序列与一条路径

```
A: 1  4  6  9  ...        m 个
B: 2  3  8 10  ...        n 个
        │
        ▼  合并
C: 1  2  3  4  6  8  9 10 ...

把“消费进度”画成网格：横轴是 A 已消费的个数 i，纵轴是 B 已消费的个数 j。
从 (0,0) 走到 (m,n)，每输出一个元素就向右（取 A）或向上（取 B）走一步。
```

```
 j
 n ┤                    ╱ 路径 = 一次具体的 merge
   │                 ╱
   │              ╱        对角线上 i+j=k 的点
   │           ╱          就是“前 k 个输出”的切分
   │        ╱
   │     ╱
 0 └──╱──────────────────── i
   0                      m
```

这条路径叫 **merge path**。它有一个关键性质：路径与对角线 `i + j = k` 恰好交于一点。这个交点就是 **co-rank**：前 `k` 个输出里有多少个来自 `A`。知道了 co-rank，就把“第 k 个输出”变成了一个确定的二元组 `(i, j)`。

如果两个数组的值分布完全不同，路径会贴着边：

```
A 全部小于 B（A=[0..2^20), B=[2^20..2^21)）：
 j
 n ┤                  ┌─────
   │                  │
   │                  │     路径：先沿底边向右走完 A，
   │                  │     再沿右边向上走完 B
 0 └──────────────────┘───── i
   0                  m
   前 m 个输出全部来自 A，后 n 个全部来自 B。
```

本机实测（2^20 + 2^20，块大小 256）：在这种偏斜输入下，**4096 个块从 A 取 0 个元素，另外 4096 个块从 A 取满 256 个**。这就是“输出位置不能预先静态确定”的直接证据：同样是第 b 个块，它要读的输入区间完全由值决定。

**证据：切分随值移动。** 在均匀随机的两个数组上，co-rank 随输出下标近似线性增长，但在每个采样点都偏离 `k/2`：

```
[split] k=       0  i=       0  j=       0
[split] k=  262144  i=  131070  j=  131074
[split] k=  524288  i=  262183  j=  262105
[split] k=  786432  i=  393336  j=  393096
[split] k= 1048576  i=  524422  j=  524154
[split] k= 1310720  i=  655374  j=  655346
[split] k= 1572864  i=  786601  j=  786263
[split] k= 1835008  i=  917540  j=  917468
[split] k= 2097152  i= 1048576  j= 1048576
```

均匀输入下偏差还只是几十到几百。把输入换成“A 全部小于 B”的偏斜分布，块级统计就变成：

```
[skew] A in [0,2^20), B in [2^20,2^21): 4096 blocks take 0 from A, 4096 take all 256
[skew] k=0 -> i=0; k=2^20-1 -> i=1048575; k=2^20 -> i=1048576
[skew] tiled mismatches=0
```

同样的 8192 个块，一半完全不读 A，一半把 A 读满。任何“第 b 个块固定读 A 的第 b 段”的静态划分在这里都会错得离谱。


---

## 朴素并行 merge：每条输出一个线程

最直接的并行化：让第 `k` 个线程自己算出 co-rank，然后写 `C[k]`。

```cuda
// 返回前 k 个输出中来自 A 的个数；相等时 A 先出（tie-break）
__device__ __forceinline__ int co_rank(int k, const int* A, int m,
                                       const int* B, int n) {
  int lo = max(0, k - n);          // 至少要从 A 取 k-n 个
  int hi = min(k, m);              // 最多取 k 个
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    int j = k - mid;
    if (mid < m && j > 0 && A[mid] <= B[j - 1]) lo = mid + 1;  // i 太小
    else hi = mid;
  }
  return lo;
}

__global__ void merge_naive(const int* A, int m, const int* B, int n,
                            int* C, int total) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= total) return;
  int i = co_rank(k, A, m, B, n);
  int j = k - i;
  C[k] = (i < m && (j >= n || A[i] <= B[j])) ? A[i] : B[j];
}
```

`co_rank` 的循环不变量要看清：`lo` 之前的切分一定“A 取少了”，`hi` 之后一定“A 取多了”。判定“取少了”的条件是 `A[mid] <= B[j-1]`：如果 `A[mid]` 不大于 `B[j-1]`，说明 `A[mid]` 应该排在 `B[j-1]` 前面，`i` 至少要是 `mid+1`。用 `<=` 而不是 `<`，就固定了“相等时 A 先出”的规则。

这个版本每条约 21 次依赖的全局二分查找。直觉上它应该很慢：2^21 个线程 × 21 次随机读。本机实测是 **1.550 ms**（有效流量 16.8 MB，折合 10.8 GB/s）。它没有想象中那么糟，原因是相邻的 `k` 走的是几乎相同的搜索路径，一个 warp 的 32 个线程反复命中同样的几条 cache line。**这个“差得不明显”本身就是坑**：后面会看到，一个看起来更聪明的 tiled 版本，如果不处理串行部分，时间和它一模一样。

编译与运行（所有数字可复现）：

```bash
cd /tmp/pmpp-lab/ch14
nvcc -O3 -arch=sm_61 -lineinfo merge.cu -o merge
./merge small     # 13,448 个重复键/空数组用例，与 std::merge 对拍
./merge           # 2 x 2^20 基准与正确性检查
```

小规模对拍的输出：

```
[small] cases=13448 mismatch-cases: seq=0 naive=0 tiled=0 twophase=0
```

`compute-sanitizer --tool memcheck ./merge small` 在同一组用例上报告 `ERROR SUMMARY: 0 errors`。


---

## 底层机制：co-rank 的二分与正确性条件

co-rank 不是“找到第 k 小”，而是“找到把前 k 个输出切成两半的位置”。设切分为 `(i, j)`，`i+j=k`，它必须满足：

```
(1) i == 0 或 j == n 或 A[i-1] <= B[j]      // 已经取走的最后一个 A 不大于下一个 B
(2) j == 0 或 i == m 或 B[j-1] <  A[i]      // 已经取走的最后一个 B 严格小于下一个 A
```

条件 (1) 用 `<=`、条件 (2) 用 `<`，合起来就是“相等时 A 先出”的全序。“i 太小”的判定 `A[mid] <= B[j-1]` 对 `i` 单调（`i` 增大时左边不减、右边不增），所以二分成立；条件 (2) 在最终切分处自动满足。

边界情况值得单独看：

- `k = 0`：`i = 0, j = 0`。
- `k = m+n`：`i = m, j = n`。
- `A` 为空（`m=0`）：`lo = hi = 0`，全部输出来自 B。
- 重复键：`A=[1,1], B=[1]`，`k=1` 时唯一合法切分是 `i=1`；若 tie-break 写成 B 优先，`C` 仍然有序，但元素的来源顺序变了，稳定的 merge sort 会因此改变相等元素的相对次序。

本机用 40×40 以内、取值只有 0–4 的随机数组做了 **13,448 个用例**（含空数组与大量重复键），三个实现与 `std::merge` 全部逐元素一致。重复键是把 co-rank 写错时最先暴露的地方。

**稳定性不是自动的。** 设 `A = [1a, 1b]`、`B = [1c]`（下标表示原始次序）。A 优先的 merge 输出 `1a, 1b, 1c`；如果搜索条件写成 `A[mid] < B[j-1]`（严格小于），`k=1` 时会出现 `i=0` 的切分，输出 `1c` 在前，得到 `1c, 1a, 1b`。值仍然有序，但相等元素的相对次序被改变；如果这是 merge sort 的一层，上一层建立的顺序就被破坏了。merge sort 的稳定性完全依赖每一层 merge 的 tie-break 一致，这一点在 Ch 15 会再次出现。


---

## Tiled merge path：把 tile 搬进 shared memory

朴素版本每个线程独立二分。tiled 版本让一个 block 负责连续的 `T` 个输出，先由 leader 求出块起点的 co-rank，再把两段各 `T` 个元素搬进 shared，最后每个线程在 shared 里做一次小二分。

为什么每边装 `T` 个就够？因为连续 `T` 个输出最多消费 `T` 个 A 元素和 `T` 个 B 元素（`a+b=T`，且 `a<=T, b<=T`）。所以块起点 `(i0, j0)` 之后，`A[i0..i0+T)` 与 `B[j0..j0+T)` 足够覆盖这 `T` 个输出；越界位置填一个比所有 key 都大的哨兵。

```cuda
template <int T>
__global__ void merge_tiled_serial(const int* A, int m, const int* B, int n,
                                   int* C, int total) {
  __shared__ int sA[T], sB[T];
  __shared__ int i0s, j0s;
  int start = blockIdx.x * T;

  if (threadIdx.x == 0) {                 // ← 串行部分
    int i0 = co_rank(start, A, m, B, n);
    i0s = i0; j0s = start - i0;
  }
  __syncthreads();

  int i0 = i0s, j0 = j0s;
  for (int t = threadIdx.x; t < T; t += blockDim.x) {
    sA[t] = (i0 + t < m) ? A[i0 + t] : INT_MAX;
    sB[t] = (j0 + t < n) ? B[j0 + t] : INT_MAX;
  }
  __syncthreads();

  int t = threadIdx.x, k = start + t;
  if (k >= total) return;
  int i = co_rank(t, sA, T, sB, T);       // 本地二分，log2(T) 步
  int j = t - i;
  C[k] = (j >= T || (i < T && sA[i] <= sB[j])) ? sA[i] : sB[j];
}
```

这个版本的正确性依赖两个细节：块起点的 co-rank 与本地 co-rank 用**同一个 tie-break**；哨兵必须严格大于所有合法 key（本机测试的 key 在 `[0, 2^24)`，用 `INT_MAX` 安全；如果 key 可以是 `INT_MAX`，这个写法就错了）。

**失败例。** 实测结果不理想：

```
[time] naive per-output co-rank :    1.550 ms
[time] tiled, serial block start:    1.555 ms
```

tiled 没有任何加速。原因不在 tile 本身，而在那个 `if (threadIdx.x == 0)`：每个 block 的起点 co-rank 是 21 次**互相依赖**的全局加载。5 个 SM 上同时常驻 8 个 256 线程的 block，全局只有 40 个 leader 线程在做有效搜索，其余 99.6% 的线程在等。tile 越大，block 越少，串行搜索的总数下降，但常驻 block 也同比下降，时间几乎不变。这就是“tiled 把访存变整齐了，但把串行瓶颈原样留下了”。

---

## 负载均衡：切输出，不切输入

归并的负载均衡有一个与直觉相反的点：**不能把输入平均分给线程**。

```
错误：把 A 切成 P 份、B 切成 P 份，每对 (A 片, B 片) 交给一个线程
A: [0..m/P) [m/P..2m/P) ...         每片大小相同
B: [0..n/P) [n/P..2n/P) ...
        │
        ▼
输出量随数据分布剧烈变化：
  A 全小于 B 时，第一对线程输出 m/P + n/P，最后一对输出 0。
```

正确做法是沿对角线切：第 `b` 个 block 负责输出区间 `[bT, (b+1)T)`，用 co-rank 反推它需要的输入区间。这样每个 block 的输出数恒为 `T`，工作量均衡；输入的读取区间由值决定，可能偏斜，但那只影响“读多少”，不影响“写多少”。

把起点搜索从 merge kernel 里拿出来，单独发射一个 kernel 计算所有 block 的 co-rank，就消除了串行瓶颈：

```cuda
__global__ void block_coranks(const int* A, int m, const int* B, int n,
                              int T, int nblocks, int* co) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  co[b] = co_rank(b * T, A, m, B, n);
}
```

8192 个线程一次发射，全部并行做各自的 21 次搜索，一次 wave 就结束。merge kernel 只读 `co[blockIdx.x]`，不再有 leader 等待。

两阶段的 merge kernel 只负责“搬 tile + 本地二分”，不再有 leader 搜索：

```cuda
template <int T>
__global__ void merge_tiled_twophase(const int* A, int m, const int* B, int n,
                                     int* C, int total, const int* co) {
  __shared__ int sA[T], sB[T];
  int start = blockIdx.x * T;
  int i0 = co[blockIdx.x], j0 = start - i0;
  for (int t = threadIdx.x; t < T; t += blockDim.x) {
    sA[t] = (i0 + t < m) ? A[i0 + t] : INT_MAX;
    sB[t] = (j0 + t < n) ? B[j0 + t] : INT_MAX;
  }
  __syncthreads();
  int t = threadIdx.x, k = start + t;
  if (k >= total) return;
  int i = co_rank(t, sA, T, sB, T);
  int j = t - i;
  C[k] = (j >= T || (i < T && sA[i] <= sB[j])) ? sA[i] : sB[j];
}
```

启动方式：

```cuda
int nco = (total + T - 1) / T;
block_coranks<<<(nco + 127) / 128, 128>>>(A, m, B, n, T, nco, co);
merge_tiled_twophase<256><<<nco, 256>>>(A, m, B, n, C, total, co);
```


两阶段的账：co-rank 0.161 ms、merge 0.500 ms、合计 0.661 ms。co-rank kernel 只有 8192 个线程，5 个 SM 的常驻容量是 10240 个线程，一次 wave 就能全部发出去；它的随机读总量也只有 8192×21 次，远小于 merge 阶段的 2M 次写。

两阶段版本 0.661 ms，是朴素版本的 2.34 倍、单线程版本的 543 倍。注意 25.4 GB/s 仍然只有 DRAM 峰值的四分之一：瓶颈已经从“串行搜索”变成 shared 里的二分、块的调度开销与 tile 边界的重复读取。这个数字不是 merge 的上限，而是这份实现的位置。

完整的基准输出（`./merge`，median of reps，cudaEvent）：

```
[big] m=1048576 n=1048576 total=2097152, keys in [0,2^24)
[big] seq        mismatches=0
[big] naive      mismatches=0
[big] tiled      mismatches=0
[big] twophase   mismatches=0

[time] twophase T=1024 total    :    0.700 ms  (co 0.046 + merge 0.654)   24.0 GB/s useful

[time] median, cudaEvent; bytes counted = read A+B + write C = 16.8 MB
[time] seq (1 thread)          :  358.916 ms
[time] naive per-output co-rank :    1.550 ms  ( 10.8 GB/s useful)
[time] tiled, serial block start:    1.555 ms  ( 10.8 GB/s useful)
[time]   co-rank kernel         :    0.161 ms
[time]   merge kernel           :    0.500 ms
[time] twophase total           :    0.661 ms  ( 25.4 GB/s useful)
[time] speedup vs naive: serial 1.00x, twophase 2.34x; vs seq: 543x

[dup] keys mod 1024, tiled mismatches=0
```

单线程时间在不同运行间会从 359 ms 漂到 380 ms（一次 GPU 被其他进程占用时到 1.1 s），这是依赖加载链对时钟与并发的敏感；两阶段版本的 0.66 ms 在多次运行中稳定在 0.66–0.67 ms。


tile 大小也不是越大越好：

```
[time] twophase T=256  total: 0.661 ms  (co 0.161 + merge 0.500)
[time] twophase T=1024 total: 0.700 ms  (co 0.046 + merge 0.654)
```

`T=1024` 让 co-rank 从 0.161 ms 降到 0.046 ms（块数少 4 倍），但 merge kernel 从 0.500 ms 涨到 0.654 ms：1024 线程的 block 每 SM 只能放 2 个，shared 二分多了两步，尾块与调度损失更大。**co-rank 的并行化收益与 tile 的 occupancy 代价要一起算**。

---

## 成本模型：work、step 与最小流量

设两数组总长 `N = m + n`，块大小 `T`。

- **co-rank**：每个块一次二分，`O(log n)` 步依赖加载；块数 `N/T`。两阶段版本把 `N/T` 个搜索并行发射，时间从“每块一个线程、其余线程等”变成“所有搜索线程同时跑”。
- **merge**：每个输出一次 shared 二分 `O(log T)`，加一次读、一次写。总 work `O(N log T + (N/T) log n)`，step `O(log T)`（块内）。
- **最小流量**：读 `A`、读 `B`、写 `C` 共 `2N` 个元素 = 16.8 MB；本机 0.661 ms 对应 25.4 GB/s。
- **额外流量**：co-rank 数组 `4 × N/T` 字节（T=256、N=2^21 时 32 KB，可忽略）；tile 边界最多重复读 2 个元素/块，也可忽略。

把数字代进去：co-rank kernel 0.161 ms 处理 8192 个搜索线程，平均每个搜索约 20 ns；merge kernel 0.500 ms 处理 2M 个输出，平均每个 0.24 ns。后者已经接近“每个线程几条指令”的下限，再优化只能从减少指令与提高写合并效率入手。

## 对比与取舍

| 版本 | 并行度 | 每输出 work | 额外读 | 实测 (2×2^20) | 适用场景 |
|---|---|---|---|---|---|
| 单线程顺序 merge | 1 | O(1) 比较 | 0 | 358.9 ms | 基线、极小规模 |
| 朴素 per-output co-rank | 2^21 线程 | O(log n) | 无（但随机） | 1.550 ms | 实现简单、数据在 cache |
| tiled（leader 串行搜索） | 2^21 线程 | O(log n)+O(log T) | tile 边界重复 | 1.555 ms | 不推荐：串行部分吃掉收益 |
| 两阶段 merge path (T=256) | 2^21 线程 | O(log n)+O(log T) | 同上 + co 数组 32 KB | 0.661 ms | 通用 |
| 两阶段 merge path (T=1024) | 2^21 线程 | 同上 | 同上 | 0.700 ms | 块启动开销敏感时再试 |

work/step 的视角：co-rank 让每个输出做 `O(log n)` 的搜索，总 work 是 `O(n log n)`，step 是 `O(log n)`；经典的并行 merge 可以做到 `O(n)` work、`O(log n)` step，代价是更复杂的划分与同步。本课的实现优先讲清机制，不追求 work-optimal。

**什么时候不该用 GPU merge**：如果两个序列各只有几万元素，或者 merge 只是一个大 kernel 里的一小步，PCIe 往返和 launch 开销会吃掉全部收益；如果序列已经有序且只需流式合并，CPU 的缓存与分支预测往往更划算。GPU merge 的甜点区是“序列大到必须并行、且 merge 位于 GPU 常驻数据流中”。

---

## 踩雷集锦

1. **把输入平均切给线程**。错误直觉：“A 和 B 各切 P 份，工作量就均匀了。”正确认识：输出量由值决定，偏斜输入下有的线程做 0 个工作，有的做 2m/P 个。要切输出区间，用 co-rank 反推输入。
2. **tile 只加载 T/2 个元素**。错误直觉：“T 个输出大概一半来自 A、一半来自 B。”正确认识：极端情况下 T 个输出全部来自同一个数组，每边都必须能装下 T 个。
3. **co-rank 与 merge 步骤的 tie-break 不一致**。错误直觉：“相等时取谁都行，反正值一样。”正确认识：值一样但来源顺序不一样；对 merge sort 的稳定性、对“先 A 后 B”的约定都会出错。搜索用 `<=` 判定“i 太小”，合并时也必须 `A[i] <= B[j]` 取 A。
4. **哨兵用了 `INT_MAX` 却允许 key 等于 `INT_MAX`**。错误直觉：“最大值当哨兵总是安全。”正确认识：哨兵必须严格大于所有合法 key，否则尾块会把哨兵写进输出。
5. **把 leader 的串行 co-rank 留在 merge kernel 里**。错误直觉：“一个 block 只有一个线程搜索，其他线程能盖住延迟。”正确认识：被盖住的是那一个线程的延迟，不是它的工作量；block 内 255 个线程在 barrier 上等，实测与朴素版本打平。
6. **忽略最后一块越界**。错误直觉：“total 一定是 T 的倍数。”正确认识：`total = m+n` 任意；写之前必须 `if (k >= total) return`，否则越界写会静默破坏相邻内存。

---

## 进阶：再往深一层

**并行 co-rank**。一个 block 的起点搜索也可以并行：让 32 个 lane 各探测一个候选切分，用 ballot 把范围缩到 1/32，约 `log32(n)` 轮。这把 leader 的 21 次依赖加载变成 5 轮并行加载，是把两阶段再合成一个 kernel 的常见做法。

**多路 merge**。把 `k` 个有序序列合并，co-rank 变成在 `k` 维超平面上找切分；两路是 `k=2` 的特例。外部排序、LSM-tree 的 compaction 会用多路 merge，代价是每步要在 `k` 个候选里找最小（堆或排序网络）。

**块大小的粒度**。两阶段版本的时间由 `N/T` 个 co-rank、`N/T` 个 block 与 `N` 个输出共同决定；`T` 太小时块调度与 co-rank 数组的固定开销上升，太大时 occupancy 与尾块浪费上升。本机 256 是一个局部最优点，换 GPU（SM 数、shared 容量不同）要重新扫一遍。

**与 scan 的关系**。merge path 的切分点是“数据相关的输出边界”，scan 的切分点是“固定的下标边界”。可以把 co-rank 看成一次“按值触发的 search”，而 scan 是“按位置触发的 search”；Ch 15 的 radix sort 每一 pass 的 histogram + scan 正是把“值的分布”变成“输出的位置”。这条线从 merge 一直连到排序、稀疏矩阵与图遍历。

**放进 merge sort 里看。** 自底向上 merge sort 的第 `l` 层把 `2^l` 个长度为 `N/2^l` 的有序段两两合并，共 `log N` 层。每层都要读一遍、写一遍整个数组，总流量 `O(N log N × 8B)`；这就是 merge sort 在 GPU 上的主要成本。把每层拆成“co-rank 边界 + merge”两个 kernel，恰好对应本章的两阶段结构：边界计算是 `N/T` 个独立搜索，merge 是 `N` 个独立输出。Ch 15 会把这条路线与 radix sort、bitonic sort 放在一张表里比较。

**work 与带宽的账**。两路 merge 的最小流量是读 `m+n` 个元素、写 `m+n` 个元素，即 16.8 MB；本机 0.661 ms 对应 25.4 GB/s，离 90 GB/s 的可达带宽还有 3.5 倍。想继续压，要么减少 tile 边界的重复读，要么把 co-rank 与 merge 融合以减少一次 kernel 的启动与中间数组。

---

## 动手练习

1. 把 `block_coranks` 改成 32 线程协作的并行二分，测它相对 0.161 ms 的变化。
2. 用 `T=512` 重跑两阶段版本，画出 `T` 与 co-rank 时间、merge 时间的曲线，解释拐点。
3. 写一个 4 路 merge：一次合并 4 个有序数组，co-rank 改成三维搜索。先用小数组对拍 `std::merge` 两次。
4. 把 tie-break 改成“B 优先”（搜索用 `<`，合并用 `B[j] < A[i]` 取 B），用重复键数组验证输出仍然有序、但相等元素的来源顺序相反。
5. 用 `cudaEvent` 分别计时 co-rank 与 merge，再与一次融合 kernel 对比，量化“多一次 launch”的成本。

---

## 本章重点整理

- 归并的输出下标是静态的，输入下标是数据相关的；这是 Part II 第一个“动态输入识别”模式。
- co-rank 是 merge path 与对角线 `i+j=k` 的交点，二分 `O(log n)` 求得；正确性由两条不等式与统一的 tie-break 保证。
- 朴素 per-output 版本 1.55 ms；tiled 但 leader 串行搜索仍是 1.56 ms；把块起点搜索拆成独立 kernel 后降到 0.66 ms。
- 负载均衡必须切输出（每块固定 T 个），不能切输入（输出量随值偏斜）。
- 偏斜输入下，4096 个块从 A 取 0 个元素、4096 个块取满 256 个：静态输入划分不可能正确。
- 25.4 GB/s 说明瓶颈已从串行搜索转移到 shared 二分、调度与边界重复读；merge 还不是带宽受限。

## 自我检核

- [ ] 不看笔记，能画出 merge path 和一条对角线，并说出交点代表什么。
- [ ] 能写出 co-rank 的两条正确性不等式，并解释为什么相等时用 `<=`。
- [ ] 能解释“连续 T 个输出最多各消费 T 个输入”，以及为什么 tile 要每边装 T 个。
- [ ] 能说清为什么 tiled 版本的 leader 搜索会让它和朴素版本打平。
- [ ] 能用一个偏斜输入的例子说明“按输入切分”为什么不均衡。
- [ ] 拿到一个 merge 变体，能估算它的 work、step 和最小流量。

## 延伸阅读

- **PMPP 4th ed., Chapter 12 “Merge: An Introduction to Dynamic Input Data Identification”**
  - 读什么：12.1–12.4 节，co-rank 的推导、tiled merge 与负载均衡两节。
  - 学到什么：本章的蓝本；书中对“为什么不能静态划分”的图示值得对照。
  - 前提：读完本课 Ch 12（reduction）与 Ch 13（scan），知道 shared memory 与 barrier。
- **Green, McColl, Bader, “Merge Path — Parallel Merging Made Simple” (IPDPSW 2012)**
  - 读什么：第 3–4 节，merge path 的定义与 GPU 实现。
  - 学到什么：co-rank 的另一种推导；如何把路径搜索并行化。
  - 前提：能读英文会议论文，熟悉二分与前缀和。
- **NVIDIA CUB 文档，“DeviceMergeSort”**
  - 读什么：`DeviceMergeSort::SortPairs` 的接口与 “Performance Tuning” 一节。
  - 学到什么：生产级 merge sort 如何分块、如何处理稳定性与负载均衡。
  - 前提：会写 CUDA，能编译 CUB 示例。
- **Harris, “Parallel Prefix Sum (Scan) with CUDA” (GPU Gems 3, Ch 39)**
  - 读什么：多 block scan 的两阶段（reduce-then-scan）结构。
  - 学到什么：本章两阶段 co-rank 与 scan 的两阶段是同一个“先算边界、再填充”的结构。
  - 前提：读过 Ch 13。

> 下一章把 merge 放进更大的问题：排序。radix sort 的每一 pass 都是 histogram + scan + scatter，bitonic sort 是一个固定的比较网络，merge sort 则反复调用本章的 merge。

→ [Ch 15 排序：radix、bitonic 与 merge sort 的取舍](./15-sorting.md)
