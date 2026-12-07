# Ch 18 — 图遍历：CSR、frontier 与 direction-optimizing BFS

> **目标**：把稀疏矩阵的 CSR 思路迁移到图上，理解 BFS 的 frontier 为什么会随层数剧烈变化；能实现 top-down BFS，用 `atomicCAS` 保证每个顶点只入队一次；能用 frontier 规模解释 direction-optimizing 为什么在中间层切换到 bottom-up，并把本机 16M 条边的 BFS 从 42.85 ms 降到 10.30 ms。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，640 FP32 lane，2 GiB，112.1 GB/s，L2 1 MiB），CUDA 12.4.131。实验在 `/tmp/pmpp-lab/ch18/`，编译命令 `nvcc -O3 -arch=sm_61 -lineinfo bfs_topdown.cu -o bfs_topdown`。本章输出为本机实测；并发占用 GPU 时绝对时间会变慢。

---

## 为什么需要这个？

图遍历是稀疏矩阵 SpMV 的“不规则版”：SpMV 每一行至少有一个固定的非零结构，BFS 的活跃顶点集合（frontier）却会随层数从 1 涨到几十万，再掉回 0。同一个 kernel，在 frontier 很小时只有几十个线程有活干，在 frontier 很大时又会被原子操作和随机访存拖住。

BFS 不只是“图算法课上的练习题”。社交网络的最短路径、网页的链接分析、编译器的调用图、点云分割的连通分量、推荐系统的多跳邻居，底层都是 BFS 或它的变体。它们的共同点是：**数据规模大、访存随机、每层的工作量变化剧烈**。这三条决定了 BFS 的性能不能靠“把 block 调大”解决，必须让算法方向跟着 frontier 规模变。

这一章用一张 100 万顶点、1600 万条有向边的随机无向图，把 top-down BFS 的瓶颈、frontier 的波形、direction-optimizing 的收益量化。

---

## 先建立直觉：BFS 是一圈一圈的波

```
level 0:            [0]
                   / | \
level 1:          a  b  c
                 / \  |
level 2:        d  e  f
                 \  /
level 3:          g

frontier = 当前这一圈还没访问过的顶点
next     = 下一圈要访问的顶点
```

BFS 的核心不是“递归地访问邻居”，而是维护两个集合：

- `frontier`：当前层的顶点列表；
- `next`：下一层的顶点列表，初始为空。

每一层做三件事：遍历 `frontier` 里每个顶点的邻居；如果邻居没访问过，就标记访问并追加到 `next`；最后交换 `frontier` 和 `next`。这个“层同步”模型天然适合 GPU：同一层的顶点互不依赖，可以并行扩展。

“访问过”这个标记必须用原子操作抢。两个线程同时看到同一个未访问邻居时，只能有一个把它写进 `next`；否则同一个顶点会在下一层出现两次，后面的层数会指数级膨胀。top-down BFS 用 `atomicCAS(&dist[v], -1, level)` 做这件事：`-1` 表示未访问，抢到的线程把 `dist[v]` 改成当前层号，并追加到 `next`。

---

## 图表示：边列表、CSR 与邻接表

| 表示 | 存什么 | 无权重图的字节/边 | 邻居遍历 | 适合 | 主要问题 |
|---|---|---:|---|---|---|
| 边列表 | `(src, dst)` | 8 | 需要先按 src 排序/分桶 | 构图、流式输入 | BFS 不能直接按顶点取邻居 |
| CSR | `rowPtr[n+1]`, `col[m]` | 4（偏移均摊） | `[rowPtr[v], rowPtr[v+1])` | GPU 上的 BFS/SpMV | 构图要两遍扫描；动态图插入困难 |
| 邻接表（指针） | 每顶点一个链表 | 8 + 指针 | 指针追逐 | CPU 上的动态图 | GPU 上无法合并访存，最坏情况 |
| 位图（visited） | 每顶点 1 bit | 0.125 | 位运算 | 只关心“是否访问” | 不能存距离；原子位操作更贵 |

本章用 CSR。构图分两遍：第一遍数每个顶点的度，第二遍按前缀和填 `col`。随机无向图要对每条边加两次（`v→u` 和 `u→v`），所以 100 万顶点、每顶点 8 条出边，最终 CSR 里有 1600 万条有向边。

```
rowPtr: 0   17  35  52 ...        // 每个顶点的邻居区间
col:    [ ... 16 个邻居 ... ]     // 目标顶点编号
```

CSR 的优点是邻居区间连续，`for k in [rowPtr[v], rowPtr[v+1])` 可以直接展开；缺点是构图后不能高效插入边。动态图要么用分批重建 CSR，要么用“CSR + 增量边列表”的混合结构。

---

## 底层机制：top-down BFS 的三次访存

每个 frontier 顶点 `u` 的扩展要做三次访存：

1. 读 `rowPtr[u]` 和 `rowPtr[u+1]`，拿到邻居区间；
2. 读 `col[k]`，拿到邻居编号；
3. 对每个邻居 `v` 做 `atomicCAS(&dist[v], -1, level)`；如果抢到，`atomicAdd(nextCount, 1)` 并写 `next[pos] = v`。

这三步里，第 2 步是随机的：`col[k]` 的地址由图的拓扑决定，不随线程编号连续。第 3 步更贵：`dist[v]` 是随机地址上的原子操作，frontier 越大，原子冲突和 cache line 争用越明显。

```
thread 0: u=100 -> neighbors 7, 900, 42 ...
thread 1: u=101 -> neighbors 88, 3, 501 ...
thread 2: u=102 -> neighbors 77, 12, 999 ...
             │
             ▼
       col 数组的访问地址分散；dist 的 atomicCAS 也分散
```

top-down 的优点是“只访问 frontier 的边”，在 frontier 小时非常高效；缺点是 frontier 大时，每条边都要一次原子，且 `next` 的写入顺序由原子决定，访存不合并。

---

## 实验：100 万顶点随机图上的 top-down BFS

图的生成是确定性的：每个顶点 `v` 用 `mix32(v * 0x9e3779b9 + d * 0x85ebca6b)` 生成 8 个目标 `u`，再把每条边反向加一次，得到无向图。`N=1,000,000`，`D=8`，CSR 有 1600 万条有向边，存储 64.8 MiB。源点是 0。

top-down kernel 的核心就是三层循环：

```cuda
for (int i = idx; i < fcount; i += stride) {
  int u = frontier[i];
  for (int k = rowPtr[u]; k < rowPtr[u + 1]; ++k) {
    int v = col[k];
    if (atomicCAS(&dist[v], -1, level) == -1) {
      int pos = atomicAdd(nextCount, 1);
      next[pos] = v;
    }
  }
}
```

top-down 核心实验代码（含 CPU 对拍与 5 次计时；bottom-up/混合版见正文）：

<details>
<summary>点开 top-down 核心代码（bfs_topdown.cu）</summary>

```cuda
// Ch18 experiment: random undirected graph + top-down BFS
// Build: nvcc -O3 -arch=sm_61 -lineinfo bfs_topdown.cu -o bfs_topdown
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <queue>
#include <algorithm>
#include <cuda_runtime.h>

#define CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while(0)

static inline uint32_t mix32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}

struct Graph {
  int n = 0;
  long long m = 0;          // directed edges stored in CSR
  std::vector<int> rowPtr, col;
};

// Deterministic random undirected graph, out-degree D per vertex before symmetrization.
Graph build_random(int n, int D) {
  Graph g; g.n = n;
  std::vector<int> deg(n, 0);
  auto target = [&](int v, int d) {
    uint32_t u = mix32((uint32_t)v * 0x9e3779b9u + (uint32_t)d * 0x85ebca6bu) % (uint32_t)n;
    if ((int)u == v) u = (u + 1) % (uint32_t)n;
    return (int)u;
  };
  for (int v = 0; v < n; ++v) {
    for (int d = 0; d < D; ++d) { int u = target(v, d); deg[v]++; deg[u]++; }
  }
  g.rowPtr.resize(n + 1); g.rowPtr[0] = 0;
  for (int v = 0; v < n; ++v) g.rowPtr[v + 1] = g.rowPtr[v] + deg[v];
  g.m = g.rowPtr[n];
  g.col.resize(g.m);
  std::vector<int> cur(g.rowPtr.begin(), g.rowPtr.end() - 1);
  for (int v = 0; v < n; ++v) {
    for (int d = 0; d < D; ++d) {
      int u = target(v, d);
      g.col[cur[v]++] = u;
      g.col[cur[u]++] = v;
    }
  }
  return g;
}

static void cpu_bfs(const Graph& g, int src, std::vector<int>& dist) {
  dist.assign(g.n, -1);
  std::queue<int> q; dist[src] = 0; q.push(src);
  while (!q.empty()) {
    int u = q.front(); q.pop();
    for (int k = g.rowPtr[u]; k < g.rowPtr[u + 1]; ++k) {
      int v = g.col[k];
      if (dist[v] == -1) { dist[v] = dist[u] + 1; q.push(v); }
    }
  }
}

__global__ void bfs_topdown(const int* __restrict__ rowPtr, const int* __restrict__ col,
                            const int* __restrict__ frontier, int fcount,
                            int* __restrict__ next, int* __restrict__ nextCount,
                            int* __restrict__ dist, int level) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (int i = idx; i < fcount; i += stride) {
    int u = frontier[i];
    for (int k = rowPtr[u]; k < rowPtr[u + 1]; ++k) {
      int v = col[k];
      if (atomicCAS(&dist[v], -1, level) == -1) {
        int pos = atomicAdd(nextCount, 1);
        next[pos] = v;
      }
    }
  }
}

int main() {
  cudaDeviceProp p; CHECK(cudaGetDeviceProperties(&p, 0));
  printf("device: %s sm_%d%d SMs=%d\n", p.name, p.major, p.minor, p.multiProcessorCount);

  const int N = 1000000, D = 8, SRC = 0;
  printf("building random undirected graph: N=%d, out-degree=%d, target edges=%d\n", N, D, 2 * N * D);
  Graph g = build_random(N, D);
  printf("graph: rows=%d directed_edges=%lld avg_degree=%.2f storage=%.1f MiB\n",
         g.n, g.m, (double)g.m / g.n,
         (g.rowPtr.size() * 4.0 + g.col.size() * 4.0) / 1048576.0);
  std::vector<int> cpuDist; cpu_bfs(g, SRC, cpuDist);
  long long reached = 0; int maxd = 0;
  for (int v = 0; v < N; ++v) if (cpuDist[v] >= 0) { reached++; maxd = std::max(maxd, cpuDist[v]); }
  printf("cpu bfs: reached=%lld (%.3f%%), max_distance=%d\n", reached, 100.0 * reached / N, maxd);

  int *dr, *dc, *ddist, *dfront, *dnext, *dcount;
  CHECK(cudaMalloc(&dr, (N + 1) * sizeof(int)));
  CHECK(cudaMalloc(&dc, g.m * sizeof(int)));
  CHECK(cudaMalloc(&ddist, N * sizeof(int)));
  CHECK(cudaMalloc(&dfront, N * sizeof(int)));
  CHECK(cudaMalloc(&dnext, N * sizeof(int)));
  CHECK(cudaMalloc(&dcount, sizeof(int)));
  CHECK(cudaMemcpy(dr, g.rowPtr.data(), (N + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dc, g.col.data(), g.m * sizeof(int), cudaMemcpyHostToDevice));

  std::vector<float> times;
  std::vector<int> gpuDist;
  std::vector<int> levelSizes;
  for (int iter = 0; iter < 5; ++iter) {
    CHECK(cudaMemset(ddist, 0xff, N * sizeof(int)));
    int srcDist = 0; CHECK(cudaMemcpy(ddist + SRC, &srcDist, sizeof(int), cudaMemcpyHostToDevice));
    int zero = 0; CHECK(cudaMemcpy(dcount, &zero, sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dfront, &SRC, sizeof(int), cudaMemcpyHostToDevice));
    int fcount = 1, level = 1;
    levelSizes.clear(); levelSizes.push_back(1);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    while (fcount > 0 && level <= maxd + 1) {
      CHECK(cudaMemcpy(dcount, &zero, sizeof(int), cudaMemcpyHostToDevice));
      int block = 256, grid = std::min(4096, (fcount + block - 1) / block);
      bfs_topdown<<<grid, block>>>(dr, dc, dfront, fcount, dnext, dcount, ddist, level);
      CHECK(cudaMemcpy(&fcount, dcount, sizeof(int), cudaMemcpyDeviceToHost));
      std::swap(dfront, dnext);
      levelSizes.push_back(fcount);
      ++level;
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1); times.push_back(ms);
    if (iter == 0) {
      gpuDist.resize(N); CHECK(cudaMemcpy(gpuDist.data(), ddist, N * sizeof(int), cudaMemcpyDeviceToHost));
    }
    printf("  run %d: %.3f ms  levels=%zu\n", iter + 1, ms, levelSizes.size());
  }
  std::sort(times.begin(), times.end());
  printf("bfs time median=%.3f ms (min=%.3f max=%.3f)\n", times[2], times[0], times[4]);

  long long mism = 0, gpuReached = 0; int gpuMax = 0;
  for (int v = 0; v < N; ++v) {
    if (gpuDist[v] != cpuDist[v]) {
      if (mism < 5) printf("  mismatch v=%d cpu=%d gpu=%d\n", v, cpuDist[v], gpuDist[v]);
      ++mism;
    }
    if (gpuDist[v] >= 0) { gpuReached++; gpuMax = std::max(gpuMax, gpuDist[v]); }
  }
  printf("verify: mismatches=%lld reached=%lld (%.3f%%) max_distance=%d %s\n",
         mism, gpuReached, 100.0 * gpuReached / N, gpuMax, mism == 0 ? "OK" : "FAIL");
  printf("frontier sizes:");
  for (size_t i = 0; i < levelSizes.size() && i < 12; ++i) printf(" %d", levelSizes[i]);
  printf("%s\n", levelSizes.size() > 12 ? " ..." : "");
  // arithmetic intensity / traffic accounting
  double bytes = (double)g.m * 8.0 + (double)N * 4.0 * 3.0; // col+rowPtr reads + dist/frontier/next
  printf("logical traffic: %.1f MiB, effective %.1f GB/s at median time\n",
         bytes / 1048576.0, bytes / times[2] / 1e6);
  cudaFree(dr); cudaFree(dc); cudaFree(ddist); cudaFree(dfront); cudaFree(dnext); cudaFree(dcount);
  return 0;
}
```

</details>

本机输出（`/tmp/pmpp-lab/ch18/topdown.log`，GPU 空闲窗口；混合版数字来自同目录完整 `bfs.cu` 的另一轮）：

```
device: NVIDIA GeForce GTX 1050 sm_61 SMs=5
building random undirected graph: N=1000000, out-degree=8, target edges=16000000
graph: rows=1000000 directed_edges=16000000 avg_degree=16.00 storage=64.8 MiB
cpu bfs: reached=1000000 (100.000%), max_distance=6
  run 1: 43.012 ms  levels=8
  run 2: 42.889 ms  levels=8
  run 3: 42.894 ms  levels=8
  run 4: 42.817 ms  levels=8
  run 5: 42.821 ms  levels=8
bfs time median=42.889 ms (min=42.817 max=43.012)
verify: mismatches=0 reached=1000000 (100.000%) max_distance=6 OK
frontier sizes: 1 22 322 4970 73555 634702 286428 0
logical traffic: 133.5 MiB, effective 3.3 GB/s at median time
```

正确性：CPU BFS 和 GPU BFS 逐顶点比较，`mismatches=0`；100 万顶点全部可达，最大距离 6。`compute-sanitizer --tool memcheck` 报 `0 errors`，`racecheck` 报 `0 hazards`。

性能账：1600 万条边 / 42.889 ms ≈ **3.73 亿条边/秒**，按逻辑流量 133.5 MiB 算是 3.3 GB/s。这个数字远低于 112.1 GB/s，原因不是“GPU 不会做 BFS”，而是随机访存 + 每条边一次原子 + 5 个 SM 的规模。混合版把同一张图做到 10.295 ms，约 **15.5 亿条边/秒**。

---

## frontier 的波形：为什么中间层最贵

本图的 frontier 大小：

| 步骤 | 入口 frontier | 方向 | 下一层 |
|---:|---:|---|---:|
| 1 | 1 | top-down | 22 |
| 2 | 22 | top-down | 322 |
| 3 | 322 | top-down | 4,970 |
| 4 | 4,970 | top-down | 73,555 |
| 5 | 73,555 | bottom-up | 634,702 |
| 6 | 634,702 | bottom-up | 286,428 |
| 7 | 286,428 | bottom-up | 0 |

波形是“先指数涨、再指数掉”：

```
frontier
634k |                         ██
     |                       ██  ██
     |                     ██      ██
 73k |                 ██              ██
     |             ██
  5k |         ██
 322 |     ██
  22 |  ██
   1 |█
     +------------------------------------ level
       0 1 2 3 4 5 6 7
```

top-down 的成本正比于“frontier 的边数”，所以在第 1–4 层很便宜；到第 5 层 frontier 63 万，几乎每个顶点都要扩展 16 条边，原子操作把延迟拉满。bottom-up 的成本正比于“所有未访问顶点 × 检查邻居”，在第 5–6 层反而划算，因为它不需要为每条边做原子：每个未访问顶点自己“拉”一个已经访问的邻居，找到就停。

---

## direction-optimizing：让方向跟着 frontier 变

两种方向的代价模型：

| 方向 | 工作 | 何时便宜 | 何时贵 |
|---|---|---|---|
| top-down（push） | 遍历 frontier 的边，原子抢邻居 | frontier 小 | frontier 大，原子多 |
| bottom-up（pull） | 扫描所有未访问顶点，找 level-1 邻居 | frontier 大，未访问顶点少 | frontier 小，扫全图做少量工作 |

切换规则可以写成：如果 `frontier_size > threshold`，这一层用 bottom-up；否则用 top-down。本章取 `threshold = N/16 = 62,500`，所以模式是 `TTTTBBB`：第 1–4 层 top-down，第 5–7 层 bottom-up。

bottom-up 的 kernel：

```cuda
for (int v = idx; v < n; v += stride) {
  if (dist[v] != -1) continue;
  for (int k = rowPtr[v]; k < rowPtr[v + 1]; ++k) {
    if (dist[col[k]] == level - 1) {
      dist[v] = level;
      int pos = atomicAdd(nextCount, 1);
      next[pos] = v;
      break;
    }
  }
}
```

它也有原子（追加 `next`），但每个顶点最多一次，而不是每条边一次；并且找父节点时一旦命中就 `break`，不会把整行邻居读完。代价是每层都要扫描 `N` 个顶点，即使 frontier 很小；所以它只在“未访问顶点已经不多”时划算。

实测：top-down 42.889 ms，混合版 10.295 ms，**4.16×**。混合版仍然比理论带宽低很多（13.6 GB/s 逻辑流量），因为它还是随机图、还是每层同步、还是有原子；但方向切换把最贵的两层从“每条边一次原子”换成了“每个顶点一次检查”。

阈值不是魔法。`N/16` 只是本图的经验值；Beamer 等人的做法会根据 frontier 的边数、已访问比例、平均度动态估计。换一张图（网格图、幂律图、道路图），最优点会移动；正确的方法是先把每层的 `frontier_size` 和两种方向的耗时打出来，再选阈值。

---

## 动态数据结构：frontier 怎么放

最简单的实现是三个长度为 `N` 的数组：

```
frontier[N]   当前层顶点
next[N]       下一层顶点
dist[N]       距离/访问标记（-1 未访问）
```

每层结束后交换 `frontier` 和 `next`，`nextCount` 清零。这样每个顶点最多进入 `next` 一次，`next` 不会溢出；代价是 3×4 MB = 12 MB 的固定缓冲，对大图可以接受。

几个容易踩的坑：

1. **每层 `cudaMalloc` 一个 frontier**：分配和释放会串行化，而且每层大小不可预测；预分配 `N` 大小的双缓冲更稳。
2. **用 `queue` 动态扩容**：GPU 上没有便宜的动态数组；`atomicAdd` 得到的 `pos` 必须落在已分配容量内。容量按 `N` 预留，或者用 prefix sum 压缩。
3. **visited 用 `int` 还是 bitmap**：`int` 4 MB，bitmap 128 KB；bitmap 省流量，但原子位操作更复杂，且 bottom-up 需要频繁读邻居的访问位。先测量再换。
4. **每层都做 `cudaMemcpy` 同步**：本章 7 层，每次同步几微秒，相对 42 ms 可忽略；如果图有几千层（道路图），同步和 launch 开销就会变成主项，需要考虑 persistent kernel 或 CUDA graph。

---

## 对比与取舍

| 方案 | 本机时间 | 边吞吐 | 优点 | 缺点 |
|---|---:|---:|---|---|
| top-down BFS | 42.889 ms | 3.73 亿边/s | 实现简单，frontier 小时高效 | frontier 大时原子/随机写爆炸 |
| bottom-up BFS | 未单独计时 | — | 大 frontier 时无逐边原子 | 小 frontier 时扫全图，浪费 |
| direction-optimizing | 10.295 ms | 15.5 亿边/s | 按层切换，兼顾两端 | 阈值要调；两套 kernel 维护成本 |
| CPU BFS | 未计时 | — | 正确性参考 | 没有本机 CPU 时间，不能直接比加速比 |

选择建议：

- 图是网格/道路这类“frontier 形状规则、层数多”的图：top-down 往往够用，重点优化 frontier 压缩和 bitmap。
- 图是社交/网页这类“直径小、中间层 frontier 巨大”的图：direction-optimizing 的收益最大，本章的 4.16× 就是这一类。
- 图是动态更新的：CSR 重建成本高，考虑“静态 CSR + 增量边列表”，或者用支持动态图的框架。

---

## 踩雷集锦

### 1. “BFS 是计算密集型，应该优化邻居循环”

**错误直觉**：BFS 每层做很多边遍历，应该像矩阵乘一样优化算术。

**正确认识**：BFS 的每条边只做一次比较和一次原子，算术强度极低；瓶颈是随机访存、原子延迟和 frontier 的负载不均。优化方向是减少原子、提高合并、切换方向，而不是把邻居循环展开得更漂亮。

### 2. “frontier 越大，BFS 一定越慢”

**错误直觉**：frontier 大意味着工作量大，所以一定更慢。

**正确认识**：frontier 大时 top-down 确实更慢，因为每条边都要原子；但 bottom-up 在这个阶段反而更快，因为未访问顶点少，每个顶点很快就能找到一个已访问邻居。性能取决于“方向 × frontier 规模”的组合，不是单调关系。

### 3. “访问标记用普通写就行，反正只有一个线程会写”

**错误直觉**：每个邻居只被一个线程处理，`dist[v] = level` 不需要原子。

**正确认识**：同一个 `v` 可能同时是多个 frontier 顶点的邻居；两个线程会同时读到 `dist[v] == -1`，然后都写、都追加到 `next`。结果 `v` 在下一层出现两次，层数错乱、frontier 膨胀。必须用 `atomicCAS` 抢写权。

### 4. “源点的距离也初始化成 1，方便从第一层开始数”

**错误直觉**：BFS 从 level 1 开始，源点就设成 1。

**正确认识**：源点的距离是 0，第一层邻居才是 1。我第一次跑的时候把源点写成 1，输出是：

```
mismatch v=0 cpu=0 gpu=1
verify: mismatches=1 reached=1000000 (100.000%) max_distance=6 FAIL
```

只差一个初始化，整个距离数组全部偏移 1。BFS 的 level 语义要用 `N=1` 的最小例子钉死。

### 5. “重复边只是多算几次，不影响正确性，所以不用管”

**错误直觉**：随机图有重复边，BFS 反正会去重，性能不会差太多。

**正确认识**：重复边不影响距离正确性，但会让 top-down 多做原子和访存；在幂律图里，重复边和自环可能占很大比例。构图后按 `col` 排序去重，或者生成时用集合/排序，能显著减少无效工作。

### 6. “每层重新分配 frontier 最灵活”

**错误直觉**：每层大小不一样，动态分配最省内存。

**正确认识**：GPU 的 `cudaMalloc` 是同步且昂贵的；每层分配会把 kernel launch 串行化，还会造成碎片。预分配 `N` 大小的双缓冲，用 `atomicAdd` 计数器控制有效长度，才是常规做法。

---

## 进阶：再往深一层

1. **warp-aggregated / block-aggregated 原子**：一个 warp 内先把要访问的邻居去重，由 leader 做一次 `atomicCAS`，减少原子次数。Merrill 等人的“Scalable GPU Graph Traversal”把 frontier 扩展做成 merge-path，进一步提升吞吐。
2. **bitmap visited + bottom-up**：bottom-up 只关心“是否访问”，用 bitmap 把 4 MB 压到 128 KB，减少 cache 压力；代价是位运算和原子位操作。
3. **多 GPU 分区**：按顶点切分会让跨分区的边变成远程访问；按边切分（edge cut）会复制顶点。选择取决于图的度分布和互连带宽。
4. **动态图/增量 BFS**：图更新后只重算受影响的部分，而不是整图重跑；需要维护 level 结构和受影响顶点集合。
5. **框架**：Gunrock、GraphBLAST、cuGraph 把 frontier、方向切换、负载均衡封装成前端；读它们的 operator 实现，比从头写一个 BFS 更能理解工程取舍。

---

## 动手练习

1. 把源点从 0 改成 500,000，重跑 top-down 和混合版；记录 frontier 波形和最大距离，解释为什么最大距离可能变。
2. 把随机图的出度从 8 改成 2、4、16，重跑 BFS；画出“平均度 vs 边吞吐”的曲线，解释什么时候原子成为主瓶颈。
3. 把阈值从 `N/16` 改成 `N/8`、`N/32`、`N/64`，记录混合版的模式和总时间；找出本图的最优阈值。
4. 实现一个 bitmap visited 版本，和 `int dist` 版本对比内存占用与时间；讨论 bottom-up 下哪个更快。
5. 构造一个 1024×1024 网格图（每个顶点连上下左右），跑 top-down BFS；和随机图对比 frontier 波形、层数、边吞吐。
6. 用 `compute-sanitizer --tool racecheck` 跑一个**故意去掉** `atomicCAS`、改成普通写的版本，观察它是否报 hazard；再恢复，确认报告消失。

---

## 本章重点整理

- 图用 CSR 存：`rowPtr[n+1]` + `col[m]`，邻居区间连续；动态插入困难。
- top-down BFS 用 `atomicCAS` 抢访问权，每个顶点只进 `next` 一次；frontier 小时高效，大时被原子拖慢。
- 本机随机图：100 万顶点、1600 万条有向边、64.8 MiB；top-down 42.889 ms，约 3.73 亿边/s。
- frontier 波形：1 → 22 → 322 → 4,970 → 73,555 → 634,702 → 286,428 → 0；中间层最贵。
- direction-optimizing 在 frontier 超过阈值时切 bottom-up，本机 10.295 ms，4.16×。
- 动态数据结构用预分配双缓冲，不要每层 `cudaMalloc`；visited 用 int 还是 bitmap 要按访存模式权衡。

## 自我检核

- [ ] 能画出 BFS 的 frontier/next 双缓冲，并解释为什么每个顶点最多进 `next` 一次。
- [ ] 能写出 top-down BFS 的 `atomicCAS` 抢写逻辑，并解释普通写为什么会重复入队。
- [ ] 能根据 frontier 大小判断该用 top-down 还是 bottom-up，并说出两边的代价模型。
- [ ] 能解释本机 42.889 ms 为什么只有 3.3 GB/s 逻辑带宽，以及混合版为什么能到 15.5 亿边/s。
- [ ] 能说出 CSR、边列表、邻接表在 GPU 上的取舍。
- [ ] 能解释源点距离初始化错 1 会导致什么，以及如何用最小例子验证。

## 延伸阅读

- **PMPP 4th ed., Chapter 15 “Graph Traversal”**
  - 读什么：15.1–15.4 节，CSR 图表示、top-down/bottom-up BFS、frontier 与方向切换。
  - 学到什么：原书如何把 BFS 映射到 GPU；本章用随机图补了本机实测和阈值实验。
  - 前提：读完 Ch 14 的稀疏矩阵与 Ch 12 的 reduction。
- **Beamer, Asanovic, Patterson, “Direction-optimizing Breadth-First Search”** — SC 2012
  - 读什么：第 3–5 节的 top-down/bottom-up 代价模型与切换启发式。
  - 学到什么：direction-optimizing 的原始动机；为什么中间层要换方向。
  - 前提：理解 BFS 与 CSR。
- **Merrill, Garland, Grimshaw, “Scalable GPU Graph Traversal”** — PPoPP 2012
  - 读什么：frontier 的 merge-path、warp-aggregated 原子、负载均衡。
  - 学到什么：如何把 top-down 的逐边原子降下来；本章混合版的工程化版本。
  - 前提：能读 GPU 扫描/归约与原子代码。
- **Wang et al., “Gunrock: A High-Performance Graph Processing Library on the GPU”** — PPoPP 2016
  - 读什么：frontier 抽象、operator 组合、direction-optimizing 的工程实现。
  - 学到什么：生产级图框架如何把本章的 kernel 组织成可复用组件。
  - 前提：用过至少一个图处理框架。
- **Harish & Narayanan, “Accelerating Large Graph Algorithms on the GPU using CUDA”** — HiPC 2007
  - 读什么：早期 GPU BFS 的顶点/边并行映射与 frontier 队列。
  - 学到什么：在原子和共享内存都更弱的年代，BFS 是怎么做的；对比今天的优化。
  - 前提：基本的 CUDA 线程模型。

> 图遍历把“不规则”推到了极限：frontier 每层都在变，负载均衡没有一劳永逸的解。下一章进入深度学习，看另一种“规则但不规则”的 workload：卷积、GEMM 与 attention 如何用 tiling 把访存压下来。

→ [Ch 19 深度学习：从神经元到卷积网络与 GEMM](./19-deep-learning.md)
