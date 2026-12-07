# Ch 13 — 前缀和扫描：Hillis-Steele、Blelloch 与 work efficiency

> **目标**：能写出 inclusive 与 exclusive 两种 scan，理解它们的区别与互转；能手写 Hillis-Steele 与 Blelloch 两种块内扫描，并做多 block 三段式；能用 work / step / bank conflict 三个维度解释为什么“work-efficient 的 Blelloch 在本机反而更慢”；能为一个 scan 选择正确方案并做 CPU 对拍。

> **环境**：GTX 1050（5 SM，112.1 GB/s，shared 32 bank × 4 byte），CUDA 12.4.131，`nvcc -O3 -arch=sm_61`。本章数字为本机实测，实验在 `/tmp/pmpp-lab/ch13`；N=2^22（4 MiB 元素 / 16 MiB）。

---

## 为什么需要这个？

前缀和（prefix sum），又叫扫描（scan），把一个数组变成“每个位置之前所有元素的和”。它看起来只是归约的亲戚，实则是并行计算里最重要的原语之一：

- **流压缩（stream compaction）**：给每个元素一个 0/1 谓词，扫描谓词得到每个元素的新位置，就能把满足条件的元素紧凑地写出来。这是 GPU 上过滤、去重、分区的基础。
- **基数排序（radix sort）**：每一轮按一位分桶，需要扫描每个桶的计数来确定写回位置。Ch 15 的排序会用到。
- **分段扫描（segmented scan）**：把数组切成多段，每段独立扫描，是很多图算法与数值格式的基础。
- **并行递归与分配**：动态并行、任务队列、内存分配器都要用扫描把“每个线程要多少”变成“每个线程从哪开始”。

归约只给你一个总数；扫描给你**每个位置的前缀**，信息量大得多。代价也更大：归约 work 是 `O(N)`，扫描若用最直观的并行写法，work 会变成 `O(N log N)`。这一章的核心，就是“work efficiency”这场仗——以及它在真实的 GPU 上为什么会输给一个“理论上做更多功”的算法。

本机对 N=2^22 的实测先摆出来：

```
Hillis-Steele (3 pass)        1.942 ms    34.5 GB/s   max|err| 0.0e+00
Blelloch (3 pass)             3.018 ms    22.2 GB/s   max|err| 0.0e+00
```

Hillis-Steele 做的加法更多，却快了约 **1.55×**。为什么，是本章要讲清的事。

---

## 先建立直觉：每个位置要“它前面所有数的和”

先钉死两种 scan 的定义。以输入 `x = [3, 1, 4, 1, 5]` 为例：

```
输入 x:            3    1    4    1    5
inclusive scan:    3    4    8    9   14      // 含自己：prefix[i] = x[0]+...+x[i]
exclusive scan:    0    3    4    8    9      // 不含自己：prefix[i] = x[0]+...+x[i-1]
```

两者只差一个元素，但用途不同：

- **inclusive** 适合“我要包含当前元素的总和”，例如概率分布累积。
- **exclusive** 适合“我要知道当前元素该写到哪里”，例如流压缩、排序里的偏移量；第 i 个元素的前缀就是它的起始位置。

互转关系：

```
exclusive[i] = inclusive[i] - x[i]
inclusive[i] = exclusive[i] + x[i]
exclusive[0] = 0
```

所以实现一种，另一种只差一次加减。本章的 Hillis-Steele 直接产出 inclusive；Blelloch 的经典形式产出 exclusive，再转 inclusive 以便对拍。

exclusive 的典型用途是**流压缩**：扫描谓词的 exclusive 前缀，就得到每个“命中”元素该写到哪里。

```
x:        5   0   3   0   0   7   2
pred:     1   0   1   0   0   1   1
excl(pred):0  1   1   2   2   2   3
命中元素依次写到 out[excl(pred)[i]] → out = [5, 3, 7, 2]
```

这就是 GPU 过滤、去重、分区、基数排序写回定位的共同原语。没有 exclusive scan，这些操作只能串行数位置。

直觉图：扫描像“把前缀和沿数组推过去”，每个位置要的是它左边所有数的和。

```
x:        3   1   4   1   5
          │   │   │   │   │
          ▼   ▼   ▼   ▼   ▼
incl:     3   4   8   9  14
          └─+─┘   │   │   │
              └───+───┘   │
                  └───────+───┘   每一步把左边的和“并”进来
```

并行化的关键，是让这些“并进来”的动作尽量同时发生。

以 N=8 为例，Hillis-Steele 三轮就把前缀和铺开了：

```
初始:      3   1   4   1   5   9   2   6
stride=1:  3   4   5   5   6  14  11   8     // i>=1: s[i] += s[i-1]（旧值）
stride=2:  3   4   8   9  11  19  17  22     // i>=2: s[i] += s[i-2]（旧值）
stride=4:  3   4   8   9  14  23  25  31     // i>=4: s[i] += s[i-4]（旧值）
inclusive: 3   4   8   9  14  23  25  31
```

这里藏着上一节说的“读旧值”陷阱。`stride=2` 时，`s[4]` 必须用**更新前**的 `s[2]=5`，得到 `6+5=11`；如果 `s[2]` 在本轮已经被写成 8，再用 8 去算就得到 `6+8=14`，全错。所以每一轮都要“全体读旧 → 屏障 → 全体写新”。

---

## 底层机制：work 与 step 的第二次较量

和 Ch 12 一样，用 work（总加法）与 step（依赖深度）两个维度看三种算法。

| 算法 | work | step | work-efficient？ |
|---|---|---|---|
| 串行扫描 | `N-1` | `N-1` | 是（基准） |
| Hillis-Steele | `N log N` | `log N` | 否（多做很多加法） |
| Blelloch | `2N` | `2 log N` | 是（接近串行 work） |

- **Hillis-Steele**：每一轮把步长翻倍，`s[i] += s[i-stride]`。一共 `log N` 轮，每轮所有位置都参与，所以 work 是 `N log N`。它“浪费”了大量加法，但依赖链很短。
- **Blelloch**：先 up-sweep 建一棵和树（`N-1` 次加法），再 down-sweep 把前缀推回去（`N-1` 次加法），总共 `2N`。它是 work-efficient 的，但 step 是 `2 log N`，比 Hillis-Steele 多一倍。

理论上，Blelloch 做更少的功，应该更快。但 GPU 的“step”不是免费的：每一轮 step 通常伴随一次 `__syncthreads`，而屏障很贵；此外 Blelloch 的访存模式会撞 bank。这两个成本会盖过“少做加法”的收益。下面的实测会把这件事讲清楚。

---

## 第一版：Hillis-Steele（inclusive）

块内 Hillis-Steele 的实现要小心一个细节：每一轮必须“先读旧值、再统一写”，否则同一轮里后面的线程会读到已经被本轮改过的值。

```cuda
__global__ void scan_hillis(const float* __restrict__ in, float* __restrict__ out,
                            float* __restrict__ sums, int n) {
  __shared__ float s[BLOCK];                       // BLOCK = 1024
  int t = threadIdx.x, idx = blockIdx.x * BLOCK + t;
  s[t] = (idx < n) ? in[idx] : 0.f;                // 边界守卫：越界补 0
  __syncthreads();
  for (int stride = 1; stride < BLOCK; stride <<= 1) {
    float v = (t >= stride) ? s[t - stride] : 0.f; // 先读旧值到寄存器
    __syncthreads();                               // 确保所有人都读完
    s[t] += v;                                     // 再统一写
    __syncthreads();                               // 确保写完再进入下一轮
  }
  if (idx < n) out[idx] = s[t];
  if (t == BLOCK - 1) sums[blockIdx.x] = s[t];     // 块总和（最后一个 inclusive 值）
}
```

如果省掉“读旧值 → sync → 写”这个双缓冲式的顺序，直接 `s[t] += s[t-stride]`，在本轮内 `s[t-stride]` 可能已经被别的线程改过，结果就错了。留一个心：**并行 scan 的每一轮都是一次“全体读旧、全体写新”的屏障**。

单个 block 只能扫 1024 个元素；N=2^22 需要 4096 个 block。多 block 的三段式在下面“多 block 三段式”一节。

---

## 第二版：Blelloch（exclusive，再转 inclusive）

Blelloch 分两趟：up-sweep 建和树，down-sweep 把前缀推回去。

```
up-sweep（建树，每轮把相邻两棵子树的和加到右子树根）:
  offset=1:  [a0] [a0+a1] [a2] [a2+a3] [a4] [a4+a5] [a6] [a6+a7]
  offset=2:  [a0] [a0+a1] [a2] [a0..a3] [a4] [a4+a5] [a6] [a4..a7]
  offset=4:  [a0] [a0+a1] [a2] [a0..a3] [a4] [a4+a5] [a6] [a0..a7]
                                   （最后一个是总和）

down-sweep（把前缀推回去，根清零后逐层下放）:
  根清零 → 左子不变、右子 += 左子 → ... → 得到 exclusive 前缀
```

```cuda
__global__ void scan_blelloch(const float* __restrict__ in, float* __restrict__ out,
                              float* __restrict__ sums, int n) {
  __shared__ float s[BLOCK];
  int t = threadIdx.x, idx = blockIdx.x * BLOCK + t;
  float x = (idx < n) ? in[idx] : 0.f;
  s[t] = x;
  __syncthreads();

  // up-sweep：i = (t+1)*2*offset - 1 是每层的“右子树根”
  for (int offset = 1; offset < BLOCK; offset <<= 1) {
    int i = (t + 1) * 2 * offset - 1;
    if (i < BLOCK) s[i] += s[i - offset];
    __syncthreads();
  }
  if (t == 0) s[BLOCK - 1] = 0.f;                 // 根清零
  __syncthreads();

  // down-sweep：把父节点的值下放给左子，父节点累加进右子
  for (int offset = BLOCK / 2; offset > 0; offset >>= 1) {
    int i = (t + 1) * 2 * offset - 1;
    if (i < BLOCK) {
      float left = s[i - offset];
      s[i - offset] = s[i];
      s[i] += left;
    }
    __syncthreads();
  }
  if (idx < n) out[idx] = s[t] + x;               // exclusive + x = inclusive
  if (t == BLOCK - 1) sums[blockIdx.x] = s[t] + x; // 块总和
}
```

Blelloch 的经典输出是 **exclusive**；这里加回 `x` 得到 inclusive，方便和 Hillis-Steele 用同一套 CPU 参考对拍。

实测：

```
Hillis-Steele (3 pass)        1.942 ms    34.5 GB/s   max|err| 0.0e+00
Blelloch (3 pass)             3.018 ms    22.2 GB/s   max|err| 0.0e+00
```

Blelloch 慢 **1.55×**。它做更少的加法（`2N` vs `N log N`），却输在别处：

1. **每轮活跃 lane 少**：up-sweep 第 offset 轮只有 `BLOCK/(2*offset)` 个线程干活，粗层（offset 大）几乎全空；down-sweep 同理。HS 每轮所有线程都执行 `s[t] += v`（哪怕 v=0），lane 利用率高得多。
2. **round 数翻倍**：HS 是 `log2(BLOCK)=10` 轮，Blelloch 是 20 轮（10 up + 10 down），依赖深度翻倍。但屏障数**没有**翻倍——HS 每轮要 2 个 `__syncthreads`（读旧、写新各一次），Blelloch 每轮 1 个——所以屏障总量相当（约 20 vs 22）；差距在每轮的利用率与访存，不在屏障次数。
3. **bank conflict**：Blelloch 的索引 `i = (t+1)*2*offset - 1` 按 `2*offset` 跨步。offset 越大，跨步越接近 32 的倍数，同 warp 的 32 个 lane 越可能撞同一个 bank——最坏 32-way。HS 的 `s[t-stride]` 在 warp 内连续，conflict-free。下一节量化。

> 这是本章最重要的结论：**work-efficient 不等于墙上时间快**。Blelloch 省下的是加法（GPU 最不缺的东西），付出的是 lane 利用率、依赖深度和 bank conflict（GPU 最贵的东西）。在 GPU 上，先问“瓶颈是 work 还是 step / bank”，再决定用哪个算法。

---

## 多 block 三段式

单 block 只能扫 `BLOCK` 个元素。要把整个数组扫完，用标准三段式：

```
第 1 段：每个 block 独立扫自己的 BLOCK 个元素，写出局部 inclusive，
         并把该块的“总和”写进 sums[blockIdx]。
第 2 段：对 sums 数组做一次 scan（块数通常很小，单 block 足够），
         得到每个块之前的“前缀偏移”。
第 3 段：每个 block 把自己的局部 inclusive 结果加上本块的偏移，
         得到全局 inclusive。
```

第 2 段的 `sums` 可能比一个 block 能扫的还多（本例 4096 个块和，BLOCK=1024，需要 4 个块）。用一个单 block、分块带进位的写法：

```cuda
__global__ void scan_sums_inclusive(float* __restrict__ sums, int m) {
  __shared__ float s[BLOCK];
  float carry = 0.f;
  for (int base = 0; base < m; base += BLOCK) {
    int idx = base + threadIdx.x;
    s[threadIdx.x] = (idx < m) ? sums[idx] : 0.f;
    __syncthreads();
    for (int stride = 1; stride < BLOCK; stride <<= 1) {   // 块内 HS
      float v = (threadIdx.x >= stride) ? s[threadIdx.x - stride] : 0.f;
      __syncthreads(); s[threadIdx.x] += v; __syncthreads();
    }
    if (idx < m) sums[idx] = s[threadIdx.x] + carry;       // 加上前一块的进位
    __syncthreads();
    carry += s[BLOCK - 1];                                 // 更新进位
    __syncthreads();
  }
}
```

第 3 段加偏移：

```cuda
__global__ void add_offsets(float* __restrict__ out, const float* __restrict__ sums, int n) {
  int idx = blockIdx.x * BLOCK + threadIdx.x;
  float off = (blockIdx.x == 0) ? 0.f : sums[blockIdx.x - 1];  // 前一块 inclusive 的最后一个值
  if (idx < n) out[idx] += off;
}
```

`sums[blockIdx.x - 1]` 是第 `blockIdx.x-1` 块的 inclusive 最后值，也就是“前面所有块的元素总和”，正是本块要加的偏移。第 0 块偏移为 0。

一个具体数字：4 个块的块和是 `[10, 20, 30, 40]`，对块和做 inclusive scan 得 `[10, 30, 60, 100]`，每个块要加的偏移就是 `[0, 10, 30, 60]`（即 `sums[blockIdx-1]`）。块内局部前缀加上这个偏移，就变成全局前缀。

三段式的代价是**输入被读两次、输出被写两次**：第 1 段读 in 写 out，第 3 段读 out 写 out。字节账是 `16N` 字节（4 次 N 元素的读写），比单 block 多一倍流量。这也是为什么大数组扫描要尽量减少 pass（见“进阶”的单趟方案）。

---

## bank conflict 与 padding

shared memory 按 bank 组织：32 个 bank，每个 bank 4 字节宽；地址 `addr` 落在 bank `(addr/4) % 32`。一个 warp 的 32 个 lane 在同一条指令里访问 shared 时：

- 32 个 lane 落在 32 个不同 bank → 1 次完成（conflict-free）。
- 多个 lane 落到同一个 bank 的不同地址 → 串行，代价 = 最大冲突度。

本机用一个只做 shared 读取的微基准量化它（1 个 block、512 线程、2×10^6 次迭代）：

```
bank conflict microbench (1 block, 512 threads, 2e6 iters):
  stride 1 (conflict-free)     18.433 ms
  stride 2 (2-way)             36.384 ms
  stride 32 (32-way)          581.981 ms
```

- `stride 1`：lane 读连续地址，bank 全不同 → 18.4 ms。
- `stride 2`：lane 读偶数地址，32 个 lane 只用到 16 个 bank → 2-way，36.4 ms，正好约 **2×**。
- `stride 32`：所有 lane 落到同一个 bank → 32-way，582 ms，约 **31.6×**。

这个微基准是纯 shared 读，没有别的干扰，所以它干净地证明了“冲突度 ≈ 串行倍数”。

现在看两种 scan 的访存模式：

- **Hillis-Steele**：`s[t] += s[t-stride]`，同 warp 的 `t` 连续，`t-stride` 也连续 → 每个 lane 落在不同 bank → **conflict-free**。
- **Blelloch**：`i = (t+1)*2*offset - 1`，同 warp 的 `i` 相差 `2*offset`。当 `offset = 1`，相差 2 → 2-way；当 `offset = 16`，相差 32 → 所有 lane 落同一 bank → **32-way**。up-sweep 和 down-sweep 的粗层都吃这个亏。

把最坏那一层算出来：`BLOCK=1024`、`offset=16` 时，`i = (t+1)*2*16 - 1 = 32t + 31`。一个 warp 的 `t = 0..31` 给出 `i = 31, 63, 95, …, 1023`，每个 `i` 的 bank 都是 `i % 32 = 31`——32 个 lane 全撞同一个 bank，就是上表里的 581 ms 那种 32-way 冲突。

所以 Blelloch 的“少做加法”被“多撞 bank”抵消，甚至反超。这也解释了约 1.55× 的差距。

**padding 能不能救？** 对“线性连续”的冲突（例如矩阵转置的列访问），在 shared 数组里每 32 个元素补 1 个，改变 bank 映射就能消除冲突。但 Blelloch 的跨步是 `2*offset`，在 offset 变化时跨步也变化，单一的线性 padding 无法同时照顾所有层。真正有效的做法是：

1. **warp 级 scan 用 shuffle**：warp 内的前缀用 `__shfl_up_sync` 做，完全不碰 shared bank；块内跨 warp 再用很小的 shared 数组。
2. **改变数据布局**：把数组按 `(t, offset)` 重新排布，让同一层访问连续；或把两个元素打包成 `float2` 一次读写。
3. **用 Hillis-Steele**：如果 bank conflict 是主要成本，直接用访存友好的 HS，哪怕 work 更大。

> 一句话：**padding 治“固定跨步”的冲突，治不了“随层变化跨步”的冲突**。先判断冲突模式，再决定用 padding 还是换算法。

---

## 测量与复现

扫描的数字对 GPU 时钟很敏感。同一份二进制，在 boost（约 1911 MHz）和掉频（约 1455 MHz）之间，时间能差 25% 以上。本章的做法是：warmup 3 次、正式测 9 次取中位数，并在同一进程里交替跑 HS 与 Blelloch，让两者共享同一段时钟状态。

```cuda
template <typename F>
float timed(F launch, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) launch();
  cudaDeviceSynchronize();
  std::vector<float> ts; GpuTimer t;
  for (int i = 0; i < iters; ++i) { t.start(); launch(); t.stop(); ts.push_back(t.ms()); }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}
```

所以本章报告的是“同一条件下的相对比值”：HS / Blelloch ≈ 1.55×。绝对毫秒会随时钟在 1.9–2.5 ms（HS）之间浮动，但比值稳定。这是 Ch 0 那条规范的又一次应用：**优先报告相对加速比，绝对数字标明条件**。

## 对比与取舍

| 方案 | 时间（N=2^22） | 有效带宽 | work | step（轮数 / sync） | bank | 适用 |
|---|---|---|---|---|---|---|
| Hillis-Steele 三段式 | 1.942 ms | ~34.5 GB/s | `N log B` ≈ 41.9M | 10 轮 / ~20 sync | conflict-free | 默认首选（本机） |
| Blelloch 三段式 | 3.018 ms | ~22.2 GB/s | `2N` ≈ 8.4M | 20 轮 / ~22 sync | 2–32-way | work 敏感、lane 利用率高的场合 |
| 串行 | — | — | `N` | `N` | 无 | 基准 |

带宽按 `16N` **字节**估算：一个元素 4 字节，N = 4,194,304，所以 `16N = 16 × 4,194,304 = 67.1 MB`。拆开看：第 1 段读 in（`4N` 字节）+ 写 out（`4N`），第 3 段读 out（`4N`）+ 写 out（`4N`），合计 `16N` 字节。`67.1 MB / 1.942 ms ≈ 34.5 GB/s`，远低于 112 GB/s，说明扫描不是带宽受限，而是屏障与 bank 受限。

这张表的读法：**work 小不代表快**。Blelloch 的 work 只有 HS 的约 1/5，但因为每轮活跃 lane 少、bank 冲突严重，墙上时间反而慢约 1.55×。选型时先看 step 与 bank，再看 work。

---

## 正确性验证：CPU 对拍与边界

扫描的正确性不能靠“看起来对”。本章用整数输入 `x[i] = i % 5`，所有前缀和都是小于 2^24 的整数，float 能精确表示，因此可以和 CPU 参考做**逐元素精确比较**：

```cuda
std::vector<double> ref(n);
double acc = 0.0;
for (int i = 0; i < n; ++i) { acc += x[i]; ref[i] = acc; }
// ... 跑 kernel、拷回 got ...
double maxerr = 0.0;
for (int i = 0; i < n; ++i) maxerr = std::max(maxerr, std::fabs((double)got[i] - ref[i]));
```

实测两种算法的 `max|err| = 0.0e+00`，逐元素完全相等。这比“相对误差 < 1e-5”强得多，因为它排除了“顺序不同导致的舍入差异”这一干扰。

边界要单独测：N 不是 `BLOCK` 整数倍时，最后一个 block 只有部分有效元素。

```
boundary: N = 1049576 (not a multiple of 1024)
  HS       0.496 ms  max|err| = 0.0e+00
  Blelloch 0.769 ms  max|err| = 0.0e+00
```

两种算法都靠 `idx < n` 的守卫正确处理了尾部。**如果省掉守卫会怎样？** 见下一节失败例。

`compute-sanitizer --tool memcheck` 对本章两个正式版本报 `ERROR SUMMARY: 0 errors`。

---

## 失败先看：省掉边界守卫会越界

把 `scan_hillis` 里的 `(idx < n) ? in[idx] : 0.f` 和 `if (idx < n) out[idx] = ...` 的守卫删掉，用 N=1,049,576（不是 1024 的整数倍）跑：

```
ran with n=1049576, nb=1025 (last block has 1000 valid, 1024 live threads)
========= ERROR SUMMARY: 25 errors
========= Invalid __global__ read of size 4 bytes  (×24)
=========     Address 0x... is out of bounds
```

最后一个 block 有 1024 个活跃线程，但只有 1000 个元素有效，多出的 24 个线程读写了数组之外。memcheck 报出 24 次越界读，错误汇总 25 条。这个错误在“刚好整除”的测试里永远不会出现——这正是边界测试的价值。

还有一个更隐蔽的坑：如果你按 `nb * BLOCK` 分配缓冲区（而不是 `n`），越界会落在“已分配但逻辑上不属于输入”的区域，memcheck **不会报错**，但结果已经错了。边界测试必须用精确大小分配，并且和 CPU 对拍。

空输入 `n=0` 也是边界：`nb = ceil(0/BLOCK) = 0`，启动一个 0 block 的网格是非法配置。正确做法是在 host 端特判 `n==0` 直接返回（或返回全 0 输出），不要让它走到 launch。本章实验从 `n≥1` 起。

---

## 踩雷集锦

1. **错误直觉：inclusive 和 exclusive 可以混用**。正确认识：两者差一个元素，混用会让所有偏移错一位；先确定用哪种，再用 `exclusive[i] = inclusive[i] - x[i]` 显式转换。
2. **错误直觉：Hillis-Steele 每轮直接 `s[t] += s[t-stride]` 就行**。正确认识：同轮内会读到已被改写的值；必须“读旧 → sync → 写 → sync”双缓冲式顺序。
3. **错误直觉：Blelloch work 更少，所以更快**。正确认识：本机 Blelloch 慢约 1.55×，输在每轮活跃 lane 少、bank conflict；GPU 上 lane 利用率和 bank 往往比 work 更贵。
4. **错误直觉：给 shared 数组加 padding 就能消除所有 bank conflict**。正确认识：padding 治固定跨步；Blelloch 的跨步随 offset 变化，单一 padding 救不了，要换 warp shuffle 或布局。
5. **错误直觉：N 不是 2 的幂就会错**。正确认识：非 2 的幂本身不是问题，**缺边界守卫**才是；用 `idx < n` 守卫，非整除也正确。
6. **错误直觉：按 `nb*BLOCK` 分配就能避免越界**。正确认识：那只是把越界藏进已分配区域，memcheck 不报、结果照错；必须精确分配 + CPU 对拍。
7. **错误直觉：多 block 三段式只多一次读**。正确认识：第 1 段读写、第 3 段读写，流量约 `16N` 字节，是单 block 的两倍；大数组要考虑单趟方案。

---

## 进阶：再往深一层

**单趟扫描与 decoupled look-back**：三段式要额外读写一遍。单趟方案让每个 block 算完局部扫描后，用“聚合值 / 前缀值 / 已就绪”三种状态与前序 block 通信，直接从全局得到前缀，省掉第 3 段。CUB 的 `DeviceScan` 在支持的架构上用这类技术，能把三段压成一段。它复杂但能把 `16N` 流量降到约 `8N`。

**warp 级 scan 用 shuffle**：warp 内前缀可以用 `__shfl_up_sync` 做，5 步完成 32 个元素的扫描，完全不碰 shared bank。

```cuda
// warp 内 inclusive scan：每个 lane 得到本 warp 内 [0..lane] 的和
float v = x;
for (int off = 1; off < 32; off <<= 1) {
  float n = __shfl_up_sync(0xffffffffu, v, off);
  if ((threadIdx.x & 31) >= off) v += n;
}
```

块内先做 warp 级 scan，再把每个 warp 的总和做一次块级 scan，最后把偏移加回各 warp。这是现代 scan 实现的主流结构，也避开了 Blelloch 的 bank 问题。块内先做 warp 级 scan，再把每个 warp 的总和做一次块级 scan，最后把偏移加回各 warp。这是现代 scan 实现的主流结构，也避开了 Blelloch 的 bank 问题。

**分段扫描（segmented scan）**：给每个元素一个段标记，扫描时遇到新段就重置累加。它是稀疏矩阵、图遍历、区间查询的基础，思想是在普通 scan 里额外携带“段头”信息。

**把 scan 当原语用**：流压缩、基数排序、直方图的写回定位，都是“先 scan 谓词/计数，再按前缀写”。理解 scan 的 work/step 取舍，才能判断这些上层算法在 GPU 上是否划算。

**小 N 的陷阱**：三段式有三次 kernel 启动（块扫描、块和扫描、加偏移）和 `16N` 流量。N 只有几千时，启动开销与固定成本占比很高，反而不如一个 block 直接扫完。并行 scan 的收益要到 N 足够大才显现；把 N 从 2^10 扫到 2^22 各跑一次，就能看到“单 block 更优”到“三段式更优”的切换点。

**CUB / Thrust**：生产代码通常直接用 `cub::DeviceScan::InclusiveSum`，它内部按规模、架构、元素类型选择单趟或多趟。读源码能对照本章的手写版本。

---

## 动手练习

1. 把 `scan_hillis` 改成 exclusive 输出（用 `exclusive[i] = inclusive[i] - x[i]`），和 CPU exclusive 参考对拍。
2. 给 `scan_blelloch` 的 shared 数组加线性 padding（例如 `s[BLOCK + BLOCK/32]` 并按 `i + i/32` 重映射），测它能否降低时间，解释为什么只能部分改善。
3. 实现 warp 级 `__shfl_up_sync` 扫描，替换块内 HS，比较大数组上的时间。
4. 把 `BLOCK` 从 1024 改成 256、512，重跑 HS 与 Blelloch，观察屏障次数与 bank 冲突随 BLOCK 的变化。
5. 用 `compute-sanitizer --tool memcheck` 跑你自己删掉边界守卫的版本，复现越界报错，再修好确认 0 error。
6. 用 `thrust::inclusive_scan` 或 `cub::DeviceScan::InclusiveSum` 跑同一规模，和你的 HS、Blelloch 比时间，解释生产库的差距来自哪里。
7. 固定 N、把 `BLOCK` 从 128 扫到 1024，测 HS 的时间，找出“步数变多但块数变少”的平衡点。
8. 给 `scan` 加一个 `n==0` 的 host 端特判，并测 `n=1` 这个最小规模，确认 exclusive/inclusive 都正确。

---

## 本章重点整理

- inclusive 含自己、exclusive 不含自己；`exclusive[i] = inclusive[i] - x[i]`，`exclusive[0] = 0`。
- Hillis-Steele：work `N log N`、step `log N`、conflict-free；Blelloch：work `2N`、step `2 log N`、2–32-way bank conflict。
- 本机 N=2^22：HS 约 1.94 ms（~34.5 GB/s），Blelloch 约 3.02 ms（~22.2 GB/s），HS 快约 1.55×。
- work-efficient 不等于墙上时间快；GPU 上 lane 利用率、bank conflict 常常比 work 更贵。
- 多 block 三段式：块内扫描 → 扫块和 → 加偏移；流量约 `16N` 字节，是单 block 的两倍。
- bank conflict 实测：stride 2 约 2×，stride 32 约 31.6×；padding 只治固定跨步。
- 非 2 的幂不是问题，缺边界守卫才是；越界可能藏在 `nb*BLOCK` 分配里，memcheck 不报但结果照错。
- 正确性用整数输入做逐元素精确对拍，比相对误差更严格。
- `BLOCK` 不是越大越好：HS 的 `log B` 步随 BLOCK 增长，但块数与聚合开销随 BLOCK 下降，要实测定平衡点。
- `n=0` 时 `nb=0`，0 block 的 launch 非法，必须 host 端特判。

## 自我检核

- [ ] 不看笔记，能写出 inclusive 与 exclusive 的定义并互转。
- [ ] 能说出 Hillis-Steele 与 Blelloch 各自的 work、step、bank 特性。
- [ ] 能解释为什么本机 Blelloch 做更少的功却更慢。
- [ ] 能画出多 block 三段式的三趟数据流，并算出 `16N` 流量。
- [ ] 能解释 `s[t] += s[t-stride]` 为什么需要“读旧 → sync → 写 → sync”。
- [ ] 能解释 Blelloch 的 `i=(t+1)*2*offset-1` 在 offset=16 时为什么是 32-way conflict。
- [ ] 能说出 padding 能治和不能治的 bank conflict 类型。
- [ ] 拿到一个 scan 任务，能判断该用 HS、Blelloch 还是 warp-shuffle 方案。
- [ ] 能说出三段式相对单 block 多出来的流量，以及为什么大数组要考虑单趟方案。
- [ ] 能解释为什么本机 HS 的有效带宽只有约 34 GB/s，瓶颈不在 DRAM。

## 延伸阅读

- **PMPP 4th ed., Chapter 11 “Prefix Sum (Scan)”**
  - 读什么：11.1–11.6 节，重点是 Hillis-Steele、Blelloch 的 up/down sweep、work efficiency 的讨论。
  - 学到什么：本章的骨架；书里对两种算法 work/step 的推导，可与本机数字对照。
  - 前提：读完本课 Ch 12（归约）与 Ch 6（内存架构）。
- **Blelloch, “Prefix Sums and Their Applications” (CMU 技术报告, 1990)**
  - 读什么：work-efficient 扫描的原始论述与 up/down sweep 的形式化。
  - 学到什么：Blelloch 算法的出处；理解 `2N` work 的严格来源。
  - 前提：能读算法分析（work/span）。
- **Mark Harris & Sengupta, “Parallel Prefix Sum (Scan) with CUDA” (GPU Gems 3, Chapter 39)**
  - 读什么：CUDA 上的 scan 实现、bank conflict 与多 block 方案。
  - 学到什么：本章工程细节的经典出处；padding 与 warp scan 的讨论。
  - 前提：能读 CUDA kernel。
- **NVIDIA, “CUB DeviceScan” 文档**
  - 读什么：`DeviceScan::InclusiveSum` 的接口与单趟策略说明。
  - 学到什么：生产级 scan 如何把三段式压成单趟。
  - 前提：理解本章三段式。

> 下一章进入“动态划分输入”的世界：归并（merge）如何用并行方式合并两个有序序列，以及它为什么是排序的前置。

→ [Ch 14 归并：动态输入识别与并行 merge](./14-merge.md)
