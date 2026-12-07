# Ch 15 — Sorting：radix、bitonic 与 merge sort 的取舍

> **目标**：把排序看成三种不同的并行范式，而不是一个“调库”问题：分布排序（radix）用 histogram + scan + scatter 把值映射到位置；比较网络（bitonic）用固定的 log² 层交换；分治（merge sort）反复调用 Ch 14 的 merge。学完你能对给定 key 分布、稳定性要求和显存预算选出实现，并解释每个 pass 在等什么。

> **环境**：GTX 1050（GP107，sm_61，5 SM，112.1 GB/s），CUDA 12.4.131。基准为 2^20 个 24-bit key（取值范围 2^24），`nvcc -O3 -arch=sm_61`，`cudaEvent` 计时。`ncu` 在本机不可用，所有结论来自 A/B 实测与手算流量。

---

## 为什么需要这个？

排序是“把数据重排成某种顺序”，听起来和前面的模式都不像：卷积、stencil、reduction 都有固定的数据流，排序的输出位置却由全局的值分布决定。也正因为如此，排序把 Part II 的所有工具都用了一遍：histogram（数每个桶有多少个）、scan（把桶计数变成起始位置）、scatter（按位置写回）、merge（合并有序段），还要处理稳定性与负载均衡。

GPU 排序有三条主流路线，它们的成本结构完全不同：

- **radix sort**：把 key 拆成若干位，每一 pass 做一次“计数排序”。pass 数由 key 位宽 / digit 宽度决定，与 key 的分布无关。代价是 histogram、scan、scatter 三次全局通信。
- **bitonic sort**：一个固定的比较网络，`log² n` 层 compare-exchange。实现极简、无原子、无 histogram，但 pass 数随 `n` 增长，而且只对 2 的幂规模自然。
- **merge sort**：自底向上两两合并，`log n` 层，每层都是一次 Ch 14 的 merge。比较次数是 `O(n log n)`，对 key 的位宽与分布没有假设。

在真实系统里，排序很少是目的，而是下一步的索引：数据库的 sort-merge join 要先按 join key 排序；去重与 group by 要先按 key 聚在一起；稀疏矩阵构建 CSR 时要按 (row, col) 排序；图分析里的边列表排序决定了后续遍历的局部性。这解释了为什么“稳定”经常不是可选项：相等 key 的原始次序往往携带信息（时间戳、插入顺序、边的权重来源）。排序实现的选择因此不能只看毫秒数，还要看它是否保留了这些信息。

历史脉络也值得知道：Batcher 在 1968 年提出 bitonic 排序网络，本来是为硬件交换网络设计的；GPU 时代的 radix sort 由 Satish 等人（2009）系统化，merge sort 则由 Merrill 与 Grimshaw（2010）推到 production 级。三条路线今天仍然共存，因为它们的取舍点不同。

---

## 先建立直觉：三种“把元素放到正确位置”的方式

```
radix（LSB，3 pass，8-bit digit）：
  数据 ──► 按低 8 位分桶 ──► 按中 8 位分桶 ──► 按高 8 位分桶 ──► 有序
           每个 pass：histogram → exclusive scan → scatter
           关键：每个 pass 必须“稳定”，否则前一个 pass 的成果被破坏

bitonic（比较网络）：
  [a b] → [a b][b a] → ... → 每层把相邻的“升/降”子序列合并
  pass 数 = log n × (log n + 1) / 2；n=2^20 时 210 层

merge sort（分治）：
  [4][1][3][2] → [1 4][2 3] → [1 2 3 4]
  每层都是 Ch 14 的 merge：co-rank 切输出区间
```

一个粗略但有用的判断：

| 维度 | radix | bitonic | merge sort |
|---|---|---|---|
| 依赖 key 分布 | 否（只看位宽） | 否 | 否（比较） |
| pass 数 | `ceil(bits/digit)` | `log n(log n+1)/2` | `log n` 层 merge |
| 稳定性 | 可实现（需要 stable scatter） | 不稳定 | 稳定（tie-break 一致时） |
| 全局通信 | histogram + scan + scatter | 每层读改写全数组 | 每层读改写全数组 |
| 实现复杂度 | 高 | 低 | 中（复用 merge） |

---

## 底层机制：LSB radix sort 的三个阶段

以 24-bit key、8-bit digit 为例。每一 pass 取一个字节，做一次稳定的计数排序：

```
stage 1  histogram：每个 block 在 shared 里数 256 个桶，再把整行写到全局 bhist[block][digit]
stage 2  scan     ：对 (digit, block) 的计数做前缀；再把 256 个 digit 的总量做一次前缀
stage 3  scatter  ：每个元素按 digit 找到桶，按稳定 rank 写入桶内位置
         （同一 digit 的写入顺序必须与读入顺序一致）
```

这些阶段之间有严格依赖：scatter 必须等 scan 完成；第 `p+1` 个 pass 必须等第 `p` 个 pass 的 scatter 完成。这不是可以“重叠”的流水线，除非你手工做双缓冲并把依赖拆细。


### 为什么这些阶段不能随便融合

一个 pass 的时间线是严格串行的：

```
histogram ──► scan ──► scatter ──► (下一个 pass 的 histogram)
  读 keys      读 bhist     读 keys/vals
  写 bhist     写 boff      写 keys/vals
       │           │              │
       └── scatter 需要完整的 boff/doff
                   └── 下一个 pass 需要完整的 scatter 输出
```

histogram 可以按 block 私有化（shared 里的 256 桶），所以它和 scan 之间只差一次全局前缀；scan 本身是“256 个 digit 各自对 4096 个 block 计数做前缀”，再加一次 256 个总量的前缀，两个 kernel 都很小，启动开销占比不低，但把 scan 塞进 histogram 的最后一个 block 会引入“最后一个 block 才知道全局结果”的串行等待。scatter 依赖完整的 `boff`/`doff`，不能与 scan 融合，除非用 cooperative groups 做 grid 同步（Ch 23 的主题）。

这也是 radix 在 GPU 上“每 pass 四个 kernel、三个 pass 十二个 kernel”的原因（本机实现把 digit 总量前缀单独拆了一个 kernel）。工业实现（CUB）会把 scan 做小、把 histogram 与 scatter 的 tile 复用，但无法消除这条链；能省的是每个 kernel 的固定开销，不是依赖本身。

核心代码（完整可编译版本在 `/tmp/pmpp-lab/ch15/radix.cu`）：

```cuda
template <int BINS>
__global__ void block_hist(const uint32_t* keys, uint32_t* bhist,
                           int n, int shift) {
  __shared__ uint32_t sh[BINS];
  int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
  for (int x = t; x < BINS; x += blockDim.x) sh[x] = 0;
  __syncthreads();
  if (i < n) atomicAdd(&sh[(keys[i] >> shift) & (BINS - 1)], 1u);
  __syncthreads();
  for (int x = t; x < BINS; x += blockDim.x) bhist[blockIdx.x * BINS + x] = sh[x];
}

// 每个 block 的每个 digit 变成一个 (digit, block) 的二维前缀
template <int BINS>
__global__ void scan_block_hist(const uint32_t* bhist, uint32_t* boff,
                                uint32_t* tot, int nblocks) {
  int d = blockIdx.x;
  uint32_t acc = 0;
  for (int b = 0; b < nblocks; ++b) {
    uint32_t v = bhist[b * BINS + d];
    boff[d * nblocks + b] = acc;
    acc += v;
  }
  tot[d] = acc;           // 该 digit 的总数，供 digit_prefix 使用
}
```

scatter 的稳定版本要在 block 内保持线程顺序。做法是：每个 warp 用 32 次 shared 比较统计“同 digit 且 lane 更小”的个数，再把 8 个 warp 的计数按 warp 顺序前缀相加：

```cuda
// 稳定散射的核心（T=256，8 个 warp）
uint32_t d = (keys[i] >> shift) & 255;
sdig[t] = d;
__syncthreads();

int lane = t & 31, wid = t >> 5;
int r = 0, cnt = 0;
for (int w = 0; w < 32; ++w) {
  if (sdig[wid * 32 + w] == d) { if (w < lane) ++r; ++cnt; }
}
wcnt[wid][d] = cnt;                  // 该 warp 里 digit d 的个数
__syncthreads();
int base = 0;
for (int w = 0; w < wid; ++w) base += wcnt[w][d];
uint32_t p = doff[d] + boff[d * nblocks + b] + base + r;
```

这里的三项分别是：比 `d` 小的所有 digit 占用的前缀（`doff`）、`d` 在更早 block 里的元素数（`boff`）、以及本 block 内的稳定 rank（`base + r`）。**任何一项缺失都会让两个元素写到同一个位置**；本机实现时先在 block 内误加了“块内桶偏移”，导致 256 个元素里有 44 个位置碰撞，修复后 13,448 个随机小用例全部通过。

完整的稳定散射 kernel（与 `/tmp/pmpp-lab/ch15/radix.cu` 一致）：

```cuda
template <int BINS>
__global__ void scatter_stable(const uint32_t* keys, const uint32_t* vals,
                               uint32_t* okeys, uint32_t* ovals, int n,
                               const uint32_t* boff, const uint32_t* doff,
                               int nblocks, int shift) {
  const int T = 256;
  __shared__ uint32_t sdig[T];
  __shared__ uint32_t wcnt[8][BINS];

  int b = blockIdx.x, t = threadIdx.x;
  int i = b * T + t;
  for (int x = t; x < 8 * BINS; x += blockDim.x) (&wcnt[0][0])[x] = 0u;
  uint32_t d = (i < n) ? ((keys[i] >> shift) & (BINS - 1)) : 0u;
  sdig[t] = d;
  __syncthreads();

  int lane = t & 31, wid = t >> 5;
  int r = 0, cnt = 0;
  for (int w = 0; w < 32; ++w) {
    if (sdig[wid * 32 + w] == d) { if (w < lane) ++r; ++cnt; }
  }
  wcnt[wid][d] = (uint32_t)cnt;
  __syncthreads();

  int base = 0;
  for (int w = 0; w < wid; ++w) base += (int)wcnt[w][d];
  if (i < n) {
    uint32_t p = doff[d] + boff[d * nblocks + b] + (uint32_t)(base + r);
    okeys[p] = keys[i];
    ovals[p] = vals[i];
  }
}
```

`wcnt` 必须先清零：某个 warp 里没有 digit `d` 时，`wcnt[w][d]` 的初值参与 `base` 的求和，不清零就会读到上一个 block 留下的垃圾。本机最初漏了这一步，表现为“大多数用例对、少数位置碰撞”。


为什么选 8-bit digit：桶数 256、shared 直方图 1 KiB、24-bit key 只需 3 pass。4-bit digit 会把 pass 数翻到 6，每 pass 仍要读写一遍整个数组，流量翻倍；16-bit digit 则要 65536 个桶，shared 放不下，必须换成分层直方图。**digit 宽度是在“pass 数”和“桶的存储/清空成本”之间取舍**。

实测（2^20，3 pass）：

```
[stable pass 0 (shift  0):   1.770 ms
 stable pass 1 (shift  8):   1.766 ms
 stable pass 2 (shift 16):   1.769 ms
[stable] sorted=1 value-diffs=0 multiset=same unstable-adjacent=0
[radix stable] total 5.306 ms
```

多次运行的总时间在 4.0–5.3 ms 之间（本机与其他进程共享 GPU 时波动），每 pass 约 1.4–1.8 ms。按每 pass 计：histogram 读 keys 4 MB + 写 bhist 4 MB；scan 读 bhist 4 MB + 写 boff 4 MB；scatter 读 keys+vals 8 MB + 写 8 MB。合计约 32 MB/pass，3 pass 约 96 MB，折合 23 GB/s；它离带宽上限还远，瓶颈是 scatter 的随机写、每块 256 桶的扫描，以及 kernel 之间的串行依赖。

---

## 失败例：全局原子散射让 radix 失效

最自然的 scatter 是“每个线程对自己的 digit 做一次全局 `atomicAdd`，拿到的返回值就是位置”：

```cuda
uint32_t p = atomicAdd(&off[(key >> shift) & 255], 1u);
okeys[p] = key;
ovals[p] = val;
```

它跑得比正确版本还快（实测 **2.37 ms**，三次 pass 各约 1 ms），但结果是错的：

```
[atomic] sorted=0 value-diffs=1047691 multiset=same unstable-adjacent=2728
[radix atomic] total 2.368 ms
```

`multiset=same` 说明没有丢元素，`sorted=0` 说明顺序错了。原因不在原子操作本身，而在 **LSB radix 要求每个 pass 稳定**。原子地分配桶内位置，等于让同一 digit 的元素以任意顺序进入桶；低位的顺序被破坏后，高位 pass 无法把它恢复。

一个最小的反例：`A = 0x010001`、`B = 0x010002`（`0x` 后是 24-bit 值，高字节 0x01、低字节分别是 0x01、0x02）。

1. pass 0 按低字节排序，得到 `A, B`（正确）。
2. pass 1 按中字节排序，两者中字节都是 0x00，进入同一个桶；原子散射可能把它们写成 `B, A`。
3. pass 2 按高字节排序，两者高字节都是 0x01，又在同一个桶；再次可能互换。
4. 最终 `B, A`：值相等的元素顺序被破坏，整体也不再是“先按低位、再按高位”的稳定结果。

修复就是上面的 per-block 稳定 rank：同一 block 内按线程顺序分配位置，跨 block 用 `boff` 保持块顺序。稳定版本 **4.11 ms**，比错误版本慢 1.73 倍，但 `sorted=1`、`unstable-adjacent=0`。**正确性在这里不是免费的，它值一次额外的 rank 计算与两个前缀数组。**

---

## bitonic sort：固定网络的代价与好处

bitonic 排序把数组看成一座“先升后降”的山，反复用 compare-exchange 把子序列变成 bitonic，再合并。每一层 `(k, j)` 是一个 kernel：

```cuda
__global__ void bitonic_pass(uint32_t* keys, uint32_t* vals,
                             int n, int k, int j) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int ij = i ^ j;
  if (ij <= i) return;                 // 每对只处理一次
  bool asc = ((i & k) == 0);
  uint32_t ka = keys[i], kb = keys[ij];
  bool swap = asc ? (ka > kb) : (ka < kb);
  if (swap) {
    uint32_t va = vals[i], vb = vals[ij];
    keys[i] = kb; keys[ij] = ka;
    vals[i] = vb; vals[ij] = va;
  }
}
```


**一个 8 元素的完整过程**（便于手算核对）。输入 `[3,1,4,2,5,7,6,0]`，每层的 `(k,j)` 与数组如下（与上面的 kernel 逻辑逐行一致）：

```
初始            [3, 1, 4, 2, 5, 7, 6, 0]
k=2 j=1         [1, 3, 4, 2, 5, 7, 6, 0]   每 2 个一组，方向交替
k=4 j=2         [1, 2, 4, 3, 6, 7, 5, 0]
k=4 j=1         [1, 2, 3, 4, 7, 6, 5, 0]
k=8 j=4         [1, 2, 3, 0, 7, 6, 5, 4]   前 4 个升、后 4 个降
k=8 j=2         [1, 0, 3, 2, 5, 4, 7, 6]
k=8 j=1         [0, 1, 2, 3, 4, 5, 6, 7]
```

`k` 是当前合并的段长，`j` 是段内比较距离；`(i & k) == 0` 决定这一段是升序还是降序。把 210 层全部展开就是 2^20 的规模，手算不现实，但每一层的规则完全相同。

本机 2^20 的结果：

```
[bitonic] sorted=1 value-diffs=0 multiset=same unstable-adjacent=15960
[bitonic] total 25.030 ms, 210 passes
```

210 层，每层读写整个 keys+vals。每层每对读 16 B、约一半的对写 16 B，合计约 12 MB；210 层约 2.5 GB，25 ms 折合约 100 GB/s，已经贴近本机可达带宽（Ch 0 的 copy 实测约 89–97 GB/s）。也就是说，**这个 bitonic 实现是带宽受限的，指令开销不是主要矛盾**；想快只能减少层数（shared 内多合并几层）或减少每层的字节数。

这个数字对机器状态比 radix 敏感得多：同一份二进制空载重跑是 25.0–25.6 ms，被别的 GPU 进程占用时会翻倍到约 50 ms（折合只有 50 GB/s）；同一轮的稳定 radix 则是 4.0–5.3 ms。**本章所有倍数只在同一轮测量内比较**，跨轮拼比会得到虚假的 2 倍差异。

bitonic 的两个硬限制：

- 只对 2 的幂规模自然；其他规模要补齐到 2 的幂，补的元素既浪费流量又可能影响输出。
- 不稳定：实测相邻相等 key 中有 15,960 对的原顺序被交换。需要稳定时不能直接用。

它的好处是：没有 histogram、没有原子、没有跨 block 的依赖，任意一层都是纯 map，最容易在任意 GPU 上跑对。**当 key 规模小、层数可以放进 shared、或者你只是需要一个正确的基线时，bitonic 很合适。**

---

小规模（2^16）下三条路线的对照，便于在同一张图里看趋势：

```
N=65536 keys, key range 2^24, 8-bit digits => 3 passes
[radix atomic] sorted=0 value-diffs=64072 multiset=same unstable-adjacent=41
[radix atomic] total 0.239 ms
[radix stable] sorted=1 value-diffs=0 multiset=same unstable-adjacent=0
[radix stable] total 0.373 ms
[bitonic] sorted=1 value-diffs=0 multiset=same unstable-adjacent=74
[bitonic] total 0.843 ms, 136 passes
[cpu std::sort] 3.186 ms (1 thread)
```

2^16 时 bitonic 只要 136 层，和稳定 radix 的差距从 2^20 的 6.1 倍缩到 2.26 倍；原子版本仍然错。**排序实现的相对排名随规模变化**，拿一个小 n 的结论去指导大 n 的选择是常见的误判。

正确性与内存安全的验证流程（每次改 kernel 都要跑）：

```bash
cd /tmp/pmpp-lab/ch15
nvcc -O3 -arch=sm_61 -lineinfo radix.cu -o radix
./radix small                 # 2^16 对拍 + 稳定性统计
compute-sanitizer --tool memcheck ./radix small
# ========= ERROR SUMMARY: 0 errors
```


## merge sort：把 Ch 14 的 merge 叠起来

自底向上的 merge sort 有 `log n` 层，第 `l` 层把长度为 `2^l` 的有序段两两合并。每一层都是 Ch 14 的 merge：用 co-rank 沿对角线切输出区间，块内合并，块间靠 `co` 数组传递边界。

它的成本结构与 radix 不同：

| | radix | merge sort |
|---|---|---|
| 对 key 的假设 | 固定位宽 | 只需可比较 |
| pass 数 | 3（24-bit / 8-bit） | 20（2^20） |
| 每 pass 流量 | ~32 MB | 读+写 16 MB（每层） |
| 稳定性 | 需额外 rank | 天然（tie-break 一致） |
| 适合 | 整数、固定 key | 通用比较、外部排序、链表 |

merge sort 在 GPU 上不如 radix 常见，原因是层数多、每层都要全局同步；但它的稳定性、对 key 类型的无假设、以及“可以在任意一层停下来做部分排序”的灵活性，让它在数据库与外部排序里仍然不可替代。Ch 14 的 0.66 ms 是**一次** merge；20 层就是 20 次这样的流量，规模感立刻不同。

---


## 成本下界：4.11 ms 离理论值有多远

排序至少要把每个元素读一遍、写一遍：2^20 条 8 B 记录 = 8 MB 读 + 8 MB 写 = 16 MB。本机可达带宽按 90 GB/s 算，下界约 `16 MB / 90 GB/s ≈ 0.18 ms`。

radix 做 3 个 pass，每个 pass 都读写一遍 key 与 payload，再叠加 histogram、bhist、boff 的流量，实际约 96 MB；纯带宽下界约 `96 MB / 90 GB/s ≈ 1.07 ms`。实测 4.11 ms，是“流量下界”的 3.8 倍、是“只读一遍写一遍”下界的 22 倍。

```
下界（只读写一遍）      0.18 ms
下界（3 pass × 32 MB）  1.07 ms
实测 stable radix       4.11 ms
```

差距来自三处：scatter 的随机写让 DRAM 事务放大；每 pass 的 4096×256 前缀与 256 桶扫描有固定开销；三个 kernel 之间无法重叠（scatter 必须等 scan，下一 pass 必须等上一 pass）。这告诉你优化顺序：先动 scatter 的写入局部性，再动每 pass 的固定开销，最后才考虑减少 pass 数。


### work/step 与局部性

三种排序的 work 与 step 不在一个量级，这决定了它们在硬件上的行为：

| 实现 | work | step（并行深度） | 局部性 |
|---|---|---|---|
| radix（3 pass） | `O(3n)` 次读写 + 3 次 `O(n)` 的 histogram/scan | 每个 pass 内 `O(1)`，pass 之间串行 | scatter 是 256 个桶的随机写，最差 |
| bitonic | `O(n log² n)` 次比较 | `O(log² n)` 层，每层内 `O(1)` | 早期层 `j` 小，访问局部；晚期层 `j` 大，跨整个数组 |
| merge sort | `O(n log n)` 次比较 | `O(log n)` 层 | 每层顺序读写两个有序段，局部性最好 |

局部性解释了实测排名为什么不是“work 少的赢”：bitonic 的 work 最大，但每一层都是规则的读改写，25 ms 已经贴近带宽；radix 的 work 最小，却因为 scatter 的随机写和每 pass 的固定开销只跑到 23 GB/s。merge sort 的每一层都是顺序扫描，局部性最好，但 20 层把流量放大到 `20 × 16 MB`。

稳定性的成本也要放进这张表：radix 的稳定 rank 让 `scatter_stable` 比原子版本多花 1.73 倍时间；bitonic 完全不稳定；merge sort 的稳定性来自 tie-break，不需要额外数据结构。**如果业务只要求“值有序”，bitonic 或原子 radix 的诱惑很大；一旦要求“相等元素保序”，选择面立刻收窄。**

### 怎么选：三个问题

```
key 是固定位宽的整数吗？
  ├─ 是 → 数据规模 >> 2^20？
  │        ├─ 是 → 稳定 radix（pass 数 = 位宽/digit）
  │        └─ 否 → bitonic（层数少、实现简单）或 radix
  └─ 否 → 需要稳定吗？
           ├─ 是 → merge sort（Ch 14 的 merge，逐层合并）
           └─ 否 → bitonic / 采样排序 / 库函数
```

第三个问题常被漏掉：**数据规模是不是 2 的幂**。bitonic 对非 2 的幂要补齐，补齐的元素参与比较、占用流量；radix 与 merge sort 没有这个限制。

## 对比与取舍

| 实现 | pass 数 | 实测 (2^20) | 稳定性 | 瓶颈 | 适用 |
|---|---|---|---|---|---|
| radix，原子 scatter | 3 | 2.37 ms | 错（2728 对逆序） | 原子 + 随机写 | 不要用于需要正确性的场合 |
| radix，稳定 scatter | 3 | 4.11 ms | 0 对逆序 | scan/rank、随机写 | 整数 key、固定位宽 |
| bitonic（全局） | 210 | 25.03 ms | 15,960 对逆序 | 带宽（~100 GB/s） | 小规模、2 的幂、正确性基线 |
| merge sort（Ch 14 × 20 层） | 20 层 | 每层 ~0.66 ms | 稳定 | 层间同步与流量 | 通用比较、外部排序 |
| CPU `std::sort` | — | 65.4 ms | 不稳定 | 单核 | 小规模、逃离 PCIe 往返 |

按本机数字：稳定 radix 比 CPU `std::sort` 快 **15.9 倍**，bitonic 比稳定 radix 慢 **6.1 倍**。表中 radix 取稳态 4.11 ms；GPU 冷启动或并发干扰时首轮会到 5.3 ms，比值随之变化。这两个比值都强依赖规模与 key 位宽：把 key 换成 64-bit，radix 的 pass 数从 3 变 8，优势会缩小；把 n 降到 2^16，bitonic 的层数从 210 降到 136，差距也会变。

---

## 踩雷集锦

1. **用全局原子做 radix scatter**。错误直觉：“原子分配位置天然唯一，所以正确。”正确认识：唯一不等于稳定；LSB radix 的每一 pass 必须保持相等 digit 的原顺序，原子顺序不确定，实测直接得到 `sorted=0`。
2. **只排序 key，不排序 payload**。错误直觉：“key 排好，value 跟着走就行。”正确认识：payload 必须与 key 同步交换；用 `(key, index)` 对拍时，`index` 的逆序数才是稳定性的证据。
3. **忘记 pass 之间的依赖**。错误直觉：“三个 kernel 都在一个流里，硬件会自己重叠。”正确认识：scatter 依赖 scan 的结果，下一 pass 依赖上一 pass 的完整输出；融合或双缓冲时要把这条链拆清楚。
4. **bitonic 直接处理非 2 的幂**。错误直觉：“多开几个线程，越界判断一下就行。”正确认识：网络的每一层都假设长度是 2 的幂；补齐的元素会参与比较并占据位置，输出要额外裁剪。
5. **以为 bitonic 稳定**。错误直觉：“它只交换逆序对，相等的不动。”正确认识：网络会把相等元素搬到任意位置；实测 15,960 对相邻相等 key 的原顺序被改变。
6. **digit 越宽越好**。错误直觉：“16-bit digit 只要 2 pass，肯定更快。”正确认识：65536 个桶的直方图放不进 48 KiB shared，必须分层或放全局，清空与 scan 的成本会把省下的 pass 吃回去。
7. **忽略随机写的放大**。错误直觉：“scatter 写 8 MB，就是 8 MB 流量。”正确认识：256 个桶的写是分散的，warp 内 32 个线程可能写 32 个不同区域，实际 DRAM 事务远多于 8 MB；这是 radix 难贴近带宽的原因。

---

## 进阶：再往深一层

**稳定性的证明**。归纳：假设第 `p` 个 pass 后，数组按低 `8p` 位有序且相等 key 保持原序。第 `p+1` 个 pass 按第 `p` 个字节稳定排序；对字节相同的元素，顺序不变；对字节不同的元素，按字节大小排列。合起来就是按低 `8(p+1)` 位有序且稳定。原子散射破坏的正是归纳步的“顺序不变”。

**composite key 技巧**。如果只要求“按 key 排序、相等时按原始下标排序”，可以把 `(key << 20) | index` 当成一个 44-bit 的复合 key，做 6 个 8-bit pass。这样得到的顺序天然稳定，不需要 block 内 rank；代价是 key 位宽变大、pass 数翻倍。它在“稳定性只用于打破平局”的场景很实用。

**MSD radix 与分段**。先按最高字节把数据分到 256 段，再对每段递归。段的边界来自一次 histogram + scan，之后每段可以独立排序；这适合“key 分布极不均匀”或“只取 top-k”的场景。top-k 的选择可以用 radix select：histogram 找到第 k 个元素所在的桶，只递归那一桶，不需要全排序。

**带宽下界**。N 条 8 B 记录，至少要读一遍、写一遍 = 16 MB；本机 4.11 ms 对应约 4 MB/ms，离 90 GB/s 还有 4 倍以上。下界告诉我们：还有空间，但空间不在“少做几次 pass”，而在“把 scatter 的随机写变成更连续的事务”和“减少每 pass 的 histogram 重读”。

---

## 动手练习

1. 把 `scatter_atomic` 与 `scatter_stable` 的输出都保留，写一个检查器统计“相邻相等 key 的原始下标逆序数”，验证 2728 与 0 的差异。
2. 把 digit 宽度改成 4 bit（6 pass），重跑 2^20，记录总时间与每 pass 时间，解释为什么不是简单的 2 倍。
3. 给 bitonic 加 shared 内合并：一个 block 处理 1024 个元素，先在 shared 里完成低 10 层的所有 pass，再写回全局。数一数全局 pass 从 210 降到多少。
4. 用 Ch 14 的 merge 写一个两层的 merge sort（先排 2^19 的两半，再合并），与稳定 radix 比较 2^20 的时间。
5. 把 key 换成 64-bit（8 pass），重跑 radix，观察它与 CPU `std::sort` 的比值如何变化。

---

## 本章重点整理

- radix 把排序变成 `ceil(bits/digit)` 次稳定的计数排序；每 pass 是 histogram → scan → scatter，三者串行依赖。
- 稳定性不是装饰：LSB radix 的每一 pass 都必须稳定，否则高位 pass 无法恢复低位建立的顺序；原子散射实测得到 `sorted=0`。
- 稳定 scatter 的代价是 block 内 rank + 跨 block 前缀；本机 4.11 ms，比错误的原子版本慢 1.73 倍，但正确。
- bitonic 是 `log² n` 层的比较网络，210 层、25 ms、带宽受限；实现简单，但不稳定、只适合 2 的幂。
- merge sort 是 `log n` 层 Ch 14 的 merge，稳定、通用，但层间流量大。
- 本机 2^20：稳定 radix 4.11 ms，bitonic 25.0 ms，CPU `std::sort` 65.4 ms。

## 自我检核

- [ ] 不看笔记，能画出 radix 一个 pass 的三个阶段，并说出谁依赖谁。
- [ ] 能用一个具体 key 对解释“原子散射为什么让 LSB radix 失效”。
- [ ] 能写出稳定 scatter 的三个位置分量（`doff`、`boff`、block 内 rank），并解释每个分量的含义。
- [ ] 能解释 bitonic 为什么是带宽受限，以及它的 pass 数为什么是 `log n(log n+1)/2`。
- [ ] 能说出在什么数据规模与 key 类型下，merge sort 会比 radix 更合适。
- [ ] 拿到一个排序需求，能先问清三件事：key 位宽、是否需要稳定、数据规模是否 2 的幂。

## 延伸阅读

- **PMPP 4th ed., Chapter 13 “Sorting”**
  - 读什么：13.1–13.4 节，radix sort 的多 pass 结构与 bitonic 的对比。
  - 学到什么：本章的蓝本；书中对 histogram 依赖与稳定性的讨论。
  - 前提：读完 Ch 11（histogram）、Ch 12（reduction）、Ch 13（scan）。
- **Satish, Harris, Garland, “Designing Efficient Sorting Algorithms for Manycore GPUs” (IPDPS 2009)**
  - 读什么：radix sort 的 block 级 histogram 与 scan 设计。
  - 学到什么：为什么 per-block histogram + 全局前缀是 GPU radix 的标准结构。
  - 前提：熟悉 CUDA 与 scan。
- **Merrill, Grimshaw, “Revisiting Sorting for GPGPU Stream Architectures” (PACT 2010)**
  - 读什么：radix 与 merge sort 的对比、负载均衡与 CTA 设计。
  - 学到什么：生产级排序如何选择 digit 宽度与 block 大小。
  - 前提：能读架构会议论文。
- **Batcher, “Sorting Networks and Their Applications” (AFIPS 1968)**
  - 读什么：bitonic 网络的定义与证明。
  - 学到什么：为什么 `log² n` 层可以排序；比较网络的视角。
  - 前提：离散数学基础。
- **NVIDIA CUB 文档，“DeviceRadixSort”**
  - 读什么：`SortPairs` / `SortKeys` 的接口与 tuning 说明。
  - 学到什么：工业实现如何处理稳定性、位宽与多 pass。
  - 前提：会编译 CUB 示例。

> 下一章不再引入新算法，而是把 Part II 的七个模式放进同一张表：它们的 work/step、通信方式、复用手段与典型瓶颈，以及真实 kernel 如何把它们组合起来。

→ [Ch 16 模式综合：把 Part II 拆成可组合的积木](./16-pattern-synthesis.md)
