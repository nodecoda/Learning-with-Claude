# Ch 21 — 计算思维：从问题到模式到优化

> **目标**：把“拿到一个问题”拆成可执行的决策流程：先分解，再选模式，再用 work/step、roofline、数据布局做纸面模型，最后才写 kernel。用图像管线、稀疏图、DL 训练三个案例走完整流程；给出一张可复用的决策树和一个小型 roofline 计算器。

> **环境**：本章不引入新的 GPU 实验。所有数字来自本课已跑过的章节：Ch 6 的 GEMM、Ch 9 的卷积、Ch 10 的 stencil、Ch 11 的直方图、Ch 12 的 reduction、Ch 17/18 的稀疏与图、Ch 19 的卷积网络、Ch 20 的 Jacobi。复现路径在各节回链。

---

## 为什么需要这个？

前面二十章给了你一套模式：map、stencil、reduction、scan、histogram、GEMM、conv、稀疏、图遍历。真正的工作不是“知道这些模式”，而是拿到一个没见过的需求时，判断：

1. 它能不能拆成独立的任务？
2. 它像哪个模式？像的部分和不完全像的部分分别是什么？
3. 瓶颈是 FLOP、字节、延迟、同步还是收敛？
4. 数据怎么排，才能让 warp 合并、让复用发生？
5. 该写 kernel、调库，还是换算法？

这五个问题就是“计算思维”（computational thinking）在 GPU 性能工程里的具体形态。PMPP 第 19 章专门讲这个框架；本章把它落到三个案例上，并给出一张可以贴在桌边的决策树。

一个常见的失败方式是“手里有锤子，看什么都是钉子”：学了 GEMM tiling，就把卷积硬套 im2col；学了 shared memory，就给 5 点 stencil 加 tile。结果可能比朴素版还慢。本章的目标是让你在动手前先用纸算一遍，知道“这个优化应该赢在哪里”，再去测。

---

## 先建立直觉：性能工程是一张地图

```
                          ┌──────────────────────┐
                          │ 问题：输入 → 输出     │
                          └──────────┬───────────┘
                                     │
                     ┌───────────────▼────────────────┐
                     │ 1. 分解：哪些部分独立？          │
                     │    data / task / pipeline / 依赖 │
                     └───────────────┬────────────────┘
                                     │
                     ┌───────────────▼────────────────┐
                     │ 2. 模式：输出是逐元素、邻域、     │
                     │    聚合、扫描、矩阵乘、图？       │
                     └───────────────┬────────────────┘
                                     │
                     ┌───────────────▼────────────────┐
                     │ 3. 模型：work/step、AI、roofline │
                     │    瓶颈是 compute/memory/latency │
                     └───────────────┬────────────────┘
                                     │
                     ┌───────────────▼────────────────┐
                     │ 4. 布局：AoS/SoA、NCHW/NHWC、CSR │
                     │    合并、复用、bank conflict     │
                     └───────────────┬────────────────┘
                                     │
                     ┌───────────────▼────────────────┐
                     │ 5. 测量：先跑基线，再做单变量    │
                     │    对照，最后看 roofline 位置    │
                     └────────────────────────────────┘
```

这张图的顺序不能反。先写 kernel 再想“它属于什么模式”，很容易在错误的抽象层次上优化：把带宽受限的 stencil 的 FMA 展开得更漂亮，或者给一个 launch 开销主导的小 kernel 加 shared memory。

---

## 第一步：分解，先找独立性

并行化的第一步不是选线程，而是找“哪些计算之间没有依赖”。

| 分解方式 | 独立性来源 | 例子 | 风险 |
|---|---|---|---|
| 数据并行（data parallel） | 每个输出只依赖自己的输入 | 逐元素 ReLU、vector add、图像像素 | 负载不均、边界 |
| 任务并行（task parallel） | 不同任务之间无依赖 | 多路视频解码、多个独立样本 | 任务粒度、调度 |
| 流水线（pipeline） | 阶段之间有顺序，但阶段内并行 | 图像 blur → histogram → resize | 阶段间缓冲、气泡 |
| 层同步（level-synchronous） | 同一层的顶点/网格点独立 | BFS、Jacobi、stencil 迭代 | 每层屏障、收敛 |
| 归约/扫描 | 有结合律，但依赖链长 | sum、softmax、prefix sum | work/step、数值误差 |

“数据并行”不等于“每个线程一个元素”。如果每个输出要做 144 次乘加（Ch 19 的卷积），一个线程一个输出会让每个线程的指令数很长；如果每个输出只做一次加法（vector add），一个线程多个元素反而能摊薄 launch 和索引开销。

分解之后，先估**并行度**：有多少个独立输出？本机 640 个 FP32 lane，如果独立输出只有 1000 个，每个 lane 平均不到 2 个，occupancy 和尾效应会很明显；如果有 100 万个，才值得谈 tiling 和复用。

---

## 第二步：选模式，形状对上才谈优化

模式不是按名字匹配，而是按“输出的依赖形状”匹配。

| 模式 | 输出依赖 | 典型算子 | 主要瓶颈 | 本课 |
|---|---|---|---|---|
| map | 单个输入元素 | ReLU、scale、vector add | 带宽、launch | Ch 3 |
| stencil | 固定邻域 | 5/9/25 点、卷积（单通道） | 带宽、halo | Ch 9/10 |
| reduction | 整个输入/一行 | sum、max、norm、softmax 分母 | 归约延迟、work/step | Ch 12 |
| scan | 前缀 | prefix sum、stream compaction | work/step、bank conflict | Ch 13 |
| histogram | 按值分桶 | 直方图、group-by | 原子争用 | Ch 11 |
| GEMM/conv | 两个矩阵/窗口 | 全连接、卷积、attention | 复用、tile、布局 | Ch 6/19 |
| 稀疏 | 不规则的邻居集合 | SpMV、稀疏卷积 | 负载不均、随机访存 | Ch 17 |
| 图遍历 | 逐层扩展的 frontier | BFS、连通分量 | 原子、frontier 波动 | Ch 18 |
| 迭代求解 | 全局收敛 | Jacobi、CG、multigrid | 收敛、通信 | Ch 20 |

两个容易混淆的例子：

- **卷积不总是 GEMM**。Ch 19 的 `C=16, K=32, 3×3` 形状，direct tiled 2.458 ms，im2col+GEMM 2.979 ms；只有当 `C·R²` 和 `K` 都大、GEMM 能跑满时，im2col 才赢。按名字把卷积映射成 GEMM，可能多做 75 MB 的物化流量。
- **BFS 不总是 SpMV**。BFS 的每一步只做一次比较和一次原子，算术强度极低；SpMV 至少有一次乘加。两者都用 CSR，但优化方向不同：BFS 要减少原子和切换方向，SpMV 要提高合并和负载均衡。

选模式时，问三个问题：

1. 输出是“一个值”“一个向量”还是“一整张图”？
2. 输入到输出的依赖是“点对点”“邻域”还是“全局”？
3. 依赖是“一次算完”还是“迭代到收敛”？

---

## 底层机制：性能模型（roofline 与 work/step）

这一步对应流程里的第三步：把模式翻译成可检验的数字，再决定优化方向。

### roofline：算术强度决定上限

```
算术强度 AI = FLOP / DRAM 字节
ridge point = 峰值 FLOP/s / 峰值带宽 = 1.86e12 / 112.1e9 ≈ 16.6 FLOP/byte

AI < 16.6  → 带宽受限，理论上限 = 字节 / 带宽
AI > 16.6  → 计算受限，理论上限 = FLOP / 峰值
```

关键是**用 DRAM 字节，不是 request 字节**。Ch 20 的 5 点 Jacobi 每点发 20 B 请求，但 DRAM 侧只有 8 B；用 20 B 算会得到 AI=0.25，用 8 B 算才是 0.625。两者都低于 ridge，但后者才对应物理带宽。

一个 20 行的计算器：

```python
PEAK_FLOPS = 1.86e12     # GTX 1050 FP32
PEAK_BW    = 112.1e9     # GB/s

def bound(name, flops, bytes_, measured_ms=None):
    ai = flops / bytes_
    t_compute = flops / PEAK_FLOPS * 1e3   # ms
    t_memory  = bytes_ / PEAK_BW * 1e3     # ms
    lim = "compute" if t_compute > t_memory else "memory"
    ideal = max(t_compute, t_memory)
    eff = "" if measured_ms is None else f"  measured {measured_ms:.3f} ms ({ideal/measured_ms*100:4.1f}% of ideal)"
    print(f"{name:22s} AI={ai:6.2f} FLOP/B  ideal={ideal:7.4f} ms  {lim}-bound{eff}")
```

本机输出（数字来自各章实测）：

```
conv 3x3 C16 K32       AI= 47.94 FLOP/B  ideal= 0.3247 ms  compute-bound  measured 2.458 ms (13.2% of ideal)
jacobi 5pt 1024^2      AI=  0.62 FLOP/B  ideal= 0.0748 ms  memory-bound  measured 0.104 ms (72.0% of ideal)
conv 5x5 1024^2        AI=  6.25 FLOP/B  ideal= 0.0748 ms  memory-bound  measured 0.249 ms (30.1% of ideal)
reduction 64MiB        AI=  0.25 FLOP/B  ideal= 0.5987 ms  memory-bound  measured 0.667 ms (89.8% of ideal)
GEMM 1024^3            AI=170.67 FLOP/B  ideal= 1.1546 ms  compute-bound  measured 2.220 ms (52.0% of ideal)
```

读法：

- **conv 3×3** 在理想复用下是 compute-bound，理论上限 0.325 ms；实测 2.458 ms 只到 13%，说明瓶颈不是带宽，而是指令、occupancy 和 tile 效率。优化方向是减少指令/提高复用，不是“再省一点字节”。
- **Jacobi 5 点** 是 memory-bound，理想 0.0748 ms，实测 0.104 ms 到 72%；已经接近带宽上限，继续优化 kernel 的空间有限，下一步该换算法（multigrid）或换精度。
- **conv 5×5** 的理想是 0.0748 ms，实测 0.249 ms 只到 30%。它虽然是 memory-bound，但 halo、屏障和 shared 阶段化让小 tile 的效率很低；这也是 Ch 9/10 反复说的“tiling 不是自动更快”。
- **reduction** 到 90%，已经很好；剩余 10% 是归约尾部和 launch。
- **GEMM 1024³** 到 52%，是 FP32 CUDA core 的合理水平；要再往上，需要更好的 tile/寄存器复用，或者换 Tensor Core（Ch 22）。

roofline 只回答“上限在哪”，不回答“为什么没到”。没到上限时，下一步是看 occupancy、指令混合、访存模式，而不是继续套同一个优化。

### work 与 step

- **work**：总操作数。归约是 `N` 次加法；BFS 是 `E` 条边；卷积是 `B·K·H·W·C·R²` 次乘加。
- **step**：依赖深度。归约是 `log N`；扫描是 `log N`；BFS 是图的直径；Jacobi 是迭代次数。

step 决定“至少等多少轮”，work 决定“总共做多少事”。一个算法可以 work-efficient 但 step 很长（串行归约），也可以 step 很短但 work 更多（Hillis-Steele 扫描，`N log N`）。Ch 12/13 的取舍都是这两个维度的权衡。

对迭代求解，step 还有一个更贵的含义：**收敛次数**。Ch 20 的 Jacobi 在 `N=1024` 上跑 2000 次误差还有 0.91；单次 kernel 0.104 ms，2000 次是 208 ms，但离收敛还远。此时优化单次 kernel 的 10% 没有意义，换 multigrid 把 `O(N²)` 降到 `O(N)` 才是数量级的改进。

### occupancy 与延迟隐藏

occupancy 不是越高越好。Ch 7 的实测：256 threads/block、0K smem 时 100% occupancy 2.361 ms；25% occupancy 3.151 ms；3.1% occupancy 23.645 ms。低 occupancy 会让延迟藏不住，但高 occupancy 也可能被寄存器/带宽限制，收益递减。

判断顺序：

1. 先算 roofline，确定 compute 还是 memory 受限。
2. 如果是 memory 受限，先看 DRAM 字节和合并，再看 occupancy。
3. 如果是 compute 受限，先看指令混合和 tile 复用，再看 occupancy。
4. 如果两者都远没到上限，可能是 launch 开销、分支/发散或同步。

---

## 第四步：数据布局，决定访存能不能合并

| 布局 | 排列 | 适合 | 不适合 |
|---|---|---|---|
| AoS | `struct {x,y,z}` 连续 | 一个线程处理整个结构体 | 只读一个字段时浪费带宽 |
| SoA | `x[]`, `y[]`, `z[]` 分开 | warp 读同一字段，合并 | 需要同时读多字段时多路请求 |
| NCHW | `[N][C][H][W]` | 逐通道 2D tile、传统卷积 | 跨通道向量化差 |
| NHWC | `[N][H][W][C]` | 逐像素通道向量、Tensor Core | 逐通道 2D tile 的 stride 大 |
| CSR | `rowPtr`, `col`, `val` | 稀疏矩阵/图，行内连续 | 动态插入、负载不均 |
| bitmap | 每元素 1 bit | visited、mask | 需要计数/距离时不够 |

布局不是“实现细节”，它直接决定合并访问和复用。Ch 7 的 stride 实验：stride=1 有用带宽 80.9 GB/s，stride=8 掉到 12.7 GB/s，DRAM 流量仍约 101.6 GB/s；差的不是物理带宽，是每个 sector 里被用到的字节比例。

布局转换也有成本。Ch 19 的 NCHW→NHWC 要读写整个 tensor；一个 `4×32×128×128` 的 tensor 转一次约 16.8 MB，按 112 GB/s 估算 0.15 ms，加转换开销约 0.2 ms 量级。如果每个 layer 都转一次，收益会被吃掉。正确做法是让整个模型统一用一种布局，而不是在 layer 边界来回转。

---

## 案例一：图像管线（blur → histogram → resize）

**问题**：一张 4K 图像（3840×2160），先做 5×5 高斯模糊，再统计 256 bin 的灰度直方图，最后缩放到 1920×1080。

**分解**：

- blur：每个输出像素依赖 5×5 邻域 → stencil，数据并行。
- histogram：每个像素对 bin 做一次原子加 → histogram，按值聚合。
- resize：每个输出像素从输入采样 → map/gather，数据并行。

**模式与模型**：

- 5×5 blur 的算术强度约 6.25 FLOP/byte（Ch 9/10），低于 ridge 16.6，带宽受限。[Ch 9 — 卷积](./09-convolution.md) 的 5×5 shared 版在 1024² 上 0.249 ms；[Ch 10 — Stencil](./10-stencil.md) 的 5 点 stencil 在 2048² 上 0.428 ms / 78.5 GB/s。
- histogram 的算术强度约 0.25 FLOP/byte，朴素全局原子会被争用拖死。[Ch 11 — 并行直方图](./11-parallel-histogram.md) 的 16 MiB、256 bins：naive 7.047 ms（2.4 GB/s），shared 私有化 0.664 ms（25.3 GB/s），约 10.6×。瓶颈是原子串行化，不是带宽。
- resize 是 gather，读模式取决于缩放比例；双线性插值每个输出读 4 个输入，复用低，带宽受限。

**优化决策**：

1. blur 和 histogram 都要把整张图读一遍。如果分成两个 kernel，中间结果要写回 global 再读一遍；4K RGBA 约 33 MB，多一趟 66 MB，约 0.6 ms。
2. 可以融合：blur 的输出在 shared/寄存器里，直接对 256 个 bin 做 shared 原子，最后每 block 合并一次全局。代价是 shared 预算：5×5 tile + 256 个计数器，`32×8` tile 的 shared 约 `34×12×4 = 1.6 KiB`，加 1 KiB 计数器，仍然很小。
3. 如果融合，histogram 的输入不再是“原图”，而是“blur 后的值”；语义要确认（统计模糊前还是模糊后）。这是计算思维里“优化改变语义”的典型陷阱。
4. resize 放在最后，单独一个 kernel；它的输出小（1920×1080），写带宽不是主项。

**结论**：blur+histogram 融合，resize 单独。预期收益是省掉一趟 33 MB 的中间读写；实际是否赢，要看融合后 shared 原子是否成为新瓶颈。Ch 11 的私有化已经把原子成本降到接近只读基线（0.664 ms vs 0.411 ms），融合的收益主要来自带宽，按 112 GB/s 估算约 0.3–0.6 ms。

---

## 案例二：稀疏图（BFS）

**问题**：100 万顶点、1600 万条有向边的随机无向图，从顶点 0 做 BFS，求所有顶点的距离。

**分解**：

- 每一层：遍历 frontier 的邻居，标记未访问的顶点，加入下一层。
- 同一层的顶点独立；层与层之间有依赖（level-synchronous）。

**模式与模型**：

- 图遍历，CSR 存储（64.8 MiB），bitmap/数组存 visited。
- 算术强度极低：每条边一次比较 + 一次原子，几乎没有 FLOP。瓶颈是随机访存、原子争用、frontier 负载不均。
- [Ch 18 — 图遍历](./18-graph-traversal.md) 实测：top-down 42.889 ms，3.73 亿边/s，逻辑流量 133.5 MiB，有效 3.3 GB/s；direction-optimizing 10.295 ms，15.5 亿边/s，4.16×。

**优化决策**：

1. frontier 小时用 top-down（push）：只遍历 frontier 的边，原子少。
2. frontier 大时用 bottom-up（pull）：扫描所有未访问顶点，找已访问邻居，避免每条边一次原子。
3. 方向切换的阈值不是魔法；Ch 18 用 `N/16` 是这张图的经验值，换图要重新测。
4. 如果图是动态的，CSR 重建成本高；考虑“静态 CSR + 增量边列表”，或者接受重建。

**work/step**：work 是访问的边数（约 `E` 的常数倍），step 是 BFS 的层数（本图最大距离 6，层数是个位数）。层数少意味着 barrier 少，但也意味着每一层的 frontier 很大，原子/随机访存集中。这个形状和 stencil 的“很多次迭代、每次很便宜”相反：BFS 是“很少层、每层很贵”。

---

## 案例三：DL 训练（一个卷积层）

**问题**：[Ch 19 — 深度学习](./19-deep-learning.md) 的卷积层 `B=4, C=16, H=W=128, K=32, 3×3`，训练时前向 + 反向。

**分解**：

- 前向：卷积 + bias + ReLU，逐层依赖。
- 反向：`dX` 和 `dW` 两块 GEMM/卷积，层内可并行。
- 数据并行：batch 内样本独立；模型并行：大层切分（本章规模不需要）。

**模式与模型**：

- 前向 604 MFLOP，理想 DRAM 12.6 MB，AI≈48，compute-bound；direct tiled 2.458 ms / 246 GFLOP/s，im2col+GEMM 2.979 ms / 203 GFLOP/s（Ch 19）。
- 训练 FLOP 约 3× 前向（前向 + dX + dW）；如果 batch 小，GEMM 的 `M` 小，利用率低。
- [Ch 6 — 内存层次与数据局部性](./06-memory-architecture-locality.md) 的方阵 GEMM 能到 970 GFLOP/s，但本章的卷积 GEMM 只有 245 GFLOP/s；形状（`M=32, Kdim=144`）比“是不是 GEMM”更重要。

**优化决策**：

1. `C·R²` 小、`K` 小：direct conv 的 shared tile 更划算，避免 im2col 的 9× 膨胀。
2. `C·R²` 大、`K` 大、batch 大：implicit GEMM（不物化 cols）或 cuDNN/Winograd。
3. 训练时优先保证 batch 和精度（FP32/BF16），推理时再考虑量化/融合。
4. 多 GPU 时，数据并行会把梯度做 all-reduce；通信量与参数量成正比，与 batch 成反比。计算/通信比低时，增加 GPU 不一定加速。

**work/step**：work 是三层 GEMM/卷积的 FLOP；step 是网络深度（层与层之间的依赖）。数据并行把 batch 维切开，step 不变；模型并行把单层切开，step 增加但单层能放进显存。这个取舍在大模型训练里比 kernel 优化更决定成败。

---

## 决策树

```
拿到一个问题
│
├─ 输出是逐元素/固定邻域？
│   ├─ 是 → map / stencil
│   │      ├─ 算 AI：< ridge? → 带宽受限 → 合并、向量化、必要时 tiling
│   │      └─ AI 高但没到峰值 → 看指令/occupancy/tile
│   └─ 否 ↓
│
├─ 输出是聚合（一个值/一行）？
│   ├─ 是 → reduction / histogram
│   │      ├─ 有原子争用？ → 私有化/副本/warp 聚合（Ch 11）
│   │      └─ 依赖链长？ → 树形/warp shuffle（Ch 12）
│   └─ 否 ↓
│
├─ 输出是前缀/压缩/排序？
│   ├─ 是 → scan / merge / sort
│   │      └─ 看 work/step、bank conflict、全局同步（Ch 13–15）
│   └─ 否 ↓
│
├─ 输出是矩阵乘/卷积/attention？
│   ├─ 是 → GEMM / conv
│   │      ├─ 形状大、复用高 → tiled GEMM / implicit GEMM
│   │      ├─ 形状瘦、C·R² 小 → direct conv
│   │      └─ 需要更高峰值 → Tensor Core（Ch 22）
│   └─ 否 ↓
│
├─ 输入是稀疏/图？
│   ├─ 是 → CSR/COO + SpMV/BFS
│   │      ├─ 负载不均 → merge-based / 行分组（Ch 17）
│   │      └─ frontier 波动 → direction-optimizing（Ch 18）
│   └─ 否 ↓
│
└─ 需要迭代到收敛？
    ├─ 是 → stencil/FFT/迭代求解
    │      ├─ 单次带宽受限 → 先吃满带宽
    │      └─ 收敛慢 → 换算法（multigrid/CG/FFT 求解）
    └─ 否 → 回到分解，检查是否有隐藏的全局依赖
```

树的每个叶子都对应一个“先做什么”的顺序。注意：**树不是按学科分的**。MRI 重建同时落在 FFT、stencil、reduction；BFS 同时落在图遍历、reduction/scan；DL 训练同时落在 conv/GEMM、reduction、逐元素。一个真实问题通常是多个模式的组合，先拆再选。

---

## 对比与取舍：三个案例并排

| 维度 | 图像管线 | 稀疏图 BFS | DL 训练 |
|---|---|---|---|
| 主要模式 | stencil + histogram + gather | 图遍历 + 原子 | conv/GEMM + reduction |
| 算术强度 | blur 6.25，histogram 0.25 | 极低（每条边一次比较） | 前向 48（理想） |
| 瓶颈 | 带宽、原子争用 | 随机访存、原子、frontier 波动 | 复用、tile、batch、通信 |
| 关键优化 | 融合、shared 私有化 | 方向切换、CSR、减少原子 | direct vs im2col、布局、精度 |
| 本机数字 | blur 0.249 ms；hist 0.664 ms | 42.9 → 10.3 ms（4.16×） | direct 2.458 ms；im2col 2.979 ms |
| 不该做什么 | 给 histogram 加 tiling | 给 BFS 做 GEMM 式展开 | 小 `K` 时强行 im2col |

三个案例的共同点：**先判断瓶颈类型，再选优化**。图像管线的 histogram 是原子受限，不是带宽；BFS 是随机访存/原子受限，不是 FLOP；DL 卷积在理想复用下是 compute-bound，但实测没到峰值，问题在指令/tile 而不是带宽。把这三个判断搞反，优化就会打在空气上。

---

## 踩雷集锦

1. **按名字匹配模式，不看形状**。“卷积就是 GEMM”“BFS 就是 SpMV”“stencil 就该用 shared”——这三句话在本课都有反例。Ch 19 的 direct tiled 比 im2col+GEMM 快 21%；Ch 18 的 BFS 有效带宽只有 3.3 GB/s，远低于 SpMV 的 83.1 GB/s；Ch 10 的 5 点 shared 比 naive 慢 1.9×。先看依赖形状和字节账，再决定模式。

2. **在带宽受限的 kernel 上优化 FLOP**。5×5 卷积的 AI 是 6.25，低于 ridge 16.6；把 FMA 展开得再漂亮，也不会超过带宽上限。先算 AI，再决定是省字节还是省指令。

3. **用 request 字节算 roofline**。Ch 20 的 Jacobi request 是 201 GB/s（超过峰值），DRAM 侧只有 80.5 GB/s。用 request 字节会把一个已经到 72% 带宽的 kernel 误判成“还能优化 3 倍”。

4. **忽略 launch 开销和小规模**。vector add `N=1024` 只有 8.0 GB/s，`N=65536` 是 172.5 GB/s（数据在 L2），`N=64M` 是 95.9 GB/s。小规模时，kernel launch 和尾部效应主导，roofline 的“带宽上限”根本不是瓶颈。

5. **以为 GPU 一定比 CPU 快**。Ch 2 的 CPU vector add 8 线程 43.0 ms / 18.7 GB/s；GPU 在同样规模下快，但小规模、低并行度、分支密集的任务，CPU 可能赢。先看并行度和数据规模，再选设备。

6. **忽略布局转换的成本**。NCHW→NHWC 一次 16.8 MB 读写，按 112 GB/s 估算约 0.15 ms，加转换开销约 0.2 ms 量级；如果每个 layer 都转，收益会被吃掉。布局要全局统一，不要在热点路径上来回转。

7. **把“迭代次数”当成“计算量”**。Jacobi 单次 0.104 ms 看起来很快，但 `N=1024` 要 `O(N²)` 次才收敛；BFS 只有个位数层，但每层很贵。先算总时间 = 单次时间 × 次数，再决定优化哪一段。

---

## 进阶：再往深一层

### 性能模型的三层

1. **roofline**：FLOP/字节，给出 compute/memory 上限。
2. **queueing/Little's law**：并发请求数 = 带宽 × 延迟；用来判断“延迟能不能被藏住”。
3. **cache/层次模型**：L1/L2/DRAM 的容量与带宽；用来判断工作集是否溢出。

roofline 只给一阶判断；真正解释“为什么只到 13%”需要第二、三层。Ch 7 的 stride 实验、Ch 6 的 tile 实验都是在这层做的。

### 自动调参与性能可移植性

同一个 kernel 在不同 GPU 上的最优 tile/block 不同。生产代码常用 autotuning（cuDNN benchmark、Triton autotune、CUTLASS profiler）在目标设备上实测候选。代价是编译/启动时间，以及形状变化时的重新调参。理解 roofline 和 work/step，能帮你缩小搜索空间，而不是盲试。

### 算法换硬件

Ch 20 的 FFT 求解 Poisson 把 `O(N²)` 迭代换成 `O(N log N)`；Ch 22 的 Tensor Core 把 FP32 FMA 换成 `m16n8k16` 的矩阵指令。这两类改进都比 kernel 微调大一个数量级。计算思维的最后一步是问：**这个问题的算法/硬件单元，是不是选错了？**

---

## 动手练习

1. 拿一个你写过的 kernel，按本章的五步走一遍：分解、模式、roofline、布局、测量。写下每一步的结论，特别是“瓶颈类型”和“下一步该做什么”。
2. 用 `roofline.py` 给 Ch 17 的 CSR SpMV 和 Ch 18 的 BFS 各算一次。SpMV 的逻辑流量 47.97 MiB、时间 0.6054 ms；BFS 的逻辑流量 133.5 MiB、时间 42.889 ms。它们各自离上限多远？瓶颈是带宽还是别的？
3. 取一个 PyTorch 模型的一层，估算它的 FLOP 和 DRAM 字节，用 roofline 判断 compute/memory bound；再用 `torch.profiler` 或计时验证。误差来自哪里？
4. 设计一个“blur + histogram”融合 kernel，估算融合前后的 DRAM 字节；如果融合后 shared 原子成为瓶颈，给出降级方案。
5. 给一个你熟悉的科学计算/图像/图问题画决策树，标出每个分支的判断依据和本课对应的章节。

---

## 本章重点整理

- 计算思维的五步：分解 → 选模式 → 纸面模型（work/step、roofline）→ 数据布局 → 测量。
- 模式按“输出依赖形状”匹配，不按名字；卷积不总是 GEMM，BFS 不总是 SpMV，stencil 不总是该用 shared。
- roofline 的 AI 必须用 DRAM 字节；request 字节会把 Jacobi 的 80.5 GB/s 误算成 201 GB/s。
- work 决定总量，step 决定依赖深度；迭代求解还要加上“收敛次数”这个第三维。
- 三个案例的瓶颈分别是：图像管线（带宽 + 原子）、BFS（随机访存 + 原子 + frontier 波动）、DL 训练（复用/tile/batch/通信）。
- 优化前先问“瓶颈是 compute、memory、latency 还是 convergence”；答错就会把力气花在错误的地方。

## 自我检核

- [ ] 能不看笔记，画出本章的五步决策流程，并说出每一步的一个判断依据。
- [ ] 拿到一个“图像缩放 + 边缘检测 + 统计”的管线，能拆成模式并指出哪里可以融合、哪里不能。
- [ ] 能解释为什么 BFS 的有效带宽只有 3.3 GB/s，而 SpMV 能到 83.1 GB/s。
- [ ] 能用一个卷积层的 FLOP/字节算出 AI，并判断它理论上 compute 还是 memory bound。
- [ ] 能解释“request 带宽”和“DRAM 带宽”的区别，并各举一个本课的例子。
- [ ] 能说出 work、step、收敛次数分别什么时候成为主导。
- [ ] 能举出至少两个“按名字匹配模式会出错”的例子。
- [ ] 能解释为什么小规模 vector add 的带宽远低于大规模。

## 延伸阅读

- **PMPP 4th ed., Chapter 19 “Computational Thinking”**
  - 读什么：19.1–19.6 节，问题分解、模式选择、roofline、性能模型与案例。
  - 学到什么：本章的原始框架；本课用 GTX 1050 的实测数字把每个判断落到具体毫秒和 GB/s。
  - 前提：读完本课 Ch 6、Ch 9、Ch 12、Ch 19、Ch 20。
- **Williams, Waterman, Patterson, “Roofline: An Insightful Visual Performance Model for Multicore Architectures”** — CACM, 2009
  - 读什么：roofline 的原始定义、ridge point、cache-aware 扩展。
  - 学到什么：AI 与上限的严格推导；为什么“先算 roofline 再优化”是通用方法。
  - 前提：基本的计算机体系结构与浮点运算。
- **Hennessy & Patterson, *Computer Architecture: A Quantitative Approach*, 6th ed.**
  - 读什么：第 1–2 章的定量原则、Amdahl 定律、带宽/延迟、队列模型。
  - 学到什么：性能测量的方法论；本章的 work/step 与 roofline 在体系结构层面的根。
  - 前提：读过本课 Ch 2。
- **Asanovic et al., “A View of the Parallel Computing Landscape”** — CACM, 2009
  - 读什么：Berkeley dwarfs（13 类并行模式）与“模式驱动”的并行编程观点。
  - 学到什么：本章模式表的来源之一；为什么按模式组织比按学科组织更可复用。
  - 前提：有并行编程基础。
- **Sze et al., *Efficient Processing of Deep Neural Networks***
  - 读什么：第 4–6 章的数据流、复用、roofline 与加速器设计。
  - 学到什么：把本章的 DL 案例放到更一般的“数据流/复用”框架里；为 Ch 22 的 Tensor Core 做铺垫。
  - 前提：读完本课 Ch 19。

> 计算思维把“写 kernel”放到了最后一步：先分解、选模式、算模型、定布局，再决定要不要写、写什么。下一章换一个硬件单元：Tensor Core 如何把矩阵乘的峰值再提高一个数量级，以及为什么它的形状约束会反过来改变你的 tile 和数据布局。

→ [Ch 22 Tensor Core 与现代 GPU：从 m16n8k16 到稀疏与低精度](./22-tensor-cores-modern-gpu.md)
