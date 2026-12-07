# Ch 1 — PMPP 怎么读：23 章地图、三条主线与 12 个模式

> **目标**：在动手之前先看清整本书的结构：PMPP 第 4 版 23 章分别在回答什么问题，哪些章是地基、哪些是模式、哪些是应用；本课如何把它们重排成 29 章；以及“执行模型 / 性能模型 / 并行模式”三条主线如何贯穿始终。学完你能自己决定：遇到一个新 kernel，该回书里查哪一章。

> **环境**：本章是导读，不需要 GPU；提到的实验在后续章节用 GTX 1050（sm_61）实测。

---

## 为什么需要这个？

PMPP 很厚。逐章从第一页读到最后一页，通常会在第 4 章（计算架构）和第 5 章（内存架构）卡住，然后在第 7 章之后失去方向：卷积、stencil、histogram、reduction、scan、merge、sorting 看起来是七个独立问题，为什么要放在一起？

答案是：这本书不是“CUDA API 手册 + 七个例子”，而是一条从**执行模型**到**性能模型**再到**模式库**的课程设计。七个模式是同一套分析方法的七次练习：

- 卷积和 stencil 练的是**数据复用**；
- histogram 练的是**原子操作与争用**；
- reduction 和 scan 练的是**线程合作与 work efficiency**；
- merge 和 sorting 练的是**动态输入划分**；
- 稀疏矩阵和图遍历练的是**不规则数据与负载均衡**。

如果你只记住每个例子的代码，换一个 kernel 就不会了；如果你记住“它在练哪个维度”，新问题就能映射到某个模式。

---

## 先建立直觉：一本书的三层结构

```
┌──────────────────────────────────────────────────────────────┐
│  应用层：深度学习、MRI、静电势、图、稀疏矩阵                  │
│  问题：真实 workload 长什么样？模式怎么组合？                 │
├──────────────────────────────────────────────────────────────┤
│  模式层：卷积 stencil histogram reduction scan merge sort     │
│  问题：这一类计算怎么映射到 GPU？work/step 复杂度多少？       │
├──────────────────────────────────────────────────────────────┤
│  模型层：执行模型（thread/warp/SM/memory）                    │
│          性能模型（roofline/occupancy/arithmetic intensity）  │
│  问题：硬件怎么执行？瓶颈在哪？为什么快/慢？                  │
└──────────────────────────────────────────────────────────────┘
```

**读这本书的正确顺序不是从下往上，也不是从上往下，而是“模型层 ↔ 模式层”来回走**：

1. 先用 Part I 建立模型层的最小可用版本（知道 warp、SM、shared memory、occupancy 是什么）。
2. 每读一个模式，回到模型层问：这个模式压的是哪个硬件资源？
3. 读完 Part II，再回头看模型层，你会发现每个模式都在补模型的一个盲点。

---

## 原书 23 章地图

PMPP 第 4 版（2022）的目录如下。右列是本课对应的章节，方便你交叉查阅。

| 原书 | 标题 | 本课 |
|---|---|---|
| 1 | Introduction | Ch 2 |
| **Part I Fundamental Concepts** | | |
| 2 | Heterogeneous data parallel computing | Ch 3 |
| 3 | Multidimensional grids and data | Ch 4 |
| 4 | Compute architecture and scheduling | Ch 5 |
| 5 | Memory architecture and data locality | Ch 6 |
| 6 | Performance considerations | Ch 7 |
| **Part II Parallel Patterns** | | |
| 7 | Convolution: An introduction to constant memory and caching | Ch 9 |
| 8 | Stencil | Ch 10 |
| 9 | Parallel histogram | Ch 11 |
| 10 | Reduction and minimizing divergence | Ch 12 |
| 11 | Prefix sum (scan) | Ch 13 |
| 12 | Merge: An introduction to dynamic input data identification | Ch 14 |
| **Part III Advanced Patterns and Applications** | | |
| 13 | Sorting | Ch 15 |
| 14 | Sparse matrix computation | Ch 17 |
| 15 | Graph traversal | Ch 18 |
| 16 | Deep learning | Ch 19 |
| 17 | Iterative magnetic resonance imaging reconstruction | Ch 20 |
| 18 | Electrostatic potential map | Ch 20 |
| 19 | Parallel programming and computational thinking | Ch 21 |
| **Part IV Advanced Practices** | | |
| 20 | Programming a heterogeneous computing cluster | Ch 23 |
| 21 | CUDA dynamic parallelism | Ch 24 |
| 22 | Advanced practices and future evolution | Ch 25 |
| 23 | Conclusion and outlook | Ch 26 |
| Appendix A | Numerical considerations | Ch 8 |

本课多出来的章节：

- **Ch 0–1**：测量规范与读法（原书没有，但决定你能否复现书里的数字）。
- **Ch 16**：模式总结（把 Part II 的七个模式放在一张表里，讲组合与选择）。
- **Ch 22**：Tensor Core、混合精度、FlashAttention（原书第 4 版写于 Ampere 早期，这几项需要补现代内容）。
- **Ch 27–28**：PTX/SASS、Triton/MLIR、性能工程与面试表达（把书接到编译器岗）。

---

## 三条主线

### 主线一：执行模型——硬件到底怎么跑你的 thread

核心问题：一个 `<<<grid, block>>>` 在硬件上发生了什么？

```
kernel launch
   │
   ▼
grid ──► 拆成 block ──► 分配到 SM（一个 block 只在一个 SM 上）
                          │
                          ▼
                     block 拆成 warp（32 thread）
                          │
                          ▼
                     warp 在 SM 的调度器上发射指令
                          │
              ┌───────────┼───────────┐
              ▼           ▼           ▼
           register    shared      global/L2
```

必须能回答：

- 为什么 block 之间不能假设执行顺序？
- 为什么同一个 warp 的线程走不同分支会串行？
- 为什么 shared memory 是“程序员管理的 cache”？
- occupancy 由哪些资源共同限制？

对应章节：Ch 3（编程模型）、Ch 5（SM/warp/occupancy）、Ch 6（内存层次）、Ch 8（数值与原子顺序）。

### 主线二：性能模型——快慢的定量解释

核心问题：这个 kernel 离硬件上限多远？瓶颈是什么？

两个工具：

1. **Roofline**：`可达性能 = min(峰值算力, 峰值带宽 × 算术强度)`。算术强度 = FLOP / byte。
2. **Occupancy + 延迟隐藏**：常驻 warp 数是否足够覆盖访存延迟；不够时是寄存器、shared 还是 block 数限制的。

本机 GTX 1050 的 ridge point 是 `1.86 TFLOP/s ÷ 112.1 GB/s ≈ 16.6 FLOP/byte`：

| kernel | 算术强度（粗略） | 受限类型 | 优化方向 |
|---|---|---|---|
| vector add | ~0.17 FLOP/byte | 带宽 | 合并访问、向量化、减少流量 |
| transpose | 0（纯搬运） | 带宽 | shared tiling、padding |
| reduction | ~0.03 FLOP/byte | 带宽/延迟 | warp shuffle、减少同步 |
| GEMM（tiled） | 随 tile 增大而升高 | 计算/带宽 | 提高复用、寄存器分块、Tensor Core |

对应章节：Ch 7（roofline、coalescing、bank conflict、ILP）、Ch 28（性能工程方法论）。

### 主线三：并行模式——把问题映射到 GPU

核心问题：这一类计算的结构是什么？work（总操作数）和 step（并行深度）是多少？

本课把书中的模式整理成 12 个，后面每个模式都会用同一张表分析：

| # | 模式 | 典型例子 | 核心难点 | 书 |
|---|---|---|---|---|
| 1 | map | vector add、SAXPY | 合并访问、grid-stride | Ch 2 |
| 2 | transpose | 矩阵转置、layout 变换 | bank conflict、合并写 | Ch 5 |
| 3 | convolution | 图像卷积、CNN | 数据复用、边界、constant memory | Ch 7 |
| 4 | stencil | 热传导、Jacobi、静电势 | halo、tiling、寄存器复用 | Ch 8 |
| 5 | histogram | 图像直方图、分箱 | 原子争用、privatization | Ch 9 |
| 6 | reduction | sum/max、softmax 的分母 | 树形、divergence、warp shuffle | Ch 10 |
| 7 | scan | prefix sum、流压缩 | work efficiency、多 block | Ch 11 |
| 8 | merge | 归并、merge path | 动态输入划分、co-rank | Ch 12 |
| 9 | sort | radix/bitonic/merge sort | 稳定性、局部性、pass 数 | Ch 13 |
| 10 | sparse | SpMV、稀疏图 | 不规则访存、负载均衡 | Ch 14 |
| 11 | graph | BFS、最短路 | frontier、动态结构、方向优化 | Ch 15 |
| 12 | GEMM/attention | 深度学习、Transformer | 分块层次、Tensor Core、IO-aware | Ch 16 + 补充 |

**work/step 复杂度**是贯穿 Part II 的分析语言：

- **work**：所有线程做的总操作数。work-efficient 的算法不会因为并行而做更多事。
- **step**：最长依赖链的步数（并行深度）。step 越小，越能利用并行度。

例如 naive scan 是 `O(n log n)` work、`O(log n)` step；Blelloch scan 是 `O(n)` work、`O(log n)` step。后者“更省”，但常数更大、同步更多，在小 n 上可能更慢。Ch 13 会把这条取舍讲透。

### 暗线：数值与正确性

PMPP 把数值考虑放在附录 A，但它是贯穿全书的暗线：

- reduction 的累加顺序会改变结果（浮点不满足结合律）。
- histogram 的原子加会让输出顺序不确定。
- scan 的并行版本可能引入不同的舍入误差。
- 深度学习的低精度训练会放大误差。

对应章节：Ch 8（数值）、Ch 12（reduction 误差实测）、Ch 22（混合精度）。

---

## 本课怎么读：四周与八周两种节奏

### 四周冲刺（每天 2–3 小时）

| 周 | 内容 | 产出 |
|---|---|---|
| 1 | Ch 0–8 + 练习 A | 能独立写 vector add / transpose / tiled matmul，能算 occupancy 与 roofline |
| 2 | Ch 9–16 + 练习 B | 能实现 convolution/stencil/histogram/reduction/scan，能解释 work/step |
| 3 | Ch 17–22 + 练习 C | 能实现 SpMV/BFS，能讲清 Tensor Core 与 FlashAttention 的动机 |
| 4 | Ch 23–28 + 练习 D + Final | 能写 streams/CDP 实验，能读 PTX/SASS，能完成一份 profiling 报告 |

### 八周稳读（每天 1–1.5 小时）

- 第 1–2 周：Ch 0–8，每章至少跑两个实验（正常 + 故意改坏）。
- 第 3–4 周：Ch 9–13，把 reduction 和 scan 各写三版，记录每版的瓶颈。
- 第 5 周：Ch 14–16，做一张 12 模式对照表，自己填 work/step。
- 第 6 周：Ch 17–22，选一个应用（SpMV 或 BFS）做深。
- 第 7 周：Ch 23–26，streams + CDP + 现代特性（guided 部分读 PTX）。
- 第 8 周：Ch 27–28 + Final，把五级 matmul 叙事讲一遍并录音。

---

## 每个 Part 的产出（可验收）

读完一个 Part，不要用“看完了”当完成标准。用下面的产出验收：

| Part | 读完能做到 | 验收方式 |
|---|---|---|
| Part 0（Ch 0–1） | 在陌生 GPU 上重建测量环境；说清全书结构 | 跑通 device query、timer、sanitizer；画出 23 章地图 |
| Part I（Ch 2–8） | 写 vector add / transpose / tiled matmul；算 occupancy 与 roofline；解释数值误差 | 练习 A 全过；能给任意 kernel 标出 roofline 位置 |
| Part II（Ch 9–16） | 实现 conv/stencil/histogram/reduction/scan/merge/sort；说清 work/step | 练习 B 全过；能对陌生 kernel 判断模式与瓶颈 |
| Part III（Ch 17–22） | 实现 SpMV/BFS；讲清 DL kernel 与 Tensor Core 的动机 | 练习 C 全过；能画出一个 attention kernel 的 IO 账 |
| Part IV（Ch 23–28） | 写 streams/CDP 实验；读 PTX/SASS；完成 profiling 报告与面试叙事 | 练习 D + Final；能讲 30 分钟五级 matmul |

这张表还有另一个用途：面试前自我评估。哪一格做不到，就回到对应章节，不要从头再读一遍。

## 怎么记笔记：三列法

PMPP 的内容密度高，线性抄书没有用。建议每章只记三列：

| 概念 | 证据（本机数字/代码位置） | 反例/边界 |
|---|---|---|
| tiling 提高数据复用 | matmul 113.2 → 605.4 → 970.0 GFLOP/s（TILE 32/64，本机） | tile 太大导致 shared/occupancy 下降 |
| coalescing 决定有用带宽 | stride=1 80.9 GB/s；stride=8 12.7 GB/s | 数据在 L2 时数字会超过 DRAM 峰值 |
| warp shuffle 省 shared 与同步 | reduction 34.8 → 102.3 GB/s | 非 2 的幂/跨 warp 仍需 shared 或 atomics |

三列分别对应：**你理解了什么**、**你凭什么相信**、**它什么时候不成立**。面试官追问时，第二列和第三列比第一列更能区分“背过”和“真懂”。

## 与原书不同的三个决定

1. **先测量，后读书**：原书第 2 章就给代码，本课 Ch 0 先造尺子。原因是：没有测量规范，你无法判断书里的数字在你的机器上是否成立。
2. **模式章节增加“本机实测”与“失败例”**：原书的例子偏教学，本课每章至少一个故意改坏的版本（strided、无 padding、无 privatization），让差异可见。
3. **补现代内容与编译器接口**：原书 2022 年出版，Tensor Core、FlashAttention、Triton、Blackwell 都没有展开。本课 Ch 22、Ch 27 补上，并明确标 guided，不假装在 sm_61 上跑过。

---

## 怎么配合 repo 里的其他课

| 你在读 | 想更深 | 去哪里 |
|---|---|---|
| Ch 5–7 的硬件细节 | SM 微架构、PTX/SASS、occupancy 实验 | [gpu_cuda](../gpu_cuda/README.md) Part 2、Part 4、Part 5 |
| Ch 12–13 的 reduction/scan | 七版 reduction、CUB 实现 | gpu_cuda 练习 D、[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) |
| Ch 22 的 Tensor Core | WMMA/MMA、`ldmatrix`、混合精度 | gpu_cuda Ch 30、[nvptx_backend](../../compilers/nvptx_backend/README.md) |
| Ch 27 的 PTX/SASS | LLVM NVPTX 后端、ptxas 边界 | [nvptx_backend](../../compilers/nvptx_backend/README.md) |
| Ch 27 的 Triton/MLIR | TTIR→TTGIR→LLVM→PTX、GPU 方言 | [triton_source_deep_dive](../../compilers/triton_source_deep_dive/README.md)、[mlir_dialect_anatomy](../../compilers/mlir_dialect_anatomy/README.md) |

---

## 踩雷集锦

1. **把 PMPP 当 API 书读**：书里的代码是教学载体，不是生产模板。真正要带走的是“为什么这样映射”和“怎么判断瓶颈”。
2. **跳过 Part I 直接看模式**：不知道 warp 和 shared memory，模式章会变成抄代码。
3. **只读不跑**：书里的加速比有硬件前提。本机 GTX 1050 的 5 个 SM 会让 occupancy 和 tiling 的收益与 T4/A100 不同。
4. **把 12 个模式当互斥分类**：真实 kernel 常常是组合（FlashAttention = GEMM + reduction + softmax；SpMV = sparse + reduction）。模式是分析工具，不是目录。
5. **忽略数值章节**：并行 reduction 的结果和串行不同是正常的；不理解浮点结合律，会把正常误差当 bug。

---

## 动手练习

1. 用一张纸画出原书 Part I–IV 的结构，并在每个 Part 旁边写出“它回答什么问题”。
2. 从本课的 12 模式表里选三个，各找一个你熟悉的真实 kernel（例如 PyTorch 的 softmax、cuBLAS 的 GEMM、TensorFlow 的 embedding），判断它们属于哪个模式、work/step 大概多少。
3. 打开 `/data/nvgpu/README.md`，把 9 个实验对应到本课的章节，看看哪些章你能直接跑。
4. 给自己定一个节奏（四周或八周），写进笔记；每完成一章，在该章的自检框里打勾。

---

## 本章重点整理

- PMPP 的结构是“执行模型 → 性能模型 → 模式库 → 应用”，不是七个孤立例子。
- 三条主线：执行模型（硬件怎么跑）、性能模型（快慢怎么算）、并行模式（问题怎么映射）；暗线是数值与正确性。
- 12 个模式是分析工具，真实 kernel 往往是组合。
- 本课先测量、再读书，每章以本机实测为证据，现代特性明确标 guided。
- 读书的产出不是“看过”，而是能对一个新 kernel 说出：它属于哪个模式、work/step 多少、瓶颈在哪、下一步优化什么。

## 自我检核

- [ ] 不看目录，能说出 PMPP 四个 Part 各自的主题，以及 Part II 的七个模式。
- [ ] 能用自己的话解释 work 与 step 的区别，并给一个例子。
- [ ] 拿到一个陌生 kernel，能判断它最接近 12 模式中的哪一个，并说出该模式的核心难点。
- [ ] 能解释为什么本课要先造测量尺子，再读原书第 2 章。
- [ ] 能说出至少三个原书没有展开、本课补上的现代主题。

## 延伸阅读

- **PMPP 4th ed., Chapter 1 “Introduction”**
  - 读什么：1.1–1.4 节，特别是“为什么需要并行”和“GPU 作为并行计算机”的部分。
  - 学到什么：作者自己的课程动机与结构说明；本课 Ch 2 会在此基础上补量化分析。
  - 前提：无。
- **PMPP 4th ed., Chapter 19 “Parallel Programming and Computational Thinking”**
  - 读什么：整章，尤其是把问题分解为模式、选择映射的讨论。
  - 学到什么：本课 Ch 21 的蓝本；读 Part II 之前先看一遍，带着“模式选择”的问题读。
  - 前提：读完 Part I 或本课 Ch 2–8。
- **PMPP 4th ed., Appendix A “Numerical Considerations”**
  - 读什么：浮点表示、舍入、并行归约的误差分析。
  - 学到什么：本课 Ch 8 的蓝本；理解为什么并行结果与串行不同。
  - 前提：知道 IEEE 754 的基本概念（本课 Ch 8 会补）。
- **《Programming Massively Parallel Processors》配套课程页（UIUC / PMPP）**
  - 读什么：作者维护的讲义与习题；和原书章节一一对应。
  - 学到什么：更多课堂实验与讨论题；适合作为本课练习的补充。
  - 前提：能访问课程页；以原书章节为准。

> 下一章从“为什么需要并行”开始：频率墙、功耗墙、内存墙，以及 Amdahl 与 Gustafson 两条定律。先建立“并行不是免费的”这个前提，再进 CUDA。

→ [Ch 2 并行计算为什么存在：频率墙、功耗墙与内存墙](./02-why-parallel.md)
