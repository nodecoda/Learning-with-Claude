# Ch 26 — 结论与展望：什么会 scale，什么不会

> **目标**：把整门课收束成一组可迁移的判断：哪些并行模式会随硬件继续变快，哪些会被内存墙/控制流/规模限制；Pascal 到 Blackwell 的演进改变了什么、没改变什么；以及从 PMPP 出发的几条职业/研究路径。学完你能对一个新技术（新架构、新 DSL、新 kernel 库）快速判断：它解决了旧问题，还是只是换了个包装。

> **环境**：本章是总结与展望，不需要新实验；引用的数字来自前面章节的本机实测（GTX 1050 / sm_61）。

---

## 为什么需要这个？

教材的最后一章通常最容易写成口号。但 PMPP 的结论章（原书第 23 章）其实在回答一个很具体的问题：**你学到的这些模式，五年后还有效吗？**

GPU 架构每两三年换一代：Pascal（2016）→ Volta（2017，Tensor Core）→ Turing（2018）→ Ampere（2020，`cp.async`、TF32）→ Hopper（2022，TMA、cluster、FP8）→ Blackwell（2024，新的 tensor core 与互连）。每一代都有新指令、新存储层次、新编程模型。如果 PMPP 的知识只在 Pascal 上有效，那它就不值得读。

事实是：**变的是实现手段，不变的是瓶颈结构**。这一章把“不变的部分”提炼出来，并说明“变的部分”该怎么跟。

---

## 先建立直觉：三层不变性

```
┌─────────────────────────────────────────────────────────────┐
│ 第三层：应用与模式（卷积、GEMM、reduction、scan、图…）        │
│ 变化：慢（十年尺度）；新应用会出现，但模式库很稳定           │
├─────────────────────────────────────────────────────────────┤
│ 第二层：性能模型（roofline、occupancy、work/step、复用）      │
│ 变化：很慢；参数变了，公式不变                               │
├─────────────────────────────────────────────────────────────┤
│ 第一层：执行模型（thread/warp/SM/内存层次）                   │
│ 变化：中等；warp 仍是 32，SM 仍是调度单位，层次仍在           │
└─────────────────────────────────────────────────────────────┘
```

越靠下越稳定，越靠上越容易变。学习策略应该是：**把底层模型学死，把上层模式学活，把实现手段当可替换的插件**。

---

## 什么会继续 scale

### 1. 数据并行 + 规则访存

只要应用有大量独立元素（图像、矩阵、batch、网格），GPU 的吞吐优势就成立。PMPP 的 map/convolution/stencil/GEMM 模式不会过时，因为它们的并行度随问题规模增长。

本机实测的 vector add 从 92.5 到 97.0 GB/s、tiled matmul 从 113.2 到 605.4（TILE=32）、970.0（TILE=64）GFLOP/s，说明即使是 2016 年的 Pascal，规则数据并行也能接近硬件上限。新架构只是把上限抬高。

### 2. 数据复用（tiling / 寄存器分块）

内存墙没有消失，反而更严重：算力增长快于带宽。只要“每字节能做更多 FLOP”有利，tiling、register blocking、shared memory 复用就继续有效。Ampere 的 `cp.async`、Hopper 的 TMA 只是把“搬数据”做得更异步、更省寄存器，复用逻辑不变。

### 3. 层次化并行（block/warp/thread）

CUDA 的 grid/block/thread 三层映射仍然是主流（HIP、SYCL、OpenCL、Triton 的 program/block 概念都类似）。即使编程语言变了，**你必须决定“谁和谁共享数据、谁和谁同步”**，这个决策不会消失。

### 4. 专用化（Tensor Core、TMA、cluster）

新架构把越来越多的功能做成专用单元：矩阵乘、异步拷贝、跨 SM 共享、低精度。它们提高峰值，但也要求你把问题映射到这些单元的“形状”（tile 大小、数据类型、layout）。PMPP 的模式分析仍然是选择 tile 的基础。

---

## 什么不会自动变快

### 1. 串行依赖与不规则控制流

Amdahl 定律没有过期。递归、指针追逐、稀疏且不规则的图、复杂分支，仍然难以喂满 SIMT。GPU 可以用 frontier、方向优化、动态并行缓解，但不能把“本质串行”变成“免费并行”。

### 2. 小规模问题

launch 开销、PCIe 传输、kernel 启动的固定成本不会随架构消失。本机 N=1024 的 vector add 只有 8.0 GB/s，N=65536 时因数据进 L2 跳到 172.5 GB/s，N=64M 才稳定在 95.9 GB/s。小问题更适合 CPU 或融合进大 kernel。

### 3. 带宽受限且无法复用的问题

如果算术强度低于 ridge point，又没有复用空间，换架构只能提高带宽上限，不能改变“搬数据”的本质。此时优化方向是减少字节（量化、融合、压缩），不是换 GPU。

### 4. 数值精度与确定性

浮点结合律、原子顺序、低精度舍入不会因为硬件变快而消失。混合精度训练/推理需要误差分析；确定性并行需要额外设计。这些问题在 AI 时代只会更重要。

---

## 架构演进：变了什么，没变什么

| 代际 | 新能力 | 对 PMPP 模式的影响 | 没变的部分 |
|---|---|---|---|
| Pascal（本机） | 统一内存、`__half`、基础原子 | 基础 tiling/reduction/scan 都可跑 | warp=32、SM 调度、内存层次 |
| Volta | Tensor Core、独立线程调度 | GEMM 可以用 `mma`；divergence 更细 | 数据复用仍是核心 |
| Turing | INT8/INT4 Tensor Core、更快的 shared | 低精度推理 | roofline 仍适用 |
| Ampere | `cp.async`、TF32/BF16、稀疏 Tensor Core | 异步流水线、混合精度 | tiling/occupancy 仍要手算 |
| Hopper | TMA、thread block cluster、FP8、分布式 shared | 更大 tile、跨 SM 复用 | 模式选择不变 |
| Blackwell | 新一代 Tensor Core、互连与 FP4 | 更大规模、更低精度 | 带宽/延迟/复用仍是约束 |

**读这张表的方法**：不要记“哪代有什么”，而要问“这个新能力放松了哪个约束”。`cp.async` 放松了“搬数据必须占寄存器”的约束；TMA 放松了“地址计算占线程”的约束；cluster 放松了“shared memory 只在 block 内”的约束。约束一放松，tile 大小和流水线就要重算，但 PMPP 的分析框架不变。

---

## 编程模型的演进：从 CUDA 到 DSL

```
手写 CUDA（PMPP 的主线）
   │  控制力最强，开发最慢
   ▼
库 / 模板（cuBLAS、CUB、CUTLASS）
   │  标准模式直接用，特殊模式要改
   ▼
Tile DSL（Triton、TileLang、Gluon）
   │  tile 级抽象，layout 由编译器选
   ▼
图编译器（TVM、XLA、Inductor）
   │  从计算图生成 kernel
   ▼
MLIR 方言 / 自定义 lowering
   │  给编译器/硬件团队用
```

这不是“后者取代前者”，而是**不同抽象层的分工**：

- 标准 GEMM/softmax/reduction：先用库，别手写。
- 新的 fused pattern、需要控制寄存器/流水线：手写 CUDA 或 Triton。
- 要给很多人用、要跨后端：MLIR/DSL。
- 面试里问“为什么 Triton 生成的 kernel 比你的慢/快”，答案通常在 layout、tile 大小、流水线和后端 ptxas 版本，而不是“DSL 不好”。

Ch 27 已经展示：Triton 的 `tt.reduce` 最终仍是 `shfl.sync` + `bar.sync`；MLIR 的 `gpu.thread_id` 与 CUDA 索引一一对应。**抽象层变了，执行模型没变**。

---

## 从 PMPP 出发的四条路

### 1. Kernel / 算子工程

把模式做到极致：GEMM、attention、conv、MoE、量化。需要 PMPP 的模式分析 + profiling + SASS 阅读。面试常问“你的 kernel 到 cuBLAS 的百分之多少，差在哪”。

### 2. GPU 编译器 / 后端

把 tile/layout/pipeline 变成 IR 变换与 cost model。需要 Ch 27 的三层表示 + MLIR/LLVM + 自动调优。面试常问“tiling 合法性”“为什么这个 pass 没生效”。

### 3. 性能架构 / 硬件软件协同设计

在芯片设计阶段回答“这个 workload 需要多少带宽、多少 shared、什么精度”。需要 roofline、workload 表征、模拟器。PMPP 的性能模型是共同语言。

### 4. ML 系统 / 推理优化

把模型、框架、kernel、硬件串起来：fusion、量化、KV cache、并行策略。需要 PMPP 的模式 + 分布式 + 框架知识。Ch 23 的 streams/集群是起点。

四条路都要求同一件事：**能对一个性能数字做归因**。这也是 Ch 28 的主题。

---

## 对比与取舍：三种学习策略

| 策略 | 做法 | 优点 | 风险 |
|---|---|---|---|
| 追新 | 每代新架构都学一遍 | 知道最新特性 | 知识半衰期短，容易只会 API |
| 只学底层 | 只读 PMPP/体系结构 | 稳定 | 不知道现代工具，落地慢 |
| 底层 + 模式 + 工具 | 模型层学死，模式层学活，工具层跟新 | 迁移性最好 | 需要持续投入 |

本课选择第三种。你现在的状态应该是：拿到一个新架构的 whitepaper，能在一小时内判断“它放松了哪个约束、我的哪个 kernel 会受益”；拿到一个新 DSL，能在一周内判断“它把哪些决策交给编译器、哪些还在我手里”。

---

## 回看整门课：五条最重要的结论

1. **先把瓶颈分类，再谈优化**。本机 ridge point 是 16.6 FLOP/byte；vector add 约 0.08，GEMM 随 tile 增大升到几十。带宽受限就减少字节，计算受限就提高 ILP/用 Tensor Core，延迟受限就加 occupancy 或 ILP。分类错了，优化越努力越偏。
2. **warp 内连续是第一优先级**。本机 stride=1 时有用带宽 80.9 GB/s，stride=8 时 12.7 GB/s，而 DRAM 实际流量几乎不变（约 101.6 GB/s）。你拿到的有用数据少了 6 倍，硬件并没有变慢。
3. **复用来自层次，不来自某个 API**。tiled matmul 从 113.2 到 605.4（TILE=32）、970.0（TILE=64）GFLOP/s，靠的是把全局访存降到 `O(N³/TILE)`；register blocking 进一步把复用做到寄存器。`__shared__` 只是手段，不是目的。
4. **occupancy 够用就好，ILP 可以补**。本机 50% occupancy 与 100% 的 FMA 吞吐相同（约 1.4 TFLOP/s），3.1% 才崩到 0.1。Volkov 的结论在 Pascal 上仍然成立：低 occupancy 但高 ILP 的 kernel 可以跑满计算单元。
5. **正确性与数值是性能的前提**。`compute-sanitizer` 抓不到的越界会让结果错得悄无声息；并行归约的累加顺序会改变结果；原子操作的顺序不确定。先锁正确性，再谈加速。

## 一页纸的 PMPP 速查表

| 问题 | 先看什么 | 关键公式/指标 | 本课章节 |
|---|---|---|---|
| 这个 kernel 快不快？ | roofline 位置 | `min(峰值算力, 带宽×算术强度)` | Ch 7、Ch 28 |
| 为什么带宽上不去？ | warp 内地址连续性 | 有用 GB/s vs DRAM GB/s | Ch 7 |
| 为什么 shared 版没更快？ | bank conflict / occupancy | 32 bank、padding、shared/block | Ch 6、Ch 7 |
| 为什么 block 调大更慢？ | 寄存器/occupancy | `regs×threads`、常驻 block 数 | Ch 5 |
| reduction 怎么选版本？ | work/step、同步次数 | 树形 vs shuffle、atomic 收尾 | Ch 12 |
| scan 怎么选？ | work efficiency | Hillis-Steele `O(n log n)` vs Blelloch `O(n)` | Ch 13 |
| 稀疏/图为什么利用率低？ | 负载均衡、不规则访存 | 行长分布、frontier 规模 | Ch 17、Ch 18 |
| 深度学习 kernel 怎么快？ | 复用 + 精度 + IO | tile、Tensor Core、FlashAttention | Ch 19、Ch 22 |
| 多流/多卡值不值？ | 传输/计算重叠比 | PCIe 带宽、stream 依赖 | Ch 23 |
| 编译器帮我做了什么？ | PTX/SASS | `LDG`/`STS`/`BAR`/`FFMA` | Ch 27 |

## PMPP 的局限（诚实边界）

PMPP 不是万能手册，读完之后你仍会碰到它没覆盖的部分：

- **架构代际**：第 4 版写于 Ampere 早期，Hopper 的 TMA/cluster、Blackwell 的 FP4/新互连只能靠后续资料补（Ch 25、Ch 22 已给入口）。
- **厂商绑定**：例子以 CUDA/NVIDIA 为主；AMD ROCm、Intel oneAPI、国产 GPU 的映射需要另学（Ch 23 有对照表）。
- **分布式训练**：书中的 cluster 章是入门，不覆盖数据/张量/流水并行的完整工程。
- **编译器实现**：书讲“硬件怎么执行”，不讲 LLVM/MLIR pass 怎么写（Ch 27 只给接口）。
- **性能数字**：所有绝对数字都有硬件前提；本课用 GTX 1050 实测，你的机器会不同。

知道边界，才不会把一本书当全部。

## 30 天复盘计划

如果你已经读完一遍，想巩固成面试可用的知识，按这个节奏复盘：

| 周 | 任务 | 产出 |
|---|---|---|
| 第 1 周 | 重跑 Ch 0–8 的实验，每天一个 | 一张本机硬件/带宽/roofline 速查表 |
| 第 2 周 | 手写 reduction、scan、histogram 各两版 | 每版的 work/step 与瓶颈归因 |
| 第 3 周 | 五级 matmul 叙事 + SASS 对照 | 10 分钟讲稿 + 每级的 SASS 证据 |
| 第 4 周 | 模拟面试：20 个追问 + 一个系统设计 | 录音回放，标出答不上的点 |

复盘的目标不是“再读一遍”，而是**把每个结论压缩成一句能归因的话**。例如：

> “tiled matmul 快 5 倍，因为把每个输出元素的全局读从 2N 次降到 2N/TILE 次；shared memory 只是实现复用的载体。tile 继续增大受 shared/occupancy 限制。”

能说出这句话，比背十页笔记有用。

## 踩雷集锦

1. **“新架构会让我的 kernel 自动变快”**：只有当你把新能力用上（Tensor Core、`cp.async`、TMA），或者瓶颈正好被新硬件放松，才会变快。否则同一份代码可能因为频率/occupancy 变化而更慢。
2. **“PMPP 过时了”**：书中的模式与性能模型仍然有效；过时的是具体指令和架构参数。把 Ch 5–7 的模型学死，比追每一代新特性更保值。
3. **“DSL 会取代手写 CUDA”**：DSL 提高开发效率，但极致性能、新硬件特性、非标准 pattern 仍要手写。两者是分工，不是替代。
4. **“算力涨了，带宽问题就解决了”**：算力/带宽比在扩大，带宽问题相对更严重。roofline 的 ridge point 在右移，更多 kernel 变成带宽受限。
5. **“低精度只是省内存”**：它改变数值行为、累加策略、溢出风险；不做误差分析会把模型训崩。
6. **“规模越大越好”**：小问题有固定开销，大规模有通信/同步/负载均衡成本；存在一个甜点区，要用测量找。
7. **“读完就等于会了”**：PMPP 的结论只有在你亲手复现、故意改坏、能归因之后才属于你。读完一遍只是拿到了地图，走过一遍才是自己的路。

---

## 进阶：给五年后的自己留一张检查表

遇到一个新架构/新工具，按顺序问：

1. **执行模型变了吗**：warp 大小、调度单位、内存层次、同步原语？
2. **哪个约束被放松了**：寄存器、shared、带宽、延迟、精度、跨 SM 通信？
3. **我的 kernel 瓶颈在哪**：roofline 位置、occupancy、访存模式、ILP？
4. **新能力怎么用**：需要什么 tile/layout/数据类型/流水线？
5. **收益怎么验证**：A/B、profiling、SASS、误差分析？
6. **代价是什么**：可移植性、开发时间、数值风险、调试难度？

这六个问题就是 PMPP 的“迁移接口”。答得出来，你就不需要每代重学一遍。

---

本章的立场很明确：**底层模型值得学死，上层工具值得学活**。不要做“只会某一代 CUDA API”的工程师，也不要做“只会讲 roofline 公式”的评论家；要能做实验、能读 SASS、能把数字归因。

## 动手练习

1. 用一张纸画出 Pascal → Ampere → Hopper 的三代对比，每代只写“放松了哪个约束”和“哪个 PMPP 模式受益”。
2. 选一个你熟悉的 kernel（GEMM、softmax、conv），判断它在 Blackwell 上最可能受益的新能力，并说明为什么。
3. 读一篇新架构的 whitepaper（例如 Hopper 的 TMA/cluster 部分），用本章的六个问题做一页笔记。
4. 给你自己定一个“五年检查表”：哪些知识要学到不依赖具体架构，哪些工具要每年更新。
5. 回看 Ch 1 的 12 模式表，标出你认为未来五年最重要的三个模式，并说明理由。

---

## 结语

PMPP 的最后一页不是终点，而是一个判断力的起点：你不再问“这个 GPU 有多少核”，而是问“这个 kernel 的算术强度多少、瓶颈在哪、这代硬件放松了哪个约束”。硬件会继续变，工具会继续换，但这套问题会陪你很久。

如果只能带走一句话：**先测量，再建模，再做一次只改一个变量的实验**。这门课的每一章，都是这句话的一次练习。

## 本章重点整理

- 三层不变性：应用/模式变得慢，性能模型变得很慢，执行模型变得中等。
- 会继续 scale：规则数据并行、数据复用、层次化并行、专用化单元。
- 不会自动变快：串行依赖、不规则控制流、小规模问题、无法复用的带宽受限、数值/确定性问题。
- 架构演进的关键不是“新指令”，而是“放松了哪个约束”；约束变了，tile/流水线要重算，模型不变。
- 编程模型分层：库 → Tile DSL → 图编译器 → MLIR，各有分工，不是替代。
- 从 PMPP 出发有四条路，但共同能力是“对性能数字做归因”。
- 读完之后最重要的动作是复盘：把每个结论压缩成一句带证据、带边界的话。

## 自我检核

- [ ] 能用自己的话解释“三层不变性”，并各举一个例子。
- [ ] 能说出至少三个“不会自动变快”的场景，以及对应的优化方向。
- [ ] 能对 Pascal/Ampere/Hopper 各说出一个“放松的约束”和一个受益的模式。
- [ ] 能解释为什么 DSL 不会取代手写 CUDA，以及各自适合什么。
- [ ] 拿到一个新架构 whitepaper，能用六个问题在一小时内做出判断。
- [ ] 能说出你未来五年要主攻的一条路，以及还缺的三块知识。

## 延伸阅读

- **PMPP 4th ed., Chapter 23 “Conclusion and Outlook”**
  - 读什么：整章，尤其是作者对“计算思维”和“领域专家”的讨论。
  - 学到什么：本章的书本视角；作者对未来演进的判断。
  - 前提：读完 Part I–IV。
- **[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)** — NVIDIA Technical Blog
  - 读什么：TMA、thread block cluster、分布式 shared memory、FP8 的段落。
  - 学到什么：Ch 25 的现代特性在真实架构上的形态；用本章“放松了哪个约束”的框架读。
  - 前提：知道 shared memory、warp、Tensor Core 的基本概念。
- **[NVIDIA Blackwell Architecture](https://resources.nvidia.com/en-us-blackwell-architecture)** — NVIDIA
  - 读什么：新一代 Tensor Core、FP4、互连与能效的概览。
  - 学到什么：2024 年之后的演进方向；判断哪些 PMPP 模式继续受益。
  - 前提：读完本章与 Ch 22。
- **[MLIR: A Compiler Infrastructure for the End of Moore's Law](https://arxiv.org/abs/2002.11054)** — Lattner et al., 2020
  - 读什么：第 1–3 节（为什么需要多级 IR、方言分层）。
  - 学到什么：Ch 27 的 MLIR 视角；理解“抽象层分工”的编译器背景。
  - 前提：知道编译器 IR 的基本概念。
- **[Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillem.pdf)** — Tillet et al., MAPL 2019
  - 读什么：第 5–6 节的评估与限制。
  - 学到什么：Tile DSL 的能力边界；为什么它不能覆盖所有 kernel。
  - 前提：读过 Ch 27。

> 下一章把 PMPP 的执行模型接到编译器视角：一行 CUDA 如何变成 PTX/SASS，Triton 与 MLIR 怎样表达 tiling，以及 GPU 编译器岗会追问什么。

→ [Ch 27 从 PMPP 到编译器：PTX/SASS、Triton 与 MLIR 视角](./27-pmpp-to-compiler.md)
