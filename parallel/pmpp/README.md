# PMPP 精读：从数据并行到 GPU 性能工程

> 给有 C/C++ 与计算机架构基础、想把 *Programming Massively Parallel Processors*（4th ed.）真正读透，并能在面试与工程里讲清楚“为什么快”的人。

这门课不逐字翻译 PMPP。它按原书 23 章的主线重新组织成 29 章教学线：Part I 建立执行模型与性能模型，Part II 用 7 个并行模式把“怎么把问题映射到 GPU”练成肌肉记忆，Part III 走到稀疏、图、深度学习与科学计算，Part IV 补齐 streams、动态并行、现代架构与编译器视角。每章都配一个能在本机 GTX 1050 上跑的实验，数字来自实测；无法在 sm_61 上运行的内容（Tensor Core、`cp.async`、TMA、cluster）明确标为 guided。

## 为什么学这个？

- **PMPP 是 GPU 平行的共同语言**：面试里问 tiling、occupancy、reduction、scan，考的不是 API，而是这本书建立的模型。把书读成“自己的话”，比再刷十个 demo 有用。
- **模式比技巧更长寿**：卷积、stencil、histogram、reduction、scan、merge、排序、稀疏、图遍历——这些模式换了三代硬件仍然成立。学会识别模式，才知道新 kernel 该套哪个骨架。
- **性能必须能归因**：本课每个结论都绑定实验：stride 让有用带宽从 80.9 掉到 12.7 GB/s；tiled matmul 从 113.2 到 605.4 GFLOP/s（TILE=32），再到 970.0（TILE=64）；warp shuffle reduction 从 34.8 到 102.3 GB/s。面试官追问“为什么”时，你拿得出数字与机制。
- **接上编译器岗**：最后一 Part 把 PMPP 的执行模型接到 PTX/SASS、Triton/MLIR、tiling 合法性与 cost model。只会写 kernel 是算子岗；能解释编译器怎么把你的意图变成指令，才是 GPU 编译器岗。

## 先修知识

- **C/C++**（能写指针、数组、结构体；C++ 到模板基础即可）
- **计算机架构**（cache、流水线、延迟/带宽、SIMD 的概念；没有也能读，Ch 2 会补）
- **线性代数**（矩阵乘法、卷积的定义；Ch 9 会重讲）
- 没有也没关系：CUDA 经验（从 Ch 0 开始）、GPU 硬件知识（Ch 5 从 SM 讲起）、深度学习（Ch 19 给足背景）

## 环境与验证说明

- **本机主环境**：Ubuntu 26.04、GTX 1050（GP107，Pascal，**sm_61**，5 SM / 640 FP32 lane / 2 GiB / 112.1 GB/s / 1.86 TFLOP/s FP32 / L2 1 MiB）、CUDA 12.4.131、`compute-sanitizer`、`cuda-gdb`。
- **实验基线**：`/data/nvgpu` 的 9 个实验与 `src/`、`Makefile`；本课的新实验放在 `/tmp/pmpp-lab/`，编译命令统一为 `nvcc -O3 -arch=sm_61 -lineinfo`。
- **诚实标注**：`ncu` 2024.1 不支持 Pascal，性能数字用 `cudaEvent` + 手算带宽/吞吐 + `-Xptxas -v` + `compute-sanitizer`；所有“Ampere/Hopper/Blackwell 才有”的特性标 **guided**，只做 PTX 静态检查或文档推演，不假装跑过。
- **数字会波动**：GPU 频率随温度/功耗变化，文中数字是某次实测；复现时看趋势与量级，不要死记绝对值。

## 课程地图

### Part 0 — 导读与测量（Ch 0–1）
- [Ch 0 环境搭建与测量规范：先把尺子校准](./00-environment-measurement.md)
- [Ch 1 PMPP 怎么读：23 章地图、三条主线与 12 个模式](./01-how-to-read-pmpp.md)

### Part I — 基础概念（原书 Ch 1–6 + 附录 A，Ch 2–8）
- [Ch 2 并行计算为什么存在：频率墙、功耗墙与内存墙](./02-why-parallel.md)
- [Ch 3 异构数据并行：第一个 kernel 与 grid-stride](./03-heterogeneous-data-parallel.md)
- [Ch 4 多维网格与数据：2D/3D 索引、边界与图像](./04-multidimensional-grids.md)
- [Ch 5 计算架构与调度：SM、warp、block 与 occupancy](./05-compute-architecture-scheduling.md)
- [Ch 6 内存架构与数据局部性：tiling 矩阵乘法](./06-memory-architecture-locality.md)
- [Ch 7 性能考量：coalescing、bank conflict、ILP 与 roofline](./07-performance-considerations.md)
- [Ch 8 数值考虑：IEEE 754、累加误差与原子顺序](./08-numerical-considerations.md)
- [练习 A：从 vector add 到 tiled matmul](./practice-a-fundamentals.md)

### Part II — 并行模式（原书 Ch 7–13，Ch 9–16）
- [Ch 9 卷积：constant memory、cache 与边界](./09-convolution.md)
- [Ch 10 Stencil：halo、数据复用与分块](./10-stencil.md)
- [Ch 11 并行直方图：原子操作、争用与 privatization](./11-parallel-histogram.md)
- [Ch 12 Reduction：树形归约、divergence 与 warp shuffle](./12-reduction.md)
- [Ch 13 Prefix Sum / Scan：work efficiency 与 Blelloch](./13-prefix-sum-scan.md)
- [Ch 14 Merge：动态输入识别与 merge path](./14-merge.md)
- [Ch 15 排序：radix、bitonic 与 merge sort 的取舍](./15-sorting.md)
- [Ch 16 模式总结：work/step 复杂度、组合与选择](./16-pattern-synthesis.md)
- [练习 B：reduction、scan、histogram 与 sort](./practice-b-patterns.md)

### Part III — 高级模式与应用（原书 Ch 14–19，Ch 17–22）
- [Ch 17 稀疏矩阵：CSR、SpMV 与负载均衡](./17-sparse-matrix.md)
- [Ch 18 图遍历：BFS、frontier 与动态数据结构](./18-graph-traversal.md)
- [Ch 19 深度学习：从神经元到卷积网络与 GEMM](./19-deep-learning.md)
- [Ch 20 科学计算案例：MRI 重建与静电势图](./20-scientific-case-studies.md)
- [Ch 21 计算思维：问题分解、模式选择与性能模型](./21-computational-thinking.md)
- [Ch 22 Tensor Core 与现代 GPU：MMA、混合精度与 FlashAttention](./22-tensor-cores-modern-gpu.md)
- [练习 C：卷积、SpMV 与 BFS](./practice-c-applications.md)

### Part IV — 高级实践与编译器视角（原书 Ch 20–23 + 现代补充，Ch 23–28）
- [Ch 23 CUDA Streams 与异构集群：重叠、pinned memory、多 GPU](./23-streams-clusters.md)
- [Ch 24 动态并行：device 端 launch 的收益与代价](./24-dynamic-parallelism.md)
- [Ch 25 高级实践与未来演进：`cp.async`、TMA、cluster、Blackwell](./25-advanced-practices-future.md)
- [Ch 26 结论与展望：什么会 scale，什么不会](./26-conclusion-outlook.md)
- [Ch 27 从 PMPP 到编译器：PTX/SASS、Triton/MLIR 与 tiling 合法性](./27-pmpp-to-compiler.md)
- [Ch 28 性能工程方法论与面试表达：五级 matmul 叙事](./28-performance-engineering-interview.md)
- [练习 D：streams、动态并行与 profiling 报告](./practice-d-advanced-practices.md)
- [Final Project：mini 深度学习 kernel 套件 + profiling 报告](./final-project-dl-kernel-suite.md)

## 学习方式建议

1. **先跑再读**：每章的第一个动作是把实验跑起来，拿到你这台机器的数字，再回来看解释。PMPP 的结论都有硬件前提，跑一遍才知道前提是什么。
2. **故意改坏**：把 coalesced 改成 strided、把 shared memory 拿掉、把 block 调小到 occupancy 崩掉。差异比正确版本更能建立直觉。
3. **用模式复述**：读完 Part II，拿一个陌生 kernel，先判断它属于哪个模式、work/step 复杂度是多少，再谈优化。
4. **每个数字都能归因**：说“快了 5 倍”不够，要能说清楚是减少了全局访存、消除了 bank conflict，还是提高了 ILP。Ch 28 会把这套叙事练成面试可用的版本。

## 与 repo 其他课的关系

- **[gpu_cuda](../gpu_cuda/README.md)**：从零到优化的实战大课，偏“怎么写、怎么调”；本课偏“原书精读 + 模式驱动 + 编译器接口”。两门课可并行读，重复处会明确指向 gpu_cuda 的深挖章。
- **[nvptx_backend](../../compilers/nvptx_backend/README.md)**：PTX 契约与 LLVM NVPTX 后端；本课 Ch 27 只讲“读 kernel 编译结果”所需的部分。
- **[triton_source_deep_dive](../../compilers/triton_source_deep_dive/README.md)**：TTIR→TTGIR→LLVM→PTX 全栈；本课 Ch 27 讲 PMPP 概念如何映射到这条链路。
- **[mlir_dialect_anatomy](../../compilers/mlir_dialect_anatomy/README.md)**：GPU 方言与 lowering；适合在 Ch 27 之后继续。

## 精选资料

### 必读

- **《Programming Massively Parallel Processors: A Hands-on Approach》4th ed.** — Wen-mei W. Hwu, David B. Kirk, Izzat El Hajj（Morgan Kaufmann, 2022）
  - 本课的骨架。Part I 对应 Ch 2–8，Part II 对应 Ch 9–16，Part III 对应 Ch 17–22，Part IV 对应 Ch 23–26；附录 A 对应 Ch 8。
- **[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)** — NVIDIA
  - 行为不符预期时的最终仲裁；重点看 Programming Model、Performance Guidelines、Compute Capabilities。
- **[CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)** — NVIDIA
  - Ch 7、Ch 28 的优化清单来源；memory optimization 与 execution configuration 两节反复查。

### 论文与工程报告

- **[Roofline: An Insightful Visual Performance Model](https://dl.acm.org/doi/10.1145/1498765.1498785)** — Williams, Waterman, Patterson, CACM 2009
  - Ch 7 的 roofline 原始论文；理解“带宽受限还是计算受限”的严格定义。
- **[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)** — Dao et al., NeurIPS 2022
  - Ch 22 的核心论文；把 attention 从 memory-bound 拉回来的 IO-aware 设计。
- **[Optimizing Parallel Reduction in CUDA](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)** — Mark Harris, NVIDIA
  - Ch 12 与练习 B 的蓝本；七版 reduction 的经典演进。
- **[Efficient Parallel Scan Algorithms for GPUs](https://research.nvidia.com/publication/efficient-parallel-scan-algorithms-gpus)** — Sengupta et al., NVIDIA
  - Ch 13 的延伸；work-efficient scan 与多 block 方案。

### 读完之后

- **《CUDA Programming: A Developer's Guide to Parallel Computing with GPUs》** — Shane Cook
  - 更工程化的 API 视角；适合把本课的模型落到项目。
- **[How to Write a Fast Matrix Multiply](https://siboehm.com/articles/22/CUDA-MMM)** — Simon Boehm
  - 用实测把 GEMM 从 naive 推到接近 cuBLAS；与 Ch 6、Ch 28 的五级叙事互相印证。
