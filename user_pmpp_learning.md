---
name: pmpp-course-scope
description: PMPP 4th ed. 精读课 — 29 章 + 4 练习 + mini DL kernel suite final；以 GTX 1050 sm_61 实测为基线，面向 GPU 性能工程与 GPGPU 编译器岗。
metadata:
  type: project
---

`parallel/pmpp/` 是一门以 *Programming Massively Parallel Processors*（4th ed., Hwu/Kirk/El Hajj, 2022）为骨架的精读课：不求逐字翻译，而求把原书的执行模型、性能模型与并行模式读成自己的语言，并能在面试与工程里归因每一个性能数字。

**Why:** 使用者在 `/data/nvgpu` 已有一套 GTX 1050（sm_61）可复现实验，目标是 GPU 性能工程与 GPGPU 编译器岗（见 `/data/nvgpu/ana-docs/2026-12-07-gpgpu-compiler-interview-prep.md`）。已有 `parallel/gpu_cuda`（从零到优化的实战课）与 `compilers/nvptx_backend`、`compilers/triton_source_deep_dive`（编译器栈）；缺的是“按 PMPP 原书主线把执行模型与并行模式系统化，并接到编译器视角”的一层。

**How to apply:**

- 文件结构：`README.md` + Ch 00–28（29 章）+ 练习 A–D + Final，共 35 篇。
- Part 0（00–01）：测量规范与 PMPP 读法（23 章地图、三条主线、12 模式）。
- Part I（02–08 + A）：频率墙/功耗墙/内存墙 → 异构数据并行 → 多维网格 → SM/warp/occupancy → 内存层次与 tiling → coalescing/bank conflict/ILP/roofline → 数值考虑；对应原书 Ch 1–6 + 附录 A。
- Part II（09–16 + B）：卷积、stencil、histogram、reduction、scan、merge、sorting、模式总结；对应原书 Ch 7–13。
- Part III（17–22 + C）：稀疏矩阵、图遍历、深度学习、MRI/静电势案例、计算思维、Tensor Core/FlashAttention；对应原书 Ch 14–19 并补现代内容。
- Part IV（23–28 + D + Final）：streams/集群、动态并行、cp.async/TMA/cluster、结论、PTX/SASS 与 Triton/MLIR 接口、性能工程与面试表达；对应原书 Ch 20–23 并补编译器视角。
- 刻意涵盖：原书的模式划分、work/step 复杂度、tiling/occupancy 的定量分析、每个结论的实验证据、面试可用的归因叙事。
- 刻意不涵盖：CUDA API 大全、cuBLAS/cuDNN 用法手册、完整深度学习理论、LLVM 后端源码逐行（分别指向 gpu_cuda、ml、nvptx_backend 等课）。
- 实验基线：`/data/nvgpu`（9 个实验）与本机 GTX 1050；`ncu` 不支持 Pascal，用 `cudaEvent` + 手算 + `-Xptxas -v` + `compute-sanitizer`；Tensor Core/Ampere/Hopper/Blackwell 特性标 guided，不假装实测。
- 教学信条：先跑再读、故意改坏、用模式复述、每个数字能归因；代码输出必须是真跑出来的，跑不了就标“未实测/guided”。

状态：已完成（2026-12-07）。35 篇 15,990 行：README + Ch 00–28 + 练习 A–D + Final。Ch 00–21、23–24、Practice A–D、Final 的关键实验在 GTX 1050（sm_61）实测；Ch 22/25 的 Tensor Core、`cp.async`、TMA、cluster、Blackwell 内容以 `-arch=sm_80/90 -ptx` 静态产物为证据并逐条标 guided；Ch 26–28 为综合与编译器/面试视角。
