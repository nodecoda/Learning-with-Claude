---
name: mlir-dialect-anatomy-course-scope
description: LLVM 24 MLIR 方言解剖课 — 39 章 + 6 练习 + tensor→linalg→vector→llvm 端到端 final；逐个开膛 tensor/memref/linalg/vector/scf/llvm/gpu，另加 affine/transform 选学。
metadata:
  type: project
---

`compilers/mlir_dialect_anatomy/` 是一门以「契约」而不是「API 导览」组织主线的 MLIR 专家课。

**Why:** 用户已经完成 `mlir_core`（23.1.4 概念全景）、`mlir_dialect_engineering`（24.0.0git 造方言）、`mlir_maintenance`（上游维护），需要第四种学习方式：挑生产管线里必学必用的方言，逐个做源码级解剖。目标是从「会用 pass」提升到「能读懂并修改 dialect 的类型、verifier、interface、canonicalization 和 lowering」。用户明确选择 C 档：6 个主线 + GPU + affine + transform。

**How to apply:**

- 基线：`/home/ubuntu/llvm/llvm-project`（24.0.0git，`7c7a9072f736`，2026-11-20）；构建 `/home/ubuntu/llvm/builds/pr-ctpop`（RelWithDebInfo + assertions，含 `mlir-opt`/`mlir-translate`/`mlir-tblgen`/`mlir-runner`/`mlir-reduce`）。
- 文件结构：`README.md` + Ch 00–38 + 练习 A–F + Final，共 47 篇。
- Part 0（00–03）：方法与证据协议、环境、builtin、arith。
- Part 1（04–10 + 练习 A）：tensor/DPS、切片族、pad/pack/gather-scatter、memref 布局、view 族、one-shot bufferization、边界案例。
- Part 2（11–17 + 练习 B）：linalg 类型/maps、named vs generic、接口、tiling、fusion、vectorization、到 loops 的出口。
- Part 3（18–21 + 练习 C）：scf region/iter_args、forall/parallel、cf/func/符号/调用、canonicalize/lowering。
- Part 4（22–26 + 练习 D）：vector 类型/transfer、contract/reduction、mask/scalable/gather-scatter、lowering 路径、matmul 案例。
- Part 5（27–30 + 练习 E）：llvm 类型/opaque pointer、GEP/load/store/alloca/call、translation/ABI、调试。
- Part 6（31–34 + 练习 F）：gpu 执行模型、warp/同步、NVVM/ROCDL/SPIRV、GPU pipeline。
- Part 7（35–38 + Final）：affine map/依赖、affine tiling/lowering、transform、陌生方言解剖（TOSA）、端到端 final。
- 教学纪律：每章 300–550 行；「实测 / 源码依据 / guided」三档标注；所有行号与命令输出现场验证；每章至少一张契约表、一张 op 语义族表、一条可复现实验。
- 刻意不涵盖：`mlir_core` 的 Pass/ODS 入门、`mlir_dialect_engineering` 的从零造方言、`mlir_maintenance` 的 PR 流程；TOSA/StableHLO 只做一次方法迁移演练，不做全量前端方言课；SPIRV/NVVM/ROCDL 只讲与 GPU 出口相关的部分。

状态：已完成（2026-11-28）。47 篇 18,972 行：README + Ch 00–38 + 练习 A–F + Final；关键实验均在本机 LLVM 24.0.0git（7c7a9072f736 / pr-ctpop）实测；GPU 目标码整链标 guided，另有 Ch33 附录用系统 clang-15 + ptxas 在 Tesla T4 上跑通单 kernel 的 PTX→SASS→执行。
