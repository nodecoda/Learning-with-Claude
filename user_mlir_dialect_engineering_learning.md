---
name: mlir-dialect-engineering-course-scope
description: LLVM 24 MLIR 方言工程课 — 32 章 + 4 练习 + upstream-ready qtx final；从核心 IR 源码读到 ODS/接口/conversion，最终实现并降级量化张量方言。
metadata:
  type: project
---

`compilers/mlir_dialect_engineering/` 是一门以「交付一个方言」而不是「导览 API」组织主线的 MLIR 专家课。

**Why:** 用户是会 C++、懂 LLVM 的程序员，目标明确：理解 MLIR 源码、能修改核心、能实现新方言，达到专家水平。仓库已有 `mlir_core`（23.1.4 概念全景）与 `mlir_maintenance`（trunk 维护/PR 流程），本课补的是「从零设计并实现方言，再把它降级跑起来」的工程能力。用户指定源码树 `/home/ubuntu/llvm/trees/pr-ctpop`，基线 LLVM/MLIR `24.0.0git`。

**How to apply:**

- 基线：`/home/ubuntu/llvm/trees/pr-ctpop`；构建 `/home/ubuntu/llvm/builds/pr-ctpop`（RelWithDebInfo + assertions + shared libs，含 `mlir-opt`/`mlir-tblgen`/`mlir-translate`/`clang`/`llc`）；out-of-tree 方言可秒级构建。
- 文件结构：`README.md` + `qtx-spec.md` + Ch 00–31 + 练习 A–D + Final，共 37 篇；参考实现 `qtx/`（CMake + ODS + C++ + lit）。
- Part 0（00–03）：证据闭环/树审计、mlir 源码地图与库边界、构建系统、四个真实方言解剖。
- Part 1（04–08 + 练习 A）：Operation 对象模型、StorageUniquer、properties/bytecode、verifier/diagnostics、安全改 IR。
- Part 2（09–13 + 练习 B）：ODS 词汇表、tblgen 生成物逐行、assemblyFormat、trait/interface 分派、注册/依赖/插件。
- Part 3（14–19 + 练习 C）：方言设计方法论、参数化 type/attr、副作用与别名、fold/canonicalize、能力接口、pass/pipeline。
- Part 4（20–24 + 练习 D）：DialectConversion、TypeConverter、bufferization、降到 LLVM、translate/ExecutionEngine/C API。
- Part 5（25–28）：测试工程、调试、性能规模、修改 core。
- Part 6（29–31 + Final）：文档/版本、上游评审、端到端复盘、upstream-ready qtx。
- 贯穿案例 `qtx`：`!qtx.qtensor<shape, si8, scale, zp>`、`#qtx.round<...>`、constant/quantize/dequantize/add/requantize/matmul；fold 必须 sound（禁止 dequantize(quantize(x))→x 这类错误折叠）。
- 教学纪律：每章 300–550 行；「实测 / 源码依据 / guided」三档标注；所有行号与命令输出必须现场验证；不重复 `mlir_core` 的 API 导览，重点放在不变量、设计取舍与真实交付。
- 刻意不涵盖：完整生产级量化方案（per-channel/动态 shape）、GPU/SPIR-V 细节、Python bindings 全量、LLVM 后端内部（属 `globalisel_*` 课）。

状态：2026-11-26 全部完成。README + qtx-spec + 32 章 + 4 练习 + Final，共 39 篇 19,127 行；`qtx/` 参考实现 28 文件 2,491 行，lit 5/5，qtx→linalg→LLVM→可执行 e2e 退出码 1，mlir-runner 输出 1。根 README 与 MEMORY 已同步。
