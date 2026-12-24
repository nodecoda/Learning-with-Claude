---
name: pytorch_compiler_stack-course-scope
description: Independent imported PyTorch compiler stack bundle (2026-12-24) — Inductor, vLLM, operator, Triton, MLIR; 147 Markdown docs, 18 Python verification scripts, 3 SVG, 1 PDF.
metadata:
  type: project
---

`compilers/pytorch_compiler_stack/` 是独立导入的 PyTorch 编译器技术栈教材包：按 **Inductor → vLLM 工业实战 → ATen 基础算子 → Triton → MLIR** 组织五套源码阅读与专题材料，同时保留源包中的调试指南、阅读笔记、算子校验脚本、论文 PDF 与 SVG 图解。

**Why:** 用户要求把 `Pytorch-Inductor-Tutorial-main.zip` 纳入学习体系，并明确单独开目录，不与现有 `compilers/inductor_deep_dive/` 合并。导入目标是保留原始讲义结构，同时补齐仓库级入口、课程关联、范围记忆和索引。

**How to apply:**
- 位置：`compilers/pytorch_compiler_stack/`；来源 `Pytorch-Inductor-Tutorial-main.zip`，导入日期 2026-12-24；删除源包 `.DS_Store`，保留 `.gitignore`。
- 规模：170 个文件，其中 147 篇 Markdown（85,671 行）、18 个 Python（908 行）、3 个 SVG、1 份 PDF、1 个 `.gitignore`。
- Inductor Introduction（42 篇，43,776 行）：`compiler_view_tutorial` 12 章 + 2 附录；`skeleton_tutorial` 总览 + 5 phase；`key_classes_analysis` 9 章 + 附录；另有 `key_code_tutorial` 2 篇、`my notes` 2 篇、`Engineering_a_Compiler/章节总结.md`。
- `inductor in vllm book/`（20 篇，6,252 行）：前言 00 + 正文 01–15 + README + 附录 A/B/C，事实基准 vLLM 0.27.1。
- `operator/`（22 篇，5,935 行）：00–16 共 17 章 + README + `stride-essence.md` + 附录 B/C；`_examples/` 含 18 个 `verify_*.py` 与 `SPEC.md`。
- `Triton Introduction/`（30 篇，16,677 行）：高层导论 3 章 + 3 附录；编译器视角 15 章 + 5 附录；`paper/` 含 2019 原论文 PDF 与中文翻译。
- `MLIR/`（32 篇，12,748 行）：高层概述 4 章 + 附录 + 3 张 SVG；`compiler-view-of-MLIR` Ch0–Ch13；`素材/` 10 篇机制补充笔记。
- 仓库衔接：`../inductor_deep_dive/` 作为 Inductor 动手主线；`../mlir_core/` / `../mlir_dialect_anatomy/` 对应系统化 MLIR 训练；`../triton_source_deep_dive/` 对应 Triton 源码改造；`../../ml/pytorch/` 补 PyTorch 运行时地基。
- 导入时仅调整课程入口 README、子目录导航、演示脚本中的路径提示字符串；正文与源项目内部相对链接结构保持原样。
- 已知边界：源包正文中部分 `torch/_inductor/...` 源码引用、外部 `MLIR-Tutorial` 引用和论文插图链接原本即不随包存在，未批量改写或伪造；`operator/_examples/SPEC.md` 保留源项目外部路径。
- 验证：文件数与分类统计与压缩包一致（仅少 `.DS_Store`）；全部 Python 文件通过 `py_compile`；课程索引与根索引链接检查；运行环境未执行 PyTorch 脚本（当前系统 Python 无 `torch`）。

状态：已导入并接入学习体系（2026-12-24）；独立目录、仓库索引、课程关联与范围记忆均已建立。
