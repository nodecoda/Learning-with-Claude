---
name: antt-course-scope
description: 面向编译器/Rust 工程师的 AnTT 证明助手与 Rattle 验证课：依赖类型/路径/HIT/tactic/内核 TCB/Rattle 集成，32 章 + 5 练习 + 复检 final
metadata:
  type: project
---

`compilers/antt/` 是一套面向编译器 / Rust 工程师的 AnTT 证明助手与 Rattle 验证课程：从编译器视角建立 Curry–Howard 与依赖类型直觉，进入 AnTT 语言、路径/立方类型论、HIT、tactic 与证明工程，再拆开 elaborator / kernel / 缓存 / TCB，最后接到 Rattle 的契约与验证编译。

**Why:** 用户是编译器工程师，Rust 熟练，目标是能独立写 AnTT 证明，而不是只背语法或 tactic。课程按 1A 范围设计：AnTT 全貌 + Rattle 集成；不假设 Lean/Agda 基础；默认 32 章 + 5 练习 + Final。用户已确认按建议继续，并同意在本机克隆/构建 `anthropics/rattle`。

**How to apply:**
- 文件结构：README + Ch 00–31（32 章）+ Practice A–E（5 练习）+ Final Project，共 39 篇。
- Part 0（Ch 0–3 + Practice A）：环境、AnTT 全景、编译器→证明助手心智模型、hole/probe/goal/错误。
- Part 1（Ch 4–9 + Practice B）：名字/宇宙/隐式参数、元组/Σ/record、data/模式匹配/递归、索引类型/Vec、模块/section、不展开/抽象。
- Part 2（Ch 10–15 + Practice C）：路径/命题、IsProp/IsSet/截断、区间/cofibration、方块/Kan、HIT/商、univalence/V types。
- Part 3（Ch 16–21 + Practice D）：rw、simp/search/grw、cc/omega/grind、hlevel/assumption/first_of/reify、算术/nat/卡住、慢检查与性能。
- Part 4（Ch 22–27 + Practice E）：代码地图/流水线、核心演算/转换、立方内核、两个 kernel/TCB、并行/缓存/接口、嵌入/native extension/工具链。
- Part 5（Ch 28–31 + Final）：Rattle 全景、契约/证明义务/手写证明、验证编译/x86 模型/bootstrap、大案例阅读；Final 做可复检验证库或 Rattle 契约验证。
- 刻意涵盖：依赖类型、立方路径、HIT/商、tactic、模块/opaque、kernel/TCB、缓存/并行、native extension、Rattle 契约与验证编译。
- 刻意不涵盖：完整类型论论文证明、完整 Rattle bootstrap 构建、完整 Lean/Agda 教程、商业工具链。
- 教学信条：每章代码和输出先在 `/data/rattle/antt` 的 `antt` / `antt-core` 上真实运行；跑不了的明确标“未实测，理论预期 / guided”；每章至少 2 个例子（含失败/边界），踩雷 ≥3 条，延伸阅读附解释。
- 环境基线：`anthropics/rattle` commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`；AnTT toolchain `nightly-2026-08-15`；Linux x86_64，8 核，15 GiB RAM；AnTT 构建约 15 分钟/9 GiB；Rattle 全量 bootstrap 需 32 GiB/4–6 小时，本机不跑。
- 验证边界：AnTT 是 2026-12 research preview，官方标注 not maintained；Part 5 的 Rattle 内容以源码/文档阅读和小段 guided 示例为主；不伪造构建或运行结果。
- 状态：全部完成 (2026-12-21)。

## 完成状态

- ✅ 全部完成 (2026-12-21)：`compilers/antt/` 共 39 篇 17,905 行（32 章 14,434 行 + 5 练习 2,632 行 + Final 662 行 + README 177 行）；根 README / MEMORY / 课程 README 索引同步。
- 实测范围：Ch 0–27、Practice A–E 必做 AnTT 部分与 Final `ledger` 项目均在 `/data/rattle/antt` 的 release 构建上运行；Final 为 7 模块 55 声明、1437 kernel items、`antt-core --kernel both` passed。
- 边界：Rattle 全量 bootstrap 未在本机运行；Ch 28–31 基于官方源码/文档阅读，Practice E Track 2 与 Final 的 Rattle 映射标为 guided，未伪造构建输出。
