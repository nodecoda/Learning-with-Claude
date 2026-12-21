# AnTT 证明助手与 Rattle 验证：从依赖类型到可复检证明

> 给编译器 / Rust 工程师，想真正学会写 AnTT 证明、读懂证明为什么可信，并理解 Rattle 如何用 AnTT 做程序验证。

这堂课从你熟悉的编译器概念出发：类型检查、项、归一化、IR、缓存和信任边界。我们先把“类型=命题、项=证明”建立成直觉，再进入 AnTT 的语言、路径与立方类型论、HIT、tactic 和证明工程，最后拆开 AnTT 的 elaborator / kernel / 缓存 / TCB，并接到 Rattle 的契约与验证编译。全程以 `antt` / `antt-core` 真实运行结果为准；跑不了的部分明确标“未实测”。

## 为什么学这个？

- **AnTT 是新一代证明助手，而且设计取舍很特别**：它由 Anthropic 在 2026 年 12 月随 Rattle 开源，面向“agent 大规模编写证明”设计：小内核、默认 opaque、按声明并行缓存、无 mutable goal state、可预测的隐式/实例求解。学它不是背 Lean 语法，而是理解这些设计为什么存在。
- **编译器工程师的天然优势**：elaborator、双向类型检查、归一化、转换检查、缓存、增量、TCB，全都是编译器技术的延伸。你会发现自己不是从零学“数学”，而是在读另一类编译器。
- **从“会用 tactic”走到“知道为什么可信”**：本课不只教你怎么让 `antt check` 通过，还会拆开 kernel、信任基、axioms、缓存和 `antt-core` 复检，让你能审计一个证明到底依赖了什么。
- **Rattle 是很好的落地场景**：Rattle 用 AnTT 写 MIR 语义、程序逻辑和契约证明，还用 AnTT bootstrap 自己的编译器。你会看到证明助手如何进入真实系统语言，而不是停留在玩具定理。
- **资料新、坑多、可迁移**：AnTT 是 research preview，文档和实现都在快速变化。学会读官方 primer、docs、源码和 `antt report`，比记住某个版本的行为更有价值。

## 先修知识

- **Rust**（程度：能读写）。本课会读 AnTT 的 Rust crate，也会写一个最小 native extension 或嵌入工具；不要求你写过大型 Rust 项目。
- **编译器基础**（程度：知道 AST、类型检查、IR、解释器/归一化、求值顺序）。Ch 2 会把它们翻译成证明助手视角。
- **数学逻辑**（程度：知道命题、量词、归纳法）。不要求类型论或范畴论；Curry–Howard、依赖类型、路径直觉都会从 Ch 2 开始补。
- **不需要** Lean / Agda / Coq 经验；有的话会更快，但本课不假设。

## 课程地图

### Part 0 — 建立心智模型与工具链（Ch 0–3）

- [Ch 0 环境搭建：构建 AnTT 与第一个 `antt check`](./00-environment-setup.md)
  - 安装 Rust 1.99 nightly，构建 `antt` / `antt-core`，跑通 check、info、type、nf、report。
- [Ch 1 AnTT 全景：它是什么、为什么存在、边界在哪](./01-antt-overview.md)
  - 从 Rattle 到 AnTT，设计目标、与 Lean/Agda 的差异、research preview 的边界。
- [Ch 2 从编译器到证明助手：类型、项与 Curry–Howard](./02-from-compilers-to-proofs.md)
  - 用编译器视角建立“类型=命题、项=证明”、归一化、依赖类型、终止性直觉。
- [Ch 3 证明工作流：hole、probe、goal 与错误](./03-proof-workflow.md)
  - `?`、`{! !}`、goal 阅读、错误分类、exit status，以及 `antt info/type/nf` 的日常用法。
- [Practice A：用 hole 和 probe 完成第一批证明](./practice-a-first-proofs.md)
  - 从空文件到 Nat/List 小证明，故意触发 TypeMismatch、unsolved meta、ResourceLimit。

### Part 1 — 语言基础：项、类型与数据（Ch 4–9）

- [Ch 4 名字、宇宙、声明与隐式参数](./04-names-universes-implicits.md)
  - `Type ℓ`、绑定、`{x : A}`、`_`、instance 参数，以及隐式求解失败。
- [Ch 5 元组、Σ 类型与记录](./05-tuples-sigma-records.md)
  - `×`、`↔`、record、`open`、update、记录模式与字段。
- [Ch 6 data、模式匹配与递归](./06-data-pattern-matching-recursion.md)
  - 子句、deep/overlapping patterns、`elim`、结构递归、终止检查、`mutual`。
- [Ch 7 索引类型与向量](./07-indexed-types-vectors.md)
  - `Vec`、索引、motive、匹配索引变量、长度保持证明。
- [Ch 8 模块、导入与 section](./08-modules-imports-sections.md)
  - `use`/`from`/`mod`/`pub`、section 参数、`Prim`、挂载库与项目结构。
- [Ch 9 不展开与抽象](./09-opacity-and-unfolding.md)
  - `unfolding`、`abbrev`、`unfoldable`、opaque/sealed 的设计动机与使用场景。
- [Practice B：MiniVec / MiniList 库](./practice-b-minivec-library.md)
  - 用 data/record/模块/隐式参数/不展开写一个小库，证明 append/map 等性质。

### Part 2 — 路径、命题与立方直觉（Ch 10–15）

- [Ch 10 路径类型与命题](./10-paths-and-propositions.md)
  - `≡`、`refl`、`sym`、`∙`、`ap`、`subst`、`fun_ext`，路径即区间函数。
- [Ch 11 IsProp、IsSet 与截断](./11-isprop-isset-truncation.md)
  - 命题/集合的层级、`IsProp`、`IsSet`、`∥◌∥₁`，什么时候需要截断。
- [Ch 12 区间、面与 cofibration](./12-interval-cofibration.md)
  - `𝕀`、`i=0/1`、`∧/∨`、partial elements、extension types 的直觉。
- [Ch 13 方块、dependent paths 与 Kan 操作](./13-squares-kan-operations.md)
  - square、dependent path、`hcom`、`coe`、`com`，以及它们为何是立方类型论的核心。
- [Ch 14 高阶归纳类型与商](./14-higher-inductive-types.md)
  - circle、set quotient、truncation、`swap` 路径构造子、HIT 的消去规则。
- [Ch 15 univalence 与 V types](./15-univalence-v-types.md)
  - 等价、univalence 的计算内容、V types、formal composite types 的直觉与用途。
- [Practice C：Bag、商类型与路径证明](./practice-c-bag-quotient.md)
  - 定义 HIT `Bag`，证明 `sum` 在 swap 下不变，练习路径/方块/商类型。

### Part 3 — Tactic 与证明工程（Ch 16–21）

- [Ch 16 rw 与等式推理](./16-rw-equational-reasoning.md)
  - `rw`、`rw⁻¹`、在 goal/hypothesis 上重写、`rewrite`/`subst` 的对应关系。
- [Ch 17 simp、ruleset 与 search](./17-simp-ruleset-search.md)
  - `simp`、`toward_suc`/`toward_numerals`/`unary_clauses`、`ruleset`、`search`、`grw`。
- [Ch 18 cc、omega 与 grind](./18-cc-omega-grind.md)
  - 同余闭包、线性算术、`grind`/`grind_qf` 的适用边界与组合。
- [Ch 19 hlevel、assumption、first_of 与 reify](./19-hlevel-assumption-reify.md)
  - 层级求解、assumption、`first_of` 回退、`reify` 反射与验证求解器。
- [Ch 20 算术、nat 与“为什么不算”](./20-arithmetic-nat-stuck.md)
  - `ℕ` 定律、`≤`/`<`、native numbers、计算卡住的原因、递归与索引陷阱。
- [Ch 21 慢检查与性能调优](./21-slow-checks-performance.md)
  - step limit、`ResourceLimit`、`antt report`、慢检查四步、缓存/并行/early cutoff。
- [Practice D：Tactic 证明工程与慢检查调优](./practice-d-tactic-engineering.md)
  - 用 rw/simp/search/cc/omega/grind/hlevel/reify 完成一组定理，并优化一个慢检查。

### Part 4 — 内核、信任模型与实现（Ch 22–27）

- [Ch 22 代码地图与检查流水线](./22-code-map-pipeline.md)
  - `antt`/`antt-core`、`antt-elab`、`antt-tactics`、`antt-terms`、`antt-values`、`kernels/judge` 等 crate 与调用关系。
- [Ch 23 核心演算与转换](./23-core-calculus-conversion.md)
  - raw terms、judgment、conversion、definitional equality、替换稳定性与双向类型检查。
- [Ch 24 立方核心：coe、hcom 与 V types](./24-cubical-kernel.md)
  - 内核里的 Kan 操作、data/record 的立方规则、V types 与 formal composite types。
- [Ch 25 两个内核与信任边界](./25-two-kernels-tcb.md)
  - fast kernel vs proved kernel、Aeneas/Lean 证明、缓存/序列化/native ext/Rust 工具链的 TCB。
- [Ch 26 并行、增量与接口文件](./26-parallel-incremental-cache.md)
  - declaration-level cache、early cutoff、`antt interface`、Bazel/`antt.toml`、并行任务模型。
- [Ch 27 嵌入、native extensions 与工具链](./27-embedding-native-tooling.md)
  - AnTT as Rust library、native extension 契约、toy `bit` extension、LSP/formatter/JSON report。
- [Practice E：信任审计与最小扩展](./practice-e-trust-audit-extension.md)
  - 用 `antt-core --show` 复检定理、审计 axioms/TCB/缓存；或写一个最小 native extension / 嵌入小工具。

### Part 5 — Rattle 与验证编译（Ch 28–31）

- [Ch 28 Rattle 全景：Rust 风格的系统语言与契约](./28-rattle-overview.md)
  - Rattle 的设计、`requires`/`ensures`、MIR 语义、与 AnTT 的分工。
- [Ch 29 契约、证明义务与手写证明](./29-rattle-contracts-proofs.md)
  - 从函数契约到 proof obligations、tactic 与 `BY_HAND` 手写证明、axioms 与不变量。
- [Ch 30 验证编译、x86 模型与 bootstrap](./30-verified-compilation-bootstrap.md)
  - MIR→x86 后端定理、x86 形式模型、AnTT bootstrap Rattle 编译器的流程与信任边界。
- [Ch 31 大案例阅读：exprc、zlib、ray tracer 与 Mathlib](./31-large-case-studies.md)
  - 如何读 Rattle 示例与 AnTT Mathlib/GRH 证明，提取可复用的证明工程方法。
- [Final Project：从规格到复检——AnTT 验证库 / Rattle 契约验证](./final-project-verified-library.md)
  - 设计一个小型验证项目：数据类型/规格、路径或 HIT 证明、tactic、模块与 opaque、`antt-core` 复检、性能与 TCB 报告；可选 Rattle 小程序契约验证。

## 学习方式建议

1. **每章先跑再读**：把 `antt check --allow-holes` 当 REPL，先看 goal，再补证明；不要只抄最终答案。
2. **故意弄坏**：删掉一个隐式参数、把 `unfolding` 拿掉、制造一个 `TypeMismatch` 或 `ResourceLimit`，看 AnTT 怎么报错。
3. **用 `antt report` 看成本**：证明不只是“过没过”，还要知道哪条声明最慢、哪次展开最贵。
4. **区分“证明通过”与“证明可信”**：每到一个阶段，问自己：这个结论依赖了哪些 axioms、缓存、native extension 或 trusted code？
5. **读官方文档和源码**：AnTT 很新，遇到行为不符预期时，以 `antt/docs` 和源码为准，并记录 commit。

## 规模与验证边界

- **规模**：39 篇、17,905 行（32 章 14,434 行 + 5 个练习 2,632 行 + Final 662 行 + README 177 行）。普通章 300–450 行；原理深挖章 400–550 行；练习 400–600 行；Final 500–700 行。
- **基线**：`anthropics/rattle` commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`；AnTT 的 `antt/rust-toolchain.toml` 固定 `nightly-2026-08-15`。
- **实测原则**：所有 `antt` / `antt-core` 命令和输出先在 `/data/rattle/antt` 构建出的二进制上运行；无法本机运行的部分明确标“未实测，理论预期 / guided”。
- **Rattle 边界**：Rattle 全量 bootstrap 需要约 32 GiB 内存和 4–6 小时，本机不跑；Part 5 以官方源码/文档阅读和小段 guided 示例为主，不伪造构建结果。
- **研究预览提醒**：AnTT 是 2026-12 的 research preview，官方标注 not maintained；课程会钉 commit 和 toolchain，并标注版本差异。

## 精选资料库

### 必读官方资料

- **[AnTT README](https://github.com/anthropics/rattle/tree/main/antt)**
  - 官方入口：定位、特性、构建、信任基与两个 kernel；Ch 1、Ch 25 的主参考。
- **[AnTT primer](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)**
  - 面向写证明者的最短路径：命令、hole、goal、语言、tactic、陷阱；Ch 3–21 的日常手册。
- **[AnTT overview](https://github.com/anthropics/rattle/blob/main/antt/docs/overview.md)**
  - 长版总览：有什么、判定依赖什么、soundness 记录、与其他系统的对比；Ch 1、Ch 25 深读。
- **[AnTT surface syntax](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)**
  - 语法与规则的参考手册；写 proof 卡住时按节查。
- **[Rattle README](https://github.com/anthropics/rattle/tree/main/rattle)**
  - Rattle 的设计、契约、验证编译、bootstrap 与限制；Part 5 主参考。
- **[Rattle GUIDE](https://github.com/anthropics/rattle/blob/main/rattle/docs/GUIDE.md)** 与 **[BY_HAND](https://github.com/anthropics/rattle/blob/main/rattle/docs/BY_HAND.md)**
  - 从 crate 到契约、证明义务与手写证明；Ch 28–29 主参考。

### 理论与背景论文

- **[Syntax and Models of Cartesian Cubical Type Theory](https://www.cambridge.org/core/journals/mathematical-structures-in-computer-science/article/syntax-and-models-of-cartesian-cubical-type-theory/01B9E98DF997F0861E4BA13A34B72A7D)** — Angiuli 等，MSCS 2021
  - AnTT 的直接理论来源；Ch 12–15 的延伸阅读，先读导言与规则概览。
- **[Higher Inductive Types](https://doi.org/10.1145/3290314)** — Cavallo & Harper，POPL 2019
  - AnTT 的 indexed HIT 设计来源；Ch 14 之后读。
- **[Controlling unfolding in type theory](https://doi.org/10.1017/S0960129525100327)** — Gratzer 等
  - AnTT 的 `unfolding` / opaque 设计依据；Ch 9、Ch 23 延伸阅读。

### 工具与社区

- **[Rustup](https://rustup.rs/)**
  - 安装与切换 AnTT 固定 toolchain；Ch 0 使用。
- **[Rattle 示例目录](https://github.com/anthropics/rattle/tree/main/rattle/examples)**
  - `exprc`、`zlib`、`ray_tracer` 等验证案例；Ch 31 阅读材料。
- **[AnTT Mathlib 说明](https://github.com/anthropics/rattle/blob/main/antt/mathlib/README.md)**
  - 大规模 Mathlib 翻译与检查；Ch 31 延伸阅读。

## 完成状态

- **全部完成**（2026-12-21）：`compilers/antt/` 共 39 篇、17,905 行；32 章（Ch 0–31）、5 个练习（Practice A–E）、1 个 Final Project 与课程 README。
- **构建基线**：`anthropics/rattle` commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`；本机 release 构建 `antt`（54M）与 `antt-core`（6.3M），耗时 13m 38s。
- **AnTT 实测范围**：Ch 0–27、Practice A–E 的必做 AnTT 部分与 Final Project 的 `ledger` 项目均在本机 `antt` / `antt-core` 上运行；包含成功路径、失败路径、缓存/增量、双内核复检与 trust 报告。
- **Final Project 实测**：`ledger` 7 模块、55 声明 admitted；冷检查 0.36s、热检查 0.02s；`antt report` 显示 `verdict=accepted`、`trust.clean=true`；`antt-core --kernel both` 检查 1437 items 并 `passed`。
- **结构验收**：全部章节含目标/环境块、动手练习、踩雷集锦、进阶、本章重点整理、自我检核、延伸阅读与下一章链接；禁用词、`{{` 占位符、代码围栏、`<details>` 配对和相对链接已机械检查。
- **Rattle 边界**：Rattle 全量 bootstrap 未在本机运行；Ch 28–31 基于官方源码/文档阅读，Practice E Track 2 与 Final 的 Rattle 映射明确标为 guided，不伪造构建输出。
- **研究预览提醒**：AnTT 是 2026-12 research preview，官方标注 not maintained；课程钉住 commit 与 toolchain，行为差异以该基线为准。
