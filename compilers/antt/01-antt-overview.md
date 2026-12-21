# Ch 1 — AnTT 全景：它是什么、为什么存在、边界在哪

> **目标**：建立 AnTT 的整体地图：它在 Rattle 中的位置、它采用的理论与工程取舍、它与 Lean/Agda/Verus 的差异，以及“证明通过”到底依赖了什么。学完后你能判断一个问题该从语言、elaborator、kernel、缓存还是 Rattle 契约层入手。

> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`（`rustc 1.99.0-nightly`），Ubuntu 26.04.1 LTS x86_64；`antt` 与 `antt-core` 已按 Ch 0 构建。本章代码和输出均在本机实测；Rattle 全量 bootstrap 未在本机运行，相关部分明确标注。

## 为什么需要这个？

先看一个具体问题。Rattle 是一个带契约的 Rust 风格系统语言：函数可以写 `requires` 和 `ensures`，编译器把契约变成证明义务，再由 AnTT 检查。Rattle 还要证明自己的 MIR 语义、借用规则、后端定理，甚至用 AnTT 跑一个 Rattle 编译器来 bootstrap 自己。这里需要的不是“能写几个数学定理”的玩具证明器，而是一个能承受大规模、主要由 agent 编写、并且信任边界清楚的证明检查器。

AnTT 的设计回答了几个工程问题：

1. **证明规模大，检查必须可缓存、可并行**。如果每次改一条引理都要把整个库重新归一化，agent 的迭代速度会被拖垮。AnTT 把缓存切到声明级，并让“是否展开某个定义”参与缓存判定。
2. **隐式参数和实例求解必须可预测**。Lean 的 typeclass 搜索很灵活，但 agent 很难预测它为什么选了这个实例。AnTT 选择更保守的 Miller pattern 求解：宁可让用户多写一个 `{x = e}`，也不让搜索空间失控。
3. **内核要小，elaborator 可以大**。elaborator 负责把人类写法变成核心项，tactic 负责综合证明项；真正给“通过/拒绝”的是独立内核。这样 tactic 有 bug 最多改变“证明了什么陈述”，难以直接造出错误类型的核心项。
4. **定义默认 opaque**。如果所有定义都自动展开，缓存会频繁失效，归一化也可能爆炸。AnTT 要求证明在需要时显式写 `unfolding`，把“计算成本”和“缓存依赖”变成源码里看得见的东西。
5. **没有可变 goal state**。`rw`、`simp`、`omega` 这些 tactic 不是脚本命令，而是有类型的项；它们根据期望类型和上下文合成一个项，再由双向类型检查器检查。这样 tactic 的行为可以用类型系统约束，而不是维护一套隐式的全局状态。

这些取舍让 AnTT 更像“面向验证的编译器基础设施”，而不是“把 Lean 的语法换一套”。对编译器工程师来说，这是好消息：你熟悉的 AST、elaboration、core IR、conversion、cache、TCB，在这里都能找到对应物。

## 先建立直觉

把 AnTT 想成一条从“人写的证明文本”到“内核可检查的核心项”的流水线：

```
源码 .antt
   │  lexer / layout / parser
   ▼
表面语法树
   │  elaborator：名字解析、隐式参数、实例、tactic、hole
   ▼
核心项（core terms）
   │  序列化到缓存 .oantt
   ▼
主内核 judge：类型检查、转换检查、立方规则
   │
   ├── antt check 的 verdict
   └── 缓存里的已完成项
          │
          ▼
antt-core：只带 proved kernel，从空内核重新检查
```

Rattle 站在 AnTT 的上层：

```
Rattle 源码（带 requires / ensures）
   │  编译器生成 proof obligations
   ▼
AnTT 库：MIR 语义、程序逻辑、契约定理
   │  antt check / antt-core
   ▼
被检查的证明，供 Rattle 的验证编译与 bootstrap 使用
```

这里有两个常被混淆的“检查”：

- **elaboration**：把 `rw`、`simp`、隐式参数、pattern matching 变成核心项。它很大，可能有 bug。
- **kernel checking**：拿到核心项后，按固定规则判断 `t : A`。它小得多，是 verdict 的直接来源。

AnTT 还有一个独立程序 `antt-core`：它不链接 elaborator、不读项目文件、不读缓存规则，只把已经写出的核心项交给 proved kernel 再检查一遍。它不是“另一个独立实现”的完全形式化验证，而是把“检查已完成项”这一步从 elaborator 和缓存里拆出来。

## 一个完整的 AnTT 例子：无序 Bag

官方 README 用 `Bag` 展示 AnTT 的高阶归纳类型（HIT）和路径构造子。把下面的文件放到 `~/antt-scratch/src/Lib.antt`，项目文件沿用 Ch 0 的 `antt-project.json`：

```antt
from std.Nat use add_left_comm, zero, ℕ, ◌+◌
from std.Path use refl, ◌≡◌

infixr 5 ◌∷◌
data Bag : Type 0 where
  [] : Bag
  ◌∷◌ : ℕ → Bag → Bag
  swap : (x y : ℕ) (xs : Bag) → x ∷ y ∷ xs ≡ y ∷ x ∷ xs

sum : Bag → ℕ
sum [] = zero
sum (x ∷ xs) = x + sum xs
sum (swap x y xs i) = add_left_comm x y (sum xs) i

total : sum (7 ∷ 8 ∷ 9 ∷ []) ≡ 24
unfolding sum
total = refl
```

这段代码有三个层次：

- `data Bag` 有两个普通构造子 `[]`、`◌∷◌`，还有一个**路径构造子** `swap`。`swap` 的类型说：交换相邻两个元素得到的两个列表之间存在一条路径。`Bag` 因此不是一个普通的链表，而是带“无序性”的高阶归纳类型。
- `sum` 对 `Bag` 做递归。对 `swap` 子句，`sum` 必须给出一个路径，证明交换前后和相同；这里用 `add_left_comm` 提供这条路径。子句里的 `i` 是区间维度，路径构造子的子句要在端点处与普通子句的计算结果一致。
- `total` 是封闭计算：`sum (7 ∷ 8 ∷ 9 ∷ [])` 归一化到 `24`。因为 `sum` 是普通定义，默认不展开，所以签名下写 `unfolding sum`，`refl` 才能看到这个计算。

运行：

```sh
cd ~/antt-scratch
antt check --no-cache src
```

本机输出：

```
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `scratch`: 1 module(s), 3 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.31 s
exit=0
```

注意这里的 `3 declaration(s)`：`Bag`、`sum`、`total` 各算一个声明。`sum` 的 `swap` 子句虽然带有路径维度 `i`，仍然属于 `sum` 这个声明。

## 故意删掉 `unfolding sum`

把 `total` 的 `unfolding sum` 一行删掉，再检查：

```antt
total : sum (7 ∷ 8 ∷ 9 ∷ []) ≡ 24
total = refl
```

运行 `antt check --no-cache src`，本机输出（节选）：

```
src/Lib.antt:16:9: TypeMismatch: in `total`: write the line `unfolding sum` under the signature, as its one such line: a trial run with it got past this refusal
  `sum` does not unfold here: if the body needs it, name it on an `unfolding` line under this declaration's signature ...
  expected type `sum (7 ∷ 8 ∷ 9 ∷ []) ≡ 24`, but this has type `sum (7 ∷ 8 ∷ 9 ∷ []) ≡ sum (7 ∷ 8 ∷ 9 ∷ [])`
...
src/Lib.antt: 2 declaration(s) admitted, 1 rejected, 0 with holes
antt-project.json: library `scratch`: 1 module(s) (1 with errors), 2 declaration(s) admitted, 1 not, with 7 module(s) of its dependencies (7 elaborated)
exit=1
```

错误信息做了三件事：

1. 指出位置和 `TypeMismatch`；
2. 给出修复建议：在签名下写 `unfolding sum`；
3. 展示两边为什么不同：期望类型是 `sum (7 ∷ 8 ∷ 9 ∷ []) ≡ 24`，`refl` 的类型是 `sum (7 ∷ 8 ∷ 9 ∷ []) ≡ sum (7 ∷ 8 ∷ 9 ∷ [])`，因为 `sum` 没有展开，内核不知道它等于 `24`。

这不是“AnTT 不会算”，而是“AnTT 默认不让你算”。Ch 9 会系统讲 `unfolding`、`abbrev`、`unfoldable` 和 sealed 的取舍。

## 看一次 `antt report` 和 `antt-core`

`antt report` 把检查过程输出成 JSON。先把 `unfolding sum` 加回去，再对 `src/Lib.antt` 运行：

```sh
antt report --no-cache src/Lib.antt
```

本机输出很大，下面只取关键字段（用 Python 读取 JSON，避免手工截断错位）：

```sh
antt report --no-cache src/Lib.antt | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("verdict", d["verdict"])
print("trust", d["trust"])
for x in d["declarations"]:
    print(x["name"], x["status"], x["steps"])
'
```

本机输出：

```
verdict accepted
trust {'assumed': [], 'clean': True, 'native_extensions': [], 'on_trust': [], 'on_trust_elsewhere': 0}
Bag admitted {'elaboration': 43, 'generated': 0, 'kernel': 4, 'largest_task': {'elaboration': 43, 'kernel': 4}, 'phases': {'clauses': 0, 'confirmation': 0, 'signature': 43, 'terms': 0, 'unification': 0, 'zonking': 0}, 'spent': None, 'toil': {'allowed': 1600000000, 'elaboration': 42, 'kernel': 0}}
sum admitted {'elaboration': 255, 'generated': 0, 'kernel': 51, 'largest_task': {'elaboration': 255, 'kernel': 20}, 'phases': {'clauses': 92, 'confirmation': 109, 'signature': 7, 'terms': 22, 'unification': 0, 'zonking': 25}, 'spent': None, 'toil': {'allowed': 1600000000, 'elaboration': 210, 'kernel': 0}}
total admitted {'elaboration': 108, 'generated': 0, 'kernel': 60, 'largest_task': {'elaboration': 108, 'kernel': 50}, 'phases': {'clauses': 0, 'confirmation': 0, 'signature': 46, 'terms': 35, 'unification': 0, 'zonking': 27}, 'spent': None, 'toil': {'allowed': 1600000000, 'elaboration': 94, 'kernel': 0}}
```

`trust` 是这里最值得看的字段。`clean: True`、`assumed: []` 表示这次没有使用 axiom、native extension 或缓存中的信任项。`steps` 把 elaboration 和 kernel 的步骤分开，Ch 21 会用它定位慢检查。

再用空缓存跑一次，让 `antt-core` 复检 `total`：

```sh
export ANTT_CACHE_DIR=$(mktemp -d)
antt check src
antt-core --show scratch.total "$ANTT_CACHE_DIR"
```

本机输出（节选，缓存目录名和长项用 `...` 省略）：

```
"/tmp/antt-scratch-cache-...": 8 modules checked; ...
checked: 1164 items
native extensions enabled: none; items that took an answer from native code: 0
...
"scratch.total" : "std.Path.◌≡◌" {0} "std.Nat.ℕ" ("scratch.sum" ("scratch.◌∷◌" ... "scratch.[]")) ("std.Nat.suc" ...)
-- it rests on 20 other items; items that took an answer from native code: 0; axioms: none
passed
exit=0
```

这里要看三件事：

- `antt-core` 从缓存目录读 `.oantt`，不读 `antt-project.json`；项目名、模块名都写在缓存文件名和核心项里。
- `--show` 打印的是 `total` 的**陈述**以及它依赖的项，不打印证明体。你可以把陈述和你想证的定理对照。
- `passed` 表示 proved kernel 重新检查了这些项。它不保证 `scratch.sum` 的陈述符合你的数学意图，只保证核心项在 AnTT 规则下类型正确。

## 设计取舍：为什么不是 Lean 的复制品？

| 维度 | AnTT 的选择 | 直接后果 |
|---|---|---|
| 理论 | 预测性 Cartesian cubical type theory；路径是区间函数，`coe`/`hcom`/`com` 有计算规则 | 函数外延性、univalence 可以作为定义/定理出现，不需要把等价当公理 |
| 内核 | 独立的小内核；主内核 `kernels/judge`，慢内核 `kernels/proved` | `antt check` 信任主内核；`antt-core` 用 proved kernel 复检已完成项 |
| 目标 | 声明级并行与缓存，面向大规模 agent 编写 | 定义默认 opaque；展开必须显式 opt-in |
| Tactic | 没有可变 goal state；`rw`/`simp`/`cc`/`omega`/`grind` 等是有类型的项 | tactic 依赖期望类型和上下文，但结果仍由双向类型检查器检查 |
| 隐式/实例 | 保守求解，宁可要求注解 | 行为更可预测，代价是源码更显式 |
| 模块 | `use`/`from`/`mod`/`pub`，挂载库和项目文件 | 文件必须是库的模块；`antt check src` 才检查整库 |
| 经典逻辑 | `axiom` 必须由项目按名字接受；LEM/选择在 `Prim.Axiom` | 使用公理会在 `trust` 里显示出来 |
| 扩展 | 宿主可嵌入 AnTT；native extension 明确列入信任基 | 便利与 TCB 扩张之间要显式选择 |

这些选择不是“越新越好”，而是针对具体场景的折中。比如默认 opaque 会让初学者多写几行 `unfolding`，但它让缓存和归一化成本可控；保守隐式求解会让 agent 多写 `{x = e}`，但减少了“为什么选了这个实例”的不确定性。

## 与其他系统的位置对比

官方 `docs/overview.md` 在 2026-12-16 的统计口径下给出了下面的对比。数字会随 commit 变化，这里保留它的来源和口径，不把数字当成永恒事实：

| 系统 | 起始年份 | 内核与整体规模（官方文档口径） | 复检/验证情况 |
|---|---|---|---|
| AnTT | 2026 | 主内核约 17,238 行；整体约 501,743 行 | 有一个 proved kernel，规则一致性证明未公开；`antt-core` 可复检 |
| Lean | 2013 | 内核约 5,850 行（含 runtime 约 20,000）；整体约 219,000 行 | 有 25 个外部 checker，其中 14 个通过 Mathlib；两个带证明 |
| Agda | 1999 | 没有独立小内核；type checker 约 52,925 行；整体约 104,000 行 | 官方文档称没有在用复检器 |
| Verus | 2021 | 没有独立小内核；含 Z3 与 rustc 约 115,471 行 | 官方文档称未找到在用复检器 |

这张表不是说“行数少就一定安全”。它说明不同系统的信任结构不同：AnTT 把“核心项检查”拆成小内核，并把 proved kernel 放在 `antt-core` 里；Lean 有成熟的生态和多个外部 checker；Agda 的 type checker 同时承担 elaboration 和检查；Verus 把 SMT 求解器放进 TCB。读这些系统时，先问“谁给最终 verdict”，再看代码规模。

## 研究预览的边界

AnTT 的 README 第一行写着：

> Research preview. Not maintained and not accepting contributions.

这句话对学习意味着三件事：

1. **钉住 commit**。本课固定 `3237c1496bb7566637d2bacf51c67d8c984d4e56` 和 `nightly-2026-08-15`。换 commit 后，错误文本、命令选项、库名字都可能变化。
2. **区分“文档说的”和“本机跑的”**。本课所有代码和输出都先在 `/data/rattle/antt/target/release` 的二进制上跑过；跑不了的 Rattle bootstrap 明确标“未实测”。
3. **不要把 research preview 当稳定产品**。如果行为与文档不符，以 `antt/docs`、源码和 `antt help` 为准，并记录 commit。

## 踩雷集锦

1. **错误直觉：AnTT 是“Lean 换皮”，所以 `Prop`、`by`、`match` 这些应该都有。**
   **正确认识**：AnTT 的相等性是路径类型 `≡`，命题是 `IsProp` 类型，没有 `Prop` 宇宙；没有 `by` 证明脚本，tactic 是有类型的项；pattern matching 编译成 eliminator。语法相似不代表语义相同。

2. **错误直觉：`antt check` 通过就说明“我证明了想要的定理”。**
   **正确认识**：`antt check` 保证核心项通过主内核的类型检查；elaborator 和 tactic 可能把你的文本解释成另一个陈述。重要定理要读 `antt print` 或 `antt-core --show` 打出的陈述，并检查 `antt report` 的 `trust`。

3. **错误直觉：`antt-core` 是“另一个完全独立的实现”，所以它通过就万无一失。**
   **正确认识**：`antt-core` 把 proved kernel 从 elaborator 和缓存中拆出来，但它仍依赖驱动、序列化、内存/大数库、Charon/Aeneas/Lean 内核以及未公开的定理。它是第二道检查，不是绝对保证。

4. **错误直觉：univalence 会破坏集合上的普通推理。**
   **正确认识**：AnTT 的 `ℕ`、`List` 等类型可以证明是 set；univalence 不会让你证明 `0 ≡ 1`。它改变的是“类型之间的等价可以产生路径”的计算内容，不是把集合压成点。

5. **错误直觉：小内核意味着整个 AnTT 很小、很好审计。**
   **正确认识**：主内核小，但 elaborator 很大（官方统计约 410,123 行），tactic、缓存、序列化、native extension 都在信任边界内。`antt report` 的 `trust` 和 `docs/overview.md` 的表格才是完整图景。

6. **错误直觉：Rattle 用 AnTT，所以 Rattle 的一切都已被证明。**
   **正确认识**：Rattle 的 `rattle` 可执行文件静态链接 AnTT，构建时没有检查所有证明；后端定理允许栈溢出，堆/栈耗尽仍可能 abort；bootstrap 的信任边界在 `rattle/bootstrap/README.md` 和 `docs/THREAT_MODEL.md` 里有明确说明。Part 5 会展开。

## 进阶：再往深一层

**两个内核的分工。** `antt check` 的 verdict 来自 `kernels/judge`。`kernels/proved` 是一个更慢的 proved kernel，`antt-core` 默认用它重新检查已完成项。官方文档说 proved kernel 的一致性定理是在 Lean 中证明的，但没有公开证明本身；它只覆盖内核规则，不覆盖驱动、内存、大数库和文件重写。Ch 25 会读 `docs/kernel/proved.md`、`docs/core-checker.md` 和 `docs/soundness-record.md`。

**缓存是 TCB 的一部分。** 默认情况下，AnTT 会信任缓存中未变化模块的 verdict；缓存目录的完整性（谁能写它）因此是 verdict 的一部分。`antt help` 明确说：只有你能接受其结果的用户/agent 才应共享缓存目录；交付前用空缓存或 `--no-cache`。Ch 26 会讲声明级缓存、early cutoff 和接口文件。

**`overflow-checks = true` 是正确性要求。** AnTT 的检查器里有计数器和大小计算；如果整数溢出回绕，可能把“超过限制”算成“通过”。官方 README 要求宿主在 release profile 里保留 `overflow-checks = true`，这不是性能选项。Ch 0 已经提到，Ch 25 会把它放进 TCB 讨论。

**Rattle bootstrap 没有在本机跑。** Rattle 全量 bootstrap 需要约 32 GiB 内存和 4–6 小时，本课不伪造构建结果。Part 5 用官方文档、源码阅读和小段 guided 示例解释契约、MIR 语义、后端定理和 bootstrap 流程。

## 动手练习

1. **跑通 Bag**：把本章 `Bag` 示例写进 `~/antt-scratch/src/Lib.antt`，运行 `antt check src`，记录退出码和声明计数。
2. **删掉 `unfolding sum`**：确认得到 `TypeMismatch`，把错误信息里的“expected type / this has type”抄下来，解释为什么 `refl` 不够。
3. **看 report**：运行 `antt report --no-cache src/Lib.antt`，用 Python 或 `jq` 提取 `verdict`、`trust`、每个声明的 `steps.elaboration` 和 `steps.kernel`。
4. **做一次空缓存复检**：`export ANTT_CACHE_DIR=$(mktemp -d)`，运行 `antt check src`，再运行 `antt-core --show scratch.total "$ANTT_CACHE_DIR"`，把 `--show` 的陈述和 `total` 的签名对照。
5. **读官方 overview**：打开 `/data/rattle/antt/docs/overview.md` 的 “What a verdict rests on” 和 “Beside other systems”，各写三句话总结：谁给 verdict、谁在 TCB 里、为什么行数不是全部。

验收标准：你能不看笔记画出 `源码 → elaborator → 核心项 → judge → 缓存 → antt-core` 的流程图，并说出每一步可能出什么错、哪些东西在 TCB 里。

## 本章重点整理

- AnTT 是面向大规模验证和 agent 编写的预测性 Cartesian cubical 证明助手；Rattle 用它的契约与证明层。
- `antt check` 的主内核是 `kernels/judge`；`antt-core` 用 `kernels/proved` 对已完成核心项做第二次检查。
- 定义默认 opaque；`unfolding` 是声明级的显式 opt-in，直接影响归一化和缓存。
- 没有可变 goal state；tactic 是有类型的项，由双向类型检查器检查。
- “检查通过”只说明核心项在规则下类型正确；重要定理要读陈述、看 `trust`、用空缓存和 `antt-core` 复检。
- AnTT 是 research preview，课程固定 commit 和 toolchain；Rattle 全量 bootstrap 不在本机跑，Part 5 以源码/文档阅读和 guided 示例为主。

## 自我检核

- [ ] 我能画出 `antt` 与 `antt-core` 的分工图，并说出 elaborator、主内核、proved kernel、缓存各自的位置。
- [ ] 我能解释为什么 AnTT 默认 opaque，以及删掉 `unfolding sum` 后 `total` 为什么失败。
- [ ] 我能说出至少三个 AnTT 与 Lean/Agda 的设计差异，并说明各自的代价。
- [ ] 我能解释 `antt report` 的 `trust` 字段和 `antt-core --show` 的输出各说明什么。
- [ ] 我能说出 research preview 对版本、文档和复现实验的要求。
- [ ] 我能列出至少四个 TCB 里的组件，而不只是“内核”。

## 延伸阅读

- **[AnTT README](https://github.com/anthropics/rattle/tree/main/antt)** — 读 “Features”、“Example” 和 “Trusted base” 三节。能学到：AnTT 的定位、Bag 例子、两个内核与 `antt-core` 的基本用法。前提：本章的流程图和 Ch 0 的构建。
- **[AnTT overview](https://github.com/anthropics/rattle/blob/main/antt/docs/overview.md)** — 读 “What AnTT has”、“What a verdict rests on”、“Beside other systems” 和 “Where to go next”。能学到：每个 verdict 依赖哪些代码、与 Lean/Agda/Verus 的对比口径、TCB 的边界。前提：知道 `antt check` 与 `antt-core` 的区别。
- **[Rattle README](https://github.com/anthropics/rattle/tree/main/rattle)** — 读 “How it works”、“Bootstrapping” 和 “Limitations”。能学到：Rattle 如何把契约变成证明义务、验证后端如何工作、bootstrap 的信任边界。前提：本章的 AnTT 全景；不需要先会写 Rattle。
- **[AnTT primer](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 §1 “What AnTT is, and what it lacks” 和 §8 “The worked files”。能学到：AnTT 与 Lean/Agda 的术语对照、官方示例项目结构。前提：Ch 0 的 scratch 项目。

这一章建立了全景；下一章我们回到编译器工程师最熟悉的语言：类型、项、求值和转换，看看它们如何变成 Curry–Howard 对应与证明检查。

→ [Ch 2 从编译器到证明助手：类型、项与 Curry–Howard](./02-from-compilers-to-proofs.md)
