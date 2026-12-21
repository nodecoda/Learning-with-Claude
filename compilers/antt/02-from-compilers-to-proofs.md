# Ch 2 — 从编译器到证明助手：类型、项与 Curry–Howard

> **目标**：把编译器里的类型检查、求值、IR 和转换检查映射到证明助手：理解 `t : A` 作为判断、Curry–Howard 对应、双向类型检查、归一化与定义相等，以及为什么证明助手必须拒绝非终止递归和非严格正 data。

> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，`antt` 已构建；Ubuntu 26.04.1 LTS x86_64。本章所有 AnTT 示例和输出均在本机实测。

## 为什么需要这个？

如果你写过编译器，下面这些词对你并不陌生：AST、类型检查、类型推导、IR、解释器、求值、优化、缓存。证明助手看起来像另一门数学语言，但它内部做的事情和编译器高度重叠：

- 把源文本解析成 AST；
- 做名字解析、隐式参数求解、类型检查；
- 把高层语法降成核心项（core terms）；
- 对核心项做归一化和转换检查；
- 缓存已经检查过的声明。

区别在于：普通编译器的类型系统通常只防止“把字符串当整数加”；证明助手的类型系统要防止“证明一个假命题”。这带来两个硬约束：

1. **类型可以依赖值**。`Vec A n` 的长度 `n` 出现在类型里，`n + m` 可以出现在命题里。类型检查器不只是比较类型名，还要比较类型里的项是否定义相等。
2. **证明项必须终止且不能循环**。如果允许 `loop : False` 这种无限制递归，类型检查器就会接受任何命题的“证明”，系统立刻不可靠。因此证明助手用结构递归、严格正性、覆盖检查等规则，把“所有定义都终止且保持一致性”变成类型检查的一部分。

这一章不急着背语法，而是先建立“编译器视角下的证明检查”模型。后面学 `data`、`Vec`、路径和 tactic 时，你会不断回到这个模型。

## 先建立直觉

先看普通编译器的一条流水线：

```
源程序
  │ parse
  ▼
AST
  │ resolve names / infer types
  ▼
typed AST
  │ lower
  ▼
IR
  │ evaluate / optimize
  ▼
机器码或解释结果
```

证明助手多了一个“判断”层：

```
证明文本
  │ parse + resolve + elaborate
  ▼
核心项 t       期望类型 A
  │
  ▼
kernel: 判断 t : A 是否成立
  │
  ├── 成立：接受
  └── 不成立：拒绝，给出 TypeMismatch 等错误
```

在证明助手里，**类型就是命题，项就是证明**。这不是比喻，而是 Curry–Howard 对应的字面含义：

| 逻辑 | 类型论 | AnTT 里的写法 |
|---|---|---|
| 命题 `A` | 类型 `A` | `A : Type 0` |
| `A` 的证明 | 类型 `A` 的项 | `p : A` |
| `A → B` | 函数类型 | `A → B` |
| `A ∧ B` | 积类型 / 记录 | `A × B`、`record` |
| `A ∨ B` | 和类型 | `A ⊎ B`（构造性）；`A ∨₁ B`（命题析取） |
| `True` | 单元素类型 | `Unit {0}`、`tt` |
| `False` | 空类型 | `⊥` |
| `∀ x : A. B x` | 依赖函数类型 | `(x : A) → B x` |
| `∃ x : A. B x` | 依赖对 / Σ 类型 | `(x : A) × B x` |
| `x = y` | 路径类型 | `x ≡ y` |
| “A 是命题” | 任意两个元素都有路径 | `IsProp A` |

注意最后两行：AnTT 的相等性不是 Lean 的 `Eq` 归纳类型，而是**路径类型**。`x ≡ y` 的项是一条从 `x` 到 `y` 的路径，也就是一个区间函数 `(i : 𝕀) → A`，在 `i = 0` 时是 `x`，在 `i = 1` 时是 `y`。Ch 10 会展开这个定义；这里先记住：`refl` 是常量路径，`sym` 和 `∙` 是路径的逆转与拼接。

## 第一组例子：类型就是规格

在 `~/antt-scratch/src/Lib.antt` 里写：

```antt
from std.Nat use zero, zero-add, ℕ, ◌+◌
from std.Path use refl, ◌≡◌

id : {A : Type 0} → A → A
id a = a

const : {A B : Type 0} → A → B → A
const a b = a

proj : {A B : Type 0} → A × B → A
proj p = p.0

right_zero : (n : ℕ) → n + zero ≡ n
right_zero n = refl

left_zero : (n : ℕ) → zero + n ≡ n
left_zero = zero-add
```

运行：

```sh
cd ~/antt-scratch
antt check --no-cache src
```

本机输出：

```
src/Lib.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `scratch`: 1 module(s), 5 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 5 declaration(s) admitted, 0 not, in 0.24 s
exit=0
```

逐条看：

- `id : {A : Type 0} → A → A` 是命题“对任意类型 A，A 蕴含 A”的证明。`{A : Type 0}` 是隐式参数：调用 `id` 时通常不用写 `A`，类型检查器从参数推断。`id a = a` 是恒等函数，也就是“A 的证明推出 A 的证明”。
- `const` 证明“A 推出 B 推出 A”。`const a b = a` 忽略第二个参数。这里 `A`、`B` 都是隐式参数。
- `proj` 证明“A 且 B 推出 A”。`A × B` 是二元积类型，`p.0` 取第一个分量。`p.1` 取第二个分量。
- `right_zero : (n : ℕ) → n + zero ≡ n`。`std.Nat` 的加法按第二个参数递归：`n + zero = n`，所以对任意 `n`，`n + zero` 直接计算为 `n`，`refl` 就能证明。
- `left_zero : (n : ℕ) → zero + n ≡ n`。`zero + n` 在 `n` 是变量时不会自动计算，因为 `+` 匹配的是第二个参数。这里直接使用标准库已经证明的 `zero-add`。

这五个声明分别对应“恒等命题”“蕴含的弱化”“合取消去”“右零元”“左零元”。它们都很短，但已经覆盖了函数类型、隐式参数、积类型、依赖函数和路径类型。

## 故意失败：为什么 `refl` 不能证明 `zero + n ≡ n`

把 `left_zero` 的两行改成下面，并把 `zero-add` 从 import 行去掉（否则会多出一条 unused 警告）：

```antt
wrong_left_zero : (n : ℕ) → zero + n ≡ n
wrong_left_zero n = refl
```

运行 `antt check --no-cache src`，本机输出：

```
src/Lib.antt: 4 declaration(s) admitted, 1 rejected, 0 with holes
antt-project.json: library `scratch`: 1 module(s) (1 with errors), 4 declaration(s) admitted, 1 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 1 with errors, 4 declaration(s) admitted, 1 not, in 0.25 s
src/Lib.antt:17:21: TypeMismatch: in `wrong_left_zero`: expected type `0 + n ≡ n`, but this has type `0 + n ≡ 0 + n`
  computed as far as they go, the two types are `Path ℕ (0 + n) n` (expected) and `Path ℕ (0 + n) (0 + n)` (found)
  `0 + n` computes no further: `◌+◌` matches on `n`
exit=1
```

这段错误信息很值得读：

1. `expected type` 是目标：`0 + n ≡ n`。
2. `this has type` 是 `refl` 的实际类型：`0 + n ≡ 0 + n`。
3. `computed as far as they go` 把两边写成 `Path ℕ (0 + n) n` 和 `Path ℕ (0 + n) (0 + n)`。
4. 最后一行说明为什么停住：`◌+◌` 匹配的是第二个参数，而第二个参数是变量 `n`，没有构造子可以匹配。

这正是“归一化”在证明助手里的角色：`refl` 证明的是**定义相等**（definitional equality），不是“数学上相等”。要让 `zero + n` 变成 `n`，需要归纳证明：

```antt
left_zero : (n : ℕ) → zero + n ≡ n
left_zero zero = refl
left_zero (suc n) = ap suc (left_zero n)
```

这里 `left_zero` 对 `n` 做结构递归：`zero` 分支直接 `refl`；`suc n` 分支把归纳假设 `left_zero n : zero + n ≡ n` 用 `ap suc` 提升为 `suc (zero + n) ≡ suc n`。`std.Nat.zero-add` 就是这个证明，所以我们直接复用它。

## 底层机制：check、synth 与转换

AnTT 的 elaborator 用**双向类型检查**（bidirectional type checking）。官方文档 `docs/elaborator/s4-bidirectional-rules.md` 把两个判断写成：

```
e ⇐ A    检查：在期望类型 A 下检查 e
e ⇒ A    综合：从 e 本身推导出类型 A
```

为什么需要两个方向？因为有些项没有足够信息自己带出类型：

- `λ x. x` 不知道 `x` 的类型，不能单独综合类型；但在期望类型 `A → A` 下可以检查。
- `(zero, zero)` 不知道两个分量分别是什么类型；在期望类型 `ℕ × ℕ` 下可以检查。
- `?` 是 hole，需要一个期望类型才能报告 goal。
- 数字 `0` 需要一个期望类型（比如 `ℕ`）才知道怎么展开。

相反，变量、函数应用、投影、构造子通常可以综合出类型。双向检查的典型规则是：

```
e ⇒ A'      A' ≡ A
---------------------  (mode switch)
e ⇐ A
```

也就是说，先综合出 `e` 的类型 `A'`，再检查 `A'` 和期望类型 `A` 是否**转换相等**（convertible）。转换检查会展开需要展开的定义，做 β/η 归约，比较两边的正规形；但 AnTT 默认 opaque，只有 `abbrev` 或 `unfolding` 打开的定义才会展开。

用编译器类比：

| 编译器概念 | AnTT 对应 |
|---|---|
| 类型检查 | elaborator 的 check/synth，加上 kernel 对核心项的类型检查 |
| 类型推导 | synth；隐式参数求解、实例查找、level 求解 |
| IR | 核心项（core terms），由 `antt print` 显示 |
| 常量折叠 / 求值 | 归一化、转换检查；由内核计算 |
| 优化 pass | tactic 综合证明项；但 tactic 不是改 IR 的 pass，而是有类型的项 |
| 终止性分析 | 结构递归检查、严格正性检查、覆盖检查 |
| 链接 | 模块导入、`use`/`from`、缓存中的 `.oantt` |

## 为什么证明助手要拒绝 `loop` 和 `Bad`

普通语言允许：

```text
loop() { loop(); }
```

因为运行时可能永远不返回，但类型系统不管。证明助手不行：如果 `loop : False` 能通过类型检查，那么 `False` 就有证明，整个逻辑不一致。AnTT 的两个检查可以在本地复现。

### 非结构递归

```antt
from std.Nat use ℕ

loop : ℕ → ℕ
loop n = loop n
```

运行 `antt check --no-cache src`，本机输出（节选）：

```
src/Lib.antt:4:10: NotStructural: in `loop`: write the pattern's own variable at the argument that gets smaller; ...
  the call `loop n` is not structural: at no argument is what it passes a proper part of that argument's own pattern ...
src/Lib.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

AnTT 要求递归调用在某个参数上传递“模式变量的真子项”。`loop n = loop n` 传的是同一个 `n`，不是子项，所以被拒绝。`double (suc n) = suc (suc (double n))` 里，递归调用传的是 `n`，它是 `suc n` 的子项，所以通过。

### 非严格正 data

```antt
data Bad : Type 0 where
  mk : (Bad → Bad) → Bad
```

本机输出：

```
src/Lib.antt:2:9: NotStrictlyPositive: a sort being declared may occur only as the target of a field, not to the left of an arrow inside one (strict positivity) (in `Bad`)
src/Lib.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

`Bad` 出现在构造子字段 `(Bad → Bad)` 的箭头左边。严格正性要求被声明类型只能出现在字段的目标位置（右边），不能出现在函数参数的负数位置。否则可以通过自指构造出悖论（类似 Curry 悖论）。这条检查不是“风格建议”，而是保持一致性的一部分。

AnTT 的内核本身不带终止性/正性/覆盖检查器：elaborator 把递归编译成 eliminator，把 data 编译成带 eliminator 的声明；内核检查这些核心项。官方 `docs/overview.md` 说：“Neither kernel has a checker of termination, positivity or coverage: functions arrive as eliminators, and the grammar of signatures allows strictly positive data alone.” 这句话很重要：**elaborator 负责把源码变成合法的 eliminator，内核负责检查结果**。如果 elaborator 有 bug，可能改变你证明的陈述；但内核仍然只接受它规则内的核心项。

## 路径相等与定义相等

普通编译器里的“相等”通常是语法相等或类型相等。证明助手里有两种相等要区分：

1. **定义相等（definitional equality）**：两个项在归一化后相同，例如 `n + zero` 和 `n`，`(λ x. x) a` 和 `a`。`refl` 直接证明定义相等。
2. **路径相等（propositional equality）**：类型 `x ≡ y` 的一个项。它可能不是 `refl`，而是由 `sym`、`∙`、`ap`、归纳假设等构造出来的路径。

`right_zero n = refl` 能用，是因为 `n + zero` 和 `n` 定义相等。`left_zero` 不能用 `refl`，因为 `zero + n` 和 `n` 不定义相等；它需要归纳证明，得到一个非 `refl` 的路径项。`std.Path` 里的 `sym`、`∙`、`ap`、`subst`、`fun_ext` 都是普通定义，它们的类型也是路径类型。

这也解释了为什么 AnTT 没有 `Prop` 宇宙：命题就是类型，“A 是命题”写成 `IsProp A`，意思是“任意两个 `A` 的元素之间都有路径”。Ch 11 会讲 `IsProp`、`IsSet` 和截断。

## 编译器视角的对照表

| 问题 | 普通编译器 | AnTT 证明助手 |
|---|---|---|
| 源文本到 IR | parser + lowerer | parser + elaborator + tactic |
| 类型检查 | 检查表达式类型 | check/synth + 内核转换检查 |
| 类型依赖值 | 少见（依赖类型语言除外） | 核心能力：`Vec A n`、`n + m` 出现在类型里 |
| 求值 | 运行时或常量折叠 | 归一化用于转换检查；`antt nf` 可观察 |
| 非终止 | 允许（可能不返回） | 拒绝，除非结构递归 / 良基递归 / fuel |
| 自引用类型 | 允许（可能不安全） | 严格正性检查 |
| 相等性 | 通常只有类型相等 | 定义相等 + 路径相等 |
| 错误信息 | 类型不匹配 | `TypeMismatch`、`unsolved ?k`、`CannotInfer`、`NotStructural` 等 |
| 信任边界 | 编译器 + 运行时 | elaborator + tactic + 内核 + 缓存 + native ext + 宿主 |

## 踩雷集锦

1. **错误直觉：`refl` 能证明任何数学上相等的式子。**
   **正确认识**：`refl` 只证明定义相等。`zero + n` 在 `n` 是变量时卡住，必须用归纳证明 `zero-add`。定义默认 opaque 时，连 `double zero ≡ zero` 也需要 `unfolding double`。

2. **错误直觉：`antt check` 通过就说明 elaborator 把文本解释成了我想要的命题。**
   **正确认识**：内核只检查核心项的类型；elaborator 和 tactic 决定“文本对应哪个核心项”。重要定理要读 `antt print` / `antt-core --show` 的陈述。官方文档明确说：“A fault in the elaborator or a tactic cannot get an ill-typed term past a sound kernel, but it can change which statement is proved.”

3. **错误直觉：`λ x. x` 这种项应该能自己推导出类型。**
   **正确认识**：无类型 binder 的 λ 不能综合类型，只能检查。AnTT 会报 `CannotInfer`，要求给签名或 typed `let`。这就是双向类型检查的“check 方向”存在的原因。

4. **错误直觉：递归只要“看起来会停”就行。**
   **正确认识**：AnTT 检查结构递归：递归调用必须传某个模式变量的真子项。`loop n = loop n` 被 `NotStructural` 拒绝；更一般的递归需要 `elim`、良基递归或 fuel。

5. **错误直觉：data 类型可以随便自引用。**
   **正确认识**：严格正性要求被声明类型不能出现在字段的箭头左边。`mk : (Bad → Bad) → Bad` 被 `NotStrictlyPositive` 拒绝。这是保持逻辑一致性的条件。

6. **错误直觉：`Type 0` 就是 `Prop`。**
   **正确认识**：AnTT 没有 `Prop` 宇宙；`Type 0` 是普通类型宇宙，“是命题”由 `IsProp A` 表达。`A : Type 0` 只说明 `A` 是一个小类型，不说明它至多有一个元素。

## 进阶：再往深一层

**判断与上下文。** 官方 `docs/kernel/theory.md` 把理论写成判断形式：`Γ ⊢ t : A`、`Γ ⊢ t = t' : A`、`Γ ⊢ A = B` 等。上下文 `Γ` 里有变量、定义、维度、cofibration 变量和无名证明。内核检查的是这些判断，不是源文本。理解这一点后，很多错误就能定位：是名字解析失败（`Scope`），是隐式参数没确定（`unsolved ?k`），是检查方向缺类型（`CannotInfer`），还是类型不转换（`TypeMismatch`）。

**内核没有 metavariable。** `antt-elab` 用 metavariable 表示待求解的隐式参数、hole 和 tactic 产生的空白；但在把核心项交给内核前，elaborator 必须把这些空白解决掉。`kernels/judge` 不接受 metavariable，只接受完成的核心项。这个分工让内核保持小，也让“hole 没解决”成为 elaborator 层的错误。

**Predicative universes。** AnTT 的宇宙是预测性的：`Type ℓ : Type (ℓ + 1)`，没有 `Type : Type`。这避免了 Girard 悖论。`Type 0` 是最小的宇宙，`Type ℓ` 可以带 level 参数；Ch 4 会讲 `{ℓ}` 和 level 约束。

**为什么没有 `Prop` 也可能做证明工程？** 因为 `IsProp A` 是一个普通类型，`IsSet A` 也是。证明无关性不是靠宇宙，而是靠类型上的路径结构。Ch 11 会看到 `IsProp` 如何让截断消去、`Σ` 子类型和集合性质工作。

## 动手练习

1. **写三个逻辑组合子**：在 scratch 项目里写 `id`、`const`、`proj`，用 `antt check src` 确认通过；再写 `swap : {A B : Type 0} → A × B → B × A`，自己实现。
2. **区分两种零元**：分别证明 `(n : ℕ) → n + zero ≡ n` 和 `(n : ℕ) → zero + n ≡ n`。第一个用 `refl`，第二个用 `zero-add` 或自己写归纳。
3. **故意让 `refl` 失败**：把第二个证明改成 `refl`，记录 `TypeMismatch` 的 `expected type`、`this has type` 和“computes no further”那一行。
4. **触发两个终止性/正性错误**：分别写 `loop n = loop n` 和 `data Bad where mk : (Bad → Bad) → Bad`，记录错误 kind 和 exit status。
5. **看核心项**：对 `right_zero` 运行 `antt print --no-cache src/Lib.antt right_zero`，观察 `λ n. refl` 如何变成核心项。

验收标准：你能用自己的话解释“为什么 `refl` 对 `right_zero` 有效、对 `left_zero` 无效”，并能说出 `check`/`synth`、`TypeMismatch`、`NotStructural`、`NotStrictlyPositive` 分别发生在哪一层。

## 本章重点整理

- Curry–Howard 对应：类型是命题，项是证明；函数类型对应蕴含，积/和类型对应合取/析取，依赖函数/Σ 对应全称/存在。
- AnTT 的相等性是路径类型 `≡`；`refl` 证明定义相等，归纳证明构造非平凡路径。
- elaborator 用双向检查（`e ⇐ A` / `e ⇒ A`）和转换检查；内核只检查完成的核心项，不接受 metavariable。
- 证明助手必须拒绝非终止递归和非严格正 data；AnTT 用结构递归、`elim`、严格正性检查来维持一致性。
- 普通编译器的“类型检查通过”和证明助手的“命题被证明”不是同一件事；后者还要求陈述正确、TCB 可信。

## 自我检核

- [ ] 我能把 `A → B`、`A × B`、`A ⊎ B`、`(x : A) → B x`、`(x : A) × B x`、`x ≡ y` 分别对应到逻辑概念。
- [ ] 我能解释 check 和 synth 的区别，并说出为什么无类型 λ 需要期望类型。
- [ ] 我能解释 `refl` 为什么能证明 `n + zero ≡ n`，但不能证明 `zero + n ≡ n`。
- [ ] 我能说出 `NotStructural` 和 `NotStrictlyPositive` 各自防止什么问题。
- [ ] 我能区分定义相等和路径相等，并知道 `antt nf` 能看到什么。
- [ ] 我能说出 elaborator 和 kernel 的分工，以及为什么内核没有 metavariable。

## 延伸阅读

- **[AnTT primer §1](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 “What AnTT is, and what it lacks” 和 §5 “Paths, propositions, sets”。能学到：AnTT 与 Lean/Agda 的术语对照、路径相等的基本词汇。前提：本章的 Curry–Howard 表。
- **[AnTT overview](https://github.com/anthropics/rattle/blob/main/antt/docs/overview.md)** — 读 “What a verdict rests on”。能学到：elaborator、内核、tactic、缓存各自在信任边界中的位置。前提：知道 `antt check` 的基本流程。
- **[AnTT elaborator: bidirectional rules](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/s4-bidirectional-rules.md)** — 读 §4.1 “Judgments, context, and the discipline” 和 §4.1.3 “The mode switch”。能学到：check/synth 的精确规则、为什么有些项只能检查。前提：本章的双向检查直觉。
- **[AnTT kernel: judge](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/judge.md)** — 读 “What a yes rests on” 和 “The devices”。能学到：内核检查什么、信任什么、为什么没有 metavariable。前提：本章的内核/elaborator 分工。
- **[Theorem Proving in Lean 4](https://lean-lang.org/theorem_proving_in_lean4/)** — 读 “Introduction” 和 “Dependent Type Theory” 两章。能学到：另一套依赖类型证明助手的 Curry–Howard 讲法，便于横向比较。前提：本章的基本概念；不需要会 Lean。

下一章进入日常证明工作流：hole、probe、goal、错误分类和退出码。你会看到 AnTT 如何把“我不知道下一步写什么”变成一条可执行的反馈循环。

→ [Ch 3 证明工作流：hole、probe、goal 与错误](./03-proof-workflow.md)
