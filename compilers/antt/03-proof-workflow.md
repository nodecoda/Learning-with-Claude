# Ch 3 — 证明工作流：hole、probe、goal 与错误

> **目标**：掌握 AnTT 的日常证明循环：用 `?` / `?h` / `{! e !}` 留洞和探测，读懂 goal block 的上下文、目标、计算形式与边界，使用 `antt info` / `type` / `nf` / `report`，并根据错误 kind 和退出码判断下一步。

> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，`antt` 已构建；Ubuntu 26.04.1 LTS x86_64。本章所有示例和输出均在本机实测；官方 `docs/primer/` 项目也在本机运行。

## 为什么需要这个？

写证明时最常见的状态不是“我知道完整证明”，而是“我知道下一步要做什么，但不知道精确的项怎么写”。AnTT 的工作流围绕这个状态设计：

1. 在还没想清楚的地方放一个 hole；
2. 用 `antt check --allow-holes` 让检查器打印上下文和目标；
3. 用 probe `{! e !}` 试一个候选，检查器告诉你它为什么 fit 或不 fit；
4. 用 `antt info` 查某个位置的类型、定义和隐式参数；
5. 用 `antt type` / `antt nf` 看一个声明的类型或正规形；
6. 用 `antt report` 看整个检查过程的 JSON，包括 goal、错误和步骤；
7. 填完 hole 后，用 plain `antt check` 作为收尾门槛。

这套循环替代了传统证明助手的“交互式 goal state”。AnTT 没有可变的全局 goal 栈；每次 `antt check` 都从源码重新 elaborate，hole 只是带期望类型的占位符。好处是检查过程可缓存、可并行、可重复；代价是你需要习惯“改文件 → 运行命令 → 读输出”的循环，而不是在 REPL 里逐条执行 tactic。

## 先建立直觉

把一次证明编辑想成编译器里的“错误恢复 + 类型洞”：

```
你写的源码
   │
   ├── 有 hole ?
   │      │
   │      ▼
   │   antt check --allow-holes
   │      │
   │      ├── 打印 goal：上下文 + ⊢ 目标 + computed/unfolded
   │      ├── 打印 probe 的诊断
   │      └── 用签名接纳带洞声明，让下游还能检查
   │
   ├── 填完 hole
   │      │
   │      ▼
   │   antt check src
   │      │
   │      ├── exit 0：全部接纳
   │      └── exit 1/2/3：拒绝 / 调用错误 / 限制
```

三种占位符不要混淆：

| 写法 | 含义 | 是否报告 goal | 用途 |
|---|---|---|---|
| `?` | 匿名 hole | 裸 `name = ?` 不打印 goal block；有 binder 或上下文时会打印 | 快速留洞 |
| `?h` | 命名 hole | 打印 `goal ?h in ...` | 在一个声明里区分多个洞 |
| `{! e !}` | probe：带候选的 hole | 打印 goal；如果 `e` 不 fit，打印原因 | 试一个项是否类型正确 |
| `_` | 让 AnTT 推断的空白 | 不报告 goal；只在无法确定时报错 | 隐式参数、类型位置 |

`?` 是真正的 hole，会被 `--allow-holes` 按签名接纳；`_` 不是 hole，它是“请帮我推断”，推不出来就是 `unsolved ?k` 或 `CannotInfer`。

## 最小实验：裸洞、命名洞和 probe

在 `~/antt-scratch/src/Lib.antt` 写：

```antt
from std.Nat use zero, suc, ℕ
from std.Path use refl, ◌≡◌

double : ℕ → ℕ
double zero = zero
double (suc n) = suc (suc (double n))

step1 : double (suc zero) ≡ suc (suc zero)
unfolding double
step1 = ?

step2 : double (suc zero) ≡ suc (suc zero)
unfolding double
step2 = ?h

step3 : double (suc zero) ≡ suc (suc zero)
unfolding double
step3 = {! refl !}

step4 : double (suc zero) ≡ suc (suc zero)
unfolding double
step4 = {! zero !}
```

运行：

```sh
antt check --no-cache --allow-holes src/Lib.antt
```

本机输出（节选）：

```
src/Lib.antt:14:9: goal ?h in `step2`
    unfolding double
  ⊢ double 1 ≡ 2  (computed: ◌≡◌ {A = ℕ} 2 2)
src/Lib.antt:18:9: goal ? in `step3`
    unfolding double
  ⊢ double 1 ≡ 2  (computed: ◌≡◌ {A = ℕ} 2 2)
src/Lib.antt:22:9: goal ? in `step4`
    unfolding double
  ⊢ double 1 ≡ 2  (computed: ◌≡◌ {A = ℕ} 2 2)
  the term in the hole does not fit: `zero` is a point constructor of `ℕ` and is checked against a path (extension) type: for the constant path write `λ _. zero` (applied to its fields)
src/Lib.antt: 1 declaration is a bare `name = ?` (line 10): no goal block ...
src/Lib.antt: 1 declaration(s) admitted, 0 rejected, 4 with holes (admitted by their signatures: --allow-holes)
exit=0
```

逐条读：

- `step1 = ?` 是裸洞，不打印 goal block。AnTT 明确提示：裸 `name = ?` 不会打印 goal block；要看它，写成 `?h` 或把 binder 写出来。`antt report` 里仍有这个 goal。
- `step2 = ?h` 打印 `goal ?h in step2`。上下文里有 `unfolding double`；目标是 `double 1 ≡ 2`；`(computed: ...)` 是计算后的形式 `2 ≡ 2`。这说明 `double 1` 已经归约到 `2`，`refl` 就能填。
- `step3 = {! refl !}` 是一个 fit 的 probe：检查器只打印 goal，没有额外错误。你可以删掉花括号，留下 `refl`。
- `step4 = {! zero !}` 是不 fit 的 probe：`zero` 是 `ℕ` 的点构造子，却被检查成路径（extension）类型。错误信息还给了修法：常量路径写 `λ _. zero`。
- 最后一行说 `4 with holes` 且 `exit=0`：因为 `--allow-holes` 用签名接纳了带洞声明。这**不是**证明完成；plain `antt check` 会拒绝。

## 官方示例：goal 里的上下文、路径边界与元变量

`/data/rattle/antt/docs/primer/` 是一个完整的小项目，里面的 `src/Holes.antt` 故意留了多个洞。运行：

```sh
cd /data/rattle/antt/docs/primer
antt check --no-cache --allow-holes src/Holes.antt
```

本机输出：

```
src/Holes.antt:11:26: goal ? in `unit_right₁`
    A : Type ℓ
    ◌⊓◌ : A → A → A
    𝓜 : IsMeet A ◌⊓◌
    u : A
    hu : IsUnit ◌⊓◌ u
    a : A
  ⊢ a ⊓ u ≡ a
src/Holes.antt:15:39: goal ?rest in `unit_right₂`
    A : Type ℓ
    ◌⊓◌ : A → A → A
    𝓜 : IsMeet A ◌⊓◌
    u : A
    hu : IsUnit ◌⊓◌ u
    a : A
  ⊢ u ⊓ a ≡ a
src/Holes.antt:19:49: goal ? in `unit_right₃`
    A : Type ℓ
    ◌⊓◌ : A → A → A
    𝓜 : IsMeet A ◌⊓◌
    u : A
    hu : IsUnit ◌⊓◌ u
    a : A
  ⊢ u ⊓ a ≡ a
  the term in the hole does not fit: expected type `u ⊓ a ≡ ?7 A ◌⊓◌ 𝓜 u hu a`, but this has type `u ⊓ u ≡ u` — here `?7` is the implicit argument {c} of `◌∙◌` (introduced at 19:36)
src/Holes.antt: 1 declaration(s) admitted, 0 rejected, 3 with holes (admitted by their signatures: --allow-holes)
exit=0
```

这个输出展示了 goal 的几个部分：

- **位置**：`src/Holes.antt:11:26`，文件、行、列。
- **goal 名称与声明**：`goal ? in unit_right₁`，或 `goal ?rest in unit_right₂`。
- **上下文**：每个 binder 一行，按依赖顺序排列。`A : Type ℓ` 在前，`◌⊓◌`、`𝓜`、`u`、`hu`、`a` 依次在后。
- **`unfolding` 行**：如果声明有 `unfolding`，它显示在上下文里，例如上一节的 `unfolding double`。
- **`⊢` 目标**：这里是 `a ⊓ u ≡ a`。
- **`(computed: ...)`**：目标按子句计算后的形式；如果有 `(unfolded: ...)`，表示没有子句触发时的正规形（打开可展开定义后）。
- **`?7` 元变量**：在 `unit_right₃` 的 probe 里，`?7` 是 `◌∙◌` 的隐式参数 `{c}`，尚未确定。它不是你可以直接粘贴的 hole；错误信息会解释它是谁的隐式参数。

再看一个路径边界例子。写：

```antt
from std.Nat use zero, suc, ℕ
from std.Path use ◌≡◌

bad_path : zero ≡ suc zero
bad_path = λ i. {! zero !}
```

运行 `antt check --no-cache --allow-holes src/Lib.antt`，本机输出：

```
src/Lib.antt:5:17: goal ? in `bad_path`
    i : 𝕀
    boundary i = 0 ↦ 0 | i = 1 ↦ 1
  ⊢ ℕ
  the term in the hole does not fit: on the face `i = 1` this λ's body is `0`, but the extension (path) type requires `1` there
  accepted for now, checked again when this hole is filled: `λ i. {! zero !}`
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 1 with holes (admitted by their signatures: --allow-holes)
exit=0
```

这里出现了 `boundary i = 0 ↦ 0 | i = 1 ↦ 1`。它告诉你：这是一个路径，左端必须是 `0`，右端必须是 `1`；洞里的 `zero` 在 `i = 1` 的面上不等于 `1`，所以不 fit。路径的边界不是普通的等式假设，而是 extension type 的 face 约束；Ch 12–13 会系统讲。

## 用 plain `antt check` 收尾

去掉 `--allow-holes`，再检查官方 `Holes.antt`：

```sh
cd /data/rattle/antt/docs/primer
antt check --no-cache src/Holes.antt
```

本机输出（节选）：

```
src/Holes.antt:23:10: DependsOnUnadmitted: 1 declaration that depends on `unit_right₁`, which has holes, was not checked: unit_right_twice
src/Holes.antt: 0 declaration(s) admitted, 1 rejected, 3 with holes
exit=1
```

这次 `exit=1`。`unit_right_twice` 依赖带洞的 `unit_right₁`，所以被拒绝。注意：plain check 仍然会显示 hole 的 goal，但不会把带洞声明当作完成。`--allow-holes` 是工作模式，plain `antt check` 是完成门槛；Ch 0 已经强调过，这里在错误分类里再确认一次。

## 五个日常命令

### `antt info`：这个位置是什么？

对 `Holes.antt` 的洞位置运行：

```sh
cd /data/rattle/antt/docs/primer
antt info --no-cache src/Holes.antt:11:26
```

本机输出：

```
src/Holes.antt:11:26: hole `?`
  type:        ⊢ a ⊓ u ≡ a
  context:     A : Type ℓ
  context:     ◌⊓◌ : A → A → A
  context:     𝓜 : IsMeet A ◌⊓◌
  context:     u : A
  context:     hu : IsUnit ◌⊓◌ u
  context:     a : A
src/Holes.antt:11:26: Goal: ⊢ a ⊓ u ≡ a
  (elsewhere in the file: 0 more errors or warnings, 2 goals or notes; antt check --allow-holes src/Holes.antt lists the errors, antt report everything)
exit=0
```

`antt info` 可以指向 hole、声明、注释、隐式参数位置等。对声明位置 `src/Toy.antt:36:5`，它会显示定义名、类型、定义位置，以及该声明里所有隐式参数的求解结果。`antt info FILE:L:C-L:C` 还可以查一段范围的类型。

### `antt type`：声明的类型

```sh
cd /data/rattle/antt/docs/primer
antt type --no-cache src/Toy.antt iter_idem
```

本机输出：

```
src/Toy.antt: note: this print is for another file, or a place outside every `mod` block. ...
{A : Type ℓ} → (◌⊓◌ : A → A → A) → IsMeet A ◌⊓◌ → (n : ℕ) → (a : A) → iter ◌⊓◌ n a ≡ a
```

注意：`antt type` 对一个 data 类型或构造子可能提示用 `antt print`；对普通定义，它打印的是外部视角的完整类型，包含 section 参数。

### `antt nf`：正规形

```sh
cd /data/rattle/antt/docs/primer
antt nf --no-cache src/Toy.antt hi_unit
```

本机输出：

```
src/Toy.antt: note: proofs are not computed, so their calls are left as written; `--proofs` computes them
λ a. refl {A = Tri} {a = hi ⊓ᵗ a}
```

`antt nf` 把定义展开并计算到正规形。默认不计算 proof 位置（避免把大证明项展开）；加 `--proofs` 会计算它们。`hi_unit` 是一个证明，所以这里看到的是 `λ a. refl ...`，而不是把 `refl` 继续展开。

### `antt report`：把检查看成 JSON

```sh
cd /data/rattle/antt/docs/primer
antt report --no-cache src/Holes.antt
```

本机 JSON 很大；你可以用 Python 取字段：

```sh
antt report --no-cache src/Holes.antt | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("verdict:", d["verdict"])
print("trust:", d["trust"])
for x in d["declarations"]:
    print(x["name"], x["status"], "goals:", len(x["goals"]), "errors:", len(x["errors"]))
'
```

本机输出（节选）：

```
verdict: rejected:user
trust: {'assumed': [], 'clean': True, 'native_extensions': [], 'on_trust': [], 'on_trust_elsewhere': 0}
unit_right₁ has-holes goals: 1 errors: 0
unit_right₂ has-holes goals: 1 errors: 0
unit_right₃ has-holes goals: 1 errors: 0
unit_right_twice skipped goals: 0 errors: 1
```

`antt report` 适合做三件事：统计每个声明的 steps、检查 goal/error 的结构化内容、审计 `trust`（缓存、axiom、native extension、hole 等）。Ch 21 会用它做性能分析。

### `antt print`：看核心项

```sh
cd /data/rattle/antt/docs/primer
antt print --no-cache src/Toy.antt hi_unit
```

本机输出（节选）：

```
symbol "toy.Toy.@{◌⊓ᵗ◌}" ≤ ⊤

symbol "toy.Toy.@{hi_unit}" ≤ Υ "toy.Toy.@{◌⊓ᵗ◌}"

"toy.Toy.hi_unit.@unfolding" : [Υ "toy.Toy.@{◌⊓ᵗ◌}"] → "toy.Toy.IsUnit" {0} "toy.Toy.Tri" "toy.Toy.◌⊓ᵗ◌" "toy.Toy.hi"
"toy.Toy.hi_unit.@unfolding" = λ [Υ "toy.Toy.@{◌⊓ᵗ◌}"]. λ a. "std.Path.refl" {0} "toy.Toy.Tri" ("toy.Toy.◌⊓ᵗ◌" "toy.Toy.hi" a)

sealed "toy.Toy.hi_unit" : Sub ("toy.Toy.IsUnit" {0} "toy.Toy.Tri" "toy.Toy.◌⊓ᵗ◌" "toy.Toy.hi") [Υ "toy.Toy.@{hi_unit}" ↦ "toy.Toy.hi_unit.@unfolding" *]
```

`antt print` 显示的是核心项，名字带完整模块路径。它和 `antt nf` 不同：`print` 看“elaborator 写出了什么项”，`nf` 看“这个项归一化成什么”。

## 错误分类与退出码

### 常见错误 kind

| Kind | 典型原因 | 下一步 |
|---|---|---|
| `TypeMismatch` | 期望类型和实际类型不转换相等 | 看 `expected type` / `this has type`；检查 `unfolding`、路径方向、参数顺序 |
| `unsolved ?k` | 隐式参数或 level 没被确定 | 按提示写 `f {x = e}` 或把参数改成显式 |
| `ImplicitNotDetermined` | 签名无法决定某个隐式参数 | 在签名或调用处写出来 |
| `ImplicitRequired` | 缺少实例参数，或有两个 fit | 写 `f ⦃o = e⦄` |
| `CannotInfer` | 无类型 λ、tuple、`elim`、tactic 调用、数字或 hole 没有期望类型 | 给签名或 typed `let` |
| `Scope` | 名字不在作用域 | 看提示的 `use` 行；检查拼写和 `pub` |
| `Parse` / `Layout` | 语法或缩进错误 | 修语法；整个文件都不会被接纳 |
| `DependsOnUnadmitted` | 依赖了带洞或被拒绝的声明 | 先修依赖 |
| `NotStructural` | 递归调用没有在参数上传真子项 | 改结构递归、`elim`、良基递归或 fuel |
| `NotStrictlyPositive` | data 出现在字段箭头左边 | 改 data 的递归位置 |
| `ResourceLimit` | 超过 step / memory / stack 限制 | 看 `antt report`、加引理、调整 `--step-limit` |
| `RewriteNoOccurrence` | `rw` 找不到要重写的位置 | 检查方向、模式和目标形式 |

### 实测：`Scope`、`CannotInfer` 和 `unsolved ?0`

写一个包含三种错误的文件：

```antt
from std.Nat use zero, suc, ℕ
from std.Path use refl, ◌≡◌

bad_scope : ℕ
bad_scope = nope

bad_infer : ℕ
bad_infer = (λ x. x) zero

mystery : {A : Type 0} → ℕ
mystery = zero

bad : ℕ
bad = mystery
```

运行 `antt check --no-cache src`，本机输出：

```
src/Lib.antt:5:13: Scope: `nope` is not in scope (in `bad_scope`)
src/Lib.antt:8:14: CannotInfer: in `bad_infer`: use a typed `let`, or give the enclosing definition a signature — a λ needs a type here
  it can state its own only if each binder is a name with a type, `λ (x : A). …`, and neither a binder nor the body is a dimension, a cofibration or a proof of one
src/Lib.antt:12:7: unsolved ?0 in `bad`: the implicit argument {A} of `mystery` was not determined
  to decide it, write: mystery {A = ▢} with ▢ : Type 0
  note: the signature of `mystery` does not determine `{A}`, so a use may have to write it
  ⊢ ?0 : Type 0
src/Lib.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes, 1 with undetermined implicits
exit=1
```

三种错误对应三个不同层：

- `Scope`：名字解析失败，elaborator 找不到 `nope`。
- `CannotInfer`：双向检查的 synth 方向没有足够信息给无类型 λ。
- `unsolved ?0`：隐式参数 `{A}` 没有被任何参数或结果决定；错误信息直接给出 `mystery {A = ▢}` 的写法。

### 实测：`ResourceLimit` 与 exit 3

在官方 primer 项目里，用极小的 step limit：

```sh
cd /data/rattle/antt/docs/primer
antt check --no-cache --step-limit 1 src/Toy.antt
```

本机输出（节选）：

```
src/Toy.antt:13:12: ResourceLimit: in `IsMeet`: in its elaboration ... stopped at the step limit (1 steps a task, where the default is 50000000); `--step-limit N` sets the step limit ...
src/Toy.antt:23:14: ResourceLimit: in `IsUnit`: ...
src/Toy.antt: 0 declaration(s) admitted, ...
exit=3
```

注意退出码是 3，不是 1。`ResourceLimit` 表示“检查器没能判断”，不是“证明错了”。可能的原因包括：step 限制太小、term 太大、归一化卡在某个大计算、需要拆引理。Ch 21 会讲如何定位和修复。

### 退出码表

| 退出码 | 含义 | 本章实测例子 |
|---|---|---|
| 0 | 所有声明被接纳，且没有 hole / 错误 | `antt check --allow-holes src/Holes.antt`；plain `antt check src` 通过时 |
| 1 | 至少一个声明被拒绝，或存在 hole / 未决隐式 | plain `antt check src/Holes.antt` 的 `DependsOnUnadmitted`；`TypeMismatch` |
| 2 | 调用方式错误、文件读不到、`NoModule` | `antt check /tmp/nope.antt` 输出 `cannot read ...` |
| 3 | 检查器无法判断：超过 step / memory / stack 限制 | `--step-limit 1` 的 `ResourceLimit` |

`antt check --allow-holes` 在有 hole 时可以是 0，但 `antt-core` 会把 hole 当作没有证明的项，默认拒绝。交付前必须用 plain `antt check` 和空缓存 `antt-core`。

## 工作流：小步、命名洞、让检查器告诉你类型

官方 primer §7 的建议可以总结成五条：

1. **不要先规划整份文件再检查**。每次只写你能看到下一步的证明，在不确定的子项放 `?h₁`、`?h₂`。
2. **先写带 binder 的子句形式**。`foo = ?` 不打印 goal block；写 `foo {a} {b} h = ?`，把隐式参数也绑出来，才能看到完整上下文。
3. **用 probe 试候选**。`{! candidate !}` 会告诉你 candidate 的类型和期望类型的差异。
4. **从外向内构造项**。先写 `rw e ?`，看重写后的 goal；先写 `record { f = ?; g = ? }`，让每个字段的 goal 单独出现。
5. **按组检查**。填一组相关洞，运行一次检查，读全部 goal 和错误；不要每改一个字符就跑一次。

还有一个实用习惯：**用 `antt info` 查名字，而不是猜**。`antt info FILE:LINE:COL` 能显示某个位置的类型、定义和隐式参数；`antt type FILE NAME` 显示声明的外部类型；`antt nf FILE NAME` 显示正规形。名字不在作用域时，`Scope` 错误会给出可能的 `use` 行。

## 踩雷集锦

1. **错误直觉：`name = ?` 会打印 goal block。**
   **正确认识**：裸 `name = ?` 不打印；要写 `name = ?h`，或者把 binder 写出来 `name x y = ?`。`antt report` 里仍然有 goal。

2. **错误直觉：`--allow-holes` exit 0 表示证明完成。**
   **正确认识**：它只是用签名接纳带洞声明，让下游检查继续。plain `antt check` 才会拒绝 hole；`antt-core` 也会把 hole 当作无证明项。

3. **错误直觉：goal 里的 `?7` 是一个可以粘贴的 hole。**
   **正确认识**：`?7` 是 elaborator 的 metavariable，表示尚未确定的隐式参数或 level。错误信息会说明它是谁的隐式参数；你要写的是 `{x = e}` 或让参数决定它。

4. **错误直觉：`antt check FILE` 和 `antt check src` 是一回事。**
   **正确认识**：`antt check FILE` 只检查该文件和它 `use` 的模块，不检查未引用的子模块，也不给该文件写完整 `.oantt`。整库检查用 `antt check src`。

5. **错误直觉：`ResourceLimit` 说明证明是错的。**
   **正确认识**：退出码 3 表示“无法判断”。可能是 step limit 太小，也可能是项太大、归一化卡住。先看 `antt report` 的 steps，再决定加引理、调整 limit 或改写证明。

6. **错误直觉：`antt info` 指向任何行都能给出有用信息。**
   **正确认识**：指向注释会得到 `comment ...`；指向声明会得到定义/类型；指向 hole 会得到 goal；指向表达式范围会得到该表达式的类型。位置不对，输出就不是你以为的东西。

7. **错误直觉：`antt nf` 会计算 proof 项。**
   **正确认识**：默认不计算 proof 位置，会留下 `refl` 等调用；需要时加 `--proofs`。

## 进阶：再往深一层

**goal 的打印规则。** 官方 `docs/primer-goals.md` §2.3 说明了 goal 的完整格式：

- 上下文按依赖顺序打印，但每个 binder 放在它类型所依赖的 binder 之后；
- `(computed: ...)` 是把调用按子句计算后的类型；
- `(unfolded: ...)` 是在没有子句触发时，打开可展开定义后的正规形；
- `(not in scope)` 表示这个 binder 在你的子句里没有绑定，不能直接写名字；
- `boundary i = 0 ↦ ... | i = 1 ↦ ...` 是路径/extension type 的端点约束；
- 长 goal 会按形状分行：`A →` 要 λ，`×` 要 tuple，`...` 表示省略。

**`--goals` 与输出过滤。** `antt check --goals` 会在项目级检查中显示 goal；`TERM=dumb` 关闭进度行；`antt report` 给出结构化的 goal/error，适合脚本处理。输出很长时，不要用 `head` 截断关键错误；先看最后一行和 `exit status`，再用 `antt report` 提取。

**缓存与 goal。** 默认缓存会跳过未变化模块；如果你改了 `unfolding` 或 `abbrev`，依赖它的声明会重新检查。怀疑缓存时用 `--no-cache`。`antt check --allow-holes` 和 plain `antt check` 可能产生不同的缓存文件（`without-holes` 文件夹），因为带洞声明和不带洞声明的 verdict 不同。

**`antt info` 与隐式参数。** `antt info` 会显示某个声明里所有隐式参数的求解结果，以及“要写成显式需要哪些编辑”。这对理解 `unsolved ?k` 很有帮助：它告诉你哪个参数没被决定，以及为什么。

## 动手练习

1. **复现最小实验**：在 scratch 项目写 `double` 和 `step1`–`step4`，分别用 `?`、`?h`、`{! refl !}`、`{! zero !}`，记录输出差异。
2. **跑官方 Holes**：在 `/data/rattle/antt/docs/primer` 运行 `antt check --no-cache --allow-holes src/Holes.antt` 和 plain `antt check --no-cache src/Holes.antt`，比较 exit code 和错误。
3. **读一个 goal**：对 `unit_right₃` 的 goal，解释 `?7` 是谁的隐式参数，为什么 `hu u` 的类型是 `u ⊓ u ≡ u` 而不是 `u ⊓ a ≡ a`。
4. **查三个命令**：对 `Toy.antt` 的 `iter_idem` 运行 `antt info`、`antt type`、`antt print`，比较三者输出。
5. **触发 exit 2 和 exit 3**：运行 `antt check /tmp/nope.antt` 和 `antt check --step-limit 1 src/Toy.antt`，记录错误和退出码。
6. **用 `antt report` 提取错误**：写一个含 `Scope` 和 `CannotInfer` 的文件，用 Python 从 JSON 中打印每个声明的 `errors` 的 kind。

验收标准：你能独立完成“留洞 → 读 goal → probe → 填洞 → plain check → report 审计”的完整循环，并能根据错误 kind 和 exit code 选择下一步。

## 本章重点整理

- `?` 是 hole，`?h` 是命名 hole，`{! e !}` 是 probe，`_` 是推断空白；裸 `name = ?` 不打印 goal block。
- goal block 包含位置、声明、上下文、`⊢` 目标、`(computed:)`、`(unfolded:)`、路径边界和元变量解释。
- `--allow-holes` 是工作模式；plain `antt check` 是完成门槛；`DependsOnUnadmitted` 说明下游被带洞声明阻塞。
- `antt info` / `type` / `nf` / `report` / `print` 分别回答“这个位置是什么”“声明类型是什么”“正规形是什么”“检查过程是什么”“核心项是什么”。
- 错误 kind 比错误文本更稳定：`TypeMismatch`、`unsolved ?k`、`CannotInfer`、`Scope`、`ResourceLimit` 对应不同的修复策略。
- 退出码 0/1/2/3 分别表示接纳、拒绝、调用/读取错误、无法判断（限制）。

## 自我检核

- [ ] 我能说出 `?`、`?h`、`{! e !}`、`_` 的区别，并知道哪个会打印 goal block。
- [ ] 我能读懂一个 goal block 的上下文、`⊢`、`(computed:)`、`(unfolded:)` 和 `boundary`。
- [ ] 我能解释为什么 `--allow-holes` 的 exit 0 不等于证明完成。
- [ ] 我能用 `antt info` 查 hole 和声明，用 `antt type` / `antt nf` 查类型和正规形。
- [ ] 我能区分 `TypeMismatch`、`unsolved ?k`、`CannotInfer`、`Scope`、`ResourceLimit` 的修复方向。
- [ ] 我能说出 exit 0/1/2/3 的含义，并给出本章的真实例子。
- [ ] 我能用 `antt report` 提取某个声明的 goals/errors/steps。

## 延伸阅读

- **[AnTT primer §2](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 “The loop: `antt check`, holes `?`, probes `{! e !}`, goals, errors, exit status”。能学到：日常命令、hole/probe 语义、错误分类和退出码。前提：Ch 0 的 scratch 项目和本章的最小实验。
- **[AnTT primer-goals](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-goals.md)** — 读 §2.3 “How to read a goal” 和 §2.5 “Keeping the output short; the exit status”。能学到：goal 打印的精确规则、哪些文本能粘贴回去、退出码的完整定义。前提：本章的 goal block 阅读。
- **[AnTT primer-pitfalls](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-pitfalls.md)** — 读 §6.1–§6.2（类型缺失、step limit）和 §6.5–§6.6（不计算、索引匹配）。能学到：常见失败模式和修复顺序。前提：本章的错误分类表。
- **[AnTT packaging](https://github.com/anthropics/rattle/blob/main/antt/docs/packaging.md)** — 读 §1.1（imports 语法）和 §2.2（项目文件、模块树）。能学到：为什么 `antt check FILE` 和 `antt check src` 行为不同，以及模块和挂载库的规则。前提：Ch 0 的项目布局。
- **[AnTT surface syntax](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — 按需查名字、layout、hole、`elim`、tactic 的语法。能学到：写 goal 里看到的项时，哪些括号、`{x = e}`、`_` 是合法写法。前提：本章的 goal 阅读；不需要通读。

下一章是 Practice A：你会从空文件开始，独立完成一组 Nat/List 小证明，并故意触发 `TypeMismatch`、`unsolved ?k` 和 `ResourceLimit`。

→ [Practice A：用 hole 和 probe 完成第一批证明](./practice-a-first-proofs.md)
