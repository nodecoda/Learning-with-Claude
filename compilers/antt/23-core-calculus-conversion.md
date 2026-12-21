# Ch 23 — 核心演算与转换

> **目标**：读懂 AnTT 内核收到的 raw terms、判断形式与 typed conversion；理解定义相等、替换稳定性、双向检查与转换检查的关系；看清“内核没有 metavariable，elaborator 负责把 metas 解掉”这条边界，并能从 `antt print` 与 `TypeMismatch` 输出反推内核在做什么。
>
> **环境**：本章使用 `antt 0.0.0`（build `src-84206f36…bid-9a1a274a…`）与 `rustc 1.99.0-nightly (d453bdd8f 2026-08-14)`。示例项目位于 `/tmp/antt-agent-f`、`/tmp/antt-agent-f/hcomproj` 与 `/tmp/antt-agent-f/badproj`。

## 为什么需要核心演算

Elaborator 面对的是用户写的表层语言：隐式参数、模式匹配、tactic、记录字段、`where`、`unfold … in`。内核面对的是另一套更小的语言：没有 metavariable，没有 tactic，没有表面模式，只有核心项和固定规则。AnTT 的设计把“把文本变成项”和“判断项是否良类型”严格分开，原因是内核越小，越便于审计；elaborator 可以快速变化，内核的规则保持稳定。

历史背景是：AnTT 在 2026 年 12 月重写了 elaborator 与 tactic，主内核从旧实现换成 `kernels/judge`，并加入带 Lean 证明的第二内核 `kernels/proved`。旧内核的说明页仍在仓库里，例如 `docs/soundness-ledger.md:3` 明确标注它描述的是旧内核。读转换规则时，要以 `docs/kernel/core.md`、`docs/kernel/theory.md`、`docs/kernel/judge.md` 和 `kernels/judge/src` 为准。

本章只追一条主线：**一个表层项如何变成核心项，核心项如何在类型指导下做转换，转换失败时为什么会出现 `TypeMismatch`。** Metavariable 的完整求解、level 推断、tactic 调用会在后续章节和 `docs/elaborator/s5-metavariables.md` 展开；本章先把边界钉住。

## 先建立直觉

先把内核想成一台“只认完成项”的类型检查器。它收到一个项 `t` 和一个类型 `A`，要么合成 `t` 的类型再与 `A` 做转换，要么按 `A` 的形状直接检查 `t`。转换检查不是字符串比较，也不是无类型归一化：它在类型指导下比较两个值，必要时展开定义、应用 β/η、检查记录字段、路径端点、系统面和 Kan 操作。

Elaborator 则在更早的阶段工作。它把 `_`、省略的隐式参数、实例参数、`?` 变成 blanks；unifier 在被迫时求解 blanks；tactic 返回一个项；最后把解好的项写进 wire 字节。内核看到的是没有 blank 的项，所以内核不需要 `?m`、不需要求解器、也不需要回滚未完成的 unification 状态。

```
surface term
   │  parse / scope / lower
   ▼
elaboration task
   │  blanks (?m), unification, tactics
   │  solve only when forced
   ▼
finished core term  ──wire bytes──▶  antt-judge
                                         │
                                         ├─ infer / check
                                         ├─ typed conversion (conv)
                                         └─ yes / no / limit
```

这张图里，`antt-values` 和 `antt-judge` 都实现求值与转换，但前者带 blanks，后者不带。`antt-refiner` 的规则把“什么时候求解 blank”与“什么时候只做转换”分开；内核只接收已经解完的项。

## 例子一：模式匹配如何变成 `elim`

在 `/tmp/antt-agent-f` 中，`src/Lib.antt` 定义了：

```antt
from std.Nat use suc, zero, ℕ
from std.Path use refl, ◌≡◌

double : ℕ → ℕ
double zero = zero
double (suc n) = suc (suc (double n))

double_zero : double zero ≡ zero
unfolding double
double_zero = refl

four : ℕ
four = double (suc (suc zero))
```

运行：

```sh
ANTT_CACHE_DIR=/tmp/antt-agent-f/cache-doc antt print src/Lib.antt double
```

本机实测输出：

```text
src/Lib.antt: note: this answer rests on 47 kernel item(s) admitted on trust, from the cache; 9 module(s) whose elaboration came from the cache (--no-cache elaborates and checks them afresh) (`antt report` has more, under `trust`)
symbol "agent_f.@{double}" ≤ ⊤

"agent_f.double.@unfolding" : "std.Nat.ℕ" → "std.Nat.ℕ"
"agent_f.double.@unfolding" = let "double.@elim" : "std.Nat.ℕ" → "std.Nat.ℕ" = elim "std.Nat.ℕ" {0} (λ x. "std.Nat.ℕ") "std.Nat.zero" (λ n hn. "std.Nat.suc" ("std.Nat.suc" hn)) in λ x. "double.@elim" x

sealed "agent_f.double" : Sub ("std.Nat.ℕ" → "std.Nat.ℕ") [Υ "agent_f.@{double}" ↦ "agent_f.double.@unfolding"]
```

这里有三层信息。第一，`@unfolding` 是定义体展开后的项；第二，`elim` 是模式匹配编译后的核心消去子，`double` 的两个子句变成了 `zero` 与 `suc` 的方法；第三，`sealed` 与 `Sub` 把定义包成带符号与展开关系的对象。内核不认识 `double zero = ...` 这样的表面子句，它只认识 `elim`。

## 例子二：`refl` 与默认不展开

运行：

```sh
ANTT_CACHE_DIR=/tmp/antt-agent-f/cache-doc antt print src/Lib.antt double_zero
```

本机实测输出：

```text
src/Lib.antt: note: this answer rests on 47 kernel item(s) admitted on trust, from the cache; 9 module(s) whose elaboration came from the cache (--no-cache elaborates and checks them afresh) (`antt report` has more, under `trust`)
symbol "agent_f.@{double}" ≤ ⊤

symbol "agent_f.@{double_zero}" ≤ Υ "agent_f.@{double}"

"agent_f.double_zero.@unfolding" : [Υ "agent_f.@{double}"] → "std.Path.◌≡◌" {0} "std.Nat.ℕ" ("agent_f.double" "std.Nat.zero") "std.Nat.zero"
"agent_f.double_zero.@unfolding" = λ [Υ "agent_f.@{double}"]. "std.Path.refl" {0} "std.Nat.ℕ" ("agent_f.double" "std.Nat.zero")

sealed "agent_f.double_zero" : Sub ("std.Path.◌≡◌" {0} "std.Nat.ℕ" ("agent_f.double" "std.Nat.zero") "std.Nat.zero") [Υ "agent_f.@{double_zero}" ↦ "agent_f.double_zero.@unfolding" *]
```

`double_zero` 的证明是 `refl`，但它的类型里仍然写着 `double zero`。这是因为定义默认 opaque：`unfolding double` 只打开了这个声明检查时需要的展开关系；`refl` 要检查 `double zero ≡ double zero`，目标却是 `double zero ≡ zero`，所以必须让 `double` 在转换中展开，才能把左边算成 `zero`。

这也是“定义相等”在实践里的样子：`refl` 的类型是 `a ≡ a`，只有当两个端点转换相等时，`refl` 才能通过。默认 opaque 让转换器不会随意展开定义，减少意外，也让缓存和证明更可预测。

## 例子三：`hcom` 作为核心项

下面是一个只含 `then` 的小项目 `/tmp/antt-agent-f/hcomproj`。`antt-project.json` 与前面相同，`src/Lib.antt` 为：

```antt
from std.Path use ◌≡◌

then {ℓ} : {A : Type ℓ} {a b c : A} → a ≡ b → b ≡ c → a ≡ c
then {a = a} p q = λ i. hcom 0 1 (p i) [ i = 0 ↦ _. a | i = 1 ↦ k. q k ]
```

检查并打印：

```sh
cd /tmp/antt-agent-f/hcomproj
ANTT_CACHE_DIR=/tmp/antt-agent-f/hcomproj/cache antt check src
ANTT_CACHE_DIR=/tmp/antt-agent-f/hcomproj/cache antt print src/Lib.antt then
```

本机实测输出（`check` 与 `print` 合并节选）：

```text
src/Lib.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `hcomproj`: 1 module(s), 1 declaration(s) admitted, 0 not, with 1 module(s) of its dependencies (1 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 1 declaration(s) admitted, 0 not, in 0.06 s
src/Lib.antt: note: this answer rests on 4 kernel item(s) admitted on trust, from the cache; 3 module(s) whose elaboration came from the cache (--no-cache elaborates and checks them afresh) (`antt report` has more, under `trust`)
symbol "hcomproj.@{then}" ≤ ⊤

"hcomproj.then.@unfolding" {ℓ} : (A : Type ℓ) → (a : A) → (b : A) → (c : A) → "std.Path.◌≡◌" {ℓ} A a b → "std.Path.◌≡◌" {ℓ} A b c → "std.Path.◌≡◌" {ℓ} A a c
"hcomproj.then.@unfolding" = λ A a b c p q. ⟨i⟩ hcom 0 1 A [i = 0 ↦ x. a | i = 1 ↦ k. q @ k] (p @ i)

sealed "hcomproj.then" {ℓ} : Sub ((A : Type ℓ) → (a : A) → (b : A) → (c : A) → "std.Path.◌≡◌" {ℓ} A a b → "std.Path.◌≡◌" {ℓ} A b c → "std.Path.◌≡◌" {ℓ} A a c) [Υ "hcomproj.@{then}" ↦ "hcomproj.then.@unfolding" {ℓ}]
```

这里 `hcom 0 1 A [i = 0 ↦ x. a | i = 1 ↦ k. q @ k] (p @ i)` 是核心项。它把路径 `p` 在 `i` 方向的 cap 与 `q` 的 tube 合成为一个新的路径。注意核心项里显式写出了类型 `A`，而表层 `hcom 0 1 (p i) [...]` 没有写类型；elaborator 在检查时把它补了出来。

## 例子四：转换失败与 `TypeMismatch`

把 `unfolding double` 删掉，`bad` 定义在 `/tmp/antt-agent-f/badproj/src/Bad.antt`：

```antt
from std.Nat use suc, zero, ℕ
from std.Path use refl, ◌≡◌

double : ℕ → ℕ
double zero = zero
double (suc n) = suc (suc (double n))

bad : double zero ≡ zero
bad = refl
```

运行 `antt check src`（项目根为 `/tmp/antt-agent-f/badproj`）得到：

```text
src/Bad.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `badproj`: 2 module(s) (1 with errors), 1 declaration(s) admitted, 1 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 2 module(s), 1 with errors, 1 declaration(s) admitted, 1 not, in 0.33 s
src/Bad.antt:9:7: TypeMismatch: in `bad`: write the line `unfolding double` under the signature, as its one such line: a trial run with it got past this refusal
  `double` does not unfold here: if the body needs it, name it on an `unfolding` line under this declaration's signature (in a `mutual` block: first inside the block; a definition unfolds by itself only if it is marked `abbrev` and unfolds nothing itself; a line can name it in its own module and those below it, and everywhere if it is marked `unfoldable`)
  expected type `double 0 ≡ 0`, but this has type `double 0 ≡ double 0`
```

最后一行是关键：`refl` 合成出的类型是 `double 0 ≡ double 0`，目标是 `double 0 ≡ 0`；两者在当前展开策略下不转换，所以内核拒绝。elaborator 还给出一个可行动的提示：加上 `unfolding double`。

## 核心项速查

`antt print` 的输出可以直接对照 `kernels/judge/src/term.rs:75-151` 的 `Node`：

| 输出中的形式 | `Node` 变体 | 读法 |
|---|---|---|
| `λ x. t` | `Lam` | 项、维度、cofibration 或 proof binder |
| `t u` | `App` | 应用；参数可以属于不同类别 |
| `let x : A = t in u` | `Let` | 局部定义 |
| `(x : A) → B` | `Pi` | 依赖函数类型 |
| `elim X {ℓ} ...` | `Elim` | data 的消去子 |
| `record { ... }` | `Rec` | record 值 |
| `Sub A φ u` | `Sub` | cubical subtype |
| `coe r s (i. A) t` | `Coe` | coercion |
| `hcom r s A [...] t` | `HCom` | homogeneous composition |
| `V r A B e` | `V` | V type |
| `vin` / `vproj` | `VIn` / `VProj` | V type 的引入与投影 |
| `box` / `cap` | `Box` / `Cap` | composite type 的引入与 cap |

`Node` 还包含 `Moved`、`Delay`、`Later`、`Prim` 等不来自 wire 的内部形式；这些是求值器的实现细节，读 `antt print` 时不必逐个背，但看到它们时要知道它们不是用户写的 raw term。

## 底层机制：raw terms 与判断

### Raw terms 的形状

`docs/kernel/core.md:7-30` 给出内核输入的 raw syntax。要点如下：

- 只有一个 de Bruijn index 空间，term、dimension、cofibration、proof binder 共用编号；
- Rust 的 term 类型额外有 `Meta` 变体，供 elaborator 共享 evaluator；但每个 door 的 walk 都拒绝 `Meta`，`check` 只在 elaborator 自己的 task 里、meta 已解时处理它；
- raw terms 包含 `Type ℓ`、Π、λ、应用、record、`Ext`、`Sub`、`coe`、`hcom`、`V`、`box`/`cap`、data、`elim`、`fcoe`/`tcoe` 等；
- `com` 不是内核 raw term：`docs/kernel/theory.md:216` 说 `com` 定义为 `hcom` 与 `coe` 的组合，elaborator 把写出来的 `com` 降低成内核项。

`docs/kernel/raw-terms.md:1-121` 进一步规定每类 raw term 可以出现在什么位置，以及哪些位置是“dead position”。在不可满足的 face 下，文本仍然必须是合法 raw term，但不会被类型检查；`docs/kernel/raw-terms.md:13` 举了 `hcom 0 1 A [0 = 1 ↦ z. Type 0] a` 与 `hcom 0 1 A [] a` 相等的例子，以及 `hcom 0 1 A [0 = 1 ↦ z. 𝕀] a` 被拒绝的例子（`𝕀` 不是 term）。

内核的 `Node` 枚举在 `kernels/judge/src/term.rs:75-151`，`Binder` 在 `:64-71`。`Node` 覆盖 `Var`、`Def`、`Let`、`Pi`、`Lam`、`App`、`Rec`、`Data`、`Elim`、`Con`、`Ext`、`Sub`、`Coe`、`HCom`、`V`、`VIn`、`VProj`、`Box`、`Cap` 等；`Binder` 区分 `Term`、`Dim`、`Cof` 与 `Proof(Tm)`。这些类型与 raw syntax 一一对应，但去掉了表面的名字解析和模式匹配。

### 判断形式

`docs/kernel/core.md:5` 定义上下文 `Ψ; θ; Γ`：区间变量、合取的 cofibration 上下文、带类型的变量；`Γ` 中的 binder 可以是 `𝕀`、`𝔽`、`[φ]` 或普通项。判断形式包括：

- `Ψ ⊢ r : 𝕀`；
- `Ψ ⊢ ψ cof`；
- `Ψ; φ ⊢ ψ`（entailment，可判定）；
- `Γ ⊢ A : Type ℓ`；
- `Γ ⊢ K sort`（Kan type、pretype 或 binder sort）；
- `Γ ⊢ t : A`；
- 两个 conversion 判断；
- `Γ ⊢ [ψ₁ ↦ t₁, …] : A sys`；
- `Γ ⊢ S sig`。

`Γ ⊢ t : A [ψ ↦ u]` 是缩写，表示 `Γ ⊢ t : A` 且 `Γ, ψ ⊢ t ≡ u : A`；它不是新的 type former。这个缩写解释了为什么 `Sub`、`Ext`、边界和系统在核心项里经常同时出现：它们把“在某个 face 上相等”写成判断的一部分。

### 转换是 typed 的

`kernels/judge/src/conv.rs:4-8` 的模块注释写明：转换是 typed 的，但只有在 η 要求或变量绑定时才构造类型；两个同名定义的调用先比较参数，失败后再展开较晚的定义；最后一条前提放在循环里，可能影响结果的判断压入 goal stack。

关键入口：

- `conv.rs:396` 的 `conv(depth, ty, a, b)`：在类型 `ty` 下比较 `a` 与 `b`；
- `conv.rs:406` 的 `conv_ty(depth, a, b)`：比较两个类型、pretype 或 binder sort；
- `conv.rs:416-435` 的 `conv_tele`：按 telescope 逐项比较，后面的项在前面的变量绑定下比较；
- `conv.rs:199-237` 的 `judge` 与 `Goal`：把“如果当前判断成立则成立，否则再做某事”组织成 goal stack；
- `conv.rs:221-229` 的 `Then` 区分 `Nothing`、`Eta`、`Unfold`、`Layer`。

检查侧在 `kernels/judge/src/check.rs`：

- `:758-776` 的 `check` 先按项的形状分派；对需要合成的项调用 `infer`，最后用 `conv_ty` 比较 `found` 与 `ty`，失败时报 `MISMATCH`；
- `:53` 定义 `MISMATCH = "TypeMismatch"`；
- `:577-592` 的 `infer` 处理变量、应用、Π、其他形式；
- `:601-632` 的 `infer_app` 沿应用链打开 Π，逐参数检查 domain，再返回 codomain；
- `:778` 的 `check_form` 处理 λ、记录、构造器、`ExtLam`、`InS`、`Sys`、`VIn`、`Box` 等需要按类型形状检查的形式。

`check` 的最后一行 `want(self.conv_ty(cx.env.top, found, ty), MISMATCH)` 是 `TypeMismatch` 的主要来源之一。它说明：转换失败不等于“语法错误”，而是“合成出的类型与期望类型在当前类型指导下不相等”。

### 定义相等与替换稳定性

`docs/kernel/theory.md` 用 J8 定义 form 的相等：

- `:198-206` 的 J8 给出反身、对称、传递、`tm_ℓ(A) = tm_ℓ(B)` 当 `A = B : tp_ℓ`、各 former 的同余、`Sub` 与系统规则；并明确“不声称 `tm` 或任何 former 是单射”；
- `:208` 的 J9 定义判断的种类、变量、替换和 equals-for-equals；
- `:480-485` 说明理论中的相等是框架的 F6，因此是等价关系与同余，并且对替换稳定；但内核不会自动得到这些性质，只有在内核关系等于理论相等（K5）时才成立，而 K5 没有证明，所以这些性质靠测试直接检查；
- `:403` 的 K1 说 conversion 保持 `check_sort` 的答案；`:417` 的 K2 说 `check_sort` 的答案在替换与限制下稳定；
- `:490-505` 列出 K1/K2 的测试族与覆盖缺口。

“替换稳定性”在这里有具体含义：如果你把一个在上下文 `Γ` 中检查通过的项替换成 `Γ` 中的另一个相等项，或者把变量实例化，类型判断和转换结果不能因此改变。这个性质对 cubical 类型论尤其重要，因为 face、区间变量和 `coe`/`hcom` 的规则会在不同上下文中被重新访问。

### 双向检查与转换的关系

`docs/elaborator/s4-bidirectional-rules.md:5-12` 给出表层规则的基本记号：`e ⇐ A` 是 check，`e ⇒ A` 是 synth，`↝ t` 是内核项；`A ≡ B` 是 s5 的比较，它会在被迫时求解 blank，也可能等待。

`docs/elaborator/s4-bidirectional-rules.md:18-22` 的 R4.1.2 与 R4.1.3 说明 check 的顺序：先处理隐式位置、`unfold … in`、subtype、`[φ] → B`，再按形式分派；模式切换时先 synth，再对 `A′` 做 `A′ ≡ A`，失败码是 `type-of-a-term`。

这和内核的 `check`/`infer` 是对应的，但 elaborator 的转换更宽：它带 blanks，可以等待、求解、重试；内核的转换不带 blanks，只对完成项给出 yes/no。`docs/elaborator/crates.md:26-29` 说明 `antt-values` 是内核求值与转换的副本，加上 blanks、回读和 wire 写出；`docs/elaborator/s1-pipeline.md:55` 说明 wire 没有 blank，所以没有 blank 能到内核。

### Metavariable 在哪里被解掉

`docs/elaborator/s5-metavariables.md:5-13` 把 blank 定义为 metavariable，并规定“每一步取最一般的解，或者不解”；`docs/elaborator/s5-metavariables.md:223-262` 描述比较、解的形式、把解填回项的过程。关键点：

- blank 只在被约束强制时求解，不做任意猜测；
- 比较可以“等待”，等后续文本提供更多信息；
- 解出的项在 horizon 处被填回，形成 finished term；
- `antt-refiner` 的 `wait`、`unify/`、`levels`、`open` 与 `antt-values` 的 `blank`、`conv`、`read`、`forced` 配合完成这件事；
- `docs/elaborator/s1-pipeline.md:55` 的 wire 没有 blank，内核只看到已填好的项。

`docs/kernel/core.md:7` 还提到 Rust term 类型有 `Meta` 变体，供 elaborator 共享 evaluator；但每个 door 的 walk 都拒绝它。`docs/kernel/interface.md:53` 补充说，`antt-terms` 的 term/value 保留 `Meta` head，但每个 front door 的 scope pass 拒绝它；elaborator 在自己的 task 里用 `Ev::solve_meta` 记录解，内核新开的 store 没有解，因此会拒绝 `?m`。

## 对比与取舍

| 维度 | elaborator 的转换 | 内核的转换 |
|---|---|---|
| 输入 | 可能含 blank、等待中的约束 | 完成的核心项 |
| 是否求解 | 在被迫时求解 blank | 不求解，只比较 |
| 失败处理 | 可等待、重试、给出建议 | 返回 no / `TypeMismatch` |
| 目标 | 把文本变成可交给内核的项 | 判断项是否良类型 |
| 信任位置 | 不被信任于类型正确性 | 决定最终 yes/no |

| 表层写法 | 核心项 | 说明 |
|---|---|---|
| `double zero = ...` | `elim` | 模式匹配被编译成消去子 |
| `a ≡ b` | `◌≡◌` 展开为 `Ext` 路径 | `refl` 是 `λ _. a` |
| `hcom 0 1 (p i) [...]` | `hcom 0 1 A [...] (p @ i)` | 类型由 elaborator 补出 |
| `unfolding double` | `Υ` 符号与展开关系 | 默认 opaque，转换按需展开 |
| `sealed` 定义 | `Sub` 包装 | 内核表保存符号与展开体 |

## 踩雷集锦

1. **错误直觉：`refl` 会自动把两边都算成同一个值。** 正确认识：`refl` 只能证明 `a ≡ a`；如果目标是 `double zero ≡ zero`，而 `double` 默认 opaque，转换器不会展开它，于是出现 `TypeMismatch`。需要 `unfolding double`。
2. **错误直觉：`TypeMismatch` 只表示“源码写错了类型”。** 正确认识：它表示内核在当前类型指导下比较 `found` 与 `expected` 失败；可能是定义没有展开、端点不转换、face 不匹配，也可能是 elaborator 的转换与内核转换在边界上不同。
3. **错误直觉：内核里有 metavariable，`?` 会交给内核求解。** 正确认识：内核没有 metavariable；`?`、`_`、隐式参数由 elaborator 的 blank/unifier 处理，wire 没有 blank。
4. **错误直觉：`antt print` 会显示表面模式匹配。** 正确认识：`antt print` 显示核心项；模式匹配已经变成 `elim`，定义被包成 `sealed`/`Sub`。
5. **错误直觉：`hcom` 只是表面语法糖，内核不关心。** 正确认识：`hcom` 是核心项，`com` 才是被降低成 `hcom` 与 `coe` 的写法；内核按 `hcom` 的规则计算或卡住。

## 进阶：再往深一层

### 转换的 goal stack 与尝试

`conv.rs:199-237` 的 `judge` 不是简单的递归函数。它把待比较的判断压入 `Goal` 栈，记录 `then`（`Eta`、`Unfold`、`Layer`）和已经做过的工作量。这样做的原因是：某个判断失败后，可能还需要尝试 η 展开、展开定义、或把两个调用放到同一层再比较；直接递归会丢失“失败后还可以试什么”的信息。

`conv.rs:20-29` 的常量也说明了转换的工程取舍：`TRIES=64` 限制失败路径上的尝试，`AT_ONCE=64` 控制何时在当前位置展开，`MANY=1<<12` 控制记忆化，`MOST=1<<26` 控制 goal 栈与类型构造的规模。这些不是类型论规则，而是让转换在有限资源内结束的策略。

### 为什么转换要 typed

无类型转换可以比较两个项的语法或归一化形式，但 cubical 类型论里很多相等依赖类型：路径端点、subtype 的 face、record 的字段类型、`coe` 的线、`hcom` 的类型都会影响比较。`conv.rs:4-8` 说“转换是 typed 的，但只有在 η 要求或变量绑定时才构造类型”，这是在正确性与成本之间取平衡：需要类型时构造，不需要时不构造。

`docs/kernel/theory.md:480-489` 还提醒：等价关系、同余、替换稳定性在理论里由 F6 给出，但内核的转换不自动继承这些性质；K5（内核关系等于理论相等）没有证明，所以这些性质靠测试检查。读源码时不要把“测试通过”误读成“已证明”。

### `Sub`、`sealed` 与展开

`antt print` 里反复出现 `sealed` 与 `Sub`。`Sub` 是 cubical subtype，`sealed` 把定义包成带符号的对象；`Υ` 是 proposition symbol，`@unfolding` 是对应的展开体。默认 opaque 意味着转换不会无条件展开；`unfolding` 行或 `unfoldable`/`abbrev` 决定哪些名字可以展开。这个机制在 Ch 9 已经介绍，在本章看核心项时，把它当作“转换器是否愿意看见定义体”的开关即可。

### 替换稳定性与 K1/K2

K1 与 K2 是内核层最接近“替换稳定性”的陈述：K1 说 conversion 保持 `check_sort` 的答案，K2 说答案在替换与限制下稳定。`docs/kernel/theory.md:490-505` 给出了测试族和覆盖缺口，并明确“K1 与 K2 只能比较 `check_sort` 的答案，不能看见统一的重新标记”。这说明读论文里的“稳定性”时，要区分“理论陈述”“内核实现”“测试覆盖”三件事。

## 动手练习

1. 在 `/tmp/antt-agent-f/src/Lib.antt` 中把 `double_zero` 的 `unfolding double` 删掉，运行 `antt check src`，记录完整的 `TypeMismatch` 输出；再加回去，确认通过。
2. 运行 `antt print src/Lib.antt double`，把输出里的 `elim`、`let`、`Sub`、`sealed` 分别标出来，并解释每一项对应源码的哪一部分。
3. 在 `/tmp/antt-agent-f/hcomproj/src/Lib.antt` 里把 `hcom` 的 tube 改成空系统 `[ ]`，运行 `antt check src`，观察类型是否仍然成立；再运行 `antt nf src/Lib.antt then`，看结果是否卡在 `hcom`。
4. 用 `antt report src/Lib.antt` 查看 `counters.metas_created` 与 `metas_solved`。把 `_` 放进一个显式参数位置，观察这两个计数是否变化。
5. 阅读 `docs/kernel/theory.md:198-208` 与 `:480-489`，用自己的话写出 J8、J9、K1、K2 各解决什么问题。

## 本章重点整理

- 内核只接收 finished terms；raw terms 有固定语法与位置类别，`Meta` 变体只供 elaborator 共享 evaluator，door 会拒绝它。
- 上下文是 `Ψ; θ; Γ`，判断包括 dimension、cofibration、entailment、type、sort、term、conversion、system、signature；`Γ ⊢ t : A [ψ ↦ u]` 是缩写。
- 转换是 typed 的；`conv`、`conv_ty`、`conv_tele` 与 goal stack 是 `kernels/judge/src/conv.rs` 的核心。
- `check` 对需要合成的项调用 `infer`，最后用 `conv_ty` 比较；失败时给出 `TypeMismatch`。
- 定义默认 opaque；`refl` 需要两个端点转换相等，必要时用 `unfolding` 打开定义。
- Metavariable 由 elaborator 的 blank/unifier 求解；wire 没有 blank，内核没有 metavariable。
- 理论中的相等由 F6 给出，替换稳定性由 J9/K1/K2 讨论；内核实现与理论相等的关系（K5）没有证明，靠测试检查。

## 自我检核

- [ ] 我能解释 raw term、`Node`、`Binder` 与内核判断形式之间的关系。
- [ ] 我能说出 `check`、`infer`、`conv`、`conv_ty` 各自做什么，以及 `TypeMismatch` 在哪里产生。
- [ ] 我能解释为什么 `refl` 在 `double zero ≡ zero` 上会失败，以及 `unfolding` 如何改变结果。
- [ ] 我能说明 `antt print` 输出里的 `elim`、`hcom`、`Sub`、`sealed` 分别来自哪里。
- [ ] 我能区分 elaborator 的 blank/unifier 与内核的转换：谁可以等待、谁只回答 yes/no。
- [ ] 我能说明 K1、K2 与替换稳定性的关系，以及为什么“测试通过”不等于“已证明”。

## 延伸阅读

- 读 `docs/kernel/core.md:1-30`：学习 raw syntax、上下文与判断形式；前提是已经读过本章的 ASCII 图。
- 读 `docs/kernel/raw-terms.md:1-121`：学习位置类别、dead position 与 raw term 的合法性；前提是能看懂 `Node` 枚举。
- 读 `docs/kernel/theory.md:198-208` 与 `:403-417`、`:480-505`：学习 J8、J9、K1、K2 与替换稳定性；前提是知道 `check_sort` 与 conversion 的区别。
- 读 `docs/elaborator/s5-metavariables.md:1-120` 与 `:223-262`：学习 blank 的表示、求解、等待与填回；前提是理解“内核没有 metavariable”。
- 读 `kernels/judge/src/conv.rs:1-30` 与 `:199-245`、`kernels/judge/src/check.rs:758-800`：学习 typed conversion 的实现与 goal stack；前提是能读 Rust。

→ [Ch 24 — 立方内核](./24-cubical-kernel.md)
