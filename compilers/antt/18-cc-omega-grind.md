# Ch 18 — cc、omega 与 grind

> **目标**：理解 `cc`、`omega`、`grind` 与 `grind_qf` 各自读什么、证明什么、在哪里停下；能用它们处理同余闭包、线性算术、Bool/Option/enum 分支、`⊎` 与 `∨₁`，并读懂 `NoProofFound`、`RewriteNeedsPath`、`TacticRefused` 三类拒绝，知道何时用 `only`、`steps n` 或拆引理。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`，`antt` 与 `antt-core` 已按 Ch 0 构建。本章示例在 `/tmp/antt-agent-e/ch18proj` 的 `ch18proj` 项目中运行，`std` 挂载到 `/data/rattle/antt/lib`，项目文件启用 `"native-extensions": ["nat"]`。不同 commit 的错误文案和声明计数可能变化。

## 为什么需要这个？

Ch 16 和 Ch 17 讲了 `rw` 与 `simp`：你写出每一步等式，或者给出一组重写规则让 AnTT 反复套用。它们适合“我知道下一步该往哪边 rewrite”的场景，但有三类目标用逐步重写很啰嗦：

1. **同余闭包**：已知 `b ≡ a`、`c ≡ d`，要证 `f (a + c) ≡ f (b + d)`。手写要分别对 `a + c` 和 `b + d` 做两次 `ap`，再拼路径。`cc` 把假设当成无向等式图，做同余闭包后直接读出路径。
2. **线性算术**：已知 `i < n`，要证 `i + i + 2 ≤ n + n`；或者要证 `(p + 7) / 8 ≤ n` 从 `p ≤ n * 8` 推出。手写要拆成很多条关于 `≤`、`<`、除法的引理。`omega` 读原生自然数上的线性约束，一次解完。
3. **混合目标**：目标同时需要等式、算术、分支和引理实例。比如从 `light s ≡ on` 推出三个 Bool 字段的条件，或者从 `is_some o ≡ true` 推出 `o ≡ some a`。`grind` 把 `cc`、`omega`、case split 和引理搜索放进一个搜索里；`grind_qf` 是它的“只用现成事实”版本。

AnTT 没有 proof script 语言。`cc`、`omega`、`grind` 都是 `Prim` 导出的名字，**调用它们得到一个普通项**，这个项再由 kernel 检查。它们不修改任何全局目标状态，也不依赖“上一条 tactic 把目标变成了什么”。理解这一点，才能解释为什么 `cc only (h, k)` 和 `steps n` 这样的选项是“这次调用的参数”，而不是“全局开关”。

## 先建立直觉

先把四个 tactic 想成四台不同的机器。每台机器拿到同一份输入：**当前目标、当前上下文、调用里列出的项**；每台机器输出一个候选证明项，再由 kernel 判断这个项是否真的具有目标类型。

```
                 goal + context + list
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
      cc                omega            grind / grind_qf
  等式图 + 同余闭包   线性约束 + 原子     搜索：等式 + 算术 + 分支 + 引理
        │                 │                 │
        └─────────────────┴─────────────────┘
                          │
                    候选证明项 term
                          │
                    kernel 检查
                    ├─ 接受：声明 admitted
                    └─ 拒绝：NoProofFound / TacticRefused / ...
```

四个引擎的分工：

```
cc          : a ≡ b 这样的路径；用假设、等式、构造子单射/互异、record 字段
omega       : 原生 ℕ 上的 a ≤ b、a < b、a ≡ b、a ≢ b、⊥；线性算术
grind       : 同时要等式、算术、case split、引理实例；不做归纳
grind_qf    : 同 grind，但不搜索引理实例；只从事实出发
```

**goal 是数据还是命题**会影响行为：目标要求一个值（比如 `(a : A) × (o ≡ some a)`）时，`grind` 和 `grind_qf` 会尝试构造值，并在 note 里说明它选了什么；`cc` 和 `omega` 不猜值。`omega` 证明 `⊎` 时会选一边；遇到 `∨₁`（命题截断的析取）则拒绝，因为 `∨₁` 不是它读的 `⊎`。`grind` 会把 `∨₁` 当作最后手段打开。

## 例 1：cc 把等式链闭包成路径

`cc` 的输入是“你能在调用处写出的假设”和“调用里列出的等式”。它把等式看成无向图，按同余规则合并等价类：若 `x` 与 `y` 相等，则 `f x` 与 `f y` 相等；构造子单射可以拆开 `suc a ≡ suc b`；不同构造子可以推出 `⊥`。

完整文件 `src/CC.antt`：

```antt
from Prim.Native.Nat use ℕ, zero, suc, ◌+◌
from std.Path use ◌≡◌
from std.Logic use ◌≢◌
from std.Option use Option, some
cc_ground : (f : ℕ → ℕ) (a b c d : ℕ) → b ≡ a → c ≡ d → f (a + c) ≡ f (b + d)
cc_ground f a b c d p q = cc
cc_option : (x : Option ℕ) (a b : ℕ) → x ≡ some a → x ≡ some b → a ≡ b
cc_option x a b p q = cc
cc_ne : (a b : ℕ) → a ≢ b → a ≡ b → ⊥
cc_ne a b h p = h cc
cc_apart : (a : ℕ) → suc a ≡ zero → ⊥
cc_apart a h = cc
cc_only : (a b c : ℕ) → a ≡ b → b ≡ c → a ≡ c
cc_only a b c h k = cc only (h, k)
```

运行：

```sh
antt check --no-cache src/CC.antt
```

输出：

```text
src/CC.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 2 of the kernel item(s) this session admitted
```

逐条看：

- `cc_ground`：假设 `p : b ≡ a`、`q : c ≡ d`。`cc` 把 `a` 与 `b` 合并、`c` 与 `d` 合并，再由同余得到 `a + c ≡ b + d`，再套 `f`。不需要写出 `ap` 和 `∙`。
- `cc_option`：`x ≡ some a` 与 `x ≡ some b` 合并后，两个 `some` 应用相等；`some` 是单射构造子，于是得到 `a ≡ b`。如果 `x` 是 `none`，`none ≡ some a` 会被构造子互异规则排除。
- `cc_ne`：`h : a ≢ b` 不是等式。`cc` 本身不使用 `≢` 假设；在 `⊥` 目标上写 `h cc`，意思是“用 `cc` 证明 `a ≡ b`，再交给 `h`”。这是 `cc` 处理否定假设的固定写法。
- `cc_apart`：`suc a ≡ zero` 让两个不同构造子相等，`cc` 直接推出 `⊥`。
- `cc_only`：`only (h, k)` 让这次调用只读列出的两个假设。当上下文里有计算很长的假设、或者有同名遮蔽时，`only` 能把它们排除在外。

`cc` 能读 record 和 pair 的字段。假设 `p : record { x : ℕ; y : ℕ }`，`cc` 会把 `p.x`、`p.y` 当作事实；如果字段类型本身是 record，且不是带类型/族的声明 record，它也会继续进入。对依赖字段（比如 `Vec` 的 tail）它不会盲目拆，拒绝信息会说明原因。

## 例 2：omega 只读原生线性算术

`omega` 只读 `Prim.Native.Nat` 上的数。它把 `+`、`-`、`pred`、`min`、`max`、`/`、`%`、`≤`、`<`、`≡`、`≢` 读成约束；乘积先展开，展开后剩下的非线性项当作**原子**，只保留“非负”这一条信息。它不读 `std.Nat` 的 unary 数，也不读 `∨₁`。

完整文件 `src/Omega.antt`：

```antt
from Prim.Native.Nat use ℕ, ◌+◌, ◌*◌, ◌/◌, ◌≤◌, ◌<◌
from std.Path use ◌≡◌
from std.Logic use ◌⊎◌
omega_grows : (i n : ℕ) → i < n → i + i + 2 ≤ n + n
omega_grows i n h = omega
omega_sum : (a b : ℕ) → (a ≤ b) ⊎ (b ≤ a)
omega_sum a b = omega
omega_div : (p n : ℕ) → p ≤ n * 8 → (p + 7) / 8 ≤ n
omega_div p n h = omega
omega_poly : (a b : ℕ) → (a + b) * (a + b) ≡ a * a + 2 * (a * b) + b * b
omega_poly a b = omega
omega_only : (a b : ℕ) → a ≤ b → a ≤ b + 1
omega_only a b h = omega only (h)
omega_contra : (a b : ℕ) → a < b → b < a → a ≡ b
omega_contra a b h k = absurd omega
```

运行：

```sh
antt check --no-cache src/Omega.antt
```

输出：

```text
src/Omega.antt: 6 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 11 of the kernel item(s) this session admitted
```

几个要点：

- `omega_grows` 是标准线性不等式：从 `i < n` 推出 `2i + 2 ≤ 2n`。`omega` 把 `i < n` 读成 `i + 1 ≤ n`，再解线性约束。
- `omega_sum` 的目标是 `⊎`。`omega` 会分别尝试两边；这里 `a ≤ b` 与 `b ≤ a` 必有一边成立，它选出成立的一边并构造 `inl` 或 `inr`。
- `omega_div` 涉及 `/` 和 `%`。`omega` 对未知除数只知道除法/取模的基本界：`a / b ≤ a`、`a % b < b`（`b ≠ 0` 时），以及 `b * (a / b) + a % b ≡ a`。`p ≤ n * 8` 与 `(p + 7) / 8 ≤ n` 的关系正好落在它认识的线性片段里。
- `omega_poly` 的乘积先展开：`(a + b) * (a + b)` 展开为 `a*a + a*b + b*a + b*b`，`a*b` 与 `b*a` 作为同一个原子排序后合并，所以等式成立。若展开后的单项式超过 64 个，`omega` 会把它整体当原子，并在拒绝里说明。
- `omega_only` 用 `only (h)` 只保留 `h`。当上下文里有很大的 record 或计算很长的假设时，`only` 能避免 `omega` 去读它们。
- `omega_contra`：假设 `a < b` 与 `b < a` 已经矛盾。写 `absurd omega` 表示让 `omega` 去证 `⊥`，再用 `⊥` 消去得到任意目标。

## 例 3：grind 与 grind_qf 组合等式、分支与算术

`grind` 把多个引擎放进一个搜索：计算项、合并等式、解原生线性算术、对 Bool/Option/enum/`⊎` 做 case split、按需实例化引理。`grind_qf` 不做引理实例搜索（`qf` = quantifier-free），只从假设、字段和列出的项出发。两者都**不做归纳**。

完整文件 `src/Grind.antt`：

```antt
from Prim.Native.Nat use ℕ, ◌+◌, ◌≤◌
from std.Path use ◌≡◌
from std.Logic use ◌⊎◌
from std.Bool use Bool, true, false, cond, ◌&&◌, ◌||◌
from std.Option use Option, some, none
data Light : Type 0 where
  off dim on : Light
record Lamp : Type 0 where
  cut : Bool
  dark : Bool
  moved : Bool
  held : Bool
light : Lamp → Light
light s = cond s.cut off (cond (s.dark && (s.moved || s.held)) on dim)
on_needs : (s : Lamp)
    → light s ≡ on
    → (s.cut ≡ false) × (s.dark ≡ true) × ((s.moved ≡ true) ⊎ (s.held ≡ true))
unfolding light
on_needs s = grind_qf
is_some : {A : Type 0} → Option A → Bool
is_some none = false
is_some (some a) = true
option_witness : {A : Type 0} (o : Option A) → is_some o ≡ true → (a : A) × (o ≡ some a)
unfolding is_some
option_witness o h = grind_qf
data Color : Type 0 where
  red green blue : Color
color_split : (c : Color) → (c ≡ red) ⊎ ((c ≡ green) ⊎ (c ≡ blue))
color_split c = grind
grind_sum : (a b : ℕ) → (a ≤ b) ⊎ (b ≤ a)
grind_sum a b = grind
grind_qf_sum : (a b : ℕ) → (a ≤ b) ⊎ (b ≤ a)
grind_qf_sum a b = grind_qf
quant_g : (f : ℕ → ℕ) (h : (k : ℕ) → f k ≤ 3) → f 7 ≤ 3
quant_g f h = grind
shut : ℕ → ℕ
shut n = n + 1
quant_qf_fix : (f : ℕ → ℕ) (h : (k : ℕ) → f k ≤ 3) → f 7 ≤ 3
quant_qf_fix f h = grind_qf (h 7)
shut_ok : (n : ℕ) → shut n ≡ n + 1
unfolding shut
shut_ok n = grind
```

运行：

```sh
antt check --no-cache src/Grind.antt
```

输出：

```text
src/Grind.antt: 14 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 13 of the kernel item(s) this session admitted
```

逐个拆解：

- `on_needs`：目标里出现 `light s ≡ on`。`unfolding light` 让 `light` 展开成 `cond` 表达式。`grind_qf` 对 `s.cut`、`s.dark`、`s.moved`、`s.held` 这些 Bool 做 case split，结合 `cond`、`&&`、`||` 的计算规则，推出 `s.cut ≡ false`、`s.dark ≡ true`，以及 `moved` 或 `held` 至少一个为 `true`。这是 Bool 分支的典型用法：**先用 `unfolding` 打开定义，再让 `grind_qf` 做穷举**。
- `option_witness`：目标是 `(a : A) × (o ≡ some a)`，属于数据目标。`grind_qf` 把 `o` 按 `none` / `some a` 分情况：`none` 与 `is_some o ≡ true` 矛盾，`some a` 分支直接给出 `a` 和 `refl`。它会选一个值，并给出 note。
- `color_split`：`Color` 只有三个构造子。`grind` 对 `c` 做 case split，分别给出 `inl refl`、`inr (inl refl)`、`inr (inr refl)`。enum 分支不需要额外引理。
- `grind_sum` 与 `grind_qf_sum`：两者都证明 `(a ≤ b) ⊎ (b ≤ a)`。`omega` 也能证这个目标，因为 `⊎` 是它读的析取；`grind` 的搜索在算术部分复用同样的能力。
- `quant_g`：假设 `h : (k : ℕ) → f k ≤ 3`，目标 `f 7 ≤ 3`。`grind` 会实例化 `h` 于目标里的 `7`，得到 `f 7 ≤ 3`。`grind_qf` 不会做这个实例化，所以需要写成 `grind_qf (h 7)`（见 `quant_qf_fix`）。
- `shut_ok`：`shut` 是普通定义，默认 opaque。`grind` 不会自动展开它；写上 `unfolding shut` 后，`grind` 把 `shut n` 算成 `n + 1`，目标变成 `n + 1 ≡ n + 1`。

### `∨₁`：命题截断的析取

`A ∨₁ B` 是 `∥ A ⊎ B ∥₁` 的缩写，表示“A 或 B，作为命题”。它与 `⊎` 的区别在于：`⊎` 带构造子信息，可以区分“左边成立”还是“右边成立”；`∨₁` 把构造子信息截断了，只保留命题内容。

完整文件 `src/Or1.antt`：

```antt
from Prim.Native.Nat use ℕ, ◌≤◌
from std.Logic use ◌∨₁◌, ◌⊎◌
or1_from_sum : (a b : ℕ) → (a ≤ b) ⊎ (b ≤ a) → (a ≤ b) ∨₁ (b ≤ a)
or1_from_sum a b h = grind
or1_qf_goal : (a b : ℕ) → (a ≤ b) ∨₁ (b ≤ a)
or1_qf_goal a b = grind_qf
or1_goal : (a b : ℕ) → (a ≤ b) ∨₁ (b ≤ a)
or1_goal a b = grind
```

运行：

```sh
antt check --no-cache src/Or1.antt
```

输出：

```text
src/Or1.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 6 of the kernel item(s) this session admitted
```

`grind` 和 `grind_qf` 都能证明 `∨₁` 目标：它们先证明底层的 `⊎` 或找到一个成立的边，再用截断的引入规则包成 `∣ … ∣₁`。`omega` 不读 `∨₁`，它只把 `∨₁` 当作一个未知的数据类型；如果把 `or1_omega` 写成 `= omega`，就会得到后面的拒绝。

## 边界与失败：让 tactic 告诉你它没读什么

先看 `cc` 的两种拒绝。完整文件 `src/CCFail.antt`：

```antt
from Prim.Native.Nat use ℕ, ◌+◌, ◌≤◌
from std.Path use ◌≡◌
cc_fail : (a b : ℕ) → a ≡ b → a ≡ b + 1
cc_fail a b h = cc
cc_non_eq : (a b : ℕ) → a ≡ b → a ≤ b
cc_non_eq a b h = cc
```

运行：

```sh
antt check --no-cache src/CCFail.antt
```

输出（长行截断）：

```text
src/CCFail.antt:5:17: NoProofFound: in `cc_fail`: list the missing equation with its arguments, or rewrite by `rw` or `simp`
  `cc`: the equations do not join `a` to `b + 1`, by congruence, computation and the laws of constructors; 1 equation(s) were taken: `h`. …
src/CCFail.antt:8:19: RewriteNeedsPath: in `cc_non_eq`: `cc` proves a path `a ≡ b` whose two ends have one type, and the goal `a ≤ b` is not one. …
src/CCFail.antt: 0 declaration(s) admitted, 2 rejected, 0 with holes; …
```

`cc_fail` 是 `NoProofFound`：等式 `a ≡ b` 无法推出 `a ≡ b + 1`。`cc` 只做同余闭包，不会凭空加一条 `b ≡ b + 1`。`cc_non_eq` 是 `RewriteNeedsPath`：`cc` 的输出是一条路径 `x ≡ y`，而 `a ≤ b` 不是路径。这个目标应交给 `omega`。

再看 `omega` 的非线性边界。完整文件 `src/OmegaFail.antt`：

```antt
from Prim.Native.Nat use ℕ, ◌*◌, ◌≤◌
omega_nonlinear : (a b : ℕ) → a ≤ 3 → b ≤ 4 → a * b ≤ 12
omega_nonlinear a b ha hb = omega
```

运行：

```sh
antt check --no-cache src/OmegaFail.antt
```

输出：

```text
src/OmegaFail.antt:4:29: TacticRefused: in `omega_nonlinear`: `omega`: the goal does not follow from what it read. All of that holds, and the goal fails, at `a` = 0, `b` = 0, `a * b` = 13. These values may be no real counterexample: `omega` takes `a * b` for a number of its own, and may not know how it depends on `a`. It read 2 hypotheses about numbers. A fact that it needs may stand in no hypothesis: hand it over in the list, `omega h`
  `grind` with the same list may prove it: it also splits on the premise of a hypothesis, opens more records and compares products by their factors
```

`a * b` 被 `omega` 当成独立的原子，它只知道 `a * b ≥ 0`，不知道 `a * b` 与 `a`、`b` 的乘法关系。于是它找到一组“原子值”：`a = 0`、`b = 0`、`a * b = 13`，在这组值上假设成立而目标失败。它同时提醒这些值可能不是真实反例。修复方式有两种：把 `a * b` 当原子并补上需要的界（比如 `omega (mul-le ...)`），或者改用 `grind`，后者会按因子比较乘积。实测 `first_of (omega, grind)` 能通过这个目标，见 Ch 19。

再看 `grind` / `grind_qf` 的边界。完整文件 `src/GrindFail.antt`：

```antt
from Prim.Native.Nat use ℕ, zero, suc, ◌+◌, ◌≤◌
from std.Path use ◌≡◌
from std.Bool use Bool, true, false
from std.Option use Option, some, none
quant_qf_fail : (f : ℕ → ℕ) (h : (k : ℕ) → f k ≤ 3) → f 7 ≤ 3
quant_qf_fail f h = grind_qf
shut : ℕ → ℕ
shut n = n + 1
shut_goal : (n : ℕ) → shut n ≡ n + 1
shut_goal n = grind
addn : ℕ → ℕ → ℕ
addn zero n = n
addn (suc m) n = suc (addn m n)
addn_zero_fail : (n : ℕ) → addn n 0 ≡ n
unfolding addn
addn_zero_fail n = grind
grind_false : (a b : ℕ) → a + b ≡ a
grind_false a b = grind
is_some : {A : Type 0} → Option A → Bool
is_some none = false
is_some (some a) = true
option_false : {A : Type 0} (o : Option A) → is_some o ≡ true → o ≡ none
unfolding is_some
option_false o h = grind_qf
```

运行：

```sh
antt check --no-cache src/GrindFail.antt
```

输出（节选，长行截断）：

```text
src/GrindFail.antt:7:21: TacticRefused: in `quant_qf_fail`: list a hypothesis at its arguments, write the step by hand, or call `grind` — `grind_qf` finds no proof, but the goal may hold
src/GrindFail.antt:13:15: NoProofFound: in `shut_goal`: write the line `unfolding shut` under the signature, as its one such line: a trial run with it got past this refusal; list a lemma about the terms that it did not look into
  `grind` found no proof. It did not look into `shut`, so these may not break the goal: the goal fails, where it asks for `shut n ≡ n + 1`, at `shut n` = `2`, `n` = `0`
src/GrindFail.antt:21:20: NoProofFound: in `addn_zero_fail`: list a lemma about the terms that it did not look into — `grind` found no proof.
  It did not look into `addn n 0`, so these may not break the goal: the goal fails, where it asks for `addn n 0 ≡ n`, at `addn n 0` = `1`, `n` = `0`
src/GrindFail.antt:24:19: NoProofFound: in `grind_false`: change the statement, or bring in a hypothesis that rules out the values shown — `grind`: the goal does not follow.
  The hypotheses hold, and the goal fails, where it asks for `a + b ≡ a`, at `b` = `1`, `a` = `2`
src/GrindFail.antt:32:20: NoProofFound: in `option_false`: change the statement, or bring in a hypothesis that rules out the values shown
  `grind_qf`: the goal does not follow as it is posed here, where nothing but the type is known of `A`. The hypotheses hold, and the goal fails, where it asks for `o ≡ none`, at `o` = `some 0`, `is_some o` = `true`
src/GrindFail.antt: 3 declaration(s) admitted, 5 rejected, 0 with holes; …
```

五条拒绝各说明一个边界：

1. **`grind_qf` 不实例化量化假设**：`h : (k : ℕ) → f k ≤ 3` 不会被自动取到 `k = 7`。把 `h 7` 列进调用（`grind_qf (h 7)`）就通过；或者直接调用 `grind`。
2. **`grind` 不展开 opaque 定义**：`shut` 是普通定义，`grind` 只看得到 `shut n`。加 `unfolding shut` 后通过。拒绝里给出的模型值 `shut n = 2, n = 0` 是把 `shut n` 当未知函数时得到的，不是真实反例。
3. **`grind` 不做归纳**：`addn n 0 ≡ n` 需要对 `n` 归纳。`grind` 在 `n` 为变量时无法把 `addn n 0` 算成 `n`，只能报告“没有查看 `addn n 0`”。
4. **`grind` 会检查反例**：`grind_false` 的目标本身不成立，`grind` 给出 `b = 1, a = 2` 的具体反例。看到“the goal does not follow”时，先检查陈述是否写错。
5. **`grind_qf` 只从事实出发**：`option_false` 的假设是 `is_some o ≡ true`，但 `A` 是任意类型，`is_some (some a) ≡ true` 并不推出 `o ≡ none`；`grind_qf` 给出 `o = some 0` 的反例。

最后看 `steps n` 的边界。完整文件 `src/GrindStep.antt`：

```antt
from Prim.Native.Nat use ℕ, ◌+◌, ◌≤◌, ◌<◌
step_capped : (a b : ℕ) → a < b → a + 1 ≤ b
step_capped a b h = grind steps 10
step_raised : (a b : ℕ) → a < b → a + 1 ≤ b
step_raised a b h = grind steps 5000000
```

运行：

```sh
antt check --no-cache src/GrindStep.antt
```

输出：

```text
src/GrindStep.antt:4:21: TacticRefused: in `step_capped`: prove a part of the goal as a lemma of its own, with fewer hypotheses in reach; name the hypotheses that the call needs after `only`, `grind only (…)`: it then reads no others
  `grind` stopped at its own limit of 10 steps (`steps n` at the end of a call of `grind` sets it, up to 12800000), so the goal may hold
src/GrindStep.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes; …
```

`steps n` 设置的是**这次调用**的搜索步数，不是整条声明的 step limit。`grind` 的搜索默认 4,000,000 步，`steps 5000000` 把它抬高后通过。注意 `steps 10` 不是“先试 10 步，失败就自动换更多”；它直接以“stopped at its own limit”拒绝。实际写证明时，把 `steps n` 调小适合**故意让一个不合适的调用快速失败**（例如放在 `first_of` 的第一项），而不是用来“省时间”。

再看 `omega` 拒绝 `∨₁` 的输出。完整文件 `src/Or1Fail.antt`：

```antt
from Prim.Native.Nat use ℕ, ◌≤◌
from std.Logic use ◌∨₁◌
or1_omega : (a b : ℕ) → (a ≤ b) ∨₁ (b ≤ a)
or1_omega a b = omega
```

运行：

```sh
antt check --no-cache src/Or1Fail.antt
```

输出（长行截断）：

```text
src/Or1Fail.antt:5:17: TacticRefused: in `or1_omega`: `omega` does not read the goal: it is the data type `∥◌∥₁`. The goal is `a ≤ b ∨₁ b ≤ a`, which computes to `∥ a ≤ b ⊎ b ≤ a ∥₁`. …
src/Or1Fail.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; …
```

`omega` 明确说自己不读 `∥◌∥₁`；它只读 `⊎`。对 `∨₁` 目标，改用 `grind` 或 `grind_qf`。

## 底层机制：tactic 如何接到双向类型检查

AnTT 的双向检查分两种模式：`e ⇐ A` 是检查（已知期望类型 `A`），`e ⇒ A` 是综合（从项推出类型）。tactic 调用出现在某个检查位置，elaborator 已经知道当前 goal `G` 和上下文。它做的是：

```
elaborator 读到 `tactic L`（L 是参数列表）
        │
        ├─ 读 goal G、上下文 Γ、列表 L
        ├─ 把 (G, Γ, L) 打包成一次 task
        ├─ 在独立的 machine 上运行 Rust tactic
        │     └─ 得到候选项 t : G
        ├─ 把 t 作为普通项交回双向检查
        └─ kernel 独立检查 t 是否具有类型 G
```

这里没有“goal stack”，也没有“当前目标被替换成子目标”的可变状态。`docs/elaborator/s4-bidirectional-rules.md` §4.13 的原话是：tactic 是模块里的一个 item，名字按普通名字解析；调用给出一个普通 term，kernel 检查它；调用依赖 goal、context 和列表，不从类型 binder 取名字，调用之间不传递状态。`crates/antt-tactics/src/lib.rs` 开头也写明：每个 tactic 是一个“从调用 task 到答案”的函数，运行在自己的 machine 上；这里没有任何东西被信任，kernel 判断返回的 term。

四个引擎在源码里的结构：

- **`cc`**（`crates/antt-tactics/src/cc.rs`）：`graph` 保存视野里的项，`classes` 保存等价类及合并理由，`proof` 从等价类读出路径；`means` 按从便宜到贵的顺序引入更多等式：假设、record 字段、构造子单射/互异、η、计算、列出的项。`cc` 只处理 ground equation，不处理 λ、`→`、`×` 内部的结构（这些交给 `rw`/`simp`）。
- **`omega`**（`omega.rs` 及 `omega/`）：`read` 把目标与假设读成线性约束，`forms`/`atoms` 处理项的形状与原子，`solve` 做线性求解，`rules`/`lemmas` 处理列出的规则与引理。乘法先展开，展开后的单项式是原子；`/`、`%` 只贡献基本界。它读 `⊎` 并分情况，但不读 `∥◌∥₁` / `∨₁`。
- **`grind` / `grind_qf`**（`grind.rs` 及 `grind/`）：一次调用做若干轮 search。每轮把目标拆成 case，按固定顺序尝试 `means`：计算、等式合并、算术、case split、引理实例、构造值；每个 case 的增量记录在 trail 里，离开 case 时撤销。`grind_qf` 把 `ground` 设为真，跳过引理实例搜索。它不做归纳；递归函数只按“能算多少算多少”和列出的引理处理，最后才尝试展开一层递归。
- **`first_of`**（在 `antt-refiner` 的 `task/forms/row.rs`）：按顺序执行调用，第一个成功的调用给出项；前面的调用被拒绝时继续。`first_of` 的调用之间共享已经算出的东西，但每个调用仍然按自己的 goal/context/list 工作。

这也解释了 `steps n` 与 `--step-limit` 的区别：`steps n` 是 tactic 调用的内部搜索预算（默认 10,000,000 步；`grind` 的搜索默认 4,000,000 步，`steps n` 设置单次搜索步数，上限 12,800,000）；`--step-limit` 是声明/任务的外层预算（默认 50,000,000 步）。提高 `--step-limit` 不会给 tactic 更多内部步数；反过来，`steps n` 也不会改变声明的外层预算。

## 对比与取舍

| 工具 | 读什么 | 不读什么 | 适合的目标 | 主要成本/边界 |
|---|---|---|---|---|
| `cc` | 等式假设、列出的等式、record 字段、构造子单射/互异、η | `≤`/`<`、归纳、λ/`→`/`×` 内部、`≢`（要写 `h cc`） | 等式链、同余闭包、构造子冲突、Option/record 字段相等 | 等式多时等价类大；计算很长的假设会拖慢，用 `only` |
| `omega` | 原生 ℕ 上的 `≤`/`<`/`≡`/`≢`/`⊥`、线性算术、`⊎`、`/`/`%` 的界 | `std.Nat` unary、`∨₁`、非线性乘积的因子关系、归纳 | 线性不等式、整除边界、`min`/`max`/`pred`、`⊎` 选边 | 非线性项当原子；超过 64 个单项式当原子；不读 `∨₁` |
| `grind` | 等式、原生算术、Bool/Option/enum/`⊎` 分支、`∨₁`（最后手段）、引理实例、数据目标构造值 | 归纳、opaque 定义（要 `unfolding`）、path 构造子/索引族上的自动 split | 混合目标：算术 + 分支 + 引理；Bool/Option 条件反推；enum 分类 | 搜索可能很贵；大 record/长计算会拖慢；用 `only`、`steps n`、拆引理 |
| `grind_qf` | 同 `grind`，但只从假设/字段/列出的项出发 | 引理实例搜索、量化假设的自动实例化 | 已经把所有事实摆在上下文里的目标；Bool/Option/enum 穷举 | 需要手动列 `h 7` 这类实例；不猜引理 |

选择顺序可以记成：

```
目标只是等式 / 构造子冲突              -> cc
目标是原生线性算术 / ⊎ 选边              -> omega
目标混合了算术、分支、等式、引理实例      -> grind
事实都在上下文里，不想让它搜引理          -> grind_qf
便宜的先用，贵的兜底                     -> first_of (cc, omega, grind)
```

## 踩雷集锦

- **错误直觉**：`cc` 能证明所有“看起来相等”的目标。**正确认识**：`cc` 只证路径 `a ≡ b`。目标是 `a ≤ b` 时会得到 `RewriteNeedsPath`；目标需要归纳时 `cc` 也不会自动归纳。
- **错误直觉**：`omega` 能证明所有算术。**正确认识**：`omega` 只读 `Prim.Native.Nat` 上的线性算术；`a * b ≤ 12` 这种非线性目标会被当成原子，并给出“可能不是真实反例”的模型值。`std.Nat` 的 unary 数它也不读。
- **错误直觉**：`omega` 和 `grind` 一样能处理 `∨₁`。**正确认识**：`omega` 只读 `⊎`，遇到 `∨₁` 直接拒绝；`grind`/`grind_qf` 把 `∨₁` 当作截断，最后才打开。
- **错误直觉**：`grind` 会自动展开所有定义，也会做归纳。**正确认识**：普通定义默认 opaque，`grind` 不会展开；它也不做归纳。`addn n 0 ≡ n` 这类目标要用子句归纳，或者先证明对变量的引理。
- **错误直觉**：`grind_qf` 和 `grind` 只差速度。**正确认识**：`grind_qf` 不做引理实例搜索；`h : (k : ℕ) → f k ≤ 3` 不会自动取到 `f 7`，要写 `grind_qf (h 7)`。
- **错误直觉**：`steps n` 和 `--step-limit` 是一回事。**正确认识**：`steps n` 是单次 tactic 调用的搜索预算；`--step-limit` 是声明/任务的外层预算。`grind steps 10` 会在 10 步时以 `TacticRefused` 拒绝，不会自动改用更大预算。
- **错误直觉**：`cc` 会自动使用 `h : a ≢ b`。**正确认识**：`cc` 不读 `≢` 假设；在 `⊥` 目标上写 `h cc`，让 `cc` 先证 `a ≡ b`，再交给 `h`。

## 进阶：再往深一层

1. **`cc` 的 `only` 与字段**：当上下文里有一个计算很长的 record 或一个大数等式时，`cc` 可能花几百万步去计算字段。`cc only (h, r.field)` 只保留列出的项；把不用的假设绑定成 `_` 也能让它不在 reach 里。`cc` 还会在合并后按需重新计算构造子应用、数字、record 值和已应用的 λ；它不进入 λ、`→`、`×` 内部，这些结构用 `rw`/`simp`。
2. **`omega` 的乘法与除法**：`omega` 先把乘积展开，再把剩下的单项式当原子；`2 ^ suc k` 会读成 `2 * 2 ^ k`，在后续尝试里还会读 `2 ^ (k + 1)`、`a ^ 2` 和 `0 < 2 ^ k`。`/` 与 `%` 只给基本界；`i % n ≡ i` 从 `i < n` 需要 `grind`。如果要用“一个不等式乘以因子”，把乘好的引理列进去，例如 `omega (mul-le-mul_right l h)`；或者交给 `grind`，它会按因子比较乘积。
3. **`grind` 的搜索层次**：`grind` 先按“项现在的写法”尝试，再尝试可能丢证明的手段；它对 Bool/Option/enum 做穷举，对 `⊎` 分情况，对 `∨₁` 只在最后打开。它会对数据目标尝试构造值（枚举构造子、`false`、`0`、`1`、边界值、解方程的值），并用 note 告诉你它选了什么。在签名、`abbrev`、`unfoldable` 定义、`let` 的值、`where` 函数里，这种“选值”会等第一轮搜索失败后再做。
4. **`first_of` 的顺序**：把便宜且常成功的调用放前面（`first_of (cc, grind)`）；给注定失败的调用加小 `steps n`（`first_of (grind steps 10, omega)`）能让它快速失败并进入下一项。`grind` 的“does not follow”会终止这一行，除非后面的调用列了不止裸名字的引理/定义/集合/构造子。

## 动手练习

1. **同余闭包**：在 `CC.antt` 里加一条 `cc_pair : (p q : ℕ × ℕ) → p ≡ q → p.0 ≡ q.0`，用 `cc` 证明；再试 `cc_sym : (f : ℕ → ℕ) (a b : ℕ) → a ≡ b → f b ≡ f a`。
2. **`cc` 的否定**：证明 `cc_contra : (a b : ℕ) → a ≢ b → b ≡ a → ⊥`，用 `h cc`；然后故意写成 `= cc`，记录错误 kind。
3. **`omega` 的边界**：证明 `(a b : ℕ) → a ≤ 3 → b ≤ 4 → a + b ≤ 7`；再证明 `(a b : ℕ) → a ≤ 3 → b ≤ 4 → a * b ≤ 12`，先用 `omega` 看拒绝，再改 `grind`。
4. **`grind` 与 `∨₁`**：证明 `(a b : ℕ) → (a < b) ∨₁ (a ≡ b) ∨₁ (b < a)`，用 `grind`；再试 `omega`，记录 `omega` 的拒绝。
5. **`steps n`**：把 `GrindStep.antt` 的 `step_capped` 改成 `grind steps 1000`，观察是否通过；再用 `grind steps 1` 观察拒绝文案，说明 `steps n` 与 `--step-limit` 的区别。

## 本章重点整理

- `cc` 做等式同余闭包：读等式假设、列出的等式、record 字段、构造子单射/互异；不证 `≤`，不归纳，不读 `≢`（写 `h cc`），不进入 λ/`→`/`×` 内部。
- `omega` 做 `Prim.Native.Nat` 上的线性算术：读 `≤`、`<`、`≡`、`≢`、`⊥`、`⊎`，支持 `+`、`-`、`pred`、`min`、`max`、`/`、`%`；乘积展开后当原子；不读 `std.Nat` 与 `∨₁`。
- `grind` 组合等式、算术、case split、引理实例与数据目标构造；`grind_qf` 不搜索引理实例。两者都不做归纳，也不展开 opaque 定义。
- `⊎` 是带构造子信息的和类型；`∨₁` 是命题截断的析取。`omega` 只读 `⊎`；`grind`/`grind_qf` 能证明 `∨₁`。
- 拒绝类型：`NoProofFound`（找不到证明）、`RewriteNeedsPath`（`cc` 目标不是路径）、`TacticRefused`（tactic 不读/超预算/不成立）。读拒绝信息里的“没看什么”和模型值。
- `only` 限制这次调用读哪些假设；`steps n` 设置单次 tactic 调用的搜索预算；`--step-limit` 设置外层声明/任务预算。两者不要混淆。

## 自我检核

- [ ] 我能解释 `cc` 为什么能证明 `f (a + c) ≡ f (b + d)`，为什么拒绝 `a ≤ b`，以及 `h cc` 的含义。
- [ ] 我能解释 `omega` 为什么把 `a * b` 当原子，以及 `omega_nonlinear` 的模型值 `a = 0, b = 0, a * b = 13` 是怎么来的。
- [ ] 我能区分 `⊎` 与 `∨₁`，并说出 `omega` 与 `grind` 分别读哪个。
- [ ] 我能解释 `grind` 与 `grind_qf` 的区别，并说明为什么 `quant_qf_fail` 需要写 `h 7`。
- [ ] 我能解释 `grind` 为什么不能证明 `addn n 0 ≡ n`，以及 `shut_goal` 为什么需要 `unfolding shut`。

## 延伸阅读

- **[AnTT `docs/primer-tactics.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-tactics.md)** — 读 `cc L`、`omega L`、`grind L`、`grind_qf L`、`first_of` 与 “What a call tries before it refuses”。学每个 tactic 的精确读法、`only`/`steps n`、拒绝语义与尝试顺序；前提：本章例 1–3。
- **[AnTT `docs/primer.md` §6.3](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 “Arithmetic: `omega` for what is linear; no `linarith`, `ring`, `decide`”。学 `omega` 的边界、ℕ 定律在哪、`≤`/`<` 的三种写法；前提：本章例 2。
- **[AnTT `docs/elaborator/s4-bidirectional-rules.md` §4.13](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/s4-bidirectional-rules.md)** — 读 “Tactics and elaboration forms”。学 tactic 调用怎样接到双向检查、什么在 reach 里、`only` 与 `steps` 的规则；前提：Ch 2、Ch 3。
- **[AnTT `crates/antt-tactics/src/cc.rs`、`omega.rs`、`grind.rs`](https://github.com/anthropics/rattle/tree/main/antt/crates/antt-tactics/src)** — 读文件头的模块说明和 `cc`/`omega`/`grind` 的主函数。学同余闭包、线性求解、搜索与 case split 的实现结构；前提：本章的直觉与 Rust 阅读能力。
- **[AnTT `lib/native/src/OmegaExamples.antt`](https://github.com/anthropics/rattle/blob/main/antt/lib/native/src/OmegaExamples.antt)** — 读 `grows`、`a_chain`、`a_quotient`、`a_remainder`、`an_atom`、`a_pair`、`seven_splits_apart`。学 `omega` 能读的每种形状和“无关假设不参与”的边界；前提：本章例 2。

下一章把“证明目标”从等式与算术扩展到类型层级、上下文查找、回退和反射：`hlevel`、`assumption`、`first_of` 与 `reify`。

→ [Ch 19 — hlevel、assumption、first_of 与 reify](./19-hlevel-assumption-reify.md)
