# Ch 19 — hlevel、assumption、first_of 与 reify

> **目标**：理解 `hlevel`、`assumption`、`first_of` 与 `reify` 的分工；能用 `hlevel` 按类型结构证明 `IsProp`/`IsSet`/`Discrete`/`Dec`，用 `assumption` 从上下文组装目标，用 `first_of` 做回退，用 `reify` 写一个由 kernel 检查的反射求解器；并能解释“tactic 调用是项，不是 proof script”。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`，`antt` 与 `antt-core` 已按 Ch 0 构建。本章示例在 `/tmp/antt-agent-e/ch19proj` 的 `ch19proj` 项目中运行，`std` 挂载到 `/data/rattle/antt/lib`，项目文件启用 `"native-extensions": ["nat"]`。不同 commit 的错误文案和声明计数可能变化。

## 为什么需要这个？

Ch 18 的 `cc`、`omega`、`grind` 面向等式与算术。证明里还有四类反复出现的任务：

1. **类型层级**：`Color` 是集合吗？`Point` 的相等可判定吗？`hlevel` 按类型结构递归地证明 `IsProp T`、`IsSet T`、`Discrete T`、`Dec (a ≡ b)`。
2. **上下文组装**：目标的每个部件都已在假设或 record 字段里。`assumption` 按目标结构拆分，再去找现成项。
3. **回退**：先用便宜的方法，失败后再用更贵的方法。`first_of (cc, omega, grind)` 把多个调用排成一行，第一个成功的给出项。
4. **反射**：要证 `plus x y ≡ plus y x`、`plus (plus a b) (plus c d) ≡ plus (plus d c) (plus b a)` 这类等式。与其为每个等式手写路径，不如把表达式反射成 `Expr`，用 `run` 求值，再用一个 AnTT 写的求解器证明“两个表达式等价”。`reify` 负责构造表达式记录和 `run … e ≡ t` 路径；求解器本身是普通 AnTT 定义，最终由 kernel 检查。

这四者都体现 AnTT 的核心设计：**没有 proof script，tactic 是名字，调用是项**。`hlevel` 不维护“当前目标栈”，`first_of` 不保存“上一次失败状态”，`reify` 也不是宏展开；它们各自根据 goal、context 和列表返回一个项，kernel 独立检查。

## 先建立直觉

把四种调用想成四种“从目标到项”的转换：

```
hlevel:      目标 IsSet T / Discrete T / IsProp T / Dec (a ≡ b)
                └─ 按 T 的结构拆：函数、pair、record、data 字段、路径、⊥、∥A∥₁
                └─ 每一部分要么有结构规则，要么在上下文/列表里找到现成项
                └─ 没有 step count；每个部件尝试所有规则

assumption:  目标 G
                └─ 把 G 拆成部件（×、→、record 字段）
                └─ 每个部件在假设、列出的项、record 字段里按转换找
                └─ 不应用引理；不猜 witness

first_of:    first_of (c1, c2, ..., cn)
                └─ 依次运行 c1、c2、…；第一个成功的给出项
                └─ 前面的拒绝不会回滚后面的计算；调用之间共享已算结果

reify:       目标 = (xs : List A) × (e : Expr) × run f xs e ≡ s × run f xs e ≡ t
                └─ 构造 xs、e 和两条 run 路径
                └─ 交给 solver：by_sum (reify var) refl
                └─ solver 的结论 s ≡ t 由 kernel 检查
```

在双向检查里，`by_sum (reify var) refl` 就是一个普通应用项：`reify var` 先得到 `Read plus (plus x y) (plus y x)` 类型的记录，`refl` 得到 `Test q`，`by_sum` 再把它变成 `plus x y ≡ plus y x`。kernel 只检查整个应用项的类型。

## 例 1：hlevel 按类型结构证明层级

`hlevel` 读的目标是 `IsProp T`、`IsSet T`、`Discrete T` 或 `Dec (a ≡ b)`。它按 `T` 计算后的结构递归：

- 函数类型、tuple、record：由各部分推出；
- `⊥`、`∥ A ∥₁`、集合中的路径 `a ≡ b`、命题到集合：有内建规则；
- 无索引、无路径构造子的 data 类型：若构造子字段都是集合（递归字段除外），则 `T` 是集合；`Discrete T` 也可由字段推出，前提是后续字段不依赖前面的字段、递归字段不是函数；
- 以上都不行时，拒绝并指出剩下哪个部分；如果有 `unfolding` 行能打开定义，它会尝试。

完整文件 `src/HLevelCompact.antt`：

```antt
from std.Nat use ℕ, zero, suc
from std.HLevel use Discrete

data Color : Type 0 where
  red green blue : Color

data Tree : Type 0 where
  leaf : Tree
  node : Tree → Tree → Tree

record Point : Type 0 where
  x : ℕ
  y : ℕ

color_set : IsSet Color
color_set = hlevel

color_discrete : Discrete Color
color_discrete = hlevel

point_set : IsSet Point
point_set = hlevel

point_discrete : Discrete Point
point_discrete = hlevel

tree_set : IsSet Tree
tree_set = hlevel

prop_fn : (P : ℕ → Type 0) → ((n : ℕ) → IsProp (P n)) → (k : ℕ) → IsProp (P k × ((n : ℕ) → P n → P (suc n)) × ¬ P zero)
prop_fn P h k = hlevel
```

运行：

```sh
antt check --no-cache src/HLevelCompact.antt
```

输出：

```text
src/HLevelCompact.antt: 9 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

- `Color` 没有字段，`hlevel` 直接由 data 规则得到 `IsSet Color` 和 `Discrete Color`。
- `Point` 的字段都是 `ℕ`；`ℕ` 由 data 规则得到 `IsSet` 与 `Discrete`，再推出 `Point` 的 `IsSet` 与 `Discrete`。
- `Tree` 的递归字段 `Tree → Tree → Tree` 在集合规则里允许出现，所以 `tree_set` 通过；`hlevel` 不需要先知道 `Tree` 是集合。
- `prop_fn` 进入函数和 `×` 后，`P n`、`P (suc n)` 的 `IsProp` 来自假设 `h`，`¬ P zero` 的结论是 `⊥`，由内建规则闭合。

`hlevel` 没有 step count，也不做归纳。失败例子 `src/HLevelFail.antt` 把目标写成 `list_set_fail : (A : Type 0) → IsSet (List A)`，`list_set_fail A = hlevel`。运行 `antt check --no-cache src/HLevelFail.antt`：

```text
src/HLevelFail.antt:4:19: NoProofFound: `hlevel`: nothing proves `IsSet A`; list a lemma or a term that proves what is left, `hlevel (lemma)`, or bind a hypothesis that does (in `list_set_fail`)
src/HLevelFail.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

`List A` 是递归 data；`hlevel` 能证 `IsSet (List A)` 当且仅当能证 `IsSet A`（或者上下文里有一个 `IsSet A`）。但 `A` 是任意类型，`hlevel` 不会对 `A` 做归纳，也不会凭空证 `IsSet A`。正确写法是 `(A : Type 0) → IsSet A → IsSet (List A)`，再调用 `hlevel`；或者把 `IsSet A` 作为假设列进 `hlevel` 的列表。

## 例 2：assumption 按 goal 部件找现成项

`assumption` 的输入是目标、假设、列出的项和 record 字段。它把目标拆成部件（`×`、`→`、record 字段），对每个部件：两端转换相等时用 `refl`；否则在假设、列出的项、字段里找类型匹配的项；遇到函数类型就把参数加入上下文继续；遇到 record 就逐字段构造。它**不应用引理**，也**不猜 witness**。对于 `(n : ℕ) × P n`，它需要一个类型正好是这个 Σ 类型的现成项，不会自己找 `n`。

完整文件 `src/Assumption.antt`：

```antt
from std.Nat use ℕ, zero, suc
from std.Path use ◌≡◌

assume_parts : (P : ℕ → Type 0) (n : ℕ)
    → P n × (P zero × n ≡ zero)
    → (P (suc n) → n ≡ zero × P (suc n)) × n ≡ n
assume_parts P n c = assumption

assume_record : (A : Type 0) (x : A) → A → A
assume_record A x y = assumption
```

运行：

```sh
antt check --no-cache src/Assumption.antt
```

输出：

```text
src/Assumption.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

- `assume_parts`：上下文里有 `c : P n × (P zero × n ≡ zero)`。`assumption` 把 `c` 拆成 `c.0 : P n`、`c.1.0 : P zero`、`c.1.1 : n ≡ zero`。目标左部件进入参数 `p : P (suc n)` 后，`n ≡ zero` 来自 `c.1.1`，`P (suc n)` 来自 `p`；右部件 `n ≡ n` 由 `refl` 给出。
- `assume_record`：进入参数 `y : A` 后，`x : A` 和 `y : A` 都能用；`assumption` 优先取后绑定的 `y`，返回 `λ y. y`。

失败例子 `src/AssumptionFail.antt` 写的是 `assume_witness_fail : (P : ℕ → Type 0) (h : P zero) → (n : ℕ) × P n`，`assume_witness_fail P h = assumption`。运行 `antt check --no-cache src/AssumptionFail.antt`：

```text
src/AssumptionFail.antt:4:27: NoProofFound: in `assume_witness_fail`: `assumption`: nothing at hand has the type `(x : ℕ) × P x`
  list a term of that type, with its arguments and levels written; to apply lemmas, or to prove a record whose later fields depend on earlier ones, call `search`
src/AssumptionFail.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

`h : P zero` 不是 `(n : ℕ) × P n` 的项；`assumption` 不会用 `h` 去构造 witness。正确写法是给出 `(zero, h)`，或者用 `search`/`grind` 去找 witness（它们会尝试构造值）。

## 例 3：first_of 让便宜的方法先试

`first_of (c1, ..., cn)` 依次调用 `c1`、`c2`、…，第一个成功的调用给出项。前面的调用被拒绝时继续下一个；调用之间共享已经计算出的东西。`first_of` 本身没有 step count；每个被调用者的 `steps n` 仍然有效。

完整文件 `src/FirstOf.antt`：

```antt
from Prim.Native.Nat use ℕ, ◌+◌, ◌*◌, ◌≤◌, ◌<◌
from std.Path use ◌≡◌

first_comm : (a b : ℕ) → a * b ≡ b * a
first_comm a b = first_of (cc, omega)

first_cc_grind_eq : (a b : ℕ) → a * b ≡ b * a
first_cc_grind_eq a b = first_of (cc, grind)

first_omega_grind : (a b : ℕ) → a ≤ 3 → b ≤ 4 → a * b ≤ 12
first_omega_grind a b ha hb = first_of (omega, grind)

first_steps : (a b : ℕ) → a < b → a + 1 ≤ b
first_steps a b h = first_of (grind steps 10, omega)
```

运行：

```sh
antt check --no-cache src/FirstOf.antt
```

输出：

```text
src/FirstOf.antt: 4 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 6 of the kernel item(s) this session admitted
```

- `first_comm`：`cc` 不展开乘法，也没有交换律引理，先失败；`omega` 把 `a * b` 与 `b * a` 当原子并排序，证明相等。
- `first_cc_grind_eq`：`cc` 失败后，`grind` 按因子比较乘积；`grind` 比 `omega` 贵，所以放在第二位。
- `first_omega_grind`：`omega` 在非线性目标 `a * b ≤ 12` 上失败，`grind` 接着按因子比较，通过。
- `first_steps`：`grind steps 10` 故意给很小的搜索预算，让它快速失败；`omega` 用线性算术通过。

失败例子 `src/FirstOfFail.antt`：

```antt
from Prim.Native.Nat use ℕ, ◌+◌
from std.Path use ◌≡◌

first_all_fail : (a b : ℕ) → a ≡ b → a ≡ b + 1
first_all_fail a b h = first_of (cc, omega)

first_all_fail2 : (a b : ℕ) → a ≡ b → a ≡ b + 1
first_all_fail2 a b h = first_of (omega, cc)
```

运行 `antt check --no-cache src/FirstOfFail.antt`，输出（节选）：

```text
src/FirstOfFail.antt:5:34: NoProofFound: in `first_all_fail`: list the missing equation with its arguments, or rewrite by `rw` or `simp`
  `cc`: the equations do not join `a` to `b + 1`, by congruence, computation and the laws of constructors; 1 equation(s) were taken: `h`. …
src/FirstOfFail.antt:8:35: TacticRefused: in `first_all_fail2`: `omega`: the goal does not follow from what it read. All of that holds, and the goal fails, at `a` = 0, `b` = 0. It read 1 hypothesis about numbers. A fact that it needs may stand in no hypothesis: hand it over in the list, `omega h`
src/FirstOfFail.antt: 0 declaration(s) admitted, 2 rejected, 0 with holes; …
```

两条声明都失败，但显示的拒绝不同：`first_all_fail` 的第一项是 `cc`，所以显示 `cc` 的 `NoProofFound`；`first_all_fail2` 的第一项是 `omega`，所以显示 `omega` 的 `TacticRefused`。`first_of` 在所有调用都失败时，按规则显示“第一个能说明该改哪里”的拒绝，而不是把所有拒绝拼起来。

## 例 4：reify 把目标反射成表达式与求解器

`reify c` 的目标是一个记录：里面包含表达式、值列表（可选），以及每个表达式的路径 `run … e ≡ t`。参数 `c` 是原子的构造子（比如 `var`）。`reify` 会：把目标两边读成表达式树，构造 `Expr` 值；把遇到的原子放进列表 `xs`，按遇到顺序编号；为每个表达式构造路径 `run f xs e ≡ t`；返回整个记录项。然后你写一个 solver 引理，类型形如 `by_ring : {s t : A} (q : Read plus s t) → Test q ≡ true → s ≡ t`，调用方式是 `by_ring (reify var) refl`。

### 先看边界：`Read` 必须可展开

`reify` 在调用处需要展开目标类型和 `run`，所以 `Read` 和 `Test` 要用 `abbrev`。实测文件 `src/ReifyFail.antt` 在 `ReifySolver` 的基础上把 `Read` 改成普通定义，并写 `test_read : (x y : ℕ) → Read plus (plus x y) (plus y x)`，`test_read x y = reify var`。运行 `antt check --no-cache src/ReifyFail.antt` 输出：

```text
src/ReifyFail.antt:25:17: TacticRefused: in `test_read`: `reify`: no path `run … e ≡ t` is stuck on the field of type `Read plus (plus x y) (plus y x)`. The goal's type and the evaluator have to unfold here, and the call has to be the whole left end, under no binder: bind the goal's arguments first. It proves a record of expressions, perhaps a list of values, and paths `run … e ≡ t`, one for each expression
src/ReifyFail.antt: 5 declaration(s) admitted, 1 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

把 `Read` 改成 `abbrev Read` 后，`reify` 就能看到它的字段。报错还指出：`reify` 必须站在目标的最左端，不能在 λ 或 binder 下面；先把目标参数写成子句参数（`test_read x y = reify var`），而不是把 `reify` 放进 λ 里。

### 完整反射求解器：`plus` 的交换律、结合律与四项等式

下面的求解器把 `plus` 表达式反射成 `Expr`，用 `flatten` 收集所有变量，用 `insert`/`sort` 排序，用 `same` 比较排序后的列表，再用 `same-sound` 把 `same ... ≡ true` 变成列表相等，最后通过 `run-norm` 和 `sum` 的和等式得到原目标。完整文件 `src/ReifySolverCompact.antt`：

```antt
from std.Nat use ℕ, zero, suc, ◌+◌, add_comm, add_assoc, zero-add
from std.List use List, [], ◌∷◌, ◌++◌
from std.Path use ◌≡◌, refl, sym, ap, ap₂, ◌∙◌
from std.Bool use Bool, true, false, cond, ◌&&◌, and-eq-true_iff, false≢true

data Expr : Type 0 where
  var : ℕ → Expr
  op : Expr → Expr → Expr

abbrev nth : List ℕ → ℕ → ℕ
nth [] i = zero
nth (x ∷ xs) zero = x
nth (x ∷ xs) (suc i) = nth xs i

abbrev run : (ℕ → ℕ → ℕ) → List ℕ → Expr → ℕ
run f xs (var i) = nth xs i
run f xs (op a b) = f (run f xs a) (run f xs b)

plus : ℕ → ℕ → ℕ
plus a b = a + b

plus-zero : (a : ℕ) → plus a zero ≡ a
unfolding plus
plus-zero a = refl

plus-zero_left : (a : ℕ) → plus zero a ≡ a
unfolding plus
plus-zero_left a = zero-add a

plus-comm : (a b : ℕ) → plus a b ≡ plus b a
unfolding plus
plus-comm a b = add_comm a b

plus-assoc : (a b c : ℕ) → plus (plus a b) c ≡ plus a (plus b c)
unfolding plus
plus-assoc a b c = add_assoc a b c

plus-swap : (a b c : ℕ) → plus a (plus b c) ≡ plus b (plus a c)
plus-swap a b c = sym (plus-assoc a b c) ∙ ap (λ x. plus x c) (plus-comm a b) ∙ plus-assoc b a c

abbrev ble : ℕ → ℕ → Bool
ble zero _ = true
ble (suc _) zero = false
ble (suc a) (suc b) = ble a b

ble-antisym : (a b : ℕ) → ble a b ≡ true → ble b a ≡ true → a ≡ b
ble-antisym zero zero p q = refl
ble-antisym zero (suc b) p q = absurd (false≢true q)
ble-antisym (suc a) zero p q = absurd (false≢true p)
ble-antisym (suc a) (suc b) p q = ap suc (ble-antisym a b p q)

abbrev insert : ℕ → List ℕ → List ℕ
insert x [] = x ∷ []
insert x (y ∷ ys) = cond (ble x y) (x ∷ y ∷ ys) (y ∷ insert x ys)

abbrev sort : List ℕ → List ℕ
sort [] = []
sort (x ∷ xs) = insert x (sort xs)

abbrev flatten : Expr → List ℕ
flatten (var i) = i ∷ []
flatten (op a b) = flatten a ++ flatten b

abbrev norm : Expr → List ℕ
norm e = sort (flatten e)

abbrev same : List ℕ → List ℕ → Bool
same [] [] = true
same [] (_ ∷ _) = false
same (_ ∷ _) [] = false
same (x ∷ xs) (y ∷ ys) = (ble x y && ble y x) && same xs ys

same-sound : (l m : List ℕ) → same l m ≡ true → l ≡ m
same-sound [] [] p = refl
same-sound [] (y ∷ ys) p = absurd (false≢true p)
same-sound (x ∷ xs) [] p = absurd (false≢true p)
same-sound (x ∷ xs) (y ∷ ys) p =
  let k = (and-eq-true_iff (ble x y && ble y x) (same xs ys)).0 p in
  let j = (and-eq-true_iff (ble x y) (ble y x)).0 k.0 in
  ap₂ (λ a b. a ∷ b) (ble-antisym x y j.0 j.1) (same-sound xs ys k.1)

abbrev sum : List ℕ → List ℕ → ℕ
sum xs [] = zero
sum xs (i ∷ is) = plus (nth xs i) (sum xs is)

sum-append : (xs : List ℕ) (l m : List ℕ) → sum xs (l ++ m) ≡ plus (sum xs l) (sum xs m)
sum-append xs [] m = sym (plus-zero_left (sum xs m))
sum-append xs (i ∷ is) m = ap (λ x. plus (nth xs i) x) (sum-append xs is m) ∙ sym (plus-assoc (nth xs i) (sum xs is) (sum xs m))

sum-insert : (xs : List ℕ) (x : ℕ) (l : List ℕ) → sum xs (insert x l) ≡ plus (nth xs x) (sum xs l)
sum-insert xs x [] = refl
sum-insert xs x (y ∷ ys) = go (ble x y) (sum-insert xs x ys)
  where
    go : (b : Bool) → sum xs (insert x ys) ≡ plus (nth xs x) (sum xs ys) → sum xs (cond b (x ∷ y ∷ ys) (y ∷ insert x ys)) ≡ plus (nth xs x) (sum xs (y ∷ ys))
    go true ih = refl
    go false ih = ap (λ z. plus (nth xs y) z) ih ∙ plus-swap (nth xs y) (nth xs x) (sum xs ys)

sum-sort : (xs : List ℕ) (l : List ℕ) → sum xs (sort l) ≡ sum xs l
sum-sort xs [] = refl
sum-sort xs (x ∷ xs') = sum-insert xs x (sort xs') ∙ ap (λ z. plus (nth xs x) z) (sum-sort xs xs')

run-flat : (xs : List ℕ) (e : Expr) → run plus xs e ≡ sum xs (flatten e)
run-flat xs (var i) = sym (plus-zero (nth xs i))
run-flat xs (op a b) = ap₂ plus (run-flat xs a) (run-flat xs b) ∙ sym (sum-append xs (flatten a) (flatten b))

run-norm : (xs : List ℕ) (e : Expr) → run plus xs e ≡ sum xs (norm e)
run-norm xs e = run-flat xs e ∙ sym (sum-sort xs (flatten e))

abbrev Read : (ℕ → ℕ → ℕ) → ℕ → ℕ → Type 0
Read f s t = (xs : List ℕ) × (a : Expr) × (b : Expr) × (run f xs a ≡ s) × (run f xs b ≡ t)

abbrev Test : {s t : ℕ} (q : Read plus s t) → Type 0
Test (xs, a, b, p, r) = same (norm a) (norm b) ≡ true

by_sum : {s t : ℕ} (q : Read plus s t) → Test q → s ≡ t
by_sum (xs, a, b, p, r) h = sym p ∙ run-norm xs a ∙ ap (λ l. sum xs l) (same-sound (norm a) (norm b) h) ∙ sym (run-norm xs b) ∙ r

comm : (x y : ℕ) → plus x y ≡ plus y x
comm x y = by_sum (reify var) refl

assoc : (x y z : ℕ) → plus (plus x y) z ≡ plus x (plus y z)
assoc x y z = by_sum (reify var) refl

four : (a b c d : ℕ) → plus (plus a b) (plus c d) ≡ plus (plus d c) (plus b a)
four a b c d = by_sum (reify var) refl
```

运行：

```sh
antt check --no-cache src/ReifySolverCompact.antt
```

输出：

```text
src/ReifySolverCompact.antt: 29 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

求解器的证明链：

```
comm x y = by_sum (reify var) refl
              │
              ├─ reify var : Read plus (plus x y) (plus y x)
              │     q = (xs, a, b, p, r)
              │     p : run plus xs a ≡ plus x y
              │     r : run plus xs b ≡ plus y x
              ├─ refl : Test q  （即 same (norm a) (norm b) ≡ true）
              └─ by_sum q h : plus x y ≡ plus y x
                    sym p                  : plus x y ≡ run plus xs a
                    run-norm xs a          : run plus xs a ≡ sum xs (norm a)
                    ap (λ l. sum xs l) (same-sound … h)
                                           : sum xs (norm a) ≡ sum xs (norm b)
                    sym (run-norm xs b)    : sum xs (norm b) ≡ run plus xs b
                    r                      : run plus xs b ≡ plus y x
```

这里的关键是：**`reify` 只负责构造表达式和路径；真正的等式证明是 `same-sound`、`run-norm`、`sum-sort` 这些普通 AnTT 引理，最后由 kernel 检查**。如果求解器写错，kernel 会拒绝。在原始 `ReifySolver.antt` 的副本末尾追加：

```antt
bad : (x y : ℕ) → plus x y ≡ plus x x
bad x y = by_sum (reify var) refl
```

运行 `antt check --no-cache src/FailReify.antt` 得到：

```text
src/FailReify.antt:148:30: TypeMismatch: in `bad`: expected type `false ≡ true`, but this has type `false ≡ false`
  computed as far as they go, the two types are `Path Bool false true` (expected) and `Path Bool false false` (found)
  both types are shown computed, as a hole's goal is
src/FailReify.antt:148:19: note: `reify` took as atoms 0: `x`, 1: `y` (in `bad`)
src/FailReify.antt: 30 declaration(s) admitted, 1 rejected, 0 with holes; …
```

`same (norm a) (norm b)` 算成 `false`，而 `by_sum` 要求 `Test q` 为 `true`；于是 `refl` 的类型不匹配。这个失败正好说明反射求解器是“可检查的”：求解器不会因为 `reify` 生成了表达式就自动相信结论，kernel 仍然检查 `Test q` 和 `by_sum` 的类型。

## 底层机制：调用是项，不是 proof script

- **tactic 是 item，调用是 term**：`Prim` 导出 `hlevel`、`assumption`、`first_of`、`reify` 等名字。调用它们时，elaborator 读 goal、context 和列表，运行对应的 Rust 代码，得到一个普通项，然后交回双向检查。kernel 不知道“这是 tactic 返回的”，它只检查项的类型。
- **没有可变 goal state**：没有“当前目标栈”，没有“把目标替换成子目标”的状态。每次调用只根据它所在位置的 goal、能写出的变量和列表工作；调用之间不传递状态。`first_of` 看起来像“依次尝试”，但每次尝试都是一次独立的调用，结果是一个项。
- **`hlevel`**（`crates/antt-tactics/src/hlevel.rs`）：按类型结构递归，尝试所有规则，没有 step count；每个部件要么由结构规则闭合，要么由假设/列出的项/引理闭合。它不做归纳，所以 `IsSet (List A)` 需要 `IsSet A` 作为假设或引理。
- **`assumption`**（`assumption.rs`）：按目标的部件找现成项，支持假设、列出的项、record 字段（包括嵌套字段）；它不应用引理，也不猜 witness。拒绝时最多列出 12 个未证明的部件。
- **`first_of`**（`antt-refiner` 的 `task/forms/row.rs`）：依次执行调用，第一个成功的给出项；前面的拒绝继续。调用之间共享计算。`grind` 的“does not follow”会结束这一行，除非后面的调用列了不止裸名字。
- **`reify`**（`reify.rs`）：读目标类型，把目标字段和构造子字段放进同一个上下文；按构造子逐个计算 `run` 的子句，构造表达式记录和 `run … e ≡ t` 路径。`run` 和原子的查找必须在调用处展开，操作不能展开；`Read`/`Test` 用 `abbrev`；原子按遇到顺序编号，所以 `Test` 不应依赖编号。

关于“没有可变 goal state”的一个直接证据：`hlevel`、`assumption`、`first_of` 没有 step count，而其他 tactic 的调用各自有 10,000,000 步的预算（`steps n` 可改）。如果它们共享一个全局目标状态，就很难解释为什么预算、`only` 列表、`steps n` 都是“这次调用”的参数。AnTT 的模型是：每次调用都是一个独立 task，有自己的 goal、context、list 和 machine；返回的项再由 kernel 检查。

## 对比与取舍

| 工具 | 目标形状 | 搜索方式 | 不做什么 | 适合的场景 | 主要边界 |
|---|---|---|---|---|---|
| `hlevel` | `IsProp T`、`IsSet T`、`Discrete T`、`Dec (a ≡ b)` | 按类型结构递归，尝试所有规则，无 step count | 不做归纳；不证任意 `T` 的层级 | data/record/函数/路径的层级；`ℕ`、`Color`、`Point`、`Tree` | `IsSet (List A)` 需要 `IsSet A`；大 record 可能需要列引理 |
| `assumption` | 任意目标，按 `×`/`→`/record 部件拆 | 在假设、列出的项、字段里按转换找 | 不应用引理；不猜 witness | 目标部件都在上下文里；record 组装；函数引入 | `(n : ℕ) × P n` 需要现成项；嵌套字段有深度限制 |
| `first_of` | 任意目标 | 依次调用，第一个成功 | 不合并多个证明；不自动调顺序 | 便宜方法先试、贵方法兜底；`steps n` 快速失败 | 顺序影响结果与成本；所有失败时显示第一个合适拒绝 |
| `reify` | 含 `run … e ≡ t` 的记录目标 | 构造表达式、列表和路径，交给 solver | 不自己证明等式；不展开操作 | 交换律/结合律/排序等反射证明 | `Read`/`Test`/`run` 要展开；调用要在最左端；原子编号不保证 |

选择顺序：类型层级用 `hlevel`；目标部件都在上下文或字段里用 `assumption`；按成本回退用 `first_of`；表达式等式用 `Expr + run + solver` 再 `reify`。

## 踩雷集锦

- **错误直觉**：`hlevel` 能证明任意 `List A` 是集合。**正确认识**：`hlevel` 不做归纳；`IsSet (List A)` 需要 `IsSet A` 在上下文或列表里。把 `IsSet A` 作为假设，或者先证 `(A : Type 0) → IsSet A → IsSet (List A)`。
- **错误直觉**：`assumption` 会帮我找 witness。**正确认识**：`assumption` 不猜值。目标是 `(n : ℕ) × P n` 时，它要求上下文里已有一个该 Σ 类型的项；构造 witness 用 `search` 或 `grind`。
- **错误直觉**：`first_of` 失败时会显示所有调用的错误。**正确认识**：所有调用都失败时，`first_of` 按规则显示一个最合适的拒绝（通常是第一个能说明该改哪里的）。调整顺序会改变你看到的错误。
- **错误直觉**：`first_of` 会自动让每个调用“便宜地失败”。**正确认识**：`grind` 的失败可能要花很多步；给注定失败的调用写 `steps n`（如 `grind steps 10`）才会让它快速失败。
- **错误直觉**：`reify` 只要目标形状对就行，`Read` 写成普通定义也可以。**正确认识**：`reify` 需要在调用处展开目标类型和 `run`；`Read`/`Test` 要用 `abbrev`，`run` 和原子查找要展开，操作不能展开。
- **错误直觉**：`reify` 的求解器可以信任自己的判断。**正确认识**：`reify` 只构造表达式和路径；solver 的结论是普通项，由 kernel 检查。求解器写错会得到 `TypeMismatch`，比如 `bad : plus x y ≡ plus x x`。
- **错误直觉**：`hlevel`/`assumption` 的“没有 step count”意味着它们不会变慢。**正确认识**：它们没有 tactic 内部步数上限，但仍然受外层任务限制；上下文里有计算很长的假设时，用 `only` 或把该假设绑定成 `_`。

## 进阶：再往深一层

1. **`hlevel` 的规则表**：`hlevel.rs` 里的 `LEVELS` 列出了内建规则（`retract_prop`、`retract_set`、`path_prop`、`prop_path`、`Σ_prop`、`Π_prop`、`⊥_prop`、`∥∥₁_prop`、`×_discrete`、`prop→set` 等）。`hlevel` 会先尝试列出的引理/项，再尝试自己的规则；它还会把 `Discrete T` 用于 `Dec (a ≡ b)`，把 `hedberg` 用于从 `Discrete A` 得到 `IsSet A`。
2. **`assumption` 的字段遍历**：`assumption` 会先把目标拆成部件，再按“没有字段 → 近字段 → 全部字段”的顺序尝试，这样即使上下文中有一个与目标同类型的字段，也能构造出 record。它最多列出 12 个未证明的部件；对于 `Type 0` 以上的 record，只有在列出的项或 `open p use *` 打开时才进入。
3. **`first_of` 的共享与顺序**：`first_of` 的调用之间共享已经算出的东西；一个后面的调用可能因为前面的计算而更快，也可能因为前面的计算而失败。把单独能通过的调用放第一位（`first_of (cc, grind)`）；`grind` 的“does not follow”会终止这一行，除非后面的调用列了更多非裸名字的项。
4. **反射求解器的设计**：`ReifySolver` 用 `flatten` 收集变量、`sort`/`insert` 排序、`same` 比较排序后的列表，再用 `same-sound` 把布尔测试转成列表相等，用 `run-norm` 把 `run` 转成 `sum`，最后用 `sum-sort`/`sum-append` 证明求和不变。在 `ReifySwap.antt` 中追加 `swap : (a b c : ℕ) → plus a (plus b c) ≡ plus b (plus a c)` 与 `swap a b c = by_sum (reify var) refl`，实测 `antt check --no-cache src/ReifySwap.antt` 输出 `31 declaration(s) admitted`。
5. **`reify` 的限制**：`run` 每次匹配一个构造子；不能有 record/tuple pattern 或 mutual catch-all；`where` helper 不能直接调用外层函数名，IH 作为参数传入；`std` 的 `&&`、`||`、`not`、`cond`、`++` 是 `abbrev`，如果 `run` 的某个子句直接对字段应用它们，那个子句不会被使用；需要定义 shut 副本（如 `◌∧b◌`）并用 `simp` 把目标改写到 shut 副本，再在 `unfold` 后使用。

## 动手练习

1. **`hlevel` 的假设**：把 `HLevelFail.antt` 改成 `(A : Type 0) → IsSet A → IsSet (List A)`，用 `hlevel` 证明；再证明 `(A : Type 0) → Discrete A → Discrete (List A)`，看看 `hlevel` 需要哪个引理。
2. **`hlevel` 的 `Option`**：证明 `IsSet (Option Color)` 与 `Discrete (Option Color)`（`Extra.antt` 已验证可通过）；再试 `IsSet (Option A)` 在 `A` 任意时，记录拒绝。
3. **`assumption` 的边界**：证明 `assume_witness_fail` 的正确版本 `(P : ℕ → Type 0) (h : P zero) → (n : ℕ) × P n`，用 `(zero, h)`；再写一个需要 record 组装的例子，用 `assumption`。
4. **`first_of` 的顺序**：把 `first_all_fail2` 改成 `first_of (grind, cc)`，观察拒绝如何变化；再给 `grind` 加 `steps 10`，观察是否更快失败。
5. **反射求解器加一条**：在 `ReifySolverCompact.antt` 里加 `swap`，检查是否通过；再故意写一条错误的 `bad : (x y : ℕ) → plus x y ≡ plus x x`，记录 `TypeMismatch`。
6. **`Read` 的展开**：把 `ReifySolverCompact.antt` 的 `abbrev Read` 改成普通 `Read`，运行 check，记录 `reify` 的拒绝；再改回 `abbrev`。

## 本章重点整理

- `hlevel` 按类型结构证明 `IsProp T`、`IsSet T`、`Discrete T`、`Dec (a ≡ b)`；无 step count，不做归纳，`IsSet (List A)` 需要 `IsSet A`。
- `assumption` 按目标部件从假设、列出的项和 record 字段找现成项；不应用引理，不猜 witness。
- `first_of (c1, ..., cn)` 依次调用，第一个成功给出项；调用之间共享计算；所有失败时显示一个合适的拒绝；`steps n` 让注定失败的调用快速失败。
- `reify c` 构造表达式记录、值列表和 `run … e ≡ t` 路径；solver 引理类型形如 `by_rule : {s t} (q : Read f s t) → Test q ≡ true → s ≡ t`，调用为 `by_rule (reify var) refl`。
- `Read`/`Test`/`run` 必须在调用处展开（用 `abbrev` 或 `unfoldable`）；`run` 的操作不能展开；`reify` 调用要在目标最左端，不能放在 binder 下面。
- tactic 调用是普通项，不是 proof script：没有可变 goal state；调用依赖 goal、context、list；返回的项由 kernel 检查。`reify` 的求解器写错会被 kernel 拒绝。

## 自我检核

- [ ] 我能解释 `hlevel` 为什么能证明 `IsSet Tree` 和 `Discrete Point`，以及为什么 `IsSet (List A)` 需要 `IsSet A`。
- [ ] 我能说出 `assumption` 为什么不能证明 `(n : ℕ) × P n` 从 `P zero`，以及正确写法。
- [ ] 我能解释 `first_of (cc, omega)` 和 `first_of (omega, cc)` 在都失败时为什么显示不同的拒绝。
- [ ] 我能解释 `reify` 的目标形状、`Read`/`Test` 为什么用 `abbrev`，以及 `by_sum (reify var) refl` 的类型检查过程。
- [ ] 我能解释 `same-sound`、`run-norm`、`sum-sort` 在反射求解器里各自的作用。
- [ ] 我能从 `docs/elaborator/s4-bidirectional-rules.md` §4.13 解释“tactic 调用是项、没有可变 goal state”。

## 延伸阅读

- **[AnTT `docs/primer-tactics.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-tactics.md)** — 读 `hlevel L`、`assumption L`、`first_of`、`reify c` 四节。学每个 tactic 的精确规则、`only`/`steps n`、`reify` 的 `run`/`Read`/`Test` 约束；前提：本章例 1–4。
- **[AnTT `docs/elaborator/s4-bidirectional-rules.md` §4.13](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/s4-bidirectional-rules.md)** — 读 “Tactics and elaboration forms”，特别是 R4.13.2–R4.13.7。学调用怎样读文本、什么在 reach 里、tactic 的 task 如何独立运行；前提：Ch 2、Ch 3。
- **[AnTT `crates/antt-tactics/src/hlevel.rs`、`assumption.rs`、`reify.rs`](https://github.com/anthropics/rattle/tree/main/antt/crates/antt-tactics/src)** — 读文件头说明、`LEVELS`、`assumption` 的 `Try`、`reify` 的 `Former`/`Reader`。学层级规则、字段遍历、表达式反射的实现；前提：本章的直觉与 Rust 阅读能力。
- **[AnTT `docs/primer.md` §5](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 “Paths, propositions, sets: `≡`, `refl`, `sym`, `∙`, `ap`, `subst`, `fun_ext`, `IsProp`, `IsSet`, `∥◌∥₁`”。学 `IsProp`/`IsSet`/`Discrete` 的定义与路径操作；前提：Ch 10、Ch 11。
- **[AnTT `lib/src/List.antt` 与 `lib/src/HLevel.antt`](https://github.com/anthropics/rattle/tree/main/antt/lib/src)** — 读 `IsSet`、`Discrete`、`hedberg`、`Σ_prop_discrete`、`prop→set` 的定义与引理。学 `hlevel` 依赖的库引理；前提：本章例 1。

下一章离开 tactic 的“高层证明”，回到最基础的 `ℕ`：`std.Nat` 的 unary 表示、`Prim.Native.Nat` 的原生计算、`≤`/`<`、为什么计算会卡住，以及索引类型的递归陷阱。

→ [Ch 20 — 算术、nat 与“为什么不算”](./20-arithmetic-nat-stuck.md)
