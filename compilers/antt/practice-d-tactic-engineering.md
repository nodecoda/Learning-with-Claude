# Practice D — Tactic 证明工程与慢检查调优

> **目标**：在一个可检查的 AnTT 项目里组合 `rw`、`simp`、`search`、`cc`、`omega`、`grind`、`grind_qf`、`hlevel`、`assumption`、`first_of` 与 `reify`，交付 `Arith`、`Level`、`Reflect`、`SlowBefore`、`SlowAfter` 五个模块；用失败测试锁定边界，并用 `antt report` 与 `--step-limit` 证明慢检查优化的效果。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`，`antt` 与 `antt-core` 已按 Ch 0 构建。参考解答在 `/tmp/antt-agent-e/practiceproj` 中运行，`std` 挂载到 `/data/rattle/antt/lib`，项目文件启用 `"native-extensions": ["nat"]`。不同机器、缓存状态与 commit 的耗时和错误文案会变化。

## 动手练习

你要创建一个名为 `practice_d` 的项目，最终目录如下：

```text
practice_d/
  antt-project.json
  src/
    Lib.antt
    Arith.antt
    Level.antt
    Reflect.antt
    SlowBefore.antt
    SlowAfter.antt
```

`antt-project.json` 必须精确写成：

```json
{"name":"practice_d","src":"src","mounts":{"std":"/data/rattle/antt/lib"},"native-extensions":["nat"]}
```

`src/Lib.antt` 必须把五个模块都列出来：

```antt
mod Arith
mod Level
mod Reflect
mod SlowBefore
mod SlowAfter
```

### 模块交付清单

| 模块 | 声明数 | 必须覆盖的内容 | 允许/建议 tactic |
|---|---:|---|---|
| `Arith.antt` | 17 | `rw`、`simp`、`search`、`cc`、`omega`、`grind_qf`、`grind`、`first_of`；Bool/Option/enum 分支 | `rw`、`simp`、`search`、`cc`、`omega`、`grind`、`grind_qf`、`first_of` |
| `Level.antt` | 14 | `IsSet`/`Discrete`/`Dec`、record、递归 data、`assumption` 组装 | `hlevel`、`assumption` |
| `Reflect.antt` | 30 | `Expr`、`run`、`norm`、`same`、`sum`、`by_sum`；`comm`、`assoc`、`four` | `reify` + 普通 AnTT 引理 |
| `SlowBefore.antt` | 2 | native `count` 与直接 `refl` 的 `slow` | `unfolding` + `refl` |
| `SlowAfter.antt` | 3 | `count`、`count-id`、`slow_fast` | 归纳引理 + `ap` |
| `Lib.antt` | 0 | 只列 `mod` | 无 |

精确要求：

1. `Arith.antt` 必须包含这些声明：`add_zero`、`rw_rewrite`、`simp_rewrite`、`search_rewrite`、`cc_chain`、`cc_option`、`cc_apart`、`omega_chain`、`omega_choice`、`omega_div`、`and_true`、`or_true`、`is_some`、`option_witness`、`Color`、`color_split`、`first_comm`。`option_witness` 的 `is_some` 要用 `unfolding is_some`。
2. `Level.antt` 必须包含：`Color`、`Tree`、`Point`、`color_set`、`color_discrete`、`color_dec`、`point_set`、`point_discrete`、`tree_set`、`nat_set`、`nat_discrete`、`prop_fn`、`assume_parts`、`assume_record`。
3. `Reflect.antt` 必须包含完整求解器与 `comm`、`assoc`、`four`；`Read`/`Test` 用 `abbrev`，`reify` 调用必须在目标最左端。
4. `SlowBefore.antt` 的 `slow` 必须写成 `unfolding count` 下的 `refl`；`SlowAfter.antt` 的 `slow_fast` 必须调用 `count-id 100000`，不能直接写 `refl`。
5. 最终不得留 hole，不得用 `assume` 绕过目标；`antt check --allow-holes` 只用于工作模式，收尾必须运行 plain `antt check src`，exit status 为 0。
6. 不得修改 `std` 库；所有自定义定义放在自己的模块里。

## 先建立直觉

把这次练习想成三条并行的工作流，最后在 `Lib.antt` 汇合：

```
Arith  ── rw/simp/search -> cc -> omega -> grind/grind_qf -> first_of
Level  ── hlevel 按类型结构 -> assumption 按目标部件组装
Reflect ─ Expr/run/norm/same/sum -> by_sum -> comm/assoc/four

SlowBefore ── count 100000，slow = refl           （K 很大，50k 限制会失败）
SlowAfter  ── count-id 100000，slow_fast = count-id 100000（K 很小，50k 通过）
```

`Arith` 训练“选对 tactic”；`Level` 训练“按结构证明层级”；`Reflect` 训练“把求解器写成可检查的普通项”；`SlowBefore`/`SlowAfter` 训练“先看 report，再决定加引理还是加预算”。

## 分步指导

1. **建项目与骨架**：创建 `antt-project.json`、`src/Lib.antt` 和五个空模块；先跑 `antt check --allow-holes src`，确认模块图和挂载正确。工作模式允许 hole，方便逐条添加声明；收尾必须回到 plain `antt check src`。
2. **完成 `Arith.antt`**：从 `rw`/`simp`/`search` 三条重写开始，再加 `cc` 链、`cc_option`、`cc_apart`；随后写 `omega` 线性目标、`omega_choice` 的 `⊎`、`omega_div` 的除法；最后写 `grind_qf`/`grind` 的 Bool、Option、enum 分支和 `first_of (cc, omega)`。每加一组就单独 check 一次。
3. **完成 `Level.antt`**：先用 `hlevel` 证 `Color`、`Point`、`Tree`、`ℕ` 的 `IsSet`/`Discrete`/`Dec`，再写 `prop_fn`；最后用 `assumption` 写 `assume_parts` 与 `assume_record`。遇到 `IsSet (List A)` 这类目标，先问“上下文里有没有 `IsSet A`”。
4. **完成 `Reflect.antt`**：先写 `Expr`、`nth`、`run`、`plus` 与 `plus-*` 引理；再写 `ble`/`insert`/`sort`/`flatten`/`norm`/`same`；接着写 `same-sound`、`sum`、`sum-append`、`sum-insert`、`sum-sort`、`run-flat`、`run-norm`；最后写 `Read`、`Test`、`by_sum` 与 `comm`/`assoc`/`four`。`Read`/`Test` 必须用 `abbrev`。
5. **完成慢检查对照**：写 `SlowBefore` 与 `SlowAfter`，先跑 `antt report --no-cache src/SlowBefore.antt` 和 `SlowAfter.antt`，记录 E/K；再跑 `--step-limit 50000` 对整库与 `SlowAfter`，确认只有 `SlowBefore.slow` 超限。最后跑 plain `antt check src` 与 `antt report --no-cache src` 留下证据。

## 测试组

### 组 1：全库通过

```sh
antt check --no-cache src
```

参考解答实测输出：

```text
src/Arith.antt: 17 declaration(s) admitted, 0 rejected, 0 with holes
src/Level.antt: 14 declaration(s) admitted, 0 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
src/Reflect.antt: 30 declaration(s) admitted, 0 rejected, 0 with holes
src/SlowAfter.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
src/SlowBefore.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `practice_d`: 6 module(s), 66 declaration(s) admitted, 0 not, with 34 module(s) of its dependencies (34 elaborated); native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 28 kernel item(s) of this library or of what it reaches
antt-project.json: 1 library checked together: 6 module(s), 66 declaration(s) admitted, 0 not, in 1.13 s
```

exit status 是 `0`。验收要求：6 个模块、66 条声明全部 admitted，0 rejected，0 holes。

### 组 2：慢检查与 step limit

整库在 50,000 步限制下：

```sh
antt check --no-cache --step-limit 50000 src
```

输出（节选）：

```text
src/Arith.antt: 17 declaration(s) admitted, 0 rejected, 0 with holes
src/Level.antt: 14 declaration(s) admitted, 0 rejected, 0 with holes
src/Reflect.antt: 30 declaration(s) admitted, 0 rejected, 0 with holes
src/SlowAfter.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
src/SlowBefore.antt:8:1: ResourceLimit: in `slow`: ... stopped at the step limit (50000 steps a task, where the default is 50000000) ...
src/SlowBefore.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes
src/SlowBefore.antt: verdict step-limit: nothing here was found wrong. ...
antt-project.json: library `practice_d`: 6 module(s) (1 at a limit), 65 declaration(s) admitted, 1 not, ...
```

exit status 是 `3`。同一限制下只检查优化后的模块：

```sh
antt check --no-cache --step-limit 50000 src/SlowAfter.antt
```

```text
src/SlowAfter.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 5 of the kernel item(s) this session admitted; each task was allowed 50000 steps (--step-limit; the default is 50000000)
```

exit status 是 `0`。这说明 50,000 步下唯一超限的是 `SlowBefore.slow`，`SlowAfter` 的 `count-id` 方案已经把它降到限制内。

### 组 3：失败测试

失败测试放在独立项目 `/tmp/antt-agent-e/practice-fail`，不要把失败声明混进 `practice_d`。下面每组都运行 `antt check --no-cache <文件>`，exit status 为 `1`。

- `FailCC.antt`：`cc_fail` 的目标是 `a ≡ b → a ≡ b + 1`，`cc` 报 `NoProofFound`；`cc_non_eq` 的目标是 `a ≤ b`，`cc` 报 `RewriteNeedsPath`。两条输出分别说明“等式接不上”和“目标不是路径”。

```text
src/FailCC.antt:5:17: NoProofFound: in `cc_fail`: list the missing equation with its arguments, or rewrite by `rw` or `simp`
  `cc`: the equations do not join `a` to `b + 1`, by congruence, computation and the laws of constructors; 1 equation(s) were taken: `h`. …
src/FailCC.antt:8:19: RewriteNeedsPath: in `cc_non_eq`: `cc` proves a path `a ≡ b` whose two ends have one type, and the goal `a ≤ b` is not one. …
src/FailCC.antt: 0 declaration(s) admitted, 2 rejected, 0 with holes; …
```

- `FailOmega.antt`：非线性目标 `a ≤ 3 → b ≤ 4 → a * b ≤ 12`，`omega` 报 `TacticRefused`，并给出模型值 `a = 0`、`b = 0`、`a * b = 13`。这说明 `omega` 把 `a * b` 当原子，不能推出乘积上界。

```text
src/FailOmega.antt:4:29: TacticRefused: in `omega_nonlinear`: `omega`: the goal does not follow from what it read. All of that holds, and the goal fails, at `a` = 0, `b` = 0, `a * b` = 13. These values may be no real counterexample: `omega` takes `a * b` for a number of its own, and may not know how it depends on `a`. It read 2 hypotheses about numbers. A fact that it needs may stand in no hypothesis: hand it over in the list, `omega h`
  `grind` with the same list may prove it: it also splits on the premise of a hypothesis, opens more records and compares products by their factors
src/FailOmega.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; …
```

- `FailGrind.antt`：`shut_goal` 需要 `unfolding shut`，否则 `grind` 不展开 `shut`，报 `NoProofFound`；`grind_false` 的目标 `a + b ≡ a` 本身为假，`grind` 给出 `b = 1`、`a = 2`。`grind_qf` 的量化目标失败时，拒绝信息会提示 `grind` 可能更强。

```text
src/FailGrind.antt:11:15: NoProofFound: in `shut_goal`: write the line `unfolding shut` under the signature, as its one such line: a trial run with it got past this refusal; list a lemma about the terms that it did not look into
  `grind` found no proof. It did not look into `shut`, so these may not break the goal: the goal fails, where it asks for `shut n ≡ n + 1`, at `shut n` = `2`, `n` = `0`
src/FailGrind.antt:22:19: NoProofFound: in `grind_false`: change the statement, or bring in a hypothesis that rules out the values shown — `grind`: the goal does not follow.
  The hypotheses hold, and the goal fails, where it asks for `a + b ≡ a`, at `b` = `1`, `a` = `2`
src/FailGrind.antt: 2 declaration(s) admitted, 4 rejected, 0 with holes; …
```

- `FailFirstOf.antt`：同样的失败目标，`first_of (cc, omega)` 显示 `cc` 的 `NoProofFound`，`first_of (omega, cc)` 显示 `omega` 的 `TacticRefused`。`first_of` 的调用顺序会影响你看到的拒绝。

```text
src/FailFirstOf.antt:5:34: NoProofFound: in `first_all_fail`: list the missing equation with its arguments, or rewrite by `rw` or `simp`
  `cc`: the equations do not join `a` to `b + 1`, by congruence, computation and the laws of constructors; 1 equation(s) were taken: `h`. …
src/FailFirstOf.antt:8:35: TacticRefused: in `first_all_fail2`: `omega`: the goal does not follow from what it read. All of that holds, and the goal fails, at `a` = 0, `b` = 0. It read 1 hypothesis about numbers. A fact that it needs may stand in no hypothesis: hand it over in the list, `omega h`
src/FailFirstOf.antt: 0 declaration(s) admitted, 2 rejected, 0 with holes; …
```

- `FailReify.antt`：在反射求解器副本末尾追加 `bad : (x y : ℕ) → plus x y ≡ plus x x` 与 `bad x y = by_sum (reify var) refl`，kernel 报 `TypeMismatch`，期望 `false ≡ true`，实际得到 `false ≡ false`。

```text
src/FailReify.antt:148:30: TypeMismatch: in `bad`: expected type `false ≡ true`, but this has type `false ≡ false`
  computed as far as they go, the two types are `Path Bool false true` (expected) and `Path Bool false false` (found)
src/FailReify.antt:148:19: note: `reify` took as atoms 0: `x`, 1: `y` (in `bad`)
src/FailReify.antt: 30 declaration(s) admitted, 1 rejected, 0 with holes; …
```

### 组 4：性能证据

在 `practice_d` 根目录运行 `antt report --no-cache src`：

```text
practice_d.Arith      E4075  K918
practice_d.Level      E6655  K219
practice_d.Reflect    E9829  K1749
practice_d.SlowAfter  E389   K121
practice_d.SlowBefore E151   K174392
```

声明级对比：

```text
SlowBefore.slow      E38  K174366  largestK174355  peakK8857048
SlowAfter.slow_fast  E23  K12      largestK10      peakK192
```

`SlowBefore.slow` 的 K 比 `SlowAfter.slow_fast` 高四个数量级；`SlowAfter` 多了一条 `count-id`（E253、K83），但调用点从 174,366 降到 12。报告里的 `phases` 还显示 `SlowBefore.slow` 在 kernel 比较阶段花掉大部分步数；`SlowAfter.slow_fast` 几乎不展开。

## 踩雷集锦

1. 先用 `antt check --allow-holes src` 做工作模式，逐条填声明；每次填完一个模块就运行 plain `antt check src/模块.antt`，不要等到最后才一次修几十个错误。
2. `reify` 失败时先查三件事：`Read`/`Test` 是否为 `abbrev`，`reify` 是否在目标最左端，`run` 的操作是否被意外展开。
3. `grind_qf` 只从现成事实出发；遇到 `(k : ℕ) → f k ≤ 3` 这样的量化假设，把实例 `h 7` 交给它，或者改用 `grind`。
4. `omega` 只读 `Prim.Native.Nat`；`Arith` 的算术模块从 `Prim.Native.Nat` 导入，`Level` 的 `hlevel` 才用 `std.Nat`。
5. 慢检查先看 `antt report --no-cache src/SlowBefore.antt`，确认 K 花在 kernel 展开 `count`；优化方式是把归纳证明抽成 `count-id`，让调用点只做一次实例化。

## 参考解答

<details>
<summary>参考解答（完整 6 个模块，实测通过）</summary>

以下代码来自 `/tmp/antt-agent-e/practiceproj`，实测 `antt check --no-cache src` 为 `6 module(s), 66 declaration(s) admitted`，exit 0。

### `antt-project.json`

```json
{"name":"practice_d","src":"src","mounts":{"std":"/data/rattle/antt/lib"},"native-extensions":["nat"]}
```

### `src/Lib.antt`

```antt
mod Arith
mod Level
mod Reflect
mod SlowBefore
mod SlowAfter
```

### `src/Arith.antt`

```antt
from Prim.Native.Nat use ℕ, zero, suc, ◌+◌, ◌*◌, ◌/◌, ◌≤◌, ◌<◌
from std.Path use ◌≡◌
from std.Bool use Bool, true, false, ◌&&◌, ◌||◌
from std.Logic use ◌⊎◌
from std.Option use Option, some, none

add_zero : (n : ℕ) → n + 0 ≡ n
add_zero n = omega

rw_rewrite : (f : ℕ → ℕ) (n : ℕ) → f (n + 0) ≡ f n
rw_rewrite f n = rw (add_zero n)

simp_rewrite : (f : ℕ → ℕ) (n : ℕ) → f (n + 0) ≡ f n
simp_rewrite f n = simp (add_zero)

search_rewrite : (n : ℕ) → n + 0 ≡ n
search_rewrite n = search (add_zero)

cc_chain : (f : ℕ → ℕ) (a b c : ℕ) → a ≡ b → b ≡ c → f a ≡ f c
cc_chain f a b c p q = cc

cc_option : (x : Option ℕ) (a b : ℕ) → x ≡ some a → x ≡ some b → a ≡ b
cc_option x a b p q = cc

cc_apart : (a : ℕ) → suc a ≡ zero → ⊥
cc_apart a h = cc

omega_chain : (a b c d : ℕ) → a ≤ b → b < c → c ≤ d → a < d
omega_chain a b c d p q r = omega

omega_choice : (a b : ℕ) → (a ≤ b) ⊎ (b ≤ a)
omega_choice a b = omega

omega_div : (p n : ℕ) → p ≤ n * 8 → (p + 7) / 8 ≤ n
omega_div p n h = omega

and_true : (a b : Bool) → (a && b) ≡ true → a ≡ true × b ≡ true
and_true a b h = grind_qf

or_true : (a b : Bool) → (a || b) ≡ true → (a ≡ true) ⊎ (b ≡ true)
or_true a b h = grind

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

first_comm : (a b : ℕ) → a * b ≡ b * a
first_comm a b = first_of (cc, omega)
```

### `src/Level.antt`

```antt
from std.Nat use ℕ, zero, suc
from std.Path use ◌≡◌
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

color_dec : (a b : Color) → Dec (a ≡ b)
color_dec a b = hlevel

point_set : IsSet Point
point_set = hlevel

point_discrete : Discrete Point
point_discrete = hlevel

tree_set : IsSet Tree
tree_set = hlevel

nat_set : IsSet ℕ
nat_set = hlevel

nat_discrete : Discrete ℕ
nat_discrete = hlevel

prop_fn : (P : ℕ → Type 0)
    → ((n : ℕ) → IsProp (P n))
    → (k : ℕ) → IsProp (P k × ((n : ℕ) → P n → P (suc n)) × ¬ P zero)
prop_fn P h k = hlevel

assume_parts : (P : ℕ → Type 0) (n : ℕ)
    → P n × (P zero × n ≡ zero)
    → (P (suc n) → n ≡ zero × P (suc n)) × n ≡ n
assume_parts P n c = assumption

assume_record : (A : Type 0) (x : A) → A → A
assume_record A x y = assumption
```

### `src/Reflect.antt`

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
plus-swap a b c =
  sym (plus-assoc a b c) ∙ ap (λ x. plus x c) (plus-comm a b) ∙ plus-assoc b a c

abbrev ble : ℕ → ℕ → Bool
ble zero _ = true
ble (suc _) zero = false
ble (suc a) (suc b) = ble a b

ble-refl : (n : ℕ) → ble n n ≡ true
ble-refl zero = refl
ble-refl (suc n) = ble-refl n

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
sum-append xs (i ∷ is) m =
  ap (λ x. plus (nth xs i) x) (sum-append xs is m)
  ∙ sym (plus-assoc (nth xs i) (sum xs is) (sum xs m))

sum-insert : (xs : List ℕ) (x : ℕ) (l : List ℕ)
    → sum xs (insert x l) ≡ plus (nth xs x) (sum xs l)
sum-insert xs x [] = refl
sum-insert xs x (y ∷ ys) = go (ble x y) (sum-insert xs x ys)
  where
    go : (b : Bool)
        → sum xs (insert x ys) ≡ plus (nth xs x) (sum xs ys)
        → sum xs (cond b (x ∷ y ∷ ys) (y ∷ insert x ys))
            ≡ plus (nth xs x) (sum xs (y ∷ ys))
    go true ih = refl
    go false ih =
      ap (λ z. plus (nth xs y) z) ih
      ∙ plus-swap (nth xs y) (nth xs x) (sum xs ys)

sum-sort : (xs : List ℕ) (l : List ℕ) → sum xs (sort l) ≡ sum xs l
sum-sort xs [] = refl
sum-sort xs (x ∷ xs') =
  sum-insert xs x (sort xs') ∙ ap (λ z. plus (nth xs x) z) (sum-sort xs xs')

run-flat : (xs : List ℕ) (e : Expr) → run plus xs e ≡ sum xs (flatten e)
run-flat xs (var i) = sym (plus-zero (nth xs i))
run-flat xs (op a b) =
  ap₂ plus (run-flat xs a) (run-flat xs b) ∙ sym (sum-append xs (flatten a) (flatten b))

run-norm : (xs : List ℕ) (e : Expr) → run plus xs e ≡ sum xs (norm e)
run-norm xs e = run-flat xs e ∙ sym (sum-sort xs (flatten e))

abbrev Read : (ℕ → ℕ → ℕ) → ℕ → ℕ → Type 0
Read f s t = (xs : List ℕ) × (a : Expr) × (b : Expr) × (run f xs a ≡ s) × (run f xs b ≡ t)

abbrev Test : {s t : ℕ} (q : Read plus s t) → Type 0
Test (xs, a, b, p, r) = same (norm a) (norm b) ≡ true

by_sum : {s t : ℕ} (q : Read plus s t) → Test q → s ≡ t
by_sum (xs, a, b, p, r) h =
  sym p
  ∙ run-norm xs a
  ∙ ap (λ l. sum xs l) (same-sound (norm a) (norm b) h)
  ∙ sym (run-norm xs b)
  ∙ r

comm : (x y : ℕ) → plus x y ≡ plus y x
comm x y = by_sum (reify var) refl

assoc : (x y z : ℕ) → plus (plus x y) z ≡ plus x (plus y z)
assoc x y z = by_sum (reify var) refl

four : (a b c d : ℕ) → plus (plus a b) (plus c d) ≡ plus (plus d c) (plus b a)
four a b c d = by_sum (reify var) refl
```

### `src/SlowBefore.antt`

```antt
from Prim.Native.Nat use ℕ, zero, suc
from std.Path use ◌≡◌, refl

count : ℕ → ℕ
count zero = zero
count (suc n) = suc (count n)

slow : count 100000 ≡ 100000
unfolding count
slow = refl
```

### `src/SlowAfter.antt`

```antt
from Prim.Native.Nat use ℕ, zero, suc
from std.Path use ◌≡◌, refl, ap

count : ℕ → ℕ
count zero = zero
count (suc n) = suc (count n)

count-id : (n : ℕ) → count n ≡ n
unfolding count
count-id zero = refl
count-id (suc n) = ap suc (count-id n)

slow_fast : count 100000 ≡ 100000
slow_fast = count-id 100000
```

</details>

## 进阶

1. **给反射求解器加 `swap`**：在 `Reflect.antt` 末尾加 `swap : (a b c : ℕ) → plus a (plus b c) ≡ plus b (plus a c)` 与 `swap a b c = by_sum (reify var) refl`，确认声明数从 30 变成 31，且 plain check 通过。
2. **给 `Level.antt` 加 `Option Color`**：证明 `IsSet (Option Color)` 与 `Discrete (Option Color)`，再试 `IsSet (Option A)` 对任意 `A` 的拒绝。
3. **early cutoff 实验**：把 Ch 21 的 `Cutoff.antt` 复制进项目，比较 `cond true 7 (suc (g d (suc j)))` 与直接递归在 `--step-limit 50000` 下的结果。
4. **并行对照**：在 `practice_d` 上运行 `antt check --no-cache -j 1 src` 与 `-j 4 src`，记录墙钟时间，并解释为什么单个 `slow` 的 K 不变。
5. **unary 对照**：把 `SlowAfter.antt` 改成 `std.Nat`，用 `count 64000` 与 `count-id 64000`，运行 `antt report` 和 `--step-limit 50000`，解释为什么“加引理”在 unary 表示下可能仍不够。

## 本章重点整理

- `Arith` 把 `rw`/`simp`/`search` 的逐步重写、`cc` 的同余闭包、`omega` 的线性算术、`grind`/`grind_qf` 的分支搜索和 `first_of` 的回退组合在一个模块里；每条声明只选它需要的工具。
- `Level` 用 `hlevel` 按类型结构证明 `IsSet`/`Discrete`/`Dec`，用 `assumption` 按目标部件组装；两者都不做归纳、不猜 witness。
- `Reflect` 把 `plus` 表达式反射成 `Expr`，用 `norm`/`same`/`same-sound` 和 `run-norm` 把求解器写成普通 AnTT 项；`reify` 只构造记录与路径，结论由 kernel 检查。
- `SlowBefore` 的 `refl` 让 kernel 展开 `count 100000`，K 接近 175,000；`SlowAfter` 用 `count-id` 把调用点降到 K12，50,000 步限制下通过。
- 失败测试要独立放置，并保留真实拒绝：`NoProofFound`、`RewriteNeedsPath`、`TacticRefused`、`TypeMismatch`、`ResourceLimit`（exit 3）各有不同含义。
- 收尾检查顺序：`antt check --allow-holes src`（工作模式）→ plain `antt check src`（exit 0）→ `antt report --no-cache src`（性能证据）→ `--step-limit`（限制证据）→ 失败测试（边界证据）。

## 自我检核

- [ ] 我的项目有 6 个模块、66 条声明，plain `antt check src` 退出码为 0，且没有 hole。
- [ ] `Arith.antt` 覆盖了 `rw`、`simp`、`search`、`cc`、`omega`、`grind_qf`、`grind`、`first_of`，并能解释每条的适用边界。
- [ ] `Level.antt` 能解释 `hlevel` 为什么不做归纳，以及 `assumption` 为什么不猜 witness。
- [ ] `Reflect.antt` 的 `Read`/`Test` 用 `abbrev`，`reify` 调用在目标最左端，`comm`/`assoc`/`four` 由 kernel 检查通过。
- [ ] 我能复现 `SlowBefore.slow` 在 `--step-limit 50000` 下失败、`SlowAfter.slow_fast` 通过，并用 `antt report` 解释 K 的差异。
- [ ] 我能在失败项目中区分 `NoProofFound`、`RewriteNeedsPath`、`TacticRefused`、`TypeMismatch` 与 `ResourceLimit`。

## 延伸阅读

- **[Ch 18 — cc、omega 与 grind](./18-cc-omega-grind.md)** — 回看 `cc`/`omega`/`grind`/`grind_qf` 的读法、`⊎` 与 `∨₁`、`only` 与 `steps n`。前提：本章 `Arith`。
- **[Ch 19 — hlevel、assumption、first_of 与 reify](./19-hlevel-assumption-reify.md)** — 回看 `hlevel` 的结构规则、`assumption` 的部件查找、`first_of` 的拒绝顺序与反射求解器。前提：本章 `Level` 与 `Reflect`。
- **[Ch 20 — 算术、nat 与“为什么不算”](./20-arithmetic-nat-stuck.md)** — 回看 `std.Nat` 与 `Prim.Native.Nat` 的差异、`unfolding`、卡住项与索引递归。前提：本章 `SlowBefore`/`SlowAfter`。
- **[Ch 21 — 慢检查与性能调优](./21-slow-checks-performance.md)** — 回看 step limit、`ResourceLimit`、`antt report`、慢检查四步、缓存、并行与 early cutoff。前提：本章组 2 与组 4。
- **[AnTT `docs/primer-tactics.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-tactics.md)** — 读 `rw`、`simp`、`search`、`cc`、`omega`、`grind`、`hlevel`、`reify` 各节，核对每个 tactic 的精确边界。前提：Ch 18、Ch 19。

下一章进入 Part 4：拆开 AnTT 的代码地图、elaborator 与内核流水线。

→ [Ch 22 代码地图与检查流水线](./22-code-map-pipeline.md)
