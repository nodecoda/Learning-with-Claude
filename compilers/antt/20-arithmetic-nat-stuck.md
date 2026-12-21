# Ch 20 — 算术、nat 与“为什么不算”

> **目标**：区分 `std.Nat` 的 unary 表示与 `Prim.Native.Nat` 的原生表示；理解 `ℕ` 定律、`≤`/`<`、native 运算与 `omega` 的边界；能解释计算为什么会卡住、何时需要 `unfolding`，并避开递归与索引类型里的模式匹配陷阱。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`，`antt` 与 `antt-core` 已按 Ch 0 构建。本章示例在 `/tmp/antt-agent-e/ch20proj` 的 `ch20proj` 项目中运行，`std` 挂载到 `/data/rattle/antt/lib`，项目文件启用 `"native-extensions": ["nat"]`。不同 commit 的错误文案和声明计数可能变化。

本章的 `ch20proj/src/Lib.antt` 为了集中展示边界，也列入了 `StdFail`、`NativeFail`、`OpaqueFail`、`StuckFail`、`IndexedFail` 与 `NativeImportFail`；因此本章按文件运行 check。需要整库通过示例时，看 Practice D。

## 为什么需要这个？

Ch 18 和 Ch 19 的 tactic 处理等式、算术和层级，但它们都建立在一个前提上：目标里的项能按规则计算，或者能被求解器读懂。实际证明里，很多失败不是“引理没找对”，而是“计算根本没有发生”：

1. **两套 `ℕ`**：`std.Nat` 是归纳定义的 unary 自然数，`zero`/`suc` 适合归纳证明；`Prim.Native.Nat` 是原生数字，`+`、`*`、`/`、`%`、`^`、`compare` 由运行时计算。两者的 `ℕ` 名字相同，类型和规则不同。
2. **计算卡住**：`std.Nat` 的 `◌+◌` 在第二个参数上递归，所以 `n + zero` 算成 `n`，`zero + n` 在 `n` 是变量时停在 `zero + n`。`Prim.Native.Nat` 的 `x + 1` 也不会在变量 `x` 上继续算，但 `omega` 能证明 `x + 1 ≡ suc x`。
3. **opaque 定义**：普通定义默认不展开，证明里要用 `unfolding name` 行把定义打开；`abbrev` 自动展开。忘记这一行时，`double 2` 不会变成 `4`。
4. **递归与索引**：索引类型的递归函数，如果把索引留成变量，通常对值构造子匹配即可；如果把索引写成 `[]`、`x ∷ xs` 这样的模式，就要覆盖索引不匹配的情况，成本也会上升。

理解这些边界后，你才能判断一个目标该用 `refl`、`omega`、`grind`，还是先补一条引理或 `unfolding`。

## 先建立直觉

把两套自然数和“计算是否前进”画成一张图：

```
std.Nat（unary）                     Prim.Native.Nat（原生）
  data ℕ where                         primitive ℕ
    zero : ℕ                             numerals: 0, 1, 2, ...
    suc  : ℕ → ℕ                         + * - / % ^ compare min max ...
                                         total 运算：2 - 5 = 0，7 / 0 = 0
  + 递归在第二个参数
    n + zero  -> n                     x + 1 不继续算（x 是变量）
    zero + n  -> 卡住                   omega 能读线性约束并证明
  omega 不读 std.Nat 的 ≤

计算何时前进：
  目标里的函数遇到构造子  -> 计算一步
  函数遇到变量            -> 卡住，除非用引理/omega/unfolding
  普通定义默认 opaque     -> 写 `unfolding name` 才展开
  abbrev                  -> 自动展开
```

`refl` 只证明“两边已经计算到同一个项”。当目标两边停在不同的项上，`refl` 会失败并告诉你哪一边“computes no further”；这时要么补引理（如 `zero-add n`），要么换 `omega`，要么补 `unfolding`。

## 例 1：std.Nat 的 unary 计算与 omega 边界

完整文件 `src/Std.antt`：

```antt
from std.Nat use ℕ, zero, ◌+◌, zero-add
from std.Path use ◌≡◌, refl

plus_zero_right : (n : ℕ) → n + zero ≡ n
plus_zero_right n = refl

plus_zero_left : (n : ℕ) → zero + n ≡ n
plus_zero_left n = zero-add n
```

运行：

```sh
antt check --no-cache src/Std.antt
```

输出：

```text
src/Std.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

`n + zero` 直接在第二个参数 `zero` 上匹配，算成 `n`，所以 `refl` 通过。`zero + n` 的第二个参数是变量 `n`，`◌+◌` 无法继续，必须用 `std.Nat` 里的 `zero-add` 引理。

失败例子 `src/StdFail.antt`：

```antt
from std.Nat use ℕ, zero, ◌+◌, ◌≤◌
from std.Path use ◌≡◌, refl

plus_zero_left_fail : (n : ℕ) → zero + n ≡ n
plus_zero_left_fail n = refl

unary_omega : (n : ℕ) → zero ≤ n
unary_omega n = omega
```

运行 `antt check --no-cache src/StdFail.antt`，输出（节选）：

```text
src/StdFail.antt:5:25: TypeMismatch: in `plus_zero_left_fail`: expected type `0 + n ≡ n`, but this has type `0 + n ≡ 0 + n`
  computed as far as they go, the two types are `Path ℕ (0 + n) n` (expected) and `Path ℕ (0 + n) (0 + n)` (found)
  `0 + n` computes no further: `◌+◌` matches on `n`
src/StdFail.antt:8:17: TacticRefused: in `unary_omega`: `omega` does not read the goal: it is the data type `◌≤◌`. The goal is `0 ≤ n`. `omega` proves `a ≤ b`, `a < b`, `a ≡ b` and `a ≢ b` between native numbers (`Prim.Native.Nat`), …
src/StdFail.antt: 0 declaration(s) admitted, 2 rejected, 0 with holes; …
```

两条声明分别展示了两种边界：`refl` 不能证明卡住的 unary 等式；`omega` 不读 `std.Nat` 的 `◌≤◌`，它只读 `Prim.Native.Nat` 上的关系。

## 例 2：Prim.Native.Nat 的原生计算

完整文件 `src/Native.antt`：

```antt
from Prim.Native.Nat use ℕ, zero, suc, one, Ordering, compare, ◌+◌, ◌*◌, ◌-◌, ◌/◌, ◌%◌, ◌^◌, ◌≤◌, ◌<◌, pred
from std.Path use ◌≡◌, refl

pow_compute : 2 ^ 8 * 2 ^ 8 ≡ 2 ^ 16
pow_compute = refl

add_compute : 1 + 1 ≡ 2
add_compute = refl

total_sub : 2 - 5 ≡ zero
total_sub = refl

total_div : 7 / zero ≡ zero
total_div = refl

total_mod : 7 % zero ≡ 7
total_mod = refl

total_pred : pred zero ≡ zero
total_pred = refl

total_pow : zero ^ zero ≡ one
total_pow = refl

stuck_plus : (x : ℕ) → x + 1 ≡ suc x
stuck_plus x = omega

order_le : 9 ≤ 64
order_le = omega

order_lt : 9 < 64
order_lt = omega

lt_is_suc_le : (n m : ℕ) → n < m → suc n ≤ m
lt_is_suc_le n m h = h

compare_lt : compare 9 64 ≡ Ordering.lt
compare_lt = refl

compare_gt : compare 64 9 ≡ Ordering.gt
compare_gt = refl

compare_eq : compare 64 64 ≡ Ordering.eq
compare_eq = refl

omega_chain : (a b c d : ℕ) → a ≤ b → b < c → c ≤ d → a < d
omega_chain a b c d p q r = omega

omega_div : (p n : ℕ) → p ≤ n * 8 → (p + 7) / 8 ≤ n
omega_div p n h = omega

omega_mod : (a : ℕ) → (a + 2) % 2 ≡ a % 2
omega_mod a = omega

omega_contra : (a b : ℕ) → a < b → b < a → a ≡ b
omega_contra a b h k = absurd omega
```

运行：

```sh
antt check --no-cache src/Native.antt
```

输出：

```text
src/Native.antt: 18 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 35 of the kernel item(s) this session admitted
```

看几条关键规则：

- `2 ^ 8 * 2 ^ 8 ≡ 2 ^ 16` 由 `refl` 直接计算；native 运算在具体 numeral 上会得到结果。
- 减法、除法、取模、`pred`、`0 ^ 0` 都是 total 约定：`2 - 5 ≡ zero`、`7 / zero ≡ zero`、`7 % zero ≡ 7`、`pred zero ≡ zero`、`zero ^ zero ≡ one`。
- `x + 1 ≡ suc x` 在变量 `x` 上不能由 `refl` 算出，但 `omega` 读 native 的 `+` 与 `suc` 关系，能证明。
- `n < m` 的定义就是 `suc n ≤ m`，所以 `lt_is_suc_le n m h = h` 直接返回假设。
- `compare` 在具体数字上由 `refl` 计算成 `Ordering.lt`/`gt`/`eq`。

失败例子 `src/NativeFail.antt`：

```antt
from Prim.Native.Nat use ℕ, suc, ◌+◌
from std.Path use ◌≡◌, refl

stuck_plus_refl_fail : (x : ℕ) → x + 1 ≡ suc x
stuck_plus_refl_fail x = refl
```

运行 `antt check --no-cache src/NativeFail.antt`：

```text
src/NativeFail.antt:5:26: TypeMismatch: in `stuck_plus_refl_fail`: expected type `x + 1 ≡ suc x`, but this has type `x + 1 ≡ x + 1`
  `omega` may prove what is wanted; `omega h` also reads a term `h`
src/NativeFail.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; …
```

`refl` 只能得到 `x + 1 ≡ x + 1`；拒绝信息直接建议 `omega`。这就是“算不动但可证”的典型情况。

## 例 3：普通定义默认 opaque，用 unfolding 打开

完整文件 `src/Opaque.antt`：

```antt
from Prim.Native.Nat use ℕ, ◌+◌
from std.Path use ◌≡◌, refl

double : ℕ → ℕ
double n = n + n

double_two : double 2 ≡ 4
unfolding double
double_two = refl
```

运行：

```sh
antt check --no-cache src/Opaque.antt
```

输出：

```text
src/Opaque.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 2 of the kernel item(s) this session admitted
```

`double` 是普通定义，默认不在证明里展开；`unfolding double` 这一行只对当前声明生效，kernel 看到 `double 2` 可以展开成 `2 + 2`，再算成 `4`。

失败例子 `src/OpaqueFail.antt` 删除 `unfolding double` 后：

```antt
from Prim.Native.Nat use ℕ, ◌+◌
from std.Path use ◌≡◌, refl

double : ℕ → ℕ
double n = n + n

double_two : double 2 ≡ 4
double_two = refl
```

运行 `antt check --no-cache src/OpaqueFail.antt`：

```text
src/OpaqueFail.antt:8:14: TypeMismatch: in `double_two`: write the line `unfolding double` under the signature, as its one such line: a trial run with it got past this refusal
  `double` does not unfold here: if the body needs it, name it on an `unfolding` line under this declaration's signature (in a `mutual` block: first inside the block; a definition unfolds by itself only if it is marked `abbrev` and unfolds nothing itself; a line can name it in its own module and those below it, and everywhere if it is marked `unfoldable`)
  expected type `double 2 ≡ 4`, but this has type `double 2 ≡ double 2`
src/OpaqueFail.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes; …
```

`unfolding` 是声明签名下的一条特殊行，不是普通表达式；它把指定的定义在这次检查里打开。需要跨模块或到处展开时，才考虑 `unfoldable` 或 `abbrev`。

## 例 4：卡住项与 omega 的补救

完整文件 `src/Stuck.antt`：

```antt
from Prim.Native.Nat use ℕ, zero, suc, pred, min, max, ◌≤◌
from std.Path use ◌≡◌, refl

pred_suc : (n : ℕ) → pred (suc n) ≡ n
pred_suc n = refl

min_zero : (a : ℕ) → min a zero ≡ zero
min_zero a = omega

min_le_left : (a b : ℕ) → min a b ≤ a
min_le_left a b = omega

max_ge_left : (a b : ℕ) → a ≤ max a b
max_ge_left a b = omega
```

运行：

```sh
antt check --no-cache src/Stuck.antt
```

输出：

```text
src/Stuck.antt: 4 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 8 of the kernel item(s) this session admitted
```

`pred (suc n)` 能匹配 `suc n` 这个构造子，所以 `refl` 通过；`min`、`max` 在变量上的等式/不等式不能靠 `refl` 算完，但 `omega` 知道它们与 `≤` 的关系。

失败例子 `src/StuckFail.antt`：

```antt
from Prim.Native.Nat use ℕ, pred, min
from std.Path use ◌≡◌, refl

pred_var_fail : (n : ℕ) → pred n ≡ n
pred_var_fail n = refl

min_var_fail : (a b : ℕ) → min a b ≡ a
min_var_fail a b = refl
```

运行 `antt check --no-cache src/StuckFail.antt`：

```text
src/StuckFail.antt:5:19: TypeMismatch: in `pred_var_fail`: expected type `pred n ≡ n`, but this has type `pred n ≡ pred n`
  computed as far as they go, the two types are `Path ℕ (pred n) n` (expected) and `Path ℕ (pred n) (pred n)` (found)
  `pred n` computes no further: `pred` matches on `n`
src/StuckFail.antt:8:20: TypeMismatch: expected type `min a b ≡ a`, but this has type `min a b ≡ min a b` — `omega` may prove what is wanted; `omega h` also reads a term `h` (in `min_var_fail`)
src/StuckFail.antt: 0 declaration(s) admitted, 2 rejected, 0 with holes; …
```

`pred n ≡ n` 不是定理：`n = zero` 时成立，但 `n = suc k` 时 `pred (suc k) = k`，不等于 `suc k`；`min a b ≡ a` 也不是总成立，`b < a` 时取反例。`omega` 只证明真命题，并会在拒绝时给出模型值。

## 例 5：索引类型、递归与模式匹配成本

先看一个带两个列表索引的家族 `F2`。完整文件 `src/Indexed.antt`：

```antt
from std.List use List, [], ◌∷◌

data F2 {A B : Type 0} (R : A → B → Type 0) : List A → List B → Type 0 where
  fnil : F2 R [] []
  fcons : {a : A} {b : B} {l₁ : List A} {l₂ : List B} → R a b → F2 R l₁ l₂ → F2 R (a ∷ l₁) (b ∷ l₂)

flip_value : {A B : Type 0} {R : A → B → Type 0} (l₁ : List A) (l₂ : List B) → F2 R l₁ l₂ → F2 (λ b a. R a b) l₂ l₁
flip_value l₁ l₂ fnil = fnil
flip_value l₁ l₂ (fcons {l₁ = xs} {l₂ = ys} h t) = fcons h (flip_value xs ys t)
```

运行：

```sh
antt check --no-cache src/Indexed.antt
```

输出：

```text
src/Indexed.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

`flip_value` 把 `l₁`、`l₂` 留成普通变量，只对 `F2` 的值构造子 `fnil`/`fcons` 匹配；`fcons` 的隐式索引 `xs`、`ys` 由构造子的类型决定，递归调用直接通过。

再看把索引写进模式的版本 `src/IndexedPatterns.antt`：

```antt
from std.List use List, [], ◌∷◌

data F2 {A B : Type 0} (R : A → B → Type 0) : List A → List B → Type 0 where
  fnil : F2 R [] []
  fcons : {a : A} {b : B} {l₁ : List A} {l₂ : List B} → R a b → F2 R l₁ l₂ → F2 R (a ∷ l₁) (b ∷ l₂)

flip_patterns : {A B : Type 0} {R : A → B → Type 0} (l₁ : List A) (l₂ : List B) → F2 R l₁ l₂ → F2 (λ b a. R a b) l₂ l₁
flip_patterns [] [] fnil = fnil
flip_patterns (x ∷ xs) (y ∷ ys) (fcons h t) = fcons h (flip_patterns xs ys t)
flip_patterns [] (y ∷ ys) e = elim e [ ]
flip_patterns (x ∷ xs) [] e = elim e [ ]
```

运行：

```sh
antt check --no-cache src/IndexedPatterns.antt
```

输出：

```text
src/IndexedPatterns.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

索引模式会额外产生 `[]` 对 `y ∷ ys`、`x ∷ xs` 对 `[]` 的组合；这些组合在 `F2 R l₁ l₂` 里没有构造子，因此要写 `elim e [ ]` 的 absurd clause。省略它们时，`src/IndexedFail.antt` 报：

```text
src/IndexedFail.antt:8:18: MissingCases: in `flip_patterns`: write the clauses — no clause covers 2 cases, and their index equations do not rule them out
  (antt does not search a case's arguments for one of an empty type)
  flip_patterns {A = A} {B = B} {R = R} [] (y ∷ ys) x3 = elim x3 [ ]
  flip_patterns {A = A} {B = B} {R = R} (x ∷ xs) [] x4 = elim x4 [ ]
src/IndexedFail.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes; …
```

成本也能从 `antt report --no-cache` 看出来（E 是 elaboration 步数，K 是 kernel 步数）：

```text
F2              E240   K7
flip_value      E978   K112
flip_patterns   E2755  K647
```

把索引留成变量时，检查主要花在 `F2` 的构造子与递归调用上；把索引写成模式时，elaborator 要展开更多 clause 组合、确认索引方程并处理 absurd clause，E 和 K 都明显上升。能用变量索引表达时，优先用变量索引。

## 例 6：native.Decide 需要额外挂载

`Prim.Native.Nat` 属于 `native` 扩展，但 `native.Decide` 是另一个模块。项目只挂 `std` 时，`src/NativeImportFail.antt` 的第一行 `from native.Decide use dec_le` 会失败：

```text
src/NativeImportFail.antt:1:6: Scope: module `native`: not found: `native` is no child of the module that writes it and no module that a `use` line of it brings, and it is neither this library's name nor that of a library that it declares as a dependency
src/NativeImportFail.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes; stopped before the end of the file; …
```

把项目文件改为同时挂载 `/data/rattle/antt/lib/native`：

```json
{"name":"nativeproj","src":"src","mounts":{"std":"/data/rattle/antt/lib","native":"/data/rattle/antt/lib/native"},"native-extensions":["nat"]}
```

之后可以检查 `from native.Decide use dec_le` 的 `is_yes (dec_le 9 64) ≡ true`；在 `/tmp/antt-agent-e/nativeproj` 中实测 `src/DecideTest.antt` 为 `2 declaration(s) admitted`。这说明“启用了 native 扩展”不等于“所有 native 模块自动可见”，挂载路径仍要写清楚。

## 底层机制：计算、opaque 与双向检查

- **unary 的递归位置**：`std.Nat` 的 `◌+◌` 在第二个参数上匹配，所以 `a + zero` 化简，`a + suc b` 化简成 `suc (a + b)`；第二个参数是变量时停在 `a + n`。`zero + n` 的第二个参数是 `n`，因此卡住。
- **native 的 primitive 运算**：`Prim.Native.Nat` 的 `+`、`*`、`-`、`/`、`%`、`^`、`compare` 由运行时求值；具体 numeral 直接算，变量上的关系交给 `omega`。`omega` 把 `a * b` 这样的非线性项当原子，不展开成乘法约束。
- **opaque 的展开边界**：普通定义在 kernel 里默认 opaque；elaborator 检查声明时，`unfolding name` 把指定名字加入本次检查的展开集合。`abbrev` 自动展开，`unfoldable` 允许别处展开。
- **tactic 调用是项**：`omega`、`grind` 等调用时读 goal、context 和列表，返回一个普通项；没有可变 goal state。`omega` 不修改上下文，`refl` 也不会“记住”上一步算到哪；每个候选都由 kernel 独立检查。
- **索引与 clause 展开**：`flip_value` 只对值构造子匹配，索引由构造子类型约束；`flip_patterns` 把索引模式加入 clause 矩阵，elaborator 要枚举索引组合并检查覆盖性，所以产生更多 clause 和更高的 E/K。

## 对比与取舍

| 主题 | 选择 | 得到什么 | 代价/边界 |
|---|---|---|---|
| 自然数表示 | `std.Nat` | `zero`/`suc` 归纳、库引理丰富 | 大数字计算慢；`zero + n` 等会卡住 |
| 自然数表示 | `Prim.Native.Nat` | 具体 numeral 直接计算；`omega` 线性算术 | 变量上的 `x + 1` 仍卡住；需要 native 扩展 |
| 证明卡住等式 | 补引理（如 `zero-add n`） | 可组合、可复用 | 要找到或证明对应引理 |
| 证明线性关系 | `omega` | 一次处理 `≤`/`<`/`≡`/`≢`、`min`/`max`、`/`/`%` | 只读 native；非线性乘积当原子 |
| 打开定义 | `unfolding name` | 精确控制当前声明的展开 | 每处都要写；`abbrev` 自动展开但可能暴露结构 |
| 索引递归 | 变量索引 + 值构造子匹配 | clause 少、E/K 低 | 需要让构造子类型携带索引关系 |
| 索引递归 | 索引模式 + absurd clause | 显式覆盖索引组合 | clause 多、E/K 高；可能漏 case |

## 踩雷集锦

- **错误直觉**：`std.Nat` 和 `Prim.Native.Nat` 是同一个 `ℕ`。**正确认识**：名字都显示为 `ℕ`，但模块不同、运算规则不同；`omega` 只读 `Prim.Native.Nat` 的关系。
- **错误直觉**：`refl` 能证明所有算术等式。**正确认识**：`refl` 只证明两边计算到同一个项；变量上的 `zero + n`、`x + 1`、`pred n` 会卡住，需要引理或 `omega`。
- **错误直觉**：`double 2` 会自动展开。**正确认识**：普通定义默认 opaque；在声明签名下写 `unfolding double`，或者把定义改成 `abbrev`/`unfoldable`。
- **错误直觉**：`omega` 能证明 `std.Nat` 的 `0 ≤ n`。**正确认识**：`omega` 拒绝 `std.Nat` 的 `◌≤◌`；先用 `std.Nat` 的引理，或者把目标放到 `Prim.Native.Nat`。
- **错误直觉**：索引模式只是写起来更具体。**正确认识**：索引模式会生成额外的 clause 组合和 absurd case，成本更高；变量索引通常更省。
- **错误直觉**：`n < m` 和 `suc n ≤ m` 需要一条引理转换。**正确认识**：在 `Prim.Native.Nat` 里 `n < m` 的定义就是 `suc n ≤ m`，`lt_is_suc_le n m h = h` 直接返回假设。

## 进阶：再往深一层

1. **`std.Nat` 的定律**：`std.Nat` 提供 `zero-add`、`add_comm`、`add_assoc`、`mul_comm` 等引理。`std.Nat` 的 `≤`/`<` 是归纳关系，`omega` 不读它；需要先转换到 `Prim.Native.Nat`，或者用库里的归纳引理。
2. **native 的 total 约定**：`2 - 5 ≡ zero`、`7 / zero ≡ zero`、`7 % zero ≡ 7`、`pred zero ≡ zero`、`zero ^ zero ≡ one`。这些不是“未定义”，而是 kernel 和 `omega` 都知道的固定结果；写引理时要按这些结果来。
3. **`unfolding` 与 `abbrev`**：`unfolding` 行可以列多个名字；它只对当前声明生效。`abbrev` 在 elaboration 时展开，适合类型别名和小定义；普通定义保持 opaque，避免意外展开大函数。
4. **索引类型的递归**：`F2` 的 `fcons` 同时约束 `l₁` 和 `l₂`。如果函数只匹配值构造子，用 `flip_value` 的写法；如果确实要按索引分情况，像 `flip_patterns` 那样补全 absurd clause，并用 `antt report` 观察 E/K。
5. **`native.Decide`**：`dec_le 9 64` 返回 `Dec (9 ≤ 64)`；`is_yes` 对 `yes`/`no` 分支计算，`unfolding dec_le is_yes` 后 `refl` 可证 `is_yes (dec_le 9 64) ≡ true`。前提是项目文件挂载了 `/data/rattle/antt/lib/native`。

## 动手练习

1. **unary 边界**：在 `Std.antt` 里证明 `(n : ℕ) → n + zero ≡ n` 与 `(n : ℕ) → zero + n ≡ n`，前者用 `refl`，后者用 `zero-add`；再写 `zero + n ≡ n` 的 `refl` 版本，记录 `TypeMismatch`。
2. **native 计算**：在 `Native.antt` 里加 `2 ^ 10 ≡ 1024` 与 `(x : ℕ) → x + 2 ≡ suc (suc x)`，前者用 `refl`，后者用 `omega`。
3. **opaque**：把 `double` 改成 `abbrev double`，观察 `OpaqueFail.antt` 是否还需要 `unfolding`；再改回普通定义。
4. **stuck 与反例**：证明 `(n : ℕ) → pred (suc n) ≡ n`；再证明 `(a b : ℕ) → min a b ≡ a` 不成立，写出一个反例 `a = suc zero`、`b = zero`。
5. **索引成本**：用 `antt report --no-cache src/Indexed.antt` 与 `src/IndexedPatterns.antt` 比较 `flip_value` 和 `flip_patterns` 的 E/K；再把 `flip_patterns` 的 absurd clause 删掉，记录 `MissingCases`。

## 本章重点整理

- `std.Nat` 是 unary 归纳类型，`◌+◌` 在第二个参数上递归；`n + zero` 计算，`zero + n` 在变量上卡住，需要 `zero-add`。
- `Prim.Native.Nat` 是原生数字，具体 numeral 上的 `+`、`*`、`/`、`%`、`^`、`compare` 直接计算；变量上的线性关系用 `omega`。
- `omega` 只读 `Prim.Native.Nat` 的 `≤`/`<`/`≡`/`≢`、`min`/`max`、`/`/`%` 等；不读 `std.Nat` 的 `◌≤◌`。
- `refl` 只证明两边算到同一个项；算不动时看拒绝里的“computes no further”，再决定补引理、换 `omega` 或加 `unfolding`。
- 普通定义默认 opaque；`unfolding name` 只对当前声明生效，`abbrev` 自动展开，`unfoldable` 允许别处展开。
- 索引类型递归优先用变量索引 + 值构造子匹配；索引模式要补 absurd clause，成本更高。
- `native.Decide` 等模块需要额外挂载 `/data/rattle/antt/lib/native`，启用 native 扩展本身不会自动暴露模块。

## 自我检核

- [ ] 我能解释 `n + zero` 与 `zero + n` 在 `std.Nat` 里为什么一个算得动、一个卡住。
- [ ] 我能说出 `Prim.Native.Nat` 的 total 减法、除法、取模、`pred`、`0 ^ 0` 的结果。
- [ ] 我能解释 `x + 1 ≡ suc x` 为什么不能用 `refl`，但可以用 `omega`。
- [ ] 我能解释 `unfolding double` 的作用，以及 `abbrev`/`unfoldable` 的区别。
- [ ] 我能解释 `pred n ≡ n` 和 `min a b ≡ a` 为什么不是定理，并给出反例。
- [ ] 我能解释 `flip_value` 与 `flip_patterns` 的 E/K 差异，以及 absurd clause 为什么必要。

## 延伸阅读

- **[AnTT `docs/primer.md` §6.3](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 “Arithmetic: `omega` for what is linear; no `linarith`, `ring`, `decide`”。学 `omega` 的线性边界、`ℕ` 定律和 `≤`/`<` 的写法；前提：Ch 18。
- **[AnTT `docs/primer-pitfalls.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-pitfalls.md)** — 读与自然数、计算卡住、opaque 定义、索引类型相关的条目。学常见拒绝与修复方式；前提：本章例 1–5。
- **[AnTT `lib/native/src/OmegaExamples.antt`](https://github.com/anthropics/rattle/blob/main/antt/lib/native/src/OmegaExamples.antt)** — 读 `grows`、`a_chain`、`a_quotient`、`a_remainder`、`a_pair`。学 `omega` 在 native 运算上的实际用法；前提：本章例 2。
- **[AnTT `lib/src/Nat.antt` 与 `lib/native/src/Decide.antt`](https://github.com/anthropics/rattle/tree/main/antt/lib)** — 读 `std.Nat` 的定律、`Prim.Native.Nat` 的 total 约定与 `dec_le`。学两套自然数的库接口；前提：本章例 1、例 2、例 6。
- **[AnTT `docs/primer-tactics.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-tactics.md)** — 读 `omega L` 与 “What a call tries before it refuses”。学 `omega` 读哪些假设、何时给模型值；前提：Ch 18、本章例 2。

下一章从“为什么算不动”转向“算得太慢怎么办”：step limit、`ResourceLimit`、`antt report`、慢检查四步、缓存、并行与 early cutoff。

→ [Ch 21 — 慢检查与性能调优](./21-slow-checks-performance.md)
