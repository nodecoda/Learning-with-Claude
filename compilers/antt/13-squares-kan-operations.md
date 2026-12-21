# Ch 13 — 方形、依赖路径与 Kan 操作

> **目标**：理解 `Square`、`PathP`、`hcom`、`coe`、`com` 的语法和计算规则，知道 Kan 操作为什么存在、在什么类型上计算、在什么类型上卡住，并能从 `TypeMismatch` 和 `BoundaryMismatch` 判断问题出在 cap、tube 还是类型线。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM、GCC 15.2.0；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`（`rustc 1.99.0-nightly (d453bdd8f 2026-08-14)`）。本章示例在 `/tmp/antt-agent-c` 的 `agent_c` 项目中运行，`std` 挂载到 `/data/rattle/antt/lib`。不同 commit 的错误文案和声明计数可能变化。

## 为什么需要这个？

Ch 10 定义了路径 `x ≡ y`，Ch 12 把路径展开成带两端面的扩展类型。但只定义路径还不够：两条路径怎样组合？一条路径怎样反转？依赖类型怎样沿路径运输？如果这些操作只是公理，证明助手可以检查类型，却无法在封闭项上计算。

Cubical type theory 的答案是 Kan 操作。类型不只分类项，还带“立方体填充”结构：

- `hcom`（homogeneous composition）在同一个类型里，把 cap 和若干 tube 组合成一个新的立方体；
- `coe`（coercion）沿一条类型线 `k. A` 把元素从 `A r` 运输到 `A s`；
- `com`（heterogeneous composition）在类型随维度变化的族里做组合，展开成 `hcom` 加 `coe`。

`std.Path` 里的 `sym`、`∙`、`subst`、`transport`，以及 HIT 消去器的计算规则，都建立在这三个操作上。例如路径组合 `p ∙ q` 的定义就是 `hcom`：

```
then {a = a} p q = λ i. hcom 0 1 (p i) [ i = 0 ↦ _. a | i = 1 ↦ k. q k ]
```

在 MLTT 里，路径组合可以通过路径归纳 `J` 定义，但它在变量上通常不按 `refl` 计算；在 cubical 类型论里，`hcom` 是内核的原始操作，类型 former 会给出自己的计算规则，封闭数据类型的组合可以直接算到构造子。代价是 `hcom`/`coe` 不是普通函数：它们有边界条件，在变量类型上会卡住，而且没有 regularity（规则性）。

AnTT 采用 ABCFHL 和 Angiuli 等人的 Cartesian cubical 设计：`hcom r s` 和 `coe r s` 都带两个端点，维度上没有 De Morgan 连接词，`V` 代替 `Glue`。理解 `hcom`/`coe` 的计算规则，是读懂 Ch 14 的 HIT、Ch 15 的 univalence 和后续内核实现的前提。

## 先建立直觉

先看 `hcom` 的几何图像。`hcom r s cap [ φ ↦ k. tube ]` 从 `r` 走到 `s`：起点是 `cap`，在每个面 `φ` 上沿着 `tube` 走，最后得到一个同类型的新值。

```
              s
        ┌───────────┐
        │           │
 tube   │   hcom    │ tube
 (φ)    │           │ (φ)
        │           │
        └───────────┘
              r
             cap

r = s        hcom 退化为 cap
φ 成立       hcom 计算为 tube 在 s 处的值
没有 tube    hcom 0 1 a [ ] 在变量类型上不等于 a
```

`coe` 的图像是一条类型线：`A 0` 和 `A 1` 是两个端点类型，`coe 0 1 (k. A k) a` 把 `a : A 0` 搬到 `A 1`。

```
A 0 ────── A k ────── A 1
 a          ?           coe 0 1 (k. A k) a

coe r r (k. A k) a      定义上等于 a
coe 0 1 (_. ℕ) n        在封闭数据类型 ℕ 上计算为 n
coe 0 1 (_. A) a        在变量类型 A 上不定义等于 a
```

`com` 把两者合在一起：cap 在 `A r`，目标在 `A s`，所以 cap 和每条 tube 都要先沿类型线 `coe` 到 `s`，再做 `hcom`。

```
com r s (k. A) cap [ φ ↦ k. tube ]
  = hcom r s A[s/k] [ φ ↦ k. coe k s (m. A m) tube ] (coe r s (k. A k) cap)
```

方形 `Square` 则是二维的 `hcom` 视角：四条边分别放在 `i = 0`、`i = 1`、`j = 0`、`j = 1` 上，内部由 `hcom` 填充。

## 例 1：方形、路径组合与依赖路径

下面这个文件包含本章的主干：`Square`、路径组合 `then`、填充方形 `then_filler`、`hcom` 的端点计算、`coe`、`PathP`、`from_path_p`/`to_path_p` 和异质组合 `com`。

```antt
from std.Nat use ℕ, zero
from std.Path use PathP, from_path_p, to_path_p, refl, ◌≡◌

abbrev Square {ℓ} : {A : Type ℓ} {a b c d : A}
    → a ≡ b → c ≡ d → a ≡ c → b ≡ d → Type ℓ
Square {A = A} top bottom left right =
    (i j : 𝕀) → A [ i = 0 ↦ top j | i = 1 ↦ bottom j | j = 0 ↦ left i | j = 1 ↦ right i ]

then {ℓ} : {A : Type ℓ} {a b c : A} → a ≡ b → b ≡ c → a ≡ c
then {a = a} p q = λ i. hcom 0 1 (p i) [ i = 0 ↦ _. a | i = 1 ↦ k. q k ]

then_filler {ℓ} : {A : Type ℓ} {a b c : A} (p : a ≡ b) (q : b ≡ c)
    → Square p (then p q) refl q
unfolding then
then_filler {a = a} p q = λ j i. hcom 0 j (p i) [ i = 0 ↦ _. a | i = 1 ↦ k. q k ]

at_the_start {ℓ} : {A : Type ℓ} {a b c : A} (p : a ≡ b) (q : b ≡ c)
    → ◌≡◌ {A = a ≡ b} (λ i. then_filler p q 0 i) p
at_the_start p q = refl

on_the_face {ℓ} : {A : Type ℓ} {a b c : A} (p : a ≡ b) (q : b ≡ c)
    → ◌≡◌ {A = b ≡ c} (λ j. then_filler p q j 1) q
on_the_face p q = refl

move {ℓ} : (A : 𝕀 → Type ℓ) → A 0 → A 1
move A a = coe 0 1 (k. A k) a

move_line {ℓ} : (A : 𝕀 → Type ℓ) (a : A 0) → PathP (λ i. A i) a (move A a)
unfolding move
move_line A a = λ i. coe 0 i (k. A k) a

stays {ℓ} : (A : 𝕀 → Type ℓ) (r : 𝕀) (a : A r) → coe r r (k. A k) a ≡ a
stays A r a = refl

still_ℕ : (n : ℕ) → coe 0 1 (_. ℕ) n ≡ n
still_ℕ n = refl

closed_hcom : hcom 0 1 zero [ ] ≡ zero
closed_hcom = refl

carry {ℓ} : (A : 𝕀 → Type ℓ) {a b : A 0} → a ≡ b → move A a ≡ move A b
unfolding move
carry A {a = a} {b = b} p =
    λ i. com 0 1 (k. A k) (p i) [ i = 0 ↦ k. coe 0 k (m. A m) a | i = 1 ↦ k. coe 0 k (m. A m) b ]

move_line_end {ℓ} : (A : 𝕀 → Type ℓ) (a : A 0) → coe 0 1 (k. A k) a ≡ move A a
move_line_end A a = from_path_p (λ i. A i) (move_line A a)

move_line_back {ℓ} : (A : 𝕀 → Type ℓ) (a : A 0) → PathP (λ i. A i) a (move A a)
move_line_back A a = to_path_p (λ i. A i) (move_line_end A a)
```

检查整个文件：

```sh
antt check --no-cache src/Ch13_Kan.antt
```

本机输出：

```
src/Ch13_Kan.antt: 13 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

查看两个关键类型：

```sh
antt type --no-cache src/Ch13_Kan.antt then_filler
antt type --no-cache src/Ch13_Kan.antt move_line
```

```
{A : Type ℓ} → {a : A} → {b : A} → {c : A} → (p : a ≡ b) → (q : b ≡ c) → Square p (then p q) (refl {A = A} {a = a}) q
(A : 𝕀 → Type ℓ) → (a : A 0) → PathP (λ (i : 𝕀). A i) a (move A a)
```

逐段解释：

- `Square p (then p q) refl q` 表示一个方形：上边是 `p`，下边是 `then p q`，左边是 `refl`，右边是 `q`。`then_filler` 用 `hcom 0 j` 构造这个方形：当 `j = 0` 时 `hcom` 的起点和终点相同，计算为 `p i`；当 `j = 1` 时计算为 `then p q i`。
- `then` 是路径组合：`hcom 0 1 (p i)` 从 `p i` 出发，在 `i = 0` 面上保持在 `a`，在 `i = 1` 面上沿 `q` 走到 `c`。`at_the_start` 和 `on_the_face` 都是 `refl`，因为 `then_filler` 在 `j = 0` 和 `i = 1` 上按 `hcom` 规则计算。
- `move A a = coe 0 1 (k. A k) a` 沿类型线 `A` 把 `a` 从 `A 0` 搬到 `A 1`。`move_line` 给出依赖路径 `PathP (λ i. A i) a (move A a)`：中间点 `coe 0 i (k. A k) a` 是逐步运输的结果。
- `stays` 是 `coe r r` 的定义恒等式；`still_ℕ` 是封闭数据类型 `ℕ` 上的 `coe`，因为 `ℕ` 没有参数和索引，`coe 0 1 (_. ℕ) n` 直接计算为 `n`；`closed_hcom` 同理，`hcom 0 1 zero [ ]` 在 `ℕ` 上计算为 `zero`。
- `carry` 用 `com` 把 `A 0` 中的路径 `p` 搬到 `A 1` 中：cap 是 `p i`，两条 tube 分别是 `a` 和 `b` 沿 `A` 的 coercion 线。因为目标类型是 `A 1` 而 cap 在 `A 0`，这里必须用 `com`，不能只用 `hcom`。
- `move_line_end` 用 `from_path_p` 把依赖路径 `move_line` 转成端点类型中的路径 `coe 0 1 (k. A k) a ≡ move A a`；`move_line_back` 用 `to_path_p` 转回 `PathP`。这两个方向是互逆的（`to_path_p-from_path_p`、`from_path_p-to_path_p`），但转换本身不是定义相等。

## 例 2：没有 regularity 时，变量类型上的 `coe` 和空 tube `hcom`

`coe 0 1 (_. A) a` 在变量类型 `A` 上不是定义等于 `a`，`hcom 0 1 a [ ]` 也不是定义等于 `a`。它们各自有一条路径，但不是 `refl`。下面这个文件给出正确写法。

```antt
from std.Path use ◌≡◌

still {ℓ} : {A : Type ℓ} (a : A) → coe 0 1 (_. A) a ≡ a
still {A = A} a = λ k. coe k 1 (_. A) a

empty_hcom_path {ℓ} : {A : Type ℓ} (a : A) → hcom 0 1 a [ ] ≡ a
empty_hcom_path {A = A} a = λ k. hcom k 1 a [ ]

com_const {ℓ} : {A : Type ℓ} (a : A) → com 0 1 (_. A) a [ ] ≡ a
com_const {A = A} a = λ k. com k 1 (_. A) a [ ]
```

检查：

```sh
antt check --no-cache src/Ch13_Extra.antt
```

```
src/Ch13_Extra.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

查看三个类型：

```sh
antt type --no-cache src/Ch13_Extra.antt still
antt type --no-cache src/Ch13_Extra.antt empty_hcom_path
antt type --no-cache src/Ch13_Extra.antt com_const
```

```
{A : Type ℓ} → (a : A) → coe 0 1 (x. A) a ≡ a
{A : Type ℓ} → (a : A) → hcom 0 1 a [ ] ≡ a
{A : Type ℓ} → (a : A) → hcom 0 1 (coe 0 1 (x. A) a) [ ] ≡ a
```

`still` 的证明是 `λ k. coe k 1 (_. A) a`：从 `k = 1` 开始，`coe 1 1` 是恒等，所以路径的右端是 `a`；从 `k = 0` 开始是 `coe 0 1`。`empty_hcom_path` 同理，用 `hcom k 1 a [ ]` 作为从 `hcom 0 1 a [ ]` 到 `a` 的路径。`com_const` 的类型在 `antt type` 中被打印成 `hcom 0 1 (coe 0 1 (x. A) a) [ ]`，这直接展示了 `com` 展开为 `hcom` 加 `coe`。

## 例 3：卡住与 tube 起点错误

### 3.1 在变量类型上直接用 `refl`

```antt
from std.Path use refl, ◌≡◌

bad_still : {A : Type 0} (a : A) → coe 0 1 (_. A) a ≡ a
bad_still {A = A} a = refl

bad_hcom : {A : Type 0} (a : A) → hcom 0 1 a [ ] ≡ a
bad_hcom {A = A} a = refl
```

运行：

```sh
antt check --no-cache src/Ch13_Stuck.antt
```

本机输出：

```
src/Ch13_Stuck.antt:4:23: TypeMismatch: in `bad_still`: expected type `coe 0 1 (x. A) a ≡ a`, but this has type `◌≡◌ {A = A} (coe 0 1 (x. A) a) (coe 0 1 (x. A) a)`
  computed as far as they go, the two types are `Path A (coe 0 1 (x. A) a) a` (expected) and `Path A (coe 0 1 (x. A) a) (coe 0 1 (x. A) a)` (found)
src/Ch13_Stuck.antt:7:22: TypeMismatch: in `bad_hcom`: expected type `hcom 0 1 a [ ] ≡ a`, but this has type `◌≡◌ {A = A} (hcom 0 1 a [ ]) (hcom 0 1 a [ ])`
  computed as far as they go, the two types are `Path A (hcom 0 1 a [ ]) a` (expected) and `Path A (hcom 0 1 a [ ]) (hcom 0 1 a [ ])` (found)
src/Ch13_Stuck.antt: 0 declaration(s) admitted, 2 rejected, 0 with holes
exit=1
```

错误信息把两边都展开了：`refl` 只能证明 `x ≡ x`，而目标要求 `x ≡ a`。在变量类型 `A` 上，内核不知道 `A` 是封闭数据类型，也不会假设 regularity，所以 `coe 0 1 (_. A) a` 和 `hcom 0 1 a [ ]` 都不会归约到 `a`。正确写法是例 2 的 `still` 和 `empty_hcom_path`。

### 3.2 tube 没有从 cap 开始

```antt
from std.Path use ◌≡◌

bad_tube {ℓ} : {A : Type ℓ} {a b : A} (p : a ≡ b)
    → (i : 𝕀) → A [ i = 0 ↦ a | i = 1 ↦ b ]
bad_tube {a = a} {b = b} p = λ i. hcom 0 1 a [ i = 0 ↦ _. a | i = 1 ↦ _. b ]
```

运行：

```sh
antt check --no-cache src/Ch13_TubeBad.antt
```

本机输出：

```
src/Ch13_TubeBad.antt:5:74: BoundaryMismatch: where `i = 1` this tube starts with `b` (at `0`), but the cap is `a` there — an `hcom`'s tubes must start at the cap (in `bad_tube`)
src/Ch13_TubeBad.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

`hcom 0 1 a [ ... ]` 的 cap 是 `a`，所以每条 tube 在 `k = 0` 时必须等于 `a`。第二条 tube `i = 1 ↦ _. b` 在 `k = 0` 处给出 `b`，与 cap 不一致，于是报 `BoundaryMismatch`。正确写法是让 tube 从 `a` 出发，例如 `i = 1 ↦ k. p k`；这样在 `k = 0` 处是 `p 0 = a`，在 `k = 1` 处是 `p 1 = b`。

## 底层机制：内核怎样执行 Kan 操作

### `hcom` 的类型规则与求值

内核里 `hcom` 的规则是：

```
Γ ⊢ A : Type ℓ    Γ ⊢ φ cof    Γ,z,[φ] ⊢ t : A    Γ ⊢ b : A [φ ↦ t[r/z]]
──────────────────────────────────────────────────────────────────────────
Γ ⊢ hcom r s A ⟨φ ↦ z.t⟩ b : A
  r = s ⊢ hcom … ≡ b
  φ     ⊢ hcom … ≡ t[s/z]
```

源语言写成 `hcom r s cap [ φ ↦ k. tube ]`：cap 在前，tube 在后，类型由期望类型给出。求值时内核按以下顺序检查：

1. 如果 `r` 与 `s` 定义相等，返回 `cap`。
2. 如果当前上下文蕴含某个 tube 的面 `φₖ`，返回该 tube 在 `s` 处的值。
3. 否则看类型 `A` 的头部 former，按该 former 的规则计算：
   - Π 类型：`hcom r s ((x : A) → B) ... f` 变成 `λ x. hcom r s B[x] ... (f x)`；
   - 扩展类型：`hcom` 进入边界，变成 `⟨ī⟩ hcom r s A [φ ↦ _.u | ψ ↦ z. t z @ ī] (e @ ī)`；
   - 封闭数据类型：在构造子上做结构组合，例如 `ℕ` 上的 `hcom 0 1 zero [ ]` 计算为 `zero`；
   - 中性类型或变量类型：卡住，保持为一个 neutral 的 `hcom` 值。

没有 validity 要求：tube 的 cofibration 可以是任意 cofibration，包括 `⊥`，所以 `hcom 0 1 a [ ]` 是合法的。但它在变量类型上不等于 `a`；只有当 `r = s`、面成立或类型是能计算的数据类型时，才归约。

### `coe` 的类型规则与求值

内核里 `coe` 的规则是：

```
Γ,z ⊢ A : Type ℓ    Γ ⊢ t : A[r/z]
──────────────────────────────────────    coe r r (z.A) t ≡ t
Γ ⊢ coe r s (z.A) t : A[s/z]
```

源语言写成 `coe r s (k. A) a`，其中 `k. A` 是一个绑定器，不是 λ；`PathP` 才接受函数 `λ i. A`。求值规则：

- `coe r r (k. A) a` 定义上等于 `a`（`stays`）。
- `coe` 在封闭数据类型上平凡，例如 `coe 0 1 (_. ℕ) n` 计算为 `n`（`still_ℕ`）。
- `coe` 在 Π 类型上变成逐点 coercion：`λ x'. coe r s (z. B[coe s z (z.A) x' / x]) (f (coe s r (z.A) x'))`。
- `coe` 在扩展类型上变成 `⟨ī⟩ com r s (z.A) [φ ↦ z.u] (e @ ī)`。
- `coe` 在变量类型或中性类型上卡住，不定义等于 `a`（`bad_still`）。
- `coe` 在 `Type ℓ` 上返回原类型；`hcom` 在 `Type ℓ` 上形成 formal composite type，Ch 15 的 univalence 会用到。

注意 `coe` 不满足 regularity：即使类型线 `k. A` 不依赖 `k`，`coe 0 1 (_. A) a` 在变量 `A` 上也不定义等于 `a`。这就是 `still` 需要一条路径、而 `bad_still` 不能用 `refl` 的原因。

### `com` 的展开

`com` 是异质组合，内核展开为：

```
com r s (z.A) ⟨φ ↦ z.t⟩ b
  := hcom r s A[s/z] ⟨φ ↦ z. coe z s (z.A) t⟩ (coe r s (z.A) b)
```

也就是说，cap 先沿 `z. A` 从 `r` coercion 到 `s`，每条 tube 在组合时从当前阶段 `z` coercion 到 `s`，然后在目标类型 `A[s/z]` 里做 `hcom`。在 `Ch13_Extra.com_const` 中，`antt type` 把 `com 0 1 (_. A) a [ ]` 打印成 `hcom 0 1 (coe 0 1 (x. A) a) [ ]`，正好对应这条展开式。在 `carry` 中，`com` 的两条 tube 是 `coe 0 k (m. A m) a` 和 `coe 0 k (m. A m) b`，它们把 `a`、`b` 的 coercion 线接到 cap `p i` 上。

### `PathP` 与 `Square`

`PathP` 是一元、两端点的扩展类型：

```
PathP A a b = (i : 𝕀) → A i [ i = 0 ↦ a | i = 1 ↦ b ]
```

`Square` 是二元、四边的扩展类型：

```
Square top bottom left right =
  (i j : 𝕀) → A [ i = 0 ↦ top j | i = 1 ↦ bottom j
                | j = 0 ↦ left i | j = 1 ↦ right i ]
```

两者不是同一个类型：`PathP (λ i. p i ≡ q i) ...` 是“路径之间的依赖路径”，`Square` 是二维立方体。`λ i j. h i j` 可以在某些情形下把一个转成另一个，但类型检查时不要把两者混用。`from_path_p` 和 `to_path_p` 是依赖路径与端点类型中的路径之间的转换：

```
from_path_p A p = λ i. coe i 1 (k. A k) (p i)
to_path_p A q   = λ i. hcom 0 1 (coe 0 i (k. A k) a) [ i = 0 ↦ _. a | i = 1 ↦ j. q j ]
```

`move_line_end` 和 `move_line_back` 展示了这两个方向；它们不是定义相等，而是互逆的路径。

## 对比与取舍

| 操作 / 类型 | 语法 | 作用 | 计算行为 | 卡住条件 | 本章例子 |
| --- | --- | --- | --- | --- | --- |
| `hcom` | `hcom r s cap [ φ ↦ k. tube ]` | 同类型组合 | `r=s` 退化为 cap；面成立取 tube；数据类型结构组合 | 变量/中性类型、无面且 `r≠s` | `then`、`face_hcom` |
| `coe` | `coe r s (k. A) a` | 沿类型线运输 | `r=s` 恒等；封闭数据类型平凡；Π/Ext 逐点 | 变量/中性类型 | `move`、`still` |
| `com` | `com r s (k. A) cap [ ... ]` | 异质组合 | 展开为 `hcom` + `coe` | 依赖上述两者 | `carry`、`com_const` |
| `PathP` | `PathP A a b` | 依赖路径 | 由扩展类型和 Kan 规则计算 | 类型线/端点不计算 | `move_line` |
| `Square` | `(i j : 𝕀) → A [ ... ]` | 二维方形 | 由扩展类型和 `hcom` 填充 | 边界不匹配 | `then_filler` |
| `refl` | `refl` | 自反路径 | 只证明 `x ≡ x` | 目标两端不定义相等 | `at_the_start`、`stays` |

取舍的核心是“计算换结构”：

- 用 `hcom`/`coe` 作为原始操作，封闭数据类型和扩展类型上的组合、运输能直接计算；代价是内核要维护每个 former 的 Kan 规则，变量类型上会卡住。
- 不假设 regularity，使 univalence 和 HIT 的计算规则能与立方模型一致；代价是 `coe 0 1 (_. A) a ≡ a` 和 `hcom 0 1 a [ ] ≡ a` 需要显式路径，不能写成 `refl`。
- `com` 让依赖类型里的组合写起来自然，但它不是新的原始操作，而是 `hcom` 和 `coe` 的展开；理解展开式有助于读懂类型打印和错误信息。

## 踩雷集锦

1. **错误直觉**：`hcom 0 1 a [ ]` 没有 tube，所以定义上等于 `a`。  
   **正确认识**：在变量类型上它不是 `a`；路径是 `λ k. hcom k 1 a [ ]`。只有 `r = s`、面成立或类型能计算（如封闭 `ℕ`）时才归约。

2. **错误直觉**：`coe 0 1 (_. A) a` 沿常量类型线，所以定义上等于 `a`。  
   **正确认识**：AnTT 没有 regularity；在变量 `A` 上 `coe` 卡住，`bad_still` 用 `refl` 会失败。正确路径是 `λ k. coe k 1 (_. A) a`。

3. **错误直觉**：`hcom` 的 tube 只要终点对就行，起点可以随便写。  
   **正确认识**：每条 tube 在 `k = r` 处必须等于 cap，交叠面也必须一致。`bad_tube` 在 `i = 1` 面从 `b` 开始，而 cap 是 `a`，报 `BoundaryMismatch`。

4. **错误直觉**：`com` 和 `hcom` 只是拼写不同，可以互换。  
   **正确认识**：`com` 用于类型随维度变化的族，cap 在 `A r` 而结果在 `A s`；它展开为 `hcom` 加 `coe`。`carry` 必须用 `com`，因为 `p i` 在 `A 0`，结果要在 `A 1`。

5. **错误直觉**：`PathP` 就是 `p ≡ q`，`Square` 就是两条路径的相等。  
   **正确认识**：`PathP` 是依赖路径，类型线随 `i` 变化；`Square` 是二维扩展类型。它们可以通过 `λ` 在某些情形下互相转换，但不是同一个类型。

6. **错误直觉**：`coe` 在 `Type ℓ` 上也会把类型变成另一个类型。  
   **正确认识**：`coe r s (z. Type ℓ) A` 返回 `A`；`hcom` 在 `Type ℓ` 上形成 formal composite type。Univalence 的 `V` 类型在 Ch 15 才引入真正的类型等价运输。

## 进阶：再往深一层

### 为什么 `from_path_p` 和 `to_path_p` 都需要

`PathP A a b` 是 `A i` 上的依赖路径，而 `coe 0 1 (k. A k) a ≡ b` 是 `A 1` 中的普通路径。两者通过 `from_path_p` 和 `to_path_p` 转换：

- `from_path_p A p` 把依赖路径的每个点 `p i : A i` coercion 到 `A 1`，得到 `λ i. coe i 1 (k. A k) (p i)`。
- `to_path_p A q` 从 `coe 0 1 (k. A k) a` 到 `b` 的路径 `q` 出发，用 `hcom` 把 coercion 线 `λ i. coe 0 i (k. A k) a` 和 `q` 接起来。

`to_path_p-from_path_p` 和 `from_path_p-to_path_p` 证明两个方向互逆，但它们不是 `refl`：转换过程包含 `coe` 和 `hcom`，在变量类型上不会定义归约。这个设计让依赖路径和普通路径可以在需要时互换，同时保持内核规则简单。

### 数据类型上的 Kan 操作

在封闭数据类型（如 `ℕ`、`Bool`）上，`hcom` 和 `coe` 有直接的计算规则：`hcom` 在构造子上逐字段组合，`coe` 在无参数、无索引的封闭类型上是恒等。`still_ℕ` 和 `closed_hcom` 就是这两个规则的例子。

在带参数的数据类型（如 `List A`）、带索引的数据类型（如 `Vec A n`）或 HIT 上，`coe` 可能产生内核内部的 `fcoe`/`tcoe`，`hcom` 可能产生 `fhcom`。这些形式在 `antt nf` 和错误信息里可能出现，源语言一般仍然写 `coe`/`hcom`。Ch 14 的 HIT 会用到这些规则：路径构造子的消去器需要在边界上做 `hcom`/`coe`，集合截断的 `hub`/`spoke` 也依赖它们。

### `hcom` 在宇宙上的类型

`hcom r s (Type ℓ) [ φ ↦ k. A k ] B` 是一个 formal composite type，不是一个普通类型表达式。它的元素是 `([ φ ↦ u ], a)` 这样的对：`a` 是 cap，`u` 是面 `φ` 上的类型。`cap` 可以取出 cap 部分。这个机制让 `hcom` 能在类型层面使用，也是 Ch 15 的 univalence 和 `V` 类型的基础。

## 动手练习

1. 写 `sym_by_hcom : {A : Type ℓ} {a b : A} → a ≡ b → b ≡ a`，只用 `hcom`，不要用库里的 `sym`。再证明它和 `sym` 定义相等。
2. 写 `hcom_at_start : {A : Type ℓ} (a : A) → hcom 0 0 a [ ] ≡ a` 和 `coe_at_start : {A : Type ℓ} (a : A) → coe 0 0 (_. A) a ≡ a`，说明为什么这两个可以是 `refl`，而例 2 的 `still`/`empty_hcom_path` 不能。
3. 把 `bad_tube` 的第二条 tube 改成从 `a` 出发，使它通过检查；再改变第一条 tube 的终点，观察 `BoundaryMismatch` 如何报告交叠面。
4. 在 `carry` 里把 `com` 换成 `hcom`，观察类型错误；解释为什么 `p i : A 0` 不能直接作为 `A 1` 中的 cap。
5. 阅读 `std.Path` 里的 `from_path_p`、`to_path_p`、`to_path_p-from_path_p` 和 `from_path_p-to_path_p`，画出它们对应的方形，并说明每一步用了 `coe` 还是 `hcom`。

<details>
<summary>练习 1 的一个可行写法</summary>

```antt
from std.Path use sym, refl, ◌≡◌

sym_by_hcom {ℓ} : {A : Type ℓ} {a b : A} → a ≡ b → b ≡ a
sym_by_hcom {a = a} p = λ i. hcom 0 1 a [ i = 0 ↦ j. p j | i = 1 ↦ _. a ]

sym_by_hcom_matches {ℓ} : {A : Type ℓ} {a b : A} (p : a ≡ b) → sym_by_hcom p ≡ sym p
unfolding sym_by_hcom
sym_by_hcom_matches p = refl
```

检查结果：

```sh
antt check --no-cache src/Ch13_Exercise.antt
```

```
src/Ch13_Exercise.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

查看类型：

```sh
antt type --no-cache src/Ch13_Exercise.antt sym_by_hcom
```

```
{A : Type ℓ} → {a : A} → {b : A} → a ≡ b → b ≡ a
```

</details>

## 本章重点整理

- `hcom r s cap [ φ ↦ k. tube ]` 在同类型里组合：`r = s` 退化为 cap，面 `φ` 成立时取 tube 在 `s` 处的值，tube 必须从 cap 开始并在交叠面一致。
- `coe r s (k. A) a` 沿类型线运输：`coe r r` 是恒等，封闭数据类型上平凡，变量类型上卡住，不满足 regularity。
- `com r s (k. A) cap [ ... ]` 是异质组合，展开为 `hcom` 加 `coe`；`carry` 展示了在依赖族里搬运路径的写法。
- `PathP A a b` 是依赖路径，`Square` 是二维扩展类型；`from_path_p`/`to_path_p` 在依赖路径和端点类型中的路径之间转换，但不是定义相等。
- 内核按 `r = s`、面、类型头部 former 的顺序执行 Kan 操作；在变量或中性类型上卡住，保持 neutral 值。
- 没有 regularity：`coe 0 1 (_. A) a ≡ a` 和 `hcom 0 1 a [ ] ≡ a` 需要显式路径，不能写 `refl`；封闭 `ℕ` 上则可以。
- `hcom` 在 `Type ℓ` 上形成 formal composite type，`coe` 在 `Type ℓ` 上返回原类型，这是 univalence 的接口。

## 自我检核

- [ ] 能写出 `hcom`、`coe`、`com` 的语法，并说出 cap 和 tube 的顺序。
- [ ] 能解释 `hcom` 在 `r = s`、面成立、封闭数据类型、变量类型四种情况下的行为。
- [ ] 能解释为什么 `bad_still` 和 `bad_hcom` 不能用 `refl`，以及 `still`、`empty_hcom_path` 怎样修复。
- [ ] 能画出 `then_filler` 的方形，并说明 `at_the_start` 和 `on_the_face` 为什么是 `refl`。
- [ ] 能区分 `PathP`、`Square` 和普通路径 `x ≡ y`。
- [ ] 能解释 `com` 的展开式，以及 `carry` 为什么必须用 `com` 而不是 `hcom`。
- [ ] 能说出 `bad_tube` 的 `BoundaryMismatch` 对应哪条 tube、哪个面、哪个起点。
- [ ] 能解释为什么 `still_ℕ` 和 `closed_hcom` 可以是 `refl`，而变量类型上的版本不行。

## 延伸阅读

- **[AnTT `primer-cubes.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-cubes.md)** — 读“The forms”中的 `hcom`、`coe`、`com`、Fillers 和“How to fill a square”；学 cap/tube 的顺序、面计算、`coe` 的边界和方形填充步骤。前提：Ch 12 的扩展类型与面。
- **[AnTT `docs/kernel/cubical.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/cubical.md)** — 读“The Kan operations”整节，重点看 `hcom`/`coe` 的类型规则、`com` 的展开、Π/Ext/Type 的逐 former 规则，以及“Not definitional”清单；学内核怎样在变量类型上卡住、为什么不假设 regularity。前提：本章例 1–3。
- **[AnTT `docs/surface-syntax.md` §1.6](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — 读“Cubical proofs, with the spelling crib”和 §2.4；学 `hcom`/`coe`/`com` 的源语言拼写、`PathP` 的定义、`from_path_p`/`to_path_p` 的用法，以及和 Cubical Agda 的差异。前提：本章的语法与例 1。
- **[HoTT Book, Chapter 2](https://homotopytypetheory.org/book/)** — 读 §2.1–2.4 和 §2.9–2.11 的路径组合、运输、函数外延；学路径代数的数学直觉，再对照本章的 `hcom`/`coe` 计算规则。前提：Ch 10 的 `≡` 和 `std.Path`。
- **[Angiuli et al., *Syntax and models of Cartesian cubical type theory*](https://www.cambridge.org/core/journals/mathematical-structures-in-computer-science/article/syntax-and-models-of-cartesian-cubical-type-theory/01B9E98DF997F0861E4BA13A34B72A7D)** — 读 §2 的 Kan 操作和 §3 的模型；学 Cartesian 立方体的 `hcom`/`coe` 语义、为什么没有 regularity，以及它们怎样支持 univalence。前提：本章的规则；Ch 15 会继续使用 `V` 类型。
- **[Angiuli, Hou & Harper, *Computational Higher Type Theory III: Univalent Universes and Exact Equality*](https://arxiv.org/abs/1712.01800)** — 读关于 Kan 宇宙、exact equality 与 `hcom`/`coe` 计算规则的部分；学 Cartesian cubical 的 Kan 操作怎样支撑 univalent universe，并为 Ch 15 的 `V` 类型做铺垫。前提：本章的 `hcom`/`coe`/`com`；第一次读可以只看规则陈述。

本章把路径、方形和依赖运输接到了 `hcom`/`coe`/`com` 上。下一章我们用这些操作定义高阶归纳类型：圆、集合商、截断，以及带路径构造子的 `Bag` 和 `Ring`。

→ [Ch 14 高阶归纳类型](./14-higher-inductive-types.md)
