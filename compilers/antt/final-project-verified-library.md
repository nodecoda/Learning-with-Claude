# Final Project — 构建并验证一个 AnTT 小库

> **目标**：把前 31 章的核心概念落到一个真实可运行、可复检的 AnTT 项目 `ledger`：模块与导入、record/data、索引向量、路径等式、HIT、opacity、tactic、格式化、冷/热缓存、`antt report` 和 `antt-core` 双内核复检。完成后，你能独立搭建一个带证明的小库，并解释每个工具输出背后的含义。
>
> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，`antt` 与 `antt-core` 已 release 构建；Linux x86_64。本章所有命令和输出均在本机实测，项目位于 `/tmp/antt-final-3hikG3`（临时目录名会随 `mktemp` 变化），标准库挂载到 `/data/rattle/antt/lib`。Rattle 延伸部分为 guided，不伪造构建结果。

## 为什么做这个项目

前面的章节分别讲了语法、路径、HIT、tactic、内核、缓存和 Rattle。真正写一个库时，这些概念会同时出现：一个向量函数需要索引类型和 `elim` motive，一个记录更新需要 `unfolding`，一个路径引理需要 `ap` / `subst` / `fun_ext`，一个 HIT 需要 face 计算，一个 tactic 示例需要区分 `simp`、`rw`、`cc` 和 `search`。

`ledger` 是一个小型“账本库”：

- `Core`：记录 `Entry`、`Summary`，数据 `Ledger`，递归函数 `total` 和记录更新 `bump`；
- `Vec`：长度索引的 `Vec`、`vlen`、`append`、`vmap`、`vfilter`；
- `Paths`：`ap`、`subst`、`fun_ext`、路径组合与反转；
- `Circle`：HIT `S¹`、`loop`、`map-circle` 和 face 计算；
- `Tactics`：`simp`、`rw`、`cc`、`assumption`、`search`、`first_of`；
- `Opacity`：`unfoldable`、默认 opaque、`abbrev` 和 section；
- `Lib`：根模块，导出六个子模块。

这个项目不追求数学深度，而是把“证明库的骨架”走通。完成后，你可以把它扩展成更大的库，或者把同样的结构映射到 Rattle 的 `specs/`、`proofs/` 和 `Invariants.antt`。

## 概念覆盖表

| 概念 | 在项目中的位置 | 你应当能解释 |
|---|---|---|
| 名字、宇宙、隐式参数 | 所有模块的 `{A : Type 0}`、`{n : ℕ}` | 为什么 `Vec` 的参数在冒号左边、索引在右边 |
| record / 元组 / Σ | `Core.Entry`、`Core.Summary`、`vfilter` 的 `(k : ℕ) × Vec A k` | record 更新、Σ 依赖对、投影 |
| data / 模式匹配 / 递归 | `Ledger`、`Vec`、`S¹` | 子句、构造子、结构递归 |
| 索引类型 | `Vec`、`vlen_eq`、`append-len` | 索引方程、motive、`elim` |
| 模块 / 导入 / section | `Lib`、`from`、`mod _` | 模块树与导入图的区别 |
| opacity | `Opacity` | `unfoldable`、默认 opaque、`abbrev` |
| 路径 | `Paths` | `refl`、`ap`、`subst`、`fun_ext`、`∙`、`sym` |
| HIT | `Circle` | `base` / `loop`、face 计算、函数定义 |
| tactic | `Tactics` | `simp`、`rw`、`cc`、`assumption`、`search`、`first_of` |
| 缓存 / 报告 | `antt check`、`antt report` | 冷/热缓存、trust、`reused` |
| 双内核复检 | `antt-core --kernel both` | 为什么 `antt-core` 不读项目文件 |
| 工具链 | `antt fmt`、`type`、`info`、`nf`、`print` | 每个命令看的是哪一层 |

## 先建立直觉

项目结构：

```
ledger/
  antt-project.json        name = ledger, src = src, std = /data/rattle/antt/lib
  src/
    Lib.antt               pub mod Core, Vec, Paths, Circle, Tactics, Opacity
    Core.antt              记录、数据、递归、记录更新
    Vec.antt               长度索引向量、append、vmap、vfilter
    Paths.antt             ap / subst / fun_ext / 路径组合
    Circle.antt            HIT S¹、loop、map-circle
    Tactics.antt           simp / rw / cc / assumption / search / first_of
    Opacity.antt           unfoldable / opaque / abbrev / section
```

依赖关系：

```
Lib
 ├── Core ──▶ std.Nat, std.Path
 ├── Vec ───▶ std.Bool, std.Nat, std.Path
 ├── Paths ─▶ std.Nat, std.Path
 ├── Circle ▶ std.Path
 ├── Tactics ▶ std.Nat, std.Path
 └── Opacity ▶ std.Nat, std.Path
```

`Lib` 只声明模块树，不导入子模块的内容；每个子模块自己写 `from`。这和第 8 章的规则一致：`mod` 管树，`use` / `from` 管导入，`pub` 管导出。

## 第 1 步：项目文件与根模块

`antt-project.json`：

```json
{"name":"ledger","src":"src","mounts":{"std":"/data/rattle/antt/lib"}}
```

`src/Lib.antt`：

```antt
pub mod Core
pub mod Vec
pub mod Paths
pub mod Circle
pub mod Tactics
pub mod Opacity
```

这里没有 `pub use`，所以外部模块要使用 `ledger.Core.total` 这样的全名，或者在客户端写 `from ledger.Core use total`。根模块本身 0 个声明，`antt check` 会显示 `src/Lib.antt: 0 declaration(s) admitted`，这是正常的。

## 第 2 步：`Core` — 记录、数据与递归

`src/Core.antt`：

```antt
from std.Nat use suc, zero, ℕ, ◌+◌
from std.Path use refl, ◌≡◌

pub record Entry : Type 0 where
  amount : ℕ

pub data Ledger : Type 0 where
  empty : Ledger
  add : Entry → Ledger → Ledger

pub total : Ledger → ℕ
total empty = zero
total (add e rest) = e.amount + total rest

pub total-empty : total empty ≡ zero
unfolding total
total-empty = refl

pub total-add : (e : Entry) (rest : Ledger) → total (add e rest) ≡ e.amount + total rest
unfolding total
total-add e rest = refl

pub singleton : Entry → Ledger
singleton e = add e empty

pub singleton-total : (e : Entry) → total (singleton e) ≡ e.amount
unfolding singleton total
singleton-total e = refl

pub record Summary : Type 0 where
  count : ℕ
  sum : ℕ

pub empty-summary : Summary
empty-summary = record { count = zero; sum = zero }

pub summary-count : (s : Summary) → s.count ≡ s.count
summary-count s = refl

pub bump : Summary → Summary
bump s = record s { count = suc s.count }

pub bump-count : (s : Summary) → (bump s).count ≡ suc s.count
unfolding bump
bump-count s = refl
```

读法：

- `Entry` 是声明 record，字段 `amount : ℕ`，用 `e.amount` 访问。
- `Ledger` 是 data，两个构造子 `empty` 和 `add`。`total` 按构造子递归，是结构递归。
- `total-empty` / `total-add` 需要 `unfolding total`，因为 `total` 默认 opaque；同一模块可以展开，其他模块不行，除非标 `unfoldable`。
- `singleton-total` 同时展开 `singleton` 和 `total`，所以 `refl` 能看到计算。
- `Summary` 展示 record 更新：`record s { count = suc s.count }`。`bump-count` 证明更新后的字段等于预期值。
- `summary-count` 是平凡自反证明，用来演示 record 投影和 `refl`。

## 第 3 步：`Vec` — 索引类型、`elim` motive 与向量证明

`src/Vec.antt`：

```antt
from std.Bool use Bool, false, true
from std.Nat use suc, zero, ℕ
from std.Path use ap, refl, ◌≡◌

pub data Vec (A : Type 0) : ℕ → Type 0 where
  nil : Vec A zero
  cons : {n : ℕ} → A → Vec A n → Vec A (suc n)

infixl 65 ◌+ᵥ◌
abbrev ◌+ᵥ◌ : ℕ → ℕ → ℕ
zero +ᵥ n = n
suc m +ᵥ n = suc (m +ᵥ n)

pub vhead : {A : Type 0} {n : ℕ} → Vec A (suc n) → A
vhead (cons a v) = a

pub vtail : {A : Type 0} {n : ℕ} → Vec A (suc n) → Vec A n
vtail (cons a v) = v

pub vlen : {A : Type 0} {n : ℕ} → Vec A n → ℕ
vlen nil = zero
vlen (cons a v) = suc (vlen v)

pub vlen_eq : {A : Type 0} {n : ℕ} (v : Vec A n) → vlen v ≡ n
unfolding vlen
vlen_eq nil = refl
vlen_eq (cons a v) = ap suc (vlen_eq v)

infixr 5 ◌++ᵥ◌
pub ◌++ᵥ◌ : {A : Type 0} {m n : ℕ} → Vec A m → Vec A n → Vec A (m +ᵥ n)
nil ++ᵥ ys = ys
cons x xs ++ᵥ ys = cons x (xs ++ᵥ ys)

pub append-len : {A : Type 0} {m n : ℕ} (xs : Vec A m) (ys : Vec A n) → vlen (xs ++ᵥ ys) ≡ m +ᵥ n
append-len xs ys = vlen_eq (xs ++ᵥ ys)

pub vmap : {A B : Type 0} {n : ℕ} → (A → B) → Vec A n → Vec B n
vmap f nil = nil
vmap f (cons a v) = cons (f a) (vmap f v)

pub vmap-len : {A B : Type 0} {n : ℕ} (f : A → B) (v : Vec A n) → vlen (vmap f v) ≡ n
unfolding vlen vmap
vmap-len f nil = refl
vmap-len f (cons a v) = ap suc (vmap-len f v)

pub vhead-append :
    {A : Type 0} {m n : ℕ} (x : A) (xs : Vec A m) (ys : Vec A n) → vhead (cons x xs ++ᵥ ys) ≡ x
unfolding ◌++ᵥ◌ vhead
vhead-append x xs ys = refl

pub ex-vec : Vec ℕ (suc (suc zero))
ex-vec = cons zero (cons (suc zero) nil)

pub ex-head : vhead ex-vec ≡ zero
unfolding ex-vec vhead
ex-head = refl

pub vfilter : {A : Type 0} {n : ℕ} → (A → Bool) → Vec A n → (k : ℕ) × Vec A k
vfilter {A} p v = elim v as (λ k w. (k : ℕ) × Vec A k) [
  | nil ↦ (zero, nil)
  | cons x (xs → r) ↦ elim (p x) [ true ↦ (suc r.0, cons x r.1) | false ↦ r ]
]
```

关键点：

1. **参数与索引**。`Vec (A : Type 0) : ℕ → Type 0` 中 `A` 是参数，长度是索引。`nil : Vec A zero`，`cons` 把长度加一。
2. **自定义 `+ᵥ`**。`std.Nat` 的 `+` 在第二个参数上递归，`nil ++ᵥ ys` 的目标 `Vec A (zero + n)` 不能直接计算成 `Vec A n`。这里定义在第一个参数上递归的 `+ᵥ`，让 `nil` 分支直接通过。这是第 7 章讲过的“索引表达式要按定义相等计算”。
3. **`vlen_eq`**。对 `nil`，索引方程把 `n` 解成 `zero`，`refl` 成立；对 `cons`，归纳假设 `vlen v ≡ m`，用 `ap suc` 得到 `suc (vlen v) ≡ suc m`。
4. **`append-len`**。不需要重新归纳，直接对 `xs ++ᵥ ys` 用 `vlen_eq`，因为结果类型已经给出索引 `m +ᵥ n`。
5. **`vfilter`**。这里展示带 motive 的 `elim`：`elim v as (λ k w. (k : ℕ) × Vec A k)` 把索引 `k` 绑进 motive，避免 `IndexEquationNotSolved`。`cons` 分支对 `p x : Bool` 再 `elim`，分别构造长度加一或保持的 Σ 对。

`antt type` 实测：

```text
{A : Type 0} → {m : ℕ} → {n : ℕ} → Vec A m → Vec A n → Vec A (m +ᵥ n)
{A : Type 0} → {n : ℕ} → (A → Bool) → Vec A n → (x : ℕ) × Vec A x
```

## 第 4 步：`Paths` — 路径、替换与函数外延

`src/Paths.antt`：

```antt
from std.Nat use suc, ℕ
from std.Path use ap, fun_ext, refl, subst, subst_refl, sym, ◌∙◌, ◌≡◌

id-ap : {A : Type 0} {x y : A} (p : x ≡ y) → ap (λ z. z) p ≡ p
id-ap p = refl

pub ap-comp : {A B C : Type 0} {x y : A} (f : B → C) (g : A → B) (p : x ≡ y)
    → ap (λ z. f (g z)) p ≡ ap f (ap g p)
ap-comp f g p = refl

pub my-subst-refl : {A : Type 0} (P : A → Type 0) {x : A} (px : P x) → subst P refl px ≡ px
my-subst-refl P px = subst_refl P px

pub path-apply : {A B : Type 0} (f : A → B) {x y : A} → x ≡ y → f x ≡ f y
path-apply f p = ap f p

pub pointwise-eq : {A B : Type 0} (f g : A → B) → ((x : A) → f x ≡ g x) → f ≡ g
pointwise-eq f g h = fun_ext h

pub nat-succ-path : (n : ℕ) → suc n ≡ suc n
nat-succ-path n = refl

pub sym-concat : {A : Type 0} {x y z : A} (p : x ≡ y) (q : y ≡ z) → x ≡ z
sym-concat p q = p ∙ q

pub sym-path : {A : Type 0} {x y : A} → x ≡ y → y ≡ x
sym-path p = sym p
```

读法：

- `id-ap` 和 `ap-comp` 都是 `refl`，因为 `ap` 是路径函数，`ap id p` 与 `ap (f ∘ g) p` 在定义上计算到对应形式。它们说明“有些路径等式由计算直接成立”。
- `my-subst-refl` 不能直接写 `refl`：`subst P refl px` 会变成 `coe 0 1 (i. P x) px`，并不定义等于 `px`。标准库的 `subst_refl` 给出了这条路径，这里直接复用。
- `path-apply` 是 `ap` 的别名式包装；`pointwise-eq` 是 `fun_ext` 的包装；`sym-path` 是 `sym` 的包装。它们让 API 更接近日常用语。
- `sym-concat` 用 `∙` 组合路径。注意名字虽然叫 `sym-concat`，它实际是普通路径组合，不是 `sym` 的分配律；命名时避免误导，真实项目里应改成 `concat-path`。

`antt nf` 对 `map-circle-base` 的实测输出是 `λ A a p. λ x. a`，说明 face 计算已经把 `map-circle ... base` 归约到 `a`。

## 第 5 步：`Circle` — 一个最小的 HIT

`src/Circle.antt`：

```antt
from std.Path use refl, sym, ◌∙◌, ◌≡◌

pub data S¹ : Type 0 where
  base : S¹
  loop : (i : 𝕀) → S¹ [ i = 0 ↦ base | i = 1 ↦ base ]

pub twice-loop : base ≡ base
twice-loop = loop ∙ loop

pub flip : S¹ → S¹
flip base = base
flip (loop i) = sym loop i

pub flip-base : flip base ≡ base
unfolding flip
flip-base = refl

pub map-circle : (A : Type 0) (a : A) (p : a ≡ a) → S¹ → A
map-circle A a p base = a
map-circle A a p (loop i) = p i

pub map-circle-base : (A : Type 0) (a : A) (p : a ≡ a) → map-circle A a p base ≡ a
unfolding map-circle
map-circle-base A a p = refl

pub map-circle-loop : (A : Type 0) (a : A) (p : a ≡ a) (i : 𝕀) → map-circle A a p (loop i) ≡ p i
unfolding map-circle
map-circle-loop A a p i = refl
```

这是 AnTT 的 `S¹` 的简化版：

- `base : S¹` 是点构造子；
- `loop : (i : 𝕀) → S¹ [ i = 0 ↦ base | i = 1 ↦ base ]` 是路径构造子，边界表说 `i=0` 和 `i=1` 都回到 `base`；
- `twice-loop = loop ∙ loop` 是绕两圈的路径；
- `flip` 把 `base` 映到 `base`，把 `loop i` 映到 `sym loop i`；`flip-base` 由计算直接成立；
- `map-circle` 是 HIT 的消去规则：给一个类型 `A`、点 `a : A`、回路 `p : a ≡ a`，就能把 `S¹` 映到 `A`。在 `loop i` 上，结果就是 `p i`；边界计算自动满足。

`map-circle-base` 和 `map-circle-loop` 的 `refl` 展示了 HIT 的 β 规则：函数在构造子上的值按定义计算。如果 face 不匹配，例如把 `map-circle` 的 `loop` 子句写成 `p` 以外的路径，AnTT 会报边界类型不匹配。

## 第 6 步：`Tactics` — 六种常用 tactic

`src/Tactics.antt`：

```antt
from std.Nat use suc, zero, zero-add, ℕ, ◌+◌
from std.Path use ◌≡◌

pub simp-example : (n : ℕ) → zero + n ≡ n
simp-example n = simp zero-add

pub rw-example : (a b : ℕ) → a ≡ b → suc a ≡ suc b
rw-example a b p = rw p

pub cc-example : (f : ℕ → ℕ) (a b : ℕ) → a ≡ b → f a ≡ f b
cc-example f a b p = cc

pub assumption-example : (a b : ℕ) → a ≡ b → a ≡ b
assumption-example a b p = assumption p

pub search-example : (a b : ℕ) → a ≡ b → suc a ≡ suc b
search-example a b p = search

pub first-of-example : (a b : ℕ) → a ≡ b → suc a ≡ suc b
first-of-example a b p = first_of (search, cc)
```

区别：

| tactic | 作用 | 本例 |
|---|---|---|
| `simp zero-add` | 反复按给定等式重写，直到不能再用 | `zero + n` 变成 `n` |
| `rw p` | 按 `p` 重写一次，方向由 `p` 决定 | `a ≡ b` 变成 `suc a ≡ suc b` |
| `cc` | 同余闭包，处理等式和函数应用 | 从 `a ≡ b` 推出 `f a ≡ f b` |
| `assumption p` | 从当前假设/给定项中找目标 | 目标就是 `p` 的类型 |
| `search` | 反向应用假设和引理，带深度/次数限制 | 从 `a ≡ b` 推出 `suc a ≡ suc b` |
| `first_of (search, cc)` | 依次尝试，前一个失败再试下一个 | 先 `search`，失败再 `cc` |

`grind_qf` / `omega` 在本项目里没有启用，因为它们需要 `"native-extensions": ["nat"]` 和 `Prim.Native.Nat.Arith`。为了保持 `trust.clean = true` 和 `antt-core` 无需额外 native extension 参数，这里只用不依赖 native 扩展的 tactic。真实项目中如果启用 `nat`，`antt report` 会把 `native_extensions` 列出来，`antt-core` 也要相应传 `--allow-native-ext nat`。

## 第 7 步：`Opacity` — 抽象、展开与 section

`src/Opacity.antt`：

```antt
from std.Nat use suc, zero, ℕ, ◌*◌, ◌+◌
from std.Path use refl, ◌≡◌

unfoldable pub double : ℕ → ℕ
double n = n + n

pub double-zero : double zero ≡ zero
unfolding double
double-zero = refl

pub square : ℕ → ℕ
square n = n * n

pub square-one : square (suc zero) ≡ suc zero
unfolding square
square-one = refl

abbrev pub twice : ℕ → ℕ
twice n = n + n

pub twice-zero : twice zero ≡ zero
twice-zero = refl

mod _ {A : Type 0} where
  pub ident : A → A
  ident x = x

  pub ident-id : (x : A) → ident (ident x) ≡ x
  unfolding ident
  ident-id x = refl
```

读法：

- `unfoldable pub double`：其他模块可以写 `unfolding double` 来展开它。`double-zero` 在同一模块里展开，`refl` 成立。
- `pub square`：默认 opaque。同一模块可以展开，其他模块不行；`square-one` 用 `unfolding square` 证明。
- `abbrev pub twice`：自动展开，不需要 `unfolding`。`twice-zero` 直接 `refl`。`abbrev` 的代价是函数体变化会波及所有客户端，所以只给类型级函数或必须计算的定义用。
- `mod _ {A : Type 0} where` 是 section：`ident` 和 `ident-id` 共享参数 `A`。`ident-id` 里的 `unfolding ident` 让 `ident (ident x)` 计算成 `x`。

## 运行与验证

### 1. 冷缓存检查

```sh
export PATH="/data/rattle/antt/target/release:$PATH"
source "$HOME/.cargo/env"
cd /tmp/antt-final-3hikG3
mkdir -p cache-clean
ANTT_CACHE_DIR="$PWD/cache-clean" antt check src
```

本机输出：

```text
src/Circle.antt: 7 declaration(s) admitted, 0 rejected, 0 with holes
src/Core.antt: 12 declaration(s) admitted, 0 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
src/Opacity.antt: 8 declaration(s) admitted, 0 rejected, 0 with holes
src/Paths.antt: 8 declaration(s) admitted, 0 rejected, 0 with holes
src/Tactics.antt: 6 declaration(s) admitted, 0 rejected, 0 with holes
src/Vec.antt: 14 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `ledger`: 7 module(s), 55 declaration(s) admitted, 0 not, with 8 module(s) of its dependencies (8 elaborated)
antt-project.json: 1 library checked together: 7 module(s), 55 declaration(s) admitted, 0 not, in 0.36 s
```

### 2. 热缓存检查

同一条命令再跑一次：

```text
src/Circle.antt: 7 declaration(s) admitted (unchanged since it was last checked, and nothing that it uses has changed; its cached file was not opened, so its 19 kernel item(s) were not checked again)
...
antt-project.json: library `ledger`: 7 module(s) (7 unchanged, loaded from the cache (elaboration taken from it)), 55 declaration(s) admitted, 0 not, with 8 module(s) of its dependencies (8 loaded from the cache (elaboration taken from it)); 15 of the unchanged module(s) not opened: this run's kernel saw none of their 1437 item(s) (--no-cache checks everything)
antt-project.json: 1 library checked together: 7 module(s), 55 declaration(s) admitted, 0 not, in 0.02 s
```

热缓存没有重新 elaborate，也没有把 15 个模块的 1437 个内核项交给内核。`--no-cache` 会强制重新检查。

### 3. 格式化与工具

```sh
for f in src/*.antt; do antt fmt --check "$f"; done
```

全部 exit 0。`antt fmt` 会改写文件；本项目已格式化，所以 `--check` 通过。

`antt type`、`antt info`、`antt nf`、`antt print` 实测：

```text
$ antt type --no-cache src/Vec.antt ◌++ᵥ◌
{A : Type 0} → {m : ℕ} → {n : ℕ} → Vec A m → Vec A n → Vec A (m +ᵥ n)

$ antt type --no-cache src/Vec.antt vfilter
{A : Type 0} → {n : ℕ} → (A → Bool) → Vec A n → (x : ℕ) × Vec A x

$ antt info --no-cache src/Core.antt:15:5
src/Core.antt:15:5: definition `total-empty`
  type:        total-empty : total empty ≡ zero
  defined at:  src/Core.antt:15:5

$ antt nf --no-cache src/Circle.antt map-circle-base
λ A a p. λ x. a
```

`antt print --no-cache src/Core.antt ledger.Core.total` 显示 `total` 被降低成 `elim`，并包在 `sealed` 里：

```text
symbol "ledger.Core.@{total}" ≤ ⊤

"ledger.Core.total.@unfolding" : "ledger.Core.Ledger" → "std.Nat.ℕ"
"ledger.Core.total.@unfolding" = let "total.@elim" : "ledger.Core.Ledger" → "std.Nat.ℕ" = elim "ledger.Core.Ledger" {0} (λ x. "std.Nat.ℕ") "std.Nat.zero" (λ e rest hrest. "std.Nat.◌+◌" e.amount hrest) in λ x. "total.@elim" x

sealed "ledger.Core.total" : Sub ("ledger.Core.Ledger" → "std.Nat.ℕ") [Υ "ledger.Core.@{total}" ↦ "ledger.Core.total.@unfolding"]
```

### 4. `antt report` 与信任

```sh
ANTT_CACHE_DIR="$PWD/cache-clean" antt report --no-cache src
```

关键字段（本机实测）：

```json
{
  "verdict": "accepted",
  "sums": {
    "admitted": 55,
    "modules": 7,
    "modules_with_errors": 0,
    "not_admitted": 0
  },
  "trust": {
    "assumed": [],
    "clean": true,
    "native_extensions": [],
    "on_trust_by_module": []
  }
}
```

`trust.clean = true`、`assumed = []`、`native_extensions = []` 说明这次检查没有 axiom、没有 native extension、没有从缓存“按信任”接纳的声明。热缓存运行时，`trust` 会把 `elaboration_from_cache` / `on_trust` 列出来，这是缓存审计的入口。

### 5. `antt-core` 双内核复检

先确保缓存是用 `antt check src`（不带 `--no-cache`）生成的，然后运行：

```sh
antt-core --kernel both --show ledger.Core.total-empty "$PWD/cache-clean"
```

本机输出（节选）：

```text
kernel: new
"/tmp/antt-final-clean-ljqNHz": 15 modules checked; not checked: 0 files with statements alone, 0 second files with the same items; not read: 1 other file, the folder "/tmp/antt-final-clean-ljqNHz/records"
kernel: proved
"/tmp/antt-final-clean-ljqNHz": 15 modules checked; not checked: 0 files with statements alone, 0 second files with the same items; not read: 1 other file, the folder "/tmp/antt-final-clean-ljqNHz/records"
checked: 1437 items
native extensions enabled: none; items that took an answer from native code: 0

"ledger.Core.total-empty" : "std.Path.◌≡◌" {0} "std.Nat.ℕ" ("ledger.Core.total" "ledger.Core.empty") "std.Nat.zero"
-- it rests on 11 other items; items that took an answer from native code: 0; axioms: none
passed
```

注意 `antt-core` 没有读 `antt-project.json`，它直接从缓存目录读模块；所以必须给它完整的缓存目录或 `.core.antt` 文件，不能只给单个源文件。

## 失败实验：一个错误的等式

在一个临时项目里写：

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ◌≡◌

bad-eq : suc zero ≡ zero
bad-eq = refl
```

运行 `antt check --no-cache src`：

```text
src/Lib.antt:5:10: TypeMismatch: expected type `◌≡◌ {A = ℕ} 1 0`, but this has type `◌≡◌ {A = ℕ} 1 1` (in `bad-eq`)
src/Lib.antt:1:18: warning: `ℕ` is brought in here and nothing in this file uses it: take it off the `use` line
src/Lib.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
antt-project.json: library `badledger`: 1 module(s) (1 with errors), 0 declaration(s) admitted, 1 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 1 with errors, 0 declaration(s) admitted, 1 not, in 0.28 s
```

错误信息把目标和实际类型都算到了 `1` 和 `0`：`suc zero` 是 `1`，`zero` 是 `0`，`refl` 只能证明 `1 ≡ 1`。这展示了“计算到正规形后再比较”的工作方式。若目标是变量上的等式，`refl` 不会计算；需要用 `rw`、`simp`、归纳或 `omega` 等。

## 信任与缓存审计

把最终项目的审计结果列成表：

| 检查项 | 命令 | 结果 |
|---|---|---|
| 冷检查 | `antt check src` | 7 模块、55 声明 admitted，0 rejected |
| 热检查 | `antt check src` 再跑 | 7 模块 unchanged，0.02 s，1437 项未重开 |
| 报告 | `antt report --no-cache src` | `verdict = accepted`，`trust.clean = true` |
| 双内核 | `antt-core --kernel both --show ...` | 15 模块、1437 项、`passed` |
| 格式化 | `antt fmt --check` | 7 个文件全部 exit 0 |
| axiom / native | `antt report` | `assumed = []`、`native_extensions = []` |
| 失败路径 | 错误 `bad-eq` | exit 1，`TypeMismatch` |

这里有一个重要边界：`antt-core` 检查的是“已经写下来的核心项”，不是“源码是否被正确 elaborate”。所以完整审计要同时看：

1. `antt check` 的源码层结果；
2. `antt report` 的 trust 字段；
3. `antt-core --kernel both` 的核心项复检；
4. 必要时 `antt print` / `antt interface` 检查导出的接口。

## 延伸到 Rattle（guided）

这个 AnTT 库本身不依赖 Rattle，但它的结构可以直接映射到 Rattle 的验证项目：

| `ledger` 中的概念 | Rattle 对应物 | 说明 |
|---|---|---|
| `Core.Entry` / `Ledger` | `struct` / `enum` + `Model` | 源类型在契约里通过模型值表示 |
| `Vec` 的长度索引 | slice/vector 的模型 `List` | 契约里用 `length` 等数学函数 |
| `Paths` 的等式 | `ensures` / `prove!` / `rw` | 证明函数返回值满足等式 |
| `Circle` 的 HIT | 一般不会直接出现 | 主要用于数学库和立方类型论 |
| `Tactics` | Rattle proof 文件中的 tactic | `rw`、`grind_qf`、`default_tactic` 等 |
| `Opacity` | `specs/` 与 `proofs/` 的抽象边界 | 契约引用的定义需要审查 |
| `antt report` trust | Rattle verdict 的 axioms / native | 审计 axiom、foreign code、native extension |
| `antt-core` | Rattle `recheck.sh` | 用 AnTT 独立复检 claim |

如果你要把 `ledger` 的思想写成 Rattle 程序，可以从一个 `total` 的 `Ledger::total` 函数开始：在 `specs/` 里写 `total` 的 AnTT 定义，在 `proofs/` 里证明 `ensures { result ≡ specs.total ledger }`，再用 `antt` 检查生成的 proof 文件。Rattle 全量构建未在本机运行，所以这里只给映射，不给伪造的 Rattle 输出。

## 踩雷集锦

1. **用 `antt check --no-cache` 生成缓存后再跑 `antt-core`**：`--no-cache` 不写缓存，`antt-core` 会找不到 `.oantt`。先用普通 `antt check src` 写入缓存，再运行 `antt-core`。
2. **把 `antt-core` 指向源文件或 `antt-project.json`**：它只认缓存目录、`.iantt` / `.core.antt` 或完整模块名，不读项目配置；路径错了会表现为“模块缺失”，不是证明失败。
3. **索引 `Vec` 的加法顺序写反**：`nil ++ᵥ ys` 要在定义上等于 `ys`，所以 `+ᵥ` 必须对第一个参数递归。改成对第二个参数递归后，`vlen_eq` 和 `append-len` 会在索引方程处卡住。
4. **忘了 `unfolding`，却去改类型签名**：`Core.total` 默认 opaque；`refl` 看不到函数体时会给出 `TypeMismatch`。先读错误里的 expected/actual，再决定加 `unfolding` 还是换引理。
5. **把热缓存报告当作冷检查**：热缓存会列出 `elaboration_from_cache`，`trust.clean` 也可能变成 `false`。交付前同时保留冷检查、报告和 `antt-core` 复检三份证据。
6. **对目录运行 `antt fmt --check`**：当前 CLI 对目录会报错；逐个文件检查：`for f in src/*.antt; do antt fmt --check "$f"; done`。

## 进阶

- **把 `Opacity` 真正封闭起来**：给 `Core.total` 增加一个公开引理，只导出引理而不导出 `unfolding` 权限；让 `Vec` 层通过引理证明，减少对 `Core` 内部定义的展开依赖。
- **做一次跨模块重构**：把 `Vec` 的长度证明拆到新模块，观察 `antt check src` 的增量缓存和 `antt report` 的依赖变化；再用 `antt interface` 对比导出接口是否稳定。
- **从空缓存复检**：在全新的 `ANTT_CACHE_DIR` 里重跑 `antt check src` 和 `antt-core --kernel both`，确认结论不依赖旧缓存。
- **接入 Rattle**：把 `Ledger.total` 改写成 Rattle 的 `total` 函数与 `ensures` 契约，用 `proofs/` 中的手写证明对应 `Core.total-empty`，并记录哪些概念（如 HIT）在系统代码中不直接出现。

## 动手练习

1. **扩展 `Core`**：给 `Ledger` 加一个 `remove` 或 `map-entry` 构造子，证明 `total` 的新等式。注意可能需要 `unfolding` 和 `ap`。
2. **扩展 `Vec`**：实现 `vappend-assoc` 或 `vmap-append`。先写出类型，观察索引中的 `+ᵥ` 是否按定义计算；如果卡住，判断是索引顺序问题还是需要引理。
3. **加一个路径引理**：证明 `sym (p ∙ q) ≡ sym q ∙ sym p`。如果直接 `refl` 不行，尝试 `simp`、`rw` 或从 `std.Path` 找现成引理。
4. **加一个 HIT 消去**：给 `S¹` 定义一个 `to-bool` 映射，要求 `loop` 的像是一条 `true ≡ true` 的路径。观察 face 检查如何要求边界。
5. **tactic 对比**：把 `Tactics` 的 `search-example` 改成只用 `rw`，比较代码长度和可读性；再尝试用 `first_of (cc, search)`。
6. **缓存实验**：修改 `Core.antt` 中 `total` 的函数体但保持签名不变，重新 `antt check`，观察哪些模块重新 elaborate、哪些从缓存加载。再用 `antt report` 看 `reused` / `trust` 字段。
7. **`antt-core` 实验**：用 `antt print --standalone` 导出一个自包含 `.core.antt`，再对它运行 `antt-core --kernel both --show`。比较它检查的项数与缓存目录模式的差异。

验收标准：你能在不看笔记的情况下新建一个两模块项目，包含一个 record、一个索引 data、一个路径证明和一个 tactic 证明，并让 `antt check`、`antt fmt --check`、`antt-core --kernel both` 全部通过。

## 本章重点整理

- `antt-project.json` 是项目入口；`src/Lib.antt` 用 `pub mod` 建立模块树，子模块用 `from` 显式导入。
- record 适合命名字段和更新；data 适合递归结构和模式匹配；索引 data 的索引表达式必须按定义相等计算。
- `Vec` 例子展示了自定义左递归加法、`vlen_eq` 归纳、`append-len` 复用和 `vfilter` 的 motive `elim`。
- 路径证明要区分“定义上计算成立”（`refl`）和“需要引理/替换”（`subst_refl`、`ap`、`fun_ext`、`∙`、`sym`）。
- HIT 的路径构造子带边界表；函数在构造子上的子句必须满足 face 计算。
- `simp`、`rw`、`cc`、`assumption`、`search`、`first_of` 各有适用范围；启用 native extension 会改变信任报告。
- `unfoldable`、默认 opaque、`abbrev` 和 section 控制展开权限与参数共享。
- 冷/热缓存、`antt report` 的 `trust`、`antt-core --kernel both` 是三个不同层次的验证证据。

## 自我检核

- [ ] 我能解释 `Lib.antt` 的模块树和每个子模块的导入图。
- [ ] 我能写出一个 record 更新证明，并说明为什么需要 `unfolding`。
- [ ] 我能解释 `Vec` 的 `nil ++ᵥ ys` 为什么必须用左递归的 `+ᵥ`。
- [ ] 我能写出带 motive 的 `elim`，并说明它如何解决 `IndexEquationNotSolved`。
- [ ] 我能区分 `refl`、`ap`、`subst_refl`、`fun_ext`、`sym`、`∙` 的用途。
- [ ] 我能解释 HIT 的 `loop` 边界表和 `map-circle` 的 face 计算。
- [ ] 我能说出 `simp`、`rw`、`cc`、`assumption`、`search`、`first_of` 的区别。
- [ ] 我能解释 `unfoldable`、默认 opaque、`abbrev` 的展开权限差异。
- [ ] 我能读懂 `antt report` 的 `verdict`、`sums`、`trust` 字段。
- [ ] 我能用 `antt-core --kernel both` 复检一个已检查的缓存，并解释它为什么不读项目文件。

## 延伸阅读

- **[AnTT primer](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 语言、hole、goal、tactic、路径和常见陷阱的主参考。写本项目时遇到语法或 tactic 问题，先按节查这里。
- **[AnTT overview](https://github.com/anthropics/rattle/blob/main/antt/docs/overview.md)** — 了解 AnTT 的设计目标、模块布局、内核与 TCB，把本项目的工具输出放回整体架构。
- **[Core checker](https://github.com/anthropics/rattle/blob/main/antt/docs/core-checker.md)** — `antt-core` 的输入、`--kernel`、`--show`、`--hashes`、native extension 与 axiom 规则。做双内核复检时按这篇查。
- **[Surface syntax](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — record、data、section、opacity、operator fixity 的完整语法。需要精确写法时查它，而不是猜。
- **[Rattle guide](https://github.com/anthropics/rattle/blob/main/rattle/docs/GUIDE.md)** — 把本项目映射到 Rattle 契约与证明时读。重点看 “Contracts”“Proofs”“Invariants and models”。

课程地图：[返回 AnTT 课程 README](./README.md)

上一章：[Ch 31 — 大案例阅读](./31-large-case-studies.md)
