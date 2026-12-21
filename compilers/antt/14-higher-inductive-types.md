# Ch 14 — 高阶归纳类型与商

> **目标**：理解高阶归纳类型（HIT）的点构造子、路径构造子和高维构造子，掌握 `S¹`、`Bag`、`Ring`、集合商 `Quot` 与集合截断 `∥◌∥₂` 的消去规则，能解释路径构造子子句为什么必须满足端点边界，并能读懂 HIT 签名错误。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM、GCC 15.2.0；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`（`rustc 1.99.0-nightly (d453bdd8f 2026-08-14)`）。本章示例在 `/tmp/antt-agent-c` 的 `agent_c` 项目中运行，`std` 挂载到 `/data/rattle/antt/lib`。不同 commit 的错误文案和声明计数可能变化。

## 为什么需要这个？

普通归纳类型（Ch 6 的 `data`）只有点构造子：`ℕ` 由 `zero` 和 `suc` 生成，`List A` 由 `[]` 和 `∷` 生成。它们的相等性来自路径类型，类型本身不规定哪些点应该相等。

有些类型必须在定义里规定路径。圆 `S¹` 有一个点 `base` 和一条从 `base` 回到 `base` 的路径 `loop`；只定义 `base` 得到单点类型，`loop` 才能带来非平凡环路。集合商 `A / R` 要把关系 `R a b` 变成路径 `mk a ≡ mk b`，集合截断 `∥ A ∥₂` 要把高阶路径压平，`Bag` 的 `swap` 和 `Ring` 的 `round` 也属于这类需求。

这类类型叫高阶归纳类型（Higher Inductive Type, HIT）：除点构造子外，还有生成一维路径的路径构造子，以及生成方形、立方体或高维路径的高维构造子。普通 MLTT 通常把 HIT 作为公理或额外机制加入；AnTT 采用 Cavallo–Harper 的 HIT schema，路径构造子直接带维度参数和边界，消去器的计算规则由内核生成。

该 schema 对构造子有四条限制：构造子由外部字段、递归字段 `X ē` 或 `(y : A) → X ē`、维度参数组成；边界项只能来自闭合边界语法（递归字段变量、早先构造子对字段和维度的应用、`hcom`/`coe`、λ 等）；路径构造子的每个面必须是单个等式 `i = 0`、`i = 1` 或 `i = j`，不能写 `∨`/`∧`；被定义的类型只能严格正地出现，不能出现在箭头左边，也不能作为路径类型的递归字段。

这些限制解释了为什么 `std.SetTrunc` 和 `std.Quot` 不直接写 `trunc : (x y : Q) (p q : x ≡ y) → p ≡ q`，而是用 `hub`/`spoke` 过圆 `S¹` 编码集合性，也解释了 `Bag` 为什么不是严格的有限多重集。

## 先建立直觉

```
点构造子        base : S¹            empty : Bag           mk : A → Quot R
                 here : Ring          put : ℕ → Bag → Bag

路径构造子      loop : base ≡ base   swap : put x (put y xs) ≡ put y (put x xs)
                 round : here ≡ here  eq : R a b → mk a ≡ mk b

高维构造子      hub : (S¹ → Q) → Q
                 spoke : (s : S¹) (f : S¹ → Q) → hub f ≡ f s
                 square : (i j : 𝕀) → T [ ... ]
```

点构造子生成点，路径构造子生成点之间的路径，高维构造子生成路径之间的路径。路径构造子不是普通函数：消去器处理它时必须给出“路径上的值”，且端点要与点构造子的结果一致。以 `Bag` 的 `swap` 为例，`sum : Bag → ℕ` 在 `swap` 子句里要返回一条从 `x + (y + sum xs)` 到 `y + (x + sum xs)` 的路径：

```
i = 0:  put x (put y xs)  ──sum──▶  x + (y + sum xs)
             │ swap i                       │ add_left_comm x y (sum xs) i
i = 1:  put y (put x xs)  ──sum──▶  y + (x + sum xs)
```

`add_left_comm x y (sum xs)` 正好有上述类型，所以 `sum (swap x y xs i) = add_left_comm x y (sum xs) i` 在两端与点子句一致；若写成 `zero`，`i = 0` 面会要求 `0 ≡ x + (y + sum xs)`，内核报 `BoundaryMismatch`。

集合商 `Quot R` 比 `Bag` 多两个构造子：`mk` 和 `eq` 处理关系，`hub`/`spoke` 处理集合性：

```
mk    : A → Quot R                 把 A 的点放进商
eq    : R a b → mk a ≡ mk b        把关系变成路径
hub   : (S¹ → Quot R) → Quot R     把圆环压平
spoke : (s : S¹) (f : S¹ → Quot R) → hub f ≡ f s
```

`std.SetTrunc` 的 `∥◌∥₂` 只有 `∣◌∣₂`、`hub`、`spoke`，没有 `eq`：它只做截断，不加入关系。

## 例 1：`Ring`、`Bag`、`S¹` 与 `Quot`

下面这个文件把本章的主要例子放在一起：局部 HIT `Ring`、带 `swap` 路径构造子的 `Bag`、圆 `S¹` 的消去器和 `winding`，以及 `Quot` 的集合商和 `Quot.lift`。

```antt
from std.Circle use S¹, base, loop
from std.Circle.LoopSpace use winding
from std.Int use pos
from std.Nat use ℕ, zero, suc, add_left_comm, ℕ_set, ◌+◌
from std.Path use Path, refl, sym, ◌∙◌, ◌≡◌
from std.Quot use Quot, Quot-set, mk, sound, lift
use std.Quot

data Ring : Type 0 where
  here : Ring
  round : (i : 𝕀) → Ring [ i = 0 ↦ here | i = 1 ↦ here ]

back : Ring → Ring
back here = here
back (round i) = sym round i

twice_round : here ≡ here
twice_round = round ∙ round

data Bag : Type 0 where
  empty : Bag
  put : ℕ → Bag → Bag
  swap : (x y : ℕ) (xs : Bag) (i : 𝕀)
      → Bag [ i = 0 ↦ put x (put y xs) | i = 1 ↦ put y (put x xs) ]

sum : Bag → ℕ
sum empty = zero
sum (put x xs) = x + sum xs
sum (swap x y xs i) = add_left_comm x y (sum xs) i

sum_empty : sum empty ≡ zero
unfolding sum
sum_empty = refl

sum_put : (x : ℕ) (xs : Bag) → sum (put x xs) ≡ x + sum xs
unfolding sum
sum_put x xs = refl

sum_swap : (x y : ℕ) (xs : Bag) (i : 𝕀)
    → sum (swap x y xs i) ≡ add_left_comm x y (sum xs) i
unfolding sum
sum_swap x y xs i = refl

rec_S¹ {ℓ} : {B : Type ℓ} (b : B) (l : b ≡ b) → S¹ → B
rec_S¹ b l = elim [ base ↦ b | loop i ↦ l i ]

two_loops_wind_twice : winding (loop ∙ loop) ≡ pos 2
two_loops_wind_twice = refl

data Color : Type 0 where
  red green blue : Color

R : Color → Color → Type 0
R red green = Unit
R green red = Unit
R _ _ = ⊥

f : Color → ℕ
f red = zero
f green = zero
f blue = suc zero

coh : (a b : Color) → R a b → f a ≡ f b
unfolding R f
coh red green _ = refl
coh green red _ = refl
coh red red r = elim r [ ]
coh green green r = elim r [ ]
coh blue blue r = elim r [ ]
coh red blue r = elim r [ ]
coh blue red r = elim r [ ]
coh green blue r = elim r [ ]
coh blue green r = elim r [ ]

quot_is_set : IsSet (Quot R)
quot_is_set = Quot-set

red_is_green : Path (Quot R) (mk red) (mk green)
unfolding R
red_is_green = Quot.sound tt

count : Quot R → ℕ
count = Quot.lift ℕ_set f coh

count_red : count (mk red) ≡ zero
unfolding count f
count_red = refl
```

检查整个文件：

```sh
antt check --no-cache src/Ch14_Hit.antt
```

本机输出：

```
src/Ch14_Hit.antt: 18 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

查看几条关键类型：

```sh
antt type --no-cache src/Ch14_Hit.antt sum_swap
antt type --no-cache src/Ch14_Hit.antt two_loops_wind_twice
antt type --no-cache src/Ch14_Hit.antt red_is_green
```

```
(x : ℕ) → (y : ℕ) → (xs : Bag) → (i : 𝕀) → sum (swap x y xs i) ≡ add_left_comm x y (sum xs) i
winding (◌∙◌ {A = S¹} {a = base} {b = base} {c = base} (λ i. loop i) (λ i. loop i)) ≡ pos (suc (suc zero))
Path (Quot R) (mk red) (mk green)
```

逐段解释：

- `Ring` 只有点 `here` 和路径 `round`；`round` 在 `i = 0` 和 `i = 1` 都回到 `here`。`back` 把 `round i` 送到 `sym round i`，`twice_round = round ∙ round` 是绕两圈。
- `Bag` 的 `swap x y xs` 连接 `put x (put y xs)` 与 `put y (put x xs)`；`sum` 的 `swap` 子句返回 `add_left_comm x y (sum xs) i`，在两端分别计算到点子句。`sum_swap` 展开 `sum` 后是 `refl`。
- `rec_S¹ b l` 把 `base` 送到 `b`、把 `loop i` 送到 `l i`；因为 `l : b ≡ b`，端点与 `base` 子句一致。`two_loops_wind_twice = refl` 说明 `winding` 在 `loop ∙ loop` 上计算为 `pos 2`，依赖 `std.Circle.LoopSpace` 的 `Helix`、`encode` 和 Ch 13 的 Kan 操作。
- `Color` 与 `R` 中 `red` 和 `green` 相关，其余非自反组合为空；`coh` 用 `elim r [ ]` 从 `⊥` 消去。`Quot-set` 证明 `Quot R` 是集合，`Quot.sound tt` 给出 `mk red ≡ mk green`（需 `unfolding R`）。`count = Quot.lift ℕ_set f coh` 要求目标为集合，`count_red` 展开 `count` 和 `f` 后计算为 `zero`。

## 例 2：用 `Quot.ind` 消去到命题族

`Quot.lift` 消去到集合；如果目标是以商为索引的命题族，就用 `Quot.ind`。下面这个文件用 `Quot.ind` 证明每个商元素都等于 `mk red` 或 `mk blue`（以命题截断的形式），并展示 `Quot.exists_rep`。

```antt
from std.Logic use ◌⊎◌, inl, inr, ∥∥₁_prop
from std.Path use refl, sym, ◌≡◌
from std.Quot use Quot, mk, sound, ind
use std.Quot

data Color : Type 0 where
  red green blue : Color

R : Color → Color → Type 0
R red green = Unit
R green red = Unit
R _ _ = ⊥

quot_has_rep : (q : Quot R) → ∥ ((a : Color) × (mk a ≡ q)) ∥₁
quot_has_rep = Quot.exists_rep

go : (a : Color) → ∥ (◌≡◌ {A = Quot R} (mk a) (mk red)) ⊎ (◌≡◌ {A = Quot R} (mk a) (mk blue)) ∥₁
unfolding R
go red = ∣ inl refl ∣₁
go green = ∣ inl (sym (Quot.sound tt)) ∣₁
go blue = ∣ inr refl ∣₁

red_or_blue : (q : Quot R) → ∥ (q ≡ mk red) ⊎ (q ≡ mk blue) ∥₁
red_or_blue = Quot.ind (λ q. ∥∥₁_prop) go
```

检查：

```sh
antt check --no-cache src/Ch14_QuotExtra.antt
```

```
src/Ch14_QuotExtra.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

查看类型：

```sh
antt type --no-cache src/Ch14_QuotExtra.antt quot_has_rep
antt type --no-cache src/Ch14_QuotExtra.antt red_or_blue
```

```
(q : Quot R) → ∥ ((x : Color) × mk x ≡ q) ∥₁
(q : Quot R) → ∥ q ≡ mk red ⊎ q ≡ mk blue ∥₁
```

`Quot.ind` 的签名是“命题族 `β` → 每个纤维的命题性 → `mk` 分支 → 商元素 → `β q`”。这里 `β q = ∥ q ≡ mk red ⊎ q ≡ mk blue ∥₁` 本身是命题截断，所以 `βP = λ q. ∥∥₁_prop` 直接给出命题性。`go` 对三个颜色给出见证，`green` 分支用 `sym (Quot.sound tt)` 反转路径；`eq`、`hub`、`spoke` 分支由 `is_prop→PathP` 填充。

`∥◌∥₁` 和 `∣◌∣₁` 是 prelude 内置的，`⊎`、`inl`、`inr` 才需要从 `std.Logic` 导入。`Quot.exists_rep` 说明每个商元素“存在某个代表”，但具体代表被命题截断隐藏。

## 例 3：路径构造子子句必须满足边界

`sum` 的 `swap` 子句是本章最重要的边界例子。把右边改成 `zero`，会发生什么？

```antt
from std.Nat use ℕ, zero, ◌+◌

data Bag : Type 0 where
  empty : Bag
  put : ℕ → Bag → Bag
  swap : (x y : ℕ) (xs : Bag) (i : 𝕀)
      → Bag [ i = 0 ↦ put x (put y xs) | i = 1 ↦ put y (put x xs) ]

bad_sum : Bag → ℕ
bad_sum empty = zero
bad_sum (put x xs) = x + bad_sum xs
bad_sum (swap x y xs i) = zero
```

运行：

```sh
antt check --no-cache src/Ch14_BoundaryBad.antt
```

本机输出：

```
src/Ch14_BoundaryBad.antt:12:27: BoundaryMismatch: in `bad_sum`: make the case `bad_sum (swap x y xs i)` compute to the wanted value on the face `i = 0`, or change the end point's clause; match a later argument alike in the two clauses
  computed as far as they go, the two values are `0` (found) and `x + (y + bad_sum xs)` (required)
  on the face `i = 0` the case `bad_sum (swap x y xs i)` gives `0`, where `x + (y + bad_sum xs)` is wanted (at type `ℕ`): a clause for the path constructor `swap` must agree there with the clauses for its end points
  `y + bad_sum xs` computes no further: `◌+◌` matches on `bad_sum xs`
src/Ch14_BoundaryBad.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

在 `i = 0` 面，`swap x y xs 0` 的边界是 `put x (put y xs)`，`bad_sum` 对它计算为 `x + (y + bad_sum xs)`，而 `swap` 子句给出 `zero`；内核在 `i = 0` 假设下比较两边，报 `BoundaryMismatch`。

正确写法是用 `add_left_comm x y (sum xs) : x + (y + sum xs) ≡ y + (x + sum xs)` 作为 `swap` 子句的路径，它在 `i = 0` 和 `i = 1` 都与点构造子子句一致。`sum_swap` 的 `refl` 来自 `sum` 在 `swap` 上直接计算到 `add_left_comm ... i`。

## 例 4：HIT 签名的两条硬限制

### 4.1 严格正性

```antt
data Bad : Type 0 where
  wrap : (Bad → Bad) → Bad
```

```sh
antt check --no-cache src/Ch14_SignatureBad.antt
```

```
src/Ch14_SignatureBad.antt:2:11: NotStrictlyPositive: a sort being declared may occur only as the target of a field, not to the left of an arrow inside one (strict positivity) (in `Bad`)
src/Ch14_SignatureBad.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

`Bad` 出现在 `(Bad → Bad)` 的箭头左边。递归出现如果位于函数定义域，就不能保证构造子是严格正的；在类型论里这会导致逻辑不一致（例如可以编码不动点）。AnTT 要求被声明的类型只出现在字段的目标位置，或者作为 `(y : A) → X ē` 的返回类型，其中 `A` 不能提到 `X`。

### 4.2 路径构造子的面必须是单个等式

```antt
data Bad : Type 0 where
  pt : Bad
  loop : (i : 𝕀) → Bad [ i = 0 ∨ i = 1 ↦ pt ]
```

```sh
antt check --no-cache src/Ch14_bad.antt
```

```
src/Ch14_bad.antt:1:6: InvalidSignature: in `Bad`: constructor `agent_c.Ch14_bad.loop`: a boundary face must be ONE equation between its own dimensions and `0`/`1`
  no conjunction, disjunction or other variable (antt's docs/kernel/signatures.md R4; Cavallo–Harper Def. 3.1)
src/Ch14_bad.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

路径构造子的每个面必须是单个等式，例如 `i = 0`、`i = 1` 或 `i = j`。不能把两个面合并成 `i = 0 ∨ i = 1`，也不能写 `i = 0 ∧ j = 1`。这是 Cavallo–Harper schema 的一部分：边界的每个面是单个维度等式，多个面用 `|` 分开。对于没有边界的高维构造子，写 `[ ]`，例如 `square : (i j : 𝕀) → T [ ]`。

## 底层机制：HIT 的内核表示与消去器

### 构造子的形状

AnTT 的 HIT 构造子在内核里由外部字段 `x̄ : Φ`（环境类型，不递归提到 `X`）、递归字段 `r : X ē` 或 `(y : A) → X ē`、最后的维度参数 `ī : 𝕀`、目标索引 `ē` 以及边界 `[ φₕ ↦ mₕ ]` 组成；每个面 `φₕ` 是单个等式 `i = 0`、`i = 1` 或 `i = j`。

点构造子没有维度参数，目标是 `X ē`；路径构造子有一个或多个维度参数，目标是带边界的扩展类型；高维构造子有多个维度参数，边界是方形或立方体的面。边界项只能来自递归字段变量、早先构造子对字段和维度的应用、`hcom`/`coe`、λ 及对字段的应用。该限制保证边界不依赖用户定义在 `X` 上的函数，因此 `coe` 和消去器可以通用生成，也排除了在边界里递归调用用户函数或超出 schema 的 HIT。

### 消去器：动机、方法和边界

HIT 消去器 `elim` 接受动机 `P : X → Type κ` 和每个构造子的方法：点构造子给出 `P (c x̄)` 的值；路径构造子给出依赖路径 `(ī : 𝕀) → P (c x̄ ī) [ 面 ↦ 端点方法 ]`；高维构造子给出更高维扩展类型，边界由早先构造子的方法决定。内核在每个面 `φₕ` 上检查路径子句与端点方法一致，`bad_sum` 在 `i = 0` 面失败。

非依赖递归可直接写子句：例 1 的 `sum` 用 `empty`、`put`、`swap` 三个子句对应 `elim` 的三个方法，完整定义已在 `Ch14_Hit.antt` 实测。这等价于用 `elim` 写出动机 `λ _. ℕ` 和三个方法。`sum_swap` 的 `refl` 来自消去器 β 规则：`sum (swap ... i)` 直接计算为 `swap` 方法在 `i` 处的值；因为 `sum` 是默认 opaque 的普通定义，要写 `unfolding sum`。

`Quot.ind` 是依赖消去到命题族的例子，`eq` 分支类型为 `PathP (λ i. β (eq a b p i)) (h a) (h b)`；因为 `β q` 是命题，`is_prop→PathP` 直接填充它。`Quot.lift` 消去到集合时，`hub`/`spoke` 分支分别用 `rec_hub` 和 `rec_spoke`，后者依赖目标的 `IsSet` 填方形；`Quot.rec` 消去到集合族时用 `set_hub`/`set_spoke`，要求每个纤维是集合。

### 为什么集合截断用 `hub`/`spoke`

若直接写 `trunc : (x y : ∥A∥₂) (p q : x ≡ y) → p ≡ q`，`trunc` 的递归字段是 `x ≡ y`，而 `x`、`y` 的类型是正在定义的 `∥A∥₂`。Cavallo–Harper schema 的递归字段只能是 `X ē` 或 `(y : A) → X ē`，其中 `A` 不能提到 `X`，所以 `Path X x y` 不能作为递归字段，直接写 `trunc` 会被拒绝为 `NotStrictlyPositive`。

`hub`/`spoke` 把集合性编码成对圆 `S¹` 的消去：

```
hub   : (S¹ → Q) → Q
spoke : (s : S¹) (f : S¹ → Q) → hub f ≡ f s
```

`S¹` 是外部类型，`f : S¹ → Q` 是允许的无穷递归字段，`f s` 是递归变量对环境的应用，都在 schema 内。`hub_spoke→set` 证明任何带有 `hub`/`spoke` 的类型 `Q` 都是集合；`Quot-set` 和 `∥∥₂_set` 是它的实例。

### HIT 上的 Kan 操作

带参数的 HIT 中，`coe r s (z. X (ps z)) (c ...)` 需要把构造子的字段沿 `ps` coercion 到 `s`，并对带边界的构造子做 correction：构造新构造子，再用反向 `hcom` 把原始边界沿 `coe` 接回来，使 `coe` 与边界相容。内核内部会出现 `fhcom`、`fcoe`、`tcoe`；源语言一般仍写 `coe`/`hcom`。

`Quot` 的 `hub`/`spoke` 让 `Quot-set` 在内核里计算，`S¹` 的 `loop` 让 `winding` 在封闭环路上计算为整数。Ch 13 的 Kan 规则直接支撑 HIT 消去器：路径构造子的方法边界、`hub`/`spoke` 的方形填充和 `coe` 的 correction 都依赖 `hcom` 与 `coe`。

## 对比与取舍

| 类型 / 构造 | 构造子 | 是否规定路径 | 是否集合 | 消去目标 | 本章例子 |
| --- | --- | --- | --- | --- | --- |
| 普通 `data` | 点构造子 | 否 | 不一定 | 任意动机 | `Color` |
| `S¹` | `base`、`loop` | 是，`loop` | 否 | 任意动机（路径方法） | `rec_S¹`、`winding` |
| `Ring` | `here`、`round` | 是，`round` | 否 | 任意动机 | `back`、`twice_round` |
| `Bag` | `empty`、`put`、`swap` | 是，`swap` | 否（未截断） | 任意动机 | `sum`、`sum_swap` |
| `Quot R` | `mk`、`eq`、`hub`、`spoke` | 是，`eq` | 是 | 集合（`lift`）或命题族（`ind`） | `count`、`red_or_blue` |
| `∥ A ∥₂` | `∣◌∣₂`、`hub`、`spoke` | 是，`hub`/`spoke` | 是 | 集合或命题族 | Ch 11 的 `count` |

取舍的核心是类型要记住多少结构：

- `Bag` 只加入 `swap`，没有集合截断，因此仍是 HIT；要得到集合层面的有限多重集，用 `Quot` 按交换关系商掉，或用 `∥ Bag ∥₂` 截断（会丢失交换路径的具体内容）。
- `Quot R` 同时加入关系路径和 `hub`/`spoke`，是集合商；`Quot.lift` 消去到集合，`Quot.ind` 消去到命题族，`Quot.rec` 消去到集合族。`∥ A ∥₂` 只做截断，不加入关系。
- `S¹` 不是集合，`loop` 是非平凡环路，`winding` 把它送到 `1`；`ΩS¹` 是集合，`ΩS¹≃ℤ` 说明 `winding : ΩS¹ → ℤ` 是等价的一部分（见 Ch 15）。

## 踩雷集锦

1. **错误直觉**：路径构造子的子句可以返回任意值，只要类型能对上。
   **正确认识**：路径子句必须返回一条路径，并在每个面上与点构造子的子句一致。`bad_sum` 在 `swap` 的 `i = 0` 面返回 `zero`，与 `x + (y + bad_sum xs)` 不一致，报 `BoundaryMismatch`。

2. **错误直觉**：路径构造子的边界可以写 `i = 0 ∨ i = 1`、`i = 0 ∧ j = 1`，递归字段可以写 `(Bad → Bad) → Bad`。
   **正确认识**：每个面必须是单个等式 `i = 0`、`i = 1` 或 `i = j`，多个面用 `|` 分开，空边界写 `[ ]`，否则 `Ch14_bad` 报 `InvalidSignature`；被定义类型出现在箭头左边违反严格正性，`Ch14_SignatureBad` 报 `NotStrictlyPositive`。

3. **错误直觉**：`Bag` 就是有限多重集，因为已经有 `swap` 了。
   **正确认识**：`Bag` 没有集合截断，仍是 HIT；它只保证交换两个元素产生路径，不保证所有路径都相同。集合层面的有限多重集要用 `Quot` 或 `∥ Bag ∥₂`。

4. **错误直觉**：`Quot.lift` 可以消去到任意类型，`S¹` 是集合。
   **正确认识**：`Quot.lift` 要求目标有 `IsSet`，因为它要填 `hub`/`spoke`；命题族用 `Quot.ind`，集合族用 `Quot.rec`。`S¹` 不是集合，`loop ∙ loop` 的 winding 是 `pos 2`；为集合的是 `ΩS¹`。

## 进阶：再往深一层

### `Quot` 的完整接口

`std.Quot` 把 Lean 的 `Quot` 实现成集合商：`Quot r` 由 `mk`、`eq`、`hub`、`spoke` 定义；`Quot.sound : r a b → mk a ≡ mk b` 包装 `eq`；`Quot-set : IsSet (Quot r)` 由 `hub_spoke→set` 证明；`Quot.lift` 要求 `IsSet B`；`Quot.ind` 消去到命题族，要求 `(q : Quot r) → IsProp (β q)`；`Quot.rec` 消去到集合族，要求 `(q : Quot r) → IsSet (motive q)`；`Quot.exists_rep` 给出 `(q : Quot r) → ∥ ((a : A) × (mk a ≡ q)) ∥₁`；`Quot.lift_prop` 用 `HProp-set` 和 `HProp-ext_iff` 把谓词下降到商。

Lean 里所有类型都是集合，所以 `Quot.lift` 可以直接消去；AnTT 保留高阶路径，必须显式要求 `IsSet` 或 `IsProp`。没有 `IsSet`，`hub`/`spoke` 分支无法填方形。

### `∥◌∥₂` 与 `Quot` 的区别

`std.SetTrunc` 的 `∥ A ∥₂` 只有 `∣◌∣₂`、`hub`、`spoke`，没有 `eq`，所以不会把任意关系变成路径。`Quot R` 用 `mk`/`eq` 保留关系生成的路径，再用 `hub`/`spoke` 把结果压成集合；二者共享 `hub_spoke→set`，但 `Quot` 是商，`∥ A ∥₂` 是截断。

### `S¹`、`ΩS¹` 与 `winding`

`std.Circle` 定义 `S¹` 和 `loop`；`std.Circle.LoopSpace` 定义覆盖空间 `Helix : S¹ → Type 0`，在 `base` 上为 `ℤ`，在 `loop i` 上为 `ua suc_equiv i`。`encode : (x : S¹) → base ≡ x → Helix x` 沿路径运输 `pos zero`，`winding = encode base : ΩS¹ → ℤ`。因为 `Helix` 使用 univalence 的 `ua suc_equiv`，`winding` 在封闭环路上计算到整数，`two_loops_wind_twice = refl` 即 `loop ∙ loop` 计算到 `pos 2`；`ΩS¹≃ℤ` 说明 `ΩS¹` 是集合。

## 动手练习

1. 在 `Ch14_Hit.antt` 中增加 `count_green : count (mk green) ≡ zero`，说明需要展开哪些定义。
2. 写 `back_round : (i : 𝕀) → back (round i) ≡ sym round i`，证明 `back` 在 `round` 上按定义计算。
3. 把 `bad_sum` 的 `swap` 子句改成 `add_left_comm x y (bad_sum xs) i`，再检查 `sum_swap` 是否通过；解释 `add_left_comm` 的两个端点分别对应什么。
4. 用 `Quot.ind` 证明 `red_or_blue` 的一个变体：把目标改成 `∥ (q ≡ mk red) ⊎ (q ≡ mk green) ⊎ (q ≡ mk blue) ∥₁`，注意 `⊎` 的结合方向。
5. 阅读 `std.Quot` 的 `Quot.lift`、`Quot.ind`、`Quot.rec` 和 `Quot.lift_prop`，各用一句话说明目标类型的要求，并解释为什么 `Quot.ind` 不需要 `IsSet`。

<details>
<summary>练习 2 的一个可行写法</summary>

```antt
from std.Path use sym, refl, ◌≡◌

data Ring : Type 0 where
  here : Ring
  round : (i : 𝕀) → Ring [ i = 0 ↦ here | i = 1 ↦ here ]

back : Ring → Ring
back here = here
back (round i) = sym round i

back_round : (i : 𝕀) → back (round i) ≡ sym round i
unfolding back
back_round i = refl
```

检查结果：

```sh
antt check --no-cache src/Ch14_Exercise.antt
```

```
src/Ch14_Exercise.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

查看类型：

```sh
antt type --no-cache src/Ch14_Exercise.antt back_round
```

```
(i : 𝕀) → back (round i) ≡ sym {A = Ring} {a = here} {b = here} (λ i'. round i') i
```

</details>

## 本章重点整理

- HIT 由点构造子、路径构造子和高维构造子组成；路径构造子带维度参数和边界，消去器必须为它给出满足边界的路径方法。
- `Ring` 的 `round`、`Bag` 的 `swap`、`S¹` 的 `loop` 都是路径构造子；`Quot` 的 `eq` 把关系变成路径，`hub`/`spoke` 把它压成集合。
- `sum (swap x y xs i)` 必须返回从 `x + (y + sum xs)` 到 `y + (x + sum xs)` 的路径；`add_left_comm` 提供这条路径。返回 `zero` 会在 `i = 0` 面报 `BoundaryMismatch`。
- HIT 签名要求严格正性，递归字段只能是 `X ē` 或 `(y : A) → X ē`；路径构造子的每个面必须是单个维度等式，不能写 `∨`/`∧`。
- 集合截断用 `hub`/`spoke` 过 `S¹` 编码集合性，避免直接写路径类型的递归字段；`Quot` 和 `∥◌∥₂` 都用 `hub_spoke→set` 证明集合性。
- `Quot.lift` 消去到集合（要求 `IsSet`），`Quot.ind` 消去到命题族（要求 `IsProp`），`Quot.rec` 消去到集合族；`Quot.sound` 把关系变成路径。
- `S¹` 不是集合，`loop` 的 winding 是 `1`，`loop ∙ loop` 的 winding 是 `pos 2`；`ΩS¹` 是集合，`winding : ΩS¹ → ℤ` 是等价的一部分。`Bag` 没有集合截断，需要集合商时用 `Quot` 或 `∥◌∥₂`。

## 自我检核

- [ ] 能说出 HIT 的点构造子、路径构造子、高维构造子各生成什么，并各举一个本章例子。
- [ ] 能解释为什么 `swap` 子句不能返回 `zero`，以及 `add_left_comm` 怎样满足 `i = 0` 和 `i = 1` 的边界。
- [ ] 能写出 `Quot` 的四个构造子，并区分 `Quot.lift`、`Quot.ind`、`Quot.rec` 的目标类型要求。
- [ ] 能解释为什么集合截断不能直接写 `trunc : (x y : Q) (p q : x ≡ y) → p ≡ q`，而要用 `hub`/`spoke`。
- [ ] 能说出严格正性拒绝 `wrap : (Bad → Bad) → Bad` 的原因，以及路径构造子面为什么不能写 `∨`/`∧`。
- [ ] 能解释 `rec_S¹` 的 `loop` 子句为什么在端点与 `base` 子句一致，并说明 `Bag`、`Quot R`、`∥ A ∥₂` 各自保留什么结构。

## 延伸阅读

- **[AnTT `primer-cubes.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-cubes.md)** — 读“The forms”中的路径构造子、集合截断与集合商，以及 `Ring`、`back`、`Flat` 的例子；学 AnTT 怎样用扩展类型写路径构造子，以及 `hub`/`spoke` 的语法。前提：Ch 12 的扩展类型、Ch 13 的 `hcom`/`coe`。
- **[AnTT `docs/kernel/hits.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/hits.md)** — 读“Scope”“Set quotients and set truncation, inside the schema”和“Not covered”；学 Cavallo–Harper HIT schema 的边界语法、为什么 `hub`/`spoke` 在 schema 内，以及哪些 HIT 不在当前内核范围内。前提：本章例 1–4。
- **[HoTT Book, Chapter 6](https://homotopytypetheory.org/book/)** — 读 §6.1–6.10 的 HIT 定义、圆、hub/spoke、截断、集合商和消去规则；学 HIT 的数学直觉和为什么截断只能消去到命题/集合。前提：Ch 10–11 的路径、命题、集合；本章的 `Quot` 和 `∥◌∥₂`。
- **[Cavallo & Harper, *Computational Higher Type Theory IV: Inductive Types*](https://arxiv.org/abs/1801.01568)** — 读 §7 中关于 set truncation / hub-and-spokes 和 HIT schema 的部分；学 AnTT 的构造子形状、边界语法和消去器推导来自哪里。前提：Ch 12–13 的 cofibration 与 Kan 操作；第一次读可以只看定义和定理陈述。
- **[Coquand, Huber & Mörtberg, *On Higher Inductive Types in Cubical Type Theory*](https://arxiv.org/abs/1802.01170)** — 读关于 HIT 的路径构造子、消去器和 `hcom`/`coe` 规则的部分；学 cubical HIT 为什么需要 correction 和边界一致性，和 AnTT 的 `hub`/`spoke` 设计对照。前提：本章的 `S¹`、`Quot` 和 Ch 13 的 Kan 操作。

本章把路径、方形和 Kan 操作接到了 HIT 上：路径构造子给出类型内部的路径，消去器在边界上计算。下一章我们进入 univalence 与 `V` 类型，看类型等价怎样变成类型之间的路径。

→ [Ch 15 Univalence 与 V 类型](./15-univalence-v-types.md)
