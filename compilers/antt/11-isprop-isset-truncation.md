# Ch 11 — IsProp、IsSet 与截断

> **目标**：理解 AnTT 的 `IsProp`、`IsSet`、`IsGroupoid` 层级，分清命题截断 `∥◌∥₁` 与集合截断 `∥◌∥₂`，知道什么时候需要截断、截断能消去到什么类型，并能读懂 `std.HLevel`、`std.Logic`、`std.SetTrunc` 里的真实定义。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM、GCC 15.2.0；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`（`rustc 1.99.0-nightly (d453bdd8f 2026-08-14)`）。本章示例在 `/tmp/antt-agent-c` 的 `agent_c` 项目中运行，`std` 挂载到 `/data/rattle/antt/lib`。不同 commit 的错误文案和声明计数可能变化。

## 为什么需要这个？

Ch 10 把相等性写成了路径类型 `x ≡ y`。路径类型和 Lean 的 `Eq` 有一个关键差别：路径可以携带计算内容，两个点之间可能有多条不同的路径。于是“一个类型里最多有几个点”“两条平行路径是否相等”“两条路径之间的路径是否又相等”这些问题不能用一个布尔值回答，需要分层描述。

AnTT 没有 Lean 那种独立的 `Prop` 宇宙。它保留证明相关性（proof relevance），再用谓词 `IsProp` 表示“这个类型最多只有一个点，忽略路径差异”。`IsSet A` 表示“`A` 的路径类型都是命题”，`IsGroupoid A` 表示“`A` 的路径类型都是集合”。这套分层来自 HoTT Book 的 h-level（同伦层级），在 AnTT 里由 `std.HLevel.Hierarchy` 的 `IsOfHLevel` 统一表达。

截断解决另一个问题：有时我们只关心“存在一个见证”，不关心见证是谁；有时我们只关心集合层面的信息，不关心更高阶的路径。命题截断 `∥ A ∥₁` 把 `A` 压成命题，集合截断 `∥ A ∥₂` 把 `A` 压成集合。截断不是免费的：消去规则必须限制目标类型，否则会把被隐藏的信息重新泄漏出来。本章会用一个失败例子看清这条限制。

在程序验证里，这两个概念直接对应两类需求：

- 规格里的存在量词、析取、相等性证明通常是命题：只要证明存在，具体证明项不应影响接口。`∥◌∥₁` 和 `∨₁` 服务这类需求。
- 数据结构、索引、可计算结果通常是集合：可以按值比较，但不应把高阶路径当成额外数据。`IsSet`、`∥◌∥₂`、`Quot` 服务这类需求。

## 先建立直觉

先把 h-level 想成一栋逐层加高的楼。第 0 层是“只有一个点，而且所有路径都缩到这一点”；第 1 层放宽为“任意两点之间有路径”；第 2 层再放宽为“任意两条平行路径之间有路径”；第 3 层继续放宽到路径之间的路径。

```
level 0  IsContr A      存在中心 c，且每个 x 都有 x ≡ c
   │
level 1  IsProp A       任意 x y : A 都有 x ≡ y
   │                    证明之间不再区分
level 2  IsSet A        任意 x y : A，类型 x ≡ y 是命题
   │                    平行路径之间不再区分
level 3  IsGroupoid A   任意 x y : A，类型 x ≡ y 是集合
   │                    路径之间的路径仍有集合结构
level n  IsOfHLevel n A 继续把路径类型降一层
```

AnTT 的 `IsOfHLevel` 定义正好是这条递归：

```
IsOfHLevel 0       A = IsContr A
IsOfHLevel 1       A = IsProp A
IsOfHLevel (suc (suc n)) A = (x y : A) → IsOfHLevel (suc n) (x ≡ y)
```

截断则是把类型压到某一层：

```
A ──∣_∣₁──▶ ∥ A ∥₁     命题截断：所有点被 squash₁ 连起来，最多一个点
A ──∣_∣₂──▶ ∥ A ∥₂     集合截断：保留集合层面的信息，路径之间被压平
```

这里有一个命名差异必须记住。HoTT Book 用 `∥ A ∥` 表示命题截断，用 `∥ A ∥₀` 表示集合截断；Cubical Agda 和 AnTT 的 prelude 用 `∥◌∥₁` 表示命题截断，用 `∥◌∥₂` 表示集合截断。下标是“层级编号”，不是 HoTT Book 的“截断阶数”。本章后文一律按 AnTT 的写法：

- `∥ A ∥₁`：命题截断，引入子是 `∣ a ∣₁`，路径构造子是 `squash₁`。
- `∥ A ∥₂`：集合截断，定义在 `std.SetTrunc`，引入子是 `∣ a ∣₂`，用 `hub`/`spoke` 保证是集合。

## 例 1：用 `std.HLevel` 建立层级

下面这个文件把 `ℕ` 的相等性证明提升到第 3 层，并验证 `Bool` 是集合、`Unit` 是集合。`std.HLevel.Hierarchy` 没有名为 `IsGroupoid` 的别名，所以我们在文件里用 `abbrev` 定义 `IsGroupoid A = IsOfHLevel 3 A`。这个别名会展开，写证明时不用再加 `unfolding`。

```antt
from std.Bool use Bool, Bool-set
from std.HLevel use Unit-prop, prop→set
from std.HLevel.Hierarchy use IsOfHLevel, prop→hlevel_suc
from std.Nat use ℕ, ℕ_set
from std.Path use ◌≡◌

abbrev IsGroupoid {ℓ} : Type ℓ → Type ℓ
IsGroupoid A = IsOfHLevel 3 A

nat_eq_is_prop : (n m : ℕ) → IsProp (n ≡ m)
nat_eq_is_prop n m = ℕ_set n m

nat_eq_is_groupoid : (n m : ℕ) → IsGroupoid (n ≡ m)
nat_eq_is_groupoid n m = prop→hlevel_suc 2 (n ≡ m) (nat_eq_is_prop n m)

bool_is_set : IsSet Bool
bool_is_set = Bool-set

unit_is_set : IsSet (Unit {0})
unit_is_set = prop→set Unit-prop
```

在 `/tmp/antt-agent-c` 里检查：

```sh
antt check --no-cache src/Ch11_HLevel.antt
```

本机输出：

```
src/Ch11_HLevel.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

再看 `nat_eq_is_groupoid` 的类型：

```sh
antt type --no-cache src/Ch11_HLevel.antt nat_eq_is_groupoid
```

```
(n : ℕ) → (m : ℕ) → IsGroupoid (n ≡ m)
```

逐条解释：

- `ℕ_set : IsSet ℕ` 来自 `std.Nat`。它说 `ℕ` 的任意两条路径构成命题。于是对任意 `n m`，`ℕ_set n m : IsProp (n ≡ m)`。
- `prop→hlevel_suc 2 (n ≡ m)` 把“`n ≡ m` 是命题”提升成“`n ≡ m` 是第 3 层类型”。第 1 层的命题在第 2 层仍是集合，在第 3 层仍是 groupoid；这就是 `hlevel_suc` 的作用。
- `Bool-set` 来自 `std.Bool`，它由可判定相等加 Hedberg 定理得到。`Bool` 是集合，但**不是**命题：`true` 和 `false` 不相等。
- `Unit-prop` 来自 `std.HLevel`。`Unit` 是零字段 record，任意两个元素定义相等，所以 `refl` 就能证明命题性。写 `Unit {0}` 是因为 `Unit` 带一个层级参数，直接写 `Unit` 时 elaborator 无法从目标推出 `ℓ`，会留下未确定的隐式参数。

## 例 2：命题截断与集合截断的真实用法

这个文件同时使用 prelude 的 `∥◌∥₁` 和 `std.SetTrunc` 的 `∥◌∥₂`。重点看三件事：截断本身是命题/集合；命题截断只能消去到命题；集合截断可以消去到集合。

```antt
from std.Bool use Bool, true, false, not, to_nat, Bool-set
from std.Equiv use Iso
from std.HLevel use ¬_prop
from std.Logic use ∥∥₁_elim, ∥∥₁_map, ∥∥₁_prop, ◌∨₁◌
use std.Logic.Or
from std.Nat use ℕ, zero, suc, ℕ_set, ℕ_discrete
from std.Path use refl, ◌≡◌
from std.SetTrunc use ∥◌∥₂, ∣◌∣₂, ∥∥₂_set, ∥∥₂_rec, set_trunc_iso

trunc_is_prop : {A : Type 0} → IsProp ∥ A ∥₁
trunc_is_prop = ∥∥₁_prop

set_trunc_is_set : {A : Type 0} → IsSet ∥ A ∥₂
set_trunc_is_set = ∥∥₂_set

trunc_to_double_neg : {A : Type 0} → ∥ A ∥₁ → ¬ ¬ A
trunc_to_double_neg h = ∥∥₁_elim h ¬_prop λ a na. na a

zero-or-not : (n : ℕ) → (n ≡ zero) ∨₁ ¬ (n ≡ zero)
zero-or-not n = go (ℕ_discrete n zero)
  where
    go : Dec (n ≡ zero) → (n ≡ zero) ∨₁ ¬ (n ≡ zero)
    go (yes p) = Or.inl p
    go (no h) = Or.inr h

merely_not : ∥ Bool ∥₁ → ∥ Bool ∥₁
merely_not e = ∥∥₁_map e not

merely_not_true : merely_not ∣ true ∣₁ ≡ ∣ false ∣₁
unfolding merely_not
merely_not_true = refl

count : ∥ Bool ∥₂ → ℕ
count = ∥∥₂_rec ℕ_set to_nat

count_true : count ∣ true ∣₂ ≡ suc zero
unfolding count ∥∥₂_rec
count_true = refl

bool_trunc_iso : Iso Bool ∥ Bool ∥₂
bool_trunc_iso = set_trunc_iso Bool-set

set_trunc_roundtrip : ∥∥₂_rec Bool-set (λ b. b) (∣ true ∣₂) ≡ true
unfolding ∥∥₂_rec
set_trunc_roundtrip = refl
```

检查结果：

```sh
antt check --no-cache src/Ch11_Trunc.antt
```

```
src/Ch11_Trunc.antt: 10 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

查看两条关键类型：

```sh
antt type --no-cache src/Ch11_Trunc.antt trunc_to_double_neg
antt type --no-cache src/Ch11_Trunc.antt count_true
```

```
{A : Type 0} → ∥◌∥₁ A → ¬ (¬ A)
count (∣◌∣₂ true) ≡ suc zero
```

逐条解释：

- `trunc_is_prop = ∥∥₁_prop`：`∥∥₁_prop` 就是 `squash₁`，即命题截断的路径构造子。它说明 `∥ A ∥₁` 中任意两点相连。
- `set_trunc_is_set = ∥∥₂_set`：`std.SetTrunc` 用 `hub_spoke→set` 证明 `∥ A ∥₂` 是集合。注意“是集合”不等于“是命题”；`∥ Bool ∥₂` 仍有 `∣ true ∣₂` 和 `∣ false ∣₂` 两个不同的点。
- `trunc_to_double_neg`：`∥∥₁_elim` 的签名是“截断值 → `IsProp P` → `(A → P)` → `P`”。这里目标 `P = ¬ ¬ A`。`¬ A` 是函数到 `⊥`，而 `⊥` 是命题，所以 `¬ ¬ A` 是命题；`¬_prop` 直接给出这个证明。若目标是 `Bool` 或 `ℕ`，这个消去就不合法。
- `zero-or-not`：`ℕ_discrete n zero` 给出 `Dec (n ≡ zero)`；`Or.inl`/`Or.inr` 把 `Dec` 的两个分支包进 `∨₁`。`∨₁` 是 `∥ A ⊎ B ∥₁` 的缩写，它本身是命题，因此可以把“可判定”的结果变成一个“只关心真假”的析取。
- `merely_not`：`∥∥₁_map` 把函数 `not : Bool → Bool` 提升到截断上。注意它的参数顺序是截断值在前、函数在后：`∥∥₁_map e not`。`merely_not_true` 在 `unfolding merely_not` 后由 `refl` 检查，因为 `∥∥₁_map` 是 `abbrev`，会展开到 `∥∥₁_rec`。
- `count`：集合截断 `∥ Bool ∥₂` 可以消去到任意集合，这里目标是 `ℕ`，所以传入 `ℕ_set`。`to_nat` 把 `true` 映成 `suc zero`，因此 `count_true` 在展开 `count` 和 `∥∥₂_rec` 后是 `refl`。
- `bool_trunc_iso`：`set_trunc_iso Bool-set` 给出 `Iso Bool ∥ Bool ∥₂`。集合截断对已经是集合的类型不增加信息，只是把同一个集合重新包装一层。
- `set_trunc_roundtrip`：`∥∥₂_rec Bool-set id` 把截断映回 `Bool`，在 `∣ true ∣₂` 上计算到 `true`。这条等式需要 `unfolding ∥∥₂_rec`。

## 例 3：为什么 `∥◌∥₁` 不能消去到 `Bool`

现在故意把集合误当成命题。下面这个文件试图把 `∥ Bool ∥₁` 消去到 `Bool`，并用 `Bool-set` 充当 `IsProp Bool`：

```antt
from std.Bool use Bool, Bool-set

bad : ∥ Bool ∥₁ → Bool
bad h = ∥∥₁_rec Bool-set (λ b. b) h
```

运行：

```sh
antt check --no-cache src/Ch11_TruncBad.antt
```

本机输出：

```
src/Ch11_TruncBad.antt:4:17: TypeMismatch: in `bad`: expected type `IsProp Bool`, but this has type `IsSet Bool`
  computed as far as they go, the two types differ only where one has `Path Bool x y` (expected) and the other has `(x' : Path Bool x y) → (y' : Path Bool x y) → Path (Path Bool x y) x' y'`
  (found), both beneath the binders `x y`
src/Ch11_TruncBad.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

错误信息把区别说得很清楚：`IsProp Bool` 要求对任意 `x y : Bool` 给出 `x ≡ y`；`IsSet Bool` 给的是“对任意 `x y`，`x ≡ y` 本身是命题”，也就是还要对两条平行路径再给一条路径。两者不是一回事。`Bool` 有两个不同的点，不可能证明 `IsProp Bool`。

这也解释了截断消去的限制：`∥ Bool ∥₁` 只告诉你“`Bool` 有元素”，没有告诉你元素是 `true` 还是 `false`。如果允许消去到 `Bool`，你就可以从“有一个布尔值”变出一个具体布尔值，这会破坏截断的意义。`∥∥₁_rec` 的参数顺序也值得记牢：先给目标命题的证明，再给 `A → P`，最后才是截断值；`∥∥₁_elim` 则把截断值放在最前面，方便 elaborator 先知道 `A`。

## 底层机制：elaborator 与内核如何检查这些定义

### `IsProp` 与 `IsSet` 不是内置宇宙，而是展开后的类型

Prelude 里的定义（`crates/antt-elab/prelude/Prim.antt`）是：

```
IsProp A = (x y : A) → (i : 𝕀) → A [ i = 0 ↦ x | i = 1 ↦ y ]
IsSet A  = (x y : A) → IsProp ((i : 𝕀) → A [ i = 0 ↦ x | i = 1 ↦ y ])
```

第一条就是“任意两点之间有一条线”，也就是 `x ≡ y` 的展开形式；第二条把路径类型再套一层 `IsProp`。因为它们是 `abbrev`，elaborator 在需要时会把它们展开成扩展类型（extension type），内核随后按扩展类型的规则检查边界。你在目标里看到 `IsProp (n ≡ m)` 时，elaborator 可能已经把它展开成带 `i = 0`、`i = 1` 两面的函数类型；错误信息里出现的 `Path Bool x y` 也是同一个扩展类型的打印形式。

`IsOfHLevel` 则在 `std.HLevel.Hierarchy` 里用 `ℕ` 递归定义：

```
IsOfHLevel zero A = IsContr A
IsOfHLevel (suc zero) A = IsProp A
IsOfHLevel (suc (suc n)) A = (x y : A) → IsOfHLevel (suc n) (x ≡ y)
```

它按 `n` 分情况计算，所以很多引理要求显式写出 `n` 和 `A`；如果只给 `IsOfHLevel _ _`，elaborator 无法从目标反推出层级。`IsOfHLevel-prop` 证明“`IsOfHLevel n A` 本身是命题”，这是 `hlevel` 等 tactic 能稳定工作的基础之一。

### 命题截断是一个带路径构造子的高阶归纳类型

Prelude 里的 `∥◌∥₁` 不是普通 `data` 只有点构造子，而是：

```
data ∥◌∥₁ (A : Type ℓ) : Type ℓ where
  ∣◌∣₁ : A → ∥ A ∥₁
  squash₁ : (x y : ∥ A ∥₁) → x ≡ y
```

`∣ a ∣₁` 把 `A` 的点放进去，`squash₁ x y` 给出任意两点之间的路径。内核检查 `squash₁` 时，要把它的边界和路径类型对上；这正是“截断是命题”的计算内容。

`∥∥₁_rec` 的定义是：

```
∥∥₁_rec h f = elim [
  ∣ a ∣₁ ↦ f a
  | squash₁ (x → hx) (y → hy) i ↦ h hx hy i
]
```

在 `squash₁` 分支里，目标类型是 `P`，`h : IsProp P` 正好给出 `hx ≡ hy`，于是路径构造子分支能填上。若 `P` 不是命题，`h` 就不存在，这就是 `∥∥₁_rec` 要求 `IsProp P` 的根本原因。`∥∥₁_elim` 只是把截断值提前的参数顺序包装；`∥∥₁_ind` 则把目标推广到“以截断值为索引的命题族”，用 `is_prop→PathP` 填路径构造子分支。

### 集合截断为什么用 `hub`/`spoke`

`std.SetTrunc` 没有直接写 `trunc : (x y : ∥A∥₂) (p q : x ≡ y) → p ≡ q`，而是定义：

```
data ∥◌∥₂ (A : Type ℓ) : Type ℓ where
  ∣◌∣₂ : A → ∥ A ∥₂
  hub   : (S¹ → ∥ A ∥₂) → ∥ A ∥₂
  spoke : (s : S¹) (f : S¹ → ∥ A ∥₂) → hub f ≡ f s
```

原因是 AnTT 采用 Cavallo–Harper 的 HIT schema：递归字段的类型只能是 `X ē` 或 `(y : A) → X ē`，其中 `A` 不能提到正在声明的 `X`。所以不能把“两条路径之间的路径”直接写成递归字段。`hub`/`spoke` 用一个外部类型 `S¹` 作为参数，把“所有圆环都被填上”编码成集合性；`hub_spoke→set` 从这两个构造子推出 `IsSet`。

`∥∥₂_rec` 消去到集合 `B` 时，`hub` 分支送到 `rec_hub`（在 `B` 里取 `f base` 的像），`spoke` 分支送到 `rec_spoke`（用 `B` 的 `IsSet` 填一个方形）。这就是为什么 `count : ∥ Bool ∥₂ → ℕ` 能通过，而 `bad : ∥ Bool ∥₁ → Bool` 不能：前者要求目标有 `IsSet`，后者要求目标有 `IsProp`。

### 默认 opaque 与 `unfolding`

AnTT 的定义默认不展开。`∥∥₁_map` 是 `abbrev`，所以 `merely_not` 展开后能看到 `∥∥₁_rec`；`count` 和 `∥∥₂_rec` 是普通定义，`count_true`、`set_trunc_roundtrip` 里的 `refl` 需要显式 `unfolding count ∥∥₂_rec`。内核不会因为“两个项看起来相等”就自动展开；它只按声明允许的展开规则计算。这也是 Ch 9 的主题。

## 对比与取舍

| 概念 | 保留什么 | 能消去到什么 | 代价 / 限制 | 本章例子 |
| --- | --- | --- | --- | --- |
| `IsProp A` | 最多一个点，路径全部相等 | 作为目标类型可直接构造 | 不能区分两个不同的点 | `nat_eq_is_prop`、`trunc_is_prop` |
| `IsSet A` | 点可以不同，路径之间不可区分 | 可作为 `∥∥₂_rec` 的目标 | 不保证只有一个点 | `bool_is_set`、`set_trunc_is_set` |
| `IsGroupoid A` | 路径类型是集合 | 作为更高层级的结构 | 需要 `IsOfHLevel 3` 或别名 | `nat_eq_is_groupoid` |
| `∥ A ∥₁` | 只保留“`A` 有元素” | 只能消去到命题 | 不能取出具体见证 | `trunc_to_double_neg` |
| `∥ A ∥₂` | 保留集合层面的信息 | 可消去到任意集合 | 丢失更高阶路径；构造用 `hub`/`spoke` | `count`、`bool_trunc_iso` |
| `A ∨₁ B` | 只保留“`A` 或 `B` 至少一个成立” | 只能消去到命题 | 不能从 `∨₁` 直接取出是哪一边 | `zero-or-not` |

取舍的核心是“你要保留多少信息”。保留得越多，消去规则越宽松，但证明里需要处理的结构也越多；截断得越狠，消去目标越受限，但接口越稳定、证明越短。AnTT 把选择权交给类型：写 `∥ A ∥₁` 就明确表示“我只要存在性”，写 `IsSet A` 就明确表示“我只要路径不可区分”。

## 踩雷集锦

1. **错误直觉**：`IsSet A` 说明 `A` 是命题，所以可以拿 `IsSet` 当 `IsProp` 用。  
   **正确认识**：`IsSet A` 只说 `x ≡ y` 是命题，不说 `A` 只有一个点。`Bool` 是集合但不是命题；`bad` 例子的错误正是 `IsSet Bool` 不能充当 `IsProp Bool`。

2. **错误直觉**：`∥ A ∥₁` 和 `∥ A ∥₂` 只是同一截断的不同写法，随便选一个。  
   **正确认识**：在 AnTT 里 `∥◌∥₁` 是命题截断（prelude 的 `squash₁`），`∥◌∥₂` 是集合截断（`std.SetTrunc` 的 `hub`/`spoke`）。前者只能消去到命题，后者可以消去到集合；`∥ Bool ∥₂` 还能区分 `true` 和 `false` 两个点。

3. **错误直觉**：`ℕ` 的相等性可判定，所以 `ℕ` 是命题。  
   **正确认识**：可判定相等给出的是 `Discrete ℕ`，配合 Hedberg 定理得到 `IsSet ℕ`，不是 `IsProp ℕ`。`zero` 和 `suc zero` 仍然是两个不同的点。

4. **错误直觉**：`std.HLevel` 里一定有 `IsGroupoid`。  
   **正确认识**：AnTT 的标准库统一用 `IsOfHLevel n`；本章的 `IsGroupoid` 是我们用 `abbrev` 写的本地别名。Cubical Agda 的移植库里可能有同名定义，但不要把它和 `std.HLevel` 混在一起。

5. **错误直觉**：`∥∥₁_map f e` 的参数顺序和 `map` 一样，函数在前、值在后。  
   **正确认识**：AnTT 的 `∥∥₁_map`、`∥∥₁_elim` 都把截断值放在前面，目的是让 elaborator 先知道 `A`。写成 `∥∥₁_map not e` 会得到类型错误，正确写法是 `∥∥₁_map e not`。

6. **错误直觉**：证明里的 `refl` 会自动展开 `count`、`∥∥₂_rec` 这些定义。  
   **正确认识**：普通定义默认 opaque；`count_true` 要写 `unfolding count ∥∥₂_rec`，否则 `refl` 只能看到 `count (∣ true ∣₂)` 自己。`abbrev` 和 `unfoldable` 才按声明自动展开。

## 进阶：再往深一层

### 命题为什么自动是集合

`std.HLevel` 里的 `prop→set : IsProp A → IsSet A` 不是一句口号，而是一个真实的方形构造：

```
prop→set h = λ a b p q j i.
  hcom 0 1 a
    [ i = 0 ↦ k. h a a k | i = 1 ↦ k. h a b k
    | j = 0 ↦ k. h a (p i) k | j = 1 ↦ k. h a (q i) k ]
```

它用 `h` 把四条边填成一个方形，从而把两条平行路径 `p q` 连起来。这个构造依赖 Ch 13 的 `hcom`；读到这里可以先把它理解成“命题里所有路径都被 `h` 压平”。`hlevel_suc` 则把这个事实逐层往上推：命题是集合，集合是 groupoid，依此类推。

### 依赖路径与命题族

`std.HLevel` 的 `is_prop→PathP` 处理“沿着一条类型线 `B : 𝕀 → Type`，每一层 `B i` 都是命题”的情形：

```
is_prop→PathP B h b₀ b₁ = λ i. h i (coe 0 i (j. B j) b₀) (coe 1 i (j. B j) b₁) i
```

它先 coercion 两个端点，再用每一层的命题性把它们连起来。`set→path_p_prop` 是集合版本：如果 `C 1` 是集合，那么依赖路径 `PathP C b₀ b₁` 本身是命题。`std.HLevel` 还提供 `Σ_prop_path`、`Σ_prop`、`Σ_set`、`Π_set` 等闭包引理，说明 Π、Σ、× 如何继承层级。这些引理在 Ch 14 的 `Quot.lift` 和 `HProp-set` 里会反复出现。

### `HProp` 与 `Quot.lift_prop`

`std.HProp` 把命题和它的证明打包成 `HProp = (A : Type) × IsProp A`，并证明 `HProp` 本身是集合（`HProp-set`）。这不是装饰：`std.Quot` 的 `lift_prop` 用 `HProp` 作为目标集合，把“谓词在商上下降”写成普通函数。因为 `HProp` 是集合，`Quot.lift` 的 `IsSet` 要求自动满足；因为 `HProp` 相等由逻辑等价决定（`HProp-ext_iff`），相干性证明只要求给出 `↔`。这条路线把“命题截断/商上的谓词”统一到集合层面的消去。

### 集合截断是“由 `A` 自由生成的集合”

`∥ A ∥₂` 可以理解成把 `A` 的点放进去，再用 `hub`/`spoke` 把所有圆环填平。它不是 `Quot` 的某个特例：`Quot R` 额外有 `eq` 路径构造子，用来把关系 `R a b` 变成 `mk a ≡ mk b`；`∥ A ∥₂` 没有 `eq`，它只做截断。对已经是集合的 `A`，`set_trunc_iso` 给出 `Iso A ∥ A ∥₂`，说明截断不改变集合层面的信息；对 `S¹` 这样的高阶类型，`∥ S¹ ∥₂` 会把 `loop` 携带的路径信息压到集合层面；至于它是否恰有一个点，还需要另外证明 `S¹` 的连通性，本章不展开。

## 动手练习

1. 在 `Ch11_HLevel.antt` 里增加 `bool_eq_is_prop : (a b : Bool) → IsProp (a ≡ b)`，用 `Bool-set` 证明。再增加 `bool_eq_is_groupoid`，用 `prop→hlevel_suc` 提升到第 3 层。
2. 把 `zero-or-not` 改成 `bool-or-not : (b : Bool) → (b ≡ true) ∨₁ ¬ (b ≡ true)`，用 `Bool-discrete` 和 `Or.inl`/`Or.inr` 完成。检查 `antt type` 的输出。
3. 尝试写 `double_neg_to_trunc : (A : Type 0) → ¬ ¬ A → ∥ A ∥₁`。先用 `?` 和 `antt check --allow-holes` 看目标；再解释为什么在无经典公理时这个方向不可构造。不要用 `axiom` 绕过，除非你明确知道自己在引入什么假设。
4. 给 `count` 增加一个 `count_false : count ∣ false ∣₂ ≡ zero`，注意需要展开哪些定义。
5. 阅读 `std.SetTrunc` 里的 `∥∥₂_elim_prop`，解释它为什么只要求 `IsProp (P x)`，而不需要 `IsSet (P x)`。再对照 `∥∥₂_elim` 的 `IsSet` 要求。

<details>
<summary>练习 2 的一个可行写法</summary>

```antt
from std.Bool use Bool, true, Bool-discrete
from std.Logic use ◌∨₁◌
use std.Logic.Or
from std.Path use ◌≡◌

bool-or-not : (b : Bool) → (b ≡ true) ∨₁ ¬ (b ≡ true)
bool-or-not b = go (Bool-discrete b true)
  where
    go : Dec (b ≡ true) → (b ≡ true) ∨₁ ¬ (b ≡ true)
    go (yes p) = Or.inl p
    go (no h) = Or.inr h
```

把这段存成 `src/Ch11_Exercise2.antt`，在 `/tmp/antt-agent-c` 中运行：

```sh
antt check --no-cache src/Ch11_Exercise2.antt
```

```
src/Ch11_Exercise2.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

查看类型：

```sh
antt type --no-cache src/Ch11_Exercise2.antt bool-or-not
```

```
(b : Bool) → b ≡ true ∨₁ ¬ b ≡ true
```

注意 `Bool-discrete` 返回的是 `Dec (b ≡ true)`，而 `∨₁` 需要把 `yes`/`no` 两个分支重新包装成 `Or.inl`/`Or.inr`。
</details>

## 本章重点整理

- `IsProp A` 是 `(x y : A) → x ≡ y` 的展开，`IsSet A` 是“路径类型是命题”，`IsGroupoid A` 是 `IsOfHLevel 3 A`。AnTT 标准库统一用 `IsOfHLevel n`，没有内置的 `IsGroupoid` 别名。
- `IsOfHLevel` 按 `n` 递归：0 是 contractible，1 是命题，2 是集合，3 是 groupoid；`prop→hlevel_suc` 可以把低层证明提升到高层。
- `∥◌∥₁` 是 prelude 的命题截断，路径构造子是 `squash₁`；`∥◌∥₂` 是 `std.SetTrunc` 的集合截断，用 `hub`/`spoke` 保证集合性。
- 命题截断只能消去到命题（`IsProp P`）；集合截断可以消去到任意集合（`IsSet B`）。`∥∥₁_map`/`∥∥₁_elim` 的参数顺序是截断值在前。
- 默认 opaque：`count_true` 需要 `unfolding count ∥∥₂_rec`；`∥∥₁_map` 是 `abbrev`，所以 `merely_not` 展开后能计算。
- `std.HLevel` 提供 `prop→set`、`is_prop→PathP`、`Σ_prop`、`Π_set` 等闭包引理；`std.HProp` 把命题打包成集合，供 `Quot.lift_prop` 使用。
- 截断的选择是信息保留的取舍：`∥ A ∥₁` 只保留存在性，`∥ A ∥₂` 保留集合信息，`Quot` 额外保留关系生成的路径。

## 自我检核

- [ ] 能写出 `IsProp`、`IsSet`、`IsGroupoid` 的展开形式，并解释它们分别把哪一层路径压平。
- [ ] 能说出 `IsOfHLevel 0/1/2/3` 分别对应什么，以及为什么 `IsGroupoid` 要写成 `IsOfHLevel 3`。
- [ ] 能解释 `Bool` 为什么是集合但不是命题，并能用 `Bool-set` 与 `bad` 例子说明区别。
- [ ] 能说出 `∥◌∥₁` 和 `∥◌∥₂` 的构造子、消去目标限制，以及 AnTT 命名和 HoTT Book 下标的差异。
- [ ] 能解释 `∥∥₁_rec` 为什么要求 `IsProp P`，`∥∥₂_rec` 为什么要求 `IsSet B`。
- [ ] 能读懂 `trunc_to_double_neg`、`zero-or-not`、`count_true` 的证明，并说出每条 `unfolding` 的作用。
- [ ] 能说出 `prop→set` 和 `is_prop→PathP` 分别解决什么问题。
- [ ] 能解释 `HProp` 为什么是集合，以及它如何帮助 `Quot.lift_prop`。

## 延伸阅读

- **[AnTT primer §5](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读“Paths, propositions, sets”整节，重点看 `IsProp`/`IsSet` 的表格、`∥∥₁_elim` 与 `Or.elim` 的用法；学 AnTT 标准库对命题、集合、截断的约定。前提：Ch 10 的路径类型和 `std.Path`。
- **[AnTT `primer-cubes.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-cubes.md)** — 读“Set truncation and set quotients”和“How to fill a square”；学 `hub`/`spoke` 的语法、`S¹` 的作用，以及方形填充与 `hcom` 的关系。前提：本章的 `IsSet` 和 Ch 12 的扩展类型。
- **[AnTT `docs/kernel/hits.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/hits.md)** — 读“Set quotients and set truncation, inside the schema”；学为什么 `hub`/`spoke` 能写进 Cavallo–Harper 的 HIT schema，以及路径类型递归字段为什么被排除。前提：本章的 `std.SetTrunc` 和 Ch 14 的 HIT。
- **[HoTT Book, Chapter 3 & §7.3](https://homotopytypetheory.org/book/)** — 读 §3.1（sets and n-types）、§3.3（mere propositions）、§3.7（propositional truncation）和 §7.3（truncations）；学 h-level、命题截断、集合截断的原始定义和定理编号。前提：能读懂路径类型和 `IsProp` 的展开。
- **[Cavallo & Harper, *Computational Higher Type Theory IV: Inductive Types*](https://arxiv.org/abs/1801.01568)** — 读 §7 中关于 set truncation / hub-and-spokes 的构造；学 AnTT 为什么用 `S¹` 和 `hub`/`spoke` 而不是直接的路径构造子。前提：Ch 12 的 cofibration 与 Ch 14 的 HIT schema；第一次读可只看定义和定理陈述。
- **[Angiuli et al., *Syntax and models of Cartesian cubical type theory*](https://www.cambridge.org/core/journals/mathematical-structures-in-computer-science/article/syntax-and-models-of-cartesian-cubical-type-theory/01B9E98DF997F0861E4BA13A34B72A7D)** — 读 §2 的 Kan 操作和 §3 的模型；学 `hcom`/`coe` 为什么不是普通函数，以及截断在立方模型中的解释。前提：Ch 12–13。

本章把“命题/集合/截断”放进了 h-level 框架。下一章我们下潜到这些类型背后的几何对象：区间 `𝕀`、面（face）、cofibration 和部分元素。

→ [Ch 12 区间、面与 cofibration](./12-interval-cofibration.md)
