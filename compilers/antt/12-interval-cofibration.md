# Ch 12 — 区间、面与 cofibration

> **目标**：理解 AnTT 的区间 `𝕀`、维度等式与 cofibration、扩展类型 `A [ φ ↦ u ]`、部分元素 `[ φ ] → A` 和 cubical subtype，能读懂 face 计算，并能从内核错误信息判断边界为什么被拒绝。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM、GCC 15.2.0；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`（`rustc 1.99.0-nightly (d453bdd8f 2026-08-14)`）。本章示例在 `/tmp/antt-agent-c` 的 `agent_c` 项目中运行，`std` 挂载到 `/data/rattle/antt/lib`。不同 commit 的错误文案和声明计数可能变化。

## 为什么需要这个？

Ch 10 把相等性写成了路径类型 `x ≡ y`，Ch 11 又在路径之上讨论了命题与集合。但路径类型不能只当成一个抽象的 `Eq`：如果路径是黑盒，就无法解释两条路径怎样组合、怎样反转、为什么函数作用在路径上得到路径，以及依赖类型怎样沿路径运输。

Cubical type theory 把这些操作变成类型论内部的结构：引入区间 `𝕀`，把路径看成从区间到类型的函数，但只接受在两端满足指定边界的函数。这个带边界的函数类型就是扩展类型（extension type）；路径 `x ≡ y` 只是它的特例 `(i : 𝕀) → A [ i = 0 ↦ x | i = 1 ↦ y ]`。面（face）或 cofibration 描述“在立方体的哪些面上，值必须是什么”：`i = 0`、`i = 1`、`i = j`，以及它们的合取 `∧`、析取 `∨`。方括号里写的是一张“边界表”：只要某个面成立，类型就要求对应的值。

AnTT 采用 Cartesian cubical 路线。这里有两个需要分清的边界：

- `𝕀` 是绑定维度变量的排序（binder sort），不是 `Type ℓ` 里的普通类型。不能写 `(i : 𝕀) → 𝕀` 这样的类型，也不能把 `𝕀` 放进 `×` 或 `record`。
- 维度本身只有 `0`、`1` 和变量，没有 `~ i`、`i ∧ j`、`i ∨ j` 这样的维度运算。`∧`、`∨` 只用来组合 cofibration，例如 `i = 0 ∧ j = 1`。路径反转用 `sym`，连接用 `conn`，它们由 Kan 操作实现，Ch 13 会展开。

这套设计来自 ABCFHL 的区间与 Kan 操作、Sterling–Angiuli 的判断层，以及 Riehl–Shulman 的扩展类型；AnTT 的 `docs/kernel/cubical.md` 把 cofibration 语言、部分元素、子类型、扩展类型和 Kan 操作一起固定下来。理解这些对象，才能读懂后面 `hcom`、`coe`、方形填充和 HIT 的路径构造子为什么长成那个样子。

## 先建立直觉

先看一个二维立方体。四个面分别是 `i = 0`、`i = 1`、`j = 0`、`j = 1`；一个方形扩展类型要求四条边在对应面上给出指定的路径。

```
              j = 1
        d ───────────── c
        │               │
 i = 0  │               │  i = 1
        │               │
        a ───────────── b
              j = 0

面（cofibration）        含义
i = 0                   左边界
i = 1                   右边界
j = 0                   下边界
j = 1                   上边界
i = j                   对角线
i = 0 ∨ i = 1           左右两条边
i = 0 ∧ j = 1           左上角
```

扩展类型把四条边写进方括号，例如 `(i j : 𝕀) → A [ i = 0 ↦ left j | i = 1 ↦ right j | j = 0 ↦ bottom i | j = 1 ↦ top i ]`。检查方形时，内核不仅看函数体是否类型正确，还要在每个面成立时检查函数体的值是否等于边界表要求的值。

部分元素（partial element）是另一种边界意识：`[ φ ] → A` 表示“只在 `φ` 成立的地方给出一个 `A`”。它不能像普通函数那样随时调用；调用点必须已经知道 `φ` 成立。cubical subtype `A [ φ ↦ a ]` 则把“一个 `A` 元素，并且在 `φ` 上等于 `a`”打包成一个预类型（pretype）。

```
扩展类型： (i : 𝕀) → A [ i = 0 ↦ a | i = 1 ↦ b ]   整条路径都住在类型里
部分元素： [ φ ] → A                               只在 φ 上存在
子类型：   A [ φ ↦ a ]                             元素存在，但带 φ 上的边界
系统：     [ φ₁ ↦ t₁ | φ₂ ↦ t₂ ]                   按面分情况给出的项
```

## 例 1：扩展类型、方形与面计算

下面这个文件把方形、常量边界、路径边界、部分元素和带对角线的面放在一起。每个声明都对应一个具体问题；通过后，`antt type` 还能看到扩展类型的打印形式。

```antt
from std.Nat use ℕ, zero
from std.Path use refl, ◌≡◌

abbrev Square {ℓ} : {A : Type ℓ} {a b c d : A}
    → a ≡ b → c ≡ d → a ≡ c → b ≡ d → Type ℓ
Square {A = A} top bottom left right =
    (i j : 𝕀) → A [ i = 0 ↦ top j | i = 1 ↦ bottom j | j = 0 ↦ left i | j = 1 ↦ right i ]

flat {ℓ} : {A : Type ℓ} {a b : A} (p : a ≡ b) → Square p p refl refl
flat p = λ i j. p j

top_of {ℓ} : {A : Type ℓ} {a b : A} (p : a ≡ b)
    → ◌≡◌ {A = a ≡ b} (λ j. flat p 0 j) p
top_of p = refl

const_face : (i : 𝕀) → ℕ [ i = 0 ↦ zero | i = 1 ↦ zero ]
const_face i = zero

const_face_zero : const_face 0 ≡ zero
unfolding const_face
const_face_zero = refl

face_hcom {ℓ} : {A : Type ℓ} {a b : A} (p : a ≡ b)
    → (i : 𝕀) → A [ i = 0 ↦ a | i = 1 ↦ b ]
face_hcom {a = a} p = λ i. hcom 0 1 a [ i = 0 ↦ _. a | i = 1 ↦ j. p j ]

face_hcom_zero : {A : Type 0} {a b : A} (p : a ≡ b) → face_hcom p 0 ≡ a
unfolding face_hcom
face_hcom_zero p = refl

face_hcom_one : {A : Type 0} {a b : A} (p : a ≡ b) → face_hcom p 1 ≡ b
unfolding face_hcom
face_hcom_one p = refl

partial_zero : (i : 𝕀) → [ i = 0 ] → ℕ
partial_zero i = zero

partial_value : partial_zero 0 ≡ zero
unfolding partial_zero
partial_value = refl

under_face : (φ : 𝔽) (i : 𝕀) → [ φ ] → ℕ
under_face φ i = zero

under_zero : (i : 𝕀) → [ i = 0 ] → ℕ
under_zero i = under_face (i = 0) i

diagonal {ℓ} : {A : Type ℓ} {a b : A} (p : a ≡ b) (i j : 𝕀) → A [ i = j ↦ p i ]
diagonal {a = a} p =
    λ i j. hcom 0 1 (p i) [ i = j ↦ _. p i | i = 0 ∨ i = 1 ↦ _. p i | i = 0 ∧ j = 1 ↦ _. a ]

diagonal_on_face : {A : Type 0} {a b : A} (p : a ≡ b) (i : 𝕀) → diagonal p i i ≡ p i
unfolding diagonal
diagonal_on_face p i = refl
```

检查整个文件：

```sh
antt check --no-cache src/Ch12_Faces.antt
```

本机输出：

```
src/Ch12_Faces.antt: 14 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

查看两个代表性类型：

```sh
antt type --no-cache src/Ch12_Faces.antt face_hcom_zero
antt type --no-cache src/Ch12_Faces.antt diagonal_on_face
```

```
{A : Type 0} → {a : A} → {b : A} → (p : a ≡ b) → face_hcom p 0 ≡ a
{A : Type 0} → {a : A} → {b : A} → (p : a ≡ b) → (i : 𝕀) → diagonal p i i ≡ p i
```

逐段解释：

- `Square` 是扩展类型的缩写：`i = 0` 和 `i = 1` 是左右边，`j = 0` 和 `j = 1` 是上下边。它的四个参数顺序是 `top`、`bottom`、`left`、`right`。
- `flat p = λ i j. p j` 构造一个方形：在 `i = 0` 和 `i = 1` 上都等于 `p j`，在 `j = 0` 和 `j = 1` 上都是常量路径 `refl`。`top_of p = refl` 说明 `flat p 0 j` 在面上计算为 `p j`，不需要额外引理。
- `const_face` 是常量边界：`i = 0` 和 `i = 1` 都要求 `zero`。因为函数体也是 `zero`，`const_face 0` 在展开 `const_face` 后直接计算为 `zero`。
- `face_hcom` 展示了一个带两条边的路径：在 `i = 0` 上要求 `a`，在 `i = 1` 上要求 `b`。函数体用 `hcom` 从 `a` 出发，沿着面 `i = 0` 保持在 `a`，沿着面 `i = 1` 走完 `p`。因此 `face_hcom p 0` 在 `i = 0` 面上计算为 `a`，`face_hcom p 1` 计算为 `b`。
- `partial_zero : (i : 𝕀) → [ i = 0 ] → ℕ` 是一个部分元素：给定维度和 `i = 0` 的证明，返回 `zero`。`partial_zero 0` 可以调用，因为 `0 = 0` 由 `refl` 给出；`partial_zero 1` 不能，因为上下文无法推出 `1 = 0`。
- `under_face` 把 cofibration 当成参数 `φ : 𝔽`。`under_zero` 用 `i = 0` 作为具体 cofibration 调用它，说明 `𝔽` 是 cofibration 的排序。
- `diagonal` 的边界是 `i = j ↦ p i`，并在 `hcom` 的 tube 里同时使用 `i = j`、`i = 0 ∨ i = 1` 和 `i = 0 ∧ j = 1`。`diagonal_on_face p i = refl` 表示在 `i = j` 上，函数体直接计算为 `p i`。

## 例 2：部分元素与 cubical subtype

部分元素和 cubical subtype 都带边界，但它们的用法不同。部分元素 `[ φ ] → A` 是一个只在 `φ` 上可用的函数；子类型 `A [ φ ↦ a ]` 是一个元素，类型本身记录它在 `φ` 上必须等于 `a`。下面的文件展示子类型边界怎样由 elaborator 自动插入 `in_s`/`out_s`。

```antt
from std.Nat use ℕ, zero
from std.Path use refl, ◌≡◌

sub_zero : (i : 𝕀) → ℕ [ i = 0 ↦ zero ]
sub_zero i = zero

sub_at_zero : sub_zero 0 ≡ zero
unfolding sub_zero
sub_at_zero = refl
```

检查：

```sh
antt check --no-cache src/Ch12_Subtype.antt
```

```
src/Ch12_Subtype.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

查看 `sub_at_zero` 的类型：

```sh
antt type --no-cache src/Ch12_Subtype.antt sub_at_zero
```

```
sub_zero 0 ≡ zero
```

`sub_zero` 的返回类型是 `ℕ [ i = 0 ↦ zero ]`。这里 `i` 是外层 `(i : 𝕀)` 绑定的维度，子类型的面可以引用外层维度；这正是它和扩展类型的区别之一。函数体只写 `zero`，elaborator 在检查时知道 `i = 0` 上有 `zero`，于是自动插入 `in_s zero`。在 `sub_at_zero` 中，左边 `sub_zero 0` 的类型是 `ℕ [ 0 = 0 ↦ zero ]`，elaborator 再插入 `out_s` 把它当作 `ℕ` 使用。文本中不能写 `in_s` 或 `out_s`；它们是 elaborator 内部的构造子。

## 例 3：面写错时内核怎样拒绝

边界检查是扩展类型最核心的部分。下面四组失败例子分别对应四种不同的错误：面上值不一致、把维度当 cofibration、部分元素在面不成立时被调用、扩展类型写出死面。它们不是同一种错误，错误种类也不同。

### 3.1 面上值不一致

```antt
from std.Nat use ℕ, zero, suc

bad_face : (i : 𝕀) → ℕ [ i = 0 ↦ zero | i = 1 ↦ suc zero ]
bad_face i = zero
```

运行：

```sh
antt check --no-cache src/Ch12_FaceBad.antt
```

本机输出：

```
src/Ch12_FaceBad.antt:4:14: BoundaryMismatch: on the face `i = 1` this clause's body is `0`, but the extension (path) type requires `1` there (in `bad_face`)
src/Ch12_FaceBad.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

在 `i = 0` 面上，函数体 `zero` 与边界 `zero` 一致；但在 `i = 1` 面上，类型要求 `suc zero`，函数体仍是 `zero`。内核检查函数体时会把当前面假设加入上下文，所以在 `i = 1` 的假设下 `zero` 与 `suc zero` 不相等，报 `BoundaryMismatch`。错误信息直接指出是 `i = 1` 面，以及函数体和要求值分别是什么。

### 3.2 把维度写进 cofibration 的 `∧`

```antt
from std.Nat use ℕ, zero

bad_dim : (i j : 𝕀) → ℕ [ i ∧ j = 0 ↦ zero ]
bad_dim i j = zero
```

运行：

```sh
antt check --no-cache src/Ch12_DimBad.antt
```

本机输出：

```
src/Ch12_DimBad.antt:3:27: Scope: `i` is not a cofibration in scope (in `bad_dim`)
src/Ch12_DimBad.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

`∧` 和 `∨` 是 cofibration 的联结词，不是维度运算。`i` 和 `j` 是维度，不是 cofibration；想表达“同时满足 `i = 0` 和 `j = 0`”，要写 `i = 0 ∧ j = 0`，而不是 `i ∧ j = 0`。同理，维度上没有 `~ i`；路径反转是 `sym`，不是 `~`。

### 3.3 部分元素在面不成立时被调用

```antt
from std.Nat use ℕ, zero
from std.Path use refl, ◌≡◌

partial_zero : (i : 𝕀) → [ i = 0 ] → ℕ
partial_zero i = zero

bad_partial : partial_zero 1 ≡ zero
unfolding partial_zero
bad_partial = refl
```

运行：

```sh
antt check --no-cache src/Ch12_PartialBad.antt
```

本机输出：

```
src/Ch12_PartialBad.antt:7:15: TypeMismatch: in `bad_partial`: use it under that face of a system or extension type
  this partial element is defined only where `0 = 1` holds, which the context here does not entail
src/Ch12_PartialBad.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

`partial_zero 1` 的类型是 `[ 1 = 0 ] → ℕ`。要用它得到一个 `ℕ`，上下文必须能推出 `1 = 0`。在普通上下文里，`1 = 0` 等价于 `0 = 1`，而这个面永远不成立，所以 elaborator 拒绝在这里调用。注意 `partial_zero` 本身被接受了（1 条声明 admitted），失败的只是 `bad_partial`。

## 例 4：死面与维度不是类型

扩展类型会拒绝永远不成立的面。例如 `i = 0 ∧ i = 1` 在 `Ch12_Dead.antt` 中报 `ExtBoundaryScope`，提示“a cube with NO faces is written with the empty system `[ ]`”。空边界写 `[ ]`，不要写死面。

`𝕀` 也不是类型。`bad_dim_type : (i j : 𝕀) → 𝕀` 会被拒绝为 `ExpectedType`：函数的余定义域必须是类型，不能是 `𝕀`、`𝔽` 或 `[φ]`。这些排序只能出现在绑定器位置，不能作为函数返回类型、记录字段类型或宇宙中的类型。

## 底层机制：elaborator 与内核如何处理区间和面

### 维度、cofibration 与上下文

内核的维度项只有三种形式：

```
r ::= 0 | 1 | i
```

cofibration 的语法是：

```
φ, ψ ::= r = s | φ ∧ ψ | φ ∨ ψ | ⊥ | ⊤ | α
```

其中 `α` 是 cofibration 变量，对应源语言里的 `(φ : 𝔽)`。注意 `r = s` 里的 `r`、`s` 是维度项，所以 `i = j`、`i = 0` 都是合法的原子 cofibration；但 `i` 本身不是 cofibration，`i ∧ j` 也不是维度。

上下文里的 cofibration 始终保持为一个一致的合取：内核用并查集合并相等的维度变量，并记录哪些 cofibration 变量被假设为真。当检查器需要在假设 `φ` 下做判断时，它把 `φ` 化成析取范式（DNF），相对当前合取删掉不一致和被包含的分支，然后对每个存活的分支分别运行判断。这样，每个分支又回到“一个一致的合取”的简单形状。

这个机制直接解释了面检查的行为：

- 在 `i = 0 ↦ t` 下检查 `t` 时，`i = 0` 被加入上下文。若 `t` 里引用了 `p i`，由于 `i = 0`，`p i` 可以计算为 `p 0`，也就是路径的左端点。
- 在 `i = 1 ↦ u` 下检查 `u` 时，`i = 1` 在上下文中成立，`p i` 计算为右端点。
- 在 `i = 0 ∧ j = 1` 下，两个等式同时成立，`i` 和 `j` 都被固定。
- 如果某个面在上下文中推出 `0 = 1`，这个分支就是死的，检查器可以跳过它；但扩展类型在形成阶段会拒绝死面，避免写出永远不会被检查的边界。

### 扩展类型与 `ExtBoundaryScope`

扩展类型的内核形式是：

```
Ext (i₁ … iₙ). A [ φ₁ ↦ u₁ | … | φₖ ↦ uₖ ]
```

它要求每个面 `φₕ` 只提到这个类型自己绑定的维度 `i₁ … iₙ`，不能提到外层维度和 cofibration 变量。这条限制叫 `ExtBoundaryScope`。原因是扩展类型要被 `coe` 和 `hcom` 使用；如果边界依赖外层变量，沿类型线移动时边界本身也会变化，类型就不再是 Kan 类型。AnTT 选择把这个条件放在类型形成阶段，而不是留到 Kan 操作里补救。

`PathP A a b` 和 `x ≡ y` 都是这个 former 的一元、两端点实例：

```
PathP A a b = (i : 𝕀) → A i [ i = 0 ↦ a | i = 1 ↦ b ]
x ≡ y       = (i : 𝕀) → A [ i = 0 ↦ x | i = 1 ↦ y ]
```

这里还有一个必须注意的区分：`(i : 𝕀) → A`（没有方括号）是普通的 Π 类型，它的定义域是 `𝕀`，因此它是预类型（pretype），不在任何宇宙里，也没有 `coe` 或 `hcom`；`(i : 𝕀) → A [ ]` 才是“`A` 中的线”的类型。路径类型 `x ≡ y` 带两个端点面，所以它是扩展类型，不是普通函数类型。

### 部分元素、子类型与系统

部分元素的类型是 `[ φ ] → A`，其中 `[ φ ]` 是“`φ` 成立”的证明排序。它只有一个居民 `*`，源语言里不写这个居民；调用部分元素时，上下文必须已经蕴含 `φ`。`[ φ ] → A` 本身永远不是 Kan 类型：如果它能沿 `z. [ z = 1 ] → A` 从 0 coercion 到 1，就会把空部分元素变成一个任意 `A` 元素。

cubical subtype `A [ φ ↦ u ]` 是另一个预类型。它表示“一个 `a : A`，并且 `φ` 成立时 `a ≡ u`”。它有两个内部操作：

- `in_s a`：当 `a : A` 且 `φ ⊢ a ≡ u` 时，把 `a` 装进子类型。
- `out_s t`：从子类型取出 `A` 元素，并且在 `φ` 下满足 `out_s t ≡ u`。

源语言不写 `in_s`/`out_s`，elaborator 根据期望类型插入它们。子类型的面可以引用外层维度，这一点和扩展类型不同：`sub_zero : (i : 𝕀) → ℕ [ i = 0 ↦ zero ]` 里，`i = 0` 引用的是外层绑定的 `i`。

系统 `[ φ₁ ↦ t₁ | … | φₙ ↦ tₙ ]` 是按面分情况给出的项。检查系统时，每个分支 `tₖ` 在 `φₖ` 下检查，并且任意两个分支在交叠面 `φₖ ∧ φₗ` 上必须一致。空系统 `[ ]` 用于空边界或死位置；在扩展类型的空边界里，它表示“没有面需要检查”。

### face 检查的执行流程

把上面的规则连起来，检查 `face_hcom` 这样的定义时，elaborator 大致走这条路径：

```
1. 从类型读出扩展类型的维度 i 和边界表：
     i = 0 ↦ a
     i = 1 ↦ b
2. 检查函数体 λ i. hcom 0 1 a [ ... ]：
     - 对 i = 0 分支，在上下文 i = 0 下检查 hcom 的结果是否等于 a；
     - 对 i = 1 分支，在上下文 i = 1 下检查 hcom 的结果是否等于 b。
3. hcom 在面 i = 0 上计算为 tube 在 s = 1 处的值 a；
   在面 i = 1 上计算为 tube 在 s = 1 处的值 p 1 = b。
4. 两个分支都通过，声明被接受。
```

`bad_face` 在第 2 步失败：在 `i = 1` 分支，函数体是 `zero`，但边界要求 `suc zero`，于是报 `BoundaryMismatch`。`bad_partial` 则是在调用点检查 `[ 1 = 0 ]` 是否被上下文蕴含；上下文只含普通的变量和等式，不蕴含 `0 = 1`，于是报 `TypeMismatch`。

## 对比与取舍

| 概念 | 写法 | 是否在宇宙中 | 能否 `coe`/`hcom` | 主要用途 | 本章例子 |
| --- | --- | --- | --- | --- | --- |
| 普通区间函数 | `(i : 𝕀) → A` | 否，预类型 | 否 | 作为定义或参数的预类型 | 文档中的 pretype 说明 |
| 扩展类型 | `(i : 𝕀) → A [ i = 0 ↦ a | i = 1 ↦ b ]` | 是（Kan 类型） | 是 | 路径、方形、带边界立方体 | `face_hcom`、`Square` |
| 路径类型 | `a ≡ b` | 是 | 是 | 相等性、同伦路径 | `flat`、`top_of` |
| 部分元素 | `[ φ ] → A` | 否，预类型 | 否 | 只在某个面上给出的项 | `partial_zero`、`under_face` |
| cubical subtype | `A [ φ ↦ a ]` | 否，预类型 | 否 | 带指定边界的元素 | `sub_zero` |
| 系统 | `[ φ₁ ↦ t₁ | φ₂ ↦ t₂ ]` | 取决于所在位置 | 取决于类型 | `hcom` tube、面分情况 | `face_hcom` 的 tube |

取舍的核心是“边界放在哪里”：

- 扩展类型把边界放进类型，因此它可以被 `coe`/`hcom` 使用，适合路径和方形；代价是面只能引用自己绑定的维度（`ExtBoundaryScope`），并且不能写死面。
- 部分元素把“只在某个面上存在”放进类型，适合作为 `hcom` 的 tube 或消去器的面参数；代价是调用点必须证明面成立，而且它本身不是 Kan 类型。
- cubical subtype 把边界和元素放在一起，适合表达“一个元素附带等式”；代价是它也是预类型，不能直接作为宇宙里的类型使用。
- 普通函数 `(i : 𝕀) → A` 最自由，但它没有 Kan 结构，不能当作路径类型，也不能沿它做 `coe`。

## 踩雷集锦

1. **错误直觉**：`𝕀` 是像 `Bool` 一样的普通类型，可以写 `(i : 𝕀) → 𝕀`。  
   **正确认识**：`𝕀` 是绑定排序，不是 `Type ℓ` 的居民。`bad_dim_type` 的错误就是 `ExpectedType`：函数的余定义域必须是类型，不能是 `𝕀`、`𝔽` 或 `[φ]`。

2. **错误直觉**：既然 cofibration 里有 `∧` 和 `∨`，维度也可以写 `i ∧ j`。  
   **正确认识**：Cartesian cubical 的维度只有 `0`、`1` 和变量；`∧`/`∨` 只组合 cofibration。`i = 0 ∧ j = 1` 是 cofibration，`i ∧ j = 0` 会被拒绝（`Scope: i is not a cofibration`）。

3. **错误直觉**：扩展类型的函数体先按普通函数检查，最后再顺便比较边界。  
   **正确认识**：每个面都会把该面假设加入上下文再检查函数体。`bad_face` 在 `i = 1` 面上检查 `zero` 对 `suc zero`，所以报 `BoundaryMismatch`；面成立时，路径应用也会计算到对应端点。

4. **错误直觉**：部分元素 `[ φ ] → A` 和普通函数 `φ → A` 差不多，随时可以调用。  
   **正确认识**：`[ φ ]` 是“`φ` 成立”的证明排序，调用点必须蕴含 `φ`。`partial_zero 1` 需要 `1 = 0`，上下文不蕴含它，因此被拒绝。

5. **错误直觉**：`(i : 𝕀) → A` 和 `x ≡ y` 都是“从区间到 `A` 的函数”，可以互换。  
   **正确认识**：`(i : 𝕀) → A` 是预类型，没有 `coe`/`hcom`，也不在宇宙中；`x ≡ y` 是带两端点面的扩展类型，是 Kan 类型。空边界的线要写 `(i : 𝕀) → A [ ]`。

6. **错误直觉**：扩展类型的边界可以写任意面，哪怕它永远不成立。  
   **正确认识**：本机版本中，扩展类型拒绝死面，报 `ExtBoundaryScope`；空边界写 `[ ]`，不要写 `i = 0 ∧ i = 1`。

## 进阶：再往深一层

### 为什么没有 `~`、`i ∧ j`、`i ∨ j`

Cubical Agda 采用 De Morgan 立方体，维度上有反转 `~ i`、连接 `i ∧ j` 和 `i ∨ j`。AnTT 采用 Cartesian 立方体：维度只有 `0`、`1` 和变量，路径反转与连接由 Kan 操作实现。`std.Path` 里的 `sym` 和 `conn` 就是这样的例子：

- `sym p` 用 `hcom` 从 `p` 的终点走回起点；
- `conn p i j` 用三面扩展类型把 `p` 和常量路径连起来。

这样做减少了维度运算，代价是某些恒等式需要多写 `hcom` 或 `coe`，而且 `sym`、`conn` 不是原始运算，而是库定义。Ch 13 会看到 `sym p` 和 `p ∙ q` 的具体 `hcom` 写法。

### `∀ j. φ` 与 cofibration 变量

`docs/primer-cubes.md` 还提到 `∀ j. φ`：它表示“对所有 `j`，`φ` 都成立”。在 AnTT 里，`∀ j. φ` 不是用户可写的项 former，而是内核在规范化 cofibration 时使用的一个操作；它把提到 `j` 的子句删掉或决定掉，再分配到 `∧`/`∨` 上。用户能写的是 cofibration 变量 `(φ : 𝔽)`，它让引理可以对任意面通用，例如 `under_face` 不关心 `φ` 具体是什么。

### 从面到 Kan 操作

扩展类型和部分元素是 Ch 13 的 Kan 操作的基础：

- `hcom r s cap [ φ ↦ k. tube ]` 在面 `φ` 上把 tube 从 `r` 组合到 `s`，在 `r = s` 时退化为 `cap`；
- `coe r s (k. A) a` 沿类型线把 `a` 从 `A r` 运输到 `A s`；
- `com` 是带类型变化的 `hcom`，可以用 `hcom` 和 `coe` 展开。

读到这里，可以把 `face_hcom` 看成 Ch 13 的预告：它已经在用 `hcom` 在两条面上给出边界，下一章会系统解释 `hcom`、`coe`、`com` 的规则、失败方式和 Kan 性质。

## 动手练习

1. 把 `const_face` 的边界改成 `i = 0 ↦ zero | i = 1 ↦ suc zero`，先写一个返回 `zero` 的版本，确认它报 `BoundaryMismatch`；再用 `hcom` 或 `p` 写一个能通过的版本。
2. 写一个 `line_const : {A : Type 0} (a : A) → (i : 𝕀) → A [ ]`，证明 `line_const a 0 ≡ a`。注意它和 `(i : 𝕀) → A` 的区别。
3. 在 `diagonal` 里删掉 `i = 0 ∨ i = 1` 这个 tube，观察错误信息如何变化；再恢复它，确认 `diagonal_on_face` 仍然通过。
4. 把 `partial_zero` 改成 `(i : 𝕀) → [ i = 0 ∨ i = 1 ] → ℕ`，在 `0` 和 `1` 上分别调用它；解释为什么 `i = 0` 和 `i = 1` 两个分支都成立时，`∨` 的证明可以由对应的分支给出。
5. 阅读 `docs/kernel/cubical.md` 的 “The judgmental layer: partial elements, subtypes, splits” 和 “Extension types” 两节，把 `in_s`、`out_s`、`[ φ ] → A`、`A [ φ ↦ u ]` 四个概念各用一句话区分。

<details>
<summary>练习 2 的一个可行写法</summary>

```antt
from std.Path use refl, ◌≡◌

line_const {ℓ} : {A : Type ℓ} (a : A) → (i : 𝕀) → A [ ]
line_const a i = a

line_const_zero {ℓ} : {A : Type ℓ} (a : A) → line_const a 0 ≡ a
unfolding line_const
line_const_zero a = refl
```

检查结果：

```sh
antt check --no-cache src/Ch12_Exercise.antt
```

```
src/Ch12_Exercise.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

查看类型：

```sh
antt type --no-cache src/Ch12_Exercise.antt line_const
```

```
{A : Type ℓ} → A → (i : 𝕀) → A [ ]
```

</details>

## 本章重点整理

- `𝕀`、`𝔽`、`[φ]` 是绑定排序，不是类型；`(i : 𝕀) → A` 是预类型，`(i : 𝕀) → A [ ]` 才是线的类型。
- 维度只有 `0`、`1` 和变量；`∧`、`∨` 组合 cofibration，不作用于维度。`i = 0`、`i = j` 是原子面，`0 = 1` 是假面，空边界写 `[ ]`。
- 扩展类型 `(i : 𝕀) → A [ i = 0 ↦ a | i = 1 ↦ b ]` 把边界放进类型，是 Kan 类型；路径 `x ≡ y` 和 `PathP` 都是它的实例。
- 扩展类型的面只能引用自己绑定的维度（`ExtBoundaryScope`），不能写死面；子类型 `A [ φ ↦ a ]` 可以引用外层维度。
- 部分元素 `[ φ ] → A` 只在 `φ` 成立时可用；`in_s`/`out_s` 由 elaborator 插入，文本不能写。
- 上下文 cofibration 是一个一致的合取；进入面时化为 DNF，删掉不一致分支，对每个存活分支分别检查。
- 面检查会把面假设加入上下文，因此 `p i` 在 `i = 0` 上计算为 `p 0`，在 `i = 1` 上计算为 `p 1`。

## 自我检核

- [ ] 能写出维度项和 cofibration 的语法，并解释为什么 `i ∧ j` 不是维度。
- [ ] 能解释 `(i : 𝕀) → A`、`(i : 𝕀) → A [ ]`、`x ≡ y` 三者的区别。
- [ ] 能说出扩展类型的面为什么只能引用自己绑定的维度，以及 `ExtBoundaryScope` 拒绝什么。
- [ ] 能读懂 `face_hcom` 在 `i = 0` 和 `i = 1` 上的计算，并解释 `face_hcom_zero` 为什么是 `refl`。
- [ ] 能区分部分元素 `[ φ ] → A`、cubical subtype `A [ φ ↦ a ]` 和系统 `[ φ₁ ↦ t₁ | … ]`。
- [ ] 能解释 `bad_face`、`bad_dim`、`bad_partial` 三个错误分别在哪一步失败。
- [ ] 能说出 `in_s`/`out_s` 为什么不在源语言里出现，以及它们怎样由 elaborator 插入。
- [ ] 能解释为什么扩展类型拒绝死面，而 `hcom` 的 tube 可以是空系统 `[ ]`。

## 延伸阅读

- **[AnTT `primer-cubes.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-cubes.md)** — 读“The forms”整节，重点看扩展类型、面、部分元素、`hcom`、`coe` 的语法表；学 AnTT 对立方体记号的约定和常见陷阱。前提：Ch 10 的路径类型、本章的扩展类型。
- **[AnTT `docs/kernel/cubical.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/cubical.md)** — 读“The interval and the cofibration language”“The judgmental layer”“Extension types”三节；学上下文合取、DNF 分裂、`ExtBoundaryScope`、部分元素和子类型的内核规则。前提：本章的基本语法；第一次读可以跳过 `∀ j. φ` 和命题符号的细节。
- **[AnTT `docs/surface-syntax.md` §1.6](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — 读“Cubical proofs, with the spelling crib”和 §2.4；学 `𝕀`、cofibration、扩展类型、部分元素、`hcom`、`coe` 的源语言拼写，以及和 Cubical Agda 的差异。前提：本章例 1–3。
- **[HoTT Book, Chapter 2](https://homotopytypetheory.org/book/)** — 读 §2.1–2.4 的路径、函数外延、类型族和路径归纳；学路径的基本直觉和为什么需要组合与反转。前提：Ch 10 的 `≡`、`refl`、`sym`、`∙`。
- **[Angiuli et al., *Syntax and models of Cartesian cubical type theory*](https://www.cambridge.org/core/journals/mathematical-structures-in-computer-science/article/syntax-and-models-of-cartesian-cubical-type-theory/01B9E98DF997F0861E4BA13A34B72A7D)** — 读 §2 的 cofibration 语言与 Kan 操作、§3 的模型；学 Cartesian 立方体为什么没有 De Morgan 连接词，以及 `hcom`/`coe` 的语义。前提：本章的区间与面；Ch 13 的 Kan 操作会帮助理解后半部分。

本章把路径拆成了区间、面和带边界的扩展类型。下一章我们进入这些结构背后的计算规则：方形、依赖路径、`hcom`、`coe` 和 `com`。

→ [Ch 13 方形、依赖路径与 Kan 操作](./13-squares-kan-operations.md)
