# Ch 15 — univalence 与 V types

> **目标**：理解等价（equivalence）与 univalence 的计算内容，能读懂并写出 `ua`、`V`、`vin`、`vproj`、`hcom` 在宇宙上的 formal composite type，能解释 `transport (ua e)` 为什么沿等价计算、为什么 `ua-β` 是路径而不是定义相等，以及为什么 AnTT 的 univalence 不是 axiom。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`。本章示例在 `/tmp/antt-agent-d-v2` 的 `agent_d` 项目中运行，`std` 挂载到 `/data/rattle/antt/lib`。不同 commit 的错误文案和声明计数可能变化。

## 为什么需要这个？

Ch 10 把相等解释为路径 `x ≡ y`，Ch 13 给了 `coe` 和 `hcom`。但到目前为止，类型宇宙 `Type ℓ` 里的两个类型 `A` 和 `B` 之间只有路径 `A ≡ B`，却没有说明“路径”和“等价”的关系。

在 MLTT 里，路径 `A ≡ B` 可以由路径归纳使用，但如果你有一个函数 `e : A → B` 和它的逆、往返证明，却无法从 `e` 自动得到 `A ≡ B`。HoTT 把这一点提升为 univalence 公理：`(A ≡ B) ≃ (A ≃ B)`。公理版本写起来短，代价是它不计算：`transport (ua e) a` 不会归约到 `e.0 a`，证明助手只能把 `ua` 当成一个不展开的常量。

AnTT 走的是 Cartesian cubical 路线，用 V types 把 univalence 做成有计算内容的定义。`std.Univalence` 里的 `ua` 不是 `axiom`，而是 `λ i. V i A B e`。

`ua e` 是一条类型线，坐标 `i` 处的类型是 `V i A B e`。沿这条线做 `coe`，在 `0 → 1` 方向上会落到 `e` 的函数 `e.0`，在 `1 → 0` 方向上会落到纤维中心给出的逆函数。这样 `ua` 既有类型论意义，也有可执行的计算规则；代价是没有 regularity，`ua-β` 只能写成路径，不能写成 `refl`。

这一章还引入 formal composite types：`hcom` 作用在 `Type ℓ` 上时，结果本身是一个类型。它解释了为什么 `V` 和 `hcom` 在宇宙层面需要 `box`/`cap` 这样的引入和消去形式，也为后续读 `std.Univalence` 的 `equiv_contr`、`equiv_j` 做准备。

## 先建立直觉

先把 `A ≡ B` 想成一条从类型 `A` 走到类型 `B` 的线。线上的每个点 `i` 都是一个类型；从 `A` 出发的一个元素 `a`，沿这条线被 `coe` 搬到 `B` 里的某个元素。

V type 给这条线加了一个“桥”的结构：它记住从 `A` 到 `B` 的等价 `e`，并在每个中间坐标 `i` 处放一个类型 `V i A B e`。

```
        i = 0                         i = 1
        V 0 A B e  ─── V i A B e ───  V 1 A B e
            │              │              │
            =              │              =
            A              │              B
            │              │              │
            u              vin i u v      v
            │              │              │
        e.0 u  ─────── vproj i ... ────  v

  V 0 A B e 定义上等于 A
  V 1 A B e 定义上等于 B
  vin 在 i = 0 处是 u，在 i = 1 处是 v
  vproj 在 i = 0 处是 e.0 u，在 i = 1 处是 v
```

`std.Univalence` 里的 `ua` 定义摘录（标准库源码，不是独立可检查文件）：

```text
abbrev pub ua : {A B : Type ℓ} → A ≃ B → A ≡ B
ua {A = A} {B = B} e = λ i. V i A B e
```

`ua e` 就是这条线 `λ i. V i A B e`。`transport (ua e) a` 是 `coe 0 1 (i. ua e i) a`：从 `A` 端走到 `B` 端。由于 `V` 的端点和 `vin` 的边界规则，这个 `coe` 在 `0 → 1` 上会计算出 `e.0 a`，在 `1 → 0` 上会计算出 `e.1 b` 的纤维中心的第一分量。

注意这里的“计算出”有一个精度问题：在变量类型上，`coe` 沿常量类型线不会定义归约成原值，这就是 AnTT 的 **no regularity**。所以 `ua-β` 是路径：

```text
transport (ua e) a ≡ e.0 a
```

而不是 `transport (ua e) a` 与 `e.0 a` 的定义相等。`std.Univalence` 把这条路径命名为 `ua-β`。

## 例 1：从 `Iso` 到 `ua`，让 transport 真的算

先看一个完整文件。它用 `ℤ` 上的后继等价构造 `ua`，再检查正向、反向运输和 V 类型上的投影。

```antt
from std.Equiv use Iso, iso_to_equiv, ◌≃◌
from std.Int use ℤ, pos, suc_ℤ, pred_ℤ, suc-pred, pred-suc
from std.Path use refl, transport, transport⁻¹, ◌≡◌
from std.Univalence use ua, ua-β

abbrev suc_iso : Iso ℤ ℤ
suc_iso = record { fun = suc_ℤ; inv = pred_ℤ; rinv = suc-pred; linv = pred-suc }

abbrev suc_equiv : ℤ ≃ ℤ
suc_equiv = iso_to_equiv suc_iso

abbrev ua_suc : ℤ ≡ ℤ
ua_suc = ua suc_equiv

ua_forward : transport ua_suc (pos 3) ≡ pos 4
unfolding transport
ua_forward = refl

ua_backward : transport⁻¹ ua_suc (pos 4) ≡ pos 3
unfolding transport⁻¹
ua_backward = refl

ua_suc_beta : (z : ℤ) → transport ua_suc z ≡ suc_ℤ z
ua_suc_beta z = ua-β suc_equiv z

v_center : (i : 𝕀) → V i ℤ ℤ suc_equiv
v_center i = vin i (pos 0) (pos 1)

v_forward : (i : 𝕀) → vproj i (v_center i) suc_equiv ≡ pos 1
unfolding v_center
v_forward i = refl
```

运行：

```sh
antt check --no-cache src/Ch15.antt
```

本机输出：

```
src/Ch15.antt: 8 declaration(s) admitted, 0 rejected, 0 with holes
```

查看 `ua_suc` 的类型：

```sh
antt type --no-cache src/Ch15.antt ua_suc
```

```
ℤ ≡ ℤ
```

逐条读这个文件：

- `suc_iso` 是一个 `Iso`：函数是 `suc_ℤ`，逆是 `pred_ℤ`，两个往返证明是 `suc-pred` 和 `pred-suc`。
- `iso_to_equiv` 把 `Iso` 变成 `A ≃ B`。`std.Equiv` 里的等价是“函数 + 每个纤维可缩”：`IsEquiv f = (b : B) → IsContr (Fiber f b)`，`Fiber f b = (a : A) × f a ≡ b`。
- `ua_suc` 是 `ua suc_equiv`，也就是 `λ i. V i ℤ ℤ suc_equiv`。
- `ua_forward` 证明 `transport ua_suc (pos 3) ≡ pos 4`。`transport` 是 `coe 0 1 (i. ua_suc i)`；沿 V 线走到 `1` 端后，`V 1 ℤ ℤ suc_equiv` 定义上等于 `ℤ`，`vin` 的边界给出 `suc_ℤ (pos 3)`，在 `ℤ` 上常量 `coe` 又归约掉。`unfolding transport` 打开默认 opaque 的 `transport`，于是 `refl` 能看到 `pos 4`。
- `ua_backward` 走 `1 → 0`，落到纤维中心。对 `iso_to_equiv` 来说，逆函数就是 `Iso.inv`，所以 `pos 4` 回到 `pos 3`。
- `ua_suc_beta` 不是直接写 `refl`，而是调用 `ua-β`。`ua-β` 的类型是 `(e : A ≃ B) (a : A) → transport (ua e) a ≡ e.0 a`，它是一条路径；在 `ℤ` 上这条路径的端点能计算到同一个数，但定理本身仍然是路径。
- `v_center` 是 `V i ℤ ℤ suc_equiv` 上的一条线。`vin i (pos 0) (pos 1)` 在 `i = 0` 处是 `pos 0`，在 `i = 1` 处是 `pos 1`，并且 `pos 1` 必须等于 `suc_ℤ (pos 0)`，这里成立。
- `v_forward` 在变量 `i` 上做 `vproj`。`vproj i (vin i a b) e` 的 β 规则直接给出 `b = pos 1`，所以 `refl` 成立。这里需要 `unfolding v_center`，因为 `v_center` 是普通定义，默认不展开。

## 例 2：V 的端点计算

V 类型最有用的事实是端点计算：`V 0 A B e` 定义上等于 `A`，`V 1 A B e` 定义上等于 `B`。下面这个文件检查端点类型和 `vin` 在端点的值。

```antt
from std.Equiv use Iso, iso_to_equiv, ◌≃◌
from std.Int use ℤ, pos, suc_ℤ, pred_ℤ, suc-pred, pred-suc
from std.Path use refl, ◌≡◌

abbrev suc_iso : Iso ℤ ℤ
suc_iso = record { fun = suc_ℤ; inv = pred_ℤ; rinv = suc-pred; linv = pred-suc }

abbrev suc_equiv : ℤ ≃ ℤ
suc_equiv = iso_to_equiv suc_iso

v_center : (i : 𝕀) → V i ℤ ℤ suc_equiv
v_center i = vin i (pos 0) (pos 1)

v_zero : V 0 ℤ ℤ suc_equiv ≡ ℤ
v_zero = refl

v_center_zero : v_center 0 ≡ pos 0
unfolding v_center
v_center_zero = refl
```

运行：

```sh
antt check --no-cache src/Ch15v.antt
```

本机输出：

```
src/Ch15v.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes
```

`v_zero` 是 `refl`，因为 `V 0 ℤ ℤ suc_equiv` 的计算结果就是 `ℤ`。`v_center_zero` 也是 `refl`，因为 `v_center` 展开后是 `vin 0 (pos 0) (pos 1)`，而 `vin` 在 `r = 0` 处等于第一个参数 `pos 0`。这两个事实解释了为什么 `V` 是一条真正的类型线：端点不是靠公理声明的，而是由形成规则直接计算出来。

反过来，`V 1 ℤ ℤ suc_equiv` 也定义上等于 `ℤ`，但 `vin 1` 的第一个参数 `u` 站在 `r = 0` 的死面上，检查器不会把它当成活的前提。理解这一点，才能读懂下面 `vproj` 在端点失败的原因。

## 例 3：formal composite types：宇宙上的 `hcom`

`hcom` 在普通类型里是组合一个元素。把 `hcom` 用在 `Type 0` 上时，结果不再是一个元素，而是一个**类型**。内核把这叫作 formal composite type：它不会像普通 `hcom` 那样归约成 cap 或 tube，而是保留 cap、tube 和面，等待 `coe`、`hcom` 或面计算来消去。

下面的文件构造一个最简单的 formal composite type `Comp`，并检查 `box` 的 cap 投影和 `j = 0` 面上的计算。

```antt
from std.Path use refl, ◌≡◌

abbrev Comp : (A B : Type 0) (P : A ≡ B) (j : 𝕀) → Type 0
Comp A B P j = hcom 0 1 A [ j = 0 ↦ z. P z ]

comp_face : (A B : Type 0) (P : A ≡ B) → Comp A B P 0 ≡ B
comp_face A B P = refl

abbrev box_in : (A B : Type 0) (P : A ≡ B) (j : 𝕀) (b : B) → Comp A B P j
box_in A B P j b = ([ j = 0 ↦ b ], coe 1 0 (z. P z) b)

cap_of : (A B : Type 0) (P : A ≡ B) (j : 𝕀) → Comp A B P j → A
cap_of A B P j t = cap t

cap_beta : (A B : Type 0) (P : A ≡ B) (j : 𝕀) (b : B)
    → cap_of A B P j (box_in A B P j b) ≡ coe 1 0 (z. P z) b
unfolding cap_of
cap_beta A B P j b = refl

box_face : (A B : Type 0) (P : A ≡ B) (b : B) → box_in A B P 0 b ≡ b
box_face A B P b = refl
```

运行：

```sh
antt check --no-cache src/Ch15f.antt
```

本机输出：

```
src/Ch15f.antt: 6 declaration(s) admitted, 0 rejected, 0 with holes
```

逐条解释：

- `Comp A B P j = hcom 0 1 A [ j = 0 ↦ z. P z ]`。这里 `hcom` 的类型是 `Type 0`，所以 `A` 是 cap 类型，`z. P z` 是 tube。`j` 是外部维度；当 `j = 0` 时，面成立，`Comp A B P 0` 取 tube 在远端 `1` 的值，也就是 `P 1 = B`。所以 `comp_face` 是 `refl`。
- `box_in` 是 `Comp A B P j` 的元素。表面语法把 `box` 写成一对 `([ 面 ↦ 侧边 ], cap)`：侧边在 `j = 0` 处是 `b : B`，cap 在 `A` 里，必须是 `coe 1 0 (z. P z) b`，这样从 cap 沿 `P` 正向 coercion 到 `B` 才能与侧边一致。
- `cap` 是 formal composite 的消去：`cap t` 取出 cap 分量，类型是 `A`。内核里写作 `cap r s A ⟨φ ↦ i. B⟩ t`，会携带 composite 的 tube 数据；表面语法只写 `cap t`，因为类型已经由 `Comp` 给出。
- `cap_beta` 说 `cap` 作用在 `box_in` 上等于 box 的 cap 分量。`cap` 的 β 规则是定义计算，所以展开 `cap_of` 后 `refl` 成立。
- `box_face` 说在 `j = 0` 上，`box_in` 计算为侧边 `b`。这是 box 的面计算规则，和 `hcom` 在面成立时取 tube 值是同一件事。
- `Comp` 和 `box_in` 写成 `abbrev`，因为它们的类型要在签名和后续声明里计算；`cap_of` 是普通定义，所以 `cap_beta` 需要 `unfolding cap_of`。

formal composite type 的意义在于：`hcom` 在宇宙上不能随便归约成 cap，否则 `V` 和 univalence 的类型线就没有稳定的中间类型。它把“类型的组合”保留成一种可检查、可投影、可在面上计算的结构。

## 例 4：失败与边界

下面三个失败分别对应三种常见误解。每个文件都可以单独放进 `src/`，并在 `src/Lib.antt` 里写对应的 `mod` 行。

### 4.1 `ua` 需要等价，不是任意函数

```antt
from std.Int use ℤ, pos
from std.Path use ◌≡◌
from std.Univalence use ua

bad_ua : ℤ ≡ ℤ
bad_ua = ua (λ z. pos 0)
```

运行 `antt check --no-cache src/Bad15.antt`，本机输出：

```
src/Bad15.antt:6:16: ExpectedFunctionType: in `bad_ua`: this λ is checked against `◌≃◌ {?ℓ1, ?ℓ1} ?0 ?1`, which is not a function or extension (path) type
  here `?0` is the implicit argument {A} of `ua` (introduced at 6:10), `?1` is the implicit argument {B} of `ua` (introduced at 6:10), `?ℓ1` is the level argument {ℓ} of `ua` (introduced at 6:10)
  (to paste this, add: from std.Equiv use ◌≃◌)
src/Bad15.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
```

`ua` 的参数类型是 `A ≃ B`，不是 `A → B`。`A ≃ B` 是 `(f : A → B) × IsEquiv f`，也就是函数加上每个纤维可缩的证明。一个任意函数没有逆和纤维收缩，不能直接变成类型路径。

### 4.2 常量类型线上的 `coe` 不是 `refl`

```antt
from std.Path use refl, ◌≡◌

coe_const : (A : Type 0) (a : A) → coe 0 1 (_. A) a ≡ a
coe_const A a = refl
```

本机输出：

```
src/Bad15b.antt:4:17: TypeMismatch: in `coe_const`: expected type `coe 0 1 (x. A) a ≡ a`, but this has type `◌≡◌ {A = A} (coe 0 1 (x. A) a) (coe 0 1 (x. A) a)`
  computed as far as they go, the two types are `Path A (coe 0 1 (x. A) a) a` (expected) and `Path A (coe 0 1 (x. A) a) (coe 0 1 (x. A) a)` (found)
src/Bad15b.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
```

AnTT 没有 regularity。`coe 0 1 (_. A) a` 在变量类型 `A` 上是一个中性项，不会定义归约成 `a`。要证明它等于 `a`，需要写路径，例如 `λ j. coe j 1 (_. A) a`，或者使用 `std.Path` 里的 `transport_refl`。在封闭数据类型（如 `ℤ`）上常量 `coe` 才会直接归约，这也是 `ua_forward` 能在 `ℤ` 上用 `refl` 的原因。

### 4.3 `vproj` 不能在 V 的端点调用

```antt
from std.Equiv use Iso, iso_to_equiv, ◌≃◌
from std.Int use ℤ, pos, suc_ℤ, pred_ℤ, suc-pred, pred-suc
from std.Path use ◌≡◌

abbrev suc_iso : Iso ℤ ℤ
suc_iso = record { fun = suc_ℤ; inv = pred_ℤ; rinv = suc-pred; linv = pred-suc }
abbrev suc_equiv : ℤ ≃ ℤ
suc_equiv = iso_to_equiv suc_iso
abbrev v_center : (i : 𝕀) → V i ℤ ℤ suc_equiv
v_center i = vin i (pos 0) (pos 1)

bad_proj : vproj 0 (v_center 0) suc_equiv ≡ pos 0
bad_proj = refl
```

本机输出：

```
src/Bad15d.antt:12:21: TypeMismatch: `vproj` projects from an element of a V type, but this has type `ℤ` (in `bad_proj`)
src/Bad15d.antt: 3 declaration(s) admitted, 1 rejected, 0 with holes
```

在 `i = 0` 处，`V 0 ℤ ℤ suc_equiv` 已经计算成 `ℤ`，`v_center 0` 也已经计算成 `pos 0`。此时没有 V 类型可供 `vproj` 投影，所以 `vproj 0 ...` 被拒绝。要在变量维度上投影，写 `vproj i (v_center i) suc_equiv`；要在端点取值，直接用端点计算的结果。

## 底层机制：elaborator 与内核

### `V`、`vin`、`vproj` 的类型规则

V 类型的形成规则是：

```
r : 𝕀    r = 0 ⊢ A : Type ℓ    B : Type ℓ    r = 0 ⊢ e : Equiv A B
─────────────────────────────────────────────────────────────────────
V r A B e : Type ℓ        r = 0 ⊢ V r A B e ≡ A        r = 1 ⊢ V r A B e ≡ B
```

`vin` 的规则要求 `u : A`、`v : B`，并且在 `r = 0` 面上 `e.fun u ≡ v`。下面写内核形式 `vin r A B e u v`；表面语法在类型已知时写 `vin r u v`：

```
V r A B e : Type ℓ    r = 0 ⊢ u : A    v : B [ r = 0 ↦ e.fun u ]
──────────────────────────────────────────────────────────────────
vin r A B e u v : V r A B e
```

`vproj` 的规则返回 `B`，并在面上给出 `e.fun t` 或 `t`。下面写内核形式 `vproj r A B e t`；表面语法写 `vproj r t e`：

```
V r A B e : Type ℓ    t : V r A B e
──────────────────────────────────────
vproj r A B e t : B [ r = 0 ↦ e.fun t | r = 1 ↦ t ]
```

还有 β 和 η：

```
vproj r A B e (vin r A B e u v) ≡ v
t ≡ vin r A B e (t|_{r=0}) (vproj r A B e t)
```

内核里的 `vin` 和 `box` 都携带类型数据：`vin r A B e u v` 带 `A`、`B`、`e`，`box` 带 cap 类型和每条 tube 的类型线。原因是它们在端点或面成立时可能退化，但检查器仍然要检查所有在替换后可能活过来的前提。`vin` 是引入形式，按期望类型检查，不能被推断；`vproj` 是消去形式，可以推断。于是 `vin` 出现在应用头部或投影头部时，需要 `the` 或带类型的 `let` 来提供类型。

### `coe` 沿 V 和 formal composite 如何工作

`coe` 沿 V 线分两种情况：沿 V 的维度走（`along`）和跨过 V 线走（`across`）。内核把这两条规则写成 checked prelude term，求值器在遇到 V 的 `coe` redex 时把规则应用到维度、类型、等价和元素上。`hcom` 在 V 上同样由 prelude term 给出。

`hcom` 在 formal composite type 上也是 prelude term：它把 cap 和 tube 在远端类型和 cap 类型里分别组合，再重新 `box` 起来。`coe` 在 formal composite 上不同：类型线是 `x. hcom s s' (Type ℓ) ⟨φ ↦ z. B⟩ A`，而 `φ` 可以依赖 `x`；规则需要 `φ(r)`、`φ(r')` 和 `∀x.φ(x)`。AnTT 没有把这条规则写成闭的 checked term，而是在求值器里用手写语义函数实现，并延迟子 composite，只构造当前计算真正到达的面。这样做是为了避免引入一条线性的 cofibration 抽象和新的可信代码。

### 为什么 univalence 不是 axiom

`std.Univalence` 里的关键定义（源码摘录，不是独立可检查文件）：

```text
abbrev pub ua : {A B : Type ℓ} → A ≃ B → A ≡ B
ua {A = A} {B = B} e = λ i. V i A B e

unfoldable pub ua-β : {A B : Type ℓ} (e : A ≃ B) (a : A) → transport (ua e) a ≡ e.0 a
unfolding transport
ua-β {B = B} e a = λ j. coe j 1 (_. B) (e.0 a)
```

`ua` 是 `abbrev`，`ua-β` 是 `unfoldable`，它们的体都是合法的 AnTT 项。`path_to_equiv p` 用 `transport p` 和 `is_equiv_transport p` 把路径变成等价；`univalence_iso` 证明 `ua` 和 `path_to_equiv` 互逆；`univalence = iso_to_equiv univalence_iso` 的类型是 `(A ≡ B) ≃ (A ≃ B)`。这些都不是 `axiom`。

用 `antt report` 可以直接检查信任基。运行：

```sh
antt report --no-cache src/Ch15.antt
```

输出里的 `trust` 段是：

```json
{
  "assumed": [],
  "clean": true,
  "native_extensions": [],
  "on_trust": [],
  "on_trust_elsewhere": 0
}
```

`assumed` 为空，`clean` 为 `true`。这说明本文件没有依赖未证明的 axiom；`std.Univalence` 里的 univalence 是通过 `V`、`coe`、`hcom` 和库里的路径证明构造出来的。

## 对比与取舍

| 方案 | 表示 | 计算内容 | 代价 |
| --- | --- | --- | --- |
| 公理式 univalence | `ua : A ≃ B → A ≡ B` 作为 axiom，`ua-β` 也作为 axiom | 无，`transport (ua e) a` 不归约 | 信任基增加；不能从计算得到证明；与 AnTT 的“无 postulate”方向冲突 |
| V types（AnTT） | `ua e = λ i. V i A B e` | 沿 V 的 `coe` 在端点计算；`ua-β` 是路径 | 没有 regularity；`ua-β` 不能写成 `refl`；`vin`/`vproj` 携带类型数据；V 只覆盖单面，不是完整 Glue |
| Glue（ABCFHL / Cubical Agda 路线） | 一般 cofibration 上的 Glue type | 支持更一般的等价扩展；文献里有规范化与可判定性结果 | 规则和类型 former 更多；AnTT 当前库没有采用这条路线 |
| 直接使用 `transport` | `transport p a` | 依赖路径 `p` 的具体形式 | 需要先有类型路径；不能从任意等价自动得到路径 |

取舍的核心是“把 univalence 放进计算规则”还是“把 univalence 放进公理”。AnTT 选择前者：`ua` 有计算内容，`transport` 能沿等价走，`antt report` 能显示没有 axiom。代价是 no regularity 和更复杂的 `coe`/`hcom` 规则；这些代价换来的是内核可以检查 univalence 的计算行为，而不是把它当成黑盒。

## 踩雷集锦

1. **错误直觉**：univalence 一定是 axiom，`ua` 只是一个不展开的常量。  
   **正确认识**：AnTT 的 `ua` 是 `λ i. V i A B e`，`univalence` 是 `std.Univalence` 里的定义；`antt report` 的 `trust.assumed` 为空。

2. **错误直觉**：`transport (ua e) a` 定义上等于 `e.0 a`。  
   **正确认识**：在变量类型上不是。`ua-β` 是一条路径 `transport (ua e) a ≡ e.0 a`，因为 `coe` 沿常量类型线没有 regularity。在 `ℤ` 这样的封闭数据类型上，常量 `coe` 归约掉，具体实例可以用 `refl`。

3. **错误直觉**：`vproj` 在 `i = 0` 和 `i = 1` 也能用。  
   **正确认识**：端点处 `V` 已经计算成 `A` 或 `B`，没有 V 类型可供投影；`vproj` 只在 V 类型仍然存在时使用。要在端点取值，用 `vin` 的边界计算。

4. **错误直觉**：`vin` 可以像普通构造子一样被推断。  
   **正确认识**：`vin` 是引入形式，按期望类型检查，不能推断。把它放在应用头部、投影头部或 `@` 前面时，需要 `the` 或带类型的 `let` 提供类型。

5. **错误直觉**：`coe 0 1 (_. A) a` 沿常量类型线，所以定义上等于 `a`。  
   **正确认识**：在变量 `A` 上不是。`Bad15b` 的 `TypeMismatch` 说明 `coe` 卡在中性项；要证明相等，写 `λ j. coe j 1 (_. A) a` 或使用库里的 `transport_refl`。

6. **错误直觉**：formal composite type 就是普通的 `hcom` 元素。  
   **正确认识**：`hcom` 在 `Type ℓ` 上形成类型，不会归约成 cap；元素是 box，表面写成 `([ 面 ↦ 侧边 ], cap)`，用 `cap` 取 cap。`Comp` 和 `box_in` 展示了这一点。

## 进阶：再往深一层

### 路径 over `ua e`

`std.Univalence` 还提供 `ua-glue_path` 和 `ua-unglue_path`：它们把“在 V 线上从 `a` 到 `b` 的依赖路径”与“在 `B` 里从 `e.0 a` 到 `b` 的普通路径”互相转换。

```antt
from std.Equiv use Iso, iso_to_equiv, ◌≃◌
from std.Int use ℤ, pos, suc_ℤ, pred_ℤ, suc-pred, pred-suc
from std.Path use PathP, refl, ◌≡◌
from std.Univalence use ua, ua-glue_path, ua-unglue_path

abbrev suc_iso : Iso ℤ ℤ
suc_iso = record { fun = suc_ℤ; inv = pred_ℤ; rinv = suc-pred; linv = pred-suc }

abbrev suc_equiv : ℤ ≃ ℤ
suc_equiv = iso_to_equiv suc_iso

abbrev ua_suc : ℤ ≡ ℤ
ua_suc = ua suc_equiv

glue_path : PathP (λ i. ua_suc i) (pos 0) (pos 1)
glue_path = ua-glue_path suc_equiv (refl {a = pos 1})

unglue_path : suc_ℤ (pos 0) ≡ pos 1
unglue_path = ua-unglue_path suc_equiv glue_path
```

运行：

```sh
antt check --no-cache src/Ch15g.antt
```

本机输出：

```
src/Ch15g.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes
```

`ua-glue_path e p` 用 `vin i a (p i)` 构造依赖路径；`ua-unglue_path e q` 用 `vproj i (q i) e` 读回 `e.0 a ≡ b`。两个方向在 `std.Univalence` 里组成 `ua_path_p_iso`，往返是 `refl`。这比先用 `PathP-Iso-Path` 转成 `coe 0 1 ...` 更直接，因为余定义域直接提到 `e.0 a`。

### `equiv_contr` 与 `equiv_j`

`std.Univalence` 的 `equiv_contr B : IsContr ((A : Type ℓ) × (A ≃ B))` 说：所有以 `B` 为目标的等价，中心是 `(B, id_equiv B)`，整个类型可缩。它的收缩路径在 `i` 处使用 `V i A B e` 和 `vproj`。由此得到等价归纳 `equiv_j`：要证明 `P A e` 对所有 `e : A ≃ B` 成立，只要证明 `P B (id_equiv B)`。

`ua-id_equiv`、`ua-path_to_equiv`、`ua-comp_equiv`、`ua-inv_equiv` 分别给出 `ua` 对恒等、`path_to_equiv` 的互逆、复合、反转的规律。读这些定理时，先抓住两个事实：`ua` 是 `V` 线，`path_to_equiv` 的函数就是 `transport`。剩下的证明是在路径代数和 `equiv_eq` 上做计算。

### formal composite 的 `coe` 为什么手写

`hcom` 在 formal composite 上可以写成 prelude term，因为它的规则不需要抽象一条线性的 cofibration。`coe` 在 formal composite 上需要处理 `φ(r)`、`φ(r')` 和 `∀x.φ(x)`，而 AnTT 的 cofibration 语言没有把 `𝕀 → 𝔽` 作为项；这条规则因此由求值器的手写语义函数实现。读 `docs/kernel/universe.md` 的 “The two Kan rules at a formal composite type” 可以看到 `P`、`Q`、`H̃` 等中间量怎样构造；第一次读可以只看规则形状和“为什么不能直接写成闭项”。

## 动手练习

1. **删掉 `unfolding transport`**：在 `Ch15.antt` 里删掉 `ua_forward` 的 `unfolding transport`，运行 plain check。记录 `TypeMismatch` 的两边，再恢复。
2. **端点 `vproj`**：把 `v_forward` 改成 `vproj 0 (v_center 0) suc_equiv ≡ pos 0`，运行 check，解释为什么 `vproj` 被拒绝。再改回变量 `i`。
3. **`ua-β⁻¹`**：从 `std.Univalence` 导入 `ua-β⁻¹`，证明 `(b : ℤ) → transport⁻¹ ua_suc b ≡ pred_ℤ b`。提示：对 `suc_equiv` 来说，`(e.1 b).0.0` 就是 `pred_ℤ b`。
4. **改 formal composite 的面**：把 `Comp` 的 `j = 0` 改成 `j = 1`，观察 `comp_face` 和 `box_face` 哪些还能是 `refl`，哪些需要改面或改类型。
5. **信任基检查**：运行 `antt report --no-cache src/Ch15.antt`，找出 `trust.assumed`、`trust.clean`、`trust.on_trust` 三个字段；再把 `ua` 换成你自己写的 `axiom` 做对照，观察 `verdict` 和 `trust` 的变化。

## 本章重点整理

- `std.Equiv` 把等价定义为函数加每个纤维可缩；`Iso` 是函数、逆和两个往返证明，`iso_to_equiv` 把 `Iso` 变成 `A ≃ B`。
- `ua e` 是 `λ i. V i A B e`；`V 0 A B e` 定义上等于 `A`，`V 1 A B e` 定义上等于 `B`。
- `vin r A B e u v` 在 `r = 0` 处是 `u`，在 `r = 1` 处是 `v`，且在 `r = 0` 面上要求 `e.fun u ≡ v`。
- `vproj r t e` 在 `r = 0` 处是 `e.0 t`，在 `r = 1` 处是 `t`；`vproj r (vin r ... u v) e ≡ v`。
- `transport (ua e) a` 沿 V 线计算到 `e.0 a`，反向计算到纤维中心；`ua-β` 是路径，不是定义相等。
- 没有 regularity：`coe 0 1 (_. A) a` 在变量 `A` 上不定义归约成 `a`；`ua-β` 因此不能写成 `refl`。
- `hcom` 在 `Type ℓ` 上形成 formal composite type；元素是 box，表面写作 `([ 面 ↦ 侧边 ], cap)`，用 `cap` 取 cap。
- `std.Univalence` 的 `ua`、`univalence` 是定义，不是 axiom；`antt report` 的 `trust.assumed` 为空。

## 自我检核

- [ ] 能写出 `Fiber`、`IsContr`、`IsEquiv`、`A ≃ B` 的定义，并解释为什么 `ua` 的参数是等价而不是任意函数。
- [ ] 能写出 `V`、`vin`、`vproj` 的类型规则和端点计算。
- [ ] 能解释 `ua_forward` 和 `ua_backward` 分别沿 `V` 的哪个方向走，为什么 `ℤ` 上能用 `refl`。
- [ ] 能解释 `ua-β` 为什么是路径而不是定义相等，以及 no regularity 在其中起什么作用。
- [ ] 能解释 `Bad15` 的 `ExpectedFunctionType` 与 `Bad15b`、`Bad15d` 的 `TypeMismatch` 分别对应哪种误解。
- [ ] 能解释 formal composite type 的元素为什么是 box，`cap` 和 `box_face` 分别计算什么。
- [ ] 能说出 `std.Univalence` 里 `path_to_equiv`、`equiv_contr`、`equiv_j`、`univalence` 各自的作用。
- [ ] 能用 `antt report` 检查一个文件是否依赖 axiom。

## 延伸阅读

- **[AnTT `docs/kernel/universe.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/universe.md)** — 读 “V types”“Formal composite types”“The equivalence structure” 三节，重点看 `V`/`vin`/`vproj` 的规则、`box`/`cap` 的 Kan 规则，以及 `coe` 在 formal composite 上为什么由手写语义函数实现。学内核怎样把 univalence 的计算内容放进规则；前提：本章例 1–3。
- **[AnTT `docs/primer-cubes.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-cubes.md)** — 读 “The forms” 里的 Univalence 条目和 “Printed is not written”；学 `V`、`vin`、`vproj` 的源语言拼写、端点行为，以及打印时为什么会出现带类型的 `let`。前提：Ch 12 的扩展类型和 Ch 13 的 `hcom`/`coe`。
- **[AnTT `lib/src/Univalence.antt`](https://github.com/anthropics/rattle/blob/main/antt/lib/src/Univalence.antt)** — 读 `ua`、`ua-β`、`path_to_equiv`、`equiv_contr`、`equiv_j`、`univalence` 的定义；学 univalence 怎样由 V 类型和库里的路径证明构造，以及 `ua` 和 `path_to_equiv` 的互逆。前提：本章的 `ua`/`V` 直觉。
- **[Angiuli et al., *Syntax and models of Cartesian cubical type theory*](https://www.cambridge.org/core/journals/mathematical-structures-in-computer-science/article/syntax-and-models-of-cartesian-cubical-type-theory/01B9E98DF997F0861E4BA13A34B72A7D)** — 读 §2 的 Kan 操作和 §3 的模型，重点看 Cartesian 立方体为什么没有 regularity、`V` 和 formal composite 怎样支持 univalence。前提：本章的规则；第一次读可以跳过模型细节，只看语法和等式。
- **[HoTT Book, Chapter 2](https://homotopytypetheory.org/book/)** — 读 §2.1–2.4 和 §2.9–2.11，学路径、运输、等价和 univalence 的数学直觉；再对照本章的 `ua`、`V` 和 `ua-β`。前提：Ch 10 的路径类型。

本章把等价、V 类型和 formal composite 接在一起，说明了 univalence 为什么能在 AnTT 里计算。下一章用 HIT、路径构造子和商类型做一个完整的 `Bag` 练习，把这里的路径、方块和 `unfolding` 用到实际证明里。

→ [Practice C：Bag、商类型与路径证明](./practice-c-bag-quotient.md)
