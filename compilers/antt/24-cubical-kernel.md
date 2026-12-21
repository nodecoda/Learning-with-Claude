# Ch 24 — 立方内核

> **目标**：理解 AnTT 内核里的立方规则：区间、cofibration、face、partial element、`hcom`、`coe`、`com`、V types、composite types，以及 data/record 的 Kan 规则；能判断一个立方操作何时计算、何时卡住，并能从 `antt nf` 与 `antt print` 观察结果。
>
> **环境**：本章使用 `antt 0.0.0`（build `src-84206f36…bid-9a1a274a…`）与 `rustc 1.99.0-nightly (d453bdd8f 2026-08-14)`。示例项目位于 `/tmp/antt-agent-f/cube-doc`、`/tmp/antt-agent-f/cubebad`、`/tmp/antt-agent-f/recproj` 与 `/tmp/antt-agent-f/vproj`。

## 为什么需要立方内核

AnTT 是 predicative Cartesian cubical type theory 的证明助手。它的类型论不是 Martin-Löf 类型论加一个等式类型，而是把“区间”“face”“部分元素”“Kan 操作”放进核心演算：路径是定义在区间 `𝕀` 上的函数，`hcom` 做同质复合，`coe` 做沿类型族的 coercion，`com` 把二者组合起来。理解这些操作何时计算，才能读懂路径证明、HIT、univalence 和 `antt nf` 的输出。

历史背景是：AnTT 采用 cooltt 的 cofibration 与 extension types、V types、Cavallo–Harper 的 indexed HIT，并把 Kan 规则写进内核。它借鉴了 ABCFHL、Sterling–Angiuli、redtt、cooltt、cctt 和 Angiuli 的工作，但在一些地方做了自己的取舍：`com` 不是 raw term；`coe` 沿常值类型线不是恒等；`hcom` 空 tube 不等于 cap；V type 的 `coe` 用统一规则而不是按端点分情况。`docs/kernel/theory.md:563-567` 与 `docs/kernel/theory-universe.md:206-209` 记录了这些差异。

读立方内核时，先分清两个问题：

1. 这个操作在**什么类型上**？类型是 Π、record、extension type、V、composite、data，还是 stuck neutral？
2. 这个操作在**什么 face/端点**上？`r = s`、`r = 0`、`r = 1`、tube face 是否成立，决定它是否计算。

## 先建立直觉

把区间想成一条只有两个端点和变量的线：`r ::= 0 | 1 | i`。没有 `∧`/`∨`/反转作为区间运算；`∧`/`∨` 属于 cofibration 语言，不是维度运算。face 是 `r = s` 这样的等式；多个 face 用 `∧`、`∨` 组合。一个“系统”是若干 face 到项的映射，只在 face 成立的地方有定义。

`hcom r s A [φ ↦ z. t] a` 可以想成：在类型 `A` 上，从端点 `r` 走到 `s`，起点是 cap `a`，沿 tube `φ` 给出边界。`coe r s (i. A) a` 是沿类型线 `A` 从 `r` 到 `s` 搬运 `a`。`com` 是 `hcom` 与 `coe` 的组合：先沿类型线把 cap 与 tube 搬运到 `s`，再在目标类型做 `hcom`。

```
interval r,s ::= 0 | 1 | i
cofibration φ ::= r = s | φ ∧ ψ | φ ∨ ψ | ⊥ | ⊤ | α | Υ c

hcom r s A [ φ₁ ↦ z.t₁ | ... ] a
  ├─ r = s                 → a
  ├─ φᵢ 在当前上下文成立   → 对应 tube 在 s 的值
  ├─ A 是 Π / record / Ext / V / data / Type ...
  │    → 按类型 former 的规则展开
  └─ A 是 neutral          → 卡住（stuck）

coe r s (i. A) a
  ├─ r = s                 → a
  ├─ A 是 closed data      → 恒等（closed-sort rule）
  ├─ A 是 Π / record / Ext / V / composite / data ...
  │    → 按 former 规则展开
  └─ A 是 neutral          → 卡住
```

这张图不是完整规则，只是阅读顺序。真正的实现里，`compute_hcom` 和 `compute_coe` 先看端点与 face，再按 `A` 的 head form 分派；`kan.rs` 里的规则文本与 `cube.rs` 的求值器共同完成计算。

## 例子一：`hcom`/`coe` 的计算与卡住

在 `/tmp/antt-agent-f/cube-doc` 中，`src/Lib.antt` 是：

```antt
from std.Nat use ℕ
from std.Path use refl, ◌≡◌

then {ℓ} : {A : Type ℓ} {a b c : A} → a ≡ b → b ≡ c → a ≡ c
then {a = a} p q = λ i. hcom 0 1 (p i) [ i = 0 ↦ _. a | i = 1 ↦ k. q k ]

hcom_same {ℓ} : {A : Type ℓ} (a : A) → hcom 0 0 a [ ] ≡ a
hcom_same a = refl

hcom_dead {ℓ} : {A : Type ℓ} (a : A) → hcom 0 1 a [ 0 = 1 ↦ _. a ] ≡ hcom 0 1 a [ ]
hcom_dead a = refl

hcom_stuck {ℓ} : (A : Type ℓ) (a : A) → A
hcom_stuck A a = hcom 0 1 a [ ]

move {ℓ} : (A : 𝕀 → Type ℓ) → A 0 → A 1
move A a = coe 0 1 (k. A k) a

coe_same {ℓ} : (A : 𝕀 → Type ℓ) (r : 𝕀) (a : A r) → coe r r (k. A k) a ≡ a
coe_same A r a = refl

still_ℕ : (n : ℕ) → coe 0 1 (_. ℕ) n ≡ n
still_ℕ n = refl

coe_stuck {ℓ} : (A : 𝕀 → Type ℓ) (a : A 0) → A 1
coe_stuck A a = coe 0 1 (k. A k) a

carry {ℓ} : (A : 𝕀 → Type ℓ) {a b : A 0} → a ≡ b → move A a ≡ move A b
unfolding move
carry A {a = a} {b = b} p =
    λ i. com 0 1 (k. A k) (p i) [ i = 0 ↦ k. coe 0 k (m. A m) a | i = 1 ↦ k. coe 0 k (m. A m) b ]
```

运行 `antt check src` 得到：

```text
src/Lib.antt:10:64: note: this stands under a face or hypothesis that can never hold here (it reads `0 = 1`), so it is not checked or used: the empty system `[ ]` stands for it. (in `hcom_dead`)
  To be rid of this note, write `[ ]` instead, or, if this is the body of a tube or of a system's component, delete that tube or component
src/Lib.antt: 9 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `cube_doc`: 1 module(s), 9 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 9 declaration(s) admitted, 0 not, in 0.31 s
```

`hcom_dead` 触发了一条 note：`0 = 1` 是不可能成立的 face，因此那条 tube 不被检查，系统按空系统处理。这个 note 不是错误，而是 dead position 的直接表现。

现在观察“卡住”的边界。运行：

```sh
ANTT_CACHE_DIR=/tmp/antt-agent-f/cube-doc/cache antt nf src/Lib.antt hcom_stuck
ANTT_CACHE_DIR=/tmp/antt-agent-f/cube-doc/cache antt nf src/Lib.antt coe_stuck
```

本机实测输出：

```text
λ A a. hcom 0 1 a [ ]
λ A a. coe 0 1 (k. A k) a
```

`hcom_stuck` 的类型是变量 `A`，不是任何已知的 type former，因此 `hcom` 不能继续计算；`coe_stuck` 的类型线 `k. A k` 在变量 `A` 上，`coe` 也卡住。它们不是错误：卡住的立方操作是合法的 neutral 值，后续如果 `A` 被实例化成已知类型，求值器会重新尝试。

反过来，端点相等或类型是 closed data 时会计算：

```sh
ANTT_CACHE_DIR=/tmp/antt-agent-f/cube-doc/cache antt print src/Lib.antt hcom_same
ANTT_CACHE_DIR=/tmp/antt-agent-f/cube-doc/cache antt print src/Lib.antt still_ℕ
```

本机实测输出（节选）：

```text
"cube_doc.hcom_same.@unfolding" {ℓ} : (A : Type ℓ) → (a : A) → "std.Path.◌≡◌" {ℓ} A (hcom 0 0 A [] a) a
"cube_doc.hcom_same.@unfolding" = λ A a. "std.Path.refl" {ℓ} A a

"cube_doc.still_ℕ.@unfolding" : (n : "std.Nat.ℕ") → "std.Path.◌≡◌" {0} "std.Nat.ℕ" (coe 0 1 (x. "std.Nat.ℕ") n) n
"cube_doc.still_ℕ.@unfolding" = λ n. "std.Path.refl" {0} "std.Nat.ℕ" n
```

`hcom 0 0` 按 `r = s` 规则等于 cap；`coe 0 1 (_. ℕ)` 在 closed data `ℕ` 上按 closed-sort 规则等于恒等，所以 `refl` 能通过。`coe_same` 则验证 `coe r r` 对任意 `r` 等于恒等。

## 例子二：`com` 被降低成 `hcom` 与 `coe`

`com` 不是内核 raw term。`docs/kernel/theory.md:216` 说 `com` 定义为 `hcom` 与 `coe` 的组合，elaborator 把写出的 `com` 降低成内核项。运行：

```sh
ANTT_CACHE_DIR=/tmp/antt-agent-f/cube-doc/cache antt print src/Lib.antt carry
```

本机实测输出：

```text
"cube_doc.carry.@unfolding" {ℓ} : [Υ "cube_doc.@{move}"] → (A : 𝕀 → Type ℓ) → (a : A 0) → (b : A 0) → "std.Path.◌≡◌" {ℓ} (A 0) a b → "std.Path.◌≡◌" {ℓ} (A 1) ("cube_doc.move" {ℓ} A a) ("cube_doc.move" {ℓ} A b)
"cube_doc.carry.@unfolding" = λ [Υ "cube_doc.@{move}"]. λ A a b p. ⟨i⟩ hcom 0 1 (A 1) [i = 0 ↦ k. coe k 1 (k'. A k') (coe 0 k (m. A m) a) | i = 1 ↦ k. coe k 1 (k'. A k') (coe 0 k (m. A m) b)] (coe 0 1 (k. A k) (p @ i))
```

源码里的 `com 0 1 (k. A k) (p i) [...]` 在核心项里变成了一个 `hcom`，cap 与 tube 都带上了 `coe`。这解释了为什么读 `antt print` 时看不到 `com`：它已经在 wire 之前被降低了。

## 例子三：record 的 Kan 规则

record 的 `hcom` 按字段逐个计算：第一个字段用 `hcom`，后续字段用 `com`（在更一般的依赖 telescope 中）；`coe` 也按字段逐个进行。`docs/kernel/theory-data.md:56` 给出了 record 的 Kan 方程。

在 `/tmp/antt-agent-f/recproj` 中：

```antt
from std.Nat use zero, ℕ

record Pair : Type 0 where
  fst : ℕ
  snd : ℕ

pair : Pair
pair = record { fst = zero; snd = zero }

pair_hcom : Pair
pair_hcom = hcom 0 1 pair [ ]

pair_coe : Pair
pair_coe = coe 0 1 (_. Pair) pair

record Wrap (A : Type 0) : Type 0 where
  value : A

wrap_hcom : (A : Type 0) → Wrap A → Wrap A
wrap_hcom A b = hcom 0 1 b [ ]
```

运行：

```sh
ANTT_CACHE_DIR=/tmp/antt-agent-f/recproj/cache antt check src
ANTT_CACHE_DIR=/tmp/antt-agent-f/recproj/cache antt nf src/Lib.antt wrap_hcom
```

本机实测输出：

```text
src/Lib.antt: 6 declaration(s) admitted, 0 rejected, 0 with holes; 4 from the cache ON TRUST, neither elaborated nor checked again (--no-cache checks everything)
antt-project.json: library `recproj`: 1 module(s), 6 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 loaded from the cache (elaboration taken from it)); 1081 kernel item(s) of the loaded modules admitted on trust, not checked again (--no-cache checks everything); 4 unchanged declaration(s) of 1 module(s) elaborated this run installed from their records with their kernel items admitted on trust; 2 of the unchanged module(s) not opened: this run's kernel saw none of their 75 item(s) (--no-cache checks everything)
antt-project.json: 1 library checked together: 1 module(s), 6 declaration(s) admitted, 0 not, in 0.03 s
λ A b. record {value = hcom 0 1 b.value [ ]}
```

`wrap_hcom` 的 `hcom` 在 record 类型上按字段展开，得到 `record {value = hcom 0 1 b.value [ ]}`。因为字段类型是变量 `A`，内部的 `hcom` 仍然卡住；record 规则已经执行，字段规则还在等 `A`。`pair_hcom` 的字段类型是 `ℕ`，closed data 上的 `hcom` 会进一步计算，`antt nf pair_hcom` 得到 `record {fst = zero; snd = zero}`。

## 例子四：`coe` 的端点错误

在 `/tmp/antt-agent-f/cubebad` 中：

```antt
bad_move {ℓ} : (A : 𝕀 → Type ℓ) → A 0 → A 0
bad_move A a = coe 0 1 (k. A k) a
```

运行 `antt check src`：

```text
src/Lib.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
antt-project.json: library `cubebad`: 1 module(s) (1 with errors), 0 declaration(s) admitted, 1 not
antt-project.json: 1 library checked together: 1 module(s), 1 with errors, 0 declaration(s) admitted, 1 not, in 0.03 s
src/Lib.antt:2:16: TypeMismatch: expected type `A 0`, but this has type `A 1` (in `bad_move`)
```

`coe 0 1 (k. A k) a` 的结果类型是 `A 1`，而签名要求 `A 0`。这不是“`coe` 没算出来”，而是 `coe` 的类型规则已经给出 `A 1`，与目标类型不转换。这类错误能帮助确认 `coe` 的端点方向：`0` 是起点，`1` 是终点。

## 例子五：V type 的形成与投影

V type 是 AnTT 实现 univalence 的核心 former。`docs/kernel/theory-universe.md:11-98` 给出 V 的结构与等价关系；`docs/kernel/theory.md:563-567` 记录了它与 Angiuli、CHTT III 的差异。下面只验证 V 的形成、`vin`、`vproj` 在核心项中的样子；HV1–HV3 与 HU2 的规约规则属于理论阅读部分，本章标为 guided。

在 `/tmp/antt-agent-f/vproj` 中：

```antt
from std.Path use PathP, ◌≡◌
from std.Equiv use ◌≃◌

ua' {ℓ} : {A B : Type ℓ} → A ≃ B → A ≡ B
ua' {A = A} {B = B} e = λ i. V i A B e

glue {ℓ} : {A B : Type ℓ} (e : A ≃ B) (a : A) → PathP (λ i. ua' e i) a (e.0 a)
unfolding ua'
glue e a = λ i. vin i a (e.0 a)

unglue {ℓ} : {A B : Type ℓ} (e : A ≃ B) (i : 𝕀) → ua' e i → B
unfolding ua'
unglue e i v = vproj i v e
```

运行 `antt check src` 与 `antt print src/Lib.antt ua'`，本机实测输出：

```text
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `vproj`: 1 module(s), 3 declaration(s) admitted, 0 not, with 3 module(s) of its dependencies (3 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.10 s
src/Lib.antt: note: this answer rests on 15 kernel item(s) admitted on trust, from the cache; 5 module(s) whose elaboration came from the cache (--no-cache elaborates and checks them afresh) (`antt report` has more, under `trust`)
symbol "vproj.@{ua'}" ≤ ⊤

"vproj.ua'.@unfolding" {ℓ} : (A : Type ℓ) → (B : Type ℓ) → "std.Equiv.◌≃◌" {ℓ, ℓ} A B → "std.Path.◌≡◌" {ℓ + 1} (Type ℓ) A B
"vproj.ua'.@unfolding" = λ A B e. ⟨i⟩ V i A B e

sealed "vproj.ua'" {ℓ} : Sub ((A : Type ℓ) → (B : Type ℓ) → "std.Equiv.◌≃◌" {ℓ, ℓ} A B → "std.Path.◌≡◌" {ℓ + 1} (Type ℓ) A B) [Υ "vproj.@{ua'}" ↦ "vproj.ua'.@unfolding" {ℓ}]
```

`glue` 的核心项包含 `vin i A B e a (e.0 a)`，`unglue` 的核心项包含 `vproj i A B e v`。这说明 V type 的引入与投影是内核项，不是 tactic 生成的表面语法。

**guided / 理论预期**：`HV1`（`hcom` at V）、`HV2`（`coe` across V）、`HV3`（`coe` along V 自身维度）和 `HU2`（`coe` at composite）的完整规约没有在最小例子中逐条触发。它们的形式定义见 `docs/kernel/theory-universe.md:103-175` 与 `:284-325`；实现见 `kernels/judge/src/kan.rs` 的 `HComV`、`CoeVAcross`、`CoeVAlong`、`CoeVToOne`、`CoeComposite` 与 `HComComposite`。要验证这些规则，需要构造同时带 V type 与端点/face 的测试项，并用 `antt nf` 或 `antt-core` 观察规约结果。

## 底层机制：face、cofibration 与 Kan 操作

### 区间与 cofibration

`docs/kernel/cubical.md:5-18` 定义区间项 `r ::= 0 | 1 | i` 与 cofibration：

```text
φ, ψ ::= r = s | φ ∧ ψ | φ ∨ ψ | ⊥ | ⊤ | α | Υ c
```

没有连接（connection）或反转作为区间运算；`∀i.φ` 不是 term former，而是求解器对 cofibration normal form 的操作。`docs/kernel/cubical.md:14` 说明上下文里的 cofibration 始终是一个合取：用并查集合并区间变量，再加上假设为真的 cofibration 变量与 proposition symbol。遇到新的假设 `φ` 时，检查器把 `φ` 的 DNF 相对于当前上下文化简，丢掉不一致与被包含的子句，然后对每个存活的子句各跑一次判断。

这就是为什么 `hcom` 的 tube 可以用多个 face 写成一个系统：每个 face 对应 DNF 的一个子句；如果某个子句与上下文矛盾，它在本次判断里不参与。`docs/kernel/raw-terms.md:13` 的 dead position 规则也来自这里：不可能成立的 face 下的文本仍需是合法 raw term，但不会被类型检查。

### 部分元素、subtype 与 extension type

`docs/kernel/cubical.md:20-61` 描述判断层的 partial element、cubical subtype 与 extension type。`Sub` 写作 `A [φ ↦ u]`，`Ext` 写作 `(i : 𝕀) → A [φ ↦ u]` 或更一般的 `Ext (ī). A [φ₁ ↦ u₁ | ...]`。`PathP (i. A) a b` 是 `Ext` 的一元实例，face 为 `i = 0 ∨ i = 1`。

`docs/kernel/cubical.md:63-120` 讲 dead position；`docs/kernel/cubical.md:138-170` 给出 `hcom`、`coe`、`com` 的规则。`docs/kernel/theory.md:210-219` 用 H1–H6 概括：

- H1：`HCom(A)` 的类型与 tube 的 matching family 前提；
- H2：`Coe(A)` 的类型；
- H3：`Com(A)` 定义为 `hcom` 与 `coe` 的组合，`com` 不是 raw term；
- H4：`coe` 与 `hcom` 在每个 level 上有常量；
- H5：结果位于 extent 中，`coe r r`、`hcom r r` 与 face 上的 tube 按计算规则化简；
- H6：`φ` 遍历整个 `𝔽`，没有 validity 条件。

`hcom` 的匹配前提在 `docs/kernel/theory.md:214`：每个 tube 在 `r` 处等于 cap，两个 tube 在重叠 face 上相等。`hcom` 的推断类型是 `A` 本身，边界等式是定义相等的；`docs/kernel/cubical.md:149` 说明求值器会在 `r = s` 和 `φ` 成立时化简，而不是把结果包成 subtype。

### 实现：先端点，再 face，再按类型分派

`kernels/judge/src/kan.rs` 是 Kan 规则的实现。`rules!` 宏在 `:18-24` 把规则名、参数和文本登记成表；`:26-107` 列出 `CoePi`、`CoeArrow`、`HComPi`、`CoeExt`、`HComExt`、`CoeVAlong`、`CoeVToOne`、`CoeVAcross`、`HComV`、`HComComposite`、`CoeComposite`、`FillHCom`、`FillCom`、`ElimFHCom`、`RecFHCom`、`ElimFCoe` 等规则。

`compute_coe` 在 `:374-463`：

- `:381-384` 先看端点：`r = s` 时返回参数；
- `:385` closed data 走恒等规则；
- `:386-397` Π 走 `CoePi` / `CoeArrow`；
- `:398-406` `Ext` 走 `CoeExtFree` / `CoeExt`；
- `:407-411` data 无 index 时走 `compute_tcoe`，否则走 `CoeData`；
- `:413-422` record 按字段逐个 coercion；
- `:423-435` V 按 `CoeVAlong` / `CoeVToOne` / `CoeVAcross` 分派；
- `:437-456` `HComType`（composite）走 `CoeComposite`；
- `:458-461` 其余 stuck 类型返回 `StuckCoe`。

`compute_hcom` 在 `:466-537`：

- `:475-478` 类型是 `Type` 时返回 `HComType`（composite type）；
- `:479-481` 类型 stuck 时返回 `StuckHCom`；
- `:482-489` data 类型：plain sort 走 `hcom_plain`，否则 `FHCom`；
- `:492-535` 按 Π、Ext、V、HComType、record 分派；record 的每个字段用 `filler` 生成 `hcom` 或 `com`。

`kernels/judge/src/cube.rs` 负责值层的立方操作：`:101` 的 `eval_cube`、`:352` 的 `v_type`、`:360` 的 `vin`、`:374` 的 `vproj`、`:400` 的 `mk_box`、`:412` 的 `cap`、`:432` 的 `coe`、`:445` 的 `hcom`、`:467` 的 `path_con`、`:504` 的 `elim_cube`。`check.rs` 的 `infer_cube`（`:991`）与 `check_cube`（`:1111`）负责立方形式的类型检查；`vproj`/`vin`、`cap`/`box` 的检查在 `:1160-1198` 附近。

### 何时计算，何时卡住

把上面的规则压缩成一张判断表：

| 操作 | 会计算的典型情况 | 会卡住的典型情况 |
|---|---|---|
| `hcom r s A τ a` | `r = s`；某个 face 在上下文成立；`A` 是 Π/record/Ext/V/data/Type 且规则可展开 | `A` 是 neutral；data 非 plain 且规则未给出；端点与 face 都未决定 |
| `coe r s (i. A) a` | `r = s`；`A` 是 closed data；`A` 是 Π/record/Ext/V/composite 且规则可展开 | `A` 是 neutral；带 index 的 data 形成 `fcoe`/`tcoe` 且不能继续 |
| `com r s (i. A) ...` | 总是先被降低成 `hcom` 与 `coe` | 降低后的 `hcom`/`coe` 可能卡住 |
| record `hcom` | 字段逐个展开，第一字段 `hcom`，后续字段 `com` | 字段类型是变量，字段 `hcom`/`com` 卡住 |
| data `hcom` | plain sort 且 cap 是构造器时，按构造器字段结构组合 | 非 plain sort、indexed/HIT、或构造器边界未满足时形成 `fhcom` |
| V `hcom`/`coe` | 按 HV1/HV2/HV3 规则，在 V 的维度与线的关系满足时展开 | 规则前提不满足或类型仍 neutral |

`docs/kernel/kan-data.md:5-7` 说明 data 的值：构造器应用、`fhcom`、`fcoe`；`hcom` 在 plain sort 上按共享构造器的字段组合，字段类型不依赖前面字段时用 `hcom`，依赖时用 `com`。`docs/kernel/kan-data.md:44-46` 解释 closed-sort 规则必须 keyed on “no parameters and no indices”：如果只按“无参数”触发，会把 based path fibration `C : S¹ → U` 的 `coe` 错误地变成恒等，从而推出 `loop = refl` 并导致矛盾。`docs/kernel/kan-data.md:48-50` 解释为什么 `fcoe` 沿判断上常值的 index line 不能直接规约：替换稳定性会要求 `coe` 沿任意常值线都是恒等，也就是 regularity，而 AnTT 的 univalent 语义不满足 regularity。

`docs/kernel/theory.md:555` 的 D14 记录了 data `hcom` 的取舍：AnTT 让 `hcom` 在无路径构造器、无 index 的声明上穿过共享构造器；stuck 的 `hcom` 是独立 normal form，eliminator 会在它上面阻塞。这与某些理论把 `hcom` 直接交给 eliminator 的做法不同。

### V types 与 composite types

V type 的结构与 Kan 规则在 `docs/kernel/theory-universe.md`：

- `:11-98` 定义 V 的等价结构、EQ1–EQ3、`vin`/`vproj` 与 η；
- `:101-136` 的 HV1 定义 `hcom` at V：结果是一个 `vin`，第一分量是在 `A(*)` 上的 `hcom`，第二分量是在 `B` 上的 `hcom`，tube 中包含 `vproj`、`x = 0`、`x = 1` 的分支；
- `:142-163` 的 HV2 定义 `coe` across V：V 的维度不沿线变化；
- `:165-211` 的 HV3 定义 `coe` along V：线的变量就是 V 的维度；
- `:284-325` 的 HU2 定义 `coe` at composite：它是一个 schema，按 `σ, σ', φ` 的形状展开，使用 `∀x.φ` 与 `∀x.(σ = σ')` 过滤 tube。

`docs/kernel/theory-universe.md:206-209` 说明 AnTT 的 HV3 采用 redtt 的 filler，而不是 Angiuli App. B 或 Fig. 4.2 的版本；在一般端点上，这些版本与 AnTT 的 `coe` 不相等。`docs/kernel/theory-universe.md:25` 还说明 V 与 composite 的 Kan 规则在空 level 环境下求值，因为它们的 body 不读 level。这些细节说明：V 的 Kan 规则不是“按类型名查表”那么简单，还涉及端点、维度、level 与 filler 的选择。

`box`/`cap` 是 composite type 的引入与投影。`docs/kernel/theory.md:225-234` 的 P7 说明 `hcom` at `Type ℓ` 是一个 formal composite type；`docs/kernel/theory-universe.md:284-325` 给出 `coe` at composite 的 HU2。`kernels/judge/src/kan.rs:61-78` 的 `HComComposite` 与 `CoeComposite` 是这些规则的实现。

## 对比与取舍

| 操作 | 作用 | 是否 raw term | 关键边界 |
|---|---|---|---|
| `hcom` | 在同一类型上做同质复合 | 是 | `r = s` 等于 cap；空 tube 不等于 cap；neutral 类型卡住 |
| `coe` | 沿类型线搬运项 | 是 | `r = r` 恒等；closed data 恒等；常值线在变量类型上不恒等 |
| `com` | 在变化的类型族上复合 | 否 | 降低为 `hcom` + `coe` |
| `V` | univalence 的 V type | 是 | HV1–HV3 按线是否沿 V 维度分派 |
| `box`/`cap` | composite type 的引入/投影 | 是 | HU1/HU2 处理 `hcom` at `Type` 与 `coe` at composite |

| 设计选择 | 好处 | 代价 |
|---|---|---|
| `com` 不作为 raw term | 内核规则更少 | 表面 `com` 必须由 elaborator 降低 |
| `hcom` 空 tube 不等于 cap | 保持 substitution stability 与无 regularity | 某些预期等式需要额外证明 |
| closed data 的 `coe` 恒等 | 常见数据类型的计算更直接 | 规则必须同时检查“无参数且无 index”，否则会破坏 HIT 语义 |
| V 的 `coe` 用统一 HV3 | 在开放上下文中有统一规则 | 与部分文献的打印版本不同，需要读源码确认 filler |

## 踩雷集锦

1. **错误直觉：`hcom 0 1 a [ ]` 等于 `a`。** 正确认识：只有 `hcom r r` 等于 cap；`hcom 0 1` 的空 tube 不是 cap（no regularity）。在 closed plain data 上，`hcom` 可能因为构造器无字段而计算到 cap，但这是 data 规则的结果，不是一般规则。
2. **错误直觉：`coe 0 1 (_. A) a` 在变量类型 `A` 上等于 `a`。** 正确认识：`coe r r` 才恒等；沿常值类型线的 `coe` 在变量类型上不是恒等，否则会得到 regularity，与 univalent 语义冲突。`docs/kernel/theory-universe.md:194` 也明确说即使 `B` 常值，`uaβ` 里的 `coe` 也不是 `e(0)(*).0(u)` 本身。
3. **错误直觉：`com` 是内核的一个独立 former。** 正确认识：`com` 不是 raw term；`docs/kernel/theory.md:216` 说它定义为 `hcom` 与 `coe` 的组合，`antt print` 里看到的是降低后的形式。
4. **错误直觉：face 下写什么都无所谓。** 正确认识：dead position 仍要求 raw term 合法；`0 = 1` 下的文本不被类型检查，但语法类别错误仍会被拒绝。
5. **错误直觉：`hcom`/`coe` 卡住就是检查失败。** 正确认识：neutral 类型上的 `hcom`/`coe` 是合法值；它们会随类型实例化或 face 加强而重新计算。

## 进阶：再往深一层

### 为什么没有 regularity

Regularity 指“沿常值类型线的 `coe` 是恒等”。如果它成立，很多证明会更直接，但它与 univalent universe 的语义不相容；AnTT 明确不采用 regularity。`docs/kernel/theory-universe.md:194` 的 `NOREG/` 测试、`docs/kernel/kan-data.md:48-50` 的替换稳定性论证，都说明这不是实现遗漏，而是理论取舍。

### 为什么 closed-sort 规则不能按“无参数”触发

`docs/kernel/kan-data.md:44-46` 的反例是 based path fibration：`C : S¹ → U` 由 `pt : C base` 生成。如果把无参数 indexed family 的 `coe` 也变成恒等，会得到 `encode base loop ≡ encode base refl`，进而 `loop = refl`，与 `ΩS¹ ≃ ℤ` 矛盾。因此规则必须同时要求“无参数且无 index”。

### 为什么 V 的规则分 HV2/HV3

V type 的维度 `x` 与 `coe` 的线 `z` 可能相同，也可能不同。HV2 处理“V 的维度不沿线变化”，HV3 处理“线就是 V 的维度”。两者都返回 `vin`，但 filler 与 tube 不同。`docs/kernel/theory-universe.md:213-215` 说明在理论中没有语法条件来决定用哪条，它们是有参数的方程；实现里由 `compute_coe` 根据线是否引用 V 的维度来分派。

### 复合类型与 `∀` 操作

`docs/kernel/theory-universe.md:284-325` 的 HU2 使用 `∀x.φ` 与 `∀x.(σ = σ')` 过滤 tube。`∀i.φ` 不是 term former，而是 cofibration normal form 上的操作：删除或判定提到 `i` 的原子，再对 `∧`/`∨` 分配。`docs/kernel/cubical.md:12` 说明它在 `coe_fcom` 等内核规则里使用，用户文本不需要写它。

### 实现与理论的对应

`docs/kernel/judge-rules.md` 把理论行号映射到 `kernels/judge/src` 的函数。例如 H1/H4.2/H6 对应 `check.rs` 的 `infer_cube` 与 `tubes`，H2/H4.1/H5 对应 `infer_cube` 与 `coe`，HV1 对应 `kan.rs` 的 `HComV`，HV2/HV3 对应 `CoeVAcross`/`CoeVAlong`/`CoeVToOne`，HU1 对应 `HComComposite`，HU2 对应 `CoeComposite`。读理论页时，把每一行和这个表对上，能快速定位实现。

## 动手练习

1. 在 `/tmp/antt-agent-f/cube-doc/src/Lib.antt` 中把 `hcom_same` 的 `0 0` 改成 `0 1`，运行 `antt check src`，观察 `refl` 是否仍然通过；再运行 `antt nf src/Lib.antt hcom_same`。
2. 把 `still_ℕ` 的 `(_. ℕ)` 改成 `(k. A k)` 并引入变量 `A`，观察 `coe` 是否卡住；用 `antt nf` 比较结果。
3. 在 `/tmp/antt-agent-f/recproj` 中把 `Wrap` 的字段类型改成 `ℕ`，运行 `antt nf src/Lib.antt wrap_hcom`，观察 record 字段的 `hcom` 是否继续计算。
4. 在 `/tmp/antt-agent-f/vproj` 中新增一个 `coe` 沿 `ua' e` 的项，运行 `antt check`，记录是否触发 V 的 Kan 规则；如果类型不匹配，读出 `TypeMismatch`。
5. 阅读 `docs/kernel/theory-universe.md:103-175`，用自己的话写出 HV1、HV2、HV3 各自处理什么线，以及为什么 HV3 的 filler 与文献不同。

## 本章重点整理

- 区间项只有 `0`、`1`、变量；cofibration 有 `=`、`∧`、`∨`、`⊥`、`⊤`、变量与 proposition symbol；`∀i.φ` 是求解器操作，不是 term former。
- `hcom` 在同质类型上复合，`coe` 沿类型线搬运，`com` 是二者的组合且不是 raw term。
- `hcom` 在 `r = s`、face 成立、类型 former 可展开时计算；neutral 类型上卡住。`coe` 在 `r = r`、closed data、former 规则可展开时计算；neutral 类型上卡住。
- record 的 Kan 规则按字段展开；data 的 Kan 规则区分 plain sort、indexed family 与 HIT；closed-sort `coe` 必须同时要求无参数且无 index。
- V type 的 Kan 规则分为 HV1、HV2、HV3；composite type 有 HU1、HU2；实现位于 `kernels/judge/src/kan.rs` 与 `cube.rs`。
- regularity 不成立；沿常值类型线的 `coe` 在变量类型上不是恒等；`hcom` 空 tube 不是 cap。

## 自我检核

- [ ] 我能写出 cofibration 的语法，并解释 `r = s`、`∧`、`∨`、`⊥`、`⊤` 在判断中的作用。
- [ ] 我能区分 `hcom`、`coe`、`com`，并说出 `com` 为什么不是 raw term。
- [ ] 我能解释 `hcom 0 0`、`hcom 0 1` 空 tube、`coe r r`、`coe` 沿常值线在变量类型上的差别。
- [ ] 我能说出 record、plain data、indexed data、HIT、V、composite 各自的 Kan 规则入口。
- [ ] 我能从 `antt nf` 判断一个立方操作是计算了还是卡住了，并说明原因。
- [ ] 我能说明为什么 closed-sort `coe` 规则不能只按“无参数”触发。

## 延伸阅读

- 读 `docs/kernel/cubical.md:1-170`：学习 cofibration、partial element、subtype、extension type 与 Kan 操作；前提是已经理解本章的区间/face 直觉。
- 读 `docs/kernel/theory-universe.md:11-175` 与 `:284-325`：学习 V 与 composite 的 HV1–HV3、HU1、HU2；前提是能读带 face 的方程。
- 读 `docs/kernel/kan-data.md:1-50`：学习 data 的 `hcom`/`coe`、plain sort、closed-sort 规则与 `fcoe` 的替换稳定性；前提是知道 index 与参数的区别。
- 读 `kernels/judge/src/kan.rs:18-107` 与 `:374-537`：学习 Kan 规则文本与 `compute_coe`/`compute_hcom` 的分派；前提是能读 Rust 的 `match` 与值表示。
- 读 `docs/kernel/theory.md:210-234` 与 `:548-575`：学习 H1–H6、P1–P8 与 D11/D13/D14 的设计取舍；前提是已经跑过本章的 `antt nf` 示例。

→ [Ch 25 — 两个内核与 TCB](./25-two-kernels-tcb.md)
