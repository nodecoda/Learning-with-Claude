# Ch 10 — 路径类型与命题

> **目标**：把 `a ≡ b` 从“黑盒等式”变成可操作的区间函数；掌握 `refl`、`sym`、`∙`、`ap`、`subst`、`fun_ext` 的类型与计算行为；能读懂目标里的 `Path`、`𝕀`、`hcom`、`coe`，并分清定义相等与路径相等。
>
> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，`antt 0.0.0`（build `src-84206f36…`），Linux x86_64。本章项目位于 `/tmp/antt-agent-b/ch10`，`antt-project.json` 把 `std` 挂载到 `/data/rattle/antt/lib`。输出中的耗时随机器变化，其余行是实测结果。

## 为什么需要这个

程序里天天写 `x = y`，但证明助手里的等式不是布尔判断，而是一个类型：`a ≡ b` 的居民是从 `a` 到 `b` 的证明。Martin-Löf 的归纳等式类型 `Id A a b` 只有构造子 `refl` 和消去规则 `J`；HoTT 把等式证明看成路径，强调“两个等式之间还可以有等式”；立方类型论进一步把路径定义成区间 `𝕀` 上的函数，让 `refl`、`sym`、`∙`、`ap`、`subst`、`fun_ext` 都有计算行为。

AnTT 同时保留两种视角：

- **归纳的 `Id`**：预置的等式族，适合 `J` 和“只关心等式存在性”的证明。
- **立方的 `≡`**：`std.Path` 定义的路径类型，展开后是 `(i : 𝕀) → A [ i = 0 ↦ a | i = 1 ↦ b ]`。路径可以应用到区间端点，也可以由 `λ i. …` 构造。

这种设计解决三类实际问题：

1. **计算**：`refl` 是常值线，`ap f p` 是 `λ i. f (p i)`，所以闭数据上的等式常常直接由 `refl` 成立。
2. **组合**：`sym p` 反向，`p ∙ q` 拼接，`subst P p u` 沿类型族运输；它们都是普通定义，不需要新增内核规则。
3. **函数相等**：`fun_ext h = λ i x. h x i` 把逐点路径变成函数路径；`fun_ext⁻` 再取回逐点路径。

代价是：立方路径没有“regularity”。`p ∙ refl` 不是定义相等地等于 `p`，`subst P refl u` 也不是定义相等地等于 `u`；它们各自有引理 `∙_refl`、`subst_refl`。理解这一点，才能读懂 `hcom` 和 `coe` 为什么出现在目标和错误里。

## 先建立直觉

把区间想成一条从 `0` 到 `1` 的线段，把路径想成这条线段上的“线”：

```text
区间 𝕀：      0 ───────────────────────── 1
               │                           │
路径 p : x ≡ y：x ═════════════════════════ y
               p 0 = x                 p 1 = y

p 是一个函数：𝕀 → A
p 0 计算到 x，p 1 计算到 y
```

六种常见操作对应六种几何动作：

```text
refl : x ≡ x                 常值线，λ _. x
sym p : y ≡ x                把 p 反向
p ∙ q : x ≡ z                先走 p，再走 q
ap f p : f x ≡ f y           把 p 放到 f 下面
subst P p u : P y            把 u : P x 沿 p 运到 P y
fun_ext h : f ≡ g            把逐点路径 h 拼成一个方形，λ i x. h x i
```

把 `fun_ext` 画成方块：横向是区间 `i`，纵向是参数 `x`。`h x` 是第 `x` 行从 `f x` 到 `g x` 的路径；`fun_ext h i x` 是第 `i` 列上 `f x` 与 `g x` 之间的点：

```text
        f ────────────── g
   x    f x ─── h x ─── g x
   │      │             │
   │      │  fun_ext h  │
   │      │     i       │
   x'   f x' ── h x' ── g x'
```

先记住三句话：

- `≡` 是路径类型，不是布尔相等；`refl` 只证明定义相等的两个端点。
- 路径可以应用：`p i` 是路径在区间点 `i` 上的值；`refl` 应用到任何 `i` 都回到原值。
- 路径组合与运输有计算内容，但没有 regularity；需要单位律时，显式使用 `∙_refl`、`subst_refl`。

## 主示例：从 `refl` 到 `fun_ext`

建项目：

```text
/tmp/antt-agent-b/ch10/
├── antt-project.json
└── src/
    └── Lib.antt
```

`antt-project.json`：

```json
{"name":"agent_b","src":"src","mounts":{"std":"/data/rattle/antt/lib"}}
```

`src/Lib.antt` 把本章的核心词放在一个文件里。`add` 是普通 opaque 定义，`add-zero` 需要 `unfolding add`；`f`、`g` 是 `unfoldable pub`，证明函数相等时要在 `unfolding` 行里点名。

```antt
from std.Nat use ℕ, zero, suc
from std.Path use Path, ◌≡◌, refl, sym, ◌∙◌, ap, subst, fun_ext, fun_ext⁻, ∙_sym, ◌≡⟨◌⟩◌, ◌∎

-- 普通 opaque 加法，所以它的等式不能直接由计算得到。
pub add : ℕ → ℕ → ℕ
add zero m = m
add (suc n) m = suc (add n m)

pub add-zero : (n : ℕ) → add n zero ≡ n
unfolding add
add-zero zero = refl
add-zero (suc n) = ap suc (add-zero n)

pub p : add (suc zero) zero ≡ suc zero
p = add-zero (suc zero)

pub p-sym : suc zero ≡ add (suc zero) zero
p-sym = sym p

pub p-loop : add (suc zero) zero ≡ add (suc zero) zero
p-loop = p ∙ p-sym

pub p-loop-refl : p ∙ sym p ≡ refl
p-loop-refl = ∙_sym p

pub p-suc : suc (add (suc zero) zero) ≡ suc (suc zero)
p-suc = ap suc p

pub refl-at-zero : refl {a = zero} 0 ≡ zero
refl-at-zero = refl

pub refl-at-one : refl {a = zero} 1 ≡ zero
refl-at-one = refl

pub const-path : suc zero ≡ suc zero
const-path = λ i. suc zero

pub const-at-zero : const-path 0 ≡ suc zero
const-at-zero = refl

pub const-at-one : const-path 1 ≡ suc zero
const-at-one = refl

pub IsSuc : ℕ → Type 0
IsSuc zero = ⊥
IsSuc (suc n) = Unit

pub transport-back : IsSuc (add (suc zero) zero)
unfolding IsSuc
transport-back = subst IsSuc (sym p) tt

unfoldable pub f : ℕ → ℕ
f n = add n zero

unfoldable pub g : ℕ → ℕ
g n = n

pub f-eq-g : f ≡ g
unfolding f g
f-eq-g = fun_ext (λ n. add-zero n)

pub fun-ext-inv : unfold f g in fun_ext⁻ f-eq-g ≡ λ n i. add-zero n i
unfolding fun_ext⁻ f-eq-g f g
fun-ext-inv = refl

pub path-alias : Path ℕ zero zero
path-alias = refl

pub chain : suc zero ≡ suc zero
chain =
  suc zero
  ≡⟨ sym p ⟩ add (suc zero) zero
  ≡⟨ p ⟩ suc zero
  ∎
```

运行整库检查：

```sh
export PATH="/data/rattle/antt/target/release:$PATH"
source "$HOME/.cargo/env"
cd /tmp/antt-agent-b/ch10
antt check --no-cache src 2>&1
```

真实输出：

```text
src/Lib.antt: 20 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_b`: 1 module(s), 20 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 20 declaration(s) admitted, 0 not, in 0.24 s
```

逐段读这个文件：

- `p` 是 `add (suc zero) zero ≡ suc zero`；`p-sym = sym p` 反向；`p-loop = p ∙ p-sym` 走一圈回到起点；`p-loop-refl = ∙_sym p` 把这一圈收成 `refl`。
- `p-suc = ap suc p` 把 `p` 放到 `suc` 下面。因为 `ap` 是 `abbrev`，`ap suc p` 展开成 `λ i. suc (p i)`。
- `refl-at-zero` 和 `refl-at-one` 直接把 `refl` 应用到 `0` 和 `1`，两边都计算到 `zero`。这说明 `refl` 不是“无内容的记号”，而是常值函数。
- `const-path = λ i. suc zero` 是手写常值路径；`const-at-zero`、`const-at-one` 用 `refl` 检查两个端点。
- `transport-back` 沿 `sym p : suc zero ≡ add (suc zero) zero` 把 `tt : IsSuc (suc zero)` 运到 `IsSuc (add (suc zero) zero)`。`IsSuc` 是普通定义，所以写 `unfolding IsSuc` 让类型计算。
- `f-eq-g = fun_ext (λ n. add-zero n)` 把逐点证明 `add-zero n : add n zero ≡ n` 变成函数路径 `f ≡ g`。目标里要看见 `f n` 和 `g n` 的定义，所以 `unfolding f g`。
- `fun-ext-inv` 验证 `fun_ext⁻ (fun_ext h)` 与 `λ n i. h n i` 定义相等；`fun_ext⁻` 是 `unfoldable pub`，`f-eq-g` 是 opaque，所以 `unfolding fun_ext⁻ f-eq-g f g`。
- `path-alias : Path ℕ zero zero` 说明 `Path A a b` 与 `a ≡ b` 可以互相转换；`chain` 使用 `≡⟨ … ⟩` 与 `∎` 写等式链。

看一个核心项，确认“路径就是函数”。运行 `antt print --no-cache src/Lib.antt refl-at-zero`：

```text
symbol "agent_b.@{refl-at-zero}" ≤ ⊤

"agent_b.refl-at-zero.@unfolding" : "std.Path.◌≡◌" {0} "std.Nat.ℕ" ("std.Path.refl" {0} "std.Nat.ℕ" "std.Nat.zero" @ 0) "std.Nat.zero"
"agent_b.refl-at-zero.@unfolding" = "std.Path.refl" {0} "std.Nat.ℕ" "std.Nat.zero"

sealed "agent_b.refl-at-zero" : Sub ("std.Path.◌≡◌" {0} "std.Nat.ℕ" ("std.Path.refl" {0} "std.Nat.ℕ" "std.Nat.zero" @ 0) "std.Nat.zero") [Υ "agent_b.@{refl-at-zero}" ↦ "agent_b.refl-at-zero.@unfolding"]
```

`@ 0` 就是路径应用到区间端点 `0`；`std.Path.refl` 的值是 `λ _. zero`，应用后回到 `zero`。

## 失败示例：端点、方向与函数参数

把 `src/Lib.antt` 换成下面这个故意写错的版本：

```antt
from std.Nat use ℕ, zero, suc
from std.Path use Path, ◌≡◌, refl, ap

pub bad-refl : Path ℕ zero (suc zero)
bad-refl = refl

pub wrong-way : (p : suc zero ≡ zero) → zero ≡ suc zero
wrong-way p = p

pub bad-ap : ap zero (refl {a = zero}) ≡ refl
bad-ap = refl
```

运行 `antt check --no-cache src 2>&1`，真实输出：

```text
src/Lib.antt:5:12: TypeMismatch: in `bad-refl`: expected type `Path ℕ 0 1`, but this has type `◌≡◌ {A = ℕ} 0 0`
  computed as far as they go, the two types are `Path ℕ 0 1` (expected) and `Path ℕ 0 0` (found)
src/Lib.antt:8:15: TypeMismatch: expected type `◌≡◌ {A = ℕ} 0 1`, but this has type `◌≡◌ {A = ℕ} 1 0` (in `wrong-way`)
src/Lib.antt:10:17: TypeMismatch: in `bad-ap`: `zero` with 0 argument(s) written does not fit the expected type, which binds 1 argument(s): `zero` has 0 field(s) and takes only 0 of those arguments here
src/Lib.antt: 0 declaration(s) admitted, 3 rejected, 0 with holes
antt-project.json: library `agent_b`: 1 module(s) (1 with errors), 0 declaration(s) admitted, 3 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 1 with errors, 0 declaration(s) admitted, 3 not, in 0.23 s
```

三条错误分别对应三个常见误解：

1. `bad-refl`：`refl` 的类型是 `a ≡ a`，不是任意 `a ≡ b`。`Path ℕ 0 1` 要求从 `0` 到 `1`，`refl` 只能给出 `0 ≡ 0`。
2. `wrong-way`：`p : suc zero ≡ zero`，目标是 `zero ≡ suc zero`。方向相反，应写 `sym p`。
3. `bad-ap`：`ap` 的第一个参数必须是函数 `A → B`。`zero` 是 `ℕ` 的常量，不是函数；应写 `ap suc` 或 `ap (λ _. zero)`。

## 边界：为什么 `p ∙ refl` 不是 `p`

下面这个项目只放四条声明：两条故意用 `refl` 关闭单位律，两条用标准库引理。它展示立方路径的“无 regularity”边界。

```antt
from std.Path use ◌≡◌, refl, ◌∙◌, ∙_refl, subst, subst_refl

pub bad-unit : {A : Type 0} {a b : A} (q : a ≡ b) → q ∙ refl ≡ q
bad-unit q = refl

pub good-unit : {A : Type 0} {a b : A} (q : a ≡ b) → q ∙ refl ≡ q
good-unit q = ∙_refl q

pub bad-subst : {A : Type 0} (P : A → Type 0) {a : A} (u : P a) →
    subst P (refl {a = a}) u ≡ u
bad-subst P u = refl

pub good-subst : {A : Type 0} (P : A → Type 0) {a : A} (u : P a) →
    subst P (refl {a = a}) u ≡ u
good-subst P u = subst_refl P u
```

运行 `antt check --no-cache src 2>&1`，真实输出：

```text
src/Lib.antt:4:14: TypeMismatch: in `bad-unit`: expected type `q ∙ refl {0} {A = A} {a = b} ≡ q`, but this has type `q ∙ refl {0} {A = A} {a = b} ≡ q ∙ refl {0} {A = A} {a = b}`
  computed as far as they go, the two types differ only where one has `q` (expected) and the other has `(λ i. hcom 0 1 (q i) [ i = 0 ↦ x. a | i = 1 ↦ j. b ])` (found)
  `A`, `b` are not in scope here, so what is shown does not paste back as it stands; those that their clause passes over on the left, as `_` or implicit arguments, name there first: `{name = …}`
src/Lib.antt:11:17: TypeMismatch: in `bad-subst`: computed as far as they go, the two types are `Path (P a) (coe 0 1 (i. P a) u) u`
  (expected) and `Path (P a) (coe 0 1 (i. P a) u) (coe 0 1 (i. P a) u)` (found)
  expected type `subst P (refl {0} {A = A} {a = a}) u ≡ u`, but this has type `subst P (refl {0} {A = A} {a = a}) u ≡ subst P (refl {0} {A = A} {a = a}) u`
  `A`, `a` are not in scope here, so what is shown does not paste back as it stands; those that their clause passes over on the left, as `_` or implicit arguments, name there first: `{name = …}`
src/Lib.antt: 2 declaration(s) admitted, 2 rejected, 0 with holes
antt-project.json: library `agent_b`: 1 module(s) (1 with errors), 2 declaration(s) admitted, 2 not, with 1 module(s) of its dependencies (1 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 1 with errors, 2 declaration(s) admitted, 2 not, in 0.05 s
```

`bad-unit` 的目标里，左边 `q ∙ refl` 计算成 `λ i. hcom 0 1 (q i) [ i = 0 ↦ x. a | i = 1 ↦ j. b ]`，右边仍是 `q`；两者在变量路径 `q` 上卡住。`bad-subst` 同理，`subst P refl u` 计算到 `coe 0 1 (i. P a) u`，在变量类型族 `P` 上不会自动退回 `u`。`good-unit` 和 `good-subst` 用标准库的 `∙_refl`、`subst_refl` 补上单位律。注意：闭数据上的 `refl ∙ refl` 可能归约到 `refl`；这里说的是任意变量路径 `q` 上没有定义相等的单位律。

## 底层机制：区间函数、`hcom` 与 `coe`

`std.Path` 把本章的词都写成普通定义，内核要理解的对象限于 `𝕀`、`hcom`、`coe` 和扩展类型。关键源码在 `/data/rattle/antt/lib/src/Path.antt`：

| 名称 | 源码位置 | 定义要点 |
|---|---|---|
| `Path` | `Path.antt:16-17` | `(i : 𝕀) → A [ i = 0 ↦ a | i = 1 ↦ b ]` |
| `◌≡◌` | `Path.antt:25-26` | 与 `Path` 同样的扩展类型，`A` 隐式 |
| `refl` | `Path.antt:28-29` | `λ _. a`，常值线 |
| `sym` | `Path.antt:31-32` | 用 `hcom` 把 `p` 反向 |
| `◌∙◌` | `Path.antt:38-39` | 用 `hcom` 把 `p`、`q` 拼起来 |
| `ap` | `Path.antt:55-56` | `λ i. f (p i)` |
| `fun_ext` | `Path.antt:65-67` | `λ i x. h x i` |
| `fun_ext⁻` | `Path.antt:71-73` | `λ x i. p i x` |
| `subst` | `Path.antt:97-98` | `coe 0 1 (i. P (p i)) u` |
| `∙_refl` | `Path.antt:163-164` | 用 `hcom` 的 filler 证明 `p ∙ refl ≡ p` |
| `subst_refl` | `Path.antt:128-130` | 用 `coe` 的 filler 证明 `subst P refl u ≡ u` |

把公式并排看：

- `refl {a = a} = λ _. a`；`refl 0` 和 `refl 1` 都计算到 `a`。
- `sym p = λ i. hcom 0 1 a [ i = 0 ↦ j. p j | i = 1 ↦ _. a ]`；`hcom` 是齐次复合，负责把反向的线填出来。
- `p ∙ q = λ i. hcom 0 1 (p i) [ i = 0 ↦ _. a | i = 1 ↦ j. q j ]`；`p` 和 `q` 是复合的边界。
- `ap f p = λ i. f (p i)`；没有 `hcom`，只是把路径放到函数下面。
- `subst P p u = coe 0 1 (i. P (p i)) u`；`coe` 是沿类型族 `i. P (p i)` 的 coercion，从 `P (p 0)` 运到 `P (p 1)`。
- `fun_ext h = λ i x. h x i`；`fun_ext⁻ p = λ x i. p i x`；两者只是交换 binder，所以互为定义逆。

`hcom` 和 `coe` 是立方内核的操作，普通代数证明很少直接写它们；但错误信息会打印它们，因为 `p ∙ refl`、`subst P refl u` 在变量上就是这些操作。`Path.antt` 顶部注释给出计算边界：在闭数据类型（如 `ℕ`）上，`sym refl`、`refl ∙ refl` 可以归约到 `refl`；在变量路径上，它们是卡住的复合；在变量类型上，`subst` 也不会自动退回。`lib/src/Identity.antt:4-19` 进一步把归纳 `Id` 与立方 `≡` 桥接起来：`id_to_path` 在 `Prim.refl` 上计算，`path_to_id` 用 `coe` 运输，两个往返是路径而不是定义相等。

## 对比与取舍

| 需求 | 写法 | 得到什么 | 代价与限制 |
|---|---|---|---|
| 定义相等的等式 | `refl` | 内核直接接受，计算最强 | 端点必须定义相等；变量上常常卡住 |
| 反向使用等式 | `sym p` | 方向立刻翻转 | 结果是 `hcom` 路径，不保证定义等于原路径 |
| 串联等式 | `p ∙ q` 或 `≡⟨ … ⟩` 链 | 组合两条路径 | `p ∙ refl` 不是定义相等 `p`；单位律要 `∙_refl` |
| 函数作用 | `ap f p` | 把路径放到函数下面 | `f` 必须是函数；`ap zero` 类型错误 |
| 类型族运输 | `subst P p u` | 依赖类型上的替换 | 没有 regularity；`subst P refl u` 要 `subst_refl` |
| 函数相等 | `fun_ext h` | 逐点路径变成函数路径 | 需要 `(x : A) → f x ≡ g x`；`f`、`g` opaque 时要展开 |
| 取回逐点路径 | `fun_ext⁻ p` | 函数路径变成逐点路径 | 它是 `unfoldable pub`，证明里常要 `unfolding fun_ext⁻` |
| 直接构造路径 | `λ i. …` | 完全控制区间上的值 | 端点必须匹配；复杂方块要处理面条件 |
| 归纳等式 | `Id` / `J` | 与归纳类型一致，`J` 可计算 | 没有立方计算；与 `≡` 之间需 `Identity.antt` 桥接 |

AnTT 的取舍是：**默认用立方路径 `≡` 做日常证明，保留 `Id` 给需要归纳消去的场景，并用 `Identity.antt` 提供桥接**。这样 `ap`、`fun_ext`、`subst` 都是普通定义，计算规则集中在 `hcom` 和 `coe` 上；代价是必须理解无 regularity 的单位律，不能把 `p ∙ refl` 当成 `p`。

## 踩雷集锦

1. **错误直觉**：`refl` 能证明任何等式。  
   **正确认识**：`refl : a ≡ a`，只证明定义相等的端点。`zero ≡ suc zero` 会得到 `TypeMismatch`。

2. **错误直觉**：`p : x ≡ y` 可以直接当 `y ≡ x` 用。  
   **正确认识**：方向不对就写 `sym p`；`wrong-way` 的错误输出里，期望 `0 ≡ 1`，实际 `1 ≡ 0`。

3. **错误直觉**：`ap` 的第一个参数可以是任意值。  
   **正确认识**：`ap : (f : A → B) → x ≡ y → f x ≡ f y`；`zero` 不是函数，`ap zero` 会被拒绝。

4. **错误直觉**：`p ∙ refl` 和 `p` 定义相等。  
   **正确认识**：没有 regularity；变量路径上 `p ∙ refl` 是 `hcom` 复合。需要单位律时写 `∙_refl p`。

5. **错误直觉**：`subst P refl u` 和 `u` 定义相等。  
   **正确认识**：`subst` 展开成 `coe`；变量类型上不会自动退回。需要时写 `subst_refl P u`。

6. **错误直觉**：`fun_ext` 可以直接把“每个点相等”变成“函数相等”，不用管 `f`、`g` 是否展开。  
   **正确认识**：逐点证明的类型是 `f x ≡ g x`；如果 `f`、`g` 是 opaque，目标里需要 `unfolding f g` 才能看见它们的定义。

7. **错误直觉**：`fun_ext⁻` 和 `fun_ext` 一样自动展开。  
   **正确认识**：`fun_ext` 是 `abbrev`，`fun_ext⁻` 是 `unfoldable pub`；在 `fun-ext-inv` 里要写 `unfolding fun_ext⁻ f-eq-g f g`。

## 进阶：再往深一层

- **依赖路径 `PathP`**：`PathP A a b = (i : 𝕀) → A i [ i = 0 ↦ a | i = 1 ↦ b ]`。当端点所在的类型随 `i` 变化时，用 `PathP` 而不是 `≡`。`Σ_path`、`fst_path`、`snd_path` 就是 `Σ` 类型上的路径工具。
- **路径归纳 `path_j`**：`Path.antt:201-204` 用收缩和 `coe` 实现路径归纳；它在变量类型上不保证在 `refl` 上定义计算，所以 `∙_sym`、`∙_assoc` 等引理本身是路径，而不是 `refl`。
- **方块与 `hcom`**：`Path.antt:172-186` 的 `conn`、`conn_and`、`conn'` 把路径扩展成方形。第 13 章会系统讲 `hcom`、`coe`、`com` 和 Kan 操作；本章把 `hcom` 认成“填复合的边界”即可。
- **`Id` 与 `≡` 的桥**：`lib/src/Identity.antt` 提供 `id_to_path`、`path_to_id`、`id_path_id`、`path_id_path` 和 `id_fun_ext`。读它可以理解为什么 AnTT 同时保留归纳等式和立方路径，以及为什么 `path_to_id` 的往返不是定义相等。
- **向第 11 章过渡**：本章的 `fun_ext` 说“逐点相等则函数相等”；第 11 章会问“一个类型里的任意两个元素是否都相等”，即 `IsProp`，以及“路径之间是否都相等”，即 `IsSet`。没有 regularity 的 `p ∙ refl` 在集合里可以由 `IsSet` 直接抹平，这是下一章的核心动机。

## 动手练习

1. **重写 `p-loop-refl`**：把 `∙_sym p` 换成手写 `path_j` 或 `hcom`，观察 `antt check` 是否接受，并记录目标里的 `hcom` 形式。
2. **方向练习**：在 `wrong-way` 里把 `p` 改成 `sym p`，确认通过；再把 `bad-refl` 改成 `zero ≡ zero`，确认 `refl` 通过。
3. **`ap` 练习**：写 `ap (λ _. zero) (refl {a = zero}) ≡ refl`，确认通过；再试 `ap zero`，记录错误。
4. **单位律对比**：分别用 `refl`、`∙_refl`、`subst_refl` 证明 `q ∙ refl ≡ q` 和 `subst P refl u ≡ u`，记录哪些通过、哪些失败。
5. **函数外延**：把 `f` 改成 `abbrev pub f`，去掉 `f-eq-g` 的 `unfolding f g`，观察是否仍通过；再改回 `unfoldable pub`，记录差异。
6. **读核心项**：运行 `antt print --no-cache src/Lib.antt p-sym`，指出输出里的 `std.Path.sym`、`std.Path.◌≡◌` 和 `@ 0` 分别对应什么。

## 本章重点整理

- `a ≡ b` 是路径类型，展开为 `(i : 𝕀) → A [ i = 0 ↦ a | i = 1 ↦ b ]`；`Path A a b` 是显式 `A` 的别名。
- `refl` 是 `λ _. a`；`p i` 是路径在区间点上的值；闭数据上的端点计算可以直接用 `refl`。
- `sym`、`∙` 用 `hcom`；`ap` 是 `λ i. f (p i)`；`subst` 是 `coe`；`fun_ext` 是 `λ i x. h x i`。
- 没有 regularity：`p ∙ refl` 不是 `p`，`subst P refl u` 不是 `u`；分别用 `∙_refl`、`subst_refl`。
- `fun_ext` 需要逐点路径；`fun_ext⁻` 取回逐点路径；`f`、`g`、`fun_ext⁻`、`f-eq-g` 的展开要按 `unfolding` 规则处理。
- `Id` 是归纳等式族，`≡` 是立方路径；`lib/src/Identity.antt` 给出两者的桥接。

## 自我检核

- [ ] 能画出区间 `𝕀` 和路径 `p : x ≡ y`，并说出 `p 0`、`p 1` 分别是什么。
- [ ] 能写出 `refl`、`sym`、`∙`、`ap`、`subst`、`fun_ext` 的类型和定义要点。
- [ ] 能解释 `refl-at-zero` 为什么通过，而 `bad-refl : zero ≡ suc zero` 为什么失败。
- [ ] 能解释 `wrong-way` 的方向错误，并说出修复方式。
- [ ] 能解释为什么 `p ∙ refl` 不是 `p`，以及 `∙_refl` 的作用。
- [ ] 能解释为什么 `subst P refl u` 不是 `u`，以及 `subst_refl` 的作用。
- [ ] 能说出 `fun_ext` 与 `fun_ext⁻` 的区别，以及为什么 `fun-ext-inv` 需要 `unfolding`。
- [ ] 能读懂 `antt print` 输出里的 `@ 0` 和 `std.Path.sym`。

## 延伸阅读

- **[AnTT primer §5](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 “Paths, propositions, sets: `≡`, `refl`, `sym`, `∙`, `ap`, `subst`, `fun_ext`, `IsProp`, `IsSet`, `∥◌∥₁`”。学日常路径词汇、无 regularity 的单位律和 `std.Path` 的导出表。前提：本章的主示例。
- **[AnTT primer-cubes](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-cubes.md)** — 读开头的立方记号、`PathP`、`hcom`、`coe` 和 “What a hole shows”。学路径如何扩展成方形、依赖路径如何写、面条件如何检查。前提：本章的区间函数直觉。
- **[`lib/src/Path.antt`](https://github.com/anthropics/rattle/blob/main/antt/lib/src/Path.antt)** — 读 `Path`、`≡`、`refl`、`sym`、`∙`、`ap`、`fun_ext`、`subst` 和单位律的定义（约 16–165 行）。学每个词如何由 `hcom`、`coe` 和 `λ` 实现。前提：能读懂本章的核心项。
- **[`lib/src/Identity.antt`](https://github.com/anthropics/rattle/blob/main/antt/lib/src/Identity.antt)** — 读 `id_to_path`、`path_to_id` 和两个往返引理。学归纳 `Id` 与立方 `≡` 的桥接，以及为什么 `path_to_id` 不计算掉。前提：本章的 `refl`、`coe` 与 `path_j`。
- **[AnTT surface syntax §1.6](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — 查路径、区间、`hcom`、`coe`、扩展类型的语法。学写方块和依赖路径时的准确拼写。前提：本章的主示例和失败示例。

下一章把路径放进层级：`IsProp` 说一个类型里的任意两个元素相等，`IsSet` 说任意两条平行路径相等，截断 `∥◌∥₁` 把类型压成命题。你会看到本章的 `fun_ext`、`∙_refl` 和 `subst_refl` 在层级证明里如何被复用。

→ [Ch 11 IsProp、IsSet 与截断](./11-isprop-isset-truncation.md)
