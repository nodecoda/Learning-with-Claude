# Ch 16 — `rw` 与等式推理

> **目标**：把 `rw` 当作一个可组合的项来理解：知道 `rw e t`、`rw e`、`rw e ?`、`rw (← e) t`、`rw e at h`、`rw⁻¹ L t` 的区别，能说明 `rw` 与 `subst`/`subst⁻¹` 的对应，能诊断方向错误、找不到 occurrence、把 `≤` 或 `↔` 当成路径这三类失败。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`。本章示例在 `/tmp/antt-agent-d-v2-ch16` 的 `agent_d` 项目中运行，`std` 挂载到 `/data/rattle/antt/lib`。不同 commit 的错误文案和声明计数可能变化。

## 为什么需要这个？

Ch 10 把相等解释为路径 `x ≡ y`，并给出 `refl`、`sym`、`ap`、`subst`。直接写 `subst` 时，要手写 motive：`subst (λ x. P x) (sym (zero-add n)) t`。这个形式准确，但每次改写都要把目标里的 `P` 抄一遍，还要决定 `sym` 放在哪边。AnTT 的 `rw` 把这层机械工作交给 elaborator：你给出方程 `e : a ≡ b` 和剩余目标的证明 `t`，`rw e t` 自动把目标里的 `a` 换成 `b`，再检查 `t`。

AnTT 没有 tactic script，也没有可变的 goal state。`rw` 不是“在证明脚本里执行的一条命令”，而是 `Prim` 导出的名字，`rw e t` 是一个项，在它出现的位置按当前 goal 检查。这个设计带来两个结果：

- `rw` 可以出现在任何需要项的地方，例如 `f (rw e)` 或 `rw e ?`，不需要单独的 `by` 或分号。
- `rw` 的语义可以精确地对应到 `subst`/`subst⁻¹`，因此它不是黑盒策略，而是 elaborator 对路径消去的语法糖。

这一章先把 `rw` 用在 goal 和 hypothesis 上，再拆开它的方向、occurrence 匹配和失败信息，最后与 `subst`、`simp`、`grw` 对照。

## 先建立直觉

把 `rw` 想成一个“把 goal 里的某个子项沿方程搬走”的动作。给定 `e : a ≡ b`，`rw e` 在 goal 中找 `a`，把它替换成 `b`，然后要求你给出替换后 goal 的证明。

```
  原 goal:  G[a]                         e : a ≡ b
              │
              │  rw e
              ▼
  新 goal:  G[b]        t : G[b]
              │
              └── rw e t : G[a]
```

方向很重要：

```
  e : a ≡ b        rw e     把 a 换成 b
  e : a ≡ b        rw (← e) 把 b 换成 a
  L = (e₁, e₂)     rw⁻¹ L   把 L 中每个方程都反向
```

对 hypothesis 也一样，但结果是把假设的类型改写：

```
  h : P[a]        e : a ≡ b
       │
       │  rw e at h
       ▼
  h' : P[b]       （h' 是改写后的假设，不是新的全局状态）
```

`rw e t` 和 `rw e at h` 的区别是：前者重写 **goal**，`t` 证明重写后的 goal；后者重写 **`h` 的类型**，返回改写后的 `h`。两者都不修改上下文里的其他假设，也不修改文件中的定义。

## 例 1：基本重写、方向与假设

下面这个文件覆盖 goal 重写、反向重写、假设重写、多方程列表，以及与 `subst` 的对应：

```antt
from std.Nat use zero, suc, zero-add, add_comm, add_assoc, ℕ, ◌+◌
from std.Path use refl, sym, subst, ◌≡◌

t1 : (n : ℕ) → suc (zero + n) ≡ suc n
t1 n = rw zero-add refl

t2 : (n m : ℕ) → n ≡ m → suc m ≡ suc n
t2 n m p = rw (← p)

t3 : (P : ℕ → Type 0) (n : ℕ) → P (zero + n) → P n
t3 P n h = rw zero-add at h

t4 : (a b c : ℕ) → a + (b + c) ≡ a + b + c
t4 a b c = rw (← add_assoc a b c) refl

t4b : (a b : ℕ) → a + b ≡ b + a
t4b a b = rw⁻¹ (add_comm b a) refl

t5 : (n m : ℕ) → n ≡ m → zero + n ≡ m
t5 n m p = rw (zero-add, p) refl

subst_goal : (P : ℕ → Type 0) (n : ℕ) → P n → P (zero + n)
subst_goal P n t = subst (λ x. P x) (sym (zero-add n)) t

subst_hyp : (P : ℕ → Type 0) (n : ℕ) → P (zero + n) → P n
subst_hyp P n h = subst (λ x. P x) (zero-add n) h

subst_term : (P : ℕ → Type 0) (f : (m : ℕ) → P (zero + m)) (n : ℕ) → P n
subst_term P f n = rw zero-add at (f n)
```

运行：

```sh
antt check --no-cache src/Ch16.antt
```

本机输出：

```
src/Ch16.antt: 9 declaration(s) admitted, 0 rejected, 0 with holes
```

逐条读：

- `t1` 的 goal 是 `suc (zero + n) ≡ suc n`。`rw zero-add` 把 goal 中的 `zero + n` 换成 `n`，得到 `suc n ≡ suc n`；省略最后一个参数时，`rw` 自动用 `refl`，所以 `rw zero-add refl` 与 `rw zero-add` 都能通过。
- `t2` 有假设 `p : n ≡ m`，goal 是 `suc m ≡ suc n`。`rw (← p)` 把 `p` 反过来当作 `m ≡ n`，把 goal 中的 `m` 换成 `n`，得到 `suc n ≡ suc n`，再由 `rw` 的默认 `refl` 关闭。
- `t3` 的 goal 是 `P n`，假设 `h : P (zero + n)`。`rw zero-add at h` 把 `h` 的类型从 `P (zero + n)` 改成 `P n`，返回改写后的 `h`，正好证明 goal。
- `t4` 的 goal 是 `a + (b + c) ≡ a + b + c`。`add_assoc a b c` 的类型是 `a + b + c ≡ a + (b + c)`；`rw (← add_assoc a b c)` 把它反向成 `a + (b + c) ≡ a + b + c`，把 goal 左边的 `a + (b + c)` 换成 `a + b + c`，得到 `a + b + c ≡ a + b + c`，于是 `refl` 成立。若写成 `rw (add_assoc a b c) refl`，则会把右边的 `a + b + c` 换成 `a + (b + c)`，同样得到 reflexivity。
- `t4b` 用 `rw⁻¹ (add_comm b a) refl`。`add_comm b a : b + a ≡ a + b`；`rw⁻¹` 把它反向成 `a + b ≡ b + a`，把 goal 左边 `a + b` 换成 `b + a`，剩下 `b + a ≡ b + a`。
- `t5` 的列表 `(zero-add, p)` 先应用 `zero-add`，再应用 `p`。`rw` 按列表顺序各用一次；非方程条目会用来填 side condition。
- `subst_goal` 和 `subst_hyp` 是同一件事的显式 `subst` 写法。`subst_goal` 对应 `rw zero-add t`（在 goal 上重写），`subst_hyp` 对应 `rw zero-add at h`（在假设上重写）。
- `subst_term` 演示 `rw e at t` 中的 `t` 可以是任意可推断类型的项，不一定是局部假设：`rw zero-add at (f n)` 重写 `f n` 的类型。

## 例 2：goal 与 hypothesis 的对应

把例 1 的对应关系单独拿出来：

```antt
from std.Nat use zero, zero-add, ℕ, ◌+◌
from std.Path use refl, sym, subst, ◌≡◌

rw_goal_vs_subst : (P : ℕ → Type 0) (n : ℕ) → P n → P (zero + n)
rw_goal_vs_subst P n h = rw zero-add h

rw_hyp_vs_subst : (P : ℕ → Type 0) (n : ℕ) → P (zero + n) → P n
rw_hyp_vs_subst P n h = rw zero-add at h

subst_goal : (P : ℕ → Type 0) (n : ℕ) → P n → P (zero + n)
subst_goal P n h = subst (λ x. P x) (sym (zero-add n)) h

subst_hyp : (P : ℕ → Type 0) (n : ℕ) → P (zero + n) → P n
subst_hyp P n h = subst (λ x. P x) (zero-add n) h

multi : (n m : ℕ) → n ≡ m → zero + n ≡ m
multi n m p = rw (zero-add, p) refl
```

运行 `antt check --no-cache src/Ch16b.antt`，本机输出：

```
src/Ch16b.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes
```

对应关系可以写成表：

| 目标/假设 | `rw` 写法 | 显式 `subst` 写法 |
| --- | --- | --- |
| 在 goal 上把 `a` 换成 `b` | `rw e t`，`e : a ≡ b` | `subst (λ x. …) (sym e) t`，作为项是 `subst⁻¹ (λ x. …) e t` |
| 在假设 `h : P a` 上把 `a` 换成 `b` | `rw e at h` | `subst (λ x. P x) e h` |
| 反向重写 goal | `rw (← e) t` | 等价于 `rw e` 的反方向；显式写法要交换 `subst`/`subst⁻¹` 的端点 |
| 多方程按顺序各一次 | `rw (e₁, ← e₂, h) t` | 逐个嵌套 `subst`/`subst⁻¹` |
| 整个列表反向 | `rw⁻¹ L t` | 把 `L` 中每个方程的 `subst` 方向反转 |

`subst` 的类型是 `{A : Type ℓ} (P : A → Type ℓ') {x y : A} → x ≡ y → P x → P y`。它沿路径 `p : x ≡ y` 把 `P x` 搬到 `P y`；`subst⁻¹` 则沿同一条路径把 `P y` 搬回 `P x`。`rw` 的目标重写之所以对应 `subst (sym e)`，是因为原 goal 里出现的是 `e` 的左边 `a`，而 `e : a ≡ b`；要从改写后的 `P b` 回到原 goal `P a`，路径方向要反过来。

## 例 3：用 `?` 看剩余 goal，以及 occurrence 规则

### `rw e ?` 显示重写后的 goal

```antt
from std.Nat use zero, suc, zero-add, ℕ, ◌+◌
from std.Path use refl, ◌≡◌

t : (n : ℕ) → suc (zero + n) ≡ suc n
t n = rw zero-add {! refl !}
```

运行 `antt check --no-cache src/Probe16.antt`，本机输出：

```
src/Probe16.antt:5:19: goal ? in `t`
    n : ℕ
  ⊢ suc n ≡ suc n
src/Probe16.antt: 0 declaration(s) admitted, 0 rejected, 1 with holes
```

把 `refl` 换成 `?` 或 `{! ... !}`，检查器会告诉你 `rw zero-add` 之后剩下的 goal。这里是 `suc n ≡ suc n`，所以 `refl` 能关闭它。这个习惯比重读 `rw` 文档更快定位“方向对不对、有没有匹配上”。

### `rw` 取第一个匹配实例

```antt
from std.Nat use zero, zero-add, ℕ, ◌+◌
from std.Path use refl, ◌≡◌

all_occ : (n : ℕ) → zero + (zero + n) ≡ n
all_occ n = rw zero-add refl
```

运行 `antt check --no-cache src/Probe16b.antt`，本机输出（节选）：

```
src/Probe16b.antt:5:25: TypeMismatch: in `all_occ`: expected type `0 + n ≡ n`, but this has type `0 + n ≡ 0 + n`
src/Probe16b.antt:5:16: note: `rw` took the first instance of this equation's side in the goal, `0 + (0 + n)`; 1 other part(s) of the goal are instances that differ from it (in `all_occ`)
src/Probe16b.antt:5:13: note: `rw` rewrote the goal; its last argument is checked against what is left: `0 + n ≡ n` (in `all_occ`)
src/Probe16b.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
```

`rw zero-add` 找到的第一个实例是左边的整个 `0 + (0 + n)`，把它换成 `0 + n`；它没有继续把里层的 `0 + n` 也换掉。于是 `refl` 证明的是 `0 + n ≡ 0 + n`，与剩下的 `0 + n ≡ n` 不符。

要重写两层，可以把方程列两次：`rw (zero-add, zero-add) refl`；也可以改用 `simp zero-add`。两者都在 `Probe16d.antt` 中实测通过（2 declaration admitted）。

如果同一个实例在 goal 中出现两次，`rw` 会把它们一起重写：

```antt
from std.Nat use zero, zero-add, ℕ, ◌+◌
from std.Path use refl, ◌≡◌

all_occ2 : (n : ℕ) → (zero + n) + (zero + n) ≡ n + n
all_occ2 n = rw zero-add refl
```

运行 `antt check --no-cache src/Probe16c.antt`，本机输出：

```
src/Probe16c.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes
```

`rw` 的规则可以记成：取**第一个匹配的实例**，重写这个实例的**所有相同出现**；它不会自动递归重写嵌套的下一层，也不会在多个不同实例之间做搜索。

## 例 4：四类失败与修复

### 4.1 方向错

目标需要把 `n` 换成 `zero + n`，但 `zero-add n : zero + n ≡ n` 的方向是从 `zero + n` 到 `n`。写成 `rw (← zero-add n)` 会把 goal 中的 `n` 换成 `zero + n`，得到 `P (zero + (zero + n))`：

```antt
from std.Nat use zero, zero-add, ℕ, ◌+◌

bad_dir : (P : ℕ → Type 0) (n : ℕ) → P n → P (zero + n)
bad_dir P n h = rw (← zero-add n) h
```

运行 `antt check --no-cache src/Bad16a.antt`，本机输出：

```
src/Bad16a.antt:4:35: TypeMismatch: in `bad_dir`: expected type `P (0 + (0 + n))`, but this has type `P n`
  computed as far as they go, the two types are `P (0 + (0 + n))` (expected) and `P n` (found)
  `0 + n` computes no further: `◌+◌` matches on `n`
src/Bad16a.antt:4:17: note: `rw` rewrote the goal; its last argument is checked against what is left: `P (0 + (0 + n))` (in `bad_dir`)
src/Bad16a.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
```

修复是去掉 `←`：

```antt
from std.Nat use zero, zero-add, ℕ, ◌+◌

good_dir : (P : ℕ → Type 0) (n : ℕ) → P n → P (zero + n)
good_dir P n h = rw (zero-add n) h
```

运行 `antt check --no-cache src/Good16a.antt`，本机输出：

```
src/Good16a.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes
```

注意这里写的是 `rw (zero-add n) h`，不是 `rw zero-add n h`。后者会把 `n` 当作 `rw` 的最后一个证明参数，把 `h` 留在调用外面，导致调用在应用头部无法推断类型，报 `CannotInfer`；`rw` 的列表如果包含带参数的方程，要放在括号里。

### 4.2 找不到 occurrence

`rw zero-add` 需要在 goal 里找到 `zero + ?` 的实例；goal `n ≡ n` 里没有 `zero +`：

```antt
from std.Nat use zero-add, ℕ, ◌+◌
from std.Path use refl, ◌≡◌

bad_occ : (n : ℕ) → n ≡ n
bad_occ n = rw zero-add refl
```

运行 `antt check --no-cache src/Bad16b.antt`，本机输出：

```
src/Bad16b.antt:5:16: RewriteNoOccurrence: `rw`: no part of the goal `n ≡ n` is an instance of `0 + ?0 n`, where each `?n …` is an argument that the equation leaves open (in `bad_occ`)
src/Bad16b.antt:1:31: warning: `◌+◌` is brought in here and nothing in this file uses it: take it off the `use` line
src/Bad16b.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
```

修复有两种：换一个确实含 `zero +` 的 goal，或者去掉无用的 `rw`。把 goal 改成 `zero + n ≡ n` 后，`rw zero-add refl` 在 `Good16b.antt` 中通过（1 declaration admitted）。

### 4.3 需要路径，却给了 `≤`

`rw` 只接受同质路径 `a ≡ b`。`a ≤ b` 是一个数据类型，不是路径类型：

```antt
from std.Nat use ℕ, ◌≤◌

bad_le : (a b : ℕ) → a ≤ b → a ≤ b
bad_le a b h = rw h
```

运行 `antt check --no-cache src/Bad16c.antt`，本机输出：

```
src/Bad16c.antt:4:19: RewriteNeedsPath: `rw` needs a homogeneous path `e : a ≡ b` for an equation; this has type `a ≤ b`, a data type, not a path type (in `bad_le`)
src/Bad16c.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
```

关系重写要用 `grw`。把 `bad_le` 改成 `good_le : (a b c : ℕ) → a ≤ b → b ≤ c → a ≤ c`，体写 `grw (le_trans, p) q`，在 `Good16c.antt` 中通过（1 declaration admitted）。

### 4.4 需要路径，却给了 `↔`

`P ↔ Q` 是 `(P → Q) × (Q → P)`，不是路径。`rw` 拒绝它，并提示改用 `simp`：

```antt
from std.Logic use ◌↔◌

bad_iff : (P Q : Type 0) → (P ↔ Q) → P → Q
bad_iff P Q e p = rw e p
```

运行 `antt check --no-cache src/Bad16d.antt`，本机输出：

```
src/Bad16d.antt:4:22: RewriteNeedsPath: in `bad_iff`: if `e` is to rewrite, and not to fill an argument, use `simp` with the same list (`simp (← e)` for `rw⁻¹ e`): `e` states an `↔`, and `rw` rewrites by paths alone
  `rw` needs a homogeneous path `e : a ≡ b` for an equation; this has type `P ↔ Q`, not a path type
src/Bad16d.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
```

修复是把 `rw e p` 改成 `simp (← e) p`；`Good16d.antt` 通过（1 declaration admitted）。

`simp` 的 `↔` 规则默认把 `P` 重写成 `Q`；`←` 让方向从 `Q` 回到 `P`。这里 goal 是 `Q`，所以 `simp (← e)` 把 `Q` 改写成 `P`，正好让 `p : P` 作为最后一个参数。

## 底层机制：elaborator 与内核

### `rw` 是项，不是脚本

`rw` 是 `Prim` 导出的名字，`rw e t` 在出现位置按期望类型检查。elaborator 的步骤可以概括为：

1. 检查 `e` 的类型。若 `e : a ≡ b`，它是一条同质路径；若 `e` 不是路径类型，报 `RewriteNeedsPath`。
2. 在当前 goal 中寻找 `a` 的实例。寻找在目标的计算形态上进行，可以进入 λ 下面；若没有实例，报 `RewriteNoOccurrence`。
3. 用 `b` 替换找到的实例，得到新 goal `G'`。
4. 检查最后一个参数 `t` 是否证明 `G'`。若 `t` 省略，就按 `rw e refl` 处理，要求 `G'` 由 `refl` 关闭。
5. 返回一个证明原 goal `G` 的项；在核心语言里，它对应 `subst⁻¹` 或 `subst`。

因为 `rw` 是项，所以它可以在更大的项里使用：`f (rw e)`、`rw e ?`、`rw e at (f n)` 都是合法的。它没有“执行后修改全局状态”的副作用；每次调用都只看当前 goal、当前上下文和列表 `L`。

### 列表与方向

`rw` 的列表 `L` 可以包含：

- 方程 `e : a ≡ b`；
- 反向方程 `← e`；
- 非方程项，用来填 side condition；
- 局部假设（当它本身是方程时）。

`rw e₁ e₂` 与 `rw (e₁, e₂)` 不同：前者的 `e₂` 是最后一个证明参数，后者才是列表，按顺序各应用一次；列表里的方程不会自动重复，也不会像 `simp` 那样反复重写到不动点。需要重写嵌套的两层时，要写 `rw (e, e)` 或改用 `simp e`。

`rw⁻¹ L t` 把 `L` 中每个方程都反向。它适合“整个列表都要从右往左”的情况；如果只有某一个方程反向，写 `rw (e₁, ← e₂) t` 更清楚。

### `rw` 与 `subst` 的精确对应

设 `e : a ≡ b`，`P : A → Type`，且 goal 是 `P a`。`rw e t` 把 goal 变成 `P b`，再检查 `t : P b`，最终得到 `P a` 的证明。显式写法示意（完整可运行对照见 `Ch16.antt` 的 `subst_goal`/`subst_hyp`）：

```text
subst (λ x. P x) (sym e) t
```

作为核心项，它对应 `subst⁻¹ (λ x. P x) e t`。`subst (sym e)` 与 `subst⁻¹ e` 在类型上一致，但不一定定义相等；AnTT 的 `rw` 采用后者的计算路径。

对假设 `h : P a`，`rw e at h` 把 `h` 的类型改成 `P b`，返回改写后的 `h`。显式写法示意：

```text
subst (λ x. P x) e h
```

这个对应解释了为什么 `rw` 在 goal 和 hypothesis 上的方向看起来相反：goal 上要从改写后的 `P b` 回到原来的 `P a`，所以 `subst` 的路径方向是 `sym e`；hypothesis 上是从原来的 `P a` 走到 `P b`，所以用 `e`。

### occurrence 匹配与计算

`rw` 在 goal 的计算形态上寻找实例。`Probe16b` 说明了“第一个实例”的含义：goal 是 `0 + (0 + n) ≡ n`，`zero-add` 的左边形如 `0 + ?`。第一个匹配实例是整个左边的 `0 + (0 + n)`；`rw` 把它替换成 `0 + n`，得到 `0 + n ≡ n`，不会再自动把新出现的 `0 + n` 继续替换。

`Probe16c` 说明“相同实例一起重写”：goal 是 `(0 + n) + (0 + n) ≡ n + n`，两个 `0 + n` 都是第一个匹配实例的相同出现，所以一次 `rw zero-add` 会把它们都换成 `n`。

如果定义默认 opaque，goal 中看到的是定义名而不是定义体，`rw` 也看不到定义体里的形状。需要先写 `unfolding f`（或让定义成为 `abbrev`）。这与 Ch 9、Ch 15 的规则一致。

## 对比与取舍

| 工具 | 典型用途 | 方向控制 | 重复与范围 | 限制 |
| --- | --- | --- | --- | --- |
| `rw e t` | 在 goal 上用一条路径重写 | `e` 正向，`← e` 反向 | 列表每项一次；取第一个匹配实例 | 只接受同质路径 `≡`；不做搜索 |
| `rw e at h` | 重写假设或任意项的类型 | 同上 | 返回改写后的项 | 需要 `h` 的类型可推断 |
| `rw⁻¹ L t` | 把整个列表反向 | 全部反向 | 每项一次 | 同样只处理路径 |
| `subst P e u` | 显式沿路径搬运依赖类型的元素 | 由 `e` 决定 | 单个路径，motive 手写 | 要写出 `P`；方向与 `rw` 不同，需要核对 |
| `simp L t` | 反复重写到不动点 | 支持 `←`、`↔` | 从内向外，自动重试 | 可能循环；需要选对规则集 |
| `grw L t` | 重写 `≤`、`⊢` 等关系 | 支持 `←` 与 congruence | 需要 transitivity/congruence | 不是路径重写 |
| `cc L` | 用等式做 congruence closure | 任意方向 | 自动组合等式 | 不处理 `≤`；需要显式参数 |

选择顺序可以记成：单步、方向明确、单次替换时用 `rw`；要反复化简或处理 `↔` 时用 `simp`；要改写关系时用 `grw`；要显式控制依赖类型时用 `subst`。下一章会展开 `simp`、`ruleset`、`search` 和 `grw`。

## 踩雷集锦

1. **错误直觉**：`rw e` 和 `rw (← e)` 只是写法不同，结果一样。  
   **正确认识**：方向决定替换哪一边。`e : a ≡ b` 时，`rw e` 把 `a` 换成 `b`，`rw (← e)` 把 `b` 换成 `a`。`Bad16a` 的 `TypeMismatch` 就是方向反了。

2. **错误直觉**：`rw zero-add` 会把 goal 里所有 `zero + ...` 都递归重写完。  
   **正确认识**：`rw` 取第一个匹配实例，并重写这个实例的所有相同出现；嵌套的下一层要再列一次方程，或改用 `simp`。`Probe16b` 和 `Probe16c` 分别展示了这两种情况。

3. **错误直觉**：`rw` 可以重写 `≤` 或 `↔`。  
   **正确认识**：`rw` 只处理同质路径 `a ≡ b`。`≤` 是数据关系，用 `grw`；`↔` 是函数对，用 `simp`。错误信息是 `RewriteNeedsPath`。

4. **错误直觉**：`rw e t` 和 `rw e at t` 是同一个动作的两种拼写。  
   **正确认识**：`rw e t` 重写 goal，`t` 是改写后 goal 的证明；`rw e at t` 重写 `t` 的类型，返回改写后的项。`Ch16b` 的 `rw_goal_vs_subst` 和 `rw_hyp_vs_subst` 对照了这两种用法。

5. **错误直觉**：`rw` 找不到 occurrence 时，可以靠 `rw` 自己再试一次。  
   **正确认识**：`RewriteNoOccurrence` 表示 goal 里没有方程左边的实例。要么换一个有实例的 goal，要么检查方程方向，要么改用 `subst` 显式写出 motive。

6. **错误直觉**：`rw zero-add n h` 和 `rw (zero-add n) h` 等价。  
   **正确认识**：`rw zero-add n h` 中 `n` 被当成最后一个证明参数，`h` 落在调用之外，报 `CannotInfer`；带参数的方程要放进列表括号里，写 `rw (zero-add n) h`。

## 进阶：再往深一层

### `rw` 为什么不是 Agda 的 `rewrite`

AnTT 的 primer 明确把 Agda 的 `rewrite` 列为“absent on purpose”：Agda 的 `rewrite` 会在上下文中抽象、匹配 `refl`，而 AnTT 的 `rw` 是一个按 goal 检查的项 former。这个区别影响你写证明的方式：

- 在 AnTT 里，`rw` 的结果类型是原 goal；它不接受“重写后留下一个需要继续 tactic 处理的状态”。
- `rw` 不能跨调用保存状态；每次 `rw` 都要重新看当前 goal。
- 因为 `rw` 是项，它可以在 `let`、函数参数、`?` 洞里组合；`rw e ?` 把剩余 goal 变成一个新的 hole。

### 何时用 `subst` 而不是 `rw`

`rw` 适合 goal 或假设里能直接看出方程左边的场景。遇到下面情况时，显式 `subst` 更清楚：

- 需要重写的类型不是 goal 的最外层，而是某个依赖类型的族；
- `rw` 的匹配受到 opaque 定义或已计算掉的项影响；
- 你要把“沿路径搬运”的方向写得很明确，方便读者核对；
- 你需要 `subst₂`、`subst₃` 同时沿两条或三条路径搬运。

`subst` 的代价是要手写 motive `λ x. ...`。在 `Ch16` 的 `subst_goal` 和 `subst_hyp` 里，motive 是 `λ x. P x`；如果 goal 里还有别的参数，motive 要把它们固定住。

### `rw` 的边界

`rw` 不做下面这些事：

- 不做 `≤` 或 `↔` 的重写（用 `grw`、`simp`）；
- 不做 congruence closure（用 `cc`）；
- 不做反向搜索（用 `search`）；
- 不自动重复到不动点（用 `simp`）；
- 不替你展开默认 opaque 的定义（用 `unfolding` 或 `abbrev`）。

把 `rw` 当成“精确、单步、可组合的路径重写项”，比把它当成万能 tactic 更符合 AnTT 的设计。

## 动手练习

1. 把 `Ch16` 的 `t1` 改写成 `subst` 形式，确认它与 `rw zero-add refl` 的类型一致。
2. 在 `Bad16a` 中删掉 `←`，运行 plain check，确认 `Good16a` 通过；再把 `rw (zero-add n) h` 改成 `rw zero-add n h`，记录 `CannotInfer`。
3. 用 `rw (zero-add, zero-add) refl` 证明 `zero + (zero + n) ≡ n`，再改用 `simp zero-add`，比较两种写法的区别。
4. 在 `Probe16` 里把 `{! refl !}` 换成 `?`，运行 `antt check --allow-holes`，记录剩余 goal；再换成 `refl` 做 plain check。
5. 把 `Bad16d` 的 `rw e p` 改成 `simp (← e) p`，再尝试 `simp e p`，解释为什么方向不对。

## 本章重点整理

- `rw e t` 是一个项，按当前 goal 检查；`e : a ≡ b` 时把 goal 中的 `a` 换成 `b`，`t` 证明改写后的 goal。
- `rw e` 等价于 `rw e refl`；`rw e ?` 显示改写后的 goal；`rw (← e)` 反向；`rw⁻¹ L t` 把列表全部反向。
- `rw e at h` 重写假设或任意项 `h` 的类型，返回改写后的项；`rw e t` 只重写 goal。
- `rw` 在 goal 上对应 `subst (λ x. …) (sym e) t`，作为核心项是 `subst⁻¹ (λ x. …) e t`；在假设上对应 `subst (λ x. …) e h`。
- `rw` 取第一个匹配实例，重写该实例的所有相同出现；嵌套匹配要列两次方程或用 `simp`。
- `rw` 只接受同质路径；`≤` 用 `grw`，`↔` 用 `simp`。
- 方向错报 `TypeMismatch`，没有实例报 `RewriteNoOccurrence`，类型不是路径报 `RewriteNeedsPath`；`rw e ?` 是定位问题的第一工具。

## 自我检核

- [ ] 能解释 `rw e t` 与 `rw e at h` 的区别，并各写一个例子。
- [ ] 能写出 `rw` 与 `subst`/`subst⁻¹` 的对应关系，说明 `sym` 为什么出现在 goal 重写里。
- [ ] 能解释 `rw (← e)`、`rw⁻¹ L` 和 `rw (e₁, ← e₂) t` 的方向规则。
- [ ] 能复现 `Bad16a`、`Bad16b`、`Bad16c`、`Bad16d` 并给出修复。
- [ ] 能解释 `Probe16b` 和 `Probe16c` 为什么一个失败、一个通过。
- [ ] 能用 `rw e ?` 查看剩余 goal，并用 `antt check --allow-holes` 检查。
- [ ] 能说明 `rw` 不做哪些事，以及对应该用哪个工具。

## 延伸阅读

- **[AnTT `docs/primer-tactics.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-tactics.md)** — 读 §4.9 全文，重点看 `rw` 的列表、`at`、side condition、与 `subst` 的对应，以及 `rw` 的匹配细节；前提：本章例 1–4。
- **[AnTT `docs/primer.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 §4.9 的简短版本和 §2.5 的路径规则，学 `rw` 在整套语言中的位置；前提：Ch 10 的路径类型。
- **[AnTT `lib/src/Path.antt`](https://github.com/anthropics/rattle/blob/main/antt/lib/src/Path.antt)** — 读 `subst`、`subst⁻¹`、`subst_refl`、`subst-∙` 的定义，学路径消去在库里的具体形式；前提：本章的 `subst` 对照。
- **[AnTT `docs/kernel/cubical.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/cubical.md)** — 读路径、`coe` 与 Kan 操作的规则，理解 `subst` 为什么沿路径搬运依赖类型；前提：Ch 13 的 `coe`/`hcom`。
- **[AnTT `docs/surface-syntax.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — 查 `rw` 的语法位置、列表写法和与 `simp`/`grw` 的区别；前提：本章的术语。

`rw` 解决了“已知一条路径，如何把它用在 goal 或假设上”。下一章把单步重写扩展成规则集和自动搜索：`simp` 反复重写，`ruleset` 组织规则，`search` 反向找证明，`grw` 处理关系重写。

→ [Ch 17：`simp`、规则集与 `search`](./17-simp-ruleset-search.md)
