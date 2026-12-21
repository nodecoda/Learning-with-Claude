# Practice C — Bag、商类型与路径证明

> **目标**：从零定义一个带路径构造子的 HIT `Bag`，证明 `sum` 在 `swap` 下不变，补出 `sum` 的方块计算，再把 `Bag` 商掉得到 `BagQ` 并下降 `sum`。完成后你能独立处理“路径构造子子句的边界”“默认 opaque 定义的 `unfolding`”“`Quot.lift` 的集合条件”这三类问题。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`。本练习在 `/tmp/antt-agent-d-v2-bag` 与 `/tmp/antt-agent-d-v2-bagtest` 中实测，`std` 挂载到 `/data/rattle/antt/lib`。不同 commit 的错误文案和声明计数可能变化。

## 为什么做这个练习？

Ch 14 讲了 HIT 的签名和消去规则，Ch 15 讲了路径、V 类型和 formal composite。但真正写一个 HIT 时，卡点通常不在“知道有路径构造子”，而在下面三件事：

1. **路径构造子的子句必须满足边界**。`swap m n b i` 在 `i = 0` 和 `i = 1` 分别是 `add m (add n b)` 与 `add n (add m b)`，所以 `sum (swap m n b i)` 不能随便填一个值，必须给出一条从 `m + (n + sum b)` 到 `n + (m + sum b)` 的路径。
2. **默认 opaque 让“定义相等”变成显式步骤**。`sum` 是普通定义，`sum (add 2 (add 3 empty)) ≡ 5` 不是自动展开的；证明前要写 `unfolding sum`。同样，`sumQ_mk` 要写 `unfolding sumQ`。
3. **商类型不是普通 `data`**。`BagQ = Quot SumRel` 要把 `SumRel` 变成路径，并用 `Quot.lift` 下降一个函数。`Quot.lift` 的目标必须是集合，所以要先有 `ℕ_set`，再给出 `sum` 尊重 `SumRel` 的证明。

这个练习把 Ch 14 的 `Bag`、`Quot` 与 Ch 15 的路径、方块、`unfolding` 接在一起。参考解答只有 12 个声明，但每一类失败都能在真实检查器里复现。

## 先建立直觉

先把 `Bag` 想成一棵只记录“加入顺序”的树。`add m (add n b)` 和 `add n (add m b)` 是两个不同的点，但 `swap` 给它们之间放了一条路径。`sum` 要把这棵树压成一个数，并且沿着 `swap` 这条路径，把数从 `m + (n + sum b)` 搬到 `n + (m + sum b)`。

```
        i = 0                                   i = 1
  add m (add n b)  ───── swap m n b i ─────▶  add n (add m b)
          │                                          │
        sum                                        sum
          │                                          │
          ▼                                          ▼
  m + (n + sum b)  ─── add_swap m n (sum b) ──▶  n + (m + sum b)

  路径构造子子句：sum (swap m n b i) = add_swap m n (sum b) i
  端点检查：i = 0 时是 m + (n + sum b)，i = 1 时是 n + (m + sum b)
```

`sum_square` 再往上一层：它把 `sum (swap m n b i)` 看成一条关于 `i` 的线，并检查它在 `j = 0` 和 `j = 1` 两个面上都与 `sum (swap m n b i)` 一致。

```
        j = 0: sum (swap m n b i)  ───────────────  j = 1: sum (swap m n b i)
                 ▲                                          ▲
                 │                                          │
        i = 0: m + (n + sum b)  ──── sum (swap ... i) ────  i = 1: n + (m + sum b)
```

商类型再往上一层：`BagQ = Quot SumRel` 把“`sum` 相等的 `Bag`”连成路径。下降函数 `sumQ : BagQ → ℕ` 必须证明：只要 `SumRel b c`，就有 `sum b ≡ sum c`。因为 `SumRel b c` 定义上就是 `sum b ≡ sum c`，这个证明是 `λ a b p. p`。

```
  Bag                         BagQ = Quot SumRel
  add m (add n b)  ──mk──▶   mk (add m (add n b))
         │                           │
       sum                         sumQ
         │                           │
         ▼                           ▼
      ℕ  ◀──────  sumQ_mk  ───────  ℕ
```

## 动手练习

在 `~/antt-practice-c/` 建项目：

```
~/antt-practice-c/
├── antt-project.json
└── src/
    ├── Lib.antt
    └── Bag.antt
```

`antt-project.json`：

```json
{
  "name": "agent_d_bag",
  "src": "src",
  "mounts": {
    "std": "/data/rattle/antt/lib"
  }
}
```

`src/Lib.antt` 的内容是 `mod Bag`，让检查器把 `src/Bag.antt` 当作模块。`src/Bag.antt` 要从 `std.Nat`、`std.Path`、`std.Quot` 导入所需名字。

### 核心声明

在 `src/Bag.antt` 中完成下面 10 个核心声明：

1. `Bag`：点构造子 `empty`、`add`，路径构造子 `swap`。
2. `add_swap`：`(m n k : ℕ) → m + (n + k) ≡ n + (m + k)`。
3. `sum : Bag → ℕ`，包含 `empty`、`add`、`swap` 三个子句。
4. `sum_swap`：证明 `sum (add m (add n b)) ≡ sum (add n (add m b))`。
5. `sum_square`：证明 `sum (swap m n b i)` 形成的方块满足四个面的边界。
6. `SumRel : Bag → Bag → Type 0`，定义为 `sum b ≡ sum c`。
7. `BagQ = Quot SumRel`。
8. `sumQ : BagQ → ℕ`，用 `lift ℕ_set sum (λ a b p. p)`。
9. `sumQ_mk`：`sumQ (mk b) ≡ sum b`。
10. `sumQ_swap`：证明 `sumQ (mk (add m (add n b))) ≡ sumQ (mk (add n (add m b)))`。

### 加分声明

完成核心任务后，再写：

- `size : Bag → ℕ`，只数 `add` 的个数；
- `size_swap`：`size (add m (add n b)) ≡ size (add n (add m b))`。

`size` 的 `swap` 子句要返回一条 `suc (suc (size b)) ≡ suc (suc (size b))` 的路径，`refl` 足够，但记得 `unfolding size`。

## 分段实作指导

1. **先写 `Bag` 和 `add_swap`**。`Bag` 的 `swap` 签名是 `(m n : ℕ) (b : Bag) (i : 𝕀) → Bag [ i = 0 ↦ add m (add n b) | i = 1 ↦ add n (add m b) ]`。`add_swap` 先用 `sym (add_assoc m n k)`，再用 `ap (λ x. x + k) (add_comm m n)`，最后接 `add_assoc n m k`。
2. **写 `sum` 的三个子句**。先把 `sum (swap m n b i)` 留成 `?`，运行 `antt check --allow-holes --no-cache src/BagStart.antt`，读 goal 里的 `boundary` 行。goal 会告诉你需要 `m + (n + sum b)` 到 `n + (m + sum b)` 的路径。
3. **填 `sum` 的 `swap` 子句和 `sum_swap`**。`sum (swap m n b i)` 用 `add_swap m n (sum b) i`。`sum_swap` 用 `ap sum (λ i. swap m n b i)`：把 `swap` 这条路径沿 `sum` 映射过去。
4. **写 `sum_square`**。签名里用 `unfold sum in ((i j : 𝕀) → ℕ [ ... ])`，签名下写 `unfolding sum`，体写 `sum (swap m n b i)`。这一步检查方块的两个 `i` 面和两个 `j` 面。
5. **做商类型**。先定义 `SumRel` 和 `BagQ`，再写 `sumQ`、`sumQ_mk`、`sumQ_swap`。`sumQ_mk` 和 `sumQ_swap` 的签名下都要写 `unfolding sumQ`；`sumQ_swap` 用 `ap sumQ (sound (sum_swap m n b))`。

## 工作模式：先留洞看 goal

先写下面的 `BagStart.antt`，把 `sum` 的 `swap` 子句和 `sum_swap` 留成 `?`：

```antt
from std.Nat use zero, suc, add_assoc, add_comm, ℕ, ℕ_set, ◌+◌
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌
from std.Quot use Quot, mk, lift, sound

data Bag : Type 0 where
  empty : Bag
  add : ℕ → Bag → Bag
  swap : (m n : ℕ) (b : Bag) (i : 𝕀) → Bag [ i = 0 ↦ add m (add n b) | i = 1 ↦ add n (add m b) ]

sum : Bag → ℕ
sum empty = zero
sum (add n b) = n + sum b
sum (swap m n b i) = ?

sum_swap : (m n : ℕ) (b : Bag) → sum (add m (add n b)) ≡ sum (add n (add m b))
sum_swap m n b = ?
```

在 `src/Lib.antt` 写 `mod BagStart`，运行：

```sh
antt check --allow-holes --no-cache src/BagStart.antt
```

本机输出：

```
src/BagStart.antt:13:22: goal ? in `sum`
    m : ℕ
    n : ℕ
    b : Bag
    i : 𝕀
    boundary i = 0 ↦ m + (n + sum b) | i = 1 ↦ n + (m + sum b)
  ⊢ ℕ
  accepted for now, checked again when this hole is filled: `sum (swap m n b i) = ?`
src/BagStart.antt:16:18: goal ? in `sum_swap`
    m : ℕ
    n : ℕ
    b : Bag
  ⊢ sum (add m (add n b)) ≡ sum (add n (add m b))
src/BagStart.antt: 1 declaration(s) admitted, 0 rejected, 2 with holes (admitted by their signatures: --allow-holes)
```

读 goal 的要点：

- `sum (swap m n b i)` 的期望类型是 `ℕ`，但 `boundary` 行说明它必须在 `i = 0` 和 `i = 1` 两个面上分别计算成 `m + (n + sum b)` 和 `n + (m + sum b)`。所以返回的是一个路径，不是普通数。
- `sum_swap` 的 goal 是两条 `sum` 结果之间的路径。`swap m n b` 本身就是从 `add m (add n b)` 到 `add n (add m b)` 的路径，`ap sum` 可以直接把它送过去。

## 中间检查点

### 检查点 1：`sum` 和 `sum_swap`

填完两个洞后，`BagSum.antt` 应当通过：

```antt
from std.Nat use zero, add_assoc, add_comm, ℕ, ◌+◌
from std.Path use ap, sym, ◌∙◌, ◌≡◌

data Bag : Type 0 where
  empty : Bag
  add : ℕ → Bag → Bag
  swap : (m n : ℕ) (b : Bag) (i : 𝕀) → Bag [ i = 0 ↦ add m (add n b) | i = 1 ↦ add n (add m b) ]

abbrev add_swap : (m n k : ℕ) → m + (n + k) ≡ n + (m + k)
add_swap m n k = sym (add_assoc m n k) ∙ ap (λ x. x + k) (add_comm m n) ∙ add_assoc n m k

sum : Bag → ℕ
sum empty = zero
sum (add n b) = n + sum b
sum (swap m n b i) = add_swap m n (sum b) i

sum_swap : (m n : ℕ) (b : Bag) → sum (add m (add n b)) ≡ sum (add n (add m b))
sum_swap m n b = ap sum (λ i. swap m n b i)
```

运行 `antt check --no-cache src/BagSum.antt`，本机输出：

```
src/BagSum.antt: 4 declaration(s) admitted, 0 rejected, 0 with holes
```

### 检查点 2：闭式 `sum` 计算

`sum` 默认 opaque，闭式项上的计算也要显式展开。下面的 `BagClosed.antt` 检查 `sum (add 2 (add 3 empty)) ≡ 5`：

```antt
from std.Nat use zero, suc, add_assoc, add_comm, ℕ, ◌+◌
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

data Bag : Type 0 where
  empty : Bag
  add : ℕ → Bag → Bag
  swap : (m n : ℕ) (b : Bag) (i : 𝕀) → Bag [ i = 0 ↦ add m (add n b) | i = 1 ↦ add n (add m b) ]

abbrev add_swap : (m n k : ℕ) → m + (n + k) ≡ n + (m + k)
add_swap m n k = sym (add_assoc m n k) ∙ ap (λ x. x + k) (add_comm m n) ∙ add_assoc n m k

sum : Bag → ℕ
sum empty = zero
sum (add n b) = n + sum b
sum (swap m n b i) = add_swap m n (sum b) i

sum_closed : sum (add (suc (suc zero)) (add (suc (suc (suc zero))) empty)) ≡ suc (suc (suc (suc (suc zero))))
unfolding sum
sum_closed = refl
```

运行 `antt check --no-cache src/BagClosed.antt`，本机输出：

```
src/BagClosed.antt: 4 declaration(s) admitted, 0 rejected, 0 with holes
```

## 失败测试：三种常见错误

### 失败 1：漏掉路径构造子的子句

删掉 `sum (swap ...)` 子句后，`sum` 不覆盖 `swap` 的情况：

```antt
from std.Nat use zero, add_assoc, add_comm, ℕ, ◌+◌
from std.Path use ap, sym, ◌∙◌, ◌≡◌

data Bag : Type 0 where
  empty : Bag
  add : ℕ → Bag → Bag
  swap : (m n : ℕ) (b : Bag) (i : 𝕀) → Bag [ i = 0 ↦ add m (add n b) | i = 1 ↦ add n (add m b) ]

abbrev add_swap : (m n k : ℕ) → m + (n + k) ≡ n + (m + k)
add_swap m n k = sym (add_assoc m n k) ∙ ap (λ x. x + k) (add_comm m n) ∙ add_assoc n m k

sum : Bag → ℕ
sum empty = zero
sum (add n b) = n + sum b

sum_swap : (m n : ℕ) (b : Bag) → sum (add m (add n b)) ≡ sum (add n (add m b))
sum_swap m n b = ap sum (λ i. swap m n b i)
```

运行 `antt check --no-cache src/BagBad1.antt`，本机输出：

```
src/BagBad1.antt:13:5: MissingCases: no clause covers the case `sum (swap m n b _)`, and its index equations do not rule it out; write the clause `sum (swap m n b _) = …` (in `sum`)
src/BagBad1.antt:16:1: DependsOnUnadmitted: 1 declaration that depends on `sum`, which was rejected, was not checked: sum_swap
src/BagBad1.antt: 2 declaration(s) admitted, 2 rejected, 0 with holes
```

`MissingCases` 直接指出缺的是 `swap` 子句；`sum_swap` 因为依赖被拒绝的 `sum`，也跟着被拒绝。

### 失败 2：`swap` 子句的端点不对

把 `sum (swap ...)` 写成 `(refl {a = m + (n + sum b)}) i`。这条路径在 `i = 0` 处是 `m + (n + sum b)`，在 `i = 1` 处仍然是 `m + (n + sum b)`，但 `swap` 的 `i = 1` 端要求 `n + (m + sum b)`：

```antt
from std.Nat use zero, ℕ, ◌+◌
from std.Path use refl

data Bag : Type 0 where
  empty : Bag
  add : ℕ → Bag → Bag
  swap : (m n : ℕ) (b : Bag) (i : 𝕀) → Bag [ i = 0 ↦ add m (add n b) | i = 1 ↦ add n (add m b) ]

sum : Bag → ℕ
sum empty = zero
sum (add n b) = n + sum b
sum (swap m n b i) = (refl {a = m + (n + sum b)}) i
```

运行 `antt check --no-cache src/BagBad4.antt`，本机输出：

```
src/BagBad4.antt:12:23: BoundaryMismatch: in `sum`: make the case `sum (swap m n b i)` compute to the wanted value on the face `i = 1`, or change the end point's clause; match a later argument alike in the two clauses
  computed as far as they go, the two values are `m + (n + sum b)` (found) and `n + (m + sum b)` (required)
  on the face `i = 1` the case `sum (swap m n b i)` gives `m + (n + sum b)`, where `n + (m + sum b)` is wanted (at type `ℕ`): a clause for the path constructor `swap` must agree there with the clauses for its end points
  `n + sum b` computes no further: `◌+◌` matches on `sum b`
src/BagBad4.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes
```

### 失败 3：忘记 `unfolding sum`

把 `BagClosed.antt` 里的 `unfolding sum` 删掉：

```antt
from std.Nat use zero, suc, add_assoc, add_comm, ℕ, ◌+◌
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

data Bag : Type 0 where
  empty : Bag
  add : ℕ → Bag → Bag
  swap : (m n : ℕ) (b : Bag) (i : 𝕀) → Bag [ i = 0 ↦ add m (add n b) | i = 1 ↦ add n (add m b) ]

abbrev add_swap : (m n k : ℕ) → m + (n + k) ≡ n + (m + k)
add_swap m n k = sym (add_assoc m n k) ∙ ap (λ x. x + k) (add_comm m n) ∙ add_assoc n m k

sum : Bag → ℕ
sum empty = zero
sum (add n b) = n + sum b
sum (swap m n b i) = add_swap m n (sum b) i

sum_closed : sum (add (suc (suc zero)) (add (suc (suc (suc zero))) empty)) ≡ suc (suc (suc (suc (suc zero))))
sum_closed = refl
```

运行 `antt check --no-cache src/BagBad5.antt`，本机输出（节选）：

```
src/BagBad5.antt:18:14: TypeMismatch: in `sum_closed`: write the line `unfolding sum` under the signature, as its one such line: a trial run with it got past this refusal
  `sum` does not unfold here: ...
  expected type `sum (add 2 (add 3 empty)) ≡ 5`, but this has type `sum (add 2 (add 3 empty)) ≡ sum (add 2 (add 3 empty))`
src/BagBad5.antt: 3 declaration(s) admitted, 1 rejected, 0 with holes
```

这里的关键不是 `refl` 写错，而是 `sum` 没有展开：`refl` 只能证明两边是同一个 `sum` 项。错误信息已经给出修复行。

## 参考解答

<details>
<summary>展开：完整 src/Bag.antt 与本机 check 输出</summary>

```antt
from std.Nat use zero, suc, add_assoc, add_comm, ℕ, ℕ_set, ◌+◌
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌
from std.Quot use Quot, mk, lift, sound

data Bag : Type 0 where
  empty : Bag
  add : ℕ → Bag → Bag
  swap : (m n : ℕ) (b : Bag) (i : 𝕀) → Bag [ i = 0 ↦ add m (add n b) | i = 1 ↦ add n (add m b) ]

abbrev add_swap : (m n k : ℕ) → m + (n + k) ≡ n + (m + k)
add_swap m n k = sym (add_assoc m n k) ∙ ap (λ x. x + k) (add_comm m n) ∙ add_assoc n m k

sum : Bag → ℕ
sum empty = zero
sum (add n b) = n + sum b
sum (swap m n b i) = add_swap m n (sum b) i

sum_swap : (m n : ℕ) (b : Bag) → sum (add m (add n b)) ≡ sum (add n (add m b))
sum_swap m n b = ap sum (λ i. swap m n b i)

sum_square : (m n : ℕ) (b : Bag) → unfold sum in ((i j : 𝕀) → ℕ [
    i = 0 ↦ m + (n + sum b)
  | i = 1 ↦ n + (m + sum b)
  | j = 0 ↦ sum (swap m n b i)
  | j = 1 ↦ sum (swap m n b i) ])
unfolding sum
sum_square m n b i j = sum (swap m n b i)

size : Bag → ℕ
size empty = zero
size (add _ b) = suc (size b)
size (swap m n b i) = suc (suc (size b))

size_swap : (m n : ℕ) (b : Bag) → size (add m (add n b)) ≡ size (add n (add m b))
unfolding size
size_swap m n b = refl

abbrev SumRel : Bag → Bag → Type 0
SumRel b c = sum b ≡ sum c

abbrev BagQ : Type 0
BagQ = Quot SumRel

sumQ : BagQ → ℕ
sumQ = lift ℕ_set sum (λ a b p. p)

sumQ_mk : (b : Bag) → sumQ (mk b) ≡ sum b
unfolding sumQ
sumQ_mk b = refl

sumQ_swap : (m n : ℕ) (b : Bag)
    → sumQ (mk (add m (add n b))) ≡ sumQ (mk (add n (add m b)))
unfolding sumQ
sumQ_swap m n b = ap sumQ (sound (sum_swap m n b))
```

在项目根目录运行：

```sh
antt check --no-cache src
```

本机输出：

```
src/Bag.antt: 12 declaration(s) admitted, 0 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_d_bag`: 2 module(s), 12 declaration(s) admitted, 0 not, with 14 module(s) of its dependencies (14 elaborated)
antt-project.json: 1 library checked together: 2 module(s), 12 declaration(s) admitted, 0 not, in 0.33 s
```

逐条说明：

- `sum (swap m n b i)` 返回 `add_swap m n (sum b) i`。在 `i = 0` 处计算为 `m + (n + sum b)`，在 `i = 1` 处计算为 `n + (m + sum b)`，正好是 `sum` 的两个点子句。
- `sum_swap m n b` 是 `ap sum (λ i. swap m n b i)`。`swap m n b` 是 `add m (add n b)` 到 `add n (add m b)` 的路径，`ap sum` 把它送到 `sum` 的结果之间。
- `sum_square` 的签名用 `unfold sum in ((i j : 𝕀) → ℕ [ ... ])`，因为 `sum` 是 opaque，方块的面类型需要在检查签名时展开一次。签名下的 `unfolding sum` 让声明体检查时也能展开 `sum`。`sum_square m n b i j = sum (swap m n b i)` 与 `j = 0`、`j = 1` 两个面一致，所以通过。
- `size` 只数 `add`；`size (swap m n b i)` 的边界是 `suc (suc (size b))` 到 `suc (suc (size b))`，`refl` 足够。`size_swap` 需要 `unfolding size`。
- `SumRel b c = sum b ≡ sum c`；`Quot SumRel` 是集合商。`sumQ = lift ℕ_set sum (λ a b p. p)`：`ℕ_set` 证明目标 `ℕ` 是集合，`sum` 是代表上的函数，`λ a b p. p` 是 `SumRel a b → sum a ≡ sum b` 的证明。
- `sumQ_mk` 展开 `sumQ` 后是 `lift ... (mk b) ≡ sum b`，`lift` 的 β 规则直接给出 `sum b`，所以 `refl`。`sumQ_swap` 用 `Quot.sound` 把 `sum_swap` 变成 `mk ... ≡ mk ...` 的路径，再用 `ap sumQ`。

</details>

## 卡点提示

1. **`sum (swap ...)` 的 goal 里出现 `boundary`**：不要尝试返回 `zero` 或 `refl`。先看 `boundary` 的两个端点，再找一条从左边到右边的路径；`add_swap m n (sum b)` 正好是这个类型。
2. **`sum_swap` 写成 `refl` 不通过**：`sum (add m (add n b))` 和 `sum (add n (add m b))` 在变量 `m`、`n` 上不会自动相等。用 `ap sum (λ i. swap m n b i)`，让 `swap` 自己提供路径。
3. **`sum_square` 的签名报 `sum` 不展开**：签名本身要写 `unfold sum in ...`，签名下还要写一行 `unfolding sum`。前者让类型计算，后者让声明体计算。
4. **`sumQ` 的 `lift` 报缺少集合证明**：`Quot.lift` 的目标类型必须是集合。导入 `ℕ_set`，写成 `lift ℕ_set sum (λ a b p. p)`。
5. **`sumQ_mk` 写 `refl` 却被拒绝**：检查签名下有没有 `unfolding sumQ`。`sumQ` 是普通定义，默认不展开；展开后 `lift` 在 `mk b` 上才计算成 `sum b`。

## 加分挑战

1. **`size` 与 `size_swap`**：在参考解答中已经给出。再尝试证明 `size (add m (add n b)) ≡ size (add n (add m b))` 时，如果不写 `unfolding size`，观察 `TypeMismatch` 的两边。
2. **`Bag` 上的另一个函数**：定义 `total : Bag → ℕ`，把 `add` 子句写成 `suc (total b)`（不累加 `n`），证明 `total` 在 `swap` 下不变。它比 `sum` 更简单，适合检查你是否理解了边界。
3. **商上的相等**：证明 `(m n : ℕ) (b : Bag) → mk (add m (add n b)) ≡ mk (add n (add m b))`。提示：`Quot.sound` 需要 `SumRel` 的证明，也就是 `sum_swap m n b`。
4. **两层方块**：把 `sum_square` 的 `j` 面改成 `j = 0 ↦ sum (swap m n b i)` 与 `j = 1 ↦ sum (add n (add m b))`，观察哪些面仍然成立，哪些需要修改类型。
5. **集合截断对照**：阅读 `std.SetTrunc` 的 `∥◌∥₂`，比较 `Quot` 与集合截断的构造子。`Quot` 有 `mk` 和关系路径，`∥◌∥₂` 只有 `∣◌∣₂`、`hub`、`spoke`。

## 对比与取舍

| 方案 | 表示 | 识别什么 | 代价 |
| --- | --- | --- | --- |
| 直接 HIT `Bag` | `empty`、`add`、`swap` 路径构造子 | 只识别 `swap` 生成的交换路径 | 路径构造子子句必须检查边界；不是所有重排都自动相等 |
| 商类型 `BagQ = Quot SumRel` | `Quot` 的 `mk` 与 `sound` | 把所有 `sum` 相等的 `Bag` 连成路径 | 目标必须是集合才能用 `lift`；`Quot` 自身带 `hub`/`spoke` |
| 集合截断 `∥ Bag ∥₂` | `∣◌∣₂`、`hub`、`spoke` | 把所有 `Bag` 压成集合，不加入关系 | 只得到集合性，不记录 `sum` 相等的关系 |
| 普通 `data` 加函数 `sum` | 只有 `empty`、`add` | 不识别交换 | 无法在类型里表达 `add m (add n b)` 与 `add n (add m b)` 的路径 |

本练习选择“先定义 HIT `Bag`，再用 `Quot SumRel` 商掉”的路线：前者训练路径构造子和方块，后者训练商类型和集合条件。两步分开，错误更便于定位。

## 踩雷集锦

1. **错误直觉**：路径构造子子句可以随便返回一个同类型的值，只要类型对就行。  
   **正确认识**：路径构造子子句还必须满足端点边界。`sum (swap m n b i)` 在 `i = 0` 和 `i = 1` 必须分别计算成两个点子句；否则报 `BoundaryMismatch`。

2. **错误直觉**：`sum` 是普通函数，检查器会自动展开。  
   **正确认识**：AnTT 的定义默认 opaque。证明 `sum (add ...) ≡ ...` 时，签名下要写 `unfolding sum`；否则 `refl` 只能看到 `sum ... ≡ sum ...`。

3. **错误直觉**：`Quot.lift` 可以把任意函数下降到商。  
   **正确认识**：`Quot.lift` 的目标必须是集合，并且要证明函数尊重关系。`sumQ = lift ℕ_set sum (λ a b p. p)` 同时满足这两个条件。

4. **错误直觉**：`sum_swap` 可以直接用 `refl`。  
   **正确认识**：`swap` 是一条非平凡路径；要用 `ap sum (λ i. swap m n b i)` 把它沿 `sum` 映射过去。

5. **错误直觉**：`sum (swap m n b i)` 写成 `refl i` 也可以。  
   **正确认识**：`refl` 的隐式端点 `{a}` 在这里没有被唯一确定，报 `unsolved ?0`。要写完整的 `add_swap m n (sum b) i`。

## 进阶：再往深一层

`sum_square` 的类型是 `unfold sum in ((i j : 𝕀) → ℕ [ ... ])`。它本质上是一个 extension type：两个 `i` 面给出 `swap` 的端点，两个 `j` 面给出同一条 `sum (swap m n b i)`。这个方块在 Ch 13 的 Kan 操作里就是 `hcom`/`coe` 会作用的对象；在 Ch 15 的 formal composite 里，它对应“类型层面保留面与 tube”的想法。

`Quot` 的构造子是 `mk`、`eq`、`hub`、`spoke`；`std.Quot` 把 `eq` 包装成 `sound`，用于从关系证明得到路径。`Quot-set` 用 `HubSpoke.hub_spoke→set` 证明商是集合；`Quot.lift` 的 β 规则在 `mk a` 上定义计算。读 `std.Quot` 的源码可以看到 `Quot.ind`、`Quot.lift`、`Quot.exists_rep` 怎样分别处理命题族、集合和代表存在性。

如果要继续扩展，可以把 `SumRel` 换成“多重集相等”的关系，或者证明 `sumQ` 与 `Bag` 上的加法兼容。那时你会遇到 `Quot.lift₂`、`Quot.ind₂` 和更多的 `unfolding` 行。

## 延伸练习

1. 把 `Bag` 的 `swap` 路径构造子改成 `swap3`，交换三个相邻元素，写出 `sum` 的子句和 `sum_swap3`。
2. 定义 `bag_map : (ℕ → ℕ) → Bag → Bag`，并证明 `sum (bag_map f b) ≡ ...` 的合适版本（先想清楚 `sum` 是否与任意 `f` 兼容）。
3. 在 `BagQ` 上定义 `doubleQ : BagQ → BagQ`，用 `Quot.lift` 或 `Quot.ind` 下降 `Bag` 上的加倍操作。
4. 用 `antt report --no-cache src/Bag.antt` 查看每个声明的 elaboration/kernel 步数，找出最贵的一个并解释原因。

## 本章重点整理

- `Bag` 是一个 HIT：`empty`、`add` 是点构造子，`swap` 是路径构造子，边界是 `add m (add n b)` 与 `add n (add m b)`。
- 消去器处理 `swap` 时必须给出满足两个端点的路径；`sum (swap m n b i)` 用 `add_swap m n (sum b) i`。
- `sum_swap` 用 `ap sum` 把 `swap` 路径送过 `sum`；`sum_square` 用 `unfold sum in ...` 和 `unfolding sum` 检查方块边界。
- 默认 opaque 让 `unfolding sum`、`unfolding sumQ`、`unfolding size` 成为证明的一部分。
- `Quot SumRel` 把 `sum` 相等的 `Bag` 连成路径；`Quot.lift` 要求目标集合和关系相容性。
- `sumQ_mk` 由 `lift` 的 β 规则计算；`sumQ_swap` 用 `Quot.sound` 和 `ap sumQ`。

## 自我检核

- [ ] 能写出 `Bag` 的三个构造子和 `swap` 的边界。
- [ ] 能解释 `sum (swap m n b i)` 为什么不能返回 `zero` 或 `refl`。
- [ ] 能写出 `add_swap` 并说明每一步使用的 `add_assoc`/`add_comm`。
- [ ] 能写出 `sum_square` 的签名和 `unfolding sum`，并说明四个面。
- [ ] 能解释 `sumQ = lift ℕ_set sum (λ a b p. p)` 中每个参数的作用。
- [ ] 能复现 `MissingCases`、`BoundaryMismatch`、`TypeMismatch` 三类失败并给出修复。
- [ ] 能说明 `Bag`、`BagQ`、`∥ Bag ∥₂` 三者的区别。

## 延伸阅读

- **[AnTT `docs/kernel/hits.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/hits.md)** — 读 “Scope”“Set quotients and set truncation, inside the schema”，学 Cavallo–Harper schema 对路径构造子、边界和集合商的限制；前提：Ch 14 的 HIT 直觉和本练习的 `Bag`。
- **[AnTT `docs/primer-cubes.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-cubes.md)** — 读 “The forms” 中 extension types、faces、path constructors 的条目，学方块和路径构造子的源语言写法；前提：Ch 12–13。
- **[AnTT `lib/src/Quot.antt`](https://github.com/anthropics/rattle/blob/main/antt/lib/src/Quot.antt)** — 读 `Quot`、`mk`、`sound`、`lift`、`Quot-set`、`Quot.ind`，学集合商怎样由 hub/spoke 构造；前提：本练习的 `BagQ`。
- **[AnTT `lib/src/HubSpoke.antt`](https://github.com/anthropics/rattle/blob/main/antt/lib/src/HubSpoke.antt)** — 读 `hub_spoke→set`、`set_hub`、`set_spoke`，学为什么 `hub`/`spoke` 能把类型压成集合；前提：Ch 14 的 `S¹` 和 `Quot`。
- **[Cavallo & Harper, *Higher inductive types in cubical computational type theory*](https://doi.org/10.1145/3290314)** — 读 §3 的签名和 §7 的集合商/截断构造，学本练习的 `Bag` 和 `Quot` 在论文 schema 中的位置；前提：读完 `docs/kernel/hits.md`。

本章把 HIT、路径构造子、方块和商类型串成一个可检查的小库。下一章进入 `rw`，把“沿路径重写目标或假设”变成日常证明工具。

→ [Ch 16：`rw` 与等式推理](./16-rw-equational-reasoning.md)
