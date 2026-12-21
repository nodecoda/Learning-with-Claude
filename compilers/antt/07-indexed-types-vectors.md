# Ch 7 — 索引类型与向量

> **目标**：分清参数与索引，读懂 `Vec A n`、`Fin n` 这类索引族的声明和构造子；掌握 motive 绑定索引、索引方程求解、`elim ... as` 的写法，能证明长度保持（`vlen`、`append`、`vmap`），并能解释 `IndexEquationNotSolved`、`TypeMismatch` 在索引上的含义。

> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，本机 release 构建；Ubuntu 26.04.1 LTS（x86-64）、8 核、15 GiB RAM。本章所有 `antt` 命令与输出均为本机实测；命令统一加 `--no-cache` 以获得可复现输出，耗时和项目统计会随机器变化。本机 `lib/src` 中没有 `Vec`，本章自定义最小 `Vec`，定义与 `docs/primer/src/Snippets.antt` 一致。

## 为什么需要这个？

普通列表 `List A` 的长度是运行时数据：`nil` 和 `cons x xs` 都是 `List A`，长度信息不在类型里。写 `head : List A → A` 时，空列表没有元素可返回；写 `append` 时，结果长度是 `length xs + length ys`，但类型只能写 `List A`。索引族（indexed families）把长度放进类型：

```
List A                     Vec A n
──────                     ───────
nil  : List A              nil  : Vec A zero
cons : A → List A → List A cons : {n : ℕ} → A → Vec A n → Vec A (suc n)
```

`Vec A n` 的 `n` 是索引，不是参数：同一个 `Vec` 类型构造子可以落在不同索引上。于是：

- `vhead : Vec A (suc n) → A` 只接受非空向量，`Vec A zero` 不可能传进来；
- `vtail : Vec A (suc n) → Vec A n` 返回的向量长度少一；
- `append : Vec A m → Vec A n → Vec A (m + n)` 在类型里保留长度；
- `vmap : (A → B) → Vec A n → Vec B n` 在类型里保证映射不改变长度；
- `vfilter_len` 可以返回 `(k : ℕ) × Vec A k`，让过滤后的长度和向量一起存在。

历史上，Agda、Lean 和 Coq/Rocq 都把索引族作为归纳类型的一部分；依赖模式匹配（dependent pattern matching）让 `vhead (cons x xs) = x` 这样的子句直接可用。但在立方类型论（cubical type theory）里，索引族的处理并不统一：`docs/kernel/indexed-families.md` 记录，cctt 没有 indexed inductives，cooltt 只支持 `ℕ` 和 `S¹`；很多立方内核用 `Path` 编码索引，代价是 `Path` 的 J 只在“up to a path”的意义上计算，不能直接支撑依赖模式匹配降到 eliminator 后所需的定义相等。

AnTT 选择 Cavallo–Harper 的 indexed families 方案，并把“索引位置”放进内核签名。`docs/kernel/indexed-families.md` 把候选方案列为三类：

1. **内核没有索引**：索引编码成 `Path` 字段；`Vec`、`Fin`、`≤` 都只能编码，索引细化的子句不能靠计算成立。
2. **只有 `Id` 有索引位置**：其余索引族编码成带 `Id` 字段的类型；子句可以通过 `Id` 的 J 计算，但每个构造子多一个证明字段，正规形里多一次 J 绕行。
3. **CH 的索引位置**：内核原生支持索引族；变量索引的 split 直接由 ι 规则给出，其他索引方程通过 `Id` 和精确 J 解决。

AnTT 选了第 3 种。它让写出来的依赖模式匹配子句“按计算成立”，不需要 Swan 的 cofibration 装置，也不需要给每个构造子塞一个证明字段。代价在官方文档里写得很清楚：`subst (Vec A) p v` 不会定义相等地等于 `v`，即使 `p` 是 `refl`；沿参数线做 `coe` 可能留下 `fcoe` 节点；索引类型的闭项可能以 `fcoe` 或 `fhcom` 开头；对 `subst` / `rw` / `coe` 移动过的索引值做递归，可能很早碰到 step limit（已知故障）。这些不是本章示例会触发的日常路径，但读 `antt print` 和 `docs/kernel/indexed-families.md` 时会遇到。

这一章的主线是：索引让类型更精确，代价是匹配时必须解索引方程，motive 必须把索引绑进来。看懂这两点，`Vec` 的 `vhead`、`append`、`vmap` 和 `Fin` 的 `room` 就都是同一套机制的不同实例。

## 先建立直觉

先看参数和索引在声明里的位置，再看匹配时 motive 如何把索引变成变量：

```
data Vec (A : Type 0) : ℕ → Type 0 where
          ^^^^^^^^   ^^^
          参数       索引
          （不变）    （随构造子变化）

构造子的 target index：
  nil  : Vec A zero                    -> 目标索引 = zero
  cons : {n : ℕ} → A → Vec A n → Vec A (suc n)
                                         ^^^^^^^^
                                         目标索引 = suc n

匹配 v : Vec A n 时：
  elim v as (λ k w. M k w)
                 ^   ^
                 索引 被匹配值
  motive 先绑定索引 k，再绑定值 w；每个 case 在目标里得到 k = 构造子的目标索引

索引方程：
  nil  分支：zero = n
  cons 分支：suc m = n   （m 是 cons 的隐式字段）
  如果 n 在 elim 外面已绑定，方程解不掉 -> IndexEquationNotSolved
```

三个心智模型：

- **参数是“这个族的所有成员共享什么”**：`Vec A n` 里的 `A` 是参数，所有 `Vec A n` 都用同一个元素类型 `A`；`n` 是索引，`nil` 和 `cons` 可以落在不同 `n` 上。
- **构造子决定目标索引**：`nil` 的目标索引是 `zero`，`cons` 的目标索引是 `suc n`。匹配 `v : Vec A n` 时，case 会拿到方程 `zero = n` 或 `suc m = n`；这些方程要么解掉 `n`，要么排除不可能的 case。
- **motive 绑定索引和值**：`elim v as (λ k w. M k w)` 里，`k` 是索引变量，`w` 是向量变量。`vhead : Vec A (suc n) → A` 的 `nil` 分支要求 `zero = suc n`，冲突，所以不需要写；`vlen` 的目标不依赖索引，可以写 `λ k w. ℕ`；`vfilter_len` 的结果依赖过滤后的长度，所以 motive 要返回 `(k : ℕ) × Vec A k`。

## 主示例：`Vec`、长度保持与 `Fin`

下面这个文件定义 `Vec`、左递归的加法 `◌+ᵥ◌`、`vhead` / `vtail`、`vlen` 与长度等式、`append` 与长度保持、`vmap` 与长度保持、带 motive 的 `len`、`vfilter_len`、`Fin` 与 `room`，最后用两个具体向量验证计算。

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ap, ◌≡◌
from std.Bool use Bool, true, false

data Vec (A : Type 0) : ℕ → Type 0 where
  nil : Vec A zero
  cons : {n : ℕ} → A → Vec A n → Vec A (suc n)

infixl 65 ◌+ᵥ◌
abbrev ◌+ᵥ◌ : ℕ → ℕ → ℕ
zero +ᵥ n = n
suc m +ᵥ n = suc (m +ᵥ n)

vhead : {A : Type 0} {n : ℕ} → Vec A (suc n) → A
vhead (cons a v) = a

vtail : {A : Type 0} {n : ℕ} → Vec A (suc n) → Vec A n
vtail (cons a v) = v

vlen : {A : Type 0} {n : ℕ} → Vec A n → ℕ
vlen nil = zero
vlen (cons a v) = suc (vlen v)

vlen_eq : {A : Type 0} {n : ℕ} → (v : Vec A n) → vlen v ≡ n
unfolding vlen
vlen_eq nil = refl
vlen_eq (cons a v) = ap suc (vlen_eq v)

infixr 5 ◌++ᵥ◌
◌++ᵥ◌ : {A : Type 0} {m n : ℕ} → Vec A m → Vec A n → Vec A (m +ᵥ n)
nil ++ᵥ ys = ys
cons x xs ++ᵥ ys = cons x (xs ++ᵥ ys)

append_len : {A : Type 0} {m n : ℕ} → (xs : Vec A m) → (ys : Vec A n) → vlen (xs ++ᵥ ys) ≡ m +ᵥ n
append_len xs ys = vlen_eq (xs ++ᵥ ys)

vmap : {A B : Type 0} {n : ℕ} → (A → B) → Vec A n → Vec B n
vmap f nil = nil
vmap f (cons a v) = cons (f a) (vmap f v)

vmap_len : {A B : Type 0} {n : ℕ} → (f : A → B) → (v : Vec A n) → vlen (vmap f v) ≡ n
unfolding vlen vmap
vmap_len f nil = refl
vmap_len f (cons a v) = ap suc (vmap_len f v)

len : {A : Type 0} {n : ℕ} → Vec A n → ℕ
len v = elim v as (λ k w. ℕ) [ nil ↦ zero | cons a (w → h) ↦ suc h ]

vfilter_len : {A : Type 0} {n : ℕ} → (p : A → Bool) → (v : Vec A n) → (k : ℕ) × Vec A k
vfilter_len {A} p v = elim v as (λ k w. (k : ℕ) × Vec A k)
  [ nil ↦ (zero, nil)
  | cons x (xs → r) ↦ elim (p x) [ true ↦ (suc r.0, cons x r.1) | false ↦ r ] ]

vhead_append : {A : Type 0} {m n : ℕ} → (x : A) (xs : Vec A m) (ys : Vec A n) → vhead (cons x xs ++ᵥ ys) ≡ x
unfolding ◌++ᵥ◌ vhead
vhead_append x xs ys = refl

data Fin : ℕ → Type 0 where
  fz : {n : ℕ} → Fin (suc n)
  fs : {n : ℕ} → Fin n → Fin (suc n)

room : (n : ℕ) → Fin n → ℕ
room zero i = elim i [ ]
room (suc n) i = n

ex1 : Vec ℕ (suc (suc zero))
ex1 = cons zero (cons (suc zero) nil)

ex1_len : vlen ex1 ≡ suc (suc zero)
unfolding ex1 vlen
ex1_len = refl

ex2 : Vec ℕ (suc (suc (suc zero)))
ex2 = cons zero (cons (suc zero) nil) ++ᵥ cons (suc (suc zero)) nil

ex2_len : vlen ex2 ≡ suc (suc (suc zero))
unfolding ex2 ◌++ᵥ◌ vlen
ex2_len = refl

ex2_head : vhead ex2 ≡ zero
unfolding ex2 ◌++ᵥ◌ vhead
ex2_head = refl
```

本机 `antt check --no-cache src` 输出：

```
src/Lib.antt: 20 declaration(s) admitted, 0 rejected, 0 with holes
```

`antt type --no-cache src/Lib.antt ◌++ᵥ◌` 输出：

```
{A : Type 0} → {m : ℕ} → {n : ℕ} → Vec A m → Vec A n → Vec A (m +ᵥ n)
```

`antt type --no-cache src/Lib.antt vfilter_len` 输出：

```
{A : Type 0} → {n : ℕ} → (A → Bool) → Vec A n → (x : ℕ) × Vec A x
```

`vhead` 和 `vtail` 的子句只写 `cons`，因为 `nil : Vec A zero` 与输入类型 `Vec A (suc n)` 的索引方程 `zero = suc n` 冲突；编译器把这个 case 排除了。`vlen` 对 `nil` 和 `cons` 分别返回 `zero` 和 `suc (vlen v)`，`vlen_eq` 用归纳证明 `vlen v ≡ n`：`nil` 分支的 `n` 被索引方程解成 `zero`，所以目标是 `zero ≡ zero`；`cons` 分支的 `n` 被解成 `suc m`，归纳假设是 `vlen v ≡ m`，用 `ap suc` 得到 `suc (vlen v) ≡ suc m`。

`append_len` 直接复用 `vlen_eq`：`xs ++ᵥ ys` 的类型是 `Vec A (m +ᵥ n)`，所以 `vlen_eq (xs ++ᵥ ys)` 就是 `vlen (xs ++ᵥ ys) ≡ m +ᵥ n`。这里不需要对 `xs` 再归纳一次，因为 `vlen_eq` 已经对任意长度成立。`vmap_len` 则对 `v` 归纳：`nil` 时 `vlen nil ≡ zero`，`cons` 时用 `ap suc` 把归纳假设推进一步。`vhead_append` 不需要归纳：`cons x xs ++ᵥ ys` 的第一条 `cons` 子句直接归约成 `cons x (xs ++ᵥ ys)`，`vhead` 取到 `x`，所以 `refl` 成立；前提是 `unfolding` 行列出了 `◌++ᵥ◌` 和 `vhead`。

`len` 和 `vfilter_len` 展示带 motive 的 `elim`。`len` 的目标是 `ℕ`，motive 写 `λ k w. ℕ`，两个 case 分别返回 `zero` 和 `suc h`。`vfilter_len` 的目标依赖过滤后的长度，motive 写 `λ k w. (k : ℕ) × Vec A k`；`nil` 分支返回 `(zero, nil)`；`cons` 分支先对 `p x` 做 `elim`，`true` 时把递归结果 `r : (k : ℕ) × Vec A k` 的长度加一、向量前加 `x`，`false` 时直接返回 `r`。`room` 展示“另一个参数的索引排除 case”：`Fin zero` 没有构造子，但 `n` 不是被匹配值的索引，所以 `room zero i = elim i [ ]` 必须写出来，不能省略。

`ex1` 和 `ex2` 是具体向量。`ex1` 有两个元素，类型索引是 `2`；`ex2` 用 `++ᵥ` 拼接一个长度 2 的向量和一个长度 1 的向量，类型索引是 `3`；`ex2_head` 证明拼接后的头是 `zero`。三个证明都依赖 `unfolding` 把 `ex1`、`ex2`、`◌++ᵥ◌`、`vlen`、`vhead` 打开，否则这些定义默认 opaque，等式不会计算到 `refl`。

## 失败边界：索引方程与类型不匹配

先看两个在索引类型上最常见的失败：在 `elim` 里没有写 motive，导致索引方程解不掉；构造子落在错误的索引上。

```antt
from std.Nat use ℕ, zero, suc

data Vec (A : Type 0) : ℕ → Type 0 where
  nil : Vec A zero
  cons : {n : ℕ} → A → Vec A n → Vec A (suc n)

bad_elim : {A : Type 0} {n : ℕ} → Vec A n → ℕ
bad_elim {A} {n} v = elim v [ nil ↦ zero | cons a w ↦ suc zero ]

bad_vec : Vec ℕ (suc (suc zero))
bad_vec = cons zero nil
```

本机 `antt check --no-cache src` 的关键输出如下（省略 `antt-project.json` 的统计行）：

```
src/Lib.antt:8:31: IndexEquationNotSolved: in `bad_elim`: write a function by clauses, with the index's variable as an argument, or give the `elim` a motive: `elim e as (λ k _. …) [ … ]`
  cannot solve the index equation `0` = `n`: neither side is a field of the constructor, and all that is in scope at an `elim` expression is bound outside the match, where nothing is solved
  in the case `nil`, at type `ℕ`
src/Lib.antt:11:11: TypeMismatch: this `cons` lands at index `1` (position 1) but the expected type `Vec ℕ 2` has `2` there (in `bad_vec`)
src/Lib.antt: 1 declaration(s) admitted, 2 rejected, 0 with holes
```

`bad_elim` 的问题不是 `elim` 本身不能用，而是 `n` 在 `elim v [ … ]` 外面已经绑定。匹配 `v : Vec A n` 时，`nil` 分支要解方程 `zero = n`；`n` 在 `Γ` 里，不在 `Δ` 里，匹配编译器不能改写它，于是报 `IndexEquationNotSolved`。修法有三种：写成子句 `bad_elim nil = …; bad_elim (cons a w) = …`（子句把 `n` 作为模式列，方程可以解它）；写 `elim v as (λ k w. ℕ) [ … ]`（motive 把索引 `k` 绑进来，不再需要解 `n`）；或者把 `n` 作为显式参数并用函数形式 `elim [ … ]`。主示例里的 `len` 用的就是第二种。

`bad_vec` 的问题是构造子的目标索引对不上：`cons zero nil` 的类型是 `Vec ℕ (suc zero)`，也就是 `Vec ℕ 1`；但 `bad_vec` 的签名要求 `Vec ℕ 2`。报错直接指出 `cons` 落在索引 `1`，而期望类型在索引位置是 `2`。这不是“向量长度算错”，而是构造子应用的类型检查：`cons` 的隐式 `n` 被 `nil` 的索引 `zero` 决定，目标索引只能是 `suc zero`，不能是 `suc (suc zero)`。

再看加法顺序造成的边界。下面用 `std.Nat` 的 `◌+◌` 定义 `append`，并尝试把 `vhead` 用在 `Vec A zero` 上：

```antt
from std.Nat use ℕ, zero, suc, ◌+◌

data Vec (A : Type 0) : ℕ → Type 0 where
  nil : Vec A zero
  cons : {n : ℕ} → A → Vec A n → Vec A (suc n)

infixr 5 ◌++ᵥ◌
◌++ᵥ◌ : {A : Type 0} {m n : ℕ} → Vec A m → Vec A n → Vec A (m + n)
nil ++ᵥ ys = ys
cons x xs ++ᵥ ys = cons x (xs ++ᵥ ys)

vhead : {A : Type 0} {n : ℕ} → Vec A (suc n) → A
vhead (cons a v) = a

bad_head : {A : Type 0} → Vec A zero → A
bad_head v = vhead v
```

本机 `antt check --no-cache src` 的关键输出：

```
src/Lib.antt:9:14: TypeMismatch: in `◌++ᵥ◌`: expected type `Vec A (0 + n)`, but this has type `Vec A n`
  computed as far as they go, the two types are `Vec A (0 + n)` (expected) and `Vec A n` (found)
  `A`, `n` are not in scope here, so what is shown does not paste back as it stands; those that their clause passes over on the left, as `_` or implicit arguments, name there first: `{name = …}`
  `0 + n` computes no further: `◌+◌` matches on `n`
src/Lib.antt:16:20: TypeMismatch: in `bad_head`: expected type `Vec A (suc (?0 v))`, but this has type `Vec A 0`
  here `?0` is the implicit argument {n} of `vhead` (introduced at 16:14); `A` is not in scope here, so what is shown does not paste back as it stands; if its clause passes it over on the left, as `_` or an implicit argument, name it there first: `{name = …}`
src/Lib.antt: 2 declaration(s) admitted, 2 rejected, 0 with holes
```

`std.Nat` 的 `◌+◌` 定义是 `n + zero = n`、`n + suc m = suc (n + m)`，递归在第二个参数上。所以 `0 + n` 在 `n` 是变量时卡住，`nil ++ᵥ ys` 的期望类型 `Vec A (0 + n)` 不能计算成 `Vec A n`。主示例把加法改成 `◌+ᵥ◌`，递归在第一个参数上：`zero +ᵥ n = n`，`suc m +ᵥ n = suc (m +ᵥ n)`，于是 `nil ++ᵥ ys` 直接通过，`cons` 分支的目标 `suc (m +ᵥ n)` 也能和 `Vec A (suc (m +ᵥ n))` 对上。这不是“AnTT 的加法有 bug”，而是定义相等只按函数的计算规则走；要让索引里的表达式计算，得选择在正确参数上递归的加法，或者用 `unfold` / 引理改写。

`bad_head` 则说明 `vhead` 的索引保护是真实的：`vhead` 需要 `Vec A (suc n)`，而 `Vec A zero` 的索引是 `0`，统一时 `suc ?0` 与 `0` 冲突。`?0` 是 `vhead` 的隐式参数 `{n}`；报错把未定的 `?0` 和期望的 `0` 都显示出来，方便看出是索引不匹配，而不是元素类型 `A` 不匹配。

## 底层机制：索引族在 elaborator 与内核里

### 内核的索引签名

`data Vec (A : Type 0) : ℕ → Type 0` 在内核里对应一个签名：参数望远镜 `Γ_P` 包含 `A : Type 0`，每个 sort 有索引望远镜 `Δ`，这里 `Vec` 的索引望远镜是 `(n : ℕ)`；构造子有字段和 target indices。`crates/antt-terms/src/data.rs` 的文件头说明：`DataSig` 保存 `params`、`sorts`、`cons`；每个 sort 的 `X : (ps) → (δ : Δ) → Type ℓ`；构造子 `c : … → X ps ē` 的 `ē` 是目标索引，必须是参数和构造子字段上的外部项。`nil` 的目标索引是 `zero`，`cons` 的目标索引是 `suc n`，其中 `n` 是 `cons` 的隐式字段。

内核为每个 sort 派生 eliminator：

```
elim_X : (ps : Γ_P) → (P : (δ : Δ) → X ps δ → Type κ)
       → (m_c : method for c)…
       → (δ : Δ) → (x : X ps δ) → P δ x
```

注意 motive 的类型：它先接收索引 `δ : Δ`，再接收值 `x : X ps δ`，返回 `Type κ`。这就是为什么 `elim v as (λ k w. M k w)` 里要写两个 binder：第一个是索引，第二个是被匹配值。`docs/kernel/eliminators.md` 把 method 的类型写成“字段，递归字段再加归纳假设，最后是 `P ē (c x̄)`”；对 `Vec`，`nil` 的 method 目标是 `P zero nil`，`cons` 的 method 目标是 `P (suc n) (cons x xs)`，归纳假设是 `P n xs`。

索引族还带来两个内核操作：`fcoe`（formal coercion，沿索引线搬运）和 `tcoe`（total-space coercion，沿参数线搬运）。`docs/kernel/theory-data.md` 的 N5/N6 给出它们的类型；`coe` 在索引 data 上会计算成 `fcoe` 和 `tcoe` 的组合。`fcoe` 是“索引变了，值跟着变”的形式，`tcoe` 是“参数变了，整个族跟着变”的形式。它们让 `subst` / `coe` 在索引类型上有定义，但也带来前面提到的代价：`subst (Vec A) p v` 不会定义相等地等于 `v`，正规形里可能出现 `fcoe`。

### 精确 J 与 `Path` 的区别

`docs/kernel/indexed-families.md` 解释了为什么 AnTT 需要一个精确的 identity family。依赖模式匹配降到 eliminator 时，split 会为每个索引引入方程 `q̄ : ȳ ≃ ē`，然后用 `Id` 的 `refl` 解掉；子句要按计算成立，`Id` 的 J 必须在 `refl` 上精确计算到 `d`。立方类型论里的 `Path` 类型不满足这一点：`Path` 的 J 只在“up to a path”的意义上计算，不能直接给出定义相等。因此 AnTT 在内核里把 `Id` 作为唯一的、带精确 J 的 identity family，匹配编译器生成的方程用 `Id`；只有当用户显式要求 `Path` 时，才把 `Id` 转成 `Path`。`docs/kernel/core.md` 也明确说：`Path` 的 J 从 `coe` 和 singleton contractibility 定义，只在 `refl` 上 up to a path 计算；`Id` 的 J 在 `refl` 上精确计算。

这就是为什么 `antt print vmap` 里会看到 `Prim.Id`。`vmap` 的签名是 `{A B : Type 0} {n : ℕ} → (A → B) → Vec A n → Vec B n`；编译后的 eliminator 先把索引 `y` 和值 `x` 绑定，再把“外部 `n` 等于 `y`”的方程 `Prim.Id ℕ y n` 绑进来，然后对 `q : Id ℕ y n` 做 `elim`。`antt print --no-cache src/Lib.antt vmap` 的关键类型行是：

```
"vmap.@elim" : (y : "std.Nat.ℕ") → "agent_a.Vec" A y → (n : "std.Nat.ℕ") → (A → B) → "Prim.Id" {0} "std.Nat.ℕ" y n → "agent_a.Vec" B n
```

对应的 motive 片段是：

```
(λ y x. (n : "std.Nat.ℕ") → (A → B) → "Prim.Id" {0} "std.Nat.ℕ" y n → "agent_a.Vec" B n)
```

在 `nil` 分支，`y` 是 `zero`，`q : Id ℕ zero n`；`n` 被方程解成 `zero`，所以返回 `nil : Vec B zero`。在 `cons` 分支，`y` 是 `suc m`，`q : Id ℕ (suc m) n`；`n` 被解成 `suc m`，递归调用得到 `Vec B m`，再 `cons` 到 `Vec B (suc m)`。`q` 最后用 `refl` 消去，所以 `vmap` 的子句按 `refl` 成立。`vmap` 的源文件里没有写 `Id`，也没有写 motive；这些是匹配编译器为了解索引方程自动生成的。

### 匹配编译器：split、motive 与方程

`docs/elaborator/matches/s05.md` 的 split 规则把索引族的处理写成一行：

```
Γ ; Δ ⊢ split x { c ↦ tree_c } : G
  ↝ elim_X {ℓ̄ κ} ps (λ ȳ x′. (q̄ : ȳ ≃ ē) → Π Δ₂[x̂/x]. G[x̂/x]) m̄ ē x refl̄ Δ₂
```

其中 `ȳ` 是 `X` 的索引变量，`x′ : X ps ȳ`；`q̄ : ȳ ≃ ē` 是齐次 telescopic 等式，每个索引一条；`ē` 是 scrutinee 的索引；`x̂` 是 `x′` 沿 `q̄` 搬运后的值。如果没有索引，就没有 `q̄`，规则退化成普通 eliminator。这个规则说明了三件事：

1. **motive 绑定索引**：`λ ȳ x′. …` 先把索引变量绑进来，再绑值；所以 `elim v as (λ k w. M k w)` 的第一个 binder 是索引。
2. **每个 case 带索引方程**：`q̄ : ȳ ≃ ē` 把“构造子的目标索引”和“scrutinee 的索引”连起来；`nil` 给 `zero = n`，`cons` 给 `suc m = n`。
3. **方程按固定顺序解**：`crates/antt-matches/src/unify.rs` 的文件头列出步骤：一个元素的类型、打开的 record、冲突或环、构造子的强制字段、变量求解、构造子单射、record 逐字段；都不行就 stuck。`IndexEquationNotSolved` 就是 stuck 的报错。

为什么子句写法能解 `zero = n`，而 `elim v [ … ]` 不能？在子句 `vlen nil = zero` 里，`n` 是函数签名里的隐式参数，也是匹配的一列；匹配编译器把它放进 `Δ`，所以 `zero = n` 可以用 Binder 步把 `n` 解成 `zero`。在 `bad_elim {A} {n} v = elim v [ … ]` 里，`n` 是 `elim` 外面的变量，属于 `Γ`；`elim` 内部的 `Δ` 不含 `n`，方程 `zero = n` 两边都不是构造子字段，于是 stuck。`elim v as (λ k w. …)` 则直接给出 motive，不生成需要解外部 `n` 的方程；每个构造子都有一个 case，motive 在 `nil` 处是 `M zero nil`，在 `cons` 处是 `M (suc m) (cons x xs)`。`len` 和 `vfilter_len` 都用这种方式。

`vhead` 的子句 `vhead (cons a v) = a` 只写 `cons`，是因为 `nil` 分支的方程 `zero = suc n` 在 Refute 步冲突；这个 case 被排除，不需要写。`room` 的 `room zero i = elim i [ ]` 则是另一个方向：`i : Fin zero` 没有构造子，但 `room` 先匹配 `n`，`zero` 分支里 `i` 的类型是 `Fin zero`；`elim i [ ]` 是一个空 case 的 split，所有构造子分支都必须被 refute，`Fin zero` 没有构造子，所以合法。这里 `n` 是另一个参数，不是 `i` 自己的索引，所以不能省略 `zero` 分支。

### `vfilter_len` 的 motive 与依赖返回类型

`vfilter_len` 的返回类型是 `(k : ℕ) × Vec A k`，其中 `k` 不是输入长度 `n`，而是过滤后的长度。写 `elim v as (λ k w. (k : ℕ) × Vec A k)` 后，`nil` case 的目标是 `(k : ℕ) × Vec A k` 在 `k = zero, w = nil` 处的值，即 `(zero : ℕ) × Vec A zero`，所以返回 `(zero, nil)`；`cons` case 的目标在 `k = suc m, w = cons x xs` 处，归纳假设 `r : (k : ℕ) × Vec A k` 给出尾部过滤结果。对 `p x` 再做一次 `elim`：`true` 时返回 `(suc r.0, cons x r.1)`，`false` 时返回 `r`。这里 `p x` 的类型是 `Bool`，`elim (p x) [ true ↦ … | false ↦ … ]` 没有写 motive，因为目标不依赖 `p x` 的值，两个分支都在同一个目标 `(k : ℕ) × Vec A k` 上。

如果 `vfilter_len` 不写 motive，只写 `elim v [ nil ↦ … | cons … ]`，就会像 `bad_elim` 一样在 `n` 上卡住；即使目标不依赖 `n`，索引方程仍然要解，因为 `nil` / `cons` 的索引 `zero` / `suc m` 要和 `n` 对上。写 motive 是让索引变成局部变量 `k`，从而不需要解外部 `n`。这也是 `len` 虽然返回 `ℕ` 仍然写 `as (λ k w. ℕ)` 的原因：目标不依赖索引，但 `elim` 需要 motive 来避免解外部 `n`。

### 递归与参数顺序

在索引类型上做递归时，参数和索引的声明顺序会影响结构递归检查。官方文档 §4.5 指出：写成 `{n : ℕ} {A B : Type 0}` 时，`A`、`B` 在索引 `n` 后面，递归要泛化索引，会报 `NotStructural`。本机在独立项目中实测该写法，报错为 `declare argument 2 (A) before argument 1 (n)`，提示把 `A` 声明在 `n` 前。本章的 `vmap` 写成 `{A B : Type 0} {n : ℕ}`，测试通过。递归要绑定的索引变量和类型参数有依赖顺序；AnTT 要求把类型参数声明在索引之前，否则报 `NotStructural`。

另外，索引类型的递归不要在 `subst` / `rw` / `coe` 移动过的值上做。`docs/primer-pitfalls.md` §6.6 记录了一个已知故障：对索引类型中移动过的值递归，可能在很小的大小就碰到 step limit；`std.Mu` 构造的类型都是索引的，`rw e` 作用在 `(t : Tree) × P t` 上会同时移动 `t`。处理方式是先把对拆开，只重写证明部分，或把移动过的值藏在抽象引理后面。本章的 `ex1` / `ex2` 都是闭合的具体向量，不涉及 `subst` 移动，所以不会触发这个问题。

## 对比与取舍

| 维度 | 参数（parameter） | 索引（index） |
|---|---|---|
| 位置 | `data Vec (A : Type 0) : …` 冒号左边 | `data Vec (A : Type 0) : ℕ → Type 0` 冒号右边 |
| 是否随构造子变化 | 不变；所有 `Vec A n` 共用 `A` | 可变；`nil` 用 `zero`，`cons` 用 `suc n` |
| 匹配时 | 参数作为固定参数进入 motive，不产生索引方程 | 索引变量进入 motive，每个 case 产生索引方程 |
| 典型用途 | 元素类型、容器参数、类型类参数 | 长度、边界、类型索引、判断族 |

| 结构 | 类型 | 能表达什么 | 代价 |
|---|---|---|---|
| `List A` | 长度不在类型里 | 任意长度列表；`head` 需要返回 `Option A` 或额外非空证明 | 长度性质要另写引理 |
| `Vec A n` | 长度在索引里 | `vhead : Vec A (suc n) → A`；`append` 保留长度；`vmap` 保长 | 匹配时要解索引方程；motive 要绑定索引 |
| `ℕ` | 无索引 | 任意自然数 | 不能表达“小于 n” |
| `Fin n` | 索引为 `n` | 恰好 `n` 个元素；`room : (n : ℕ) → Fin n → ℕ` 在 `zero` 处为空 | `Fin zero` 的空分支要写 `elim i [ ]` |
| `Id A a b` | 索引为 `b`，参数为 `A, a` | 精确 J；匹配编译器用它解索引方程 | `subst` 不定义等于原值；正规形可能有 `fcoe` |
| `Path A a b` | 立方路径 | 立方类型论中的路径 | J 只在 up to a path 计算；不直接支撑子句按 `refl` 成立 |

| 维度 | AnTT 的选择 | 常见替代方案 | 代价 / 收益 |
|---|---|---|---|
| 索引族 | 内核原生支持 CH 索引位置 | 用 `Path` 编码索引；或只让 `Id` 有索引 | 子句按计算成立；内核多 `fcoe` / `tcoe` 和索引方程 |
| 匹配 | 子句、`elim ... as`；无 `with` / dot pattern | Agda 的 `with`、dot pattern、absurd pattern | 索引方程显式；motive 要写；不可达分支要写 `elim i [ ]` |
| 索引方程 | 匹配编译器按固定顺序解；stuck 报 `IndexEquationNotSolved` | 终止检查器 + 统一器回溯 | 可预测；某些程序要改写为子句或加 motive |
| 递归 | 结构下降；参数在索引前 | 终止检查器、大小变化分析 | 可缓存；索引递归的参数顺序有要求 |
| `Path` / `Id` | `Id` 精确 J，`Path` 按需转换 | 直接把 `Path` 当 identity | 子句定义相等更直接；`Path` 与 `Id` 之间要转换 |

与 Agda、Lean 相比，AnTT 的 `Vec` 写法更接近“显式写 motive 的 eliminator 风格”。Agda 可以直接写 `head : Vec A (suc n) → A; head (x ∷ xs) = x`，并用 dot pattern 和 absurd pattern 处理索引；Lean 4 的方程编译器也会自动处理不少索引冲突。AnTT 保留子句写法，但把索引方程和 motive 的规则暴露出来：`vhead` 仍然可以只写 `cons`，`vlen` 可以用子句，`len` 和 `vfilter_len` 需要 `as` motive，`room` 需要 `elim i [ ]`。这些写法对应匹配编译器的实际步骤，读懂报错后修改方向很清楚。

## 踩雷集锦

1. **错误直觉**：`Vec A n` 里的 `n` 和 `A` 一样，是参数。  
   **正确认识**：`A` 在冒号左边，是参数，所有 `Vec A n` 共用；`n` 在冒号右边，是索引，`nil` 落在 `zero`，`cons` 落在 `suc n`。匹配时索引产生方程，参数不产生。

2. **错误直觉**：`elim v [ … ]` 在 `v : Vec A n` 上会自动把 `n` 解成 `zero` 或 `suc m`。  
   **正确认识**：`n` 如果已经在 `elim` 外面绑定，就在 `Γ` 里，匹配编译器不能改写它；`zero = n` 解不掉，报 `IndexEquationNotSolved`。写成子句，或用 `elim v as (λ k w. …)` 把索引绑进 motive。

3. **错误直觉**：`vhead` 对 `Vec A zero` 也能调用，只是运行时取不到元素。  
   **正确认识**：`vhead : Vec A (suc n) → A` 的类型就排除了 `Vec A zero`；`bad_head` 报 `TypeMismatch`，因为 `Vec A 0` 与 `Vec A (suc ?0)` 的索引冲突。

4. **错误直觉**：`std.Nat` 的 `◌+◌` 可以直接用来写 `append` 的长度索引。  
   **正确认识**：`std.Nat` 的 `◌+◌` 递归在第二个参数上，`0 + n` 在 `n` 是变量时卡住；`nil ++ᵥ ys` 的期望类型 `Vec A (0 + n)` 不能计算成 `Vec A n`。用递归在第一个参数上的加法（本章的 `◌+ᵥ◌`），或用引理改写。

5. **错误直觉**：`vfilter_len` 返回 `(k : ℕ) × Vec A k`，目标不依赖 `n`，所以不用写 motive。  
   **正确认识**：即使目标不依赖索引，`elim v [ … ]` 仍然要解 `zero = n` / `suc m = n`；写 `as (λ k w. (k : ℕ) × Vec A k)` 才能避免解外部 `n`。

6. **错误直觉**：在索引类型上，直接把索引写成模式（如 `{n = zero}`）会更快。  
   **正确认识**：官方文档 §6.6 建议匹配值、把索引留作变量；把索引写成模式会让编译器先 split 索引，混合 case 需要写 absurd 子句，耗时也会增加（文档记录为三到五倍，具体取决于例子）。`vmap` 的 `cons a v` 只匹配值，索引由方程解。

7. **错误直觉**：`Path` 和 `Id` 可以互换，因为两者都是相等类型。  
   **正确认识**：`Id` 的 J 在 `refl` 上精确计算，匹配编译器依赖这一点让子句按 `refl` 成立；`Path` 的 J 只在 up to a path 计算。AnTT 在需要定义相等时用 `Id`，用户显式要求路径时才转到 `Path`。

8. **错误直觉**：对 `subst` / `rw` / `coe` 移动过的 `Vec` 做递归和普通向量一样便宜。  
   **正确认识**：官方文档记录，移动过的索引值可能带 `fcoe`，递归可能很早碰到 step limit。先把对拆开、只重写证明部分，或把移动过的值放到抽象引理后面。

## 进阶：再往深一层

### 用 `Fin` 做有界查找

`Fin n` 是“小于 `n` 的自然数”的索引族：`fz : Fin (suc n)` 是最小元素，`fs : Fin n → Fin (suc n)` 是后继。`lookup` 同时匹配 `Vec A n` 和 `Fin n`，用 `Fin` 的索引保证访问不越界：

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ap, ◌≡◌

data Vec (A : Type 0) : ℕ → Type 0 where
  nil : Vec A zero
  cons : {n : ℕ} → A → Vec A n → Vec A (suc n)

data Fin : ℕ → Type 0 where
  fz : {n : ℕ} → Fin (suc n)
  fs : {n : ℕ} → Fin n → Fin (suc n)

lookup : (A : Type 0) (n : ℕ) → Vec A n → Fin n → A
lookup A n (cons {n = m} x xs) (fz {n = k}) = x
lookup A n (cons {n = m} x xs) (fs {n = k} i) = lookup A m xs i
lookup A n nil i = elim i [ ]

vmap : {A B : Type 0} {n : ℕ} → (A → B) → Vec A n → Vec B n
vmap f nil = nil
vmap f (cons a v) = cons (f a) (vmap f v)

vmap_comp : {A B C : Type 0} {n : ℕ} → (f : A → B) (g : B → C) (v : Vec A n) → vmap g (vmap f v) ≡ vmap (λ a. g (f a)) v
unfolding vmap
vmap_comp f g nil = refl
vmap_comp f g (cons a v) = ap (cons (g (f a))) (vmap_comp f g v)
```

本机 `antt check --no-cache src` 输出：

```
src/Lib.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes
```

`antt type --no-cache src/Lib.antt lookup` 输出：

```
(A : Type 0) → (n : ℕ) → Vec A n → Fin n → A
```

`lookup` 的 `cons` 模式用 `{n = m}` 绑定构造子的隐式长度字段，`fz` / `fs` 用 `{n = k}` 绑定 `Fin` 的隐式索引字段。`lookup A n (cons {n = m} x xs) (fz {n = k}) = x` 里，`Vec` 的索引 `n` 被解成 `suc m`，`Fin` 的索引 `n` 被解成 `suc k`；`fz` 的 `k` 与 `m` 在统一中相遇，所以取到 `x`。`fs` 分支递归调用 `lookup A m xs i`，`m` 是 `cons` 的隐式长度，`i : Fin k`，类型对齐。`nil` 分支的 `i : Fin zero` 没有构造子，写 `elim i [ ]`。`vmap_comp` 证明 `vmap` 保函子复合：`nil` 时两边都是 `nil`；`cons` 时用 `ap (cons (g (f a)))` 把归纳假设推到尾部。

### `Fin` 的两种实现

本机 `lib/src` 里的 `std.Nat` 的 `Fin` 不是本章的索引族，而是 Σ 类型 `(i : ℕ) × (i < n)`；`lib/src/Fin.antt` 的文件头明确写了这一点，并围绕这个 Σ 类型定义 `Fin.zero` / `Fin.succ` / `Fin.val` 等 API。本章的 `Fin` 是教科书式的索引归纳族 `fz` / `fs`，更适合展示索引方程；两种实现表达相同的“小于 `n` 的数”，但匹配方式和计算行为不同。读库代码时不要假设 `std.Fin` 的构造子是 `fz` / `fs`。

### `vfilter_len` 与依赖返回类型

`vfilter_len` 的 motive 是 `λ k w. (k : ℕ) × Vec A k`，这展示了一个常见模式：**返回类型里带一个存在量词式的长度**。如果目标只是 `Vec A ?k`，`k` 会被当成元变量，过滤后长度无法确定；把 `(k : ℕ) × Vec A k` 作为返回类型，`k` 是显式的依赖对第一分量，`Vec A k` 的第二分量才能通过类型检查。`vfilter_len` 的实现里，`true` 分支 `(suc r.0, cons x r.1)` 把长度和向量一起构造；`false` 分支直接返回 `r`。这类“长度与向量一起返回”的写法，比在类型里用元变量猜长度更稳定，也更便于在后续证明里使用。

### `Id`、`fcoe` 与 `Path`

读 `antt print` 时，索引类型相关的名字会反复出现：

- `Prim.Id`：内核的 identity family，参数 `A, a`，索引 `b`；`J` 在 `refl` 上精确计算。匹配编译器生成的索引方程是 `Id` 类型，不是 `Path`。
- `fcoe`：沿索引线的 formal coercion。`fcoe r s (z. X p̄ ē(z)) t` 把索引从 `ē(r)` 搬到 `ē(s)`；它是索引类型上的值，`antt print` 和正常形里可能出现。
- `tcoe`：沿参数线的 total-space coercion；`coe` 在索引 data 上计算成 `fcoe` 和 `tcoe` 的组合。
- `Path`：立方路径类型，由 `Ext` 定义；`Path` 的 J 只在 up to a path 计算。`Id` 与 `Path` 之间有等价映射，但只有 `Id` 侧支持定义相等的匹配。

官方 `docs/kernel/indexed-families.md` 还记录了一个已知限制：对 `subst`、`rw` 或 `coe` 移动过的索引值做递归，可能很早碰到 step limit；`std.Mu` 的类型都是索引的，`rw` 作用在 `(t : Tree) × P t` 上会同时移动 `t`。这不是本章示例会遇到的路径，但在写索引库时要知道：先把对拆开，只重写证明部分，或把移动过的值藏到抽象引理后面。

### 参数顺序与结构递归

在索引类型上递归时，参数和索引的声明顺序会影响结构递归检查。官方文档 §4.5 指出：如果写 `vmap : {n : ℕ} {A B : Type 0} → …`，`A`、`B` 在索引 `n` 后面，递归要泛化索引时会报 `NotStructural`，并提示把参数移到索引前。本章的 `vmap` 写成 `{A B : Type 0} {n : ℕ}`，测试通过。这个规则和 `Vec` 的参数/索引区分一致：参数是固定的，索引在递归时要被泛化；把参数声明在索引前，递归设备才能正确绑定它们。

## 动手练习

1. 定义 `vhead`、`vtail`，证明 `vtail (cons x xs) ≡ xs`。注意 `vtail` 和 `cons` 的隐式参数，以及 `unfolding` 行。
2. 用本章的 `◌+ᵥ◌` 写 `append`，证明 `append_len : vlen (xs ++ᵥ ys) ≡ m +ᵥ n`。再把加法换成 `std.Nat` 的 `◌+◌`，观察 `0 + n` 卡住的报错。
3. 证明 `vmap (λ x. x) v ≡ v`。提示：对 `v` 归纳，`cons` 分支用 `ap (cons a)`。
4. 定义 `Fin` 和 `room`，证明 `room (suc zero) (fz {n = zero}) ≡ zero`；再证明 `room zero i` 的 `elim i [ ]` 为什么必须写。
5. 证明 `vmap_comp`：`vmap g (vmap f v) ≡ vmap (λ a. g (f a)) v`。解释 `ap` 在这里如何把归纳假设推进一步。
6. 写一个 `vfilter_len`，返回 `(k : ℕ) × Vec A k`；再尝试把 motive 去掉，观察 `IndexEquationNotSolved`，并说明修法。

<details>
<summary>练习 3 与练习 4 参考解答</summary>

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ap, ◌≡◌

data Vec (A : Type 0) : ℕ → Type 0 where
  nil : Vec A zero
  cons : {n : ℕ} → A → Vec A n → Vec A (suc n)

vmap : {A B : Type 0} {n : ℕ} → (A → B) → Vec A n → Vec B n
vmap f nil = nil
vmap f (cons a v) = cons (f a) (vmap f v)

vmap_id : {A : Type 0} {n : ℕ} → (v : Vec A n) → vmap (λ a. a) v ≡ v
unfolding vmap
vmap_id nil = refl
vmap_id (cons a v) = ap (cons a) (vmap_id v)

data Fin : ℕ → Type 0 where
  fz : {n : ℕ} → Fin (suc n)
  fs : {n : ℕ} → Fin n → Fin (suc n)

room : (n : ℕ) → Fin n → ℕ
room zero i = elim i [ ]
room (suc n) i = n

room_suc : room (suc zero) (fz {n = zero}) ≡ zero
unfolding room
room_suc = refl
```

本机 `antt check --no-cache src` 输出 `6 declaration(s) admitted, 0 rejected, 0 with holes`。
</details>

## 本章重点整理

- 参数在冒号左边，索引在冒号右边；`Vec A n` 的 `A` 是参数，`n` 是索引；`nil` 落在 `zero`，`cons` 落在 `suc n`。
- 构造子决定目标索引；匹配时每个 case 产生索引方程 `zero = n` / `suc m = n`；被匹配值自己的索引可以排除不可能 case（`vhead` 的 `nil`）。
- 另一个参数的索引不能自动排除 case：`room zero i = elim i [ ]` 必须写，否则 `MissingCases`。
- `elim v [ … ]` 在 `n` 已绑定时报 `IndexEquationNotSolved`；写子句或 `elim v as (λ k w. …)` 把索引绑进 motive。
- motive 先绑定索引，再绑定值；`len` 用 `λ k w. ℕ`，`vfilter_len` 用 `λ k w. (k : ℕ) × Vec A k`。
- 索引里的加法要选对递归参数：`std.Nat` 的 `◌+◌` 递归在第二个参数，`0 + n` 卡住；`◌+ᵥ◌` 递归在第一个参数，`0 +ᵥ n` 计算成 `n`。
- `vmap` 的编译结果带 `Prim.Id` 索引方程；`Id` 的 J 在 `refl` 上精确计算，`Path` 的 J 只在 up to a path 计算。
- 索引类型上递归要注意参数顺序（参数在索引前）和 `subst` / `rw` / `coe` 移动值带来的 `fcoe` 成本。

## 自我检核

- [ ] 不看笔记，画出 `Vec` 的参数、索引、构造子 target indices，以及 `elim v as (λ k w. …)` 的 binder 顺序。
- [ ] 解释 `vhead` 为什么只写 `cons` 子句，`room` 为什么必须写 `zero` 分支的 `elim i [ ]`。
- [ ] 解释 `bad_elim` 的 `IndexEquationNotSolved` 怎么产生；给出三种修法。
- [ ] 解释 `vlen_eq` 和 `vmap_len` 的归纳证明中，索引方程如何把 `n` 解成 `zero` / `suc m`。
- [ ] 解释 `std.Nat` 的 `◌+◌` 为什么让 `nil ++ᵥ ys` 失败，以及 `◌+ᵥ◌` 为什么能通过。
- [ ] 解释 `vfilter_len` 为什么返回 `(k : ℕ) × Vec A k`，而不是 `Vec A ?k`。
- [ ] 解释 `Id` 与 `Path` 的计算差异，以及 `antt print vmap` 里 `Prim.Id` 的来源。
- [ ] 能通过 `antt type`、`antt print` 检查一个索引函数的类型和 eliminator 形状。

## 延伸阅读

- **[AnTT primer](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 §4.5（`Vec`、`Fin`、`room`、`vmap`、`len`）和 §6.6（索引类型上的递归）。学本章的日常写法和索引递归的坑；前提是读完 Ch 6。
- **[AnTT primer: the language](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-language.md)** — 读 §4.5 中关于索引、motive、`elim`、覆盖和递归的细字。学 `IndexEquationNotSolved`、`NotStructural` 和参数顺序的完整规则；前提是能跑通本章主示例。
- **[AnTT surface syntax](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — 读 §1.3（Vectors：motive 做辅助定义的活）和 §2.3（`elim`、motive、索引方程）。学官方 `Vec` / `vfilter_len` 写法和与本章的对应关系；前提是了解本章的基本形式。
- **[AnTT kernel: indexed families](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/indexed-families.md)** — 读开头的论证、三种方案对比和最终选择。学 AnTT 为什么选 CH 索引位置、`Id` 精确 J 与 `Path` 的差异，以及 `fcoe` 的代价；前提是知道 `data` 签名和 eliminator。
- **[AnTT kernel: what the kernel derives from a signature](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/eliminators.md)** — 读 `The eliminator` 和 `Worked instances` 里的 `Vec`、`Id`。学索引族 eliminator 的类型、ι 规则和 `fcoe`；前提是读完本章“底层机制”。
- **[AnTT elaborator: the rule for a split](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/matches/s05.md)** — 读 5.1 的 split 规则和 `q̄ : ȳ ≃ ē` 的解释。学 motive 如何绑定索引、索引方程如何进入 `Δ`；前提是知道 `elim` 和 telescope。
- **[AnTT elaborator: the equations, step by step](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/matches/s07.md)** — 读 7.0 的固定顺序和 7.4–7.8 的 Refute / Field / Binder / Heads / Stuck。学 `zero = n` 如何被解掉、什么时候 stuck；前提是读完 `s05.md`。
- **[AnTT terms: data declarations](https://github.com/anthropics/rattle/blob/main/antt/crates/antt-terms/src/data.rs)** — 读文件头的 `DataSig`、`DataDecl` 和索引族说明。学内核数据结构如何保存参数、索引和 target indices；前提是能读 Rust。

下一章从“类型和项”转到“代码组织”：`use` / `from` / `mod` / `pub`、section 参数、`Prim`、挂载库与项目结构。

→ [Ch 8 模块、导入与 section](./08-modules-imports-sections.md)
