# Ch 6 — data、模式匹配与递归

> **目标**：掌握 `data` 声明、构造子、子句模式匹配、覆盖检查、结构递归与 `mutual`；读懂 `elim` 的三种形式，知道子句如何被编译成内核的 eliminator，并能从 `MissingCases`、`NotStructural`、`ScrutineeInCase` 这些报错反推匹配编译器卡在哪一步。

> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，本机 release 构建；Ubuntu 26.04.1 LTS（x86-64）、8 核、15 GiB RAM。本章所有 `antt` 命令与输出均为本机实测；命令统一加 `--no-cache` 以获得可复现输出，耗时和项目统计会随机器变化。

## 为什么需要这个？

归纳类型是证明助手的骨架。自然数、列表、树、语法树、程序语义的配置，都是“由若干构造子生成的值”；证明则通常按构造子做归纳。Agda、Lean、Coq/Rocq 都提供 `data` / `inductive` / `Inductive`，并用模式匹配写函数：

- `zero` 和 `suc n` 分开处理，证明里得到归纳假设；
- `nil` 和 `cons x xs` 分开处理，递归调用落在 `xs` 上；
- 相互递归的数据类型（`Even` / `Odd`）或函数（`even` / `odd`）可以放在同一个块里。

方便的背后有两个编译问题：**覆盖**（每个可能的构造子是否都处理了）和**终止**（递归调用是否真的在变小）。如果内核直接接受“带模式的函数定义”，它就要同时理解模式、覆盖、递归下降和归纳假设，信任基会变大。AnTT 的选择是把这两层拆开：内核只认识 eliminator（`elim_X`），模式匹配由 elaborator 的匹配编译器 `antt-matches` 编译成 eliminator 项；内核再检查编译出来的项，并把每条写出来的子句当成一个等式，用 `refl` 核对。

这套做法有清楚的来源。Goguen、McBride 与 McKinna 的 *Eliminating dependent pattern matching* 给出把依赖模式匹配降到 eliminator 的框架；Cockx 的论文与 Cockx–Devriese 的工作处理没有 K 的索引方程；Cavallo–Harper 的 indexed families 则给出 AnTT 内核的索引族方案（Ch 7 展开）。AnTT 的匹配编译器在这些工作上做了取舍：没有 `with`，没有 absurd pattern，没有 dot pattern；不能覆盖的 case 要写 `elim i [ ]`；递归只接受结构下降，其他递归用燃料参数或 `WellFounded.fix`；`mutual` 块在核心里是一个签名、一组 eliminator。

这些限制不是装饰。它们让“一个函数为什么被接受”有可检查的答案：要么递归调用落在子句模式的真子项上，要么方程把索引解掉，要么内核看到的是一个已经构造好的 eliminator。读后面的报错时，先问“这是覆盖问题、结构下降问题，还是方程没解掉”，通常比盯着类型本身更快。

## 先建立直觉

把一条带子句的函数想成一条从文本到内核项的流水线：

```
f p₁ … pₙ = e
   │
   │  1. 展开 pattern abbrev，检查每个左端只绑定一次
   ▼
case tree（按列分裂）
   │  每个节点选一个参数/字段，按构造子分支
   │  叶子是子句的右端；缺失的分支要么被索引方程排除，要么报 MissingCases
   ▼
递归节点
   │  在叶子上找 f 的调用；检查调用参数是否落在该列模式的真子项上
   │  不下降就报 NotStructural；燃料/WellFounded 走另一条路
   ▼
lowering：把 case tree 变成 eliminator 项
   │  elim_X (motive) (methods) (indices) (scrutinee)
   │  归纳假设 (x → ih) 对应 eliminator 的 hypothesis
   ▼
kernel check
   │  检查 eliminator 项是否良类型
   │  再把每条写出来的子句当成 f p̄ ≡ e，问内核是否成立
   ▼
admitted
```

三个心智模型：

- **构造子是“形状”**：`zero` / `suc n` 是 `ℕ` 的两种形状，`nil` / `cons x xs` 是 `Vec A n` 的两种形状。模式匹配就是按形状分支，构造子字段变成新变量。
- **子句是语法糖**：`f zero = …` 不是内核原语；它被编译成 `elim` 的 method。`antt print f` 能看到 `elim`，`antt print half` 还能看到深层递归使用的 `rec_below`。
- **归纳假设由 `(x → ih)` 命名**：在 `elim` 里，递归字段后面跟一个假设；在子句里，编译器自动把这个假设放进上下文，递归调用就是假设在该参数上的应用。没有命名假设时，子句的右端直接写递归调用。

## 数据声明与构造子

`data` 的语法是：

```
data Name (params) : indices → Type ℓ where
  c₁ : …
  c₂ : …
```

冒号左边是**参数**（parameters），冒号右边是**索引**（indices）。参数在所有使用中保持不变，例如 `Vec (A : Type 0) : ℕ → Type 0` 里的 `A`；索引可以随构造子变化，例如 `Vec A zero` 与 `Vec A (suc n)`。Ch 7 会专门讲索引；本章先看没有索引的 `Tree` 和 `ℕ`。

每个构造子有字段。字段可以是非递归的（外部类型，例如 `node` 的两个 `Tree` 字段在声明里是递归字段，`leaf` 没有字段），也可以是递归的。AnTT 的签名语法把“外部字段”和“递归字段”分开：外部字段的类型只能看参数和前面的外部字段，看不到正在声明的类型；递归字段的类型是当前签名的某个 sort。这个限制让严格正性成为语法性质，而不是靠一个检查器去猜。`data` 允许递归，`record` 不允许（Ch 5）；一个类型也不能把自身放进另一个类型的字段里形成嵌套递归，例如 `node : List T → T` 会报 `NestedRecursion`，需要把互相嵌套的类型放进同一个 `mutual` 块，或使用 `std.Former` / `std.Mu` 这样的固定点编码。

`mutual` 块里的多个 `data` 共享同一个内核签名：一个签名可以有多个 sort，每个 sort 有自己的构造子，构造子可以互相引用。函数也可以放在 `mutual` 块里，每个函数匹配一个参数，块内调用在同一个参数上下降。官方文档对 `mutual` 函数的限制很具体：这些函数匹配的参数必须是同一个类型，或同一个 `mutual` 类型块里的类型；调用另一个函数时，该参数必须是当前模式的真子项；函数的类型要落在同一个宇宙 `Type κ`；只把互相调用的函数放进块里，不回调的辅助函数放在块外。

## 子句、覆盖与结构递归

子句是函数最常见的写法。每个子句的左端写参数模式，右端写结果；同一个函数的子句必须有相同数量的显式模式。模式可以嵌套，例如 `half (suc (suc n))`；左端绑定名字只能出现一次，AnTT 没有 dot pattern，也不能写 `f x x = …`。如果匹配强迫两个值相等，给它们各自的名字或写 `_`，由统一过程知道它们相等。

覆盖的规则值得单独记：

- 一个构造子的分支可以由“被匹配值自己的索引”排除。例如 `vhead : Vec A (suc n) → A` 只写 `cons` 子句即可，因为 `nil : Vec A zero` 会要求 `zero = suc n`，冲突。
- 如果只有**另一个参数的类型**能排除这个分支，不能省略。例如 `room : (n : ℕ) → Fin n → ℕ` 在 `n = zero` 时 `Fin zero` 没有构造子，必须写 `room zero i = elim i [ ]`。省略会报 `MissingCases`。
- 子句按顺序匹配，先写的优先。后面的子句可以在上面已经出现构造子的位置写变量或 `_`，这就是 catch-all。catch-all 会被复制到每个没有被上面子句覆盖的 case 中，右端在每个 case 里分别检查；如果右端很贵，复制会放大成本。
- 一个覆盖不到任何 case 的子句会报 `UnreachableClause`。拼错的构造子会被当成变量，可能变成 catch-all；AnTT 只在未使用且名字接近构造子时给警告。

递归的规则是**结构递归**：递归调用必须落在子句自己模式的某个真子项上，可以在任意深度。`half (suc (suc n)) = suc (half n)` 里，`n` 是 `suc (suc n)` 的真子项；`size (node l r) = size l + size r` 里，`l` 和 `r` 都是 `node l r` 的字段。调用可以在子项前面套函数，例如 `map (xs ⊕◌) l` 是一个 section，仍然是结构调用；裸名字 `map f l` 不构成下降，会被拒绝。

如果递归不是结构下降，AnTT 不提供“终止检查器 + 证明 obligation”的交互式路线，而是要求改写：

- 加一个**燃料参数**，在燃料上结构下降，例如 `log2_fuel : ℕ → ℕ → ℕ`，第一个参数是允许的步数，第二个参数是被计算的值；
- 用 `std.WellFounded.fix` 做良基递归，并证明度量下降；
- 把深层递归交给 `Below` / `rec_below`：当调用在模式里下降两层或更多时，编译器使用派生出的 course-of-values 设备，而不是只展开一层。

下面这个主示例把子句、嵌套模式、燃料、`mutual`、`elim` 的三种形式和 catch-all 放在一起。

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ◌≡◌
from std.Bool use Bool, true, false
from std.Option use Option, none, some

half : ℕ → ℕ
half zero = zero
half (suc zero) = zero
half (suc (suc n)) = suc (half n)

half_two : half (suc (suc zero)) ≡ suc zero
unfolding half
half_two = refl

log2_fuel : ℕ → ℕ → ℕ
log2_fuel zero n = zero
log2_fuel (suc k) zero = zero
log2_fuel (suc k) (suc n) = suc (log2_fuel k (half (suc n)))

log2 : ℕ → ℕ
log2 n = log2_fuel n n

log2_four : log2 (suc (suc (suc (suc zero)))) ≡ suc (suc (suc zero))
unfolding log2 log2_fuel half
log2_four = refl

mutual
  even : ℕ → Bool
  even zero = true
  even (suc n) = odd n

  odd : ℕ → Bool
  odd zero = false
  odd (suc n) = even n

even_four : even (suc (suc (suc (suc zero)))) ≡ true
unfolding even odd
even_four = refl

pred : ℕ → ℕ
pred = elim [ zero ↦ zero | suc n ↦ n ]

pred_one : pred (suc zero) ≡ zero
unfolding pred
pred_one = refl

is_zero : (n : ℕ) → Option (n ≡ zero)
is_zero = elim [ zero ↦ some refl | suc m ↦ none ]

is_zero_zero : is_zero zero ≡ some refl
unfolding is_zero
is_zero_zero = refl

is_zero' : (n : ℕ) → Option (n ≡ zero)
is_zero' n = elim n as (λ x. Option (x ≡ zero)) [ zero ↦ some refl | suc m ↦ none ]

both_zero : ℕ → ℕ → ℕ
both_zero zero zero = suc zero
both_zero _ _ = zero

both_zero_one : (n : ℕ) → both_zero n (suc zero) ≡ zero
unfolding both_zero
both_zero_one zero = refl
both_zero_one _ = refl
```

本机 `antt check --no-cache src` 输出：

```
src/Lib.antt: 15 declaration(s) admitted, 0 rejected, 0 with holes
```

`antt-project.json` 还会打印模块、依赖和耗时统计；`src/Lib.antt` 这一行是文件本身的判定。`antt type --no-cache src/Lib.antt pred` 输出 `ℕ → ℕ`。`antt print --no-cache src/Lib.antt pred` 的摘录如下，可以看到 `pred` 的子句已经变成 `elim`，而定义本身被包成 `sealed`：

```
"agent_a.pred.@unfolding" = λ x. elim "std.Nat.ℕ" {0} (λ x'. "std.Nat.ℕ") "std.Nat.zero" (λ n hn. n) x

sealed "agent_a.pred" : Sub ("std.Nat.ℕ" → "std.Nat.ℕ") [Υ "agent_a.@{pred}" ↦ "agent_a.pred.@unfolding"]
```

`log2_four` 证明 `log2 4 ≡ 3`。这里的 3 不是魔法数：`log2_fuel` 每走一步就把第二个参数取一次 `half`，4 依次变成 2、1、0，走三步；`half` 的第三层模式 `suc (suc n)` 让 `half 2` 归约到 `1`，`half 1` 归约到 `0`。证明里写了 `unfolding log2 log2_fuel half`，因为三个定义默认都是 opaque；只展开 `log2` 而不同时展开 `log2_fuel` 和 `half`，等式不会计算到 `refl`。

`pred` 和 `is_zero` 展示了 `elim` 的 λ 形式：`elim [ … ]` 被检查成 `(x : T) → B`，`zero` 与 `suc` 两个 case 分别给出 `B` 的对应值。`is_zero'` 则把 `elim` 用在 scrutinee `n` 上，并显式写出 motive `λ x. Option (x ≡ zero)`，让每个 case 的目标跟着 `x` 变成 `Option (zero ≡ zero)` 和 `Option (suc m ≡ zero)`。`both_zero_one` 对第二个参数 `suc zero` 做归纳，`both_zero` 的第一条子句只覆盖 `zero zero`，其余由 `_ _` 的 catch-all 接管。

## 覆盖、缺失与失败边界

先看两个常见失败：递归调用不在模式的真子项上，以及漏掉构造子分支。

```antt
from std.Nat use ℕ, zero, suc

half : ℕ → ℕ
half zero = zero
half (suc zero) = zero
half (suc (suc n)) = suc (half n)

log2_bad : ℕ → ℕ
log2_bad zero = zero
log2_bad (suc n) = suc (log2_bad (half (suc n)))

missing_case : ℕ → ℕ
missing_case zero = zero
```

本机 `antt check --no-cache src` 的关键输出如下（省略 `antt-project.json` 的统计行）：

```
src/Lib.antt:10:25: NotStructural: in `log2_bad`: write the pattern's own variable at the argument that gets smaller; if only a size gets smaller, match on an index or an added number that counts it, and pass the smaller number at the call
  the call `log2_bad (half (suc n))` is not structural: at no argument is what it passes a proper part of that argument's own pattern (antt reads the text of the call against the patterns; a blank argument counts as what unification forces, any other blank as the pattern again)
src/Lib.antt:13:14: MissingCases: no clause covers the case `missing_case (suc _)`, and its index equations do not rule it out; write the clause `missing_case (suc _) = …` (in `missing_case`)
src/Lib.antt: 1 declaration(s) admitted, 2 rejected, 0 with holes
```

`log2_bad` 的第二个参数是 `suc n`，但递归调用传的是 `half (suc n)`。`half (suc n)` 的值确实比 `suc n` 小，但它在文本上不是 `suc n` 的子项，编译器不会去证明 `half (suc n) < suc n`；所以报 `NotStructural`。`log2_fuel` 把“步数”显式放在第一个参数上，`suc k` 变成 `k`，这才是结构下降。

`missing_case` 只写了 `zero` 分支，`suc _` 分支没有被索引排除，所以报 `MissingCases`，并直接给出应该补的子句。如果某个分支确实不可能，但只有另一个参数的类型能说明它不可能，也要把该子句写出来，用 `elim` 的空列表作为整个右端；`room` 在 Ch 7 会给出例子。

再看 `elim` 没有 motive 时的边界。下面这个 `is_zero_bad` 看起来和主示例的 `is_zero` 很像，但它在函数体内对变量 `n` 做匹配，而且没有写 motive：

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ◌≡◌
from std.Option use Option, none, some

is_zero_bad : (n : ℕ) → Option (n ≡ zero)
is_zero_bad n = elim n [ zero ↦ some refl | suc m ↦ none ]
```

本机 `antt check --no-cache src` 的关键输出：

```
src/Lib.antt:6:38: TypeMismatch: in `is_zero_bad`: expected type `n ≡ 0`, but this has type `n ≡ n`
  (The type that is expected here names `n`, which this `elim n [ … ]` matches on. With no motive that type stays as it is in every case: `n` is not replaced by the case's constructor. Write the motive, `elim n as (λ k. …) [ … ]`, or match on `n` by clauses.)
src/Lib.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
```

`elim n [ … ]` 不会细化目标里的 `n`：在 `zero` 分支，目标仍然是 `Option (n ≡ zero)`，所以 `refl : zero ≡ zero` 对不上。`elim n as (λ x. Option (x ≡ zero)) [ … ]` 或把函数写成子句 `is_zero zero = …; is_zero (suc m) = …` 都可以。主示例里的 `is_zero` 用的是 `elim [ … ]` 的 λ 形式，整个定义体直接检查成 `(n : ℕ) → Option (n ≡ zero)`，所以不需要在函数体内再写 motive。

## 底层机制：从子句到内核的 eliminator

### 内核只认识 eliminator

`data` 声明到达内核时，不再有“子句”“模式”“`mutual` 关键字”。内核收到的是一个签名：参数望远镜、每个 sort 的索引望远镜、每个构造子的字段和 target indices。它从这个签名派生出：

- 类型构造子 `X ps δ`；
- 每个构造子的类型；
- 每个 sort 的 eliminator `elim_X`，带一个 motive `P_X : (δ : Δ) → X ps δ → Type κ`；
- 每个构造子的 method：外部字段贡献 `(x : A) →`，递归字段贡献参数和归纳假设 `(x : X …) → (xᴰ : P … x) →`；
- ι 规则：`elim_X ps P m̄ ē (c x̄) ≡ m_c x̄⁺`，递归字段的假设是 `λ …. elim_X …`。

`docs/kernel/eliminators.md` 把这几条写成形成、引入、消去和计算规则；`crates/antt-terms/src/data.rs` 的文件头注释把 `DataSig`、`DataDecl` 和派生的 eliminator 类型对应起来。因为内核只有 eliminator，它不需要判断“这个递归是否下降”，也不需要理解 `with` 或 dot pattern；这些判断在 elaborator 里完成，内核只检查最终项。

### 匹配编译器：split、方程与 lowering

`antt-matches` 的入口是 `crates/antt-matches/src/lib.rs`，规则写在 `docs/elaborator/matches/`。一条函数被读成若干子句，编译器维护一个状态 `Γ ; Δ ⊢ G`：

- `Γ` 是声明外绑定的变量，**不会被解、不会分裂、不会重新绑定**；
- `Δ` 是有序望远镜，包含模式变量、字段、归纳假设、索引方程和可能的立方维度；
- `G` 是当前目标。

编译器先按列分裂：在当前还活着的子句里，找一个每个子句都写了构造子的最左参数；如果不存在，就取第一个子句的最左构造子。分裂一个 `data` 值时，motive 会绑定索引变量、被匹配值、每个索引的方程，以及匹配值之后的所有变量；没有索引的类型则没有方程。每个 case 的右端在字段和归纳假设进入上下文后检查。

索引方程由 `crates/antt-matches/src/unify.rs` 按固定顺序处理：一个元素的类型、打开的 record、冲突或环、构造子的强制字段、变量求解、构造子单射、record 逐字段。任何一步卡住就拒绝，不重试；`IndexEquationNotSolved` 就是最后一步“stuck”。Ch 7 会看到 `elim v [ … ]` 在 `Vec A n` 上失败，正是因为 `n` 在 `Γ` 里，方程 `zero = n` 不能解。

分裂完成后，编译器把 case tree 降成 eliminator 项：每个 split 对应一次 `elim_X`，每个 method 对应一个构造子分支，每个递归调用由归纳假设服务。`docs/elaborator/matches/s05.md` 给出 split 的规则，`s09.md` 给出 lowering 的形状。`antt print` 显示的就是 lowering 之后的项，所以你会看到 `elim`、`Prim.Id`、`Below` 这些内核形式，而不是源文件的 `|` 和 `↦`。

### 递归节点与 `Below`

递归不是 split 的附属品，而是 case tree 里的独立节点。`crates/antt-matches/src/rec.rs` 的文件头说明：split 只给 case 分析，不给归纳假设；递归节点在某个变量 `y` 上，由子句文本里 `f` 的调用决定放在哪里、用哪种形式（`rec` 或 `ind`）、哪些更早的参数可以变化。

当递归调用在模式里下降两层或更多时，单层 eliminator 不够直接；内核会派生 `Y.Below`、`Y.below`、`Y.rec_below`（`docs/elaborator/s6-derived-definitions.md` §6.7 的 R6.7.2）。`Below` 在构造子 `c z̄` 上列出每个递归字段的 `P ē′ y` 和 `Y.Below … y`，`rec_below` 把递归结果交给 step。`half` 的 `suc (suc n)` 模式就是这种情形：`antt print --no-cache src/Lib.antt half` 里能看到 `ℕ.rec_below` 和 `half.@0` 的定义：

```
"agent_a.half.@unfolding" = λ x. "std.Nat.ℕ.rec_below" {0} (λ x'. "std.Nat.ℕ") "agent_a.half.@0" x
```

这段输出说明：源文件里看似直接的三条子句，最后变成了 `rec_below` 对一个 step 函数的调用；step 函数内部再按 `zero`、`suc zero`、`suc (suc n)` 分支。

### `mutual` 与 `where`

`mutual` 函数块在核心里是一个签名上的多个函数，共享一个递归设备。编译器要求每个函数在一个参数上下降，并且块内调用在这个参数上落在模式的真子项上；`even` / `odd` 都匹配 `ℕ`，`even (suc n) = odd n` 在 `n` 上下降。只把互相调用的函数放进块里；不回调的辅助函数放在块外，避免把它的类型和递归设备也拉进同一个签名。

`where` 辅助函数会被提升成顶层定义，名字形如 `f.@where.go`，并把子句的变量作为参数传进去。它**看不到**挂靠的函数 `f`，所以不能直接写 `go` 里再调用 `f`；要么在子句体里先做递归调用再传给 `go`，要么把递归调用作为函数参数传进去。`half-pred` 的例子就是这个模式：`go` 接收 `half n` 的值和 `refl`，在 `go` 里按 `zero` / `suc m` 分支，把等式 `e : half n ≡ k` 变成 `h : ¬ (half n ≡ zero)` 的反驳。

### 内核被问什么

编译完成后，AnTT 不只看“编译出来的项是否良类型”。`docs/elaborator/s6-what-the-kernel-is-asked.md` 记录了额外的核对：每条写出来的子句 `f p̄ = e` 都会变成一个等式 `f p̄ ≡ e`，内核被问这个等式是否成立（通常由 `refl` 证明）；catch-all 会为它覆盖的每个 case 各问一次；`where` 函数的子句在提升后的定义被接受时核对；局部 `elim` 的每个 case 也会作为定义函数的一条子句核对。这个检查是匹配编译器的安全网：内核不知道子句，但它能确认编译出来的函数在每个写出的子句上确实计算到右端。

## 对比与取舍

| 维度 | AnTT 的选择 | 常见替代方案 | 代价 / 收益 |
|---|---|---|---|
| 内核是否理解模式 | 不理解；只检查 eliminator | 内核直接接受模式定义 | 内核更小，匹配编译器更复杂；报错多发生在 elaborator |
| 覆盖 | 索引能排除的分支可省略；其他不可达分支写 `elim i [ ]` | absurd pattern、dot pattern、自动不可达分析 | 语法更少；有些不可能分支要显式写 |
| 递归 | 结构下降；否则燃料或 `WellFounded.fix` | 终止检查器 + 交互式 obligation | 可预测、易缓存；非结构递归要改写 |
| 匹配表达 | 子句、`elim` 三种形式；没有 `with` | Agda 的 `with`、Lean 的 `match`/方程编译器 | 没有 `with` 的中间值语法糖；可用 `elim ... as` 或 helper 代替 |
| 相互递归 | `mutual` 块共享签名与 eliminator | 分别声明再互相引用 | 约束更明确；块内函数必须在一个参数上互相下降 |
| 深层递归 | 派生 `Below` / `rec_below` | 手写 course-of-values 或 fuel | 编译器自动处理；`antt print` 里会出现 `Below` |
| 模式缩写 | `pattern abbrev` 命名构造子/元组模式 | 宏、模式同义词 | 只展开为模式；不能含带命名字段的 record、路径构造子或 native literal |

与 Agda、Lean 相比，AnTT 的取舍是“把方便留给 elaborator，把内核留小”。Agda 的 `with`、dot pattern、absurd pattern 和终止检查器让很多证明写起来更短；Lean 的方程编译器也会自动处理不少不可达分支。AnTT 要求把结构下降和索引方程写清楚，换来的是匹配编译器的规则固定、内核只看到 eliminator、子句可以用 `refl` 复核。对 agent 生成的证明，这种可预测性比语法糖更重要。

## 踩雷集锦

1. **错误直觉**：子句是内核原语，`antt print` 只是把同样的子句换个格式打印。  
   **正确认识**：内核只有 eliminator。子句被匹配编译器编译成 case tree 和 eliminator 项；`antt print pred` 看到的是 `elim`，`antt print half` 看到的是 `rec_below`。

2. **错误直觉**：`elim n [ … ]` 会自动把目标里的 `n` 换成 `zero` 或 `suc m`。  
   **正确认识**：没有 motive 时目标保持不变；`is_zero_bad` 因此报 `TypeMismatch`。要让目标跟着 scrutinee 变化，写 `elim n as (λ x. …) [ … ]`，或者直接用子句定义。

3. **错误直觉**：只要递归调用传的参数数值变小，就会被接受。  
   **正确认识**：AnTT 检查的是文本上的结构下降：调用参数必须是子句模式的真子项。`log2_bad (suc n) = … (half (suc n))` 的 `half (suc n)` 不是 `suc n` 的子项，报 `NotStructural`；用燃料参数或 `WellFounded.fix` 改写。

4. **错误直觉**：某个构造子分支不可能，就可以不写。  
   **正确认识**：只有被匹配值自己的索引能排除时才可以省略；如果只有另一个参数的类型能排除，要写该子句并用 `elim i [ ]` 作为整个右端。否则报 `MissingCases`。

5. **错误直觉**：`where` 里的辅助函数可以直接递归调用外面的函数。  
   **正确认识**：`where` 函数被提升成顶层定义，看不到挂靠的函数。先在子句体里做递归调用并把结果传给辅助函数，或把递归调用作为函数参数传入。

6. **错误直觉**：catch-all 只是省事的写法，没有额外代价。  
   **正确认识**：catch-all 会复制到每个未覆盖的 case，右端在每个 case 里分别检查；右端很贵时，成本会随 case 数增长。把贵计算移到独立函数，或先匹配更具体的列。

7. **错误直觉**：`pattern abbrev` 是任意项缩写，可以包住 record 或路径构造子。  
   **正确认识**：`pattern abbrev` 只在模式位置展开，必须展开成构造子或元组；不能包含带命名字段的 record、路径构造子或 native literal，并且只接受显式参数。`two+ n = suc (suc n)` 是合法例子。

## 进阶：再往深一层

### 用 `elim` 写依赖目标，并处理 `ScrutineeInCase`

`elim` 的 λ 形式 `elim [ … ]` 可以作为一个完整定义体，因为它的类型由外部签名给出；带 scrutinee 的形式 `elim e [ … ]` 在目标不依赖 `e` 时很方便，例如 `or_one n = elim n [ zero ↦ suc zero | suc m ↦ suc m ]`。一旦目标依赖 `e`，就要写 motive 或改用子句。还有一条常被忽略的规则：`elim x [ … ]` 没有 motive 时，case 体内不能直接使用 `x` 这个名字，否则报 `ScrutineeInCase`；因为 `x` 是匹配前的值，和 case 里的构造子形状不是同一个东西。要让 case 使用匹配前的值，写 motive；如果只是想绕过名字检查，可以给匹配前的值另起名字，但它仍表示匹配前的值，不会变成当前 case 的构造子。要使用当前 case 的值，直接在子句里写模式。

下面这个进阶示例把树上的结构递归、带 motive 的 `elim`、`where` 辅助函数和 `pattern abbrev` 放在一起。

```antt
from std.Nat use ℕ, zero, suc, ◌+◌
from std.Path use refl, ◌≡◌

data Tree : Type 0 where
  leaf : Tree
  node : Tree → Tree → Tree

size : Tree → ℕ
size leaf = suc zero
size (node l r) = size l + size r

tree : Tree
tree = node (node leaf leaf) leaf

tree_size : size tree ≡ suc (suc (suc zero))
unfolding tree size
tree_size = refl

pred_pos : (n : ℕ) → ¬ (n ≡ zero) → ℕ
pred_pos n h =
    (elim n as (λ x. ¬ (x ≡ zero) → ℕ) [ zero ↦ λ h'. absurd (h' refl) | suc m ↦ λ h'. m ]) h

half : ℕ → ℕ
half zero = zero
half (suc zero) = zero
half (suc (suc n)) = suc (half n)

half-pred : (n : ℕ) → ¬ (half n ≡ zero) → (m : ℕ) × (half n ≡ suc m)
half-pred n h = go (half n) refl
  where
    go : (k : ℕ) → half n ≡ k → (m : ℕ) × (half n ≡ suc m)
    go zero e = absurd (h e)
    go (suc m) e = (m, e)

pattern abbrev two+ : ℕ → ℕ
two+ n = suc (suc n)

less_two : ℕ → ℕ
less_two zero = zero
less_two (suc zero) = zero
less_two (two+ n) = n
```

本机 `antt check --no-cache src` 输出：

```
src/Lib.antt: 9 declaration(s) admitted, 0 rejected, 0 with holes
```

`antt type --no-cache src/Lib.antt size` 输出 `Tree → ℕ`。`tree` 是 `node (node leaf leaf) leaf`，`size` 在每个 `node` 上递归；证明 `tree_size` 时同时展开 `tree` 和 `size`，`size` 的计算需要 `std.Nat` 的 `◌+◌` 参与，所以 `unfolding` 行列出了 `tree size`，而 `◌+◌` 是 `std.Nat` 里的 `abbrev`，默认展开。`pred_pos` 的 motive 让 `zero` 分支得到 `¬ (zero ≡ zero) → ℕ`，于是 `h' refl : ⊥`，用 `absurd` 消去；`suc m` 分支得到 `¬ (suc m ≡ zero) → ℕ`，直接返回 `m`。`half-pred` 先把 `half n` 和 `refl` 交给 `go`，在 `go` 里按 `k` 匹配；`zero` 分支的等式 `e : half n ≡ zero` 和 `h : ¬ (half n ≡ zero)` 矛盾，`suc m` 分支返回 `(m, e)`。`less_two` 的第三条子句使用 `pattern abbrev two+`，匹配前会展开成 `suc (suc n)`。

### `Below` 与深层递归

`half` 的 `suc (suc n)` 模式下降两层。单层 `elim` 只能给“一个构造子深”的递归字段提供假设；对两层，AnTT 使用 `Below` / `rec_below`。`docs/elaborator/s6-derived-definitions.md` 的 R6.7.2 给出派生定义：对每个递归字段 `y`，`Below` 记录 `P ē′ y` 和 `Below … y`；`rec_below` 把整个 `Below` 记录交给 step 函数。这样 `half (suc (suc n))` 的右端可以写 `half n`，编译器从 `Below` 里取出对 `n` 的递归结果。`antt print half` 里的 `ℕ.rec_below` 就是这个设备的实际名字。

### `where` 提升与局部方程

`where` 辅助函数适合“在某个子句内部再按一个值分支，并保留这个值和构造子之间的等式”。`half-pred` 里，`go` 的类型是 `(k : ℕ) → half n ≡ k → (m : ℕ) × (half n ≡ suc m)`；`go (half n) refl` 把值 `half n` 和等式 `refl` 一起交给 `go`，这样在 `go zero e` 分支里 `e` 就是 `half n ≡ zero`，可以和 `h` 组合成矛盾。直接把 `half n` 绑定到 `let` 不会带来这个等式，因为 `let` 不改变 `half n` 在目标里的出现形式。`where` 函数被提升后，名字会带 `@where`，它自己的子句也会被内核核对。

### `mutual` 数据与函数

`mutual` 数据在核心里是“一个签名、多个 sort”。例如 `Even` 和 `Odd` 互相引用，可以写成：

```antt
from std.Nat use ℕ, zero, suc

mutual
  data Even : ℕ → Type 0 where
    ezero : Even zero
    esuc : {n : ℕ} → Odd n → Even (suc n)
  data Odd : ℕ → Type 0 where
    osuc : {n : ℕ} → Even n → Odd (suc n)
```

这段代码在 `docs/surface-syntax.md` §1.1 有完整版本；本机在独立项目中实测输出 `2 declaration(s) admitted, 0 rejected, 0 with holes`。它说明内核签名支持多个 sort，构造子可以引用同一签名里的其他 sort；函数块 `mutual` 则让 `even` / `odd` 共享一个递归设备。注意两种 `mutual` 不是同一件事：数据块声明类型，函数块声明互相递归的函数；函数块里的每个函数要在同一个参数上下降，且只把互相调用的函数放进去。

### 与 Ch 7 的连接

本章的 `Tree`、`ℕ` 没有索引；`elim` 没有索引方程，motive 只绑定被匹配值。Ch 7 会把索引加到 `data` 上，看到 `Vec A n` 的 `nil` / `cons` 如何产生 `zero = n`、`suc m = n` 这样的方程，以及为什么 `elim v [ … ]` 在 `n` 已绑定时会报 `IndexEquationNotSolved`。本章的匹配编译器规则是那一切的基础：split、方程、motive、递归节点和 `Below` 在索引族上继续使用，只是多了一层索引统一。

## 动手练习

1. 定义 `double : ℕ → ℕ`，`double zero = zero`，`double (suc n) = suc (suc (double n))`，证明 `double 2 ≡ 4`。注意 `unfolding double`。
2. 给 `log2_bad` 加一个燃料参数，写成 `log2_fuel : ℕ → ℕ → ℕ`，证明 `log2 4 ≡ 3`。解释为什么燃料放在第一个参数、为什么 `half` 的 `suc (suc n)` 模式需要 `Below`。
3. 定义 `data Tree : Type 0 where leaf : Tree; node : Tree → Tree → Tree` 和 `size : Tree → ℕ`，证明 `size (node (node leaf leaf) leaf) ≡ 3`。
4. 写一个 `is_zero : (n : ℕ) → Option (n ≡ zero)`，分别用 `elim [ … ]`、`elim n as …` 和子句三种写法实现；比较哪一种在目标依赖 `n` 时不需要额外 motive。
5. 定义 `pattern abbrev two+ : ℕ → ℕ`，用它在 `less_two : ℕ → ℕ` 里匹配至少两个后继；再故意写一个 `pattern abbrev`，让它展开成带命名字段的 record，观察报错。
6. 写一个 `mutual` 函数对 `even` / `odd`，证明 `even 4 ≡ true` 和 `odd 3 ≡ true`。解释为什么不能把不回调的辅助函数放进同一个块。

<details>
<summary>练习 1 参考解答</summary>

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ◌≡◌

double : ℕ → ℕ
double zero = zero
double (suc n) = suc (suc (double n))

double_two : double (suc (suc zero)) ≡ suc (suc (suc (suc zero)))
unfolding double
double_two = refl
```

本机 `antt check --no-cache src` 输出 `2 declaration(s) admitted, 0 rejected, 0 with holes`。
</details>

## 本章重点整理

- `data` 递归、`record` 非递归；参数在冒号左边，索引在冒号右边；`mutual` 数据共享一个内核签名。
- 子句按顺序匹配，先写优先；catch-all 会复制到每个未覆盖 case；不可达子句报 `UnreachableClause`。
- 覆盖：被匹配值自己的索引排除的分支可省略；只有其他参数能排除的分支要写 `elim i [ ]`，否则 `MissingCases`。
- 递归必须结构下降：调用参数是子句模式的真子项；非结构递归用燃料或 `WellFounded.fix`；深层递归使用 `Below` / `rec_below`。
- `elim` 有三种形式：λ 形式 `elim [ … ]`、scrutinee 形式 `elim e [ … ]`、带 motive 的 `elim e as P [ … ]`；无 motive 的 scrutinee 形式不细化目标。
- 子句由 `antt-matches` 编译成 case tree 和 eliminator；内核只检查 eliminator，并额外核对每条写出的子句是否成立。
- `where` 辅助函数被提升，看不到挂靠函数；`pattern abbrev` 只在模式位置展开，不能含带命名字段的 record、路径构造子或 native literal。
- `mutual` 函数块要求函数在同一参数上互相下降；只放互相调用的函数。

## 自我检核

- [ ] 不看笔记，画出 `data ℕ` 的签名、构造子和 eliminator 类型；说明 `zero` / `suc` 的 method 各接收什么。
- [ ] 解释 `elim [ … ]`、`elim e [ … ]`、`elim e as P [ … ]` 三种形式的区别；为什么 `is_zero_bad` 会报 `TypeMismatch`。
- [ ] 说出 `half` 为什么是结构递归，`log2_bad` 为什么不是；燃料参数如何把非结构递归变成结构递归。
- [ ] 解释 `MissingCases` 与 `UnreachableClause` 的区别；什么时候可以省略一个分支，什么时候必须写 `elim i [ ]`。
- [ ] 解释 catch-all 的复制语义和成本；为什么贵右端要移到独立函数。
- [ ] 解释 `where` 辅助函数为什么看不到挂靠函数；`half-pred` 如何把等式传给 `go`。
- [ ] 解释 `pattern abbrev` 的限制；`two+` 展开成什么。
- [ ] 能用 `antt print` 观察 `pred` 的 `elim` 和 `half` 的 `rec_below`。

## 延伸阅读

- **[AnTT primer](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 §4.5（`data`、子句、`elim`、递归、终止、`mutual`）和 §6.6（索引类型上的递归）。学本章规则的日常用法、燃料写法和索引递归的坑；前提是读完 Ch 4、Ch 5。
- **[AnTT primer: the language](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-language.md)** — 读 §4.5 的完整细字，特别是覆盖、catch-all、结构下降、`mutual`、`elim` 的 motive 和 `pattern abbrev`。学边界规则和报错来源；前提是能跑通本章主示例。
- **[AnTT surface syntax](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — 读 §1.1（自然数、`elim`、`mutual`）、§1.2（列表）和 §2.3（`elim`、子句、motive 如何找到）。学完整语法和官方例子；前提是了解本章的基本形式。
- **[AnTT elaborator: the compiler of matches](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/matches/README.md)** — 读规则总览，再按需读 `s04.md`（左端、split、覆盖）、`s05.md`（split 规则）、`s07.md`（索引方程）、`s11.md`（递归）。学子句如何变成 eliminator；前提是能读 Rust 并了解本章的机制部分。
- **[AnTT kernel: data signatures](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/signatures.md)** — 读 `What the kernel accepts`、R1–R6 和 `Why strict positivity cannot be violated`。学内核为什么只接受这个形状的 `data`；前提是知道参数、索引和构造子字段。
- **[AnTT kernel: what the kernel derives from a signature](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/eliminators.md)** — 读 `The four derivations` 和 `Worked instances` 里的 `ℕ`。学 eliminator 类型、ι 规则和 `Below` 的来源；前提是读完本章“底层机制”。
- **[AnTT terms: data declarations](https://github.com/anthropics/rattle/blob/main/antt/crates/antt-terms/src/data.rs)** — 读文件头的 `DataSig` / `DataDecl` 说明和 `ConDecl::kinds` 附近。学内核数据结构如何对应签名和派生 eliminator；前提是能读 Rust。

下一章给 `data` 加上索引：`Vec A n`、`Fin n`、motive 绑定索引、索引方程求解，以及长度保持证明。

→ [Ch 7 索引类型与向量](./07-indexed-types-vectors.md)
