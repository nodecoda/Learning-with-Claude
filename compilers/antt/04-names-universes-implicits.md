# Ch 4 — 名字、宇宙、声明与隐式参数

> **目标**：读懂 AnTT 的名字解析、`Type ℓ` 宇宙层级、声明与绑定形式，掌握隐式参数 `{x : A}`、实例参数 `⦃x : A⦄` 的求解规则，并能从 `Scope`、`TypeMismatch`、`ImplicitRequired`、`unsolved ?0` 这些报错反推 elaborator 卡在哪一步。

> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，本机 release 构建；Ubuntu 26.04.1 LTS（x86-64）、8 核、15 GiB RAM。本章所有 `antt` 命令与输出均为本机实测；耗时和缓存统计会随机器变化，命令统一加 `--no-cache` 以获得可复现输出。

## 为什么需要这个？

写证明时最先遇到的不是高深定理，而是三个基础问题：

1. **这个名字指谁？** 是局部变量、顶层定义、导入的 `use` 名字，还是运算符的一部分？
2. **这个类型住在哪个宇宙？** `ℕ` 是 `Type 0` 的元素，那 `ℕ : Type 1` 成立吗？
3. **省略的参数由谁补？** 写 `some_path` 时，`ap` 的 `{B}` 从哪来？写 `default (ℕ × ℕ)` 时，实例从哪来？

AnTT 的答案和 Lean、Agda、Rocq 的常见做法有明确差异。官方 `docs/overview.md` 的 `Absent by design` 列得很直接：没有累积性（cumulativity）、没有 `Prop`、没有 coercion、没有 tactic script、没有宏和反射；定义默认不展开。它的表面语法接近 Agda，但隐式求解被刻意收窄成“只有被强制时才解，不猜测”。这套取舍是为“大规模、可并行、可缓存地写证明”服务的：elaborator 的行为越可预测，缓存和增量重检越稳定，agent 写出来的证明也越便于复检。

历史上，Agda 用隐式参数、实例参数和 mixfix 运算符把数学写法变得紧凑；Lean 用类型类、强制转换和宇宙多态降低标注负担；Coq/Rocq 用 canonical structures、type classes 和 implicit arguments。代价是 elaborator 的搜索空间变大，某些失败要等到很晚才暴露，甚至依赖求解顺序。AnTT 反过来选择：名字和运算符规则保持紧凑，但隐式求解不回溯、不猜测；实例查找有确定的候选顺序；宇宙没有累积性，每个 `Type ℓ` 都要写清楚；定义默认 opaque，证明要用 `unfolding` 明确打开。

这一章解决的是“项和类型能不能被正确解析与填满”的问题。后面的 `data`、记录、路径、tactic 都建立在这一层之上：如果不知道一个名字如何进入作用域、一个隐式如何被确定、一个实例如何被选中，后面的报错就只会看成黑箱。

## 先建立直觉

把 AnTT 的前端想成一条从文本到内核项的流水线。名字先解析到条目，省略的隐式先变成元变量（metavariable），再由后续的显式参数、结果类型或实例查找决定：

```
src/Lib.antt
   │  词法：Unicode 名字、运算符、数字、注释
   ▼
作用域栈
   Prim → use 行 → 顶层声明 → mod _ 参数 → where → 局部绑定
   │  每个名字解析成：定义 / 构造子 / 模块 / 局部变量 / 运算符
   ▼
双向检查 e ⇐ A  /  e ⇒ A
   │  遇到 {x : A}：先造元变量 ?m
   │  遇到 ⦃x : A⦄：先造元变量，再走实例查找
   │  后续显式参数的类型、结果类型按“模式位置”决定 ?m
   ▼
level 方程
   │  Type 0 : Type 1；Type (ℓ ⊔ κ)；Type (ℓ + 1)
   │  没有累积性：ℕ : Type 0 不能当 Type 1 用
   ▼
内核项
   │  隐式已填、实例已选、level 已写成 Type ℓ
   ▼
kernel check
```

两个心智模型要分开：

- **隐式参数**是“由类型结构强制出来的洞”。`{A : Type 0} → A → A` 里的 `A` 会被后面的显式参数 `A` 决定；如果 `A` 既不出现在显式参数类型里，也不出现在结果类型里，调用处就无法决定它。
- **实例参数**是“按类型查表”。`⦃d : Default A⦄` 不要求从参数结构反推，而是在当前作用域里找满足 `Default A` 的候选；找不到就报 `ImplicitRequired`，找到多个且不相等就拒绝。


## 名字、空格与运算符

AnTT 只接受 Unicode 拼写：`→`、`λ`、`×`、`≡`、`↦`、`𝕀` 都没有 ASCII 替代。名字是除空格和 `( ) { } ⦃ ⦄ . ; , @ " « »` 之外的一串字符。这条规则有一个直接后果：`zero+zero` 是一个名字，不是 `zero + zero`。运算符要在两边留空格；只有用 `◌` 标出参数位置的名字（如 `◌+◌`、`◌≡◌`、`¬◌`）才是运算符。

写错空格时，报错不是“类型不对”，而是更早的 `Scope`：

```antt
from std.Nat use ℕ, zero

bad_name : ℕ
bad_name = zero+zero
```

本机 `antt check --no-cache src` 的关键输出：

```
src/Lib.antt:4:12: Scope: `zero+zero` is not in scope (in `bad_name`)
src/Lib.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
```

几条常查的规则：

- `«in»`、`«0»` 是转义名字；当保留字或数字需要当名字用时写它。
- 保留字包括 `data record where use mod pub open as unfoldable abbrev axiom unfold unfolding ruleset mutual infix infixl infixr elim let in do λ Type 𝕀 𝔽 coe fcoe tcoe hcom com` 等；`from` 只在行首、标记之后、`use` 之前才是关键字。
- 注释是 `-- ...` 和 `{- ... -}`；布局靠缩进。
- 运算符的 fixity 用 `infixl 70 ◌·◌` 声明；`◌` 标记参数位置，`_` 不标记任何东西。
- 在模式里，裸名字如果解析到构造子或 `pattern abbrev`，就是匹配构造子而不是绑定变量；要绑定隐式参数写 `{u}` 或 `{a = x}`。

这些规则看起来琐碎，但它们决定了一个证明文本能否被解析成你想要的项。遇到“我明明写了 `a + b`”的报错，先检查空格和 `◌`。

## 宇宙：Type ℓ 与没有累积性

AnTT 的宇宙层级是预测式的、非累积的。核心规则只有几种写法：

- `Type 0`、`Type ℓ`、`Type (ℓ ⊔ κ)`、`Type (ℓ + 1)`；
- `Type ℓ : Type (ℓ + 1)`；
- 没有 `Level` 类型，没有 `Setω`，没有 `imax`，没有累积性。

“没有累积性”意味着：`ℕ : Type 0` 成立，但 `ℕ : Type 1` 不成立。需要把类型放进更高的宇宙时，要显式包一层，例如 `record Lift {α β} (A : Type α) : Type (α ⊔ β) where lower : A`，不能指望自动提升。

下面这个例子把四件事放在一起：`ℕ` 放在 `Type 0` 成功，放在 `Type 1` 失败；`Type 0` 放在 `Type 1` 成功，放在 `Type 0` 失败。

```antt
from std.Nat use ℕ

universe_ok : Type 0
universe_ok = ℕ

universe_bad : Type 1
universe_bad = ℕ

type_ok : Type 1
type_ok = Type 0

type_bad : Type 0
type_bad = Type 0
```

本机 `antt check --no-cache src` 的关键输出：

```
src/Lib.antt:7:16: TypeMismatch: expected type `Type 1`, but this has type `Type 0` (in `universe_bad`)
src/Lib.antt:13:12: TypeMismatch: expected type `Type 0`, but this has type `Type 1` (in `type_bad`)
src/Lib.antt: 2 declaration(s) admitted, 2 rejected, 0 with holes
```

报错位置指向赋值右侧，但原因在声明左侧的宇宙标注。`universe_bad` 的期望类型是 `Type 1`，而 `ℕ` 的类型是 `Type 0`；`type_bad` 的期望类型是 `Type 0`，而 `Type 0` 的类型是 `Type 1`。AnTT 不会在两者之间插入“提升”。

数据声明和记录声明也要写明所在宇宙。数据声明里的所有构造子字段、索引类型必须落在声明给出的 `Type ℓ` 内；记录字段的类型同样要落进去。官方 `docs/kernel/core.md` 把这条写成：声明里的 `Type ℓ` 是一个上界，任何不低于所有组成字段的层级都可以，但类型只住在那一个宇宙里。大索引（large indices）会迫使层级上移，AnTT 不提供 `--large-indices` 这样的开关。

## 声明、绑定与隐式参数

一个声明由签名行和子句（或 `name = term`）组成。签名行前可以放标记，顺序是 `pattern unfoldable abbrev pub`，`instance` 放最前；`axiom pub` 是另一种组合。没有类型归属语法（type ascription）；需要给中间项标注类型时，用带类型的 `let` 或一个辅助声明。

绑定形式：

- `(x : A) → B`：显式参数；
- `(x y : A) → B`：多个显式参数共用类型；
- `{x : A} → B`：隐式参数；
- `⦃x : A⦄ → B`：实例参数；
- `A → B`：非依赖函数。

`{x : A}` 和 `⦃x : A⦄` 只能出现在签名、构造子、记录字段、模块参数和索引的外层绑定位置；在普通类型内部要写 `(x : A)`。这一限制让 elaborator 一眼看出哪些位置是隐式或实例位置。

下面的主例子包含三组内容：多态常量 `const'`、用 `_` 以外方式写出的命名隐式 `some_path`、以及 `Default` 实例的查找和显式覆盖。

```antt
from std.Nat use ℕ, zero, suc
from std.Option use Option, some
from std.Path use ap, refl, ◌≡◌

const' {ℓ κ} : {A : Type ℓ} {B : Type κ} → A → B → A
const' a b = a

at_levels : ℕ
at_levels = const' {0, 0} zero zero

some_path : (a b : ℕ) → a ≡ b → some a ≡ some b
some_path a b p = ap {B = Option ℕ} some p

record Default (A : Type 0) : Type 0 where
  value : A

instance abbrev nat_default : Default ℕ
nat_default = record { value = zero }

instance abbrev pair_default : {A B : Type 0} ⦃a : Default A⦄ ⦃b : Default B⦄ → Default (A × B)
pair_default ⦃a⦄ ⦃b⦄ = record { value = (a.value, b.value) }

abbrev default : (A : Type 0) ⦃d : Default A⦄ → A
default A ⦃d⦄ = d.value

looked_up : default (ℕ × ℕ) ≡ (zero, zero)
looked_up = refl

written_out : default ℕ ⦃d = record { value = suc zero }⦄ ≡ suc zero
written_out = refl
```

本机 `antt check --no-cache src`：

```
src/Lib.antt: 9 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_a`: 1 module(s), 9 declaration(s) admitted, 0 not, with 8 module(s) of its dependencies (8 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 9 declaration(s) admitted, 0 not, in 0.24 s
```

再查一个名字的类型和正规形：

```sh
antt type --no-cache src/Lib.antt default
antt nf --no-cache src/Lib.antt looked_up
```

本机输出：

```
(A : Type 0) → ⦃d : Default A⦄ → A
```

```
src/Lib.antt: note: proofs are not computed, so their calls are left as written; `--proofs` computes them
refl {A = ℕ × ℕ} {a = default (ℕ × ℕ) ⦃d = pair_default {A = ℕ} {B = ℕ} ⦃a = nat_default⦄ ⦃b = nat_default⦄⦄}
```

`looked_up` 的正规形显示了实例搜索的结果：`pair_default` 找到了 `A = ℕ`、`B = ℕ`，递归地又找到了两个 `nat_default`。`written_out` 则展示了显式覆盖：`⦃d = record { value = suc zero }⦄` 直接给实例参数，跳过查找。

隐式参数和实例参数都可能失败，但失败方式不同：

```antt
from std.Nat use ℕ, zero
from std.Path use refl, ◌≡◌

record Default (A : Type 0) : Type 0 where
  value : A

abbrev default : (A : Type 0) ⦃d : Default A⦄ → A
default A ⦃d⦄ = d.value

data Color : Type 0 where
  red : Color

missing : default Color ≡ red
missing = refl

ghost : {A : Type 0} → ℕ
ghost {A} = zero

ghost_use : ℕ
ghost_use = ghost
```

本机 `antt check --no-cache src` 的关键输出：

```
src/Lib.antt:13:11: ImplicitRequired: in `missing`: write it, `⦃d = …⦄`, or `⦃d = _⦄` if the types say what it is; or name an instance on a `use` line
  `⦃d⦄` of `default`, of type `Default Color`, is left out, and no instance in scope fits
src/Lib.antt:20:13: unsolved ?0 in `ghost_use`: the implicit argument {A} of `ghost` was not determined
  to decide it, write: ghost {A = ▢} with ▢ : Type 0
  note: the signature of `ghost` does not determine `{A}`, so a use may have to write it
  ⊢ ?0 : Type 0
src/Lib.antt: 4 declaration(s) admitted, 1 rejected, 0 with holes, 1 with undetermined implicits
```

`missing` 是实例查找失败：`default Color` 需要 `Default Color`，作用域里没有候选。`ghost_use` 是隐式参数无法确定：`ghost` 的签名里 `{A}` 既不在参数类型里，也不在结果类型里，调用处没有任何信息能决定它。注意 `ghost` 本身被接受，失败发生在使用处；`missing` 也是在使用处被拒绝。

## 底层机制：elaborator 如何决定隐式与实例

### 作用域栈

AnTT 的作用域按声明推进，每声明一个栈帧。官方 `docs/elaborator/s3-scope-and-resolution.md` 描述的顺序是：

```
Prim 预lude
  → 文件头 use 行导入的叶子名字
  → 文件顶层到目前为止的声明
  → 外层 mod _ 的参数
  → 外层 where 块
  → 局部绑定（Π/λ/let/模式变量/elim 分支变量/区间变量）
```

内层名字遮蔽外层名字；一个定义不在自己的签名、正文、子句或 `where` 块里可见（内核没有递归，递归调用由匹配编译器特殊处理，Ch 6 展开）。模块条目记录拼写、指称、fixity、是否 `pub`、以及调用者能否展开它。`use` 行把模块的可见名字放进当前文件；`from M use f` 导入单个名字；`open t use f` 把记录值 `t` 的字段投影作为名字引入当前块。

### 元变量与双向检查

elaborator 用双向检查：`e ⇐ A` 是检查模式，`e ⇒ A` 是合成模式。省略的隐式参数不会消失，而是变成一个元变量 `?m`，带有创建时的上下文、期望类型、来源和角色。`docs/elaborator/s5-metavariables.md` 给出总原则：**每一步要么取最一般的解，要么不取**；元变量只在被强制时求解，不猜测，不靠回溯试错。求解使用 Miller 模式的模式统一（pattern unification），并带有记录类型的 η 规则；遇到无法确定的情况就等待，最后仍未决定就报 `unsolved ?0`。

隐式参数的“模式位置”规则在 `docs/elaborator/s4-bidirectional-rules.md` §4.11 中：

- 在签名里，`{x : A}` 会在使用处被查找，条件是 `x` 在后面的某个显式参数的类型或结果类型里处于模式位置；
- `x` 出现在裸变量、对该类型自身绑定变量的应用、或逐字段投影时，算模式位置；
- 出现在构造子、类型构造子或已绑定变量下面时，也算模式位置；
- 只出现在公理、当前不展开的定义、或卡在它们上面的项里，不算模式位置；
- 只出现在面 `φ` 后面（如 `[φ] → A`、`ℕ [φ ↦ a]`）也不算模式位置。

因此 `const' {ℓ κ}` 里的 `{A}`、`{B}` 能由后面的显式参数 `A`、`B` 决定；`some_path` 里的 `{B}` 由 `ap` 的目标类型 `some a ≡ some b` 决定。`ghost : {A : Type 0} → ℕ` 的 `{A}` 不在任何模式位置，调用处无法决定，必须写 `ghost {A = ...}` 或删掉这个参数。

### level 元变量

宇宙层级也参与统一。level 表达式在内部保持为饱和的 max-plus 正规形 `max(n, α₁ + n₁, ..., αₖ + nₖ)`；`Type (1 ⊔ (α+1))` 和 `Type (α+1)` 是同一个层级。签名里的 `{ℓ κ}` 是前束 level 参数；使用处可以省略，由后续类型强制，也可以全写（如 `const' {0, 0}`）。如果某个 `Type _` 没有足够信息决定层级，elaborator 会留下 level 元变量；`Type _` 在签名里通常无法由签名自己决定，但在记录或数据字段、非递归 `abbrev` 的主体里可能由字段类型决定。

### 实例查找

`⦃x : A⦄` 的查找由 `docs/elaborator/s4-bidirectional-rules.md` §4.11a 定义。候选包括：

- `⦃ ⦄` 绑定的变量（无论是否命名）；
- `let instance` 绑定的变量；
- 标记为 `instance` 的定义、公理、`mutual` 块成员，或 `use` 行以裸名字引入的条目；
- `where` 块周围的候选；
- 带显式参数的块里的候选，只在该块内可见。

查找规则是确定性的：

1. 每个候选按其结果类型与目标匹配，前提是 `⦃ ⦄` 参数；
2. 候选必须“适配”，不能留下未决定的前提；
3. 如果多个候选都适配且彼此可转换，按固定顺序取第一个：变量（由内到外）→ 其他文件 `use` 行引入的 → 本文件自己的 → 本文件块内 `use` 行引入的；
4. 如果没有任何适配，报 `ImplicitRequired`；如果两个适配但不相等，拒绝并提示写显式参数。

实例查找不会像逻辑程序那样任意回溯；它检查候选链上的环和层级下降，避免无限递归。`instance abbrev` 的 `abbrev` 很重要：如果实例的字段需要计算（例如 `default (ℕ × ℕ)` 要算到 `(zero, zero)`），实例定义必须展开；`abbrev` 让它在所有地方展开，普通的 `instance` 定义默认 opaque，计算时可能卡住。

### 内核看到什么

elaborator 把源码变成内核项时，隐式参数已经填好，实例参数已经选定，level 已经写成具体的 `Type ℓ`。内核只检查这些项：`Type ℓ : Type (ℓ+1)`，没有累积性；数据/记录声明必须满足各自的层级约束；每个应用都按完整参数检查。内核不认识“隐式参数”或“实例搜索”，这些都是 elaborator 的职责。这也是为什么 `antt print` 看到的项里，`default (ℕ × ℕ)` 会带着 `pair_default` 和两个 `nat_default`。

### 默认 opaque 与 unfolding

AnTT 的定义默认不展开，连同一个文件里的后续声明也一样。证明里要让一个定义参与计算，需要在签名下写一行 `unfolding f`；这只影响正文，不影响签名。要让一个定义在所有地方展开，用 `abbrev`。`unfold f in e` 则只在一个表达式里打开 `f`，可以出现在签名里。Ch 9 会完整讲这套机制；这里先记住三条：

- 定义相等用 `refl` 证明时，通常要写 `unfolding f`；
- 签名里的类型计算不会因为 `unfolding` 行而展开，需要 `unfold f in ...` 或 `abbrev`；
- 多个定义互相依赖时，`unfolding` 行要列出证明计算会穿过的所有名字。

## 对比与取舍

### 三种参数形式

| 形式 | 写法 | 谁来填 | 典型失败 | 适用场景 |
|---|---|---|---|---|
| 显式参数 | `(x : A) → B` | 调用者写 | 少写/多写参数 | 主要数据、需要读者看见的论证 |
| 隐式参数 | `{x : A} → B` | elaborator 按模式位置决定 | `unsolved ?0` | 由后面参数或结果类型唯一决定的类型、长度、元素类型 |
| 实例参数 | `⦃x : A⦄ → B` | 实例查找 | `ImplicitRequired` | 类型类：默认值、代数结构、可判定性 |
| level 参数 | `{ℓ κ}` | 使用处省略或显式写 | level `TypeMismatch` | 多态类型和结构所在的宇宙 |

### 与常见证明助手的取舍

| 维度 | AnTT 的选择 | 常见替代方案 | 代价 |
|---|---|---|---|
| 宇宙 | 预测式、非累积；`Type ℓ : Type (ℓ+1)` | 累积性、`Prop`、type-in-type | 需要显式 `Lift` 或调整层级 |
| 隐式求解 | 只由模式位置强制；不猜测 | 搜索、回溯、启发式 | 某些参数要显式写 `{x = e}` |
| 实例查找 | 固定候选顺序；取第一个适配 | 逻辑式搜索、优先级标注 | 冲突时需显式写 `⦃d = e⦄` |
| 类型归属 | 没有 `e : T`；用带类型 `let` | 类型标注、强制转换 | 中间项要起名字或写辅助声明 |
| 定义透明性 | 默认 opaque；`unfolding` / `abbrev` | 默认展开、`abstract` 块 | 证明里要维护 `unfolding` 行 |
| 运算符 | Unicode + `◌` 参数位置 | ASCII 别名、固定优先级表 | 必须留空格；`zero+zero` 是一个名字 |

这些取舍不是“越少越好”或“越多越好”。AnTT 用更少的隐式猜测换取更可预测的 elaboration 和更稳定的增量检查；代价是写证明时要多写一些显式参数、`unfolding` 行和宇宙标注。

## 踩雷集锦

1. **错误直觉**：`zero+zero` 会被解析成 `zero + zero`。  
   **正确认识**：名字是连续字符；`+` 没有空格时整个 `zero+zero` 是一个名字，报 `Scope`。运算符两边要留空格。

2. **错误直觉**：`ℕ` 是类型，所以也能当 `Type 1` 的元素。  
   **正确认识**：AnTT 没有累积性。`ℕ : Type 0`，`Type 0 : Type 1`；`ℕ : Type 1` 报 `TypeMismatch`。需要更高层级时用 `Lift` 之类的显式包装。

3. **错误直觉**：隐式参数总会被自动推断。  
   **正确认识**：只有出现在模式位置（后面的显式参数类型或结果类型）时才会被决定。`ghost : {A : Type 0} → ℕ` 的 `{A}` 无法决定，使用处要写 `ghost {A = ...}`，或删掉这个参数。

4. **错误直觉**：实例查找会不断尝试，直到找到能用的。  
   **正确认识**：查找按固定候选顺序进行，取第一个适配且与其他适配可转换的候选；没有候选报 `ImplicitRequired`，两个不等报冲突。要覆盖时写 `⦃d = ...⦄`，要让实例字段计算则标 `instance abbrev`。

5. **错误直觉**：`unfolding f` 也会让签名里的 `f` 展开。  
   **正确认识**：`unfolding` 行只作用于正文；签名永远不展开。签名里要计算，写 `unfold f in ...`，或者把 `f` 标成 `abbrev`。

6. **错误直觉**：`_` 是一个洞，可以看到 goal。  
   **正确认识**：`_` 是“请推断”，不是 hole；推断不出来报 `unsolved ?0`。真正的 hole 用 `?h` 或带 binder 的 `?`；裸 `name = ?` 不打印 goal，`antt check --allow-holes FILE` 会对 `?h` 或带 binder 的 hole 显示 goal（Ch 3）。

## 进阶：再往深一层

### level 正规形与 level 上界

level 的内部表示是饱和 max-plus 正规形，所以 `Type (1 ⊔ (α + 1))` 与 `Type (α + 1)` 是同一个层级；这使层级比较可以结构化完成。签名里还可以写 level 下界，例如 `{ℓ (h ≥ ℓ + 1)}`，它等价于在需要 `h` 的地方写 `(ℓ + 1) ⊔ h`，使用处会据此找到 `h`。

下面的例子把 `Type (ℓ ⊔ κ)` 和 level 下界放在一起：

```antt
from std.Nat use ℕ, zero, suc

pair_ty {ℓ κ} : (A : Type ℓ) (B : Type κ) → Type (ℓ ⊔ κ)
pair_ty A B = A × B

lift_pair {ℓ (h ≥ ℓ + 1)} : {A : Type ℓ} → A → A × A
lift_pair a = (a, a)

test_pair : pair_ty ℕ ℕ
unfolding pair_ty
test_pair = (zero, suc zero)
```

本机 `antt check --no-cache src`：

```
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
```

`antt type --no-cache src/Lib.antt pair_ty` 输出 `Type ℓ → Type κ → Type (ℓ ⊔ κ)`；`lift_pair` 的类型是 `{A : Type ℓ} → A → A × A`。`test_pair` 用到 `pair_ty` 的等式，所以需要 `unfolding pair_ty`；这再次说明默认 opaque 的影响。

### 实例查找的优先级与环

实例查找的候选顺序在跨模块时尤其重要：变量优先于其他文件 `use` 进来的候选，其他文件的候选优先于本文件自己的，本文件自己的优先于块内 `use` 进来的。若多个候选都能适配且不转换，elaborator 拒绝而不是随便挑一个。`IsProp T`、`IsSet T` 也按普通实例查找；由于证明通常不唯一，出现多个候选时要写 `⦃s = hlevel⦄` 或显式给实例。

实例链可能成环。AnTT 的查找规则会检查候选前提之间的环，要求环上有下降（例如层级下降、结构变小），否则拒绝。`docs/elaborator/s4-bidirectional-rules.md` §4.11a 的 K1–K8 是这套规则的完整定义；`crates/antt-refiner/src/look.rs` 是它的实现。读源码时可以顺着 `look.rs` 的 `State`、`fit.rs` 的 `Slot`、`lead.rs` 的 `Leads` 看候选如何被筛选。

### `unfold ... in` 与 `abbrev` 的分工

`abbrev` 适合“这个定义就是类型的计算规则”，例如 `std.Nat` 的 `◌+◌`、`std.Path` 的 `refl`、`std.Logic` 的 `↔`。这些名字被设计成在所有地方展开，因此签名里也能直接计算。普通定义适合“这是一个有独立身份的定理或函数”，默认 opaque，证明时用 `unfolding` 控制展开范围，便于增量重检。`unfold f in e` 介于两者之间：只在一个表达式或签名片段里展开，不改变定义本身的透明性。

### 从 elaborator 到内核的边界

本章的报错都来自 elaborator，而不是内核。`antt` 的 fast kernel 只检查 elaborator 已经填好的项；`antt-core` 的 proved kernel 也不认识隐式、实例、level 推导，只检查核心项。因此“隐式求解是否正确”属于 elaborator 的信任面，而“填好的项是否良类型”属于内核的信任面。Ch 22 和 Ch 25 会分别拆开这两层。

## 动手练习

1. 定义 `const2 {ℓ κ} : {A : Type ℓ} {B : Type κ} → A → B → A`，用显式 `{A = ℕ}`、`{B = ℕ}` 调用它，并用 `refl` 证明结果等于 `zero`。
2. 给 `Default` 增加一个 `Default Bool` 实例（值为 `false`），证明 `default Bool ≡ false`。再删掉这个实例，观察 `ImplicitRequired`，然后用 `⦃d = ...⦄` 显式覆盖修好。
3. 写一个 `{A : Type 0} → ℕ` 的声明并在调用处省略 `A`，观察 `unsolved ?0`；再用 `{A = ℕ}` 调用，确认通过。
4. 把 `ℕ` 赋给 `Type 1`，观察 `TypeMismatch`；定义一个 `record Lift (A : Type 0) : Type 1 where lower : A`，把 `ℕ` 包进去，确认通过。
5. 写一个定义并证明 `f x ≡ ...`，先不写 `unfolding f`，观察报错提示；再补上 `unfolding f`，确认 `refl` 通过。

<details>
<summary>练习 1 参考解答</summary>

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ◌≡◌

const2 {ℓ κ} : {A : Type ℓ} {B : Type κ} → A → B → A
const2 a b = a

const2_test : const2 {A = ℕ} {B = ℕ} zero (suc zero) ≡ zero
unfolding const2
const2_test = refl
```

本机 `antt check --no-cache src` 输出 `2 declaration(s) admitted, 0 rejected, 0 with holes`。
</details>

## 本章重点整理

- 名字是连续字符；`zero+zero` 是一个名字，运算符两边要空格。`◌` 标记运算符参数位置，`«...»` 转义保留字和数字。
- 宇宙是预测式、非累积的：`Type ℓ : Type (ℓ+1)`；`ℕ : Type 0` 不能当 `Type 1` 用；`Type 0 : Type 1`。层级表达式有 `ℓ ⊔ κ`、`ℓ + 1`，内部是饱和 max-plus 正规形。
- 声明由签名行和子句/等式组成；没有 type ascription，用带类型 `let` 或辅助声明。
- 隐式参数 `{x : A}` 只由模式位置决定；决定不了报 `unsolved ?0`，可在使用处写 `{x = e}`。
- 实例参数 `⦃x : A⦄` 走确定性查找；无候选报 `ImplicitRequired`，可用 `⦃d = e⦄` 覆盖；需要计算字段时用 `instance abbrev`。
- 定义默认 opaque；正文计算要 `unfolding`，签名计算要 `unfold f in ...` 或 `abbrev`。

## 自我检核

- [ ] 不看笔记，解释为什么 `zero+zero` 报 `Scope` 而不是 `TypeMismatch`。
- [ ] 写出 `Type 0`、`Type 1`、`ℕ` 三者的类型关系，并说明 AnTT 为什么拒绝 `ℕ : Type 1`。
- [ ] 解释 `{x : A}` 的“模式位置”规则，并举一个能决定、一个不能决定的例子。
- [ ] 解释 `ImplicitRequired` 和 `unsolved ?0` 的差别，以及各自怎么修。
- [ ] 说出实例查找的候选顺序；为什么 `instance abbrev` 对计算结果重要。
- [ ] 解释 `unfolding f` 与 `unfold f in e` 的作用范围差异。
- [ ] 能通过 `antt type`、`antt nf` 验证一个隐式参数是否被正确填充。

## 延伸阅读

- **[AnTT primer](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 §4.1–§4.3（名字、空格、保留字、声明、宇宙、隐式、实例）和 §4.11（`unfolding` / `abbrev`）。学本章规则的日常用法和最简例子；前提是能跑通 `antt check`。
- **[AnTT primer: the language](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-language.md)** — 读 §4.2、§4.3、§4.11。学 level 参数、隐式求解的细节、实例查找的边界和 `unfolding` 的完整规则；前提是读完 primer §4。
- **[AnTT surface syntax](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — 读 §2.1（词法、布局、保留字）和 §2.2（声明、模块、`open`）。学名字和声明在完整语法中的位置；前提是了解本章的基本形式。
- **[AnTT elaborator: bidirectional rules](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/s4-bidirectional-rules.md)** — 读 §4.2、§4.11、§4.11a。学隐式模式位置、实例查找的候选顺序和环检查；前提是知道元变量和双向检查的基本概念（本章“底层机制”）。
- **[AnTT elaborator: blanks and unification](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/s5-metavariables.md)** — 读 §5.1–§5.4 和 §5.5（level 方程）。学元变量表示、Miller 模式统一、记录 η 和 level 元变量；前提是读完本章和 `s4` §4.11。
- **[AnTT overview: Beside other systems](https://github.com/anthropics/rattle/blob/main/antt/docs/overview.md)** — 读 `Absent by design` 和 `Beside other systems`。学 AnTT 与 Lean/Agda/Rocq 在宇宙、透明性、内核上的取舍；前提是对证明助手有基本印象。

这一章建立了名字、宇宙、隐式和实例的规则。下一章把“多个值放在一起”的两条路线展开：平坦的 Σ / 元组，以及带名字的 record。

→ [Ch 5 元组、Σ 类型与记录](./05-tuples-sigma-records.md)
