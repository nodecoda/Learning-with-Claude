# Ch 5 — 元组、Σ 类型与记录

> **目标**：分清 AnTT 里三条“把多个值放在一起”的路线：平坦的 Σ / 元组、匿名 record 类型、带名字的声明 record；掌握 `.0 .1 .2`、`↔`、record literal、投影、`open`、`record r { ... }` 更新、record pattern 和 record η，并能解释它们在内核中的表示。

> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，本机 release 构建；Ubuntu 26.04.1 LTS（x86-64）、8 核、15 GiB RAM。本章所有 `antt` 命令与输出均为本机实测；命令统一加 `--no-cache` 以获得可复现输出。

## 为什么需要这个？

依赖类型语言里，“多个值放在一起”不是一种结构，而是至少三种需求：

1. **数学上的依赖对**：`(n : ℕ) × (n ≡ n)`，第二个分量的类型依赖第一个分量的值。这是 Σ 类型（sigma type）。
2. **匿名的字段集合**：`record { x : ℕ; y : ℕ }`，调用者只关心字段标签和类型，不关心类型有没有名字。这是匿名 record 类型，按结构相等。
3. **有身份的抽象数据类型**：`record Pointed where carrier : Type 0; point : carrier`。两个字段列表相同的声明 record 是两个不同的类型；这是名义（nominal）record。

Agda 的 record 同时承担结构体和 Σ 的职责，Lean 用 structures 和 `Sigma`，Coq/Rocq 用 records 和 `sigT`。AnTT 的做法是把三者分开，并做两个明确选择：`×` 是平坦的、n 元的，组件用 `.0 .1 .2` 取；声明 record 是名义的、非递归的；匿名 record 是结构的，并且 record 有 η 规则。官方 `docs/surface-syntax.md` 的导言把这概括为“minimal Agda with some rough edges sanded off”：Σ 平坦、匿名 record 无名字、声明 record 名义。

为什么不让 record 递归？递归结构交给 `data`（Ch 6）。这样 record 的字段望远镜只依赖参数和前面的字段，内核可以把 record 当成负类型（negative type）处理，β、η 和 Kan 操作都复用同一套结构 record 机制。为什么把 `×` 做成平坦的？因为数学证明里 `(a : A) × P a × Q a` 很常见，如果 `×` 右结合成嵌套，`.2` 就要写成 `.1.1`，每加一个分量就多一层投影。平坦 Σ 让三个分量直接是 `.0 .1 .2`；需要嵌套时显式加括号 `(a : A) × (P a × Q a)`。

`↔` 也值得单独看：在 AnTT 里 `A ↔ B` 就是 `(A → B) × (B → A)`，不是新类型。于是 `swap_iff e = (e.1, e.0)` 直接交换两个方向，不需要模式匹配或额外引理。这种“用已有结构定义常用概念”的风格会一直延续到路径和等价（Ch 10、Ch 15）。

## 先建立直觉

先看 Σ / 元组的“位置”模型，再看 record 的“名字”模型：

```
Σ / 元组（位置）                         record（名字）
────────────────────────────             ────────────────────────────
(a : A) × P a × Q a                      record Pointed where
  .0     .1     .2                         carrier : Type 0
                                           point : carrier
flat：三个字段，直接 .0 .1 .2
nested：(a : A) × (P a × Q a)            record { carrier = ℕ; point = zero }
  .0     .1.0 .1.1                         r.point
  .1 是 (P a × Q a)，不是 Q a              record r { point = suc zero }

A × B = record { 0 : A; 1 : B }           record η：
(a , b) 的字段是 0 和 1                    r ≡ record { f = r.f; ... } 成立
```

两条心智模型：

- **位置模型**：`×` 是右结合的语法糖，但 AnTT 把它展平成同一层字段；`t.0`、`t.1`、`t.2` 直接取对应位置。嵌套必须写括号，嵌套后投影变成 `.1.1`。
- **名字模型**：record 的字段有标签。声明 record 有类型名字，匿名 record 没有；构建时写 `record { label = e; ... }`，访问时写 `r.label`，更新时写 `record r { label = e }`，模式匹配时写 `record { label = p; ... }`。

`open t use f` 把某个 record 值 `t` 的字段投影带到当前作用域；它不是模块 `open`，而是“把这个值的字段名字当作简写”。`open ℕ• use point as base` 之后，`base` 就是 `ℕ•.point`。

## 积、Σ 与 ↔

`(x : A) × B x` 是 Σ 类型。`×` 是平坦的：`(a : A) × P a × Q a` 是一个类型，字段是 `.0`、`.1`、`.2`；它不同于 `(a : A) × (P a × Q a)`，后者只有 `.0` 和 `.1`，`.1` 本身是一个对。

`A ↔ B` 定义为 `(A → B) × (B → A)`，所以 `.0` 是 `A → B`，`.1` 是 `B → A`。运算符优先级：`×` 比 `⊎` 和 `∨₁` 紧，`⊎`、`∨₁` 比 `↔` 和 `≃` 紧，所有这些都比 `→` 紧。于是 `A ↔ B → C` 读作 `(A ↔ B) → C`，而 `A → B ↔ C` 读作 `A → (B ↔ C)`。Lean 的 `↔` 比 `→` 松；从 Lean 迁移时要特别注意括号。

下面的例子定义一个三元 Σ：`n : ℕ`，`n ≡ n` 的证明，再加一个 `ℕ`。`Triple` 是普通定义，默认 opaque，所以在 `triple` 和 `third` 的正文里要用 `unfolding Triple` 才能把 `Triple` 看成 `×`。

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ◌≡◌
from std.Logic use ◌↔◌

Triple : Type 0
Triple = (n : ℕ) × (n ≡ n) × ℕ

triple : Triple
unfolding Triple
triple = (zero, refl, suc zero)

third : Triple → ℕ
unfolding Triple
third t = t.2

swap_iff : {A B : Type 0} → A ↔ B → B ↔ A
swap_iff e = (e.1, e.0)
```

本机 `antt check --no-cache src`：

```
src/Lib.antt: 4 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_a`: 1 module(s), 4 declaration(s) admitted, 0 not, with 6 module(s) of its dependencies (6 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 4 declaration(s) admitted, 0 not, in 0.24 s
```

`triple` 的第三个分量是 `suc zero`，所以 `third triple` 计算到 `suc zero`；但 `triple` 本身也是 opaque，若要在证明里计算它，需要 `unfolding Triple triple third`。`swap_iff` 不需要 `unfolding`，因为它只是对输入对做投影和重新配对。

嵌套 Σ 的边界例子：`Nested` 只有两个字段，`.1` 是 `(n ≡ n) × ℕ`。把三个分量直接写成一个元组会被拒绝，报错会告诉你缺括号：

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ◌≡◌

Nested : Type 0
Nested = (n : ℕ) × ((n ≡ n) × ℕ)

nested_bad : Nested
unfolding Nested
nested_bad = (zero, refl, suc zero)
```

本机 `antt check --no-cache src` 的关键输出：

```
src/Lib.antt:9:14: TypeMismatch: in `nested_bad`: this tuple has 3 components but its type has 2 (if a component of the type is itself a product, it is written as a tuple inside the tuple: `(a , (b , c))`)
  the type is `Nested`
  computed, `Nested` reads `(x : ℕ) × (x ≡ x × ℕ)`
src/Lib.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes
```

注意输出里 `Nested` 被计算成 `(x : ℕ) × (x ≡ x × ℕ)`，其中 `×` 的优先级让 `x ≡ x × ℕ` 读作 `(x ≡ x) × ℕ`。正确写法是 `(zero, (refl, suc zero))`；取第三个分量用 `nested.1.1`，但 `nested` 是 opaque，证明里要先 `unfolding nested`。

## 记录：名义类型、匿名类型与字段

声明 record 的语法是 `record Name (params) : Type ℓ where`，字段写在 `where` 下，一行一个，可带 `pub`。声明 record 是名义的：类型构造子有独立身份，只有参数可转换时两个 `R p` 才相等；两个字段列表相同的不同声明不是同一个类型。record 是非递归的：字段类型只能依赖参数和前面的字段，不能提到 record 自己。

字段类型可以依赖前面的字段。字段标签可以是名字，也可以是数字；数字字段在后续字段类型里要用 `«0»` 写，或者用 `0 as n : ℕ` 给字段起一个后续可用的名字。字段类型在 `record { ... }` 字面量里按声明顺序检查。

匿名 record 类型不需要声明：`record { x : A; y : B x }` 直接是一个类型；`record { x = a; y = b }` 是它的值；`p.x` 取字段。两个匿名 record 类型在字段标签相同、顺序相同、类型相等时相等。`A × B` 就是 `record { 0 : A; 1 : B }`，所以元组只能填标签 `0`、`1`、… 的 record；`record {}` 是无字段类型，也是它的唯一值。

record 的构建、投影、更新、`open` 和模式匹配：

- `record { f = e; ... }`：给出所有字段，按标签匹配；
- `r.f`：投影，绑定比应用紧，`h r.f` 是 `h (r.f)`；对不是名字的项要加括号，如 `(g x).f`；
- `record r { f = e }`：更新，未写的字段取 `r` 的对应字段；`r` 是名字或括号里的项；嵌套更新写 `record r { p.f = e }`；
- `open t use x, y as z, f.{a, b}`：把 `t` 的字段（或 `t.f` 的字段）带到当前块；
- `record { x = p; y = q }`：record pattern，按标签绑定，可写 `..` 省略不关心的字段；模式里字段可以继续是构造子模式，但一个 record pattern 不能作为一个 `elim` 的整层分支；
- record 有 η：`r ≡ record { f = r.f; ... }` 成立，所以 `record_eta r = refl` 可以直接证明。

下面是一个完整的记录例子：`Pointed` 是 `Type 1` 的声明 record（`carrier : Type 0` 本身是类型，所以 record 住在 `Type 1`）；`ℕ•` 是一个具体值；`open` 把 `point` 暴露为 `base`；`moved` 用 `record ℕ• { point = suc zero }` 更新；`far`、`near`、`first_of_two` 展示匿名 record 的投影、λ 模式、`let` 模式和 `..`；`record_eta` 展示 η；`dep` 展示后一个字段依赖前一个字段。

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ◌≡◌
from std.Logic use ◌↔◌

Triple : Type 0
Triple = (n : ℕ) × (n ≡ n) × ℕ

triple : Triple
unfolding Triple
triple = (zero, refl, suc zero)

third : Triple → ℕ
unfolding Triple
third t = t.2

swap_iff : {A B : Type 0} → A ↔ B → B ↔ A
swap_iff e = (e.1, e.0)

pub record Pointed : Type 1 where
  pub carrier : Type 0
  pub point : carrier

abbrev ℕ• : Pointed
ℕ• = record { carrier = ℕ; point = zero }

open ℕ• use point as base

base_is_zero : base ≡ zero
base_is_zero = refl

moved : Pointed
moved = record ℕ• { point = suc zero }

moved_point : unfold moved in moved.point ≡ suc zero
unfolding moved
moved_point = refl

far : record { x : ℕ; y : ℕ } → ℕ
far p = p.y

corner : ℕ
corner = far (record { x = zero; y = suc zero })

near : record { x : ℕ; y : ℕ } → ℕ
near = λ record { x = a; y = b }. a

first_of_two : record { x : ℕ; y : ℕ } → ℕ
first_of_two p = let record { x = a; .. } = p in a

record_eta : (r : Pointed) → r ≡ record { carrier = r.carrier; point = r.point }
record_eta r = refl

dep : record { n : ℕ; ok : n ≡ n }
dep = record { n = suc zero; ok = refl }
```

本机 `antt check --no-cache src`：

```
src/Lib.antt: 15 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_a`: 1 module(s), 15 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 15 declaration(s) admitted, 0 not, in 0.23 s
```

查几个类型和正规形：

```sh
antt type --no-cache src/Lib.antt third
antt type --no-cache src/Lib.antt dep
antt nf --no-cache src/Lib.antt corner
antt nf --no-cache src/Lib.antt dep
```

本机输出：

```
Triple → ℕ
```

```
record {n : ℕ; ok : n ≡ n}
```

```
suc zero
```

```
src/Lib.antt: note: proofs are not computed, so their calls are left as written; `--proofs` computes them
record {n = suc zero; ok = refl {A = ℕ} {a = suc zero}}
```

`moved_point` 的类型写法是一个重要细节：`moved` 是 opaque，投影 `moved.point` 在签名里不会因为 `unfolding moved` 而计算，所以签名要写 `unfold moved in moved.point ≡ suc zero`，正文再写 `unfolding moved`。如果只写 `unfolding moved`，签名仍会报 `ConstructorOfWrongType`，说 `suc` 被检查到 `moved.carrier`，而 `moved.carrier` 还不是数据类型的计算形式。

两个 record 边界错误：

```antt
from std.Nat use ℕ, zero

bad_tuple : record { x : ℕ; y : ℕ }
bad_tuple = (zero, zero)

missing_field : record { x : ℕ; y : ℕ }
missing_field = record { x = zero }
```

本机 `antt check --no-cache src` 的关键输出：

```
src/Lib.antt:4:13: ExpectedRecord: in `bad_tuple`: a value of `record {x : ℕ; y : ℕ}` is built with `record { x = …; y = … }`, not as a tuple: a tuple has the fields `0`, `1`, …, two or more
src/Lib.antt:7:17: TypeMismatch: the field `y` of `record {x : ℕ; y : ℕ}` is missing — its fields are `x`, `y` (in `missing_field`)
src/Lib.antt: 0 declaration(s) admitted, 2 rejected, 0 with holes
```

元组只能填标签 `0`、`1`、…；带名字标签的 record 必须用 `record { ... }` 构建。`record { x = zero }` 缺字段会被拒绝；record literal 不支持默认值，也不支持 `..`（`..` 只在 pattern 里用）。

## 底层机制：记录在 elaborator 与内核里

### 结构 record 与声明 record

AnTT 内核里有两类 record：

- **结构 record**：`A × B` 和匿名 `record { x : A; y : B x }` 都是结构 record，标签是 `0, 1, ...` 或字段名。两个结构 record 类型在标签序列和字段类型相等时相等。`record {}` 是空结构 record，也是它的唯一值。
- **声明 record**：`record Pointed ... where` 在内核里是一个名义类型构造子 `Pointed`，有独立的类型身份。两个字段列表相同的声明 record 不相等。它的字段望远镜依赖参数和前面的字段；`crates/antt-terms/src/record.rs` 的模块注释明确写了：声明 record 是 nominal、non-recursive，字段类型在 record 名字进入作用域之前检查，所以字段不能提到 record 自己。

内核为声明 record 派生的是很小的东西：形成规则 `(ps : Γ_P) → Type ℓ` 和字段望远镜；引入是 record literal，消去是投影 `t.f`，二者复用结构 record 的望远镜机制，所以 β、η 和 Kan 操作也复用同一套。`docs/kernel/signatures.md` 的 “Record declarations” 和 `docs/kernel/core.md` 的 record 部分给出规则；`crates/antt-terms/src/record.rs` 的 `RecordSig`、`Globals::add_record` 是内核入口。

### elaborator 做什么

- **record literal**：检查每个字段的类型，按声明顺序；如果字段类型依赖前面的字段，前面字段的值会进入后面字段的检查上下文。缺字段、重复字段、私有字段都会在 elaborator 拒绝。
- **投影**：`r.f` 先检查 `r` 的类型是否是某个 record，再找到字段 `f`。`r` 不是名字时要用括号；`(g x).f`。如果 `r` 是声明 record 的变量，投影就是内核投影；如果是匿名的结构 record，同样走结构投影。
- **更新**：`record r { f = e }` 被展开成“取 `r` 的所有字段，把 `f` 换成 `e`”的 record literal；嵌套更新 `record r { p.f = e }` 递归地更新 `r.p`。未写的字段保留 `r.g`；如果某个后续字段的类型依赖被改动的字段，而它的类型因此改变，就必须一起给出，否则报 `kept-field-has-another-type`。
- **`open t use ...`**：把 `t.f` 投影作为名字绑定到当前块。`t` 可以是一个项，不只是变量；如果 `t` 不是变量或变量的投影，elaborator 会先为它建一个隐藏定义（名字取第一个 opened 名字，`where` 块里叫 `opened`），以免每次使用都重复计算 `t`。`open` 带来的运算符沿用字段的 fixity；`open t use f as g` 改名字但不改 fixity。
- **record pattern**：按标签绑定字段，可以写 `..` 省略其余字段；在 `let`、λ 和子句里都能用。在子句里，record pattern 的字段可以继续是构造子模式；如果先匹配某个字段，而后续字段不被任何子句或类型约束，AnTT 可以证明 `f (record r { y = b }) ≡ f r` 是 `refl`，但递归、索引类型、高维类型或对另一个参数的先前匹配可能破坏这一点。
- **η**：record 有 η 规则，所以 `r` 和 `record { f = r.f; ... }` 定义相等；`record_eta r = refl` 直接成立。注意 η 不是所有单构造子数据类型的规则：空 record 和 `Prim.Unit` 有 η，但一个只有一个构造子的 `data` 类型没有定义 η（`docs/kernel/core.md` 的 definitional 列表明确说 “η for a one-constructor DATA type” 不在其中）。

### 与 `unfolding` 的关系

`Pointed` 是声明，`ℕ•` 是 `abbrev`，所以 `ℕ•` 在所有地方展开；`moved` 是普通定义，默认 opaque。签名里的类型计算不看 `unfolding` 行，因此 `moved.point` 要写在 `unfold moved in ...` 里。这个规则在 Ch 9 会展开讲；在 record 里它经常出现在“投影一个定义过的 record 值”的证明中。

## 对比与取舍

| 结构 | 相等性 | 字段访问 | 构建 | 典型用途 | 代价 |
|---|---|---|---|---|---|
| `(x : A) × B x` / `×` | 结构；平坦 n 元 | `.0 .1 .2` | `(a, b, c)` | 数学上的依赖对、`↔`、存在性 | 嵌套要括号；字段没有名字 |
| 匿名 `record { x : A; y : B x }` | 结构；标签+顺序+类型 | `r.x` | `record { x = ... }` | 临时结构、参数包、测试数据 | 每次写全字段标签；不能递归 |
| 声明 `record R where` | 名义；两个声明不相等 | `r.f` | `record { f = ... }` | 代数结构、接口、带身份的 API | 需要声明；不能递归 |
| `data` | 名义；构造子区分 | 模式匹配 / `elim` | 构造子 | 递归结构、变体、索引族 | 需要处理覆盖和终止（Ch 6、Ch 7） |

record 与 Σ 的取舍：

- **平坦 `×`**：数学写法紧凑，`.2` 直接取第三个分量；代价是嵌套类型必须显式加括号，读者要记住扁平化规则。
- **声明 record**：字段名和类型名提供文档性，`open` 和更新方便；代价是名义相等，两个字段相同的声明不能互换，且不能递归。
- **匿名 record**：不用先声明，结构相等，适合临时组合；代价是标签必须一致，且不能像声明 record 那样用 `open` 之外的名字空间管理。
- **η**：record 的 η 让“按字段相等”直接变成定义相等，`record_eta r = refl` 成立；代价是 elaborator 在统一时要处理记录 η 和字段投影，`s5` 的元变量规则里有专门的记录拆分与 η 规则。
- **非递归**：record 不能自引用，递归树、列表、语法树要写 `data`；好处是 record 的类型形成和字段检查更简单，内核可以复用结构 record 的 Kan 规则。

## 踩雷集锦

1. **错误直觉**：`(a : A) × P a × Q a` 是嵌套的，`.1.1` 取第三个分量。  
   **正确认识**：`×` 是平坦的，三个字段是 `.0`、`.1`、`.2`。要嵌套必须写 `(a : A) × (P a × Q a)`，这时才用 `.1.1`。

2. **错误直觉**：元组可以直接填任何 record，只要字段数量对。  
   **正确认识**：元组只填标签为 `0, 1, ...` 的 record；带名字标签的 `record { x : ℕ; y : ℕ }` 必须用 `record { x = ...; y = ... }`，否则报 `ExpectedRecord`。

3. **错误直觉**：`unfolding moved` 会让签名里的 `moved.point` 也展开。  
   **正确认识**：`unfolding` 行只作用于正文。签名里要写 `unfold moved in moved.point ≡ suc zero`，正文再写 `unfolding moved`；或者把 `moved` 标成 `abbrev`。

4. **错误直觉**：所有单构造子类型都有 η，`refl` 都能证明 `r ≡ record { ... }`。  
   **正确认识**：record 有 η，空 record 和 `Prim.Unit` 也有；但只有一个构造子的 `data` 类型没有定义 η。`record_eta` 之所以是 `refl`，是因为 `Pointed` 是 record。

5. **错误直觉**：record 可以像 `data` 一样递归，写 `record Tree where children : List Tree`。  
   **正确认识**：record 按规则非递归，字段类型不能提到 record 自己。递归结构用 `data`（Ch 6），或 `std.Former` / `std.Mu` 这样的固定点编码。

6. **错误直觉**：record literal 可以省略字段，未写的字段有默认值。  
   **正确认识**：`record { ... }` 必须给全字段；省略字段只在 `record r { ... }` 更新和 record pattern 的 `..` 里允许。`record r { ... }` 保留未写的字段，但若后续字段类型因更新而改变，仍要显式给出。

## 进阶：再往深一层

### 依赖字段与 `as`

字段类型可以引用前面的字段。`record { n : ℕ; ok : n ≡ n }` 里，`ok` 的类型依赖 `n`。如果字段标签是数字，后续字段要用 `«0»` 写；可以用 `0 as n : ℕ` 在标签 `0` 的位置绑定名字 `n`，后面的字段就能写 `n`。注意 `as` 只改后续字段里可见的名字，不改标签：这个 record 的标签仍然是 `0` 和 `ok`，所以值要写 `record { 0 = zero; ok = refl }`，不能写成元组。

### 嵌套更新

`record o { p.x = suc zero }` 是 `record o { p = record o.p { x = suc zero } }` 的简写。下面的例子定义 `Inner`、`Outer`，构造 `o`，更新 `o.p.x`，并用 `unfold o' in` 在签名里计算 `o'.p.x`；同时给出 `dep2` 的 `as` 写法。

```antt
from std.Nat use ℕ, zero, suc
from std.Path use refl, ◌≡◌

record Inner : Type 0 where
  x : ℕ

record Outer : Type 0 where
  p : Inner
  y : ℕ

o : Outer
o = record { p = record { x = zero }; y = suc zero }

o' : Outer
o' = record o { p.x = suc zero }

o'_x : unfold o' in o'.p.x ≡ suc zero
unfolding o'
o'_x = refl

dep2 : record { 0 as n : ℕ; ok : n ≡ n }
dep2 = record { 0 = zero; ok = refl }
```

本机 `antt check --no-cache src`：

```
src/Lib.antt: 6 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_a`: 1 module(s), 6 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 6 declaration(s) admitted, 0 not, in 0.24 s
```

`antt nf --no-cache src/Lib.antt "o'"` 输出 `record {p = record {x = suc zero}; y = suc zero}`；`antt type --no-cache src/Lib.antt dep2` 输出 `record {0 : ℕ; ok : «0» ≡ «0»}`。注意 `dep2` 的类型打印把 `as` 名字还原成 `«0»`，因为标签还是 `0`。

### record η 与统一

record η 不只用于证明，也用于 elaborator 的元变量求解。`docs/elaborator/s5-metavariables.md` §5.2 的 D1–D4 描述了元变量在 record 类型上如何拆成字段空白、如何把 `record { f = t.f; ... }` 还原成 `t`、以及“一个元素的类型”如何自动填值。理解这一点，能解释为什么 `record_eta r = refl` 成立，也能解释为什么某些 `_` 在 record 字段上会被自动填上。

### 私有字段与 `pub`

record 的字段可以逐个标 `pub`。在 record 所在模块及其子模块之外，没有 `pub` 的字段不能被投影、`open` 或命名，也不能用 `record { ... }` 构建含私有字段的值。私有字段的值仍可通过其他途径到达，所以“私有”是名字可见性规则，不是信息隐藏的安全边界；模块和可见性在 Ch 8 展开。

### 与模块、section 的连接

声明 record 常被当作 section 的参数或类型类实例的载体。`open t use ...` 可以打开一个 record 值的字段；`mod _ (M : Monoid A) where` 把 record 作为 section 参数，后面的引理自动接收它。`std.Algebra` 里的 `Group`、`Ring` 等就是这种用法。Ch 8 会讲 `mod _` 和 `use`，Ch 9 会讲为什么这些结构常常标 `abbrev` 或 `unfoldable pub`。

## 动手练习

1. 定义 `prod_comm : {A B : Type 0} → A × B → B × A`，证明 `prod_comm (prod_comm p) ≡ p`。提示：`×` 有 η，`unfolding prod_comm` 后可以试 `refl`。
2. 定义一个 `Pointed` 值 `ℕ••`，让 `point = suc zero`，用 `record ℕ• { point = ... }` 更新，并证明 `ℕ••.point ≡ suc zero`。注意签名里的投影需要 `unfold`。
3. 写一个依赖 record `record { n : ℕ; ok : n ≡ n }`，构造 `n = suc zero` 的值，用 `antt type` 和 `antt nf` 观察字段依赖。
4. 故意把元组赋给 `record { x : ℕ; y : ℕ }`，记录 `ExpectedRecord`；再故意漏掉一个字段，记录 `TypeMismatch`。
5. 定义 `Inner`、`Outer` 两个 record，用 `record o { p.x = ... }` 更新嵌套字段，并证明更新后的投影值。

<details>
<summary>练习 1 参考解答</summary>

```antt
from std.Path use refl, ◌≡◌

prod_comm : {A B : Type 0} → A × B → B × A
prod_comm p = (p.1, p.0)

prod_comm_invol : {A B : Type 0} → (p : A × B) → prod_comm (prod_comm p) ≡ p
unfolding prod_comm
prod_comm_invol p = refl
```

本机 `antt check --no-cache src` 输出 `2 declaration(s) admitted, 0 rejected, 0 with holes`。
</details>

## 本章重点整理

- `(x : A) × B x` 是 Σ；`×` 平坦、n 元，字段 `.0 .1 .2`；嵌套要写括号，投影变成 `.1.1`。
- `A ↔ B` 是 `(A → B) × (B → A)`；`×` 比 `⊎`/`∨₁` 紧，`⊎`/`∨₁` 比 `↔`/`≃` 紧，全部比 `→` 紧。
- 声明 record 是名义的、非递归的；匿名 record 是结构的；`A × B` 是标签 `0, 1` 的结构 record。
- `record { ... }` 构建、`r.f` 投影、`record r { ... }` 更新、`open t use ...` 引入字段、record pattern 按标签匹配、`..` 省略字段。
- record 有 η：`record_eta r = refl` 成立；单构造子 `data` 没有定义 η。
- 字段类型可以依赖前面的字段；数字标签后续用 `«0»`，或 `0 as n` 绑定名字。
- 投影 opaque 定义时，签名用 `unfold r in ...`，正文用 `unfolding r`。

## 自我检核

- [ ] 不看笔记，画出 `(a : A) × P a × Q a` 与 `(a : A) × (P a × Q a)` 的字段树，并说出 `.1`、`.2`、`.1.1` 分别取什么。
- [ ] 解释 `A ↔ B` 的定义和运算符优先级；`A → B ↔ C` 应该怎么读？
- [ ] 说出声明 record 与匿名 record 的相等性差异；为什么 `record Pointed` 是名义的？
- [ ] 写出 `record r { f = e }` 的展开含义；什么时候必须同时给出后续字段？
- [ ] 解释 `open ℕ• use point as base` 之后 `base` 是什么；`open` 与模块导入的区别是什么？
- [ ] 解释 record η 为什么让 `record_eta r = refl` 成立；为什么单构造子 `data` 不行？
- [ ] 解释 `moved_point` 的签名为什么需要 `unfold moved in`，而正文需要 `unfolding moved`。
- [ ] 能通过 `antt type`、`antt nf` 验证一个 record 的类型和字段值。

## 延伸阅读

- **[AnTT primer](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 §4.4（元组、`×`、`.0 .1`、`↔`、record、`open`）。学本章语法和最小例子；前提是读完 Ch 4。
- **[AnTT primer: the language](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-language.md)** — 读 §4.4 的完整细字，特别是 record literal、`record r { ... }` 更新、`open t use ...`、record pattern 和 η。学边界规则；前提是能跑通本章例子。
- **[AnTT surface syntax](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — 读 §1.5（Records、匿名 record、Σ）和 §2.2（record 与 `open`）。学完整语法和与 `×` 的优先级；前提是了解本章的基本形式。
- **[AnTT kernel: data signatures](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/signatures.md)** — 读 “Record declarations” 和 R6 附近关于层级与字段的规则。学内核如何检查声明 record 的字段望远镜和层级；前提是知道类型构造子和宇宙层级（Ch 4）。
- **[AnTT elaborator: bidirectional rules](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/s4-bidirectional-rules.md)** — 读 §4.5（应用、投影、构造子）和 §4.6（元组与 record literal）。学投影、更新、record pattern 的检查规则；前提是读完本章和 Ch 4 的隐式规则。
- **[AnTT terms: record declarations](https://github.com/anthropics/rattle/blob/main/antt/crates/antt-terms/src/record.rs)** — 读文件头的模块说明和 `RecordSig`。学声明 record 的 nominal、non-recursive 设计如何在 Rust 内核中落地；前提是能读 Rust 并了解内核项的基本形状。

下一章从“把值放在一起”转到“定义新的数据类型并递归计算”：`data`、模式匹配、`elim`、结构递归和 `mutual`。

→ [Ch 6 data、模式匹配与递归](./06-data-pattern-matching-recursion.md)
