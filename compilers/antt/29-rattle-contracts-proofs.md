# Ch 29 — 契约、证明义务与手写证明

> **目标**：把 Rattle 的函数契约读成 AnTT 命题，理解 `requires` / `ensures` / `#[total]` / `#[never_panics]` / `#[unconfined]` 如何变成证明义务，读懂 `needs`、`given`、`known`、`prove!`、`Invariants.antt` 与 `by_hand` 的角色，并能判断一个函数该用自动 tactic、显式证明、循环不变量还是分离逻辑手写证明。
>
> **环境**：Rattle 源码位于 `/data/rattle/rattle`，AnTT 源码位于 `/data/rattle/antt`。本章以官方 `GUIDE.md`、`REFERENCE.md`、`BY_HAND.md`、`compiler/proving/` 与 `compiler/backend/refinement/` 为依据，代码片段和输出来自这些文件；本机没有运行 Rattle 全量构建，因此不把文档片段伪装成实测构建结果。

## 为什么需要这一章

Ch 28 说明了 Rattle 的大图：源码先降为 MIR，契约和证明用 AnTT 写，后端定理再把 MIR 的行为带到可执行文件。真正写 Rattle 程序时，最先卡住人的通常不是语法，而是三个问题：

1. 我写的 `ensures` 到底在说什么，哪些变量在契约里可见？
2. 编译器生成的 `needs.foo-needs` 记录里，每个字段对应什么证明义务？
3. 什么时候应该让默认 tactic 处理，什么时候必须写循环不变量，什么时候只能写分离逻辑手写证明？

这三个问题分别对应契约、证明义务和证明工程。把它们分清以后，`proofs/` 目录不再是一堆“为了让构建通过而补的 AnTT 文件”，而是一张可审计的证明结构图。

Rattle 的设计把“内存安全”和“功能正确”分开处理。对于大多数安全代码，借用检查和派生过程负责内存与所有权，证明生成器只留下与值和契约有关的 goal；对于裸指针、带星号子句和少数借用模式，编译器要求作者直接给出分离逻辑证明。无论哪条路径，最终都由 AnTT 内核检查写下来的项。理解这条分界，才能读懂为什么某些函数仅需一个 `grind_qf`，另一些函数却要几百行 `implementing` 脚本。

## 先建立直觉

把一次 Rattle 验证想成“编译器生成一张待填的表，AnTT 检查这张表”：

```
Rattle 源码
  fn f(x) requires P ensures Q
        │
        ▼
MIR + 契约（specs/*.antt 中的 AnTT 命题）
        │
        ├── 借用检查器：给出所有权/借用状态（不进入 TCB）
        │
        ├── derivation：把每条语句变成 typing rule（不进入 TCB）
        │
        ▼
proof-terms：生成 goals 与已知事实
  needs.f-needs : record { goal₁ : ...; goal₂ : ... }
  given.f       : 循环不变量、measure、ghost 参数
        │
        ▼
proofs/*.antt：填 record、调用 tactic、写 prove! 或 by_hand
        │
        ▼
AnTT 内核检查 proof term
        │
        ▼
MIR 满足契约，交给后端定理
```

图里有两个常被混淆的点：

- **契约不是运行时检查**。`requires` 和 `ensures` 在编译时变成 AnTT 命题，运行时不会插入断言；验证过的调用者负责证明前置条件，被验证的函数负责证明后置条件。
- **借用检查器和证明生成器都不在 TCB**。它们可以很复杂，也可以有 bug；只要它们生成的最终 proof term 被 AnTT 内核接受，结论就成立。因此“证明生成器算错了”最多导致构建失败或生成错误的 goal，不会直接让错误程序通过。

另一个关键点是：Rattle 的契约是关于**模型值**的，不是关于机器字节的。`u8` 在契约里是自然数，`Vec<T>` 是列表，`&mut` 有 `.old` 和 `.new`，`&` 有 `.now`。这让同一个 `ensures` 可以同时描述 Rattle 值和后端证明要保留的抽象行为。

## 契约：函数假设什么、保证什么

### 一个最小契约

官方 `GUIDE.md` 的 `max` 例子是：

```rattle
#[total]
pub fn max(x: u8, y: u8) -> u8
    ensures { result ≡ specs.larger x y }
{
    if x < y { y } else { x }
}
```

`specs.larger` 定义在 crate 的 `specs/` 目录里：

```antt
from Prim.Native.Nat use ℕ
from native.Bool use ltb
from std.Bool use cond

abbrev pub larger : ℕ → ℕ → ℕ
larger x y = cond (ltb x y) y x
```

这里有三层含义：

1. `specs` 是这个 crate 自己的 AnTT 库，Rattle 函数不能直接出现在契约里，所以要用 AnTT 重写一份数学定义。
2. `abbrev` 让证明可以直接展开 `larger`，不需要额外写 `unfolding`。
3. `#[total]` 额外要求 `max` 不 panic 且终止；`ensures` 只保证返回值等于较大者。

### 契约里能看见什么

Rattle 在每个 clause 中提供以下名字：

- 函数的每个参数，按参数名可见；
- `ensures` 中的返回值，名字是 `result`；
- `specs`：crate 的 `specs/` 库；
- `types`：编译器为源类型生成的 AnTT 定义，例如 `types.LIMIT`；
- 一个 prelude：数字、列表、逻辑等常用定义；
- 通过 `ghost { from .. use .. };` 额外导入的名字。

这些名字都指向模型值。`u8` 是 `ℕ`，有符号整数是 `ℤ`，`Vec` 是 `List`。因此契约里可以写 `x < 100`、`length xs ≤ n`、`result ≡ ...`，而不是写机器整数运算。

### 子句与属性

Rattle 的契约由若干 clause 和属性组成：

| 写法 | 含义 | 调用者要证明什么 | 被调用者要证明什么 |
|---|---|---|---|
| 无契约 | 无 UB，不通过参数/static 之外的通道做 IO；可能 panic 或不停 | 无 | 内存安全 |
| `requires { P }` | 调用前必须满足 `P` | `P` | 可假设 `P` |
| `ensures { Q }` | 若函数返回，则 `Q` 成立 | 无 | 返回时证明 `Q` |
| `#[never_panics]` | 函数不 panic | 无 | 每条路径不触发 panic |
| `#[total]` | 不 panic 且终止；系统调用可能阻塞，所以 total 代码不做 IO | 无 | 终止 + 不 panic |
| `#[unconfined]` | 可以退出、做任意 IO，例如 `println!` | 无 | 只保证允许的效果 |
| `#[partial]` | 取消 crate 级 `#![total]` | 无 | 只保证 partial 契约 |
| `total_if { T }` | 在条件 `T` 成立时终止 | 调用 total 上下文时要证明 `T` | 在 `T` 下终止 |
| `limited_to` / `spec` | 限制函数可做的效果或给出完整 spec | 证明允许的效果 | 证明效果不超出限制 |

一个 crate 可以在根上写 `#![total]` 或 `#![never_panics]`，给所有函数设默认；单个函数用 `#[partial]` 退出 `#![total]`。Rust 方言的 crate 一般默认 `#[unconfined]`，所以 `main` 可以自由 `println!`，但不能同时要求 `#[total]` 和带 IO 的 `ensures`。

### 引用与变化

`&` 和 `&mut` 的契约需要描述“调用前后”的值：

- 对 `&T`，`x.now` 是它指向的当前值；
- 对 `&mut T`，`x.old` 是调用前的值，`x.new` 是借用结束时的值。

官方 `push` 例子：

```rattle
pub fn push(&mut self, value: T)
    ensures { self.new ≡ self.old ++ [ value ] }
```

这个契约没有要求 `push` 一定成功分配内存；它描述的是：如果函数返回，`self` 的新模型等于旧模型追加一个元素。堆耗尽、栈溢出和线程饥饿属于资源或调度边界，不在这条 `ensures` 的覆盖范围内。

### 类型不变量与模型

类型也可以有契约。`ghost` 字段只存在于证明中，用来表达类型不变量；`Model` 把源类型映射到契约里使用的数学值。官方 `Even` 例子：

```rattle
use std::marker::Model;

#[derive(Drop)]
pub struct Even {
    n: u8,
    ghost even: { n % 2 ≡ 0 },
}

impl Model for Even {
    ghost Value = { ℕ };
    ghost Even = { λ n. n };
}

impl Even {
    #[total]
    pub fn new() -> Even
        ensures { result ≡ 0 }
    {
        Even { n: 0 }
    }
}
```

这里：

- `even` 是 ghost 字段，创建或修改 `Even` 的代码必须证明 `n % 2 ≡ 0`；任何拿到 `Even` 的代码都可以假设它成立。
- `Model` 说契约把 `Even` 看成一个自然数，映射是 `λ n. n`。
- `new` 的 `ensures` 可以写 `result ≡ 0`，因为 `result` 的模型就是 `n`。

这个例子还留下两个 goal，由默认 tactic 证明。它展示了 Rattle 的一个核心习惯：**把数据结构的约束放进类型，把类型的行为放进 Model，再把函数的性质写成普通契约**。

## 证明义务：从契约到 record

### `needs.f-needs` 是什么

对每个函数 `f`，Rattle 生成一个记录类型 `needs.f-needs`，每个字段对应一个待证 goal。证明 `f` 就是构造这个 record 的一个值。官方 `max` 的 proof 文件：

```antt
from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

use Rattle.a.crate.needs as needs
from std.Logic use inl, inr

pub max {𝓁} : needs.max-needs {𝓁}
max = record { returns = λ known. elim known.if-x-y.branch [ inl way ↦ grind_qf | inr way ↦ grind_qf ] }
```

逐段读：

- `from RattleGenerated.Prelude use ThisTarget` 和 `mod proofs ⦃this_target : ThisTarget⦄ where` 是 proof 文件的固定开头。契约和证明都带目标参数和宇宙层级，所以证明要绑定 `{𝓁}` 并传下去。
- `use Rattle.a.crate.needs as needs` 引入 crate `a` 的 goal 记录。
- `pub max {𝓁} : needs.max-needs {𝓁}` 声明“我给出 `max` 的全部 goal 的证明”。
- `max = record { returns = ... }` 逐个填字段。这里只有一个字段 `returns`，表示返回值满足 `ensures`。
- `λ known. ...` 接收路径上已知的事实。`known.if-x-y.branch` 表示 `if x < y` 走了哪一边；`elim` 对这个分支做 case split，两边都用 `grind_qf` 关闭。
- `inl` / `inr` 是逻辑析取的左右注入，`elim` 在这里把 `if` 的分支事实拆成两个 case。

这个 proof 文件不是“给编译器一个提示”，而是一个真正的 AnTT 项；它的类型是 `needs.max-needs`，内核检查它是否构造了完整 record。

### `given`、`known` 与 `needs` 的分工

可以把三组名字记成：

| 名字 | 来源 | 作用 |
|---|---|---|
| `given` | 编译器从函数签名、类型和 `Invariants.antt` 生成 | 函数可假设的前提、循环不变量、measure、ghost 参数 |
| `needs` | 编译器从函数体生成 | 函数必须证明的 goal 记录 |
| `known` | 证明项里的局部上下文 | 当前路径已经知道的事实，例如分支、调用返回、`prove!` 结果 |

`given` 和 `needs` 的声明位于 `Rattle.CRATE.crate.given` 与 `Rattle.CRATE.crate.needs`。`Invariants.antt` 提供 `given` 里的循环不变量和 measure；其他 proof 文件负责填 `needs`。编译器不会让一个答案改变 goal 的陈述：`Invariants.antt` 决定“要证明什么”，`proofs/*.antt` 决定“怎么证明”。

### 默认 tactic、hole 与 `prove!`

如果每个 goal 都手写， proof 文件会非常冗长。Rattle 允许在 `proofs/Lib.antt` 里设置默认 tactic：

```antt
pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
```

它会尝试所有没有被显式回答的 goal。对简单算术、等式和分支事实，这通常足够；对需要归纳、循环不变量或手写分离逻辑的 goal，它不会凭空产生证明。

如果多个 goal 需要同一个中间事实，可以在函数体里写 `prove!`：

```rattle
let (left, right) = (a / 2, b / 2);
prove! { left + right < 256 };
left + right
```

`prove!` 会生成一个名为 `prove` 的 goal，后面的 goal 可以通过 `known.prove` 使用它。它不会运行，也不属于函数契约；它只是把证明中重复用到的中间结论显式化。`prove!` 里还可以引用入口参数，例如 `args.a`；对 `&mut` 变量 `n`，`n.old` 是当前指向的值。

`?` 是 hole：构建时打印 goal 和已知上下文，让你先看清要证什么。`{! e !}` 是 probe：它同时打印 goal，并告诉你候选 `e` 为什么 fit 或不 fit。hole 只用于开发循环，最终构建不能留下 hole。

### 证明项文件的命名

`compiler/proving/proof-terms/README.md` 把生成的证明项分成几类：

| 名字 | 含义 | 谁写 |
|---|---|---|
| `NAME-given` | 作者给出的循环不变量、measure、ghost 参数 | 作者写 `Invariants.antt`，编译器包装 |
| `NAME-needs` | 作者需要证明的目标 record | 编译器生成，作者填 |
| `NAME-lemma` | 从答案合成的函数定理 | 编译器合成，AnTT 检查 |
| `NAME-by_hand` | 替换编译器生成的整函数证明 | 作者手写 |

这里的 `lemma` 不是“编译器信任的结论”，而是编译器把各个 goal 的证明组装成函数定理时产生的项。它和 `by_hand` 一样要经过 AnTT 内核。借用检查器、derivation 和 proof generator 都不在 TCB，原因就在这里：它们只负责生成项，不负责判定项是否成立。

## 循环、递归与 measure

### 循环不变量

循环不变量写在 `proofs/Invariants.antt`。官方 `REFERENCE.md` 的 `count_above` 例子：

```antt
abbrev pub above : ℕ → List ℕ → ℕ
above _ [] = 0
above limit (x ∷ rest) = cond (ltb limit x) 1 0 + above limit rest
```

```rattle
#[total]
fn count_above(readings: &[u32], limit: u32) -> usize
    ensures { result ≡ specs.above limit readings.now }
{
    let mut count = 0;
    for &x in readings {
        if x > limit {
            count += 1;
        }
    }
    count
}
```

对应的 `Invariants.antt`：

```antt
from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Rattle.spikes.crate.given use count_above-given
from Rattle.spikes.specs use above
from Prim.Native.Nat use ℕ, ◌+◌, ◌-◌, ◌≤◌
from native.List use length, take
from std.Path use ◌≡◌

abbrev pub count_above {𝓁} : count_above-given {𝓁, _}
count_above = record {
  loop-x = λ now. (now.count + above now.limit now.x-iterator ≡ above now.limit now.readings.now) × (now.count + length now.x-iterator ≤ length now.readings.now);
}
```

读这个 record：

- 循环按变量命名，这里是 `loop-x`。
- `x-iterator` 是列表剩余部分；`now` 是当前迭代状态。
- 不变量第一部分说“当前计数 + 剩余元素中大于 limit 的个数 = 全部元素中大于 limit 的个数”，这正是 `ensures` 需要的。
- 第二部分说“计数 + 剩余长度 ≤ 总长度”，保证 `count` 不会溢出。

这个 `for` 循环不需要显式 measure：`for` 的终止由剩余元素数量给出，默认 tactic 可以处理 `loop-x-smaller`。如果循环可能无限，或者 `#[total]` 要求终止，就要给 measure，例如：

```antt
loop-index-measure = λ now. length now.bytes - now.index
```

measure 必须是自然数，并且在每轮迭代严格下降。对递归函数，`Invariants.antt` 可以给 `abbrev pub f-size`；对泛型递归类型，可能还要给 `X-size-settled`，由 `by_induction` 按构造子分情况。`total_if ends ...` 则把终止条件变成调用者要证明的 `ends`，适合“只有在某个外部条件成立时才终止”的函数。

### 一个失败边界

循环不变量写错时，构建不会因为“看起来像不变量”而通过。常见的失败有三类：

1. **不变量不归纳**：初始状态成立，但每轮迭代后不保持。编译器会要求你证明 `loop-x-preserved`，失败时打印当前状态和下一状态。
2. **measure 不下降**：`loop-x-smaller` 的目标是 `measure(next) < measure(now)`，如果循环里某个分支让 measure 不变或增加，就会拒绝。
3. **不变量不够强**：最终状态无法推出 `ensures`。这时 `returns` goal 会留下，编译器打印缺失的事实；需要把“剩余元素的性质”或“累计值的关系”补进不变量。

这三类失败都不是 tactic 的问题，而是证明工程的问题：不变量必须同时满足“初始成立”“迭代保持”“退出时足够强”三个条件。

## 手写分离逻辑证明

### 什么时候必须手写

大多数安全代码仅需填写 `needs`，但以下情况需要 `by_hand`：

- 使用裸指针、`addr`、`with_addr`、`load`、`store` 等操作；
- 自定义所有权类型，需要自己说明它拥有哪些内存；
- 使用 starred clauses，例如 `requires*` / `ensures*`；
- proof generator 不支持的模式，或者生成的证明被 AnTT 拒绝；
- 某些部分借用的 `drop`、`match`、pinning 情况；
- 需要替换编译器生成的整函数证明，而函数里又没有 `prove!`。

官方 `BY_HAND.md` 的入口例子通过一个指针写字节，再从另一个指针读回来：

```rattle
fn main() -> u8
    ensures { result ≡ 7 }
{
    let mut byte: u8 = 0;
    let start = &raw mut byte;
    unsafe {
        let address = addr(start);
        store(with_addr(start, address), 7);
        load(start)
    }
}
```

这里没有安全借用规则可依赖，证明必须跟踪“我拥有哪个地址、多少字节、当前值是什么”。

### 断言语言

分离逻辑断言描述“当前拥有什么”：

| 断言 | 拥有的资源 |
|---|---|
| `room c p` | 地址 `p` 上一个 MIR 类型 `c` 的位置，里面可以还没有值 |
| `points c q p v` | 该位置的一份 share `q`，当前值为 `v`；任意 share 可读，只有 `whole` 可写 |
| `raw_bytes p n` | 地址 `p` 开始的 `n` 个原始字节 |
| `own T m v` | 源类型 `T` 的值 `v` 所拥有的全部资源；clause 通过模型 `m` 读取它 |
| `place T m p` | 地址 `p` 上一个这样的值，连同它拥有的资源 |
| `shared T κ m p` | 一个 `&'κ T` 指向 `p` 时拥有的资源，可以复制 |
| `alive τ` | 一个 token，阻止生命周期 `τ.lifetime` 结束 |
| `observed λ π. P` | 关于 `&mut` 最近值的观察事实；普通 clause 就是一种 |

`P ∗ Q` 表示同时拥有 `P` 和 `Q`，`P ⊢ Q` 表示可以把 `P` 换成 `Q`，允许丢掉一部分。`itself` 证明 `P ⊢ P`，`a ⨾ b` 串接两个 entailment，`mono a b` 把 entailment 应用到 `∗` 的两边。

formula 是断言的“数据版本”，可以存进契约或不变量；`mean` 把 formula 变成断言，把 `⋆` 变成 `∗`。带星号的 clause 就是用 formula 写的，例如：

```rattle
requires* { specs.bytes_at target (specs.size_of T-name) }
```

### 目标与脚本

`goals.f` 说：`f` 的 MIR `src.f` 在任何满足其依赖的程序里都满足契约。如果在 `proofs/Lib.antt` 导出 `f-by_hand : goals.f`，它就替换编译器生成的证明，除非函数里有 `prove!`。

官方 `main-by_hand` 的骨架：

```antt
mod _ ⦃R : Resources⦄ ⦃S : Setting⦄ where
  pub main-by_hand : goals.main
  main-by_hand G B x uses _ _ =
      implementing src.main [] (goal_contract main-contract none B x)
        (known_by G B.callees goals.main-uses uses) refl refl
        λ _ _ _ _ _. do
          _ ← reserving "byte" "storage" refl
          is_place ← learn [ "byte" ] (room_place _ _)
          storing "byte" refl itself
          addressing refl is_place
          past_copies refl
          assigning refl
          past_copies refl
          assigning refl
          storing "byte" refl (points_room _ _ _)
          past_copies refl
          loading _ _ "byte" refl itself
          releasing "byte" "storage" refl (mono (points_room _ _ _) itself)
          returning refl
          leaving [] refl (Written.plain_result G (Ty.int u8) _ (Value.int u8 (pos 7)) λ _. refl)
```

这段脚本的读法：

- `G` 是每个证明都拿到的全局环境；`B` 是调用者想要的结果，例如是否需要终止；`x` 是泛型参数。
- `uses` 说明程序拥有 `goals.f-uses` 列出的类型、被调函数和事实。
- `implementing` 进入函数体，`[]` 是泛型参数的 MIR 类型；`λ` 绑定调用者选择的参数、调用生命周期 token、线程和相应事实。
- `implementing_listed` 用于被 `specs/Allows.antt` 限制的函数，例如全局分配器；`implementing_plain` 用于只限制 panic 的函数。
- `reserving` 为 `"byte"` 申请位置，`storing` 写入值，`addressing` 处理地址，`loading` 读取，`releasing` 归还资源，`returning` / `leaving` 结束调用。
- 每一步证明下一条 MIR 语句；`refl` 让 AnTT 从已知的局部变量计算操作数。脚本里的 `"byte"` 等名字是断言名字，不是 Rattle 变量名。

循环手写证明还要在 `Invariants.antt` 里定义 `Invariant` record，用 MIR 局部变量编号描述哪些局部变量会变化。比如扫描循环的 `size` 字段必须严格下降，除非使用 `looping_freely`。原子操作则用 `AtomicInvariant`、`keeping_each` 和 `Access` 记录来说明不变量和访问权限。

`BY_HAND.md` 末尾提醒：手写证明用到的 lemma 分散在 `RattleContracts.Steps`、`Rattle.core.specs.Lemmas.Steps`、`Written` 等模块，没有一个模块导出全部步骤；写自己的库时，常常要复制私有 lemma 或把它们放到自己的 proof 模块里。

### 失败边界

手写证明最常见的错误不是 tactic 不够强，而是资源账本对不上：

- 忘记 `reserving` 就 `storing`，当前断言里没有这个位置；
- `storing` 后没有更新断言，后面的 `loading` 读到旧值；
- 释放时给出的 entailment 不能从当前资源推出；
- 循环里没有证明 measure 下降，或 `Invariant` 的字段和 MIR 局部变量编号不一致。

这些错误会在对应步骤打印“当前拥有的断言”和“需要的断言”。读这类错误时，先检查资源账本，再看 lemma 的参数，通常比反复换 tactic 更有效。

## 公理与信任边界

Rattle 默认不允许任何 axiom。需要经典数学时，可以在 crate 的 Bazel 规则里显式列出：

```
rattle_library(name = "shapes", axioms = ["Prim.Axiom.lem", "Prim.Axiom.ac"])
```

规则是：

- `Prim.Axiom.lem` 是排中律，只用于命题；`Prim.Axiom.ac` 是选择公理，只用于集合。
- 依赖这个 crate 的每个 crate 都必须列出同样的 axioms，测试规则也一样。
- 验证程序时会打印每个 axiom 的名字和类型，并写入 `NAME.verdict.axioms`；测试写入 `NAME_harness.verdict.axioms`。
- crate 不能自己声明 axiom，但可以引用 AnTT 库里的 axiom。
- 手工运行需要 `--checked-logic` 时，要显式传入相应选项。

axiom 的影响是全局的：一个假 axiom 可以让任何契约通过。因此 `verdict.axioms` 应该和程序一起审查，而不是只看“构建成功”。`THREAT_MODEL.md` 还指出，如果 axiom 的定义依赖隐式参数、instance 或 `unfold`，它的打印类型可能不足以说明实际含义；写 axiom 相关定义时应把依赖写清楚，并固定库的顺序。

## 对比：五种证明路径怎么选

| 路径 | 典型场景 | 作者写什么 | 谁检查 | 风险 |
|---|---|---|---|---|
| 默认 tactic | 简单算术、等式、分支 | `default_tactic` | AnTT 内核 | tactic 可能失败，但不跳过 goal |
| 显式 goal 证明 | 需要 `elim`、`rw`、引理 | 填 `needs` record 字段 | AnTT 内核 | 需要理解 `known` 上下文 |
| `prove!` + 局部引理 | 多个 goal 共享中间事实 | 函数体里的 ghost 断言 | AnTT 内核 | 断言本身也要证明 |
| 循环不变量 / measure | 循环、递归、终止 | `Invariants.antt` | AnTT 内核 | 不变量不归纳或不够强 |
| `by_hand` 分离逻辑 | 裸指针、星号子句、自定义所有权 | `implementing` 脚本 | AnTT 内核 | 资源账本复杂，维护成本高 |
| axiom | 需要经典逻辑 | Bazel 规则 + 审查 verdict | 信任假设 | 假 axiom 会破坏全部保证 |

选择顺序可以记成：

1. 先让编译器生成 goal，看默认 tactic 能否关闭；
2. 需要分解时写显式 record 字段，必要时用 `prove!` 提取共享事实；
3. 循环和递归补 `Invariants.antt`；
4. 只有触及裸指针、星号子句或生成器不支持的边界，才进入 `by_hand`；
5. axiom 只作为最后手段，并且必须进入审计清单。

## 踩雷集锦

1. **错误直觉：构建通过就说明契约写对了。**
   **正确认识**：构建只证明“函数满足你写的契约”。如果 `ensures` 写得太弱、写错变量，或者 `requires` 假设了不该假设的东西，证明仍然可以通过。契约本身需要人工审查。

2. **错误直觉：`#[total]` 保证程序一定成功返回。**
   **正确认识**：`total` 保证不 panic、在无饥饿且系统调用返回时终止，但不排除堆耗尽、栈溢出、线程创建失败和系统调用阻塞。后端定理甚至允许任意调用处栈溢出。

3. **错误直觉：默认 tactic 能证明所有 goal。**
   **正确认识**：默认 tactic 只处理它能识别的目标；循环不变量、归纳、分离逻辑和复杂算术需要作者提供结构。tactic 失败时会留下 goal，不会静默接受。

4. **错误直觉：`by_hand` 是“绕过编译器检查”。**
   **正确认识**：`by_hand` 只是替换编译器生成的证明项，仍然要构造 `goals.f` 的 AnTT 项并由内核检查。它绕过的是 proof generator，不是内核。

5. **错误直觉：`?` 留洞可以让库先发布。**
   **正确认识**：`?` 只在开发时配合 `--allow-holes` 使用；最终构建必须没有 hole。带洞的声明按签名接纳，不能当作已验证契约。

6. **错误直觉：axiom 只影响当前 crate。**
   **正确认识**：依赖它的每个 crate 都必须列出同样的 axiom；verdict 会记录名字和类型。一个假 axiom 会影响整条依赖链。

## 进阶：怎样读一份 Rattle 证明

读一个陌生 crate 的 `proofs/`，可以按下面的顺序：

1. **先读 `specs/`**：找出 `requires` / `ensures` 引用的数学定义，确认契约到底在说什么。
2. **再读函数签名**：看 `#[total]`、`#[never_panics]`、`#[unconfined]` 和 `#[partial]`，确定证明目标的范围。
3. **看 `Invariants.antt`**：循环不变量和 measure 是证明的骨架；如果这里写得弱，后面的 proof 会不断补洞。
4. **看 `needs` 的字段**：每个字段对应一个 goal，先找 `returns`、`loop-x-preserved`、`loop-x-smaller`、`-ends` 这些关键字段。
5. **看 `proofs/*.antt`**：区分默认 tactic、显式 `elim` / `rw`、`prove!` 和 `by_hand`。不要从第一行顺序读，先找与契约直接相关的 goal。
6. **看 verdict 和 axioms**：确认没有意外 axiom、foreign code 或 native extension。

一个实用的判断是：如果 proof 文件里出现大量重复的算术步骤，说明 `Invariants.antt` 或 `specs/` 缺少中间引理；如果出现大量 `by_hand` 步骤，说明代码触碰了裸指针或星号子句，应该先问“能不能把 unsafe 边界收窄到一个小的封装里”。

## 动手练习

1. **读契约**：打开 `/data/rattle/rattle/tests/programs/separate/a/src/lib.rt`，写出 `max` 的 `ensures` 在数学上是什么意思，并说明 `#[total]` 额外要求什么。
2. **找 goal**：打开对应 `proofs/Lib.antt`，指出 `needs.max-needs` 的每个字段，以及 `known.if-x-y.branch` 来自哪条语句。
3. **读不变量**：打开 `/data/rattle/rattle/tests/programs/vec/app/proofs/Invariants.antt`，说明每个不变量字段为什么在循环开始和每轮迭代后成立。
4. **区分证明路径**：在 `tests/programs/` 里找三个函数，分别只靠默认 tactic、需要 `Invariants.antt`、需要 `by_hand`，写下判断依据。
5. **审查 axiom**：找一个使用 `axioms = [...]` 的 `BUILD.bazel`，列出它依赖的每个 axiom，并说明如果其中一个为假，哪个保证会失效。

验收标准：你能不看笔记画出一张图，把“契约 → MIR → needs/given → proof 文件 → AnTT 内核 → 后端定理”连起来，并指出每一层由谁信任、哪些组件不在 TCB。

## 本章重点整理

- 契约是 AnTT 命题；`requires` / `ensures` / `#[total]` / `#[never_panics]` / `#[unconfined]` 各自表达不同保证。
- 每个函数生成 `needs.f-needs` record，每个字段是一个 goal；证明就是填这个 record。
- `given` 提供不变量、measure 和 ghost 参数；`known` 提供当前路径已知事实。
- 默认 tactic、显式 `elim` / `rw`、`prove!` 和 `by_hand` 是四种不同层次的证明工具。
- 循环不变量必须同时满足初始成立、迭代保持、退出足够强；total 循环和递归还要 measure。
- 裸指针、星号子句和部分借用模式需要分离逻辑手写证明；手写证明仍然由 AnTT 内核检查。
- axiom 默认关闭；启用后进入 verdict，必须作为信任假设审查。

## 自我检核

- [ ] 我能解释 `requires`、`ensures`、`#[total]`、`#[never_panics]`、`#[unconfined]` 的区别。
- [ ] 我能读出 `needs.f-needs` 的一个字段对应什么 goal，并解释 `known` 在其中的作用。
- [ ] 我能说出 `given`、`needs`、`Invariants.antt` 和 `proofs/*.antt` 的分工。
- [ ] 我能写出一个循环不变量，并检查初始、保持、退出三个条件。
- [ ] 我能说出至少四种必须使用 `by_hand` 的情况，以及分离逻辑断言的基本含义。
- [ ] 我能解释为什么借用检查器和 proof generator 不在 TCB，而 `by_hand` 仍然要经过内核。
- [ ] 我能说明 axiom 如何进入 verdict，以及为什么它会影响整条依赖链。

## 延伸阅读

- **[A guide to Rattle — Contracts and Proofs](https://github.com/anthropics/rattle/blob/main/rattle/docs/GUIDE.md)** — 最完整的入门叙事。先读 “Contracts”“Invariants and models”“Proofs”“Axioms”，把 `max`、`count_above` 和 `prove!` 三个例子读通。
- **[Rattle reference — Proofs](https://github.com/anthropics/rattle/blob/main/rattle/docs/REFERENCE.md#proofs)** — 查 `needs`、`Invariants.antt`、循环 measure、递归 size 和 axiom 规则的权威位置。遇到 goal 命名或字段含义不清时按节查。
- **[A proof by hand](https://github.com/anthropics/rattle/blob/main/rattle/docs/BY_HAND.md)** — 分离逻辑断言的完整表、`implementing` 脚本、借用/返回 loan、原子不变量和 lemma 位置。读它之前先读本章的断言表。
- **[Proof terms README](https://github.com/anthropics/rattle/blob/main/rattle/compiler/proving/proof-terms/README.md)** — 说明 `given` / `needs` / `lemma` / `by_hand` 的生成方式、支持范围和哪些情况会报 compiler bug。
- **[Derivations README](https://github.com/anthropics/rattle/blob/main/rattle/compiler/proving/derivation/README.md)** — 解释借用检查器状态如何变成 typing rules、goal 如何命名，以及哪些安全代码仍需手写证明。

下一章：[Ch 30 — 验证编译、x86 模型与 bootstrap](./30-verified-compilation-bootstrap.md)
