# Ch 28 — Rattle 全景：Rust 风格的系统语言与契约

> **目标**：建立 Rattle 的整体地图：它和 Rust 的关系、契约如何写成 AnTT 命题、证明为什么针对 MIR、后端定理怎样把结论带到可执行文件，以及自举与威胁模型的边界。

> **环境**：Rattle 源码位于 `/data/rattle/rattle`，commit 与本课 AnTT 基线一致。本机没有构建 Rattle 全量 bootstrap；本章代码片段来自官方 README、GUIDE、REFERENCE 与示例源码，均标注“未实测，文档/源码阅读”，命令与数字以文档为准。

## 为什么需要这一章

前面 27 章都在 AnTT 内部：语言、路径、立方类型、tactic、内核、缓存、native extension。Part 5 把这些能力放回它们的工程目标：**验证一个系统语言写出的程序，并把证明一直带到可执行文件。**

Rattle 的定位可以一句话概括：

> 一个 Rust 风格的系统语言，类型系统能证明的交给类型检查；类型系统证明不了的交给 AnTT 契约与证明；MIR 到 x86-64 的那一段由经过证明的后端定理负责。

它有三个不同于“给 Rust 加个验证插件”的地方：

1. **契约和证明用 AnTT 写**，不是另一种内嵌逻辑；
2. **证明对象是 MIR**，不是源码文本；前端不验证，但后端定理对 MIR 生效；
3. **编译器自己用 Rattle 写并自举**，AnTT 在 bootstrap 中承担检查器和运行器的角色。

对编译器工程师，Rattle 是一个完整案例：语言前端、MIR、借用检查、证明义务、AnTT 证明、后端定理、x86 模型、bootstrap，全都能在仓库里找到对应文件。

## 先建立直觉

先看一条从 Rattle 源码到可执行文件的流水线：

```
Rattle 源码 (.rt)
   │  lex / parse / resolve / typeck / borrowck
   ▼
MIR（中间表示）
   │  proof obligations：安全性 + 契约
   ▼
AnTT 证明义务
   │  tactic / 手写证明 / 自动证明
   ▼
AnTT 检查通过（verdict）
   │
   ├── 后端：MIR → x86-64（带证明）
   │        └── 定理 IsCompiledFrom
   ▼
可执行文件
```

再把它和 Rust 对比：

```
Rust:  源码 ──rustc──▶ MIR ──LLVM──▶ 可执行文件
Rattle: 源码 ──前端──▶ MIR ──证明 + 后端──▶ 可执行文件
                         │
                         └── AnTT 检查安全性、契约、后端定理
```

Rattle 仍然保留 Rust 的熟悉感：

- 单一所有权、`&` 共享借用、`&mut` 独占借用；
- struct、enum、模式匹配、泛型、trait、闭包、`async`；
- `unsafe` 不是“跳过验证”，而是“把这里的证明交给程序逻辑”。

关键区别是：**Rust 用类型系统 + 运行时检查保证一部分安全，Rattle 把剩下的安全与正确性变成 AnTT 证明义务。**

## 一个最小的 Rattle 契约

官方 GUIDE 的 `max` 例子：

```rattle
#[total]
pub fn max(x: u8, y: u8) -> u8
    ensures { result ≡ specs.larger x y }
{
    if x < y { y } else { x }
}
```

这段代码里有四层信息：

1. `#[total]`：函数不 panic，并且结束；
2. `ensures { result ≡ specs.larger x y }`：如果返回，返回值等于 `specs.larger x y`；
3. `specs`：当前 crate 的 `specs/` 目录中的 AnTT 库；
4. `{ if x < y { y } else { x } }`：Rattle 函数体。

`specs.larger` 定义在 `specs/Lib.antt`：

```antt
from Prim.Native.Nat use ℕ
from native.Bool use ltb
from std.Bool use cond

abbrev pub larger : ℕ → ℕ → ℕ
larger x y = cond (ltb x y) y x
```

注意契约里写的是 `specs.larger x y`，不是 Rust 函数调用。契约是 AnTT 命题，不会在运行时执行。`u8` 在契约里被看作自然数，`Vec` 被看作列表；这是“数学值”与“机器值”的分离。

契约子句的作用域包括：

- 函数参数，按参数名可见；
- `ensures` 里的 `result`；
- crate 的 `specs`；
- 编译器生成的 `types`，如 `types.LIMIT`；
- 一个通用 prelude，如 `⊤`、`⊥`、列表、逻辑连接词；
- 通过 `ghost { from .. use .. };` 导入的额外名字。

契约里常用的记号：

| 记号 | 含义 |
|---|---|
| `≡` | 相等 |
| `×` | 且 |
| `⊎` | 或 |
| `→` | 蕴含 |
| `ℕ` | 自然数 |
| `ℤ` | 整数，有自己的 `+ℤ`、`<ℤ` 等运算 |

## 证明义务从哪里来

Rattle 把每个函数拆成一组证明义务。官方 GUIDE 的 `max` 生成一个 record 类型 `needs.max-needs`，每个字段对应一个 goal；证明就是给这个 record 填值：

```antt
from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

use Rattle.a.crate.needs as needs
from std.Logic use inl, inr

pub max {𝓁} : needs.max-needs {𝓁}
max = record { returns = λ known. elim known.if-x-y.branch [ inl way ↦ grind_qf | inr way ↦ grind_qf ] }
```

这段代码来自 `tests/programs/separate/a/proofs/Lib.antt`。它展示了几个重要概念：

- `needs.max-needs`：编译器生成的证明义务 record；
- `known`：调用点已知的事实，例如 `if` 走了哪个分支；
- `elim known.if-x-y.branch [ ... ]`：按分支拆分目标；
- `grind_qf`：一个 tactic，用来搜索等式与算术证明；
- `{𝓁}`：宇宙层级参数，证明文件通常原样传递。

如果没有手写证明，可以在 `proofs/Lib.antt` 设置默认 tactic：

```antt
pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic
```

默认 tactic 会尝试每个没有手写证明的 goal。它不保证成功，但能减少样板。

### `prove!`：给多个 goal 复用一个事实

如果多个 goal 需要同一个事实，可以在函数体里写：

```rattle
let (left, right) = (a / 2, b / 2);
prove! { left + right < 256 };
left + right
```

`prove!` 会生成一个名为 `prove` 的 goal，后续 goal 可以通过 `known.prove` 使用它。它不参与运行，也不是函数契约的一部分。

### 循环不变量与终止度量

循环的证明放在 `proofs/Invariants.antt`。官方 REFERENCE 的 `count_above` 例子：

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

不变量：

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

这里不变量说了两件事：

1. 已计数的部分加上剩余部分，等于原来的总数；
2. `count` 加剩余长度不超过总长度，因此不会溢出。

需要终止的循环还要写 measure，例如 `loop-index-measure = λ now. length now.bytes - now.index`。

## 类型系统与证明的分工

Rattle 并不把所有安全都推给 AnTT。它先用类型系统、借用检查和所有权规则处理大部分结构性问题，再把无法由类型系统表达的性质变成证明义务。

| 性质 | 由谁负责 | 说明 |
|---|---|---|
| 所有权、借用、生命周期 | 借用检查 | 类似 Rust；路径敏感 |
| 越界、溢出、除零 | 证明义务 | 每个运算符生成 goal |
| 数组切片边界 | 证明义务 | `&a[i..j]` 要证明范围合法 |
| 整数转换 | 证明义务 | `n as u8` 要证明范围 |
| 浮点 NaN | 证明义务 | `f32`/`f64` 算术要证明非 NaN |
| 线性类型消费 | 类型系统 | 默认线性，必须恰好消费一次 |
| 函数功能正确性 | 契约 + 证明 | `requires`/`ensures` |
| 并发死锁 | 证明 | `Mutex<T, Leveled>` + 锁层级 |
| 内存安全（含 unsafe） | 程序逻辑 + 证明 | `unsafe` 块也要证明 |

### 线性类型

Rattle 默认类型是**线性**的：一个值必须被消费恰好一次，不能直接离开作用域。要实现 Rust 那样的“离开作用域自动 drop”，需要 `Drop`：

```rattle
#[derive(Drop)]
struct Pause {
    is_over: bool,
}
```

`Copy` 类型可以自由复制，没有析构函数。泛型参数默认也是线性的；如果泛型代码要丢弃 `T`，需要 `T: Drop` 约束。

线性类型不防止泄漏：安全代码仍然可以把值放进 static 或 `Rc` 环里。

### panic 与终止

Rattle 没有 unwinding。panic 会以 `SIGILL` 终止进程，不运行析构函数；栈溢出会以 `SIGTRAP` 静默终止。

`#[never_panics]` 表示不 panic；`#[total]` 表示不 panic 并且结束。注意 `total` 假设没有线程饥饿，并且系统调用可能永远阻塞，所以 total 代码通常不做 IO，除非 foreign function 的 axiom 说明它会返回。

### 泛型与单态化

Rattle 可以像 Swift 一样只编译一份泛型代码，在运行时传入类型大小与方法表；也可以像 Rust 一样单态化。无论哪种，函数只对满足 bounds 的所有类型验证一次。

代价是：泛型代码在运行时可能因为类型太大、递归包含自己或嵌套过深而 abort。默认深度限制是 128，可以用 `--//bazel:max_type_depth` 调整。

### 线程、async 与 SIMD

- `Mutex<T>` 不需要证明，但可能死锁；`Mutex<T, Leveled>` 通过锁层级证明无死锁，但要求 `main` 是 `#[total]`。
- `JoinHandle` drop 会 detach 线程；`Relaxed` atomic 在 Rattle 中表现得像 acquire/release。
- pinning 是语言的一部分：future 通过 `&pin mut` poll，标记为 `pin` 的字段在 pinned 值中也保持 pinned。
- `async` block 可以有和 `async fn` 一样的契约；async closure 目前不能写契约，也不能借出捕获。
- `Simd<T, N>` 的整数 lane 回绕、浮点 lane 可以 NaN、整数除零会 panic；契约把向量看作 lane 的列表。

## Rust 方言：先拿安全，再谈功能正确

Rattle 支持一个 Rust 方言，通过 `#![dialect(Rust)]` 或 `.rs` 文件启用。在这个方言里：

- 溢出和越界会 panic；
- 浮点可以是 NaN；
- 所有自定义类型都可以 drop。

因此它可以先证明内存安全，而不要求你写任何契约：

```rattle
fn normalize(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphabetic())
        .collect::<String>()
        .to_lowercase()
}
```

这个函数只证明“安全”，不证明“结果正确”：它仍可能 panic、永远运行或输出错误答案。两种方言可以互相调用；`tests/dialect/README.md` 描述差异。

## 已验证构建保证什么

官方 `docs/THREAT_MODEL.md` 给出的保证，前提是 trusted base 正确：

1. 对任意输入、任意线程调度，没有未定义行为；
2. 满足 `main` 的契约，包括契约要求的“不 panic”；
3. 如果 `main` 是 total、没有线程饥饿、Linux 回应运行时调用，则终止。

它**不保证**：

- 时间、内存用量或侧信道；
- IO 契约描述的是系统调用，不是磁盘最终内容；
- 程序不会因为资源耗尽而 abort；
- 栈溢出不会发生：后端定理允许任意调用处栈溢出。

文档特别提醒：一个立即栈溢出的程序满足任何契约。因此“证明通过”不等于“程序能取得进展”；你仍然需要运行可执行文件。

## 信任边界

`docs/THREAT_MODEL.md` 列出 trusted base：

- **AnTT**：内核、elaborator、缓存、接口；
- **前端**：源码到 MIR 的 lowering、契约读取；前端 bug 会让你验证错误的程序或错误的陈述；
- **定义**：MIR 语义、程序逻辑定义、定理陈述、标准库契约；
- **机器模型**：x86 与 Linux 模型，Lean 版本经过测试，但没有证明与真实系统一致；
- **driver**：调用 AnTT、处理答案、写出可执行文件的代码；
- **`rattle` 可执行文件**：后端源码经过验证，但你运行的二进制没有验证，因为它链接了 AnTT 与 musl；
- **构建**：Bazel、构建规则、缓存与 SHA-256。

**借用检查器和证明生成器不在 trusted base 中**，因为它们的输出由 AnTT 检查。

## 已知边界与漏洞

官方 threat model 列出几类重要边界：

1. **过期的 AnTT 缓存**：允许的 axiom 变化后，旧缓存可能仍然有效，导致接受错误陈述。修改或移动库后，删除旧文件与所有 checked 文件，重建每一步。
2. **自定义 axiom**：如果 axiom 的一部分由 tactic、instance、implicit 或 `unfold` 推断，它的含义可能依赖库的构建顺序，打印出的类型也可能不显示这一点。
3. **构建时编辑文件**：保存文件时正在验证，结果可能描述旧文本。删除输出与缓存，重新构建。
4. **误导性的契约**：契约可能比看起来弱。例如 `Some LIMIT` 在模式中绑定新变量，匹配任意 `Some`。
5. **未链接的库**：库可以有未证明模块，某些检查只在整程序上运行；只有从已验证程序依赖其契约时才安全。
6. **foreign code**：每个 foreign function 的契约变成 axiom；一个错误 axiom 会让所有保证失效。
7. **前端已知 bug**：前端可能静默误编译，证明描述的是它生成的 MIR，不是你读到的源码。

这些不是“Rattle 没用”，而是使用验证系统时必须知道的责任边界。

## 一个最小 crate 的布局

Rattle crate 的结构：

```
my_crate/
├── src/
│   ├── lib.rt          # 代码与契约
│   └── main.rt         # 或可执行入口
├── specs/
│   └── Lib.antt        # 契约使用的 AnTT 定义
├── proofs/
│   ├── Lib.antt        # 手写证明
│   └── Invariants.antt # 循环不变量与 measure
├── lemmas/             # 给其他 crate 用的证明
└── BUILD.bazel         # rattle_library / rattle_binary
```

一个最小 Bazel 规则：

```python
load("@rattle//bazel:rules.bzl", "rattle_binary")

rattle_binary(
    name = "program",
    deps = ["@rattle//library/std"],
)
```

要理解一个 crate 承诺了什么，需要读：

- 它的契约；
- `specs/`；
- 契约 import 的定义；
- `BUILD.bazel`。

`proofs/` 由 AnTT 检查，通常不需要逐行阅读。

## 迭代方式

构建一个 crate 会重新验证整个 crate，因此文档给出几种快速迭代方式：

- `bazel run //PACKAGE:NAME.dev`：只重检查变化部分；`-- --only PREFIX` 缩小到某些函数；
- `proved = False`：跳过该 crate 与其依赖的证明；已验证 crate 不能依赖它；
- `rattle build --unproved`：不经过 Bazel 的未证明构建，支持 `--incremental` 与 `--watch`。

未证明构建不提供任何保证，即使安全代码也可能破坏内存。

## 踩雷集锦

1. **错误直觉：Rattle 的契约只是文档注释，运行时检查。**
   **正确认识**：契约是 AnTT 命题，编译时变成证明义务；不满足契约的程序无法通过已验证构建。运行时不检查契约。

2. **错误直觉：Rattle 证明的是源码，所以前端 bug 不影响结论。**
   **正确认识**：证明对象是 MIR。前端把源码 lowering 到 MIR；如果前端生成了错误 MIR，证明的是错误程序。前端不在 trusted base 中。

3. **错误直觉：`#[total]` 保证程序一定返回。**
   **正确认识**：`total` 假设没有线程饥饿、系统调用会返回；IO 调用可能永远阻塞。一个 total 函数通常不做 IO，除非 foreign axiom 说明调用会返回。

4. **错误直觉：Rattle 证明没有 UB，所以程序不会崩溃。**
   **正确认识**：资源耗尽、栈溢出、类型过大都可能 abort；后端定理甚至允许任意调用处栈溢出。需要运行程序确认它取得进展。

5. **错误直觉：`unsafe` 块绕过证明。**
   **正确认识**：`unsafe` 只是告诉编译器“这里的证明由程序逻辑负责”，安全仍要被证明。

6. **错误直觉：Rattle 的 axiom 列表只影响当前 crate。**
   **正确认识**：依赖它的每个 crate 都必须列出同样的 axioms；verdict 会打印 axiom 名字与类型。

## 进阶：为什么证明 MIR 而不是源码

证明源码需要形式化整个 Rattle 表面语言：语法、类型推导、trait 解析、宏、借用规则、降级规则。这个语义还没有完成。Rattle 的选择是：

- 前端尽力保证正确，但不形式化；
- 证明义务针对 MIR；
- 后端定理把 MIR 的行为带到可执行文件；
- 用独立编译器对比、fuzz、AI agent 审计来测试前端。

这带来两个后果：

1. **前端 bug 会让证明“对错程序”**：这是 threat model 明确列出的边界；
2. **MIR 成为稳定的证明接口**：前端可以演进，只要 MIR 语义与后端定理不变，证明与后端仍然成立。

这个取舍与编译器工程里的“把验证放在 IR 上”一致：IR 更小、更稳定，也更适合写语义和定理。

## 动手练习

1. **读一个契约**：打开 `/data/rattle/rattle/tests/programs/separate/a/src/lib.rt` 或 GUIDE 的 `max` 例子，写出每个 `requires`/`ensures` 在数学上是什么意思。
2. **找 proof obligation**：打开对应 `proofs/Lib.antt`，找出 `needs.max-needs` 的 record 字段与 `known.if-x-y.branch` 的来源。
3. **读循环不变量**：打开 `tests/programs/vec/app/proofs/Invariants.antt`，说明每个不变量字段为什么成立。
4. **画信任边界**：用 threat model 的列表画一张图，把 AnTT、前端、MIR 语义、机器模型、driver、`rattle` 二进制、Bazel 放进去，标出哪些在 TCB。
5. **读 Rust 方言示例**：打开 `tests/first_programs/word_frequency/src/main.rt`，说明它证明了什么、没有证明什么。

验收标准：你能不看笔记画出“源码 → MIR → 证明义务 → AnTT → 后端定理 → 可执行文件”的流水线，并说出每一层由谁信任、可能出什么错。

## 本章重点整理

- Rattle 是 Rust 风格的系统语言：所有权、借用、struct/enum、泛型、trait、闭包、async；契约与证明用 AnTT。
- 契约是 AnTT 命题，编译时变成 proof obligations；`specs` 是 crate 自己的 AnTT 库。
- 证明对象是 MIR；前端不在 trusted base 中，后端定理把 MIR 结论带到可执行文件。
- `#[total]`、`#[never_panics]`、`#[unconfined]` 控制终止、panic 与 IO 保证。
- 已验证构建保证无 UB、满足 `main` 契约、在 total 条件下终止；不保证资源不耗尽或栈不溢出。
- 已知边界包括过期缓存、自定义 axiom、构建时编辑、误导性契约、foreign code、前端 bug。

## 自我检核

- [ ] 我能画出 Rattle 从源码到可执行文件的完整流水线，并标出 AnTT 的位置。
- [ ] 我能解释 `requires`、`ensures`、`#[total]`、`#[never_panics]`、`#[unconfined]` 的区别。
- [ ] 我能说出 `specs`、`types`、prelude 与 `ghost` import 在契约中的作用。
- [ ] 我能解释为什么证明 MIR 而不是源码，以及前端 bug 的后果。
- [ ] 我能列出至少五个 trusted base 组件，并区分借用检查器与证明生成器为何不在其中。
- [ ] 我能说出已验证构建保证什么、不保证什么，以及为什么栈溢出是边界。

## 延伸阅读

- **[A guide to Rattle](https://github.com/anthropics/rattle/blob/main/rattle/docs/GUIDE.md)** — 最好的入门材料。先读 “Contracts”“Proofs”“The language”“What is missing”，把 `max` 与 `count_above` 两个例子读通。
- **[Rattle reference](https://github.com/anthropics/rattle/blob/main/rattle/docs/REFERENCE.md)** — 契约、循环、axioms、线性类型、线程、SIMD 的详细规则。遇到语法或边界问题时按节查。
- **[Threat model](https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL.md)** — 本章信任边界的主参考。重点读 “What a verified build guarantees”“What is trusted”“Known holes”“With foreign code”。
- **[Rattle README](https://github.com/anthropics/rattle/blob/main/rattle/README.md)** — 构建、bootstrap、布局与示例入口。先读 “How it works”“Bootstrapping”“Limitations”。

下一章：[Ch 29 — 契约、证明义务与手写证明](./29-rattle-contracts-proofs.md)
