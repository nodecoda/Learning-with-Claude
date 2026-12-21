# Ch 8 — 模块、导入与 section

> **目标**：把 AnTT 的项目拆成可维护的模块树，掌握 `use`、`from`、`mod`、`pub`、`mod _` section、挂载库与项目文件的关系，并能从 `antt check` 的错误信息定位模块边界问题。
>
> **环境**：本章以 `antt 0.0.0`（build `src-84206f36…`，源码 `/data/rattle/antt` commit `3237c1496`）在 Linux x86_64 上操作。示例项目位于 `/tmp/antt-agent-b` 及 `/tmp/antt-exp-*` 的独立实验目录，`antt-project.json` 把 `std` 挂载到 `/data/rattle/antt/lib`。命令输出中的耗时会随机器变化，其余行是真实结果；部分错误输出为实测节选，保留错误行与摘要。

## 为什么需要这个

一个证明库会长到几百个文件。若所有名字都堆在一个全局命名空间里，会出现三类问题：名字冲突、依赖关系看不清、修改一个文件时不知道会连带检查谁。主流证明助手都为此设计了模块系统：Lean 用 `namespace` 与 `import`，Agda 用 `module` 与 `open`，Coq 用 `Module` 与 `Import`。它们的历史动机相同：把“名字属于哪里”和“谁能看见什么”变成语言规则，而不是靠文件名约定。

AnTT 的选择更接近“显式依赖图 + 小模块表”：

- **一个文件一个模块**。模块名由它在 `src/` 下的路径决定，例如 `src/Data.antt` 是 `agent_b.Data`，`src/Data/Vec.antt` 是 `agent_b.Data.Vec`。
- **模块树由 header 的 `mod` 行决定**。父模块写 `mod Data` 或 `pub mod Data`，子文件才成为模块；`src/` 下没有被任何 `mod` 链指到的文件会被拒绝。
- **导入是显式的**。`use M` 导入模块本身，`from M use x` 只导入列出的条目。没有隐式扫描目录，也没有 `self`、`super`、`crate`。
- **默认私有，`pub` 才导出**。签名、`data`、`record`、构造函数、字段、模块都可以带 `pub`。
- **section 用参数泛化一族声明**。`mod _ (params) where` 是文件内的参数块，不是模块；它让一组引理共享类型参数和实例参数。
- **库之间用 `mounts` 声明依赖**。没有 `antt.toml`，也没有无 manifest 的单文件模式；`antt-project.json` 是唯一入口。

这些规则不是为了“像 Rust”或“像 Lean”，而是为了让增量检查和并行检查有清晰的边界：每个模块的 verdict 可以独立缓存，依赖关系从 header 和 `use` 行直接读出来，不需要先运行 elaborator 才知道谁依赖谁。

## 先建立直觉

把项目想成两棵树，不要混在一起：

1. **模块树**：由每个文件 header 里的 `mod` 行构成。它决定“有哪些模块、谁是父模块、谁是子模块”。
2. **导入图**：由 `use` / `from` 行构成。它决定“这个文件在 elaborator 里能看见哪些名字、检查顺序是什么”。

两棵树可以不一致：父模块 `mod Data` 声明了子模块，但父模块不写 `from Data use x` 就看不见 `x`；模块树里没有直接父子关系的两个模块，也可以通过 `use` 建立导入边，只要没有环。

```text
项目目录                              模块树（由 header 的 mod 行决定）
agent_b/
  antt-project.json
  src/
    Lib.antt        agent_b           ── pub mod Data ──► agent_b.Data
      pub mod Data                    ── pub mod Util ──► agent_b.Util
      pub mod Util
    Data.antt       agent_b.Data
    Util.antt       agent_b.Util
```

再看“谁能看见谁”：

```text
写 use/from 的模块          能看见什么
agent_b.Data（自己）        自己模块的整张表，包括私有名字
agent_b.Util（兄弟）        agent_b 根模块的表 + agent_b.Data 的 pub 名字
另一个库                     agent_b 的 pub 名字 + mounts 声明的库
```

记住三个关键词：`mod` 管**树**，`use` / `from` 管**导入**，`pub` 管**导出**。section 则是文件内的参数化块，不进入模块树。

## 最小项目：一个库、三个模块

先建一个能跑的三模块项目。`antt-project.json` 只做三件事：给库起名 `agent_b`、把源码根指向 `src`、把标准库挂到 `std`。

```json
{"name":"agent_b","src":"src","mounts":{"std":"/data/rattle/antt/lib"}}
```

根模块 `src/Lib.antt` 声明两个公开子模块：

```antt
pub mod Data
pub mod Util
```

`src/Data.antt` 定义数据、一个不透明函数和一个证明。注意 `double` 是 `unfoldable pub`，这样 `Util` 才能在自己的 `unfolding` 行里展开它；第 9 章会解释这个标记的取舍。

```antt
from std.Nat use ℕ, zero, ◌+◌
from std.Path use ◌≡◌, refl

pub data Pair : Type 0 where
  mk : ℕ → ℕ → Pair

unfoldable pub double : ℕ → ℕ
double n = n + n

pub twice-zero : double zero ≡ zero
unfolding double
twice-zero = refl
```

`src/Util.antt` 展示 `use ... as`、`from ... use ... as` 和 section：

```antt
use agent_b.Data as D
from agent_b.Data use Pair as P, mk as mkP
from std.Nat use ℕ, zero, suc
from std.Path use ◌≡◌, refl

pub first : P → ℕ
first (mkP a b) = a

pub pair-zero : first (mkP zero (suc zero)) ≡ zero
unfolding first
pair-zero = refl

pub double-two : D.double (suc (suc zero)) ≡ suc (suc (suc (suc zero)))
unfolding D.double
double-two = refl

mod _ {A : Type 0} (f : A → A) where
  pub twice : A → A
  twice x = f (f x)

pub twice-suc : twice {A = ℕ} suc zero ≡ suc (suc zero)
unfolding twice
twice-suc = refl
```

运行整库检查：

```text
$ export PATH="/data/rattle/antt/target/release:$PATH"; source "$HOME/.cargo/env"
$ cd /tmp/antt-agent-b
$ antt check --no-cache src
src/Data.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
src/Util.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_b`: 3 module(s), 8 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 3 module(s), 8 declaration(s) admitted, 0 not, in 0.24 s
```

`--no-cache` 让这次运行不使用缓存，输出稳定，便于对照。平时去掉它，`antt` 会把每个模块的检查结果写进缓存；第 9 章会看到缓存行的差异。

三个细节值得停下来看：

- `use agent_b.Data as D` 之后，模块名是 `D`，不是 `Data`；所以写 `D.double`。原模块名 `Data` 在这个文件里不再绑定。
- `from agent_b.Data use Pair as P, mk as mkP` 只把两个条目带进来，并且改名；`Data.Pair` 不会因此进入作用域。
- `mod _ {A : Type 0} (f : A → A) where` 里的 `twice` 在块外写作 `twice {A = ℕ} suc zero`；块内兄弟调用自动应用参数，下面 section 一节会看到 `four`。

## 导入的两种形式：use 与 from

AnTT 的导入只有两种主形式，外加 `as` 改名和 `*` glob：

| 写法 | 作用 | 例子 |
|---|---|---|
| `use M` | 导入模块本身，通过 `M.x` 访问 | `use agent_b.Data` 后写 `Data.Pair` |
| `use M as X` | 导入模块并改名，`M` 不再绑定 | `use agent_b.Data as D` 后写 `D.Pair` |
| `from M use a, b as c` | 只导入列出的条目 | `from agent_b.Data use Pair, mk as mkP` |
| `from M use *` | 只对本文件自己的模块之下的模块开放 | 在 `Lib.antt` 里写 `pub from Data use *` |
| `pub from M use ...` | 再导出，供其他模块从当前模块导入 | `pub from Data use x` 后，别的文件写 `from agent_b use x` |

`from M use N` 不会导入模块 `N`。这是常见的语法坑，错误信息会直接说明：

```antt
-- src/Util.antt（错误写法）
from agent_b use Data
```

```text
$ antt check --no-cache src
src/Util.antt:1:18: Scope: `agent_b.Data` is a module, and a name in a list is an item: a module is brought by a line of its own. Write `use agent_b.Data`; or, for an item of that name in the module, `from agent_b.Data use Data`
antt-project.json: 1 library checked together: 3 module(s), 1 with errors (1 stopped before the end, so the counts may fall short), 1 declaration(s) admitted, 0 not, in 0.35 s
```

`as` 是替换而不是别名。下面把 `D.x` 改回 `Data.x`，模块名已经不在作用域里：

```antt
-- src/Util.antt（错误写法）
use agent_b.Data as D
from std.Nat use ℕ

pub y : ℕ
y = Data.x
```

```text
$ antt check --no-cache src
src/Util.antt:5:5: Scope: `Data.x`: no module, record or data type `Data` is in scope; a `use` line of this file names the module `agent_b.Data`, which is brought in as `D`: write `D.x` (in `y`)
antt-project.json: 1 library checked together: 3 module(s), 1 with errors, 1 declaration(s) admitted, 1 not, in 0.35 s
```

glob 也有严格范围。`from M use *` 只允许“本文件自己的模块之下的模块”，也就是子模块，不允许兄弟模块或外部库。在 `Util.antt` 写 `from agent_b.Data use *` 会得到：

```text
src/Util.antt:1:6: Scope: the glob of `agent_b.Data` is refused: `*` brings every name of a module below the file's own, and `agent_b.Data` does not stand below `agent_b.Util`. Name what is wanted, `from agent_b.Data use …`, or bring the module in, `use agent_b.Data`
```

## 私有与 pub：模块边界

默认私有。一个名字在声明它的模块和它的子模块树里可见；要让其他模块能命名它，就在声明处加 `pub`。下面 `Data` 里的 `secret` 没有 `pub`，同库的兄弟模块 `Util` 直接导入它会被拒绝：

```antt
-- src/Data.antt
from std.Nat use ℕ, zero, suc

secret : ℕ
secret = suc zero
```

```antt
-- src/Util.antt
from agent_b.Data use secret
from std.Nat use ℕ

pub use-secret : ℕ
use-secret = secret
```

```text
$ antt check --no-cache src
src/Util.antt:1:23: Scope: module `agent_b.Data` has no `secret` that can be named from here: it is private to `agent_b.Data` and the modules below it; to be named from here it wants `pub` where `agent_b.Data` declares it or brings it in
antt-project.json: 1 library checked together: 3 module(s), 1 with errors, 1 declaration(s) admitted, 1 not, in 0.25 s
```

模块本身的可见性也由 `pub` 控制。`Data` 里写 `mod Secret`，`Util` 不能命名 `agent_b.Data.Secret`；改成 `pub mod Secret` 就可以。下面先看拒绝的版本：

```antt
-- src/Data.antt
mod Secret
from std.Nat use ℕ, zero

pub x : ℕ
x = zero
```

`src/Data/Secret.antt` 定义 `pub s : ℕ`，`s = zero`。

```antt
-- src/Util.antt
from agent_b.Data.Secret use s
from std.Nat use ℕ

pub y : ℕ
y = s
```

```text
$ antt check --no-cache src
src/Util.antt:1:6: Scope: module `agent_b.Data.Secret`: is private to `agent_b.Data` and the modules below it: to be named from `agent_b.Util` it wants `pub mod Secret` in `agent_b.Data`
antt-project.json: 1 library checked together: 4 module(s), 1 with errors (1 stopped before the end, so the counts may fall short), 2 declaration(s) admitted, 0 not, in 0.30 s
```

把 `Data.antt` 第一行改成 `pub mod Secret`，同一组文件立即通过：

```text
$ antt check --no-cache src
src/Util.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: 1 library checked together: 4 module(s), 3 declaration(s) admitted, 0 not, in 0.27 s
```

根模块的私有名字对同库所有模块可见，因为所有模块都位于根模块的子树里；例如在 `Lib.antt` 写 `mod Hidden`，`Util` 仍可导入 `agent_b.Hidden`。`pub` 在这里决定的是库外可见性。这个细节会让人误以为“同库兄弟一定看不见私有名字”，实际边界是**模块子树**，不是“同一目录”。

`pub from` 可以做门面（facade）：根模块把子模块的名字再导出，调用方只依赖根模块。`Data.antt` 定义 `pub x : ℕ`，根模块写：

```antt
-- src/Lib.antt
pub mod Client
pub mod Data
pub from Data use x
```

```antt
-- src/Client.antt
from agent_b use x
from std.Nat use ℕ, suc

pub y : ℕ
y = suc x
```

```text
$ antt check --no-cache src
src/Client.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: 1 library checked together: 3 module(s), 2 declaration(s) admitted, 0 not, in 0.31 s
```

## section：mod _ 与具名块

`mod _ (params) where` 是文件内的参数块。它不产生模块，也不进入模块树；它把块内每个声明都泛化到这些参数上。下面的 `twice` 和 `four` 都在块内，`four` 调用 `twice` 时不需要写参数：

```antt
from std.Nat use ℕ, zero, suc
from std.Path use ◌≡◌, refl

mod _ {A : Type 0} (f : A → A) where
  pub twice : A → A
  twice x = f (f x)

  pub four : A → A
  four x = twice (twice x)

pub twice-suc : twice {A = ℕ} suc zero ≡ suc (suc zero)
unfolding twice
twice-suc = refl

pub four-suc : four {A = ℕ} suc zero ≡ suc (suc (suc (suc zero)))
unfolding four twice
four-suc = refl
```

```text
$ antt check --no-cache src
src/Lib.antt: 4 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_b`: 1 module(s), 4 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 4 declaration(s) admitted, 0 not, in 0.32 s
```

块外的调用把显式参数放在隐式参数之后，按顺序给出：`twice {A = ℕ} suc zero`。块内调用不传这些参数，`twice (twice x)` 直接使用当前 section 的 `f` 和 `A`。一个 section 里的每个声明都会带上全部参数，哪怕某个声明没有用到某个参数；`antt report --no-cache src/Lib.antt` 的 `block_parameters.taken` 与 `unused` 会列出每个声明实际用到的 section 参数和未用参数。需要“只依赖一小部分参数”的辅助函数，放在 section 之前声明。

`mod _` 也可以带实例参数，例如 `mod _ {A : Type 0} ⦃o : Ord A⦄ where`。库里的代数结构经常这样写：把操作和 law record 作为 section 参数，块内引理共享这些参数。

具名块 `mod Bag where` 是文件的一部分，但有自己的名字，可以带 `pub` 名字，也可以在里面写 `pub from` 做门面：

```antt
from std.Nat use ℕ, zero, suc
from std.Path use ◌≡◌, refl

pub mod Bag where
  from std.Nat use ℕ, zero, suc
  pub card : ℕ → ℕ
  card n = n

pub bag-card : Bag.card (suc zero) ≡ suc zero
unfolding Bag.card
bag-card = refl
```

具名块看得到文件里它上面的声明；自己的名字和实例在块结束时结束，下面用 `from Bag use card` 或 `Bag.card` 访问。它可以再打开一次，也可以包含 `pub from ... use` 门面；它不接受 glob，带参数时也不接受 `pub ruleset` 与 `pub instances`。

整个文件也可以是 section：只写 `mod M {ℓ} where`，不写缩进体，其他文件用 `from M {ℓ} A use f` 应用它。

| 需求 | 用 `mod _` section | 用显式参数 |
|---|---|---|
| 一组引理共享类型/实例参数 | 合适，块内写法短 | 每个声明重复写参数 |
| 单个泛化函数 | 也可以 | 更直接，调用处看得见参数 |
| 需要作为模块被其他文件导入 | 不行，section 不是模块 | 放进 `mod` 子模块文件 |
| 签名里要引用辅助函数 | 辅助函数放 section 之前，避免携带整组参数 | 显式传入 |

## 底层机制：模块树、表与缓存

`antt` 读一个库时，先解析所有模块的 header，得到两样东西：

1. **模块树**：从根 `src/Lib.antt` 出发，沿 `mod` / `pub mod` 行到达每个文件。`src/Data.antt` 或 `src/Data/Lib.antt` 都可以承载 `agent_b.Data`；同一模块不能有两个文件。
2. **导入边**：每个文件 header 的 `use` / `from` 行。导入必须无环；环会被明确命名。

模块树和导入边都从文本直接读出来，不需要先展开声明。这是增量缓存的基础：每个模块可以单独检查，结果写入 `<library>.<module>.oantt`，其他模块只按需读取它的接口。

树本身的错误会在检查前或检查早期报告。下面两个是实测输出；未被 `mod` 链指到的 `src/` 文件会报 `no mod line names this file`，与缺文件同类：

```text
# src/Lib.antt 写了 mod Ghost，但没有 src/Ghost.antt
src/Lib.antt:1:9: Scope: module `agent_b.Ghost`: it has no file (/tmp/antt-exp-ghost/src/Ghost.antt). `mod Ghost` declares the child whose text stands in this module's folder, as `Ghost.antt` or `Ghost/Lib.antt` (the folder is named after this file; a `Lib.antt` lies in it)
# A 导入 B，B 导入 A
src/B.antt:1:6: Scope: module `agent_b.A`: import cycle: agent_b.A → agent_b.B → agent_b.A
```

`mod` 行不“加载”子模块的声明。`antt check src/Lib.antt` 只检查 `Lib.antt` 及其导入；如果 `Lib.antt` 只有 `pub mod Data` 而没有引用 `Data` 的名字，它会明确提示子模块没有被检查：

```text
$ antt check --no-cache src/Lib.antt
src/Lib.antt: note: 1 module(s) that its `mod` lines declare were not checked: `antt check` on the file's folder checks them
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
```

同理，`antt check src/Good.antt` 不会检查没有被它导入的 `Broken.antt`：

```text
$ antt check --no-cache src/Good.antt
src/Good.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes
$ antt check --no-cache src
src/Broken.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
antt-project.json: 1 library checked together: 3 module(s), 1 with errors, 1 declaration(s) admitted, 1 not, in 0.29 s
```

名字解析发生在模块表上。每个模块有一张表，包含它声明的名字和 `use` 行带来的名字。解析 `from agent_b.Data use Pair` 时，取最长模块前缀 `agent_b.Data`，查它的模块表，做可见性检查（`pub` 或在子树里），再绑定（带 `as` 则改名）。路径的第一个名字先在本模块的 `mod` 子模块和 `use` 行带来的名字里找，再在本库及 `mounts` 声明的库名里找。`package.` 可以强制从库名开始，绕过局部遮蔽。路径可以继续穿过 `pub use` 或具名块导出的模块名；也可以直接写整条路径 `agent_b.Data.Pair`，不必先 `use`。没有 `self`、`super`、`crate`；同库的兄弟模块通过库名访问，例如 `agent_b.Data`。

缓存按模块组织。`antt check src` 会检查整个库并写入 `.oantt`；`antt check FILE` 只检查该文件及其导入，不写整个库的 `.oantt`。`antt report --declared DIR` 可以列出每个模块声明的名字，用来检查导出面；`antt interface DIR FILE` 可以生成接口文件，配合 `antt check --interfaces` 使用。

## 对比与取舍

| 选择 | 得到什么 | 付出什么 | 适合场景 |
|---|---|---|---|
| `use M` | 用 `M.x` 限定，名字冲突少 | 每次写模块前缀 | 跨模块使用一组名字 |
| `from M use x` | 直接写 `x`，导入面窄 | 名字可能遮蔽；要列清单 | 只用一个或几个条目 |
| `use M as X` | 短前缀 | 原模块名不再绑定 | 模块名长或与局部名字冲突 |
| `mod B` / `pub mod B` | 私有子模块只对父模块子树可见；`pub` 后成为公开路径 | 公开子模块会进入 API | 内部实现或公开子模块 |
| `mod _ (params) where` | 一族声明共享参数，块内写法短 | 每个声明都携带整组参数 | 代数结构、类型类式引理 |
| 显式参数 | 调用处一目了然，签名自足 | 重复写参数 | 单个泛化函数、公开 API |
| AnTT 模块 | 一文件一模块，header 决定树，显式依赖，按模块缓存 | 新文件要写 `mod` 行；没有自动扫描 | 大规模、可并行、可增量证明库 |
| Lean / Agda 风格 | `namespace` / `open` 灵活，社区习惯成熟 | 隐式导入和名字空间更依赖约定 | 已有生态的库 |

AnTT 的取舍很明确：**把模块边界放在文本里，把依赖关系变成可读的图**。代价是新建文件必须同时写 `mod` 行，且不能在文件里随手 `open` 另一个模块的全部名字；收益是检查器不需要猜测依赖，缓存和并行有稳定的切分点。

## 踩雷集锦

- **错误直觉**：`from M use N` 可以导入模块 `N`。**正确认识**：`from` 的列表只放条目；模块用 `use M`。错误信息会建议 `use agent_b.Data`。
- **错误直觉**：`mod Data` 会把 `Data` 的声明并入当前命名空间。**正确认识**：`mod` 只声明树边并把模块名放进作用域；子模块的条目要 `from Data use x`，或者写整条路径 `Data.x`。`mod` 行本身不检查子模块。
- **错误直觉**：`use M as D` 之后还能写 `M.x`。**正确认识**：`as` 替换模块名；`M` 不再绑定。一个文件里一个模块只有一种拼写。
- **错误直觉**：同库的兄弟模块能看见另一个模块的私有名字。**正确认识**：私有名字只在声明模块及其子树可见；兄弟不在子树里，需要 `pub`。根模块的私有名字对全库可见，因为全库都在根模块的子树里。
- **错误直觉**：`antt check src/Lib.antt` 会检查所有 `mod` 子模块。**正确认识**：只检查该文件及其导入；未引用的子模块会给出 note。收尾用 `antt check src`。
- **错误直觉**：section 内的兄弟调用要显式传参数。**正确认识**：块内按写法调用，参数自动应用；块外才写 `twice {A = ℕ} suc zero`。

## 进阶：再往深一层

- **`package.` 前缀与路径遮蔽**：当局部名字遮住库名时，`package.agent_b.Data` 强制从库名开始。路径解析会先看本模块的 `mod` 子模块和 `use` 带来的名字，再看库名；`package.` 跳过第一层。
- **门面与再导出链**：`pub from Data use x` 让 `from agent_b use x` 可用；`pub from Data use *` 只在根模块这种“父模块”位置对子模块开放。具名块也可以放 `pub from` 门面，但不能放 glob，带参数时不能放 `pub ruleset` / `pub instances`。
- **接口文件与缓存**：`antt interface DIR FILE` 生成接口；`antt check --interfaces` 与 `antt check --recheck-links DIR` 用于跨库/接口检查。缓存文件是 `<library>.<module>.oantt`，按模块内容与依赖失效。`docs/packaging.md` §4.3a 和 §4.4 讲接口产物、缓存和 cutoff。
- **项目文件与挂载**：`antt` 找最近的 `antt-project.json`；`src` 和 `mounts` 相对于项目文件。没有 manifest-free 模式：文件必须属于某个库的 `src` 且从根模块有 `mod` 链可达，否则报 `NoModule`、退出码 2。顶层挂载（如 `"std"`）直接作为路径第一段，不需要 `mod` 行；挂载到库自己的子树下时就是子模块，需要 `mod` 行，默认私有，除非 `pub mod`。
- **插件模块**：嵌入 AnTT 的宿主可以注册一个 plug-in，用自己的数据提供某个库根下的模块；模块的 children、imports、声明都以数据形式交给 AnTT。规则与文件模块相同：父模块声明 child，模块按需加载。
- **并行与依赖顺序**：`antt check DIR` 按依赖顺序加载模块，`-j N` 可以并行 elaboration 和检查。模块 verdict 不依赖子模块，除非通过 `use` / `from` 建立导入边；这正是把 `mod` 树和导入图分开的价值。

本章实测的是模块树、导入、section、缓存与 `antt report --declared`；`antt interface`、`--interfaces`、`--recheck-links`、`package.` 前缀与插件模块的细节来自 `docs/packaging.md` 和 CLI help，本章未逐一跑端到端接口流程。

## 动手练习

1. **建一个三模块库**：按本章的最小项目建 `Lib.antt`、`Data.antt`、`Util.antt`，使用 `pub mod`、`use ... as`、`from ... use ... as`，让 `antt check --no-cache src` 退出 0。
2. **制造四种错误**：分别删掉一个 `mod` 行、去掉一个 `pub`、制造一个导入环、在兄弟模块里写 `from ... use *`。记录每种错误的 kind、错误行和退出码。
3. **section 与具名块**：写一个 `mod _ {A : Type 0} (f : A → A) where`，在块内定义 `twice` 和 `four`，在块外证明 `four {A = ℕ} suc zero ≡ suc (suc (suc (suc zero)))`；再写一个 `pub mod Bag where`，用 `Bag.card` 访问，并运行 `antt report --declared src` 看声明表。
4. **门面**：在根模块写 `pub from Data use x`，让 `Client.antt` 通过 `from agent_b use x` 使用它；删掉门面后确认 `Client` 报错。
5. **检查范围**：在库里加一个故意写错的 `Broken.antt`，让它不被 `Util` 导入。分别运行 `antt check src/Util.antt`、`antt check src/Lib.antt`、`antt check src`，记录三者检查了哪些模块。

验收标准：你能不看笔记解释 `mod` 树与导入图的区别、`use` 与 `from` 的区别、`as` 为什么替换模块名、私有名字的可见范围、section 参数在块内外的写法，以及 `antt check FILE` 与 `antt check src` 的差别。

## 本章重点整理

- 一个文件一个模块；模块名由 `src/` 下的路径决定；根模块是 `src/Lib.antt`，名字等于库名。
- 模块树由 header 的 `mod` / `pub mod` 行决定；没有 `mod` 链的 `src/` 文件不是模块，`mod` 行指向不存在的文件会报错。
- `use M` 导入模块；`use M as X` 替换模块名；`from M use a, b as c` 只导入条目；`from M use *` 只对本文件自己的子模块开放。
- 默认私有；私有名字在声明模块及其子树可见；`pub` 打开给所有能命名该模块的代码；`pub from` 可以再导出做门面。
- `mod _ (params) where` 是 section，不是模块；块内兄弟调用自动应用参数，块外按顺序传显式参数；具名块 `mod Bag where` 是文件的一部分，名字写作 `Bag.x`。
- `antt check FILE` 只检查文件及其导入；`antt check src` 检查整库；`antt report --declared` 列出每个模块的声明。
- 项目文件 `antt-project.json` 的 `name`、`src`、`mounts` 决定库名、源码根和依赖库；没有 manifest-free 模式。

## 自我检核

- [ ] 能画出本章最小项目的模块树和导入图，并指出哪条边来自 `mod`，哪条来自 `from`。
- [ ] 能解释为什么 `from agent_b use Data` 被拒绝，以及正确写法是什么。
- [ ] 能解释 `use M as X` 之后为什么 `M.x` 不再可用。
- [ ] 能说出私有名字的可见范围，并解释为什么根模块的私有名字对同库模块可见。
- [ ] 能解释 section 内 `twice (twice x)` 为什么不传参数，而块外要写 `twice {A = ℕ} suc zero`。
- [ ] 能解释 `mod` 行为什么不检查子模块，以及 `antt check src/Lib.antt` 与 `antt check src` 的差别。
- [ ] 能说出 `pub from` 门面的用途和 `from M use *` 的限制。
- [ ] 能说出至少三种模块错误（缺 `mod` 行、缺文件、导入环）的报错形态。

## 延伸阅读

- **[Libraries, imports and the build](https://github.com/anthropics/rattle/blob/main/antt/docs/packaging.md)** — 读 §1.1–§1.2（导入语法、`as`、模块树、路径解析）和 §2.2（库、模块名、mounts、`NoModule` 的五个条件）。学 AnTT 模块系统的完整规则和“为什么没有 manifest-free 模式”。前提：本章的最小项目。
- **[AnTT primer §4.7–§4.8](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 `Sections` 与 `Modules and imports` 两节。学 `mod _`、具名块、`use`/`from`、`pub`、`Prim` 的日常写法，以及 section 参数在签名里的传播。前提：能跑通 `antt check src`。
- **[Scope and resolution](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/s3-scope-and-resolution.md)** — 读 §3.4（作用域、路径解析、模块表、可见性）。学名字解析的精确顺序，以及为什么路径可以穿过 `pub use`。前提：本章的模块树与导入图。

下一章把“默认不展开”讲透：为什么 AnTT 的定义默认 opaque，`unfolding`、`abbrev`、`unfoldable` 各自改变什么，以及它们如何影响缓存。

→ [Ch 9 不展开与抽象](./09-opacity-and-unfolding.md)
