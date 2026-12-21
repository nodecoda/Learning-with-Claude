# Ch 9 — 不展开与抽象

> **目标**：理解 AnTT 为什么让定义默认 opaque，掌握 `unfolding`、`unfold ... in`、`abbrev`、`unfoldable`、`pub unfolding K` 的规则与边界，并能解释它们对模块边界和增量缓存的影响。
>
> **环境**：本章以 `antt 0.0.0`（build `src-84206f36…`，源码 `/data/rattle/antt` commit `3237c1496`）在 Linux x86_64 上操作。示例项目位于 `/tmp/antt-agent-b` 及 `/tmp/antt-exp-*` 的独立实验目录，`antt-project.json` 把 `std` 挂载到 `/data/rattle/antt/lib`。命令输出中的耗时会随机器变化；部分错误输出为实测节选，保留错误行与摘要。

## 为什么需要这个

在依赖类型论里，“两个类型相同”通常指**定义相等**（definitional equality）：检查器把两边的项归一化，如果得到同一个正规形，就接受。若所有定义都默认展开，这会带来两个后果：

1. **检查成本不可控**：一个引理的类型里出现 `f x`，检查器可能把 `f` 的整段递归体展开；库越大，归一化越深。
2. **缓存边界被破坏**：只要 `f` 的函数体改一行，所有在类型或证明里“碰过” `f` 的声明都可能要重新 elaboration，即使它们只把 `f x` 当作一个名字。

历史上有多种控制展开的机制：Coq 的 `Transparent`/`Opaque`、Lean 的 reducibility hints、Agda 的 `abstract`。AnTT 采用一套更统一的规则，直接来自 Gratzer、Sterling、Angiuli、Coquand、Birkedal 的 *Controlling unfolding in type theory*：**定义默认不展开；展开是一个可以显式假设的命题符号**。这套规则把“谁能展开、在哪个证明里展开、展开后缓存怎么失效”都变成文本里可读的标记。

AnTT 的设计目标有三个：

- **默认抽象**：`f : A → B` 的签名对外可见，函数体默认只在声明它的模块及其子树里、并且在写了 `unfolding f` 的声明里展开。
- **显式授权**：跨模块展开需要声明处写 `unfoldable pub`，或者由库提供一个 `pub unfolding K = (...)` 的“展开包”。调用方不能单方面拆开别人的抽象。
- **可缓存**：标记和 `unfolding` 行进入声明的缓存键；不展开 `f` 的声明只读 `f` 的接口，不读函数体。改 `f` 的函数体时，只重新检查真正展开它的声明。

这套机制不是“把计算关掉”。内核仍然会在需要时计算；它控制的是**在哪个上下文里允许计算**。理解这一点，才能理解为什么 `antt nf` 能展开定义体，而 `refl` 不一定能证明等式。

## 先建立直觉

把一个定义想成四层：

```text
名字 f
  ├─ 签名      A → B                     对外可见，永远不展开
  ├─ 函数体    λ x. ...                  默认被“封条”盖住
  ├─ 守卫      @{f}                      一个命题符号，表示“允许展开 f”
  └─ 内核项    sealed f : A → B [Υ @{f} ↦ f.@unfolding]
```

当某个声明的 `unfolding` 行假设了 `@{f}`，`f` 的提及就展开成 `f.@unfolding`；否则 `f` 是刚性的（rigid），两个 `f x` 只有在参数相等时才相等。`abbrev` 相当于没有封条：任何地方都展开。`unfoldable pub` 不是去掉封条，而是允许其他模块在自己的 `unfolding` 行里假设 `@{f}`。

再用一张图看三种操作的范围：

```text
f 默认 opaque
  ├─ 本模块 + 子模块：可以写 `unfolding f`
  ├─ 其他模块：不能写 `unfolding f`，除非声明处是 `unfoldable pub f`
  ├─ `unfold f in e`：只对表达式 e 展开 f，不改整个声明
  └─ `pub unfolding K = (f, g)`：把一组名字打包，别的模块写 `unfolding K`

abbrev f：没有封条，任何地方自动展开
```

注意“签名永远不展开”。即使你在签名下面写了 `unfolding f`，签名本身也是在“什么都不展开”的上下文里读的。签名里需要计算的类型，要用 `abbrev`，或者在签名里写 `unfold f in ...`。这条规则是后面很多报错的根源。

## 最小例子：opaque 的失败与通过

建三个模块：`A` 定义 `double`、`double-zero`、`half` 和展开包 `K`；`B` 尝试不写 `unfolding` 直接证明 `double zero ≡ zero`；`C` 用 `K` 展开。

`src/A.antt`：

```antt
from std.Nat use ℕ, zero, suc, ◌+◌
from std.Path use ◌≡◌, refl

pub double : ℕ → ℕ
double n = n + n

pub double-zero : double zero ≡ zero
unfolding double
double-zero = refl

abbrev pub half : ℕ → ℕ
half zero = zero
half (suc zero) = zero
half (suc (suc n)) = suc (half n)

pub unfolding K = (double)
```

`src/B.antt` 里 `half` 是 `abbrev`，所以 `half-two` 不需要展开行；`double` 是普通 `pub`，`b-zero` 没有 `unfolding` 行，应该失败：

```antt
from agent_b.A use double, half
from std.Nat use zero, suc
from std.Path use ◌≡◌, refl

pub half-two : half (suc (suc zero)) ≡ suc zero
half-two = refl

pub b-zero : double zero ≡ zero
b-zero = refl
```

`src/C.antt` 用 `pub unfolding K` 的授权展开 `double`：

```antt
from agent_b.A use double, K
from std.Nat use zero
from std.Path use ◌≡◌, refl

pub c-zero : double zero ≡ zero
unfolding K
c-zero = refl
```

运行整库检查（合并 stdout 与 stderr）：

```text
$ antt check --no-cache src 2>&1
src/A.antt: 4 declaration(s) admitted, 0 rejected, 0 with holes
src/B.antt:9:10: TypeMismatch: in `b-zero`: expected type `double 0 ≡ 0`, but this has type `double 0 ≡ double 0`
  `double` (of `agent_b.A`) does not unfold here: if that is in the way, use a lemma about it, or unfold `K`, if the library has a list `pub unfolding K = …` for it (this module may not unfold it by name: not marked `unfoldable`)
src/B.antt:8:5: note: where a refusal may wait on definitions that do not unfold, antt runs the declaration again with them unfolded, to see whether that is all it needs. (in `b-zero`)
  Here it could not.
  What this refusal may wait on and this module may not unfold by name: `double` (`agent_b.A.double`).
  (outside its own module and the modules below it, a line can name a definition only if it is marked `unfoldable` where it is declared, and so is every `pub` line that passes it on.
  Mark it so, or use a lemma that its module proves.
  A library may open such definitions by another name: a list `pub unfolding K = …`, or an `unfoldable` definition whose own line names them, as `computes` of `native.Int`.)
src/B.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes
src/C.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_b`: 4 module(s) (1 with errors), 6 declaration(s) admitted, 1 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 4 module(s), 1 with errors, 6 declaration(s) admitted, 1 not, in 0.38 s
```

三个结论都在这段输出里：

- `A` 的 `double-zero` 能通过，是因为它在同一个模块里写了 `unfolding double`。
- `B` 的 `b-zero` 失败，因为 `double` 在 `A` 里是普通 `pub`，`B` 不在 `A` 的子树里，没有权限写 `unfolding double`。
- `C` 能通过，因为 `A` 提供了 `pub unfolding K = (double)`，`C` 写 `unfolding K` 就获得了展开 `double` 的授权。

如果 `C` 改成直接写 `unfolding double`，会得到更直接的权限错误：

```antt
-- src/C.antt（错误写法：double 不是 unfoldable pub）
from agent_b.A use double
from std.Nat use zero
from std.Path use ◌≡◌, refl

pub c-zero : double zero ≡ zero
unfolding double
c-zero = refl
```

```text
src/C.antt:6:11: Scope: in `c-zero`: `double` cannot be unfolded here: take it out of this `unfolding` and use a lemma about it; or, if you can change where it is declared, mark it `unfoldable` there, and also each `pub` line that passes it on (outside its own module and the modules below it, a definition can be unfolded only if it is so marked). An axiom has no body and takes no such mark: nothing can unfold it, so take it out. An `abbrev` that has its own `unfolding` line unfolds wherever all that its line names does: if you can name those definitions, name them here in its place. A library may open such definitions by another name: a list `pub unfolding K = …`, or an `unfoldable` definition whose own line names them, as `computes` of `native.Int`
```

## 标记与作用域：unfoldable、abbrev、unfold ... in

把四种常见写法放在一张表里：

| 写法 | 谁可以展开 | 何时展开 | 典型用途 | 代价 |
|---|---|---|---|---|
| `pub f : A` | 声明模块及其子树 | 写了 `unfolding f` 的声明 | 默认抽象；通过引理暴露性质 | 跨模块只能靠引理或展开包 |
| `unfoldable pub f : A` | 任何能命名 `f` 的模块 | 写了 `unfolding f` 的声明 | 库允许调用方按需计算 | 调用方可以展开，缓存耦合增加 |
| `abbrev pub f : A` | 任何地方 | 自动，不需要行 | 类型级函数、计算辅助、`singleton` | 函数体变化会波及所有客户端 |
| `unfold f in e` | 仅表达式 `e` 的检查 | 检查 `e` 时 | 签名里需要一次计算；局部展开 | 签名里出现时，`pub` 要求 `f` 是 `unfoldable pub` |
| `pub unfolding K = (f, g)` | 任何能命名 `K` 的模块 | 写了 `unfolding K` 的声明 | 库批准的展开包，可含私有名字 | 展开面由库控制，需维护清单 |

`unfold ... in` 只对表达式生效。它可以出现在签名里，也可以出现在项里：

```antt
from std.Nat use ℕ, zero, ◌+◌
from std.Path use ◌≡◌, refl

unfoldable pub double : ℕ → ℕ
double n = n + n

pub double-zero-in : unfold double in double zero ≡ zero
unfolding double
double-zero-in = refl

pub double-zero-term : double zero ≡ zero
double-zero-term = unfold double in refl
```

```text
$ antt check --no-cache src 2>&1
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_b`: 1 module(s), 3 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.26 s
```

注意两个细节：

- `double-zero-in` 的签名里写了 `unfold double in ...`，所以 `double` 必须是 `unfoldable pub`；否则 `pub` 签名会把一个其他模块打不开的名字暴露出去。我们实测的错误是：
  ```text
  src/Lib.antt:7:5: Scope: in `double-zero-in`: mark `double` `unfoldable pub`, do without the `unfold … in`, or take `pub` off `double-zero-in`
    other modules see the type of `double-zero-in`, and an `unfold … in` in it opens `double`, which is not `unfoldable pub`
  ```
- 签名里的 `unfold ... in` 不会自动让函数体看见展开。`double-zero-in` 的函数体仍然需要 `unfolding double`；去掉它，`refl` 会得到 `double 0 ≡ double 0` 而不是 `double 0 ≡ 0`。文档的规则是：函数体若需要看见自己签名里的 `unfold ... in`，也要在 `unfolding` 行列上同样的名字。

`unfold ... in` 有位置限制：不能放在 section 的参数里，也不能包住递归调用的结果（会报 `NotYetSupported`）。需要更宽的展开时，用 `unfolding` 行或 `abbrev`。

`pub unfolding K = (f, g)` 是一个“展开包”。`K` 只能出现在 `unfolding` 行和 `unfold K in ...` 里，不是普通项；它可以在文件顶部或 `mod _` 块里声明，也可以列出其他展开包。带 `pub` 时，任何能命名 `K` 的模块都可以展开它列出的名字，包括私有名字；所以被列出的名字如果在 `pub` 签名或 `pub` 体里出现，也要满足“其他模块能写”的规则。`unfoldable pub from M use f` 则把展开权限随导入一起传下去。

## 缓存影响：为什么默认 opaque

这是 AnTT 与“默认透明”的证明助手最不一样的地方。缓存键包含声明的标记和 `unfolding` 行；不展开 `f` 的模块只读 `f` 的接口，接口里没有函数体。改 `f` 的函数体时，只有真正展开 `f` 的声明需要重新 elaboration。

下面这个三模块实验把这一点直接显示出来。`A` 有 `f`、`g`、`h`，`f` 是 `unfoldable pub`；`B` 只在类型里提到 `f`，不展开；`C` 有两个声明，一个展开 `f`，一个不展开：

```antt
-- src/Lib.antt
pub mod A
pub mod B
pub mod C
```

```antt
-- src/A.antt（修改前）
from std.Nat use ℕ, zero, suc, ◌+◌

unfoldable pub f : ℕ → ℕ
f n = n + zero

pub g : ℕ
g = suc zero

pub h : ℕ
h = suc (suc zero)
```

```antt
-- src/B.antt
from agent_b.A use f
from std.Nat use zero
from std.Path use ◌≡◌, refl

pub mentions-f : f zero ≡ f zero
mentions-f = refl
```

```antt
-- src/C.antt
from agent_b.A use f
from std.Nat use zero
from std.Path use ◌≡◌, refl

pub uses-f : f zero ≡ zero
unfolding f
uses-f = refl

pub plain : ℕ
plain = zero
```

先冷启动，再把 `A` 里的 `f n = n + zero` 改成 `f n = zero + n`，再运行：

```text
$ ANTT_CACHE_DIR=/tmp/antt-exp-cache/cache4 antt check src 2>&1
src/A.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
src/B.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes
src/C.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_b`: 4 module(s), 6 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 4 module(s), 6 declaration(s) admitted, 0 not, in 0.31 s

# 修改 src/A.antt: f n = n + zero → f n = zero + n
$ ANTT_CACHE_DIR=/tmp/antt-exp-cache/cache4 antt check src 2>&1
src/A.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes; 2 from the cache ON TRUST, neither elaborated nor checked again (--no-cache checks everything)
src/B.antt: 1 declaration(s) admitted (unchanged since it was last checked, and nothing that it uses has changed; its cached file was not opened, so its 3 kernel item(s) were not checked again)
src/C.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes; 1 from the cache ON TRUST, neither elaborated nor checked again (--no-cache checks everything)
src/Lib.antt: 0 declaration(s) admitted (unchanged since it was last checked, and nothing that it uses has changed; its cached file was not opened, so its 0 kernel item(s) were not checked again)
antt-project.json: library `agent_b`: 4 module(s) (2 unchanged, loaded from the cache (elaboration taken from it)), 6 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 loaded from the cache (elaboration taken from it)); 1081 kernel item(s) of the loaded modules admitted on trust, not checked again (--no-cache checks everything); 3 unchanged declaration(s) of 2 module(s) elaborated this run installed from their records with their kernel items admitted on trust; 4 of the unchanged module(s) not opened: this run's kernel saw none of their 78 item(s) (--no-cache checks everything)
antt-project.json: 1 library checked together: 4 module(s), 6 declaration(s) admitted, 0 not, in 0.03 s
```

逐行读：

- `A` 的 3 个声明里，只有 `f` 重新 elaboration；`g` 和 `h` 从缓存记录恢复（“2 from the cache”）。
- `B` 的缓存文件没有被打开；它只在类型里提到 `f`，没有展开 `f`，所以 `f` 的函数体变化不影响它。
- `C` 的两个声明里，`uses-f` 重新检查（它写了 `unfolding f`），`plain` 从缓存恢复（“1 from the cache”）。
- 摘要里的“1081 kernel item(s) of the loaded modules admitted on trust”包括标准库的缓存模块；`--no-cache` 会全部重查。

把 `f` 从 `unfoldable pub` 改成 `abbrev pub`，同一编辑会变成另一种结果。下面 `B` 直接写 `f zero ≡ zero` 并用 `refl`，因为 `abbrev` 在任何地方自动展开：

```antt
-- src/A.antt（abbrev 版本，修改前）
from std.Nat use ℕ, zero, suc, ◌+◌

abbrev pub f : ℕ → ℕ
f n = n + zero

pub g : ℕ
g = suc zero
```

```antt
-- src/B.antt
from agent_b.A use f
from std.Nat use zero
from std.Path use ◌≡◌, refl

pub b-zero : f zero ≡ zero
b-zero = refl
```

```text
# 冷启动
$ ANTT_CACHE_DIR=/tmp/antt-exp-abbrev-cache/cache2 antt check src 2>&1
src/A.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes
src/B.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: 1 library checked together: 3 module(s), 3 declaration(s) admitted, 0 not, in 0.32 s

# 修改 src/A.antt: f n = n + zero → f n = suc n
$ ANTT_CACHE_DIR=/tmp/antt-exp-abbrev-cache/cache2 antt check src 2>&1
src/B.antt:6:10: TypeMismatch: in `b-zero`: expected type `f 0 ≡ 0`, but this has type `f 0 ≡ f 0`
  computed as far as they go, the two types are `Path ℕ 1 0` (expected) and `Path ℕ 1 1` (found)
src/B.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
antt-project.json: 1 library checked together: 3 module(s), 1 with errors, 2 declaration(s) admitted, 1 not, in 0.03 s
```

这就是 `abbrev` 的代价：它把函数体放进每个客户端的检查里，改一处会让依赖它的模块重新 elaboration。`unfoldable pub` 则把是否展开的决定留在客户端：默认不展开，写了 `unfolding` 才展开，缓存只影响那些真正展开它的声明。

## 底层机制：elaborator 与内核

`docs/elaborator/s4-bidirectional-rules.md` §4.14 把规则写成几条可操作的条目：

- **守卫（guard）**：如果 `x` 是抽象定义，它的守卫是自己的符号 `@{x}`；如果 `x` 是 `abbrev`，它的守卫是它 `unfolding` 行上名字的守卫。符号蕴含它那一行的守卫，所以展开是传递的。
- **提及（mention）**：一个 `x` 的提及在“上下文假设的符号蕴含 `x` 的守卫”时展开；否则它是刚性的：两个卡住的提及按参数相等，tactic 按名字匹配，它不决定隐式参数。
- **给内核的项**：如果守卫非空，内核收到三样东西：
  ```text
  symbol @{x} ≤ ψ′
  x.@unfolding : [ψ′] → S = λ[ψ′]. M
  sealed x : S [ψ ↦ x.@unfolding *]
  ```
  其中 `S` 是签名，`ψ` 是符号（或 `ψ′`），`x.@unfolding` 是函数体的独立定义。对外声明的陈述只是 `S`；接口不包含 `x.@unfolding` 的体。
- **签名与体分开读**：签名在“什么都不展开”的上下文里读；体在守卫 `ψ′` 下读，守卫的证明先绑定。所以 `unfolding` 行不会改变签名里看到的类型。
- **拒绝与试跑**：当 `TypeMismatch` 里出现 `f`，通常会提示“`f` does not unfold here”，并可能跑一次带更多 `unfolding` 的试跑，告诉你需要写哪一行；试跑的结果不保留，verdict、内核和缓存仍按文本原样计算。`related` 类拒绝会列出卡住正规形的 sealed 定义。
- **`mutual` 与 `where`**：一个 `mutual` 块整体展开，内核用一个符号 `@{even,odd}`；`unfoldable`/`abbrev` 写在块上，`unfolding` 行写在块内第一行。`where` 辅助函数在它挂靠的声明里展开，块外不能命名。
- **私有名字泄露**：其他模块能看到的 `pub` 签名、`pub abbrev` 或 `pub unfoldable` 的体，不能命名一个对其他模块仍然关闭的私有定义。我们实测的拒绝是：
  ```text
  src/Lib.antt:7:10: Scope: in `leak`: `secret` is private and `leak` is `abbrev pub`, so other modules would meet a name that they cannot write: mark `secret` `pub` or `abbrev`, or take `abbrev` off `leak`
  ```

用 `antt print` 可以直接看到内核项的形状。对上面的 `double`（`unfoldable pub`）运行：

```text
$ antt print --no-cache src/A.antt double
symbol "agent_b.A.@{double}" ≤ ⊤

"agent_b.A.double.@unfolding" : "std.Nat.ℕ" → "std.Nat.ℕ"
"agent_b.A.double.@unfolding" = λ n. "std.Nat.◌+◌" n n

sealed "agent_b.A.double" : Sub ("std.Nat.ℕ" → "std.Nat.ℕ") [Υ "agent_b.A.@{double}" ↦ "agent_b.A.double.@unfolding"]
```

对照 `abbrev pub half` 的输出，它没有 `sealed` 包装，而是普通定义 `"agent_b.A.half" = λ x. ...`。这就是“封条”在核心文本里的样子。

`antt nf` 也能看到正规形，但默认只归一化定义，不计算证明项。实测：

```text
$ antt nf --no-cache src/A.antt double
λ n. elim n as (λ x. ℕ) [ zero ↦ n | suc (m → hm) ↦ suc hm ]

$ antt nf --no-cache src/C.antt c-zero
src/C.antt: note: proofs are not computed, so their calls are left as written; `--proofs` computes them
refl {A = std.Nat.ℕ} {a = double zero}
```

`double` 是普通定义，`antt nf` 能展开它的函数体；`c-zero` 是证明项，默认保留调用，要加 `--proofs` 才继续计算。opaque 控制的是 elaborator 在证明检查里能否展开，不是禁止 `antt nf` 读取定义。

内核侧的规则在 `docs/kernel/sealed.md`。要点是：AnTT 没有新增等式规则，也没有改变已有的转换规则；`Υ p` 是一个余纤维（cofibration），它蕴含自己声明的界；`𝐟` 是一个“假定的定义”（有类型、没有等式）。因此：

- 在 `Υ υf` 下，`f 2` 可以归约到 `4`；没有这个假设时，`f 2` 是中性项（neutral），没有 reduct。
- 规范化与可判定性沿用论文对 TT_P 的证明；文档明确指出，**没有读到覆盖“立方类型论 + 符号”的定理**，这是 AnTT 已经欠下的开放问题之一，与余纤维变量同类。
- 规范性的失败是设计使然：`f 2 : ℕ` 是闭项，但在 `f` 被解封之前不是 numeral。
- 同一个文本 `f 2` 在 `f` 是 sealed 还是 defined 时含义不同；这决定它等于什么，也决定它声明的类型怎样被读（例如 subtype 的 `in_s u` 与 `sealed f` 的接口不同）。

## 对比与取舍

| 机制 | 默认行为 | 跨模块 | 缓存影响 | 适合 |
|---|---|---|---|---|
| `pub f`（opaque） | 不展开 | 只能通过引理，或在库内子树写 `unfolding` | 改函数体只影响展开它的声明 | 库的抽象接口 |
| `unfoldable pub f` | 不展开 | 调用方可以写 `unfolding f` | 改函数体影响所有写了该行的客户端 | 需要让调用方计算的库函数 |
| `abbrev pub f` | 自动展开 | 所有客户端自动展开 | 改函数体可能让所有客户端重新检查 | 类型级函数、计算辅助 |
| `unfold f in e` | 只展开 `e` | `pub` 签名里要求 `f` 是 `unfoldable pub` | 只影响该声明 | 局部计算、签名里的一次归一化 |
| `pub unfolding K = (...)` | 不展开 | 任何能命名 `K` 的模块可展开 | 与 `unfoldable` 类似，但由库集中控制 | 库批准的展开面、包含私有名字 |

取舍的核心是**抽象 vs 计算**。`abbrev` 让类型和证明写起来短，但把实现细节放进客户端；`opaque` 保护接口和缓存，但要求库为每个需要的等式提供引理。AnTT 把默认值放在 `opaque`，因为在大规模证明库里，接口稳定和缓存命中比“少写一行引理”更有价值。

## 踩雷集锦

- **错误直觉**：opaque 意味着内核不能计算 `f`。**正确认识**：内核在 `unfolding` 假设下照常计算；opaque 控制的是“在哪个上下文里允许展开”。`antt nf` 能读取定义并打印正规形；证明项默认不计算，要加 `--proofs`。
- **错误直觉**：只要在证明里写 `unfolding f`，就能跨模块展开任何 `pub` 定义。**正确认识**：跨模块需要声明处是 `unfoldable pub`，或者库提供 `pub unfolding K`；否则报“cannot be unfolded here”。
- **错误直觉**：`abbrev` 只是语法糖，没有代价。**正确认识**：`abbrev` 在所有客户端自动展开，改函数体会波及所有依赖它的声明；还可能把私有名字暴露到 `pub` 接口。
- **错误直觉**：`unfolding f` 写 `f` 就够。**正确认识**：如果计算经过 `foo` 再经过 `bar`，而 `foo` 自己的 `unfolding` 行没有 `bar`，证明的 `unfolding` 行要把 `bar` 也写上；长列表用 `unfolding K` 打包。
- **错误直觉**：签名下面的 `unfolding` 行会让签名也展开。**正确认识**：签名永远在“什么都不展开”的上下文里读；签名要计算就写 `unfold f in ...`，或者把类型函数标成 `abbrev`。
- **错误直觉**：`pub abbrev` 的函数体可以随意引用私有定义。**正确认识**：其他模块会看到这个体，私有名字必须 `pub`、`abbrev`，或者在 `unfolding` 行上被打开；否则报 Scope。
- **错误直觉**：`unfold f in e` 可以用在 section 参数或递归调用的结果上。**正确认识**：这两个位置会报 `NotYetSupported`；把展开放到 `unfolding` 行或 `abbrev` 上。

## 进阶：再往深一层

- **`mutual` 块**：一个 `mutual` 块整体展开，内核用一个符号 `@{even,odd}`；`unfoldable mutual` / `abbrev mutual` 写在块上，`unfolding` 行写在块内第一行。证明里写 `unfolding even` 会展开整个块。
- **`where` 辅助函数**：`where` 里的定义在它挂靠的声明里展开；块外不能命名，也不能被其他证明的 `unfolding` 行引用。需要被引理提到的辅助函数，放到顶层。
- **字段里的 `unfold ... in`**：如果一个 record 字段的类型至多有一个元素（例如否定、或由这种类型组成的 record），字段可以写 `law = unfold g in e`，只要求 `g` 是 `unfoldable pub`。签名里不能再有 `unfold ... in`。这是给“证明无关”字段留的窄口。
- **sealed 常量与 `Υ`**：`docs/kernel/sealed.md` 说明 `sealed f` 的提及在核心文本里读作 `out_s`，`Υ p` 是余纤维；`f.@unfolding` 是独立定义，接口不覆盖它。想审计一个证明到底依赖哪些展开，可以看 `antt print` 的 `symbol` / `sealed` 行和 `antt report` 的 trust 段。
- **缓存与增量**：`docs/packaging.md` §4.3a 和 §4.4 讲 checked-module artifact、record pack、`--no-cache` 和两个 cutoff lever。当前实现已经把 `unfoldable` 的 body 与 interface 分开；Bazel 级别的 cutoff 仍未实现（文档明确标为 open/proposed）。
- **论文的边界**：`Controlling unfolding in type theory` 给 TT_P 的规范化与等式可判定性；AnTT 的文档明确说，没有读到覆盖立方类型论 + 符号的定理。读源码时，把 `kernel/sealed.md` 的“Where AnTT departs from the paper”当作实现与理论的对照表。

本章实测的是 opaque/unfoldable/abbrev、展开包与缓存；`mutual`、`where`、`unfoldable pub from`、record 字段里的 `unfold ... in`，以及 `K` 只能出现在 `unfolding` / `unfold ... in` 的语法限制，来自 `docs/elaborator/s4-bidirectional-rules.md` 与 `docs/primer.md`，本章未逐一跑例子。

## 动手练习

1. **复现三种结果**：建 `A`/`B`/`C` 三模块，分别让 `B` 不写 `unfolding`、`C` 写 `unfolding double`、`C` 改 `unfolding K`，记录三次错误/通过输出。
2. **把 `double` 改成 `unfoldable pub`**：观察 `C` 的 `unfolding double` 是否通过；再观察 `B` 仍需要自己的 `unfolding` 行。
3. **缓存实验**：用 `ANTT_CACHE_DIR` 固定缓存目录，冷启动后修改 `A` 的 `f` 函数体，分别观察 `opaque`、`unfoldable pub`、`abbrev pub` 三种写法下 `B`/`C` 的缓存行。
4. **`unfold ... in`**：写一个 `pub` 签名含 `unfold f in ...`，先不标 `unfoldable pub`，记录错误；标上后再写函数体，观察是否还需要 `unfolding` 行。
5. **展开包**：把两个定义放进 `pub unfolding K = (f, g)`，让另一个模块写 `unfolding K` 通过；再把 `pub` 去掉，确认其他模块不能命名 `K`。

验收标准：你能解释 `opaque`、`unfoldable pub`、`abbrev pub`、`unfold ... in`、`pub unfolding K` 各自改变什么；能读出 `antt print` 里的 `symbol` / `@unfolding` / `sealed`；能解释为什么改 `opaque` 的体不会让只提到它的模块重新检查，而改 `abbrev` 会。

## 本章重点整理

- 定义默认 opaque；函数体只在假设了守卫符号的上下文里展开，签名永远不展开。
- `unfolding f` 在声明模块及其子树可用；跨模块需要 `unfoldable pub f` 或 `pub unfolding K`。
- `abbrev` 没有封条，任何地方自动展开；适合类型级函数和计算辅助，代价是缓存耦合和私有名字暴露。
- `unfold f in e` 只对表达式展开，可出现在签名；`pub` 签名里使用它要求 `f` 是 `unfoldable pub`；函数体若需要看见它，也要写 `unfolding`。
- `pub unfolding K = (f, g)` 是库批准的展开包，可以包含私有名字；`unfoldable pub from` 随导入传递展开权限。
- 缓存键包含标记和 `unfolding` 行；不展开 `f` 的模块只读接口，改 `f` 的函数体只重新检查展开它的声明。
- 内核项是 `symbol @{x} ≤ ψ′`、`x.@unfolding`、`sealed x`；`docs/kernel/sealed.md` 记录理论边界与开放问题。

## 自我检核

- [ ] 能画出 opaque 定义的签名、函数体、守卫符号与 `sealed` 内核项。
- [ ] 能解释为什么 `B` 的 `b-zero` 失败，而 `C` 的 `unfolding K` 能通过。
- [ ] 能说出 `opaque`、`unfoldable pub`、`abbrev pub` 三者对跨模块展开和缓存的影响。
- [ ] 能解释为什么签名下面的 `unfolding` 行不会让签名展开，以及 `unfold ... in` 在签名里的限制。
- [ ] 能解释 `pub unfolding K` 为什么可以包含私有名字，以及它对 `pub` 接口的要求。
- [ ] 能读懂 `antt print` 输出的 `symbol`、`@unfolding`、`sealed` 三行。
- [ ] 能说出 `unfold ... in` 不能出现的两个位置。
- [ ] 能解释为什么改 `abbrev` 的函数体会让只提到它的客户端重新检查。

## 延伸阅读

- **[AnTT primer §4.11](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 `"does not unfold here": unfolding, unfold … in, abbrev, unfoldable`。学日常写法、错误信息和 `unfoldable pub from` 的用法。前提：本章的最小例子。
- **[Bidirectional rules §4.14–§4.15](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/s4-bidirectional-rules.md)** — 读 `Controlled unfolding` 与 `unfold ḡ in e`。学守卫、签名与体分开读、`mutual`/`where` 的规则、试跑与拒绝。前提：本章的 opaque 直觉。
- **[Proposition symbols and sealed constants](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/sealed.md)** — 读开头的三条 law、`Where AnTT departs from the paper` 表和“What is proved”。学内核如何表示 sealed、为什么没有新增等式规则、立方情形还缺什么。前提：能读懂 `antt print` 的核心项。
- **[Libraries, imports and the build §4.3a–§4.4](https://github.com/anthropics/rattle/blob/main/antt/docs/packaging.md)** — 读 checked-module artifact、cache、record pack 与两个 cutoff lever。学为什么 `unfoldable` 能让 body 离开接口，以及 Bazel 级别 cutoff 还缺什么。前提：本章的缓存实验。

下一章把练习落到一个可复用的库上：用 data、record、模块、隐式参数、`unfolding` 和 opaque 写 MiniList/MiniVec，证明 append、map、length 的性质。

→ [Practice B — MiniVec / MiniList 库](./practice-b-minivec-library.md)
