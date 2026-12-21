# Ch 22 — 代码地图与检查流水线

> **目标**：把 `antt` 从命令行到内核的一次检查拆成可追踪的流水线，定位 `antt-cli`、`antt-elab`、`antt-tactics`、`antt-terms`、`antt-values`、`kernels/judge` 的职责边界，读懂缓存、核心项、`antt print` 与 `antt report`，并说明 `antt-core` 为什么不链接 elaborator。
>
> **环境**：本章在 Linux x86_64 上使用 `antt 0.0.0`（build `src-84206f36…bid-9a1a274a…`）与 `rustc 1.99.0-nightly (d453bdd8f 2026-08-14)`。示例项目位于 `/tmp/antt-agent-f`，挂载库为 `/data/rattle/antt/lib`。

## 为什么需要这张地图

AnTT 的代码库把“文本怎么变成项”和“项是否良类型”分成了两层。表层语言很宽：模块、隐式参数、实例、模式匹配、tactic、记录、路径、HIT 都在 elaborator 里处理。内核只接收完成后的核心项，按固定规则回答 yes、no 或 limit。这个分界是 AnTT 设计里最重要的一条线，也是读源码时最常让人迷路的地方。

历史背景能解释这条线为什么存在。AnTT 在 2026 年 12 月重写了 elaborator 与 tactic，主内核也从旧实现换成了 `kernels/judge`。旧内核与参考检查器没有公开；公开的是新的主内核、带 Lean 证明的第二内核 `kernels/proved`、会话与缓存层，以及 `antt-core` 这个不带 elaborator 的复检器。仓库里仍有旧内核的说明页，例如 `docs/soundness-ledger.md:3` 明确写着“This page is of the old kernel”，不能把它当成新内核的证明。

读源码时先记住三个问题：

1. 这段代码是在**决定文本的含义**，还是在**判断已经写下的项**？
2. 这段代码的输出会不会进入缓存，进入缓存的又是什么？
3. 一次 yes 依赖的是 elaborator 的检查、内核的检查、缓存里的旧结论，还是 `antt-core` 的第二次检查？

后面的调用链、示例和对比表都围绕这三个问题展开。

## 先建立直觉

先把 AnTT 想成一个“多阶段证明编译器”。源码不是直接交给内核的；它先被解析、解析名字、降低成声明组，再由 elaborator 把声明组变成核心项。核心项通过字节格式交给内核，内核只检查这些字节对应的项。会话层负责把结果写成报告，并把按模块、按声明组织的检查结果放进缓存。

这条流水线里有两个方向的信息流：正向是“源码 → 核心项 → 内核判定”；反向是“内核读到的项 → 会话表 → 报告 / 缓存 / 打印”。`antt print` 走的是反向信息流，它从内核表里把核心项打印出来，不读 elaborator 的表。`antt report` 则把会话层的判定、计数器、错误和信任信息整理成 JSON。

```
antt-project.json + src/*.antt
        │
        ▼
antt-elab: lexer → layout → parser → names/operators → lowering
        │
        ▼
antt-refiner + antt-values + antt-tactics
        │   Tree / looks / blanks / tasks
        ▼
核心项（items）+ 问题（questions）
        │  antt-bytes / wire
        ▼
kernels/judge  ──yes/no/limit──▶  session
        │                         │
        │                         ├─▶ antt report（JSON）
        │                         ├─▶ cache（*.oantt, records/）
        │                         └─▶ antt print（从内核表打印 core text）
        ▼
antt-core（独立程序，不链接 elaborator）──▶ kernels/proved（默认）
```

这个图里最常被误读的是 `antt-core`。它不是 `antt check` 的一个子命令，而是一个独立二进制：它读取已经检查过的文件、缓存目录或 `.core.antt`，再用另一个内核检查一遍。它不读 `antt-project.json`，也不重新做 elaborate。

## 一次真实检查：命令、缓存与报告

先在独立项目里建立一个小库。项目文件固定为：

```json
{"name":"agent_f","src":"src","mounts":{"std":"/data/rattle/antt/lib"}}
```

`src/Lib.antt` 包含一个递归函数、一个需要 `unfolding` 的等式证明和一个计算例子：

```antt
from std.Nat use suc, zero, ℕ
from std.Path use refl, ◌≡◌

double : ℕ → ℕ
double zero = zero
double (suc n) = suc (suc (double n))

double_zero : double zero ≡ zero
unfolding double
double_zero = refl

four : ℕ
four = double (suc (suc zero))
```

这段源码在本机通过 `antt check src`。第一次使用空缓存时，依赖模块和当前模块都要 elaborate：

```sh
export PATH="/data/rattle/antt/target/release:$PATH"
source "$HOME/.cargo/env"
cd /tmp/antt-agent-f
mkdir -p cache-doc
ANTT_CACHE_DIR=/tmp/antt-agent-f/cache-doc antt check src
```

本机实测输出：

```text
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_f`: 1 module(s), 3 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.31 s
```

立刻再跑一次同一条命令，缓存命中，输出变成：

```text
src/Lib.antt: 3 declaration(s) admitted (unchanged since it was last checked, and nothing that it uses has changed; its cached file was not opened, so its 10 kernel item(s) were not checked again)
antt-project.json: library `agent_f`: 1 module(s) (1 unchanged, loaded from the cache (elaboration taken from it)), 3 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 loaded from the cache (elaboration taken from it)); 8 of the unchanged module(s) not opened: this run's kernel saw none of their 1166 item(s) (--no-cache checks everything)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.02 s
```

这段输出是本章最重要的边界例子。热缓存下，`antt` 没有重新 elaborate，也没有把 `agent_f` 的 10 个内核项交给内核；它把缓存中的结论当作已检查结果使用。`--no-cache` 会关闭这条捷径，重新读源码、重新 elaborate、重新让内核检查。

`antt print` 从内核表打印核心项。它先检查文件，再按内核名字打印；下面的输出展示了 `double` 的 `elim` 形式、`Sub` 与 `sealed`：

```sh
ANTT_CACHE_DIR=/tmp/antt-agent-f/cache-doc antt print src/Lib.antt double
```

本机实测输出（节选）：

```text
src/Lib.antt: note: this answer rests on 47 kernel item(s) admitted on trust, from the cache; 9 module(s) whose elaboration came from the cache (--no-cache elaborates and checks them afresh) (`antt report` has more, under `trust`)
symbol "agent_f.@{double}" ≤ ⊤

"agent_f.double.@unfolding" : "std.Nat.ℕ" → "std.Nat.ℕ"
"agent_f.double.@unfolding" = let "double.@elim" : "std.Nat.ℕ" → "std.Nat.ℕ" = elim "std.Nat.ℕ" {0} (λ x. "std.Nat.ℕ") "std.Nat.zero" (λ n hn. "std.Nat.suc" ("std.Nat.suc" hn)) in λ x. "double.@elim" x

sealed "agent_f.double" : Sub ("std.Nat.ℕ" → "std.Nat.ℕ") [Υ "agent_f.@{double}" ↦ "agent_f.double.@unfolding"]
```

这里同时出现了三类信息：`@unfolding` 是声明体展开后对应的定义；`elim` 是模式匹配编译后的核心消去子；`sealed` 与 `Sub` 把定义包装成带符号与展开关系的对象。`antt print` 没有把源码里的 `double (suc n) = ...` 原样打印出来，因为内核不保存表面模式，只保存核心项。

再看 `antt report`。它把一次检查写成 JSON；下面只保留与流水线有关的字段：

```sh
ANTT_CACHE_DIR=/tmp/antt-agent-f/cache-doc antt report src/Lib.antt > report-doc.json
```

本机实测的 JSON 关键字段（节选）：

```json
{
  "verdict": "accepted",
  "counters": {
    "elab_micros": 58,
    "elab_steps": 171,
    "kernel_micros": 81,
    "kernel_steps": 62,
    "metas_created": 0,
    "metas_solved": 0
  },
  "trust": {
    "assumed": [],
    "clean": false,
    "elaboration_from_cache": [
      "Prim.Derive",
      "std.Path",
      "std.HLevel",
      "std.Logic",
      "std.Logic.Dec",
      "std.Logic.Iff",
      "std.Logic.Or",
      "std.Nat",
      "agent_f"
    ],
    "native_extensions": [],
    "on_trust": [
      "agent_f.double",
      "agent_f.double.@unfolding",
      "agent_f.double_zero",
      "agent_f.double_zero.@unfolding",
      "agent_f.four",
      "agent_f.four.@unfolding"
    ],
    "on_trust_elsewhere": 41
  }
}
```

`counters` 把 elaboration 和内核检查的步数与时间分开记；`trust` 说明哪些模块的 elaboration 来自缓存、哪些项被当作已检查项安装。顶层键还包括 `caught`、`declarations`、`elaborated_this_run`、`holes`、`modules`、`origin`、`reused_declarations`、`stopped`、`unused_use`。`antt report` 不是独立的第二次证明检查，它报告的是这次会话实际做了什么。

## 边界例：关闭缓存与独立复检

缓存命中是正常路径，不是唯一路径。排查“这个 yes 到底是不是这次检查出来的”时，先关闭缓存，再用 `antt-core` 从空内核复检。下面的命令都在 `/tmp/antt-agent-f` 中运行。

关闭缓存后，`antt` 重新 elaborate 依赖模块与当前模块：

```sh
ANTT_CACHE_DIR=/tmp/antt-agent-f/cache-doc antt check --no-cache src
```

本机实测输出：

```text
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_f`: 1 module(s), 3 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.27 s
```

`antt-core` 则完全不读项目文件，只读缓存目录里的已检查文件。它先跑主内核，再跑 proved kernel：

```sh
antt-core --kernel both --show agent_f.four /tmp/antt-agent-f/cache-doc
```

本机实测输出：

```text
kernel: new
"/tmp/antt-agent-f/cache-doc": 8 modules checked; not checked: 0 files with statements alone, 0 second files with the same items; not read: 1 other file, the folder "/tmp/antt-agent-f/cache-doc/records"
kernel: proved
"/tmp/antt-agent-f/cache-doc": 8 modules checked; not checked: 0 files with statements alone, 0 second files with the same items; not read: 1 other file, the folder "/tmp/antt-agent-f/cache-doc/records"
checked: 1166 items
native extensions enabled: none; items that took an answer from native code: 0

data "std.Nat.ℕ" : Type 0 where
  "std.Nat.zero" : "std.Nat.ℕ"
  "std.Nat.suc" : "std.Nat.ℕ" → "std.Nat.ℕ"

"agent_f.four" : "std.Nat.ℕ"
-- it rests on 6 other items; items that took an answer from native code: 0; axioms: none
passed
```

这段输出有两个细节。第一，`antt-core` 打印了 `not read: 1 other file, the folder ".../records"`：`records/` 是记录包，不是模块文件。第二，`--kernel both` 先打印 `kernel: new`，再打印 `kernel: proved`；两个内核都通过，最后才是 `passed`。`antt-core` 的退出码 0 只表示这些输入通过所选内核；它不表示项目源码今天被重新 elaborate 过。

## 报告字段速查

`antt report` 的 JSON 字段很多，读流水线时先看下面这些：

| 字段 | 含义 | 读它时注意 |
|---|---|---|
| `verdict` | 本次会话的判定 | `accepted` 可能是缓存复用后的结论 |
| `counters` | elaboration 与内核的步数、时间、meta 计数 | `metas_created=0` 说明这个文件没有产生 blank |
| `declarations` | 每个声明的状态、依赖、内核项、辅助项 | `kernel_checked` 与 `reused` 要一起看 |
| `trust` | 哪些项/模块来自缓存、公理或 native extension | `clean=false` 不一定是错误 |
| `modules` | 本次读到的模块与依赖 | 顺序与 `LibraryChecked` 一致 |
| `elaborated_this_run` | 本次是否重新 elaborate | 热缓存下可以是 `false` |
| `stopped` | 是否在文件结束前停止 | 停止时后续声明计数可能不全 |

把 `verdict`、`trust` 和 `declarations[].kernel_checked` 三个位置对上，就能判断这次 yes 是“新检查出来的”还是“从缓存安装的”。

## 底层机制：从 CLI 到内核

### CLI 入口与命令分发

二进制入口在 `crates/antt-cli/src/lib.rs:5853` 的 `pub fn run(kernel: Option<kernel::Given>) -> ExitCode`，命令分发在 `:5892` 的 `fn command(...)`。`antt check` 的文件检查走 `:728-745` 的 `checked_or_refused`，它调用 `antt_elab::session::try_check_path`。`antt report` 在 `:3588-3610` 的 `report` 中构造 JSON。`antt print` 的命令分支在 `:6319-6340` 左右，核心打印函数是 `:6797-6853` 的 `print_held`。

`print_held` 的注释写得很直接：它从内核的表 `g` 中取项，由 `antt-text` 的核心文本打印器输出，不读 elaborator 的表；`--standalone` 会在前面补上被提到的依赖。也就是说，`antt print` 的输入是“检查完成后的内核表”，不是“源码的 AST”。

### 会话层：文件、库、模块与选项

`antt-elab` 的会话入口在 `crates/antt-elab/src/session/checks.rs`：

- `:20` 的 `try_check_path` 检查一个文件，失败时返回 `SessionRefused`；
- `:944` 的 `check_modules` 检查一组模块，返回 `LibraryChecked`；
- `:2097` 的 `check_file` 和 `:2130` 的 `check_with` 是更底层的入口；
- `:496` 的 `LibraryChecked` 保存每个模块的报告与依赖顺序。

`CheckOptions` 定义在 `crates/antt-elab/src/session/options.rs:52`。与本章关系最大的字段是 `:123` 的 `natives`、`:127-134` 的 `cache` 和 `:150` 的 `cache_below`。`cache` 为 `Some` 时，会话会从缓存目录读取模块检查产物，并在模块成功检查后写回；为 `None` 时既不读也不写。`antt check` 默认开启缓存，`--no-cache` 把它设为 `None`。

模块判定由 `Verdict` 表达，定义在 `crates/antt-elab/src/session/reports.rs:1050-1081`。它区分 `Accepted`、`AcceptedWithAxioms`、`AcceptedWithHoles`、`RejectedUser`、`RejectedElaboratorBug`、`OutOfMemory`、`OutOfStack`、`MemoryLimit`、`StepLimit`、`BodyNotHanded` 和 `NoModule`。这些值决定 CLI 的退出码和报告里的 `verdict`；`antt help check` 给出的退出码语义是 0 接受、1 拒绝、2 调用错误、3 无法判断（达到限制或程序 bug）。

### 阶段与 crate 边界

`docs/elaborator/s1-pipeline.md:25-29` 给出了流水线图：

```text
bytes ─lexer, layout, parser→ concrete tree ─names, operators→ syntax tree ─lowering→ one Tree for each group
Tree + looks ─core→ parts (items, questions) ─wire→ kernel: yes | no | limit
             ╰→ rows, findings, goals, open blanks, notes, hovers ─session→ report
```

同一文件 `:31-41` 把阶段拆成：词法与布局、解析、名字与运算符、核心规则、会话。核心规则一次读一个声明组；它从别的声明得到的信息都通过 `look`，并记录在缓存里。核心把完成的项和问题交给内核；如果声明组被拒绝，整组撤回。

`docs/elaborator/crates.md:10-17` 列出了 crate 关系，`docs/elaborator/s1-pipeline.md:9-16` 给出同样的表。实际数据流是：

- `antt-tree` 在 front end、core、tactics、session 之间传递树、行、任务和发现；
- `antt-values` 保存 elaborator 自己的求值器、转换器、回读器和 wire 字节写出器，并加入 blanks；
- `antt-refiner` 是 elaborator 的核心，把声明组的树变成交给内核的 parts；
- `antt-tactics` 的每个 tactic 是一个从调用任务到项的函数，入口注释在 `crates/antt-tactics/src/lib.rs:4-5`；
- `antt-elab` 驱动 front end 和 session，负责文件、模块、表、缓存、内核选择、消息、报告、格式化和 prelude；
- `antt-bytes` 负责项与名字的字节格式，`antt-formats` 负责 checked file 与 interface 的布局。

注意 `antt-values` 不是内核的替代品。`docs/elaborator/s1-pipeline.md:47-55` 说明它“began as a copy of `antt-judge`”，跟随内核的求值与转换规则，但加上 blanks，并且不把任何东西交给内核之前仍由内核决定。它可以在自己这一层拒绝一个正确的文本，或在 blank 求解上不同，但不能凭自己把一个 ill-typed 项说成 yes。

### 内核边界：字节，而不是 Rust 类型

`docs/elaborator/s1-pipeline.md:7` 写明：这些 crate 对“项是否具有这个类型”都不被信任，只有 session 到内核的 door 和缓存例外；真正决定的是 `antt-judge`，边界是字节。`docs/kernel/judge.md:3-4` 说明 `kernels/judge` 只处理 finished terms，没有 metavariable，不打印项，也不链接 AnTT 的其他 crate。

这条边界有两个直接后果。第一，elaborator 的内部结构可以快速变化，内核只依赖 wire 格式。第二，内核看到的项必须是已经解掉 metavariable 的项；`docs/elaborator/s1-pipeline.md:55` 直接写着“The wire has no blank, so none reaches the kernel.” 这一点在 Ch 23 会展开。

### 缓存与报告

缓存目录由 `ANTT_CACHE_DIR`、`XDG_CACHE_HOME/antt` 或 `~/.cache/antt` 决定；`antt help` 说明缓存按模块保存，文件名为 `<library>.<module>.oantt`，并带有校验和。`antt check` 的摘要会区分“elaborated”和“loaded from the cache”。当模块未变化、依赖未变化且缓存有效时，会话可以跳过 elaborate 和内核检查；`antt report` 的 `trust` 会列出 `elaboration_from_cache` 与 `on_trust`。

`antt report` 的 JSON 由 `crates/antt-cli/src/lib.rs:3588-3610` 的注释定义。每个声明有 `status`、`depends_on`、`kernel`、`kernel_checked`、`reused`、`auxiliary` 等字段。热缓存下 `kernel_checked` 可以是 `false`、`reused` 是 `true`；这不是错误，而是报告在诚实地说明“这次没有重新检查这个声明”。

### `antt-core` 为什么不在同一条链上

`crates/antt-core/src/lib.rs:1-12` 写明：`antt-core` 是一个没有 elaborator 的检查器；它用 proved kernel、new kernel 或两者检查核心文本和已检查文件。`docs/core-checker.md:37` 说它不读项目文件，扩展与公理只能通过命令行选项传入。它链接 `antt-terms`、`antt-bytes`、`antt-text` 和 `kernels/proved` 等，但不链接 elaborator、缓存或 loader。

所以 `antt-core` 不是“重新从源码检查”，而是“拿已经写下的项，从空内核再检查一遍”。它适合验证交付物、缓存目录或 `.core.antt`；它不负责判断源码有没有被正确 elaborate。Ch 25 会把两个内核和 TCB 拆开。

## 对比与取舍

| 路径 | 输入 | 是否 elaborate | 内核 | 主要用途 |
|---|---|---|---|---|
| `antt check src` | 项目与源码 | 是（或从缓存取） | `kernels/judge` | 日常开发检查 |
| `antt check --no-cache src` | 项目与源码 | 总是 | `kernels/judge` | 排除缓存影响 |
| `antt print src/Lib.antt NAME` | 源码/缓存，检查后 | 视缓存而定 | `kernels/judge` | 查看核心项 |
| `antt report src/Lib.antt` | 源码/缓存 | 视缓存而定 | `kernels/judge` | 机器可读诊断 |
| `antt-core CACHE_DIR` | `.oantt`、`.a` 或 `.core.antt` | 否 | `kernels/proved` 默认 | 独立复检 |
| `antt-core --kernel both` | 同上 | 否 | 主内核与 proved | 双内核复检 |

| 选择 | 好处 | 代价 |
|---|---|---|
| 默认开启缓存 | 第二次检查从 0.31 s 降到 0.02 s；大型库可跳过未变化模块 | 缓存完整性成为 yes 的一部分；共享目录要信任写入者 |
| `--no-cache` | 每次重新 elaborate 和检查，便于排查 | 慢；大型项目成本高 |
| `antt print` 从内核表打印 | 打印的是内核真正持有的项 | 不保留表面语法；`elim`、`sealed`、`Sub` 会直接出现 |
| `antt-core` 不链接 elaborator | 第二检查的依赖面更小 | 不检查“源码到项”的翻译；要自己准备输入 |

## 踩雷集锦

1. **错误直觉：`antt print` 读的是 elaborator 的 AST。** 正确认识：`print_held` 从内核表打印核心项，注释明确说它不读 elaborator 的表；所以你会看到 `elim`、`Sub`、`sealed`，而不是源码里的模式匹配。
2. **错误直觉：热缓存下 `antt check` 仍然重新检查了每个内核项。** 正确认识：热缓存输出直接写着“its cached file was not opened, so its 10 kernel item(s) were not checked again”；这次 yes 依赖缓存结论。
3. **错误直觉：`antt report` 的 `verdict: accepted` 等于“刚刚完整检查过”。** 正确认识：报告记录本次会话；缓存复用时 `kernel_checked` 可以是 `false`、`reused` 是 `true`，`trust` 会列出缓存来源。
4. **错误直觉：`antt-core` 是 `antt check` 的一个后端。** 正确认识：`antt-core` 是独立二进制，不链接 elaborator，也不读项目文件；它只检查已经写下的项。
5. **错误直觉：`antt-values` 和内核是同一份代码。** 正确认识：它是内核求值与转换的副本，额外支持 blanks；它可以在自己的层拒绝正确文本，但最终 yes 仍由内核决定。

## 进阶：再往深一层

第一层看调用链，第二层看“谁被信任”。`docs/elaborator/crates.md:5-7` 说这些 crate 不被信任于“项具有这个类型”，但被信任于“声明文本的含义”“缓存记录了一次声明组读过的全部内容”“没有文本能让进程崩溃”。这解释了为什么 `antt-values` 可以有 blanks，而内核不能有。

第二层是缓存的身份。`antt help` 说明缓存文件按模块保存，带校验和，多个进程可以同时使用；不同 executable 共享目录时不会互相复用，因为 `antt` 按 build id 区分。这意味着 `antt report` 里的 `trust` 不是装饰字段，而是把“这次 yes 从哪里来”写清楚。

第三层是 `antt-core` 的输入边界。`docs/core-checker.md:18-25` 说明输入可以是文件夹里的 `.oantt`、`ar` 归档 `.a`、或 `.core.antt`；输入必须按依赖顺序排列；缓存目录里的 `records/` 不会被当成模块。`antt-core` 的 `--show` 只打印定义的陈述和它依赖的东西，不打印 body；`--hashes` 用内容哈希代替打印文本。

## 动手练习

1. 在 `/tmp/antt-agent-f/src/Lib.antt` 里再加一个 `double_zero_two : double (suc zero) ≡ suc (suc zero)`，先跑 `antt check src`，再跑 `ANTT_CACHE_DIR=... antt check src`，对比两次摘要里的 `elaborated` 与 `loaded from the cache`。
2. 运行 `antt report src/Lib.antt > report.json`，用 `jq` 或 Python 找出 `kernel_checked` 为 `false` 的声明，并解释为什么 `trust.on_trust` 里仍有它们。
3. 运行 `ANTT_CACHE_DIR=/tmp/antt-agent-f/cache-doc antt print src/Lib.antt four`，把输出里的 `Sub`、`sealed`、`@unfolding` 分别对应回源码里的哪一行。
4. 运行 `antt check --no-cache src`，确认输出不再出现“loaded from the cache”，并记录耗时变化。
5. 运行 `antt-core --kernel both --show agent_f.four /tmp/antt-agent-f/cache-doc`，观察它是否读取项目文件，以及它打印的 `kernel: new`、`kernel: proved` 两行顺序。

## 本章重点整理

- `antt` 的检查流水线是：项目文件与源码 → `antt-elab` 的 front end/session → `antt-refiner`/`antt-values`/`antt-tactics` → 核心项 → wire 字节 → `kernels/judge` → 会话报告与缓存。
- `antt-cli/src/lib.rs` 的 `run`、`command`、`checked_or_refused`、`report`、`print_held` 是命令行侧的关键入口。
- `antt-elab` 的 `try_check_path`、`check_modules`、`CheckOptions`、`LibraryChecked`、`Verdict` 是会话侧的关键类型。
- `antt print` 从内核表打印 core text；`antt report` 输出本次会话的 JSON；`antt-core` 独立于 elaborator，用 proved/new/both 内核复检已写下的项。
- 缓存默认开启，热缓存会跳过 elaborate 与内核检查；`--no-cache` 关闭这条路径。缓存完整性属于 yes 的信任范围。
- `antt-values` 是内核求值/转换的副本并支持 blanks；它不替代内核，最终判定仍由 `antt-judge` 给出。

## 自我检核

- [ ] 我能画出 `antt check` 从 `antt-cli` 到 `kernels/judge` 的调用链，并说出每一步的输入输出。
- [ ] 我能解释为什么 `antt print` 不读 elaborator 的表，以及为什么输出里会出现 `elim` 和 `sealed`。
- [ ] 我能读懂热缓存摘要里的“not checked again”和 `antt report` 里的 `trust` 字段。
- [ ] 我能说明 `antt-core` 与 `antt check` 的边界：一个不链接 elaborator，一个默认使用缓存。
- [ ] 我知道 `--no-cache` 会改变什么，以及它不会改变什么。
- [ ] 我能把 `Verdict` 的取值与 CLI 退出码 0/1/2/3 对上。

## 延伸阅读

- 读 `docs/elaborator/s1-pipeline.md:1-55`：学习阶段划分、crate 边界和“wire 没有 blank”的约束；前提是已经读过本章的 ASCII 流水线图。
- 读 `docs/elaborator/crates.md:1-41`：学习 `antt-tree`、`antt-values`、`antt-refiner`、`antt-tactics` 各自的职责与链接关系；前提是能区分 elaborator 与内核。
- 读 `docs/core-checker.md:1-75`：学习 `antt-core` 的输入、选项、退出码和“它不说明什么”；前提是已经跑过一次 `antt-core --show`。
- 读 `docs/kernel/judge.md:1-20`：学习主内核的边界、信任项和 no metavariable 的设计；前提是知道内核只接收 finished terms。
- 读 `docs/layout.md:1-45`：学习仓库目录与各 crate 的位置；前提是能在 `/data/rattle/antt` 下定位源码。

→ [Ch 23 — 核心演算与转换](./23-core-calculus-conversion.md)
