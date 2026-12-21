# Ch 25 — 两个内核与 TCB

> **目标**：分清 `kernels/judge` 与 `kernels/proved` 的职责、`antt-core --kernel proved|new|both` 的行为、Lean/Aeneas 证明覆盖的范围与未公开证明，以及缓存、序列化、native extension、Rust 工具链和 `overflow-checks = true` 构成的 TCB；明确“证明覆盖内核规则，不覆盖驱动、内存、大数库、文件重写与 elaborator”。
>
> **环境**：本章使用 `antt 0.0.0`（build `src-84206f36…bid-9a1a274a…`）与 `rustc 1.99.0-nightly (d453bdd8f 2026-08-14)`。示例使用 `/tmp/antt-agent-f` 的 `agent_f` 项目、空缓存目录与 `.core.antt` 文件。

## 为什么需要两个内核

AnTT 有两个内核实现，原因不是“多一个后端更快”，而是把“日常检查”和“可审计的第二次检查”分开。`kernels/judge` 是主内核，`antt check` 的 yes/no 由它决定；它追求速度，包含记忆化、闭包压缩、延迟求值等设备。`kernels/proved` 是第二内核，`antt-core` 默认用它复检已经写下的项；它按一套便于翻译到 Lean 的 Rust 子集编写，并用 Charon/Aeneas 翻译到 Lean，证明其规则在给定前提下不会接受一个没有模型的闭项。

历史背景是：AnTT 在 2026 年 12 月换掉了旧内核与旧 elaborator。旧内核和参考检查器没有公开；公开的是 `kernels/judge`、`kernels/proved`、会话/缓存层和 `antt-core`。仓库里的 `docs/soundness-ledger.md:3` 明确说它描述的是旧内核；`docs/soundness-record.md:9` 也说明该页的“the kernel”指旧内核，并单独列出新内核与 proved kernel 的记录。读 TCB 时不要把旧内核的 invariants 当成新内核的证明。

这条设计带来一个关键边界：**Lean 证明覆盖的是 proved kernel 的规则，不是整个 AnTT 工具链。** 它不覆盖 elaborator、tactic、缓存、序列化、文件重写、驱动、内存分配、`num-bigint`、Rust 工具链或 native extension 的 Rust 实现。后面会逐项拆开。

## 先建立直觉

先把两个内核想成同一个 wire 接口下的两个检查器。`antt check` 把完成项交给主内核；`antt-core` 从空内核开始，把已经写下的项交给 proved kernel、主内核或两者。两个内核接收同一种字节格式，回答 yes/no/limit，但内部实现与信任面不同。

`--kernel both` 不是“两个独立实现的交叉验证可以覆盖一切”。它先让主内核跑一遍，再让 proved kernel 跑一遍；两者都通过才通过。可是 proved kernel 是从主内核移植的，二者可能共享同一处理解；而且 `antt-core` 自己、字节重写、内存分配、`num-bigint` 等仍在两个内核之外。`docs/core-checker.md:63` 直接说：在 `both` 下，一个错误的 yes 需要两个内核同时出错，或者共享部分同时出错。

```
antt check ──▶ kernels/judge（主内核）──▶ verdict / cache
                    │
                    │ 同一 wire 格式
                    ▼
antt-core ──▶ --kernel proved（默认，Lean 证明）
          ├─▶ --kernel new（主内核）
          └─▶ --kernel both（先 new，再 proved）
                    │
                    ▼
          checked items + --show 陈述 + --hashes
```

这张图里，`antt-core` 不链接 elaborator；它读的是已检查文件、缓存目录、归档或 `.core.antt`。因此它检查的是“写下来的项”，不是“源码是否被正确翻译成项”。

## 例子一：用空缓存跑 `antt-core --kernel both`

先在 `/tmp/antt-agent-f` 用空缓存检查项目：

```sh
export PATH="/data/rattle/antt/target/release:$PATH"
source "$HOME/.cargo/env"
cd /tmp/antt-agent-f
mkdir -p cache-fresh
ANTT_CACHE_DIR=/tmp/antt-agent-f/cache-fresh antt check src
```

本机实测输出：

```text
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_f`: 1 module(s), 3 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.32 s
```

缓存目录里会出现模块文件与记录目录：

```text
/tmp/antt-agent-f/cache-fresh/agent_f.oantt
/tmp/antt-agent-f/cache-fresh/judged
/tmp/antt-agent-f/cache-fresh/records/agent_f.decls.oantt
/tmp/antt-agent-f/cache-fresh/records/built-in
/tmp/antt-agent-f/cache-fresh/records/std.Nat.decls.oantt
/tmp/antt-agent-f/cache-fresh/std.Nat.oantt
```

然后运行 `antt-core`：

```sh
antt-core --kernel both --show agent_f.four /tmp/antt-agent-f/cache-fresh
```

本机实测输出：

```text
kernel: new
"/tmp/antt-agent-f/cache-fresh": 8 modules checked; not checked: 0 files with statements alone, 0 second files with the same items; not read: 1 other file, the folder "/tmp/antt-agent-f/cache-fresh/records"
kernel: proved
"/tmp/antt-agent-f/cache-fresh": 8 modules checked; not checked: 0 files with statements alone, 0 second files with the same items; not read: 1 other file, the folder "/tmp/antt-agent-f/cache-fresh/records"
checked: 1166 items
native extensions enabled: none; items that took an answer from native code: 0

data "std.Nat.ℕ" : Type 0 where
  "std.Nat.zero" : "std.Nat.ℕ"
  "std.Nat.suc" : "std.Nat.ℕ" → "std.Nat.ℕ"

"agent_f.four" : "std.Nat.ℕ"
-- it rests on 6 other items; items that took an answer from native code: 0; axioms: none
passed
```

这里有几个可以直接读出的信息：

- `--kernel both` 先打印 `kernel: new`，再打印 `kernel: proved`；两个内核都检查了 8 个模块、1166 个项。
- `not read: 1 other file, the folder ".../records"` 说明 `records/` 是记录包，不是模块输入。
- `--show agent_f.four` 打印了 `std.Nat.ℕ` 的 data 声明和 `agent_f.four` 的陈述，并说明它依赖 6 个其他项、没有 axiom。
- `passed` 是 `antt-core` 的最终成功行；退出码为 0。

`antt-core` 没有读 `antt-project.json`。`docs/core-checker.md:37` 明确说它不读项目文件，native extension 与 axiom 只能通过命令行选项传入。这里没有 native extension 与 axiom，所以不需要额外 flag。

## 例子二：`--hashes` 与核心文本输入

`--hashes` 把 `--show` 要打印的项替换成内容哈希。运行：

```sh
antt-core --kernel both --show agent_f.four --hashes /tmp/antt-agent-f/cache-fresh
```

本机实测输出：

```text
kernel: new
"/tmp/antt-agent-f/cache-fresh": 8 modules checked; not checked: 0 files with statements alone, 0 second files with the same items; not read: 1 other file, the folder "/tmp/antt-agent-f/cache-fresh/records"
kernel: proved
"/tmp/antt-agent-f/cache-fresh": 8 modules checked; not checked: 0 files with statements alone, 0 second files with the same items; not read: 1 other file, the folder "/tmp/antt-agent-f/cache-fresh/records"
checked: 1166 items
native extensions enabled: none; items that took an answer from native code: 0

-- content hash of "std.Nat.ℕ": cc12f6ee7008c01fe4ccb338ad21cb3fc4f88976330f3676dd2ffb83ac99e19f
-- content hash of the statement of "agent_f.four": d769b59eb3d36b0e537fed1d88b7f7624985fac4665989538c1ae344857e7073; 0 level parameters
-- it rests on 6 other items; items that took an answer from native code: 0; axioms: none
passed
```

`docs/core-checker.md:32` 说明 `--hashes` 对定义打印 interface 与 body 的哈希，对 `--show` 的陈述打印 term 的哈希；哈希覆盖项自身的项和按名字引用的其他项，所以要比较所有行。

`antt-core` 还可以直接读 `.core.antt`。先用 `antt print --standalone` 生成一个自包含的核心文件：

```sh
ANTT_CACHE_DIR=/tmp/antt-agent-f/cache-fresh antt print --standalone src/Lib.antt four > /tmp/antt-agent-f/four.core.antt
antt-core --kernel both --show agent_f.four /tmp/antt-agent-f/four.core.antt
```

本机实测输出（节选）：

```text
kernel: new
kernel: proved
checked: 7 items
native extensions enabled: none; items that took an answer from native code: 0

data "std.Nat.ℕ" : Type 0 where
  "std.Nat.zero" : "std.Nat.ℕ"
  "std.Nat.suc" : "std.Nat.ℕ" → "std.Nat.ℕ"

"agent_f.four" : "std.Nat.ℕ"
-- it rests on 6 other items; items that took an answer from native code: 0; axioms: none
passed
```

这次输入只有 7 个项，因为 `--standalone` 已经把 `four` 依赖的 `double` 与 `ℕ` 一起打印出来；`antt-core` 不需要项目文件，也不需要缓存目录。

## 例子三：`antt-core` 的失败与边界

请求一个不存在的定义：

```sh
antt-core --kernel both --show agent_f.missing /tmp/antt-agent-f/cache-fresh
```

本机实测输出：

```text
kernel: new
"/tmp/antt-agent-f/cache-fresh": 8 modules checked; not checked: 0 files with statements alone, 0 second files with the same items; not read: 1 other file, the folder "/tmp/antt-agent-f/cache-fresh/records"
kernel: proved
"/tmp/antt-agent-f/cache-fresh": 8 modules checked; not checked: 0 files with statements alone, 0 second files with the same items; not read: 1 other file, the folder "/tmp/antt-agent-f/cache-fresh/records"
checked: 1166 items
native extensions enabled: none; items that took an answer from native code: 0
antt-core: the inputs have no definition named "agent_f.missing" (--show takes no data type or record)
```

退出码是 1。注意它先完成了两个内核的检查，再报告 `--show` 的名字不存在；`--show` 只接受定义，不接受 data type 或 record。

另一个边界是空输入目录：

```sh
mkdir -p /tmp/antt-agent-f/empty-input
antt-core /tmp/antt-agent-f/empty-input
```

本机实测输出：

```text
"/tmp/antt-agent-f/empty-input": 0 modules checked; not checked: 0 files with statements alone, 0 second files with the same items; not read: 0 other files
checked: 0 items
native extensions enabled: none; items that took an answer from native code: 0
antt-core: the inputs hold no item
```

退出码同样是 1。`docs/core-checker.md:41` 要求 exit 0 时至少有一个项被检查；空输入不满足这个条件。

错误选项则返回 2：

```sh
antt-core --kernel bogus /tmp/antt-agent-f/cache-fresh
```

本机实测输出：

```text
antt-core: --kernel takes proved, new or both, not bogus
```

## 底层机制：两个内核与 proved kernel 的证明

### 主内核 `kernels/judge`

`docs/kernel/judge.md:3-4` 说明 `kernels/judge` 是 finished terms 的内核，决定 `theory.md`、`theory-data.md`、`theory-universe.md` 的理论，带 typed conversion，回答 yes、no 或 limit。它没有 metavariable、不打印项、不链接 AnTT 的其他 crate。`docs/kernel/judge.md:6-13` 列出它的信任项：自身代码、rustc/std、`num-bigint`、`libc` 的地址空间保留、`src/raw.rs` 的 `unsafe`、unwinding 设置、调用方以 trust 加入的项、native extension 的计算、data 声明的派生类型等。

主内核为了速度使用多种设备：`docs/kernel/judge.md:17-25` 列出“equal parts 共享一个字”“flat closures”“later”“put off”“task 自己的列表”等。这些设备都可能改变 verdict，如果实现有错；`docs/kernel/judge.md:19` 说 `tools/cfg/plain-way.toml` 会关闭其中一些，yes/no 不能改变。这说明主内核的“实现设备”与“理论规则”是两层，读 TCB 时要分开。

### 第二内核 `kernels/proved`

`docs/kernel/proved.md:3-4` 说明 `kernels/proved` 与下面三个 crate 是 wire 后面的第二内核；`antt-core` 运行它，`tools/cfg/recheck.toml` 的构建也会在 `antt-judge` 每次 yes 后询问它。Charon 和 Aeneas 把它的规则翻译到 Lean，证明该翻译 sound；证明未公开，保存在树外。

`docs/kernel/proved.md:8-15` 说明“证明了什么”：

- `Main.lean` 在 Lean 的三条公理上；
- 假设翻译后的内核对一个 parts 序列说 yes；
- 取包含所有 items 提到的项与字面量类型的集合，且没有项在 trust 上；
- 该集合按 `Rules/` 的规则 well formed；
- 如果集合没有 axiom、没有缺失 body，则它有模型，并且没有任何 unsealed definition 把类型写成没有 level、parameter、index 或 constructor 的 data type（例如 `⊥`）；
- `bytes_to_verdict` 对会话 frames 的字节给出同样的结论；
- `antt-core` 让内核检查每个保留的 body，再问内核自己的表是否满足前提；`census.rs` 本身没有证明；
- `recheck` 构建不这样做：它把加载的项与承诺的 body 直接交给 proved kernel。

`docs/kernel/proved.md:17-23` 说明“没有证明什么”：

- 不是 `theory.md` 的规则；证明里的规则在一些地方更宽（cumulative universes、drop annotations、sealed constant 等于 definition、多数 former 的单射性是规则），在另一些地方更严；它不证明 `theory.md` 的一致性，也不讲 sealing 与 `antt-judge`；
- 不证明 axiom 下的模型；
- 不证明 live session 或 recheck 构建；
- 不证明“no 是对的”或读取的答案完整；panic、overflow、limit 算 refusal，`antt-core` 会在前两者重新按顺序检查且不通过；
- 不证明 door 的行为如描述；`Session.lean` 与 `Exchanges.lean` 是手写的，描述 `kernels/proved/src/lib.rs` 如何驱动翻译代码。

### 证明的信任基

`docs/kernel/proved.md:25-32` 列出“一个 yes 依赖什么”：

- `kernels/proved` 自身；`knot.rs`；store 的 `raw.rs`、`pool.rs`、`life.rs` 对应 `Refine/Store/Raw.lean`；`antt-proved-wide` 与 `num-bigint` 对应 `Refine/Std.lean`；
- Miri 跑过 store 与小 session，但没有跑过增长的 heap；
- `advice/` 与 store 的 `hint.rs` 中每个函数只依赖参数；`hint.rs` 可能因空间不足而 unwind，并随机选择地址；advice 与 `shelf.rs` 不跨 task 保留树；draft heap 的树不活过 part；lasting heap 与 session 同寿；
- Charon、Aeneas 及其 std 模型（带补丁）、两个驱动脚本、Lean kernel、rustc；
- overflow checks 必须开启；`Kernel::open` 检查四个 crate，但不检查 `num-bigint`；
- statements 本身：`Main`、`Session`、`Exchanges`、`Wire/`、`Rules/`、`Syntax/`、`Model/`，以及从 `Refine/` 取用的 `StoreSpec`、`Store/Inst`、`Door/Abs`、`Data/Wire` 和 `Meta/`。

`kernels/proved/src/lib.rs:184-188` 的 `Kernel::open` 有一个 `assert!`，要求 `OVERFLOW_PANICS` 为真，否则报错“the antt-proved crates were built without overflow checks, which their proof needs”。根 `Cargo.toml:139-142` 设置 `overflow-checks = true`，并说明整数溢出在每次构建里都是 panic，而不是回绕后继续检查。

`docs/kernel/proved.md:32` 还说明：翻译与证明脚本未公开；脚本在每次运行时重新翻译 crate、从零构建证明、检查公理、让 Lean kernel 再检查，并记录检查的和；另一个检查在 crate 或证明改变时失败。也就是说，仓库里公开的是 Rust 实现与文档，不是完整的证明产物与复现脚本。

### `antt-core` 的检查与信任

`crates/antt-core/src/lib.rs:1-12` 说明 `antt-core` 不链接 elaborator；它从空内核检查 `.core.antt`、文件夹里的 `.oantt` 或 `ar` 归档。`crates/antt-core/src/lib.rs:121-124` 解析 `--kernel` 的 `proved`、`new`、`both`；`:137-138` 解析 `--show` 与 `--hashes`；`:518` 的 `run` 是程序入口。

`docs/core-checker.md:39-48` 说明 exit 0 的含义：所有读取的文本与完整文件都被内核检查，且至少有一个项；除了 `--allow-axioms` 指定的项，没有缺少证明的项；没有文件报告 holes、拒绝或跳过的声明、缺失的导入模块；每个 `--show` 的名字都有定义，打印内容完整（大 sealed body 例外）；除非 `--kernel new`，proved kernel 自己的表满足前提，没有 trust、没有缺少 body（允许的 axiom 除外）。最后一行是 `passed`。退出码 1 是拒绝或输入不能按写法接受，2 是调用错误或文件读不了，3 是达到限制。

`docs/core-checker.md:50-57` 说明它不保证什么：

- 不保证项目被接受；被拒绝的模块可能没有文件或只有旧文件；
- 不保证文件来自今天的源码，也不保证项就是源码的意思，也不保证名字的隐私性；
- 不保证被拒绝的文件夹是错的；缓存目录可能留有旧文件，`antt check` 会跳过它们；
- 不保证 `--allow-axioms` 指定的 axiom 陈述符合你的意思；
- 不保证在允许 axiom 上的项有模型；
- 不保证两个看起来相同的名字不同。

`docs/core-checker.md:59-65` 说明 `antt-core` 的信任项：内核、启用的 extension 与 `num-bigint`、`antt-core` 自身、`antt-bytes/src/straight.rs`（把文件字节重写成内核项）、`wire.rs`、`items.rs` 的 tag、`antt-terms/prelude.rs` 中内置定义的名称与数量、`antt-text/door.rs` 中给项编号的两个函数、rustc/std/allocator。打印还依赖 session arena 与表、data 声明派生、`door/write.rs`、core printer 的名称拼写、`digest.rs` 与 `antt-bytes/hash.rs`。在 `both` 下，错误 yes 需要两个内核或共享部分同时出错；proved kernel 从主内核移植，因此在证明沉默的地方可能共享错误。

`docs/core-checker.md:65-69` 说明 parser 不被信任用于 soundness：parser 误读成什么，内核就按什么检查，打印出来的也是这个读法。`Prim` 与启用的 extension 模块是内置 core text；native code 替代某些定义，伪造 `Prim` 可能证明假。只有 proved kernel 会检查 native code 是否遵守这些定义的 law。内置文本与 session 打印之间的一致性由测试保持。

## 对比与取舍

| 维度 | `kernels/judge` | `kernels/proved` |
|---|---|---|
| 角色 | `antt check` 的主内核 | `antt-core` 默认的复检内核 |
| 实现 | 为速度优化，包含多种设备 | 为 Lean 翻译与证明编写 |
| 证明 | 无公开证明 | Lean/Aeneas 证明规则 sound，证明未公开 |
| 检查范围 | 主会话与缓存路径 | 从空内核复检已写下的项 |
| 性能 | 较快 | 长计算上可能较慢 |
| 差异 | 标准 verdict | 检查更多 annotation/law；拒绝 kind 可能不同；step 计数不同 |

| 选项 | 行为 | 适用场景 |
|---|---|---|
| `--kernel proved` | 只用 proved kernel | 默认复检；Linux only |
| `--kernel new` | 只用主内核 | 对照主内核行为；非 Linux 环境 |
| `--kernel both` | 先 new，再 proved；两者都过才过 | 交付前双检；需要输入稳定 |

| TCB 组成 | 是否被 Lean 证明覆盖 | 说明 |
|---|---|---|
| proved kernel 的规则 | 是（在 `Rules/` 前提下） | `docs/kernel/proved.md:8-15` |
| `antt-core` 驱动 | 否 | `census.rs` 未证明；`antt-core` 自身在信任项中 |
| 内存分配与 heap | 否 | `num-bigint`、allocator、heap 增长不在证明内 |
| 字节重写与 wire | 否 | `straight.rs`、`wire.rs`、`items.rs` tags 在信任项中 |
| native extension | 否 | native code 的 law 只由 proved kernel 检查；Rust 实现不在证明内 |
| 文件读取与缓存 | 否 | 缓存完整性、文件读取、旧文件、记录包不在证明内 |
| elaborator / tactic | 否 | `antt-core` 不链接 elaborator；证明不覆盖源码到项的翻译 |

## 踩雷集锦

1. **错误直觉：`kernels/proved` 证明了整个 AnTT 是 sound 的。** 正确认识：证明覆盖 proved kernel 的规则；它不覆盖 `antt-core` 驱动、内存、`num-bigint`、文件重写、缓存、native extension 的 Rust 实现、elaborator 与 tactic。
2. **错误直觉：`--kernel both` 的两个内核是完全独立的实现。** 正确认识：proved kernel 从主内核移植，二者可能共享同一处理解；`docs/core-checker.md:63` 说在证明沉默处可能共享错误。`both` 降低风险，不是数学上的独立证明。
3. **错误直觉：`antt-core` 会读 `antt-project.json`，所以自动继承项目的 axiom 与 native extension。** 正确认识：`docs/core-checker.md:37` 明确说它不读项目文件；axiom 与 native extension 只能通过 `--allow-axioms`、`--allow-native-ext` 传入。
4. **错误直觉：`antt-core` 退出 0 就表示项目源码今天被接受。** 正确认识：exit 0 只表示读到的项通过所选内核；它不保证项目被接受、不保证文件来自今天的源码、不保证缓存目录没有旧文件。
5. **错误直觉：`docs/soundness-ledger.md` 的 I1–I18 是新内核的证明。** 正确认识：该页开头 `:3` 明确说它是旧内核；新内核与 proved kernel 的说明分别在 `docs/kernel/judge.md` 与 `docs/kernel/proved.md`。

## 进阶：再往深一层

### `census.rs` 与“前提是否成立”

`docs/kernel/proved.md:15` 说 `antt-core` 让 proved kernel 检查每个保留的 body，再问内核自己的表是否满足前提；`census.rs` 没有证明。`kernels/proved/src/census.rs:1-57` 实现了 `Census`：统计 `on_trust`、`absent`、`without_a_body`，并沿依赖遍历。`docs/core-checker.md:45` 说除非 `--kernel new`，proved kernel 的表必须持有每个项、没有 trust、除允许的 axiom 外不缺少 body。

这意味着 `antt-core` 的“passed”由两部分组成：内核检查项，以及 `antt-core` 对内核表的 census。前者有 Lean 证明，后者没有；后者是驱动层的一部分，属于 TCB。

### `overflow-checks = true` 与 Rust 工具链

`Cargo.toml:139-142` 的注释说整数溢出必须是 panic，而不是回绕后继续检查；根 `Cargo.toml:134-147` 还设置了 `lto = "fat"`、`codegen-units = 1`、`overflow-checks = true`，并对 `antt-appendvec` 保留 `debug-assertions = true`。`kernels/proved/src/lib.rs:184-188` 的 `Kernel::open` 会检查 proved crates 是否在 overflow checks 下构建。证明假设整数运算不溢出；如果构建关闭 overflow checks，证明的前提就不成立。

`docs/kernel/proved.md:29` 还列出 Charon、Aeneas 及其 std 模型、两个驱动脚本、Lean kernel、rustc；这些都在信任基里。`docs/kernel/proved.md:27` 说明 Miri 覆盖 store 与小 session，但不覆盖增长的 heap；`docs/kernel/proved.md:28` 说明 advice 函数的纯函数性与 heap 生命周期假设。这些都是 Rust 实现与证明之间的边界。

### 原生扩展与 `Prim`

`docs/core-checker.md:67-68` 说明 `Prim` 与启用的 extension 模块是内置 core text；native code 替代某些定义，伪造 `Prim` 可能证明假；只有 proved kernel 检查 native code 是否遵守这些定义的 law。`docs/kernel/judge.md:12` 也说明 `nat`、`char`、`string` 的 native 答案在 `src/native.rs` 中计算，不与 checked body 比较；这属于主内核的信任项。

所以，当项目启用 `nat`、`char`、`string` 时，`antt-core` 需要用 `--allow-native-ext` 显式启用，并把 native extension 的 Rust 实现纳入 TCB。`antt-core` 不读项目文件，因此不会自动知道项目启用了哪些扩展。

### 证明记录与公开范围

`docs/kernel/proved.md:32` 说明翻译脚本与证明脚本未公开；脚本在每次运行时重新翻译、从零构建证明、检查公理、让 Lean kernel 再检查，并记录检查的和。仓库里的 `docs/soundness-record.md` 是攻击记录，不是证明；`docs/soundness-ledger.md` 是旧内核的 invariants。读这些文档时，要区分“证明覆盖”“测试覆盖”“攻击记录”“旧内核历史”四类材料。

`docs/overview.md:9-16` 给出总体定位：AnTT 是 predicative Cartesian cubical type theory，主内核 `kernels/judge` 决定 `antt check`，proved kernel 在 `antt-core` 中复检；转换是 typed 的，测试而非证明检查转换的等价关系与替换稳定性；Rattle 用 AnTT 检查证明。`docs/overview.md:92-114` 把 AnTT 与 Lean、Agda、Verus 并列比较，并提醒“每个系统都出现过 soundness bug”，不要把“证明未公开”误读成“没有 bug”。

## 动手练习

1. 在 `/tmp/antt-agent-f` 用空缓存跑 `antt check src`，再跑 `antt-core --kernel proved`、`--kernel new`、`--kernel both`，比较三者的 `kernel:` 行、检查项数与 `passed`。
2. 运行 `antt-core --kernel both --show agent_f.four --hashes /tmp/antt-agent-f/cache-fresh`，把哈希与 `--show` 的文本输出对照，说明 `--hashes` 替换了哪些行。
3. 运行 `antt-core --kernel both --show agent_f.missing /tmp/antt-agent-f/cache-fresh`，记录退出码与错误行；再运行 `antt-core --kernel bogus`，比较退出码 1 与 2。
4. 用 `antt print --standalone src/Lib.antt four > four.core.antt` 生成核心文件，再用 `antt-core --kernel both --show agent_f.four four.core.antt` 检查，说明为什么检查项数从 1166 变成 7。
5. 阅读 `docs/kernel/proved.md:8-32`，列出“证明覆盖”与“证明不覆盖”各三项，并对应到 `docs/core-checker.md:59-69` 的信任项。

## 本章重点整理

- `kernels/judge` 是 `antt check` 的主内核；`kernels/proved` 是 `antt-core` 默认的复检内核，使用 Charon/Aeneas 翻译到 Lean，证明未公开。
- `antt-core --kernel proved|new|both` 决定用哪个内核；`both` 先跑主内核，再跑 proved kernel，两者都通过才通过。
- `antt-core` 不链接 elaborator，不读项目文件；它读取 `.oantt` 文件夹、`.a` 归档或 `.core.antt`，native extension 与 axiom 通过命令行选项传入。
- Lean 证明覆盖 proved kernel 的规则，不覆盖驱动、内存、`num-bigint`、文件重写、缓存、native extension 的 Rust 实现、elaborator 与 tactic。
- `census.rs` 未证明；`antt-core` 的 passed 由内核检查与驱动层 census 共同组成。
- `overflow-checks = true` 是证明前提；`Kernel::open` 会检查 proved crates 的构建配置。Miri 覆盖有限，Charon/Aeneas/Lean/rustc 都在 TCB 中。
- `docs/soundness-ledger.md` 描述旧内核；`docs/soundness-record.md` 是攻击记录；两者都不能替代 `docs/kernel/proved.md` 的证明范围说明。

## 自我检核

- [ ] 我能说出 `kernels/judge` 与 `kernels/proved` 的分工，以及 `--kernel proved|new|both` 的区别。
- [ ] 我能解释 `antt-core` 为什么不读项目文件，以及 native extension/axiom 如何传入。
- [ ] 我能列出 Lean 证明覆盖的内容与不覆盖的内容，并说明为什么 elaborator 不在证明内。
- [ ] 我能解释 `census.rs` 在 TCB 中的位置，以及 `passed` 由哪两部分组成。
- [ ] 我能说明 `overflow-checks = true`、Miri、Charon/Aeneas、`num-bigint` 各自在 TCB 中的角色。
- [ ] 我能区分 `docs/kernel/proved.md`、`docs/core-checker.md`、`docs/soundness-record.md` 与 `docs/soundness-ledger.md` 的用途。

## 延伸阅读

- 读 `docs/kernel/proved.md:1-55`：学习 proved kernel 的证明范围、未证明项、信任基与和 `antt-judge` 的差异；前提是已经跑过 `antt-core --kernel both`。
- 读 `docs/core-checker.md:1-75`：学习 `antt-core` 的输入、选项、exit 0 含义、不说明什么与信任项；前提是知道 `antt-core` 不链接 elaborator。
- 读 `docs/overview.md:1-16` 与 `:92-124`：学习 AnTT 的整体定位、两个内核与 Rattle 的关系；前提是读过 Ch 1 与 Ch 22。
- 读 `docs/soundness-record.md:1-16` 与 `:817-837`：学习 wrong yes 的定义、旧内核记录与 Lean 对比；前提是能区分攻击记录与证明。
- 读 `kernels/proved/src/lib.rs:181-217` 与 `kernels/proved/src/census.rs:1-57`：学习 `Kernel::open` 的 overflow 检查与 census 的实现；前提是能读 Rust。

→ [Ch 26 — 并行、增量与缓存](./26-parallel-incremental-cache.md)
