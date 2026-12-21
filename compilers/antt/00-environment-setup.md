# Ch 0 — 环境搭建：构建 AnTT 与第一个 `antt check`

> **目标**：在 x86-64 Linux 上从源码构建 `antt` 与 `antt-core`，创建 scratch 项目，跑通 `check`、`info`、`type`、`nf`、`report`、`print`，并用 `antt-core` 做一次复检；知道每个输出和退出码的含义。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM、GCC 15.2.0；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`（`rustc 1.99.0-nightly (d453bdd8f 2026-08-14)`，`cargo 1.99.0-nightly (eb98b54bc 2026-08-11)`）。本机实测；不同 commit 的输出可能不同。

## 为什么需要这个？

AnTT 是 2026 年 12 月公开的研究预览（research preview），没有稳定发行版，也没有 `apt install antt`。成熟证明助手通常有发行包，或用 `elan`、`lake` 这类版本管理器；AnTT 的官方路径是从源码构建，并钉住一个 commit。否则今天能跑通的证明，明天可能因为语法或检查器行为变化而报错。这门课需要两个二进制：

- `antt`：日常写证明用的前端。它解析源码、运行 elaborator（细化器）和 tactic、调用快速内核，并管理缓存。
- `antt-core`：没有 elaborator 的复检器。它读取 `antt` 已检查过的核心项，用 proved kernel（经过证明的内核）再检查一遍，并打印定理陈述和它依赖的公理。Ch 25 会拆开它的信任边界。

对编译器工程师来说，这像搭一个“证明编译器”的工具链：`rustup` 固定 `rustc`/`cargo`，`cargo build` 构建检查器，`antt-project.json` 相当于 `Cargo.toml`，`src/Lib.antt` 相当于 `src/lib.rs`。区别在于，编译器输出可执行文件，AnTT 输出“这个项是否良类型”的判定。官方 README 给出的构建量级是约 15 分钟、9 GiB 内存；先把最小闭环跑通，后面每章都能把代码贴进同一个 scratch 项目里验证。

## 先建立直觉

先不要把 AnTT 想成“数学家的定理证明器”。把它想成一个多阶段编译器：

```
src/Lib.antt
   │  parse + scope + imports（读 antt-project.json 和 mounts）
   ▼
elaborator + tactics
   │  surface syntax -> core terms；解隐式参数；把 ? 变成 goal
   ▼
core terms ──────────────▶ fast kernel（kernels/judge）──▶ verdict / exit status
   │                              │
   │                              ▼
   └──────────────────────────▶ cache（按声明保存）
                                  │
                                  ▼
                         antt-core --show NAME CACHE
                         （proved kernel，无 elaborator）──▶ recheck + 定理陈述 + rests on
```

三个角色的分工：

- **`antt` 是开发循环**：改一行、跑一次 `antt check`，它告诉你哪里类型不对、哪个 hole 还有什么 goal。
- **`antt-core` 是交付前的第二道检查**：它不信任 elaborator 和 tactic 把源码变成项的过程，只检查已经写下来的核心项。它检查同一批项，不是重新从源码推一遍；所以它是“second check”，不是完全独立的实现。
- **`antt-project.json` 是项目清单**：告诉 AnTT 库名、源码目录和挂载的库（例如 `std`）。

Ch 22 会把这个图对应到具体 crate，Ch 25 会讲两个内核的信任边界。

## 环境检查

先记录机器和工具版本；不记录版本，后面遇到差异时无法判断是工具变了还是自己写错了。

```sh
uname -a
grep PRETTY_NAME /etc/os-release
nproc
free -h
gcc --version | head -n 1
git --version
```

本机输出：

```
Linux devpc 7.0.0-48-generic #48-Ubuntu SMP PREEMPT_DYNAMIC Wed Dec  2 13:12:37 UTC 2026 x86_64 GNU/Linux
PRETTY_NAME="Ubuntu 26.04.1 LTS"
8
               total        used        free      shared  buff/cache   available
Mem:            15Gi       2.3Gi       7.0Gi       141Mi       6.2Gi        12Gi
gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0
git version 2.53.0
```

官方 README 要求 x86-64 Linux、`rustup`、一个 C 编译器（用来构建 `mimalloc`），以及约 15 分钟和 9 GiB 内存。本机满足要求。若在内存小于 9 GiB 的容器或 CI 里构建，链接阶段可能被 OOM kill；先确认 `free -h`，再决定是否加 swap 或换机器。

## Step 1 — 取得源码

本课固定到 commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`。为了让这个 commit 可复现，克隆后显式 checkout：

```sh
git clone https://github.com/anthropics/rattle.git
cd rattle
git checkout 3237c1496bb7566637d2bacf51c67d8c984d4e56
cd antt
git rev-parse HEAD
cat rust-toolchain.toml
```

本机输出（节选）：

```
3237c1496bb7566637d2bacf51c67d8c984d4e56
...
channel = "nightly-2026-08-15"
profile = "minimal"
components = ["clippy", "rustfmt"]
```

仓库根目录叫 `rattle`，但 AnTT 的 Cargo workspace 在 `antt/` 下；后面所有 `cargo` 命令都在 `rattle/antt` 里执行。`rust-toolchain.toml` 是 toolchain 契约：`rustup` 在 `antt/` 目录里运行 `cargo` 时会自动读取它，选择 `nightly-2026-08-15`。官方 README 说 stable 可能也能编译，但他们只在 nightly 上测试过；本课固定使用这个 nightly。

## Step 2 — 安装 Rust 并构建

如果你还没有 Rust：

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
source "$HOME/.cargo/env"
```

如果访问 `static.rust-lang.org` 很慢，可在安装 toolchain 前设置 `RUSTUP_DIST_SERVER=https://mirrors.ustc.edu.cn/rust-static` 和 `RUSTUP_UPDATE_ROOT=https://mirrors.ustc.edu.cn/rust-static/rustup`，再运行 `rustup toolchain install nightly-2026-08-15 --profile minimal --component clippy,rustfmt`。本机默认源下载很慢，换 USTC 镜像后完成；镜像只影响下载来源，不改变 AnTT 的源码或检查结果。

构建：

```sh
cd rattle/antt
cargo build --release -p antt -p antt-core
```

本机输出（节选末尾）：

```
   Compiling antt-cli v0.0.0 (/data/rattle/antt/crates/antt-cli)
    Finished `release` profile [optimized] target(s) in 13m 38s
```

确认二进制（`ls -lh target/release/antt target/release/antt-core`）：

```
-rwxrwxr-x 2 ubuntu ubuntu  54M Dec 21 16:01 target/release/antt
-rwxrwxr-x 2 ubuntu ubuntu 6.3M Dec 21 15:49 target/release/antt-core
```

官方 README 给出的量级是约 15 分钟、9 GiB；本机耗时 13m 38s，未单独测峰值内存。`Cargo.toml` 的 `[profile.release]` 设置了 `lto = "fat"`、`codegen-units = 1` 和 `overflow-checks = true`。最后一项是正确性要求：如果整数溢出变成回绕，检查器里的计数器就可能绕回一个“通过”的值，甚至让错误的证明通过。官方 README 明确提醒宿主：链接 AnTT 时必须保持 `overflow-checks = true`。

把二进制目录加进 `PATH`：

```sh
export PATH="/data/rattle/antt/target/release:$PATH"
antt-core --help
```

```
antt-core: usage: antt-core [--kernel proved|new|both] [-j N] [--step-limit N] [--memory-limit SIZE] [--stack-size SIZE] [--arena-nodes N] [--process-memory SIZE] [--allow-native-ext EXT,…] [--allow-axioms NAME,…] [--show NAME]… [--hashes] INPUT…; an INPUT is a file X.core.antt, a folder of .oantt files or an archive X.a; exit status 0 checked, 1 refused, 2 called wrongly or a file could not be read, 3 a limit was met
```

## Step 3 — 创建 scratch 项目

AnTT 不直接检查一个孤立的 `.antt` 文件：文件必须是一个库里的模块。本课使用下面的目录布局：

```
~/antt-scratch/
├── antt-project.json
└── src/
    └── Lib.antt
```

选择 `src/` 子目录，是为了让 `antt check src` 明确检查“本库的所有模块”，而不是把项目目录和所有挂载库一起扫一遍；`antt-core` 复检也需要 `antt check src` 写出本库的 `.oantt`。官方 primer 对最小 scratch 文件也允许 `"src": "."` 加根目录 `Lib.antt`，但本课固定用 `src/` 布局。用 `mkdir -p ~/antt-scratch/src && cd ~/antt-scratch` 建目录，然后写 `antt-project.json`：

```json
{
  "name": "scratch",
  "src": "src",
  "mounts": {
    "std": "/data/rattle/antt/lib"
  }
}
```

- `"name": "scratch"`：库名；`antt-core --show` 的完整名字会用到它。
- `"src": "src"`：源码根目录；`src/Lib.antt` 因此是根模块。
- `"mounts": {"std": "/data/rattle/antt/lib"}`：把 AnTT 自带的标准库挂成 `std`，这样 `from std.Nat ...` 才能找到。官方示例在仓库内用相对路径 `"../../lib"`；这里用绝对路径，避免 scratch 目录和仓库的相对位置变化。

### 先故意写错一次：定义默认不展开

先写一个不带 `unfolding` 的 `src/Lib.antt`：

```antt
from std.Nat use suc, zero, ℕ
from std.Path use refl, ◌≡◌

double : ℕ → ℕ
double zero = zero
double (suc n) = suc (suc (double n))

double_zero : double zero ≡ zero
double_zero = refl
```

运行 `antt check src/Lib.antt`，本机输出（节选）：

```
src/Lib.antt:9:15: TypeMismatch: in `double_zero`: write the line `unfolding double` under the signature, as its one such line: a trial run with it got past this refusal
  `double` does not unfold here: if the body needs it, name it on an `unfolding` line under this declaration's signature ...
  expected type `double 0 ≡ 0`, but this has type `double 0 ≡ double 0`
src/Lib.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes; nothing from the cache (7 imported module(s) elaborated)
exit=1
```

这是本章第一个重要边界：**AnTT 的定义默认是 opaque（不展开）的**。`refl` 的类型是 `double 0 ≡ double 0`，但 `double_zero` 的签名要求 `double 0 ≡ 0`；如果不允许内核展开 `double`，两边就不是定义相等的。错误信息直接给出了修法：在签名下加一行 `unfolding double`。

### 修正后的 `src/Lib.antt`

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

- `from std.Nat use suc, zero, ℕ` / `from std.Path use refl, ◌≡◌`：导入自然数、路径类型 `◌≡◌` 和自反证明 `refl`。AnTT 的相等性是路径类型，不是 Lean 里的 `Eq`；Ch 10 会详细讲。
- `double` 的两条子句做结构递归，终止检查器会接受。`unfolding double` 是声明级的 opt-in，不是全局开关；Ch 9 会讲 `abbrev`、`unfoldable` 和 opaque 的设计动机。
- 允许展开后，`double zero` 归一化到 `zero`，`double_zero = refl` 类型正确。`four = double (suc (suc zero))` 是后面观察正规形的封闭项。

用项目级检查跑一遍：

```sh
antt check src
```

第一次（冷缓存）本机输出：

```
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `scratch`: 1 module(s), 3 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.30 s
exit=0
```

再跑一次，缓存生效（节选）：

```
src/Lib.antt: 3 declaration(s) admitted (unchanged since it was last checked, and nothing that it uses has changed; its cached file was not opened, so its 10 kernel item(s) were not checked again)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.02 s
exit=0
```

`--no-cache` 不读也不写缓存，从源码重新检查：

```sh
antt check --no-cache src/Lib.antt
```

```
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

AnTT 对接受的声明通常保持沉默，只在最后打印计数；不要因为“没输出”就以为命令没跑。

## Step 4 — 用 hole 和五个日常命令工作

### 4.1 hole：先看 goal，再补证明

在 `src/Lib.antt` 末尾加一个还没证明的声明：

```antt
double_one : double (suc zero) ≡ suc (suc zero)
unfolding double
double_one = ?h
```

`?` 是 hole；这里写成 `?h` 是为了让 AnTT 打印 goal block。单独的 `name = ?` 不打印 goal block，`antt check` 会提示你改成 `?h` 或写出 binder（参数绑定，如 `double_one x = ?`）。

```sh
antt check --allow-holes src/Lib.antt
```

本机输出：

```
src/Lib.antt:17:14: goal ?h in `double_one`
    unfolding double
  ⊢ double 1 ≡ 2  (computed: ◌≡◌ {A = ℕ} 2 2)
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 1 with holes (admitted by their signatures: --allow-holes); nothing from the cache (7 imported module(s) elaborated)
exit=0
```

`src/Lib.antt:17:14` 是 hole 的位置；`unfolding double` 是 goal 的上下文；`⊢ double 1 ≡ 2` 是目标类型，`(computed: ◌≡◌ {A = ℕ} 2 2)` 是计算后的形式，`double 1` 归一化为 `2`。

去掉 `--allow-holes`，plain check 会拒绝；本机 summary 是 `3 declaration(s) admitted, 0 rejected, 1 with holes`，`exit=1`。

`--allow-holes` 是**工作模式**，它允许带 hole 的声明按签名先被接纳，方便你继续写依赖它的代码；plain `antt check` 是**收尾模式**，只要还有 hole 就拒绝。不要用 `--allow-holes` 的 exit 0 当作证明完成。

把 hole 填成 `refl`，再跑 plain check：

```antt
double_one : double (suc zero) ≡ suc (suc zero)
unfolding double
double_one = refl
```

```
src/Lib.antt: 4 declaration(s) admitted, 0 rejected, 0 with holes
exit=0
```

### 4.2 `antt info`：这个位置是什么？

`antt info FILE:LINE:COL` 回答“这个位置上的项/名字是什么类型、在哪里定义”。行列都从 1 开始，列按字符数。下面的 hole 输出是在填掉 `double_one` 之前运行的：

```sh
antt info --no-cache src/Lib.antt:17:14
```

本机输出：

```
src/Lib.antt:17:14: hole `?h`
  type:        unfolding double
  type:        ⊢ double 1 ≡ 2  (computed: ◌≡◌ {A = ℕ} 2 2)
```

完整输出还会再打印 `Goal: unfolding double` 和同一条目标类型。

在名字的使用处运行 `antt info --no-cache src/Lib.antt:8:15`，会显示 `definition double`、`type: double : ℕ → ℕ`、`at this use: ℕ → ℕ` 和 `defined at: src/Lib.antt:4:1`。写证明时，它比在源码里来回跳转更快。

### 4.3 `antt type` 与 `antt nf`

```sh
antt type --no-cache src/Lib.antt double
```

```
ℕ → ℕ
```

`antt nf FILE NAME` 打印正规形（normal form）：

```sh
antt nf --no-cache src/Lib.antt four
```

```
suc (suc (suc (suc zero)))
```

`antt nf` 会展开默认不展开的定义；它主要用于观察计算，不代表你在普通检查里也能随便展开。Ch 9 会讲 `unfolding` 和 opaque。

### 4.4 `antt report`：把检查结果看成 JSON

```sh
antt report --no-cache src/Lib.antt | python3 -c 'import json,sys; d=json.load(sys.stdin); print("verdict:", d["verdict"]); print("counters:", {k:d["counters"][k] for k in ("elab_steps","kernel_steps")}); print([(x["name"], x["signature"]) for x in d["declarations"]])'
```

本机输出：

```
verdict: accepted
counters: {'elab_steps': 216, 'kernel_steps': 88}
[('double', 'admitted'), ('double_zero', 'admitted'), ('four', 'admitted'), ('double_one', 'admitted')]
```

JSON 的顶层键包括 `antt`、`caught`、`counters`、`declarations`、`holes`、`modules`、`trust`、`verdict` 等。步骤数会随机器和缓存状态变化；这里只要求你知道去哪里看成本。Ch 21 会详细拆这份报告。

### 4.5 `antt print` 与 `antt-core`：看核心项并复检

```sh
antt print --no-cache src/Lib.antt double
```

本机输出：

```
symbol "scratch.@{double}" ≤ ⊤

"scratch.double.@unfolding" : "std.Nat.ℕ" → "std.Nat.ℕ"
"scratch.double.@unfolding" = let "double.@elim" : "std.Nat.ℕ" → "std.Nat.ℕ" = elim "std.Nat.ℕ" {0} (λ x. "std.Nat.ℕ") "std.Nat.zero" (λ n hn. "std.Nat.suc" ("std.Nat.suc" hn)) in λ x. "double.@elim" x

sealed "scratch.double" : Sub ("std.Nat.ℕ" → "std.Nat.ℕ") [Υ "scratch.@{double}" ↦ "scratch.double.@unfolding"]
```

如果怀疑 elaborator 把你的话理解成了别的命题，就看 `antt print` 打印出来的核心项。这里可以看到 `sealed`、`Sub`、`@unfolding` 等 surface syntax 里没有直接写出的结构；Ch 23–25 会拆开它们。

现在做一次最小复检。先注意一个常见边界：**`antt check src/Lib.antt` 不会给这个文件写出完整 `.oantt`**，所以 `antt-core` 看不到 `scratch.double_zero`。要用项目级检查 `antt check src` 把本库写进缓存：

```sh
export ANTT_CACHE_DIR=$(mktemp -d)
antt check src
antt-core --show scratch.double_zero "$ANTT_CACHE_DIR"
```

本机输出（节选）：

```
"scratch.double_zero" : "std.Path.◌≡◌" {0} "std.Nat.ℕ" ("scratch.double" "std.Nat.zero") "std.Nat.zero"
-- it rests on 8 other items; items that took an answer from native code: 0; axioms: none
passed
exit=0
```

这次缓存检查了 1169 个 item。

`--show` 会打印这个定理的陈述、它传递依赖的定义，以及它依赖的公理（这里没有公理）。`antt-core` 不读 `antt-project.json`；如果项目用了 axioms 或 native extensions，要手动传 `--allow-axioms` / `--allow-native-ext`。Ch 25 会讲为什么这比只看 `antt check` 的 exit 0 更接近“交付前复检”。

## 底层机制：一次 `antt check` 发生了什么？

1. **找项目文件**：从文件所在目录向上找最近的 `antt-project.json`。找不到就是 `NoModule`，exit 2。
2. **解析项目**：读 `name`、`src`、`mounts`、`native-extensions`、`axioms`。`std` 挂载让 `from std.Nat ...` 能解析到 `/data/rattle/antt/lib`。
3. **解析源码与模块头**：`from ... use ...` 决定作用域里有哪些名字；`mod` 行决定子模块关系。
4. **elaborate**：把 surface syntax 变成核心项。隐式参数在这里求解；tactic（Ch 16–19）在这里执行；`?` 变成 goal。
5. **快速内核检查**：`kernels/judge` 对每个核心项做类型检查。它没有 metavariable，也不跑 tactic，只回答“这个项是否良类型”。
6. **缓存与判定**：按声明保存结果；未变化的声明从缓存读取。最后根据是否有拒绝、hole、限制，给出 exit status。

退出码（来自 `docs/primer.md` §2.5 和 `antt help`；本章实测了 0、1、2，3 未在本章触发）：

| 退出码 | 含义 | 你该做什么 |
|---|---|---|
| `0` | 接受（包括带 axioms；带 holes 时仅在 `--allow-holes` 下） | 继续；收尾检查时确认没有用 `--allow-holes` |
| `1` | 拒绝 | 源码里有错或未完成；按错误信息改 |
| `2` | 调用方式错误 | flag 写错、文件读不了、文件不是任何库的模块 |
| `3` | 无法判定 | 碰到 step/memory/stack 限制、`body-not-handed`，或检查器 bug；先看限制和 `antt report` |

### 三种 `antt check` 范围

| 命令 | 检查范围 | 适用场景 | 注意 |
|---|---|---|---|
| `antt check FILE` | 该文件 + 它 `use` 的模块 | 单文件快速迭代 | 不检查未被子模块引用的子模块；`mod` 行本身不会把子模块拉进来 |
| `antt check src` | 本库所有模块 + 被引用到的依赖 | 收尾检查、PR 前 | 依赖中未被引用的模块不查 |
| `antt check DIR` | 项目 + 所有 mounts（包括依赖的数百个模块） | 全项目/CI | 慢，输出多；适合确认整棵依赖树 |

### 实测：`antt check FILE` 漏掉子模块错误

把项目改成 `src/Lib.antt` 里有 `mod Child`，并新建一个有类型错误的 `src/Child.antt`：

```antt
-- src/Lib.antt
mod Child
```

```antt
-- src/Child.antt
from std.Nat use suc, zero
from std.Path use refl, ◌≡◌

bad : zero ≡ suc zero
bad = refl
```

本机运行结果（节选）：

```
$ antt check src/Lib.antt
src/Lib.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes; nothing from the cache (7 imported module(s) elaborated)
exit=0

$ antt check src
src/Child.antt:5:7: TypeMismatch: expected type `◌≡◌ {A = ℕ} 0 1`, but this has type `◌≡◌ {A = ℕ} 0 0` (in `bad`)
...
antt-project.json: 1 library checked together: 2 module(s), 1 with errors, 1 declaration(s) admitted, 1 not, in 0.03 s
exit=1
```

`antt check src/Lib.antt` 的 exit 0 只说明根模块本身没问题；`antt check src` 才会进入 `Child.antt` 并报 `TypeMismatch`。这就是“文件检查”和“目录检查”的边界。

### 缓存与隔离

- 同一个 `--step-limit` 下，未变化的声明会从缓存读取；第二次运行会更快，并显示 `unchanged` 或 `from the cache` 一类的计数。`--no-cache` 不读也不写缓存，从源码重新检查；交付前或怀疑缓存时用。`ANTT_CACHE_DIR` 指定缓存目录；如果它不是绝对路径，AnTT 会退回 `$XDG_CACHE_HOME/antt` 或 `~/.cache/antt`。
- 缓存目录的完整性是 `antt check` 信任的一部分；`antt help` 明确说，能写缓存目录的人会被当作可信来源。共享缓存目录前先确认对方可信。换 `--step-limit` 会触发重新检查；缓存不是“永远有效”。

### `antt` vs `antt-core`

| 维度 | `antt` | `antt-core` |
|---|---|---|
| 主要用途 | 日常写证明、检查源码 | 复检已完成的核心项、审计定理陈述 |
| 前端 | parser + elaborator + tactics | 无 elaborator |
| 内核 | fast kernel（`kernels/judge`） | proved kernel（`kernels/proved`），可切 `--kernel new` / `both`（官方文档列出，本章未实测） |
| 输入 | `.antt` 文件/目录 + `antt-project.json` | `.oantt` 缓存目录、`.core.antt`、`.a` 归档 |
| 读项目文件 | 是 | 否；axioms/native extensions 要手动传 |
| 典型场景 | 改一行、看 goal、跑 tactic | 交付前复检、检查定理陈述与依赖 |

构建方式的取舍：本课默认 `cargo build --release -p antt -p antt-core`，这是官方路径，含 `overflow-checks`；`tools/pgo/build.sh` 在官方文档中称能让 `antt` 检查快一成以上，但构建更久，本章未实测；只装 `antt` 不装 `antt-core` 会失去独立复检器；debug 构建本章未测其检查速度和栈行为，不作为本课基线。

## 踩雷集锦

1. **以为 `antt check src/Lib.antt` 检查了整个库**：它只检查该文件和它 `use` 的模块。`mod Child` 只是声明子模块存在，不会自动把 `Child.antt` 拉进来检查。收尾时用 `antt check src`。
2. **以为裸 `?` 会打印 goal，或把 `--allow-holes` 的 exit 0 当成完成**：裸 `?` 不打印 goal block，写成 `?h` 或带 binder 的 `double_one x = ?`；`--allow-holes` 只让带 hole 的声明按签名先被接纳，plain `antt check` 才会拒绝。
3. **以为 `antt check FILE` 后就能用 `antt-core`，或以为 `antt-core` 会读项目文件**：单文件检查不写 `.oantt`，先用 `antt check src` 写缓存，再运行 `antt-core --show scratch.double_zero "$ANTT_CACHE_DIR"`；`antt-core` 不读 `antt-project.json`，项目用了 `axiom` 或 native extension 时要手动传 `--allow-axioms` / `--allow-native-ext`。
4. **以为 `refl` 对任何定义相等的两边都能直接用**：定义默认 opaque；需要 `unfolding` 行，或 `abbrev` / `unfoldable` 等机制让内核展开。Ch 9 会讲这些取舍。
5. **以为缓存永远可信**：缓存默认开启，`antt` 会按记录的 verdict 信任未变化模块；怀疑缓存或交付前用 `--no-cache` 或空缓存 + `antt-core`。Ch 26 会讲缓存与增量检查。

### 实测：没有项目文件 / 类型不匹配

没有 `antt-project.json` 时运行 `antt check Lib.antt`（节选）：

```
Lib.antt:1:1: NoModule: Lib.antt has no project file, and antt checks a file only as a module of a library. ...
Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes; nothing of it was checked
exit=2
```

`mounts` 路径错误也会在解析项目时得到 `NoModule` 和 exit 2；错误信息会指出是哪个 `antt-project.json`、哪个 mount、读不到什么。

把 `bad : zero ≡ suc zero` 和 `bad = refl` 写进文件后，本机输出（节选）：

```
src/Lib.antt:5:7: TypeMismatch: in `bad`: expected type `◌≡◌ {A = ℕ} 0 1`, but this has type `◌≡◌ {A = ℕ} 0 0`
src/Lib.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; nothing from the cache (7 imported module(s) elaborated)
exit=1
```

## 进阶：再往深一层

- **为什么 release profile 要 `overflow-checks = true`**：AnTT 的检查器里有很多计数器和大小计算；如果溢出回绕，可能把“超出限制”算成“通过”。官方 README 明确要求宿主保持这个设置。改 `Cargo.toml` 或给 `cargo` 传 `RUSTFLAGS` 时，不要把它关掉。
- **`--release` 的 LTO 与 PGO**：`lto = "fat"` 和 `codegen-units = 1` 让构建变慢但运行更快；`tools/pgo/build.sh` 用 profile-guided optimization 再构建一版更快的 `antt`。官方 overview 称“快一成以上”；本课未实测 PGO 的耗时和收益。
- **`./devloop.sh` 与工具链**：`./devloop.sh` 是 AnTT 仓库自己的 gate（fmt、clippy、release 构建、测试、unsafe/Miri），给改 AnTT 源码的人用；只写证明时，缓存位置、step limit、线程数、verdict 规则查 `antt help`，不要从旧博客或记忆里猜。仓库还提供 `antt fmt`、`antt lsp`、`antt tokens`、`antt interface` 等命令；Ch 27 会讲嵌入、native extension 和工具链。
- **`antt-core --kernel both`**：同时用快速内核和 proved kernel 检查同一批输入；`--hashes` 用内容哈希代替打印项，适合比对两次构建是否一致。本章未实测这两个选项，规则见 `docs/core-checker.md`。

## 动手练习

1. **构建并记录基线**：从 `anthropics/rattle` 构建 `antt` 和 `antt-core`，记录 `git rev-parse HEAD`、`rustc --version`、`antt --help` 的第一屏。把输出保存到 `~/antt-scratch/build-baseline.txt`。
2. **写第一个证明**：在 `~/antt-scratch/src/Lib.antt` 里定义 `triple : ℕ → ℕ`，证明 `triple zero ≡ zero`。再用 `antt check src` 确认 exit 0。
3. **走一遍 hole 循环**：加一个 `triple_one : triple (suc zero) ≡ suc (suc (suc zero))`，先用 `?h` + `--allow-holes` 看 goal，再用 `antt info` 查 `triple` 的类型，最后用 `refl` 补完并跑 plain check。
4. **故意弄坏三次**：分别制造（a）缺少 `antt-project.json`、（b）`mounts` 路径错误、（c）类型不匹配。记录错误 kind 和 exit status，确认你能从错误信息定位问题。预期分别是 `NoModule`/exit 2、`NoModule`/exit 2、`TypeMismatch`/exit 1。
5. **做一次复检**：用空缓存运行 `antt check src`，再运行 `antt-core --show scratch.double_zero "$ANTT_CACHE_DIR"` 查看 `double_zero` 的陈述和依赖；把 `--show` 的输出和 `antt print --no-cache src/Lib.antt double_zero` 的输出对比。

验收标准：你能不看笔记说出 `antt` 与 `antt-core` 的分工、三种 check 范围的差异、四个退出码的含义、`unfolding` 为什么必要，以及为什么 `--allow-holes` 的 exit 0 不能当作完成。

## 本章重点整理

- 两个二进制与最小项目：`antt` 是 parser + elaborator + tactics + fast kernel + cache；`antt-core` 是无 elaborator 的 proved-kernel 复检器；最小 scratch 项目 = `antt-project.json` + `src/Lib.antt`，`std` 通过 `mounts` 挂载。
- 定义默认 opaque；`double_zero = refl` 需要 `unfolding double`，否则 `refl` 的类型是 `double 0 ≡ double 0`。
- 日常命令：`antt check --allow-holes` 看 goal，plain `antt check` 收尾，`antt info/type/nf/report/print` 查位置、类型、正规形、成本、核心项。
- 退出码与检查范围：0 接受、1 拒绝、2 调用/模块错误、3 限制或无法判定；`antt check FILE` 不检查未引用的子模块，收尾用 `antt check src` 或 `antt check .`。`antt-core` 读缓存目录而不是项目文件；单文件检查不写 `.oantt`，先用 `antt check src`。
- `overflow-checks = true` 是正确性要求；不要关。

## 自我检核

- [ ] 不看笔记，画出 `src/Lib.antt → elaborator → fast kernel → cache → antt-core` 的数据流，并解释 `antt-project.json` 的 `name`、`src`、`mounts` 各自解决什么问题。
- [ ] 能说出 `antt check FILE`、`antt check src`、`antt check DIR` 的差别，以及为什么 `antt check src/Lib.antt` 可能漏掉子模块错误；能解释 `unfolding double` 为什么必要。
- [ ] 能解释 `--allow-holes` 和 plain `antt check` 的区别，并说出什么时候用哪个。
- [ ] 能说出 exit status 0/1/2/3 的含义。
- [ ] 能解释为什么 release profile 要保持 `overflow-checks = true`，以及 `antt-core` 不读 `antt-project.json` 对 axioms/native extensions 意味着什么。

## 延伸阅读

- **[AnTT README](https://github.com/anthropics/rattle/tree/main/antt)** — 读 `Getting started` 和 `Trusted base`；学官方构建命令、依赖、两个内核的定位和 `antt check` / `antt-core` 的信任边界。前提：本章的环境和基本命令。
- **[AnTT primer](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 §2.1–§2.5（check、hole、goal、错误、退出码）和 §3（`info`/`type`/`nf`）；学本章五个命令的完整规则和边界，后面写证明时当手册查。前提：能跑通 `antt check`。
- **[AnTT overview](https://github.com/anthropics/rattle/blob/main/antt/docs/overview.md)** — 读 `What a verdict rests on` 和 `Beside other systems`；学为什么 AnTT 要两个内核、信任基里有哪些东西、与 Lean/Agda/Verus 的对比。前提：本章的 `antt` / `antt-core` 分工。
- **[Libraries, imports and the build](https://github.com/anthropics/rattle/blob/main/antt/docs/packaging.md)** — 读 §2.2（项目文件、库、`mounts`、模块树）和“No manifest-free mode”一段；学为什么 scratch 文件也要 `antt-project.json`，以及 `src` / `mounts` / `mod` 的精确规则。前提：本章的 scratch 项目。
- **[`antt-core`: a checker with no elaborator](https://github.com/anthropics/rattle/blob/main/antt/docs/core-checker.md)** — 读 `Inputs`、`What exit status 0 says`、`What it trusts`；学 `antt-core` 读什么、不读什么、为什么它不读项目文件。前提：本章的 `antt-core --show` 实验；Ch 25 会再展开。

这一章只把工具链跑通；下一章我们退后一步，看 AnTT 在 Rattle 里的位置、它为什么存在，以及它和 Lean/Agda 的设计取舍。

→ [Ch 1 AnTT 全景：它是什么、为什么存在、边界在哪](./01-antt-overview.md)
