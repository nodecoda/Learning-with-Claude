# Ch 0 — 环境、证据闭环与树审计

> **本章目标**：把「我看到的 MLIR 行为」变成一条可复现的证据链：源码来自哪棵树、二进制来自哪个构建、两者是否同一版本、命令的退出码是什么。后面每一章的「实测」都以本章的基线为准。
>
> **基线**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`，`BUILD=/home/ubuntu/llvm/builds/pr-ctpop`，LLVM/MLIR `24.0.0git`，`RelWithDebInfo + assertions + BUILD_SHARED_LIBS`。

## 0.1 为什么需要这个：文档对、行为不对

学 MLIR 最容易踩的坑不是「不懂 API」，而是**证据链断了却不知道**。

你可能遇到这三种情况：

1. 你读的是 `trees/pr-ctpop/mlir/include/mlir/IR/Operation.h`，跑的是 `/usr/bin/mlir-opt`。两者版本不同，文档里的 verifier 行为在旧二进制上根本不存在。
2. 你改了源码，但只跑了 `ninja -C $BUILD mlir-opt` 之外的另一个目标；`mlir-opt` 还是旧的。你以为「修改没生效」，其实是二进制没更新。
3. 你在文档里写「`mlir-opt` 输出 X」，但那条命令的退出码是 1，X 只是错误信息的一部分。后来的人照着跑，得到完全不同的结果。

所以本章不做方言设计，先做**树审计（tree audit）**：把源码 commit、构建源目录、二进制版本、待编边数、运行时库路径这五件事钉死。它们是后面所有实验的地基。

## 0.2 先建立直觉：一条从源码到结论的链

```
 upstream commit
      │  git worktree
      ▼
 trees/pr-ctpop/            ← 你读的源码（本课只读）
      │  cmake -S trees/pr-ctpop/llvm -B builds/pr-ctpop
      ▼
 builds/pr-ctpop/           ← 你跑的二进制与共享库
      │  ninja -C builds/pr-ctpop mlir-opt
      ▼
 $BUILD/bin/mlir-opt        ← 带 RUNPATH 的可执行文件
      │  /tmp/*.mlir + pass pipeline
      ▼
 命令 + stdout/stderr + 退出码 ← 可复现的证据
```

这条链上任何一环没有记录，结论就不可信。注意最后一项：**退出码也是证据**。MLIR 的 verifier 报错、pass 不存在、`FileCheck` 失败，都会让退出码非 0；只粘贴 stdout 会掩盖失败。

本章的所有命令都使用固定变量，避免「我到底跑了哪个 mlir-opt」这种歧义：

```bash
TREE=/home/ubuntu/llvm/trees/pr-ctpop
BUILD=/home/ubuntu/llvm/builds/pr-ctpop
BIN=$BUILD/bin
```

不要把 `mlir-opt` 写成裸命令。裸命令会走 `PATH`；`PATH` 里可能是发行版包、另一个 task 的构建，或者根本找不到。本章后面的实测都写绝对路径。

## 0.3 审计一：源码树与构建是否同一份

先看源码树的状态。以下输出是 2026-11-26 在本机实际运行得到的：

```bash
cd $TREE
git rev-parse HEAD
git status -sb
git log -1 --format='%H %cd %s' --date=iso
```

```text
a7d90aac02d6a9492eb2c5568fa840802d78b2d0
## feat/rvmin-clang-target...origin/feat/rvmin-clang-target
?? labs/
?? llvm/lib/Target/GPUMin/
?? riscv-demo/
a7d90aac02d6a9492eb2c5568fa840802d78b2d0 2026-11-17 23:49:10 +0800 rvmin(56): close the vector tutorial phase
```

三个信息：

- **HEAD 是 `a7d90aac02d6...`**。本课所有行号都以它为准。上游一旦前进，`grep -n` 的行号会漂移；写文档时必须重新确认。
- **工作区没有已跟踪文件的修改**。`git status -sb` 只列出三个未跟踪目录（`labs/`、`llvm/lib/Target/GPUMin/`、`riscv-demo/`），它们不属于 MLIR 源码，也不影响 `mlir-opt`。不要为了「干净」去删它们。
- **分支是 `feat/rvmin-clang-target`**，不是 `upstream/main`。这棵树的 MLIR 代码可能包含该分支的本地改动，所以不能拿 `mlir-opt` 的行为直接代表上游 24.0.0git。

接下来证明构建确实以这棵树为源目录：

```bash
grep '^CMAKE_HOME_DIRECTORY' $BUILD/CMakeCache.txt
```

```text
CMAKE_HOME_DIRECTORY:INTERNAL=/home/ubuntu/llvm/trees/pr-ctpop/llvm
```

这一行比任何口头说明都硬：`builds/pr-ctpop` 的 CMake 源目录就是 `trees/pr-ctpop/llvm`。如果你换了 worktree 却复用旧构建，这里会暴露不一致。

> 注意：`CMAKE_HOME_DIRECTORY` 指向的是 `trees/pr-ctpop/llvm`，不是 worktree 根。这个 clone 没有根 `CMakeLists.txt`，配置入口是 `llvm/CMakeLists.txt`；`-S` 写成 worktree 根会直接失败（`/home/ubuntu/admin/AGENTS.md` 也把这条列为常见坑）。

## 0.4 审计二：二进制的版本字符串

```bash
$BIN/mlir-opt --version
echo "exit=$?"
```

```text
LLVM (http://llvm.org/):
  LLVM version 24.0.0git
  Optimized build with assertions.
exit=0
```

这三行要拆开看：

- `24.0.0git` 是**版本系列**，不是 commit。同一棵树的两个不同 commit 都可能打印 `24.0.0git`。所以 `--version` 只能排除「23.x / 发行版」这类粗粒度错误，不能证明源码与构建同 commit。
- `Optimized build` 表示 `LLVM_IS_DEBUG_BUILD == 0`，不是 `NDEBUG` 一定已定义。
- `with assertions` 表示编译时 `NDEBUG` 未定义，`assert()` 仍然生效。

`mlir-opt` 的 `--version` 输出由 `llvm/lib/Support/CommandLine.cpp` 的版本打印函数生成。源码里这段逻辑是：

```cpp
// llvm/lib/Support/CommandLine.cpp:2686
#if LLVM_IS_DEBUG_BUILD
    OS << "DEBUG build";
#else
    OS << "Optimized build";
#endif
#ifndef NDEBUG
    OS << " with assertions";
#endif
```

（行号已用 `sed -n '2678,2700p'` 现场确认。）它说明「Optimized」和「assertions」是两个独立维度：

| 维度 | 由什么决定 | 影响 |
|---|---|---|
| Optimized vs Debug | `LLVM_IS_DEBUG_BUILD` | 优化级别、调试体验 |
| assertions 开关 | `NDEBUG` 是否定义 | `assert()`、部分内部不变量检查是否执行 |

这棵树是 `RelWithDebInfo + assertions`，所以它同时是「优化过的」和「会断言的」。这不是文字游戏：assertions ON 时，一个违反内部不变量的 IR 可能直接 `abort()`；assertions OFF 的发行版可能继续跑，产生错误结果或未定义行为。你在文档里说的「会崩溃」必须注明构建类型。

### 0.4.1 底层机制：Optimized 与 assertions 如何共存

再看编译参数，确认 `assert` 没有被 `-DNDEBUG` 关掉：

```bash
grep -E '^(CMAKE_BUILD_TYPE|LLVM_ENABLE_ASSERTIONS|BUILD_SHARED_LIBS):' $BUILD/CMakeCache.txt
```

```text
BUILD_SHARED_LIBS:BOOL=ON
CMAKE_BUILD_TYPE:STRING=RelWithDebInfo
LLVM_ENABLE_ASSERTIONS:BOOL=ON
```

以及 `compile_commands.json` 里 `mlir/lib/IR/Operation.cpp` 的实际编译选项（用 Python 读 JSON 后筛出关键 flag）：

```text
-O2 -g -DNDEBUG -UNDEBUG -fno-exceptions
```

`RelWithDebInfo` 先给了 `-DNDEBUG`，LLVM 的 assertions 配置随后用 `-UNDEBUG` 把它取消。**后出现的 `-UNDEBUG` 赢**，所以 `assert` 仍然有效。这个细节解释了为什么「Release 构建」和「assertions ON」可以同时出现在同一句话里。

## 0.5 底层机制：`ninja -n` 与 `PENDING` 的真实含义

最容易被误读的是 `toolset/status.sh` 的 `PENDING` 列。它的实现很短：

```bash
# /home/ubuntu/llvm/toolset/status.sh:7
TARGETS='llc opt llvm-tblgen FileCheck clang count not'
# /home/ubuntu/llvm/toolset/status.sh:17
pend=$(ninja -C "$bld" -n $TARGETS 2>/dev/null | grep -c '^\[' || true)
```

它只对 `llc opt llvm-tblgen FileCheck clang count not` 这组目标做 dry-run，数「还有多少条边要执行」。它**不包含** `mlir-opt`，也不包含 `check-mlir`。所以：

```bash
/home/ubuntu/llvm/toolset/status.sh
```

在本机得到（只摘 pr-ctpop 一行）：

```text
TASK           BRANCH                                   BEHIND/AHEAD BUILD    PENDING
pr-ctpop       feat/rvmin-clang-target                  2135/59      49G      95
```

与此同时：

```bash
ninja -C $BUILD -n mlir-opt
```

```text
ninja: Entering directory `/home/ubuntu/llvm/builds/pr-ctpop'
ninja: no work to do.
```

这不是矛盾。`PENDING=95` 说的是 `status.sh` 选中的那组目标还有 95 条边；`mlir-opt` 这个具体目标已经是最新的。两条命令问的是不同问题：

| 命令 | 问的问题 | 本机结果 |
|---|---|---|
| `toolset/status.sh` 的 PENDING | 默认目标集整体落后多少条边 | 95 |
| `ninja -n mlir-opt` | `mlir-opt` 及其依赖是否要重编 | 0（no work） |
| `ninja -n check-mlir` | 全量 MLIR 回归目标还要多少条边 | 500 |

`ninja -n check-mlir` 的 500 条边来自它要把测试工具、C API 测试、lit 依赖等全部补齐。这个数字和 `mlir-opt` 的 0 也不矛盾：`check-mlir` 是更大的目标集合。

正确用法是：

- 把 `status.sh` 的 `PENDING` 当**烟雾报警器**：非 0 说明「这棵构建整体上有东西没编」，值得进一步查。
- 对你真正要用的二进制，单独跑 `ninja -C $BUILD -n <target>`。0 才是「这个目标不需要重编」。
- 如果你刚改过 MLIR 核心头文件，`mlir-opt` 的 dry-run 应该立刻变成非 0；如果仍是 0，说明你的改动没被依赖图捕获（例如改错了树，或改的是未被引用文件）。

> 本章写作时 `mlir-opt` 的 mtime 是 `2026-11-26 10:16:54`，`libMLIRIR.so.24.0git` 是 `2026-11-15 21:36:18`，而源码 `mlir/lib/IR/Operation.cpp` 是 `2026-11-02 08:18:41`。二进制比源码新，与 `ninja -n` 的结论一致。mtime 只能辅助判断，不能替代依赖图。

## 0.6 最小 pipeline 实测

现在跑一条最小但完整的 pipeline，证明「源码 → 二进制 → IR 行为」这条链是通的。把输入放在 `/tmp`，不碰源码树：

```bash
mkdir -p /tmp/mlir-de-w0
cat > /tmp/mlir-de-w0/pipeline.mlir <<'EOF'
module {
  func.func @f(%a: i32, %b: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %c0 = arith.constant 0 : i32
    %0 = arith.addi %a, %c1 : i32
    %1 = arith.addi %0, %c0 : i32
    %2 = arith.muli %1, %c1 : i32
    return %2 : i32
  }
}
EOF
$BIN/mlir-opt /tmp/mlir-de-w0/pipeline.mlir --canonicalize --cse
echo "exit=$?"
```

真实输出：

```text
module {
  func.func @f(%arg0: i32, %arg1: i32) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.addi %arg0, %c1_i32 : i32
    return %0 : i32
  }
}
exit=0
```

逐条读这个结果：

1. `arith.addi %0, %c0` 被 canonicalize 消掉：加 0 是恒等。
2. `arith.muli %1, %c1` 被 canonicalize 消掉：乘 1 是恒等。
3. `%b`（第二个参数）没有被使用，输出里保留为 `%arg1`，但没有任何操作引用它；canonicalize 不做函数签名裁剪。
4. `--cse` 没有制造额外变化，因为剩下的 IR 没有公共子表达式。

这条实验的价值不在于「canonicalize 会消加 0」（这是常识），而在于它同时验证了：

- `$BIN/mlir-opt` 能解析 `func`/`arith`；
- 两个 pass 在当前构建里注册成功；
- verifier 通过（`mlir-opt` 默认在每个 pass 后验证）；
- 退出码为 0。

如果其中任何一项失败，输出和退出码会一起变。下一节讲怎么把它们保存下来。

## 0.7 如何记录证据：命令 + 输出 + 退出码

不要只复制终端里的一段文字。写一个最小的记录函数，把命令、stdout/stderr、退出码写进同一个文件：

```bash
mkdir -p /tmp/mlir-de-w0/evidence
record() {
  local name=$1; shift
  local dir=/tmp/mlir-de-w0/evidence
  mkdir -p "$dir"
  {
    printf '$ %s\n' "$*"
    "$@"
    printf '[exit] %d\n' "$?"
  } >"$dir/$name.log" 2>&1
}

record version $BIN/mlir-opt --version
cat /tmp/mlir-de-w0/evidence/version.log
```

真实输出：

```text
$ /home/ubuntu/llvm/builds/pr-ctpop/bin/mlir-opt --version
LLVM (http://llvm.org/):
  LLVM version 24.0.0git
  Optimized build with assertions.
[exit] 0
```

这个函数有三个要点：

- **命令用绝对路径**，日志本身就能证明跑的是哪个二进制。
- **`2>&1` 合并 stderr**。MLIR 的诊断大量走 stderr，不合并会丢一半证据。
- **`$?` 紧跟在命令之后**。任何中间命令（包括 `printf`）都会覆盖 `$?`；上面的写法把 `$?` 放在同一个命令组内，才是正确的。

如果你在管道里跑命令，例如 `mlir-opt ... | FileCheck ...`，还要加 `set -o pipefail`；否则 `mlir-opt` 失败、`FileCheck` 成功时，整条管道仍可能返回 0。这是测试脚本里最常见的假阳性。

一个失败命令的记录示例：

```bash
$BIN/mlir-opt --this-pass-does-not-exist
echo "exit=$?"
```

```text
mlir-opt: Unknown command line argument '--this-pass-does-not-exist'.  Try: '/home/ubuntu/llvm/builds/pr-ctpop/bin/mlir-opt --help'
mlir-opt: Did you mean '--time-passes-per-run'?
exit=1
```

这条记录证明了两件事：错误信息在 stderr（所以记录时要合并），以及退出码非 0（所以不能只看「有输出」就认为成功）。

## 0.8 踩雷集锦

### 雷 1：裸 `mlir-opt` 走了 `PATH`

本机当前 shell 里：

```bash
command -v mlir-opt || true
ls /usr/bin/mlir-opt
```

```text
（command -v 无输出）
ls: cannot access '/usr/bin/mlir-opt': No such file or directory
```

也就是说这台机器没有系统级 `mlir-opt`。但这不代表你的环境永远没有：一旦 `PATH` 里出现另一个 LLVM 安装，裸命令就会静默切换版本。`llvm-use pr-ctpop` 会把 `$BUILD/bin` 放到 `PATH` 最前，但它只影响当前 shell；脚本、IDE、CI 都可能有自己的 `PATH`。**教材里的命令一律写 `$BIN/mlir-opt`**。

### 雷 2：把 `PENDING` 当成「`mlir-opt` 过期」

`PENDING=95` 但 `ninja -n mlir-opt` 是 0，这是本章最重要的反例。`status.sh` 只 dry-run 一组固定目标，不包含 MLIR。看到非 0 就先跑：

```bash
ninja -C $BUILD -n mlir-opt
```

再决定要不要重建。不要因为 `PENDING` 非 0 就盲目跑全量 `ninja`，也不要因为 `PENDING` 是 0 就认为所有 MLIR 目标都新。

### 雷 3：`24.0.0git` 被当成 commit

`--version` 打印的是版本系列。两棵不同的树、两个不同 commit、甚至带本地补丁的构建，都可能打印同样的三行。判断「同一份源码」要靠：

```bash
git -C $TREE rev-parse HEAD
grep '^CMAKE_HOME_DIRECTORY' $BUILD/CMakeCache.txt
```

而不是 `--version`。

### 雷 4：只搬走 `bin/mlir-opt`，没搬共享库

这个构建是 `BUILD_SHARED_LIBS=ON`。`mlir-opt` 的 RUNPATH 是：

```bash
readelf -d $BIN/mlir-opt | grep RUNPATH
```

```text
0x000000000000001d (RUNPATH)  Library runpath: [$ORIGIN/../lib:$ORIGIN/../lib/x86_64-unknown-linux-gnu:/home/ubuntu/llvm/builds/pr-ctpop/lib:]
```

`ldd` 也显示它从构建目录解析共享库：

```text
libMLIROptLib.so.24.0git => /home/ubuntu/llvm/builds/pr-ctpop/bin/../lib/libMLIROptLib.so.24.0git
```

`$ORIGIN/../lib` 让「`bin/` 和 `lib/` 一起搬」仍然可用；但 RUNPATH 里还有一条**绝对路径** `/home/ubuntu/llvm/builds/pr-ctpop/lib`。所以：

- 把整个 `builds/pr-ctpop` 目录搬走，二进制通常还能跑（`$ORIGIN` 生效）；
- 只复制 `bin/mlir-opt` 到另一台机器，会失败（**未实测**；按 RUNPATH 可预期找不到 `libMLIROptLib.so`）；
- 删掉 `builds/pr-ctpop/lib` 再跑，会报 `error while loading shared libraries`（**未实测**，没有为写文档删除构建）。

本机实测：把 `mlir-opt` 复制到 `/tmp/mlir-de-w0/mlir-opt-copy` 后仍能运行，因为它还能通过 RUNPATH 的绝对路径找到原构建的 `lib/`。这证明「复制成功」不等于「自包含」。

### 雷 5：把 `Optimized build` 当成 assertions OFF

`Optimized build with assertions` 是一个组合。如果你在文档里写「assertions 构建会 abort」，读者拿发行版 `mlir-opt` 跑同样的 IR，可能得到完全不同的结果。写行为结论时必须带构建类型，例如：

> 在 `RelWithDebInfo + assertions` 的 `builds/pr-ctpop` 上，这条 IR 触发断言。

而不是笼统地说「MLIR 会崩溃」。

### 雷 6：管道吞掉退出码

```bash
$BIN/mlir-opt bad.mlir | FileCheck check.mlir
```

默认 shell 只看 `FileCheck` 的退出码。`mlir-opt` 解析失败时可能输出空内容，`FileCheck` 也可能因为空输入报错，但两者的组合不一定反映真实原因。测试脚本开头写 `set -o pipefail`，或者把每一步的输出和退出码分别记录。

## 0.9 对比与取舍

| 方案 | 适合什么 | 代价 / 风险 | 本章建议 |
|---|---|---|---|
| 发行版 / 预编译 `mlir-opt` | 快速试语法、教学演示 | 版本、assertions、共享库都可能不同；行为不可外推到源码 | 只用于「看一眼」，不用于写「实测」 |
| 本树 `RelWithDebInfo + assertions` | 读源码、验证内部不变量、写教材 | 构建大、断言可能中断实验 | 本课基线，所有实测以此为准 |
| Debug 构建 | 单步调试 pass、看未优化调用栈 | 慢；与优化构建的行为可能不同 | 需要 gdb 时另建，不替代基线 |
| 只看 `status.sh PENDING` | 快速巡检多任务 | 目标集固定，不覆盖 `mlir-opt`/`check-mlir` | 当烟雾报警器，具体目标再 `ninja -n` |
| 只看二进制 mtime | 粗略判断新旧 | 时钟、复制、增量构建都会骗人 | 辅助，不替代 `ninja -n` |

## 0.10 动手练习

1. **复现审计**：在你的 shell 里设置 `TREE`/`BUILD`/`BIN`，依次运行 0.3–0.5 的命令，把输出存到 `/tmp/mlir-de-w0/evidence/audit.log`。要求包含退出码。
2. **解释 PENDING**：运行 `status.sh` 和 `ninja -n mlir-opt`，写一段话解释为什么两个数字可以同时成立。再运行 `ninja -n check-mlir`，比较三个数字。
3. **预测 canonicalize**：把 0.6 的 IR 改成 `%2 = arith.muli %1, %c0`（乘 0），先手写预测输出，再跑命令验证。解释 `arith.muli` 乘 0 在整数溢出语义下是否总能折叠。
4. **制造一次失败**：运行 `$BIN/mlir-opt --this-pass-does-not-exist`，用 0.7 的 `record` 保存，确认日志里有 `[exit] 1`。
5. **检查 RUNPATH**：对 `$BIN/mlir-opt` 和 `/tmp/mlir-de-w0/standalone/bin/standalone-opt` 各跑一次 `readelf -d | grep -E 'RPATH|RUNPATH'`，比较两者的 `$ORIGIN` 与绝对路径。

## 本章重点整理

- 教材必须绑定「同一棵树 + 同一个构建」。`git rev-parse HEAD` 固定源码，`CMAKE_HOME_DIRECTORY` 固定构建的源目录。
- `mlir-opt --version` 只说明版本系列与构建类型，不说明 commit。
- `Optimized build with assertions` = `LLVM_IS_DEBUG_BUILD=0` 且 `NDEBUG` 未定义；本构建的编译行里同时有 `-DNDEBUG -UNDEBUG`。
- `status.sh` 的 `PENDING` 只统计 `llc opt llvm-tblgen FileCheck clang count not`，不统计 `mlir-opt`；具体目标要单独 `ninja -n`。
- 证据的最小单位是「命令 + stdout/stderr + 退出码」；管道要 `set -o pipefail`。
- 共享库构建的二进制依赖 RUNPATH；复制 `bin/` 不等于复制了运行环境。

## 自我检核

- [ ] 我能不看笔记说出：判断「源码与构建同一份」要看哪两条命令？
- [ ] 我能解释为什么 `PENDING=95` 与 `ninja -n mlir-opt` 的 `no work to do` 不矛盾。
- [ ] 我知道 `-DNDEBUG -UNDEBUG` 同时出现时哪个生效，以及它和 `--version` 的哪一行对应。
- [ ] 我能写出一个记录命令、输出、退出码的 shell 函数，并说明为什么要 `2>&1`。
- [ ] 我能解释 `RUNPATH` 里的 `$ORIGIN/../lib` 与绝对路径分别意味着什么。
- [ ] 我不会用 `--version` 的 `24.0.0git` 冒充 commit。
- [ ] 我知道裸 `mlir-opt` 的风险，并能在脚本里坚持用 `$BIN/mlir-opt`。

## 延伸阅读

- `llvm/lib/Support/CommandLine.cpp:2686`：`--version` 的字符串就是这里拼出来的。读完能解释「Optimized」与「assertions」为什么是两个维度。
- `/home/ubuntu/llvm/toolset/status.sh`：只有 20 多行。重点看 `TARGETS` 与 `ninja -n` 那一行，理解 `PENDING` 的边界。
- `/home/ubuntu/admin/AGENTS.md` 第 25 行起：本机 LLVM 工作区的目录布局、构建入口、`llvm-use` 的约定。本章只取与证据链有关的部分。
- [LLVM CMake 文档](https://llvm.org/docs/CMake.html)：`LLVM_ENABLE_ASSERTIONS`、`CMAKE_BUILD_TYPE`、`BUILD_SHARED_LIBS` 的官方说明。
- [MLIR Getting Started](https://mlir.llvm.org/getting_started/)：构建 MLIR 的官方入口；对照本章的 `CMAKE_HOME_DIRECTORY` 与 RUNPATH 一起读。
- [Ninja 手册](https://ninja-build.org/manual.html)：`-n`、`-t query`、`-t deps` 的语义。下一章会大量使用这些工具。

→ 下一章：[Ch 1 — mlir/ 源码地图与库边界](./01-source-map.md)
