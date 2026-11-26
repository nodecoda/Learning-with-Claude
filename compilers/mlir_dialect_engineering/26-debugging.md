# Ch 26 — 调试：IR dump、-debug-only、gdb、mlir-reduce

> **目标**：把“编译器崩了”拆成四类可操作问题：IR 在哪一步变坏、哪个 pass 触发了它、哪个 C++ 不变量被违反、能否把输入缩到最小。读完你能用 `--mlir-print-ir-*` 定位 pass、用 `-debug-only` 看 pattern 决策、用 gdb 抓 assertion 的真实栈、用崩溃复现器和 `mlir-reduce` 把输入交出去。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（HEAD `a7d90aac02d6`），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`（24.0.0git，assertions ON，RelWithDebInfo）。`qtx-opt` 在 `/tmp/qtx-build/bin/qtx-opt`。实验目录 `/tmp/mlir-de-w8/`。
>
> **前置**：Ch 8（安全修改 IR）、Ch 19（pass pipeline）、Ch 25（测试工程）。本章所有输出都是实际运行得到的；未实测的项会明确标注。

---

## 26.1 为什么需要这个机制

MLIR 的 bug 很少表现为“一行 C++ 写错”。更常见的是：

1. **IR 在某个 pass 之后不合法**：verifier 只在 pass 边界报错，你看到的是“最后一个 pass 失败”，不是“哪个 pass 造成”。
2. **pattern 匹配了不该匹配的 op**：没有崩溃，没有诊断，只是 IR 静默变了；你需要看 greedy driver 的决策日志。
3. **assertion 在一个深层不变量上触发**：栈顶是 `assert`，真正的原因在 10 帧之外；没有调试符号就只能猜。
4. **输入太大**：一个 2 万行的 `.mlir` 触发崩溃，手工删到 20 行要一下午；需要自动化 reducer。

这四类问题对应四套工具，混用会浪费时间：

- `--mlir-print-ir-*` 回答“哪一步”。
- `-debug-only` 回答“为什么这个 pattern/pass 这么做”。
- gdb 回答“哪个 C++ 不变量”。
- reproducer + `mlir-reduce` 回答“最小输入是什么”。

---

## 26.2 先建立直觉：四层可观测性

| 层 | 你看到的东西 | 能回答 | 不能回答 |
|---|---|---|---|
| IR dump | pass 前后的完整 IR | 哪一步引入/删除了 op | 为什么 pattern 没匹配 |
| debug log | `LDBG`/`LLVM_DEBUG` 文本 | 遍历顺序、匹配失败原因 | 内存布局、对象生命周期 |
| gdb | C++ 栈、变量、断点 | 哪个断言、哪个调用者 | 语义上“应该”是什么 |
| reproducer | IR + pipeline 的最小组合 | 如何重放 | 进程内 dialect 加载状态 |

一个实用顺序：**先 dump 定位 pass，再 debug log 定位 pattern，最后 gdb 定位不变量；reproducer 是贯穿全程的“可交接证据”**。

---

## 26.3 IR dump：把 pass 的输入输出变成文件

### 26.3.1 开关从哪来

IR printing 的 flag 定义在 `mlir/lib/Pass/PassManagerOptions.cpp`：

```cpp
// PassManagerOptions.cpp:36-65
PassNameCLParser printBefore{"mlir-print-ir-before", ...};
PassNameCLParser printAfter{"mlir-print-ir-after", ...};
llvm::cl::opt<bool> printBeforeAll{"mlir-print-ir-before-all", ...};
llvm::cl::opt<bool> printAfterAll{"mlir-print-ir-after-all", ...};
llvm::cl::opt<bool> printAfterChange{"mlir-print-ir-after-change", ...};
llvm::cl::opt<bool> printAfterFailure{"mlir-print-ir-after-failure", ...};
llvm::cl::opt<bool> printModuleScope{"mlir-print-ir-module-scope", ...};
llvm::cl::opt<std::string> printTreeDir{"mlir-print-ir-tree-dir", ...};
```

`printBefore`/`printAfter` 接的是 **pass 名字**，不是任意字符串。名字来自 `Pass::lookupPassInfo()`，通常就是 `-canonicalize` 去掉前缀、或 pipeline 里注册的名字。写错名字会直接失败：

```console
$ qtx-opt dump3.mlir --canonicalize --mlir-print-ir-before=canonicalizer
qtx-opt: for the --mlir-print-ir-before option: Cannot find option named 'canonicalizer'!
exit=1
```

所以“没有 dump”通常不是名字写错，而是 pass 根本没在 pipeline 里，或者 dump 输出被重定向到了别处。

### 26.3.2 一次真实的 before/after

用 qtx 的一段 IR，里面有一个会被 canonicalize 折叠掉的 `arith.addi`，以及一个不会被折的 `qtx.quantize`：

```mlir
// dump3.mlir
func.func @f(%arg0: tensor<2x4xf32>, %i: i32) -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> {
  %c0 = arith.constant 0 : i32
  %s = arith.addi %i, %c0 : i32
  %q = qtx.quantize %arg0 {round = #qtx.round<nearest_even>} : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
  return %q : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
}
```

```console
$ /tmp/qtx-build/bin/qtx-opt dump3.mlir --canonicalize \
  --mlir-print-ir-before=canonicalize --mlir-print-ir-after=canonicalize
// -----// IR Dump Before CanonicalizerPass: canonicalize{...} //----- //
module {
  func.func @f(%arg0: tensor<2x4xf32>, %arg1: i32) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> {
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.addi %arg1, %c0_i32 : i32
    %1 = qtx.quantize %arg0 : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
    return %1 : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  }
}

// -----// IR Dump After CanonicalizerPass: canonicalize{...} //----- //
module {
  func.func @f(%arg0: tensor<2x4xf32>, %arg1: i32) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> {
    %0 = qtx.quantize %arg0 : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
    return %0 : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  }
}
```

读法：Before 里 `arith.addi %arg1, %c0` 和 `arith.constant 0` 存在；After 里两者都没了，`qtx.quantize` 保留。你可以据此判断“是 canonicalize 删的”，而不是“后面某个 pass 删的”。

注意打印里 `qtx.quantize` 的 `round` 不见了：这是默认值 `nearest_even` 被省略，`--mlir-print-op-generic` 才能看到 properties。不要把“打印省略”误判成“属性丢了”。

### 26.3.3 module scope 与线程的硬约束

`--mlir-print-ir-module-scope` 让 dump 总是从顶层 op 开始打印，而不是只打印当前 pass 作用的子 op。它和默认多线程**不能同时用**：

```console
$ /tmp/qtx-build/bin/qtx-opt dump3.mlir --canonicalize \
  --mlir-print-ir-after-all --mlir-print-ir-module-scope
<unknown>:0: error: IR print for module scope can't be setup on a pass-manager without disabling multi-threading first.
exit=1
```

源码里这条检查在 `PassManagerOptions.cpp:166-172`：

```cpp
if (options->printModuleScope && pm.getContext()->isMultithreadingEnabled()) {
  emitError(...) << "IR print for module scope can't be setup on a pass-manager "
                     "without disabling multi-threading first.\n";
  return failure();
}
```

原因不是“实现懒”，而是：并行 pass manager 会在不同线程里同时改不同的 op；此时从顶层 module 打印，可能读到正在被另一个线程修改的 IR。加上 `--mlir-disable-threading` 就合法：

```console
$ /tmp/qtx-build/bin/qtx-opt dump3.mlir --canonicalize \
  --mlir-print-ir-after-all --mlir-print-ir-module-scope --mlir-disable-threading
// -----// IR Dump After CanonicalizerPass: canonicalize{...} ('builtin.module' operation) //----- //
module {
  func.func @f(%arg0: tensor<2x4xf32>, %arg1: i32) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> {
    %0 = qtx.quantize %arg0 : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
    return %0 : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  }
}
```

### 26.3.4 大 IR 的打印策略

- `--mlir-print-ir-after-all` 每个 pass 后都打，pipeline 长时会生成几百 MB。
- `--mlir-print-ir-after-change` 只在 IR 变了时打，通常能把输出降一个数量级。
- `--mlir-print-ir-after-failure` 只在 pass 失败时打，适合“跑到最后才报错”的场景。
- `--mlir-print-ir-tree-dir=<dir>` 把每次 dump 写成文件树，适合事后 diff；它和上面几个 flag 一起用。

一个常见工作流：

```console
$ qtx-opt in.mlir --canonicalize --cse --convert-qtx-to-linalg \
  --mlir-print-ir-after-change --mlir-print-ir-tree-dir=/tmp/qtx-ir > /dev/null
$ ls /tmp/qtx-ir
```

（`--mlir-print-ir-tree-dir` 的文件名格式由实现决定；本章未展开实测目录内容，只确认 flag 存在且由 `PassManagerOptions.cpp:61-65` 注册。）

### 26.3.5 底层机制：PassInstrumentation 如何接到 printIR

IR dump 不是 `Pass::runOnOperation()` 里的硬编码，而是一条 instrumentation 链：

1. `PassManagerOptions::addPrinterInstrumentation`（`PassManagerOptions.cpp:92-137`）把 `--mlir-print-ir-*` 翻译成两个谓词 `shouldPrintBeforePass` / `shouldPrintAfterPass`，再调用 `pm.enableIRPrinting(...)`。
2. `PassManager::enableIRPrinting`（`IRPrinting.cpp:370-380`）用 `BasicIRPrinterConfig` 包住谓词；真正创建 `IRPrinterInstrumentation` 并 `addInstrumentation` 的是另一个重载（`IRPrinting.cpp:360-367`）。
3. 每个 pass 执行前后，`OpToOpPassAdaptor::run` 调 `pi->runBeforePass`（`Pass.cpp:603`）和 `pi->runAfterPass`（`Pass.cpp:653`）；失败时走 `runAfterPassFailed`（`Pass.cpp:651`）。`PassInstrumentor` 再逐个回调已注册的 instrumentation（`Pass.cpp:1261-1278`）。
4. `IRPrinterInstrumentation::runBeforePass`（`IRPrinting.cpp:81-94`）先跳过 `OpToOpPassAdaptor` 本身，避免每个嵌套 pipeline 重复打印；然后按配置调用 `printIR`。`printIR`（`IRPrinting.cpp:49-60`）在非 module scope 时用 `flags.useLocalScope()`，在 module scope 时沿 `getParentOp()` 走到顶层再打印。

这个结构解释了三个行为：

- **dump 在 verifier 之后**：`runAfterPass` 在 `verify` 之后调用；verifier 失败则走 `runAfterPassFailed`，所以 `--mlir-print-ir-after-failure` 能看到不合法的 IR。
- **`after-change` 有额外开销**：它用 `OperationFingerPrint` 在 pass 前记录指纹、pass 后比较（`IRPrinting.cpp:42-45`）；指纹要遍历 op 的 regions/attributes，大 IR 上等于多跑一遍结构遍历。
- **自己写的 PassManager 不认这些 flag**：flag 只在 `applyPassManagerCLOptions(pm)`（`PassManagerOptions.cpp:145-175`）里被应用。`mlir-opt`/`qtx-opt` 的 `main` 调了它；你手写 `PassManager` 做实验时如果没调，`--mlir-print-ir-*` 根本不会生效。

---

## 26.4 `-debug-only`：看 pattern 为什么匹配/不匹配

### 26.4.1 编译开关

`-debug` / `-debug-only` 只在**未定义 `NDEBUG`** 的构建里存在：

```cpp
// llvm/include/llvm/Support/Debug.h:37
#ifndef NDEBUG
...
LLVM_ABI extern bool DebugFlag;
```

```cpp
// llvm/include/llvm/Support/Debug.h:74
if (::llvm::DebugFlag && ::llvm::isCurrentDebugType(TYPE, 1)) {
```

release 构建里 `isCurrentDebugType` 被定义成 `false`（同文件 80 行），整个 `LLVM_DEBUG` 块被优化掉。所以“为什么我的 `-debug-only` 没输出”的第一个答案是：**这个二进制不是 assertions 构建**。本环境 `mlir-opt --version` 明确打印 `Optimized build with assertions`，所以可用。

### 26.4.2 pass-manager 的日志

```console
$ /tmp/qtx-build/bin/qtx-opt t.mlir --canonicalize -debug-only=pass-manager
[pass-manager Pass.cpp:1032 1] Starting PassManager run on operation 'module {...}' with 1 passes, verifyPasses=1 pipeline: builtin.module(canonicalize{...})
[pass-manager Pass.cpp:1048 2] Registering dependent dialects for pipeline
[pass-manager Pass.cpp:1053 2] Loading dialect: builtin
[pass-manager Pass.cpp:249 3] Merging adjacent adaptors in pass list
[pass-manager Pass.cpp:306 3] Verifying 1 passes for operation 'builtin.module'
[pass-manager Pass.cpp:320 3] Pass list finalization completed successfully
[pass-manager Pass.cpp:1076 2] Initializing passes with new generation: 1
[pass-manager Pass.cpp:1095 2] Executing pipeline with normal execution
```

每行格式是 `[DEBUG_TYPE 文件:行 级别]`。级别来自代码里的 `LDBG(3)` / `LDBG(2)` / `LDBG(1)`（`Pass.cpp:249`、`:306`、`:1032` 等）。`-debug-only=pass-manager:2` 只看级别 ≤2 的行；`:3` 看全部。这对“pipeline 到底有没有把 pass 加进去”“dependent dialect 有没有注册”非常直接。

### 26.4.3 greedy rewriter 的日志

```console
$ /tmp/qtx-build/bin/qtx-opt dump3.mlir --canonicalize -debug-only=greedy-rewriter
[greedy-rewriter:1] Processing operation : 'func.func'(...)
[greedy-rewriter:1] } -> failure : all patterns failed to match
[greedy-rewriter:1] Processing operation : 'arith.constant'(...)
[greedy-rewriter:1]   %0 = "arith.constant"() <{value = 0 : i32}> : () -> i32
[greedy-rewriter:1] Processing operation : 'arith.addi'(...)
[greedy-rewriter:1]   ** Erase   : 'arith.addi'(...)
[greedy-rewriter:1] } -> success : operation is trivially dead
```

这段输出回答的是“哪个 op 被哪个 pattern 处理、成功还是失败”。`DEBUG_TYPE` 定义在 `mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp:42`，`LLVM_DEBUG` 在 849 行之后。注意它是 worklist 驱动：一个 op 被 erase 后，它的 operands 可能被重新加入 worklist，所以日志顺序不是源码顺序。

---

## 26.5 gdb：抓一个真实 assertion

### 26.5.1 造一个最小可复现

`Block::getTerminator()` 的前提是 block “可能有 terminator”：

```cpp
// mlir/lib/IR/Block.cpp:248-255
Operation *Block::getTerminator() {
  assert(mightHaveTerminator());
  return &back();
}
bool Block::mightHaveTerminator() {
  return !empty() && back().mightHaveTrait<OpTrait::IsTerminator>();
}
```

`ModuleOp` 的 body 是空的，且 module 不是 terminator op，所以 `mightHaveTerminator()` 为 false。写一个 10 行程序：

```cpp
// assert_demo2.cpp
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
using namespace mlir;

int main() {
  MLIRContext ctx;
  OpBuilder b(&ctx);
  auto module = ModuleOp::create(b, b.getUnknownLoc());
  Block &body = module.getBodyRegion().front();
  Operation *term = body.getTerminator(); // asserts: no terminator trait
  return term ? 0 : 1;
}
```

编译（`$B` 是构建目录，`$T` 是源码树）：

```console
$ $B/bin/clang++ -std=c++17 -g -O0 \
  -I$T/llvm/include -I$B/include -I$T/mlir/include -I$B/tools/mlir/include \
  assert_demo2.cpp -L$B/lib -lMLIRIR -lMLIRSupport -lLLVMSupport \
  -Wl,-rpath,$B/lib -o assert_demo2
```

直接跑：

```console
$ ./assert_demo2
assert_demo2: /home/ubuntu/llvm/trees/pr-ctpop/mlir/lib/IR/Block.cpp:250: mlir::Operation* mlir::Block::getTerminator(): Assertion `mightHaveTerminator()' failed.
exit=134
```

### 26.5.2 用 gdb 读栈

```console
$ gdb -q -batch -ex run -ex "bt 8" ./assert_demo2
Program received signal SIGABRT, Aborted.
#5  __assert_fail_base (... assertion=... "mightHaveTerminator()", file=... "/home/ubuntu/llvm/trees/pr-ctpop/mlir/lib/IR/Block.cpp", line=250 ...)
#6  __GI___assert_fail (...) at ./assert/assert.c:103
#7  mlir::Block::getTerminator (this=0x555555587960) at /home/ubuntu/llvm/trees/pr-ctpop/mlir/lib/IR/Block.cpp:250
```

栈顶的 `__pthread_kill` / `abort` / `__assert_fail` 是噪声；真正有信息的是 frame #7：**断言在 `Block::getTerminator` 的第 250 行**。再往上一帧就是调用者 `main`（`assert_demo2.cpp:12`）。这就是“栈顶不是原因，往下找第一个你的代码/被调 API”的读法。

### 26.5.3 常用断点

- **`Operation::create`**：所有 op 创建的最终入口，`mlir/lib/IR/Operation.cpp:33`。模板 `OpBuilder::create<OpTy>` 会内联到 `OpBuilder::create(OperationState&)`（`Builders.cpp:467`），再调用它。断模板函数通常很难设，断这个非模板入口更稳。

```console
$ gdb -q -batch -ex "set breakpoint pending on" \
  -ex "break mlir::Operation::create" -ex run -ex "bt 4" ./assert_demo2
Breakpoint 1, mlir::Operation::create (state=...) at .../mlir/lib/IR/Operation.cpp:33
#0  mlir::Operation::create (state=...) at .../Operation.cpp:33
#1  mlir::OpBuilder::create (this=..., state=...) at .../Builders.cpp:467
#2  mlir::ModuleOp::create (...) at .../BuiltinOps.cpp.inc:285
#3  main () at assert_demo2.cpp:10
```

`set breakpoint pending on` 是必须的：`libMLIRIR.so` 在进程启动后才加载，gdb 启动时还看不到符号。

- **`Operation::erase`**：删除 op 的统一入口，`mlir/lib/IR/Operation.cpp:530`。想抓“谁删了我的 op”，用文件行断点比符号名更稳：

```text
(gdb) break mlir/lib/IR/Operation.cpp:530
(gdb) bt
```

- **`Operation::~Operation`**：`Operation.cpp:175`，析构时检查 `use_empty()`；如果 op 还有用户，会走 `report_fatal_error` 而不是 assert。抓 use-after-free/悬空 use 时断这里，看 `getUsers()`。

一个实战建议：在 gdb 里先 `set print elements 0`、`set max-value-size unlimited`，否则打印 `Operation`/`Value` 时会被截断；再配合 `p op->dump()`（如果当前帧有 `Operation *op`）直接看 IR。

---

## 26.6 `mlir-reduce`：把输入缩到最小

### 26.6.1 先确认工具在不在

**本构建没有 `mlir-reduce`**：

```console
$ ls $BIN | grep mlir
mlir-irdl-to-cpp
mlir-linalg-ods-yaml-gen
mlir-opt
mlir-pdll
mlir-src-sharder
mlir-tblgen
mlir-translate
```

源码和文档都在：`mlir/tools/mlir-reduce/mlir-reduce.cpp`、`mlir/lib/Tools/mlir-reduce/`、`mlir/docs/Tools/mlir-reduce.md`。`mlir/test/CMakeLists.txt:141` 也把 `mlir-reduce` 列进了 `MLIR_TEST_DEPENDS`，所以 `ninja check-mlir` 或 `ninja mlir-reduce` 会构建它；当前构建只构建了工具集，没有跑测试目标。

### 26.6.2 三种 reduction 策略

`mlir/docs/Tools/mlir-reduce.md` 把策略分成三类：

1. **Operation elimination**：直接删 op/函数，只要 interestingness 脚本仍然返回“有趣”。最激进，可能产出不合法 IR，但工具会检查 validity。
2. **Rewrite patterns**：把复杂 op 改写成更简单的形式（例如未知 rank 的 tensor 改成常量 rank）。dialect 可以通过 `DialectReductionPatternInterface` 提供自己的 reduction pattern。
3. **Built-in passes**：调度 Symbol-DCE 之类的 pass 顺手缩小 IR。

调用形式（来自文档，未在本机构建上实测）：

```console
$ mlir-reduce query.mlir -reduction-tree='traversal-mode=0 test=query.sh'
```

`query.sh` 的契约是：**输入一个候选文件，返回 1 表示“仍然有趣”，返回 0 表示“不有趣”**。文档给的例子用 `mlir-opt $1 2>&1 | grep "arith.select"` 判断 op 是否还在：

```bash
#!/bin/bash
mlir-opt $1 2>&1 | grep "arith.select"
if [[ $? -eq 0 ]]; then exit 1; else exit 0; fi
```

注意这里的 `exit 1` 是“有趣”，和 shell 常规的“1=失败”相反。写反了 reducer 会把所有输入都判为不有趣，直接返回原文件。

### 26.6.3 没有 `mlir-reduce` 时的替代

- **崩溃复现器**：`--mlir-pass-pipeline-crash-reproducer` 至少固定 IR + pipeline，见 26.7。
- **`split-input-file` 二分**：把大文件按 `// -----` 切段，逐段跑，先定位到“哪一段触发”。这是手工版 delta debugging，成本低。
- **`--mlir-print-ir-after-failure`**：失败时打印最后一个成功 pass 后的 IR，通常已经比原始输入小很多。
- **删函数/删 op 的脚本**：保留 interestingness 脚本，自己写一个按函数边界删除的循环；不要删到无法 parse，先保证候选仍能过 parser。

---

## 26.7 崩溃复现器：把“这次崩溃”变成文件

### 26.7.1 两个 flag

```cpp
// PassManagerOptions.cpp:23-31
llvm::cl::opt<std::string> reproducerFile{
    "mlir-pass-pipeline-crash-reproducer", ...};
llvm::cl::opt<bool> localReproducer{
    "mlir-pass-pipeline-local-reproducer", ...};
```

`localReproducer` 尝试生成“最小 pipeline”，但它要求关闭多线程：

```console
$ qtx-opt dump.mlir --canonicalize \
  --mlir-pass-pipeline-crash-reproducer=/tmp/x.mlir \
  --mlir-pass-pipeline-local-reproducer
<unknown>:0: error: Local crash reproduction may not be used without disabling mutli-threading first.
exit=1
```

（`mutli-threading` 是上游源码里的拼写，粘贴时不要“修正”。）

### 26.7.2 一次真实的生成

本快照里，`qtx.dequantize` 折叠到 `arith.constant` 时，如果进程没加载 arith dialect，会触发：

```console
$ /tmp/qtx-build/bin/qtx-opt dump.mlir --canonicalize \
  --mlir-pass-pipeline-crash-reproducer=/tmp/mlir-de-w8/repro.mlir
LLVM ERROR: arith.constant created with unregistered dialect. If this is intended, please call allowUnregisteredDialects() on the MLIRContext, or use -allow-unregistered-dialect with the MLIR tool used.
```

生成的 `repro.mlir`：

```mlir
module {
  func.func @f() -> tensor<2x2xf32> {
    %0 = qtx.constant dense<[[1, 2], [3, 4]]> : !qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32>
    %1 = qtx.dequantize %0 : !qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32> -> tensor<2x2xf32>
    return %1 : tensor<2x2xf32>
  }
}

{-#
  external_resources: {
    mlir_reproducer: {
      pipeline: "builtin.module(canonicalize{cse-between-iterations=false    max-iterations=10 max-num-rewrites=-1 region-simplify=normal test-convergence=false top-down=true})",
      disable_threading: false,
      verify_each: true
    }
  }
#-}
```

这份文件把三件事固定下来：**IR、pipeline、线程/verify 配置**。它不固定“进程之前加载过哪些 dialect”。本快照中直接 `qtx-opt repro.mlir` 退出 0，而原始命令仍崩溃；这不是复现器坏了，而是它只承诺“重放 IR+pipeline”，不承诺“重放进程内 dialect 加载状态”。遇到这种差异，把 `getDependentDialects` 补上（Ch 28）比继续调 reproducer 更有效。

---

## 26.8 踩雷集锦

### 雷 1：`--mlir-print-ir-module-scope` 在多线程下直接失败

错误文本是 `IR print for module scope can't be setup on a pass-manager without disabling multi-threading first.`。后果：你以为 flag 拼错了，实际上要加 `--mlir-disable-threading`。反过来说，加了 `--mlir-disable-threading` 后 pass 不再并行，**性能测量不能拿这次运行当基线**。

### 雷 2：`-debug-only` 在 release 构建里“静默消失”

`Debug.h:37` 的 `#ifndef NDEBUG` 决定了 `LLVM_DEBUG` 是否编译进去。release 构建里没有 `-debug`/`-debug-only` 选项，或者有选项但永远不输出。后果：你在 CI 的 release binary 上查不到 pattern 日志，误以为 pass 没跑。先看 `mlir-opt --version` 是否含 `assertions`。

### 雷 3：把 assertion 文本当稳定 API

`Block.cpp:250`、`Matchers.h:93` 这类断言的**文件:行**会随上游改动漂移，消息也可能改。后果：你在脚本里 grep `Block.cpp:250`，下一次 rebase 就失效。正确做法是 grep 断言消息里的语义片段（如 `mightHaveTerminator()`），或用 gdb 看 frame 的函数名。

### 雷 4：`--mlir-print-ir-after-all` 在大 IR 上拖慢到不可用

每个 pass 后都序列化整个 module，2 万函数会生成几百 MB，I/O 时间远大于 pass 本身。后果：你以为编译器慢，其实是打印慢；用 `--mlir-print-ir-after-change` 或 `--mlir-print-ir-tree-dir` 分批落盘。

### 雷 5：pass 名字写错会直接失败

`--mlir-print-ir-before=canonicalizer`（多了 er）不是静默为空，而是：

```text
qtx-opt: for the --mlir-print-ir-before option: Cannot find option named 'canonicalizer'!
```

后果：脚本里拼错名字会以退出码 1 结束，而不是“少打印一段”。反过来，如果命令成功但没有 dump，说明 pass 名字合法但该 pass 没运行；用 `--mlir-print-ir-before-all` 确认 pipeline。

### 雷 6：reproducer 不是“完整进程快照”

如 26.7.2 所示，它保存 IR + pipeline，不保存 dialect 加载状态、环境变量、随机种子。后果：reproducer 在别人机器上不崩，不代表 bug 不存在。交接时同时给出原始命令、`qtx-opt --version` 和 `git rev-parse HEAD`。

---

## 26.9 对比与取舍

| 工具 | 最快用在哪 | 代价 | 什么时候换别的 |
|---|---|---|---|
| `--mlir-print-ir-after-change` | 定位“哪个 pass 改了 IR” | 大 IR 输出仍可能很大 | 只需要失败现场时用 `after-failure` |
| `--mlir-print-ir-module-scope` | 跨 region 看全局 | 必须关多线程 | 只想看当前 op 时不要开 |
| `-debug-only=greedy-rewriter` | pattern 匹配/删除决策 | 日志量大、顺序非源码序 | 看 pass 级流程用 `pass-manager` |
| gdb | 断言、悬空指针、调用链 | 启动慢、需要符号 | 只是 IR 不合法时用 verifier/dump |
| `mlir-reduce` | 大输入自动化缩小 | 需要 interestingness 脚本，可能很慢 | 输入 <100 行时手工删更快 |
| crash reproducer | 交接、回归 | 不保存进程状态 | 需要最小 IR 时配合 reducer |

---

## 26.10 动手练习

1. **定位一个 pass**：给 `dump3.mlir` 加上 `--cse`，用 `--mlir-print-ir-before-all --mlir-print-ir-after-all` 找出 CSE 前后的差异，并解释为什么 `qtx.quantize` 没被 CSE 掉（提示：两个 op 的 operands 不同，或只有一个）。
2. **读一次 debug log**：用 `-debug-only=pass-manager:3` 跑 `--canonicalize`，标出“加载 dialect”“初始化 pass”“执行 pipeline”三类行，并说明哪一行能证明 dependent dialect 已注册。
3. **gdb 抓一次 erase**：写一个 C++ 小程序，创建一个 op 后调用 `erase()`，在 `Operation::erase`（`Operation.cpp:530`）下断点，打印 `getBlock()` 和 `use_empty()`。如果 op 还有用户，观察 `~Operation` 的 `report_fatal_error`。
4. **生成并审查 reproducer**：对任意一个会失败的 qtx 命令加 `--mlir-pass-pipeline-crash-reproducer`，检查文件里的 pipeline 是否包含 `verify_each`、`disable_threading`；再手动改一个 pass 选项，确认它能重放。
5. **设计 interestingness 脚本**：为“qtx IR 里出现 `qtx.matmul` 且 scale 为 0.125”写一个 shell 脚本，返回 1/0。不要运行 `mlir-reduce`（本构建没有），只验证脚本在正例/负例上的返回值。

---

## 26.11 本章重点整理

- IR dump 的 flag 在 `PassManagerOptions.cpp:36-65`；`before/after` 接 pass 名字，名字写错会在选项解析阶段直接报错。
- `--mlir-print-ir-module-scope` 必须配合 `--mlir-disable-threading`，否则 `PassManagerOptions.cpp:166` 直接报错。
- `-debug-only` 只在 assertions 构建存在；`LDBG(level)` 的级别可以用 `type:level` 过滤。
- gdb 读栈时跳过 `abort`/`__assert_fail`，找第一个 MLIR frame；断 `Operation::create`（`Operation.cpp:33`）比断模板 `OpBuilder::create` 稳。
- `mlir-reduce` 不在本构建里；源码和文档在 `mlir/tools/mlir-reduce/`、`mlir/docs/Tools/mlir-reduce.md`，`check-mlir` 会构建它。
- crash reproducer 固定 IR + pipeline，不固定进程状态；遇到“reproducer 不崩”先查 dialect 加载。
- 大 IR 用 `after-change` / `after-failure` / `tree-dir`，不要无脑 `after-all`。

---

## 26.12 自我检核

- [ ] 我能说出 `--mlir-print-ir-before` 的参数是 pass 名还是任意字符串，以及写错时的表现。
- [ ] 我能解释 module scope 为什么要求关多线程，并能复现那条错误。
- [ ] 我知道 `-debug-only` 为什么在 release 构建里没有输出。
- [ ] 我能从一段 gdb backtrace 里找到第一个 MLIR frame，而不是停在 `abort`。
- [ ] 我知道 `Operation::create` 和 `Operation::erase` 的源码位置，以及为什么断前者比断模板更稳。
- [ ] 我能说出 crash reproducer 保存了什么、没保存什么。
- [ ] 我知道本机构建为什么没有 `mlir-reduce`，以及没有它时的三种替代。
- [ ] 我能为一个大 IR 选择 `after-change` 而不是 `after-all`，并说明理由。

---

## 26.13 延伸阅读

- **`mlir/lib/Pass/PassManagerOptions.cpp`**：读 23–65 行的 reproducer/printing flag、166–172 行的线程检查。本章所有 dump 行为的源码依据。
- **`mlir/include/mlir/IR/Diagnostics.h`**：诊断的 location、note、`InFlightDiagnostic` 生命周期；理解为什么 verifier 的错误能锚到具体字符。
- **`llvm/include/llvm/Support/Debug.h`**：37 行的 `#ifndef NDEBUG`、74 行的 `LLVM_DEBUG` 展开；`-debug-only` 的编译期边界都在这里。
- **`mlir/lib/IR/Block.cpp:248-255`**：`getTerminator` 与 `mightHaveTerminator` 的真实实现；本章 assertion 实验的根因。
- **`mlir/docs/Tools/mlir-reduce.md`**：reduction tree、interestingness 脚本、三种策略和自定义 dialect reduction pattern 的官方说明。
- **[LLVM bugpoint 文档](https://llvm.org/docs/CommandGuide/bugpoint.html)**：reducer 的通用设计（interestingness、delta debugging），对照 `mlir-reduce` 读。
- **`mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp`**：42 行的 `DEBUG_TYPE`、849 行之后的 `LLVM_DEBUG`；理解 pattern 日志的顺序为什么不是源码顺序。

---

→ 下一章：[Ch 27 — 性能与规模：编译时间、pipeline、内存](./27-performance-and-scale.md)
