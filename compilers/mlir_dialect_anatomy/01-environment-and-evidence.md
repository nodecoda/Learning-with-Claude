# Ch 01 环境、工具链与可复现实验

> **目标**：把本课的证据链钉死。学完本章，你知道每个 `实测` 输出从哪来、源码坐标怎么查、lit 单测怎么跑、实验文件怎么组织；换一台机器也能复现同样的结论。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`，2026-11-20），构建 `/home/ubuntu/llvm/builds/pr-ctpop`，x86-64 Linux。

## 为什么需要这个？

教材里的“实测”如果不是你可复现的，就只是故事。MLIR 的坑一半在版本，一半在构建配置：

- **版本**：同一个 op，23.x 和 24.x 的 verifier、interface、lowering 可能不同。行号更是每次提交都会漂。
- **构建**：release 构建和 assertions 构建的行为不一样。很多内部不变量只有 `assert` 才检查；没有 assertions，你会把“没报错”当成“正确”。
- **工具**：`mlir-opt`、`mlir-translate`、`mlir-tblgen`、`llvm-lit` 各管一段。用错工具，会得出错误结论。

本章把这些变量固定下来。后面每章的实验都按同一套协议跑。

## 工具链地图

先确认你手里有什么：

```bash
export LLVM_HOME=/home/ubuntu/llvm
export LLVM_SRC=$LLVM_HOME/llvm-project
export MLIR_SRC=$LLVM_SRC/mlir
export BUILD=$LLVM_HOME/builds/pr-ctpop
export MLIR=$BUILD/bin

"$MLIR/mlir-opt" --version
```

```text
LLVM (http://llvm.org/):
  LLVM version 24.0.0git
  Optimized build with assertions.
```

| 工具 | 路径 | 用途 | 本课用在哪 |
|---|---|---|---|
| `mlir-opt` | `$MLIR/mlir-opt` | parse、verify、跑 pass、打印 IR | 几乎所有章节 |
| `mlir-translate` | `$MLIR/mlir-translate` | MLIR ↔ LLVM IR | Part 5、Part 6 |
| `mlir-tblgen` | `$MLIR/mlir-tblgen` | 从 `.td` 生成 ODS 代码 | 读 ODS 生成物时 |
| `mlir-runner` | `$MLIR/mlir-runner` | 执行带 `main` 的 MLIR | Final、练习 E |
| `mlir-reduce` | `$MLIR/mlir-reduce` | 最小化崩溃/错误输入 | 调试章节 |
| `llvm-lit` | `$BUILD/bin/llvm-lit` | 跑 lit 测试 | 本章、每章验证 |
| `FileCheck` | `$BUILD/bin/FileCheck` | 检查 lit 输出 | 读测试时 |
| `llc` | `$BUILD/bin/llc` | LLVM IR → 汇编/目标文件 | Part 5 之后 |

确认版本和方言数：

```bash
"$MLIR/mlir-opt" --show-dialects | sed 's/^Available Dialects: //' | tr ',' '\n' | wc -l
# 50
```

本机注册了 **50 个方言**。这个数字本身不重要，重要的是：你知道哪些是主线、哪些是卫星、哪些是出口。Part 0 之后你会有一张自己的分层表。

## 源码树布局

MLIR 的源码布局有一条很稳定的规律：**每个方言都有“声明 / 实现 / 变换 / 测试”四块**。

```text
mlir/
├── include/mlir/
│   ├── IR/                         # 核心 IR：Operation/Block/Region/Type/Attribute
│   ├── Interfaces/                 # 跨方言接口：Tiling、DestinationStyle、LoopLike...
│   ├── Dialect/<X>/IR/             # 方言声明：*Ops.td、*Types.td、*Interfaces.td
│   └── Conversion/                 # lowering 的公共接口与工具
├── lib/
│   ├── IR/                         # 核心 IR 实现
│   ├── Dialect/<X>/IR/             # verifier、parser/printer、fold、canonicalization
│   ├── Dialect/<X>/Transforms/     # 方言自己的 pass
│   ├── Conversion/<X>To<Y>/        # lowering 实现
│   └── Transforms/                 # 跨方言的通用 pass
└── test/
    ├── Dialect/<X>/                # 方言 lit 测试（含 invalid.mlir）
    ├── Conversion/<X>To<Y>/        # lowering lit 测试
    └── Transforms/                 # 通用 pass 测试
```

以 `tensor` 为例：

```bash
ls "$MLIR_SRC/include/mlir/Dialect/Tensor/IR"
```

```text
CMakeLists.txt
Tensor.h
TensorBase.td
TensorDialect.h
TensorInferTypeOpInterfaceImpl.h
TensorOps.td
TensorTilingInterfaceImpl.h
ValueBoundsOpInterfaceImpl.h
```

```bash
ls "$MLIR_SRC/lib/Dialect/Tensor/IR"
```

```text
CMakeLists.txt
TensorDialect.cpp
TensorInferTypeOpInterfaceImpl.cpp
TensorOps.cpp
TensorTilingInterfaceImpl.cpp
ValueBoundsOpInterfaceImpl.cpp
```

这四个文件的角色：

| 文件 | 角色 | 你要找什么 |
|---|---|---|
| `TensorOps.td` | ODS 声明 | op 的 operands/results、trait、assemblyFormat、summary |
| `TensorOps.cpp` | 实现 | `verify()`、`fold()`、`getCanonicalizationPatterns()`、parser/printer |
| `TensorTilingInterfaceImpl.cpp` | 接口实现 | `getIterationDomain`、`getTiledImplementation` |
| `test/Dialect/Tensor/invalid.mlir` | 负控 | 每条 `expected-error` 都是一条契约 |

再看 `linalg`，它多了几个文件：

```bash
ls "$MLIR_SRC/include/mlir/Dialect/Linalg/IR"
```

```text
LinalgInterfaces.td
LinalgNamedStructuredOps.yaml
LinalgOps.td
LinalgStructuredOps.td
RelayoutOpInterface.td
...
```

`LinalgStructuredOps.td` 是 structured op 的基类与 named op；`LinalgNamedStructuredOps.yaml` 是 named op 的“生成源”；`LinalgInterfaces.td` 是 `LinalgOp` 等接口。这个布局会在 Part 2 反复出现。

## 以 `tensor.empty` 为例：源码坐标怎么找

先找 ODS：

```bash
grep -n 'def Tensor_EmptyOp' "$MLIR_SRC/include/mlir/Dialect/Tensor/IR/TensorOps.td"
# 264:def Tensor_EmptyOp : Tensor_Op<"empty",
```

再找 verifier：

```bash
grep -n 'EmptyOp::verify' "$MLIR_SRC/lib/Dialect/Tensor/IR/TensorOps.cpp"
# 1103:LogicalResult EmptyOp::verify() {
```

再找 canonicalization：

```bash
grep -n 'EmptyOp::getCanonicalizationPatterns' "$MLIR_SRC/lib/Dialect/Tensor/IR/TensorOps.cpp"
# 1270:void EmptyOp::getCanonicalizationPatterns(RewritePatternSet &results,
```

三条命令，三个坐标。教材里的 `源码依据` 就是这么来的，不是背下来的。

再确认 op 的 trait：

```bash
sed -n '264,268p' "$MLIR_SRC/include/mlir/Dialect/Tensor/IR/TensorOps.td"
```

```tablegen
def Tensor_EmptyOp : Tensor_Op<"empty",
    [Pure,
     DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, [
       "reifyResultShapes"]>]> {
```

这段声明告诉你：`Pure`、实现 `ReifyRankedShapedTypeOpInterface`。第 4 刀（interface）和第 5 刀（fold）都从这里出发。

## 实验目录与复现协议

不要在 repo 根目录堆实验文件。用一个临时目录，按章分：

```bash
mkdir -p /tmp/mlir-anatomy/ch01
cd /tmp/mlir-anatomy/ch01
```

每个实验三件套：

```text
ch01/
├── 01-roundtrip.mlir       # 输入
├── 01-roundtrip.sh         # 命令（可重复执行）
└── 01-roundtrip.out        # 期望输出（可选，用 diff 比较）
```

`run.sh` 的写法：

```bash
#!/usr/bin/env bash
set -euo pipefail
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" "$1"
```

协议：

1. **一个实验一个文件**：`NN-<name>.mlir`，不要把所有例子塞进一个大文件。
2. **命令写进脚本**：教材里的命令能直接复制，不靠“我当时敲的是……”。
3. **错误也保存**：verifier 报错是负控证据，`2> NN-<name>.err`。
4. **不污染 repo**：实验在 `/tmp/mlir-anatomy/`，章节只引用命令和输出。
5. **版本写进笔记**：每条 `实测` 标注 `24.0.0git @ 7c7a9072f736`。

## 五种验证手段

不同的问题，用不同的手段：

| 手段 | 命令 | 证明什么 | 不证明什么 |
|---|---|---|---|
| **round-trip** | `mlir-opt file.mlir` | parse/print 稳定，custom syntax 合法 | 语义正确 |
| **verifier** | `mlir-opt invalid.mlir` | 契约被违反时会报错 | 合法 IR 的语义正确 |
| **pass 输出** | `mlir-opt --pass file.mlir` | 变换产生了什么 IR | 变换本身正确 |
| **lit** | `llvm-lit test.mlir` | 回归：输出匹配 `CHECK` | 没覆盖的路径 |
| **translate** | `mlir-translate --mlir-to-llvmir` | 能翻到 LLVM IR | ABI 正确、能运行 |
| **execute** | `mlir-runner` / `lli` | 运行时行为 | 所有输入都正确 |

一条实用原则：**教材里的每个“为什么”至少要有一种手段支撑；每个“结果”至少要有两种手段交叉验证。** 比如“tiling 后语义不变”，既要看 pass 输出（IR 形状），也要跑 lit 或执行（结果）。

## lit 怎么跑

`llvm-lit` 要在**构建树**里跑，不要在源码树里直接跑：

```bash
cd /home/ubuntu/llvm/builds/pr-ctpop
./bin/llvm-lit -v tools/mlir/test/Dialect/Tensor/invalid.mlir
```

```text
-- Testing: 1 tests, 1 workers --
PASS: MLIR :: Dialect/Tensor/invalid.mlir (1 of 1)

Testing Time: 0.26s

Total Discovered Tests: 1
  Passed: 1 (100.00%)
```

三个细节：

- `tools/mlir/test/` 是构建树里的测试目录，里面有 `lit.site.cfg.py`，它告诉 lit 用哪个 `mlir-opt`、哪些 substitutions。
- `-v` 会打印失败时的完整命令和输出；调试时一定加。
- 跑整个方言：`./bin/llvm-lit -v tools/mlir/test/Dialect/Tensor`；跑全量：`ninja check-mlir`（慢）。

读一个 lit 测试，重点看三样：

```mlir
// RUN: mlir-opt %s -canonicalize | FileCheck %s
// CHECK-LABEL: func.func @fold_empty
// CHECK: tensor.empty(%[[ARG:.*]]) : tensor<?x5xf32>
```

- `RUN:` 是命令。
- `CHECK:` 是期望输出。
- `invalid.mlir` 里的 `expected-error` 是负控。

## 源码坐标怎么查

四个常用命令：

```bash
# 1. 找定义
grep -n 'def Tensor_EmptyOp' "$MLIR_SRC/include/mlir/Dialect/Tensor/IR/TensorOps.td"

# 2. 找实现
grep -n 'EmptyOp::verify' "$MLIR_SRC/lib/Dialect/Tensor/IR/TensorOps.cpp"

# 3. 找历史：某段语义是什么时候改的
git -C "$LLVM_SRC" log -S'verifyDynamicDimensionCount' --oneline -- mlir/lib/Dialect/Tensor/IR/TensorOps.cpp | head

# 4. 找责任人/上下文
git -C "$LLVM_SRC" blame -L 1103,1108 mlir/lib/Dialect/Tensor/IR/TensorOps.cpp
```

注意：

- **行号会漂**。教材写 `TensorOps.cpp:1103`，你读的时候可能是 1105。定位时用“文件 + 函数名 + 行号”，不要只信行号。
- **`git log -S` 是语义考古**：它能告诉你某个 verifier 检查是哪次提交加的、为什么加。
- **`git blame` 不是追责**，是找上下文：看提交信息和同批修改，通常能读到设计动机。

## 构建配置：为什么 assertions 重要

本机构建是 `RelWithDebInfo + assertions`。`--version` 里的 `Optimized build with assertions.` 就是证据。

assertions 构建多做了什么：

- `assert()` 生效：很多内部不变量（use-list、region 终止符、type 合法性）在 release 构建里直接消失。
- `LLVM_DEBUG` / `-debug` 可用：能看到 pass 的内部决策。
- verifier 的某些检查更严格：开发期的 invariant 检查通常包在 `#ifndef NDEBUG` 里。

所以本课有一条纪律：**需要 assertions 才能观察到的行为，标 `guided`，不伪装成 `实测`。** 同理，GPU 章节需要 CUDA/ROCm 环境；没有环境就标 `guided`，不编造 PTX。

## 常见环境坑

1. **`mlir-opt: command not found`**：没有 source 环境，或者没用绝对路径。用 `$MLIR/mlir-opt`。
2. **版本不对**：`--version` 不是 24.0.0git，说明 PATH 上有别的构建。先 `which mlir-opt`。
3. **lit 跑不起来**：在源码树里跑了。要 `cd $BUILD`，跑 `tools/mlir/test/...`。
4. **`mlir-translate` 报 “unknown dialect”**：输入里还有 `func`/`arith`/`memref`，没降到 `llvm`。`mlir-translate --mlir-to-llvmir` 只认 `llvm` 方言。
5. **共享库找不到**：`LD_LIBRARY_PATH` 没设，或者用了别的 LLVM 的 `libMLIR.so`。用 `ldd $MLIR/mlir-opt` 检查。
6. **GPU 实验失败**：没有 CUDA driver、`ptxas` 版本不匹配、没有 `/dev/nvidia*`。这类实验标 `guided`，不要硬编输出。
7. **`-debug` 没输出**：release 构建没有 `LLVM_ENABLE_ASSERTIONS`，或者 `-debug` 只对 `LLVM_DEBUG` 的代码生效。

## 动手练习

1. **确认工具链**：跑 `mlir-opt --version`、`--show-dialects`，把版本和方言数记下来。确认是 24.0.0git 和 50。
2. **跑一个 round-trip**：用本章的 `func.func @add`，默认跑一遍，再 `--mlir-print-op-generic` 跑一遍。找出 generic 里多出来的属性（提示：`overflowFlags`）。
3. **跑一个负控**：用 `tensor.empty(%n) : tensor<4x8xf32>`，保存 stderr，读出“has 1, expected 0”。
4. **查三个坐标**：用 `grep` 找 `Tensor_EmptyOp` 的 ODS、`EmptyOp::verify`、`getCanonicalizationPatterns`。把三条 `文件:行号` 记下来。
5. **跑一个 lit**：`cd $BUILD && ./bin/llvm-lit -v tools/mlir/test/Dialect/Tensor/invalid.mlir`，确认 PASS。
6. **写一个 `run.sh`**：把第 2、3 步的命令写进脚本，保证下次能一键复现。

## 本章重点整理

- **工具链固定**：`$MLIR` 指向 `pr-ctpop/bin`，版本 24.0.0git + assertions；所有 `实测` 从这里来。
- **源码四块**：`include/.../IR/*.td`（声明）、`lib/.../IR/*.cpp`（实现）、`lib/.../Transforms/`（变换）、`test/...`（测试）。
- **坐标三连**：`grep` 定义 → `grep` 实现 → `git log -S` / `git blame` 找历史。
- **lit 在构建树跑**：`cd $BUILD && ./bin/llvm-lit -v tools/mlir/test/...`。
- **五种验证手段各有边界**：round-trip 不证明语义，verifier 不证明正确，translate 不证明 ABI，execute 不证明全覆盖。

## 自我检核

- [ ] 能说出 `$MLIR`、`$MLIR_SRC`、`$BUILD` 分别指向哪
- [ ] 能说出 `mlir-opt --version` 里的 “with assertions” 意味着什么
- [ ] 能在一个方言目录里指出 ODS、实现、变换、测试四个位置
- [ ] 能用三条命令找到 `tensor.empty` 的 ODS、verifier、canonicalization
- [ ] 知道 lit 为什么要在构建树里跑
- [ ] 能说出 round-trip / verifier / pass / lit / translate 各证明什么、不证明什么
- [ ] 知道哪些实验应该标 `guided`

## 延伸阅读

- **[MLIR 官方文档：Getting Started](https://mlir.llvm.org/getting_started/)**
  - **读哪里**：Building MLIR、`mlir-opt` 的基本用法。
  - **和本章的关联**：本机构建参数的背景；如果你要自己搭一套，从这里开始。

- **[MLIR 官方文档：Testing](https://mlir.llvm.org/getting_started/TestingGuide/)**
  - **读哪里**：lit、FileCheck、`RUN` 行、`CHECK` 指令。
  - **和本章的关联**：本章只讲了单测跑法；完整测试约定在这里。

- **[LLVM lit 文档](https://llvm.org/docs/CommandGuide/lit.html)**
  - **读哪里**：`-v`、`--filter`、`--param`、测试发现。
  - **和本章的关联**：调试单个方言测试时最有用。

- **[MLIR 源码：`mlir/test/Dialect/Tensor/invalid.mlir`](https://github.com/llvm/llvm-project/blob/main/mlir/test/Dialect/Tensor/invalid.mlir)**
  - **读哪里**：所有 `expected-error` 行。
  - **和本章的关联**：每一条都是“契约被违反”的负控；比文档更准。

- **[LLVM 源码：`llvm/utils/lit`](https://github.com/llvm/llvm-project/tree/main/llvm/utils/lit)**
  - **读哪里**：`lit/TestRunner.py`、`lit/Discovery.py`。
  - **和本章的关联**：想改 lit 行为或写自定义测试格式时，这是入口。

---

环境钉住了。下一章从最底层的 `builtin` 开始：类型与属性不是“内置类型列表”，而是整个 MLIR 的类型宪法。

→ [Ch 02 builtin：类型与属性的宪法](./02-builtin-types-and-attrs.md)
