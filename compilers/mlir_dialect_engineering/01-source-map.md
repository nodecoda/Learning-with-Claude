# Ch 1 — mlir/ 源码地图与库边界

> **本章目标**：拿到一个需求（「verifier 在哪」「`ConversionTarget` 属于哪个库」「新增一个 pass 要改哪几个 CMake target」）时，能在 30 秒内定位到目录和库，而不是靠 grep 全树。
>
> **基线**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`，`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，HEAD `a7d90aac02d6`。

## 1.1 为什么需要这个：源码地图

MLIR 源码树很大：本章实测 `mlir/` 下有 8081 个 tracked 文件。大不是主要问题，**分层与依赖方向才是**。

同一个「加一个操作」的需求，可能落在四个不同层：

- 只是某个 dialect 的新 op：改 `mlir/include/mlir/Dialect/<X>/IR/*.td` 和 `mlir/lib/Dialect/<X>/IR/*.cpp`。
- 需要所有 dialect 共享的行为：改 `mlir/include/mlir/Interfaces/` 或 `mlir/lib/Interfaces/`。
- 需要改写 IR 的通用 pass：改 `mlir/lib/Transforms/`。
- 需要把 A 方言降到 B 方言：改 `mlir/lib/Conversion/`，并依赖 `mlir/lib/Transforms/Utils/DialectConversion.cpp` 提供的框架。

如果你不知道这些边界，最常见的错误是「把 dialect 私有逻辑塞进 `mlir/lib/IR/`」或「在 conversion 里重新实现一套 pattern rewriter」。前者污染核心，后者重复已有机制。源码地图的价值是：**在动手前就知道这段代码应该属于哪一层、可以依赖谁、不能被谁依赖**。

## 1.2 先建立直觉：不是一条直线，而是「核心 + 两层扩展」

先给一个简化图。箭头表示「左边依赖右边」：

```
 tools/mlir-opt, mlir-translate, mlir-runner
        │
        ├── Transforms/        （通用 pass：canonicalize、CSE、inliner）
        ├── Conversion/        （A→B 降级：FuncToLLVM、SCFToControlFlow）
        │
        ├── Dialect/           （arith、func、scf、linalg、llvm……）
        ├── Interfaces/        （op/type/attribute 接口）
        │
        ├── IR/                （Operation、Block、Region、Value、Type、Attribute）
        │
        └── Support/           （StorageUniquer、TypeID、FileUtilities）
                 │
                 └── LLVM Support（llvm/lib/Support）
```

但真实依赖不是严格直线。两个例外必须先记住：

1. **`Support` 不是「纯工具」**。`StorageUniquer` 和 `TypeID` 在 `mlir/include/mlir/Support/`，而 `IR` 的 type/attribute uniquing 依赖它们。所以 `Support` 是 IR 的下层，不是平级工具目录。
2. **`Conversion` 与 `Transforms` 共享 `TransformUtils`**。`DialectConversion.cpp` 在 `mlir/lib/Transforms/Utils/`，`ConversionTarget` 在 `mlir/include/mlir/Transforms/DialectConversion.h`。因此 conversion 库会链接 `MLIRTransforms`/`MLIRTransformUtils`，不能简单说「Conversion 在 Transforms 之上」。

读依赖图时，先问「这段代码需要哪些不变量」：需要 `Operation*` 和 use-list，就在 IR 之上；需要 `RewritePattern`，就在 Transforms 之上；需要 `TypeConverter`，就在 TransformUtils 之上。

## 1.3 目录分层：include 与 lib 的镜像

`mlir/include/mlir/` 与 `mlir/lib/` 基本是镜像结构。下表是本章用 `git ls-files` + `wc -l` 逐目录统计的真实数字（只统计 tracked 文件）：

| 目录 | include 文件数 / 行数 | lib 文件数 / 行数 | 读它解决什么 |
|---|---:|---:|---|
| `IR/` | 90 / 38,463 | 48 / 24,310 | Operation/Block/Region/Value、Type/Attribute、verifier、printer |
| `Support/` | 17 / 3,128 | 9 / 1,615 | StorageUniquer、TypeID、文件/流工具 |
| `TableGen/` | 23 / 4,701 | 23 / 5,395 | `.td` 的 C++ 表示、ODS backend 的输入 |
| `Interfaces/` | 57 / 11,350 | 30 / 7,740 | op/type/attr 接口定义与默认实现 |
| `Dialect/` | 824 / 192,588 | 836 / 360,521 | 所有内置方言的 op/type/pass |
| `Conversion/` | 133 / 8,111 | 254 / 85,491 | 方言间 lowering 与 legality |
| `Transforms/` | 25 / 4,453 | 35 / 16,611 | 通用 pass、pattern driver、DialectConversion |
| `Analysis/` | 33 / 9,068 | 31 / 16,425 | 数据流、支配树、affine 分析 |
| `ExecutionEngine/` | 15 / 3,553 | 24 / 7,710 | JIT 执行、runner 支持 |
| `CAPI/` | 17 / 570 | 106 / 11,463 | C API 的薄封装 |
| `Bindings/` | 10 / 5,101 | 30 / 14,695 | Python 绑定 |
| `Target/` | 54 / 4,224 | 95 / 45,079 | 导出到 LLVM IR / SPIR-V 等 |
| `Tools/` | 27 / 4,033 | 60 / 14,548 | `mlir-opt`、`mlir-translate` 的公共实现 |
| `Pass/` | 7 / 2,599 | 9 / 4,036 | PassManager、pass 注册与统计 |

（表中是常用目录的节选；未列出的 `ABI/`、`AsmParser/`、`Bytecode/`、`Debug/` 等也计入后面的总数。）

两个直接结论：

- **`Dialect/` 是绝对主体**：include+lib 合计约 55 万行，占 `lib+include` 的 58%。读 MLIR 不要从 `Dialect/` 开始，会淹死；先读 `IR/` 与 `Interfaces/`。
- **`Conversion/` 的 lib 行数是 include 的 10 倍**：接口很小，实现很重。conversion 的复杂度在 legality、materialization、type converter 的交互，不在头文件 API。

`mlir/include/mlir/Dialect/` 下有 46 个方言目录，`mlir/lib/Dialect/` 也是 46 个。但「目录数」不等于「注册方言数」，下一节会看到差 4 个。

## 1.4 重新数一遍：8081、945,391、50

你在网上会看到很多「MLIR 有 52 个方言」「lib+include 约 22 万行」之类的数字。这些数字必须自己数：本树实测中，文件数能对上，行数与方言数都对不上。

### 文件数

```bash
cd $TREE
git ls-files mlir | wc -l
```

```text
8081
```

这个数与上面的统计一致。

### 行数：小心 `xargs` 分批

先看一个**错误但很常见**的数法：

```bash
git ls-files mlir/lib mlir/include | xargs wc -l | tail -1
```

```text
 222377 total
```

`222377` 看起来很接近「22 万」，但它是假的。`xargs` 会把 3114 个文件分批传给 `wc`；每一批都会打印一个 `total`，`tail -1` 只拿到**最后一批**的 total。文件多、参数长时，这个错误几乎必然出现。

正确数法（用 Python 逐文件累加，避免命令行长度影响）：

```bash
python3 - <<'PY'
import subprocess
files = [f for f in subprocess.check_output(
    ['git','ls-files','-z','mlir/lib','mlir/include']).decode().split('\0') if f]
total = sum(sum(1 for _ in open(f, 'rb')) for f in files)
print(len(files), total)
PY
```

```text
3114 945391
```

所以本树的真实规模是：

- `mlir/lib + mlir/include`：**3114 个文件，945,391 行**；
- 只算 `.cpp + .h + .td`：**920,177 行**；
- 整个 `mlir/`（含 test、docs、CMake）：**8081 个文件，1,924,348 行**。

「约 22 万行」不是这棵树的任何合理口径。写教材时如果沿用旧数字，读者一跑就发现对不上。**数字必须带命令和口径**。

### 方言数：本构建是 50，不是 52

```bash
$BIN/mlir-opt --show-dialects | sed 's/^Available Dialects: //' | tr ',' '\n' | wc -l
```

```text
50
```

完整列表的开头和结尾：

```text
acc,affine,amdgpu,arith,arm_neon,arm_sme,arm_sve,async,bufferization,builtin,cf,complex,dlti,emitc,func,gpu,index,irdl,linalg,llvm,math,memref,ml_program,mpi,nvgpu,nvvm,omp,pdl,pdl_interp,ptr,quant,rocdl,scf,shape,shard,smt,sparse_tensor,spirv,tensor,test,test_dyn,test_irdl_to_cpp,tosa,transform,ub,vector,wasmssa,x86,xegpu,xevm
```

为什么是 50，而 `Dialect/` 目录有 46 个？因为：

- `--show-dialects` 列出的是**这个 `mlir-opt` 构建实际注册的方言**，不是源码目录。
- 有些方言没有独立目录（例如 `builtin`、`cf` 在 `IR/` 或 `ControlFlow/` 下），有些目录包含多个方言（例如 `LLVMIR` 目录同时有 `llvm`、`nvvm`、`rocdl` 等）。
- `test` 系列方言只在 `MLIR_INCLUDE_TESTS` 的构建里注册；换一个构建，数量会变。

所以「52 个已注册方言」在本树本构建上不可复现。**结论要写成「本构建 `--show-dialects` 输出 50 个方言」，不要写「MLIR 有 52 个方言」**。数字必须绑定到树与构建。

## 1.5 底层机制：从 `ninja -t query` 读库边界

CMakeLists 里的 `target_link_libraries` 是「意图」，Ninja 的构建图是「事实」。两者可能因为 `PUBLIC`/`PRIVATE`、order-only 依赖、生成头文件而不同。查事实用：

```bash
cd $BUILD
ninja -t query lib/libMLIRSupport.so.24.0git
```

真实输出（截取前 12 行）：

```text
lib/libMLIRSupport.so.24.0git:
  input: CXX_SHARED_LIBRARY_LINKER__MLIRSupport_RelWithDebInfo
    tools/mlir/lib/Support/CMakeFiles/obj.MLIRSupport.dir/FileUtilities.cpp.o
    tools/mlir/lib/Support/CMakeFiles/obj.MLIRSupport.dir/InterfaceSupport.cpp.o
    tools/mlir/lib/Support/CMakeFiles/obj.MLIRSupport.dir/RawOstreamExtras.cpp.o
    tools/mlir/lib/Support/CMakeFiles/obj.MLIRSupport.dir/StateStack.cpp.o
    tools/mlir/lib/Support/CMakeFiles/obj.MLIRSupport.dir/StorageUniquer.cpp.o
    tools/mlir/lib/Support/CMakeFiles/obj.MLIRSupport.dir/Timing.cpp.o
    tools/mlir/lib/Support/CMakeFiles/obj.MLIRSupport.dir/ToolUtilities.cpp.o
    tools/mlir/lib/Support/CMakeFiles/obj.MLIRSupport.dir/TypeID.cpp.o
    | lib/libLLVMSupport.so.24.0git
    || lib/libLLVMSupport.so
```

怎么读：

- `input:` 后面是这个 target 的显式输入（object 文件、直接链接的库）。
- `|` 后是 implicit inputs（影响重建、也参与链接）。
- `||` 后是 order-only inputs（必须先构建，但不参与链接命令行）。
- `outputs:` 是**反向依赖**：哪些 target 依赖它。它不是「这个库产出的文件」。

再查 IR：

```bash
ninja -t query lib/libMLIRIR.so.24.0git
```

关键片段：

```text
lib/libMLIRIR.so.24.0git:
  input: CXX_SHARED_LIBRARY_LINKER__MLIRIR_RelWithDebInfo
    tools/mlir/lib/IR/CMakeFiles/obj.MLIRIR.dir/Operation.cpp.o
    ...
    | lib/libMLIRSupport.so.24.0git
    | lib/libLLVMSupport.so.24.0git
    || lib/libLLVMSupport.so
    || lib/libMLIRSupport.so
```

这证明 `IR → Support → LLVM Support` 的真实链接边。注意 `IR` 还依赖一批生成的 `.inc`：

```text
|| tools/mlir/include/mlir/IR/MLIRBuiltinOpsIncGen
|| tools/mlir/include/mlir/IR/MLIRBuiltinTypesIncGen
|| tools/mlir/include/mlir/IR/MLIRBuiltinDialectIncGen
...
```

这些是 `mlir-tblgen` 生成的构建产物，不在源码树里。**只读源码树看不到它们**，必须看 `$BUILD/tools/mlir/include`。

再看 Dialect：

```bash
ninja -t query lib/libMLIRDialect.so.24.0git
```

```text
lib/libMLIRDialect.so.24.0git:
  input: CXX_SHARED_LIBRARY_LINKER__MLIRDialect_RelWithDebInfo
    tools/mlir/lib/Dialect/CMakeFiles/obj.MLIRDialect.dir/Traits.cpp.o
    | lib/libMLIRIR.so.24.0git
    | lib/libMLIRSupport.so.24.0git
    | lib/libLLVMSupport.so.24.0git
    || lib/libLLVMSupport.so
    || lib/libMLIRIR.so
    || lib/libMLIRSupport.so
```

`MLIRDialect` 是方言基础设施（`Dialect`、`Traits` 等）的库，不是「所有方言」的库。具体方言是各自的 `MLIRArithDialect`、`MLIRFuncDialect` 等。这是一个常见混淆：**include 路径里的 `mlir/Dialect/` 很大，但 `MLIRDialect` 这个库很小**。

再看一个 conversion 库：

```bash
ninja -t query lib/libMLIRFuncToLLVM.so.24.0git
```

关键输入：

```text
    | lib/libMLIRArithToLLVM.so.24.0git
    | lib/libMLIRControlFlowToLLVM.so.24.0git
    | lib/libMLIRFuncDialect.so.24.0git
    | lib/libMLIRLLVMCommonConversion.so.24.0git
    | lib/libMLIRArithAttrToLLVMConversion.so.24.0git
    | lib/libMLIRArithCommonConversion.so.24.0git
    | lib/libMLIRTransforms.so.24.0git
    | lib/libMLIRAnalysisDataFlow.so.24.0git
    | lib/libMLIRDialectUtils.so.24.0git
```

这展示了 conversion 的真实位置：它依赖目标方言（LLVM dialect）、辅助 conversion、通用 Transforms、分析库。**conversion 不是「IR 之上的一层薄壳」，而是一个横向组合层**。

## 1.6 头文件扇入：`ninja -t deps` 告诉你为什么改一个头文件要重编半天

`ninja -t query` 看 target 之间的边；`ninja -t deps` 看一个 object 的**头文件依赖**。

```bash
ninja -t deps tools/mlir/lib/IR/CMakeFiles/obj.MLIRIR.dir/Operation.cpp.o
```

真实输出开头：

```text
tools/mlir/lib/IR/CMakeFiles/obj.MLIRIR.dir/Operation.cpp.o: #deps 452, deps mtime 1794749768179256847 (VALID)
    /home/ubuntu/llvm/trees/pr-ctpop/mlir/lib/IR/Operation.cpp
    /usr/include/stdc-predef.h
    /home/ubuntu/llvm/trees/pr-ctpop/mlir/include/mlir/IR/Operation.h
    /home/ubuntu/llvm/trees/pr-ctpop/mlir/include/mlir/IR/Block.h
    ...
```

一个 `Operation.cpp.o` 有 **452 个头文件依赖**；`mlir-opt.cpp.o` 是 453。`(VALID)` 表示 Ninja 认为 depfile 与当前文件时间一致。这个数字解释了两件事：

- 改 `mlir/include/mlir/IR/Operation.h` 会触发大量重编，不是构建系统笨，而是真实的 include 扇出。
- 想知道「为什么改了这个头文件，`mlir-opt` 要重链」，用 `ninja -t deps` 看依赖闭包，而不是猜。

注意：`ninja -t deps lib/libMLIRIR.so.24.0git` 会返回：

```text
lib/libMLIRIR.so.24.0git: deps not found
```

因为 `.so` 的链接步骤没有 depfile；要查头文件依赖，必须指向 object 文件（`.o`），不是共享库。这是一个很常见的误用。

## 1.7 查找表：想找 X 去哪个目录

| 想找什么 | 先看这里 | 说明 |
|---|---|---|
| `Operation`/`Block`/`Region`/`Value` 的对象模型 | `mlir/include/mlir/IR/Operation.h:83`、`Block.h:33`、`Region.h:26`、`Value.h:96` | 类定义与所有权/遍历 API |
| type/attribute 的 uniquing 与存储 | `mlir/include/mlir/Support/StorageUniquer.h:82`、`TypeID.h:107`；`mlir/lib/Support/StorageUniquer.cpp` | type/attr 共享同一套存储机制 |
| 某个内置 op 的定义 | `mlir/include/mlir/Dialect/<X>/IR/*.td` | ODS 定义；`.inc` 是生成的，不要手改 |
| 某个内置 op 的实现 | `mlir/lib/Dialect/<X>/IR/*.cpp` | verifier、fold、canonicalize、parser/printer |
| op/type/attr 接口 | `mlir/include/mlir/Interfaces/*.td`、`mlir/lib/Interfaces/*.cpp` | 接口声明与默认实现 |
| 通用 pass（canonicalize/CSE/inliner） | `mlir/lib/Transforms/*.cpp` | pass 实现；`include/mlir/Transforms/Passes.td` 是注册 |
| DialectConversion 框架 | `mlir/include/mlir/Transforms/DialectConversion.h:41`（TypeConverter）、`:1079`（ConversionTarget）；`mlir/lib/Transforms/Utils/DialectConversion.cpp` | conversion 的核心机制 |
| A→B 的具体降级 | `mlir/lib/Conversion/<A>To<B>/` | legality、patterns、type converter |
| parser / printer | `mlir/lib/AsmParser/`、`mlir/lib/IR/AsmPrinter.cpp` | 语法解析与打印 |
| bytecode | `mlir/lib/Bytecode/`、`mlir/include/mlir/Bytecode/` | 读写与版本兼容 |
| 诊断与 verifier | `mlir/lib/IR/Diagnostics.cpp`、`mlir/lib/IR/Verifier.cpp` | 诊断锚点、验证顺序 |
| `mlir-opt` 的 driver | `mlir/lib/Tools/mlir-opt/`、`mlir/tools/mlir-opt/` | `MlirOptMain` 与注册 |
| TableGen 的 C++ 记录模型 | `mlir/include/mlir/TableGen/`、`mlir/lib/TableGen/` | `.td` 解析后的 Record/Init |
| C API | `mlir/include/mlir/CAPI/`、`mlir/lib/CAPI/` | 薄封装，不是核心实现 |
| Python 绑定 | `mlir/lib/Bindings/Python/` | nanobind/pybind 绑定层 |
| JIT / runner | `mlir/lib/ExecutionEngine/`、`mlir/tools/mlir-runner/` | 执行与 ABI 支持 |

使用这张表的方式：先定位「不变量属于哪一层」，再看具体目录。不要从 `Dialect/` 开始 grep，除非你已经知道是哪个方言。

## 1.8 推荐阅读顺序

如果你要在两周内具备「读穿 MLIR 核心」的能力，按这个顺序读，不要跳：

1. **`mlir/include/mlir/IR/BuiltinTypes.td`、`BuiltinOps.td`、`OpBase.td`**：先看 MLIR 自己怎么用 ODS 描述内建类型/操作。它们是最小、最完整的例子。
2. **`mlir/include/mlir/IR/Operation.h`、`Block.h`、`Region.h`、`Value.h`**：建立对象模型。重点看所有权（谁拥有谁）、use-list、遍历接口。
3. **`mlir/include/mlir/Support/StorageUniquer.h`、`TypeID.h`；`mlir/lib/Support/StorageUniquer.cpp`**：理解 type/attribute 为什么能 uniquing，以及 `TypeID` 的解析。
4. **`mlir/include/mlir/Interfaces/*.td`**：挑 `InferTypeOpInterface.td`、`SideEffectInterfaces.td`、`ControlFlowInterfaces.td` 各读一个，理解接口如何生成默认实现。
5. **一个小的真实方言**：`mlir/include/mlir/Dialect/Arith/IR/ArithOps.td` + `mlir/lib/Dialect/Arith/IR/ArithOps.cpp`。先读 `arith.addi` 的 verifier/fold，再看 `arith.constant`。
6. **`Func` 与 `SCF`**：`Func` 看 symbol/region，`SCF` 看 structured control flow 与 `RegionBranchOpInterface`。
7. **`mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp`**：第一次看 conversion 时，挑一个最小的 `FuncToLLVM`，跟着 `ConversionTarget`、`TypeConverter`、`populate...Patterns` 走一遍。
8. **`mlir/lib/Transforms/Canonicalizer.cpp`、`CSE.cpp`、`Utils/GreedyPatternRewriteDriver.cpp`**：理解 pass 如何驱动 pattern、worklist 如何工作。
9. **`mlir/lib/Tools/mlir-opt/MlirOptMain.cpp`**：最后看 driver，把前面的注册、解析、pass pipeline 串起来。

这个顺序的共同原则是：**先看不变量，再看机制，最后看工具**。反过来（先读 `mlir-opt`）会让你看到大量注册代码，却不知道注册的是什么。

## 1.9 踩雷集锦

### 雷 1：用 `ninja -t deps` 查 `.so`

```bash
ninja -t deps lib/libMLIRIR.so.24.0git
```

```text
lib/libMLIRIR.so.24.0git: deps not found
```

原因：链接步骤没有 depfile。要查头文件依赖，指向 `.o`：

```bash
ninja -t deps tools/mlir/lib/IR/CMakeFiles/obj.MLIRIR.dir/Operation.cpp.o
```

### 雷 2：把 `ninja -t query` 的 `outputs:` 当成「产物」

`outputs:` 是反向依赖。`lib/libMLIRIR.so` 的 `outputs` 里会出现 `bin/mlir-opt`、`lib/libMLIRDialect.so` 等，因为**它们依赖 IR**，不是 IR 产出了它们。看产物要看 `input:` 和构建命令行。

### 雷 3：用 `xargs wc -l | tail -1` 数行数

前面已经演示：`222377` 是最后一批的 total，不是全量。任何「几万行」以上的统计都要用 `-z` + 累加，或者至少确认 `xargs` 没有分批。写文档时把命令一起给出，读者才能复现口径。

### 雷 4：把 `--show-dialects` 当成「源码里有几个方言」

本构建输出 50，`Dialect/` 目录 46 个。两者都不是「MLIR 方言总数」：前者取决于构建注册，后者取决于目录组织。要数源码里的 dialect 定义，应该 grep `def .*_Dialect : Dialect` 或看 `mlir/include/mlir/Dialect/*/IR/*Dialect.td`，而不是数 `--show-dialects` 的行。

### 雷 5：以为 `libMLIRIR` 包含所有 IR 相关代码

`Operation`、`Block`、`Value`、`Type`、`Attribute` 在 `MLIRIR`；但接口默认实现在 `MLIRInterfaces`/各接口库，conversion 框架在 `MLIRTransformUtils`，pass 管理在 `MLIRPass`。看一个符号属于哪个库，用：

```bash
grep -rn "class ConversionTarget" mlir/include/mlir/Transforms/DialectConversion.h
ninja -t query lib/libMLIRTransformUtils.so.24.0git | head
```

不要凭目录名猜库名。

### 雷 6：只读源码树，忽略生成头文件

`mlir/include/mlir/IR/Operation.h` 里可能 `#include "mlir/IR/BuiltinOps.h.inc"`。这个 `.inc` 不在源码树，而在 `$BUILD/tools/mlir/include/mlir/IR/`。grep 源码树找不到它，不代表它不存在。读 ODS 生成物时，始终同时打开源码 `.td` 与构建目录的 `.inc`。

## 1.10 对比与取舍

| 需求 | 放这一层 | 不要放这一层 | 取舍 |
|---|---|---|---|
| 新增一个方言 op | `Dialect/<X>/IR` + `.td` | `mlir/lib/IR` | 核心只放与方言无关的不变量 |
| 多个方言共享的行为 | `Interfaces/` | 每个 dialect 各写一份 | 接口有默认实现，但会增加抽象成本 |
| 通用 IR 改写 | `Transforms/` | `Dialect/<X>` | 通用 pass 不应知道具体方言；方言特定 fold 放 dialect |
| A→B 降级 | `Conversion/<A>To<B>` | `Transforms/` | conversion 依赖目标方言，不能反向依赖 |
| 只读分析 | `Analysis/` | `Transforms/` | 分析与改写分离，便于复用与测试 |
| 工具 driver | `Tools/mlir-opt` 或 `tools/` | 核心库 | driver 只做注册与 pipeline，不放语义 |

## 1.11 动手练习

1. **定位练习**：不看本章表格，回答「`arith.addi` 的 verifier 在哪个文件」「`ConversionTarget` 在哪个头文件」「`StorageUniquer` 在哪个库」。然后用 `grep -rn` 和 `ninja -t query` 验证。
2. **依赖实验**：运行 `ninja -C $BUILD -t query lib/libMLIRFuncToLLVM.so.24.0git`，画出它的直接依赖（至少 8 个库），并解释为什么它依赖 `MLIRTransforms`。
3. **扇出实验**：运行 `ninja -t deps` 查 `Operation.cpp.o` 和 `mlir-opt.cpp.o` 的 `#deps`，比较两个数字。猜猜为什么 `mlir-opt.cpp.o` 更多。
4. **数字复现**：用本章的 Python 脚本重新数 `mlir/lib + mlir/include` 的行数，再跑一次 `xargs wc -l | tail -1`，解释两个结果的差异。
5. **方言数**：运行 `$BIN/mlir-opt --show-dialects`，数出 50；再列出 `mlir/include/mlir/Dialect/*/` 的 46 个目录，找出至少两个「目录名 ≠ 方言名」的例子。

## 本章重点整理

- `mlir/` 的分层是「Support → IR → Dialect/Interfaces → Conversion/Transforms → Tools」，但 Conversion 与 Transforms 通过 `TransformUtils` 共享实现，不是严格直线。
- 本树实测：8081 个 tracked 文件；`lib+include` 3114 个文件、945,391 行；整个 `mlir/` 1,924,348 行。
- 本构建 `--show-dialects` 输出 **50** 个方言，不是 52；`Dialect/` 目录是 46 个。
- `ninja -t query` 的 `input:` 是构建输入，`outputs:` 是反向依赖；`|` 是 implicit，`||` 是 order-only。
- `ninja -t deps` 查 object 的头文件依赖；`.so` 没有 depfile，会返回 `deps not found`。
- `Operation.cpp.o` 有 452 个头文件依赖；改核心头文件的成本是真实的。
- 读源码的顺序：ODS 内建定义 → 对象模型 → 存储 → 接口 → 小方言 → conversion → transforms → driver。

## 自我检核

- [ ] 我能画出 `Support/IR/Dialect/Interfaces/Conversion/Transforms/Tools` 的依赖方向，并说出两个例外。
- [ ] 我能解释为什么 `libMLIRDialect` 很小，而 `include/mlir/Dialect` 很大。
- [ ] 我知道 `ConversionTarget` 在 `mlir/Transforms/DialectConversion.h`，`DialectConversion.cpp` 在 `mlir/lib/Transforms/Utils/`。
- [ ] 我能复现 8081、945391、50 三个数字，并解释 `222377` 是怎么来的。
- [ ] 我能读懂 `ninja -t query` 的 `input`/`|`/`||`/`outputs` 四段。
- [ ] 我知道查头文件依赖要用 `.o` 而不是 `.so`。
- [ ] 我不会把 `--show-dialects` 的数量当成「MLIR 方言总数」。

## 延伸阅读

- `mlir/include/mlir/IR/Operation.h:83`、`Block.h:33`、`Region.h:26`、`Value.h:96`：对象模型的第一手定义。先读类的成员与注释，再看方法。
- `mlir/include/mlir/Support/StorageUniquer.h:82` 与 `mlir/lib/Support/StorageUniquer.cpp`：type/attribute uniquing 的核心。Ch 5 会展开。
- `mlir/include/mlir/Transforms/DialectConversion.h:41`（TypeConverter）与 `:1079`（ConversionTarget）：conversion 的两个中心类型。Ch 20–21 会展开。
- [MLIR Dialects 文档](https://mlir.llvm.org/docs/Dialects/)：官方方言列表与每个方言的 op 文档；对照 `--show-dialects` 看差异。
- [MLIR Defining Dialects](https://mlir.llvm.org/docs/DefiningDialects/)：ODS 与方言定义的上游说明；本章只讲目录，Ch 9–13 讲机制。
- [Ninja 手册](https://ninja-build.org/manual.html)：`-t query`、`-t deps`、`-t commands` 的官方语义。

→ 下一章：[Ch 2 — 构建系统：把新方言挂进真实构建](./02-build-system-and-new-dialect.md)
