# Ch 24 — 从 MLIR 到可执行：translate、ExecutionEngine、C API

> **目标**：接上 Ch 23 的 `LLVM dialect`，把「IR 合法」推进到「进程真的跑出结果」。学完你能分清 AOT（translate + clang）与 JIT（`mlir-runner` / `ExecutionEngine`）的边界，看懂 packed wrapper 的参数/返回值 ABI，并能用 C++ 与 C API 各写一个最小 driver。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`，`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，`QTX=/tmp/qtx-build/bin/qtx-opt`（LLVM/MLIR `24.0.0git`，assertions ON）。实验目录 `/tmp/mlir-de-w9/`。本章命令与输出均为本机实测。

## 24.1 为什么需要这个：能 translate 不等于能执行

Ch 23 结束时你手上有一个只含 LLVM dialect 的 module。它能被 `mlir-translate` 接受，但如果直接把它丢给 `lli` 或自己的进程，通常会遇到三类互不相干的问题：

1. **语义桥**：`mlir-translate --mlir-to-llvmir` 把 MLIR 的 LLVM dialect 变成真正的 LLVM IR。少了这一步，文件只是「长得像 LLVM」的 MLIR。
2. **链接与入口**：LLVM IR 还要变成目标文件、和运行时（`malloc`、`fmod`）链接，并被 C 运行时以 `main` 调用。返回值和进程退出码在这一步才发生关系。
3. **调用约定**：JIT 不能「直接调用」一个 MLIR 函数——它没有稳定的 C 签名。MLIR 会为每个函数生成一个 **packed wrapper**，把所有参数/结果塞进 `void **`。不理解这个 wrapper，就会遇到「符号找不到」或段错误。

本章按「最接近命令行 → 最接近库」的顺序走三条路，最后补一条 C API。四者共用同一份 LLVM dialect IR，差别只在**谁负责翻译、链接和调用**。

## 24.2 先建立直觉：同一份 IR，四种交付方式

```text
                qtx IR
                  │ Ch 23 的 conversion pipeline
                  ▼
            LLVM dialect module
        ┌─────────┼──────────────┬───────────────┐
        ▼         ▼              ▼               ▼
 mlir-translate  mlir-runner   EE (C++)        C API
      │              │              │               │
      ▼              ▼              ▼               ▼
    .ll → clang    LLJIT          LLJIT           LLJIT
      │              │              │               │
      ▼              ▼              ▼               ▼
   ELF/进程      stdout 打印     你提供的 args    MlirLogicalResult
```

三条 JIT 路径不是三个实现：`mlir-runner` 是 `ExecutionEngine` 的一个客户端（`mlir/lib/ExecutionEngine/JitRunner.cpp`），C API 又是 C++ `ExecutionEngine` 的薄封装（`mlir/lib/CAPI/ExecutionEngine/ExecutionEngine.cpp:23`）。读懂 C++ 层，另外两条自然通。

| 维度 | translate + clang（AOT） | `mlir-runner`（JIT） | `ExecutionEngine` C++（JIT） |
|---|---|---|---|
| 产物 | `.ll` / 可执行文件 | 无（内存中） | 无（内存中） |
| 谁调用 `main` | 操作系统 | JitRunner | 你的代码 |
| 参数传递 | C ABI | packed wrapper | packed wrapper |
| 观察结果 | 进程退出码 / stdout | stdout（runner 打印） | 你读内存 |
| 典型用途 | 交付、离线检查 | lit 回归测试 | 嵌入工具/服务 |

### JIT 与 AOT 的差异（一句话版）

- **产物**：AOT 有 `.ll` 与 ELF；JIT 只有内存里的机器码，进程退出即消失。
- **符号**：AOT 在链接期解析；JIT 在 materialize 时从当前进程与 `sharedLibPaths` 解析。
- **参数**：AOT 走 C ABI；JIT 走 packed wrapper（或 `emit_c_interface` 的 C wrapper）。
- **失败时机**：AOT 的链接错误在构建期；JIT 的符号错误在 `lookup` 或第一次调用时才出现。

> **`main` 的特殊性**：C 的 `main` 返回值就是进程退出码。Ch 23 的基线返回 `1`，所以 `./qtx-e2e2; echo $?` 得到 `1`。而 `mlir-runner` **不**把返回值当退出码：它打印到 stdout，自己 `return 0`。这是「同一份 IR，两种验收方式」的根源。

## 24.3 路径 A：`mlir-translate` + `clang`

沿用 Ch 23 的产物 `/tmp/qtx-e2e2-llvm.mlir`（只含 LLVM dialect）：

```bash
$BIN/mlir-translate --mlir-to-llvmir /tmp/qtx-e2e2-llvm.mlir > /tmp/qtx-e2e2.ll
$BIN/clang /tmp/qtx-e2e2.ll -o /tmp/qtx-e2e2
/tmp/qtx-e2e2; echo $?
```

真实输出（clang 会打一条 triple warning，此处省略）：

```text
1
```

`.ll` 里的量化证据都在常量里——`1.5 / 0.5 = 3` 已经变成字节：

```llvm
@__constant_2x2xi8 = private constant [2 x [2 x i8]] [[2 x i8] c"\03\02", [2 x i8] c"\04\06"], align 64
@__constant_2x2xf32 = private constant [2 x [2 x float]] [[2 x float] [float 1.500000e+00, float 1.000000e+00], [2 x float] [float 2.000000e+00, float 3.000000e+00]], align 64

declare ptr @malloc(i64)

define i32 @main() {
```

反量化那一段是纯整数/浮点运算，没有任何 qtx 痕迹：

```llvm
  %26 = sext i8 %25 to i32
  %27 = sitofp i32 %26 to double
  %28 = fmul double %27, 5.000000e-01
  %29 = fptrunc double %28 to float
```

最后 `fptosi` 回 `i32` 并 `ret`，于是退出码是 `1`：

```llvm
  %41 = fptosi float %40 to i32
  ret i32 %41
```

**这条路的隐蔽依赖**：一旦 IR 里有 `arith.remf`（例如 `requantize` 或未被折叠的 `quantize` 的 rounding），`--convert-arith-to-llvm` 会把它变成对 `fmod` 的调用，链接需要 `-lm`。实测错误：

```text
/usr/bin/ld: LLVMDialectModule:(.text+0x3c1): undefined reference to `fmod'
```

`-lm` 加上就好。Ch 23 的例子没有 `requantize`，所以没暴露这个问题——这不是「有时要加」，而是「取决于 IR 里有没有 remainder」。

## 24.4 路径 B：`mlir-runner`

`mlir-runner` 是 MLIR 自带的 CPU JIT 驱动。它只在 `MLIR_ENABLE_EXECUTION_ENGINE` 打开时才被注册：`mlir/tools/CMakeLists.txt:13` 的注释是 `# mlir-runner requires ExecutionEngine.`，第 14–16 行做 `add_subdirectory(mlir-runner)`。本构建的 CMakeCache 里该开关是 `ON`，但这棵预构建树当时只编了部分 target，二进制并不存在；需要显式补编：

```bash
ninja -C /home/ubuntu/llvm/builds/pr-ctpop mlir-runner
```

（补编完成后再跑同一条命令，实测输出 `ninja: no work to do.`。）

然后一条命令跑同一份 IR：

```bash
$BIN/mlir-runner /tmp/qtx-e2e2-llvm.mlir --entry-point-result=i32 -e main
```

真实输出：

```text
1
```

注意 `echo $?` 是 `0`：runner 把结果打印到 stdout，进程本身成功退出。三个参数各有含义：

| 参数 | 默认 | 作用 | 源码 |
|---|---|---|---|
| `-e` | `main` | 要调用的函数名 | `mlir/lib/ExecutionEngine/JitRunner.cpp:58` |
| `--entry-point-result` | `f32` | 声明返回类型，runner 按它解释结果 | 同上 `:61` |
| `--shared-libs` | 空 | 运行时动态库，供 JIT 解析外部符号 | 同上 `:92` |

`--entry-point-result` 不是「提示」，是**强校验**。省略它（默认 `f32`）去跑返回 `i32` 的 `main`，实测：

```text
Error: only single f32 function result supported
```

`--shared-libs` 同理。下面这个 module 调用外部符号 `external`：

```mlir
llvm.func @external() -> i32
llvm.func @main() -> i32 {
  %0 = llvm.call @external() : () -> i32
  llvm.return %0 : i32
}
```

不给库时 JIT 在 materialize 阶段失败：

```text
JIT session error: Symbols not found: [ external ]
Error: Failed to materialize symbols: { (main, { _mlir_main, main }) }
```

用 `clang -shared -fPIC` 编一个返回 `7` 的 `libext.so`：

```bash
echo 'int external(void) { return 7; }' > ext.c
$BIN/clang -shared -fPIC ext.c -o libext.so
```

再加上 `--shared-libs=/tmp/mlir-de-w9/shlib/libext.so`，实测输出 `7`。

调用链在源码里很短：`compileAndExecute`（`JitRunner.cpp:185`）创建 `ExecutionEngine`，`engine->lookupPacked(entryPoint)`（`:212`）拿到 packed 函数指针，直接 `(*fptr)(args)`；单返回值版本在 `:306` 用 `llvm::outs() << res` 打印。

### 为什么 lit 测试偏爱 `mlir-runner`

看一条真实的 upstream 测试（`mlir/test/mlir-runner/global-memref.mlir:1`）：

```text
// RUN: mlir-opt %s -pass-pipeline="..." | mlir-runner -e main -entry-point-result=void -shared-libs=%mlir_runner_utils,%mlir_c_runner_utils | FileCheck %s
```

理由很实际：

- **没有 clang 与链接步骤**：`mlir-opt | mlir-runner | FileCheck` 一条管道，失败点少。
- **输出可断言**：`printMemrefF32` 等运行时函数把张量打到 stdout，`FileCheck` 直接匹配；退出码表达不了「一个 2×2 矩阵的值」。
- **共享库注入可控**：`%mlir_runner_utils` 由 lit 配置替换成本地 `.so`，测试不依赖系统安装。

代价是：`mlir-runner` 只适用于「能在本机 JIT」的测试；交叉目标、需要真实链接产物的场景仍要走 AOT。

## 24.5 路径 C：ExecutionEngine C++

### 底层机制：`create()` 做了哪五件事

`mlir/include/mlir/ExecutionEngine/ExecutionEngine.h:117` 定义 `ExecutionEngine`；`create()` 在 `:148`，实现在 `mlir/lib/ExecutionEngine/ExecutionEngine.cpp:230`：

1. **翻译**：`translateModuleToLLVMIR(m, *ctx)` 得到 `llvm::Module`；失败返回 `"could not convert to LLVM IR"`。
2. **目标机器**：未传 `TargetMachine` 时用 `JITTargetMachineBuilder::detectHost()`；**因此必须先 `InitializeNativeTarget()`**，否则报 `no targets are registered`。
3. **三元组与布局**：`setupTargetTripleAndDataLayout()` 用 TM 的三元组覆盖 module。
4. **packed wrapper**：`packFunctionArguments(llvmModule.get())`（`:276` 调用，定义在 `:145`）为每个有函数体的函数生成 `_mlir_<name>(void **)`。
5. **接入 LLJIT**：`ThreadSafeModule`（`:389`）→ `jit->addIRModule`（`:393`）→ `DynamicLibrarySearchGenerator::GetForCurrentProcess`（`:399`），让 JIT 代码能解析当前进程已加载的符号。

`create()` 是**lazy** 的：`addIRModule` 之后并未编译；第一次 `lookup` / `invoke` 才 materialize。

### packed ABI：参数槽 + 结果槽

`packFunctionArguments`（`ExecutionEngine.cpp:145`）生成的新函数签名固定为 `void _mlir_foo(void **)`（`:157`）。wrapper 内部做两件事：

- 对第 `i` 个参数：`argList[i]` 取地址，再 `load` 出真值（循环在 `:173` 起）。
- 若有返回值：结果写到 `argList[numArgs]` 指向的位置（`:194` 的 `CreateStore(result, retPtr)`）。

换句话说，`args` 数组 = **所有参数的指针，按顺序，后面再追加一个结果指针**。用两个函数实测这个约定：

```mlir
llvm.func @add1(%x: i32) -> i32 {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %r = llvm.add %x, %c1 : i32
  llvm.return %r : i32
}
```

同一个 driver 里加一个 `call` 分支，要写的就是这三行：

```cpp
int32_t arg = 41, res = 0;
void *args[] = {&arg, &res};
engine->invokePacked("add1", args);   // 实测输出 add1(41) = 42
```

实测结果 `add1(41) = 42`：`args[0]` 指向参数，`args[1]` 指向结果槽。

这也解释了为什么 `main() -> i32` 只需要一个槽：没有参数，`args[0]` 就是结果指针。

upstream 的最小参考是 `mlir/examples/toy/Ch7/toyc.cpp:276–283`：构造 `ExecutionEngineOptions`、调用 `create`、再 `invokePacked("main")`；本章的 driver 是它的最小化版本。

### 最小 driver

`/tmp/mlir-de-w9/ee-min/ee-driver.cpp`（完整可编译版本）：

```cpp
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

int main(int argc, char **argv) {
  llvm::InitLLVM initLLVM(argc, argv);
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  if (argc != 2) {
    llvm::errs() << "usage: ee-driver <file.mlir>\n";
    return 2;
  }

  DialectRegistry registry;
  registerBuiltinDialectTranslation(registry);
  registerLLVMDialectTranslation(registry);
  MLIRContext context(registry);

  OwningOpRef<ModuleOp> module =
      parseSourceFile<ModuleOp>(argv[1], ParserConfig(&context));
  if (!module) {
    llvm::errs() << "parse failed\n";
    return 1;
  }

  auto maybeEngine = ExecutionEngine::create(module.get());
  if (!maybeEngine) {
    llvm::errs() << "create failed: " << llvm::toString(maybeEngine.takeError())
                 << "\n";
    return 1;
  }
  std::unique_ptr<ExecutionEngine> engine = std::move(*maybeEngine);

  // main() -> i32：packed wrapper 只接收结果槽。
  int32_t result = 0;
  void *args[] = {&result};
  if (llvm::Error err = engine->invokePacked("main", args)) {
    llvm::errs() << "invoke failed: " << llvm::toString(std::move(err)) << "\n";
    return 1;
  }
  llvm::outs() << "result = " << result << "\n";
  return 0;
}
```

`CMakeLists.txt` 复用 `mlir/examples/standalone` 的 out-of-tree 写法，关键是 `LANGUAGES C CXX`（只开 CXX 时 `FindLibEdit` 的 `check_include_file` 会报 `Unknown extension ".c"`，配置直接失败）：

```cmake
cmake_minimum_required(VERSION 3.20)
project(ee-driver LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(AddLLVM)

separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})
include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
link_directories(${LLVM_BUILD_LIBRARY_DIR})

llvm_map_components_to_libnames(LLVM_LIBS Core Support native nativecodegen OrcJIT)

add_executable(ee-driver ee-driver.cpp)
target_link_libraries(ee-driver PRIVATE ${LLVM_LIBS}
  MLIRExecutionEngine MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation MLIRLLVMDialect
  MLIRIR MLIRParser MLIRSupport)
```

把两个文件放进 `/tmp/mlir-de-w9/ee-min/`，构建并运行（第 23 章那条流水线的 LLVM dialect 产物）：

```bash
cmake -G Ninja -S . -B build \
  -DMLIR_DIR=/home/ubuntu/llvm/builds/pr-ctpop/lib/cmake/mlir \
  -DLLVM_DIR=/home/ubuntu/llvm/builds/pr-ctpop/lib/cmake/llvm
ninja -C build
./build/ee-driver /tmp/qtx-e2e2-llvm.mlir
```

真实输出：

```text
result = 1
```

换成本章练习 D 的 IR（返回值 20）就是 `result = 20`。

### `invoke()` 与 `invokePacked()` 不是一回事

`invokePacked(name, args)` 直接找 `_mlir_<name>` 并调用。`invoke(name, ...)`（`ExecutionEngine.h:209`）多绕一层：它把名字拼成 `_mlir_ciface_<name>`，要求该函数带有 `llvm.emit_c_interface` 属性——C interface wrapper 由 `FuncToLLVM` 生成（`mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp:427`，调用点在 `:510`）。

两个实测坑：

- 没有 `emit_c_interface` 时，`invoke("main")` 找不到符号，错误消息是 `Symbols not found: [ _mlir__mlir_ciface_main ]`（注意双下划线：`invoke` 加一层前缀，`invokePacked` 再加一层）。
- 即使符号存在，**返回值必须有输出槽**。`invoke("main")` 不传 `result(...)` 时，wrapper 会把返回值写进空指针，实测直接段错误（`exit 139`）。正确写法是 `engine->invoke("main", ExecutionEngine::result(res))`。

要让 `invoke()` 可用，属性必须加在 **`func.func`** 上，让 `--convert-func-to-llvm` 生成 wrapper：

```mlir
func.func @main() -> i32 attributes {llvm.emit_c_interface} {
  // ... 与 Ch 23 基线相同的函数体
}
```

重跑 Ch 23 的流水线后，`grep "llvm.func"` 会多出一行 `llvm.func @_mlir_ciface_main() -> i32 attributes {llvm.emit_c_interface}`。此时把 driver 的调用换成：

```cpp
int32_t res = 0;
if (llvm::Error err = engine->invoke("main", ExecutionEngine::result(res)))
  llvm::errs() << "invoke failed: " << llvm::toString(std::move(err)) << "\n";
else
  llvm::outs() << "invoke result = " << res << "\n";
```

实测输出 `invoke result = 1`。反过来，直接把属性补到已经降到 LLVM dialect 的 `llvm.func` 上**不会**生成 wrapper——wrapper 是 `FuncToLLVM` 的产物，必须从 `func.func` 走一遍 conversion。

## 24.6 路径 D：C API

C API 头文件在 `mlir/include/mlir-c/ExecutionEngine.h`（不是 `mlir-c/ExecutionEngine/…`）。它是一个**极简、实验性**的封装（文件头注释原话：“This is minimalist and experimental at the moment.”）。头文件还明确写着 module 的所有权归调用方、`create` 返回后即可销毁（`:38`）；本章骨架仍把它留到引擎之后销毁，便于调试。

生命周期只有四步：

```c
MlirExecutionEngine jit =
    mlirExecutionEngineCreate(module, /*optLevel=*/2, /*numPaths=*/0, NULL,
                              /*enableObjectDump=*/false, /*enablePIC=*/false);
mlirExecutionEngineInitialize(jit);            // 跑 global ctors
void *fn = mlirExecutionEngineLookupPacked(
    jit, mlirStringRefCreateFromCString("main"));
mlirExecutionEngineDestroy(jit);               // 必须最后调用
```

错误处理要特别小心，源码里有两个事实（均为 24.0.0git 实测）：

1. **`create` 失败只返回 null**：`mlirExecutionEngineCreate`（`ExecutionEngine.cpp:23`）在三条失败路径都 `consumeError`（`:41`、`:48`、`:68`）后返回 `MlirExecutionEngine{nullptr}`，错误文本丢失。想让错误可见，必须在调用前打印诊断或自行校验 IR。
2. **`mlirExecutionEngineInvokePacked` 目前不可用于带返回值的函数**：`ExecutionEngine.cpp:83–90` 构造 `_mlir_ciface_<name>`，再把数组长度硬编码为 `0` 传给 `invokePacked`。实测对 `main() -> i32` 调用会因 `_mlir__mlir_ciface_main` 找不到而 **abort**：

```text
Program aborted due to an unhandled Error:
Symbols not found: [ _mlir__mlir_ciface_main ]
```

（`exit 134`。）对 `void`、零参、带 `emit_c_interface` 的函数，`InvokePacked` 返回 success（实测 `success=1`）；要拿返回值，请改用 `LookupPacked` + 自己调用。

最小可用骨架（`/tmp/mlir-de-w9/capi/capi-ee.c`，已实测输出 `result = 20`）：

```c
#include "mlir-c/ExecutionEngine.h"
#include "mlir-c/IR.h"
#include "mlir-c/RegisterEverything.h"
#include "mlir-c/Support.h"
#include <stdint.h>
#include <stdio.h>

int main(int argc, char **argv) {
  MlirContext ctx = mlirContextCreate();
  MlirDialectRegistry registry = mlirDialectRegistryCreate();
  mlirRegisterAllDialects(registry);
  mlirContextAppendDialectRegistry(ctx, registry);
  mlirDialectRegistryDestroy(registry);
  mlirContextLoadAllAvailableDialects(ctx);

  MlirModule module = mlirModuleCreateParseFromFile(
      ctx, mlirStringRefCreateFromCString(argv[1]));
  if (mlirModuleIsNull(module))
    return 1;

  MlirExecutionEngine jit =
      mlirExecutionEngineCreate(module, 2, 0, NULL, false, false);
  if (mlirExecutionEngineIsNull(jit))
    return 1;                       // 错误文本已被 consume，拿不到原因

  mlirExecutionEngineInitialize(jit);

  void (*fn)(void **) = (void (*)(void **))mlirExecutionEngineLookupPacked(
      jit, mlirStringRefCreateFromCString("main"));
  if (!fn)
    return 1;

  int32_t result = 0;
  void *args[] = {&result};
  fn(args);
  printf("result = %d\n", result);

  mlirExecutionEngineDestroy(jit);
  mlirModuleDestroy(module);
  mlirContextDestroy(ctx);
  return 0;
}
```

在 `/tmp/mlir-de-w9/capi/` 下编译链接（注意库的链接顺序，`RegisterEverything` 把方言与 translation 一起带进来）：

```bash
LIB=/home/ubuntu/llvm/builds/pr-ctpop/lib
INC=/home/ubuntu/llvm/trees/pr-ctpop/mlir/include
$BIN/clang -I$INC capi-ee.c -L$LIB -Wl,-rpath,$LIB \
  -lMLIRCAPIRegisterEverything -lMLIRCAPIExecutionEngine -lMLIRCAPIIR -o capi-ee
./capi-ee /tmp/mlir-de-w9/d/qtx-d-llvm.mlir
```

真实输出：

```text
result = 20
```

> 本构建原先没有 `libMLIRCAPIIR` 等 C API 库；需要时用 `ninja -C builds/pr-ctpop MLIRCAPIIR MLIRCAPIExecutionEngine MLIRCAPIRegisterEverything` 补编（这几个 target 共约 40 秒）。

## 24.7 ABI 深挖：`main`、返回值与符号解析

| 层 | 签名/约定 | 谁保证 |
|---|---|---|
| MLIR 语言层 | `func.func @main() -> i32` | 你的 IR |
| LLVM IR | `define i32 @main()` | `convert-func-to-llvm` |
| packed wrapper | `void _mlir_main(void **)` | `packFunctionArguments`（`:145`） |
| C interface wrapper | `i32 _mlir_ciface_main()`（需属性） | `FuncToLLVM.cpp:427` |
| 进程 | `main` 返回值 → 退出码（低 8 位） | libc |

`main` 的返回值不是「打印值」：`return 20` 的进程退出码是 20；`return -128` 时 shell 观察到 128（补码低 8 位）。所以用退出码做端到端断言时，值域要控制在 0–255。

符号解析分三层：

1. **module 内部符号**：`addIRModule` 后由 ORC 的 main JITDylib 管理。
2. **当前进程符号**：`DynamicLibrarySearchGenerator::GetForCurrentProcess`（`ExecutionEngine.cpp:399`），这是 `malloc`、`fmod` 能解析的原因。
3. **外部共享库**：`sharedLibPaths` 里的库要么走 `LLVM::sys::DynamicLibrary` 的 init/destroy 协议（`kLibraryInitFnName` 在 `ExecutionEngine.h:122`），要么作为 JITDyLib 直接加载。

## 24.8 踩雷集锦

1. **忘了 `InitializeNativeTarget()`**：`create()` 报 `Unable to find target for triple "x86_64-unknown-linux-gnu" (no targets are registered)`。`mlir-runner` 不会遇到，因为它的 `main` 自己调用了 `InitializeNativeTarget`（`mlir/tools/mlir-runner/mlir-runner.cpp:84`）。
2. **`--entry-point-result` 写错/不写**：返回 `i32` 却用默认 `f32`，runner 直接拒绝：`Error: only single f32 function result supported`。它检查的是 LLVM 函数签名，不是你的意图。
3. **少 `--shared-libs`**：`JIT session error: Symbols not found: [ external ]`，并且错误里会列出所有待 materialize 的符号（含 `_mlir_main`），很容易误以为 wrapper 生成失败。
4. **`invoke()` 不传结果槽**：段错误（`exit 139`）。`invoke` 的模板只打包你给的参数；返回值不会自动分配内存。
5. **`invoke()` 用在没有 `emit_c_interface` 的函数上**：`Symbols not found: [ _mlir__mlir_ciface_main ]`。看到双下划线就该想到「两层前缀」。
6. **C API `InvokePacked` 传参**：24.0.0git 里长度被硬编码为 0（`ExecutionEngine.cpp:83–90`），带返回值/带参数的函数会 abort，不要按头文件注释想当然。
7. **`requantize`/未折叠 `quantize` 后直接 clang 链接**：`undefined reference to fmod`，补 `-lm`。
8. **CMake 只开 CXX**：`FindLibEdit` 的 C 头检查失败，配置报 `Unknown extension ".c" for file ... CheckIncludeFile.c`。`project(... LANGUAGES C CXX)` 一行解决。

## 24.9 对比与取舍

| 场景 | 选哪条 | 理由 |
|---|---|---|
| 交付一个可执行文件 / 交叉编译 | translate + clang | 有真实目标文件，可控制 triple 与链接 |
| lit 回归测试、快速验证语义 | `mlir-runner` | 一条管道 + stdout 可 `FileCheck` |
| 在自己的工具里跑 pass 后立即执行 | C++ `ExecutionEngine` | 直接复用内存中的 `ModuleOp`，可传参 |
| C/C++ 之外的宿主（Rust/Python 绑定、插件） | C API | 稳定 ABI 边界；但注意 24.0.0git 的 `InvokePacked` 限制 |
| 需要看 LLVM IR 找 bug | translate + `llvm-dis`/`opt` | JIT 路径不落地 `.ll` |
| 需要打印张量做断言 | `mlir-runner` + runner utils | 现成的 `printMemref*` 运行时 |

## 动手练习

1. 把 `/tmp/qtx-e2e2-llvm.mlir` 的 `main` 返回值改成 `200`，分别用 clang 与 `mlir-runner` 验证：一个看退出码，一个看 stdout。
2. 删掉 `ee-driver.cpp` 里的 `InitializeNativeTarget()`，记录真实错误，再逐个加回 `AsmPrinter` 看哪一行才是必需的。
3. 给 `qtx-e2e2` 的 `func.func @main` 加上 `attributes {llvm.emit_c_interface}`，重跑流水线，用 `grep "llvm.func"` 找出新生成的 `_mlir_ciface_main`。
4. 用 `--shared-libs` 让 `mlir-runner` 调用一个自己写的 `int external(void)`，先用错路径观察报错文本。
5. 用 `mlirExecutionEngineDumpToObjectFile` 落一份 `.o`，再用 `llvm-objdump -d` 找 `_mlir_main`。

## 本章重点整理

- `mlir-translate` 是 MLIR → LLVM IR 的唯一语义桥；`.ll` 里已经没有方言语义，只剩常量和整数/浮点运算。
- AOT 用进程退出码验收，JIT 用 stdout 或调用方内存验收；`main` 的返回值在 AOT 里是退出码，在 runner 里只是打印值。
- `ExecutionEngine::create` = 翻译 + TargetMachine + packed wrapper + LLJIT；lazy 编译，`InitializeNativeTarget` 是前置条件。
- packed ABI 是「参数指针数组 + 末尾结果指针」；`_mlir_<name>` 由 `packFunctionArguments` 生成，`_mlir_ciface_<name>` 由 `FuncToLLVM` 按属性生成。
- C API 的生命周期是 create → initialize → lookup/invoke → destroy；24.0.0git 的 `InvokePacked` 有已知限制，取返回值用 `LookupPacked`。

## 自我检核

- [ ] 能解释为什么同一份 IR 在 clang 下退出码是 `1`，在 `mlir-runner` 下是 `0` 且打印 `1`
- [ ] 能画出 packed wrapper 的 `void **` 布局，并说出 `add1(41)` 的 `args` 数组内容
- [ ] 能说出 `invoke` 与 `invokePacked` 各查哪个符号、为什么会出现双下划线
- [ ] 能列举 `create()` 的五步，并解释少了 `InitializeNativeTarget` 的报错
- [ ] 知道 `--entry-point-result` 是强校验、`--shared-libs` 解决什么层的符号
- [ ] 能写出 C API 的销毁顺序，并说明为什么 `create` 失败拿不到错误文本

## 延伸阅读

- **`mlir/include/mlir/ExecutionEngine/ExecutionEngine.h`** — 从 `:117` 的类定义读到 `:209` 的 `invoke` 模板；重点看 `ExecutionEngineOptions`（`:57`）里 transformer 与 sharedLibPaths 的语义。
- **`mlir/lib/ExecutionEngine/ExecutionEngine.cpp`** — `:145` 的 `packFunctionArguments` 是本章 ABI 的源头；`:230` 的 `create` 对照 24.5 的五步读。
- **`mlir/lib/ExecutionEngine/JitRunner.cpp`** — `:185` 起的 `compileAndExecute` 与 `:280` 的单返回值路径；理解 `mlir-runner` 的参数为什么这样设计。
- **`mlir/include/mlir-c/ExecutionEngine.h`** — 头文件注释就是 C API 的规格；对照 `mlir/lib/CAPI/ExecutionEngine/ExecutionEngine.cpp:83` 看实现与注释的差距。
- **`mlir/test/mlir-runner/`** — 真实的 RUN 行范式（`global-memref.mlir:1`）；写自己的 e2e 测试时可以直接照抄结构。
- **LLVM ORC JIT 文档**（https://llvm.org/docs/ORCv2.html）— 读 "JITDylib" 与 "Symbol Resolution" 两节；本章的符号三层解析对应这里的概念。

→ 下一章：[练习 D — qtx → linalg → LLVM → 运行](./practice-d-lowering.md)
