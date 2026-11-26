# Ch 2 — 构建系统：把新方言挂进真实构建

> **本章目标**：从「我能写 `.td`」走到「`mlir-opt` 真的能解析/打印我的方言」。你会亲手把上游 `mlir/examples/standalone` 在 `/tmp` 配好、构建、跑起来，并看清每个 CMake 宏到底生成了什么。
>
> **基线**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`，`BUILD=/home/ubuntu/llvm/builds/pr-ctpop`，`BIN=$BUILD/bin`，实验目录 `/tmp/mlir-de-w0/standalone`。

## 2.1 为什么需要这个：构建系统是方言设计的一部分

一个新方言不是「一组 `.td` + `.cpp`」就自动存在。它必须同时满足四件事：

1. **TableGen 能生成头文件**：`.td` 被 `mlir-tblgen` 处理，产出 `.h.inc` / `.cpp.inc`。
2. **C++ 能编过**：生成头文件在 include path 上，生成的 `.cpp.inc` 被某个 TU include。
3. **库能链上**：方言库链接 `MLIRIR`、接口库、必要的 dialect 库，共享库的 RUNPATH 能解析。
4. **工具能注册**：`qtx-opt` 或 `mlir-opt` 的 `DialectRegistry` 里真的 `insert` 了你的方言。

这四件事分别由 `mlir_tablegen`、`add_mlir_dialect`、`add_mlir_library`/`add_mlir_dialect_library`、以及 opt 工具的 `registry.insert` 负责。任何一环缺失，症状通常不是「编译错误」，而是「运行时解析失败」——parser 看到 `qtx.quantize` 会说 unregistered dialect，而你的代码明明编过了。

## 2.2 先建立直觉：一条 `.td` 到可执行文件的流水线

```
 include/Qtx/IR/QtxOps.td
          │  mlir-tblgen -gen-op-decls / -gen-op-defs / ...
          ▼
 build/include/Qtx/IR/QtxOps.h.inc
 build/include/Qtx/IR/QtxOps.cpp.inc
 build/include/Qtx/IR/QtxOpsDialect.h.inc
 build/include/Qtx/IR/QtxOpsTypes.h.inc
          │  #include 到 .h / .cpp
          ▼
 lib/IR/QtxOps.cpp  ──►  libMLIRQtx.so
          │  target_link_libraries
          ▼
 tools/qtx-opt/qtx-opt.cpp  ──►  qtx-opt
          │  registry.insert<QtxDialect>()
          ▼
 $ qtx-opt input.mlir
```

| 宏 | 站在哪 | 生成/建立什么 |
|---|---|---|
| `mlir_tablegen(ofn ...)` | TableGen 调用层 | 一次 `mlir-tblgen` 调用，产出一个 `.inc` |
| `add_mlir_dialect(dialect ns)` | 方言声明层 | 6 个 `.inc` + 一个 `MLIR<Dialect>IncGen` target |
| `add_mlir_doc(...)` | 文档层 | 从 `.td` 生成 Markdown，挂到 `mlir-doc` |
| `add_mlir_library(name ...)` | 库层 | 静态/共享库、object library、安装规则 |
| `add_mlir_dialect_library(name ...)` | 方言库层 | `add_mlir_library` + 登记到全局 `MLIR_DIALECT_LIBS` |

`add_mlir_dialect` 与 `add_mlir_dialect_library` 名字很像但职责不同：前者生成头文件，后者建立库。这是新方言工程里最常见的混淆。

## 2.3 底层机制：每个宏到底做了什么

### 2.3.1 `mlir_tablegen`：一次带 depfile 的 tblgen 调用

源码在 `mlir/cmake/modules/AddMLIR.cmake:5`：

```cmake
function(mlir_tablegen ofn)
  tablegen_internal(MLIR ${ARGV})
  set(TABLEGEN_OUTPUT ${TABLEGEN_OUTPUT} ${CMAKE_CURRENT_BINARY_DIR}/${ofn}
      PARENT_SCOPE)
endfunction()
```

它把输出固定写到 `${CMAKE_CURRENT_BINARY_DIR}/${ofn}`，也就是**构建目录**，不是源码目录；同时把输出追加到 `TABLEGEN_OUTPUT`，供后续 target 依赖。实际命令可以现场看：

```bash
cd /tmp/mlir-de-w0/standalone
ninja -t commands include/Standalone/StandaloneOps.h.inc | tail -1
```

真实命令（省略了重复的 `-I` 路径与 depfile 转换）：

```text
cd /tmp/mlir-de-w0/standalone/include/Standalone && \
/home/ubuntu/llvm/builds/pr-ctpop/bin/mlir-tblgen -gen-op-decls \
  -I.../standalone/include/Standalone -I.../llvm/include -I.../mlir/include \
  .../StandaloneOps.td --write-if-changed -o StandaloneOps.h.inc -d StandaloneOps.h.inc.d
```

三个 flag 值得记：`-gen-op-decls` 生成 op 类声明；`--write-if-changed` 内容不变时不动 mtime，避免无意义重编；`-d` + `cmake_transform_depfile` 记录 `.td` include 依赖。

### 2.3.2 `add_mlir_dialect`：一个 `.td` 生成六件套

源码在 `AddMLIR.cmake:153`：

```cmake
function(add_mlir_dialect dialect dialect_namespace)
  set(LLVM_TARGET_DEFINITIONS ${dialect}.td)
  mlir_tablegen(${dialect}.h.inc -gen-op-decls)
  mlir_tablegen(${dialect}.cpp.inc -gen-op-defs)
  mlir_tablegen(${dialect}Types.h.inc -gen-typedef-decls -typedefs-dialect=${dialect_namespace})
  mlir_tablegen(${dialect}Types.cpp.inc -gen-typedef-defs -typedefs-dialect=${dialect_namespace})
  mlir_tablegen(${dialect}Dialect.h.inc -gen-dialect-decls -dialect=${dialect_namespace})
  mlir_tablegen(${dialect}Dialect.cpp.inc -gen-dialect-defs -dialect=${dialect_namespace})
  add_mlir_dialect_tablegen_target(MLIR${dialect}IncGen)
endfunction()
```

`standalone` 只调用一行：

```cmake
# mlir/examples/standalone/include/Standalone/CMakeLists.txt:1
add_mlir_dialect(StandaloneOps standalone)
```

但构建目录里生成了 6 个 `.inc`（`ls` 实测）：

```text
StandaloneOps.h.inc             11631
StandaloneOps.cpp.inc           16560
StandaloneOpsTypes.h.inc         1620
StandaloneOpsTypes.cpp.inc       4809
StandaloneOpsDialect.h.inc       1684
StandaloneOpsDialect.cpp.inc     1030
```

`StandaloneOpsTypes.*` 来自 `StandaloneOps.td` include 的 `StandaloneTypes.td`。这解释了一个常见疑问：**为什么只调用一次 `add_mlir_dialect(StandaloneOps ...)`，却有 Types 的生成物？** 因为 ODS 的 `include` 把类型定义带进来，宏固定按六个 backend 各跑一次。

生成物最终被 C++ 头文件 include：

```cpp
// mlir/examples/standalone/include/Standalone/StandaloneOps.h:18-19
#define GET_OP_CLASSES
#include "Standalone/StandaloneOps.h.inc"
```

**这个 `#include` 找的是构建目录的 `include/`，不是源码目录。**

### 2.3.3 `add_mlir_doc`：文档也是生成物

源码在 `AddMLIR.cmake:212`。它用 `mlir-tblgen -gen-dialect-doc` / `-gen-op-doc` 从 `.td` 生成 Markdown，复制到 `${MLIR_BINARY_DIR}/docs/<dir>/`，建 `<output>DocGen` target 并挂到 `mlir-doc`。

```cmake
add_mlir_doc(StandaloneDialect StandaloneDialect Standalone/ -gen-dialect-doc)
add_mlir_doc(StandaloneOps StandaloneOps Standalone/ -gen-op-doc)
```

实测 `ninja -C /tmp/mlir-de-w0/standalone mlir-doc`：

```text
[1/4] Building StandaloneDialect.md...
[2/4] Building StandaloneOps.md...
[3/4] Generating ../../docs/Standalone/StandaloneDialect.md
[4/4] Generating ../../docs/Standalone/StandaloneOps.md
```

产物在 `/tmp/mlir-de-w0/standalone/docs/Standalone/`。**你写在 `.td` 里的 summary/description 就是文档源**；改 `.md` 下次构建会被覆盖。

### 2.3.4 `add_mlir_library` 与 `add_mlir_dialect_library`

`add_mlir_library`（`AddMLIR.cmake:333`）负责库类型、依赖、安装：

- `BUILD_SHARED_LIBS=ON` 时默认建共享库；`ARG_SHARED` 可强制。
- 为聚合或测试需要，可能额外建 `obj.${name}` object library。
- 除非 `STANDALONE`，自动 `LINK_COMPONENTS Support`（`:388-390`）。
- 自动追加 `mlir-generic-headers` 依赖（`:394`），保证生成头先就绪。

`add_mlir_dialect_library`（`:683`）只多两件事：

```cmake
function(add_mlir_dialect_library name)
  set_property(GLOBAL APPEND PROPERTY MLIR_DIALECT_LIBS ${name})
  add_mlir_library(${ARGV} DEPENDS mlir-headers)
endfunction()
```

它把库名追加到全局 `MLIR_DIALECT_LIBS`，并强制依赖 `mlir-headers`。in-tree 的 `mlir/lib/CMakeLists.txt:26` 读取这个属性，把 `${dialect_libs}` 链进 `MLIRRegisterAllDialects`，保证符号可用。

但这里有一个容易误解的点：**`MLIR_DIALECT_LIBS` 只负责链接，不负责把方言写进 `registry.insert` 的类型列表**。`mlir/lib/RegisterAllDialects.cpp:116` 的 `registry.insert<...>` 是手动维护的；新 in-tree 方言仍要在该文件加 `#include` 和 `insert`。out-of-tree 没有全局链接机制，必须在自己 opt 工具里手动注册，`standalone-opt.cpp:26`：

```cpp
mlir::DialectRegistry registry;
registry.insert<mlir::standalone::StandaloneDialect,
                mlir::arith::ArithDialect, mlir::func::FuncDialect>();
```

`standalone` 的方言库本身是：

```cmake
# mlir/examples/standalone/lib/Standalone/CMakeLists.txt:1
add_mlir_dialect_library(MLIRStandalone
        StandaloneTypes.cpp StandaloneDialect.cpp StandaloneOps.cpp StandalonePasses.cpp
        ADDITIONAL_HEADER_DIRS ${PROJECT_SOURCE_DIR}/include/Standalone
        DEPENDS MLIRStandaloneOpsIncGen MLIRStandalonePassesIncGen
        LINK_LIBS PUBLIC MLIRIR MLIRInferTypeOpInterface MLIRFuncDialect)
```

## 2.4 `MLIR_DIR`、`MLIRConfig.cmake` 与 include 路径

out-of-tree 的入口是 `-DMLIR_DIR=$BUILD/lib/cmake/mlir`。它必须指向**包含 `MLIRConfig.cmake` 的目录**，不是 `$BUILD`，也不是 `$BUILD/lib`。配错会得到：

```text
CMake Error at CMakeLists.txt:3 (find_package):
  Could not find a package configuration file provided by "MLIR" with any of
  the following names:

    MLIRConfig.cmake
    mlir-config.cmake
```

`MLIRConfig.cmake` 的关键一行是：

```cmake
# $BUILD/lib/cmake/mlir/MLIRConfig.cmake:17
set(MLIR_INCLUDE_DIRS ".../trees/pr-ctpop/mlir/include;.../builds/pr-ctpop/tools/mlir/include")
```

它把**源码 include** 与**上游生成 include** 拼在一起。`standalone` 再追加自己的两类（`CMakeLists.txt:63-66`）：`${STANDALONE_SOURCE_DIR}/include` 与 `${STANDALONE_BINARY_DIR}/include`。编译命令行因此同时出现：

```text
-I.../trees/pr-ctpop/mlir/include
-I.../builds/pr-ctpop/tools/mlir/include
-I.../mlir/examples/standalone/include
-I/tmp/mlir-de-w0/standalone/include
```

最后一行就是你自己的生成头目录。**少这一行，`#include "Standalone/StandaloneOps.h.inc"` 就找不到**。

## 2.5 亲手配置与构建：真实输出

```bash
cmake -G Ninja -S $TREE/mlir/examples/standalone \
  -B /tmp/mlir-de-w0/standalone \
  -DMLIR_DIR=$BUILD/lib/cmake/mlir -DCMAKE_BUILD_TYPE=Release
```

关键输出：

```text
-- The CXX compiler identification is GNU 11.4.0
...
-- Using MLIRConfig.cmake in: /home/ubuntu/llvm/builds/pr-ctpop/lib/cmake/mlir
-- Using LLVMConfig.cmake in: /home/ubuntu/llvm/builds/pr-ctpop/lib/cmake/llvm
-- Configuring done (1.6s)
-- Generating done (0.0s)
-- Build files have been written to: /tmp/mlir-de-w0/standalone
```

编译器 GNU 11.4.0 与本构建的 `/usr/bin/g++` 一致，ABI 安全。`CMAKE_BUILD_TYPE=Release` 也不等于 assertions OFF；后面的编译行会出现 `-O3 -DNDEBUG -UNDEBUG`，`-UNDEBUG` 来自继承的 MLIR/LLVM assertions 配置。

```bash
ninja -C /tmp/mlir-de-w0/standalone
```

默认 configure（未开启 tests）下完整 20 条：

```text
[1/20] Building StandalonePasses.h.inc...
[2/20] Building StandaloneOpsDialect.cpp.inc...
[3/20] Building StandaloneOpsDialect.h.inc...
[4/20] Building StandaloneOpsTypes.h.inc...
[5/20] Building StandaloneOps.h.inc...
[6/20] Building StandaloneOps.cpp.inc...
[7/20] Building StandaloneOpsTypes.cpp.inc...
[8/20] Building CXX object standalone-translate/CMakeFiles/standalone-translate.dir/standalone-translate.cpp.o
[9/20] Building CXX object lib/CAPI/CMakeFiles/obj.StandaloneCAPI.dir/Dialects.cpp.o
[10/20] Building CXX object standalone-plugin/CMakeFiles/StandalonePlugin.dir/standalone-plugin.cpp.o
[11/20] Building CXX object lib/Standalone/CMakeFiles/obj.MLIRStandalone.dir/StandaloneTypes.cpp.o
[12/20] Building CXX object lib/Standalone/CMakeFiles/obj.MLIRStandalone.dir/StandaloneDialect.cpp.o
[13/20] Building CXX object standalone-opt/CMakeFiles/standalone-opt.dir/standalone-opt.cpp.o
[14/20] Building CXX object lib/Standalone/CMakeFiles/obj.MLIRStandalone.dir/StandaloneOps.cpp.o
[15/20] Building CXX object lib/Standalone/CMakeFiles/obj.MLIRStandalone.dir/StandalonePasses.cpp.o
[16/20] Linking CXX static library lib/libMLIRStandalone.a
[17/20] Linking CXX static library lib/libStandaloneCAPI.a
[18/20] Linking CXX shared module lib/StandalonePlugin.so
[19/20] Linking CXX executable bin/standalone-translate
[20/20] Linking CXX executable bin/standalone-opt
```

注意 `libMLIRStandalone.a` 是**静态库**，尽管 MLIR 本身是 `BUILD_SHARED_LIBS=ON`。out-of-tree 工程没有设置 `BUILD_SHARED_LIBS`，`add_mlir_library` 走了 static 分支；`standalone-opt` 仍链接上游 `.so`，最终是「静态方言库 + 动态 MLIR」的混合。

运行验证：

```bash
/tmp/mlir-de-w0/standalone/bin/standalone-opt --version
/tmp/mlir-de-w0/standalone/bin/standalone-opt --show-dialects
```

```text
LLVM (http://llvm.org/):
  LLVM version 24.0.0git
  Optimized build with assertions.
Available Dialects: arith, builtin, func, standalone
```

`standalone` 出现在列表里，说明 `registry.insert` 生效。

## 2.6 链接命令与 RUNPATH

完整链接命令实测 27,247 字节，链接 358 个上游 `.so`。查看：

```bash
cd /tmp/mlir-de-w0/standalone
ninja -t commands bin/standalone-opt | tail -1
```

开头与结尾的真实片段：

```text
: && /usr/bin/c++ -fPIC ... -O3 -DNDEBUG -std=gnu++17 -UNDEBUG \
  -Wl,-rpath-link,/tmp/mlir-de-w0/standalone/lib \
  -Wl,-rpath,"\$ORIGIN/../lib:/home/ubuntu/llvm/builds/pr-ctpop/./lib:/home/ubuntu/llvm/builds/pr-ctpop/lib" \
  ... \
  /home/ubuntu/llvm/builds/pr-ctpop/lib/libMLIRIR.so.24.0git \
  /home/ubuntu/llvm/builds/pr-ctpop/lib/libMLIRSupport.so.24.0git \
  /home/ubuntu/llvm/builds/pr-ctpop/lib/libLLVMSupport.so.24.0git \
  -Wl,-rpath-link,/home/ubuntu/llvm/builds/pr-ctpop/lib && :
```

`readelf` 验证 RUNPATH：

```text
Library runpath: [$ORIGIN/../lib:/home/ubuntu/llvm/builds/pr-ctpop/./lib:/home/ubuntu/llvm/builds/pr-ctpop/lib]
```

`$ORIGIN/../lib` 覆盖自己的 `lib/`，绝对路径覆盖上游 `builds/pr-ctpop/lib`。所以 `standalone-opt` 能在 `/tmp` 跑；但如果把工程搬到另一台机器、而上游构建不在同一路径，就会找不到 `libMLIROptLib.so`。**只复制二进制不等于复制运行环境。**

## 2.7 lit：测试发现与 `check-standalone` 的真实坑

默认 configure 后，`/tmp/mlir-de-w0/standalone/test` 不存在：

```text
ls: cannot access 'test': No such file or directory
```

因为 `mlir/examples/standalone/CMakeLists.txt:87` 把测试放在 `if(MLIR_INCLUDE_TESTS)` 里，而 `MLIR_INCLUDE_TESTS` 没有被写进 `MLIRConfig.cmake`（`LLVMConfig.cmake` 里也没有；`grep` 无输出）。要配置测试，显式加 `-DMLIR_INCLUDE_TESTS=ON`。但本构建上再 `ninja` 会失败：

```text
ninja: error: '/home/ubuntu/llvm/builds/pr-ctpop/tools/mlir/lib/CAPI/IR/CMakeFiles/obj.MLIRCAPIIR.dir/AffineExpr.cpp.o',
needed by 'lib/libStandaloneCAPITestLib.so.24.0git', missing and no known rule to make it
```

原因是 `standalone/test/CAPI` 的 aggregate 依赖 `MLIRCAPIIR`，而本构建的 `$BUILD/lib` 没有 `libMLIRCAPIIR*`，`MLIRTargets.cmake` 却导出了它的 object 路径。**这不是你写错 CMake，而是当前 MLIR 构建没编 C API 库。**

绕过 CAPI、只跑方言测试：

```bash
PATH=/tmp/mlir-de-w0/standalone/bin:$PATH \
  $BIN/llvm-lit -sv /tmp/mlir-de-w0/standalone/test/Standalone
```

```text
llvm-lit: ... note: Did not find standalone-capi-test in /tmp/mlir-de-w0/standalone/bin:/home/ubuntu/llvm/builds/pr-ctpop/./bin
-- Testing: 5 tests, 5 workers --
Total Discovered Tests: 5
  Passed: 5 (100.00%)
```

这条 note 正好说明 lit 的工具发现：`lit.cfg.py` 的 `tool_dirs` 是 `standalone/bin` 与 `llvm_tools_dir`，`tools` 列表里有 `standalone-capi-test`。找不到时给 note，但纯方言测试仍能跑。

对 `qtx` 的启示（**未实测**，因为参考实现尚未出现）：把 `qtx-opt` 加进 `test/CMakeLists.txt` 的 `DEPENDS`，并让 `lit.cfg.py` 的 `tool_dirs` 指向 qtx 构建的 `bin/`。否则 `RUN: qtx-opt ...` 会走 `PATH` 或报 command not found。这和外层驱动无关，是 target 依赖与工具发现的问题。

## 2.8 out-of-tree 与 in-tree

| 维度 | out-of-tree（`standalone`） | in-tree（`mlir/lib/Dialect/...`） |
|---|---|---|
| 入口 | `find_package(MLIR REQUIRED CONFIG)` + `MLIR_DIR` | `add_subdirectory(mlir)` |
| include 路径 | `MLIR_INCLUDE_DIRS` + 自己的 source/build include | 全局 include，生成头在 `tools/mlir/include` |
| 方言注册 | **手动** `registry.insert<QtxDialect>()` | `add_mlir_dialect_library` 保证链接；`RegisterAllDialects.cpp` 仍需手动加 include+insert |
| TableGen 可执行文件 | `MLIR_TABLEGEN_EXE`（来自 config） | 构建内的 `mlir-tblgen` target |
| 测试 | 默认不配置；CAPI 测试可能缺库 | 与 `check-mlir` 一起配置 |
| 适合 | 产品、独立发布、快速迭代 | 上游贡献、核心修改 |

## 2.9 qtx 工程为什么用同样的布局

`qtx-spec.md:176` 的布局与 `standalone` 同构：

```text
qtx/
├── include/qtx/IR/QtxDialect.td, QtxOps.td, QtxTypes.td
├── include/qtx/IR/QtxDialect.h, QtxOps.h
├── include/qtx/Conversion/QtxToLinalg.h
├── lib/IR/QtxDialect.cpp, QtxOps.cpp, QtxTypes.cpp
├── lib/Conversion/QtxToLinalg.cpp
├── tools/qtx-opt/qtx-opt.cpp
└── test/...
```

| qtx 路径 | 对应 standalone | 构建宏/角色 |
|---|---|---|
| `include/qtx/IR/*.td` | `include/Standalone/*.td` | `add_mlir_dialect(QtxOps qtx)` 生成 6 个 `.inc` |
| `lib/IR/*.cpp` | `lib/Standalone/*.cpp` | `add_mlir_dialect_library(MLIRQtx ...)` |
| `lib/Conversion/QtxToLinalg.cpp` | （standalone 没有） | 独立库，链接 `MLIRQtx` 与 linalg |
| `tools/qtx-opt/qtx-opt.cpp` | `standalone-opt/...` | `registry.insert<qtx::QtxDialect>()` |
| `test/` | `test/Standalone/` | lit + `FileCheck`，`DEPENDS qtx-opt` |

**未实测**：本章写作时 `compilers/mlir_dialect_engineering/qtx/` 尚不存在；上面的映射来自 `add_mlir_dialect` 的生成规则与 standalone 的实测行为，不是对 qtx 二进制的实测。Ch 13–14 会在实现出现后补齐真实 `qtx-opt` 输出。

最小 CMake 骨架（模式，不是完整工程）：

```cmake
# include/qtx/IR/CMakeLists.txt
add_mlir_dialect(QtxOps qtx)
add_mlir_doc(QtxDialect QtxDialect Qtx/ -gen-dialect-doc)

# lib/IR/CMakeLists.txt
add_mlir_dialect_library(MLIRQtx QtxDialect.cpp QtxOps.cpp QtxTypes.cpp
  ADDITIONAL_HEADER_DIRS ${PROJECT_SOURCE_DIR}/include/qtx
  DEPENDS MLIRQtxOpsIncGen
  LINK_LIBS PUBLIC MLIRIR MLIRInferTypeOpInterface MLIRSideEffectInterfaces)

# tools/qtx-opt/CMakeLists.txt
set(LIBS MLIROptLib MLIRQtx MLIRArithDialect MLIRFuncDialect)
add_llvm_executable(qtx-opt qtx-opt.cpp)
target_link_libraries(qtx-opt PRIVATE ${LIBS})
```

## 2.10 踩雷集锦

### 雷 1：忘记 `include(AddMLIR)`

```cmake
find_package(MLIR REQUIRED CONFIG)
add_mlir_dialect(FooOps foo)
```

```text
CMake Error at CMakeLists.txt:4 (add_mlir_dialect):
  Unknown CMake command "add_mlir_dialect".
```

`find_package` 只加载 config 与目标，不会把 `AddMLIR.cmake` 放进 `CMAKE_MODULE_PATH`。`standalone` 在 `CMakeLists.txt:22-34` 显式 append 并 `include(TableGen)`/`include(AddLLVM)`/`include(AddMLIR)`。

### 雷 2：`MLIR_DIR` 指到构建根目录

`-DMLIR_DIR=$BUILD` 会报找不到 `MLIRConfig.cmake`。必须指到 `$BUILD/lib/cmake/mlir`；安装树同理是 `<prefix>/lib/cmake/mlir`。

### 雷 3：生成头文件目录没加进 include path

```text
fatal error: Standalone/StandaloneOps.h.inc: No such file or directory
```

只加源码 include 不够。必须加 `${STANDALONE_BINARY_DIR}/include`；`standalone` 在 `CMakeLists.txt:66` 做了这件事。

### 雷 4：默认 configure 后找不到 `test/`

不是测试文件丢了，是 `MLIR_INCLUDE_TESTS` 没被 config 导出，`add_subdirectory(test)` 没执行。显式 `-DMLIR_INCLUDE_TESTS=ON`，或手动用 lit 指向源码测试目录。

### 雷 5：开启测试后 `ninja` 卡在 `MLIRCAPIIR`

本构建没有 `libMLIRCAPIIR`，但 `MLIRTargets.cmake` 导出了 `obj.MLIRCAPIIR`。处理：只构建 `standalone-opt`、手动跑 `llvm-lit test/Standalone`，或换一个编了 MLIR C API 的构建。

### 雷 6：in-tree 忘了 `add_mlir_dialect_library`

用 `add_mlir_library` 建的方言库能编、能链，但不进 `MLIR_DIALECT_LIBS`，`MLIRRegisterAllDialects` 不会链接它；即使链接了，`RegisterAllDialects.cpp` 的 `insert` 列表也不会自动包含。症状是 `unregistered dialect`，不是链接错误。

## 2.11 对比与取舍

| 选择 | 适合 | 代价 / 风险 | 建议 |
|---|---|---|---|
| out-of-tree + `MLIR_DIR` | 产品、独立发布 | 手动注册、测试配置、ABI 跟随 | 本课 qtx 采用 |
| in-tree | 上游贡献、核心修改 | 构建大、全量测试慢 | 需要改 `mlir/lib` 时采用 |
| `add_mlir_library` | 非方言库、工具库 | 不进 `MLIR_DIALECT_LIBS` | 方言不要用它；否则注册列表还得手动补 |
| `add_mlir_dialect_library` | 方言库 | 强制依赖 `mlir-headers` | in-tree 方言的标准选择 |
| 静态方言库 + 动态 MLIR | out-of-tree 默认 | 混合链接、RUNPATH 复杂 | 可接受；发布前查 `ldd` |

## 2.12 动手练习

1. **复现 configure/build**：按 2.5 的命令从零配置 `/tmp/mlir-de-w0/standalone`，保存 configure 日志与 20 条 build 输出。
2. **找生成物**：`find /tmp/mlir-de-w0/standalone -name '*.inc'`，列出 7 个 `.inc`（6 个方言 + 1 个 pass），说明每个对应哪个 tblgen backend。
3. **读链接命令**：`ninja -t commands bin/standalone-opt | tail -1 | grep -o -- '-Wl,-rpath[^ ]*'`，解释 `$ORIGIN` 与绝对路径的作用。
4. **跑 lit**：显式 `-DMLIR_INCLUDE_TESTS=ON` 重新 configure，观察 `MLIRCAPIIR` 错误；再手动跑 `llvm-lit test/Standalone`，确认 5 个测试通过。
5. **复制 qtx 骨架**：把 2.9 的 CMake 复制到 `/tmp/mlir-de-w0/qtx-skeleton`，用 `-DMLIR_DIR=$BUILD/lib/cmake/mlir` 配置。不要修改 `$TREE`；记录第一次失败的原因（缺 `.td`、缺源文件、还是缺 include）。

## 本章重点整理

- `mlir_tablegen` 是一次带 depfile 的 `mlir-tblgen` 调用，输出在构建目录。
- `add_mlir_dialect` 固定生成 6 个 `.inc`：op decl/def、typedef decl/def、dialect decl/def；`add_mlir_doc` 生成 Markdown。
- `add_mlir_library` 负责库类型、Support 依赖、生成头依赖、安装；`add_mlir_dialect_library` 额外登记到 `MLIR_DIALECT_LIBS`，但不自动改 `RegisterAllDialects.cpp` 的 insert 列表。
- out-of-tree 必须手动 `registry.insert`；in-tree 要 `add_mlir_dialect_library` + 手动在 `RegisterAllDialects.cpp` 加 include/insert。
- `MLIR_DIR` 指向 `lib/cmake/mlir`；`MLIR_INCLUDE_DIRS` 含源码 include 与上游生成 include；自己的生成 include 要额外加。
- standalone 实测：configure 成功、20 条构建边、358 个上游 `.so`、RUNPATH 同时含 `$ORIGIN` 与绝对路径。
- `MLIR_INCLUDE_TESTS` 不被 config 导出；开启后本构建因缺 `MLIRCAPIIR` 失败，但手动 lit 仍可跑 5 个方言测试。

## 自我检核

- [ ] 我能说出 `add_mlir_dialect` 生成的 6 个 `.inc` 分别对应哪个 backend。
- [ ] 我能解释为什么一次 `add_mlir_dialect(StandaloneOps ...)` 会生成 Types 的 `.inc`。
- [ ] 我知道 `add_mlir_dialect` 与 `add_mlir_dialect_library` 的区别，以及 in-tree/out-of-tree 各自怎么注册。
- [ ] 我能复现「忘记 `include(AddMLIR)`」「`MLIR_DIR` 指错」「生成 include 缺失」三个真实错误。
- [ ] 我能解释 `$ORIGIN/../lib` 与绝对 RUNPATH 的差别。
- [ ] 我知道 qtx 的布局为什么和 standalone 同构，以及哪些部分尚未实测。
- [ ] 我能独立把 `qtx-opt` 加进 lit 的 `tool_dirs` 与 `DEPENDS`。

## 延伸阅读

- `mlir/cmake/modules/AddMLIR.cmake:5`（`mlir_tablegen`）、`:153`（`add_mlir_dialect`）、`:212`（`add_mlir_doc`）、`:333`（`add_mlir_library`）、`:683`（`add_mlir_dialect_library`）：本章所有机制的源码依据。
- `mlir/examples/standalone/CMakeLists.txt` 与 `README.md`：上游最小 out-of-tree 工程；重点看 `find_package`、`include(AddMLIR)`、`MLIR_INCLUDE_TESTS`。
- `mlir/examples/standalone/test/lit.cfg.py`：lit 如何用 `tool_dirs` 找到 `standalone-opt`；把工具名换成 `qtx-opt` 就是 qtx 的测试模板。
- [MLIR Getting Started](https://mlir.llvm.org/getting_started/)：官方构建入口与 `MLIR_DIR` 说明。
- [LLVM CMake 文档](https://llvm.org/docs/CMake.html)：`BUILD_SHARED_LIBS`、`LLVM_ENABLE_ASSERTIONS`、安装布局。
- [MLIR Defining Dialects](https://mlir.llvm.org/docs/DefiningDialects/)：从 `.td` 到生成代码的上游教程；对照本章的 `-gen-op-decls`/`-gen-op-defs` 阅读。
- [LLVM TableGen 文档](https://llvm.org/docs/TableGen/)：`mlir-tblgen` 的通用背景；Ch 9–10 展开 ODS 与生成代码。

→ 下一章：[Ch 3 — 四个真实方言的解剖](./03-anatomy-of-real-dialects.md)
