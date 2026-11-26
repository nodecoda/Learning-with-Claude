# Ch 13 — 方言注册、依赖、extension 与插件

> **目标**：把「为什么我的 op 在 `qtx-opt` 里能解析，在 `mlir-opt` 里报 unregistered dialect」变成一套可排查的注册链。读完你要能分清 `DialectRegistry`、`MLIRContext` 已加载方言、pass 的 `getDependentDialects`、`DialectExtension`、`--load-dialect-plugin` 各自负责哪一段；能解释文本解析的 lazy loading 与 bytecode 读取为什么对注册集合要求不同。

> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，LLVM/MLIR `24.0.0git`，assertions ON。实验目录 `/tmp/mlir-de-w4/`；standalone 源码复制到 `/tmp/mlir-de-w4/standalone`，构建目录 `/tmp/mlir-de-w4/standalone-build`。

## 为什么需要这个

一个方言在 C++ 里是「一组类」，在 MLIR 运行时是「注册表里的一条记录」。记录不存在时，症状往往不是链接失败，而是：

- 文本解析到第一个 `!qtx.qtensor` 或 `qtx.add` 才报错；
- `--show-dialects` 里能看到名字，运行时却说自己没加载；
- `qtx-opt` 里正常的 pipeline，搬到 `mlir-opt` 里因为少一个 plugin 而失败；
- bytecode 在 A 工具里能读，在 B 工具里报 `created with unregistered dialect`；
- pass 单线程测试正常，一开多线程就 fatal，提示 `missing dependentDialects`。

原因是 MLIR 有**三层注册状态**：

1. **工具的 `DialectRegistry`**：有哪些方言「可用」。`insert<QtxDialect>()` 往这里加 allocator。
2. **`MLIRContext` 的已加载方言表**：哪些方言「已经构造出对象」。parser 看到名字才懒加载；context 构造时只强制加载 `builtin`。
3. **pass pipeline 的 dependent dialect 集合**：pass 将要创建哪些方言的实体。它在 pipeline 初始化时合并进 context 并预加载。

插件只动第 1 层：把「往 registry 插方言」的代码放进 `.so`，由 `mlir-opt` 在解析输入前调用。extension 也只是在第 1 层注册一个「方言加载时执行」的回调。把三层混为一谈，就会在错误的地方找 bug。

## 底层机制

### `DialectRegistry`：名字到 allocator 的映射

`mlir/include/mlir/IR/DialectRegistry.h:150`：

```cpp
class DialectRegistry {
  using MapTy =
      std::map<std::string, std::pair<TypeID, DialectAllocatorFunction>,
               std::less<>>;
```

`insert<ConcreteDialect>()`（160 行）：

```cpp
template <typename ConcreteDialect>
void insert() {
  insert(TypeID::get<ConcreteDialect>(),
         ConcreteDialect::getDialectNamespace(),
         static_cast<DialectAllocatorFunction>(([](MLIRContext *ctx) {
           return ctx->getOrLoadDialect<ConcreteDialect>();
         })));
}
```

契约：**allocator 必须调用 `ctx->getOrLoadDialect<ConcreteDialect>()`，不能自己 `new` 一个返回**。`DialectRegistry.h:186` 的注释说明：构造函数必须调用 `MLIRContext::getOrLoadDialect`，context 才能接管所有权，并让延迟接口注册发生。

`appendTo`（206 行）把方言、preload 名字和 extension 一起合并到目标 registry。`MLIRContext(registry)` 构造时就调用它（`MLIRContext.cpp:329`），然后强制 `getOrLoadDialect<BuiltinDialect>()`（332 行）。所以 `builtin` 永远已加载，其他方言等你第一次用到。

### 懒加载：parser 看到名字才加载

`mlir/lib/AsmParser/Parser.cpp:1556`：

```cpp
// Lazy load dialects in the context as needed.
if (!result.name.isRegistered()) {
  StringRef dialectName = StringRef(name).split('.').first;
  if (!getContext()->getLoadedDialect(dialectName) &&
      !getContext()->getOrLoadDialect(dialectName)) {
    if (!getContext()->allowsUnregisteredDialects()) {
      emitError("operation being parsed with an unregistered dialect. ...");
      return nullptr;
    }
  }
}
```

属性和类型也各自懒加载：`DialectSymbolParser.cpp:270` 处理 `#qtx.round`，311 行处理 `!qtx.qtensor`。`getOrLoadDialect(name)`（`MLIRContext.cpp:488`）先查 `getLoadedDialect(name)`，命中就返回；否则从 registry 取 allocator，`return allocator ? allocator(this) : nullptr;`。没有 allocator 就返回 null，parser 再把 null 变成诊断。所以错误出现在**第一次出现该方言符号的位置**，不是程序启动时；`--show-dialects` 列出的也只是 registry 名字，不是已加载对象。

### `Dialect::initialize`：注册本方言的 op/type/attr

`mlir/include/mlir/IR/Dialect.h:277`：

```cpp
template <typename... Args>
void addOperations() {
  (void)std::initializer_list<int>{
      0, (RegisteredOperationName::insert<Args>(*this), 0)...};
}
```

`addTypes` 在 288 行，`addAttributes` 在 303 行。`addOperations` 是每个 op 名字只注册一次的地方，同时构造该 op 的 `InterfaceMap`（第 12 章）。`initialize()` 的职责是「把本方言的实体登记到 context」，不是「加载别的方言」。

standalone 的例子（`mlir/examples/standalone/lib/Standalone/StandaloneDialect.cpp:22`）：

```cpp
void StandaloneDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Standalone/StandaloneOps.cpp.inc"
      >();
  registerTypes();
}
```

`initialize()` 由生成的 dialect 构造函数调用。声明了 `dependentDialects` 的方言，生成构造函数会先加载依赖，再 `initialize()`。`linalg` 的生成代码（`builds/pr-ctpop/tools/mlir/include/mlir/Dialect/Linalg/IR/LinalgOpsDialect.cpp.inc:16`）：

```cpp
LinalgDialect::LinalgDialect(::mlir::MLIRContext *context)
    : ::mlir::Dialect(...) {
  getContext()->loadDialect<arith::ArithDialect>();
  getContext()->loadDialect<affine::AffineDialect>();
  getContext()->loadDialect<math::MathDialect>();
  getContext()->loadDialect<memref::MemRefDialect>();
  getContext()->loadDialect<tensor::TensorDialect>();
  initialize();
}
```

来源是 ODS 的 `dependentDialects`（`mlir/include/mlir/Dialect/Linalg/IR/LinalgBase.td:38`）。这些依赖是**传递的**：`tensor` 又依赖 `complex`（`TensorBase.td:57`），`memref` 又依赖 `ub`（`MemRefBase.td:28`）。所以加载 `linalg` 会实际构造 `arith/affine/math/memref/tensor/complex/ub` 一串，第 7 小节会看到。

分工：`dependentDialects` 在方言对象构造前加载依赖，`initialize()` 在构造后注册实体。**不要在 `initialize()` 里 `getOrLoadDialect`**，原因见踩雷第 6 条。

### pass 的 `getDependentDialects`

契约在 `mlir/include/mlir/Pass/Pass.h:68`：

```cpp
/// A pass is expected to register the dialects it will create entities for
/// (Operations, Types, Attributes), other than dialect that exists in the
/// input. For example, a pass that converts from Linalg to Affine would
/// register the Affine dialect but does not need to register Linalg.
virtual void getDependentDialects(DialectRegistry &registry) const {}
```

pass manager 在 pipeline 初始化时收集依赖，合并进 context 并预加载（`mlir/lib/Pass/Pass.cpp:1050`）：

```cpp
DialectRegistry dependentDialects;
getDependentDialects(dependentDialects);
context->appendDialectRegistry(dependentDialects);
for (StringRef name : dependentDialects.getRegisteredDialectNames()) {
  Dialect *loaded = context->getOrLoadDialect(name);
  assert(loaded && "allocator-backed registration must resolve");
  (void)loaded;
}
```

必须预加载，是因为 pass 可能在多线程执行上下文里创建新方言的 op。此时再懒加载，`MLIRContext.cpp:513` 会 fatal：

```text
Loading a dialect (...) while in a multi-threaded execution context (maybe the PassManager): this can indicate a missing `dependentDialects` in a pass for example.
```

真实写法（`mlir/lib/Dialect/Linalg/Transforms/Loops.cpp:324`）：

```cpp
void getDependentDialects(DialectRegistry &registry) const override {
  registry.insert<memref::MemRefDialect, scf::SCFDialect>();
}
```

`getDependentDialects` 只负责注册并预加载方言，不负责 external model。如果 pass 还需要 extension，在同一个 hook 里 `registry.addExtension(...)`；pipeline 的 `appendDialectRegistry` 会把 extension 一起带过去。

### `DialectExtension`：方言加载时执行的回调

`DialectExtensionBase` 的契约（`DialectRegistry.h:45`）：`getRequiredDialects()` 返回依赖方言名，`apply(MLIRContext *, MutableArrayRef<Dialect *>)` 执行。类型化的 `DialectExtension<DerivedT, DialectsT...>`（77 行）把参数转换成具体的 `DialectsT *...`。注册方式：

```cpp
registry.addExtension(+[](MLIRContext *ctx, MyDialect *) {
  // 方言加载时执行
});
registry.addExtensions<MyExtension>();
```

裸 lambda 的 `addExtension` 在 `DialectRegistry.h:277`，内部生成一个 `DialectExtension` 子类。

应用时机在 `mlir/lib/IR/Dialect.cpp:269` 和 `318`：

- `getRequiredDialects()` 为空：对每个已加载方言各调用一次；
- 非空：当**所有** required dialect 都已加载时调用一次；
- 如果 extension 在方言已加载后才 `appendDialectRegistry`，`MLIRContext::appendDialectRegistry` 会立刻对已加载方言应用它（`MLIRContext.cpp:454`）。

所以 external model 的注册函数总是写成 `registry.addExtension(+[](MLIRContext *, SomeDialect *) {...})`：只在该方言加载时 attach，不拖慢不相关工具。反过来，context 构造后才 `registry.addExtension` 但不 `ctx.appendDialectRegistry(registry)`，extension 不会生效。

### `registerAllDialects` 与 `--show-dialects`

`mlir/lib/RegisterAllDialects.cpp:114` 注册树内所有方言；164 行开始把**所有 external model** 也注册了：

```cpp
// Register all external models.
affine::registerValueBoundsOpInterfaceExternalModels(registry);
arith::registerBufferDeallocationOpInterfaceExternalModels(registry);
arith::registerBufferizableOpInterfaceExternalModels(registry);
arith::registerValueBoundsOpInterfaceExternalModels(registry);
```

`--show-dialects` 打印 registry 的**可用名字**（`MlirOptMain.cpp:779`）：

```cpp
llvm::outs() << "Available Dialects: ";
interleave(registry.getRegisteredDialectNames(), llvm::outs(), ",");
```

`getRegisteredDialectNames` 只遍历 map（`DialectRegistry.h:218`），不触发 allocator。所以「`--show-dialects` 里有 qtx」只证明 registry 有条目，不证明已加载，更不证明 bytecode 能读。

### 插件：把 registry 插入代码放进 `.so`

flag 定义在 `MlirOptMain.cpp:304`：

```cpp
static cl::list<std::string> dialectPlugins(
    "load-dialect-plugin", cl::desc("Load dialects from plugin library"));
```

加载回调在 389 行：

```cpp
auto plugin = DialectPlugin::load(pluginPath);
if (!plugin) {
  errs() << "Failed to load dialect plugin from '" << pluginPath
         << "'. Request ignored.\n";
  return;
}
plugin.get().registerDialectRegistryCallbacks(registry);
```

`DialectPluginLibraryInfo` 的字段（`mlir/include/mlir/Tools/Plugins/DialectPlugin.h:28`）：API version、插件名、插件版本、`registerDialectRegistryCallbacks(DialectRegistry *)`。入口符号是 `mlirGetDialectPluginInfo`（104 行），API 版本是 `MLIR_PLUGIN_API_VERSION`（`PassPlugin.h:32`，值为 1）。

standalone 的实现（`mlir/examples/standalone/standalone-plugin/standalone-plugin.cpp:25`）：

```cpp
extern "C" LLVM_ATTRIBUTE_WEAK DialectPluginLibraryInfo
mlirGetDialectPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "Standalone", LLVM_VERSION_STRING,
          [](DialectRegistry *registry) {
            registry->insert<mlir::standalone::StandaloneDialect>();
            mlir::standalone::registerPasses();
          }};
}
```

**插件不是魔法**：它拿到同一个 `DialectRegistry &`，做的事情和 `main()` 里的 `registry.insert<...>()` 完全一样。区别只是代码在另一个共享库里，可以不重编 `mlir-opt` 就扩展工具。

## 实测

### 1. 构建 standalone

```bash
cd /tmp/mlir-de-w4
cmake -S standalone -B standalone-build -G Ninja \
  -DMLIR_DIR=/home/ubuntu/llvm/builds/pr-ctpop/lib/cmake/mlir \
  -DLLVM_DIR=/home/ubuntu/llvm/builds/pr-ctpop/lib/cmake/llvm \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DLLVM_ENABLE_ASSERTIONS=ON \
  -DMLIR_INCLUDE_TESTS=OFF
ninja -C standalone-build -j8
```

实测输出（节选）：

```text
[16/20] Linking CXX static library lib/libMLIRStandalone.a
[18/20] Linking CXX shared module lib/StandalonePlugin.so
[19/20] Linking CXX executable bin/standalone-translate
[20/20] Linking CXX executable bin/standalone-opt
```

产物：`standalone-build/lib/StandalonePlugin.so` 和 `standalone-build/bin/standalone-opt`。

### 2. 确认 24.0.0git 的 flag

```bash
BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
$BIN/mlir-opt --version
$BIN/mlir-opt --help 2>&1 | grep -n "load-dialect-plugin\|show-dialects"
```

实测：

```text
LLVM (http://llvm.org/):
  LLVM version 24.0.0git
  Optimized build with assertions.
47:  --load-dialect-plugin=<string>                             - Load dialects from plugin library
122:  --show-dialects                                            - Print the list of registered dialects and exit
```

`--load-dialect-plugin` 在这个版本可用，不需要退回 `standalone-opt`。

### 3. 用 `mlir-opt` 加载 plugin 并运行 standalone op

输入 `/tmp/mlir-de-w4/p13-standalone.mlir`：

```mlir
module {
  func.func @bar() {
    return
  }
  func.func @typed(%arg0: !standalone.custom<"10">) {
    return
  }
}
```

命令：

```bash
$BIN/mlir-opt /tmp/mlir-de-w4/p13-standalone.mlir \
  --load-dialect-plugin=/tmp/mlir-de-w4/standalone-build/lib/StandalonePlugin.so \
  --pass-pipeline="builtin.module(standalone-switch-bar-foo)"
```

实测输出：

```text
module {
  func.func @foo() {
    return
  }
  func.func @typed(%arg0: !standalone.custom<"10">) {
    return
  }
}
```

`@bar` 被 standalone pass 改名为 `@foo`，`!standalone.custom<"10">` 原样保留。方言、类型、pass 都通过 plugin 注册成功。

### 4. `--show-dialects` 的 before/after

不加载 plugin：

```bash
$BIN/mlir-opt --show-dialects 2>&1 | grep -i standalone
```

实测无输出，`grep` 退出码 1。加载 plugin 后：

```bash
$BIN/mlir-opt --show-dialects \
  --load-dialect-plugin=/tmp/mlir-de-w4/standalone-build/lib/StandalonePlugin.so \
  2>&1 | tr ',' '\n' | grep -i standalone
```

实测：

```text
standalone
```

这仍然只证明 registry 有 `standalone` 条目。要证明已加载，得看 `getLoadedDialects()`（第 7 小节）。

### 5. 不加载 plugin 的真实报错

```bash
$BIN/mlir-opt /tmp/mlir-de-w4/p13-standalone.mlir
```

实测 stderr：

```text
/tmp/mlir-de-w4/p13-standalone.mlir:5:39: error: `!"standalone"<"custom<"10">">` type created with unregistered dialect. If this is intended, please call allowUnregisteredDialects() on the MLIRContext, or use -allow-unregistered-dialect with the MLIR opt tool used
  func.func @typed(%arg0: !standalone.custom<"10">) {
                                      ^
```

退出码 1。错误位置正好是第一个 `!standalone.custom`，不是文件开头；这是 lazy loading 的直接证据。

### 6. bytecode：读写两端都要求方言已注册

用 plugin 生成 bytecode：

```bash
$BIN/mlir-opt /tmp/mlir-de-w4/p13-standalone.mlir \
  --load-dialect-plugin=/tmp/mlir-de-w4/standalone-build/lib/StandalonePlugin.so \
  --emit-bytecode -o /tmp/mlir-de-w4/p13-standalone.mlirbc
ls -l /tmp/mlir-de-w4/p13-standalone.mlirbc
```

实测：

```text
-rw-rw-r-- 1 ubuntu ubuntu 297 Nov 26 10:30 /tmp/mlir-de-w4/p13-standalone.mlirbc
```

不带 plugin 读取：

```bash
$BIN/mlir-opt /tmp/mlir-de-w4/p13-standalone.mlirbc
```

实测：

```text
!standalone.custom<"10">:1:13: error: `!"standalone"<"custom<"10">">` type created with unregistered dialect. If this is intended, please call allowUnregisteredDialects() on the MLIRContext, or use -allow-unregistered-dialect with the MLIR opt tool used
!standalone.custom<"10">:1:13: note: in bytecode version 6 produced by: MLIR24.0.0git
```

退出码 1。带 plugin 读取：

```bash
$BIN/mlir-opt /tmp/mlir-de-w4/p13-standalone.mlirbc \
  --load-dialect-plugin=/tmp/mlir-de-w4/standalone-build/lib/StandalonePlugin.so
```

实测输出与第 3 节结构相同，只是 `@bar` 未被改名（没有跑 pass）。bytecode 错误比文本多一条 note，指出 bytecode 版本和 producer。bytecode reader 在构造类型时同样要求方言已注册；它不会因为你曾经用 plugin 生成过文件，就在读取时自动带上 plugin。

### 7. lazy loading 的已加载方言列表

第 12 章的 probe 在 parse 后打印 `ctx.getLoadedDialects()`，registry 只 `insert` 了 `arith`/`func`/`linalg`，没有 `loadAllAvailableDialects()`。实测：

```text
loaded dialects: ub tensor memref math linalg func complex builtin arith affine
```

解释：

- `builtin`：context 构造时强制加载（`MLIRContext.cpp:332`）。
- `arith`、`func`、`linalg`：parser 遇到对应符号时懒加载。
- `affine`、`math`、`memref`、`tensor`：`linalg` 的 `dependentDialects` 在构造时加载。
- `complex`：`tensor` 的 `dependentDialects`。
- `ub`：`memref` 的 `dependentDialects`。

**registry 里有 ≠ 已加载**，而且方言依赖是传递的。你以为只加载了 3 个，实际加载了 10 个。

### 8. `standalone-opt` 作为对照

```bash
/tmp/mlir-de-w4/standalone-build/bin/standalone-opt \
  /tmp/mlir-de-w4/p13-standalone.mlir \
  --pass-pipeline="builtin.module(standalone-switch-bar-foo)"
```

实测输出与 `mlir-opt + plugin` 相同（`@bar` → `@foo`）。`standalone-opt --show-dialects | tr ',' '\n' | grep standalone` 输出：

```text
standalone
```

`standalone-opt` 是「静态注册」基线：它在 `main()` 里直接 `registry.insert<StandaloneDialect>()`，不依赖 plugin。plugin 的价值是让**已有工具**获得同样的注册，而不是替代专用工具。

## 踩雷集锦

### 1. 把 `--show-dialects` 当成「已加载方言」

它只遍历 registry 的 map，不触发 allocator。看到 `qtx` 只能说明「有人 insert 过」，不能说明 context 已经构造了 `QtxDialect`，更不能说明 type parser 已注册。**排查**：在代码里打印 `ctx.getLoadedDialects()` 的 namespace；`--show-dialects` 只作为第一层检查。

### 2. 用 `registerAllDialects` 做最小复现，把缺失的 extension 掩盖掉

`RegisterAllDialects.cpp:164` 把树内所有 external model 一起注册。于是：你的工具只 `insert<QtxDialect>()`、忘了 extension，`mlir-opt` 里却一切正常；测「没注册 extension 会不会 abort」永远不 abort；换到 `qtx-opt` 后 `dyn_cast` 静默返回 false，pass 静默不做优化。**做法**：最小工具显式列方言与 extension；需要全量时再调 `registerAllDialects`。

### 3. 文本能解析，就以为 bytecode 也能读

文本 parser 是惰性的；bytecode reader 在反序列化类型/属性时也要求 dialect 已注册，但错误路径不同：你会看到 `created with unregistered dialect`，并附带 `note: in bytecode version 6 produced by: MLIR24.0.0git`。**结论**：`mlir-opt input.mlir` 成功不代表 `mlir-opt input.mlirbc` 成功；bytecode 场景必须把 plugin/静态注册放在读取之前。

### 4. plugin 加载失败被静默忽略，错误延后到解析

`MlirOptMain.cpp:393` 在 load 失败时只打一行 `Failed to load dialect plugin ... Request ignored`，然后继续解析。路径写错、`.so` 架构不匹配、API version 不对，后面看到的都是 `unregistered dialect`，很容易误判成「方言没注册」，实际是「plugin 根本没加载」。**排查**：先看 stderr 那行；`nm -D plugin.so | grep mlirGetDialectPluginInfo` 确认入口；确认 plugin 与 `mlir-opt` 链接同一套 `libMLIR*.so`。

### 5. 忘记 `getDependentDialects`，单线程正常、多线程 fatal

pass 创建新方言 op 却没注册依赖，在 parser 已加载过该方言的单线程测试里可能正常；一旦 pass manager 在多线程上下文里第一次触发加载，`MLIRContext.cpp:513` 直接 fatal。这条是源码里的硬断言，但本章没有构造触发它的 pass（需要额外写 pass 并放进多线程 pipeline），标记为**源码依据，未实测**。排查时先看 fatal 括号里的方言名，再看对应 pass 的 `getDependentDialects`。

### 6. 在 `initialize()` 里加载方言

`initialize()` 的职责是 `addOperations`/`addTypes`/`addAttributes`。生成的 dialect 构造函数会先加载 `dependentDialects` 再调用 `initialize()`（`LinalgOpsDialect.cpp.inc:20-25`）；把 `getOrLoadDialect` 放进 `initialize()`，会把方言构造变成递归加载：轻则顺序诡异，重则在多线程上下文触发上面的 fatal。**正确位置**：方言级依赖写 ODS 的 `dependentDialects`；pass 级依赖写 `getDependentDialects`。

### 7. 在 context 构造后才 `addExtension`，却忘了 `appendDialectRegistry`

`MLIRContext(registry)` 构造时做的是 `registry.appendTo(...)`（`MLIRContext.cpp:329`），之后对原 `registry` 对象 `addExtension`，context 里的副本不会自动更新。必须再 `ctx.appendDialectRegistry(registry)`，它会对已加载方言立刻应用 extension（453 行）。而且这个 append 不能在多线程执行上下文里做：445 行有 `assert(multiThreadedExecutionContext == 0)`。

## 对比与取舍

| 注册方式 | 适用场景 | 代价 | 主要风险 |
|---|---|---|---|
| `registry.insert<QtxDialect>()` + 自建 `qtx-opt` | 方言主工具、CI、稳定 ABI | 每个工具重编 | 忘记依赖/extension；工具间注册集合漂移 |
| `--load-dialect-plugin` | 用现有 `mlir-opt` 快速验证；下游按需加载 | 需要 `.so`、同版本 MLIR | plugin 失败被忽略；路径/版本不匹配 |
| 专用 `standalone-opt` | 教学、最小复现、无 plugin 环境 | 只能跑本方言 | 与 `mlir-opt` 的行为差异被误认为方言问题 |
| `registerAllDialects` | 全量工具、测试套件 | 启动慢、依赖大 | 掩盖缺失 extension；难做最小复现 |
| `DialectExtension`/external model | 核心方言不依赖上层能力 | 注册时机敏感 | 未 append、未在加载前注册；promised interface abort |

## 注册顺序/依赖方言排查清单

1. **名字在不在 registry？** `mlir-opt --show-dialects | tr ',' '\n' | grep qtx`。没有 → 查 `insert<QtxDialect>()` 或 plugin。
2. **plugin 真的加载了吗？** 看 stderr 有没有 `Failed to load dialect plugin`；`nm -D plugin.so | grep mlirGetDialectPluginInfo`；确认 `MLIR_PLUGIN_API_VERSION` 一致。
3. **registry 在解析前进 context 了吗？** `MLIRContext ctx(registry)` 或 `ctx.appendDialectRegistry(registry)`，必须在 `parseSourceString`/`readBytecode` 之前。
4. **文本还是 bytecode？** 文本惰性加载；bytecode 在读取时就要方言。失败时看 note 里的 producer/version。
5. **pass 的依赖写了吗？** 会创建 qtx op 的 pass 必须在 `getDependentDialects` 里 `insert<QtxDialect>()`；否则多线程 fatal。
6. **`initialize()` 里有没有偷偷加载方言？** 有就删；依赖写 ODS `dependentDialects`。
7. **extension 在 dialect 加载前注册了吗？** 构造 context 前注册，或加载后 `appendDialectRegistry`；注意多线程 assert。
8. **是不是 `registerAllDialects` 掩盖了缺失？** 最小工具改成显式 insert，再跑一次。
9. **方言依赖是否传递？** `linalg` 会带 `tensor` → `complex`、`memref` → `ub`；不要假设只加载了你写的那一个。
10. **promised interface 实现了吗？** assertions 构建里看到 `promised by dialect ... but never implemented`，去查对应 `register*ExternalModels`（第 12 章）。

## 动手练习

1. **复现 lazy loading**：把 `p13-standalone.mlir` 里 `!standalone.custom` 的使用位置换到第一个函数之前（比如 `module` 属性里），观察错误位置变化。
2. **对比 show-dialects 与 loaded**：在 probe 里同时打印 `ctx.getAvailableDialects().size()` 和 `ctx.getLoadedDialects().size()`，解释两个数字为什么不同。
3. **制造 plugin 路径错误**：把 `--load-dialect-plugin` 指向不存在的文件，记录 `Request ignored`，再解释随后的 `unregistered dialect` 不是根因。
4. **bytecode 双向验证**：用 plugin 生成 bytecode，分别在不带/带 plugin 的 `mlir-opt` 里读；用 `xxd | head` 看魔数，确认它不是文本。
5. **写最小 `qtx-opt`**：`main()` 里只 `registry.insert<qtx::QtxDialect>()`，跑一个 `qtx.add`；再故意删掉 `insert`，对比错误消息与 `mlir-opt` 的差异。
6. **验证 extension 时机**：probe 里 context 构造后再 `registry.addExtension`，先不 append，确认 `ValueBoundsOpInterface` 仍为 no；再 `ctx.appendDialectRegistry(registry)`，确认变 yes。

## 本章重点整理

- `DialectRegistry` 是「名字 → (TypeID, allocator)」的 map；allocator 必须调用 `ctx->getOrLoadDialect<Dialect>()`。
- `MLIRContext(registry)` 构造时合并 registry 并强制加载 `builtin`；其他方言按需懒加载。
- 文本 parser 在 op 名、属性、类型第一次出现时调用 `getOrLoadDialect`；错误因此出现在第一次使用处。
- `--show-dialects` 打印 registry 的可用名字，不是已加载方言。
- `Dialect::initialize()` 只注册本方言的 op/type/attr；方言依赖写 ODS `dependentDialects`，在 `initialize()` 之前加载。
- pass 的 `getDependentDialects` 在 pipeline 初始化时预加载方言；漏写会在多线程上下文触发 fatal。
- `DialectExtension` 在 required dialect 全部加载后执行；append registry 时会对已加载方言立即应用。
- `registerAllDialects` 同时注册所有 external model，会掩盖最小工具里缺失的 extension。
- plugin 只是「在 `.so` 里往同一个 `DialectRegistry` insert」；`mlirGetDialectPluginInfo` 是入口，API version 必须匹配。
- bytecode 读取要求在读取时方言已注册；文本解析的惰性不适用于 bytecode。

## 自我检核

- [ ] 我能画出「工具 registry → context 已加载表 → pass dependent 集合」三层，并说出每层由谁填充。
- [ ] 我能解释为什么 `--show-dialects` 里有 qtx，`mlir-opt` 仍可能报 unregistered dialect。
- [ ] 我能说出 `DialectRegistry::insert` 的 allocator 为什么必须调 `getOrLoadDialect`。
- [ ] 我能解释文本 parser 的 lazy loading 发生在哪三个位置（op/attr/type）。
- [ ] 我能解释为什么 `linalg` 加载会连带加载 `complex` 和 `ub`。
- [ ] 我能说出 `getDependentDialects` 缺失时，为什么单线程可能正常、多线程 fatal。
- [ ] 我能解释 plugin 加载失败为什么只打 `Request ignored`，以及后续错误为什么具有误导性。
- [ ] 我能解释 bytecode 读取与文本解析对注册集合的要求差异。
- [ ] 我能按本章清单，从 `--show-dialects` 一路查到 promised interface。

## 延伸阅读

- **[MLIR Defining Dialects](https://mlir.llvm.org/docs/DefiningDialects/)**：方言、op、type/attr 的注册与 ODS `dependentDialects`。重点读 “Dialect Registration” 与 “Dependent Dialects”。
- **[MLIR Pass Management](https://mlir.llvm.org/docs/PassManagement/)**：pass pipeline、`getDependentDialects` 的契约与多线程执行模型。解释第 5 条踩雷。
- **[MLIR Bytecode Format](https://mlir.llvm.org/docs/BytecodeFormat/)**：bytecode 版本、dialect version、producer 字段。解释 `note: in bytecode version 6 produced by ...`。
- **`mlir/include/mlir/IR/DialectRegistry.h`**：`DialectExtensionBase`（45 行）、`DialectExtension`（77 行）、`insert`（160 行）、`appendTo`（206 行）、`addExtension`（277 行）。
- **`mlir/lib/IR/MLIRContext.cpp`**：`getOrLoadDialect`（488 行）、多线程 fatal（513 行）、`appendDialectRegistry`（441 行）。
- **`mlir/lib/AsmParser/Parser.cpp` / `DialectSymbolParser.cpp`**：lazy loading 的三个入口（1556/270/311）。
- **`mlir/lib/RegisterAllDialects.cpp`**：方言列表（114 行）与 external model 列表（164 行）。
- **`mlir/include/mlir/Tools/Plugins/DialectPlugin.h`**：`DialectPluginLibraryInfo` 与 `mlirGetDialectPluginInfo` 的完整契约。
- **[LLVM Programmer's Manual](https://llvm.org/docs/ProgrammersManual.html)**：搜索 “DynamicLibrary”，理解 `DialectPlugin::load` 底层的动态库加载与符号解析。

→ 下一章：[练习 B — 自定义 type/attr + interface + 往返测试](./practice-b-ods-and-interfaces.md)
