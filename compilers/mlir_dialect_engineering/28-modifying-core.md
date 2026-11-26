# Ch 28 — 修改核心：core vs extension

> **目标**：把“这个改动该不该进 `mlir/`”从直觉变成可论证的决策：先判断它触碰的是**核心不变量、生成器/公共接口、还是某个方言的局部语义**，再决定改 `mlir/lib/IR`、`mlir/tools/mlir-tblgen`、`mlir/lib/Dialect/<D>/Extensions`，还是留在下游。读完你能读懂三个真实 `[mlir]` 提交的 diff 形状，能写出可评审的 core change 提案。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（HEAD `a7d90aac02d6`，2026-11-17）。本章三个提交都真实存在于本树，hash 用 `git cat-file -t` 验证过；所有 diff 数字来自 `git show --stat`。
>
> **前置**：Ch 1（源码地图）、Ch 10（ODS 生成物）、Ch 12（traits/interfaces）、Ch 20（conversion）。本章不教“怎么改 core”，而教“什么时候值得改、改完要付什么代价”。

---

## 28.1 为什么需要这个机制

一个方言作者最危险的冲动是：**遇到限制就改 core**。

- verifier 不让我表达某个约束？改 `mlir/lib/IR/Verifier.cpp`。
- ODS 生成的代码不方便？改 `mlir/tools/mlir-tblgen/OpDefinitionsGen.cpp`。
- conversion 的 legality 太严？改 `DialectConversion.cpp`。

这些改动通常能让自己通过，但会把成本转嫁给整个生态：

1. **API/ABI 成本**：core 的头文件被上千个下游文件包含；加一个虚函数、改一个字段布局，可能让下游二进制不兼容。
2. **bytecode 成本**：改 builtin type/attribute 或编码，要考虑 bytecode 版本（`mlir/include/mlir/Bytecode/Encoding.h:53` 当前 `kVersion = 6`）。
3. **生成器成本**：改 ODS 生成器会影响所有方言的生成代码；一个“小改动”可能让下游的 `.inc` 全部变样。
4. **维护成本**：core 的每个行为都被测试和文档覆盖；你改一个默认值，可能要修几十个测试。

反过来，**该改 core 的时候不改**，代价是每个方言都复制一遍同样的逻辑，最后生态里出现 5 个不一致的 verifier。判断标准不是“改动大小”，而是**这个不变量是否属于所有 dialect 的共同契约**。

---

## 28.2 先建立直觉：三层决策

```text
这个改动在维护什么？
├─ 所有 dialect 共享的不变量（SSA、region、type/attr storage、verifier 顺序）
│    → mlir/lib/IR、mlir/include/mlir/IR
├─ 所有 dialect 共享的“声明/生成”机制（ODS、tblgen、接口表）
│    → mlir/include/mlir/IR/*.td、mlir/tools/mlir-tblgen
├─ 某个 dialect 的语义（op 的 verify/fold、类型参数、conversion）
│    → mlir/lib/Dialect/<D>、mlir/lib/Conversion/<Src>To<Dst>
└─ 只是某个下游项目的用法/策略
     → out-of-tree dialect、external model、下游 pass
```

三个真实提交正好落在不同层。它们分别是 2026-11-12、2026-11-02、2026-11-15 的 `[mlir]` 提交（作者 Markus Böck / Markus Böck / Arseniy Obolenskiy），`git cat-file -t` 均返回 `commit`：

| 提交 | 层 | 为什么 |
|---|---|---|
| `377564c29af5` ODS logical sharding | 生成器/公共 schema | 影响所有方言的 `.inc` 切分方式 |
| `ef1b20bebe2c` sharding models → extensions | 库分层/扩展 | 不改变语义，只改变链接依赖 |
| `4762c69841a9` SPIRVToLLVM printf | dialect conversion | 只影响 SPIR-V→LLVM 的一个 pattern |

### 28.2.1 底层机制：从 `.td` 到 `Dialect::initialize()`

“改生成器”这个说法背后是一条固定的五段链。以一个 op 声明为例：

1. **TableGen 解析**：`.td` 里的 `def MyOp : Op<...>` 变成 `RecordKeeper` 里的 `Record`；`Op` 基类、`Arguments`、`Results`、trait 都是 record 之间的引用。
2. **mlir-tblgen 入口**：`-gen-op-decls` 注册在 `OpDefinitionsGen.cpp:4997-5002`，回调是 `emitOpDecls`（`OpDefinitionsGen.cpp:4817-4852`）；`-gen-op-defs` 注册在 `:5003-5007`，回调是 `emitOpDefs`（`:4953-4995`）。
3. **过滤与分片**：两个入口都先调 `getRequestedOpDefinitions`（`OpGenHelpers.cpp:98-132`），按 `-op-partition` 与 include/exclude 过滤；`verifyOpPartitions`（`OpGenHelpers.cpp:68-96`）要求被选中的 op 都有 partition，且 hook 名不冲突。
4. **生成 C++**：decls 走 `emitOpClassDecls`（`OpDefinitionsGen.cpp:4648-4696`）→ `OpEmitter::emitDecl`（`:1094`）；defs 走 `emitOpClassDefs`（`:4714-4758`）→ `OpEmitter::emitDef`（`:1099`）。生成物被 `GET_OP_CLASSES` 宏包住，所以同一个 `.inc` 可以被多个 translation unit 以不同宏展开。
5. **注册**：手写的 `MyDialect::initialize()` 调 `addOperations<MyOp, ...>()`（`Dialect.h:276-284`），展开成 `RegisteredOperationName::insert<Args>(*this)`；partition 模式下则调生成的 `register<Dialect>Operations<Partition>(dialect)`，内部对每个 op 调 `insert`（`OpDefinitionsGen.cpp:4930-4938`）。

这条链决定了“改 core”的成本边界：

- 改 `OpDefinitionsGen.cpp` 的模板字符串，所有方言的 `.inc` 都会变；测试要覆盖 decls、defs、assemblyFormat、properties、partition 五种输出。
- 改 `OpBase.td` 的 `Op` 基类字段（例如新增 `partition`），所有 op 的生成代码都多一个字段/校验；下游重新生成才生效，但旧 `.inc` 可能编译不过。
- 改 `Dialect.h` 的 `addOperations`/`addTypes`，所有方言的 `initialize()` 都受影响；这是 API/ABI 双重成本。
- 只改某个 dialect 的 `assemblyFormat` 或 `hasVerifier`，链条只走到该 dialect 的 `.td`，不需要动生成器。

一个判断技巧：**看这个改动会不会改变“生成的 `.inc` 的形状”**。会，就是生成器/公共 schema 层；不会，就大概率是 dialect 层或下游。

---

## 28.3 案例一：`377564c29af5` — ODS 加“逻辑分片”

### 28.3.1 问题

提交信息把动机说得很清楚（节选）：

```text
Prior to this PR, ODS had one mechanism for sharding which equally split
a `<Dialect>Ops.cpp.inc` file into `n` many TUs ... Since only the
`<Dialect>Ops.cpp.inc` is split, the corresponding `<Dialect>Ops.h.inc`
is still included in each translation unit. For a large dialect like
NVVM or LLVM this leads to **much higher** concurrent memory usage ...
```

旧机制 `-op-shard-count` 只切 `.cpp.inc`，每个 TU 仍然包含完整的 `.h.inc`。`n` 个分片就有 `n` 份头文件解析，内存和 CPU 都上去。这不是某个方言的问题，是**所有大方言的生成器问题**，所以进 core。

### 28.3.2 diff 形状

`git show --stat`：

```text
58 files changed, 1198 insertions(+), 476 deletions(-)
```

关键文件：

- `mlir/include/mlir/IR/DialectBase.td`：新增 `Partition` record。
- `mlir/include/mlir/IR/OpBase.td`：`Op` 新增 `partition` 字段。
- `mlir/tools/mlir-tblgen/OpGenHelpers.cpp`：新增 `-op-partition` 与校验。
- `mlir/tools/mlir-tblgen/OpDefinitionsGen.cpp`：按 partition 生成 decls/defs/注册 hook。
- `mlir/test/mlir-tblgen/op-partitions.td`：生成器测试。
- `mlir/test/lib/Dialect/Test/TestOps.td`：把 Test dialect 拆成 7 个 partition，作为真实使用样例。

`Partition` 的定义要求名字是 C++ 标识符：

```tablegen
// mlir/include/mlir/IR/DialectBase.td:106-113
class Partition<string name> {
  string partitionName = name;
  assert !match(partitionName, "^[A-Za-z_][A-Za-z0-9_]*$"),
         "partition name '" # partitionName # "' is not a C++ identifier";
}
```

op 侧：

```tablegen
// mlir/include/mlir/IR/OpBase.td:364-369
// Optional. The partition of this op. `-gen-op-decls` and `-gen-op-defs`
// generate the ops of one partition at a time with `-op-partition=...`,
// which requires every generated op to be in a partition.
Partition partition = ?;
```

生成器侧的校验很关键（`OpGenHelpers.cpp:65-90`）：一旦用 `-op-partition`，**每个 op 都必须在某个 partition 里**，否则 `PrintFatalError`；指定的 partition 必须至少有一个 op；不同 partition 的注册 hook 名字不能冲突；`-op-partition` 不能和 `-op-shard-count` 同时用。

### 28.3.3 生成物长什么样

运行测试里的 memory partition：

```console
$ mlir-tblgen -gen-op-decls -op-partition=memory \
  -I mlir/test/mlir-tblgen/../../include mlir/test/mlir-tblgen/op-partitions.td
namespace test {
class AddOp;
} // namespace test
namespace test {
class MulOp;
} // namespace test
namespace test {
class FenceOp;
} // namespace test
namespace test {
class LoadOp;
} // namespace test
namespace test {
class StoreOp;
} // namespace test
```

注意：**其他 partition 的 op 被前向声明**（`AddOp`、`MulOp`），只有 memory partition 的 `LoadOp`/`StoreOp`/`FenceOp` 进入 `GET_OP_CLASSES`。这样声明可以互相引用，但每个 TU 不必包含完整头。

defs 侧生成注册 hook：

```console
$ mlir-tblgen -gen-op-defs -op-partition=memory \
  -I mlir/test/mlir-tblgen/../../include mlir/test/mlir-tblgen/op-partitions.td
void test::registerTestDialectOperationsMemory(test::TestDialect *dialect) {
  ::mlir::RegisteredOperationName::insert<test::FenceOp>(*dialect);
  ::mlir::RegisteredOperationName::insert<test::LoadOp>(*dialect);
  ::mlir::RegisteredOperationName::insert<test::StoreOp>(*dialect);
}
```

按名字排序的第一个 partition 还负责生成 umbrella hook `registerTestDialectOperations`，依次调用各 partition 的 hook（`OpDefinitionsGen.cpp:4898-4940`）。这样 dialect 的 `initialize()` 仍然只调一个函数，下游不需要知道 partition 的划分。

### 28.3.4 测试

`mlir/test/mlir-tblgen/op-partitions.td:1-84` 用 5 条 `RUN:` 覆盖：

```mlir
// RUN: mlir-tblgen -gen-op-decls -op-partition=memory ... | FileCheck %s --check-prefix=DECLS
// RUN: mlir-tblgen -gen-op-defs -op-partition=memory ... | FileCheck %s --check-prefix=DEFS
// RUN: mlir-tblgen -gen-op-defs -op-partition=Arith ... | FileCheck %s --check-prefix=FIRST
// RUN: mlir-tblgen -gen-op-decls ... | FileCheck %s --check-prefix=ALL-DECLS
// RUN: mlir-tblgen -gen-op-defs ... | FileCheck %s --check-prefix=ALL-DEFS
```

它验证的不只是“输出里有 LoadOp”，还验证：

- 其他 partition 的 op 只被前向声明，不进入 `GET_OP_CLASSES`。
- memory 的 hook 只注册 memory 的 op。
- 第一个 partition 生成 umbrella hook。
- 不带 `-op-partition` 时，partition 被忽略，仍然生成完整的 `GET_OP_LIST`。

### 28.3.5 review 关注点

如果这个提交在你面前，值得问：

1. **partition 名字的约束**是否足够？只校验 C++ 标识符，不校验跨 dialect 冲突；hook 名由 `register<Dialect>Operations<Partition>` 拼出来，两个 dialect 的 partition 同名不会冲突（有 dialect 前缀），但同一 dialect 的两个 partition 会。
2. **前向声明的作用域**：`emitOtherOpPartitionForwardDecls` 按 op 的 C++ namespace 逐个 `namespace` 打开；如果同一个 dialect 的 op 分布在多个 namespace，会不会重复/错位？
3. **生成顺序**：`getAllOpPartitions` 排序后用 `partitions.front()` 决定 umbrella hook 的归属；新增 partition 可能改变“谁生成 umbrella”，这是生成物稳定性风险。
4. **错误路径**：`-op-partition` 与 `-op-shard-count` 同时用直接 fatal；下游构建脚本如果两个都传，会在生成阶段失败，而不是编译阶段。
5. **文档**：`mlir/docs/DefiningDialects/Operations.md:1375` 新增了 “Logical Sharding with Op Partitions”，必须和生成器行为同步。

---

## 28.4 案例二：`ef1b20bebe2c` — 把 interface 实现移到 extension library

### 28.4.1 问题

提交信息：

```text
The external sharding models of Arith, Linalg and Tosa were compiled
into `MLIRArithTransforms`, `MLIRLinalgTransforms` and
`MLIRTosaShardingInterfaceImpl`, so every user of these libraries linked
the Shard dialect, `MLIRShardingInterface` ... even when sharding is never used.
```

这是典型的**分层问题**：interface 实现是“可选能力”，却被打进了“所有人都会链接的 transforms 库”。用户不关心 sharding，也要拖进 Shard dialect 的依赖。

### 28.4.2 diff 形状

```text
25 files changed, 254 insertions(+), 58 deletions(-)
```

关键动作：

- 新增 `mlir/include/mlir/Dialect/Arith/Extensions/AllExtensions.h`（以及 Linalg/Tosa 的同名文件）。
- 新增 `mlir/lib/Dialect/Arith/Extensions/AllExtensions.cpp`，里面只做：

```cpp
// mlir/lib/Dialect/Arith/Extensions/AllExtensions.cpp:14-16
void mlir::arith::registerAllExtensions(DialectRegistry &registry) {
  registerShardingInterfaceExternalModels(registry);
}
```

- 把 `ShardingInterfaceImpl.cpp` 从 `lib/Dialect/Arith/Transforms/` 移到 `lib/Dialect/Arith/Extensions/`，并用 `add_mlir_extension_library` 建独立库（`lib/Dialect/Arith/Extensions/CMakeLists.txt:6`）。
- 从 `mlir/lib/RegisterAllDialects.cpp` 删掉 `arith::registerShardingInterfaceExternalModels` / `tosa::registerShardingInterfaceExternalModels` 的调用。
- 在 `mlir/lib/RegisterAllExtensions.cpp:83,88,90` 加上 `arith::registerAllExtensions` / `linalg::registerAllExtensions` / `tosa::registerAllExtensions`。

### 28.4.3 兼容性陷阱

这是本章最值得记住的一条：**`registerAllDialects` 不再隐式注册 sharding 的 external model**。

下游代码如果原来写：

```cpp
DialectRegistry registry;
registerAllDialects(registry);   // 以前顺带注册了 arith sharding
MLIRContext context(registry);
```

升级后，`arith::ShardingInterface` 的 external model 不在 registry 里；`context.getLoadedDialect<arith::ArithDialect>()` 仍然成功，但 `dyn_cast<ShardingInterface>(op)` 会失败。**没有编译错误，没有链接错误，只有运行时行为变化**。正确写法是显式调用：

```cpp
registerAllDialects(registry);
arith::registerAllExtensions(registry);  // 或 registerAllExtensions(registry)
```

review 时应该问：

1. 这个行为变化有没有进 release notes？`registerAllDialects` 的契约是否明确说“只注册 dialect，不注册 extension”？如果没有，下游会踩。
2. 有没有一个“只链接 `MLIRArithDialect`、不链接 Shard”的构建测试？这个提交的收益就是“不链接 Shard”，但 diff 里没有新增 lit 测试（`git show --stat` 只有头文件/CMake/注册代码）。至少要有一个 CMake target 或链接检查证明依赖真的断了。
3. `registerAllExtensions` 的命名是否会和已有的 `registerAllDialects` 混淆？两者都在 `mlir/lib/RegisterAll*.cpp`，工具作者需要知道该调哪个。
4. `add_mlir_extension_library` 的链接语义：它是 `PUBLIC` 还是 `PRIVATE`？如果下游链接 `MLIRArithAllExtensions`，会不会又把 Shard 拖回来？这是“扩展库”设计的关键。

### 28.4.4 为什么不是 core

这个提交没有改 IR、没有改 verifier、没有改 bytecode、没有改 ODS 生成逻辑。它只是把**已经存在的 external model** 从“transforms 库”搬到“extension 库”，并改注册入口。它进的是 `mlir/lib/Dialect/.../Extensions`，不是 `mlir/lib/IR`。判断依据：**改动不改变任何 IR 语义，只改变链接/注册边界**。

---

## 28.5 案例三：`4762c69841a9` — SPIRVToLLVM 的 `CL.printf`

### 28.5.1 问题

`spirv.CL.printf` 是可变参数调用，但 `SPIRVToLLVM` 没有对应 pattern。原有 helper 只能创建固定参数函数：

```cpp
// 修改前（提交 diff 的 - 侧）
static LLVM::LLVMFuncOp lookupOrCreateSPIRVFn(Operation *symbolTable,
                                              StringRef name,
                                              ArrayRef<Type> paramTypes,
                                              Type resultType,
                                              bool convergent = true);
```

`printf` 需要 `(!llvm.ptr, ...) -> i32`，即 variadic function type。

### 28.5.2 diff 形状

```text
2 files changed, 49 insertions(+), 6 deletions(-)
 mlir/lib/Conversion/SPIRVToLLVM/SPIRVToLLVM.cpp    | 40 ++++++++++++++++++----
 mlir/test/Conversion/SPIRVToLLVM/cl-ops-to-llvm.mlir | 15 ++++++++
```

核心改动：

1. helper 增加 `bool isVarArg = false` 参数，并传给 `LLVM::LLVMFunctionType::get`（`SPIRVToLLVM.cpp:1482-1500`；`isVarArg` 形参在 `:1485`，传入 `LLVMFunctionType::get` 在 `:1494`）。
2. 新增 `CLPrintfPattern`（`SPIRVToLLVM.cpp:2128`）：

```cpp
LLVM::LLVMFuncOp func =
    lookupOrCreateSPIRVFn(symbolTable, "printf", {formatType}, dstType,
                          /*convergent=*/false, /*isVarArg=*/true);
if (func.getFunctionType() !=
    LLVM::LLVMFunctionType::get(dstType, formatType, /*isVarArg=*/true))
  return rewriter.notifyMatchFailure(op, "printf signature mismatch");
```

3. 在 pattern 列表里注册 `CLPrintfPattern`（`SPIRVToLLVM.cpp:2660`）。

### 28.5.3 为什么要有 signature mismatch 检查

如果 module 里已经有一个同名 `printf`，但签名不同（例如 `(ptr) -> void`），直接调用会生成非法的 `llvm.call`。pattern 选择 `notifyMatchFailure`，让 conversion 失败，而不是生成坏 IR。这是 conversion pattern 的正确姿势：**宁可 legality 失败，也不要 materialize 一个 verifier 会拒绝的 op**。

review 关注点：

1. `getParentWithTrait<OpTrait::SymbolTable>()` 如果返回 null（op 不在 symbol table 里），`lookupOrCreateSPIRVFn` 会解引用空指针。现有其他 pattern 也这么写，但新 pattern 应该加防御或至少注释契约。
2. `convergent=false` 是否正确？`printf` 不是 convergent op；设为 false 合理。`no_unwind`/`will_return` 由 helper 统一设置，和现有 SPIR-V builtin 一致。
3. 已有 `printf` 声明但签名不同的场景，是“失败”还是“复用/升级声明”？提交选择失败，避免改用户已有的符号；review 要确认 conversion 的失败信息足够定位。
4. 测试是否覆盖“无参数 printf”和“带参数 printf”两种调用？`cl-ops-to-llvm.mlir:217-222` 覆盖了，且 `:4` 检查了 `llvm.func ... @printf(!llvm.ptr, ...) -> i32`。

### 28.5.4 为什么不是 core

这是 `mlir/lib/Conversion/SPIRVToLLVM/` 里的一个 pattern：只影响 SPIR-V 到 LLVM 的降级，不影响 IR 对象模型、verifier、bytecode 或 ODS。它应该留在 conversion 目录，由 SPIR-V 的维护者 review。

---

## 28.6 改 core 的兼容性成本

### 28.6.1 C++ API / ABI

- 改 `mlir/include/mlir/IR/*.h` 的类布局、虚函数表、枚举值，会破坏下游 ABI（尤其是 `BUILD_SHARED_LIBS=ON` 的插件）。
- 加一个纯虚方法到 interface，所有实现者都要改；加一个带默认实现的虚方法，ABI 仍可能变。
- 加一个 ODS 字段（如 `Op::partition`）本身是生成器输入，不改 C++ ABI；但它会改变生成的 `.inc`，下游重新生成后可能编译失败（例如 partition 校验）。

### 28.6.2 生成物 / 构建系统

- `-op-partition` 要求每个 op 都在 partition；下游如果只想给部分 op 分片，会被 fatal 拒绝。
- 新的 `register<Dialect>Operations<Partition>` hook 改变 `initialize()` 的调用形状；下游手写的 `initialize()` 如果直接 `addOperations<...>`，需要迁移到 umbrella hook。
- `add_mlir_extension_library` 改变链接边界；下游的 CMake 需要显式链接新的 extension 库，否则运行时才发现 interface 缺失。

### 28.6.3 bytecode

- 新增一个 dialect/op 通常**不需要**改 core bytecode 版本；bytecode 按 dialect 名字/op 名字编码，未知 dialect 可以走 fallback（取决于 reader 配置）。
- 改 builtin type/attribute 的编码、properties 的 schema，才需要动版本。当前 `Encoding.h:53` 是 `kVersion = 6`；`BytecodeFormat.md:14-26` 说明 dialect 可以有自己的版本，用 `--emit-bytecode-dialect-version=<dialect>=<version>` 选择。
- 兼容性测试要覆盖“旧版本读新 IR”和“新版本读旧 IR”两个方向；只测 roundtrip 不够。

### 28.6.4 下游 dialect

- 如果你改的是 verifier 顺序、`Operation::erase` 语义、`TypeConverter` 的 materialization，所有下游 dialect 的测试都可能变。
- 如果你改的是某个 dialect 的 conversion pattern，影响面通常限于该 dialect 的测试；但仍要检查共享 helper（如 `lookupOrCreateSPIRVFn`）的其他调用者。

---

## 28.7 一个改动该进哪个目录

| 改动内容 | 放哪 | 判断依据 | 反例 |
|---|---|---|---|
| SSA/region/block 不变量、`Operation` 布局 | `mlir/lib/IR`、`mlir/include/mlir/IR` | 所有 dialect 共享，verifier/遍历器直接依赖 | 某个方言的 op 语义 |
| Type/Attribute storage、uniquing | `mlir/lib/IR`、`mlir/include/mlir/Support` | identity/hash/生命周期是全局契约 | 某个类型的参数校验 |
| ODS 语法、生成器、接口表 | `mlir/include/mlir/IR/*.td`、`mlir/tools/mlir-tblgen` | 影响所有 `.inc` 与下游生成 | 单个 dialect 的 `assemblyFormat` |
| 某个 op 的 verify/fold/parse/print | `mlir/lib/Dialect/<D>`、`mlir/include/mlir/Dialect/<D>` | 只影响该 dialect 的语义 | 改 verifier 的全局顺序 |
| interface 的 external model | `mlir/lib/Dialect/<D>/Extensions` | 可选能力，不应污染主库依赖 | 把 model 塞进 Transforms |
| Source→Target 降级 | `mlir/lib/Conversion/<S>To<T>` | 只影响一对 dialect | 改 `DialectConversion` 的 legality |
| 下游项目策略/方言 | out-of-tree | 上游不需要知道你的业务 | 把业务 op 加进 builtin |

一个快速自检：**如果这个改动删掉后，只有你的项目受影响，它就不该进 core；如果删掉后，多个 dialect 会各自实现一遍同样的不变量，它才该进 core。**

---

## 28.8 “core change 提案”模板

把下面这段直接抄进 PR 描述或设计文档，逐项填。填不出来的项，通常说明改动还没想清楚。

```markdown
## 问题
（一段话：哪个不变量/接口/生成物不够用？给出最小复现或下游案例。）

## 契约
（这个改动要维护的全局不变量是什么？用一句话写清“所有 dialect 都可以依赖它”。）

## 为什么必须在 core
（列出至少两个下游 dialect/项目会受益；如果只有一个，考虑 extension/out-of-tree。）

## 影响面
- C++ API/ABI：
- 生成物（.inc/CMake target）：
- bytecode/version：
- 下游 dialect/工具：
- 测试/文档：

## 测试
（新增/修改哪些 lit、单测、生成器测试？负控是什么？）

## 替代方案
（为什么 external model / 下游 pass / 新 dialect 不够？）

## 迁移与回滚
（下游需要改什么？能否用兼容层？出问题怎么回滚？）
```

以本章三个提交为例：

- `377564c29af5` 的“契约”是“所有方言的 op 声明可以按作者定义的分区切分，且注册入口不变”；影响面是生成器 + 所有使用 `-op-partition` 的下游；测试是 `op-partitions.td`。
- `ef1b20bebe2c` 的“契约”是“`registerAllDialects` 只注册 dialect，extension 由 `registerAllExtensions` 显式注册”；影响面是链接依赖 + 下游注册代码；测试缺口是“没有链接级测试”。
- `4762c69841a9` 的“契约”是“`spirv.CL.printf` 可以降到合法的 variadic `llvm.call`”；影响面限于 SPIRVToLLVM；测试是两条调用（有参/无参）。

---

## 28.9 踩雷集锦

### 雷 1：直接改生成的 `.inc`

`.inc` 是 `mlir-tblgen` 的产物，下一次构建会被覆盖。后果：本地测试通过，提交后 CI 重新生成，改动消失；更糟的是你基于旧生成物改了手写代码，重新生成后编译失败。正确入口是 `.td` 或生成器。

### 雷 2：把业务 op 加进 builtin/core

`builtin` 是“所有 MLIR 程序都默认加载”的 dialect；把 qtx 的 op 加进去，所有不关心量化的项目都要拖上你的语义。后果：core 的 verifier/bytecode/测试面扩大，上游 review 会拒绝。正确做法是独立 dialect + 按需注册（Ch 13）。

### 雷 3：`-op-partition` 下漏给 op 设 partition

生成器会直接 `PrintFatalError`：

```text
op 'X' is in no partition, but its ops are generated by partition with -op-partition
```

后果：构建在 tblgen 阶段失败，错误指向 `.td` 而不是 C++。迁移到 partition 时，先给基类设默认 partition，再逐个覆盖。

### 雷 4：把 registration 从 `registerAllDialects` 移走却不写 release note

`ef1b20bebe2c` 的行为变化是静默的：下游仍然能编译、能加载 dialect，只是 `dyn_cast<ShardingInterface>` 失败。后果：运行时才出现“interface 不存在”，很难定位到一次注册重构。移动注册入口时，必须在 release notes/迁移指南里写“原来隐式注册的 X 现在要显式调用 Y”。

### 雷 5：conversion pattern 生成非法 call 而不是失败

`CLPrintfPattern` 先检查已有 `printf` 的签名，不匹配就 `notifyMatchFailure`。如果省略这个检查，`llvm.call` 的 callee 类型和实参不匹配，verifier 会在后面报错，但错误位置离 pattern 很远。后果：调试时间翻倍；正确做法是 pattern 内尽早失败并给出 `notifyMatchFailure` 原因。

### 雷 6：以为加 op 一定要 bump bytecode 版本

新增 dialect/op 通常不需要改 core bytecode 版本；只有改 builtin 编码、properties schema、类型布局才需要。后果：你为了一个普通 op 改了 `Encoding.h` 的 `kVersion`，导致所有旧 reader 拒绝新文件。先读 `BytecodeFormat.md:14-26` 的 dialect version 机制，再决定。

---

## 28.10 对比与取舍

| 方案 | 适用 | 成本 | 不适用 |
|---|---|---|---|
| 改 core IR/verifier | 所有 dialect 共享的不变量 | 高：API/ABI、测试、下游 | 单个方言的语义 |
| 改 ODS/生成器 | 声明/生成机制对所有方言都成立 | 高：生成物变化、下游重生成 | 只为一个方言的格式需求 |
| 新 dialect | 语义自足、需要独立版本/注册 | 中：实现 + 文档 + 测试 | 只是给现有 op 加一个 pattern |
| external model / extension | 可选能力、跨 dialect 复用 | 中：链接边界、注册入口 | 需要改 op 的存储/布局 |
| 下游 pass | 只服务自己的 pipeline | 低：不进上游 | 需要上游工具默认支持 |
| conversion pattern | Source→Target 的局部降级 | 低：影响面窄 | 需要改 legality 框架本身 |

---

## 28.11 动手练习

1. **跑一次生成器**：用 `mlir-tblgen -gen-op-decls -op-partition=memory` 跑 `op-partitions.td`，再跑一次不带 `-op-partition`，diff 两份输出，指出哪些 op 从“完整声明”变成“前向声明”。
2. **读一个提交的测试**：打开 `mlir/test/mlir-tblgen/op-partitions.td`，说明 `FIRST` 前缀为什么专门验证“第一个 partition 生成 umbrella hook”；如果新增一个字母序更靠前的 partition，哪些 CHECK 会变？
3. **分类三个改动**：把 `377564c29af5`、`ef1b20bebe2c`、`4762c69841a9` 分别填进 28.7 的表，写出“放哪/判断依据/反例”。
4. **找一次静默行为变化**：在 `ef1b20bebe2c` 的 diff 里找出所有从 `registerAllDialects` 删除的调用，写出下游迁移前后的代码对比，并解释为什么编译器不会报错。
5. **写一份提案**：假设你要给 qtx 加一个 `qtx.round_mode` 的全局配置，判断它该进 core、qtx dialect、还是下游 pass；用 28.8 的模板写半页，重点写“为什么必须在 core”或“为什么不必”。

---

## 28.12 本章重点整理

- 改 core 的判断标准是“所有 dialect 共享的不变量/生成机制”，不是“改动大小”。
- ODS partition 属于生成器/公共 schema：`Partition`（`DialectBase.td:106`）、`Op::partition`（`OpBase.td:368`）、`-op-partition`（`OpGenHelpers.cpp:40`）。
- `-op-partition` 要求每个 op 都在 partition，且不能和 `-op-shard-count` 同用；错误在 tblgen 阶段。
- `ef1b20bebe2c` 是库分层改动：`registerAllDialects` 不再隐式注册 sharding external model，下游要显式 `registerAllExtensions`；这是静默行为变化。
- `4762c69841a9` 是 conversion pattern：variadic function type + 已有符号签名检查；pattern 内失败优于生成非法 IR。
- 兼容性成本分四块：C++ API/ABI、生成物/CMake、bytecode 版本、下游 dialect 行为。
- core change 提案必须写清“契约、影响面、测试、替代方案、迁移/回滚”；填不出来的项就是风险。

---

## 28.13 自我检核

- [ ] 我能用一句话说出“什么改动该进 core”，并给出一个反例。
- [ ] 我能解释 `-op-partition` 与 `-op-shard-count` 的区别，以及为什么前者要求所有 op 都分区。
- [ ] 我知道 `Partition`/`Op::partition`/`-op-partition` 分别在哪个文件、哪一行。
- [ ] 我能解释 `ef1b20bebe2c` 为什么是静默行为变化，下游要怎么迁移。
- [ ] 我能说出 `CLPrintfPattern` 为什么需要 signature mismatch 检查。
- [ ] 我能列出改 core 的四类兼容性成本，并各举一个例子。
- [ ] 我能把一个新的 qtx 需求分类到 core/dialect/extension/downstream，并说明理由。
- [ ] 我能用 28.8 的模板写出一页可评审的提案。

---

## 28.14 延伸阅读

- **`377564c29af5`**（`git show 377564c29af5`）：读提交信息里的内存/时间表，再看 `OpGenHelpers.cpp:68-132` 的校验与 `OpDefinitionsGen.cpp:4898-4940` 的 hook 生成（调用点在 `:4962-4966`）；对照 `mlir/docs/DefiningDialects/Operations.md:1375` 的文档。
- **`ef1b20bebe2c`**（`git show ef1b20bebe2c`）：重点看 `mlir/lib/RegisterAllDialects.cpp` 删除的 4 行、`mlir/lib/RegisterAllExtensions.cpp:78-90` 新增的调用，以及 `add_mlir_extension_library` 的 CMake 定义。
- **`4762c69841a9`**（`git show 4762c69841a9`）：读 `SPIRVToLLVM.cpp:1482-1511` 的 helper 和 `:2128-2155` 的 pattern；对照 `mlir/test/Conversion/SPIRVToLLVM/cl-ops-to-llvm.mlir:4,217-222` 的 CHECK。
- **`mlir/include/mlir/Bytecode/Encoding.h:53`** 与 **`mlir/docs/BytecodeFormat.md:14-26`**：bytecode 版本与 dialect version 的边界；判断你的改动要不要 bump 版本。
- **`mlir/docs/PassManagement.md`** 与 **`mlir/docs/DefiningDialects/`**：core 行为的公开契约；改 core 前先确认文档是否已经承诺了另一种行为。
- **[LLVM 的 “How to submit a patch”](https://llvm.org/docs/Contributing.html)**：补丁形状、测试要求、review 流程；Ch 30 会展开 MLIR 特有的部分。

---

→ 下一章：[Ch 29 — 文档、版本与 release notes](./29-docs-versioning.md)
