# 练习 B — 自定义 type/attr + interface + 往返测试

> **目标**：从零交付一个能独立构建、能 parse/print、能被接口查询的 out-of-tree 方言。你要亲手走完 ODS 的整条生成链：`.td` 记录 → `mlir-tblgen` 产物 → 注册 → 运行时 `dyn_cast<Interface>`。完成后你应该能回答：TypeDef 的参数怎样变成 storage key？EnumAttr 与字符串属性差在哪？`InferTypeOpInterface` 的结果类型省略是谁在什么时候补上的？自定义 op interface 的 `Trait` 与 `dyn_cast` 各做什么？
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`（LLVM/MLIR `24.0.0git`，assertions ON），`QTX=/tmp/qtx-build/bin/qtx-opt`。实验目录 `/tmp/mlir-de-w10/b/`。本章所有构建、命令与输出均为本机实测；参考实现叫 `fxa`，你的名字与语义应当不同。
>
> **前置**：Ch 9（ODS 语言）、Ch 10（生成代码）、Ch 11（assemblyFormat）、Ch 12（traits 与 interfaces）、Ch 13（方言注册）。你需要会写 `TypeDef`/`Op`/`OpInterface`，并能读懂生成的头文件。

---

## B.1 任务与验收

在 `/tmp/mlir-de-w10/b/` 下从零建一个 out-of-tree 方言工程。**不要复制 `qtx/`，也不要复制 `mlir/examples/standalone/` 的目录内容**；可以读它们的 CMake 与目录布局，但类型名、op 名、语义由你设计。最低要求：

1. 一个参数化 type，至少两个参数，其中至少一个是属性参数（不是 `Type`、不是字符串），并配一个 `EnumAttr`。
2. 两个 op：一个实现 `InferTypeOpInterface`（结果类型可从 operand 推出，文本里可省略）；另一个实现一个自定义 op interface（或 `MemoryEffectOpInterface`），并能被 `dyn_cast` 查询。
3. `assemblyFormat` 往返：`opt %s | opt | FileCheck` 与两次输出 `diff`；类型与属性在输出中保持完整前缀。
4. 负控：`-split-input-file -verify-diagnostics` 覆盖类型参数与两个 op 的规则，至少 6 条。
5. 一个 C++ 小 driver：构造 op，`dyn_cast` 自定义接口，打印接口查询结果。

验收矩阵：

| # | 交付物 | 验收命令 | 通过标准 |
|---|---|---|---|
| B1 | 工程可配置、可构建 | `cmake -S "$LAB/acc" -B "$LAB/acc/build" -G Ninja -DMLIR_DIR=... -DLLVM_DIR=...` + `ninja -C ... fxa-opt` | 生成 `bin/fxa-opt`，无未定义符号 |
| B2 | 类型/属性/op 往返 | `"$LAB/acc/build/bin/fxa-opt" "$LAB/rt.mlir"` | 输出中的 `!fxa.num<...>` 与 `#fxa.mode<...>` 前缀完整 |
| B3 | InferType | `"$LAB/acc/build/bin/fxa-opt" "$LAB/rt.mlir"` | 省略结果类型的 `fxa.widen` 被补成 `si16 -> si32` |
| B4 | 自定义接口 | `"$LAB/acc/build/bin/fxa-inspect"` | `add` 为 1、`widen` 为 0，且能打印 mode |
| B5 | 负控 | `"$LAB/acc/build/bin/fxa-opt" -split-input-file -verify-diagnostics "$LAB/acc/test/IR/invalid.mlir"` | 退出码 0 |
| B6 | lit | `ninja -C "$LAB/acc/build" check-fxa` | 2 个测试全过 |

`$LAB/acc` 是参考实现路径；你用自己的工程名时替换即可。下文的 `fxa` 只是「一个可行答案」，不是要求照抄的规格。

---

## B.2 先建立直觉：一条 `.td` 记录会变成什么

ODS 不是「写声明」，而是「生成一组你必须注册的 C++ 实体」。同一个 `FxaOps.td` 会被 `mlir-tblgen` 以不同 `-gen-*` 参数读多遍，产出不同文件：

```text
FxaOps.td
 ├─ -gen-dialect-decls/defs     → FxaOpsDialect.h.inc / .cpp.inc   （方言类）
 ├─ -gen-op-decls/defs         → FxaOps.h.inc / .cpp.inc          （op 类）
 ├─ -gen-attrdef-decls/defs    → FxaOpsAttributes.h.inc / .cpp.inc（EnumAttr 的 C++ 类）
 ├─ -gen-enum-decls/defs       → FxaOpsEnums.h.inc / .cpp.inc     （enum class + stringify）
 ├─ -gen-typedef-decls/defs    → FxaOpsTypes.h.inc / .cpp.inc     （Type 类与 storage）

FxaInterfaces.td（单独一次 tblgen 调用）
 └─ -gen-op-interface-decls/defs → FxaOpsInterfaces.h.inc / .cpp.inc（接口类）
```

三个关键机制：

1. **Type 参数就是 uniquing 的键**。`parameters = (ins "::mlir::Type":$storage, "::mlir::fxa::OverflowModeAttr":$mode)` 会生成 storage 结构、hash、相等比较和 `get`/`getChecked`。参数里有属性时，属性本身也是 uniqued 的，所以「相同参数 → 相同 Type 指针」是两层 uniquing 叠加的结果。
2. **`EnumAttr` 是属性，不是字符串**。`#fxa.mode<sat>` 在 IR 里是一个 `OverflowModeAttr`，运行时 `.getValue()` 返回 `OverflowMode` 枚举。字符串属性无法在 C++ 侧做穷尽 `switch`，也无法在 parse 期拒绝未声明的值。
3. **接口是「Trait + Concept/Model」**。`DeclareOpInterfaceMethods<Fxa_OverflowModeOpInterface>` 让 op 类继承 `Interface::Trait`，并声明方法；你只负责写方法体。`dyn_cast<Interface>(op)` 查的是 op 注册表里的接口映射，不是 C++ RTTI。

这里有一个 24.0 的生成器边界，必须在写 CMake 前知道：`-gen-op-interface-*` **只生成顶层 `.td` 文件里定义的接口**。`mlir/tools/mlir-tblgen/OpInterfacesGen.cpp:88-90` 明确过滤掉定义在其他文件里的接口：

```cpp
// Ignore interfaces defined outside of the top-level file.
return llvm::SrcMgr.FindBufferContainingLoc(def->getLoc()[0]) !=
       llvm::SrcMgr.getMainFileID();
```

所以接口不能只被 `FxaOps.td` include，必须给 `FxaInterfaces.td` 单独一次 `mlir_tablegen` 调用，否则生成文件只有 8 行头注释。

---

## B.3 分步实作（5 步）

### 准备：目录、CMake 与一次空构建

参考布局（与 qtx 同构，但文件更少）：

```text
$LAB/acc/
├── CMakeLists.txt
├── include/fxa/IR/{FxaDialect.td,FxaTypes.td,FxaInterfaces.td,FxaOps.td,*.h}
├── lib/IR/{FxaDialect.cpp,FxaTypes.cpp,FxaOps.cpp}
├── tools/fxa-opt/fxa-opt.cpp
├── tools/fxa-inspect/fxa-inspect.cpp
└── test/{lit.cfg.py,lit.site.cfg.py.in,IR/*.mlir}
```

顶层 CMake 与 qtx 一样：`find_package(MLIR REQUIRED CONFIG)`、`include(AddMLIR)`、`add_subdirectory(include/lib/tools/test)`。配置命令：

```console
$ export BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
$ export LAB=/tmp/mlir-de-w10/b
$ cmake -S "$LAB/acc" -B "$LAB/acc/build" -G Ninja \
>   -DMLIR_DIR="$BIN/../lib/cmake/mlir" \
>   -DLLVM_DIR="$BIN/../lib/cmake/llvm" \
>   -DCMAKE_BUILD_TYPE=Release
$ ninja -C "$LAB/acc/build" fxa-opt fxa-inspect
```

本机首次配置 + 构建约 6 秒。先让最小方言（`FxaDialect` + `fxa-opt`）链接通过，再逐个加 type/op；每加一个 `hasVerifier`/`DeclareOpInterfaceMethods`，都重新构建一次，这样错误只可能来自刚加的那一项。

### 第 1 步：dialect + EnumAttr + 参数化 type

下面的步骤用参考实现 `fxa` 的名字与语义走一遍；在你的工程里可以换方言名、换枚举值、换 op 语义，只要满足 B.1 的结构要求。

先写 `FxaDialect.td`：方言名、C++ 命名空间、默认 type/attr parser，以及 `registerTypes()` 的声明。再写 `I32EnumAttr` + `EnumAttr`：

```tablegen
def Fxa_Mode : I32EnumAttr<"OverflowMode", "overflow behaviour", [
  I32EnumAttrCase<"Saturating", 0, "sat">,
  I32EnumAttrCase<"Wrap", 1, "wrap">]>
{
  let genSpecializedAttr = 0;
  let cppNamespace = "::mlir::fxa";
}
def Fxa_ModeAttr : EnumAttr<Fxa_Dialect, Fxa_Mode, "mode">;
```

type 至少两个参数，其中 `mode` 是属性参数：

```tablegen
def Fxa_NumType : Fxa_Type<"Num", "num"> {
  let parameters = (ins "::mlir::Type":$storage,
                        "::mlir::fxa::OverflowModeAttr":$mode);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}
```

`genVerifyDecl = 1` 会生成 `NumType::verify(emitError, storage, mode)` 的调用点；你在 `.cpp` 里实现它。**类型级规则必须在这里**，因为非法参数根本不应该构造出类型对象。

### 第 2 步：两个 op，一个推类型、一个挂接口

```tablegen
def Fxa_WidenOp : Fxa_Op<"widen",
    [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let arguments = (ins Fxa_NumType:$input);
  let results = (outs Fxa_NumType:$result);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def Fxa_AddOp : Fxa_Op<"add",
    [Pure, DeclareOpInterfaceMethods<Fxa_OverflowModeOpInterface>]> {
  let arguments = (ins Fxa_NumType:$lhs, Fxa_NumType:$rhs);
  let results = (outs Fxa_NumType:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` custom<FxaNumType>(type($lhs)) `,`
      custom<FxaNumType>(type($rhs)) `->` custom<FxaNumType>(type($result))
  }];
  let hasVerifier = 1;
}
```

把合法样例写到 `$LAB/rt.mlir`，它同时覆盖显式与省略结果类型两种写法：

```mlir
func.func @widen(%x: !fxa.num<si16, #fxa.mode<sat>>) -> !fxa.num<si32, #fxa.mode<sat>> {
  %0 = fxa.widen %x : !fxa.num<si16, #fxa.mode<sat>> -> !fxa.num<si32, #fxa.mode<sat>>
  return %0 : !fxa.num<si32, #fxa.mode<sat>>
}
func.func @widen_inferred(%x: !fxa.num<si8, #fxa.mode<wrap>>) -> !fxa.num<si16, #fxa.mode<wrap>> {
  %0 = fxa.widen %x : !fxa.num<si8, #fxa.mode<wrap>>
  return %0 : !fxa.num<si16, #fxa.mode<wrap>>
}
func.func @add(%a: !fxa.num<si32, #fxa.mode<wrap>>, %b: !fxa.num<si32, #fxa.mode<wrap>>) -> !fxa.num<si32, #fxa.mode<wrap>> {
  %0 = fxa.add %a, %b : !fxa.num<si32, #fxa.mode<wrap>>, !fxa.num<si32, #fxa.mode<wrap>> -> !fxa.num<si32, #fxa.mode<wrap>>
  return %0 : !fxa.num<si32, #fxa.mode<wrap>>
}
```

`@widen_inferred` 的 op 没写 `-> ...`，走的就是 `inferReturnTypes` 路径。

`widen` 的结果类型可以省略：parser 在没看到 `->` 时调用 `inferReturnTypes` 并 `addTypes`。`add` 在本练习里显式写结果类型：它没有声明 `InferTypeOpInterface`，虽然结果类型其实可以由 operand 推出，这里故意让「显式」与「推断」两条路径都出现。接口只声明方法，方法体在 `.cpp`：

```cpp
OverflowMode AddOp::getOverflowMode() {
  return cast<NumType>(getLhs().getType()).getMode().getValue();
}
```

### 第 3 步：自定义 type 的 parse/print，保证前缀完整

用 `assemblyFormat` 写 type 也能工作，但生成器会调用 `printStrippedAttrOrType`，打印出 `!fxa.num<si16, <sat>>`——`#fxa.mode` 前缀被剥掉。文本仍能 parse，但不是自包含格式。手写解析/打印即可：

```cpp
Type NumType::parse(AsmParser &parser) {
  if (parser.parseLess()) return {};
  Type storage; Attribute modeAttr;
  if (parser.parseType(storage) || parser.parseComma() ||
      parser.parseAttribute(modeAttr) || parser.parseGreater())
    return {};
  auto mode = dyn_cast<OverflowModeAttr>(modeAttr);
  if (!mode) { parser.emitError(parser.getCurrentLocation(),
                                "expected an #fxa.mode attribute"); return {}; }
  return NumType::getChecked([&] { return parser.emitError(parser.getNameLoc()); },
                             parser.getContext(), storage, mode);
}

void NumType::print(AsmPrinter &printer) const {
  printer << "<"; printer.printType(getStorage());
  printer << ", "; printer.printAttribute(getMode()); printer << ">";
}
```

同理，op 的 assembly 里不要直接写 `type($lhs)`：本机实测它会被省略成 `<si32, <wrap>>`（类型与属性前缀都没了）。用 `custom<FxaNumType>` 调 `printer.printType`，输出才是 `!fxa.num<si32, #fxa.mode<wrap>>`。

### 第 4 步：往返与负控

`test/IR/roundtrip.mlir` 的 RUN 行是整个练习的证据骨架：

```mlir
// RUN: fxa-opt %s | FileCheck %s
// RUN: fxa-opt %s | fxa-opt | FileCheck %s
// RUN: fxa-opt %s > %t.first
// RUN: fxa-opt %t.first > %t.second
// RUN: diff %t.first %t.second
```

前两条抓 parse/print 不对称与 CHECK 漂移；第 3–5 条抓「第一次打印稳定、第二次又变了」这种隐蔽 bug。验收时看：

```console
$ "$LAB/acc/build/bin/fxa-opt" "$LAB/rt.mlir"
module {
  func.func @widen(%arg0: !fxa.num<si16, #fxa.mode<sat>>) -> !fxa.num<si32, #fxa.mode<sat>> {
    %0 = fxa.widen %arg0 : !fxa.num<si16, #fxa.mode<sat>> -> !fxa.num<si32, #fxa.mode<sat>>
    return %0 : !fxa.num<si32, #fxa.mode<sat>>
  }
  func.func @widen_inferred(%arg0: !fxa.num<si8, #fxa.mode<wrap>>) -> !fxa.num<si16, #fxa.mode<wrap>> {
    %0 = fxa.widen %arg0 : !fxa.num<si8, #fxa.mode<wrap>> -> !fxa.num<si16, #fxa.mode<wrap>>
    return %0 : !fxa.num<si16, #fxa.mode<wrap>>
  }
  func.func @add(%arg0: !fxa.num<si32, #fxa.mode<wrap>>, %arg1: !fxa.num<si32, #fxa.mode<wrap>>) -> !fxa.num<si32, #fxa.mode<wrap>> {
    %0 = fxa.add %arg0, %arg1 : !fxa.num<si32, #fxa.mode<wrap>>, !fxa.num<si32, #fxa.mode<wrap>> -> !fxa.num<si32, #fxa.mode<wrap>>
    return %0 : !fxa.num<si32, #fxa.mode<wrap>>
  }
}
```

负控文件首行是 `// RUN: fxa-opt -split-input-file -verify-diagnostics %s`。类型参数错误在 parse 期发生，`expected-error` 要锚在类型出现的那一行；op 规则错误锚在 op 那一行。手工跑：

```console
$ "$LAB/acc/build/bin/fxa-opt" -split-input-file -verify-diagnostics \
>   "$LAB/acc/test/IR/invalid.mlir"; echo $?
// -----
...
0
```

### 第 5 步：driver 查询接口

`fxa-inspect` 用 `OpBuilder` 在一个 `func.func` 里创建两个 op，然后只通过接口查询：

```cpp
auto addIface = dyn_cast<fxa::OverflowModeOpInterface>(add.getOperation());
auto widenIface = dyn_cast<fxa::OverflowModeOpInterface>(widen.getOperation());
```

验收：

```console
$ "$LAB/acc/build/bin/fxa-inspect"
func.func @demo(%arg0: !fxa.num<si16, #fxa.mode<sat>>, %arg1: !fxa.num<si16, #fxa.mode<sat>>) -> (!fxa.num<si16, #fxa.mode<sat>>, !fxa.num<si32, #fxa.mode<sat>>) {
  %0 = fxa.add %arg0, %arg1 : !fxa.num<si16, #fxa.mode<sat>>, !fxa.num<si16, #fxa.mode<sat>> -> !fxa.num<si16, #fxa.mode<sat>>
  %1 = fxa.widen %arg0 : !fxa.num<si16, #fxa.mode<sat>> -> !fxa.num<si32, #fxa.mode<sat>>
  return %0, %1 : !fxa.num<si16, #fxa.mode<sat>>, !fxa.num<si32, #fxa.mode<sat>>
}

add   implements OverflowModeOpInterface: 1
widen implements OverflowModeOpInterface: 0
add overflow mode: sat
```

`widen` 返回 nullptr 不是失败：它没有声明该接口。这正是接口与继承的区别——能力是逐 op 注册的，不是按方言或基类继承的。

---

## B.4 参考解答

以下片段来自 `$LAB/acc/`，全部实测通过。省略了样板（文件头注释、include guard、重复的 `GET_*` 宏）。

<details>

<summary>展开：FxaDialect.td（方言 + EnumAttr）</summary>

```tablegen
def Fxa_Dialect : Dialect {
  let name = "fxa";
  let cppNamespace = "::mlir::fxa";
  let summary = "Fixed point accumulators with an explicit overflow mode";
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
  let extraClassDeclaration = [{ void registerTypes(); }];
}

class Fxa_Op<string mnemonic, list<Trait> traits = []>
    : Op<Fxa_Dialect, mnemonic, traits>;

def Fxa_Mode : I32EnumAttr<"OverflowMode", "overflow behaviour", [
    I32EnumAttrCase<"Saturating", 0, "sat">,
    I32EnumAttrCase<"Wrap", 1, "wrap">]>
{
  let genSpecializedAttr = 0;
  let cppNamespace = "::mlir::fxa";
}
def Fxa_ModeAttr : EnumAttr<Fxa_Dialect, Fxa_Mode, "mode">;
```

</details>

<details>

<summary>展开：FxaTypes.td + 类型 verifier</summary>

```tablegen
class Fxa_Type<string name, string typeMnemonic>
    : TypeDef<Fxa_Dialect, name> {
  let mnemonic = typeMnemonic;   // 注意：参数名不能叫 mnemonic
}

def Fxa_NumType : Fxa_Type<"Num", "num"> {
  let parameters = (ins "::mlir::Type":$storage,
                        "::mlir::fxa::OverflowModeAttr":$mode);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    ::mlir::IntegerType getStorageType() const {
      return ::llvm::cast<::mlir::IntegerType>(getStorage());
    }
  }];
}
```

```cpp
LogicalResult NumType::verify(function_ref<InFlightDiagnostic()> emitError,
                              Type storage, OverflowModeAttr /*mode*/) {
  auto intType = dyn_cast<IntegerType>(storage);
  if (!intType)
    return emitError() << "storage must be an integer type, got " << storage;
  unsigned width = intType.getWidth();
  if (width != 8 && width != 16 && width != 32 && width != 64)
    return emitError() << "storage width must be 8, 16, 32 or 64, got " << width;
  return success();
}
```

</details>

<details>

<summary>展开：FxaInterfaces.td（自定义 op interface）</summary>

```tablegen
def Fxa_OverflowModeOpInterface : OpInterface<"OverflowModeOpInterface"> {
  let cppNamespace = "::mlir::fxa";
  let description = [{
    Implemented by operations that produce accumulator values. Generic code
    can query the overflow mode without knowing the concrete operation.
  }];
  let methods = [
    InterfaceMethod<"Return the overflow mode governing this operation.",
                    "::mlir::fxa::OverflowMode", "getOverflowMode">
  ];
}
```

</details>

<details>

<summary>展开：FxaOps.cpp 的 infer 与接口实现</summary>

```cpp
LogicalResult WidenOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location>, ValueRange operands,
    DictionaryAttr, PropertyRef, RegionRange,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  auto inputType = dyn_cast<NumType>(operands[0].getType());
  if (!inputType)
    return failure();
  auto storage = dyn_cast<IntegerType>(inputType.getStorage());
  if (!storage || storage.getWidth() >= 64)
    return failure();
  auto widened = IntegerType::get(context, storage.getWidth() * 2,
                                  storage.getSignedness());
  inferredReturnTypes.push_back(
      NumType::get(context, widened, inputType.getMode()));
  return success();
}

OverflowMode AddOp::getOverflowMode() {
  return cast<NumType>(getLhs().getType()).getMode().getValue();
}
```

`inferReturnTypes` 返回 `failure()` 时，手写 parser 会把它变成一条诊断；不要用 `assert`，因为用户输入可以触发它。

</details>

<details>

<summary>展开：CMake 的 tablegen 块（接口单独生成）</summary>

```cmake
add_mlir_dialect(FxaOps fxa)

set(LLVM_TARGET_DEFINITIONS FxaOps.td)
mlir_tablegen(FxaOpsAttributes.h.inc -gen-attrdef-decls -attrdefs-dialect=fxa)
mlir_tablegen(FxaOpsAttributes.cpp.inc -gen-attrdef-defs -attrdefs-dialect=fxa)
mlir_tablegen(FxaOpsEnums.h.inc -gen-enum-decls)
mlir_tablegen(FxaOpsEnums.cpp.inc -gen-enum-defs)
mlir_tablegen(FxaOpsTypes.h.inc -gen-typedef-decls -typedefs-dialect=fxa)
mlir_tablegen(FxaOpsTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=fxa)

# 关键：接口必须作为顶层 .td 单独生成。
set(LLVM_TARGET_DEFINITIONS FxaInterfaces.td)
mlir_tablegen(FxaOpsInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(FxaOpsInterfaces.cpp.inc -gen-op-interface-defs)
```

每个 `mlir_tablegen` 之后照 qtx 的写法加 `add_public_tablegen_target(...)`，并在 `lib/IR/CMakeLists.txt` 的 `DEPENDS` 里列出这些 target，否则 Ninja 可能先编译 `.cpp` 再生成头文件。

`FxaTypes.h` 的 include 顺序也固定：enum 声明 → `GET_ATTRDEF_CLASSES` → 接口声明 → `GET_TYPEDEF_CLASSES`。type 参数引用 `OverflowModeAttr`，顺序反了就是 incomplete type。

</details>

<details>

<summary>展开：负控片段（8 条中的 5 条）</summary>

```mlir
// RUN: fxa-opt -split-input-file -verify-diagnostics %s

// expected-error @+1 {{storage must be an integer type, got 'f32'}}
func.func @storage(%x: !fxa.num<f32, #fxa.mode<sat>>) {}

// -----

// expected-error @+1 {{storage width must be 8, 16, 32 or 64, got 24}}
func.func @width(%x: !fxa.num<i24, #fxa.mode<sat>>) {}

// -----

func.func @add_mode(%a: !fxa.num<si32, #fxa.mode<sat>>,
                    %b: !fxa.num<si32, #fxa.mode<wrap>>) -> !fxa.num<si32, #fxa.mode<sat>> {
  // expected-error @+1 {{expected the operand and result types to be identical, got '!fxa.num<si32, #fxa.mode<sat>>', '!fxa.num<si32, #fxa.mode<wrap>>' and '!fxa.num<si32, #fxa.mode<sat>>'}}
  %0 = fxa.add %a, %b : !fxa.num<si32, #fxa.mode<sat>>, !fxa.num<si32, #fxa.mode<wrap>> -> !fxa.num<si32, #fxa.mode<sat>>
  return %0 : !fxa.num<si32, #fxa.mode<sat>>
}

// -----

func.func @widen_mode(%x: !fxa.num<si16, #fxa.mode<sat>>) -> !fxa.num<si32, #fxa.mode<wrap>> {
  // expected-error @+1 {{result overflow mode #fxa.mode<wrap> does not match the operand mode #fxa.mode<sat>}}
  %0 = fxa.widen %x : !fxa.num<si16, #fxa.mode<sat>> -> !fxa.num<si32, #fxa.mode<wrap>>
  return %0 : !fxa.num<si32, #fxa.mode<wrap>>
}

// -----

// 枚举拼写在 parse 期就被拒绝，verifier 根本不会跑。
// expected-error @+2 {{expected ::mlir::fxa::OverflowMode to be one of: sat, wrap}}
// expected-error @+1 {{failed to parse Fxa_ModeAttr parameter 'value' which is to be a `::mlir::fxa::OverflowMode`}}
func.func @bad_mode(%x: !fxa.num<si16, #fxa.mode<bogus>>) {}
```

完整的 8 条还包括 `widen` 的宽度、signedness 与 64 位边界；它们与 A 的负控同构。

</details>

---

## B.5 卡点提示

1. **方言名会撞车**。MLIR 已经有 OpenACC 的 `acc` 方言（`mlir/include/mlir/Dialect/OpenACC/OpenACCBase.td:20` 是 `let name = "acc"`）。`registerAllDialects` 之后再注册同名方言，进程直接退出：

```console
LLVM ERROR: Trying to register different dialects for the same namespace: acc
```

检查冲突的办法是 `grep -r 'let name = "' $TREE/mlir/include/mlir/Dialect | sort`，不要凭感觉取名。

2. **TableGen 类的参数名不能与字段同名**。`class Fxa_Type<string name, string mnemonic> { let mnemonic = mnemonic; }` 会得到：

```console
error: Recursion / self-assignment forbidden
  let mnemonic = mnemonic;
```

把参数改名为 `typeMnemonic`。这是 TableGen 的作用域规则，不是 MLIR 特有。

3. **`OpAsmParser` 是前向声明的**。只 include `Builders.h` 时，手写 parse/print 会报：

```console
error: incomplete type 'mlir::OpAsmParser' used in nested name specifier
```

显式 `#include "mlir/IR/OpImplementation.h"`。`OpDefinition.h` 只给声明，不给完整接口。

4. **`type($x)` 会省略方言前缀**。本机在同一个 `fxa` op 里看到过 `<si32, <wrap>>` 这种输出（类型与属性的前缀都没了）；它能 parse，但换一个上下文就可能歧义。要稳定文本，就用 `custom<FxaNumType>` 包住 `printer.printType`。测试里也别只做「能 parse」，要做 `diff` 两次输出。

5. **parse 期诊断不能锚在下一行**。类型参数规则在 `getChecked` 里触发，`expected-error @+1` 必须指向含该类型的行；op 规则在 verifier 里触发，指向 op 行。两类混在一个文件里时，逐 chunk 跑 `-split-input-file` 定位，不要一次看整份输出。

---

## B.6 加分挑战

- **External model**：不改 `arith.addi` 的定义，用 `DialectExtension` 给它挂一个 `OverflowModeOpInterface` 的 external model，并让 driver 对 `arith.addi` 的 `dyn_cast` 成功。关键是把 extension 注册到 `DialectRegistry`，而不是在 `initialize()` 里直接改 op。
- **bytecode 往返**：`fxa-opt --emit-bytecode rt.mlir -o rt.mlirbc` 后读回，确认 `!fxa.num<..., #fxa.mode<...>>` 的参数完整；再改版本字节，观察与练习 A 相同的 reader 错误。
- **再加一个接口**：给 `fxa.widen` 实现 `MemoryEffectOpInterface`（或用 `Pure` 的 trait 组合），对比「trait 编译期混入」与「interface 运行时查询」在生成代码上的差别。
- **fold/canonicalize**：`widen(widen(x))` 合并成一次 `widen`，并处理 64 位边界；用 `-canonicalize` 验证收敛。

---

## B.7 本章重点整理

- 一个 `.td` 会被多个 `-gen-*` 读取；接口生成只看顶层文件，这是必须拆 CMake 目标的原因。
- TypeDef 的参数是 storage key；`genVerifyDecl` 的规则在构造时执行，非法参数不会产生对象。
- EnumAttr 让非法拼写在 parse 期失败；字符串属性做不到。
- `DeclareOpInterfaceMethods` 只声明，方法体与 `Trait` 由生成器安排；`dyn_cast` 查注册表，不查继承。
- 文本往返要同时验证「能 parse」和「打印稳定」，`diff` 两次输出是最小充分检查。

---

## B.8 自我检核

- [ ] 我能指出我的 type 的两个参数分别是什么、哪个是属性参数，以及它们如何参与 uniquing。
- [ ] 我能解释为什么接口的 `mlir_tablegen` 不能和 op 的放在同一个 `LLVM_TARGET_DEFINITIONS` 下。
- [ ] 我能说出 `InferTypeOpInterface` 在 parse 阶段的调用点，以及推断失败时会发生什么。
- [ ] 我的 `fxa-inspect` 在 `add` 上返回非空、在 `widen` 上返回空，并能打印枚举值。
- [ ] 我的负控至少有一条 parse 期错误和一条 verify 期错误，锚点都在正确的行。
- [ ] 我能解释 `!fxa.num<si16, <sat>>` 这种输出是怎么产生的，以及为什么它不够自包含。

---

## B.9 延伸阅读

- **[Defining Dialects](https://mlir.llvm.org/docs/DefiningDialects/)**：读 "Defining a Type"、"Defining an Attribute" 与 "Interfaces" 三节；对照本章的 `TypeDef` 参数与 `OpInterface` 生成物。
- **[TableGen Overview](https://mlir.llvm.org/docs/TableGen/)**：读文档里 attribute/type 定义与 interface 生成的段落；重点看每个 `-gen-*` 产物对应哪个 C++ 实体。
- **[MLIR Interfaces](https://mlir.llvm.org/docs/Interfaces/)**：读 "Op Interface" 与 "External Models"；加分挑战的第一项就靠这一节。
- 源码：`mlir/tools/mlir-tblgen/OpInterfacesGen.cpp:88-90`（接口生成的文件边界）、`mlir/include/mlir/IR/StorageUniquerSupport.h:189`（`getChecked`）。
- 对照实现：`mlir/examples/standalone/` 的目录与 CMake（只看结构，不抄内容）；`compilers/mlir_dialect_engineering/qtx/` 的 `include/qtx/IR/*.td` 与 `lib/IR/QtxTypes.cpp`，对比它为什么用 `FloatAttr` 而不是 EnumAttr 做 scale。

→ 下一章：[Ch 14 — 方言设计方法论](./14-dialect-design.md)
