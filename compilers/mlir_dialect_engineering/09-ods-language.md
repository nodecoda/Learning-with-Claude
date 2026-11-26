# Ch 9 — ODS 语言与语义

> **目标**：把 ODS 从「会抄的模板语法」变成可推理的契约系统：知道每条声明最终生成哪段校验代码、哪些错误应该在 ODS 里拒绝、哪些必须留给 C++ verifier。
>
> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`/home/ubuntu/llvm/builds/pr-ctpop/bin`，LLVM/MLIR `24.0.0git`（assertions ON）。实验目录 `/tmp/mlir-de-w3/`。
>
> **基线**：本文所有行号、tblgen 输出、`mlir-opt` 报错都来自上面这套树和二进制；生成物行号会随 `.td` 改动漂移，引用时以「本次生成物」为准。

## 9.1 为什么需要 ODS

手写一个 op 类，最小形态大概是这样：一个继承 `Op<...>` 的类、一个 `getOperationName`、一组 `getODSOperands/getODSResults` 的切片逻辑、一组 typed accessor、一个 `build`、一个 `parse`、一个 `print`、一个 `verifyInvariants`，外加 properties 的读写。每一项都不难，但每一项都能写错，而且错法高度重复：

- operand 索引算错，variadic 段长度在多 variadic 时错位；
- builder 忘了 `addTypes`，直到某个 pass 里 `getResult().getType()` 才崩；
- verifier 忘了检查属性非空，`getAttr(...)` 返回 null 后解引用；
- parse 与 print 不对称，round-trip 测试才发现。

ODS（Operation Definition Specification）解决的不是「少写代码」，而是**把可机械推导的部分从人手里拿走**：operand/result 的存储布局由 `Arguments`/`Results` 的 dag 顺序决定，类型/属性约束直接变成 verifier 里的谓词，`build` 的参数列表由声明顺序推导。人只保留三件无法机械化的事：语义不变量、折叠规则、特殊语法。

因此读 ODS 的正确姿势是问三个问题：这条声明生成哪个 C++ 成员（第 10 章）？它在 verifier 的哪一步执行？它失败时的消息能否被负控测试稳定匹配？

## 9.2 底层机制：一条 TableGen 记录如何变成 C++ 类

ODS 是 TableGen 的一个「库」，不是新语言。`Op` 本身就是一个 TableGen class：

```tablegen
// mlir/include/mlir/IR/OpBase.td:345
class Op<Dialect dialect, string mnemonic, list<Trait> props = []> {
```

它的字段就是 ODS 的输入面（同文件）：

| 字段 | 行号 | 作用 |
|---|---|---|
| `dag arguments` | 371 | 操作数，写作 `(ins ...)` |
| `dag results` | 374 | 结果，写作 `(outs ...)` |
| `dag regions` | 377 | 区域，写作 `(region ...)` |
| `dag successors` | 380 | CFG 后继，写作 `(successor ...)` |
| `string assemblyFormat` | 418 | 声明式语法（Ch 11） |
| `bit hasVerifier` | 439 | 生成 `LogicalResult verify()` 声明 |
| `bit hasRegionVerifier` | 448 | 生成 `verifyRegions()` |
| `bit hasCanonicalizer` | 451 | 生成 `getCanonicalizationPatterns` 声明 |
| `bit hasCanonicalizeMethod` | 455 | 生成 `canonicalize` 静态方法声明 |
| `bit hasFolder` | 458 | 生成 `fold` 声明 |
| `list<Trait> traits` | 466 | 原生 trait / interface |

这里有一个版本细节值得先钉死：**本树的操作数容器叫 `Arguments`，不叫 `Operands`**。

```tablegen
// mlir/include/mlir/IR/OpBase.td:479
class Arguments<dag args> {
  dag arguments = args;
}
// mlir/include/mlir/IR/OpBase.td:484
class Results<dag rets> {
  dag results = rets;
}
```

`grep -rn "class Operands" mlir/include` 只命中 `OperandsAreFloatLike` 之类的 trait，没有 `Operands` class；照抄旧写法会得到 `Variable not defined: 'Operands'`。

生成链路是单向的：

```
your.td ──mlir-tblgen -gen-op-decls──▶ MyOps.h.inc   (类声明、accessor、Properties)
        └─mlir-tblgen -gen-op-defs ──▶ MyOps.cpp.inc  (build、parse/print、verify、bytecode)
```

真正把「声明」变成「校验」的关键在 C++ 侧：生成的 `verifyInvariantsImpl()` 被塞进 `OpInvariants` trait 的 `verifyTrait`：

```cpp
// mlir/include/mlir/IR/OpDefinition.h:435-445（注释与实现）
/// `verifyInvariantsImpl` verifies the invariants like the types, attrs, .etc.
/// It should be run after core traits and before any other user defined traits.
template <typename ConcreteType>
class OpInvariants : public TraitBase<ConcreteType, OpInvariants> {
public:
  static LogicalResult verifyTrait(Operation *op) {
    return cast<ConcreteType>(op).verifyInvariantsImpl();
  }
};
```

这解释了一个常见困惑：**ODS 的类型/属性检查不是「额外 verifier」，它就是一条 trait**。生成的类把 `::mlir::OpTrait::OpInvariants` 放在 trait 列表里（`MyOps.h.inc:139` 第 6 个位置），所以它排在结构 trait 之后、用户 trait（如 `SameOperandsAndResultType`）之前。顺序不是随意的，是 trait 列表顺序。

## 9.3 最小 test.td

实验文件在 `/tmp/mlir-de-w3/test.td`（后两章继续用它）。核心片段：

```tablegen
// test.td:8-16
def MyDialect : Dialect {
  let name = "myd";
  let cppNamespace = "::myd";
  let summary = "minimal dialect for the ODS chapters";
}

class MyOp<string mnemonic, list<Trait> traits = []>
    : Op<MyDialect, mnemonic, traits>;

// test.td:21-27
def My_AddOp : MyOp<"add", [Pure, SameOperandsAndResultType]> {
  let summary = "32-bit integer addition";
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results = (outs I32:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
  let hasFolder = 1;
}
```

生成命令（全部实跑）：
```bash
TREE=/home/ubuntu/llvm/trees/pr-ctpop
BUILD=/home/ubuntu/llvm/builds/pr-ctpop
BIN=$BUILD/bin
cd /tmp/mlir-de-w3

$BIN/mlir-tblgen -gen-op-decls test.td -I $TREE/mlir/include -o MyOps.h.inc
$BIN/mlir-tblgen -gen-op-defs  test.td -I $TREE/mlir/include -o MyOps.cpp.inc
wc -l MyOps.h.inc MyOps.cpp.inc   # 1243 MyOps.h.inc / 2432 MyOps.cpp.inc
```

生成物是要编译的代码；要跑起来还需要方言类和插件壳（Ch 13 讲注册）。本实验的最小插件加载方式：
```bash
$BIN/clang++ -std=c++17 -fPIC -shared -I. \
  -I$TREE/mlir/include -I$BUILD/include -I$BUILD/tools/mlir/include \
  $($BIN/llvm-config --cxxflags) \
  MyDialect.cpp plugin.cpp -o MyDialectPlugin.so \
  -L$BUILD/lib -lMLIRIR -lMLIRParser -lMLIRSupport -lLLVMSupport -lLLVMDemangle
```

这里有一个真实的坑：方言类必须用 `-gen-dialect-decls` 生成。手写 `void initialize() override` 会编译失败，因为基类没有这个虚函数：

```
./MyDialect.h:11:21: error: only virtual member functions can be marked 'override'
```

生成的 `MyDialect.h.inc` 中 `initialize()` 没有 `override`，构造函数 private 且由 `MyDialect.cpp.inc` 生成并调用 `initialize()`；你只实现 `initialize()`。

## 9.4 生成物：一个 op 到底长什么样

`MyOps.h.inc:139` 起是 `AddOp` 类。关键片段（原文，省略部分 trait）：
```cpp
class AddOp : public ::mlir::Op<AddOp, ::mlir::OpTrait::ZeroRegions,
      ::mlir::OpTrait::OneResult, ::mlir::OpTrait::ZeroSuccessors,
      ::mlir::OpTrait::NOperands<2>::Impl, ::mlir::OpTrait::OpInvariants, ...,
      ::mlir::OpTrait::SameOperandsAndResultType, ::mlir::InferTypeOpInterface::Trait> {
public:
  using Properties = FoldAdaptor::Properties;
  static constexpr ::llvm::StringLiteral getOperationName() {
    return ::llvm::StringLiteral("myd.add");
  }
  std::pair<unsigned, unsigned> getODSOperandIndexAndLength(unsigned index) {
    return {index, 1};
  }
  ::mlir::Operation::operand_range getODSOperands(unsigned index) {
    auto [start, length] = getODSOperandIndexAndLength(index);
    return getOperation()->getOperands().slice(start, length);
  }
  ::mlir::TypedValue<::mlir::IntegerType> getLhs() {
    return ::llvm::cast<::mlir::TypedValue<::mlir::IntegerType>>(*getODSOperands(0).begin());
  }
```

两个细节：`getODSOperandIndexAndLength` 返回 `{index, 1}` 是因为操作数定长（变长时读 segment 属性，Ch 10 展示）；`getLhs()` 返回 `TypedValue<IntegerType>` 而非 `Value`，因为 `I32` 提供了 cppType，accessor 免 cast。

对应的 verifier 在 `MyOps.cpp.inc:349`：

```cpp
::llvm::LogicalResult AddOp::verifyInvariantsImpl() {
  {
    unsigned index = 0; (void)index;
    auto valueGroup0 = getODSOperands(0);
    for (auto v : valueGroup0) {
      if (::mlir::failed(__mlir_ods_local_type_constraint_test1(*this, v.getType(), "operand", index++)))
        return ::mlir::failure();
    }
    ...
  }
  ...
}
```

而 `__mlir_ods_local_type_constraint_test1` 就是 `I32` 的字面翻译（`MyOps.cpp.inc:34`）：

```cpp
static ::llvm::LogicalResult __mlir_ods_local_type_constraint_test1(
    ::mlir::Operation *op, ::mlir::Type type, ::llvm::StringRef valueKind,
    unsigned valueIndex) {
  if (!((type.isSignlessInteger(32)))) {
    return op->emitOpError(valueKind) << " #" << valueIndex
        << " must be 32-bit signless integer, but got " << type;
  }
  return ::mlir::success();
}
```

注意 `isSignlessInteger(32)`：**`I32` 不是「32 位整数」，是「32 位无符号标记（signless）整数」**。`si32`/`ui32` 都会被拒绝。这一点用实测最快确认：

```mlir
func.func @not_i32(%a: si32, %b: si32) -> si32 {
  %0 = myd.add %a, %b : si32
  return %0 : si32
}
```

```
not_i32.mlir:2:8: error: 'myd.add' op operand #0 must be 32-bit signless integer, but got 'si32'
```

## 9.5 约束语义：从 `AnyInteger` 到 `SameOperandsAndResultType`

ODS 约束是「谓词 + 描述 + C++ 类型」三元组（`mlir/include/mlir/IR/CommonTypeConstraints.td:109`）：`condition` 原样进入生成的 `if (!(...))`，`descr` 进入错误消息，`cppType` 决定 accessor 返回类型。下面每条约束都可以按这个模型自己推。

### `AnyInteger` vs `I32`

```tablegen
// CommonTypeConstraints.td:240
def AnyInteger : Type<CPred<"::llvm::isa<::mlir::IntegerType>($_self)">, "integer",
                      "::mlir::IntegerType">;

// CommonTypeConstraints.td:266-280
class I<int width>
    : Type<CPred<"$_self.isSignlessInteger(" # width # ")">,
                width # "-bit signless integer", "::mlir::IntegerType">,
      BuildableType<"$_builder.getIntegerType(" # width # ")"> {
  int bitwidth = width;
}
def I32 : I<32>;
```

- `AnyInteger`：任何位宽、任何 signedness 的 `IntegerType`，包括 `i8`、`si8`、`ui8`、`i1`。
- `I32`：只有 signless 32 位；并且因为 `BuildableType`，它是**可构造的**——parser 能在没有显式类型时用 `builder.getIntegerType(32)` 补出来。

实测 `AnyInteger` 接受 `si8`/`ui8`：

```mlir
func.func @signed_ok(%a: si8, %b: ui8) -> i32 {
  %0 = myd.pack 2, %a, %b : si8, ui8
  return %0 : i32
}
```

```
module {
  func.func @signed_ok(%arg0: si8, %arg1: ui8) -> i32 {
    %0 = myd.pack 2, %arg0, %arg1 : si8, ui8
    return %0 : i32
  }
}
```

“buildable” 这个副作用在第 11 章会变成语法问题：可构造类型的类型不会被打印，parser 直接按约束补。设计 qtx 时如果结果类型必须由用户显式写出（`qtx.quantize` 就是这样），结果约束就不能用 `I32` 这类 buildable 约束。

### `Variadic` 与 `Optional`

```tablegen
// CommonTypeConstraints.td:133
class Variadic<Type type> : TypeConstraint<type.predicate,
                                           "variadic of " # type.summary,
                                           type.cppType> {
  Type baseType = type;
}
// CommonTypeConstraints.td:152
class Optional<Type type> : TypeConstraint<type.predicate, type.summary,
                                           type.cppType> {
  Type baseType = type;
}
```

两者都保留 base type 的谓词和 cppType，区别在**长度语义**：`Variadic` 是 0..N，`Optional` 是 0..1。语义差异不在谓词里，而在生成器如何计算 segment 长度。`PackOp` 用了 `Variadic<AnyInteger>`，verifier 对每个元素循环调用同一个谓词：

```cpp
// MyOps.cpp.inc:54（variadic of AnyInteger）
if (!((::llvm::isa<::mlir::IntegerType>(type)))) {
```

`I32` 的 variadic 版本（`test2`）消息是 `"must be variadic of 32-bit signless integer"`，但谓词仍是 `type.isSignlessInteger(32)`——**“variadic” 只体现在消息里，元素检查是逐个做的**。这就是为什么 verifier 里对 variadic 是 `for (auto v : valueGroup)`。

### `Attr`、`TypeAttr`、`confined`

`Attr` 是属性约束的基类：

```tablegen
// CommonAttrConstraints.td:29
class Attr<Pred condition, string summary = ""> :
    AttrConstraint<condition, summary> {
  code storageType = ?;   // C++ 存储类型，如 ::mlir::IntegerAttr
  code returnType = ?;    // accessor 返回值类型，如 uint32_t
  code convertFromStorage = "$_self.getValue()";
  ...
}
```

`TypeAttr` 是「值是 Type 的属性」：

```tablegen
// CommonAttrConstraints.td:393-408
class TypeAttrBase<string retType, string summary, Pred typePred = CPred<"true">> :
    Attr<And<[CPred<"::llvm::isa<::mlir::TypeAttr>($_self)">,
              CPred<"::llvm::isa<" # retType # ">(...getValue())">,
              ...]>, summary> {
  let storageType = [{ ::mlir::TypeAttr }];
  let returnType = retType;
}
def TypeAttr : TypeAttrBase<"::mlir::Type", "any type attribute">;
```

语义差别：`I32Attr` 要求 `IntegerAttr` 且类型是 signless i32；`TypeAttr` 要求 `TypeAttr`，内部 `getValue()` 可以是任意 `Type`；`TypeAttrOf<I32>` 才有元素类型限制。自定义 dialect 类型/属性不在 `Op` 里，而用 `AttrTypeBase.td` 的 `AttrOrTypeDef`（161）、`AttrDef`（261）、`TypeDef`（300）声明，参数用 `AttrOrTypeParameter`（328）；它们同样走 tblgen，只是生成 storage 与 parse/print（Ch 15 展开）。

`confined` 是**组合**而不是新谓词：

```tablegen
// CommonAttrConstraints.td:801
class ConfinedAttr<Attr attr, list<AttrConstraint> constraints> : Attr<
    And<!listconcat([attr.predicate],
                    !foreach(pred, constraints, pred.predicate))>, ...> {
```

`ConfinedAttr<I32Attr, [IntPositive]>` 生成两个条件的 `&&`。实测错误消息把两段描述拼起来：

```mlir
func.func @zero(%a: i32) -> i32 {
  %0 = myd.pack 0, %a : i32
  return %0 : i32
}
```

```
not_positive.mlir:2:8: error: 'myd.pack' op attribute 'count' failed to satisfy constraint: 32-bit signless integer attribute whose value is positive
```

生成谓词（`MyOps.cpp.inc:74`）里可以直接看到 `isStrictlyPositive()`，与 `CommonAttrConstraints.td:844` 的 `IntPositive` 对应。

### `SameOperandsAndResultType`

它不是约束，是 trait：

```tablegen
// mlir/include/mlir/Interfaces/InferTypeOpInterface.td:443
def SameOperandsAndResultType : NativeOpTrait<"SameOperandsAndResultType"> {
```

实现（`mlir/lib/IR/Operation.cpp:1114`）比名字宽松：

```cpp
if (failed(verifyAtLeastNOperands(op, 1)) ||
    failed(verifyAtLeastNResults(op, 1)))
  return failure();

auto type = op->getResult(0).getType();
auto elementType = getElementTypeOrSelf(type);
...
if (getElementTypeOrSelf(resultType) != elementType ||
    failed(verifyCompatibleShape(resultType, type)))
```

它要求至少 1 个操作数、1 个结果，且**元素类型相同、shape 兼容**，不是「类型对象完全相同」；`vector<4xf32>` 与 `tensor<4xf32>` 这类组合需要你自己判断。qtx 的 `qtx.add` 不能用它：qtx 要求含 scale/zp 的完整类型逐位相同。它还会隐含引入 `InferTypeOpInterface`（生成物 trait 最后一项；这是 ODS 在 `Operator.cpp:418-435` 的硬编码特例，不是 trait 定义自带），结果类型因此由第一个 operand 推出。

### `Regions`、`Successors`、`Interfaces`

- Region：`Region<Pred>`（`OpBase.td:222`）、`SizedRegion<N>`（229，谓词 `hasNItems`）、`MinSizedRegion`、`MaxSizedRegion`。`MapOp` 最初用 `SizedRegion<1>` 要求恰好一个 block，实测空 `{}` 被拒绝：

```
error: 'myd.map' op region #0 ('body') failed to verify constraint: region with 1 blocks
```

- Successor：`Successor<Pred>`（`OpBase.td:207`）、`AnySuccessor`（211）、`VariadicSuccessor`（215）。真实用例是 `cf.br`：

```tablegen
// mlir/include/mlir/Dialect/ControlFlow/IR/ControlFlowOps.td:88-89
let arguments = (ins Variadic<AnyType>:$destOperands);
let successors = (successor AnySuccessor:$dest);
```

- Interface：`DeclareOpInterfaceMethods<...>`（`mlir/include/mlir/IR/Interfaces.td:192`）会展开成 `OpInterface` + trait，并要求你实现指定方法。`arith.addi` 的声明是：

```tablegen
// mlir/include/mlir/Dialect/Arith/IR/ArithOps.td:193-201
class Arith_IntBinaryOpWithOverflowFlags<string mnemonic, list<Trait> traits = []> :
    Arith_BinaryOp<mnemonic, traits #
      [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>,
       DeclareOpInterfaceMethods<ArithIntegerOverflowFlagsInterface>]>,
    Arguments<(ins Arith_SignlessIntegerOrIndexLike:$lhs, Arith_SignlessIntegerOrIndexLike:$rhs,
      DefaultValuedAttr<Arith_IntegerOverflowAttr,
        "::mlir::arith::IntegerOverflowFlags::none">:$overflowFlags)>,
    Results<(outs Arith_SignlessIntegerOrIndexLike:$result)>;
```

生成的类因此出现两个 `...Interface::Trait`（`ArithOps.h.inc:1741`）以及 `inferResultRanges`、`getOverflowAttr` 声明。接口只声明方法，不生成语义；语义在 C++ 里。

## 9.6 Properties：属性没有被丢掉，只是换了位置

24.x 的默认模型：**ODS 属性存进 `Properties` struct，不再进 discardable attr-dict**。`PackOp` 的生成物（`MyOps.h.inc:504`）是：

```cpp
struct Properties {
  using countTy = ::mlir::IntegerAttr;
  countTy count;

  auto getCount() const {
    auto &propStorage = this->count;
    return ::llvm::cast<::mlir::IntegerAttr>(propStorage);
  }
  void setCount(const ::mlir::IntegerAttr &propValue) { this->count = propValue; }
  ...
};
```

两个可观察后果：`-mlir-print-op-generic` 里属性出现在 `<{...}>` 而非 `{...}`（`%0 = "myd.pack"(%arg0, %arg1) <{count = 2 : i32}> : (i32, i32) -> i32`）；format 未绑定时 parser 拒绝把它放进 attr-dict：

```
error: custom op 'myd.scale' inherent attribute 'factor' cannot be parsed from attr-dict when strict properties in assembly format is enabled
```

生成代码里的检查（`MyOps.cpp.inc`，`ScaleOp::parse`）：

```cpp
if (parser.parseOptionalAttrDict(result.attributes))
  return ::mlir::failure();
if (result.attributes.get("factor"))
  return parser.emitError(loc, "inherent attribute 'factor' cannot be parsed from attr-dict ...");
```

所以「ODS 属性」与「discardable 属性」是两个命名空间：`op->getAttr("count")` 与 `getProperties().count` 不是同一条路径。Ch 6 从存储角度讲过；这里要记住的是**它由 ODS 生成物强制，不是约定**。

## 9.7 ODS 约束 vs C++ verifier 的分工

生成顺序（`PackOp::verifyInvariants`，`MyOps.cpp.inc:1449`）已经给出了答案：

```cpp
::llvm::LogicalResult PackOp::verifyInvariants() {
  if(::mlir::succeeded(verifyInvariantsImpl()) && ::mlir::succeeded(verify()))
    return ::mlir::success();
  return ::mlir::failure();
}
```

先 ODS（属性存在性 → 属性约束 → 操作数类型 → 结果类型），再你的 `verify()`。分工原则：

| 检查内容 | 放哪 | 原因 |
|---|---|---|
| 单个值的类型类别/位宽 | ODS 类型约束 | 生成谓词，零成本，错误消息统一 |
| 属性的存在性、类型、简单值域（>0、非负） | ODS `ConfinedAttr` | 同上；`DefaultValuedAttr` 还能补默认值 |
| 操作数之间「同类型/同 shape」 | ODS trait（`SameOperandsAndResultType`、`AllTypesMatch`） | 已有成熟实现，别重写 |
| 需要读属性值才能判断的跨值关系 | C++ `verify()` | 例：`count == vals.size()`、`scale > 0`、`zero_point` 在范围内 |
| 需要遍历 region 内部 op | `hasRegionVerifier` + `verifyRegions()` | `verify()` 阶段 region 可能尚未验证完 |
| 一次报多个错误、带 note | C++ `verify()` + `emitOpError`/`IncomingDiagnostic` | ODS 遇错即返回，不聚合 |

边界例子：`qtx.matmul` 要检查 `result.scale == lhs.scale * rhs.scale`（浮点容差），单值谓词无法表达，必须 C++；但「result 是 qtensor」应留在 ODS，否则每个 verifier 都要重写 `isa<QtxTensorType>`。

## 9.8 踩雷集锦

以下五条都是本次实测的真实失败，不是“可能发生”。

**1）多个变长操作数没有 segment 规格。** `MapOp` 同时有 `Optional<I32>` 和 `Variadic<I32>`：

```
test.td:50:5: error: op has multiple variadic operands but no specification over their sizes
def My_MapOp : MyOp<"map", [Pure, NoTerminator]> {
```

修法：加 `AttrSizedOperandSegments` trait（或 `SameVariadicOperandSize`，但 Optional 不算同长，所以这里只能前者）。加完生成物会在 parse 末尾写：

```cpp
::llvm::copy(::llvm::ArrayRef<int32_t>({1, static_cast<int32_t>(fallbackOperands.size()),
             static_cast<int32_t>(extraOperands.size())}),
             result.getOrAddProperties<MapOp::Properties>().operandSegmentSizes.begin());
```

**2）变长操作数后面直接跟属性。** 最初的 format 是 ``"$vals `,` $count attr-dict ..."``，解析失败：

```
roundtrip.mlir:3:24: error: expected SSA operand
  %0 = myd.pack %a, %b, 2 : i32, i32
                       ^
```

原因：`$vals` 的 `parseOperandList` 会一直吃到分隔符，`2` 被当成 SSA operand。修法是把定长部分放前面（``$count `,` $vals``），或用 `custom<...>` 自己控制边界。

**3）固有属性没绑定。** `PackOp` 的 format 原本是 ``"$vals attr-dict `:` type($vals)"``，tblgen 直接拒绝：

```
error: strict properties in assembly format requires prop-dict unless all inherent attributes and properties are bound in the custom assembly format; missing attribute 'count'
```

这不是 parser 的运行时错误，是 tblgen 的静态检查——越早越好。

**4）`SizedRegion<1>` 但 region 是空的。** 这是最初的实验版本（最终版改成 `AnyRegion`，原因见 Ch 11 的往返失败）。`{}` 解析成 0 个 block：

```
error: 'myd.map' op region #0 ('body') failed to verify constraint: region with 1 blocks
```

要么写显式 block（`^bb0:`），要么用 `AnyRegion`/`SizedRegion<0>` 并在语义上接受空 region。注意显式 block 也有坑：printer 会省略无参数 block，导致 `SizedRegion<1>` 的往返不闭合。

**5）`fold` 返回 `Attribute` 但没有 `materializeConstant`。** `ScaleOp::fold` 对 `factor == 0` 返回 `FloatAttr`，`--canonicalize` 后 op 原样留下（`scale 0.000000e+00`），不报错也不折叠。folder 需要 `materializeConstant` 才能把 `Attribute` 变常量 op；返回 `Value` 不需要，所以 `myd.add %i, %c0` 正常折成 `%i`。

## 9.9 对比与取舍

| 方案 | 适用 | 代价/风险 | 什么时候别用 |
|---|---|---|---|
| ODS 单值类型/属性约束 | 绝大多数“这个值必须是什么” | 错误消息固定、不能跨值 | 需要看两个值的关系时 |
| ODS trait（`SameOperandsAndResultType`、`AllTypesMatch`） | 同型、同 shape、可广播 | trait 语义比名字宽松，可能接受你不想要的组合 | qtx 这种要求 qparams 逐位相同的场景 |
| `ConfinedAttr` | 属性值域（正数、范围） | 只能表达单属性谓词 | 依赖其他属性/操作数 |
| C++ `verify()` | 跨值、跨属性、聚合诊断 | 手写、易漏、错误消息要自己维护 | 单值类型检查（重复造轮子） |
| `hasRegionVerifier` | 需要看 region 内部 | 执行时机更晚，不能假设 region 已合法 | 只检查 region block 数量（用 `SizedRegion`） |

## 9.10 动手练习

1. 加 `My_CastOp`：`(ins AnyInteger:$in) -> AnyInteger`，要求位宽相同但 signedness 可不同。先用 ODS trait，失败后改 `verify()`，比较错误消息。
2. 把 `count` 改成 `DefaultValuedAttr<I32Attr, "0">`，观察不写 `count` 时 IR 与 `-mlir-print-op-generic` 的差异。
3. 给 `My_AddOp` 加 `AllTypesMatch<["lhs", "rhs", "result"]>`，用 `si32` 测试它是否比 `SameOperandsAndResultType` 更严格。
4. 故意删掉 `MyDialect.cpp` 里的 `AddOp::fold` 定义，重新编译并只做 parse（不 canonicalize），再跑 `--canonicalize`，记录两种结果。解释为什么一个成功、一个 `symbol lookup error`。
5. 把 `My_MapOp` 的 region 改成 `SizedRegion<2>`，构造只有 1 个 block 的输入，粘贴完整报错。

## 本章重点整理

- ODS 的输入是 `Op` 的字段；本树操作数容器叫 `Arguments`（`OpBase.td:479`），不是 `Operands`。
- 类型/属性约束最终变成 `verifyInvariantsImpl()` 里的谓词；它作为 `OpInvariants` trait 执行，顺序在用户 trait 之前。
- `I32` = signless 32 位 + buildable；`AnyInteger` = 任意 `IntegerType`。`si32` 不满足 `I32`。
- `Variadic`/`Optional` 的谓词与单值相同，差别在 segment 长度；多变长必须声明 segment 方案。
- ODS 属性进 `Properties`，不进 attr-dict；format 必须绑定或显式用 `prop-dict`。
- `SameOperandsAndResultType` 检查元素类型与 shape 兼容，不是类型对象相等。
- `hasVerifier` 生成 `verify()`，在 ODS 检查之后调用；`hasRegionVerifier` 更晚。

## 自我检核

- [ ] 能画出 `your.td → .h.inc/.cpp.inc → verifyInvariantsImpl → OpInvariants trait` 的调用链。
- [ ] 能解释为什么 `I32` 拒绝 `si32`，而 `AnyInteger` 接受。
- [ ] 能说出 `Optional<T>` 与 `Variadic<T>` 在生成 verifier 上的差异。
- [ ] 能解释 `attr-dict` 里为什么看不到 `count`，以及生成的检查在哪一行。
- [ ] 能判断一个检查该放 ODS、trait、还是 C++ verifier，并说出理由。
- [ ] 知道 `fold` 返回 `Attribute` 与返回 `Value` 的运行时差异。

## 延伸阅读

- `mlir/include/mlir/IR/OpBase.td`：从 345 行的 `Op` 读到 466 行的 traits；这是 ODS 的完整输入面。
- `mlir/include/mlir/IR/CommonTypeConstraints.td`：109（`Type`）、133（`Variadic`）、240（`AnyInteger`）、270（`I`）。和本章 9.5 对照读。
- `mlir/include/mlir/IR/CommonAttrConstraints.td`：29（`Attr`）、393（`TypeAttrBase`）、801（`ConfinedAttr`）、844（`IntPositive`）。
- `mlir/docs/DefiningDialects/Operations.md`：ODS 的官方叙述；注意它和本树的生成物细节可能有措辞差异，以源码为准。
- `mlir/lib/IR/Operation.cpp:1114`：`verifySameOperandsAndResultType` 的真实语义，读完就不会再把它当“类型完全相同”。
- 下一章要用的生成器：`mlir/tools/mlir-tblgen/OpDefinitionsGen.cpp`。

→ 下一章：[Ch 10 — mlir-tblgen 生成物逐行解剖](./10-tblgen-generated-code.md)
