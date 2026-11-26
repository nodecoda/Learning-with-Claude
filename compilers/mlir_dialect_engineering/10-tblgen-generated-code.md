# Ch 10 — mlir-tblgen 生成物逐行解剖

> **目标**：拿到一份 2.4 万行的 `.cpp.inc` 不再发怵：知道每个成员由 `OpDefinitionsGen.cpp` 的哪个函数生成、哪部分是声明、哪部分必须你手写，并能用生成物反查 bug。
>
> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`/home/ubuntu/llvm/builds/pr-ctpop/bin`，LLVM/MLIR `24.0.0git`。实验目录 `/tmp/mlir-de-w3/`。
>
> **注意**：生成物行号是本次运行的快照；你改了 `.td` 就会漂移。定位时用 grep 搜符号，不要背行号。

## 10.1 为什么需要读懂生成物

ODS 的调试体验有个断层：`.td` 里只写了一句 `I32:$lhs`，运行时报错却是

```
error: 'myd.add' op operand #0 must be 32-bit signless integer, but got 'si32'
```

从「一句声明」到「一条消息」，中间隔着一层生成代码。不读这层代码，你会遇到三类无法解释的现象：

1. **声明了 `hasFolder = 1`，但 fold 从不触发**——因为 `.cpp.inc` 只生成声明，定义要你写；缺定义在 shared library 里甚至能链接通过。
2. **verifier 明明写了，却没在预期顺序执行**——因为 ODS 检查是 `OpInvariants` trait，顺序由 trait 列表决定。
3. **改完生成物立刻失效**——因为 `.inc` 是构建产物，源头是 `.td`。

读生成物的收益是反向的：以后看到任何 op 的怪异行为，你能在 30 秒内判断「这是 ODS 生成的，还是人写的」。

## 10.2 生成命令与产物规模

以 `arith` 为例（全部实跑）：

```bash
TREE=/home/ubuntu/llvm/trees/pr-ctpop
BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
cd /tmp/mlir-de-w3

$BIN/mlir-tblgen -gen-op-decls \
  $TREE/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td \
  -I $TREE/mlir/include -o ArithOps.h.inc
$BIN/mlir-tblgen -gen-op-defs \
  $TREE/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td \
  -I $TREE/mlir/include -o ArithOps.cpp.inc

wc -l ArithOps.h.inc ArithOps.cpp.inc
```

实测：

```
  14678 ArithOps.h.inc
  24234 ArithOps.cpp.inc
```

输入是 2127 行的 `ArithOps.td`，输出 3.9 万行。比例说明一件事：**生成物里绝大部分是重复结构**（accessor、builder 重载、properties 管道），真正承载语义的只有少数几段。

两个文件都是「多宏包含」格式，同一个文件会被 include 多次：

```cpp
// ArithOps.cpp.inc:12-17
#ifdef GET_OP_LIST
#undef GET_OP_LIST

::mlir::arith::AddFOp,
::mlir::arith::AddIOp,
::mlir::arith::AddUIExtendedOp,
...
#endif // GET_OP_LIST

#ifdef GET_OP_CLASSES
#undef GET_OP_CLASSES
...
#endif // GET_OP_CLASSES
```

方言的 `initialize()` 用 `GET_OP_LIST` 注册，`.cpp` 用 `GET_OP_CLASSES` 取定义；`MyOps.cpp.inc` 同构。这也是上一章那个 `undefined symbol TypeIDResolver` 的根因：只 include 了 `GET_OP_LIST`，没 include `GET_OP_CLASSES`。

## 10.3 底层机制：生成器的调用顺序

`OpEmitter` 的构造函数（`mlir/tools/mlir-tblgen/OpDefinitionsGen.cpp:1034` 起）按固定顺序生成成员，这个顺序就是 `.h.inc` 里的成员顺序：

```cpp
// OpDefinitionsGen.cpp:1049-1074（节选）
  genAttrNameGetters();
  genOpAsmInterface();
  genOpNameGetter();
  genNamedOperandGetters();
  genNamedOperandSetters();
  genNamedResultGetters();
  genNamedRegionGetters();
  genNamedSuccessorGetters();
  genPropertiesSupport();
  ...
  genBuilder();
  genPopulateDefaultAttributes();
  genParser();
  genPrinter();
  genVerifier();
  genCustomVerifier();
  genCanonicalizerDecls();
  genFolderDecls();
  genTypeInterfaceMethods();
  genOpInterfaceMethods();
  generateOpFormat(op, opClass);
  genSideEffectInterfaceMethods();
```

对照表（行号均为本树 `OpDefinitionsGen.cpp`）：

| 生成物成员 | 生成函数 | 行号 |
|---|---|---|
| `class AddIOp` + trait 列表 | `genTraits` + `emitDecl` | 4065 / 1094 |
| `getOperationName` | `genOpNameGetter` | 4136 |
| `getODSOperandIndexAndLength` / `getODSOperands` / `getLhs` | `genNamedOperandGetters` | 2212 |
| `getODSResults` / `getResult` | `genNamedResultGetters` | 2290 |
| `Properties` 结构、get/set、bytecode 读写 | `genPropertiesSupport` | 1302 |
| `build` / `create` 重载 | `genBuilder` | 2991 |
| `parse` / `print` | `genParser` / `genPrinter` | 3793 / 3809 |
| `verifyInvariantsImpl` | `genVerifier` | 3821 |
| `verify()` 调用（`hasVerifier`） | `genCustomVerifier` | 3863 |
| `getCanonicalizationPatterns` 声明 | `genCanonicalizerDecls` | 3447 |
| `fold` 声明 | `genFolderDecls` | 3488 |
| `getEffects` | `genSideEffectInterfaceMethods` | 3566 |

`generateOpFormat`（1073）把 `assemblyFormat` 的代码生成委托给 `OpFormatGen.cpp`，第 11 章展开。

## 10.4 逐段解剖 `arith.addi`

### 10.4.1 类与 trait 列表

`ArithOps.h.inc:1741`：

```cpp
class AddIOp : public ::mlir::Op<AddIOp, ::mlir::OpTrait::ZeroRegions,
      ::mlir::OpTrait::OneResult, ::mlir::OpTrait::OneTypedResult<::mlir::Type>::Impl,
      ::mlir::OpTrait::ZeroSuccessors, ::mlir::OpTrait::NOperands<2>::Impl,
      ::mlir::OpTrait::OpInvariants, ::mlir::BytecodeOpInterface::Trait,
      ::mlir::OpTrait::IsCommutative, ...,
      ::mlir::arith::ArithIntegerOverflowFlagsInterface::Trait,
      ::mlir::OpTrait::SameOperandsAndResultType, ...,
      ::mlir::InferTypeOpInterface::Trait> {
```

trait 列表不是抄来的，是 `ArithOps.td` 的 trait、interface 加 ODS 自动推导的结果：

- `NOperands<2>`、`OneResult`、`ZeroRegions`、`ZeroSuccessors` 由 dag 自动推；
- `OpInvariants` 由 ODS 自动加，承接 `verifyInvariantsImpl`；
- `BytecodeOpInterface` 是因为有 properties；
- `InferTypeOpInterface` 来自 ODS 对 `SameOperandsAndResultType` 的硬编码特例（`mlir/lib/TableGen/Operator.cpp:418-435`）；
- `NoMemoryEffect`（在 `Arith_Op` 基类里）派生出 `MemoryEffectOpInterface` + `getEffects`。

顺序有意义：`OpInvariants` 在 `SameOperandsAndResultType` 之前（`OpDefinition.h:435-445` 的注释明确要求 "after core traits and before any other user defined traits"）。所以类型/属性错误先于同型错误报出。

### 10.4.2 `getOperationName`

```cpp
// ArithOps.h.inc:1772
static constexpr ::llvm::StringLiteral getOperationName() {
  return ::llvm::StringLiteral("arith.addi");
}
```

由 `genOpNameGetter`（4136）生成，函数体只有 `return StringLiteral(opName)`。它是 `constexpr`，所以能出现在 `static_assert` 和模板参数里。名字来自 `Op<dialect, mnemonic>` 拼接，不是 def 名。

### 10.4.3 `getODSOperands` / `getODSResults`

```cpp
// ArithOps.h.inc:1780-1800
std::pair<unsigned, unsigned> getODSOperandIndexAndLength(unsigned index) {
  return {index, 1};
}
::mlir::Operation::operand_range getODSOperands(unsigned index) {
  auto [start, length] = getODSOperandIndexAndLength(index);
  return getOperation()->getOperands().slice(start, length);
}
::mlir::TypedValue<::mlir::Type> getLhs() {
  return ::llvm::cast<::mlir::TypedValue<::mlir::Type>>(*getODSOperands(0).begin());
}
```

`genNamedOperandGetters`（2212）决定两件事：索引/长度从哪来、accessor 返回什么类型。

- 全定长：`{index, 1}`，O(1)。
- 有 variadic：长度不再固定，`getODSOperandIndexAndLength` 变成 out-of-line 定义。上一章的 `PackOp`（单个 variadic）里它是 `variadicSize = (getNumOperands() - 0) / 1`；多段时才读 `operandSegmentSizes`。
- 返回类型：`Arith_SignlessIntegerOrIndexLike` 的 cppType 是 `::mlir::Type`（见 `ArithOps.td:27` 的 `TypeOrValueSemanticsContainer`），所以这里是 `TypedValue<Type>`；上一章的 `I32` 则是 `TypedValue<IntegerType>`。

结果侧（2290）同构：

```cpp
// ArithOps.h.inc:1807
::mlir::Operation::result_range getODSResults(unsigned index) {
  auto valueRange = getODSResultIndexAndLength(index);
  return {std::next(getOperation()->result_begin(), valueRange.first),
          std::next(getOperation()->result_begin(), valueRange.first + valueRange.second)};
}
```

注意：`getODSOperands` 返回的是 **Operation 上的切片**，adaptor 上的同名函数返回 `RangeT` 的切片。调试时混用会得到“值对但类型不同”的假象。

### 10.4.4 `getProperties`

`getProperties()` 本身在基类模板里（`OpDefinition.h:2051`）：

```cpp
template <typename T = ConcreteType>
InferredProperties<T> &getProperties() {
  if constexpr (!hasProperties())
    return getEmptyProperties();
  return *getOperation()->getPropertiesStorage().template as<InferredProperties<T> *>();
}
```

ODS 生成的是 `Properties` 结构和周边管道（`genPropertiesSupport`，1302）：

```cpp
// ArithOps.h.inc:1642-1650
struct Properties {
  using overflowFlagsTy = ::mlir::arith::IntegerOverflowFlagsAttr;
  overflowFlagsTy overflowFlags;
  auto getOverflowFlags() const {
    auto &propStorage = this->overflowFlags;
    return ::llvm::dyn_cast_or_null<::mlir::arith::IntegerOverflowFlagsAttr>(propStorage);
  }
  void setOverflowFlags(const ::mlir::arith::IntegerOverflowFlagsAttr &propValue) {
    this->overflowFlags = propValue;
  }
  ...
};
```

以及 `.cpp.inc` 里一整套字典/哈希/bytecode 适配：

```cpp
// ArithOps.cpp.inc:991 起
setPropertiesFromAttr / getPropertiesAsAttr / computePropertiesHash /
getInherentAttr / setInherentAttr / walkInherentAttrs /
verifyInherentAttrs / readProperties / writeProperties
```

这段是第 6 章「properties 与 bytecode」的生成侧证据：**properties 的序列化格式不是手写的**，字段名与顺序由 ODS 决定。`readProperties`（1055）与 `writeProperties`（1062）只读写 `overflowFlags` 一个字段；新增属性会同时改变字节码格式，这就是 Ch 29 的版本兼容问题源头。

### 10.4.5 `build`

`genBuilder`（2991）按「结果类型是否可推」生成多组重载。最基础的一组（`ArithOps.cpp.inc:1077`）：

```cpp
void AddIOp::build(::mlir::OpBuilder &odsBuilder, ::mlir::OperationState &odsState,
                   ::mlir::Type result, ::mlir::Value lhs, ::mlir::Value rhs,
                   ::mlir::arith::IntegerOverflowFlagsAttr overflowFlags) {
  auto &odsProperties = odsState.getOrAddProperties<Properties>();
  odsState.addOperands(lhs);
  odsState.addOperands(rhs);
  if (overflowFlags) {
    odsProperties.overflowFlags = overflowFlags;
  }
  odsState.addTypes(result);
}
```

可推结果的一组（1099）不接收 `Type`，而是调用接口：

```cpp
if (::mlir::succeeded(AddIOp::inferReturnTypes(odsBuilder.getContext(), ...)))
  odsState.addTypes(inferredReturnTypes);
else
  ::mlir::detail::reportFatalInferReturnTypesError(odsState);
```

三个可观察结论：

1. builder 不做 verifier 的工作；`overflowFlags == nullptr` 时直接跳过，默认值由 `populateDefaultProperties` 补。
2. 结果类型可推时，传错 `Type` 的入口不存在——这是类型安全，不是便利。
3. 属性写进 `Properties`，不是 `odsState.addAttribute`。手写 builder 时照抄 `addAttribute` 会生成一个“看起来有属性、实际 properties 为空”的 op，verifier 报 `requires attribute 'overflowFlags'`。

### 10.4.6 `parse` / `print`

`assemblyFormat` 存在时，`genParser`（3793）/`genPrinter`（3809）调用 `generateOpFormat`，实际代码由 `OpFormatGen.cpp` 产出。`arith.addi` 的 parse（`ArithOps.cpp.inc:1391`）关键段：

```cpp
lhsOperandsLoc = parser.getCurrentLocation();
if (parser.parseOperand(lhsRawOperand)) return ::mlir::failure();
if (parser.parseComma()) return ::mlir::failure();
rhsOperandsLoc = parser.getCurrentLocation();
if (parser.parseOperand(rhsRawOperand)) return ::mlir::failure();
if (::mlir::succeeded(parser.parseOptionalKeyword("overflow"))) {
  if (parser.parseCustomAttributeWithFallback(overflowFlagsAttr, ::mlir::Type{})) ...
}
...
result.addTypes(resultTypes);
if (parser.resolveOperands(lhsOperands, resultTypes[0], lhsOperandsLoc, result.operands))
  return ::mlir::failure();
```

`print`（1444）：

```cpp
_odsPrinter << getLhs();  _odsPrinter << ",";  _odsPrinter << getRhs();
if (getOverflowFlagsAttr() != ::mlir::arith::IntegerOverflowFlagsAttr::get(
        ::mlir::OpBuilder((*this)->getContext()).getContext(),
        ::mlir::arith::IntegerOverflowFlags::none)) {
  _odsPrinter << " overflow";
  _odsPrinter.printStrippedAttrOrType(getOverflowFlagsAttr());
}
_odsPrinter.printOptionalAttrDict((*this)->getDiscardableAttrDictionary().getValue());
```

注意两件事：print 用 `getDiscardableAttrDictionary()`，所以固有属性不会重复打印；`printStrippedAttrOrType` 会省掉可推导的类型。这些选择全由 format 与 properties 模型决定，第 11 章展开。

### 10.4.7 `verifyInvariants`

```cpp
// ArithOps.cpp.inc:1345
::llvm::LogicalResult AddIOp::verifyInvariantsImpl() {
  auto tblgen_overflowFlags = getProperties().overflowFlags; (void)tblgen_overflowFlags;
  if (::mlir::failed(__mlir_ods_local_attr_constraint_ArithOps3(*this, tblgen_overflowFlags, "overflowFlags")))
    return ::mlir::failure();
  {
    unsigned index = 0;
    auto valueGroup0 = getODSOperands(0);
    for (auto v : valueGroup0)
      if (::mlir::failed(__mlir_ods_local_type_constraint_ArithOps2(*this, v.getType(), "operand", index++)))
        return ::mlir::failure();
    ...
  }
  ...
  return ::mlir::success();
}

::llvm::LogicalResult AddIOp::verifyInvariants() {
  return verifyInvariantsImpl();
}
```

顺序固定：属性存在性（仅无默认值的属性）→ 属性约束 → 操作数类型 → 结果类型。`tblgen_` 前缀是生成器的防撞名约定（`OpDefinitionsGen.cpp:60`）。

### 10.4.8 `fold` 与 `getCanonicalizationPatterns`

`.h.inc` 只有声明：

```cpp
// ArithOps.h.inc:1875-1876
static void getCanonicalizationPatterns(::mlir::RewritePatternSet &results, ::mlir::MLIRContext *context);
::mlir::OpFoldResult fold(FoldAdaptor adaptor);
```

`.cpp.inc` **没有**这两个函数的定义（`grep -n "AddIOp::fold" ArithOps.cpp.inc` 无命中）。定义在 `mlir/lib/Dialect/Arith/IR/ArithOps.cpp:469`：

```cpp
OpFoldResult arith::AddIOp::fold(FoldAdaptor adaptor) {
  if (matchPattern(adaptor.getRhs(), m_Zero()))
    return getLhs();
  if (auto sub = getLhs().getDefiningOp<SubIOp>())
    if (getRhs() == sub.getRhs())
      return sub.getLhs();
  ...
  return constFoldBinaryOp<IntegerAttr>(adaptor.getOperands(), ...);
}

void arith::AddIOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                MLIRContext *context) {
  patterns.add<AddIAddConstant, AddISubConstantRHS, ...>(context);
}
```

`genFolderDecls`（3488）还决定签名：单结果且无变长结果是 `OpFoldResult fold(FoldAdaptor)`；否则 `LogicalResult fold(FoldAdaptor, SmallVectorImpl<OpFoldResult>&)`。所以多看一个多结果 op 的声明，就能反推它的 fold 该怎么写。

这是 ODS 最容易被误解的边界：**`hasFolder = 1` 是“允许我调用你的 fold”，不是“帮我生成 fold”**。

### 10.4.9 `getEffects`

`NoMemoryEffect` 让 ODS 生成接口 trait 和一个空实现：

```cpp
// ArithOps.cpp.inc:1466-1467
void AddIOp::getEffects(::llvm::SmallVectorImpl<::mlir::SideEffects::EffectInstance<
                        ::mlir::MemoryEffects::Effect>> &effects) {
}
```

空 body 不是漏生成：`NoMemoryEffect` 的语义就是“没有 effect”。如果 op 声明了 `MemoryEffects<[MemRead]>` 之类的 trait，`genSideEffectInterfaceMethods`（3566）会把对应 effect 填进来。判断一个 op 是否可 CSE，先看这里，再看 `Pure`（`Pure = AlwaysSpeculatable + NoMemoryEffect`，`mlir/include/mlir/Interfaces/SideEffectInterfaces.td:155`）。

## 10.5 手写 class vs 生成 class

`AddIOp` 类声明约 160 行（`h.inc:1741-1900`），另有 adaptor 与 `Properties`。如果手写，需要自己维护：

| 成员 | 生成来源 | 手写成本/风险 |
|---|---|---|
| `getOperationName` | `genOpNameGetter` | 低，但容易与 `.td` 名字不一致 |
| `getODSOperandIndexAndLength` | `genNamedOperandGetters` | 多变长时长度计算易错 |
| typed accessor（`getLhs` 等） | 同上 | 类型 cast 重复 |
| `Properties` + 序列化 | `genPropertiesSupport` | 高：bytecode 兼容性靠手写几乎不可维护 |
| 17 个 `build`/`create` 重载（本次生成物） | `genBuilder` | 高：漏 `addTypes`/properties |
| `verifyInvariantsImpl` | `genVerifier` | 中：约束一变就要改 |
| `parse`/`print` | `OpFormatGen` | 高：位置信息、可选组、往返对称性 |
| `fold`/canonicalizer | 仅声明 | 必须手写（这是设计，不是缺失） |
| `getEffects` | `genSideEffectInterfaceMethods` | 低，但接口声明要对 |

结论：**生成 class 负责“结构与管道”，手写部分负责“语义与策略”**。把语义写进 `.td` 只会得到声明；把结构搬到 C++ 只会增加漂移面。

## 10.6 用生成物定位 bug 的四步法

以 `arith.addi` 传 `f32` 为例。

**第 1 步：从错误消息取锚点。** 消息给出 op 名、`operand #0`、期望描述：

```
bad_arith.mlir:2:8: error: 'arith.addi' op operand #0 must be signless-non-zero-bitwidth-integer-like, but got 'f32'
```

**第 2 步：在 `.cpp.inc` 找产生这条消息的 constraint 函数。**

```bash
grep -n "must be signless-non-zero-bitwidth-integer-like" ArithOps.cpp.inc
```

命中 `95:__mlir_ods_local_type_constraint_ArithOps2`；再看 verifier 调用点 `1355`，确认它作用在 `getODSOperands(0)` 和 `(1)` 上。

**第 3 步：回到 `.td` 找约束定义。** `ArithOps.td:197` 用的是 `Arith_SignlessIntegerOrIndexLike`，定义在 `ArithOps.td:27`：

```tablegen
def Arith_SignlessIntegerOrIndexLike : TypeOrValueSemanticsContainer<
    AnyNonZeroBitwidthSignlessIntegerOrIndex,
    "signless-non-zero-bitwidth-integer-like">;
```

到这一步就能判断：f32 被拒是**设计如此**，不是 bug；要支持浮点应换 op（`arith.addf`），不是放宽约束。

**第 4 步：用重生成验证假设。** 修改 `.td` 后重新跑 `mlir-tblgen`，`diff` 新旧 `.cpp.inc` 中该 constraint 函数与消息字符串。若 diff 为空，说明你改的不是这条约束（常见于改错基类或 trait 继承链）。

这套方法对“符号未定义”类问题同样有效，只是第 2 步换成查声明：

```bash
grep -n "AddIOp::fold" ArithOps.cpp.inc   # 无输出 → 定义在别处或缺失
```

## 10.7 踩雷集锦

**1）`hasFolder` 只生成声明，缺定义在 `.so` 里能链接通过。** 把实验方言的 `AddOp::fold` 删掉重新编译插件，`mlir-opt` 只解析不折叠时一切正常；一跑 `--canonicalize`：

```
mlir-opt: symbol lookup error: ./MyDialectPlugin_nofold.so: undefined symbol:
_ZN3myd5AddOp4foldENS_19AddOpGenericAdaptorIN4llvm8ArrayRefIN4mlir9AttributeEEEEE
```

原因：shared library 默认允许未定义符号，解析推迟到首次调用。**“编过了”不等于“实现了”。**

**2）`hasVerifier` 缺定义更早爆。** 删掉 `PackOp::verify` 后，连 parse 都过不去：

```
mlir-opt: symbol lookup error: ./MyDialectPlugin_noverify.so: undefined symbol:
_ZN3myd6PackOp6verifyEv
```

因为 verifier 在解析后立即运行。

**3）在 `.cpp.inc` 里找 fold 逻辑，永远找不到。** `AddIOp::fold` 在 `lib/Dialect/Arith/IR/ArithOps.cpp:469`。生成物只负责把调用接上（`Op<>` 的 fold hook），不负责策略。

**4）直接改 `.inc`。** 文件头写着 `Automatically generated file, do not edit!` / `From: ArithOps.td`。下次构建被覆盖，且 code review 会拒绝。

**5）以为 `getODSOperands` 在 op 与 adaptor 上等价。** op 版切的是 `Operation::getOperands()`；adaptor 版切的是构造时传入的 `RangeT odsOperands`。在常量折叠路径里 adaptor 的 `RangeT` 可能是 `ArrayRef<Attribute>`，混用会拿到的不是 SSA 值。

## 10.8 对比与取舍

| 选择 | 适用 | 代价 |
|---|---|---|
| 读 `.td` 定位语义 | 判断“该不该接受某类型” | 看不到生成顺序与消息文本 |
| 读 `.cpp.inc` 定位实现 | 消息、verifier 顺序、builder 行为 | 3.9 万行，必须 grep 锚点 |
| `hasFolder` + 手写 fold | 代数化简、常量折叠 | 必须处理 `Attribute` vs `Value` 返回 |
| `hasCanonicalizeMethod` | 单模式、逻辑简单 | 只生成一个 `canonicalize`，不能注册多模式 |
| `hasCanonicalizer` + 多 pattern | 需要组合、优先级、共享工具 | 模式类要自己维护 |
| 手写整个 op 类 | 极端动态、ODS 表达不了 | 放弃 properties/bytecode/format 的全部生成收益 |

## 10.9 动手练习

1. 重新生成 `ArithOps.h.inc`，`grep -n "getODSOperandIndexAndLength" ` 找出至少 3 种不同实现（定长、variadic、variadic-of-variadic），解释各自的长度来源。
2. 找 `AddUIExtendedOp`（两个结果），对比它的 `fold` 声明与 `AddIOp` 的差异，回到 `genFolderDecls`（3488）确认分支条件。
3. 复制 `ArithOps.td` 到 `/tmp`，把 `Arith_SignlessIntegerOrIndexLike` 换成 `AnyInteger`，重生成后 `diff` constraint 函数，确认 `f32` 是否仍被拒。
4. 删掉实验方言的 `AddOp::fold` 定义，分别跑 parse 与 `--canonicalize`，解释两次结果为何不同。
5. 对 `arith.addi` 跑 `-mlir-print-op-generic`，指出 `overflowFlags` 在输出中的位置，并解释为什么它不在 `attr-dict` 里。

## 本章重点整理

- `.h.inc` 是声明与内联 accessor；`.cpp.inc` 是 build/parse/print/verify/properties 管道；fold 与 canonicalizer 只有声明。
- 成员生成顺序固定（`OpDefinitionsGen.cpp:1049-1074`），trait 顺序决定 verifier 顺序。
- `OpInvariants` 把 `verifyInvariantsImpl` 接入 trait 验证链。
- properties 的字典、哈希、bytecode 读写全部由 `genPropertiesSupport` 生成。
- builder 不验证；结果可推时没有传 `Type` 的入口；属性必须写进 properties。
- `hasFolder`/`hasVerifier` 是“声明开关”，实现缺失在 shared library 中可能延迟到运行时才爆。
- 定位 bug 的顺序：错误消息 → constraint 函数 → `.td` 约束 → 重生成 diff。

## 自我检核

- [ ] 能说出 `ArithOps.h.inc:1741` 里每个 trait 的来源（dag 推导、显式声明、接口隐含）。
- [ ] 能解释 `verifyInvariantsImpl` 与 `OpInvariants` trait 的关系。
- [ ] 知道 `fold` 与 `getCanonicalizationPatterns` 的定义为什么不在 `.cpp.inc`。
- [ ] 能根据 `hasFolder` 的声明签名判断 op 有几个结果。
- [ ] 能解释为什么缺 fold 定义的插件能加载、却在 canonicalize 时崩溃。
- [ ] 能从一条 verifier 错误消息反查到 `.td` 的具体约束行。

## 延伸阅读

- `mlir/tools/mlir-tblgen/OpDefinitionsGen.cpp`：先读 1034-1076（生成顺序），再按需跳 2212（operand）、2991（builder）、3821（verifier）、3447/3488（canonicalizer/folder）。
- `mlir/tools/mlir-tblgen/OpFormatGen.cpp`：`parse`/`print` 的真正实现；第 11 章逐段用。
- `mlir/include/mlir/IR/OpDefinition.h:440`：`OpInvariants`；`2051`：`getProperties()`。
- `mlir/lib/Dialect/Arith/IR/ArithOps.cpp:469`：真实 fold/canonicalizer 写法，和生成声明对照读。
- `mlir/docs/DefiningDialects/Operations.md`：官方对生成物的叙述，可当作索引，细节以本树生成物为准。

→ 下一章：[Ch 11 — assemblyFormat 与自定义 parser/printer](./11-assembly-format.md)
