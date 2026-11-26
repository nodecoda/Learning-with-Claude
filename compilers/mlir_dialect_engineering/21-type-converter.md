# Ch 21 — TypeConverter：1:N、materialization、unrealized cast

> **目标**：把 `TypeConverter` 从「写个 lambda 把类型换掉」升级成能解释三件事的机制：为什么 `addConversion` 是**倒序**匹配、为什么类型换完之后还需要 materialization、为什么 `reconcile-unrealized-casts` 有时删得掉 cast 有时删不掉。读完你要能设计 1:N 转换、写出正确方向的 materialization、并在看到 `failed to legalize unresolved ... materialization` 时立刻定位是缺 callback 还是方向写反。
>
> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`/home/ubuntu/llvm/builds/pr-ctpop/bin/mlir-opt`，LLVM/MLIR `24.0.0git`，assertions ON。qtx 实验用 `/tmp/qtx-build/bin/qtx-opt`（同版本）。实验目录 `/tmp/mlir-de-w6/`。

## 为什么需要这个

Dialect conversion 的核心难点不是「把 `arith.addi` 换成 `llvm.add`」，而是**类型世界发生了改变**：

- 旧 IR 里 `%n : index` 被 `arith.cmpi` 使用；新 IR 里 `llvm.icmp` 只认 `i64`。`%n` 还是 `index`，谁把它变成 `i64`？
- `func.func` 的参数类型是 `i64`，pattern 产出的是 `f64`；函数签名要不要改？调用点怎么办？
- `qtx.quantize` 的结果是 `!qtx.qtensor<...>`，`linalg.generic` 的结果是 `tensor<...>`；qtensor 的 block argument 还能被旧 op 使用吗？
- 有的类型转换是 1:N（`f32 → (f16, f16)`），有的是 1:0（`i16` 直接丢掉），还有的是 1:1。

`TypeConverter` 负责回答「类型怎么变」；**materialization** 负责在类型边界上造 IR，把旧世界的值接到新世界上。两者分开，是因为类型转换必须是纯函数（可缓存、可比较），而 materialization 会创建 op、有插入点、可能失败。

24.0.0git 还有一个必须知道的历史变化：`addArgumentMaterialization` 已经被删除（commit `23e3cbb2e82b`，2025-04-17，标题 "Delete 1:N dialect conversion driver"）。网上大量 2023–2024 的教程仍在用它，直接抄会编译失败。本章以本树为准。

## 先建立直觉

### conversion 与 materialization 是两件事

```text
源类型 ──convertType()──> 目标类型          （纯类型函数，不生成 IR）
源值   ──target materialization──> 目标类型的值   （pattern 需要目标类型 operand）
目标值 ──source materialization──> 源类型的值     （旧 user 仍需要源类型）
```

方向的命名以「conversion 的目标」为参照：

- **target materialization**：把源类型的值转成**目标类型**，供转换后的 pattern 使用。
- **source materialization**：把目标类型的值转回**源类型**，供尚未转换的旧 op 使用。

在真实 IR 里可以直接指出来。下面这段来自 `--convert-arith-to-llvm`（完整实验见后文）：

```mlir
%0 = builtin.unrealized_conversion_cast %arg0 : index to i64   // target：给 llvm.icmp 用
...
%3 = builtin.unrealized_conversion_cast %2 : i64 to index      // source：给未转换的 cf.br 用
```

`%arg0` 仍是 `index`（函数签名没转），`llvm.icmp` 要 `i64`，所以第一个是 target；`cf.br` 的 block argument 仍是 `index`，而 `arith.addi` 的结果被换成了 `i64`，所以第二个是 source。

### 1:1、1:N、1:0

| 形式 | 例子 | 结果 |
|---|---|---|
| 1:1 | `i64 → f64`、`!qtx.qtensor<2x4xsi8,...> → tensor<2x4xi8>` | 一个值换一个值，通常无 cast |
| 1:N | `f32 → (f16, f16)` | 一个值换两个值；旧 user 需要 source materialization 合回去 |
| 1:0 | `i16 → （空）` | 值被删除；如果还有 live use，必须「无中生有」materialize 或报错 |

1:N 和 1:0 不只影响 op result，也影响 **block signature**：函数参数、`scf.for` 的 iter_arg、`cf` 的 block argument 都可能是 1:N/1:0。`TypeConverter::SignatureConversion`（`DialectConversion.h:65`）就是为这件事准备的。

## 底层机制

### `addConversion`：形式、顺序、缓存

头文件列了两种回调形式（`DialectConversion.h:143-170`）：

```cpp
///   * std::optional<Type>(T)                       // 1:1
///   * std::optional<LogicalResult>(T, SmallVectorImpl<Type> &)  // 1:N
```

`T` 可以是 `Type`（context-unaware），也可以是 `Value`（context-aware，能看 IR）。两条关键注释：

> Note: Context-unaware conversions are cached, but context-aware conversions are not.
>
> Note: When attempting to convert a type, e.g. via 'convertType', the mostly recently added conversions will be invoked first.

倒序匹配在 `convertTypeImpl` 里实现（`DialectConversion.cpp:3577`）：

```cpp
for (auto indexedConverter : llvm::enumerate(llvm::reverse(conversions))) {
  const ConversionCallbackFn &converter = indexedConverter.value();
  std::optional<LogicalResult> result = converter(typeOrValue, results);
  if (!result) { ... continue; }   // nullopt：这条规则不适用，试下一个
  ...
  return success();
}
```

qtx 的参考实现正好用到了这条规则（`qtx/lib/Conversion/QtxToLinalg.cpp:50`）：

```cpp
// Every type that is not a quantized tensor is already legal; register the
// identity conversion first so that the `QTensorType` conversion below is
// tried first (conversions are matched in reverse registration order).
addConversion([](Type type) -> Type { return type; });
addConversion([](QTensorType type) -> Type {
  auto storage = cast<IntegerType>(type.getStorageType());
  auto signless = IntegerType::get(type.getContext(), storage.getWidth());
  return RankedTensorType::get(type.getShape(), signless);
});
```

如果两行调换，identity 会先匹配 `QTensorType` 并原样返回，qtensor 永远不会被降成 tensor。这是「注册顺序 = 匹配优先级」的最直接例子。

三个返回值的语义要分清：

- `std::nullopt`：这条规则不适用，**继续试下一条**。
- `failure()`（1:N 形式）/ `nullptr`（1:1 形式）：转换失败，**不再试下一条**。
- 成功但结果为空 vector：类型被 1:0 删除。

### 缓存与 context-aware 的分界

`convertTypeImpl` 只缓存「最后一条 context-aware 规则之前」的 context-unaware 结果（`:3605`）：

```cpp
auto isCacheable = [&](int index) {
  int numberOfConversionsUntilContextAware =
      conversions.size() - 1 - contextAwareTypeConversionsIndex;
  return index < numberOfConversionsUntilContextAware;
};
```

原因很直白：`Value` 规则可以看 IR，同一个 `Type` 在不同 value 上可能给出不同结果，不能缓存。代价是：一旦你注册了任何 `Value` 规则，它之后（注册顺序更晚、匹配更早）的所有规则都不缓存。context-aware 转换也因此**不能在 rollback 模式下完全工作**——`TestTypeConversionDriver` 的注释明确说，在 rollback 模式下 `v.getParentRegion()` 可能为空。

### `convertType(Type)` 与 `convertType(Value)`

```cpp
Type TypeConverter::convertType(Type t) const {          // :3652
  SmallVector<Type, 1> results;
  if (failed(convertType(t, results))) return nullptr;
  return results.size() == 1 ? results.front() : nullptr;  // 1:N 返回 nullptr
}
```

这个细节经常坑人：`convertType` 的单类型版本对 1:N 转换返回 `nullptr`，和「转换失败」无法区分。要支持 1:N，必须用 `convertType(Type, SmallVectorImpl<Type>&)` 或 `convertType(Value, ...)`。同理，`TypeConverter::isLegal(Type)` 只是 `convertType(type) == type`（`:3690`）——它对 1:N 类型永远返回 false，所以「合法」判断在 1:N 场景必须自己写。

### 1:1 / 1:N / 1:0 的落点：SignatureConversion

block argument 的类型转换不是 `replaceOp` 能表达的，要用 `SignatureConversion`（`DialectConversion.h:65`）：

```cpp
void addInputs(unsigned origInputNo, ArrayRef<Type> types);   // 1:N
void remapInput(unsigned origInputNo, ArrayRef<Value> replacements); // 1:0 + 值
```

- `addInputs(orig, types)`：第 `orig` 个参数换成 `types.size()` 个新参数。
- `addInputs(types)`：追加与任何原参数无关的新参数。
- `remapInput(orig, replacements)`：丢掉原参数，用现成的值替代。
- 既不 `addInputs` 也不 `remapInput`：1:0 删除。如果还有 live use，驱动会「无中生有」建一个 source materialization（`DialectConversion.cpp:1665` 起），没有 callback 就报错。

真实 1:N 例子（`onen.mlir`，test dialect 把 `f32` 拆成两个 `f16`）：

```mlir
func.func @remap_input_1_to_N(%arg0: f32) -> f32 {
  "test.return"(%arg0) : (f32) -> ()
}
```

```text
$ mlir-opt onen.mlir --allow-unregistered-dialect --test-legalize-patterns
module {
  func.func @remap_input_1_to_N(%arg0: f16, %arg1: f16) -> (f16, f16) {
    "test.return"(%arg0, %arg1) : (f16, f16) -> ()
  }
}
```

函数签名被 `populateAnyFunctionOpInterfaceTypeConversionPattern` 改写成两个 `f16`，`test.return` 的 operand 也换成两个值。没有 cast，因为所有 use 都在新世界里。

1:0 的删除（`drop.mlir`）：

```text
$ mlir-opt drop.mlir --allow-unregistered-dialect --test-legalize-patterns
module {
  func.func private @remap_input_1_to_0()
  func.func @use_dropped() {
    "test.return"() : () -> ()
  }
}
```

`i16` 参数直接消失。如果它还有 live use，就必须有 source materialization，否则就是后文的 "no matching callback" 错误。

op result 的 1:N 用 `replaceOpWithMultiple`（`DialectConversion.h:964`），它是 `replaceOp` 的多值版本：

```cpp
rewriter.replaceOpWithMultiple(op, {{v0, v1}, {v2}});  // 两个 result，第一个换成两个值
```

而 `getRemappedValue` 明确不支持 1:N（`DialectConversion.cpp:2255`）：

```cpp
assert(remappedValues.front().size() == 1 && "1:N conversion not supported");
```

如果你在 pattern 里手写 `getRemappedValue` 又碰上 1:N，assertions 构建会直接停在这里。

### materialization：source、target，以及被删除的 argument

当前 API 只有两个注册点（`DialectConversion.h:200`、`:224`）：

```cpp
void addSourceMaterialization(FnT &&callback);
void addTargetMaterialization(FnT &&callback);
```

回调形状是 `Value(OpBuilder&, T, ValueRange, Location)`；target 版本还可以多接一个 `Type originalType`，而 1:N 时 `T` 可以是 `TypeRange`、返回值是 `SmallVector<Value>`。头文件给了一个很好用的例子（`:206` 附近）：

> 假设 pattern P1 把 `v1 : t1` 替换成 `v2 : t2`，pattern P2 需要 `t1` 的目标类型 `t3`。target materialization 会被调用为 `outputType=t3, inputs=v2, originalType=t1`。`t1` 无法从 `t3` 和 `v2` 推回来，所以需要 `originalType`。

这一点在实现 qtx 的 materialization 时很关键：`!qtx.qtensor<2x4xsi8, 0.5, 0>` 和 `tensor<2x4xi8>` 之间不是无损可逆的（scale/zero-point 丢了），回调必须靠 `originalType` 或外部约定还原语义。

#### `addArgumentMaterialization` 已经不存在

本树里 grep 不到任何声明：

```text
$ grep -rn "addArgumentMaterialization" mlir/include mlir/lib
（无输出）
```

`git log -S` 指向 commit `23e3cbb2e82b`，它同时删除了 `OneToNTypeConversion.h/.cpp`（1:N driver）。拿旧教程的代码直接编译，会得到：

```text
$ clang++ -std=c++17 -fsyntax-only -I$TREE/mlir/include -I$BUILD/tools/mlir/include \
    -I$TREE/llvm/include -I$BUILD/include argmat.cpp
argmat.cpp:8:13: error: no member named 'addArgumentMaterialization' in 'mlir::TypeConverter'; did you mean 'addTargetMaterialization'?
  converter.addArgumentMaterialization(
            ^~~~~~~~~~~~~~~~~~~~~~~~~~
（省略 header:224 的 note 行）
1 error generated.
```

官方的迁移建议（commit message）是：如果你已经在用常规 driver，只需删掉所有 `addArgumentMaterialization` 调用。block argument 的 1:N 现在由常规 driver 的 `SignatureConversion` + source/target materialization 处理。

### `unrealized_conversion_cast` 的生命周期

驱动不会直接调用你的 materialization。它先建一个**未解析的 materialization**（`buildUnresolvedMaterialization`，`:1708`）：

```cpp
// Create an unresolved materialization. We use a new OpBuilder to avoid
// tracking the materialization like we do for other operations.
OpBuilder builder(outputTypes.front().getContext());
builder.setInsertionPoint(ip.getBlock(), ip.getPoint());
UnrealizedConversionCastOp convertOp =
    UnrealizedConversionCastOp::create(builder, loc, outputTypes, inputs);
if (config.attachDebugMaterializationKind) {
  StringRef kindStr =
      kind == MaterializationKind::Source ? "source" : "target";
  convertOp->setDiscardableAttr("__kind__", builder.getStringAttr(kindStr));
}
if (isPureTypeConversion)
  convertOp->setDiscardableAttr(kPureTypeConversionMarker,
                                builder.getUnitAttr());

// Register the materialization.
unresolvedMaterializations[convertOp] =
    UnresolvedMaterializationInfo(converter, kind, originalType);
```

几个细节：

- 用独立 `OpBuilder` 创建，**不被 pattern 的 rewrite 追踪**（源码注释："We use a new OpBuilder to avoid tracking the materialization like we do for other operations"）。所以 `-debug-only=dialect-conversion` 的 `** Insert` 日志里看不到它。
- `__pure_type_conversion__` 标记区分「纯类型转接」和「replaceOp 的替换值」。`lookupOrDefault` 在 `skipPureTypeConversions=true` 时会跳过前者，避免把临时 cast 当成真正的替换值。
- `attachDebugMaterializationKind` 可以把 `source`/`target` 写进 `__kind__` 属性，调试时很有用。

转换成功收尾时（`applyConversion`，`:3504` 起）：

1. `reconcileUnrealizedCasts` 先把驱动插入的 cast 链折叠。
2. 剩下还 live 的 cast，按 `UnresolvedMaterializationInfo` 调用 `materializeSourceConversion` / `materializeTargetConversion`（`legalizeUnresolvedMaterialization`，`:3360`）。
3. callback 返回空 → 报错：

   ```text
   failed to legalize unresolved target materialization from (...) to (...) that remained live after conversion (no matching callback)
   ```

4. `buildMaterializations=false` 时跳过第 2 步，cast 原样留在 IR 里。

### `reconcile-unrealized-casts` 到底做什么

独立 pass 在 `mlir/lib/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.cpp:38`，核心是 `reconcileUnrealizedCastsImpl`（`DialectConversion.cpp:3130`）：

```cpp
// 从 castOp 出发，沿输入的 cast 链找（省略注释里的 cycle 检查）：
if (nextCast.getInputs().getTypes() == castOp.getResultTypes()) {
  // 找到 input 类型正好等于 output 类型的 cast，就用它的 inputs 替换
  castOp.replaceAllUsesWith(nextCast.getInputs());
  break;
}
```

然后标记所有「结果被非 cast op 使用」的 cast 为 live，只删除 dead 的。

所以它只能做两件事：**折叠类型互相抵消的 cast 链**、**删除没人用的 cast**。它不会把 `index` 真的变成 `i64`，也不会凭空造一个 buffer。live 且类型不闭合的 cast 会原样保留。

### ConversionValueMapping 如何避免无限 cast

如果每次 remap 都新建 cast，`index → i64 → index → i64 ...` 会无限增长。机制在 `ConversionValueMapping`（`:136`）：

- `replaceOp` 把「旧 result → 新 values」写进 `mapping`。
- `buildUnresolvedMaterialization` 把「输入 values → cast 结果」也写进同一个 `mapping`（`:1738`）。
- `lookupOrDefault`（`:1365`）从原始 value 出发，沿 mapping 链反复查，直到：
  - 找到类型等于 `desiredTypes` 的那一层 → 直接复用；
  - 链走到底 → 返回最深的值，由调用方决定要不要新建 materialization。

`reuse2.mlir` 的实测（Ch 20 也用过）证明复用确实发生：`%arg0 : index` 有两个 user，输出只有一个 `index → i64` 的 cast。

`mapping` 的 key/value 都是 `ValueVector`，因此 1:N 替换和 N:M materialization 可以放进同一张表；但 `replaceValueUses` 只支持 N:M 的 materialization，普通的 value replacement 仍是 1:N（`lookupOrDefault` 的注释："N:M mapping are not supported for value replacements"）。

## 实测

### 实验 1：index 边界上的 target / source cast

```mlir
// /tmp/mlir-de-w6/scf.mlir（同 Ch 20）
func.func @sum(%n: index) -> i32 { ... scf.for ... }
```

```text
$ mlir-opt scf.mlir --pass-pipeline='builtin.module(func.func(convert-scf-to-cf,convert-arith-to-llvm))'
module {
  func.func @sum(%arg0: index) -> i32 {
    %0 = builtin.unrealized_conversion_cast %arg0 : index to i64
    %1 = llvm.mlir.constant(0 : i32) : i32
    %2 = llvm.mlir.constant(0 : i64) : i64
    %3 = builtin.unrealized_conversion_cast %2 : i64 to index
    %4 = llvm.mlir.constant(1 : i64) : i64
    cf.br ^bb1(%3, %1 : index, i32)
  ^bb1(%5: index, %6: i32):  // 2 preds: ^bb0, ^bb2
    %7 = builtin.unrealized_conversion_cast %5 : index to i64
    %8 = llvm.icmp "slt" %7, %0 : i64
    cf.cond_br %8, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %9 = llvm.trunc %7 : i64 to i32
    %10 = llvm.add %6, %9 : i32
    %11 = llvm.add %7, %4 overflow<nsw> : i64
    %12 = builtin.unrealized_conversion_cast %11 : i64 to index
    cf.br ^bb1(%12, %10 : index, i32)
  ^bb3:  // pred: ^bb1
    return %6 : i32
  }
}
```

读法：`%0`/`%7` 是 target（`index → i64`，给 llvm op 用）；`%3`/`%12` 是 source（`i64 → index`，给 `cf.br` 的 block argument 用）。它们之所以还在，是因为 `func.func` 的签名和 `cf` 的 block argument 都没被转换——`convert-arith-to-llvm` 不负责这些边界。

### 实验 2：`index-bitwidth=32` 改变 cast 的内容

```text
$ mlir-opt scf.mlir --pass-pipeline='builtin.module(func.func(convert-scf-to-cf,convert-arith-to-llvm{index-bitwidth=32}))'
module {
  func.func @sum(%arg0: index) -> i32 {
    %0 = builtin.unrealized_conversion_cast %arg0 : index to i32
    %1 = llvm.mlir.constant(0 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = builtin.unrealized_conversion_cast %2 : i32 to index
    %4 = llvm.mlir.constant(1 : i32) : i32
    cf.br ^bb1(%3, %1 : index, i32)
  ^bb1(%5: index, %6: i32):  // 2 preds: ^bb0, ^bb2
    %7 = builtin.unrealized_conversion_cast %5 : index to i32
    %8 = llvm.icmp "slt" %7, %0 : i32
```

`index` 被映射到 `i32` 而不是 `i64`，cast 两端随之改变。注意 `index-bitwidth` 只影响这个 pass 的 TypeConverter；`func.func`/`cf` 的 block argument 仍是 `index`，所以 cast 不会消失。要让整个 pipeline 一致，后续 `convert-func-to-llvm`、`convert-cf-to-llvm` 也必须用同一个 bitwidth，或依赖 `DataLayout` 推导（默认 `index-bitwidth=0`）。

### 实验 3：`reconcile` 删不掉 live 的 unmatched cast

先只加 reconcile：

```text
$ mlir-opt scf.mlir --pass-pipeline='builtin.module(func.func(convert-scf-to-cf,convert-arith-to-llvm),reconcile-unrealized-casts)'
（输出与实验 1 逐字相同：%0 / %3 / %7 / %12 四个 cast 一个没少）
```

cast 一个都没少。因为它们 live、且没有 `i64 → index → i64` 这种闭合链，`reconcile` 没有东西可折。

再把边界真正转掉：

```text
$ mlir-opt scf.mlir --pass-pipeline='builtin.module(convert-scf-to-cf,convert-arith-to-llvm,convert-func-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)'
module {
  llvm.func @sum(%arg0: i64) -> i32 {
    %0 = llvm.mlir.constant(0 : i32) : i32
    %1 = llvm.mlir.constant(0 : i64) : i64
    %2 = llvm.mlir.constant(1 : i64) : i64
    llvm.br ^bb1(%1, %0 : i64, i32)
  ^bb1(%3: i64, %4: i32):  // 2 preds: ^bb0, ^bb2
    %5 = llvm.icmp "slt" %3, %arg0 : i64
    llvm.cond_br %5, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %6 = llvm.trunc %3 : i64 to i32
    %7 = llvm.add %4, %6 : i32
    %8 = llvm.add %3, %2 overflow<nsw> : i64
    llvm.br ^bb1(%8, %7 : i64, i32)
```

cast 全消失了。不是 reconcile 变聪明了，而是 `convert-func-to-llvm` 把 block argument 改成了 `i64`，原本「不闭合」的边界现在闭合了。**结论：reconcile 是收尾器，不是类型转换器。**

### 实验 4：1:N + source materialization

```mlir
// /tmp/mlir-de-w6/onen2.mlir
func.func @remap_input_1_to_N_remaining_use(%arg0: f32) {
  "work"(%arg0) : (f32) -> ()
}
```

```text
$ mlir-opt onen2.mlir --allow-unregistered-dialect --test-legalize-patterns
module {
  func.func @remap_input_1_to_N_remaining_use(%arg0: f16, %arg1: f16) {
    %0 = "test.cast"(%arg0, %arg1) : (f16, f16) -> f32
    "work"(%0) : (f32) -> ()
  }
}
```

（stderr 还有一串 `notify*` 调试行，这里只保留 stdout。）

`work` 不在 target 里（Unknown），签名却已被转成两个 `f16`；为了让 `work` 还能用 `f32`，驱动插了一个 **source materialization**，并被 `TestTypeConverter::materializeCast` 解析成 `test.cast`。调试日志会显示 `notifyOperationReplaced: builtin.unrealized_conversion_cast`——即「未解析 cast 最后被 callback 替换」。

把 materialization 关掉，就能看到它原本的样子：

```text
$ mlir-opt onen2.mlir --allow-unregistered-dialect --test-legalize-patterns='build-materializations=0'
module {
  func.func @remap_input_1_to_N_remaining_use(%arg0: f16, %arg1: f16) {
    %0 = builtin.unrealized_conversion_cast %arg0, %arg1 : f16, f16 to f32
    "work"(%0) : (f32) -> ()
  }
}
```

这就是 `buildMaterializations=false` 的行为：驱动只保证 IR 类型正确，不保证 cast 能被后端理解。

### 实验 5：缺 materialization 的真实错误

```mlir
// /tmp/mlir-de-w6/matfail.mlir
func.func @test_invalid_arg_materialization(%arg0: i16) {
  "foo.return"(%arg0) : (i16) -> ()
}
```

```text
$ mlir-opt matfail.mlir --test-legalize-type-conversion --allow-unregistered-dialect
matfail.mlir:1:45: error: failed to legalize unresolved source materialization from () to ('i16') that remained live after conversion (no matching callback)
matfail.mlir:1:45: note: see current operation: %0 = "builtin.unrealized_conversion_cast"() : () -> i16
matfail.mlir:2:3: note: see existing live user here: "foo.return"(%0) : (i16) -> ()
```

`i16` 被 1:0 删除，但 `foo.return` 还要它，于是驱动造了一个「无输入 → i16」的 source cast，收尾时找不到 callback，报错。注意诊断给了 **live user 的位置**——这是定位「谁还在用旧类型」的最快线索。

### 实验 6：qtx 的 1:1 类型转换，以及缺 materialization 的失败

成功的边界转换（`qtx_boundary.mlir`）：

```text
$ /tmp/qtx-build/bin/qtx-opt qtx_boundary.mlir --convert-qtx-to-linalg
#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @g(%arg0: tensor<2x4xi8>) -> tensor<2x4xi8> {
    %0 = tensor.empty() : tensor<2x4xf32>
    %1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg0 : tensor<2x4xi8>) outs(%0 : tensor<2x4xf32>) {
```

`!qtx.qtensor<2x4xsi8, ...>` 被 1:1 换成 `tensor<2x4xi8>`（signless），函数签名和 `func.return` 都跟着变，没有 cast。

同一个 converter 放进 `scf.for` 就失败（`qtx_loop.mlir`）：

```text
$ /tmp/qtx-build/bin/qtx-opt qtx_loop.mlir --convert-qtx-to-linalg
qtx_loop.mlir:5:10: error: failed to legalize unresolved target materialization from ('!qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>') to ('tensor<2x4xi8>') that remained live after conversion (no matching callback)
qtx_loop.mlir:5:10: note: see current operation: %5 = "builtin.unrealized_conversion_cast"(%arg3) : (!qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>) -> tensor<2x4xi8>
```

根因是 `QtxToLinalgTypeConverter` 只注册了 conversion（`QtxToLinalg.cpp:50`），没有 `addTargetMaterialization`；而 `scf.for` 不在 target 里、也没有 SCF structural conversion pattern，iter_arg 的 `!qtx.qtensor` 类型没被改写。pattern 需要 `tensor<2x4xi8>` operand，驱动只能造一个 target cast，收尾时无人解析。

可行的修法（二选一，本章未实测，因为要改 qtx 并重建）：

1. 给 converter 加 `addTargetMaterialization` / `addSourceMaterialization`，用 `bufferization.unrealized_conversion_cast` 或自定义 cast op 表达 qtensor ↔ tensor。
2. 在 pass 里加 `mlir::scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns, target)`（声明在 `mlir/include/mlir/Dialect/SCF/Transforms/Patterns.h:52`），让 `scf.for` 的 iter_arg/result 跟着类型转换走。生产实现通常两个都做。

## 踩雷集锦

1. **抄旧教程用 `addArgumentMaterialization`**。24.0.0git 已删除（commit `23e3cbb2e82b`），编译错误是 `no member named 'addArgumentMaterialization'`。迁移方法是删掉这些调用，用 `SignatureConversion` + source/target materialization。

2. **以为 `reconcile-unrealized-casts` 会修类型边界**。实验 3 里 cast 一个没少；它只折叠闭合链、删除 dead cast。真正让 cast 消失的是 `convert-func-to-llvm` 改写了 block argument。

3. **只写 conversion，不写 materialization**。实验 5/6 的 "no matching callback" 都是这一类。判断方法：看诊断里的方向（source/target）和类型对，问「这个方向的 callback 注册了吗」。

4. **`nullopt` 和 `failure()` 混用**。`nullopt` 让下一条规则继续试；`failure()` 直接终止。把「类型不匹配」写成 `failure()`，会把后面本来能接住的规则全部挡掉。

5. **1:N 类型上用 `convertType(Type)` 做合法性判断**。单类型版本对 1:N 返回 `nullptr`，`isLegal` 永远 false。1:N 场景要用 `convertType(t, results)` 并自己比较 vector。

6. **在 pattern 里用 `getRemappedValue` 处理 1:N**。断言 `1:N conversion not supported`（`:2260`）会直接终止。要么用 `getRemappedValues` 并检查每个 vector 大小，要么改用 `ArrayRef<ValueRange>` 形式的 pattern。

7. **materialization 返回的值类型不对**。assertions 构建在收尾时断言 `materialization callback produced value of incorrect type`（`:3388`）；release 构建没有这个断言，错误会推迟到 verifier 或后端，表现为「莫名多了一个 cast」。

## 「materialization 写错会怎样」故障表

| 你写的 | 现象 | 真实输出 / 依据 | 根因 | 修法 |
|---|---|---|---|---|
| 只有 conversion，没有 source callback | 收尾报错，指向 live user | `failed to legalize unresolved source materialization from () to ('i16') ... (no matching callback)`（实验 5 实测） | 旧 user 还要源类型 | `addSourceMaterialization` |
| 只有 conversion，没有 target callback | 收尾报错，方向是 target | `failed to legalize unresolved target materialization from ('!qtx.qtensor<...>') to ('tensor<2x4xi8>') ... (no matching callback)` | pattern 需要目标类型 operand，边界未转换 | `addTargetMaterialization`，或转换边界（SCF/func pattern） |
| callback 永远返回 `nullptr` | 等同于「没注册」 | 同上 | 实现里条件写错/早退 | 打印 `resultType/inputs` 调试 |
| 返回类型与 `outputTypes` 不一致 | assertions 构建直接 assert | `materialization callback produced value of incorrect type`（`:3388`） | 只造了一个值/类型没转 signless | 用 `TypeRange` 版本，严格按 `outputTypes` |
| `buildMaterializations=false` | pass 成功，IR 里残留 `unrealized_conversion_cast` | 实验 4 的输出 | 驱动跳过解析步骤 | 别在最终 pipeline 用；或后面接 reconcile（仍可能删不掉） |
| `index-bitwidth` 与后续 pass 不一致 | cast 活到 LLVM translation，报类型不匹配 | 实验 2：32 位 cast 配 64 位 block arg | 各 pass 的 TypeConverter 独立配置 | 全 pipeline 统一 bitwidth 或依赖 DataLayout |

## 对比与取舍

| 选择 | 什么时候用 | 代价 / 风险 |
|---|---|---|
| 1:N conversion | 目标类型天然是多个值（复数拆实虚、宽整数拆 limb） | block signature、call、return 都要配套；`convertType(Type)` 不可用 |
| source materialization | 旧 user 还要源类型（未转换的 op、函数返回） | 可能造出后端不认识的 cast |
| target materialization | pattern 需要目标类型 operand | 同上，方向相反 |
| 不注册 materialization，靠 reconcile | 只做分析、或 cast 链保证闭合 | 实验 3 证明：live unmatched cast 不会消失 |
| `index-bitwidth=32` | 目标是 32 位 ABI / wasm | 与 64 位 pass 混用会留下无法折叠的 cast |
| SignatureConversion | block argument 1:N/1:0 | 要处理 entry block、terminator、call 三处 |

## 动手练习

1. **方向标注**：对实验 1 的输出，把每个 `unrealized_conversion_cast` 标成 source/target，并写出「谁需要它」。然后加 `--test-legalize-patterns='build-materializations=0 attach-debug-materialization-kind=1'` 跑 `onen2.mlir`，确认 cast 上出现 `{__kind__ = "source"}`。
2. **让 cast 消失**：在实验 1 的 pipeline 里逐步加入 `convert-func-to-llvm`、`convert-cf-to-llvm`，每加一个跑一次，记录 cast 数量的变化，解释每一步闭合了哪条边界。
3. **1:N 负控**：把 `onen.mlir` 的 `test.return` 换成 `func.return`（不在 target 里），观察 source materialization 从 `test.cast` 变成什么；再用 `build-materializations=0` 看未解析形态。
4. **qtx 修复设计**：为 `qtx_loop.mlir` 写一份修复方案，要求同时覆盖 `scf.for` 的 iter_arg、`scf.yield` 和函数返回；说明每种情况需要 source 还是 target materialization。
5. **bitwidth 一致性**：用 `index-bitwidth=32` 跑 `convert-arith-to-llvm`，再用默认 64 位跑 `convert-func-to-llvm`，观察最终 IR 是否能通过 verifier；解释为什么。

## 本章重点整理

- `addConversion` **倒序匹配**：最后注册的先试；qtx 的 identity 必须先注册，qtensor 规则才能生效。
- 返回值三态：`nullopt` 继续试、`failure` 终止、空 vector 表示 1:0。
- 只有 context-unaware 转换被缓存；一旦注册 `Value` 规则，它之后的规则都不缓存。materialization 只有 source/target 两种，`addArgumentMaterialization` 在 24.0.0git 已删除。
- 驱动先造 `unrealized_conversion_cast`，收尾时才用 callback 解析；解析不了就报 "no matching callback"。
- `reconcile-unrealized-casts` 只折叠闭合链、删除 dead cast，不修类型边界。

## 自我检核

- [ ] 我能解释为什么 qtx 的 identity conversion 必须注册在 qtensor conversion 之前。
- [ ] 我能说出 `nullopt` 和 `failure()` 在 `addConversion` 里的不同后果。
- [ ] 我能判断一个 cast 是 source 还是 target，并说出它服务的是哪一侧的 op。
- [ ] 我能解释 `reconcile` 为什么删不掉实验 1 里的 cast，以及什么改动能让它们消失。
- [ ] 我看到 "failed to legalize unresolved target materialization" 时，能按「方向 → 类型对 → 边界是否转换」三步定位。

## 延伸阅读

- **`mlir/docs/DialectConversion.md` 的 "Type Conversion" 一节（本树，`:374-595`）**：source/target materialization 的官方定义与例子；先读它再看源码。
- **`mlir/include/mlir/Transforms/DialectConversion.h:41-380`**：`TypeConverter`、`SignatureConversion`、materialization 的完整注释；`addTargetMaterialization` 的 `originalType` 例子在 208 行附近。
- **`mlir/lib/Transforms/Utils/DialectConversion.cpp:3570-3715`**：`convertTypeImpl` 的倒序匹配与缓存；`:1365-1460` 是 `lookupOrDefault` 的链式查找。
- **commit `23e3cbb2e82b`（本树 `git show` 可读）**：删除 1:N driver 与 `addArgumentMaterialization` 的完整 diff 和迁移说明；读 commit message 比读二手博客可靠。
- **`mlir_dialect_engineering/qtx/lib/Conversion/QtxToLinalg.cpp:44-60`**：本课案例的 TypeConverter；对照本章的倒序规则和缺失 materialization 的失败，能直接看到「教科书式最小实现」的边界在哪。

→ 下一章：[Ch 22 — Bufferization：one-shot 与自定义接口](./22-bufferization.md)
