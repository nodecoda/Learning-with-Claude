# Ch 20 — DialectConversion 源码与 legality

> **目标**：把「conversion 就是把 op 换成另一组 op」的直觉，升级成能预测 partial/full 行为、能读懂驱动日志、能设计 legality 的硬知识。读完你要能回答：为什么 `convert-arith-to-llvm` 退出码是 0、IR 里却还留着 `arith.constant`；为什么 dynamic legality 回调返回 `nullopt` 既不是 legal 也不是 illegal；为什么递归 legality 能让显式 illegal 的 op 活下来；pattern 按什么顺序尝试；`replaceOp` 之后旧 use 为什么还能被 pattern 看到。
>
> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`/home/ubuntu/llvm/builds/pr-ctpop/bin/mlir-opt`，LLVM/MLIR `24.0.0git`，assertions ON。qtx 实验用 `/tmp/qtx-build/bin/qtx-opt`（同版本，`--show-dialects` 含 `qtx`）。实验目录 `/tmp/mlir-de-w6/`。所有「实测」都来自这套树与二进制。

## 为什么需要这个

greedy pattern rewrite 只回答局部问题：「这个 op 能不能改写成更好的形式」。它不回答全局问题：

- **整个程序最后允许剩哪些 op？** greedy 没有「目标方言」的概念。
- **改写后类型变了，原来的 user 怎么办？** greedy 的 `replaceOp` 要求类型兼容；conversion 允许不兼容并负责补 cast。
- **pattern 改到一半发现走不通，能不能退回去？** greedy 只能留下半成品；conversion 默认支持回滚。
- **哪些 op 必须消失、哪些可以留着？** 这是 legality，pattern 表达不了。

`qtx → linalg` 就是典型场景：`qtx` 必须整体消失（`addIllegalDialect<QtxDialect>()`），`linalg`/`arith`/`tensor` 必须保留，`func.func` 的签名要随类型转换动态判断。这三件事分别对应 `ConversionTarget` 的 Illegal、Legal、Dynamic，缺一个就会得到「pass 成功但 IR 没降干净」或者「明明能降却报 illegal」。

## 先建立直觉

一次 conversion 由三样东西定义：`ConversionTarget`（每个 op 或 dialect 的合法性）、`RewritePatternSet`（把 illegal op 改写成可能暂时还不合法的其他 op）、可选的 `TypeConverter`（类型怎么变、边界怎么补 cast）。

驱动不是逐个 illegal op 找 pattern 这么简单。它先建一张**合法化图**：`A → B → C(legal)` 意味着 `A` 可经两个 pattern 间接合法化；再按代价模型决定先试哪个。`OperationConverter::applyConversion`（`mlir/lib/Transforms/Utils/DialectConversion.cpp:3483`）做四件事：

1. preorder 收集要处理的 op（遇到递归合法的子树就 `skip`）。
2. 对每个 op 调 `OperationLegalizer::legalize`：先看 target 判定，再试 fold，再按顺序试 pattern。
3. 任一 op 失败时，按 mode 决定报错还是放过。
4. 成功后统一 apply rewrites，并 reconcile 驱动自己插入的 `unrealized_conversion_cast`。

### legality 的四态

头文件写得很清楚（`mlir/include/mlir/Transforms/DialectConversion.h:1266`）：

> Legality is actually a 4-state: Legal(recursive=true), Legal(recursive=false), Illegal or Unknown, where Unknown is treated either as Legal or Illegal depending on context.

| 状态 | 怎么产生 | partial conversion | full conversion |
|---|---|---|---|
| Legal | `addLegalOp`/`addLegalDialect`，或 Dynamic 回调返回 `true` | 跳过 | 跳过 |
| Illegal | `addIllegalOp`/`addIllegalDialect` | **立刻失败**，报 "explicitly marked illegal" | 失败 |
| Unknown | 没有 op 级、也没有 dialect 级注册 | 试 pattern；失败就**静默留下** | 失败（"failed to legalize operation"） |
| Dynamic 但回调返回 `nullopt` | 回调「这条规则不适用」 | 按 Unknown 处理 | 按 Unknown 处理 |

最后一行最容易被忽略：`Dynamic` 不是「动态 legal」的承诺，只是「合法与否要问回调」。回调返回 `nullopt` 时，`isLegal` 返回 `nullopt`，`isIllegal` 返回 `false`（`:3999`、`:4034`），于是落在「不合法、但也没被判死刑」的缝里。

## 底层机制

### 调用链

```cpp
applyPartialConversion(ops, target, patterns, config)   // DialectConversion.cpp:4243
  -> applyConversion(..., OpConversionMode::Partial)     // :4219
    -> OperationConverter::applyConversion               // :3483
      -> legalizeOperations                              // :3421
        -> convert(op)                                   // :3316
          -> OperationLegalizer::legalize(op)            // :2546
```

`legalizeOperations` 先收集、再逐个转换（`:3421` 附近）：

```cpp
op->walk<WalkOrder::PreOrder, ForwardDominanceIterator<>>([&](Operation *op) {
  toConvert.push_back(op);
  auto legalityInfo = target.isLegal(op);
  if (legalityInfo && legalityInfo->isRecursivelyLegal)
    return WalkResult::skip();
  return WalkResult::advance();
});
```

所以 pattern 里创建的新 op 不会自动进入待办列表；它们由 `legalizePatternResult`（`:2869`）递归处理。

### legality 的查找顺序

`ConversionTarget::getOpInfo`（`:4105`）的优先级是硬编码的：

```cpp
// 1. 这个 op 自己的注册
const auto *it = legalOperations.find(op);
if (it != legalOperations.end())
  return it->second;
// 2. 所属 dialect 的注册
auto dialectIt = legalDialects.find(op.getDialectNamespace());
if (dialectIt != legalDialects.end())
  return LegalizationInfo{dialectIt->second, false, callback};
// 3. markUnknownOpDynamicallyLegal 的兜底
if (unknownLegalityFn)
  return LegalizationInfo{LegalizationAction::Dynamic, false, unknownLegalityFn};
// 4. 都没有：Unknown
return std::nullopt;
```

**注册先后不影响优先级**，只影响同一 op 上重复注册时哪个回调生效。`addLegalDialect` 是整条 dialect 的默认值，任何 op 级注册都会覆盖它。最危险的用法是 `addLegalDialect<arith>()`：所有没单独列出的 arith op 都变 legal，即使你原本打算降它们。

### 动态 legality：`true` / `false` / `nullopt`

`isLegal` 对 Dynamic 的处理（`:4008`）：

```cpp
if (info->action == LegalizationAction::Dynamic) {
  std::optional<bool> result = info->legalityFn(op);
  if (result)
    return *result;
}
return info->action == LegalizationAction::Legal;
```

三个返回值行为不同：`true` 跳过；`false` 不 legal（partial 且 pattern 救不了就静默留下）；`nullopt` 同上，但语义是「这条规则不适用，留给后续规则」。`setLegalityCallback` 把后注册的回调串在前面、旧的作为 fallback（`:4050` 的 `composeLegalityCallbacks`），所以 `nullopt` 的真正用途是让旧回调继续判断。

另有一个 API 约束：必须先把 action 设成 Dynamic，再 `setLegalityCallback`，否则 assertions 会炸（`:4070`）：

```cpp
assert(infoIt != legalOperations.end() &&
       infoIt->second.action == LegalizationAction::Dynamic &&
       "expected operation to already be marked as dynamically legal");
```

### 递归 legality

```cpp
if (auto legalityInfo = target.isLegal(op)) {
  if (legalityInfo->isRecursivelyLegal) {
    op->walk([&](Operation *nested) {
      if (op != nested)
        rewriter.getImpl().ignoredOps.insert(nested);
    });
  }
  return success();
}
```

（`:2586` 起。）递归合法的 op 一旦被判 legal，内部所有 op 都进 `ignoredOps`，连 `isOpIgnored` 都直接跳过。所以**递归 legality 可以藏住显式 illegal 的 op**。`markOpRecursivelyLegal` 还要求 op 已经注册且不是 Illegal（`:4080` 的断言），它的合理用途是「region 是外部世界，转换不该进去」。

### pattern 的应用顺序

不是按注册顺序，也不是简单按 benefit。`OperationLegalizer` 构造时先 `buildLegalizationGraph`（`:2934`）剔除「生成物永远不可能 legal」的 pattern，再由 `computeLegalizationGraphBenefit`（`:3005`）算每个 op 的**合法化深度**（还要几步到 legal）。排序规则在 `applyCostModelToPatterns`（`:3070`）：

```cpp
// Sort the patterns by those likely to be the most beneficial.
llvm::stable_sort(patternsByDepth,
                  [](const std::pair<const Pattern *, unsigned> &lhs,
                     const std::pair<const Pattern *, unsigned> &rhs) {
                    // First sort by the smaller pattern legalization depth.
                    if (lhs.second != rhs.second)
                      return lhs.second < rhs.second;

                    // Then sort by the larger pattern benefit.
                    auto lhsBenefit = lhs.first->getBenefit();
                    auto rhsBenefit = rhs.first->getBenefit();
                    return lhsBenefit > rhsBenefit;
                  });
```

然后用 `applicator.applyCostModel` 把「列表位置」翻译成 benefit（越靠前越大，`:3027`）。实际顺序是：**先浅后深，同深度先高 benefit**。

`-debug-only=dialect-conversion` 能直接看到递归过程（`benefit.mlir`，节选）：

```text
[dialect-conversion:1] Legalizing operation : 'test.illegal_op_c' {
[dialect-conversion:1]   * Fold {
[dialect-conversion:1]   } -> FAILURE : unable to fold
[dialect-conversion:1]   * Pattern : 'test.illegal_op_c -> (test.illegal_op_e)' {
[dialect-conversion:1]     ** Insert  : 'test.illegal_op_e'
[dialect-conversion:1]     ** Replace : 'test.illegal_op_c'
[dialect-conversion:1]     Legalizing operation : 'test.illegal_op_e' {
[dialect-conversion:1]       * Pattern : 'test.illegal_op_e -> (test.legal_op_a)' {
[dialect-conversion:1]         ** Insert  : 'test.legal_op_a'
[dialect-conversion:1]         ** Replace : 'test.illegal_op_e'
[dialect-conversion:1]         Legalizing operation : 'test.legal_op_a' {
[dialect-conversion:1]         } -> SUCCESS : operation marked legal by the target
```

两个细节：fold 在 pattern 之前（默认 `foldingMode = BeforePatterns`）；pattern 产出的新 op 会被**立刻递归合法化**，不是等下一轮。同一个 pattern 不会在同一条递归栈里应用两次（`:2847`），除非它声明了 bounded recursion——这防止 `A → A` 死循环。

### ConversionPatternRewriter 如何维护映射

`ConversionValueMapping`（`:136`）的 key 和 value 都是向量：

```cpp
DenseMap<ValueVector, ValueVector, ValueVectorMapInfo> mapping;
DenseSet<Value> mappedTo;
```

两种条目共用一个表：`replaceOp` 写入「旧 result → 新 values」（1:1 或 1:N）；`buildUnresolvedMaterialization` 写入「输入 values → cast 结果」（N:M，`:1738`）。`lookup` 只查一层（`:223`），链式查找在 `lookupOrDefault`（`:1365`）：从原始 value 出发反复 `composedLookup`，直到找到类型匹配 `desiredTypes` 的那一层；找不到就返回最深的值。这就是为什么 pattern 的 `operands` 可能不是某个 `replaceOp` 直接给的值，而是中间 cast 的结果——`ConversionPattern::matchAndRewrite` 调你的代码前先做了 `remapValues`。

看真实输出：

```mlir
// /tmp/mlir-de-w6/reuse2.mlir
func.func @two_uses(%n: index) -> i32 {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %a = arith.addi %n, %c1 : index
  %b = arith.addi %n, %c2 : index
  %s = arith.addi %a, %b : index
  %r = arith.index_cast %s : index to i32
  return %r : i32
}
```

```text
$ mlir-opt reuse2.mlir --convert-arith-to-llvm
module {
  func.func @two_uses(%arg0: index) -> i32 {
    %0 = builtin.unrealized_conversion_cast %arg0 : index to i64
    %1 = llvm.mlir.constant(1 : i64) : i64
    %2 = llvm.mlir.constant(2 : i64) : i64
    %3 = llvm.add %0, %1 : i64
    %4 = llvm.add %0, %2 : i64
    %5 = llvm.add %3, %4 : i64
    %6 = llvm.trunc %5 : i64 to i32
    return %6 : i32
  }
}
```

`%arg0` 有两个 user，但只有一个 `index → i64` 的 cast：第二个 user 在 remap 时查到了同一个 materialization，复用它而不是再造一个。Ch 21 展开这个复用机制。

### `replaceOp` 与 `replaceOpWithNewOp`

`replaceOp` 的两个重载在 `DialectConversion.h:953`；「用新 op 的所有 results」就是第二个（`:2165`）：

```cpp
void ConversionPatternRewriter::replaceOp(Operation *op, Operation *newOp) {
  assert(op && newOp && "expected non-null op");
  replaceOp(op, newOp->getResults());
}
```

`replaceOpWithNewOp` 是 `PatternRewriter` 的模板（`mlir/include/mlir/IR/PatternMatch.h:529`）：先 `OpTy::create`，再 `replaceOp`，最后返回新 op。关键语义：

- **result 数量必须匹配**（`assert(op->getNumResults() == newValues.size())`），类型可以不同。
- `newValues` 的元素可以是 null，表示该 result 被丢弃（`eraseOp` 就是传全 null）。
- 写入映射后，旧 op 的所有 result 标记为 replaced；只有 `allowPatternRollback=false` 时才立刻 `notifyingRewriter.replaceOp`（`:1940` 的 `if (!config.allowPatternRollback)` 分支），默认的 rollback 模式把替换记下来延迟应用，所以 pattern 读 IR 还能看到旧 use，但 `operands` 参数已是映射后的值。
- 类型不一致不会立刻报错；收尾时由 source materialization 或 reconcile 处理，处理不了才报错。

### partial 与 full 的失败语义

决定行为的是 `OperationConverter::convert`（`:3316`）：

```cpp
if (failed(opLegalizer.legalize(op))) {
  if (mode == OpConversionMode::Full) {
    if (!isRecursiveLegalization)
      emitFailedToLegalizeDiag(/*wasExplicitlyIllegal=*/false);
    return failure();
  }
  if (mode == OpConversionMode::Partial) {
    if (opLegalizer.isIllegal(op)) {
      if (!isRecursiveLegalization)
        emitFailedToLegalizeDiag(/*wasExplicitlyIllegal=*/true);
      return failure();
    }
    if (config.unlegalizedOps && !isRecursiveLegalization)
      config.unlegalizedOps->insert(op);
  }
} else if (mode == OpConversionMode::Analysis) {
  if (config.legalizableOps && !isRecursiveLegalization)
    config.legalizableOps->insert(op);
}
return success();
```

- **Full**：任何 op legalize 失败都失败，不管是否显式 illegal。
- **Partial**：只有 `isIllegal(op)` 为真（显式 Illegal，或 Dynamic 返回 `false`）才失败；Unknown 失败只记进 `unlegalizedOps`（如果提供了这个集合），然后继续。
- **Analysis**：不写 IR，只把「本来能 legalize 的 op」记进 `legalizableOps`。

## 实测

### 实验 1：看 `arith → LLVM` 的中间形态

```mlir
// /tmp/mlir-de-w6/scf.mlir
func.func @sum(%n: index) -> i32 {
  %c0 = arith.constant 0 : i32
  %c0_i = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %r = scf.for %i = %c0_i to %n step %c1 iter_args(%acc = %c0) -> (i32) {
    %v = arith.index_cast %i : index to i32
    %s = arith.addi %acc, %v : i32
    scf.yield %s : i32
  }
  return %r : i32
}
```

```text
$ mlir-opt scf.mlir --pass-pipeline='builtin.module(func.func(convert-scf-to-cf,convert-arith-to-llvm))' --mlir-print-ir-after-all
```

`convert-scf-to-cf` 之后（节选）：

```text
// -----// IR Dump After SCFToControlFlowPass: convert-scf-to-cf{allow-pattern-rollback=true} //----- //
^bb1(%0: index, %1: i32):  // 2 preds: ^bb0, ^bb2
  %2 = arith.cmpi slt, %0, %arg0 : index
  cf.cond_br %2, ^bb2, ^bb3
^bb2:  // pred: ^bb1
  %3 = arith.index_cast %0 : index to i32
  %4 = arith.addi %1, %3 : i32
  %5 = arith.addi %0, %c1 overflow<nsw> : index
  cf.br ^bb1(%5, %4 : index, i32)
^bb3:  // pred: ^bb1
  return %1 : i32
```
（`%c1` 是 entry block 里的 `arith.constant 1 : index`；这里只截取循环头，entry block 略。）

`convert-arith-to-llvm` 之后（节选）：

```text
// -----// IR Dump After ArithToLLVMConversionPass: convert-arith-to-llvm{index-bitwidth=0} //----- //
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
```

`arith` op 全变成 `llvm` op；`func.func`、`cf.br` 仍是 Unknown，partial 不动它们。`index` 的边界没转换，所以 cast 留着——这是 Ch 21 的起点。

### 实验 2：partial 成功，但 arith op 留在 IR 里

```mlir
// /tmp/mlir-de-w6/leftover.mlir
func.func @left(%a: i32) -> i32 {
  %c = arith.constant dense<[1, 2]> : tensor<2xi32>
  %s = arith.addi %a, %a : i32
  return %s : i32
}
```

```text
$ mlir-opt leftover.mlir --convert-arith-to-llvm ; echo exit=$?
module {
  func.func @left(%arg0: i32) -> i32 {
    %cst = arith.constant dense<[1, 2]> : tensor<2xi32>
    %0 = llvm.add %arg0, %arg0 : i32
    return %0 : i32
  }
}
exit=0
```

tensor 版 `arith.constant` 没有 LLVM 对应 pattern，pattern 返回 failure。但 `LLVMConversionTarget` 只把 LLVM dialect 标成 legal（`mlir/lib/Conversion/LLVMCommon/ConversionTarget.cpp:15`），没把 arith 标成 illegal。于是这个 op 是 Unknown，partial 按设计放过，pass 返回成功。**这就是 `convert-arith-to-llvm` 可以「什么都没全降」却退出 0 的原因。**

### 实验 3：同一份 IR，partial 成功、full 失败

```mlir
// /tmp/mlir-de-w6/keep.mlir
func.func @keep_return(%a: i32) -> i32 {
  return %a : i32
}
```

```text
$ mlir-opt keep.mlir --test-legalize-patterns='test-legalize-mode=partial'
keep.mlir:2:3: remark: op 'func.return' is not legalizable
module {
  func.func @keep_return(%arg0: i32) -> i32 {
    return %arg0 : i32
  }
}
```

```text
$ mlir-opt keep.mlir --test-legalize-patterns='test-legalize-mode=full' 2>&1 >/dev/null
keep.mlir:2:3: error: failed to legalize operation 'func.return': "func.return"(%arg0) : (i32) -> ()
keep.mlir:0:0: remark: applyFullConversion failed
```

（上面两段为可读性略去了 caret 定位行和 `note: see current operation` 行；另外这个 test pass 报错后进程退出码仍是 0，别用 `$?` 判断成败。下同。）full 的报错**没有** "explicitly marked illegal"，因为 `func.return` 只是 Unknown。给同一个 op 加 `test.dynamically_legal` 属性后（test 驱动在 full 模式下用 `markUnknownOpDynamicallyLegal` 检查它），full 就能过：

```text
$ mlir-opt fullok.mlir --test-legalize-patterns='test-legalize-mode=full'
module {
  func.func @keep_return(%arg0: i32) -> i32 {
    return {test.dynamically_legal} %arg0 : i32
  }
}
```

### 实验 4：显式 illegal，连 partial 也失败

```text
$ mlir-opt illegal.mlir --test-legalize-patterns='test-legalize-mode=partial'
illegal.mlir:2:8: error: failed to legalize operation 'test.illegal_op_f' that was explicitly marked illegal: %0 = "test.illegal_op_f"() : () -> i32
illegal.mlir:0:0: remark: applyPartialConversion failed
```

这句话是区分「Unknown 被放过」和「Illegal 必须死」的最直接证据。

### 实验 5：递归 legality 会藏住 illegal op

```text
$ mlir-opt recursive.mlir --test-legalize-patterns='test-legalize-mode=partial'
（stdout；stderr 另有一条 func.return 的 "not legalizable" remark）
module {
  func.func @recursive() {
    builtin.module attributes {test.recursively_legal} {
      %0 = "test.illegal_op_f"() : () -> i32
    }
    return
  }
}
```

`test.illegal_op_f` 是显式 illegal，但它在一个递归合法的 `builtin.module` 里，所以连 partial 都不为它报错（只有外层的 `func.return` 出一条 "not legalizable" 的 remark）。把 `test.recursively_legal` 去掉，同一个文件立刻变成实验 4 的失败。

### 实验 6：真实的 qtx conversion

```text
$ /tmp/qtx-build/bin/qtx-opt /tmp/qtx-a.mlir --convert-qtx-to-linalg
#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @f(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = tensor.empty() : tensor<2x4xi8>
    %1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg0 : tensor<2x4xf32>) outs(%0 : tensor<2x4xi8>) {
    ^bb0(%in: f32, %out: i8):
      %4 = arith.extf %in : f32 to f64
      %cst = arith.constant 5.000000e-01 : f64
      %5 = arith.divf %4, %cst : f64
      ...
      linalg.yield %29 : i8
    } -> tensor<2x4xi8>
    %2 = tensor.empty() : tensor<2x4xf32>
    %3 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%1 : tensor<2x4xi8>) outs(%2 : tensor<2x4xf32>) {
      ...
    } -> tensor<2x4xf32>
    return %3 : tensor<2x4xf32>
  }
}
```

它的 target 在 `mlir_dialect_engineering/qtx/lib/Conversion/QtxToLinalg.cpp:523` 起：

```cpp
target.addIllegalDialect<QtxDialect>();
target.addLegalDialect<arith::ArithDialect, linalg::LinalgDialect,
                       tensor::TensorDialect>();
target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
  return converter.isSignatureLegal(op.getFunctionType()) &&
         converter.isLegal(&op.getBody());
});
```

这是「显式 illegal 方言 + legal 目标方言 + 动态容器」的标准三段式：`qtx` 是 Illegal，任何漏掉的 qtx op 都会让 partial 失败；pattern 生成的 `linalg/arith/tensor` 无需再注册；`func.func` 的签名和 body 都合法才跳过。

## 踩雷集锦

1. **把 partial 的成功当成「降干净了」**。`convert-arith-to-llvm` 对 tensor 版 `arith.constant` 返回 0（实验 2）。partial 的设计就是尽力而为，不替你检查残留。要检测，就传 `ConversionConfig::unlegalizedOps` 并在 pass 末尾报错。

2. **以为 Dynamic 返回 `nullopt` 等于「默认合法」**。`isLegal` 对 `nullopt` 返回 `nullopt`，`isIllegal` 返回 `false`（`:3999`、`:4034`）。partial 静默留下、full 报 "failed to legalize"。回调写 `if (cond) return true;` 却忘了 `return false;` 时，`std::optional` 会把「不适用」和「不合法」混在一起。

3. **用递归 legality 绕过 full conversion**。实验 5 里显式 illegal 的 op 因外层递归合法而存活。更隐蔽的版本是给 `func.func` 加递归合法，结果函数体里的 `qtx` op 一个都没降，`convert-qtx-to-linalg` 仍然成功。

4. **`addLegalDialect` 误伤同 dialect 的待降 op**。`getOpInfo` 先查 op 级、再查 dialect 级（`:4105`）。典型错误：为保留 `tensor.empty` 而 `addLegalDialect<tensor>()`，结果 `tensor.extract_slice` 也不降了。

5. **pattern 产出无法 legalize 的 IR**。rollback 模式下驱动回滚整个 pattern 再试下一个；no-rollback 模式下直接 fatal（`:2727`）：

   ```text
   pattern '...' produced IR that could not be legalized. new ops: {...}, modified ops: {...}
   ```

   这条消息几乎总是意味着 pattern 漏了某个中间 op 的 lowering，或 target 没给中间 op 合法身份。

6. **同一个 value 替换两次**。rollback 模式下 `replaceAllUsesWith` 会连「未来才出现的 use」一起替换，所以第二次调用是 API 违规（`:2029` 的 `attempting to replace a value that was already replaced` 断言）。

7. **`OpConversionPattern` 收到 1:N 的 operand**。带类型转换器的 `OpConversionPattern` 默认走 `dispatchTo1To1`，某个 operand 被转成两个值时直接 match failure（`DialectConversion.h:1055`）：`pattern '...' does not support 1:N conversion`。要么把 pattern 改成 `ArrayRef<ValueRange>` 形式，要么在类型转换器里避免 1:N。

8. **full conversion 忘了给容器 op 合法身份**。`legalizeOperations` 的遍历包含顶层 `builtin.module`；full 模式下它也要被判 legal 或 dynamic，否则第一层就失败。这是「明明每个 func 都注册了却 full 失败」的常见原因。

## 对比与取舍

| 选择 | 什么时候用 | 代价 / 风险 |
|---|---|---|
| `applyPartialConversion` | 目标方言之外还有合法宿主 op（func、cf、未来才降的 dialect） | Unknown op 静默残留；必须自己检查 |
| `applyFullConversion` | 输出必须只含目标方言（如 LLVM lowering 的最后一步） | 每个容器 op 都要注册；任何 Unknown 都致命 |
| `applyAnalysisConversion` | 想知道「哪些 op 能降」而不改 IR（选路、统计、dry-run） | 不做 rewrite，不能验证 pattern 产出的 IR |
| 静态 `addLegalOp/addIllegalOp` | 状态与实例无关 | 无法表达「只有 i32 的 addi 合法」 |
| Dynamic legality | 合法性依赖类型、属性、所在函数 | 回调反复调用；三态语义容易写错 |
| op 级注册 | 精确控制单个 op | 大 dialect 写很多行；漏注册就落到 dialect 级 |
| dialect 级注册 | 整个 dialect 都保留/都降 | 覆盖该 dialect 所有未单独注册的 op |
| 递归 legality | region 是外部世界、内部绝不再降 | 连带忽略内部 illegal op；调试极隐蔽 |
| rollback（默认） | pattern 可能失败、需要回到干净状态 | 编译时间显著增加；IR 修改延迟，读 IR 有「旧 use 还在」的错觉 |
| no-rollback | 性能敏感、pattern 都写成不会失败 | 失败时 IR 是半成品；坏 IR 直接 fatal |

## legality 设计检查表

- [ ] **1. 选 mode**：partial / full / analysis 写进 pass 文档；partial 必须说明「允许残留什么」。
- [ ] **2. 列全集**：把输入 IR 可能出现的 dialect 列出来，逐个决定 Legal / Dynamic / Illegal，不留「没想过」的 Unknown。
- [ ] **3. 要消失的方言用 `addIllegalDialect`**：别依赖 pattern「碰巧都能匹配」；漏一个 op 时 Illegal 立刻报错，Unknown 静默放过。
- [ ] **4. 目标方言用 `addLegalDialect`**：pattern 生成的中间 op 必须在目标方言里，否则每个中间 op 都要单独注册。
- [ ] **5. 容器 op 用 Dynamic**：`func.func`、`gpu.func` 等签名会变的 op，用 `isSignatureLegal + isLegal(&body)` 判断。
- [ ] **6. 动态回调写满三态**：`true` 合法、`false` 不合法、`nullopt` 只在「让旧回调继续判断」时返回。
- [ ] **7. 回调对 pattern 产出也成立**：pattern 可能改 operand 类型、属性；回调要在新 IR 上仍给出正确答案。
- [ ] **8. dialect 级注册前做减法**：先列该 dialect 里要保留的 op，先 op 级注册，再考虑 dialect 级。
- [ ] **9. 递归 legality 要写理由**：注释说明「为什么内部永远不需要再转换」，并对内部故意放一个 illegal op 做负控测试。
- [ ] **10. full 模式留兜底**：要么给所有 op 注册，要么 `markUnknownOpDynamicallyLegal` 且只对真正可接受的外部 op 返回 true。
- [ ] **11. 用 `unlegalizedOps` 自检**：partial 结束后断言集合为空（或只含白名单 op），把静默残留变成测试失败。
- [ ] **12. 在 assertions 构建跑 `-debug-only=dialect-conversion`**：确认 fold 先于 pattern、pattern 选择符合 depth/benefit 预期、没有意外的「already applied」跳过。

## 动手练习

1. **看残留**：把 `leftover.mlir` 里的 `dense<[1, 2]>` 改成标量 `arith.constant 0 : i32`，重跑 `--convert-arith-to-llvm`，解释为什么这次 IR 里没有 arith 了。再把 tensor 常量加回去，用 `grep -c "arith\."` 确认残留数量。
2. **partial vs full**：给 `keep.mlir` 的 `func.return` 分别加/不加 `test.dynamically_legal`，各跑一次 full 模式，记录两次诊断的差异（"failed to legalize" vs 成功）。
3. **递归 legality 负控**：删掉 `recursive.mlir` 里内层 `builtin.module` 的 `test.recursively_legal`，确认 partial 立刻报 "explicitly marked illegal"；再加回去，确认错误消失。第二个变体：把属性挪到外层 `func.func` 上——错误同样消失，说明递归合法的范围是「被标注 op 的整个子树」。写一句话解释为什么这不是 bug。
4. **pattern 顺序**：用 `-debug-only=dialect-conversion` 跑 `benefit.mlir`，数一数 `test.illegal_op_c` 到 `test.legal_op_a` 之间经历了几次 "Legalizing operation"。再读 `TestPatterns.cpp` 里两个 pattern 的 benefit，预测顺序变化。
5. **qtx 的 target**：读 `qtx/lib/Conversion/QtxToLinalg.cpp` 的 `runOnOperation`，回答：如果把 `addIllegalDialect<QtxDialect>()` 改成只对 `QuantizeOp` 动态合法，哪些 qtx op 会静默残留？用 `/tmp/qtx-build/bin/qtx-opt` 现有行为推理，并用一个含 `qtx.add` 的 IR 验证预测。

## 本章重点整理

- conversion 的合法性按 **四态** 处理：Legal、Illegal、Unknown、Dynamic-无意见（头文件注释里 Legal 还分 recursive / non-recursive）；partial 只对 Illegal 报错，full 对一切未合法化的 op 报错。
- `getOpInfo` 的优先级是 **op 级 > dialect 级 > unknown 兜底**；注册顺序只影响同层回调的串联。
- 动态 legality 回调返回 `nullopt` **不是** legal，而是「这条规则不适用」；最终仍可能落到 Unknown。
- 递归 legality 会把整个子树塞进 `ignoredOps`，连显式 illegal op 都能藏住；它只适合「内部不再转换」的容器。
- pattern 顺序 = **合法化深度升序，再 benefit 降序**；同一 pattern 不能在递归栈里重复应用，除非声明 bounded recursion。
- `ConversionValueMapping` 同时存两种映射（`replaceOp` 的结果、materialization 的输入→输出），key/value 都是向量；`lookupOrDefault` 沿链找到类型匹配的那一层。
- `replaceOp` 只要求 result 数量匹配，类型可以不同；rollback 模式下 use 更新延迟，pattern 读 IR 会看到旧 use。
- partial/full/analysis 的差别集中在 `OperationConverter::convert` 的一个 `if`；`unlegalizedOps` 是把「静默残留」变成可检测错误的主要钩子。

## 自我检核

- [ ] 我能不看源码说出 `isLegal` 在 Dynamic 回调返回 `nullopt` 时的返回值，以及 partial/full 各自怎么处理。
- [ ] 我能解释为什么 `addLegalDialect<arith>()` 会让一个原本能降的 arith op 留在 IR 里。
- [ ] 我能画出 `applyPartialConversion → ... → OperationLegalizer::legalize` 的调用链，并指出 fold 发生在 pattern 之前。
- [ ] 我能解释递归 legality 为什么能让 `test.illegal_op_f` 在 partial 下不报错。
- [ ] 我能说出 pattern 排序的两个键，以及 `hasBoundedRewriteRecursion` 解决什么问题。
- [ ] 我能解释 `replaceOp` 在 rollback 模式下「旧 use 还在」的现象，以及它为什么不会让 pattern 看到错误的 operand 类型。
- [ ] 我能写出 partial pass 结束后检测残留 op 的代码骨架（用 `unlegalizedOps`）。
- [ ] 我能说出 qtx conversion 的 target 三段式分别对应哪三行代码。

## 延伸阅读

- **`mlir/docs/DialectConversion.md`（本树）**：读 "Modes of Conversion"、"Conversion Target"、"Recursive Legality"、"Immediate vs. Delayed IR Modification" 四节；文档给意图，四态和 `nullopt` 语义以头文件/源码为准。
- **`mlir/include/mlir/Transforms/DialectConversion.h:1079-1320`**：`ConversionTarget` 完整 API 与 `LegalizationInfo`；重点看 `isLegal` 的注释和 `LegalizationAction`。
- **`mlir/lib/Transforms/Utils/DialectConversion.cpp:2440-3110`**：`OperationLegalizer` 的合法化图、代价模型、pattern 应用与回滚；本章大部分行号都在这一段。
- **`mlir/test/Transforms/test-legalizer.mlir` / `test-legalizer-full.mlir`**：上游怎么写 partial/full/analysis 的负控测试；直接对照 `-verify-diagnostics` 的 expected-error/remark。
- **`mlir/lib/Conversion/ArithToLLVM/ArithToLLVM.cpp:807-828`**：真实 pass 的 target + pattern + `applyPartialConversion` 最小骨架，适合作为自己 pass 的模板。
- **`mlir_dialect_engineering/qtx/lib/Conversion/QtxToLinalg.cpp:519-544`**：本课案例的 target 设计；和 Ch 22 的 bufferization 边界一起看，能理解「为什么 qtx 必须先降 linalg」。
- **[Dialect Conversion（官网）](https://mlir.llvm.org/docs/DialectConversion/)**：与本地文档同源；网页可能对应更新的 trunk，API 细节以本树为准。
- **[RFC: A new one-shot dialect conversion driver](https://discourse.llvm.org/t/rfc-a-new-one-shot-dialect-conversion-driver/79083)**：`allowPatternRollback` 与 no-rollback 的设计背景；读它能理解为什么 rollback 是默认值、又为什么官方鼓励逐步关掉。

→ 下一章：[Ch 21 — TypeConverter：1:N、materialization、unrealized cast](./21-type-converter.md)
