# Ch 17 — Fold、canonicalize、CSE 与收敛

> **目标**：把「这个 op 能不能被折掉」从经验判断变成可查证的三层模型：op 自己的 `fold`、pattern 驱动的 `canonicalize`、等价类合并的 `CSE`。读完你要能说清 `fold` 三种签名的差别、`materializeConstant` 缺失时为什么**不报错也不折**、greedy driver 的 worklist 与收敛判据，以及哪些看起来「显然」的量化折叠其实是非法变换。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，LLVM/MLIR `24.0.0git`，assertions ON。参考实现 `QTX=/tmp/qtx-build/bin/qtx-opt`（2026-11-26 11:19 构建）；实验产物在 `/tmp/mlir-de-w7/`。
>
> **前置**：Ch 8（rewriter 与 use-list）、Ch 12（trait/interface 的生成机制）、Ch 16（`Pure` 与 effects）。本章的 CSE 结论直接依赖 Ch 16：一个 op 若没有正确声明无副作用，CSE 不敢合并它。

## 为什么需要这个

一个方言的「优化」通常不是从写一个大 pass 开始的，而是从三件小事开始：

1. **op 自己的代数**：`add(x, 0) = x`、`requantize` 到同一组参数是恒等、`matmul` 的 K 为 0 时结果是全 zero-point。这些是 `fold`。
2. **跨 op 的局部改写**：`dequantize(quantize(x))` 看起来能消掉，但它是**有损**的，不能折；`quantize` 外面套 `dequantize` 只有在常量上才能算出具体值。这些判断属于 pattern 设计，不属于 `fold`。
3. **重复计算消除**：两个 `qtx.quantize` 操作同一 SSA 值，应该只算一次。这是 `CSE`，它不关心你的代数，只关心「操作是否等价、是否有副作用、是否支配」。

三者的失败模式完全不同：

- `fold` 写错：**静默 miscompile**。优化器认为它等价，直接替换。
- `fold` 返回了 `Attribute` 但方言没有 `materializeConstant`：**静默不折**，IR 原样保留，没有诊断。
- `canonicalize` 里 pattern 写错：可能不收敛，默认在 10 轮后**静默停止**（`testConvergence` 关闭时）。
- `CSE` 的前提写错：把有副作用的 op 标成 `Pure`，两个写操作被合并成一个。

qtx 是这门课的贯穿案例，本章会逐条审阅它的六个 fold（`qtx.constant` 的恒等 fold，加上五个语义 op），并用真实构建验证「折对了」和「折错了」分别长什么样。

## 先建立直觉

`canonicalize` 不是「跑一遍 fold」。它是一个不动点循环：

```text
            ┌─────────────────────────────────────────────┐
            │  worklist = 区域内所有 op（逆序，pop 从尾部取） │
            └──────────────────┬──────────────────────────┘
                               ▼
        ┌──────────────────────────────────────────────┐
        │ pop 一个 op                                   │
        │  1. trivially dead?  → erase，changed = true  │
        │  2. ConstantLike?    → 跳过 fold（防死循环）   │
        │  3. op->fold() 成功? → Attribute 需要 materialize
        │                        失败则整个 fold 放弃    │
        │  4. 匹配 pattern（按 benefit 从高到低）        │
        │  5. 处理 region（merge block、消不可达块）     │
        └──────────────────┬──────────────────────────┘
                           ▼
              changed? ──否──► 收敛，返回 success
                 │是
                 ▼
        新一轮 worklist（最多 maxIterations=10 轮）
```

三个概念的分工，用一张表先记住：

| 机制 | 输入 | 输出 | 谁负责语义正确 |
|---|---|---|---|
| `fold` | 一个 op + 其常量 operand 的 `Attribute` | `OpFoldResult`（`Attribute` 或 `Value`）或就地修改 | **op 作者**：必须对所有输入等价 |
| `canonicalize` | 整个 region | 新的 IR（fold + pattern + region 简化） | pattern 作者 + op 作者 |
| `CSE` | 一个 region 的 SSA 图 | 删除冗余 op、合并结果 | 效应声明（`Pure`/`MemoryEffectOpInterface`） |

一个关键直觉：**`fold` 是「这个 op 自己知道怎么化简自己」，`canonicalize` 是「driver 反复问所有 op 和所有 pattern」，`CSE` 是「两个 op 长得一样且互不干扰就合并」**。`canonicalize` 会调用 `fold`，`CSE` 不会。

## 底层机制

### 3.1 `fold` 的三种签名到底差在哪

`Operation::fold` 有两个入口（`mlir/include/mlir/IR/Operation.h:781`、`:791`）：

```cpp
LogicalResult fold(ArrayRef<Attribute> operands,
                   SmallVectorImpl<OpFoldResult> &results);
LogicalResult fold(SmallVectorImpl<OpFoldResult> &results);
```

第一个允许 driver 把已经算好的常量 operand 直接传进来；第二个自己再去问 operand。两者都遵循同一条约定：

- 返回 `failure()`：没有折。
- 返回 `success()` 且 `results` **为空**：op 被**就地修改**了，但没有被折掉。driver 只需要通知 listener，然后继续。
- 返回 `success()` 且 `results` 非空：每个 result 对应一个 `OpFoldResult`。

`OpFoldResult` 是 `PointerUnion<Attribute, Value>`（`mlir/include/mlir/IR/OpDefinition.h:275`）：

- `Value`：直接用这个 SSA 值替换结果，不需要新建 op。
- `Attribute`：driver 必须调用**该 op 所属方言**的 `materializeConstant` 把它变成 SSA 值。
- 空 `OpFoldResult`：单结果 op 表示「没有折」。多结果 op 的 `results` 要么整体为空（就地修改），要么每个 result 都有非空项；driver 对空项会直接 `cast<Attribute>`，不要在 vector 里塞空。

ODS 生成的 hook 有两套。单结果 op 走 `foldSingleResultHook`（`OpDefinition.h:1959`、`:1987`），它调用你写的：

```cpp
OpFoldResult fold(FoldAdaptor adaptor);
```

多结果 op 走 `foldHook`（`OpDefinition.h:2011`），调用：

```cpp
LogicalResult fold(FoldAdaptor adaptor, SmallVectorImpl<OpFoldResult> &results);
```

单结果 hook 有一个容易忽略的特殊判断（`OpDefinition.h:2000`）：如果返回的 `Value` 正好是这个 op 自己的 result，会被当成「没有折 / 就地修改」，而不是「用自己替换自己」。这防止了 `return op->getResult(0)` 这种无意义 fold 造成死循环。
把三种签名并排看，区别就清楚了：

| 签名 | 谁调用 | 成功怎么表达 | 「没折」怎么表达 |
|---|---|---|---|
| `LogicalResult fold(ArrayRef<Attribute>, SmallVectorImpl<OpFoldResult> &)` | greedy driver 的底层入口 | `success()` + 非空 `results`；空 `results` 表示就地修改 | `failure()` |
| `OpFoldResult fold(FoldAdaptor)` | 单结果 op 的 ODS hook | 返回 `Attribute` 或 `Value` | 返回空 `OpFoldResult` |
| `LogicalResult fold(FoldAdaptor, SmallVectorImpl<OpFoldResult> &)` | 多结果 op 的 ODS hook | `success()` + 每个 result 一项 | `failure()`；`success()` + 空 vector 是就地修改 |

`LogicalResult` 本身不携带「折成什么」，它只回答「这次 fold 是否成功」；真正的新值是 `OpFoldResult`，而 `SmallVector<OpFoldResult>` 只是多结果时的容器。混淆这三者，就会写出「返回 `success()` 但忘了填 `results`」这类被 driver 当成就地修改的 fold。


qtx 的这六个 op 都是单结果，所以都实现成 `OpFoldResult fold(FoldAdaptor)`：

| op | fold 位置 | 返回类型 | 含义 |
|---|---|---|---|
| `qtx.constant` | `qtx/lib/IR/QtxOps.cpp:280` | `Attribute` | 返回存储的 dense attr |
| `qtx.quantize` | `qtx/lib/IR/QtxOps.cpp:344` | `Attribute` | 量化后的 dense 整数 |
| `qtx.dequantize` | `qtx/lib/IR/QtxOps.cpp:414` | `Attribute` | 反量化后的 dense f32 |
| `qtx.add` | `qtx/lib/IR/QtxOps.cpp:461` | `Value` | 返回另一个 operand |
| `qtx.requantize` | `qtx/lib/IR/QtxOps.cpp:487` | `Value` | 同类型时返回 input |
| `qtx.matmul` | `qtx/lib/IR/QtxOps.cpp:608` | `Attribute` | K=0 时的全 zero-point dense |

> 注意：`qtx.constant` 是 `ConstantLike`（`qtx/include/qtx/IR/QtxOps.td:21`），它**必须**可 fold。原因见 3.2 的断言。

### 3.2 `materializeConstant`：Attribute 落地的唯一通道

greedy driver 处理 fold 结果的代码在 `mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp:883` 起。关键片段（`:918`）：

```cpp
Operation *constOp = op->getDialect()->materializeConstant(
    rewriter, cast<Attribute>(ofr), resultType, op->getLoc());

if (!constOp) {
  // 清理之前已经为其它 result 生成的常量，然后放弃整个 fold
  ...
  materializationSucceeded = false;
  break;
}
```

也就是说：

- `Value` 结果：driver 直接 `replaceOp`，不经过方言。
- `Attribute` 结果：必须由 **op 所属方言** 的 `materializeConstant` 创建常量；返回 `nullptr` 时，driver **不报错、不警告**，只是放弃这次 fold，op 原样留在 IR 里。

qtx 在 `qtx/lib/IR/QtxDialect.cpp:42` 实现了它：`QTensorType` 用 `qtx.constant`，其它类型（例如 `dequantize` 产生的 `tensor<...xf32>`）转交 `arith::ConstantOp::materialize`。

为了验证「缺失时静默不折」，我们从同一份 qtx 源码复制了一个实验变体 `/tmp/mlir-de-w7/qtx-nomat-v2/`，只把 `materializeConstant` 改成直接 `return nullptr`，其余不动。对 `fold_all.mlir` 跑 `--canonicalize`，输出（节选，`...` 表示省略的签名/类型）：

```mlir
func.func @fold_quantize() -> !qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32> {
  %cst = arith.constant dense<[[3.000000e-01, -3.000000e-01], [1.300000e+00, 2.500000e+00]]> : tensor<2x2xf32>
  %0 = qtx.quantize %cst : tensor<2x2xf32> -> !qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32>
  return %0 : !qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32>
}
func.func @add_zero(...) -> ... {
  return %arg0 : !qtx.qtensor<4xsi8, 5.000000e-01 : f32, 0 : i32>
}
```

`quantize` 和 `dequantize` 没折（返回 `Attribute`），`add_zero` 和 `requantize_same` 仍然折了（返回 `Value`）。这是三种返回类型最直观的区别：**只有 `Attribute` 依赖方言的常量物化能力**。

`ConstantLike` 还有一条特殊路径：driver 在 fold 前显式跳过它（`GreedyPatternRewriteDriver.cpp:883` 的 `!op->hasTrait<OpTrait::ConstantLike>()`），否则「常量折成 Attribute，再物化成常量，再折」会无限循环。但 matcher 不会跳过：`mlir/include/mlir/IR/Matchers.h:93` 对任何 `ConstantLike` 调用 `op->fold()` 并断言：

```cpp
assert(succeeded(result) && "expected ConstantLike op to be foldable");
```

所以给一个 op 加 `ConstantLike` 却不给 `fold`，在 assertions 构建里会在 canonicalize 期间直接 abort。我们从同一份源码复制了 `/tmp/mlir-de-w7/qtx-nofoldconst-v2/`，删掉 `qtx.constant` 的 `hasFolder` 与 `fold` 定义，实跑：

```text
qtx-opt: .../mlir/include/mlir/IR/Matchers.h:93: bool mlir::detail::constant_op_binder<AttrT>::match(mlir::Operation*) [with AttrT = mlir::Attribute]: Assertion `succeeded(result) && "expected ConstantLike op to be foldable"' failed.
```

当前 qtx 源码已经补上了 `ConstantOp::fold`（`qtx/lib/IR/QtxOps.cpp:280`），所以正常构建不会再触发；但这个断言是「`ConstantLike` 必须可折」最硬的证据。

### 3.3 greedy driver 的 worklist 与收敛判据

driver 的主体在 `GreedyPatternRewriteDriver.cpp:818` 的 `processWorklist()`：每次 pop 一个 op，先做 trivially-dead 删除，再尝试 `fold`，再按 benefit 匹配 pattern。任何改写都会把新 op 和受影响的 user 重新加入 worklist。

外层是 `RegionPatternRewriteDriver::simplify`（`:1228`）：

```cpp
do {
  if (++iteration > config.getMaxIterations() &&
      config.getMaxIterations() != GreedyRewriteConfig::kNoLimit)
    break;
  worklist.clear();
  ... // 收集 op、processWorklist、region 简化、可选 CSE
} while (continueRewrites);
...
return success(!continueRewrites);
```

收敛判据非常直接：**最后一遍扫描没有任何改动**。默认 `maxIterations = 10`（`mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h:169`），超过上限就 `break`，然后返回 `success(!continueRewrites)`，也就是 `failure()`。

但 `Canonicalizer` 只在显式打开 `testConvergence` 时才把这个 failure 变成 pass failure（`mlir/lib/Transforms/Canonicalizer.cpp:91`）：

```cpp
// Canonicalization is best-effort. Non-convergence is not a pass failure.
if (testConvergence && failed(converged))
  signalPassFailure();
```

默认情况下，一个不收敛的 pattern 集合会在 10 轮后**安静地停下**。这是 canonicalize 最常见的「为什么我的 IR 没变干净」来源之一。

`applyPatternsGreedily` 还要求顶层 op 是 `IsolatedFromAbove`（`:1333`），否则 pattern 可能改到 scope 外的值，无法保证正确性。

**pattern benefit** 是静态的：`PatternBenefit` 是一个 `unsigned short`，`getBenefit()` 在 `mlir/include/mlir/IR/PatternMatch.h:48`；`PatternApplicator` 在 `mlir/lib/Rewrite/PatternApplicator.cpp:108` 按 benefit 从高到低 `stable_sort`，并且把 `impossibleToMatch()` 的 pattern 直接移除。benefit 不能在一次 match 中动态变化；需要动态优先级时，注册多个不同 benefit 的 pattern 实例，用 match 条件区分。

### 3.4 `canonicalize` 与 `CSE` 的分工

`Canonicalizer::runOnOperation`（`Canonicalizer.cpp:86`）只做一件事：把「方言级 pattern + 每个 op 的 canonicalization pattern」收集进 `FrozenRewritePatternSet`，然后 `applyPatternsGreedily`。pattern 来源在 `:74`：

```cpp
for (auto *dialect : context->getLoadedDialects())
  if (isAllowed(dialect))
    dialect->getCanonicalizationPatterns(owningPatterns);
for (RegisteredOperationName op : context->getRegisteredOperations())
  if (isAllowed(&op.getDialect()))
    op.getCanonicalizationPatterns(owningPatterns, context);
```

`CSE` 完全不碰 pattern。它的 wrapper 在 `mlir/lib/Transforms/CSE.cpp:35`：取 `DominanceInfo` 分析，调用 `eliminateCommonSubExpressions`，然后：

```cpp
if (!changed)
  return markAllAnalysesPreserved();
markAnalysesPreserved<DominanceInfo, PostDominanceInfo>();
```

真正的算法在 `mlir/lib/Transforms/Utils/CSE.cpp`：

- 用 `OperationEquivalence::computeHash`/`isEquivalentTo` 做结构等价（`CSE.cpp:30`），location 被忽略。
- 用 `ScopedHashTable` 按支配关系维护「已知值」。
- 只对 `isMemoryEffectFree` 的 op 无条件合并；对带 `MemoryEffects::Read` 的 op，仅当中间没有写、且是同 block 单读时才合并（`CSE.cpp:264` 起）。
- 顺手做 DCE：`isOpTriviallyDead` 的 op 直接删（`CSE.cpp:303`）。

所以两者的能力边界是：

| 问题 | canonicalize | CSE |
|---|---|---|
| `add(x, 0)` 能否变 `x` | 能（`fold`） | 不能 |
| 两个相同 `quantize(%f)` 能否合并 | 不能（除非有 pattern） | 能 |
| 常量能否传播 | 能（fold + materialize） | 能（常量 CSE），但不做代数 |
| 能否跨 block 合并 | pattern 自己决定 | 按支配关系，可以 |
| 依赖副作用声明 | 间接（pattern 可能依赖 `Pure`） | 直接 |

实测：`cse_qtx.mlir` 里两个 `qtx.quantize %arg0`，`--canonicalize` 原样保留；`--cse` 合并成一个并返回两次（节选，`...` 表示省略的类型）：

```mlir
func.func @dup(%arg0: tensor<2x4xf32>) -> (...) {
  %0 = qtx.quantize %arg0 : tensor<2x4xf32> -> !qtx.qtensor<2x4xi8, 5.000000e-01 : f32, 0 : i32>
  return %0, %0 : ...
}
```

### 3.5 `hasCanonicalizer` 与 `getCanonicalizationPatterns`

ODS 里的 `hasCanonicalizer` 是一个 bit（`mlir/include/mlir/IR/OpBase.td:451`）。置 1 后，`mlir-tblgen` 会为这个 op 生成 `getCanonicalizationPatterns` 的声明/定义（`mlir/tools/mlir-tblgen/OpDefinitionsGen.cpp:3460` 起）。C++ 侧的默认实现是空函数（`mlir/include/mlir/IR/OpDefinition.h:207`）：

```cpp
static void getCanonicalizationPatterns(RewritePatternSet &results,
                                        MLIRContext *context) {}
```

两种写法：

- `let hasCanonicalizer = 1;` + 手写 `void MyOp::getCanonicalizationPatterns(...)`，向 `results` 里 `add<...>()`。
- `let hasCanonicalizeMethod = 1;` + 写 `LogicalResult MyOp::canonicalize(MyOp op, PatternRewriter &rewriter)`，ODS 帮你包成 pattern。

这两条路最终都生成 `RewritePattern`（`mlir/include/mlir/IR/PatternMatch.h:238`）。它的核心虚函数是 `matchAndRewrite(Operation *op, PatternRewriter &rewriter)`；`OpRewritePattern<SourceOp>`（`:313`）只是在外层做一次 `cast<SourceOp>`，把类型化的 op 交给你的 `matchAndRewrite(SourceOp, PatternRewriter &)`。因此：

- 只关心单一 op 类型时，用 `OpRewritePattern<MyOp>`，少写一次 cast。
- 需要匹配「任意 op」或 root 类型不固定时，用 `RewritePattern` + `MatchAnyOpTypeTag`，自己检查 op 名。
- 跨多个 op 的结构改写仍以 root op 为入口，但可以在 `matchAndRewrite` 里查 producer/consumer；pattern 的 root 只是 worklist 的触发点，不是改写范围的限制。

方言级 pattern 则走 `Dialect::getCanonicalizationPatterns`（`mlir/include/mlir/IR/Dialect.h:74`），适合「多个 op 共同参与」的改写。`Canonicalizer` 两者都收（见 3.4 的两段循环）。

### 3.6 qtx 的六个 fold 逐条审阅

| op | 触发条件 | 计算 | 为什么合法 |
|---|---|---|---|
| `quantize` | input 是 `arith.constant` dense f32，且所有值 finite | `round(x/scale)+zp`，饱和到 storage 范围 | 纯逐元素函数，常量输入可完全求值 |
| `dequantize` | input 是 `qtx.constant` | `(stored-zp)*scale`，结果 f32 | 纯逐元素函数 |
| `add` | 任一 operand 是「所有 stored 值 == zero-point」的 `qtx.constant` | 返回另一个 operand | stored 域加 zero-point 是恒等 |
| `requantize` | 源类型 == 目标类型 | 返回 input | 参数完全相同，没有任何舍入发生 |
| `matmul` | **lhs 的 K == 0** | 全 zero-point 的 `qtx.constant` | 空和的实数值是 0，即 zero-point |

前两条返回 `Attribute`，第三条和第四条返回 `Value`，第五条返回 `Attribute`。

读源码时注意 `matmul` 的条件（`qtx/lib/IR/QtxOps.cpp:613`）：

```cpp
auto lhsType = cast<QTensorType>(getLhs().getType());
if (lhsType.getShape()[1] != 0)
  return {};
```

它检查的是 **lhs 的内维 K**，不是 result 的 N。这个区别是本章一个真实踩雷点（见「踩雷集锦」第 3 条）。

### 3.7 fold 合法性检查表

写任何一个 `fold` 之前，按这张表逐行过一遍；任何一行答不上来，就不要折：

| 检查项 | 必须回答的问题 | qtx 的合法例子 | 反例 |
|---|---|---|---|
| 值域等价 | 对所有合法输入，替换前后的可观测值是否完全相同？ | `add(x, zero)` 在 stored 域加 zero-point 是恒等 | `dequantize(quantize(x)) → x` 丢掉了 round/clamp |
| 舍入次数 | 合并是否改变了 round/clamp 的次数或顺序？ | `requantize` 源/目标类型完全相同，零次舍入 | `0.5→0.7→0.3` 合并成 `0.5→0.3`，两次舍入变一次 |
| 参数一致 | qparams（scale、zero-point）以及 op 自己的 round mode 是否逐项相同？ | `add` 的 verifier 要求 lhs/rhs/result 类型完全相同，fold 才敢返回 operand | 不同 scale 的 `add` 不能把 zero 当加法单位元 |
| 形状/边界 | 空维度、零元素、动态维度是否仍成立？ | `matmul` 的 K=0 返回全 zero-point | 只检查 result 的 N，漏掉 K=0 |
| 未定义行为 | 是否会在常量折叠时触发 trap、除零或非 finite？ | `quantize` 对非 finite 输入直接 `return {}` | 把 `inf` 折成饱和值，等于替用户定义语义 |
| 物化能力 | 返回 `Attribute` 时，方言能否把它变回 SSA 值？ | `QtxDialect::materializeConstant` 同时处理 qtensor 与 f32 | fold 成功但 `materializeConstant` 返回 `nullptr`，IR 静默不变 |

这张表也解释了为什么「fold 单测通过」不等于「canonicalize 会折」：单测通常直接调用 `op->fold()`，绕过了物化、driver 的 worklist 和 pattern 匹配。

## 实测

所有命令都可用 `QTX=/tmp/qtx-build/bin/qtx-opt` 复现；输入文件在 `/tmp/mlir-de-w7/`。

### 4.1 六个 fold 的 canonicalize 前后

```bash
$QTX --canonicalize /tmp/mlir-de-w7/fold_all.mlir
```

输入（每个函数一个案例；为控制篇幅，未变化的签名用 `...` 省略，完整文件见 `/tmp/mlir-de-w7/fold_all.mlir`）：

```mlir
func.func @fold_quantize() -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32> {
  %c = arith.constant dense<[[0.3, -0.3], [1.3, 2.5]]> : tensor<2x2xf32>
  %q = qtx.quantize %c : tensor<2x2xf32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  return %q : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
}
func.func @fold_dequantize() -> tensor<3xf32> {
  %q = qtx.constant dense<[1, 2, 3]> : !qtx.qtensor<3xsi8, 0.5 : f32, 0 : i32>
  %f = qtx.dequantize %q : !qtx.qtensor<3xsi8, 0.5 : f32, 0 : i32> -> tensor<3xf32>
  return %f : tensor<3xf32>
}
func.func @add_zero(%x: !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32>) -> ... {
  %z = qtx.constant dense<[0, 0, 0, 0]> : !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32>
  %s = qtx.add %x, %z : ...
  return %s : ...
}
func.func @requantize_same(%x: !qtx.qtensor<4xsi8, 0.5 : f32, -3 : i32>) -> ... {
  %r = qtx.requantize %x : !qtx.qtensor<4xsi8, 0.5 : f32, -3 : i32> -> !qtx.qtensor<4xsi8, 0.5 : f32, -3 : i32>
  return %r : ...
}
func.func @matmul_k0(%a: !qtx.qtensor<2x0xsi8, 0.5 : f32, 0 : i32>,
                     %b: !qtx.qtensor<0x3xsi8, 0.25 : f32, 0 : i32>) -> ... {
  %c = qtx.matmul %a, %b : ... -> !qtx.qtensor<2x3xsi8, 0.125 : f32, 0 : i32>
  return %c : ...
}
```

输出：

```mlir
func.func @fold_quantize() -> !qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32> {
  %0 = qtx.constant dense<[[1, -1], [3, 5]]> : !qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32>
  return %0 : !qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32>
}
func.func @fold_dequantize() -> tensor<3xf32> {
  %cst = arith.constant dense<[5.000000e-01, 1.000000e+00, 1.500000e+00]> : tensor<3xf32>
  return %cst : tensor<3xf32>
}
func.func @add_zero(%arg0: !qtx.qtensor<4xsi8, 5.000000e-01 : f32, 0 : i32>) -> ... {
  return %arg0 : !qtx.qtensor<4xsi8, 5.000000e-01 : f32, 0 : i32>
}
func.func @requantize_same(%arg0: !qtx.qtensor<4xsi8, 5.000000e-01 : f32, -3 : i32>) -> ... {
  return %arg0 : !qtx.qtensor<4xsi8, 5.000000e-01 : f32, -3 : i32>
}
func.func @matmul_k0(...) -> ... {
  %0 = qtx.constant dense<0> : !qtx.qtensor<2x3xsi8, 1.250000e-01 : f32, 0 : i32>
  return %0 : !qtx.qtensor<2x3xsi8, 1.250000e-01 : f32, 0 : i32>
}
```

注意 `2.5 / 0.5 = 5`，`nearest_even` 的 tie 规则在这里用不上；要观察 tie，用 `scale=2.0` 和输入 `1.0`（`0.5 → 0`）或 `3.0`（`1.5 → 2`）。

### 4.2 不合法变换之一：`dequantize(quantize(x)) → x`

`/tmp/mlir-de-w7/compose.mlir`：

```mlir
func.func @quant_then_dequant() -> tensor<4xf32> {
  %c = arith.constant dense<[0.3, -0.3, 1.3, 2.5]> : tensor<4xf32>
  %q = qtx.quantize %c : tensor<4xf32> -> !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32> -> tensor<4xf32>
  return %d : tensor<4xf32>
}
```

`--canonicalize` 的结果是：

```mlir
%cst = arith.constant dense<[5.000000e-01, -5.000000e-01, 1.500000e+00, 2.500000e+00]> : tensor<4xf32>
```

不是输入，也不是 `x`。因为 `quantize` 做了 round + clamp（`0.3 → 1 → 0.5`，`1.3 → 3 → 1.5`），信息已经丢失。有人会想加一条 pattern `dequantize(quantize(x)) → x`，这在浮点量化里是**非法**的；正确形式只能是常量折叠，或者带精度证明的 `requantize` 恒等。

### 4.3 不合法变换之二：跨 rounding 合并 requantize

`/tmp/mlir-de-w7/requant_chain.mlir` 有两条路径：`0.5 → 0.7 → 0.3` 与 `0.5 → 0.3`，源值 stored=2（实数 1.0）。`--canonicalize` 后两条 `requantize` 都还在（节选，省略 `%0` 常量与返回类型）：

```mlir
%1 = qtx.requantize %0 : !qtx.qtensor<1xi8, 5.000000e-01 : f32, 0 : i32> -> !qtx.qtensor<1xi8, 0.699999988 : f32, 0 : i32>
%2 = qtx.requantize %1 : !qtx.qtensor<1xi8, 0.699999988 : f32, 0 : i32> -> !qtx.qtensor<1xi8, 3.000000e-01 : f32, 0 : i32>
```

qtx 的 `RequantizeOp::fold` 只处理「源类型 == 目标类型」（`QtxOps.cpp:489`），**故意不合并链**。用 spec 的公式复算（Python，f32 scale，`nearest_even`）：

```text
stored after 0.5->0.7: 1 real: 0.699999988079071
stored after chain 0.5->0.7->0.3: 2 real: 0.6000000238418579
stored after direct 0.5->0.3: 3 real: 0.9000000357627869
```

链式 0.6，直接 0.9。差异来自两次舍入；把 `0.5→0.3` 合并掉会改变结果。**只有 `round` 相同、且能证明中间没有第二次舍入时才能合并**，这不是 `fold` 能轻易承担的证明。

### 4.4 `Attribute` fold 缺少 materializer：静默不折

用 `/tmp/mlir-de-w7/qtx-nomat-v2-build/bin/qtx-opt`（只把 `materializeConstant` 改成 `return nullptr`）跑同一个 `fold_all.mlir`，输出里 `quantize`/`dequantize` 原样保留，`add_zero`/`requantize_same` 仍然折掉：

```mlir
func.func @fold_quantize() -> ... {
  %cst = arith.constant dense<[[3.000000e-01, -3.000000e-01], [1.300000e+00, 2.500000e+00]]> : tensor<2x2xf32>
  %0 = qtx.quantize %cst : tensor<2x2xf32> -> !qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32>
  return %0 : ...
}
func.func @add_zero(%arg0: ...) -> ... {
  return %arg0 : ...
}
```

没有诊断，退出码 0。这就是「fold 写对了、但方言没实现 materializer」时的全部症状。

### 4.5 `ConstantLike` 没有 fold：assertions 构建直接 abort

用 `/tmp/mlir-de-w7/qtx-nofoldconst-v2-build/bin/qtx-opt`（删掉 `qtx.constant` 的 fold）跑 `--canonicalize const_only.mlir`（节选，路径与 backtrace 用 `...` 省略）：

```text
qtx-opt: .../mlir/include/mlir/IR/Matchers.h:93: ... Assertion `succeeded(result) && "expected ConstantLike op to be foldable"' failed.
```

Release 构建里断言消失，但紧接着的 `cast<Attribute>(foldedOp.front())` 会从一个空 vector 取值，属于未定义行为（常见是崩溃或错误匹配），并不是安全的「匹配不到」。

### 4.6 fold 条件写错：永不触发

把 `MatmulOp::fold` 的条件从 `lhsType.getShape()[1]` 改成 `resultType.getShape()[1]`（`/tmp/mlir-de-w7/qtx-bugfold-v2-build/bin/qtx-opt`），对同样的 `matmul_k0` 跑 canonicalize：

```mlir
func.func @matmul_k0(%arg0: ..., %arg1: ...) -> ... {
  %0 = qtx.matmul %arg0, %arg1 : ... -> !qtx.qtensor<2x3xsi8, 1.250000e-01 : f32, 0 : i32>
  return %0 : ...
}
```

op 还在。这个 bug 不会报错，只会让「K=0 应当折成常量」的测试永远失败；如果测试只检查「不崩溃」，就会被漏掉。

### 4.7 CSE 与 canonicalize 的边界

```bash
$QTX --canonicalize /tmp/mlir-de-w7/cse_qtx.mlir   # 两个 quantize 都保留
$QTX --cse        /tmp/mlir-de-w7/cse_qtx.mlir     # 合并为一个
```

`--cse` 的输出见 3.4。反过来，对 `fold_all.mlir` 只跑 `--cse`，`add(x, zero)` 不会被化简——CSE 不做代数。

## 踩雷集锦

1. **`ConstantLike` 不带 `fold`**：assertions 构建在 `Matchers.h:93` abort；Release 构建则让后面的 `foldedOp.front()` 对空 vector 取值，落入未定义行为。后果不是「少一个优化」，而是 canonicalize 可能在处理任何用到常量的 pattern 时崩掉。修法：`ConstantLike` 必须实现 `fold` 返回自身 attr（qtx 在 `QtxOps.cpp:280`）。
2. **fold 返回 `Attribute` 但方言没有 `materializeConstant`**：driver 在 `GreedyPatternRewriteDriver.cpp:918` 拿到 `nullptr` 后直接放弃，**无诊断、退出码 0**。症状是「fold 单测手调用 `op->fold()` 成功，但 `--canonicalize` 不变」。修法：实现方言的 `materializeConstant`，或让 fold 返回 `Value`。
3. **fold 条件看错维度**：`matmul` 的 K 是 lhs 的内维，不是 result 的 N。写成 `resultType.getShape()[1]` 后 fold 永不触发，IR 静默保留（4.6）。
4. **把有损组合折成恒等**：`dequantize(quantize(x)) → x` 在 `0.3` 上得到 `0.5`（4.2）。任何跨 round/clamp 的「消环」都必须先证明该值域内没有信息丢失。
5. **跨 rounding 合并 requantize**：`0.5→0.7→0.3` 得 0.6，`0.5→0.3` 得 0.9（4.3）。两次舍入不可交换；除非 `round` 与中间精度能证明等价，否则不能合并。
6. **单结果 fold 返回自己的 result**：`OpDefinition.h:2000` 把「返回 `op->getResult(0)`」当成未折/就地修改，避免自替换死循环。想表达「无变化」应返回 `{}`，不要返回自己的结果。
7. **canonicalize 不收敛但默认不报错**：`maxIterations` 默认 10（`GreedyPatternRewriteDriver.h:169`），超过后 `simplify` 返回 failure，但 `Canonicalizer` 只有 `testConvergence` 才 `signalPassFailure`（`Canonicalizer.cpp:91`）。pattern 之间互相拆台时，你只会看到「IR 没变干净」。
8. **CSE 依赖 effects 声明**：`qtx` 的所有 op 都是 `Pure`，所以两个 `quantize` 能合并。若某个 op 实际写内存却标了 `Pure`，CSE 会把它当公共子表达式删掉；这是 miscompile，不是优化。

## 对比与取舍

| 需求 | 选 `fold` | 选 canonicalization pattern | 选 `CSE` | 选专用 pass |
|---|---|---|---|---|
| 单 op 的代数恒等（`add(x,0)`） | ✅ 最便宜，driver 自动调用 | 可以，但多一层 pattern 匹配 | ❌ 不做代数 | ❌ 太重 |
| 多 op 结构改写（`dequant(quant(x))`） | ❌ 看不到 producer | ✅ 标准做法 | ❌ | 可以，但通常不必 |
| 重复计算消除 | ❌ | 需要自己写等价判断 | ✅ 只做这件事 | ❌ |
| 需要常量物化 | ✅ 返回 `Attribute` | 也可以 | ✅ 常量 CSE | ❌ |
| 需要跨 block/支配关系 | ❌ fold 看不到 | pattern 自己维护 | ✅ 内置 | 自己维护 |
| 需要全局代价模型 | ❌ | ❌（局部） | ❌ | ✅ |

`Attribute` 还是 `Value`，也有一条实用取舍：

| fold 结果 | 适合 | 代价 |
|---|---|---|
| `Value` | 恒等、复用现有 operand | 不需要 materializer，最安全 |
| `Attribute` | 常量折叠、需要新常量 | 方言必须实现 `materializeConstant`；缺失时静默不折 |
| 就地修改 + 空 results | 改属性、改类型等不换 result 的简化 | 必须自己保证 IR 合法，driver 只通知 listener |

`canonicalize` 与 `CSE` 的顺序也有取舍：先 canonicalize 往往能把常量折掉，减少 CSE 的工作；先 CSE 则能减少 pattern 的重复匹配。MLIR 的常见 pipeline 是 `canonicalize,cse,canonicalize`，因为 CSE 可能暴露新的 fold 机会。

## 动手练习

1. 用 `$QTX --canonicalize /tmp/qtx-a.mlir` 和 `--cse` 各跑一次，解释为什么这个输入在两种 pass 下都不变（提示：`%f` 是 block argument，不是常量；两个 op 也不重复）。
2. 把 `fold_all.mlir` 的 `quantize` 输入改成 `dense<[1.0, 1.5, 2.5, -1.5]>`，先手算 `nearest_even` 的结果，再跑 canonicalize 对答案。
3. 构造一个 `qtx.add` 的「零」不是 zero-point（例如 zp=3，常量全 0），确认 fold **不**触发，并解释 `isZeroPointConstant`（`QtxOps.cpp:71`）为什么要比较 stored 值与 zp。
4. 给 `requantize` 设计一个「只在源/目标 scale 相同且 zp 相同时折」的扩展，写出条件；再解释为什么不能顺手把 `0.5→0.7→0.3` 合并。
5. 用 `--mlir-print-ir-after-all --mlir-print-ir-after-change` 观察 canonicalize 是否真的改了 IR；对 `fold_all.mlir` 和 `cse_qtx.mlir` 各跑一次，比较输出行数。
6. 读 `qtx/lib/IR/QtxOps.cpp:344` 的 `QuantizeOp::fold`，指出它为什么对非 finite 输入直接 `return {}`，而不是折成饱和值。

## 本章重点整理

- `fold` 有三个出口：`failure`、`success + 空 results`（就地修改）、`success + results`（替换）。
- `OpFoldResult` 是 `Attribute` 或 `Value`；`Attribute` 必须由**该 op 所属方言**的 `materializeConstant` 落地，失败时静默放弃。
- `ConstantLike` 必须可 fold；driver 跳过它的 fold，但 matcher 会断言。
- `canonicalize` 是「收集 dialect/op patterns + greedy 不动点」；默认最多 10 轮，非收敛默认不报错。
- `CSE` 是「结构等价 + 支配 + 副作用」的独立算法，不做代数、不做常量物化。
- `pattern benefit` 是静态的 `unsigned short`，高者先试；动态优先级靠多个实例。
- qtx 的合法 fold 只有：常量 quantize/dequantize、add zero-point、同类型 requantize、matmul K=0。
- 有损组合（`dequant(quant(x))`）与跨 rounding 的 requantize 合并都不是合法 fold。

## 自我检核

- [ ] 我能不看源码说出 `fold` 三种返回值分别让 driver 做什么。
- [ ] 我能解释为什么 `materializeConstant` 返回 `nullptr` 时没有诊断，以及如何用一个实验复现。
- [ ] 我知道 `ConstantLike` 与 `fold` 的强制关系，并能说出断言位置。
- [ ] 我能区分「canonicalize 没折」和「CSE 没合并」的根因。
- [ ] 我能说出 greedy driver 的收敛判据和默认迭代上限。
- [ ] 我能解释 `pattern benefit` 为什么不能在一次 match 中动态变化。
- [ ] 我能给出两个 qtx 的非法 fold 反例，并说明数值差异来源。
- [ ] 我能为 `matmul` 的 K=0 fold 写出正确条件，并解释 zero-point 为什么是全零结果。

## 延伸阅读

- **[Canonicalization](https://mlir.llvm.org/docs/Canonicalization/)**：官方对 fold、canonicalization pattern、greedy driver 的说明；先读「Canonicalization Patterns」一节，再回看 `GreedyPatternRewriteDriver.cpp:818`。
- **[Pattern Rewriting: Generic DAG-to-DAG Rewriting](https://mlir.llvm.org/docs/PatternRewriter/)**：`RewritePattern`、`PatternRewriter`、benefit 与递归的契约；对应 `PatternMatch.h:238`。
- **[Pass Management](https://mlir.llvm.org/docs/PassManagement/)**：canonicalize/CSE 作为 pass 的调度方式，以及 analysis 的保留规则；和 Ch 19 连读。
- **`mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp`**：worklist、fold、materialize、迭代收敛的真实实现；重点读 `:818` 与 `:1228`。
- **`mlir/lib/Transforms/Utils/CSE.cpp`**：`SimpleOperationInfo`、effects 检查、DCE；对照 `CSE.cpp:264`。
- **[MLIR: A New Approach to IR (arXiv:2002.11054)](https://arxiv.org/abs/2002.11054)**：理解「多级 IR + 局部改写」为什么把 fold 放在 op 上，而不是集中式优化器里。

→ 下一章：[Ch 18 — 用接口表达能力](./18-capability-interfaces.md)
