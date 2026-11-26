# 练习 C — 给 qtx 加 fold、canonicalize 与接口

> **目标**：把「fold 就是常量折叠」这个模糊印象拆成三个可验证的机制：`fold` 返回什么、`OpRewritePattern` 在什么时机被尝试、接口如何被消费者查询。你要在 `qtx` 的副本上补两处 fold、一个 canonicalization pattern、一个 `ReifyRankedShapedTypeOpInterface`，并用负控证明自己没有「多折」。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`（LLVM/MLIR `24.0.0git`，assertions ON），`QTX=/tmp/qtx-build/bin/qtx-opt`（课程参考实现，已构建）。实验目录 `/tmp/mlir-de-w12/`。
>
> **前置**：Ch 12（traits 与 interfaces）、Ch 17（fold/canonicalize/CSE）、Ch 18（能力接口）。你需要能读懂 ODS 生成的 `FoldAdaptor`、`RewritePatternSet` 与 `DeclareOpInterfaceMethods`。
>
> **规则**：课程里的 `qtx/` 是只读参考实现。所有修改都在 `cp -a` 出来的副本里；本文件给出的行号用 `grep -n` 对课程副本确认过。

---

## C.1 任务与验收

### C.1.1 建立起始副本

```console
$ export BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
$ export LAB=/tmp/mlir-de-w12
$ mkdir -p "$LAB"
$ cp -a /home/ubuntu/Learning-with-Claude/compilers/mlir_dialect_engineering/qtx "$LAB/qtx"
$ cmake -G Ninja -S "$LAB/qtx" -B "$LAB/qtx/build" \
>   -DMLIR_DIR="$BIN/../lib/cmake/mlir" -DLLVM_DIR="$BIN/../lib/cmake/llvm" \
>   -DCMAKE_BUILD_TYPE=Release -DQTX_ENABLE_TESTS=ON
$ ninja -C "$LAB/qtx/build" qtx-opt
```

**先挖空三处**，让基线真的失败。打开 `$LAB/qtx/lib/IR/QtxOps.cpp`，把下面三个函数体替换为 `return {};`（保留参数，避免 `-Wunused-parameter`）：

| 位置（课程副本行号） | 函数 | 挖空后 |
|---|---|---|
| `lib/IR/QtxOps.cpp:414` | `DequantizeOp::fold` | `(void)adaptor; return {};` |
| `lib/IR/QtxOps.cpp:461` | `AddOp::fold` | `(void)adaptor; return {};` |
| `lib/IR/QtxOps.cpp:487` | `RequantizeOp::fold` | `(void)adaptor; return {};` |

`.td` 里的 `hasFolder = 1` 全部保留：fold 钩子还在，只是暂时返回空。此时基线应为 **4/5 通过、`Transforms/fold.mlir` 失败**：

```console
$ ninja -C "$LAB/qtx/build" check-qtx 2>&1 | tail -3
Total Discovered Tests: 5
  Passed: 4 (80.00%)
  Failed: 1 (20.00%)
```

### C.1.2 三组任务

**A. 两个 sound fold（`FoldAdaptor`，不新建 op）**

- A1 `qtx.dequantize(qtx.constant) -> arith.constant`：逐元素 `(stored - zp) * scale`，结果是 `f32` 的 `DenseElementsAttr`。空 tensor 不折。
- A2 `qtx.requantize`：源类型与结果类型**完全相同**时返回源值；类型不同（scale/zp/storage 任一不同）不得折。
- A3（必答）解释 `qtx.dequantize(qtx.quantize(%x)) -> %x` 为什么**不合法**，并给出一个数值反例。

**B. 一个 canonicalization pattern（不是 fold）**

- 用 `OpRewritePattern<AddOp>` 实现 `qtx.add(x, zero) -> x` 与 `qtx.add(zero, x) -> x`。
- `zero` 的定义是「`qtx.constant`，且所有 stored 值等于该类型的 zero point」，不是「字面量 0」。zero point 为 7 时，`dense<7>` 才是零。
- 在 `.td` 打开 `hasCanonicalizer = 1`，在 `.cpp` 实现 `getCanonicalizationPatterns`。
- B2（必答）解释 benefit 的作用、为什么这个 pattern 一定收敛，以及为什么参考实现把它写成 fold 更合适。

**C. 给 `qtx.dequantize` 加 `ReifyRankedShapedTypeOpInterface`**

- `.td` 用 `DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface,
  ["reifyResultShapes"]>` 声明；实现按结果 shape 返回每维的 `OpFoldResult`。
- 用 lit 验证：写一个 `tensor.dim`（源是 `qtx.dequantize`）的用例，加一个测试 pass `-qtx-test-reify` 直接调用 `reifyResultShapes`，确认 dim 被替换成 reify 出的常量。
- C2（必答）说明为什么**不**实现 `BufferizableOpInterface` 与 `TilingInterface`，各写一条技术代价。

### C.1.3 验收矩阵（至少 6 条，含负控）

下文的 `$Q` 是 `$LAB/qtx/build/bin/qtx-opt`。负控行用 **N** 标记。

| # | 命令 | 通过标准 |
|---|---|---|
| 1 | `ninja -C "$LAB/qtx/build" qtx-opt` | 链接成功，无未定义符号 |
| 2 | `ninja -C "$LAB/qtx/build" check-qtx` | 7/7 通过 |
| 3 | `$Q -canonicalize "$LAB/demo/a.mlir"` | `@dequantize_constant` 变成 `arith.constant dense<[0.000000e+00, 5.000000e-01, -5.000000e-01, 1.500000e+00]>` |
| 4 | 同上，`\| grep -c qtx.requantize` | 输出 `1`（只剩类型不同的那个） |
| 5 | `$Q -canonicalize "$LAB/qtx/test/Transforms/fold.mlir" \| grep -A4 no_unsound_fold` **N** | 输出里 `qtx.quantize` 与 `qtx.dequantize` 都还在 |
| 6 | `$Q -canonicalize "$LAB/qtx/test/Transforms/canonicalize.mlir"` | 两个 zero 用例 `return %arg0`，`@add_nonzero` 保留 `qtx.add` **N** |
| 7 | `$Q -canonicalize="test-convergence" "$LAB/qtx/test/Transforms/canonicalize.mlir"` | 退出码 `0`，无 non-convergence 报错 |
| 8 | `$Q -qtx-test-reify "$LAB/qtx/test/Transforms/reify.mlir"` | 输出常量 `2`、`4`，无 `tensor.dim` |
| 9 | `$Q "$LAB/demo/bad.mlir"` **N** | 报 `result must be a ranked tensor with a static shape`，退出码 `1` |

复现用的三个输入（`$LAB/demo/`）：

```bash
mkdir -p "$LAB/demo"
cat > "$LAB/demo/a.mlir" <<'EOF'
func.func @dequantize_constant() -> tensor<4xf32> {
  %q = qtx.constant dense<[0, 1, -1, 3]> : !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32>
  %f = qtx.dequantize %q : !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32> -> tensor<4xf32>
  return %f : tensor<4xf32>
}
func.func @requantize_same(%q: !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32>) -> !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32> {
  %r = qtx.requantize %q : !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32>
  return %r : !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32>
}
func.func @requantize_different(%q: !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32>) -> !qtx.qtensor<4xsi8, 0.25 : f32, -3 : i32> {
  %r = qtx.requantize %q : !qtx.qtensor<4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<4xsi8, 0.25 : f32, -3 : i32>
  return %r : !qtx.qtensor<4xsi8, 0.25 : f32, -3 : i32>
}
func.func @no_unsound_fold(%f: tensor<1xf32>) -> tensor<1xf32> {
  %q = qtx.quantize %f : tensor<1xf32> -> !qtx.qtensor<1xsi8, 0.5 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<1xsi8, 0.5 : f32, 0 : i32> -> tensor<1xf32>
  return %d : tensor<1xf32>
}
func.func @lossy_constant() -> tensor<1xf32> {
  %f = arith.constant dense<[0.3]> : tensor<1xf32>
  %q = qtx.quantize %f : tensor<1xf32> -> !qtx.qtensor<1xsi8, 0.5 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<1xsi8, 0.5 : f32, 0 : i32> -> tensor<1xf32>
  return %d : tensor<1xf32>
}
EOF
cat > "$LAB/demo/sat.mlir" <<'EOF'
func.func @saturate() -> tensor<2xf32> {
  %f = arith.constant dense<[200.0, -200.0]> : tensor<2xf32>
  %q = qtx.quantize %f : tensor<2xf32> -> !qtx.qtensor<2xsi8, 1.0 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<2xsi8, 1.0 : f32, 0 : i32> -> tensor<2xf32>
  return %d : tensor<2xf32>
}
EOF
cat > "$LAB/demo/bad.mlir" <<'EOF'
func.func @dynamic_result(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) {
  %0 = qtx.dequantize %q : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> tensor<?x4xf32>
  return
}
EOF
```

第 2 条在补齐测试文件后才是 7/7；起始状态是 5 个测试、4/5。

---

## C.2 先建立直觉

> 本节命令展示的是**补完后**的行为；按 C.3 分步做之前先跑，会看到未折叠的 IR，这是正常的。

### C.2.1 fold 的返回类型决定了它能做什么

`fold` 的签名是 `OpFoldResult fold(FoldAdaptor adaptor)`。`OpFoldResult` 只能装两种东西：一个已有 `Value`，或一个 `Attribute`。它**不能新建 op**，也不能替换多个结果；需要这些能力时，用 pattern。

`FoldAdaptor` 是「操作数若恰好是常量，就给出它的 Attribute」的视图。`qtx` 的 fold 更进一步，用 `getConstantDenseValue(value)` 去查 defining op（`QtxOps.cpp:62`），所以 `DequantizeOp::fold` 能看见 `qtx.constant` 的属性。这是实现 A1 的关键，但也意味着它依赖「operand 当前仍由 `qtx.constant` 定义」；把 operand 换成函数参数后 fold 自然失效，这正是 `@no_unsound_fold` 的负控。

### C.2.2 为什么 `dequantize(quantize(x)) -> x` 不合法

`quantize` 是有损且饱和的：`x -> clamp(round(x/scale)+zp)`。对任意 `%x`，信息已经丢了，折回 `%x` 会改变程序。实测两个反例：

```console
$ $Q -canonicalize "$LAB/demo/sat.mlir" | grep arith.constant
    %cst = arith.constant dense<[1.270000e+02, -1.280000e+02]> : tensor<2xf32>
```

输入是 `[200.0, -200.0]`、`si8`、scale 1.0：200 饱和成 127，-200 饱和成 -128。第二个反例是舍入：`0.3` 在 scale 0.5 下变成 stored 1，还原为 `0.5`：

```console
$ $Q -canonicalize "$LAB/demo/a.mlir" | sed -n '/lossy_constant/,/}/p'
  func.func @lossy_constant() -> tensor<1xf32> {
    %cst = arith.constant dense<5.000000e-01> : tensor<1xf32>
    return %cst : tensor<1xf32>
  }
```

注意两者的区别：**当输入是常量时**，把 `quantize` 与 `dequantize` 合起来算出一个新常量是 sound 的（上面正是这么折的）；不合法的是把它折成**原来的 `%x`**。前者改变了值，但值与语义一致；后者声称无损，违背语义。

### C.2.3 pattern、benefit 与收敛

`GreedyPatternRewriteDriver` 处理一个 op 时，**先试 fold，再试 pattern**（`mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp:883-885`）：

```cpp
if (config.isFoldingEnabled() && !op->hasTrait<OpTrait::ConstantLike>()) {
  SmallVector<OpFoldResult> foldResults;
  if (succeeded(op->fold(foldResults))) {
```

这不是文档里的口头约定，用 `-debug-only=greedy-rewriter` 能直接看到。对 `fold.mlir` 的 `@add_zero` 里同一个 `qtx.add`：

```console
# 课程参考实现（AddOp::fold 存在）
$ /tmp/qtx-build/bin/qtx-opt -canonicalize -debug-only=greedy-rewriter \
>   "$LAB/qtx/test/Transforms/fold.mlir" 2>&1 \
>   | grep -A8 "Processing operation : 'qtx.add'" | grep -m1 "success :"
[greedy-rewriter:1] } -> success : operation was folded

# 本练习（fold 被挖空，只有 pattern）
$ $Q -canonicalize -debug-only=greedy-rewriter \
>   "$LAB/qtx/test/Transforms/fold.mlir" 2>&1 \
>   | grep -A8 "Processing operation : 'qtx.add'" | grep -m1 "success :"
[greedy-rewriter:1]   } -> success : pattern applied successfully
```

所以「参考实现用 fold、本练习用 pattern」不是风格差异：**只要 fold 在，B 的 pattern 永远不会被尝试**。这也是 C.5 的第 2 个卡点。

pattern 的 benefit 默认是 `1`（`mlir/include/mlir/IR/PatternMatch.h:322`）。`PatternApplicator` 按 benefit 从高到低稳定排序（`mlir/lib/Rewrite/PatternApplicator.cpp:106-108`），benefit 只决定「同一 op 上先试谁」，不保证终止。收敛来自改写本身：B 把 1 个 `qtx.add` 换成它的一个 operand，op 数严格减少；只要不存在反向 pattern（`x -> add(x, zero)`），工作列表必然耗尽。驱动还有 `maxIterations = 10` 的兜底（`mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h:169`），`-canonicalize="test-convergence"` 会在达到上限仍不收敛时报错。

### C.2.4 reify 接口给谁用

`ReifyRankedShapedTypeOpInterface` 的契约是「用 builder 造出每个结果每一维的 `OpFoldResult`」（`mlir/include/mlir/Interfaces/InferTypeOpInterface.td:354-380`）。它的典型消费者是 bufferization、tiling 与 `tensor.dim` 的规范化：这些 pass 拿到一个值，想知道它的静态/动态维度怎么由 operand 表达。

上游有一个潜在消费者：`-resolve-ranked-shaped-type-result-dims` 会查询这个接口。但 qtx 的结果全是静态的，`tensor.dim` 自己的 fold 会先执行；实测在**没有实现接口**的 starter 上跑同一个 pass，它照样输出 `%c2/%c4`——fold 抢先，pattern 根本没机会查询接口。这就是「有消费者 ≠ 可观测」：pass 能跑通，不能证明你的接口被调用。

所以验收要直接调用接口。我们写一个几十行的测试 pass：

```console
$ $Q -qtx-test-reify "$LAB/qtx/test/Transforms/reify.mlir"   # 节选
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    return %c2, %c4 : index, index
```

---

## C.3 分步实作（5 步）

### 第 0 步：基线

按 C.1.1 挖空、构建、跑 `check-qtx`，确认 4/5 且失败的是 `fold.mlir`。不要在这一步补测试文件；先让「失败」成为可复现的起点。

### 第 1 步：A1，dequantize 常量折叠

在 `DequantizeOp::fold` 里：拿 operand 的 `DenseElementsAttr`；对每个 stored 值调用已有的 `toRealValue(stored, inputType)`；把 `double` 收窄成 `float` 后填 `DenseElementsAttr`。空 tensor 直接 `return {}`。构建后跑：

```console
$ $Q -canonicalize "$LAB/demo/a.mlir" | sed -n '/dequantize_constant/,/}/p'
  func.func @dequantize_constant() -> tensor<4xf32> {
    %cst = arith.constant dense<[0.000000e+00, 5.000000e-01, -5.000000e-01, 1.500000e+00]> : tensor<4xf32>
    return %cst : tensor<4xf32>
  }
```

### 第 2 步：A2，同类型 requantize 恒等

只比较 `getInput().getType()` 与 `getResult().getType()`。为什么 sound：相同 qparams 下，stored 值先乘 scale 再除同一个 scale，中间用 `f64`，误差远小于 0.5，重新 round 必然回到原整数；没有 clamp 发生（源值本来就在范围内）。类型不同则一定可能发生舍入或饱和，必须保留。

验证负控：`@requantize_different`（`si8/0.5/0` → `si8/0.25/-3`）仍在：

```console
$ $Q -canonicalize "$LAB/demo/a.mlir" | grep -c qtx.requantize
1
```

### 第 3 步：B，zero-point pattern

先在 `QtxOps.td` 的 `Qtx_AddOp` 里加 `let hasCanonicalizer = 1;`，再写 pattern。两个位置都要匹配，且「零」用 `isZeroPointConstant` 判断。测试要覆盖 `dense<7>`（zp=7，是零）与 `dense<8>`（不是零）两种。

```console
$ $Q -canonicalize "$LAB/qtx/test/Transforms/canonicalize.mlir"   # 节选
  func.func @add_zero_rhs(%arg0: ...) -> ... {
    return %arg0 : ...
  }
  func.func @add_zero_lhs(%arg0: ...) -> ... {
    return %arg0 : ...
  }
  func.func @add_nonzero(%arg0: ...) -> ... {
    %0 = qtx.constant dense<8> : ...
    %1 = qtx.add %arg0, %0 : ...
```

### 第 4 步：C，reify + 测试 pass

`.td` 的接口声明必须带方法名列表 `["reifyResultShapes"]`；只写接口名在 24.0 只生成 `using`，不生成你要定义的成员声明（见 C.5 第 1 条的真实编译错误）。实现体按 `resultType.getShape()` 造 `arith.constant ... : index`。

测试 pass 放在 `tools/qtx-opt/qtx-opt.cpp`，注册名 `-qtx-test-reify`。它 walk 出所有 `qtx.dequantize`，**先 `setInsertionPoint` 再调 `reifyResultShapes`**，然后用结果替换每个 `tensor.dim`。

```console
$ $Q -qtx-test-reify "$LAB/qtx/test/Transforms/reify.mlir" | grep -E "constant [24]|return"
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    return %c2, %c4 : index, index
```

### 第 5 步：全量验收

```console
$ ninja -C "$LAB/qtx/build" check-qtx 2>&1 | tail -2
Total Discovered Tests: 7
  Passed: 7 (100.00%)

$ $Q -canonicalize="test-convergence" "$LAB/qtx/test/Transforms/canonicalize.mlir" >/dev/null
$ echo $?
0
```

---

## C.4 参考解答

以下代码在 `/tmp/mlir-de-w12/qtx` 实际编译并运行；输出是粘贴的。你可以照着写，但建议先自己卡一次再看。

<details>
<summary><b>A. 两个 fold（完整代码）</b></summary>

```cpp
// lib/IR/QtxOps.cpp，替换原来的 DequantizeOp::fold
OpFoldResult DequantizeOp::fold(FoldAdaptor /*adaptor*/) {
  auto inputType = cast<QTensorType>(getInput().getType());
  auto resultType = cast<RankedTensorType>(getResult().getType());
  DenseElementsAttr dense = getConstantDenseValue(getInput());
  if (!dense || dense.getNumElements() == 0)
    return {};

  auto storage = inputType.getStorageIntegerType();
  SmallVector<APFloat> values;
  values.reserve(dense.getNumElements());
  for (const APInt &stored : dense.getValues<APInt>()) {
    double real = toRealValue(getStoredValue(stored, storage), inputType);
    values.push_back(APFloat(static_cast<float>(real)));
  }
  return DenseElementsAttr::get(resultType, values);
}

// 替换原来的 RequantizeOp::fold
OpFoldResult RequantizeOp::fold(FoldAdaptor /*adaptor*/) {
  // Requantizing to identical parameters performs no rounding at all.
  if (getInput().getType() == getResult().getType())
    return getInput();
  return {};
}
```

`hasFolder = 1` 不变。`DequantizeOp::fold` 返回 `DenseElementsAttr`，folder 会把它物化成一个 `arith.constant`；`RequantizeOp::fold` 返回 operand 的 `Value`，直接替换 use。

对应的 `fold.mlir` 断言（课程已有，`test/Transforms/fold.mlir`）：`@round_nearest_even`、`@saturate`、`@requantize_same` 都要求 `CHECK-NOT: qtx.`。补完后这三个用例从失败转为通过。

**A3 的答案要点**：合法的是「常量输入时把两 op 合起来算出一个新常量」；不合法的是「把 `dequantize(quantize(x))` 折成 `x`」。前者只对常量成立，后者对任意 SSA 值声称无损，而 `quantize` 同时做舍入与饱和。反例：`0.3 -> 0.5`（舍入）、`200 -> 127`（饱和）。

</details>

<details>
<summary><b>B. canonicalization pattern（.td + .cpp + 测试）</b></summary>

```tablegen
// include/qtx/IR/QtxOps.td，Qtx_AddOp 内
  let hasVerifier = 1;
  let hasFolder = 1;
  let hasCanonicalizer = 1;
```

```cpp
// lib/IR/QtxOps.cpp，放在 AddOp::inferReturnTypes 之后
namespace {
/// `qtx.add(x, zero)` and `qtx.add(zero, x)` are the identity, where `zero` is a
/// `qtx.constant` whose stored values all equal the type's zero point.
struct AddZeroPointPattern : OpRewritePattern<AddOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(AddOp op,
                                PatternRewriter &rewriter) const override {
    if (isZeroPointConstant(op.getLhs())) {
      rewriter.replaceOp(op, op.getRhs());
      return success();
    }
    if (isZeroPointConstant(op.getRhs())) {
      rewriter.replaceOp(op, op.getLhs());
      return success();
    }
    return failure();
  }
};
} // namespace

void AddOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                        MLIRContext *context) {
  patterns.add<AddZeroPointPattern>(context);
}
```

`OpRewritePattern`/`RewritePatternSet` 由 `QtxOps.h` 间接带入；若你的 include 更窄，显式加 `#include "mlir/IR/PatternMatch.h"`。

测试文件 `test/Transforms/canonicalize.mlir`（完整）：

```mlir
// RUN: qtx-opt -canonicalize="test-convergence" %s | FileCheck %s

// CHECK-LABEL: func.func @add_zero_rhs
// CHECK-NOT: qtx.add
// CHECK: return %arg0
func.func @add_zero_rhs(%x: !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>) -> !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32> {
  %zero = qtx.constant dense<7> : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
  %a = qtx.add %x, %zero : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>, !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32> -> !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
  return %a : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
}

// CHECK-LABEL: func.func @add_zero_lhs
// CHECK-NOT: qtx.add
// CHECK: return %arg0
func.func @add_zero_lhs(%x: !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>) -> !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32> {
  %zero = qtx.constant dense<7> : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
  %a = qtx.add %zero, %x : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>, !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32> -> !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
  return %a : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
}

// CHECK-LABEL: func.func @add_nonzero
// CHECK: qtx.add
func.func @add_nonzero(%x: !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>) -> !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32> {
  %one = qtx.constant dense<8> : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
  %a = qtx.add %x, %one : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>, !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32> -> !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
  return %a : !qtx.qtensor<4xsi8, 0.5 : f32, 7 : i32>
}
```

**B2 的答案要点**：benefit 默认 1，只影响 pattern 的尝试顺序（`PatternMatch.h:322`、`PatternApplicator.cpp:106-108`）；收敛靠「替换成一个 operand」使 op 数严格下降，而不是靠 benefit。参考实现写成 fold 更合适：规则只返回已有 operand，不需要新建 op，而且 fold 在 pattern 之前执行，路径更短。本练习把 fold 挖空，是为了让 pattern 真的被调用到。

</details>

<details>
<summary><b>C. reify 接口 + 测试 pass + verifier 测试</b></summary>

```tablegen
// include/qtx/IR/QtxOps.td
def Qtx_DequantizeOp : Qtx_Op<"dequantize", [Pure,
    DeclareOpInterfaceMethods<InferTypeOpInterface>,
    DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface,
                              ["reifyResultShapes"]>]> {
```

```cpp
// lib/IR/QtxOps.cpp
LogicalResult DequantizeOp::reifyResultShapes(
    OpBuilder &builder, ReifiedRankedShapedTypeDims &reifiedReturnShapes) {
  auto resultType = cast<RankedTensorType>(getResult().getType());
  reifiedReturnShapes.resize(1);
  reifiedReturnShapes[0].reserve(resultType.getRank());
  // v0.1 only allows static shapes, so every dimension is a constant.
  for (int64_t dim : resultType.getShape())
    reifiedReturnShapes[0].push_back(
        arith::ConstantIndexOp::create(builder, getLoc(), dim).getResult());
  return success();
}
```

测试 pass（`tools/qtx-opt/qtx-opt.cpp`，节选核心；需要 `mlir/Dialect/{Arith,Func,Tensor}/IR/*.h`、`mlir/Pass/Pass.h`、`qtx/IR/QtxOps.h`；`main` 里加 `mlir::PassRegistration<QtxTestReifyPass>();`）：

```cpp
struct QtxTestReifyPass
    : public mlir::PassWrapper<QtxTestReifyPass,
                               mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(QtxTestReifyPass)
  mlir::StringRef getArgument() const final { return "qtx-test-reify"; }
  mlir::StringRef getDescription() const final {
    return "Reify qtx.dequantize result dims";
  }

  void runOnOperation() override {
    mlir::func::FuncOp function = getOperation();
    mlir::IRRewriter rewriter(function.getContext());
    llvm::SmallVector<mlir::qtx::DequantizeOp> dequantizes;
    function.walk([&](mlir::qtx::DequantizeOp op) { dequantizes.push_back(op); });

    for (mlir::qtx::DequantizeOp dequantize : dequantizes) {
      rewriter.setInsertionPoint(dequantize);
      mlir::ReifiedRankedShapedTypeDims reified;
      if (mlir::failed(dequantize.reifyResultShapes(rewriter, reified)) ||
          reified.size() != 1) {
        dequantize.emitError("failed to reify result shape");
        signalPassFailure();
        return;
      }
      llvm::SmallVector<mlir::tensor::DimOp> dims;
      for (mlir::Operation *user : dequantize->getUsers())
        if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user))
          dims.push_back(dim);
      for (mlir::tensor::DimOp dim : dims) {
        std::optional<int64_t> index = dim.getConstantIndex();
        if (!index || *index >= static_cast<int64_t>(reified[0].size()))
          continue;
        mlir::Value replacement = mlir::cast<mlir::Value>(reified[0][*index]);
        rewriter.replaceOp(dim, replacement);
      }
    }
  }
};
```

（`reifyResultShapes` 的契约允许返回 `Attribute`；本实现只产出 `Value`，所以消费者直接 `cast<Value>`。写通用消费者时两个分支都要处理。）

测试 `test/Transforms/reify.mlir`：

```mlir
// RUN: qtx-opt -qtx-test-reify %s | FileCheck %s

// CHECK-LABEL: func.func @dim_of_dequantize
// CHECK-NOT: tensor.dim
// CHECK-DAG: %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[C4:.*]] = arith.constant 4 : index
// CHECK: return %[[C2]], %[[C4]] : index, index
func.func @dim_of_dequantize(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) -> (index, index) {
  %f = qtx.dequantize %q : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> tensor<2x4xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %f, %c0 : tensor<2x4xf32>
  %d1 = tensor.dim %f, %c1 : tensor<2x4xf32>
  return %d0, %d1 : index, index
}
```

verifier 侧只需要守住 reify 的前提：结果必须是静态 ranked。`DequantizeOp::verify`（`QtxOps.cpp:383`）已经这么做；补一条负控到 `test/IR/verify-errors.mlir`：

```mlir
func.func @dequantize_dynamic_result(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) {
  // expected-error @+1 {{'qtx.dequantize' op result must be a ranked tensor with a static shape}}
  %0 = qtx.dequantize %q : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> tensor<?x4xf32>
  return
}
```

**C2 的答案要点**：`BufferizableOpInterface` 要求 `qtx` 值能映射到 `memref`，但 qtensor 没有 layout/address space，scale 与 zero point 也不在元素类型里；实现它要么造 side table，要么把语义复制进 bufferization 分析，正确性成本远高于先降到 `linalg` 再 bufferize。`TilingInterface` 对 `matmul` 更危险：结果在最后饱和回 `si8`，部分和不能提前饱和，直接 tiling 会改变数值；要支持就得引入一个未饱和的 `i32` 累加 op，等于重做 `linalg.matmul` 的契约。

</details>

<details>
<summary><b>D. 关键真实输出</b></summary>

```console
$ $Q -canonicalize "$LAB/demo/a.mlir"   # 节选
  func.func @dequantize_constant() -> tensor<4xf32> {
    %cst = arith.constant dense<[0.000000e+00, 5.000000e-01, -5.000000e-01, 1.500000e+00]> : tensor<4xf32>
    return %cst : tensor<4xf32>
  }
  func.func @requantize_different(%arg0: !qtx.qtensor<4xsi8, 5.000000e-01 : f32, 0 : i32>) -> !qtx.qtensor<4xsi8, 2.500000e-01 : f32, -3 : i32> {
    %0 = qtx.requantize %arg0 : !qtx.qtensor<4xsi8, 5.000000e-01 : f32, 0 : i32> -> !qtx.qtensor<4xsi8, 2.500000e-01 : f32, -3 : i32>
    return %0 : !qtx.qtensor<4xsi8, 2.500000e-01 : f32, -3 : i32>
  }
  func.func @no_unsound_fold(%arg0: tensor<1xf32>) -> tensor<1xf32> {
    %0 = qtx.quantize %arg0 : tensor<1xf32> -> !qtx.qtensor<1xsi8, 5.000000e-01 : f32, 0 : i32>
    %1 = qtx.dequantize %0 : !qtx.qtensor<1xsi8, 5.000000e-01 : f32, 0 : i32> -> tensor<1xf32>
    return %1 : tensor<1xf32>
  }
}

$ $Q "$LAB/demo/bad.mlir"
bad.mlir:2:8: error: 'qtx.dequantize' op result must be a ranked tensor with a static shape
  %0 = qtx.dequantize %q : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> tensor<?x4xf32>
       ^
```

</details>

---

## C.5 卡点提示（5 条，均来自实测）

1. **`DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface>` 不带方法名不生成声明。** 24.0 的接口方法有默认实现（返回 `failure()`），tablegen 只生成 `using Trait::reifyResultShapes;`。你写的 `DequantizeOp::reifyResultShapes` 会得到：
   `error: no declaration matches 'llvm::LogicalResult mlir::qtx::DequantizeOp::reifyResultShapes(...)'`。加上 `["reifyResultShapes"]` 即可。
2. **fold 会挡住 pattern。** 若忘了挖空 `AddOp::fold`，`@add_zero_rhs` 仍然通过，但 `-debug-only=greedy-rewriter` 显示 `operation was folded`，你的 pattern 一次都没跑。验收时不能只看输出，要看谁执行的。
3. **`push_back` 不能直接塞 op。** `reifiedReturnShapes[0].push_back(arith::ConstantIndexOp::create(...))` 报 `cannot convert 'mlir::arith::ConstantIndexOp' to 'mlir::OpFoldResult'`；取 `.getResult()`。
4. **测试 pass 忘了设 insertion point。** 用没有插入点的 `IRRewriter` 调 reify，常量会变成未链接的 op，随后 `return` 报 `error: operation's operand is unlinked`。在调用前 `rewriter.setInsertionPoint(dequantize)`。
5. **zero point 不是字面量 0。** zp=7 时 `dense<0>` 表示实数 -3.5，不是零；`isZeroPointConstant` 比较的是 `(stored - zp)`。用 `dense<0>` 写测试会把一个有语义的加法折掉。

---

## C.6 加分挑战

1. **bytecode 往返**：给补完的方言加一条 lit：
   `// RUN: qtx-opt --emit-bytecode %s | qtx-opt -canonicalize | FileCheck %s`。先用 `qtx-opt --emit-bytecode a.mlir -o /tmp/a.mlirbc` 确认能写盘，再读回；重点检查 `qtx.qtensor` 的参数与 `#qtx.round` 枚举是否原样保留。
2. **external model**：不修改 `QtxOps.td`，用 `InferTypeOpInterface::ExternalModel` 给一个**新** op（例如 `qtx.scale`）挂上类型推断，并在 `QtxDialect::initialize()` 里 `addOperations<...>()` 后 `attachInterface`。这能让你体会「接口可以不写在 op 定义里」。
3. **更强的 B**：把 `qtx.add(add(x, c1), c2)` 规范化为 `qtx.add(x, c1+c2)`（stored 域 wrap 加法，逐个 `APInt` 相加）。注意这需要新建 `qtx.constant`，因此必须是 pattern 而不是 fold；同时说明为什么它不会与现有的 zero pattern 互相循环。

---

## 本章重点整理

- `OpFoldResult` 只能返回已有 `Value` 或 `Attribute`；需要新建 op、改多结果、看穿多级链时用 `OpRewritePattern`。
- 驱动先 fold 后 pattern（`GreedyPatternRewriteDriver.cpp:883-885`），所以同一条规则两处都写时，pattern 可能永远不执行。
- benefit 默认 1，只排序不保收敛；收敛来自「每次改写严格减少 op 数」，`maxIterations` 与 `test-convergence` 是兜底与检测。
- `dequantize(quantize(x)) -> x` 不合法，因为 quantize 有舍入与饱和；常量输入可以折成**新常量**，但不是 `x`。
- `ReifyRankedShapedTypeOpInterface` 返回每维的 `OpFoldResult`；静态 shape 下上游消费者的调用会被 `tensor.dim` 的 fold 抢先，验收要自己造可观测的消费者。
- 不该实现的接口也有成本：Bufferizable 要处理 memref/layout/side table，Tiling 要处理未饱和累加；两者都会把 `linalg` 的契约复制一遍。

## 自我检核

- [ ] 我能说出 fold 与 pattern 各自能做什么、不能做什么，并各举一个 qtx 例子。
- [ ] 我能用 `-debug-only=greedy-rewriter` 证明某条规则是 fold 还是 pattern 执行的。
- [ ] 我能解释 `dequantize(quantize(%x))` 的两个反例（舍入、饱和），且知道常量链为什么可以折。
- [ ] 我能写出 `AddZeroPointPattern` 并说明它为什么一定终止。
- [ ] 我知道 `DeclareOpInterfaceMethods<...>` 何时需要显式方法名列表，并能复现错误。
- [ ] 我能写出 `reifyResultShapes`，并说明为什么它依赖「结果静态」这个 verifier 不变量。
- [ ] 我能各用一句话说明不实现 Bufferizable/Tiling 的技术代价。

## 延伸阅读

- **[Pattern Rewriting](https://mlir.llvm.org/docs/PatternRewriter/)**：`RewritePattern`、benefit、greedy driver 的官方说明；重点读 “Greedy Pattern Rewriting” 与 “Folders” 两节，对照本章 C.2.3。
- **[Interfaces](https://mlir.llvm.org/docs/Interfaces/)**：op interface 的声明、默认实现与 external model；读完再看 `InferTypeOpInterface.td:354` 的 reify 契约。
- **[Bufferization](https://mlir.llvm.org/docs/Bufferization/)**：one-shot bufferization 的分析与接口要求；用来判断 `qtx` 为什么应先降 `linalg`。
- **`mlir/include/mlir/Interfaces/TilingInterface.td:19`**：tiling 的四个核心方法；对照 C.4 里 matmul 饱和的取舍。
- **`mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp:818`**：`processWorklist`，看 fold、pattern、dead-op 消除的真实顺序。
- **[MLIR: A New Approach to IR (arXiv:2002.11054)](https://arxiv.org/abs/2002.11054)**：多级 IR 与 dialect 生态的设计背景；本章的 fold/interface 都属于它说的 “progressive lowering” 基础设施。

→ 下一章：[Ch 20 — DialectConversion 源码与 legality](./20-dialect-conversion.md)
