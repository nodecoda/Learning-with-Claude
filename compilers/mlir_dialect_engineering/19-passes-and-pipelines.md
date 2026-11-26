# Ch 19 — 自定义 Pass、pipeline 与 analysis

> **目标**：把「写一个 pass」升级为「交付一个可调度、可组合、可诊断的编译阶段」。读完你要能说清 `OperationPass`/`InterfacePass`/`PassWrapper` 的关系、`getDependentDialects` 为什么不是可选项、pipeline 文本语法与锚点规则、analysis 的缓存/失效/保留，以及 `PassInstrumentation` 能给你哪些可观测性。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，LLVM/MLIR `24.0.0git`，assertions ON。参考实现 `QTX=/tmp/qtx-build/bin/qtx-opt`；实验在 `/tmp/mlir-de-w7/`。
>
> **前置**：Ch 8（安全修改 IR）、Ch 17（canonicalize/CSE 的行为）、Ch 20 会展开 conversion 的 legality；本章只取 qtx 的 conversion pass 作为「真实 pass」样本。

## 为什么需要这个

方言交付的最后一步不是「op 能 parse」，而是「能进入 pipeline」：

- 一个 pass 只有在 `PassManager` 里被正确锚定，才会在正确的 IR 层运行。
- 一个 pass 只有声明了 dependent dialects，才能在创建新 op 时不崩。
- 一个 pass 只有正确处理 analysis 的失效/保留，才不会让后续 pass 读到过期信息。
- 一个 pass 只有注册了 argument，才能被 `--pass-pipeline` 和 `-mlir-opt` 调度。

qtx 的 `-convert-qtx-to-linalg` 是一个很好的样本：它同时涉及「模块级 pass」「dependent dialects」「conversion legality」「analysis 无关但 verifier 有关」四件事。本章会用它跑通真实的 pipeline，并故意构造三类失败：锚点写错、dependent dialects 缺失、非法 IR 未 signal failure。

## 先建立直觉

PassManager 是一棵树，不是一条链：

```text
PassManager (builtin.module)
├── convert-qtx-to-linalg          ← OperationPass<ModuleOp>
└── func.func pipeline             ← OpPassManager anchored on func.func
    ├── canonicalize
    └── cse
```

文本形式就是这棵树：

```text
builtin.module(convert-qtx-to-linalg, func.func(canonicalize,cse))
```

三条规则先记住：

1. **锚点必须匹配 pass 的 IR unit**。`OperationPass<ModuleOp>` 只能挂在 `builtin.module` 下；挂到 `func.func` 会在构造 pipeline 时直接报错。
2. **嵌套 pass 只对自己的锚点 op 负责**。`func.func(cse)` 只能改当前函数体，不能改兄弟函数或父 module。
3. **pass 之间通过 IR 和 analysis 交互，不通过 C++ 全局变量**。analysis 默认全部失效，除非你显式 preserve。

一个 pass 的生命周期：

```text
parse pipeline → 构造 Pass 对象 → initialize(context) 一次
   → 对每个匹配的 op：runOnOperation()
   → 每个 pass 后 verifier（默认开启；pass 声称 preserved all 时跳过）
   → analysis 失效/保留结算
```

`initialize` 只跑一次（适合编译 PDL pattern），`runOnOperation` 每个 op 跑一次。把「只做一次」的昂贵初始化放进 `runOnOperation`，会在多函数模块上重复付出。

## 底层机制

### 3.1 Pass 类层次：从 `Pass` 到 `PassWrapper`

- `Pass`（`mlir/include/mlir/Pass/Pass.h:52`）：所有 pass 的基类，提供 `getTypeID`、`getName`、`getArgument`、`getDescription`、`getDependentDialects`、`getAnalysis`、`markAllAnalysesPreserved` 等。
- `OperationPass<OpT>`（`:367`）：锚定到具体 op 类型的 pass；`getOperation()` 返回 `OpT`，`canScheduleOn` 要求 op 名完全匹配。
- `OperationPass<void>`（`:412`）：op-agnostic pass，可以挂在任何合法锚点上。
- `InterfacePass<InterfaceT>`（`:443`）：锚定到「实现了某接口的 op」，`canScheduleOn` 用 `isa<InterfaceT>` 判断。
- `PassWrapper<PassT, BaseT>`（`:470`）：CRTP 包装，生成 `getName()`、`clonePass()` 和 `classof()`；它要求派生类用 `TypeID` 标识自己。

qtx 的 conversion pass 是最小真实样本（`qtx/lib/Conversion/QtxToLinalg.cpp:501`）：

```cpp
class ConvertQtxToLinalgPass
    : public PassWrapper<ConvertQtxToLinalgPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertQtxToLinalgPass)

  StringRef getArgument() const final { return "convert-qtx-to-linalg"; }
  StringRef getDescription() const final {
    return "Lower qtx operations to linalg and arith";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, linalg::LinalgDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override;
};
```

四个要素构成一个完整样本（其中 `TypeID` 与 `getArgument` 是硬要求；`getDescription` 有默认空串，但为空会让 `--help` 不可读）：

- `MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID`（`:504`）：给 `PassWrapper` 的 `TypeID` 一个定义；没有它，`classof`/`clonePass` 链接失败或行为不确定。
- `getArgument`（`:506`）：CLI 名字；没有它就不能用 `--convert-qtx-to-linalg`。
- `getDescription`（`:507`）：`--help` 里的说明。
- `getDependentDialects`（`:511`）：见 3.2。

### 3.2 注册与 dependent dialects

注册靠 `PassRegistration`（`mlir/include/mlir/Pass/PassRegistry.h:155`）。qtx 在 `QtxToLinalg.cpp:553`：

```cpp
void registerQtxToLinalgPass() {
  static PassRegistration<ConvertQtxToLinalgPass> registration;
}
```

`qtx-opt` 在 `main` 里显式调用它（`qtx/tools/qtx-opt/qtx-opt.cpp:17-18`）：

```cpp
mlir::registerAllPasses();
mlir::qtx::registerQtxToLinalgPass();
```

注册之后，`--help` 里就能看到（实测）：

```text
      --convert-qtx-to-linalg                                -   Lower qtx operations to linalg and arith
```

`getDependentDialects` 的作用在 `mlir/docs/PassManagement.md:184` 写得很清楚：**方言必须在 MLIRContext 中加载后，才能创建它的 op/type/attr；而且必须在多线程 pipeline 开始前加载**。这不是「可选优化」，是正确性要求。

qtx 的 pass 会创建 `arith`、`linalg`、`tensor` 的 op，所以声明这三个（`QtxToLinalg.cpp:511`）。我们复制了一份源码，删掉整个 `getDependentDialects`（`/tmp/mlir-de-w7/qtx-nodep-v2-build/bin/qtx-opt`），对 `/tmp/qtx-a.mlir` 跑 conversion：

```text
LLVM ERROR: tensor.empty created with unregistered dialect. If this is intended, please call allowUnregisteredDialects() on the MLIRContext, or use -allow-unregistered-dialect with the MLIR tool used.
```

（首行；后面是 LLVM 的 crash backtrace 与 `PLEASE submit a bug report`。）

注意 `qtx-opt` 的 registry 里注册了所有 dialect（`registerAllDialects(registry)`，`qtx-opt.cpp:23`），但**注册 ≠ 加载**。没有 `getDependentDialects`，`tensor` dialect 在创建 `tensor.empty` 时仍然没有加载，直接 abort。这个实验也解释了为什么「在本地能跑、换一个 driver 就崩」：不同 driver 的预加载集合不同。

### 3.3 `OpPassManager`、pipeline 文本与锚点

`OpPassManager` 是「锚定到某个 op 的 pass 集合」（`mlir/include/mlir/Pass/PassManager.h:46`）。关键 API：

- `nest<OpT>()` / `nest(name)`（`:94`）：创建嵌套 manager。
- `addPass(std::unique_ptr<Pass>)`（`:107`）：加入一个 pass；pass 的锚点必须与当前 manager 匹配。
- `addNestedPass<OpT>(...)`（`:115`）：等价于 `nest<OpT>().addPass(...)`。
- `PassManager::run(Operation*)`（`:256`）：在指定 op 上跑整棵树。

文本语法（`PassManagement.md:723`）：

```ebnf
pipeline          ::= op-anchor `(` pipeline-element (`,` pipeline-element)* `)`
pipeline-element  ::= pipeline | (pass-name | pass-pipeline-name) options?
options           ::= '{' (key ('=' value)?)+ '}'
```

`op-anchor` 可以是具体 op（`builtin.module`、`func.func`）或 `any`。两种写法等价：

```bash
$QTX --convert-qtx-to-linalg /tmp/qtx-a.mlir
$QTX --pass-pipeline='builtin.module(convert-qtx-to-linalg)' /tmp/qtx-a.mlir
```

锚点写错时，错误发生在 **pipeline 构造阶段**，不是 pass 运行阶段。实测：

```bash
$QTX --pass-pipeline='func.func(convert-qtx-to-linalg)' /tmp/qtx-a.mlir
```

```text
<unknown>:0: error: Can't add pass 'mlir::qtx::{anonymous}::ConvertQtxToLinalgPass' restricted to 'builtin.module' on a PassManager intended to run on 'func.func', did you intend to nest?
failed to add `convert-qtx-to-linalg` with options ``
```

这条错误值得记住：它说明 pass 的 `OperationPass<ModuleOp>` 类型在调度层是硬约束，不是文档建议。

嵌套的正确用法：

```bash
$QTX --pass-pipeline='builtin.module(func.func(canonicalize,cse))' /tmp/mlir-de-w7/cse_qtx.mlir
```

输出会把两个 `qtx.quantize` 合并成一个（见 4.6）。这里 `canonicalize`/`cse` 是 op-agnostic 的 `OperationPass<void>`，所以能挂在 `func.func` 下；`convert-qtx-to-linalg` 是 `OperationPass<ModuleOp>`，只能挂在 `builtin.module` 下。

### 3.4 analysis：`getAnalysis`、失效与保留

Analysis 是「按 op 懒计算、缓存、默认失效」的对象（`PassManagement.md:214`）。`OperationPass` 提供：

- `getAnalysis<AnalysisT>()`（`Pass.h:230`）：当前 op 的分析，没有就构造。
- `getCachedAnalysis<AnalysisT>()`（`Pass.h:243`）：只在已缓存时返回。
- `getCachedParentAnalysis` / `getChildAnalysis`（`Pass.h:265` 起）：跨层查询。
- `markAllAnalysesPreserved()`（`Pass.h:249`）、`markAnalysesPreserved<T...>()`（`Pass.h:255`）。

规则是**默认全部失效**（`PassManagement.md:301`）：一个 pass 跑完，所有 analysis 都被认为可能过期，除非显式 preserve。实现上，`AnalysisManager::invalidate` 会遍历缓存并调用每个 analysis 的 `invalidate(pa)`（`mlir/include/mlir/Pass/AnalysisManager.h:184`）；analysis 可以实现 `isInvalidated(const PreservedAnalyses&)` 做更细的判断。

两个真实例子：

- `CSE` 取 `DominanceInfo`（`mlir/lib/Transforms/CSE.cpp:37`），改动 IR 后只 preserve `DominanceInfo, PostDominanceInfo`（`CSE.cpp:56`），因为它只删 op、不移动 block，支配树结构不变。
- `Canonicalizer` 在 `changed == false` 时 `markAllAnalysesPreserved()`（`mlir/lib/Transforms/Canonicalizer.cpp:94`），因为什么都没改。

`-mlir-timing` 能把 analysis 的计算暴露出来（实测，节选，省略每行前面的时间数字）：

```text
'func.func' Pipeline
  CanonicalizerPass
  CSEPass
    (A) DominanceInfo
```

`(A)` 就是 analysis 计算。`-mlir-pass-statistics` 则给出 CSE 的计数：

```text
CSEPass
  (S) 1 num-cse'd - Number of operations CSE'd
  (S) 0 num-dce'd - Number of operations DCE'd
```

这两个 flag 是排查「pass 到底做了什么」的第一手证据，比在 `runOnOperation` 里打日志更可靠。

### 3.5 `PassInstrumentation`：不改 pass 代码的观测点

`PassInstrumentation`（`mlir/include/mlir/Pass/PassInstrumentation.h:28`）提供：

| 钩子 | 行号 | 时机 |
|---|---|---|
| `runBeforePipeline` | `:55` | pipeline 执行前 |
| `runAfterPipeline` | `:62` | pipeline 执行后（成功或失败） |
| `runBeforePass` | `:68` | 单个 pass 前 |
| `runAfterPass` | `:73` | 单个 pass 成功后 |
| `runAfterPassFailed` | `:79` | 单个 pass 失败后 |
| `runBeforeAnalysis` | `:84` | analysis 计算前 |
| `runAfterAnalysis` | `:89` | analysis 计算后 |

通过 `PassManager::addInstrumentation`（`PassManager.h:285`）注册。MLIR 自带的 `-mlir-print-ir-after-all`、`-mlir-print-ir-after-change`、`-mlir-timing`、`-mlir-pass-statistics` 都是基于这套钩子实现的。

实测 `-mlir-print-ir-after-all -mlir-print-ir-after-change`：

```text
// -----// IR Dump After CSEPass: cse //----- //
module {
  func.func @dup(...) {
    %0 = qtx.quantize %arg0 : ...
    return %0, %0 : ...
  }
}
```

注意 `-mlir-print-ir-after-change` 只在 IR 真的变化时打印；如果 pass 没改 IR，不会出现这段。调试 pipeline 时，这两个 flag 一起用，可以快速区分「pass 没跑」和「pass 跑了但没改」。

Instrumentation 的线程语义也要注意（`PassManagement.md:1067`）：默认回调是串行的；如果多个 instrumentation 都要并发，必须全部 `isThreadSafe()` 返回 true，否则 instrumentor 会串行化整个回调序列。不要在回调里假设自己能并发访问外部状态。

### 3.6 qtx conversion pass 的解剖

`ConvertQtxToLinalgPass::runOnOperation`（`QtxToLinalg.cpp:519`）：

```cpp
MLIRContext *context = &getContext();
QtxToLinalgTypeConverter converter;

ConversionTarget target(*context);
target.addIllegalDialect<QtxDialect>();
target.addLegalDialect<arith::ArithDialect, linalg::LinalgDialect,
                       tensor::TensorDialect>();
target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
  return converter.isSignatureLegal(op.getFunctionType()) &&
         converter.isLegal(&op.getBody());
});
target.addDynamicallyLegalOp<func::ReturnOp>(
    [&](func::ReturnOp op) { return converter.isLegal(op); });

RewritePatternSet patterns(context);
patterns.add<ConstantOpLowering, QuantizeOpLowering, DequantizeOpLowering,
             AddOpLowering, RequantizeOpLowering, MatmulOpLowering>(converter,
                                                                   context);
populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                              converter);

if (failed(applyPartialConversion(getOperation(), target,
                                  std::move(patterns))))
  signalPassFailure();
```

几个设计点：

- **为什么是 `ModuleOp`**：它要重写 `func.func` 的签名（qtensor 出现在参数/返回值时），并保证所有函数一起合法化。`OperationPass<func::FuncOp>` 只能安全地改当前函数体，不能改调用者；跨函数的签名一致性需要模块级视角。
- **为什么 `func.func` 是 dynamically legal**：签名合法 + body 合法才合法；body 里的 qtx op 被 conversion 替换后，函数才真正合法。
- **为什么 `func.return` 也要 dynamic legality**：返回值类型可能从 qtensor 变成 tensor，需要 conversion 重写。
- **为什么 `signalPassFailure()`**：`applyPartialConversion` 失败时 IR 可能处于部分转换状态；不 signal 会让后续 pass 在非法 IR 上运行。`PassManagement.md:327` 说明了 pass failure 的语义：一旦 signal，pipeline 停止，`PassManager::run` 返回 failure。
- **type converter 的 identity fallback**（`QtxToLinalg.cpp:50`）：

  ```cpp
  addConversion([](Type type) -> Type { return type; });
  addConversion([](QTensorType type) -> Type {
    return RankedTensorType::get(type.getShape(), type.getStorageType());
  });
  ```

  没有第一行，`TypeConverter::isLegal(type)`（`mlir/lib/Transforms/Utils/DialectConversion.cpp:3690`，实现是 `convertType(type) == type`）对所有非 qtensor 类型都返回 false；`func.func` 的签名永远「不合法」，conversion 会在 `failed to legalize operation 'func.func'` 处失败。这是一个非常隐蔽的 conversion 坑：**type converter 必须为「不需要转换的类型」提供 identity 路径**。

### 3.7 为什么 pass 不能改「别层」IR

`Pass.h:356`、`:401`、`:432` 反复写了同一条约束：

```text
Operation passes must not:
  - modify any other operations within the parent region, as other threads
    may be manipulating them concurrently.
  - modify any state within the parent operation, this includes adding
    additional operations.
```

具体后果：

- 一个 `func.func` pass 修改兄弟函数，会和并行的兄弟 pass 竞争；即使没开线程，也会破坏 pass manager 对「每个 pass 只负责自己的 IR unit」的假设。
- 一个 `func.func` pass 往 module 里加函数，等于改了父 op 的状态；pass manager 可能在遍历函数列表，迭代器失效。
- 一个 `ModuleOp` pass 可以改所有嵌套函数，但仍然是单线程执行单元；它不能假设「其他 module pass 不会同时改同一个 module」。

qtx conversion 选择 `ModuleOp` 就是为了合法地做「跨函数」的签名重写。如果你只需要改函数体，应该用 `OperationPass<func::FuncOp>`，让 pass manager 并行调度；如果必须改模块级符号表，才升到 `ModuleOp`。

## 实测

以下命令中 `$QTX` 指 `/tmp/qtx-build/bin/qtx-opt`。

### 4.1 注册与帮助

```bash
$QTX --help | grep convert-qtx
```

```text
      --convert-qtx-to-linalg                                -   Lower qtx operations to linalg and arith
```

### 4.2 conversion 前后 + `-mlir-print-ir-after-all`

输入 `/tmp/qtx-a.mlir`：

```mlir
func.func @f(%f: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %q = qtx.quantize %f {round = #qtx.round<nearest_even>} : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> tensor<2x4xf32>
  return %d : tensor<2x4xf32>
}
```

```bash
$QTX --convert-qtx-to-linalg -mlir-print-ir-after-all /tmp/qtx-a.mlir
```

输出头部与节选（`...` 表示省略的后续 arith 指令）：

```text
// -----// IR Dump After mlir::qtx::{anonymous}::ConvertQtxToLinalgPass: convert-qtx-to-linalg //----- //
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
```

`qtx.quantize` 变成了 `linalg.generic` + `arith`，`qtx.dequantize` 变成第二个 `linalg.generic`。完整输出很长，这里只保留「pass 确实改了 IR」的关键证据：dump header 来自 instrumentation，`linalg.generic` 来自 conversion pattern。

### 4.3 pipeline 锚点：正确与错误

正确（显式锚定 module）：

```bash
$QTX --pass-pipeline='builtin.module(convert-qtx-to-linalg)' /tmp/qtx-a.mlir
```

退出码 0，输出同 4.2。

错误（锚定到 func）：

```bash
$QTX --pass-pipeline='func.func(convert-qtx-to-linalg)' /tmp/qtx-a.mlir
```

```text
<unknown>:0: error: Can't add pass 'mlir::qtx::{anonymous}::ConvertQtxToLinalgPass' restricted to 'builtin.module' on a PassManager intended to run on 'func.func', did you intend to nest?
failed to add `convert-qtx-to-linalg` with options ``
```

### 4.4 dependent dialects 缺失

```bash
/tmp/mlir-de-w7/qtx-nodep-v2-build/bin/qtx-opt --convert-qtx-to-linalg /tmp/qtx-a.mlir
```

```text
LLVM ERROR: tensor.empty created with unregistered dialect. If this is intended, please call allowUnregisteredDialects() on the MLIRContext, or use -allow-unregistered-dialect with the MLIR tool used.
```

（首行；后面是 LLVM 的 crash backtrace 与 `PLEASE submit a bug report`。）

### 4.5 analysis 与 pass 统计

```bash
$QTX --mlir-timing --pass-pipeline='builtin.module(func.func(canonicalize,cse))' /tmp/mlir-de-w7/cse_qtx.mlir
```

（节选，省略每行前面的时间数字。）

```text
'func.func' Pipeline
  CanonicalizerPass
  CSEPass
    (A) DominanceInfo
```

```bash
$QTX --cse -mlir-pass-statistics /tmp/mlir-de-w7/cse_qtx.mlir
```

```text
CSEPass
  (S) 1 num-cse'd - Number of operations CSE'd
  (S) 0 num-dce'd - Number of operations DCE'd
```

`(A)` 证明 `DominanceInfo` 是懒计算并按需缓存的；`num-cse'd = 1` 证明 CSE 真的合并了一个 op。两者都不需要改 pass 代码。

### 4.6 嵌套 pipeline 的实际效果

```bash
$QTX --pass-pipeline='builtin.module(func.func(canonicalize,cse))' /tmp/mlir-de-w7/cse_qtx.mlir
```

```mlir
// 节选：`...` 表示省略的类型
func.func @dup(%arg0: tensor<2x4xf32>) -> (...) {
  %0 = qtx.quantize %arg0 : tensor<2x4xf32> -> !qtx.qtensor<2x4xi8, 5.000000e-01 : f32, 0 : i32>
  return %0, %0 : ...
}
```

`canonicalize` 先跑（没有可折的），`cse` 后跑（合并两个 quantize）。如果把顺序反过来，CSE 先合并，canonicalize 再跑一次；结果相同，但 worklist 的规模不同。

## 踩雷集锦

1. **漏写 `getDependentDialects`**：创建未加载 dialect 的 op 时直接 `LLVM ERROR`（4.4），不是「pass 失败」，是进程 abort。注册到 `DialectRegistry` 不等于加载；`getDependentDialects` 才负责在 pass 运行前加载。
2. **pipeline 锚点与 pass 的 IR unit 不匹配**：构造期就报 `Can't add pass ... restricted to 'builtin.module' ... did you intend to nest?`（4.3）。`OperationPass<func::FuncOp>` 不能挂在 `builtin.module` 下直接跑（需要 `func.func(...)` 或 `addNestedPass`）。
3. **`func.func` pass 改兄弟函数/父 module**：违反 `Pass.h:401` 的并发约束；轻则 pass manager 迭代器失效，重则并行 pipeline 数据竞争。需要跨函数就升到 `ModuleOp`，或者用 analysis/外部数据结构传递信息。
4. **type converter 没有 identity fallback**：`isLegal(type)` 是 `convertType(type) == type`（`DialectConversion.cpp:3690`）；没有 `addConversion([](Type t){return t;})` 时，所有非目标类型都「不合法」，`func.func` 永远无法合法化（`QtxToLinalg.cpp:50` 是正确写法）。
5. **conversion 失败不 `signalPassFailure`**：IR 可能停在半转换状态，后续 pass 在非法 IR 上运行；默认 verifier 会在 pass 后抓到一部分，但不是所有（例如类型合法但语义错误的 IR）。
6. **错误地 preserve analysis**：默认全部失效是安全的；`markAllAnalysesPreserved()` 只在「确实没改 IR」时使用。改完 IR 还 preserve `DominanceInfo`，后续 CSE 会用过期的支配关系做合并，属于静默 miscompile。
7. **把昂贵初始化放进 `runOnOperation`**：`initialize(MLIRContext*)` 每个 pipeline 只跑一次（`PassManagement.md:195`）；PDL pattern 编译、大表构建应放这里，否则每个函数重复付一次成本。
8. **在 pass 里直接 `eraseOp` 锚点 op**：`getOperation()` 是 pass manager 正在调度的 op；删除/替换它会让后续回调失效。要替换锚点，应该在父层 pass 做，或用 `replaceOp` 并保证新 op 类型兼容。

## 对比与取舍

| 需求 | 选它 | 代价/边界 |
|---|---|---|
| 只改一个函数体 | `OperationPass<func::FuncOp>` | 不能改兄弟函数、父 module；可并行 |
| 改模块级符号/函数签名 | `OperationPass<ModuleOp>` | 单线程执行单元；能看到全部函数 |
| 对实现某接口的所有 op 生效 | `InterfacePass<InterfaceT>` | op 必须实现接口；锚点是接口而不是类型 |
| 不关心 op 类型 | `OperationPass<void>` | 需要自己检查 op 是否适用 |
| 快速验证 | CLI flags（`--canonicalize` 等） | 不能表达复杂嵌套/选项 |
| 可复现的完整流水线 | `--pass-pipeline` 文本 | 锚点/选项语法必须精确 |
| 观测 pass 行为 | `PassInstrumentation` + `-mlir-print-ir-*` | 回调有线程语义；输出可能很大 |
| 缓存跨 pass 信息 | analysis + `getAnalysis` | 默认失效；preserve 必须证明安全 |

analysis 的 preserve 取舍：

| 情况 | 做法 | 原因 |
|---|---|---|
| 完全没改 IR | `markAllAnalysesPreserved()` | 与 Canonicalizer 一致 |
| 只删 op、不移动 block | preserve `DominanceInfo`/`PostDominanceInfo` | 支配树结构不变（CSE 的做法） |
| 改了 CFG | 不要 preserve dominance | 支配关系可能变化 |
| 改了类型/签名 | 不要 preserve 依赖类型的 analysis | 缓存会过期 |

## 动手练习

1. 跑 `$QTX --help | grep convert-qtx`，确认注册名与描述来自 `getArgument`/`getDescription`。
2. 用 `--pass-pipeline='builtin.module(convert-qtx-to-linalg)'` 和 `--convert-qtx-to-linalg` 各跑一次，确认输出一致；再试 `func.func(...)`，记录错误。
3. 复制 qtx 源码到 `/tmp`，删掉 `getDependentDialects`，重新构建一个 `qtx-opt`，复现 4.4 的 abort；再把声明加回来，确认恢复。
4. 用 `-mlir-timing` 跑 `canonicalize,cse`，指出 `(A) DominanceInfo` 属于哪个 pass；再用 `-mlir-pass-statistics` 解释 `num-cse'd`。
5. 写一个 `OperationPass<func::FuncOp>` 的骨架（不要求接入构建），统计函数内 `qtx` op 数量，并在不改 IR 时 `markAllAnalysesPreserved()`；说明为什么不能在这个 pass 里改 `func.func` 的签名。
6. 设计一个 `ModuleOp` pass，把所有 `qtx.quantize` 的结果类型打印出来；解释它为什么必须锚定在 module，而不是 func。

## 本章重点整理

- `OperationPass<OpT>` 的锚点是硬约束；pipeline 构造期就会拒绝不匹配的锚点。
- `PassWrapper` + `MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID` + `getArgument` 是注册的最小集合。
- `getDependentDialects` 负责在 pass 运行前加载方言；注册 ≠ 加载，缺失会在创建 op 时 abort。
- `OpPassManager` 是树；文本语法 `anchor(pass, anchor(pass,...))` 与 `nest`/`addNestedPass` 一一对应。
- analysis 默认全部失效；`markAllAnalysesPreserved`/`markAnalysesPreserved` 只在能证明安全时使用。
- `PassInstrumentation` 提供 pass/analysis 前后的钩子；`-mlir-print-ir-after-all`、`-mlir-timing`、`-mlir-pass-statistics` 都基于它。
- qtx conversion 是 `ModuleOp` pass，因为它要跨函数重写签名；`signalPassFailure` 是 conversion 失败后的必要动作。
- type converter 的 identity fallback 是 conversion legality 的隐形前提。

## 自我检核

- [ ] 我能说出 `OperationPass<OpT>`、`OperationPass<void>`、`InterfacePass`、`PassWrapper` 的区别。
- [ ] 我知道 pass 注册的三个必要元素，并能解释 `MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID` 的作用。
- [ ] 我能解释「注册 dialect」与「加载 dialect」的区别，并复现缺失 `getDependentDialects` 的崩溃。
- [ ] 我能写出 `builtin.module(func.func(canonicalize,cse))` 的树形结构，并解释每个锚点。
- [ ] 我知道 analysis 默认失效，能说出 CSE 为什么只 preserve dominance。
- [ ] 我能用 `-mlir-timing` 找到 analysis 计算，用 `-mlir-pass-statistics` 找到 CSE 计数。
- [ ] 我能解释 qtx conversion 为什么必须是 `ModuleOp` pass。
- [ ] 我能说出 `func.func` pass 不能改兄弟函数/父 module 的两个后果。

## 延伸阅读

- **[Pass Management](https://mlir.llvm.org/docs/PassManagement/)**：pass 类型、pipeline 文本、analysis、instrumentation 的权威说明；重点读 `:184`（dependent dialects）、`:301`（preserving analyses）、`:723`（textual pipeline 的 EBNF）。
- **[Pattern Rewriting](https://mlir.llvm.org/docs/PatternRewriter/)**：pass 内部最常用的改写接口；和 Ch 17 连读。
- **[Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/)**：`ConversionTarget`、legality、type materialization；Ch 20 会展开 qtx conversion 的细节。
- **`mlir/include/mlir/Pass/Pass.h`**：`Pass`、`OperationPass`、`InterfacePass`、`PassWrapper` 的完整定义；重点看 `:356`/`:401`/`:432` 的「不能改别层 IR」约束。
- **`mlir/lib/Pass/Pass.cpp`**：analysis 失效（`:622`）与 verifier（`:642`）的真实调用链。
- **[MLIR: A New Approach to IR (arXiv:2002.11054)](https://arxiv.org/abs/2002.11054)**：多级 IR 与 pass pipeline 的设计背景。

→ 下一章：[练习 C — 语义、fold 与接口的综合练习](./practice-c-semantics.md)
