# Ch 18 — 用接口表达能力

> **目标**：把「我的 op 需要让哪些 pass 认识我」变成一张可执行的接口矩阵。读完你要能说清 `InferTypeOpInterface` 为什么不能依赖结果类型、`ReifyRankedShapedTypeOpInterface` 与动态 shape 的关系、`DestinationStyleOpInterface` 的 init 契约、`TilingInterface` 的 iteration domain 要填什么，以及 `BufferizableOpInterface` 为什么是这五个里代价最高的。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，LLVM/MLIR `24.0.0git`，assertions ON。参考实现 `QTX=/tmp/qtx-build/bin/qtx-opt`；实验在 `/tmp/mlir-de-w7/`。
>
> **前置**：Ch 12（interface 的生成与 external model）、Ch 14（qtx 的 ODS 定义）、Ch 16（effects）。本章讨论的是 **capability interface**：op 通过它向优化器声明「我能做什么」，而不是通过 trait 声明「我是什么」。

## 为什么需要这个

如果没有接口，每个 pass 都要 `isa<qtx::MatmulOp>`、`dyn_cast<qtx::AddOp>`，然后写一堆方言特有逻辑。MLIR 的做法是把能力抽成接口：

- `linalg.matmul` 不需要知道 `qtx` 存在，`tile_using_for` 只要求 op 实现 `TilingInterface`。
- `one-shot-bufferize` 不需要知道 `qtx` 存在，只要 op 实现 `BufferizableOpInterface` 并能给出别名关系。
- parser 不需要知道 `qtx.matmul` 的结果类型怎么算，只要它实现 `InferTypeOpInterface`。

但接口不是免费的。每实现一个接口，你就签了一份契约：

- `InferTypeOpInterface`：你承诺「只凭 operand/attr/region 就能算出结果类型」。
- `DestinationStyleOpInterface`：你承诺「第 i 个 tensor init 与第 i 个 tensor result 一一对应，类型相同」。
- `TilingInterface`：你承诺「给定 iteration space 的一个 tile，我能生成对应的 tiled implementation」。
- `BufferizableOpInterface`：你承诺「我知道每个 operand/result 在 buffer 世界里与谁别名、是否原地、是否需要拷贝」。

qtx 的 spec 已经做了第一层取舍：`quantize` 与 `requantize` **不**实现 `InferType`，因为 qparams 只存在于结果类型里；`dequantize`/`add`/`matmul` 实现；整个方言**不**实现 `BufferizableOpInterface`，先在 tensor 语义降到 `linalg`（`qtx-spec.md` 的非目标一节）。本章要把这些决定背后的「为什么」讲透。

## 先建立直觉

把五个接口按「回答什么问题」排成一条链：

```text
结果类型是什么？        InferTypeOpInterface
        │
        ▼
每个维度是多少？        ReifyRankedShapedTypeOpInterface
        │
        ▼
写到哪里？              DestinationStyleOpInterface（inits）
        │
        ▼
怎么切块？              TilingInterface（iteration domain + tiled impl）
        │
        ▼
怎么变成 buffer？       BufferizableOpInterface（别名 + 原地 + 拷贝）
```

越往下，契约越重、消费者越多、默认实现越少。用一张表先建立成本直觉：

| 接口 | 回答的问题 | 必需方法 | 主要消费者 | qtx 现状 |
|---|---|---|---|---|
| `InferTypeOpInterface` | 结果类型是什么 | `inferReturnTypes` | parser、builder、verifier | `dequantize`/`add`/`matmul` |
| `ReifyRankedShapedTypeOpInterface` | 每个结果维度是多少 | `reifyResultShapes` | `tensor.dim` 折叠、bufferization、shape reification | 未实现（静态 shape） |
| `DestinationStyleOpInterface` | 写到哪个 init | `getDpsInitsMutable` | tiling、bufferization、fusion | 未实现 |
| `TilingInterface` | 循环域与 tile 实现 | 4 个必需方法 | `tile_using_for`、fusion | 未实现 |
| `BufferizableOpInterface` | 别名/原地/拷贝 | 十几个方法 | one-shot bufferize | 明确不实现 |

一个关键区别：**trait 是静态事实，interface 是动态能力**。`Pure` 是 trait，编译期就能回答；`TilingInterface` 是 interface，pass 通过 `dyn_cast` 在运行时问「你这个 op 会不会 tiling」。接口可以有默认实现，也可以由 **external model** 在不改 op 类的情况下挂上去（3.6）。

## 底层机制

### 3.1 `InferTypeOpInterface`：为什么不能依赖结果类型

接口定义在 `mlir/include/mlir/Interfaces/InferTypeOpInterface.td:28`，核心方法 `inferReturnTypes` 在 `:52`。它的参数列表里**没有 result types**：

```cpp
static LogicalResult inferReturnTypes(
    MLIRContext *context, std::optional<Location> location,
    ValueRange operands, DictionaryAttr attributes,
    PropertyRef properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes);
```

原因不是风格，而是调用时机：parser 在还没构造出 result 的时候就要知道 result 类型；builder 在 `create` 之前要填 `resultTypes`；verifier 要在结果已经存在时**反推**并检查兼容性。如果 `inferReturnTypes` 依赖结果类型，就形成循环。

qtx 的三个实现：

- `dequantize`（`qtx/lib/IR/QtxOps.cpp:401`）：`shape` 来自 operand 的 `QTensorType`，元素类型固定 `f32`。
- `add`（`:448`）：结果类型就是 `lhs` 的类型（verifier 再保证三者完全相同）。
- `matmul`（`:541`）：shape 是 `{lhs.M, rhs.N}`，storage 取 `lhs`，scale 是 `lhs.scale * rhs.scale`，zp 固定 0。

`quantize` 和 `requantize` 没有实现，因为 qparams（scale/zero-point）只写在结果类型里，operand 里没有。硬要 infer 只能靠一个 attr 复制结果类型，那等于把结果类型编码进 attr，parser 仍然要先知道结果——没有意义。

`matmul` 的 parser 展示了 infer 的正确用法（`qtx/lib/IR/QtxOps.cpp:524`）：显式 `-> type` 存在就用显式的；没有就调用 `inferReturnTypes`。实测：

```bash
$QTX /tmp/mlir-de-w7/matmul_infer.mlir
```

输入没有写结果类型：

```mlir
%c = qtx.matmul %a, %b : !qtx.qtensor<128x256xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<256x64xsi8, 0.25 : f32, 0 : i32>
```

输出被补全为：

```mlir
%0 = qtx.matmul %arg0, %arg1 : !qtx.qtensor<128x256xsi8, 5.000000e-01 : f32, 0 : i32>, !qtx.qtensor<256x64xsi8, 2.500000e-01 : f32, 0 : i32> -> !qtx.qtensor<128x64xsi8, 1.250000e-01 : f32, 0 : i32>
```

接口的默认校验在 `InferTypeOpInterface.td:130`（`verifyInferredResultTypes`）。它调用 `refineReturnTypes`，后者用 `isCompatibleReturnTypes` 比较 infer 出来的类型和实际结果类型；默认实现是**完全相等**（`:123` 的 `return lhs == rhs;`）。所以：

- 显式写错 shape：`matmul_shape_bad.mlir` 报 `result shape 128, 65 does not match 128x64`（这个具体错误来自 qtx 自己的 verifier，见 4.2）。
- 显式写错 scale：报 `result scale 5.000000e-01 does not match the product of the operand scales 1.250000e-01`。

如果你的 op 允许「更宽但兼容」的类型（例如动态维度、refinement），必须重写 `isCompatibleReturnTypes`，否则默认的相等比较会把合法 IR 判错。

### 3.2 `ReifyRankedShapedTypeOpInterface`：动态 shape 的桥梁

先纠正一个常见文件名错误：这个接口**不在** `ReifyShapeOpInterface.td` 里，而是定义在 `mlir/include/mlir/Interfaces/InferTypeOpInterface.td:354`。方法 `reifyResultShapes` 在 `:380`：

```cpp
LogicalResult reifyResultShapes(OpBuilder &builder,
                                ReifiedRankedShapedTypeDims &reifiedReturnShapes);
```

它为每个 shaped result 生成一个 `SmallVector<OpFoldResult>`，每个维度一个 `OpFoldResult`。`OpFoldResult` 可以是常量 `Attribute`（静态维度），也可以是 `Value`（用 `tensor.dim`、`arith` 等算出来的动态维度）。

它和 `InferTypeOpInterface` 的分工：

- `inferReturnTypes` 回答「结果类型长什么样」，通常在构造/parse 时调用，可以返回 `tensor<?x?xf32>` 这种不精确类型。
- `reifyResultShapes` 回答「运行时的每个维度具体是多少」，在需要把 shape 变成 SSA 值时调用。

消费者很具体：

- `-resolve-ranked-shaped-type-result-dims` 里的 `DimOfReifyRankedShapedTypeOpInterface`（`mlir/lib/Dialect/MemRef/Transforms/ResolveShapedTypeResultDims.cpp:79`）会把 `tensor.dim %result` 改写成 operand 上的维度计算；同一文件 `:209` 把它同时注册给 `memref.dim` 和 `tensor.dim`。
- `tensor::getOrCreateDestination`（`mlir/lib/Dialect/Tensor/IR/TensorOps.cpp:118`）在动态 shape 下需要新建 destination tensor 时，会先尝试 reify 出每个维度。
- bufferization 在查询结果形状时会先试这个接口（`mlir/lib/Dialect/Bufferization/IR/BufferizableOpInterface.cpp:188`）。
- `-reify-result-shapes` pass 遍历实现者，把 shape 计算显式化（`mlir/lib/Dialect/MemRef/Transforms/ReifyResultShapes.cpp:147`）；当前对非 DPS 的 op 只处理 `tensor.pad` / `tensor.concat`（同文件 `:151` 的过滤）。
- `tensor.dim` 的 `DimOfReifyRankedShapedTypeOpInterface` pattern 在 `ResolveShapedTypeResultDims.cpp:79`。

qtx v0.1 只支持静态 ranked tensor，所以维度可以直接从类型读，不需要这个接口。如果将来支持动态 shape，`dequantize`/`add`/`matmul` 都要实现它：`dequantize` 直接返回 operand 的维度；`matmul` 返回 `{lhs.M, rhs.N}`；`add` 返回 lhs 的维度。否则 `tensor.dim` 无法把维度计算下沉，bufferization 也会退回保守路径。

一个容易踩的细节：如果某个维度算不出来，必须放一个空的 `OpFoldResult()`，而不是随便填 0。`mlir/lib/Interfaces/InferTypeOpInterface.cpp:32` 起的 debug 校验会检查「每个 shaped result 的维度数是否与 reified 数组长度一致」，填错会直接 assert。

### 3.3 `DestinationStyleOpInterface`：init 是写的目标

定义在 `mlir/include/mlir/Interfaces/DestinationStyleOpInterface.td:14`。它只强制一个方法（`:62`）：

```cpp
MutableOperandRange getDpsInitsMutable();
```

其余都是基于它的共享实现：`getDpsInits()`、`getNumDpsInits()`、`getDpsInputs()`、`getDpsInputOperands()`、`getTiedOpResult()` 等。契约写在文件开头（`:18` 起）：

- init operand 必须是 tensor 或 memref，并且是**连续的**一段 operand。
- 第 i 个 tensor init 与第 i 个 tensor result 一一对应，类型相同；不能有额外的 tensor result。
- 没有 tensor init 的 op 不能有 tensor result。
- `hasPureTensorSemantics()`（`:192`）= 没有 memref 且有至少一个 tensor operand。

验证器在 `mlir/lib/Interfaces/DestinationStyleOpInterface.cpp:29`：检查 init 类型、tensor result 数量、init/result 类型一致。任何一条不满足都是 verifier error，不是「优化效果差一点」。

`linalg.matmul` 是标准例子：`outs(%c)` 是 init，`%c` 与结果 `%0` 类型相同。它的 `getDpsInitsMutable` 在 `LinalgStructuredOps.td:807`：

```cpp
::mlir::MutableOperandRange getDpsInitsMutable() {
  return getOutputsMutable();
}
```

这个接口买到什么？看两个真实效果：

1. **tiling**：tile 之后，`scf.for` 的 `iter_args` 直接以 init 为初始值，循环体里 `tensor.extract_slice` 从 init 取 tile，算完 `tensor.insert_slice` 写回。见 4.3 的输出。
2. **bufferization**：one-shot bufferize 不需要为 destination 新分配 buffer，直接把 init 的 memref 复用。见 4.4 的输出：`linalg.matmul ... outs(%arg2 : memref<...>)`，`return %arg2`，没有 `memref.alloc`。

qtx 的 op 目前都**没有** init operand：

- `qtx.add %a, %b` 是纯函数式，结果类型与 lhs 相同；如果加一个 `outs`，它就能成为 DPS op，从而被 tiling/bufferization 直接消费。
- `qtx.matmul` 同理；没有 init，tiling 只能生成一个新 `tensor.empty` 再让 consumer 插入，无法做 in-place 累积。
- `quantize`/`dequantize`/`requantize` 的输入输出类型不同（f32 tensor vs qtensor），不适合做 DPS 的 1:1 init/result 绑定；它们更适合 elementwise 的 tiling，而不是 destination-style。

### 3.4 `TilingInterface`：iteration domain 是「循环空间」

定义在 `mlir/include/mlir/Interfaces/TilingInterface.td:19`。一个 op 要「可 tile」，至少实现四个方法：

| 方法 | 行号 | 返回什么 |
|---|---|---|
| `getLoopIteratorTypes` | `:81` | 每个循环是 parallel 还是 reduction |
| `getIterationDomain` | `:92` | 每个循环的 `Range{offset, size, step}` |
| `getTiledImplementation` | `:119` | 给定 offsets/sizes，生成 tiled op（含 operand slice） |
| `getResultTilePosition` | `:183` | 结果 tile 在结果中的 offset/size |

「tile and fuse」还需要：

| 方法 | 行号 | 用途 |
|---|---|---|
| `generateResultTileValue` | `:224` | 给定结果 tile，反推 iteration tile 并生成计算 |
| `getIterationDomainTileFromResultTile` | `:434` | 结果 tile → iteration tile |
| `getTiledImplementationFromOperandTiles` | `:276` | 从 producer 的 tile 生成 consumer 的 tile |

`linalg.matmul` 的 iteration domain 是 `(M, N, K)`，iterator types 是 `[parallel, parallel, reduction]`。tiling `[4, 8, 16]` 的实测输出（节选）：

```mlir
%0 = scf.for %arg3 = %c0 to %c16 step %c4 iter_args(%arg4 = %arg2) -> (tensor<16x32xf32>) {
  %1 = scf.for %arg5 = %c0_0 to %c32 step %c8_2 iter_args(%arg6 = %arg4) -> (tensor<16x32xf32>) {
    %2 = scf.for %arg7 = %c0_1 to %c8 step %c16_3 iter_args(%arg8 = %arg6) -> (tensor<16x32xf32>) {
      %3 = affine.min #map(%arg7)
      %extracted_slice = tensor.extract_slice %arg0[%arg3, %arg7] [4, %3] [1, 1] : tensor<16x8xf32> to tensor<4x?xf32>
      %extracted_slice_5 = tensor.extract_slice %arg1[%arg7, %arg5] [%3, 8] [1, 1] : tensor<8x32xf32> to tensor<?x8xf32>
      %extracted_slice_6 = tensor.extract_slice %arg8[%arg3, %arg5] [4, 8] [1, 1] : tensor<16x32xf32> to tensor<4x8xf32>
      %7 = linalg.matmul ins(%extracted_slice, %extracted_slice_5 : ...) outs(%extracted_slice_6 : ...) -> tensor<4x8xf32>
      %inserted_slice = tensor.insert_slice %7 into %arg8[%arg3, %arg5] [4, 8] [1, 1] : tensor<4x8xf32> into tensor<16x32xf32>
      scf.yield %inserted_slice : tensor<16x32xf32>
    }
    scf.yield %2 : tensor<16x32xf32>
  }
  scf.yield %1 : tensor<16x32xf32>
}
```

三个信息同时出现：M/N 是 parallel，K 是 reduction；`iter_args` 的初始值是 `%arg2`（也就是 init）；每次迭代从 init 取 slice、写回 slice。这正是 `DestinationStyleOpInterface` 与 `TilingInterface` 的接缝。

**qtx.matmul 要实现 TilingInterface，需要补什么？**

1. `getLoopIteratorTypes`：返回 3 个 iterator，`{Parallel, Parallel, Reduction}`。
2. `getIterationDomain`：从 operand shape 生成 `{0, M, 1}`、`{0, N, 1}`、`{0, K, 1}`；K 来自 `lhs.shape[1]`。
3. `getTiledImplementation`：
   - 对 lhs 取 `[mOffset, kOffset] [mSize, kSize]`；
   - 对 rhs 取 `[kOffset, nOffset] [kSize, nSize]`；
   - 对 init/result 取 `[mOffset, nOffset] [mSize, nSize]`；
   - 生成 tile 上的 `qtx.matmul`，结果 insert 回 init。
4. `getResultTilePosition`：结果只有 M/N 两维，返回 `{mOffset, nOffset}` 与 `{mSize, nSize}`（K 不映射到结果）。
5. **补一个 destination/accumulator**：当前 `qtx.matmul` 没有 `outs`，tile 实现没有「写回哪里」的落点。要么把它改成 DPS op（加 `outs`），要么让 tiling 生成 `tensor.empty` 并返回 tile，由 consumer 插入。
6. **K 方向切分需要累加语义**：`qtx.matmul` 目前是「一次算完 K」的纯函数；把 K 切成多块需要 `partial sum + partial sum`，也就是一个 accumulator operand 或 `qtx.matmul_accumulate`。没有这个语义，`tile_using_for` 只能把 K 当作不可切的 reduction，tile size 写 `0`。
7. scale 不变量：所有 tile 的 `lhs.scale * rhs.scale` 必须等于原结果 scale；tiling 不能改 qparams。K=0 的 tile 仍要满足 zero-point 语义。

这也是一个设计判断：**TilingInterface 不是「加几个方法」就能实现的，它要求 op 的语义里有「写到哪」和「如何累加」**。qtx v0.1 的 matmul 是纯函数式、一次算完的，所以 spec 把它排在 v0.2 的可选扩展，而不是 v0.1。

### 3.5 `BufferizableOpInterface`：代价最高的一个

定义在 `mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td:14`。它不是「一个方法」，而是一组必须保持一致的查询：

| 方法 | 行号 | 回答 |
|---|---|---|
| `bufferizesToMemoryRead` | `:54` | 这个 operand 是否被读 |
| `bufferizesToMemoryWrite` | `:82` | 这个 operand 是否被写 |
| `mustBufferizeInPlace` | `:218` | 是否必须原地 |
| `getAliasingValues` | `:284` | 结果与哪些值别名 |
| `getAliasingOpOperands` | `:356` | 值与哪些 operand 别名 |
| `bufferize` | `:433` | 真正生成 buffer IR |
| `isWritable` | `:460` | 这个值能否被写 |
| `getBufferType` | `:529` | 结果的 buffer 类型 |

文件开头（`:19`）有一条硬性约定：**所有 `bufferizesTo*` 和 `getAliasing*` 方法必须保守实现**。静态上不能确定时按最坏情况返回（例如「可能写」就返回 `true`）；`getAliasing*` 可以多报别名，但不能漏报。实践上它们还不能依赖「分析被调用的顺序」或外部可变状态，否则 one-shot analysis 的缓存会不一致——这不是文档原话，而是保守契约的直接推论。

one-shot bufferize 的代价在于它要做**别名分析 + RaW 冲突检测 + 原地决策**。一个 op 的 `bufferize` 写错，后果不是「多一次拷贝」，而是两个逻辑上独立的值共享了同一块 buffer，产生静默错误。qtx 的选择是：

```text
qtx (tensor) --convert-qtx-to-linalg--> linalg (tensor) --one-shot-bufferize--> memref
```

这样 `qtx` 完全不需要实现 `BufferizableOpInterface`，bufferization 由 `linalg` 的成熟模型处理。代价是失去「在 qtx 层直接原地复用 buffer」的机会，但 v0.1 的 qtensor 本来就不是内存类型（spec 明确说它没有 layout/address space/stride），直接 bufferize 反而要先把 qparams 拆成常量，收益很低。

如果将来要直接实现，至少要想清楚：

- `!qtx.qtensor<SxE, s, z>` 映射成 `memref<SxE>` 还是 `memref<SxE, strided<...>>`？qparams 放哪？
- `qtx.add` 的结果能否与 lhs 原地共享？需要 `getAliasingOpOperands` 返回 lhs，且 `isWritable(lhs)` 为 true。
- `qtx.matmul` 的 `outs` 与结果是否 1:1 别名？K 累加是否允许原地写？
- 动态 shape 下 `getBufferType` 怎么处理？

这些问题的答案会反过来影响 op 的 ODS 定义（是否加 `outs`、是否 `Pure`），所以接口设计不能等到 bufferization 阶段才做。

### 3.6 默认实现与 external model

接口的默认实现决定「少写一个方法」的后果：

- `InferTypeOpInterface::isCompatibleReturnTypes` 默认 `lhs == rhs`（`:123`）；不重写就只能接受完全相等的类型。
- `ReifyRankedShapedTypeOpInterface::reifyResultShapes` 默认 `return failure()`（`:384` 的 default）；不实现就是「不能 reify」，消费者会退回保守路径。
- `TilingInterface` 的 `getLoopIteratorTypes` 与 `getIterationDomain` 默认 `return {}`（`:81`、`:92`）；只实现一半的 op 会得到空 domain，tiling 直接失败或什么都不做。
- `BufferizableOpInterface::bufferize` 默认 `llvm_unreachable("bufferize not implemented")`（`:439`）；不实现就崩，不是「保守处理」。

**external model** 允许你在不改 op 类的情况下挂接口。两个真实例子：

- `tensor` 方言在 `mlir/lib/Dialect/Tensor/IR/TensorInferTypeOpInterfaceImpl.cpp:62` 用 `ReifyRankedShapedTypeOpInterface::ExternalModel` 给 `tensor.collapse_shape`、`tensor.expand_shape` 等 op 加 shape reification；`TensorDialect.cpp:59` 用 `declarePromisedInterfaces` 声明。
- `linalg` 在 `mlir/lib/Dialect/Linalg/IR/LinalgDialect.cpp:134` 用 `declarePromisedInterfaces<TilingInterface, ...>` 给所有 structured op 承诺 TilingInterface；具体模型在 `LinalgInterfaces.cpp` 里实现。

external model 的代价是**注册顺序和生命周期**：模型必须在 dialect 初始化时注册，且要求 op 已经存在；它不能改变 op 的 ODS 定义（例如加 operand）。所以「给 qtx.matmul 加 TilingInterface」如果只是外部模型，仍然改不了它没有 init operand 的事实。

## qtx 的接口矩阵（设计练习）

| op | `InferType` | `ReifyShapes` | `DestinationStyle` | `Tiling` | `Bufferizable` |
|---|---|---|---|---|---|
| `quantize` | ❌ qparams 只在结果类型 | 可选（静态 shape 不需要） | ❌ 输入输出类型不同 | 可选（elementwise） | ❌ 先降 linalg |
| `dequantize` | ✅ shape + f32 | ✅ 若要支持动态 shape | ❌ 类型不同 | 可选 | ❌ |
| `add` | ✅ 结果 = lhs | ✅ | 可加 `outs` 后 ✅ | ✅ elementwise | 可加 `outs` 后考虑 |
| `requantize` | ❌ 目标 qparams 不在 operand | 可选 | 可选 | 可选 | ❌ |
| `matmul` | ✅ shape/scale 可推 | ✅ M/N | 需加 `outs` | 需补 accumulator | 需先成为 DPS |

判断规则可以总结成三句话：

1. **结果信息是否完全由 operand/attr 决定？** 是 → `InferType`；否 → 显式结果类型。
2. **op 是否有「写到哪个已有值」的语义？** 有 → `DestinationStyle`；没有 → 纯函数式，tiling/bufferization 都要额外落点。
3. **op 是否需要跨 K 累加？** 需要 → tiling 必须有 accumulator 语义；否则 K 只能作为不可切 reduction。

## 实测

以下命令中 `$QTX` 指 `/tmp/qtx-build/bin/qtx-opt`，`$BIN` 指 `/home/ubuntu/llvm/builds/pr-ctpop/bin`。

### 4.1 `matmul` 省略结果类型（InferType 生效）

```bash
$QTX /tmp/mlir-de-w7/matmul_infer.mlir
```

输出见 3.1：`qtx.matmul` 的结果被补成 `!qtx.qtensor<128x64xsi8, 1.250000e-01 : f32, 0 : i32>`。注意 scale 是 f32 的 `0.5 * 0.25 = 0.125`，打印成 `1.250000e-01`。

### 4.2 显式结果类型写错：两个不同的错误来源

shape 写错（`matmul_shape_bad.mlir`，结果写成 `128x65`）：

```text
error: 'qtx.matmul' op result shape 128, 65 does not match 128x64
```

（为节省篇幅，错误信息只保留首行，省略源码位置与插入符。）

这是 qtx 自己的 `MatmulOp::verify`（`qtx/lib/IR/QtxOps.cpp:561`）报的，不是接口的默认校验。scale 写错（`matmul_bad.mlir`，结果 scale 写成 0.5）：

```text
error: 'qtx.matmul' op result scale 5.000000e-01 does not match the product of the operand scales 1.250000e-01
```

`dequantize` 的元素类型写错（`tensor<2x4xf64>`）：

```text
error: 'qtx.dequantize' op result #0 must be ranked tensor of 32-bit float values, but got 'tensor<2x4xf64>'
```

这条来自 ODS 的 `RankedTensorOf<[F32]>` 约束（`qtx/include/qtx/IR/QtxOps.td:109`），在接口/自定义 verifier 之前就失败了。**错误信息来自哪一层，取决于你的 ODS 约束写得有多紧**；调试时不要假设一定是 `InferType` 的校验。

### 4.3 `linalg.matmul` 的 tiling（TilingInterface + DPS 的联合效果）

输入：

```mlir
func.func @mm(%a: tensor<16x8xf32>, %b: tensor<8x32xf32>, %c: tensor<16x32xf32>) -> tensor<16x32xf32> {
  %0 = linalg.matmul ins(%a, %b : tensor<16x8xf32>, tensor<8x32xf32>)
                     outs(%c : tensor<16x32xf32>) -> tensor<16x32xf32>
  return %0 : tensor<16x32xf32>
}
```

用 transform dialect 跑 `tile_using_for [4, 8, 16]`（完整脚本在 `/tmp/mlir-de-w7/tile.mlir`）：

```bash
$BIN/mlir-opt --transform-interpreter /tmp/mlir-de-w7/tile.mlir
```

输出见 3.4 的节选。重点不是循环本身，而是：

- `iter_args(%arg4 = %arg2)`：init 直接成为循环携带值。
- `%extracted_slice_6 = tensor.extract_slice %arg8[...]`：从 init 取 tile。
- `%inserted_slice = tensor.insert_slice %7 into %arg8[...]`：写回 init。

如果 `linalg.matmul` 没有实现 `DestinationStyleOpInterface`，这三步都无从谈起；如果只实现 DPS 不实现 Tiling，tiling 也不知道循环域。

### 4.4 bufferize：init 复用，没有 alloc

```bash
$BIN/mlir-opt --one-shot-bufferize='bufferize-function-boundaries' /tmp/mlir-de-w7/linalg_matmul.mlir
```

输出（节选，`...` 表示省略的 layout）：

```mlir
func.func @mm(%arg0: memref<16x8xf32, strided<[?, ?], offset: ?>>,
              %arg1: memref<8x32xf32, strided<[?, ?], offset: ?>>,
              %arg2: memref<16x32xf32, strided<[?, ?], offset: ?>>)
    -> memref<16x32xf32, strided<[?, ?], offset: ?>> {
  linalg.matmul ins(%arg0, %arg1 : memref<16x8xf32, ...>, memref<8x32xf32, ...>)
                outs(%arg2 : memref<16x32xf32, ...>)
  return %arg2 : memref<16x32xf32, ...>
}
```

没有 `memref.alloc`，结果就是 `%arg2`。这是 DPS + Bufferizable 的组合收益：destination 已知，bufferization 不需要新分配。

### 4.5 qtx 没有 `outs` 的后果

输入 `/tmp/mlir-de-w7/add_conv.mlir` 里的 `qtx.add`：

```bash
$QTX --convert-qtx-to-linalg /tmp/mlir-de-w7/add_conv.mlir
```

输出（节选）：

```mlir
func.func @add(%arg0: tensor<2x2xi8>, %arg1: tensor<2x2xi8>) -> tensor<2x2xi8> {
  %0 = tensor.empty() : tensor<2x2xi8>
  %1 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg0, %arg1 : tensor<2x2xi8>, tensor<2x2xi8>) outs(%0 : tensor<2x2xi8>) {
  ^bb0(%in: i8, %in_0: i8, %out: i8):
    %2 = arith.addi %in, %in_0 : i8
    linalg.yield %2 : i8
  } -> tensor<2x2xi8>
  return %1 : tensor<2x2xi8>
}
```

`linalg.generic` 的 `outs` 是一个新 `tensor.empty`（`qtx/lib/Conversion/QtxToLinalg.cpp` 的 `createElementwiseLinalg`）。也就是说，qtx 层没有 destination，destination 是 lowering 时临时造的。这不影响正确性，但意味着：

- 不能在 qtx 层做 in-place 优化；
- 不能直接把 `qtx.add` 的 tiling 结果写回调用者的 buffer；
- bufferization 的收益要等到 linalg 层才出现。

这正是 spec 选择「先在 tensor 语义降到 linalg」的原因之一。

## 踩雷集锦

1. **让 `inferReturnTypes` 依赖结果类型**：签名里根本没有 result types；硬要依赖只能把结果类型塞进 attr，parser 仍然要先有结果，形成循环。`quantize`/`requantize` 因此必须显式写结果类型。
2. **不重写 `isCompatibleReturnTypes`**：默认是 `lhs == rhs`（`InferTypeOpInterface.td:123`）。动态 shape、refinement、等价但不同拼写的类型都会被判不兼容；错误信息看起来像「infer 错了」，实际是兼容性函数太严。
3. **`TilingInterface` 只实现一半**：`getLoopIteratorTypes`/`getIterationDomain` 默认返回空（`:81`、`:92`）。tiling 会得到空 domain，表现是「什么都没发生」或「tile size 无效」，不会告诉你少实现了哪个方法。
4. **DPS 的 init 不连续或数量不匹配**：`verifyDestinationStyleOpInterface`（`DestinationStyleOpInterface.cpp:29`）直接报错；tensor init 与 tensor result 必须 1:1、类型相同，且不能有额外 result。
5. **`matmul` 没有 accumulator 就做 K 方向 tiling**：K 是 reduction，切开后需要把 partial sum 加起来；当前 `qtx.matmul` 没有 `outs`/累加语义，切 K 会得到错误结果或无法生成 tile。
6. **`BufferizableOpInterface::bufferize` 不实现**：默认实现是 `llvm_unreachable`（`:439`），one-shot bufferize 直接崩；它不是「保守跳过」。
7. **`bufferizesTo*`/`getAliasing*` 写得过于乐观**：文件开头（`:19`）要求不确定时按最坏情况返回，`getAliasing*` 可以多报但不能漏报。少报一次别名，one-shot 就会把两个实际共享的 buffer 当成独立值，产生静默的错误原地写。
8. **用 external model 加接口但忘了注册**：`declarePromisedInterfaces`（如 `LinalgDialect.cpp:134`、`TensorDialect.cpp:59`）必须在 dialect 初始化时执行；模型没挂上时 `dyn_cast` 返回 null，pass 会静默跳过你的 op。

## 对比与取舍

| 需求 | 选它 | 不选它的理由 |
|---|---|---|
| parser/builder 要自动补结果类型 | `InferTypeOpInterface` | qparams 只在结果里（`quantize`/`requantize`），infer 没有输入 |
| 动态 shape 要能算维度 | `ReifyRankedShapedTypeOpInterface` | 静态 shape 下维度可直接读类型，接口是额外维护成本 |
| 要能被 tiling/fusion 消费 | `DestinationStyleOpInterface` + `TilingInterface` | 纯函数式 op 没有 destination，tiling 需要额外落点 |
| 要直接 one-shot bufferize | `BufferizableOpInterface` | 先降到 `linalg` 可以复用成熟模型，qtx 层收益低 |
| 只想让某个 pass 识别 op | 专用 pattern / `isa` | 接口是公共契约，为一个 pass 加接口会扩大维护面 |

再看「接口 vs 外部模型」：

| 方式 | 改 op 类 | 能加 operand/result | 注册成本 | 适合 |
|---|---|---|---|---|
| 直接实现接口 | 是 | 是 | 低 | 方言自己的核心 op |
| external model | 否 | 否 | 中（dialect 初始化注册） | 给已有 op 补能力、跨方言适配 |
| trait | 是（ODS trait list） | 否 | 低 | 静态事实（`Pure`、`ConstantLike`） |

## 动手练习

1. 用 `$QTX /tmp/qtx-a.mlir` 确认 `qtx.quantize` 的结果类型不能被省略；再给 `qtx.dequantize` 写一个显式 `tensor<2x4xf32>`，确认可以通过。
2. 把 `matmul_infer.mlir` 的 rhs 改成 `256x64`、lhs 改成 `128x256`，手算 scale 后再跑，确认打印的 scale 与 `isCompatibleReturnTypes` 的相等比较一致。
3. 设计 `qtx.add` 的 DPS 版本：写出 `outs` 的 ODS 声明、`getDpsInitsMutable` 返回哪个 operand、verifier 要检查什么。
4. 为 `qtx.matmul` 写一份 `TilingInterface` 方法清单（不要求编译），标出哪些信息来自 operand、哪些需要新增 accumulator。
5. 跑 4.3 的 tiling，指出输出里哪一行证明 init 被复用；再跑 4.4 的 bufferize，指出为什么没有 `memref.alloc`。
6. 如果你要给 qtx 加 `ReifyRankedShapedTypeOpInterface`，写出 `dequantize`/`add`/`matmul` 三个 `reifyResultShapes` 的返回维度来源。

## 本章重点整理

- `InferTypeOpInterface` 的 `inferReturnTypes` 没有 result types 参数；它必须在结果存在之前就能算出类型。
- `isCompatibleReturnTypes` 默认完全相等；动态 shape/refinement 要自己重写。
- `ReifyRankedShapedTypeOpInterface` 在 `InferTypeOpInterface.td:354`，不在单独的 `ReifyShapeOpInterface.td`；它把维度变成 `OpFoldResult`。
- `DestinationStyleOpInterface` 只强制 `getDpsInitsMutable`，但 init 的连续性、1:1、类型一致由 verifier 强制执行。
- `TilingInterface` 的四个必需方法围绕 iteration domain；tile-and-fuse 还需要 `generateResultTileValue` 等可选方法。
- `BufferizableOpInterface` 是分析 + 重写一体，默认 `bufferize` 直接 `llvm_unreachable`；qtx 选择先降 linalg。
- qtx 的接口矩阵：`quantize`/`requantize` 不 infer；`dequantize`/`add`/`matmul` infer；全方言不 bufferize；matmul 的 tiling 需要 accumulator 与 destination。
- external model 能加接口但不能改 operand/result 形状；`declarePromisedInterfaces` 必须注册。

## 自我检核

- [ ] 我能解释为什么 `quantize` 不能实现 `InferTypeOpInterface`，而 `matmul` 可以。
- [ ] 我知道 `inferReturnTypes` 的调用时机，以及为什么它不能读结果类型。
- [ ] 我能说出 `isCompatibleReturnTypes` 默认行为，并给出一个必须重写它的场景。
- [ ] 我能指出 `ReifyRankedShapedTypeOpInterface` 的真实文件与行号，并说出两个消费者。
- [ ] 我能解释 DPS 的 init/result 1:1 契约，以及 tiling 输出里哪一行体现了它。
- [ ] 我能列出 `TilingInterface` 的四个必需方法，并为 matmul 写出 iteration domain。
- [ ] 我能说出 `qtx.matmul` 做 K 方向 tiling 缺什么语义。
- [ ] 我能解释 qtx 为什么不实现 `BufferizableOpInterface`，以及直接实现的代价。
- [ ] 我能区分「直接实现接口」「external model」「trait」三种扩展方式。

## 延伸阅读

- **[MLIR Interfaces](https://mlir.llvm.org/docs/Interfaces/)**：op/type/attr interface 的生成、默认实现与 external model；对照 `InferTypeOpInterface.td:28`。
- **[Linalg Dialect](https://mlir.llvm.org/docs/Dialects/Linalg/)**：structured op 的 iteration space、DPS 与 tiling 语义；对照 `LinalgStructuredOps.td:691` 的 `MatmulOp`。
- **[Bufferization](https://mlir.llvm.org/docs/Bufferization/)**：one-shot bufferize 的别名分析与 `BufferizableOpInterface`；对照 `BufferizableOpInterface.td:19` 的纯函数约定。
- **`mlir/include/mlir/Interfaces/TilingInterface.td`**：逐个方法读注释，尤其是 `getTiledImplementation` 对 offsets/sizes 的定义（`:119`）。
- **`mlir/lib/Dialect/Linalg/IR/LinalgInterfaces.cpp`**：`LinalgOp::reifyResultShapes`（`:1337`）与 tiling 实现；看真实 op 怎么把 iteration domain 映射到 slice。
- **[MLIR: A New Approach to IR (arXiv:2002.11054)](https://arxiv.org/abs/2002.11054)**：接口化设计如何支撑多级 IR 的组合。

→ 下一章：[Ch 19 — 自定义 Pass、pipeline 与 analysis](./19-passes-and-pipelines.md)
