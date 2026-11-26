# Ch 22 — Bufferization：one-shot 与自定义接口

> **目标**：把 bufferization 从「把 tensor 换成 memref」升级成一套可预测的决策机制：为什么同一个 `linalg.matmul` 有时写进参数、有时 alloc+copy；`bufferizesToMemoryRead/Write` 到底影响什么；`getBufferType` 在什么时候被调用；one-shot 的 two-phase 分析如何发现 RaW 冲突；以及 qtx 为什么**故意不**实现 `BufferizableOpInterface`，而是先降到 linalg。
>
> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`/home/ubuntu/llvm/builds/pr-ctpop/bin/mlir-opt`，LLVM/MLIR `24.0.0git`，assertions ON。qtx 实验用 `/tmp/qtx-build/bin/qtx-opt`（同版本，支持 `--convert-qtx-to-linalg`、`--one-shot-bufferize`、`--convert-linalg-to-loops`）。实验目录 `/tmp/mlir-de-w6/`。

## 为什么需要这个

`tensor` 是不可变值：`%D = linalg.matmul ... outs(%C)` 之后，`%C` 和 `%D` 都还能被读，语义上没有任何东西被覆盖。`memref` 是可写内存：`linalg.matmul outs(%c)` 会真的改写 `%c` 指向的 buffer。

bufferization 要回答的是：**每个 tensor result 用哪块 buffer？** 只有两个选项：

1. 复用某个已有 buffer（通常是 DPS 的 destination operand）；
2. 新分配一块。

选项 1 快，但只有当「这块 buffer 的旧内容不再被需要」时才安全。判断「不再被需要」需要看整条 SSA use-def 链——这就是 one-shot analysis 的工作。它必须发现 read-after-write（RaW）冲突：某个 op 想 in-place 写一块 buffer，但后面还有人要读它的旧内容。

qtx 的规格书把这件事划成非目标（`qtx-spec.md:22`）：

> 不实现 `BufferizableOpInterface`：先在 tensor 语义降到 `linalg`，再交给 MLIR 的 bufferization（Ch 22 论证这个选择）。

本章先讲清 one-shot 的机制，再用真实 qtx IR 验证这个选择，最后给出「如果非要做，需要补哪些方法」。

## 先建立直觉

### tensor / memref 的语义差

| | `tensor` | `memref` |
|---|---|---|
| 语义 | 不可变值 | 可写内存 |
| 别名 | 无（SSA 值） | 有（同一块内存可以被多个 memref 指向） |
| 生命周期 | 由 SSA 决定 | 由 alloc/dealloc 决定 |
| bufferization 的角色 | 被消除 | 被引入 |

bufferization 之后，IR 里不应该再有 tensor（除非你显式保留边界）。`memref.alloc` 的数量就是「无法复用」的次数。

### DPS 是 in-place 的锚点

`linalg.matmul` 在 tensor 语义下有一个 `outs` operand：

```mlir
%D = linalg.matmul ins(%A, %B) outs(%C) -> tensor<2x4xf32>
```

`%C` 就是 destination。bufferization 优先让 `buffer(%D) = buffer(%C)`，前提是 `%C` 的旧内容没人再读。没有 destination 的 op（`tensor.generate`、`tensor.from_elements`）只能新分配。

### 两个阶段

One-Shot Bufferize 是 2-phase 的（`mlir/docs/Bufferization.md:49`）：

1. **分析**：遍历整个函数，决定每个 tensor OpOperand 是 in-place 还是 out-of-place，记录 alias/equivalence 集合。
2. **改写**：按分析结果把 tensor op 换成 memref op；out-of-place 的 operand 前面插 `memref.alloc` + `memref.copy`。

分析阶段不改 IR，所以可以反复查询；改写阶段不再做决策。这个划分让「为什么这里多了一次 copy」可以通过 `test-analysis-only print-conflicts` 单独观察。

## 底层机制

### `BufferizableOpInterface` 的方法

接口定义在 `mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td:14`。核心方法：

| 方法 | 行号 | 回答的问题 | 默认 |
|---|---|---|---|
| `bufferizesToAllocation(Value)` | 36 | 这个 result 会不会新分配？ | `false` |
| `bufferizesToMemoryRead(OpOperand&, state)` | 54 | 这个 operand 会被读吗？ | `llvm_unreachable` |
| `bufferizesToMemoryWrite(OpOperand&, state)` | 82 | 这个 operand 会被写吗？ | `llvm_unreachable` |
| `getAliasingValues(OpOperand&, state)` | 284 | 这个 operand 的 buffer 可能和哪些 result 相同？ | `llvm_unreachable` |
| `getAliasingOpOperands(Value, state)` | 356 | 这个 result 的 buffer 可能来自哪些 operand？ | `getAliasingValues` 的逆 |
| `bufferizesToAllocation` / `mustBufferizeInPlace` | 218 | 是否强制 in-place？ | `false` |
| `bufferize(RewriterBase&, options, state)` | 433 | 怎么改写成 memref 版本？ | `llvm_unreachable` |
| `isWritable(Value, state)` | 460 | 这块 buffer 可写吗？ | OpResult 为 true，BlockArgument 为 false |
| `isNotConflicting(uRead, uWrite, state)` | 482 | 这对读写算不算冲突？ | `false`（保守） |
| `getBufferType(Value, options, state, stack)` | 529 | 这个 value 的 buffer 类型是什么？ | 默认推导 |
| `verifyAnalysis(state)` | 508 附近 | 实现自己的不变量检查 | success |

接口开头有一条总原则（`:19`）：

> All "bufferizesTo*" and "getAliasing*" interface methods must be implemented conservatively. ... the worst case must be assumed ... must not miss an OpOperand or Value that could potentially alias at runtime.

翻译：**多报读、多报写、多报别名都是安全的（只会多 copy）；漏报是错的（会写坏数据）。**

两个容易混的点：

- `bufferizesToMemoryRead/Write` 只在 **tensor 类型的 OpOperand** 上调用，而且 `bufferizesToMemoryWrite` 只会在「有 aliasing value」的 operand 上调用（`td:82` 的注释）。没有 result 别名的 operand 不会问你「写不写」。
- 文档（`Bufferization.md:353`）还在用旧名字 `getAliasingOpResult`，但 24.0.0git 的接口里没有这个方法；实际是 `getAliasingValues` + `getAliasingOpOperands`。按文档写会编译失败——这是本树里文档落后于代码的又一个例子。

别名不是布尔值，而是 `AliasingValue`（`BufferizableOpInterface.h:55`）：

```cpp
struct AliasingValue {
  Value value;
  BufferRelation relation;   // Equivalent / Unknown
  bool isDefinite;           // DEFINITE / MAYBE
};
```

`Equivalent` 表示「完全同一块 buffer」（同 offset、同 stride）；`Unknown` 只表示「可能重叠」。`isDefinite=false` 表示 MAYBE。分析用这些信息决定能不能直接复用，还是必须保守 copy。

### 分析状态：in-place 集合与等价类

`OneShotAnalysisState` 维护三样东西：

- `aliasInfo`：哪些 value 可能互为别名（union-find）。
- `equivalentInfo`：哪些 value bufferize 后是同一块 buffer（更强）。
- `inplaceBufferized`：哪些 OpOperand 已决定 in-place。

`isInPlace` 就是查最后一个集合（`mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp:265`）：

```cpp
bool OneShotAnalysisState::isInPlace(OpOperand &opOperand) const {
  return inplaceBufferized.contains(&opOperand);
}
```

`analyzeOp`（`:1449`）默认按 reverse order（bottom-up）遍历，因为从 terminator 往回看更容易先确定「谁需要旧值」。每个 tensor op 调 `bufferizableInPlaceAnalysisImpl`（`:1306`），后者对每个 operand 调 `wouldCreateReadAfterWriteInterference`（`:1175`）。

### RaW 冲突的判定

`wouldCreateReadAfterWriteInterference` 的逻辑（简化）：

```cpp
DenseSet<OpOperand *> usesWrite;
getAliasingInplaceWrites(usesWrite, operand.get(), state);
AliasingValueList aliases = state.getAliasingValues(operand);
for (AliasingValue alias : aliases)
  getAliasingInplaceWrites(usesWrite, alias.value, state);
if (!checkConsistencyOnly && state.bufferizesToMemoryWrite(operand))
  usesWrite.insert(&operand);
if (usesWrite.empty())
  return false;                      // 没有写，不可能有冲突

DenseSet<OpOperand *> usesRead;
getAliasingReads(usesRead, operand.get(), state);
for (AliasingValue alias : aliases)
  getAliasingReads(usesRead, alias.value, state);

return hasReadAfterWriteInterference(usesRead, usesWrite, domInfo, state);
```

`hasReadAfterWriteInterference`（`:857`）按支配关系判断「写是否发生在读之前且读的是旧值」。冲突由三部分组成（文档 `Bufferization.md:393`）：

1. **Definition**：某个 tensor 被定义。
2. **Conflicting Write**：某个 op 想 in-place 写它的 buffer。
3. **Read**：另一个 op 读这个 tensor。

实测注解（`conflict.mlir`，`--one-shot-bufferize='bufferize-function-boundaries test-analysis-only print-conflicts'`）：

```text
%from_elements = tensor.from_elements ... {"C_0[DEF: result 0]"} : tensor<3xf32>
%inserted = tensor.insert ... {"C_0[CONFL-WRITE: 1]", __inplace_operands_attr__ = ["none", "false", "none"]} : tensor<3xf32>
%extracted = tensor.extract ... {"C_0[READ: 0]", __inplace_operands_attr__ = ["true", "none"]} : tensor<3xf32>
```

`tensor.insert` 的第二个 operand（要写进去的 tensor）被标成 `false`：如果 in-place 写，就会覆盖 `tensor.extract` 还要读的旧内容，所以必须 out-of-place（copy）。第一条 `true` 是 `tensor.extract` 的 operand，读操作当然可以 in-place（不写）。

### 冲突解决：copy 插在哪

分析决定某个 operand out-of-place 后，改写阶段会：

1. 为它创建一个新 buffer（`memref.alloc` 或 `bufferization.alloc_tensor`）；
2. 把旧 buffer 的内容 copy 过去；
3. 让 op 写新 buffer。

真实输出（`inplace.mlir` 的 `@c_and_d`）：

```text
%alloc = memref.alloc() alignment = 64 : memref<2x4xf32>
memref.copy %arg2, %alloc : memref<2x4xf32, strided<[?, ?], offset: ?>> to memref<2x4xf32>
linalg.matmul ins(...) outs(%alloc : memref<2x4xf32>)
```

而 `@only_d`（`%C` 没有别的 user）直接写进参数：

```text
linalg.matmul ins(%arg0, %arg1 : ...) outs(%arg2 : memref<2x4xf32, strided<[?, ?], offset: ?>>)
return %arg2 : memref<2x4xf32, strided<[?, ?], offset: ?>>
```

同一份 pattern，唯一差别是 `%C` 后面还有没有 `return %C`。这就是 analysis 的全部价值。

循环里返回新分配默认是**禁止**的，因为每次迭代都会 alloc，语义上不容易保证；打开 `allow-return-allocs-from-loops` 才允许（`OneShotAnalysis.h:41`、`Passes.td:513`）。实测：

```text
$ mlir-opt loopalloc.mlir --one-shot-bufferize='bufferize-function-boundaries'
loopalloc.mlir:12:5: error: Yield operand #0 is not equivalent to the corresponding iter bbArg
```

加上 `allow-return-allocs-from-loops` 后成功，循环体内出现 `%alloc_0 = memref.alloc()`。

### 函数边界

默认**不** bufferize 函数签名（`Bufferization.md:282`）。原因包括递归调用、调用图顺序、layout 选择等。默认行为是在边界插 `to_buffer`/`to_tensor`：

```text
$ mlir-opt matmul.mlir --one-shot-bufferize
func.func @matmul(%arg0: tensor<2x3xf32>, ...) -> tensor<2x4xf32> {
  %0 = bufferization.to_buffer %arg1 : tensor<3x4xf32> to memref<3x4xf32, strided<[?, ?], offset: ?>>
  ...
  %alloc = memref.alloc() alignment = 64 : memref<2x4xf32>
  linalg.matmul ins(...) outs(%alloc : memref<2x4xf32>)
  %2 = bufferization.to_tensor %alloc : memref<2x4xf32> to tensor<2x4xf32>
  return %2 : tensor<2x4xf32>
}
```

打开 `bufferize-function-boundaries` 后，签名变成 memref，边界 op 消失：

```text
$ mlir-opt matmul.mlir --one-shot-bufferize='bufferize-function-boundaries'
func.func @matmul(%arg0: memref<2x3xf32, strided<[?, ?], offset: ?>>,
                  %arg1: memref<3x4xf32, strided<[?, ?], offset: ?>>) -> memref<2x4xf32> {
  %alloc = memref.alloc() alignment = 64 : memref<2x4xf32>
  linalg.matmul ins(%arg0, %arg1 : ...) outs(%alloc : memref<2x4xf32>)
  ...
}
```

注意参数 memref 带 `strided<[?, ?], offset: ?>`（fully dynamic layout），返回的却是 identity layout 的 `memref<2x4xf32>`；中间用 `memref.cast` 连接。这是默认 `unknown-type-conversion = fully-dynamic-layout-map` 的结果。

函数边界类型由 `BufferizationOptions::bufferizeFunctionBoundaries`（`BufferizableOpInterface.h:313`）和 `functionArgTypeConverterFn` 控制；`FuncBufferizableOpInterfaceImpl.cpp:229`/`:255` 是 `func.func`/`func.call` 的 `getBufferType` 与 `bufferize` 实现。

### one-shot 不负责释放

文档写得很直接（`Bufferization.md:67`）：

> Note that One-Shot Bufferize does not deallocate buffers. That is done by the Ownership-based Buffer Deallocation passes.

实测 qtx 的 bufferized IR 里 `memref.alloc` 还在；接上 `--buffer-deallocation-pipeline` 后：

```text
memref.dealloc %alloc : memref<2x4xi8>
return %alloc_8 : memref<2x4xf32>
```

中间 buffer 被释放，返回的 buffer 保留。生产 pipeline 必须补这一步，否则每轮推理都漏内存。

## 实测

### 实验 1：linalg.matmul 的 bufferization

```mlir
// /tmp/mlir-de-w6/matmul.mlir
func.func @matmul(%A: tensor<2x3xf32>, %B: tensor<3x4xf32>) -> tensor<2x4xf32> {
  %cst = arith.constant 0.0 : f32
  %C = tensor.empty() : tensor<2x4xf32>
  %D = linalg.matmul ins(%A, %B : tensor<2x3xf32>, tensor<3x4xf32>)
                     outs(%C : tensor<2x4xf32>) -> tensor<2x4xf32>
  return %D : tensor<2x4xf32>
}
```

```text
$ mlir-opt matmul.mlir --one-shot-bufferize='bufferize-function-boundaries'
module {
  func.func @matmul(%arg0: memref<2x3xf32, strided<[?, ?], offset: ?>>, %arg1: memref<3x4xf32, strided<[?, ?], offset: ?>>) -> memref<2x4xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %alloc = memref.alloc() alignment = 64 : memref<2x4xf32>
    linalg.matmul ins(%arg0, %arg1 : memref<2x3xf32, strided<[?, ?], offset: ?>>, memref<3x4xf32, strided<[?, ?], offset: ?>>) outs(%alloc : memref<2x4xf32>)
    %cast = memref.cast %alloc : memref<2x4xf32> to memref<2x4xf32, strided<[?, ?], offset: ?>>
    return %alloc : memref<2x4xf32>
  }
}
```

`%C = tensor.empty()` 是 destination，没有别的 user，所以 `outs` 直接用新 alloc 的 buffer，没有 copy。`%cast` 是为返回值类型服务的（返回 identity layout，而 `%alloc` 被 cast 成 dynamic layout 给 matmul 用——注意这里 cast 的方向由 `bufferize` 的类型推导决定）。

### 实验 2：接 `convert-linalg-to-loops`

```text
$ mlir-opt matmul.mlir --one-shot-bufferize='bufferize-function-boundaries' --convert-linalg-to-loops
scf.for %arg2 = %c0 to %c2 step %c1 {
  scf.for %arg3 = %c0 to %c4 step %c1 {
    scf.for %arg4 = %c0 to %c3 step %c1 {
      %0 = memref.load %arg0[%arg2, %arg4] : memref<2x3xf32, strided<[?, ?], offset: ?>>
      %1 = memref.load %arg1[%arg4, %arg3] : memref<3x4xf32, strided<[?, ?], offset: ?>>
      %2 = memref.load %alloc[%arg2, %arg3] : memref<2x4xf32>
      %3 = arith.mulf %0, %1 : f32
      %4 = arith.addf %2, %3 : f32
      memref.store %4, %alloc[%arg2, %arg3] : memref<2x4xf32>
```

`linalg.matmul` 变成三层 `scf.for` + `memref.load/store`；`outs(%alloc)` 变成对 `%alloc` 的 read-modify-write。bufferization 之后 linalg 仍然是 linalg（结构化、可再优化），`convert-linalg-to-loops` 才把它拆成标量循环。

### 实验 3：in-place 与 copy 的分界

```mlir
// /tmp/mlir-de-w6/inplace.mlir
func.func @only_d(%A: tensor<2x3xf32>, %B: tensor<3x4xf32>, %C: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %D = linalg.matmul ins(%A, %B) outs(%C) -> tensor<2x4xf32>
  return %D : tensor<2x4xf32>
}
func.func @c_and_d(%A: tensor<2x3xf32>, %B: tensor<3x4xf32>, %C: tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %D = linalg.matmul ins(%A, %B) outs(%C) -> tensor<2x4xf32>
  return %C, %D : tensor<2x4xf32>, tensor<2x4xf32>
}
```

`@only_d`：直接写 `%arg2`，零 alloc。`@c_and_d`：`%C` 还要作为第一个返回值，旧内容必须保留，于是 alloc + copy。两个函数的 IR 只差一个 `return %C`，bufferization 结果完全不同——这就是「analysis 不是语法变换」的直观证据。

`copy-before-write` 可以关掉分析，强制每个写都 copy：

```text
$ mlir-opt inplace.mlir --one-shot-bufferize='bufferize-function-boundaries copy-before-write'
// @only_d 也变成 alloc + memref.copy %arg2, %alloc
```

它是调试/兜底选项，不是性能选项。

### 实验 4：unknown op 与 `to_tensor`/`to_buffer`

```mlir
// /tmp/mlir-de-w6/unknown.mlir
func.func @unknown(%t: tensor<4xf32>) -> tensor<4xf32> {
  %0 = "foo.bar"(%t) : (tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
```

默认失败：

```text
$ mlir-opt unknown.mlir --allow-unregistered-dialect --one-shot-bufferize='bufferize-function-boundaries'
unknown.mlir:2:8: error: op was not bufferized
  %0 = "foo.bar"(%t) : (tensor<4xf32>) -> tensor<4xf32>
```

加 `allow-unknown-ops` 后，边界用 `to_tensor`/`to_buffer` 包起来：

```text
module {
  func.func @unknown(%arg0: memref<4xf32, strided<[?], offset: ?>>) -> memref<4xf32, strided<[?], offset: ?>> {
    %0 = bufferization.to_tensor %arg0 : memref<4xf32, strided<[?], offset: ?>> to tensor<4xf32>
    %1 = "foo.bar"(%0) : (tensor<4xf32>) -> tensor<4xf32>
    %2 = bufferization.to_buffer %1 : tensor<4xf32> to memref<4xf32, strided<[?], offset: ?>>
    return %2 : memref<4xf32, strided<[?], offset: ?>>
  }
}
```

`to_tensor`/`to_buffer` 必须带 `restrict`（文档 `Bufferization.md:211` 讲语义，`:270` 讲 unknown op 场景）。不带会直接报错：

```text
$ mlir-opt restrict.mlir --one-shot-bufferize='bufferize-function-boundaries'
restrict.mlir:2:8: error: 'bufferization.to_tensor' op to_tensor ops without `restrict` are not supported by One-Shot Analysis
```

`restrict` 是给分析的承诺：没有另一个 `to_tensor`/`to_buffer`/`materialize_in_destination` 和它别名。分析因此可以只看 tensor IR，不必对整个程序做别名分析。

### 实验 5：真实的 qtx → linalg → bufferize

```text
$ /tmp/qtx-build/bin/qtx-opt /tmp/qtx-a.mlir --convert-qtx-to-linalg
#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @f(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = tensor.empty() : tensor<2x4xi8>
    %1 = linalg.generic {...} ins(%arg0 : tensor<2x4xf32>) outs(%0 : tensor<2x4xi8>) { ... } -> tensor<2x4xi8>
    %2 = tensor.empty() : tensor<2x4xf32>
    %3 = linalg.generic {...} ins(%1 : tensor<2x4xi8>) outs(%2 : tensor<2x4xf32>) { ... } -> tensor<2x4xf32>
    return %3 : tensor<2x4xf32>
  }
}
```

```text
$ /tmp/qtx-build/bin/qtx-opt /tmp/qtx-a.mlir --convert-qtx-to-linalg --one-shot-bufferize='bufferize-function-boundaries'
func.func @f(%arg0: memref<2x4xf32, strided<[?, ?], offset: ?>>) -> memref<2x4xf32> {
  %alloc = memref.alloc() alignment = 64 : memref<2x4xi8>
  linalg.generic {...} ins(%arg0 : memref<2x4xf32, strided<[?, ?], offset: ?>>) outs(%alloc : memref<2x4xi8>) { ... }
  %alloc_0 = memref.alloc() alignment = 64 : memref<2x4xf32>
  linalg.generic {...} ins(%alloc : memref<2x4xi8>) outs(%alloc_0 : memref<2x4xf32>) { ... }
  return %alloc_0 : memref<2x4xf32>
}
```

关键事实：**两次 alloc、零次 copy**。quantize 必须产出新的 i8 buffer（元素类型变了），dequantize 也必须产出新的 f32 buffer（结果要返回）；两个 `tensor.empty` destination 都被直接复用。再加 `--convert-linalg-to-loops` 就得到逐元素循环：

```text
%alloc = memref.alloc() alignment = 64 : memref<2x4xi8>
scf.for %arg1 = %c0 to %c2 step %c1 {
  scf.for %arg2 = %c0 to %c4 step %c1 {
    %0 = memref.load %arg0[%arg1, %arg2] : memref<2x4xf32, strided<[?, ?], offset: ?>>
    %1 = arith.extf %0 : f32 to f64
    %2 = arith.divf %1, %cst_7 : f64
```

（`cst_7` 是 `5.000000e-01 : f64`；完整循环见 `qtx-opt` 输出。）

qtx 的 matmul 链条更长一点：两个 i8 操作数先各经一个 `linalg.generic` 扩到 i32，`linalg.fill` 初始化 i32 累加器，`linalg.matmul` 写进这个 destination，最后一个 `linalg.generic` 饱和回 i8。用 `qtx_matmul.mlir`（`qtx.matmul` 直接喂给 `--convert-qtx-to-linalg --one-shot-bufferize='bufferize-function-boundaries'`）实测是 **4 个 alloc、0 个 copy**：两个扩展结果、i32 累加器、i8 结果各一个，`fill` 的 destination 被 `matmul` 复用。每一次分配都对应一次元素类型变化或纯新建，没有一个是因为 RaW 冲突。

```mlir
// /tmp/mlir-de-w6/qtx_matmul.mlir
func.func @m(%a: !qtx.qtensor<2x3xsi8, 5.000000e-01 : f32, 0 : i32>,
             %b: !qtx.qtensor<3x4xsi8, 2.500000e-01 : f32, 0 : i32>)
    -> !qtx.qtensor<2x4xsi8, 1.250000e-01 : f32, 0 : i32> {
  %0 = qtx.matmul %a, %b
      : !qtx.qtensor<2x3xsi8, 5.000000e-01 : f32, 0 : i32>,
        !qtx.qtensor<3x4xsi8, 2.500000e-01 : f32, 0 : i32>
     -> !qtx.qtensor<2x4xsi8, 1.250000e-01 : f32, 0 : i32>
  return %0 : !qtx.qtensor<2x4xsi8, 1.250000e-01 : f32, 0 : i32>
}
```

## qtx 为什么不做 `BufferizableOpInterface`

先把结论说清：**不是因为做不到，而是因为做了没有收益，还会把 qtx 的语义复制到第二套实现里。**

### 理由一：qtx op 没有 destination，in-place 无从谈起

qtx 的 6 个 op（`constant`/`quantize`/`dequantize`/`add`/`requantize`/`matmul`）都是 `Pure` 的值操作，没有 `outs`。`qtx.quantize` 的 ODS 定义（`qtx/include/qtx/IR/QtxOps.td:54`）只有 `input` 和 `round`：

```tablegen
def Qtx_QuantizeOp : Qtx_Op<"quantize", [Pure]> {
  let arguments = (ins TensorOf<[F32]>:$input, Qtx_DefaultRound:$round);
  let results = (outs Qtx_QTensorType:$result);
```

没有 destination，`getAliasingOpOperands(result)` 只能返回空；每个 result 都 `bufferizesToAllocation = true`。于是 one-shot 对每个 qtx op 都会插一次 alloc——和「先降 linalg 再 bufferize」的分配次数完全一样（quantize 一次、dequantize 一次、matmul 两次），但少了 linalg 的 DPS 复用机会。

### 理由二：降到 linalg 免费获得 DPS

qtx 的 lowering 用 `tensor.empty` 作为 `outs`（`qtx/lib/Conversion/QtxToLinalg.cpp:210`）：

```cpp
Value init = tensor::EmptyOp::create(builder, loc, resultType.getShape(),
                                     resultType.getElementType());
auto genericOp = linalg::GenericOp::create(
    builder, loc, TypeRange{resultType}, inputs, ValueRange{init},
    indexingMaps, iteratorTypes);
```

这一步把「值操作」翻译成「有 destination 的 DPS op」。one-shot 立刻能判断：`tensor.empty` 没有别的 user → destination 可复用 → 零 copy。如果 qtx 自己实现接口，反而要手工重建这套 destination 逻辑（或者永远 out-of-place）。

### 理由三：类型边界注定要新 buffer

`qtx.qtensor<2x4xsi8>` → `memref<2x4xi8>`，`tensor<2x4xf32>` → `memref<2x4xf32>`：量化/反量化都改变元素类型，buffer 不可能复用。one-shot 对这类 op 的正确决策就是「新 alloc」，而 linalg lowering 已经把这个决策编码进 `tensor.empty` 了。

### 理由四：接口面积与维护成本

真要做，需要补的不是一个 `bufferize` 方法，而是：

| 要补的东西 | 具体内容 | 为什么 |
|---|---|---|
| `TensorLikeType` 类型接口 | `verifyCompatibleBufferType`、`isTensorLike` | `!qtx.qtensor` 不是内建 tensor；`isa<TensorLikeType>` 要求注册 model（`BufferizationTypeInterfaces.td:18`） |
| `hasTensorSemantics` | 让 one-shot 认为 qtensor op 需要 bufferize | 默认实现只认 `TensorLikeType` operand/result |
| `getBufferType` | `!qtx.qtensor<SxE,s,z>` → `memref<SxE>`（含 layout 选择） | one-shot 要在不改 IR 的情况下预测 buffer 类型 |
| `bufferizesToAllocation` | quantize/dequantize/matmul 的 result 都返回 true | 没有 destination，必然新分配 |
| `getAliasingOpOperands` / `getAliasingValues` | 返回空（或 `add` 的 lhs/rhs MAYBE 别名？不，add 是新 buffer） | 决定 in-place 候选 |
| `bufferizesToMemoryRead/Write` | quantize 读 input；add 读 lhs/rhs；matmul 读 lhs/rhs | 冲突分析 |
| `bufferize` | 用 `getBuffer` 拿 buffer，建 memref 版 arith/linalg，`replaceOpWithBufferizedValues` | 真正改写 |
| `isWritable` / `isNotConflicting` / `verifyAnalysis` | 默认值可能够用，但要逐 op 确认 | 保守默认会多 copy |
| 函数边界类型转换 | `functionArgTypeConverterFn` 或 `unknownTypeConversion` | qtensor 跨函数时要变成 memref |
| 6 个 op 的 external model 注册 + 测试 | `DialectExtension` 或 `addInterfaces`，加 analysis/负控测试 | 不注册等于没实现 |

也就是说：**一个类型接口 + 6 个 op × 6~8 个方法 + 边界转换 + 测试**，换来的分配次数和「降 linalg 再 bufferize」一样，copy 次数还可能更多。规格书把它列为非目标（`qtx-spec.md:22`）是工程上的正确取舍。

### 什么时候值得重新考虑

- 如果 qtx 将来加入**带 destination 的 op**（例如 `qtx.add ins(%a, %b) outs(%c)`），in-place 才有意义；那时实现接口的收益才出现。
- 如果要在 qtx 层做 **tiling/fusion**，需要的是 `TilingInterface`（Ch 18），不是 `BufferizableOpInterface`。
- 如果 qtx 的类型设计成 `tensor` 的编码（encoding）而不是独立类型，bufferization 可以完全复用内建 tensor 的分析——那是另一条设计路线，Ch 15 讨论过类型参数化的取舍。

## 踩雷集锦

1. **用旧选项 `allow-return-allocs`**。24.0.0git 只有 `allow-return-allocs-from-loops`，旧名字直接报错：

   ```text
   <unknown>:0: error: <Pass-Options-Parser>: no such option allow-return-allocs

   <unknown>:0: error: failed to add `one-shot-bufferize` with options `bufferize-function-boundaries allow-return-allocs`
   ```

   而且语义也变了：函数返回 alloc 现在由 ownership 分析处理，不再是一个全局开关。

2. **忘了 `bufferize-function-boundaries`**。pass 会成功，但函数参数/返回仍是 tensor，边界插满 `to_buffer`/`to_tensor`（实验 4 的前半段）。下游 `convert-func-to-llvm` 看到 tensor 参数会失败或需要额外处理。看到「IR 里还有 tensor」先查这个 flag。

3. **non-bufferizable op 被 `allow-unknown-ops` 静默包住**。默认报 `op was not bufferized`；打开后变成 `to_tensor`/`to_buffer`，pass 成功但边界引入了 layout 约束（默认 fully dynamic）。这个 op 后续如果被别的 pass 降成 tensor op，bufferization 已经结束，没人再管它。

4. **`to_tensor` 忘了 `restrict`**。分析直接拒绝：`to_tensor ops without 'restrict' are not supported by One-Shot Analysis`。`restrict` 不是可选优化，是分析的前提。

5. **以为 bufferization 会顺手 dealloc**。文档明确说不负责（`Bufferization.md:67`）；不接 `--buffer-deallocation-pipeline` 就是每轮漏内存。实测 qtx 的中间 i8 buffer 只有接上 pipeline 才出现 `memref.dealloc`。

6. **循环里 yield 新 alloc 却没开 flag**。真实错误：`Yield operand #0 is not equivalent to the corresponding iter bbArg`。打开 `allow-return-allocs-from-loops` 才能过；但要想清楚每轮 alloc 的代价。

7. **照文档写 `getAliasingOpResult`**。本树文档（`Bufferization.md:353`）用的还是旧名，代码里是 `getAliasingValues`/`getAliasingOpOperands`；照抄编译失败。

8. **在分析之后改 IR**。`OneShotAnalysisState` 的注释说得很清楚：修改 IR 一般会使分析结果失效；新增 op 只有在随后被分析时才安全。不要在 analysis 和 bufferize 之间插自己的 rewrite。

## 对比与取舍

| 选择 | 什么时候用 | 代价 / 风险 |
|---|---|---|
| one-shot（有分析） | 默认；追求零 copy、in-place | 分析有编译期成本；依赖接口实现正确 |
| `copy-before-write` | 调试、接口不可信、快速打通 | 每个写都 alloc+copy（实验 3） |
| in-place | destination 无其他 user、可写 | 写坏旧值的风险由分析兜底；`isWritable=false` 时不可用 |
| out-of-place | RaW 冲突、destination 只读、跨函数返回 | 多一次 alloc+copy；可用 `buffer-deallocation-pipeline` 回收 |
| `bufferize-function-boundaries` 开 | 整个程序都要 memref（最终 lowering） | 递归调用受限；layout 选择影响 ABI |
| 关闭（默认） | 只想 bufferize 函数体、边界留给别的系统 | IR 里残留 tensor + `to_buffer`/`to_tensor` |
| `allow-unknown-ops` 开 | 渐进迁移、第三方 op 暂不支持 | 边界 layout 变 dynamic；pass 成功但可能不是最终形态 |
| qtx 实现 `BufferizableOpInterface` | op 有 destination、需要跨层 in-place | 接口面积大；本章论证当前收益为零 |
| qtx 先降 linalg 再 bufferize | 当前选择（v0.1） | 多一个 conversion pass；但语义单源、测试简单 |
| one-shot 后接 dealloc pipeline | 生产 pipeline | 额外的所有权分析；需要 `bufferization.dealloc` 支持 |

## 动手练习

1. **制造一次 copy**：把 `matmul.mlir` 的 `return %D` 改成 `return %C, %D`，预测 alloc/copy 数量，再跑 `--one-shot-bufferize='bufferize-function-boundaries'` 验证。把 `%C` 换成 `tensor.empty()` 再试一次，解释差异。
2. **读冲突注解**：用 `test-analysis-only print-conflicts` 跑 `conflict.mlir`，把 `C_0[DEF]`、`C_0[CONFL-WRITE]`、`C_0[READ]` 对应到源码里的 `wouldCreateReadAfterWriteInterference` 三个集合。
3. **边界实验**：对 `unknown.mlir` 分别跑「默认」「allow-unknown-ops」「allow-unknown-ops + function boundaries」三种组合，记录 tensor/memref 出现的位置，解释 `restrict` 缺失时的报错。
4. **qtx 全链路**：用 `/tmp/qtx-build/bin/qtx-opt /tmp/qtx-a.mlir --convert-qtx-to-linalg --one-shot-bufferize='bufferize-function-boundaries' --convert-linalg-to-loops` 得到最终循环，数一数 `memref.alloc` 和 `memref.copy` 的数量；再接 `--buffer-deallocation-pipeline`，确认哪个 alloc 被 dealloc。
5. **设计评审**：假设产品要求 qtx 支持 `qtx.add` 的 in-place 更新。写出 ODS 改动（加 `outs`）、`BufferizableOpInterface` 需要实现的方法、以及 one-shot 分析会如何决定是否复用 destination；说明为什么这会破坏 qtx 现有的 `Pure` 语义（提示：`Pure` + 写内存是矛盾的）。

## 本章重点整理

- bufferization 为每个 tensor result 选 buffer：复用 destination 或新 alloc；判断依据是整条 SSA use-def 链上的 RaW 冲突。
- `BufferizableOpInterface` 的方法必须**保守**：多报读/写/别名只多 copy，漏报会写坏数据。
- `bufferizesToMemoryRead/Write` 只对 tensor operand 调用；写方法只对有 aliasing value 的 operand 调用。
- one-shot 是 two-phase：先分析（`isInPlace` 集合、alias/equivalence 类），再改写（alloc/copy + memref op）。
- RaW 冲突 = definition + conflicting write + read；`print-conflicts` 的 `C_i[...]` 注解直接对应这三部分。
- 函数边界默认不 bufferize；`bufferize-function-boundaries` 打开后签名变 memref，否则边界是 `to_buffer`/`to_tensor`（必须 `restrict`）。
- one-shot 不 dealloc；`--buffer-deallocation-pipeline` 才补 `memref.dealloc`。
- qtx 不做 `BufferizableOpInterface`：没有 destination、类型边界必然新分配、降 linalg 已免费获得 DPS；实现接口只会增加维护面而不减少分配。

## 自我检核

- [ ] 我能解释为什么 `@only_d` 零 alloc、`@c_and_d` 一次 alloc+copy，以及这个差别来自哪条 use-def 链。
- [ ] 我能说出 `bufferizesToMemoryRead` 和 `bufferizesToMemoryWrite` 分别在什么 operand 上被调用。
- [ ] 我能把 `print-conflicts` 的 `DEF`/`CONFL-WRITE`/`READ` 注解对应到 `wouldCreateReadAfterWriteInterference` 的写集合和读集合。
- [ ] 我能解释 `bufferize-function-boundaries` 打开前后，`func.func` 签名和边界 op 的变化。
- [ ] 我能说出 `to_tensor`/`to_buffer` 的 `restrict` 为什么是分析前提，而不是可选优化。
- [ ] 我能解释 one-shot 为什么不管 dealloc，以及生产 pipeline 要补哪一步。
- [ ] 我能列出 qtx 若要实现 `BufferizableOpInterface`，在类型接口、类型预测、别名、读写、`bufferize`、函数边界和注册上各要补什么。
- [ ] 我能论证「qtx 先降 linalg」在分配次数上不输给直接实现接口。

## 延伸阅读

- **`mlir/docs/Bufferization.md`（本树）**：读 "What is One-Shot Bufferize?"、"Destination-Passing Style"、"Tensor / Buffer Boundary"、"Using One-Shot Bufferize"、"Debugging Buffer Copies" 五节；`getAliasingOpResult` 的旧名以代码为准。
- **`mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td`**：接口方法的权威定义；重点看 `:19` 的保守性要求和 `:230-300` 的 alias 语义（`Equivalent`/`Unknown`、DEFINITE/MAYBE）。
- **`mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp:1175-1200`、`:857-1050`**：RaW 冲突的收集与判定；对照 `print-conflicts` 的注解读最有效。
- **`mlir/lib/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.cpp:229-330`**：函数边界与调用的 `getBufferType`/`bufferize`；解释为什么跨函数需要 layout 协商。
- **`mlir/test/Dialect/Bufferization/Transforms/one-shot-bufferize.mlir`**：上游的 one-shot 行为测试；搜 `allow-return-allocs-from-loops`、`bufferize-function-boundaries` 能看到边界案例。
- **`mlir_dialect_engineering/qtx/lib/Conversion/QtxToLinalg.cpp:198-230`**：qtx 如何用 `tensor.empty` + `linalg.generic` 造出 DPS destination；这是「不做接口」论证的核心证据。
- **[Bufferization（官网）](https://mlir.llvm.org/docs/Bufferization/)**：与本地文档同源；注意版本差异。
- **[One-Shot Bufferize 设计文档（PDF）](https://discourse.llvm.org/uploads/short-url/5kckJ3DftYwQokG252teFgw3sYa.pdf)** 与 **[LLVM Dev Meeting 2023 tutorial](https://m-sp.org/downloads/llvm_dev_2023.pdf)**：分析算法与 in-place 决策的完整推导；本章只取了冲突判定这一支。

→ 下一章：[Ch 23 — 降到 LLVM dialect](./23-lowering-to-llvm.md)
