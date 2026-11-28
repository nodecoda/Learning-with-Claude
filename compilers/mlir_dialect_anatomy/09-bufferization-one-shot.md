# Ch 09 Bufferization：one-shot 分析、冲突与 DPS 约束

> **目标**：理解 tensor 世界到 buffer 世界的桥。学完本章，你能说出 `BufferizableOpInterface` 的关键方法、one-shot bufferize 的四步流程、什么情况会插入 copy、`tensor.empty` 怎么变成 `memref.alloc`，以及函数边界上的 tensor 为什么会变成 `strided<[?], offset: ?>` 的 memref。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

`tensor` 是值语义，`memref` 是地址语义。要让程序真正跑起来，必须把 tensor 变成 memref——这就是 bufferization。它不是“改个类型”，而是一次**别名分析 + 冲突检测 + copy 插入**：

- 哪些 tensor 可以原地写成 memref？
- 哪些 tensor 被多个 op 读，不能原地写？
- 哪里必须插 copy，否则结果错？
- 函数边界上的 tensor 参数，怎么变成 memref descriptor？

One-shot bufferize 就是这套分析的工业实现。读懂它，你才能解释“为什么这里多了一个 `memref.alloc`”“为什么这里多了一次 `memref.copy`”。

## 先建立直觉：tensor 是“值”，buffer 是“地址”

```text
tensor 世界：
  %out = linalg.matmul ins(%A, %B) outs(%C) -> tensor<4x16xf32>

buffer 世界：
  %alloc = memref.alloc() : memref<4x16xf32>
  linalg.matmul ins(%A_buf, %B_buf) outs(%alloc) : memref<...>
  return %alloc
```

关键问题：`%C` 能不能直接变成 `%alloc`？答案是“看情况”：

- 如果 `%C` 只被这个 matmul 写，且没有其他读者，可以原地写。
- 如果 `%C` 还被别的 op 读，原地写会破坏那个读者的输入，必须 copy。
- 如果 `%C` 是函数参数，bufferization 不能假设它可写，必须保守处理。

One-shot bufferize 就是自动做这个判断。

## `BufferizableOpInterface`：op 的“可 bufferize 合同”

定义在 `mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td`。关键方法：

| 方法 | 回答的问题 |
|---|---|
| `bufferizesToAllocation` | 这个 op 的结果是否需要新分配？ |
| `bufferizesToMemoryRead` | 这个 op 是否读某个 operand 的内存？ |
| `bufferizesToMemoryWrite` | 这个 op 是否写某个 operand 的内存？ |
| `getAliasingOpOperands` | 这个 op 的结果和哪些 operand 别名？ |
| `getAliasingValues` | 这个 op 的 operand 和哪些值别名？ |
| `isWritable` | 这个 operand 是否可以被原地写？ |
| `mustBufferizeInPlace` | 这个 op 是否必须原地 bufferize？ |
| `bufferize` | 实际执行 bufferization 的 rewrite。 |
| `getBufferType` | 给定 tensor 类型，返回 buffer 类型。 |

这些方法共同定义了一个 op 的“别名/读写合同”。One-shot analysis 就是收集这些合同，然后做冲突检测。

## One-shot bufferize 的四步

```text
1. 收集 alias 信息
   tensor value → 一组 aliasing OpOperands（通过 getAliasingValues）
2. 收集读写信息
   每个 op 的 operand → read/write（通过 bufferizesToMemoryRead/Write）
3. 冲突检测
   如果一个 value 被原地写，同时被另一个 op 读/写，且顺序不安全 → conflict
4. 插入 copy
   在冲突的读之前插 bufferization.clone / memref.alloc + memref.copy
```

源码入口：

- `mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp`：分析。
- `mlir/lib/Dialect/Bufferization/Transforms/Bufferize.cpp`：`bufferizeOp`。
- `mlir/lib/Dialect/Bufferization/Transforms/OneShotModuleBufferize.cpp`：模块级 bufferize。
- `mlir/lib/Dialect/Bufferization/Transforms/TensorCopyInsertion.cpp`：copy 插入。
- `mlir/lib/Dialect/Bufferization/Transforms/EmptyTensorElimination.cpp`：消掉 `tensor.empty`。

## 冲突的实测：重叠的 `insert_slice`

下面这个函数把 `%t[1..5]` 写到 `%t[0..4]`，源和目标重叠：

```mlir
func.func @overlap(%t: tensor<8xf32>) -> tensor<8xf32> {
  %0 = tensor.extract_slice %t[1] [4] [1] : tensor<8xf32> to tensor<4xf32>
  %1 = tensor.insert_slice %0 into %t[0] [4] [1] : tensor<4xf32> into tensor<8xf32>
  return %1 : tensor<8xf32>
}
```

如果原地写，`%t[0]` 会先被写，然后读 `%t[1]` 时已经变了。One-shot bufferize 检测到冲突，插入 copy：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize="bufferize-function-boundaries" overlap.mlir
```

```text
%subview = memref.subview %arg0[1] [4] [1] : ...
%alloc = memref.alloc() alignment = 64 : memref<4xf32>
memref.copy %subview, %alloc : ...
%subview_0 = memref.subview %arg0[0] [4] [1] : ...
memref.copy %alloc, %subview_0 : ...
return %arg0 : ...
```

读法：

- `%alloc` + 第一次 `memref.copy`：把源 slice 复制到临时 buffer。
- 第二次 `memref.copy`：把临时 buffer 写到目标 slice。
- 如果没有冲突，第二次 copy 可能直接原地写，不需要 `%alloc`。

这就是“冲突 → copy”的完整链路。

## `tensor.empty` 的命运

`tensor.empty` 在 bufferization 里有三种命运：

1. **被消掉**：如果它只作为 DPS 的 `outs`，且后续被完整覆盖，`eliminate-empty-tensors` 可以删掉它。
2. **变成 `bufferization.alloc_tensor`**：`empty-tensor-to-alloc-tensor` 把 `tensor.empty` 转成 `alloc_tensor`；后者是“显式分配”的 bufferization op。
3. **变成 `memref.alloc`**：在 bufferize 之后，`alloc_tensor` 变成 `memref.alloc`。

本机实测（Ch 04 的例子）：

```text
%init = tensor.empty() : tensor<4xf32>
...
%alloc = memref.alloc() alignment = 64 : memref<4xf32>
linalg.generic ... outs(%alloc : memref<4xf32>)
```

注意：`memref.alloc` 带了 `alignment = 64`。这是 bufferization 的默认对齐策略，方便后续 vectorization。

## 函数边界：tensor 变成什么 memref

`bufferize-function-boundaries` 会把 `func.func` 的 tensor 参数/返回值转成 memref。问题：tensor 没有 layout，memref 必须有。bufferization 的选择是**保守的 strided layout**：

```text
tensor<4xf32> → memref<4xf32, strided<[?], offset: ?>>
```

为什么是 `?`？因为函数调用者可能传入任意 layout 的 memref；bufferization 不能假设它是 identity。于是：

- 函数内部对参数做 `memref.cast`，把它变成需要的 layout。
- 返回值如果是一个新分配的 identity memref，会 `memref.cast` 成函数签名的 strided 类型。

本机实测（Ch 04 的输出）：

```text
func.func @add(%arg0: memref<4xf32, strided<[?], offset: ?>>,
               %arg1: memref<4xf32, strided<[?], offset: ?>>) -> memref<4xf32> {
  %alloc = memref.alloc() alignment = 64 : memref<4xf32>
  ...
  return %alloc : memref<4xf32>
}
```

返回类型是 `memref<4xf32>`，但函数签名是 `strided<[?], offset: ?>`；中间会有一个 `memref.cast`（canonicalize 后可能消掉或保留）。

## `to_tensor` / `to_buffer`：边界 materialization

`bufferization.to_tensor`（`BufferizationOps.td:343`）把 buffer 变成 tensor：

```mlir
%t = bufferization.to_tensor %m restrict writable : memref<4xf32> to tensor<4xf32>
```

- `restrict`：承诺没有其他 `to_tensor` 别名同一个 memref；one-shot bufferize 只支持带 `restrict` 的 `to_tensor`。
- `writable`：产生的 tensor 可写；否则只能读。
- 它在 bufferize 后通常**折掉**（tensor 和 buffer 是同一块内存）。

`bufferization.to_buffer`（`BufferizationOps.td:425`）把 tensor 变成 buffer：

```mlir
%m = bufferization.to_buffer %t : tensor<4xf32> to memref<4xf32>
```

- 它可能插入 copy，因为 tensor 的 buffer 不一定能直接当 memref 用。
- 本机实测：`to_buffer` 在 bufferize 后变成 `memref.alloc` + `memref.copy`。

这两个 op 是“tensor 世界”和“buffer 世界”的边界 materialization；它们不是普通的 cast。

## DPS 约束：为什么 `outs` 重要

One-shot bufferize 的原地写依赖 DPS：

- DPS op 的结果和 `outs` 别名；bufferization 可以把 `outs` 直接当目标 buffer。
- 非 DPS op（比如 `tensor.extract_slice`）没有 `outs`，它的结果不能被原地写；只能读。
- 如果非 DPS op 的结果被写，bufferization 必须分配新 buffer。

所以“写一个可 bufferize 的 op”≈“实现 DPS + `BufferizableOpInterface`”。这也是 Ch 04 强调 DPS 的原因。

## 常用 pipeline

```bash
# 只做 one-shot bufferize
"$MLIR/mlir-opt" --one-shot-bufferize="bufferize-function-boundaries" input.mlir

# 先消掉 tensor.empty，再 bufferize
"$MLIR/mlir-opt" --eliminate-empty-tensors --one-shot-bufferize="bufferize-function-boundaries" input.mlir

# bufferize 后提升到栈
"$MLIR/mlir-opt" --one-shot-bufferize="bufferize-function-boundaries" \
  --promote-buffers-to-stack input.mlir
```

常见选项：

| 选项 | 作用 |
|---|---|
| `bufferize-function-boundaries` | 函数参数/返回值也转成 memref |
| `allow-unknown-ops` | 允许不可 bufferize 的 op 留在 IR 里（调试用） |
| `copy-before-write` | 保守策略：写之前先 copy |
| `no-analysis` | 跳过分析（不推荐） |
| `test-analysis-only` | 只跑分析，不 rewrite |

## 踩雷集锦

1. **把 bufferization 当类型转换**：它是别名分析 + copy 插入；不是 `tensor` → `memref` 的免费 cast。
2. **以为 `tensor.empty` 一定变成 `memref.alloc`**：它可能被消掉；取决于使用方式。
3. **忽略冲突**：重叠的 `insert_slice` 会插 copy；不插就是错。
4. **函数边界布局假设**：tensor 参数变成 `strided<[?], offset: ?>`；不要假设 identity。
5. **`to_tensor` 没加 `restrict`**：one-shot bufferize 会拒绝；它需要别名承诺。
6. **`to_buffer` 以为免费**：它可能插 `memref.alloc` + copy。
7. **非 DPS op 想原地写**：没有 `outs`，bufferization 不能复用目的地。
8. **`allowUnknownOps` 留在生产 pipeline**：会让 IR 不再可 bufferize；只用于调试。
9. **忘记 `alignment`**：`memref.alloc` 默认带 64 字节对齐；手写 alloc 可能破坏 vectorization 假设。

## 动手练习

1. **跑冲突案例**：跑本章的 `overlap.mlir`，指出 `%alloc` 和两次 `memref.copy` 各自的作用。
2. **去掉冲突**：把 `extract_slice` 的 offset 改成 `0`（源和目标不重叠），再 bufferize；看 copy 是否消失。
3. **matmul**：写一个 `linalg.matmul`，跑 `one-shot-bufferize`；指出 `tensor.empty` 变成了什么。
4. **函数边界**：写一个 `func.func` 接收 `tensor<4xf32>` 并返回 `tensor<4xf32>`，bufferize 后看参数/返回值类型。
5. **to_tensor**：写 `bufferization.to_tensor %m restrict writable`，bufferize；确认它折掉了。
6. **to_buffer**：写 `bufferization.to_buffer %t`，bufferize；确认它插了 copy。
7. **找源码**：在 `OneShotAnalysis.cpp` 里找冲突检测的入口，在 `TensorCopyInsertion.cpp` 里找 copy 插入的逻辑。

## 本章重点整理

- **bufferization 是别名分析 + copy 插入**：不是免费类型转换。
- **`BufferizableOpInterface`**：`bufferizesToMemoryRead/Write`、`getAliasingValues`、`isWritable`、`bufferize`。
- **冲突 → copy**：重叠的读写会插 `memref.alloc` + `memref.copy`。
- **`tensor.empty` 可能被消掉**：`eliminate-empty-tensors` / `alloc_tensor` / `memref.alloc` 三条路。
- **函数边界是保守 layout**：`strided<[?], offset: ?>`。
- **`to_tensor`/`to_buffer` 是 materialization**：一个折掉，一个可能插 copy。

## 自我检核

- [ ] 能说出 `BufferizableOpInterface` 的至少五个方法
- [ ] 能解释 one-shot bufferize 的四步
- [ ] 能判断一个重叠的 `insert_slice` 为什么会插 copy
- [ ] 能说出 `tensor.empty` 的三种命运
- [ ] 能解释函数边界的 tensor 为什么变成 `strided<[?], offset: ?>`
- [ ] 能说出 `to_tensor` 的 `restrict`/`writable` 含义
- [ ] 知道 DPS 和 bufferization 的关系

## 延伸阅读

- **[MLIR 文档：Bufferization](https://mlir.llvm.org/docs/Bufferization/)**
  - **读哪里**：One-Shot Bufferize、`BufferizableOpInterface`、copy insertion。
  - **和本章的关联**：本章的流程就是这份文档的实现版。

- **[MLIR 源码：`BufferizableOpInterface.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td)**
  - **读哪里**：接口方法、默认实现、alias 契约。
  - **学什么**：一个 op 怎么声明“我可 bufferize”。

- **[MLIR 源码：`OneShotAnalysis.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Bufferization/Transforms/OneShotAnalysis.cpp)**
  - **读哪里**：alias 信息收集、冲突检测、`AnalysisState`。
  - **学什么**：one-shot 分析的真实实现。

- **[MLIR 源码：`TensorCopyInsertion.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Bufferization/Transforms/TensorCopyInsertion.cpp)**
  - **读哪里**：copy 插入的决策逻辑。
  - **学什么**：为什么冲突案例会插 `memref.alloc` + copy。

- **[MLIR 源码：`BufferizationOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Bufferization/IR/BufferizationOps.td)**
  - **读哪里**：`alloc_tensor:28`、`to_tensor:343`、`to_buffer:425`、`clone:161`。
  - **学什么**：边界 materialization 的语义和限制。

---

Bufferization 讲完了。下一章处理边界案例：函数边界、alias/escape、layout conflict、`to_tensor`/`to_buffer` 的放置，以及一条从 tensor 到 LLVM 的完整链路。

→ [Ch 10 tensor↔memref 边界案例](./10-tensor-memref-boundary-cases.md)
