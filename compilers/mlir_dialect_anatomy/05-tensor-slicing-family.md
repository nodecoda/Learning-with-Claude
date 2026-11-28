# Ch 05 tensor 切片族：extract/insert/collapse/expand

> **目标**：掌握 `tensor.extract_slice` / `tensor.insert_slice` 的 offset/size/stride 语义与 rank-reducing 规则；理解 `tensor.collapse_shape` / `tensor.expand_shape` 的 reassociation；能预测 canonicalize 会折掉哪些 slice/insert 对；能解释它们 bufferize 成 `memref.subview` 的哪一步。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

Tiling、fusion、vectorization 的第一步都是“切一块”。在 tensor 世界里，切块不是指针运算，而是 `extract_slice`；写回不是 `memcpy`，而是 `insert_slice`。这两个 op 的 rank-reducing 语义，是 MLIR 类型错误的高发区：

- 你切了一个 `1×4` 的块，结果类型却写成 `tensor<1x4xf32>`，而 pass 期望 `tensor<4xf32>`。
- 你把一个 `tensor<4xf32>` 插回 `tensor<4x4xf32>`，忘了 `insert_slice` 的 source rank 可以小于 dest rank。
- 你把 `collapse_shape` 的 reassociation 写成 `[[0], [1]]`，以为它会“合并”，实际上它要求每组是连续的。

一句话：**切片族的契约是“view 的形状 + rank 的映射”，不是“复制数据”。**

## 先建立直觉：切片是 view，不是 copy

```text
tensor<8x8xf32>
   │ extract_slice [0,0] [4,4] [1,1]
   ▼
tensor<4x4xf32>   ← 这是原 tensor 的一个 view（值语义上是一个新值，但 bufferization 后是 subview）
   │ insert_slice into 另一个 tensor<8x8xf32>
   ▼
tensor<8x8xf32>   ← 写回后的新值
```

三个关键点：

1. **`extract_slice` 返回一个新 tensor 值**，不是指针；但在 bufferization 后，它通常变成 `memref.subview`，不复制数据。
2. **`insert_slice` 返回 dest 类型的新值**，不是原地修改；bufferization 后可能原地写，也可能 copy。
3. **rank 可以变**：`extract_slice` 可以丢掉 size-1 的维（rank-reducing）；`insert_slice` 可以把低 rank 的 source 插回高 rank 的 dest（rank-expanding）。

## `tensor.extract_slice`：offset / size / stride

语法：

```mlir
%0 = tensor.extract_slice %src[%o0, %o1] [%s0, %s1] [%t0, %t1]
     : tensor<8x8xf32> to tensor<4x4xf32>
```

三段参数：

| 参数 | 含义 | 静态写法 | 动态写法 |
|---|---|---|---|
| offsets | 起始下标 | `0` | `%o`（`index`） |
| sizes | 每维取多少 | `4` | `%s`（`index`） |
| strides | 每维步长 | `1` | `%t`（`index`） |

结果类型可以是 rank-reduced：

```mlir
// 取一行：source 是 4x4，结果丢掉第 0 维（size 1）
%0 = tensor.extract_slice %src[0, 0] [1, 4] [1, 1]
     : tensor<4x4xf32> to tensor<4xf32>
```

这不是“reshape”，是“结果的 rank 比 source 少 1”。verifier 用 `computeRankReductionMask` 检查：被丢掉的维必须是 size 1，剩下的维必须和 source 的对应维匹配（`TensorOps.cpp:2529`）。

### 什么时候可以 rank-reduce

规则（简化）：

- 结果 rank ≤ source rank。
- 被丢掉的维，size 必须是 1。
- 结果中保留的维，必须按顺序对应 source 中未丢掉的维。
- 静态 size 必须和 source 的静态维兼容；动态 size 用 SSA 值。

```mlir
// 合法：丢掉第 0 维（size 1）
tensor.extract_slice %t[0, 0] [1, 4] [1, 1] : tensor<4x4xf32> to tensor<4xf32>

// 合法：不丢维
tensor.extract_slice %t[0, 0] [1, 4] [1, 1] : tensor<4x4xf32> to tensor<1x4xf32>

// 非法：想丢掉 size 4 的维
tensor.extract_slice %t[0, 0] [4, 1] [1, 1] : tensor<4x4xf32> to tensor<1xf32>
```

第三条会过不了 verifier，因为被丢掉的维 size 是 4，不是 1。

## `tensor.insert_slice`：把 source 写进 dest

语法：

```mlir
%0 = tensor.insert_slice %src into %dst[%o0, %o1] [%s0, %s1] [%t0, %t1]
     : tensor<4x4xf32> into tensor<8x8xf32>
```

- `%src` 是 source；`%dst` 是 destination。
- 结果类型 = `%dst` 的类型。
- `%src` 的 rank 可以小于 `%dst` 的 rank（rank-expanding）：比如把 `tensor<4xf32>` 插进 `tensor<4x4xf32>` 的一行。
- verifier 检查 source 的 shape 和 slice 的 size 是否匹配（`TensorOps.cpp:2910`）。

```mlir
// 把一行插回 4x4 的第 0 行
%0 = tensor.insert_slice %row into %dst[0, 0] [1, 4] [1, 1]
     : tensor<4xf32> into tensor<4x4xf32>
```

### `extract_slice` + `insert_slice` 的恒等折叠

最常用的 canonicalization：如果 `extract_slice` 取的是整个 tensor，紧接着 `insert_slice` 插回同一个位置，那么这对 op 可以折掉。

```mlir
func.func @roundtrip(%t: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = tensor.extract_slice %t[0, 0] [8, 8] [1, 1]
       : tensor<8x8xf32> to tensor<8x8xf32>
  %1 = tensor.insert_slice %0 into %t[0, 0] [8, 8] [1, 1]
       : tensor<8x8xf32> into tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}
```

```bash
"$MLIR/mlir-opt" --canonicalize slice.mlir
```

```text
module {
  func.func @roundtrip(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
    return %arg0 : tensor<8x8xf32>
  }
}
```

这条折叠是 tiling/fusion 能收敛的关键：tile 切出来又插回去，不应该留下 IR。

## `tensor.collapse_shape` / `tensor.expand_shape`：reassociation

这两个 op 是“reshape”的结构化版本。它们不改变元素顺序，只改变 rank 的分组。

### `collapse_shape`：合并相邻维

```mlir
%0 = tensor.collapse_shape %t[[0, 1]]
     : tensor<4x8xf32> into tensor<32xf32>
```

- `[[0, 1]]` 是 reassociation：第 0 组包含 source 的第 0、1 维。
- 合并后的 size 是组内 size 的乘积（4×8=32）。
- 每组必须是**连续的**维；不能 `[[0, 2], [1]]`。
- 结果可以是动态：`tensor<?x8xf32>` → `tensor<?xf32>`。

### `expand_shape`：拆开一维

```mlir
%0 = tensor.expand_shape %t[[0, 1]] output_shape [4, 8]
     : tensor<32xf32> into tensor<4x8xf32>
```

- `[[0, 1]]` 是 reassociation：source 的第 0 维拆成结果的第 0、1 维。
- `output_shape` 给出拆分后的 shape；动态维用 SSA 值。
- 拆分的乘积必须等于原维 size；否则 verifier 报错（`TensorOps.cpp:2095`）。
- `collapse_shape` 的 verifier 在 `TensorOps.cpp:2132`。

### 为什么不用 `tensor.reshape`

`tensor.reshape` 接受一个 shape tensor，更通用，但也更难分析：

```mlir
%0 = tensor.reshape %t(%shape) : tensor<4x8xf32> to tensor<?x?xf32>
```

`collapse_shape`/`expand_shape` 把 reassociation 写成静态属性，pass 可以直接读；`reshape` 的 shape 是运行时值，分析更难。所以 tiling/fusion 更偏好前两者。

## `tensor.extract` / `tensor.insert`：标量元素

```mlir
%v = tensor.extract %t[%i, %j] : tensor<4x8xf32>
%t2 = tensor.insert %v into %t[%i, %j] : tensor<4x8xf32>
```

- `extract` 读一个元素，返回 element type。
- `insert` 写一个元素，返回同类型 tensor。
- 它们是标量级操作，不是切片；大量使用时通常会被 vectorization/lowering 消掉。

## bufferization：切片变成 subview

`extract_slice` 在 bufferization 后通常变成 `memref.subview`：

```mlir
func.func @slice(%t: tensor<8x8xf32>) -> tensor<4x4xf32> {
  %0 = tensor.extract_slice %t[0, 0] [4, 4] [1, 1]
       : tensor<8x8xf32> to tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}
```

```bash
"$MLIR/mlir-opt" --one-shot-bufferize="bufferize-function-boundaries" slice-buf.mlir
```

```text
module {
  func.func @slice(%arg0: memref<8x8xf32, strided<[?, ?], offset: ?>>)
      -> memref<4x4xf32, strided<[?, ?], offset: ?>> {
    %subview = memref.subview %arg0[0, 0] [4, 4] [1, 1]
        : memref<8x8xf32, strided<[?, ?], offset: ?>> to
          memref<4x4xf32, strided<[?, ?], offset: ?>>
    return %subview : memref<4x4xf32, strided<[?, ?], offset: ?>>
  }
}
```

注意：`extract_slice` 没有变成 `memref.alloc` + copy；它变成了 `memref.subview`，是 view。`insert_slice` 则可能变成 `memref.subview` + `memref.copy`，或者在能证明不重叠时原地写。

`collapse_shape`/`expand_shape` 对应 `memref.collapse_shape`/`memref.expand_shape`；它们也不复制数据，只改 view 的 shape。

## 踩雷集锦

1. **rank-reducing 结果类型写错**：丢掉的维必须是 size 1；`tensor<4x4xf32>` 切 `[1,4]` 可以变 `tensor<4xf32>`，切 `[4,1]` 不能变 `tensor<1xf32>`。
2. **把 `extract_slice` 当 copy**：它是 view；bufferization 后通常不复制。
3. **忘记 `insert_slice` 的结果类型是 dest 类型**：不是 source 类型。
4. **reassociation 不连续**：`collapse_shape`/`expand_shape` 的每组必须是连续维。
5. **静态/动态混用错误**：静态 size 用整数，动态 size 用 `index` SSA；不要混。
6. **stride 写 0 或负值**：切片 stride 的语义是正步长；0/负值不是这个 op 的契约。
7. **在 `extract_slice` 之后直接读 `tensor.empty` 的源**：源内容未定义；先写再用。
8. **以为 `collapse_shape` 会改元素顺序**：它只改 rank 分组，元素顺序不变。

## 动手练习

1. **rank-reducing 判断**：对 `tensor<4x4xf32>`，判断 `[1,4]→tensor<4xf32>`、`[4,1]→tensor<1xf32>`、`[2,2]→tensor<2x2xf32>` 是否合法，并用 `mlir-opt` 验证。
2. **恒等折叠**：跑本章的 `slice.mlir`，确认 `extract_slice` + `insert_slice` 折成 `return %arg0`。
3. **collapse/expand**：把 `tensor<4x8x16xf32>` collapse 成 `tensor<32x16xf32>`，再 expand 回去；写出 reassociation。
4. **bufferize**：跑 `slice-buf.mlir`，确认 `extract_slice` 变成 `memref.subview`。
5. **写回**：构造一个 `insert_slice`，把 `tensor<4xf32>` 插进 `tensor<4x4xf32>` 的第 0 行；跑 `mlir-opt` 确认 rank-expanding 合法。
6. **找 verifier**：在 `TensorOps.cpp` 里找 `ExtractSliceOp::verify:2529`、`InsertSliceOp::verify:2910`、`ExpandShapeOp::verify:2095`、`CollapseShapeOp::verify:2132`，读它们的检查顺序。

## 本章重点整理

- **切片是 view**：`extract_slice`/`insert_slice` 在 tensor 层是值，在 buffer 层是 `subview`。
- **rank-reducing**：`extract_slice` 可以丢掉 size 1 的维；结果 rank 可以小于 source。
- **rank-expanding**：`insert_slice` 的 source rank 可以小于 dest；结果类型是 dest 类型。
- **reassociation**：`collapse_shape`/`expand_shape` 把连续维分组/拆开；不改变元素顺序。
- **恒等折叠**：整块 `extract_slice` + `insert_slice` 会折掉，这是 tiling/fusion 收敛的基础。

## 自我检核

- [ ] 能写出 `extract_slice` 的三段参数（offset/size/stride）
- [ ] 能判断一个 rank-reducing 结果类型是否合法
- [ ] 能解释 `insert_slice` 的结果类型为什么是 dest 类型
- [ ] 能写出 `collapse_shape`/`expand_shape` 的 reassociation
- [ ] 能预测 `extract_slice` bufferize 成什么
- [ ] 知道 `extract_slice` + `insert_slice` 什么时候会折掉
- [ ] 能说出至少三个 rank/reshape 的踩雷点

## 延伸阅读

- **[MLIR 官方文档：Tensor Dialect](https://mlir.llvm.org/docs/Dialects/TensorOps/)**
  - **读哪里**：`extract_slice`、`insert_slice`、`collapse_shape`、`expand_shape`。
  - **和本章的关联**：本章的语法和 rank 规则都来自这里。

- **[MLIR 源码：`TensorOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td)**
  - **读哪里**：`Tensor_ExtractSliceOp:362`、`Tensor_InsertSliceOp:821`、`Tensor_ExpandShapeOp:1091`、`Tensor_CollapseShapeOp:1176`。
  - **学什么**：`Tensor_OpWithOffsetSizesAndStrides` 的参数声明、verifier、assemblyFormat。

- **[MLIR 源码：`TensorOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp)**
  - **读哪里**：`ExtractSliceOp::verify:2529`、`InsertSliceOp::verify:2910`、`ExpandShapeOp::verify:2095`、`CollapseShapeOp::verify:2132`。
  - **学什么**：rank-reducing 的 mask 计算、reassociation 的连续性检查。

- **[MLIR 文档：Bufferization](https://mlir.llvm.org/docs/Bufferization/)**
  - **读哪里**：`tensor.extract_slice` 到 `memref.subview` 的转换。
  - **和本章的关联**：解释“view 不复制”在 buffer 层怎么实现。

---

切片族结束。下一章处理三个“边界形状” op：`tensor.pad`、`tensor.pack`/`unpack`、`tensor.gather`/`scatter`。它们是 tiling、conv、embedding 的常用构件，也是 verifier 最容易报错的地方。

→ [Ch 06 tensor 的 pad/pack/gather/scatter](./06-tensor-pad-pack-and-scatter.md)
