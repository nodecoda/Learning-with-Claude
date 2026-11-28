# Ch 08 memref view 族：subview/cast/reinterpret/reshape

> **目标**：掌握 `memref.subview` 的 offset/size/stride 与结果 layout 推导、`memref.cast` 的兼容性规则、`memref.reinterpret_cast` 的“无检查重解释”，以及 `reshape`/`collapse_shape`/`expand_shape`/`transpose`/`view` 的边界。学完本章，你能读懂 `subview` verifier 那句“expected result type to be ...”到底在算什么。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

View 族是 `memref` 里最容易出 bug 的地方，因为每个 op 都在改 descriptor，而 verifier 必须精确算出“改完之后的 layout 应该长什么样”。

你会在这些地方卡住：

- `memref.subview` 的结果类型写错一位 offset，verifier 直接拒绝；
- `memref.cast` 把 `strided<[8,1], offset:9>` 转成 identity，verifier 说 “cast incompatible”；
- `memref.reinterpret_cast` 能过 verifier，但运行时越界；
- `memref.reshape` 的 shape 是运行时值，pass 无法静态分析。

一句话：**view 族不改数据，只改“怎么解释这块内存”；verifier 在守“新解释是否合法”。**

## 先建立直觉：descriptor 的算术

```text
原始 memref<8x8xf32> (identity):
  base = P
  offset = 0
  sizes = [8, 8]
  strides = [8, 1]

subview [1,1] [4,4] [1,1]:
  new offset = 1*8 + 1*1 = 9
  new sizes = [4, 4]
  new strides = [8, 1]
  → memref<4x4xf32, strided<[8, 1], offset: 9>>
```

`subview` 的 verifier 就是做这个算术，然后要求你写的 result type 和它算出来的一致（或是一个合法的 rank-reduced 版本）。

## `memref.subview`：最严格的 view

语法（`SubViewOp:2155`）：

```mlir
%0 = memref.subview %m[1, 1] [4, 4] [1, 1]
     : memref<8x8xf32> to memref<4x4xf32, strided<[8, 1], offset: 9>>
```

三段参数和 tensor 的 `extract_slice` 一样：offsets、sizes、strides。但结果类型必须写对 layout。

### verifier 在算什么

`SubViewOp::verify`（`MemRefOps.cpp:3384`）会：

1. 检查 offsets/sizes/strides 的长度 = source rank。
2. 计算新的 offset：`source_offset + Σ(offset[i] * source_stride[i])`。
3. 计算新的 sizes 和 strides。
4. 要求 result type 的 layout 和计算结果一致，或者是一个 rank-reduced 版本。

本机实测：故意写 `offset: ?`，verifier 会告诉你精确的期望类型：

```text
error: expected result type to be 'memref<4x4xf32, strided<[8, 1], offset: 9>>'
       or a rank-reduced version. (mismatch of result layout),
       but got 'memref<4x4xf32, strided<[8, 1], offset: ?>>'
```

这条错误信息就是“descriptor 算术”的答案：offset 9 = 1×8 + 1。

### rank-reducing subview

`subview` 可以丢掉 size-1 的维：

```mlir
%0 = memref.subview %m[1, 0] [1, 8] [1, 1]
     : memref<8x8xf32> to memref<8xf32, strided<[1], offset: 8>>
```

- 丢掉的第 0 维 size 是 1。
- 保留的第 1 维 stride 是 1。
- 新 offset = 1×8 + 0 = 8。

写错同样会被 verifier 拒绝：

```text
error: expected result type to be 'memref<1x8xf32, strided<[8, 1], offset: 8>>'
       or a rank-reduced version. ...
```

注意：verifier 的期望类型是**未 rank-reduce** 的 `memref<1x8xf32, ...>`；你写 `memref<8xf32, ...>` 也合法，因为它是 rank-reduced 版本。关键是 offset/sizes/strides 必须对。

## `memref.cast`：兼容性，不是任意转换

```mlir
%0 = memref.cast %m : memref<4x4xf32> to memref<4x4xf32, strided<[4, 1], offset: 0>>
```

这是合法的：identity 就是 `strided<[4,1], offset: 0>`。

但：

```mlir
%0 = memref.cast %m : memref<4x4xf32, strided<[8, 1], offset: 9>> to memref<4x4xf32>
```

会失败：

```text
error: 'memref.cast' op operand type 'memref<4x4xf32, strided<[8, 1], offset: 9>>'
       and result type 'memref<4x4xf32>' are cast incompatible
```

规则（`CastOp::areCastCompatible`，`MemRefOps.cpp:738`）：

- rank 必须相同（或目标 unranked）。
- element type 必须相同。
- memory space 必须兼容。
- layout 必须兼容：静态 layout 必须一致；目标可以是更动态的 layout（比如 `strided<[?, ?], offset: ?>`），但不能从动态“猜”成静态。

`memref.cast` 是**免费的**：它只改类型，不产生代码。这是 bufferization 后函数边界上常见的“layout 适配”。

## `memref.reinterpret_cast`：无检查重解释

```mlir
%0 = memref.reinterpret_cast %m to offset: [0], sizes: [2, 8], strides: [4, 1]
     : memref<4x4xf32> to memref<2x8xf32, strided<[4, 1], offset: 0>>
```

- 它允许你写任意 offset/sizes/strides。
- verifier 只检查类型/layout 的语法，不检查“新 view 是否在原始 buffer 内”。
- 越界是 UB。

它常用于：

- `memref.view`：从字节 buffer 构造 memref。
- `memref.transpose`：交换维。
- 手写 buffer 重解释（比如把 `4x4` 看成 `2x8`）。

## `memref.reshape` / `collapse_shape` / `expand_shape` / `transpose`

### `memref.reshape`

```mlir
%0 = memref.reshape %m(%shape) : memref<4x4xf32> to memref<?x?xf32>
```

- shape 是运行时 tensor；结果 layout 由 `memref.reshape` 决定（通常是 identity）。
- 因为 shape 是动态的，pass 很难静态分析；tiling/fusion 更偏好 `collapse_shape`/`expand_shape`。

### `collapse_shape` / `expand_shape`

```mlir
%0 = memref.collapse_shape %m[[0, 1]] : memref<4x8xf32> into memref<32xf32>
%1 = memref.expand_shape %m[[0, 1]] output_shape [4, 8] : memref<32xf32> into memref<4x8xf32>
```

- 和 tensor 版本语义一样：reassociation 必须是连续维。
- verifier 在 `MemRefOps.cpp:2649`（expand）和 `:2917`（collapse）。
- 它们不复制数据；但要求 layout 满足“可合并/可拆分”的条件。

### `memref.transpose`

```mlir
%0 = memref.transpose %m (d0, d1) -> (d1, d0) : memref<4x8xf32> to memref<8x4xf32, strided<[1, 8]>>
```

- 交换维，layout 的 strides 也跟着交换。
- verifier 在 `MemRefOps.cpp:3884`。

### `memref.view`

```mlir
%0 = memref.view %buffer[%offset][] : memref<1024xi8> to memref<4x4xf32>
```

- 从字节 buffer 构造 memref；offset 是字节偏移。
- verifier 在 `MemRefOps.cpp:3933`；它检查字节数是否够。

## interfaces：view 族共享的契约

| Interface | 作用 | 典型实现者 |
|---|---|---|
| `ViewLikeOpInterface` | 返回“被 view 的源” | `subview`、`cast`、`reinterpret_cast`、`reshape`、`transpose` |
| `SubsetOpInterface` | 表示“这是源的一个子集” | `subview`、`extract_slice` |
| `InferStridedMetadataInterface` | 能推导 base/offset/sizes/strides | `subview`、`cast`、`reinterpret_cast`、`view` |

这三个接口是 bufferization、alias analysis、lowering 的共同入口。看到 view 族 op，先问“它实现哪个接口、返回的源是谁”。

## lowering：view 族变成 descriptor 算术

- `memref.subview` → 新的 descriptor：base 不变，offset/sizes/strides 重新计算。
- `memref.cast` → 无操作（只改类型）。
- `memref.reinterpret_cast` → 新的 descriptor 字段。
- `memref.reshape`/`collapse_shape`/`expand_shape`/`transpose` → descriptor 字段重排/重算。
- `memref.view` → 从字节 buffer 算 base + offset。

在 `finalize-memref-to-llvm` 之后，这些 op 都会变成 `llvm.extractvalue` + `llvm.insertvalue` + 算术。

## 踩雷集锦

1. **subview 结果 layout 写错**：verifier 会算出精确的 `strided<..., offset: N>`；不要猜，读错误信息。
2. **rank-reducing subview 的 offset/stride 算错**：丢维后 offset 仍然包含被丢维的贡献。
3. **把 `memref.cast` 当任意转换**：它只做兼容性转换；静态 layout 不能“猜”成另一个静态 layout。
4. **`reinterpret_cast` 越界**：verifier 不检查 buffer 大小；越界是 UB。
5. **`reshape` 的 shape 是运行时值**：pass 无法静态分析；能静态化就用 collapse/expand。
6. **collapse/expand 的 reassociation 不连续**：每组必须是连续维。
7. **transpose 的 layout 写错**：strides 要跟着维交换。
8. **`view` 的字节 offset 和元素 offset 搞混**：`memref.view` 的 offset 是字节，不是元素。
9. **忘记 memory space**：`cast`/`subview` 不能跨 memory space 随意转；用 `memory_space_cast`。

## 动手练习

1. **算 offset**：对 `memref<8x8xf32>` 做 `subview [1,1] [4,4] [1,1]`，手算 offset，和 verifier 的期望类型对比。
2. **rank-reduce**：做 `subview [1,0] [1,8] [1,1]`，写出未 rank-reduce 和 rank-reduce 两种结果类型。
3. **cast 兼容性**：判断 identity→strided、strided offset 9→identity、static→dynamic 三种 cast 是否合法，并用 `mlir-opt` 验证。
4. **reinterpret**：把 `memref<4x4xf32>` 重解释成 `memref<2x8xf32, strided<[4,1]>>`，跑 `mlir-opt`；再写一个越界的 sizes，看 verifier 是否放过。
5. **collapse/expand**：把 `memref<4x8xf32>` collapse 成 `memref<32xf32>`，再 expand 回去。
6. **找 verifier**：在 `MemRefOps.cpp` 里找 `SubViewOp::verify:3384`、`CastOp::areCastCompatible:738`、`ReinterpretCastOp::verify:2115`。

## 本章重点整理

- **view 不改数据，只改 descriptor**：offset/sizes/strides 的算术。
- **subview 是最严格的 view**：verifier 精确计算期望 layout；错误信息直接告诉你答案。
- **cast 是兼容性转换**：rank/element/memory space/layout 都要兼容；它是免费的。
- **reinterpret_cast 是无检查重解释**：能过 verifier，但可能越界。
- **reshape 动态、collapse/expand 静态**：tiling/fusion 更偏好后者。
- **三个接口**：ViewLike、Subset、InferStridedMetadata。

## 自我检核

- [ ] 能手算 subview 的新 offset/sizes/strides
- [ ] 能读懂 subview verifier 的 “expected result type to be ...”
- [ ] 能判断两个 memref 类型之间的 `cast` 是否合法
- [ ] 能解释 `reinterpret_cast` 为什么危险
- [ ] 能说出 `reshape` 和 `collapse_shape` 的区别
- [ ] 能说出 view 族的三个核心 interface
- [ ] 知道 `memref.view` 的 offset 是字节还是元素

## 延伸阅读

- **[MLIR 官方文档：MemRef Dialect](https://mlir.llvm.org/docs/Dialects/MemRef/)**
  - **读哪里**：`subview`、`cast`、`reinterpret_cast`、`reshape`、`transpose`、`view`。
  - **和本章的关联**：本章的语法和 verifier 行为都来自这里。

- **[MLIR 源码：`MemRefOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td)**
  - **读哪里**：`SubViewOp:2155`、`MemRef_CastOp:503`、`ReinterpretCastOp:1505`、`ReshapeOp:1741`。
  - **学什么**：layout 推导、verifier 声明、assemblyFormat。

- **[MLIR 源码：`MemRefOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp)**
  - **读哪里**：`SubViewOp::verify:3384`、`CastOp::areCastCompatible:738`、`ReinterpretCastOp::verify:2115`。
  - **学什么**：descriptor 算术、兼容性检查。

- **[MLIR 源码：`InferStridedMetadataInterface.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Interfaces/InferStridedMetadataInterface.td)**
  - **读哪里**：接口方法、`getStridedMetadata`。
  - **和本章的关联**：解释 view 族怎么把 metadata 传给 bufferization/lowering。

- **[MLIR 文档：Bufferization](https://mlir.llvm.org/docs/Bufferization/)**
  - **读哪里**：view 在 bufferization 里的作用。
  - **和本章的关联**：`subview`/`cast` 是 bufferization 之后最常见的 view。

---

memref 的 view 族讲完了。下一章进入 tensor 与 memref 之间的桥：one-shot bufferization 的分析、冲突与 copy insertion。

→ [Ch 09 Bufferization：one-shot 分析、冲突与 DPS 约束](./09-bufferization-one-shot.md)
