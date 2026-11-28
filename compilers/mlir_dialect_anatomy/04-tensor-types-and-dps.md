# Ch 04 tensor 类型系统与 Destination-Passing Style

> **目标**：把 `tensor` 当成“值语义层”来读。学完本章，你能解释 ranked/unranked、static/dynamic shape、encoding 的区别；能说清 `tensor.empty` 为什么不是分配；能看懂 `ins`/`outs` 和 `DestinationStyleOpInterface`，并预测 `one-shot-bufferize` 会把一个 tensor 函数变成什么样的 memref 函数。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

`tensor` 是 MLIR 里“值语义”的载体：它有 shape，没有地址；它不可变，每次变换返回一个新值。听起来简单，但三个误解会让你后面每一步都走错：

1. **把 `tensor.empty` 当分配。** 它不分配内存，只物化 shape；真正的分配发生在 bufferization。
2. **把 `outs` 当“返回值”。** DPS 的 `outs` 是目的地提示；op 仍然返回一个新 tensor，但 bufferization 可以复用这块目的地。
3. **把 `tensor` 当 `memref` 的别名。** `tensor` 不知道 layout/memory space；这些是 `memref` 的事。

一句话：**`tensor` 是“值”，`memref` 是“地址”；DPS 是两者之间的桥。**

## 先建立直觉：不可变值 + 目的地提示

想象你在写一个纯函数式的数组库：

```text
%out = add(%A, %B)
```

`add` 不修改 `%A` 或 `%B`；它返回一个新的 `%out`。但如果每次都想“新分配一块内存”，性能会很差。于是 MLIR 引入 DPS：

```text
%out = add ins(%A, %B) outs(%init)
```

`%init` 是一个“目的地提示”：`add` 还是返回值语义，但它告诉 bufferization“你可以把结果写到 `%init` 这块地方”。如果 `%init` 是 `tensor.empty`，bufferization 就分配一块新内存；如果 `%init` 是已有的 tensor，bufferization 可能原地写。

```text
值语义：       %out = op(%a, %b)              // 新值，不知道写哪
DPS：          %out = op ins(%a, %b) outs(%init)  // 新值 + 目的地提示
bufferization： %out = op ins(%a, %b) outs(%mem)   // 写到 memref
```

## `tensor` 类型：ranked、unranked、static、dynamic、encoding

| 类型 | 语法 | rank | shape | encoding | 用途 |
|---|---|---|---|---|---|
| ranked static | `tensor<4x8xf32>` | 2 | 4×8 | 无 | 最常见 |
| ranked dynamic | `tensor<?x8xf32>` | 2 | ?×8 | 无 | 动态 batch |
| fully dynamic | `tensor<?x?xf32>` | 2 | ?×? | 无 | 未知 shape |
| unranked | `tensor<*xf32>` | 未知 | 未知 | 无 | 边界/泛型 |
| encoded | `tensor<4x8xf32, #encoding>` | 2 | 4×8 | 有 | sparse/特殊布局 |

`tensor` 类型只有三个字段：**shape、element type、encoding**。没有 layout，没有 memory space。这是它和 `memref` 的根本区别。

### `tensor.cast`：shape 知识的精化，不是数据转换

```mlir
%0 = tensor.cast %t : tensor<?x8xf32> to tensor<4x8xf32>
```

它不改变数据，只改变“编译器对 shape 的知识”。verifier 的规则（`TensorOps.cpp:427`）：

- element type 必须相同。
- shape 必须兼容：静态维必须相等；动态维可以和任意维兼容。

所以 `tensor<?x8xf32>` → `tensor<4x8xf32>` 合法；`tensor<4x8xf32>` → `tensor<5x8xf32>` 非法。

## `tensor` 的 op 族

```text
构造      tensor.empty / tensor.splat / tensor.generate / tensor.from_elements
查询      tensor.dim / tensor.rank
shape     tensor.cast / tensor.reshape / tensor.collapse_shape / tensor.expand_shape
元素      tensor.extract / tensor.insert
切片      tensor.extract_slice / tensor.insert_slice / tensor.parallel_insert_slice
边界      tensor.pad / tensor.pack / tensor.unpack
索引      tensor.gather / tensor.scatter
```

对应 ODS（`TensorOps.td`）：

| op | 行号 | 语义 |
|---|---|---|
| `tensor.empty` | 264 | 物化 shape，内容未定义 |
| `tensor.cast` | 92 | shape 知识精化 |
| `tensor.dim` | 200 | 查询某一维大小 |
| `tensor.rank` | 968 | 查询 rank |
| `tensor.reshape` | 994 | 用 shape tensor 改 shape |
| `tensor.generate` | 724 | 用 region 生成每个元素 |
| `tensor.splat` | 1763 | 所有元素同一个值 |
| `tensor.from_elements` | 540 | 从标量列表构造 |
| `tensor.extract` | 327 | 读一个元素 |
| `tensor.insert` | 772 | 写一个元素 |
| `tensor.concat` | 131 | 拼接 |

### `tensor.empty`：只物化 shape

```mlir
%t = tensor.empty() : tensor<4x8xf32>
%u = tensor.empty(%n) : tensor<?x8xf32>
```

契约（`TensorOps.td:264-283`）：

- 内容**未定义**；不要读它，除非你先写。
- 动态尺寸参数的数量必须等于动态维数。
- 它实现 `ReifyRankedShapedTypeOpInterface`，所以 `tensor.dim` 可以问它。
- 它可以 lower 成 `bufferization.alloc_tensor`，再变成 `memref.alloc`。

**它不是分配。** 它只是告诉 IR：“这里有一个 4×8 的 tensor 值，shape 是这些，内容我还没管。” 真正的分配在 bufferization 阶段由 `bufferization.alloc_tensor` 或 `memref.alloc` 完成。

### `tensor.splat` 与 `tensor.generate`

```mlir
%0 = tensor.splat %c0 : tensor<4x8xf32>
%1 = tensor.generate {
^bb0(%i: index, %j: index):
  %v = arith.index_cast %i : index to f32
  tensor.yield %v : f32
} : tensor<4x8xf32>
```

- `splat` 是“所有元素同一个值”的紧凑表示，不是“一个元素”。
- `generate` 用 region 计算每个元素；region 的参数是索引，结尾是 `tensor.yield`。
- `generate` 的 verifier 会检查 region 的终止符和结果类型（`TensorOps.cpp:1726`）。

## DPS：`ins` / `outs` 与 `DestinationStyleOpInterface`

DPS 的核心是两句：

1. op 有 `ins`（输入）和 `outs`（目的地）。
2. op 的结果类型和 `outs` 的类型一致；计算写到目的地。

`linalg` 是 DPS 的典型：

```mlir
%0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                   outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
```

- `%A`、`%B` 是输入。
- `%C` 是目的地；结果 `%0` 和 `%C` 同类型。
- 语义是“把 `A×B` 累加到 `C`，返回新的 `C`”。
- 如果 `%C` 是 `tensor.empty`，bufferization 会分配；如果 `%C` 是已有 tensor，可能原地写。

`DestinationStyleOpInterface` 定义在 `mlir/include/mlir/Interfaces/DestinationStyleOpInterface.td`。它提供：

- `getDpsInputs()` / `getDpsInits()`：分离输入和目的地。
- `getDpsInputOperands()` / `getDpsInitOperands()`：带 operand 信息的版本。
- `isDpsInput()` / `isDpsInit()`：判断某个 operand 的角色。

源码依据：`Tensor_EmptyOp` 本身**不**实现 DPS；实现 DPS 的是它的消费者（`linalg` op）。这就是为什么 `tensor.empty` 可以作为 `outs`，但它自己不是 DPS op。

## 从 tensor 到 memref：`one-shot-bufferize` 实测

下面这个函数在 tensor 上做逐元素加法：

```mlir
func.func @add(%A: tensor<4xf32>, %B: tensor<4xf32>) -> tensor<4xf32> {
  %init = tensor.empty() : tensor<4xf32>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>,
                                        affine_map<(d0) -> (d0)>,
                                        affine_map<(d0) -> (d0)>],
                       iterator_types = ["parallel"]}
       ins(%A, %B : tensor<4xf32>, tensor<4xf32>)
       outs(%init : tensor<4xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %s = arith.addf %a, %b : f32
    linalg.yield %s : f32
  } -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
```

跑 `one-shot-bufferize`（带函数边界）：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize="bufferize-function-boundaries" add.mlir
```

```text
#map = affine_map<(d0) -> (d0)>
module {
  func.func @add(%arg0: memref<4xf32, strided<[?], offset: ?>>,
                 %arg1: memref<4xf32, strided<[?], offset: ?>>) -> memref<4xf32> {
    %alloc = memref.alloc() alignment = 64 : memref<4xf32>
    linalg.generic {indexing_maps = [#map, #map, #map],
                    iterator_types = ["parallel"]}
        ins(%arg0, %arg1 : memref<4xf32, strided<[?], offset: ?>>,
                            memref<4xf32, strided<[?], offset: ?>>)
        outs(%alloc : memref<4xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %0 = arith.addf %in, %in_0 : f32
      linalg.yield %0 : f32
    }
    return %alloc : memref<4xf32>
  }
}
```

三个关键变化：

1. `tensor.empty` 变成了 `memref.alloc`（或者说，bufferization 为 `outs` 分配了内存）。
2. 函数参数从 `tensor` 变成了 `memref<..., strided<[?], offset: ?>>`——因为函数边界上的 tensor 没有 layout 信息，bufferization 必须选一个保守的 strided layout。
3. `linalg.generic` 仍然在，但操作数变成了 memref；它现在写 `%alloc`。

注意返回的 `%alloc` 是 `memref<4xf32>`，而函数签名是 `memref<4xf32, strided<[?], offset: ?>>`；中间会有一个 `memref.cast`（被 canonicalize 消掉或保留，取决于 pipeline）。这 preview 了 Ch 10 的边界案例。

## canonicalize：`tensor.empty` 的三条规则

`tensor.empty` 的 canonicalization（`TensorOps.cpp:1158-1278`）：

1. `tensor.dim(tensor.empty(%n))` → `%n`（`FoldEmptyTensorWithDimOp`）。
2. `tensor.cast(tensor.empty(...))` → 新的 `tensor.empty`，把能静态化的维推成静态（`FoldEmptyTensorWithCastOp`）。
3. `tensor.empty(%n, %c5) : tensor<?x?xf32>` → `tensor.empty(%n) : tensor<?x5xf32>`（`ReplaceEmptyTensorStaticShapeDims`）。

这三条规则的共同点：**`tensor.empty` 只关心 shape，所以所有 shape 层面的信息都可以折叠。**

## 踩雷集锦

1. **把 `tensor.empty` 当分配**：它不分配；读它的内容得到未定义值。
2. **把 `outs` 当“可选的返回值”**：DPS op 的 `outs` 是目的地契约；没有 `outs` 的 op 不是 DPS。
3. **把 `tensor.cast` 当数据转换**：它只改 shape 知识，不改数据；element type 必须相同。
4. **静态维和动态尺寸数量不匹配**：`tensor.empty(%n) : tensor<4x8xf32>` 过不了 verifier。
5. **在 `tensor` 上做 `memref` 的假设**：`tensor` 没有 layout/memory space；不要问“它的 stride 是多少”。
6. **把 `tensor.splat` 当一个元素**：它是整个 tensor 的紧凑表示。
7. **忘记 `tensor.generate` 的 region 参数是索引**：不是元素值；元素值由 `tensor.yield` 返回。
8. **在 bufferization 之前读 `tensor.empty`**：内容未定义；先写再用。

## 动手练习

1. **拆类型**：写出 `tensor<4x8xf32>`、`tensor<?x8xf32>`、`tensor<*xf32>`、`tensor<4x8xf32, #encoding>` 四个类型，说明每个字段。
2. **cast 合法性**：判断 `tensor<?x8xf32>` → `tensor<4x8xf32>`、`tensor<4x8xf32>` → `tensor<5x8xf32>`、`tensor<4x8xf32>` → `tensor<4x8xf64>` 是否合法，并用 `mlir-opt` 验证。
3. **empty 的 verifier**：把 `tensor.empty(%n) : tensor<4x8xf32>` 跑一遍，读报错。
4. **bufferize**：跑本章的 `add.mlir`，对比 bufferize 前后的 IR；指出 `tensor.empty` 变成了什么。
5. **DPS 识别**：找一个 `linalg.generic`，标出 `ins`/`outs`；再找一个非 DPS 的 tensor op（比如 `tensor.extract_slice`），解释它为什么不是 DPS。
6. **canonicalize**：构造 `tensor.dim(tensor.empty(%n))`，跑 `--canonicalize`，确认折成 `%n`。

## 本章重点整理

- **`tensor` 是值语义**：shape + element type + encoding；没有 layout/memory space。
- **`tensor.empty` 不是分配**：它只物化 shape，内容未定义；分配在 bufferization。
- **DPS 是目的地提示**：`ins`/`outs` + `DestinationStyleOpInterface`；结果类型和 `outs` 一致。
- **`tensor.cast` 只改 shape 知识**：element type 不变，shape 必须兼容。
- **bufferization 把 tensor 变 memref**：`tensor.empty` → `memref.alloc`，函数边界选保守 layout。

## 自我检核

- [ ] 能说出 `tensor` 类型的三个字段
- [ ] 能解释 `tensor.empty` 为什么不是分配
- [ ] 能解释 DPS 的 `ins`/`outs` 和 `DestinationStyleOpInterface`
- [ ] 能判断两个 tensor 类型之间的 `tensor.cast` 是否合法
- [ ] 能预测 `one-shot-bufferize` 后 `tensor.empty` 变成什么
- [ ] 能说出至少三条 `tensor.empty` 的 canonicalization
- [ ] 知道 `tensor` 没有 layout/memory space

## 延伸阅读

- **[MLIR 官方文档：Tensor Dialect](https://mlir.llvm.org/docs/Dialects/TensorOps/)**
  - **读哪里**：`tensor.empty`、`tensor.cast`、`tensor.dim`、`tensor.generate` 的语义。
  - **和本章的关联**：本章的 op 族表就是这份文档的源码版。

- **[MLIR 源码：`TensorOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td)**
  - **读哪里**：`Tensor_EmptyOp:264`、`Tensor_CastOp:92`、`Tensor_DimOp:200`、`Tensor_GenerateOp:724`。
  - **学什么**：类型约束、trait、assemblyFormat。

- **[MLIR 源码：`DestinationStyleOpInterface.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Interfaces/DestinationStyleOpInterface.td)**
  - **读哪里**：`getDpsInputs`、`getDpsInits`、`isDpsInit`。
  - **学什么**：DPS 的接口契约，以及为什么 bufferization 依赖它。

- **[MLIR 文档：Bufferization](https://mlir.llvm.org/docs/Bufferization/)**
  - **读哪里**：One-Shot Bufferize 的 “Destination-Passing Style” 一节。
  - **和本章的关联**：解释 `tensor.empty` 和 `outs` 在 bufferization 里怎么被处理。

- **[MLIR 源码：`TensorOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp)**
  - **读哪里**：`EmptyOp::verify:1103`、`CastOp::areCastCompatible:427`、`EmptyOp::getCanonicalizationPatterns:1270`。
  - **学什么**：类型/contract 的实际检查逻辑。

---

值语义和 DPS 立住了。下一章把 `tensor` 的“切片族”拆开：`extract_slice` / `insert_slice` 的 rank-reducing 语义，以及 `collapse_shape` / `expand_shape` 的 reassociation。

→ [Ch 05 tensor 切片族：extract/insert/collapse/expand](./05-tensor-slicing-family.md)
