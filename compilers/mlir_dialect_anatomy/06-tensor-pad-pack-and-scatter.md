# Ch 06 tensor 的 pad/pack/gather/scatter

> **目标**：掌握 `tensor.pad` 的 low/high/nofold 语义、`linalg.pack`/`unpack` 的 tiled layout、`tensor.gather`/`scatter` 的索引契约；能判断什么时候需要 pad、pack 的 tile 是否能整除、gather/scatter 的 rank-reducing 结果类型；能预测 `-convert-tensor-to-linalg` 会把 pad 变成什么。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

Tiling 和 vectorization 都要处理“边界”：

- tile 大小不整除矩阵维度 → 需要 `tensor.pad`（或 pack 的 padding）。
- 矩阵乘要按 block 重排 → 需要 `linalg.pack`/`unpack`。
- embedding/attention 要按索引取行 → 需要 `tensor.gather`/`scatter`。

这四个 op 的共同点是：**它们都在改变“数据的组织方式”，而不只是算一个值。** 因此它们的 verifier 最严格，错误信息也最具体。

> **版本提醒**：在本机 24.0.0git，`pack`/`unpack` 已经**从 Tensor 方言移到 Linalg 方言**：`linalg.pack` / `linalg.unpack`（`LinalgRelayoutOps.td:95` / `:308`，文件头注明 “moved from the Tensor”）。很多旧教程还写 `tensor.pack`，在本机会直接报 unknown op。

## 先建立直觉：四个 op，四种“重排”

```text
tensor.pad      在边界补值          shape 变大，元素位置不变
linalg.pack     把维度拆成 outer+inner  shape 变 rank，数据按 tile 重排
linalg.unpack   反向拆包            shape 变回原样
tensor.gather   按索引取切片        shape 由 index tensor 决定
tensor.scatter  按索引写切片        shape 由 dest 决定
```

它们都不是“逐元素计算”，而是“数据布局/索引”的操作。理解这一点，你就不会问“为什么 pad 的 region 参数是索引而不是值”。

## `tensor.pad`：在边界补值

语法（`Tensor_PadOp:1251`）：

```mlir
%0 = tensor.pad %src low[3] high[5] {
^bb0(%i: index):
  tensor.yield %c0 : i32
} : tensor<10xi32> to tensor<18xi32>
```

- `low[i]`：第 i 维前面补多少。
- `high[i]`：第 i 维后面补多少。
- 结果第 i 维 = `low[i] + src_dim[i] + high[i]`。
- region 的参数是**目标位置的索引**；`tensor.yield` 返回该位置的填充值。
- `nofold`：即使 source 和 result 静态 shape 相同，也不要把 pad 折掉。用于“强制 copy/promotion”。

### verifier 在守什么

`PadOp::verify`（`TensorOps.cpp:3258`）和 `verifyRegions`（`:3290`）检查：

- `low`/`high` 的长度等于 source rank。
- 填充量非负；负的常量直接拒绝。
- 结果 shape 和 `low + source + high` 一致。
- region 的参数数量等于 rank，终止符是 `tensor.yield`。

注意：动态填充量如果是负的，verifier 不会“看穿”定义它的 op；这是 UB（ODS 描述明确写了）。

### `-convert-tensor-to-linalg` 把 pad 变成什么

本机实测：

```bash
"$MLIR/mlir-opt" --convert-tensor-to-linalg pad.mlir
```

```text
%0 = tensor.empty() : tensor<18xi32>
%1 = linalg.fill ins(%c0_i32 : i32) outs(%0 : tensor<18xi32>) -> tensor<18xi32>
%inserted_slice = tensor.insert_slice %arg0 into %1[3] [10] [1]
    : tensor<10xi32> into tensor<18xi32>
return %inserted_slice : tensor<18xi32>
```

也就是：**pad = 分配一个填满 padding 值的 tensor + 把 source 插到中间**。这条 lowering 解释了为什么 pad 的 region 只需要一个“填充值”：边界用同一个值，内部是 source 的拷贝。

## `linalg.pack` / `unpack`：把维度拆成 outer + inner

`linalg.pack` 的语法（`LinalgRelayoutOps.td:95`）：

```mlir
%0 = linalg.pack %src
     inner_dims_pos = [0, 1] inner_tiles = [8, 32]
     into %dst
     : tensor<128x256xf32> -> tensor<16x8x8x32xf32>
```

三个参数：

| 参数 | 含义 |
|---|---|
| `inner_dims_pos` | 哪些 source 维要被 tile |
| `inner_tiles` | 每个被 tile 的维的 tile 大小 |
| `outer_dims_perm` | 可选：outer 维的排列 |
| `padding_value` | 可选：不能整除时的高维 padding 值 |

结果 rank = source rank + k（k = tile 数）。上面的例子：

```text
source: 128 x 256
tile:   8   x 32
outer:  16  x 8      (128/8, 256/32)
inner:  8   x 32
result: 16 x 8 x 8 x 32
```

### 整除与 padding

- 如果所有 tile 都整除对应维，`padding_value` 可以省略。
- 如果不能整除，必须给 `padding_value`；pack 会在高维补到完整 tile。
- **不能人工多加 padding**：padding 只能补到“完整 tile”所需的最小量。多加是 UB，verifier 对静态 shape 会拒绝（见 ODS 的 invalid example）。

`linalg.unpack` 是反向操作：

```mlir
%0 = linalg.unpack %packed
     inner_dims_pos = [0, 1] inner_tiles = [8, 32]
     into %dst
     : tensor<16x8x8x32xf32> -> tensor<128x256xf32>
```

### 为什么 pack 有用

它把“矩阵乘的 block 布局”显式写进 IR：

- 外层维对应 tile 的坐标；内层维对应 tile 内的元素。
- vectorization 可以把内层维映射到 SIMD lane。
- bufferization 后，pack 可能变成 `memref` 的 layout 转换，甚至消掉。

## `tensor.gather`：按索引取切片

语法（`Tensor_GatherOp:584`）：

```mlir
%out = tensor.gather %src[%indices] gather_dims([0, 1, 2]) :
  (tensor<4x4x4xf32>, tensor<1x2x3xindex>) -> tensor<1x2x1x1x1xf32>
```

读法：

- `%indices` 的**前导维**（这里是 `1x2`）决定结果的**前导维**。
- `%indices` 的**最后一维**（这里是 `3`）是坐标元组的长度，必须等于 `gather_dims` 的数量。
- `gather_dims([0,1,2])` 表示“按第 0、1、2 维的坐标取元素”。
- 结果的后缀维：被 gather 的维设成 1（rank-preserving），或者丢掉（rank-reducing）。上面的结果 `1x2x1x1x1` 可以进一步 rank-reduce 成 `1x2xf32`。

语义细节（ODS 描述）：

- 索引必须是 `index` 或无符号整数。
- 索引越界是 UB。
- `unique` 属性表示“索引静态唯一”；如果实际不唯一，是 UB（gather 允许重复索引，`unique` 只是优化提示）。
- gather 必须 lower 成“拷贝到连续输出”，因为 buffer 类型系统不能表示多个不连续 view。

## `tensor.scatter`：按索引写切片

语法（`Tensor_ScatterOp:1622`）：

```mlir
%out = tensor.scatter %src into %dst[%indices] scatter_dims([0, 1, 2]) unique :
  (tensor<1x2x1x1x1xf32>, tensor<4x4x4xf32>, tensor<1x2x3xindex>)
    -> tensor<4x4x4xf32>
```

读法：

- `%src` 是要写入的切片集合；前导维和 `%indices` 的前导维一致。
- `%dst` 是目标；结果类型 = `%dst` 类型。
- `scatter_dims` 是被索引的维；`%src` 在这些维上的 size 必须是 1（或 rank-reduced 后丢掉）。
- `unique` **必须**指定（scatter 的 ODS 把它列为 required unit attr），表示索引静态唯一；不唯一是 UB。

gather/scatter 是一对：gather 从 source 取，scatter 往 dest 写。它们的索引布局都是 AoS（坐标元组是最内层维）。

## 踩雷集锦

1. **在本机写 `tensor.pack`**：24.0.0git 已经移到 `linalg.pack`；`tensor.pack` 会报 unknown op。
2. **pack 的 tile 不整除却省略 `padding_value`**：静态 shape 下 verifier 会拒绝；动态 shape 下是 UB。
3. **pack 人工多加 padding**：padding 只能补到完整 tile 的最小量；多加是 UB。
4. **gather 的索引最后一维长度不对**：它必须等于 `gather_dims` 的数量，否则 verifier 报错。
5. **gather 结果 rank 写错**：被 gather 的维可以设成 1 或丢掉；不要同时用两种约定。
6. **scatter 忘记 `unique`**：它是 required unit attr；不写会 parse 失败或 verifier 报错。
7. **scatter 的 source 在 `scatter_dims` 上 size 不是 1**：rank-reducing 语义要求这些维是 1。
8. **pad 的动态填充量为负**：verifier 不检查 SSA 定义；负值是 UB。
9. **把 pad 当“复制”**：它是“填 + 插”；lowering 会分配新 tensor。

## 动手练习

1. **pad 解析**：跑本章的 `pad.mlir`，确认结果 shape = `3 + 10 + 5 = 18`。
2. **pad lowering**：跑 `--convert-tensor-to-linalg`，确认变成 `tensor.empty` + `linalg.fill` + `tensor.insert_slice`。
3. **pack 形状**：把 `tensor<128x256xf32>` 按 `inner_tiles=[8,32]` pack，手算 outer/inner 四维；用 `mlir-opt` 验证。
4. **pack padding**：把 source 改成 `tensor<127x256xf32>`，加 `padding_value`，算需要补多少；不加 padding 看 verifier 报错。
5. **gather 结果 rank**：把 `gather_dims([0,1,2])` 的结果从 `1x2x1x1x1` 改成 rank-reduced 的 `1x2xf32`，看是否合法。
6. **scatter 反写**：把 gather 的例子反过来写成 scatter，确认结果类型是 dest 类型。
7. **找 verifier**：在 `TensorOps.cpp` 里找 `PadOp::verify:3258`、`GatherOp::verify:1642`、`ScatterOp::verify:4040`，读它们的检查顺序。

## 本章重点整理

- **pad = 填 + 插**：low/high 补值，region 给填充值；lowering 是 `linalg.fill` + `insert_slice`。
- **pack/unpack 在 Linalg**：24.0.0git 已从 Tensor 移走；结果 rank = source rank + tile 数。
- **pack 的 padding 只能补到完整 tile**：不能人工多加；不能整除时必须给 padding 值。
- **gather/scatter 的索引是 AoS**：前导维决定结果/源的前导维，最后一维是坐标长度。
- **gather 可重复索引，scatter 必须 unique**：`unique` 是优化/正确性提示。

## 自我检核

- [ ] 能写出 `tensor.pad` 的 low/high 和 region 语义
- [ ] 能说出 `-convert-tensor-to-linalg` 把 pad 变成哪三个 op
- [ ] 能判断 `linalg.pack` 的结果 rank 和每一维的大小
- [ ] 能解释 pack 的 `padding_value` 什么时候必须给
- [ ] 能读懂 `tensor.gather` 的索引张量布局
- [ ] 能解释 gather 和 scatter 的 rank-reducing 规则
- [ ] 知道 `tensor.pack` 在本机为什么不存在

## 延伸阅读

- **[MLIR 官方文档：Tensor Dialect](https://mlir.llvm.org/docs/Dialects/TensorOps/)**
  - **读哪里**：`tensor.pad`、`tensor.gather`、`tensor.scatter`。
  - **和本章的关联**：本章的语法和 rank 规则都来自这里。

- **[MLIR 官方文档：Linalg Dialect](https://mlir.llvm.org/docs/Dialects/Linalg/)**
  - **读哪里**：`linalg.pack`、`linalg.unpack`。
  - **和本章的关联**：pack/unpack 已经移到 Linalg；这里是权威入口。

- **[MLIR 源码：`TensorOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td)**
  - **读哪里**：`Tensor_PadOp:1251`、`Tensor_GatherOp:584`、`Tensor_ScatterOp:1622`。
  - **学什么**：ODS 描述里的例子和 UB 条款。

- **[MLIR 源码：`LinalgRelayoutOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/IR/LinalgRelayoutOps.td)**
  - **读哪里**：`Linalg_PackOp:95`、`Linalg_UnPackOp:308`。
  - **学什么**：inner/outer dims、padding 规则、结果 shape 推导。

- **[MLIR 源码：`TensorOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp)**
  - **读哪里**：`PadOp::verify:3258`、`GatherOp::verify:1642`、`ScatterOp::verify:4040`。
  - **学什么**：索引/形状/region 的检查逻辑。

---

tensor 的形状操作讲完了。下一章进入内存侧：`memref` 的类型、strided layout、memory space，以及 `memref` 为什么必须知道“地址”。

→ [Ch 07 memref 类型、strided layout 与 memory space](./07-memref-types-and-layout.md)
