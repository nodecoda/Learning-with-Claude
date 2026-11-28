# Ch 14 Tiling：scf.for 与 scf.forall

> **目标**：能把 `tile_sizes` 正确对齐到 op 的 iteration domain，并预测每个位置的 loop 数与 slice 形状；能读懂 `scf.for`（`iter_args`）与 `scf.forall`（`shared_outs`）两种 tiling 出口；能解释不整除时 `affine.min` 从哪来。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

Tiling 是 linalg 世界的枢纽：往上是 fusion（Ch15）、vectorization（Ch16）、GPU 映射（Ch31）；往下是 `scf.for`、`scf.forall`、最终 LLVM。几乎所有生产 pipeline 的第一刀都是 tiling。

但它有三个容易踩空的地方：

1. `tile_sizes` 是**按迭代维**给的，不是按操作数个数给的。matmul 有 3 个迭代维、3 个操作数，看起来一样；换成 elementwise 就会暴露。
2. `0` 不是“切出大小 0”，而是“这一维不切”。不切就不生成 loop，`%loops` 的个数也要跟着变。
3. `scf.for` 和 `scf.forall` 的写回方式不同：一个是 `iter_args` + `insert_slice`，一个是 `shared_outs` + `parallel_insert_slice`。混用会得到非法 IR 或静默错误。

一句话：**tiling = 把 iteration domain 切成 block，再把 block 边界变成循环。**

## 先建立直觉：把迭代空间切格子

以 `linalg.matmul`（M=64, N=16, K=32）为例，iteration domain 是 `(M, N, K)` 三个 range。`tile_sizes [4, 8]` 只切前两维：

```
        N=16
   ┌────┬────┬────┬────┐
   │4x8 │4x8 │4x8 │ .. │   tile_sizes [4, 8]
   ├────┼────┼────┼────┤   → loop M: 0..64 step 4   (16 次)
M  │    │    │    │    │   → loop N: 0..16 step 8   (2 次)
64 ├────┼────┼────┼────┤
   │    │    │    │    │   每块内部:
   └────┴────┴────┴────┘   C[4x8] += A[4x32] * B[32x8]
```

两种出口的骨架差异：

```
scf.for     : iter_args(C) ──► tile 计算 ──► insert_slice ──► yield
scf.forall  : shared_outs(C) ─► tile 计算 ─► parallel_insert_slice (in_parallel)
```

`scf.for` 是顺序的，C 沿着循环用 `iter_args` 传递；`scf.forall` 是并行的，每个 tile 通过 `shared_outs` 的 block 参数读 C，通过 `parallel_insert_slice` 声明“我写这一块”。

## `tile_sizes` 怎么对齐 iteration domain

Iteration domain 由 op 提供（`TilingInterface::getIterationDomain`，`TilingInterface.td:92`）。matmul 的三个维是 `(M, N, K)`，其中 K 是 reduction：

```mlir
func.func @matmul(%A: tensor<64x32xf32>, %B: tensor<32x16xf32>, %C: tensor<64x16xf32>) -> tensor<64x16xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<64x32xf32>, tensor<32x16xf32>)
                    outs(%C : tensor<64x16xf32>) -> tensor<64x16xf32>
  return %0 : tensor<64x16xf32>
}
```

同一个文件里附上 transform 脚本（`tile.mlir`），后面所有实验都改这一段：

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %tiled, %loops:2 = transform.structured.tile_using_for %0 tile_sizes [4, 8]
       : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

`实测`：`tile_sizes [4, 8]`（只切 M、N）。

```bash
"$MLIR/mlir-opt" --transform-interpreter tile.mlir
```

```text
%0 = scf.for %arg3 = %c0 to %c64 step %c4 iter_args(%arg4 = %arg2) -> (tensor<64x16xf32>) {
  %1 = scf.for %arg5 = %c0_0 to %c16 step %c8 iter_args(%arg6 = %arg4) -> (tensor<64x16xf32>) {
    %extracted_slice = tensor.extract_slice %arg0[%arg3, 0] [4, 32] [1, 1] : tensor<64x32xf32> to tensor<4x32xf32>
    %extracted_slice_1 = tensor.extract_slice %arg1[0, %arg5] [32, 8] [1, 1] : tensor<32x16xf32> to tensor<32x8xf32>
    %extracted_slice_2 = tensor.extract_slice %arg6[%arg3, %arg5] [4, 8] [1, 1] : tensor<64x16xf32> to tensor<4x8xf32>
    %2 = linalg.matmul ins(%extracted_slice, %extracted_slice_1 : tensor<4x32xf32>, tensor<32x8xf32>) outs(%extracted_slice_2 : tensor<4x8xf32>) -> tensor<4x8xf32>
```

三个观察点：M 循环 16 次（64/4），N 循环 2 次（16/8）；K 维没切，所以 A/B 的 K 方向都是全长（`4x32`、`32x8`）；tile 内仍是一个完整的 `linalg.matmul`。

### 三种 tile_sizes 的对照

`实测` 三组参数，输出差异如下：

| `tile_sizes` | `%loops` 数 | 生成的 loop | tile 内 matmul | 关键证据 |
| --- | --- | --- | --- | --- |
| `[4, 8]` | 2 | M(step 4) → N(step 8) | `4x32 * 32x8` | A slice `[4, 32]` |
| `[0, 8]` | 1 | N(step 8) | `64x32 * 32x8` | A slice `[64, 32]`，M 不切 |
| `[2, 4, 8]` | 3 | M(2) → N(4) → K(8) | `2x8 * 8x4` | 出现 K 循环 `to %c32 step %c8` |

`[0, 8]` 的实物（注意 A 的 slice 是全长）：

```text
%0 = scf.for %arg3 = %c0 to %c16 step %c8 iter_args(%arg4 = %arg2) -> (tensor<64x16xf32>) {
  %extracted_slice = tensor.extract_slice %arg0[0, 0] [64, 32] [1, 1] : tensor<64x32xf32> to tensor<64x32xf32>
  %extracted_slice_1 = tensor.extract_slice %arg4[0, %arg3] [64, 8] [1, 1] : tensor<64x16xf32> to tensor<64x8xf32>
```

`[2, 4, 8]` 的实物（K 变成最内层循环）：

```text
%0 = scf.for %arg3 = %c0 to %c64 step %c2 iter_args(%arg4 = %arg2) -> (tensor<64x16xf32>) {
  %1 = scf.for %arg5 = %c0_0 to %c16 step %c4 iter_args(%arg6 = %arg4) -> (tensor<64x16xf32>) {
    %2 = scf.for %arg7 = %c0_1 to %c32 step %c8 iter_args(%arg8 = %arg6) -> (tensor<64x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%arg3, %arg7] [2, 8] [1, 1] : tensor<64x32xf32> to tensor<2x8xf32>
      %extracted_slice_2 = tensor.extract_slice %arg1[%arg7, %arg5] [8, 4] [1, 1] : tensor<32x16xf32> to tensor<8x4xf32>
      %extracted_slice_3 = tensor.extract_slice %arg8[%arg3, %arg5] [2, 4] [1, 1] : tensor<64x16xf32> to tensor<2x4xf32>
      %3 = linalg.matmul ins(%extracted_slice, %extracted_slice_2 : tensor<2x8xf32>, tensor<8x4xf32>) outs(%extracted_slice_3 : tensor<2x4xf32>) -> tensor<2x4xf32>
```

K 被切开后为什么结果还对？因为默认的 reduction 策略是 `FullReduction`（`TilingInterface.h:54`）：K 循环保持顺序，每次迭代读当前 C tile、做 `+=`、再写回；`iter_args` 把 C 一路串下去。若换成并行归约，就要用 `tile_reduction_using_forall`，那是另一条路。

### 参数个数错了会怎样

`实测`：给 3 维 matmul 传 4 个 tile size。

```text
toomany.mlir:10:24: error: too many tiles provided, expected at most 3 found 4
    %tiled, %loops:4 = transform.structured.tile_using_for %0 tile_sizes [4, 8, 2, 2]
```

`%loops` 的数量也必须等于“非零 tile size 的个数”；verifier 的算法就是 `static_sizes.size() - count(0)`（`LinalgTransformOps.cpp:3645`）。`实测`：`[4, 8]` 却只绑定 1 个 loop 结果。

```text
bind2.mlir:10:21: error: 'transform.structured.tile_using_for' op expected number of loops to tile (2) to match number of `loops` results (1)
```

注意报错里的数字：`tile_sizes [4, 8]` 有 2 个非零项，但只绑定 `%tiled, %loop`（1 个 loop 结果），所以是 `(2) ... (1)`。

还有一个容易混淆的报错：把 `%loops:2` 改成 `%loop` 却忘了同步类型列表（仍是 3 个 `!transform.any_op`），会得到

```text
error: operation defines 3 results but was provided 2 to bind
```

这条来自 SSA 结果绑定，不是 tiling 语义；op 的结果个数由类型列表决定，`(tiled_op, loops...)` 必须和声明一致。

## 出口 A：`scf.for` 与 `iter_args`

`tile_using_for` 的文档在 `LinalgTransformOps.td:2280`；实现走 `scf::tileUsingSCF`（`LinalgTransformOps.cpp:3853`），循环 nest 由 `generateLoopNestUsingForOp`（`TileUsingInterface.cpp:389`）生成。产物固定三件套：

1. `scf.for` 的 `iter_args`：类型是**整个结果 tensor**（`tensor<64x16xf32>`），不是 tile 大小。
2. 循环体：`tensor.extract_slice` 切 ins/outs → tile 版 linalg op。
3. 循环尾：`tensor.insert_slice` 把 tile 结果写回 `iter_args`，再 `scf.yield`。

### 不整除：`affine.min` 的出现

`实测`：M=60、`tile_sizes [8, 8]`，60 不能被 8 整除。

```text
#map = affine_map<(d0) -> (-d0 + 60, 8)>
%2 = affine.min #map(%arg3)
%extracted_slice = tensor.extract_slice %arg0[%arg3, 0] [%2, 32] [1, 1] : tensor<60x32xf32> to tensor<?x32xf32>
```

最后一个 tile 只剩 4 行，`affine.min(60 - m0, 8)` 给出真实大小；于是 slice 的类型退化成 `tensor<?x32xf32>`。这不是 bug，是 partial tile 的合法表达。手写 IR 或改写 tiling 时若把它当静态 8，就会越界。

### interchange：换循环顺序，不换 tile 形状

`实测`：`tile_sizes [4, 8] interchange = [1, 0]`。

```text
%0 = scf.for %arg3 = %c0 to %c16 step %c8 iter_args(%arg4 = %arg2) -> (tensor<64x16xf32>) {
  %1 = scf.for %arg5 = %c0_0 to %c64 step %c4 iter_args(%arg6 = %arg4) -> (tensor<64x16xf32>) {
    %extracted_slice = tensor.extract_slice %arg0[%arg5, 0] [4, 32] [1, 1] : tensor<64x32xf32> to tensor<4x32xf32>
```

外层变成 N（16 步 8），内层变成 M（64 步 4）；slice 尺寸仍是 `4x32`。interchange 在 `TileUsingForOp` 的文档里（`LinalgTransformOps.td:2311`），值是被置换后的维度顺序。

### 动态 tile size：`affine.min` 带符号

`实测`：tile size 来自 `func.call` 的 index 结果（`tile_sizes [%sz, 0]`）。

```text
%0 = call @get_tile() : () -> index
#map = affine_map<(d0)[s0] -> (-d0 + 64, s0)>
%1 = scf.for %arg3 = %c0 to %c64 step %0 iter_args(%arg4 = %arg2) -> (tensor<64x16xf32>) {
  %2 = affine.min #map(%arg3)[%0]
  %extracted_slice = tensor.extract_slice %arg0[%arg3, 0] [%2, 32] [1, 1] : tensor<64x32xf32> to tensor<?x32xf32>
```

动态 size 要求 handle 指向“恰好一个 index 结果”的 payload op。若 match 不到 call site，报错是：

```text
dynamic.mlir:13:24: error: expected as many dynamic size-producing operations (0) as target ops (1)
```

## 出口 B：`scf.forall` 与 `shared_outs`

`tile_using_forall`（`LinalgTransformOps.td:2418`）生成并行 iteration space。同样的 matmul、`tile_sizes [4, 8]`：

`实测`：

```bash
"$MLIR/mlir-opt" --transform-interpreter forall.mlir
```

```text
%0 = scf.forall (%arg3, %arg4) in (16, 2) shared_outs(%arg5 = %arg2) -> (tensor<64x16xf32>) {
  %1 = affine.apply #map(%arg3)
  %2 = affine.apply #map1(%arg4)
  %extracted_slice = tensor.extract_slice %arg0[%1, 0] [4, 32] [1, 1] : tensor<64x32xf32> to tensor<4x32xf32>
  %extracted_slice_0 = tensor.extract_slice %arg1[0, %2] [32, 8] [1, 1] : tensor<32x16xf32> to tensor<32x8xf32>
  %extracted_slice_1 = tensor.extract_slice %arg5[%1, %2] [4, 8] [1, 1] : tensor<64x16xf32> to tensor<4x8xf32>
  %3 = linalg.matmul ins(%extracted_slice, %extracted_slice_0 : tensor<4x32xf32>, tensor<32x8xf32>) outs(%extracted_slice_1 : tensor<4x8xf32>) -> tensor<4x8xf32>
  scf.forall.in_parallel {
    tensor.parallel_insert_slice %3 into %arg5[%1, %2] [4, 8] [1, 1] : tensor<4x8xf32> into tensor<64x16xf32>
  }
}
```

与 `scf.for` 的三处结构差异：

| 维度 | `scf.for` | `scf.forall` |
| --- | --- | --- |
| 迭代空间 | 每层一个循环，嵌套 | 一个多维 `in (16, 2)` |
| 结果传递 | `iter_args` + `scf.yield` | `shared_outs` block 参数 + `in_parallel` |
| 写回 | `tensor.insert_slice` | `tensor.parallel_insert_slice` |

`shared_outs` 的语义在 `SCFOps.td:336`：tensor 操作数在所有“线程”间共享，必须通过 block 参数访问；多个线程写同一 buffer 属于竞争。`scf.forall.in_parallel`（`SCFOps.td:678`）是 terminator，里面每个 op 对应一个 forall result。

### `num_threads` 与 `mapping`

`实测`：`num_threads [10, 20]` 加 GPU mapping。

```bash
"$MLIR/mlir-opt" --transform-interpreter forall_map.mlir
```

```text
#map = affine_map<(d0) -> (d0 * 7)>
#map2 = affine_map<(d0) -> (d0 * -7 + 64, 7)>
%0 = scf.forall (%arg3, %arg4) in (10, 20) shared_outs(%arg5 = %arg2) -> (tensor<64x16xf32>) {
  %1 = affine.apply #map(%arg3)
  %3 = affine.min #map2(%arg3)
  %9 = affine.apply #map(%arg3)
  %extracted_slice = tensor.extract_slice %arg0[%9, 0] [%3, 32] [1, 1] : tensor<64x32xf32> to tensor<?x32xf32>
} {mapping = [#gpu.thread<y>, #gpu.thread<x>]}
```

tile size 不是 4 了，而是 `ceilDiv(64, 10) = 7`、`ceilDiv(16, 20) = 1`（文档在 `LinalgTransformOps.td:2427`）。`mapping` 原样挂到生成的 `scf.forall` 上，供后续 GPU 映射消费。

### 切 reduction 维：warning 不是装饰

`实测`：`tile_sizes [0, 0, 8]` 切 K。

```text
forall_reduction.mlir:2:8: warning: tiling is not thread safe at axis #2
```

warning 之后 IR 仍然生成：一个 `in (4)` 的 forall，每个“线程”都读整块 C、算自己的 K 分片、再 `parallel_insert_slice` 整块 `64x16` 写回。这正是数据竞争。文档把责任明确交给调用方（`LinalgTransformOps.td:2436`）："It is the user's responsibility to ensure that `num_threads/tile_sizes` is a valid tiling specification (i.e. that only tiles parallel dimensions...)"。看到 warning 就该停手，改用 `tile_reduction_using_forall` 或保持 K 在 `scf.for` 里。

## 契约总表与 op 语义族

### 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| `tile_sizes` 长度 ≤ iteration domain 维数 | `TileUsingForOp::apply`（`LinalgTransformOps.cpp:3796`） | `too many tiles provided, expected at most 3 found 4` | 数 `linalg.matmul` 的 maps domain |
| `%loops` 结果数 = `len(static_sizes) - count(0)` | `TileUsingForOp::verify`（`LinalgTransformOps.cpp:3645`） | `expected number of loops to tile (3) ... (2)` | 先定 tile，再写结果个数 |
| `0` 表示该维不切、不生成 loop | 文档 `LinalgTransformOps.td:2298` | 误以为“切 0 大小” | 看输出是否少一层循环 |
| 边界由 `getIterationDomain` 给出 | `TilingInterface.td:92` | 非 TilingInterface op 直接失败 | 对 `func.func` 试 tile |
| `scf.for` 用 `iter_args` 串结果 | `generateLoopNestUsingForOp`（`TileUsingInterface.cpp:389`） | `yield` 类型不匹配 | 读 `iter_args(...) -> (tensor<...>)` |
| `scf.forall` 用 `shared_outs` + `parallel_insert_slice` | `generateLoopNestUsingForallOp`（`TileUsingInterface.cpp:558`） | 并行区内用普通 `insert_slice` 语义错 | 找 `scf.forall.in_parallel` |
| 不整除时 tile 大小由 `affine.min` 给出 | tiling 驱动 | 手抄静态尺寸 → 越界 | 60x32 + `[8, 8]` |
| `forall` 只切 parallel 维 | 调用方责任（`LinalgTransformOps.td:2436`） | `not thread safe at axis #2`，结果错 | 看 warning 的 axis 号 |

### op 语义族

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| transform 入口 | `transform.structured.tile_using_for` | 生成顺序 `scf.for` nest | Ch16/17 的向量化与 loop lowering |
| transform 入口 | `transform.structured.tile_using_forall` | 生成并行 `scf.forall` | GPU/线程映射（Ch31） |
| transform 入口 | `transform.structured.tile_reduction_using_forall` | 沿 reduction 维切并合并 partial result | 并行归约 |
| 循环 | `scf.for` | 顺序循环 + `iter_args` | `--convert-scf-to-cf`（Ch21） |
| 循环 | `scf.forall` | 多维并行 + `shared_outs` | Ch19、GPU 后端 |
| 切片 | `tensor.extract_slice` / `tensor.insert_slice` | 读/写 tile | `scf.for` 循环体 |
| 切片 | `tensor.parallel_insert_slice` | 并行写回 tile | `scf.forall.in_parallel` |
| 计算 | `linalg.matmul` / `linalg.generic` | tile 内的实际运算 | 后续 fusion/vectorize |

## 踩雷集锦

1. **按操作数个数给 tile_sizes**。后果：`too many tiles provided, expected at most 3 found 4`。正确做法：按 iteration domain 给，matmul 是 `(M, N, K)`。
2. **`%loops` 数量写少**。后果：`expected number of loops to tile (3) to match number of loops results (2)`（实际输出里 `loops` 带反引号）。正确做法：`%loops` 数 = 非零 tile size 数。
3. **改 `%loops` 数量时忘了同步类型列表**。后果：`operation defines 3 results but was provided 2 to bind`。正确做法：SSA 名、`%loops:N`、结果类型列表三者一起改。
4. **把 `0` 当“切 0”**。后果：该维没有 loop，后续按“有 N 层循环”写的 pass 全错。正确做法：`0` = 不切；`tile_sizes` 可以短于维数，未列出的维同样不切。
5. **假设 tile 一定整除**。后果：`affine.min` 出现、slice 类型变 `?`，手写静态尺寸会越界。正确做法：读 `affine.min`，用动态 size。
6. **用 `tile_using_forall` 切 reduction 维**。后果：`warning: tiling is not thread safe at axis #2`，结果竞争。正确做法：reduction 维留给 `scf.for` 或 `tile_reduction_using_forall`。
7. **以为 `iter_args` 是 tile 大小**。后果：误读类型，以为 tiling 没生效。正确做法：`iter_args` 是**整个结果 tensor**，tile 大小在 slice 上。
8. **动态 size 没给 call site**。后果：`expected as many dynamic size-producing operations (0) as target ops (1)`。正确做法：handle 必须 match 到恰好一个 index 结果的生产 op。
9. **以为 tiling 会删掉原 op**。后果：在原 op 上继续改，改到的是死代码。正确做法：tiling 用新 nest 替换原 op；后续从 `%tiled` 句柄拿。

## 动手练习

1. **数循环并对比参数**。先跑 baseline `[4, 8]`，数 `scf.for` 层数和每层 step；再复制成 `tile0.mlir`（`[0, 8]`，结果写 `%tiled, %loop`）和 `tile3.mlir`（`[2, 4, 8]`，结果写 `%tiled, %loops:3` 并补一个返回类型）。解释三者 loop 数为何不同。

```bash
"$MLIR/mlir-opt" --transform-interpreter tile.mlir  | grep -E "scf.for|extract_slice"
"$MLIR/mlir-opt" --transform-interpreter tile0.mlir | grep "scf.for"
"$MLIR/mlir-opt" --transform-interpreter tile3.mlir | grep "scf.for"
```

2. **验证 interchange**。在 `tile.mlir` 的 `tile_sizes [4, 8]` 后面加 `interchange = [1, 0]`，存成 `interchange.mlir`，确认外层是 N（16/8）、内层是 M（64/4），但 slice 仍是 `4x32`。

```bash
"$MLIR/mlir-opt" --transform-interpreter interchange.mlir | grep "scf.for"
```

3. **走 forall 两条路**。把 transform 脚本里的 op 换成 `tile_using_forall`（结果接成 `%tiled, %forall`），分别存成 `forall.mlir`/`forall_map.mlir`/`forall_reduction.mlir`：先 `tile_sizes [4, 8]` 看 `shared_outs`/`parallel_insert_slice`；再 `num_threads [10, 20]` 加 `mapping = [#gpu.thread<y>, #gpu.thread<x>]`，看 `ceilDiv` 变成 7；最后切 K，确认 warning。

```bash
"$MLIR/mlir-opt" --transform-interpreter forall.mlir | grep -E "scf.forall|parallel_insert"
"$MLIR/mlir-opt" --transform-interpreter forall_map.mlir | grep "mapping"
"$MLIR/mlir-opt" --transform-interpreter forall_reduction.mlir 2>&1 | grep "warning"
```

4. **制造 partial tile**。把输入和 `tile_sizes` 一起改成 M=60、`[8, 8]`，存成 `partial.mlir`，找到 `affine.min` 并解释 `-d0 + 60` 的含义。

```bash
"$MLIR/mlir-opt" --transform-interpreter partial.mlir | grep -E "affine.min|extract_slice"
```

## 本章重点整理

- **tile_sizes 按迭代维给**，不是按操作数；matmul 是 `(M, N, K)`。
- **`0` = 不切**：不生成 loop，`%loops` 个数随之减少。
- **`%loops` 数 = 非零 tile size 数**，且 op 结果是 `(tiled_op, loops...)`。
- **`scf.for` 出口用 `iter_args` 串整个 tensor**，tile 结果靠 `insert_slice` 写回。
- **`scf.forall` 出口用 `shared_outs` + `parallel_insert_slice`**，写回必须走 `in_parallel`。
- **不整除产生 `affine.min`**，slice 类型退化为动态；这是合法 IR，不是错误。
- **`num_threads` 用 `ceilDiv` 算 tile**，`mapping` 原样挂到 forall 上。
- **forall 切 reduction 维有 warning**：并行安全由调用方负责。

## 自我检核

- [ ] 能说出 matmul 的三个 iteration dim 及哪个是 reduction
- [ ] 能预测 `[4, 8]`、`[0, 8]`、`[2, 4, 8]` 的 loop 数
- [ ] 能解释 `%loops` 个数与 tile size 的关系
- [ ] 能读懂 `iter_args` 的类型为什么是整个 tensor
- [ ] 能解释 `affine.min` 在 partial tile 中的作用
- [ ] 能区分 `insert_slice` 与 `parallel_insert_slice` 的使用场景
- [ ] 知道 `num_threads` 的 tile 大小是 `ceilDiv` 算出来的
- [ ] 看到 `not thread safe at axis #N` 知道该怎么改

## 延伸阅读

- **[MLIR 源码：`LinalgTransformOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.td)**
  - **读哪里**：`:2280` 的 `TileUsingForOp`，`:2298` 的 `0` 语义，`:2418` 的 `TileUsingForallOp`，`:2427` 的 `ceilDiv`，`:2436` 的并行安全责任。
  - **学什么**：tile_sizes 的逐条语义（0、动态、interchange）与 forall 的并行责任。
  - **和本章的关联**：本章所有 tile_sizes/num_threads 规则都来自这两段文档。

- **[MLIR 源码：`TileUsingInterface.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/SCF/Transforms/TileUsingInterface.cpp)**
  - **读哪里**：`:1115` 的 `tileUsingSCF`，`:389` 的 for 版 nest，`:558` 的 forall 版 nest，`:1201` 取 tiled implementation。
  - **学什么**：两种出口如何共用同一套 TilingInterface 方法。
  - **和本章的关联**：`[4,8]`、`[0,8]`、`[2,4,8]` 三种输出都由这里的 nest 生成逻辑决定。

- **[MLIR 源码：`LinalgTransformOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp)**
  - **读哪里**：`:3655` 的 `TileUsingForOp::apply`，`:3796` 的 tile 数检查，`:3853` 调 `tileUsingSCF`，`:4137` 的 `TileUsingForallOp::apply`。
  - **学什么**：transform op 只是参数解析壳，真正工作的是 SCF 驱动。
  - **和本章的关联**：命令行的 transform 就是这样把参数交给 SCF 驱动的。

- **[MLIR 源码：`SCFOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td)**
  - **读哪里**：`:157` 的 `ForOp`，`:336` 的 `ForallOp`（`shared_outs` 语义），`:678` 的 `InParallelOp`。
  - **学什么**：两种循环的 region/terminator 契约。
  - **和本章的关联**：`iter_args` 与 `shared_outs` 的类型/终止符规则决定了输出 IR 的合法性。

- **[MLIR 源码：`TilingInterface.h`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Interfaces/TilingInterface.h)**
  - **读哪里**：`:44` 起对 tiling 的抽象说明，`:54` 的 `ReductionTilingStrategy` 三档。
  - **学什么**：三种 reduction 切分策略的差别，以及 `FullReduction` 为什么保持顺序累加。
  - **和本章的关联**：解释 `[2, 4, 8]` 切 K 后为什么仍用 `iter_args` 累加。

---

tiling 只解决“切块”。下一章把生产者吸进消费者的循环体：elementwise fusion 与 tile-and-fuse。

→ [Ch 15 Fusion：producer/consumer 与 tile-and-fuse](./15-linalg-fusion.md)
