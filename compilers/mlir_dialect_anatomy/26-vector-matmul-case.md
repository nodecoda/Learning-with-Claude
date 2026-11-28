# Ch 26 端到端案例：64³ matmul 的 tile → vectorize → LLVM

> **目标**：从 `linalg.matmul` 出发，完整跑通 `tile [4,16,8]` → `vectorize [4,16,8] create_named_contraction` → `one-shot-bufferize` → `vector-to-scf` → `vector-to-llvm` → LLVM IR → `.o`。学完本章，你能为每一步写出输入/输出形状，能解释为什么 tile 的三个 size 必须覆盖 K，能在降级残留时定位是哪一个 pass 没插队。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

Ch16 的 4×8×16 matmul 太小，tile 和 vectorize 的关系被隐藏了：不 tile 也能直接向量化，`vector_sizes` 是否等于 tile size 看不出差别。真实流水线不是这样。

生产路径通常是：

1. 用一个 **tile** 把大 matmul 切成能放进寄存器的块；
2. 对块做 **vectorize**，块形状决定 vector 形状；
3. bufferize 成 memref；
4. 把 2-D transfer 拆成循环；
5. 把 vector 运算降成 LLVM；
6. translate + `llc` 出目标文件。

这六步里任何一步的形状假设错了，错误都不会在当步爆，而是在两三步之后以“残留 op”或“verify 失败”的形式出现。本章用 64×64×64 的 matmul 把这条链钉死。

## 先建立直觉：三层循环套一个 4×16×8 的向量核

```text
tensor<64x64xf32> A, B, C
            |
            | tile_sizes [4, 16, 8]
            v
  scf.for i = 0..64 step 4
    scf.for j = 0..64 step 16
      scf.for k = 0..64 step 8
        A_tile: tensor<4x8>    (i, k)
        B_tile: tensor<8x16>   (k, j)
        C_tile: tensor<4x16>   (i, j)
        vector.contract
          vector<4x8> * vector<8x16> -> vector<4x16>
        insert into C
```

三个 size 分别对应 matmul 的三个迭代维：

| 维 | tile size | 作用 | 对应 vector 形状 |
|---|---|---|---|
| M | 4 | 结果行块 | `vector<4x...>` |
| N | 16 | 结果列块 | `vector<...x16>` |
| K | 8 | 归约块 | contract 的 reduction 维 = 8 |

`[4, 16, 8]` 不是随手写的：它同时是 tile size 和 vector size，所以内层块刚好被一个 contract 吃完，不需要 mask。64 能被 4、16、8 整除，`in_bounds` 全是 true。

## 基线：64³ matmul 与 transform 脚本

输入 `/tmp/mlir-anatomy/ch26/base.mlir`：

```mlir
func.func @matmul(%A: tensor<64x64xf32>, %B: tensor<64x64xf32>,
                  %C: tensor<64x64xf32>) -> tensor<64x64xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<64x64xf32>, tensor<64x64xf32>)
                     outs(%C : tensor<64x64xf32>) -> tensor<64x64xf32>
  return %0 : tensor<64x64xf32>
}
```

调度脚本：

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} in %root
        : (!transform.any_op) -> !transform.any_op
    %tiled, %loops:3 = transform.structured.tile_using_for %mm tile_sizes [4, 16, 8]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
    transform.structured.vectorize %tiled vector_sizes [4, 16, 8] create_named_contraction
        : !transform.any_op
    transform.yield
  }
}
```

两个签名细节必须先记住：

- `tile_using_for` 返回 **1 个 tiled op + N 个 loop**。`tile_sizes` 里 3 个非零 size，所以是 `%tiled, %loops:3`，类型列表一共 4 个 `!transform.any_op`（`LinalgTransformOps.td:2280`）。
- `transform.structured.vectorize` 的 `results = (outs)`（`LinalgTransformOps.td:2666`）。它是 in-place 改写，不能写 `%v = ...`。

把两段拼起来跑：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
cat /tmp/mlir-anatomy/ch26/base.mlir /tmp/mlir-anatomy/ch26/pipeline.mlir \
  > /tmp/mlir-anatomy/ch26/tile_vec.mlir
"$MLIR/mlir-opt" --transform-interpreter /tmp/mlir-anatomy/ch26/tile_vec.mlir \
  > /tmp/mlir-anatomy/ch26/vec.mlir
```

`实测` 的 `vec.mlir` 关键片段：

```text
%0 = scf.for %arg3 = %c0 to %c64 step %c4 iter_args(%arg4 = %arg2) -> (tensor<64x64xf32>) {
  %1 = scf.for %arg5 = %c0_0 to %c64_2 step %c16 iter_args(%arg6 = %arg4) -> (tensor<64x64xf32>) {
    %2 = scf.for %arg7 = %c0_1 to %c64_3 step %c8 iter_args(%arg8 = %arg6) -> (tensor<64x64xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%arg3, %arg7] [4, 8] [1, 1] : tensor<64x64xf32> to tensor<4x8xf32>
      %extracted_slice_4 = tensor.extract_slice %arg1[%arg7, %arg5] [8, 16] [1, 1] : tensor<64x64xf32> to tensor<8x16xf32>
      %extracted_slice_5 = tensor.extract_slice %arg8[%arg3, %arg5] [4, 16] [1, 1] : tensor<64x64xf32> to tensor<4x16xf32>
      %3 = vector.transfer_read %extracted_slice[%c0_9, %c0_9], %cst {in_bounds = [true, true]} : tensor<4x8xf32>, vector<4x8xf32>
      %4 = vector.transfer_read %extracted_slice_4[%c0_11, %c0_11], %cst_10 {in_bounds = [true, true]} : tensor<8x16xf32>, vector<8x16xf32>
      %5 = vector.transfer_read %extracted_slice_5[%c0_13, %c0_13], %cst_12 {in_bounds = [true, true]} : tensor<4x16xf32>, vector<4x16xf32>
      %6 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %3, %4, %5 : vector<4x8xf32>, vector<8x16xf32> into vector<4x16xf32>
      %7 = vector.transfer_write %6, %extracted_slice_5[%c0_14, %c0_14] {in_bounds = [true, true]} : vector<4x16xf32>, tensor<4x16xf32>
      %inserted_slice = tensor.insert_slice %7 into %arg8[%arg3, %arg5] [4, 16] [1, 1] : tensor<4x16xf32> into tensor<64x64xf32>
```

这段输出同时证明了三件事：

- tile 生成了 3 层 `scf.for`，步长分别是 4、16、8；
- 每个循环体只处理 4×8、8×16、4×16 的切片；
- 切片被一个 `vector.contract` 吃完，没有 `vector.multi_reduction`。

`实测` 计数：1 条 `vector.contract`、3 条 `vector.transfer_read`、1 条 `vector.transfer_write`、3 条 `tensor.extract_slice`、1 条 `tensor.insert_slice`。

## 每一步的 IR 形状变化

| 步骤 | 命令 | 顶层形状 | 关键 op | vector 形状 | 残留检查 |
|---|---|---|---|---|---|
| 基线 | `mlir-opt base.mlir` | `tensor<64x64>` ×3 | `linalg.matmul` | 无 | 无 |
| tile | `--transform-interpreter`（只 tile） | 3 层 `scf.for` | `extract_slice` + `linalg.matmul` + `insert_slice` | 无 | 无 |
| vectorize | 同上，加 `vectorize` | 3 层 `scf.for` | 3 read + contract + write | `4x8`、`8x16`、`4x16` | 0 `linalg.matmul` |
| bufferize | `--one-shot-bufferize` | 3 层 `scf.for` | `memref.subview` + `memref.copy` | 同上 | 0 `tensor.*` |
| vector→scf | `--convert-vector-to-scf` | 11 层 `scf.for` | `vector.type_cast` + 1-D load/store | 每行 `vector<8>` 等 | 0 `vector.transfer` |
| vector→llvm | 完整链 | `llvm.func` | `llvm.intr.vector.reduce.fadd` | `vector<8xf32>` | 0 vector/scf/memref |
| translate | `mlir-translate` | `define` | `fmul` + `fadd` | `<8 x float>` | 0 方言 op |
| llc | `llc -filetype=obj` | `.o` | 机器码 | — | 10056 bytes |

这张表里最容易误读的是 “vector→scf 11 层循环”。其中 3 层是 tile 的 M/N/K 循环，另外 8 层来自 4 次 transfer 的拆行：A、B、C 各 2 层，写回 2 层。`实测` 计数正是 11 个 `scf.for`、4 个 `vector.type_cast`。

## tile：三个 size 都要落到 K

下面这个写法看起来“只切 M/N，K 留给内层”，实际会让后面的 vectorize 失败：

```mlir
%tiled, %loops:2 = transform.structured.tile_using_for %mm tile_sizes [4, 16, 0]
    : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
transform.structured.vectorize %tiled vector_sizes [4, 16, 8] create_named_contraction : !transform.any_op
```

`实测` 报错：

```text
error: Attempted to vectorize, but failed
  %0 = linalg.matmul ins(%A, %B : tensor<64x64xf32>, tensor<64x64xf32>)
```

原因：`tile_sizes` 里的 `0` 表示“这一维不切”。K 不切，内层 matmul 的 K 还是 64；`vector_sizes [4, 16, 8]` 的 8 小于 64，masked vectorization 的前提不成立（vector size 必须 ≥ 迭代域，见 `Vectorization.cpp:2273` 的 `vectorizeLinalgOpPrecondition`）。正确做法是让 K 也切到 8：

```mlir
%tiled, %loops:3 = transform.structured.tile_using_for %mm tile_sizes [4, 16, 8]
    : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
```

另一个真实错误是 loop 结果个数和 tile size 个数对不上。`tile_sizes [4, 16, 8]` 有 3 个非零 size，必须写 `%loops:3`；写成 `%loops:2`：

```text
error: 'transform.structured.tile_using_for' op expected number of loops to tile (3) to match number of `loops` results (2)
```

`tile_sizes` 里有 0 时，loop 个数按**非零 size** 算。`[4, 16, 0]` 只能写 `%tiled, %loops:2`，但那样又会导致上面的向量化失败。所以这个案例里最省事的选择就是三个都切。

## vectorize：contract 的 maps、iterator_types 与 in_bounds

`实测` 的 contract 三个 map 是：

```text
#map  = affine_map<(d0, d1, d2) -> (d0, d2)>   // A: (m, k)
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>   // B: (k, n)
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>   // C: (m, n)
```

对应：

```text
vector.contract {indexing_maps = [#map, #map1, #map2],
                 iterator_types = ["parallel", "parallel", "reduction"],
                 kind = #vector.kind<add>}
  %3, %4, %5 : vector<4x8xf32>, vector<8x16xf32> into vector<4x16xf32>
```

- `iterator_types[0] = parallel` 对应 M；
- `iterator_types[1] = parallel` 对应 N；
- `iterator_types[2] = reduction` 对应 K；
- `kind = add` 表示 `C += A * B`，第三个 operand `%5` 是累加器。

`create_named_contraction` 的作用不是“优化一下”，而是**决定产物形态**。不带它时，同一份输入会生成 `vector.multi_reduction <add>`；这个 op 不会被 `--convert-vector-to-llvm` 消化，必须额外插 `--lower-vector-multi-reduction`。本章选择 contract，是为了让 LLVM 出口直接吃。

`in_bounds` 三个都是 `[true, true]`，因为 64 分别能被 4、8、16 整除，切片永远完整。只要把 64 换成不能被 tile size 整除的形状，vectorize 就会生成 `vector.create_mask` + `vector.mask`；那会进入 Ch16 的 masked 分支，本章不走。

## bufferize：tensor 值语义变成 memref 视图

```bash
"$MLIR/mlir-opt" --transform-interpreter \
  --one-shot-bufferize='bufferize-function-boundaries' \
  /tmp/mlir-anatomy/ch26/tile_vec.mlir > /tmp/mlir-anatomy/ch26/buf.mlir
```

`实测` 输出：

```text
func.func @matmul(%arg0: memref<64x64xf32, strided<[?, ?], offset: ?>>,
                  %arg1: memref<64x64xf32, strided<[?, ?], offset: ?>>,
                  %arg2: memref<64x64xf32, strided<[?, ?], offset: ?>>)
    -> memref<64x64xf32, strided<[?, ?], offset: ?>> {
  ...
  %subview = memref.subview %arg0[%arg3, %arg7] [4, 8] [1, 1]
      : memref<64x64xf32, strided<[?, ?], offset: ?>> to memref<4x8xf32, strided<[?, ?], offset: ?>>
  %subview_4 = memref.subview %arg1[%arg7, %arg5] [8, 16] [1, 1]
      : memref<64x64xf32, strided<[?, ?], offset: ?>> to memref<8x16xf32, strided<[?, ?], offset: ?>>
  %subview_5 = memref.subview %arg8[%arg3, %arg5] [4, 16] [1, 1]
      : memref<64x64xf32, strided<[?, ?], offset: ?>> to memref<4x16xf32, strided<[?, ?], offset: ?>>
  ...
  memref.copy %subview_5, %subview_15 : memref<4x16xf32, ...> to memref<4x16xf32, ...>
```

形状没变，语义变了：`tensor.extract_slice` 变成 `memref.subview`，`tensor.insert_slice` 变成一次 `memref.copy`。`实测` 计数：4 条 `memref.subview`（其中一条是 copy 的重复视图）、1 条 `memref.copy`。

为什么先 bufferize 再降 vector？因为 `vector.transfer_*` 在 tensor 上是值语义，写回会产生新 tensor；bufferize 后写回是 memref store，后续 `--convert-vector-to-scf` 可以直接生成 `memref.load/store`。本案例的 bufferize 输出里已经没有任何 `tensor.*`。

## 降到 LLVM：完整命令与真实产物

先把 transform 脚本从 IR 里擦掉，再走完整链：

```bash
"$MLIR/mlir-opt" --transform-interpreter --test-transform-dialect-erase-schedule \
  --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-vector-to-scf --convert-scf-to-cf --convert-vector-to-llvm \
  --expand-strided-metadata --lower-affine \
  --finalize-memref-to-llvm --convert-arith-to-llvm --convert-ub-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/ch26/tile_vec.mlir > /tmp/mlir-anatomy/ch26/ll.mlir
```

`实测` 结果：

```text
opt_exit=0
ll.mlir = 1087 行
memref/vector/scf/tensor/linalg/affine 残留 = 0
```

`ll.mlir` 的函数签名是 memref descriptor 展开后的 21 个参数：

```text
llvm.func @matmul(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64, ...,
                  %arg14: !llvm.ptr, %arg15: !llvm.ptr, ..., %arg20: i64)
    -> !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
```

contract 已经被拆成逐输出的 `fmul <8 x float>` + `llvm.vector.reduce.fadd.v8f32`：

```text
%632 = extractvalue [4 x <8 x float>] %177, 0
%633 = fmul <8 x float> %632, %586
%634 = call float @llvm.vector.reduce.fadd.v8f32(float 0.000000e+00, <8 x float> %633)
```

`实测` 计数：**64 条 `fmul <8 x float>`、64 条 `call ... reduce.fadd`**，正好对应 4×16 个输出元素。`grep -c` 会得到 65，因为末尾还有 1 条 `declare float @llvm.vector.reduce.fadd.v8f32`；数调用时要匹配 `call `。

继续 translate + `llc`：

```bash
"$MLIR/mlir-translate" --mlir-to-llvmir /tmp/mlir-anatomy/ch26/ll.mlir \
  > /tmp/mlir-anatomy/ch26/ll.ll
"$MLIR/llc" -filetype=obj /tmp/mlir-anatomy/ch26/ll.ll \
  -o /tmp/mlir-anatomy/ch26/ll.o
```

`实测`：

```text
ll.ll = 1056 行
define { ptr, ptr, i64, [2 x i64], [2 x i64] } @matmul(ptr %0, ptr %1, i64 %2, ...)
llc_exit=0
ll.o = 10056 bytes
```

`guided`：`.o` 里具体选了哪些 SIMD 指令、是否比标量快，取决于 `llc` 的 target/CPU 与 benchmark。本章只验证“能降到 LLVM IR 并生成目标文件”，不做性能结论。

## 本机第一次跑不通的两处（已修）

这两处不是理论坑，是这次实跑真实撞到的。最终命令里的 `--expand-strided-metadata --lower-affine` 就是修复结果。

### 卡点一：少了 `--expand-strided-metadata`，`memref.subview` 残留

第一次的链只写到 `--finalize-memref-to-llvm`：

```text
/tmp/mlir-anatomy/ch26/ll2.mlir:87:16: error: Dialect `memref' not found for custom op 'memref.subview'
    %subview = memref.subview %25[%38, %47] [4, 8] [1, 1] : ...
```

原因：bufferize 产生的 `memref.subview` 带动态 stride，`--finalize-memref-to-llvm` 不会直接把它吃掉。nearest working path 是在 `--convert-vector-to-llvm` 之后加：

```bash
--expand-strided-metadata
```

它把 subview 展开成 `memref.reinterpret_cast` / 偏移计算，后面才能 finalize。

### 卡点二：加了 expand 但没 `--lower-affine`，`affine.apply` 残留

加上 expand 后，translate 报：

```text
/tmp/mlir-anatomy/ch26/ll.mlir:118:12: error: unexpected error: Dialect `affine' not found for custom op 'affine.apply'
    %107 = affine.apply #map()[%100, %54, %104, %62, %106]
```

原因：`--expand-strided-metadata` 会生成 `affine.apply` 来计算动态偏移。nearest working path 是在它后面补：

```bash
--lower-affine
```

两处都修完后，残留检查才变成 0。**这就是“pass 退出 0 不等于降级完成”的典型现场**：`mlir-opt` 一直成功，错误直到 `mlir-translate` 才出现。

## 契约表：这条流水线靠什么成立

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| `tile_sizes` 的非零个数 = `loops` 结果数 | `tile_using_for` 签名（`LinalgTransformOps.td:2280`） | parse 报 `expected number of loops to tile` | 数非零 size |
| tile 后的每维 ≤ 对应 `vector_sizes` | `vectorizeLinalgOpPrecondition`（`Vectorization.cpp:2273`） | `Attempted to vectorize, but failed` | 比较 tile size 与 vector size |
| `transform.structured.vectorize` 无返回值 | `results = (outs)`（`LinalgTransformOps.td:2666`） | `cannot name an operation with no results` | 不要写 `%v =` |
| `create_named_contraction` 决定 contract vs multi_reduction | `VectorizeOp` 的 unit attr（`LinalgTransformOps.td:2663`） | 产物是 `vector.multi_reduction`，LLVM 出口不认 | `grep 'vector.contract'` |
| contract 的 maps 必须是 `(m,k),(k,n),(m,n)` | `vector.contract` verifier + lowering | 数值错或无法降成 matmul | 对照三个 map |
| iterator_types 必须是 `parallel,parallel,reduction` | contract verifier | parse/verify 失败 | 数 2 个 parallel + 1 个 reduction |
| bufferize 后才能稳定走 memref 循环 | one-shot bufferize + `bufferize-function-boundaries` | tensor 值语义残留，后续写回变新 tensor | `grep 'tensor\.'` |
| rank > 1 的 transfer 先过 SCF | `ConvertVectorToLLVMPass.cpp:86-87` | 2-D transfer 残留 | `grep 'vector.transfer'` |
| 动态 subview 先 expand 再 finalize | `--expand-strided-metadata` | translate 报 `Dialect memref not found` | `grep 'memref.subview'` |
| expand 产生的 affine 先 lower | `--lower-affine` | translate 报 `Dialect affine not found` | `grep 'affine.apply'` |
| 函数边界 memref 展开成 5 字段 descriptor | LLVM translation（Ch29） | ABI 参数个数对不上 | 数 `ptr + 2×i64 + 2×(i64,i64)` |

## op 语义族：这条链上每个 op 的角色

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 分块 | `transform.structured.tile_using_for` | 把 iteration domain 切成 tile，生成 `scf.for` | vectorize |
| 向量化 | `transform.structured.vectorize` | 把 tile 内 linalg op 改成 vector op | contract/transfer |
| 收缩 | `vector.contract` | maps + iterator_types 表达 `C += A*B` | `--convert-vector-to-llvm` |
| 搬运 | `vector.transfer_read/write` | 切片 ↔ vector | `--convert-vector-to-scf` |
| 缓冲化 | `memref.subview` / `memref.copy` | tensor 切片/写回变 memref 视图与拷贝 | vector→scf |
| 拆行 | `vector.type_cast` + `scf.for` | 2-D transfer 拆成逐行 1-D 搬运 | vector→llvm |
| 指令化 | `llvm.intr.vector.reduce.fadd` | 把 dot-product 降成 LLVM 归约 intrinsic | `mlir-translate` |
| ABI | `!llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>` | memref descriptor 的 5 字段 | `llc` |

## 踩雷集锦

1. **tile 只切 M/N，不切 K**
   错误写法：`tile_sizes [4, 16, 0]` 配 `vector_sizes [4, 16, 8]`。
   真实后果：`error: Attempted to vectorize, but failed`。
   正确做法：K 也切到 8，写 `tile_sizes [4, 16, 8]`。

2. **`loops` 结果个数写错**
   错误写法：`tile_sizes [4, 16, 8]` 配 `%loops:2`。
   真实后果：`expected number of loops to tile (3) to match number of 'loops' results (2)`。
   正确做法：`%tiled, %loops:3`，类型列表 4 个。

3. **把 vectorize 写成有返回值**
   错误写法：`%v = transform.structured.vectorize ...`。
   真实后果：`error: cannot name an operation with no results`。
   正确做法：单独一行调用，后续继续用 `%tiled` 句柄。

4. **忘了 `create_named_contraction`**
   错误写法：`transform.structured.vectorize %tiled vector_sizes [4, 16, 8]`。
   真实后果：产物是 1 条 `vector.multi_reduction`；完整链 residue=1，translate 报 `Dialect vector not found for custom op 'vector.multi_reduction'`。
   正确做法：加 `create_named_contraction`，或额外插 `--lower-vector-multi-reduction`。

5. **bufferize 后只跑 `--convert-vector-to-llvm`**
   错误写法：跳过 `--convert-vector-to-scf`。
   真实后果：4 条 `vector.transfer_*` 残留（3 read + 1 write），退出码仍是 0。
   正确做法：先 `--convert-vector-to-scf --convert-scf-to-cf`，再 `--convert-vector-to-llvm`。

6. **少了 `--expand-strided-metadata`**
   错误写法：`--convert-vector-to-llvm --finalize-memref-to-llvm` 直接收尾。
   真实后果：translate 报 `Dialect memref not found for custom op 'memref.subview'`。
   正确做法：在 vector-to-llvm 后加 `--expand-strided-metadata`。

7. **加了 expand 但没 `--lower-affine`**
   错误写法：`--expand-strided-metadata --finalize-memref-to-llvm`。
   真实后果：translate 报 `Dialect affine not found for custom op 'affine.apply'`。
   正确做法：expand 后补 `--lower-affine`。

8. **transform 脚本留在 IR 里**
   错误写法：不加 `--test-transform-dialect-erase-schedule` 就 translate。
   真实后果：`Dialect transform not found for custom op 'transform.named_sequence'`。
   正确做法：在 pipeline 开头擦掉调度，或手动移除 transform module。

## 动手练习

1. **换 tile 大小**
   把 `tile_sizes` 和 `vector_sizes` 同时改成 `[8, 16, 8]`，重跑全链。记录：3 层循环的步长、contract 的 vector 类型、`ll.o` 字节数。预期 M 维从 4 变 8，其余不变。

2. **只改 N**
   固定 `[4, 16, 8]` 的 M/K，把 N 改成 32，观察 `vector.contract` 的 N 维和 `ll.mlir` 里 reduce 的数量。用“输出元素数 = M×N”解释 reduce 条数变化。

3. **去掉 contraction，走 multi-reduction**
   删掉 `create_named_contraction`，先确认产物是 `vector.multi_reduction`；再在完整链里加 `--lower-vector-multi-reduction`，比较两次的 `ll.mlir` 行数与 `.o` 大小。

4. **亲眼确认残留**
   对 `buf.mlir` 只跑 `--convert-vector-to-llvm`，`grep -c 'vector.transfer'` 应为 4；再补 `--convert-vector-to-scf` 后应为 0。这个练习专门治“退出码 0 就是成功”的错觉。

## 本章重点整理

- **tile size 就是 vector size**：`[4,16,8]` 同时决定三层循环步长和 contract 的三个维度。
- **K 必须切**：K 不切，内层迭代域大于 `vector_sizes[2]`，vectorize 直接失败。
- **vectorize 无返回值**：`results = (outs)`，in-place 改写。
- **contract 是 LLVM 出口的直通车**：`create_named_contraction` 省掉 multi-reduction pass。
- **bufferize 把切片变 subview**：写回从 `tensor.insert_slice` 变 `memref.copy`。
- **2-D transfer 必须先 SCF**：bufferize 后的 4 条 transfer 不会被 LLVM 出口消费。
- **动态 subview 要 expand + lower-affine**：否则 translate 分别报 memref/affine 方言缺失。
- **`ll.o` 10056 字节只是存在性证据**：性能与指令选择未测。

## 自我检核

- [ ] 能画出 64³ matmul 经 `[4,16,8]` tile 后的三层循环
- [ ] 能说出 `%tiled, %loops:3` 为什么是 4 个结果
- [ ] 能解释 K 不切时 vectorize 为什么失败
- [ ] 能写出 contract 的三个 map 和 iterator_types
- [ ] 能说出 bufferize 前后 `extract_slice/insert_slice` 变成了什么
- [ ] 能解释为什么 `--convert-vector-to-llvm` 之前要有 `--convert-vector-to-scf`
- [ ] 能复述 expand-strided-metadata 与 lower-affine 各自修了哪个报错
- [ ] 知道 `grep -c` 的 65 与真实 64 条调用的差异来自哪条 `declare`

## 延伸阅读

- **`LinalgTransformOps.td`**
  - **读哪里**：`TileUsingForOp:2280`、`VectorizeOp:2621`、`create_named_contraction:2663`、`results = (outs):2666`。
  - **学什么**：两个 transform op 的参数、返回值和失败模式。
  - **和本章的关联**：脚本里每个字段的契约来源。

- **`lib/Dialect/Linalg/Transforms/Vectorization.cpp`**
  - **读哪里**：`vectorizeLinalgOpPrecondition:2273`、`vectorizeOpPrecondition:2542`。
  - **学什么**：什么条件下 linalg op 能向量化，masked 路径要求什么。
  - **和本章的关联**：解释 K 不切时的 `Attempted to vectorize, but failed`。

- **`lib/Dialect/Vector/Transforms/LowerVectorContract.cpp`**
  - **读哪里**：`ContractionOpLowering:332`、`lowerReduction:1085`、pattern 注册 `1253`。
  - **学什么**：contract 如何拆成 dot-product 和归约。
  - **和本章的关联**：解释 64 条 `fmul` + 64 条 `reduce.fadd` 调用从哪来。

- **`lib/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.cpp`**
  - **读哪里**：contract lowering `69`、transfer max rank `86-87`。
  - **学什么**：LLVM 出口的消费清单与顺序要求。
  - **和本章的关联**：为什么 bufferize 后不能跳过 vector-to-scf。

---

64³ matmul 的 tile → vectorize → LLVM 链已经闭环。下一章离开 shaped 世界，进入 LLVM 方言的类型系统：opaque pointer、struct、array 与 data layout。

→ [Ch 27 LLVM 类型系统与 opaque pointer](./27-llvm-types-and-opaque-pointers.md)
