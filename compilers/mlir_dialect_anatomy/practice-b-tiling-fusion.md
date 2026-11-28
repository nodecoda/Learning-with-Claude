# 练习 B 手写 tiling + fusion

> **目标**：不靠现成 pass，用 `transform` dialect 手写四个 schedule：固定 tile、动态 tile size、tile 后融合 relu、非法 fusion 的诊断。做完你应该能独立写出“切生产者 + 融消费者”的调度，并在失败时从 handle 方向定位问题。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 前置

- Ch 14：`transform.structured.tile_using_for` 的返回值（tiled op + 每个 tile size 一个 loop handle）。
- Ch 15：fusion 的方向——`fuse_into_containing_op` 融的是 **producer**，不是 consumer。
- Ch 17：本练习全部停在 tensor 层，不 bufferize；tile/fuse 后的 IR 仍是 `tensor.extract_slice` / `tensor.insert_slice`。

## 实验准备

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
mkdir -p /tmp/mlir-anatomy/pb
cd /tmp/mlir-anatomy/pb
"$MLIR/mlir-opt" --version | sed -n '2p'
```

```text
LLVM version 24.0.0git
```

约定：每个题一个文件，内容是 **payload `func.func` + `module attributes {transform.with_named_sequence}`**，统一用：

```bash
"$MLIR/mlir-opt" --transform-interpreter <file>.mlir
```

`--transform-interpreter` 会执行 `@__transform_main`，并把 payload 与 transform module 一起打印。

## B 系列总览

| 题 | 考察 | 依赖 | 本机状态 |
| --- | --- | --- | --- |
| B1 | 固定 tile size，读出 tile 后的切片与 `iter_args` | Ch 14 | 已跑通 |
| B2 | tile size 来自 payload SSA 值（`%ts`） | Ch 14 | 已跑通 |
| B3 | 先 tile consumer，再把 producer 融进 loop | Ch 15 | 已跑通 |
| B4 | 识别 producer/consumer 方向反了的非法融合 | Ch 15 | 已跑通（真实报错） |

---

## B1 固定 tile：把 4x16 的 matmul 按 2x8 切

### 目标

写出一个 schedule，让 `linalg.matmul` 外层出现两层 `scf.for`，每次迭代计算一个 `2x8` 的输出 tile，K 维（8）不被切。

### 输入 IR

```mlir
func.func @matmul(%A: tensor<4x8xf32>, %B: tensor<8x16xf32>, %C: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                      outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
```

### 命令

```bash
"$MLIR/mlir-opt" --transform-interpreter b1.mlir
```

### 期望观察

```text
4x16 输出
  │ tile [2, 8]
  ▼
scf.for i = 0..4  step 2
  scf.for j = 0..16 step 8
    extract A[i:i+2, 0:8]  (2x8)
    extract B[0:8, j:j+8]  (8x8)
    extract C[i:i+2, j:j+8] (2x8, 来自 iter_args)
    matmul 2x8x8 -> 2x8
    insert_slice 回 C
```

- 两层 `scf.for`，step 分别是 `%c2`、`%c8`。
- `iter_args` 类型是 `tensor<4x16xf32>`（整块 C 在循环间传递）。
- 3 个 `tensor.extract_slice`（A、B、C），1 个 `tensor.insert_slice`。
- 小 matmul 的形状是 `2x8x8`，证明 K 维没被 tile。

### 验收表

| 检查项 | 期望 | 自查命令 |
| --- | --- | --- |
| 循环层数 | 2 | `grep -c "scf.for" b1.out` → `2` |
| 外层 step | `%c2` | `grep -c "step %c2" b1.out` → `1` |
| 内层 step | `%c8` | `grep -c "step %c8" b1.out` → `1` |
| 切片数量 | 3 | `grep -c "tensor.extract_slice" b1.out` → `3` |
| 只剩一个 matmul | 1 | `grep -c "= linalg.matmul" b1.out` → `1` |
| K 维未切 | 小 matmul 为 `2x8x8` | `grep "tensor<2x8xf32>" b1.out` |

### 参考答案

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %tiled, %loops:2 = transform.structured.tile_using_for %mm tile_sizes [2, 8]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

关键输出（实测）：

```text
%0 = scf.for %arg3 = %c0 to %c4 step %c2 iter_args(%arg4 = %arg2) -> (tensor<4x16xf32>) {
  %1 = scf.for %arg5 = %c0_0 to %c16 step %c8 iter_args(%arg6 = %arg4) -> (tensor<4x16xf32>) {
    %extracted_slice = tensor.extract_slice %arg0[%arg3, 0] [2, 8] [1, 1] : tensor<4x8xf32> to tensor<2x8xf32>
    %extracted_slice_1 = tensor.extract_slice %arg1[0, %arg5] [8, 8] [1, 1] : tensor<8x16xf32> to tensor<8x8xf32>
    %extracted_slice_2 = tensor.extract_slice %arg6[%arg3, %arg5] [2, 8] [1, 1] : tensor<4x16xf32> to tensor<2x8xf32>
    %2 = linalg.matmul ins(%extracted_slice, %extracted_slice_1 : tensor<2x8xf32>, tensor<8x8xf32>) outs(%extracted_slice_2 : tensor<2x8xf32>) -> tensor<2x8xf32>
    %inserted_slice = tensor.insert_slice %2 into %arg6[%arg3, %arg5] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<4x16xf32>
    scf.yield %inserted_slice : tensor<4x16xf32>
  }
  scf.yield %1 : tensor<4x16xf32>
}
```

为什么返回值写 3 个 `!transform.any_op`：`tile_using_for` 的 ODS 是 `$transformed` 加一个 variadic `$loops`，两个 tile size 就产出 2 个 loop handle；结果类型必须显式列全（1 + 2）。

- `源码依据`：`mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.td:2280` — `TileUsingForOp` 定义。

---

## B2 动态 tile size：让 step 是 SSA 值

### 目标

把第二个 tile size 从字面量 `8` 改成 payload 里的 SSA 值，观察生成的 `scf.for` 的 `step` 是 `%c8` 而不是立即数；并理解为什么 payload 里只能有一个 `arith.constant`。

### 输入 IR

```mlir
func.func @matmul_dyn(%A: tensor<4x8xf32>, %B: tensor<8x16xf32>, %C: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %ts = arith.constant 8 : index
  %0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                      outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
```

注意：函数里**只有**这一个 `arith.constant`。tile size 走 payload handle 时，每个动态 size 背后的 producer op 数必须等于 target op 数（B2 只有 1 个 matmul），否则见下面的报错。

### 命令

```bash
"$MLIR/mlir-opt" --transform-interpreter b2.mlir
```

### 期望观察

```text
%1 = scf.for %arg5 = %c0_0 to %c16 step %c8 iter_args(%arg6 = %arg4) -> (tensor<4x16xf32>) {
```

- `step %c8`：tile size 是 payload SSA，不是立即数。
- 循环上界被物化成 `%c16`（`arith.constant 16`），迭代 2 次。
- 切片形状仍是静态 `tensor<2x8xf32>` / `tensor<8x8xf32>`——tile size 是 SSA 不代表形状是动态的。

### 验收表

| 检查项 | 期望 | 自查命令 |
| --- | --- | --- |
| step 是 SSA | `step %c8` | `grep -c "step %c8" b2.out` → `1` |
| 没有退化成 step 1 | 0 处 | `grep -c "step %c1" b2.out` → `0` |
| 输入只有一个常量 | 1 | `grep -c "arith.constant" b2.mlir` → `1` |
| tile 数 | 4 个 `2x8` tile | 外层 2 次（4/2）、内层 2 次（16/8） |

### 参考答案

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %ts = transform.structured.match ops{["arith.constant"]} in %root : (!transform.any_op) -> !transform.any_op
    %tiled, %loops:2 = transform.structured.tile_using_for %mm tile_sizes [2, %ts]
      : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

完整输出的循环头（实测）：

```text
%0 = scf.for %arg3 = %c0 to %c4 step %c2 iter_args(%arg4 = %arg2) -> (tensor<4x16xf32>) {
  %1 = scf.for %arg5 = %c0_0 to %c16 step %c8 iter_args(%arg6 = %arg4) -> (tensor<4x16xf32>) {
```

### 常见坑：多一个常量就报错

把 payload 改成 `fill` + matmul（两个 `arith.constant`：`0.0` 和 `8`），同一个 schedule 立刻失败（实测）：

```text
b2bad.mlir:15:24: error: expected as many dynamic size-producing operations (2) as target ops (1)
    %tiled, %loops:2 = transform.structured.tile_using_for %mm tile_sizes [2, %ts]
                       ^
b2bad.mlir:14:11: note: for this handle
    %ts = transform.structured.match ops{["arith.constant"]} in %root : (!transform.any_op) -> !transform.any_op
```

修法有两种：

1. 用 `transform.param.constant 8 : i64 -> !transform.param<i64>` 代替匹配 payload（常量进入 transform IR，不再依赖 payload 里恰好只有一个常量）。
2. payload 里只保留一个常量，其余常量用 `%C` 参数代替（B2 的做法）。

- `源码依据`：`mlir/test/Dialect/Linalg/transform-op-tile.mlir:260-270` — 上游负控用例（`:263` 是那条 expected-error），断言了同一条诊断。

---

## B3 tile 后融合 relu：让 matmul 的 tile 直接喂给 relu

### 目标

先对 consumer（relu generic）做 `[2, 8]` tiling，再把 producer（matmul）用 `fuse_into_containing_op` 融进内层循环。成功的标志：循环体里 `linalg.generic` 的 `ins` 直接是 `linalg.matmul` 的 SSA 结果，中间没有 `insert_slice`/`extract_slice`。

### 输入 IR

```mlir
func.func @matmul_relu(%A: tensor<4x8xf32>, %B: tensor<8x16xf32>, %C: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %mm = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                      outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
  %init = tensor.empty() : tensor<4x16xf32>
  %relu = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
    ins(%mm : tensor<4x16xf32>) outs(%init : tensor<4x16xf32>) {
  ^bb0(%in: f32, %out: f32):
    %zero = arith.constant 0.0 : f32
    %neg = arith.cmpf olt, %in, %zero : f32
    %sel = arith.select %neg, %zero, %in : f32
    linalg.yield %sel : f32
  } -> tensor<4x16xf32>
  return %relu : tensor<4x16xf32>
}
```

### 命令

```bash
"$MLIR/mlir-opt" --transform-interpreter b3.mlir
"$MLIR/mlir-opt" --transform-interpreter --canonicalize b3.mlir
```

### 期望观察

- 只有 relu 的两层 tile 循环，matmul 被搬进内层循环体。
- `%5 = linalg.generic ... ins(%4 : tensor<2x8xf32>)`，其中 `%4` 就是 `linalg.matmul` 的结果。
- 循环内只有 1 个 `tensor.insert_slice`（写回输出），**没有** matmul 结果先 insert 再 extract 的往返。
- 不带 `--canonicalize` 时，函数顶部残留一个无人使用的原 matmul；`--canonicalize` 后消失。

### 验收表

| 检查项 | 期望 | 自查命令 |
| --- | --- | --- |
| tile 循环层数 | 2 层（relu 的 i/j） | `grep -c "scf.for" b3.out` → `2` |
| 融合方向正确 | matmul 在循环内 | `grep -c "= linalg.matmul" b3.out` → raw `2`，canon `1` |
| 中间无往返 | 只有 1 个 `insert_slice` | `grep -c "tensor.insert_slice" b3.out` → `1` |
| 直接喂值 | `generic` 的 `ins` 是 matmul 结果 | 读循环体：`%5 = linalg.generic ... ins(%4` |

### 参考答案

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %relu = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    %tiled_relu, %loops:2 = transform.structured.tile_using_for %relu tile_sizes [2, 8]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %mm = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %fused, %new_loop = transform.structured.fuse_into_containing_op %mm into %loops#1
      : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

关键输出（实测，未 canonicalize）：

```text
%4 = linalg.matmul ins(%extracted_slice, %extracted_slice_1 : tensor<2x8xf32>, tensor<8x8xf32>) outs(%extracted_slice_2 : tensor<2x8xf32>) -> tensor<2x8xf32>
%extracted_slice_3 = tensor.extract_slice %arg6[%arg3, %arg5] [2, 8] [1, 1] : tensor<4x16xf32> to tensor<2x8xf32>
%5 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<2x8xf32>) outs(%extracted_slice_3 : tensor<2x8xf32>) {
  ^bb0(%in: f32, %out: f32):
    %cst = arith.constant 0.000000e+00 : f32
    %6 = arith.cmpf olt, %in, %cst : f32
    %7 = arith.select %6, %cst, %in : f32
    linalg.yield %7 : f32
} -> tensor<2x8xf32>
%inserted_slice = tensor.insert_slice %5 into %arg6[%arg3, %arg5] [2, 8] [1, 1] : tensor<2x8xf32> into tensor<4x16xf32>
```

为什么方向是“tile relu 再融 matmul”，而不是反过来：`fuse_into_containing_op` 的语义是把 **producer** 搬进容器。relu 是 matmul 的 consumer；只有把 relu 切成 tile，matmul 的对应切片才会“落在容器里”，才有资格被融进去。

- `源码依据`：`mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.td:549` — `FuseIntoContainingOp` 的描述：`Fuses the producer_op into the containing_op`。

---

## B4 非法 fusion 诊断：把 consumer 当 producer 融

### 目标

判断下面这个 schedule 为什么失败，指出 producer/consumer 方向错在哪，并给出两个能跑通的修法。

### 输入 IR

payload 原样复制 B3 的 `matmul + relu`；transform module 用下面这个（错误）版本：先 tile matmul，再试图把 relu 融进 matmul 的循环。

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %mm = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %tiled_mm, %loops:2 = transform.structured.tile_using_for %mm tile_sizes [2, 8]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    %relu = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    %fused, %new_loop = transform.structured.fuse_into_containing_op %relu into %loops#1
      : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

payload 用 B3 的 `matmul + relu`。

### 命令

```bash
"$MLIR/mlir-opt" --transform-interpreter b4.mlir
```

### 期望观察

```text
b4.mlir:25:25: error: could not find next producer to fuse into container
    %fused, %new_loop = transform.structured.fuse_into_containing_op %relu into %loops#1
                        ^
b4.mlir:2:9: note: containing op
  %mm = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
        ^
```

`EXIT=1`（行号随你的文件布局变化，诊断文本不变）。注意 note 指向 `b4.mlir:2` 的 `linalg.matmul`，很容易误判成“容器是 matmul”。实际上 tiling 生成的 `scf.for` 继承了原 matmul 的 `loc`，诊断是按 loc 打印源文件行的；用 `transform.print %loops#1` 可以验证容器确实是内层 `scf.for`。

### 验收表

| 检查项 | 期望 | 说明 |
| --- | --- | --- |
| 失败发生在 fusion | 不是 tiling | tiling 已成功（可用 `transform.print` 验证） |
| 诊断关键词 | `could not find next producer` | silenceable failure 被 interpreter 升级为 error |
| 方向判断 | relu 是 consumer | 它读 matmul 的结果，不产生给 loop 用的值 |
| note 的 loc | 指向 matmul 源行 | 生成循环复用原 op 的 loc，不能当容器证据 |
| 修法 | 反转方向或用 `structured.fuse` | 两者都能跑通 |

### 参考答案

**为什么非法**（按源码，节选）：

```cpp
// LinalgTransformOps.cpp:1307-1322
auto getNextProducer = [&]() -> FailureOr<Operation *> {
  for (const auto &it : enumerate(remainingProducers)) {
    int64_t numUsesInContainingOp =
        llvm::count_if(producerOp->getUsers(), [&](Operation *op) {
          return containingOp->isAncestor(op);
        });
    if (numUsesInContainingOp > 0) { ... return producerOp; }
  }
  return failure();
};
```

融合要求 producer 的某个 user 位于 container 内（`isAncestor`）。本例里：

1. container 是 matmul 的内层 `scf.for`；
2. 循环体内没有任何 op 使用 `relu` 的值（relu 在循环外面，消费的是 matmul 的结果）；
3. `numUsesInContainingOp == 0` → 返回 failure → `LinalgTransformOps.cpp:1331` 发 `could not find next producer to fuse into container`，`:1332` 挂上 `containing op` 的 note。

**修法 A（推荐，即 B3）**：tile consumer，融 producer。

```mlir
%relu = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
%tiled_relu, %loops:2 = transform.structured.tile_using_for %relu tile_sizes [2, 8]
  : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
%mm = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
%fused, %new_loop = transform.structured.fuse_into_containing_op %mm into %loops#1
  : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
```

**修法 B（一步到位）**：`transform.structured.fuse` 自带“tile 该 op + 融合其 producers”。

```mlir
%relu = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
%fused, %loops:2 = transform.structured.fuse %relu tile_sizes [2, 8]
  : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
```

实测结果与修法 A 等价：`EXIT=0`，两层 `scf.for`，循环体内 matmul 直接接 generic；`--canonicalize` 后 `= linalg.matmul` 计数从 2 降到 1（原 op 变成死代码被删）。

- `源码依据`：`mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.td:455` — `FuseOp` 描述：“Tiles the operations ... and fuses their producers greedily”。

---

## 卡点提示

1. **`tile_using_for` 返回值个数写错**：N 个 tile size 要 N 个 loop handle，加上 tiled op 共 N+1 个结果类型；少写会 parse 失败。
2. **match 到多个 op**：`transform.structured.match` 返回的是 handle 集合。动态 size 的“产生 op 数”必须等于 target op 数；本机多匹配一个常量时的原文是 `expected as many dynamic size-producing operations (2) as target ops (1)`。
3. **`fuse_into_containing_op` 的容器多于一个**：会报 `requires exactly one containing_op handle`（`LinalgTransformOps.cpp:1286`）；用 `%loops#1` 这种单值 handle。
4. **忘了 `--canonicalize`**：融合会留下原 producer（死代码），计数看起来“没融合”。看结构（generic 的 `ins` 是不是 matmul 结果）比看计数可靠。
5. **以为 tile 会自动 bufferize**：tile 后仍是 `tensor.extract_slice`/`tensor.insert_slice`；要进 LLVM 还得走 Ch 17 的 bufferize + loops。
6. **被 B4 的 note loc 误导**：诊断里的 `containing op` 行号来自生成 op 继承的 `loc`；判断容器用 `transform.print`，不要看那行源码。

## 加分挑战

1. 把 B1 的 tile 顺序换成 `[8, 2]`（先切 N 再切 M），观察 `iter_args` 和切片形状怎么变。
2. 在 B2 里用 `transform.param.constant 8 : i64 -> !transform.param<i64>` 替代 payload 常量。本机实测两者输出循环头相同（`%c8 = arith.constant 8` + `step %c8`）；再试着让 tile size 来自函数参数（block argument 没有 defining op，`match` 拿不到 handle），说明这条路为什么走不通。
3. 给 B3 加第二个 consumer（例如 `relu` 之后再接一个 `linalg.generic` 做 `x*2`），用两次 `fuse_into_containing_op` 全部融进同一个 loop。
4. 把 B3 的融合结果接到 Ch 17 的 pipeline：`--transform-interpreter --one-shot-bufferize='bufferize-function-boundaries' --convert-linalg-to-loops ...`。本机实测 `tensor.extract_slice` 变成 `memref.subview`，而 C 的 slice 因为写冲突多出一次 `memref.copy` 到 `memref.alloc`；解释这次 copy 在保护什么。

---

tiling 与 fusion 的调度到这里。下一章离开 linalg，进入 `scf` 本身：region、`iter_args` 和 `scf.yield` 的类型契约。

→ [Ch 18 scf.for/if/while：region 与 iter_args](./18-scf-regions-and-iter-args.md)
