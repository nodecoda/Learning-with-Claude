# 练习 D 手写 vector IR 并降级

> **目标**：不经过 linalg/transform，直接手写 `vector.transfer_read/write`、`vector.contract` 与 mask，把 copy、4×4 matmul、边界处理三段 IR 跑过 verifier、降到 LLVM IR，并真的执行出数值。做完你能解释 `transfer` 的 padding/mask 语义、`contract` 的三个 indexing map，以及 vector 在 LLVM 里变成了什么。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 前置

- Ch 22：`transfer_read/write` 的 `permutation_map`、`in_bounds`、padding；Ch 23：`contract` 的 maps/iterator types/`kind`。
- Ch 24：`create_mask`、masked transfer；Ch 25：`--convert-vector-to-scf` / `--convert-vector-to-llvm` 的分工。

本练习不需要 `linalg`、不需要 bufferize：输入直接是 `memref`，所以 vector op 从第一行起就是内存语义。
## 任务地图

```text
D1 copy16   memref<16xf32> --read--> vector<16xf32> --write--> memref
D2 matmul4  memref<4x4xf32>×3 --read--> 3×vector --contract--> vector
            --write--> memref
D3 mask     同 D2，read/write 带 vector<4x4xi1>，只碰 3×3 区
D4 lower    D2 --vector→scf→llvm--> LLVM dialect --translate--> .ll --llc--> .o
```

## 契约表：vector 与 memref 交界谁保证什么

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| `transfer_read` 必须有 padding 标量 | `TransferReadOp` 的 assembly（`VectorOps.td:1334`） | parse 直接报 `expected ','` | 每个 read 后面有 `%pad` |
| vector shape 与 memref rank 的映射由 `permutation_map` 决定 | verifier 检查 map 的 result 数 = vector rank | map 写少一维 → verifier 报错 | map 的 result 数量 |
| mask 类型必须是 `vector<...xi1>` 且 shape = 结果 vector | `TransferReadOp`/`TransferWriteOp` verifier | 类型不匹配报 `expects different type than prior uses` | `create_mask` 与 transfer 的 vector shape 一致 |
| `in_bounds` 全 true 时不得越界 | 调用者；越界是 UB | 生成直接 load，越界读垃圾/崩溃 | 下标 + shape ≤ memref 边界 |
| `contract` 的三个 map 覆盖 LHS/RHS/ACC 的维 | `vector.contract` verifier（`VectorOps.td:48`） | 报 `expected indexing map 0 to have N number of inputs` | iterator_types 长度 = 映射域维数 |
| `kind=add` 表示 ACC += LHS·RHS | `ContractionOp` 语义；ACC 是输入 | 误以为覆盖写 → 结果多加了旧值 | 初始化 `C` 是否为 0 |
| `transfer_write` 只在 mask=true 的 lane 写 | `TransferWriteOp` 语义 | 以为 mask 也会清零 → 边界数据被保留 | 用哨兵值检查未写 lane |

## op 语义族表

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 内存↔vector | `vector.transfer_read` | 按 map 从 memref 收集成 vector；越界/未 mask 的 lane 取 padding | `--convert-vector-to-scf` → 循环 load |
| 内存↔vector | `vector.transfer_write` | 按 map 把 vector 散射回 memref；mask=false 的 lane 不写 | `--convert-vector-to-scf` → 循环 store |
| 形状 | `vector.type_cast` | 把 `memref<vector<4x4xf32>>` 看成 `memref<4xvector<4xf32>>` | transfer 降级时临时栈 |
| 构造 | `vector.create_mask` | 由 N 个 `index` 长度生成前缀 mask | masked transfer、`vector.mask` |
| 计算 | `vector.contract` | 通用收缩：`ACC += Σ LHS·RHS`，由 maps 定义维度角色 | `--convert-vector-to-llvm` |
| 标量出口 | `vector.extractelement` | 取单 lane | contract 降级的收尾 |

## 任务 D1：用 transfer_read/write 做 copy

### 要求

1. 写 `func.func @copy16(%src: memref<16xf32>, %dst: memref<16xf32>)`。
2. 一次 `vector.transfer_read` 读满 16 个元素，再一次 `vector.transfer_write` 写回。
3. 两个 op 都加 `{in_bounds = [true]}`，因为下标 0 起、长度 16 正好等于 memref。
4. 加 `attributes {llvm.emit_c_interface}`，以便后面用 C harness 调用。

### IR 骨架

```mlir
module {
  func.func @copy16(%src: memref<16xf32>, %dst: memref<16xf32>)
      attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    // TODO: padding 标量（read 的第二个操作数）
    %v = vector.transfer_read %src[%c0], %PAD {in_bounds = [true]}
        : memref<16xf32>, vector<16xf32>
    vector.transfer_write %v, %dst[%c0] {in_bounds = [true]}
        : vector<16xf32>, memref<16xf32>
    return
  }
}
```

### 命令与期望

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" d1.mlir
```

实测输出（`transfer_read` 的 padding 被 canonicalize 成 `%cst`）：

```text
module {
  func.func @copy16(%arg0: memref<16xf32>, %arg1: memref<16xf32>) attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = vector.transfer_read %arg0[%c0], %cst {in_bounds = [true]} : memref<16xf32>, vector<16xf32>
    vector.transfer_write %0, %arg1[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32>
    return
  }
}
```

### 验收表

| 检查项 | 通过标准 | 证据 |
|---|---|---|
| parse | `mlir-opt` 无报错，输出含 1 个 read + 1 个 write | 上面 text 块 |
| 单条向量指令 | 1-D 连续 copy 不需要 `scf.for` | 降到 LLVM 后是 `load <16 x float>` / `store <16 x float>` |
| 数值正确 | 16 个元素全部复制 | harness 输出 `bad=0` |
| 越界声明 | 只有你能证明不越界时才写 `in_bounds=[true]` | 下标 0 + 长度 16 = rank 边界 |

### 参考答案

```mlir
module {
  func.func @copy16(%src: memref<16xf32>, %dst: memref<16xf32>)
      attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %src[%c0], %pad {in_bounds = [true]}
        : memref<16xf32>, vector<16xf32>
    vector.transfer_write %v, %dst[%c0] {in_bounds = [true]}
        : vector<16xf32>, memref<16xf32>
    return
  }
}
```

降到 LLVM 并执行（完整 pipeline 在 D4 复用）：

```bash
"$MLIR/mlir-opt" --convert-vector-to-scf --convert-scf-to-cf \
  --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm --convert-ub-to-llvm \
  --reconcile-unrealized-casts d1.mlir > d1.ll.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir d1.ll.mlir > d1.ll
"$MLIR/llc" -filetype=obj d1.ll -o d1.o
clang -O1 harness1.c d1.o -o d1 && ./d1
```

`harness1.c` 用 memref descriptor 调 `_mlir_ciface_copy16`：

```c
#include <stdio.h>
typedef struct { float *allocated, *aligned; long long offset, sizes[1], strides[1]; } MemRef1D;
extern void _mlir_ciface_copy16(MemRef1D *, MemRef1D *);
int main(void) {
  float src[16], dst[16];
  for (int i = 0; i < 16; i++) { src[i] = (float)(i * 3); dst[i] = -1.0f; }
  MemRef1D s = {src, src, 0, {16}, {1}}, d = {dst, dst, 0, {16}, {1}};
  _mlir_ciface_copy16(&s, &d);
  int bad = 0;
  for (int i = 0; i < 16; i++) if (dst[i] != src[i]) bad++;
  printf("dst[0]=%.1f dst[15]=%.1f bad=%d\n", dst[0], dst[15], bad);
  return bad != 0;
}
```

实测输出：

```text
dst[0]=0.0 dst[15]=45.0 bad=0
```

## 任务 D2：手写 contract 做 4×4 matmul

### 要求

1. `func.func @matmul4(%A, %B, %C: memref<4x4xf32>)`，计算 `C += A·B`。
2. 三个 `vector.transfer_read` 都读整块 `vector<4x4xf32>`，`in_bounds = [true, true]`。
3. `vector.contract` 的三个 map 依次是 `(d0,d2)`、`(d2,d1)`、`(d0,d1)`，iterator types 是 `["parallel","parallel","reduction"]`。
4. `kind = #vector.kind<add>`；第三个操作数是累加器。

### IR 骨架

```mlir
%r = vector.contract {
    indexing_maps = [affine_map<(d0, d1, d2) -> (/* LHS */)>,
                     affine_map<(d0, d1, d2) -> (/* RHS */)>,
                     affine_map<(d0, d1, d2) -> (/* ACC */)>],
    iterator_types = ["parallel", "parallel", "reduction"],
    kind = #vector.kind<add>} %a, %b, %c
  : vector<4x4xf32>, vector<4x4xf32> into vector<4x4xf32>
```
判断方法：`d0` 是输出行，`d1` 是输出列，`d2` 是 reduction 维。`C[i][j] += Σ_k A[i][k] * B[k][j]`，所以 LHS 取 `(d0,d2)`，RHS 取 `(d2,d1)`，ACC 取 `(d0,d1)`。

### 命令与期望

```bash
"$MLIR/mlir-opt" d2.mlir
```

实测输出（节选：map 被打印成 `#map` 别名）：

```text
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  func.func @matmul4(%arg0: memref<4x4xf32>, %arg1: memref<4x4xf32>, %arg2: memref<4x4xf32>) {
    ...
    %3 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %0, %1, %2 : vector<4x4xf32>, vector<4x4xf32> into vector<4x4xf32>
    vector.transfer_write %3, %arg2[%c0, %c0] {in_bounds = [true, true]} : vector<4x4xf32>, memref<4x4xf32>
    return
  }
}
```

### 验收表

| 检查项 | 通过标准 | 证据 |
|---|---|---|
| map 域 | 三个 map 的输入都是 `(d0,d1,d2)` | `mlir-opt` 输出 |
| iterator types | 2 个 parallel + 1 个 reduction | `["parallel","parallel","reduction"]` |
| 维度角色 | LHS 用 `d2`、RHS 用 `d2` 且转置 | map0 `(d0,d2)`，map1 `(d2,d1)` |
| 数值 | 与三重循环参考实现逐元素相等 | harness `mismatches=0` |
| 累加语义 | `C` 的初值参与加法 | 把 `C` 初始化为 0 才是纯 matmul |

### 参考答案

```mlir
module {
  func.func @matmul4(%A: memref<4x4xf32>, %B: memref<4x4xf32>, %C: memref<4x4xf32>)
      attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %f0 = arith.constant 0.0 : f32
    %a = vector.transfer_read %A[%c0, %c0], %f0 {in_bounds = [true, true]}
        : memref<4x4xf32>, vector<4x4xf32>
    %b = vector.transfer_read %B[%c0, %c0], %f0 {in_bounds = [true, true]}
        : memref<4x4xf32>, vector<4x4xf32>
    %c = vector.transfer_read %C[%c0, %c0], %f0 {in_bounds = [true, true]}
        : memref<4x4xf32>, vector<4x4xf32>
    %r = vector.contract {
        indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                         affine_map<(d0, d1, d2) -> (d2, d1)>,
                         affine_map<(d0, d1, d2) -> (d0, d1)>],
        iterator_types = ["parallel", "parallel", "reduction"],
        kind = #vector.kind<add>} %a, %b, %c
      : vector<4x4xf32>, vector<4x4xf32> into vector<4x4xf32>
    vector.transfer_write %r, %C[%c0, %c0] {in_bounds = [true, true]}
        : vector<4x4xf32>, memref<4x4xf32>
    return
  }
}
```

`harness2.c` 用 2-D descriptor（字段顺序：allocated、aligned、offset、sizes[2]、strides[2]），并与三重循环参考实现逐元素比较：

```c
#include <stdio.h>
#include <string.h>
typedef struct {
  float *allocated; float *aligned; long long offset;
  long long sizes[2]; long long strides[2];
} MemRef2D;
extern void _mlir_ciface_matmul4(MemRef2D *, MemRef2D *, MemRef2D *);
int main(void) {
  float A[16], B[16], C[16], ref[16];
  for (int i = 0; i < 16; i++) {
    A[i] = (float)(i % 4 + i / 4); B[i] = (float)(i + 1); C[i] = 0.0f;
  }
  memset(ref, 0, sizeof ref);
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
      for (int k = 0; k < 4; k++)
        ref[i * 4 + j] += A[i * 4 + k] * B[k * 4 + j];
  MemRef2D a = {A, A, 0, {4, 4}, {4, 1}};
  MemRef2D b = {B, B, 0, {4, 4}, {4, 1}};
  MemRef2D c = {C, C, 0, {4, 4}, {4, 1}};
  _mlir_ciface_matmul4(&a, &b, &c);
  int bad = 0;
  for (int i = 0; i < 16; i++) {
    if (ref[i] != C[i]) bad++;
    printf("%6.1f%c", C[i], (i % 4 == 3) ? '\n' : ' ');
  }
  printf("mismatches=%d\n", bad);
  return bad != 0;
}
```

先按 D1 的同一条 pipeline 生成 `d2.o`，再 `clang -O1 harness2.c d2.o -o d2run && ./d2run`。实测输出：

```text
  62.0   68.0   74.0   80.0
  90.0  100.0  110.0  120.0
 118.0  132.0  146.0  160.0
 146.0  164.0  182.0  200.0
mismatches=0
```

## 任务 D3：加 mask 处理边界

### 要求

1. 复制 D2，只处理左上 3×3：`%mask = vector.create_mask %c3, %c3 : vector<4x4xi1>`。
2. 两个 `transfer_read` 带 mask，不写 `in_bounds`；越界/mask=false 的 lane 取 padding 0。
3. `transfer_write` 带同一个 mask：只写回 3×3，右边界与下边界保持 `C` 的原值。
4. 检查未写 lane 保留旧值（可把 `C` 初始化成非零哨兵，或与写前快照比较）。

### IR 骨架

```mlir
%c3 = arith.constant 3 : index
%mask = vector.create_mask %c3, %c3 : vector<4x4xi1>
%a = vector.transfer_read %A[%c0, %c0], %f0, %mask
    : memref<4x4xf32>, vector<4x4xf32>
// TODO: 同样处理 %B；contract 不变；write 带 %mask
```

注意：mask 只限制**内存访问**；`vector.contract` 仍然按 4×4 计算。mask=false 的 lane 因为读到 0，参与乘法不影响有效区结果，但计算本身没有省。

### 命令与期望

```bash
"$MLIR/mlir-opt" d3.mlir
```

实测输出中的关键行：

```text
%0 = vector.create_mask %c3, %c3 : vector<4x4xi1>
%1 = vector.transfer_read %arg0[%c0, %c0], %cst, %0 : memref<4x4xf32>, vector<4x4xf32>
%2 = vector.transfer_read %arg1[%c0, %c0], %cst, %0 : memref<4x4xf32>, vector<4x4xf32>
vector.transfer_write %4, %arg2[%c0, %c0], %0 : vector<4x4xf32>, memref<4x4xf32>
```

执行（`A` 左上 3×3 为 `[[1,2],[3,4],[5,6]]`，`B` 左上 3×3 为单位阵，`C` 全 0）实测输出：

```text
   1.0    2.0    0.0    0.0
   3.0    4.0    0.0    0.0
   5.0    6.0    0.0    0.0
   0.0    0.0    0.0    0.0
```

第 4 行/列没有被写，保留初始 0；有效 3×3 是 `A·B`。

### 验收表

| 检查项 | 通过标准 | 证据 |
|---|---|---|
| mask 类型 | `vector<4x4xi1>`，与 transfer 的 vector shape 一致 | `create_mask` 行 |
| read 边界 | mask=false 的 lane 取 padding，不触发越界访问 | 3×3 之外读到 0 |
| write 边界 | 未 mask 的 lane 保留旧值 | 第 4 行/列仍为 0 |
| 计算范围 | 理解 contract 不因 mask 缩窄 | 4×4 的 fmul 仍在 |
| 数值 | 有效区等于 3×3 matmul | 上面矩阵 |

### 参考答案

```mlir
module {
  func.func @matmul4_masked(%A: memref<4x4xf32>, %B: memref<4x4xf32>, %C: memref<4x4xf32>)
      attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %f0 = arith.constant 0.0 : f32
    %mask = vector.create_mask %c3, %c3 : vector<4x4xi1>
    %a = vector.transfer_read %A[%c0, %c0], %f0, %mask
        : memref<4x4xf32>, vector<4x4xf32>
    %b = vector.transfer_read %B[%c0, %c0], %f0, %mask
        : memref<4x4xf32>, vector<4x4xf32>
    %c = vector.transfer_read %C[%c0, %c0], %f0
        : memref<4x4xf32>, vector<4x4xf32>
    %r = vector.contract {
        indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>,
                         affine_map<(d0, d1, d2) -> (d2, d1)>,
                         affine_map<(d0, d1, d2) -> (d0, d1)>],
        iterator_types = ["parallel", "parallel", "reduction"],
        kind = #vector.kind<add>} %a, %b, %c
      : vector<4x4xf32>, vector<4x4xf32> into vector<4x4xf32>
    vector.transfer_write %r, %C[%c0, %c0], %mask
        : vector<4x4xf32>, memref<4x4xf32>
    return
  }
}
```

执行时把 `harness2.c` 的 extern 换成 `_mlir_ciface_matmul4_masked`，`A`/`B` 按上面的 3×3 输入初始化，`C` 清零。如果连计算也要跳过边界 lane，用 `vector.mask` 包住 contract（Ch 24）；本练习只要求内存边界正确。

## 任务 D4：降到 LLVM 并解释输出

### 要求

1. 输入 IR 是 D2 的参考答案（`@matmul4`，含 `llvm.emit_c_interface`）；跑完整 pipeline，再 translate 得 `.ll`、llc 得 `.o`。
2. 解释三件事：memref 参数为什么变成 21 个标量、`transfer` 变成了什么、`contract` 变成了什么。
3. 记录一个真实的降级坑：`ub.poison` 导致 translate 失败。

IR 骨架：直接复用 D2 的参考答案，函数上已有 `attributes {llvm.emit_c_interface}`。
### 命令

```bash
"$MLIR/mlir-opt" --convert-vector-to-scf --convert-scf-to-cf \
  --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm --convert-ub-to-llvm \
  --reconcile-unrealized-casts d2.mlir > d2.ll.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir d2.ll.mlir > d2.ll
"$MLIR/llc" -filetype=obj d2.ll -o d2.o
```

实测 `d2.o` 大小：

```text
2368 d2.o
```

### 期望观察

1. **参数展开**：`memref` 的 5 字段 descriptor 在 LLVM 签名里摊成 7 个标量（2 个 `ptr` + 5 个 `i64`：offset、2 个 size、2 个 stride）；三个 memref 就是 21 个参数。

```text
define void @matmul4(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr %7, ...)
```

2. **transfer_read 变成循环 + 向量 load**：`--convert-vector-to-scf` 先把 2-D transfer 拆成 `vector.type_cast` + `scf.for`，每行读一个 `vector<4xf32>`；translate 后是 `<4 x float>` 的 load/store。

```text
%43 = alloca [4 x <4 x float>], i64 1, align 16
...
%67 = phi i64 [ %77, %69 ], [ 0, %21 ]
%74 = load <4 x float>, ptr %73, align 4
store <4 x float> %74, ptr %76, align 16
```

3. **contract 变成转置 + 点积**：本版本的 `--convert-vector-to-llvm` 不做 `llvm.matrix.multiply`，而是把 RHS 转置，然后对每个输出元素做一次 `fmul` + `llvm.vector.reduce.fadd`。实测计数：

```text
fmul <4 x float>                 16
llvm.vector.reduce.fadd          17   # 16 次调用 + 1 行 declare
```

```text
%255 = fmul <4 x float> %249, %210
%256 = call float @llvm.vector.reduce.fadd.v4f32(float 0.000000e+00, <4 x float> %255)
```

4. **写回也是循环**：最后一段 `scf.for` 把 `vector<4xf32>` 逐行 `store <4 x float>` 写回 `%C`。

### 真降级坑

`--convert-vector-to-llvm` 会产出 `ub.poison`；如果没有 `--convert-ub-to-llvm`，`mlir-translate` 直接拒绝（实测，行号随 IR 变化）：

```text
d2.ll.mlir:28:11: error: Dialect `ub' not found for custom op 'ub.poison'
    %25 = ub.poison : vector<4x4xf32>
          ^
```

修法：pipeline 里加 `--convert-ub-to-llvm`，并保持 `--reconcile-unrealized-casts` 在最后。

### 验收表

| 检查项 | 通过标准 | 证据 |
|---|---|---|
| pipeline | 9 个 pass 全过，输出只有 LLVM op | `grep -c "llvm.func"` = 2（函数 + ciface wrapper） |
| 参数 ABI | 每个 memref 摊成 7 个标量 | 21 参数签名 |
| transfer 降级 | 出现 `<4 x float>` 的 load/store | 上面片段 |
| contract 降级 | 16 次 `fmul` + 16 次 reduce | 计数 |
| translate | `.ll` 可生成，无 `ub.poison` | `mlir-translate` rc=0 |
| llc | `.o` 可生成 | `2368 d2.o` |

### 参考答案（解释要点）

- `memref` 是 MLIR 语义类型，不是 LLVM 类型；`finalize-memref-to-llvm` 把它降成 5 字段 descriptor：`(allocated, aligned, offset, sizes, strides)`。摊平到函数签名是 7 个标量，不是 1 个。
- `vector.transfer_read` 的语义是“按 map 收集 + 边界处理”。1-D 连续（D1）直接变一条向量 load；2-D（D2）先落成逐行循环，再在行内用向量 load。
- `vector.contract` 是通用收缩，不是 matmul 指令。降低时选择“转置 RHS + 点积”策略，所以你会看到大量 `extractelement/insertelement` 的转置代码，以及 `llvm.vector.reduce.fadd`。
- `ub.poison` 是 vector 降级路径的中间产物；它属于 `ub` 方言，`mlir-translate` 不注册该方言，必须在 MLIR 侧先转成 LLVM。

## 卡点提示

1. **transfer_read 少 padding**：报 `expected ','`，因为第二个操作数是必填的 padding 标量。
2. **mask shape 写成 `vector<4x8xi1>`**：报 `use of value '%mask' expects different type than prior uses`，mask 必须与结果 vector 同 shape。
3. **`iterator_types` 少一维**：报 `expected indexing map 0 to have 2 number of inputs`；map 的域维数由 iterator_types 数量决定。
4. **把 LHS 和 RHS 的 map 写成一样**：报 `expected all dimensions to be either a LHS or a RHS dimension`；reduction 维必须在两边都出现。
5. **以为 `C` 会被覆盖**：`kind=add` 是累加，`C` 的初值会加进去；要纯 matmul 先把 `C` 清零。
6. **只跑 `--convert-vector-to-llvm`**：2-D transfer 需要先 `--convert-vector-to-scf` 落成循环，否则会有残留的 vector op。
7. **漏 `--convert-ub-to-llvm`**：translate 报 `Dialect 'ub' not found`。
8. **C harness 的 descriptor 字段顺序写错**：会出现段错误或读到错误地址；顺序是 allocated、aligned、offset、sizes、strides。

## 加分挑战

1. 把 D2 的 `4x4` 换成 `8x8`，只改类型和常量，观察 `fmul`/reduce 数量变成 64。
2. 把 D3 的 mask 改成动态 `%n`，用命令行参数驱动 C harness，验证 1×1 到 4×4 的所有边界。
3. 在 D2 的 contract 前加 `vector.transpose`，把 `B` 预转置，比较降级后的指令数（可能减少 shuffle）。
4. 把 D1 的 `in_bounds` 去掉，改用 mask 全 true，比较降级产物是否相同。

---

练习 D 把 vector 的“读、算、写”三段拆开跑通了。下一章进入出口层：LLVM dialect 的类型系统和 opaque pointer。

→ [Ch 27 llvm 类型系统与 opaque pointer](./27-llvm-types-and-opaque-pointers.md)
