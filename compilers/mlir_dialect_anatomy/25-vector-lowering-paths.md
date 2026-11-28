# Ch 25 vector 的三条出口：SCF、LLVM、GPU

> **目标**：给定同一段 vector IR，你能在 SCF / LLVM / GPU 三条出口中选对一条，并说出这条出口会消费哪些 op、留下哪些 op。学完本章，你能独立跑通 `--convert-vector-to-scf`、`--convert-vector-to-llvm`、`--convert-vector-to-gpu`，能解释 `shape_cast`/`bitcast`/`transpose` 的最小合法 IR 与降级产物，并把 `--lower-vector-mask`、`--lower-vector-multi-reduction` 放在正确位置。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

vector 方言不是终点，它只是一个“待分配”的中间层。`vector.transfer_read` 本身不知道自己要变成循环还是 SIMD load；`vector.contract` 也不知道自己该进 `llvm.vector.reduce` 还是 `gpu.subgroup_mma`。选择由出口 pass 决定。

三个出口解决三类不同问题：

- `--convert-vector-to-scf`：把高维 transfer 拆成循环，让每个循环体只处理一维 vector。
- `--convert-vector-to-llvm`：把已经“足够小”的 vector 运算变成 LLVM 方言的 vector 指令、shuffle 和 intrinsic。
- `--convert-vector-to-gpu`：把 2-D contraction 识别成 GPU 的 MMA 原语，只生成 GPU IR，不负责执行。

最容易犯的错不是选错出口，而是**顺序错**：transfer 还是 2-D 就直接走 LLVM，pass 会静默保留它；`vector.mask` 没先降，SCF 就拆不动 transfer；`vector.multi_reduction` 没先降，LLVM 出口也不认。`mlir-opt` 往往仍然返回 0，直到 `mlir-translate` 才报 `Dialect vector not found`。

## 先建立直觉：vector 是岔路口

```text
                        vector payload
                              |
        +---------------------+---------------------+
        |                     |                     |
  transfer rank > 1     contract / shape     2-D add-contract
        |               bitcast / transpose          |
        v                     v                     v
 convert-vector-to-scf  convert-vector-to-llvm  convert-vector-to-gpu
        |                     |                     |
 scf.for + 1-D xfer     llvm.* / shuffle      gpu.subgroup_mma_*
        |                     |                     |
        +----------+----------+---------------------+
                   |
          scf-to-cf / memref / func / arith
                   |
                   v
              LLVM dialect
```

把三条出口想成三种“翻译官”，各认一份清单；清单外的 op 不报错，只会原样留下。

- SCF 只处理循环结构：2-D transfer 进来，按行拆成 `scf.for`。
- LLVM 只处理指令形状：1-D transfer、contract、shape 变换。
- GPU 只处理硬件原语：2-D、无 mask、`add` kind、标准 matmul maps。

## 出口一：`--convert-vector-to-scf` 把 2-D transfer 拆成循环

最小输入是一段 4×8 的 memref copy：

```mlir
func.func @copy(%src: memref<4x8xf32>, %dst: memref<4x8xf32>) {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %src[%c0, %c0], %pad
      {in_bounds = [true, true]} : memref<4x8xf32>, vector<4x8xf32>
  vector.transfer_write %v, %dst[%c0, %c0]
      {in_bounds = [true, true]} : vector<4x8xf32>, memref<4x8xf32>
  return
}
```

`实测`：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --convert-vector-to-scf /tmp/mlir-anatomy/ch25/copy.mlir
```

关键输出：

```text
%alloca = memref.alloca() : memref<vector<4x8xf32>>
%alloca_0 = memref.alloca() : memref<vector<4x8xf32>>
%0 = vector.type_cast %alloca : memref<vector<4x8xf32>> to memref<4xvector<8xf32>>
scf.for %arg2 = %c0 to %c4 step %c1 {
  %3 = vector.transfer_read %arg0[%arg2, %c0], %cst {in_bounds = [true]} : memref<4x8xf32>, vector<8xf32>
  memref.store %3, %0[%arg2] : memref<4xvector<8xf32>>
}
```

写侧对称：同样一个 `scf.for`，循环体是 `memref.load` + 1-D `vector.transfer_write`。

这段输出要按三层读：

1. **临时 buffer**：两个 `memref.alloca() : memref<vector<4x8xf32>>` 分别承接读和写。vector 是值，拆行时需要一块“按 vector 存”的内存。
2. **视图转换**：`vector.type_cast` 不是数据搬运，它把“单个 `vector<4x8>` 元素”的 memref 看成“4 个 `vector<8>` 元素”的 memref。
3. **循环**：`scf.for %arg2 = 0 to 4` 每次搬运一行，transfer 的 rank 从 2 降到 1，`in_bounds` 也从 `[true, true]` 变成 `[true]`。

`源码依据`：`Conversion/Passes.td:1646-1660` 定义了这个 pass；`target-rank` 默认是 1，意思是“降到 1 维就停”。`full-unroll` 可以把循环展开，但默认不开。

`实测` 计数：输出里 2 个 `scf.for`、2 个 `vector.type_cast`、2 个 `memref.alloca`。transfer 仍有，但已经是 1-D。

## 出口二：`--convert-vector-to-llvm` 只吃它认识的形状

先做一个反例：同一段 2-D copy，只跑 LLVM 出口。

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm /tmp/mlir-anatomy/ch25/copy.mlir
```

`实测` 输出仍然是：

```text
%0 = vector.transfer_read %arg0[%c0, %c0], %cst {in_bounds = [true, true]} : memref<4x8xf32>, vector<4x8xf32>
vector.transfer_write %0, %arg1[%c0, %c0] {in_bounds = [true, true]} : vector<4x8xf32>, memref<4x8xf32>
```

两条 transfer 一条没少，退出码仍是 0。原因写在 pass 里：`ConvertVectorToLLVMPass.cpp:86-87` 只注册 `maxTransferRank = 1` 的 transfer lowering，并注释“rank > 1 的 transfer 应先用 VectorToSCF”。

正确的组合是：

```bash
"$MLIR/mlir-opt" --convert-vector-to-scf --convert-scf-to-cf \
  --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch25/copy.mlir > /tmp/mlir-anatomy/ch25/copy.ll.mlir
grep -c 'vector\.' /tmp/mlir-anatomy/ch25/copy.ll.mlir   # 实测 0
```

这就是第一条硬规则：**2-D transfer 先过 SCF，再进 LLVM。**

### `shape_cast`：改 shape，不改元素

最小合法 IR：

```mlir
func.func @shape_ops(%a: vector<4x8xf32>, %b: vector<4xf32>,
                     %dst: memref<32xf32>, %idst: memref<4xi32>) {
  %c0 = arith.constant 0 : index
  %flat = vector.shape_cast %a : vector<4x8xf32> to vector<32xf32>
  vector.transfer_write %flat, %dst[%c0] {in_bounds = [true]}
      : vector<32xf32>, memref<32xf32>
  %bits = vector.bitcast %b : vector<4xf32> to vector<4xi32>
  vector.transfer_write %bits, %idst[%c0] {in_bounds = [true]}
      : vector<4xi32>, memref<4xi32>
  return
}
```

`source` 与 `result` 必须元素数相同、元素类型相同、scalable 维数相同（`VectorOps.td:2586-2589`）。它被设计成“不搬数据”，通常应在 lowering 前折叠掉；但如果它跨在函数边界上，就没有那么免费。

`实测`：

```bash
"$MLIR/mlir-opt" --convert-vector-to-scf --convert-scf-to-cf \
  --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-ub-to-llvm --convert-func-to-llvm \
  --convert-cf-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/ch25/shapes.mlir > /tmp/mlir-anatomy/ch25/shapes.ll.mlir
```

关键输出：

```text
%2 = builtin.unrealized_conversion_cast %arg0 : vector<4x8xf32> to !llvm.array<4 x vector<8xf32>>
%5 = llvm.extractvalue %2[0] : !llvm.array<4 x vector<8xf32>>
%5 = llvm.extractvalue %2[0] : !llvm.array<4 x vector<8xf32>>
%6 = llvm.shufflevector %5, %5 [0, 1, 2, 3, 4, 5, 6, 7, 0, 0, ...] : vector<8xf32>
%19 = llvm.bitcast %arg1 : vector<4xf32> to vector<4xi32>
llvm.store %16, %18 <alignment = 4> : vector<32xf32>, !llvm.ptr
```

`实测` 统计：8 条 `llvm.shufflevector`、1 条 `llvm.bitcast`。为什么一个“无数据移动”的 `shape_cast` 会变成 8 条 shuffle？因为函数参数 `vector<4x8xf32>` 在 LLVM 边界上是 `!llvm.array<4 x vector<8xf32>>`，要摊平成 `vector<32xf32>` 就得重排。把 `shape_cast` 留在函数边界，等于把本可折叠的视图变成真实指令。

### `bitcast`：同 rank，按位重解释

`vector.bitcast` 要求 rank 相同，只改 minor 1-D 维的元素类型，位宽必须一致（`VectorOps.td:2626-2637`）。`vector<4xf32> -> vector<4xi32>` 是最小例子，直接落成 `llvm.bitcast`。`vector<4xf32> -> vector<2xf64>` 也合法；`vector<4xf32> -> vector<8xi16>` 会把 minor 维从 4 改成 8。

### `transpose`：默认逐元素，另有两条快路

最小输入：

```mlir
%v = vector.transfer_read %src[%c0, %c0], %pad
    {in_bounds = [true, true]} : memref<4x8xf32>, vector<4x8xf32>
%t = vector.transpose %v, [1, 0] : vector<4x8xf32> to vector<8x4xf32>
vector.transfer_write %t, %dst[%c0, %c0] {in_bounds = [true, true]}
    : vector<8x4xf32>, memref<8x4xf32>
```

`--convert-vector-to-llvm` 的默认 `vector-transpose-lowering` 是 `eltwise`（`Conversion/Passes.td:1797`）。`实测` 对 4×8 转置生成 **32 条 `extractelement` + 32 条 `insertelement`**：

```text
%209 = llvm.extractelement %207[%208 : i64] : vector<8xf32>
%212 = llvm.insertelement %209, %210[%211 : i64] : vector<4xf32>
```

同一个 IR 换选项，产物完全不同：

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm='vector-transpose-lowering=shuffle1d' \
  /tmp/mlir-anatomy/ch25/transpose.mlir | grep -c 'llvm.shufflevector'   # 实测 17
"$MLIR/mlir-opt" --convert-vector-to-llvm='vector-transpose-lowering=llvmintr' \
  /tmp/mlir-anatomy/ch25/transpose.mlir | grep 'matrix.transpose'
```

```text
%17 = llvm.intr.matrix.transpose %16, rows = 8, columns = 4 : vector<32xf32> into vector<32xf32>
```

`llvmintr` 只对 2-D、`[1, 0]` 转置生效，且不能是 scalable vector（`ConvertVectorToLLVM.cpp:2286-2305`）。它先把 2-D 摊平成 1-D，调 matrix transpose，再 `shape_cast` 回去。三条路径怎么选：

| 输入 | 默认 `eltwise` | `shuffle1d` | `llvmintr` |
|---|---|---|---|
| `vector<4x8xf32>` 转置 | 32 extract + 32 insert | 17 条 shufflevector | 1 条 matrix.transpose |
| 适用面 | 所有 rank / permutation | 2-D、非 scalable | 2-D、`[1,0]`、非 scalable |
| 风险 | 指令数爆炸 | 目标 shuffle 成本 | 后端未必有 matrix 指令 |

## 三条出口共用的语义族

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 搬运 | `vector.transfer_read/write` | 内存/张量切片 ↔ vector，带 map 与边界承诺 | SCF（rank > 1）、LLVM（rank = 1） |
| 形状视图 | `vector.shape_cast` | 元素数不变，只改 shape | LLVM（边界处会生成 shuffle） |
| 位视图 | `vector.bitcast` | rank 不变，按位改元素类型 | LLVM `llvm.bitcast` |
| 重排 | `vector.transpose` | 按 permutation 重排 lane | LLVM（三种 lowering 选项） |
| 收缩 | `vector.contract` | maps + iterator_types + kind 表达 GEMM | LLVM（dot/outerproduct/…）、GPU（MMA） |
| 归约 | `vector.multi_reduction` | 一次缩掉若干维 | `--lower-vector-multi-reduction` |
| 谓词 | `vector.mask` / `vector.create_mask` | 用 region 给单 op 加 mask | `--lower-vector-mask` |
| GPU 原语 | `gpu.subgroup_mma_*` | 硬件 MMA 的 load/compute/store | NVVM/ROCDL/SPIRV 后端 |

## 出口三：`--convert-vector-to-gpu` 只到 IR

GPU 出口的输入必须是 2-D、无 mask、无越界维的 transfer，加上 `add` kind 且 maps 精确等于 matmul 的 contraction。`源码依据`：`VectorToGPU.cpp:143-150`（read 拒绝 mask/OOB/rank != 2）、`166-172`（write 同样）、`42-65`（只接受 add kind 和 `(m,k),(k,n),(m,n)`）。

最小输入（16×16 f16）：

```mlir
#lhs = affine_map<(d0, d1, d2) -> (d0, d2)>
#rhs = affine_map<(d0, d1, d2) -> (d2, d1)>
#out = affine_map<(d0, d1, d2) -> (d0, d1)>
%va = vector.transfer_read %a[%c0, %c0], %pad {in_bounds = [true, true]} : memref<16x16xf16>, vector<16x16xf16>
%vb = vector.transfer_read %b[%c0, %c0], %pad {in_bounds = [true, true]} : memref<16x16xf16>, vector<16x16xf16>
%vc = vector.transfer_read %c[%c0, %c0], %pad {in_bounds = [true, true]} : memref<16x16xf16>, vector<16x16xf16>
%d = vector.contract {indexing_maps = [#lhs, #rhs, #out],
      iterator_types = ["parallel", "parallel", "reduction"],
      kind = #vector.kind<add>} %va, %vb, %vc
    : vector<16x16xf16>, vector<16x16xf16> into vector<16x16xf16>
vector.transfer_write %d, %c[%c0, %c0] {in_bounds = [true, true]} : vector<16x16xf16>, memref<16x16xf16>
```

`实测`：

```bash
"$MLIR/mlir-opt" --convert-vector-to-gpu --canonicalize \
  /tmp/mlir-anatomy/ch25/gpu_matmul.mlir
```

```text
%0 = gpu.subgroup_mma_load_matrix %arg0[%c0, %c0] leadDimension 16 : memref<16x16xf16> -> !gpu.mma_matrix<16x16xf16, "AOp">
%1 = gpu.subgroup_mma_load_matrix %arg1[%c0, %c0] leadDimension 16 : memref<16x16xf16> -> !gpu.mma_matrix<16x16xf16, "BOp">
%2 = gpu.subgroup_mma_load_matrix %arg2[%c0, %c0] leadDimension 16 : memref<16x16xf16> -> !gpu.mma_matrix<16x16xf16, "COp">
%3 = gpu.subgroup_mma_compute %0, %1, %2 : !gpu.mma_matrix<16x16xf16, "AOp">, !gpu.mma_matrix<16x16xf16, "BOp"> -> !gpu.mma_matrix<16x16xf16, "COp">
gpu.subgroup_mma_store_matrix %3, %arg2[%c0, %c0] leadDimension 16 : !gpu.mma_matrix<16x16xf16, "COp">, memref<16x16xf16>
```

三个细节：

- `--canonicalize` 不能省。不加时 pass 会**新增** MMA op，但旧的 `vector.transfer_*` 和 `vector.contract` 还活着；实测输出里同时存在两套。canonicalize 把无用的旧链删掉，才剩 5 条 `gpu.subgroup_mma_*`。
- pass 不要求 f16。把输入全部换成 f32，`实测` 同样生成 5 条 `gpu.subgroup_mma_*`；能不能落到真正的硬件 MMA，取决于 target 与后端。
- rank 必须是 2。3-D transfer `实测` 得到 0 条 `gpu.subgroup_mma_*`，两条 transfer 原样保留，退出码仍是 0。

`guided`：本 MLIR 构建未注册 NVPTX target，GPU 在 in-tree 路径只验证到 IR。完整执行需要继续：

```bash
"$MLIR/mlir-opt" --gpu-kernel-outlining --convert-gpu-to-nvvm \
  --convert-nvvm-to-llvm --reconcile-unrealized-casts /tmp/mlir-anatomy/ch25/gpu_matmul.mlir > /tmp/mlir-anatomy/ch25/gpu.ll.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir /tmp/mlir-anatomy/ch25/gpu.ll.mlir > /tmp/mlir-anatomy/ch25/gpu.ll
"$MLIR/llc" -march=nvptx64 -mcpu=sm_80 /tmp/mlir-anatomy/ch25/gpu.ll -o /tmp/mlir-anatomy/ch25/gpu.ptx
```

预期：outlining 后出现 `gpu.module` + `gpu.launch_func`，NVVM 分支把 MMA 链降成 NVVM 指令，最终由 `llc` 产出 PTX。`gpu.subgroup_mma_*` 到 PTX 的具体映射、以及真实 GPU 上的数值，本机未测。

## 契约表：哪一步会静默留 op

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| rank > 1 的 transfer 先过 SCF | `ConvertVectorToLLVMPass.cpp:86-87` 只注册 rank ≤ 1 | pass 退出 0，transfer 原样留下 | `grep -c 'vector.transfer'` |
| `shape_cast` 元素数/元素类型/scalable 维不变 | `ShapeCastOp` verifier（`VectorOps.td:2623`） | parse 报错 | 数总元素数 |
| `bitcast` rank 相同、位宽相同 | `BitCastOp` verifier（`VectorOps.td:2664`） | parse 报错 | 算 minor 维位宽 |
| `transpose` 的 permutation 是 `[0..n-1]` 的排列 | `TransposeOp` verifier（`VectorOps.td:2971`） | parse 报错 | 检查数组长度与重复项 |
| GPU 只吃 2-D、无 mask、无 OOB transfer | `VectorToGPU.cpp:143-172` | 不转换，原 op 留下 | 看 rank 与 `in_bounds` |
| GPU 只吃 `add` kind 和精确 matmul maps | `VectorToGPU.cpp:42-65` | 不转换 | 对照 `(m,k),(k,n),(m,n)` |
| `vector.mask` 必须在 transfer SCF 化之前降 | `--lower-vector-mask` 的 pattern 只处理 mask 包裹的 op | transfer 仍是 2-D，SCF 拆不动 | 产物里是否还有 `vector.mask`/2-D transfer |
| `vector.multi_reduction` 必须在 LLVM 出口之前降 | `--lower-vector-multi-reduction` | LLVM 出口不认，op 残留 | `grep 'vector.multi_reduction'` |
| 退出码 0 不等于降级完成 | 无人保证 | translate 才报 `Dialect vector not found` | 先数残留 op，再 translate |

## `mask` 与 `multi-reduction`：两个必须插队的 pass

### mask：先降 mask，再拆 transfer

构造一个 8×8 masked copy，源是 `memref<5x8xf32>`：

```mlir
%v = vector.mask %m {
  vector.transfer_read %src[%c0, %c0], %pad {in_bounds = [false, false]}
    : memref<5x8xf32>, vector<8x8xf32>
} : vector<8x8xi1> -> vector<8x8xf32>
```

错误顺序 `--convert-vector-to-scf --lower-vector-mask` 的 `实测` 结果：mask 是没了，但 transfer 还是 2-D：

```text
%0 = vector.transfer_read %arg0[%c0, %c0], %cst, %arg2 {in_bounds = [false, true]} : memref<5x8xf32>, vector<8x8xf32>
vector.transfer_write %1, %arg1[%c0, %c0], %arg2 {in_bounds = [false, true]} : vector<8x8xf32>, memref<5x8xf32>
```

再跑完整 LLVM 链，`grep -c 'vector\.'` 仍是 **2**。SCF 已经跑过，不会再回来拆这两条 transfer。

正确顺序：

```bash
"$MLIR/mlir-opt" --lower-vector-mask --convert-vector-to-scf \
  /tmp/mlir-anatomy/ch25/mask.mlir
```

`实测` 输出变成 2 个 `scf.for`，每个循环体里用 `scf.if` 判断行是否在界内，transfer 降成 1-D：

```text
scf.for %arg3 = %c0 to %c8 step %c1 {
  %8 = arith.andi %6, %7 : i1
  scf.if %8 {
    %9 = memref.load %1[%arg3] : memref<8xvector<8xi1>>
    %10 = vector.transfer_read %arg0[%arg3, %c0], %cst_0, %9 {in_bounds = [true]} : memref<5x8xf32>, vector<8xf32>
    memref.store %10, %0[%arg3] : memref<8xvector<8xf32>>
  } else {
    memref.store %cst, %0[%arg3] : memref<8xvector<8xf32>>
  }
}
```

注意 `in_bounds` 从 `[false, false]` 变成了 `[false, true]`：源只有 5 行，行维仍可能越界；列维正好 8，pass 推出了 true。这个变化是 pass 算出来的，不要拿旧值手写后续 IR。

### multi-reduction：先降归约，再进 LLVM

最小输入：

```mlir
func.func @multi_reduce(%a: vector<4x8xf32>, %init: vector<4xf32>) -> vector<4xf32> {
  %r = vector.multi_reduction <add>, %a, %init [1]
      : vector<4x8xf32> to vector<4xf32>
  return %r : vector<4xf32>
}
```

只跑 `--convert-vector-to-llvm`，`实测` 输出原样保留：

```text
%0 = vector.multi_reduction <add>, %arg0, %arg1 [1] : vector<4x8xf32> to vector<4xf32>
```

正确顺序：

```bash
"$MLIR/mlir-opt" --lower-vector-multi-reduction --convert-vector-to-llvm \
  /tmp/mlir-anatomy/ch25/mr.mlir | grep -c 'vector.multi_reduction'   # 实测 0
```

`实测` 产物先做一次转置式的 lane 重排，再生成 8 条 `arith.addf`（每条都是 `vector<4xf32>`），最后靠 `--convert-arith-to-llvm` 收尾。完整链：

```bash
"$MLIR/mlir-opt" --lower-vector-multi-reduction --convert-vector-to-llvm \
  --convert-arith-to-llvm --convert-ub-to-llvm --convert-func-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch25/mr.mlir > /tmp/mlir-anatomy/ch25/mr.ll.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir /tmp/mlir-anatomy/ch25/mr.ll.mlir | head -5
```

```text
define <4 x float> @multi_reduce([4 x <8 x float>] %0, <4 x float> %1) {
```

`--lower-vector-multi-reduction` 的默认策略是 `inner-parallel`，也可以选 `inner-reduction`（`Passes.td:43-56`）。策略不同，产物里的循环/并行结构不同，但**位置不变**：它必须在 LLVM 出口之前。若它生成了 `scf.for`，`--convert-scf-to-cf` 要放在它之后。

### 推荐顺序

顺序一句话：bufferize 之后，mask → multi-reduction → vector-to-scf → scf-to-cf → vector-to-llvm → memref/arith/func/cf → reconcile。没有 mask/multi-reduction 就跳过；关键是每一步都不能越过它前面的那一步。

## 踩雷集锦

1. **只跑 `--convert-vector-to-llvm` 处理 2-D transfer**
   错误写法：`mlir-opt --convert-vector-to-llvm copy.mlir`。
   真实后果：退出码 0，两条 `vector.transfer_*` 原样留下，直到 translate 才报 `Dialect vector not found`。
   正确做法：先 `--convert-vector-to-scf`，再 `--convert-vector-to-llvm`。

2. **GPU 出口不加 `--canonicalize`**
   错误写法：只跑 `--convert-vector-to-gpu`。
   真实后果：IR 里同时有 `gpu.subgroup_mma_*` 和旧的 `vector.transfer_*`/`vector.contract`，看起来“转换了”，其实旧链还在。
   正确做法：`--convert-vector-to-gpu --canonicalize`，再数 `gpu.` 与 `vector.`。

3. **拿 3-D transfer 喂 GPU 出口**
   错误写法：`memref<2x2x2xf16>` + `vector<2x2x2xf16>`。
   真实后果：0 条 MMA，2 条 transfer 保留，退出码 0。
   正确做法：先 tile/reshape 成 2-D，或换 SCF/LLVM 出口。

4. **`--lower-vector-mask` 放在 SCF 之后**
   错误写法：`--convert-vector-to-scf --lower-vector-mask`。
   真实后果：mask 没了，但 2-D transfer 还在，完整 LLVM 链里残留 2 条 `vector.`。
   正确做法：`--lower-vector-mask --convert-vector-to-scf`。

5. **指望 LLVM 出口消化 `vector.multi_reduction`**
   错误写法：`--convert-vector-to-llvm mr.mlir`。
   真实后果：op 原样保留，translate 报 vector 方言未注册。
   正确做法：`--lower-vector-multi-reduction` 放在 `--convert-vector-to-llvm` 之前；若产物有 scf，再补 `--convert-scf-to-cf`。

6. **以为 `vector.transpose` 默认很便宜**
   错误写法：4×8 转置直接跑默认 `--convert-vector-to-llvm`。
   真实后果：32 条 `extractelement` + 32 条 `insertelement`。
   正确做法：按目标选 `shuffle1d`（实测 17 条 shuffle）或 `llvmintr`（1 条 matrix.transpose）。

7. **把 `shape_cast` 留在函数边界还指望它零成本**
   错误写法：函数参数是 `vector<4x8xf32>`，函数内 `shape_cast` 到 `vector<32xf32>`。
   真实后果：8 条 `llvm.shufflevector`。
   正确做法：在 vector 化内部折叠 `shape_cast`，或直接在扁平类型上运算。

8. **用退出码判断降级成功**
   错误写法：`mlir-opt ... && echo ok`。
   真实后果：copy 的 LLVM-only、3-D 的 GPU 出口都返回 0，但都有残留。
   正确做法：先 `grep -cE 'vector\.|scf\.|memref\.'` 应为 0（或只剩你预期的方言），再 translate。

## 动手练习

1. **同一段 copy 走三条出口**
   对 `/tmp/mlir-anatomy/ch25/copy.mlir` 分别跑 `--convert-vector-to-scf`、`--convert-vector-to-llvm`、`--convert-vector-to-gpu --canonicalize`，记录每条产物里 `vector.` / `scf.` / `gpu.` 的计数。预期：SCF 有 2 个循环，LLVM-only 有 2 条 transfer 残留，GPU 为 0 条 MMA。

2. **转置三条 lowering 对比**
   用 `/tmp/mlir-anatomy/ch25/transpose.mlir`，分别跑默认、`shuffle1d`、`llvmintr`，统计 `extractelement`/`insertelement`/`llvm.shufflevector`/`matrix.transpose`。把“指令数最少”和“最可移植”分开评价。

3. **交换 mask 顺序**
   对 `/tmp/mlir-anatomy/ch25/mask.mlir` 跑 `--convert-vector-to-scf --lower-vector-mask` 与 `--lower-vector-mask --convert-vector-to-scf`，各自接完整 LLVM 链，比较 `grep -c 'vector\.'`。前者实测 2，后者 0。

## 本章重点整理

- **三条出口分工明确**：SCF 拆 transfer，LLVM 降指令，GPU 识别 2-D matmul。
- **2-D transfer 必须先过 SCF**：LLVM 出口只注册 rank ≤ 1 的 transfer lowering。
- **GPU 出口只到 IR**：本 MLIR 构建未注册 NVPTX target，`gpu.subgroup_mma_*` 之后的目标链路是 guided。
- **GPU 转换后要 canonicalize**：否则新旧两套 op 并存。
- **mask 在 SCF 之前降**：`--lower-vector-mask --convert-vector-to-scf`。
- **multi-reduction 在 LLVM 之前降**：`--lower-vector-multi-reduction --convert-vector-to-llvm`。
- **shape_cast 在边界不免费**：2-D 函数参数摊平会生成 shuffle。
- **transpose 默认最贵**：`eltwise` 是 64 条 extract/insert，`shuffle1d` 是 17 条 shuffle。

## 自我检核

- [ ] 能说出三条出口各自消费哪些 op、留下哪些 op
- [ ] 能解释 `--convert-vector-to-scf` 为什么生成 `vector.type_cast`
- [ ] 能预测 2-D copy 只跑 LLVM 出口的结果
- [ ] 能写出 `shape_cast`/`bitcast`/`transpose` 的最小合法 IR
- [ ] 能解释 GPU 出口的 2-D、无 mask、add kind 三个条件
- [ ] 能排出 mask → SCF → LLVM 与 multi-reduction → LLVM 的顺序
- [ ] 知道退出码 0 不代表没有残留 op

## 延伸阅读

- **MLIR 官方文档：Vector Dialect**
  - **读哪里**：`vector.transfer_read/write`、`vector.contract`、`vector.mask`、`vector.shape_cast`。
  - **学什么**：每个 op 的字段语义与合法组合。
  - **和本章的关联**：本章的出口选择就是这些 op 的消费者清单。

- **`Conversion/Passes.td`**
  - **读哪里**：`ConvertVectorToGPU:1620`、`ConvertVectorToSCF:1646`、`ConvertVectorToLLVM:1720`。
  - **学什么**：每个 pass 的 options、默认值、依赖方言。
  - **和本章的关联**：`target-rank`、`vector-transpose-lowering` 这些开关的源头。

- **`lib/Conversion/VectorToGPU/VectorToGPU.cpp`**
  - **读哪里**：`transferReadSupportsMMAMatrixType:143`、`contractSupportsMMAMatrixType:42`。
  - **学什么**：哪些 transfer/contract 会被拒绝，为什么。
  - **和本章的关联**：GPU 出口“只到 IR”的边界条件。

---

三条出口立住了。下一章把 tile、vectorize、bufferize 和这些出口串成一条 64³ matmul 的真实流水线。

→ [Ch 26 端到端案例：64³ matmul 的 tile → vectorize → LLVM](./26-vector-matmul-case.md)
