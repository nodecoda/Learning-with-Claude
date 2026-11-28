# Ch 23 contract/reduction/fma/outerproduct：indexing_maps、iterator_types 与降级

> **目标**：把 `vector.contract` 读成“一个 (m,n,k) 迭代空间 + 三张投影地图 + 一个归约 kind”。学完本章，你能为 4x8 * 8x16 手写 contract 并预测输出形状；能在 verifier 报错时定位到具体 map/iterator 契约；能说出 contract、multi_reduction、fma、outerproduct 各自的 LLVM 出口与实测计数。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

transfer 解决“值从哪来”，contract 解决“这些值怎么相乘相加”。向量化之后真正决定数值语义的是后者：同一个 `vector<4x8> * vector<8x16>`，`indexing_maps` 换一张就是 matmul，换另一张就是带转置的 matmul，`iterator_types` 少一个 `reduction` 就直接不合法。

下面这些问题只有读懂 contract 才能回答：

- 为什么输出是 `vector<4x16>`，而不是 `vector<4x8>` 或 `vector<8x16>`？
- `kind = #vector.kind<add>` 和 `kind = #vector.kind<maxnumf>` 在 LLVM 层差在哪？
- 为什么 `--convert-vector-to-llvm` 对 contract 能直接出结果，对 transfer 却要先把 `--convert-vector-to-scf`？

一句话：**contract 把循环嵌套的语义压缩成三张仿射地图；地图错了，verifier 比数值更早告诉你。**

## 先建立直觉：三张地图把迭代空间投到三个操作数

```text
                 迭代空间 (m,n,k): m,n=parallel  k=reduction
                        │
      ┌─────────────────┼─────────────────┐
      │ lhs map         │ rhs map         │ acc/result map
      │ (m,n,k)->(m,k)  │ (m,n,k)->(k,n)  │ (m,n,k)->(m,n)
      ▼                 ▼                 ▼
 vector<4x8>       vector<8x16>      vector<4x16>
      A[m,k]            B[k,n]            C[m,n]
      └────────┬────────┘                 │
               ▼                          │
        Σ_k A[m,k]*B[k,n] ────────────────┘
               ▼
        result[m,n] = acc[m,n] + Σ_k ...
```

地图的输入永远是**全部 iterator**（这里是 m、n、k），输出是该操作数的维。`k` 在 lhs/rhs 的地图里出现，在 acc 的地图里消失，这就是“reduction 维只参与相乘、不进入结果”的形式化表达。

## contract 的三个属性与最小 IR

手写 4x8 * 8x16 的 contract，只需要三样东西：三张 map、与 map 输入数等长的 `iterator_types`、可选的 `kind`。

```mlir
#lhs_map = affine_map<(m, n, k) -> (m, k)>
#rhs_map = affine_map<(m, n, k) -> (k, n)>
#acc_map = affine_map<(m, n, k) -> (m, n)>
#trait = {
  indexing_maps = [#lhs_map, #rhs_map, #acc_map],
  iterator_types = ["parallel", "parallel", "reduction"],
  kind = #vector.kind<add>
}

func.func @contract_4x8_8x16(%a: vector<4x8xf32>, %b: vector<8x16xf32>,
                             %c: vector<4x16xf32>) -> vector<4x16xf32> {
  %0 = vector.contract #trait %a, %b, %c
      : vector<4x8xf32>, vector<8x16xf32> into vector<4x16xf32>
  return %0 : vector<4x16xf32>
}
```

`实测`：parse 后 op 被规范打印成下面这样，map 的命名和顺序都没有变化。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch23/contract.mlir
```

```text
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  func.func @contract_4x8_8x16(%arg0: vector<4x8xf32>, %arg1: vector<8x16xf32>, %arg2: vector<4x16xf32>) -> vector<4x16xf32> {
    %0 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %arg0, %arg1, %arg2 : vector<4x8xf32>, vector<8x16xf32> into vector<4x16xf32>
    return %0 : vector<4x16xf32>
  }
}
```

`源码依据`：`VectorOps.td:48` 定义 `vector.contract`；三个必需属性是 `indexing_maps`、`iterator_types`、`kind`（默认 `add`），见 `VectorOps.td:60-63`。

`kind` 的取值由元素类型分派：整数支持 `add`/`mul`/`minsi`/`minui`/`maxsi`/`maxui`/`and`/`or`/`xor`，浮点支持 `add`/`mul`/`minnumf`/`maxnumf`/`minimumf`/`maximumf`（`VectorOps.td:122-126` 的说明）。它不是“优化提示”，而是决定归约如何合并。

### 一个数字验证地图没写反

把 A 填 2、B 填 3、C 填 1，k 长度 8，那么每个输出元素应该是 `1 + 8*2*3 = 49`（`#trait` 沿用上面的定义）。转置地图或写反 m/n 都会让这个数字变。

```mlir
func.func @main() -> f32 {
  %a = arith.constant dense<2.0> : vector<4x8xf32>
  %b = arith.constant dense<3.0> : vector<8x16xf32>
  %c = arith.constant dense<1.0> : vector<4x16xf32>
  %0 = vector.contract #trait %a, %b, %c
      : vector<4x8xf32>, vector<8x16xf32> into vector<4x16xf32>
  %1 = vector.extract %0[0, 0] : f32 from vector<4x16xf32>
  return %1 : f32
}
```

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --convert-ub-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/ch23/contract_run.mlir > /tmp/mlir-anatomy/ch23/contract_run.ll.mlir
"$MLIR/mlir-runner" /tmp/mlir-anatomy/ch23/contract_run.ll.mlir -e main --entry-point-result=f32
```

```text
4.900000e+01
```

`实测`：`49 = 1 + 8*2*3`，说明 `k` 确实被当作 reduction 维累加了 8 次。

## iterator_types 是语义，不是标签

`iterator_types` 的每一项对应 map 的一个输入维。类型只有两种，但根据“出现在哪些操作数里”还能细分成四种角色：

| iterator type | 出现在输出 | 出现在 lhs/rhs | 角色 | 本章例子 |
|---|---|---|---|---|
| `parallel` | 是 | 两者都有 | batch | 无 |
| `parallel` | 是 | 只有 lhs | free M-like | `m` |
| `parallel` | 是 | 只有 rhs | free N-like | `n` |
| `reduction` | 否 | 两者都有 | contracting | `k` |

所以 `(m,n,k)` 的第三个位置必须是 `reduction`：`k` 在 lhs 的 `(m,k)` 和 rhs 的 `(k,n)` 里都出现，却不在 acc 的 `(m,n)` 里。把这一项改成 `parallel`，就同时违反了“reduction 维必须在两边”和“至少一个 contracting 维”两条契约。

`实测`：把 `iterator_types` 全写成 `parallel`：

```bash
sed 's/"parallel", "parallel", "reduction"/"parallel", "parallel", "parallel"/' \
  /tmp/mlir-anatomy/ch23/contract.mlir > /tmp/mlir-anatomy/ch23/bad_iters.mlir
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch23/bad_iters.mlir
```

```text
bad_iters.mlir:12:8: error: 'vector.contract' op expected at least one contracting dimension pair
  %0 = vector.contract #trait %a, %b, %c
       ^
```

把三项全写成 `reduction`，verifier 先抓到另一个矛盾：

```text
bad_iters2.mlir:12:8: error: 'vector.contract' op reduction dim at index 0 must appear in both LHS and RHS
```

`源码依据`：这两条检查分别在 `VectorOps.cpp:1238`（至少一个 contracting 维）和 `VectorOps.cpp:1230-1231`（reduction 维必须同时出现在 lhs/rhs）。调用点与两条报错在 `VectorOps.cpp:1228-1231`。

还有一类错误更容易写出来：map 的输出数必须等于操作数 rank。把 lhs map 写成 `(m,n,k)->(m)`：

```text
bad_map.mlir:12:8: error: 'vector.contract' op expected indexing map 0 to have 2 number of outputs
```

`源码依据`：map 的输入数、输出数、projected permutation 检查在 `VectorOps.cpp:1210-1223`；`getIndexingMapsArray().size()!=3` 的检查在 `VectorOps.cpp:1200`。

## 降级实测：contract 到 LLVM 的两条策略

`--convert-vector-to-llvm` 自己有 contract lowering 模式，不需要先过 SCF。`--help` 里能看到四种策略：

| 策略 | 产物 | 本章 4x8*8x16 实测 |
|---|---|---|
| `dot`（默认） | 逐输出元素的 dot product，再降成 `llvm.intr.vector.reduce.fadd` | 1390 行，64 个 `reduce.fadd`，64 个 `fmul`，4 个 `fadd` |
| `outerproduct` | 每次 `(m,k)` 广播 A 元素，对 B 的一行做 FMA | 279 行，32 个 `llvm.intr.fmuladd`，32 个 `shufflevector` |
| `llvmintr` | `llvm.intr.matrix.multiply` | 需要矩阵形状与 target 支持，本章不展开 |
| `parallelarith` | 把 reduction 维完全展开成 elementwise 运算 | 适合 reduction 维很小、可全展开的情况 |

默认 `dot` 的实测命令与关键产物：

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch23/contract.mlir \
  > /tmp/mlir-anatomy/ch23/contract.ll.mlir
wc -l /tmp/mlir-anatomy/ch23/contract.ll.mlir
grep -c 'llvm.intr.vector.reduce.fadd' /tmp/mlir-anatomy/ch23/contract.ll.mlir
grep -c 'llvm.fmul' /tmp/mlir-anatomy/ch23/contract.ll.mlir
```

```text
1390
64
64
```

```text
%1311 = llvm.fmul %1254, %964 : vector<8xf32>
%1312 = llvm.mlir.constant(0.000000e+00 : f32) : f32
%1313 = llvm.intr.vector.reduce.fadd(%1312, %1311) : (f32, vector<8xf32>) -> f32
...
%1370 = llvm.fadd %1368, %1369 : vector<16xf32>
```

64 个归约正好等于 4×16 个输出元素；每个输出对 k=8 做一次 `vector.reduce.fadd`。最后的 4 个 `fadd` 是 acc 按行加回结果。

`outerproduct` 策略更像“人写的 matmul”，也更容易在 IR 里对照：

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm='vector-contract-lowering=outerproduct' \
  --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm \
  --convert-cf-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/ch23/contract.mlir > /tmp/mlir-anatomy/ch23/contract.op.ll.mlir
```

```text
%8 = llvm.shufflevector %7, %5 [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] : vector<16xf32>
%9 = llvm.extractvalue %arg2[0] : !llvm.array<4 x vector<16xf32>>
%10 = llvm.intr.fmuladd(%8, %1, %9) : (vector<16xf32>, vector<16xf32>, vector<16xf32>) -> vector<16xf32>
```

`shufflevector` 把标量 `A[m,k]` 广播成 16 lane，`fmuladd` 把 `A[m,k]*B[k,:]` 融进 acc 行。32 次 = 4 行 × 8 个 k，正好覆盖整个 contraction。

### memref 输入与运行时验证

把 contract 放回真正的内存路径：三个 `transfer_read` 读入，contract 计算，`transfer_write` 写回（下面只列关键行，完整文件见命令路径）。这条链路要先 `--convert-vector-to-scf` 把 transfer 落成循环，再 `--convert-vector-to-llvm`。

```mlir
%a = vector.transfer_read %A[%c0, %c0], %f0 : memref<4x8xf32>, vector<4x8xf32>
%b = vector.transfer_read %B[%c0, %c0], %f0 : memref<8x16xf32>, vector<8x16xf32>
%c = vector.transfer_read %C[%c0, %c0], %f0 : memref<4x16xf32>, vector<4x16xf32>
%0 = vector.contract #trait %a, %b, %c
    : vector<4x8xf32>, vector<8x16xf32> into vector<4x16xf32>
vector.transfer_write %0, %C[%c0, %c0] : vector<4x16xf32>, memref<4x16xf32>
```

```bash
"$MLIR/mlir-opt" --convert-vector-to-scf --convert-scf-to-cf \
  --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm --convert-ub-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch23/contract_memref_run.mlir \
  > /tmp/mlir-anatomy/ch23/contract_memref_run.ll.mlir
"$MLIR/mlir-runner" /tmp/mlir-anatomy/ch23/contract_memref_run.ll.mlir \
  -e main --entry-point-result=f32
```

```text
4.900000e+01
```

`实测`：memref 版本同样得到 49。函数签名会展开成 3 个 memref descriptor，共 `6 个 !llvm.ptr + 15 个 i64`（每个 memref 2 ptr + 5 i64），这是 Ch29 的 ABI 预演。

只跑 `--convert-vector-to-llvm` 时，contract 消失但 4 个 transfer 原样留下：

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm /tmp/mlir-anatomy/ch23/contract_memref.mlir \
  | grep -c 'vector.transfer'
```

```text
4
```

这不是 contract 的问题，而是 transfer 的 lowering 必须经过 SCF（Ch22 已实测）。顺序固定为：bufferize（若从 tensor 来）→ `--convert-vector-to-scf` → `--convert-scf-to-cf` → `--convert-vector-to-llvm`。

## 四个低阶计算 op 及最小 IR

contract 是“高层收缩”，下面四个 op 是更接近硬件的形态。它们各自的最小 IR：

```mlir
func.func @reduce_add(%v: vector<8xf32>) -> f32 {
  %0 = vector.reduction <add>, %v : vector<8xf32> into f32
  return %0 : f32
}

func.func @mred(%v: vector<4x8xf32>, %acc: vector<4xf32>) -> vector<4xf32> {
  %0 = vector.multi_reduction <add>, %v, %acc [1] : vector<4x8xf32> to vector<4xf32>
  return %0 : vector<4xf32>
}

func.func @fma(%a: vector<4x8xf32>, %b: vector<4x8xf32>, %c: vector<4x8xf32>) -> vector<4x8xf32> {
  %0 = vector.fma %a, %b, %c : vector<4x8xf32>
  return %0 : vector<4x8xf32>
}

func.func @outer(%a: vector<4xf32>, %b: vector<8xf32>) -> vector<4x8xf32> {
  %0 = vector.outerproduct %a, %b : vector<4xf32>, vector<8xf32>
  return %0 : vector<4x8xf32>
}
```

`源码依据`：`vector.reduction` 在 `VectorOps.td:275`，只接受 1-D vector 并可带可选 acc；`vector.multi_reduction` 在 `VectorOps.td:336`，用 `reduction_dims` 指定要消掉的维；`vector.fma` 在 `VectorOps.td:824`；`vector.outerproduct` 在 `VectorOps.td:1189`。outerproduct 的 assembly 只写两个类型，结果类型由 parser 推出（`VectorOps.cpp:4481` 的 `OuterProductOp::parse`），所以不要手写第三个类型。

### reduction：唯一的“横向”归约

`vector.reduction` 只接受 1-D。实测：

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch23/ops.mlir \
  | grep 'llvm.intr.vector.reduce'
```

```text
%1 = llvm.intr.vector.reduce.fadd(%0, %arg0) : (f32, vector<8xf32>) -> f32
```

带 acc 时，acc 作为 intrinsic 的第一个参数：`llvm.intr.vector.reduce.fmul(%acc, %vector)`（转换在 `ConvertVectorToLLVM.cpp:861`）。

`实测`：`reduction` 的 kind 必须与元素类型匹配；对 `vector<8xi32>` 写 `maxnumf` 会得到：

```text
bad_kind.mlir:2:8: error: 'vector.reduction' op unsupported reduction type ''i32'' for kind 'maxnumf'
```

`源码依据`：`ReductionOp::verify` 在 `VectorOps.cpp:765`，这条报错在 `VectorOps.cpp:774`。

### multi_reduction：按维消减，但不在 vector-to-llvm 里降

`vector.multi_reduction` 一次可以消掉多个维。实测一个最容易踩的点：**只跑 `--convert-vector-to-llvm` 不会降它**。

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts /tmp/mlir-anatomy/ch23/ops.mlir | sed -n '/@mred/,/^  }/p'
```

```text
llvm.func @mred(%arg0: !llvm.array<4 x vector<8xf32>>, %arg1: vector<4xf32>) -> vector<4xf32> {
  %0 = builtin.unrealized_conversion_cast %arg0 : !llvm.array<4 x vector<8xf32>> to vector<4x8xf32>
  %1 = vector.multi_reduction <add>, %0, %arg1 [1] : vector<4x8xf32> to vector<4xf32>
  llvm.return %1 : vector<4xf32>
}
```

上面输出里 `multi_reduction` 仍然有 1 处，`llvm.func` 里还夹着 `vector.multi_reduction`。正确做法是先跑专用 pass：

```bash
"$MLIR/mlir-opt" --lower-vector-multi-reduction /tmp/mlir-anatomy/ch23/ops.mlir
```

```text
%0 = vector.transpose %arg0, [1, 0] : vector<4x8xf32> to vector<8x4xf32>
%1 = vector.extract %0[0] : vector<4xf32> from vector<8x4xf32>
%2 = arith.addf %1, %arg1 : vector<4xf32>
%3 = vector.extract %0[1] : vector<4xf32> from vector<8x4xf32>
%4 = arith.addf %3, %2 : vector<4xf32>
...
%16 = arith.addf %15, %14 : vector<4xf32>
```

`实测`：默认 `inner-parallel` 策略把 reduction 维转置到最外层，然后对 8 行做 8 次 `vector.extract` + `arith.addf`；累积在 `vector<4xf32>` 上进行，不再需要横向归约。

`源码依据`：pass 名与默认策略在 `Passes.td:43-57`（`lower-vector-multi-reduction`，默认 `InnerParallel`）；实现在 `LowerVectorMultiReduction.cpp:490`。`--help` 还提供 `inner-reduction` 策略。

### fma 与 outerproduct：最终都落到 FMA 族

`vector.fma` 的 ODS 说“guaranteed to lower to the `llvm.fma.*` intrinsic”（`VectorOps.td:840-841`），但本构建实测落的是 `llvm.intr.fmuladd`，而且 4x8 会被拆成 4 条 `vector<8>` 的 FMA：

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts /tmp/mlir-anatomy/ch23/ops.mlir | grep -E 'llvm.intr.fmuladd|llvm\.fmul '
```

```text
%4 = llvm.intr.fmuladd(%1, %2, %3) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
%9 = llvm.intr.fmuladd(%6, %7, %8) : ...
%14 = llvm.intr.fmuladd(%11, %12, %13) : ...
%19 = llvm.intr.fmuladd(%16, %17, %18) : ...
```

`源码依据`：1-D FMA 的转换在 `ConvertVectorToLLVM.cpp:1295-1308`，注释里写的就是 `llvm.intr.fmuladd`；N-D 拆解模式在 `ConvertVectorToLLVM.cpp:1480`。

outerproduct 不带 acc 时是纯 `fmul`，带 acc 时是 `fmuladd`：

```text
llvm.func @outer(...) -> !llvm.array<4 x vector<8xf32>> {
  %7 = llvm.fmul %6, %arg1 : vector<8xf32>
  ...
}
llvm.func @outer_acc(...) -> !llvm.array<4 x vector<8xf32>> {
  %8 = llvm.intr.fmuladd(%6, %arg1, %7) : (vector<8xf32>, vector<8xf32>, vector<8xf32>) -> vector<8xf32>
  ...
}
```

`vector<4xf32>` 的 lhs 被逐元素抽出并广播到 8 lane，所以外层看到 4 条 FMA（或 4 条 mul）。这与 `--vector-contract-lowering=outerproduct` 的产物是同一套模式。

### op 语义族表

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 通用收缩 | `vector.contract` | 三张地图定义的 multiply-accumulate | linalg 向量化、matmul 手写 kernel |
| 1-D 归约 | `vector.reduction` | 把一条 vector 横向折成标量，可带 acc | 点积、行内归约、masked reduction |
| 多维修减 | `vector.multi_reduction` | 按 `reduction_dims` 消维，结果仍是 vector | 向量化 softmax、按行 max/sum |
| 三目乘加 | `vector.fma` | `lhs*rhs + acc`，逐 lane | elementwise 融合、多项式求值 |
| 外积/AXPY | `vector.outerproduct` | 2-D 外积，可带 acc 与 kind | matmul 的 rank-1 update、GEMM 微内核 |

## 和 linalg.matmul 的对应

`linalg.matmul` 的默认 indexing maps 与本章手写的 contract 一一对应（`LinalgStructuredOps.td:691` 的 `MatmulOp`）：

| 语义 | linalg.matmul 默认 map | 本章 contract map |
|---|---|---|
| A: `(m,k)` | `affine_map<(m,n,k) -> (m,k)>` | `#lhs_map` |
| B: `(k,n)` | `affine_map<(m,n,k) -> (k,n)>` | `#rhs_map` |
| C: `(m,n)` | `affine_map<(m,n,k) -> (m,n)>` | `#acc_map` |
| 迭代类型 | `parallel, parallel, reduction` | 同左 |

所以看到向量化产物里的 contract，可以直接把它读回 linalg.matmul：`m,n` 是并行输出维，`k` 是 reduction 维。区别只在 linalg 作用在 tensor/memref 上，contract 作用在 SSA vector 值上。

## 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| lhs 与 rhs 元素类型相同 | ODS `PredOpTrait`（`VectorOps.td:52`） | parse 期报类型不匹配 | `mlir-opt` roundtrip |
| acc 与 result 元素类型相同 | ODS `PredOpTrait`（`VectorOps.td:53-54`） | parse 期报类型不匹配 | roundtrip |
| `indexing_maps` 恰好 3 张 | `ContractionOp::verify`（`VectorOps.cpp:1200`） | `expected an indexing map for each vector operand` | 手写 IR 的 verifier |
| map 输入数 = iterator 数 | `VectorOps.cpp:1210-1217` | `expected indexing map N to have 3 number of inputs` | 同上 |
| map 输出数 = 操作数 rank | `VectorOps.cpp:1220` | `... to have 2 number of outputs` | 同上 |
| map 是 projected permutation | `VectorOps.cpp:1223` | `... to be a projected permutation of its inputs` | 同上 |
| reduction 维同时出现在 lhs/rhs | `getOneSidedReductionDim`（`VectorOps.cpp:1230`） | `reduction dim at index 0 must appear in both LHS and RHS` | 改 iterator_types 即触发 |
| 至少一个 contracting 维 | `VectorOps.cpp:1238` | `expected at least one contracting dimension pair` | 全写 parallel 即触发 |
| contracting 维尺寸相等 | `verifyDimMap`（`VectorOps.cpp:1242`） | `invalid contracting dimension map` | 改 rhs 形状即触发 |
| 输出形状 = 全部 parallel 维 | lowering 约定，**verifier 不直接查** | 数值错误或 map/acc 不一致 | 人工核对 map 与类型 |
| `kind` 与元素类型匹配 | `ContractionOp::verify`（`VectorOps.cpp:1262`） | `unsupported contraction type` | 对整数写 `maxnumf` |

倒数第二行是重点：**输出形状与地图的一致性很大程度靠人**。verifier 会查 map 的输入/输出数和 contracting 维尺寸，但不会替你判断“这个 4x16 输出是不是你想要的 m×n”。

## 踩雷集锦

1. **把 `iterator_types` 当注释随便写**：三项全 `parallel` 会报 `expected at least one contracting dimension pair`；全 `reduction` 会报 `reduction dim at index 0 must appear in both LHS and RHS`。正确做法：按“是否出现在输出、是否同时出现在 lhs/rhs”判定四种角色。
2. **map 的输入写成操作数维**：`affine_map<(m,n,k) -> (m,k)>` 的输入必须是全部 3 个 iterator，不是 lhs 的 2 个维。写错会先撞 `expected indexing map 0 to have 3 number of inputs`。
3. **手写 outerproduct 的第三个类型**：`vector.outerproduct %a, %b, %c : vector<4xf32>, vector<8xf32>, vector<4x8xf32>` 会报 `expected operation name in quotes`。正确写法只写两个类型，结果类型由 parser 推出。
4. **以为 `--convert-vector-to-llvm` 会顺手降 transfer**：contract 会消失，但 4 个 `vector.transfer_*` 原样留下。正确做法：先 `--convert-vector-to-scf`，再 `--convert-vector-to-llvm`。
5. **以为 `--convert-vector-to-llvm` 会降 `multi_reduction`**：它会留在 `llvm.func` 里，旁边还挂着 `unrealized_conversion_cast`。正确做法：先 `--lower-vector-multi-reduction`。
6. **把 `vector.reduction` 用在 2-D**：它只接受 1-D（`VectorOps.td:275` 的 `AnyVectorOfNonI0Elem` 加上 verifier）。2-D 用 `vector.multi_reduction`，或用 contract 加一张 `(i,j)->(i)` 的 acc map。
7. **给 `vector.reduction` 传错 kind**：对 `vector<8xi32>` 写 `maxnumf`，报 `unsupported reduction type ''i32'' for kind 'maxnumf'`。浮点 kind 只用于浮点元素。
8. **把 acc 写成 `vector<4x8>` 但结果写 `vector<4x16>`**：SSA 先报 `use of value '%c' expects different type than prior uses`，还没轮到 verifier。先把 acc 形状与输出 map 对齐。
9. **忽略 `kind` 的默认值**：不写 `kind` 就是 `add`，不是 `mul`。outerproduct/fma 的 acc 语义也因此默认是加。

## 动手练习

1. **改地图做转置 matmul**：把 `#lhs_map` 改成 `(m,n,k)->(k,m)`，A 的类型改成 `vector<8x4xf32>`，输出仍 `vector<4x16xf32>`。跑 roundtrip 和 `mlir-runner`；全 2/3 常量对转置不敏感，改用递增的 `dense<...>` 才能看出差别。
2. **对比两种 contract 降级**：对同一个 `contract.mlir` 分别跑 `--convert-vector-to-llvm` 和 `--convert-vector-to-llvm='vector-contract-lowering=outerproduct'`，用 `grep -c` 统计 `reduce.fadd`、`fmuladd`、`shufflevector`，解释 64 与 32 的来源。
3. **把一个 reduction 改成 multi_reduction**：把 `vector<8xf32> -> f32` 的 `vector.reduction <add>` 改成 `vector.multi_reduction <add> ... [0]`，先确认能否 parse，再跑 `--convert-vector-to-llvm` 看它是否残留，最后加 `--lower-vector-multi-reduction` 收尾。
4. **验证 acc 的形状契约**：把 `%c` 改成 `vector<4x8xf32>` 并保持结果 `vector<4x16xf32>`，记录 SSA 报错；再把 `#acc_map` 改成 `(m,n,k)->(n,m)`，看 verifier 是否接受，解释为什么这类错误只能靠数值发现。

## 本章重点整理

- **contract = 迭代空间 + 三张投影 map + 一个 kind**；map 的输入是全部 iterator，输出是操作数维。
- **iterator_types 决定角色**：parallel 出现在输出，reduction 不出现；reduction 维必须同时出现在 lhs 和 rhs。
- **verifier 只查结构**：map 数量、输入/输出数、projected permutation、contracting 尺寸；输出语义仍要人工核对。
- **默认 `dot` 策略**把 4x8*8x16 降成 64 个 `reduce.fadd` + 64 个 `fmul`；`outerproduct` 策略降成 32 个 `fmuladd`。
- **`vector.reduction` 只吃 1-D**，带 acc 时降成 `reduce.fmul`/`reduce.fadd` 的 acc 形式。
- **`multi_reduction` 不在 vector-to-llvm 里降**，必须先 `--lower-vector-multi-reduction`；默认策略是转置 + 逐行 extract/add。
- **fma 与 outerproduct 最终都落到 FMA 族**：`llvm.intr.fmuladd`；outerproduct 无 acc 时是 `fmul`。
- **linalg.matmul 的默认 maps 与 contract 完全对应**，看到 contract 就能读回 matmul。

## 自我检核

- [ ] 能写出 4x8 * 8x16 的三张 map，并说出每个 iterator 的角色
- [ ] 能解释为什么 `k` 不能标成 `parallel`
- [ ] 能预测 `--convert-vector-to-llvm` 默认策略下的 `reduce.fadd` 数量
- [ ] 能说出 `outerproduct` 策略为什么是 32 次 FMA
- [ ] 能解释 `vector.reduction` 与 `vector.multi_reduction` 的输入 rank 差异
- [ ] 知道 `multi_reduction` 需要额外的 `--lower-vector-multi-reduction`
- [ ] 能列出至少 4 条 contract verifier 契约
- [ ] 能把本章 contract 读回 `linalg.matmul` 的 indexing maps

## 延伸阅读

- **[MLIR 官方文档：Vector Dialect](https://mlir.llvm.org/docs/Dialects/Vector/)**
  - **读哪里**：`vector.contract`、`vector.reduction`、`vector.multi_reduction`、`vector.outerproduct`、`vector.fma`。
  - **学什么**：每个 op 的官方语义、kind 取值、示例写法。
  - **和本章的关联**：本章的 op 语义族表就是这份文档的可执行版。

- **[MLIR 源码：`VectorOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td)**
  - **读哪里**：`Vector_ContractionOp:48`、`Vector_ReductionOp:275`、`Vector_MultiDimReductionOp:336`、`Vector_FMAOp:824`、`Vector_OuterProductOp:1189`。
  - **学什么**：必需属性、默认 kind、assembly format、接口声明。
  - **和本章的关联**：契约表每一行的源头。

- **[MLIR 源码：`VectorOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Vector/IR/VectorOps.cpp)**
  - **读哪里**：`ContractionOp::verify:1187`、`ReductionOp::verify:765`、`OuterProductOp::parse:4481`。
  - **学什么**：哪些约束真的被检查，报错文本对应哪一行。
  - **和本章的关联**：踩雷集锦里的三条真实报错都能在这里定位。

---

contract 定义了“怎么算”，mask 定义了“哪些 lane 算”。下一章把谓词、变长向量和间接访存接到同一张图上。

→ [Ch 24 mask、scalable、gather/scatter](./24-vector-mask-scalable-gather.md)
