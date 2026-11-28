# Ch 16 Vectorization 的入口与边界

> **目标**：能说清本构建里 linalg 向量化只有 transform 一个入口（没有独立 pass）；能读懂两种产物形态 `vector.multi_reduction` 与 `vector.contract` 的差别；能用 `vector_sizes` 触发 masked vectorization 并解释 mask 从哪来；能把向量化结果一路降到 LLVM，并知道哪一步顺序错了会留下非法 op。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

你会在三个地方撞上向量化：

1. 调 pipeline：想给 matmul 加向量化，却发现 `--linalg-vectorize` 不存在。
2. 读产物：向量化后的 IR 里没有循环，只有 `vector.transfer_*`、`vector.contract` 和一堆 `arith.*` 的向量版本。
3. 降级：`--convert-vector-to-llvm` 跑完退出码 0，但 `mlir-translate` 报 `Dialect vector not found`——说明有 op 没被消化。

向量化不是“把 linalg 换成 vector”这么简单。它是一次**迭代空间到 lane 的映射**，映射不成立时就只有两条路：mask 掉多余 lane，或者根本不向量化。本章把判定条件、两种产物、和降级顺序一次讲清。

## 先建立直觉：iteration space 摊平成 lane

以 `linalg.matmul`（M×N×K = 4×16×8）为例。向量化把三维迭代空间一次性摊成三维 vector：

```text
iteration space                    vector registers
(i, j, k)                          vector<4x16x8xf32>   (广播后)
  i in [0,4)                         i -> lane 0 of dim0
  j in [0,16)                        j -> lane of dim1
  k in [0,8)                         k -> lane of dim2
        |                                   |
        |  region: mul + add               |  arith.mulf on vectors
        v                                   v
  C[i,j] += A[i,k] * B[k,j]          multi_reduction <add> over k
        |                                   |
        v                                   v
  写回 C                              transfer_write vector<4x16xf32>
```

三件事同时发生：

- **load 变成 `vector.transfer_read`**：从 tensor 里切一块，形状由 vector 类型决定，超出部分靠 mask 或 `in_bounds`。
- **广播变成 `permutation_map`**：`A` 的 `(i,k)` 要变成三维 `(i, j, k)`，缺的 `j` 用常量 0 补——这就是 `#map = affine_map<(d0,d1) -> (d0, 0, d1)>`。
- **reduction 维要么留在 `vector.multi_reduction`，要么进 `vector.contract` 的 `iterator_types`**。

## 入口只有一个：transform.structured.vectorize

本构建里没有 `--linalg-vectorize` 之类的 pass。`实测`：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --help | grep -E '^ +--[a-z0-9-]*vectoriz[a-z0-9-]* '
```

```text
      --affine-super-vectorize        -   Vectorize to a target independent n-D vector abstraction
      --affine-super-vectorizer-test  -   Tests vectorizer standalone functionality.
      --sparse-vectorization          -   Vectorizes loops after sparsification
```

三个都不是 linalg 的。linalg 向量化只有 transform op：`transform.structured.vectorize`。签名里两个关键点（`LinalgTransformOps.td:2658`）：

- `vector_sizes`：静态数组或 SSA 值；给了就是 masked vectorization，不给就按 op 的静态 shape 推断。
- `create_named_contraction`：unit attr，决定 reduction 的产物形态。

以及最容易踩的一条（`LinalgTransformOps.td:2666`）：

```text
let results = (outs);
```

**这个 op 没有返回值**。它是 in-place 改写 payload，写 `%1 = transform.structured.vectorize ...` 会直接 parse 失败。

## 两种产物形态（都实测）

输入（`/tmp/mlir-anatomy/ch16/matmul.mlir`）：

```mlir
func.func @matmul(%A: tensor<4x8xf32>, %B: tensor<8x16xf32>, %C: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                     outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
```

### 形态 A：不带 contraction

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [4, 16, 8] : !transform.any_op
    transform.yield
  }
}
```

```bash
"$MLIR/mlir-opt" --transform-interpreter /tmp/mlir-anatomy/ch16/v1.mlir
```

```text
#map = affine_map<(d0, d1) -> (d0, 0, d1)>
#map1 = affine_map<(d0, d1) -> (0, d1, d0)>
%0 = ub.poison : f32
%1 = vector.transfer_read %arg0[%c0, %c0], %0 {in_bounds = [true, true, true], permutation_map = #map} : tensor<4x8xf32>, vector<4x16x8xf32>
%3 = vector.transfer_read %arg1[%c0, %c0], %2 {in_bounds = [true, true, true], permutation_map = #map1} : tensor<8x16xf32>, vector<4x16x8xf32>
%5 = vector.transfer_read %arg2[%c0, %c0], %4 {in_bounds = [true, true]} : tensor<4x16xf32>, vector<4x16xf32>
%6 = arith.mulf %1, %3 : vector<4x16x8xf32>
%7 = vector.multi_reduction <add>, %6, %5 [2] : vector<4x16x8xf32> to vector<4x16xf32>
%8 = vector.transfer_write %7, %arg2[%c0_0, %c0_0] {in_bounds = [true, true]} : vector<4x16xf32>, tensor<4x16xf32>
```

要点：

- `A` 和 `B` 都被**广播成 `vector<4x16x8xf32>`**，靠的是 permutation map 里的常量 0。
- reduction 用 `[2]` 指明只缩第 2 维，累加进 `%5`（从 outs 读进来的初始值）。
- `in_bounds` 三个 true：形状整除，不需要 mask。
- 没有 `vector.contract`。

### 形态 B：带 `create_named_contraction`

```mlir
transform.structured.vectorize %0 vector_sizes [4, 16, 8] create_named_contraction : !transform.any_op
```

```text
%0 = vector.transfer_read %arg0[%c0, %c0], %cst {in_bounds = [true, true]} : tensor<4x8xf32>, vector<4x8xf32>
%1 = vector.transfer_read %arg1[%c0_1, %c0_1], %cst_0 {in_bounds = [true, true]} : tensor<8x16xf32>, vector<8x16xf32>
%2 = vector.transfer_read %arg2[%c0_3, %c0_3], %cst_2 {in_bounds = [true, true]} : tensor<4x16xf32>, vector<4x16xf32>
%3 = vector.contract {indexing_maps = [#map, #map1, #map2],
                      iterator_types = ["parallel", "parallel", "reduction"],
                      kind = #vector.kind<add>} %0, %1, %2
     : vector<4x8xf32>, vector<8x16xf32> into vector<4x16xf32>
%4 = vector.transfer_write %3, %arg2[%c0_4, %c0_4] {in_bounds = [true, true]} : vector<4x16xf32>, tensor<4x16xf32>
```

差异是结构性的：

| 维度 | 形态 A（multi_reduction） | 形态 B（contract） |
| --- | --- | --- |
| 输入 vector | 全部广播成 `4x16x8` | 保持 `4x8` / `8x16` |
| reduction 表达 | `vector.multi_reduction [2]` | `iterator_types` 里的 `"reduction"` |
| 累加器 | 作为 reduction 的 init operand | `vector.contract` 的第 3 个 operand |
| 后续降 LLVM | 需 `--lower-vector-multi-reduction` | `--convert-vector-to-llvm` 直接吃 |
| 适合 | 非 matmul 的任意 reduce | 标准 contraction（matmul/batch matmul） |

`create_named_contraction` 的选择不是审美问题：形态 A 的 `vector.multi_reduction` 在本构建里不会被 `--convert-vector-to-llvm` 消化，详见降级一节。

### 不给 vector_sizes 会怎样

`transform.structured.vectorize %0 : !transform.any_op`（无 sizes）按静态 shape 推断。`实测` 对 4×8×16 matmul，payload IR 与 `vector_sizes [4, 16, 8]` 的形态 A **逐行相同**，唯一的 diff 是 transform 脚本里那一行本身：

```text
24c24
<       transform.structured.vectorize %0 : !transform.any_op
---
>       transform.structured.vectorize %0 vector_sizes [4, 16, 8] : !transform.any_op
```

换句话说：小 matmul 的“完整 tile 向量化”不需要显式 sizes。

## 条件：能不能向量化看这条链

判定入口 `vectorizeLinalgOpPrecondition`（`Vectorization.cpp:2273`），顺序大致是：

```text
linalg op
  ├─ 任一 operand 有 0 长维?                          -> reject (2276)
  ├─ vector_sizes 合法性（isValidMaskedInputVector）    -> reject (2283)
  ├─ 动态 shape 且动态判定不过                          -> reject (2287)
  ├─ region 内 op 的操作数/结果类型不是 vector 合法元素类型 -> reject (2299-2312)
  ├─ isElementwise?                                     -> 直接 success (2318)
  ├─ 是 convolution?                                    -> 走 conv 专用判定 (2322)
  ├─ 所有 indexing map 是 projected permutation?        -> 否则 reject (2328)
  └─ reductionPreconditions 通过?                        -> 否则 reject (2332)
```

其中 `isValidMaskedInputVector`（`VectorUtils.cpp:640`）是 masked 路径的核心规则，三条：

1. `vector_sizes` 个数必须等于循环数（644）。
2. `vector_sizes` 不能含动态维（648）。
3. 每一维 `staticSize <= inputSize`（652-661），即**向量长度不能小于迭代域**。

第 3 条就是下面这个报错的来源。

## masked vectorization：`vector_sizes` 大于形状时

把 generic 的输入改成 `tensor<5x8xf32>`，给 `vector_sizes [8, 8]`：

```mlir
%0 = linalg.generic {
    indexing_maps = [#id, #id, #id],
    iterator_types = ["parallel", "parallel"]}
  ins(%A, %B : tensor<5x8xf32>, tensor<5x8xf32>)
  outs(%e : tensor<5x8xf32>) { ... } -> tensor<5x8xf32>
```

```bash
"$MLIR/mlir-opt" --transform-interpreter /tmp/mlir-anatomy/ch16/pad5_ok.mlir
```

```text
%c5 = arith.constant 5 : index
%c8 = arith.constant 8 : index
%2 = vector.create_mask %c5, %c8 : vector<8x8xi1>
%3 = vector.mask %2 { vector.transfer_read %arg0[%c0, %c0], %1 {in_bounds = [true, true]} : tensor<5x8xf32>, vector<8x8xf32> } : vector<8x8xi1> -> vector<8x8xf32>
%5 = vector.mask %2 { vector.transfer_read %arg1[%c0, %c0], %4 {...} } : vector<8x8xi1> -> vector<8x8xf32>
%7 = vector.mask %2 { vector.transfer_read %0[%c0, %c0], %6 {...} } : vector<8x8xi1> -> vector<8x8xf32>
%8 = arith.addf %3, %5 : vector<8x8xf32>
%9 = vector.mask %2 { vector.transfer_write %8, %0[%c0_0, %c0_0] {in_bounds = [true, true]} : vector<8x8xf32>, tensor<5x8xf32> } : vector<8x8xi1> -> tensor<5x8xf32>
```

读法：

- `vector.create_mask %c5, %c8`：第 0 维只到 5，第 1 维全开。
- `vector.mask` 是 region op，把一条 transfer 包进去，mask 作用在 transfer 上。
- 计算 `arith.addf` 在 mask 外，对 8 个 lane 全算；越界 lane 的值无所谓，因为写回被 mask。

对 matmul 做同样的“过量供给”也能看到 mask：`vector_sizes [8, 16, 8]`（M 从 4 抬到 8）时，`实测` 产物是

```text
%1 = vector.create_mask %c4, %c8 : vector<8x8xi1>
%2 = vector.mask %1 { vector.transfer_read %arg0[%c0, %c0], %0 {...} : tensor<4x8xf32>, vector<8x16x8xf32> } : vector<8x8xi1> -> vector<8x16x8xf32>
%9 = vector.create_mask %c4, %c16, %c8 : vector<8x16x8xi1>
%10 = vector.mask %9 { vector.multi_reduction <add>, %8, %7 [2] : vector<8x16x8xf32> to vector<8x16xf32> } : vector<8x16x8xi1> -> vector<8x16xf32>
```

注意 mask 也会包住 `vector.multi_reduction`，不只是 transfer。

把同一份 IR 的 `vector_sizes` 改成 `[4, 8]`（小于 5），`实测` 直接失败：

```text
pad5.mlir:5:8: error: Attempted to vectorize, but failed
  %0 = linalg.generic {
```

没有细节提示，因为失败点在 precondition 里（`isValidMaskedInputVector` 的 `staticSize <= inputSize`）。要遮住 5，向量必须 ≥ 8。

## 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| 目标必须是 LinalgOp / pad / pack / unpack / insert_slice | `vectorizeOpPrecondition:2542` | silenceable failure，pass 继续但不改 IR | `--transform-dialect-check-uses` 或看 op 是否变 |
| 任一 operand 无 0 长维 | `vectorizeLinalgOpPrecondition:2276` | 不向量化 | 打印 shape |
| `vector_sizes` 个数 == 循环数 | `isValidMaskedInputVector:644` | `Attempted to vectorize, but failed` | 数 iterator 维 |
| `vector_sizes` 每维 ≥ 迭代域静态 size | `isValidMaskedInputVector:652` | 同上（无细节） | `tensor<5x8>` 配 `[8,8]`，不是 `[4,8]` |
| region 内元素类型是 vector 合法元素类型 | `Vectorization.cpp:2299` | 不向量化 | 查 index/复杂类型是否进 region |
| 非 elementwise 时 map 必须 projected permutation | `Vectorization.cpp:2328` | 不向量化（如 stencil 类 map） | 看 `indexing_maps` |
| reduction 需过 `reductionPreconditions` | `Vectorization.cpp:2332`（定义 1878） | 不向量化 | 组合/元素类型 |
| `transform.structured.vectorize` 无返回值 | `LinalgTransformOps.td:2666` | parse 报“expected no results”类错误 | 不要写 `%x =` |
| 降级前 transform 脚本模块必须移除 | `mlir-translate` 的 dialect 检查 | `Dialect transform not found` | `--test-transform-dialect-erase-schedule` |

## op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| 搬运 | `vector.transfer_read` / `vector.transfer_write` | tensor/memref 切片 ↔ vector，带 `permutation_map`、`in_bounds`、`mask` | `--convert-vector-to-scf`、`--convert-vector-to-llvm` |
| 逐元素 | 向量版 `arith.addf` / `arith.mulf` / `arith.maximumf` | lane-wise，无跨 lane 依赖 | `--convert-vector-to-llvm` |
| 多维归约 | `vector.multi_reduction` | 指定若干维一次性 reduce，init 是向量 | `--lower-vector-multi-reduction` |
| 张量收缩 | `vector.contract` | `indexing_maps` + `iterator_types` + `kind` 表达 GEMM | `--convert-vector-to-llvm` |
| mask | `vector.create_mask` / `vector.mask` | 生成 i1 向量；region 化地给 op 加谓词 | `--lower-vector-mask` |
| 形状 | `vector.shape_cast` / `vector.transpose` / `vector.broadcast` | 布局重排，无数据移动语义 | `--convert-vector-to-llvm`（部分需额外 lowering） |
| 访存 | `vector.maskedload` / `vector.maskedstore` / `vector.gather` | 带谓词/索引的访存 | `--convert-vector-to-llvm` → `llvm.masked.*` |

## 降到 LLVM：顺序比 pass 列表重要

先把 transform 脚本从 IR 里去掉，再降级。`实测` 完整命令（形态 B）：

```bash
"$MLIR/mlir-opt" --transform-interpreter --test-transform-dialect-erase-schedule \
  --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-vector-to-scf --convert-scf-to-cf --convert-vector-to-llvm \
  --finalize-memref-to-llvm --convert-arith-to-llvm --convert-ub-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/ch16/v2.mlir > vec.ll.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir vec.ll.mlir > vec.ll
"$MLIR/llc" -filetype=obj vec.ll -o vec.o
```

`实测` 结果：

```text
opt exit=0, 1622 lines, residue: 0 vector.transfer / 0 vector.contract
translate exit=0, defines=1
vec.o = 9648 bytes
```

`guided`：本章只验证“能降到 LLVM IR 并生成目标文件”。`.o` 里最终选了哪些 SIMD 指令、是否真的比标量快，取决于 `llc` 的 target/CPU 与 benchmark，本机未测，正文不做结论。

`vec.ll` 里 contract 已经被拆开：64 条 `fmul <8 x float>` + 65 条 `llvm.vector.reduce.fadd.v8f32`。例如：

```text
%806 = call float @llvm.vector.reduce.fadd.v8f32(float 0.000000e+00, <8 x float> %805)
```

同一份代码如果走形态 A（`multi_reduction`），必须插两条：

```bash
"$MLIR/mlir-opt" --transform-interpreter --test-transform-dialect-erase-schedule \
  --one-shot-bufferize='bufferize-function-boundaries' \
  --lower-vector-multi-reduction --convert-vector-to-scf --convert-vector-to-llvm \
  --convert-scf-to-cf --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-ub-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch16/v1.mlir > v1d.ll.mlir
```

`实测`：translate 成功，`v1d.o = 10336 bytes`。注意 `--lower-vector-multi-reduction` 必须在 `--convert-vector-to-llvm` **之前**，而且它会生成 `scf.for`，所以 `--convert-scf-to-cf` 要放在它**之后**——顺序错就报 `Dialect scf not found`。

masked 分支又是另一个顺序（`实测`）：

```bash
"$MLIR/mlir-opt" --transform-interpreter --test-transform-dialect-erase-schedule \
  --one-shot-bufferize='bufferize-function-boundaries' \
  --lower-vector-mask --convert-vector-to-scf --convert-vector-to-llvm \
  --convert-scf-to-cf --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-ub-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch16/pad5_ok.mlir > m.ll.mlir
```

```text
opt exit=0, residue: 0
translate exit=0
m.o = 2224 bytes
vec.ll 中出现: call void @llvm.masked.store.v8f32.p0(<8 x float> %224, ptr align 4 %231, <8 x i1> %227)
```

## 踩雷集锦

1. **找 `--linalg-vectorize`**
   真实后果：本构建不存在；`--help` 里只有 affine/sparse 的 vectorize。
   正确做法：用 `transform.structured.vectorize` + `--transform-interpreter`。

2. **写 `%1 = transform.structured.vectorize ...`**
   真实后果：该 op `results = (outs)`，无返回值，parse 失败。
   正确做法：单独一行调用，后续用同一个 `%0` 句柄（in-place）。

3. **`vector_sizes` 小于迭代域**
   错误写法：`tensor<5x8xf32>` 配 `vector_sizes [4, 8]`。
   真实后果：`error: Attempted to vectorize, but failed`，无进一步说明。
   正确做法：size ≥ 迭代域（`[8, 8]`），让 mask 处理越界。

4. **指望 `--convert-vector-to-llvm` 消化 `vector.multi_reduction`**
   真实后果：IR 里残留 `vector.multi_reduction`，`mlir-translate` 报 `Dialect vector not found`。
   正确做法：先用 `--lower-vector-multi-reduction`（在 vector-to-llvm 之前），或直接 `create_named_contraction`。

5. **`--lower-vector-multi-reduction` 放在 `--convert-scf-to-cf` 之后**
   真实后果：它产生 `scf.for`，而 SCF 已经降完，translate 报 `Dialect scf not found`。
   正确做法：multi-reduction lowering → vector-to-scf → vector-to-llvm → scf-to-cf。

6. **mask 分支直接 `--convert-vector-to-scf`**
   真实后果：`vector.mask` 挡住 transfer 的 SCF 化，产物里留 3 个 `vector.mask` + transfer（退出码仍是 0）。
   正确做法：`--lower-vector-mask` 放在 `--convert-vector-to-scf` 之前（顺序反过来就残留）。

7. **忘了 transform 脚本还在 IR 里**
   真实后果：`mlir-translate` 报 `Dialect transform not found for custom op 'transform.named_sequence'`。
   正确做法：加 `--test-transform-dialect-erase-schedule`（本构建实测可用），或在 pipeline 里显式移除。

8. **`ub.poison` 没换成 LLVM**
   真实后果：`transfer_read` 的 padding 值是 `ub.poison`，translate 报 `Dialect ub not found`。
   正确做法：加 `--convert-ub-to-llvm`。

9. **用退出码判断降级成功**
   真实后果：多个错误组合下 `mlir-opt` 仍 exit 0，但产物含非法 op。
   正确做法：`grep -c 'vector\.\|ub\.poison\|scf\.'` 应为 0，再跑 translate。

## 动手练习

1. **两种形态并排看**
   同一份 `matmul.mlir`，分别跑形态 A/B，用 `diff` 对比；把 `transfer_read` 的 vector 类型列成表。

2. **触发 mask**
   把 generic 的 shape 改成 `tensor<5x8xf32>`，分别用 `[8,8]` 与 `[4,8]`，记录成功/失败；再用 `[8,16]` 看 mask 的第 2 维。

3. **把某一维调大 / 调小**
   对 matmul 分别用 `[4, 16, 8]`、`[8, 16, 8]`、`[4, 8, 8]`。前两个成功，第三个失败——用 `isValidMaskedInputVector` 的 `staticSize <= inputSize` 解释为什么：`8 ≥ 4` 合法（并触发 mask），`8 < 16` 非法。

4. **把 contract 降到 `.o`**
   跑完整的形态 B 命令，检查 `grep -c 'llvm.vector.reduce.fadd' vec.ll`，再用 `llvm-objdump -d vec.o | head` 看有没有向量指令（`实测` 中 `.o` 为 9648 字节）。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
cd /tmp/mlir-anatomy/ch16
grep -c "llvm.vector.reduce.fadd" v2.ll     # 实测 65
stat -c %s v2.o                             # 实测 9648
```

## 本章重点整理

- **linalg 向量化只有 transform 入口**：`transform.structured.vectorize`，本构建无独立 pass。
- **该 op 无返回值**，in-place 改写；`create_named_contraction` 是 unit attr。
- **两种产物**：广播 + `vector.multi_reduction`，或保持原形 + `vector.contract`。
- **`vector_sizes` 必须 ≥ 迭代域**，否则直接 `Attempted to vectorize, but failed`；大于时自动生成 `create_mask` + `vector.mask`。
- **判定链**：0 长维 → sizes 合法 → 元素类型 → elementwise 短路 → projected permutation → reduction 前置条件。
- **降级顺序是契约**：multi-reduction lowering → vector-to-scf → vector-to-llvm → scf-to-cf。
- **mask 分支要 `--lower-vector-mask` 先跑**，否则 mask 挡住 transfer 的 SCF 化。
- **退出码不代表产物干净**：用 grep 残留学 confirm。

## 自我检核

- [ ] 能说出为什么本构建没有 `--linalg-vectorize`
- [ ] 能写出 `transform.structured.vectorize` 的两种调用形式
- [ ] 能解释 `vector<4x16x8xf32>` 是怎么从 `A[4x8]` 广播来的
- [ ] 能对比 `vector.multi_reduction` 与 `vector.contract` 的结构
- [ ] 能说出 `vector_sizes` 小于迭代域时的报错原文
- [ ] 能解释 `vector.create_mask %c5, %c8` 的两个操作数
- [ ] 能排出正确的 vector → LLVM 降级顺序
- [ ] 知道用 grep 残留而不是退出码验收

## 延伸阅读

- **[MLIR 源码：`Vectorization.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp)**
  - **读哪里**：`vectorizeLinalgOpPrecondition:2273`、`vectorizeAsLinalgGeneric:1483`、`reductionPreconditions:1878`、`vectorizeOpPrecondition:2542`。
  - **学什么**：判定链的每一环，以及 region 内 op 怎么被克隆成向量版。
  - **和本章关联**：所有“为什么不向量化”的答案在这里。

- **[MLIR 源码：`VectorUtils.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Vector/Utils/VectorUtils.cpp)**
  - **读哪里**：`isValidMaskedInputVector:640`。
  - **学什么**：三条 sizes 规则，尤其是 `staticSize <= inputSize`。
  - **和本章关联**：`[4,8]` 对 `tensor<5x8>` 失败的直接原因。

- **[MLIR 源码：`LinalgTransformOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.td)**
  - **读哪里**：`VectorizeOp:2621`，arguments 2658-2664，`results = (outs)` 2666，assembly format 2678。
  - **学什么**：`vector_sizes` / `create_named_contraction` / `vectorize_nd_extract` 的真实语义。
  - **和本章关联**：入口签名与“无返回值”契约。

- **[MLIR 源码：`VectorOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td)**
  - **读哪里**：`contract:49`、`multi_reduction:337`、`transfer_read:1334`、`create_mask:2768`、`mask:2821`。
  - **学什么**：`indexing_maps` + `iterator_types` + `kind` 的 contract 语义。
  - **和本章关联**：两种产物形态的定义。

- **[MLIR 官方文档：Vector Dialect](https://mlir.llvm.org/docs/Dialects/Vector/)**
  - **读哪里**：`vector.transfer_read/write` 的 `permutation_map`、`in_bounds`、mask 三节。
  - **学什么**：transfer 字段的完整语义表。
  - **和本章关联**：下一章展开 transfer。

---

向量化把迭代空间压成 lane，但产物仍是高层 vector op。下一章把这些 vector op 落到循环和内存：`linalg` 在 tensor 上是值语义，必须先 bufferize，才能谈三个 loop 出口。

→ [Ch 17 linalg-to-loops：buffer 语义与三个出口](./17-linalg-to-loops.md)
