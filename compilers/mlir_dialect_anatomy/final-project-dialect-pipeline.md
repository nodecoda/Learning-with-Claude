# Final Project：一条可跑的 tensor→linalg→loops/vector→llvm 方言流水线

> **目标**：从一份手写 MLIR 出发，独立跑通 `tensor → linalg → memref → scf/cf → llvm → LLVM IR → .o`，并能为每一步说出“输入契约、输出契约、验证点”。学完本章，你拿到任何一段 tensor 语义的 linalg IR，都能判断它能不能走这条链、会在哪一步断、断了怎么查。
>
> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。本章所有 `实测` 均来自该构建，未编造 PTX/benchmark。

## 为什么需要这个？

单章解剖回答“这个方言守什么”。真实工程问题却是“这条链为什么断了”。断点通常不在你正在看的那一步，而在两三层之前：tensor 语义没 bufferize 就降循环、vector 分支忘了把 `transfer` 落成循环、memref 的动态 stride 没展开就 translate。每一层都合法，组合起来才暴露。

这个 final 把全课 70% 的概念压进一条可复现流水线，并且故意保留两条分支：

- **基线**：`matmul + relu(generic)`，tensor → linalg → loops → LLVM。已在 spec 3.2 实测，本章重跑。
- **vectorize 分支**：`64³ matmul` tile `[4,16,8]` → `vector.contract` → LLVM。按 spec 7 的链路，本章重跑并补上三个翻译前必需的收尾 pass。

基线让你看到“最小可交付”，分支让你看到“性能路径的额外契约”。两条都跑通，你才算真的拥有这条流水线。

## 先建立直觉：五层契约接力

```text
 e2e.mlir
   |  tensor semantics: linalg.matmul + linalg.generic(relu)
   v
+------------------------------------------------------+
| linalg on tensors                                    |
|  契约: DPS (ins/outs), tensor 值语义                  |
|  验证: 2 个 linalg op, 0 个 memref                    |
+------------------------------------------------------+
   |  one-shot-bufferize='bufferize-function-boundaries'
   v
+------------------------------------------------------+
| linalg on memrefs + memref.alloc                     |
|  契约: 函数参数变 memref descriptor, 有别名/生命周期   |
|  验证: 0 个 to_buffer, 0 个 tensor.*                  |
+------------------------------------------------------+
   |  convert-linalg-to-loops -> convert-scf-to-cf
   v
+------------------------------------------------------+
| scf.for / cf.br                                      |
|  契约: 显式循环、iter_args/block args                 |
|  验证: 5 层 scf.for（3 matmul + 2 relu）              |
+------------------------------------------------------+
   |  finalize-memref-to-llvm + arith/func/cf -> llvm
   v
+------------------------------------------------------+
| LLVM dialect                                         |
|  契约: descriptor 5 字段 ABI, !llvm.ptr               |
|  验证: llvm.func 签名 = ptr + 2×i64 + 2×(i64,i64)     |
+------------------------------------------------------+
   |  mlir-translate --mlir-to-llvmir -> llc
   v
 e2e.ll -> e2e.o
```

每一层的“出口”都是下一层的“入口契约”。这条链上任何一步少跑，错误都不会在原地爆，而是在 `mlir-translate` 或 verifier 里以残留 op 的形式出现。

## 目录结构与输入 IR

### 目录结构

实验目录固定在 `/tmp/mlir-anatomy/final/`，与前面章节隔离：

```text
/tmp/mlir-anatomy/final/
├── e2e.mlir / buf.mlir / loops.mlir / e2e.ll.mlir / e2e.ll / e2e.o
├── base.mlir / vec_transform.mlir / tile_vec.mlir / vec.mlir
├── vec.clean.mlir / vec.ll.mlir / vec.ll / vec.o
└── dynamic.mlir / dynamic.ll.mlir / dynamic.ll / dynamic.o
```

### 完整输入 IR

`e2e.mlir`（17 行，可直接复制）：

```mlir
#map = affine_map<(d0, d1) -> (d0, d1)>

func.func @matmul_relu(%A: tensor<64x64xf32>, %B: tensor<64x64xf32>,
                       %C: tensor<64x64xf32>) -> tensor<64x64xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<64x64xf32>, tensor<64x64xf32>)
                     outs(%C : tensor<64x64xf32>) -> tensor<64x64xf32>
  %empty = tensor.empty() : tensor<64x64xf32>
  %1 = linalg.generic {indexing_maps = [#map, #map],
                       iterator_types = ["parallel", "parallel"]}
       ins(%0 : tensor<64x64xf32>) outs(%empty : tensor<64x64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %c0 = arith.constant 0.0 : f32
    %max = arith.maximumf %in, %c0 : f32
    linalg.yield %max : f32
  } -> tensor<64x64xf32>
  return %1 : tensor<64x64xf32>
}
```

两个关键设计：matmul 用 `%C` 作 `outs`（原地累加，bufferize 后直接写 `%arg2`）；relu 用 `tensor.empty`（bufferize 后得到独立 `memref.alloc`）。relu 写成 generic 是为了看到 DPS body 的最小形态。

解析验证：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
cd /tmp/mlir-anatomy/final
"$MLIR/mlir-opt" e2e.mlir > /dev/null
echo "parse exit=$?"
```

```text
parse exit=0
```

## 基线：六步命令与逐步验证

### Step 0：建立实验目录

```bash
mkdir -p /tmp/mlir-anatomy/final && cd /tmp/mlir-anatomy/final
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
```

### Step 1：one-shot bufferize

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  e2e.mlir > buf.mlir
```

`bufferize-function-boundaries` 是关键：没有它，函数参数会留下 `bufferization.to_buffer`，整条链在 translate 阶段才炸。

```text
func.func @matmul_relu(%arg0: memref<64x64xf32, strided<[?, ?], offset: ?>>, ...)
    -> memref<64x64xf32> {
  linalg.matmul ins(%arg0, %arg1 : ...) outs(%arg2 : ...)
  %alloc = memref.alloc() alignment = 64 : memref<64x64xf32>
  linalg.generic {...} outs(%alloc : ...) {...}
  return %alloc : memref<64x64xf32>
}
```

验证点（用命令自证）：

```bash
grep -c "to_buffer" buf.mlir
grep -c "tensor\." buf.mlir
grep -c "memref.alloc" buf.mlir
```

```text
0
0
1
```

三个 0/1 合起来说明：边界已 bufferize、没有 tensor 残留、relu 的输出确实分配了。

### Step 2：linalg → loops

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops e2e.mlir > loops.mlir
```

实测 `loops.mlir` 的关键结构（为可读性把 SSA 名重写为 `%i/%j/%k`，结构、步长、op 未改）：

```text
scf.for %i = 0 to 64 step 1 { scf.for %j = 0 to 64 step 1 { scf.for %k = 0 to 64 step 1 {
  %0 = memref.load %arg0[%i, %k] : ...
  %1 = memref.load %arg1[%k, %j] : ...
  %2 = memref.load %arg2[%i, %j] : ...
  %3 = arith.mulf %0, %1 : f32
  %4 = arith.addf %2, %3 : f32
  memref.store %4, %arg2[%i, %j] : ...
}}}
%alloc = memref.alloc() alignment = 64 : memref<64x64xf32>
scf.for %i = 0 to 64 step 1 { scf.for %j = 0 to 64 step 1 {
  %0 = memref.load %arg2[%i, %j] : ...
  %1 = arith.maximumf %0, %cst : f32
  memref.store %1, %alloc[%i, %j] : ...
}}
```

验证点：

```bash
grep -c "scf.for" loops.mlir
grep -c "linalg\." loops.mlir
grep -c "memref.load" loops.mlir
```

```text
5
0
4
```

5 层循环 = matmul 的 i/j/k 三层 + relu 的 i/j 两层。`linalg.` 计数为 0，说明结构化计算已经全部展开。

### Step 3：降到 LLVM dialect

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops --convert-scf-to-cf --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts e2e.mlir > e2e.ll.mlir
```

实测签名（这是本章最重要的 ABI 证据）：

```text
llvm.func @malloc(i64) -> !llvm.ptr
llvm.func @matmul_relu(%arg0: !llvm.ptr, %arg1: !llvm.ptr,
                       %arg2: i64, %arg3: i64, %arg4: i64, %arg5: i64, %arg6: i64,
                       %arg7: !llvm.ptr, ...,
                       %arg14: !llvm.ptr, ...)
    -> !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
```

memref descriptor 有 5 个字段：allocated ptr、aligned ptr、offset、sizes、strides。作为函数参数时嵌套数组被拍平：rank-2 的每个 memref 变 7 个标量（1+1+1+2+2），3 个参数 × 7 = 21，正好是 `%arg0..%arg20`；返回值则用 5 字段 struct 打包。

验证点：

```bash
grep -c "llvm.func" e2e.ll.mlir
grep -c "llvm.load" e2e.ll.mlir
grep -c "llvm.store" e2e.ll.mlir
grep -cE "memref\.|scf\.|linalg\.|tensor\." e2e.ll.mlir
```

```text
2
4
2
0
```

前三个计数对应：`malloc` + 主函数、4 次 load、2 次 store。最后一个 0 是“没有高层方言残留”的硬门槛。

### Step 4：translate 成 LLVM IR

```bash
"$MLIR/mlir-translate" --mlir-to-llvmir e2e.ll.mlir > e2e.ll
```

实测输出头部：

```text
; ModuleID = 'LLVMDialectModule'
declare ptr @malloc(i64)
define { ptr, ptr, i64, [2 x i64], [2 x i64] } @matmul_relu(
    ptr %0, ptr %1, i64 %2, ..., i64 %20) {
  %22 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } poison, ptr %14, 0
  ...
```

验证点：

```bash
wc -l e2e.ll
grep -c "^define" e2e.ll
grep -c "insertvalue" e2e.ll
```

```text
169
1
28
```

`169` 行、1 个 `define`、28 条 `insertvalue`。这些 insertvalue 在拼装/拆解 memref descriptor，数量与函数边界的 3 个入参和 1 个返回值相关。

### Step 5：llc 出目标文件

```bash
"$MLIR/llc" -filetype=obj e2e.ll -o e2e.o
ls -l e2e.o && file e2e.o
```

```text
-rw-rw-r-- 1 ubuntu ubuntu 1376 Nov 28 17:23 e2e.o
e2e.o: ELF 64-bit LSB relocatable, x86-64, version 1 (SYSV), not stripped
```

1376 字节不含 benchmark 含义，只证明“能出合法 ELF”。Step 1–5 的命令可以按顺序直接串成一条链，不需要中间文件。

## 每步契约变化表

| 步骤 | 输入方言 | 输出方言 | 关键契约 | 失败信号 | 验证命令 |
|---|---|---|---|---|---|
| parse | 文本 | tensor/linalg | DPS 的 `ins`/`outs` 数量与类型 | verifier 报 operand/result 不匹配 | `mlir-opt e2e.mlir` |
| bufferize | tensor | memref | 函数边界可 bufferize、无别名冲突 | 残留 `to_buffer` | `grep -c to_buffer` |
| loops | linalg | scf/memref | linalg op 已在 memref 上 | `expected add/mul op in the body` | `grep -c scf.for` |
| scf→cf | scf | cf | 循环已结构化退出 | 残留 `scf.for` | `grep -c scf.` |
| finalize memref | memref | llvm | descriptor 5 字段可展开 | 残留 `memref.subview` | `grep -c memref.` |
| arith/func/cf→llvm | arith/func/cf | llvm | 调用约定、类型转换合法 | 残留 `arith.`/`func.` | `grep -c llvm.func` |
| reconcile | 混合 | llvm | unrealized cast 可消 | `builtin.unrealized_conversion_cast` 残留 | `grep -c unrealized` |
| translate | llvm dialect | LLVM IR | 只含 translator 认识的方言 | `Dialect 'x' not found` | `mlir-translate` |
| llc | LLVM IR | ELF | 目标三元组/数据布局合法 | llc 报 invalid type/layout | `file e2e.o` |

## vectorize 分支：64³ matmul 的 tile → contract → LLVM

基线证明“能跑”，分支证明“能按性能意图跑”。两者共享 bufferize 之后的降级段，但 vector 分支多了 transform 调度和三个收尾 pass。

### 输入与调度脚本

`base.mlir`：

```mlir
func.func @matmul(%A: tensor<64x64xf32>, %B: tensor<64x64xf32>,
                  %C: tensor<64x64xf32>) -> tensor<64x64xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<64x64xf32>, tensor<64x64xf32>)
                     outs(%C : tensor<64x64xf32>) -> tensor<64x64xf32>
  return %0 : tensor<64x64xf32>
}
```

`vec_transform.mlir`：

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

两个签名细节：`tile_using_for` 返回 1 个 tiled op + 3 个 loop（所以 4 个 `!transform.any_op`）；本版本的 `vectorize` 无返回值，不能写 `%v = ...`。

拼接并运行：

```bash
cat base.mlir vec_transform.mlir > tile_vec.mlir
"$MLIR/mlir-opt" --transform-interpreter tile_vec.mlir > vec.mlir
```

`vec.mlir` 里的核心片段（实测；SSA 名做了可读性重写，op 与形状未改）：

```text
scf.for %i = 0 to 64 step 4 { scf.for %j = 0 to 64 step 16 { scf.for %k = 0 to 64 step 8 {
  %a = tensor.extract_slice %arg0[%i, %k] [4, 8] [1, 1] : ...
  %b = tensor.extract_slice %arg1[%k, %j] [8, 16] [1, 1] : ...
  %c = tensor.extract_slice %arg2[%i, %j] [4, 16] [1, 1] : ...
  %6 = vector.contract {indexing_maps = [#map, #map1, #map2],
        iterator_types = ["parallel", "parallel", "reduction"],
        kind = #vector.kind<add>} %3, %4, %5
        : vector<4x8xf32>, vector<8x16xf32> into vector<4x16xf32>
  %7 = vector.transfer_write %6, %c[...] {...} : ...
}}}
```

验证点：

```bash
grep -c "vector.contract" vec.mlir
grep -c "vector.transfer_read" vec.mlir
grep -c "vector.transfer_write" vec.mlir
```

```text
1
3
1
```

一个 contract 吃掉 `4x8 · 8x16 -> 4x16`，三个 transfer_read 对应 A/B/C 切片，一个 transfer_write 写回。没有 `vector.multi_reduction`，说明 `create_named_contraction` 生效。

### 去掉 transform schedule

`vec.mlir` 还带着 transform module；translator 不认识 `transform.named_sequence`。先删调度：

```bash
"$MLIR/mlir-opt" --transform-interpreter --test-transform-dialect-erase-schedule \
  vec.mlir > vec.clean.mlir
```

验证点：`grep -c "transform.named_sequence" vec.clean.mlir` 为 0，`grep -c "vector.contract"` 为 1。

### 降到 LLVM（真实命令与三个额外 pass）

spec 7.2 的命令是起点，但本构建需要补 `--convert-ub-to-llvm`、`--expand-strided-metadata`、`--lower-affine`，否则 translate 会卡在 `ub.poison`、`memref.subview`、`affine.apply`：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-vector-to-scf --convert-scf-to-cf --convert-vector-to-llvm \
  --convert-ub-to-llvm --expand-strided-metadata --lower-affine \
  --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm \
  --convert-cf-to-llvm --reconcile-unrealized-casts vec.clean.mlir > vec.ll.mlir
```

实测计数：

```bash
grep -c "vector.contract" vec.ll.mlir            # 0
grep -c "llvm.intr.vector.reduce.fadd" vec.ll.mlir # 64
grep -cE "memref\.|tensor\.|vector\.transfer|ub\.|affine\." vec.ll.mlir # 0
```

64 条 `llvm.intr.vector.reduce.fadd`，每个 tile 的 K=8 归约一条；`vector.contract` 和所有 `transfer` 都消失。翻译并编译：

```bash
"$MLIR/mlir-translate" --mlir-to-llvmir vec.ll.mlir > vec.ll
"$MLIR/llc" -filetype=obj vec.ll -o vec.o
wc -l vec.ll
ls -l vec.o
```

```text
1056 vec.ll
-rw-rw-r-- 1 ubuntu ubuntu 10056 Nov 28 17:24 vec.o
```

LLVM IR 调用形态（实测）：`%634 = call float @llvm.vector.reduce.fadd.v8f32(float 0.000000e+00, <8 x float> %633)`。`vec.ll` 里该符号出现 65 次（1 个 declare + 64 个 call）。

两条分支的产物是 1376 B 与 10056 B；大小差异不是性能结论，只是 vector IR 展开后指令更多。

## 扩展任务

### E1：把 relu 换成 named op（基线已含 relu）

把 generic 换成 `linalg.elementwise <relu>`，其余命令不变；验证点仍是 5 层 `scf.for`、1 个 `memref.alloc`。结论：DPS body 形态不影响 bufferize/loops 契约，只要 `outs` 还在。

### E2：动态 shape（实测通过）

把 `e2e.mlir` 的三个参数改成 `tensor<?x?xf32>`，relu 的 `tensor.empty` 用 `tensor.dim` 取尺寸：

```mlir
func.func @matmul_relu_dyn(%A: tensor<?x?xf32>, %B: tensor<?x?xf32>,
                           %C: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0 = linalg.matmul ins(%A, %B : tensor<?x?xf32>, tensor<?x?xf32>)
                     outs(%C : tensor<?x?xf32>) -> tensor<?x?xf32>
  %d0 = tensor.dim %0, %c0 : tensor<?x?xf32>
  %d1 = tensor.dim %0, %c1 : tensor<?x?xf32>
  %empty = tensor.empty(%d0, %d1) : tensor<?x?xf32>
  // relu body 与基线相同
}
```

用同一组命令跑（最后加 `dynamic.mlir`）：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops --convert-scf-to-cf --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts dynamic.mlir > dynamic.ll.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir dynamic.ll.mlir > dynamic.ll
"$MLIR/llc" -filetype=obj dynamic.ll -o dynamic.o
```

实测：

```text
181 dynamic.ll
-rw-rw-r-- 1 ubuntu ubuntu 1424 Nov 28 17:25 dynamic.o
```

验证点：函数签名里 `i64` 的 size/stride 来自运行时，不再是常量；`memref.dim` 在 bufferize 后消失；`llc` 仍能出 ELF。

### E3：vectorize 分支（实测通过）

已在上一节完整给出。练习：把 `tile_sizes` 改成 `[8, 16, 8]`，观察 contract 的 M 维变化；改成 `[5, 16, 8]`，观察 `in_bounds` 是否仍全 true。

### E4：接 TOSA 前端（guided）

把 Ch38 的 `tosa.add` 接到这条流水线：

```bash
"$MLIR/mlir-opt" --pass-pipeline='builtin.module(func.func(tosa-to-linalg))' add.mlir \
  | "$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops --convert-scf-to-cf --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts
```

本机未把 TOSA 前端到 `.o` 的全链作为一条命令验证，标 `guided`。预期与基线同构；注意两个坑：pass 必须嵌在 `func.func`，conv 必须走 named。

## 全链路契约表

| 层 | 进入时必须成立 | 离开时保证 | 违反的典型报错 |
|---|---|---|---|
| tensor/linalg | DPS 的 `ins`/`outs` 数量匹配 | 值语义，可 bufferize | `expected ... operands` |
| bufferize | 函数边界允许 bufferize | 无 `to_buffer`，memref 有 alloc | `Dialect 'bufferization' not found` |
| loops | linalg op 在 memref 上 | 结构化循环 + 标量 load/store | `expected add/mul op in the body` |
| scf→cf | 循环可降为分支 | `cf.br`/`cf.cond_br` | 残留 `scf.for` |
| memref→llvm | descriptor 布局可展开 | 5 字段 struct | 残留 `memref.subview` |
| func/arith/cf→llvm | 调用约定与类型合法 | 纯 LLVM dialect | 残留 `func.func` |
| reconcile | cast 两端都可降 | 0 个 unrealized cast | `LLVM Translation failed for ... unrealized_conversion_cast` |
| translate | 只含已注册方言 | 合法 LLVM IR | `Dialect 'x' not found` |
| llc | IR 通过 LLVM verifier | ELF 目标文件 | `invalid type` / layout 错误 |

## 失败排查表

| 症状 | 真实报错/现象 | 根因 | 修法 |
|---|---|---|---|
| translate 报 `bufferization` 方言不存在 | `Dialect 'bufferization' not found for custom op 'bufferization.to_buffer'` | bufferize 没加 `bufferize-function-boundaries` | 加上该选项，或显式处理函数边界 |
| translate 报 `unrealized_conversion_cast` | `LLVM Translation failed for operation: builtin.unrealized_conversion_cast` | 少了 `--reconcile-unrealized-casts` | 链尾补该 pass |
| 跳 bufferize 直接降循环 | `error: expected add/mul op in the body` | `linalg.matmul` 还在 tensor 上，loops 转换要求 memref | 先 one-shot-bufferize |
| vector 分支 translate 报 `memref.subview` | `Dialect 'memref' not found for custom op 'memref.subview'` | `vector-to-scf` 产生的 subview 没展开 | 加 `--expand-strided-metadata` 再 finalize |
| vector 分支 translate 报 `affine.apply` | `Dialect 'affine' not found for custom op 'affine.apply'` | 展开 stride 后留下 affine | 加 `--lower-affine` |
| vector 分支 translate 报 `ub.poison` | `Dialect 'ub' not found for custom op 'ub.poison'` | `vector-to-llvm` 引入 UB dialect | 加 `--convert-ub-to-llvm` |
| translate 报 `transform.named_sequence` | `Dialect 'transform' not found` | transform 调度脚本还在 module 里 | 先 `--test-transform-dialect-erase-schedule` |
| `llc` 报类型错误 | `invalid type` / 不支持的结构 | LLVM dialect 没降干净，或数据布局不匹配 | 先检查 `grep -cE "memref\.\|scf\."` 是否为 0 |

排查顺序固定：**先看残留 op 的方言，再看是哪个 pass 应该消它，最后才怀疑源码。** 不要从报错行倒推整条链。

## 全课回顾表

| 方言 | 核心契约 | 出口 | 一句话 |
|---|---|---|---|
| `tensor` | 值语义、rank/shape、DPS 的 `outs` | bufferize | 不可变值，所有“写”都是产出新值 |
| `memref` | 地址 + strided layout + memory space | `finalize-memref-to-llvm` | 一旦有地址，别名和生命周期就是你的责任 |
| `linalg` | 迭代空间 + indexing maps + DPS | loops / vector / tiling | 用 map 描述“算什么”，不描述“怎么循环” |
| `vector` | 定长/可伸缩向量、mask、transfer | `convert-vector-to-llvm` | 寄存器级并行，边界靠 mask，搬运靠 transfer |
| `scf` | 结构化控制流、`iter_args`、`forall` | `convert-scf-to-cf` | 有 region 的循环，降级前最后的结构信息 |
| `cf` / `func` | 基本块、分支、调用约定 | `convert-cf-to-llvm` / `convert-func-to-llvm` | 结构化控制流拆平后的骨架 |
| `llvm` | opaque pointer、descriptor ABI、GEP | `mlir-translate` | 唯一能出门的方言，ABI 在这里定死 |
| `gpu` | grid/block/thread、warp、shared memory | NVVM/ROCDL/SPIRV | 并行映射层；PTX/SASS 本机未验证 |
| `affine` | AffineMap/IntegerSet、依赖 | `lower-affine` | 仿射约束换优化能力，降级后信息消失 |
| `transform` | payload vs schedule、handle | `transform-interpreter` | 元层调度，不改变 payload 语义 |
| `tosa` | 算子规范、tensor+quant、静态 zero point | `tosa-to-linalg(-named)` | 图级契约层，先降到 linalg 再谈优化 |

## 清理与复现

```bash
rm -rf /tmp/mlir-anatomy/final && mkdir -p /tmp/mlir-anatomy/final
cd /tmp/mlir-anatomy/final
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
# 写入 e2e.mlir / base.mlir / vec_transform.mlir / dynamic.mlir，按上文逐条执行
```

只读自检：

```bash
printf "lines="; wc -l < e2e.ll.mlir
printf "residual="; grep -cE "memref\.|scf\.|linalg\.|tensor\." e2e.ll.mlir
printf "reduce="; grep -c "vector.reduce.fadd" vec.ll
ls -l e2e.o vec.o dynamic.o | awk '{print $5, $9}'
```

```text
lines=160
residual=0
reduce=65
1376 e2e.o
10056 vec.o
1424 dynamic.o
```

## 自我检核

- [ ] 能默写基线五步命令，并解释每一步消掉哪种方言
- [ ] 能说出 `bufferize-function-boundaries` 不跑时 translate 的具体报错
- [ ] 能解释 memref descriptor 的 5 个字段与 `llvm.insertvalue` 的对应
- [ ] 能解释为什么 `convert-linalg-to-loops` 必须在 bufferize 之后
- [ ] 能复现 vector 分支，并说出 `vector-to-scf` 为什么不能省
- [ ] 能列出 vector 分支比基线多出的四个收尾 pass
- [ ] 能用残留 op 计数判断链断在哪一层
- [ ] 能给动态 shape 版本跑通并指出 size/stride 的来源
- [ ] 能画出 tensor→memref→scf→llvm 的契约接力图

## 延伸阅读

- **`mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp`**
  读哪里：`SubViewOpLowering`（1743）、`populateFinalizeMemRefToLLVMConversionPatterns`（2085）。
  学什么：descriptor 字段布局与 subview 的 offset/stride 计算；对应 Step 3 的 ABI 证据。

- **`mlir/lib/Target/LLVMIR/ModuleTranslation.cpp`**
  读哪里：`translateModuleToLLVMIR` 与 `convertOperation`。
  学什么：哪些 LLVM dialect op 有 translator，哪些必须先在 MLIR 里降掉；对应 Step 4 的失败边界。

- **`mlir/test/Conversion/VectorToLLVM/` 与 `mlir/docs/Bufferization.md`**
  读哪里：前者的 contract/reduction 用例，后者的 conflict/copy insertion。
  学什么：`vector.contract` 如何变 `vector.reduce.fadd`，以及边界 bufferize 为什么是显式选择。

---
→ [上一章：陌生方言解剖：以 TOSA 为例](./38-anatomy-of-unknown-dialect.md)
→ [返回课程地图](./README.md)
