# Ch 24 mask、scalable、gather/scatter：谓词化与变长向量

> **目标**：把 `vector.mask` 读成“lane 级谓词容器”，把 `vector.maskedload/store` 读成“带 passthru 的访存”，把 `vector.gather/scatter` 读成“先算指针向量再访存”。学完本章，你能写出三种 mask 形态并预测 LLVM 产物；能解释 `vector<[4]xf32>` 如何变成 `<vscale x 4 x float>`；能指出 `--lower-vector-mask` 到底降什么、不降什么。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

向量化的尾块、分支、间接索引，最后都会落到同一组问题：哪些 lane 参与、不参与的 lane 取什么值、地址怎么算。`vector.mask` 和 masked 访存就是这三件事的契约面。

- 为什么 `vector.mask` 里的 `vector.reduction` 会变成 `llvm.intr.vp.reduce.fadd`，而不是普通 `reduce.fadd`？
- `maskedload` 的 passthru 和 `transfer_read` 的 padding 是同一个东西吗？
- 为什么 `vector.gather` 在 LLVM 层先出现一个 `vector<8x!llvm.ptr>`？
- `--lower-vector-mask` 跑完为什么有时 `vector.mask` 还在？

一句话：**mask 不是分支，是每个 lane 的谓词；scalable 不是动态 shape，是 vscale 倍数的编译期类型。**

## 先建立直觉：mask 是 lane 级谓词，passthru 是未选中 lane 的值

```text
 lane:     0  1  2  3  4  5  6  7
 mask:     1  1  0  0  0  0  0  0
 src:      1  2  3  4  5  6  7  8
           │  │  ╳  ╳  ╳  ╳  ╳  ╳
           ▼  ▼  ┌───────────────┐
 result:   1  2  │-1 -1 -1 -1 -1 -1│  ← passthru
                 └───────────────┘
```

三条规则：

- mask 为 1 的 lane 访问内存或执行运算；
- mask 为 0 的 lane 不访问内存，read 取 passthru，write 保持内存旧值；
- mask 为 0 时索引可以是越界的；mask 为 1 时越界是 UB。

`vector.mask` 是同一语义的“容器版”：它包住一个实现 `MaskableOpInterface` 的 op，并用 region 的 `vector.yield` 把结果交出来。区别是 `vector.mask` 不一定访问内存，它可以谓词化 reduction、contract、outerproduct。

## vector.mask 的 region 契约

最小例子：把一条 1-D reduction 谓词化。

```mlir
func.func @mask_reduce(%v: vector<8xf32>, %mask: vector<8xi1>) -> f32 {
  %0 = vector.mask %mask { vector.reduction <add>, %v : vector<8xf32> into f32 }
      : vector<8xi1> -> f32
  return %0 : f32
}
```

`实测`：`--convert-vector-to-llvm` 直接把它变成 VP intrinsic，向量长度作为第四个参数。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --convert-vector-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/ch24/mask_reduce.mlir
```

```text
llvm.func @mask_reduce(%arg0: vector<8xf32>, %arg1: vector<8xi1>) -> f32 {
  %0 = llvm.mlir.constant(0.000000e+00 : f32) : f32
  %1 = llvm.mlir.constant(8 : i32) : i32
  %2 = "llvm.intr.vp.reduce.fadd"(%0, %arg0, %arg1, %1) : (f32, vector<8xf32>, vector<8xi1>, i32) -> f32
  llvm.return %2 : f32
}
```

`源码依据`：masked reduction 的转换在 `ConvertVectorToLLVM.cpp:1029`（`VectorMaskOpConversionBase<vector::ReductionOp>`）；非 masked 的 reduction 走 `ConvertVectorToLLVM.cpp:853` 的普通 `reduce.*`。

### --lower-vector-mask 的产物：先把 mask 从 region 里搬出来

`--lower-vector-mask` 的名字容易误解。它做的是把 `vector.mask` 里**有副作用的**访存 op 拆成带 mask 操作数的原 op，而不是把所有 mask 结构消掉。实测一个没有 passthru 的 `transfer_read`：

```mlir
%0 = vector.mask %mask {
  %1 = vector.transfer_read %src[%c0], %f0 : memref<16xf32>, vector<8xf32>
  vector.yield %1 : vector<8xf32>
} : vector<8xi1> -> vector<8xf32>
```

```bash
"$MLIR/mlir-opt" --lower-vector-mask /tmp/mlir-anatomy/ch24/mask_nopt.mlir
```

```text
%0 = vector.transfer_read %arg0[%c0], %cst, %arg1 {in_bounds = [true]} : memref<16xf32>, vector<8xf32>
```

`实测`：`vector.mask` 消失，mask 变成 `transfer_read` 的第三个操作数，`in_bounds` 被规范化成 `[true]`（`foldTransferInBoundsAttribute`，`VectorOps.cpp:5540`，静态推出 `0+8 <= 16`，与 mask 无关）。

但同一个 pattern 对带 passthru 的 `transfer_read` 会**主动放弃**：

```bash
"$MLIR/mlir-opt" --lower-vector-mask --convert-vector-to-scf --convert-scf-to-cf --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts /tmp/mlir-anatomy/ch24/mask_transfer.mlir > /tmp/mlir-anatomy/ch24/mask_transfer.ll.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir /tmp/mlir-anatomy/ch24/mask_transfer.ll.mlir
```

```text
mask_transfer.ll.mlir:14:11: error: Dialect `vector' not found for custom op 'vector.mask'
```

`实测`：`--lower-vector-mask` 对带 passthru 的 `transfer_read` 只把 `in_bounds` 改成 `[true]`，`vector.mask` 原样留下；后续 pass 都成功退出，直到 `mlir-translate` 才报 `Dialect 'vector' not found`。

`源码依据`：`MaskedTransferReadOpPattern` 在 `LowerVectorMask.cpp:209`，拒绝 passthru 的分支在 `LowerVectorMask.cpp:219-221`，注释写明“passthru 是 vector，而 transfer_read 的 padding 是标量”。`--lower-vector-mask` 的 pass 定义在 `Passes.td:38`，主体是 `populateVectorMaskLoweringPatternsForSideEffectingOps`（`LowerVectorMask.cpp:304-306`：transfer_read、transfer_write、gather）加 `MaskOp` canonicalization。

`create_mask`/`constant_mask` 的展开不在这里：`populateVectorMaskOpLoweringPatterns` 是在 `--convert-vector-to-llvm` 里注册的（`ConvertVectorToLLVMPass.cpp:76`）。实测两条命令：

```bash
"$MLIR/mlir-opt" --lower-vector-mask /tmp/mlir-anatomy/ch24/cmask.mlir | grep constant_mask
"$MLIR/mlir-opt" --convert-vector-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts /tmp/mlir-anatomy/ch24/cmask.mlir | grep constant
```

`实测`：`--lower-vector-mask` 跑完仍是 `%0 = vector.constant_mask [4] : vector<8xi1>`；走 `--convert-vector-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts` 才得到 `llvm.mlir.constant(dense<[true, true, true, true, false, false, false, false]> : vector<8xi1>)`。

### 什么 op 能被 vector.mask 包住

只有实现 `MaskableOpInterface` 的 op。本构建的 vector 方言里，`contract`、`reduction`、`multi_reduction`、`outerproduct`、`transfer_read`、`transfer_write` 声明了这个接口（`VectorOps.td` 中各 op 的 traits）。`arith` 的 elementwise op 没有，所以照抄官方文档里 `vector.mask { arith.divsi ... }` 的例子会被 verifier 拒绝：

```bash
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch24/mask_div.mlir
```

```text
mask_div.mlir:2:8: error: 'vector.mask' op expects a MaskableOpInterface within the mask region
```

`源码依据`：`MaskOp::verify` 在 `VectorOps.cpp:8302`，这条报错在 `VectorOps.cpp:8327`；文档里的 `arith.divsi` 例子在 `VectorOps.td:2869`，与当前 verifier 不一致。

### contract 的 mask 是迭代空间 mask

这是本章最容易错的一条：`vector.contract` 的 mask 形状不是结果形状 `vector<4x16xi1>`，而是**完整迭代空间** `vector<4x16x8xi1>`（m×n×k）。

```text
error: 'vector.mask' op expects a 'vector<4x16x8xi1>' mask for the maskable operation
```

改成 `vector<4x16x8xi1>` 后还会撞第二条：contract 不支持 passthru。

```text
error: 'vector.mask' op doesn't expect a passthru argument for this maskable operation
```

正确写法是不带 passthru，acc 单独作为 contract 的操作数。`实测`：

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts /tmp/mlir-anatomy/ch24/mask_contract3.mlir | grep -E 'vp.reduce|extractvalue'
```

降到 LLVM 后 mask 被按 `(m,n)` 切片，k 维 mask 直接作为 VP reduction 的第三个参数（`llvm.intr.vp.reduce.fadd(%acc, %vec, %mask, %vl)`）。这就是 mask 必须是三维的原因：reduction 维 `k` 也要有独立谓词，才能逐项屏蔽乘积。

## maskedload/maskedstore：passthru 是值

`vector.maskedload` 和 `vector.maskedstore` 是“连续访存 + mask”的专用 op，不需要 `vector.mask` 包裹。passthru 与 `transfer_read` 的 padding 语义相同（未选中 lane 的取值），区别在类型：passthru 是 vector，padding 是标量元素。

```mlir
func.func @masked_copy(%src: memref<8xf32>, %dst: memref<8xf32>,
                       %mask: vector<8xi1>) {
  %c0 = arith.constant 0 : index
  %pt = arith.constant dense<-1.0> : vector<8xf32>
  %v = vector.maskedload %src[%c0], %mask, %pt
      : memref<8xf32>, vector<8xi1>, vector<8xf32> into vector<8xf32>
  vector.maskedstore %dst[%c0], %mask, %v
      : memref<8xf32>, vector<8xi1>, vector<8xf32>
  return
}
```

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts /tmp/mlir-anatomy/ch24/masked_rw.mlir | grep -E 'masked.load|masked.store|dense<-1'
```

`实测`：LLVM 层就是两个 intrinsic，passthru 作为第三个参数。

```text
%13 = llvm.mlir.constant(dense<-1.000000e+00> : vector<8xf32>) : vector<8xf32>
%16 = llvm.intr.masked.load(%15, %arg10, %13), alignment(4) : (!llvm.ptr, vector<8xi1>, vector<8xf32>) -> vector<8xf32>
...
llvm.intr.masked.store(%16, %18, %arg10), alignment(4) : vector<8xf32>, vector<8xi1> into !llvm.ptr
```

`源码依据`：`maskedload` 定义在 `VectorOps.td:2010`，`maskedstore` 在 `VectorOps.td:2113`；LLVM 转换的公共函数 `replaceLoadOrStoreOp` 在 `ConvertVectorToLLVM.cpp:200`。

### 运行时验证 passthru

目标是否把 `llvm.intr.masked.load/store` 选成单条指令由后端决定，也可能标量化；语义不变，仍然可验证。构造 8 个源值、前两个 lane 选中、passthru 为 -1：

```bash
"$MLIR/mlir-opt" --convert-vector-to-scf --convert-scf-to-cf \
  --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm --convert-ub-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch24/mask_run.mlir \
  > /tmp/mlir-anatomy/ch24/mask_run.ll.mlir
"$MLIR/mlir-runner" /tmp/mlir-anatomy/ch24/mask_run.ll.mlir -e main \
  --entry-point-result=void \
  -shared-libs=/home/ubuntu/llvm/builds/pr-ctpop/lib/libmlir_runner_utils.so,/home/ubuntu/llvm/builds/pr-ctpop/lib/libmlir_c_runner_utils.so
```

```text
( 1, 2, -1, -1, -1, -1, -1, -1 )
( 1, 2, 0, 0, 0, 0, 0, 0 )
```

`实测`：第一行是 `maskedload` 的结果，未选中 lane 全是 -1；第二行是 `maskedstore` 之后再读回 dst，只有前两个 lane 被写，其余保持 0。

| lane 状态 | maskedload | maskedstore |
|---|---|---|
| mask=1，索引在界内 | 读 `base[i]` | 写 `base[i] = value` |
| mask=0 | 取 `pass_thru[i]` | 不写，内存保持旧值 |
| mask=1，索引越界 | UB | UB |
| mask=0，索引越界 | 合法，不访问 | 合法，不访问 |

`源码依据`：语义说明在 `VectorOps.td:2025-2039`；result shape 必须等于 mask shape 的检查在 `VectorOps.cpp:6493`。

## gather/scatter：base+indices 先变成指针向量

`vector.gather` 的索引只作用于 base 的**最内维**；`offsets` 是前缀，`indices` 是 lane 内的偏移。

```mlir
func.func @gather_scatter(%base: memref<16xf32>, %dst: memref<16xf32>,
                          %idx: vector<8xi32>, %mask: vector<8xi1>) {
  %c0 = arith.constant 0 : index
  %pt = arith.constant dense<0.0> : vector<8xf32>
  %v = vector.gather %base[%c0][%idx], %mask, %pt
      : memref<16xf32>, vector<8xi32>, vector<8xi1>, vector<8xf32> into vector<8xf32>
  vector.scatter %dst[%c0][%idx], %mask, %v
      : memref<16xf32>, vector<8xi32>, vector<8xi1>, vector<8xf32>
  return
}
```

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts /tmp/mlir-anatomy/ch24/gather_scatter.mlir | grep -E 'getelementptr|masked.gather|masked.scatter'
```

`实测`：LLVM 层是两个 GEP——先用标量 offset 得到基指针，再用 `vector<8xi32>` 得到 `vector<8x!llvm.ptr>`，最后是 masked gather/scatter。

```text
%15 = llvm.getelementptr %14[%12] : (!llvm.ptr, i64) -> !llvm.ptr, f32
%16 = llvm.getelementptr %15[%arg10] : (!llvm.ptr, vector<8xi32>) -> vector<8x!llvm.ptr>, f32
%17 = llvm.intr.masked.gather(%16, %arg11, %13), alignment(4) : (vector<8x!llvm.ptr>, vector<8xi1>, vector<8xf32>) -> vector<8xf32>
...
%20 = llvm.getelementptr %19[%arg10] : (!llvm.ptr, vector<8xi32>) -> vector<8x!llvm.ptr>, f32
llvm.intr.masked.scatter(%17, %20, %arg11), alignment(4) : vector<8xf32>, vector<8xi1> into vector<8x!llvm.ptr>
```

gather 的语义可以直接读成：

```text
result[i] = mask[i] ? base[offset + indices[i]] : pass_thru[i]
```

`源码依据`：`GatherOp` 在 `VectorOps.td:2199`，`ScatterOp` 在 `VectorOps.td:2309`；gather 的 result 维必须等于 indices 维，检查在 `VectorOps.cpp:6630`。

### 运行时验证间接寻址

base 填 0..15，索引取 `[15, 0, 7, 3, 1, 2, 4, 5]`，mask 全真，passthru 为 -1：

```bash
"$MLIR/mlir-opt" --convert-vector-to-scf --convert-scf-to-cf \
  --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm --convert-ub-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch24/gather_run.mlir \
  > /tmp/mlir-anatomy/ch24/gather_run.ll.mlir
"$MLIR/mlir-runner" /tmp/mlir-anatomy/ch24/gather_run.ll.mlir -e main \
  --entry-point-result=void \
  -shared-libs=/home/ubuntu/llvm/builds/pr-ctpop/lib/libmlir_runner_utils.so,/home/ubuntu/llvm/builds/pr-ctpop/lib/libmlir_c_runner_utils.so
```

```text
( 15, 0, 7, 3, 1, 2, 4, 5 )
( 0, 1, 2, 3, 4, 5, 0, 7, 0, 0, 0, 0, 0, 0, 0, 15 )
```

`实测`：第一行是 gather 结果，正好是 base 对应索引的值；第二行是 scatter 后的 dst，15 写到 lane 15、0 写到 lane 0，其余保持 0。

gather/scatter 的三条硬契约：

- `indices` 的 shape 必须等于结果 shape（`VectorOps.cpp:6630`）；
- 索引只变化最内维，外维由 `offsets` 固定；
- scatter 出现重复索引是 UB（`VectorOps.td:2342` 附近说明）。

### expandload/compressstore

`vector.expandload` 把连续内存读成选中 lane，`vector.compressstore` 只写选中 lane。两者分别降到 `llvm.intr.masked.expandload` / `llvm.intr.masked.compressstore`（`VectorOps.td:2400`、`VectorOps.td:2494`）。命令与 maskedload 同链路，输入换成 `/tmp/mlir-anatomy/ch24/expand_compress.mlir` 即可复现。

## scalable：`vector<[4]xf32>` 到 `<vscale x 4 x float>`

方括号是类型的一部分：`vector<[4]xf32>` 表示“至少 4 lane，实际 lane 数是 `vscale * 4`”。先确认 parse 与 translate：

```mlir
func.func @vadd_scalable(%a: vector<[4]xf32>, %b: vector<[4]xf32>) -> vector<[4]xf32> {
  %0 = arith.addf %a, %b : vector<[4]xf32>
  return %0 : vector<[4]xf32>
}
```

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/ch24/scalable.mlir > /tmp/mlir-anatomy/ch24/scalable.ll.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir /tmp/mlir-anatomy/ch24/scalable.ll.mlir
```

```text
define <vscale x 4 x float> @vadd_scalable(<vscale x 4 x float> %0, <vscale x 4 x float> %1) {
  %3 = fadd <vscale x 4 x float> %0, %1
  ret <vscale x 4 x float> %3
}
```

`实测`：类型一一对应，没有运行期长度字段。`vscale` 由 target 决定：对 128-bit 基准类型，SVE 上 `vscale = VL/128`（1–16，即 128–2048 bit），RVV 上由 VLEN 决定。

### scalable transfer 的 lowering

带 mask 的 scalable `transfer_read` 会生成 `stepvector` 计算 lane 索引，再和用户 mask 相与：

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts /tmp/mlir-anatomy/ch24/scalable_transfer.mlir > /tmp/mlir-anatomy/ch24/scalable_transfer.ll.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir /tmp/mlir-anatomy/ch24/scalable_transfer.ll.mlir | grep -E 'stepvector|masked.load|icmp slt'
```

```text
%13 = call <vscale x 4 x i32> @llvm.stepvector.nxv4i32()
%14 = call i64 @llvm.smin.i64(i64 %12, i64 2147483647)
...
%18 = icmp slt <vscale x 4 x i32> %13, %17
%19 = and <vscale x 4 x i1> %18, %5
%22 = call <vscale x 4 x float> @llvm.masked.load.nxv4f32.p0(ptr align 4 %21, <vscale x 4 x i1> %19, <vscale x 4 x float> zeroinitializer)
```

`实测`：`vector<[4]xf32>` 的 transfer 直接过 `--convert-vector-to-llvm` 即可，不需要 `--convert-vector-to-scf`（Ch22 已给出这条结论）。

### AArch64 SVE 代码生成（只到汇编）

本机 `llc` 注册了 AArch64 目标，可以验证真实指令选择；运行仍需 SVE 硬件，标 `guided`。

```bash
"$MLIR/mlir-translate" --mlir-to-llvmir /tmp/mlir-anatomy/ch24/scalable_transfer.ll.mlir \
  > /tmp/mlir-anatomy/ch24/scalable_transfer.ll
"$MLIR/llc" -mtriple=aarch64-unknown-linux-gnu -mattr=+sve -O2 -filetype=asm \
  /tmp/mlir-anatomy/ch24/scalable_transfer.ll -o /tmp/mlir-anatomy/ch24/scalable_transfer.s
```

```text
index	z0.s, #0, #1
cmp	x3, x8
csel	x8, x3, x8, lt
mov	z1.s, w8
cmpgt	p1.s, p0/z, z1.s, z0.s
ld1w	{ z0.s }, p1/z, [x1]
```

`实测`：`index` 生成 lane 索引，`cmpgt` 生成谓词 `p1`，`ld1w` 是带谓词的 SVE 连续 load。注意这是**代码生成**验证，不是执行验证。

gather 在 SVE 上也有原生寻址形式：

```bash
"$MLIR/mlir-translate" --mlir-to-llvmir /tmp/mlir-anatomy/ch24/gather_scatter.ll.mlir > /tmp/mlir-anatomy/ch24/gather_scatter.ll
"$MLIR/llc" -mtriple=aarch64-unknown-linux-gnu -mattr=+sve -O2 -filetype=asm /tmp/mlir-anatomy/ch24/gather_scatter.ll -o /tmp/mlir-anatomy/ch24/gather_scatter.s
```

```text
ld1w	{ z3.s }, p1/z, [x1, z0.s, sxtw #2]
st1w	{ z3.s }, p1, [x6, z0.s, sxtw #2]
```

`实测`：`vector.gather/scatter` 的 vector GEP 被选中成带 vector offset 的 `ld1w/st1w`，不是标量循环。

`guided`：真实执行需要 SVE 硬件或 QEMU：

```bash
# 需要 aarch64 工具链与 SVE 机器；本机未验证
"$MLIR/mlir-translate" --mlir-to-llvmir scalable_transfer.ll.mlir > scalable_transfer.ll
"$MLIR/llc" -mtriple=aarch64-unknown-linux-gnu -mattr=+sve -filetype=obj scalable_transfer.ll -o scalable_transfer.o
# 预期：在 SVE 机器上运行后，mask=0 lane 得到 passthru 0.0
```

RVV 路径同理，把 triple 换成 `riscv64-unknown-linux-gnu`、`-mattr=+v`；本机未跑，标 `guided`。

## 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| mask 是非 0-rank 的 i1 vector | ODS `VectorOfNonZeroRankOf<[I1]>`（`VectorOps.td:2882`） | `operand #0 must be vector of 1-bit ... but got 'vector<i1>'` | 写 `vector<i1>` 即触发 |
| region 恰好一个可 mask 的 op | `MaskOp::verify`（`VectorOps.cpp:8310`） | `expects only one operation to mask` | 放两个 `arith.addf` |
| region 内 op 实现 `MaskableOpInterface` | `VectorOps.cpp:8327` | `expects a MaskableOpInterface within the mask region` | 包 `arith.divsi` |
| yield 操作数 = mask 结果 | `VectorOps.cpp:8335-8339` | `expects all the results ... to match` | 改 yield 值 |
| mask 形状 = maskable op 的期望 mask | `VectorOps.cpp:8349` | `expects a 'vector<4x16x8xi1>' mask` | 给 contract 传 2-D mask |
| 只有部分 op 支持 passthru | `VectorOps.cpp:8362-8363` | `doesn't expect a passthru argument` | 给 contract 加 passthru |
| maskedload 结果形状 = mask 形状 | `MaskedLoadOp::verify`（`VectorOps.cpp:6493`） | `expected result shape to match mask shape` | mask 用 `vector<4xi1>` |
| gather 结果 shape = indices shape | `GatherOp::verify`（`VectorOps.cpp:6630`） | `expected result dim to match indices dim` | indices 用 `vector<4xi32>` |
| base 的 stride 非负 | `VectorOps.cpp:6485` 等 | `memref strides must be non-negative` | 传负 stride 的 subview |
| `--lower-vector-mask` 只拆副作用 op | `LowerVectorMask.cpp:304-306` | 带 passthru 的 mask 留下，translate 失败 | 跑完 grep `vector.mask` |
| maskedload 的 passthru 类型 = 结果类型 | `MaskedLoadOp::verify`（`VectorOps.cpp:6494-6495`） | `expected pass_thru of same type as result type` | passthru 用 `vector<4xf32>` |

## op 语义族表

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 谓词容器 | `vector.mask` | 包住一个 MaskableOpInterface op，yield 其结果 | 尾块 reduction、masked contract |
| 连续掩码访存 | `vector.maskedload` / `vector.maskedstore` | base+indices+mask+passthru，连续 lane | 尾块 load/store、边界 copy |
| mask 生成 | `vector.constant_mask` / `vector.create_mask` | 生成前 N lane 为 true 的 mask | 尾块循环、动态边界 |
| 间接访存 | `vector.gather` / `vector.scatter` | base+offsets+indices+mask+passthru | embedding lookup、稀疏索引、排序 |
| 压缩/扩展 | `vector.expandload` / `vector.compressstore` | 按 mask 压缩或扩展连续 lane | 流压缩、过滤后写回 |
| 变长向量 | `vector<[N]xT>` | lane 数 = `vscale * N` | SVE/RVV 可伸缩内核 |

## 踩雷集锦

1. **以为 `vector.mask` 能包任意 op**：`arith.divsi`/`arith.addf` 在本构建都不实现 `MaskableOpInterface`，会报 `expects a MaskableOpInterface within the mask region`。正确做法：只包 vector 方言里声明了该接口的 op，或改用 maskedload/select 手工表达。
2. **给 `transfer_read` 的 `vector.mask` 加 passthru**：`--lower-vector-mask` 会主动放弃，`vector.mask` 留到 `mlir-translate` 才报 `Dialect 'vector' not found`。正确做法：不带 passthru，或直接用 `vector.maskedload`。
3. **把 contract 的 mask 写成结果形状**：必须写迭代空间 `vector<4x16x8xi1>`，否则报 `expects a 'vector<4x16x8xi1>' mask`。原因：reduction 维 k 也需要谓词。
4. **给 contract 的 mask 加 passthru**：报 `doesn't expect a passthru argument for this maskable operation`。contract 自己已有 acc，passthru 语义重复。
5. **mask 形状与 maskedload 结果不一致**：`vector<4xi1>` 配 `vector<8xf32>` 会报 `expected result shape to match mask shape`。mask 必须逐 lane 对应。
6. **gather 的 indices shape 与结果不一致**：`vector<4xi32>` 配 `vector<8xf32>` 会报 `expected result dim to match indices dim`。indices 必须与结果同 shape。
7. **以为 `--lower-vector-mask` 会展开 `constant_mask`**：它不会；`vector.constant_mask [4]` 原样留下。正确做法：交给 `--convert-vector-to-llvm`，或手工写 `arith.constant dense<[true,...]>`。
8. **scatter 用重复索引**：语义是 UB，verifier 不查。正确做法：保证索引唯一，或先做冲突检测。
9. **对 scalable transfer 先跑 `--convert-vector-to-scf`**：该 pass 对 scalable transfer 是 no-op；直接走 `--convert-vector-to-llvm`。

## 动手练习

1. **改 passthru 看运行时**：把 `mask_run.mlir` 的 passthru 从 -1 改成 7.5，重跑 `mlir-runner`，确认第一行未选中 lane 变成 7.5，第二行不变（maskedstore 不读 passthru）。
2. **换 mask 密度**：先把 `mask_run.mlir` 的 dst 初始值改成 9.0，再把 mask 改成 `[true,false,true,false,true,false,true,false]`。预测两行输出后再跑，解释为什么 dst 的奇数 lane 仍是 9.0。
3. **gather 越界索引**：把 `gather_run.mlir` 的某个索引改成 16（越界）但把对应 mask 设为 false，确认运行不崩且该 lane 取 passthru；再把 mask 设为 true，说明为什么这是 UB 而不是可捕获错误。
4. **scalable mask 的常量折叠**：把 `scalable_transfer.mlir` 的 mask 参数换成一个 `arith.constant dense<false> : vector<[4]xi1>`，重新跑 `--convert-vector-to-llvm`。预期整个 `transfer_read` 折叠成 `llvm.mlir.constant(dense<0.0>)`，`stepvector` 与 `masked.load` 都消失；解释为什么全 false 时不需要 lane 索引。

## 本章重点整理

- **`vector.mask` 是 region 容器**：一个 mask i1 vector、恰好一个 MaskableOpInterface op、一个 `vector.yield`。
- **masked reduction 落到 VP intrinsic**：`llvm.intr.vp.reduce.fadd` 的第四个参数是向量长度。
- **`--lower-vector-mask` 只拆副作用 op**：transfer_read/write、gather；`constant_mask` 的展开在 `--convert-vector-to-llvm`。
- **passthru 是值不是分支**：maskedload 未选中 lane 取 passthru，maskedstore 未选中 lane 保持旧值。
- **gather/scatter 先算指针向量**：标量 GEP + vector GEP → `vector<8x!llvm.ptr>` → masked gather/scatter。
- **contract 的 mask 是迭代空间 mask**：`vector<4x16x8xi1>`，lowering 时按 `(m,n)` 切片。
- **scalable 是类型不是运行时长度**：`vector<[4]xf32>` → `<vscale x 4 x float>`，SVE 上由 `vscale` 决定实际 lane 数。
- **本机只验证到汇编**：SVE/RVV 的真实执行标 `guided`，不伪造运行结果。

## 自我检核

- [ ] 能说出 `vector.mask` region 的三条结构契约
- [ ] 能列出本构建里可被 mask 的 vector op
- [ ] 能解释 `vector.maskedload` 与 `transfer_read` padding 的差异
- [ ] 能预测 `maskedload/store` 的 LLVM intrinsic 形态
- [ ] 能解释 gather 为什么要先产生 `vector<8x!llvm.ptr>`
- [ ] 知道 contract 的 mask 形状是 `m×n×k`
- [ ] 能把 `vector<[4]xf32>` 追到 `<vscale x 4 x float>`
- [ ] 知道 `--lower-vector-mask` 不展开 `constant_mask`

## 延伸阅读

- **[MLIR 官方文档：Vector Dialect](https://mlir.llvm.org/docs/Dialects/Vector/)**
  - **读哪里**：`vector.mask`、`vector.maskedload/store`、`vector.gather/scatter`、scalable vector types。
  - **学什么**：mask 的官方语义、passthru 规则、scalable 类型写法。
  - **和本章的关联**：本章的契约表是这份文档的可执行版。

- **[MLIR 源码：`VectorOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td)**
  - **读哪里**：`Vector_MaskedLoadOp:2010`、`Vector_MaskedStoreOp:2113`、`Vector_GatherOp:2199`、`Vector_ScatterOp:2309`、`Vector_MaskOp:2821`。
  - **学什么**：ODS 操作数、mask 约束、assembly format。
  - **和本章的关联**：所有“字段/契约”条目的源头。

- **[MLIR 源码：`VectorOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Vector/IR/VectorOps.cpp)**
  - **读哪里**：`MaskOp::verify:8302`、`MaskedLoadOp::verify:6472`、`GatherOp::verify:6608`。
  - **学什么**：哪些 mask 约束真的被检查，报错文本对应哪一行。
  - **和本章的关联**：踩雷集锦里的真实报错都能在这里定位。

- **[MLIR 源码：`LowerVectorMask.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Vector/Transforms/LowerVectorMask.cpp)**
  - **读哪里**：`MaskedTransferReadOpPattern:209`、passthru 拒绝分支 `219-221`、pass 注册 `304-306`。
  - **学什么**：`--lower-vector-mask` 的真实边界。
  - **和本章的关联**：解释“为什么 mask 有时还留着”。

- **[LLVM LangRef：Scalable Vector Types](https://llvm.org/docs/LangRef.html#scalable-vector-types)**
  - **读哪里**：`<vscale x N x T>`、`llvm.vscale`、`llvm.stepvector`。
  - **学什么**：vscale 的运行时语义与 target 相关性。
  - **和本章的关联**：`vector<[4]xf32>` 最终落到 `<vscale x 4 x float>` 的依据。

---

mask 解决了“哪些 lane 算”，scalable 解决了“有多少 lane”。下一章把这三类 vector op 放进同一条 lowering 流水线，比较 SCF / LLVM / GPU 三条出口的消费关系。

→ [Ch 25 vector 的三条出口：SCF、LLVM、GPU](./25-vector-lowering-paths.md)
