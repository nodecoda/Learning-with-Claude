# Ch 34 完整案例：linalg.matmul → block/thread → NVVM

> **目标**：能把一个 64×64×64 的 `linalg.matmul` 从 tensor 语义一路降到 `llvm.func` + `nvvm.maxntid`，并给出每一步的 IR 形状变化；能解释 4×4 个 block、每个 block 16×16 个 thread 是如何在 IR 里出现、如何变成 `known_block_size` 和 `nvvm.maxntid`；能复现本链条的三个真实卡点，并给出最小可复现 IR。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

> **证据**：`实测` 为本次会话命令与输出；`源码依据` 为已核对行号；PTX/SASS 与真实 GPU 执行标 `guided`。本构建未注册 NVPTX target，`gpu-module-to-binary` 不可用，所以 in-tree 链条止于 device LLVM IR；其后端段的替代验证见 [Ch 33](./33-gpu-lowering.md) 补充实测。

## 为什么需要这个？

Ch31–33 把每个环节单独拆开了：`gpu.launch` 的语义、warp 原语、三条目标路径。但真实工程里失败通常不在单个 pass，而在**交接处**：

- 顺序不同，kernel 里会多出 `memref.copy`，直接卡死 NVVM 转换；
- `scf.forall` 的 `mapping` 属性很好看，但 `--convert-parallel-loops-to-gpu` 不认它；
- tile 尺寸写成表达式时，outlining 无法证明常量，`nvvm.maxntid` 就消失。

## 先建立直觉：同一份计算的四次形状变化

```text
 linalg.matmul 64x64x64（tensor）
        │  bufferize
        ▼
 linalg.matmul on memref<64x64xf32, strided<[?,?], offset:?>>
        │  tile_using_forall num_threads [4,4,0]
        ▼
 scf.forall (4,4)                    ← 一个迭代 = 一个 block
   subview 16x64 / 64x16 / 16x16
        │  tile_using_forall num_threads [16,16,0]
        ▼
   scf.forall (16,16)                ← 一个迭代 = 一个 thread
     subview 1x64 / 64x1 / 1x1
        │  convert-linalg-to-loops
        ▼
     scf.for k = 0..64  （每线程算 1 个输出）
        │  forall→parallel → gpu-map → convert-parallel
        ▼
 gpu.launch blocks(4,4,1) threads(16,16,1)
        │  canonicalize → outlining → nvvm
        ▼
 llvm.func @matmul_kernel ... {nvvm.kernel, nvvm.maxntid = [16,16,1]}
```

几何账先算清：`4 × 16 = 64`，所以 block 覆盖整个 M/N；每个 block 有 `16 × 16 = 256` 个线程；每个线程负责 1 个输出元素，沿 K 做 64 次乘加。总 block 数 16。

## 逐步 lowering：从 tensor 到 nvvm

### 步骤 0：输入与 transform 脚本

`实测` 输入 `/tmp/mlir-anatomy/ch34/mm2_tf.mlir`：

```mlir
module attributes {transform.with_named_sequence} {
  func.func @matmul(%A: tensor<64x64xf32>, %B: tensor<64x64xf32>, %C: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %0 = linalg.matmul ins(%A, %B : tensor<64x64xf32>, tensor<64x64xf32>)
                       outs(%C : tensor<64x64xf32>) -> tensor<64x64xf32>
    return %0 : tensor<64x64xf32>
  }
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %m = transform.structured.match ops{["linalg.matmul"]} in %root
       : (!transform.any_op) -> !transform.any_op
    %t1, %f1 = transform.structured.tile_using_forall %m num_threads [4, 4, 0]
       : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    %m2 = transform.structured.match ops{["linalg.matmul"]} in %root
       : (!transform.any_op) -> !transform.any_op
    %t2, %f2 = transform.structured.tile_using_forall %m2 num_threads [16, 16, 0]
       : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

三个语法点：`tile_using_forall` 的 `mapping` 若要用，必须写成 `(mapping = [...])` 而不是 attr-dict（strict properties）；`num_threads` 的第三个 0 表示 K 维不切；`num_threads [16,16,0]` 作用在 16×16 的 tile 上，得到的是 **1×1 的叶子 matmul**，不是 16×16。

`源码依据`：`TileUsingForallOp` 在 `LinalgTransformOps.td:2418`，返回两个 handle（tiled op + forall）。

### 步骤 1：先 bufferize，再 tile

`实测`：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
cd /tmp/mlir-anatomy/ch34
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' mm2_tf.mlir > mm2_buf.mlir
```

```text
  func.func @matmul(%arg0: memref<64x64xf32, strided<[?, ?], offset: ?>>, %arg1: ..., %arg2: ...) -> memref<64x64xf32, strided<[?, ?], offset: ?>> {
    linalg.matmul ins(%arg0, %arg1 : memref<64x64xf32, ...>, memref<64x64xf32, ...>) outs(%arg2 : memref<64x64xf32, ...>)
    return %arg2 : memref<64x64xf32, strided<[?, ?], offset: ?>>
```

为什么强调“先”？如果先在 tensor 上 tile，`scf.forall` 会带 `shared_outs` 与 `tensor.parallel_insert_slice`。bufferize 后 MLIR 会补一个 `memref.copy` 把 tile 结果写回输出。这个 copy 一旦进 kernel，NVVM 转换就报：

```text
error: 'llvm.call' op 'memrefCopy' does not reference a symbol in the current scope
```

`实测` 最小复现（15 行，见本章“卡点 A”）。反过来，先 bufferize 再 tile，`scf.forall` 直接操作 memref，没有 `shared_outs`，也就没有 copy。

代价是 tiling 只看 memref 语义；对 pure op 没有损失。

### 步骤 2：两级 tile → 嵌套 scf.forall

`实测`：

```bash
"$MLIR/mlir-opt" --transform-interpreter mm2_buf.mlir > mm2_forall.mlir
```

```text
    scf.forall (%arg3, %arg4) in (4, 4) {
      %subview = memref.subview %arg0[%2, 0] [16, 64] [1, 1] : ... to memref<16x64xf32, ...>
      %subview_0 = memref.subview %arg1[0, %3] [64, 16] [1, 1] : ... to memref<64x16xf32, ...>
      %subview_1 = memref.subview %arg2[%4, %5] [16, 16] [1, 1] : ... to memref<16x16xf32, ...>
      scf.forall (%arg5, %arg6) in (16, 16) {
        %subview_2 = memref.subview %subview[%arg5, 0] [1, 64] [1, 1] : ... to memref<1x64xf32, ...>
        %subview_3 = memref.subview %subview_0[0, %arg6] [64, 1] [1, 1] : ... to memref<64x1xf32, ...>
        %subview_4 = memref.subview %subview_1[%arg5, %arg6] [1, 1] [1, 1] : ... to memref<1x1xf32, ...>
        linalg.matmul ins(%subview_2, %subview_3 : ...) outs(%subview_4 : ...)
      }
    }
```

三个可验证的量：

| 层级 | forall 上界 | tile 形状 | 说明 |
| --- | --- | --- | --- |
| block 层 | `(4,4)` | 16×64 / 64×16 / 16×16 | 每个 block 负责 16×16 输出 |
| thread 层 | `(16,16)` | 1×64 / 64×1 / 1×1 | 每个 thread 负责 1 个输出 |
| K 维 | 未切 | 64 | 后面变成 `scf.for` |

`affine.apply #map` 就是 `i * 16 + j * 16` 的线性化，暂时还是表达式。

### 步骤 3：linalg → loops

`实测`：

```bash
"$MLIR/mlir-opt" --convert-linalg-to-loops mm2_forall.mlir > mm2_loops.mlir
```

```text
      scf.forall (%arg3, %arg4) in (4, 4) {
        ...
        scf.forall (%arg5, %arg6) in (16, 16) {
          ...
          scf.for %arg7 = %c0 to %c64 step %c1 {
            %v0 = memref.load %subview_2[%c0, %arg7] : memref<1x64xf32, ...>
            %v1 = memref.load %subview_3[%arg7, %c0] : memref<64x1xf32, ...>
            %v2 = memref.load %subview_4[%c0, %c0] : memref<1x1xf32, ...>
            %mul = arith.mulf %v0, %v1 : f32
            %acc = arith.addf %v2, %mul : f32
            memref.store %acc, %subview_4[%c0, %c0] : memref<1x1xf32, ...>
          }
        }
      }
```

leaf tile 是 1×1，M/N 的 `scf.for` 被折掉（`0..1`），只剩 K 循环：每个线程一个标量累加。

### 步骤 4：mapping 与 gpu.launch

先踩一个真实的坑。`scf.forall` 的 `mapping = [#gpu.block<x>, #gpu.thread<y>]` 是 `DeviceMappingAttr`，而 `--convert-parallel-loops-to-gpu` 读的是旧的 `#gpu.loop_dim_map`：

`源码依据`：`SCFToGPU.cpp:411` 用 `getDiscardableAttrOfType<ArrayAttr>("mapping")` 取属性，随后按 `#gpu.loop_dim_map` 的 processor 解析；`ForallToParallel.cpp:54` 只是把 `mapping` 原样搬到 `scf.parallel`。

`实测`：带 `#gpu.block<x>` 的 `scf.parallel` 跑 `--convert-parallel-loops-to-gpu`，退出码 0、无诊断、`gpu.launch` 数量为 **0**。这是最危险的一类失败：静默不转换。

可用路径是让 `--gpu-map-parallel-loops` 重新标注（`ParallelLoopMapper.cpp:31` 的属性名，`:130` 跳过已有 mapping，`:168` 的 pass）：

```bash
"$MLIR/mlir-opt" --scf-forall-to-parallel mm2_loops.mlir \
  | "$MLIR/mlir-opt" --gpu-map-parallel-loops --convert-parallel-loops-to-gpu \
  > mm2_launch.mlir
```

```text
    gpu.launch blocks(%arg3, %arg4, %arg5) in (%arg9 = %0, %arg10 = %1, %arg11 = %c1_5) threads(%arg6, %arg7, %arg8) in (%arg12 = %2, %arg13 = %3, %arg14 = %c1_5) {
```

映射规则：外层 `scf.parallel`（4×4）→ block x/y；内层（16×16）→ thread x/y；第三维都是 1。此时 blocks/threads 仍是 `affine.apply` 的结果，不是常量。

### 步骤 5：canonicalize 是必需项

`实测` 对照：

```bash
"$MLIR/mlir-opt" --canonicalize mm2_launch.mlir > mm2_launch_c.mlir
```

```text
    gpu.launch blocks(%arg3, %arg4, %arg5) in (%arg9 = %c4, %arg10 = %c4, %arg11 = %c1) threads(%arg6, %arg7, %arg8) in (%arg12 = %c16, %arg13 = %c16, %arg14 = %c1) {
```

不做这一步，outlining 看到的是 `%2`、`%3`（affine 表达式），`maybeConstantDimsAttr` 无法证明常量，于是：

```text
llvm.func @matmul_kernel(...) attributes {gpu.kernel, nvvm.kernel}
```

没有 `known_block_size`，也没有 `nvvm.maxntid`。做了之后才是：

```text
attributes {gpu.kernel, gpu.known_block_size = array<i32: 16, 16, 1>, gpu.known_grid_size = array<i32: 4, 4, 1>, nvvm.kernel, nvvm.maxntid = array<i32: 16, 16, 1>}
```

这条规则的根因在 Ch31/33：`known_*` 只在 launch 的尺寸操作数是常量时传播（`KernelOutlining.cpp:209`/`:212`），`nvvm.maxntid` 又只从 `known_block_size` 来（`GPUOpsLowering.cpp:112`–`:130`）。

### 步骤 6：outlining

`实测`：

```bash
"$MLIR/mlir-opt" --gpu-kernel-outlining mm2_launch_c.mlir > mm2_outline_c.mlir
```

```text
    gpu.launch_func  @matmul_kernel::@matmul_kernel blocks in (%c4, %c4, %c1) threads in (%c16, %c16, %c1)  args(%arg0 : memref<64x64xf32, strided<[?, ?], offset: ?>>, %arg1 : ..., %arg2 : ..., %c0 : index, %c64 : index, %c1 : index)
  gpu.module @matmul_kernel {
    gpu.func @matmul_kernel(%arg0: memref<64x64xf32, ...>, %arg1: ..., %arg2: ..., %arg3: index, %arg4: index, %arg5: index) kernel attributes {known_block_size = array<i32: 16, 16, 1>, known_grid_size = array<i32: 4, 4, 1>} {
```

捕获表是 3 个 memref + 3 个 index（`c0`、`c64`、`c1`）；tile 尺寸已折进循环边界，不会成为参数。

### 步骤 7：NVVM

`实测`：

```bash
"$MLIR/mlir-opt" --nvvm-attach-target='chip=sm_90' --convert-gpu-to-nvvm mm2_outline_c.mlir > mm2_nvvm_c.mlir
```

```text
    llvm.func @matmul_kernel(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64, ..., %arg23: i64) attributes {gpu.kernel, gpu.known_block_size = array<i32: 16, 16, 1>, gpu.known_grid_size = array<i32: 4, 4, 1>, nvvm.kernel, nvvm.maxntid = array<i32: 16, 16, 1>} {
      %30 = nvvm.read.ptx.sreg.ctaid.x range <i32, 0, 4> : i32
      %33 = nvvm.read.ptx.sreg.ctaid.y range <i32, 0, 4> : i32
      %36 = nvvm.read.ptx.sreg.tid.x range <i32, 0, 16> : i32
      %39 = nvvm.read.ptx.sreg.tid.y range <i32, 0, 16> : i32
```

6 个参数变 24 个：动态 strided memref 每个展开 7 个标量（2 指针 + offset + 2 size + 2 stride），3×7+3=24。

`range` 不是装饰：`ctaid` 的 `[0,4)` 来自 `known_grid_size`，`tid` 的 `[0,16)` 来自 `known_block_size`。这两条 range 是后端做边界推理的依据。

### 步骤 8：host 侧收尾

`实测`：从 `mm2_launch_c.mlir` 一次补齐 device LLVM 链，再跑 `--gpu-to-llvm`；`launch_func` 的实参按 kernel 签名展开，`unrealized_conversion_cast` 归零：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --gpu-kernel-outlining --convert-scf-to-cf --convert-func-to-llvm --expand-strided-metadata --nvvm-attach-target='chip=sm_90' --lower-affine --convert-arith-to-llvm --convert-index-to-llvm='index-bitwidth=64' --canonicalize --cse --convert-gpu-to-nvvm --canonicalize --cse --reconcile-unrealized-casts --gpu-to-llvm --reconcile-unrealized-casts mm2_launch_c.mlir > mm2_ll4.mlir
```

```text
    gpu.launch_func  @matmul_kernel::@matmul_kernel blocks in (%4, %4, %2) threads in (%5, %5, %2) : i64 args(%27 : !llvm.ptr, %28 : !llvm.ptr, %29 : i64, ..., %2 : i64)
```

24 个实参与 kernel 参数一一对应；host 侧只差 `gpu.binary` 与翻译，PTX/cubin 属 `guided`。

## 每步 IR 变化表

| # | 命令 | IR 形状变化 | 证据 |
| --- | --- | --- | --- |
| 0 | 输入 | `linalg.matmul` on `tensor<64x64xf32>`，返回 tensor | 实测 |
| 1 | `--one-shot-bufferize='bufferize-function-boundaries'` | 全部变 `memref<64x64xf32, strided<[?,?], offset:?>>` | 实测 |
| 2 | `--transform-interpreter` | 嵌套 `scf.forall (4,4)` / `(16,16)`，subview 16×16 与 1×1 | 实测 |
| 3 | `--convert-linalg-to-loops` | forall 体内出现 `scf.for k=0..64`，M/N 循环被折掉 | 实测 |
| 4 | `--scf-forall-to-parallel` | `scf.forall` → 嵌套 `scf.parallel`，仍是 index 运算 | 实测 |
| 5 | `--gpu-map-parallel-loops --convert-parallel-loops-to-gpu` | `gpu.launch`，blocks/threads 是 affine 表达式 | 实测 |
| 6 | `--canonicalize` | blocks `(4,4,1)`、threads `(16,16,1)` 变常量 | 实测 |
| 7 | `--gpu-kernel-outlining` | `gpu.module` + `gpu.func` + `launch_func`；`known_*` 写入 | 实测 |
| 8 | `--nvvm-attach-target --convert-gpu-to-nvvm` | `llvm.func`，24 参数，`nvvm.kernel` + `nvvm.maxntid`，4 条 sreg | 实测 |
| 9 | `--gpu-to-llvm --reconcile-unrealized-casts` | `launch_func` 24 个标量实参，0 个 cast | 实测 |

## 卡点与最小可复现 IR

### 卡点 A：kernel 里的 memref.copy

错误顺序：tensor 上 tile → bufferize。`scf.forall` 的 `shared_outs` 会补 `memref.copy`；动态 stride 的 copy 不能降成 `llvm.intr.memcpy`，而是 `llvm.call @memrefCopy`，GPU module 里没有这个符号。

最小复现（`实测`，15 行）：

```mlir
module {
  func.func @host(%a: memref<64x64xf32, strided<[?, ?], offset: ?>>,
                  %b: memref<64x64xf32, strided<[?, ?], offset: ?>>) {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    gpu.launch blocks(%b0, %b1, %b2) in (%g0 = %c1, %g1 = %c1, %g2 = %c1)
               threads(%t0, %t1, %t2) in (%s0 = %c1, %s1 = %c1, %s2 = %c1) {
      %s = memref.subview %a[%c0, %c0] [8, 8] [1, 1] : memref<64x64xf32, strided<[?, ?], offset: ?>> to memref<8x8xf32, strided<[?, ?], offset: ?>>
      %d = memref.subview %b[%c0, %c0] [8, 8] [1, 1] : memref<64x64xf32, strided<[?, ?], offset: ?>> to memref<8x8xf32, strided<[?, ?], offset: ?>>
      memref.copy %s, %d : memref<8x8xf32, strided<[?, ?], offset: ?>> to memref<8x8xf32, strided<[?, ?], offset: ?>>
      gpu.terminator
    }
    return
  }
}
```

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --gpu-kernel-outlining --nvvm-attach-target='chip=sm_90' \
  --convert-gpu-to-nvvm /tmp/mlir-anatomy/ch34/copy_in_kernel.mlir
```

```text
error: 'llvm.call' op 'memrefCopy' does not reference a symbol in the current scope
note: see current operation: "llvm.call"(...) <{callee = @memrefCopy, ...}> : (i64, !llvm.ptr, !llvm.ptr) -> ()
```

修法：bufferize 先于 tiling；或确认 copy 可删（本例中是 tile 写回的冗余搬运）。

### 卡点 B：mapping 属性静默不生效

`scf.forall` 的 `mapping = [#gpu.block<x>, #gpu.thread<y>]` 不会被 `--convert-parallel-loops-to-gpu` 消费。`实测`：退出码 0、stderr 为空、`grep -c "gpu.launch"` 为 0。

最小复现：任意带该 mapping 的 `scf.parallel`（或 `scf.forall` 经 `--scf-forall-to-parallel`）跑一次转换即可。修法：用 `--gpu-map-parallel-loops` 生成 `#gpu.loop_dim_map`，或手写 loop_dim_map（`SCFToGPU.cpp:411` 的格式）。

### 卡点 C：官方 pipeline 的两个前提

`--gpu-lower-to-nvvm-pipeline` 不是前端 pipeline。`实测` 直接喂 tensor matmul 会报 ``error: expected add/mul op in the body``：它假设 linalg 已降到 loops。把本案例的 `mm2_launch_c.mlir` 喂进去，则一路走到 device LLVM，最后卡在：

```text
error: Failed to lookup target for triple 'nvptx64-nvidia-cuda' Unable to find target for triple "nvptx64-nvidia-cuda" (no targets are registered)
```

这不是 IR 错误，而是本机 build 没注册 NVPTX target（也没有 ptxas）。`guided` 部分从这里的 `gpu.binary` 开始。

## 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| tiling 的 `num_threads` 乘积必须覆盖问题尺寸 | transform 脚本（用户） | 越界或漏算；本例 4×16=64 | 手算 + 看 subview 上界 |
| `tile_using_forall` 的 `mapping` 必须写在括号里 | strict properties 解析 | `inherent attribute 'mapping' cannot be parsed from attr-dict` | 重跑 parse |
| bufferize 要在 tile 之前（memref 语义） | 本案例的选择 | kernel 里出现 `memref.copy` → `memrefCopy` 符号错误 | `grep memref.copy` |
| `scf.parallel` 的 mapping 必须是 `#gpu.loop_dim_map` | `SCFToGPU.cpp:411` | 静默不转换，`gpu.launch` 为 0 | 数 `gpu.launch` |
| 外层 parallel → block，内层 → thread | `ParallelLoopMapper.cpp:168` | 线程数为 1，性能塌陷 | 看 `threads in (...)` |
| block/thread 尺寸必须是常量才写 `known_*` | `KernelOutlining.cpp:209`/`:212` | 无 `nvvm.maxntid` | `grep maxntid` |
| kernel 参数 = launch 捕获的外部值 | `KernelOutlining.cpp:188` | 参数表与预期不符 | 对照 `args(...)` |
| kernel 签名与 launch 实参同步转换 | `GPUToLLVMConversion.cpp:1050` | 15 vs 3 / 参数个数不匹配 | 按顺序跑 pass |
| `nvvm.maxntid` 只来自 `known_block_size` | `GPUOpsLowering.cpp:112`–`:130` | 属性缺失 | 看 `llvm.func` attrs |
| `gpu.binary` 需要 target 与工具链 | `--gpu-module-to-binary` | 本机 `no targets are registered` | 看 pass 报错 |

## op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| 计算 | `linalg.matmul` | tensor/memref 上的 DPS matmul | tiling、loops |
| 切片 | `tensor.extract_slice` / `insert_slice` | tensor 上的 tile 读写 | tensor-first tiling |
| 切片 | `memref.subview` | memref 上的 tile 视图（带 stride/offset） | memref-first tiling、NVVM |
| 并行 | `scf.forall` | 并行迭代空间 + 可选 `mapping` | `--scf-forall-to-parallel` |
| 并行 | `scf.parallel` | 旧式并行循环 + reduction | `--convert-parallel-loops-to-gpu` |
| 索引 | `affine.apply` | tile 坐标线性化 | canonicalize、lower-affine |
| 启动 | `gpu.launch` | host 内联 SPMD region | outlining |
| 启动 | `gpu.launch_func` | 按符号启动 + device ABI 实参 | `--gpu-to-llvm`、翻译 |
| 容器 | `gpu.module` / `gpu.func` | device 编译单元/函数 | NVVM/ROCDL/SPIR-V |
| 索引 | `nvvm.read.ptx.sreg.ctaid/tid` | block/thread 编号，带 range | NVPTX 后端 |
| 属性 | `known_block_size` / `nvvm.maxntid` | 编译期 block 尺寸承诺 | 调度、range 分析 |

## 踩雷集锦

1. **先 tile 后 bufferize**
   后果：`scf.forall` 带 `shared_outs`，bufferize 补 `memref.copy`；NVVM 转换报 `memrefCopy does not reference a symbol`。
   正确：先 `--one-shot-bufferize`，再 `--transform-interpreter`。

2. **把 `mapping` 写进 attr-dict**
   真实报错：`inherent attribute 'mapping' cannot be parsed from attr-dict when strict properties in assembly format is enabled`。
   正确：`tile_using_forall %m num_threads [4,4,0] (mapping = [#gpu.block<x>])`。

3. **相信 forall 的 mapping 会被 SCFToGPU 消费**
   后果：转换静默失败，`gpu.launch` 数量 0，后面 outlining 什么都不做。
   正确：用 `--gpu-map-parallel-loops`，或手写 `#gpu.loop_dim_map`。

4. **跳过 canonicalize 直接 outlining**
   后果：`known_block_size` 缺失，`nvvm.maxntid` 缺失；后端按 1×1 线程处理或无法调度。
   正确：在 `gpu.launch` 后、outlining 前跑 `--canonicalize`。

5. **先 `--gpu-to-llvm` 再 `--convert-gpu-to-nvvm`**
   真实报错：`'gpu.launch_func' op got 15 kernel operands but expected 3`。
   正确：device 先转 NVVM，host 再 `--gpu-to-llvm`。

6. **用 `--gpu-lower-to-nvvm-pipeline` 当前端**
   真实报错：`error: expected add/mul op in the body`（输入是 `linalg.matmul`）。
   正确：先 tiling + `--convert-linalg-to-loops`，再交给该 pipeline。

7. **把 `num_threads` 当成 leaf tile 大小**
   后果：实际 leaf 是 1×1。语义是 `tile = ceilDiv(dimSize, numThreads)`（`LinalgTransformOps.td:2428`），16 个线程切 16 个元素只能是 1。
   正确：`num_threads` 只表达线程数；要 16×16 的寄存器 tile，在 tiling 之后另做 tile/vectorize。

8. **在无 NVPTX target 的 build 上找 PTX**
   后果：`--gpu-module-to-binary` 报 `no targets are registered`；`--gpu-lower-to-nvvm-pipeline` 同样卡住。
   正确：止于 device LLVM；PTX/SASS 标 guided，用带 NVPTX 的 LLVM 与 ptxas 验证。

## 动手练习

1. **改 block 粒度**。把第一层 `num_threads [4,4,0]` 改成 `[2,8,0]`，重跑全链，验证 `known_grid_size` 变成 `[2,8,1]` 且总 block 数仍是 16。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
cd /tmp/mlir-anatomy/ch34
sed 's/num_threads \[4, 4, 0\]/num_threads [2, 8, 0]/' mm2_tf.mlir > mm2_2x8.mlir
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' mm2_2x8.mlir \
  | "$MLIR/mlir-opt" --transform-interpreter --convert-linalg-to-loops \
      --scf-forall-to-parallel --gpu-map-parallel-loops \
      --convert-parallel-loops-to-gpu --canonicalize --gpu-kernel-outlining \
  | grep -o "known_grid_size = array<i32: [^>]*>"
```

期望：`known_grid_size = array<i32: 2, 8, 1>`。

2. **证明 canonicalize 的必要性**。同一份 `mm2_launch.mlir`，一次跳过 canonicalize，一次加上，比较 `nvvm.maxntid`。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
cd /tmp/mlir-anatomy/ch34
"$MLIR/mlir-opt" --gpu-kernel-outlining --nvvm-attach-target='chip=sm_90' \
  --convert-gpu-to-nvvm mm2_launch.mlir | grep -c maxntid
"$MLIR/mlir-opt" --canonicalize --gpu-kernel-outlining \
  --nvvm-attach-target='chip=sm_90' --convert-gpu-to-nvvm mm2_launch.mlir \
  | grep -o "nvvm.maxntid = array<i32: [^>]*>"
```

期望：第一条输出 `0`；第二条输出 `nvvm.maxntid = array<i32: 16, 16, 1>`。

3. **复现 memrefCopy 卡点**。用本章“卡点 A”的 15 行 IR，跑同一条命令，确认报错；然后把 `memref.copy` 删掉，确认通过。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --gpu-kernel-outlining --nvvm-attach-target='chip=sm_90' \
  --convert-gpu-to-nvvm /tmp/mlir-anatomy/ch34/copy_in_kernel.mlir 2>&1 | head -2
```

## 本章重点整理

- 顺序是 **bufferize → tile → loops → parallel → map → launch → canonicalize → outline → nvvm**。
- 先 bufferize 避免 `shared_outs` 带来的 `memref.copy`；动态 stride 的 copy 会变成 `memrefCopy` 符号，NVVM 直接失败。
- `scf.forall` 的 `mapping` 是 `DeviceMappingAttr`，`SCFToGPU` 只认 `#gpu.loop_dim_map`；用 `--gpu-map-parallel-loops` 桥接。
- 外层 parallel → block，内层 → thread；本例 4×4 block、16×16 thread。
- 只有常量尺寸才写 `known_grid_size`/`known_block_size`，canonicalize 决定这一步。
- `nvvm.maxntid` 与 sreg 的 `range` 都从 `known_block_size` 派生。
- kernel 的 6 个捕获参数到 LLVM 变成 24 个标量（3×7+3）；本机止于 device LLVM，PTX/cubin 必须 `guided`。

## 自我检核

- [ ] 能默写完整 pass 顺序并解释每一步的 IR 形状
- [ ] 能算出 4×4 block、16×16 thread 覆盖 64×64 输出
- [ ] 能解释为什么 leaf matmul 是 1×1
- [ ] 能复现 `memrefCopy` 报错并给出两种修法
- [ ] 能解释 `mapping` 属性为什么静默失效
- [ ] 能说明 canonicalize 与 `nvvm.maxntid` 的因果关系
- [ ] 能算出 kernel 24 个参数的来历
- [ ] 能指出官方 pipeline 的两个前提

## 延伸阅读

- **[MLIR 源码：`LinalgTransformOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.td)**
  - **读哪里**：`:2418` 的 `TileUsingForallOp`，含 `num_threads`/`tile_sizes`/`mapping` 的语法与返回模式。
  - **学什么**：tile 的两种规格（线程数 vs tile 大小）与 mapping 的挂载点。
  - **和本章的关联**：步骤 2 的脚本直接来自这里。

- **[MLIR 源码：`SCFToGPU.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/SCFToGPU/SCFToGPU.cpp)**
  - **读哪里**：`:400`–`:470` 的 `processParallelLoop`，`:555`–`:575` 的属性传播。
  - **学什么**：mapping 的期望格式、block/thread 维度如何变成 `gpu.launch` 参数。
  - **和本章的关联**：步骤 4 的产物。

- **[MLIR 源码：`ParallelLoopMapper.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/GPU/Transforms/ParallelLoopMapper.cpp)**
  - **读哪里**：`:31` 的属性名，`:120`–`:165` 的映射策略，`:168` 的 pass。
  - **学什么**：外层→grid、内层→workgroup 的默认策略。
  - **和本章的关联**：自动 mapping 的依据。

---

matmul 的 GPU 链条到此闭环。下一章离开 GPU，回到 affine 方言：`AffineMap`、`IntegerSet` 与依赖方向，是读懂 tiling 与 legalization 的最后一块基础。

→ [Ch 35 AffineMap、IntegerSet 与依赖分析](./35-affine-maps-and-dependence.md)
