# 练习 F GPU pipeline：从 gpu.launch 到 NVVM

> **目标**：不看 transform 方言，手写四段 GPU IR：`gpu.launch` 语法、kernel outlining、workgroup shared memory、把 64×64 matmul 映射到 16×16 block × 4×4 thread。做完你应该能从 `gpu.module` 一路降到 `nvvm.*`，并准确说出哪一步之后本机不能再验证。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。本机有 Tesla T4（sm_75）与 CUDA 12.4，但本 MLIR 构建未注册 NVPTX target（`gpu-module-to-binary` 实测报错），PTX/SASS 与真实执行仍标 `guided`；单 kernel 的 PTX→SASS→T4 替代验证见 [Ch 33](./33-gpu-lowering.md) 补充实测。

> **证据**：文中所有 `实测` 都是本会话在 `/tmp/mlir-anatomy/pf/` 跑出的真实命令与输出；源码坐标已用 `grep` 核对。

## 前置

- Ch 31：`gpu.launch` 的 12 个 region 参数、`gpu.module`/`gpu.func`/`gpu.launch_func` 的分离编译形态、`known_block_size` 的来源。
- Ch 32：`gpu.barrier` 的作用域、地址空间 3、workgroup attribution 与 `gpu.dynamic_shared_memory` 的区别。
- Ch 17：`linalg.matmul` 在 memref 上是循环，后面 `--convert-linalg-to-loops` 会把它展开。

本章不引入新的方言概念，只做四件事：写对、切出去、加 shared、映射矩阵乘。

## 实验准备

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
mkdir -p /tmp/mlir-anatomy/pf
cd /tmp/mlir-anatomy/pf
"$MLIR/mlir-opt" --version | sed -n '2p'
```

```text
  LLVM version 24.0.0git
```

约定：每题一个 `.mlir` 文件；`--gpu-kernel-outlining` 不带额外 flag；NVVM 路径统一用 `--nvvm-attach-target='chip=sm_90'`。

## F 系列总览

| 题 | 考察 | 关键产物 | 本机状态 |
| --- | --- | --- | --- |
| F1 | 手写 `gpu.launch`，读懂 region 参数顺序 | host 内联 SPMD region | 已跑通（parse） |
| F2 | `--gpu-kernel-outlining` | `gpu.module` + `gpu.func` + `gpu.launch_func` | 已跑通 |
| F3 | workgroup shared memory + barrier | `@__wg_*`（addrspace 3） | 已跑通（parse + NVVM） |
| F4 | matmul 映射、每线程一个输出 | `linalg.matmul` 在 kernel 内 | 已跑通（outlining + NVVM） |

## 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| `gpu.launch` 的 body block 以 `gpu.terminator` 结尾 | verifier | `block with no terminator`（实测） | 每个 block 末尾 |
| `gpu.func` 的 body 以 `gpu.return` 结尾 | verifier | 写成 `return` 会报 `... not found for custom op 'return'`（实测） | 只认 `gpu.return` |
| `gpu.launch` 的 region 参数顺序固定：block id、thread id、grid dim、block dim | op 定义（`GPUOps.td:815`） | 取错参数不报错，索引静默算错 | 优先用 `gpu.thread_id`，或对照打印的 `%argN` |
| `gpu.launch_func` 所在 module 必须有 `gpu.container_module` | verifier | `expected the closest surrounding module to have the 'gpu.container_module' attribute`（实测） | `module attributes` |
| `known_block_size` 只在 block 维度是常量时生成 | `KernelOutlining.cpp:207-211` | 动态维度下没有该属性，后续 `maxntid`/range 丢失（实测） | 看 `gpu.func` attributes |
| workgroup 内存用 attribution，不用 kernel 内 `memref.alloc` | 约定 + 降级行为 | alloc 落成 `malloc` + `addrspacecast`（实测） | 找 `@__wg_` global |
| `--convert-nvvm-to-llvm` 必须在 `--convert-gpu-to-nvvm` 之后 | pass 顺序 | 单独跑是静默 no-op（实测） | 检查 `gpu.func`→`llvm.func` 与 `sreg` 是否出现 |
| PTX/SASS 需要 MLIR/llc 构建注册 NVPTX target | 构建配置 | `Unable to find target for triple "nvptx64-nvidia-cuda" (no targets are registered)`（实测） | 本章停在 `nvvm`/`llvm` dialect |

## op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| host 启动 | `gpu.launch` | 内联 region，host+device 同一函数 | F1、outlining 输入 |
| host 启动 | `gpu.launch_func` | 引用已 outline 的 kernel | 运行时 launch、F2 |
| 设备单元 | `gpu.module` / `gpu.func` | 独立编译单元与 kernel 签名 | NVVM/ROCDL/SPIRV |
| 索引 | `gpu.block_id` / `gpu.thread_id` / `gpu.grid_dim` / `gpu.block_dim` | 三层硬件维度 | 地址计算 |
| 同步 | `gpu.barrier` | workgroup 内所有线程到齐 | shared memory 读写之间 |
| 内存 | `workgroup(...)` / `gpu.dynamic_shared_memory` | 地址空间 3 的缓冲区 | F3、stencil/GEMM |
| 终止 | `gpu.terminator` / `gpu.return` | region / kernel 的终止符 | 每个 body |
| 目标 | `nvvm.read.ptx.sreg.*` / `nvvm.barrier` / `nvvm.maxntid` | NVVM 内建与属性 | PTX 后端 |

## 管线全景

```text
f1.mlir: func.func + gpu.launch
        │
        │  --gpu-kernel-outlining
        ▼
module {gpu.container_module}
  ├── func.func @host
  │     └── gpu.launch_func @k::@k  (仍是抽象 launch)
  └── gpu.module @k
        └── gpu.func @k kernel       (真正进设备编译)
              │
              │  --convert-gpu-to-nvvm
              ▼
        nvvm.read.ptx.sreg.tid.x / nvvm.barrier / nvvm.maxntid
              │
              │  --convert-nvvm-to-llvm
              ▼
        llvm.func + llvm.load/store + !llvm.ptr<3>
        (host 侧 gpu.launch_func 尚未变 runtime call)
```

关键点：**outlining 之后是两个编译单元**。host 的 `launch_func` 和 device 的 `llvm.func` 分别走不同的降级路径，不要指望一条命令同时处理。

## F1 手写 gpu.launch：256 线程 saxpy

### 目标

写一个单 block、256 thread 的 `B = alpha * A + B`；用 region 参数拿 `threadIdx.x`，不写 `gpu.thread_id`，从而看清 12 个参数的顺序。

### 输入 IR

```mlir
func.func @saxpy(%A: memref<256xf32>, %B: memref<256xf32>, %alpha: f32) {
  %c1 = arith.constant 1 : index
  %c256 = arith.constant 256 : index
  gpu.launch blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
             threads(%tx, %ty, %tz) in (%nx = %c256, %ny = %c1, %nz = %c1) {
    %a = memref.load %A[%tx] : memref<256xf32>
    %b = memref.load %B[%tx] : memref<256xf32>
    %t = arith.mulf %alpha, %a : f32
    %r = arith.addf %t, %b : f32
    memref.store %r, %B[%tx] : memref<256xf32>
    gpu.terminator
  }
  return
}
```

### 命令

```bash
"$MLIR/mlir-opt" /tmp/mlir-anatomy/pf/f1.mlir > f1.out
```

### 期望观察

- parse 成功（产物存 `f1.out`），`gpu.launch` 原样保留（没有 outlining）。
- 自定义语法把 region 参数按 `bx,by,bz,tx,ty,tz` 再 `gx,gy,gz,nx,ny,nz` 排；打印时变成 `%arg3…%arg14`。
- 两次 load 用第 4 个 region 参数（`threadIdx.x`），不是 `%bx`。

`实测`（节选）：

```text
gpu.launch blocks(%arg3, %arg4, %arg5) in (%arg9 = %c1, %arg10 = %c1, %arg11 = %c1) threads(%arg6, %arg7, %arg8) in (%arg12 = %c256, %arg13 = %c1, %arg14 = %c1) {
  %0 = memref.load %arg0[%arg6] : memref<256xf32>
  %1 = memref.load %arg1[%arg6] : memref<256xf32>
```

### 验收表

| 检查项 | 期望 | 自查命令 |
| --- | --- | --- |
| 解析 | 退出码 0 | `echo $?` |
| launch 数量 | 1 | `grep -c "gpu.launch" f1.out` → `1` |
| load / store | 2 / 1 | `grep -c "memref.load" f1.out` → `2` |
| tx 是第 4 个 region 参数 | load 下标是 `%arg6` | `grep "memref.load" f1.out` |
| 终止符 | `gpu.terminator` | `grep -c "gpu.terminator" f1.out` → `1` |

### 参考答案

上面的 IR 就是答案；判断标准只有一条：`load` 用 `%tx`（打印成 `%arg6`），不是 `%bx`。等价写法是 body 里写 `%tid = gpu.thread_id x`，F2 的 outlining 产物会自动生成它。

## F2 outlining：把 launch 切成 kernel

### 目标

对 F1 跑 `--gpu-kernel-outlining`，读出 `gpu.container_module`、`gpu.module`、`gpu.func`、`gpu.launch_func` 和 `known_block_size` 的来源。

### 输入 IR

同 `f1.mlir`。

### 命令

```bash
"$MLIR/mlir-opt" --gpu-kernel-outlining /tmp/mlir-anatomy/pf/f1.mlir > f2.out
```

### 期望观察

- module 多出 `gpu.container_module` 属性。
- host 里只剩一条 `gpu.launch_func @saxpy_kernel::@saxpy_kernel`，参数原样传 memref。
- 新出现 `gpu.module @saxpy_kernel`，里面是 `gpu.func ... kernel`，属性带 `known_block_size = array<i32: 256, 1, 1>` 和 `known_grid_size = array<i32: 1, 1, 1>`。
- body 里自动插入 6 个 `gpu.block_id/thread_id` + 6 个 `gpu.grid_dim/block_dim` 读。

`实测`（节选）：

```text
module attributes {gpu.container_module} {
  func.func @saxpy(%arg0: memref<256xf32>, %arg1: memref<256xf32>, %arg2: f32) {
    gpu.launch_func  @saxpy_kernel::@saxpy_kernel blocks in (%c1, %c1, %c1) threads in (%c256, %c1, %c1)  args(%arg0 : memref<256xf32>, %arg1 : memref<256xf32>, %arg2 : f32)
  gpu.module @saxpy_kernel {
    gpu.func @saxpy_kernel(%arg0: memref<256xf32>, %arg1: memref<256xf32>, %arg2: f32) kernel attributes {known_block_size = array<i32: 256, 1, 1>, known_grid_size = array<i32: 1, 1, 1>} {
      %thread_id_x = gpu.thread_id x
```

### 验收表

| 检查项 | 期望 | 自查命令 |
| --- | --- | --- |
| 容器属性 | 1 | `grep -c "gpu.container_module" f2.out` → `1` |
| `gpu.module` | 1 | `grep -c "gpu.module" f2.out` → `1` |
| `gpu.func` | 1 | `grep -c "gpu.func" f2.out` → `1` |
| `launch_func` | 1 | `grep -c "gpu.launch_func" f2.out` → `1` |
| `known_block_size` | 256,1,1 | `grep "known_block_size" f2.out` |
| body 用 `thread_id` | 3 个（x/y/z） | `grep -c "gpu.thread_id" f2.out` → `3` |

### 参考答案

outlining 的契约由 `KernelOutlining.cpp:207-211` 保证：block/grid 维度能推出常量时，才写 `known_block_size`/`known_grid_size`。`实测` 把 threads 维度换成函数参数 `%n` 后：

```text
gpu.func @k_kernel(%arg0: memref<?xf32>) kernel attributes {known_grid_size = array<i32: 1, 1, 1>} {
```

`known_block_size` 消失了。这不是 bug：动态维度不能承诺，后续 `nvvm.maxntid` 也不会生成（见 F3）。想要好的 codegen，启动维度尽量用常量。

## F3 加 shared memory：reverse copy

### 目标

在 kernel 里加一块 workgroup 缓冲区，做 `out[tid] = in[255 - tid]`；用 `gpu.barrier` 保证写后读；验证 NVVM 侧落到地址空间 3。

### 输入 IR

```mlir
module attributes {gpu.container_module} {
  func.func @reverse(%in: memref<256xf32>, %out: memref<256xf32>) {
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    gpu.launch_func @kernels::@reverse blocks in (%c1, %c1, %c1)
        threads in (%c256, %c1, %c1) args(%in : memref<256xf32>, %out : memref<256xf32>)
    return
  }
  gpu.module @kernels {
    gpu.func @reverse(%in: memref<256xf32>, %out: memref<256xf32>)
        workgroup(%sh: memref<256xf32, #gpu.address_space<workgroup>>) kernel
        attributes {known_block_size = array<i32: 256, 1, 1>} {
      %tid = gpu.thread_id x
      %v = memref.load %in[%tid] : memref<256xf32>
      memref.store %v, %sh[%tid] : memref<256xf32, #gpu.address_space<workgroup>>
      gpu.barrier
      %c255 = arith.constant 255 : index
      %idx = arith.subi %c255, %tid : index
      %r = memref.load %sh[%idx] : memref<256xf32, #gpu.address_space<workgroup>>
      memref.store %r, %out[%tid] : memref<256xf32>
      gpu.return
    }
  }
}
```

### 命令

```bash
"$MLIR/mlir-opt" /tmp/mlir-anatomy/pf/f3b.mlir > /dev/null          # parse
"$MLIR/mlir-opt" --nvvm-attach-target='chip=sm_90' \
  --convert-gpu-to-nvvm /tmp/mlir-anatomy/pf/f3b.mlir > f3.nvvm
```

### 期望观察

- 静态 workgroup attribution 变成模块级 global，`addr_space = 3`（NVVM 的 shared space，`NVVMOps.td:86`）。
- `gpu.thread_id` → `nvvm.read.ptx.sreg.tid.x`。
- `gpu.barrier` → `nvvm.barrier`。
- `known_block_size` 同时变成 `llvm.func` 上的 `nvvm.maxntid`（`LowerGpuOpsToNVVMOps.cpp:709`），`tid.x` 带上 `range <i32, 0, 256>`。

`实测`（NVVM 路径，节选）：

```text
llvm.mlir.global internal @__wg_reverse_0() {addr_space = 3 : i32} : !llvm.array<256 x f32>
%12 = llvm.mlir.addressof @__wg_reverse_0 : !llvm.ptr<3>
%24 = nvvm.read.ptx.sreg.tid.x range <i32, 0, 256> : i32
nvvm.barrier
llvm.func @reverse(...) attributes {gpu.kernel, gpu.known_block_size = array<i32: 256, 1, 1>, nvvm.kernel, nvvm.maxntid = array<i32: 256, 1, 1>} {
```

### 验收表

| 检查项 | 期望 | 自查命令 |
| --- | --- | --- |
| parse | 退出码 0 | `echo $?` |
| workgroup global | 存在 | `grep -c "__wg_" f3.nvvm` → `2`（global + addressof） |
| 地址空间 | 3 | `grep -c "addr_space = 3" f3.nvvm` → `1` |
| barrier | 1 | `grep -c "nvvm.barrier" f3.nvvm` → `1` |
| tid（含 range） | 1 | `grep -c "sreg.tid.x" f3.nvvm` → `1` |
| maxntid | 256,1,1 | `grep "maxntid" f3.nvvm` |

### 参考答案

这就是答案。一个反例必须记住：**不要在 kernel 里写 `memref.alloc` 来要 shared memory**。`实测` 同一 kernel 把 attribution 换成 `%sh = memref.alloc() : memref<256xf32, #gpu.address_space<workgroup>>`，NVVM 产物是：

```text
llvm.func @malloc(i64) -> !llvm.ptr
%20 = llvm.call @malloc(%19) : (i64) -> !llvm.ptr
%21 = llvm.addrspacecast %20 : !llvm.ptr to !llvm.ptr<3>
```

`malloc` 拿的是通用堆指针，再 cast 成 shared 地址空间——语义上不是 workgroup 静态分配。原因在降级链：GPU→NVVM 同时挂了 finalize-memref 的 pattern（`GPUCommon/GPUToLLVMConversion.cpp:571`），`memref.alloc` 走 `AllocOpLowering` 的 `@malloc` 路径（`MemRefToLLVM.cpp:147-200`）。shared 内存请用 attribution 或 `gpu.dynamic_shared_memory`。

## F4 matmul 映射到 GPU

### 目标

把 64×64×64 的 `C = A * B` 映射成 16×16 个 block、每个 block 4×4 个 thread；每个线程算一个输出元素，K 维交给 `linalg.matmul` 的 1×64×1 形式。先跑 outlining，再推到 NVVM。

### 输入 IR

```mlir
func.func @matmul(%A: memref<64x64xf32>, %B: memref<64x64xf32>, %C: memref<64x64xf32>) {
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  gpu.launch blocks(%bx, %by, %bz) in (%gx = %c16, %gy = %c16, %gz = %c1)
             threads(%tx, %ty, %tz) in (%nx = %c4, %ny = %c4, %nz = %c1) {
    %row0 = arith.muli %bx, %c4 : index
    %row = arith.addi %row0, %tx : index
    %col0 = arith.muli %by, %c4 : index
    %col = arith.addi %col0, %ty : index
    %a = memref.subview %A[%row, 0] [1, 64] [1, 1]
        : memref<64x64xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
    %b = memref.subview %B[0, %col] [64, 1] [1, 1]
        : memref<64x64xf32> to memref<64x1xf32, strided<[64, 1], offset: ?>>
    %c = memref.subview %C[%row, %col] [1, 1] [1, 1]
        : memref<64x64xf32> to memref<1x1xf32, strided<[64, 1], offset: ?>>
    linalg.matmul ins(%a, %b : memref<1x64xf32, strided<[64, 1], offset: ?>>, memref<64x1xf32, strided<[64, 1], offset: ?>>)
                   outs(%c : memref<1x1xf32, strided<[64, 1], offset: ?>>)
    gpu.terminator
  }
  return
}
```

### 命令

```bash
# 1) 只做 outlining
"$MLIR/mlir-opt" --gpu-kernel-outlining /tmp/mlir-anatomy/pf/f4.mlir > f4.outline.mlir

# 2) 可选：推到 NVVM/LLVM
"$MLIR/mlir-opt" --gpu-kernel-outlining --convert-linalg-to-loops \
  --lower-affine --convert-scf-to-cf \
  --nvvm-attach-target='chip=sm_90' --convert-gpu-to-nvvm --convert-nvvm-to-llvm \
  --expand-strided-metadata --convert-arith-to-llvm --convert-func-to-llvm \
  --convert-cf-to-llvm --finalize-memref-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/pf/f4.mlir > f4.full.mlir
```

### 期望观察

outlining 后：

- `gpu.func` 的 grid/block 属性是 `16,16,1` 与 `4,4,1`。
- 三个 `memref.subview` 与 `linalg.matmul` 原样进 kernel；**outlining 不做循环展开**。
- launch 参数里多出一个 `%c4 : index`：body 捕获了外部常量，outlining 把它当 kernel 参数传，而不是克隆。

`实测`（节选）：

```text
gpu.launch_func  @matmul_kernel::@matmul_kernel blocks in (%c16, %c16, %c1) threads in (%c4, %c4, %c1)  args(%c4 : index, %arg0 : memref<64x64xf32>, %arg1 : memref<64x64xf32>, %arg2 : memref<64x64xf32>)
gpu.module @matmul_kernel {
  gpu.func @matmul_kernel(%arg0: index, %arg1: memref<64x64xf32>, ...) kernel attributes {known_block_size = array<i32: 4, 4, 1>, known_grid_size = array<i32: 16, 16, 1>} {
    %subview = memref.subview ...
    %subview_0 = memref.subview ...
    %subview_1 = memref.subview ...
    linalg.matmul ins(%subview, %subview_0 : ...) outs(%subview_1 : ...)
```

推到 NVVM 后（`f4.full.mlir`，节选）：

```text
nvvm.read.ptx.sreg.ctaid.x range <i32, 0, 16> : i32
nvvm.read.ptx.sreg.tid.x range <i32, 0, 4> : i32
```

`range` 来自 `known_grid_size`/`known_block_size`：`InferIntRangeInterfaceImpls.cpp:47-60` 把属性读成 `IntRange`。linalg 已经被 `--convert-linalg-to-loops` 展开成 CFG 中的 `llvm.br`/`llvm.cond_br`。

### 验收表

| 检查项 | 期望 | 自查命令 |
| --- | --- | --- |
| parse | 退出码 0 | `echo $?` |
| 引用 kernel | 1 | `grep -c "gpu.launch_func" f4.outline.mlir` → `1` |
| kernel 内 matmul（outlining 后） | 1 | `grep -c "linalg.matmul" f4.outline.mlir` → `1` |
| grid / block 属性 | 16,16,1 / 4,4,1 | `grep "known_" f4.outline.mlir` |
| 全链路：linalg/scf 清空 | 0 | `grep -cE "linalg|scf\." f4.full.mlir` → `0` |
| 全链路：NVVM 索引 | 有 | `grep "sreg.ctaid" f4.full.mlir` |
| 全链路残留 | `gpu.launch_func` + unrealized cast | `grep -c "unrealized_conversion_cast" f4.full.mlir` → `10` |

### 参考答案

outlining 产物就是 F4 的主答案：`gpu.module` 里保留 tensor/memref 级计算，是后续任何目标（NVVM/ROCDL/SPIRV）的共同输入。

全链路 `实测` 退出码 0，但**不是可 translate 的最终形态**：host 侧 `gpu.launch_func` 还在（1 条），device 体内有 10 个 `builtin.unrealized_conversion_cast`（index↔i64、memref descriptor 边界）。把 launch_func 变成 runtime call 需要 host 侧 GPU→LLVM 的路径，本机未验证，标 `guided`。若要继续，按这个顺序排查：

1. 先确认 `gpu.func` 已变成 `llvm.func`、出现 `nvvm.read.ptx.sreg.*`（说明 `--convert-gpu-to-nvvm` 真的跑了）。
2. 再处理 host `gpu.launch_func`（需要 runtime 调用约定与 CUDA 头/库）。
3. 最后才是 `mlir-translate --mlir-to-llvmir` 与 `llc -mcpu=sm_75`；本构建的 `llc --version` 没有 NVPTX target，PTX/SASS 不生成、不展示。

## 卡点提示

1. **`gpu.launch` body 忘写 `gpu.terminator`**。`实测` 报 `block with no terminator`，位置指向最后一条 op，不是 block 开头。
2. **`gpu.func` 里写 `return`**。`实测` 报 `... not found for custom op 'return'`，完全不提 `gpu.return`，第一次见很容易懵。
3. **launch 维度用动态值**。outlining 仍成功，但 `known_block_size` 消失，F3 的 `nvvm.maxntid` 也没了；codegen 质量下降但不会报错。
4. **以为 outlining 会展开 linalg**。它只搬 region；`linalg.matmul` 在 `gpu.func` 里继续存在，直到你跑 `--convert-linalg-to-loops`。
5. **在 kernel 里 `memref.alloc` 要 shared**。落成 `malloc` + `addrspacecast`（实测），不是静态 shared；用 attribution。
6. **`--convert-nvvm-to-llvm` 单独跑**。`实测` 退出码 0 但 `gpu.func`/`gpu.thread_id` 原样，没有出现 `nvvm.read.ptx.sreg.*`：顺序反了。
7. **把 `gpu.launch_func` 当成已完成的降级**。它只是“引用 kernel”，host 侧 runtime 调用是另一条路径；看到它就以为能 translate 会卡住。
8. **用 `%c4` 之类的常量做 body 计算**。outlining 会把捕获值加成 kernel 参数（实测 `args(%c4 : index, ...)`），签名和你手写的不一样。
9. **以为装了 ptxas 就能出 PTX**。`实测` `--gpu-module-to-binary` 报 `Unable to find target for triple "nvptx64-nvidia-cuda" (no targets are registered)`：MLIR 构建没编 NVPTX 后端，和系统 CUDA 无关。

## 加分挑战

1. 把 F1 改成 2 个 block × 128 thread，处理 256 个元素；验证 `known_grid_size = 2,1,1`。
2. 把 F3 的 reverse 换成 32×32 tile transpose：`out[col][row] = in[row][col]`，shared buffer 用 `memref<32x32xf32, #gpu.address_space<workgroup>>`，注意 barrier 必须在读之前。
3. 给 F4 的每个线程加寄存器 tiling（一次算 2×2 输出），比较 `gpu.func` 里 subview 数量与 NVVM 的 `llvm.load` 数量。
4. `guided`：本机虽有 T4 与 ptxas，但当前 MLIR 构建没有 NVPTX target；换一个注册了 NVPTX 的构建，用 `--gpu-lower-to-nvvm-pipeline` 或手写 runtime 调用把 F4 编成 PTX，再用 `cuobjdump` 检查。不要猜 register 数字。

---

四题走完，你应该能独立判断一段 GPU IR 卡在哪一层：语法（terminator/参数）、单元（outlining）、内存（地址空间）、目标（NVVM/LLVM）。下一章回到 affine，补齐 tiling 与依赖分析的理论底座。

→ [Ch 35 AffineMap、IntegerSet 与依赖分析](./35-affine-maps-and-dependence.md)
