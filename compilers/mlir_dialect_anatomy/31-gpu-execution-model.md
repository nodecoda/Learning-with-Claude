# Ch 31 GPU 执行模型：grid、block、thread 与 kernel outlining

> **目标**：能把 CUDA 的 `gridDim/blockIdx/blockDim/threadIdx` 一一映射到 `gpu.grid_dim/gpu.block_id/gpu.block_dim/gpu.thread_id`；能手写 `gpu.launch` 并解释 body 的 12 个参数；能跑通 `--gpu-kernel-outlining`，从产物读出 `gpu.container_module`、`gpu.module`、`gpu.func`、`gpu.launch_func` 与 `known_block_size`/`known_grid_size` 的来源。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

> **证据**：`实测` 为本次会话真实命令与输出；`文件:行号` 为已核对源码；PTX/SASS 与真实 GPU 执行标 `guided`。

## 为什么需要这个？

GPU 方言和前面所有方言有一个根本差异：**它描述两个编译单元**。host 代码负责启动，device 代码在另一个地址空间里执行。你在 `func.func` 里写的 `gpu.launch` 只是“一个带 region 的 op”，真正送进 NVVM/ROCDL 的必须是独立的 `gpu.func`。把这两者分开的 pass 就是 kernel outlining。

读不懂这三件事，后面的 lowering 全是黑箱：

1. **三层索引**：grid → block → thread。哪个 op 读哪一层、对应 CUDA 的哪个内建变量，必须先固定。
2. **两条 IR 路径**：`gpu.launch`（host 侧内联 region）与 `gpu.launch_func` + `gpu.module/gpu.func`（分离编译）。
3. **两类尺寸信息**：运行时尺寸（SSA 值）与编译期承诺（`known_block_size`/`known_grid_size`）。后者不是常量折叠，而是 UB 契约。

一句话：**launch 是语法糖，outlining 才是编译边界。**

## 先建立直觉：三层索引，两次编译

左边是 CUDA 的硬件层级，右边是 MLIR 读它的 op：

```text
        CUDA 运行时视角                       MLIR GPU 方言
 gridDim.x  （grid 里有几个 block） ──►  gpu.grid_dim  x
   │
   └─ blockIdx.x （当前 block 编号） ──►  gpu.block_id  x
        │
        └─ blockDim.x （block 里几个线程）► gpu.block_dim x
             │
             └─ threadIdx.x （当前线程） ─► gpu.thread_id x
                  │
                  └─ warp = 32 个连续 lane  （Ch32 的原语作用域）
```

outlining 前后是两种 IR 形态：

```text
before: func.func @host           after: module {gpu.container_module}
          └─ gpu.launch {region}          ├─ func.func @host
             (host+device 混在一起)        │    └─ gpu.launch_func @k::@k
                                          └─ gpu.module @k
                                               └─ gpu.func @k kernel
                                                    └─ gpu.block_id ...
```

`gpu.launch` 的 region 是 **SPMD**：每个线程都执行同一段代码，靠 `gpu.thread_id` 区分自己。它不是循环，也没有 trip count。

## gpu.launch：host 函数里的 SPMD region

`LaunchOp` 定义在 `GPUOps.td:815`。自定义语法固定为 `blocks(...) in (...) threads(...) in (...)`，可选的 `dynamic_shared_memory_size`、`module(...)`、`function(...)` 跟在后面。

`实测`：最小可解析内核，存成 `/tmp/mlir-anatomy/ch31/launch.mlir`。

```mlir
module {
  func.func @kernel() {
    %c1 = arith.constant 1 : index
    gpu.launch blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
               threads(%tx, %ty, %tz) in (%sx = %c1, %sy = %c1, %sz = %c1) {
      %tid = gpu.thread_id x
      gpu.terminator
    }
    return
  }
}
```

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch31/launch.mlir
```

`实测` round-trip 通过，唯一可见变化是 printer 把结果命名为 `%thread_id_x`；语法与 region 原样保留。

两个硬约束：

- region 的终止符是 `gpu.terminator`（`GPUOps.td:1106`，`HasParent<"LaunchOp">`）。写 `gpu.return` 会被 verifier 拒绝，原因见踩雷。
- 六个尺寸操作数都必须是 `index`。`i32` 常量会在 parser 阶段因为类型冲突失败。

### body 的 12 个参数

`GPUOps.td:848` 起写明了 region 参数的顺序。没有 cluster 时是 12 个，全部 `index`：

| 位置 | 参数 | 含义 | 同名 op |
| --- | --- | --- | --- |
| 0–2 | `%bx, %by, %bz` | 当前 block 在 grid 中的编号 | `gpu.block_id x/y/z` |
| 3–5 | `%tx, %ty, %tz` | 当前 thread 在 block 中的编号 | `gpu.thread_id x/y/z` |
| 6–8 | `%gx, %gy, %gz` | grid 的 block 数 | `gpu.grid_dim x/y/z` |
| 9–11 | `%sx, %sy, %sz` | block 的线程数 | `gpu.block_dim x/y/z` |

平时你只写 6 个名字（`blocks` 三个、`threads` 三个），但 grid/block 尺寸的 SSA 值也会作为 region 参数传入。outlining 正是把前 12 个参数替换成 12 个索引 op（`KernelOutlining.cpp:50`，注释在 `:66`）。

## kernel outlining：一次 pass 拆出两个编译单元

`实测`：对带 memref 参数的 launch 跑 outlining，能把“捕获的外部值”变成 kernel 参数。

```mlir
// /tmp/mlir-anatomy/ch31/launch_args.mlir
module {
  func.func @host(%a: memref<16xf32>) {
    %c16 = arith.constant 16 : index
    %c1 = arith.constant 1 : index
    gpu.launch blocks(%bx, %by, %bz) in (%g0 = %c1, %g1 = %c1, %g2 = %c1)
               threads(%tx, %ty, %tz) in (%s0 = %c16, %s1 = %c1, %s2 = %c1) {
      %tid = gpu.thread_id x
      %v = arith.constant 1.0 : f32
      memref.store %v, %a[%tid] : memref<16xf32>
      gpu.terminator
    }
    return
  }
}
```

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --gpu-kernel-outlining /tmp/mlir-anatomy/ch31/launch_args.mlir
```

```text
module attributes {gpu.container_module} {
  func.func @host(%arg0: memref<16xf32>) {
    %c16 = arith.constant 16 : index
    %c1 = arith.constant 1 : index
    gpu.launch_func  @host_kernel::@host_kernel blocks in (%c1, %c1, %c1) threads in (%c16, %c1, %c1)  args(%arg0 : memref<16xf32>)
    return
  }
  gpu.module @host_kernel {
    gpu.func @host_kernel(%arg0: memref<16xf32>) kernel attributes {known_block_size = array<i32: 16, 1, 1>, known_grid_size = array<i32: 1, 1, 1>} {
      %block_id_x = gpu.block_id x
      %block_id_y = gpu.block_id y
      %block_id_z = gpu.block_id z
      %thread_id_x = gpu.thread_id x
      %thread_id_y = gpu.thread_id y
      %thread_id_z = gpu.thread_id z
      %grid_dim_x = gpu.grid_dim x
      %grid_dim_y = gpu.grid_dim y
      %grid_dim_z = gpu.grid_dim z
      %block_dim_x = gpu.block_dim x
      %block_dim_y = gpu.block_dim y
      %block_dim_z = gpu.block_dim z
      %thread_id_x_0 = gpu.thread_id x
      %cst = arith.constant 1.000000e+00 : f32
      memref.store %cst, %arg0[%thread_id_x_0] : memref<16xf32>
      gpu.return
    }
  }
}
```

读产物时抓住五个点：

1. 顶层 module 多了 `gpu.container_module`（`KernelOutlining.cpp:397`）。
2. kernel 名是“宿主符号名 + `_kernel`”（`:364` 起），也可用 `gpu.launch function(@名字)` 覆盖（`实测`）。
3. `gpu.func` 带 `kernel` 属性，参数就是 launch 捕获的外部值（这里是 `%a`）。
4. `gpu.launch` 被替换成 `gpu.launch_func`，符号写成 `@模块::@函数`（`:284` 的 `convertToLaunchFuncOp`）。
5. **12 个索引 op 全部被插入**，即使只有 `thread_id x` 被用到。它们是 region 前 12 个参数的一对一替换（`:66` 注释），死代码留给后面的 canonicalize 清。

### 逐步发生了什么

| 步骤 | 代码位置 | 对 IR 的动作 |
| --- | --- | --- |
| 1. 收集捕获值 | `KernelOutlining.cpp:188` 的 `getUsedValuesDefinedAbove` | 决定 kernel 参数表 |
| 2. 建 `gpu.func` | `:198` 的 `GPUFuncOp::create` | 放临时顶层，稍后移入模块 |
| 3. 标 kernel | `:202` 的 `setKernel(true)` | 允许被 `launch_func` 调用 |
| 4. 传播尺寸 | `:208`–`:215` | 常量 grid/block 变成 `known_*` |
| 5. 注入索引 op | `:224` → `:50` | 12 个 op 替换 12 个 region 参数 |
| 6. 克隆 region | `:244` 的 `cloneInto` | body 进入 `gpu.func` |
| 7. 换终止符 | `:253`–`:254` | `gpu.terminator` → `gpu.return` |
| 8. 建模块 | `:380` → `:405` 的 `createKernelModule` | `gpu.func` 进 `gpu.module` |
| 9. 改调用点 | `:386` | `gpu.launch` → `gpu.launch_func` |

### 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| launch region 以 `gpu.terminator` 结束 | `TerminatorOp`（`GPUOps.td:1106`） | parser/verifier 报 “block with no terminator” 或父 op 不符 | `mlir-opt file.mlir` |
| 六个尺寸操作数都是 `index` | `LaunchOp` 的 operand 类型（`GPUOps.td:820` 起） | 类型冲突，parse 失败 | 同左 |
| 每个 launch 各自 outline，不合并同 body 的 launch | `KernelOutlining.cpp:206` 注释 | 误以为会去重，统计 kernel 数出错 | 数 `gpu.module` 个数 |
| `launch_func` 最近的 module 带 `gpu.container_module` | `LaunchFuncOp` verifier | 明确报错，不生成代码 | `mlir-opt` |
| 被启动函数带 `gpu.kernel` | `LaunchFuncOp::verifySymbolUses` | “kernel function is missing the 'gpu.kernel' attribute” | `mlir-opt` |
| `known_block_size`/`known_grid_size` 若存在必须是 3 个 `i32` 且 ≥1 | `GPU_OptionalDimSizeHintAttr`（`GPUOps.td:341`） | 属性约束错误 | `mlir-opt` |
| 标注 `known_*` 后，实际启动尺寸必须一致 | 使用者/运行时 | **UB，不报错** | 对照 `launch_func` 的实参 |
| 只有常量尺寸才传播 `known_*` | `maybeConstantDimsAttr`（`:157`） | 动态尺寸下标注缺失（合法，但失去优化信息） | `grep known_block_size` |

## 索引 op 与 CUDA 的逐项对应

| 概念 | MLIR op | CUDA 内建 | 类型 | 备注 |
| --- | --- | --- | --- | --- |
| grid 的 block 数 | `gpu.grid_dim x/y/z` | `gridDim.x/y/z` | `index` | 每个 block 读到的值相同 |
| 当前 block 编号 | `gpu.block_id x/y/z` | `blockIdx.x/y/z` | `index` | 范围 `[0, grid_dim)` |
| block 的线程数 | `gpu.block_dim x/y/z` | `blockDim.x/y/z` | `index` | 一个 block 内所有线程相同 |
| 当前 thread 编号 | `gpu.thread_id x/y/z` | `threadIdx.x/y/z` | `index` | 范围 `[0, block_dim)` |
| 当前 lane 编号 | `gpu.lane_id` | `laneid`（PTX） | `index` | Ch32 详述 |
| 线性全局编号 | 无专用 op | `blockIdx*blockDim+threadIdx` | `index` | 自己用 `arith` 组合 |

四个索引 op 都是 `GPU_IndexOp`（`GPUOps.td:43`），支持可选 `upper_bound`。`实测`：

```mlir
// /tmp/mlir-anatomy/ch31/bound.mlir
gpu.module @m {
  gpu.func @k() kernel {
    %b = gpu.block_id x upper_bound 8
    %g = gpu.grid_dim z upper_bound 2
    %d = gpu.block_dim x upper_bound 1024
    gpu.return
  }
}
```

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch31/bound.mlir
```

```text
%block_id_x = gpu.block_id x upper_bound 8
%grid_dim_z = gpu.grid_dim z upper_bound 2
%block_dim_x = gpu.block_dim x upper_bound 1024
```

`upper_bound` 是“运行时超过就有 UB”的承诺，不是截断。它给 `InferIntRangeInterface` 提供范围，便于后续化简。上面的输出是节选，实际还会打印 `%thread_id_y`。

## known_block_size / known_grid_size：编译期承诺

这两个是 `gpu.func` 上的属性，不是 op。定义在 `GPUOps.td:433`，约束在 `:341`：可空，非空时必须 3 个 `i32` 且每个 ≥1。语义在 `GPUOps.td:379` 起：

> 若内核带这些标注，用不同 block/grid 尺寸启动就是 **undefined behavior**。

outlining 只在尺寸是常量时写入。`实测` 对照：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
# 常量 4×4×4 grid，8×8×8 block
"$MLIR/mlir-opt" --gpu-kernel-outlining /tmp/mlir-anatomy/ch31/launch_const.mlir \
  | grep -E "known_|launch_func"
# 动态尺寸（函数参数）
"$MLIR/mlir-opt" --gpu-kernel-outlining /tmp/mlir-anatomy/ch31/launch_sizes.mlir \
  | grep -c known_block_size
```

```text
    gpu.launch_func  @kernel_kernel::@kernel_kernel blocks in (%c4, %c4, %c4) threads in (%c8, %c8, %c8)
    gpu.func @kernel_kernel() kernel attributes {known_block_size = array<i32: 8, 8, 8>, known_grid_size = array<i32: 4, 4, 4>}
0
```

第二条命令输出 `0`：动态尺寸不会写属性。这不是 bug，而是“无法证明”。

### 它不会替你常量折叠

`实测`：手写 `known_block_size`，再用 `--canonicalize`。即使 `gpu.block_dim x` 的结果已知，也不会变成 `arith.constant`。

```mlir
// /tmp/mlir-anatomy/ch31/known_use.mlir
gpu.module @m {
  gpu.func @k(%out: memref<4xi32>) kernel attributes {known_block_size = array<i32: 32, 4, 1>} {
    %bd = gpu.block_dim x
    %tid = gpu.thread_id x
    %sum = arith.addi %bd, %tid : index
    %c0 = arith.constant 0 : index
    %v = arith.index_cast %sum : index to i32
    memref.store %v, %out[%c0] : memref<4xi32>
    gpu.return
  }
}
```

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --canonicalize /tmp/mlir-anatomy/ch31/known_use.mlir
```

```text
%block_dim_x = gpu.block_dim x
%thread_id_x = gpu.thread_id x
%0 = arith.addi %block_dim_x, %thread_id_x : index
...
```

文档明确说这些事实“may be used to infer”，但 canonicalization 和默认常量折叠不做（`GPUOps.td:158` 起）。要利用它，得自己写 pattern 或走 range 分析。

`gpu.known_block_size` 也可以作为 discardable 属性挂在普通函数上（`GPUOps.td:386` 提到，但可能被丢弃）。`实测` 能 parse：

```mlir
func.func @f() attributes {gpu.known_block_size = array<i32: 32, 1, 1>} { return }
```

## launch_func 的符号契约

`launch_func`（`GPUOps.td:611`）是 host 侧对 device 二进制的调用。最小手写形态：

```mlir
// /tmp/mlir-anatomy/ch31/launch_func.mlir
module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @k(%a: memref<16xf32>) kernel {
      %tid = gpu.thread_id x
      %v = arith.constant 1.0 : f32
      memref.store %v, %a[%tid] : memref<16xf32>
      gpu.return
    }
  }
  func.func @host(%a: memref<16xf32>) {
    %c16 = arith.constant 16 : index
    %c1 = arith.constant 1 : index
    gpu.launch_func @kernels::@k blocks in (%c1, %c1, %c1) threads in (%c16, %c1, %c1)
        args(%a : memref<16xf32>)
    return
  }
}
```

`实测` parse 通过，printer 会保留双空格：

```text
gpu.launch_func  @kernels::@k blocks in (%c1, %c1, %c1) threads in (%c16, %c1, %c1)  args(%arg0 : memref<16xf32>)
```

三个符号事实，缺一不可：

- `@kernels` 必须是 `gpu.module`；
- `@k` 必须带 `kernel`；
- 包住 host 的 module 必须有 `gpu.container_module`。三者都有对应的真实报错，见踩雷。

## op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| 索引 | `gpu.block_id` / `gpu.thread_id` / `gpu.grid_dim` / `gpu.block_dim` | 读 SPMD 三层编号/尺寸，返回 `index` | NVVM/ROCDL/SPIR-V lowering |
| 索引 | `gpu.lane_id` | 读 warp 内 lane 编号 | Ch32 的 shuffle/reduce |
| 启动 | `gpu.launch` | host 内联 SPMD region，含 12 个隐式参数 | `--gpu-kernel-outlining` |
| 启动 | `gpu.launch_func` | 按符号启动已 outline 的 kernel | GPU runtime / Ch33 lowering |
| 容器 | `gpu.module` | device 编译单元 | `--gpu-module-to-binary`、`--convert-gpu-to-nvvm` |
| 容器 | `gpu.func` | device 函数；`kernel` 才可从 host 启动 | NVVM/ROCDL/SPIR-V |
| 终止 | `gpu.terminator` | launch region 终止符 | outlining 会换成 `gpu.return` |
| 终止 | `gpu.return` | `gpu.func` 返回 | device lowering |
| 属性 | `known_block_size` / `known_grid_size` | 启动尺寸的编译期承诺（UB 契约） | range 分析、专用 pattern |

PTX/SASS 部分是 `guided`：本 MLIR 构建未注册 NVPTX target，不在 in-tree 路径伪造输出。拿到 NVVM IR 后，需要 `nvptx64-nvidia-cuda` target 与 `llc`/`ptxas` 才能看到 PTX 和 SASS；步骤见练习 4。

## 踩雷集锦

1. **launch region 忘了 `gpu.terminator`**
   错误：body 最后一条是 `gpu.thread_id`。
   真实报错：`error: block with no terminator, has %1 = "gpu.thread_id"...`。
   正确：region 最后写 `gpu.terminator`；它和 device 函数的 `gpu.return` 不是一回事。

2. **把 `gpu.return` 写进 launch**
   错误：`gpu.launch { ... gpu.return }`。
   真实报错：`error: 'gpu.return' op expects parent op 'gpu.func'`。
   正确：launch 用 `gpu.terminator`，outlining 后自动变成 `gpu.return`。

3. **grid/block 尺寸用 `i32` 常量**
   错误：`%c1 = arith.constant 1 : i32` 传给 `blocks(...) in (...)`。
   真实报错：`use of value '%c1' expects different type than prior uses: 'index' vs 'i32'`。
   正确：六个尺寸都用 `index`；需要 `i32` 的地方显式 `arith.index_cast`。

4. **`launch_func` 外层 module 缺 `gpu.container_module`**
   真实报错：`expected the closest surrounding module to have the 'gpu.container_module' attribute`。
   正确：手写容器时加 `module attributes {gpu.container_module}`；跑 outlining 会自动加。

5. **kernel 函数漏了 `kernel` 属性**
   真实报错：`kernel function is missing the 'gpu.kernel' attribute`。
   正确：`gpu.func @k(...) kernel { ... }`；普通 `gpu.func` 只能被 device 代码调用。

6. **`known_block_size` 不是 3 个元素，或含 0**
   真实报错：`attribute 'known_block_size' failed to satisfy constraint: i32 dense array attribute with 3 elements (if present) and all elements >= 1`。
   正确：`array<i32: 32, 4, 1>`；维度不用时写 `1`，不能写 `0`。

7. **以为 canonicalize 会把 `gpu.block_dim` 折成常量**
   后果：IR 里仍是 `gpu.block_dim x`，只是死代码被 DCE；误判“优化没生效”。
   正确：`known_*` 只提供推理依据，默认折叠器不消费（`GPUOps.td:158`）。

8. **动态尺寸却假设 `known_block_size` 存在**
   后果：`grep known_block_size` 为空，基于属性的调度/pass 不触发。
   正确：只有常量尺寸才传播；动态场景改用 `upper_bound` 或运行时判断。

9. **把 `gpu.launch` 直接送进 device lowering**
   后果：NVVM/ROCDL 只处理 `gpu.module` 里的 `gpu.func`，`launch` 留在 host 侧无人认领。
   正确：先 `--gpu-kernel-outlining`，再对 `gpu.module` 跑目标 lowering（Ch33）。

## 动手练习

1. **改尺寸，读属性**。先验证当前文件（grid 4×4×4、block 8×8×8），再把 grid 改成 `(2, 3, 1)`、block 改成 `(64, 1, 1)` 重跑。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --gpu-kernel-outlining /tmp/mlir-anatomy/ch31/launch_const.mlir \
  | grep -E "known_block_size|known_grid_size"
```

期望：当前文件输出 `8, 8, 8` / `4, 4, 4`；改完输出 `64, 1, 1` / `2, 3, 1`。

2. **数索引 op**。对 `launch.mlir` 的产物统计每个索引 op 出现次数，解释注入的 12 个来自哪里，以及为什么 grep 计数是 13。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --gpu-kernel-outlining /tmp/mlir-anatomy/ch31/launch.mlir \
  | grep -cE "gpu\.(block_id|thread_id|grid_dim|block_dim)"
```

期望：13 = outlining 注入的 12 个 + body 原有的 1 个 `gpu.thread_id x`。

3. **制造 container 错误**。删掉 `launch_func.mlir` 第一行的 `gpu.container_module`，记录完整报错，再加回去确认通过。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
sed 's/ attributes {gpu.container_module}//' /tmp/mlir-anatomy/ch31/launch_func.mlir > /tmp/mlir-anatomy/ch31/no_container.mlir
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch31/no_container.mlir 2>&1 | head -2
```

4. **`guided`：从 NVVM 到 PTX**。前半步已验证：outlining 后转 NVVM，device 函数里出现特殊寄存器读取。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --gpu-kernel-outlining --convert-gpu-to-nvvm /tmp/mlir-anatomy/ch31/launch_args.mlir \
  | grep "sreg.tid"
```

```text
%7 = nvvm.read.ptx.sreg.tid.x range <i32, 0, 16> : i32
```

再往下是 `guided`：本机未验证 nvptx 后端，也不伪造 PTX/SASS。预期路径是把 `gpu.module` 里的 `llvm.func` 取出（或用 GPU offloading pipeline），经 `llc -mtriple=nvptx64-nvidia-cuda -mcpu=sm_90` 生成 PTX，再用 `ptxas`/`cuobjdump` 得到 SASS。

## 本章重点整理

- **三层索引**：`grid_dim`（grid 里几个 block）、`block_id`（当前 block）、`block_dim`（block 里几个线程）、`thread_id`（当前线程），全部返回 `index`。
- **`gpu.launch` 的 body 有 12 个参数**：3 block id + 3 thread id + 3 grid size + 3 block size。
- **launch 用 `gpu.terminator`**，device 函数用 `gpu.return`；两者父 op 不同。
- **outlining 是编译边界**：`gpu.launch` → `gpu.container_module` + `gpu.module/gpu.func` + `gpu.launch_func`。
- **捕获值变成 kernel 参数**，调用点变成 `args(...)`。
- **`known_block_size`/`known_grid_size` 只在常量尺寸时生成**，是 UB 契约，不是常量折叠。
- **`launch_func` 的三个符号条件**：`gpu.module`、`kernel` 属性、外层 `gpu.container_module`。
- **PTX/SASS 需要额外 target**，本机只验证到 NVVM 之前。

## 自我检核

- [ ] 能默写 `gpu.launch` 的 blocks/threads 语法和终止符
- [ ] 能说出 body 12 个参数的顺序
- [ ] 能把四个索引 op 对应到 CUDA 内建变量
- [ ] 能解释为什么 outlining 后出现 12 个索引 op
- [ ] 能读出 `known_block_size` 来自哪个 launch 实参
- [ ] 能解释动态尺寸为什么不生成 `known_*`
- [ ] 能列出 `launch_func` 的三个符号条件
- [ ] 知道 `known_*` 不参与默认常量折叠

## 延伸阅读

- **[MLIR 源码：`GPUOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/GPU/IR/GPUOps.td)**
  - **读哪里**：`:147`–`:235` 的四个索引 op，`:341` 的属性约束，`:351` 的 `GPUFuncOp`，`:611` 的 `LaunchFuncOp`，`:815` 的 `LaunchOp`（`:848` 的 12 参数说明）。
  - **学什么**：每个 op 的语法、verifier 与 region 契约。
  - **和本章的关联**：本章所有语法与报错都来自这些定义。

- **[MLIR 源码：`KernelOutlining.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/GPU/Transforms/KernelOutlining.cpp)**
  - **读哪里**：`:50` 的索引注入，`:157` 的常量尺寸提取，`:177` 的 outline 主流程，`:284` 的调用点替换，`:335` 的 pass。
  - **学什么**：launch 到 launch_func 的每一步 IR 变换。
  - **和本章的关联**：outlining 产物的每个细节都能在这里找到出处。

- **[MLIR 文档：GPU Dialect](https://github.com/llvm/llvm-project/blob/main/mlir/docs/Dialects/GPU.md)**
  - **读哪里**：开头的执行模型与 `gpu.module`/`gpu.func` 说明。
  - **学什么**：方言的设计意图与 host/device 分层。
  - **和本章的关联**：补足源码注释之外的整体视角。

- **[MLIR 源码：`LowerGpuOpsToNVVMOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/GPUToNVVM/LowerGpuOpsToNVVMOps.cpp)**
  - **读哪里**：索引 op 与 barrier/shuffle 的 lowering pattern。
  - **学什么**：本章的抽象如何落到 `nvvm.read.ptx.sreg.*`。
  - **和本章的关联**：Ch33 的前置阅读。

---

grid/block/thread 只解决了“谁在执行”。同一个 block 内的线程如何同步、如何在 warp 内交换数据、共享内存放在哪个地址空间，是下一章的内容。

→ [Ch 32 Warp 原语与 GPU 内存：barrier、shuffle、reduce 与 shared memory](./32-gpu-warp-and-memory.md)
