# Ch 32 Warp 原语与 GPU 内存：barrier、shuffle、reduce 与 shared memory

> **目标**：能对 `gpu.barrier`、`gpu.shuffle`、`gpu.all_reduce`、`gpu.subgroup_reduce`、`gpu.lane_id`、`gpu.warp_execute_on_lane_0` 写出合法 IR 并说清作用域；能预测每个原语在 `--convert-gpu-to-nvvm` 下变成什么（或为什么失败）；能用 workgroup attribution 与 `gpu.dynamic_shared_memory` 两种方式表达 shared memory，并解释地址空间 3。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

> **证据**：`实测` 为本次会话真实命令与输出；`文件:行号` 为已核对源码；真实 GPU 执行与 PTX/SASS 标 `guided`。

## 为什么需要这个？

Ch31 解决了“谁在执行”。这一章解决“它们之间怎么配合”。GPU 的性能主要花在三件事上：

1. **同步**：block 内的线程要在读写 shared memory 前后对齐，否则读到半成品。
2. **交换**：warp 内的 32 个 lane 想互相拿值（归约、扫描、广播），只能靠 shuffle，不能靠普通 load/store。
3. **共享内存**：它是 block 私有的暂存区，地址空间不是 0，生命周期也不是函数级。

GPU 方言把这些做成目标无关原语，但**lowering 支持并不齐**。同样是归约：

- `gpu.subgroup_reduce add %v uniform`（i32，开 `has-redux`）→ 一条 `nvvm.redux.sync`；
- `gpu.all_reduce add %v uniform` → 展开成一串 `nvvm.shfl.sync` 加 barrier 和 workgroup buffer；
- 非 uniform 的 `gpu.all_reduce` → `--convert-gpu-to-nvvm` 直接 legalize 失败；
- `gpu.warp_execute_on_lane_0` → 本构建没有任何 NVVM pattern，必须走别的路径。

## 先建立直觉：一个 block 的时间线与内存层

一个 `blockDim = 64` 的 block 含两个 warp。三种原语的作用域完全不同：

```text
 block (workgroup) ─────────────────────────────────────────────
 ┌ warp 0: lane 0 .. lane 31 ────────────────────────────────┐
 │  gpu.lane_id ──► 0..31                                    │
 │  gpu.shuffle ──► 只在 32 lane 内换值                      │
 │  gpu.subgroup_reduce ──► 结果在 32 lane 内一致            │
 └───────────────────────────────────────────────────────────┘
 ┌ warp 1: lane 0 .. lane 31 ────────────────────────────────┐
 │  同上，但与 warp 0 没有 lane 级通信                       │
 └───────────────────────────────────────────────────────────┘
             │
             │  gpu.barrier  （整个 workgroup 一起到齐）
             ▼
   shared memory: memref<..., #gpu.address_space<workgroup>>
   NVVM 侧地址空间 3；静态分配或 dynamic_shared_memory
```

作用域速记：

```text
lane_id / shuffle        : 1 个 subgroup（通常 32 lane）
subgroup_reduce          : 1 个 subgroup
warp_execute_on_lane_0   : 1 个 subgroup，region 只在 lane 0 跑
all_reduce               : 1 个 workgroup（block 内所有 warp）
barrier                  : 默认 1 个 workgroup，可收窄到 subgroup/cluster
```

## 同步：gpu.barrier

`BarrierOp` 在 `GPUOps.td:1445`，`scope` 默认 `Workgroup`（`:1450`）。语义是：所有 work item 到达同一个动态实例，且此前的内存访问对作用域内可见。

三种常用形态，`实测` 都能 parse：

```mlir
// /tmp/mlir-anatomy/ch32/extras.mlir（节选）
gpu.barrier
gpu.barrier memfence [#gpu.address_space<workgroup>]
gpu.barrier scope <subgroup>
```

`memfence` 限定需要可见的地址空间；`memfence []` 表示纯执行同步，不承诺内存可见性。`scope <subgroup>` 把同步收窄到一个 subgroup（通常是一个 warp）。

默认 workgroup barrier 在 NVVM 侧就是一条 `nvvm.barrier`。`实测`（`nvvm_shfl.mlir` 的产物）：

```text
%25 = nvvm.shfl.sync down %23, %18, %13, %24 : f32 -> f32
nvvm.barrier
```

verifier 不检查收敛性（`GPUDialect.cpp:1386` 只做 scope 检查）。**它不检查所有线程是否真的都会到达**。把 `gpu.barrier` 放进只对部分 lane 成立的分支，是教科书级的死锁/UB，编译器不会拦你。

## warp 内通信：lane_id 与 shuffle

### gpu.lane_id

`LaneIdOp` 在 `GPUOps.td:236`，返回 `index`，可选 `upper_bound`。没有 `upper_bound` 时仍假定范围 `[0, 128)`（target-independent 上限）。

`实测`：单独使用并 cast 后，NVVM 直接读特殊寄存器（节选）。

```mlir
// /tmp/mlir-anatomy/ch32/nvvm_lane.mlir（gpu.module @m 内，节选）
gpu.func @k(%out: memref<64xi32>) kernel {
  %tid = gpu.thread_id x
  %lane = gpu.lane_id
  %li = arith.index_cast %lane : index to i32
  memref.store %li, %out[%tid] : memref<64xi32>
  gpu.return
}
```

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --convert-gpu-to-nvvm /tmp/mlir-anatomy/ch32/nvvm_lane.mlir
```

```text
%6 = nvvm.read.ptx.sreg.tid.x : i32
%8 = nvvm.read.ptx.sreg.laneid range <i32, 0, 32> : i32
```

注意 `range <i32, 0, 32>`：这是 `InferIntRangeInterface` 给出的范围，后续可以做位宽/掩码优化。

### gpu.shuffle

`ShuffleOp` 在 `GPUOps.td:1333`。它返回两个值：`shuffleResult` 和 `valid`（`i1`）。四个模式：

| 模式 | lane k 拿到谁的值 | 备注 |
| --- | --- | --- |
| `xor` | lane `k ^ offset` | 在 `width` 内成对交换 |
| `down` | lane `k + offset` | `>= width` 时值为 poison，`valid=false` |
| `up` | lane `k - offset` | `< 0` 时值为 poison，`valid=false` |
| `idx` | lane `offset`（绝对索引） | `offset = 0` 即从 lane 0 广播 |

`实测` parse（`prims.mlir` 节选）：

```mlir
%c0i = arith.constant 0 : i32
%c32 = arith.constant 32 : i32
%sh, %valid = gpu.shuffle xor %v, %c0i, %c32 : f32
```

`实测` NVVM 转换（`down` 模式，`nvvm_shfl.mlir` 的真实产物，省略无关行）：

```text
%12 = llvm.mlir.constant(32 : i32) : i32
%13 = llvm.mlir.constant(1 : i32) : i32
...
%20 = llvm.mlir.constant(-1 : i32) : i32
%23 = llvm.lshr %20, %22 : i32
%24 = llvm.sub %12, %19 : i32
%25 = nvvm.shfl.sync down %23, %18, %13, %24 : f32 -> f32
nvvm.barrier
```

`width` 不是直接传给硬件，而是换算成 `activeMask`（`(-1) >> (32 - width)`）和 `maskAndClamp`（`width - 1`，`up` 模式是 `32 - width`）。这段算法写在 `LowerGpuOpsToNVVMOps.cpp:190` 的注释里。

## 归约：all_reduce 与 subgroup_reduce

### gpu.all_reduce：workgroup 级

`AllReduceOp` 在 `GPUOps.td:1191`。结果对 workgroup 内所有 work item 相同。两种写法等价：

```mlir
%1 = gpu.all_reduce add %0 {} : (f32) -> f32
%2 = gpu.all_reduce %0 {
^bb(%lhs: f32, %rhs: f32):
  %sum = arith.addf %lhs, %rhs : f32
  gpu.yield %sum : f32
} : (f32) -> f32
```

`uniform` 是可选的 UnitAttr，但 **NVVM 路径强制要求它**。`实测`：不加 `uniform` 时，`--convert-gpu-to-nvvm` 报：

```text
error: failed to legalize operation 'gpu.all_reduce' that was explicitly marked illegal
```

原因在 `AllReduceLowering.cpp:358`：rewriter 遇到非 uniform 的 `all_reduce` 直接中断，不生成任何替换。

加上 `uniform` 后，`all_reduce` 被改写成“subgroup_reduce → 写 workgroup buffer → barrier → 第一个 subgroup 再归约 → barrier → 读回”，算法写在 `AllReduceLowering.cpp:38` 的注释里。`实测`：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --convert-gpu-to-nvvm /tmp/mlir-anatomy/ch32/allreduce_uniform.mlir \
  | grep -c "nvvm.shfl.sync"
"$MLIR/mlir-opt" --convert-gpu-to-nvvm /tmp/mlir-anatomy/ch32/allreduce_uniform.mlir \
  | grep -c "nvvm.barrier"
```

```text
20
2
```

产物里同时出现 workgroup buffer 和 `ntid` 读取：

```text
llvm.mlir.global internal @__wg_k_0() {addr_space = 3 : i32} : !llvm.array<32 x i32>
%37 = nvvm.read.ptx.sreg.ntid.x : i32
%40 = nvvm.read.ptx.sreg.ntid.y : i32
%43 = nvvm.read.ptx.sreg.ntid.z : i32
```

这里有个容易误解的点：`all_reduce` 在 NVVM 下**没有**单条 redux 指令可用（至少这条路径没有），它是用 20 条 `shfl.sync` 展开的。想让硬件 redux 生效，要用下面的 `subgroup_reduce` 且满足类型/`has-redux` 条件。

### gpu.subgroup_reduce：subgroup 级

`SubgroupReduceOp` 在 `GPUOps.td:1240`。默认一个 subgroup 一个 cluster；`cluster(size = N, stride = S)` 把 subgroup 切成多个 cluster 并行归约。支持标量和 1-D vector。

`实测`：`i32` + `uniform` + `--convert-gpu-to-nvvm='has-redux'` 得到单条 redux（节选）。

```mlir
// /tmp/mlir-anatomy/ch32/nvvm_redux.mlir
%v = memref.load %in[%tid] : memref<64xi32>
%sr = gpu.subgroup_reduce add %v uniform : (i32) -> i32
```

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --convert-gpu-to-nvvm='has-redux' /tmp/mlir-anatomy/ch32/nvvm_redux.mlir \
  | grep -E "redux|tid.x"
```

```text
%12 = nvvm.read.ptx.sreg.tid.x : i32
%17 = llvm.mlir.constant(-1 : i32) : i32
%18 = nvvm.redux.sync add %16, %17 : i32 -> i32
```

redux 路径有三个类型/收敛门槛（`LowerGpuOpsToNVVMOps.cpp:161`–`:169`），另需开启 `has-redux`：

1. 不能有 `cluster_size`；
2. 必须 `uniform`；
3. 值类型必须是 `i32`。

`f32` 不满足第 3 条。`实测` 用 `f32` 跑同一条命令（关键行）：

```text
error: failed to legalize operation 'gpu.subgroup_reduce' that was explicitly marked illegal
```

注释里写的 match failure 是 “unsupported data type”，但 pass 对外只显示 legalize 失败。`实测`：不带 `has-redux` 的 `subgroup_reduce` 同样 legalize 失败，与元素类型无关。f32 要归约，先用 `--test-gpu-subgroup-reduce-lowering='expand-to-shuffles'` 展成 5 条 xor shuffle（offset 1/2/4/8/16），或自己写 shuffle。

## warp_execute_on_lane_0：把向量代码塞进一个 lane

`WarpExecuteOnLane0Op` 在 `GPUOps.td:3229`。语义：region 只在 `laneid == 0` 时执行；operand 是每个 lane 各自持有的值，region 参数是“lane 0 视角下的聚合值”；`gpu.yield` 的结果再分发回所有 lane。

`实测` parse（`warp.mlir` 节选，相同类型表示不做分布，即广播）：

```mlir
%w = gpu.warp_execute_on_lane_0(%lane)[32] args(%v : f32) -> (f32) {
^bb0(%arg: f32):
  %sv = arith.addf %arg, %arg : f32
  gpu.yield %sv : f32
}
```

verifier 的规则（`GPUDialect.cpp:2410`）：

- args 个数 == region 参数个数；
- body 必须以 `gpu.yield` 结束；
- yield 操作数个数 == 结果个数；
- 边界类型必须满足分布关系：shape 比例乘积 == `warp_size`。

最后一条来自 `verifyDistributedType`（`:2375`）：**类型完全相同 = 不分布**，直接放行；否则两边都必须是 vector，rank 和元素类型一致，逐维 `expanded % distributed == 0`，且所有比例乘积等于 `warp_size`。

`实测`：这个 op 不能直接 `--convert-gpu-to-nvvm`。

```text
error: failed to legalize operation 'gpu.warp_execute_on_lane_0' that was explicitly marked illegal
```

本构建里没有 `gpu.warp_execute_on_lane_0` 的 NVVM pattern。正确路径是先在更上层做 vector→SPMD 分布（或改写成 `scf.if` + 显式 shuffle/共享内存），再 lowering。这部分标 `guided`，见练习 3。

## 共享内存：地址空间 3

GPU 的 shared memory 在 NVVM 里是地址空间 3。MLIR 用 `#gpu.address_space<workgroup>` 表达，NVVM 转换时落成 `addr_space = 3`。

### 静态 workgroup attribution

`gpu.func` 可以在签名后声明 `workgroup(...)`，生命周期跟随 kernel。

```mlir
// /tmp/mlir-anatomy/ch32/shared_static_attr.mlir（gpu.module @m 内，节选）
gpu.func @k(%out: memref<64xf32>)
    workgroup(%sh: memref<64xf32, #gpu.address_space<workgroup>>) kernel {
  %tid = gpu.thread_id x
  %v = arith.constant 1.0 : f32
  memref.store %v, %sh[%tid] : memref<64xf32, #gpu.address_space<workgroup>>
  gpu.barrier
  %w = memref.load %sh[%tid] : memref<64xf32, #gpu.address_space<workgroup>>
  memref.store %w, %out[%tid] : memref<64xf32>
  gpu.return
}
```

`实测` parse 通过。转 NVVM 后，attribution 变成模块级 global（节选）：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --convert-gpu-to-nvvm /tmp/mlir-anatomy/ch32/shared_static_attr.mlir
```

```text
llvm.mlir.global internal @__wg_k_0() {addr_space = 3 : i32} : !llvm.array<64 x f32>
%6 = llvm.mlir.addressof @__wg_k_0 : !llvm.ptr<3>
```

名字是 `<func>_<index>`，地址空间 3，大小由 memref 形状决定。

### 动态 shared memory

大小在 launch 时才知道时，用 `gpu.dynamic_shared_memory`（`GPUOps.td:583`）拿基址，再 `memref.view` 成具体类型。

```mlir
// /tmp/mlir-anatomy/ch32/shared_dyn.mlir（gpu.module @m 内，节选）
%c0 = arith.constant 0 : index
%base = gpu.dynamic_shared_memory : memref<?xi8, #gpu.address_space<workgroup>>
%sh = memref.view %base[%c0][]
    : memref<?xi8, #gpu.address_space<workgroup>>
      to memref<64xf32, #gpu.address_space<workgroup>>
```

`实测` 转 NVVM（关键行）：

```text
llvm.mlir.global internal @__dynamic_shmem__0() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
%10 = llvm.mlir.addressof @__dynamic_shmem__0 : !llvm.ptr<3>
```

注意 `array<0 x i8>`：静态 IR 里不写大小，真正的字节数由 host 启动参数给。Ch31 的 `gpu.launch dynamic_shared_memory_size %c1024` 会把它带到 `gpu.launch_func` 上（本次会话已实测）。

### 两种写法的边界

| 形式 | IR | NVVM | 适用 |
| --- | --- | --- | --- |
| 静态 attribution | `gpu.func ... workgroup(%sh: memref<NxT, #gpu.address_space<workgroup>>)` | global `@__wg_*`，`addr_space=3` | 大小编译期已知 |
| 动态 | `gpu.dynamic_shared_memory` + `memref.view` | global `@__dynamic_shmem__*`，`array<0 x i8>` | 大小由 launch 决定 |

### 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| barrier 的同一动态实例必须被作用域内所有线程执行 | 语义约定，无 verifier | 死锁或 UB | 审查分支/循环 |
| `gpu.barrier` 默认 workgroup，不是 grid | `BarrierOp` 默认值（`GPUOps.td:1450`） | 误以为跨 block 同步，算法错 | 看 IR 或默认值 |
| shuffle 的 `width` 对所有 lane 一致，前 `width` lane 活跃 | 用户 | 结果未定义 | 检查调用点收敛性 |
| shuffle 的 offset/width 都是 `i32` | op 签名（`GPUOps.td:1335`） | parse 失败 | `mlir-opt` |
| `all_reduce` 必须 `uniform` 才能走 NVVM 重写 | `AllReduceLowering.cpp:358` | legalize 失败 | 看错误，补 `uniform` |
| `subgroup_reduce` redux 路径要求 i32、uniform、无 cluster、开 `has-redux` | `LowerGpuOpsToNVVMOps.cpp:161` | legalize 失败 | 看错误，换类型/去 cluster |
| `warp_execute_on_lane_0` 边界 shape 比例乘积 == warp_size | verifier（`GPUDialect.cpp:2402`） | verifier 报错 | `mlir-opt` |
| dynamic shared memory 必须是 `memref<?xi8, #gpu.address_space<workgroup>>` | verifier（`GPUDialect.cpp:2238`） | verifier 报错 | `mlir-opt` |
| dynamic shared memory 的字节数必须在 launch 声明 | 用户/host | 越界或 UB | 对照 `launch_func` |
| shared memory 用 `#gpu.address_space<workgroup>`，不是整数 3 | `GPUBase.cpp:164` 的 helper 只认 attr | 部分 verifier 报错 | 统一写 attr 形式 |

## op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| 同步 | `gpu.barrier` | workgroup/subgroup/cluster 内到达并可见 | `nvvm.barrier`、ROCDL barrier |
| lane 查询 | `gpu.lane_id` | subgroup 内编号，`index` | shuffle 地址、掩码计算 |
| 交换 | `gpu.shuffle` | 在 `width` 个 lane 间按 xor/down/up/idx 取值 | warp 归约、扫描、广播 |
| 归约 | `gpu.subgroup_reduce` | subgroup/cluster 内归约 | `nvvm.redux.sync`；否则需先展开 |
| 归约 | `gpu.all_reduce` | workgroup 内归约 | subgroup_reduce + shared buffer |
| 结构化 | `gpu.warp_execute_on_lane_0` | region 只在 lane 0 执行，边界自动分布 | vector→SPMD 转换 |
| 内存 | `gpu.dynamic_shared_memory` | 取动态 shared memory 基址 | `memref.view` |
| 内存 | `workgroup(...)` attribution | 静态 shared memory 参数 | NVVM global `addr_space=3` |

## 踩雷集锦

1. **`gpu.all_reduce` 忘了 `uniform`**
   错误：`gpu.all_reduce add %v {} : (i32) -> i32` 直接转 NVVM。
   真实报错：`failed to legalize operation 'gpu.all_reduce' that was explicitly marked illegal`。
   正确：确认全 workgroup 收敛后写 `uniform`；否则自己用 shuffle/共享内存实现。

2. **`gpu.subgroup_reduce` 用 f32 + `has-redux`**
   真实报错：`failed to legalize operation 'gpu.subgroup_reduce' ...`（内部原因是 “unsupported data type”）。
   正确：redux 只支持 i32；f32 先用 test pass 展成 shuffle，或手写 shuffle。

3. **`gpu.dynamic_shared_memory` 用整数 3**
   错误：`memref<?xi8, 3>`。
   真实报错：`address space must be address_space<workgroup>`。
   正确：写 `memref<?xi8, #gpu.address_space<workgroup>>`；helper 只认 attr（`GPUBase.cpp:164`）。

4. **动态 shared memory 的类型不是 `memref<?xi8>`**
   错误：`gpu.dynamic_shared_memory : memref<64xf32, 3>`。
   真实报错：`result #0 must be 1D memref of 8-bit signless integer values`。
   正确：先拿 `memref<?xi8>` 基址，再用 `memref.view` 转成目标类型。

5. **`gpu.warp_execute_on_lane_0` 直接转 NVVM**
   真实报错：`failed to legalize operation 'gpu.warp_execute_on_lane_0' ...`。
   正确：先做 vector→SPMD 分布或改写成 `scf.if` + shuffle/共享内存，再 lowering。

6. **`gpu.shuffle` 少写 offset/width**
   错误：`%sh, %ok = gpu.shuffle xor %v : f32`。
   真实报错：`expected ','`（parser 在等第二个操作数）。
   正确：`gpu.shuffle xor %v, %offset, %width : f32`，两个都是 `i32`。

7. **以为 `gpu.barrier` 能同步整个 grid**
   后果：block 之间没有 barrier 语义，算法在大 grid 下读到旧数据。
   正确：barrier 默认只到 workgroup；跨 block 只能靠 kernel 边界或原子/全局协议。

8. **以为 `gpu.all_reduce` 的结果跨 block 一致**
   后果：每个 block 各自得到自己 block 的部分和。
   正确：`all_reduce` 的范围是 workgroup；跨 block 归约要第二个 kernel 或 global atomic。

9. **dynamic shared memory 只在 device 侧申请，host 没给大小**
   后果：访问越过实际分配，UB 或运行时报错。
   正确：在 `gpu.launch`/`launch_func` 上用 `dynamic_shared_memory_size` 声明字节数。

## 动手练习

1. **对比 redux 与 shuffle 两条归约路径**。i32+uniform 在 `has-redux` 下得到 1 条 `nvvm.redux.sync`；不带 `has-redux` 会 legalize 失败。f32 版本先用 test pass 展成 shuffle。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --convert-gpu-to-nvvm='has-redux' /tmp/mlir-anatomy/ch32/nvvm_redux.mlir | grep -c "nvvm.redux.sync"
"$MLIR/mlir-opt" --test-gpu-subgroup-reduce-lowering='expand-to-shuffles' /tmp/mlir-anatomy/ch32/sr_f32.mlir | grep -c "gpu.shuffle"
```

期望：第一条 `1`；第二条 `5`（xor offset 1/2/4/8/16）。解释为什么 redux 只对 i32+uniform 生效。

2. **地址空间形式对照**。把 `shared_dyn.mlir` 里的 `#gpu.address_space<workgroup>` 换成 `3`，记录 verifier 报错；再换回 attr 形式确认通过。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
sed 's/#gpu.address_space<workgroup>/3/g' /tmp/mlir-anatomy/ch32/shared_dyn.mlir > /tmp/mlir-anatomy/ch32/shared_dyn_int.mlir
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch32/shared_dyn_int.mlir 2>&1 | head -3
```

3. **`guided`：跑到 PTX/SASS**。前半步已验证：redux 出现在 NVVM IR 里。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --convert-gpu-to-nvvm='has-redux' /tmp/mlir-anatomy/ch32/nvvm_redux.mlir \
  | grep "redux"
```

```text
%18 = nvvm.redux.sync add %16, %17 : i32 -> i32
```

再往下是 `guided`：本 MLIR 构建未注册 NVPTX target；PTX/SASS 的替代验证见 Ch33 补充实测。预期先把 device 函数从 `gpu.module` 取出、`--convert-nvvm-to-llvm`，再 `llc -mtriple=nvptx64-nvidia-cuda -mcpu=sm_90`；PTX 里应出现 `redux.sync.add.u32`，真实执行还需 CUDA runtime 加载。

## 本章重点整理

- **作用域决定语义**：shuffle/subgroup_reduce 是 warp 级，all_reduce/barrier 默认 workgroup 级。
- **`gpu.barrier` 不是 grid 级同步**，默认 scope 是 workgroup，可收窄到 subgroup。
- **shuffle 返回 `(value, valid)`**，`width` 换算成 active mask 与 clamp；越界 lane 得到 poison。
- **`gpu.subgroup_reduce` 的 redux 路径只吃 i32 + uniform + 无 cluster**；f32 需先展开成 shuffle。
- **`gpu.all_reduce` 必须 uniform 才能被 NVVM 路径重写**，产物是 shuffle + barrier + workgroup buffer。
- **`gpu.warp_execute_on_lane_0` 本构建没有 NVVM pattern**，必须先在更高层分布。
- **shared memory 用 `#gpu.address_space<workgroup>`**，NVVM 落地址空间 3；整数 3 过不了部分 verifier。
- **动态 shared memory 是 `array<0 x i8>` global**，实际大小由 launch 参数决定。

## 自我检核

- [ ] 能说出 subgroup/workgroup 各对应哪些原语，以及为什么没有 grid 级原语
- [ ] 能写出 `gpu.barrier` 的 memfence 与 scope 语法
- [ ] 能解释 shuffle 四个模式的 lane 映射与 `valid` 语义
- [ ] 能说出 `subgroup_reduce` 走 redux 的类型与收敛条件
- [ ] 能解释 `all_reduce` 为什么展开成 20 条 shuffle
- [ ] 能说出 `warp_execute_on_lane_0` 的 verifier 四条规则
- [ ] 能区分静态 workgroup attribution 与 dynamic shared memory
- [ ] 知道 shared memory 在 NVVM 里是地址空间 3

## 延伸阅读

- **[MLIR 源码：`GPUOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/GPU/IR/GPUOps.td)**
  - **读哪里**：`:236` 的 `LaneIdOp`，`:583` 的 `DynamicSharedMemoryOp`，`:1191` 的 `AllReduceOp`，`:1240` 的 `SubgroupReduceOp`，`:1333` 的 `ShuffleOp`，`:1445` 的 `BarrierOp`，`:3229` 的 `WarpExecuteOnLane0Op`。
  - **学什么**：每个原语的语法、作用域与 verifier 约束。
  - **和本章的关联**：本章所有 IR 形态与报错都来自这些定义。

- **[MLIR 源码：`AllReduceLowering.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/GPU/Transforms/AllReduceLowering.cpp)**
  - **读哪里**：`:38` 的三段式算法注释，`:358` 的 uniform 强制检查，`:377` 的 pattern 注册。
  - **学什么**：`all_reduce` 如何拆成 subgroup_reduce + shared buffer + barrier。
  - **和本章的关联**：解释 20 条 shuffle 与两个 barrier 的来源。

- **[MLIR 源码：`LowerGpuOpsToNVVMOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/GPUToNVVM/LowerGpuOpsToNVVMOps.cpp)**
  - **读哪里**：`:154` 的 subgroup_reduce→redux，`:190` 的 shuffle mask 推导，`:425` 的 barrier，`:555` 的 in-dialect rewrite，`:603` 的 `has-redux` 开关。
  - **学什么**：每个原语在 NVVM 下的真实落点与失败条件。
  - **和本章的关联**：本章的 NVVM 输出与 legalize 报错都对应这些 pattern。

- **[MLIR 文档：GPU Dialect](https://github.com/llvm/llvm-project/blob/main/mlir/docs/Dialects/GPU.md)**
  - **读哪里**：warp-level 原语与 memory space 小节。
  - **学什么**：方言层面的语义约定，补足源码注释。
  - **和本章的关联**：理解为什么 shared memory 要单独建模。

---

warp 原语解决“block 内怎么配合”。下一步是把整个 `gpu.module` 变成 NVVM/ROCDL/SPIR-V：kernel 签名、runtime 调用、target 选择。

→ [Ch 33 GPU Lowering：GPU→NVVM/ROCDL/SPIRV](./33-gpu-lowering.md)
