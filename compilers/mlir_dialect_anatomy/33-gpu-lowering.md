# Ch 33 GPU→NVVM/ROCDL/SPIRV：三条 device lowering 路径

> **目标**：能画出 NVVM / ROCDL / SPIR-V 三条路径的 pass 链并说出每条的产物类型；能在本机跑通 `--gpu-kernel-outlining → --convert-gpu-to-nvvm → --convert-nvvm-to-llvm`，从输出解释 `nvvm.kernel`、`nvvm.maxntid`、`nvvm.read.ptx.sreg.*` 各自的来源；能说清 `gpu.launch_func` 为什么不在任何 pass 里变成 runtime call，而是在 `mlir-translate` 阶段变成 `mgpuLaunchKernel`。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

> **证据**：`实测` 为本次会话真实命令与输出；`源码依据` 为已 `grep -n` 核对的行号；完整 pipeline 的 PTX/SASS 标 `guided`；单个 device kernel 的 PTX→SASS→T4 执行已实测（见本章“补充实测”），因为本 MLIR 构建未注册 NVPTX target。

## 为什么需要这个？

到 Ch32 结束，`gpu.module` 里的代码仍然是**目标无关**的：`gpu.thread_id`、`gpu.barrier`、`gpu.shuffle` 都还没有落到任何指令集。真正生成设备代码时，必须选一条后端：

1. **NVVM**：NVIDIA，产物是 LLVM IR + `nvvm.*` 内建，最终由 NVPTX 后端生成 PTX。
2. **ROCDL**：AMD，产物是 LLVM IR + `rocdl.*`（`workitem.id`、`wavefrontsize` 等）。
3. **SPIR-V**：Vulkan/OpenCL/WebGPU，产物是 `spirv.module`，不是 LLVM IR。

三条路径的输入完全相同（`gpu.module`），分叉点只在“目标属性 + 一个 conversion pass”。难点不在 pass 名字，而在三件事：

- **属性从哪来**：`nvvm.maxntid` 不是随便写的，它来自 outlining 写下的 `known_block_size`；
- **哪些 op 会留下来**：`--convert-nvvm-to-llvm` 只处理“没有 LLVM intrinsic”的 PTX builder，`sreg` 读取会原样保留；
- **host 侧何时才变 runtime call**：`gpu.launch_func` 在所有 pass 跑完后仍然存在，直到翻译阶段才被替换。

一句话：**目标属性决定后端，pass 链决定 IR 形态，翻译阶段决定 runtime ABI。**

## 先建立直觉：一个 gpu.module，三个出口

```text
                    gpu.module @k [#target]
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
  #nvvm.target        #rocdl.target        module: spirv.target_env
        │                    │             func: spirv.entry_point_abi
        ▼                    ▼                    ▼
 convert-gpu-to-nvvm  convert-gpu-to-rocdl  convert-gpu-to-spirv
        │                    │                    │
        ▼                    ▼                    ▼
 llvm.func + nvvm.*    llvm.func + rocdl.*   spirv.module / spirv.func
        │                    │                    │
        ▼                    ▼                    ▼
 (guided) llc/ptxas     (guided) llc/amdclang  spirv-serialized / Vulkan
 = PTX / cubin          = GCN / HSACO
```

host 侧是另一条线，和三条后端都无关：

```text
 func.func @host
   └─ gpu.launch_func @k::@k
        │  --gpu-to-llvm        （把实参改成 LLVM 类型，仍是 launch_func）
        │  --gpu-module-to-binary（gpu.module → gpu.binary，需要 target）
        ▼
 mlir-translate --mlir-to-llvmir
   └─ mgpuModuleLoad / mgpuModuleGetFunction / mgpuLaunchKernel ...
```

## 三条路径：输入、pass、产物

| 目标 | 需要的属性 | pass 链 | 产物 | 本机状态 |
| --- | --- | --- | --- | --- |
| NVVM | `#nvvm.target<chip = "sm_90">`（binary 阶段必需） | outlining → `--convert-gpu-to-nvvm` → `--convert-nvvm-to-llvm` | `llvm.func` + `nvvm.*` + `llvm.inline_asm` | 实测到 LLVM；PTX/cubin 为 guided |
| ROCDL | `#rocdl.target<chip = "gfx942">` + `--convert-gpu-to-rocdl='arch=gfx942'` | outlining → `--convert-gpu-to-rocdl` | `llvm.func` + `rocdl.*` | 实测 |
| SPIR-V | module 上 `spirv.target_env`；kernel 上 `spirv.entry_point_abi` | `--convert-gpu-to-spirv` | `spirv.module` + `spirv.func` | 实测（设备侧 IR） |

三条不是“任选其一”，但门槛不同：NVVM 的转换 pass **可以**在没有 target 属性时运行（实测），属性只在 `--gpu-module-to-binary` 阶段被读取；SPIR-V 的 `--convert-gpu-to-spirv` 则直接检查 module-level `spirv.target_env`。

## NVVM 路径（实测）

### 第一步：outlining 给出 gpu.module

`实测`：从 `gpu.launch` 开始，跑 outlining。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --gpu-kernel-outlining /tmp/mlir-anatomy/ch33/saxpy.mlir
```

```text
module attributes {gpu.container_module} {
  func.func @host(%arg0: memref<256xf32>, %arg1: memref<256xf32>, %arg2: memref<256xf32>) {
    ...
    gpu.launch_func  @host_kernel::@host_kernel blocks in (%c1, %c1, %c1) threads in (%c256, %c1, %c1)  args(%arg0 : memref<256xf32>, %arg1 : memref<256xf32>, %arg2 : memref<256xf32>)
  }
  gpu.module @host_kernel {
    gpu.func @host_kernel(%arg0: memref<256xf32>, %arg1: memref<256xf32>, %arg2: memref<256xf32>) kernel attributes {known_block_size = array<i32: 256, 1, 1>, known_grid_size = array<i32: 1, 1, 1>} {
```

五个可引用的位置（Ch31 已展开，这里只留坐标）：12 个隐式参数替换在 `KernelOutlining.cpp:66`，捕获值收集在 `:188`，`setKernel(true)` 在 `:202`，`known_*` 写入在 `:209`/`:212`，`gpu.launch` → `gpu.launch_func` 在 `:284`，容器属性在 `:397`。

### 第二步：convert-gpu-to-nvvm

`实测`：attach target，再转换。

```bash
"$MLIR/mlir-opt" --gpu-kernel-outlining \
  --nvvm-attach-target='chip=sm_90' \
  --convert-gpu-to-nvvm /tmp/mlir-anatomy/ch33/saxpy.mlir
```

```text
  gpu.module @host_kernel [#nvvm.target<chip = "sm_90">] {
    llvm.func @host_kernel(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64, %arg3: i64, %arg4: i64, %arg5: !llvm.ptr, ...) attributes {gpu.kernel, gpu.known_block_size = array<i32: 256, 1, 1>, gpu.known_grid_size = array<i32: 1, 1, 1>, nvvm.kernel, nvvm.maxntid = array<i32: 256, 1, 1>} {
      ...
      %18 = nvvm.read.ptx.sreg.tid.x range <i32, 0, 256> : i32
```

三件事同时发生：

1. `gpu.func` → `llvm.func`，memref 参数按 descriptor 拆成 5 个标量（3 个 memref → 15 个参数）；
2. `gpu.thread_id x` → `nvvm.read.ptx.sreg.tid.x`，并带上 range；
3. kernel 属性三件套：`gpu.kernel`（host 侧识别用）+ `nvvm.kernel`（NVPTX 后端识别用）+ `nvvm.maxntid`。

`源码依据`：属性搬运在 `mlir/lib/Conversion/GPUCommon/GPUOpsLowering.cpp:99`（判断 kernel）、`:112`（读 `known_block_size`）、`:116`–`:120`（保留 `gpu.known_*`）、`:129`–`:130`（追加 `nvvm.kernel` 与 `nvvm.maxntid`）。NVVM 侧传入的属性名来自 `LowerGpuOpsToNVVMOps.cpp:700`–`:712`，名字定义在 `NVVMDialect.td:31`。

因此 `nvvm.maxntid` 的**唯一来源**是 outlining 写下的 `known_block_size`。没有常量 block 尺寸，就没有这个属性——这不是 bug，是无法证明。

### 第三步：索引 op 与 sreg 的对应

| GPU op | NVVM 产物 | ROCDL 产物 | 备注 |
| --- | --- | --- | --- |
| `gpu.thread_id x/y/z` | `nvvm.read.ptx.sreg.tid.{x,y,z}` | `rocdl.workitem.id.{x,y,z}` | NVVM 侧可带 `range` |
| `gpu.block_id x/y/z` | `nvvm.read.ptx.sreg.ctaid.*` | `rocdl.workgroup.id.*` |  |
| `gpu.block_dim x/y/z` | `nvvm.read.ptx.sreg.ntid.*` | `__ockl_get_local_size` call | ROCDL 走 OCKL |
| `gpu.grid_dim x/y/z` | `nvvm.read.ptx.sreg.nctaid.*` | `__ockl_get_num_groups` call | 同上 |
| `gpu.lane_id` | `nvvm.read.ptx.sreg.laneid` | `workitem.id.x` 对 wavefront 取模 |  |
| `gpu.barrier` | `nvvm.barrier0` | `rocdl.barrier` |  |

`实测` 的 `range` 值得单独说：`known_block_size = [256,1,1]` 让 `tid.x` 得到 `range <i32, 0, 256>`。这个 range 是后续化简的依据，不是常量折叠。

### 第四步：convert-nvvm-to-llvm 只处理“没有 intrinsic”的 op

这是全章最容易误解的一步。`--convert-nvvm-to-llvm` 的实现只有一个 pattern：

`源码依据`：`mlir/lib/Conversion/NVVMToLLVM/NVVMToLLVM.cpp:60` 起，`PtxLowering::matchAndRewrite` 先判断 `op.hasIntrinsic()`，为真直接 `return failure()`；只有“纯 PTX builder”才生成 `llvm.inline_asm`（`:64`–`:75`）。

所以对上面的 saxpy 产物跑这一步，**没有任何变化**：`nvvm.read.ptx.sreg.tid.x` 有 LLVM intrinsic，原样保留。`实测`：

```bash
"$MLIR/mlir-opt" --gpu-kernel-outlining --nvvm-attach-target='chip=sm_90' \
  --convert-gpu-to-nvvm --convert-nvvm-to-llvm \
  /tmp/mlir-anatomy/ch33/saxpy.mlir | grep "nvvm.read.ptx.sreg"
```

```text
      %18 = nvvm.read.ptx.sreg.tid.x range <i32, 0, 256> : i32
```

要看到 inline asm，必须找一个“带 predicate 的 PTX builder”。`nvvm.mbarrier.init` 的 `hasIntrinsic()` 是 `return !getPredicate()`（`NVVMOps.td:685`），所以带 predicate 时走 inline asm。`实测`：

```mlir
// /tmp/mlir-anatomy/ch33/mbar_pred.mlir
gpu.module @k [#nvvm.target<chip = "sm_90">] {
  gpu.func @k(%bar: !llvm.ptr, %p: i1) kernel {
    %one = arith.constant 1 : i32
    nvvm.mbarrier.init %bar, %one, predicate = %p : !llvm.ptr, i32, i1
    gpu.return
  }
}
```

```bash
"$MLIR/mlir-opt" --convert-gpu-to-nvvm --convert-nvvm-to-llvm \
  /tmp/mlir-anatomy/ch33/mbar_pred.mlir
```

```text
    llvm.func @k(%arg0: !llvm.ptr, %arg1: i1) attributes {gpu.kernel, nvvm.kernel} {
      %0 = llvm.mlir.constant(1 : i32) : i32
      llvm.inline_asm has_side_effects asm_dialect = att "@$2 mbarrier.init.b64 [$0], $1;", "l,n,b" %arg0, %0, %arg1 : (!llvm.ptr, i32, i1) -> ()
```

`@$2` 是 predicate 的 guard，`"l,n,b"` 是三个操作数的约束（指针、立即数、谓词）。这一步是“NVVM 方言 → 可在 LLVM IR 里表达的 PTX”。

### 第五步：补齐 scf/affine/memref

`--convert-gpu-to-nvvm` 是 partial conversion：它只把 GPU 与 kernel 边界改成 LLVM 类型，**不**负责 `scf.for`、`affine.apply`、`memref.subview`。`实测`（Ch34 的 matmul）：只跑转换后仍有 4 个 `affine.apply` 和 14 个 `unrealized_conversion_cast`；补齐 scf/affine 后 affine 归零，host 再跑 `--gpu-to-llvm` 后 cast 归零。

正确顺序抄官方 pipeline（`源码依据`：`mlir/lib/Dialect/GPU/Pipelines/GPUToNVVMPipeline.cpp:49`–`:71`）：

```bash
"$MLIR/mlir-opt" --gpu-kernel-outlining --convert-scf-to-cf --convert-func-to-llvm \
  --expand-strided-metadata --nvvm-attach-target='chip=sm_90' --lower-affine \
  --convert-arith-to-llvm --convert-index-to-llvm='index-bitwidth=64' \
  --canonicalize --cse --convert-gpu-to-nvvm --canonicalize --cse \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch33/saxpy.mlir
```

`实测` 结果：device 函数里 `memref.`、`affine.apply`、`scf.` 计数全部为 0，只剩 `nvvm.read.ptx.sreg.*` 与 `llvm.*`。注意 pipeline 先 `scf-to-cf` 再 `convert-gpu-to-nvvm`，顺序与“先转 NVVM 再补 scf”相反；后者会把 `scf.for` 留在 `llvm.func` 里。

## gpu.launch_func 如何变成 runtime call

这是第二条独立链路，和 device lowering 无关。三个事实：

1. **`--gpu-to-llvm` 不删除 `launch_func`**，它只把实参改写成 LLVM 类型。`实测` 输出仍是 `gpu.launch_func ... : i64 args(...)`。
2. **kernel 签名必须先转换**。只跑 `--gpu-kernel-outlining --gpu-to-llvm` 会得到真实报错：

```text
error: 'gpu.launch_func' op got 15 kernel operands but expected 3
note: see current operation: "gpu.launch_func"(...) <{kernel = @host_kernel::@host_kernel, ...}> : (...) -> ()
```

   原因：1-D 静态 memref 在 LLVM 侧展开成 5 个标量（2-D 动态 stride 是 7 个），调用点与符号签名不再一致。先跑 `--convert-gpu-to-nvvm` 即可（`GPUToLLVMConversion.cpp:1040`–`:1055` 用 `promoteOperands` 按 kernel 签名提升实参）。

3. **runtime call 在翻译阶段生成**。`--gpu-module-to-binary` 把 `gpu.module` 换成 `gpu.binary`（需要 target，本机缺 NVPTX，见卡点），随后 `mlir-translate --mlir-to-llvmir` 调 `SelectObjectAttr` 生成：

```text
%19 = call ptr @mgpuModuleGetFunction(ptr %18, ptr @host_kernel_host_kernel_name)
%20 = call ptr @mgpuStreamCreate()
call void @mgpuLaunchKernel(ptr %19, i64 1, i64 1, i64 1, i64 256, i64 1, i64 1, i32 0, ptr %20, ptr %7, ptr null, i64 5)
call void @mgpuStreamSynchronize(ptr %20)
call void @mgpuStreamDestroy(ptr %20)
```

`实测` 方法：手写 `gpu.binary @host_kernel [#gpu.object<#nvvm.target<chip = "sm_90">, "placeholder">]`，保留 `llvm.func @host` 与 `gpu.launch_func`，再翻译。**blob 是 11 字节占位符**，只用于走通翻译路径；真实 cubin 必须由 ptxas 生成，属 `guided`。

`源码依据`：函数名在 `SelectObjectAttr.cpp:298`，取函数指针在 `:330`，调用点拼装在 `:405` 起；`mgpuLaunchKernel` 的 12 个参数（函数指针、grid x/y/z、block x/y/z、shared mem、stream、参数数组、extra、参数个数）在 `:298` 的 `FunctionType` 里定义。

参数打包也值得看一眼：翻译阶段为每个 kernel 参数建 alloca，把地址收进 `[N x ptr]` 再传给 `mgpuLaunchKernel`。占位例子里 N=5（手写 5 个参数）；真实 3-memref kernel 的 N 是 3×7+3=24。这与 Ch29 的 descriptor ABI 是同一套规则。

## ROCDL 与 SPIR-V 分支（实测）

### ROCDL

ROCDL 需要显式 `arch`，否则报错：

```bash
"$MLIR/mlir-opt" --convert-gpu-to-rocdl /tmp/mlir-anatomy/ch33/saxpy_rocdl.mlir
```

```text
error: 'invalid' is not a valid AMDGPU architecture: expected a GPU name, a triple, or a target ID
```

加上 arch 后正常：

```bash
"$MLIR/mlir-opt" --convert-gpu-to-rocdl='arch=gfx942' \
  /tmp/mlir-anatomy/ch33/saxpy_rocdl.mlir
```

```text
  gpu.module @k [#rocdl.target<chip = "gfx942">] attributes {llvm.data_layout = "e-p:64:64-..."} {
    llvm.func @k(%arg0: !llvm.ptr, ..., %arg14: i64) attributes {gpu.kernel, rocdl.kernel} {
      ...
      %18 = rocdl.workitem.id.x : i32
```

差异点和 NVVM 对齐：`rocdl.kernel`（`ROCDLDialect.td:114`）、`rocdl.workitem.id.x`、以及 module 上自动补的 `llvm.data_layout`。ROCDL 没有 `maxntid` 对应物；`gpu.block_dim/grid_dim` 走 OCKL 调用 `__ockl_get_local_size`/`__ockl_get_num_groups`（`LowerGpuOpsToROCDLOps.cpp:141`/`:144`）。

### SPIR-V

SPIR-V 的入口不是 target 属性，而是 **module-level `spirv.target_env` + kernel-level `spirv.entry_point_abi`**。缺后者时：

```text
remark: match failure: missing 'spirv.entry_point_abi' attribute
error: failed to legalize operation 'gpu.func'
```

补全后：

```mlir
module attributes {
  gpu.container_module,
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.3, [Shader], []>, #spirv.resource_limits<>>
} {
  gpu.module @k {
    gpu.func @k(%a: memref<256xf32>, %b: memref<256xf32>, %c: memref<256xf32>) kernel
        attributes {spirv.entry_point_abi = #spirv.entry_point_abi<workgroup_size = [256, 1, 1]>} { ... }
  }
}
```

```bash
"$MLIR/mlir-opt" --convert-gpu-to-spirv /tmp/mlir-anatomy/ch33/saxpy_spirv.mlir
```

```text
  spirv.module @__spv__k Logical GLSL450 {
    spirv.GlobalVariable @__builtin__LocalInvocationId__ built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
    spirv.func @k(%arg0: !spirv.ptr<!spirv.struct<(!spirv.array<256 x f32, stride=4> [0])>, StorageBuffer> ...) "None" attributes {spirv.entry_point_abi = ...} {
      %0 = spirv.Load "Input" %__builtin__LocalInvocationId___addr : vector<3xi32>
      %1 = spirv.CompositeExtract %0[0 : i32] : vector<3xi32>
      %6 = spirv.FAdd %3, %5 : f32
```

三个关键差异：`gpu.thread_id x` 变成读 `LocalInvocationId` 的第 0 个分量；memref 变成 `StorageBuffer` 指针；`spirv.module` 是**并排新增**的，原 `gpu.module` 仍在（`gpu.module` 的删除由后续 `--convert-gpu-modules` 类选项控制）。`源码依据`：`GPUToSPIRV.cpp:393`–`:396` 的 entry point 检查。

## 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| `gpu.func` 带 `kernel` 才生成 `nvvm.kernel`/`rocdl.kernel` | `GPUFuncOpLowering`（`GPUOpsLowering.cpp:99`） | 只得到普通 `llvm.func`，无法作为 kernel 启动 | `grep nvvm.kernel` |
| `nvvm.maxntid` 只来自 `known_block_size` | `GPUOpsLowering.cpp:112`–`:130` | 属性缺失，后端无法假设 block 尺寸 | `grep maxntid` |
| `known_*` 默认保留为 `gpu.known_*` | 同左 `:116`–`:120` | 误以为转换后信息丢失 | 看 `llvm.func` 属性 |
| `convert-gpu-to-nvvm` 只处理 device，不降低 host | pass 作用域（`LowerGpuOpsToNVVMOps.cpp:519`） | host 端 `launch_func` 仍是 memref 参数 | 看函数外 IR |
| kernel 签名与 `launch_func` 实参必须同步转换 | `GPUToLLVMConversion.cpp:1050` 的 `promoteOperands` | `got 15 kernel operands but expected 3` | 按顺序跑 pass |
| `convert-nvvm-to-llvm` 跳过有 intrinsic 的 op | `NVVMToLLVM.cpp:60` | 期待 sreg 变 inline asm，结果没变 | `grep inline_asm` |
| target 属性只描述目标；binary 还要求已注册后端 | `--gpu-module-to-binary` | `no targets are registered`（本机） | 看 pass 报错 |
| `gpu.binary` + `gpu.container_module` 是 runtime call 的前提 | `SelectObjectAttr` + `LaunchFuncOp` verifier | 翻译阶段不生成 `mgpu*`，或 verifier 报容器错误 | `grep mgpuLaunchKernel` |
| SPIR-V 需要 `spirv.target_env` 与 `spirv.entry_point_abi` | `GPUToSPIRV.cpp:394` | `failed to legalize operation 'gpu.func'` | 看 remark |
| ROCDL 需要显式 `arch` | `resolveArchOption`（`LowerGpuOpsToROCDLOps.cpp:768`） | `'invalid' is not a valid AMDGPU architecture` | 传 `arch=` |

## op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| 容器 | `gpu.module` | device 编译单元，可挂 target 属性 | 三个 conversion pass、binary |
| 容器 | `gpu.func` | device 函数；`kernel` 可从 host 启动 | NVVM/ROCDL/SPIR-V |
| 启动 | `gpu.launch_func` | 按符号启动，参数是 device ABI 的入口 | `--gpu-to-llvm`、翻译阶段 |
| 索引 | `nvvm.read.ptx.sreg.tid.x` | 读 threadIdx.x，可带 range | NVPTX 后端 |
| 索引 | `rocdl.workitem.id.x` | 读 workitem id | AMDGPU 后端 |
| 索引 | `spirv.Load "Input"` + `LocalInvocationId` | SPIR-V 内建变量读取 | SPIR-V 后端 |
| 同步 | `nvvm.barrier0` / `nvvm.shfl.sync` | block 屏障 / warp 交换 | NVPTX |
| 同步 | `rocdl.barrier` / `rocdl.ds_bpermute` | LDS 屏障 / lane 交换 | AMDGPU |
| 特殊 | `llvm.inline_asm` | 无 intrinsic 的 PTX builder 的最终形态 | LLVM IR → PTX |
| 属性 | `nvvm.kernel` / `rocdl.kernel` | 标记 kernel calling convention | 各后端 |
| 属性 | `nvvm.maxntid` | 编译期 block 尺寸承诺 | NVPTX 调度 |


## 补充实测：把 device LLVM IR 落到 PTX，并在 T4 上跑通

上一节停在 `--convert-nvvm-to-llvm` 的 device LLVM IR。本构建的 `gpu-module-to-binary` 报 `no targets are registered`（build 未注册 NVPTX target），但这不等于“无法验证最后一段”。系统里有 CUDA 12.4、`ptxas` 和一块 Tesla T4；把 device 函数从 `gpu.module` 里取出来交给系统 clang 的 NVPTX 后端，就能拿到真实 PTX/SASS 并执行。

先写一个最小 device module（`!llvm.ptr` + `nvvm.read.ptx.sreg.tid.x` + store）：

```mlir
module {
  llvm.func @k(%out: !llvm.ptr) attributes {nvvm.kernel, nvvm.maxntid = array<i32: 32, 1, 1>} {
    %tid = nvvm.read.ptx.sreg.tid.x : i32
    %p = llvm.getelementptr %out[%tid] : (!llvm.ptr, i32) -> !llvm.ptr, i32
    llvm.store %tid, %p : i32, !llvm.ptr
    llvm.return
  }
}
```

`mlir-translate` 把它翻成 LLVM IR（`实测`）：

```text
define ptx_kernel void @k(ptr %0) #0 {
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %3 = getelementptr i32, ptr %0, i32 %2
  store i32 %2, ptr %3, align 4
  ret void
}
```

注意 `ptx_kernel` calling convention：它来自 `nvvm.kernel` 属性，不是手写的。系统 clang-15 还不认识 MLIR 24 生成的 `noundef`/`range(...)`/`memory(none)` 属性语法，先做一次文本清理：

```bash
sed -e 's/noundef //g' -e 's/range(i32 0, 1024) //g' dev.ll > dev.c15.ll
sed -i 's/^attributes #1 = .*/attributes #1 = { nounwind }/' dev.c15.ll
/usr/lib/llvm-15/bin/clang -target nvptx64-nvidia-cuda -mllvm -opaque-pointers \
  -S -x ir dev.c15.ll -o dev.ptx
```

真实 PTX（节选）：

```text
.version 7.5
.target sm_20
.address_size 64

	.visible .entry k(
		.param .u64 k_param_0
	)
	{
	...
	mov.u32 	%r1, %tid.x;
	...
	st.u32 	[%rd6], %r1;
	ret;
	}
```

`ptxas -arch=sm_75 dev.ptx -o dev.cubin` 产出 2472 字节 cubin；`cuobjdump -sass` 里能看到：

```text
S2R R5, SR_TID.X ;
ST.E.SYS [R2], R5 ;
```

最后用 CUDA driver API 加载 cubin，启动 `<<<1, 32>>>`，把结果拷回主机（Python `ctypes` 调 `cuModuleLoad`/`cuLaunchKernel`/`cuMemcpyDtoH`，`实测`）：

```text
out: [0, 1, 2, ..., 31]
ok
```

这条补充验证的是 **NVVM/LLVM IR → PTX → SASS → GPU** 的后端段，不替代 `gpu-module-to-binary` 的 in-tree 序列化路径；后者在本构建仍不可用。因此本章正文把“完整 pipeline 的 PTX”标 `guided`，但“device LLVM IR 能落到 PTX 并真实执行”现在是 `实测`。
## 踩雷集锦

1. **先 `gpu-to-llvm` 再 `convert-gpu-to-nvvm`**
   错误：`mlir-opt --gpu-kernel-outlining --gpu-to-llvm saxpy.mlir`。
   真实报错：`'gpu.launch_func' op got 15 kernel operands but expected 3`。
   正确：先 `--nvvm-attach-target --convert-gpu-to-nvvm`，再 `--gpu-to-llvm`。

2. **错误认知：`convert-nvvm-to-llvm` 会把 sreg 变 inline asm**
   后果：`grep inline_asm` 为空，误判“pass 没跑”。
   正确：sreg 有 intrinsic，按设计保留；用带 predicate 的 `nvvm.mbarrier.init` 才能看到 `llvm.inline_asm`。

3. **错误认知：只跑 `convert-gpu-to-nvvm` 就“降到 LLVM 了”**
   后果：`llvm.func` 里仍有 `scf.for`、`affine.apply`、`memref.subview` 和 `unrealized_conversion_cast`。
   正确：按官方顺序补 `--convert-scf-to-cf --lower-affine --convert-arith-to-llvm --convert-index-to-llvm --reconcile-unrealized-casts`。

4. **以为 attach target 就能直接出 binary**
   真实报错：`Failed to lookup target for triple 'nvptx64-nvidia-cuda' ... (no targets are registered)`。
   正确：target 属性只描述目标；binary 还要求 build 注册了 NVPTX 并有 ptxas，本机只能 guided。

5. **ROCDL 不传 `arch`**
   真实报错：`'invalid' is not a valid AMDGPU architecture`。
   正确：`--convert-gpu-to-rocdl='arch=gfx942'`，且 module 上写 `#rocdl.target<chip = "gfx942">`。

6. **SPIR-V 只写 target_env，不写 entry_point_abi**
   真实报错：`remark: match failure: missing 'spirv.entry_point_abi' attribute`，随后 `failed to legalize operation 'gpu.func'`。
   正确：kernel 上加 `#spirv.entry_point_abi<workgroup_size = [256, 1, 1]>`。

7. **错误认知：手写 `gpu.binary` 的 blob 是真实 cubin**
   后果：翻译能过（得到 `mgpuLaunchKernel`），运行时加载失败或执行任意数据。
   正确：占位 blob 只用于验证 ABI 形态；真实二进制必须 ptxas/llc 产出（guided）。

8. **把 `--gpu-lower-to-nvvm-pipeline` 当前端 pipeline**
   真实报错（输入含 `linalg.matmul`）：`error: expected add/mul op in the body`。
   正确：该 pipeline 假设 linalg 已降到 loops/vector；先做 tiling 与 `--convert-linalg-to-loops`。

9. **错误认知：`gpu.module` 会随 `convert-gpu-to-spirv` 消失**
   后果：IR 里同时有 `spirv.module @__spv__k` 和原 `gpu.module @k`，重复统计 kernel 数。
   正确：SPIR-V 转换默认并排生成；需要时显式删/转换原 module。

## 动手练习

1. **数 sreg 与属性**。对 saxpy 跑完整 NVVM 链，统计每个 sreg 出现次数，并解释 `range` 来自哪个属性。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --gpu-kernel-outlining --nvvm-attach-target='chip=sm_90' \
  --convert-gpu-to-nvvm /tmp/mlir-anatomy/ch33/saxpy.mlir \
  | grep -E "nvvm.read.ptx.sreg|maxntid"
```

期望：`tid.x` 1 次——只有 body 真正用到的那个保留，其余 11 个注入的索引 op 没有使用者，转换后不出现在输出里；`maxntid = array<i32: 256, 1, 1>`。

2. **对照两个 NVVM op 的命运**。同一文件里放 `nvvm.read.ptx.sreg.tid.x` 和带 predicate 的 `nvvm.mbarrier.init`，跑 `--convert-nvvm-to-llvm`，解释为什么只有后者变 inline asm。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --convert-gpu-to-nvvm --convert-nvvm-to-llvm \
  /tmp/mlir-anatomy/ch33/mbar_pred.mlir | grep -cE "inline_asm|sreg"
```

3. **ROCDL 对照**。把 `saxpy_rocdl.mlir` 的 chip 改成 `gfx90a`，确认输出里的 `rocdl.workitem.id.x` 不变、data_layout 变化。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
sed 's/gfx942/gfx90a/' /tmp/mlir-anatomy/ch33/saxpy_rocdl.mlir > /tmp/mlir-anatomy/ch33/rocdl90a.mlir
"$MLIR/mlir-opt" --convert-gpu-to-rocdl='arch=gfx90a' /tmp/mlir-anatomy/ch33/rocdl90a.mlir \
  | grep -E "rocdl.kernel|rocdl.workitem.id.x|data_layout" | head -3
```

4. **`guided`：从 device LLVM 到 PTX**。本机到此为止：`gpu.module` 里是 `llvm.func` + `nvvm.*`，没有 PTX。

   预期步骤：把 device 模块抽成独立 LLVM 模块（或用 `--gpu-lower-to-nvvm-pipeline` 配 `cubin-format=llvm`），`llc -mtriple=nvptx64-nvidia-cuda -mcpu=sm_90` 生成 PTX，再 `ptxas -arch=sm_90` 生成 cubin，`cuobjdump -sass` 看 SASS。本机未注册 NVPTX target，未验证，不伪造输出。

## 本章重点整理

- 三条路径的输入都是 `gpu.module`，分叉点是 **target 属性 + 一个 conversion pass**。
- NVVM 的产物是 `llvm.func` + `nvvm.*`；`nvvm.maxntid` 来自 outlining 的 `known_block_size`，别无他源。
- `gpu.kernel` 与 `nvvm.kernel` 同时存在：前者给 host 侧 verifier，后者给 NVPTX 后端。
- `--convert-nvvm-to-llvm` 只处理**无 intrinsic** 的 PTX builder；sreg 读取保留。
- `--convert-gpu-to-nvvm` 是 partial conversion，scf/affine/memref 要另补。
- `gpu.launch_func` 在所有 pass 后仍存在；runtime call 在 `mlir-translate` 阶段生成。
- `--gpu-to-llvm` 的实参提升要求 kernel 签名已转换，否则 15 vs 3 报错。
- ROCDL 要 `arch`，SPIR-V 要 `target_env` + `entry_point_abi`；三者错法各不相同。

## 自我检核

- [ ] 能默写三条路径的 pass 链与产物类型
- [ ] 能解释 `nvvm.maxntid` 的 provenance
- [ ] 能说出 `gpu.kernel` 与 `nvvm.kernel` 各自给谁看
- [ ] 能解释为什么 sreg 在 `convert-nvvm-to-llvm` 后原样保留
- [ ] 能构造一个产生 `llvm.inline_asm` 的 NVVM op
- [ ] 能复现 `got 15 kernel operands but expected 3` 并说明修法
- [ ] 能列出 runtime call 的 12 个参数顺序
- [ ] 知道本机 PTX/cubin 为什么必须标 guided

## 延伸阅读

- **[MLIR 源码：`GPUOpsLowering.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/GPUCommon/GPUOpsLowering.cpp)**
  - **读哪里**：`:85`–`:137` 的 `buildLoweredGPULLVMFuncAttrs`。
  - **学什么**：kernel 属性、`known_*` 保留、target 专属属性名的注入点。
  - **和本章的关联**：`nvvm.maxntid`/`rocdl.kernel` 都在这里分流。

- **[MLIR 源码：`LowerGpuOpsToNVVMOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/GPUToNVVM/LowerGpuOpsToNVVMOps.cpp)**
  - **读哪里**：`:518` 的 pass，`:651` 起的 pattern 注册，`:700`–`:712` 的 `GPUFuncOpLowering` 选项。
  - **学什么**：索引 op、barrier、shuffle 分别降到哪个 `nvvm.*`。
  - **和本章的关联**：第二步实测输出的全部来源。

- **[MLIR 源码：`NVVMToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/NVVMToLLVM/NVVMToLLVM.cpp)**
  - **读哪里**：`:55`–`:80` 的 `PtxLowering`。
  - **学什么**：`hasIntrinsic()` 为什么是“跳过”的唯一判据。
  - **和本章的关联**：解释 sreg 与 mbarrier 的不同命运。

- **[MLIR 源码：`SelectObjectAttr.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Target/LLVMIR/Dialect/GPU/SelectObjectAttr.cpp)**
  - **读哪里**：`:290`–`:335` 的 `mgpuLaunchKernel` 签名，`:405` 起的调用拼装。
  - **学什么**：`gpu.binary` 如何变成模块加载 + 函数查找 + 启动。
  - **和本章的关联**：runtime call 的 ABI 契约。

- **[MLIR 源码：`GPUToNVVMPipeline.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/GPU/Pipelines/GPUToNVVMPipeline.cpp)**
  - **读哪里**：`:40`–`:104` 的三段 pipeline。
  - **学什么**：官方 pass 顺序，尤其是 `scf-to-cf` 与 `convert-gpu-to-nvvm` 的先后。
  - **和本章的关联**：第五步“补齐 scf/affine/memref”的权威依据。

---

到这里，单条 device 路径已经打通：`gpu.launch` → `gpu.module` → `llvm.func` + `nvvm.*`。下一章把这条链套到真实的 `linalg.matmul` 上，看 tiling、mapping 与 outlining 如何一步步改变 IR 形状，以及每一步会在哪里卡住。

→ [Ch 34 完整案例：linalg.matmul → gpu → NVVM](./34-gpu-pipeline-case.md)
