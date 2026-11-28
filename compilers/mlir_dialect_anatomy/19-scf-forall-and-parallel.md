# Ch 19 scf.forall/parallel：并行语义与 mapping

> **目标**：能手写 `scf.forall` + `shared_outs` + `scf.forall.in_parallel` + `tensor.parallel_insert_slice`，并解释每个结果如何从并行 body 聚合回来；能写出本版本合法的 `mapping` 属性；能区分 `scf.for`、`scf.forall`、`scf.parallel` 的结果模型与降级出口。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

> **证据**：`实测` 为本次会话真实命令与输出；`文件:行号` 为已核对的源码依据；无法本机验证的部分标 `guided`。

## 为什么需要这个？

`scf.forall` 是 tiling、GPU 映射和 bufferization 的交汇点：

1. **tiling 的并行出口**：`transform.structured.tile_using_forall` 生成 `scf.forall`，每个 tile 是一个并行迭代；结果通过 `shared_outs` 拼回完整 tensor。
2. **GPU 的语义载体**：`mapping = [#gpu.block<x>, #gpu.thread<y>]` 把迭代维绑到硬件处理单元；后续 lowering 决定怎么落到硬件。
3. **bufferization 的边界**：`scf.forall` 是 destination-style op；`shared_outs` 的 buffer 由所有线程共享，非 shared 的 tensor 写入会被私有化。

它和 `scf.for` 的根本区别不是“并行”两个字，而是**结果模型**：

- `scf.for` 用 `iter_args` 在迭代间传一个值，最后得到一个结果。
- `scf.forall` 用 `shared_outs` 给每个线程一个输出槽，最后用 `scf.forall.in_parallel` 把各线程的 slice 聚合回完整 tensor。
- `scf.parallel` 用 `init` + `scf.reduce` 表达归约，是更旧的并行循环模型。

## 先建立直觉：并行 iteration space + 共享输出槽

```text
 iteration space (2×2)                 shared_outs(%o = %C)
 ┌──────────┬──────────┐                tensor<8x8xf32>
 │ (0,0)    │ (0,1)    │                      │
 ├──────────┼──────────┤   extract_slice      │ read
 │ (1,0)    │ (1,1)    │ ────────────────>    v
 └──────────┴──────────┘                tensor<4x4xf32>
      │ each iteration computes %s1           │
      └────────── scf.forall.in_parallel ─────┘
                 tensor.parallel_insert_slice
                          │
                 implicit barrier / join
                          v
                 %0 : tensor<8x8xf32>
```

把 `scf.forall` 想成一个“并行任务表”：

- `(%i, %j) in (2, 2)` 是任务坐标，不是顺序迭代。
- `shared_outs(%o = %C)` 是每个任务都能看到的输出 buffer；body 用 `tensor.extract_slice %o[...]` 读自己那一块。
- `scf.forall.in_parallel` 是聚合区：每个任务用 `tensor.parallel_insert_slice` 把自己的结果写回 `%o` 的对应位置。
- `scf.forall` 本身是隐式同步点；聚合完成后才产生结果。

## scf.forall 的两种写法与契约

`ForallOp` 在 `SCFOps.td:336`，terminator 固定为 `scf.forall.in_parallel`（`SingleBlockImplicitTerminator`，`SCFOps.td:344`）。

### normalized 写法：只写 upper bounds

下界全 0、步长全 1 时，printer 省略 `= (0,0) step (1,1)`：

```mlir
%0 = scf.forall (%i, %j) in (2, 2) shared_outs(%o = %C) -> tensor<8x8xf32> {
  %a = tensor.extract_slice %A[%i, %j] [4, 4] [1, 1]
      : tensor<8x8xf32> to tensor<4x4xf32>
  %c = tensor.extract_slice %o[%i, %j] [4, 4] [1, 1]
      : tensor<8x8xf32> to tensor<4x4xf32>
  %s = arith.addf %a, %c : tensor<4x4xf32>
  scf.forall.in_parallel {
    tensor.parallel_insert_slice %s into %o[%i, %j] [4, 4] [1, 1]
        : tensor<4x4xf32> into tensor<8x8xf32>
  }
}
```

实测 `"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch19/forall_add.mlir` 输出：

```text
%0 = scf.forall (%arg3, %arg4) in (2, 2) shared_outs(%arg5 = %arg2) -> (tensor<8x8xf32>) {
  %extracted_slice = tensor.extract_slice %arg0[%arg3, %arg4] [4, 4] [1, 1] : tensor<8x8xf32> to tensor<4x4xf32>
  %extracted_slice_0 = tensor.extract_slice %arg1[%arg3, %arg4] [4, 4] [1, 1] : tensor<8x8xf32> to tensor<4x4xf32>
  %extracted_slice_1 = tensor.extract_slice %arg5[%arg3, %arg4] [4, 4] [1, 1] : tensor<8x8xf32> to tensor<4x4xf32>
  %1 = arith.addf %extracted_slice, %extracted_slice_0 : tensor<4x4xf32>
  %2 = arith.addf %1, %extracted_slice_1 : tensor<4x4xf32>
  scf.forall.in_parallel {
    tensor.parallel_insert_slice %2 into %arg5[%arg3, %arg4] [4, 4] [1, 1] : tensor<4x4xf32> into tensor<8x8xf32>
  }
}
```

### 带上下界的写法

```mlir
%0 = scf.forall (%i, %j) = (0, 0) to (8, 8) step (4, 4)
    shared_outs(%o = %C) -> tensor<8x8xf32> {
  %a = tensor.extract_slice %A[%i, %j] [4, 4] [1, 1]
      : tensor<8x8xf32> to tensor<4x4xf32>
  scf.forall.in_parallel {
    tensor.parallel_insert_slice %a into %o[%i, %j] [4, 4] [1, 1]
        : tensor<4x4xf32> into tensor<8x8xf32>
  }
}
```

实测打印保留非 normalized 形式：`shared_outs` 和 `in_parallel` 的结构与 normalized 写法相同，只是头部带 `= (0, 0) to (8, 8) step (4, 4)`。动态 ub 写成 `in (%n)`；实测 `scf.forall (%i) in (%n) shared_outs(...)` 正常 parse/verify。

### scf.forall 的契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| 结果数 = `shared_outs` 数 | `ForallOp::verify`（`SCF.cpp:1133`） | `produces N results, but has only M outputs` | `-> (...)` 类型个数 |
| body 参数 = rank 个 IV + outputs 个 out arg | `ForallOp::verify` | `region expects N arguments` / `type mismatch` | block argument 列表 |
| IV 类型必须是 `index` | `ForallOp::verify` | `expects i-th block argument to be an index` | `(%i, %j)` 类型 |
| out block arg 类型 = 对应 output 类型 | `ForallOp::verify` | `type mismatch between i-th output and corresponding block argument` | shared_outs 类型 |
| mapping attr 数 = rank（mask 不计入） | `ForallOp::verify` | 实测 `mapping attribute size must match op rank` | 数 mapping attr 个数 |
| 元素实现 mapping 或 masking interface | ODS 约束（`SCFOps.td:525`）+ `ForallOp::verify` | 实测 constraint 报错；多 mask 报错 | attr 族与 mask 数 |
| body 只有一个 terminator `in_parallel` | `SingleBlockImplicitTerminator`（`SCFOps.td:344`） | parse/verify 失败 | body 末尾 |
| `in_parallel` 内只允许 `ParallelCombiningOpInterface` op | `InParallelOp::verify`（`SCF.cpp:1984`） | 实测 `expected only ParallelCombiningOpInterface ops` | 区内 op 类型 |
| insert 的 dest 必须是 out block arg | `InParallelOp::verify` | 实测 `may only insert into an output block argument` | dest 是否 `%o` |
| 每个 output 都应该有 insert | **verifier 不检查** | 缺失时无报错；该输出没有更新 | 人工数 insert 数 |

## shared_outs 与 in_parallel：结果怎么“拼回去”

完整例子（两个输入 + 一个累加输出）：

```mlir
func.func @tiled_add(%A: tensor<8x8xf32>, %B: tensor<8x8xf32>,
                     %C: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = scf.forall (%i, %j) in (2, 2) shared_outs(%o = %C) -> tensor<8x8xf32> {
    %a = tensor.extract_slice %A[%i, %j] [4, 4] [1, 1]
        : tensor<8x8xf32> to tensor<4x4xf32>
    %b = tensor.extract_slice %B[%i, %j] [4, 4] [1, 1]
        : tensor<8x8xf32> to tensor<4x4xf32>
    %c = tensor.extract_slice %o[%i, %j] [4, 4] [1, 1]
        : tensor<8x8xf32> to tensor<4x4xf32>
    %s0 = arith.addf %a, %b : tensor<4x4xf32>
    %s1 = arith.addf %s0, %c : tensor<4x4xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %s1 into %o[%i, %j] [4, 4] [1, 1]
          : tensor<4x4xf32> into tensor<8x8xf32>
    }
  }
  return %0 : tensor<8x8xf32>
}
```

三条读法：

1. `%a`、`%b` 从输入 tensor 切 tile；`%c` 从 **shared_out block argument** `%o` 切同一块。
2. body 计算 `%s1`，这是该 tile 的新值。
3. `tensor.parallel_insert_slice` 把 `%s1` 写到 `%o` 的同一 offset/size；所有 tile 写完后得到 `%0`。

为什么必须读 `%o`？因为 `shared_outs(%o = %C)` 的语义是“以 `%C` 为初始值，所有线程共同更新”。如果计算依赖输出初值（matmul 累加、加法链），不读 `%o` 就会丢掉 `%C` 的内容。

### 多输出

`shared_outs(%o1 = %C, %o2 = %D)` 对应两个结果；每个输出一个 insert：

```text
%0:2 = scf.forall (%arg3) in (2) shared_outs(%arg4 = %arg1, %arg5 = %arg2)
    -> (tensor<8x8xf32>, tensor<8x8xf32>) { ... }
```

实测多输出正常 parse/verify。注意：**缺某个 output 的 insert 不会报错**。把两个输出中的一个 insert 删掉，`mlir-opt` 仍然 exit 0；被漏掉的输出没有任何 insert 更新，应按 `shared_outs` 初值处理（本机只验证 verify 行为，未做数值运行）。`InParallelOp::verify` 只检查“出现的 op 是否合法”，不检查“是否覆盖所有结果”。

### 三个真实报错

```mlir
tensor.parallel_insert_slice %a into %o[%i, %i] [4, 4] [1, 1]
    : tensor<2x2xf32> into tensor<8x8xf32>
```

```text
error: expected type to be 'tensor<4x4xf32>' or a rank-reduced version. (size mismatch)
```

把 dest 写成 `%C` 而不是 `%o`：

```text
error: 'tensor.parallel_insert_slice' op may only insert into an output block argument
```

在 `in_parallel` 里放一个 `arith.constant`：

```text
error: 'scf.forall.in_parallel' op expected only ParallelCombiningOpInterface ops
```

## mapping：本版本语法与消费链

`ForallOp` 的 `mapping` 是 `OptionalAttr<DeviceMappingArrayAttr>`（`SCFOps.td:525`）。非空时 mapping attr 数必须等于 rank；元素实现 `DeviceMappingAttrInterface`，另允许至多一个 `#gpu.mask`。

### 本版本常用的写法

| 写法 | 含义 | 本机实测 |
| --- | --- | --- |
| `#gpu.block<x>` | 3D grid 的 x 维 | parse/verify 通过 |
| `#gpu.block<y>` | 3D grid 的 y 维 | parse/verify 通过 |
| `#gpu.block<linear_dim_0>` | 线性化 grid 的第 0 维 | parse/verify 通过 |
| `#gpu.thread<x>` | block 内 thread 的 x 维 | parse/verify 通过 |
| `#gpu.mask<1>` | 处理单元 bitmask，不改 rank | parse/verify 通过 |
| `#gpu.loop_dim_map<...>` | `scf.parallel` → `gpu.launch` 的旧式映射 | forall 拒绝 |

例子：

```mlir
%0 = scf.forall (%i, %j) in (2, 2) shared_outs(%o = %C) -> tensor<8x8xf32> {
  ...
} {mapping = [#gpu.block<x>, #gpu.block<y>]}
```

实测打印保留属性：

```text
} {mapping = [#gpu.block<x>, #gpu.block<y>]}
```

`#gpu.block<linear_dim_0>` 也可用；这是线性映射模式，语义是把线性 id 按新基重新解释（`GPUDeviceMappingAttr.td:44` 起的说明）。

### 两个 mapping 报错

长度不匹配：

```text
error: 'scf.forall' op mapping attribute size must match op rank
```

用了 `#gpu.loop_dim_map`：

```text
error: 'scf.forall' op attribute 'mapping' failed to satisfy constraint:
Device Mapping array attribute
```

`#gpu.loop_dim_map` 属于 `ParallelLoopDimMappingAttr`（`ParallelLoopMapperAttr.td:40`），它是给 `scf.parallel` → `gpu.launch` 用的，不是 forall 的 `DeviceMappingAttrInterface`。

### mapping 的消费链

```text
scf.forall {mapping = [#gpu.block<x>, #gpu.block<y>]}
        │
        ├─ --canonicalize：mapping 非空时整个 op 不折叠（SCF.cpp:1685）
        │
        ├─ --scf-forall-to-parallel：把 mapping 原样搬到 scf.parallel
        │
        └─ --convert-parallel-loops-to-gpu：只认 #gpu.loop_dim_map
                                           不认 #gpu.block
```

实测带非空 mapping 时 canonicalize 整个 forall 保持原样（源码 `SCF.cpp:1685` 直接放弃折叠）；`--scf-forall-to-parallel` 输出：

```text
scf.parallel (%arg2) = (%c0) to (%c8) step (%c1) {
  ...
  scf.reduce
} {mapping = [#gpu.block<x>]}
```

接着跑 `--convert-parallel-loops-to-gpu` 会报：

```text
error: 'scf.parallel' op expected mapping attribute for lowering to GPU
```

把 mapping 换成 `#gpu.loop_dim_map<processor = block_x, map = (d0) -> (d0), bound = (d0) -> (d0)>` 后才成功，实测生成（节选）：

```text
gpu.launch blocks(%arg2, %arg3, %arg4) in (%arg8 = %0, %arg9 = %c1_0, %arg10 = %c1_0)
           threads(%arg5, %arg6, %arg7) in (...)
```

GPU 真正执行、PTX/SASS 生成属于 guided：本 MLIR 构建未注册 NVPTX target，只验证到 `gpu.launch`。

## scf.for / scf.forall / scf.parallel 三维对比

| 维度 | `scf.for` | `scf.forall` | `scf.parallel` |
| --- | --- | --- | --- |
| 迭代空间 | 1D counted | N 维并行 | N 维并行 |
| 携带状态 | `iter_args` | `shared_outs` + `in_parallel` | `init` + `scf.reduce` |
| 结果语义 | 最后一个 yield 的值 | 每个 output 一个结果 | 每个 reduction 一个结果 |
| terminator | `scf.yield` | `scf.forall.in_parallel` | `scf.reduce` |
| 归约 | 手写 iter_args | 用 insert 聚合，不是原生归约 | 原生 `scf.reduce` combiner |
| mapping | 无 | `DeviceMappingArrayAttr` | `mapping`（GPU 路径用 `loop_dim_map`） |
| tensor 友好度 | buffer 语义为主 | destination-style，tensor 友好 | buffer 语义为主 |
| 典型来源 | linalg→loops、tiling | `tile_using_forall` | `convert-linalg-to-parallel-loops` |
| 顺序保证 | 有 | 无（shared 写序未定义） | 无（有竞争则 UB） |
| 降到 CF | `--convert-scf-to-cf` | 无 outputs 支持；带 outputs 报 legalize error | `--convert-scf-to-cf` 顺序化 |
| OpenMP | 无直接出口 | `--convert-scf-to-openmp` 不处理 | `--convert-scf-to-openmp` 处理 |
| GPU | 不适合 | mapping + parallel 中转 | `--gpu-map-parallel-loops` / `loop_dim_map` |

`scf.parallel` 的归约写法（实测 parse 通过）：

```mlir
%r = scf.parallel (%i) = (%c0) to (%c100) step (%c1) init (%init) -> f32 {
  %v = memref.load %A[%i] : memref<100xf32>
  scf.reduce(%v : f32) {
  ^bb0(%lhs: f32, %rhs: f32):
    %s = arith.addf %lhs, %rhs : f32
    scf.reduce.return %s : f32
  }
}
```

`--convert-scf-to-openmp` 实测把它变成 `omp.parallel` + `omp.wsloop`，并生成 `omp.declare_reduction @__scf_reduction`（含 init/combiner/atomic 三个 region）。

### op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| parallel iteration | `scf.forall` | N 维并行 + `shared_outs` | tiling-to-forall、bufferization |
| combining | `tensor.parallel_insert_slice` | 把 tile 写入 shared_out | forall 聚合 |
| terminator | `scf.forall.in_parallel` | 聚合区，隐式同步 | forall |
| parallel loop | `scf.parallel` | 旧式并行 + `init`/`scf.reduce` | OpenMP、GPU 转换 |
| reduction | `scf.reduce` | 每个结果一个 combiner region | `scf.parallel` |
| mapping attr | `#gpu.block` / `#gpu.thread` | 绑定处理单元 | GPU lowering |

## canonicalize 与出口 pass 的实测行为

### 2×2 forall：canonicalize 不动

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin; "$MLIR/mlir-opt" --canonicalize /tmp/mlir-anatomy/ch19/forall_add.mlir
```

实测输出与输入逐行相同。2×2 没有单迭代维，canonicalizer 没有可折叠的维度。

### 1×1 forall：提升并内联

```bash
"$MLIR/mlir-opt" --canonicalize /tmp/mlir-anatomy/ch19/forall_single_add.mlir
```

实测：

```text
%0 = arith.addf %arg0, %arg1 : tensor<8x8xf32>
return %0 : tensor<8x8xf32>
```

单迭代维被 `ForallOpSingleOrZeroIterationDimsFolder`（`SCF.cpp:1678`）消掉，`extract_slice`/`insert_slice` 全折叠成整 tensor 运算。

### tensor forall → parallel：exit 1，无诊断

```bash
"$MLIR/mlir-opt" --scf-forall-to-parallel /tmp/mlir-anatomy/ch19/forall_add.mlir
```

实测 `exit=1`，stdout/stderr 都是 0 字节。源码里 `forallToParallelLoop` 对带 outputs 的 forall 返回 match failure（`ForallToParallel.cpp:32`：“only fully bufferized scf.forall ops can be lowered...”），pass 随后 `signalPassFailure()`，但没有把 match failure 打成 diagnostic。

### bufferized forall → parallel

```bash
"$MLIR/mlir-opt" --scf-forall-to-parallel /tmp/mlir-anatomy/ch19/forall_buf.mlir
```

实测：

```text
scf.parallel (%arg2) = (%c0) to (%c8) step (%c1) {
  %0 = memref.load %arg0[%arg2, %arg2] : memref<8x8xf32>
  memref.store %0, %arg1[%arg2, %arg2] : memref<8x8xf32>
  scf.reduce
}
```

带 outputs 的 forall 必须先 bufferize；`scf.parallel` 没有 `shared_outs` 概念。本页 `forall_add.mlir` 跑 `"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' /tmp/mlir-anatomy/ch19/forall_add.mlir` 会 exit 1：`error: op was not bufferized`；要先把 tensor 运算降成 bufferizable op，或直接用 memref forall。

### forall → for：有 outputs 时跳过

```bash
"$MLIR/mlir-opt" --scf-forall-to-for /tmp/mlir-anatomy/ch19/forall_add.mlir
```

实测 warning：

```text
warning: skipping scf.forall with outputs, currently not supported
```

无 outputs 的 bufferized forall 可以正常降成 `scf.for`（`ForallToFor.cpp:35`）。

### OpenMP：只处理 scf.parallel

`--convert-scf-to-openmp` 对 `scf.forall` 实测是 no-op（输出原样）；对 `scf.parallel` 才生成 `omp.parallel` / `omp.wsloop`。这和上面的三维表一致：forall 不是 OpenMP lowering 的直接输入。

## 踩雷集锦

1. **直接对 tensor forall 跑 `--scf-forall-to-parallel`**
   错误写法：喂带 `shared_outs` 的 IR。后果：exit 1，没有任何 diagnostic，容易以为命令没跑。正确做法：先把 body 降成 bufferizable 形式（linalg/memref）再 bufferize，或先去掉 outputs；纯 `arith`-on-tensor 会报 `op was not bufferized`。
2. **以为 `--scf-forall-to-for` 会报错**
   错误写法：对带 outputs 的 forall 跑该 pass 并期待转换。后果：只打印 `skipping scf.forall with outputs` warning，IR 不变，exit 0。正确做法：检查 warning；bufferize 后再转。
3. **以为 `--convert-scf-to-openmp` 能降 forall**
   错误写法：拿 forall 直接跑 OpenMP conversion。后果：实测 no-op。正确做法：先 `--scf-forall-to-parallel`（bufferized 后），再转 OpenMP。
4. **mapping attr 数和 rank 不一致**
   错误写法：2 维 forall 只给 `[#gpu.block<x>]`。真实报错：`mapping attribute size must match op rank`。正确做法：每个迭代维一个 mapping attr；`#gpu.mask` 不计入 rank。
5. **把 `#gpu.loop_dim_map` 塞给 forall**
   错误写法：`mapping = [#gpu.loop_dim_map<...>]`。真实报错：`failed to satisfy constraint: Device Mapping array attribute`。正确做法：forall 用 `#gpu.block`/`#gpu.thread`。
6. **假设 verifier 会检查 insert 覆盖所有输出**
   错误写法：两个 `shared_outs` 只写一个 insert。后果：实测 exit 0，漏掉的输出没有更新。正确做法：人工核对每个 output 都有且只有一个 insert。
7. **忘记读 `%o` 就做累加**
   错误写法：matmul tile 只读 `%A`/`%B`，不读 `%o`。后果：丢掉 `shared_outs` 初值，累加语义错误。正确做法：需要累加时先 `extract_slice %o`。
8. **以为 `in_parallel` 的顺序决定执行顺序**
   错误写法：依赖 insert 的书写顺序做跨线程同步。后果：并行写序未定义；verifier 不检查顺序。正确做法：每个 insert 明确写自己的 dest，保持与 `shared_outs` 同序。
9. **在 body 里写非 shared tensor 并期待外部可见**
   错误写法：直接改外层捕获的 tensor。后果：按 op 文档，这类写入会被私有化成线程本地副本（bufferization 语义，本机未运行验证）。正确做法：要共享就放进 `shared_outs`。

## 动手练习

1. **手写 forall 加法**：2×2 tile，`shared_outs` 累加 `%C`。

```bash
cat > /tmp/mlir-anatomy/ch19/ex1.mlir <<'MLIR'
func.func @ex1(%A: tensor<8x8xf32>, %B: tensor<8x8xf32>, %C: tensor<8x8xf32>)
    -> tensor<8x8xf32> {
  %0 = scf.forall (%i, %j) in (2, 2) shared_outs(%o = %C) -> tensor<8x8xf32> {
    %a = tensor.extract_slice %A[%i, %j] [4, 4] [1, 1] : tensor<8x8xf32> to tensor<4x4xf32>
    %b = tensor.extract_slice %B[%i, %j] [4, 4] [1, 1] : tensor<8x8xf32> to tensor<4x4xf32>
    %c = tensor.extract_slice %o[%i, %j] [4, 4] [1, 1] : tensor<8x8xf32> to tensor<4x4xf32>
    %s0 = arith.addf %a, %b : tensor<4x4xf32>
    %s1 = arith.addf %s0, %c : tensor<4x4xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %s1 into %o[%i, %j] [4, 4] [1, 1] : tensor<4x4xf32> into tensor<8x8xf32>
    }
  }
  return %0 : tensor<8x8xf32>
}
MLIR
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch19/ex1.mlir
```

2. **改成 1×1 再 canonicalize**：

   ```bash
   sed 's/in (2, 2)/in (1, 1)/; s/\[4, 4\]/[8, 8]/g; s/tensor<4x4xf32>/tensor<8x8xf32>/g' \
     /tmp/mlir-anatomy/ch19/ex1.mlir > /tmp/mlir-anatomy/ch19/ex2.mlir
   "$MLIR/mlir-opt" --canonicalize /tmp/mlir-anatomy/ch19/ex2.mlir
   ```

   预期：循环消失，只剩两个整 tensor 的 `arith.addf`。

## 本章重点整理

- `scf.forall` 是 N 维并行 + `shared_outs` 的 destination-style op；结果不是“最后一个 yield”，而是所有 insert 聚合后的完整值。
- body 的 `tensor.extract_slice %o[...]` 读取自己那一块输出；`tensor.parallel_insert_slice` 写回同一块；不读 `%o` 就会丢初值。
- `scf.forall.in_parallel` 只接受 `ParallelCombiningOpInterface` op，dest 必须是 out block argument；但**不检查是否覆盖所有输出**。
- `#gpu.loop_dim_map` 不是 forall 的 mapping；它是 `scf.parallel` → `gpu.launch` 的旧式属性。
- canonicalize 只折单迭代/零迭代维；只要 mapping 非空，整个 forall 都不折。2×2 原样保留，1×1 会内联成整 tensor 运算。
- tensor forall 不能直接 `--scf-forall-to-parallel`（exit 1 无诊断）；先 bufferize，或接受 `--scf-forall-to-for` 的 warning。

## 自我检核

- [ ] 能手写 `scf.forall` + `shared_outs` + `in_parallel` + `parallel_insert_slice` 并通过 verify
- [ ] 能解释为什么 body 要先 `extract_slice %o`，以及不读 `%o` 会发生什么
- [ ] 能说出本版本 forall 的 mapping 写法（block/thread/linear/mask）以及 rank 约束
- [ ] 能解释 `#gpu.loop_dim_map` 为什么不能用在 forall 上
- [ ] 能区分 `scf.for`、`scf.forall`、`scf.parallel` 的结果模型
- [ ] 能解释 2×2 与 1×1 forall 在 `--canonicalize` 下的不同结果
- [ ] 能说明 tensor forall 直接转 parallel 为什么会 exit 1 且无诊断

## 延伸阅读

- **[MLIR 官方文档：SCF Dialect — scf.forall](https://mlir.llvm.org/docs/Dialects/SCF/#scfforall-scfforallop)**
  - **读哪里**：`scf.forall` 的 shared_outs、mapping、in_parallel 三段说明。
  - **学什么**：并行语义、共享/私有 tensor 的区别、mapping 的职责边界。
  - **和本章的关联**：本章的语法和语义解释都以此为准。

- **[MLIR 源码：`SCFOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td)**
  - **读哪里**：`ForallOp:336`、`InParallelOp:678`、`ParallelOp:820`。
  - **学什么**：`DeviceMappingArrayAttr`、`SingleBlockImplicitTerminator`、`DestinationStyleOpInterface` 如何组合成 forall 契约。
  - **和本章的关联**：契约表的 trait/约束列来自这些定义。

- **[MLIR 源码：`SCF.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/SCF/IR/SCF.cpp)**
  - **读哪里**：`ForallOp::verify:1133`、`ForallOp::print:1178`、`ForallOp::parse:1214`、`ForallOpSingleOrZeroIterationDimsFolder:1678`、`InParallelOp::verify:1984`。
  - **学什么**：normalized 与非 normalized 的打印条件、单迭代折叠、in_parallel 的实际检查范围。
  - **和本章的关联**：解释为什么缺 insert 不报错、1×1 会被内联。

- **[MLIR 源码：`TensorOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td)**
  - **读哪里**：`Tensor_ParallelInsertSliceOp:1471`。
  - **学什么**：insert 的 source/dest/offset/size/stride 契约，以及 `ParallelCombiningOpInterface` 的实现。
  - **和本章的关联**：shape mismatch 和 dest 非法两个报错都来自这里。

---

并行语义讲完了。下一章离开 SCF 的结构化世界，进入 `cf`/`func`：block argument 如何变成 phi、`cf.br`/`cf.cond_br` 怎么表达控制流，以及 `func.call` 与符号表。

→ [Ch 20 cf/func：CFG、符号表与调用 interface](./20-cf-func-symbols-and-calls.md)
