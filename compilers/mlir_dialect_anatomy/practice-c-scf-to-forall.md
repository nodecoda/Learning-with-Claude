# 练习 C 把 scf.for 改成 scf.forall

> **目标**：把“顺序循环”改写成“并行循环”时不靠感觉，而靠依赖分析。你要能判断哪些 `scf.for` 可以直接变 `scf.forall`；对有跨迭代依赖的循环说清为什么不能；用 `shared_outs` + `tensor.parallel_insert_slice` 表达 tensor 输出；最后给 `scf.forall` 加 `mapping` 并解释它到硬件维度的语义。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 前置

- Ch 18：`scf.for` 的 region、`iter_args`、`scf.yield`。
- Ch 19：`scf.forall`、`shared_outs`、`scf.forall.in_parallel`、`mapping`。
- Ch 21：`scf.for` 的 canonicalize 与 `--convert-scf-to-cf`。

先记住三个源码坐标：

- `scf.for`：`SCFOps.td:157`，顺序执行，`iter_args` 是显式 loop-carried 值。
- `scf.forall`：`SCFOps.td:336`，并行迭代空间，唯一 terminator 是 `scf.forall.in_parallel`（`SCFOps.td:678`）。
- `tensor.parallel_insert_slice`：`TensorOps.td:1471`，声明“这一轮并行迭代贡献哪个 slice”。

`scf.forall` 的 verifier 在 `SCF.cpp:1133`；`mapping` 长度必须等于 forall 的 rank（`SCF.cpp:1155`）。

op 语义族：

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 顺序循环 | `scf.for` | 单线程顺序执行，`iter_args` 显式携带跨迭代值 | linalg lowering、tiling 的串行出口 |
| 并行循环 | `scf.forall` | 多维并行 iteration space，tensor 输出走 `shared_outs` | tiling、vectorization、GPU 映射 |
| 旧式并行 | `scf.parallel` | 一维并行循环，支持 reduction | OpenMP / GPU 转换 |
| 并行终止 | `scf.forall.in_parallel` | 声明每轮如何把结果合并回 shared_out | forall bufferization |
| 并行写回 | `tensor.parallel_insert_slice` | 把本轮 slice 合并进 shared_out tensor | forall + tensor 输出 |

## 先看依赖：for→forall 的唯一判据

```text
顺序 for                                  并行 forall
i=0 → i=1 → i=2 → i=3                     (i,j) 的执行顺序未指定
 │     │     │     │                         ┌────┬────┬────┐
 ▼     ▼     ▼     ▼                         │0,0 │0,1 │1,0 │ ...
A[0]  A[1]  A[2]  A[3]                       └────┴────┴────┘
    跨迭代箭头 = 依赖 = 不能直接并行
```

判据只有一句：**任意两个不同迭代之间，不能有对同一内存位置的 RAW / WAR / WAW 依赖。** 如果写的是 tensor，则每个迭代贡献的 slice 必须互不相交。

`shared_outs` 不创造并行性，它只是把“所有迭代共同写的那块 tensor”显式化。真正的合法性仍然来自依赖分析。

## 依赖分析表

| 题 | 迭代维 | 读 | 写 | 跨迭代依赖 | 可直接 forall？ |
|---|---|---|---|---|---|
| C1 | `i in 0..8` | `in[i]` | `out[i]` | 无，前提 `in` 与 `out` 不别名 | 可以 |
| C2 | `i in 0..7` | `A[i]` | `A[i+1]` | RAW，`i → i+1`，distance 1 | 不可以 |
| C3 | `i in 0..4` | `A[i, 0:8]` | `o[i, 0:8]` | 无，行 slice 不相交 | 可以 |
| C4 | `(i,j) in 4x8` | `A[i,j]` | `o[i,j]` | 无，单元素不相交 | 可以；`mapping` 只改调度 |

表格里的“无依赖”都带前提。C1 如果把 `out` 换成 `in` 的偏移 view（例如 `out[i] = in[i+1]`），RAW 立刻出现，结论就会翻转。

## 任务 C1：无依赖的 for → forall

目标：把逐元素 `out[i] = in[i] * 2` 从 `scf.for` 改成 `scf.forall`，并验证两者结果一致。

顺序版本：

```mlir
func.func @seq(%in: memref<8xf32>, %out: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %two = arith.constant 2.0 : f32
  scf.for %i = %c0 to %c8 step %c1 {
    %v = memref.load %in[%i] : memref<8xf32>
    %d = arith.mulf %v, %two : f32
    memref.store %d, %out[%i] : memref<8xf32>
  }
  return
}
```

并行版本只改循环头和去掉 step：

```mlir
func.func @par(%in: memref<8xf32>, %out: memref<8xf32>) {
  %two = arith.constant 2.0 : f32
  scf.forall (%i) in (8) {
    %v = memref.load %in[%i] : memref<8xf32>
    %d = arith.mulf %v, %two : f32
    memref.store %d, %out[%i] : memref<8xf32>
  }
  return
}
```

memref 版本没有 `shared_outs`：每个迭代写的是不同地址，副作用顺序不影响结果。`scf.forall.in_parallel` 在无结果时可以省略，parser 会补一个空 terminator。

运行方式（`--scf-forall-to-for` 只是把 forall 顺序化，便于在本机执行，不代表它证明了并行性）：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --scf-forall-to-for --convert-scf-to-cf \
  --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm \
  --convert-cf-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/practice-c/c1.mlir > /tmp/mlir-anatomy/practice-c/c1.ll.mlir
"$MLIR/mlir-runner" /tmp/mlir-anatomy/practice-c/c1.ll.mlir -e main_seq --entry-point-result=f32
"$MLIR/mlir-runner" /tmp/mlir-anatomy/practice-c/c1.ll.mlir -e main_par --entry-point-result=f32
```

```text
6.000000e+01
6.000000e+01
```

`实测`：`main_seq` 与 `main_par` 都返回 60.0（输入 `A[i]=10*i`，取 `out[3]=30*2`）。C1 通过。

## 任务 C2：有跨迭代依赖，为什么不能直接改

输入是一个原地前缀式更新：`A[i+1] = A[i] + 1`。

```mlir
func.func @shift(%A: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c7 = arith.constant 7 : index
  %one = arith.constant 1.0 : f32
  scf.for %i = %c0 to %c7 step %c1 {
    %v = memref.load %A[%i] : memref<8xf32>
    %s = arith.addf %v, %one : f32
    %n = arith.addi %i, %c1 : index
    memref.store %s, %A[%n] : memref<8xf32>
  }
  return
}
```

依赖不是通过 `iter_args` 传的，而是通过内存传的：

| 迭代对 | 访问 | 依赖类型 | distance | 后果 |
|---|---|---|---|---|
| `i` 与 `i+1` | 写 `A[i+1]`，读 `A[i+1]` | RAW | 1 | `i+1` 可能先读，读到旧值 |
| `i` 与 `i+1` | 读 `A[i]`，写 `A[i+1]` | 无（不同地址） | - | 不构成直接冲突 |

如果直接改成：

```mlir
scf.forall (%i) in (7) {
  %v = memref.load %A[%i] : memref<8xf32>
  %s = arith.addf %v, %one : f32
  %n = arith.addi %i, %c1 : index
  memref.store %s, %A[%n] : memref<8xf32>
}
```

结果取决于调度：如果 `i=1` 先跑，它读到的是原始的 `A[1]`；如果 `i=0` 先跑，`i=1` 读到的是 `A[1]=A[0]+1`。两种顺序都是合法的并行执行，但数值不同，所以这个循环没有确定的并行语义。

可接受的修法是把依赖显式化，而不是硬改循环：

1. **双缓冲**：从 `in` 读、向 `out` 写，`out[i+1] = in[i] + 1`，两个 buffer 不别名，迭代之间无依赖。
2. **保留顺序**：前缀和类计算需要 scan 算法，不能退化成普通 forall。
3. **分段 + 串行边界**：先分块做局部 scan，再串行合并块间前缀。

双缓冲版本（合法，且不需要 `shared_outs`）：

```mlir
func.func @shift_par(%in: memref<8xf32>, %out: memref<8xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c7 = arith.constant 7 : index
  %one = arith.constant 1.0 : f32
  scf.forall (%i) in (7) {
    %v = memref.load %in[%i] : memref<8xf32>
    %s = arith.addf %v, %one : f32
    %n = arith.addi %i, %c1 : index
    memref.store %s, %out[%n] : memref<8xf32>
  }
  return
}
```

C2 的验收不是“跑出某个数”，而是能指出 `A[i+1]` 上的 RAW，并说清为什么输出依赖调度。

## 任务 C3：用 shared_outs + parallel_insert_slice 表达输出

目标：把 tensor 计算 `out = A * 2` 写成按行并行的 `scf.forall`，每轮处理一行。

```mlir
func.func @scale(%A: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %init = tensor.empty() : tensor<4x8xf32>
  %two = arith.constant 2.0 : f32
  %r = scf.forall (%i) in (4) shared_outs(%o = %init) -> tensor<4x8xf32> {
    %slice = tensor.extract_slice %A[%i, 0] [1, 8] [1, 1]
        : tensor<4x8xf32> to tensor<1x8xf32>
    %out_slice = tensor.extract_slice %o[%i, 0] [1, 8] [1, 1]
        : tensor<4x8xf32> to tensor<1x8xf32>
    %s = linalg.generic {
        indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                         affine_map<(d0, d1) -> (d0, d1)>],
        iterator_types = ["parallel", "parallel"]}
      ins(%slice : tensor<1x8xf32>) outs(%out_slice : tensor<1x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %m = arith.mulf %in, %two : f32
      linalg.yield %m : f32
    } -> tensor<1x8xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %s into %o[%i, 0] [1, 8] [1, 1]
          : tensor<1x8xf32> into tensor<4x8xf32>
    }
  }
  return %r : tensor<4x8xf32>
}
```

三个关键点：

- `shared_outs(%o = %init)`：`%o` 是每轮都能写的共享输出 tensor，也是 `parallel_insert_slice` 的目的地。
- `tensor.extract_slice %o[...]`：从共享输出切出本轮要写的 slice，作为 `linalg.generic` 的 `outs`。
- `tensor.parallel_insert_slice`：在 `scf.forall.in_parallel` 里声明“本轮把哪个 slice 合并回 `%o`”。不同 `%i` 的行 slice 不相交，所以合法。

先看 bufferize：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  /tmp/mlir-anatomy/practice-c/c3.mlir
```

关键输出：

```text
%alloc = memref.alloc() alignment = 64 : memref<4x8xf32>
scf.forall (%arg1) in (4) {
  %subview = memref.subview %arg0[%arg1, 0] [1, 8] [1, 1] : ...
  %subview_0 = memref.subview %alloc[%arg1, 0] [1, 8] [1, 1] : ...
  linalg.generic ... outs(%subview_0 : memref<1x8xf32, ...>) { ... }
  %subview_1 = memref.subview %alloc[%arg1, 0] [1, 8] [1, 1] : ...
  memref.copy %subview_0, %subview_1 : ...
}
```

`实测`：`shared_outs` 变成 `%alloc`；`parallel_insert_slice` 变成 subview + `memref.copy`。多出的 copy 是 bufferization 对共享输出的保守处理，不代表语义错误。若只是逐元素写，直接用 memref 形式（C1）可以避免这层 merge。

再降到可执行路径。带 `tensor.extract` 的 `main` 也在文件里，最后取 `[0,0]` 应为 2.0：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops --scf-forall-to-parallel \
  --scf-parallel-for-to-nested-fors --convert-scf-to-cf \
  --expand-strided-metadata --lower-affine --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/practice-c/c3_run.mlir > /tmp/mlir-anatomy/practice-c/c3_run.ll.mlir
"$MLIR/mlir-runner" /tmp/mlir-anatomy/practice-c/c3_run.ll.mlir -e main --entry-point-result=f32
```

```text
2.000000e+00
```

`实测`：C3 返回 2.0，执行链路跑通。两个容易漏的 pass：

- `--expand-strided-metadata`：把 `memref.subview` 展开成 metadata/reinterpret_cast，否则 `finalize-memref-to-llvm` 后仍有 `memref.subview`，`mlir-runner` 不认。
- `--lower-affine`：`expand-strided-metadata` 会产生 `affine.apply`，必须在进 LLVM 前降掉。

`--scf-forall-to-parallel` 必须在 bufferize 之后跑：tensor 形式的 forall 带结果，这个 pass 会直接失败（退出码 1，无诊断）；bufferize 后 forall 没有 tensor 结果，转换才成立。

## 任务 C4：给 forall 加 mapping 并解释语义

把 C3 改成二维迭代，并给每个迭代维绑定一个 GPU 处理维度：

```mlir
func.func @scale_mapped(%A: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %init = tensor.empty() : tensor<4x8xf32>
  %two = arith.constant 2.0 : f32
  %r = scf.forall (%i, %j) in (4, 8) shared_outs(%o = %init) -> tensor<4x8xf32> {
    %slice = tensor.extract_slice %A[%i, %j] [1, 1] [1, 1]
        : tensor<4x8xf32> to tensor<1x1xf32>
    %out_slice = tensor.extract_slice %o[%i, %j] [1, 1] [1, 1]
        : tensor<4x8xf32> to tensor<1x1xf32>
    %s = linalg.generic {
        indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                         affine_map<(d0, d1) -> (d0, d1)>],
        iterator_types = ["parallel", "parallel"]}
      ins(%slice : tensor<1x1xf32>) outs(%out_slice : tensor<1x1xf32>) {
    ^bb0(%in: f32, %out: f32):
      %m = arith.mulf %in, %two : f32
      linalg.yield %m : f32
    } -> tensor<1x1xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %s into %o[%i, %j] [1, 1] [1, 1]
          : tensor<1x1xf32> into tensor<4x8xf32>
    }
  } {mapping = [#gpu.block<x>, #gpu.thread<x>]}
  return %r : tensor<4x8xf32>
}
```

`mapping` 是属性数组，长度必须等于 forall rank；写错会真的报错：

```text
error: 'scf.forall' op mapping attribute size must match op rank
```

`实测`：2-D forall 只给 1 个 mapping 时，verifier 直接拒绝。

| mapping | 对应迭代维 | 目标语义 | 备注 |
|---|---|---|---|
| `#gpu.block<x>` | `%i` | CUDA `blockIdx.x` | `grid.x = 4`，一个 block 一行 |
| `#gpu.thread<x>` | `%j` | CUDA `threadIdx.x` | 每个 block 8 个线程 |
| 省略 | 无 | 不绑定硬件 | CPU 可顺序执行或走 OpenMP |

mapping 不改变依赖合法性。C4 的 `(i,j)` 写的是单元素，互不相交，所以加不加 mapping 都可并行；mapping 只告诉下游 lowering 把第 0 维分给 block、第 1 维分给 thread。

验证 mapping 会被保留：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  --scf-forall-to-parallel /tmp/mlir-anatomy/practice-c/c4.mlir \
  | grep -n 'scf.parallel\|mapping'
```

```text
12:    scf.parallel (%arg1, %arg2) = (%c0, %c0_0) to (%c4, %c8) step (%c1, %c1_1) {
23:    } {mapping = [#gpu.block<x>, #gpu.thread<x>]}
```

`实测`：bufferize 后 `scf.forall` 变成 `scf.parallel`，mapping 原样保留。下一步可以由 GPU lowering（例如 `--convert-parallel-loops-to-gpu`）或 OpenMP 路径消费。

`guided`：本 MLIR 构建未注册 NVPTX target，未验证真实 `blockIdx.x/threadIdx.x` 执行；上面只验证到 `scf.parallel` 的 mapping 保留。

## 每题验收表

| 题 | 验收命令 | 必须看到 | 失败信号 |
|---|---|---|---|
| C1 | `mlir-opt` + 两条 `mlir-runner` | 两个 `6.000000e+01` | 任一结果不是 60，或 parse 失败 |
| C2 | `mlir-opt` parse + 依赖表 | 指出 `A[i+1]` 的 RAW，distance 1 | 只说“不能并行”但说不出依赖对 |
| C3 | `--one-shot-bufferize` + 完整降级 + `mlir-runner` | `2.000000e+00` | 只 parse 成功但没跑过 pass |
| C4 | parse + bufferize + `--scf-forall-to-parallel` | `scf.parallel` 上仍有 `{mapping = [...]}` | mapping 丢失或长度报错 |

## 卡点提示

1. **`scf.forall` 没写 terminator**：无结果时可以省略，parser 会补 `scf.forall.in_parallel`；有 `shared_outs` 时必须显式写 `scf.forall.in_parallel { ... }`。
2. **把 `tensor.parallel_insert_slice` 的源写成标量**：它要求 tensor 源，所以先用 `tensor.extract_slice` 切出 `tensor<1x1xf32>` 或 `tensor<1x8xf32>`。
3. **`shared_outs` 的 slice 重叠**：两个迭代写同一 slice 就是数据竞争；依赖分析表必须先过。
4. **tensor 形式直接跑 `--scf-forall-to-parallel`**：会静默失败（退出码 1，无诊断）；先 bufferize。
5. **`--scf-forall-to-for` 处理带输出的 forall**：会警告 `skipping scf.forall with outputs`，原 op 保留；它不是 shared_outs 的降级路径。
6. **`memref.subview` 留在 LLVM 前**：先 `--expand-strided-metadata`；随后还要 `--lower-affine` 处理 `affine.apply`。
7. **忘记 `in_parallel` 的 yield 语义**：一个 `parallel_insert_slice` 对应一个 shared_out 的一次贡献；不要把它当普通 `tensor.insert_slice` 用。
8. **mapping 长度与 rank 不一致**：verifier 报 `mapping attribute size must match op rank`，不是 warning。

## 加分挑战

1. 把 C1 的 `scf.forall` 改用 `--scf-forall-to-parallel` 转成 `scf.parallel`，再跑 `--convert-scf-to-cf`，比较与 `--scf-forall-to-for` 的 IR。
2. 给 C4 加三维 mapping（`#gpu.block<y>` 或 `#gpu.thread<y>`），解释哪一维变成 block、哪一维变成 thread，以及 grid/block 维度上限。
3. 把 C2 的双缓冲版本补成可运行文件，用 `mlir-runner` 验证 `out[i+1] = in[i] + 1`，并说明为什么它不再有 RAW。
4. 对 C3 跑 `--canonicalize`，观察 `memref.copy` 是否被消掉；如果没消，分析它保护的是哪个别名关系。
5. `guided`：把 C4 接到真实 GPU pipeline（`--convert-parallel-loops-to-gpu` → outlining → NVVM），在 CUDA 设备上验证 `blockIdx.x/threadIdx.x` 的映射。本 MLIR 构建未注册 NVPTX target，未执行。

## 本章重点整理

- **for→forall 的判据是依赖，不是语法**：不同迭代不能访问同一内存位置。
- **RAW 最常被忽略**：`A[i+1] = A[i] + 1` 的 distance 1 依赖会让并行结果随调度变化。
- **`shared_outs` 只表达共享输出**：合法性仍由 slice 不相交保证。
- **`parallel_insert_slice` 是合并协议**：每轮声明自己贡献哪个 slice。
- **mapping 是调度注解**：长度等于 rank，不改变依赖合法性。
- **tensor forall 先 bufferize 再并行化**：`--scf-forall-to-parallel` 不处理带 tensor 结果的 forall。
- **执行链路常要 `--expand-strided-metadata` + `--lower-affine`**：subview 和 affine.apply 不会自己消失。

## 自我检核

- [ ] 能写出 C2 的依赖对、依赖类型和 distance
- [ ] 能解释为什么 C1 的 `in`/`out` 别名会改变结论
- [ ] 能说清 `shared_outs`、`in_parallel`、`parallel_insert_slice` 三者的关系
- [ ] 能解释 `mapping` 的长度约束和 `#gpu.block<x>` 的语义
- [ ] 知道 tensor forall 不能直接跑 `--scf-forall-to-parallel`
- [ ] 知道 `--scf-forall-to-for` 不支持带输出的 forall
- [ ] 能列出 C3 执行链路里 `--expand-strided-metadata` 和 `--lower-affine` 的作用

## 延伸阅读

- **[MLIR 源码：`SCFOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td)**
  - **读哪里**：`ForOp:157`、`ForallOp:336`、`InParallelOp:678`、`ParallelOp:820`。
  - **学什么**：region、terminator、`shared_outs` 的 ODS 定义。
  - **和本章的关联**：C1–C4 的语法契约都来自这里。

- **[MLIR 源码：`SCF.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/SCF/IR/SCF.cpp)**
  - **读哪里**：`ForallOp::verify:1133`、mapping 长度检查 `1155`。
  - **学什么**：哪些 forall 组合会被 verifier 拒绝。
  - **和本章的关联**：解释 C4 的 mapping 报错。

- **[MLIR 源码：`TensorOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td)**
  - **读哪里**：`Tensor_ParallelInsertSliceOp:1471`。
  - **学什么**：并行插入的 source/dest、offset/size/stride 语义。
  - **和本章的关联**：C3 的输出合并协议。

- **[MLIR 文档：SCF Dialect](https://mlir.llvm.org/docs/Dialects/SCF/)**
  - **读哪里**：`scf.forall`、`scf.forall.in_parallel`、mapping 示例。
  - **学什么**：并行语义和 lowering 责任边界。
  - **和本章的关联**：把本章的依赖表和官方语义对上。

---

练习 C 结束。下一章进入 SIMD 层：vector 类型与 `transfer_read/write` 的 lane 语义。

→ [Ch 22 vector 类型与 transfer](./22-vector-types-and-transfer.md)
