# Ch 17 linalg→loops：buffer 语义与三个出口

> **目标**：能说清 `--convert-linalg-to-loops` 的前置条件与真实失败模式；能在同一份 bufferized IR 上跑出 `scf.for`、`scf.parallel`、`affine.for` 三种产物并逐项对比；能为下游选择出口，并解释每个出口由谁消费。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

`linalg` 是结构化 op：它描述“对整块 shape 做一次计算”，但 CPU 只认循环。把结构化降到循环是所有 backend 的必经一步，而这一步有 **4 个 pass，3 个出口**，选错出口不会立刻报错，只会在下游某个 pass 里变成“这个 op 怎么还在”。

三个问题必须先回答，否则调不动 lowering：

1. 为什么 tensor 语义的 `linalg.matmul` 直接跑 loops 没反应？
2. bufferize 时哪个开关决定 pipeline 是“真完成”还是“看着 exit 0 其实没完成”？
3. `scf.for` / `scf.parallel` / `affine.for` 三个产物，分别该接谁？

本章用同一份 `matmul + relu`，把这三点全部实测一遍。

## 先建立直觉：值语义的“壳”和循环的“核”

`linalg` op 在 tensor 上是**值语义**：`%r = linalg.matmul ... -> tensor`。它没有“写到哪”的概念，结果是新 SSA 值。循环没有这种能力，循环只能往一块内存里 `store`。所以中间必须有一层 buffer 语义：`outs` 变成唯一的写点，op 本身没有 SSA 结果。

```text
        tensor 世界（值语义，result 是 SSA 值）
   %r = linalg.matmul ins(%A,%B) outs(%C) -> tensor<4x16xf32>
                         │
                         │ one-shot-bufferize
                         │ + bufferize-function-boundaries（跨函数必须）
                         ▼
        memref 世界（buffer 语义，outs 是唯一写点）
   linalg.matmul ins(%A,%B) outs(%C_buf)      ← 没有 SSA result
                         │
        ┌────────────────┼────────────────┐
        │                │                │
   …-to-loops      …-to-parallel-loops  …-to-affine-loops
        ▼                ▼                ▼
   scf.for × N      scf.parallel     affine.for × N
   memref.load/store  + scf.reduce   affine.load/store
```

记住这张图的一个细节：**三个出口的输入是同一份 IR**。它们不是三个阶段，而是三个平行选项。

## 第一个硬事实：tensor 输入跑 loops 是静默 no-op

先写最小输入（tensor 语义，`fill` + `matmul` + relu generic）：

```mlir
func.func @matmul_relu(%A: tensor<4x8xf32>, %B: tensor<8x16xf32>) -> tensor<4x16xf32> {
  %c0 = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4x16xf32>
  %fill = linalg.fill ins(%c0 : f32) outs(%empty : tensor<4x16xf32>) -> tensor<4x16xf32>
  %mm = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                      outs(%fill : tensor<4x16xf32>) -> tensor<4x16xf32>
  %init = tensor.empty() : tensor<4x16xf32>
  %relu = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
    ins(%mm : tensor<4x16xf32>) outs(%init : tensor<4x16xf32>) {
  ^bb0(%in: f32, %out: f32):
    %zero = arith.constant 0.0 : f32
    %neg = arith.cmpf olt, %in, %zero : f32
    %sel = arith.select %neg, %zero, %in : f32
    linalg.yield %sel : f32
  } -> tensor<4x16xf32>
  return %relu : tensor<4x16xf32>
}
```

直接跑 loops：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
cd /tmp/mlir-anatomy/ch17
"$MLIR/mlir-opt" --convert-linalg-to-loops matmul_relu.mlir > noloop.mlir
echo "EXIT=$?"
```

```text
EXIT=0
```

**它没有报错，也没有降任何东西。** 对照计数：

```bash
"$MLIR/mlir-opt" matmul_relu.mlir > parsed.mlir
grep -o "linalg\." parsed.mlir | wc -l
grep -o "linalg\." noloop.mlir | wc -l
```

```text
4
4
```

`diff parsed.mlir noloop.mlir` 只有一处常量重编号（region 内重复的 `arith.constant` 被折叠），没有任何循环。原因是 pass 的 pattern 只接受 buffer 语义：

- `源码依据`：`mlir/lib/Dialect/Linalg/Transforms/Loops.cpp:245-258` — `matchAndRewrite` 里 `if (!isa<LinalgOp>(op) || !linalgOp.hasPureBufferSemantics()) return notifyMatchFailure(...)`。
- `源码依据`：`mlir/include/mlir/Dialect/Linalg/Passes.td:129-139` — 描述里写明 pre-condition：operands 必须是 buffer 语义，“tensor operands and results must be converted to memrefs via bufferization”。

真正的报错在你继续往下接 pipeline 时出现：

```bash
"$MLIR/mlir-opt" --convert-linalg-to-loops --convert-arith-to-llvm parsed.mlir
```

```text
parsed.mlir:7:10: error: expected add/mul op in the body
    %2 = linalg.matmul ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<8x16xf32>) outs(%1 : tensor<4x16xf32>) -> tensor<4x16xf32>
         ^
```

这个错误不是 loops pass 发的：`--convert-arith-to-llvm` 把 `linalg.matmul` region 里的 `arith.mulf/addf` 改成了 `llvm.fmul/add`，随后 named op 的 verifier 重新检查 region，发现“contraction 的 body 里没有 add/mul 了”。

- `源码依据`：`mlir/lib/Dialect/Linalg/IR/LinalgInterfaces.cpp:659` — `NotAddMul` 对应的诊断文本 `"expected add/mul op in the body"`。

**教训**：不要用 exit code 判断 lowering 是否发生。检查点是 op 计数：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops matmul_relu.mlir | grep -c "linalg\."
```

```text
0
```

（`grep -c` 无匹配时退出码是 1，属正常；看数字不看 exit code。）

## 第二个硬事实：函数边界决定 pipeline 是否真的完成

同一个输入，只差一个 bufferize 选项，结果完全不同。先看**不带**边界：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize matmul_relu.mlir > noboundary.mlir
grep -n "to_buffer\|to_tensor" noboundary.mlir
```

```text
%0 = bufferization.to_buffer %arg1 : tensor<8x16xf32> to memref<8x16xf32, strided<[?, ?], offset: ?>>
%1 = bufferization.to_buffer %arg0 : tensor<4x8xf32> to memref<4x8xf32, strided<[?, ?], offset: ?>>
%2 = bufferization.to_tensor %alloc_0 : memref<4x16xf32> to tensor<4x16xf32>
```

函数仍是 `tensor` 签名。这份 IR 还能把 loops 跑完（因为 op 内部已经是 memref），整条链也 exit 0；但到翻译就死：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize --convert-linalg-to-loops \
  --convert-scf-to-cf --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts \
  matmul_relu.mlir > partial.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir partial.mlir > partial.ll
```

```text
partial.mlir:10:10: error: Dialect `bufferization' not found for custom op 'bufferization.to_buffer'
    %6 = bufferization.to_buffer %arg1 : tensor<8x16xf32> to memref<8x16xf32, strided<[?, ?], offset: ?>>
         ^
```

加上边界开关：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  matmul_relu.mlir > buf.mlir
```

```text
func.func @matmul_relu(%arg0: memref<4x8xf32, strided<[?, ?], offset: ?>>,
                       %arg1: memref<8x16xf32, strided<[?, ?], offset: ?>>) -> memref<4x16xf32> {
  %alloc = memref.alloc() alignment = 64 : memref<4x16xf32>
  linalg.fill ins(%cst : f32) outs(%alloc : memref<4x16xf32>)
  linalg.matmul ins(%arg0, %arg1 : memref<4x8xf32, strided<[?, ?], offset: ?>>, memref<8x16xf32, strided<[?, ?], offset: ?>>) outs(%alloc : memref<4x16xf32>)
```

`to_buffer`/`to_tensor` 消失，`outs` 直接指向 `memref.alloc`。这是能一路走到 LLVM 的输入形态；三个出口本身只要求 op 的操作数是 memref。

- `源码依据`：`mlir/include/mlir/Dialect/Bufferization/Transforms/Passes.td:461` — `bufferize-function-boundaries` 是实验性开关；`:526` 是它的定义。

### 契约表：buffer 层必须成立的六条

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| linalg op 的所有操作数是 memref | loops/parallel/affine 的 `matchAndRewrite` 过滤 | **静默 no-op**，exit 0 | `grep -c linalg\.` 前后不变 |
| linalg op 没有 SSA result，`outs` 是唯一写点 | buffer 语义 | result 残留 tensor，后续 pass 不匹配 | 输出里搜 `-> tensor` |
| 函数边界已 bufferize | `bufferize-function-boundaries` | `to_buffer/to_tensor` 残留，translate 失败 | `grep to_tensor` |
| reduction 迭代维不得并行化 | 三个出口按 `iterator_types` 分别生成循环 | 结果错误（数据竞争） | 看 K 维是不是仍为顺序循环 |
| affine 出口的 load/store 用仿射下标 | `--convert-linalg-to-affine-loops` | 必须过 `--lower-affine` 才能进 LLVM | `grep -c affine\.` |
| `scf.parallel` 必须以 `scf.reduce` 终止 | 由 pass 生成空 `scf.reduce`；parser 可自动补 | 写成 `scf.yield` 时报 verifier 错误 | 看每个 parallel body 末尾 |

## 同一份 buffer IR，三个出口的真实产物

输入就是上面的 `buf.mlir`：`fill`（2 维）+ `matmul`（2 并行 + 1 reduction）+ relu generic（2 维）。

### 出口一：`--convert-linalg-to-loops`

```bash
"$MLIR/mlir-opt" --convert-linalg-to-loops buf.mlir > loops.mlir
```

```text
scf.for %arg2 = %c0 to %c4 step %c1 {
  scf.for %arg3 = %c0 to %c16 step %c1 {
    memref.store %cst, %alloc[%arg2, %arg3] : memref<4x16xf32>
  }
}
scf.for %arg2 = %c0 to %c4 step %c1 {
  scf.for %arg3 = %c0 to %c16 step %c1 {
    scf.for %arg4 = %c0 to %c8 step %c1 {
      %0 = memref.load %arg0[%arg2, %arg4] : memref<4x8xf32, strided<[?, ?], offset: ?>>
      %1 = memref.load %arg1[%arg4, %arg3] : memref<8x16xf32, strided<[?, ?], offset: ?>>
      %2 = memref.load %alloc[%arg2, %arg3] : memref<4x16xf32>
      %3 = arith.mulf %0, %1 : f32
      %4 = arith.addf %2, %3 : f32
      memref.store %4, %alloc[%arg2, %arg3] : memref<4x16xf32>
    }
  }
}
```

计数：`scf.for` 7 个（fill 2 + matmul 3 + relu 2），`memref.load` 4 个，`linalg.*` 0 个。

### 出口二：`--convert-linalg-to-parallel-loops`

```bash
"$MLIR/mlir-opt" --convert-linalg-to-parallel-loops buf.mlir > par.mlir
```

```text
scf.parallel (%arg2, %arg3) = (%c0, %c0) to (%c4, %c16) step (%c1, %c1) {
  memref.store %cst, %alloc[%arg2, %arg3] : memref<4x16xf32>
  scf.reduce 
}
scf.parallel (%arg2, %arg3) = (%c0, %c0) to (%c4, %c16) step (%c1, %c1) {
  scf.for %arg4 = %c0 to %c8 step %c1 {
    %0 = memref.load %arg0[%arg2, %arg4] : memref<4x8xf32, strided<[?, ?], offset: ?>>
    %1 = memref.load %arg1[%arg4, %arg3] : memref<8x16xf32, strided<[?, ?], offset: ?>>
    %2 = memref.load %alloc[%arg2, %arg3] : memref<4x16xf32>
    %3 = arith.mulf %0, %1 : f32
    %4 = arith.addf %2, %3 : f32
    memref.store %4, %alloc[%arg2, %arg3] : memref<4x16xf32>
  }
  scf.reduce 
}
```

三件事值得记：

1. 只有 `iterator_types = parallel` 的维进了 `scf.parallel`；matmul 的 K（reduction）留在体内当 `scf.for`。
2. 每个 `scf.parallel` body 都以 `scf.reduce` 结尾，即使没有 reduction，也是空的 `scf.reduce`。
3. 计数：`scf.parallel` 3 个，`scf.for` 1 个（K 维），`memref.load` 4 个。

### 出口三：`--convert-linalg-to-affine-loops`

```bash
"$MLIR/mlir-opt" --convert-linalg-to-affine-loops buf.mlir > aff.mlir
```

```text
affine.for %arg2 = 0 to 4 {
  affine.for %arg3 = 0 to 16 {
    affine.for %arg4 = 0 to 8 {
      %0 = affine.load %arg0[%arg2, %arg4] : memref<4x8xf32, strided<[?, ?], offset: ?>>
      %1 = affine.load %arg1[%arg4, %arg3] : memref<8x16xf32, strided<[?, ?], offset: ?>>
      %2 = affine.load %alloc[%arg2, %arg3] : memref<4x16xf32>
      %3 = arith.mulf %0, %1 : f32
      %4 = arith.addf %2, %3 : f32
      affine.store %4, %alloc[%arg2, %arg3] : memref<4x16xf32>
    }
  }
}
```

计数：`affine.for` 7 个，`affine.load` 4 个，`memref.load` 0 个。注意循环边界直接是整数常量 `0 to 4`，不是 `%c0 to %c4` —— 静态 shape 被折进了 `affine.for` 的属性。

### 三个出口的差异对照

| 指标 | `…-to-loops` | `…-to-parallel-loops` | `…-to-affine-loops` |
| --- | --- | --- | --- |
| 循环载体 | `scf.for` | `scf.parallel` + 内层 `scf.for` | `affine.for` |
| 循环数（本例） | 7 | 3 个 parallel + 1 个 for | 7 |
| 内存访问 | `memref.load/store` | `memref.load/store` | `affine.load/store` |
| reduction 维 | 顺序循环 | 顺序循环（体内） | 顺序循环 |
| 边界写法 | `%c0 to %c4 step %c1` | `(%c0,%c0) to (%c4,%c16)` | `0 to 4` |
| 终止符 | `scf.yield` | `scf.reduce`（可空） | `affine.yield` |

### op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| 顺序循环 | `scf.for` | 单线程迭代 + `iter_args` 串值 | `--convert-scf-to-cf` |
| 并行循环 | `scf.parallel` | 并行迭代空间，body 以 `scf.reduce` 结束 | `--convert-scf-to-openmp`、`--convert-parallel-loops-to-gpu` |
| 仿射循环 | `affine.for` | 仿射上下界，可做依赖/多面体分析 | `--lower-affine` |
| 仿射访存 | `affine.load/store` | 下标必须是仿射表达式 | `--lower-affine` → `memref.load/store` |
| 扁平访存 | `memref.load/store` | 指针 + 下标 + layout | `--finalize-memref-to-llvm` |
| buffer 边界 | `bufferization.to_buffer/to_tensor` | tensor↔memref 的临时桥 | 无 LLVM 消费者，必须消除 |

## 出口之后：谁消费谁

```text
loops ──────► convert-scf-to-cf ──► cf ──► convert-cf-to-llvm ──► LLVM
parallel ─┬─► convert-scf-to-openmp ──► omp.parallel / omp.wsloop
          ├─► convert-parallel-loops-to-gpu（需 mapping，guided）
          └─► convert-scf-to-cf（串行化，失去并行）
affine ────► lower-affine ──► scf/arith ──► cf ──► LLVM
```

三条链都实测到过 LLVM IR；parallel 那条是经 `cf` 串行化过去的，不代表保留了并行。

**loops 链**：

```bash
"$MLIR/mlir-opt" --convert-linalg-to-loops --convert-scf-to-cf \
  --finalize-memref-to-llvm --convert-arith-to-llvm --convert-func-to-llvm \
  --convert-cf-to-llvm --reconcile-unrealized-casts buf.mlir | grep "llvm.func @matmul_relu"
```

```text
llvm.func @matmul_relu(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64, %arg3: i64,
  %arg4: i64, %arg5: i64, %arg6: i64, %arg7: !llvm.ptr, %arg8: !llvm.ptr, %arg9: i64,
  %arg10: i64, %arg11: i64, %arg12: i64, %arg13: i64)
  -> !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
```

**parallel 链**：`scf.parallel` 的合法消费者是 OpenMP/GPU，不是 `cf`。实测接 OpenMP：

```bash
"$MLIR/mlir-opt" --convert-scf-to-openmp par.mlir
```

```text
omp.parallel {
  omp.wsloop {
    omp.loop_nest (%arg2, %arg3) : index = (%c0, %c0) to (%c4, %c16) step (%c1, %c1) collapse(2) {
      memref.store %cst, %alloc[%arg2, %arg3] : memref<4x16xf32>
      omp.yield
    }
  }
  omp.terminator
}
```

如果错接 `--convert-scf-to-cf`，它也能 exit 0，但会把 `scf.parallel` **串行化**成 `llvm.br`/`llvm.cond_br` 的嵌套循环：

- `源码依据`：`mlir/lib/Conversion/SCFToControlFlow/SCFToControlFlow.cpp:500` — `ParallelLowering::matchAndRewrite`，注释写明 “we essentially need to create an n-dimensional loop nest ... translating to scf.for ops”。实测输出里只剩 `llvm.br` / `llvm.cond_br`，没有任何并行标记。

**affine 链**：必须先 `--lower-affine`，否则不报错但不完整。实测去掉它：

```bash
"$MLIR/mlir-opt" --convert-linalg-to-affine-loops --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm \
  --reconcile-unrealized-casts aff.mlir | grep -cE "affine\.(for|load|store)"
```

```text
14
```

exit 0，`llvm.func` 也生成了，但函数体里还躺着 14 个 affine op。加上 `--lower-affine` 后同样的链 `linalg.*` 与 `affine.*` 计数都为 0。

### 选出口的判据

- 后续要 `--convert-scf-to-cf` 或做标量优化 → `loops`。
- 后续要 OpenMP 多线程 → `parallel-loops` + `--convert-scf-to-openmp`。
- 后续要 GPU → `parallel-loops`，再配 mapping 走 `--convert-parallel-loops-to-gpu`（本机无 GPU，guided）。
- 后续要做仿射 tiling/依赖分析 → `affine-loops` + `--lower-affine`。
- 后续要 vectorize（Ch 16）→ **先别降到 loops**；向量化作用在 linalg 上，降完就只剩标量循环。

## 踩雷集锦

1. **tensor 输入直接跑 loops，以为会报错**：实测 exit 0 且 IR 不变（`linalg.` 计数 4→4）。正确做法：先 `--one-shot-bufferize='bufferize-function-boundaries'`，再用 `grep -c linalg\.` 验证真的降完了。
2. **用 exit code 判断成功**：上面 no-op、缺 `--lower-affine`、缺函数边界三种情况都 exit 0。检查点是 op 计数和 `grep to_tensor`。
3. **忘 `bufferize-function-boundaries`**：`to_buffer/to_tensor` 残留，`mlir-translate` 报 `Dialect 'bufferization' not found`。正确做法：bufferize 时就带上开关。
4. **先 `--convert-arith-to-llvm` 再降 linalg**：报 `error: expected add/mul op in the body`，因为 named op 的 region verifier 认不出 `llvm.fmul/fadd`。正确做法：先把 linalg 降完，再降 arith。
5. **以为 parallel 出口会一路并行到 LLVM**：`--convert-scf-to-cf` 会把它串行化（源码 `SCFToControlFlow.cpp:500`）。正确做法：换 `--convert-scf-to-openmp` 或 GPU 路径。
6. **affine 出口忘 `--lower-affine`**：exit 0，但函数体里残留 14 个 affine op。正确做法：fixed pipeline 里把 `--lower-affine` 放在 `--convert-scf-to-cf` 之前。
7. **以为 `linalg.fill` 不会被降**：它也会变成两层循环 + `memref.store`，本例 7 个 `scf.for` 里有 2 个来自 fill。
8. **手改 `scf.parallel` 时用 `scf.yield` 收尾**：报 `'scf.parallel' op expects body to terminate with 'scf.reduce'`（实测）。整段省略终止符反而可以，parser 会补一个空 `scf.reduce`；但别主动写错。
9. **用 `grep linalg\.` 数 op 时把别的文本算进去**：`--transform-interpreter` 的输出会带上 transform 脚本原文，脚本里也有 `"linalg.matmul"` 字符串；数 IR 时用 `grep -c "= linalg\."`。

## 动手练习

1. **复现 no-op 与迟到报错**：把本章 `matmul_relu.mlir` 存到 `/tmp/mlir-anatomy/ch17/`，跑
   `"$MLIR/mlir-opt" --convert-linalg-to-loops matmul_relu.mlir | grep -c "linalg\."`，
   期望 `4`；再加 `--convert-arith-to-llvm`，期望 `error: expected add/mul op in the body`。
2. **三出口填表**：分别跑三个 pass，用
   `grep -oE "scf\.for|scf\.parallel|affine\.for|memref\.load|affine\.load"` 计数，填出本章的差异对照表，必须与表中数字一致（7/0/0/4/0、1/3/0/4/0、0/0/7/0/4）。
3. **并行出口接 OpenMP**：对 `par.mlir` 跑 `--convert-scf-to-openmp`，确认出现 `omp.loop_nest ... collapse(2)`，并解释为什么 K 维仍是 `scf.for`。
4. **诊断残缺 lowering**：对 `aff.mlir` 跑本章那条**不带** `--lower-affine` 的链，用 `grep -cE "affine\.(for|load|store)"` 得到 14，然后补上 `--lower-affine` 再数一次，期望 0。

## 本章重点整理

- **三个出口共用一份 buffer IR**：不是流水线阶段，是平行选项；先 bufferize 再选一个。
- **tensor 输入跑 loops 是静默 no-op**：过滤条件在 `Loops.cpp:245-258`，报错会迟到在别的 pass。
- **`bufferize-function-boundaries` 是分水岭**：没有它，`to_buffer/to_tensor` 残留，translate 直接失败。
- **reduction 维永远顺序**：parallel 出口只并行 `iterator_types = parallel` 的维。
- **affine 出口要 `--lower-affine` 收尾**：否则 exit 0 但 affine op 残留。
- **parallel 出口的消费者是 OpenMP/GPU**：接 `cf` 等于主动串行化。
- **验证靠 op 计数，不靠 exit code**。

## 自我检核

- [ ] 能解释为什么 tensor 语义不能直接降循环
- [ ] 能复现 `--convert-linalg-to-loops` 在 tensor 输入上的静默 no-op
- [ ] 能说出 `expected add/mul op in the body` 是哪个 pass、哪个 verifier 触发的
- [ ] 能写出带 `bufferize-function-boundaries` 的 bufferize 命令
- [ ] 能背出三个出口的循环载体与访存 op
- [ ] 能解释 matmul 的 K 维在 parallel 出口里为什么还是 `scf.for`
- [ ] 知道 affine 出口必须在 `--convert-scf-to-cf` 之前跑 `--lower-affine`
- [ ] 能用一条 grep 命令检查 lowering 是否真的发生

## 延伸阅读

- **[MLIR 源码：`Loops.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Linalg/Transforms/Loops.cpp)**
  - **读哪里**：`Loops.cpp:245-258`（buffer 语义过滤）、`:309-358`（三个 pass 的 `runOnOperation`）。
  - **学什么**：三个出口共用的 `linalgOpToLoopsImpl`，以及并行维/归约维怎么分派。
  - **和本章的关联**：本章所有“为什么 parallel 出口长这样”的答案都在这。

- **[MLIR 源码：`Linalg/Passes.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/Passes.td)**
  - **读哪里**：`129-149` 行，`convert-linalg-to-loops` / `-parallel-loops` / `-affine-loops` 的定义。
  - **学什么**：pass 描述里的 pre-condition 与 dependent dialects。
  - **和本章的关联**：pre-condition 就是“必须 buffer 语义”的官方措辞。

- **[MLIR 源码：`SCFToControlFlow.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/SCFToControlFlow/SCFToControlFlow.cpp)**
  - **读哪里**：`ParallelLowering::matchAndRewrite`（`:500` 起）。
  - **学什么**：`scf.parallel` 如何被拆成 `scf.for` 再拆成 `llvm.br`。
  - **和本章的关联**：解释 parallel 出口接 `cf` 后并行性消失。

- **[MLIR 测试：`loops.mlir`](https://github.com/llvm/llvm-project/blob/main/mlir/test/Dialect/Linalg/loops.mlir)**
  - **读哪里**：文件头两行 RUN，以及 `CHECKPARALLEL` 的期望。
  - **学什么**：官方对三个出口的契约断言（本构建没有 Linalg lit，按 RUN 行手工复现）。
  - **和本章的关联**：本章的差异对照表与这些 CHECK 一致。

- **[MLIR 源码：`Bufferization/Passes.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Bufferization/Transforms/Passes.td)**
  - **读哪里**：`:461` 对 `bufferize-function-boundaries` 的限制说明，`:526` 的选项定义。
  - **学什么**：函数边界 bufferize 的实验性限制（递归调用、多 block、多 return 不支持）。
  - **和本章的关联**：解释为什么本章 pipeline 的函数都很简单。

---

三个出口讲完，下一章拆开 `scf` 本身：region、`iter_args`、`scf.yield` 的类型匹配。

→ [Ch 18 scf.for/if/while：region 与 iter_args](./18-scf-regions-and-iter-args.md)
