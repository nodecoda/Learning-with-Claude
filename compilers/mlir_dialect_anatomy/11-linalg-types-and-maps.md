# Ch 11 Linalg 类型系统与 indexing maps

> **目标**：把 `linalg` 的 structured op 拆成三件套：indexing maps、iterator types、region。学完本章，你能从 `linalg.matmul` 或 `linalg.generic` 读出迭代空间、每个操作数的索引方式、哪些维是 reduction；能判断一张 map 是否合法；能解释为什么 broadcast 是“map 里少一个维”。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

如果只有 `scf.for` + `memref.load/store`，矩阵乘法是一堆循环和地址计算。优化器必须自己反推“这是矩阵乘”“哪个维度是 reduction”“能不能 tiling、vectorize”。每写一个新优化，就要重新识别一遍。

`linalg` 把这些信息**显式写进 op**：

- 循环有几维；
- 每维是 parallel 还是 reduction；
- 每个操作数如何被索引；
- 元素级计算长什么样。

一句话：**Linalg 把“循环嵌套”提升成了可分析的数据结构。** 代价是你要理解这三件套，否则 generic 形式看起来像天书。

## 先建立直觉：一个 matmul 的三层读法

```mlir
linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
             outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
```

**第一层：形状。** `A` 是 4×8，`B` 是 8×16，`C` 是 4×16。迭代空间是 4×16×8。

**第二层：迭代。** `(i, j)` 并行，`k` 归约。归约意味着同一个输出元素被多次累加：

```text
C[i, j] += A[i, k] * B[k, j]
```

**第三层：元素体。** 给定 `A[i,k]`、`B[k,j]`、`C[i,j]` 三个标量，算出新的 `C[i,j]`。matmul 的默认体是 `C + A * B`。

这三层就是 structured op 的全部。

## 三件套之一：indexing maps

indexing map 是一个 `affine_map`，输入是迭代空间，输出是某个操作数的下标。matmul 的三张 map：

```text
A: (i, j, k) -> (i, k)
B: (i, j, k) -> (k, j)
C: (i, j, k) -> (i, j)
```

在迭代点 `(i,j,k)`：

- 读 `A[i,k]`；
- 读 `B[k,j]`；
- 读写 `C[i,j]`。

`j` 不出现在 `A` 的 map 里，说明 `A` 沿 `j` 广播；`i` 不出现在 `B` 的 map 里，说明 `B` 沿 `i` 广播。

### 规则

- map 的**输入个数** = 迭代维数。
- map 的**结果个数** = 该操作数的 rank。
- 结果必须是迭代维的仿射组合（`d0`、`d1 + d2`、`d0 * 2` 等）。
- 所有 map 的输入空间必须一致（同一个迭代空间）。

本机实测：`linalg.matmul` 的 generic 形式会打印三张 map：

```text
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
```

## 三件套之二：iterator types

| 类型 | 含义 | 典型例子 |
|---|---|---|
| `parallel` | 各次迭代互不影响，可重排、可并行 | 输出元素 `(i, j)` |
| `reduction` | 多次迭代累加到同一个位置 | 点积的 `k` |
| `window` | 卷积窗口一类带邻域的迭代 | `linalg.conv` |

matmul 的 iterator types 是 `["parallel", "parallel", "reduction"]`。这不是注释，是 pass 做合法性判断的依据：

- 把 `reduction` 维当 `parallel` 并行化，结果就错了。
- 把 `parallel` 维当 `reduction`，会少算。
- `window` 维不能随便 tiling/vectorize。

## 三件套之三：region

region 是单块区域，参数是当前迭代点上的标量，结尾用 `linalg.yield` 返回输出元素的新值。matmul 的默认 region：

```mlir
^bb0(%a: f32, %b: f32, %c: f32):
  %0 = arith.mulf %a, %b : f32
  %1 = arith.addf %c, %0 : f32
  linalg.yield %1 : f32
```

`outs` 的操作数也作为 region 参数传入，所以第三个参数是旧的 `C` 值。这就是 destination-passing style（DPS）：计算不返回新 tensor，而是更新一个目的地。

## named op 与 generic op

`linalg.matmul`、`linalg.add` 是 **named op**：名字固定、region 由 op 定义生成、custom 语法简短。

`linalg.generic` 是 **generic op**：三件套全部写成属性，region 由你提供。

两者语义可以完全等价，区别只在“信息存在哪”：

- named op 把 maps、iterator types、region 的构造逻辑写进 TableGen/YAML。
- generic op 把 maps、iterator types 写成属性，把 region 写进 IR。

用 `--mlir-print-op-generic` 看 `linalg.matmul`，会看到它的 maps 和 region；但 `iterator_types` 没有打印，因为 named op 的 iterator types 是静态定义的，不在 op 实例里。

## `linalg.generic` 的完整写法

```mlir
%0 = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]}
  ins(%A, %B : tensor<4x8xf32>, tensor<4x8xf32>)
  outs(%C : tensor<4x8xf32>) {
^bb0(%a: f32, %b: f32, %c: f32):
  %s = arith.addf %a, %b : f32
  linalg.yield %s : f32
} -> tensor<4x8xf32>
```

读法：

- 迭代空间 2 维，都是 parallel。
- 三个操作数都是 `(d0,d1)`，没有 broadcast/reduction。
- 元素体是 `a + b`；`%c` 是旧的目的地值，这里没用到。

## verifier 在守什么

`verifyStructuredOpInterface`（`LinalgInterfaces.cpp:1412`）检查：

1. `indexing_maps` 的数量 = operands 数量。
2. 每张 map 的输入数 = 迭代维数。
3. 每张 map 的结果数 = 对应操作数的 rank。
4. `iterator_types` 的数量 = 迭代维数。
5. `outs` 的 shape 和 region 的结果类型一致。
6. 动态 shape 的兼容性。

写错任何一条，verifier 都会给你具体的 op 和 map。

## 踩雷集锦

1. **map 的输入数不等于迭代维数**：`linalg.generic` 会报 “expected ... inputs”。
2. **map 的输出数不等于 operand rank**：比如 `tensor<4x8xf32>` 的 map 只给一个结果。
3. **iterator_types 数量不对**：必须等于迭代维数。
4. **把 reduction 写成 parallel**：结果会错，但 IR 合法；这是最危险的错误。
5. **region 参数数量不对**：必须等于 ins + outs 的数量。
6. **`linalg.yield` 的类型不对**：必须等于输出元素类型。
7. **广播理解错**：map 里少一个维不是“广播到所有维”，而是“该维不参与索引”。
8. **named op 的 iterator types 以为可改**：named op 的 iterator types 是静态的；要改就用 generic。

## 动手练习

1. **读 matmul**：写出 `linalg.matmul` 的三张 map 和 iterator types。
2. **写 generic**：用 `linalg.generic` 重写 `linalg.add`（两个 `tensor<4x8xf32>` 相加）。
3. **broadcast**：给 `tensor<4x8xf32>` 和 `tensor<8xf32>` 写一个加法 generic，说明第二张 map 为什么是 `(d0,d1) -> (d1)`。
4. **reduction**：写一个 `tensor<4x8xf32>` → `tensor<4xf32>` 的求和 generic，标出 reduction 维。
5. **弄坏 verifier**：把 map 的输入数改成 1，读报错；把 iterator_types 改成 1 个，读报错。
6. **generic 打印**：对 `linalg.matmul` 跑 `--mlir-print-op-generic`，指出 maps 和 region。

## 本章重点整理

- **三件套**：indexing maps、iterator types、region。
- **map 规则**：输入数 = 迭代维数；输出数 = operand rank。
- **iterator types**：parallel/reduction/window；reduction 不能当 parallel。
- **region**：参数是标量，结尾是 `linalg.yield`；outs 也作为参数传入。
- **named vs generic**：语义等价，信息存放位置不同。
- **verifier**：`verifyStructuredOpInterface`（`LinalgInterfaces.cpp:1412`）。

## 自我检核

- [ ] 能写出 matmul 的三张 map
- [ ] 能说出 map 的输入/输出数量规则
- [ ] 能解释 parallel/reduction/window 的区别
- [ ] 能读懂 generic 的 region 参数和 yield
- [ ] 能判断一张 map 是否合法
- [ ] 能解释 broadcast 为什么是“map 少一维”
- [ ] 知道 named op 和 generic 的等价性

## 延伸阅读

- **[MLIR 官方文档：Linalg Dialect](https://mlir.llvm.org/docs/Dialects/Linalg/)**
  - **读哪里**：Structured ops、indexing maps、iterator types。
  - **和本章的关联**：本章的三件套就是这份文档的核心。

- **[MLIR 源码：`LinalgStructuredOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/IR/LinalgStructuredOps.td)**
  - **读哪里**：`GenericOp:55`、`MatmulOp:691`、`ContractOp:824`。
  - **学什么**：ODS 里怎么声明 maps/iterator types/region。

- **[MLIR 源码：`LinalgInterfaces.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/IR/LinalgInterfaces.td)**
  - **读哪里**：`LinalgStructuredInterface:230`。
  - **学什么**：`getIndexingMaps`、`getIteratorTypes`、`getDpsInputs` 等接口。

- **[MLIR 源码：`LinalgInterfaces.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Linalg/IR/LinalgInterfaces.cpp)**
  - **读哪里**：`verifyStructuredOpInterface:1412`。
  - **学什么**：map/iterator/region 的检查顺序。

- **[Linalg 论文/演讲](https://mlir.llvm.org/docs/Dialects/Linalg/)**
  - **读哪里**：structured op 的设计动机。
  - **和本章的关联**：解释为什么要把循环提升成数据结构。

---

三件套立住了。下一章对比 named op 与 generic：region 的生成、`linalg.yield`/`linalg.index`，以及 named op 的 YAML 定义。

→ [Ch 12 named op 与 generic：region、yield、index](./12-linalg-named-vs-generic.md)
