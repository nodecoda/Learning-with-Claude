# Ch 12 named op 与 generic：region、yield、index

> **目标**：理解 named op（`linalg.matmul`）与 generic op（`linalg.generic`）的等价性，知道 named op 的 maps/iterator types/region 从哪来；掌握 `linalg.yield` 和 `linalg.index` 的用法；能用 `--linalg-generalize-named-ops` 把 named op 展开成 generic，并读懂展开后的 IR。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

你会在两种场景里反复切换：

1. **读 IR**：前端或优化 pass 输出的是 `linalg.matmul`，你想知道它到底怎么算。
2. **写变换**：你想改 maps/iterator types，但 named op 不让改；必须先 generalize 成 generic。

不理解这两者的关系，就会出现两种误解：

- 以为 `linalg.matmul` 是“一条指令”，其实它是一组 maps + iterator types + region。
- 以为 `linalg.generic` 是“低层形式”，其实它和 named op 语义等价，只是信息存放位置不同。

一句话：**named op 是 generic 的“预设”；generic 是 named op 的“展开”。**

## 先建立直觉：同一件事的两种写法

named：

```mlir
%0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                   outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
```

generic：

```mlir
%0 = linalg.generic {
    indexing_maps = [#mapA, #mapB, #mapC],
    iterator_types = ["parallel", "parallel", "reduction"]}
  ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
  outs(%C : tensor<4x16xf32>) {
^bb0(%a: f32, %b: f32, %c: f32):
  %0 = arith.mulf %a, %b : f32
  %1 = arith.addf %c, %0 : f32
  linalg.yield %1 : f32
} -> tensor<4x16xf32>
```

两者语义完全一样。named op 只是把三件套“藏”进了 op 定义。

## `--linalg-generalize-named-ops`：把预设展开

本机实测：

```bash
"$MLIR/mlir-opt" --linalg-generalize-named-ops matmul.mlir
```

```text
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
%0 = linalg.generic {
    indexing_maps = [#map, #map1, #map2],
    iterator_types = ["parallel", "parallel", "reduction"]}
  ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<8x16xf32>)
  outs(%arg2 : tensor<4x16xf32>) {
^bb0(%in: f32, %in_0: f32, %out: f32):
  %1 = arith.mulf %in, %in_0 : f32
  %2 = arith.addf %out, %1 : f32
  linalg.yield %2 : f32
} -> tensor<4x16xf32>
```

注意三件事：

1. maps 被显式打印出来。
2. `iterator_types` 被显式打印出来（named op 的 generic 形式里没有这个字段）。
3. region 被展开成 `arith.mulf` + `arith.addf`。

## named op 的定义从哪来

两条路：

### 1. 手写 ODS

`LinalgStructuredOps.td` 里直接定义：

- `GenericOp:55`
- `MapOp:233`
- `ReduceOp:314`
- `TransposeOp:398`
- `BroadcastOp:474`
- `ElementwiseOp:550`
- `MatmulOp:691`
- `ContractOp:824`
- `BatchMatmulOp:972`

### 2. YAML 生成

`LinalgNamedStructuredOps.yaml` 用结构化描述定义 named op：

```yaml
metadata: !LinalgOpMetadata
  name: quantized_matmul
  ...
```

生成流程：

```text
LinalgNamedStructuredOps.yaml
  → mlir-tblgen -gen-linalg-named-structured-op
  → LinalgNamedStructuredOps.td.inc
  → C++ op 定义
```

所以 named op 的 maps/iterator types/region 不是“魔法”，是生成出来的。你可以用 `mlir-tblgen` 看中间产物。

## `linalg.yield`：region 的终止符

```mlir
linalg.yield %value : f32
```

- 它是 region 的 terminator。
- 返回值的数量和类型必须匹配输出元素。
- 对多输出 op，可以 yield 多个值：`linalg.yield %a, %b : f32, i32`。
- 它只属于 `linalg` 的 region；不是通用 terminator。

## `linalg.index`：拿迭代下标

```mlir
%i = linalg.index 0 : index
%j = linalg.index 1 : index
```

- `0` 是迭代维的编号（indexing map 的 domain）。
- 返回 `index`。
- 只能在 `linalg` structured op 的 region 里用。
- 常见于“需要下标参与计算”的场景：位置编码、mask、对角线、索引算术。

例子：把每个元素加上它的行号：

```mlir
%0 = linalg.generic {
    indexing_maps = [affine_map<(i, j) -> (i, j)>,
                     affine_map<(i, j) -> (i, j)>],
    iterator_types = ["parallel", "parallel"]}
  ins(%A : tensor<4x8xf32>)
  outs(%init : tensor<4x8xf32>) {
^bb0(%a: f32, %out: f32):
  %i = linalg.index 0 : index
  %fi = arith.index_cast %i : index to f32
  %s = arith.addf %a, %fi : f32
  linalg.yield %s : f32
} -> tensor<4x8xf32>
```

注意：`linalg.index 0` 是**迭代空间**的第 0 维，不一定等于操作数的第 0 维。如果 map 是 `(i,j) -> (j,i)`，`linalg.index 0` 仍然是 `i`。

## named op 的“可改写性”

- named op 的 maps/iterator types 是固定的；你不能直接改。
- 要改，先 `--linalg-generalize-named-ops` 变成 generic，再改。
- 有些 pass 会自动 generalize；有些只接受 generic。
- `--linalg-specialize-generic-ops` 尝试把 generic 识别回 named（能力有限）。

## verifier：named 和 generic 的差别

- named op：verifier 检查它自己的 shape/类型约束（比如 matmul 的 `MxK * KxN -> MxN`）。
- generic op：verifier 检查 maps/iterator types/region 的一致性（`verifyStructuredOpInterface`）。
- 两者的共同点：`outs` 的 shape 必须和 region 结果类型一致；动态 shape 要兼容。

## 踩雷集锦

1. **以为 named op 可以改 iterator types**：不能；先 generalize。
2. **generalize 后忘记更新 maps**：generic 的 maps 是显式的；改错就语义错。
3. **`linalg.index` 的参数是操作数维**：不是；它是迭代维（map 的 domain）。
4. **`linalg.yield` 返回值数量不对**：必须匹配输出元素数量。
5. **多输出 op 的 region 参数顺序搞错**：先 ins，再 outs。
6. **named op 的 region 不可见**：custom 形式不打印 region；用 `--mlir-print-op-generic` 或 generalize。
7. **把 generic 当“更低层”**：它和 named 同层；只是信息更显式。
8. **YAML 生成的 op 以为手写过**：查 `LinalgNamedStructuredOps.yaml`，不要只 grep `.td`。

## 动手练习

1. **generalize**：跑 `--linalg-generalize-named-ops`，把 matmul 展开成 generic；标出 maps、iterator types、region。
2. **手写 add**：用 `linalg.generic` 写两个 `tensor<4x8xf32>` 的加法；再和 `linalg.add` 对比。
3. **index**：写一个 generic，把每个元素加上它的列号；用 `linalg.index 1`。
4. **多输出**：写一个 generic，同时输出 `a+b` 和 `a*b`；用两个 `linalg.yield` 值。
5. **改 map**：把 matmul 的 generic 的 `A` map 从 `(i,k)` 改成 `(k,i)`，看 verifier 是否报错。
6. **找 YAML**：在 `LinalgNamedStructuredOps.yaml` 里找一个 named op，读它的 maps/iterator types 定义。

## 本章重点整理

- **named op 是 generic 的预设**：maps/iterator types/region 藏在 op 定义里。
- **generalize 展开三件套**：`--linalg-generalize-named-ops` 把 named 变 generic。
- **`linalg.yield` 是 region 终止符**：返回值匹配输出元素。
- **`linalg.index` 拿迭代下标**：参数是迭代维，不是操作数维。
- **named op 不可直接改 maps**：先 generalize。
- **YAML 生成 named op**：`LinalgNamedStructuredOps.yaml` 是源头之一。

## 自我检核

- [ ] 能把 `linalg.matmul` 展开成 generic
- [ ] 能说出 named op 和 generic 的等价性
- [ ] 能解释 `linalg.yield` 的返回值规则
- [ ] 能解释 `linalg.index` 的参数含义
- [ ] 知道 named op 的 maps 从哪来
- [ ] 知道为什么要 generalize 才能改 maps
- [ ] 能读懂多输出 generic 的 region 参数顺序

## 延伸阅读

- **[MLIR 官方文档：Linalg Dialect](https://mlir.llvm.org/docs/Dialects/Linalg/)**
  - **读哪里**：named ops、generic op、`linalg.yield`、`linalg.index`。
  - **和本章的关联**：本章的等价性和语法都来自这里。

- **[MLIR 源码：`LinalgStructuredOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/IR/LinalgStructuredOps.td)**
  - **读哪里**：`GenericOp:55`、`MatmulOp:691`、`ContractOp:824`。
  - **学什么**：named op 的 ODS 定义。

- **[MLIR 源码：`LinalgNamedStructuredOps.yaml`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/IR/LinalgNamedStructuredOps.yaml)**
  - **读哪里**：任选一个 named op，读 maps/iterator types/region。
  - **学什么**：named op 的生成源。

- **[MLIR 源码：`LinalgOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/IR/LinalgOps.td)**
  - **读哪里**：`Linalg_YieldOp:30`、`Linalg_IndexOp:49`。
  - **学什么**：region terminator 和 index op 的语义。

- **[MLIR 源码：`LinalgInterfaces.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Linalg/IR/LinalgInterfaces.cpp)**
  - **读哪里**：`verifyStructuredOpInterface:1412`。
  - **学什么**：generic 的 maps/iterator/region 检查。

---

named/generic 讲完了。下一章进入接口：`LinalgOp`、`TilingInterface`、`DestinationStyleOpInterface`，以及“谁实现、谁消费”的接口消费图。

→ [Ch 13 LinalgOp、TilingInterface 与接口消费关系](./13-linalg-interfaces.md)
