# Ch 13 LinalgOp、TilingInterface 与接口消费关系

> **目标**：能说出 `linalg.matmul` 上每个接口各守什么契约；能从一条真实报错反推是哪个接口/verifier 拒绝了你；能手工跑通 tiling 与 bufferization 两条接口调用链，并在输出里指出接口留下的痕迹。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

你写了一个自定义 structured op，然后遇到三种“玄学失败”：

1. `transform.structured.tile_using_for` 说 `only ops implementing TilingInterface are supported`，但你的 op 明明长得像 matmul。
2. `--one-shot-bufferize` 给你多插了一个 `memref.alloc`，而 `linalg.matmul` 不会。
3. 动态 shape 下 `tensor.dim` 折不掉，`--resolve-shaped-type-result-dims` 也无能为力。

这三个问题的答案都不在 op 语义里，而在接口表里。MLIR 的 pass 和 transform **不认识 op 名，只认识接口**：它先 `dyn_cast<TilingInterface>(op)`，成功才继续。读懂接口，等于读懂“为什么这个 pass 接受我/拒绝我”。

一句话：**op 提供语义，接口提供可变换性。**

## 先建立直觉：接口是插座，op 是插头

```
        ┌───────────────────────┐  ┌───────────────────────┐
        │ transform.structured  │  │ one-shot-bufferize    │
        │ .tile_using_for       │  │ (+ resolve-dims)      │
        └───────────┬───────────┘  └───────────┬───────────┘
                    │ 只查接口                  │ 只查接口
        ┌───────────▼───────────┐  ┌───────────▼───────────┐
        │    TilingInterface    │  │ BufferizableOpInterface│
        └───────────┬───────────┘  └───────────┬───────────┘
                    │                          │
                    └────────► linalg.matmul ◄─┘
                               （LinalgOp）
                     ┌─────────────┴─────────────┐
                     ▼                           ▼
        DestinationStyleOpInterface     IndexingMapOpInterface
              （outs/result 绑定）        （maps 与 loop 维）
```

图里每个箭头都是一次虚函数调用。接口方法有默认实现（多数返回 `{}`/`failure()`），所以“实现了接口”不等于“能用”——要看真实实现从哪来。

## 接口一：`LinalgOp`——structured op 的身份证

ODS 里的接口名是 `LinalgStructuredInterface`，C++ 名是 `linalg::LinalgOp`。它不单独存在，而是继承了另外两个接口（`LinalgInterfaces.td:230`）：

```tablegen
def LinalgStructuredInterface
    : OpInterface<"LinalgOp",
      [DestinationStyleOpInterface, IndexingMapOpInterface]
  > {
```

所以一个 `LinalgOp` 天然能回答这些问题：

| 问题 | 方法 | 源码 |
| --- | --- | --- |
| 有几个循环维 | `getNumLoops` | `LinalgInterfaces.td:308` |
| 每维是 parallel 还是 reduction | `getIteratorTypesArray` | `LinalgInterfaces.td:513` |
| ins/outs 的 indexing map | `getIndexingMapsArray` | `IndexingMapOpInterface.td:39` |
| 形状怎么映射成 loop 边界 | `getShapesToLoopsMap` | `IndexingMapOpInterface.td:103` |

`linalg.matmul` 的 ODS 定义在 `LinalgStructuredOps.td:691`，它只是把这套信息写死；`linalg.generic`（同文件 `:55`）则把 maps/iterator types 放进属性，两者在接口层面完全同构。

### verifier 才是真正的守门人

结构合法性不靠接口，靠 `verifyStructuredOpInterface`（`LinalgInterfaces.td:770` 挂到接口上，实现在 `LinalgInterfaces.cpp:1412`）。它检查 maps 的 domain/result 数量、loop 维与 operand 维的一致性，以及“由 ins 推出的 outs 形状”是否和声明的类型相符。

先写正确版本：

```mlir
// good.mlir
func.func @matmul(%A: tensor<4x8xf32>, %B: tensor<8x16xf32>, %C: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                    outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
```

`实测`：复制成 `bad_outs_shape.mlir`，只把 `outs` 的 N 从 16 改成 15。

```bash
"$MLIR/mlir-opt" bad_outs_shape.mlir
```

```text
bad_outs_shape.mlir:2:8: error: 'linalg.matmul' op inferred input/output operand #2 has shape's dimension #1 to be 16, but found 15
  %0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
       ^
```

注意措辞：`inferred ... operand #2`。报错来自 structured verifier，不是 parser；它先由 maps 推出 `outs` 应该是 `4x16`，再和 `%C` 的 `4x15` 对不上。

## 接口二：`DestinationStyleOpInterface`：`outs` 就是 result

这个接口的契约很短，但违反代价最大（`DestinationStyleOpInterface.td:14`）：

1. init（`outs`）操作数必须是**连续的一段**，且在操作数列表里；接口方法 `getDpsInitsMutable`（`:62`）返回这段 range。
2. 第 i 个 tensor init 与第 i 个 result **一一对应**，类型相同；不得有额外 result。
3. 没有 tensor init 的 DPS op 不得有 result。
4. 全是 tensor 叫 pure tensor semantics；全是 memref 叫 pure buffer semantics。

`实测`：删掉 `outs`。

```mlir
func.func @bad_matmul(%A: tensor<4x8xf32>, %B: tensor<8x16xf32>) -> tensor<4x16xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
      -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
```

```bash
"$MLIR/mlir-opt" missing_outs.mlir
```

```text
missing_outs.mlir:4:3: error: custom op 'linalg.matmul' [parseNamedStructuredOpRegion] ods-gen generated region expects 3 args, got 2
```

报错在 parser 层：named op 的 region 参数个数 = ins 数 + outs 数；少一个 `outs`，region 只有 2 个 block 参数，和生成的定义（3 个）不符。再加一个 `outs` 变多结果，报错是同一句但 `got 4`：

```text
two_results.mlir:4:3: error: custom op 'linalg.matmul' [parseNamedStructuredOpRegion] ods-gen generated region expects 3 args, got 4
```

`实测`：用 generic 形式看 DPS 的物理表示。

```bash
"$MLIR/mlir-opt" --mlir-print-op-generic print_generic.mlir
```

```text
%0 = "linalg.matmul"(%arg0, %arg1, %arg2) <{indexing_maps = [#map, #map1, #map2], operandSegmentSizes = array<i32: 2, 1>}> ({
^bb0(%arg3: f32, %arg4: f32, %arg5: f32):
```

`operandSegmentSizes = array<i32: 2, 1>` 就是“2 个 ins + 1 个 outs”的机器表示；DPS 不是语法糖，是操作数分段。

DPS 为什么值得单列一个接口？官方文档给了两个理由（`DestinationStyleOpInterface.td:40`）：tiling 可以把 destination 的 slice 抽出来当 `iter_args`，bufferization 可以复用 destination 而不新分配。Ch14 会看到前半句的实物。

反例也要记：`tensor.pad`（`TensorOps.td:1251`）**不是** DPS，因为 result 和 input 形状不同，无法用同一个 init 绑定。

## 接口三：`TilingInterface`：只回答四个问题

`TilingInterface`（`TilingInterface.td:19`）要求 op 回答（`:81`/`:92`/`:119`/`:183`）：

| 方法 | 回答 | 消费者拿它做什么 |
| --- | --- | --- |
| `getLoopIteratorTypes` | 每维 parallel/reduction | 决定生成 `scf.for` 还是 `scf.forall`、能否并行 |
| `getIterationDomain` | 每维的 `Range{lower, upper, step}` | 生成循环边界 |
| `getTiledImplementation` | 给定 `offsets/sizes`，原地生成 tile 版 op | 循环体 |
| `getResultTilePosition` | tile 结果写回原结果的哪个位置 | `insert_slice` |

关键事实：**`linalg.matmul` 的 TilingInterface 实现不在 ODS 里**。它在 `LinalgOpTilingInterfaceModel`（`TilingInterfaceImpl.cpp:501`）里，通过 external model 注册到每个 structured op 上（`registerTilingInterfaceExternalModels`，同文件 `:2089`）。这解释了踩雷 1：如果 dialect extension 没注册，op 就“没有”接口。

### 消费链：transform op 只是个壳

`transform.structured.tile_using_for` 的 `apply` 在 `LinalgTransformOps.cpp:3655`，它做两件事：解析 tile sizes，然后调用 `scf::tileUsingSCF`（同文件 `:3853`）。真正的通用驱动在 `TileUsingInterface.cpp:1115`：

```text
tileUsingSCF
  ├─ op.getIterationDomain(rewriter)          // :1125
  ├─ 计算 tile sizes / interchange
  ├─ generateLoopNestUsingForOp 或 ...ForallOp // :389 / :558
  └─ getTiledImplementation(...)               // :1201
```

`实测`：16x32 matmul，只切 M。输入与 transform 脚本如下（`tile_ok.mlir`）：

```mlir
func.func @matmul(%A: tensor<16x8xf32>, %B: tensor<8x32xf32>, %C: tensor<16x32xf32>) -> tensor<16x32xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<16x8xf32>, tensor<8x32xf32>)
                    outs(%C : tensor<16x32xf32>) -> tensor<16x32xf32>
  return %0 : tensor<16x32xf32>
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %tiled, %loop = transform.structured.tile_using_for %0 tile_sizes [8, 0]
       : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

```bash
"$MLIR/mlir-opt" --transform-interpreter tile_ok.mlir
```

```text
%0 = scf.for %arg3 = %c0 to %c16 step %c8 iter_args(%arg4 = %arg2) -> (tensor<16x32xf32>) {
  %extracted_slice = tensor.extract_slice %arg0[%arg3, 0] [8, 8] [1, 1] : tensor<16x8xf32> to tensor<8x8xf32>
  %extracted_slice_0 = tensor.extract_slice %arg1[0, 0] [8, 32] [1, 1] : tensor<8x32xf32> to tensor<8x32xf32>
  %extracted_slice_1 = tensor.extract_slice %arg4[%arg3, 0] [8, 32] [1, 1] : tensor<16x32xf32> to tensor<8x32xf32>
  %1 = linalg.matmul ins(%extracted_slice, %extracted_slice_0 : tensor<8x8xf32>, tensor<8x32xf32>) outs(%extracted_slice_1 : tensor<8x32xf32>) -> tensor<8x32xf32>
  %inserted_slice = tensor.insert_slice %1 into %arg4[%arg3, 0] [8, 32] [1, 1] : tensor<8x32xf32> into tensor<16x32xf32>
  scf.yield %inserted_slice : tensor<16x32xf32>
}
```

三个接口方法的产物一一对应：domain → `scf.for` 边界；tiled implementation → 小 matmul；result tile position → `insert_slice` 的 offset/size。

`实测`：对 `func.func` 用同一个 transform。

```text
tile_nonlinalg.mlir:8:21: error: only ops implementing TilingInterface are supported
    %tiled, %loop = transform.structured.tile_using_for %0 tile_sizes [4]
```

同一个 transform、同一个语法，只因为目标 op 的接口表里没有 TilingInterface 就失败。这就是“消费接口”的直接证据。

还要记住接口的边界：它只提供机制，不判断收益。原文（`TilingInterface.td:40`）：tile and fuse "does not make any calculation on whether it is profitable to do this"。profitability、并行安全、寄存器压力，全是调用方的责任。

## 接口四：`BufferizableOpInterface` 与 `ReifyRankedShapedTypeOpInterface`

这两条是旁路，但少了它们，`linalg` 到 LLVM 的路走不通。

### Bufferizable：谁负责把 tensor 变 memref

`BufferizableOpInterface` 的实现同样是 external model：`LinalgOpInterface` 继承 `DstBufferizableOpInterfaceExternalModel`（`BufferizableOpInterfaceImpl.cpp:98`），由 `registerBufferizableOpInterfaceExternalModels`（`:280`）逐 op 挂上。`Dst` 前缀表示它直接复用 DPS 的 init 作为目标 buffer。

`实测`：

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' good.mlir
```

```text
func.func @matmul(%arg0: memref<4x8xf32, strided<[?, ?], offset: ?>>, %arg1: memref<8x16xf32, strided<[?, ?], offset: ?>>, %arg2: memref<4x16xf32, strided<[?, ?], offset: ?>>) -> memref<4x16xf32, strided<[?, ?], offset: ?>> {
  linalg.matmul ins(%arg0, %arg1 : memref<4x8xf32, strided<[?, ?], offset: ?>>, memref<8x16xf32, strided<[?, ?], offset: ?>>) outs(%arg2 : memref<4x16xf32, strided<[?, ?], offset: ?>>)
  return %arg2 : memref<4x16xf32, strided<[?, ?], offset: ?>>
}
```

两个观察点：`linalg.matmul` 还在，没有变成循环；它现在直接读写 `%arg2`，没有新 `memref.alloc`。这正是 DPS + Bufferizable 的组合效果。要变成循环是 Ch17 的 `--convert-linalg-to-loops`，不是 bufferization 的职责。

### Reify：动态 shape 的 result 维度从哪来

`ReifyRankedShapedTypeOpInterface`（`InferTypeOpInterface.td:354`）只有一个方法 `reifyResultShapes`（`:380`）：用 operands 的形状表达式重算 result 的每个维度。`linalg` 把它挂在 structured op 基类上（`LinalgStructuredOps.td:36`）。

`实测`：全动态 matmul，问 result 的两个维度。

```bash
"$MLIR/mlir-opt" --resolve-shaped-type-result-dims reify_dyn.mlir
```

折叠前：

```text
%dim = tensor.dim %0, %c0 : tensor<?x?xf32>
%dim_0 = tensor.dim %0, %c1 : tensor<?x?xf32>
```

折叠后：

```text
%dim = tensor.dim %arg0, %c0 : tensor<?x?xf32>
%dim_0 = tensor.dim %arg1, %c1 : tensor<?x?xf32>
```

`tensor.dim` 被推到 A 的第 0 维和 B 的第 1 维，因为 matmul 的 result shape 就是 `(A.d0, B.d1)`。这个折叠不是“聪明”，是接口按契约算出来的。

## 谁消费谁：一张对照表

| 消费者 | 查询的接口 | 用途 | 失败表现 |
| --- | --- | --- | --- |
| `transform.structured.tile_using_for` | `TilingInterface` | 生成 `scf.for` 循环 nest | `only ops implementing TilingInterface are supported` |
| `transform.structured.tile_using_forall` | `TilingInterface` | 生成 `scf.forall` | 同上；非并行维会给 warning |
| `--one-shot-bufferize` | `BufferizableOpInterface` | tensor→memref、复用 destination | 留下 `bufferization.to_tensor` 或报无法 bufferize |
| `--resolve-shaped-type-result-dims` | `ReifyRankedShapedTypeOpInterface` | 把 result dim 折成 operand dim | dim 折不掉，留在 IR 里 |
| structured op verifier | `LinalgOp` + `IndexingMapOpInterface` | maps/shape/iterator 一致性 | `inferred ... but found ...` |
| `--linalg-fuse-elementwise-ops`（Ch15） | `LinalgOp` + DPS | 生产者计算吸进消费者 region | 不融合，op 数不变 |

## 契约总表与 op 语义族

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| init 是操作数末尾连续一段 | `DestinationStyleOpInterface::getDpsInitsMutable`（`DestinationStyleOpInterface.td:62`） | parser 报 region 参数个数不符 | `--mlir-print-op-generic` 看 `operandSegmentSizes` |
| 第 i 个 init ↔ 第 i 个 result，类型相同 | DPS 语义（`DestinationStyleOpInterface.td:14`） | 多写 result 直接 parse error | 手写 `%0:2 = linalg.matmul ...` 试一次 |
| ins 经 maps 推出的 outs 形状必须匹配声明 | `verifyStructuredOpInterface`（`LinalgInterfaces.cpp:1412`） | `inferred ... to be 16, but found 15` | 改一个静态维度 |
| op 能给出 iteration domain | `TilingInterface::getIterationDomain`（`TilingInterface.td:92`） | tiling 失败 | 对 `func.func` 跑 tile |
| tile 结果替换原 result | `getTiledImplementation` 契约（`TilingInterface.td:119`） | 类型/dominance 错误 | 读 tiling 输出的 `insert_slice` |
| bufferize 不新分配（in-place 时） | `BufferizableOpInterface` external model（`BufferizableOpInterfaceImpl.cpp:280`） | 多出 `memref.alloc` | bufferize 后数 alloc |
| 动态 result dim 可从 operands 重算 | `ReifyRankedShapedTypeOpInterface::reifyResultShapes`（`InferTypeOpInterface.td:380`） | dim 折不掉 | 动态 matmul + `tensor.dim` |

### op 语义族

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| structured contraction | `linalg.matmul` | 固定 maps + `parallel,parallel,reduction` | tiling、vectorize、loop lowering |
| structured 通用 | `linalg.generic` | 任意 maps/iterator/region | elementwise fusion、generalize 后改写 |
| relayout | `linalg.pack` / `linalg.unpack` | 改变物理布局，也有 TilingInterface（external model） | pack/unpack tiling、bufferization |
| DPS 写入 | `tensor.insert_slice` | 把 slice 写回 init，result=init 类型 | tiling 的 `iter_args` 更新 |
| 非 DPS reshape | `tensor.pad` | result 形状 ≠ input，不能绑定同一 init | bufferization 负责分配 |
| region 辅助 | `linalg.yield` / `linalg.index` | region terminator / 迭代下标 | 所有 structured region |

## 踩雷集锦

1. **以为 `outs` 可省**。报错：`ods-gen generated region expects 3 args, got 2`。DPS op 的 region 参数 = ins + outs；没有 outs 就没有累加初值。正确做法：永远给 `outs`，哪怕初值是 `tensor.empty`。
2. **给 matmul 加第二个 result**。报错：`expects 3 args, got 4`。DPS 不允许额外 result。正确做法：linalg 多输出要用 generic 写多个 init，并让 region yield 多个值。
3. **`outs` 形状写错**。报错：`inferred input/output operand #2 has shape's dimension #1 to be 16, but found 15`。正确做法：让 maps 推出来的形状说话，别手改 outs。
4. **以为接口实现写在 ODS 里**。后果：自定义 op 没注册 external model，tiling 直接失败。正确做法：查 `registerTilingInterfaceExternalModels` / `registerBufferizableOpInterfaceExternalModels` 的注册列表。
5. **对非 Linalg op 用 `tile_using_for`**。报错：`only ops implementing TilingInterface are supported`。正确做法：先 `dyn_cast<TilingInterface>`，或换支持该接口的 op。
6. **以为 bufferize 会把 linalg op 降成循环**。后果：IR 里还是 `linalg.matmul`，只是 memref 版。正确做法：bufferize 之后接 `--convert-linalg-to-loops`（Ch17）。
7. **以为 `tensor.pad` 是 DPS**。后果：找不到 init，tiling/bufferize 的假设全错。正确做法：记 DPS 的前提是 result 与 init 同型。
8. **动态 shape 直接 `tensor.dim` result**。后果：dim 折不掉，后面 lowering 卡住。正确做法：跑 `--resolve-shaped-type-result-dims`，让 Reify 接口把 dim 推到 operands。
9. **把 TilingInterface 当优化器**。后果：以为 tile 一定更快。正确做法：接口只给机制；profitability 和并行安全由调用方判断（`TilingInterface.td:40`）。

## 动手练习

1. **复现 DPS 的三种报错**。先写缺 `outs` 的 matmul，再加一个 result，最后改错 outs 维度；三条命令都应非零退出。

```bash
"$MLIR/mlir-opt" missing_outs.mlir; echo "exit=$?"
"$MLIR/mlir-opt" two_results.mlir; echo "exit=$?"
"$MLIR/mlir-opt" bad_outs_shape.mlir; echo "exit=$?"
```

2. **看 DPS 的机器表示**。对正确 matmul 跑 generic 打印，找到 `operandSegmentSizes`，解释 `2, 1` 各是什么。

```bash
"$MLIR/mlir-opt" --mlir-print-op-generic good.mlir | grep -n "operandSegmentSizes"
```

3. **证明 TilingInterface 是门槛**。同一段 transform，先 match `linalg.matmul` 成功，再 match `func.func` 失败；把两条报错贴在一起对比。

```bash
"$MLIR/mlir-opt" --transform-interpreter tile_ok.mlir > /dev/null && echo "matmul OK"
"$MLIR/mlir-opt" --transform-interpreter tile_nonlinalg.mlir 2>&1 | head -2
```

4. **走一遍 bufferization + reify**。bufferize 后确认 matmul 还在、没有 `memref.alloc`；再对动态 matmul 跑 reify，确认 dim 换成了 operand。

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' good.mlir | grep -c "memref.alloc"
"$MLIR/mlir-opt" --resolve-shaped-type-result-dims reify_dyn.mlir | grep "tensor.dim"
```

## 本章重点整理

- **pass 只认接口不认 op 名**：`dyn_cast<TilingInterface>` 失败就没有后续。
- **`LinalgOp` = DPS + IndexingMap + 自己的 loop 查询**：继承关系在 `LinalgInterfaces.td:230`。
- **DPS 的核心是 `outs` 与 result 的 1:1 绑定**：少写、多写、写错形状分别对应 parser/verifier 报错。
- **TilingInterface 只回答四个问题**：domain、iterator types、tiled impl、result tile position。
- **linalg 的 Tiling/Bufferizable 实现是 external model**：注册与否决定 op 有没有接口。
- **bufferization 不降循环**：它只把 tensor 换成 memref；循环留给 linalg-to-loops。
- **Reify 让动态 dim 可折叠**：`--resolve-shaped-type-result-dims` 是它的消费者。
- **接口不判断收益**：tile/fuse 的 profitability 与并行安全由调用方负责。

## 自我检核

- [ ] 能画出“消费者 → 接口 → linalg.matmul”的消费图
- [ ] 能说出 `LinalgOp` 继承了哪两个接口
- [ ] 能解释 `operandSegmentSizes = array<i32: 2, 1>` 的含义
- [ ] 能复现缺 `outs`、多个 result、错形状三条报错
- [ ] 能说出 TilingInterface 的四个必需方法
- [ ] 知道 linalg 的 Tiling 实现是 external model 而非 ODS
- [ ] 能区分 bufferize 与 convert-linalg-to-loops 的职责
- [ ] 能用 reify 解释动态 `tensor.dim` 的折叠

## 延伸阅读

- **[MLIR 源码：`TilingInterface.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Interfaces/TilingInterface.td)**
  - **读哪里**：`:19` 接口定义，`:81`/`:92`/`:119`/`:183` 四个必需方法，`:40` 的“不判断收益”声明。
  - **学什么**：接口方法签名与默认实现，以及“tile and fuse 不做 profitability 判断”的边界。
  - **和本章的关联**：接口三的全部契约都出自这里。

- **[MLIR 源码：`DestinationStyleOpInterface.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Interfaces/DestinationStyleOpInterface.td)**
  - **读哪里**：`:14` 起的长注释，`:62` 的 `getDpsInitsMutable`。
  - **学什么**：init/result 绑定规则，以及它为什么让 tiling 和 bufferization 变简单。
  - **和本章的关联**：`outs` 与 result 的绑定是本章所有 tiling/bufferize 讨论的前提。

- **[MLIR 源码：`TilingInterfaceImpl.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Linalg/Transforms/TilingInterfaceImpl.cpp)**
  - **读哪里**：`:501` 的 `LinalgOpTilingInterfaceModel`，`:210` 的 `getIterationDomain`，`:228` 的 `getTiledImplementation`，`:2089` 的注册函数。
  - **学什么**：接口的真实实现长什么样，以及 external model 的注册方式。
  - **和本章的关联**：Ch14 的 tiling 输出就是这些方法被调用的结果。

- **[MLIR 源码：`BufferizableOpInterfaceImpl.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.cpp)**
  - **读哪里**：`:98` 的 `DstBufferizableOpInterfaceExternalModel`，`:280` 的注册函数。
  - **学什么**：linalg op 为什么 bufferize 后不新分配。
  - **和本章的关联**：解释为什么 `--one-shot-bufferize` 后 matmul 还在但操作数变 memref。

- **[MLIR 源码：`TileUsingInterface.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/SCF/Transforms/TileUsingInterface.cpp)**
  - **读哪里**：`:1115` 的 `tileUsingSCF`，`:1125` 取 domain，`:1201` 取 tiled impl，`:389`/`:558` 两种 loop nest 生成。
  - **学什么**：`tileUsingSCF` 如何把接口方法拼成循环 nest。
  - **和本章的关联**：这就是“接口消费图”在 C++ 里的样子，也是 Ch14 的主线。

---

接口讲完了，下一章把 `TilingInterface` 拉直：`tile_sizes` 怎么对齐 iteration domain，`scf.for` 与 `scf.forall` 两种出口各自长什么样。

→ [Ch 14 Tiling：scf.for 与 scf.forall](./14-linalg-tiling.md)
