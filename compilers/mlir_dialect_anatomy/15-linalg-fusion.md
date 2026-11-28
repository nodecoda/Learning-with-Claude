# Ch 15 Fusion：producer/consumer 与 tile-and-fuse

> **目标**：能逐条判断一对 linalg op 是否可融合；能用 `--linalg-fuse-elementwise-ops` 把 elementwise 链压成一个 generic，并解释融合后 indexing map 怎么重写；能区分 `transform.structured.fuse`（tile-and-fuse）与 elementwise fusion 是两条不同的路径。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

上一章的 generic 是一个“循环体 + 循环边界”的打包。生产 IR 里这种包一个接一个：

```text
fill -> generic(add) -> generic(mul) -> generic(relu) -> ...
```

如果不融合，每个 generic 都是一次完整的遍历：写回内存、再读出来。融合把这些遍历压成一次，中间 tensor 直接消失。

但“能融合”不是一句口号，它有 6 条以上硬条件：两边都是 generic、producer 全是 parallel、map 是 permutation、结果单用户……少一条就静默不融。你在调 pass 时看到“没变化”，90% 是其中一条没过。

本章给你两条完全不同的融合路径，别混：

| 路径 | 入口 | 单位 | 产物 |
| --- | --- | --- | --- |
| elementwise fusion | `--linalg-fuse-elementwise-ops` | 两个 generic（或 fill+generic） | 一个更大的 generic，无循环结构 |
| tile-and-fuse | `transform.structured.fuse` | 一个 consumer + 它的 producer 图 | `scf.for` + 体内 slice + 小 op |

## 先建立直觉：两条流水线焊成一条

融合前，producer 的迭代空间和 consumer 的迭代空间是两段独立旅程，中间隔着一块 tensor：

```text
        A   B                       A   B
        |   |                       |   |
   +----v---v----+                  |   |
   |  generic    |  add             |   |
   |  iter (i,j) |                  |   |
   +------+------+                  |   |
          | %sum (memory round-trip) |   |
   +------v------+                  |   |
   |  generic    |  *2              |   |
   |  iter (i,j) |                  |   |
   +------+------+                  |   |
          |                         |   |
        result                      result

   fused: 一次 (i,j) 遍历，中间值只在寄存器
   +----------------------------+
   | generic: add -> mul        |
   | region: (a,b) -> (a+b)*2   |
   +-------------+--------------+
```

融合做的不是“移动代码”，而是**把 producer 的 region 内联进 consumer 的 region，并把 producer 操作数的 map 复合到 consumer 的 map 上**。

## 形态 1：generic + generic（本机实测）

输入（`/tmp/mlir-anatomy/ch15/fuse_before.mlir` 的精简版）：

```mlir
#map = affine_map<(d0, d1) -> (d0, d1)>

func.func @add_scale(%A: tensor<4x8xf32>, %B: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %c0 = arith.constant 0.0 : f32
  %c2 = arith.constant 2.0 : f32
  %e0 = tensor.empty() : tensor<4x8xf32>
  %init = linalg.fill ins(%c0 : f32) outs(%e0 : tensor<4x8xf32>) -> tensor<4x8xf32>
  %sum = linalg.generic {
      indexing_maps = [#map, #map, #map],
      iterator_types = ["parallel", "parallel"]}
    ins(%A, %B : tensor<4x8xf32>, tensor<4x8xf32>)
    outs(%init : tensor<4x8xf32>) {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %s = arith.addf %a, %b : f32
    linalg.yield %s : f32
  } -> tensor<4x8xf32>
  %e1 = tensor.empty() : tensor<4x8xf32>
  %out = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel", "parallel"]}
    ins(%sum : tensor<4x8xf32>)
    outs(%e1 : tensor<4x8xf32>) {
  ^bb0(%s: f32, %o: f32):
    %m = arith.mulf %s, %c2 : f32
    linalg.yield %m : f32
  } -> tensor<4x8xf32>
  return %out : tensor<4x8xf32>
}
```

跑融合（`实测`）：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --linalg-fuse-elementwise-ops /tmp/mlir-anatomy/ch15/fuse_before.mlir
```

```text
func.func @add_scale(%arg0: tensor<4x8xf32>, %arg1: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %cst = arith.constant 2.000000e+00 : f32
  %0 = tensor.empty() : tensor<4x8xf32>
  %1 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]}
    ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<4x8xf32>) outs(%0 : tensor<4x8xf32>) {
  ^bb0(%in: f32, %in_0: f32, %out: f32):
    %2 = arith.addf %in, %in_0 : f32
    %3 = arith.mulf %2, %cst : f32
    linalg.yield %3 : f32
  } -> tensor<4x8xf32>
  return %1 : tensor<4x8xf32>
}
```

要读出的四件事：

1. 3 个计算 op（fill + 2 generic）→ 1 个 generic。
2. `outs` 取 **consumer 的 outs**：consumer 的那个 `tensor.empty`（`%e1`）成为融合后 op 的 `outs`（重编号为 `%0`）；producer 的 outs（fill 用的 empty）失去用户后被删。
3. consumer region 里的 `arith.mulf %2, %cst` 被克隆到 producer 的 `addf` 之后：region 顺序永远是 producer 先、consumer 后。
4. `linalg.fill` 没被“融”，它是**变成死代码后被 DCE**：producer 的 outs 不再被使用（因为 add 覆盖全部元素）。这一点在形态 2 会看到反例。

### map 怎么重写

融合时每个 producer 操作数的 map 要做复合：**先用 producer 自己的 map 把索引推进 producer 的迭代空间，再用 consumer 对该 operand 的 map 落回外层循环**。看一个 broadcast 例子（`实测`）：

```mlir
// producer: 1 维 iteration，consumer: 2 维，bias 沿 d1 广播
ins(%A, %bias : tensor<4x8xf32>, tensor<4xf32>)
```

融合前 consumer 的 map 是 `[(d0,d1)->(d0,d1), (d0,d1)->(d0), (d0,d1)->(d0,d1)]`；融合后 producer 的输入 `%bias` 直接继承 `(d0,d1)->(d0)`，输出仍是 `(d0,d1)->(d0,d1)`：

```text
%1 = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]}
  ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<4xf32>) outs(%0 : tensor<4x8xf32>) {
^bb0(%in: f32, %in_0: f32, %out: f32):
  %2 = arith.addf %in_0, %in_0 : f32     // 被内联的 producer 计算
  %3 = arith.addf %in, %2 : f32          // consumer 计算
  linalg.yield %3 : f32
```

即：**producer 的 `(d0)->(d0)` 被 consumer 的 `(d0,d1)->(d0)` 替换**，广播语义从 map 里自动继承，不需要额外 `linalg.broadcast`。

## 形态 2：fill 折进 generic（只对 ins 位置有效）

`linalg.fill` 有两种位置，行为完全不同：

- 作为 **ins**：可以被 `FoldFillWithGenericOp` 折成标量常量。
- 作为 **outs**：不折。它不是融合对象，只是“初始化”。

`实测` ins 位置：

```bash
"$MLIR/mlir-opt" --linalg-fuse-elementwise-ops /tmp/mlir-anatomy/ch15/fill_input.mlir
```

```text
// 融合前
%1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<4x8xf32>) -> tensor<4x8xf32>
%3 = linalg.generic ... ins(%arg0, %1 : ...) outs(%2 : ...) { mulf ... }

// 融合后
%1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]}
  ins(%arg0 : tensor<4x8xf32>) outs(%0 : tensor<4x8xf32>) {
^bb0(%in: f32, %out: f32):
  %2 = arith.mulf %in, %cst : f32   // fill 的 value 直接变成常量
```

`实测` outs 位置（把 region 改成 `addf %s, %o`，即真的读 init）：

```bash
"$MLIR/mlir-opt" --linalg-fuse-elementwise-ops /tmp/mlir-anatomy/ch15/accumulate.mlir
```

```text
// 输出与输入逐字相同：fill + generic 都没动
%1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<4x8xf32>) -> tensor<4x8xf32>
%2 = linalg.generic {...} ins(%arg0, %arg1 : ...) outs(%1 : ...) {
^bb0(%in: f32, %in_0: f32, %out: f32):
  %3 = arith.addf %in, %in_0 : f32
  %4 = arith.addf %3, %out : f32
```

原因在源码：该 pattern 只遍历 `getDpsInputOperands()`。见 `ElementwiseOpFusion.cpp:2704`（`FoldFillWithGenericOp`），注释与循环体都在这一带。

## 形态 3：tile-and-fuse（transform 路径）

`transform.structured.fuse` 的语义是：**先把 target tile 成循环，再把它的 producer 贪心拉进循环体**。它和 elementwise fusion 正交——producer 可以是 matmul 这种 reduction op。

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %relu = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    %tiled, %loops:2 = transform.structured.fuse %relu tile_sizes [4, 8]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

`实测`（输入是 32x64 · 64x128 matmul + relu）：

```bash
"$MLIR/mlir-opt" --transform-interpreter --canonicalize --cse /tmp/mlir-anatomy/ch15/fuse_transform.mlir
```

```text
%1 = scf.for %arg2 = %c0 to %c32 step %c4 iter_args(%arg3 = %0) -> (tensor<32x128xf32>) {
  %2 = scf.for %arg4 = %c0 to %c128 step %c8 iter_args(%arg5 = %arg3) -> (tensor<32x128xf32>) {
    %extracted_slice = tensor.extract_slice %arg0[%arg2, 0] [4, 64] [1, 1]
    %extracted_slice_0 = tensor.extract_slice %arg1[0, %arg4] [64, 8] [1, 1]
    %extracted_slice_1 = tensor.extract_slice %0[%arg2, %arg4] [4, 8] [1, 1]
    %3 = linalg.fill ins(%cst : f32) outs(%extracted_slice_1 : tensor<4x8xf32>) -> tensor<4x8xf32>
    %4 = linalg.matmul ins(%extracted_slice, %extracted_slice_0 : tensor<4x64xf32>, tensor<64x8xf32>)
                       outs(%3 : tensor<4x8xf32>) -> tensor<4x8xf32>
    %extracted_slice_2 = tensor.extract_slice %arg5[%arg2, %arg4] [4, 8] [1, 1]
    %5 = linalg.generic {...} ins(%4 : tensor<4x8xf32>) outs(%extracted_slice_2 : tensor<4x8xf32>) { maximumf }
    %inserted_slice = tensor.insert_slice %5 into %arg5[%arg2, %arg4] [4, 8] [1, 1]
    scf.yield %inserted_slice : tensor<32x128xf32>
  }
  scf.yield %2 : tensor<32x128xf32>
}
```

三个观察点：

- relu 的循环边界成了 tile 边界，matmul 被切成 `4x64 · 64x8 → 4x8` 塞进体内，中间 `%4` 不落内存。
- **没加 `--canonicalize --cse` 时**，原始 matmul 仍留在循环外（死代码），体内还多出 `tensor.empty` + 多余的 `extract_slice` 链。`transform.structured.fuse` 不做 DCE，这是它的契约。
- 同样输入交给 `--linalg-fuse-elementwise-ops` 不会动：producer 是 `linalg.matmul`，不是 `GenericOp`（`实测`：融合后仍是 fill + matmul + generic 三个 op）。

## 合法性：pass 的六个判定点

元素融合的判定集中在 `areElementwiseOpsFusable`（`ElementwiseOpFusion.cpp:141`）。按顺序：

```text
fusedOperand
  ├─ 148 producer/consumer 都是 linalg.generic?        否 -> reject
  ├─ 155 producer 纯 tensor 语义 + 该 operand 是 ranked tensor?  否 -> reject
  ├─ 161 producer 的 iterator 全是 parallel?            否 -> reject（reduction 不融）
  ├─ 164 该 operand 是 consumer 的 ins（DPS input）?     否 -> reject（outs 不融）
  ├─ 172 consumer 该 operand 的 map 结果数 == producer 循环数?  否 -> reject
  ├─ 180 producer 结果 map 是 permutation?              否 -> reject
  └─ 187 consumer 有 reduction 时：融合后每个循环维仍有输入覆盖?  否 -> reject
```

还有一层在 pass 的默认控制函数里（`ElementwiseOpFusion.cpp:2807`）：

```cpp
ControlFusionFn defaultControlFn = [](OpOperand *fusedOperand) {
  Operation *producer = fusedOperand->get().getDefiningOp();
  return producer && producer->hasOneUse();
};
```

`实测` 多用户反例（producer 结果既被 consumer 用，又被 `return`）：融合后 IR 与输入逐字相同。

## 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| producer/consumer 都是 `linalg.generic` | `areElementwiseOpsFusable` | 静默不融合（named op 如 matmul 永不融） | 先 `--linalg-generalize-named-ops` |
| producer 纯 tensor 语义 | 同上 | 不融合；memref 语义可能别名 | `hasPureTensorSemantics()` |
| producer 迭代全 `parallel` | 同上 | 不融合（reduction producer 走 tile-and-fuse） | 看 `iterator_types` |
| 被融合 operand 是 consumer 的 ins | 同上 | outs 位置的 producer 不融 | 数 operand 段 |
| consumer 该 operand 的 map 结果数 == producer 循环数 | 同上 | 不融合（map 复合无解） | `indexing_maps` 对照 |
| producer 结果 map 是 permutation | 同上 | 不融合 | map 是否 `(d0,d1)->(d1,d0)` 类 |
| producer 结果单用户 | pass 默认 control fn（`hasOneUse`） | 不融合 | `--mlir-print-ir-after-all` 看是否变动 |
| 融合后 iteration domain 仍可推导 | `areElementwiseOpsFusable:187` + `isOpOperandCanBeDroppedAfterFusedLinalgs:81` | 保留 producer 结果，op 数不减 | 对比融合前后 op 数 |
| fill 只在 ins 位置可折成常量 | `FoldFillWithGenericOp` | outs 位置的 fill 原样保留 | 看 fill 用在哪一段 |

## op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| 初始化 | `linalg.fill` | 用标量写满 outs | ins 位置：`FoldFillWithGenericOp`；outs 位置：bufferize |
| 逐元素 generic | `linalg.generic`（全 parallel） | 每元素独立映射 | `FuseElementwiseOps`、`transform.structured.vectorize` |
| 命名逐元素 | `linalg.add`、`linalg.mul`、`linalg.exp` | 广播版逐元素 | 先 generalize 才能改 map / 参与部分融合 |
| 收缩 | `linalg.matmul`、`linalg.contract`、`linalg.reduce` | 含 reduction 迭代维 | tiling、向量化（`vector.contract`） |
| 形状重排 | `tensor.expand_shape`、`tensor.collapse_shape` | 改 iteration space | `FoldReshapeWithGenericOp*`（expansion/collapsing） |
| 边界 | `tensor.pad` | 常数/动态填充 | `FoldPadWithProducerReshapeOpByExpansion`、向量化 mask |
| 调度 | `transform.structured.fuse` | tile + 贪心拉 producer | transform interpreter |

## 融合后 IR 的形状：谁留下、谁消失

| 对象 | 融合后 | 说明 |
| --- | --- | --- |
| producer 的 `tensor.empty` | 消失 | 结果被替换，empty 成死代码 |
| producer 的 `linalg.fill`（outs 位置） | 消失 | 同上，DCE 掉，不是被折叠 |
| consumer 的 `tensor.empty` | **保留** | 它成为融合后 op 的真实 destination |
| producer region 的算术 | 内联到 consumer region 前部 | 顺序：producer 先，consumer 后 |
| producer 操作数的 map | 复合进 consumer map | 广播/转置语义由 map 承载 |
| `--canonicalize` | 清不掉剩下的 `tensor.empty` | empty 是缓冲区占位，bufferize 时才消 |

最后一行值得单独记：`tensor.empty` 不是“未初始化垃圾”，它是 DPS 的 destination 占位。融合后依然存在是正确行为，别拿它当没融干净的证据。

## 踩雷集锦

1. **以为融合会顺带做 DCE**
   错误写法：在 `transform.structured.fuse` 后直接看输出。
   真实后果：循环外残留一份未使用的 matmul，体内还有多余 `tensor.empty`。
   正确做法：追加 `--canonicalize --cse`，再判断结果。

2. **对 named op 直接跑 `--linalg-fuse-elementwise-ops`**
   错误写法：期望 `linalg.matmul` + `linalg.generic(relu)` 被融掉。
   真实后果：`实测` 三个 op 原样保留（producer 不是 GenericOp，第 148 行就 reject）。
   正确做法：要 tile-and-fuse 就用 `transform.structured.fuse`。

3. **producer 有第二个用户还期待融合**
   真实后果：`hasOneUse()` 为假，pattern 不匹配，IR 逐字不变，无任何 warning。
   正确做法：先复制/重算（clone）让 producer 单用户，或用 transform 路径显式控制。

4. **把 fill 放在 outs 位置还期待被折叠**
   真实后果：`FoldFillWithGenericOp` 只遍历 `getDpsInputOperands()`，outs 位置的 fill 不动。
   正确做法：确认 fill 是 ins 还是 outs；outs 的 fill 本来就该由 bufferization/循环初始化处理。

5. **改 region 后忘了 `linalg.yield` 的单值约束**
   错误写法：融合后手工编辑 region，yield 了两个值但 outs 只有一个。
   真实后果：`error: 'linalg.yield' op expects 1 operands` 类 verifier 报错。
   正确做法：yield 数量 == 输出元素数量。

6. **以为融合会顺带 generalize producer 的 map**
   真实后果：map 复合不上就静默不融（第 172/180 行）。
   正确做法：先 `--linalg-generalize-named-ops`，把 map 显式化再试。

7. **`transform.structured.fuse` 的循环结果个数写死**
   错误写法：`%tiled = transform.structured.fuse %relu tile_sizes [4, 8]`。
   真实后果：`error: 'transform.structured.fuse' op expects 2 loop results`（`实测`）。
   正确做法：按 tile_sizes 里非零维的个数写，`[4, 8]` → `%tiled, %loops:2`，返回类型 3 个 `!transform.any_op`；`[0, 8]` 只生成 1 个循环 → `%tiled, %loops:1` + 2 个 `!transform.any_op`（`实测`，写成 2 会报 `expects 1 loop results`）。

8. **对 reduction consumer 融合后维界丢失**
   真实后果：第 187 行的覆盖检查失败，直接不融。
   正确做法：保证融合后每个循环维至少有一个非融合输入定义它。

## 动手练习

1. **三链压一**
   把 `fill + add + mul` 扩成 `fill + add + mul + relu`（再加一个 generic），跑 `--linalg-fuse-elementwise-ops`，数 op 数变化；再跑 `--canonicalize`，确认 `tensor.empty` 还剩几个。

2. **制造一次不融合**
   给 producer 结果加第二个用户（`return %sum, %scaled`），确认 IR 不变；然后手工 clone 一份 producer 只给 consumer 用，确认这次融了。

3. **fill 的两个位置**
   写两个文件：fill 进 ins、fill 进 outs，各跑一次 `--linalg-fuse-elementwise-ops`，把差异写进一句话结论。

4. **tile-and-fuse 的边界**
   把 `tile_sizes` 从 `[4, 8]` 改成 `[8, 16]`，看 `extract_slice` 形状与 `scf.for` 步长；再改成 `[0, 8]`，确认第 0 维不再生成循环（循环结果个数也要跟着改）。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
cd /tmp/mlir-anatomy/ch15
sed -e 's/tile_sizes \[4, 8\]/tile_sizes [0, 8]/' \
    -e 's/%loops:2 =/%loops:1 =/' \
    -e 's/(!transform.any_op, !transform.any_op, !transform.any_op)/(!transform.any_op, !transform.any_op)/' \
    fuse_transform.mlir > fuse_no_m.mlir
"$MLIR/mlir-opt" --transform-interpreter --canonicalize --cse fuse_no_m.mlir | grep -c "scf.for"
```

`实测`输出 `1`：只剩 N 维一层循环，体内 matmul 的 M 维保持 `32x64` 整块（`extract_slice %arg0` 不再出现）。

## 本章重点整理

- **两条路径别混**：`--linalg-fuse-elementwise-ops` 融 generic 对 generic；`transform.structured.fuse` 做 tile + 拉 producer（可跨 reduction）。
- **融合 = region 内联 + map 复合**，不是移动 op。
- **outs 取 consumer 的**，producer 的 empty/fill 变死代码。
- **`hasOneUse` 是 pass 的默认闸门**（`ElementwiseOpFusion.cpp:2807`），多用户静默不融。
- **fill 只在 ins 位置折叠**；outs 位置的 fill 是初始化，不是融合对象。
- **`tensor.empty` 融合后保留是正确行为**，别拿它当失败信号。
- **transform 路径要自己补 `--canonicalize --cse`**，它不做清理。
- **静默不融是常态**：没有 warning，只能靠前后 op 数对比。

## 自我检核

- [ ] 能说出 elementwise fusion 的 6 个判定点
- [ ] 能解释为什么 `linalg.matmul` + relu 不被 pass 融合
- [ ] 能解释多用户 producer 为什么不融
- [ ] 知道 fill 在 ins / outs 两种位置的差别
- [ ] 能写出 `transform.structured.fuse` 的完整结果类型
- [ ] 能读懂融合后 map 的复合关系（广播例）
- [ ] 知道什么时候需要补 `--canonicalize --cse`
- [ ] 能区分“融合失败”和“融合成功但没清理”

## 延伸阅读

- **[MLIR 源码：`ElementwiseOpFusion.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Linalg/Transforms/ElementwiseOpFusion.cpp)**
  - **读哪里**：`areElementwiseOpsFusable:141`、`fuseElementwiseOps:341`、`FuseElementwiseOps:466`、`FoldFillWithGenericOp:2704`、`populateElementwiseOpsFusionPatterns:2760`。
  - **学什么**：判定点顺序、region 拼接的 11 步、默认 `hasOneUse` 控制函数。
  - **和本章关联**：本章所有“为什么不融”的答案都在这个文件。

- **[MLIR 源码：`LinalgTransformOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.td)**
  - **读哪里**：`FuseOp:455`（`tile_sizes`、`apply_cleanup`、`use_forall`、结果 `transformed` + variadic `loops`）。
  - **学什么**：transform 版融合把 tile 与 producer 拉取绑在一个 op 里。
  - **和本章关联**：形态 3 的签名与返回类型直接来自这里。

- **[MLIR 源码：`Passes.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/Passes.td)**
  - **读哪里**：`LinalgElementwiseOpFusionPass:167`。
  - **学什么**：pass 名与 dependent dialects。
  - **和本章关联**：确认 `--linalg-fuse-elementwise-ops` 是本构建的真实 pass 名。

- **[MLIR 官方文档：Linalg Dialect — Fusion](https://mlir.llvm.org/docs/Dialects/Linalg/)**
  - **读哪里**：elementwise fusion 与 fusion of reshapes 两节。
  - **学什么**：官方对“producer 必须全 parallel”的表述。
  - **和本章关联**：和源码判定点互为印证。

---

融合解决的是“中间结果不要落内存”。下一章换个方向：把整个 iteration space 折叠成向量，让一次指令处理多个元素——向量化的入口、产物形态和它挑剔的条件。

→ [Ch 16 Vectorization 的入口与边界](./16-linalg-vectorization.md)
