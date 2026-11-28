# Ch 38 陌生方言解剖：以 TOSA 为例迁移七刀法

> **目标**：拿到一个没学过的方言（这里用 TOSA），30 分钟内回答四个问题：它允许什么类型、op 怎么分族、verifier 守什么、降到哪去。学完本章，你能独立跑通 `tosa.add` 与 `tosa.conv2d` 的 parse 和四条 lowering 出口，并能解释每条出口为什么只吃一部分 op。
>
> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。实验文件统一放在 `/tmp/mlir-anatomy/ch38/`；正文片段可原样落盘。

## 为什么需要这个？

前面大多数章节解剖的是“主线方言”：它们的源码位置、pipeline 位置、和相邻方言的关系，课程已经铺好。真实工作里你遇到的是没铺好的方言：TOSA、StableHLO、TensorFlow、某个厂商自定义 dialect。你不可能每次都从头读完整棵源码树。

七刀法的价值在这里才完全显现：它不是 `linalg` 专用模板，而是一个**可迁移的取证顺序**。本章拿 TOSA 做一次完整迁移，重点不是背 TOSA op，而是让你看到：

- 一个“规范方言”可以几乎不实现变换接口，仍然能被完整 lowering；
- 它的出口不是一个 pass，而是**按 op 族拆开的多个 pass**；
- 同一个 `tosa.conv2d`，在 `tosa-to-linalg` 和 `tosa-to-linalg-named` 里的命运不同；
- 判断“该跑哪个 pass”的依据，来自 `.td` 里的 pass 基类和 op 的 trait，不是试错。

## 先建立直觉：TOSA 是算子契约层，不是循环层

TOSA（Tensor Operator Set Architecture）是面向推理图的算子规范。它描述“一个卷积/激活/池化做什么”，不描述“循环怎么排、内存怎么分”。所以它天然停在流水线的前段：

```text
 前端框架图
     |
     v
+-----------------------------+
| TOSA graph                  |  tensor + quant + !tosa.shape
| tosa.add / conv2d / ...     |  无 memref / 无 scf / 无 DPS
+-----------------------------+
     |  tosa-to-linalg(-named)
     v
+-----------------------------+
| linalg on tensors           |  DPS、TilingInterface、可 bufferize
+-----------------------------+
     |  one-shot-bufferize -> loops -> llvm
     v
   LLVM IR -> .o
```

这张图决定了解剖重点：TOSA 的“变换契约”几乎为空，它的“出口契约”特别重。你不能对 `tosa.conv2d` 直接 tile，也不能直接 bufferize；必须先经 conversion 进入 `linalg`，后面才有课程 Ch11–Ch29 的那套玩法。

## 第一刀：类型与不变量

TOSA 的类型约束集中在 `mlir/include/mlir/Dialect/Tosa/IR/TosaTypesBase.td`。先看三个入口：

| 类型 | 定义位置 | 允许什么 | 不允许什么 |
|---|---|---|---|
| `Tosa_Tensor` | `TosaTypesBase.td:229` | ranked 或 unranked tensor，元素是 `Tosa_AnyNumber` | memref、vector、tuple |
| `Tosa_Tensor4D` | `TosaTypesBase.td:250` | 恰好 rank 4 的 TOSA tensor | rank 3/5，哪怕元素类型合法 |
| `!tosa.shape<N>` | `TosaTypesBase.td:347` | 静态 rank N、元素为 index 的 shape 值 | 当普通 tensor 用；它不是数据 |

`Tosa_AnyNumber` 在 `TosaTypesBase.td:160`，展开是 `Tosa_Int`（无符号 + signless 整数）、`Tosa_QuantizedInt`、`AnyFloat`、`MXI8`、`Tosa_MXInt8`、`Tosa_BlockScaled`。注意两点：

1. **TOSA 整数默认按二进制补码解释为有符号**，但类型本身可以是 signless 或 unsigned（`TosaTypesBase.td:60-64` 的注释写明这是为实验放宽）。
2. **量化类型是 `quant` 方言的 `!quant.uniform`**，不是 TOSA 自己定义的类型。TOSA 只是允许它出现在 tensor 元素位置。

实测一个量化 `tosa.add` 能 parse：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch38/quant.mlir
```

```text
module {
  func.func @qadd(%arg0: tensor<4x8x!quant.uniform<i8:f32, 5.000000e-01>>, ...) -> ... {
    %0 = tosa.add %arg0, %arg1 : (tensor<4x8x!quant.uniform<i8:f32, 5.000000e-01>>, ...) -> ...
```

还有一个容易忽略的 1.1 变化：`tosa.reshape` 现在吃两个操作数，第二个是 `!tosa.shape<N>`，不是属性（`TosaOps.td:2163-2166`）。写成旧式 `{new_shape = ...}` 会直接报“expected 2 operands”。

## 第二刀：op 语义族

不要按字母读 `TosaOps.td`。按“它消费什么、产出什么”分族，才能一眼看出该走哪条 lowering：

| 族 | 代表 op | 语义 | 典型消费者 |
|---|---|---|---|
| 逐元素算术 | `tosa.add`、`tosa.sub`、`tosa.mul` | 广播后逐元素计算 | `tosa-to-linalg` → `linalg.generic` / `linalg.elementwise` |
| 激活/比较 | `tosa.abs`、`tosa.maximum`、`tosa.greater` | 逐元素一元/二元 | 同上，body 里变 `math.*` / `arith.*` |
| 卷积/池化 | `tosa.conv2d`、`tosa.depthwise_conv2d`、`tosa.avg_pool2d` | 带 pad/stride/dilation 的窗口计算 | `tosa-to-linalg-named` → `linalg.conv_2d_*` / `linalg.depthwise_conv_2d_*` |
| 形状/搬运 | `tosa.reshape`、`tosa.slice`、`tosa.pad`、`tosa.concat` | 只改布局/边界，不算数 | `tosa-to-tensor` → `tensor.collapse_shape` 等 |
| 量化缩放 | `tosa.apply_scale`、`tosa.rescale` | 定点乘移/缩放 | `tosa-to-arith` → `arith.muli`/`shli` 等 |
| 常量/元信息 | `tosa.const`、`tosa.const_shape` | 常量与 shape 值 | 各 pass 的匹配器、shape 推断 |

分族之后，一条重要结论自然浮现：**TOSA 的 lowering 出口是按族切的**。你把 `tosa.add` 丢给 `tosa-to-tensor` 不会报错，它只是不动；你把 `tosa.conv2d` 丢给 `tosa-to-linalg` 会 failed to legalize。这不是 bug，是 pass 的职责边界。

## 第三刀：ODS / verifier / trait

TOSA 的 op 基类在 `TosaOpBase.td`：

- `Tosa_Op`（`TosaOpBase.td:460`）给所有 op 加 `TosaOpInterface` 和 `TosaResolvableShapeOperands`。
- `Tosa_ElementwiseOp`（`TosaOpBase.td:464`）再加 `InferShapedTypeOpInterface`、`ResultsBroadcastableShape`、`TosaElementwiseOperator`、`SameOperandsAndResultRank`、`NoMemoryEffect`。
- `Tosa_ConvOp`（`TosaOpBase.td:486`）加 `SameVariadicOperandSize`（让可选 zero point 能省略）和 `NoMemoryEffect`。

这些 trait 不是装饰。`SameOperandsAndResultRank` 的 verifier 实现在 `mlir/include/mlir/IR/OpDefinition.h:1125`，报错文本来自 `mlir/lib/IR/Operation.cpp:1181`。实测：

```mlir
func.func @bad_add(%a: tensor<4x8xf32>, %b: tensor<8xf32>) -> tensor<4x8xf32> {
  %0 = tosa.add %a, %b : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
```

```text
bad_add.mlir:2:8: error: 'tosa.add' op operands don't have matching ranks
```

`tosa.add` 自己还挂了 `Commutative` 和 `SameOperandsAndResultElementType`（`TosaOps.td:867-870`）。前者让 canonicalize 可以交换操作数，后者禁止 `f32 + i32` 这种混算。

`tosa.conv2d` 的 verifier 更重：它要检查 pad/stride/dilation 的长度、zero point 的合法性、bias 与输出通道的关系。卷积的 zero point 不是随手传个 SSA 值就行，lowering 时需要**静态可判定**，原因见下一节。

## 第四刀：interfaces

这是 TOSA 最反直觉的一刀：**它几乎不实现变换接口**。

`TosaInterfaces.td:18` 只定义了一个 `TosaOpInterface` 标记接口。逐元素 op 通过基类实现 `InferShapedTypeOpInterface`（用于 shape 推断），部分 op 实现 `ReifyRankedShapedTypeOpInterface`。但你在 TOSA 里找不到：

- `TilingInterface`：所以 `transform.structured.tile_using_for` 匹配不到 `tosa.conv2d`；
- `BufferizableOpInterface`：所以 `--one-shot-bufferize` 不会把 TOSA tensor 变成 memref；
- `DestinationStyleOpInterface`：TOSA 没有 `ins`/`outs` 的 DPS 语义。

这不是缺陷，是分层选择。TOSA 的定位是“图级算子规范”，变换能力交给下游 `linalg`。所以正确的接口消费图是：

```text
tosa.*  --(conversion pass)-->  linalg.*  --(TilingInterface)--> tiled linalg
                                      |
                                      +--(BufferizableOpInterface)--> memref
```

判断一个陌生方言能不能直接 tile，最快的检查不是读文档，而是：

```bash
"$MLIR/mlir-opt" --help | grep -i "tosa-to"
grep -n "TilingInterface\|BufferizableOpInterface" \
  /home/ubuntu/llvm/llvm-project/mlir/include/mlir/Dialect/Tosa/IR/*.td
```

第二条命令在 TOSA 上没有输出——这就是答案。

## 第五刀：canonicalize / fold

TOSA 的 fold 很务实，主要围绕常量和单位元。`tosa.add` 有 `hasFolder = 1`，`tosa.const` 有 `ConstantLike` + `Pure`（`TosaOps.td:2735`）。实测 `add(x, 0)` 被 canonicalize 折掉：

```bash
"$MLIR/mlir-opt" --canonicalize /tmp/mlir-anatomy/ch38/fold.mlir
```

```text
module {
  func.func @fold_add(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    return %arg0 : tensor<4x8xf32>
  }
}
```

同一个文件跑 `--cse` 不会折，只会保留 `tosa.const` 和 `tosa.add`。所以“IR 没变”不等于“pass 没跑”，要看 pass 的职责：CSE 只消公共子表达式，fold 才做代数化简。

TOSA 还有一组自己的 canonicalize pass：`--tosa-reduce-transposes`、`--tosa-reduce-reshapes`、`--tosa-make-broadcastable`。它们不是通用 canonicalizer 的替代，而是针对图级模式的专用清理。读法一样：先 `--help | grep tosa`，再看 `mlir/lib/Dialect/Tosa/Transforms/` 里的实现。

## 第六刀：典型变换与 pipeline

TOSA 没有 tiling/fusion/vectorization。它的“典型变换”是**图准备**：

| 阶段 | pass | 作用 | 什么时候需要 |
|---|---|---|---|
| 形状推断 | `--tosa-infer-shapes` | 把 unranked/动态 shape 推成静态 | lowering 前 |
| 广播对齐 | `--tosa-make-broadcastable` | 把 rank 不足的输入 reshape 到同 rank | 逐元素 op 带广播时 |
| 目标环境 | `--tosa-attach-target` | 写 `tosa.target_env` 属性 | 需要 validate 或固定 profile 时 |
| 规范校验 | `--tosa-validate` | 按 target env 检查 op/dtype 组合 | 产品化流水线 |
| 组合入口 | `--tosa-to-linalg-pipeline` | decomposition → canonicalize → shape → named → generic | 想一把梭时 |

`--tosa-to-linalg-pipeline` 的真实顺序在 `mlir/lib/Conversion/TosaToLinalg/TosaToLinalgPass.cpp:89-125`：optional decompositions → canonicalize → infer shapes → make broadcastable → **named** → canonicalize → constant fold → 再一次 make broadcastable → attach target/validate → **generic**。这解释了为什么 pipeline 跑 `tosa.add` 得到的是命名 op，而不是 generic：

```bash
"$MLIR/mlir-opt" --tosa-to-linalg-pipeline /tmp/mlir-anatomy/ch38/add.mlir
```

```text
module attributes {tosa.target_env = #tosa.target_env<...>} {
  func.func @add(...) -> tensor<4x8xf32> {
    %0 = tensor.empty() : tensor<4x8xf32>
    %1 = linalg.elementwise <add> ins(%arg0, %arg1 : ...) outs(%0 : ...) -> tensor<4x8xf32>
```

## 第七刀：lowering 出口

TOSA 有四个直接出口，外加一个组合 pipeline。先看它们的 pass 基类，这是“能不能在 module 层跑”的根源：

| pass | 注册位置 | 基类 | 作用域 |
|---|---|---|---|
| `--tosa-to-linalg` | `Conversion/Passes.td:1451` | `InterfacePass<..., FunctionOpInterface>` | 必须嵌在 `func.func(...)` |
| `--tosa-to-linalg-named` | `Conversion/Passes.td:1482` | `InterfacePass<..., FunctionOpInterface>` | 必须嵌在 `func.func(...)` |
| `--tosa-to-arith` | `Conversion/Passes.td:1426` | `Pass<"tosa-to-arith">` | module 层可跑 |
| `--tosa-to-tensor` | `Conversion/Passes.td:1575` | `Pass<"tosa-to-tensor">` | module 层可跑 |

### 出口 1：逐元素 → linalg

```bash
"$MLIR/mlir-opt" --pass-pipeline='builtin.module(func.func(tosa-to-linalg))' \
  /tmp/mlir-anatomy/ch38/add.mlir
```

```text
#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @add(%arg0: tensor<4x8xf32>, %arg1: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = tensor.empty() : tensor<4x8xf32>
    %1 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg0, %arg1 : ...) outs(%0 : ...) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %2 = arith.addf %in, %in_0 : f32
      linalg.yield %2 : f32
```

body 的构造在 `mlir/lib/Conversion/TosaToLinalg/TosaToLinalg.cpp:96`，`AddOp` 的 float/integer 分支分别在 `:116` 和 `:120`。这解释了为什么 `tosa.add` 落到 `arith.addf`/`arith.addi` 而不是 `linalg.add`：generic 的 body 才是语义落点。

换成 named 出口：

```bash
"$MLIR/mlir-opt" --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named))' \
  /tmp/mlir-anatomy/ch38/add.mlir
```

```text
%1 = linalg.elementwise <add> ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<4x8xf32>)
     outs(%0 : tensor<4x8xf32>) -> tensor<4x8xf32>
```

### 出口 2：卷积 → linalg named

`tosa.conv2d` 只出现在 named pass。用 `--tosa-to-linalg` 会得到：

```text
error: failed to legalize operation 'tosa.conv2d'
```

这不是输入写错，是 generic pass 没有 conv pattern。正确入口：

```bash
"$MLIR/mlir-opt" --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named))' \
  /tmp/mlir-anatomy/ch38/conv.mlir
```

```text
%3 = linalg.generic {...} ins(%arg2 : tensor<4xf32>) outs(%2 : tensor<1x6x6x4xf32>) {...}
%4 = linalg.conv_2d_nhwc_fhwc {dilations = dense<1> : tensor<2xi64>,
      strides = dense<1> : tensor<2xi64>}
      ins(%arg0, %arg1 : tensor<1x8x8x3xf32>, tensor<4x3x3x3xf32>)
      outs(%3 : tensor<1x6x6x4xf32>) -> tensor<1x6x6x4xf32>
```

注意 `linalg.conv_2d_nhwc_fhwc` 的权重布局：TOSA 的 weight 是 `[O, H, W, I]`（output, height, width, input；测试里 `tensor<28x3x3x27>` 的 27 就是输入通道），正好等于 FHWC，所以默认路径不插 transpose。想要 HWCF，加 `prefer-conv2d-kernel-layout-hwcf=true`，会插入一个 `linalg.transpose` 把 OHWI 变 HWIO：

```bash
"$MLIR/mlir-opt" --pass-pipeline='builtin.module(func.func(tosa-to-linalg-named{prefer-conv2d-kernel-layout-hwcf=true}))' \
  /tmp/mlir-anatomy/ch38/conv.mlir | grep -E "transpose|conv_2d"
```

```text
%transposed = linalg.transpose ins(%arg1 : tensor<4x3x3x3xf32>) outs(%2 : tensor<3x3x3x4xf32>) permutation = [1, 2, 3, 0]
%5 = linalg.conv_2d_nhwc_hwcf {...} ins(%arg0, %transposed : ...) outs(%4 : ...)
```

`ConvConverter` 的匹配逻辑在 `mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp:371`，zero point 的静态判定在 `:397` 调 `getInputZeroPoint()`。这个函数只认常量：`mlir/lib/Dialect/Tosa/IR/TosaOps.cpp:2998` 的 `getZeroPoint` 第一行就是 `matchPattern(val, m_Constant(&zpAttr))`。把 zero point 写成函数参数，lowering 会 failed to legalize——这是实测过的真实坑。

### 出口 3：标量/量化 → arith

`tosa-to-arith` 只处理标量语义的 op，最典型是 `tosa.apply_scale`：

```bash
"$MLIR/mlir-opt" --tosa-to-arith="include-apply-rescale=true use-32-bit=true" \
  /tmp/mlir-anatomy/ch38/scale.mlir > /tmp/mlir-anatomy/ch38/scale.arith.mlir
grep -c "arith\." /tmp/mlir-anatomy/ch38/scale.arith.mlir
```

```text
39
```

一个 `tosa.apply_scale` 展开成 39 条 arith op。关键片段：

```text
%0 = arith.extui %arg2 : i8 to i32
%low, %high = arith.mulsi_extended %arg0, %arg1 : i32
%1 = arith.cmpi sge, %0, %c32_i32 : i32
%5 = arith.select %1, %c0_i32, %3 : i32
%10 = arith.shrui %low, %c30_i32 : i32
```

实现分两条：`ApplyScaleGenericOpConverter`（`TosaToArith.cpp:60`）和 `ApplyScale32BitOpConverter`（`:127`）。`include-apply-rescale` 默认是 false（`Passes.td:1438`），不显式打开时 `apply_scale` 会留在 IR 里。

同样地，`tosa-to-arith` 对 `tosa.add` 不动：

```text
module { func.func @add(...) { %0 = tosa.add ... } }
```

因为 `tosa.add` 属于 tensor 逐元素族，不归 arith 出口管。

### 出口 4：形状/搬运 → tensor

`tosa.reshape` 的 1.1 写法带 `!tosa.shape`：

```mlir
%shape = tosa.const_shape values(dense<[3, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
%0 = "tosa.reshape"(%a, %shape) : (tensor<2x6xf32>, !tosa.shape<2>) -> tensor<3x4xf32>
```

```bash
"$MLIR/mlir-opt" --tosa-to-tensor /tmp/mlir-anatomy/ch38/reshape.mlir
```

```text
%collapsed = tensor.collapse_shape %arg0 [[0, 1]] : tensor<2x6xf32> into tensor<12xf32>
%expanded = tensor.expand_shape %collapsed [[0, 1]] output_shape [3, 4] : tensor<12xf32> into tensor<3x4xf32>
```

`tosa-to-tensor` 的四个 converter 在 `TosaToTensor.cpp`：reshape `:225`、slice `:272`、pad `:338`、concat `:405`。它只处理“不改数值、只改视图”的 op；`tosa.add` 传进去原样返回。

## TOSA 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| 元素类型 ∈ `Tosa_AnyNumber` | `TosaTensorOf`（`TosaTypesBase.td:229`） | parse 期类型错误 | `mlir-opt` 直接跑最小 IR |
| rank 匹配 | `SameOperandsAndResultRank`（`OpDefinition.h:1125`） | `operands don't have matching ranks` | 故意传 rank 不同的两个 tensor |
| 逐元素不混算类型 | `SameOperandsAndResultElementType`（`TosaOps.td:867`） | verifier 报 element type 不一致 | `f32` + `i32` 试一次 |
| 卷积 weight/bias 静态 | `ConvConverter` 匹配器（`TosaToLinalgNamed.cpp:420`） | failed to legalize | 把 weight 写成动态 shape |
| zero point 静态可判定 | `getZeroPoint`（`TosaOps.cpp:2998`） | failed to legalize | zp 用函数参数而非 `tosa.const` |
| shape 操作数类型 | `Tosa_Shape`（`TosaTypesBase.td:347`） | `expected 2 operands` 或类型错 | reshape 旧写法试一次 |
| pass 作用域 | `InterfacePass<FunctionOpInterface>`（`Passes.td:1451`） | `unable to schedule pass ... on builtin.module` | 顶层直接跑 `--tosa-to-linalg` |

## 陌生方言 30 分钟解剖清单

按时间盒执行，每步都有可验证产出：

| 时间 | 动作 | 命令/位置 | 产出 |
|---|---|---|---|
| 0–3 min | 找 dialect 入口 | `mlir/include/mlir/Dialect/<X>/IR/` | 类型文件、op 文件、interface 文件 |
| 3–8 min | 读类型约束 | `*Types*.td`、`*OpBase.td` | 合法/非法类型组合表 |
| 8–13 min | 给 op 分族 | `*Ops.td` 的 `summary` + 操作数/结果 | 6–8 族，每族 1 个代表 |
| 13–18 min | 找 verifier/trait | `hasVerifier`、`DeclareOpInterfaceMethods`、trait 列表 | 每条不变量的报错文本 |
| 18–22 min | 查接口 | `grep -n "TilingInterface\|BufferizableOpInterface"` | 能否直接 tile/bufferize |
| 22–26 min | 查 pass | `mlir-opt --help \| grep -i <x>`；`Conversion/Passes.td` | 出口列表 + 作用域 |
| 26–30 min | 跑最小闭环 | 最小 IR → parse → 每个出口各跑一次 | 真实输出与残留 op |

清单的核心不是“读完”，而是**每一步都留下可复现证据**。30 分钟后你应该能回答：这个方言有没有 DPS、能不能直接 bufferize、它的 conv 走哪个 pass、zero point 为什么必须是常量。

## 踩雷集锦

1. **在 module 层跑 `--tosa-to-linalg`**
   错误写法：`mlir-opt --tosa-to-linalg add.mlir`
   真实报错：`unable to schedule pass 'TosaToLinalg' on a PassManager intended to run on 'builtin.module'!`
   正确做法：`--pass-pipeline='builtin.module(func.func(tosa-to-linalg))'`。

2. **以为 `tosa-to-linalg` 能降 conv2d**
   错误写法：对 `tosa.conv2d` 只跑 generic pass。
   真实报错：`failed to legalize operation 'tosa.conv2d'`。
   正确做法：conv 归 `tosa-to-linalg-named`；generic 只吃逐元素/归约。

3. **zero point 用函数参数**
   错误写法：`func.func @conv(%izp: tensor<1xf32>, ...)` 再传给 `tosa.conv2d`。
   真实后果：`failed to legalize`，因为 `getZeroPoint` 只 match 常量。
   正确做法：`%izp = "tosa.const"() <{values = dense<0.0> : tensor<1xf32>}>`。

4. **把 `tosa.reshape` 写成旧属性形式**
   错误写法：`tosa.reshape %a {new_shape = array<i64: 3, 4>}`。
   真实报错：`'tosa.reshape' op expected 2 operands, but found 1`。
   正确做法：先 `tosa.const_shape`，再用 `"tosa.reshape"(%a, %shape)`。

5. **对 `tosa.add` 跑 `tosa-to-tensor` 然后以为失败**
   真实输出：op 原样保留，exit code 仍是 0。
   正确理解：pass 只匹配自己负责的族；“没变”不是“报错”。

6. **对 `tosa.apply_scale` 忘了开 `include-apply-rescale`**
   真实输出：`tosa.apply_scale` 留在 IR，arith 计数为 0。
   正确做法：`--tosa-to-arith="include-apply-rescale=true use-32-bit=true"`。

7. **把量化类型当成 TOSA 自定义类型**
   错误写法：找 `!tosa.quant`。
   真实类型：`!quant.uniform<i8:f32, 0.5>`，属于 `quant` 方言。
   正确做法：在 tensor 元素位置内联写，TOSA 只做类型约束。

8. **用 `--cse` 期待代数折叠**
   真实输出：`add(x, 0)` 不变。
   正确做法：`--canonicalize` 才会触发 `tosa.add` 的 fold。

## 动手练习

1. **给 conv2d 加 padding，观察输出 shape**
   把 `conv.mlir` 的 `pad([0,0,0,0])` 改成 `pad([1,1,1,1])`，重跑 named pass。验证点：输出从 `1x6x6x4` 变 `1x8x8x4`，`linalg.conv_2d_nhwc_fhwc` 仍在。再改成非对称 `[0,1,0,1]`，看 verifier 是否接受。

2. **让 `tosa-to-linalg` 处理一个它不认识的 op**
   把 `conv.mlir` 里的 `tosa.conv2d` 换成 `tosa.depthwise_conv2d`，先跑 generic 再跑 named。验证点：generic 报 failed to legalize；named 能出 `linalg.depthwise_conv_2d_nhwc_hwcm`。

3. **用 `--tosa-to-linalg-pipeline` 对比 named 出口**
   同一个 `add.mlir` 分别跑 `--pass-pipeline='...tosa-to-linalg'` 和 `--tosa-to-linalg-pipeline`。验证点：前者 `linalg.generic`，后者 `linalg.elementwise <add>`；后者多出 `tosa.target_env`。

4. **验证 zero point 的静态约束**
   把 `conv.mlir` 的 `%izp` 从 `tosa.const` 改成函数参数，重跑 named pass。验证点：复现 `failed to legalize`；再改回常量恢复成功。用 `grep -n "getZeroPoint" TosaOps.cpp` 找到源码依据。

## 本章重点整理

- TOSA 是**算子契约层**：只有 tensor/quant/shape，没有 memref/scf/DPS。
- 类型入口是 `Tosa_Tensor`、`Tosa_Tensor4D`、`!tosa.shape<N>`；量化类型来自 `quant` 方言。
- op 按族消费：逐元素走 generic，conv/pool 走 named，reshape/slice/pad 走 tensor，apply_scale 走 arith。
- TOSA 几乎不实现变换接口，所以不能直接 tile/bufferize；必须先降到 linalg。
- `tosa-to-linalg` 和 `tosa-to-linalg-named` 都是 `InterfacePass<FunctionOpInterface>`，必须嵌在 `func.func`。
- conv 的 zero point 必须静态可判定，`getZeroPoint` 只 match 常量。
- `tosa.apply_scale` 默认不降，要显式 `include-apply-rescale=true`。
- 陌生方言的解剖顺序：类型 → op 族 → verifier/trait → interface → canonicalize → pass → 最小闭环。

## 自我检核

- [ ] 能说出 TOSA 允许的三种“类型角色”：数据 tensor、量化元素、shape 值
- [ ] 能解释为什么 `tosa.conv2d` 在 generic pass 里 failed to legalize
- [ ] 能写出 nest 到 `func.func` 的 `tosa-to-linalg` 命令
- [ ] 能解释 zero point 为什么不能是函数参数
- [ ] 能区分 `tosa-to-linalg`、`tosa-to-linalg-named`、`tosa-to-arith`、`tosa-to-tensor` 的职责
- [ ] 能用一条 grep 判断方言是否实现 `TilingInterface`
- [ ] 能复现 `add(x, 0)` 的 canonicalize 折叠
- [ ] 能在 30 分钟内给新方言列出出口清单

## 延伸阅读

- **`mlir/include/mlir/Dialect/Tosa/IR/TosaOps.td`**
  读哪里：`AddOp`（867）、`Conv2DOp`（206）、`ReshapeOp`（2151）。
  学什么：ODS 的 arguments/results/trait 怎么把规范翻译成 verifier。
  和本章关联：第三刀的全部证据来源。

- **`mlir/lib/Conversion/TosaToLinalg/TosaToLinalgPass.cpp`**
  读哪里：`addTosaToLinalgPasses`（89-125）、pipeline 注册（143）。
  学什么：named 先于 generic 的顺序，以及 target env/validate 的插入点。
  和本章关联：解释 `--tosa-to-linalg-pipeline` 的真实行为。

- **`mlir/lib/Conversion/TosaToLinalg/TosaToLinalgNamed.cpp`**
  读哪里：`ConvConverter`（371 起）、`getInputZeroPoint` 调用（397）。
  学什么：conv 的匹配条件、weight 布局转换、zero point 静态约束。
  和本章关联：出口 2 的全部细节。

- **`mlir/lib/Conversion/TosaToArith/TosaToArith.cpp`**
  读哪里：`ApplyScaleGenericOpConverter`（60）、`ApplyScale32BitOpConverter`（127）。
  学什么：定点缩放怎么展开成 39 条 arith。
  和本章关联：出口 3 的真实输出。

- **`mlir/test/Conversion/TosaToLinalg/` 与 `mlir/test/Conversion/TosaToTensor/`**
  读哪里：每个 `RUN:` 行就是一条可复现命令。
  学什么：pass 的输入/输出契约，比文档更准。
  和本章关联：把本章的最小 IR 扩成完整测试矩阵。

---
→ [Final Project：一条可跑的 tensor→linalg→llvm 方言流水线](./final-project-dialect-pipeline.md)
