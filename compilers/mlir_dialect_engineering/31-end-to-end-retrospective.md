# Ch 31 — 端到端复盘：qtx 从 spec 到 upstream-ready

> **目标**：把前 30 章拆开的机制重新装回一条交付链。读完你要能回答三个问题：qtx 的每个设计决策当初在防什么、哪些决策后来被证明要改、如果从零再来一次你会把哪几件事提前做。本章不是 API 总结，而是一份**决策与 bug 的审计报告**。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，LLVM/MLIR `24.0.0git`（assertions ON）。qtx 参考实现位于 `compilers/mlir_dialect_engineering/qtx/`，构建在 `/tmp/qtx-build`，lit 5/5。实验产物在 `/tmp/mlir-de-w13/`。
>
> **前置**：Ch 14（方言设计）、Ch 15（参数化类型）、Ch 17（fold）、Ch 20–23（conversion/bufferization/LLVM）、Ch 25（测试）、Ch 29–30（文档与评审）。本章默认你已经在这些章节里见过对应机制，只做串联与复盘。
>
> **证据约定**：`实测` 是在本机这棵树和这个构建上真实跑出的输出；`源码依据` 指向本树文件与行号；`回退实验` 是把 qtx 复制到 `/tmp` 后逐个撤掉修复点、重新构建得到的失败输出，用来证明修复确实在起作用——仓库里的 qtx 仍是 5/5 通过。所有回退实验都注明命令与输出，不做“当时大概是这个错”的补写。

---

## 31.1 复盘对象：一个 2.5k 行的方言

先给交付物拍一张快照，后面的每个判断都能落回这些数字：

| 维度 | 事实 | 证据 |
|---|---|---|
| 源码规模 | 2491 行（含 `.td`、`.cpp`、`.h`、测试与 CMake） | `find qtx -type f \| xargs wc -l` |
| 方言单元 | 1 个类型 `!qtx.qtensor`、1 个 enum attr `#qtx.round`、6 个 op | `QtxTypes.td:24`、`QtxDialect.td:66`、`QtxOps.td:21/54/90/123/158/191` |
| 负控 | 22 条 `expected-error` | `grep -c expected-error qtx/test/IR/verify-errors.mlir` |
| lit | 5 个文件、5 个测试，5/5 通过 | 31.9 的 `ninja check-qtx` 输出 |
| e2e | qtx → linalg → memref/LLVM → 可执行文件，运行返回 1 | 31.8 的命令与退出码 |

这里有一个容易被忽略的事实：**2491 行里真正的“算法”很少**。rounding 与 saturation 的核心逻辑加起来只有一百多行；大部分代码在维护“类型身份、合法性、边界转换、测试证据”。这正是方言工程与写 pass 的区别——你交付的是一组不变量，而不是一段变换逻辑。

复盘要回答三个问题：

1. **决策**：每个“为什么这样而不是那样”的取舍，代价是什么？
2. **bug**：哪些错误不是 pattern 写错，而是接缝（printer、TypeConverter、边界、builder 插入点）错位？
3. **可迁移性**：哪些经验能直接搬到一个全新的方言？

---

## 31.2 时间线：七个阶段与它们留下的接缝

qtx 不是按章节顺序长出来的，而是按“下一层需要什么证据”推进的：

| 阶段 | 产物 | 通过判据 | 留给下一阶段的接缝 |
|---|---|---|---|
| 1. spec | `qtx-spec.md`：语义、非目标、类型语法、降级表、版本路线 | 每个 op 都有“拒绝什么” | 类型身份里必须带 qparams |
| 2. 类型与属性 | `QtxTypes.td`、`QtxDialect.td` 的 `RoundMode` | 非法类型在 parse/verify 被拒 | 类型参数要在 conversion 里被擦除 |
| 3. ops 与 verifier | `QtxOps.td` + `QtxOps.cpp`，22 条负控 | 非法 IR 无法通过 `qtx-opt` | fold 必须与 verifier 的语义一致 |
| 4. fold | 5 类语义 fold + `ConstantLike` | canonicalize 收敛且不改数值 | fold 返回 Attribute 时要能物化 |
| 5. conversion | `QtxToLinalg.cpp`，6 个 pattern | 转换后 0 个 `qtx.`、0 个未解析 cast | 函数边界与 signedness 必须显式处理 |
| 6. e2e | 固定 pipeline + `mlir-translate` + `clang` | 可执行文件跑出预期返回码 | 任何缺 pass 都会在 translate 处爆 |
| 7. tests | 5 层矩阵的前 4 层 + e2e 手工脚本 | `ninja check-qtx` 5/5 | bytecode、文档、release note 还没有 |

这条时间线有一个重要性质：**返工成本随阶段指数上升**。类型参数改一次，conversion、测试、文档全部要跟着改；fold 规则改一次，只需要改一个文件加一条测试。所以后文的“如果重来一次”几乎都指向“把证据前移”。

---

## 31.3 阶段一：spec 的价值是“拒绝清单”

`qtx-spec.md` 的四个设计目标（定位单一、语义自足、可降级、拒绝隐式魔法）里，真正约束实现的是最后一条。spec 用四个非目标把范围钉死：

- 不做 per-channel / per-block（`qtx-spec.md:19`）；
- 不做动态 shape（`:20`）；
- 不做训练/fake-quant（`:21`）；
- 不实现 `BufferizableOpInterface`（`:22`）。

这四条不是“以后再说”，而是**每一条都对应一个 verifier 或一个缺失的接口**。例如“不做动态 shape”直接变成 `QTensorType::verify` 里对负维度的拒绝（`qtx/lib/IR/QtxTypes.cpp:116`），以及 parser 的 `parseDimensionList(..., /*allowDynamic=*/false, ...)`（`:71-73`）。如果 spec 只写“支持静态 shape”，实现者很可能在 parser 里接受 `?`，然后在 conversion 里崩掉。

spec 还固定了两个容易吵起来的形式问题：

1. **qparams 放进类型**，而不是每个 op 的 attr。于是 `!qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>` 的类型身份包含 shape、storage、scale、zero point 四件事。
2. **降级目标写死为 linalg + arith**（`qtx-spec.md:155-164`），而不是直接到 LLVM。这让 conversion 可以复用成熟的 linalg bufferization 与 loop lowering，代价是多一段 pipeline。

一个小的不一致值得记录：spec 的版本路线写“5 个 op”（`:169`），实际 ODS 里有 6 个（含 `qtx.constant`）。Ch 16 已经指出过这一点。复盘时它不影响正确性，但说明**spec 里的计数也应该被测试或脚本检查**，否则文档会慢慢漂移。

---

## 31.4 阶段二：类型是方言的宪法

`QTensorType` 的四个参数定义在 `qtx/include/qtx/IR/QtxTypes.td:45-50`：

```tablegen
let parameters = (ins
    ArrayRefParameter<"int64_t", "static shape">:$shape,
    "::mlir::Type":$storageType,
    "::mlir::FloatAttr":$scale,
    "::mlir::IntegerAttr":$zeroPoint
);
```

它带来的第一个后果是：**类型相等就是语义相等**。`qtx.add` 的 verifier 因此只需要一条条件——`lhsType != rhsType || lhsType != resultType` 就拒绝（`qtx/lib/IR/QtxOps.cpp:435-446`）。如果 qparams 放在 op attr 上，同样的检查要比较 shape、storage、scale、zero point 四组字段，而且每个 op 都要重复一遍。

第二个后果是：**所有非 qtx 的层都要学会擦除这四个参数**。conversion 的 TypeConverter 把 `!qtx.qtensor<SxE,...>` 变成 `tensor<SxE>`（`qtx/lib/Conversion/QtxToLinalg.cpp:51-58`），bufferization 只看到 tensor，LLVM 只看到 memref。类型身份越强，边界转换的责任越重——这是 Ch 15 的核心取舍，在 qtx 上体现得非常直接。

类型的自定义格式在 `QtxTypes.cpp:66-114`：parser 读 `shape, storage, scale : f32, zp : i32`，printer 反向输出；`useDefaultTypePrinterParser = 1`（`QtxDialect.td:35`）让 dialect 把 `!qtx.qtensor` 分派到这两个函数。verifier 依次拒绝七种情况：维度必须静态、storage 必须是整数、位宽必须是 8/16/32、scale 必须是 f32、scale 必须有限且为正、zero point 必须是 i32、zero point 必须落在 storage 范围内（`QtxTypes.cpp:116-157`）。真实输出：

```console
$ /tmp/qtx-build/bin/qtx-opt /tmp/mlir-de-w13/badtype.mlir
/tmp/mlir-de-w13/badtype.mlir:1:25: error: scale must be finite and strictly positive, got 0.000000e+00
func.func @bad(%a: !qtx.qtensor<2x2xsi8, 0.0 : f32, 0 : i32>) {}
                        ^
EXIT=1
```

signedness 在这里被第一次认真对待。`getStorageValueRange` 对 `ui8` 返回 `[0, 255]`，对 `si8` 返回 `[-128, 127]`；`getStoredValue` 对 unsigned 用 `getZExtValue`，对 signed 用 `getSExtValue`（`QtxTypes.cpp:37-54`）。这两个 helper 后来成为 conversion 里 signedness bug 的修复基础（31.11 第 5 条）。

`#qtx.round` 是一个 `I32EnumAttr` + `EnumAttr`（`QtxDialect.td:66-83`），默认 `nearest_even`。它被声明为 inherent attribute，而不是普通字符串；这决定了它在 assembly format 里怎么出现，也决定了 31.10 里那条“后来反悔”的 strict-properties 决策。

---

## 31.5 阶段三：六个 op，二十二条负控

六个 op 的 ODS 形状可以压成一张表：

| op | traits / interfaces | verifier | fold | 关键约束 |
|---|---|---|---|---|
| `qtx.constant` | `Pure`, `ConstantLike` | `QtxOps.cpp:290` | 返回 `value` | attr 的 shape/element/range 与结果类型一致 |
| `qtx.quantize` | `Pure` | `:326` | `:344` | 输入 f32、静态、shape 相同 |
| `qtx.dequantize` | `Pure`, `InferTypeOpInterface` | `:383` | `:414` | 结果 f32、shape 相同 |
| `qtx.add` | `Pure`, `InferTypeOpInterface` | `:435` | `:461` | 三个类型完全相同 |
| `qtx.requantize` | `Pure` | `:475` | `:487` | shape 相同；storage 可不同 |
| `qtx.matmul` | `Pure`, `InferTypeOpInterface` | `:561` | `:608-623` | 2D、对称量化、scale 乘积、storage 与 lhs 相同 |

`InferTypeOpInterface` 只给三个 op：`dequantize`（shape 来自 operand）、`add`（结果类型等于 lhs）、`matmul`（shape 与 scale 可推）。`quantize` 与 `requantize` 不实现，因为目标 qparams 不在 operand 里——这是 Ch 18 讲的“接口是契约，不是装饰”。

`qtx.matmul` 的 assembly format 是手写的（`QtxOps.td:218`，实现 `QtxOps.cpp:498-539`），原因是结果类型可选：parser 先解析两个 operand 的类型，再决定是读显式 `->` 还是调用 `inferReturnTypes`。真实往返输出（来自 `test/IR/parse-print.mlir:51-52` 的 CHECK）：

```mlir
%0 = qtx.matmul %arg0, %arg1 : !qtx.qtensor<4x8xsi8, 5.000000e-01 : f32, 0 : i32>, !qtx.qtensor<8x2xsi8, 2.500000e-01 : f32, 0 : i32> -> !qtx.qtensor<4x2xsi8, 1.250000e-01 : f32, 0 : i32>
```

22 条负控覆盖了类型层与 op 层。以 `qtx.matmul` 为例，维度、operand zero point、result zero point、scale、storage、rank 六条错误各有一条：

```console
$ /tmp/qtx-build/bin/qtx-opt /tmp/mlir-de-w13/neg-mm.mlir
/tmp/mlir-de-w13/neg-mm.mlir:3:8: error: 'qtx.matmul' op lhs inner dimension 8 does not match rhs outer dimension 7
EXIT=1
```

负控的价值不在于“多”，而在于**每条错误都锚定在 verifier 的一行代码上**。如果一条 `expected-error` 只能靠 ODS 的通用类型约束触发，它证明的是 ODS 正确，不是你的方言语义正确。

一个当时被推迟的问题：`useStrictPropertiesInAssemblyFormat = 0`（`QtxDialect.td:44`）。它让 `round` 可以和 discardable attr 一起出现在 `attr-dict` 里，正好匹配 spec 的 `{round = #qtx.round<...>}` 语法。但在 24.0.0git 里这个选项已被标记为 deprecated（`mlir/docs/ReleaseNotes.md:36-43`），v0.2 必须处理——见 31.10 与 Final Project 的卡点提示。

---

## 31.6 阶段四：只 fold 语义上站得住的规则

qtx 的五类 fold 都能用一句话说清“为什么它不改数值”：

| op | 规则 | 为什么 sound |
|---|---|---|
| `qtx.quantize` | 输入是 `arith.constant` 时算出 stored 常量 | rounding/saturation 与运行时语义同一套 helper |
| `qtx.dequantize` | 输入是 `qtx.constant` 时算回 f32 | `(stored - zp) * scale` 无歧义 |
| `qtx.add` | `add(x, zero) -> x` / `add(zero, x) -> x` | zero 是“所有 stored 等于 zero point”的常量 |
| `qtx.requantize` | 源/目标类型完全相同 -> 返回源 | 没有发生任何舍入 |
| `qtx.matmul` | `K == 0` -> 全 zero point 常量 | 空和的实数值为 0，即 zero point |

最值得注意的是**没有做**的那条：`dequantize(quantize(x)) -> x`。量化会丢信息，这条 fold 在一般输入上是错的。`test/Transforms/fold.mlir:70-77` 用 `CHECK: qtx.quantize` + `CHECK: qtx.dequantize` 明确锁住“不许折”。这是一条负向 fold 测试——比多写三条正向 fold 更能防止未来的“优化”。

真实 canonicalize 输出（`/tmp/mlir-de-w13/foldk.mlir`，K=0 的 matmul）：

```console
$ /tmp/qtx-build/bin/qtx-opt /tmp/mlir-de-w13/foldk.mlir -canonicalize
module {
  func.func @matmul_zero_k(%arg0: !qtx.qtensor<2x0xsi8, 5.000000e-01 : f32, 0 : i32>, %arg1: !qtx.qtensor<0x3xsi8, 2.500000e-01 : f32, 0 : i32>) -> !qtx.qtensor<2x3xsi8, 1.250000e-01 : f32, 0 : i32> {
    %0 = qtx.constant dense<0> : !qtx.qtensor<2x3xsi8, 1.250000e-01 : f32, 0 : i32>
    return %0 : !qtx.qtensor<2x3xsi8, 1.250000e-01 : f32, 0 : i32>
  }
}
```

这条输出能成立，靠的不只是 `MatmulOp::fold` 返回一个 `DenseElementsAttr`。fold 返回 Attribute 时，`OpBuilder::tryFold` 会调用 `Dialect::materializeConstant`（`mlir/lib/IR/Builders.cpp:482-560`；`mlir/include/mlir/IR/Dialect.h:83`）；qtx 在 `QtxDialect.cpp:42-52` 里把它物化成 `qtx.constant`。少了这一步，fold 会**静默放弃**——31.11 第 6 条就是这次静默失败。

---

## 31.7 阶段五：conversion 是类型身份的拆除现场

qtx→linalg 的结构可以画成三层：

```text
!qtx.qtensor<SxE, s, z>  --TypeConverter-->  tensor<SxE>（signless）
        │                                          │
        ├─ qtx.constant   -> arith.constant        │
        ├─ qtx.quantize   -> linalg.generic(f64 round/clamp)
        ├─ qtx.dequantize -> linalg.generic(sitofp/mulf)
        ├─ qtx.add        -> linalg.generic(addi)
        ├─ qtx.requantize -> linalg.generic(f64)
        └─ qtx.matmul     -> linalg.fill + linalg.matmul + linalg.generic(saturate)
```

TypeConverter 只有两条规则，顺序却是整个文件最关键的细节（`QtxToLinalg.cpp:44-62`）：

```cpp
addConversion([](Type type) -> Type { return type; });          // identity
addConversion([](QTensorType type) -> Type { /* -> tensor */ }); // qtensor
```

`TypeConverter` 的规则是**倒序匹配**：最后注册的先试（`mlir/include/mlir/Transforms/DialectConversion.h:170-171`；实现见 `mlir/lib/Transforms/Utils/DialectConversion.cpp:3599-3614`）。所以 identity 必须先注册，否则它会抢在 qtensor 规则前面，把所有类型都判成合法。31.11 第 2 条会给出这个顺序写反时的真实报错。

六个 pattern 里有五个用 `createElementwiseLinalg`（`qtx.matmul` 用了两次，共 6 个调用点）：它们都先 `getTypeConverter()->convertType(...)` 拿目标 tensor 类型，再由这个 helper 造 `linalg.generic`；`qtx.constant` 直接生成 `arith.constant`，不走这个 helper。这个 helper 里有一行不起眼但必须存在的代码：

```cpp
// qtx/lib/Conversion/QtxToLinalg.cpp:226-230
OpBuilder::InsertionGuard guard(builder);
Block *bodyBlock = builder.createBlock(&genericOp.getRegion(), ...);
```

`createBlock` 会把 builder 的插入点移进新 block（`mlir/include/mlir/IR/Builders.h:351-359`）。如果不恢复，下一次在这个 helper 之后创建 op，就会插进上一个 `linalg.generic` 的 body 里。单 op 的 `qtx.add` 看不出来；`qtx.matmul` 连续造三个 generic 时，`linalg.yield` 就不再是 block 的最后一条——31.11 第 4 条。

signedness 在 conversion 里被显式处理。lowered tensor 的元素类型是 signless `i8`（`QtxToLinalg.cpp:51-58`），但算术必须知道原来的 `si8`/`ui8`：

- `createExtendToI32` 对 unsigned 用 `arith.extui`，否则 `arith.extsi`（`:186-195`）；
- `createSaturatingI32ToStorage` 对 unsigned 用 `maxui/minui`，否则 `maxsi/minsi`（`:162-183`）。

真实输出（`/tmp/mlir-de-w13/mmu.mlir`，`ui8` matmul）：

```console
$ /tmp/qtx-build/bin/qtx-opt /tmp/mlir-de-w13/mmu.mlir --convert-qtx-to-linalg | grep -E 'extui|maxui|minui'
      %9 = arith.extui %in : i8 to i32
      %9 = arith.extui %in : i8 to i32
      %9 = arith.maxui %in, %c0_i32_0 : i32
      %10 = arith.minui %9, %c255_i32 : i32
```

函数边界由 `populateFunctionOpInterfaceTypeConversionPattern` 与 `populateReturnOpTypeConversionPattern` 一起处理（`QtxToLinalg.cpp:538-540`），同时 `func::FuncOp`/`func::ReturnOp` 用动态合法性检查（`:527-533`）。真实转换结果（`/tmp/mlir-de-w13/sig.mlir`）：

```mlir
#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @ret(%arg0: tensor<2x2xi8>, %arg1: tensor<2x2xi8>) -> tensor<2x2xi8> {
    %0 = tensor.empty() : tensor<2x2xi8>
    %1 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg0, %arg1 : tensor<2x2xi8>, tensor<2x2xi8>) outs(%0 : tensor<2x2xi8>) {
    ^bb0(%in: i8, %in_0: i8, %out: i8):
      %2 = arith.addi %in, %in_0 : i8
      linalg.yield %2 : i8
    } -> tensor<2x2xi8>
    return %1 : tensor<2x2xi8>
  }
}
```

注意返回值从 `!qtx.qtensor<...>` 变成了 `tensor<2x2xi8>`。如果只转换函数签名、不转换 `func.return` 的 operand，driver 会在 return 处报“非法 op”；31.11 第 3 条。

---

## 31.8 阶段六：e2e 是唯一能证明“真的能跑”的证据

固定 pipeline 如下（与 `/tmp/qtx-e2e-pipeline.md` 一致，本章重跑过）：

```console
$ QTX=/tmp/qtx-build/bin/qtx-opt
$ BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
$ $QTX /tmp/qtx-e2e2.mlir \
    --convert-qtx-to-linalg \
    --one-shot-bufferize='bufferize-function-boundaries' \
    --convert-linalg-to-loops \
    --convert-scf-to-cf \
    --convert-cf-to-llvm \
    --finalize-memref-to-llvm \
    --convert-arith-to-llvm \
    --convert-index-to-llvm \
    --convert-func-to-llvm \
    --reconcile-unrealized-casts > /tmp/mlir-de-w13/e2e-llvm.mlir
$ echo $?
0
$ grep -c 'qtx\.' /tmp/mlir-de-w13/e2e-llvm.mlir
0
$ grep -c 'unrealized' /tmp/mlir-de-w13/e2e-llvm.mlir
0
$ $BIN/mlir-translate --mlir-to-llvmir /tmp/mlir-de-w13/e2e-llvm.mlir > /tmp/mlir-de-w13/e2e.ll
$ echo $?
0
$ $BIN/clang /tmp/mlir-de-w13/e2e.ll -o /tmp/mlir-de-w13/e2e
warning: overriding the module target triple with x86_64-unknown-linux-gnu [-Woverride-module]
1 warning generated.
$ echo $?
0
$ /tmp/mlir-de-w13/e2e; echo $?
1
```

最后的 `1` 不是失败，是程序 `main` 的返回值：输入 `1.5` 在 scale `0.5` 下量化成 `3`，反量化回 `1.5`，`arith.fptosi` 得到 `1`。e2e 的判据是“退出码符合预期 + IR 里没有残留方言”，不是“退出码必须是 0”。

这条 pipeline 有两个真实坑，都是实测：

1. **缺 `--convert-cf-to-llvm`**：pipeline 本身仍返回 0，但 `mlir-translate` 报
   `error: Dialect 'cf' not found for custom op 'cf.br'`。因为 `cf.br` 是自定义格式 op，LLVM translation 不认识。
2. **`--one-shot-bufferize` 必须带 `bufferize-function-boundaries`**：否则函数边界上的 tensor 不会被转换成 memref，后面的 `convert-func-to-llvm` 会留下类型不匹配。这个选项名在本树是 `bufferize-function-boundaries`（`=true` 的旧写法也接受，但文本测试统一用短形式）。

Ch 25 写作时把 L5 列为“当前构建跑不了”的缺口；本章用这条固定 pipeline 把它补上了。但注意：它现在仍是**手工脚本**，没有进 lit。Final Project 的第 5 步要求把它变成可回归的测试。

---

## 31.9 阶段七：五层测试矩阵，qtx 在前四层

Ch 25 的矩阵在 qtx 上的实际覆盖：

| 层 | 文件 | 抓什么 | 现状 |
|---|---|---|---|
| L1 parse/print | `test/IR/parse-print.mlir` | 自定义格式往返、前缀、可选结果类型 | 有 |
| L2 verifier 负控 | `test/IR/verify-errors.mlir` | 22 条类型/op 诊断 | 有 |
| L3 fold | `test/Transforms/fold.mlir` | 5 类规则、6 条正控 + 1 条 anti-fold | 有 |
| L4 conversion | `test/Conversion/convert-to-linalg.mlir` | 6 个 pattern、signless、signedness | 有 |
| registration | `test/show-dialects.mlir` | `qtx` dialect 与 `-convert-qtx-to-linalg` 已注册 | 有 |
| L5 e2e | 无 | bufferize + LLVM + 运行 | **缺**（31.8 是手工脚本） |
| bytecode | 无 | 编码/解码/版本 | **缺**（Final Project 必做） |

L1 的 5 条 RUN 行值得单独看（`parse-print.mlir:1-5`）：

```mlir
// RUN: qtx-opt %s | FileCheck %s
// RUN: qtx-opt %s | qtx-opt | FileCheck %s
// RUN: qtx-opt %s > %t.first
// RUN: qtx-opt %t.first > %t.second
// RUN: diff %t.first %t.second
```

第二条抓“打印结果还能再解析”，第五条抓“第二次打印与第一次逐字节相同”。这两条合起来才叫 roundtrip；只跑第一条只能证明 printer 不崩。

实测 5/5：

```console
$ ninja -C /tmp/qtx-build check-qtx
ninja: Entering directory `/tmp/qtx-build'
[0/1] Running the qtx regression tests
-- Testing: 5 tests, 5 workers --
Testing:  0.. 10.. 20.. 30.. 40.. 50.. 60.. 70.. 80.. 90.. 

Testing Time: 0.61s

Total Discovered Tests: 5
  Passed: 5 (100.00%)
```

---

## 31.10 决策日志（也是本课的对比与取舍表）

| # | 决策 | 替代方案 | 代价 | 后来是否反悔 |
|---|---|---|---|---|
| 1 | `qtensor` 做成自定义 Type | `RankedTensorType` + `#qtx.qparams` encoding | 要自己写 parse/print/verify/TypeConverter/bytecode | 否；类型身份带来了 `add` 的三行 verifier |
| 2 | qparams（scale/zp）放进类型 | 每个 op 带 attr / 外部表 | 类型串长、无法动态 qparams | 否；但 v0.2 若做 per-channel 要重新设计参数 |
| 3 | `qtx.constant` 用 `DenseElementsAttr` | 自建数组 attr / f32 常量 | parser 要把字面量重定型到 storage | 否；让 fold 的物化路径最短 |
| 4 | 只做 6 个专用 op | 一个 variadic `qtx.elementwise` + region | op 数与 pattern 数变多 | 否；verifier 与 fold 更精确 |
| 5 | 只 fold 语义 sound 的规则 | 加 `dequantize(quantize(x))->x` 等激进规则 | 少一些优化机会 | 否；用一条 anti-fold 测试锁住 |
| 6 | 降到 linalg，而不是直接 LLVM | `qtx -> arith/llvm` 直降 | 依赖 bufferization/loop lowering，pipeline 更长 | 否；e2e 证明复用成熟 pass 更稳 |
| 7 | 转换后元素类型用 signless | 保留 `si8`/`ui8` 作为 tensor 元素类型 | 必须在 pattern 里显式带 signedness | 否；但代价就是 31.11 第 5 条 |
| 8 | `qtx.matmul` 结果类型可选 | 像 `requantize` 一样强制显式 | 手写 parser/printer，代码更多 | 否；但 parser 复杂度是真实成本 |
| 9 | v0.1 不实现 `BufferizableOpInterface` | 6 个 op 的 external model | 先降 linalg 再 bufferize，多一层 | **局部反悔**：Final 选做 A 故意重开这个决策 |
| 10 | `useStrictPropertiesInAssemblyFormat = 0` | strict properties + `prop-dict` | 语法与旧行为绑定 | **是**：24.0.0git 已 deprecated（`ReleaseNotes.md:36-43`），v0.2 必须迁移或说明 |
| 11 | `qtx-opt` 自己注册全部 dialect/pass | 复用 `mlir-opt` + 插件 | 多一个二进制、构建更慢 | 否；lit 与 e2e 因此自包含 |

第 9 与第 10 行是这张表里最有价值的两行：它们说明“决策日志”不是给已做的选择找理由，而是记录**哪些选择有保质期**。

---

## 31.11 真实 bug 复盘：六个接缝，六种失败

下面六条都指向 qtx 的真实文件与测试。症状列里的失败输出，来自 `/tmp/mlir-de-w13/qtx-broken`：把仓库里的 qtx 复制过去，逐个撤掉对应修复点，重新 `ninja qtx-opt`（每次约 7–8 秒），再跑同一条命令。

| # | bug | 症状 | 根因 | 修复 | 测试 |
|---|---|---|---|---|---|
| 1 | roundtrip 前缀丢失 | 打印出 `: <2x2xsi8, ...>`，再解析报 `expected non-function type` | 用了 `printStrippedAttrOrType`，它绕过 `!qtx.` 前缀 | `printQtxTensorType` 改回 `printer.printType(type)`（`QtxOps.cpp:193-195`） | `parse-print.mlir:1-5` 的 5 条 RUN（含 `diff`） |
| 2 | TypeConverter identity 抢先 | `failed to legalize operation 'qtx.add' that was explicitly marked illegal` | identity 规则注册在 qtensor 之后；TypeConverter 倒序匹配 | identity 先注册（`QtxToLinalg.cpp:50-58`） | `convert-to-linalg.mlir:1-2` 的 `--implicit-check-not=qtx.` + 重解析 |
| 3 | `func.return` 未转换 | `failed to legalize operation 'func.return' ...` | 只转换了函数签名，没给 return 加 pattern | `populateReturnOpTypeConversionPattern`（`:540`）+ 动态合法性（`:531-533`） | `convert-to-linalg.mlir:27-42` 返回 qtensor 的函数 |
| 4 | `linalg.generic` 插入点 | `'linalg.yield' op must be the last operation in the parent block` | `createBlock` 移动插入点后未恢复；matmul 连续造 generic 时 yield 被插到别处 | `OpBuilder::InsertionGuard`（`:228`） | `convert-to-linalg.mlir:45-60` 的 matmul 链 |
| 5 | signedness 丢失 | `ui8` 被 `extsi`/`maxsi` 处理：stored=200 被解释成 -56，再被 `maxsi(...,0)` 夹成 0 | lowered tensor 是 signless，pattern 一律用 signed 变体 | `createExtendToI32`/`createSaturatingI32ToStorage` 按 `isUnsigned()` 分支（`:162-195`） | `convert-to-linalg.mlir:63-71` 的 `extui/maxui/minui` |
| 6 | `ConstantLike` fold 不物化 | canonicalize 后 `qtx.matmul` 还在，退出码 0（静默不折） | fold 返回 Attribute，但 dialect 没实现 `materializeConstant` | `hasFolder` + `ConstantLike` + `QtxDialect::materializeConstant`（`QtxDialect.cpp:42-52`） | `fold.mlir:59-68` 的 `CHECK: qtx.constant` |

真实失败输出（逐条对应上表）：

下文用 `qtx-broken-opt` 指 `/tmp/mlir-de-w13/qtx-broken-build/bin/qtx-opt`。为了只保留首行，部分错误行用 `...` 截断。

```console
# 1. 前缀被剥掉后的重解析（第一次打印成功，第二次解析失败）
$ qtx-broken-opt stripped.mlir | qtx-broken-opt
<stdin>:3:83: error: expected non-function type
    %0 = qtx.quantize %arg0 {round = #qtx.round<toward_zero>} : tensor<2x4xf32> -> <2x4xsi8, 5.000000e-01 : f32, 0 : i32>

# 2. identity 规则抢在 qtensor 前面
$ qtx-broken-opt sig.mlir --convert-qtx-to-linalg
sig.mlir:4:8: error: failed to legalize operation 'qtx.add' that was explicitly marked illegal: ...

# 3. 去掉 return pattern
$ qtx-broken-opt sig.mlir --convert-qtx-to-linalg
sig.mlir:5:3: error: failed to legalize operation 'func.return' that was explicitly marked illegal: ...

# 4. 去掉 InsertionGuard，转 matmul
$ qtx-broken-opt /tmp/qtx-mm.mlir --convert-qtx-to-linalg
/tmp/qtx-mm.mlir:2:8: error: 'linalg.yield' op must be the last operation in the parent block

# 5. 强制 signed 变体，转 ui8 matmul（退出码 0，但 IR 错）
$ qtx-broken-opt mmu.mlir --convert-qtx-to-linalg | grep -E 'extsi|maxsi|minsi'
      %9 = arith.extsi %in : i8 to i32
      %9 = arith.maxsi %in, %c0_i32_0 : i32
      %10 = arith.minsi %9, %c255_i32 : i32

# 6. materializeConstant 返回 nullptr，canonicalize 静默放弃
$ qtx-broken-opt foldk.mlir -canonicalize
    %0 = qtx.matmul %arg0, %arg1 : !qtx.qtensor<2x0xsi8, 5.000000e-01 : f32, 0 : i32>, !qtx.qtensor<0x3xsi8, 2.500000e-01 : f32, 0 : i32> -> !qtx.qtensor<2x3xsi8, 1.250000e-01 : f32, 0 : i32>
```

第 5 条特别值得记住：它**不报错**。`maxsi(-56, 0)` 得到 0，`minsi(0, 255)` 还是 0，最终一个本该是 200 的 `ui8` 值被静默写成 0。signedness bug 的危险性不在于崩溃，而在于你会得到一份“看起来合法”的错误 IR。

第 1 条还有一个二阶教训：最初把 `printQtxTensorType` 改成 `printer.printStrippedAttrOrType(type)`，输出仍然带前缀。因为参数类型是擦除后的 `Type`，模板走到了“没有 `print` 成员”的 fallback，直接 `operator<<`。只有 `cast<QTensorType>(type)` 才会真正走 stripped 路径。**“我改了但还是没复现”本身就是一条证据**：模板分派与你想的不是一回事。

---

## 31.12 底层机制：四个接缝的源码位置

这一节把六个 bug 收敛成四个机制。记住机制，比记住修复 diff 更有用。

### 31.12.1 printer 的前缀是 dialect 加的

`AsmPrinter::Impl::printDialectType` 先让 dialect 打印 type body，再用 `printDialectSymbol` 补 `!` + namespace（`mlir/lib/IR/AsmPrinter.cpp:3039-3055`）。`printStrippedAttrOrType` 的语义是“直接调用 attr/type 的 `print` 方法，跳过 `#dialect.mnemonic` 前缀”（`mlir/include/mlir/IR/OpImplementation.h:179-217`）。所以它只适合“parser 已经知道类型、不需要前缀”的位置；一旦输出要被独立重解析，就必须用 `printType`。

### 31.12.2 TypeConverter 是倒序匹配的

头文件注释写得很直白：“the mostly recently added conversions will be invoked first”（`DialectConversion.h:170-171`）。实现里 `llvm::reverse(conversions)` 逐个尝试，第一个返回非 `nullopt` 的规则生效（`DialectConversion.cpp:3599-3621`）。推论：

- catch-all 的 identity 必须**最先**注册；
- 越具体的规则越晚注册；
- `isLegal(type)` 的实现是 `convertType(type) == type`（`mlir/lib/Transforms/Utils/DialectConversion.cpp:3690-3692`），所以 identity 一旦抢先，所有类型都会被判合法。

### 31.12.3 `createBlock` 会改插入点

`InsertionGuard` 在构造时 `saveInsertionPoint()`，析构时 `restoreInsertionPoint()`（`mlir/include/mlir/IR/Builders.h:351-359`）。任何“创建 region/block 再往里面塞 op”的 helper 都应该加 guard。qtx 的 `createElementwiseLinalg` 加了（`QtxToLinalg.cpp:228`）；没有它，matmul 的第二个 generic 就会把第一个 generic 的 `linalg.yield` 挤到非末尾。

### 31.12.4 fold 的 Attribute 结果要经过 dialect 物化

`OpBuilder::tryFold` 拿到 `OpFoldResult` 后：`Value` 直接复用；`Attribute` 则调用 `dialect->materializeConstant(...)`（`mlir/lib/IR/Builders.cpp:544-553`）。返回 `nullptr` 时，`tryFold` 走 `cleanupFailure()`，**不报错，只是不折**。`Dialect::materializeConstant` 的默认实现就是 `return nullptr`（`mlir/include/mlir/IR/Dialect.h:83-87`）。所以 `ConstantLike`/`hasFolder` 只解决了“能算出 Attribute”，没解决“Attribute 能变回 op”；后者必须显式实现。

---

## 31.13 如果重来一次：五条建议

1. **先写 5 层测试骨架，再写第二个 op。** qtx 的第一个版本只有 L1/L2；L5 拖到收尾才补，导致 conversion 的 `cf`/bufferize 接缝很晚才暴露。测试矩阵不是“写完再补”，而是“决定下一层能不能开始”的门禁。
2. **把 TypeConverter 的注册顺序写成注释 + 测试。** 倒序匹配是 MLIR 里最容易“看起来对、跑起来错”的规则之一。qtx 在 `QtxToLinalg.cpp:47-49` 有注释，但没有一条测试专门锁“identity 在后会失败”；这条测试比注释更耐用。
3. **所有 builder helper 默认加 `InsertionGuard`。** 不要等到“连续造两个 region op”时才想起它。guard 的成本是一行，bug 的成本是一个只在大 matmul 上出现的 verifier 错误。
4. **signedness 从类型设计第一天就当成一等公民。** 如果 storage 的 signedness 只存在于 `QTensorType`，而 lowered tensor 是 signless，那么每个 arithmetic pattern 都必须显式选择 `extsi/extui`、`maxsi/maxui`。把这条写进 pattern 模板，而不是靠 reviewer 发现。
5. **先实现 `materializeConstant`，再写第一条 fold。** fold 的返回值类型决定了它能不能落地；先有物化路径，后写规则，可以避免“fold 写了但不生效”的静默调试。

---

## 31.14 从 qtx 推广到任意新方言的 checklist

把 qtx 的经验抽象成一张可执行清单。每一项都给出“完成判据”，而不是“做过”。

- [ ] **spec 有非目标**：至少 3 条“不做什么”，每条对应一个 verifier 或一个缺失接口。
- [ ] **类型身份可判定**：两个类型什么时候相等、哪些参数进入 hash，能用一句话说清。
- [ ] **parse/print 往返**：`opt %s | opt | diff` 通过，且打印结果带完整前缀。
- [ ] **verifier 有负控**：每个语义约束至少一条 `expected-error`，锚定到 verifier 的具体分支。
- [ ] **fold 有 anti-fold**：至少一条“看起来能折但不许折”的测试。
- [ ] **fold 能物化**：`ConstantLike` + `hasFolder` + `materializeConstant` 三件套齐全。
- [ ] **conversion 有 legality 表**：哪些 op 非法、哪些动态合法、函数边界怎么处理，都能在 `ConversionTarget` 里找到。
- [ ] **TypeConverter 顺序正确**：identity 最先注册；有一条测试能在顺序写反时失败。
- [ ] **signedness/位宽显式**：lowered 类型丢失的信息，在 pattern 里有对应 helper 补回。
- [ ] **e2e 可执行**：固定 pipeline 能从源 IR 跑到可执行文件，退出码有解释。
- [ ] **五层测试齐全**：L1–L5 + bytecode；每层至少一个文件。
- [ ] **文档可再生成**：`mlir-tblgen -gen-op-doc`/`-gen-typedef-doc` 能产出，且 CI 能检查漂移。
- [ ] **release note 有判据**：写或不写都能说出理由；语法/兼容性变化必须写。
- [ ] **PR 描述能独立成立**：动机、设计、测试、兼容性、替代方案五段齐全。

---

## 31.15 本章重点整理

- qtx 的 2491 行里，算法很少，大部分是类型身份、合法性、边界转换与测试证据；方言工程的产出是**不变量**。
- 时间线的七个阶段各自留下一个接缝：spec 留下类型身份，类型留下 conversion 擦除，fold 留下物化，conversion 留下函数边界与 signedness。
- 决策日志要记录“有保质期的选择”：`BufferizableOpInterface` 的非目标在 Final 被局部重开，`useStrictPropertiesInAssemblyFormat = 0` 已被 24.0.0git 标为 deprecated。
- 六个真实 bug 全部在接缝上：printer 前缀、TypeConverter 倒序、`func.return`、`InsertionGuard`、signedness、`materializeConstant`。
- 最危险的 bug 是静默的：signedness 错会产出合法但错误的 IR；fold 不物化会静默不折。
- e2e 的判据是“残留方言为 0 + 退出码符合预期”，不是“退出码为 0”；qtx 的示例程序正常返回 1。
- 五层矩阵里，qtx 在 v0.1 只覆盖了前四层；L5 与 bytecode 是 Final 的必做项。
- 重来一次的五条建议都指向同一件事：**把证据前移**。

---

## 31.16 自我检核

- [ ] 我能说出 qtx 的四个类型参数，并解释为什么 scale/zp 必须进入类型身份。
- [ ] 我能不看源码写出 `qtx.add` 的 verifier 条件，并说明它为什么只有三行。
- [ ] 我能解释为什么 `dequantize(quantize(x)) -> x` 是错的，以及哪条测试锁住了它。
- [ ] 我能说出 TypeConverter 的匹配顺序，并解释 identity 为什么必须先注册。
- [ ] 我能解释 `InsertionGuard` 在 `createElementwiseLinalg` 里防的是什么，以及哪个 op 会先暴露它。
- [ ] 我能区分“fold 返回 Attribute”和“Attribute 被物化成 op”这两步。
- [ ] 我能说出 qtx e2e 里 `--convert-cf-to-llvm` 缺失时的真实报错。
- [ ] 我能把 qtx 的 checklist 套到一个我自己设计的方言上，并指出至少两个会返工的点。

---

## 31.17 延伸阅读

- **`qtx-spec.md`（本课）**：读第 1、4、5 节；看“非目标”如何变成 verifier 与版本路线。对应 31.3。
- **`qtx/lib/Conversion/QtxToLinalg.cpp:44-63`（本课）**：TypeConverter 的约 20 行；对照 `DialectConversion.h:170-171` 读倒序规则。对应 31.7/31.12。
- **`mlir/lib/IR/Builders.cpp:482-560`（本树）**：`tryFold` 的完整路径；重点看 `materializeConstant` 返回空时的 `cleanupFailure()`。对应 31.6/31.12。
- **`mlir/docs/DefiningDialects/Operations.md:765-793`（本树）**：`attr-dict`、`prop-dict` 与 strict properties 的规则；配合 `mlir/docs/ReleaseNotes.md:36-43` 读。对应 31.10 第 10 行。
- **[MLIR Defining Dialects](https://mlir.llvm.org/docs/DefiningDialects/)**：官方总览；先读 Types/Attributes 与 Assembly Format 两节，再回来看 qtx 的 `QtxTypes.td`。
- **[MLIR Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/)**：legality 与 TypeConverter 的官方说明；对照 Ch 20–21 的实验读。
- **[MLIR Bytecode Format](https://mlir.llvm.org/docs/BytecodeFormat/)**：版本与编码；Final Project 的 bytecode 测试会直接用到。

---

→ 下一章：[Final Project — 交付一个 upstream-ready 的 qtx 方言](./final-project-qtx.md)
