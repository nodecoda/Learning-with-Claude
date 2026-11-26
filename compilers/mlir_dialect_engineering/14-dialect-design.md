# Ch 14 — 方言设计方法论

> **目标**：把「我要加一个方言」从「列一堆 op 名」变成一套可复用的判断流程。读完你要能在写下第一个 `def` 之前回答四个问题：这个方言站在哪一层抽象、IR 形状是 tree / graph / structured 哪一类、值由谁产生由谁消费、哪些信息进类型哪些留在 operand；并且能为每个决定说出「替代方案是什么、代价多少、什么条件下该反悔」。
>
> **环境**：源码树 `/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，`QTX=/tmp/qtx-build/bin/qtx-opt`，LLVM/MLIR `24.0.0git`，assertions ON。本章实验产物在 `/tmp/mlir-de-w5/`。参考实现 `compilers/mlir_dialect_engineering/qtx/` 已可 out-of-tree 构建；本章的 qtx 实验都跑在 `/tmp/qtx-build/bin/qtx-opt`（2026-11-26 构建，对应仓库 `qtx/` 当前源码）。参考实现仍在演进，若行号漂移以当前树为准。
>
> **前置**：Ch 3（四个方言的解剖）、Ch 9（ODS 语言）、Ch 12（traits 与 interfaces）。本章不再解释 `Op<...>`、`Pure`、接口是什么，只讨论它们该不该出现在你的设计里。

## 为什么需要这个

第一个问题不是「怎么写 op」，而是「为什么需要新方言」。如果 `quant` 的类型加上 `arith`/`linalg` 的算子已经能表达你的语义，新增方言只会增加部署与维护成本；只有当现有方言在抽象层次、类型边界或 ownership 上明确表达不了时，新方言才是正确工具。下面这些事故，都是「该先回答为什么、却直接写 op」的后果。

初学者设计方言的典型路径是：写出 `qtx.add`、`qtx.mul`、`qtx.conv`，能 parse，能 round-trip，就认为方言完成了。三周后接入真实 pipeline，问题从接缝里冒出来：

- 前端说「我的 scale 是运行时才知道的」，而你把 scale 写进了类型，于是每个 batch 都要构造新类型，类型数爆炸；
- 下游说「我要 buffer 语义」，而你的 op 全是 tensor 语义且标了 `Pure`，bufferize 之后这些 op 需要重写；
- 分析说「这两个 op 能不能 CSE」，而你的 op 既没声明 effect，也没实现接口，CSE 只能一律不动；
- 上游评审说「这个 op 的语义在文档里有两处互相矛盾」，因为 rounding 语义一半在类型、一半在 op attr、还有一半在 lowering 的注释里。

这些都不是 ODS 语法问题，而是**设计决策没有显式化**。方言设计的产出不应该只是 `.td`，而应该是一张「决策 → 替代方案 → 代价 → 反悔条件」的表。表格写不出来，说明你还没设计，只是在抄 API。

本章用四个真实方言（`quant` / `linalg` / `tosa` / `llvm`）当标尺，因为它们各自在同一个决策上选了不同答案，比较它们比读文档有效。

## 先建立直觉

把方言想成「往 MLIR 这张多级 IR 地图上钉一个坐标」。坐标不是一维的，至少三个轴：

```text
           抽象层次（高）
                ▲
                │   tosa    （整图算子，形状+量化语义内建）
                │   linalg  （structured op，索引映射是主体）
                │   quant   （只做类型转换的三个 cast op）
                │   arith   （标量算术，全 Pure）
                │   llvm    （1:1 目标 IR）
                ▼
           抽象层次（低）

      IR 形状：tree（region 嵌套） / graph（CFG） / structured（op 携带索引映射）
      ownership：谁产生这个值 / 谁允许消费 / 在哪里被类型擦除
```

三个轴之外还有一条**边界**：类型系统边界。同样的信息（比如 scale/zero-point）可以放在类型里（`!quant.uniform<i8:f32, 0.5>`），也可以放在 operand 里（`tosa.rescale` 的 `%input_zp`），还可以放在 op attr 里。放哪里，决定了 verifier 能拒绝什么、CSE 能合并什么、conversion 要 materialize 什么。

一个方言只要在这四件事上说清楚，op 清单几乎是自动推导出来的。反过来说，op 清单再长，这四件事含糊，方言就是不可维护的。

## 底层机制

### 抽象层次：先量一遍，再定位

第一个实验是数清楚「本树里每个方言注册了多少 op」。不要用 `grep -c 'def .*Op'` 数 `.td`：`linalg` 的多数命名 op 由 YAML 生成，`tosa` 的 op 分散在多个基类里。可靠口径是 TableGen 生成的 `GET_OP_LIST`，它是 `addOperations<...>` 真正注册的清单：

```bash
B=/home/ubuntu/llvm/builds/pr-ctpop/tools/mlir/include/mlir/Dialect
for f in Arith/IR/ArithOps SCF/IR/SCFOps Linalg/IR/LinalgOps \
         Linalg/IR/LinalgStructuredOps Linalg/IR/LinalgRelayoutOps \
         Tosa/IR/TosaOps LLVMIR/LLVMOps Quant/IR/QuantOps; do
  printf '%-38s ' $f
  awk '/#ifdef GET_OP_LIST/,/#endif/' $B/$f.cpp.inc \
    | grep -cE '^(::)?mlir::[A-Za-z0-9_]+::[A-Za-z0-9_]+Op,?$'
done
```

实测：

```text
Arith/IR/ArithOps                      56
SCF/IR/SCFOps                          12
Linalg/IR/LinalgOps                    6
Linalg/IR/LinalgStructuredOps          70
Linalg/IR/LinalgRelayoutOps            2
Tosa/IR/TosaOps                        103
LLVMIR/LLVMOps                         83
Quant/IR/QuantOps                      3
```

四个数字组合起来说明四件事：

- `quant` 只有 **3** 个 op（`dcast`、`qcast`、`scast`），却有 6 个具体类型。它的设计重心不在算子，而在「类型 + 转换」。这就是「窄方言」：把量化语义锁在类型里，算子留给 `arith`/`linalg`。`QuantTypes.h` 里 6 个具体类型分别在 `QuantTypes.h:202`（`AnyQuantizedType`）、`:263`（`UniformQuantizedType`）、`:323`（`UniformQuantizedPerAxisType`）、`:408`（`UniformQuantizedSubChannelType`）、`:523`（`CalibratedQuantizedType`）、`:606`（`QuantileType`）。
- `linalg` 78 个 op 里 **70** 个共享 `LinalgStructuredBase_Op`（`mlir/include/mlir/Dialect/Linalg/IR/LinalgStructuredOps.td:28`），真正的主体是索引映射 + 接口，不是 op 名。
- `tosa` 103 个 op、49 个显式 `hasVerifier`，语义（shape、量化、profile）全部内建在 op 上。它不需要用户懂 linalg，代价是每个 op 都要自己描述边界检查。
- `llvm` 83 个 op、自带类型（`!llvm.ptr` 等），接口极少（`LLVMOps.td` 全文只有 3 处 `MemoryEffectsOpInterface`），且只为「让通用 pass 安全路过」——它的抽象层次是终点，不是被别人复用的中间层。

抽象层次不是越高越好。`quant` 站在「只描述数据类型」这一层，因此可以横跨 `tosa`、`linalg`、`arith` 使用；`qtx` 选择站在 `quant` 与 `linalg` 之间（有 `matmul` 这种结构化算子），因此必须自己承担一部分 shape 推导和 lowering。站位越高，越要自己实现语义；站位越低，越难承载领域信息。

### IR 形状：tree / graph / structured 决定谁来做变换

三种形状对应三种「谁拥有迭代结构」：

| 形状 | 迭代结构在哪 | 典型方言 | 变换靠什么 |
|---|---|---|---|
| tree | region 嵌套 | `scf`（12 个 op 里 9 个带 region） | `RegionBranchOpInterface`、`LoopLikeOpInterface` |
| graph | CFG（block/branch） | `llvm`、`cf` | `BranchOpInterface`、支配关系 |
| structured | op 携带索引映射与迭代类型 | `linalg`（70 个 structured op） | `LinalgOp`/`TilingInterface`/`DestinationStyleOpInterface` |

`linalg` 的形状最容易被误解。命名 op 看起来是「一个算子」，本质是 `linalg.generic` 的语法糖 + 已知的 indexing map。实测可见：

```bash
cat > /tmp/mlir-de-w5/effects/gen.mlir <<'IR'
func.func @g(%a: tensor<4x8xf32>, %b: tensor<8x4xf32>, %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %0 = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}
IR
$BIN/mlir-opt /tmp/mlir-de-w5/effects/gen.mlir -linalg-generalize-named-ops
```

实测：

```text
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  func.func @g(%arg0: tensor<4x8xf32>, %arg1: tensor<8x4xf32>, %arg2: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %0 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"]} ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<8x4xf32>) outs(%arg2 : tensor<4x4xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %1 = arith.mulf %in, %in_0 : f32
      %2 = arith.addf %out, %1 : f32
      linalg.yield %2 : f32
    } -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
```

这个输出说明三件事，设计新方言时必须逐条回答：

1. 迭代结构是**数据**（`indexing_maps` + `iterator_types`），不是控制流。所以 tiling/fusion 可以在不改 op 语义的情况下重写它。
2. 归约维度是显式标注的（`"reduction"`），所以并行化不需要猜。
3. `outs` 是 destination：结果的存储位置由调用者提供，op 只负责写。这一条直接决定 bufferization 和 `DestinationStyleOpInterface`。

region 的终止符也是形状的一部分：`linalg.yield` 的声明是 `[Pure, ReturnLike, Terminator]`（`mlir/include/mlir/Dialect/Linalg/IR/LinalgOps.td:30`），它既不产生内存效果、也不允许被搬到 region 外——`Terminator` 让 CSE/LICM 直接跳过它。设计带 region 的方言时，终止符的 traits 必须和 region 的语义一起定，否则优化器会把 yield 当普通 op 处理。

`qtx` 的形状选择是「structured 的退化版」：`qtx.matmul` 固定 2D×2D→2D，没有通用 indexing map。好处是 verifier 和 fold 可以写死；代价是 tiling/fusion 需要先 lower 到 `linalg.matmul` 才有通用能力（Ch 22）。这是一个自觉的取舍，不是遗漏——但如果你的方言需要被 tiling，必须在设计阶段就承认「我要么实现 `TilingInterface`，要么保证快速 lower 到会实现的方言」。

### ownership：谁产生、谁消费、在哪里擦除

MLIR 里 ownership 不是内存管理概念，而是**类型权限**：哪些 op 有权制造这个类型的值，哪些 op 有权消费它，以及它在哪里被翻译成别的类型。

`quant` 的答案极其清晰，三个 op 正好构成三段 ownership：

- `quant.qcast`（`mlir/include/mlir/Dialect/Quant/IR/QuantOps.td:105`）：浮点 → 量化类型。语义是 `clamp(round(x/scale)+zp)`，rounding **未定义**，文档原话是「it is the responsibility of a transform pipeline to determine which rounding method to apply」。
- `quant.dcast`（同文件 `:31`）：量化类型 → 浮点。
- `quant.scast`（同文件 `:181`）：量化类型 ↔ 存储整数，纯位重解释。

实测一个 `qcast` 的 custom 形式：

```bash
$BIN/mlir-opt /tmp/mlir-de-w5/q/qcast.mlir
```

```text
module {
  func.func @f(%arg0: tensor<2x4xf32>) -> tensor<2x4x!quant.uniform<i8:f32, 5.000000e-01>> {
    %0 = quant.qcast %arg0 : tensor<2x4xf32> to tensor<2x4x!quant.uniform<i8:f32, 5.000000e-01>>
    return %0 : tensor<2x4x!quant.uniform<i8:f32, 5.000000e-01>>
  }
}
```

关键点：**op 上没有 scale**。scale 在结果类型里。于是「谁能制造这个值」= 任何提供匹配类型的 op；「语义」= 类型自带。反过来，`tosa.rescale` 把 zero-point 作为 **operand** 传入（`tosa.const` 产生），见下面这段从 `mlir/test/Dialect/Tosa/ops.mlir:1326` 实际跑出的 IR：

```text
%4 = tosa.rescale %arg0, %0, %1, %2, %3 scale32(true) rounding_mode<SINGLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<13x21x3x!quant.uniform<u8:f32, 0.015655439347028732:127>>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<13x21x3x!quant.uniform<i8:f32, 0.015655439347028732:-1>>
```

同一个概念，两种 ownership：

| 信息 | 放类型（`quant`） | 放 operand（`tosa`） |
|---|---|---|
| scale/zp 何时可知 | 编译期 | 运行期可传 |
| verifier 能检查什么 | zp 范围、scale 正负、storage 位宽 | 只能查 operand 的 shape/dtype |
| 类型等价 | 语义等价（scale 不同 = 不同类型） | 类型相同（scale 不同 = 同一类型） |
| CSE 安全性 | 类型不同不会误合并 | 必须靠 op 语义禁止合并 |
| conversion 成本 | 需要低层 op 消费类型 | 需要把常量一路传下去 |

`qtx` 选「放类型」，与 `quant` 同侧。真实效果（`qtx-opt` 实测，节选 `@q` 一个函数）：

```bash
$QTX /tmp/mlir-de-w5/q/ops.mlir
```

```text
  func.func @q(%arg0: tensor<2x4xf32>) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> {
    %0 = qtx.quantize %arg0 : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
    return %0 : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  }
```

注意三件事：op 上没有 scale（在结果类型里）；输入里写的 `{round = #qtx.round<nearest_even>}` 被打印省略（默认值）；`0 : i32` 的 zero-point 却**保留**了（不同于 `quant` 省略 `:0`）。代价是**类型数量随 qparams 组合增长**，所以它只支持 per-tensor：如果支持 per-channel，`!qtx.qtensor` 的每个参数都会变成数组，类型 hash 成本和可读性都会崩（Ch 15 展开）。

还有第三种 ownership：**边界擦除**。`quant` 提供 `-strip-func-quant-types`，把函数签名里的量化类型换成存储整数。实测：

```bash
$BIN/mlir-opt /tmp/mlir-de-w5/q/strip.mlir -strip-func-quant-types
```

```text
module {
  func.func @f(%arg0: tensor<4xi8>) -> tensor<4xi8> {
    return %arg0 : tensor<4xi8>
  }
}
```

函数边界上 qparams 直接消失了，调用者必须从别处（常量、side table、另一个参数）拿到 scale/zp。这正是 `qtx` v0.1 的 `qtensor → tensor<SxE>` 转换在做的事，也是 Ch 15 要算清楚「丢了什么」的地方。

### 类型系统边界：信息放哪里，决定了谁会替你检查

上表已经给出对比，这里补一个容易被忽略的维度：**谁能复用你的类型**。

`!quant.uniform<i8:f32, 0.5>` 可以被 `tosa`、`linalg` 这类张量方言直接当作元素类型消费（TOSA 的 `rescale` 测试里就是 `tensor<13x21x3x!quant.uniform<u8:f32, ...>>`），因为它是「元素类型的包装」。而 `!qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>` 自带 shape，是「整个张量的类型」，所以它只能出现在 `qtx` 自己的 op 签名里——`linalg.generic` 的 ins/outs 是 `tensor`/`memref`，不会接受一个带 qparams 的整张量类型。

这条边界在设计阶段就要写下来：

```text
qtensor 是值类型，不是元素类型。
→ 任何 linalg/tensor/arith op 都不能直接吃它。
→ 因此 qtx 必须提供「进入/离开」的桥：quantize / dequantize。
→ 因此 qtx 的 op 集合一定是「闭包」的：能自己完成的事不要留给外面。
```

如果你想要「可被任意方言消费」的量化类型，就该像 `quant` 那样做**元素级**类型；如果你想要「整张量的语义自足」，就要接受闭包性。两者不可兼得，`qtx` 选了后者。

### 用一次真实解析观察「类型边界」的代价

`quant` 支持 per-axis，因此它的类型参数里有数组。实测同一份输入里三种形态并存：

```bash
$BIN/mlir-opt /tmp/mlir-de-w5/q/qt.mlir
```

```text
module {
  func.func @per_tensor(%arg0: tensor<4x!quant.uniform<i8:f32, 5.000000e-01>>) -> tensor<4x!quant.uniform<i8:f32, 5.000000e-01>> {
    return %arg0 : tensor<4x!quant.uniform<i8:f32, 5.000000e-01>>
  }
  func.func @per_axis(%arg0: tensor<4x8x!quant.uniform<i8:f32:1, {5.000000e-01:3,2.500000e-01:7}>>) -> tensor<4x8x!quant.uniform<i8:f32:1, {5.000000e-01:3,2.500000e-01:7}>> {
    return %arg0 : tensor<4x8x!quant.uniform<i8:f32:1, {5.000000e-01:3,2.500000e-01:7}>>
  }
  func.func @bounded(%arg0: !quant.uniform<u8<0:127>:f32, 3.140000e-01:128>) -> !quant.uniform<u8<0:127>:f32, 3.140000e-01:128> {
    return %arg0 : !quant.uniform<u8<0:127>:f32, 3.140000e-01:128>
  }
}
```

三个观察，全部来自这段输出：

1. **per-axis 多了一个 `:1` 和一个 `{...}` 数组**。类型语法立刻分裂成两种括号结构，parser 还要区分「`:` 后面是轴号还是 sub-channel 的 `{}`」（对照 `mlir/lib/Dialect/Quant/IR/TypeParser.cpp:379` 起的 `parseOptionalColon` + `parseOptionalLBrace`）。
2. **per-axis 的 scale 个数不与 shape 绑定**。`tensor<4x8x...:1, {0.5:3, 0.25:7}>` 里的 8 个通道只给了 2 个 scale，parser 照收——因为类型本身不含 shape 校验位置，通道数在 `tensor` 外壳上。
3. **`bounded` 说明 storage 范围可以比 `u8` 更窄**（`<0:127>`），这直接改变了 `quantize` 的 clamp 边界，而 op 上没有任何 attr 表达这件事。

`qtx` 之所以拒绝 per-channel，不是「实现难」，而是**承认这三个代价**：语法分裂、类型与 shape 的校验错位、clamp 语义藏在类型深处。承认代价并写进 spec，比事后在 verifier 里打补丁便宜得多。

### 命名与版本：命名是 API，版本是承诺

命名规则不是审美问题，它决定了用户的肌肉记忆和 grep 命中率：

- **dialect 名短、全小写、无下划线**：`arith`、`linalg`、`tosa`、`qtx`。
- **类型名用 `<dialect>.<noun>`**：`!quant.uniform`、`!qtx.qtensor`。类型名里不要带语义修饰（不要 `!qtx.per_tensor_qtensor`），语义交给参数。
- **op 名用动词，且不要重复类型信息**：`qtx.quantize` 而不是 `qtx.float_to_qtensor`。
- **属性名全小写 + 下划线**：`round`、`input_unsigned`、`per_channel`。TOSA 就是这套。

版本问题更硬。MLIR 本身没有稳定的 dialect ABI，但 upstream 方言仍然要遵守三条实践：

1. **加 op 是兼容的，改语义不是**：新增 op 只影响不认识它的 pass；改已有 op 的语义会让所有下游同时错。
2. **bytecode 版本是按 dialect 声明的**：`quant` 有 `QuantDialectBytecode.td`，自定义类型编码必须同时实现 bytecode 读写（Ch 6、Ch 29）。
3. **类型参数只增不减**：删参数等于让旧 IR 无法解析；正确做法是新类型名 + 转换。

`qtx` 的 spec 把版本路线写成 v0.1（type + enum attr + 5 op）与 v0.2（测试、bytecode、bufferization），这本身就是对「哪些决定是不可逆的」的排序：类型参数一旦进 bytecode 就极难改，所以 v0.1 只保留最少参数。

再把镜头拉远一格：本树 `mlir-opt --show-dialects` 报告 50 个方言（`$BIN/mlir-opt --show-dialects | tr ',' '\n' | sed '/^$/d' | wc -l` 实测为 `50`）。50 个方言里，绝大多数项目只加载其中少数几个（`mlir-opt` 是特例，它把 test 与全部方言都注册了）。这说明**方言的默认命运是被裁剪**：设计时要假设「用户只会加载必要的那几个」，因此不要把你的方言做成「加载即依赖一堆邻居」的形态。`qtx` 只依赖 `arith`（constant materializer，见 `qtx/lib/IR/QtxDialect.cpp` 的 `materializeConstant`），这是有意的：一个量化边界方言如果还依赖 `linalg` 才能 parse，它的部署成本会翻倍。

## qtx 的决策拆解

下面四项是 spec 里已经定死的决定。每项按「决策 → 替代方案 → 代价 → 何时该反悔」写。这四行就是你在评审里要被追问的内容。

### 决策 1：per-tensor，而不是 per-channel

- **决策**：一个 `!qtx.qtensor` 只有一组 `(scale, zp)`。
- **替代方案**：per-axis（`quant` 的 `UniformQuantizedPerAxisType`，语法 `!quant.uniform<i8:f32:1, {0.5:3, 0.25:7}>`）；per-block（sub-channel）。
- **代价**：权重按通道量化通常能显著降低误差，per-tensor 会在离群通道上损失精度；`qtx.matmul` 的 scale 关系也只能是标量。
- **何时反悔**：当下游模型的主要精度损失来自「某几个通道动态范围远大于其他通道」（典型是 LLM 权重、depthwise conv）。此时正确做法不是给 `qtensor` 加数组参数，而是新增 `!qtx.qtensor_axis<...>` 类型并同步实现 verifier、printer、bytecode，让旧类型保持简单。

### 决策 2：qparams 放类型，而不是放 op 属性或 operand

- **决策**：`!qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>` 自带 `(scale, zp)`。
- **替代方案 A**：放 op attr（`qtx.quantize %f {scale = 0.5, zp = 0}`），值类型退化成 `tensor<2x4xi8>`。
- **替代方案 B**：放 operand（`tosa.rescale` 风格），类型只保留 storage element。
- **代价**：类型数量随 qparams 组合增长；两次量化到同一 scale 的两个值才是同一类型，跨函数边界要复制类型；`tensor<...>` 与 `qtensor` 之间不能隐式互换。
- **何时反悔**：需要运行期动态量化（per-token、per-batch 校准）。这时 qparams 必须是 operand，类型应退化为「storage + 语义标签」，并引入一个 `qtx.quantize_dynamic %f, %scale, %zp` 形式。**不要**试图让静态类型同时表达动态 scale。

### 决策 3：不支持动态 shape

- **决策**：shape 参数必须是静态非负整数，不写 `?`。
- **替代方案**：允许 `?`，把 shape 存成 `ArrayRef<int64_t>` 加 `ShapedType::kDynamic`。
- **代价**：无法直接承接动态 batch 的前端；`qtx.matmul` 的 M/N/K 检查退化为运行期检查；fold 在 shape 未知时只能放弃。
- **何时反悔**：当上游在 `qtx` 这一层仍无法静态化 shape（例如 serving 端变长序列）。届时的最小改动是允许 `?` 并让 `matmul` 的 verifier 只检查「已知维度一致」，同时把 fold 的适用条件显式降级——而不是把 `qtensor` 拆成两个类型。

### 决策 4：`qtx.matmul` 强制 `zero_point = 0`

- **决策**：两个 operand 与结果的 zp 必须为 0；结果 scale 必须等于 `lhs.scale * rhs.scale`（容差比较）。
- **替代方案**：支持非对称量化，累加后做修正：`acc - zp_a * Σb - zp_b * Σa + K * zp_a * zp_b`。
- **代价**：非对称权重量化（很多训练后量化流程的默认）无法直接表达，需要先 requantize 到对称形式，可能引入额外误差；无法复用某些只支持对称量化的硬件路径。
- **何时反悔**：当「非对称权重 + 对称激活」成为主流量化配方，且额外的两个归约项能在不破坏 `i8×i8→i32` 主循环的前提下低成本算出。反悔时应该新增 `qtx.matmul_asym` 而不是放松现有 op 的 verifier——放松会让所有既有 IR 的语义悄悄改变。

这条约束在参考实现里是硬 verifier，实测两条诊断（节选，省略 `note: see current operation` 行）：

```text
m_badzp.mlir:2:8: error: 'qtx.matmul' op only symmetric quantization is supported: operand zero points must be zero
m_badscale.mlir:2:8: error: 'qtx.matmul' op result scale 2.000000e+00 does not match the product of the operand scales 1.250000e-01
```

也就是说，「决策」没有停留在 spec 文字上，而是变成了「任何违反的 IR 都进不来」。这正是评审清单第 6 项要检查的东西。

### 补充决策：ops 全 `Pure` 的边界

spec 写「所有 op 都是 `Pure`（无内存副作用、无异常、可 CSE）」。这条成立的前提是 **qtx 明确定义了所有溢出行为**：`quantize` 饱和、`add` 回绕、`matmul` 结果饱和。没有 UB，才有资格 `Pure`。对照 `tosa.abs`（`TosaOps.td:1381` 只声明 `[NoMemoryEffect]`）——`abs(i8 min)` 溢出是 UB，因此不能声明「可推测」。Ch 16 会把这条差别拆到指令级。

## 方言设计评审清单

拿去当 PR 描述模板用。每项都要能用一句话回答「为什么」，答不上来就还没设计完。

1. **层次**：一句话说清这个方言站在哪一层，以及它明确**不**做什么（非目标清单）。
2. **形状**：tree / graph / structured 哪一类？迭代结构是数据还是控制流？
3. **ownership**：每个类型的值由哪些 op 产生、哪些 op 消费、在哪里被擦除成别的类型？
4. **类型边界**：新类型是元素级还是整张量级？能否被 `linalg`/`tensor`/`arith` 直接消费？
5. **信息归属**：每个语义参数（scale、rounding、layout、dtype）在 type / attr / operand 三选一，并写下理由。
6. **verifier 契约**：列出「必须拒绝」的 IR 形状，每条对应一个负控测试（Ch 25）。
7. **effects**：每个 op 的 memory effect 与可推测性；有 UB 的 op 不许写 `Pure`。
8. **fold 合法性**：每个 fold 是否会改变可观测语义（舍入、溢出、NaN）；不满足结合律的运算不许声明可重排。
9. **接口**：需要被哪些通用算法认识（`InferTypeOpInterface`、`DestinationStyleOpInterface`、`TilingInterface`、`BufferizableOpInterface`）？不实现的后果写清楚。
10. **降级路径**：每个 op 至少有一个已知的合法降级目标（哪个方言、哪个 op），并说明精度/语义是否保持。
11. **命名与版本**：dialect/type/op/attr 命名规则；哪些改动算 breaking；bytecode 是否需要自定义编码。
12. **规模上限**：op 数与类型数的大致上限；超过时是拆分方言还是引入接口？

## 对比与取舍

| 设计维度 | 选 A | 选 B | 什么时候选 B |
|---|---|---|---|
| 量化信息位置 | 类型（`quant`、`qtx`） | operand / attr（`tosa.rescale`） | qparams 运行期才确定，或需要同一类型承载多组参数 |
| 量化粒度 | per-tensor | per-axis / per-block | 通道动态范围差异大、精度是主要矛盾 |
| 迭代结构 | structured（`linalg`） | region tree（`scf`） | 需要早期分支/递归/不规则控制流 |
| 方言规模 | 少 op 多类型（`quant`：3 op / 6 type） | 多 op 内建语义（`tosa`：103 op） | 需要单方言自足、且能承担每个 op 的 verifier 成本 |
| 是否 `Pure` | 全定义好溢出后 `Pure`（`qtx`） | 只 `NoMemoryEffect`（`tosa.abs`） | 存在 UB、或依赖隐藏状态 |
| 抽象层次 | 贴近后端（`llvm`） | 贴近前端（`tosa`） | 需要承接多前端、或需要把优化责任交给通用基础设施 |

## 踩雷集锦

**1. 用「op 数量」判断方言成熟度。** `quant` 只有 3 个 op，却是 MLIR 里被复用最广的量化设施之一；反过来，一个 50 个 op 的方言如果类型设计错了，每个 op 都要跟着改。评审时先看类型和接口，再看 op 数。

**2. 把「没有内存写」当成「可以 `Pure`」。** `Pure` 的定义是 `AlwaysSpeculatable + NoMemoryEffect`（`mlir/include/mlir/Interfaces/SideEffectInterfaces.td:155`）。实测能直接看到差别：同一段循环里，`math.absi` 被 `-loop-invariant-code-motion` 提到循环外，`tosa.abs` 留在循环内——后者只声明了 `NoMemoryEffect`，因为 `abs(i8 min)` 溢出是 UB：

```text
    %0 = math.absi %arg0 : tensor<4xi8>
    %1 = scf.for %arg1 = %c0 to %c4 step %c1 iter_args(%arg2 = %arg0) -> (tensor<4xi8>) {
      %2 = tosa.abs %arg0 : (tensor<4xi8>) -> tensor<4xi8>
```

**3. 让类型同时表达「静态参数」和「动态参数」。** 一旦 `qtensor` 允许 `?` 或运行期 scale，verifier 的一半规则会退化成运行期断言，fold 会大面积失效，printer 也要开始打印「未知」。正确做法是两个类型、两条路径。

**4. 在函数边界上假设 qparams 会自动传递。** 实测 `-strip-func-quant-types` 会把 `tensor<4x!quant.uniform<i8:f32, 0.5>>` 直接变成 `tensor<4xi8>`，qparams 无声消失。任何「类型擦除」边界都必须在 spec 里写清楚：谁负责补回 scale，以什么形式（常量？参数？）。

**5. 用命名区分语义，而不是用类型。** `qtx.add_sat` / `qtx.add_wrap` 这种命名会让每个新语义都乘法式膨胀，且分析无法枚举。语义差异进类型或 attr，op 名保持动词。反例是 `quant` 的三个 cast：`qcast`/`dcast`/`scast` 的区别是**方向**（值域变换），这属于 op 语义，命名区分是正确的。

## 动手练习

1. 用本章的 `GET_OP_LIST` 脚本统计 `vector`、`memref`、`tensor` 三个方言的 op 数，并按「抽象层次」给 7 个方言排序，写下排序依据（一句话/个）。
2. 给 `qtx` 写一份「如果 v0.2 要支持 per-channel」的两页设计：新类型名、参数、verifier、与 `matmul` 的交互、bytecode 兼容策略。不许改 `qtensor` 的参数。
3. 找一个你熟悉的方言（IREE、Torch-MLIR、CIRCT 任选），对照 12 项评审清单逐条打分，标出「无法从源码确认」的项。
4. 把本章「决策拆解」的四行扩成八行：给 `qtx.add` 的 wrap 语义、`qtx.requantize` 的 f64 中间值也各写一行「替代/代价/反悔」。
5. 故意违反一次：把某个 op 的语义参数从类型挪到 attr，跑一遍 `-cse`，观察行为差异，并解释为什么 CSE 变危险了（提示：Ch 16）。

## 本章重点整理

- 方言设计 = 四个坐标（抽象层次、IR 形状、ownership、类型边界）+ 一条命名/版本纪律，op 清单是推导结果。
- `quant` 的 3 op / 6 type 与 `tosa` 的 103 op 是两个极端样本；`linalg` 的 70 个 structured op 说明「接口比 op 名重要」。
- ownership 的核心问题是「qparams 放类型还是放 operand」，它决定 verifier 能力、类型等价语义与 conversion 成本。
- `qtensor` 是整张量级值类型，因此不可被 `linalg` 直接消费，必须自带 `quantize`/`dequantize` 桥，形成闭包。
- 每个决策都要写下「何时该反悔」；没有反悔条件的决策是信仰，不是设计。
- `Pure` 不等于「没有内存写」：它是 `AlwaysSpeculatable` + `NoMemoryEffect` 的组合，比 `NoMemoryEffect` 多承诺了可推测性——Ch 16 细讲。

## 自我检核

- [ ] 我能不看笔记说出「元素级量化类型」与「整张量量化类型」在复用性上的区别，并举出各自的真实方言例子。
- [ ] 我能解释为什么 `linalg` 的命名 op 可以 generalize 成 `linalg.generic`，而 `scf.if` 不行。
- [ ] 我能为一个假想方言写出 4 行「决策 → 替代 → 代价 → 反悔」，并说明每行的 verifier 后果。
- [ ] 我知道 `qtx.matmul` 要求 `zp=0` 换来了什么、放弃了什么，以及反悔时该新增什么而不是修改什么。
- [ ] 我能说出至少三种「类型擦除边界」，以及每种边界上 qparams 去了哪里。
- [ ] 我不会用「op 数量」作为方言设计质量的论据。

## 延伸阅读

- **[MLIR: A Compiler Infrastructure for the End of Moore's Law (arXiv:2002.11054)](https://arxiv.org/abs/2002.11054)**：第 3–4 节讲多级 IR 与 dialect 组合的设计动机，是本章「抽象层次」轴的原始论证。读的时候对照 `quant` 的窄方言定位。
- **[MLIR Defining Dialects](https://mlir.llvm.org/docs/DefiningDialects/)**：官方 ODS 指南。重点读 "Operation Definition" 与 "Interfaces" 两节，看官方如何把「接口」当成方言设计的一等公民。
- **`mlir/docs/Quantization.md`**（本树）：量化系统的设计文档，解释 expressed/storage 二分与 per-axis 的动机。注意本树**没有** `mlir/docs/Dialects/Quant.md`，类型语法以 `QuantBase.td` 的 dialect description 为准。
- **`mlir/include/mlir/Dialect/Quant/IR/QuantBase.td` 的 `Quant_Dialect` description**：per-layer/per-channel/sub-channel 三种语法的权威说明，比任何博客都准。
- **`mlir/include/mlir/Dialect/Linalg/IR/LinalgStructuredOps.td:28`**：`LinalgStructuredBase_Op` 的 trait 列表（`MemoryEffectsOpInterface`、`DestinationStyleOpInterface`、`LinalgStructuredInterface`），是「structured 形状」的接口清单。
- **[TOSA specification](https://www.mlplatform.org/tosa/tosa_spec.html)**：`tosa.rescale` 的 multiplier/shift 语义与 profile 概念，对照本章「高层张量方言」的取舍。

→ 下一章：[Ch 15 — 参数化类型与属性设计](./15-parametric-types.md)
