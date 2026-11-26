# qtx 方言规格书（课程贯穿案例）

> 这份文件是全课的「需求单」。Ch 14 之后的所有实现、测试、降级与 Final Project 都以它为准。
> 读章节时如果对某个 op 的语义有疑问，先回到这里；如果这里没说，就说明它属于设计决策，章节里会解释为什么这样定。

## 1. 定位

`qtx`（**q**uantized **t**ensor e**x**tension）是一个**量化边界方言**：它只负责「浮点 ↔ 定点」的边界，以及定点张量上的少量算子。它不是通用张量方言，也不打算取代 `linalg` 或 `quant`。

设计目标：

1. 抽象层次单一：`qtx` 只出现在「已经决定要量化」的阶段，不参与 shape 推导之前的前端 lowering。
2. 语义自足：只看 `qtx` IR 就能算出每个值的实数含义，不需要额外查表。
3. 可降级：每个 op 都能用 `linalg` + `arith` 精确表达，不依赖后端私有约定。
4. 拒绝隐式魔法：rounding、溢出、zero-point 语义都写进类型或属性，verifier 负责拒绝歧义 IR。

非目标：

- 不支持 per-channel / per-block 量化（v0.1 固定 per-tensor；Ch 15 会讨论为什么这是有意的边界）。
- 不支持动态 shape（v0.1 只支持静态 ranked tensor；Ch 15 讨论动态 shape 会破坏什么）。
- 不支持训练（没有梯度、没有 fake-quant 的 STE）。
- 不实现 `BufferizableOpInterface`：先在 tensor 语义降到 `linalg`，再交给 MLIR 的 bufferization（Ch 22 论证这个选择）。

## 2. 类型

```mlir
!qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
```

四个参数，顺序固定：

| 参数 | 语法 | 约束 |
|---|---|---|
| shape | `2x4`（可空，`!qtx.qtensor<si8, ...>` 表示 0 维） | 只能静态、非负；不写 `?` |
| storage element | `si8` / `ui8` / `i8` / `i16` / `i32` | 必须是整数类型；v0.1 实际使用 `si8` |
| scale | `0.5 : f32` | 必须 `> 0`；打印时保留 `: f32` |
| zero point | `0 : i32` | 必须落在 storage 类型的取值范围内 |

语义：

```
real_value = (stored_value - zero_point) * scale
stored_value = round(real_value / scale) + zero_point
```

`qtx.qtensor` 是**值类型**，不是内存类型：它没有 layout、没有 address space、没有 stride。降到 buffer 层时映射为 `memref<2x4xi8>` + 常量 scale/zero-point（Ch 23）。

合法性规则（verifier 必须拒绝）：

- 非整数 storage element。
- `scale <= 0` 或 NaN/Inf。
- `zero_point` 超出 storage 类型范围。
- 动态维度（`?`）。
- 0 维类型允许，但 shape 参数不能出现负值。

## 3. 属性

```mlir
#qtx.round<nearest_even>
#qtx.round<toward_zero>
```

`qtx.round` 是 `EnumAttr`（不是普通的字符串 attr），只有两个值。v0.1 的默认值是 `nearest_even`。

语义差异只在 `.5` 的边界上：

| 值 | 1.5 | 2.5 | -1.5 |
|---|---|---|---|
| `nearest_even` | 2 | 2 | -2 |
| `toward_zero` | 1 | 2 | -1 |

## 4. 操作

所有 op 都是 `Pure`（无内存副作用、无异常、可 CSE）。所有 tensor 操作数/结果都是静态 shape。

### 4.1 `qtx.quantize`

```mlir
%q = qtx.quantize %f {round = #qtx.round<nearest_even>}
    : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
```

- 输入：任意静态 ranked tensor，元素为 `f32`（v0.1 只允许 f32）。
- 输出：shape 相同、storage 为整数的 `qtensor`。
- 结果类型必须显式写出（qparams 不在输入里，`InferTypeOpInterface` 无法推导，Ch 18 会把这个限制当成教学点）。
- 语义：逐元素 `clamp(round(x / scale) + zp, min, max)`；溢出按饱和处理（saturating）。
- verifier：输入/输出 shape 相同；input elem 是 f32；output storage 是整数；scale/zp 合法。
- fold：输入是 `arith.constant dense<...>` 时，按上面的语义折叠成 `qtx.constant`。

### 4.2 `qtx.dequantize`

```mlir
%f = qtx.dequantize %q : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> tensor<2x4xf32>
```

- 语义：逐元素 `(stored - zp) * scale`，结果为 f32。
- `InferTypeOpInterface`：结果类型由 operand 的 shape + f32 推出。
- fold：operand 是 `qtx.constant` 时折叠成 `arith.constant dense<...>`。

### 4.3 `qtx.constant`

```mlir
%q = qtx.constant dense<[[1, 2], [3, 4]]> : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
```

- 用于表示量化后的常量权重/偏置；attr 是 `DenseElementsAttr`，元素类型必须与 storage element 一致。
- verifier：attr 的 shape 与 type 的 shape 一致；每个值在 storage 范围内。
- 没有 fold（它本身就是常量）。

### 4.4 `qtx.add`

```mlir
%c = qtx.add %a, %b : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>,
                     !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
    -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
```

- 要求三个类型**完全相同**（shape、storage、scale、zp 都一致）。
- 语义：在 stored 域做整数加法，溢出按 wrap-around（二进制补码回绕）。这是有意的：饱和会让 `add` 不可结合，wrap 则保持 `(a+b)+c = a+(b+c)`。
- `InferTypeOpInterface`：结果类型 = lhs 类型。
- fold：`add(x, zero)` → `x`；`add(zero, x)` → `x`，其中 zero 是 `qtx.constant` 且所有 stored 值等于 zero-point。
- verifier：lhs/rhs/result 类型完全一致；shape 相同。

### 4.5 `qtx.requantize`

```mlir
%r = qtx.requantize %q {round = #qtx.round<nearest_even>}
    : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
   -> !qtx.qtensor<2x4xsi8, 0.25 : f32, -3 : i32>
```

- 语义：先按源 qparams 还原实数，再按目标 qparams 重新量化；中间值用 f64 计算（避免二次舍入误差，Ch 15 讨论）。
- 结果 shape 必须与源 shape 相同。
- `InferTypeOpInterface`：不能实现（目标 qparams 不在 operand 里），和 `quantize` 一样要求显式结果类型。
- fold：源类型与目标类型完全相同 → 直接返回源值（没有发生任何舍入）。
- verifier：shape 相同；storage 可以不同（v0.1 允许 si8→si8，也允许 si8→i16）。

### 4.6 `qtx.matmul`

```mlir
%c = qtx.matmul %a, %b
    : !qtx.qtensor<128x256xsi8, 0.5 : f32, 0 : i32>,
      !qtx.qtensor<256x64xsi8, 0.25 : f32, 0 : i32>
   -> !qtx.qtensor<128x64xsi8, 0.125 : f32, 0 : i32>
```

- 只支持 2D × 2D → 2D；lhs `MxK`，rhs `KxN`，result `MxN`。
- 只支持**对称量化**：两个 operand 的 zero_point 必须为 0；result 的 zero_point 也必须为 0。
- 结果 scale 必须等于 `lhs.scale * rhs.scale`（verifier 用容差比较，不接受任意值）。
- 累加器为 `i32`；最终结果饱和回 storage 类型。
- `InferTypeOpInterface`：可以推导 shape 与 scale，因此这个 op **不**要求显式结果类型（但 v0.1 的 parser 仍接受显式形式，Ch 18 讨论两种做法的取舍）。
- fold：`K == 0` 时返回全 zero-point 的 `qtx.constant`。
- verifier：维度匹配；zero_point 约束；scale 关系；result storage 与 lhs 相同。

### 4.7 类型转换约定（v0.1）

| qtx 类型 | 降级后 |
|---|---|
| `!qtx.qtensor<SxE, s, z>` | `tensor<SxE>`（E 为对应整数类型） |
| `tensor<Sxf32>` | 不变 |
| `qtx.quantize` | `linalg.generic` + `arith`（round/clamp） |
| `qtx.dequantize` | `linalg.generic` + `arith`（sub/mul） |
| `qtx.add` | `linalg.generic` + `arith.addi` |
| `qtx.requantize` | `linalg.generic` + f64 计算 + clamp |
| `qtx.matmul` | `linalg.matmul`（i8×i8→i32）+ `linalg.generic`（饱和回 i8） |

## 5. 版本路线

- **v0.1（Part 3–4）**：type、enum attr、5 个 op、verifier、fold、InferTypeOpInterface、canonicalize、qtx→linalg。
- **v0.2（Final）**：完整 lit 套件、负控、bytecode roundtrip、e2e 运行、文档、release notes；可选扩展 BufferizableOpInterface 或 TilingInterface。

## 6. 参考实现布局

课程仓库中的参考实现放在 `compilers/mlir_dialect_engineering/qtx/`：

```
qtx/
├── CMakeLists.txt
├── include/qtx/IR/QtxDialect.td
├── include/qtx/IR/QtxOps.td
├── include/qtx/IR/QtxTypes.td
├── include/qtx/IR/QtxDialect.h
├── include/qtx/IR/QtxOps.h
├── include/qtx/Conversion/QtxToLinalg.h
├── lib/IR/QtxDialect.cpp
├── lib/IR/QtxOps.cpp
├── lib/IR/QtxTypes.cpp
├── lib/Conversion/QtxToLinalg.cpp
├── tools/qtx-opt/qtx-opt.cpp
└── test/...
```

章节目录里的代码片段都应当能在这个工程里找到对应位置；如果你改了片段，先确认它还能编过。
