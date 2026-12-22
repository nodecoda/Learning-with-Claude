# Ch 05 — dtype、类型提升与数值边界

> **目标**：掌握 PyTorch 的 dtype 家族与 `result_type` 提升规则，能预测任意两个张量/标量运算后的 dtype；熟悉整数回绕、浮点舍入、fp16 溢出与 NaN/Inf 的真实行为，不再把 dtype 当成「创建张量时随便填的参数」。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`，Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。提升规则与数值输出以该版本 CPU build 实测为准。

## 为什么需要这个？

模型里的很多「玄学」最后都落在 dtype 上：loss 变 `nan` 可能来自 `log(0)` 或 `float16` 溢出；`x + 1` 的结果 dtype 取决于 `x` 是 `int64` 还是 `float32`；把模型转 `float16` 在 CPU 上可能慢两个数量级；`float32 → int8` 不报错，直接截断或回绕；`torch.set_default_dtype` 被某个库改过后，后续所有 `torch.ones(2)` 静默变双精度。

历史地看，PyTorch 的 dtype 体系有两条来源：NumPy/BLAS 的数值类型，以及深度学习对低精度计算的需求（`float16`、`bfloat16`、`float8`）。多类型混合运算必须有确定的提升规则，否则同一行 `a + b` 在不同写法下得到不同 dtype，反向传播和 kernel 选择都无法预测。NumPy 早期采用按标量实际数值决定的 value-based casting；PyTorch 选择了更简单的分类规则：先按类别（bool → 整数 → 浮点 → 复数）提升，再在同类别里取更宽类型，Python 标量与 0 维张量只做有限参与。理解这个规则，比背转换表可靠。

## 先建立直觉

dtype 可以拆成三个正交属性：

```text
类别 (category)          宽度 / 精度                参与身份
┌──────────────┐        ┌──────────────────┐       ┌────────────────────┐
│ bool         │        │ 1 B: int8, uint8 │       │ n 维 Tensor        │
│ integral     │  ──►   │ 2 B: f16, bf16   │       │ 0 维 Tensor        │
│ floating     │        │ 4 B: f32, i32    │       │ Python 标量        │
│ complex      │        │ 8 B: f64, i64    │       └────────────────────┘
└──────────────┘        └──────────────────┘
```

一次二元运算的结果由 `TypeProperties.cpp` 的 `result_type` 按三层状态合并：

```text
dimResult     : 所有 dim > 0 的张量，同类取更宽 dtype
zeroResult    : 所有 0 维张量（not wrapped number），同类取更宽 dtype
wrappedResult : Python 标量，浮点标量按 default dtype 记录
        │
        ▼
combine_categories(dimResult, combine_categories(zeroResult, wrappedResult))
```

`combine_categories(higher, lower)` 的规则（`aten/src/ATen/native/TypeProperties.cpp` 行 83–104）：

- `higher` 是复数 → 保留 `higher`；
- 否则 `lower` 是复数 → `higher` 为浮点时升到同宽复数，否则取 `lower`；
- 否则 `higher` 是浮点 → 保留 `higher`；
- 否则 `higher` 是 bool 或 `lower` 是浮点 → 走 `promoteTypes`（整数被浮点抬高类别）；
- 否则保留 `higher`（同类宽度由上层 `promoteTypes` 处理）。

因为 `dimResult` 排在最外层，**1 维 `float16` 加 0 维 `float64` 仍是 `float16`**：0 维张量在 `zeroResult` 里，只管更内层的合并。类别仍能升级（`int32` 张量 + 浮点标量 → `float32`），但同类里更宽的标量不会把 n 维张量拉宽。很多「为什么我的 double 没生效」都源于此。

## dtype 家族

`05_01_dtype_promotion.py` 枚举了 2.16 常用的 dtype（从仓库根目录执行 `.scratch/pytorch-env/bin/python ml/pytorch/code/05_01_dtype_promotion.py`）：

```text
torch.float32          itemsize=4 floating=True  complex=False signed=True
torch.float64          itemsize=8 floating=True  complex=False signed=True
torch.float16          itemsize=2 floating=True  complex=False signed=True
torch.bfloat16         itemsize=2 floating=True  complex=False signed=True
torch.float8_e4m3fn    itemsize=1 floating=True  complex=False signed=True
torch.float8_e5m2      itemsize=1 floating=True  complex=False signed=True
torch.int8             itemsize=1 floating=False complex=False signed=True
torch.int16            itemsize=2 floating=False complex=False signed=True
torch.int32            itemsize=4 floating=False complex=False signed=True
torch.int64            itemsize=8 floating=False complex=False signed=True
torch.uint8            itemsize=1 floating=False complex=False signed=False
torch.bool             itemsize=1 floating=False complex=False signed=False
torch.complex64        itemsize=8 floating=False complex=True  signed=True
torch.complex128       itemsize=16 floating=False complex=True signed=True
```

按用途归类：

| 类别 | dtype | 字节 | 关键属性 | 典型用途 |
|---|---|---|---|---|
| 默认浮点 | `float32` | 4 | 24 位有效数字（约 7 位十进制） | 训练默认值、CPU 计算 |
| 双精度 | `float64` | 8 | 53 位有效数字 | 数值验证、科学计算 |
| 半精度 | `float16` | 2 | 最大 65504，尾数 10 位 | GPU 混合精度、推理 |
| 脑浮点 | `bfloat16` | 2 | 最大约 3.39e38，尾数 7 位 | GPU 训练、动态范围优先 |
| 低精度浮点 | `float8_e4m3fn` / `e5m2` | 1 | 最大 448 / 57344 | 量化训练/推理（Ch 21/28） |
| 整数 | `int8/16/32/64` | 1/2/4/8 | 有符号，范围由宽度决定 | 索引、token id、量化整数 |
| 无符号 | `uint8` | 1 | 0–255 | 图像像素、字节缓冲 |
| 布尔 | `bool` | 1 | 仅 `True`/`False` | mask、条件 |
| 复数 | `complex64/128` | 8/16 | 实部虚部各为 f32/f64 | FFT、复数权重 |

`torch.finfo` / `torch.iinfo` 给出机器可读边界，比手写常量可靠（实测节选）：

```python
torch.finfo(torch.float16)   # max=65504, eps=0.000976562, smallest_normal=6.10352e-05
torch.finfo(torch.float32)   # max=3.40282e+38, eps=1.19209e-07
torch.finfo(torch.bfloat16)  # max=3.38953e+38, eps=0.0078125
torch.iinfo(torch.int8)      # min=-128, max=127, bits=8
torch.iinfo(torch.int64)     # min=-9223372036854775808, max=9223372036854775807
```

```text
torch.float16    max=65504 min=-65504 eps=0.000976562 smallest_normal=6.10352e-05 resolution=0.001
torch.bfloat16   max=3.38953e+38 min=-3.38953e+38 eps=0.0078125 smallest_normal=1.17549e-38 resolution=0.01
torch.float32    max=3.40282e+38 min=-3.40282e+38 eps=1.19209e-07 smallest_normal=1.17549e-38 resolution=1e-06
torch.float64    max=1.79769e+308 min=-1.79769e+308 eps=2.22045e-16 smallest_normal=2.22507e-308 resolution=1e-15
float8_e4m3fn    max=448 min=-448 eps=0.125
```

`eps` 是「1 与下一个可表示浮点数之差」。`float16` 的 `eps` 是 `1/1024`，1 附近精度约千分之一；`bfloat16` 的 `eps` 是 `1/128`，精度更粗，但指数位与 `float32` 同样宽，能表示到 3.39e38。`float8_e4m3fn` 只有 3 位尾数，最大 448，需要配合缩放因子使用（Ch 21 / Ch 28）。

本机 CPU-only 环境里，**float8 张量能创建和转换，但算术没有 CPU kernel**：

```python
f8 = torch.tensor([1.0, 2.0]).to(torch.float8_e4m3fn)
print("float8 .float():", f8.float().tolist())
try:
    f8 + f8
except Exception as exc:
    print(f"float8 add on CPU: {type(exc).__name__}: {exc}")
```

```text
float8 .float(): [1.0, 2.0]
float8 add on CPU: NotImplementedError: "add_stub" not implemented for 'Float8_e4m3fn'
```

## `torch.tensor` 如何猜 dtype

`torch.tensor(...)` 按内容的「最宽类别」和默认浮点类型决定 dtype；`zeros/ones/empty` 直接用默认浮点类型。实测：

```text
tensor([1, 2])           -> torch.int64
tensor([1, 2.0])         -> torch.float32
tensor([True, False])    -> torch.bool
tensor([])               -> torch.float32
tensor(1)                -> torch.int64
tensor(1.0)              -> torch.float32
arange(3)                -> torch.int64
zeros(2)                 -> torch.float32
```

- Python 整数默认 `int64`；Python 浮点落到 `torch.get_default_dtype()`（本机 `float32`）；
- 混合列表 `[1, 2.0]` 提升到浮点，仍是默认浮点宽度；空列表没有元素可推断，给 `float32`；
- `torch.arange(3)` 默认 `int64`。要浮点必须显式 `dtype=torch.float32` 或 `.float()`。

写库或写层时，如果张量后续要参与梯度或浮点运算，建议显式写 `dtype=`；依赖推断会让「调用方改了默认 dtype」变成隐式 bug。

## 类型提升：`promote_types` 与 `result_type`

`torch.promote_types(a, b)` 只看两个 dtype 的规则。实测（`05_01_dtype_promotion.py`）：

```text
promote_types(torch.float32   , torch.float64   ) -> torch.float64
promote_types(torch.float16   , torch.bfloat16  ) -> torch.float32
promote_types(torch.int32     , torch.int64     ) -> torch.int64
promote_types(torch.int32     , torch.float32   ) -> torch.float32
promote_types(torch.int64     , torch.float16   ) -> torch.float16
promote_types(torch.bool      , torch.uint8     ) -> torch.uint8
promote_types(torch.complex64 , torch.float64   ) -> torch.complex128
promote_types(torch.float32   , torch.complex64 ) -> torch.complex64
```

压缩成一张表：

| 组合 | 结果 | 原因 |
|---|---|---|
| 同类别，宽度不同 | 取更宽 | `f32 + f64 → f64`，`i32 + i64 → i64` |
| 整数 + 浮点 | 浮点（按浮点宽度） | `i64 + f16 → f16`，`i32 + f32 → f32` |
| bool + 整数 | 整数 | `bool + uint8 → uint8` |
| float16 + bfloat16 | `float32` | 同为 16 位浮点，谁都不比谁宽，升到公共浮点 |
| 实数 + 复数 | 复数（按实数宽度） | `f64 + complex64 → complex128`，`f32 + complex64 → complex64` |

`result_type` 进一步区分「张量」和「标量 / 0 维」：

```python
f32 = torch.tensor([1.0, 2.0], dtype=torch.float32)
f16 = torch.tensor([1.0, 2.0], dtype=torch.float16)
i32 = torch.tensor([1, 2], dtype=torch.int32)
i64 = torch.tensor([1, 2], dtype=torch.int64)
s_float64 = torch.tensor(0.1, dtype=torch.float64)
print(torch.result_type(f32, i64), torch.result_type(f32, 1.0),
      torch.result_type(f32, 1), torch.result_type(i32, 1.5))
print(torch.result_type(f16, 0.1), torch.result_type(f16, s_float64))
```

```text
result_type(f32, f64)          -> torch.float64
result_type(f32, i64 tensor)   -> torch.float32
result_type(f32, 1.0)          -> torch.float32
result_type(f32, 1)            -> torch.float32
result_type(i32, 1.5)          -> torch.float32
result_type(i32, f16 tensor)   -> torch.float16
result_type(f16, 0.1)          -> torch.float16
result_type(f16, 0-dim f64)    -> torch.float16
result_type(bool, 1)           -> torch.int64
```

两条容易踩的感受：

1. **Python 浮点数不会把张量提升成 `float64`。** `f32 + 1.0` 仍是 `float32`；`1.0` 先按默认 dtype 包装。所以「加了 double 精度标量，结果应该更精确」不成立。
2. **0 维张量遵循 0 维规则，但不完全等同 Python 标量。** 1 维 `float16` 加 0 维 `float64` 仍是 `float16`；两个 0 维张量相加则取更宽的 `float64`：`f16 0d + f64 0d → float64`。`int32` 张量加 0 维 `float16` 走类别提升得到 `float16`，而不是 `float32`。

> 想强制升到 `float64`，把标量包成 `torch.tensor(..., dtype=torch.float64)` 还不够；要确认它与同 rank 张量运算，或直接对张量 `.double()`。

## 数值边界：整数、布尔与除法

### 整数溢出是回绕

整数类型没有溢出检查，按二补码 / 模 `2^bits` 回绕（`05_02_numerics.py`）：

```text
int8(127) + 1 = -128 torch.int8
int8(100) + 200 = 44
uint8(255) + 1 = 0
int64(max) + 1 = -9223372036854775808
int64 literal 2**63: ValueError: Overflow when unpacking long long
```

Python 侧构造越界字面量会被拦截：`torch.tensor([2**63], dtype=torch.int64)` 抛 `ValueError: Overflow when unpacking long long`。所以表现是「构造时可能报错，运算时一定静默回绕」。token id、类别索引、图像像素等整数张量做加法前要确认范围，必要时先 `.long()` 或 `.double()`。

### bool 算术不是整数算术

`bool` 张量的 `+` 是逻辑或，`*` 是逻辑与，结果仍是 `torch.bool`；和数字混合时才提升到整数或浮点：

```text
bool + bool: [True, True] torch.bool
bool * bool: [True, False] torch.bool
bool + 1: [2, 2] torch.int64
```

需要计数 `True` 写 `mask.sum()`（结果 `int64`）；不要写 `mask + mask` 期望得到 2。

### 除法：`/` 返回浮点，`//` 向下取整

```python
a = torch.tensor([7, -7, 7])
b = torch.tensor([2, 2, -2])
print((a / b).dtype, (a / b).tolist())
print((a // b).dtype, (a // b).tolist())
print(torch.div(a, b, rounding_mode="trunc").tolist())
```

```text
a / b: torch.float32 [3.5, -3.5, -3.5]
a // b: torch.int64 [3, -4, -4]
div rounding_mode='trunc': [3, -3, -3]
div rounding_mode='floor': [3, -4, -4]
```

`/` 总是返回浮点（即使两边都是 `int64`）；`//` 等价于 `rounding_mode="floor"`，负数向负无穷取整；需要向零截断时显式写 `torch.div(..., rounding_mode="trunc")`。

## 浮点边界：舍入、半精度与 NaN/Inf

### `0.1 + 0.2` 与精度层级

```text
float32 0.1 + 0.2 = 0.30000001192092896
float64 0.1 + 0.2 = 0.30000000000000004
float32 sum == tensor(0.3): True
sum.item() == Python 0.3: False
0.1 stored f32: 0.10000000149011612
0.1 stored f64: 0.1
```

两个反直觉点：

- `s32 == torch.tensor(0.3)` 为 `True`：`0.3` 先被存成 `float32`，恰好等于 `0.1f + 0.2f` 的舍入结果；
- `s32.item() == 0.3` 为 `False`：`.item()` 把 `float32` 值提升为 Python `float`（`float64`），`0.30000001192092896 != 0.3`。

比较浮点结果使用容差（`torch.testing.assert_close` / `torch.allclose`，Ch 29），不要用 `==`。

### `float16` 溢出与 `bfloat16` 精度

```text
f16 max: 65504.0 60000 + 10000: inf
tensor([70000.0], f16): inf
f16 0.1 -> 0.0999755859375
bf16 0.1 -> 0.10009765625
bf16 max: 3.3895313892515355e+38
```

`float16` 指数位只有 5 位，超过 65504 直接变 `inf`，加法溢出同样不报错。`bfloat16` 指数位与 `float32` 相同，很少溢出，但 7 位尾数让 `0.1` 的误差约 `1e-4`（相对约千分之一）。这也是混合精度训练里 loss、归一化、累加器保留 `float32` 的原因（Ch 21）。

### NaN / Inf 的检测

```text
sqrt(-1): nan
log(0): -inf
isfinite: [True, True, True, False, False]
isnan: [False, False, False, True, False]
isinf: [False, False, False, False, True]
nan == nan: False nan != nan: True
```

本机 2.16 实测，`torch.isnan` / `torch.isinf` 对整数张量也会返回全 `False`、`isfinite` 返回全 `True`，不会报错；需要判断浮点异常时再结合 dtype 检查。`nan != nan` 为 `True`，清洗数据要用 `torch.isfinite(x)` 或 `torch.nan_to_num`，不要和 `nan` 做相等比较。`nan_to_num` 的默认替换值是 `nan→0`、`inf→max`、`-inf→min`，是否合适取决于业务。

## `.item()` 与 `set_default_dtype`

### `.item()` 的精度与限制

```text
tensor(3.14).item() = 3.140000104904175
type: float
2-element .item(): RuntimeError: a Tensor with 2 elements cannot be converted to Scalar
```

`torch.tensor(3.14)` 按默认 dtype 存成 `float32`，`.item()` 返回该 `float32` 值提升到 Python `float` 的精确表示。`.item()` 只允许单元素张量（0 维或 size 乘积为 1），否则报 `RuntimeError`；在 `torch.compile` 里频繁 `.item()` 会触发 graph break（Ch 22）。

### `set_default_dtype` 是进程级状态

```python
print(torch.get_default_dtype())            # torch.float32
torch.set_default_dtype(torch.float64)
print(torch.ones(2).dtype)                  # torch.float64
print(torch.tensor([0.1]).dtype)            # torch.float64
print(torch.arange(3).dtype)                # torch.int64
torch.set_default_dtype(torch.float32)
```

```text
default before: torch.float32
ones(2): torch.float64
tensor([0.1]): torch.float64
arange(3): torch.int64
default after restore: torch.float32
```

它只影响「原本会使用默认浮点类型」的构造；`torch.arange(3)` 是整数生成，不受影响。它是全局状态：一个 notebook cell 或第三方库改了它，后续所有没写 `dtype=` 的创建都会改变。写库时显式传 dtype，测试里改完用 `try/finally` 恢复。

## `float32_matmul_precision` 与 CPU 上的低精度

`torch.set_float32_matmul_precision` 控制 `float32` 矩阵乘允许的中间精度：`highest` 用完整 `float32`；`high` 在存在快速算法时可用 TensorFloat32 或「两个 bf16 之和」的分解；`medium` 在存在 bf16 快速算法时直接用 bfloat16 算中间结果。它影响 `matmul`/`mm`/`bmm` 等，不影响 `float64`。

本机 CPU-only build（512×512 `float32`，4 线程）实测三档结果逐位相同：

```python
torch.manual_seed(0)
ma, mb = torch.randn(512, 512), torch.randn(512, 512)
reference = None
for mode in ("highest", "high", "medium"):
    torch.set_float32_matmul_precision(mode)
    out = ma @ mb
    if reference is None:
        reference = out
    print(f"{mode:7s} get={torch.get_float32_matmul_precision():7s} "
          f"equal_to_highest={torch.equal(out, reference)} "
          f"max_abs_diff={(out - reference).abs().max().item():.3e}")
torch.set_float32_matmul_precision("highest")
```

```text
highest get=highest equal_to_highest=True max_abs_diff=0.000e+00
high    get=high    equal_to_highest=True max_abs_diff=0.000e+00
medium  get=medium  equal_to_highest=True max_abs_diff=0.000e+00
```

结论只覆盖**这个 CPU build / 后端 / shape**：三档没有数值差异；不能据此说其他 CPU 或 CUDA 上无差异。需要验证就在目标机器上跑同样的逐位比较；CUDA 行为见 Ch 20 / 21。

CPU 上更直接的低精度问题是 `float16` 矩阵乘不加速，反而更慢。本机一次示例计时（256×256，4 线程，2 次 warmup、5 次中位数，仅作示例，受机器负载影响）：

```text
float32 median=   0.20 ms dtype=torch.float32
float16 median=  27.88 ms dtype=torch.float16
```

差距来自 CPU 没有原生 fp16 矩阵乘指令，PyTorch 走转换/仿真路径。**不要把 GPU 上的 `.half()` 习惯直接搬到 CPU**；CPU 训练/推理想省内存，优先考虑 `bfloat16`（若后端支持）或保持 `float32`，并通过 Ch 19 / 21 的实测决定。

## cast 的入口：`to` / `float` / `half` / `bfloat16`

`Tensor.to(dtype)` 是通用形式；`float()` / `double()` / `half()` / `bfloat16()` / `int()` / `bool()` 是常用快捷方式。实测（`05_01_dtype_promotion.py`）：

```text
x.to(float64): torch.float64
x.float(): torch.float32 same object: True
x.half(): torch.float16 x.bfloat16(): torch.bfloat16
x.half() is x: False
```

源张量是 `float32` 时，`.float()` 与 `.to(torch.float32)` 发现 dtype 未变，直接返回同一个 Python 对象（零拷贝）；`.half()` / `.double()` 改变 dtype，返回新张量。所有转换都返回张量，不会原地修改 `x`。

## 对比与取舍

| dtype | 存储 | 范围 / 精度 | 适用 | 主要代价 |
|---|---|---|---|---|
| `float32` | 4 B | ±3.4e38，约 7 位十进制 | 默认训练、绝大多数 CPU 计算 | 内存是 fp16 的 2 倍 |
| `float64` | 8 B | ±1.8e308，约 16 位 | 数值验证、梯度检查、科学计算 | 内存和带宽翻倍，CPU 通常更慢 |
| `float16` | 2 B | ±65504，约 3 位十进制 | GPU 混合精度前向、推理 | 容易上溢/下溢，CPU 无加速 |
| `bfloat16` | 2 B | ±3.39e38，约 2 位十进制 | GPU 训练、动态范围大 | 精度粗，需要 fp32 累加 |
| `float8_*` | 1 B | 最大 448 / 57344 | 量化推理/训练（配合 scaling） | CPU 无算术 kernel，需硬件支持 |
| `int64` | 8 B | ±9.22e18 | 索引、token id、计数 | 溢出静默回绕；除法返回 f32 |
| `int32` | 4 B | ±2.15e9 | 紧凑整数、部分索引 | 同上；`int8`/`int16` 不能做索引 |
| `bool` | 1 B | True/False | mask、条件 | `+`/`*` 是逻辑运算，不是算术 |

## 踩雷集锦

1. **以为 `float32 + Python float` 会得到 `float64`。** 实际仍是 `float32`；`float16 + 0.1` 仍是 `float16`，精度不升反降。要双精度就显式 `.double()`，或让两个同 rank 输入都为 `float64`。
2. **把 `torch.arange(3)` 当浮点用。** 默认 `int64`；`a / b` 得到 `float32`，`a // b` 仍是 `int64` 且负数向下取整（`-7 // 2 == -4`）。需要浮点在创建处写 `dtype=torch.float32`。
3. **忽略整数静默回绕。** `int8(127) + 1 == -128`、`uint8(255) + 1 == 0`、`int64(max) + 1` 变最小负数；只有从 Python 字面量构造越界值才可能 `ValueError: Overflow when unpacking long long`。
4. **把 bool 当 0/1 做加法。** bool 张量上 `True + True` 是 `True`（逻辑或），不是 `2`。计数用 `mask.sum()` 或 `.to(torch.int64)`。
5. **在 CPU 上把模型转 `half()` 期待加速。** 本机 256×256 矩阵乘从约 0.2 ms 变成约 28 ms（示例计时）。低精度收益要在目标设备上实测。
6. **被 `set_default_dtype` 全局污染。** 某段代码改成 `float64` 后忘了恢复，后面的 `torch.ones`、`torch.tensor([0.1])` 全变双精度，显存翻倍、kernel 变慢。
7. **用 `==` 比较浮点。** `s32.item() == 0.3` 为 `False`；应使用 `torch.testing.assert_close` 或显式容差。

## 进阶：再往深一层

### cast 的语义：截断、回绕与舍入

- **浮点 → 整数**：向零截断（`1.9 → 1`，`-1.9 → -1`），不是四舍五入；先 `torch.round(x)` 再 `.to(torch.int64)` 才能四舍五入。超出范围时按位回绕（`300 → int8 → 44`，`130 → -126`）。
- **整数 → 较小整数**：模 `2^bits` 截断，不报错。
- **浮点 → 较窄浮点**：就近舍入；`0.1 → float16 = 0.0999755859375`，`500 → float8_e4m3fn = 448.0`（`fn` 类型对超范围输入饱和而不是 `inf`）。
- **`Tensor.to` 可同时改 device 和 dtype**：`x.to(device="cpu", dtype=torch.float64)`；设备部分见 Ch 07。

### 舍入误差如何进入反向传播

前向 `float16` 舍入会让 loss 曲面出现台阶；反向梯度累加若也用 `float16`，容易在 `sum` 上溢出/下溢。`autocast` 会让 `matmul`、`conv` 走低精度，而把 `softmax`、loss、`sum` 留在 `float32`（Ch 21）。本章只讲表达层 dtype；何时升精度、何时用 `bfloat16`，要结合 Ch 18 的梯度健康检查与 Ch 21 的混合精度策略判断。

### 非确定性来自哪里

即使 dtype 相同，浮点加法结合顺序不同也会改变最后几位：CPU 多线程归约、不同 BLAS 后端、CUDA 原子加都可能让两次运行不完全逐位一致。`float32_matmul_precision` 是其中一个开关，不是唯一来源；需要 bitwise 复现时看 `torch.use_deterministic_algorithms` 与 Ch 18 / 20。

## 动手练习

1. 在 `05_01_dtype_promotion.py` 中补充 `torch.result_type` 对 `(float16 2D, float64 0D)`、`(int64 1D, float16 0D)` 的测试，并与实际 `+` 的结果 dtype 对照。
2. 构造 `torch.tensor([127], dtype=torch.int8)` 与 `torch.tensor([1], dtype=torch.int8)`，分别用 `+`、`.to(torch.int16) + 1`、`.long() + 1` 计算，观察回绕发生在哪一步；再试 `torch.tensor([300]).to(torch.int8)`。
3. 用 `torch.finfo` 打印 `float16`、`bfloat16`、`float32` 的 `eps`，验证 `1.0 + eps` 在对应 dtype 下是否真的变成下一个可表示数。
4. 运行 `05_02_numerics.py` 两次，抄下 `fp16 vs fp32` 的计时并注明条件；再把形状改成 `512×512`，比较倍率是否稳定。
5. 写一段 6 行脚本，把 `set_default_dtype(torch.float64)` 放进 `try/finally`，确认中途抛异常时默认 dtype 也能恢复。

## 本章重点整理

- dtype = 类别（bool → 整数 → 浮点 → 复数）+ 宽度 + 参与身份（n 维 / 0 维 / Python 标量）。
- `promote_types` 只看 dtype；`result_type` 按 `dimResult`、`zeroResult`、`wrappedResult` 合并，**n 维张量在同类别内压过 0 维张量和标量**，只有类别可以升级。
- `torch.tensor` 的 Python 整数默认 `int64`，浮点默认 `float32`；`arange` 默认 `int64`；空列表默认 `float32`。
- 整数运算静默回绕；bool 的 `+`/`*` 是逻辑运算；`/` 返回浮点，`//` 向下取整。
- `float16` 最大 65504，溢出成 `inf`；`bfloat16` 范围大但尾数只有 7 位；低精度必须在目标设备上实测，CPU 上 fp16 矩阵乘明显更慢。
- `set_default_dtype` 与 `float32_matmul_precision` 都是进程级全局状态，实验和库代码要显式管理。
- `.item()` 把单元素张量转成 Python 标量，会丢失「这是 fp32 运算」的上下文；比较浮点用容差。

## 自我检核

- [ ] 不看笔记，能解释为什么 `float16` 张量加 Python `0.1` 后仍是 `float16`，以及两个 0 维张量相加为什么会升级到 `float64`。
- [ ] 能写出 `promote_types(int64, float16)`、`promote_types(float16, bfloat16)`、`promote_types(bool, uint8)` 的结果并说出理由。
- [ ] 能预测 `torch.tensor([7, -7]) // 2` 与 `torch.tensor([7, -7]) / 2` 的 dtype 和值。
- [ ] 能说出整数回绕与浮点溢出的区别：哪一个静默取模，哪一个产生 `inf`/`nan`。
- [ ] 知道在 CPU 上把模型转成 `float16` 为什么不一定是优化，以及下一步该查哪一章。
- [ ] 能解释 `set_default_dtype` 为什么可能让调用方精度悄悄改变，以及如何在库中避免。

## 延伸阅读

- **[torch.result_type — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/stable/generated/torch.result_type.html)**
  - **读哪里**：开头的规则说明和示例，重点看「zero-dim tensor / scalar」部分。
  - **能学到什么 / 关联**：本章 `result_type` 的官方依据；与 `aten/src/ATen/native/TypeProperties.cpp` 的 `update_result_type_state` 对照可验证三层合并逻辑。

- **[torch.promote_types — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/stable/generated/torch.promote_types.html)**
  - **读哪里**：整页示例与「cannot promote」说明。
  - **能学到什么 / 关联**：补全同类别宽度与跨类别组合的边界，适合作为写 dtype 断言时的速查表。

- **[Type Info — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/stable/type_info.html)**
  - **读哪里**：`torch.finfo` 与 `torch.iinfo` 的字段含义（`eps`、`smallest_normal`、`resolution`、`bits`）。
  - **能学到什么 / 关联**：本章用 `finfo`/`iinfo` 判断溢出和精度；文档解释每个字段的数学定义，做数值误差分析时会反复查。

- **[PyTorch Notes — Numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)**
  - **读哪里**：开头关于浮点表示、舍入与 `float32` 矩阵乘的段落，以及 matmul precision 的说明。
  - **能学到什么 / 关联**：把本章的 `0.1 + 0.2` 和 matmul precision 放进完整数值误差框架，为 Ch 18 复现性与 Ch 21 混合精度铺垫。

- **[torch.set_float32_matmul_precision — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html)**
  - **读哪里**：`highest` / `high` / `medium` 的准确定义和适用设备。
  - **能学到什么 / 关联**：本章实测 CPU 上三档逐位相同，文档说明差异主要面向 CUDA/TF32；读它避免把「CPU 无差异」误推成「所有设备无差异」。

下一章回到内存布局：为什么 `transpose` 之后 `.view(-1)` 会失败、`reshape` 什么时候偷偷拷贝、`channels_last` 又为什么会改变卷积的访问模式。

→ [Ch 06 内存布局：view / reshape / contiguous 与 storage 共享](./06-memory-layout-views-and-contiguity.md)
