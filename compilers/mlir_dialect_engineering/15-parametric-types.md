# Ch 15 — 参数化类型与属性设计

> **目标**：把 `!qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>` 拆成四个互不相同的工程问题：**参数是什么**（key）、**怎么 hash/比较**、**怎么打印与解析**、**谁来校验**。读完你要能自己设计一个带 3–5 个参数的 type，并且能说清楚每个参数如果放错位置（比如用 `double` 而不是 `FloatAttr`）会在哪一步坏掉。
>
> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，`TREE=/home/ubuntu/llvm/trees/pr-ctpop`，LLVM/MLIR `24.0.0git`，assertions ON。实验在 `/tmp/mlir-de-w5/q/`。`qtx` 参考实现已可 out-of-tree 构建，本章用 `QTX=/tmp/qtx-build/bin/qtx-opt`（2026-11-26 构建）；`quant` 的对照实验仍用 `$BIN/mlir-opt`。参考实现仍在演进，源码行号以当前树为准。
>
> **前置**：Ch 5（Type/Attribute storage）、Ch 6（properties 与 bytecode）、Ch 9（ODS）。如果你还没读过 `StorageUniquer` 的 `getOrCreate` 路径，先回去补：本章默认你知道「同一个 type 在 context 里只有一个实例」。

## 为什么需要这个

把量化参数放进类型，看起来只是一个语法选择，实际是把四份契约一次性签掉：

1. **hash/equality 契约**：两个 type 什么时候相等？相等意味着 CSE、类型转换、函数签名匹配都会认为它们可以互换。
2. **printer/parser 契约**：打印出来的文本必须能重新解析成同一个 type（round-trip），否则 bytecode 之外的文本 IR 不可靠。
3. **verifier 契约**：什么样的参数组合是非法的？非法组合必须在**构造时**被拒绝，而不是等到某个 pass 用到它才崩。
4. **storage 生命周期契约**：参数里的 `ArrayRef`、`Attribute`、`double` 谁拥有、活多久、能不能被修改。

`Type` 在 MLIR 里是不可变、唯一化（uniqued）、context 拥有的对象（Ch 5）。这四条契约不是「最好有」，而是这个对象模型强加给你的。少签一条，症状会在很远的地方出现：hash 不 contract → 等价类型重复创建、内存缓慢增长；printer 不保真 → `mlir-opt` round-trip 测试随机失败；verifier 缺失 → 下游 `clamp` 边界算错；storage 生命周期错 → 悬垂 `ArrayRef` 或 use-after-free。

`quant` 与 `qtx` 是两种实现路线，正好对照：

| | `quant` | `qtx` |
|---|---|---|
| 实现方式 | 手写 `TypeStorage`（`QuantTypes.h` + `TypeDetail.h`；本树没有 `QuantTypes.td`） | ODS `TypeDef`（`QtxTypes.td`） |
| 参数 | `flags, storageType, expressedType, scale(double), zeroPoint, storageMin, storageMax` | `shape, storageType, scale(FloatAttr), zeroPoint(IntegerAttr)` |
| parser/printer | 手写（`TypeParser.cpp`） | ODS 生成 `parse`/`print` 骨架 + 手写 custom format |
| bytecode | 手写编码（`QuantDialectBytecode.td`） | 尚未实现（v0.2） |
| verifier | `verifyInvariants`（`QuantTypes.cpp:301`） | ODS `genVerifyDecl` + `QTensorType::verify` |

两条路线都能上 upstream，但成本分布完全不同：手写路线给你 bytecode 编码的自由度，也让你自己承担 parser 的全部分支；ODS 路线让 hash/equality 自动正确，代价是参数类型必须是 ODS 认识的（`Attribute`、`Type`、`ArrayRef<T>`）。

## 先建立直觉

一个参数化 type 就是一枚**带结构的钥匙**：

```text
!qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
              └─┬──┘  └─┬─┘  └──────┬──────┘  └──┬──┘
               shape  storage      scale          zp
                 │       │            │             │
                 └───────┴────────────┴─────────────┘
                        这四个值构成 KeyTy
                        hash(KeyTy) 决定 bucket
                        KeyTy == KeyTy 决定是否复用同一个实例
```

由此得到三条设计直觉：

- **参数越少越好**。每多一个参数，hash 组合、printer 语法、verifier 规则、bytecode 字段各多一份。`qtx` 只有 4 个，是因为它刻意放弃了 per-channel 与 storage bounds。
- **每个参数必须改变可观察行为**。`shape` 改变运算合法性；`storageType` 改变值域与 clamp 边界；`scale/zp` 改变数值映射。反过来，`qtx` 没把 `rounding mode` 放进类型，因为它是**单次转换**的属性，不是值的属性——同一个量化值可以来自不同 rounding，值本身不携带这个历史。
- **能用一个 `Attribute` 表达的参数，不要用裸 C++ 标量**。`FloatAttr` 自带类型（`f32`/`f64`）、自带打印、自带唯一化；`double` 什么都没有。这条直觉在第 3 节会用一个真实缺口证明。

## 底层机制

### 3.1 storage、uniquing 与 hash：`KeyTy` 才是真正的类型定义

`quant` 的 `UniformQuantizedTypeStorage`（`mlir/lib/Dialect/Quant/IR/TypeDetail.h:96`）把「类型的定义」写成一个扁平的 key：

```cpp
struct UniformQuantizedTypeStorage : public QuantizedTypeStorage {
  struct KeyTy {
    KeyTy(unsigned flags, Type storageType, Type expressedType, double scale,
          int64_t zeroPoint, int64_t storageTypeMin, int64_t storageTypeMax)
    ...
    unsigned flags;
    Type storageType;
    Type expressedType;
    double scale;
    int64_t zeroPoint;
    int64_t storageTypeMin;
    int64_t storageTypeMax;
```

相等与 hash 分别在 `TypeDetail.h:120` 和 `:132`：

```cpp
    static bool genericIsEqual(const T &lhs, const U &rhs) {
      return lhs.flags == rhs.flags && lhs.storageType == rhs.storageType &&
             lhs.expressedType == rhs.expressedType && lhs.scale == rhs.scale &&
             lhs.zeroPoint == rhs.zeroPoint &&
             lhs.storageTypeMin == rhs.storageTypeMin &&
             lhs.storageTypeMax == rhs.storageTypeMax;
    }
    unsigned getHashValue() const {
      int64_t scaleBits = llvm::bit_cast<int64_t>(scale);
      return llvm::hash_combine(flags, storageType, expressedType, scaleBits,
                                zeroPoint, storageTypeMin, storageTypeMax);
    }
```

这里有三个必须理解的细节：

**(a) hash 与 equality 必须一致（contract）**。hash 用 `bit_cast<int64_t>(scale)`，equality 用 `scale == other.scale`。对 `double` 来说这两者并不完全同构：`+0.0 == -0.0` 为真，但 `bit_cast` 得到 `0` 与 `INT64_MIN`，hash 不同。于是两个「相等」的 key 落进不同 bucket，uniquing 失效，同一语义的类型被创建两次。`quant` 在这里没炸，是因为 verifier 把 `scale <= 0` 全部拒了（`QuantTypes.cpp:324` 的 range 检查把 `-0.0` 也拒掉），属于「靠上游规则掩盖了 hash 的缺陷」。**自己写 type 时，正确做法是 hash 与 equality 用同一个表示**：要么都用 bit 表示，要么都用数值比较。

**(b) `double` 作为 key 无法表达「f32 还是 f64」**。`!quant.uniform<i8:f32, 0.5>` 与 `!quant.uniform<i8:f64, 0.5>` 的 key 只差 `expressedType`，scale 本身是同一个 `double`。于是 `0.1 : f32` 与 `0.1 : f64` 在类型里都存成同一个 double，打印时也只按 double 的默认格式输出（`printQuantParams` 里就是一句 `out << scale;`，`TypeParser.cpp:574`），`expressedType` 只影响 verifier 的 scale 范围检查，不影响存储精度。这在 quant 是合理的简化；但如果你想表达「scale 必须是 f32 的精确值」，就必须像 qtx 一样用 `FloatAttr` 把类型一起存进 key。

**(c) `ArrayRef` 参数必须拷贝进 storage 的 allocator**。`qtx` 的 shape 是 `ArrayRefParameter<"int64_t">`（`qtx/include/qtx/IR/QtxTypes.td:46`），ODS 生成的 storage 构造函数会把数据复制进 `TypeStorageAllocator`，所以 `parse` 里的 `SmallVector<int64_t, 4> shape` 可以安全离开作用域。手写 storage 时如果只存 `ArrayRef`，那是指向栈的悬垂指针——这类 bug 在 assertions 构建里通常表现为随机的 shape 错乱。

`qtx` 走 ODS 路线，key 由 `let parameters = (ins ArrayRefParameter<"int64_t">:$shape, "::mlir::Type":$storageType, "::mlir::FloatAttr":$scale, "::mlir::IntegerAttr":$zeroPoint)` 自动生成，hash/equality 由 TableGen 生成，天然一致。实测 `.td` 能被 `mlir-tblgen` 正确消费：

```bash
cd /home/ubuntu/Learning-with-Claude/compilers/mlir_dialect_engineering/qtx/include/qtx/IR
$BIN/mlir-tblgen -gen-typedef-defs QtxTypes.td -I $TREE/mlir/include -I . \
  -o /tmp/mlir-de-w5/q/QtxTypes.h.inc
```

生成的构造函数签名（`/tmp/mlir-de-w5/q/QtxTypes.h.inc:85`）：

```text
QTensorType QTensorType::getChecked(::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError, ::mlir::MLIRContext *context, ::llvm::ArrayRef<int64_t> shape, ::mlir::Type storageType, ::mlir::FloatAttr scale, ::mlir::IntegerAttr zeroPoint) {
  return Base::getChecked(emitError, context, std::move(shape), std::move(storageType), std::move(scale), std::move(zeroPoint));
```

注意两件事：参数顺序与 `.td` 完全一致；`getChecked` 一定带 `emitError` 回调——**没有 error 回调就没有诊断位置**，这也是为什么 parser 必须用 `getChecked` 而不是 `get`。

### 3.2 参数顺序：读起来像什么，决定了语法像什么

`qtx` 的顺序是 `shape, storageType, scale, zeroPoint`。理由只有一个：让文本语法与 `tensor` 同构。

```mlir
!qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
tensor<2x4xi8>          // 前两段"看起来"一样
```

`quant` 的顺序是 `storageType, expressedType, scale, zp, min, max`，理由不同：storage 决定 signedness（flags 不在语法里，由 `i8` vs `u8` 推导），所以必须先读 storage 才知道后面数值的合法范围。参数顺序不是审美，它决定了：

- parser 能不能「读完一个参数就知道下一个该是什么」；
- `get()` 调用点的可读性（`QTensorType::get(shape, storage, scale, zp)` vs `(storage, shape, ...)`）；
- bytecode 字段顺序（一旦发布就不能改）。

改参数顺序 = 改 bytecode = breaking change。`qtx` 在 v0.1 就把顺序定死，正是为了避免 Ch 14 说的「不可逆决定」被推迟。

### 3.3 printer/parser：歧义是在语法里长出来的

`quant` 的语法有三层可选结构：storage 可带 `<min:max>`、expressed type 必选、scale 后可跟 `:zeroPoint`、per-axis 还要 `:axis` 或 `:{...}`。parser 只能一个个 `parseOptionalColon` 试（`mlir/lib/Dialect/Quant/IR/TypeParser.cpp:379`）：

```cpp
  // Optionally parse quantized dimension for per-axis or sub-channel
  // quantization.
  if (succeeded(parser.parseOptionalColon())) {
    if (succeeded(parser.parseOptionalLBrace())) {
      isSubChannel = true;
```

打印端对应地做了「省略默认值」的优化（`TypeParser.cpp:572`）：

```cpp
static void printQuantParams(double scale, int64_t zeroPoint,
...
  if (zeroPoint != 0) {
    out << ":" << zeroPoint;
```

于是产生了下面这个**实测**的 round-trip 现象：

```bash
$BIN/mlir-opt /tmp/mlir-de-w5/q/zp0.mlir
```

```text
module {
  func.func @a(%arg0: !quant.uniform<i8:f32, 5.000000e-01>) -> !quant.uniform<i8:f32, 5.000000e-01> {
    return %arg0 : !quant.uniform<i8:f32, 5.000000e-01>
  }
  func.func @b(%arg0: !quant.uniform<i8:f32, 5.000000e-01>) -> !quant.uniform<i8:f32, 5.000000e-01> {
    return %arg0 : !quant.uniform<i8:f32, 5.000000e-01>
  }
}
```

输入里 `@a` 写的是 `0.5:0`，`@b` 写的是 `5.0e-1`，输出完全一致。**语义没丢，作者意图丢了**。这带来两个工程后果：

1. 文本 diff 不能用来判断「qparams 改没改」——`0.5:0` 改成 `0.5` 是零 diff。
2. 任何依赖文本形式的 golden test 都必须打印后再比较，不能直接比较源文件。

`qtx` 选择了相反的极端：scale 与 zp **都强制带类型**（`0.5 : f32`、`0 : i32`）。好处是：

- 不存在「这个数字是 scale 还是 zp」的歧义（分隔符只有逗号）；
- `f32`/`f64` 混用在 parse 期就能被 verifier 拒绝；
- printer 不需要省略规则，round-trip 保真。

代价是啰嗦，以及 parser 要多写一个 `parseAttribute`（`qtx/lib/IR/QtxTypes.cpp:66` 起的 `QTensorType::parse` 就是这么做的：`parseDimensionList` → `parseType` → 两个 `parseAttribute`）。

实测 qtx 的规范化行为（节选，省略 `module {` 外壳）：

```bash
$QTX /tmp/mlir-de-w5/q/q1.mlir
```

```text
module {
  func.func @f(%arg0: !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> {
    return %arg0 : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  }
}
```

输入写的是 `0.5 : f32`，输出是 `5.000000e-01 : f32`：**数值被规范化，类型后缀被保留**。这与 `quant` 打印 `0.5:0` 时连 `:0` 一起丢掉形成对照——qtx 的 `0 : i32` 一定出现，因为它是类型的第四个必需参数，printer（`qtx/lib/IR/QtxTypes.cpp:104` 的 `QTensorType::print`）没有省略逻辑。

一个真实的 parse 期错误，来自 storage 位置的类型检查：

```text
bad_stor.mlir:1:33: error: illegal storage type prefix
func.func @f(%a: !quant.uniform<f32:f32, 0.5>) -> !quant.uniform<f32:f32, 0.5> { return %a : !quant.uniform<f32:f32, 0.5> }
```

注意它是 **prefix** 错误——parser 在读到 `f32` 的第一个字符时就知道「storage 只能是 i/u/…」，而不是等到整段 parse 完再报类型不匹配。这就是「语法层面尽早拒绝」的价值：错误位置更准。

### 3.4 verifier：类型参数必须自洽

先看 `qtx` 的 `verify`（`qtx/lib/IR/QtxTypes.cpp:116`），它是本章的正面样本，逐条对应 spec 的「合法性规则」：

```cpp
LogicalResult QTensorType::verify(
    function_ref<InFlightDiagnostic()> emitError, ArrayRef<int64_t> shape,
    Type storageType, FloatAttr scale, IntegerAttr zeroPoint) {
  for (int64_t dim : shape) {
    if (dim < 0)
      return emitError() << "qtensor dimensions must be static and "
                            "non-negative, got " << dim;
  }
  auto intType = dyn_cast<IntegerType>(storageType);
  if (!intType)
    return emitError() << "storage element type must be an integer type, got "
                       << storageType;
  ...
  if (!scale.getType().isF32())
    return emitError() << "scale must be an f32 value, got " << scale.getType();
  double scaleValue = scale.getValueAsDouble();
  if (!std::isfinite(scaleValue) || scaleValue <= 0.0)
    ...
  if (!zeroPoint.getType().isInteger(32))
    ...
  auto [minValue, maxValue] = getStorageValueRange(intType);
  int64_t zeroPointValue = zeroPoint.getInt();
  if (zeroPointValue < minValue || zeroPointValue > maxValue)
    return emitError() << "zero point " << zeroPointValue
                       << " is out of range for storage type " << intType
                       << " (expected [" << minValue << ", " << maxValue << "])";
```

四个设计点值得抄：

1. **顺序**：先查 shape（最便宜、最常见），再查 storage，再查 scale，最后查 zp（需要 storage 才能算范围）。verifier 的报错顺序就是用户的调试顺序。
2. **`std::isfinite` 而不是 `> 0`**：`NaN > 0` 是 false，`NaN <= 0` 也是 false，只写 `scaleValue <= 0` 会放行 NaN。这是浮点 verifier 的经典坑。
3. **zp 范围用 storage 类型算**：`getStorageValueRange` 用 `IntegerType::isUnsigned()` 分流。无符号返回 `[0, 2^width-1]`；signed/signless 走 `[-(1<<(width-1)), (1<<(width-1))-1]`（`qtx/lib/IR/QtxTypes.cpp:37`–`:49`），于是 `si8` 的 zp 范围是 `[-128, 127]`，`ui8` 是 `[0, 255]`。
4. **校验发生在构造时**：`getChecked` → `verify` → 失败则返回空 type，parser 直接把诊断打到源码位置。

现在看 `quant` 的对应实现（`mlir/lib/Dialect/Quant/IR/QuantTypes.cpp:301`）：

```cpp
LogicalResult UniformQuantizedType::verifyInvariants(
    function_ref<InFlightDiagnostic()> emitError, unsigned flags,
    Type storageType, Type expressedType, double scale, int64_t zeroPoint,
    int64_t storageTypeMin, int64_t storageTypeMax) {
  if (failed(QuantizedType::verifyInvariants(...)))
    return failure();
  if (!expressedType)
    return emitError() << "uniform quantization requires expressed type";
  if (!llvm::isa<FloatType>(expressedType))
    return emitError() << "expressed type must be floating point";
  double minScale = getMinScale(expressedType);
  double maxScale = getMaxScale(expressedType);
  if (scale < minScale || scale > maxScale)
    return emitError() << "scale out of expressed type range [" << minScale
                       << ", " << maxScale << "]";
  return success();
}
```

它检查 storage 位宽（`mlir/include/mlir/Dialect/Quant/IR/QuantTypes.h:57` 的 `MaxStorageBits = 32`）、storage min/max、expressed 必须是浮点、scale 在浮点范围内。**但它不检查 `zeroPoint` 是否落在 storage 范围内**。实测三个「本应被拒」的输入：

```bash
$BIN/mlir-opt /tmp/mlir-de-w5/q/bad_zp2.mlir     # !quant.uniform<i8:f32, 0.5:300>
$BIN/mlir-opt /tmp/mlir-de-w5/q/bad_zp3.mlir     # !quant.uniform<i8<0:7>:f32, 0.5:-1>
$BIN/mlir-opt /tmp/mlir-de-w5/q/bad_zp.mlir      # !quant.uniform<i8<-4:3>:f32, 0.5:5>
```

```text
module {
  func.func @f(%arg0: !quant.uniform<i8:f32, 5.000000e-01:300>) -> !quant.uniform<i8:f32, 5.000000e-01:300> {
    return %arg0 : !quant.uniform<i8:f32, 5.000000e-01:300>
  }
}
```

`i8` 的 zp 是 `300`、`<0:7>` 的 zp 是 `-1`、`<-4:3>` 的 zp 是 `5`，全部通过。这不是笔误：`zeroPoint` 只被存进 key 和打印，没有任何范围校验。后果在 lowering 才出现——`quant.qcast` 的文档语义是 `clamp(stored, storageMin, storageMax)`，如果 zp 在范围外，clamp 的输入整体偏移，结果静默错位。

这就是本章最重要的结论：**类型参数的自洽性必须由 verifier 保证，不能指望「用户不会这么写」**。`qtx` 的 spec 把「zp 必须在 storage 范围内」写成硬规则，实现里也真的检查了；对照 `quant` 的缺口，你就能理解为什么 Ch 14 的评审清单里「verifier 契约」要单列一项。

对照之下，`qtx` 的 verifier 在 `qtx-opt` 里实测，每条负控都拿到预期诊断：

```bash
$QTX /tmp/mlir-de-w5/q/v_dyn2.mlir    # ?x4xsi8
$QTX /tmp/mlir-de-w5/q/v_scale0.mlir  # 0.0 : f32
$QTX /tmp/mlir-de-w5/q/v_scale64.mlir # 0.5 : f64
$QTX /tmp/mlir-de-w5/q/v_zp.mlir      # 200 : i32
$QTX /tmp/mlir-de-w5/q/v_stor.mlir    # 2x4xf32
```

```text
v_dyn2.mlir:1:31: error: expected static shape
v_scale0.mlir:1:23: error: scale must be finite and strictly positive, got 0.000000e+00
v_scale64.mlir:1:23: error: scale must be an f32 value, got 'f64'
v_zp.mlir:1:23: error: zero point 200 is out of range for storage type 'si8' (expected [-128, 127])
v_stor.mlir:1:23: error: storage element type must be an integer type, got 'f32'
```

第一行值得单独说：动态 shape 是 **parser** 拒的（`qtx/lib/IR/QtxTypes.cpp:71` 的 `parseDimensionList(shape, /*allowDynamic=*/false, ...)`），根本走不到 `verify`；verifier 里的 `dim < 0` 是第二道防线，防的是走 `getChecked` 的 C++ builder 直接构造负维度。两层检查各管一条入口，这也是 3.4 后面说的「覆盖构造路径」。

顺带一个 parse 期的对比：`quant` 的 scale 范围检查是**在 parser 里**做的（`TypeParser.cpp:173` 的 `isScaleInExpressedTypeRange`，被 `parseQuantParams` 调用），而 `qtx` 放在 `verify` 里。两种都可以，区别是：parser 检查更早、错误位置更准；verifier 通过 `getChecked` 覆盖 parser 与 C++ builder 两条路径。但裸 `QTensorType::get` 不触发 verifier——只有 `getChecked` 会——所以自建类型时必须用 `getChecked`，否则 verifier 也拦不住。`qtx` 选后者，是为了让 parser 和 C++ builder 共用同一套规则。

### 3.5 属性：`EnumAttr` 与 `StringAttr`/`I32Attr` 的差别不是风格

`qtx.round` 定义为 `EnumAttr`（`qtx/include/qtx/IR/QtxDialect.td:66`）：

```tablegen
def Qtx_RoundMode : I32EnumAttr<
    "RoundMode",
    "rounding mode applied when converting real values to stored values",
    [
      I32EnumAttrCase<"NearestEven", 0, "nearest_even">,
      I32EnumAttrCase<"TowardZero", 1, "toward_zero">
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::mlir::qtx";
}

def Qtx_RoundAttr : EnumAttr<Qtx_Dialect, Qtx_RoundMode, "round">;
```

`EnumAttr` 的默认 assembly format 是 `` `<` $value `>` ``（`mlir/include/mlir/IR/EnumAttr.td:575`），所以语法是 `#qtx.round<nearest_even>`。它生成的三个东西，是 `StringAttr`/`I32Attr` 都给不了的：

```bash
$BIN/mlir-tblgen -gen-enum-defs QtxDialect.td -I $TREE/mlir/include -I . \
  -o /tmp/mlir-de-w5/q/QtxEnums.cpp.inc
sed -n '15,32p' /tmp/mlir-de-w5/q/QtxEnums.cpp.inc
```

```text
::llvm::StringRef stringifyRoundMode(RoundMode val) {
  switch (val) {
    case RoundMode::NearestEven: return "nearest_even";
    case RoundMode::TowardZero: return "toward_zero";
  }
  return "";
}

::std::optional<RoundMode> symbolizeRoundMode(::llvm::StringRef str) {
  return ::llvm::StringSwitch<::std::optional<RoundMode>>(str)
      .Case("nearest_even", RoundMode::NearestEven)
      .Case("toward_zero", RoundMode::TowardZero)
      .Default(::std::nullopt);
}
```

对比三种写法：

| 写法 | parse 期校验 | C++ 侧类型 | 拼写错误何时暴露 | 能否枚举 |
|---|---|---|---|---|
| `StringAttr` | 无 | `StringRef` | 运行到 lowering 才炸 | 不能 |
| `I32Attr` | 只能查范围 | `int64_t` | 永远不炸，静默走错分支 | 不能 |
| `EnumAttr` | `symbolize` 失败即报错 | `enum class RoundMode` | parse 期 | 能，且可 stringify |

`EnumAttr` 的代价很小：多一个 `.td` 定义、生成的 `#qtx.round<...>` 语法比 `"nearest_even"` 长一点。收益是「错误拼写不能进 IR」，这条在方言里值回票价。

另一个细节：`genSpecializedAttr = 0`（`QtxDialect.td:73`）表示不要额外生成 `Qtx_RoundModeAttr` 类，只保留 `EnumAttr`。这是为了减少生成物；如果你需要 `Attr` 级别的自定义方法，就设成 1。

默认值用 `DefaultValuedOptionalAttr`（`QtxDialect.td:83`）：

```tablegen
def Qtx_DefaultRound
    : DefaultValuedOptionalAttr<Qtx_RoundAttr,
                                "::mlir::qtx::RoundMode::NearestEven">;
```

效果有两面：IR 里可以不写 `round`，accessor 永远返回 `NearestEven` 而不是 null；printer 是否省略则取决于打印路径。`qtx` 用声明式 `attr-dict` + properties，等于默认值的 attr 会被省略——实测显式写 `nearest_even` 被丢掉，`toward_zero` 被保留（节选，省略 `module {` 与结尾 `}`）：

```bash
$QTX /tmp/mlir-de-w5/q/round.mlir
```

```text
  func.func @d(%arg0: tensor<2x4xf32>) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> {
    %0 = qtx.quantize %arg0 : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
    return %0 : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  }
  func.func @t(%arg0: tensor<2x4xf32>) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> {
    %0 = qtx.quantize %arg0 {round = #qtx.round<toward_zero>} : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
    return %0 : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  }
```

再用 `--mlir-print-op-generic` 看同一份 IR：被 custom printer 省略的默认值其实仍在 op 上：

```bash
$QTX /tmp/mlir-de-w5/q/round.mlir --mlir-print-op-generic
```

```text
    %1 = "qtx.quantize"(%arg1) <{round = #qtx.round<nearest_even>}> : (tensor<2x4xf32>) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
```

`@d` 的 `round` 是 parser 按 `DefaultValuedOptionalAttr` 填进去的，不是「没有这个属性」；省略只发生在打印层。顺带澄清一个常见误解：**generic/custom 是 op 的两套打印形式，type 没有第二套 generic 语法**——实测 `$BIN/mlir-opt /tmp/mlir-de-w5/q/qcast.mlir --mlir-print-op-generic` 得到 `%0 = "quant.qcast"(%arg0) : (tensor<2x4xf32>) -> tensor<2x4x!quant.uniform<i8:f32, 5.000000e-01>>`，结果类型仍是 `!quant.uniform<...>`。于是「没写 `round`」与「显式写 `nearest_even`」在文本上不可区分——和 15.3 里 `quant` 省略 `:0` 是同一类 trade-off。但这不是 `DefaultValuedOptionalAttr` 的普遍保证：手写 printer 可以保留显式默认值。实测 `tosa.conv2d` 的 `local_bound(false)`（输入 `/tmp/mlir-de-w5/q/lb2.mlir`；同样来自 `DefaultValuedOptionalAttr<BoolAttr, "false">`，`TosaOps.td:229`）原样打印：

```text
    %0 = tosa.conv2d %arg0, %arg1, %arg2, %arg3, %arg4 pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(f32) local_bound(false) : (...)
```

所以**不能把「attr 是否出现在文本里」当作语义判据**：`DefaultValuedOptionalAttr` 只规定「parser 可以省略 + accessor 有默认值」，省略与否由该 op 的 printer 决定。做文本等价比较前必须规范化。

### 3.6 storage 生命周期：谁拥有参数

一张表说清 `qtx` 四个参数的归属：

| 参数 | 类型 | 谁拥有 | 注意 |
|---|---|---|---|
| `shape` | `ArrayRef<int64_t>` | `TypeStorageAllocator`（拷贝） | 传入的 vector 可以销毁 |
| `storageType` | `mlir::Type` | `MLIRContext` | 句柄，引用计数 |
| `scale` | `FloatAttr` | `MLIRContext` | 已 uniqued；类型信息（f32）在 attr 里 |
| `zeroPoint` | `IntegerAttr` | `MLIRContext` | 已 uniqued；宽度信息在 attr 里 |

由此推出两条实践：`Type` 与 `Attribute` 参数**不要**在 storage 里存裸指针或 `const&`；`ArrayRef` 参数**必须**走 ODS 的 `ArrayRefParameter` 或手写拷贝，不能直接存 `ArrayRef` 字段。

### 3.7 再对照一个：`memref` 的参数设计

`memref` 是 builtin 类型里参数最复杂的（`BaseMemRefType`），它的参数列表在 `mlir/include/mlir/IR/BuiltinTypes.td:990`：

```tablegen
  let parameters = (ins
    ArrayRefParameter<"int64_t">:$shape,
    "Type":$elementType,
    "MemRefLayoutAttrInterface":$layout,
    "Attribute":$memorySpace
  );
```

四个参数分别回答四个问题：多大（shape）、装什么（elem）、怎么算地址（layout）、在哪块内存（space）。注意 `layout` 是**接口**（`MemRefLayoutAttrInterface`）而不是具体类型，`memorySpace` 是**任意 Attribute**——这是「参数类型尽量抽象」的示范：builtin 不可能预知所有 layout 实现。

实测一次带 layout 与 memory space 的 parse：

```bash
$BIN/mlir-opt /tmp/mlir-de-w5/q/mem.mlir
```

```text
module {
  func.func @m(%arg0: memref<2x4xf32, strided<[4, 1]>, 3>) -> memref<2x4xf32, strided<[4, 1]>, 3> {
    return %arg0 : memref<2x4xf32, strided<[4, 1]>, 3>
  }
}
```

输入写的是 `strided<[4, 1], offset: 0>`，输出变成 `strided<[4, 1]>`：**offset 0 是默认值，printer 省略**。这与 15.3 的 `:0` 省略是同一个设计习惯，区别是 `memref` 的 layout 本身是 attr，规范化发生在 layout attr 的 printer 里，而不是 type 的 printer 里。

对 `qtx` 的启示很直接：`qtx.qtensor` **故意只有 4 个参数**，因为它是值类型——没有 layout、没有 stride、没有 address space。spec 原话是「它没有 layout、没有 address space、没有 stride」。这不是偷懒，而是**把「值」与「存放方式」分开**：一旦 `qtensor` 带上 stride，它就变成了内存类型，必须和 `memref` 抢同一块生态位，还要处理 bufferization 的所有权问题（Ch 22）。`memref` 的 4 个参数是它作为内存类型必须付的代价；`qtensor` 的 4 个参数是它作为值类型必须付的另一种代价。

## v0.1 的类型转换约束：`qtensor → tensor<SxE>` 丢了什么

`qtx` v0.1 的降级约定是 `!qtx.qtensor<SxE, s, z> → tensor<SxE>`。这是一次**有意的信息擦除**，丢掉的东西必须逐项列清：

| 丢失项 | 后果 | 谁来补 | 可接受的理由 |
|---|---|---|---|
| `scale` | 存储整数无法还原实数 | lowering 把 `scale` 物化成 `arith.constant`，喂给 `linalg.generic` 的 `arith.mulf` | qparams 在 lowering 时是编译期常量，本来就要变成常量 |
| `zeroPoint` | 同上 | 物化成 `arith.constant`，`subi` | 同上 |
| 饱和/回绕语义 | `tensor` 无法表达「这个加法会 wrap」 | op 语义在 `linalg` 里显式写成 `arith.addi`（wrap 是 `addi` 的默认） | `addi` 本身就是二进制补码回绕 |
| rounding 方式 | `tensor` 上没有 | `linalg` 里按 `round` attr 选择 `math.roundeven` / `math.trunc` | 转换时已决定 |
| 「这是量化值」的类型级标记 | 无法再做 qtx 专属优化 | 无 | 降级后不再需要 qtx 语义 |

为什么可接受？因为 **verifier 已经保证了 qparams 的一致性**：同一类型内的所有值共享同一组 `(scale, zp)`，所以「物化成常量」不是猜测，而是定义。反过来，如果 qparams 是 operand（`tosa.rescale` 风格），降级时就不能物化，必须把 operand 一路传下去——这正是 15.3 说的 ownership 差异在 conversion 阶段的体现。

一个真实世界的对照实验：`quant` 的 `-strip-func-quant-types` 做的正是同样的擦除，而且**擦得更彻底**（连常量都不补）：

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

函数边界上 qparams 消失，调用方必须自己知道 scale。`qtx` 的 v0.1 之所以「可接受」，是因为擦除发生在**已经 lower 到 linalg 之后**，常量已经显式存在 IR 里；而 `strip-func-quant-types` 是在**边界上**擦除，信息去了 IR 之外。两者的差别不是「丢不丢」，而是「丢在哪个阶段、还能不能从 IR 里找回来」。

## 踩雷集锦

**1. hash 与 equality 不一致。** `quant` 用 `bit_cast<int64_t>(scale)` 做 hash、用 `scale == other.scale` 做相等（`TypeDetail.h:132` / `:120`）。对 `+0.0/-0.0` 二者不同构；它靠 verifier 拒绝非正 scale 掩盖了这个洞。自己写 type 时，任何「浮点进 key」的决定都要先问：hash 和 equality 用的是同一个表示吗？

**2. 只在 parser 里校验，忘了 C++ builder 路径。** `quant` 的 scale 范围检查在 `TypeParser.cpp:199`（`isScaleInExpressedTypeRange`），但 `UniformQuantizedType::get()` 不校验。于是「文本 IR 合法」与「C++ 构造合法」是两套规则，下游 pass 自己造类型时可能造出 parser 永远不允许的值。`qtx` 把检查放在 `verify`：parser 与 C++ builder 只要都走 `getChecked`，就共用同一套规则；裸 `get` 仍然绕过校验。

**3. verifier 漏掉一个参数就会静默错。** `!quant.uniform<i8:f32, 0.5:300>` 实测通过 parse 与 verify，`clamp` 边界却按 `[-128,127]` 算，zp=300 让整个值域偏移。**负控测试必须逐个参数枚举非法值**（Ch 25 的 `verify-diagnostics` 就是干这个的）。

**4. 用 `StringAttr` 存枚举，拼写错误活到 lowering。** `{round = "nearest-even"}`（多一个连字符）在 parse 期完全合法，直到某个 lowering 用 `StringSwitch` 匹配失败才炸，而且错误信息是「未支持的 rounding mode」，不是「第 2 行拼错了」。`EnumAttr` 把错误提前到 parse。

**5. 改参数顺序当成无害重构。** 参数顺序进了 `get()` 签名、printer 语法、bytecode 字段顺序。`quant` 的 bytecode 编码在 `QuantDialectBytecode.td` 里逐字段写死（`UniformQuantizedType` 在 `:64`），顺序一变旧 bytecode 全废。任何「顺手调整参数顺序」的 PR 都必须当作 breaking change 走 Ch 29 的流程。

**6. 用 `double` 存 scale，却在 printer 里按 `f32` 打印。** `quant` 的 `!quant.uniform<i8:f32, 0.1>` 打印成 `1.000000e-01`，重新解析得到同一个 double——看起来没问题；但如果原始 scale 是 f32 的 `0.1f`（= 0.100000001490116…），打印成 6 位有效数字后 round-trip 回来的 double 已经不是原值。类型相等性依赖的是 double 的精确值，不是打印文本，所以「打印再解析」得到的类型可能与原类型**不相等**。`qtx` 用 `FloatAttr` 保存 `f32` 语义，打印与比较都以 `f32` 为准，避开了这个陷阱。

## 对比与取舍

| 决策 | 选项 A | 选项 B | 什么时候选 B |
|---|---|---|---|
| 实现路线 | 手写 `TypeStorage`（`quant`） | ODS `TypeDef`（`qtx`） | 需要自定义 bytecode 编码、或参数需要非 ODS 类型 |
| scale 表示 | 裸 `double` | `FloatAttr` | 需要保留 f32/f64 语义、或希望 attr 级打印 |
| zp 校验 | 不校验（`quant` 现状） | 按 storage 范围校验（`qtx`） | 下游会按 zp 做 clamp / 偏移计算 |
| 默认值 | 打印机省略（`quant` 的 `:0`、`qtx.round`） | 总是打印 | 文本 diff / golden test 是主要验证手段 |
| 枚举 attr | `StringAttr` / `I32Attr` | `EnumAttr` | 取值集合有限且拼写错误代价高 |
| shape 位置 | 在类型里（`qtensor`） | 在外层 `tensor`（`quant`） | 需要类型被其他方言直接消费 |

## 动手练习

1. 用 `mlir-tblgen -gen-typedef-defs` 给 `qtx` 再加一个类型 `!qtx.qtensor_axis<shape, storage, axis, scales, zps>`，只写 `.td`，确认能生成；然后列出你要新增的 verifier 规则（≥5 条）。
2. 跑 `zp0.mlir` 实验，把 `@b` 的 `5.0e-1` 换成 `0.500000001`，观察打印结果，并解释为什么它和 `0.5` 是不同类型（用 `TypeDetail.h:132` 的 hash 逻辑论证）。
3. 构造一个「NaN scale」的 `UniformQuantizedType`：读 `verifyInvariants` 的代码，说明为什么 `scale < minScale || scale > maxScale` 放行 NaN，并写出修正后的条件。
4. 给 `qtx.round` 增加第三个值 `stochastic`，观察需要改哪些文件、生成的 `symbolizeRoundMode` 变成什么样；如果已有 bytecode，哪个字段会受影响？
5. 把 `Qtx_RoundAttr` 换成 `StringAttr` 重写一遍 spec，列出所有会从「parse 期错误」退化成「运行期静默错误」的场景。

## 本章重点整理

- 参数化 type 的四个契约：hash/equality 一致、printer/parser round-trip、verifier 覆盖全部构造路径、storage 生命周期清晰。
- `KeyTy` 就是类型定义；hash 与 equality 必须用同一个表示（浮点尤其危险）。
- `ArrayRef` 参数必须拷贝进 `TypeStorageAllocator`；`Type`/`Attribute` 参数是 context 拥有的句柄。
- printer 省略默认值 = 语义保真但作者意图丢失；golden test 必须比较打印结果而非源文件。
- verifier 要逐参数校验，并且用 `isfinite` 这类防御写法；`quant` 不校验 zp 是一个真实可复现的缺口。
- `EnumAttr` 把「拼写错误」从运行期提前到 parse 期，代价只是一个 `.td` 定义。
- `qtensor → tensor` 丢掉的是 qparams 与语义标签，可接受的前提是「在 lower 之后、常量已物化」。

## 自我检核

- [ ] 我能解释为什么 `+0.0` 与 `-0.0` 会让 hash/equality 不一致，以及怎么修。
- [ ] 我知道 `getChecked` 与 `get` 的区别，以及为什么 parser 必须用前者。
- [ ] 我能说出 `FloatAttr` 相对 `double` 多提供了哪两样东西（类型信息、稳定打印），并各举一个后果。
- [ ] 我能复现 `!quant.uniform<i8:f32, 0.5:300>` 通过验证的实验，并解释它在下游会造成什么错误。
- [ ] 我能比较 `StringAttr`/`I32Attr`/`EnumAttr` 在「错误暴露时机」上的差别，并给出选择理由。
- [ ] 我能列出 `qtensor → tensor` 丢掉的五项信息，并说明每一项由谁补回。

## 延伸阅读

- **`mlir/lib/Dialect/Quant/IR/TypeDetail.h`（本树，96–159 行）**：手写 `TypeStorage` 的完整样本，重点看 `KeyTy`、`genericIsEqual`、`getHashValue` 三者的关系。
- **`mlir/lib/Dialect/Quant/IR/TypeParser.cpp`（本树）**：手写 parser/printer 的分支结构，重点读 `parseUniformType`（338 行）与 `printQuantParams`（572 行），理解「可选参数」如何变成语法歧义。
- **`mlir/include/mlir/IR/EnumAttr.td`（本树，546 行起）**：`EnumAttr` 的定义与默认 assembly format，是理解 `#qtx.round<...>` 语法的源头。
- **[MLIR Defining Dialects — Type Definitions](https://mlir.llvm.org/docs/DefiningDialects/)**：ODS `TypeDef` 的官方说明，对照 `QtxTypes.td` 读生成物。
- **`mlir/lib/Dialect/Quant/IR/QuantDialectBytecode.cpp`（本树）**：自定义类型如何进 bytecode；Ch 6 讲过格式，这里看真实实现。
- **[MLIR Bytecode Format](https://mlir.llvm.org/docs/BytecodeFormat/)**：类型编码的版本语义，解释为什么「参数顺序」一旦发布就不能改。

→ 下一章：[Ch 16 — 副作用、别名与内存语义建模](./16-effects-and-aliasing.md)
