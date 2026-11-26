# Ch 11 — assemblyFormat 与自定义 parser/printer

> **目标**：能判断一段语法该用声明式 format、`custom<...>`，还是彻底手写；读懂 format 生成的 parser/printer；知道往返测试应该断言什么、错误位置从哪来。
>
> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`/home/ubuntu/llvm/builds/pr-ctpop/bin`，LLVM/MLIR `24.0.0git`。实验目录 `/tmp/mlir-de-w3/`，沿用前两章的 `test.td` 与插件。
>
> **前置**：Ch 9 的 properties 模型、Ch 10 的 `genParser`/`genPrinter`。

## 11.1 为什么需要声明式 format

手写 `parse`/`print` 的成本不在“写”，在“对称”：

- parse 里每个 `parseOptionalKeyword` 都要在 print 里有对应的 `if`；
- 可选组的判定条件（属性是否存在、region 是否为空、variadic 是否为空）必须两边一致；
- 类型解析要区分“打印出来”与“从约束推导”，否则往返后类型漂移；
- 错误位置要在正确的 token 上，否则负控测试只能匹配消息、不能匹配列号。

`assemblyFormat` 把这些约束变成一份声明，tblgen 同时生成 parser 和 printer，对称性由构造保证。但它不是万能语法：一旦语法需要“看值决定形状”（例如一个关键字映射到多个属性组合、列表需要自定义分隔语义），声明式就表达不了，必须退回 C++。

判断标准可以压成一句：**语法能否在“只看 token 流 + ODS 变量”的前提下无歧义解析？** 能，用 format；不能，用 `custom<...>`；连 `custom` 的参数映射都不够，整个 `parse`/`print` 手写。

## 11.2 底层机制：从字符串到两个函数

`assemblyFormat` 是一个字符串，处理分三段。

**第一段：解析 format 字符串。** `OpFormatParser`（`mlir/tools/mlir-tblgen/OpFormatGen.cpp:3434`）继承 `FormatParser`（`mlir/tools/mlir-tblgen/FormatGen.h:470`）。解析入口是 `FormatParser::parse`（`FormatGen.cpp:207`），逐元素分派：

```cpp
// mlir/tools/mlir-tblgen/FormatGen.cpp:229-240（节选）
FailureOr<FormatElement *> FormatParser::parseElement(Context ctx) {
  ...
  return parseDirective(ctx);      // 307
  return parseOptionalGroup(ctx);  // 321
```

`parseDirective`（307）识别 `attr-dict`、`type(...)`、`functional-type(...)`、`custom<...>`（402）等；`parseOptionalGroup`（321）处理 `(...)?`。产物是一棵 `FormatElement` 树。

**第二段：生成 parser。** `OperationFormat::genParser`（`OpFormatGen.cpp:1849`）遍历元素树，对每个元素调 `genElementParser`（1893）。可选组在这里变成 `if (::mlir::succeeded(parser.parseOptionalKeyword(...))) { ... }`；类型解析被推迟到 `genParserTypeResolution`（2193），因为有些类型要等所有 operand 解析完才能 resolve。

**第三段：生成 printer。** `genPrinter`（3402）遍历同一棵树。可选组的打印条件是“锚点元素是否存在”（`genOptionalGroupPrinterAnchor`，3052），所以 parse 与 print 共享同一份结构定义。

另一个底层设施是占位符替换。`custom<...>` 的参数最终会变成 C++ 调用，`$_self`、`$_builder` 这类占位符由 `FmtContext` 解析：

```cpp
// mlir/lib/TableGen/Format.cpp:64-69
FmtContext::PHKind FmtContext::getPlaceHolderKind(StringRef str) {
  return StringSwitch<FmtContext::PHKind>(str)
      .Case("_builder", FmtContext::PHKind::Builder)
      .Case("_self", FmtContext::PHKind::Self)
      ...
}
```

`FmtObjectBase::format`（145）负责把字面量与替换结果拼成最终代码。理解这层后，`custom<Foo>($attr)` 为什么能变成 `parseFoo(parser, attr)` 就不再神秘：它只是参数映射 + 文本替换。

## 11.3 语法元素与实测对照

| 元素 | 作用 | 本实验用例 | 生成侧要点 |
|---|---|---|---|
| `$operand` / `$attr` | 打印/解析变量 | `myd.add` 的 `$lhs`、`$rhs` | 变量必须有 ODS 声明；否则 tblgen 报错 |
| `type($x)` | 打印/解析 `$x` 的类型 | `myd.add` 的 `type($result)` | 与 `$x` 绑定，parse 后 `resolveOperands` |
| `attr-dict` | discardable 属性字典 | `myd.add` 的 `{tag = 7 : i32}` | strict 模式下不含 inherent 属性（`Operations.md:760`） |
| `functional-type(a, b)` | 打印成 `(T) -> (U)` | `myd.scale` | 约束同 `type` 指令（`Operations.md:801`） |
| `(...)?` + `^` | 可选组，`^` 标锚点 | `myd.scale` 的 `scale` 因子 | 锚点存在性决定整组 |
| `$region` / `($region^)?` | 打印 `{...}`；可选组锚点是 region 是否为空 | `myd.map` 的 `$body` | region 必须已在 ODS 声明 |
| `custom<Foo>(...)` | 调 `parseFoo`/`printFoo` | `myd.round` 的 mode | 参数映射见 `Operations.md:941-983` |
| `prop-dict` | 打印 properties 键值 | 本实验未用 | `Operations.md:769` 起 |

一个容易忽略的规则：**`attr-dict` 在 strict properties 下只装 discardable 属性**。实测 `myd.add` 带一个自定义属性可以往返：

```mlir
func.func @f(%a: i32, %b: i32) -> i32 {
  %0 = myd.add %a, %b {tag = 7 : i32} : i32
  return %0 : i32
}
```

输出保持 `{tag = 7 : i32}`。但把 inherent 属性塞进 attr-dict 会被 parser 拒绝（见 11.8）。

## 11.4 四个 op，四种 format

`test.td` 里的定义（行号为本文件）：

```tablegen
// test.td:21-27：最基础
def My_AddOp : MyOp<"add", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins I32:$lhs, I32:$rhs);
  let results = (outs I32:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($result)";
  let hasFolder = 1;
}

// test.td:40-47：optional 属性 + functional-type
def My_ScaleOp : MyOp<"scale", [Pure]> {
  let arguments = (ins F32:$input, OptionalAttr<F32Attr>:$factor);
  let results = (outs F32:$result);
  let assemblyFormat = "$input (`scale` $factor^)? attr-dict `:` functional-type($input, $result)";
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

// test.td:50-56：optional/variadic 操作数 + region
def My_MapOp : MyOp<"map", [Pure, NoTerminator, AttrSizedOperandSegments]> {
  let arguments = (ins I32:$input, Optional<I32>:$fallback, Variadic<I32>:$extra);
  let results = (outs I32:$result);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "$input (`fallback` $fallback^ `:` type($fallback))? (`extra` $extra^ `:` type($extra))? attr-dict `:` type($input) $body";
}

// test.td:59-66：custom 指令
def My_RoundOp : MyOp<"round", [Pure]> {
  let arguments = (ins F32:$value, I32Attr:$mode);
  let results = (outs F32:$result);
  let assemblyFormat = "$value `,` custom<RoundMode>($mode) attr-dict `:` type($result)";
  let extraClassDeclaration = [{
    static ::mlir::ParseResult parseRoundMode(::mlir::OpAsmParser &parser,
                                              ::mlir::IntegerAttr &mode);
    static void printRoundMode(::mlir::OpAsmPrinter &printer,
                               ::mlir::Operation *op, ::mlir::IntegerAttr mode);
  }];
}
```

注意 `myd.add` 的 `type($result)`：只写一次类型，parser 用它同时 resolve 两个 operand。这是 format 的隐含约定——同名同类型的 operand 可以共享一个类型。

## 11.5 生成代码：可选组、段大小、custom

### `ScaleOp`：optional group + functional-type

```cpp
// MyOps.cpp.inc:2357（ScaleOp::parse，节选）
inputOperandsLoc = parser.getCurrentLocation();
if (parser.parseOperand(inputRawOperand))
  return ::mlir::failure();
if (::mlir::succeeded(parser.parseOptionalKeyword("scale"))) {
  if (parser.parseCustomAttributeWithFallback(factorAttr, parser.getBuilder().getF32Type()))
    return ::mlir::failure();
  if (factorAttr) result.getOrAddProperties<ScaleOp::Properties>().factor = factorAttr;
}
{
  auto loc = parser.getCurrentLocation();(void)loc;
  if (parser.parseOptionalAttrDict(result.attributes))
    return ::mlir::failure();
  if (result.attributes.get("factor"))
    return parser.emitError(loc, "inherent attribute 'factor' cannot be parsed from attr-dict ...");
}
if (parser.parseColon()) return ::mlir::failure();

::mlir::FunctionType input__result_functionType;
if (parser.parseType(input__result_functionType)) return ::mlir::failure();
inputTypes = input__result_functionType.getInputs();
resultTypes = input__result_functionType.getResults();
```

`functional-type` 被降级成 `FunctionType` 的解析：`(f32) -> f32` 一次读入，再把 inputs/results 分给 operand 与 result。printer 侧（2397）直接调 `printFunctionalType`。

### `MapOp`：segment 大小必须写回

```cpp
// MyOps.cpp.inc:892（MapOp::parse，节选）
if (::mlir::succeeded(parser.parseOptionalKeyword("fallback"))) {
  fallbackOperandsLoc = parser.getCurrentLocation();
  if (::mlir::detail::parseOptionalOperandInto(parser, fallbackOperands)) ...
  if (parser.parseColon()) return ::mlir::failure();
  if (::mlir::detail::parseOptionalTypeInto(parser, fallbackTypes)) ...
}
...
::llvm::copy(::llvm::ArrayRef<int32_t>({1,
    static_cast<int32_t>(fallbackOperands.size()),
    static_cast<int32_t>(extraOperands.size())}),
    result.getOrAddProperties<MapOp::Properties>().operandSegmentSizes.begin());
```

`AttrSizedOperandSegments` 的代价在这里显形：每多一个变长段，就多一个必须在 parse 时准确写回的整数。写错不会立刻报错，会在下一次 `getODSOperands` 时错位。

### `RoundOp`：custom 指令的调用约定

```cpp
// MyOps.cpp.inc:1934（RoundOp::parse，节选）
if (parser.parseComma()) return ::mlir::failure();
{
  auto odsResult = parseRoundMode(parser, modeAttr);
  if (odsResult) return ::mlir::failure();
  result.getOrAddProperties<RoundOp::Properties>().mode = modeAttr;
}
...
// MyOps.cpp.inc:1976（print）
_odsPrinter << getValue();
_odsPrinter << ",";
_odsPrinter << ' ';
printRoundMode(_odsPrinter, *this, getModeAttr());
```

对应实现（`MyDialect.cpp:79`）：

```cpp
ParseResult myd::RoundOp::parseRoundMode(OpAsmParser &parser, IntegerAttr &mode) {
  StringRef keyword;
  SMLoc loc = parser.getCurrentLocation();
  if (parser.parseKeyword(&keyword))
    return failure();
  int32_t value;
  if (keyword == "nearest") value = 0;
  else if (keyword == "trunc") value = 1;
  else return parser.emitError(loc) << "expected 'nearest' or 'trunc'";
  mode = parser.getBuilder().getI32IntegerAttr(value);
  return success();
}
```

参数类型不是随便写的：`I32Attr` 的存储类型是 `IntegerAttr`，所以 parse 收 `IntegerAttr &`，print 收 `IntegerAttr`（`Operations.md:946-983`）。如果写成 `Value`，tblgen 生成的调用会直接编译失败。

## 11.6 往返测试

输入 `/tmp/mlir-de-w3/roundtrip.mlir`（节选）：

```mlir
func.func @pack(%a: i32, %b: i32) -> i32 {
  %0 = myd.pack 2, %a, %b : i32, i32
  return %0 : i32
}
func.func @scale(%x: f32) -> f32 {
  %0 = myd.scale %x scale 0.5 : (f32) -> f32
  %1 = myd.scale %x : (f32) -> f32
  return %0 : f32
}
func.func @map(%x: i32, %y: i32, %z: i32) -> i32 {
  %0 = myd.map %x fallback %y : i32 extra %z : i32 : i32 {
  ^bb0:
  }
  return %0 : i32
}
func.func @round(%x: f32) -> f32 {
  %0 = myd.round %x, nearest : f32
  return %0 : f32
}
```

命令与真实输出（`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`）：

```bash
$BIN/mlir-opt --load-dialect-plugin=./MyDialectPlugin.so roundtrip.mlir
```

```
module {
  func.func @add(%arg0: i32, %arg1: i32) -> i32 {
    %0 = myd.add %arg0, %arg1 : i32
    return %0 : i32
  }
  func.func @pack(%arg0: i32, %arg1: i32) -> i32 {
    %0 = myd.pack 2, %arg0, %arg1 : i32, i32
    return %0 : i32
  }
  func.func @scale(%arg0: f32) -> f32 {
    %0 = myd.scale %arg0 scale 5.000000e-01 : (f32) -> f32
    %1 = myd.scale %arg0 : (f32) -> f32
    return %0 : f32
  }
  func.func @map(%arg0: i32, %arg1: i32, %arg2: i32) -> i32 {
    %0 = myd.map %arg0 fallback %arg1 : i32 extra %arg2 : i32 : i32 {
    }
    return %0 : i32
  }
  func.func @round(%arg0: f32) -> f32 {
    %0 = myd.round %arg0, nearest : f32
    return %0 : f32
  }
}
```

三件事值得记住：

1. **往返稳定不等于文本相同。** `0.5` 变成 `5.000000e-01`，是 `FloatAttr` 的打印格式；语义相同。
2. **显式 block label 不会被打印。** `^bb0:` 在无参数时被省略，输出 `{ }`；空 region 被重新 parse 成 0 个 block。本实验因此把 `body` 从 `SizedRegion<1>` 改成 `AnyRegion`——这不是风格选择，是往返闭合的必要条件（见 11.9 第 4 条的真实失败）。
3. **可选组消失得很干净。** 无 `scale`、无 `fallback` 时，对应文本整体消失，不留空 `()` 或 `:`。

再跑一次输出作为输入（round-trip 的闭包）：

```bash
$BIN/mlir-opt --load-dialect-plugin=./MyDialectPlugin.so roundtrip.mlir > pass1.mlir
$BIN/mlir-opt --load-dialect-plugin=./MyDialectPlugin.so pass1.mlir > pass2.mlir
diff pass1.mlir pass2.mlir
```

本次实测的 `diff` 无输出（退出码 0），说明在这个 format 下 printer 是不动点。注意这是**改掉 `SizedRegion<1>` 之后**的结果；原版本第二次 parse 直接失败，见 11.9。`-mlir-print-op-generic` 可作独立对照：

```
%0 = "myd.pack"(%arg0, %arg1) <{count = 2 : i32}> : (i32, i32) -> i32
```

generic 形式把 properties 放进 `<{...}>`，也证明 `count` 不在 attr-dict。

## 11.7 错误位置从哪来

声明式 parser 的每个 token 位置来自 `parser.getCurrentLocation()`；类型/operand 的 resolve 错误把 loc 传给 `resolveOperands`，所以 caret 指向具体值。

**例 1：操作数类型不匹配。** 输入 `%b: f32` 却写 `: i32`：

```
bad_type.mlir:2:20: error: use of value '%b' expects different type than prior uses: 'i32' vs 'f32'
  %0 = myd.add %a, %b : i32
                   ^
bad_type.mlir:1:25: note: prior use here
func.func @bad(%a: i32, %b: f32) -> i32 {
                        ^
```

这是 `resolveOperands` 的功劳：generate 的 parse 里两个 operand 各自带 `lhsOperandsLoc`/`rhsOperandsLoc`，所以能精确指向 `%b`，而不是 op 开头。

**例 2：缺少类型。** `myd.add %a, %b`：

```
bad_notype.mlir:2:22: error: expected ':'
  %0 = myd.add %a, %b
                     ^
```

caret 在行尾，因为 parser 在期待 `:` 时已消费到 EOL。

**例 3：custom 指令的错误。** `myd.round %x, halfway`：

```
bad_parse.mlir:2:22: error: custom op 'myd.round' expected 'nearest' or 'trunc'
  %0 = myd.round %x, halfway : f32
                     ^
```

位置是 `halfway` 的起点，因为 `parseRoundMode` 在 `parseKeyword` 之前记了 `loc`，并用 `parser.emitError(loc)`。如果你在 custom 里用 `emitError()` 不带 loc，caret 会退化到 op 名，负控测试的列号断言就失效了。

**例 4：inherent 属性进 attr-dict。**

```
inherent.mlir:2:21: error: custom op 'myd.scale' inherent attribute 'factor' cannot be parsed from attr-dict when strict properties in assembly format is enabled
  %0 = myd.scale %x {factor = 1.0 : f32} : (f32) -> f32
                    ^
```

caret 指向 `{`，因为生成代码在 `parseOptionalAttrDict` 之后立刻检查 `result.attributes.get("factor")`，并把 `loc` 取在字典之前。

## 11.8 什么时候必须退回 custom

| 语法特征 | 声明式能否表达 | 建议 |
|---|---|---|
| 固定 token 顺序 + 可选组 | 能 | 全用 format |
| 类型由已有变量推导 | 能（`type($x)`） | 优先 format |
| 关键字与枚举值一一对应 | 能用 EnumAttr 语法，但打印形态受限 | 需要裸关键字时用 `custom<...>` |
| 语法形状依赖属性值（同一位置可能是两种完全不同的结构） | 不能 | 手写 `parse`/`print` |
| 列表需要自定义分隔/嵌套语义 | 不能（`oilist` 只覆盖有限场景） | `custom<...>` 或手写 |
| 需要额外的上下文相关校验（例如关键字必须与类型匹配） | 不能 | custom 里做，或放 verifier |

本实验的 `myd.round` 就是第一种：`I32Attr` 的默认打印是 `0 : i32`，但我们要的是裸关键字 `nearest`。format 无法把整数映射成关键字，`custom<RoundMode>` 正好。

注意 `custom` 不是“绕过 ODS”：变量仍必须声明，类型仍由 ODS 校验；custom 只接管那一段文本。

## 11.9 踩雷集锦

**1）custom 的签名必须匹配变量的存储类型。** 映射规则在 `Operations.md:946-983`：`I32Attr` 的存储类型是 `IntegerAttr`，所以 parse 收 `IntegerAttr &`，不是 `int32_t &`。签名错了，生成的 `parseRoundMode(parser, modeAttr)` 与声明不匹配，编译期就会失败；先查 Ch 9 的 `storageType` 再写签名。

**2）可选组没有锚点。** 把 `($factor)` 写成缺 `^` 的 `($factor)?`，tblgen 直接拒绝（实测）：

```
error: optional group has no anchor element
$input ($factor)? attr-dict `:` type($result)
       ^
```

锚点必须是组内“存在性可判定”的那个变量；`DefaultValuedAttr` 的锚点是“值 != 默认值”。

**3）variadic 后面直接跟属性。** 第 9 章实测过：``$vals `,` $count`` 会把属性当 SSA operand，报

```
error: expected SSA operand
```

修法是调整顺序让定长部分先出现，或把整段交给 custom。

**4）`SizedRegion<1>` 与声明式 printer 不保证往返闭合。** 输入里写 `^bb0:` 是合法的一个空 block，printer 却把它打印成 `{ }`（无参数 block 被省略）：

```mlir
%0 = myd.map %arg0 fallback %arg1 : i32 extra %arg2 : i32 : i32 {
}
```

把这段输出再喂给 `mlir-opt`，真实结果是：

```
pass1.mlir:16:10: error: 'myd.map' op region #0 ('body') failed to verify constraint: region with 1 blocks
```

也就是说：**第一次 parse 成功，print 出来的文本却 parse 不回来**。format 只生成 `parseRegion`/打印 region，block 数量由 ODS 约束决定；两者必须一起设计。需要“至少一个 block”时，应改用 `AnyRegion` + `hasRegionVerifier` 自定义规则，或确保 region 里始终有可打印的内容（block 参数或 terminator）。

**5）把 inherent 属性写进 attr-dict。** 见 11.7 例 4。strict properties 下必须显式绑定或用 `prop-dict`。

**6）以为 print 的文本会原样保留。** `0.5` → `5.000000e-01`、显式 block label 消失、空 attr-dict 消失。往返测试应比较“再 parse 后的 IR”，不是比较字符串。

## 11.10 对比与取舍

| 方案 | 适用 | 代价 | 什么时候别用 |
|---|---|---|---|
| 纯声明式 format | 语法是固定 token 序列 | 无法表达值相关的分支 | 关键字映射、动态结构 |
| `custom<...>` | 局部语法特殊，其余仍可声明 | 要维护 parse/print 对称与错误位置 | 整段语法都特殊（不如手写） |
| 手写 `parse`/`print` | 语法完全自定义 | 全部对称性自己保证 | 能用 format 表达 80% 时 |
| `type($x)` | 类型可共享/推导 | 只覆盖一个变量；buildable 类型会被省略 | 需要把一组类型写成 `(T, U) -> V` 时 |
| `functional-type` | 类型必须成组显式 | inputs/outputs 可以是 variadic，但写法更长 | 单变量且类型可推导时没必要 |
| `attr-dict` | discardable 属性 | 不含 inherent 属性 | 需要让用户写 ODS 属性 |

对 qtx 的直接影响：`qtx.quantize` 的结果类型必须显式（qparams 无法从输入推出），所以不能用 `I32` 这种 buildable 约束，也不能让 format 省略结果类型；`qtx.requantize` 同理。相反，`qtx.add` 三类型相同，可以共享 `type($lhs)`。

## 11.11 动手练习

1. 给 `myd.round` 增加第三个合法值 `away`，只改 C++，不改 format；验证 parse/print 都接受，并写一条负控测试断言 `halfway` 的列号。
2. 把 `myd.scale` 的 `functional-type($input, $result)` 拆成三段：`type($input)`、字面量 `->`、`type($result)`。跑往返，观察输出差异与 parse 是否仍成功。
3. 给 `myd.map` 增加第二个 region，format 用 `($body^)?` 和 `($tail^)?`；构造两种组合，确认空 region 的打印条件。
4. 写一个 `custom<Pair>`，把两个 i32 属性打印成 `a:b`；要求 parse 出错时 caret 指向第一个非法字符。
5. 用 `-mlir-print-op-generic` 对比 `myd.scale` 有/无 `factor` 的 properties 差异，解释为什么 format 里看不到 `factor` 的默认值。

## 本章重点整理

- format 字符串先被 `FormatParser` 解析成元素树（`FormatGen.cpp:207/229/307/321/402`），再分别生成 parser/printer。
- `OpFormatGen.cpp:1849/3402` 是 parse/print 的总入口；可选组的打印由锚点决定（3052）。
- `attr-dict` 在 strict properties 下只含 discardable 属性；inherent 属性必须绑定或用 `prop-dict`。
- `functional-type` 把一组 operand/result 类型打包成 `FunctionType` 解析。
- `AttrSizedOperandSegments` 要求 parse 时写回准确的 segment 大小。
- `custom<Foo>(...)` 的参数类型由 ODS 的 storageType 决定；错误位置要在 custom 里用 `getCurrentLocation` 保留。
- 往返测试比较的是“再 parse 的 IR”，不是文本；浮点属性与空 block label 都会变形。

## 自我检核

- [ ] 能说出 `(...)?` 的锚点规则，并解释 `UnitAttr` 作为锚点时的特殊打印。
- [ ] 能解释 `functional-type` 生成的是 `FunctionType` 解析，而不是两次 `parseType`。
- [ ] 知道 `attr-dict` 与 `prop-dict` 的边界，以及 strict properties 的默认行为。
- [ ] 能写出一个 `custom<...>` 的 parse/print 签名，并说明为什么是这个类型。
- [ ] 能解释 `0.5 → 5.000000e-01` 不是 bug，以及往返测试该怎么写。
- [ ] 能判断一个语法该用 format、custom 还是手写，并说出理由。

## 延伸阅读

- `mlir/docs/DefiningDialects/Operations.md`：先读 755-835（directives），再读 908-1015（variables/custom），最后 1019-1100（optional groups）。本章的规则都能在这里找到出处。
- `mlir/tools/mlir-tblgen/FormatGen.cpp:207`：format 字符串的解析器；看懂 `parseOptionalGroup`（321）就懂可选组。
- `mlir/tools/mlir-tblgen/OpFormatGen.cpp:1849` 与 `3402`：parser/printer 生成总入口；配合 `genCustomDirectiveParser`（1144）读 custom 的参数映射。
- `mlir/lib/TableGen/Format.cpp:26/64/145`：`FmtContext` 与占位符替换，解释 `$_self`/`$_builder`。
- `mlir/test/mlir-tblgen/op-format*.mlir`：官方负控用例，适合抄错误消息的断言方式。

→ 下一章：[Ch 12 — Traits 与 Interfaces](./12-traits-and-interfaces.md)
