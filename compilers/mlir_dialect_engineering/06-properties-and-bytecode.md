# Ch 6 — Properties、discardable 属性与 bytecode

> **目标**：把「属性」这三个容易混为一谈的东西分开：inherent attribute、properties、discardable attribute。读完你要能回答：为什么 MLIR 要在 attribute 之外再加一层 properties、ODS 为此生成了什么、它如何改变 verifier 的入口、以及它为什么让 bytecode 有了版本下限。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（`a7d90aac02d6`），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，`mlir-opt` 报 `LLVM version 24.0.0git`、`Optimized build with assertions`。实验目录 `/tmp/mlir-de-w2/`。
>
> **前置**：Ch 4（Operation 的对象模型与 trailing storage）、Ch 5（`StorageUniquer` 与 attribute uniquing）。

---

## 6.1 为什么需要这个机制

先看一个 24.0.0git 上真实存在的 IR：

```mlir
func.func @f(%a: i32) -> i32 attributes {my_hint = "hello"} {
  %0 = arith.addi %a, %a {tag = 7 : i64} : i32
  return %0 : i32
}
```

用 generic 形式打印（`mlir-opt p2.mlir --mlir-print-op-generic`，实测）：

```text
"builtin.module"() ({
  "func.func"() <{function_type = (i32) -> i32, sym_name = "f"}> ({
  ^bb0(%arg0: i32):
    %0 = "arith.addi"(%arg0, %arg0) <{overflowFlags = #arith.overflow<none>}> {tag = 7 : i64} : (i32, i32) -> i32
    "func.return"(%0) : () -> ()
  }) {my_hint = "hello"} : () -> ()
}) : () -> ()
```

注意输出里有**两种括号**：`<{...}>` 和 `{...}`。`sym_name`、`function_type`、`overflowFlags` 在尖括号里；`my_hint`、`tag` 在花括号里。这不是打印风格差异，而是两类不同存储：

| 东西 | 谁定义 | 存在哪里 | 打印成 |
|---|---|---|---|
| inherent attribute | op 的语义（由 op 定义/ODS 声明） | 24.0 起实际存在 **properties 结构体**里 | `<{...}>`（generic 形式） |
| discardable attribute | 任何 pass/工具临时挂上去的元数据 | `Operation::attrs`（`DictionaryAttr`） | `{...}` |
| properties | op 的 C++ 结构体（`Op::Properties`） | `Operation` 尾部 trailing 存储，按字节内联 | 由 op 的 printer 决定 |

### 三个真实问题

1. **inherent attribute 全塞进 `DictionaryAttr` 太贵。** `func.func` 的 `sym_name`、`function_type`、`arg_attrs`… 每次读都要 `DictionaryAttr::get("sym_name")` 做字符串查找 + `dyn_cast`。MLIR 在 2023 年之后逐步把 inherent attribute 迁到 **typed storage**：结构体字段直接 `prop.sym_name`，零查找。
2. **`DictionaryAttr` 是 uniqued 的。** 改一个字段就要造一个新字典、重新 uniquing。对一个循环里被改十万次的 op 来说这是纯开销。
3. **bytecode 需要知道「哪些字节是语义」。** 如果 inherent 和 discardable 混在一个字典里，序列化后无法区分「这个 `tag` 是 op 语义的一部分，还是 pass 的便签」；升级到新版 properties 编码后，旧 reader 会静默丢掉语义。

于是有了第三层：**properties** —— 一个由 ODS（或手写）定义的、按值存在 `Operation` 尾部的结构体，它是 inherent attribute 的**权威表示**；attribute 字典只是它的一种「可打印/可序列化视图」。

---

## 6.2 底层机制：properties 存在哪里

`Operation` 用 `TrailingObjects` 分配尾部存储，顺序是：`OperandStorage`、`OpProperties`、`BlockOperand`、`Region`、`OpOperand`（`mlir/include/mlir/IR/Operation.h:1145-1156`）。properties 是**内联字节**，不是指针：

```cpp
// mlir/include/mlir/IR/Operation.h:950
int getPropertiesStorageSize() const {
  return ((int)propertiesStorageSize) * 8;
}

// mlir/include/mlir/IR/Operation.h:955
PropertyRef getPropertiesStorage() {
  if (propertiesStorageSize)
    return PropertyRef(name.getOpPropertiesTypeID(),
                       getRawPropertiesStorageUnsafe());
  return {};
}
```

三个不变量：

- **大小在 op 创建时就固定**（`propertiesStorageSize` 存的是「字节数向上取整除以 8」，见 `mlir/lib/IR/Operation.cpp:150-159`）。所以 properties 结构体不能有变长成员；变长内容只能是 `ArrayAttr` / `DenseElementsAttr` 这类 uniqued 句柄。
- **类型由 `TypeID` 校验**。`PropertyRef` 同时带 `TypeID` 和裸指针（`OperationSupport.h:107-126`）；`PropertyRef::as<T>()` 在 assertions 构建里会 assert `TypeID` 匹配（`OperationSupport.h:112-120`），这就是为什么「拿错 op 的 properties 指针」通常会立刻 assert 而不是静默读脏数据。
- **构造/析构必须走 `OperationName` 的虚函数**（`initOpProperties` / `destroyOpProperties`，`Operation.cpp:170`、`Operation.cpp:200`）。`Operation` 自己不知道 `Properties` 是 POD 还是有非平凡析构。

### 调用链：`getProperties`

```
OpState::getProperties()                     OpDefinition.h:2051
  └─ if constexpr (!hasProperties()) return getEmptyProperties();
     else return *getOperation()->getPropertiesStorage().as<Properties*>();
```

`getProperties()` 返回**引用**（`InferredProperties<T>&`），拿到的是尾部存储本身。所以：

```cpp
func::FuncOp f = ...;
f.getProperties().sym_name = builder.getStringAttr("g");  // 直接改，不经过字典
```

注意：这**绕过了 listener**，见 Ch 8 的 `modifyOpInPlace`。直接改 properties 不会通知任何 rewrite listener，在 greedy driver 里这是 UB 级别的错误。

### 调用链：`getPropertiesAsAttribute` / `setPropertiesFromAttribute`

属性的「字典视图」是懒构造的，两条链都经过 `RegisteredOperationName` 的类型擦除层：

```
Operation::getPropertiesAsAttribute()                  Operation.cpp:345
  └─ RegisteredOperationName::getOpPropertiesAsAttribute()   OperationSupport.h:497
       └─ Model<ConcreteOp>::getPropertiesAsAttr(op)          OperationSupport.h:710
            └─ ConcreteOp::getPropertiesAsAttr(ctx, getProperties())   ← ODS 生成
```

```
Operation::setPropertiesFromAttribute(attr, emitError)  Operation.cpp:351
  └─ RegisteredOperationName::setOpPropertiesFromAttribute()  OperationSupport.h:502
       └─ Model<ConcreteOp>::setPropertiesFromAttr(...)        OperationSupport.h:700
            └─ ConcreteOp::setPropertiesFromAttr(prop, attr, emitError)  ← ODS 生成
```

两个分叉值得记住：

- **未注册 op**（`RegisteredOperationName` 为空）走的是「properties 就是一个 `Attribute` 指针」的分支：`Operation.cpp:347` 直接 `*getPropertiesStorage().as<Attribute *>()`。所以 unregistered op 的 properties 本质是「整个字典当一个 attr」，没有类型化字段。
- `getPropertiesAsAttribute` 的注释明确写着 **"This is expensive"**（`Operation.h:978-980`），生成代码也确实是把每个字段 append 进 `NamedAttrList` 再 uniquing 成 `DictionaryAttr`。**不要把它放进热路径**；它存在是为了 generic 打印、generic 解析、bytecode 旧版本兼容，以及给 C API 提供合并视图。

实测一个真实错误：把 `sym_name` 写成整数，generic 解析会走 `setPropertiesFromAttribute`：

```mlir
"func.func"() <{sym_name = 42 : i32, function_type = (i32) -> i32}> ({
^bb0(%a: i32):
  "func.return"(%a) : (i32) -> ()
}) : () -> ()
```

```text
$BIN/mlir-opt badprop.mlir
badprop.mlir:1:1: error: invalid properties {function_type = (i32) -> i32, sym_name = 42 : i32} for op func.func: Invalid attribute `sym_name` in property conversion: 42 : i32
```

「Invalid attribute」这句话来自 `mlir/include/mlir/IR/OperationSupport.h:92` 的 `detail::setAttributeProperty`，是 ODS 为每个字段生成的 setter 共用的模板。这就是 properties 相对字典的**第一个可观测收益**：类型错误在「转成 properties」这一步就被拒绝，而不是留到 verifier。

---

## 6.3 ODS 在 `prop-dict` 之外还生成了什么

先纠正一个常见误解：**`prop-dict` 不是「启用 properties」的开关**。在 24.0.0git 里，ODS 为**每个** op 都生成 properties 结构体；`prop-dict` 只是 assembly format 里的一个**打印/解析指令**，表示「把 properties 当字典打印在这里」。

`func.call` 的 assembly format 就带着它（`mlir/include/mlir/Dialect/Func/IR/FuncOps.td:123-126`）：

```tablegen
let assemblyFormat = [{
  $callee `(` $operands `)` prop-dict attr-dict `:`
  ...
}];
```

对每个 op，`mlir-tblgen` 生成（下面引自本机构建产物 `builds/pr-ctpop/tools/mlir/include/mlir/Dialect/Func/IR/FuncOps.h.inc:457`）：

```cpp
struct Properties {
  using calleeTy = ::mlir::FlatSymbolRefAttr;
  calleeTy callee;
  auto getCallee() const { ... }
  void setCallee(const ::mlir::FlatSymbolRefAttr &propValue) { ... }
  ...
  bool operator==(const Properties &rhs) const { ... }
};
```

以及 5 个钩子（行号来自同一 `.cpp.inc`）：

| 生成物 | 作用 | 证据 |
|---|---|---|
| `Properties` 结构体 | 字段 + getter/setter + `operator==` | `FuncOps.h.inc:457` |
| `getPropertiesAsAttr(ctx, prop)` | 逐字段 append 成 `DictionaryAttr` | `FuncOps.cpp.inc:2032` |
| `setPropertiesFromAttr(prop, attr, emitError)` | 逐字段 `setAttributeProperty` | `FuncOps.cpp.inc:1974` |
| `computePropertiesHash(prop)` | `hash_combine` 每个字段 | `FuncOps.cpp.inc:2048` |
| `getInherentAttr(ctx, prop, name)` | 名字→字段的反射式访问 | `FuncOps.cpp.inc:2060` |
| `readProperties` / `writeProperties` | bytecode 原生编解码 | `FuncOps.cpp.inc:*`（见 6.5） |

生成逻辑本体在 `mlir/tools/mlir-tblgen/OpDefinitionsGen.cpp`：`setPropertiesFromAttr` 在 1307 行、`getPropertiesAsAttr` 在 1316 行、`computePropertiesHash` 在 1322 行被注册；`readProperties` 在 1673 行开始生成。

`getInherentAttr` 是**字典语义的唯一入口**。所有「按名字访问 inherent attribute」的旧 API 都被重定向到它：

```cpp
// mlir/lib/IR/Operation.cpp:341
std::optional<Attribute> Operation::getInherentAttr(StringRef name) {
  return getName().getInherentAttr(this, name);
}
```

这就是为什么 `op->getAttr("sym_name")` 在你的代码里还能工作：它在 properties 上做了一次字符串分派，而不是去查字典。

### properties 里也有「不是 attribute」的东西

先破除一个直觉：**ODS 的普通字段仍然是 Attribute 句柄**。`arith.addi` 的 `overflowFlags` 在结构体里是 `arith::IntegerOverflowFlagsAttr`，不是裸枚举（`builds/pr-ctpop/tools/mlir/include/mlir/Dialect/Arith/IR/ArithOps.h.inc:1642-1652`）。所以对绝大多数 op，properties ↔ 属性字典是**无损**的，`getPropertiesAsAttr` 可以原样往返。

真正的原生数据有两处：

1. **`AttrSizedOperandSegments` 的 segment 数组**。生成物是 `std::array<int32_t, N>`，不是 attr：

   ```cpp
   // builds/pr-ctpop/tools/mlir/include/mlir/Dialect/GPU/IR/GPUOps.h.inc:2257-2266
   using operandSegmentSizesTy = std::array<int32_t, 3>;
   operandSegmentSizesTy operandSegmentSizes;
   ::llvm::ArrayRef<int32_t> getOperandSegmentSizes() const { ... }
   ```

   这就是 bytecode 版本 6（`kNativePropertiesODSSegmentSize`）存在的原因：v5 仍然把 segment size 写成 `DenseI32ArrayAttr`，v6 改成 `writeSparseArray(ArrayRef<int32_t>)` 原生编码（`OpDefinitionsGen.cpp:182-212`，`readBytecodeSegmentSizeLegacy` 里写着 `getBytecodeVersion() < /*kNativePropertiesODSSegmentSize=*/6`）。实测 v5 与 v6 读回来的**文本完全一样**，差别只在编码：

   ```text
   $BIN/mlir-opt seg.mlir --emit-bytecode --emit-bytecode-version=5 -o seg5.mlirbc
   $BIN/mlir-opt seg5.mlirbc --mlir-print-op-generic
       "test.attr_sized_operands"(%arg0, %arg0, %arg0, %arg0) <{operandSegmentSizes = array<i32: 0, 2, 1, 1>}> : (i32, i32, i32, i32) -> ()
   ```

2. **手写的 `Property<...>`**。测试方言的 `VersionedProperties` 直接存 `int value1; int value2;`（`mlir/test/lib/Dialect/Test/TestOpsProperties.h:118-127`），`PropertiesWithCustomPrint` 里甚至有 `std::shared_ptr<std::string>`。这类字段必须手写 `readProperties`/`writeProperties`（`TestOps.td` 的 `readFromMlirBytecode`/`writeToMlirBytecode`），也只有它们真正需要 v5 的 properties 段。

---

## 6.4 properties 对 verifier 的影响

这是最容易踩空的一节。verifier 有**两个**入口，verifier 的作者必须知道自己的检查在哪一边：

1. **`verifyInvariantsImpl()`**（ODS 生成）读 `getProperties()` 的字段做类型/数量检查。
2. **`verifyInherentAttrs(opName, NamedAttrList&, emitError)`**（ODS 生成）只在「从属性字典构造 properties」时调用——也就是 generic 解析（`mlir/lib/AsmParser/Parser.cpp:1605`）、未注册 op、C API 建 op 这几条路径。

```cpp
// 生成代码：builds/pr-ctpop/tools/mlir/include/mlir/Dialect/Func/IR/FuncOps.cpp.inc:1250
::llvm::LogicalResult CallOp::verifyInvariantsImpl() {
  auto tblgen_callee = getProperties().callee; (void)tblgen_callee;
  if (!tblgen_callee) return emitOpError("requires attribute 'callee'");
  ...
```

结论：**properties 让「字段缺失」变成了「native 检查」**，但 `verifyInherentAttrs` 这条旧路径不能删——否则手写 generic IR、C API 和旧 bytecode 全都失去类型检查。实测：缺 `function_type` 的 generic IR 报的是 ODS 的必填检查。

```text
$BIN/mlir-opt badprop2.mlir
badprop2.mlir:1:1: error: 'func.func' op requires attribute 'function_type'
```

第三个影响是**性能上的**：`verifyInvariantsImpl` 直接读字段，没有字典查找；`getPropertiesAsAttr` 只在需要打印/序列化时构造。所以 verifier 可以放心逐字段比对，而不必担心 uniquing 抖动。

### properties 对 C API 的影响

C API **没有** properties 专用入口：`mlir-c/IR.h` 里提到 properties 的地方只有打印 flag 的注释和等价性开关（`MLIR_OPERATION_EQUIVALENCE_IGNORE_PROPERTIES`，`mlir/include/mlir-c/IR.h:672-673`）。C 端拿不到 `Properties` 的布局，所以只能通过「属性」这个合并视图间接接触它。

三条真实路径：

```cpp
// 建 op：属性 → properties（mlir/lib/IR/Operation.cpp:39-44）
if (LLVM_UNLIKELY(state.propertiesAttr)) {
  LogicalResult result =
      op->setPropertiesFromAttribute(state.propertiesAttr, /*emitError=*/nullptr);
  assert(result.succeeded() && "invalid properties in op creation");
}
```

- **写**：`mlirOperationCreate`（`mlir/lib/CAPI/IR/IR.cpp:614`）把 `MlirNamedAttribute` 放进 `OperationState.attributes`，最后在 `Operation::create` 里统一转换（上面这段）。注意 `emitError = nullptr` + `assert`：**assertions 构建会炸，release 构建静默成功并把 properties 留在默认值**（后者由 `assert` 被编译掉的语义推出，未单独实测）。
- **按名读**：`mlirOperationGetAttributeByName` → `Operation::getAttr`，而 `getAttr` **先查 inherent（properties）** 再查 discardable（`Operation.h:588-601`）。
- **枚举**：`mlirOperationGetNumAttributes` → `getAttrs()` → `getAttrDictionary()`（`Operation.cpp:292-299`），它会 `populateInherentAttrs` 把 properties **合并**进一个新 `DictionaryAttr`。所以每次枚举都重建一个 uniqued 字典，而且 **C API 无法区分哪个是 inherent、哪个是 discardable**。
- **写单个**：`mlirOperationSetAttributeByName` → `Operation::setAttr`，它按名字判断是不是 inherent，是则 `setInherentAttr`（直接改字段），否则走 discardable（`Operation.h:636-643`）。

结论：C API 看到的是「合并后的属性视图」，语义上够用，但**丢失了 inherent/discardable 的边界**，而且枚举有 uniquing 成本。跨语言封装（Python/JS binding、C API 用户）遇到「属性写进去了但 op 行为不对」时，先确认这个属性名是不是 inherent。

---

## 6.5 bytecode：格式、版本与 properties 的关系

### 先确认真实 flag

网上常见写法 `--bytecode-version` 在 `mlir-opt` 顶层**不存在**。实测：

```text
$BIN/mlir-opt p1.mlir --test-bytecode-roundtrip --bytecode-version=7
mlir-opt: Unknown command line argument '--bytecode-version=7'.  Try: '/home/ubuntu/llvm/builds/pr-ctpop/bin/mlir-opt --help'
mlir-opt: Did you mean '--emit-bytecode-version=7'?
```

正确的是 `--emit-bytecode-version=<value>`。嵌套的 `--bytecode-version=<int>` 只属于 `test-bytecode-lazy-loading` pass（`mlir/test/lib/IR/TestLazyLoading.cpp:84`）。`--help | grep -i bytecode` 的完整输出：

```text
  --elide-resource-data-from-bytecode                        - Elide resources when generating bytecode
  --emit-bytecode                                            - Emit bytecode when generating output
  --emit-bytecode-dialect-version=<dialect=version>          - Use the specified dialect version when generating bytecode (may be repeated for different dialects)
  --emit-bytecode-producer=<string>                          - Use specified producer when generating bytecode output
  --emit-bytecode-version=<value>                            - Use specified bytecode when generating output
      --test-bytecode-roundtrip                              -   Test pass to implement bytecode roundtrip tests.
        --bytecode-version=<int>                             - Specifies the bytecode version to use.
```

### 版本常量

`mlir/include/mlir/Bytecode/Encoding.h:27-55` 定义了版本历史，本树的值是：

```cpp
kMinSupportedVersion = 0,
kDialectVersioning = 1,
kLazyLoading = 2,
kUseListOrdering = 3,
kElideUnknownBlockArgLocation = 4,
kNativePropertiesEncoding = 5,
kNativePropertiesODSSegmentSize = 6,
kVersion = 6,
```

注意 **`Bytecode.h` 不在 `mlir/include/mlir/IR/`**，本树里 bytecode 头文件在 `mlir/include/mlir/Bytecode/`（`BytecodeWriter.h`、`BytecodeReader.h`、`Encoding.h`、`BytecodeImplementation.h`）；实现分在 `mlir/lib/Bytecode/Writer/`（`BytecodeWriter.cpp`、`IRNumbering.cpp`）和 `mlir/lib/Bytecode/Reader/BytecodeReader.cpp`。

### 文件长什么样

```text
$BIN/mlir-opt p2.mlir --emit-bytecode -o p2.mlirbc
$ ls -l p2.mlirbc
-rw-rw-r-- 1 ubuntu ubuntu 293 Nov 26 10:20 p2.mlirbc
$ xxd p2.mlirbc | head -2
00000000: 4d4c ef52 0d4d 4c49 5232 342e 302e 3067  ML.R.MLIR24.0.0g
00000010: 6974 0001 2b07 0307 0303 0707 0303 0909  it..+...........
```

前 4 字节是魔数 `4d 4c ef 52`（`ML\xefR`），第 5 字节 `0d` 是版本号。它是 varint：单字节编码规则是 `(value << 1) | 1`（`BytecodeWriter.cpp:242-250`），所以 `0x0d = 13 = (6<<1)|1`。紧接着是 NUL 结尾的 producer 字符串 `MLIR24.0.0git`。

**文件名会进 bytecode。** 解析时每个 op 都拿到 `file:line:col` 的 location，文件名因此进入 string 段：

```text
$ strings p2.mlirbc | tail -8
func
arith
module
return
addi
p2.mlir
my_hint
hello
```

所以同一段 IR 存成 `a.mlir` 是 292 字节、`p2.mlir` 是 293 字节、`longername.mlir` 是 301 字节（实测）。比较 bytecode 大小或做字节级 diff 前，先把文件名固定住；`--mlir-print-op-generic` 不打印 loc，容易让人以为 location 没被序列化。

`--emit-bytecode-producer` 直接改写这一段（实测）：

```text
$BIN/mlir-opt p1.mlir --emit-bytecode --emit-bytecode-producer=acme-0.1 -o prod.mlirbc
$ xxd prod.mlirbc | head -1
00000000: 4d4c ef52 0d61 636d 652d 302e 3100 012d  ML.R.acme-0.1..-
```

**producer 是给人看的，不参与兼容性判断**。

### 想看编码细节：`-debug-only`

writer 有 `DEBUG_TYPE "mlir-bytecode-writer"`（`BytecodeWriter.cpp:30`）。实测（截取）：

```text
$BIN/mlir-opt p2.mlir --emit-bytecode -o /dev/null -debug-only=mlir-bytecode-writer
[mlir-bytecode-writer BytecodeWriter.cpp:231 1] emitBytes(4b)	bytecode header
[mlir-bytecode-writer BytecodeWriter.cpp:243 1] emitVarInt(6)	bytecode version
[mlir-bytecode-writer BytecodeWriter.cpp:225 1] emitByte(13)	bytecode version
[mlir-bytecode-writer BytecodeWriter.cpp:231 1] emitBytes(13b)	bytecode producer
[mlir-bytecode-writer BytecodeWriter.cpp:225 1] emitByte(0)	null terminator
[mlir-bytecode-writer BytecodeWriter.cpp:243 1] emitVarInt(3)	dialects count
...
[mlir-bytecode-writer BytecodeWriter.cpp:243 1] emitVarInt(0)	op properties ID
[mlir-bytecode-writer BytecodeWriter.cpp:243 1] emitVarInt(3)	properties size
[mlir-bytecode-writer BytecodeWriter.cpp:231 1] emitBytes(4b)	property
```

`emitVarInt(6)` → `emitByte(13)` 就是上一节手算的编码；`op properties ID` 说明这个 op 在 properties 段里有编号。

### 往返

```text
$BIN/mlir-opt p2.mlir > a.txt
$BIN/mlir-opt p2.mlirbc > b.txt
$ diff -u a.txt b.txt ; echo "diff exit=$?"
diff exit=0
```

**文本零差异**。这是 bytecode 的正确性判据：`mlir-opt x.mlir --emit-bytecode | mlir-opt` 必须与 `mlir-opt x.mlir` 完全一致。

### 版本下限：properties 卡住 v4

把同一段 IR 打到 v4（properties 前时代）：

```text
$BIN/mlir-opt prop4.mlir --emit-bytecode --emit-bytecode-version=4 -o /dev/null
prop4.mlir:2:3: error: 'test.with_versioned_properties' op cannot emit bytecode before version 5 without losing operation properties
  "test.with_versioned_properties"() <{prop = {value1 = 1 : i32, value2 = 2 : i32}}> : () -> ()
  ^
```

（这个 op 来自测试方言：`TestOps.td:4409` 的 `TestOpWithVersionedProperties` 用一个自定义 `Property<"VersionedProperties">`，generic 形式下它存成**嵌套字典**：

```text
"test.with_versioned_properties"() <{prop = {value1 = 1 : i32, value2 = 2 : i32}}> : () -> ()
```

而它的自定义反序列化（`mlir/test/lib/Dialect/Test/TestDialect.cpp:159`）期望顶层 `value1`/`value2`，所以「字典 → properties」的往返结果和原对象不等，writer 拒绝降级。值为默认的 `0 | 0` 时两者相等，可以过——这正是 `mlir/test/Bytecode/legacy-properties.mlir` 第三个 split 存在的理由。）

而同样带 properties 的 `arith.addi` 却能降到 v4——因为它所有字段都能表示为 attribute，writer 会先做一次**可逆性检查**：

```cpp
// mlir/lib/Bytecode/Writer/BytecodeWriter.cpp:1010
static bool preservesLegacyProperties(Operation *op, DictionaryAttr attrs) { ... }
// BytecodeWriter.cpp:1074
if (!preservesLegacyProperties(op, attrs))
  return op->emitOpError()
         << "cannot emit bytecode before version "
         << static_cast<int64_t>(bytecode::kNativePropertiesEncoding)
         << " without losing operation properties";
```

代价是文件更大：`p2.mlir` 在 v6 是 **293 字节**，在 v4 是 **328 字节**（`--emit-bytecode-version=4`，实测 `ls -l`）——同一份 properties 被复制进了 attribute 字典。读回来文本仍然相同，但删掉的是「语义 vs 便签」的边界。

### 版本上限：真实错误

```text
$BIN/mlir-opt p2.mlir --emit-bytecode --emit-bytecode-version=7 -o v7.mlirbc
p2.mlir:0:0: error: unsupported version requested 7, must be in range [0, 6]
p2.mlir:0:0: note: see current operation:
"builtin.module"() ({
...
```

越界检查在 `BytecodeWriter.cpp:750-756`。

读端上限更严格，因为 reader 是**向后兼容、向前拒绝**：把真实 v6 文件的版本字节改成 `0x0f`（=7）再喂回去（这一步是对真实产物做单字节修改，命令如下）：

```text
cp p2.mlirbc newer.mlirbc
printf '\x0f' | dd of=newer.mlirbc bs=1 seek=4 count=1 conv=notrunc
$BIN/mlir-opt newer.mlirbc
newer.mlirbc:0:0: error: bytecode version 7 is newer than the current version 6
```

对应 `BytecodeReader.cpp:2037-2039`。下限方向（`version < 0`）在本树**不可达**，因为 `kMinSupportedVersion = 0`；源码里那句 `"is older than the current version ..., and upgrade is not supported"`（`BytecodeReader.cpp:2032-2035`）只在未来把 min 调高后才会出现——不要把它当成「现在能复现的错误」。

---

## 6.6 三个概念怎么选：决策表（对比与取舍）

| 你想存的东西 | 该用 | 理由 | 反例（会发生什么） |
|---|---|---|---|
| op 的语义参数（名字、类型、枚举、模式） | **properties**（ODS 声明即可） | 零查找、可 hash、可 bytecode 原生编码、verifier 直接读 | 塞进 discardable：`getPropertiesAsAttr` 不含它，bytecode v5+ 不会保存，跨工具丢失 |
| 临时调试/统计信息（`my_hint`、`tag`、pass 便签） | **discardable attribute** | 不进 properties，不影响 op 相等性/哈希，工具可自由增删 | 塞进 ODS 参数：每加一个字段就要改 op 定义与 verifier，还会被写进 bytecode |
| 需要成员函数、非 attribute 表示的 C++ 状态 | **手写 `Properties` 结构体** | ODS 只生成 attribute-backed 字段；原生字段要自己写 | 用 `DictionaryAttr` 模拟：拿不到结构体字段，热路径每次字符串查找 |
| 必须能被旧 reader 读（bytecode < 5） | **可表示为 attribute 的 properties** | `preservesLegacyProperties` 会替你检查 | 含原生枚举/不可逆字段：writer 直接报错，见 6.5 |
| 需要在 IR 里「看不见」的缓存（分析结果） | **都不要**，用 Analysis | 属性是 IR 语义的一部分，会被打印、序列化、比较 | 挂 discardable attr 当缓存：`--emit-bytecode` 把它写进文件，变成假的语义 |

判据可以压缩成一句：**它会不会改变 op 的含义？** 会 → properties；只是关于 op 的注记 → discardable；只是编译期缓存 → 两者都不是。

---

## 6.7 踩雷集锦

1. **`--bytecode-version` 不存在。** 24.0.0git 上是 `--emit-bytecode-version`；`--bytecode-version` 只属于 lazy-loading 测试 pass。报错会给你 `Did you mean '--emit-bytecode-version=7'?`，但**退出码是 1，且不会提示正确的作用域**。写脚本时用 `--help-hidden | grep` 先确认。

2. **想降到 v4 却被 properties 挡住。** `cannot emit bytecode before version 5 without losing operation properties`。这不是 bug，是 writer 的**可逆性检查**（`BytecodeWriter.cpp:1074`）。如果你在做兼容性降级，唯一出路是把原生字段改成 attribute-backed，而不是加 flag。

3. **手改版本号的方向决定错误形态。** 把 `0x0d` 改成 `0x0f`（=7）得到 `bytecode version 7 is newer than the current version 6`；改成 `0x09`（=4）则版本检查通过，然后在解析 v6 才有的段时炸在别处（实测）：

   ```text
   v4patch.mlirbc:0:0: error: invalid string index: 11
   v4patch.mlirbc:0:0: note: in bytecode version 4 produced by: MLIR24.0.0git
   ```

   别把「没报版本错」当成「格式兼容」——注意那条 note 会诚实地告诉你「我正按 v4 读」。

4. **`getPropertiesAsAttribute` 放进热路径。** 头文件明说 expensive（`Operation.h:978-980`）；它每次调用都构造 `NamedAttrList` + uniquing `DictionaryAttr`。在 10 万 op 的模块里逐 op 调用会把可观察成本变成「每 op 一次 hash 表写入 + 一个临时字典」（本机未做基准，机制如此）。

5. **直接改 `getProperties()` 的字段。** 编译通过、行为正确、listener 完全不知道。在 `applyPatternsGreedily` 下，driver 的 fingerprint 与工作列表都会失效；这类错误在开了 `MLIR_ENABLE_EXPENSIVE_PATTERN_API_CHECKS` 的构建里会以 `operation finger print changed` 爆出来，默认构建里则是静默的收敛问题（Ch 8.14 有源码位置与开关说明）。正确写法是 `rewriter.modifyOpInPlace(op, [&]{ ... })`。

6. **把 discardable attribute 当 properties 用。** generic 形式里两者长得像（`{tag = 7}` vs `<{overflowFlags = ...}>`），但 bytecode v5+ 只原生编码 properties；discardable 走 attribute 段。用 `--emit-bytecode` 前先想清楚这个字段该不该进文件。

---

## 6.8 动手练习

**练习 6.1（必做）** 构造一个带 3 个 discardable attribute、2 个 inherent 字段的 `arith.addi`，分别用 `--emit-bytecode-version=4` 和默认版本导出，记录文件大小与 `--mlir-print-op-generic` 的差异。解释为什么文本相同而字节不同。

**练习 6.2** 用 `-debug-only=mlir-bytecode-writer` 找到你这段 IR 的 `op properties ID`，说明 properties 段与 IR 段的先后关系（提示：`BytecodeWriter.cpp:1413`）。

**练习 6.3** 写一个 `test.with_versioned_properties` 的最小 IR，先 `--emit-bytecode-version=4` 复现错误，再把它的 properties 改成全默认值（`0 | 0`），观察错误是否消失，并解释 `preservesLegacyProperties` 的判定为什么允许这种情况。

**练习 6.4（进阶）** 用 `mlir-tblgen -gen-op-defs` 为你自己的一个 op 生成 `.cpp.inc`，在生成物里定位 `verifyInherentAttrs`，说明它在什么路径下会被调用，以及为什么不能依赖它做「语义」检查。

---

## 6.9 本章重点整理

- 24.0.0git 里 **inherent attribute 的权威存储是 properties 结构体**；`DictionaryAttr` 只是视图。`<{...}>` 与 `{...}` 的区别就是 properties 与 discardable 的区别。
- properties 内联在 `Operation` 尾部，大小固定，靠 `TypeID` 保类型安全，构造/析构必须经过 `OperationName`。
- `getPropertiesAsAttribute` / `setPropertiesFromAttribute` 是**昂贵**的桥；桥的两端分别是 typed struct 与 uniqued 字典。
- ODS 生成 `Properties`、`getPropertiesAsAttr`、`setPropertiesFromAttr`、`computePropertiesHash`、`getInherentAttr`、`readProperties`/`writeProperties`。`prop-dict` 只是打印指令。
- verifier 有两条入口：`verifyInvariantsImpl`（读字段）与 `verifyInherentAttrs`（从字典重建时检查）。后者覆盖 generic 解析、C API、旧 bytecode。
- bytecode 版本 5 = properties 原生编码，版本 6 = segment size 原生编码；`kVersion = 6`。低于 5 的导出只在 properties 可逆时允许，代价是文件更大。
- reader 向后兼容到 v0、向前拒绝 v7；writer 只接受 `[0, 6]`。

## 6.10 自我检核

- [ ] 我能不看源码说出 `getProperties()` 返回的是引用还是拷贝，以及为什么。
- [ ] 我能解释 `<{sym_name = "f"}>` 与 `{my_hint = "hello"}` 在存储上的差别，而不是「打印风格」。
- [ ] 我知道 `getPropertiesAsAttribute` 为什么被标成 expensive，并能说出两个它必须存在的场景。
- [ ] 我能说出 `verifyInherentAttrs` 的三条调用路径。
- [ ] 我能解释为什么 `arith.addi` 能降级到 v4，而 `test.with_versioned_properties` 不能。
- [ ] 我能写出「什么时候不该用 properties」的两个具体例子。

## 6.11 延伸阅读

- **[MLIR Bytecode Format](https://mlir.llvm.org/docs/BytecodeFormat/)**：读 "Bytecode Version" 与 "Properties Section" 两节；对照本章 `Encoding.h` 的版本常量，确认文档与 24.0.0git 的 `kVersion = 6` 一致。
- **[MLIR Defining Dialects — Properties](https://mlir.llvm.org/docs/DefiningDialects/Operations/#properties)**：读 "Properties" 小节里 `prop-dict` 的语法与「ODS 生成什么」的清单；本章 6.3 是它在 24.0 生成物上的实证。
- **[Discourse: MLIR properties design](https://discourse.llvm.org/t/rfc-properties-for-operations/71234)**：properties 迁移的动机与「为什么 attribute 字典不够」的原始论证；读它能理解 6.1 的三个问题不是事后总结。
- **源码**：`mlir/lib/Bytecode/Writer/BytecodeWriter.cpp` 的 `writeOp`（1042 行起）与 `preservesLegacyProperties`（1010 行）；`mlir/lib/Bytecode/Reader/BytecodeReader.cpp` 的 `parseVersion`（2024 行起）。这两段加起来不到 200 行，是 bytecode 兼容性的全部规则。

→ 下一章：[Ch 7 — Verifier、diagnostics 与错误恢复](./07-verifier-and-diagnostics.md)
