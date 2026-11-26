# Ch 7 — Verifier、diagnostics 与错误恢复

> **目标**：把「IR 不合法」变成一个**可执行的契约**：知道 verifier 在什么时机、以什么顺序、用哪一层代码检查什么；知道每条诊断的 location 从哪来；能把负控测试写成别人跑得通的形式，而不是「我以为它会报错」。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（`a7d90aac02d6`），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，assertions ON。所有诊断文本均为本机实测粘贴。实验目录 `/tmp/mlir-de-w2/`。
>
> **前置**：Ch 4（Operation/Region/Block 的对象模型）、Ch 6（properties 与 `verifyInherentAttrs`）。

---

## 7.1 为什么需要这个机制

一个方言的「规格」有三种落法：

1. 写在文档里 —— 没人执行。
2. 写进 verifier —— 每个构造 IR 的人都被强制检查。
3. 写进测试 —— 只有负控测试能保证 verifier 本身没写错。

MLIR 的 verifier 不是一个可选 pass，而是**解析后自动运行、每个 pass 后自动运行**的强制环节（`mlir/lib/Tools/mlir-opt/MlirOptMain.cpp:202-204`，`--verify-each` 默认 `true`）。这带来两个后果，也是本章的两条主线：

- **顺序是语义的一部分**：先检查 op 自身还是先检查 region，决定了你是拿到一条可读诊断，还是拿到 `report_fatal_error`。
- **诊断是 API**：`emitOpError` 与 `emitError` 的差别、location 精确到哪个字符、note 是否附上 op，都决定了下游工具（LSP、mlir-reduce、负控测试）能不能工作。

先看一条真实的、由 verifier（而不是 parser）产生的诊断：

```text
$BIN/mlir-opt e3.mlir
e3.mlir:2:8: error: block with no terminator, has %0 = "arith.constant"() <{value = 1 : i32}> : () -> i32
  %0 = arith.constant 1 : i32
       ^
e3.mlir:2:8: note: see current operation: %0 = "arith.constant"() <{value = 1 : i32}> : () -> i32
```

注意三件事：错误锚在 `arith.constant` 的**名字**上（列 8，不是行首）；消息里带上了整个 op 的 generic 形式；还有一条 `see current operation` 的 note。这三件事都是代码里显式构造出来的，不是「框架顺手打印」。

---

## 7.2 底层机制：verifier 的遍历与三层顺序

`mlir/lib/IR/Verifier.cpp` 是一个显式的「进入—递归—退出」遍历器，不是递归函数调用栈。核心结构：

```text
verifyOpAndDominance(op)                      Verifier.cpp:89
  ├─ verifyOperation(op)                      Verifier.cpp:412  ← 驱动遍历
  └─ verifyDominanceOfContainedRegions(op)    ← 独立的第二遍，dominance 单独算
```

遍历时每个 op 有两次回调：

```
verifyOnEntrance(op)   Verifier.cpp:272
  1. op 与 location / 结果类型 / 操作数是否来自同一个 MLIRContext
  2. discardable attribute 的 context 检查 + 各 dialect 的 verifyOperationAttribute   (:307)
  3. registeredInfo->verifyInvariants(&op)     ← ODS 约束 + trait + 你的 verify()      (:315)
  4. token 类型的生产者/消费者 trait 检查
  5. 每个 region：Graph region 单块、entry block 无前驱

  ↓ 递归进入 region 内的 block 与 op

verifyOnExit(op)       Verifier.cpp:355
  1. 对每个 IsolatedFromAbove 子 op 并行跑 verifyOpAndDominance  (:367)
  2. registeredInfo->verifyRegionInvariants(&op)  ← trait 的 verifyRegionTrait + 你的 verifyRegions()  (:379)
  3. 未注册 op 的 dialect 允许性检查
```

block 的退出检查在 `verifyOnExit(Block&)`（`Verifier.cpp:252`）：

```cpp
// Verifier.cpp:261-268
if (mayBeValidWithoutTerminator(&block))
  return success();
Operation &terminator = block.back();
if (!terminator.mightHaveTrait<OpTrait::IsTerminator>())
  return block.back().emitError("block with no terminator, has ") << terminator;
```

### 关键推论：`verify()` 一定早于 `verifyRegions()`

`verifyInvariants` 在 entrance，`verifyRegionInvariants` 在 exit，中间夹着整个 region 的递归。所以：

- 你在 `verify()` 里可以安全假设「我的 region 还没被验证过」；
- 你在 `verifyRegions()` 里可以假设「我自己的 ODS 约束和手写 `verify()` 已经通过」。

这条顺序在 24.0 里被一个专门的测试 op 钉住了。`mlir/test/lib/Dialect/Test/TestOpDefs.cpp:1556-1561`：

```cpp
MutableOperandRange
TestCrashingReturnOp::getMutableSuccessorOperands(RegionSuccessor successor) {
  if (!getValid())
    llvm::report_fatal_error("getMutableSuccessorOperands called on unverified "
                             "test.crashing_return");
  return getArgsMutable();
}
```

实测：

```text
$BIN/mlir-opt crashret.mlir        # func.func @f() { test.crashing_return }
crashret.mlir:2:3: error: 'test.crashing_return' op requires 'valid' unit attribute
  test.crashing_return
  ^
```

`test.crashing_return` 不合法时，如果**先**验证 region（`FuncOp::verifyRegions` 会向 terminator 要 successor operands）就会 `report_fatal_error`。我们拿到的是干净诊断，说明 op 的 `verify()` 确实先跑。

同一个文件里还留了迁移记录（`mlir/test/Dialect/Func/invalid.mlir:218-223`）：`func.func` 的返回类型检查从 `verify()` 移到了 `verifyRegions()`，注释原文是「After moving the return-type checks from FuncOp::verify() to FuncOp::verifyRegions() (hasRegionVerifier=1), the terminator is verified first and emits a clean diagnostic instead of crashing.」—— 24.0 上你读 `FuncOps.cpp:321` 看到的 `FuncOp::verifyRegions()` 就是这次迁移的结果。

### 谁调用了 `verifyInvariants`？

```cpp
// mlir/include/mlir/IR/OpDefinition.h:2130
static LogicalResult verifyInvariants(Operation *op) {
  static_assert(hasNoDataMembers(), "Op class shouldn't define new data members");
  return failure(
      failed(op_definition_impl::verifyTraits<Traits<ConcreteType>...>(op)) ||
      failed(cast<ConcreteType>(op).verify()));
}
// OpDefinition.h:2141
static LogicalResult verifyRegionInvariants(Operation *op) {
  return failure(
      failed(op_definition_impl::verifyRegionTraits<Traits<ConcreteType>...>(op)) ||
      failed(cast<ConcreteType>(op).verifyRegions()));
}
```

两个细节：

- **trait 的 verifier 先于你的 `verify()`**，且按 trait 列表顺序执行。ODS 把结构检查包成 `OpInvariants` trait（`OpDefinition.h:435-444`），并把它排在核心 trait 之后，所以「类型/属性/操作数数量」这类检查天然早于手写逻辑。
- `static_assert(hasNoDataMembers())`：op 类是**无状态**的薄壳（`sizeof(Op) == sizeof(Operation*)`）。想在 verify 里缓存什么，只能挂 context 或 analysis。

---

## 7.3 ODS 生成的 verifier 与手写 `verify()` 的分工

ODS 生成的是 `verifyInvariantsImpl()`，内容按声明顺序展开（引自本机构建产物 `builds/pr-ctpop/tools/mlir/include/mlir/Dialect/Func/IR/FuncOps.cpp.inc:1250`）：

```cpp
::llvm::LogicalResult CallOp::verifyInvariantsImpl() {
  auto tblgen_callee = getProperties().callee; (void)tblgen_callee;
  if (!tblgen_callee) return emitOpError("requires attribute 'callee'");
  ...
  if (::mlir::failed(__mlir_ods_local_attr_constraint_FuncOps2(*this, tblgen_callee, "callee")))
    return ::mlir::failure();
  {
    unsigned index = 0; (void)index;
    auto valueGroup0 = getODSOperands(0);
    ...
```

它能做的是**逐字段的局部检查**：必填、attr 类型约束、operand/result 的类型约束、数量、segment 分组。它做不了的是**跨字段关系**，比如：

- `qtx.matmul` 的 `result.scale == lhs.scale * rhs.scale`（带容差）；
- `qtx.quantize` 的输入/输出 shape 相等；
- `scf.for` 的 iter_args 数量与 region 里 `scf.yield` 的操作数数量一致。

这些必须手写。分工可以写成表：

| 检查 | ODS 自动 | 手写 `verify()` | 手写 `verifyRegions()` |
|---|---|---|---|
| 必填属性/类型约束 | ✅ | — | — |
| operand/result 的 `Type` 约束 | ✅ | — | — |
| 两个字段之间的关系（scale、维度） | ❌ | ✅ | — |
| 需要看 region 内部（terminator、yield 数量） | ❌ | ❌ | ✅ |
| 需要遍历 region 但可接受「未验证的子 op」 | ❌ | ❌ | ✅（但注意 7.2 的顺序） |

`hasVerifier = 1` 生成 `verify()` 的声明并要求你实现；`hasRegionVerifier = 1` 生成 `verifyRegions()`。两者都不写时，`OpState` 里有默认实现直接返回 `success()`（`OpDefinition.h:216-217`）。

**判据**：只要你需要的信息在「这个 op 自己的字段和类型」里，就写 `verify()`；一旦需要读 region（哪怕是 region 里最后一个 op 的类型），写 `verifyRegions()`，并且不要在里面假设子 op 已经合法——它们验证过，但你没有义务相信一个坏掉的 terminator 的接口调用不会 crash（这就是 `test.crashing_return` 存在的理由）。

---

## 7.4 diagnostics：location 是唯一的锚

MLIR 的诊断结构是 `Diagnostic` + `DiagnosticEngine`（`mlir/include/mlir/IR/Diagnostics.h:476`）加一组 handler。三个最常用的发射点：

```cpp
// mlir/include/mlir/IR/Diagnostics.h:542
InFlightDiagnostic emitError(Location loc);
InFlightDiagnostic emitError(Location loc, const Twine &message);
```

```cpp
// mlir/lib/IR/Operation.cpp:264
InFlightDiagnostic Operation::emitError(const Twine &message) {
  InFlightDiagnostic diag = mlir::emitError(getLoc(), message);
  if (getContext()->shouldPrintOpOnDiagnostic()) {
    diag.attachNote(getLoc())
        .append("see current operation: ")
        .appendOp(*this, OpPrintingFlags().printGenericOpForm());
  }
  return diag;
}

// mlir/lib/IR/Operation.cpp:664
InFlightDiagnostic Operation::emitOpError(const Twine &message) {
  return emitError() << "'" << getName() << "' op " << message;
}
```

四点必须记住：

1. **`emitOpError` = `emitError` + `'<name>' op ` 前缀**。verifier 里永远用 `emitOpError`：否则一条「operand #1 must be …」在 10 万行的 IR 里无法定位是哪个 op。
2. **op 的 `emitError` 会自动附 `see current operation` note**（受 `--mlir-print-op-on-diagnostic` 控制，默认开）。这就是 7.1 那条 note 的来源；`--mlir-print-op-on-diagnostic=false` 实测能把 note 关掉，只留错误与源码位置。
3. **location 决定 `file:line:col`**。`emitError(loc, ...)` 与 `op->emitError(...)` 的 loc 都是 op 的 `getLoc()`；`UnknownLoc` 会打印成 `loc("-":6:8)` 或 `<unknown>`，负控测试就没法用 `@+1` 锚定。**自造诊断时不要偷懒用 UnknownLoc**。
4. **`attachNote` 是链式的**，可以挂多个 note 指向不同 location——这是「主错误 + 相关位置」的标准做法（实测 e1 的 `prior use here` 就是 parser 挂的 note）。

```text
$BIN/mlir-opt e1.mlir
e1.mlir:2:23: error: use of value '%b' expects different type than prior uses: 'i32' vs 'f32'
  %0 = arith.addi %a, %b : i32
                      ^
e1.mlir:1:33: note: prior use here
func.func @bad_operand(%a: i32, %b: f32) -> i32 {
                                ^
```

（这一条是 parser 期的 SSA 类型冲突，不是 verifier；放在这里是为了展示 note 的锚点可以回跳到定义处。）

---

## 7.5 五条真实诊断，五种失败层

同一份「坏 IR」，会在不同层被拦下。这个分层本身就是排错地图。

**① parser 期：SSA 使用类型冲突**（上面 e1）。

**② verifier 期：op 自身字段的关系**（`func.return` 的 verifier）：

```text
$BIN/mlir-opt e2.mlir
e2.mlir:2:3: error: type of return operand 0 ('i32') doesn't match function result type ('i64') in function @bad_result
  return %a : i32
  ^
e2.mlir:2:3: note: see current operation: "func.return"(%arg0) : (i32) -> ()
```

**③ verifier 期：region 结构**（缺 terminator，7.1 的 e3）。

**④ verifier 期：trait 要求**（`HasParent`）：

```text
$BIN/mlir-opt e4.mlir        # 文件内容只有一行 func.return
e4.mlir:1:1: error: 'func.return' op expects parent op 'func.func'
func.return
^
e4.mlir:1:1: note: see current operation: "func.return"() : () -> ()
```

**⑤ 解析期：未注册方言**（默认拒绝）：

```text
$BIN/mlir-opt e5.mlir        # "foo.bar"() : () -> ()
e5.mlir:1:10: error: operation being parsed with an unregistered dialect. If this is intended, please use -allow-unregistered-dialect with the MLIR tool used
"foo.bar"() : () -> ()
         ^
```

**⑥ 只有 generic 形式才走得到的 ODS 类型约束**。注意 e1 走的是 parser 的 SSA 检查，真正由 verifier 检查 operand 类型的是 generic 形式：

```text
$BIN/mlir-opt e6.mlir        # %0 = "arith.addi"(%a, %b) : (i32, f32) -> i32
e6.mlir:2:8: error: 'arith.addi' op operand #1 must be signless-non-zero-bitwidth-integer-like, but got 'f32'
  %0 = "arith.addi"(%a, %b) : (i32, f32) -> i32
       ^
e6.mlir:2:8: note: see current operation: %0 = "arith.addi"(%arg0, %arg1) <{overflowFlags = #arith.overflow<none>}> : (i32, f32) -> i32
```

这条差别很重要：**custom syntax 常常在 parse 阶段就把类型不一致拦掉了，所以「我在 custom 语法上复现不出 verifier 错误」是正常的**。写负控测试时，如果目的是测 verifier，用 generic 形式；如果目的是测 parser，用 custom 形式。

**错误恢复**：verifier 不会在第一条错误后停住整个模块，它会继续检查兄弟 op（`verifyOperation` 收集失败状态后继续遍历）：

```text
$BIN/mlir-opt e9.mlir
e9.mlir:3:3: error: type of return operand 0 ('i32') doesn't match function result type ('i64') in function @g
...
e9.mlir:7:3: error: type of return operand 0 ('i32') doesn't match function result type ('i64') in function @h
...
```

但**单个 op 内部**是短路：`verifyInvariantsImpl` 每个检查都是 `if (failed(...)) return failure();`，所以同一 op 的第一个失败之后不再检查后面的字段。这决定了你修 bug 的节奏：一次只暴露一个，别指望一次列全。

---

## 7.6 `verify-diagnostics`：把诊断写进测试

`--verify-diagnostics` 让 `mlir-opt` 把「实际诊断」与源码注释里的 `expected-*` 对照，退出码反映匹配结果。判定逻辑在 24.0.0git 里**位于 LLVM Support**：`llvm/lib/Support/SourceMgrDiagnosticVerifier.cpp:118-215`（与 `llvm-mc` 共用），MLIR 侧只是 handler 包装（`mlir/include/mlir/IR/Diagnostics.h:689` 声明的 handler）。

### 正确用法（实测 exit 0）

```mlir
func.func @bad(%a: i32) -> i64 {
  // expected-error@+1 {{type of return operand 0 ('i32') doesn't match function result type ('i64') in function @bad}}
  return %a : i32
}
```

```text
$BIN/mlir-opt vd4.mlir --verify-diagnostics ; echo "exit=$?"
exit=0
```

### 行号语义（源码确认）

- `@+N` / `@-N`：相对于**注释所在行**偏移 N 行（`record.lineNo = lineNo + 1` 再 `+= offset`）。
- `@below`：作用于**下一个非 designator 行**（`offsetMatch.consume_front("below")` 分支）。
- `@above`：作用于**上一个非 designator 行**（`record.lineNo = lastNonDesignatorLine + 1`）。
- `@unknown`：匹配没有 file location 的诊断；此时不能指定列。
- `{{...}}` 是子串匹配；`expected-error-re` 的 `{{...}}` 是正则。

### 写错的样子（这是最有教学价值的实测）

```text
$BIN/mlir-opt vd.mlir --verify-diagnostics    # 注释放错了一行
vd.mlir:4:6: error: expected error "type of return operand 0 ('i32') doesn't match function result type ('i64')" was not produced
  // expected-error@+1 {{type of return operand 0 ('i32') doesn't match function result type ('i64')}}
     ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
```

如果既没匹配上、又出现了意料之外的诊断，会同时报两条：

```text
vd3.mlir:3:8: error: unexpected error: block with no terminator, has %0 = "arith.constant"() <{value = 1 : i32}> : () -> i32
vd3.mlir:2:6: error: expected error "block with no terminator" was not produced
```

`unexpected error:` 这个词很关键：它说明 **verifier 的诊断是真实发生的**，只是测试写歪了。Grep 这个字符串可以快速区分「verifier 没触发」和「测试锚点错了」。

### 正则形式（实测 exit 0）

```mlir
func.func @f(%a: i32, %b: f32) -> i32 {
  // expected-error-re@+1 {{'arith.addi' op operand #{{[0-9]+}} must be signless-non-zero-bitwidth-integer-like, but got 'f32'}}
  %0 = "arith.addi"(%a, %b) : (i32, f32) -> i32
  return %0 : i32
}
```

```text
$BIN/mlir-opt vd6.mlir --verify-diagnostics ; echo "exit=$?"
exit=0
```

用 `-re` 的场景：错误消息里含 SSA 号、类型名、或会随实现变化的措辞。**不要**用它来掩盖「消息本身不稳定」——如果一条消息值得被测，通常也值得被固定下来。

---

## 7.7 三个开关：`--verify-each`、`--allow-unregistered-dialect`、unsafe

```text
--verify-each                      - Run the verifier after each transformation pass (默认 true)
--allow-unregistered-dialect       - Allow unknown operations during parsing
--mlir-very-unsafe-disable-verifier-on-parsing - Disable the verifier on parsing (very unsafe)
```

实测三者边界：

```text
# 1) --verify-each=false 并不能绕过解析后的验证
$BIN/mlir-opt e3.mlir --verify-each=false
e3.mlir:2:8: error: block with no terminator, has %0 = "arith.constant"() <{value = 1 : i32}> : () -> i32
exit=1

# 2) 只有 unsafe 开关才会让坏 IR 通过
$BIN/mlir-opt e3.mlir --mlir-very-unsafe-disable-verifier-on-parsing
"builtin.module"() ({
  "func.func"() <{function_type = () -> (), sym_name = "no_terminator"}> ({
    %0 = "arith.constant"() <{value = 1 : i32}> : () -> i32
  }) : () -> ()
}) : () -> ()
exit=0

# 3) --allow-unregistered-dialect 只放行 dialect，不关闭任何已注册 op 的检查
$BIN/mlir-opt e5.mlir --allow-unregistered-dialect
module {
  "foo.bar"() : () -> ()
}
```

推论：

- `--verify-each=false` 是**给 pass 调试**用的（避免 pass 之间的验证掩盖真正的崩溃点），不是「关掉 verifier」。
- `--allow-unregistered-dialect` 之后，`"foo.bar"` 的 verifier 只剩 `verifyOnExit` 里那条 dialect 允许性检查；它的 operand/result 类型**没有任何人检查**。这也是为什么生产流水线里 unregistered op 只能作为过渡态。

---

## 7.8 负控测试要覆盖什么

把上面所有失败层列成清单，就是你写 `invalid.mlir` 时的骨架：

| 层 | 你要写的负控 | 断言什么 | 为什么不能只写一条 |
|---|---|---|---|
| parser：SSA/类型 | custom 形式 + 类型冲突 | 报错且 note 指向 prior use | 证明 parser 在 verifier 之前就拦了 |
| parser：语法 | 故意拼错的 custom 语法 | `expected-error` 在语法位置 | 证明 custom parser 的错误恢复没吞掉后续 IR |
| verifier：字段关系 | generic 形式 + 语义非法 | 具体消息 + op 名 | ODS 只查局部，跨字段必须自测 |
| verifier：region 结构 | 缺 terminator / 多块 | `block with no terminator` | region 的检查在 exit，容易漏 |
| verifier：trait | 把 op 放到错误父 op 下 | `expects parent op` | trait 的检查在 verify() 之前，顺序会变 |
| 序列化 | `--emit-bytecode` 往返 | 文本相同 | verifier 不管的东西照样会坏 |
| 恢复 | 一个文件两处错误 | 两条都出现 | 证明不是「第一条就停」 |

三条经验：

1. **每条负控只测一个失败点**。verifier 在单个 op 内短路，一条 IR 里塞两个同类错误，第二个永远不会被触发——测试会「通过」，但覆盖是假的。
2. **能锚在 op 名上就锚在 op 名上**。`'arith.addi' op operand #1 must be ...` 比 `must be integer` 稳定得多。
3. **对「不该报错」也要写正控**。`--verify-diagnostics` 在没有任何诊断时返回 0；如果你把 IR 改坏成「静默通过」，负控会失败，但如果你把负控删除，一切照旧绿。`mlir/test/Bytecode/legacy-properties.mlir` 就是范本：同一份文件里既有 `expected-error`，也有 `RUN: ... | mlir-opt | FileCheck` 的正向往返。

---

## 7.9 踩雷集锦

1. **`expected-error@+1` 差一行 → 双重误报。** 你会同时看到 `unexpected error: ...` 和 `expected error ... was not produced`。后者指向注释行，前者指向真实位置；先看前者定位真实行号，再改注释，别反过来。

2. **在 custom 语法上测 verifier，结果测的是 parser。** `arith.addi %a, %b : i32` 类型不一致时，parser 在 `use of value '%b' expects different type than prior uses` 就停了，`arith.addi` 的 verifier 根本没跑。要测 verifier，用 generic 形式（见 7.5 ⑥）。

3. **在 `verify()` 里访问 region。** 顺序上子 op 还没验证，坏掉的 terminator 可能让 `getMutableSuccessorOperands` 直接 `report_fatal_error`（`TestOpDefs.cpp:1556-1561` 就是故意留的绊索）。region 相关的检查写进 `verifyRegions()`。

4. **用 `emitError` 而不是 `emitOpError` 写 verifier。** 消息变成「operand #1 must be …」，没有 op 名。在 `mlir-opt --verify-diagnostics` 里还能靠行号对上，在 `mlir-reduce` 或 LSP 的批量诊断里就完全不可定位。例外：`block.back().emitError(...)` 这类**不属于单个 op 语义**的结构错误（`Verifier.cpp:266` 自己就这么写）。

5. **`--verify-each=false` 当作「跳过验证」。** 实测仍然在解析后验证。要跳过只能 `--mlir-very-unsafe-disable-verifier-on-parsing`，而它会让后续 pass 在非法 IR 上跑——崩溃点会离根因很远。

6. **`--allow-unregistered-dialect` 当作「宽松模式」。** 它只影响 `"foo.bar"` 这类未注册 op 的 dialect 检查；已注册 op 的 ODS 约束一条都不会放松。反过来说，**它也不会让 `"arith.addi"` 的错误消失**。

---

## 7.10 动手练习

**练习 7.1（必做）** 给你自己的 op 写三条负控：一条走 `verify()`（跨字段关系）、一条走 `verifyRegions()`（yield 数量）、一条走 trait（父 op 要求）。要求：全部用 generic 形式构造，`--verify-diagnostics` 退出码 0。

**练习 7.2** 把 7.6 里那个「注释差一行」的用例改成正确形式，并且**故意**把消息文本改错一个字符，记录 `was not produced` 的输出，说明它和「verifier 没触发」在输出上的区别。

**练习 7.3** 用 `--mlir-print-op-on-diagnostic=false` 和默认值各跑一次 e2，说明 note 的开关影响哪些下游工具（提示：`mlir-reduce` 的 interestingness 脚本经常 grep 这条 note）。

**练习 7.4（进阶）** 复现 7.2 的 `test.crashing_return` 实验，然后构造一个「在 `verify()` 里读 region」的 op，证明它会在 `test.crashing_return` 这类 terminator 上崩掉。这个实验是你理解「为什么 `func.func` 要把返回类型检查搬到 `verifyRegions()`」的最短路径。

---

## 7.11 本章重点整理

- verifier 是 entrance/exit 两段式遍历：`verifyInvariants`（traits → ODS → 手写 `verify()`）在进入时，`verifyRegionInvariants`（traits → 手写 `verifyRegions()`）在退出时；region 结构（terminator）在 block 退出时。
- `verify()` 早于 `verifyRegions()`，这是**语义顺序**，有专门的测试 op 钉住（`TestOpDefs.cpp:1556-1561`）。
- ODS 只检查「本 op 的字段与类型」；跨字段关系和 region 内结构必须手写。
- `emitOpError` = `emitError` + op 名前缀；op 的 `emitError` 默认附 `see current operation` note；location 决定测试能否锚定。
- 单 op 内短路、跨 op 继续——这决定负控测试必须一错一例。
- `expected-*` 的解析在 24.0 已下沉到 `llvm/lib/Support/SourceMgrDiagnosticVerifier.cpp`；`@+N`/`@below`/`@above`/`@unknown`/`-re` 的语义都能在源码里逐行对上。
- `--verify-each` 默认开且只管「pass 之后」；解析后的验证要用 `--mlir-very-unsafe-disable-verifier-on-parsing` 才关得掉。`--allow-unregistered-dialect` 只影响未注册 op 的 dialect 检查。

## 7.12 自我检核

- [ ] 我能画出 verifier 对单个 op 的 entrance/exit 顺序，并指出 terminator 检查发生在哪一步。
- [ ] 我能解释为什么 `verifyRegionInvariants` 必须晚于 `verifyInvariants`，并举一个「顺序错了会 fatal」的例子。
- [ ] 我知道 ODS 生成的 `verifyInvariantsImpl` 检查哪些类别，以及它为什么查不了 `matmul` 的 scale 关系。
- [ ] 我能说出 `emitOpError` 与 `emitError` 的两个差别（前缀、note 无关性）。
- [ ] 我能手写一个 `expected-error-re@+2` 且说清它指向哪一行。
- [ ] 我能解释 `--verify-each=false` 为什么挡不住 e3 的错误。

## 7.13 延伸阅读

- **[MLIR Verifier 文档](https://mlir.llvm.org/docs/Tutorials/Toy/Ch-4/)**（Toy Ch4 "Verifying"）：读 verifier 与 trait 的入门叙述，再回来看本章 7.2 的源码顺序，能对上「为什么先检查 op 再检查 region」。
- **[MLIR Testing Guide — verify-diagnostics](https://mlir.llvm.org/docs/TestingGuide/#diagnostics)**：`expected-*` 的官方语法表；对照 `llvm/lib/Support/SourceMgrDiagnosticVerifier.cpp:118-215` 的匹配实现。
- **[LLVM SourceMgrDiagnosticVerifier](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/Support/SourceMgrDiagnosticVerifier.h)**：这段逻辑由 LLVM Support 提供、与 `llvm-mc` 共用的设计动机；读它能理解为什么 `@below` 的语义是「下一个非 designator 行」。
- **源码**：`mlir/lib/IR/Verifier.cpp` 的 `verifyOnEntrance`/`verifyOnExit` 两段（272-400 行）；`mlir/test/lib/Dialect/Test/TestOpDefs.cpp:1556-1561` 与 `mlir/test/Dialect/Func/invalid.mlir:218-224`——三个文件加起来就是本章的实验闭环。

→ 下一章：[Ch 8 — 安全修改 IR：rewriter、listener、use-list](./08-modifying-ir-safely.md)
