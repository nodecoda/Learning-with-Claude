# Ch 20 CFG、函数与符号表：cf、func、调用契约

> **目标**：能读懂 `--convert-scf-to-cf` 产出的 CFG，说清 block argument 如何等价于 phi 并承载 loop-carried 值；能用 `func.call` 写递归与间接调用；能根据 verifier 报错定位 call 签名、符号重名、visibility、作用域四类问题。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

结构化控制流（`scf.for`/`scf.if`/`scf.while`）不能直接进 LLVM。中间必须有一次“降级到 CFG”：多块、显式分支、block argument 传值。这次降级由 `--convert-scf-to-cf` 完成，产物只有三个分支 op 和 block argument。

同时，函数与调用是模块级契约：`func.func` 定义签名与可见性，`func.call` 必须逐项对上被调函数的参数与返回类型。这两类错误在真实流水线里非常常见，而 verifier 的报错信息已经把答案写在了第一行。

本章只解决三件事：

1. `cf.br`/`cf.cond_br`/`cf.switch` 的操作数怎么对应目标块的 block argument。
2. `--convert-scf-to-cf` 把 `for`/`if`/`while` 变成什么样的块与分支。
3. `func.func`/`func.call` 的符号解析与类型契约，以及它们的真实报错。

## 先建立直觉：block argument 就是 phi

SSA 的 phi 节点在 MLIR 里不是一条指令，而是**目标块的参数**。谁跳进来，谁负责在 `br` 上传值。

```text
        scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init)
                              │
                              ▼  --convert-scf-to-cf
   ┌──────────────────────────────────────────────────────┐
   │ ^entry:  cf.br ^header(%c0, %init)                   │
   │                        │                             │
   │                        ▼                             │
   │ ^header(%i: index, %acc: i32):   ← block args = phi  │
   │          %c = arith.cmpi slt, %i, %n                 │
   │          cf.cond_br %c, ^body, ^exit                 │
   │            │                │                        │
   │            ▼                ▼                        │
   │ ^body:                 ^exit:                        │
   │   %next = ...            return %acc                 │
   │   cf.br ^header(%i+1, %next)                         │
   └──────────────────────────────────────────────────────┘
```

三个要点：

- `^header` 的两个参数就是“当前迭代变量 + 当前累加值”。
- 回边 `cf.br ^header(%i+1, %next)` 决定下一轮的值，作用等同 phi 的入边。
- `^exit` 直接读 `%acc`，因为 `%acc` 是支配它的块参数；`scf.for` 的结果就是“头块参数去掉 IV”。

`scf.if` 同理：then/else 各自 `cf.br` 到同一个 join 块，join 块的参数就是 `scf.if` 的结果。

## cf 的三个终止符：br、cond_br、switch

`ControlFlowOps.td` 里只有这三个分支 op：

| 文件:行 | op | 语义 |
| --- | --- | --- |
| `ControlFlowOps.td:67` | `cf.br` | 无条件跳转，可变操作数转发给目标块 |
| `ControlFlowOps.td:115` | `cf.cond_br` | 1-bit 条件二选一，两个目标各自带操作数 |
| `ControlFlowOps.td:242` | `cf.switch` | 对 signless 整数做多路分派，必须有 default |

三者都实现 `BranchOpInterface`，所以“操作数个数/类型必须匹配目标块参数”由同一个 verifier 检查（`ControlFlowInterfaces.cpp:78`）。`cf.cond_br` 不允许指向 region 的 entry block；两个目标可以是同一个块。

op 语义族表（本章涉及的全部 op 家族）：

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| CFG 分支 | `cf.br` / `cf.cond_br` / `cf.switch` | 显式跳转，操作数即目标块实参 | `--convert-cf-to-llvm`、CFG 类分析 |
| SCF 结构化 | `scf.for` / `scf.if` / `scf.while` | 单块 region + 隐式终止符 | `--convert-scf-to-cf`、loop 变换 |
| SCF 终止符 | `scf.yield` / `scf.condition` | 把值交给父 op 的下一轮/结果 | 父 op 的 region 语义 |
| 函数定义 | `func.func` | 符号 + 单 region 函数体 | `--convert-func-to-llvm`、inline |
| 调用 | `func.call` / `func.call_indirect` | 直接/间接调用，签名必须匹配 | inliner、`--convert-func-to-llvm` |
| 函数值 | `func.constant` | 把函数变成一等值 | `func.call_indirect` |

一个能通过 verifier 的 `cf.switch`（`/tmp/mlir-anatomy/ch20/switch.mlir`）：

```mlir
func.func @sel(%flag: i32) -> i32 {
  cf.switch %flag : i32, [
    default: ^bb1(%flag : i32),
    42: ^bb1(%flag : i32),
    43: ^bb2(%flag : i32)
  ]
^bb1(%v: i32):
  return %v : i32
^bb2(%w: i32):
  %z = arith.constant 0 : i32
  return %z : i32
}
```

`实测`：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch20/switch.mlir
```

```text
  func.func @sel(%arg0: i32) -> i32 {
    cf.switch %arg0 : i32, [
      default: ^bb1(%arg0 : i32),
      42: ^bb1(%arg0 : i32),
      43: ^bb2(%arg0 : i32)
    ]
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb0
```

注意 `// 2 preds: ^bb0, ^bb0`：两个 case 指向同一块时，前驱计数会重复记同一个块。

个数不匹配时 verifier 直接点名 successor 编号（`ControlFlowInterfaces.cpp:84`）：

```bash
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch20/badbr.mlir
```

```text
error: branch has 1 operands for successor #0, but target block has 2
  cf.cond_br %c, ^bb1(%x : i32), ^bb2
```

类型不匹配则报 `type mismatch for bb argument #i of successor #n`（同一函数后半段）。这两条报错足够定位绝大多数手写 CFG 的错误。

## `--convert-scf-to-cf`：block args 如何承载 loop-carried 值

输入是最小的累加循环（`/tmp/mlir-anatomy/ch20/sum.mlir`）：

```mlir
func.func @sum(%n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (i32) {
    %v = arith.index_cast %i : index to i32
    %s = arith.addi %acc, %v : i32
    scf.yield %s : i32
  }
  return %r : i32
}
```

`实测`：

```bash
"$MLIR/mlir-opt" --convert-scf-to-cf /tmp/mlir-anatomy/ch20/sum.mlir
```

```text
  func.func @sum(%arg0: index) -> i32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i32 = arith.constant 0 : i32
    cf.br ^bb1(%c0, %c0_i32 : index, i32)
  ^bb1(%0: index, %1: i32):  // 2 preds: ^bb0, ^bb2
    %2 = arith.cmpi slt, %0, %arg0 : index
    cf.cond_br %2, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %3 = arith.index_cast %0 : index to i32
    %4 = arith.addi %1, %3 : i32
    %5 = arith.addi %0, %c1 overflow<nsw> : index
    cf.br ^bb1(%5, %4 : index, i32)
  ^bb3:  // pred: ^bb1
    return %1 : i32
  }
```

逐行对照 `ForLowering::matchAndRewrite`（`SCFToControlFlow.cpp:330`）：

1. 循环体第一块被当作 **condition block**，因为 IV 和 iter_args 本来就是它的参数（源码注释在 `SCFToControlFlow.cpp:340` 附近）。
2. entry 末尾插入 `cf.br`，实参是 `lowerBound` + `initArgs`（`SCFToControlFlow.cpp:398`）。
3. 体末插入 `arith.addi %iv, %step`，溢出标记按 `unsignedCmp` 选 `nuw`/`nsw`；回边实参是“新 IV + `scf.yield` 的操作数”（`SCFToControlFlow.cpp:365`）。
4. `scf.for` 的替换值是 condition block 参数 `drop_front()`——去掉 IV（`SCFToControlFlow.cpp:405`）。

这就是为什么 `return %1` 能直接读到循环结果：`%1` 是头块参数，`scf.for` 的结果被替换成它。

`scf.if` 的产物（`/tmp/mlir-anatomy/ch20/ifwhile.mlir`，`实测`）：

```bash
"$MLIR/mlir-opt" --convert-scf-to-cf /tmp/mlir-anatomy/ch20/ifwhile.mlir
```

```text
  func.func @pick(%arg0: i1, %arg1: i32, %arg2: i32) -> i32 {
    cf.cond_br %arg0, ^bb1, ^bb2
  ^bb1:
    cf.br ^bb3(%arg1 : i32)
  ^bb2:
    cf.br ^bb3(%arg2 : i32)
  ^bb3(%0: i32):  // 2 preds: ^bb1, ^bb2
    cf.br ^bb4
  ^bb4:
    return %0 : i32
  }
```

`scf.if` 有结果时会新建 join 块，块参数类型就是结果类型；then/else 的 `scf.yield` 操作数变成跳到 join 的 `cf.br` 实参（`SCFToControlFlow.cpp:409`）。没有结果时直接用剩余块，不建 join。

`scf.while` 的产物（同一文件后半）：

```text
  func.func @countdown(%arg0: i32) -> i32 {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%arg0 : i32)
  ^bb1(%0: i32):
    %1 = arith.cmpi sgt, %0, %c0_i32 : i32
    cf.cond_br %1, ^bb2(%0 : i32), ^bb3
  ^bb2(%2: i32):
    %3 = arith.subi %2, %c1_i32 : i32
    cf.br ^bb1(%3 : i32)
  ^bb3:
    return %0 : i32
  }
```

`while` 的 before region 变成条件块，`scf.condition` 的**操作数**成为 `cf.cond_br` 真分支的实参；after region 变成循环体，`scf.yield` 成为回边（`SCFToControlFlow.cpp:585`）。这解释了一条容易踩的规则：`scf.condition` 携带的值个数必须等于 while 的结果个数，否则 verifier 报 `region branch point has N operands, but region successor needs M inputs`。

SCF→CF 对应表：

| SCF op | 降级后的 CFG 结构 | 结果/传值载体 |
| --- | --- | --- |
| `scf.for` | preheader `br` → header（cmp + `cond_br`）→ body → 回边 `br` | header 的 block args（IV + iter_args）；结果 = 去掉 IV 的参数 |
| `scf.for`（零迭代） | 同一结构，header 首次比较即走 exit | exit 直接读 init 参数 |
| `scf.if`（无结果） | `cond_br` → then/else → 汇合块 | 无 block arg |
| `scf.if`（有结果） | `cond_br` → then/else → join 块 | join 的 block args |
| `scf.while` | entry `br` → before（`cond_br`）→ after → 回边 `br` | `scf.condition` 操作数 → 真分支实参 |
| `scf.execute_region` | 内联 region 的块 | 直接用原块参数 |
| `scf.forall` | 串行化为单层 CFG 循环（本构建实测） | 同 `scf.for`，IV 为 block arg |
| `scf.parallel` | 串行化为单层 CFG 循环（本构建实测，1 维） | 归纳变量为 block args |

没有 `--convert-scf-to-llvm` 这个 pass。任何“SCF 直接到 LLVM”的想法都必须经过 `scf → cf → llvm` 两跳。

## `func.func`：函数边界与 IsolatedFromAbove

`FuncOp` 的 trait 列表直接写明了契约（`FuncOps.td:257`）：

```text
AffineScope, AutomaticAllocationScope,
SymbolName, SymbolVisibility, FunctionOpInterface, IsolatedFromAbove,
OpAsmOpInterface, DLTIQueryOpInterface
```

- `IsolatedFromAbove`：函数体内不能隐式捕获外部 SSA 值；跨边界只能用参数或符号引用。
- `SymbolName` + `SymbolVisibility`：函数是符号，名字在所属符号表内唯一，带可见性。
- 函数参数在内部就是 entry block 的 block arguments；`func.return` 的操作数逐一对上结果类型（`FuncOps.td:380`）。

函数体可以有多个块，所以 `func.func` 不要求单块 region。`func.return` 必须终止每个可达块；`return` 的操作数个数/类型由 `ReturnOp` 的 verifier 检查。

## 符号表与 visibility：谁能看见谁

解析规则比想象中严格：`func.call` 用的是 `FlatSymbolRefAttr`，只接受**平名字**；查找发生在**最近的符号表**，不会一路向上找。

`源码依据`：`SymbolTable::lookupNearestSymbolFrom`（`SymbolTable.cpp:428`）只取 `getNearestSymbolTable(from)`，然后 `lookupSymbolIn`。

```text
module {                      ← 符号表 S0
  func.func private @top_secret(i32) -> i32
  module @inner {             ← 符号表 S1（新的最近符号表）
    func.func @use(...) {
      func.call @top_secret(...)   ← 在 S1 里找，找不到 S0 的
    }
  }
}
```

`实测`：这个调用直接失败。

```bash
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch20/priv_nested.mlir
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch20/vis.mlir
```

```text
error: 'func.call' op 'top_secret' does not reference a valid function
      %0 = func.call @top_secret(%x) : (i32) -> i32
```

换 `nested` 可见性也一样失败，因为问题不是可见性而是“最近符号表里没有这个名字”。同理，`@inner::@hidden` 这种嵌套引用在 `func.call` 上根本解析不了：

```text
error: custom op 'func.call' invalid kind of attribute specified
    func.call @inner::@hidden() : () -> ()
```

`callee` 的类型是 `FlatSymbolRefAttr`（`FuncOps.td:53`），不是 `SymbolRefAttr`。

三种 visibility 的 verifier 行为：

| 写法 | 结果 | 原因 |
| --- | --- | --- |
| `func.func private @ext(i32) -> i32`（无 body） | 合法 | 声明默认 private，可被同符号表调用 |
| `func.func @ext(i32) -> i32`（无 body，默认 public） | 报错 | `SymbolInterfaces.td:126`：声明不能是 public |
| 同模块两个 `func.func @f` | 报错 | 符号表要求名字唯一 |
| 调用一个 `module` 而非函数 | 报错 | 解析到了符号，但不是 `FuncOp` |

`实测` 两条：

```bash
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch20/pub_nested.mlir   # 声明写成 public
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch20/dup.mlir          # 重名
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch20/isolated.mlir     # 函数嵌函数
```

```text
error: 'func.func' op symbol declaration cannot have public visibility
error: redefinition of symbol named 'f'
```

`func.func` 嵌在 `func.func` 里也不行，因为父 op 没有 `SymbolTable` trait：

```text
error: 'func.func' op symbol's parent must have the SymbolTable trait
```

## `func.call`：调用契约与递归

`CallOp::verifySymbolUses` 的顺序是：先解析符号，再校验签名（`FuncOps.cpp:87`）。签名校验在 `call_interface_impl::verifyCallOpInterface`（`CallInterfaces.cpp:204`），固定四步：

1. 操作数个数 == 被调函数参数个数。
2. 每个操作数类型 == 对应参数类型。
3. 结果个数 == 被调函数结果个数。
4. 每个结果类型 == 对应结果类型。

契约表：

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| 分支操作数个数 == 目标块参数个数 | `BranchOpInterface` verifier（`ControlFlowInterfaces.cpp:78`） | `branch has N operands ... target block has M` | 每个 `br`/`cond_br`/`switch` 的目标 |
| 分支操作数类型 == 目标块参数类型 | 同一 verifier | `type mismatch for bb argument #i` | 同上 |
| `func.call` 参数个数/类型匹配 | `CallOpInterface`（`CallInterfaces.cpp:204`） | `incorrect number of operands` / `operand type mismatch` | callee 的 `FunctionType` |
| `func.call` 返回个数/类型匹配 | 同上 | `result type mismatch at index i` | call 的结果类型 |
| callee 必须解析到 `FuncOp` | `CallOp::verifySymbolUses`（`FuncOps.cpp:87`） | `does not reference a valid function` | 最近符号表 |
| 符号名在符号表内唯一 | `SymbolTable` trait verifier | `redefinition of symbol named 'f'` | 模块/嵌套模块 |
| 声明不能 public | `SymbolOpInterface` verifier（`SymbolInterfaces.td:126`） | `symbol declaration cannot have public visibility` | 无 body 的 `func.func` |
| 函数体不捕获外部 SSA | `IsolatedFromAbove`（`FuncOps.td:257`） | 非法捕获/支配错误 | 函数 region 的入口 |

三条真实报错（`实测`）：

```bash
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch20/badcall.mlir   # 少传参数
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch20/badarg.mlir    # 参数类型错
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch20/badret.mlir    # 返回类型错
```

```text
error: 'func.call' op incorrect number of operands for callee: expected 2, but got 1
error: 'func.call' op operand type mismatch: expected operand type 'i32', but provided 'i64' for operand number 0
error: 'func.call' op result type mismatch at index 0
note:     op result types: 'f32'
note: callee result types: 'i32'
```

递归调用是合法且常见的（`/tmp/mlir-anatomy/ch20/fact.mlir`）：

```mlir
func.func @fact(%n: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %le = arith.cmpi sle, %n, %c1 : i32
  %r = scf.if %le -> (i32) {
    scf.yield %c1 : i32
  } else {
    %nm1 = arith.subi %n, %c1 : i32
    %sub = func.call @fact(%nm1) : (i32) -> i32
    %mul = arith.muli %n, %sub : i32
    scf.yield %mul : i32
  }
  return %r : i32
}
```

`实测` 全链路，递归在 LLVM 层仍然是 `llvm.call @fact`：

```bash
"$MLIR/mlir-opt" --convert-scf-to-cf --convert-cf-to-llvm \
  --convert-func-to-llvm --convert-arith-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch20/fact.mlir
```

```text
  llvm.func @fact(%arg0: i32) -> i32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    %1 = llvm.icmp "sle" %arg0, %0 : i32
    llvm.cond_br %1, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.br ^bb3(%0 : i32)
  ^bb2:  // pred: ^bb0
    %2 = llvm.sub %arg0, %0 : i32
    %3 = llvm.call @fact(%2) : (i32) -> i32
    %4 = llvm.mul %arg0, %3 : i32
    llvm.br ^bb3(%4 : i32)
  ^bb3(%5: i32):  // 2 preds: ^bb1, ^bb2
    llvm.br ^bb4
  ^bb4:  // pred: ^bb3
    llvm.return %5 : i32
  }
```

间接调用走 `func.constant` + `func.call_indirect`：

```bash
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch20/indirect.mlir
```

```mlir
func.func @via_ptr(%x: i32, %y: i32) -> i32 {
  %f = func.constant @add : (i32, i32) -> i32
  %r = func.call_indirect %f(%x, %y) : (i32, i32) -> i32
  return %r : i32
}
```

注意 `func.constant` 的类型必须写完整的 `FunctionType`；`call_indirect` 的类型也独立写，二者不共享推断。

## 踩雷集锦

1. **以为 `--convert-scf-to-cf` 会保留 `scf.*` 方便回读**：不会，它是完整替换。读产物时只看 `cf`/`arith` 和 block args。
2. **`cf.br` 少传一个参数**：报 `branch has 1 operands for successor #0, but target block has 2`；检查目标块参数列表，而不是分支本身。
3. **用 `@a::@b` 调函数**：`func.call` 的 callee 是 `FlatSymbolRefAttr`，解析期就报 `invalid kind of attribute specified`。跨模块调用要么拍平，要么用别的机制。
4. **写 `func.func @ext(...)` 无 body 当外部声明**：默认 public，报 `symbol declaration cannot have public visibility`；加 `private`。
5. **在嵌套 `module` 里调父作用域函数**：最近符号表里没有，直接 `does not reference a valid function`；显式传参或把函数放进同一符号表。
6. **以为 `func.call` 会做隐式类型转换**：不会。`i64 → i32` 必须在调用前显式 `arith.trunci`。
7. **复制粘贴两个块都用 `%v`**：SSA 名在函数 region 内唯一，报 `redefinition of SSA value '%v'`；改名或直接省掉名字。
8. **把 `scf.if` 的结果当成 then 块里的值直接用**：结果是 join 块的 block arg；在 then/else 里只能用 `scf.yield` 交出。
9. **以为 `func.func` 嵌在 `func.func` 里可以**：报 `symbol's parent must have the SymbolTable trait`；嵌套函数需要显式符号表容器。

## 动手练习

1. **手写 CFG 累加**：不跑 pass，直接用 `cf.br`/`cf.cond_br` 写 `sum(0..n)`，然后跑 `mlir-opt` 确认 verifier 通过。
2. **对照产物**：对 `sum.mlir` 分别跑 `--convert-scf-to-cf` 和 `--convert-scf-to-cf --canonicalize`，标出 canonicalize 删掉了哪些块。
3. **造三个错误**：依次制造参数个数错、参数类型错、返回类型错，记录报错首行；再各修一处让它通过。
4. **递归改写成间接调用**：把 `@fact` 的自调用改成 `func.constant` + `call_indirect`，验证递归仍然成立；再把 `priv_nested.mlir` 里的函数移进 `@inner`，解释为什么移动而不是改 visibility 才行。

## 本章重点整理

- **block argument 就是 phi**：分支操作数在入边上传值，目标块参数在块内读值。
- **`scf.for` 的结果 = 头块参数去掉 IV**：`ForLowering` 用 `drop_front()` 替换原 op。
- **CFG 降级只有三个分支 op**：`cf.br`、`cf.cond_br`、`cf.switch`，全部走 `BranchOpInterface` verifier。
- **`scf.condition` 的操作数决定 while 真分支实参**：个数必须等于 while 结果数。
- **符号解析只看最近符号表**：嵌套 `module` 是硬边界，`@a::@b` 在 `func.call` 上不可用。
- **声明必须 private**：无 body 的 `func.func` 默认 public 会直接被 verifier 拒绝。
- **调用契约四步**：参数个数、参数类型、结果个数、结果类型；报错首行就指出第几步。
- **没有 `--convert-scf-to-llvm`**：必须 `scf → cf → llvm`，且 `func`/`arith` 各自转换后再 reconcile。

## 自我检核

- [ ] 能画出 `scf.for` 降级后的四个块，并标出每个 block arg 的含义
- [ ] 能解释 `cf.br` 的操作数与目标块参数的对应关系
- [ ] 能说出 `scf.if` 有结果时 join 块从哪来
- [ ] 能复述 `func.call` verifier 的四步顺序
- [ ] 能解释为什么嵌套 `module` 里调不到父作用域函数
- [ ] 知道无 body 的函数声明为什么必须是 private
- [ ] 能写出一个递归 `func.call` 并降到 `llvm.call`
- [ ] 能区分 `func.call` 与 `func.call_indirect` 的 callee 形式

## 延伸阅读

- **[MLIR 官方文档：Control Flow Dialect](https://mlir.llvm.org/docs/Dialects/ControlFlowDialect/)**
  - **读哪里**：`cf.br`、`cf.cond_br`、`cf.switch` 的语法与 successor 语义。
  - **和本章的关联**：第 2 节所有语法都来自这里。

- **[MLIR 源码：`ControlFlowOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/ControlFlow/IR/ControlFlowOps.td)**
  - **读哪里**：`BranchOp:67`、`CondBranchOp:115`、`SwitchOp:242`。
  - **学什么**：分支 op 的操作数/后继建模。

- **[MLIR 源码：`FuncOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Func/IR/FuncOps.td)**
  - **读哪里**：`CallOp:36`、`CallIndirectOp:133`、`ConstantOp:215`、`FuncOp:257`、`ReturnOp:380`。
  - **学什么**：函数与调用的 ODS 契约。

- **[MLIR 源码：`CallInterfaces.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Interfaces/CallInterfaces.cpp)**
  - **读哪里**：`verifyCallOpInterface:204`。
  - **学什么**：四步签名校验的准确顺序与报错文案。

- **[MLIR 源码：`SCFToControlFlow.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/SCFToControlFlow/SCFToControlFlow.cpp)**
  - **读哪里**：`ForLowering:330`、`IfLowering:409`、`WhileLowering:585`。
  - **学什么**：block args 如何被构造与替换。

---

CFG 和调用讲完了。下一章回到 SCF 本身：`--canonicalize` 到底改什么、不改什么，以及 `--convert-scf-to-cf` 之后如何接 `--convert-cf-to-llvm`。

→ [Ch 21 scf 的 canonicalize 与 lowering](./21-scf-canonicalize-and-lowering.md)
