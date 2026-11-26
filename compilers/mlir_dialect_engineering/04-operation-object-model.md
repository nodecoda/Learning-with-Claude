# Ch 4 — Operation/Block/Region/Value 对象模型

> **目标**：把 IR 读成两块彼此垂直的结构——**所有权树**（谁负责释放）和**使用网**（谁依赖谁的值），再落到内存布局：一次 `malloc` 里哪一段是 results、哪一段是 operands、properties 在哪、attributes 为什么不在。读完你能解释「为什么 `erase` 前必须先处理 use」，并在 assert 构建里定位「删早了 / 摘链没做 / block argument 当成了 op result」。
>
> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`/home/ubuntu/llvm/builds/pr-ctpop`（24.0.0git，assertions ON，shared libs）。实验在 `/tmp/mlir-de-w1/`；两个链接 MLIR 的小程序都给出可复制的编译命令，且实测通过。
>
> **前置**：Ch 3 已建立「方言 = 类型 + op + 接口 + 降级契约」的直觉；知道 SSA、basic block、dominance 的基本概念。

## 4.1 为什么需要读对象模型

改 MLIR 时的 bug 有两类：一类是「算错了」，有明确错误输出；另一类是「生命周期错了」——release 构建不崩、assert 构建崩，或者几轮 pass 之后在无关位置读到垃圾。第二类几乎全部落在对象模型的接缝上。

典型场景：某个 pattern 把 `arith.addi` 替换掉，顺手 `erase()` 了产生操作数的 `arith.constant`。`-debug` 构建直接：

```text
error: 'test.producer' op operation destroyed but still has uses
LLVM ERROR: operation destroyed but still has uses
```

这不是 assert 太严，而是 use-list 在保护你：producer 的结果上还挂着 user 的 `OpOperand`，producer 一死，这些节点就是悬垂指针。要避免它，必须同时掌握所有权、使用关系、内存布局三件事——也就是本章的全部内容。

## 4.2 先建立直觉：一棵树 + 一张网

```text
所有权树（向下 delete/erase）
  OwningOpRef<ModuleOp> / 创建者
    └── ModuleOp (Operation)
          └── Region            Operation 拥有 Region
                └── Block       Region 拥有 Block
                      ├── BlockArgument   Block 拥有（堆上单独 new）
                      └── Operation       Block 拥有（iplist）
                            └── Region …  可再嵌套

使用网（跨所有权边界）
  OpResult ──┐
             ├──▶ OpOperand ──owner──▶ Operation
  BlockArgument ──┘
```

注意 `MLIRContext` 不在所有权树里：它拥有 dialect 注册和 type/attr 的 uniquer，但不拥有任何 `Operation`（Ch 5 展开）。

两条线交叉的地方就是规则：所有权树说「可以删」，使用网说「还有人用」→ 删了就是悬垂；使用网说「换个值就行」，所有权树说「这个 op 还在 block 里」→ 必须先摘链。使用网可以跨 region，所有权树不能——region 是硬边界。

三个动作的区别（后面全靠它）：

| 动作 | 对 block 链 | 对对象 | 对 uses | 典型场景 |
|---|---|---|---|---|
| `remove()` | 摘掉 | 保留 | 不动 | 稍后要移动/重插 |
| `erase()` | 摘掉 | 销毁（递归 region） | 要求已无 use | pattern 里替换完的 op |
| `destroy()` | **不动** | 销毁 | 要求已无 use 且已 detach | 只应出现在 `remove()` 之后或临时 op |

## 4.3 底层机制：一次 `malloc` 的内存布局

`Operation` 不是「对象 + 几个 vector」。它在 `mlir/lib/IR/Operation.cpp:103` 用 `totalSizeToAlloc` 一次算出总大小：

```cpp
size_t byteSize =
    totalSizeToAlloc<detail::OperandStorage, detail::OpProperties,
                     BlockOperand, Region, OpOperand>(
        needsOperandStorage ? 1 : 0, opPropertiesAllocSize, numSuccessors,
        numRegions, numOperands);
size_t prefixByteSize = llvm::alignTo(
    Operation::prefixAllocSize(numTrailingResults, numInlineResults),
    alignof(Operation));
char *mallocMem = reinterpret_cast<char *>(malloc(byteSize + prefixByteSize));
void *rawMem = mallocMem + prefixByteSize;
```

`Operation.h:83-87` 的 `TrailingObjects` 列表给出顺序：`OperandStorage, OpProperties, BlockOperand, Region, OpOperand`。于是内存长这样：

```text
低地址 ┌────────────────────────────────────────────┐
       │ OutOfLineOpResult[]（第 7 个起的结果）        │  前缀区
       │ InlineOpResult[0..5]（最多 6 个结果）         │  前缀区
       ├────────────────────────────────────────────┤ ← rawMem
       │ Operation 本体（block/loc/计数/name/attrs）   │
       ├────────────────────────────────────────────┤
       │ OperandStorage（1 个，或 0 个）               │  尾部区
       │ OpProperties（按字节计）                      │
       │ BlockOperand[numSuccs]                       │
       │ Region[numRegions]                           │
       │ OpOperand[numOperands]                       │
       └────────────────────────────────────────────┘ 高地址
```

四个容易记错的点：

1. **results 在 Operation 前面，不在后面。** 前缀区由 `prefixAllocSize()` 计算（`Operation.h:1032`），`destroy()` 必须减去这段再 `free`（`Operation.cpp:204-211`）。
2. **attributes 不在尾部。** 它是普通成员 `DictionaryAttr attrs`（`Operation.h:1130`），指向 context 里 uniqued 的字典。
3. **properties 在尾部。** 大小由 `OperationName::getOpPropertyByteSize()` 决定；`propertiesStorageSize` 只存「字节数 / 8」（`Operation.h:1121`、`:950`）。
4. **operands 有内联和堆上 vector 两种。** 创建时按 `numOperands` 内联；`insertOperands` 超过容量时，`OperandStorage::resize` 改成动态分配（`OperationSupport.h:1225`）。
5. **计数是位域。** `numRegions` 只有 23 位（`Operation.h:1111`），硬上限 8,388,607；正常 ODS op 永远碰不到，但动态构造未注册 op 时这是边界。

## 4.4 OpResult：最多 6 个内联，第 7 个开始外置

`Value` 是句柄，真正 impl 是 `OpResultImpl` 或 `BlockArgumentImpl`。`ValueImpl` 用 `PointerIntPair<Type, 3, Kind>` 同时存类型和 kind（`Value.h:83`）：

```cpp
enum class Kind {
  InlineOpResult = 0,
  OutOfLineOpResult = 6,
  BlockArgument = 7
};
```

3 位只能表示 0–7，所以 `InlineOpResult` 的 kind 直接就是结果编号 0–5；6 号 kind 让位给 `OutOfLineOpResult`，它额外带 `uint64_t outOfLineIndex`（`Value.h:403-417`）。这就是 `getMaxInlineResults() == 6` 的由来。

实测三个 op（1、6、7 个结果）的 result 指针相对 op 的偏移（程序见 4.12 实验 C）：

```text
results=1 op=0x56452398aec0
  result 0 offset=-16
results=6 op=0x5645239a3c90
  result 0 offset=-16
  result 1 offset=-32
  ...
  result 5 offset=-96
results=7 op=0x5645239a3d68
  ...
  result 5 offset=-96
  result 6 offset=-120
```

结论：每个 `InlineOpResult` 占 16 字节（use-list 头指针 + `PointerIntPair`），按**逆序**排在 op 前面；第 7 个跳到 `op-120`，多出的 24 字节 = `OutOfLineOpResult` 的 index 字段 + 对齐。`getOpResultImpl()`（`Operation.h:1069`）因此必须分支：`resultNumber < 6` 走 inline，否则走 out-of-line。

**踩雷含义**：不要把 `OpResult` 地址当稳定身份长期缓存。它随 op 分配、随 op 释放；`Value::operator==` 比较的正是这个指针。

## 4.5 OpOperand 与 use 链：O(1) 的 `use_empty`

`OpOperand` 是「使用点」，有两个身份：属于 consumer 的 operand 数组（`Operation::getOpOperands()`，`Operation.h:410`），同时是 producer use 链表上的节点（`IROperandBase`，`UseDefLists.h:35`）。

链表节点只有两个字段（`UseDefLists.h:106-109`）：

```cpp
IROperandBase *nextUse = nullptr;   // 下一个使用点
IROperandBase **back = nullptr;     // 指向前一个节点的 nextUse（或链表头）
```

`back` 是二级指针，所以摘链不需要找前驱：

```cpp
void removeFromCurrent() {   // UseDefLists.h:87
  if (!back) return;
  *back = nextUse;
  if (nextUse) nextUse->back = back;
}
```

`Value` 侧是 `IRObjectWithUseList<OpOperand>`（`UseDefLists.h:195`），只存一个 `firstUse`。于是 `use_empty()` 是 `firstUse == nullptr`（`:261`），O(1)；`hasOneUse()` 看 `firstUse->nextUse`（`:256`），O(1)；`getUses()` 是链表遍历，O(n)；`replaceAllUsesWith(newValue)` 是 while 循环 `use_begin()->set(newValue)`（`:211-216`），O(n)；`dropAllUses()` 是 while + `drop()`（`:202-205`）。

析构有一条硬约束（`UseDefLists.h:197`）：

```cpp
~IRObjectWithUseList() {
  assert(use_empty() && "Cannot destroy a value that still has uses!");
}
```

`OpResult` 的 impl 是 op 前缀区的一部分；op 销毁时 results 也销毁，此时若还有 use，就撞这条 assert。

## 4.6 Value / BlockArgument / OpResult 的区别

四个类（`Value.h`）：`Value`（`:96`，抽象句柄）、`OpOperand`（`:256`，使用点，不是值）、`BlockArgument`（`:308`）、`OpResult`（`:456`）。

四个关键事实：

1. `dyn_cast<OpResult>(v)` 对 block argument 返回 null，反之亦然。
2. `Value::getDefiningOp()` 对 block argument 返回 null；它只有 `getOwner()`（block）。
3. `BlockArgument` 是堆上单独 `new` 的：`Block::addArgument` 调 `BlockArgument::create`（`Value.h:328-330`），句柄 push 进 `std::vector<BlockArgument> arguments`（`Block.h:435`、`Block.cpp:158`）。
4. block argument 由 Block 析构函数销毁（`Block.cpp:20-25`），不受 op 尾部存储管理。所以「删 block」会连带删参数，「删 op」不会。

这解释了一个高频误操作：block argument 也是 `Value`，可以 `replaceAllUsesWith`；但想通过「删 defining op」删它不行——只能改 block signature（`eraseArgument`）或删整个 block。

## 4.7 Block 与 Region：iplist、嵌套、SSA 作用域

`Block` 的核心成员（`Block.h:432-435`）：

```cpp
OpListType operations;                 // llvm::iplist<Operation>
std::vector<BlockArgument> arguments;  // 参数句柄
```

`Operation` 用 `ilist_node_with_parent<Operation, Block>` 嵌入链表，所以 op 自己不需要 `next/prev` 指针，`getNextNode()`/`getPrevNode()` 直接可用。`Region` 只有 `BlockListType blocks`（`Region.h:343`）和 `Operation *container`；`getArguments()` 是「front block 的参数」的快捷方式（`Region.h:94`）。

**SSA 作用域**是两层规则。词法作用域：region 内定义的值不能逃逸，parser 就挡住。实测：

```text
scope.mlir:6:10: error: use of undeclared SSA value name
  return %x : i32
```

支配关系：同一 region 内跨 block 使用要求 defining op 支配 use，verifier 报（节选，省略了 `see current operation` 一行）：

```text
dom.mlir:9:3: error: operand #0 does not dominate this use
  return %x : i32
dom.mlir:4:8: note: operand defined here (op in the same region)
  %x = arith.constant 1 : i32
```

注意 note 的「(op in the same region)」：verifier 已确认两者同 region，只是 block 层不支配。这两个错误来自不同层，修的时候要找对层。`IsolatedFromAbove` 是另一条正交规则：带它的 op（`func.func`、`gpu.module`）内部不能捕获外部值——限制「外面进来」，与「里面出去」不是一回事。

## 4.8 生命周期：create / destroy / erase / remove

`Operation::create`（`Operation.h:92/99/108`）最终都汇聚到 `Operation.cpp:79` 的 `DictionaryAttr` 重载；`OperationState` 重载在 `:33` 只是转发。真正的分配从 `:103` 的 `totalSizeToAlloc` 开始：算大小 → `malloc` → placement new → 初始化 results/regions/operands/successors → `setAttrs`。

三个销毁动作的契约（`Operation.h:128/131/311`，实现 `Operation.cpp:530/538/204`）：

```cpp
void Operation::erase() {
  if (auto *parent = getBlock())
    parent->getOperations().erase(this);   // iplist 摘链 + deleteNode -> destroy()
  else
    destroy();                             // 已 detach，直接销毁
}

void Operation::remove() {
  if (Block *parent = getBlock())
    parent->getOperations().remove(this);  // 只摘链
}

void Operation::destroy() {
  char *rawMem = reinterpret_cast<char *>(this) -
                 llvm::alignTo(prefixAllocSize(), alignof(Operation));
  this->~Operation();
  free(rawMem);
}
```

`iplist` 的 `deleteNode` 只有一行（`Operation.cpp:482`）：`op->destroy()`。所以 `erase()` = `remove()` + `destroy()`（在 block 里时）；对 detached op 调 `erase()` 也能工作，走 else 分支。

析构函数的两条硬约束（`Operation.cpp:175-193`）：

```cpp
Operation::~Operation() {
  assert(block == nullptr && "operation destroyed but still in a block");
#ifndef NDEBUG
  if (!use_empty()) {
    ... emitOpError("operation destroyed but still has uses");
    llvm::report_fatal_error("operation destroyed but still has uses");
  }
#endif
```

第一条拦「没摘链就 destroy」；第二条拦「还有人用就 destroy」。assertions ON 时它们是可读错误；release 构建下第二条消失，于是变成 UAF——所以本章实验必须在 assert 构建上做。

## 4.9 为什么 `erase` 前必须先处理 use

把 4.5 和 4.8 拼起来，因果链只有四步：

```text
1. producer 的 OpResult 是 use-list 的 head（firstUse 指向第一个 OpOperand）。
2. 每个 OpOperand 的 back 指向前一个节点的 nextUse（或 &firstUse）。
3. erase(user) 时，user 的 OpOperand 析构 -> removeFromCurrent() -> 从 use-list 摘除。
4. erase(producer) 时，use-list 非空 -> 断言/致命错误；已空 -> 析构 results 安全。
```

所以顺序是「先 user 后 producer」。反过来，use-list 仍指向 user 的 `OpOperand`：assert 构建报 `still has uses`，release 构建留下悬垂。实测（4.12 实验 D）：

```text
IR before:
module {
  %0 = "test.producer"() : () -> i32
  %1 = "test.user"(%0) : (i32) -> i32
}
producer results=1 numUses=1 hasOneUse=1
erasing producer while it still has uses...
error: 'test.producer' op operation destroyed but still has uses
LLVM ERROR: operation destroyed but still has uses
```

同一程序换成「先删 user 再删 producer」：`good order survived, block size=0`。

`dropAllReferences()`（`Operation.cpp:577`）是批量解环手段：断开本 op 对别人的使用、递归 region、断 successor。`Region::~Region()` 第一件事就是它（`Region.cpp:16-20`），因为 region 里的 op 可能互相引用成环；`Block::dropAllReferences()`（`Block.cpp:89`）和 `Region::dropAllReferences()`（`Region.cpp:181`）只是逐层转发。

## 4.10 `walk` 的遍历顺序

`Operation::walk` 默认 **post-order**（`Operation.h:821-826` 的注释、`:851` 的模板参数）：

```cpp
template <WalkOrder Order = WalkOrder::PostOrder, typename Iterator = ForwardIterator, ...>
RetT walk(FnT &&callback) { return detail::walk<Order, Iterator>(this, ...); }
```

`WalkOrder` 只有 `PreOrder`、`PostOrder`（`Visitors.h:28`）。`detail::walk` 对 op 的实现（`Visitors.h:224` 起）是：pre-order 先 `callback(op)` 再遍历 regions→blocks→nested ops；post-order 反过来。

实测（`objmodel walk`）：

```text
-- post-order (default) --
test.producer
test.user
builtin.module
-- pre-order --
builtin.module
test.producer
test.user
```

两点必须记住：**`walk` 包含自己**（post-order 下 module 最后访问）；**erase 只允许在两种情况下发生**（`Operation.h:825-828`）——post-order，或 pre-order 但回调返回 `WalkResult::skip()`。实现用 `make_early_inc_range` 预先递增迭代器（`Visitors.h:240`），post-order 删当前 op 才安全。`WalkResult` 三态：`advance()`、`skip()`（跳过子树）、`interrupt()`（终止）。带 `WalkStage` 的回调（`Operation.h:879`）对每个 op 调 N+1 次（N = region 数），用于「进入 region 前/后」分别处理。

## 4.11 源码落点（`grep -n` 确认）

```bash
TREE=/home/ubuntu/llvm/trees/pr-ctpop
grep -n 'class alignas(8) Operation final\|void erase()\|void remove()\|void destroy()' $TREE/mlir/include/mlir/IR/Operation.h
grep -n 'Operation::~Operation\|void Operation::destroy\|void Operation::erase\|void Operation::remove\|void Operation::dropAllReferences' $TREE/mlir/lib/IR/Operation.cpp
grep -n 'class Value\b\|class OpOperand\|class BlockArgument\|class OpResult' $TREE/mlir/include/mlir/IR/Value.h
grep -n 'class IROperandBase\|Cannot destroy a value' $TREE/mlir/include/mlir/IR/UseDefLists.h
```

实测关键行号：

```text
Operation.h:83:class alignas(8) Operation final      Operation.h:128:void erase()
Operation.h:131:void remove()                       Operation.h:311:void destroy()
Operation.cpp:175:Operation::~Operation()           Operation.cpp:204:void Operation::destroy()
Operation.cpp:530:void Operation::erase()            Operation.cpp:538:void Operation::remove()
Operation.cpp:577:void Operation::dropAllReferences()
Value.h:96:class Value                            Value.h:256:class OpOperand
Value.h:308:class BlockArgument                    Value.h:456:class OpResult
UseDefLists.h:35:class IROperandBase               UseDefLists.h:197:assert(use_empty() && ...)
```

`Operation.h:83-87` 同时给出 `alignas(8)`、`ilist_node_with_parent` 与 `TrailingObjects`，是「op 为什么能直接 `getNextNode()`」的答案。

## 4.12 动手练习与实验

### 实验 A：多结果 + region + block argument 的 generic 形式

```bash
mkdir -p /tmp/mlir-de-w1 && cd /tmp/mlir-de-w1
cat > ch4.mlir <<'MLIR'
func.func @multi(%a: i32, %b: i32) -> (i32, i1) {
  %s, %o = arith.addui_extended %a, %b : i32, i1
  %r = scf.if %o -> (i32) {
    %x = arith.addi %s, %s : i32
    scf.yield %x : i32
  } else {
    scf.yield %s : i32
  }
  return %r, %o : i32, i1
}
MLIR
BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
$BIN/mlir-opt --mlir-print-op-generic ch4.mlir
```

实测（完整）：

```text
"builtin.module"() ({
  "func.func"() <{function_type = (i32, i32) -> (i32, i1), sym_name = "multi"}> ({
  ^bb0(%arg0: i32, %arg1: i32):
    %0:2 = "arith.addui_extended"(%arg0, %arg1) : (i32, i32) -> (i32, i1)
    %1 = "scf.if"(%0#1) ({
      %2 = "arith.addi"(%0#0, %0#0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
      "scf.yield"(%2) : (i32) -> ()
    }, {
      "scf.yield"(%0#0) : (i32) -> ()
    }) : (i1) -> i32
    "func.return"(%1, %0#1) : (i32, i1) -> ()
  }) : () -> ()
}) : () -> ()
```

看点：`%0:2` 是多结果，generic 形式用 `%0#0`/`%0#1` 引用；`scf.if` 的两个 region 是并列的两个 `({...}, {...})`；`function_type`、`overflowFlags` 都落在 `<{...}>`（properties）里，不在 `attributes`——这正是 4.3 说的「properties 在尾部」。

### 实验 B：`--mlir-print-ir-after-all` 看 block 与 successor

```bash
$BIN/mlir-opt --convert-scf-to-cf --mlir-print-ir-after-all ch4.mlir 2>&1 | head -14
```

实测（节选）：

```text
// -----// IR Dump After SCFToControlFlowPass: convert-scf-to-cf{allow-pattern-rollback=true} //----- //
module {
  func.func @multi(%arg0: i32, %arg1: i32) -> (i32, i1) {
    %sum, %overflow = arith.addui_extended %arg0, %arg1 : i32, i1
    cf.cond_br %overflow, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %0 = arith.addi %sum, %sum : i32
    cf.br ^bb3(%0 : i32)
  ^bb2:  // pred: ^bb0
    cf.br ^bb3(%sum : i32)
  ^bb3(%1: i32):  // 2 preds: ^bb1, ^bb2
    cf.br ^bb4
```

`^bb3(%1: i32)` 是 block argument，由两条 `cf.br` 传入——「block 拥有参数」在语法层的表现。dump 走 stderr、最终 module 又走 stdout，所以同一条 IR 会出现两遍，不是 bug。

### 实验 C：result 前缀布局

下面是完整程序的核心循环（省略 include 与 `main` 外壳；完整程序在 `/tmp/mlir-de-w1/cpp/layout.cpp`，编译命令与实验 D 相同，只把 `objmodel.cpp`/`-o objmodel` 换成 `layout.cpp`/`-o layout`）：

```cpp
MLIRContext ctx; ctx.allowUnregisteredDialects();
Type i32 = IntegerType::get(&ctx, 32);
for (unsigned n : {1u, 6u, 7u}) {
  ModuleOp m = ModuleOp::create(UnknownLoc::get(&ctx));
  OpBuilder b(&ctx); b.setInsertionPointToStart(m.getBody());
  OperationState st(UnknownLoc::get(&ctx), "test.multi");
  st.addTypes(SmallVector<Type>(n, i32));
  Operation *op = b.create(st);
  llvm::outs() << "results=" << n << " op=" << (void *)op << "\n";
  for (unsigned i = 0; i < n; ++i)
    llvm::outs() << "  result " << i << " offset="
                 << (const char *)op->getResult(i).getAsOpaquePointer()
                        - (const char *)op << "\n";
  m->erase();
}
```

输出见 4.4。编译要点：`-fno-rtti` 必须加（MLIR 用 LLVM 的 RTTI 替代）；`-lLLVMSupport -lLLVMDemangle` 必须显式列出，否则 `libLLVMSupport.so` 的 ABI 符号找不到。

### 实验 D：erase 顺序与 walk 顺序

完整程序：

```bash
cd /tmp/mlir-de-w1/cpp
cat > objmodel.cpp <<'CPP'
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/raw_ostream.h"
#include <cstring>
#include <iterator>
using namespace mlir;
int main(int argc, char **argv) {
  MLIRContext ctx; ctx.allowUnregisteredDialects();
  ModuleOp m = ModuleOp::create(UnknownLoc::get(&ctx));
  OpBuilder b(&ctx); b.setInsertionPointToStart(m.getBody());
  Location loc = UnknownLoc::get(&ctx);
  Type i32 = IntegerType::get(&ctx, 32);
  OperationState ps(loc, "test.producer"); ps.addTypes(i32);
  Operation *prod = b.create(ps);
  OperationState us(loc, "test.user");
  us.addOperands(prod->getResult(0)); us.addTypes(i32);
  Operation *user = b.create(us);

  if (argc > 1 && !strcmp(argv[1], "walk")) {
    llvm::outs() << "-- post-order (default) --\n";
    m.walk([&](Operation *op) { llvm::outs() << op->getName() << "\n"; });
    llvm::outs() << "-- pre-order --\n";
    m.walk<WalkOrder::PreOrder>(
        [&](Operation *op) { llvm::outs() << op->getName() << "\n"; });
    return 0;
  }
  Value v = prod->getResult(0);
  llvm::outs() << "IR before:\n"; m.print(llvm::outs());
  llvm::outs() << "producer results=" << prod->getNumResults()
               << " numUses=" << std::distance(v.use_begin(), v.use_end())
               << " hasOneUse=" << v.hasOneUse() << "\n";
  llvm::outs().flush();
  if (argc > 1 && !strcmp(argv[1], "good")) {
    user->erase(); prod->erase();
    llvm::outs() << "good order survived, block size="
                 << std::distance(m.getBody()->begin(), m.getBody()->end()) << "\n";
    return 0;
  }
  llvm::outs() << "erasing producer while it still has uses...\n";
  llvm::outs().flush();
  prod->erase();
}
CPP
B=/home/ubuntu/llvm/builds/pr-ctpop
$B/bin/clang++ -std=c++17 -fno-rtti -I/home/ubuntu/llvm/trees/pr-ctpop/mlir/include \
  -I/home/ubuntu/llvm/trees/pr-ctpop/llvm/include -I$B/include -I$B/tools/mlir/include \
  objmodel.cpp -L$B/lib -lMLIRIR -lMLIRSupport -lLLVMSupport -lLLVMDemangle \
  -Wl,-rpath,$B/lib -o objmodel
./objmodel walk && ./objmodel; echo "exit=$?"; ./objmodel good
```

输出见 4.9 / 4.10。`./objmodel` 的退出码实测 134（SIGABRT），因为 `report_fatal_error` 会 abort。

## 4.13 踩雷集锦

### 雷 1：先删 producer，再删 user

assert 构建直接 fatal error；release 构建留下悬垂 `OpOperand`，下一次遍历 use-list 就 UAF。如果 producer 有多个 user，正确做法是 `replaceAllUsesWith` 或先逐个删 user，再删 producer。

### 雷 2：`destroy()` 一个还在 block 里的 op

```text
assert(block == nullptr && "operation destroyed but still in a block")
```

`Block` 的 iplist 仍指向已释放内存，下一次遍历 block 就崩。正确做法是 `erase()`（先摘链），或 `remove()` 后再 `destroy()`。

### 雷 3：把 block argument 当 op result 缓存

`BlockArgument` 是堆上单独的 `BlockArgumentImpl`，block 一销毁就失效；`OpResult` 是 op 前缀区的一部分，op 一销毁就失效。两者都不能跨「删除」缓存，且 `Value::operator==` 比指针：不同 block 的 argument 即使类型相同也不相等。

### 雷 4：在 pre-order walk 里 erase 当前 op

`Operation.h:825-828` 明确写了：pre-order 下只有返回 `WalkResult::skip()` 才允许 erase。否则迭代器已经指向 `next`，你删的是 `current`，轻则漏访问，重则访问已释放节点。

### 雷 5：以为 `Region` 析构会替你处理所有环

`Region::~Region()` 先调 `dropAllReferences()`（`Region.cpp:16-20`）；这一步只断开引用，不删 op——真正的删除发生在 block 链表析构时。手动拆带环的 CFG 时，必须先 `dropAllReferences` 再删 block/op，否则 successor 仍互相指向，删谁都可能触发断言。

## 4.14 对比与取舍

| 选择 | 选它的时候 | 不选它的时候 | 代价 |
|---|---|---|---|
| `erase()` | op 在 block 里且要销毁 | 还要移动/重插 | 递归销毁 region，不可逆 |
| `remove()` + 稍后 `destroy()` | 要搬到另一个 block | 就地销毁 | 必须记得 destroy，否则泄漏 |
| `replaceAllUsesWith` | 值要替换但 producer 保留 | producer 也要删 | O(n) 遍历 use-list |
| `dropAllReferences` | 有环、要批量销毁 | 单个 op 的正常替换 | 会断开所有 use，之后 IR 不可用 |
| `walk` post-order | 要「自底向上」重写 | 要自顶向下早停 | 不能中途跳过子树 |
| `walk` pre-order | 要自顶向下早停 | 要删当前 op | erase 受限，需 `skip()` |

## 4.15 本章重点整理

- `Operation` 是**一次 malloc**：results 在**前缀区**（最多 6 个内联，第 7 个起 out-of-line），operands/successors/regions/properties 在**尾部区**，attributes 是普通成员指针。
- `OpResult`/`BlockArgument` 都是 `Value` 的 impl，但所有权不同：前者随 op，后者随 block。
- `OpOperand` 同时是 consumer 的 operand 和 producer 的 use-list 节点；`back` 是二级指针，所以摘链 O(1)，`use_empty()` O(1)。
- `erase` = 摘链 + destroy；destroy 要求 `block == nullptr` 且 `use_empty()`。
- 「erase 前先处理 use」不是风格，是 use-list 的物理约束：user 的 `OpOperand` 析构时才会把自己从 producer 的链表摘掉。
- `walk` 默认 post-order 且包含自己；pre-order 下 erase 必须配 `WalkResult::skip()`。
- SSA 作用域有两层：region 词法边界（parser 管）和 block 支配（verifier 管）。

## 4.16 自我检核

- [ ] 我能画出 `Operation` 一次 malloc 的布局，并说出 results 为什么在低地址。
- [ ] 我能解释「第 7 个 result 为什么偏移是 -120 而不是 -112」。
- [ ] 我能说出 `erase`、`remove`、`destroy` 三者各自的前置条件。
- [ ] 我能解释 `OpOperand::back` 为什么是二级指针，以及它让哪个操作变成 O(1)。
- [ ] 我能不看源码写出「先删 user 再删 producer」的因果链。
- [ ] 我能说出 `walk` 默认顺序、是否包含自身、以及 pre-order erase 的限制。
- [ ] 我能区分「region 内值逃逸」和「跨 block 不支配」是两个不同层的错误。

## 4.17 延伸阅读

- **[MLIR Operation Definition 文档](https://mlir.llvm.org/docs/LangRef/#operations)**：LangRef 的 Operations 一节。先读 "SSA values" 和 "Blocks"，再回看 4.2 的所有权树。
- **[MLIR Understanding the IR Structure](https://mlir.llvm.org/docs/Tutorials/UnderstandingTheIRStructure/)**：官方教程，讲 walk、region、block 的 API 用法。和本章的源码视角互补：它讲怎么用，本章讲为什么这样设计。
- **[LLVM Programmer's Manual — ilist](https://llvm.org/docs/ProgrammersManual.html#ilist-instructions)**：`iplist` 的侵入式链表语义，解释 4.7 的「op 不需要 next/prev 指针」。
- **[MLIR Defining Dialects — Traits](https://mlir.llvm.org/docs/DefiningDialects/Operations/#traits)**：`IsolatedFromAbove`、`SingleBlock`、`Terminator` 的权威说明，对应 4.7 的作用域讨论。
- 源码：`mlir/include/mlir/IR/Operation.h:1032`（`prefixAllocSize`）、`mlir/include/mlir/IR/Value.h:45`（Kind 枚举）、`mlir/lib/IR/Operation.cpp:175`（析构断言）。

→ 下一章：[Ch 5 — 类型与属性的存储：StorageUniquer 深挖](./05-type-attribute-storage.md)
