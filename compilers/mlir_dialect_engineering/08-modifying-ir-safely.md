# Ch 8 — 安全修改 IR：rewriter、listener、use-list

> **目标**：把「改 IR」从「调 API」变成「遵守协议」。读完你要能说出：use-list 的不变量是什么、listener 的四类通知在**什么时刻**发出、`eraseOp`/`replaceOp`/`modifyOpInPlace` 各自的前置条件、walk 中删除元素为什么有 pre/post order 之别，以及为什么多线程下这些规则会同时变紧。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（`a7d90aac02d6`），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，assertions ON（`assert` 会触发，未定义行为会真的段错误）。实验目录 `/tmp/mlir-de-w2/`，本文的 C++ 复现程序是 `ch8.cpp`，编译命令见 8.9。
>
> **前置**：Ch 4（Operation/Value 的对象模型）、Ch 7（verifier 的时机）。

---

## 8.1 为什么需要这个机制

先看一个在真实代码里每周都会出现的模式：

```cpp
func.getBody().walk([&](Operation *op) {
  if (isa<arith::MulIOp>(op))
    op->erase();                      // 1) 直接删
});
```

这段代码有三个独立的问题：

1. `op` 可能还有使用者（use-list 非空）——`~Operation` 会 `report_fatal_error`。
2. 删掉当前遍历节点后，walk 的迭代器还有效吗？答案取决于 walk order。
3. 没有任何 listener 被告知「这里少了一个 op」——如果外层是 greedy pattern driver，它的工作列表和 fingerprint 都失效了。

MLIR 的答案是三层约束：

```
use-list（谁用我）  ←  不变量：毁掉一个 value/op 之前，它必须 use_empty
   ↑
RewriterBase（怎么删/换）  ←  不变量：变更前通知 listener，变更后调整 insertion point
   ↑
Listener（谁想知道）  ←  协议：inserted / modified / replaced / erased 各有严格时序
```

这三层不是「方便」，而是**正确性**：pass 的正确性依赖 analysis 的失效通知，pattern driver 的收敛性依赖工作列表的更新，`mlir-reduce` 与 crash reproducer 依赖 IR 变更的完整记录。

---

## 8.2 use-list：`Value` 是怎么知道「谁用我」的

每个 `Value`（op result 或 block argument）内嵌一个 `IRObjectWithUseList`，use 之间是侵入式双向链表，节点就是 `OpOperand` 本身——**没有额外分配**。这决定了三件事：

```cpp
// mlir/include/mlir/IR/UseDefLists.h:195-215
class IRObjectWithUseList {
public:
  ~IRObjectWithUseList() {
    assert(use_empty() && "Cannot destroy a value that still has uses!");
  }
  void dropAllUses() {
    while (!use_empty())
      use_begin()->drop();
  }
  template <typename ValueT>
  void replaceAllUsesWith(ValueT &&newValue) {
    assert((!newValue || this != OperandType::getUseList(newValue)) &&
           "cannot RAUW a value with itself");
    while (!use_empty())
      use_begin()->set(newValue);
  }
```

1. **销毁必须 use_empty**。这条不变量在两处被检查：`IRObjectWithUseList::~IRObjectWithUseList`（assert，`UseDefLists.h:197-199`）和 `Operation::~Operation`（`report_fatal_error`，`Operation.cpp:176-186`）。后者的消息会带 note 列出每个 user。
2. **`replaceAllUsesWith` 不检查类型**。`operand.set(newValue)` 只换指针，不做类型校验。类型错了 IR 就坏了，只有 verifier 会告诉你（8.7 实测）。
3. **遍历 uses 时必须 early-increment**。`IRObjectWithUseList::replaceAllUsesWith` 用的是 `while (!use_empty()) use_begin()->set(newValue);`（`UseDefLists.h:211-215`）——它永远取**当前头节点**，所以边改边遍历不会失效；而 `RewriterBase::replaceAllUsesWith` 用的是 `llvm::make_early_inc_range`（`PatternMatch.h:660-663`），因为 `set()` 会把当前节点从链表摘掉。你的代码如果写 `for (OpOperand &use : value.getUses()) use.set(...)` 就是「边遍历边删」，release 构建下静默跳过元素。

`OpOperand::set` 是**唯一**应该用来改 operand 的原语。手动 `op->setOperand(i, v)` 最终也走它，但不会通知 listener——这就是「有 use-list 不等于有通知」。

---

## 8.3 listener：四类通知的精确时序

`OpBuilder::Listener` 只有两个回调（插入 op / 插入 block），`RewriterBase::Listener` 在此之上加了修改、替换、删除（`mlir/include/mlir/IR/PatternMatch.h:368-410`）：

| 通知 | 声明位置 | 发出时刻 | 此时的不变量 |
|---|---|---|---|
| `notifyOperationInserted(op, InsertPoint previous)` | `Builders.h:301` | op 挂进 block 之后 | `previous` 记录它**原来**在哪；新建的 op 为未设置 |
| `notifyOperationModified(op)` | `PatternMatch.h:379` | `modifyOpInPlace` / `startOpModification` **开始时** | 变更**尚未**提交（IR 还没改） |
| `notifyOperationReplaced(op, ValueRange)` | `PatternMatch.h:396` | 改 uses **之前** | 老 op 仍可访问、uses 仍是老的 |
| `notifyOperationErased(op)` | `PatternMatch.h:403` | 删除**之前**，且已保证 `use_empty()` | op 仍可访问（可取名字/loc），但即将释放 |

注意 24.0.0git 上 `notifyOperationInserted` **带两个参数**（`Operation*, OpBuilder::InsertPoint`）。写成一个参数会编译失败，而且错误信息很绕：

```text
error: 'void TraceListener::notifyOperationInserted(mlir::Operation *)' marked 'override' but does not override any member functions
note: hidden overloaded virtual function 'mlir::OpBuilder::Listener::notifyOperationInserted' declared here: different number of parameters (2 vs 1)
```

### 实测：一次 `replaceOp` + 一次 `eraseOp` + 一次 `modifyOpInPlace`

`ch8.cpp` 里挂了一个打印型 listener，对 `%1 = arith.muli %0, %0`（被 `func.return` 使用）执行替换：

```text
$ ./ch8 trace
--- replaceOp(muli -> add)
[listener] replaced: arith.muli (1 values)
[listener] modified: func.return
[listener] erased: arith.muli
--- eraseOp(dead constant)
[listener] erased: arith.constant
--- modifyOpInPlace(add)
[listener] modified: arith.addi
--- module after
module {
  func.func @f(%arg0: i32) -> i32 {
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.addi %arg0, %c0_i32 : i32
    return %0 : i32
  }
}
```

逐行对源码：

- `replaced` 先于 `modified`：`replaceOp` 先调 `notifyOperationReplaced`（`PatternMatch.h:387-395`：「called before the uses of the old operation have been changed」），再对每个 user 调 `modifyOpInPlace`。
- `modified: func.return` 而不是 `modified: arith.muli`：被改的是**使用者**（它的 operand 换了）。
- `erased` 最后，且此时 `use_empty()` 已成立。
- 第二次 `eraseOp(dead constant)` 只有 `erased`——没有 `modified`，因为没有人用它。

### 现成的 test pass：不用写 C++ 也能看通知

`mlir/test/lib/Dialect/Test/TestPatterns.cpp:650-655` 里的 `-test-greedy-patterns` 支持 `dump-notifications`，用的就是 `mlir/test/lib/IR/DumpNotifications.h:16` 的 listener。实测：

```text
$BIN/mlir-opt greedy.mlir -test-greedy-patterns="dump-notifications"
notifyOperationErased: arith.addi
notifyOperationErased: arith.constant
module {
  func.func @f(%arg0: i32) {
    return
  }
}
```

输入是 `%0 = arith.addi %a, %c0`，fold 把它换成 `%a`，随后死常量被 DCE，两次 `erased` 对应两次删除。再看 in-place 修改：

```text
$BIN/mlir-opt greedy2.mlir -test-greedy-patterns="dump-notifications"
notifyOperationModified: test.any_attr_of_i32_str
notifyOperationModified: test.any_attr_of_i32_str
notifyOperationModified: test.any_attr_of_i32_str
module {
  func.func @inplace() {
    "test.any_attr_of_i32_str"() <{attr = 3 : i32}> : () -> ()
    return
  }
}
```

属性从 `0` 被 `IncrementIntAttribute<3>` 改了三次，每次都是 `modified`（而不是 `replaced`）——**in-place 修改与替换的区别，直接体现在通知类型上**。

### listener 的第二个用途：回答「这个指针还有效吗」

通知不只是给 analysis 用的。`mlir/lib/Transforms/Utils/DialectConversion.cpp:1086-1096` 里的 `ConversionPatternRewriter` 维护一个 `DenseSet<void *> erased`：每收到一次 `notifyOperationErased` 就记下指针，之后用 `wasErased(ptr)` 判断「这个地址上的 op 是否已经被删」。这在 conversion 里是必需的——pattern 会持有别人给的 `Operation*`，而 `replaceOp` 可能已经把目标删掉了。

这解释了为什么 `notifyOperationErased` 的文档强调「At this point, the operation has zero uses」（`PatternMatch.h:401-403`）：listener 拿到的是一个**还活着但已注定死亡**的对象，可以读它的名字、loc、指针值，但不能让它再产生新 use。

---

## 8.4 `eraseOp` / `replaceOp` / `modifyOpInPlace` / `setInsertionPoint` 的前置条件

```cpp
// mlir/lib/IR/PatternMatch.cpp:152-166
void RewriterBase::eraseOp(Operation *op) {
  assert(op->use_empty() && "expected 'op' to have no uses");
  auto *rewriteListener = dyn_cast_if_present<Listener>(listener);

  // If the current insertion point is before the erased operation, we adjust
  // the insertion point to be after the operation.
  if (getInsertionPoint() == op->getIterator())
    setInsertionPointAfter(op);
  ...
```

四条必须背下来的规则：

1. **`eraseOp` 要求 `use_empty()`**（assert，不是诊断）。想删一个还有用户的 op，先 `replaceAllUsesWith`。
2. **`eraseOp` 只修「正好指向它」的 insertion point**；指向它内部（某个子 op）时，`PatternMatch.h:537-539` 明说「insertion point is left in an invalid state」。如果绕过 `eraseOp` 直接 `op->erase()`，两种情况的修复责任都在你——8.6 ③ 就是最简版本（指向它本身也没人修）。
3. **`replaceOp` 要求结果数量/类型一致**（`PatternMatch.h:514-521` 的注释："The result types of the given op and the replacements must match"），并且它会**先 RAUW 再 erase**（`PatternMatch.cpp:145-150`）。所以 `replaceOp` 之后老 op 一定已经没了，别留裸指针。
4. **`modifyOpInPlace` 是唯一正确的 in-place 修改入口**（`PatternMatch.h:651-657`）：它包住 `startOpModification` / `finalizeOpModification`。直接改 operand / 属性 / properties 都不通知 listener。

`replaceAllUsesWith(Value, Value)` 的实现在 `PatternMatch.h:659-665`：它遍历 uses，对每个 user 做一次 `modifyOpInPlace`。这解释了 8.3 里那条 `modified: func.return`。

**所有权**：`RewriterBase` 不拥有 IR，只拥有「变更权」。`setInsertionPoint` 存的是一个迭代器（`Block::iterator`），它不 pin 住任何东西——被指向的 op 一旦被销毁，这个迭代器就是野指针。所以「谁负责在 erase 后修 insertion point」的答案是：**用 `eraseOp` 就它负责；用 `op->erase()` 就你负责**。

---

## 8.5 walk：什么时候能删当前元素

`mlir/include/mlir/IR/Visitors.h:160-165` 把规则写死了：

```text
/// This method is invoked for skippable or interruptible callbacks. A callback
/// on a block or operation is allowed to erase that block or operation if
/// either:
///   * the walk is in post-order, or
///   * the walk is in pre-order and the walk is skipped after the erasure.
```

实现上，block 内的 op 遍历用 `make_early_inc_range`（`Visitors.h:236-243`），所以「删当前 op」本身不会立刻踩坏迭代器；真正的问题是**删掉一个还持有 region 的 op 后，walk 还要不要进去**：

```cpp
// Visitors.h:224-246（简化）
WalkResult walk(Operation *op, function_ref<WalkResult(Operation *)> callback,
                WalkOrder order) {
  if (order == WalkOrder::PreOrder) {
    WalkResult result = callback(op);
    if (result.wasSkipped()) return WalkResult::advance();
    if (result.wasInterrupted()) return WalkResult::interrupt();
  }
  for (auto &region : Iterator::makeIterable(*op))      // ← 这里会解引用 op
    for (auto &block : Iterator::makeIterable(region))
      for (auto &nestedOp : llvm::make_early_inc_range(Iterator::makeIterable(block)))
        if (walk<Iterator>(&nestedOp, callback, order).wasInterrupted())
          return WalkResult::interrupt();
  if (order == WalkOrder::PostOrder)
    return callback(op);
  return WalkResult::advance();
}
```

所以三条实用规则：

- **pre-order 删当前 op → 必须 `return WalkResult::skip()`**，否则 `*op` 已经释放，后面两行是 use-after-free。
- **post-order 删当前 op 是安全的**（子节点已遍历完，回调之后不再访问 `op`）。
- **`WalkResult::interrupt()`** 用于提前终止整棵树（返回值会被逐层向上传播）；`skip()` 只跳过当前 op 的 region。

### 实测：一个「看起来没事」的 UB

`./ch8 walk-erase-parent` 用 `mod->walk<WalkOrder::PreOrder>` 删掉 `func.func` 然后 `return WalkResult::advance()`：

```text
$ ./ch8 walk-erase-parent
--- erasing a region-holding op during pre-order walk, then advancing
[listener] erased: func.return
[listener] erased: arith.muli
[listener] erased: arith.addi
[listener] erased: arith.constant
[listener] erased: arith.constant
[listener] block erased
[listener] erased: func.func
walk returned, module now:
module {
}
exit=0
```

它**没有崩**，也没有报错——访问已释放的 `Region` 恰好读到了还没被复用的内存。这比崩溃更危险：同一份代码在不同 allocator、不同优化级别下行为不同。要复现稳定的失败，靠的是 `WalkResult::skip()` 的正确写法，而不是「我跑了一次没崩」。

---

## 8.6 崩溃复现：四个真实后果

四个模式都在同一份 `ch8.cpp` 里，用 `./ch8 <mode>` 触发，assertions ON。

### ① `rewriter.eraseOp` 删还有用户的 op → assertion

```text
$ ./ch8 erase-uses
ch8: /home/ubuntu/llvm/trees/pr-ctpop/mlir/lib/IR/PatternMatch.cpp:156: virtual void mlir::RewriterBase::eraseOp(mlir::Operation*): Assertion `op->use_empty() && "expected 'op' to have no uses"' failed.
exit=134
```

这是**好**的失败：assertions 构建立刻停在你自己的调用点。

### ② 绕过 rewriter，直接 `op->erase()` → `report_fatal_error` + 诊断

```text
$ ./ch8 raw-erase-uses
loc("-":5:8): error: 'arith.addi' op operation destroyed but still has uses
LLVM ERROR: operation destroyed but still has uses
exit=134
```

源码在 `Operation.cpp:176-186`：先 `emitOpError` 并给每个 user 挂 note，再 `report_fatal_error`。区别在于 ① 是 assert（debug-only），② 是**release 构建也会触发**的 fatal——所以「我们发布版不开 assertion 就没事」是错的。

### ③ 手动 erase 后 insertion point 悬空 → 段错误

```text
$ ./ch8 stale-ip
--- setInsertionPoint(op); op->erase(); create<...>
Segmentation fault (core dumped)
exit=139
```

代码是 `rewriter.setInsertionPoint(dead); dead->erase(); rewriter.create<...>()`。`setInsertionPoint` 只是存了迭代器（8.4），`op->erase()` 不是 `rewriter.eraseOp`，所以没人修它。正确写法：`rewriter.eraseOp(dead)`，或删完立刻重设 insertion point。

### ④ RAUW 类型不匹配 → 静默坏 IR，只在 verifier 炸

```text
$ ./ch8 rauw-mismatch
loc("-":6:8): error: 'arith.muli' op operand #0 must be signless-non-zero-bitwidth-integer-like, but got 'f32'
--- replaceAllUsesWith(i32 value, f32 value)
[listener] inserted: arith.constant
[listener] modified: arith.muli
[listener] modified: arith.muli
module after (not verified yet):
...
    %4 = "arith.muli"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (f32, f32) -> i32
...
--- verify() now:
verify failed
```

`replaceAllUsesWith` 没有任何类型检查（8.2），listener 也照常收 `modified`。这是三类后果里最容易被忽略的一类：**没有崩溃、通知齐全、IR 已坏**。所以「跑一遍测试」不够，跑完必须 verify。

---

## 8.7 多线程：边界在哪里

`mlir/lib/Pass/Pass.cpp:849-855`：

```cpp
void OpToOpPassAdaptor::runOnOperation(bool verifyPasses) {
  if (getContext().isMultithreadingEnabled())
    runOnOperationAsyncImpl(verifyPasses);
  else
    runOnOperationImpl(verifyPasses);
}
```

也就是说：**一个 `func.func` 级别的 pipeline，默认会在多个 function 上并行跑**。这带来四条边界：

| 边界 | 规则 | 依据 |
|---|---|---|
| pass 实例 | 每个 op 一个 pass 实例（`OperationPass<func::FuncOp>` 按 op 克隆），所以 pass 的成员变量是**每线程**的 | `Pass.cpp:849-855` |
| `MLIRContext` | uniquing 有锁，**创建 type/attr 是线程安全的**；但 `loadDialect`、注册新 op、修改 dialect registry 不是 | `MLIRContext.h:163-178`（transient scope 的「单线程」前置条件就是这类约束的显式化） |
| IR 对象 | 同一 region 内的 op **不可**跨线程修改；并行单位是 `IsolatedFromAbove` 边界内的子树 | `OperationVerifier::verifyOnExit` 也用同一个边界并行（`Verifier.cpp:367`） |
| 诊断 | 并行发诊断必须经 `ParallelDiagnosticHandler` 设定 per-thread order，否则顺序不确定 | `Diagnostics.h:731`；`Threading.h:58-60` 的 `parallelForEach` 会自动装好 |

写代码时的判据：

- 你在 `OperationPass<func::FuncOp>` 里，就**只能**动这个 func 的 IR；`getContext()` 上只做「创建 attr/type」这类线程安全操作。
- 你要跨 function 改 IR（内联、DCE 全局符号），就不能在普通 pipeline 里并行做——要么用 module 级 pass，要么用 `-mlir-disable-threading` 下的串行语义验证逻辑，要么显式同步。
- `parallelForEach(ctx, range, fn)`（`Threading.h:135-160`）在 `isMultithreadingEnabled()==false` 或元素数 ≤1 时**自动退化为串行**（`Threading.h:51-56`）。这意味着「并行 bug 只在多核大输入上出现」——本地单函数测试永远测不出来。

**未实测**：本节结论来自源码与 MLIR 既有契约，本机没有做受控的并发竞态实验（需要专门的 stress harness 或 ThreadSanitizer 构建）。不要把「我跑过 `--mlir-disable-threading`」当成并发正确性的证据。

---

## 8.8 对比与取舍

| 场景 | 用这个 | 不要用 | 理由 |
|---|---|---|---|
| 普通 pass 里增删改 op | `IRRewriter`（`RewriterBase` 的具体实现） | `op->erase()` / 直接 `setOperand` | insertion point 维护 + 通知 |
| pattern 里改 IR | `PatternRewriter` | `IRRewriter` | pattern driver 靠 `PatternRewriter` 的 root-update 语义判断收敛 |
| 只改属性/operand | `modifyOpInPlace` | `op->setAttr` 直接改 | listener 需要 `modified` 才能让 analysis 失效 |
| 替换 op | `replaceOp` / `replaceOpWithNewOp` | 手动 RAUW + erase | 顺序（先通知 replaced 再改 uses）与 insertion point 都替你处理 |
| 遍历 + 删除 | `walk` + `skip()`（pre-order）或 post-order | 手写 `for (auto &op : block)` 并删除 | block 迭代器没有 early-inc 保护 |
| 改跨函数的结构 | module 级 pass / 串行 | func 级 pass 里摸别的 func | 并行边界 |
| 调试「谁改了 IR」 | `-debug-only=greedy-rewriter` / `-test-greedy-patterns="dump-notifications"` | 在代码里散点打印 | 前者是协议层，后者是猜测 |

---

## 8.9 自己编译实验程序（可复现）

本机 `BUILD_SHARED_LIBS=ON`，链接一行就够（`-fno-rtti` 必须，因为 LLVM 用 `-fno-rtti` 构建，否则 `typeinfo for mlir::RewriterBase` 未定义）：

```bash
BUILD=/home/ubuntu/llvm/builds/pr-ctpop
TREE=/home/ubuntu/llvm/trees/pr-ctpop
$BUILD/bin/clang++ -std=c++17 -fno-rtti -Wno-deprecated-declarations ch8.cpp -o ch8 \
  -I$TREE/mlir/include -I$BUILD/tools/mlir/include \
  -I$TREE/llvm/include -I$BUILD/include \
  -L$BUILD/lib -lMLIRIR -lMLIRParser -lMLIRSupport \
  -lMLIRArithDialect -lMLIRFuncDialect -lLLVMSupport -lLLVMDemangle \
  -Wl,-rpath,$BUILD/lib
```

两个编译期踩坑（都是本机实际遇到的）：

- 少了 `-fno-rtti`：`undefined reference to 'typeinfo for mlir::RewriterBase'`。
- 用 `rewriter.create<Op>(...)`：`warning: 'create' is deprecated: Use OpTy::create instead`（`Builders.h:508-509`）。24.0 起请写 `OpTy::create(rewriter, loc, ...)`。

---

## 8.10 踩雷集锦

1. **`notifyOperationInserted` 的签名。** 24.0.0git 上是 `(Operation*, OpBuilder::InsertPoint)`，一个参数的重载不存在。编译错误是 "does not override any member functions" + "hidden overloaded virtual function ... different number of parameters (2 vs 1)"，很容易被误读成「没加 `override`」。

2. **`eraseOp` 的 assert 只在 assertions 构建里。** release 构建下 `op->use_empty()` 不成立时会走到 `~Operation` 的 `report_fatal_error`——错误信息一样但栈更深、定位更难，而且**只要有 use 就必炸**，不是「偶发」。

3. **`setInsertionPoint` 之后手动 `op->erase()` → 段错误。** `IRRewriter::eraseOp` 会修 insertion point（`PatternMatch.cpp:159-161`），`Operation::erase` 不会。混用两个 API 就得到 `Segmentation fault (core dumped)`，没有任何诊断。

4. **`replaceAllUsesWith` 不查类型。** 实测把 `i32` 值换进 `f32` operand，通知齐全、无崩溃，直到 `verify()` 才报 `operand #0 must be signless-non-zero-bitwidth-integer-like, but got 'f32'`。RAUW 之后立刻 verify 是唯一可靠的防线。

5. **pre-order 删当前 op 不 `skip()`。** 8.5 实测「没崩」，但这是 UB；`Visitors.h:160-165` 明确要求 post-order 或 skip。别用「我这次没崩」说服自己。

6. **在 func 级 pass 里动别的 func。** pipeline 默认并行（`Pass.cpp:849-855`），这不是「可能」而是「多核大输入下必然」。需要跨函数改，就升到 module 级。

---

## 8.11 动手练习

**练习 8.1（必做）** 用 `-test-greedy-patterns="dump-notifications"` 跑三种 IR：fold 掉一个 op、in-place 改一个属性、删一个死 op。要求：为每种情况写下「应该出现哪几条通知、顺序如何」，再和实测对照。

**练习 8.2** 在 `ch8.cpp` 里加一个模式：`rewriter.replaceOpWithNewOp<arith::AddIOp>(...)` 后再 `eraseOp` 老 op 的 operand 定义。观察哪些通知出现、哪些不出现，并解释 `replaceAllOpUsesWith` 与 `eraseOp` 的分工。

**练习 8.3** 复现 8.6 的四个崩溃，并为每一个写出「最小修复」：① 先 RAUW；② 用 `rewriter.eraseOp`；③ 用 `rewriter.eraseOp` 或重设 insertion point；④ RAUW 后 `verify()`。

**练习 8.4（进阶）** 把 `walk-erase-parent` 改成正确写法（pre-order + `skip()`，或 post-order），再用 `--mlir-print-ir-after-all` 确认 IR 与通知都符合预期。然后刻意写回错误版本，用 `ASAN` 构建复现 use-after-free（本机默认构建无 ASAN，需要另配）。

---

## 8.12 本章重点整理

- use-list 是侵入式链表，`OpOperand` 本身是节点；销毁前必须 `use_empty()`，两处检查分别是 assert（`UseDefLists.h:197`）与 `report_fatal_error`（`Operation.cpp:176-186`）。
- `replaceAllUsesWith` 不查类型、不查数量；它只改指针，正确性交给 verifier。
- listener 四类通知有严格时序：`modified` 在修改前、`replaced` 在改 uses 前、`erased` 在删除前（且已无 uses）、`inserted` 带 `InsertPoint`。
- `eraseOp` 要求 `use_empty()` 并负责修 insertion point；`replaceOp` = 先 RAUW（逐 user 通知 modified）再 erase；`modifyOpInPlace` 是唯一的 in-place 入口。
- walk 删除当前元素：post-order 安全，pre-order 必须 `skip()`；`interrupt()` 终止整棵树。
- 并行 pass 的边界是 `IsolatedFromAbove`；`MLIRContext` 的 uniquing 线程安全，但 dialect 注册/IR 修改不是；`parallelForEach` 在关闭多线程时自动串行，所以并发 bug 只在生产规模出现。

## 8.13 自我检核

- [ ] 我能说出 `eraseOp` 与 `op->erase()` 的三处行为差异（assert、insertion point、通知）。
- [ ] 我能画出一次 `replaceOp` 产生的通知序列，并解释为什么 `modified` 落在 user 上。
- [ ] 我知道 `notifyOperationModified` 是在「改之前」还是「改之后」发出，并能说出这对方便 analysis 失效意味着什么。
- [ ] 我能解释 `WalkResult::skip()` 与 `interrupt()` 的区别，以及为什么 pre-order 删除必须配 `skip()`。
- [ ] 我能说出为什么 `replaceAllUsesWith` 之后必须 verify。
- [ ] 我能指出一个「在 func 级 pass 里跨函数改 IR」的具体错误场景，并给出两种修法。

## 8.14 延伸阅读

- **[MLIR Pattern Rewriting 文档](https://mlir.llvm.org/docs/PatternRewriter/)**：读 "RewriterBase" 与 "Listener" 两节；对照本章 8.3 的时序表，确认 `notifyOperationReplaced` 的「before uses changed」措辞。
- **[MLIR Walk 文档（Visitors.h 注释）](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/IR/Visitors.h)**：直接读 `walk` 的 doc comment（第 100-170 行）；本章 8.5 的三条规则全部来自这段注释。
- **[MLIR Pass Management](https://mlir.llvm.org/docs/PassManagement/)**：读 "Parallel Pass Execution" 一节；对照 `Pass.cpp:849-855`，理解为什么 func 级 pass 默认并行。
- **源码**：`mlir/test/lib/IR/DumpNotifications.h`（60 行的 listener 范本）、`mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp:51-132`（expensive checks：`pattern returned success but IR did not change`、`operation finger print changed`——注意后者由 `MLIR_ENABLE_EXPENSIVE_PATTERN_API_CHECKS` 编译开关控制，本机构建未开启，**未实测**）。

→ 下一章：[练习 A — IR 不变量压测](./practice-a-ir-invariants.md)
