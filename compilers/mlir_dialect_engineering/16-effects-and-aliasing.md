# Ch 16 — 副作用、别名与内存语义建模

> **目标**：把「这个 op 能不能被 CSE / DCE / 提到循环外 / 搬过另一条 store」从经验判断变成可查证的声明。读完你要能说清 `Pure` 与 `NoMemoryEffect` 的精确差别、`MemoryEffectOpInterface` 的 effect instance 由哪几部分组成、`AliasAnalysis::getModRef` 在什么情况下直接返回 `ModRef`，以及为什么 tensor 语义的 op 通常可以 `Pure`、buffer 语义之后就不行。
>
> **环境**：`/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，LLVM/MLIR `24.0.0git`，assertions ON。实验在 `/tmp/mlir-de-w5/effects/`；「错误标记 `Pure`」的实验另建了一个 out-of-tree 方言在 `/tmp/mlir-de-w5/wp/`（复制自 `mlir/examples/standalone`，只改了 `StandaloneOps.td`）。qtx 的实验用参考实现构建出的 `QTX=/tmp/qtx-build/bin/qtx-opt`；注意它**没有**注册 `-test-side-effects`（该 pass 属于 `mlir-opt` 的 test 集合），所以 qtx 的 effects 只能从 `.td` 与 `-cse` 行为两侧验证。
>
> **前置**：Ch 12（traits 与 interfaces 的生成机制）、Ch 15（类型）。如果你还分不清「trait」与「interface」，先补 Ch 12：本章会同时用到 `Pure`（trait list）和 `MemoryEffectOpInterface`（interface）。

## 为什么需要这个

MLIR 的优化器不认识你的方言。它只读两个东西：**traits** 和 **interfaces**。所以一个 op 的 effects 声明错误，不会在 parse 期报错，而是变成下面三种事故之一：

- **被 CSE 掉**：两个「看起来一样」的 op 合并成一个，但其中一个本该再写一次内存。本书实验里，一个错误标了 `Pure` 的 `inc` op 就这样消失了（见 3.4）。
- **被 DCE 掉**：op 没有 result 或 result 没人用，若声明为无副作用，`isOpTriviallyDead` 判定为可删（`mlir/lib/Interfaces/SideEffectInterfaces.cpp:35`），整条调用消失。
- **被提到不该执行的位置**：声明成 `AlwaysSpeculatable` 但实际可能 trap / 除以零 / 溢出 UB，hoist 之后程序从「可能崩」变成「一定崩」。

反过来，声明过于保守的代价是优化全灭：全部 op 都用 `MemoryEffects<[MemRead, MemWrite]>`，CSE 连两个 `arith.addi` 都不敢合并——因为 `isMemoryEffectFree` 一律返回 false。

本章要建立的能力是：**知道每个声明买到了什么、卖掉了什么**，并且能对照源码验证。

## 先建立直觉

effects 不是布尔值，是三层信息：

```text
第 3 层  可推测性（speculatable）     —— 能不能在「可能不执行」的位置执行？
   ▲
第 2 层  作用在哪（resource / value） —— 读写了哪块内存？哪个 operand？
   ▲
第 1 层  做了什么（Read/Write/Alloc/Free） —— 有没有碰内存？
```

`Pure` 是第 1 层 + 第 3 层的组合包，定义在 `mlir/include/mlir/Interfaces/SideEffectInterfaces.td:155`：

```tablegen
// Always speculatable operation that does not touch memory.  These operations
// are always legal to hoist or sink.
def Pure : TraitList<[AlwaysSpeculatable, NoMemoryEffect]>;
```

而 `NoMemoryEffect` 只是「第 1 层为空」（同文件 `:96`）：

```tablegen
// Op has no effect on memory but may have undefined behavior.
def NoMemoryEffect : MemoryEffects<[]>;
```

注释里的 "may have undefined behavior" 是整章最关键的一句：**`NoMemoryEffect` 不承诺可推测，`Pure` 才承诺**。`tosa.abs` 就选了前者（`mlir/include/mlir/Dialect/Tosa/IR/TosaOps.td:1381` 的 `[NoMemoryEffect]`），因为 `abs(i8 min)` 溢出是 UB。

tensor 语义与 buffer 语义的差别，用一张表建立直觉：

| | tensor 语义（`tensor<...>`） | buffer 语义（`memref<...>`） |
|---|---|---|
| 值是否可变 | 不可变，op 产生新值 | 可变，op 写进调用者的 buffer |
| 内存效果 | 无（值在 SSA 里） | 读 ins + 读/写 outs |
| 可推测性 | 通常可以（`RecursivelySpeculatable`） | 不行（`NotSpeculatable`） |
| CSE | 可以合并相同计算 | 只有纯读且中间无写才能合并 |

这不是约定，是 `linalg` 的真实实现：`mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp:1353` 的 `getGenericEffectsImpl` 只对 `MemRefType` 的 operand 发 effect，tensor operand 直接 `continue`；同文件 `:1385` 的 `getGenericSpeculatabilityImpl` 则写死「非纯 tensor 语义 → `NotSpeculatable`」。

## 底层机制

### 3.1 一个 effect instance 由什么组成

`mlir/include/mlir/Interfaces/SideEffectInterfaces.h:448` 把 `EffectInstance` 定义为模板别名：

```cpp
using EffectInstance = SideEffects::EffectInstance<Effect>;
```

其成员在 `:212` 起的类里：`effect`（`Allocate`/`Free`/`Read`/`Write` 之一）、`resource`（默认 `DefaultResource`）、`value`（`OpOperand*` / `OpResult` / `BlockArgument` / `SymbolRefAttr` 可选）、`stage`、`effectOnFullRegion`、`parameters`。四个 effect 的语义在 `:453–468` 写得很清楚，且都强调「只做这一件事」：

- `Allocate`：只分配，不产生可见的写入或解引用；
- `Write`：只修改，不产生可见的读取；
- `Read`：只解引用，不修改。

这个「只做一件事」的拆分是为了 alias 分析能逐项匹配。一个 op 同时读和写同一块 buffer，就要发两个 instance（`linalg` 的 init operand 正是如此，见 3.5 的实测）。

`resource` 是给「不是普通内存」的东西用的：`AutomaticAllocationScopeResource`（`:200`）表示栈式分配域。自定义 resource 的最大用途是让 alias 分析知道「这块资源不是可寻址内存」，从而在 `getModRef` 里被跳过（3.6）。

### 3.2 从 ODS 声明到接口实现

三种写法，生成物完全不同：

**(a) `MemoryEffects<[MemRead, MemWrite]>`**（trait 形式）：TableGen 生成 `getEffects` 的固定实现，每个 instance 用 `DefaultResource`、不带 value。`inc_correct`（本章实验方言）就是这样，`-test-side-effects` 的输出是「read on resource '<Default>'」而不是「read on op operand 0」——因为它没有绑定 operand。

**(b) `NoMemoryEffect`**：生成 `getEffects` 空实现。注意它**仍然实现** `MemoryEffectOpInterface`，所以 `hasNoEffect()` 返回 true，而不是「未知」。

**(c) `DeclareOpInterfaceMethods<MemoryEffectOpInterface>`**：只声明，要求你自己写 `getEffects`。`linalg` 用这种，因为它要按 operand 逐个判断 tensor/memref（3.5）。

接口本身提供的工具方法在 `mlir/include/mlir/Interfaces/SideEffectInterfaceBase.td:96`：

```cpp
    /// Returns true if this operation has no effects.
    bool hasNoEffect() {
      SmallVector<...> effects;
      getEffects(effects);
      return effects.empty();
    }
```

也就是说 `hasNoEffect()` 不是缓存字段，是**每次都调 `getEffects` 再判空**。这让「手写 `getEffects` 里临时判断 operand 类型」成为合法且常见的做法（`linalg` 依赖它）。

`RecursiveMemoryEffects`（`SideEffectInterfaces.td:99`）是另一条路径：op 自己不声明 effects，由子 op 决定。`linalg.matmul` 带这个 trait（`LinalgStructuredOps.td:33`），所以 `-test-side-effects` 会同时打印 "recursive memory effects" 和它自己的 effect 列表。

### 3.3 `isMemoryEffectFree` 与 `isPure`：两条不同的门

`mlir/lib/Interfaces/SideEffectInterfaces.cpp:380`：

```cpp
bool mlir::isMemoryEffectFree(Operation *op) {
  if (auto memInterface = dyn_cast<MemoryEffectOpInterface>(op)) {
    if (!memInterface.hasNoEffect())
      return false;
    // If the op does not have recursive side effects, then it is memory effect
    // free.
    if (!op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
      return true;
  } else if (!op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()) {
    // Otherwise, if the op does not implement the memory effect interface and
    // it does not have recursive side effects, then it cannot be known that the
    // op is moveable.
    return false;
  }
  // Recurse into the regions and ensure that all nested ops are memory effect
  // free.
```

三条分支对应三种命运：

1. 实现了接口且 `hasNoEffect()` → 无内存效果（若还带 recursive trait，继续递归子 op）。
2. 没实现接口、也没有 recursive trait → **false**（保守假设有副作用）。
3. 没实现接口但有 recursive trait → 递归看子 op。

第 2 条是新手最常踩的：**一个什么都不声明的新 op，在优化器眼里是「可能读写任何内存」**。所以「先不写 effects，能跑就行」会静默关掉所有优化，而且不会有任何 warning。

`isPure` 在 `:463`：

```cpp
bool mlir::isPure(Operation *op) {
  return isSpeculatable(op) && isMemoryEffectFree(op);
}
```

注释（`:461`）明确说它「replicates the `def Pure : TraitList`」且「has to be kept in sync manually」。这句注释本身就是设计教训：trait 与查询函数是两套真相，写方言时不要假设二者自动一致。

实测二者差别——同一段循环，`math.absi` 被提出去，`tosa.abs` 留在里面：

```bash
$BIN/mlir-opt /tmp/mlir-de-w5/effects/licm.mlir -loop-invariant-code-motion
```

```text
module {
  func.func @licm(%arg0: tensor<4xi8>) -> tensor<4xi8> {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %0 = math.absi %arg0 : tensor<4xi8>
    %1 = scf.for %arg1 = %c0 to %c4 step %c1 iter_args(%arg2 = %arg0) -> (tensor<4xi8>) {
      %2 = tosa.abs %arg0 : (tensor<4xi8>) -> tensor<4xi8>
      %3 = arith.addi %2, %0 : tensor<4xi8>
      %4 = arith.addi %arg2, %3 : tensor<4xi8>
      scf.yield %4 : tensor<4xi8>
    }
    return %1 : tensor<4xi8>
  }
}
```

原因在 `mlir/lib/Transforms/Utils/LoopInvariantCodeMotionUtils.cpp:117`：`moveLoopInvariantCode` 传给 driver 的谓词是 `[](Operation *op, Region *) { return isPure(op); }`。`tosa.abs` 只有 `NoMemoryEffect`，且它没有实现 `ConditionallySpeculatable`，因此 `isSpeculatable` 直接返回 false（`mlir/lib/Interfaces/SideEffectInterfaces.cpp:437`）。反过来，`math` 方言在基类里一次性给所有 op 加了 `Pure`（`mlir/include/mlir/Dialect/Math/IR/MathOps.td:21` 起的 `Math_Op`），所以 `math.absi` 天然可外提——两种方言，两种策略：`math` 假定「整数 abs 的边界行为可以接受」，TOSA 则逐 op 选择。**如果 `tosa.abs` 也标了 `Pure`，这段 IR 会把它提出循环——同时也把「溢出 UB 只在实际执行时发生」变成「循环前一定执行」**。

### 3.4 CSE：只问「有没有内存效果」，不问「可不可推测」

`mlir/lib/Transforms/Utils/CSE.cpp:264` 是 CSE 的门槛：

```cpp
  // Some simple use case of operation with memory side-effect are dealt with
  // here. Operations with no side-effect are done after.
  if (!isMemoryEffectFree(op)) {
    // TODO: Only basic use case for operations with MemoryEffects::Read can be
    // eleminated now. More work needs to be done for more complicated patterns
    // and other side-effects.
    if (!hasSingleEffect<MemoryEffects::Read>(op))
      return failure();
```

两个结论：

- 纯计算 op（`isMemoryEffectFree` 为真）直接走后面的「查重 → 删一个」逻辑，不看可推测性。所以 CSE 会给 `NoMemoryEffect` 的 op 合并权。
- 有内存效果的 op 只有在「只读」且「两个 op 之间没有其它有副作用的 op」时才可能合并（`hasOtherSideEffectingOpInBetween`，`:274`）。

四个实测，全部来自同一构建：

```bash
$BIN/mlir-opt /tmp/mlir-de-w5/effects/cse1.mlir -cse   # 两个相同的 arith.addi
$BIN/mlir-opt /tmp/mlir-de-w5/effects/cse2.mlir -cse   # 两条 load 之间有 store
$BIN/mlir-opt /tmp/mlir-de-w5/effects/cse3.mlir -cse   # 两个相同的 tensor 语义 matmul
$BIN/mlir-opt /tmp/mlir-de-w5/effects/cse4.mlir -cse   # 两个相同的 buffer 语义 matmul
```

结果（各取关键片段）：

```text
# cse1：两个 addi 合并
    %1 = arith.muli %0, %0 : i32

# cse2：store 隔开了两条 load，没有合并
    %0 = memref.load %arg0[%arg1] : memref<4xi32>
    memref.store %0, %arg0[%arg1] : memref<4xi32>
    %1 = memref.load %arg0[%arg1] : memref<4xi32>

# cse3：tensor 语义 matmul 被合并成一个
    %0 = linalg.matmul ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<8x4xf32>) outs(%arg2 : tensor<4x4xf32>) -> tensor<4x4xf32>
    %1 = arith.addf %0, %0 : tensor<4x4xf32>

# cse4：buffer 语义 matmul 两个都保留
    linalg.matmul ins(%arg0, %arg1 : memref<4x8xf32>, memref<8x4xf32>) outs(%arg2 : memref<4x4xf32>)
    linalg.matmul ins(%arg0, %arg1 : memref<4x8xf32>, memref<8x4xf32>) outs(%arg2 : memref<4x4xf32>)
```

注意 cse2 的对照：把中间的 `memref.store` 删掉，两条 `memref.load` 就会合并（`hasSingleEffect<Read>` 路径生效），实测 `cse` 后的 `loads2.mlir`：

```text
    %0 = memref.load %arg0[%arg1] : memref<4xi32>
    %1 = arith.addi %0, %0 : i32
```
**store 的存在是两个 load 不能合并的全部原因**——如果 `memref.store` 没声明 write effect，CSE 会直接合并，读到的就是过期值。

现在做「错误标 `Pure`」的实验。本章的 out-of-tree 方言里有两个语义相同的 op：

```tablegen
def Standalone_IncWrongOp : Standalone_Op<"inc_wrong", [Pure]> { ... }
def Standalone_IncCorrectOp : Standalone_Op<"inc_correct",
    [MemoryEffects<[MemRead, MemWrite]>]> { ... }
```

两者都接受 `memref` + `index`，语义都是「读出元素、加一、写回、返回旧值」。`standalone-opt` 本身没有 `-test-side-effects`，但可以把 `StandalonePlugin.so` 装进 `mlir-opt` 再跑：

```bash
$BIN/mlir-opt --load-dialect-plugin=/tmp/mlir-de-w5/wp-build/lib/StandalonePlugin.so \
  -test-side-effects /tmp/mlir-de-w5/effects/wp.mlir
```

输出先揭穿第一个（节选，省略 `note: see current operation` 行与未变化的输出）：

```text
wp.mlir:2:8: remark: operation has no memory effects
  %0 = standalone.inc_wrong %m[%i] : memref<4xi32>
wp.mlir:8:8: remark: found an instance of 'read' on resource '<Default>'
  %0 = standalone.inc_correct %m[%i] : memref<4xi32>
wp.mlir:8:8: remark: found an instance of 'write' on resource '<Default>'
  %0 = standalone.inc_correct %m[%i] : memref<4xi32>
```

然后 `-cse`：

```bash
/tmp/mlir-de-w5/wp-build/bin/standalone-opt /tmp/mlir-de-w5/effects/wp.mlir -cse
```

```text
module {
  func.func @wrong_pure(%arg0: memref<4xi32>, %arg1: index) -> i32 {
    %0 = standalone.inc_wrong %arg0[%arg1] : memref<4xi32>
    %1 = arith.addi %0, %0 : i32
    return %1 : i32
  }
  func.func @honest(%arg0: memref<4xi32>, %arg1: index) -> i32 {
    %0 = standalone.inc_correct %arg0[%arg1] : memref<4xi32>
    %1 = standalone.inc_correct %arg0[%arg1] : memref<4xi32>
    %2 = arith.addi %0, %1 : i32
    return %2 : i32
  }
}
```

`@wrong_pure` 里两次自增变成一次，`%1` 变成 `%0 + %0`；`@honest` 原样保留。**没有崩溃、没有 warning、verifier 也不会报错**——这正是 effects 声明错误最危险的形态：一个静默的语义删除。

### 3.5 `linalg` 如何把 tensor/buffer 差异编码进 effects

`mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp:1353`：

```cpp
static void getGenericEffectsImpl(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects,
    LinalgOp linalgOp) {
  for (auto [index, operand] : llvm::enumerate(linalgOp.getDpsInputs())) {
    if (!llvm::isa<MemRefType>(operand.getType()))
      continue;
    effects.emplace_back(MemoryEffects::Read::get(),
                         &linalgOp->getOpOperand(index), /*stage=*/0,
                         /*effectOnFullRegion=*/true,
                         SideEffects::DefaultResource::get());
  }
  for (OpOperand &operand : linalgOp.getDpsInitsMutable()) {
    if (!llvm::isa<MemRefType>(operand.get().getType()))
      continue;
    if (linalgOp.payloadUsesValueFromOperand(&operand)) {
      effects.emplace_back(MemoryEffects::Read::get(), &operand, ...);
    }
    effects.emplace_back(MemoryEffects::Write::get(), &operand, ...);
  }
}
```

三个细节：

1. **effect 带 value**：`&linalgOp->getOpOperand(index)` 是 `OpOperand*`，所以 `-test-side-effects` 能打印 "on op operand 0"。带 value 的 effect 让 alias 分析可以做「这个 op 是否影响这个 location」的精确判断。
2. **init operand 可能既要读又要写**：`linalg.matmul` 的 `outs` 既被读（累加初值）又被写。这就是实测里 operand 2 同时出现 read 和 write 的原因。
3. **tensor operand 完全跳过**：tensor 语义的 op 于是「零 effect」，配合 `:1385` 的 `RecursivelySpeculatable`，就获得了 `Pure` 待遇——尽管它没有真的标 `Pure` trait。

第 3 点解释了一个常见困惑：**为什么 tensor 语义的 `linalg.matmul` 能被 CSE，而它并没有 `Pure` trait**。因为 `isMemoryEffectFree` 只看接口实现，不看 trait 名字。

### 3.6 AliasAnalysis：`AliasResult` 与 `ModRef` 如何回答「能不能搬」

`mlir/include/mlir/Analysis/AliasAnalysis.h:28` 定义四个 Aliasing 结果：

```cpp
  enum Kind {
    NoAlias = 0,     // 完全不重叠
    MayAlias,        // 可能重叠（最不精确）
    PartialAlias,    // 有部分重叠
    MustAlias,       // 精确重叠
  };
```

`merge`（`:56`、实现 `AliasAnalysis.cpp:24`）是保守合并：`Partial + Must = Partial`，其余冲突一律 `MayAlias`。

`ModRefResult`（`:90`）是三个 bit 的组合：`NoModRef`、`Ref`、`Mod`、`ModRef`，并提供 `merge`/`intersect`。语义是「这个 op 对这块 location 有没有读/写」。

`AliasAnalysis` 是**多个实现的聚合器**（`:232`），`AliasAnalysis::AliasAnalysis(Operation *op)` 默认注册 `LocalAliasAnalysis`（`mlir/lib/Analysis/AliasAnalysis.cpp:77`）。所有查询走 `Concept` 虚接口（`:186`），所以下游可以插入更精确的别名分析而不改调用方。

真正干活的是 `LocalAliasAnalysis::getModRef`（`mlir/lib/Analysis/AliasAnalysis/LocalAliasAnalysis.cpp:481`），逻辑四步：

```cpp
  // Check to see if this operation relies on nested side effects.
  if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>()) {
    return ModRefResult::getModAndRef();
  }
  MemoryEffectOpInterface interface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!interface) {
    return ModRefResult::getModAndRef();
  }
  interface.getEffects(effects);
  ...
  for (const MemoryEffects::EffectInstance &effect : effects) {
    if (isa<MemoryEffects::Allocate, MemoryEffects::Free>(effect.getEffect()))
      continue;
    AliasResult aliasResult = AliasResult::MayAlias;
    if (Value effectValue = effect.getValue())
      aliasResult = alias(effectValue, location);
    else if (!effect.getResource()->isAddressable())
      aliasResult = AliasResult::NoAlias;
  ...
```

四个关键判断，每一个都是方言设计要配合的：

1. **有 recursive trait → 直接 `ModAndRef`**。所以 `linalg`（带 `RecursiveMemoryEffects`）对任何 location 都保守返回读写；这也是 `linalg` 上做 alias 级优化的难点。
2. **没有接口 → 直接 `ModAndRef`**。再次说明「什么都不声明」是最差选择。
3. **Allocate/Free 跳过**：分配和释放不算「修改该 location 的内容」，注释在 `AliasAnalysis.h:257` 解释过：`allocate`/`free` 没有 mod-ref 行为，但变换必须保持 allocate/free 与读写之间的顺序。
4. **不带 value 的 effect 只在 resource 非可寻址时才跳过**，否则 `MayAlias`。这解释了为什么「手写 `MemoryEffects<[MemRead]>`」比「给每个 operand 绑定 effect」保守得多。

### 3.7 `-test-side-effects`：把声明打印出来

`mlir-opt` 的 `-test-side-effects`（`mlir/test/lib/IR/TestSideEffects.cpp`）遍历每个实现 `MemoryEffectOpInterface` 的 op，打印 effect 类型、value（operand/result/block argument）、resource 与 parameters。实测一段同时含 tensor/buffer `linalg` 与 `memref` 读写的 IR（节选，省略 `note` 行与部分重复行）：

```bash
$BIN/mlir-opt /tmp/mlir-de-w5/effects/eff.mlir -test-side-effects
```

```text
eff.mlir:3:8: remark: recursive memory effects
  %0 = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
eff.mlir:3:8: remark: operation has no memory effects
  %0 = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%c : tensor<4x4xf32>) -> tensor<4x4xf32>
eff.mlir:7:3: remark: found an instance of 'read' on op operand 0, on resource '<Default>'
  linalg.matmul ins(%a, %b : memref<4x8xf32>, memref<8x4xf32>) outs(%c : memref<4x4xf32>)
eff.mlir:7:3: remark: found an instance of 'read' on op operand 1, on resource '<Default>'
eff.mlir:7:3: remark: found an instance of 'read' on op operand 2, on resource '<Default>'
eff.mlir:7:3: remark: found an instance of 'write' on op operand 2, on resource '<Default>'
eff.mlir:11:8: remark: found an instance of 'read' on op operand 0, on resource '<Default>'
  %0 = memref.load %m[%i] : memref<4xi32>
eff.mlir:12:3: remark: found an instance of 'write' on op operand 1, on resource '<Default>'
  memref.store %0, %m[%i] : memref<4xi32>
```

同一行号出现「recursive memory effects」和「has no memory effects」两条不矛盾：前者说它把效果委托给子 op，后者说它自己（对 tensor 语义）没发任何 effect。

### 3.8 qtx 的 effects 表

`qtx` 的六个 op（含 `qtx.constant`；spec 的版本路线写的是「5 个 op」，实际 ODS 里有 6 个）在 `.td` 里全部声明 `Pure`：

| op | 声明位置 | traits | 可推测 | 内存效果 | 依据 |
|---|---|---|---|---|---|
| `qtx.constant` | `qtx/include/qtx/IR/QtxOps.td:21` | `Pure, ConstantLike` | 是 | 无 | 只是 materialize 一个 `DenseElementsAttr` |
| `qtx.quantize` | `:54` | `Pure` | 是 | 无 | 溢出按饱和定义，无 UB |
| `qtx.dequantize` | `:90` | `Pure` + `InferTypeOpInterface` | 是 | 无 | 纯算术 |
| `qtx.add` | `:123` | `Pure` + `InferTypeOpInterface` | 是 | 无 | wrap-around 是定义好的行为 |
| `qtx.requantize` | `:158` | `Pure` | 是 | 无 | 中间值用 f64，饱和有定义 |
| `qtx.matmul` | `:191` | `Pure` + `InferTypeOpInterface` | 是 | 无 | i32 累加 + 结果饱和 |

「`Pure` 声明是否真的被优化器接受」可以用 `-cse` 从另一侧验证：两个相同的 `qtx.quantize` 被合并成一个，随后两个 `qtx.dequantize` 也合并（实测 `qtx-opt`）：

```bash
$QTX /tmp/mlir-de-w5/effects/qcse.mlir -cse
```

```text
module {
  func.func @cse_quantize(%arg0: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = qtx.quantize %arg0 : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
    %1 = qtx.dequantize %0 : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> -> tensor<2x4xf32>
    %2 = arith.addf %1, %1 : tensor<2x4xf32>
    return %2 : tensor<2x4xf32>
  }
}
```

这张表能站住，唯一原因是 **spec 把所有边界行为写死了**：`quantize` 饱和、`add` 回绕、`matmul` 结果饱和、`requantize` 用 f64 避免二次舍入。任何一条改成 UB，对应 op 就必须降级成 `[NoMemoryEffect]`，否则 hoist 会把 UB 从「可能发生」变成「一定发生」。

**bufferize 之后为什么不行**：`qtx` 不实现 `BufferizableOpInterface`（Ch 22），所以不存在「qtx op 直接吃 `memref`」的形态；一旦 lower 成 `linalg`，效果就由 `linalg` 的实现接管——buffer 语义下 init operand 变成了 `read + write`，op 也就从「可推测」变成 `NotSpeculatable`（`LinalgOps.cpp:1385`）。**同一个数值语义，在 tensor 世界是 `Pure`，在 buffer 世界不是**，因为后者改变了「谁拥有这个值」。

## 踩雷集锦

**1. 「没有内存写」= 可以 `Pure`。** 这是本章最贵的误解。`Pure` 还要求可推测；`tosa.abs` 只敢写 `[NoMemoryEffect]`，因为 `abs(i8 min)` 溢出 UB。误标 `Pure` 的后果不是 CSE 出错，而是 hoist/预测执行把 UB 提前（3.3 的 LICM 实测是照妖镜：`math.absi` 被提出、`tosa.abs` 留下；把 `tosa.abs` 改成 `Pure` 后，按同一 `isPure` 谓词它就会被提出循环——这一变体未实测，但谓词逻辑见 3.3）。

**2. 什么都不声明，以为「默认没副作用」。** `isMemoryEffectFree` 对「没有接口、没有 recursive trait」的 op 返回 **false**（`SideEffectInterfaces.cpp:388`）。结果是所有优化静默关闭，且没有任何诊断。新 op 的第一版就应该把 effects 写全，哪怕先写得保守。

**3. 手写 `getEffects` 但不绑定 value。** 发 `MemRead` 而不带 `OpOperand*`，`LocalAliasAnalysis::getModRef` 会落到「无 value + 可寻址 resource → MayAlias」（`LocalAliasAnalysis.cpp:518`），等价于「可能影响任何内存」。想让 alias 分析帮你，必须把 effect 绑到具体 operand。

**4. 反向错误：读写都声明成 `MemoryEffects<[MemRead, MemWrite]>` 却忘了 operand 级信息，还指望 CSE 合并纯读。** `hasSingleEffect<Read>` 要求「只有一个 read effect」，多声明一个 write 就永远不满足，纯读合并路径直接失效。

**5. 给带 `RecursiveMemoryEffects` 的 op 再手写 effects。** `LocalAliasAnalysis` 一看到 recursive trait 就返回 `ModAndRef`（`mlir/lib/Analysis/AliasAnalysis/LocalAliasAnalysis.cpp:486`），你手写的精确 effect 完全不会被 alias 分析使用（但 `-test-side-effects` 仍会打印，制造「我声明了」的错觉）。

**6. 认为 CSE 会检查可推测性。** 不会。`CSE.cpp:264` 只问 `isMemoryEffectFree`。所以「不可推测但无内存效果」的 op 会被 CSE 合并——通常没问题（合并只是少算一次），但如果这个 op 有隐藏状态（随机数、计数器），语义就变了。这类 op 应该声明 `MemoryEffects<[MemRead]>` 之类的假效果，或干脆不实现接口。

## 对比与取舍

| 场景 | 选 | 不选 | 理由 |
|---|---|---|---|
| 纯算术、无 UB | `Pure` | `NoMemoryEffect` | 买到 hoist/speculate；`arith`/`qtx` 全线如此 |
| 有 UB 的数值 op | `[NoMemoryEffect]` | `Pure` | `tosa.abs`、`tosa.rescale`（文档明确写 UB） |
| 有隐藏状态（RNG、计数器） | 声明假 read effect 或不实现接口 | `Pure` | CSE 不会问可推测性 |
| 写调用者 buffer | `MemoryEffects<[MemRead, MemWrite]>` + operand 级 value | `NoMemoryEffect` | buffer 语义必然有内存效果 |
| 需要被 alias 分析精确处理 | 手写 `getEffects` 并绑定 `OpOperand*` | 不带 value 的粗粒度 effect | 无 value 时退化为 MayAlias |
| 需要递归聚合子 op 效果 | `RecursiveMemoryEffects` | 手写 effects | 但注意 alias 分析会对它直接返回 ModAndRef |

## 动手练习

1. 把 `/tmp/mlir-de-w5/wp/include/Standalone/StandaloneOps.td` 里的 `inc_wrong` 改成 `[NoMemoryEffect]`，重跑 `-cse`，解释结果与 `[Pure]` 版本的差别（提示：CSE 只看第一层）。
2. 给 `inc_correct` 换成手写 `getEffects` 并绑定 `OpOperand*`，重跑 `-test-side-effects`，确认输出从 "on resource" 变成 "on op operand 0"。
3. 用 `-loop-invariant-code-motion` 做一个反例：在标量循环里放 `%q = arith.divsi %a, %b`（`%b` 是循环不变量），观察 `%q` 被提到循环外；若 `%b == 0`，trap 从「每次迭代可能发生」变成「循环前一定发生」。解释为什么这在 IR 语义上仍算「正确」（除零是 UB，`arith` 全线 `Pure`），以及真实编译器为什么要先用 guard 包住它。
4. 读 `mlir/test/Dialect/Bufferization/side-effects.mlir`，挑三个 op，用 `-test-side-effects` 复现它们的声明，并说明每个 op 属于 tensor 还是 buffer 语义。
5. 给 `qtx.matmul` 设计一个「允许溢出 UB」的变体（假设为了性能），写出它的 trait、它必须放弃哪些优化、以及需要补哪条负控测试。

## 本章重点整理

- `Pure` = `AlwaysSpeculatable` + `NoMemoryEffect`；`NoMemoryEffect` 只承诺「不碰内存」，不承诺可推测。
- `isMemoryEffectFree` 对「无接口、无 recursive trait」的 op 返回 false；不声明 effects = 假设有副作用。
- `hasNoEffect()` 是每次调用 `getEffects()` 再判空，不是缓存字段；手写 `getEffects` 可以按 operand 类型动态决定。
- CSE 的门槛是 `isMemoryEffectFree`，只有纯读 op 才额外做「中间无副作用」检查。
- tensor 语义的 `linalg` op 零 effect + `RecursivelySpeculatable`，所以能被 CSE；buffer 语义则 `read+write` + `NotSpeculatable`。
- `AliasAnalysis` 是聚合器，`LocalAliasAnalysis` 对 recursive/无接口 op 直接返回 `ModAndRef`；只有绑定 value 的 effect 才有精确 alias。
- `qtx` 全 `Pure` 的前提是所有溢出行为都有定义；bufferize 之后这个前提不再成立。

## 自我检核

- [ ] 我能不看笔记说出 `Pure` 与 `NoMemoryEffect` 的差集，并各举一个真实 op。
- [ ] 我能解释为什么 `tosa.abs` 不能标 `Pure`，以及误标后 `-licm` 会做什么。
- [ ] 我知道「不声明 effects」在优化器眼里是什么语义，以及后果。
- [ ] 我能预测 `-cse` 对「两条 load + 中间 store」与「两条 load 无 store」的不同处理，并指出源码位置。
- [ ] 我能解释 `linalg.matmul` 在 tensor 与 buffer 语义下 effect 列表的差异，以及 `outs` 为什么可能同时 read 和 write。
- [ ] 我能说出 `LocalAliasAnalysis::getModRef` 在什么情况下直接返回 `ModAndRef`（至少两种）。
- [ ] 我能给出 `qtx` 全 `Pure` 成立的完整前提，并指出 bufferize 后哪一条失效。

## 延伸阅读

- **`mlir/include/mlir/Interfaces/SideEffectInterfaces.td`（本树，96 / 145 / 155 行）**：`NoMemoryEffect`、`AlwaysSpeculatable`、`Pure` 的定义，三行注释解释全部设计意图。
- **`mlir/lib/Interfaces/SideEffectInterfaces.cpp`（本树，380 / 463 行）**：`isMemoryEffectFree` 与 `isPure` 的实现，重点看两处「无接口 → false」的保守分支。
- **`mlir/lib/Analysis/AliasAnalysis/LocalAliasAnalysis.cpp`（本树，481 行起）**：`getModRef` 的完整四步逻辑，是理解「effect value 决定 alias 精度」的唯一入口。
- **`mlir/lib/Transforms/Utils/CSE.cpp`（本树，264 行）**：CSE 的门槛，10 行代码解释了为什么 effects 声明直接决定优化能力。
- **[MLIR Side Effects documentation](https://mlir.llvm.org/docs/DefiningDialects/Operations/#side-effects)**：官方对 effect 三段式的说明，对照 `-test-side-effects` 的输出读。
- **[MLIR Bufferization](https://mlir.llvm.org/docs/Bufferization/)**：为什么 tensor 语义可以 `Pure`、buffer 语义不行，在 one-shot bufferize 的所有权模型里有系统解释；Ch 22 会回来。
- **`mlir/include/mlir/Analysis/AliasAnalysis.h`（本树，26–160 行）**：`AliasResult` 四值与 `ModRefResult` 的位组合，读完能自己实现一个 `AnalysisT`。

→ 下一章：[Ch 17 — Fold、canonicalize、CSE 与收敛](./17-folding-and-canonicalization.md)
