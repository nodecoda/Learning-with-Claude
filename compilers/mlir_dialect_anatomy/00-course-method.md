# Ch 00 方言是契约：七刀解剖法与证据协议

> **目标**：建立本课的方法论。学完本章，你能用同一套“七刀”框架解剖任何 MLIR 方言，判断一段 IR 处在哪一层、守什么契约、下一步被谁消费；也知道每个断言该怎么验证，而不是靠记忆。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`，x86-64 Linux。

## 为什么需要这个？

你已经学过 [`mlir_core`](../mlir_core/README.md)：知道 Operation/Block/Region、Pass、ODS、Conversion，也能跑 `mlir-opt`。为什么还要换一种学法？

因为“知道 API”和“读懂方言”是两种能力：

- 知道 API，让你写出一个能跑的 pass。
- 读懂方言，让你在 verifier 报错、lowering 静默跳过、tiling 结果错、GPU kernel 结果不对时，定位到**契约层**。

举个本课会反复出现的例子。下面三段 IR 都在描述“一块 4×8 的 f32”：

```mlir
func.func @value() -> tensor<4x8xf32> {
  %t = tensor.empty() : tensor<4x8xf32>
  return %t : tensor<4x8xf32>
}

func.func @memory() -> memref<4x8xf32> {
  %m = memref.alloc() : memref<4x8xf32>
  return %m : memref<4x8xf32>
}

llvm.func @stack() -> !llvm.ptr {
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %p = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
  llvm.return %p : !llvm.ptr
}
```

它们不是“同一个东西的三种写法”。它们是三个不同的层在回答同一个问题，而每一层**只被允许知道一部分事实**：

| 维度 | `tensor.empty` | `memref.alloc` | `llvm.alloca` |
|---|---|---|---|
| 是否分配 | 不分配；内容未定义 | 分配一块可寻址内存 | 在栈上分配 |
| 形状信息 | 完整 shape（静态/动态） | 完整 shape + layout | 没有 shape，只有字节数 |
| 布局 | 没有布局概念 | strided layout、memory space | 目标 ABI 决定 |
| 生命周期 | 由 bufferization 决定 | `dealloc` 或作用域 | 函数返回即失效 |
| 典型消费者 | `linalg` 的 `outs`、bufferization | `memref.load/store`、`subview` | `llvm.load/store`、GEP |
| 典型错误 | 把 `empty` 当 `alloc` | 把 `subview` 的 stride 写错 | GEP 的 source element type 写错 |

**方言边界不是语法分类，而是“这一层允许知道什么”。** 这句话是本课的主线。你把 `tensor.empty` 当 `alloc`，就会问“为什么它不分配”；你把 `memref` 当 `tensor` 的别名，就会问“为什么不能直接做 tiling”。这些问题都不是 API 问题，是契约问题。

## 先建立直觉：方言像海关，不像字典

把编译想成一条跨境物流：

```text
源语义
  │  tensor + linalg        值语义：有形状，没有地址
  ▼
内存与循环
  │  memref + scf           有地址、有布局、有循环结构
  ▼
标量与跳转
  │  arith + cf             只剩标量运算和基本块
  ▼
机器
  │  llvm                   iN / ptr / struct，ABI 固定
  ▼
LLVM IR
```

每个方言是一道海关，检查三件事：

1. **你带的东西类型对不对**（类型契约）。
2. **你对这些东西的承诺对不对**（语义契约）。
3. **你下一站去哪、需不需要报关**（出口契约）。

“字典”式学习是背每个 op 的名字和参数；“海关”式学习是问：这个 op 在这一层合法吗？它承诺了什么？谁有权消费它？

## 方言的四类契约

| 契约 | 它回答的问题 | 例子 | 违反后的症状 |
|---|---|---|---|
| **类型契约** | 这一层允许出现哪些类型？ | `tensor<4x8xf32>`、`memref<4x8xf32, strided<[8, 1]>>`、`!llvm.ptr` | verifier 报 “expected ... but got ...” |
| **语义契约** | 这个 op 对值/内存/控制流承诺了什么？ | `tensor.empty` 内容未定义；`linalg.matmul` 累加；`scf.for` 的 `iter_args` | 结果错，但 IR 能 parse |
| **变换契约** | 谁能被 tiling/fusion/vectorization/bufferization？ | `TilingInterface`、`BufferizableOpInterface`、`LoopLikeOpInterface` | pass 静默跳过，或变换后语义变了 |
| **出口契约** | 降到哪个方言、经过哪个 pass？ | `llvm` 是 `mlir-translate` 的唯一入口；`gpu` 降到 NVVM/ROCDL/SPIRV | 到不了后端，或 ABI 对不上 |

四类契约里，**类型和语义是“读”出来的，变换和出口是“跑”出来的**。所以本课每章都同时要源码坐标和可复现实验。

## 七刀解剖法

每章都用同一把手术刀，方便横向对比。七刀的顺序不是随意的：前四刀建立“它是什么”，后三刀建立“它怎么被用”。

| # | 刀 | 看什么 | 去哪看 | 产出 |
|---|---|---|---|---|
| 1 | **类型与不变量** | 新增/约束了哪些类型？哪些组合非法？ | `mlir/include/mlir/Dialect/<X>/IR/*Types.td`、`*Ops.td` 的 type constraints | 一张合法/非法类型组合表 |
| 2 | **op 语义族** | 按语义分类：数据搬运、计算、结构、查询 | `*Ops.td` 的 `summary`/`description` | 一张按族分组的 op 表 |
| 3 | **ODS / verifier / trait** | 约束写在哪个 `.td`？verifier 守什么？trait 改变什么语义？ | `*Ops.td`、`*Ops.cpp` 的 `verify()`、`Trait` 定义 | verifier 守的每条不变量 |
| 4 | **interfaces** | 实现谁、被谁消费？ | `*Interfaces.td`、`DeclareOpInterfaceMethods`、`lib/Dialect/<X>/` | 一张接口消费图 |
| 5 | **canonicalize / fold / CSE** | 哪些 op 会折叠？合法性条件是什么？ | `getCanonicalizationPatterns`、`fold()`、`mlir/test/Dialect/<X>/canonicalize.mlir` | 一张折叠规则表 |
| 6 | **典型变换与 pipeline** | tiling、fusion、vectorization、bufferization、lowering 各在哪层 | `lib/Dialect/<X>/Transforms/`、`lib/Transforms/` | 一条可跑 pipeline |
| 7 | **lowering 出口与源码坐标** | 降到哪个方言、经过哪些 pass、源码在哪 | `lib/Conversion/<X>To<Y>/` | 一条到目标方言的路径 |

### 第 1 刀：类型与不变量

先看类型，不要先看 op。类型决定了这个方言“能表示什么”，op 只是“怎么操作”。

比如 `memref` 的类型不是“一个数组”，而是：

```mlir
memref<4x8xf32, strided<[8, 1], offset: 0>, 3>
```

它同时编码了 shape（`4x8`）、元素类型（`f32`）、布局（`strided<[8, 1]>`）、offset（`0`）、memory space（`3`）。这些不是注释，是 verifier 和 lowering 都要读的契约。

**看什么**：`*Types.td` 的 `TypeDef`、`*Ops.td` 里的 `TypeConstraint`、`mlir/include/mlir/IR/BuiltinTypes.td`。

### 第 2 刀：op 语义族

不要按字母背 op。按语义分族：

- **数据搬运**：`tensor.extract_slice`、`memref.subview`、`vector.transfer_read`、`llvm.load`。
- **计算**：`arith.addi`、`linalg.matmul`、`vector.contract`、`llvm.add`。
- **结构**：`scf.for`、`cf.br`、`func.func`、`gpu.launch`。
- **查询/元信息**：`tensor.dim`、`memref.dim`、`tensor.rank`、`gpu.thread_id`。

分族之后，你会发现很多 op 是“同一语义在不同层的实现”。这正是横向对比的入口。

### 第 3 刀：ODS / verifier / trait

ODS 是方言的“声明式合同”，verifier 是“运行时检查”，trait 是“可复用的语义标签”。

```mlir
// ODS 里的 Tensor_EmptyOp
def Tensor_EmptyOp : Tensor_Op<"empty",
    [Pure,
     DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, [
       "reifyResultShapes"]>]> {
  let arguments = (ins Variadic<Index>:$dynamicSizes);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "`(`$dynamicSizes`)` attr-dict `:` type($result)";
}
```

这段声明告诉你三件事：

1. 它是 `Pure` 的（没有副作用，可折叠、可 CSE）。
2. 它实现 `ReifyRankedShapedTypeOpInterface`，所以 `tensor.dim` 可以问它“第 i 维多大”。
3. 动态尺寸参数的数量必须和类型的动态维数一致——这是 verifier 的事。

**看什么**：`*Ops.td` 的 trait 列表、`*Ops.cpp` 的 `verify()`、`mlir/include/mlir/IR/OpBase.td` 的 trait 定义。

### 第 4 刀：interfaces

interface 是方言之间的“插座”。一个 op 实现某个 interface，就意味着某个 pass 可以把它当成那个 interface 来变换。

本课会反复出现的四个：

| Interface | 它承诺什么 | 典型实现者 | 典型消费者 |
|---|---|---|---|
| `DestinationStyleOpInterface` | 有 `ins`/`outs`，写到目的地 | `linalg`、`tensor` 的部分 op | bufferization、tiling |
| `TilingInterface` | 可以被切分成 tile | `linalg`、`tensor.pad` 等 | tile/fuse/vectorize |
| `BufferizableOpInterface` | 可以被 bufferize | `tensor`、`linalg`、`arith` 等 | one-shot-bufferize |
| `LoopLikeOpInterface` | 是一个循环，可查询/替换循环体 | `scf.for`、`scf.forall`、`affine.for` | loop fusion、LICM、lowering |

**看什么**：`mlir/include/mlir/Dialect/<X>/IR/*Interfaces.td`、`DeclareOpInterfaceMethods`、`mlir/lib/Dialect/<X>/` 里的 interface 实现。

### 第 5 刀：canonicalize / fold / CSE

折叠规则是“方言自己承认的等价变换”。读懂它们，你就知道哪些 IR 是“规范形式”，哪些是“临时形式”。

`tensor.empty` 的三条 canonicalization（`TensorOps.cpp:1158-1278`）：

- `tensor.dim(tensor.empty(%n))` → `%n`（`FoldEmptyTensorWithDimOp`）。
- `tensor.cast(tensor.empty(...))` → 新的 `tensor.empty`，尽量把动态维推成静态维（`FoldEmptyTensorWithCastOp`）。
- `tensor.empty(%n, %c5) : tensor<?x?xf32>` → `tensor.empty(%n) : tensor<?x5xf32>`（`ReplaceEmptyTensorStaticShapeDims`）。

**看什么**：`getCanonicalizationPatterns`、`fold()`、`mlir/test/Dialect/<X>/canonicalize.mlir`。

### 第 6 刀：典型变换与 pipeline

同一个方言，在不同 pipeline 里会被不同的 pass 消费。你要能回答：

- 这个方言的 op 在 tiling 时怎么被切？
- fusion 的合法性由谁判断？
- vectorization 从哪个入口进？
- bufferization 在哪里发生？

**看什么**：`lib/Dialect/<X>/Transforms/`、`lib/Transforms/`、`mlir/test/Dialect/<X>/` 下的 transform 测试。

### 第 7 刀：lowering 出口与源码坐标

最后问：它降到哪？

- `tensor` → `memref`（bufferization）→ `llvm`。
- `linalg` → `scf`/`affine`/`vector` → `llvm`。
- `vector` → `llvm`/`scf`/`gpu`。
- `gpu` → `nvvm`/`rocdl`/`spirv`。
- `llvm` → LLVM IR（`mlir-translate`）。

**看什么**：`lib/Conversion/<X>To<Y>/`、`mlir/test/Conversion/<X>To<Y>/`。

## 每章的交付物

每章至少留下四样东西：

1. **契约表**：这个方言允许什么、禁止什么。
2. **op 语义族表**：按族分组，不按字母。
3. **interface 消费图**：谁实现、谁消费。
4. **一条可复现实验**：命令、输入、输出、错误信息。

外加三个问题的答案：

- 这个方言的最小合法 IR 长什么样？
- 它的 verifier 在守什么？
- 它被谁消费、降到哪里？

## 证据协议

本课的所有断言分三档：

| 标签 | 含义 | 例子 |
|---|---|---|
| `实测` | 本机命令的真实输出 | `mlir-opt` 的 round-trip、verifier 报错、`mlir-translate` 的 LLVM IR |
| `源码依据` | 对照 24.0.0git 源码的 `文件:行号` | `TensorOps.td:264`、`TensorOps.cpp:1103` |
| `guided` | 需要 assertions 构建、GPU、额外设置；本课不伪造输出 | GPU PTX/SASS、需要特定 target 的实验 |

三条纪律：

1. **版本钉死**：所有源码坐标以 `7c7a9072f736`（2026-11-20）为准。行号会漂移，定位时用“commit + 文件 + 函数名 + 行号”，行号只作辅助。
2. **不把“我记得”写成“源码说”**：没把握就查，查不到就降级措辞或标 `guided`。
3. **命令可复制**：所有实验用同一套工具链。

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --version
# LLVM (http://llvm.org/):
#   LLVM version 24.0.0git
#   Optimized build with assertions.
```

## 一个完整的解剖示例：`tensor.empty`

在进入 Part 1 之前，先用七刀快速过一遍 `tensor.empty`，让你看到“解剖”长什么样。

### 第 1 刀：类型与不变量

```mlir
%t = tensor.empty() : tensor<4x8xf32>          // 0 个动态维，0 个动态尺寸
%u = tensor.empty(%n) : tensor<?x8xf32>        // 1 个动态维，1 个动态尺寸
```

不变量：**动态尺寸参数的数量必须等于类型的动态维数**。

### 第 2 刀：op 语义族

它属于“数据搬运/构造”族，不是计算，也不是内存分配。它只做一件事：在 IR 里物化一个 shape，内容不保证。

### 第 3 刀：ODS / verifier

源码依据：`mlir/include/mlir/Dialect/Tensor/IR/TensorOps.td:264-267`。

```tablegen
def Tensor_EmptyOp : Tensor_Op<"empty",
    [Pure,
     DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface, [
       "reifyResultShapes"]>]> {
```

verifier 在 `mlir/lib/Dialect/Tensor/IR/TensorOps.cpp:1103`：

```cpp
LogicalResult EmptyOp::verify() {
  return verifyDynamicDimensionCount(getOperation(), getType(),
                                     getDynamicSizes());
}
```

把静态维写成动态尺寸，verifier 会直接拒绝：

```bash
cat > /tmp/empty-bad.mlir <<'MLIR'
func.func @bad(%n: index) -> tensor<4x8xf32> {
  %t = tensor.empty(%n) : tensor<4x8xf32>
  return %t : tensor<4x8xf32>
}
MLIR
"$MLIR/mlir-opt" /tmp/empty-bad.mlir
```

```text
/tmp/empty-bad.mlir:2:8: error: 'tensor.empty' op incorrect number of dynamic sizes, has 1, expected 0
  %t = tensor.empty(%n) : tensor<4x8xf32>
       ^
/tmp/empty-bad.mlir:2:8: note: see current operation: %0 = "tensor.empty"(%arg0) : (index) -> tensor<4x8xf32>
```

这条错误就是契约：**`tensor<4x8xf32>` 没有动态维，所以不允许任何动态尺寸。**

### 第 4 刀：interfaces

`tensor.empty` 实现 `ReifyRankedShapedTypeOpInterface`，所以 `tensor.dim` 可以问它“第 i 维多大”，并在 canonicalize 时被折叠掉。

注意：它**不**实现 `DestinationStyleOpInterface`。实现 DPS 的是它的消费者——`linalg` op 用 `tensor.empty` 作为 `outs`，自己实现 DPS。

### 第 5 刀：canonicalize

三条规则（`TensorOps.cpp:1158-1278`）：

- `tensor.dim(tensor.empty(%n))` → `%n`。
- `tensor.cast(tensor.empty(...))` → 新的 `tensor.empty`，把能静态化的维推成静态。
- `tensor.empty(%n, %c5) : tensor<?x?xf32>` → `tensor.empty(%n) : tensor<?x5xf32>`。

### 第 6 刀：典型变换

- 作为 `linalg` 的 `outs`，参与 tiling。
- 作为 `tensor.insert_slice` 的目的地。
- 在 bufferization 时被替换。

### 第 7 刀：lowering

`TensorOps.td:281-282` 的 ODS 描述写得很清楚：

> Note: This op can be lowered to a `bufferization.alloc_tensor`, at which point it turns into an explicit buffer allocation.

也就是：`tensor.empty` → `bufferization.alloc_tensor` → `memref.alloc`（或者被分析消掉）。这就是 Part 1 的主线。

## 课程地图与阅读顺序

全课 39 章 + 6 个练习 + 1 个 Final，按依赖关系读：

```text
Part 0（方法与底座）
   │
   ▼
Part 1（tensor / memref / bufferization）
   │
   ├──────────────┐
   ▼              ▼
Part 2（linalg）  Part 3（scf / cf / func）
   │
   ▼
Part 4（vector）
   │
   ▼
Part 5（llvm）
   │
   ├──────────────┐
   ▼              ▼
Part 6（gpu）     Part 7（affine / transform / TOSA）
   │
   ▼
Final
```

- **Part 0–1 是地基**：不读懂 `tensor`/`memref` 的契约，后面的 tiling、vectorization、bufferization 都会变成背 pass。
- **Part 2 是主战场**：`linalg` 是 ML 计算图的核心，也是 interface 最密集的地方。
- **Part 3 可以穿插读**：`scf` 的结构语义在 Part 1 之后就能读。
- **Part 4–5 是性能与出口**：vector 决定你能不能吃到硬件并行，llvm 决定你能不能到后端。
- **Part 6–7 是方向轨**：GPU、affine、transform 按你的项目选读；Final 建议全做。

建议节奏：每天 1 章，Part 1–2 各留两天做练习；GPU 章节如果有卡，先读 `guided` 部分，等有环境再补实测。

## 和已有课程的关系

| 课程 | 它已经讲了什么 | 本课不重复什么 | 本课新增什么 |
|---|---|---|---|
| [`mlir_core`](../mlir_core/README.md) | IR 对象模型、Pass、ODS 入门、Conversion 基础、方言地图 | Operation/Block/Region 的基本概念、PassManager 用法 | 每个方言的源码级契约、verifier、interface、canonicalization、lowering 细节 |
| [`mlir_dialect_engineering`](../mlir_dialect_engineering/README.md) | 从零设计并实现 qtx 方言 | 怎么定义 op/type/interface、怎么注册 | 官方生产方言为什么这样设计、它们的接口怎么被消费 |
| [`mlir_maintenance`](../mlir_maintenance/README.md) | 上游维护、lit、review、真实提交 | 测试框架、PR 流程 | 方言级 bug 的定位方法、源码坐标、契约边界案例 |

一句话：**`mlir_core` 带你走一遍全链路，本课带你逐段拆开看每个零件。**

## 踩雷集锦

1. **把方言当语法分类**：以为 `arith.addi`、`linalg.add`、`llvm.add` 是“同一个加法的三种写法”。它们是三个层对“加法”的不同承诺；混用会过不了 verifier 或 lowering。
2. **把“能 parse”当“合法”**：parser 只检查语法，verifier 才检查契约。`tensor.empty(%n) : tensor<4x8xf32>` 能 parse，但 verifier 会拒绝。
3. **把 pass 名字当契约**：`-convert-linalg-to-loops` 只处理 buffer 语义的 linalg op；tensor 语义它会静默跳过。pass 名字不告诉你它的前置条件。
4. **只看 op 列表，不看 interface**：500 个 op 背不完，但 4 个核心 interface 能解释大部分变换。先画接口消费图，再看 op。
5. **把 `tensor` 当 `memref` 的别名**：一个有值语义、没有地址；一个有地址、有布局、有生命周期。bufferization 就是这座桥，不是改名。
6. **把 `tensor.empty` 当分配**：它不分配；它只物化 shape。真正的分配发生在 bufferization 之后。
7. **忽略版本漂移**：MLIR 的 op 语义和源码位置一直在变。本课钉在 `7c7a9072f736`；你读别的版本时，先确认 `git describe`。

## 动手练习

1. **数方言**：跑 `mlir-opt --show-dialects`，确认本机注册了 50 个方言。挑 5 个你没听过的，猜它们属于哪一层，再去 `mlir/include/mlir/Dialect/` 验证。
2. **看 custom vs generic**：把下面这段跑两遍，一遍默认，一遍 `--mlir-print-op-generic`。找出 custom syntax 省掉了什么信息。

   ```mlir
   func.func @add(%a: i32, %b: i32) -> i32 {
     %0 = arith.addi %a, %b : i32
     return %0 : i32
   }
   ```

3. **看出口**：把上面的 `func.func` 改成 `llvm.func` + `llvm.add`，用 `mlir-translate --mlir-to-llvmir` 翻译。观察 `!llvm.ptr` 在 LLVM IR 里变成了什么。
4. **弄坏一个契约**：把 `tensor.empty(%n) : tensor<4x8xf32>` 跑一遍，读 verifier 的报错。再把 `tensor.empty() : tensor<?x8xf32>` 跑一遍，看它要求什么。
5. **找接口消费者**：在源码里 grep `TilingInterface`，找出至少两个实现者和两个消费者。画一张最简单的消费图。

## 本章重点整理

- **方言是契约，不是语法**：类型、语义、变换、出口，四类契约决定了一层能知道什么。
- **七刀法**：类型 → op 族 → ODS/verifier → interface → canonicalize → 变换 → lowering。
- **每章三问**：最小合法 IR 是什么？verifier 守什么？谁消费、降到哪里？
- **证据三档**：`实测` / `源码依据` / `guided`；版本钉死，行号只作辅助。
- **先看 interface，再看 op**：interface 是方言之间的插座，op 只是插头。

## 自我检核

- [ ] 能解释 `tensor.empty` / `memref.alloc` / `llvm.alloca` 的契约差异，而不只是“三个不同的 op”
- [ ] 能说出七刀分别看什么、去哪看、产出什么
- [ ] 能区分 `实测` / `源码依据` / `guided`，并知道为什么不能伪造输出
- [ ] 知道为什么“能 parse”不等于“合法”
- [ ] 能画出 `TilingInterface` 的至少两个实现者和两个消费者
- [ ] 能解释 `tensor.empty` 为什么不是分配

## 延伸阅读

- **[MLIR: A Compiler Infrastructure for the End of Moore's Law](https://arxiv.org/abs/2002.11054)** — Lattner et al., 2020
  - **核心贡献**：多级 IR + dialect 的设计动机；解释为什么 MLIR 不只是一个新 IR。
  - **读哪里**：Section 2–4（dialect、operation、interface）；和本章“四类契约”直接对应。
  - **和本章的关联**：论文里的 “dialect” 概念就是本课的“契约层”，不是“语法扩展”。

- **[MLIR 官方文档：Understanding the IR Structure](https://mlir.llvm.org/docs/Tutorials/UnderstandingTheIRStructure/)**
  - **读哪里**：Operation/Block/Region 那几节；如果你从 `mlir_core` 过来，可以快速扫过。
  - **和本章的关联**：本章的“三层契约”建立在这些结构之上。

- **[MLIR 官方文档：Dialects](https://mlir.llvm.org/docs/Dialects/)**
  - **读哪里**：先看 `builtin`、`tensor`、`memref`、`linalg`、`llvm` 的 op 列表。
  - **注意**：文档是 op 列表，不是契约说明；契约要去源码和 lit 测试里找。

- **[mlir/test/Dialect/Tensor/invalid.mlir](https://github.com/llvm/llvm-project/blob/main/mlir/test/Dialect/Tensor/invalid.mlir)**
  - **读哪里**：所有 `expected-error` 行；每一条都是 verifier 契约的负控。
  - **和本章的关联**：本章的 `tensor.empty` 报错就来自这类测试。

- **[LLVM Dev Meeting: MLIR talks](https://llvm.org/devmtg/)** — 历年 MLIR 相关演讲
  - **读哪里**：Linalg、Bufferization、Transform dialect 的演讲；作者通常是这些方言的维护者。
  - **为什么值得读**：能看到设计取舍的“为什么”，这是源码里没有的。

---

方法论立住了。下一章把环境、工具链和实验协议钉死：你会知道每个 `实测` 输出从哪来、源码坐标怎么查、lit 测试怎么跑。

→ [Ch 01 环境、工具链与可复现实验](./01-environment-and-evidence.md)
