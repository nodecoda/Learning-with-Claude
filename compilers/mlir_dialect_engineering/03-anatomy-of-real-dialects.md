# Ch 3 — 四个真实方言的解剖

> **目标**：把 `arith` / `scf` / `linalg` / `llvm` 当成四个「设计样本」来读：它们各自用多少 op、多少 trait/interface、region 怎么用、类型系统依赖谁、降级到哪一层，以及这些选择换来了什么、放弃了什么。读完你应该能拿到一个新方言的需求时，先说出它落在哪个维度上，而不是先打开 ODS 写 `def`。
>
> **环境**：源码树 `/home/ubuntu/llvm/trees/pr-ctpop`（只读），构建 `/home/ubuntu/llvm/builds/pr-ctpop`，`mlir-opt` 版本 `24.0.0git`、assertions ON。本章所有「实测」都是这两个路径上真实跑出的输出；实验产物在 `/tmp/mlir-de-w1/`。
>
> **前置**：读过 Ch 1（源码地图）与 Ch 2（构建）。知道 ODS 的 `def`、`Op<...>`、trait 列表是什么；知道 `mlir-opt` 能吃 `.mlir` 并打印 IR。

## 3.1 为什么需要「解剖」而不是「浏览 API」

初学者读方言最容易掉进一个陷阱：把方言等同于「一堆 op 的名字」。于是设计新方言时，第一反应是列 op 清单；评审时也只讨论「还缺哪个 op」。

但真实方言的差异不在 op 数量。下面这些数字都来自本树，先记住它们：

| 方言 | 定义文件行数 | 注册 op 数 | 有 region 的 op | 有 folder 的 op |
|---|---:|---:|---:|---:|
| `arith` | 2127 | 56 | 0 | 56 |
| `scf` | 1265 | 12 | 9 | 1 |
| `linalg` | 7591（4 个文件） | 78 | 70 | 12 |
| `llvm` | 2867 | 83 | 4 | 17 |

`arith` 用 56 个 op、2127 行，语义却极其统一：没有 region、没有自己的类型、每个 op 都能 fold。`scf` 只有 12 个 op，却撑起了结构化控制流的全部语义，复杂度全在 region 的协议上。`linalg` 注册了 78 个 op，其中 70 个共享同一套接口，真正的设计在接口和索引映射里。`llvm` 有 83 个 op、32 个 verifier，因为它要 1:1 映射另一套已经存在的 IR。

这就是本章的方法：**用可数的结构指标（region 数、接口数、fold 数、行数）去反推设计决策**，而不是背 op 名。

## 3.2 先建立直觉：一个方言是四层契约

把方言想成四层，从下往上：

```text
4. 降级契约   —— 这些 op 最终能被谁吃掉？（LLVM IR / cf / linalg / 硬件）
3. 接口面     —— 通用算法（tiling、fold、bufferize、shape 推导）怎么认识它？
2. op 集合    —— 语法、verifier、fold、canonicalizer、region 协议
1. 类型系统   —— 复用 builtin 类型，还是自带 !dialect.xxx？
```

四层里最容易漏的是第 3 层。一个 op 即使语义完全正确，只要没实现 `DestinationStyleOpInterface`，linalg 的 tiling/bufferization 基础设施就不认识它；没实现 `InferTypeOpInterface`，`tensor.empty` + shape 推导链就断在这里。第 4 层则决定「这个方言是中间表示还是终点」：`llvm` 方言的终点是 LLVM IR，`linalg` 的终点是循环或 vector，`arith` 可以同时喂给多条后端路径。

四个方言正好是四层契约的四个极端样本：

- `arith`：第 1 层几乎为零（全用 builtin），第 2 层极厚（fold/verifier 密集），第 3、4 层是「被所有人依赖」。
- `scf`：第 2 层的 region 协议是主体，第 3 层靠 `RegionBranchOpInterface` / `LoopLikeOpInterface` 让分析和变换能进来。
- `linalg`：第 3 层是主体，op 只是接口的载体；第 1 层只借用 `tensor`/`memref`。
- `llvm`：第 1 层自建（`!llvm.*`），第 2 层是翻译层，第 3 层接口多为「让 MLIR 的通用 pass 能安全路过」，第 4 层是唯一的硬目标。

## 3.3 先量一遍：本树的真实数字

### 3.3.1 已注册方言

```bash
BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
$BIN/mlir-opt --version
$BIN/mlir-opt --show-dialects | tr ',' '\n' | sed '/^$/d' | wc -l
```

实测：

```text
LLVM (http://llvm.org/):
  LLVM version 24.0.0git
  Optimized build with assertions.
50
```

`--show-dialects` 输出的是一个逗号分隔的长行，按字典序排列：`acc,affine,amdgpu,arith,arm_neon,arm_sme,arm_sve,async,...,wasmssa,x86,xegpu,xevm`。50 个方言里，本章只看四个——选它们不是因为「常用」，而是因为它们分别占据了设计空间的不同角落。

### 3.3.2 op 数怎么数才算数

不要用 `grep -c 'def .*Op'` 数 `.td`：`linalg` 的 59 个命名 op 根本不写在 `.td` 里，而是由 YAML 生成。可靠口径是 **TableGen 生成的 `GET_OP_LIST`**，它是 `addOperations<...>` 真正注册的清单：

```bash
B=/home/ubuntu/llvm/builds/pr-ctpop/tools/mlir/include/mlir/Dialect
for f in Arith/IR/ArithOps SCF/IR/SCFOps Linalg/IR/LinalgOps \
         Linalg/IR/LinalgStructuredOps Linalg/IR/LinalgRelayoutOps LLVMIR/LLVMOps; do
  echo -n "$f: "
  awk '/#ifdef GET_OP_LIST/,/#endif/' $B/$f.cpp.inc | grep -c '::mlir::'
done
```

实测：

```text
Arith/IR/ArithOps: 56
SCF/IR/SCFOps: 12
Linalg/IR/LinalgOps: 6
Linalg/IR/LinalgStructuredOps: 70
Linalg/IR/LinalgRelayoutOps: 2
LLVMIR/LLVMOps: 83
```

`linalg` 的 78 = 6 + 70 + 2。`LinalgStructuredOps` 的 70 里，59 个来自 `LinalgNamedStructuredOps.yaml`（`grep -c '^--- !LinalgOpConfig'` 实测 59），11 个是手写的结构化 op（`GenericOp`、`MapOp`、`ReduceOp`、`TransposeOp`、`BroadcastOp`、`ElementwiseOp`、`MatmulOp`、`ContractOp`、`BatchMatmulOp`、`BatchReduceMatmulOp`、`ScaledContractOp`）。

这个数字本身就是一个设计结论：**linalg 的扩展单位不是「再写一个 op」，而是「往 YAML 里加一条命名算子」**。

### 3.3.3 region 与接口的分布

```bash
for f in Arith/IR/ArithOps SCF/IR/SCFOps Linalg/IR/LinalgStructuredOps LLVMIR/LLVMOps; do
  echo "== $f"
  grep -oE 'OpTrait::(ZeroRegions|OneRegion|VariadicRegions|NRegions<[0-9]+>|AtLeastNRegions<[0-9]+>)' \
    $B/$f.h.inc | sort | uniq -c
done
```

实测（节选）：

```text
== Arith/IR/ArithOps
     56 OpTrait::ZeroRegions
== SCF/IR/SCFOps
      1 OpTrait::AtLeastNRegions<1>
      2 OpTrait::NRegions<2>
      5 OpTrait::OneRegion
      1 OpTrait::VariadicRegions
      3 OpTrait::ZeroRegions
== Linalg/IR/LinalgStructuredOps
     70 OpTrait::OneRegion
== LLVMIR/LLVMOps
      4 OpTrait::OneRegion
     79 OpTrait::ZeroRegions
```

SCF 的 9 个有 region 的 op 是 `ExecuteRegionOp`、`ForOp`、`ForallOp`、`InParallelOp`、`ParallelOp`（这 5 个各 1 个 region）、`IfOp`、`WhileOp`（各 2 个 region）、`ReduceOp`（variadic）、`IndexSwitchOp`（`AtLeastNRegions<1>`）。LLVM 的 4 个单 region op 是 `LLVMFuncOp`、`GlobalOp`、`AliasOp`、`ComdatOp`——它们都只是「装一个 body」。

接口分布（口径：生成头文件里出现的 `*Interface::Trait` 去重；实际跑的是下面两条 `grep`/`awk`）：

```bash
for f in Arith/IR/ArithOps SCF/IR/SCFOps Linalg/IR/LinalgStructuredOps LLVMIR/LLVMOps; do
  echo -n "$f: "
  grep -oE '[A-Za-z0-9_]+(Op)?Interface::Trait' $B/$f.h.inc | sort -u | wc -l
  awk '/^class [A-Za-z0-9_]+ : public ::mlir::Op</ {n++; if ($0 ~ /Interface::Trait/) k++} END {print k "/" n}' $B/$f.h.inc
done
```

实测：

```text
Arith/IR/ArithOps: 13
56/56
SCF/IR/SCFOps: 10
12/12
Linalg/IR/LinalgStructuredOps: 9
70/70
LLVMIR/LLVMOps: 29
80/83
```

linalg 的 9 个接口里，70/70 都实现 `DestinationStyleOpInterface`。

## 3.4 底层机制（1/4）：`arith`——零 region 的语义原子

`mlir/include/mlir/Dialect/Arith/IR/ArithOps.td:223` 定义 `Arith_ConstantOp`，`:271` 定义 `Arith_AddIOp`。整个文件 2127 行、56 个 op，全部是 `ZeroRegions`。

为什么它能这么「平」？因为它的语义单位是**值上的纯函数**：`addi` 只关心两个同宽整数和一个结果，`cmpf` 只关心两个浮点和一个 `i1`。没有 region 就没有作用域、没有 terminator、没有 dominance——verifier 只剩类型约束。于是 56 个 op 里有 **56 个 `hasFolder = 1`**：

```bash
grep -c 'hasFolder = 1' $TREE/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td
# 56
```

这个 100% 不是巧合。`arith` 的设计承诺是「所有算术都能在 IR 层被常量折叠和强度削减」，所以每个 op 都必须能回答「给我常量操作数，我返回什么常量」。`Arith_AddIOp` 的描述甚至直接写明按 `2^n` 取模、按二进制补码解释（`ArithOps.td:275-280`）——语义是逐位写死的，不留方言自定义空间。

再看 trait：`55 OpTrait::Elementwise`、`55 OpTrait::Scalarizable`、`55 OpTrait::Tensorizable`（`arith.constant` 除外）。这三个 trait 是 `arith` 能和 tensor/vector 层互操作的原因：同一套 op 既能作用于标量，也能被 elementwise 映射到 tensor。

**边界**：`arith` 不碰内存、不碰控制流、不定义类型。它接受 builtin 的 integer/float/index/vector，结果也是 builtin。任何「需要知道 layout、需要地址、需要循环」的语义，都不属于它。

## 3.5 底层机制（2/4）：`scf`——region 就是控制流协议

`SCFOps.td` 只有 1265 行、12 个 op，却是结构化控制流的全部基础。关键在 `:157` 的 `ForOp`、`:718` 的 `IfOp`、`:1242` 的 `YieldOp`。

`scf` 的 region 不是「可选的嵌套」，而是**带协议的类型化容器**：

- `scf.for` 的 region 有 1 个 block，block 参数是 `(index inductionVar, iter_args...)`，terminator 必须是 `scf.yield`，yield 的操作数类型必须和 `iter_args` 一一对应。
- `scf.if` 有 2 个 region（then/else），结果类型由两个 region 的 `scf.yield` 共同决定，所以它实现了 `InferTypeOpInterface`。
- `scf.while` 也是 2 个 region，但语义是「before 决定继续与否、after 把新值送回 before」，所以它同时实现 `LoopLikeOpInterface` 和 `RegionBranchOpInterface`。

这些约束不是靠文档维持的，而是靠 trait 和接口：`SingleBlock`、`SingleBlockImplicitTerminator<scf::YieldOp>`、`RegionBranchOpInterface`、`LoopLikeOpInterface`。`IfOp` 的头文件生成结果是 `NRegions<2>` + `NoRegionArguments` + `SingleBlockImplicitTerminator<scf::YieldOp>`；`ForOp` 是 `OneRegion` + `SingleBlock` + `SingleBlockImplicitTerminator<scf::YieldOp>`（见 `$B/SCF/IR/SCFOps.h.inc` 中 `class ForOp` 那一行）。

注意 `SingleBlockImplicitTerminator` 的双刃性：它让 parser/builder 在缺省时自动补一个 `scf.yield`，所以「忘了写 yield」不会报「block 没有 terminator」，而是变成「yield 的操作数个数不对」。3.10 会给真实错误。

`scf` 只有 **1 个 folder**（`IfOp`），但有 7 个 canonicalizer。这也很合理：控制流的优化主要是「删空循环、合并 if、消除无用 iter_arg」，属于 canonicalization，而不是常量折叠。

## 3.6 底层机制（3/4）：`linalg`——接口才是本体

先纠正一个常见误解：`LinalgOps.td` 不是 linalg 的主文件。它 402 行，只有 6 个 op（`yield`、`index`、`softmax`、3 个 winograd transform）。真正的结构化 op 注册在 `LinalgStructuredOps.td` 这一构建单元（1399 行；生成的 `GET_OP_LIST` 共 70 个 op，其中 59 个由 `LinalgNamedStructuredOps.yaml`（5361 行）生成、11 个手写在 `.td` 里），再版式 op 在 `LinalgRelayoutOps.td`（429 行、2 个 op）。

linalg 的设计核心在 `LinalgStructuredOps.td:28` 的基类：

```tablegen
class LinalgStructuredBase_Op<string mnemonic, list<Trait> props>
  : Op<Linalg_Dialect, mnemonic, !listconcat([
       SingleBlockImplicitTerminator<"YieldOp">,
       DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
       DeclareOpInterfaceMethods<ConditionallySpeculatable>,
       RecursiveMemoryEffects,
       DestinationStyleOpInterface,
       LinalgStructuredInterface,
       ReifyRankedShapedTypeOpInterface], props)> {
```

70 个结构化 op 全部继承它，所以 70/70 都有 `DestinationStyleOpInterface`、`LinalgStructuredInterface`、`ReifyRankedShapedTypeOpInterface`。这意味着：

- 通用算法不需要知道「这是 matmul 还是 conv」，只需要问接口：`getDpsInputs()`、`getDpsInits()`、`getIndexingMaps()`。
- 新增一个命名算子，不需要重写这些接口——YAML 生成物自动带基类。

但 `TilingInterface` 不在这个基类里。这是 24.0.0git 里一个非常值得记住的事实：**`LinalgStructuredOps.td` 里这 70 个结构化 op 的 tiling 是 external model**（`linalg.softmax` 等少数 op 仍在 ODS 里静态声明 `TilingInterface`）。`mlir/lib/Dialect/Linalg/Transforms/TilingInterfaceImpl.cpp:2089` 的 `registerTilingInterfaceExternalModels` 在运行时把 `TilingInterface` 挂到 `GenericOp`、全部 `LinalgStructuredOps.cpp.inc` 里的 op、以及 `PackOp`/`UnPackOp` 上；`AllInterfaces.cpp:20` 调用它，`RegisterAllDialects.cpp:182` 再通过 `registerAllDialectInterfaceImplementations` 注册。

```cpp
void mlir::linalg::registerTilingInterfaceExternalModels(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, linalg::LinalgDialect *dialect) {
    registerOne<linalg::GenericOp>(ctx);
    linalg::PackOp::attachInterface<PackOpTiling>(*ctx);
    ...
    registerAll<
#include "mlir/Dialect/Linalg/IR/LinalgStructuredOps.cpp.inc"
        >(ctx);
  });
}
```

这带来两个实际后果：

1. 如果你自己写了一个 `qtx` op，想被 `-linalg-tile` 之类的 pass 处理，光在 ODS 里声明 `TilingInterface` 不够——还要实现方法（静态实现），或者像 linalg 一样注册 external model，并且保证使用方的 `DialectRegistry` 里调用了你的注册函数。
2. 「op 有某个接口」这件事在源码里可能搜不到：`LinalgStructuredOps.td` 里没有 `TilingInterface` 字样，`grep` 会骗你。

最后是「命名 op 与 generic」的分工。`GenericOp`（`LinalgStructuredOps.td:55`）把 `indexing_maps`、`iterator_types`、region body 全部显式写出来；命名 op 则把这三样固定下来，只暴露 `ins/outs`。所以：

- 前端/降级目标适合产出 `linalg.generic`（灵活、无需为每个形状写 op）；
- 优化和 pattern 匹配适合命名 op（语义明确、能用 `ContractionOpInterface` 判断是否是 contraction）；
- 两者之间用 `-linalg-generalize-named-ops` / `-linalg-specialize-generic-ops` 互相转换。

## 3.7 底层机制（4/4）：`llvm`——1:1 映射与不透明类型

`LLVMOps.td` 2867 行、83 个 op，其中 79 个没有 region，4 个（`LLVMFuncOp`、`GlobalOp`、`AliasOp`、`ComdatOp`）只是用来装 body。它和前三者的根本区别是：**它不设计语义，它翻译语义**。

所以它自带类型系统：`!llvm.ptr`、`!llvm.struct<(i32, i32)>`、`!llvm.ptr<3>`（地址空间）、`!llvm.func<i32 (i32)>`。这些类型不由 builtin 推导，必须由 LLVM dialect 自己解析/打印。属性也一样：`#llvm.linkage<external>`、`#llvm.cconv<ccc>`、`#llvm.target_features<...>` 都是 LLVM 方言私有的 attr。

实测一段 LLVM 方言 IR：

```mlir
llvm.func @s() -> i32 {
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %a = llvm.alloca %c1 x !llvm.struct<(i32, i32)> : (i64) -> !llvm.ptr
  %g = llvm.getelementptr inbounds %a[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, i32)>
  %v = llvm.load %g : !llvm.ptr -> i32
  llvm.return %v : i32
}
```

generic 形式（`--mlir-print-op-generic`，实测节选）：

```text
"llvm.func"() <{CConv = #llvm.cconv<ccc>, function_type = !llvm.func<i32 ()>, linkage = #llvm.linkage<external>, ...}> ({
  %1 = "llvm.alloca"(%0) <{elem_type = !llvm.struct<(i32, i32)>}> : (i64) -> !llvm.ptr
  %2 = "llvm.getelementptr"(%1) <{elem_type = !llvm.struct<(i32, i32)>, noWrapFlags = 3 : i32, rawConstantIndices = array<i32: 0, 1>}> : (!llvm.ptr) -> !llvm.ptr
  %3 = "llvm.load"(%2) <{ordering = 0 : i64}> : (!llvm.ptr) -> i32
```

请把注意力放在 `<{...}>` 上：24.0.0git 的 generic printer 把 inherent attributes 打成 properties（`op->getPropertiesStorage()`），而不是旧版的 `attributes {…}`。`elem_type`、`noWrapFlags`、`rawConstantIndices` 都是 properties，不是 discardable attrs。这一点会直接决定你写 bytecode 测试和 `-mlir-print-op-generic` 的 FileCheck 行（Ch 6 展开）。

LLVM 方言有 32 个 `hasVerifier = 1`——远高于 arith 的 10、scf 的 9。因为「LLVM IR 本身合法」不等于「MLIR 这边类型自洽」：指针类型、GEP 的索引类型、调用约定、属性组都要在 verifier 里挡住。它也有 29 个接口，但很多是「让通用 pass 能安全路过」：`MemoryEffectOpInterface`、`SymbolOpInterface`、`CallOpInterface`、`BranchOpInterface`。

降级终点是唯一的：

```bash
$BIN/mlir-translate --mlir-to-llvmir ll.mlir
```

实测输出（节选）：

```llvm
; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

declare i32 @add(i32, i32)

define i32 @call(i32 %0, i32 %1) {
  %3 = call i32 @add(i32 %0, i32 %1)
  ret i32 %3
}
```

## 3.8 一张四方言对照表

| 维度 | `arith` | `scf` | `linalg` | `llvm` |
|---|---|---|---|---|
| 抽象层 | 标量/张量元素级纯运算 | 结构化控制流（循环/分支） | 结构化张量计算（循环 + 索引映射） | LLVM IR 的 MLIR 镜像 |
| region | 0 个（56/56） | 9/12 个 op 有，1–2 个 region，block 参数是协议 | 70/70 结构化 op 单 region（另 8 个无 region），body 是标量计算 | 仅 4 个「容器」op 有 region |
| 类型依赖 | 纯 builtin（int/float/index/vector） | 不定义类型；用 builtin + 任意 SSA 值 | 借 `tensor`/`memref`，语义靠 `affine_map` attr | 自建 `!llvm.*`（ptr/struct/func/array） |
| 接口 | 13 个，55/56 Elementwise | 10 个，RegionBranch/LoopLike 是核心 | 9 个（结构化），70/70 DestinationStyle；Tiling 是 external model | 29 个，多为「安全路过」与符号/调用 |
| 降级目标 | LLVM、SPIR-V、vector、任意后端 | `cf` → LLVM；或被 `-convert-scf-to-cf` 消解 | 循环/vector/GPU；不直接到 LLVM | LLVM IR（`mlir-translate`） |
| 典型 bug | 整数符号/位宽语义写错（`divsi` 溢出、`cmpi` 谓词） | yield/iter_args 个数与类型不匹配 | `indexing_maps` 数量与 operand 数不一致 | 用 builtin 类型喂 LLVM op（`memref` 当指针） |

## 3.9 方言的五个设计维度

从上面四个样本可以抽出五个正交维度。设计新方言时，逐个回答这五个问题，比列 op 清单有效得多。

**维度 1：语义粒度——值语义还是状态语义？**
`arith` 是纯值语义（`Pure` + 无内存）；`linalg` 在 tensor 上是值语义、在 memref 上是读写语义（靠 `MemoryEffectOpInterface` 区分）；`llvm` 明确有内存和未定义行为。qtx 的定位是「量化边界」，所有 op 都是 `Pure`（见 `qtx-spec.md` §4），这就是选择了 arith 式的粒度。

**维度 2：region 与控制流——谁拥有执行顺序？**
如果 op 需要「子计算」，先问：子计算是**一次求值**（`scf.if`）、**多次求值**（`scf.for`）、还是**逐元素映射**（`linalg.generic` 的 body）？三者的 region 协议完全不同：前两者要 terminator + yield 类型匹配，后者要 block 参数与 indexing map 对齐。不要用 region 表达「只是想把 op 分组」——那是 symbol table 或 `scf.execute_region` 的事。

**维度 3：类型系统边界——复用还是自建？**
自建类型意味着：parse/print、verifier、bytecode、`TypeConverter`、`DataLayout` 全要自己写。`llvm` 自建是因为它必须保真；`linalg` 不自建是因为它只想描述计算，不想拥有存储。qtx 自建 `!qtx.qtensor<...>` 是必要的，因为 scale/zero_point 必须参与类型身份（Ch 5 会讲这对 storage 设计意味着什么）。

**维度 4：接口面——通用算法怎么认识你？**
接口是「方言对生态的承诺」。承诺越多，能复用的 pass 越多，但实现负担越重。`DestinationStyleOpInterface` 让你进入 linalg 的 tiling/bufferization 世界；`InferTypeOpInterface` 让 shape 推导链不断；`LoopLikeOpInterface` 让 loop 分析认识你。反过来，承诺了却不实现语义（例如声明 `Pure` 但实际读写内存）会让 CSE/DCE 直接产出错误 IR。

**维度 5：降级契约——谁是你的消费者？**
`arith` 的消费者很多，所以它保持最小语义；`llvm` 的消费者只有一个，所以它敢于暴露底层细节。设计时先写下「这个 op 降到哪一层、由哪个 pass 负责、降不下去时是报错还是留 `unrealized_conversion_cast`」，再决定 op 的抽象层。qtx 的契约是「每个 op 都能用 linalg + arith 精确表达」（`qtx-spec.md` §1），这决定了它不能有依赖后端私有约定的语义。

## 3.10 踩雷集锦

### 雷 1：以为 `arith.addi` 会替你检查操作数类型

`arith` 的 verifier 管的是「这个 op 的类型约束」，但 SSA 值的类型一致性在 parser 层就挡了。实测：

```text
e_arith.mlir:2:23: error: use of value '%b' expects different type than prior uses: 'i32' vs 'i64'
  %r = arith.addi %a, %b : i32
                      ^
```

后果：如果你在 C++ 里用 `OpBuilder` 手工构造 operand，parser 这层保护不存在，错误会推迟到 verifier 甚至下游 pattern 才炸。构造 IR 时永远先 `verify()`。

### 雷 2：把 `arith.cmpi` 用在浮点上

```text
e_arith2.mlir:2:8: error: custom op 'arith.cmpi' 'lhs' must be signless-non-zero-bitwidth-integer-like, but got 'f32'
```

浮点比较是 `arith.cmpf`。这类错误在「把 C 语义直译成 arith」时高频出现，因为 C 的 `<` 同时适用于 int 和 float。

### 雷 3：以为 `scf.for` 忘写 `yield` 会报「缺 terminator」

`SingleBlockImplicitTerminator` 会自动补一个**零操作数**的 `scf.yield`，于是错误变成 region branch 的输入个数不匹配。实测：

```text
e_scf2.mlir:4:8: error: 'scf.for' op along control flow edge from Operation scf.yield to Region #0: region branch point has 0 operands, but region successor needs 1 inputs
```

后果：错误信息指向 `scf.for` 而不是缺失的 `scf.yield`，第一次见会误以为是 iter_args 写错。看到 `region successor needs N inputs` 先数 yield 的操作数。

### 雷 4：`linalg.generic` 的 `indexing_maps` 少写一个

```text
e_linalg.mlir:3:8: error: 'linalg.generic' op expected the number of indexing_map (1) to be equal to the number of input/output operands (2)
```

后果：`indexing_maps` 的数量必须等于 `ins` + `outs` 的总数，不是「输入数」。而且 verifier 的 note 会打印 generic 形式，里面能看到 `operandSegmentSizes`——这正是 Ch 6 要讲的 properties。

### 雷 5：把 `memref` 直接喂给 `llvm.load`

```text
e_llvm.mlir:2:8: error: 'llvm.load' op operand #0 must be LLVM pointer type, but got 'memref<4xi32>'
```

LLVM 方言只认 `!llvm.ptr`。`memref` → `llvm.ptr` 需要 `-convert-memref-to-llvm`（Ch 23），不是类型兼容问题，是两套类型系统的边界。

### 雷 6：以为 `--convert-to-llvm` 是「全降级」

实测：下面这条命令 **exit code 0**，但输出里 `scf.for`、`linalg.generic`、`tensor.extract` 原样留着；只有 `arith` 运算和 `return` 换成了 LLVM 方言，`func.func` 也还在：

```bash
$BIN/mlir-opt --convert-to-llvm four.mlir > four_llvm.mlir
```

```text
    %4 = scf.for %arg1 = %1 to %3 step %3 iter_args(%arg2 = %arg0) -> (tensor<2x4xf32>) {
      %5 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg2 : tensor<2x4xf32>) outs(%arg2 : tensor<2x4xf32>) {
      ^bb0(%in: f32, %out: f32):
```

把 `four_llvm.mlir` 直接喂给 `mlir-translate --mlir-to-llvmir`，实测 exit 1：

```text
four_llvm.mlir:8:10: error: Dialect `scf' not found for custom op 'scf.for'
```

后果：pipeline 里混进一个「看起来成功了」的 partial conversion，直到翻译阶段才暴露。`--convert-to-llvm` 的语义是「能转的转」，不是「必须全转」；要全转得自己配 `ConversionTarget`（Ch 20）。

### 雷 7：`scf.if` 在 `--convert-to-llvm` 后还在

同一个实验里，`scf.if` 没有变成 `llvm.cond_br`。原因是 `--convert-to-llvm` 不包含 `-convert-scf-to-cf`。正确 pipeline 是：

```bash
$BIN/mlir-opt --pass-pipeline='builtin.module(convert-scf-to-cf,convert-to-llvm)' low.mlir
```

```text
%2 = llvm.icmp "slt" %1, %0 : i32
llvm.cond_br %2, ^bb1, ^bb2
```

这个「缺一环」不是 bug，而是 pass 组合的设计：`scf → cf` 和 `cf → llvm` 是两个独立契约。

## 3.11 对比与取舍

| 选择 | 选它的时候 | 不选它的时候 | 代价 |
|---|---|---|---|
| `arith` 纯标量 op | 需要常量折叠、需要被多后端消费 | 需要表达循环/内存/布局 | 每个后端自己组合语义 |
| `scf` 结构化控制流 | 要保持 loop 结构给分析/变换用 | 已经降到 CFG 或目标就是 `cf` | region 协议让手写 IR 更容易错 |
| `linalg` 命名 op | 语义固定、需要 tiling/fusion/bufferize | 形状或索引映射不固定 | 新增算子要改 YAML 并重新生成 |
| `linalg.generic` | 前端产出、形状多变 | 需要稳定 pattern 匹配 | 语义不自明，依赖 attr 正确 |
| `llvm` 方言 | 已经决定走 LLVM 后端 | 还要做高层优化 | 失去 MLIR 的结构化信息 |

一个常见误区是「越底层越通用」。事实相反：`llvm` 方言的通用性最差（只有 LLVM 后端吃），`arith` 的通用性最好（几乎所有后端都吃）。设计 qtx 时，把 `qtx → linalg → arith` 作为主路径，就是为了停在通用性最高的那层之前，而不是一路降到 LLVM 再让后端猜量化语义。

## 3.12 动手练习

1. 用 3.3.2 的命令，数出 `vector` 和 `tensor` 方言的 op 数，并解释为什么 `tensor` 的 op 数远少于 `linalg`。
2. 把 `four.mlir` 里的 `scf.for` 改成 `scf.while`，用 `--mlir-print-op-generic` 观察两个 region 的 block 参数差异。
3. 给 `linalg.generic` 加一个 `library_call = "my_kernel"` 属性，打印 generic 形式，确认它落在 `<{...}>` 里还是 `attributes {…}` 里。
4. 用 `--convert-to-llvm` 跑一个只含 `arith` + `func` 的函数，再用 `mlir-translate --mlir-to-llvmir` 翻译；然后加入一个 `scf.if`，观察两步分别在哪一步失败/留下什么。
5. 打开 `LLVMOps.td`，找出 `LLVMFuncOp` 的 `hasVerifier` 实现，说明它为什么需要自己检查 `function_type` 与 region 的 block 参数一致。

## 3.13 本章重点整理

- op 数量不是复杂度指标：`arith` 56 个 op 极简，`linalg` 78 个 op 的复杂度在接口和 YAML，`llvm` 83 个 op 的复杂度在「保真翻译」。
- 可靠 op 计数用生成的 `GET_OP_LIST`，不要用 `.td` 的 `def` 计数——linalg 的 59 个命名 op 不在 `.td` 里。
- `arith` 的 56/56 fold、0 region，说明它是「可折叠的语义原子」；`scf` 的 9/12 region 说明它的设计全在协议上。
- linalg 的 `DestinationStyleOpInterface` 在基类（70/70），`TilingInterface` 是 external model（`TilingInterfaceImpl.cpp:2089`），源码里 grep 不到。
- LLVM 方言自建类型/属性，generic 打印用 `<{...}>` 表示 properties；它的终点是 `mlir-translate --mlir-to-llvmir`。
- `--convert-to-llvm` 是 partial conversion，会静默留下 `scf`/`linalg`；全降级要自己配 target 和 pipeline。
- 方言设计要过五个维度：语义粒度、region/控制流、类型边界、接口面、降级契约。

## 3.14 自我检核

- [ ] 我能不看笔记说出 `arith` 为什么 56 个 op 全部有 folder，而 `scf` 只有 1 个。
- [ ] 我能解释 `linalg` 的 70 个结构化 op 为什么都「有」`DestinationStyleOpInterface`，但 `TilingInterface` 在 `.td` 里搜不到。
- [ ] 我能写出 `scf.for` region 的 block 参数协议（第 0 个是什么、后面是什么、terminator 是什么）。
- [ ] 我能解释 `--convert-to-llvm` 为什么 exit 0 却留下 `scf.if`，以及正确的两步 pipeline。
- [ ] 我能说出 `!llvm.ptr` 和 `memref` 的边界在哪一步被跨过。
- [ ] 我能用五个设计维度给 qtx 的每个 op 定位（值语义、无 region、自建类型、Pure、降到 linalg+arith）。

## 3.15 延伸阅读

- **[MLIR Dialects 文档](https://mlir.llvm.org/docs/Dialects/)**：官方方言索引。先读 `arith`、`scf`、`linalg`、`LLVM` 四页的 "Operation definition" 段，对照本章的 `.td` 行号看「文档描述」和「ODS 约束」的差距。
- **[MLIR Defining Dialects](https://mlir.llvm.org/docs/DefiningDialects/)**：ODS 的权威说明。读 `Traits` 和 `Interfaces` 两节，和 3.6 的基类写法对照——你会看到 `DestinationStyleOpInterface` 为什么适合放在基类。
- **[Linalg 文档](https://mlir.llvm.org/docs/Dialects/Linalg/)**：重点读 "Named ops vs generic ops" 和 "Tiling" 两节。前者解释 3.6 的 59 个 YAML op，后者解释 external model 的动机。
- **[LLVM Dialect 文档](https://mlir.llvm.org/docs/Dialects/LLVM/)**：读 "Types" 和 "Conversion" 两节，配合 3.7 的 `!llvm.struct` / `!llvm.func` 例子。
- **[MLIR: A Compiler Infrastructure for the End of Moore's Law (arXiv:2002.11054)](https://arxiv.org/abs/2002.11054)**：§3 讲 dialect 的组合与「多级 IR」；读完再回看 3.9 的五个维度，会发现它们对应论文里的 abstraction/ownership 讨论。
- 源码：`mlir/include/mlir/Dialect/Linalg/IR/LinalgStructuredOps.td:28`（基类）、`mlir/lib/Dialect/Linalg/Transforms/TilingInterfaceImpl.cpp:2089`（external model）、`mlir/include/mlir/Dialect/LLVMIR/LLVMOps.td`（83 个 op 的分布）。

→ 下一章：[Ch 4 — Operation/Block/Region/Value 对象模型](./04-operation-object-model.md)
