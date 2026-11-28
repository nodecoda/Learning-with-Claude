# MLIR 方言解剖：从 tensor 到 llvm 的源码级深潜

> 给已经用过 MLIR、想把生产方言真正读懂、改得动的编译器工程师。

这门课以本机 **LLVM 24.0.0git（`7c7a9072f736`）** 为准，逐个解剖 `tensor`、`memref`、`linalg`、`vector`、`scf`、`llvm` 六个主线方言，外加 `gpu`、`affine`、`transform` 三条方向轨。每个方言回答同一组问题：类型与不变量、op 语义族、ODS/verifier、interfaces、canonicalize、典型变换、lowering 出口。目标不是背 op，而是让你看到任何一段 MLIR，都能说清它处在哪一层、守什么契约、下一步会被谁消费。

> 证据约定：`实测` = 本机 `mlir-opt` / `mlir-translate` / `lit` 的真实输出；`源码依据` = 对照 `llvm-project` 24.0.0git 源码的 `文件:行号`；`guided` = 需要 assertions 构建、GPU 或额外实验设置、本课不伪造输出。

> **状态**：已完成（2026-11-28），47 篇 18,972 行；关键实验均在本机 `pr-ctpop` 构建实测；`guided` 部分逐条标注（GPU 目标码整链标 guided，Ch33 另有单 kernel 的 PTX→SASS→T4 实测）。

## 为什么学这个？

- **方言不是语法分类，是契约集合。** `tensor` 守值语义，`memref` 守地址与布局，`linalg` 守结构化计算，`llvm` 守机器 ABI。混用契约，IR 能 parse，但 verifier 或 lowering 一定在某个地方炸。
- **生产 bug 集中在契约边界。** 把 `tensor.empty` 当 `alloc`、`subview` 的 stride 组合非法、`indexing_maps` 与 `iterator_types` 写反、`transfer_read` 的 mask/in_bounds 搞混、`getelementptr` 的 source element type 错——这些都不是“API 不熟”，而是没读懂方言的契约。
- **interface 是方言之间的插座。** `TilingInterface`、`BufferizableOpInterface`、`DestinationStyleOpInterface`、`LoopLikeOpInterface` 决定了“谁能被谁变换”。读懂接口消费关系，比背 500 个 op 有用。
- **从“会用 pass”到“能改 lowering”。** 你会跑 `-linalg-tile` 不等于你会写 tiling；你会调 `-convert-gpu-to-nvvm` 不等于你能定位 GPU lowering 的语义错误。本课每章都落到源码坐标和可复现实验。

## 先修知识

- **C++17**：能读模板、继承、CRTP、`switch` 分派；不要求写过 MLIR pass。
- **LLVM IR**：知道 module/function/basic block、SSA、`llc`、opaque pointer。
- **MLIR 基础**：读过 [`compilers/mlir_core`](../mlir_core/README.md) 的 Part 0–2，或等价地用 `mlir-opt` 跑过 pass、见过 ODS。
- **命令行**：能跑 `mlir-opt`、`mlir-translate`、`llvm-lit`、`git log`/`git diff`。
- 不要求：写过 dialect、懂 Linalg tiling、懂 GPU 后端。

## 课程地图

### Part 0 — 方法与底座（Ch 00–03）

- [Ch 00 方言是契约：七刀解剖法与证据协议](./00-course-method.md)：本课的方法论、每章交付物、怎么读源码与 lit
- [Ch 01 环境、工具链与可复现实验](./01-environment-and-evidence.md)：`mlir-opt`/`mlir-translate`/`lit`、源码树布局、实验目录
- [Ch 02 builtin：类型与属性的宪法](./02-builtin-types-and-attrs.md)：`tensor`/`memref`/`vector` 类型、`affine_map`、`dense`/`sparse`、`module`
- [Ch 03 arith：标量语义与 index/signless/overflow](./03-arith-scalar-semantics.md)：signless integer、`index`、overflow flags、fastmath、cast 族

### Part 1 — 值语义与内存（Ch 04–10 + 练习 A）

- [Ch 04 tensor 类型系统与 Destination-Passing Style](./04-tensor-types-and-dps.md)：shape、`tensor.empty`、`ins`/`outs`、DPS 契约
- [Ch 05 tensor 切片族](./05-tensor-slicing-family.md)：`extract_slice`/`insert_slice`/`collapse_shape`/`expand_shape` 的 rank 语义
- [Ch 06 tensor 的 pad/pack/gather/scatter](./06-tensor-pad-pack-and-scatter.md)：pad 的边界、pack/unpack 的 layout、gather/scatter 的索引契约
- [Ch 07 memref 类型、strided layout 与 memory space](./07-memref-types-and-layout.md)：layout map、offset/stride、memory space、unranked
- [Ch 08 memref view 族](./08-memref-view-family.md)：`subview`/`cast`/`reinterpret_cast`/`reshape`/`transpose` 的合法性
- [Ch 09 Bufferization：one-shot 分析、冲突与 DPS 约束](./09-bufferization-one-shot.md)：`BufferizableOpInterface`、conflict、copy insertion、`to_tensor`/`to_buffer`
- [Ch 10 tensor↔memref 边界案例](./10-tensor-memref-boundary-cases.md)：alias、escape、layout conflict、跨函数边界
- [练习 A：写一个可 bufferize 的 tensor op](./practice-a-tensor-memref.md)：从 DPS 到 `one-shot-bufferize` 的完整闭环

### Part 2 — 结构化计算（Ch 11–17 + 练习 B）

- [Ch 11 Linalg 类型系统与 indexing maps](./11-linalg-types-and-maps.md)：迭代空间、map 的秩约束、broadcast/reduction 的读法
- [Ch 12 named op 与 generic](./12-linalg-named-vs-generic.md)：`linalg.matmul` 与 `linalg.generic` 的等价性、region、`linalg.yield`/`linalg.index`
- [Ch 13 LinalgOp、TilingInterface 与接口消费关系](./13-linalg-interfaces.md)：`LinalgOp`、`TilingInterface`、`DestinationStyleOpInterface` 的消费者
- [Ch 14 Tiling：scf.for 与 scf.forall](./14-linalg-tiling.md)：tile sizes、`getTiledImplementation`、`scf.forall` 的并行映射
- [Ch 15 Fusion：producer/consumer 与 tile-and-fuse](./15-linalg-fusion.md)：elementwise fusion、tile-and-fuse、fusion 的合法性
- [Ch 16 Vectorization 的入口与边界](./16-linalg-vectorization.md)：什么 op 可向量化、mask/predicate、vector 形状从哪来
- [Ch 17 linalg→loops/affine/parallel 的出口](./17-linalg-to-loops.md)：buffer 语义 vs tensor 语义、三条 lowering 路径
- [练习 B：手写 tiling + fusion](./practice-b-tiling-fusion.md)：不用 transform 方言，手写一次 tile-and-fuse

### Part 3 — 控制流与结构（Ch 18–21 + 练习 C）

- [Ch 18 scf.for/if/while：region 与 iter_args](./18-scf-regions-and-iter-args.md)：SSA 循环携带值、`scf.yield`、单块 region
- [Ch 19 scf.forall/parallel：并行语义与 mapping](./19-scf-forall-and-parallel.md)：`mapping`、`in_parallel`、`forall` 与 `parallel` 的取舍
- [Ch 20 cf/func：CFG、符号表与调用 interface](./20-cf-func-symbols-and-calls.md)：`cf.br`/`cond_br`、`func.func`/`call`、`FunctionOpInterface`/`CallOpInterface`
- [Ch 21 scf 的 canonicalize 与 lowering](./21-scf-canonicalize-and-lowering.md)：loop folding、`convert-scf-to-cf`、`scf.forall` 的出口
- [练习 C：把 scf.for 改成 forall 并保持语义](./practice-c-scf-to-forall.md)：依赖分析、mapping、正确性验证

### Part 4 — SIMD（Ch 22–26 + 练习 D）

- [Ch 22 vector 类型与 transfer_read/write](./22-vector-types-and-transfer.md)：vector shape、`permutation_map`、`mask`、`in_bounds`、padding
- [Ch 23 contract/reduction/fma/outerproduct](./23-vector-contract-and-reduction.md)：`vector.contract` 的 indexing maps、multi-reduction、FMA
- [Ch 24 mask、scalable、gather/scatter](./24-vector-mask-scalable-gather.md)：`vector.mask`、`vector<[N]>`、masked load/store、gather/scatter
- [Ch 25 vector→LLVM/SCF/GPU 的路径](./25-vector-lowering-paths.md)：`convert-vector-to-*`、`shape_cast`/`bitcast`、layout 合法化
- [Ch 26 案例：matmul 的向量化与降级](./26-vector-matmul-case.md)：从 `linalg.matmul` 到 `vector.contract` 到 LLVM
- [练习 D：手写 vector IR 并降级](./practice-d-vector-ir.md)：自己写 transfer/contract，跑通 `mlir-opt` + `mlir-translate`

### Part 5 — 出口（Ch 27–30 + 练习 E）

- [Ch 27 llvm 类型系统与 opaque pointer](./27-llvm-types-and-opaque-pointers.md)：`!llvm.ptr`、struct/array/vector、`llvm.func`、data layout
- [Ch 28 llvm op 族：GEP/load/store/alloca/call](./28-llvm-ops-and-gep.md)：`getelementptr` 的 source element type、`llvm.mlir.constant/global`、调用约定
- [Ch 29 translation 与 ABI](./29-llvm-translation-and-abi.md)：`mlir-translate --mlir-to-llvmir`、`LLVMTranslationInterface`、`emit_c_interface`
- [Ch 30 llvm 方言的调试与常见错误](./30-llvm-debugging.md)：verifier、类型不匹配、GEP/ABI 错误的定位
- [练习 E：从 memref 降到 llvm 并跑通](./practice-e-memref-to-llvm.md)：`finalize-memref-to-llvm` + `mlir-translate` + `llc`

### Part 6 — GPU（Ch 31–34 + 练习 F）

- [Ch 31 gpu 执行模型：module/func/launch](./31-gpu-execution-model.md)：`gpu.module`/`gpu.func`/`gpu.launch`、grid/block/thread、dimension 属性
- [Ch 32 thread/block/warp 原语与同步](./32-gpu-warp-and-memory.md)：`thread_id`/`block_id`、`barrier`、`all_reduce`、`shuffle`、`warp_execute_on_lane_0`、shared memory
- [Ch 33 GPU→NVVM/ROCDL/SPIRV](./33-gpu-lowering.md)：kernel outlining、launch lowering、三条目标路径
- [Ch 34 GPU pipeline 案例](./34-gpu-pipeline-case.md)：`linalg`→`gpu`→`nvvm` 的完整链路
- [练习 F：linalg→gpu→nvvm 的最小 pipeline](./practice-f-gpu-pipeline.md)：不用 transform 方言，手写一次 GPU 映射

### Part 7 — 选学与收束（Ch 35–38 + Final）

- [Ch 35 affine map、IntegerSet 与依赖分析](./35-affine-maps-and-dependence.md)：`AffineMap`、`IntegerSet`、`FlatAffineValueConstraints`、依赖方向
- [Ch 36 affine tiling、lower-affine 与 linalg 的关系](./36-affine-tiling-and-lowering.md)：`affine.for/if/load/store`、tiling、`lower-affine`
- [Ch 37 transform：调度方言的定位](./37-transform-dialect.md)：`transform.named_sequence`、`structured.*`、`match`、元层与计算层的边界
- [Ch 38 陌生方言解剖：以 TOSA 为例](./38-anatomy-of-unknown-dialect.md)：把七刀法迁移到没学过的方言
- [Final Project：tensor→linalg→vector→llvm 的可跑 pipeline](./final-project-dialect-pipeline.md)：整合全课 70% 的核心概念

## 每个方言的“七刀”

每章都按同一把手术刀解剖，方便横向对比：

1. **类型与不变量**：新增/约束了哪些类型？哪些组合非法？
2. **op 语义族**：按语义分类（数据搬运/计算/结构/查询），不按字母背。
3. **ODS / verifier / trait**：约束写在哪个 `.td`？verifier 守什么？trait 改变什么语义？
4. **interfaces**：实现谁、被谁消费？画出接口消费图。
5. **canonicalize / fold / CSE**：哪些 op 会折叠？合法性条件是什么？
6. **典型变换与 pipeline**：tiling、fusion、vectorization、bufferization、lowering 各在哪层。
7. **lowering 出口与源码坐标**：降到哪个方言、经过哪些 pass、源码在 `mlir/lib/Dialect/<X>/` 的哪个文件。

每章至少产出一张 **契约表**、一张 **op 语义族表**、一条**可复现实验**。所有断言给 `文件:行号`。

## 环境与证据

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --version
# LLVM version 24.0.0git
# Optimized build with assertions.
```

- 源码树：`/home/ubuntu/llvm/llvm-project`（`7c7a9072f736`，2026-11-20）
- 构建：`/home/ubuntu/llvm/builds/pr-ctpop`（RelWithDebInfo + assertions）
- 本章所有 `实测` 输出都来自这套工具链；GPU 章节的 PTX/SASS 部分标 `guided`，不伪造。

## 和已有课程的关系

| 课程 | 它负责什么 | 本课怎么用它 |
|---|---|---|
| [`mlir_core`](../mlir_core/README.md) | 全链路概览 + IR/Pass/ODS/Conversion 基础设施；方言只到“地图”层 | 复用基础设施章节，不再重复讲 Pass/ODS 入门 |
| [`mlir_dialect_engineering`](../mlir_dialect_engineering/README.md) | 自己造方言：ODS/TableGen/Conversion/upstream-ready | 复用“怎么定义 op/interface”的部分；本课反过来读官方方言怎么定义 |
| [`mlir_maintenance`](../mlir_maintenance/README.md) | 上游维护、lit、review、真实 `[mlir]` 提交 | 复用证据约定和源码阅读方法 |
| **本课** | 6+1 个生产方言逐个开膛，契约级、源码坐标、可复现实验 | 定位为“第二遍 MLIR”：从“会用”到“能改” |

## 学习方式建议

1. **读完一章就动手**：把章末的实验原样跑一遍，再改一个参数看 verifier 怎么报错。
2. **故意把它弄坏**：删一个 `outs`、把 `iterator_types` 的 `reduction` 改成 `parallel`、把 `permutation_map` 写成非置换——错误信息是最好的老师。
3. **读 lit 测试**：`mlir/test/Dialect/<X>/` 是比文档更准的契约说明；每个 `invalid.mlir` 都是一条负控。
4. **画接口消费图**：每学完一个方言，画一张“谁实现、谁消费”的图；这是从“会写 op”到“会改 pipeline”的分水岭。

## 精选资料

### 官方文档

- **[MLIR 官方文档](https://mlir.llvm.org/)** — 方言、Pass、Bufferization、Transform 的权威入口
- **[MLIR Dialects](https://mlir.llvm.org/docs/Dialects/)** — 每个方言的 op 列表与语义；行为不符预期时，这里和源码是最终仲裁
- **[Bufferization](https://mlir.llvm.org/docs/Bufferization/)** — one-shot bufferize 的分析、冲突与 copy insertion
- **[Transform Dialect](https://mlir.llvm.org/docs/Dialects/Transform/)** — 调度方言的定位与用法
- **[GPU Dialect](https://mlir.llvm.org/docs/Dialects/GPU/)** — 执行模型与 lowering 路径

### 论文与演讲

- **[MLIR: A Compiler Infrastructure for the End of Moore's Law](https://arxiv.org/abs/2002.11054)** — Lattner et al., 2020
  - **核心贡献**：多级 IR + dialect 的设计动机；解释为什么 MLIR 不只是一个新 IR。
  - **读哪里**：Section 2–4（dialect、operation、interface）；和本课 Part 0 直接对应。
- **[Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox-dubey-henry-chen.pdf)** — Tillet et al., MAPL 2019
  - **核心贡献**：tile-level IR 与 GPU 代码生成；和本课 Linalg/Vector/GPU 三部分互相印证。

### 社区与实现

- **[IREE](https://iree.dev/)** — 以 Linalg/Flow/HAL 为核心的端到端编译栈；观察真实 pipeline 怎么组合这些方言。
- **[LLVM MLIR 源码](https://github.com/llvm/llvm-project/tree/main/mlir)** — 本课所有 `源码依据` 的最终来源。
