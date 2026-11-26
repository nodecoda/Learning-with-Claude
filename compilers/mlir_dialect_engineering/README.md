# MLIR 方言工程：从源码到可合并的新方言

> 给已经会写 C++、用过 LLVM IR，想真正「读穿 MLIR、改得动核心、从零交付一个方言」的工程师。

这门课的主线不是 API 导览，而是一条交付链：**读源码建立不变量 → 用 ODS 定义类型/属性/操作 → 实现语义与接口 → 设计 conversion/bufferization → 降到 LLVM 并跑起来 → 补齐测试、文档与上游评审材料**。贯穿全课的案例是一个真实可构建的 `qtx`（量化张量）方言；最终你要交出的不是「能 parse 的玩具」，而是一个 upstream-ready 的方言。

基线：`/home/ubuntu/llvm/trees/pr-ctpop`，LLVM/MLIR `24.0.0git`，`builds/pr-ctpop` 为 `RelWithDebInfo + assertions + BUILD_SHARED_LIBS`，已构建 `mlir-opt` / `mlir-tblgen` / `mlir-translate` / `clang` / `llc`。

> 证据约定：`实测` = 在本机这棵树 + 这个构建上真实跑出的输出；`源码依据` = 对照 `pr-ctpop` 里的文件与行号；`guided` = 需要额外构建配置或当前环境不具备、正文明确标注预期行为且不伪造输出。所有「实测」都应当能被你按同一条命令复现。

## 为什么学这个？

- **「会写 pass」和「会设计方言」是两件事**：前者是局部变换，后者要在类型系统、verifier、接口、conversion 和目标后端之间做一整套一致性决策。真实 bug 大多不在 pattern 里，而在这些决策的接缝上。
- **源码是唯一的规格**：ODS 生成物、接口默认实现、conversion 的 legality 与 materialization，文档只讲意图，行为要读 `mlir/lib` 与 `mlir/include` 才能确认。
- **方言是 MLIR 生态的扩展单位**：IREE、Torch-MLIR、CIRCT、Triton 都是「一组方言 + 一套 conversion」；能独立交付方言，才有资格改这些项目的核心。
- **上游门槛是可学的**：一个小而完整的方言，配上负控测试、bytecode 测试、文档与 release notes，就是一份可评审的补丁形状。
- **与本仓库其它课程互补**：`mlir_core` 给全貌与 API，`mlir_maintenance` 给维护流程；本课补的是「从零造一个方言并把它送进主干」的工程能力。

## 先修知识

- **C++17**（程度：模板、CRTP、虚函数、`std::function`；能读 1000 行级头文件）
- **LLVM IR 与后端基础**（程度：module/function/basic block、SSA、`llc`、数据布局）
- **MLIR 基础**（程度：跑过 `mlir-opt` 的 pass pipeline，知道 dialect/op/type/attr/pass/pattern 是什么；读过 `mlir_core` Part 0–2 即可）
- **CMake + Ninja + lit**（程度：能配 out-of-tree 工程、读编译错误、跑单条 lit）
- 不要求：写过 TableGen backend、写过 conversion、读过 MLIR 核心源码

## 与既有课程的关系

| 课程 | 已经讲了什么 | 本课新增什么 |
|---|---|---|
| [`compilers/mlir_core`](../mlir_core/README.md) | 23.1.4 的概念全景、IR 对象模型、Pass/Pattern、基础 conversion | **源码级不变量**、trunk 24.0.0git 的真实 API、完整方言交付链 |
| [`compilers/mlir_maintenance`](../mlir_maintenance/README.md) | 维护视角：树审计、lit 基线、真实 `[mlir]` 提交与 PR | **设计视角**：从需求到方言 spec、类型/接口/转换的取舍、qtx 全实现 |
| [`compilers/tablegen_internals`](../tablegen_internals/README.md) | TableGen Record/Init 与生成器内部 | 只取所需：`mlir-tblgen` 的 `OpDefinitionsGen` / `AttrOrTypeDefGen` 逐行读 |
| [`compilers/ai_compiler`](../ai_compiler/README.md) | AI 编译器的整体分层与量化概念 | 把量化语义落成一个可验证、可降级的 MLIR 方言 |

## 课程地图

### Part 0 — 基地与地图（Ch 0–3）

- [Ch 0 环境、证据闭环与树审计](./00-environment-and-evidence.md)：确认构建与源码同一版本，建立可复现实验记录
- [Ch 1 mlir/ 源码地图与库边界](./01-source-map.md)：IR/Support/TableGen/Tools/Dialect/Conversion 的依赖方向
- [Ch 2 构建系统：把新方言挂进真实构建](./02-build-system-and-new-dialect.md)：CMake target、生成规则、out-of-tree 与 in-tree 的差别
- [Ch 3 四个真实方言的解剖](./03-anatomy-of-real-dialects.md)：`arith` / `scf` / `linalg` / `llvm` 的形状与边界

### Part 1 — 核心 IR 不变量（Ch 4–8 + 练习 A）

- [Ch 4 Operation/Block/Region/Value 对象模型](./04-operation-object-model.md)：所有权、生命周期、SSA 作用域、遍历
- [Ch 5 类型与属性的存储](./05-type-attribute-storage.md)：`StorageUniquer`、TypeID、参数 hash、uniquing
- [Ch 6 Properties、discardable 属性与 bytecode](./06-properties-and-bytecode.md)：inherent/discardable、properties、bytecode 兼容
- [Ch 7 Verifier、diagnostics 与错误恢复](./07-verifier-and-diagnostics.md)：verifier 顺序、负控测试、诊断锚点
- [Ch 8 安全修改 IR](./08-modifying-ir-safely.md)：rewriter、listener、use-list、erase、并发边界
- [练习 A：给 qtx 装 verifier、bytecode 与负控](./practice-a-ir-invariants.md)

### Part 2 — ODS 与生成链（Ch 9–13 + 练习 B）

- [Ch 9 ODS 语言与语义](./09-ods-language.md)：Op/Operand/Result/Attr/Type/Region/Successor 的完整词汇表
- [Ch 10 mlir-tblgen 生成物逐行解剖](./10-tblgen-generated-code.md)：generated `.h.inc` / `.cpp.inc` 的每个函数
- [Ch 11 assemblyFormat 与自定义 parser/printer](./11-assembly-format.md)：声明式格式的边界、往返测试、错误位置
- [Ch 12 Trait、Interface 与 C++ 分派机制](./12-traits-and-interfaces.md)：CRTP、Concept、ExternalModel、接口表
- [Ch 13 方言注册、依赖与插件](./13-dialect-registration.md)：dependent dialects、extension、registry、bytecode 加载
- [练习 B：自定义 type/attr + interface + 往返测试](./practice-b-ods-and-interfaces.md)

### Part 3 — 方言语义与实现（Ch 14–19 + 练习 C）

- [Ch 14 方言设计方法论](./14-dialect-design.md)：抽象层次、IR 形状、ownership、命名与兼容性
- [Ch 15 参数化类型与属性设计](./15-parametric-types.md)：`qtx.qtensor`、存储布局、symbol 与 enum attr
- [Ch 16 副作用、别名与内存语义](./16-effects-and-aliasing.md)：`MemoryEffectOpInterface`、AliasAnalysis、`Pure` 的边界
- [Ch 17 Fold、canonicalize、CSE 与收敛](./17-folding-and-canonicalization.md)：什么 fold 是合法的、greedy driver 如何收敛
- [Ch 18 用接口表达能力](./18-capability-interfaces.md)：InferType、ReifyShapes、DestinationStyle、Tiling、Bufferizable
- [Ch 19 自定义 Pass、pipeline 与 analysis](./19-passes-and-pipelines.md)：pass 注册、pipeline 文本、analysis 缓存与失效
- [练习 C：给 qtx 加 fold、canonicalize 与接口](./practice-c-semantics.md)

### Part 4 — 转换、降级与执行（Ch 20–24 + 练习 D）

- [Ch 20 DialectConversion 源码与 legality](./20-dialect-conversion.md)：ConversionTarget、pattern、partial/full conversion
- [Ch 21 TypeConverter 深挖](./21-type-converter.md)：1:N、materialization、`unrealized_conversion_cast`
- [Ch 22 Bufferization](./22-bufferization.md)：one-shot 模型、为何 qtx 不实现、linalg 之后再 bufferize
- [Ch 23 降到 LLVM dialect](./23-lowering-to-llvm.md)：ABI、数据布局、func/cf/arith/memref 的对应
- [Ch 24 从 MLIR 到可执行](./24-execution-and-c-api.md)：`mlir-translate`、ExecutionEngine、C API
- [练习 D：qtx → linalg → LLVM → 运行](./practice-d-lowering.md)

### Part 5 — 专家工具箱（Ch 25–28）

- [Ch 25 测试工程](./25-test-engineering.md)：lit、`split-input-file`、`verify-diagnostics`、update 脚本、bytecode 测试
- [Ch 26 调试](./26-debugging.md)：IR dump、`-debug-only`、gdb、`mlir-reduce`、崩溃复现
- [Ch 27 性能与规模](./27-performance-and-scale.md)：编译时间、pipeline、IR 规模、并行与内存
- [Ch 28 修改核心](./28-modifying-core.md)：何时改 core、何时用 extension；三个真实补丁的解剖

### Part 6 — 交付与上游（Ch 29–31 + Final）

- [Ch 29 文档、版本与 release notes](./29-docs-versioning.md)：生成文档、bytecode 版本、兼容性承诺
- [Ch 30 上游评审与 PR 流程](./30-upstream-review.md)：补丁形状、测试矩阵、review 关注点
- [Ch 31 端到端复盘](./31-end-to-end-retrospective.md)：qtx 从 spec 到 upstream-ready 的完整回放
- [Final Project：交付一个 upstream-ready 的 qtx 方言](./final-project-qtx.md)

## 学习方式建议

1. **每章都开一个终端**：本课的结论都能用 `mlir-opt` / `mlir-tblgen` / `qtx-opt` 复现；不要只读结论。
2. **先预测再运行**：看到一段 IR，先写下「verifier 会不会报错、canonicalize 会不会动它」，再跑命令对答案。
3. **故意把它弄坏**：删掉 verifier、改错 storage 参数、把 fold 写成不合法版本，观察崩溃/静默错误/测试失败三种不同后果。
4. **以 `qtx-spec.md` 为合同**：实现与 spec 冲突时，先判断是 spec 该改还是实现错了；这个判断本身就是方言设计能力。
5. **每完成一个 Part 做一次复盘**：把该 Part 的「不变量」写成十条以内，后面章节会反复用到。

## 精选资料库

### 官方文档

- **[MLIR 文档首页](https://mlir.llvm.org/docs/)**：整个文档集的入口；先读 "MLIR: A New Approach to IR" 建立多级 IR 直觉。
- **[Defining Dialects](https://mlir.llvm.org/docs/DefiningDialects/)**：ODS、type/attr、interface 的权威说明；Ch 9–13 的对照物。
- **[Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/)**：legality、TypeConverter、materialization；Ch 20–21 的依据。
- **[Bufferization](https://mlir.llvm.org/docs/Bufferization/)**：one-shot bufferize 的模型；Ch 22 的依据。
- **[MLIR Bytecode](https://mlir.llvm.org/docs/BytecodeFormat/)**：bytecode 格式与版本语义；Ch 6、29 的依据。
- **[MLIR Interfaces](https://mlir.llvm.org/docs/Interfaces/)**：op/type/attr interface 的机制；Ch 12、18 的依据。

### 源码锚点（本树）

- **`mlir/include/mlir/IR/Operation.h`**：Operation 的对象模型、operand/result 存储、trait 检测。
- **`mlir/include/mlir/Support/StorageUniquer.h`**：type/attr uniquing 的核心。
- **`mlir/lib/TableGen/OpDefinitionsGen.cpp`**：ODS 生成物的来源；Ch 10 逐段读。
- **`mlir/lib/Conversion/ArithToLLVM/`**、**`mlir/lib/Conversion/FuncToLLVM/`**：转换 pattern 的真实写法。
- **`mlir/lib/Dialect/Quant/`**：真实量化方言，和 `qtx` 对照读。
- **`mlir/examples/standalone/`**：最小 out-of-tree 方言工程；Ch 2 的构建基线。

### 论文与演讲

- **[MLIR: A Compiler Infrastructure for the End of Moore's Law (arXiv:2002.11054)](https://arxiv.org/abs/2002.11054)**：多级 IR 与 dialect 组合的设计论证；Ch 1、14 的理论背景。
- **[MLIR: Scaling Compiler Infrastructure for Domain Specific Computation (CGO 2021)](https://doi.org/10.1109/CGO51591.2021.9370308)**：正式论文版，讲 dialect 边界与工程取舍。
- **[LLVM Developers' Meeting](https://llvm.org/devmtg/)**：每年都有 MLIR 方言设计与 conversion 的实战演讲。

### 读完之后

- **[IREE](https://github.com/iree-org/iree)**：生产级 MLIR 方言与 pipeline 组织方式。
- **[Torch-MLIR](https://github.com/llvm/torch-mlir)**：PyTorch → MLIR 的方言边界与 conversion 设计。
- **[CIRCT](https://github.com/llvm/circt)**：硬件方言的接口化与 lowering 策略。

## 课程状态

✅ **全部完成（2026-11-26）**：README + `qtx-spec.md` + 32 章 + 4 练习 + Final，共 **39 篇、19,127 行**；参考实现 `qtx/` 28 个文件 2,491 行（CMake + ODS + C++ + lit）。

- **参考实现实测**：`ninja -C /tmp/qtx-build check-qtx` → **5/5 通过**；`qtx-opt --show-dialects` 含 `qtx`；`qtx → linalg → memref → LLVM → .ll → 可执行文件` 的端到端流水线返回退出码 `1`（与 `1.5 → 3 → 1.5 → 1` 的语义一致）；`mlir-runner` 同一 IR 输出 `1`。
- **实验覆盖**：`mlir-opt` / `mlir-tblgen` / `mlir-translate` / `mlir-runner` / `llvm-lit` / `clang` 的真实输出；`qtx-opt` 的 parse/print、22 条负控、fold、conversion、bytecode 往返；gdb、IR dump、lit、性能计时均在正文出现。
- **源码依据**：行号对照 `pr-ctpop`（`a7d90aac02d6`）与 `qtx/` 快照逐条核对；核心章节的 `file:line` 均可复查。
- **guided 边界**：GPU/SPIR-V 二进制、完整 `check-mlir`、PR 的 push/merge 写操作、部分 `TilingInterface`/`BufferizableOpInterface` 扩展未在本机实跑，正文均已就地标注「未实测」或「参考」。
- **已知限制**：qtx v0.1 只支持静态 shape、per-tensor 量化；v0.2 的 bytecode/文档/e2e lit 是 Final 的交付任务，不是 v0.1 已完成的证据。
