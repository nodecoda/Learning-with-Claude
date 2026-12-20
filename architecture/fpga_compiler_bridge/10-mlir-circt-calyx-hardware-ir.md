# Ch 10 — MLIR/CIRCT/Calyx：硬件 IR 与 lowering

> **目标**：把 Ch 7–9 的 tiling、调度和接口概念接到硬件 IR 上。能用 `mlir-opt` 把 `linalg.matmul` 逐步 lower 到 `memref` 和 `scf.for`，解释每一步 IR 语义变化；理解 CIRCT 与 Calyx 在硬件 IR 生态中的位置，并知道如何继续把高层 IR 降到控制/数据流和 RTL。

> **环境**：Ubuntu 24.04（Linux x86_64）；`/data/build-mlir/bin/mlir-opt`（LLVM 24.0.0git）。本机没有安装 `circt-opt` 和 `calyx`，CIRCT/Calyx 部分标注为“未实测，理论预期（guided）”。

## 为什么需要这个？

编译器工程师进入 FPGA 领域，最容易形成差异化的地方不是再写一遍 HLS pragma，而是理解**硬件 IR 的层次和 lowering**。软件编译器有 AST → IR → 机器码；硬件编译器需要把高层张量/循环表示，逐步降到：

- 显式内存和地址计算（`memref`、`affine`）；
- 循环和条件控制（`scf`、`cf`）；
- 并行/流式数据流（`vector`、`handshake`、Calyx `control`）；
- 硬件结构（`hw`、`comb`、`seq`、`sv`）。

这条 lowering 链和软件编译器的 pass pipeline 很像，但多了三个约束：**空间并行、存储端口、时序**。MLIR 的方言（dialect）机制让你可以把不同抽象层次分开，每个 pass 只负责一小步合法变换；CIRCT 把 MLIR 扩展到硬件，Calyx 则提供了另一套面向控制/数据流的硬件 IR。

如果你只会写 RTL，很难系统化地做 tiling、调度和 DSE；如果你只会写软件 IR，又会忽略硬件端口和时序。把两者接起来，就是硬件编译器工程师的核心能力。

## 先建立直觉：从“数学表达式”到“硬件连接”

看一个 4×4 矩阵乘法的 lowering 路径：

```
tensor<4x4xf32> + linalg.matmul         高层：张量、命名算子
        │  generalize / tile / fuse
        ▼
linalg.generic + indexing_maps          中层：显式循环语义、读写关系
        │  bufferize
        ▼
memref<4x4xf32> + linalg.generic        显式内存：A/B/C 是 buffer
        │  convert-linalg-to-loops
        ▼
scf.for + memref.load/store + arith     循环 + 地址 + 算术
        │  affine / vector / 并行化
        ▼
地址生成 + 向量/并行访存 + MAC          硬件数据通路
        │  CIRCT / Calyx / 自定义 lowering
        ▼
hw/comb/seq 或 Calyx control + cell       RTL 结构
```

每一步都在做“语义具体化”：

- `tensor` 是不可变值，`memref` 是可读写缓冲区；
- `linalg.matmul` 表达“这是矩阵乘”，`linalg.generic` 把索引映射和标量计算展开；
- `scf.for` 表达循环，后续可以 tiling、pipeline、unroll；
- `memref.load/store` 表达真实内存访问，后续要映射到 BRAM/寄存器端口；
- `arith.mulf/addf` 最终映射到 DSP/LUT。

## 实测：把 `linalg.matmul` lower 到循环

输入文件 `gemm.mlir`：

```mlir
module {
  func.func @matmul(%A: tensor<4x4xf32>, %B: tensor<4x4xf32>, %C: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %0 = linalg.matmul ins(%A, %B : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%C : tensor<4x4xf32>) -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
```

### 第一步：generalize 命名算子

```bash
/data/build-mlir/bin/mlir-opt --linalg-generalize-named-ops gemm.mlir
```

实测输出：

```mlir
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  func.func @matmul(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>, %arg2: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %0 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"]} ins(%arg0, %arg1 : tensor<4x4xf32>, tensor<4x4xf32>) outs(%arg2 : tensor<4x4xf32>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %1 = arith.mulf %in, %in_0 : f32
      %2 = arith.addf %out, %1 : f32
      linalg.yield %2 : f32
    } -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
```

这里出现了三个索引映射：

- `(d0, d1, d2) -> (d0, d2)`：A 的 `[i, k]`；
- `(d0, d1, d2) -> (d2, d1)`：B 的 `[k, j]`；
- `(d0, d1, d2) -> (d0, d1)`：C 的 `[i, j]`。

`iterator_types = ["parallel", "parallel", "reduction"]` 明确告诉编译器：`i` 和 `j` 可以并行，`k` 是归约维。这个信息是后续 tiling、并行化和调度的基础。

### 第二步：bufferize 到 memref

```bash
/data/build-mlir/bin/mlir-opt \
  --linalg-generalize-named-ops \
  --one-shot-bufferize="bufferize-function-boundaries" \
  gemm.mlir
```

实测输出：

```mlir
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  func.func @matmul(%arg0: memref<4x4xf32, strided<[?, ?], offset: ?>>, %arg1: memref<4x4xf32, strided<[?, ?], offset: ?>>, %arg2: memref<4x4xf32, strided<[?, ?], offset: ?>>) -> memref<4x4xf32, strided<[?, ?], offset: ?>> {
    linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"]} ins(%arg0, %arg1 : memref<4x4xf32, strided<[?, ?], offset: ?>>, memref<4x4xf32, strided<[?, ?], offset: ?>>) outs(%arg2 : memref<4x4xf32, strided<[?, ?], offset: ?>>) {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %0 = arith.mulf %in, %in_0 : f32
      %1 = arith.addf %out, %0 : f32
      linalg.yield %1 : f32
    }
    return %arg2 : memref<4x4xf32, strided<[?, ?], offset: ?>>
  }
}
```

注意变化：

- 函数参数从 `tensor` 变成了 `memref`，并且带 `strided<[?, ?], offset: ?>`，表示运行时步长和偏移；
- `outs(%arg2)` 现在是对 C 缓冲区的读写，不再是不可变值；
- 返回值从 `%0` 变成了 `%arg2`，因为 C 已经在原地更新。

`one-shot-bufferize` 会把 tensor 语义转换成显式 buffer 语义，并处理函数边界。硬件加速器最终要落到 BRAM/DDR 和端口上，所以 bufferize 是必经之路。

### 第三步：把 linalg.generic 降成循环

```bash
/data/build-mlir/bin/mlir-opt \
  --linalg-generalize-named-ops \
  --one-shot-bufferize="bufferize-function-boundaries" \
  --convert-linalg-to-loops \
  gemm.mlir
```

实测输出：

```mlir
module {
  func.func @matmul(%arg0: memref<4x4xf32, strided<[?, ?], offset: ?>>, %arg1: memref<4x4xf32, strided<[?, ?], offset: ?>>, %arg2: memref<4x4xf32, strided<[?, ?], offset: ?>>) -> memref<4x4xf32, strided<[?, ?], offset: ?>> {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    scf.for %arg3 = %c0 to %c4 step %c1 {
      scf.for %arg4 = %c0 to %c4 step %c1 {
        scf.for %arg5 = %c0 to %c4 step %c1 {
          %0 = memref.load %arg0[%arg3, %arg5] : memref<4x4xf32, strided<[?, ?], offset: ?>>
          %1 = memref.load %arg1[%arg5, %arg4] : memref<4x4xf32, strided<[?, ?], offset: ?>>
          %2 = memref.load %arg2[%arg3, %arg4] : memref<4x4xf32, strided<[?, ?], offset: ?>>
          %3 = arith.mulf %0, %1 : f32
          %4 = arith.addf %2, %3 : f32
          memref.store %4, %arg2[%arg3, %arg4] : memref<4x4xf32, strided<[?, ?], offset: ?>>
        }
      }
    }
    return %arg2 : memref<4x4xf32, strided<[?, ?], offset: ?>>
  }
}
```

现在 IR 已经完全展开成硬件编译器熟悉的形式：

- 三层 `scf.for`：`i`、`j`、`k`；
- 每次迭代从 `A[i,k]`、`B[k,j]`、`C[i,j]` 读三个元素；
- 一次 `arith.mulf` 和一次 `arith.addf`；
- 把结果写回 `C[i,j]`。

这就是 Ch 7 里 roofline 和 tiling 所分析的循环结构，也是 Ch 8 里 HLS 调度器看到的 DFG 来源。

### 版本差异：为什么不能只跑 `--convert-linalg-to-loops`

在本机的 LLVM 24.0.0git 构建里，单独运行：

```bash
/data/build-mlir/bin/mlir-opt --convert-linalg-to-loops gemm.mlir
```

输出仍然保留 `linalg.matmul`，没有降成循环：

```mlir
module {
  func.func @matmul(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>, %arg2: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %0 = linalg.matmul ins(%arg0, %arg1 : tensor<4x4xf32>, tensor<4x4xf32>)
                       outs(%arg2 : tensor<4x4xf32>) -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
```

原因是这个版本的 `convert-linalg-to-loops` 没有直接处理命名算子 `linalg.matmul`，需要先用 `linalg-generalize-named-ops` 把它变成 `linalg.generic`，再 bufferize，再降循环。不同 LLVM/MLIR 版本的 pass 行为会变化；遇到“pass 没生效”时，先检查 pass 的输入方言和版本，而不是怀疑 IR 写错。

## 从循环 IR 到硬件 IR

把上面的 `scf.for + memref.load/store + arith` 继续往下走，就进入硬件编译器关心的层次：

| 高层 IR | 硬件含义 | 可能的 lowering |
|---|---|---|
| `tensor<4x4xf32>` | 抽象矩阵 | `memref` → BRAM/DDR buffer |
| `linalg.matmul` / `linalg.generic` | 矩阵乘语义 | tiled loop nest / MAC 阵列 |
| `scf.for` | 循环 | FSM 计数器、流水线、展开 |
| `memref.load/store` | 内存访问 | BRAM 端口、寄存器、AXI 突发 |
| `arith.mulf/addf` | 算术 | DSP、LUT、流水线寄存器 |
| `func.func` | 模块边界 | RTL module + 接口握手 |
| `affine` / `vector` | 地址与并行 | 地址生成器、SIMD/并行 lane |
| `handshake` / Calyx `control` | 数据流与控制 | valid/ready、FIFO、FSM |

在硬件 lowering 中，有三个软件 IR 不常强调的问题：

1. **内存端口**：`memref.load` 在软件里可以任意并发，在硬件里受 BRAM 端口数限制。需要 `array_partition`、bank 划分或复制存储。
2. **循环携带依赖**：`C[i,j]` 的累加在 `k` 循环中形成依赖，限制 II；需要拆归约或改变累加顺序。
3. **时序**：软件 IR 没有时钟周期；硬件 IR 必须把组合逻辑切到流水线级，满足目标频率。

## CIRCT：MLIR 生态里的硬件编译器基础设施

CIRCT（Circuit IR Compilers and Tools）把 MLIR 的方言/pass 基础设施扩展到硬件。常见的方言和概念包括：

- **HW**：模块、端口、实例、参数化硬件结构；
- **Comb**：组合逻辑；
- **Seq**：时序逻辑、寄存器、时钟；
- **Handshake**：基于 valid/ready 的数据流，和 Ch 3–4 的握手直接对应；
- **FIRRTL**：Chisel 生态的硬件 IR；
- **SV**：SystemVerilog 生成与导出。

CIRCT 的典型流程是把高层计算/数据流 IR 逐步降到 `handshake`、`hw`、`comb`、`seq`，最后生成 SystemVerilog 或 Verilog。它和 HLS 的关系不是“替代 HLS”，而是提供可复用的硬件 IR 基础设施：你可以写自己的 dialect、pass 和 lowering，而不必从零造一套 IR。

本机没有安装 `circt-opt`，下面只给出 guided 检查步骤，**未实测**：

```bash
# 安装 CIRCT 后，先看当前版本支持哪些方言和 pass
circt-opt --help
circt-opt --show-dialects
```

学习时重点关注：

- `handshake` 方言如何表达 valid/ready 流和 FIFO；
- `hw`/`comb`/`seq` 如何表达模块、组合逻辑和寄存器；
- `circt-opt` 的 pass pipeline 如何从高层方言降到 `hw`/`sv`；
- 不同 CIRCT 版本的 pass 名称和方言支持会变化，以 `--help` 和官方文档为准。

## Calyx：面向控制与数据流的硬件 IR

Calyx 是另一套面向硬件加速器的 IR/编译器，核心抽象包括：

- **cell**：计算单元、寄存器、存储器等硬件组件；
- **group**：一组组合逻辑赋值；
- **control**：顺序、并行、条件、循环等控制结构；
- **component**：模块边界和端口；
- **FSM**：控制逻辑生成的状态机。

Calyx 的 IR 把“数据通路（cells/groups）”和“控制（control）”分开，这和 HLS 的调度结果很接近：调度器决定哪些操作在哪个周期执行，Calyx 用 control 结构表达这些顺序和并行关系。Calyx 可以输出 Verilog，也常和 Dahlia、Fud 等工具配合使用。

本机没有 `calyx` 可执行文件，以下命令是 guided，**未实测**：

```bash
# 安装 Calyx 后查看版本和用法
calyx --version
calyx --help
```

学习时重点看：

- 一个 `component` 如何声明端口和 cell；
- `control` 如何表达 `seq`、`par`、`if`、`while`；
- `group` 如何连接数据通路；
- Calyx 编译器如何把 control 编译成 FSM 和 Verilog。

## 对比与取舍

| IR/工具 | 抽象层次 | 优势 | 局限 | 适用场景 |
|---|---|---|---|---|
| MLIR `linalg`/`scf`/`memref` | 高层张量到循环/内存 | 方言清晰、pass 可组合、生态大 | 不直接描述硬件时序和端口 | 计算图优化、tiling、bufferize |
| CIRCT | 硬件方言与 lowering | 复用 MLIR 基础设施、覆盖 HW/Comb/Seq/Handshake | 版本演进快、学习曲线陡 | 硬件编译器、RTL 生成、EDA 工具 |
| Calyx | 控制/数据流 IR | 控制与数据通路分离、适合加速器 | 生态相对小、需要配合前端 | 加速器 IR、调度与 FSM 生成 |
| HLS pragma | C++ + 工具指令 | 上手快、适合快速 DSE | 对微架构控制有限、依赖厂商工具 | 算法原型、快速迭代 |
| 手写 RTL | 寄存器/组合逻辑 | 精确控制时序和资源 | 开发慢、难参数化 | 极限性能、特殊接口 |

选择取决于目标：如果你要做编译器优化和 pass 复用，MLIR/CIRCT 更合适；如果你要研究控制/数据流分离和加速器 IR，Calyx 很值得读；如果你要快速把算法变成可用的 FPGA IP，HLS 更直接；如果时序/面积要求极限，最终仍要回到 RTL。

## 踩雷集锦

1. **把 `tensor` 当成硬件内存**：`tensor` 是不可变值，不能直接映射到 BRAM；必须先 bufferize 成 `memref`，再考虑端口和布局。
2. **跳过 generalize 直接降循环**：本机版本里 `--convert-linalg-to-loops` 不处理 `linalg.matmul`，需要先 generalize 成 `linalg.generic`。不同版本行为不同，先看 IR 和 pass 文档。
3. **以为 lowering 完就能跑硬件**：`scf.for + memref` 仍然没有时钟、复位、握手、端口和资源约束；还要继续做硬件调度、绑定和 RTL 生成。
4. **忽略内存布局和步长**：`memref<4x4xf32, strided<[?, ?], offset: ?>>` 是运行时步长；硬件地址生成器要能处理行优先、分块和边界。
5. **把 CIRCT/Calyx 当黑盒**：不同版本的 pass、方言和 CLI 会变化；先用 `--help`、`--show-dialects` 和官方文档确认，不要照抄旧命令。
6. **在高层 IR 里忽略时序**：`linalg`/`scf` 没有时钟周期概念；同一个 IR 可以映射成不同 II、不同 Fmax 的硬件，必须把调度和时序约束带下去。

## 进阶：写一个自己的硬件 lowering pass

如果你想从“会用 MLIR”走到“能做硬件编译器”，可以尝试下面的小项目：

1. 给 `linalg.matmul` 写一个 tiling pass，把 `4×4×4` 分成 `2×2×2` 的 tile，生成外层 `scf.for` 和内层 tile 循环；
2. 给 `scf.for` 加一个 `pipeline` 标注，或者把循环展开成并行 MAC 操作；
3. 把 `memref` 映射到“BRAM bank”属性，记录每个 buffer 的端口数和容量；
4. 写一个分析 pass，统计每个循环的 FLOPs、访存字节数和 AI，输出到 metadata；
5. 把分析结果接到 Ch 9 的 DSE 模型，自动选择 tile 和并行度；
6. 如果安装了 CIRCT，尝试把 `handshake` 方言的 producer/consumer 降到 `hw`/`sv`，对照 Ch 3 的 valid/ready 实现。

这个项目不需要商业工具，用 `mlir-opt` 和 C++/Python 就能做出一个“从 linalg 到 tiling 分析”的原型。它能直接作为 Final Project 的编译器前端。

## 动手练习

1. 把 `gemm.mlir` 的矩阵改成 `8x8`，重新运行三步 pipeline，确认循环边界从 `4` 变成 `8`。
2. 在 `mlir-opt` 命令中加 `--mlir-print-ir-after-all`，观察每一步 IR 的变化（注意输出会写到 stderr）。
3. 用 `--linalg-generalize-named-ops` 后，手工在 IR 里把 `iterator_types` 的 `reduction` 改成 `parallel`，思考为什么这会改变语义（不要把这个改坏的 IR 当成正确结果）。
4. 画出 `scf.for + memref.load/store` 到硬件数据通路的映射：哪些操作变成地址生成器，哪些变成 BRAM 端口，哪些变成 MAC。
5. 阅读 CIRCT 的 `handshake` 方言文档，写出它与 Ch 4 的 AXI4-Stream `tvalid/tready` 的对应关系。
6. 阅读 Calyx 的 `control` 文档，写出 `seq`、`par`、`while` 分别对应什么样的硬件状态机或并行结构。

## 本章重点整理

- MLIR 的 lowering 是分层的：`linalg.matmul` → `linalg.generic` → `memref` → `scf.for + memref.load/store + arith`。
- `tensor` 是不可变值，`memref` 是显式缓冲区；bufferize 是软件 IR 走向硬件内存的必经步骤。
- 本机 LLVM 24.0.0git 需要先 generalize 再 bufferize，再 `convert-linalg-to-loops`；单独跑最后一个 pass 不会降 `linalg.matmul`。
- CIRCT 把 MLIR 扩展到 HW/Comb/Seq/Handshake 等硬件方言；Calyx 把控制与数据通路分开表达。
- 高层 IR 不包含时序和端口；硬件 lowering 必须补上调度、资源绑定、握手和存储端口约束。

## 自我检核

- [ ] 能画出 `linalg.matmul` 到 `scf.for` 的三步 lowering，并说出每一步改变了什么语义。
- [ ] 能解释 `tensor` 与 `memref` 的区别，以及为什么硬件需要 bufferize。
- [ ] 能解释 `indexing_maps` 和 `iterator_types` 在矩阵乘里的含义。
- [ ] 能说出本机版本为什么不能单独用 `--convert-linalg-to-loops` 降 `linalg.matmul`。
- [ ] 能说出 CIRCT 和 Calyx 各自解决什么问题，以及它们和 HLS 的关系。
- [ ] 能列出至少三个高层 IR 到硬件 IR 之间必须补上的约束。

## 延伸阅读

- **[MLIR Linalg Dialect 文档](https://mlir.llvm.org/docs/Dialects/Linalg/)** — LLVM/MLIR
  - **读哪里**：`linalg.generic`、`indexing_maps`、`iterator_types` 和 named ops 部分；先看 matmul 的例子。
  - **能学到什么**：Linalg 如何用索引映射描述循环和访存，以及 named op 和 generic op 的关系。
  - **和本章的关联**：本章的 `linalg.matmul → linalg.generic` 就来自这套抽象；理解它是写 tiling/fusion pass 的前提。

- **[MLIR Bufferization 文档](https://mlir.llvm.org/docs/Bufferization/)** — LLVM/MLIR
  - **读哪里**：One-Shot Bufferize、function boundary bufferization、memory space 和 layout 部分。
  - **能学到什么**：tensor 如何变成 memref，函数边界如何处理，以及 bufferize 的约束和冲突。
  - **和本章的关联**：本章的 `--one-shot-bufferize="bufferize-function-boundaries"` 就是这篇文档的最小示例。

- **[CIRCT 文档](https://circt.llvm.org/docs/)** — CIRCT 项目
  - **读哪里**：Dialects 下的 HW、Comb、Seq、Handshake、FIRRTL 和 SV 文档；先看 Handshake 和 HW。
  - **能学到什么**：MLIR 如何表达硬件模块、组合/时序逻辑和 valid/ready 数据流，以及 CIRCT 的 lowering 流程。
  - **和本章的关联**：本章只介绍了 CIRCT 的定位；读完后可以尝试把 Ch 4 的 AXI4-Stream 映射到 Handshake 方言。

- **[Calyx 文档](https://calyxir.org/)** — Calyx 项目
  - **读哪里**：Language Reference 里的 `component`、`cell`、`group`、`control` 和 `seq`/`par` 部分。
  - **能学到什么**：控制与数据通路分离的硬件 IR 如何表达顺序、并行、条件和循环。
  - **和本章的关联**：Calyx 的 control 结构可以和 Ch 3 的 FSM、Ch 8 的调度结果对照。

- **仓库内相关课程**：
  - [MLIR Core](../../compilers/mlir_core/README.md)：MLIR 方言、pass、bufferization 和 lowering 的系统课程。
  - [MLIR Dialect Anatomy](../../compilers/mlir_dialect_anatomy/README.md)：如何设计自己的方言和 pass，适合继续做硬件 dialect。
  - [Compiler Backend](../../compilers/compiler_backend/README.md)：LLVM 后端、指令选择和寄存器分配，和 Ch 11/Practice D 的自定义指令闭环直接相关。

下一章把验证、形式方法和自定义指令接起来：先用 golden model 和 Yosys 形式检查保证正确性，再把自定义 MAC 指令从编码、RTL 一路接到 LLVM 后端。

→ [Ch 11 验证、形式方法与自定义指令闭环](./11-verification-formal-custom-instruction.md)
