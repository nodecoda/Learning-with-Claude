# FPGA 编译器工程师切入课：从 RTL 地基到 HLS、加速器与硬件编译器

> 给已经熟悉 C/C++、编译原理、LLVM/MLIR 或 AI 编译器，想真正进入 FPGA 领域的工程师。

这堂课不把你训练成只会调用 HLS 工具的软件工程师。路线是先把 RTL、时序、握手、AXI、验证这些硬件地基打穿，再把你的 IR、pass、调度、依赖分析和内存层次能力接到 HLS、加速器、MLIR/CIRCT/Calyx 与自定义指令闭环上。全程以 Verilator / Icarus / Yosys 为最小可复现环境，板级实验作为可选加餐。

## 为什么学这个？

- **编译器背景在 FPGA 里不是旁观者**：HLS 调度、循环变换、存储划分、资源绑定、设计空间探索、硬件 IR 和形式验证，本质上都在处理依赖分析、调度和约束优化。你需要的是把软件语义换成硬件语义，而不是从零学“另一门编程语言”。
- **纯 HLS 不够，纯 RTL 也不够**：只会 HLS 的人在时序、握手、CDC、接口和验证上会被硬件工程师问穿；只会写模块的人又难以把算法、编译器和加速器架构连成闭环。本课把两边接起来。
- **岗位选择更宽**：学完可以面向 FPGA/RTL 开发、FPGA 原型验证、HLS/异构加速、AI 加速器编译器、EDA/硬件编译器，以及自定义指令与软硬件协同设计。
- **可验证的作品集比证书有用**：每个 Part 都以可运行、可自检、可量化的项目收尾，最终交付一个从 IR/DSL 到硬件、再到验证与指标报告的端到端作品。

## 先修知识

- **C/C++ 与命令行**（程度：能读写代码、看 Makefile、在 Linux 下工作）。
- **编译原理基础**（程度：知道 IR、pass、依赖分析、调度、寄存器分配的大意；学过 LLVM/MLIR 更好，但不是本课前提）。
- **数字电路**（程度：**不要求**。Ch 1–2 会从组合逻辑、时序逻辑和 SystemVerilog 可综合子集讲起）。
- **FPGA 开发板**（程度：**不要求**。前期全部在电脑上仿真与综合；上板放在 Ch 6 与 Practice B 的可选延伸）。

## 课程地图

### Part 0 — 硬件心智模型与工具链（Ch 0–1）

- [Ch 0 环境搭建：Verilator、Icarus 与 Yosys 的最小闭环](./00-environment-setup.md)
- [Ch 1 FPGA 架构与工具流：LUT、FF、BRAM、DSP 到 bitstream](./01-fpga-architecture-and-toolchain.md)

### Part 1 — RTL 地基：逻辑、握手与流水线（Ch 2–3）

- [Ch 2 组合逻辑与时序逻辑：SystemVerilog 可综合子集](./02-combinational-and-sequential-logic.md)
- [Ch 3 FSM、valid/ready、FIFO 与流水线](./03-fsm-handshake-fifo-pipeline.md)
- [Practice A：UART + FIFO + 自检 testbench](./practice-a-uart-fifo-self-checking-testbench.md)

### Part 2 — 系统集成：接口、时序与数据搬运（Ch 4–6）

- [Ch 4 AXI4-Lite 与 AXI4-Stream：控制面与数据面](./04-axi4-lite-and-axi4-stream.md)
- [Ch 5 时序收敛：关键路径、约束与综合实现报告](./05-timing-closure-and-reports.md)
- [Ch 6 CDC、异步 FIFO、DMA 与存储层次](./06-cdc-dma-memory-hierarchy.md)
- [Practice B：AXI4-Stream GEMM 加速器](./practice-b-axi-stream-gemm-accelerator.md)

### Part 3 — HLS 与加速器架构（Ch 7–9）

- [Ch 7 从算法到硬件：roofline、tiling 与 GEMM 加速器](./07-algorithm-to-hardware-roofline-gemm.md)
- [Ch 8 HLS 编译流程：调度、II、pipeline、unroll、array partition](./08-hls-compilation-and-scheduling.md)
- [Ch 9 HLS dataflow、接口综合与设计空间探索](./09-hls-dataflow-interfaces-dse.md)
- [Practice C：HLS vs RTL GEMM 对比](./practice-c-hls-vs-rtl-gemm.md)

### Part 4 — 硬件编译器、验证与自定义指令（Ch 10–11）

- [Ch 10 MLIR/CIRCT/Calyx：硬件 IR 与 lowering](./10-mlir-circt-calyx-hardware-ir.md)
- [Ch 11 验证、形式方法与自定义指令闭环](./11-verification-formal-custom-instruction.md)
- [Practice D：自定义指令 + LLVM 后端 + RTL 闭环](./practice-d-custom-instruction-llvm-rtl.md)

### 整合项目

- [Final Project：端到端 Toy DSL/MLIR → GEMM 加速器 → 验证与指标](./final-project-end-to-end-accelerator-compiler.md)

## 12 周节奏

| 周次 | 主线内容 | 本周产出 |
|---|---|---|
| W1 | Ch 0–1 | 工具链跑通；画出 FPGA 工具流与资源地图 |
| W2 | Ch 2–3 | 组合/时序逻辑、FSM、FIFO、流水线小练习 |
| W3 | Practice A | UART + FIFO + 自检 testbench |
| W4 | Ch 4 | AXI4-Lite 控制寄存器与 AXI4-Stream 数据通路 |
| W5 | Ch 5–6 | 时序报告、CDC、异步 FIFO 与 DMA/存储层次 |
| W6 | Practice B | 带 AXI 接口的 GEMM 加速器 |
| W7 | Ch 7 | 从算法推导 tiling、带宽与资源预算 |
| W8 | Ch 8–9 | HLS 调度、dataflow 与 DSE |
| W9 | Practice C | HLS vs RTL GEMM 实测对比 |
| W10 | Ch 10 | 用 CIRCT/Calyx 看硬件 IR 与 lowering |
| W11 | Ch 11 | 形式验证与自定义指令软硬件闭环 |
| W12 | Practice D + Final 启动 | 端到端 accelerator compiler 原型与验收报告 |

Final Project 通常还需要 1–2 周整合；12 周是核心学习节奏，不是硬性截止日期。

## 学习方式建议

1. **每章先跑再改**：本课所有命令和输出都以实际运行结果为准；遇到版本差异先记录 `--version`，再判断是不是工具行为变化。
2. **用 golden model 对拍**：硬件没有 stack trace。每个设计都准备 Python/C++ 参考模型，输出不一致就停下来定位。
3. **故意把设计弄坏**：去掉 backpressure、忽略进位、删除 CDC 同步器、把组合逻辑放进时钟路径，观察错误如何出现。
4. **用指标说话**：每个项目至少记录 Fmax、latency、throughput、LUT/FF/BRAM/DSP；不能只写“跑通了”。
5. **面向岗位做取舍**：想走 RTL/原型验证，就把时序、验证和接口做深；想走加速器编译/HLS，就把 IR、调度、存储层次和 DSE 做深。

## 本教材涵盖与不涵盖

**涵盖**：FPGA 资源与工具流、SystemVerilog 可综合子集、组合/时序逻辑、FSM、valid/ready、FIFO、流水线、AXI4-Lite/Stream、时序收敛、CDC、DMA、BRAM、GEMM 加速器、HLS 调度、roofline、DSE、MLIR/CIRCT/Calyx、形式验证、自定义指令与 LLVM 后端闭环。

**不涵盖**：PCB 与信号完整性、模拟电路、高速 SerDes 物理层、完整 UVM 方法学、完整商业 EDA 源码、某一块具体开发板的引脚手册。这些内容会在需要时给出扩展阅读方向，而不是塞进入门主线。

## 完成状态与验证边界

- **完成状态**：18 篇全部完成（2026-12-20），共 7,418 行；根 `README.md`、`MEMORY.md`、本页和课程地图索引同步。
- **本机实测**：Verilator 5.032、Icarus Verilog 12.0、Yosys 0.52、Python 3.14.4、g++ 15.2.0、`mlir-opt`（LLVM 24.0.0git）下的仿真、综合统计、roofline、DSE、MLIR lowering、Yosys 等价/SAT、RTL GEMM 和自定义 MAC 实验。
- **Guided / 未实测**：Vitis HLS、Vivado 布局布线与 Fmax、CIRCT、Calyx、LLVM RISC-V target（本机 `llc` 仅注册 amdgpu/nvptx/x86）、开发板上板。相关章节均明确标注“未实测，理论预期（guided）”，不伪造综合或性能数字。

## 精选资料库

- **《Digital Design and Computer Architecture》（RISC-V Edition）** — Harris & Harris
  - 数字逻辑、时序和处理器基础的主参考书；对应 Ch 2–3 以及后续 CPU 视角。
- **《FPGA Prototyping by SystemVerilog Examples》** — Pong P. Chu
  - 工程化 RTL 写法与大量可综合模块；适合在 Ch 3–6 反复查阅。
- **[Verilator 官方文档](https://verilator.org/guide/latest/)**
  - 仿真器行为、C++ testbench、lint 与波形选项的权威来源。
- **[Yosys 官方文档](https://yosyshq.readthedocs.io/)**
  - 开源综合流程、`stat` 报告、技术映射与脚本；本课综合实验的基础。
- **[CIRCT 文档](https://circt.llvm.org/docs/)**
  - MLIR 生态里的硬件编译器基础设施；对应 Ch 10 及后续硬件 IR。
- **[Calyx 文档](https://calyxir.org/)**
  - 面向硬件加速器的编译器基础设施；适合做 IR → RTL 的对照实验。
- **[Vitis HLS 文档](https://docs.amd.com/r/en-US/ug1399-vitis-hls)**
  - HLS 调度、接口综合和 pragma 的工业参考；对应 Ch 8–9。
- **[TVM/VTA](https://tvm.apache.org/) 与 [Gemmini](https://github.com/ucb-bar/gemmini)**
  - 加速器编译器与脉动阵列的公开实现；对应 Ch 7–9 和 Final Project。
