---
name: fpga_compiler_bridge-course-scope
description: 面向编译器工程师的 FPGA 切入课：RTL/时序/验证地基 + AXI/DMA/加速器 + HLS/MLIR/CIRCT/Calyx，12 章 + 4 练习 + 1 final
metadata:
  type: project
---

`architecture/fpga_compiler_bridge/` 是一套面向编译器工程师的 FPGA 入门到加速器编译桥接课：以 RTL、时序和验证为地基，把 IR、pass、调度、依赖分析和内存层次能力接到 HLS、加速器、MLIR/CIRCT/Calyx 与自定义指令闭环上。

**Why:** 用户是编译器工程师，目标是切入 FPGA 领域，而不是泛泛学一门硬件描述语言。最合适的切入方式是“以 RTL/时序为地基，以 HLS、加速器编译、硬件编译器和 EDA 为差异化主线”。用户已确认按建议继续，并将课程落在本仓库。默认 12 周核心节奏，不要求实体开发板；先以 Linux + Verilator/Icarus/Yosys 完成可复现实验，板级内容作为可选延伸。

**How to apply:**
- 文件结构：README + Ch 00–11（12 章）+ Practice A–D（4 练习）+ Final Project，共 18 篇。
- Part 0（Ch 0–1）：环境与工具流、FPGA 资源模型；先跑通仿真与综合，不急着上板。
- Part 1（Ch 2–3 + Practice A）：组合/时序逻辑、SystemVerilog 可综合子集、FSM、valid/ready、FIFO、流水线；Practice A 做 UART + FIFO + 自检 testbench。
- Part 2（Ch 4–6 + Practice B）：AXI4-Lite/Stream、时序收敛、CDC、DMA 与存储层次；Practice B 做 AXI4-Stream GEMM 加速器。
- Part 3（Ch 7–9 + Practice C）：算法到硬件、roofline/tiling、HLS 调度、dataflow 与 DSE；Practice C 对比 HLS 与 RTL GEMM。
- Part 4（Ch 10–11 + Practice D + Final）：MLIR/CIRCT/Calyx、形式验证、自定义指令与 LLVM 后端闭环；Final 做端到端 accelerator compiler 原型。
- 刻意涵盖：硬件心智模型、可综合 RTL、握手/反压、AXI、时序与资源报告、CDC、GEMM/脉动阵列、HLS 调度、DSE、硬件 IR、形式验证、自定义指令。
- 刻意不涵盖：PCB/信号完整性、模拟电路、完整 UVM 方法学、完整商业 EDA 源码、特定开发板引脚手册。
- 教学信条：每章代码与输出先在当前环境验证；不能实测的内容明确标“未实测/理论预期”；每个项目用 golden model 对拍，并用 Fmax、latency、throughput、LUT/FF/BRAM/DSP 等指标验收。
- 实验基线：当前环境为 Linux x86_64、Verilator 5.032、Icarus Verilog 12.0、Yosys 0.52、Python 3.14.4、g++ 15.2.0；`gtkwave`、`nextpnr-ice40`、`cocotb` 尚未安装，涉及这些工具的内容需标注并提供验证步骤。
- ✅ 全部完成 (2026-12-20)：18 篇（README + Ch 0–11 + Practice A–D + Final），7,418 行；根 README / MEMORY / 课程 README 索引同步。
- 实测边界：RTL 仿真/综合统计、Python/C++ 模型、MLIR lowering、Yosys equiv/SAT、自定义 MAC 均在当前环境实测；Vitis HLS/Vivado/CIRCT/Calyx/LLVM RISC-V 与上板标为 guided/未实测。
