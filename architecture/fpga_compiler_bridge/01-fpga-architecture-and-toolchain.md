# Ch 1 — FPGA 架构与工具流：LUT、FF、BRAM、DSP 到 bitstream

> **目标**：建立 FPGA 的资源地图和工具流心智模型。你会知道一段 RTL 在综合后为什么变成 LUT、FF、BRAM、DSP 和 I/O，`synth_xilinx` 与 `synth_ice40` 的统计为什么不同，以及从 RTL 到 bitstream 之间哪些步骤在改变“结构”，哪些步骤在改变“时序”。

> **环境**：Ubuntu 24.04（Linux x86_64）；Yosys 0.52、Verilator 5.032。本章不要求安装 Vivado/Quartus；所有统计来自 Yosys 的开源综合流程。

## 为什么需要这个？

第 0 章我们验证了一个 8-bit 加法器的行为，并看到 Yosys 把它变成 52 个通用 cell。但 FPGA 不是“一堆通用逻辑门”。它内部有固定的硬件资源：

- 查找表（LUT）：实现组合逻辑；
- 触发器（FF）：保存状态；
- 块存储器（BRAM）：存较大数据；
- DSP 切片：做乘法、乘加和累加；
- 输入输出块（IOB）：连接芯片引脚；
- 时钟资源与布线：把上面的东西连起来，并按时间节拍工作。

编译器工程师最容易被“综合”这个词误导：以为综合只是把 RTL 翻译成等价的门级代码。实际上，综合和后续实现流程同时在做三件事：

1. **翻译**：把 `always_ff`、`always_comb`、算术运算变成硬件原语；
2. **优化**：删掉常量、合并逻辑、共享资源、推断 BRAM/DSP；
3. **映射**：把逻辑塞进目标器件的 LUT、FF、BRAM、DSP 和布线资源里。

如果不理解这层，你会在 HLS 报告里看到“LUT 超了”“DSP 不够”“时序不收敛”时完全不知道从哪里改。

## 先建立直觉：FPGA 是一张可配置的“硬件城市”

把 FPGA 想成一块规划好的城市，而不是一块空白画布：

```
┌─────────────────────────────────────────────────────────────┐
│                        I/O 环（引脚、电平、接口）             │
│  ┌─────────┐   ┌─────────┐   ┌──────────────┐   ┌────────┐  │
│  │  LUT    │──►│   FF    │──►│  布线/开关矩阵 │──►│ BRAM   │  │
│  │ 组合逻辑 │   │ 状态寄存 │   │  (routing)    │   │ 存储块 │  │
│  └─────────┘   └─────────┘   └──────────────┘   └────────┘  │
│       │             │                │               │       │
│       ▼             ▼                ▼               ▼       │
│  ┌─────────┐   ┌─────────┐   ┌──────────────┐   ┌────────┐  │
│  │  DSP    │   │ 时钟管理 │   │  配置存储器   │   │ 硬核IP │  │
│  │ 乘加阵列 │   │ PLL/MMCM │   │  (bitstream) │   │ PCIe等 │  │
│  └─────────┘   └─────────┘   └──────────────┘   └────────┘  │
└─────────────────────────────────────────────────────────────┘
```

几个关键点：

- **LUT 不是“门”**：一个 LUT 可以实现任意小规模组合函数，综合器会把你的布尔逻辑映射成若干 LUT。
- **FF 不是“变量”**：它只在时钟边沿更新，保存的是硬件状态。
- **BRAM 不是普通数组**：它是有限的专用存储块，端口数量、读写模式和延迟都有约束。
- **DSP 不是“乘法运算符”**：它是专用乘加硬件，能高效做乘法和累加，但数量有限。
- **布线也是资源**：逻辑太多或连线太长，即使 LUT 够用，也可能时序不收敛。

## 一个可综合的计数器

新建 `counter8.sv`：

```systemverilog
module counter8 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    output logic [7:0] count
);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            count <= 8'd0;
        end else if (en) begin
            count <= count + 8'd1;
        end
    end
endmodule
```

这段 RTL 描述的是：

- 8 个状态位（`count`）；
- 一个异步低有效复位（`rst_n`）；
- 一个使能（`en`）；
- 每个时钟上升沿，如果 `en` 为 1，就把 `count + 1` 写回去。

接下来用 Yosys 看它在不同目标上的“长相”。

## 通用综合：先看逻辑，不看器件

运行：

```bash
yosys -p "read_verilog -sv counter8.sv; synth -top counter8; stat"
```

本机 Yosys 0.52 实测关键输出：

```text
=== counter8 ===

   Number of wires:                 14
   Number of wire bits:             35
   Number of public wires:           4
   Number of public wire bits:      11
   Number of ports:                  4
   Number of port bits:             11
   Number of memories:               0
   Number of memory bits:            0
   Number of processes:              0
   Number of cells:                 24
     $_ANDNOT_                       3
     $_DFFE_PN0P_                    8
     $_NAND_                         3
     $_NOT_                          1
     $_OR_                           2
     $_XNOR_                         3
     $_XOR_                          4
```

怎么读：

- `$_DFFE_PN0P_` 有 8 个：对应 8 位状态寄存器，带使能、复位和时钟极性。
- `$_XOR_`、`$_ANDNOT_`、`$_NAND_` 等：实现 `count + 1` 的进位和逻辑。
- `Number of cells: 24`：通用综合后的 cell 数，不是某个 FPGA 的 LUT 数。
- `Number of memories: 0`：没有推断出 BRAM；8 位寄存器直接用 FF 更合适。

**关键认识**：`synth` 是通用流程，它不知道你最终用 Xilinx 还是 Lattice。它先产生一个通用门级网表，后面的 `synth_xilinx`、`synth_ice40` 才把网表映射到具体器件。

## 映射到 Xilinx 7-Series

运行：

```bash
yosys -p "read_verilog -sv counter8.sv; synth_xilinx -family xc7 -top counter8; stat"
```

本机实测关键输出：

```text
=== counter8 ===

   Number of wires:                 20
   Number of wire bits:             48
   Number of public wires:           4
   Number of public wire bits:      11
   Number of ports:                  4
   Number of port bits:             11
   Number of memories:               0
   Number of memory bits:            0
   Number of processes:              0
   Number of cells:                 31
     BUFG                            1
     CARRY4                          2
     FDCE                            8
     IBUF                            3
     INV                             9
     OBUF                            8
```

逐项解释：

- `FDCE` 8 个：Xilinx 的带时钟使能、异步清零的 D 触发器。
- `CARRY4` 2 个：Xilinx 的 4-bit 进位链原语，用来实现 8-bit 加法中的进位传播。
- `BUFG` 1 个：全局时钟缓冲器，Yosys 为时钟端口插入了时钟资源。
- `IBUF` 3 个、`OBUF` 8 个：输入/输出缓冲器；`clk`、`rst_n`、`en` 三个输入，`count[7:0]` 八个输出。
- `INV` 9 个：反相器/逻辑映射的中间单元。

这里出现了“通用 cell 里看不到的东西”：进位链、时钟缓冲、I/O 缓冲。它们属于**器件相关资源**，不是 RTL 里显式写出来的。你写的是 `count + 1`，综合器知道 Xilinx 有 `CARRY4`，于是把它映射成进位链。

注意：Yosys 的 `synth_xilinx` 不是 Vivado 的最终实现报告。它给的是映射后的结构统计；真正的 Fmax、布线延迟、拥塞和功耗要经过布局布线和时序分析。**不要把 Yosys 的 LUT/CARRY 统计当成最终签核数字。**

## 映射到 iCE40

运行：

```bash
yosys -p "read_verilog -sv counter8.sv; synth_ice40 -top counter8 -device hx; stat"
```

本机 Yosys 0.52 实测关键输出：

```text
=== counter8 ===

   Number of wires:                 12
   Number of wire bits:             26
   Number of public wires:          12
   Number of public wire bits:      26
   Number of ports:                  4
   Number of port bits:             11
   Number of memories:               0
   Number of memory bits:            0
   Number of processes:              0
   Number of cells:                 23
     SB_CARRY                        6
     SB_DFFER                        8
     SB_LUT4                         9
```

和 Xilinx 版本对照：

| 资源 | Xilinx 7-Series | iCE40 | 说明 |
|---|---|---|---|
| 触发器 | `FDCE` 8 | `SB_DFFER` 8 | 都是 8 位状态 |
| 组合逻辑 | LUT/CARRY/INV 等 | `SB_LUT4` 9 | 不同器件的原语不同 |
| 进位 | `CARRY4` 2 | `SB_CARRY` 6 | 进位链结构不同 |
| 时钟/I/O | `BUFG`、`IBUF`、`OBUF` | 未显式列出 | 由工具和封装决定 |

**同一个 RTL，映射结果可以差很多。** 这也是为什么“我的设计在 A 板子上能跑 100 MHz，换 B 板子就不行”很常见：不只是工艺不同，LUT 结构、进位链、布线延迟、时钟资源和 I/O 约束都不同。

注意 Yosys 0.52 的 `synth_ice40 -device` 接受 `hx`、`lp`、`u`，不是旧示例里的 `hx1k`。如果你写 `-device hx1k`，会得到：

```text
ERROR: Invalid or no device specified: 'hx1k'
```

这类错误很典型：**工具版本和参数名会变**。看到陌生参数时先看 `yosys -p "help synth_ice40"`。

## 从 RTL 到 bitstream 的完整工具流

把前面的步骤放进完整流程：

```
RTL (.sv/.v)
   │
   ├── 仿真：Verilator / Icarus / 厂商仿真器
   │        └── 行为对不对？边界、X/Z、协议
   │
   └── 综合（Synthesis）
            │  把 RTL 变成门级网表
            ▼
        技术映射（Technology Mapping）
            │  LUT / FF / BRAM / DSP / I/O
            ▼
        布局（Place）
            │  把单元放到芯片的具体位置
            ▼
        布线（Route）
            │  用可编程互连连接单元
            ▼
        时序分析（STA）
            │  setup/hold、Fmax、关键路径
            ▼
        bitstream
            │
            ▼
        下载到 FPGA
```

每一步回答的问题不同：

- **仿真**：在给定输入和时钟下，行为是否符合预期？
- **综合**：这段 RTL 会变成哪些逻辑和存储资源？
- **技术映射**：这些逻辑如何映射到目标器件的 LUT/FF/DSP/BRAM？
- **布局布线**：这些单元放在哪里、怎么连？连线延迟是多少？
- **时序分析**：信号能否在时钟周期内稳定到达？有没有 setup/hold 违例？
- **bitstream**：把配置写入 FPGA，让硬件真正变成这个电路。

## 底层机制：BRAM 和 DSP 是怎么被推断的？

Yosys 对存储器和乘法有专门的推断流程。以一个简单同步 RAM 为例：

```systemverilog
module simple_ram #(
    parameter int DEPTH = 256,
    parameter int WIDTH = 8
) (
    input  logic             clk,
    input  logic             we,
    input  logic [$clog2(DEPTH)-1:0] addr,
    input  logic [WIDTH-1:0] din,
    output logic [WIDTH-1:0] dout
);
    logic [WIDTH-1:0] mem [0:DEPTH-1];

    always_ff @(posedge clk) begin
        if (we) begin
            mem[addr] <= din;
        end
        dout <= mem[addr];
    end
endmodule
```

这段代码有同步写、同步读，适合被推断成块 RAM。`mem` 是数组，但综合器会根据深度、宽度、读写端口数量决定用 FF 还是 BRAM。不同工具的推断规则不同：

- 深度很小（比如 4 项）：可能直接用 FF，因为更省资源；
- 深度较大、同步读写：更容易推断成 BRAM；
- 异步读或复杂多端口：可能无法推断成单块 BRAM，退化成 LUT/FF 或需要复制存储体。

DSP 同理。一个乘法：

```systemverilog
assign p = a * b;
```

在 Xilinx 上可能映射到 DSP48 切片，也可能被拆成 LUT 逻辑，取决于位宽、是否有寄存器、是否被工具识别成乘加模式。**推断不是“写了就一定有”**；它取决于代码模式、目标器件和工具选项。HLS 里的 `pipeline`、`array_partition`、`dsp` 指令，本质上也是在引导这条推断/映射链。

## 对比与取舍：通用综合 vs 厂商映射

| 方案 | 优点 | 缺点 | 适用情境 |
|---|---|---|---|
| `synth` 通用综合 | 快、可移植、适合看逻辑结构 | 不知道具体器件资源 | 早期逻辑验证、教学 |
| `synth_xilinx` | 能看 Xilinx 原语与资源估计 | 不是 Vivado 最终实现 | 7-Series 资源预估 |
| `synth_ice40` | 开源、能看 LUT4/DFF/进位 | 器件小、生态有限 | 开源 FPGA、轻量实验 |
| Vivado/Quartus | 完整布局布线、时序、功耗 | 闭源、体积大、版本绑定 | 真实项目签核 |

## 踩雷集锦

1. **把 Yosys 的 `Number of cells` 当成 LUT 数**：通用 cell 不是 LUT；必须看目标器件映射和最终实现报告。
2. **忽略 I/O 和时钟资源**：RTL 里只写 `clk`、`en`，映射后会出现 `BUFG`、`IBUF`、`OBUF`；I/O 约束和时钟约束会直接影响上板。
3. **以为 `synth_xilinx` 等于 Vivado**：Yosys 能给你结构估计，但不能替代布局布线和时序签核。
4. **把数组都当 BRAM**：小数组可能被 FF 化；异步读、多端口、复位方式都可能阻止 BRAM 推断。
5. **以为 `a * b` 一定用 DSP**：位宽、寄存器、目标器件和综合选项都会影响映射。

## 进阶：再往深一层

如果你想把“资源地图”变成可操作的设计能力，下一步做三件事：

1. **把 `counter8` 改成 16-bit、32-bit**，比较 `synth_xilinx` 的 `CARRY4`、`FDCE` 数量变化；
2. **写一个 256×8 的同步 RAM**，看 `synth_xilinx` 是否推断出 `RAMB18`/`RAMB36`；再改成异步读，观察差异；
3. **写一个 8×8 乘法加累加**，看是否出现 `DSP48E1`；给乘法和累加之间加寄存器，再看一次。

这些实验不需要开发板，但能让你在面试里说清楚“为什么 HLS 报告里 LUT 多了、DSP 少了、Fmax 降了”。

## 动手练习

1. 运行本章三条 Yosys 命令，记录 `counter8` 在通用、Xilinx、iCE40 下的 cell 数和触发器数。
2. 把 `count` 改成 16-bit，重新综合，观察 `CARRY4` 与 `SB_CARRY` 如何变化。
3. 写一个 16×16 同步 RAM，比较深度 16 和深度 256 时的资源统计，解释为什么深度会影响 BRAM 推断。

## 本章重点整理

- FPGA 的资源不是抽象“逻辑门”，而是 LUT、FF、BRAM、DSP、I/O、时钟和布线。
- 通用综合、技术映射、布局布线、时序分析是不同阶段；Yosys 统计不是最终签核报告。
- 同一个 RTL 在不同器件上会映射成不同原语和资源数量。
- BRAM/DSP 是“推断 + 映射”的结果，不是写一行数组或乘法就必然出现。
- 编译器工程师的优势是理解 IR/pass/优化；这里要补的是每一层 pass 对硬件资源的实际影响。

## 自我检核

- [ ] 能不看笔记，画出 RTL → 综合 → 技术映射 → 布局布线 → bitstream 的流程。
- [ ] 能解释 LUT、FF、BRAM、DSP 各自解决什么问题，以及它们为什么不是可互换的。
- [ ] 能说明为什么 `synth_xilinx` 和 `synth_ice40` 对同一份 RTL 给出不同统计。
- [ ] 能说出至少三个“写了 RTL 但没按预期推断资源”的原因。
- [ ] 知道 Yosys 的 cell 统计和 Vivado 的时序/资源报告各自能回答什么问题。

## 延伸阅读

- **[Yosys 官方文档](https://yosyshq.readthedocs.io/)**
  - **读哪里**：`Yosys Manual` 的 `synth`、`synth_xilinx`、`synth_ice40` 和 `stat` 命令说明。
  - **能学到什么**：通用综合与器件映射的流程，以及各命令的选项。
  - **和本章的关联**：本章三条综合命令都来自这里；Ch 5 会继续用 `synth_xilinx` 看时序和资源。

- **[Xilinx 7 Series FPGA Data Sheet](https://docs.amd.com/v/u/en-US/ds180_7Series_Overview)**
  - **读哪里**：先看 `CLB`、`Block RAM`、`DSP48E1` 的资源概述，不必一开始读全部电气参数。
  - **能学到什么**：LUT、FF、BRAM、DSP 的真实组织方式和限制。
  - **和本章的关联**：本章的 `CARRY4`、`FDCE`、`RAMB`、`DSP48E1` 都来自这些器件手册。

- **[iCE40 UltraPlus 文档](https://www.latticesemi.com/)**
  - **读哪里**：逻辑单元（LC）、LUT4、DFF、进位链和 BRAM 的资源说明。
  - **能学到什么**：小容量开源 FPGA 的资源模型，对照 Xilinx 更容易看出“器件差异”。
  - **和本章的关联**：`SB_LUT4`、`SB_DFFER`、`SB_CARRY` 的统计就是这些资源。

- **《Digital Design and Computer Architecture》（RISC-V Edition）** — Harris & Harris
  - **读哪里**：第 1–2 章的组合/时序逻辑，第 4 章的硬件描述语言与处理器基础。
  - **能学到什么**：从逻辑门到寄存器、存储器和处理器的系统视角。
  - **和本章的关联**：本章把逻辑映射到 FPGA 资源，这本书帮你补上逻辑层和体系结构层。

- **[HDLBits](https://hdlbits.01xz.net/)**
  - **读哪里**：`Combinational Logic` 与 `Sequential Logic` 两个大节，先做 `mux`、`adder`、`counter`、`shift register`。
  - **能学到什么**：通过大量短题建立可综合 RTL 的手感。
  - **和本章的关联**：Ch 2 会展开组合/时序逻辑；配合刷题能快速暴露宽度、复位和 latch 问题。

下一章我们进入 SystemVerilog 的可综合子集：哪些写法会变成组合逻辑，哪些会变成寄存器，哪些会让综合器直接报错。

→ [Ch 2 组合逻辑与时序逻辑：SystemVerilog 可综合子集](./02-combinational-and-sequential-logic.md)
