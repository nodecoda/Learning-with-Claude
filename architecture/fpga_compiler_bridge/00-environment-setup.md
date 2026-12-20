# Ch 0 — 环境搭建：Verilator、Icarus 与 Yosys 的最小闭环

> **目标**：搭起一套不依赖商业 FPGA 工具的最小 RTL 开发环境。你会用 Verilator 跑 C++ testbench、用 Icarus 写最小 SystemVerilog testbench、用 Yosys 看综合后的门级统计，并且能说清楚“仿真”和“综合”为什么是两条不同的路径。

> **环境**：Ubuntu 24.04（Linux x86_64）；Verilator 5.032、Icarus Verilog 12.0、Yosys 0.52、g++ 15.2.0。其他版本的工具输出和统计数字可能不同，命令结构基本一致。

## 为什么需要这个？

软件工程里，写一个程序通常只有一条主路径：

```
source.cpp → 编译器 → 可执行文件 → 运行 → 看输出
```

FPGA/RTL 开发至少有三条路径，它们在“同一个 `.sv` 文件”上做完全不同的事：

```
adder.sv
   ├─ Verilator ──► 编译成 C++ 模型 ──► 执行 testbench ──► PASS / FAIL
   ├─ Icarus ─────► 事件驱动仿真 ────► 执行 testbench ──► 看波形 / 看打印
   └─ Yosys ──────► 综合成门级网表 ──► 看资源统计 ──► 后续布局布线
```

一个常见的误解是“仿真通过就说明电路没问题”。仿真器回答的是：

> 在我给出的输入序列和时钟节奏下，这个 RTL 的行为是否符合预期？

它不是综合器。综合器回答的是：

> 这段 RTL 会被实现成哪些逻辑门、触发器、存储器或 DSP？资源大概多少？是否存在不可综合的写法？

两件事都要做。只仿真，你不知道综合后还剩什么；只看综合，你不知道边界情况有没有算错。本章搭起这条最小闭环，后面每章都在这条闭环上继续加东西。

## 先建立直觉：仿真器和综合器的区别

把 RTL 想成一个“行为描述”。Verilator 和 Icarus 把它翻译成能执行的模型，观察它在时间上的行为；Yosys 把它翻译成硬件结构，观察它“长成什么样”。

| 工具 | 主要问题 | 输出 | 本课用途 |
|---|---|---|---|
| Verilator | 这个 RTL 在给定输入下算得对不对？跑得快不快？ | C++ 模型 / 仿真可执行文件 | 大量向量、随机测试、自检 testbench |
| Icarus Verilog | SystemVerilog 行为是否符合预期？有没有 X/Z？ | 仿真事件流、VCD/打印 | 轻量 testbench、四态仿真、调试 |
| Yosys | 综合后有多少逻辑、触发器、存储器和连线？ | 门级网表、统计报告 | 资源意识、综合检查、后续技术映射 |

Verilator 默认是两态仿真（0/1），追求速度；Icarus 是四态仿真（0/1/X/Z），更接近传统 Verilog 仿真器。两者不互相替代：大向量回归用 Verilator，检查未初始化、X 传播和时序细节时用 Icarus。

## 安装工具链

在 Debian/Ubuntu 上，用发行版包安装这一章需要的工具：

```bash
sudo apt-get update
sudo apt-get install -y \
  verilator \
  iverilog \
  yosys \
  build-essential \
  make
```

`build-essential` 提供 `g++` 和 `make`，Verilator 的 C++ testbench 需要它们。`gtkwave` 是看波形的可选工具，本章不需要；后面需要抓波形时再安装。Python 只用于写 golden model 和后续的 cocotb testbench，本章不要求安装 `cocotb`。

安装后核对版本：

```bash
verilator --version
iverilog -V | head -2
yosys -V
g++ --version | head -1
```

本机实测输出：

```text
Verilator 5.032 2025-01-01 rev (Debian 5.032-1)
Icarus Verilog version 12.0 (stable) ()
Yosys 0.52 (git sha1 fee39a3284c90249e1d9684cf6944ffbbcbb8f90)
g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0
```

**不要跳过版本核对。** 同样一份 RTL，在不同版本的 Verilator 里可能有不同的 lint 行为，Yosys 的 `stat` 数字也会随优化策略变化。教材里写“52 个 cell”时，读者应当能确认这是哪一个版本跑出来的。

## 第一个设计：8-bit 加法器

新建一个工作目录，写入 `adder.sv`。我们故意把它写得比“能算”多一点点：显式声明位宽扩展，让综合器和 linter 都清楚每一段数据有多少 bit。

```systemverilog
module adder #(
    parameter int WIDTH = 8
) (
    input  logic [WIDTH-1:0] a,
    input  logic [WIDTH-1:0] b,
    input  logic              cin,
    output logic [WIDTH-1:0] sum,
    output logic              cout
);
    logic [WIDTH:0] lhs;
    logic [WIDTH:0] rhs;
    logic [WIDTH:0] cin_ext;
    logic [WIDTH:0] result;

    always_comb begin
        lhs = {1'b0, a};
        rhs = {1'b0, b};
        cin_ext = {{WIDTH{1'b0}}, cin};
        result = lhs + rhs + cin_ext;
        {cout, sum} = result;
    end
endmodule
```

逐行看几个关键点：

- `parameter int WIDTH = 8`：模块的位宽参数。后续可以实例化成 4-bit、16-bit 或 32-bit，不需要复制代码。
- `logic [WIDTH-1:0]`：`WIDTH` 个 bit 的无符号向量，从 `WIDTH-1` 到 `0`。
- `{1'b0, a}`：把 `a` 扩展成 `WIDTH+1` bit。加法可能产生进位，所以结果必须多一位。
- `{{WIDTH{1'b0}}, cin}`：把 1-bit 的 `cin` 扩展成 `WIDTH+1` bit。外层 `{}` 是拼接，内层 `{WIDTH{1'b0}}` 是复制 `WIDTH` 个 0。
- `always_comb`：告诉工具“这是一块组合逻辑，输入一变就重新计算”。组合逻辑里每条路径都要给输出赋值，否则可能综合出 latch。
- `{cout, sum} = result`：把 `WIDTH+1` bit 的结果拆成最高位的进位和低 `WIDTH` 位的和。

### 为什么要显式扩位？

先把 `always_comb` 写成天真的版本：

```systemverilog
always_comb begin
    {cout, sum} = a + b + cin;
end
```

Verilator 5.032 在 `-Wall` 下会给出宽度警告（本机实测）：

```text
%Warning-WIDTHEXPAND: adder.sv:11:29: Operator ADD expects 9 bits on the RHS, but RHS's VARREF 'cin' generates 1 bits.
```

这不是“工具太啰嗦”，而是硬件宽度必须确定的直接体现。`a` 和 `b` 是 8 bit，`cin` 是 1 bit，`a + b + cin` 的中间位宽由 SystemVerilog 的位宽规则决定；如果你靠隐式扩展，换一个工具或换一段表达式，结果可能不同。显式写出扩展后的 `lhs`、`rhs`、`cin_ext`，读者和工具都能看出加法发生在 9 bit 上。

本课的 Makefile 使用 `-Wall -Wno-fatal`：警告会打印出来，但不会直接中断构建，方便后面故意制造失败来观察行为。实际项目里把警告当错误更稳妥；去掉 `-Wno-fatal` 就能让 Verilator 在遇到这类警告时直接退出。

## 用 Verilator 跑 C++ testbench

Verilator 把 `adder.sv` 生成 C++ 类和仿真代码，然后我们把 C++ testbench 链接进去。写 `tb_adder.cpp`：

```cpp
#include "Vadder.h"
#include "verilated.h"

#include <cstdint>
#include <iostream>

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vadder* dut = new Vadder;
    int checked = 0;

    for (uint32_t a = 0; a < 256; ++a) {
        for (uint32_t b = 0; b < 256; ++b) {
            for (uint32_t cin = 0; cin < 2; ++cin) {
                dut->a = a;
                dut->b = b;
                dut->cin = cin;
                dut->eval();

                uint32_t expected = a + b + cin;
                uint32_t got = (static_cast<uint32_t>(dut->cout) << 8) | dut->sum;

                if (got != expected) {
                    std::cerr << "FAIL: a=" << a << " b=" << b
                              << " cin=" << cin << " expected=" << expected
                              << " got=" << got << "\n";
                    delete dut;
                    return 1;
                }
                ++checked;
            }
        }
    }

    std::cout << "PASS: " << checked << " vectors\n";
    delete dut;
    return 0;
}
```

这段 testbench 的结构值得记住：

1. `Verilated::commandArgs` 把命令行参数交给 Verilator runtime。
2. `Vadder` 是 Verilator 根据 `module adder` 生成的 C++ 类。
3. 给 `dut->a`、`dut->b`、`dut->cin` 赋值后调用 `dut->eval()`，让组合逻辑重新求值。
4. `expected` 是纯软件算出的 golden model；`got` 是从 RTL 输出拼出来的结果。
5. 只要有一个向量不一致，立刻打印输入、期望值和实际值，并返回非零退出码。

这里的向量数量是 `256 × 256 × 2 = 131072`。为什么穷举？8-bit 加法的输入空间足够小，穷举成本低，而且能覆盖进位、边界和最大值。到了更大的设计，穷举不现实，再换成随机测试、约束随机和形式验证。

写一个 `Makefile` 把构建命令固定下来：

```makefile
VERILATOR ?= verilator
VFLAGS ?= --cc --exe --build -Wall -Wno-fatal --top-module adder
OBJ_DIR := obj_dir
EXE := $(OBJ_DIR)/Vadder

all: run

$(EXE): adder.sv tb_adder.cpp
	$(VERILATOR) $(VFLAGS) -Mdir $(OBJ_DIR) -o Vadder adder.sv tb_adder.cpp

run: $(EXE)
	./$(EXE)

synth:
	yosys -p "read_verilog -sv adder.sv; synth -top adder; stat"

clean:
	rm -rf $(OBJ_DIR)
```

执行：

```bash
make run
```

本机实测输出（省略了 Verilator 生成 C++ 和 g++ 编译的中间日志）：

```text
./obj_dir/Vadder
PASS: 131072 vectors
```

Verilator 的构建日志里还会打印 `Verilation Report`，说明源文件大小、生成的 C++ 文件和构建耗时。这些数字随机器和版本变化，不作为正确性依据；`PASS: 131072 vectors` 才是行为验证的结果。

## 故意弄坏：忽略 `cin`

现在把 `adder.sv` 的加法改成不看 `cin`：

```systemverilog
always_comb begin
    result = lhs + rhs;
    {cout, sum} = result;
end
```

重新运行 `make run`，本机实测输出变为（省略编译日志，保留 Verilator 警告和程序输出）：

```text
%Warning-UNUSEDSIGNAL: adder.sv:12:21: Signal is not used: 'cin_ext'
FAIL: a=0 b=0 cin=1 expected=1 got=0
make: *** [Makefile:12: run] Error 1
```

这里的重点是两件事：Verilator 先提醒你 `cin_ext` 没有被使用；随后 testbench 在第一个 `cin=1` 的向量上抓到了错误。程序本身返回 1，`make` 因为命令失败而以非零状态结束。

这个错误很小，但它说明了两件事：

- testbench 不是“跑完就算”，它必须有 golden model，并且真的比较结果。
- 失败信息要包含输入和输出，否则你只知道“错了”，不知道哪个边界条件错了。

在后面做 FIFO、AXI-Stream 和加速器时，我们不会穷举所有输入，而是用随机向量加上定向边界向量：全 0、全 1、满、空、背压、单拍突发、跨时钟域等。原则不变：**先写参考模型，再让硬件和它逐拍对拍。**

## 用 Icarus 写一个最小 SystemVerilog testbench

Verilator 的 C++ testbench 适合大规模回归，但有时你只想用 SystemVerilog 写一个小 testbench，快速看打印和时序。Icarus 可以直接跑这种 testbench。

新建 `tb_adder.sv`：

```systemverilog
`timescale 1ns/1ps

module tb_adder;
    logic [7:0] a;
    logic [7:0] b;
    logic       cin;
    logic [7:0] sum;
    logic       cout;

    adder dut (
        .a(a),
        .b(b),
        .cin(cin),
        .sum(sum),
        .cout(cout)
    );

    initial begin
        a = 8'd255;
        b = 8'd1;
        cin = 1'b0;
        #1;
        $display("255 + 1 = %0d, cout=%0d", sum, cout);
        if (sum !== 8'd0 || cout !== 1'b1) begin
            $display("FAIL");
            $fatal(1);
        end
        $finish;
    end
endmodule
```

编译并运行：

```bash
iverilog -g2012 -o sim.vvp adder.sv tb_adder.sv
vvp sim.vvp
```

本机实测输出：

```text
255 + 1 = 0, cout=1
tb_adder.sv:28: $finish called at 1000 (1ps)
```

如何读这段输出：

- `255 + 1 = 0, cout=1`：8-bit 加法溢出，低 8 位回到 0，进位输出 1。
- `#1` 表示等待 1 ns；组合逻辑在输入变化后经过仿真增量更新，`$display` 看到的是更新后的值。
- `$finish` 所在的行号是 testbench 的行号，不是 RTL 的行号。

Icarus 的价值不只是“能跑 SystemVerilog”。它保留 X/Z 四态，适合检查复位前状态、未初始化信号和多驱动。Verilator 更快，但在两态模型里，某些 X 传播问题不会像 Icarus 那样直接暴露。两者都保留在工具链里。

## 用 Yosys 看综合后的门级统计

仿真证明行为，综合看结构。运行：

```bash
make synth
```

Yosys 会读取 `adder.sv`，执行通用综合，然后打印统计。本机实测的关键片段：

```text
=== adder ===

   Number of wires:                 52
   Number of wire bits:            105
   Number of public wires:           9
   Number of public wire bits:      62
   Number of ports:                  5
   Number of port bits:             26
   Number of memories:               0
   Number of memory bits:            0
   Number of processes:              0
   Number of cells:                 52
     $_ANDNOT_                      16
     $_AND_                          2
     $_NAND_                         7
     $_NOR_                          7
     $_ORNOT_                        1
     $_OR_                           3
     $_XNOR_                         8
     $_XOR_                          8
```

怎么读这份报告：

- `Number of ports: 5`：`a`、`b`、`cin`、`sum`、`cout` 五个端口。
- `Number of port bits: 26`：8 + 8 + 1 + 8 + 1 = 26 bit。
- `Number of cells: 52`：通用综合后剩下 52 个内部逻辑单元。
- `$_XOR_`、`$_AND_`、`$_NAND_` 等：Yosys 通用门级单元，不是某家 FPGA 的 LUT。
- `Number of memories: 0`：这个加法器没有 BRAM/存储器。
- `Number of processes: 0`：`always_comb` 已经被综合成逻辑，不再以过程块存在。

注意，`52` 不是“这个加法器占 52 个 LUT”。它只是 Yosys 通用综合后的 cell 数量。真正的 FPGA 资源数字要在后续章节里用 `synth_xilinx`、`synth_ice40` 等技术映射，再结合 Vivado/Quartus/nextpnr 的实现报告来看。这里建立的是第一层直觉：**RTL 不是“一行代码对应一个门”，综合器会重写、优化、映射。**

## 仿真与综合的边界

| 维度 | 仿真 | 综合 |
|---|---|---|
| 问题 | 给定输入下行为对不对 | 电路会变成什么结构 |
| 时间 | 有时钟周期、延迟、事件顺序 | 没有程序计数器；变成空间电路 |
| 输入 | testbench 驱动 | 常量约束、参数、综合脚本 |
| 输出 | PASS/FAIL、波形、打印 | 网表、资源统计、时序路径 |
| 常见错误 | 漏测边界、testbench 自己写错 | 不可综合语法、latch、隐式宽度、组合环 |
| 本课工具 | Verilator / Icarus | Yosys / 后续厂商工具 |

一个编译器工程师容易带进来的错觉是：“仿真器就是解释器，综合器就是优化器，二者只是同一份 IR 的不同后端。”这只对了一部分。仿真器保留时间语义，综合器必须在有限的硬件资源上实现同样的输入输出关系；它们对 `initial`、延迟、动态数组、递归、部分 SystemVerilog 语法的处理并不相同。你会在 Ch 2 看到，可综合子集是刻意收窄的。

## 踩雷集锦

1. **以为 `make run` 通过就万事大吉**：仿真通过只说明你测过的向量通过。没有 golden model、没有失败信息、没有边界向量，testbench 只是“让程序跑了一遍”。
2. **忽略位宽警告**：`WIDTHEXPAND`、`WIDTHTRUNC` 在软件里是风格问题，在硬件里可能是进位丢失或资源多一倍。先把宽度写清楚，再谈优化。
3. **把 Yosys 的 `52 cells` 当成 LUT 数量**：通用综合单元不是 FPGA 的 LUT/FF/BRAM/DSP。资源数字必须看具体器件和实现流程。
4. **以为 Verilator 和 Icarus 完全等价**：一个默认两态、重速度；一个四态、重事件语义。X/Z、未初始化、时序检查要用合适的工具验证。
5. **在组合逻辑里写不完整赋值**：`always_comb` 中如果某个分支没给输出赋值，综合器可能推断出 latch。Ch 2 会专门演示这个失败。

## 进阶：再往深一层

本章只搭了最小闭环。后面会逐步补上三个维度：

- **验证速度**：用 Verilator 的 `--binary`、`--timing` 或多线程选项做更大规模回归；需要 Python 生态时再接 cocotb。
- **波形调试**：在 testbench 里加 `$dumpfile` / `$dumpvars`，用 GTKWave 看每个 cycle 的信号变化；本机尚未安装 `gtkwave`，安装后即可验证。
- **实际器件映射**：用 Yosys 的 `synth_xilinx` 或 `synth_ice40` 做技术映射，再用 Vivado/nextpnr 看 LUT、FF、BRAM、DSP 和时序。本章不展开，因为在这些之前，你先要能写对 RTL。

一个值得自己做的对照实验：把 `WIDTH` 改成 4、8、16，分别跑仿真和综合，记录 `PASS` 的向量数量与 Yosys 的 `Number of cells`。你会发现 cell 数量不是简单线性增长——进位链和综合优化会改变结果。这个实验比背“加法器复杂度 O(n)”更能建立硬件直觉。

## 动手练习

1. 把 `WIDTH` 改成 4，修改 C++ testbench 的循环上界和 `got` 的拼接位数，跑通全部 `16 × 16 × 2 = 512` 个向量。
2. 在 `tb_adder.sv` 里再加一个测试：`a=8'hff, b=8'hff, cin=1`，写出你预期的 `sum` 和 `cout`，再运行验证。
3. 把 `adder.sv` 故意改成一个组合逻辑不完整赋值的版本，观察 Verilator/Yosys 的警告或 latch 行为。先记录你看到的输出，再恢复正确版本。

## 本章重点整理

- FPGA 开发至少有“仿真”和“综合”两条不同路径；本章用 Verilator/Icarus 做前者，用 Yosys 做后者。
- 位宽是硬件语义的一部分；显式扩位能避免隐式规则带来的歧义。
- 一个可靠的 testbench 需要 golden model、明确的失败信息和非零退出码。
- Yosys 的通用 `cells` 不是 FPGA 的 LUT 数量；真正的资源数字要在技术映射和实现报告里看。
- 本章的 `adder.sv`、`tb_adder.cpp`、`Makefile` 和 `tb_adder.sv` 是后续所有章节的最小工程模板。

## 自我检核

- [ ] 能不看笔记，解释 Verilator、Icarus、Yosys 各自回答什么问题。
- [ ] 能说明为什么 `{cout, sum} = a + b + cin` 会触发位宽警告，以及显式扩位如何解决。
- [ ] 能解释为什么 `PASS: 131072 vectors` 比“程序没报错”更有意义。
- [ ] 能说出至少两个“仿真通过但综合或上板仍可能出问题”的原因。
- [ ] 知道 Yosys 的 `52 cells` 为什么不能直接当成 52 个 LUT。

## 延伸阅读

- **[Verilator 官方文档](https://verilator.org/guide/latest/)**
  - **读哪里**：`Verilator User's Guide` 里的 “Verilation” 和 “C++ Testbench” 两节；本章的 `Vadder`、`eval()` 和 `commandArgs` 就来自这里。
  - **能学到什么**：Verilator 如何把 SystemVerilog 变成 C++ 模型，以及如何控制 lint、波形和构建选项。
  - **和本章的关联**：Ch 0 只用了最小参数，后续 Ch 3 的流水线测试和 Ch 4 的 AXI 测试都会在这里查选项。

- **[Icarus Verilog 文档](https://steveicarus.github.io/iverilog/)**
  - **读哪里**：`iverilog` 命令行选项和 `vvp` 运行说明；`-g2012` 对应 SystemVerilog 2012 支持。
  - **能学到什么**：四态仿真、事件调度和 `$display` / `$finish` 的行为。
  - **和本章的关联**：本章的 `tb_adder.sv` 是最小 SystemVerilog testbench；Ch 2–3 会用它检查 X/Z 和未初始化状态。

- **[Yosys 官方文档](https://yosyshq.readthedocs.io/)**
  - **读哪里**：`Yosys Manual` 的 `read_verilog`、`synth`、`stat` 命令；先看 `synth` 的通用流程，再看后端技术映射。
  - **能学到什么**：综合 pass 如何把 RTL 变成门级网表，`stat` 里的 cell 统计从哪里来。
  - **和本章的关联**：Ch 0 的 `make synth` 是最小综合命令；Ch 5 会读更完整的综合与实现报告。

- **《Digital Design and Computer Architecture》（RISC-V Edition）** — Harris & Harris
  - **读哪里**：第 1–2 章（数字逻辑、组合/时序逻辑）和第 4 章（硬件描述语言与处理器基础）。
  - **能学到什么**：组合逻辑、时序逻辑、FSM 和硬件描述语言的系统视角；本书用 RISC-V 讲微架构，和本课的编译器/CPU 背景衔接自然。
  - **和本章的关联**：本章只搭工具链；Ch 1–3 的概念会以这本书为重要参考。

- **[HDLBits](https://hdlbits.01xz.net/)**
  - **读哪里**：从 `Getting Started` 和 `Combinational Logic` 开始，先做 `wire`、`gates`、`mux`、`adder` 相关题。
  - **能学到什么**：用短小题目反复训练 SystemVerilog 语法和组合/时序直觉。
  - **和本章的关联**：读完 Ch 2 后配合刷题，比只看代码更容易暴露“宽度、符号、always_comb、latch”这些问题。

下一章我们把视角从“一个加法器”拉远，看看这些逻辑最终会被放进 FPGA 的哪些资源里，以及从 RTL 到 bitstream 的完整工具流。

→ [Ch 1 FPGA 架构与工具流：LUT、FF、BRAM、DSP 到 bitstream](./01-fpga-architecture-and-toolchain.md)
