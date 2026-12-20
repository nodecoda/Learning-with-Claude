# Ch 2 — 组合逻辑与时序逻辑：SystemVerilog 可综合子集

> **目标**：把“组合逻辑”和“时序逻辑”这两个硬件基本盘彻底分清；能写出可综合的 SystemVerilog，知道 `always_comb`、`always_ff`、阻塞/非阻塞、复位、位宽和 latch 的语义，并能用 Icarus/Yosys 抓出错误。

> **环境**：Ubuntu 24.04；Verilator 5.032、Icarus Verilog 12.0、Yosys 0.52。

## 为什么需要这个？

软件工程师第一次写 RTL，最常见的错误不是“语法不会”，而是把软件语义直接搬进硬件：

- 以为 `if` 是“条件执行”，忘了它在硬件里会变成选择器；
- 以为变量可以随便赋值，忘了未赋值路径会变成 latch；
- 以为 `=` 和 `<=` 只是风格差异，忘了它们决定组合逻辑的求值顺序；
- 以为 `initial` 可以像程序入口一样初始化硬件；
- 以为 `for` 循环会“跑很多次”，忘了它会被展开成空间电路。

FPGA 里没有“程序计数器”帮你按顺序执行。你写下的是一组并行的硬件关系：组合逻辑在输入变化后重新计算，时序逻辑在时钟边沿采样。SystemVerilog 的**可综合子集**就是用来描述这些关系的语言。

## 先建立直觉：纯函数 vs 带状态的机器

组合逻辑像纯函数：

```
输入 a, b ──► [ 组合逻辑 ] ──► 输出 y = f(a, b)
                  没有时钟、没有记忆
```

时序逻辑像带状态的机器：

```
              ┌──────────────┐
输入 d ──────►│  触发器 FF   │──► 输出 q
              └──────▲───────┘
                     │
                    clk
```

时序逻辑的输出不仅取决于当前输入，还取决于“上一个时钟边沿存下来的值”。所以：

- 组合逻辑用 `assign` 或 `always_comb`；
- 时序逻辑用 `always_ff @(posedge clk ...)`；
- 不要把两者混在一个块里，也不要在组合块里写时钟边沿。

## 组合逻辑：`assign` 与 `always_comb`

最简单的组合逻辑用 `assign`：

```systemverilog
module and_or (
    input  logic a,
    input  logic b,
    input  logic c,
    output logic y1,
    output logic y2
);
    assign y1 = a & b;
    assign y2 = a | c;
endmodule
```

多分支逻辑用 `always_comb`。先写一个正确的 2:1 mux：

```systemverilog
module mux_good (
    input  logic sel,
    input  logic a,
    input  logic b,
    output logic y
);
    always_comb begin
        if (sel) begin
            y = a;
        end else begin
            y = b;
        end
    end
endmodule
```

`always_comb` 的语义是：

1. 块内所有输入都在敏感列表里；
2. 只要任一输入变化，就重新执行；
3. 块内所有输出在每条控制路径上都必须被赋值；
4. 不能在里面写 `posedge clk` 之类的时序控制。

用 Yosys 综合这个 mux：

```bash
yosys -p "read_verilog -sv mux_good.sv; synth -top mux_good; stat"
```

本机实测关键输出：

```text
=== mux_good ===

   Number of wires:                  4
   Number of wire bits:              4
   Number of public wires:           4
   Number of public wire bits:       4
   Number of ports:                  4
   Number of port bits:              4
   Number of memories:               0
   Number of memory bits:            0
   Number of processes:              0
   Number of cells:                  1
     $_MUX_                          1
```

一个 2:1 mux 被综合成一个 `$_MUX_` cell。这很符合直觉：选择器就是硬件里的多路复用器。

## 故意写错：漏掉 else 会推断 latch

现在把 `else` 删掉：

```systemverilog
module mux_bad (
    input  logic sel,
    input  logic a,
    input  logic b,
    output logic y
);
    always_comb begin
        if (sel) begin
            y = a;
        end
    end
endmodule
```

Verilator 5.032 在 `-Wall` 下会给出（本机实测，省略部分上下文）：

```text
%Warning-UNUSEDSIGNAL: mux_bad.sv:4:18: Signal is not used: 'b'
%Warning-LATCH: mux_bad.sv:7:5: Latch inferred for signal 'y' (not all control paths of combinational always assign a value)
```

Yosys 0.52 更直接，综合阶段报错：

```text
ERROR: Latch inferred for signal `\mux_bad.\y' from always_comb process `\mux_bad.$proc$mux_bad.sv:0$1'.
```

为什么是 latch？因为当 `sel == 0` 时，块内没有给 `y` 赋值。硬件必须“记住上一次的值”，这就需要一个电平敏感的锁存器（latch）。在同步数字设计里，latch 通常不是你想要的东西：它会让时序分析复杂化，容易产生毛刺和难以约束的路径。

正确做法：

- 组合逻辑的每条路径都给输出赋值；
- 或者在块开头给默认值，再覆盖：

```systemverilog
always_comb begin
    y = b;        // 默认值，保证所有路径都有赋值
    if (sel) begin
        y = a;
    end
end
```

## 时序逻辑：`always_ff`、复位与使能

写一个 8-bit 计数器：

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

几个关键点：

- `always_ff @(posedge clk or negedge rst_n)`：时钟上升沿或复位下降沿触发。
- `rst_n` 低有效，所以 `if (!rst_n)` 是异步复位分支。
- `en` 是同步使能：只有复位释放且 `en=1` 时，时钟沿才更新 `count`。
- 使用非阻塞赋值 `<=`。时序逻辑里通常用非阻塞赋值，避免多个寄存器之间的求值顺序问题。

### 一个仿真陷阱：time 0 的异步复位

如果 testbench 把 `rst_n` 初始化为 0，Icarus 可能不会在 time 0 产生一个 `negedge` 事件，导致计数器初值还是 `x`。本机实测：

```text
reset: count=x
en=0: count=0
en=1: count=1
en=1: count=2
en=0: count=2
```

这不是 RTL 错了，而是 testbench 没有制造复位边沿。把 `rst_n` 初始化为 1，再在仿真开始后拉低，就能看到干净的复位：

```systemverilog
logic clk = 1'b0;
logic rst_n = 1'b1;
logic en = 1'b0;
logic [7:0] count;

always #5 clk = ~clk;

initial begin
    #1 rst_n = 1'b0;
    #1;
    $display("reset: count=%0d", count);
    #9 rst_n = 1'b1;
    @(posedge clk); #1;
    $display("en=0: count=%0d", count);
    en = 1'b1;
    @(posedge clk); #1;
    $display("en=1: count=%0d", count);
    @(posedge clk); #1;
    $display("en=1: count=%0d", count);
    en = 1'b0;
    @(posedge clk); #1;
    $display("en=0: count=%0d", count);
    $finish;
end
```

本机 Icarus 实测输出：

```text
reset: count=0
en=0: count=0
en=1: count=1
en=1: count=2
en=0: count=2
```

这个陷阱在真实项目中也会出现：仿真器、复位释放顺序、时钟边沿和复位边沿的相对关系，都会影响初值。写 testbench 时，明确制造复位边沿，并在第一个时钟沿之前检查复位状态。

## 阻塞赋值 vs 非阻塞赋值

| 写法 | 名称 | 常见场景 | 语义 |
|---|---|---|---|
| `=` | 阻塞赋值 | `always_comb`、组合逻辑、局部临时变量 | 立即更新，后面的语句看到新值 |
| `<=` | 非阻塞赋值 | `always_ff`、寄存器 | 当前时钟沿采样，语句之间不会互相“抢跑” |

一个常见错误是在时序块里用阻塞赋值写多个寄存器：

```systemverilog
// 不推荐：容易产生顺序依赖
always_ff @(posedge clk) begin
    a = b;
    c = a;  // 这里的 a 已经是新值，不是时钟沿前的 a
end
```

改成非阻塞：

```systemverilog
always_ff @(posedge clk) begin
    a <= b;
    c <= a; // 两个寄存器都在时钟沿采样旧值
end
```

记住：**组合逻辑用 `=`，时序逻辑用 `<=`**。这不是绝对教条，但在本课和绝大多数 RTL 代码里，它是最安全的默认规则。

## 可综合子集：哪些能写，哪些不能写

可综合子集不是“SystemVerilog 的全部”。下面这些写法在仿真里可能工作，但综合器不一定支持：

| 写法 | 仿真 | 综合 | 说明 |
|---|---|---|---|
| `assign`、`always_comb`、`always_ff` | 可以 | 可以 | 本课主线 |
| `parameter`、`localparam`、`generate` | 可以 | 可以 | 做参数化和展开 |
| `for` 循环，边界为常量 | 可以 | 可以 | 会被展开成空间电路 |
| `initial` 初始化 | 可以 | 通常不可以 | FPGA 上电配置不是程序入口；用复位 |
| `#10` 延迟 | 可以 | 不可以 | 综合器不生成“等待 10ns”的硬件 |
| 动态数组、队列、关联数组 | 可以 | 通常不可以 | 硬件大小必须静态确定 |
| 递归函数 | 可以 | 通常不可以 | 综合器需要静态展开 |
| `real`、浮点运算 | 可以 | 视工具/器件 | FPGA 上通常用定点或硬核，不直接综合浮点 |
| `fork/join` 多进程 | 可以 | 通常不可以 | 硬件并发用时钟和模块表达 |
| `$display`、`$finish` | 可以 | 不可以 | 只用于 testbench |

编译器工程师可以把这理解成：**综合器只接受一个静态、有限、可展开的硬件描述子集**。动态内存分配、递归、运行时调度这些“编译期无法确定”的东西，要么在编译/综合阶段展开，要么交给软件/CPU。

## 位宽、符号与参数化

硬件里每一位都是真实的线。位宽错误不会像 C 语言那样“自动提升”得那么无害，尤其是有符号数和截断。

### 显式扩位

第 0 章已经看过：

```systemverilog
logic [8:0] lhs;
logic [8:0] rhs;
logic [8:0] cin_ext;
logic [8:0] result;

always_comb begin
    lhs = {1'b0, a};
    rhs = {1'b0, b};
    cin_ext = {{8{1'b0}}, cin};
    result = lhs + rhs + cin_ext;
    {cout, sum} = result;
end
```

`{1'b0, a}` 把 8-bit 无符号数扩展成 9-bit；`{{8{1'b0}}, cin}` 把 1-bit 进位扩展成 9-bit。所有操作数位宽一致，工具不会猜。

### 参数化深度

```systemverilog
module sync_fifo #(
    parameter int WIDTH = 8,
    parameter int DEPTH = 4
) (
    // ...
    output logic [$clog2(DEPTH+1)-1:0] count
);
    localparam int PTR_W = (DEPTH <= 1) ? 1 : $clog2(DEPTH);
    localparam int CNT_W = $clog2(DEPTH + 1);
    localparam logic [CNT_W-1:0] DEPTH_COUNT = CNT_W'(DEPTH);
```

`$clog2` 计算指针/计数需要的位数；`CNT_W'(DEPTH)` 是显式位宽转换。Ch 3 的 FIFO 会完整使用这段代码。

## 对比与取舍：组合逻辑 vs 时序逻辑

| 维度 | 组合逻辑 | 时序逻辑 |
|---|---|---|
| 记忆 | 无 | 有（触发器/寄存器） |
| 触发 | 输入变化即重新计算 | 时钟边沿采样 |
| 写法 | `assign` / `always_comb` | `always_ff @(posedge clk ...)` |
| 赋值 | `=` | `<=` |
| 典型模块 | mux、加法器、比较器、译码器 | 计数器、寄存器、FSM、FIFO |
| 常见错误 | 漏赋值 → latch | 复位/使能/时钟边沿写错 |
| 时序影响 | 组合路径延迟 | 寄存器切分路径 |

## 踩雷集锦

1. **`always_comb` 漏掉 else**：综合器推断 latch，Yosys 直接报错。每条控制路径都要赋值，或在开头给默认值。
2. **在时序块里用阻塞赋值**：多个寄存器之间产生顺序依赖，仿真结果和综合结果可能不一致。
3. **把 `initial` 当复位**：仿真能跑，综合后上电状态不确定；硬件复位必须显式写进 `always_ff`。
4. **time 0 没有复位边沿**：testbench 把 `rst_n` 初始化为 0 时，Icarus 可能不触发 `negedge`，看到 `x`。先置 1 再拉低。
5. **位宽隐式扩展**：`a + b + cin` 的位宽由工具规则决定；显式扩位，避免 `WIDTHEXPAND`/`WIDTHTRUNC`。
6. **把 `for` 循环当软件循环**：综合器会展开它；循环边界必须是常量，循环体大小会变成硬件面积。

## 进阶：复位策略与时钟使能

真实项目里，复位不是“随便写个 if”：

- **异步复位**：`always_ff @(posedge clk or negedge rst_n)`，复位立即生效，但释放时要注意同步；
- **同步复位**：只在时钟沿检查 `rst`，更容易做时序收敛，但复位需要时钟；
- **复位同步器**：异步复位、同步释放，常用于跨时钟域和板级复位；
- **时钟使能**：`if (en)` 放在 `always_ff` 内，综合成 FF 的 CE 引脚，而不是额外的 mux。

编译器工程师可以把这些看成“硬件版本的运行时契约”：复位是全局控制流，时钟使能是条件执行，CDC 是跨域同步。后面 Ch 5–6 会展开。

## 动手练习

1. 把 `mux_good.sv` 改成 4:1 mux，用 `case` 实现，跑 Yosys 看 cell 数。
2. 给 `counter8` 加一个同步清零 `clr`，优先级高于 `en`；写 testbench 验证 `clr=1` 时计数归零。
3. 把 `counter8` 改成同步复位版本，比较 `synth_xilinx` 的 FF 类型是否变化。
4. 故意在 `always_ff` 里混用 `=` 和 `<=`，用 Icarus 观察两个寄存器在同一时钟沿的取值差异。

## 本章重点整理

- 组合逻辑无记忆，用 `assign`/`always_comb` 和 `=`；时序逻辑有记忆，用 `always_ff` 和 `<=`。
- `always_comb` 必须覆盖所有控制路径，否则推断 latch；Yosys 会直接报错。
- 可综合子集是静态、有限、可展开的硬件描述；`initial`、延迟、动态数组、递归通常不属于它。
- 位宽是硬件语义的一部分；显式扩位和 `$clog2` 能避免隐式规则。
- 复位和时钟使能是时序逻辑的核心控制信号，不是“程序里的 if”。

## 自我检核

- [ ] 能解释组合逻辑和时序逻辑的区别，并各举一个 RTL 例子。
- [ ] 能说出为什么 `always_comb` 漏 else 会推断 latch，以及如何修复。
- [ ] 能解释阻塞赋值和非阻塞赋值在时序块里的差异。
- [ ] 能说出至少三个可综合子集不支持的写法。
- [ ] 知道为什么 testbench 里 `rst_n` 初始化为 0 可能看到 `x`。

## 延伸阅读

- **《Digital Design and Computer Architecture》（RISC-V Edition）** — Harris & Harris
  - **读哪里**：第 1–2 章的组合逻辑、时序逻辑、FSM；第 4 章的硬件描述语言。
  - **能学到什么**：从布尔代数到触发器、有限状态机和硬件描述语言的完整基础。
  - **和本章的关联**：本章的 `always_comb`、`always_ff`、latch 和复位概念都对应这些章节。

- **[HDLBits](https://hdlbits.01xz.net/)**
  - **读哪里**：`Combinational Logic`、`Sequential Logic`、`Finite State Machines` 三个大节。
  - **能学到什么**：通过短题反复练习组合逻辑、时序逻辑、位宽和 FSM。
  - **和本章的关联**：Ch 2 的每个概念都能在 HDLBits 找到对应练习。

- **[Verilator 官方文档](https://verilator.org/guide/latest/)**
  - **读哪里**：`Warnings` 与 `Lint` 相关章节，特别是 `LATCH`、`WIDTHEXPAND`、`WIDTHTRUNC`、`UNUSEDSIGNAL`。
  - **能学到什么**：哪些 RTL 写法会被 Verilator 标成风险，以及如何读警告。
  - **和本章的关联**：本章的 latch 警告和位宽警告都来自这里。

- **[Yosys 官方文档](https://yosyshq.readthedocs.io/)**
  - **读哪里**：`read_verilog`、`proc`、`synth` 的命令说明。
  - **能学到什么**：`always_comb`/`always_ff` 如何被转换成进程、latch 和 FF。
  - **和本章的关联**：本章用 Yosys 验证 latch 推断和 mux 映射。

- **[SystemVerilog IEEE 1800 标准](https://standards.ieee.org/ieee/1800/)**（选读）
  - **读哪里**：先看 `always_comb`、`always_ff`、阻塞/非阻塞赋值和位宽规则；不必一次读完整个标准。
  - **能学到什么**：语言语义的权威定义，尤其是仿真与综合可能不同的地方。
  - **和本章的关联**：当工具行为和你的直觉冲突时，标准是最终仲裁。

下一章我们把这些逻辑模块组合起来：用 FSM 控制流程，用 valid/ready 传递数据，用 FIFO 缓冲，用流水线提高吞吐。

→ [Ch 3 FSM、valid/ready、FIFO 与流水线](./03-fsm-handshake-fifo-pipeline.md)
