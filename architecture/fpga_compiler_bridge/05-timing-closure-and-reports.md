# Ch 5 — 时序收敛：关键路径、约束与综合实现报告

> **目标**：理解 setup/hold、关键路径、时钟周期、Fmax 和 slack；能用 Yosys 的 `ltp` 和 `synth_xilinx` 观察“逻辑深度 vs 寄存器切分”的取舍，并知道真实时序收敛要读哪些报告、改哪些结构。

> **环境**：Ubuntu 24.04；Yosys 0.52。本章不运行 Vivado 布局布线；`ltp` 和 `synth_xilinx` 只用于展示组合深度与资源变化，真实 Fmax 需要厂商实现报告。

## 为什么需要这个？

仿真通过只说明“逻辑关系正确”。真实 FPGA 还有时间维度：信号从寄存器出发，经过组合逻辑和布线，必须在下一个时钟沿到来之前稳定在目标寄存器的输入端。

如果组合路径太长，就会出现：

- **setup 违例**：数据到得太晚，下一个时钟沿采到旧值或亚稳态；
- **hold 违例**：数据变化太早，同一个时钟沿采到新值；
- **Fmax 下降**：设计只能跑更低频率；
- **时序收敛失败**：布局布线工具反复优化也满足不了约束。

编译器工程师可以把时序想成“每个时钟周期是一次全局同步点”。组合逻辑是周期内的计算，寄存器是周期之间的边界。你不能在一个周期里塞无限多 pass；必须切分、流水、重定时或换算法。

## 先建立直觉：从 FF 到 FF 的一条路径

同步电路里，绝大多数路径都是：

```
FF1 ──► 组合逻辑 ──► FF2
      └─ 时钟周期 T ─┘
```

时序要求：

```
T_clk ≥ T_ck2q + T_comb + T_setup + T_skew + T_uncertainty
```

- `T_ck2q`：源寄存器时钟到输出的延迟；
- `T_comb`：组合逻辑和布线延迟；
- `T_setup`：目标寄存器的建立时间；
- `T_skew`：时钟到达不同寄存器的偏差；
- `T_uncertainty`：时钟抖动和保守余量。

setup 检查关注“数据不能太晚”；hold 检查关注“数据不能太早”：

```
setup:  数据在时钟沿前 T_setup 稳定
hold:   数据在时钟沿后 T_hold 保持
```

时序收敛的目标不是“让组合逻辑越短越好”，而是让**每条路径**在目标时钟周期内满足 setup/hold，同时不超过资源和功耗预算。

## 一个长组合链 vs 流水线

先看三段加法串在一起：

```systemverilog
module comb_chain (
    input  logic [15:0] a,
    input  logic [15:0] b,
    input  logic [15:0] c,
    input  logic [15:0] d,
    output logic [15:0] y
);
    logic [15:0] t1;
    logic [15:0] t2;
    always_comb begin
        t1 = a + b;
        t2 = t1 + c;
        y  = t2 + d;
    end
endmodule
```

再看把三段加法用寄存器切开：

```systemverilog
module pipe_chain (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [15:0] a,
    input  logic [15:0] b,
    input  logic [15:0] c,
    input  logic [15:0] d,
    output logic [15:0] y
);
    logic [15:0] t1_q;
    logic [15:0] t2_q;
    logic [15:0] y_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            t1_q <= '0;
            t2_q <= '0;
            y_q  <= '0;
        end else begin
            t1_q <= a + b;
            t2_q <= t1_q + c;
            y_q  <= t2_q + d;
        end
    end

    assign y = y_q;
endmodule
```

功能上两者都计算 `y = a + b + c + d`（忽略流水线 latency）。区别在于：

- `comb_chain`：一个周期内做三次加法，组合路径长；
- `pipe_chain`：每个周期只做一次加法，中间用寄存器保存中间结果。

## 用 Yosys `ltp` 看组合深度

Yosys 的 `ltp`（longest topological path）可以打印模块内最长拓扑路径。运行：

```bash
yosys -p "read_verilog -sv comb_chain.sv; proc; opt; ltp -noff"
yosys -p "read_verilog -sv pipe_chain.sv; proc; opt; ltp -noff"
```

本机 Yosys 0.52 实测：

```text
Longest topological path in comb_chain (length=3):
    0: \b [15]
    1: \t1 [0] (via $add$comb_chain.sv:11$2)
    2: \t2 [0] (via $add$comb_chain.sv:12$3)
    3: \y [0] (via $add$comb_chain.sv:13$4)
```

```text
Longest topological path in pipe_chain (length=1):
    0: \t2_q [15]
    1: $0\y_q[15:0] [0] (via $add$pipe_chain.sv:22$5)
   ff: \y_q [15] (via $procdff$20)
```

读法：

- `comb_chain` 的组合路径长度是 3：三次加法串行；
- `pipe_chain` 的最长组合路径长度是 1：每个寄存器之间只有一次加法；
- `ltp` 的 `length` 是**拓扑 cell 深度**，不是纳秒，也不是 Fmax。

这个区别很重要：`ltp` 能帮你快速发现“组合链是不是太长”，但不能替代静态时序分析（STA）。真实时序还要看 LUT 延迟、进位链、布线延迟、时钟树和约束。

## 用 `synth_xilinx` 看资源与流水线代价

运行：

```bash
yosys -p "read_verilog -sv comb_chain.sv; synth_xilinx -family xc7 -top comb_chain; stat"
yosys -p "read_verilog -sv pipe_chain.sv; synth_xilinx -family xc7 -top pipe_chain; stat"
```

本机实测关键统计：

| 指标 | `comb_chain` | `pipe_chain` |
|---|---|---|
| 总 cell | 186 | 239 |
| `CARRY4` | 4 | 12 |
| `FDCE` | 0 | 48 |
| `LUT2` | 15 | 48 |
| `LUT6` | 58 | 0 |
| `MUXF7` | 28 | 0 |
| `Estimated LCs` | 66 | 24 |

这里有两个反直觉的点：

1. **流水线不一定减少总 cell**：`pipe_chain` 增加了 48 个 `FDCE`，总 cell 反而更多；但它把每个周期的组合路径切短了。
2. **Yosys 的 `Estimated LCs` 不是最终 LUT 数**：`pipe_chain` 的 LCs 估计更低，是因为映射方式不同；真实资源要以 Vivado 实现报告为准。

工程上的取舍是：**用更多寄存器和 latency 换更高的时钟频率和吞吐**。如果目标频率已经满足，盲目加流水线只会增加面积、功耗和延迟。

## 时序约束：告诉工具你的时钟是多少

真实 FPGA 工程必须有约束文件（Xilinx XDC、Intel SDC 等）。最少要有：

```tcl
# 示例：100 MHz 时钟，周期 10 ns
create_clock -name clk -period 10.0 [get_ports clk]
```

常见约束类型：

| 约束 | 作用 | 不写的后果 |
|---|---|---|
| `create_clock` | 定义时钟周期 | 工具不知道目标频率 |
| `set_input_delay` | 输入相对时钟的到达时间 | 输入路径可能不满足 setup |
| `set_output_delay` | 输出相对时钟的要求 | 输出路径可能不满足 setup |
| `set_false_path` | 声明不需要时序检查的路径 | 跨时钟域/异步路径被误报 |
| `set_multicycle_path` | 多周期路径 | 工具按单周期检查，可能过约束 |
| `set_clock_groups` | 声明异步时钟组 | CDC 路径被错误分析 |

一个常见错误是“约束里只写了一个时钟，其他时钟没定义”。工具会把未约束路径当成不需要检查，报告看起来“时序通过”，上板却不稳定。**时序收敛的第一步不是改代码，而是把约束写完整。**

## 时序收敛的常用手段

| 手段 | 做法 | 代价 | 适用场景 |
|---|---|---|---|
| Pipeline | 在长组合路径中插寄存器 | latency 增加、面积增加 | 算术链、乘法、宽加法 |
| Retiming | 工具自动移动寄存器位置 | 依赖工具、可能改变接口时序 | 流水线已存在但分布不均 |
| 减少逻辑深度 | 改写表达式、树形归约 | 可能增加面积 | 比较器、优先编码器、加法树 |
| 资源复制 | 复制模块降低 fanout | 面积增加 | 高 fanout 控制信号 |
| 降频 | 降低目标时钟 | 吞吐下降 | 无法继续优化时的兜底 |
| 换算法 | 用 systolic/tiling 替代长链 | 设计复杂 | 矩阵乘、卷积、DSP |

编译器工程师的优势在这里体现得很直接：你会做循环变换、依赖分析、调度和资源分配。把“减少关键路径”看成“在数据依赖图上插入寄存器边界”，把“提高吞吐”看成“流水线调度 + 资源约束”，就能把编译器优化和硬件时序连起来。

## 底层机制：setup/hold 与 slack

静态时序分析会计算每条路径的 slack：

```
slack = required_time - arrival_time
```

- `slack >= 0`：满足时序；
- `slack < 0`：违例；
- WNS（Worst Negative Slack）：最差的负 slack；
- TNS（Total Negative Slack）：所有负 slack 之和。

真实实现报告里常见字段：

- `WNS`、`TNS`、`WHS`、`THS`；
- 关键路径的起点/终点、逻辑级数、布线延迟；
- 时钟域、约束、uncertainty；
- 资源使用：LUT、FF、BRAM、DSP、I/O。

本章的 `ltp` 只能看到逻辑级数，看不到布线延迟。一个 LUT 级数少的设计，如果跨芯片布线很长，也可能时序更差。所以最终判断必须看布局布线后的 STA。

## 对比与取舍：组合链 vs 流水线

| 方案 | 组合深度 | latency | 吞吐 | 面积 | 适用场景 |
|---|---|---|---|---|---|
| 组合链 | 高 | 1 拍 | 受 Fmax 限制 | 低 | 低频、小逻辑 |
| 流水线 | 低 | 多拍 | 可每拍 1 个 | 高（FF 多） | 高频、连续数据流 |
| 资源复制 | 中 | 不变 | 高 fanout 改善 | 高 | 控制信号/宽总线 |
| 降频 | 不变 | 不变 | 下降 | 不变 | 兜底 |

## 踩雷集锦

1. **只看仿真不看时序**：仿真通过不代表能在目标频率下工作；必须看综合/实现后的 STA。
2. **把 `ltp` 的 length 当纳秒**：`ltp` 是拓扑深度，不是时序延迟；真实延迟要看器件和布线。
3. **约束不完整**：只约束主时钟，不约束输入/输出/跨时钟域，工具会给出虚假的“时序通过”。
4. **盲目加流水线**：流水线增加 FF、latency 和功耗；目标频率已满足时，可能得不偿失。
5. **忽略 hold**：hold 违例通常不是靠降频解决，而是靠短路径延迟、时钟树和约束处理。
6. **跨时钟域路径不设约束**：异步路径被当成同步路径分析，会得到无意义的违例或漏报。

## 进阶：读一份真实时序报告

拿到 Vivado/Quartus 的时序报告时，先看四个问题：

1. **哪个时钟域违例？** 是主时钟、接口时钟，还是跨时钟域？
2. **关键路径的起点和终点是什么？** 是 FF→FF、输入→FF、还是 FF→输出？
3. **逻辑级数和布线延迟各占多少？** 逻辑深还是走线远？
4. **WNS/TNS 是多少？** 是单条路径差一点，还是大量路径都差？

然后按优先级处理：

- 先修约束错误（假路径、漏约束、错误时钟）；
- 再修结构（流水线、减少逻辑深度、复制高 fanout）；
- 最后才考虑降频或换器件。

## 动手练习

1. 把 `comb_chain` 的 16-bit 加法改成 32-bit，重新跑 `ltp` 和 `synth_xilinx`，记录路径长度和资源变化。
2. 在 `pipe_chain` 的每级之间加 `(* keep = "true" *)` 或改变寄存器位置，观察 Yosys 是否保留结构。
3. 写一个 8 输入优先编码器，分别用线性链和树形结构实现，比较 `ltp` 长度。
4. 找一份 Vivado 时序报告示例，找出 WNS、TNS、关键路径起点/终点和逻辑级数。

## 本章重点整理

- 时序收敛关注 FF 到 FF 的路径是否在时钟周期内满足 setup/hold。
- 流水线用寄存器和 latency 换更短的组合路径和更高 Fmax。
- `ltp` 是拓扑深度，不是纳秒；真实时序要看布局布线后的 STA。
- 约束文件是时序分析的前提；漏约束会让报告失真。
- 修时序的顺序：先查约束，再改结构，最后才降频。

## 自我检核

- [ ] 能写出 setup 和 hold 的直观含义，以及它们分别检查什么。
- [ ] 能解释 `comb_chain` 的 `ltp=3` 和 `pipe_chain` 的 `ltp=1` 意味着什么。
- [ ] 能说出流水线在面积、latency、吞吐和 Fmax 上的取舍。
- [ ] 能列出至少四种时序约束及其作用。
- [ ] 知道为什么 `ltp` 不能替代静态时序分析。

## 延伸阅读

- **[Xilinx UG903: Vivado Design Suite User Guide — Using Constraints](https://docs.amd.com/r/en-US/ug903-vivado-using-constraints)** — AMD/Xilinx
  - **读哪里**：时钟约束、输入/输出延迟、时序例外（false path、multicycle path）几章。
  - **能学到什么**：真实 FPGA 工程如何写 XDC 约束，以及约束错误如何影响时序报告。
  - **和本章的关联**：本章的约束表是简化版；UG903 是 Xilinx 工程的权威参考。

- **[Xilinx UG949: UltraFast Design Methodology Guide](https://docs.amd.com/r/en-US/ug949-vivado-design-methodology)** — AMD/Xilinx
  - **读哪里**：时序收敛、流水线、资源优化、CDC 相关章节。
  - **能学到什么**：从设计方法学角度如何避免时序问题，而不是事后修。
  - **和本章的关联**：本章的“先查约束，再改结构”对应 UG949 的方法学。

- **[ZipCPU 博客：Timing Closure](https://zipcpu.com/blog/2017/06/02/generating-timing.html)** — Dan Gisselquist
  - **读哪里**：搜索 `timing`、`pipeline`、`critical path` 相关文章；作者有大量 FPGA 实战经验。
  - **能学到什么**：如何从波形和报告定位时序问题，以及常见的 RTL 结构陷阱。
  - **和本章的关联**：本章的流水线和关键路径概念可以在这些文章里看到真实案例。

- **《Advanced FPGA Design: Architecture, Implementation, and Optimization》** — Steve Kilts
  - **读哪里**：时序、流水线、资源优化、时钟和复位相关章节。
  - **能学到什么**：FPGA 架构和实现的系统方法，尤其适合从 RTL 走向工程优化。
  - **和本章的关联**：本章的流水线取舍和时序收敛方法可以在这本书里继续深入。

下一章我们进入跨时钟域和存储搬运：CDC、异步 FIFO、DMA 和存储层次。

→ [Ch 6 CDC、异步 FIFO、DMA 与存储层次](./06-cdc-dma-memory-hierarchy.md)
