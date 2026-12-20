# Ch 6 — CDC、异步 FIFO、DMA 与存储层次

> **目标**：理解多时钟域为什么危险、两级同步器和 Gray 码如何降低亚稳态风险；能读懂并仿真一个异步 FIFO；理解 DMA 与 BRAM/DDR 存储层次如何决定加速器的实际吞吐。

> **环境**：Ubuntu 24.04；Verilator 5.032、Icarus Verilog 12.0。异步 FIFO 用两个不同频率的仿真时钟验证；真实 CDC 还要加约束和形式检查。

## 为什么需要这个？

FPGA 系统里通常不止一个时钟：

- 外部接口时钟（UART、Ethernet、PCIe、摄像头）；
- 处理器总线时钟；
- 加速器计算时钟；
- DDR 控制器用户时钟。

信号从一个时钟域进入另一个时钟域时，如果直接采样，可能违反目标寄存器的 setup/hold，产生**亚稳态**：寄存器输出在一段时间内既不是 0 也不是 1，或者随机落到 0/1。更糟的是，多 bit 总线如果每位随机落点，读出的值可能既不是旧值也不是新值。

CDC（Clock Domain Crossing）就是处理这类跨域传输的方法。常见工具：

- 单 bit 控制信号：两级触发器同步；
- 多 bit 数据：握手 + 保持寄存器，或异步 FIFO；
- 复位：异步复位、同步释放；
- 约束：`set_clock_groups -asynchronous` 或 `set_false_path`，并配形式/结构检查。

## 先建立直觉：两个不同节拍的传送带

把两个时钟域想成两条速度不同的传送带：

```
写域（快）  ──► [ 数据 ] ──►  ┌──────────┐
                              │ 异步 FIFO │
读域（慢）  ◄── [ 数据 ] ◄──  └──────────┘
```

如果直接把快传送带上的物品扔到慢传送带上，物品可能正好在交接瞬间，接收方看不清“这是新物品还是旧物品”。两级同步器相当于让物品先在交接台上稳定两拍；异步 FIFO 则用指针和存储把“生产”和“消费”解耦。

## 单 bit CDC：两级触发器同步

```systemverilog
module sync_2ff (
    input  logic clk,
    input  logic rst_n,
    input  logic async_in,
    output logic sync_out
);
    logic ff1;
    logic ff2;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ff1 <= 1'b0;
            ff2 <= 1'b0;
        end else begin
            ff1 <= async_in;
            ff2 <= ff1;
        end
    end

    assign sync_out = ff2;
endmodule
```

`async_in` 是异步输入，先进入 `ff1`，再进入 `ff2`，`sync_out = ff2`。Icarus 实测：

```text
initial: sync_out=0
async_in=1 before clock
after 1 clock: sync_out=0
after 2 clocks: sync_out=1
deassert after 1 clock: sync_out=1
deassert after 2 clocks: sync_out=0
```

为什么是两拍？第一级可能进入亚稳态；第二级给它一个时钟周期稳定，降低亚稳态传播到后续逻辑的概率。**两级同步器不是“消除亚稳态”的魔法**，它只是把 MTBF（平均无故障时间）提高到工程可接受水平；真实项目还要考虑时钟频率、工艺和约束。

### 两级同步器不能做什么

- **不能直接同步多 bit 总线**：每位可能落在不同周期，读出的值可能撕裂；
- **不能同步脉冲**：如果脉冲比目标时钟周期短，可能完全漏掉；
- **不能替代握手**：多 bit 数据需要“数据保持稳定 + 同步 valid/ack”或异步 FIFO；
- **不能解决复位域**：异步复位释放也要同步。

## Gray 码：让指针每次只变一位

异步 FIFO 的读写指针需要跨时钟域传递。二进制指针从 `011` 到 `100` 会同时变 3 位；如果目标时钟只采到一部分，可能得到错误值。Gray 码让相邻值只差 1 位：

```text
000 -> 000
001 -> 001
010 -> 011
011 -> 010
100 -> 110
101 -> 111
110 -> 101
111 -> 100
```

这样即使目标时钟在跳变附近采样，最多只会看到旧值或新值，不会出现多个 bit 同时变化导致的“撕裂值”。异步 FIFO 的标准做法是：

1. 写域维护二进制写指针 `wbin` 和 Gray 写指针 `wgray`；
2. 把 `wgray` 两级同步到读域；
3. 读域维护二进制读指针 `rbin` 和 Gray 读指针 `rgray`；
4. 把 `rgray` 两级同步到写域；
5. 写域用同步后的读指针判断 full，读域用同步后的写指针判断 empty。

## 异步 FIFO 实现

下面是一个 4 项、8-bit 的异步 FIFO。它用 Gray 码同步指针，写域和读域各自独立复位。

```systemverilog
module async_fifo #(
    parameter int WIDTH = 8,
    parameter int DEPTH = 4
) (
    input  logic             wclk,
    input  logic             wrst_n,
    input  logic             winc,
    input  logic [WIDTH-1:0] wdata,
    output logic             wfull,

    input  logic             rclk,
    input  logic             rrst_n,
    input  logic             rinc,
    output logic [WIDTH-1:0] rdata,
    output logic             rempty
);
    localparam int ADDR_W = $clog2(DEPTH);
    localparam int PTR_W  = ADDR_W + 1;
    localparam logic [PTR_W-1:0] DEPTH_PTR = PTR_W'(DEPTH);

    logic [WIDTH-1:0] mem [0:DEPTH-1];

    logic [PTR_W-1:0] wbin;
    logic [PTR_W-1:0] wgray;
    logic [PTR_W-1:0] rbin;
    logic [PTR_W-1:0] rgray;

    logic [PTR_W-1:0] rgray_wq1;
    logic [PTR_W-1:0] rgray_wq2;
    logic [PTR_W-1:0] wgray_rq1;
    logic [PTR_W-1:0] wgray_rq2;

    function automatic logic [PTR_W-1:0] bin2gray(input logic [PTR_W-1:0] b);
        bin2gray = (b >> 1) ^ b;
    endfunction

    function automatic logic [PTR_W-1:0] gray2bin(input logic [PTR_W-1:0] g);
        logic [PTR_W-1:0] b;
        b[PTR_W-1] = g[PTR_W-1];
        for (int i = PTR_W-2; i >= 0; i--) begin
            b[i] = b[i+1] ^ g[i];
        end
        gray2bin = b;
    endfunction

    // Write-domain pointer and full flag.
    logic [PTR_W-1:0] wbin_next;
    logic [PTR_W-1:0] wgray_next;
    logic [PTR_W-1:0] rbin_sync;
    logic             wfull_next;

    assign rbin_sync = gray2bin(rgray_wq2);
    assign wbin_next = wbin + ((winc && !wfull) ? PTR_W'(1) : PTR_W'(0));
    assign wgray_next = bin2gray(wbin_next);
    assign wfull_next = ((wbin_next - rbin_sync) == DEPTH_PTR);

    always_ff @(posedge wclk or negedge wrst_n) begin
        if (!wrst_n) begin
            wbin <= '0;
            wgray <= '0;
            wfull <= 1'b0;
        end else begin
            wbin <= wbin_next;
            wgray <= wgray_next;
            wfull <= wfull_next;
            if (winc && !wfull) begin
                mem[wbin[ADDR_W-1:0]] <= wdata;
            end
        end
    end

    // Read-domain pointer and empty flag.
    logic [PTR_W-1:0] rbin_next;
    logic [PTR_W-1:0] rgray_next;
    logic [PTR_W-1:0] wbin_sync;
    logic             rempty_next;

    assign wbin_sync = gray2bin(wgray_rq2);
    assign rbin_next = rbin + ((rinc && !rempty) ? PTR_W'(1) : PTR_W'(0));
    assign rgray_next = bin2gray(rbin_next);
    assign rempty_next = (rbin_next == wbin_sync);

    always_ff @(posedge rclk or negedge rrst_n) begin
        if (!rrst_n) begin
            rbin <= '0;
            rgray <= '0;
            rempty <= 1'b1;
        end else begin
            rbin <= rbin_next;
            rgray <= rgray_next;
            rempty <= rempty_next;
        end
    end

    assign rdata = mem[rbin[ADDR_W-1:0]];

    // CDC synchronizers: two flops per Gray-coded pointer.
    always_ff @(posedge wclk or negedge wrst_n) begin
        if (!wrst_n) begin
            rgray_wq1 <= '0;
            rgray_wq2 <= '0;
        end else begin
            rgray_wq1 <= rgray;
            rgray_wq2 <= rgray_wq1;
        end
    end

    always_ff @(posedge rclk or negedge rrst_n) begin
        if (!rrst_n) begin
            wgray_rq1 <= '0;
            wgray_rq2 <= '0;
        end else begin
            wgray_rq1 <= wgray;
            wgray_rq2 <= wgray_rq1;
        end
    end
endmodule
```

### 关键机制

- `bin2gray` / `gray2bin`：在二进制指针和 Gray 指针之间转换；
- `rgray_wq1/rgray_wq2`：把读指针同步到写域，用来判断 `wfull`；
- `wgray_rq1/wgray_rq2`：把写指针同步到读域，用来判断 `rempty`；
- `wbin_next`、`rbin_next`：考虑当前 `winc/rinc` 和 `full/empty` 后的下一个指针；
- `wfull_next = (wbin_next - rbin_sync == DEPTH_PTR)`：写域用同步后的读指针判断是否满；
- `rempty_next = (rbin_next == wbin_sync)`：读域用同步后的写指针判断是否空。

### 用双时钟 testbench 验证

`tb_async_fifo.sv` 用两个不同频率的时钟：写时钟 100 MHz（周期 10 ns），读时钟约 71 MHz（周期 14 ns）。先写满 4 项，再读出 4 项，然后回绕写/读 4 项。

Icarus 实测输出：

```text
after fill: wfull=1 rempty=1
read: 0
read: 1
read: 2
read: 3
after drain: wfull=0 rempty=1
read: 4
read: 5
read: 6
read: 7
PASS: received=8
```

注意 `after fill: wfull=1 rempty=1`：写域已经满了，但读域还没看到同步过来的写指针，所以 `rempty` 仍然是 1。这是正常的同步延迟，不是 bug。testbench 在读之前等待 `rempty` 变 0，才能安全读出数据。

**限制**：这个异步 FIFO 是教学实现，没有做形式验证、没有覆盖所有指针回绕/满空同时发生的边界，也没有处理不同位宽、非 2 的幂深度、复位释放顺序。真实项目要用经过验证的 IP 或完整的形式检查。

## DMA：把数据搬运从 CPU 手里拿走

没有 DMA 时，CPU 要一条条读写数据：

```
CPU 读内存 → CPU 写外设寄存器 → 外设处理 → CPU 读结果 → CPU 写内存
```

DMA（Direct Memory Access）让专用搬运引擎在内存和外设/加速器之间批量搬数据：

```
DDR ──(AXI4 burst)──► DMA ──(AXI4-Stream)──► 加速器
 ▲                                             │
 └──────────────(AXI4 burst)───────────────────┘
```

DMA 的关键概念：

- **描述符/寄存器**：源地址、目的地址、长度、方向、启动；
- **突发传输**：AXI4 的 burst 一次搬多个 beat，提高总线效率；
- **双缓冲**：计算当前 tile 时，DMA 预取下一个 tile；
- **中断/完成标志**：告诉 CPU 搬运完成；
- **一致性**：CPU cache 和 DMA 看到的内存是否一致；在 FPGA SoC 里要注意 cache flush/invalidate 或 non-cacheable 区域。

编译器工程师可以把 DMA 想成“硬件版的 memcpy + 异步任务队列”。它和 HLS 的 `m_axi` 接口、`dataflow`、double buffer 直接相关。

## 存储层次：BRAM、URAM、DDR

| 存储 | 容量 | 延迟 | 带宽 | 典型用途 |
|---|---|---|---|---|
| 寄存器 | 极小 | 1 拍 | 高 | 流水线中间值 |
| BRAM | 几十 KB～几 MB | 1–2 拍 | 高 | FIFO、tile buffer、查找表 |
| URAM（部分器件） | 更大 | 几拍 | 高 | 大 tile、深度缓冲 |
| DDR | GB 级 | 几十～几百 ns | 受控制器/总线限制 | 大矩阵、图像、权重 |
| 主机内存 | 更大 | 受 PCIe/网络限制 | 受链路限制 | 主机-加速器数据 |

加速器的性能往往不是“算力不够”，而是“数据搬不过来”。Ch 7 的 roofline 会把这层关系量化：算术强度（FLOP/byte）低时，再多的 DSP 也喂不饱；这时需要 tiling、数据复用、片上缓存和 DMA 预取。

## 对比与取舍：同步器 vs 握手 vs 异步 FIFO

| 方案 | 适用数据 | 延迟 | 复杂度 | 注意点 |
|---|---|---|---|---|
| 两级同步器 | 单 bit 慢变信号 | 2 目标时钟 | 低 | 不能同步多 bit/短脉冲 |
| 握手（req/ack） | 多 bit 低频数据 | 数拍 | 中 | 数据要保持稳定到 ack |
| 异步 FIFO | 连续/突发数据流 | 取决于深度 | 高 | Gray 码、满空、复位 |
| DMA | 大块内存搬运 | 高（批量） | 高 | 突发、cache 一致性、中断 |

## 踩雷集锦

1. **直接同步多 bit 总线**：每位可能落在不同周期，读出的值撕裂；用握手或异步 FIFO。
2. **用两级同步器传短脉冲**：目标时钟可能完全漏掉；用脉冲展宽、toggle 同步或握手。
3. **异步 FIFO 不用 Gray 码**：多 bit 指针同时变化，跨域采样可能得到错误指针。
4. **忽略复位域**：写域复位释放时读域还在复位，指针不一致；异步复位要同步释放。
5. **DMA 与 CPU cache 不一致**：CPU 写的数据还在 cache，DMA 读到旧内存；要 flush/invalidate 或用非缓存区域。
6. **只看计算不看带宽**：DDR 带宽不够时，DSP 再多也跑不满；先做 roofline 和 tiling。

## 进阶：CDC 约束与形式检查

真实 CDC 项目通常要做：

- **结构检查**：确认跨域信号都经过同步器/异步 FIFO，没有组合逻辑直接跨域；
- **约束**：`set_clock_groups -asynchronous` 或 `set_false_path` 把异步路径排除出同步 STA；
- **形式检查**：用 SymbiYosys/厂商工具验证同步器、FIFO 满空和握手协议；
- **MTBF 计算**：根据时钟频率、工艺和同步器级数估算亚稳态故障率。

本课不展开厂商 CDC 工具，但你要知道：**“仿真里看起来对”不代表 CDC 安全**。CDC 是结构问题，必须靠约束、检查器和形式验证兜底。

## 动手练习

1. 把 `sync_2ff` 改成三级同步器，比较延迟和面积（Yosys `stat`）。
2. 给 `async_fifo` 写一个随机 testbench：随机写/读、随机时钟比，检查输出顺序和计数。
3. 把 `async_fifo` 的深度改成 8，观察 `ADDR_W`、`PTR_W` 和指针位宽变化。
4. 画一个 DMA 双缓冲的时序图：计算 tile N 时，DMA 预取 tile N+1，说明哪些信号控制开始/完成。

## 本章重点整理

- 跨时钟域不能直接采样；单 bit 用两级同步器，多 bit 用握手或异步 FIFO。
- 两级同步器降低亚稳态传播概率，但不消除亚稳态，也不能同步多 bit/短脉冲。
- 异步 FIFO 用 Gray 码指针和两级同步判断 full/empty；同步延迟是正常的。
- DMA 把批量数据搬运从 CPU 手里拿走；双缓冲让计算和搬运重叠。
- 加速器性能受存储层次和带宽约束；roofline 和 tiling 是下一步。

## 自我检核

- [ ] 能解释亚稳态和两级同步器的作用，以及它不能解决什么。
- [ ] 能说出 Gray 码为什么适合跨时钟域指针。
- [ ] 能解释异步 FIFO 的 `wfull` 和 `rempty` 分别用哪个同步指针判断。
- [ ] 能说出 DMA 的源/目的/长度/启动/完成这几个要素。
- [ ] 能比较 BRAM、URAM、DDR 的容量、延迟和典型用途。

## 延伸阅读

- **[Clifford Cummings, "Simulation and Synthesis Techniques for Asynchronous FIFO Design"](https://www.sunburst-design.com/papers/CummingsSNUG2002SJ_FIFO1.pdf)** — SNUG 2002
  - **读哪里**：整篇；重点看 Gray 码指针、full/empty 判断和同步器。
  - **能学到什么**：异步 FIFO 的经典结构和 CDC 陷阱。
  - **和本章的关联**：本章的 `async_fifo` 就是这篇论文的简化教学版。

- **[Clifford Cummings, "Clock Domain Crossing (CDC) Design & Verification Techniques Using SystemVerilog"](https://www.sunburst-design.com/papers/CummingsSNUG2008Boston_CDC.pdf)** — SNUG 2008
  - **读哪里**：同步器、握手、异步 FIFO、复位同步几节。
  - **能学到什么**：CDC 的结构化设计方法和验证策略。
  - **和本章的关联**：本章的 CDC 清单和握手/异步 FIFO 取舍来自这类经典资料。

- **[Xilinx UG949: UltraFast Design Methodology Guide](https://docs.amd.com/r/en-US/ug949-vivado-design-methodology)** — AMD/Xilinx
  - **读哪里**：CDC、复位、时序约束相关章节。
  - **能学到什么**：真实工程里 CDC 约束、同步器和复位策略。
  - **和本章的关联**：本章的 `set_clock_groups` 和复位同步在 UG949 里有更完整说明。

- **[AXI DMA 文档](https://docs.amd.com/r/en-US/pg021_axi_dma)** — AMD/Xilinx
  - **读哪里**：AXI DMA 的 scatter-gather、simple mode、寄存器映射和中断。
  - **能学到什么**：工业 DMA IP 如何描述源/目的/长度/完成。
  - **和本章的关联**：本章的 DMA 概念是简化模型；真实项目常用 AXI DMA 或自研搬运引擎。

下一章我们从算法出发，推导 GEMM 的 roofline、tiling 和加速器数据复用。

→ [Ch 7 从算法到硬件：roofline、tiling 与 GEMM 加速器](./07-algorithm-to-hardware-roofline-gemm.md)
