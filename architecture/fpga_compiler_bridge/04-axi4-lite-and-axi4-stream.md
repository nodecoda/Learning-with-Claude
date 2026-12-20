# Ch 4 — AXI4-Lite 与 AXI4-Stream：控制面与数据面

> **目标**：理解 FPGA/SoC 里最常用的两类 AXI 接口：AXI4-Lite 负责小规模控制寄存器读写，AXI4-Stream 负责连续数据流。你会实现一个 4 寄存器 AXI4-Lite 从设备和一级 AXI4-Stream 寄存器切片，并用 testbench 验证写、读、WSTRB、反压和握手。

> **环境**：Ubuntu 24.04；Verilator 5.032、Icarus Verilog 12.0。本章不依赖 Zynq/PCIe 硬件，接口行为在仿真里验证。

## 为什么需要这个？

Ch 3 的 valid/ready 是一个“最小握手协议”。真实系统里，接口还要回答更多问题：

- 地址在哪里？数据宽度多少？哪些字节有效？
- 写操作什么时候完成？读操作什么时候返回？
- 多个主设备怎么共享总线？
- 流式数据的帧边界在哪里？

AXI 是 Arm 定义的片上总线协议族，工业界大量 FPGA/SoC IP 都使用它。入门阶段先掌握两个最常用的子集：

- **AXI4-Lite**：单次、非突发、小数据量，适合控制寄存器、状态查询、配置参数；
- **AXI4-Stream**：没有地址，只有连续数据流，适合图像、DSP、矩阵乘法和加速器数据通路。

把系统想成“控制面 + 数据面”：

```
CPU/主机 ── AXI4-Lite ──► 控制寄存器（配置、启动、状态）
                              │
算法/数据源 ── AXI4-Stream ──► 加速器数据通路 ──► AXI4-Stream ──► 输出
```

编译器工程师可以类比为：AXI4-Lite 像 MMIO 配置接口，AXI4-Stream 像带反压和帧边界的流式 IR 通道。

## AXI4-Lite：五个通道

AXI4-Lite 有五个独立通道：

```
写地址 AW ──► awvalid / awready / awaddr
写数据 W  ──► wvalid  / wready  / wdata / wstrb
写响应 B  ──► bvalid  / bready  / bresp
读地址 AR ──► arvalid / arready / araddr
读数据 R  ──► rvalid  / rready  / rdata / rresp
```

关键规则：

- 每个通道都用 `valid/ready` 握手；
- 写地址和写数据可以独立到达，从设备要能处理任意先后顺序；
- 写响应 `bvalid` 必须保持到 `bready=1`；
- 读数据 `rvalid` 必须保持到 `rready=1`；
- `wstrb[3:0]` 是字节写使能，`wstrb[i]=1` 才更新对应字节；
- `bresp`/`rresp` 常用 `2'b00` 表示 OKAY，其他编码表示错误。

## 实现一个 4 寄存器 AXI4-Lite 从设备

下面模块实现 4 个 32-bit 寄存器，地址映射到 `0x00`、`0x04`、`0x08`、`0x0C`（只用 `addr[3:2]` 选择寄存器）。写通道用 FSM 处理 AW/W 的任意到达顺序。

```systemverilog
module axi4_lite_regs (
    input  logic        clk,
    input  logic        rst_n,

    // Write address channel
    input  logic        awvalid,
    output logic        awready,
    input  logic [31:0] awaddr,
    // Write data channel
    input  logic        wvalid,
    output logic        wready,
    input  logic [31:0] wdata,
    input  logic [3:0]  wstrb,
    // Write response channel
    output logic        bvalid,
    input  logic        bready,
    output logic [1:0]  bresp,

    // Read address channel
    input  logic        arvalid,
    output logic        arready,
    input  logic [31:0] araddr,
    // Read data channel
    output logic        rvalid,
    input  logic        rready,
    output logic [31:0] rdata,
    output logic [1:0]  rresp
);
    logic [31:0] regs [0:3];

    typedef enum logic [1:0] {
        WR_IDLE      = 2'd0,
        WR_WAIT_ADDR = 2'd1,
        WR_WAIT_DATA = 2'd2,
        WR_RESP      = 2'd3
    } wr_state_t;

    wr_state_t wr_state;
    logic [31:0] addr_q;
    logic [31:0] data_q;
    logic [3:0]  strb_q;

    logic rvalid_q;
    logic [31:0] rdata_q;

    logic [31:0] wr_addr_now;
    logic [31:0] wr_data_now;
    logic [3:0]  wr_strb_now;
    logic [1:0]  wr_idx_now;
    logic        wr_commit;

    assign wr_addr_now = (wr_state == WR_IDLE) ? awaddr : addr_q;
    assign wr_data_now = (wr_state == WR_IDLE) ? wdata  : data_q;
    assign wr_strb_now = (wr_state == WR_IDLE) ? wstrb  : strb_q;
    assign wr_idx_now  = wr_addr_now[3:2];
    assign wr_commit   = ((wr_state == WR_IDLE) && awvalid && wvalid) ||
                         ((wr_state == WR_WAIT_DATA) && wvalid) ||
                         ((wr_state == WR_WAIT_ADDR) && awvalid);

    assign bvalid = (wr_state == WR_RESP);
    assign bresp = 2'b00; // OKAY
    assign awready = (wr_state == WR_IDLE) || (wr_state == WR_WAIT_DATA);
    assign wready = (wr_state == WR_IDLE) || (wr_state == WR_WAIT_ADDR);

    assign rvalid = rvalid_q;
    assign rdata = rdata_q;
    assign rresp = 2'b00; // OKAY
    assign arready = !rvalid_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_state <= WR_IDLE;
            addr_q <= '0;
            data_q <= '0;
            strb_q <= '0;
            rvalid_q <= 1'b0;
            rdata_q <= '0;
            for (int i = 0; i < 4; i++) begin
                regs[i] <= '0;
            end
        end else begin
            // Write channel FSM
            case (wr_state)
                WR_IDLE: begin
                    if (awvalid && wvalid) begin
                        addr_q <= awaddr;
                        data_q <= wdata;
                        strb_q <= wstrb;
                        wr_state <= WR_RESP;
                    end else if (awvalid) begin
                        addr_q <= awaddr;
                        wr_state <= WR_WAIT_DATA;
                    end else if (wvalid) begin
                        data_q <= wdata;
                        strb_q <= wstrb;
                        wr_state <= WR_WAIT_ADDR;
                    end
                end

                WR_WAIT_ADDR: begin
                    if (awvalid) begin
                        addr_q <= awaddr;
                        wr_state <= WR_RESP;
                    end
                end

                WR_WAIT_DATA: begin
                    if (wvalid) begin
                        data_q <= wdata;
                        strb_q <= wstrb;
                        wr_state <= WR_RESP;
                    end
                end

                WR_RESP: begin
                    if (bready) begin
                        wr_state <= WR_IDLE;
                    end
                end

                default: wr_state <= WR_IDLE;
            endcase

            // Commit the write when both address and data have been captured.
            if (wr_commit) begin
                for (int i = 0; i < 4; i++) begin
                    if (wr_strb_now[i]) begin
                        regs[wr_idx_now][8*i +: 8] <= wr_data_now[8*i +: 8];
                    end
                end
            end

            // Read channel: one outstanding read.
            if (rvalid_q && rready) begin
                rvalid_q <= 1'b0;
            end
            if (arvalid && arready) begin
                rdata_q <= regs[araddr[3:2]];
                rvalid_q <= 1'b1;
            end
        end
    end
endmodule
```

### 写通道 FSM

```
WR_IDLE ──(AW && W)──────────────► WR_RESP
   │  AW only                         ▲
   ├──────────────► WR_WAIT_DATA ─────┤ (W arrives)
   │  W only                          │
   └──────────────► WR_WAIT_ADDR ─────┘ (AW arrives)
WR_RESP ──(BREADY)──► WR_IDLE
```

四个状态的含义：

- `WR_IDLE`：等待地址和数据；两者同时到就直接进入响应；
- `WR_WAIT_ADDR`：数据先到，锁存 `wdata/wstrb`，等地址；
- `WR_WAIT_DATA`：地址先到，锁存 `awaddr`，等数据；
- `WR_RESP`：拉高 `bvalid`，等主机 `bready`。

### 读通道

读通道更简单：`arready = !rvalid_q`，收到读地址后锁存 `rdata_q` 并拉高 `rvalid_q`，直到 `rready` 握手完成。这个实现只允许一个 outstanding read，足够覆盖入门和大多数控制寄存器场景。

### 用 testbench 验证

Icarus 12.0 实测输出：

```text
write addr=00000000 data=11223344 strb=f bresp=0
write addr=00000004 data=aabbccdd strb=5 bresp=0
read  addr=00000000 data=11223344 rresp=0
read  addr=00000004 data=00bb00dd rresp=0
PASS: AXI4-Lite register file
```

重点看第二个写操作：

- 写地址 `0x04`，写入 `0xAABBCCDD`，`wstrb=4'b0101`；
- `0101` 表示字节 0 和字节 2 有效，字节 1 和字节 3 保持原值；
- 所以读回是 `0x00BB00DD`，不是 `0xAABBCCDD`。

如果 `wstrb` 没处理对，主机写部分字节时会破坏相邻字节，这是 AXI4-Lite 最常见的 bug 之一。

**关于 lint 警告**：Verilator 5.032 会对 `awaddr[31:4]`、`awaddr[1:0]` 等未使用地址位报 `UNUSEDSIGNAL`。这是因为我们只实现了 4 个寄存器，静默忽略高位和低位。真实 IP 应当检查地址范围，对非法地址返回 `DECERR`，而不是默默写到某个寄存器。

## AXI4-Stream：没有地址的数据流

AXI4-Stream 只有数据通道：

```
源端 ──► tvalid / tready / tdata / tlast / tkeep ──► 宿端
```

- `tvalid`/`tready`：和 Ch 3 一样的握手；
- `tdata`：数据；
- `tlast`：当前 beat 是帧的最后一个；
- `tkeep`：哪些字节有效（可选，按位宽决定）；
- 没有地址、没有突发长度、没有响应通道。

一个最小的 AXI4-Stream 寄存器切片：

```systemverilog
module axi_stream_reg #(
    parameter int WIDTH = 32
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic             s_tvalid,
    output logic             s_tready,
    input  logic [WIDTH-1:0] s_tdata,
    input  logic             s_tlast,
    output logic             m_tvalid,
    input  logic             m_tready,
    output logic [WIDTH-1:0] m_tdata,
    output logic             m_tlast
);
    logic             valid_q;
    logic [WIDTH-1:0] data_q;
    logic             last_q;

    assign s_tready = !valid_q || m_tready;
    assign m_tvalid = valid_q;
    assign m_tdata = data_q;
    assign m_tlast = last_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_q <= 1'b0;
            data_q <= '0;
            last_q <= 1'b0;
        end else if (s_tready) begin
            valid_q <= s_tvalid;
            if (s_tvalid) begin
                data_q <= s_tdata;
                last_q <= s_tlast;
            end
        end
    end
endmodule
```

核心就是：

- `s_tready = !valid_q || m_tready`：内部空，或者下游能接收，就能接收上游；
- `m_tvalid = valid_q`、`m_tdata = data_q`、`m_tlast = last_q`：输出保持到 `m_tready` 握手；
- 当 `s_tready=1` 时，采样输入；`s_tvalid=0` 时，`valid_q` 变 0，表示没有有效数据。

Icarus 实测输出：

```text
accepted: m_tvalid=1 m_tdata=a5a50001 m_tlast=0 s_tready=0
stalled: m_tvalid=1 m_tdata=a5a50001 s_tready=0
drain: m_tvalid=0 m_tdata=a5a50001 m_tlast=0
```

读法：

- 第一拍接收 `0xA5A50001`，内部寄存器满，`s_tready` 变 0；
- 下游 `m_tready=0`，数据保持，`s_tready` 保持 0；
- 下游释放后，数据被取走，`m_tvalid` 变 0。

这个寄存器切片是流水线、FIFO、GEMM 加速器数据通路的基础单元。Practice B 会用它把 2×2 GEMM 的输入/输出串起来。

## AXI4-Lite vs AXI4-Stream vs AXI4

| 特性 | AXI4-Lite | AXI4-Stream | AXI4（完整） |
|---|---|---|---|
| 地址 | 有 | 无 | 有 |
| 突发 | 无 | 不适用 | 支持 burst |
| 通道 | AW/W/B/AR/R | 单一数据流 | AW/W/B/AR/R |
| 典型用途 | 控制寄存器、状态 | 图像、DSP、加速器流 | DDR/DMA、高带宽存储 |
| 复杂度 | 低 | 低 | 高 |
| 本课位置 | Ch 4、Practice B 控制 | Ch 4、Practice B 数据 | Ch 6 DMA 概念 |

## 底层机制：为什么 AW 和 W 要独立？

AXI 允许写地址和写数据在不同周期到达，这样主设备可以先发地址、再准备数据，或者先准备数据、再发地址。从设备不能假设它们同时到达，否则会出现：

- 主机先发 W，从设备只等 AW，W 一直不握手；
- 主机先发 AW，从设备只等 W，AW 一直不握手；
- 两者都等对方，形成死锁。

我们的 FSM 用 `WR_WAIT_ADDR` 和 `WR_WAIT_DATA` 两个状态分别记住“已经收到了哪一半”，等另一半到达后再提交写操作。这就是协议状态机的典型做法：**把通道到达顺序显式建模，而不是假设顺序。**

## 对比与取舍：组合握手 vs 寄存切片

| 方案 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|
| 纯组合 valid/ready | 延迟低 | 组合路径长、容易形成环 | 小模块内部 |
| 单级寄存器切片 | 切断路径、支持反压 | 增加 1 拍 latency | AXI-Stream 流水线 |
| FIFO | 吸收突发和速度差 | 占用 BRAM/FF | 跨模块缓冲 |
| AXI4-Lite FSM | 协议完整、可读 | 状态多、面积稍大 | 控制寄存器 |

## 踩雷集锦

1. **假设 AW 和 W 同时到达**：主机可能先发任意一个；必须分别锁存并等待另一半。
2. **忘记 `wstrb`**：部分字节写会覆盖相邻字节；测试要专门覆盖 `0101`、`1010`、`0000` 等模式。
3. **`bvalid`/`rvalid` 不保持**：握手完成前就撤销 valid，违反 AXI 规则；必须保持到 `bready`/`rready`。
4. **`tlast` 位置错**：AXI4-Stream 的帧边界在 `tlast=1` 的 beat；GEMM/图像处理如果错位，下游会拼错帧。
5. **地址范围不检查**：只取 `addr[3:2]` 会静默别名；真实 IP 应检查高位并返回错误响应。
6. **`tkeep` 忽略**：窄传输或部分字节有效时，不检查 `tkeep` 会读到无效字节。

## 进阶：协议检查与形式验证

真实项目里，AXI 接口通常要配协议检查器（VIP/assertion）：

- `VALID` 拉高后，在 `READY` 握手前不能撤销；
- `VALID` 拉高后，`DATA`/`ADDR`/`STRB` 必须保持稳定；
- `BVALID`/`RVALID` 必须保持到对应 `READY`；
- 写响应必须在写数据握手后出现；
- 读数据不能在没有读地址的情况下出现。

这些性质很适合用 SVA 或形式验证检查。Ch 11 会用 Yosys 的等价性/SAT 做小规模形式验证；真实 AXI 项目可以接 SymbiYosys 或厂商 VIP。

## 动手练习

1. 给 `axi4_lite_regs` 增加地址范围检查：`awaddr[31:4] != 0` 时返回 `SLVERR`（`2'b10`），不写寄存器。
2. 把 `axi_stream_reg` 改成两级寄存器切片，写 testbench 验证连续 3 个 beat 和 `tlast`。
3. 给 AXI4-Lite 增加一个只读状态寄存器，读回当前写入次数。
4. 写一个随机 AXI4-Lite testbench：随机生成 AW/W 到达顺序、随机 `wstrb`，和软件模型对拍。

## 本章重点整理

- AXI4-Lite 是带地址的控制接口，核心是 AW/W/B/AR/R 五通道和 `wstrb`。
- AXI4-Stream 是无地址的数据流接口，核心是 `tvalid/tready/tdata/tlast/tkeep`。
- AW 和 W 可以独立到达；从设备必须用状态机处理任意顺序。
- `bvalid`/`rvalid` 必须保持到握手完成；`tlast` 标记帧边界。
- 控制面用 AXI4-Lite，数据面用 AXI4-Stream，是 FPGA 加速器最常见的组合。

## 自我检核

- [ ] 能画出 AXI4-Lite 的五个通道，并说出每个通道的握手信号。
- [ ] 能解释为什么 AW 和 W 要独立锁存，以及 `WR_WAIT_ADDR`/`WR_WAIT_DATA` 的作用。
- [ ] 能手算 `wstrb=4'b0101` 时 `0xAABBCCDD` 写入后的结果。
- [ ] 能解释 AXI4-Stream 的 `tlast` 和 `tkeep` 分别解决什么问题。
- [ ] 能说出至少三个 AXI 协议违例。

## 延伸阅读

- **[AMBA AXI and ACE Protocol Specification](https://developer.arm.com/documentation/ihi0022/latest/)** — Arm
  - **读哪里**：先看 AXI4-Lite 和 AXI4-Stream 的章节，再看 `Write transaction dependencies` 和 `Handshake`。
  - **能学到什么**：AW/W 独立到达、响应顺序、VALID/READY 保持规则的权威定义。
  - **和本章的关联**：本章的 AXI4-Lite FSM 和 AXI4-Stream 寄存器切片都遵循这份 spec。

- **[AXI4-Stream Protocol Specification](https://developer.arm.com/documentation/ihi0051/latest/)** — Arm
  - **读哪里**：`Handshake process`、`TLAST`、`TKEEP`、`TSTRB` 几节。
  - **能学到什么**：流接口的帧边界和字节有效规则。
  - **和本章的关联**：Practice B 的 GEMM 输入/输出都使用 AXI4-Stream。

- **[Xilinx AXI4-Lite Example Design](https://docs.amd.com/r/en-US/ug1037-vivado-axi-reference-guide)** — AMD/Xilinx
  - **读哪里**：AXI4-Lite slave 的寄存器映射和写通道状态机示例。
  - **能学到什么**：工业 IP 如何处理地址译码、`wstrb` 和响应。
  - **和本章的关联**：本章的寄存器文件是简化版；真实 IP 还要处理地址范围、错误响应和更多寄存器。

- **《Digital Design and Computer Architecture》（RISC-V Edition）** — Harris & Harris
  - **读哪里**：第 6 章存储器映射 I/O 和总线基础。
  - **能学到什么**：MMIO 和总线的基本概念。
  - **和本章的关联**：AXI4-Lite 就是 MMIO 在 SoC 里的标准形态。

下一章我们看时序收敛：为什么同一段逻辑在仿真里正确，在真实时钟下却可能跑不到目标频率。

→ [Ch 5 时序收敛：关键路径、约束与综合实现报告](./05-timing-closure-and-reports.md)
