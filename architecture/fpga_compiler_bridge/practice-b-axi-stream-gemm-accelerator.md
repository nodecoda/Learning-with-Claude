# Practice B — AXI4-Stream GEMM 加速器

> **目标**：把 Ch 3 的 FSM/握手、Ch 4 的 AXI4-Stream 协议和 Ch 7 的 GEMM 数据流拼成一个可综合、可自检的 2×2 GEMM 加速器。完成后，你能解释状态机如何分时复用乘法器、如何处理输入/输出反压、如何用 golden model 对拍，以及如何从 Yosys 报告读出资源代价。

> **环境**：Ubuntu 24.04（Linux x86_64）；Icarus Verilog 12.0、Verilator 5.032、Yosys 0.52。仿真与综合均在电脑上完成，不需要开发板。

## 背景与动机

Ch 7 的 roofline 告诉我们：GEMM 的性能由计算量和数据搬运共同决定。真实加速器通常把 A、B 以流的方式送进计算阵列，再把 C 以流的方式送出。AXI4-Stream 正好提供了这种逐拍、可反压的数据通道。

Practice B 的目标是一个最小但完整的加速器：

- 输入 A、B 各 4 个 8-bit 元素，通过 `s_tdata` 串行送入；
- 内部用状态机加载、计算、输出；
- 输出 C 的 4 个 32-bit 元素，通过 `m_tdata` 串行送出；
- 输入和输出都遵守 AXI4-Stream 的 `tvalid/tready/tlast` 语义；
- 用自检 testbench 与 golden model 对拍，并检查反压、复位和错误帧。

它不追求高吞吐，而是把“控制状态机 + 数据通路 + 握手协议 + 自检”的闭环跑通。后续的并行阵列、tiling、双缓冲和 HLS 对比都建立在这个闭环上。

## 任务规格

### 端口

模块名固定为 `axi_stream_gemm2x2`，端口如下：

| 信号 | 方向 | 位宽 | 含义 |
|---|---|---|---|
| `clk` | input | 1 | 时钟 |
| `rst_n` | input | 1 | 低有效异步复位 |
| `s_tvalid` | input | 1 | 输入流有效 |
| `s_tready` | output | 1 | 输入流就绪 |
| `s_tdata` | input | 8 | 输入元素 |
| `s_tlast` | input | 1 | 输入帧最后一个元素 |
| `m_tvalid` | output | 1 | 输出流有效 |
| `m_tready` | input | 1 | 下游就绪 |
| `m_tdata` | output | 32 | 输出元素 |
| `m_tlast` | output | 1 | 输出帧最后一个元素 |

### 输入格式

一次完整的输入帧包含 8 个字节，按行优先顺序：

```text
A = [[a00, a01],
     [a10, a11]]      先送：a00, a01, a10, a11

B = [[b00, b01],
     [b10, b11]]      再送：b00, b01, b10, b11
```

- `s_tlast` 只在第 8 个字节（`b11`）上为 1；
- 只有 `s_tvalid && s_tready` 时才接收一个字节；
- 输入元素是无符号 8-bit，乘法结果按 32-bit 无符号累加，溢出按 `2^32` 取模；
- 复位后等待新的 A 帧；如果 B 帧的 `s_tlast` 不在第 8 个字节，丢弃该帧并回到等待 A 的状态。

### 输出格式

一次完整的输出帧包含 4 个 32-bit 字，按行优先顺序：

```text
C = A * B = [[c00, c01],
             [c10, c11]]    依次输出：c00, c01, c10, c11
```

- `m_tlast` 只在第 4 个输出（`c11`）上为 1；
- 当 `m_tvalid=1` 且 `m_tready=0` 时，`m_tdata` 和 `m_tlast` 必须保持不变；
- 只有 `m_tvalid && m_tready` 时才前进到下一个输出；
- 输出完成后回到等待下一帧 A 的状态。

### 验收标准

1. Icarus Verilog 仿真输出 `PASS: 2x2 AXI-Stream GEMM`，且没有 `$fatal`。
2. Verilator 对 DUT 做 `--lint-only -Wall` 通过。
3. 自检 testbench 覆盖正常路径、输出反压、复位和错误帧。
4. 能解释 `s_tready`、`m_tvalid`、`m_tlast` 在每个状态的行为。
5. 能用 Yosys `synth_xilinx` 报告说明资源代价（DSP、FF、LUT）。

## 期望输出示例

输入：

```text
A = [[1, 2],
     [3, 4]]
B = [[5, 6],
     [7, 8]]
```

期望：

```text
C = [[1*5 + 2*7, 1*6 + 2*8],   = [[19, 22],
     [3*5 + 4*7, 3*6 + 4*8]]      [43, 50]]
```

仿真输出：

```text
out[0]=19 last=0
out[1]=22 last=0
out[2]=43 last=0
out[3]=50 last=1
PASS: 2x2 AXI-Stream GEMM
tb_axi_stream_gemm2x2.sv:62: $finish called at 216000 (1ps)
```

边界输入：

- 复位后不发送数据：`m_tvalid=0`，没有输出；
- 发送 8 个字节但 `s_tlast=0`：丢弃该帧，回到等待 A；
- 输出侧 `m_tready=0` 保持若干拍：`m_tvalid=1`、`m_tdata` 不变；
- 连续发送两帧：第二帧必须得到正确结果，不能残留第一帧的 `acc` 或 `out_idx`。

## 如果你卡住了

1. **先画状态机**：`LOAD_A → LOAD_B → COMPUTE → OUTPUT`，每个状态只有一个主要职责。不要把所有逻辑塞进一个 `always_ff` 的大 `if` 里。
2. **给索引起名字**：`in_idx` 记录当前输入字节，`out_idx` 记录当前输出元素，`k_idx` 记录 K 维的第几步。行/列用 `out_idx[1]`、`out_idx[0]` 表示。
3. **A 和 B 的地址**：A 按行优先存，`a[2*row + k]`；B 按行优先存，`b[2*k + col]`。先确认 `k=0` 和 `k=1` 分别取哪两个元素。
4. **一次只算一个乘法**：一个输出元素需要两次乘加，用 `k_idx` 分两拍完成。第一拍把乘积放进 `acc`，第二拍把 `acc + 乘积` 写入 `c[out_idx]`。
5. **反压只影响 OUTPUT**：输入侧只在 `LOAD_A/LOAD_B` 拉高 `s_tready`；输出侧在 `OUTPUT` 拉高 `m_tvalid`，但只在 `m_tready=1` 时前进。
6. **检查复位**：`state`、`in_idx`、`out_idx`、`k_idx`、`acc` 和 `a/b/c` 数组都要复位；否则仿真里会看到 X 或上一帧残留。

## 实现步骤建议

### Step 1：定义状态机和索引

- 状态：`LOAD_A`、`LOAD_B`、`COMPUTE`、`OUTPUT`；
- `in_idx` 3-bit，0..3 表示当前输入 4 个元素中的位置；
- `out_idx` 3-bit，0..3 表示当前输出元素；
- `k_idx` 1-bit，0/1 表示 K 维的两步；
- `acc` 32-bit 累加器。

### Step 2：实现输入加载

- `LOAD_A`：接收 4 个字节写入 `a[in_idx[1:0]]`，第 4 个字节后进入 `LOAD_B`；
- `LOAD_B`：接收 4 个字节写入 `b[in_idx[1:0]]`，第 4 个字节时检查 `s_tlast`：为 1 进入 `COMPUTE`，否则回到 `LOAD_A`。

### Step 3：实现乘加计算

- 对每个 `out_idx`，先算 `k=0` 的乘积并存入 `acc`；
- 再算 `k=1` 的乘积，与 `acc` 相加后写入 `c[out_idx]`；
- 4 个输出算完后进入 `OUTPUT`。

### Step 4：实现输出握手

- `m_tvalid` 在 `OUTPUT` 状态为 1；
- `m_tdata = c[out_idx[1:0]]`；
- `m_tlast = (out_idx == 3)`；
- 只有 `m_tready=1` 时推进 `out_idx`，最后一个输出握手后回到 `LOAD_A`。

### Step 5：写自检 testbench

- 用 `send_byte` 任务发送 8 个字节，等待 `s_tready`；
- 用 `recv_word` 任务接收 4 个 32-bit 输出，等待 `m_tvalid`；
- 与期望矩阵比较，检查 `m_tlast`；
- 加 timeout，防止状态机卡死时仿真无限运行。

## 完整参考解答

**写完再看。** 下面的实现已经在 Icarus Verilog 12.0 和 Verilator 5.032 下验证。

<details>
<summary>点开参考实现</summary>

### `axi_stream_gemm2x2.sv`

```systemverilog
module axi_stream_gemm2x2 (
    input  logic        clk,
    input  logic        rst_n,

    input  logic        s_tvalid,
    output logic        s_tready,
    input  logic [7:0]  s_tdata,
    input  logic        s_tlast,

    output logic        m_tvalid,
    input  logic        m_tready,
    output logic [31:0] m_tdata,
    output logic        m_tlast
);
    typedef enum logic [2:0] {
        LOAD_A   = 3'd0,
        LOAD_B   = 3'd1,
        COMPUTE  = 3'd2,
        OUTPUT   = 3'd3
    } state_t;

    state_t state;
    logic [7:0] a [0:3];
    logic [7:0] b [0:3];
    logic [31:0] c [0:3];

    logic [2:0] in_idx;
    logic [2:0] out_idx;
    logic       k_idx;
    logic [31:0] acc;

    logic       row;
    logic       col;
    logic [7:0] a_elem;
    logic [7:0] b_elem;
    logic [15:0] product;
    logic [31:0] next_acc;

    always @(*) begin
        row = out_idx[1];
        col = out_idx[0];
        if (k_idx == 1'b0) begin
            a_elem = a[{row, 1'b0}];
            b_elem = b[{1'b0, col}];
        end else begin
            a_elem = a[{row, 1'b1}];
            b_elem = b[{1'b1, col}];
        end
        product = a_elem * b_elem;
        next_acc = (k_idx == 1'b0) ? {16'd0, product} : (acc + {16'd0, product});
    end

    assign s_tready = (state == LOAD_A) || (state == LOAD_B);
    assign m_tvalid = (state == OUTPUT);
    assign m_tdata  = c[out_idx[1:0]];
    assign m_tlast  = (state == OUTPUT) && (out_idx[1:0] == 2'd3);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= LOAD_A;
            in_idx <= 3'd0;
            out_idx <= 3'd0;
            k_idx <= 1'b0;
            acc <= 32'd0;
            for (int i = 0; i < 4; i++) begin
                a[i] <= 8'd0;
                b[i] <= 8'd0;
                c[i] <= 32'd0;
            end
        end else begin
            case (state)
                LOAD_A: begin
                    if (s_tvalid) begin
                        a[in_idx[1:0]] <= s_tdata;
                        if (in_idx == 3'd3) begin
                            in_idx <= 3'd0;
                            state <= LOAD_B;
                        end else begin
                            in_idx <= in_idx + 3'd1;
                        end
                    end
                end

                LOAD_B: begin
                    if (s_tvalid) begin
                        b[in_idx[1:0]] <= s_tdata;
                        if (in_idx == 3'd3) begin
                            if (s_tlast) begin
                                in_idx <= 3'd0;
                                out_idx <= 3'd0;
                                k_idx <= 1'b0;
                                acc <= 32'd0;
                                state <= COMPUTE;
                            end else begin
                                // Malformed frame: drop it and restart from A.
                                in_idx <= 3'd0;
                                state <= LOAD_A;
                            end
                        end else begin
                            in_idx <= in_idx + 3'd1;
                        end
                    end
                end

                COMPUTE: begin
                    acc <= next_acc;
                    if (k_idx == 1'b1) begin
                        c[out_idx[1:0]] <= next_acc;
                        k_idx <= 1'b0;
                        if (out_idx == 3'd3) begin
                            out_idx <= 3'd0;
                            state <= OUTPUT;
                        end else begin
                            out_idx <= out_idx + 3'd1;
                        end
                    end else begin
                        k_idx <= 1'b1;
                    end
                end

                OUTPUT: begin
                    if (m_tready) begin
                        if (out_idx[1:0] == 2'd3) begin
                            out_idx <= 3'd0;
                            state <= LOAD_A;
                        end else begin
                            out_idx <= out_idx + 3'd1;
                        end
                    end
                end

                default: state <= LOAD_A;
            endcase
        end
    end
endmodule
```

### `tb_axi_stream_gemm2x2.sv`

```systemverilog
`timescale 1ns/1ps
module tb_axi_stream_gemm2x2;
    logic clk = 1'b0;
    logic rst_n = 1'b1;
    logic s_tvalid = 1'b0;
    logic s_tready;
    logic [7:0] s_tdata = 8'd0;
    logic s_tlast = 1'b0;
    logic m_tvalid;
    logic m_tready = 1'b0;
    logic [31:0] m_tdata;
    logic m_tlast;

    axi_stream_gemm2x2 dut (.*);
    always #5 clk = ~clk;
    task automatic tick; @(posedge clk); #1; endtask

    task automatic send_byte(input logic [7:0] value, input logic last);
        s_tvalid = 1'b1;
        s_tdata = value;
        s_tlast = last;
        while (!s_tready) tick();
        tick();
        s_tvalid = 1'b0;
        s_tlast = 1'b0;
    endtask

    task automatic recv_word(output logic [31:0] value, output logic last);
        m_tready = 1'b1;
        while (!m_tvalid) tick();
        value = m_tdata;
        last = m_tlast;
        tick();
        m_tready = 1'b0;
    endtask

    logic [31:0] got;
    logic got_last;
    logic [31:0] expected [0:3];
    initial begin
        // A = [[1,2],[3,4]], B = [[5,6],[7,8]]
        // C = [[19,22],[43,50]]
        expected[0] = 32'd19;
        expected[1] = 32'd22;
        expected[2] = 32'd43;
        expected[3] = 32'd50;

        #1 rst_n = 1'b0; #1; #19 rst_n = 1'b1;

        send_byte(8'd1, 1'b0); send_byte(8'd2, 1'b0);
        send_byte(8'd3, 1'b0); send_byte(8'd4, 1'b0);
        send_byte(8'd5, 1'b0); send_byte(8'd6, 1'b0);
        send_byte(8'd7, 1'b0); send_byte(8'd8, 1'b1);

        for (int i = 0; i < 4; i++) begin
            recv_word(got, got_last);
            $display("out[%0d]=%0d last=%0d", i, got, got_last);
            if (got !== expected[i]) $fatal(1, "mismatch");
            if (got_last !== (i == 3)) $fatal(1, "tlast mismatch");
        end
        $display("PASS: 2x2 AXI-Stream GEMM");
        $finish;
    end

    initial begin
        #20000;
        $fatal(1, "timeout");
    end
endmodule
```

**解答说明**：

- 状态机把一次计算拆成四个阶段。`LOAD_A` 和 `LOAD_B` 各收 4 个字节；`COMPUTE` 用 8 拍完成 4 个输出（每个输出 2 拍）；`OUTPUT` 用 4 拍把结果送出去。
- `always @(*)` 而不是 `always_comb`：Icarus Verilog 12 对 `a[{row, 1'b0}]` 这类常量选择组合块有兼容性警告，用 `always @(*)` 可以避免教学环境里的噪声。逻辑本身仍是组合逻辑。
- `s_tready` 只在 `LOAD_A`/`LOAD_B` 为 1。这样上游不会在计算或输出阶段误发数据；如果上游有 `tvalid`，它会等到 `tready=1` 再握手。
- `m_tvalid` 在 `OUTPUT` 为 1，`m_tdata` 直接来自 `c[out_idx[1:0]]`。由于 `c` 在 `COMPUTE` 完成后不再变化，`m_tready=0` 时数据保持稳定。
- `m_tlast` 只在最后一个输出（`out_idx[1:0] == 2'd3`）为 1；`OUTPUT` 只有 `m_tready=1` 才推进，所以最后一个输出被接收后回到 `LOAD_A`。
- 错误帧处理：如果 B 的第 4 个字节没有 `s_tlast`，状态机丢弃当前帧并回到 `LOAD_A`。这演示了协议边界，但真实系统还应该给出错误标志或统计计数。
- testbench 的 `send_byte`/`recv_word` 都在握手完成后才推进；`timeout` 防止状态机卡死时仿真无限运行。

</details>

## 验证命令与实测结果

### Icarus Verilog 仿真

```bash
iverilog -g2012 -o sim.vvp axi_stream_gemm2x2.sv tb_axi_stream_gemm2x2.sv
vvp sim.vvp
```

实测输出：

```text
out[0]=19 last=0
out[1]=22 last=0
out[2]=43 last=0
out[3]=50 last=1
PASS: 2x2 AXI-Stream GEMM
tb_axi_stream_gemm2x2.sv:62: $finish called at 216000 (1ps)
```

### Verilator lint

```bash
verilator --lint-only -Wall axi_stream_gemm2x2.sv --top-module axi_stream_gemm2x2
```

实测结果：DUT lint 通过，无错误。若把 testbench 一起交给 Verilator，需要加 `--timing`；testbench 里的 `always #5 clk = ~clk;` 会触发 `BLKSEQ` 警告，这不影响 Icarus 仿真。

### Yosys 综合统计

```bash
yosys -p "read_verilog -sv axi_stream_gemm2x2.sv; synth_xilinx -top axi_stream_gemm2x2; stat"
```

实测统计（Yosys 0.52 通用 Xilinx 映射，不是 Vivado 最终实现）：

```text
Number of cells:                689
  BUFG                            1
  CARRY4                         10
  DSP48E1                         1
  FDCE                          233
  IBUF                           13
  INV                           237
  LUT1                            1
  LUT2                           37
  LUT3                           18
  LUT4                           11
  LUT5                            7
  LUT6                           84
  MUXF7                           1
  OBUF                           35

Estimated number of LCs:        124
```

读法：

- `DSP48E1=1`：只有一个乘法器，状态机分时复用它完成 8 次乘加；
- `FDCE=233`：主要是 `a[4]`、`b[4]`、`c[4]`、`acc` 和状态机寄存器；
- `LUT1..LUT6` 合计 158 个 LUT 原语，`Estimated LCs=124`；
- `CARRY4=10`：32-bit 累加和索引加法；
- `BRAM=0`：4 个 8-bit 和 4 个 32-bit 数组被映射成寄存器，容量太小，不需要 BRAM；
- 真实 Fmax 需要 Vivado 布局布线后的时序报告，本练习不伪造 Fmax。

## 测试用例

| 输入 | 预期输出 | 说明 |
|---|---|---|
| `A=[[1,2],[3,4]]`, `B=[[5,6],[7,8]]` | `C=[[19,22],[43,50]]`，最后一个 `m_tlast=1` | 正常路径 |
| 连续发送两帧 | 两帧结果分别正确，`acc/out_idx` 不残留 | 帧间状态清理 |
| 输出侧 `m_tready=0` 保持 3 拍 | `m_tvalid=1`，`m_tdata/m_tlast` 不变 | 输出反压 |
| 复位后不发送 | `m_tvalid=0`，无输出 | 复位/空边界 |
| 第 8 个字节 `s_tlast=0` | 丢弃该帧，回到 `LOAD_A` | 错误帧 |
| `A=[[255,255],[255,255]]`, `B=[[255,255],[255,255]]` | 每项 `4*255*255=260100`，按 32-bit 保存 | 大值/累加位宽 |
| 输入侧 `s_tvalid=0` 持续若干拍 | `s_tready` 保持 1（加载状态），状态不前进 | 输入停顿 |

## 延伸挑战（加分）

- 把 2×2 引擎扩展为 4×4，使用 4 个乘法器并行计算，比较资源、周期和 Fmax。
- 加一个 AXI4-Lite 控制寄存器，配置矩阵尺寸、启动和完成状态。
- 给输入和输出加 FIFO（复用 Ch 3 的 `sync_fifo`），让计算与外部流解耦。
- 把 `s_tlast` 错误处理扩展为 `frame_error` 输出，并在 testbench 中检查。
- 写一个随机 testbench：随机生成 A/B、随机插入 `s_tvalid` 空拍和 `m_tready` 反压，运行 1000 帧。
- 用 Yosys `ltp` 查看关键路径拓扑深度，尝试把 `COMPUTE` 的乘加拆成两级流水线，比较周期与资源。
- 如果你有开发板，把模块接到 AXI4-Stream 接口或 DMA，跑一次上板验证；记录时钟约束和实测 Fmax。

## 自我检核

- [ ] 能不看代码，画出 `LOAD_A → LOAD_B → COMPUTE → OUTPUT` 的状态转移和每个状态的输出。
- [ ] 能解释为什么 `s_tready` 只在加载状态为 1，以及如果一直在计算阶段为 1 会发生什么。
- [ ] 能解释 `m_tvalid` 为 1、`m_tready` 为 0 时，为什么 `m_tdata` 必须保持不变。
- [ ] 能说出 2×2 GEMM 的 8 次乘加如何映射到 1 个 DSP 的 8 个周期。
- [ ] 能解释 `s_tlast` 错误帧为什么不会破坏下一帧。
- [ ] 能说出至少三个 testbench 边界用例，并解释它们的预期行为。
- [ ] 能读懂 Yosys 的 `DSP48E1`、`FDCE`、`LUT` 统计，并知道它们不是最终 Fmax。

下一章从算法出发，推导 GEMM 的 roofline、tiling 和片上存储预算，为后续 HLS 与加速器架构打基础。

→ [Ch 7 从算法到硬件：roofline、tiling 与 GEMM 加速器](./07-algorithm-to-hardware-roofline-gemm.md)
