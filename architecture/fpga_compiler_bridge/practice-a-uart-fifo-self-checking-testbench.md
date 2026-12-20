# Practice A — UART + FIFO + 自检 testbench

> **目标**：把 Ch 2–3 的组合/时序逻辑、FSM、valid/ready 和 FIFO 拼成一个完整系统：字节从输入 FIFO 进入 UART TX，经 loopback 到 UART RX，再进入输出 FIFO，由 testbench 逐字节对拍。完成后你能独立写出“有反压、有边界、有自检”的硬件模块，而不是只会写单点逻辑。

## 背景与动机

UART 是最常见的低速串行接口之一：空闲为高电平，起始位为低，8 个数据位 LSB first，停止位为高。它足够小，可以在一门入门课里完整实现；又足够真实，能暴露 FSM、位时序、FIFO、反压和 testbench 的典型问题。

真实项目里，UART 通常不是孤立的：它前面有 FIFO 吸收主机突发，后面有 FIFO 缓冲接收数据，中间可能有 CDC、校验、协议解析。本练习先把最小闭环跑通：**输入 FIFO → UART TX → loopback → UART RX → 输出 FIFO**。

## 任务规格

实现一个模块 `uart_fifo_loopback`，参数 `CLKS_PER_BIT` 表示每个 UART bit 占多少个时钟周期（本练习用 8，缩短仿真时间；真实项目常见 868/16 等）。

接口：

| 信号 | 方向 | 说明 |
|---|---|---|
| `clk` | 输入 | 系统时钟 |
| `rst_n` | 输入 | 异步低有效复位 |
| `in_valid` | 输入 | 输入字节有效 |
| `in_ready` | 输出 | 输入 FIFO 可接收 |
| `in_data[7:0]` | 输入 | 待发送字节 |
| `out_valid` | 输出 | 输出 FIFO 有数据 |
| `out_ready` | 输入 | 下游可接收 |
| `out_data[7:0]` | 输出 | 接收到的字节 |

约束：

- UART TX 与 RX 的位时序必须一致；TX 空闲为 1，起始位 0，8 数据位 LSB first，停止位 1。
- 输入和输出各有一个深度 4 的同步 FIFO；FIFO 满时不能覆盖，空时不能读出无效数据。
- 输出必须保持到 `out_valid && out_ready` 握手完成。
- `CLKS_PER_BIT` 必须可参数化；仿真用 8，不要求综合出特定 baud rate。
- 不能依赖 `#delay` 实现 UART 时序；必须用时钟计数。

验收标准：

1. 连续发送 4 个字节 `0x41 0x42 0x43 0x44`，输出顺序一致；
2. 满/空边界不破坏 FIFO 状态；
3. testbench 使用 golden model 或期望数组，而不是只看“有输出”；
4. 代码能在 Icarus 和 Verilator lint 下通过。

## 期望输出示例

正常路径：

```text
recv: 41
recv: 42
recv: 43
recv: 44
PASS: UART + FIFO loopback
```

边界与失败路径（你应当主动测试）：

```text
输入：连续 push 5 个字节，FIFO 深度 4
预期：前 4 个被接收，第 5 个在 in_ready=0 时等待；下游释放后不丢数据

输入：UART RX 在 stop bit 处采样到 0
预期：不产生 valid，丢弃该字节并回到 IDLE
```

## 如果你卡住了

1. **先不要写 FIFO**：先把 UART TX 的 `start/busy/tx` 和 UART RX 的 `valid/data` 跑通，用一个简单 loopback testbench 看一个字节。
2. **把 bit 计数和状态分开**：`state` 只表示 IDLE/START/DATA/STOP，`clk_cnt` 负责数每个 bit 内的时钟周期。不要把“第几个 bit”和“bit 内第几个时钟”混在一个计数器里。
3. **RX 采样点在 bit 中间**：检测到起始位下降沿后，先等半个 bit，确认起始位仍为 0，再每隔一个完整 bit 采样数据位。
4. **先测单字节，再测 FIFO**：如果 4 个字节一起发失败，先用 1 个字节定位是 UART 还是 FIFO；再用 4 个字节测反压。
5. **不要把 `CLKS_PER_BIT` 写成魔法数 8**：用参数和 `$clog2` 计算计数器宽度，否则换 baud rate 就会溢出。

## 实现步骤建议

### Step 1：实现 UART TX

- 状态：IDLE → START → DATA（8 位）→ STOP → IDLE。
- IDLE 时 `tx=1`；收到 `start` 后拉低 `tx` 一个 bit 时间。
- DATA 阶段 LSB first 输出 `data_q[bit_idx]`。
- STOP 阶段 `tx=1`，结束后 `busy=0`。

### Step 2：实现 UART RX

- 用两级触发器同步 `rx`，再做下降沿检测。
- 检测到起始位后等待半个 bit，确认 `rx` 仍为 0。
- 每个完整 bit 采样一次，8 位后检查停止位；停止位为 1 才产生 `valid`。

### Step 3：复用 Ch 3 的同步 FIFO

- 输入 FIFO：`in_valid && in_ready` 时 push。
- 输出 FIFO：`rx_valid` 时 push，`out_valid && out_ready` 时 pop。
- 满时写、空时读都要被保护。

### Step 4：把 UART TX/RX 和 FIFO 拼成 loopback

- 当输入 FIFO 非空且 TX 不忙时，发出 `tx_start`，同时 pop 输入 FIFO。
- TX 的 `tx` 直接接到 RX 的 `rx`，形成 loopback。
- RX 的 `valid/data` 写入输出 FIFO。

### Step 5：写自检 testbench

- 先复位，再连续发送 4 个字节。
- 用期望数组逐字节比较输出；不一致立即 `$fatal`。
- 加 timeout，防止握手死锁导致仿真挂死。

## 完整参考解答

**写完后自己先实现一遍再看**。下面代码在 Icarus 12.0 实测通过，Verilator 5.032 `-Wall` lint 通过。

<details>
<summary>点开参考实现</summary>

### `sync_fifo.sv`

```systemverilog
module sync_fifo #(
    parameter int WIDTH = 8,
    parameter int DEPTH = 4
) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       push,
    input  logic [WIDTH-1:0] din,
    input  logic       pop,
    output logic [WIDTH-1:0] dout,
    output logic       full,
    output logic       empty,
    output logic [$clog2(DEPTH+1)-1:0] count
);
    localparam int PTR_W = (DEPTH <= 1) ? 1 : $clog2(DEPTH);
    localparam int CNT_W = $clog2(DEPTH + 1);
    localparam logic [CNT_W-1:0] DEPTH_COUNT = CNT_W'(DEPTH);

    logic [WIDTH-1:0] mem [0:DEPTH-1];
    logic [PTR_W-1:0] wr_ptr;
    logic [PTR_W-1:0] rd_ptr;

    assign full = (count == DEPTH_COUNT);
    assign empty = (count == '0);
    assign dout = mem[rd_ptr];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr <= '0;
            rd_ptr <= '0;
            count <= '0;
        end else begin
            logic do_push;
            logic do_pop;
            do_push = push && !full;
            do_pop = pop && !empty;

            if (do_push) begin
                mem[wr_ptr] <= din;
                wr_ptr <= wr_ptr + 1'b1;
            end
            if (do_pop) begin
                rd_ptr <= rd_ptr + 1'b1;
            end

            case ({do_push, do_pop})
                2'b10: count <= count + 1'b1;
                2'b01: count <= count - 1'b1;
                default: count <= count;
            endcase
        end
    end
endmodule
```

### `uart_tx.sv`

```systemverilog
module uart_tx #(
    parameter int CLKS_PER_BIT = 8
) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       start,
    input  logic [7:0] data,
    output logic       busy,
    output logic       tx
);
    localparam int CNT_W = $clog2(CLKS_PER_BIT);
    localparam logic [CNT_W-1:0] BIT_LAST = CNT_W'(CLKS_PER_BIT - 1);

    typedef enum logic [1:0] {IDLE, START, DATA, STOP} state_t;
    state_t state;
    logic [CNT_W-1:0] clk_cnt;
    logic [2:0] bit_idx;
    logic [7:0] data_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            clk_cnt <= '0;
            bit_idx <= 3'd0;
            data_q <= 8'd0;
            busy <= 1'b0;
            tx <= 1'b1;
        end else begin
            case (state)
                IDLE: begin
                    tx <= 1'b1;
                    if (start) begin
                        data_q <= data;
                        busy <= 1'b1;
                        tx <= 1'b0;
                        clk_cnt <= '0;
                        state <= START;
                    end else begin
                        busy <= 1'b0;
                    end
                end

                START: begin
                    if (clk_cnt == BIT_LAST) begin
                        clk_cnt <= '0;
                        bit_idx <= 3'd0;
                        tx <= data_q[0];
                        state <= DATA;
                    end else begin
                        clk_cnt <= clk_cnt + 1'b1;
                    end
                end

                DATA: begin
                    if (clk_cnt == BIT_LAST) begin
                        clk_cnt <= '0;
                        if (bit_idx == 3'd7) begin
                            tx <= 1'b1;
                            state <= STOP;
                        end else begin
                            bit_idx <= bit_idx + 1'b1;
                            tx <= data_q[bit_idx + 1'b1];
                        end
                    end else begin
                        clk_cnt <= clk_cnt + 1'b1;
                    end
                end

                STOP: begin
                    if (clk_cnt == BIT_LAST) begin
                        clk_cnt <= '0;
                        busy <= 1'b0;
                        tx <= 1'b1;
                        state <= IDLE;
                    end else begin
                        clk_cnt <= clk_cnt + 1'b1;
                    end
                end

                default: begin
                    state <= IDLE;
                    busy <= 1'b0;
                    tx <= 1'b1;
                end
            endcase
        end
    end
endmodule
```

### `uart_rx.sv`

```systemverilog
module uart_rx #(
    parameter int CLKS_PER_BIT = 8
) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       rx,
    output logic [7:0] data,
    output logic       valid
);
    localparam int CNT_W = $clog2(CLKS_PER_BIT);
    localparam logic [CNT_W-1:0] BIT_LAST = CNT_W'(CLKS_PER_BIT - 1);
    localparam int HALF = (CLKS_PER_BIT / 2 > 0) ? (CLKS_PER_BIT / 2) : 1;
    localparam logic [CNT_W-1:0] HALF_LAST = CNT_W'(HALF - 1);

    typedef enum logic [1:0] {IDLE, START, DATA, STOP} state_t;
    state_t state;
    logic [CNT_W-1:0] clk_cnt;
    logic [2:0] bit_idx;
    logic [7:0] data_q;
    logic rx_sync1;
    logic rx_sync2;
    logic rx_prev;
    logic start_edge;

    assign start_edge = rx_prev && !rx_sync2;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_sync1 <= 1'b1;
            rx_sync2 <= 1'b1;
            rx_prev <= 1'b1;
        end else begin
            rx_sync1 <= rx;
            rx_sync2 <= rx_sync1;
            rx_prev <= rx_sync2;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            clk_cnt <= '0;
            bit_idx <= 3'd0;
            data_q <= 8'd0;
            data <= 8'd0;
            valid <= 1'b0;
        end else begin
            valid <= 1'b0;
            case (state)
                IDLE: begin
                    if (start_edge) begin
                        clk_cnt <= '0;
                        state <= START;
                    end
                end

                START: begin
                    if (clk_cnt == HALF_LAST) begin
                        clk_cnt <= '0;
                        if (!rx_sync2) begin
                            bit_idx <= 3'd0;
                            state <= DATA;
                        end else begin
                            state <= IDLE;
                        end
                    end else begin
                        clk_cnt <= clk_cnt + 1'b1;
                    end
                end

                DATA: begin
                    if (clk_cnt == BIT_LAST) begin
                        clk_cnt <= '0;
                        data_q[bit_idx] <= rx_sync2;
                        if (bit_idx == 3'd7) begin
                            state <= STOP;
                        end else begin
                            bit_idx <= bit_idx + 1'b1;
                        end
                    end else begin
                        clk_cnt <= clk_cnt + 1'b1;
                    end
                end

                STOP: begin
                    if (clk_cnt == BIT_LAST) begin
                        clk_cnt <= '0;
                        if (rx_sync2) begin
                            data <= data_q;
                            valid <= 1'b1;
                        end
                        state <= IDLE;
                    end else begin
                        clk_cnt <= clk_cnt + 1'b1;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end
endmodule
```

### `uart_fifo_loopback.sv`

```systemverilog
module uart_fifo_loopback #(
    parameter int CLKS_PER_BIT = 8
) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       in_valid,
    output logic       in_ready,
    input  logic [7:0] in_data,
    output logic       out_valid,
    input  logic       out_ready,
    output logic [7:0] out_data
);
    logic       in_push;
    logic       in_pop;
    logic [7:0] in_dout;
    logic       in_full;
    logic       in_empty;

    logic       tx_start;
    logic       tx_busy;
    logic       tx_line;

    logic [7:0] rx_data;
    logic       rx_valid;

    logic       out_push;
    logic       out_pop;
    logic [7:0] out_dout;
    logic       out_empty;

    // Count/full outputs are useful for debug; this top does not consume them.
    /* verilator lint_off UNUSEDSIGNAL */
    logic [$clog2(5)-1:0] in_count;
    logic       out_full;
    logic [$clog2(5)-1:0] out_count;
    /* verilator lint_on UNUSEDSIGNAL */

    assign in_ready = !in_full;
    assign in_push = in_valid && in_ready;
    assign tx_start = !in_empty && !tx_busy;
    assign in_pop = tx_start;

    assign out_push = rx_valid;
    assign out_valid = !out_empty;
    assign out_data = out_dout;
    assign out_pop = out_valid && out_ready;

    sync_fifo #(.WIDTH(8), .DEPTH(4)) u_in_fifo (
        .clk(clk), .rst_n(rst_n),
        .push(in_push), .din(in_data),
        .pop(in_pop), .dout(in_dout),
        .full(in_full), .empty(in_empty), .count(in_count)
    );

    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk(clk), .rst_n(rst_n),
        .start(tx_start), .data(in_dout),
        .busy(tx_busy), .tx(tx_line)
    );

    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk(clk), .rst_n(rst_n),
        .rx(tx_line), .data(rx_data), .valid(rx_valid)
    );

    sync_fifo #(.WIDTH(8), .DEPTH(4)) u_out_fifo (
        .clk(clk), .rst_n(rst_n),
        .push(out_push), .din(rx_data),
        .pop(out_pop), .dout(out_dout),
        .full(out_full), .empty(out_empty), .count(out_count)
    );
endmodule
```

### `tb_uart_fifo_loopback.sv`

```systemverilog
`timescale 1ns/1ps
module tb_uart_fifo_loopback;
    logic clk = 1'b0;
    logic rst_n = 1'b1;
    logic in_valid = 1'b0;
    logic in_ready;
    logic [7:0] in_data = 8'd0;
    logic out_valid;
    logic out_ready = 1'b0;
    logic [7:0] out_data;

    uart_fifo_loopback #(.CLKS_PER_BIT(8)) dut (.*);
    always #5 clk = ~clk;

    task automatic tick; @(posedge clk); #1; endtask

    task automatic send(input logic [7:0] value);
        in_valid = 1'b1;
        in_data = value;
        while (!in_ready) tick();
        tick();
        in_valid = 1'b0;
    endtask

    task automatic recv(output logic [7:0] value);
        out_ready = 1'b1;
        while (!out_valid) tick();
        value = out_data;
        tick();
        out_ready = 1'b0;
    endtask

    logic [7:0] got;
    logic [7:0] expected [0:3];
    initial begin
        expected[0] = 8'h41;
        expected[1] = 8'h42;
        expected[2] = 8'h43;
        expected[3] = 8'h44;

        #1 rst_n = 1'b0; #1; #19 rst_n = 1'b1;

        send(8'h41);
        send(8'h42);
        send(8'h43);
        send(8'h44);

        for (int i = 0; i < 4; i++) begin
            recv(got);
            $display("recv: %02h", got);
            if (got !== expected[i]) $fatal(1, "mismatch");
        end
        $display("PASS: UART + FIFO loopback");
        $finish;
    end

    initial begin
        #50000;
        $fatal(1, "timeout");
    end
endmodule
```

**解答说明**：

- `uart_tx` 和 `uart_rx` 都用 `CLKS_PER_BIT` 参数化；`BIT_LAST` 和 `HALF_LAST` 显式做位宽转换，避免 lint 警告。
- `uart_rx` 先做两级同步再做边沿检测；真实跨时钟域 UART 还需要更完整的 CDC 处理，这里 loopback 同源时钟，重点是协议时序。
- `uart_fifo_loopback` 用 `tx_start = !in_empty && !tx_busy` 同时驱动 TX 启动和输入 FIFO pop；两者在同一个时钟沿发生，保证“取出的数据就是发送的数据”。
- 输出 FIFO 用 `out_valid && out_ready` 控制 pop；`out_data` 在 `out_valid=1` 期间保持稳定，满足 valid/ready 协议。
- 未使用的 `count`/`out_full` 用 `verilator lint_off UNUSEDSIGNAL` 标注，避免把“调试信号”误当成逻辑错误。

</details>

## 测试用例

| 输入 | 预期输出 | 说明 |
|---|---|---|
| 连续发送 `0x41,0x42,0x43,0x44` | 依次收到 `41,42,43,44` | 正常路径 |
| 连续发送 5 个字节，FIFO 深度 4 | 第 5 个在 `in_ready=0` 时等待，释放后不丢 | 满边界 |
| 输出侧 `out_ready=0` 保持若干拍 | `out_valid=1`、`out_data` 保持不变 | 反压 |
| 复位后不发送 | `out_valid=0`，无输出 | 复位/空边界 |
| 停止位被拉低（可改 testbench 强制注入） | 不产生 `valid`，RX 回 IDLE | 非法帧 |

## 延伸挑战（加分）

- 给 UART 加奇偶校验位，并让 RX 在校验错误时拉高 `frame_error`。
- 把 `sync_fifo` 换成异步 FIFO，让 TX 和 RX 跑在不同时钟域。
- 用 Verilator + C++ testbench 做 1000 个随机字节的回归，比较吞吐和仿真时间。
- 给输出 FIFO 加 `overflow` 标志，记录下游长期不 ready 时是否丢数据。

## 自我检核

- [ ] 能不看参考实现，写出 UART TX 的四个状态和每个状态的输出。
- [ ] 能解释 RX 为什么先等半个 bit，再每隔一个 bit 采样。
- [ ] 能说明 `tx_start` 为什么可以同时作为 FIFO pop 条件。
- [ ] 能说出至少三个边界：满写、空读、输出反压、停止位错误。
- [ ] 能解释 testbench 的 timeout 为什么必要。

下一章我们把 valid/ready 扩展成标准接口：AXI4-Lite 控制寄存器和 AXI4-Stream 数据通路。

→ [Ch 4 AXI4-Lite 与 AXI4-Stream：控制面与数据面](./04-axi4-lite-and-axi4-stream.md)
