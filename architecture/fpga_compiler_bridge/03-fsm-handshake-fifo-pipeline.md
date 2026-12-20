# Ch 3 — FSM、valid/ready、FIFO 与流水线

> **目标**：能把控制流和数据流分开设计：用 FSM 控制时序，用 valid/ready 传递数据，用 FIFO 吸收反压，用流水线提高吞吐。你会跑通一个同步 FIFO 和一个带反压的两级流水线，并能解释 latency、throughput、II 和 backpressure 的关系。

> **环境**：Ubuntu 24.04；Verilator 5.032、Icarus Verilog 12.0。本章的 FIFO 和流水线代码是 Practice A/B 的基础模块。

## 为什么需要这个？

前两章的逻辑模块都是“单点”的：一个 mux、一个加法器、一个计数器。真实 FPGA 系统里，数据会连续到达，计算模块有延迟，下游可能暂时忙，控制模块需要知道“什么时候开始、什么时候结束”。

如果只写组合逻辑，你无法表达“等三拍再输出”；如果只写 FSM，数据通路会被控制逻辑缠死；如果直接让上游和下游硬连，任何一方变慢都会丢数据或产生错误。

硬件工程用三样东西解决这个问题：

1. **FSM**：把控制流程拆成有限状态；
2. **valid/ready 握手**：让上下游知道“数据有效”和“我能接收”；
3. **FIFO + pipeline**：用缓冲吸收反压，用流水线提高吞吐。

## 先建立直觉：控制面和数据面

把系统想成一条流水线工厂：

```
控制面：   FSM  ──►  start / busy / done
数据面：   valid/ready 握手 ──►  FIFO ──► 流水线 ──► 输出
```

- **控制面**回答“现在处于哪个阶段”：空闲、加载、计算、输出。
- **数据面**回答“这一拍的数据是什么、能不能接收、能不能发出”。
- **FIFO** 是数据面的缓冲池，用来吸收上下游的速度差。
- **Pipeline** 把长组合路径切成多拍，提高每个时钟周期能处理的数据量。

编译器工程师可以类比为：FSM 是控制流图，valid/ready 是带反压的数据流协议，FIFO 是有界队列，pipeline 是带 stage 的调度。

## FSM：把控制流程拆成状态

先写一个最小 FSM：`start` 后依次经过 `STEP1`、`STEP2`、`FINISH`，最后回到 `IDLE`。

```systemverilog
module seq_fsm (
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    output logic busy,
    output logic done
);
    typedef enum logic [1:0] {IDLE, STEP1, STEP2, FINISH} state_t;
    state_t state;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
        end else begin
            case (state)
                IDLE:   if (start) state <= STEP1;
                STEP1:  state <= STEP2;
                STEP2:  state <= FINISH;
                FINISH: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end

    assign busy = (state != IDLE);
    assign done = (state == FINISH);
endmodule
```

Icarus 实测输出：

```text
idle: busy=0 done=0
after start: busy=1 done=0
step: busy=1 done=0
step: busy=1 done=1
done: busy=0 done=0
```

这段代码展示了 FSM 的三个部分：

- **状态寄存器**：`state`，在 `always_ff` 里更新；
- **下一状态逻辑**：`case (state)`，决定下一个状态；
- **输出逻辑**：`busy`、`done` 由当前状态组合产生。

### FSM 的常见写法

| 写法 | 结构 | 优点 | 缺点 |
|---|---|---|---|
| 单 always_ff | 状态和输出都在一个块里 | 紧凑 | 输出可能是寄存器，延迟一拍 |
| 状态 + 组合输出 | 状态在 FF，输出用 `assign`/`always_comb` | 输出跟随状态，直观 | 输出可能有毛刺（取决于组合逻辑） |
| 状态 + 输出寄存器 | 输出在 FF 里更新 | 输出干净、时序好 | 多一拍延迟，代码更长 |

本课默认用“状态在 FF、输出用组合逻辑”的写法，因为它最容易和波形对应。实际项目里，如果输出要跨模块或驱动 I/O，通常会把输出也打一拍。

## valid/ready 握手：硬件里的反压协议

valid/ready 的规则只有两条：

1. **源端**：`valid=1` 时，必须保持 `data` 稳定，直到 `ready=1` 的时钟沿完成传输；
2. **宿端**：`ready=1` 表示当前周期可以接收；`ready=0` 表示反压。

```
源端                         宿端
valid ──────────────────────► ready
data  ──────────────────────► data
       valid && ready 时，时钟沿完成一次传输
```

在 RTL 里，传输发生在：

```systemverilog
if (valid && ready) begin
    // 这一拍数据被接收
end
```

`valid` 和 `ready` 不能互相等待形成组合环。常见做法是：

- `ready` 由宿端当前状态决定（例如“寄存器空”或“下游 ready”）；
- `valid` 由源端数据是否有效决定；
- 不要在 `valid` 的组合逻辑里依赖 `ready`，也不要在 `ready` 的组合逻辑里依赖 `valid`，除非你能证明没有环。

## 同步 FIFO：用缓冲吸收速度差

下面是一个 4 项、8-bit 的同步 FIFO。它支持同时 push/pop，满时忽略 push，空时忽略 pop。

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

### 关键设计决策

- `wr_ptr` 和 `rd_ptr` 只保存地址；`count` 单独保存元素数量。这样 `full`/`empty` 不需要比较指针，逻辑更直接。
- `do_push = push && !full`、`do_pop = pop && !empty`：满时写、空时读都被忽略，不会破坏状态。
- `case ({do_push, do_pop})` 处理四种情况：只写、只读、同时读写、都不做。同时读写时 `count` 不变。
- `dout = mem[rd_ptr]` 是组合读。读数据在 `empty=0` 时有效；如果你需要“读使能后才更新输出”，可以改成同步读寄存器。
- `DEPTH_COUNT = CNT_W'(DEPTH)` 显式转换位宽，避免 Verilator 的 `WIDTHTRUNC` 警告。

### 用 testbench 验证边界

Icarus 实测输出（先 push 4 个，再 pop 4 个，再在满/空时各尝试一次）：

```text
reset: empty=1 full=0 count=0
after push 4: empty=0 full=1 count=4 dout=10
push while full: count=4 dout=10
pop 1: dout=10
pop 2: dout=20
pop 3: dout=30
pop 4: dout=40
after pop 4: empty=1 full=0 count=0
pop while empty: count=0
```

验证了四个边界：

1. 复位后 `empty=1`、`full=0`、`count=0`；
2. 写满后 `full=1`，再写不改变 `count`；
3. 读出顺序是 FIFO（10、20、30、40）；
4. 空时读不改变 `count`。

## 两级弹性流水线：latency 与 throughput

流水线的核心是把长组合路径切成多级寄存器。下面是一个两级加法流水线，支持反压：

```systemverilog
module pipe_add (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       in_valid,
    output logic       in_ready,
    input  logic [7:0] a,
    input  logic [7:0] b,
    output logic       out_valid,
    input  logic       out_ready,
    output logic [8:0] sum
);
    logic       s1_valid;
    logic [7:0] s1_a;
    logic [7:0] s1_b;

    logic       s2_valid;
    logic [8:0] s2_sum;

    logic s2_ready;
    logic s1_ready;

    assign s2_ready = !s2_valid || out_ready;
    assign s1_ready = !s1_valid || s2_ready;
    assign in_ready = s1_ready;
    assign out_valid = s2_valid;
    assign sum = s2_sum;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
            s1_a <= '0;
            s1_b <= '0;
            s2_valid <= 1'b0;
            s2_sum <= '0;
        end else begin
            if (s2_ready) begin
                s2_valid <= s1_valid;
                if (s1_valid) begin
                    s2_sum <= {1'b0, s1_a} + {1'b0, s1_b};
                end
            end
            if (s1_ready) begin
                s1_valid <= in_valid;
                if (in_valid) begin
                    s1_a <= a;
                    s1_b <= b;
                end
            end
        end
    end
endmodule
```

这段代码的关键是 ready 的传播方向：

```
out_ready ──► s2_ready ──► s1_ready ──► in_ready
```

- `s2_ready = !s2_valid || out_ready`：第二级空，或者下游能接收，就能接收第一级的数据；
- `s1_ready = !s1_valid || s2_ready`：第一级空，或者第二级能接收，就能接收输入；
- 当 `out_ready=0` 且两级都满时，`in_ready=0`，上游被反压。

Icarus 实测输出（先填满两级，再释放下游）：

```text
reset: in_ready=1 out_valid=0 sum=0
fill 1: in_ready=1 out_valid=0 sum=0
fill 2: in_ready=0 out_valid=1 sum=3
stalled: in_ready=0 out_valid=1 sum=3
release 1: in_ready=1 out_valid=1 sum=7
release 2: in_ready=1 out_valid=1 sum=11
release 3: in_ready=1 out_valid=1 sum=11
```

读这段输出：

- 输入 1+2 先进入第一级，下一拍进入第二级，`sum=3`；
- 第二级被下游 `out_ready=0` 卡住时，第一级也满了，`in_ready=0`；
- 释放下游后，第二级输出 3，第一级推进到第二级输出 7，之前被反压的输入 5+6 也被接收，输出 11。

### latency、throughput、II

| 指标 | 含义 | 这段流水线 |
|---|---|---|
| latency | 一个输入从进入第一级到出现在输出需要多少拍 | 2 拍 |
| throughput | 稳态下每拍能输出多少个结果 | 1 个/拍 |
| II（initiation interval） | 两次输入之间最少间隔多少拍 | 1 拍 |
| backpressure | 下游 `ready=0` 时上游能否停住 | 能，通过 ready 链传播 |

如果去掉 `s2_ready`/`s1_ready`，每拍无条件接收，吞吐仍然是 1 个/拍，但下游没准备好时数据会丢失。**流水线解决吞吐，握手解决正确性，FIFO 解决速度差。**

## 对比与取舍：FIFO vs 流水线 vs 纯 FSM

| 方案 | 解决什么问题 | 代价 | 适用场景 |
|---|---|---|---|
| FSM | 控制流程、状态切换 | 状态数多时难维护 | 协议、控制器、调度器 |
| 单级 valid/ready | 简单反压 | 组合路径长 | 小模块、单拍处理 |
| Pipeline | 提高吞吐、切短关键路径 | 增加 latency 和寄存器 | 连续数据流、算术链 |
| FIFO | 吸收上下游速度差 | 占用 BRAM/FF，增加延迟 | 突发、跨模块缓冲、CDC |

## 踩雷集锦

1. **valid/ready 互相等待**：源端等 `ready` 才拉 `valid`，宿端等 `valid` 才拉 `ready`，形成死锁或组合环。协议要求源端先给 `valid`，宿端按能力给 `ready`。
2. **反压只做一半**：只把 `out_ready` 接到最后一级，没往前传播，前级继续接收导致数据覆盖。流水线必须把 ready 链传回输入端。
3. **FIFO 满时还写**：不检查 `full` 就写 `mem[wr_ptr]`，会覆盖未读数据。用 `do_push = push && !full` 保护。
4. **FIFO 空时读**：不检查 `empty` 就推进 `rd_ptr`，会读出无效数据并破坏指针。用 `do_pop = pop && !empty` 保护。
5. **把 latency 当 throughput**：流水线 latency 是 2 拍，但稳态 throughput 是 1 个/拍；两者不是一回事。
6. **FSM 输出直接驱动外部**：组合输出可能有毛刺；跨模块或上板时考虑把输出打一拍。

## 进阶：从 FIFO 到 AXI-Stream

AXI4-Stream 本质上就是“带 `tlast` 和 `tkeep` 的 valid/ready 接口”。Ch 4 会把这里的 `valid/ready` 扩展成标准接口：

- `tvalid` / `tready`：握手；
- `tdata`：数据；
- `tlast`：帧结束；
- `tkeep`：哪些字节有效。

Practice A 会把 UART、FIFO 和自检 testbench 拼起来；Practice B 会把 valid/ready 流水线扩展成 AXI4-Stream GEMM 加速器。

## 动手练习

1. 把 `sync_fifo` 的 `DEPTH` 改成 8，写一个随机 push/pop testbench，检查 `count` 始终在 0..8 之间，且输出顺序与输入一致。
2. 在 `pipe_add` 中再加一级寄存器，把 latency 变成 3 拍，观察 `in_ready` 的反压链如何变化。
3. 把 `seq_fsm` 改成输出寄存的版本，比较波形上 `done` 的时序差异。
4. 故意去掉 `sync_fifo` 的 `!full` 保护，写一个满时继续写的测试，观察数据如何被覆盖。

## 本章重点整理

- FSM 把控制流程拆成状态；状态寄存器在 `always_ff`，下一状态和输出用组合逻辑。
- valid/ready 是硬件反压协议：源端保持数据，宿端按能力接收。
- FIFO 用指针和计数管理读写，必须保护满写和空读。
- 流水线用寄存器切短组合路径，提高吞吐，但增加 latency；ready 链负责反压。
- latency、throughput、II 是三个不同指标，不能混为一谈。

## 自我检核

- [ ] 能画出一个三状态 FSM 的状态转移图，并写出对应的 `always_ff`。
- [ ] 能解释 valid/ready 的两条规则，以及为什么不能让 valid 等 ready。
- [ ] 能说出 FIFO 满写、空读时会发生什么，以及如何保护。
- [ ] 能解释 `s2_ready = !s2_valid || out_ready` 的含义。
- [ ] 能区分 latency、throughput 和 II。

## 延伸阅读

- **[ZipCPU 博客：AXI Handshaking Rules](https://zipcpu.com/blog/2021/08/28/axi-rules.html)** — Dan Gisselquist
  - **读哪里**：整篇；重点看 valid/ready 的规则、反压传播和常见错误。
  - **能学到什么**：工业界怎么写可组合的握手接口，以及为什么 valid 不能等 ready。
  - **和本章的关联**：本章的 `pipe_add` 和 Ch 4 的 AXI4-Stream 都建立在这套握手规则上。

- **[AXI4-Stream Protocol Specification](https://developer.arm.com/documentation/ihi0051/latest/)** — Arm
  - **读哪里**：先看 `Handshake process`、`TVALID/TREADY`、`TLAST`、`TKEEP` 几节。
  - **能学到什么**：标准流接口的时序规则和边界条件。
  - **和本章的关联**：Ch 4 会把本章的 valid/ready 扩展成 AXI4-Stream。

- **[Clifford Cummings, "Simulation and Synthesis Techniques for Asynchronous FIFO Design"](https://www.sunburst-design.com/papers/CummingsSNUG2002SJ_FIFO1.pdf)** — SNUG 2002
  - **读哪里**：前 6 节；重点看 Gray 码指针和满/空判断。
  - **能学到什么**：异步 FIFO 的经典设计方法和 CDC 陷阱。
  - **和本章的关联**：本章的同步 FIFO 是基础；Ch 6 会进入异步 FIFO。

- **《Digital Design and Computer Architecture》（RISC-V Edition）** — Harris & Harris
  - **读哪里**：第 3 章有限状态机，第 5 章存储器与流水线基础。
  - **能学到什么**：FSM、存储器和流水线的系统视角。
  - **和本章的关联**：本章的 FSM 和 pipeline 概念对应这些章节。

- **[HDLBits](https://hdlbits.01xz.net/)**
  - **读哪里**：`Finite State Machines` 和 `Sequential Logic` 中的 `shift registers`、`counters`、`FSM` 题目。
  - **能学到什么**：通过短题练习状态转移和时序逻辑。
  - **和本章的关联**：本章的 `seq_fsm` 是最小 FSM；刷题能快速暴露状态编码和复位问题。

下一章我们进入接口层：把 valid/ready 扩展成 AXI4-Lite 控制面和 AXI4-Stream 数据面，并实现一个可读写的寄存器文件。

→ [Ch 4 AXI4-Lite 与 AXI4-Stream：控制面与数据面](./04-axi4-lite-and-axi4-stream.md)
