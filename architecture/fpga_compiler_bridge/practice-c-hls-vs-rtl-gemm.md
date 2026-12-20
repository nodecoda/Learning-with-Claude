# Practice C — HLS vs RTL GEMM 对比

> **目标**：建立一套公平、可复现的 HLS 与手写 RTL 对比方法。用 Practice B 的 2×2 RTL GEMM 作为已实测基线，写一个等价的 HLS C++ 内核，明确哪些指标已经实测、哪些需要 Vitis HLS/Vivado 才能得到，并学会用同一张表比较功能、周期、吞吐、资源和时序。

> **环境**：Ubuntu 24.04（Linux x86_64）；g++ 15.2.0、Icarus Verilog 12.0、Verilator 5.032、Yosys 0.52。本机没有 Vitis HLS 和 Vivado，因此 HLS 综合、布局布线和 Fmax 部分标注为“未实测，理论预期（guided）”；RTL 基线的仿真、lint 和 Yosys 资源统计为实测。

## 背景与动机

“HLS 和手写 RTL 哪个好”是一个常见但没有统一答案的问题。答案取决于：

- 比较的是计算内核，还是包含接口、DMA、双缓冲的完整系统；
- 目标器件、时钟频率和资源预算；
- 算法是否规则、是否容易用 C++ 表达；
- 团队是否需要快速迭代、参数化和自动 DSE；
- 是否需要极限时序、特殊协议或手写微架构。

如果没有统一的输入、接口、约束和指标，比较很容易变成“我的 HLS 比你的 RTL 快”或“我的 RTL 比你的 HLS 小”的口水战。本练习先把比较协议固定下来，再用 Practice B 的 RTL 基线和等价的 HLS C++ 内核走一遍流程。

## 任务规格

### 比较对象

- **RTL 基线**：Practice B 的 `axi_stream_gemm2x2`，2×2、int8 输入、int32 输出、AXI4-Stream 接口、单乘法器分时复用。
- **HLS 候选**：一个功能等价的 `gemm2x2` C++ 内核，2×2、int8 输入、int32 输出；先用数组端口验证算法和综合，再按需要加 AXI4-Stream 包装。

### 公平比较规则

1. **相同数学语义**：`C = A * B`，2×2，输入无符号/有符号 8-bit 的约定必须一致，累加 32-bit，溢出行为一致。
2. **相同接口或明确区分**：如果 RTL 统计包含 AXI4-Stream 状态机，HLS 也必须包含等价接口；如果只比较计算内核，就两边都去掉接口。不能一边含接口、一边不含。
3. **相同时钟约束**：例如都约束 100 MHz；不能用 200 MHz 的 HLS 和 100 MHz 的 RTL 比较吞吐。
4. **相同测试向量**：至少覆盖正常值、边界值（0、255）、连续帧和反压。
5. **相同指标口径**：LUT、FF、BRAM、DSP、Fmax、latency、throughput 都从工具报告或仿真中提取，并记录工具版本。
6. **不伪造缺失数据**：没有 Vitis HLS/Vivado 时，HLS 列写 `N/A（未实测）`，不能填猜测数字。

### 需要填写的指标表

| 指标 | RTL 基线（Yosys/仿真） | HLS 候选（Vitis HLS/Vivado） |
|---|---|---|
| 功能 | 实测通过（Icarus） | 待测 |
| 仿真周期（最后输入到最后一个输出） | 12 拍（实测） | 待测 |
| Latency | 12 拍（核心计算+输出） | 待测 |
| Throughput | 4 输出 / 12 拍（约 0.33 输出/拍） | 待测 |
| LUT | 158 个 LUT 原语（Yosys，`Estimated LCs=124`） | N/A（未实测） |
| FF | 233 个 FDCE | N/A（未实测） |
| BRAM | 0 | N/A（未实测） |
| DSP | 1 个 DSP48E1 | N/A（未实测） |
| Fmax | N/A（需要 Vivado 布局布线） | N/A（未实测） |
| 代码/开发成本 | 状态机、数组、握手全部手写 | C++ 内核 + pragma，接口综合由工具生成 |

## 期望输出示例

### RTL 基线

Practice B 的实测输出：

```text
out[0]=19 last=0
out[1]=22 last=0
out[2]=43 last=0
out[3]=50 last=1
PASS: 2x2 AXI-Stream GEMM
```

周期测量（在 testbench 中统计最后一个输入握手到最后一个输出握手）：

```text
last_in_cycle=10 last_out_cycle=22 latency=12
```

从复位释放到最后一个输出约 22 拍，其中 8 拍用于加载 A/B，12 拍用于计算和输出。

### HLS C++ 内核（g++ 功能验证）

HLS 内核的算法部分用 g++ 实测，输出与 RTL 基线一致：

```text
c[0]=19
c[1]=22
c[2]=43
c[3]=50
PASS: HLS-style C++ kernel matches RTL golden
```

注意：这只是 C++ 算法验证，不是 Vitis HLS 综合结果。HLS 综合后的 latency、II、资源和时序仍需要工具报告。

## 如果你卡住了

1. **先对齐数据类型**：RTL 用 8-bit 无符号输入和 32-bit 累加；HLS C++ 用 `std::int8_t` 或 `ap_int<8>` 时，确认是有符号还是无符号，以及乘法前是否扩展到位宽。
2. **先写纯计算函数**：`gemm2x2(a, b, c)` 只做计算，不加接口。用 g++ 和 Practice B 的期望值对拍，确认算法一致后再加 pragma 和接口。
3. **pragma 放对位置**：`PIPELINE` 放在内层循环上；`ARRAY_PARTITION` 放在函数体顶部；`INTERFACE` 放在函数体顶部。用 `#ifdef __SYNTHESIS__` 包住，避免 g++ 报警。
4. **不要同时改多个变量**：第一轮只比较 rolled kernel；第二轮加 `PIPELINE`；第三轮加 `ARRAY_PARTITION` 或 `UNROLL`。每轮只改一个因素，才能知道资源变化来自哪里。
5. **报告口径统一**：Vitis HLS 的 `Latency`、`Interval` 和 Vivado 的 `WNS`、`LUT/FF/BRAM/DSP` 不是同一个东西；填表时写清来源和单位。

## 实现步骤建议

### Step 1：复现 RTL 基线

- 运行 Practice B 的 Icarus 仿真，确认 `PASS`；
- 运行 Verilator lint；
- 运行 Yosys `synth_xilinx`，记录 LUT/FF/BRAM/DSP；
- 用周期计数 testbench 记录 12 拍 latency。

### Step 2：写 HLS C++ 内核并用 g++ 对拍

- 实现 `gemm2x2`，输入 `int8_t[4]`，输出 `int32_t[4]`；
- 用 `#ifdef __SYNTHESIS__` 包住 HLS pragma；
- 编译运行，确认输出 `19, 22, 43, 50`。

### Step 3：准备 Vitis HLS 工程（需要 Vitis HLS）

- 写 `run_hls.tcl`，设置 top、器件、时钟、综合和导出；
- 运行 `vitis_hls -f run_hls.tcl`；
- 查看 `csynth.rpt` 中的 latency、II、LUT/FF/BRAM/DSP 和时序估计；
- 保存报告，不要只抄摘要数字。

### Step 4：准备 Vivado 综合/实现（需要 Vivado）

- 对 RTL 基线和 HLS 导出的 RTL/IP 分别跑综合与实现；
- 用相同器件、相同时钟约束；
- 收集 `report_utilization`、`report_timing_summary`；
- 记录 WNS/TNS、Fmax、LUT/FF/BRAM/DSP。

### Step 5：填写对比表并写结论

- 先比较功能和周期；
- 再比较资源和时序；
- 最后讨论开发成本、可参数化程度和适用场景；
- 对未实测项明确写 `N/A`，不要用模型数字冒充实测。

## 完整参考解答

**写完再看。** 下面包含 HLS C++ 内核、g++ 测试、Vitis HLS Tcl 模板、Vivado Tcl 模板和指标表。RTL 基线直接复用 Practice B 的完整实现。

<details>
<summary>点开参考实现与脚本</summary>

### `gemm2x2_hls.cpp`

```cpp
#include <cstdint>

extern "C" void gemm2x2(const std::int8_t a[4],
                        const std::int8_t b[4],
                        std::int32_t c[4]) {
#ifdef __SYNTHESIS__
#pragma HLS INTERFACE ap_memory port=a
#pragma HLS INTERFACE ap_memory port=b
#pragma HLS INTERFACE ap_memory port=c
#pragma HLS INTERFACE ap_ctrl_hs port=return
#pragma HLS ARRAY_PARTITION variable=a complete dim=1
#pragma HLS ARRAY_PARTITION variable=b complete dim=1
#pragma HLS ARRAY_PARTITION variable=c complete dim=1
#endif
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
            std::int32_t acc = 0;
            for (int k = 0; k < 2; ++k) {
                acc += static_cast<std::int32_t>(a[2 * i + k]) *
                       static_cast<std::int32_t>(b[2 * k + j]);
            }
            c[2 * i + j] = acc;
        }
    }
}
```

### `tb_gemm2x2.cpp`

```cpp
#include <cstdint>
#include <iostream>

extern "C" void gemm2x2(const std::int8_t a[4], const std::int8_t b[4], std::int32_t c[4]);

int main() {
    const std::int8_t a[4] = {1, 2, 3, 4};
    const std::int8_t b[4] = {5, 6, 7, 8};
    std::int32_t c[4] = {0, 0, 0, 0};
    gemm2x2(a, b, c);
    const std::int32_t expected[4] = {19, 22, 43, 50};
    for (int i = 0; i < 4; ++i) {
        std::cout << "c[" << i << "]=" << c[i] << '\n';
        if (c[i] != expected[i]) return 1;
    }
    std::cout << "PASS: HLS-style C++ kernel matches RTL golden\n";
    return 0;
}
```

编译与运行：

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror gemm2x2_hls.cpp tb_gemm2x2.cpp -o tb_gemm2x2
./tb_gemm2x2
```

实测输出：

```text
c[0]=19
c[1]=22
c[2]=43
c[3]=50
PASS: HLS-style C++ kernel matches RTL golden
```

### `run_hls.tcl`（guided，未在本机运行）

```tcl
open_project -reset gemm2x2_hls
set_top gemm2x2
add_files gemm2x2_hls.cpp
open_solution -reset "solution1" -flow_target vivado
set_part {xc7z020clg400-1}
create_clock -period 10 -name default
csynth_design
export_design -format ip_catalog
exit
```

运行方式（需要安装 Vitis HLS）：

```bash
vitis_hls -f run_hls.tcl
```

说明：

- `xc7z020clg400-1` 只是一个示例器件，换成你的目标器件；
- `create_clock -period 10` 表示 10 ns，即 100 MHz；
- 综合后查看 `solution1/syn/report/csynth.rpt`，记录 latency、II、LUT/FF/BRAM/DSP 和时序估计；
- 如果没有 Vitis HLS，不要执行这段脚本，也不要把预期数字写成实测。

### `run_vivado.tcl`（guided，未在本机运行）

```tcl
# RTL baseline
read_verilog -sv axi_stream_gemm2x2.sv
synth_design -top axi_stream_gemm2x2 -part xc7z020clg400-1
create_clock -period 10 [get_ports clk]
report_utilization -file rtl_util.rpt
report_timing_summary -file rtl_timing.rpt

# HLS 导出的 RTL/IP 用相应的 read_* 命令读入，
# 保持相同器件、时钟和约束，再生成 hls_util.rpt / hls_timing.rpt。
```

说明：

- 两个设计必须使用同一个 `part` 和同一个时钟约束；
- `report_utilization` 给出 LUT/FF/BRAM/DSP，`report_timing_summary` 给出 WNS/TNS 和关键路径；
- 把报告文件纳入版本控制或实验记录，避免只保留截图。

### 指标表模板

| 指标 | RTL 基线 | HLS 候选 | 备注 |
|---|---|---|---|
| 工具版本 | Yosys 0.52 / Icarus 12.0 | Vitis HLS / Vivado 版本 | 必须记录 |
| 功能 | PASS | PASS（g++ 算法）/ 待协同仿真 | 算法一致不代表综合一致 |
| 仿真周期 | 12 拍（最后输入→最后输出） | 待测 | 同 testbench 口径 |
| Latency | 12 拍 | 待测 | HLS 报告中的 Latency |
| II | 不适用（FSM 分时复用） | 待测 | HLS 报告中的 Interval |
| LUT | 158 个 LUT 原语 | N/A | Yosys 估算 |
| FF | 233 个 FDCE | N/A | Yosys 估算 |
| BRAM | 0 | N/A | 数组太小 |
| DSP | 1 个 DSP48E1 | N/A | 单乘法器 |
| Fmax | N/A（未布局布线） | N/A | 需要 Vivado 实现 |
| 开发成本 | 手写状态机与握手 | C++ + pragma | 主观但重要 |

**解答说明**：

- HLS 内核用 `#ifdef __SYNTHESIS__` 包住 pragma，g++ 可以直接编译，Vitis HLS 会定义 `__SYNTHESIS__` 并应用 pragma。这是同一份源码同时服务软件对拍和 HLS 综合的常用做法。
- `ARRAY_PARTITION complete` 对 4 元素数组很合适：把 A/B/C 拆成独立元素，增加端口，代价很小。对更大的数组，`complete` 可能消耗过多寄存器/BRAM，需要改用 `cyclic` 或 `block`。
- `PIPELINE II=1` 放在 `j` 循环上；`k` 循环只有 2 次迭代，编译器可能选择展开或保留循环。实际 II 以 `csynth.rpt` 为准。
- HLS 内核使用 `ap_memory` 和 `ap_ctrl_hs`，RTL 基线使用 AXI4-Stream。这个对比先比较“计算内核 + 简单端口”，不是完全同接口。如果要比较完整系统，需要给 HLS 加等价的 AXI4-Stream 包装，或给 RTL 加等价的数组端口，保证接口条件一致。
- RTL 的 12 拍 latency 是从最后一个输入握手到最后一个输出握手；从复位释放到最后一个输出约 22 拍，包含 8 拍输入加载。报告时必须写清起止点，否则不同人测出的“latency”不可比。

</details>

## RTL 基线复现命令

先把 Practice B 的 RTL 基线在本地跑一遍，确保后面的对比有一个可信的参照。

### 仿真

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

实测结果：DUT lint 通过，无错误。

### 周期测量

用一个带计数器的 testbench，在最后一个输入握手时记录 `last_in_cycle`，在最后一个输出握手时记录 `last_out_cycle`：

```text
last_in_cycle=10 last_out_cycle=22 latency=12
```

解释：

- 复位释放后，先花 8 拍加载 A/B（4 + 4），所以最后一个输入握手出现在第 10 拍左右；
- 从最后一个输入握手到最后一个输出握手是 12 拍：8 拍计算（4 个输出 × 2 个 K 步）+ 4 拍输出；
- 从复位释放到最后一个输出约 22 拍，包含输入加载；报告 latency 时必须写清起止点。

### Yosys 资源统计

```bash
yosys -p "read_verilog -sv axi_stream_gemm2x2.sv; synth_xilinx -top axi_stream_gemm2x2; stat"
```

实测统计（Yosys 0.52，通用 Xilinx 映射）：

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

注意：

- 这些数字来自 Yosys 的通用映射，不是 Vivado 实现后的最终资源；
- `DSP48E1=1` 是因为 2×2 引擎只有一个乘法器，分时复用；
- `LUT1..LUT6` 合计 158 个 LUT 原语，`Estimated LCs=124`；
- `ltp` 之类的拓扑深度指标不能替代静态时序分析；真实 Fmax 必须看 Vivado 的 `report_timing_summary`。

## HLS 综合报告怎么看

没有 Vitis HLS 时，HLS 列只能写 `N/A（未实测）`。有工具后，不要只看“综合成功”，至少检查下面这些字段。

### `csynth.rpt`

| 字段 | 含义 | 要看什么 |
|---|---|---|
| Latency | 从输入到输出的周期数 | 是否和 RTL 基线同口径；是否包含接口握手 |
| Interval | 相邻两次调用的启动间隔（II） | 是否达到 pragma 目标；是否被依赖/资源拉高 |
| Pipeline | 循环/函数的流水线信息 | 是否有 `II=1`，还是被工具改成更高 II |
| Utilization | LUT/FF/BRAM/URAM/DSP | 是否超器件预算；和 RTL 基线同口径比较 |
| Memory | 数组映射到 BRAM/寄存器的情况 | 端口数、bank 数、是否发生端口冲突 |
| Timing | 估计时钟周期和关键路径 | 是否满足约束；只是估计，不是最终 Fmax |

### 常见警告

- **Unable to schedule / II not achieved**：目标 II 被依赖或资源挡住，需要改循环、拆归约、加资源或加 `array_partition`；
- **Memory port conflict**：数组端口不够，多个访问被串行化；
- **Interface protocol**：接口位宽/握手和内部吞吐不匹配；
- **Latency/Interval mismatch**：报告里的 Latency 可能包含接口握手，和 RTL testbench 的起止点不同。

### 协同仿真与实现

- `cosim_design` 或 Vitis HLS 的 C/RTL 协同仿真：检查 HLS 生成的 RTL 是否与 C++ golden 一致；
- Vivado `report_utilization`：最终 LUT/FF/BRAM/DSP；
- Vivado `report_timing_summary`：WNS/TNS、关键路径和 Fmax；
- 把报告文件保存到版本控制或实验目录，不要只留截图。

## 对比结论怎么写

对比表填完后，结论按固定结构写，避免“感觉 HLS 更好”这种无法复核的判断：

```markdown
## 功能
- RTL 基线：Icarus PASS；HLS：C++ golden PASS，C/RTL 协同仿真 <PASS/待测>。
- 两者在 <测试向量> 上逐元素一致。

## 性能
- RTL latency：12 拍（最后输入→最后输出）；HLS latency：<实测或 N/A>。
- RTL 吞吐：4 输出/12 拍；HLS 吞吐：<实测或 N/A>。
- Fmax：两者都需要 Vivado 实现报告；当前 <N/A/实测值>。

## 资源
- RTL：1 DSP48E1、233 FDCE、158 LUT 原语、0 BRAM（Yosys 估算）。
- HLS：<Vitis/Vivado 实测或 N/A>。

## 开发成本与可维护性
- RTL：需要手写状态机、握手和数组；改动 shape/并行度要改 RTL。
- HLS：C++ + pragma，参数化和迭代更快；但需要理解接口、端口和时序。

## 结论
- 若目标是 <低延迟/小面积/快速迭代/极限 Fmax>，选择 <RTL/HLS>，因为 <证据>。
- 当前未实测项：<列出>；下一步：<具体命令或实验>。
```

这份模板强制你把“已实测”“模型预测”“待实测”分开。没有 Vitis HLS/Vivado 时，HLS 性能、资源和 Fmax 都写 `N/A（未实测）`，不能拿 g++ 的运行时间或模型数字填进去。

## 测试用例

| 输入 | 预期输出 | 说明 |
|---|---|---|
| `A=[[1,2],[3,4]]`, `B=[[5,6],[7,8]]` | `C=[[19,22],[43,50]]` | 正常路径 |
| `A=[[0,0],[0,0]]` | `C=[[0,0],[0,0]]` | 零输入 |
| `A=[[255,255],[255,255]]`, `B=[[255,255],[255,255]]` | 每项 `260100` | 最大 8-bit 输入、32-bit 累加 |
| 输出侧 `m_tready=0` 保持 3 拍 | 输出保持稳定 | 反压 |
| 连续两帧 | 两帧都正确 | 状态清理 |
| 错误 `s_tlast` | 丢弃帧并恢复 | 协议边界 |

## 延伸挑战（加分）

- 给 HLS 内核加 AXI4-Stream 接口，和 RTL 基线做同接口对比。
- 比较 HLS `PIPELINE II=1`、`UNROLL`、`ARRAY_PARTITION` 三种配置的资源与吞吐。
- 把 2×2 扩展到 4×4，比较 HLS 自动并行和手写并行阵列的资源/时序差异。
- 用 Vitis HLS 的 C/RTL 协同仿真，检查 HLS 生成的 RTL 是否与 C++ golden 一致。
- 把 HLS 导出的 IP 接到 AXI DMA，测端到端吞吐，并与纯计算内核的 throughput 对比。
- 用 Yosys 对 RTL 基线做 `ltp`，找出关键路径，尝试插入流水线寄存器，观察 latency 和 Fmax 的取舍。

## 自我检核

- [ ] 能说出公平比较 HLS 与 RTL 的至少五条规则。
- [ ] 能解释为什么“g++ 通过”不等于“HLS 综合通过”。
- [ ] 能解释 `ap_memory` 与 AXI4-Stream 接口的差异，以及它为什么影响比较。
- [ ] 能读懂 Yosys 的 LUT/FF/BRAM/DSP 统计，并知道它不是最终 Fmax。
- [ ] 能说出 RTL 基线的 12 拍 latency 是从哪里算到哪里。
- [ ] 知道在没有 Vitis HLS/Vivado 时，HLS 列应该写 `N/A（未实测）`，而不是猜测。

下一章进入硬件 IR：从 MLIR 的 `linalg.matmul` 一路 lower 到 `memref` 和 `scf.for`，再了解 CIRCT/Calyx 如何表示硬件控制与数据流。

→ [Ch 10 MLIR/CIRCT/Calyx：硬件 IR 与 lowering](./10-mlir-circt-calyx-hardware-ir.md)
