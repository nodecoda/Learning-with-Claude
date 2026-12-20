# Ch 11 — 验证、形式方法与自定义指令闭环

> **目标**：建立“仿真 + 形式验证 + 软硬件对拍”的验证思维。能用 Yosys 的 `equiv_*` 证明两个 RTL 模块等价，用 `sat` 找到具体反例；能把自定义 MAC 指令的编码、RTL 执行单元、testbench 和 LLVM 后端串成闭环，并知道哪些步骤需要完整 RISC-V LLVM 构建才能实测。

> **环境**：Ubuntu 24.04（Linux x86_64）；Yosys 0.52、Icarus Verilog 12.0、Python 3.14.4。LLVM 24.0.0git 的 `/data/build-mlir/bin/llc` 只注册了 amdgpu/nvptx/x86，没有 RISC-V target；LLVM RISC-V 后端部分标注为“未实测，理论预期（guided）”。

## 为什么需要这个？

硬件没有 stack trace，也没有“重新跑一遍看看”。一个组合逻辑错误、一个握手边界、一个跨时钟域路径，可能在仿真里跑了一万帧都没出现，但在真实芯片上偶尔让系统挂死。FPGA 工程师需要比软件工程师更早建立验证意识：

- **仿真**能覆盖正常路径和已知边界，但无法穷举输入空间；
- **golden model** 提供独立的参考语义，避免“用同一个 bug 验证自己”；
- **断言和协议检查**能捕捉握手、复位、FIFO 满空等不变量；
- **形式验证**能在数学上证明两个设计等价，或给出具体反例；
- **覆盖率**告诉你测试到底覆盖了哪些状态和分支，而不是“跑完了”；
- **软硬件协同验证**确保编译器编码、RTL 执行和 golden model 三者一致。

对编译器工程师来说，验证还是自定义指令闭环的一部分：你改了 LLVM 后端，生成了新的指令编码；如果 RTL 执行单元、汇编器和 golden model 对同一条指令的理解不一致，整个闭环就是错的。

## 先建立直觉：三种“证明”方式

```
1. 定向测试：我选几个输入，看输出对不对
   输入 ──► 设计 ──► 和 golden 比较
   优点：直观、快；缺点：覆盖有限

2. 随机测试：我生成很多输入，自动比较
   随机输入 ──► 设计 ──► 和 golden 比较
   优点：覆盖更广；缺点：仍然无法穷举

3. 形式验证：我把“对所有输入都成立”交给 SAT/SMT
   约束 + 性质 ──► SAT/SMT 求解器
     ├─ 证明成立：对所有输入都成立
     └─ 找到反例：给出一组具体输入，说明哪里错
```

形式验证不是“更高级的仿真”，而是换一种问法：仿真问“这组输入下输出对吗”，形式验证问“是否存在任何输入让性质不成立”。前者是采样，后者是搜索整个输入空间（在可处理范围内）。

## 验证层次：从模块到系统

一个完整的 FPGA 项目通常有多层验证：

| 层次 | 目标 | 典型方法 |
|---|---|---|
| 组合/时序单元 | 算术、FSM、FIFO 行为正确 | 定向测试、随机测试、形式等价 |
| 协议接口 | valid/ready、AXI、CDC 不变量 | 断言、协议检查器、形式属性 |
| 模块集成 | 数据通路和控制协同 | 自检 testbench、scoreboard |
| 系统/软件 | 编译器、驱动、RTL 一致 | golden model、协同仿真、上板测试 |
| 综合后网表 | 综合没有改变语义 | 等价检查、门级仿真 |

Practice A/B 已经做了模块级自检和 golden 对拍；Ch 11 补上形式验证和自定义指令闭环。

## 实测一：用 Yosys 证明两个加法器等价

先写两个 8-bit 带进位加法器。`adder_ref.sv` 用拼接和显式扩位：

```systemverilog
module adder_ref (
    input  logic [7:0] a,
    input  logic [7:0] b,
    input  logic       cin,
    output logic [7:0] sum,
    output logic       cout
);
    assign {cout, sum} = {1'b0, a} + {1'b0, b} + {{8{1'b0}}, cin};
endmodule
```

`adder_impl.sv` 用 9-bit 中间变量和 `always_comb`：

```systemverilog
module adder_impl (
    input  logic [7:0] a,
    input  logic [7:0] b,
    input  logic       cin,
    output logic [7:0] sum,
    output logic       cout
);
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
endmodule
```

用 Yosys 做等价性检查：

```bash
yosys -p "read_verilog -sv adder_ref.sv; read_verilog -sv adder_impl.sv; prep -top adder_ref; design -save ref; read_verilog -sv adder_impl.sv; prep -top adder_impl; design -copy-from ref -as adder_ref adder_ref; equiv_make adder_ref adder_impl equiv; prep -top equiv; equiv_simple; equiv_status -assert"
```

实测结果（Yosys 0.52）：

```text
Found 9 $equiv cells in equiv:
  Of those cells 9 are proven and 0 are unproven.
  Equivalence successfully proven!
```

这条命令做了什么：

1. `read_verilog -sv` 读入两个模块；
2. `prep -top adder_ref` 把参考设计准备好，`design -save ref` 保存；
3. 读入实现，`prep -top adder_impl`，再把参考设计复制回来；
4. `equiv_make adder_ref adder_impl equiv` 建立等价性检查模块，把对应输出/内部点配成 `$equiv` 单元；
5. `prep -top equiv` 准备检查模块；
6. `equiv_simple` 用 SAT/结构化简证明等价点；
7. `equiv_status -assert` 检查是否所有 `$equiv` 都已证明，否则报错。

这里的 9 个 `$equiv` cells 对应 8 位 `sum` 和 1 位 `cout`。如果实现里有一位写错，`equiv_status -assert` 会失败，并指出未证明的等价点。

### 故意改坏，观察失败

把 `adder_impl.sv` 里的 `result = lhs + rhs + cin_ext;` 改成 `result = lhs + rhs;`（忽略 `cin`），再跑同一条命令，`equiv_status -assert` 会失败，未证明的等价点增加。这个实验说明：形式等价检查不是“跑几个测试”，而是对输出位逐一证明；你不需要猜哪组输入会暴露 bug，工具会自己找。

## 实测二：用 SAT 找具体反例

SAT 不仅可以证明等价，也可以检查一个性质是否对所有输入成立。下面的命令要求 Yosys 证明 `sum` 永远为 0：

```bash
yosys -p "read_verilog -sv adder_impl.sv; prep -top adder_impl; sat -prove sum 0"
```

实测结果：

```text
SAT proof finished - model found: FAIL!
  Signal Name                Dec       Hex           Bin
  ------------------ ----------- --------- -------------
  \a                           0         0      00000000
  \b                           1         1      00000001
  \cin                         0         0             0
  \result [7:0]                1         1      00000001
```

SAT 给出了具体反例：`a=0, b=1, cin=0` 时 `sum=1`，所以“`sum` 永远为 0”不成立。反例的价值在于可复现：你可以把这组输入放进仿真，观察波形，确认是性质写错还是设计写错。

如果性质真的成立，例如 `sum == (a + b + cin) & 0xFF`，SAT 会返回 `PASS`（在约束范围内）。对于组合逻辑，SAT 可以穷举输入空间；对于时序逻辑，需要加时钟、复位和状态约束，通常用 BMC 或 k-induction。

## 验证方法：从 testbench 到形式属性

### 1. 自检 testbench 与 scoreboard

自检 testbench 的核心是 **scoreboard**：每次输入事务产生一个期望输出，输出事务到来时与期望队列比较。Practice B 的 testbench 用固定期望数组；更通用的做法是：

- 随机生成输入事务，写入期望队列；
- 记录每个输出的 `tlast`、`tvalid` 握手和反压；
- 输出与队列头部比较，不匹配立即 `$fatal`；
- 统计覆盖的事务数、边界数和错误数。

### 2. 断言

断言把“不变量”写成可检查的语句。例如 AXI4-Stream 输出：

```systemverilog
property p_hold_when_stalled;
    @(posedge clk) disable iff (!rst_n)
    m_tvalid && !m_tready |=> m_tvalid && $stable(m_tdata) && $stable(m_tlast);
endproperty
assert property (p_hold_when_stalled);
```

这条断言表达：如果上一拍 `m_tvalid=1` 且 `m_tready=0`，下一拍 `m_tvalid` 必须保持 1，数据必须稳定。它比“跑几组反压测试”更接近协议本质。Yosys 本身不直接支持 SVA；可以用 SymbiYosys 或厂商工具做断言验证，或者把不变量写成形式属性。

### 3. 覆盖率

覆盖率回答“测试到底覆盖了什么”：

- **代码覆盖率**：行、分支、条件、FSM 状态/转移；
- **功能覆盖率**：输入范围、反压模式、错误帧、连续帧；
- **断言覆盖率**：哪些断言被触发、哪些从未触发；
- **交叉覆盖率**：例如“输入停顿 × 输出反压 × 连续帧”。

高覆盖率不等于正确，但低覆盖率一定意味着验证不足。

### 4. 形式等价与属性检查

- **等价检查**：证明两个模块在所有输入下输出相同（本章的 `equiv_*`）；
- **属性检查**：证明某个性质在所有可达状态下成立（例如 FIFO 不溢出、握手不丢数据）；
- **BMC**：在有限步数内检查性质是否被违反，适合找反例；
- **k-induction**：把 BMC 和归纳结合，适合证明时序不变量。

## 自定义指令闭环：从编码到 LLVM 后端

编译器工程师切入 FPGA/ISA 的一个自然项目是自定义指令。Practice D 会实现一条 RISC-V `custom-0` 指令 `mac`：

```text
语义：rd = (rd + rs1 * rs2) mod 2^32
编码：funct7=0x01, funct3=0b000, opcode=0x0B
格式：R-type
```

编码公式：

```text
word = (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
```

例如 `rd=5, rs1=6, rs2=7`：

```text
word = (0x01 << 25) | (7 << 20) | (6 << 15) | (0 << 12) | (5 << 7) | 0x0B
     = 0x0273028b
```

完整闭环包含五层：

```
C/IR ──► LLVM RISC-V 后端 ──► 机器码（0x0273028b）──► RTL 执行单元 ──► 结果
             │                         │                    │
             │                         ▼                    ▼
             └── 指令选择/编码 ──► 汇编器/反汇编器 ──► testbench/golden
```

1. **编码/解码与 golden model**：Python 脚本把 `(rd, rs1, rs2)` 编码成 32-bit word，再解码验证字段，并计算 `(rd + rs1*rs2) & 0xFFFFFFFF`；
2. **RTL 执行单元**：组合逻辑 `rd_out = rd_in + rs1 * rs2`，用 Icarus/Verilator 验证；
3. **testbench**：检查正常值、溢出、零操作数；
4. **LLVM 后端**：在 RISC-V TableGen 中定义 `mac` 指令、编码和汇编语法，生成 MC 编码器/解码器；通过 inline asm 或 intrinsic 让编译器发出 `mac`；
5. **端到端验证**：用 `llvm-mc` 汇编得到 `0x0273028b`，把机器码送入 RTL/ISS，比较 golden model 和 RTL 结果。

Practice D 提供前 3 层的完整可运行代码，以及第 4–5 层的 guided 步骤。本机的 `/data/build-mlir/bin/llc --version` 没有 RISC-V target，所以第 4–5 层不能在本机直接运行；需要重新构建启用 RISC-V 的 LLVM。

### LLVM 后端要改哪里（guided）

RISC-V 指令定义在 `llvm/lib/Target/RISCV/`。一个最小的指令定义大致涉及：

- `RISCVInstrFormats.td`：已有 `RVInstR` 和 `OPC_CUSTOM_0`，通常不需要新建格式；
- `RISCVInstrInfo.td`：定义 `MAC` 指令的 `funct7/funct3/opcode`、操作数和汇编字符串；
- `RISCVFeatures.td`（可选）：如果希望用 `-mattr=+custom-mac` 控制，定义 feature 和 predicate；
- MC 层：TableGen 会根据指令定义生成编码器、解码器和汇编器支持；
- 代码生成：最简单的是用 inline asm `asm volatile("mac %0, %1, %2" : "+r"(acc) : "r"(a), "r"(b));`；如果要自动从 IR 识别 `rd + rs1*rs2`，需要新增 intrinsic 和 lowering/pattern。

一个概念性的 TableGen 片段如下（**未实测**，具体语法以当前 LLVM 版本为准）：

```tablegen
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def MAC : RVInstR<0b0000001, 0b000, OPC_CUSTOM_0,
                  (outs GPR:$rd), (ins GPR:$rd_in, GPR:$rs1, GPR:$rs2),
                  "mac", "$rd, $rs1, $rs2"> {
  let Constraints = "$rd = $rd_in";
}
```

这里 `Constraints = "$rd = $rd_in"` 把输出寄存器 `rd` 和输入 `rd_in` 绑定到同一个物理寄存器，表达“读旧 `rd`、写新 `rd`”的读改写语义。编码字段仍是 R-type 的 `funct7/rs2/rs1/funct3/rd/opcode`，与 Python 编码器一致。

构建与验证步骤（guided，本机未运行）：

```bash
# 配置并构建启用 RISC-V 的 LLVM
cmake -G Ninja -S llvm-project/llvm -B build-riscv \
  -DLLVM_TARGETS_TO_BUILD=RISCV \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build-riscv llc llvm-mc llvm-objdump

# 汇编并查看编码
printf 'mac x5, x6, x7\n' > mac.s
build-riscv/bin/llvm-mc -triple=riscv32 -mattr=+custom-mac -show-encoding mac.s
# 期望看到 0x0273028b（与 Python 编码器一致）
```

注意：`-mattr=+custom-mac` 只有在定义了对应 feature/predicate 时才生效；如果只定义指令而不加 feature，可能需要去掉该选项或调整 predicate。不同 LLVM 版本的 TableGen 类和字段名会变化，动手前先读当前源码里的 `RVInstR`、`ALU_rr` 和类似读改写指令的定义。

## 对比与取舍

| 验证方法 | 覆盖能力 | 成本 | 适合发现的问题 |
|---|---|---|---|
| 定向测试 | 低 | 低 | 已知功能路径、接口边界 |
| 随机测试 | 中 | 中 | 组合边界、反压、状态残留 |
| 断言/协议检查 | 中高 | 中 | 握手、FIFO、复位不变量 |
| 形式等价 | 高（模块级） | 中高 | 两个实现是否完全一致 |
| SAT/BMC | 高（有限深度） | 高 | 具体反例、时序属性违例 |
| 覆盖率 | 辅助 | 中 | 测试盲区 |
| 上板测试 | 系统级 | 最高 | 时序、板级、驱动集成 |

实际项目通常是组合拳：先用定向 + 随机测试快速迭代，再用断言和形式验证兜底关键模块，最后用覆盖率检查盲区。形式验证不能替代仿真和上板，但它能在早期发现仿真很难碰到的边界错误。

## 踩雷集锦

1. **只做定向测试就宣称验证完成**：定向测试只覆盖你想到的输入；至少要有随机测试、断言和覆盖率。
2. **形式性质写得太弱**：只证明“输出不等于 X”或“某一位正确”，不能说明整个模块正确；性质要覆盖关键输出和不变量。
3. **把一次 SAT PASS 当成全模块等价**：`sat -prove` 只证明你写的性质；完整等价需要 `equiv_*` 或对每个输出/状态建立等价关系。
4. **忘记约束输入和复位**：形式工具会搜索所有输入，包括未约束的 X 或非法状态；不加复位/环境约束，可能得到无意义反例或证明失败。
5. **软件和 RTL 的位宽/符号不一致**：Python 用任意精度整数，RTL 用 32-bit 截断；必须明确 `& 0xFFFFFFFF`、有符号/无符号和溢出语义。
6. **自定义指令编码冲突**：`custom-0` 是保留给用户扩展的，但 `funct7/funct3/opcode` 的组合必须在你的工具链和 RTL 中保持一致；不要和标准指令或其他扩展冲突。
7. **只验证指令本身，不验证流水线**：`mac` 在单周期组合单元里正确，不代表放进流水线后没有数据冒险、转发或停顿问题；需要系统级协同仿真。
8. **把综合通过当成验证通过**：Yosys/Vivado 能综合只说明语法和资源映射没问题，不代表功能正确。

## 进阶：SymbiYosys、BMC 与 RISC-V 形式验证

如果你继续往形式验证走，可以了解：

- **SymbiYosys（sby）**：用配置文件组织 Yosys/SAT 流程，支持 BMC、k-induction、cover 和约束；
- **SVA 断言**：在仿真和形式工具中表达协议不变量；
- **等价检查**：比较 RTL 与综合后网表、优化前后版本、两个实现版本；
- **RISC-V 形式验证**：`riscv-formal` 等框架用形式方法检查处理器实现是否符合 ISA；
- **协同仿真**：用 Spike/ISS 与 RTL 逐指令对拍，覆盖指令语义、异常和流水线行为。

对编译器工程师来说，一个很有价值的练习是：给自定义 `mac` 指令写一个简单的 ISS（指令集模拟器）和 RTL 执行单元，然后用随机指令序列对拍。ISS 是软件，RTL 是硬件，golden model 是数学定义；三者一致，才说明指令闭环可靠。

## 动手练习

1. 修改 `adder_impl.sv`，故意忽略 `cin`，运行 `equiv_*` 命令，记录未证明的 `$equiv` 数量。
2. 把 `adder_impl.sv` 改成 16-bit 加法器，重跑等价检查，观察 `$equiv` 数量如何变化。
3. 用 `sat -prove "cout == ..."` 写一个正确的进位性质，确认 SAT 返回 PASS；再写一个错误性质，记录反例。
4. 给 Practice B 的 `axi_stream_gemm2x2` 写一条断言：`m_tvalid && !m_tready` 时下一拍 `m_tdata` 和 `m_tlast` 保持不变。
5. 在 Practice D 的 `custom_mac.py` 中增加 `rd=0, rs1=0xFFFFFFFF, rs2=0xFFFFFFFF` 的测试，验证结果为 1。
6. 如果你能构建带 RISC-V target 的 LLVM，按 guided 步骤定义 `MAC`，用 `llvm-mc` 汇编 `mac x5, x6, x7`，确认编码为 `0x0273028b`，并与 Python 解码器对照。

## 本章重点整理

- 验证不是“跑几个测试”，而是定向测试、随机测试、断言、覆盖率、形式验证和系统对拍的多层组合。
- Yosys `equiv_make` + `equiv_simple` + `equiv_status -assert` 可以证明两个模块等价；失败时会指出未证明的等价点。
- Yosys `sat -prove` 可以检查性质并给出具体反例；反例是可复现的调试入口。
- 自定义指令闭环需要编码器、RTL、testbench、汇编器/LLVM 后端和 golden model 对同一条指令的理解一致。
- 本机 `llc` 没有 RISC-V target，LLVM RISC-V 后端步骤必须标注为 guided，不能假装已经跑通。

## 自我检核

- [ ] 能解释定向测试、随机测试和形式验证的区别，以及各自能发现什么问题。
- [ ] 能说出 `equiv_make`、`equiv_simple`、`equiv_status -assert` 各自做什么。
- [ ] 能解释 SAT 反例的价值，以及为什么它比“某个测试失败”更有定位能力。
- [ ] 能列出至少四个验证层次，并说出每层的典型方法。
- [ ] 能写出自定义 `mac` 指令的编码公式，并解释 `rd` 为什么是读改写。
- [ ] 知道为什么 LLVM 后端改动需要 `llvm-mc`、RTL 和 golden model 三方对拍。
- [ ] 能说出至少三个形式验证的常见陷阱。

## 延伸阅读

- **[Yosys Command Reference](https://yosyshq.readthedocs.io/projects/yosys/en/latest/cmd_ref.html)** — YosysHQ
  - **读哪里**：`equiv_make`、`equiv_simple`、`equiv_status`、`sat`、`prep` 和 `design` 命令条目；先看本章用到的命令。
  - **能学到什么**：每个命令的参数、语义和限制，尤其是等价检查和 SAT 证明的选项。
  - **和本章的关联**：本章的两组实测命令都来自这份命令参考；遇到参数或版本差异时以它为准。

- **[SymbiYosys 文档](https://symbiyosys.readthedocs.io/en/latest/)** — YosysHQ
  - **读哪里**：Getting Started、BMC、k-induction、cover 和配置文件格式部分。
  - **能学到什么**：如何把形式验证组织成可重复的 `sby` 任务，如何写约束和属性。
  - **和本章的关联**：本章的 Yosys 命令行是手动版；SymbiYosys 适合把验证流程工程化。

- **[riscv-formal](https://github.com/YosysHQ/riscv-formal)** — YosysHQ
  - **读哪里**：README 中的架构、instruction checks 和处理器集成方式；先看一个最小 core 的例子。
  - **能学到什么**：如何用形式方法检查 RISC-V 处理器实现是否符合 ISA，以及指令级验证的工程结构。
  - **和本章的关联**：本章的自定义指令闭环可以从单条指令扩展到处理器级验证；`riscv-formal` 提供了参考框架。

- **[The RISC-V Instruction Set Manual](https://github.com/riscv/riscv-isa-manual)** — RISC-V International
  - **读哪里**：Unprivileged ISA 的 R-type 编码、custom-0/custom-1 opcode 空间和扩展约定。
  - **能学到什么**：自定义指令编码的合法范围、保留空间和与标准扩展的兼容规则。
  - **和本章的关联**：Practice D 的 `funct7=0x01, funct3=0b000, opcode=0x0B` 就落在 `custom-0` 空间；动手前先确认编码不冲突。

- **[LLVM TableGen Programmer's Reference](https://llvm.org/docs/TableGen/)** 与 **[LLVM Code Generator](https://llvm.org/docs/CodeGenerator.html)** — LLVM 项目
  - **读哪里**：TableGen 的 instruction definition、operand constraints；Code Generator 的 instruction selection、MC layer 和 register allocation 章节。
  - **能学到什么**：如何在 LLVM 后端定义指令、约束操作数、生成编码器/解码器，以及从 IR 到机器码的流程。
  - **和本章的关联**：Practice D 的 guided LLVM 后端步骤需要这两份文档；本机没有 RISC-V target，读文档和构建启用 RISC-V 的 LLVM 是下一步。

下一章进入 Practice D，把本章的自定义指令闭环落成可运行的 Python、RTL、testbench 和 guided LLVM 步骤。

→ [Practice D 自定义指令 + LLVM 后端 + RTL 闭环](./practice-d-custom-instruction-llvm-rtl.md)
