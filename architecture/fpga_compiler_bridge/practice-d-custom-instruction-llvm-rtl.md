# Practice D — 自定义指令 + LLVM 后端 + RTL 闭环

> **目标**：把一条自定义 RISC-V `custom-0` 指令从编码、golden model、RTL 执行单元、testbench 一路接到 LLVM 后端。完成后，你能解释指令编码的每个字段、RTL 如何实现读改写 MAC、如何用多组边界输入验证，以及为什么 LLVM 后端、汇编器和 RTL 必须对同一条指令达成一致。

> **环境**：Ubuntu 24.04（Linux x86_64）；Python 3.14.4、Icarus Verilog 12.0、Verilator 5.032、Yosys 0.52。LLVM 24.0.0git 的 `/data/build-mlir/bin/llc` 只注册 amdgpu/nvptx/x86，没有 RISC-V target；LLVM RISC-V 后端部分标注为“未实测，理论预期（guided）”。

## 背景与动机

自定义指令是编译器工程师进入 FPGA/ISA 领域的一条自然路径：你已经熟悉指令选择、寄存器分配、编码和 MC 层；现在把它和 RTL 执行单元、验证闭环接起来。

本练习选择一条简单的 MAC 指令：

```text
mac rd, rs1, rs2
语义：rd = (rd + rs1 * rs2) mod 2^32
```

它有三个好处：

1. **编码简单**：R-type，字段和标准 RISC-V 指令一致，方便对照；
2. **语义有读改写**：`rd` 既是输入又是输出，能练习 `Constraints` 和流水线冒险；
3. **可验证**：Python golden model、RTL 和 testbench 可以逐值对拍，LLVM 后端可以用 `llvm-mc` 检查编码。

本练习的前三层（编码器、RTL、testbench）在本机实测；第四、五层（LLVM 后端和汇编器）需要构建带 RISC-V target 的 LLVM，给出 guided 步骤。

## 任务规格

### 指令编码

采用 RISC-V R-type 格式，放在 `custom-0` 空间：

| 字段 | 位段 | 值 | 含义 |
|---|---|---|---|
| `funct7` | `[31:25]` | `0x01` | 自定义功能码 |
| `rs2` | `[24:20]` | 0..31 | 第二源寄存器 |
| `rs1` | `[19:15]` | 0..31 | 第一源寄存器 |
| `funct3` | `[14:12]` | `0b000` | MAC 子功能 |
| `rd` | `[11:7]` | 0..31 | 目的/累加寄存器 |
| `opcode` | `[6:0]` | `0x0B` | `custom-0` |

编码公式：

```text
word = (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
```

语义：

```text
rd_out = (rd_in + rs1 * rs2) & 0xFFFFFFFF
```

注意：

- 输入是无符号 32-bit 语义；Python 用 `& 0xFFFFFFFF` 显式截断；
- RTL 中 `rd_in + (rs1 * rs2)` 的结果按 32-bit 保存，溢出自然取模；
- `rd` 是读改写，不是纯写目标；在流水线里需要考虑 RAW/WAW 冒险和转发。

### Python 交付物

实现 `custom_mac.py`，至少包含：

- `encode_mac(rd, rs1, rs2) -> int`：生成 32-bit 编码；
- `decode(word) -> dict`：提取 `funct7/rs2/rs1/funct3/rd/opcode`；
- `golden_mac(rd, rs1, rs2) -> int`：计算 `(rd + rs1*rs2) & 0xFFFFFFFF`；
- 主程序打印 `encode_mac(rd=5, rs1=6, rs2=7)`、解码结果和 `golden_mac(10, 6, 7)`。

### RTL 交付物

实现 `custom_mac.sv`：

```text
输入：rd_in[31:0], rs1[31:0], rs2[31:0]
输出：rd_out[31:0]
```

要求：

- 组合逻辑实现 `rd_out = rd_in + (rs1 * rs2)`；
- 不使用时钟和复位，作为组合执行单元；
- 通过 Verilator lint 和 Icarus 仿真。

### testbench 交付物

实现 `tb_custom_mac.sv`，至少覆盖：

- 正常值：`rd_in=10, rs1=6, rs2=7 -> 52`；
- 溢出：`rd_in=0xFFFFFFFF, rs1=2, rs2=3 -> 5`；
- 大数乘加：`rd_in=0, rs1=0xFFFFFFFF, rs2=0xFFFFFFFF -> 1`；
- 零乘数：`rd_in=10, rs1=0, rs2=7 -> 10`。

### 验收标准

1. `python3 custom_mac.py` 输出编码、解码和 golden 结果。
2. Icarus 仿真输出 `PASS: extra custom_mac cases`（或等价的 PASS）。
3. Verilator 对 `custom_mac.sv` 做 `--lint-only -Wall` 通过。
4. Yosys `synth_xilinx` 能综合，并记录 DSP/LUT/FF 资源。
5. 能解释每个编码字段和 `rd` 读改写的含义。
6. 能说清 LLVM 后端需要改哪些文件，以及本机为什么不能直接跑 RISC-V 汇编。

## 期望输出示例

Python 编码/解码/golden：

```text
word=0x0273028b
decode= {'funct7': 1, 'rs2': 7, 'rs1': 6, 'funct3': 0, 'rd': 5, 'opcode': 11}
golden(10, 6, 7)= 52
```

Icarus 仿真（扩展 testbench）：

```text
rd_in=0000000a rs1=00000006 rs2=00000007 -> rd_out=00000034 expected=00000034
rd_in=ffffffff rs1=00000002 rs2=00000003 -> rd_out=00000005 expected=00000005
rd_in=00000000 rs1=ffffffff rs2=ffffffff -> rd_out=00000001 expected=00000001
rd_in=0000000a rs1=00000000 rs2=00000007 -> rd_out=0000000a expected=0000000a
PASS: extra custom_mac cases
```

## 如果你卡住了

1. **先检查位段**：R-type 的 `rd` 在 `[11:7]`，`funct3` 在 `[14:12]`，`rs1` 在 `[19:15]`，`rs2` 在 `[24:20]`，`funct7` 在 `[31:25]`。写错一位，编码就会差很远。
2. **用公式反推**：`rd=5, rs1=6, rs2=7` 时，`0x01<<25 = 0x02000000`，`7<<20 = 0x00700000`，`6<<15 = 0x00030000`，`5<<7 = 0x00000280`，`opcode=0x0B`，相加得到 `0x0273028b`。
3. **注意 Python 的截断**：Python 整数不溢出，必须在 golden model 里显式 `& 0xFFFFFFFF`。
4. **注意 RTL 的位宽**：`rs1` 和 `rs2` 都是 32-bit，`rd_out` 也是 32-bit；Verilog 表达式会按目标位宽截断。用 64-bit 中间变量再截断也可以，但结果必须与 Python 一致。
5. **testbench 先做正常值，再做溢出**：先用 `(10,6,7)->52` 确认基本连接，再用 `0xFFFFFFFF` 检查截断。
6. **LLVM 部分先确认工具链**：运行 `llc --version`，看是否注册了 `riscv32`/`riscv64`。没有 RISC-V target 时，不要假装 `llvm-mc` 能汇编。

## 实现步骤建议

### Step 1：实现 Python 编码器/解码器/golden

- 用常量 `OPCODE_CUSTOM0=0x0B`、`FUNCT3_MAC=0b000`、`FUNCT7_MAC=0x01`；
- `encode_mac` 做范围检查 `0 <= reg < 32`；
- `decode` 用移位和掩码提取字段；
- `golden_mac` 做 32-bit 截断。

### Step 2：实现 RTL MAC 单元

- 组合逻辑 `assign rd_out = rd_in + (rs1 * rs2);`；
- 确认模块名和端口与 testbench 一致。

### Step 3：写多组 testbench

- 用 `check` 任务封装输入、等待组合稳定、比较输出；
- 覆盖正常值、溢出、大数乘加、零乘数；
- 打印每组的十六进制输入输出，便于定位。

### Step 4：运行仿真、lint 和综合

- Icarus：`iverilog -g2012 ...` + `vvp`；
- Verilator：`verilator --lint-only -Wall custom_mac.sv --top-module custom_mac`；
- Yosys：`synth_xilinx -top custom_mac; stat`。

### Step 5：LLVM 后端（guided）

- 在 `RISCVInstrInfo.td` 定义 `MAC`；
- 可选：在 `RISCVFeatures.td` 定义 feature；
- 构建启用 RISC-V 的 LLVM；
- 用 `llvm-mc -triple=riscv32 -mattr=+custom-mac -show-encoding` 检查编码；
- 用 inline asm 或 intrinsic 从 C/IR 发出 `mac`；
- 把机器码送入 RTL 或 ISS，与 Python golden 对拍。

## 完整参考解答

**写完再看。** 下面包含完整的 Python、RTL、testbench，以及 guided LLVM 后端说明。Python/RTL/testbench 已在当前环境实测；LLVM 后端未实测。

<details>
<summary>点开参考实现</summary>

### `custom_mac.py`

```python
#!/usr/bin/env python3
"""Encode/decode a toy RISC-V custom-0 MAC instruction.

Encoding: funct7=0x01, funct3=0b000, opcode=0x0B (custom-0).
Semantics: rd = (rd + rs1 * rs2) & 0xFFFFFFFF.
"""
OPCODE_CUSTOM0 = 0x0B
FUNCT3_MAC = 0b000
FUNCT7_MAC = 0x01

def encode_mac(rd: int, rs1: int, rs2: int) -> int:
    assert 0 <= rd < 32 and 0 <= rs1 < 32 and 0 <= rs2 < 32
    return ((FUNCT7_MAC << 25) | (rs2 << 20) | (rs1 << 15) |
            (FUNCT3_MAC << 12) | (rd << 7) | OPCODE_CUSTOM0)

def decode(word: int):
    return {
        "funct7": (word >> 25) & 0x7F,
        "rs2": (word >> 20) & 0x1F,
        "rs1": (word >> 15) & 0x1F,
        "funct3": (word >> 12) & 0x07,
        "rd": (word >> 7) & 0x1F,
        "opcode": word & 0x7F,
    }

def golden_mac(rd: int, rs1: int, rs2: int) -> int:
    return (rd + rs1 * rs2) & 0xFFFFFFFF

if __name__ == "__main__":
    word = encode_mac(rd=5, rs1=6, rs2=7)
    print(f"word=0x{word:08x}")
    print("decode=", decode(word))
    print("golden(10, 6, 7)=", golden_mac(10, 6, 7))
```

### `custom_mac.sv`

```systemverilog
module custom_mac (
    input  logic [31:0] rd_in,
    input  logic [31:0] rs1,
    input  logic [31:0] rs2,
    output logic [31:0] rd_out
);
    assign rd_out = rd_in + (rs1 * rs2);
endmodule
```

### `tb_custom_mac.sv`

```systemverilog
`timescale 1ns/1ps
module tb_custom_mac;
    logic [31:0] rd_in;
    logic [31:0] rs1;
    logic [31:0] rs2;
    logic [31:0] rd_out;

    custom_mac dut (.*);

    task automatic check(input logic [31:0] d,
                         input logic [31:0] a,
                         input logic [31:0] b,
                         input logic [31:0] exp);
        rd_in = d;
        rs1 = a;
        rs2 = b;
        #1;
        $display("rd_in=%08h rs1=%08h rs2=%08h -> rd_out=%08h expected=%08h",
                 d, a, b, rd_out, exp);
        if (rd_out !== exp) $fatal(1, "mismatch");
    endtask

    initial begin
        check(32'd10, 32'd6, 32'd7, 32'd52);
        check(32'hFFFFFFFF, 32'd2, 32'd3, 32'd5);
        check(32'd0, 32'hFFFFFFFF, 32'hFFFFFFFF, 32'd1);
        check(32'd10, 32'd0, 32'd7, 32'd10);
        $display("PASS: extra custom_mac cases");
        $finish;
    end
endmodule
```

**解答说明**：

- `encode_mac` 用 `assert` 检查寄存器编号范围；在真实工具里应该抛出异常或返回错误码，而不是只靠 `assert`。
- `decode` 返回字典，字段名和 RISC-V 规范一致，方便与 `llvm-mc` 输出对照。
- RTL 用一行组合逻辑实现；`rd_out` 是 32-bit，`rs1 * rs2` 和加法结果都按 32-bit 截断，与 Python 的 `& 0xFFFFFFFF` 一致。
- testbench 的 `check` 任务先赋值，再 `#1` 等组合逻辑稳定，然后比较；四组输入覆盖正常值、溢出、大数乘加和零乘数。
- `custom_mac` 没有时钟和复位，是纯组合单元；把它放进流水线时，需要额外的寄存器、转发和冒险控制。

</details>

## 实测验证记录

### Python 编码/解码/golden

```bash
python3 custom_mac.py
```

实测输出：

```text
word=0x0273028b
decode= {'funct7': 1, 'rs2': 7, 'rs1': 6, 'funct3': 0, 'rd': 5, 'opcode': 11}
golden(10, 6, 7)= 52
```

### Icarus 仿真

```bash
iverilog -g2012 -o sim.vvp custom_mac.sv tb_custom_mac.sv
vvp sim.vvp
```

实测输出：

```text
rd_in=0000000a rs1=00000006 rs2=00000007 -> rd_out=00000034 expected=00000034
rd_in=ffffffff rs1=00000002 rs2=00000003 -> rd_out=00000005 expected=00000005
rd_in=00000000 rs1=ffffffff rs2=ffffffff -> rd_out=00000001 expected=00000001
rd_in=0000000a rs1=00000000 rs2=00000007 -> rd_out=0000000a expected=0000000a
PASS: extra custom_mac cases
```

### Verilator lint

```bash
verilator --lint-only -Wall custom_mac.sv --top-module custom_mac
```

实测结果：通过，无错误。

### Yosys 综合统计

```bash
yosys -p "read_verilog -sv custom_mac.sv; synth_xilinx -top custom_mac; stat"
```

实测统计（Yosys 0.52 通用 Xilinx 映射）：

```text
Number of cells:                171
  CARRY4                          8
  DSP48E1                         3
  IBUF                           96
  LUT2                           32
  OBUF                           32
```

读法：

- 一个 32×32 乘法加 32-bit 加法，在 Yosys 的通用 Xilinx 映射下用了 3 个 `DSP48E1`、32 个 `LUT2` 和 8 个 `CARRY4`；
- 没有 `FDCE`，因为这是纯组合单元；
- 具体 DSP 数量会随器件、综合策略和流水线寄存器变化；真实 Fmax 需要 Vivado 实现报告；
- `IBUF`/`OBUF` 只是端口缓冲，不代表核心逻辑面积。

## LLVM 后端接入（guided，未实测）

本机的 LLVM 工具没有 RISC-V target：

```bash
/data/build-mlir/bin/llc --version
```

实测只看到 `amdgpu`、`nvptx`、`x86`，没有 `riscv32`/`riscv64`；本机也没有 `llvm-mc`。因此下面的步骤需要先构建启用 RISC-V 的 LLVM。

### 1. 在 TableGen 中定义指令

在 `llvm/lib/Target/RISCV/RISCVInstrInfo.td` 中，参照 `RVInstR` 和 `ALU_rr` 定义：

```tablegen
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def MAC : RVInstR<0b0000001, 0b000, OPC_CUSTOM_0,
                  (outs GPR:$rd), (ins GPR:$rd_in, GPR:$rs1, GPR:$rs2),
                  "mac", "$rd, $rs1, $rs2"> {
  let Constraints = "$rd = $rd_in";
}
```

要点：

- `funct7=0b0000001`、`funct3=0b000`、`opcode=OPC_CUSTOM_0`（即 `0x0B`）；
- `Constraints = "$rd = $rd_in"` 让读改写使用同一个物理寄存器；
- 如果希望用 `-mattr=+custom-mac` 控制，需要在 `RISCVFeatures.td` 定义 feature，并在指令上加 `let Predicates = [HasCustomMac];`；
- TableGen 会自动生成 MC 编码器、解码器和汇编器支持，具体生成的接口以当前 LLVM 版本为准。

### 2. 构建启用 RISC-V 的 LLVM

```bash
cmake -G Ninja -S llvm-project/llvm -B build-riscv \
  -DLLVM_TARGETS_TO_BUILD=RISCV \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build-riscv llc llvm-mc llvm-objdump
```

### 3. 汇编并检查编码

```bash
printf 'mac x5, x6, x7\n' > mac.s
build-riscv/bin/llvm-mc -triple=riscv32 -mattr=+custom-mac -show-encoding mac.s
```

期望编码：

```text
0x0273028b
```

如果输出不是这个值，先检查 `funct7/funct3/opcode/rd/rs1/rs2` 是否和 Python 编码器一致。

### 4. 从 C/IR 发出指令

最简单的路径是 inline asm：

```cpp
#include <cstdint>

std::uint32_t mac(std::uint32_t acc, std::uint32_t a, std::uint32_t b) {
    asm volatile("mac %0, %1, %2" : "+r"(acc) : "r"(a), "r"(b));
    return acc;
}
```

如果希望编译器自动识别 `acc + a * b` 并选择 `mac`，需要：

- 在 `llvm/include/llvm/IR/IntrinsicsRISCV.td` 定义 intrinsic（或使用自定义 intrinsic）；
- 在 `RISCVISelLowering.cpp` 中把 intrinsic 降到自定义 SDNode；
- 在 TableGen 中写 pattern，把该 SDNode 匹配到 `MAC`；
- 注意乘法和加法的位宽、符号和溢出语义必须与 `MAC` 一致，否则优化会改变程序行为。

### 5. 端到端对拍

1. Python 编码 `mac x5, x6, x7` 得到 `0x0273028b`；
2. `llvm-mc` 汇编同一指令，确认编码一致；
3. 把编码送入 RTL 执行单元（或先写一个简单 ISS 解码执行）；
4. 用 Python `golden_mac` 计算期望值，和 RTL/ISS 输出比较；
5. 随机生成 1000 组 `(rd, rs1, rs2)`，重复 1–4，记录不一致的用例。

本机没有 RISC-V LLVM，所以第 2–5 步中的 LLVM 部分未实测；Python/RTL 对拍已经实测。

## 测试用例

| `rd_in` | `rs1` | `rs2` | 期望 `rd_out` | 说明 |
|---|---|---|---|---|
| `10` | `6` | `7` | `52` | 正常值 |
| `0xFFFFFFFF` | `2` | `3` | `5` | 32-bit 溢出回绕 |
| `0` | `0xFFFFFFFF` | `0xFFFFFFFF` | `1` | `(-1)*(-1)=1` 模 `2^32` |
| `10` | `0` | `7` | `10` | 零乘数，保持原值 |
| `0` | `0` | `0` | `0` | 全零 |
| `5` | `6` | `7` | `47` | 编码 `rd=5,rs1=6,rs2=7` 对应的语义 |

编码用例：

| `rd` | `rs1` | `rs2` | 期望编码 |
|---|---|---|---|
| 5 | 6 | 7 | `0x0273028b` |
| 0 | 0 | 0 | `0x0200000b` |
| 31 | 31 | 31 | `0x03ff8f8b` |

最后一个编码可以用 Python 验证：`(1<<25)|(31<<20)|(31<<15)|(0<<12)|(31<<7)|0x0B = 0x03ff8f8b`。如果 LLVM 后端和 Python 编码器不一致，先对照这张表。

## 延伸挑战（加分）

- 把 `mac` 改成 `macs`（有符号乘加），比较有符号/无符号编码和溢出语义。
- 给 RTL 加时钟和流水线寄存器，变成 2 级流水线，并处理 RAW 冒险。
- 写一个简单的 RV32I ISS，把 `mac` 加进去，和 RTL 逐指令对拍。
- 在 LLVM 中定义 `int_riscv_mac` intrinsic，把 `acc + a*b` 自动降成 `mac`，并用 `llc -mtriple=riscv32 -mattr=+custom-mac` 检查生成的汇编。
- 把 `custom_mac` 接到 `architecture/cpu_design` 的 RISC-V core 中，跑一条包含 `mac` 的小程序。
- 用 Yosys `equiv_*` 检查“优化前/优化后”的 MAC 单元等价。

## 自我检核

- [ ] 能写出 `mac` 指令的编码公式，并手工算出 `rd=5, rs1=6, rs2=7` 的 `0x0273028b`。
- [ ] 能解释 `rd` 为什么是读改写，以及 `Constraints = "$rd = $rd_in"` 的作用。
- [ ] 能解释 Python 的 `& 0xFFFFFFFF` 和 RTL 的 32-bit 截断为什么必须一致。
- [ ] 能说出 testbench 四组输入分别覆盖什么边界。
- [ ] 能读懂 Yosys 的 `DSP48E1`、`LUT2`、`CARRY4` 统计。
- [ ] 能说出 LLVM RISC-V 后端至少三个需要修改的位置。
- [ ] 知道本机为什么不能直接跑 `llvm-mc`/`llc -mtriple=riscv32`，以及如何构建启用 RISC-V 的 LLVM。

## 延伸阅读

- **[The RISC-V Instruction Set Manual](https://github.com/riscv/riscv-isa-manual)** — RISC-V International
  - **读哪里**：Unprivileged ISA 的 R-type 编码、`custom-0`/`custom-1` opcode 空间和扩展约定。
  - **能学到什么**：自定义指令编码的合法范围、保留空间和与标准扩展的兼容规则。
  - **和本章的关联**：`mac` 的 `funct7/funct3/opcode` 必须在 `custom-0` 空间内合法且不冲突。

- **[LLVM TableGen Programmer's Reference](https://llvm.org/docs/TableGen/)** — LLVM 项目
  - **读哪里**：Instruction definition、operand constraints、`let` 绑定和 MC 相关部分。
  - **能学到什么**：如何用 TableGen 定义指令、约束读改写操作数，并生成编码器/解码器。
  - **和本章的关联**：本章的 `MAC` TableGen 片段和 `Constraints` 需要这份文档才能落地。

- **[LLVM Code Generator](https://llvm.org/docs/CodeGenerator.html)** — LLVM 项目
  - **读哪里**：Instruction Selection、MC Layer、Register Allocation 和 Scheduling 章节。
  - **能学到什么**：从 IR 到机器码的完整流程，以及自定义指令在 selection/MC 层的位置。
  - **和本章的关联**：inline asm 和 intrinsic 两条路径分别对应 MC 层和 instruction selection 层。

- **[Yosys Command Reference](https://yosyshq.readthedocs.io/projects/yosys/en/latest/cmd_ref.html)** — YosysHQ
  - **读哪里**：`synth_xilinx`、`stat`、`equiv_*` 和 `sat` 命令条目。
  - **能学到什么**：如何综合自定义 RTL、读取资源统计，以及用形式方法检查等价性。
  - **和本章的关联**：本章的 `synth_xilinx` 资源统计和 Ch 11 的等价检查都来自这些命令。

- **仓库内相关课程**：
  - [CPU Design](../../architecture/cpu_design/README.md)：从单周期 RV32I 到五级流水线，适合把 `mac` 接进一个真正的 RISC-V core。
  - [Compiler Backend](../../compilers/compiler_backend/README.md)：LLVM 后端、指令选择、寄存器分配和 MC 层的系统课程，适合继续深入自定义指令。

下一章是 Final Project：把 Toy DSL、tiling 调度、2×2 AXI4-Stream GEMM、验证和指标报告串成一个端到端加速器编译器原型。

→ [Final Project 端到端 Toy DSL/MLIR → GEMM 加速器 → 验证与指标](./final-project-end-to-end-accelerator-compiler.md)
