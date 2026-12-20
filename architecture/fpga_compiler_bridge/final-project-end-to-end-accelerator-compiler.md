# Final Project — 端到端 Toy DSL/MLIR → GEMM 加速器 → 验证与指标

> **目标**：把整门课串成一个可运行的加速器编译器原型。输入一个 Toy GEMM DSL，编译器完成解析、合法性检查、golden model、tile 调度和代码生成；生成的调度与存储镜像驱动 Practice B 的 2×2 AXI4-Stream GEMM RTL；最后用 Icarus/Verilator/Yosys 验证功能、统计周期和资源，并输出一份诚实的指标报告。

> **环境**：Ubuntu 24.04（Linux x86_64）；Python 3.14.4、Icarus Verilog 12.0、Verilator 5.032、Yosys 0.52。HLS、CIRCT、Calyx、Vivado 是可选扩展；本机没有这些工具，因此主线不依赖它们。

## 背景与动机

前面的章节分别解决了不同问题：

- Ch 1–6：FPGA 资源、RTL、握手、FIFO、AXI、时序、CDC、DMA 和存储层次；
- Ch 7：roofline、tiling、算术强度和片上存储预算；
- Ch 8–9：HLS 调度、II、dataflow、接口和 DSE；
- Ch 10：MLIR/CIRCT/Calyx 的硬件 IR 与 lowering；
- Ch 11 与 Practice D：形式验证、自定义指令和软硬件闭环；
- Practice B：可综合、可自检的 2×2 AXI4-Stream GEMM。

Final Project 要把这些点连成一条线：**从算法/IR 到硬件配置和调度，再到仿真、验证和指标**。这正是一个加速器编译器工程师的日常工作：不是只写一个 pass，也不是只写一个 RTL 模块，而是保证语义、映射、接口、验证和性能数据一致。

本项目的基线目标很克制：编译器面向 Practice B 的 2×2 流式引擎，生成 tile 调度、存储镜像、参数文件和 testbench，并用它跑通 4×4×2 的 GEMM。K 维分块、多引擎并行、HLS 后端和 MLIR 前端作为扩展。基线能完整运行、验证和报告，扩展则留给你继续深入。

## 项目目标与范围

### 基线目标

输入一个 Toy DSL 文件：

```text
gemm matmul_4x4x2 {
  shape = 4,4,2
  dtype = i8
  acc = i32
  tile = 2
  parallel = 1
}
```

编译器输出：

- `build/a.mem`、`build/b.mem`：A/B 的十六进制存储镜像；
- `build/c_expected.mem`：golden model 计算出的 C；
- `build/gemm_params.svh`：M/N/K/TILE/PARALLEL 和数组长度；
- `build/schedule.json`：每个输出 tile 的坐标、A/B/C 基址和步长；
- `build/report.md`：FLOPs、ideal bytes、AI、tile 数、理想周期和 tile 调度表；
- `build/sim.vvp`：由 Icarus 生成的仿真可执行文件。

然后运行通用 testbench `tb_tiled_gemm.sv`，把每个 2×2 tile 通过 AXI4-Stream 送入 Practice B 的 `axi_stream_gemm2x2`，对 4 个输出做反压，并和 `c_expected.mem` 比较。

### 基线约束

- `dtype = i8`，`acc = i32`；
- `tile = 2`，`parallel = 1`；
- `K = 2`（一个 K tile，不做 K 维累加）；
- `M` 和 `N` 必须是 2 的倍数；
- 目标引擎固定为 `axi_stream_gemm2x2`，它按行优先接收 A tile 和 B tile，输出 4 个 32-bit 结果。

超出约束的输入必须给出明确诊断，而不是悄悄生成错误代码。例如 `K=4` 应该报错：

```text
error: baseline target supports K=2 only; K tiling is an extension
```

### 非目标（作为扩展）

- 完整的 MLIR 方言和 lowering；
- K 维分块与部分和累加；
- 多引擎并行和 tile 级流水；
- HLS C++ 后端；
- 自定义指令后端；
- 上板和真实 Fmax 测量。

这些扩展会在后面的“延伸挑战”里列出，主线先把最小闭环做扎实。

## 交付物与目录结构

建议的目录：

```text
fpga-gemm-compiler/
├── examples/
│   └── gemm_4x4x2.gemm
├── gemm_compiler.py
├── axi_stream_gemm2x2.sv        # 从 Practice B 复制
├── tb_tiled_gemm.sv
├── run_demo.sh
└── build/                       # 编译器生成，不提交
    ├── a.mem
    ├── b.mem
    ├── c_expected.mem
    ├── gemm_params.svh
    ├── schedule.json
    ├── report.md
    └── sim.vvp
```

交付物要求：

1. `gemm_compiler.py` 能在 Python 3.14 下运行，无第三方依赖；
2. `run_demo.sh` 一条命令完成编译、仿真和 PASS 输出；
3. `tb_tiled_gemm.sv` 能读取生成的 mem 文件和参数文件，并施加输出反压；
4. `axi_stream_gemm2x2.sv` 复用 Practice B 的实现，不修改协议语义；
5. `report.md` 至少包含 shape、tile 数、FLOPs、ideal bytes、AI、理想周期、tile 调度和已知限制；
6. 错误 DSL 输入必须返回非零退出码和可读诊断。

## Toy DSL 规格

### 语法

- 以 `#` 开头的行是注释，行尾 `#` 之后也是注释；
- 第一行：`gemm <name> {`，`name` 是合法标识符；
- 中间是 `key = value`，每行一个字段；
- 最后一行：`}`；
- 必填字段：`shape`、`dtype`、`acc`、`tile`、`parallel`。

示例：

```text
# Toy GEMM DSL for the baseline 2x2 streaming engine.
gemm matmul_4x4x2 {
  shape = 4,4,2
  dtype = i8
  acc = i32
  tile = 2
  parallel = 1
}
```

### 合法性检查

| 检查 | 规则 | 失败信息示例 |
|---|---|---|
| 语法 | 第一行 `gemm <name> {`，最后有 `}` | `first line must be: gemm <name> {` |
| 字段 | 五个必填字段齐全，不能重复 | `missing fields: ['shape']` |
| shape | 三个正整数 `M,N,K` | `shape must contain three positive integers` |
| dtype/acc | 基线只支持 `i8` / `i32` | `baseline target supports dtype=i8 and acc=i32 only` |
| tile | 基线只支持 `2` | `baseline target supports tile=2 only` |
| parallel | 基线只支持 `1` | `baseline target supports parallel=1 only` |
| K | 基线只支持 `2` | `baseline target supports K=2 only; K tiling is an extension` |
| 整除 | `M % 2 == 0` 且 `N % 2 == 0` | `M and N must be multiples of tile=2` |

合法性检查是编译器 pass 的一部分：**先验证，再生成**。不要等仿真失败后才发现输入不合法。

## 编译器 pass 设计

```
.gemm 文件
   │
   ▼
[1] parse       → 字段字典
   │
   ▼
[2] legalize    → 检查目标约束，失败即返回诊断
   │
   ▼
[3] golden      → 生成 A/B/C 矩阵和 c_expected
   │
   ▼
[4] schedule    → 枚举 (ti, tj)，计算 a_base/b_base/c_base/b_stride
   │
   ▼
[5] emit        → a.mem / b.mem / c_expected.mem / gemm_params.svh / schedule.json / report.md
   │
   ▼
[6] simulate    → Icarus + tb_tiled_gemm.sv，逐 tile 对拍
```

这个流程和 Ch 10 的 MLIR lowering 有对应关系：

- `parse/legalize` 类似前端和合法性检查；
- `schedule` 类似 tiling pass，决定每个输出 tile 的坐标和地址；
- `emit` 类似代码生成，把 IR 变成内存镜像、参数和调度文件；
- `simulate` 类似后端验证，用 golden model 检查生成结果。

区别在于本项目的“目标机器”是固定的 2×2 流式引擎，所以编译器生成的是**调度和数据布局**，不是任意 RTL。你可以把它看成“面向固定加速器的 retargetable schedule compiler”。

## 分阶段里程碑

### M0：环境与基线（0.5 天）
- 复制 Practice B 的 `axi_stream_gemm2x2.sv`，跑通 Icarus、Verilator lint、Yosys `synth_xilinx`。
- 记录基线资源：1 个 `DSP48E1`、233 个 `FDCE`、158 个 LUT 原语、0 个 BRAM。
- 退出标准：仿真输出 `PASS: 2x2 AXI-Stream GEMM`，能解释 4 个状态和 8 次乘加分时执行。

### M1：解析器与 golden model（1 天）
- 实现 `parse_dsl`、`legalize`、`make_matrices`。
- 用确定性公式生成 A/B，计算 `c[i,j]` 并按 32-bit 保存；非法 DSL 返回非零退出码和诊断。
- 退出标准：`K=4` 返回 `error: baseline target supports K=2 only; K tiling is an extension`；手算 `C[0,0]=30`、`C[3,3]=1770` 与程序一致。

### M2：调度与代码生成（1 天）
- 枚举输出 tile `(ti,tj)`，计算 `a_base=(ti*2)*K`、`b_base=tj*2`、`b_stride=N`、`c_base=(ti*2)*N+tj*2`。
- 生成 `a.mem`、`b.mem`、`c_expected.mem`、`gemm_params.svh`、`schedule.json`、`report.md`。
- 统计 FLOPs、ideal bytes、AI、tile 数和理想周期（每 tile 20 拍）。
- 退出标准：4×4×2 输出 4 个 tile、FLOPs=64、ideal bytes=80、AI=0.80、ideal cycles=80；`8×4×2` 输出 8 个 tile。

### M3：RTL 集成与生成 testbench（1–2 天）
- 写 `tb_tiled_gemm.sv`，用 `` `include "gemm_params.svh" `` 和 `$readmemh` 读取参数和 mem 文件。
- 按 tile 发送 2×2 A/B，接收 4 个 C，检查数值和 `m_tlast`，并在接收前拉低 `m_tready` 两拍制造反压。
- 退出标准：`run_demo.sh` 输出 `PASS: tiled GEMM, tiles=4, cycles=106`；能解释 106 与理想 80 的差异。

### M4：验证与错误路径（1 天）
- 跑 Icarus、Verilator lint、Yosys `synth_xilinx`；测试 `K=4`、`tile=4`、`dtype=f16`、缺字段。
- 测试全零、255、连续帧；给 `axi_stream_gemm2x2` 写反压保持断言；可选做 Yosys `equiv_*` 子模块等价。
- 退出标准：正常和错误路径都有可复现输出；能说出至少三个仿真盲区及形式验证能补什么。

### M5：指标报告与 roofline（1 天）
- 在 `report.md` 记录 shape、tile 数、FLOPs、ideal bytes、AI、理想/仿真周期和资源。
- 用 Ch 7 公式解释 4×4×2 的 AI 为什么只有 0.80；扩展到 64³ 或 256³ 讨论瓶颈变化。
- 明确标注 Fmax 需要 Vivado，不在本机伪造。
- 退出标准：报告包含完整指标、已知限制和“模型/实测”区分。

### M6：可选扩展（2–5 天）
- 选择一个方向：K 分块、多引擎并行、HLS 后端、MLIR 前端、自定义指令或上板。
- 退出标准：扩展有独立测试、指标对比和边界说明，不破坏基线回归。

## 期望输出示例

### 编译输出

```text
compiled matmul_4x4x2 -> build
tiles=4 flops=64
```

### `build/report.md`

```markdown
# Compile report: matmul_4x4x2

- shape: M=4, N=4, K=2
- dtype: i8 -> i32
- tile: 2, parallel: 1
- output tiles: 4
- FLOPs: 64
- ideal bytes: 80
- arithmetic intensity: 0.80 FLOP/byte
- ideal FSM cycles (no backpressure): 80

## Tile schedule

- tile (0,0): a_base=0, b_base=0, b_stride=4, c_base=0
- tile (0,1): a_base=0, b_base=2, b_stride=4, c_base=2
- tile (1,0): a_base=4, b_base=0, b_stride=4, c_base=8
- tile (1,1): a_base=4, b_base=2, b_stride=4, c_base=10
```

### 仿真输出

```text
tile(0,0) C[0,0]=30
tile(0,0) C[0,1]=85
tile(0,0) C[1,0]=93
tile(0,0) C[1,1]=302
tile(0,1) C[0,2]=140
tile(0,1) C[0,3]=195
tile(0,1) C[1,2]=511
tile(0,1) C[1,3]=720
tile(1,0) C[2,0]=156
tile(1,0) C[2,1]=519
tile(1,0) C[3,0]=219
tile(1,0) C[3,1]=736
tile(1,1) C[2,2]=882
tile(1,1) C[2,3]=1245
tile(1,1) C[3,2]=1253
tile(1,1) C[3,3]=1770
PASS: tiled GEMM, tiles=4, cycles=106
tb_tiled_gemm.sv:85: $finish called at 1056000 (1ps)
```

### 错误输入示例

```text
$ python3 gemm_compiler.py examples/bad_k.gemm -o build_bad
error: baseline target supports K=2 only; K tiling is an extension
```

## 如果你卡住了

1. **先确认矩阵公式**：`a[i,k] = (i*7 + k*3 + 1) & 0xFF`，`b[k,j] = (k*5 + j*11 + 2) & 0xFF`。用 Python 手算 `C[0,0]`，确认是 30。
2. **检查 tile 地址**：对于 `(ti,tj)`，A tile 从第 `2*ti` 行开始，B tile 从第 `2*tj` 列开始，C tile 从第 `2*ti` 行、第 `2*tj` 列开始。B 的列访问需要 `b_stride=N`。
3. **检查输入顺序**：引擎先收 A 的 4 个字节（行优先），再收 B 的 4 个字节（行优先），第 8 个字节 `s_tlast=1`。如果顺序反了，结果会完全不同。
4. **检查反压逻辑**：`recv_word` 在拉高 `m_tready` 前先拉低两拍，确保引擎在 `OUTPUT` 状态保持数据；拉高后等 `m_tvalid`，捕获数据，再 `tick()`，最后拉低。
5. **检查 `$readmemh` 路径**：在 `build/` 目录里运行 `vvp`，或者把 mem 文件路径写对；Icarus 找不到文件时会读到 X。
6. **检查周期统计**：`always @(posedge clk) cycles <= cycles + 1;` 会把复位和反压都算进去；理想周期 80 只计算状态机本身的 20 拍/tile，两者不是同一个口径。

## 完整参考实现

**写完再看。** 下面的 Python 编译器、SV testbench 和演示脚本已经在当前环境实测通过。

<details>
<summary>点开参考实现</summary>

### `examples/gemm_4x4x2.gemm`

内容就是“Toy DSL 规格”中的 7 行示例；把它保存到 `examples/gemm_4x4x2.gemm`。

### `gemm_compiler.py`

```python
#!/usr/bin/env python3
"""Compile a tiny GEMM DSL to a tile schedule, mem files, and SV params."""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path

DSL_RE = re.compile(r"^gemm\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{$")

def parse_dsl(text: str) -> dict:
    lines = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            lines.append(line)
    if not lines:
        raise ValueError("empty DSL file")
    m = DSL_RE.match(lines[0])
    if not m:
        raise ValueError("first line must be: gemm <name> {")
    name = m.group(1)
    fields: dict[str, str] = {}
    closed = False
    for line in lines[1:]:
        if line == "}":
            closed = True
            break
        if "=" not in line:
            raise ValueError(f"expected key = value, got: {line}")
        key, value = (part.strip() for part in line.split("=", 1))
        if key in fields:
            raise ValueError(f"duplicate field: {key}")
        fields[key] = value
    if not closed:
        raise ValueError("missing closing }")
    required = {"shape", "dtype", "acc", "tile", "parallel"}
    missing = required - fields.keys()
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")
    try:
        shape = tuple(int(x) for x in fields["shape"].split(","))
    except ValueError as exc:
        raise ValueError("shape must be M,N,K") from exc
    if len(shape) != 3 or any(x <= 0 for x in shape):
        raise ValueError("shape must contain three positive integers")
    tile = int(fields["tile"])
    parallel = int(fields["parallel"])
    cfg = {
        "name": name, "M": shape[0], "N": shape[1], "K": shape[2],
        "dtype": fields["dtype"], "acc": fields["acc"],
        "tile": tile, "parallel": parallel,
    }
    legalize(cfg)
    return cfg

def legalize(cfg: dict) -> None:
    if cfg["dtype"] != "i8" or cfg["acc"] != "i32":
        raise ValueError("baseline target supports dtype=i8 and acc=i32 only")
    if cfg["tile"] != 2:
        raise ValueError("baseline target supports tile=2 only")
    if cfg["parallel"] != 1:
        raise ValueError("baseline target supports parallel=1 only")
    if cfg["K"] != 2:
        raise ValueError("baseline target supports K=2 only; K tiling is an extension")
    if cfg["M"] % 2 or cfg["N"] % 2:
        raise ValueError("M and N must be multiples of tile=2")

def make_matrices(cfg: dict):
    M, N, K = cfg["M"], cfg["N"], cfg["K"]
    a = [((i * 7 + k * 3 + 1) & 0xFF) for i in range(M) for k in range(K)]
    b = [((k * 5 + j * 11 + 2) & 0xFF) for k in range(K) for j in range(N)]
    c = []
    for i in range(M):
        for j in range(N):
            c.append(sum(a[i * K + k] * b[k * N + j] for k in range(K)) & 0xFFFFFFFF)
    return a, b, c

def schedule(cfg: dict):
    M, N, K, T = cfg["M"], cfg["N"], cfg["K"], cfg["tile"]
    tiles = []
    for ti in range(M // T):
        for tj in range(N // T):
            tiles.append({
                "ti": ti, "tj": tj,
                "a_base": (ti * T) * K,
                "b_base": tj * T,
                "c_base": (ti * T) * N + tj * T,
                "a_rows": T, "b_cols": T, "b_stride": N,
            })
    return tiles

def metrics(cfg: dict, tiles: list) -> dict:
    M, N, K = cfg["M"], cfg["N"], cfg["K"]
    flops = 2 * M * N * K
    bytes_ideal = M * K + K * N + 4 * M * N
    ai = flops / bytes_ideal
    ideal_cycles = len(tiles) * 20  # 4 A + 4 B + 8 compute + 4 output
    return {
        "flops": flops, "ideal_bytes": bytes_ideal, "ai": ai,
        "tile_count": len(tiles), "ideal_cycles": ideal_cycles,
    }

def emit(cfg: dict, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    a, b, c = make_matrices(cfg)
    tiles = schedule(cfg)
    met = metrics(cfg, tiles)
    (outdir / "a.mem").write_text("\n".join(f"{x:02x}" for x in a) + "\n")
    (outdir / "b.mem").write_text("\n".join(f"{x:02x}" for x in b) + "\n")
    (outdir / "c_expected.mem").write_text("\n".join(f"{x:08x}" for x in c) + "\n")
    params = (
        f"localparam int M = {cfg['M']};\n"
        f"localparam int N = {cfg['N']};\n"
        f"localparam int K = {cfg['K']};\n"
        f"localparam int TILE = {cfg['tile']};\n"
        f"localparam int PARALLEL = {cfg['parallel']};\n"
        f"localparam int A_ELEMS = M * K;\n"
        f"localparam int B_ELEMS = K * N;\n"
        f"localparam int C_ELEMS = M * N;\n"
    )
    (outdir / "gemm_params.svh").write_text(params)
    manifest = {
        "name": cfg["name"], "shape": {"M": cfg["M"], "N": cfg["N"], "K": cfg["K"]},
        "dtype": cfg["dtype"], "acc": cfg["acc"], "tile": cfg["tile"],
        "parallel": cfg["parallel"], "tiles": tiles, "metrics": met,
    }
    (outdir / "schedule.json").write_text(json.dumps(manifest, indent=2) + "\n")
    report = [
        f"# Compile report: {cfg['name']}", "",
        f"- shape: M={cfg['M']}, N={cfg['N']}, K={cfg['K']}",
        f"- dtype: {cfg['dtype']} -> {cfg['acc']}",
        f"- tile: {cfg['tile']}, parallel: {cfg['parallel']}",
        f"- output tiles: {met['tile_count']}",
        f"- FLOPs: {met['flops']}",
        f"- ideal bytes: {met['ideal_bytes']}",
        f"- arithmetic intensity: {met['ai']:.2f} FLOP/byte",
        f"- ideal FSM cycles (no backpressure): {met['ideal_cycles']}",
        "", "## Tile schedule", "",
    ]
    for t in tiles:
        report.append(
            f"- tile ({t['ti']},{t['tj']}): a_base={t['a_base']}, "
            f"b_base={t['b_base']}, b_stride={t['b_stride']}, c_base={t['c_base']}"
        )
    (outdir / "report.md").write_text("\n".join(report) + "\n")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dsl", type=Path)
    ap.add_argument("-o", "--outdir", type=Path, default=Path("build"))
    args = ap.parse_args()
    try:
        cfg = parse_dsl(args.dsl.read_text())
    except ValueError as exc:
        print(f"error: {exc}")
        return 1
    emit(cfg, args.outdir)
    print(f"compiled {cfg['name']} -> {args.outdir}")
    print(f"tiles={len(schedule(cfg))} flops={metrics(cfg, schedule(cfg))['flops']}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```

### `tb_tiled_gemm.sv`

```systemverilog
`timescale 1ns/1ps
module tb_tiled_gemm;
    `include "gemm_params.svh"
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

    logic [7:0] a [0:A_ELEMS-1];
    logic [7:0] b [0:B_ELEMS-1];
    logic [31:0] c_expected [0:C_ELEMS-1];
    logic [31:0] got;
    logic got_last;
    int cycles = 0;

    axi_stream_gemm2x2 dut (.*);
    always #5 clk = ~clk;
    always @(posedge clk) cycles <= cycles + 1;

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

    task automatic recv_word;
        // Hold m_tready low for two cycles to exercise output backpressure.
        m_tready = 1'b0;
        repeat (2) tick();
        m_tready = 1'b1;
        while (!m_tvalid) tick();
        got = m_tdata;
        got_last = m_tlast;
        tick();
        m_tready = 1'b0;
    endtask

    initial begin
        $readmemh("a.mem", a);
        $readmemh("b.mem", b);
        $readmemh("c_expected.mem", c_expected);

        #1 rst_n = 1'b0; #1; #19 rst_n = 1'b1;

        for (int ti = 0; ti < M / TILE; ti++) begin
            for (int tj = 0; tj < N / TILE; tj++) begin
                for (int r = 0; r < TILE; r++) begin
                    for (int k = 0; k < TILE; k++) begin
                        send_byte(a[(ti * TILE + r) * K + k], 1'b0);
                    end
                end
                for (int k = 0; k < TILE; k++) begin
                    for (int c = 0; c < TILE; c++) begin
                        send_byte(b[k * N + (tj * TILE + c)],
                                  (k == TILE - 1 && c == TILE - 1));
                    end
                end
                for (int r = 0; r < TILE; r++) begin
                    for (int c = 0; c < TILE; c++) begin
                        recv_word();
                        $display("tile(%0d,%0d) C[%0d,%0d]=%0d",
                                 ti, tj, ti * TILE + r, tj * TILE + c, got);
                        if (got !== c_expected[(ti * TILE + r) * N + (tj * TILE + c)])
                            $fatal(1, "mismatch");
                        if (got_last !== (r == TILE - 1 && c == TILE - 1))
                            $fatal(1, "tlast mismatch");
                    end
                end
            end
        end
        $display("PASS: tiled GEMM, tiles=%0d, cycles=%0d",
                 (M / TILE) * (N / TILE), cycles);
        $finish;
    end

    initial begin
        #100000;
        $fatal(1, "timeout");
    end
endmodule
```

### `run_demo.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

python3 gemm_compiler.py examples/gemm_4x4x2.gemm -o build
iverilog -g2012 -I build -o build/sim.vvp \
  axi_stream_gemm2x2.sv tb_tiled_gemm.sv
(cd build && vvp sim.vvp)
```

**解答说明**：

- 编译器用确定性公式生成 A/B，避免每次运行输入不同；C 由 Python 直接计算，作为 golden model。
- `schedule()` 只负责 tile 坐标和地址，不负责生成 RTL；这是“面向固定引擎的调度编译器”。
- `emit()` 同时输出机器可读的 `schedule.json` 和人类可读的 `report.md`，方便后续接 HLS/MLIR 后端。
- testbench 用 `` `include "gemm_params.svh" `` 和 `$readmemh` 解耦编译器和 RTL；换 shape 时重新编译 DSL，不用手改 testbench。
- `recv_word` 每次拉低 `m_tready` 两拍，模拟下游反压；这会让仿真周期高于理想周期，但也验证了 AXI4-Stream 的保持语义。
- `tb_tiled_gemm.sv` 把 `a.mem`/`b.mem`/`c_expected.mem` 当作内存镜像；如果 Icarus 找不到文件，会读入 X，导致 mismatch 或 `$fatal`。

</details>

## 测试用例

| 输入/场景 | 预期输出 | 说明 |
|---|---|---|
| `gemm_4x4x2.gemm` | `PASS: tiled GEMM, tiles=4, cycles=106` | 基线正常路径 |
| `shape = 8,4,2` | tile 数 8，全部 32 个输出匹配 | 更大 M |
| `shape = 4,8,2` | tile 数 8，B 步长变为 8 | 更大 N，检查 `b_stride` |
| `shape = 4,4,4` | `error: baseline target supports K=2 only` | 非法 K |
| `tile = 4` | `error: baseline target supports tile=2 only` | 非法 tile |
| `parallel = 2` | `error: baseline target supports parallel=1 only` | 非法 parallel |
| `dtype = f16` | `error: baseline target supports dtype=i8 and acc=i32 only` | 非法 dtype |
| 缺少 `shape` 字段 | `error: missing fields: ['shape']` | 语法/字段检查 |
| 输出反压 2 拍 | 数值和 `m_tlast` 仍然正确 | AXI4-Stream 保持语义 |
| 连续运行两次 | 第二次仍 PASS，不依赖上一次 build 目录 | 可重复性 |

## 验收标准

- [ ] `python3 gemm_compiler.py examples/gemm_4x4x2.gemm -o build` 成功，生成 6 个文件。
- [ ] `run_demo.sh` 一条命令完成编译和仿真，输出 `PASS: tiled GEMM, tiles=4, cycles=106`。
- [ ] `build/report.md` 包含 shape、tile 数、FLOPs、ideal bytes、AI、理想周期和 tile 调度。
- [ ] `build/schedule.json` 包含 4 个 tile 的坐标和地址。
- [ ] 非法 DSL 输入返回非零退出码和可读诊断。
- [ ] Verilator 对 `axi_stream_gemm2x2.sv` lint 通过。
- [ ] Yosys `synth_xilinx` 资源统计已记录，且明确标注是 Yosys 估算而非 Vivado Fmax。
- [ ] 报告里没有把模型数字、理想周期或 Yosys 统计写成“实测 Fmax/实测吞吐”。
- [ ] 能解释理想周期 80 和仿真周期 106 的差异。
- [ ] 能说出至少两个基线限制和对应的扩展方向。

## 指标报告模板

```markdown
# GEMM Accelerator Report

## 功能与输入
- DSL: <file>; shape M=..., N=..., K=...; dtype i8 -> i32; tile 2, parallel 1
## 调度与计算
- output tiles: ...
- FLOPs: ...; ideal bytes: ...; AI: ... FLOP/byte
- ideal FSM cycles: ...; simulated cycles: ...（含反压）
- throughput: ...（写清频率假设）
## 资源与时序（Yosys 0.52, synth_xilinx）
- LUT: ...; FF: ...; BRAM: ...; DSP: ...; Estimated LCs: ...
- Fmax: N/A（本机无 Vivado；不得填猜测值）
## 验证
- Icarus: PASS; Verilator lint: PASS; 错误路径: PASS; 形式验证: <if any>
## 已知限制
- K=2 only; single 2x2 engine; Yosys estimates, not final implementation
```

指标口径：

- FLOPs = `2*M*N*K`；4×4×2 为 64。
- ideal bytes = `M*K + K*N + 4*M*N`；4×4×2 为 80（C 的 int32 输出占 64 字节）。
- AI = 0.80；K 小、复用少、输出字节占比高。
- 理想周期 = 4 tile × 20 拍 = 80；仿真周期 106 含反压、复位和握手开销。
- 资源来自 Practice B 的 Yosys 统计；Fmax 需 Vivado，写 `N/A`。

## 延伸挑战（加分）

1. **K 分块**：把 `K` 扩展到 4/8，修改 RTL 支持部分和输入，或让 testbench 在主机侧累加每个 K tile 的部分和；编译器生成 K tile 调度。
2. **多引擎并行**：实例化 2/4 个 `axi_stream_gemm2x2`，编译器把输出 tile 分配到不同引擎；比较吞吐和资源。
3. **HLS 后端**：生成 HLS C++ kernel 和 Tcl，和 RTL 基线比较资源、周期和开发成本（参考 Practice C）。
4. **MLIR 前端**：用 `linalg.matmul` 或自定义 dialect 表示 GEMM，写一个 tiling pass 生成 `schedule.json`；参考 Ch 10。
5. **自定义指令**：把 Practice D 的 `mac` 接到一个简单 RV32I core，让编译器把一部分乘加降成自定义指令。
6. **上板**：把设计接到开发板 AXI4-Stream/DMA，记录真实 Fmax、吞吐和功耗；明确区分仿真和实测。
7. **形式验证**：用 Yosys `equiv_*` 或 SymbiYosys 检查 MAC 子模块和握手不变量；参考 Ch 11。

## 自我检核

- [ ] 能画出从 `.gemm` 到 `schedule.json`、`a.mem`、`tb_tiled_gemm.sv` 和仿真结果的完整流程。
- [ ] 能解释 `a_base`、`b_base`、`b_stride`、`c_base` 的计算。
- [ ] 能解释为什么 `ideal cycles=80`、`simulated cycles=106`，以及两者口径差异。
- [ ] 能算出 4×4×2 的 FLOPs、ideal bytes 和 AI，并解释为什么 AI 只有 0.80。
- [ ] 能说出基线限制和至少两个扩展方向。
- [ ] 能区分 Yosys 资源估算、模型吞吐和真实 Fmax。
- [ ] 能在不伪造数据的前提下写一份诚实的指标报告。

## 延伸阅读

- **[Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785)** — Williams et al.，CACM 2009
  - 读 arithmetic intensity 和 roofline；解释 `report.md` 的 FLOPs、bytes、AI 和瓶颈判断。
- **[TVM: An Automated End-to-End Optimizing Compiler for Deep Learning](https://www.usenix.org/conference/osdi18/presentation/chen)** — Chen et al.，OSDI 2018
  - 读 schedule、tiling、memory hierarchy 和 auto-tuning；对照本项目的 `schedule()`，看编译器如何搜索设计空间。
- **[CIRCT 文档](https://circt.llvm.org/docs/)** — CIRCT 项目
  - 读 HW/Comb/Seq/Handshake/SV 方言；把 `schedule.json` 和 mem 文件接到真正的硬件 IR。
- **[Vitis HLS User Guide (UG1399)](https://docs.amd.com/r/en-US/ug1399-vitis-hls)** — AMD/Xilinx
  - 读 Dataflow、Interfaces、Loop Pipelining、Array Partitioning；支撑 HLS 后端和 Practice C 对比。
- **[Gemmini: Enabling Systematic Deep-Learning Architecture Evaluation via Full-Stack Integration](https://doi.org/10.1109/DAC18074.2021.9586216)** — Genc et al.，DAC 2021
  - 读架构参数、数据流、存储层次和全栈评估；对照本项目的简化 DSE 和指标报告。
- **仓库内课程**：[MLIR Core](../../compilers/mlir_core/README.md)、[Compiler Backend](../../compilers/compiler_backend/README.md)、[CPU Design](../../architecture/cpu_design/README.md)。

Final Project 完成后，你已经拥有一个可复现的端到端作品：从 DSL 到调度、从 RTL 到仿真、从验证到指标报告。接下来可以选一个方向深入：HLS/DSE、MLIR/CIRCT 硬件编译器、形式验证，或者自定义指令与处理器微架构。

→ [返回课程首页](./README.md)
