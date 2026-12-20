# Ch 8 — HLS 编译流程：调度、II、pipeline、unroll、array partition

> **目标**：把 HLS 看成编译器，而不是“把 C++ 自动变成 FPGA”的黑盒。理解 HLS 的前端、依赖分析、调度、资源绑定和 RTL 生成，能解释 `II`、`latency`、`pipeline`、`unroll`、`array_partition` 之间的关系，并判断一条 pragma 是否真的能提升吞吐。

> **环境**：Ubuntu 24.04（Linux x86_64）；g++ 15.2.0、Python 3.14.4。本机没有 Vitis HLS，C++ 算法部分用 g++ 实测；HLS pragma 与综合结果标注为“未实测，理论预期（guided）”。

## 为什么需要这个？

编译器工程师学 HLS 有一个天然优势：你已经在做依赖分析、循环变换、调度和寄存器分配。HLS 的核心工作是把软件语义变成硬件语义，但转换过程中会遇到软件编译器不常处理的约束：

- 每个操作要映射到有限数量的 DSP、LUT、FF、BRAM；
- 循环迭代要分配到时钟周期，受数据依赖和资源冲突约束；
- 数组要映射到寄存器、BRAM 或 URAM，端口数决定每周期能读写多少元素；
- 函数接口要综合成握手、AXI4-Lite、AXI4-Stream 或 AXI4 主接口；
- 综合结果必须满足时序，而不仅仅是功能正确。

如果只会写 pragma，遇到 `II` 降不下来、BRAM 端口不够、时序不收敛，就不知道从哪改。理解 HLS 编译流程后，你会把 pragma 当成“给调度器和绑定器的约束”，而不是魔法开关。

## 先建立直觉：HLS 是一座翻译工厂

```
C/C++ 源码
   │  Clang 前端 / 模板展开 / 类型推导
   ▼
AST / LLVM IR / HLS 中间表示
   │  循环分析、依赖分析、内存别名分析
   ▼
数据流图（DFG）+ 控制流图（CFG）
   │  调度：把操作放到时钟周期
   │  绑定：把操作映射到 DSP/LUT/BRAM
   ▼
RTL 结构（FSM + 数据通路 + 存储端口 + 接口）
   │  综合 / 布局布线 / 时序分析
   ▼
bitstream（或 IP 核）
```

软件编译器把循环留在指令流里，由 CPU 逐条执行；HLS 把循环展开成**空间上的硬件结构**和**时间上的状态机**。一个 C++ `for` 循环在硬件里可能是：

- 一个逐拍执行的状态机（rolled loop）；
- 一条每拍接收一个迭代的流水线（pipelined loop）；
- 多份并行硬件（unrolled loop）；
- 多个并发任务通过 FIFO 连接（dataflow，见 Ch 9）。

## HLS 编译流程的五个阶段

### 1. 前端与展开

HLS 工具先用 Clang 解析 C/C++，展开模板、内联函数、推导固定位宽类型（如 `ap_int<8>`、`ap_fixed<16,8>`）。这一步和软件编译器相似，但有几个硬件约束：

- 动态内存分配、递归、无界循环通常不可综合；
- 指针别名会让依赖分析变得保守；
- 浮点运算、除法和取模可能映射到昂贵的资源；
- `hls::stream`、`hls::axis` 等类型携带接口语义。

### 2. 循环与依赖分析

调度器需要知道：

- 循环的 trip count 是否固定；
- 迭代之间有没有 loop-carried dependency；
- 数组访问是否存在别名；
- 每次迭代有多少操作、读写多少数组元素；
- 哪些循环可以展开、流水化或合并。

以 `C[i][j] += A[i][k] * B[k][j]` 为例，`k` 循环的每次迭代都读写同一个 `C[i][j]`，形成累加依赖。如果加法延迟是 1 拍，这个依赖可能允许 `II=1`；如果累加器反馈延迟更长，或者乘法结果要等几拍，`II` 就会被依赖拉高。

### 3. 调度

调度器把 DFG 中的操作分配到控制步（control step，通常对应时钟周期），满足：

- 数据依赖：生产者完成后消费者才能开始；
- 资源约束：同一周期不能使用超过可用数量的 DSP/LUT/BRAM 端口；
- 延迟约束：每个操作有固定或可变的执行延迟；
- 循环约束：流水线的 initiation interval（II）。

### 4. 资源绑定

绑定器决定每个操作使用哪种硬件资源：

- 乘法/乘加优先映射到 DSP；
- 加法、比较、控制逻辑映射到 LUT/FF；
- 大数组映射到 BRAM/URAM，小数组可能映射到寄存器；
- 数组端口不足时，通过 `array_partition` 增加并行访问能力；
- 多路复用还是复制资源，取决于吞吐和面积目标。

### 5. RTL 生成与接口综合

最后生成 RTL：

- 控制路径：FSM、计数器、握手信号；
- 数据路径：寄存器、流水线级、算术单元；
- 存储：BRAM/URAM 实例、读写端口、bank；
- 接口：`ap_ctrl_hs`、`ap_ctrl_chain`、`s_axi`、`m_axi`、`axis`。

接口综合会直接影响吞吐。一个计算内核即使内部 `II=1`，如果外部接口每 10 拍才给一个数据，整体吞吐仍然被接口限制。

## 三个关键指标：Latency、II、Throughput

| 指标 | 定义 | 直觉 |
|---|---|---|
| Latency | 从输入到输出经过的时钟周期数 | 一件产品从进厂到出厂要多久 |
| II（Initiation Interval） | 相邻两次迭代开始之间的周期数 | 流水线每隔多久能投入一件新产品 |
| Throughput | 单位时间完成的迭代数，稳态下约为 `1/II` | 流水线每分钟能产出多少件 |

对一个有 `N` 次迭代的流水线循环：

```text
total_cycles = latency + (N - 1) * II
```

如果 `latency=4`、`N=16`、`II=1`，总周期是 `4 + 15 = 19`。如果 `II=2`，总周期是 `4 + 15*2 = 34`。

`II` 由两类约束共同决定：

```text
II = max(resource_II, dependency_II)
resource_II   = ceil(每迭代所需某类操作数 / 该类资源数)
dependency_II = 循环携带依赖允许的最小启动间隔
```

这意味着：

- 只有一个乘法器，每迭代需要 1 次乘法，`resource_II = 1`；
- 展开 2 倍后每迭代需要 2 次乘法，如果仍然只有 1 个乘法器，`resource_II = 2`，吞吐不会因为展开而翻倍；
- 如果展开 2 倍并复制到 2 个乘法器，`resource_II = 1`，吞吐才可能提升；
- 如果累加器反馈要求 `dependency_II = 2`，即使有再多乘法器，`II` 也至少是 2。

## 实测一：C++ 参考模型与 tiled GEMM

下面的 C++ 程序在 g++ 下编译运行，用一个 4×4 GEMM 的参考实现和 tiled 实现互相对拍。`#ifdef __SYNTHESIS__` 内的 HLS pragma 在 g++ 下不会生效；它们只用于说明 HLS 代码结构，本机没有运行 Vitis HLS 综合。

```cpp
#include <array>
#include <cstdint>
#include <iostream>

constexpr int N = 4;
using Matrix = std::array<std::array<std::uint32_t, N>, N>;

Matrix gemm_ref(const Matrix& a, const Matrix& b) {
    Matrix c{};
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            std::uint32_t acc = 0;
            for (int k = 0; k < N; ++k) {
                acc += a[i][k] * b[k][j];
            }
            c[i][j] = acc;
        }
    }
    return c;
}

Matrix gemm_tiled(const Matrix& a, const Matrix& b) {
    Matrix c{};
    constexpr int TILE = 2;
    for (int ii = 0; ii < N; ii += TILE) {
        for (int jj = 0; jj < N; jj += TILE) {
            for (int kk = 0; kk < N; kk += TILE) {
                for (int i = ii; i < ii + TILE; ++i) {
#ifdef __SYNTHESIS__
#pragma HLS unroll
#endif
                    for (int j = jj; j < jj + TILE; ++j) {
#ifdef __SYNTHESIS__
#pragma HLS unroll
#endif
                        for (int k = kk; k < kk + TILE; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS pipeline II=1
#endif
                            c[i][j] += a[i][k] * b[k][j];
                        }
                    }
                }
            }
        }
    }
    return c;
}

int main() {
    Matrix a{};
    Matrix b{};
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            a[i][j] = static_cast<std::uint32_t>(i * N + j + 1);
            b[i][j] = static_cast<std::uint32_t>(i * N + j + 1);
        }
    }
    const Matrix ref = gemm_ref(a, b);
    const Matrix got = gemm_tiled(a, b);
    std::uint64_t checksum = 0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (ref[i][j] != got[i][j]) {
                std::cerr << "mismatch at " << i << ',' << j << '\n';
                return 1;
            }
            checksum += got[i][j];
        }
    }
    std::cout << "C[0][0]=" << got[0][0] << '\n';
    std::cout << "C[1][2]=" << got[1][2] << '\n';
    std::cout << "C[3][3]=" << got[3][3] << '\n';
    std::cout << "checksum=" << checksum << '\n';
    std::cout << "PASS: tiled GEMM matches reference\n";
    return 0;
}
```

编译与运行：

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror gemm_golden.cpp -o gemm_golden
./gemm_golden
```

实测输出：

```text
C[0][0]=90
C[1][2]=254
C[3][3]=600
checksum=4944
PASS: tiled GEMM matches reference
```

这段代码验证的是**算法语义**：tiled 循环和参考实现得到相同结果。它没有验证 HLS pragma 的调度结果；后者需要 Vitis HLS 综合报告。

## 实测二：II、unroll 与资源约束的周期模型

用一个简化的 Python 模型模拟“每迭代 1 次乘法、乘法+加法串行延迟 4 拍”的循环。模型明确区分 `resource_II` 和 `dependency_II`。

```python
#!/usr/bin/env python3
"""A tiny, explicitly approximate II/latency model for a MAC loop."""

def schedule(iterations=16, ops_per_iter=1, op_latency=4,
             resources=1, unroll=1, dependency_ii=1):
    unrolled_iters = (iterations + unroll - 1) // unroll
    resource_ii = (ops_per_iter * unroll + resources - 1) // resources
    ii = max(resource_ii, dependency_ii)
    total = op_latency + (unrolled_iters - 1) * ii
    return resource_ii, ii, total

def show(label, **kw):
    resource_ii, ii, total = schedule(**kw)
    print(f"{label:34s} resource_ii={resource_ii:2d} II={ii:2d} cycles={total:3d}")

if __name__ == "__main__":
    print("unpipelined reference: 16 * 4 = 64 cycles")
    show("pipeline, 1 DSP", resources=1, unroll=1)
    show("pipeline, 1 DSP, dep II=2", resources=1, unroll=1, dependency_ii=2)
    show("unroll=2, 1 DSP", resources=1, unroll=2)
    show("unroll=2, 2 DSP", resources=2, unroll=2)
    show("unroll=4, 4 DSP", resources=4, unroll=4)
```

运行与实测输出：

```bash
python3 hls_schedule_model.py
```

```text
unpipelined reference: 16 * 4 = 64 cycles
pipeline, 1 DSP                    resource_ii= 1 II= 1 cycles= 19
pipeline, 1 DSP, dep II=2          resource_ii= 1 II= 2 cycles= 34
unroll=2, 1 DSP                    resource_ii= 2 II= 2 cycles= 18
unroll=2, 2 DSP                    resource_ii= 1 II= 1 cycles= 11
unroll=4, 4 DSP                    resource_ii= 1 II= 1 cycles=  7
```

逐行解释：

1. **unpipelined**：每次迭代串行执行 4 拍，16 次迭代共 64 拍。这是没有流水线的基线。
2. **pipeline, 1 DSP**：有 1 个乘法器，每迭代 1 次乘法，`resource_II=1`；流水线填满后每拍启动一次迭代，总周期 `4 + 15 = 19`。
3. **dependency II=2**：如果累加器反馈或写回依赖要求 2 拍才能启动下一次迭代，`II=2`，总周期 `4 + 15*2 = 34`。增加乘法器也无法突破这个依赖。
4. **unroll=2, 1 DSP**：展开后每次循环体有 2 次乘法，但只有 1 个 DSP，`resource_II=2`，`II=2`；迭代次数减半到 8，总周期 `4 + 7*2 = 18`。展开只减少循环控制开销，没有提升稳态吞吐。
5. **unroll=2, 2 DSP**：复制到 2 个 DSP 后，`resource_II=1`，`II=1`；8 次迭代总周期 `4 + 7 = 11`。吞吐提升来自“展开 + 资源复制”一起发生。
6. **unroll=4, 4 DSP**：4 份并行资源，4 次迭代，总周期 `4 + 3 = 7`。继续增加资源会碰到面积、布线和时序上限。

这个模型不是 Vitis HLS 的调度器，但它揭示了调度器的核心约束：**II 由资源和依赖共同决定；unroll 本身不等于加速**。

## Guided：HLS pragma 如何约束调度与绑定

下面的代码是 Vitis HLS 风格的 kernel 片段，**未在本机运行 Vitis HLS 综合**。它用于说明常见 pragma 的位置和语义，实际综合结果必须以工具报告为准。

```cpp
#include <cstdint>

extern "C" void gemm_kernel(const std::int8_t a[16],
                            const std::int8_t b[16],
                            std::int32_t c[16]) {
#pragma HLS INTERFACE ap_memory port=a
#pragma HLS INTERFACE ap_memory port=b
#pragma HLS INTERFACE ap_memory port=c
#pragma HLS INTERFACE ap_ctrl_hs port=return
#pragma HLS ARRAY_PARTITION variable=a cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=b cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=c complete dim=1

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
#pragma HLS PIPELINE II=1
            std::int32_t acc = 0;
            for (int k = 0; k < 4; ++k) {
#pragma HLS UNROLL
                acc += static_cast<std::int32_t>(a[i * 4 + k]) *
                       static_cast<std::int32_t>(b[k * 4 + j]);
            }
            c[i * 4 + j] = acc;
        }
    }
}
```

常见 pragma 的作用：

| Pragma | 约束对象 | 作用 | 代价/风险 |
|---|---|---|---|
| `PIPELINE II=N` | 循环 | 让迭代重叠，目标启动间隔为 N | 受依赖和资源限制，可能无法达到目标 II |
| `UNROLL` | 循环 | 展开循环体，暴露 ILP | 面积增加，可能引入更多端口需求 |
| `ARRAY_PARTITION` | 数组 | 把数组拆成多个 bank/寄存器，增加端口 | 消耗更多 BRAM/寄存器，布局布线变复杂 |
| `RESOURCE` | 操作 | 指定使用 DSP/LUT 或限制资源 | 可能降低性能或增加面积 |
| `INTERFACE` | 端口 | 选择 `ap_memory`、`axis`、`m_axi`、`s_axi` 等协议 | 改变握手、突发和吞吐模型 |
| `DATAFLOW` | 函数/循环 | 让任务级并发（见 Ch 9） | 需要 stream/FIFO 和正确的依赖关系 |

`ARRAY_PARTITION` 的三种常见方式：

- **complete**：把数组完全拆成独立元素/寄存器，端口最多，资源消耗也最大；
- **cyclic**：按 `i % factor` 分到不同 bank，适合规则访问；
- **block**：按连续区间分块，适合按块访问。

如果数组是 16 个 int8，`complete` 可能变成 16 个独立寄存器或 16 个端口；如果数组很大，`complete` 会消耗大量 BRAM/FF，通常不现实。选择哪种 partition，要看循环访问模式和每周期需要多少个元素。

## 底层机制：HLS 调度器在做什么？

把循环体展开成 DFG 后，调度器面对的是一个带资源和依赖约束的调度问题。简化流程如下：

```
1. 建图：每个算术/访存/控制操作是一个节点
2. 加边：数据依赖、内存依赖、控制依赖
3. 估延迟：乘法、加法、BRAM 读写各占多少拍
4. 资源约束：DSP/LUT/BRAM 端口每周期可用数量
5. 求 II：先找资源下界，再找依赖下界，取最大值
6. 列表调度/模调度：把操作放进控制步
7. 绑定资源：分配 DSP、寄存器、BRAM bank
8. 生成 RTL：FSM、流水线寄存器、握手
```

几个容易忽略的细节：

- **内存别名**：两个指针可能指向同一块内存，调度器不能假设它们独立；这会让访存串行化。用数组、`restrict` 或明确的接口可以降低保守性。
- **BRAM 端口**：一个简单双端口 BRAM 每周期最多读两个地址、写一个地址；如果循环需要同时读 4 个 A 元素和 4 个 B 元素，就必须分 bank 或复制存储。
- **循环携带依赖**：累加器、递归变量、跨迭代写同一地址，都会限制 II。把归约拆成多个部分和可以打破依赖，但需要额外的加法树。
- **接口反压**：`axis` 的 `tready` 可能让内部流水线停顿；HLS 会在接口和计算之间插入 FIFO 或握手逻辑。接口吞吐低于内部 II 时，整体吞吐由接口决定。

## 对比与取舍

| 方案 | Latency | 稳态吞吐 | 面积 | 控制/调试 | 适用场景 |
|---|---|---|---|---|---|
| 软件循环（CPU） | 高 | 受 CPU 流水线限制 | 通用 CPU | 容易 | 原型、golden model |
| HLS rolled loop | 高 | 低 | 小 | 中 | 资源受限、低频 |
| HLS pipelined loop | 中 | 约 `1/II` | 中 | 中 | 流式处理、规则循环 |
| HLS unrolled/parallel | 低 | 高 | 高 | 高 | 高吞吐、资源充足 |
| 手写 RTL | 可精确控制 | 可精确控制 | 可精确控制 | 最高 | 极限时序/面积、特殊协议 |

HLS 的优势是开发速度快、算法迭代快、容易做参数化；手写 RTL 的优势是对每个周期、每个端口和每条路径的控制。真实项目常常混合使用：用 HLS 快速探索架构，用 RTL 实现关键数据通路或接口。

## 踩雷集锦

1. **以为 `PIPELINE II=1` 一定生效**：依赖和资源会把 II 拉高。必须看综合报告的 achieved II、资源使用和违例信息。
2. **无脑 `UNROLL`**：展开会增加面积和端口需求；如果没有足够的 DSP/BRAM 端口，吞吐可能不升反降，时序也可能崩。
3. **把 C++ 数组当多端口内存**：默认数组可能映射到单/双端口 BRAM；并行访问多个元素需要 `array_partition` 或复制存储，代价是更多资源。
4. **忽略指针别名**：指针可能指向同一地址，调度器会保守串行化；用数组、`restrict` 或明确的接口表达独立性。
5. **用 g++ 输出证明 HLS 正确**：g++ 只验证算法语义，不验证综合后的调度、位宽、握手和时序；必须做 C/RTL 协同仿真和综合报告检查。
6. **只看计算内核，不看接口**：内部 II=1，但 `m_axi` 每次只传 1 个元素、没有 burst，整体吞吐会被接口拖住。
7. **把浮点/除法/取模直接放进关键循环**：这些操作可能映射到大量逻辑或多周期单元；先评估位宽、精度和替代算法。

## 进阶：从调度器视角写 HLS 代码

写 HLS 代码时，可以把自己当成调度器的“合作者”：

- **固定位宽**：用 `ap_int<8>`、`ap_int<32>` 或明确位宽的整数，避免不必要的 32/64 位逻辑；
- **有界循环**：给调度器明确的 trip count，便于展开和流水化；
- **减少别名**：用数组或 `restrict` 表达独立访存；
- **拆归约**：把长依赖链拆成多个部分和，降低 `dependency_II`；
- **匹配接口和计算**：让 AXI4-Stream 的位宽、burst 和内部并行度匹配，避免“内部很快、外部很慢”；
- **用参数化模板**：把 tile、并行度、数据位宽做成模板参数，方便 DSE（Ch 9）；
- **保留 golden model**：C++ 参考实现和 HLS 内核使用同一组输入，做逐元素对拍。

如果你熟悉 LLVM 的 MachineScheduler 或 modulo scheduling，可以把 HLS 的 II 约束类比成软件流水线的启动间隔：资源是功能单元，依赖是数据冒险，区别是硬件把循环体复制成了空间结构。

## 动手练习

1. 修改 `gemm_golden.cpp` 的 `TILE` 为 4，确认输出不变，并思考 `ARRAY_PARTITION` 需要多少个端口。
2. 修改 `hls_schedule_model.py`：把 `iterations` 改成 64，比较 `II=1`、`II=2`、`unroll=4` 的周期数。
3. 在模型中增加 `ops_per_iter=2`（每次迭代两次乘法），观察 `resource_II` 如何变化。
4. 写一个两路部分和的版本：把累加拆成 `acc0` 和 `acc1`，最后相加；解释它如何降低 `dependency_II`，以及增加了什么资源。
5. 如果你有 Vitis HLS，给上面的 `gemm_kernel` 写 `run_hls.tcl`，分别综合 `II=1`、`II=2`、`unroll` 三种配置，记录 `Latency`、`Interval`、LUT/FF/BRAM/DSP 和时序报告。

## 本章重点整理

- HLS 编译流程是：前端展开 → 循环/依赖分析 → 调度 → 资源绑定 → RTL/接口生成。
- `Latency` 是单次执行时间，`II` 是相邻迭代启动间隔，稳态吞吐约为 `1/II`。
- `II = max(resource_II, dependency_II)`；unroll 只有在资源足够且依赖允许时才能提升吞吐。
- `array_partition` 用更多 bank/端口换取并行访存，代价是 BRAM/FF 和布线复杂度。
- HLS 不是魔法：接口、存储端口、依赖和时序仍然需要 RTL 级理解。

## 自我检核

- [ ] 能画出 HLS 从 C++ 到 RTL 的五个阶段，并说出每个阶段做什么。
- [ ] 能解释 `Latency`、`II`、`Throughput` 的区别，并写出 `latency + (N-1)*II`。
- [ ] 能解释为什么 unroll=2 但只有一个 DSP 时，吞吐不会翻倍。
- [ ] 能说出 `array_partition` 的三种方式和各自的代价。
- [ ] 能列出至少三个会让 HLS 调度器保守或失败的代码模式。
- [ ] 知道为什么 g++ 通过不等于 HLS 综合通过。

## 延伸阅读

- **[Vitis HLS User Guide (UG1399)](https://docs.amd.com/r/en-US/ug1399-vitis-hls)** — AMD/Xilinx
  - **读哪里**：HLS Pragmas、Loop Pipelining、Array Partitioning、Interfaces 和 Optimization 相关章节。
  - **能学到什么**：工业 HLS 工具如何定义 II、latency、资源绑定和接口综合，以及每种 pragma 的精确语义。
  - **和本章的关联**：本章的 pragma 表和调度模型是 UG1399 的最小化教学版；写实际工程时以这份文档为准。

- **[Vitis HLS Introductory Examples](https://github.com/Xilinx/Vitis-HLS-Introductory-Examples)** — Xilinx
  - **读哪里**：`Interface`、`Pipelining`、`Array` 目录下的示例；先看 `pipeline` 和 `array_partition`。
  - **能学到什么**：可运行的 HLS 工程如何组织 Tcl、C++ 源码和 testbench，以及 pragma 在真实工程中的位置。
  - **和本章的关联**：本章的 guided kernel 可以直接对照这些示例，补上本机缺少的 Vitis HLS 环境。

- **[High-Level Synthesis: From Algorithm to Digital Circuit](https://doi.org/10.1007/978-1-4020-8588-8)** — Philippe Coussy、Adam Morawiec（Springer，2008）
  - **读哪里**：调度、资源绑定、循环优化和存储综合相关章节。
  - **能学到什么**：HLS 调度和绑定的系统理论，尤其是资源约束调度和循环变换。
  - **和本章的关联**：本章的 II 模型和 DFG 调度流程在这本书里有更完整的算法描述。

- **《High-Level Synthesis Blue Book》** — Michael Fingeroff（Xlibris，2010）
  - **读哪里**：Loop Pipelining、Array Partitioning、Dataflow 和 Interface Synthesis 章节。
  - **能学到什么**：面向 Xilinx 器件的 HLS 实践经验和常见优化模式。
  - **和本章的关联**：本章的 pragma 取舍和“unroll + 资源复制”思路与这本书的实践一致；注意书较老，具体工具行为以当前 UG1399 为准。

- **[Iterative Modulo Scheduling: An Algorithm for Software Pipelining Loops](https://doi.org/10.1145/192724.192731)** — B. Ramakrishna Rau，MICRO 1994
  - **读哪里**：算法主体、资源约束和递归约束（recurrence-constrained II）部分；数学细节可先跳过。
  - **能学到什么**：软件流水线/模调度如何求最小启动间隔，以及资源和依赖如何共同决定 II。
  - **和本章的关联**：本章的 `resource_II` 与 `dependency_II` 就是模调度里两类约束的简化表达。

下一章把视角从单个循环扩大到整个加速器：dataflow、接口综合、双缓冲和设计空间探索。

→ [Ch 9 HLS dataflow、接口综合与设计空间探索](./09-hls-dataflow-interfaces-dse.md)
