# Ch 7 — 从算法到硬件：roofline、tiling 与 GEMM 加速器

> **目标**：把 GEMM 从三重循环翻译成可量化的硬件问题：计算量、访存量、算术强度、ridge point、tiling 复用和片上存储预算。学完后，你能先判断一个加速器是算力受限还是带宽受限，再决定要不要写 RTL、写多少并行单元、开多大 tile。

> **环境**：Ubuntu 24.04（Linux x86_64）；Python 3.14.4。本章的 roofline 数字来自显式假设的 Python 模型，不是某块 FPGA 的实测性能。

## 为什么需要这个？

很多工程师第一次做加速器，会直接从“我要几个乘法器”开始。这个顺序容易把项目带进死胡同：乘法器数量翻倍，吞吐没有翻倍，因为数据还在 DDR 和片上缓存之间来回搬；或者片上 buffer 开得太大，BRAM 用尽、布线拥塞，时序也收不住。

编译器工程师熟悉的循环优化、依赖分析、寄存器分配和内存层次，在这里正好接得上。GEMM 是最适合入门的载体：它的计算结构规整，访存模式清楚，tiling、并行化和数据复用都能用公式说清楚。把 GEMM 的 roofline 和 tiling 算明白，再看 HLS、脉动阵列和硬件 IR，就不会只停留在“工具能综合”的层面。

## 先建立直觉：工厂、车间和仓库

把加速器想成一座工厂：

```
        DDR / 主机内存（仓库：容量大，取货慢）
                    │
                    │ DMA / AXI4 读入
                    ▼
        BRAM / URAM（车间缓存：容量小，取货快）
                    │
                    │ 多端口 / 多 bank
                    ▼
        MAC 阵列（机床：算得快，但不能空转）
                    │
                    │ 写回
                    ▼
        DDR / 主机内存
```

如果机床每周期能吃掉两个操作数，但仓库每 10 个周期才送来一批货，机床大部分时间在等数据。roofline 就是在问：**这台机器的瓶颈在机床，还是在仓库到车间的传送带？**

tiling 则是把大矩阵切成小块，让一块数据进车间后能被多次使用，减少仓库往返。块太小，复用不够；块太大，车间放不下，或者端口不够用。

## 核心概念：计算量、访存量与算术强度

对一个 `M × N × K` 的 GEMM：

```text
C[i][j] = sum_{k=0}^{K-1} A[i][k] * B[k][j]
```

每个输出元素做 `K` 次乘法和 `K` 次加法，因此：

```text
FLOPs = 2 * M * N * K
```

定义：

| 术语 | 含义 | 单位 |
|---|---|---|
| FLOPs | 总浮点/整数运算次数 | 次 |
| Bytes | 从某一级存储读写的总字节数 | byte |
| Arithmetic Intensity（AI） | `FLOPs / Bytes` | FLOP/byte |
| Peak | 计算单元的理论峰值 | GOPS 或 GFLOP/s |
| Bandwidth（BW） | 存储层次能提供的带宽 | GB/s |
| Ridge Point | `Peak / BW` | FLOP/byte |

一个简化 roofline 模型是：

```text
achieved = min(Peak, AI * BW)
```

当 `AI < Peak / BW` 时，系统受带宽限制；当 `AI >= Peak / BW` 时，系统受算力限制。ridge point 就是这两条线的交点。

注意单位：`AI` 是 FLOP/byte，`BW` 是 GB/s，两者相乘得到 `10^9 FLOP/s`，也就是 GOPS。这个模型忽略了延迟、端口冲突、控制开销和缓存命中率，但它能快速排除明显不划算的设计。

## 实测：一个可复现的 GEMM roofline 模型

下面的脚本用 `M=N=K=256`、int8 输入、int32 累加、假设峰值 100 GOPS、带宽 10 GB/s，比较四种访存方式。

```python
#!/usr/bin/env python3
"""Small roofline/tiling model for a square GEMM."""

def metrics(flops, total_bytes, peak_gops=100.0, bw_gbs=10.0):
    ai = flops / total_bytes
    ridge = peak_gops / bw_gbs
    bound = "compute" if ai >= ridge else "memory"
    achieved = min(peak_gops, ai * bw_gbs)
    return ai, ridge, bound, achieved

def run(m=256, n=256, k=256, elem_bytes=1, acc_bytes=4, peak_gops=100.0, bw_gbs=10.0):
    flops = 2 * m * n * k
    c_bytes = m * n * acc_bytes
    ideal_bytes = (m * k + k * n) * elem_bytes + c_bytes
    naive_bytes = m * n * k * 2 * elem_bytes + c_bytes
    print(f"FLOPs = {flops:,}")
    for name, total in [("ideal (read A/B once)", ideal_bytes), ("naive (re-read A/B per output)", naive_bytes)]:
        ai, ridge, bound, achieved = metrics(flops, total, peak_gops, bw_gbs)
        print(f"{name:32s} bytes={total:>10,} AI={ai:6.2f} bound={bound:7s} achieved={achieved:6.1f} GOPS")
    for tile in (8, 16, 32):
        tiles_m = (m + tile - 1) // tile
        tiles_n = (n + tile - 1) // tile
        tiled_bytes = tiles_m * tiles_n * (2 * tile * k) * elem_bytes + c_bytes
        ai, ridge, bound, achieved = metrics(flops, tiled_bytes, peak_gops, bw_gbs)
        print(f"tiled tile={tile:2d}                   bytes={tiled_bytes:>10,} AI={ai:6.2f} bound={bound:7s} achieved={achieved:6.1f} GOPS")
    print(f"ridge point = {peak_gops / bw_gbs:.1f} FLOP/byte (assumed peak={peak_gops} GOPS, BW={bw_gbs} GB/s)")

if __name__ == "__main__":
    run()
```

在本机运行：

```bash
python3 roofline_gemm.py
```

实测输出：

```text
FLOPs = 33,554,432
ideal (read A/B once)            bytes=   393,216 AI= 85.33 bound=compute achieved= 100.0 GOPS
naive (re-read A/B per output)   bytes=33,816,576 AI=  0.99 bound=memory  achieved=   9.9 GOPS
tiled tile= 8                   bytes= 4,456,448 AI=  7.53 bound=memory  achieved=  75.3 GOPS
tiled tile=16                   bytes= 2,359,296 AI= 14.22 bound=compute achieved= 100.0 GOPS
tiled tile=32                   bytes= 1,310,720 AI= 25.60 bound=compute achieved= 100.0 GOPS
ridge point = 10.0 FLOP/byte (assumed peak=100.0 GOPS, BW=10.0 GB/s)
```

逐行读：

1. **ideal**：A 和 B 各读一次，C 写一次。`bytes = (256*256 + 256*256)*1 + 256*256*4 = 393,216`，AI 达到 85.33，远高于 ridge point，受算力限制。
2. **naive**：每个输出 `C[i][j]` 都重新读 A 的一行和 B 的一列。`bytes = 256*256*256*2 + 262,144 = 33,816,576`，AI 只有 0.99，受带宽限制，理论上只能跑到约 9.9 GOPS。
3. **tiled tile=8**：把矩阵切成 8×8 的块，每个块对只读一次 A tile 和 B tile。AI 提升到 7.53，仍低于 ridge point 10，所以还是带宽受限，约 75.3 GOPS。
4. **tiled tile=16/32**：AI 超过 10，进入算力受限区，理论上可以跑满 100 GOPS。再增大 tile，AI 更高，但片上存储和布线成本也会上升。

这里的 100 GOPS 和 10 GB/s 是**模型假设**，不是本机或某块开发板的实测值。重要的是方法：换一个器件，只要替换 peak 和 bandwidth，就能重新判断设计落在 roofline 的哪一侧。

## 底层机制：tiling 到底复用了什么？

看一个输出 tile：它由 `T × T` 个输出元素组成，每个输出要遍历 `K` 个维度。为了算出这个输出 tile，需要：

- A 的一个 `T × K` 条带；
- B 的一个 `K × T` 条带；
- C 的一个 `T × T` 累加块。

```
           K
      ┌──────────┐
 A    │  T x K   │  ──┐
      └──────────┘    │
                      ├──►  T x T 的 C tile
      ┌──────────┐    │     （每个元素累加 K 次）
 B    │  K x T   │  ──┘
      └──────────┘
           K
```

在这个 tile 内，A 的每个元素会被 `T` 个输出列复用，B 的每个元素会被 `T` 个输出行复用。于是每个 tile 对的计算量和访存量是：

```text
FLOPs_tile = 2 * T * T * K
Bytes_tile = 2 * T * K * elem_bytes + T * T * acc_bytes
AI_tile    = 2 * T * K / (2 * K * elem_bytes + T * acc_bytes)
```

代入 `K=256`、`elem_bytes=1`、`acc_bytes=4`：

```text
AI_tile = 512 * T / (512 + 4 * T)
T=8  -> 4096 / 544  = 7.53
T=16 -> 8192 / 576  = 14.22
T=32 -> 16384 / 640 = 25.60
```

这和脚本输出一致。公式也说明了两件事：

- 当 `T` 很小时，分母里的 `2*K*elem_bytes` 占主导，AI 接近 `T`，增大 tile 能显著减少重复读取；
- 当 `T` 很大时，分母里的 `T*acc_bytes` 开始占主导，AI 增长变慢，而片上 buffer 按 `T*K` 和 `T*T` 增长，成本上升得更快。

### 片上存储预算

一个 tile 的片上存储需求是：

```text
A_tile = T * K * elem_bytes
B_tile = K * T * elem_bytes
C_tile = T * T * acc_bytes
```

如果 A/B 用双缓冲（一边计算当前 tile，一边预取下一个 tile），A/B 部分要乘 2：

```text
onchip_bytes = 4 * T * K * elem_bytes + T * T * acc_bytes
```

以 `T=16`、int8/int32 为例：

```text
A/B 双缓冲 = 4 * 16 * 256 * 1 = 16,384 bytes
C tile     = 16 * 16 * 4       = 1,024 bytes
合计       = 17,408 bytes
```

Xilinx 的一个 BRAM36 是 36 Kib，即 `36 * 1024 / 8 = 4,608` bytes。按容量下限估算，17,408 bytes 至少需要 `ceil(17408 / 4608) = 4` 个 BRAM36。实际实现还要看端口宽度、bank 划分和读写模式，可能用更多 BRAM 或 BRAM18。这个下限估算不是综合报告，但它能在写代码前告诉你“这个 tile 大概放不放得下”。

## 从 tiling 到 RTL 数据流

把上面的模型接到 Ch 3–6 的硬件模块，可以得到一条清晰的加速器流水线：

```
 AXI4-Lite 控制面
   │ 配置 M, N, K, tile, 基地址, 启动
   ▼
 DMA / 地址生成器 ──► AXI4 读 ──► A_tile buffer ──┐
                                      │            │
                                      ▼            ▼
                              MAC 阵列 / 流水线 ──► C_tile buffer
                                      ▲            │
                                      │            ▼
 DMA / 地址生成器 ──► AXI4 读 ──► B_tile buffer    AXI4 写回
```

各部分的职责：

- **DMA/地址生成器**：按 tile 顺序产生 A、B 的读地址和 C 的写地址；对应 Ch 6 的 DMA 概念。
- **A/B tile buffer**：用 BRAM 存当前 tile；双缓冲时用 ping-pong 两块，计算和搬运重叠。
- **MAC 阵列**：把 `T × T` 个输出映射到 `P` 个乘加单元。`P` 越大，并行度越高，但 DSP 和布线压力也越大。
- **C tile buffer / 写回**：累加结果按行优先写回；若 K 也分块，需要在片上保留部分和，或在写回前完成 K 维累加。
- **控制面**：AXI4-Lite 配置寄存器，对应 Ch 4 的控制面；数据面用 AXI4-Stream 或 AXI4 突发传输。

Practice B 的 `axi_stream_gemm2x2` 是一个极小的时间复用版本：只有一个乘法器，状态机依次加载 A、B，计算 4 个输出，再逐个输出。它没有 tiling 和双缓冲，但已经把“控制状态机 + 数据通路 + valid/ready 握手”跑通了。Ch 8–9 会在这个基础上讨论 HLS 调度和 dataflow；Practice B 的 2×2 引擎可以当作后续并行阵列的最小基线。

## 对比与取舍

| 方案 | 计算单元 | 片上存储 | DRAM 访存 | 设计复杂度 | 适用场景 |
|---|---|---|---|---|---|
| naive 标量 RTL | 1 个 MAC | 少量寄存器 | 每个输出重复读 A/B | 低 | 教学、极小矩阵 |
| 时间复用 tile 引擎 | 1–4 个 MAC | A/B/C tile buffer | 按 tile 读，复用中等 | 中 | 资源受限、低功耗 |
| 并行 MAC 阵列 | P 个 MAC | 多 bank tile buffer | 按 tile 读，复用高 | 高 | 中高吞吐加速器 |
| 脉动阵列 | 二维 PE 阵列 | 局部寄存器 + 流式输入 | 高复用、规则数据流 | 很高 | 大规模矩阵/深度学习 |

选择不是“越并行越好”。并行度受三个约束：

1. **带宽**：DDR 或 AXI 读带宽不够时，增加 MAC 只会让它们等数据；
2. **片上存储**：tile 越大、双缓冲越多，BRAM/URAM 越紧张；
3. **时序与布线**：并行乘加器越多，扇出、走线和控制逻辑越复杂，Fmax 可能下降。

## 踩雷集锦

1. **只算 FLOPs，不算字节数**：以为“算力够就快”，忽略 A/B 的重复读取。naive 实现的 AI 只有 0.99，理论吞吐被带宽压到峰值的十分之一。
2. **把 ideal 当成默认**：ideal 假设 A/B 只读一次，现实里 tile 之间会重复读。必须按实际 tile 调度计算 `Bytes`。
3. **把理论峰值当实测**：`min(Peak, AI*BW)` 是上界，不是保证。控制开销、端口冲突、流水线填充、DDR 延迟都会让实测更低。
4. **忽略输出写回和累加位宽**：int8 输入常用 int32 累加，C 的字节数可能比 A/B 还大；只算输入流量会低估带宽。
5. **tile 开大但不看端口**：A/B tile 放进 BRAM 不代表每周期能读出多个元素；BRAM 端口数、bank 划分和读写模式会限制并行度。
6. **忽略 K 维分块**：当 K 大于 tile 深度时，C 的部分和需要跨 K tile 累加；如果每次写回再读回，会额外增加带宽。

## 进阶：多级 roofline 与数据复用

真实加速器不只有 DDR 和 MAC 两级。更完整的模型至少有三层：

```
DDR ──► BRAM/URAM ──► 寄存器/PE 局部缓存 ──► MAC
```

每一层都有自己的容量、带宽和延迟。一个设计可能在 DDR 层是带宽受限，在 BRAM 层是端口受限，在 MAC 层才是算力受限。编译器工程师可以把每一层都看成“存储层次 + 复用因子”：

- **DDR 层**：tile 越大，A/B 重读越少；但 tile 太大放不进片上。
- **BRAM 层**：bank 数和端口数决定每周期能喂给 MAC 多少操作数；array partition 和 double buffer 都在这一层做文章。
- **寄存器层**：PE 内部的局部寄存器减少重复读 BRAM；脉动阵列把这种复用推到极致。

量化也会改变 roofline。int8 输入的 `elem_bytes=1`，同样带宽下 AI 比 fp32 高 4 倍；但累加位宽、饱和/舍入和数值误差要单独验证。不要只把 dtype 换小就宣称加速，必须同时检查精度和输出范围。

## 动手练习

1. 把 `roofline_gemm.py` 的 `M=N=K` 改成 `512`，重新运行，记录 FLOPs、ideal bytes、naive bytes 和 tiled bytes 的变化。
2. 把 `elem_bytes` 改成 2（fp16 输入）、`acc_bytes` 改成 4，观察 ridge point 两侧的 tile 选择如何变化。
3. 在脚本里增加一段输出：对 `T=8,16,32` 计算 `onchip_bytes = 4*T*K*elem_bytes + T*T*acc_bytes`，并按 4,608 bytes/BRAM36 估算所需 BRAM 数。
4. 用公式推导 `AI_tile`，验证 `T=8/16/32` 的结果与脚本输出一致。
5. 画出 Practice B 的 2×2 引擎如果扩展到 4×4 tile、2 个并行 MAC 时的数据流：哪些数据放 BRAM，哪些放寄存器，控制状态机需要增加哪些状态？

## 本章重点整理

- 加速器设计先从计算量、访存量和算术强度开始，而不是先数乘法器。
- roofline 的简化模型是 `achieved = min(Peak, AI * BW)`，ridge point 是 `Peak / BW`。
- tiling 用片上存储换 DRAM 复用；tile 越大 AI 越高，但片上 buffer、端口和布线成本也越高。
- 对 `T × T` 输出 tile，`AI_tile = 2*T*K / (2*K*elem_bytes + T*acc_bytes)`。
- 双缓冲把 A/B 存储翻倍，换来计算和 DMA 重叠；是否值得要看带宽和计算时间的比例。

## 自我检核

- [ ] 能不看公式，解释为什么 naive GEMM 的 AI 只有约 1 FLOP/byte。
- [ ] 能根据 `Peak` 和 `BW` 算出 ridge point，并判断一个 tile 是算力受限还是带宽受限。
- [ ] 能推导 `AI_tile`，并说明增大 `T` 为什么收益会递减。
- [ ] 能算出给定 tile 的 A/B/C 片上字节数和 BRAM36 下限。
- [ ] 能说出双缓冲的收益和代价，以及它什么时候没有用。
- [ ] 能解释为什么“理论峰值”不能直接写进项目报告当作实测吞吐。

## 延伸阅读

- **[Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785)** — Williams, Waterman, Patterson，CACM 2009
  - **读哪里**：roofline 模型的定义、arithmetic intensity 和 ridge point 部分；后面的多核案例可以选读。
  - **能学到什么**：如何把算力上界和带宽上界画在同一张图里，以及为什么“优化算术强度”比单纯堆算力更有效。
  - **和本章的关联**：本章的 `achieved = min(Peak, AI*BW)` 就是这篇论文的最小化版本。

- **[Why Systolic Architectures?](https://doi.org/10.1109/MC.1982.1653825)** — H. T. Kung，Computer 1982
  - **读哪里**：脉动阵列的基本动机、数据复用和规则数据流部分。
  - **能学到什么**：为什么把计算单元排成阵列、让数据在 PE 之间流动，可以显著减少存储访问。
  - **和本章的关联**：本章的 tiling 和复用公式是脉动阵列的前置直觉；读完后可以思考 Practice B 如何扩展成二维 PE 阵列。

- **[Vitis HLS User Guide (UG1399)](https://docs.amd.com/r/en-US/ug1399-vitis-hls)** — AMD/Xilinx
  - **读哪里**：Arrays、Loops、Dataflow 和 Interfaces 相关章节；先看 array partition 和 loop pipeline。
  - **能学到什么**：工业 HLS 工具如何把 C++ 数组映射到 BRAM/寄存器，以及 pragma 对资源和吞吐的影响。
  - **和本章的关联**：Ch 8–9 会用到这些概念；本章的片上存储预算可以直接对照 HLS 综合报告。

- **[TVM: An Automated End-to-End Optimizing Compiler for Deep Learning](https://www.usenix.org/conference/osdi18/presentation/chen)** — Chen et al.，OSDI 2018
  - **读哪里**：TVM 的 schedule 抽象、loop tiling、memory hierarchy 和 auto-tuning 部分。
  - **能学到什么**：编译器如何把 tiling、并行和存储层次表示成可搜索的设计空间。
  - **和本章的关联**：本章手工推导的 tile 复用，在 TVM 里会变成 schedule 原语和搜索空间；这也是 Final Project 的编译器视角。

- **[Efficient Processing of Deep Neural Networks: A Tutorial and Survey](https://doi.org/10.1109/JPROC.2017.2761740)** — Sze et al.，Proceedings of the IEEE 2017
  - **读哪里**：dataflow、reuse、memory hierarchy 和 accelerator 分类部分。
  - **能学到什么**：不同数据流（weight stationary、output stationary 等）如何影响片上存储和带宽。
  - **和本章的关联**：本章只讲了 GEMM 的通用 tiling；这篇综述把数据流选择扩展到完整 DNN 加速器。

下一章进入 HLS：看编译器如何把 C++ 循环、数组和依赖关系调度成 RTL 状态机与数据通路。

→ [Ch 8 HLS 编译流程：调度、II、pipeline、unroll、array partition](./08-hls-compilation-and-scheduling.md)
