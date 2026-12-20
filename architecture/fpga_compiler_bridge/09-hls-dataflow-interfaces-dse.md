# Ch 9 — HLS dataflow、接口综合与设计空间探索

> **目标**：理解 HLS 如何把多个任务、FIFO 和双缓冲组织成 dataflow 加速器；理解 `m_axi`、`s_axi`、`axis` 等接口对吞吐的约束；能用可复现的 DSE 模型枚举 tile 大小和并行度，在吞吐、BRAM、DSP 和带宽之间做有依据的取舍。

> **环境**：Ubuntu 24.04（Linux x86_64）；Python 3.14.4。本机没有 Vitis HLS/Vivado，DSE 脚本是显式假设的教学模型；HLS dataflow 代码标注为“未实测，理论预期（guided）”。

## 为什么需要这个？

Ch 8 关注单个循环的调度和 II。真实加速器很少只有一个循环：通常有数据搬运、计算、写回等多个阶段，它们通过 FIFO 或片上 buffer 连接。如果所有阶段串行执行，计算单元会等 DMA，DMA 又会等计算，整体吞吐上不去。

dataflow 把不同任务并发起来：DMA 预取下一块数据时，计算单元处理当前块，写回单元把上一块结果送回内存。接口综合决定这些任务如何与外部世界握手：是块级握手，还是 AXI4-Stream 逐拍流式传输，还是 AXI4 突发读写。

设计空间探索（Design Space Exploration，DSE）则是编译器工程师最熟悉的部分：给定目标函数和资源约束，在 tile 大小、并行度、数据位宽、缓冲深度、接口宽度之间搜索。DSE 不是“调参玄学”，而是把架构选择变成可比较的指标。

## 先建立直觉：流水线和装配线

单循环流水线像一条装配线：同一个工位连续处理多个产品，产品之间重叠。dataflow 像**多条装配线**：

```
       ┌──────────────┐   stream/FIFO   ┌──────────────┐   stream/FIFO   ┌──────────────┐
DDR ──►│  DMA Load    │ ──────────────► │  GEMM Compute │ ──────────────► │  DMA Store   │──► DDR
       │  (producer)  │                 │  (consumer)   │                 │  (consumer)  │
       └──────────────┘                 └──────────────┘                 └──────────────┘
              ▲                               ▲                                ▲
              └──────────── ping-pong buffer ┘                                │
                      tile N+1 预取，tile N 计算                              │
```

如果没有双缓冲，时序是：

```
Load tile 0 → Compute tile 0 → Store tile 0 → Load tile 1 → Compute tile 1 → ...
```

有双缓冲后：

```
Load tile 0 → Compute tile 0 → Compute tile 1 → ...
             Load tile 1    → Store tile 0   → ...
```

总时间从“每块都串行相加”变成“每块取最慢的阶段”。但前提是带宽、FIFO 深度和同步逻辑都正确。

## dataflow 与 pipeline 的区别

| 机制 | 并发对象 | 典型写法 | 关键约束 |
|---|---|---|---|
| Loop pipeline | 同一个循环的相邻迭代 | `#pragma HLS pipeline II=1` | 迭代间依赖、资源冲突 |
| Function dataflow | 不同任务/函数/循环 | `#pragma HLS dataflow` | 任务间依赖、stream/FIFO 深度、死锁 |
| Double buffer | 当前 tile 与下一 tile 的搬运 | ping-pong buffer、stream | 缓冲区翻倍、同步、内存端口 |
| Parallel unroll | 同一循环的多份硬件 | `#pragma HLS unroll` + 资源复制 | 面积、端口、时序 |

`dataflow` 不会自动让任意代码并发。任务之间必须有明确的生产者-消费者关系，通常用 `hls::stream` 或 ping-pong 数组连接；如果两个任务访问同一块共享内存且没有正确同步，工具会保守处理，甚至报 dataflow 检查错误。

## 接口综合：计算内核如何与外部通信

HLS 的接口决定“数据怎么进出”。常见接口：

| 接口 | 方向/角色 | 协议 | 典型用途 |
|---|---|---|---|
| `ap_ctrl_hs` | 块级控制 | start/done/idle 握手 | 简单内核、测试 |
| `ap_ctrl_chain` | 块级控制 | 可串联任务 | 多阶段流水 |
| `s_axi` / `s_axilite` | 从设备 | AXI4-Lite 寄存器 | 配置地址、shape、启动 |
| `m_axi` | 主设备 | AXI4 突发读写 | DDR/大数组 |
| `axis` | 流式端口 | AXI4-Stream `tvalid/tready/tdata/tlast` | 连续数据流、FIFO |
| `ap_memory` | 存储端口 | BRAM 接口 | 小数组、片上 buffer |

接口综合的几个关键点：

- **位宽**：`m_axi` 数据宽度 64/128/512 bit 会改变每拍传输元素数；如果内部 MAC 并行度是 16 个 int8，接口至少要有能力每拍提供足够元素。
- **突发**：AXI4 的 burst 能摊薄地址和握手开销；逐元素传输会浪费带宽。
- **对齐**：非对齐访问可能拆成多次传输，降低有效带宽。
- **反压**：AXI4-Stream 的 `tready=0` 会向上游传播；内部流水线要能停顿，否则丢数据。
- **控制面与数据面分离**：`s_axi` 配参数和启动，`m_axi`/`axis` 搬数据；不要把大块数据塞进控制寄存器。

下面的 HLS 接口片段是 guided 示例，**未在本机综合**：

```cpp
#include "hls_stream.h"
#include "ap_int.h"

extern "C" void gemm_stream(hls::stream<ap_int<8>>& a_stream,
                            hls::stream<ap_int<8>>& b_stream,
                            hls::stream<ap_int<32>>& c_stream,
                            int tiles) {
#pragma HLS INTERFACE axis port=a_stream
#pragma HLS INTERFACE axis port=b_stream
#pragma HLS INTERFACE axis port=c_stream
#pragma HLS INTERFACE s_axilite port=tiles
#pragma HLS INTERFACE ap_ctrl_hs port=return
#pragma HLS DATAFLOW

    // 真实实现需要在这里放 producer/consumer 任务，
    // 例如 a_loader、b_loader、mac_engine、c_writer。
    // 任务之间用 stream 连接，并由 DATAFLOW 让它们并发。
}
```

这段代码只展示接口和 dataflow 的位置；真正的任务划分、stream 深度和同步需要在 Vitis HLS 中验证。不要把它当成已经综合通过的实现。

## 双缓冲：什么时候有用，什么时候没用

设每个 tile 的计算时间为 `T_compute`，DMA 搬运时间为 `T_dma`，tile 数为 `N_tiles`。

没有重叠：

```text
T_serial = N_tiles * (T_compute + T_dma)
```

有双缓冲：

```text
T_overlap = N_tiles * max(T_compute, T_dma)
```

如果 `T_compute > T_dma`，DMA 可以被计算完全遮住，加速比接近 `(T_compute + T_dma) / T_compute`。如果 `T_dma > T_compute`，系统受带宽限制，双缓冲只能把计算遮住，整体仍由 DMA 决定。

双缓冲的代价：

- A/B buffer 容量翻倍，BRAM/URAM 占用增加；
- 需要 ping-pong 控制、同步和地址切换；
- 如果计算和 DMA 共享同一个内存端口或 AXI 通道，可能发生端口争用；
- 双缓冲会增加控制状态机和验证边界（切换时机、最后一拍、复位）。

## 底层机制：dataflow 如何并发与同步

HLS dataflow 不是简单地把函数并行执行。工具会分析任务间的读写依赖，把每个任务看作一个节点，把 stream、数组和端口看作边，再决定哪些任务可以并发、哪些必须顺序执行。

```
producer task ──stream/FIFO──► consumer task
     │                              │
     └──── ping-pong buffer ────────┘
```

同步主要靠两类机制：

- **`hls::stream` / FIFO**：带反压，生产者和消费者按 token 同步；FIFO 深度决定能缓冲多少 token。
- **ping-pong buffer + barrier**：用两块 buffer 交替，配合任务启动/完成信号；适合大块数据，但同步逻辑更复杂。

如果两个任务访问同一个数组而没有 stream/barrier，工具会保守地串行化，甚至报 dataflow 检查错误。FIFO 太浅会让生产者频繁停顿；太深会浪费 BRAM；如果存在环形依赖且 FIFO 深度不够，还可能死锁。

一个实用的 dataflow 检查清单：

1. 每个任务只通过明确的 stream 或 ping-pong buffer 通信；
2. 生产者不会在消费者未消费时覆盖同一块 buffer；
3. FIFO 深度足以覆盖生产/消费速率差和突发长度；
4. 没有环依赖，或者环上有足够的缓冲；
5. 任务级延迟和吞吐与外部接口带宽匹配。

## 实测：一个可复现的 GEMM DSE 模型

下面的脚本枚举 `tile ∈ {8,16,32,64}`、`parallel ∈ {4,8,16,32}`，用显式假设估算 DRAM 字节数、计算周期、算力上限、带宽上限、有效吞吐、BRAM36 数量和 DSP 数量。

```python
#!/usr/bin/env python3
"""Teaching-level DSE model for a tiled 256x256x256 GEMM accelerator.

All resource numbers are estimates from explicit assumptions, not synthesis
reports. Replace the assumptions with vendor reports before making decisions.
"""
from math import ceil

M = N = K = 256
ELEM_BYTES = 1          # int8 input elements
ACC_BYTES = 4           # int32 accumulator/output
FREQ_MHZ = 300.0
DRAM_BW_GBS = 2.0
BRAM36_BYTES = 4608     # 36 Kib = 4608 bytes
PIPE_OVERHEAD = 16      # cycles of fill/drain per tile
TILE_CHOICES = (8, 16, 32, 64)
PARALLEL_CHOICES = (4, 8, 16, 32)

def evaluate(tile: int, parallel: int) -> dict:
    tiles = ceil(M / tile) * ceil(N / tile)
    flops = 2 * M * N * K
    dram_bytes = tiles * (2 * tile * K) * ELEM_BYTES + M * N * ACC_BYTES
    cycles_per_tile = ceil(tile * tile * K / parallel) + PIPE_OVERHEAD
    total_cycles = tiles * cycles_per_tile
    compute_gops = flops / (total_cycles / (FREQ_MHZ * 1e6)) / 1e9
    memory_gops = (flops / dram_bytes) * DRAM_BW_GBS
    effective_gops = min(compute_gops, memory_gops)
    # Double-buffered A/B tiles plus one C tile.
    onchip_bytes = 4 * tile * K * ELEM_BYTES + tile * tile * ACC_BYTES
    bram36 = ceil(onchip_bytes / BRAM36_BYTES)
    return {
        "tile": tile, "parallel": parallel, "tiles": tiles,
        "dram_bytes": dram_bytes, "total_cycles": total_cycles,
        "compute_gops": compute_gops, "memory_gops": memory_gops,
        "effective_gops": effective_gops, "bram36": bram36,
        "onchip_bytes": onchip_bytes,
    }

def dominates(a: dict, b: dict) -> bool:
    return (b["effective_gops"] >= a["effective_gops"]
            and b["bram36"] <= a["bram36"]
            and b["parallel"] <= a["parallel"]
            and (b["effective_gops"] > a["effective_gops"]
                 or b["bram36"] < a["bram36"]
                 or b["parallel"] < a["parallel"]))

def pareto(rows):
    return [a for a in rows if not any(dominates(a, b) for b in rows if a is not b)]

def overlap(tile=16, parallel=16):
    r = evaluate(tile, parallel)
    compute_us = r["total_cycles"] / r["tiles"] / (FREQ_MHZ * 1e6) * 1e6
    dma_us = (2 * tile * K * ELEM_BYTES) / (DRAM_BW_GBS * 1e9) * 1e6
    serial_us = r["tiles"] * (compute_us + dma_us)
    overlap_us = r["tiles"] * max(compute_us, dma_us)
    return compute_us, dma_us, serial_us, overlap_us

if __name__ == "__main__":
    rows = [evaluate(t, p) for t in TILE_CHOICES for p in PARALLEL_CHOICES]
    print("tile  P   DRAM_MB  cycles     compute  memory  effective  BRAM36  DSP")
    for r in rows:
        print(f"{r['tile']:4d} {r['parallel']:2d} {r['dram_bytes']/1e6:8.3f} "
              f"{r['total_cycles']:9d} {r['compute_gops']:8.2f} "
              f"{r['memory_gops']:7.2f} {r['effective_gops']:10.2f} "
              f"{r['bram36']:7d} {r['parallel']:4d}")
    print("\nPareto front (max effective GOPS, min BRAM36, min DSP):")
    for r in pareto(rows):
        print(f"tile={r['tile']:2d} P={r['parallel']:2d} "
              f"effective={r['effective_gops']:.2f} GOPS "
              f"BRAM36={r['bram36']} DSP={r['parallel']}")
    for max_bram, max_dsp in ((4, 16), (8, 32)):
        ok = [r for r in rows if r["bram36"] <= max_bram and r["parallel"] <= max_dsp]
        best = max(ok, key=lambda r: r["effective_gops"]) if ok else None
        if best:
            print(f"budget BRAM36<={max_bram}, DSP<={max_dsp} -> "
                  f"tile={best['tile']} P={best['parallel']} "
                  f"effective={best['effective_gops']:.2f} GOPS")
    c, d, s, o = overlap()
    print(f"\nDouble buffer example (tile=16, P=16):")
    print(f"compute={c:.3f} us/tile, DMA={d:.3f} us/tile")
    print(f"serial={s/1000:.3f} ms, overlapped={o/1000:.3f} ms, speedup={s/o:.2f}x")
```

运行：

```bash
python3 dse_gemm.py
```

实测输出：

```text
tile  P   DRAM_MB  cycles     compute  memory  effective  BRAM36  DSP
   8  4    4.456   4210688     2.39   15.06       2.39       2    4
   8  8    4.456   2113536     4.76   15.06       4.76       2    8
   8 16    4.456   1064960     9.45   15.06       9.45       2   16
   8 32    4.456    540672    18.62   15.06      15.06       2   32
  16  4    2.359   4198400     2.40   28.44       2.40       4    4
  16  8    2.359   2101248     4.79   28.44       4.79       4    8
  16 16    2.359   1052672     9.56   28.44       9.56       4   16
  16 32    2.359    528384    19.05   28.44      19.05       4   32
  32  4    1.311   4195328     2.40   51.20       2.40       8    4
  32  8    1.311   2098176     4.80   51.20       4.80       8    8
  32 16    1.311   1049600     9.59   51.20       9.59       8   16
  32 32    1.311    525312    19.16   51.20      19.16       8   32
  64  4    0.786   4194560     2.40   85.33       2.40      18    4
  64  8    0.786   2097408     4.80   85.33       4.80      18    8
  64 16    0.786   1048832     9.60   85.33       9.60      18   16
  64 32    0.786    524544    19.19   85.33      19.19      18   32

Pareto front (max effective GOPS, min BRAM36, min DSP):
tile= 8 P= 4 effective=2.39 GOPS BRAM36=2 DSP=4
tile= 8 P= 8 effective=4.76 GOPS BRAM36=2 DSP=8
tile= 8 P=16 effective=9.45 GOPS BRAM36=2 DSP=16
tile= 8 P=32 effective=15.06 GOPS BRAM36=2 DSP=32
tile=16 P= 4 effective=2.40 GOPS BRAM36=4 DSP=4
tile=16 P= 8 effective=4.79 GOPS BRAM36=4 DSP=8
tile=16 P=16 effective=9.56 GOPS BRAM36=4 DSP=16
tile=16 P=32 effective=19.05 GOPS BRAM36=4 DSP=32
tile=32 P= 4 effective=2.40 GOPS BRAM36=8 DSP=4
tile=32 P= 8 effective=4.80 GOPS BRAM36=8 DSP=8
tile=32 P=16 effective=9.59 GOPS BRAM36=8 DSP=16
tile=32 P=32 effective=19.16 GOPS BRAM36=8 DSP=32
tile=64 P= 4 effective=2.40 GOPS BRAM36=18 DSP=4
tile=64 P= 8 effective=4.80 GOPS BRAM36=18 DSP=8
tile=64 P=16 effective=9.60 GOPS BRAM36=18 DSP=16
tile=64 P=32 effective=19.19 GOPS BRAM36=18 DSP=32
budget BRAM36<=4, DSP<=16 -> tile=16 P=16 effective=9.56 GOPS
budget BRAM36<=8, DSP<=32 -> tile=32 P=32 effective=19.16 GOPS

Double buffer example (tile=16, P=16):
compute=13.707 us/tile, DMA=4.096 us/tile
serial=4.557 ms, overlapped=3.509 ms, speedup=1.30x
```

怎么读这张表：

- **tile=8, P=32**：计算上限 18.62 GOPS，但带宽上限只有 15.06 GOPS，所以有效吞吐被压到 15.06。它占用 2 个 BRAM36，适合带宽更紧或片上存储很小的场景。
- **tile=16, P=32**：带宽上限 28.44 GOPS，计算上限 19.05 GOPS，进入算力受限区；BRAM36 增加到 4。它比 tile=8 更均衡。
- **tile=32/64, P=32**：有效吞吐只从 19.16 增加到 19.19，但 BRAM36 从 8 增加到 18。继续增大 tile 的收益已经很小，成本却明显上升。
- **预算筛选**：如果 BRAM36 不超过 4、DSP 不超过 16，模型推荐 tile=16、P=16，约 9.56 GOPS；如果预算放宽到 8 个 BRAM36 和 32 个 DSP，推荐 tile=32、P=32。
- **Pareto 前沿**：在这组假设下，很多配置都“不严格被支配”，因为每增加一点资源都能换一点吞吐。真实工程会用预算、时序和接口带宽进一步筛选，而不是只看 Pareto 集合。
- **双缓冲**：tile=16、P=16 时，计算 13.707 us/tile，DMA 4.096 us/tile；串行总时间 4.557 ms，重叠后 3.509 ms，加速 1.30 倍。因为计算时间大于 DMA，DMA 可以被完全遮住。

这些数字是模型预测，不是 Vitis HLS 或 Vivado 的实测结果。模型的价值在于把假设写清楚：换成实际器件的频率、带宽、BRAM 和 DSP 数量后，你可以重新跑表，并知道每个选择的瓶颈在哪里。

## DSE 应该怎么做

一个可复现的 DSE 流程：

1. **定义输入空间**：shape、dtype、tile、parallel、unroll、buffer depth、interface width。
2. **定义约束**：目标器件的 LUT/FF/BRAM/DSP 上限、时钟周期、接口带宽、功耗预算。
3. **定义目标**：最大吞吐、最小 latency、最小面积、最小能耗，或加权组合。
4. **快速筛选模型**：用 roofline/周期模型排除明显不划算的点，减少综合次数。
5. **综合验证候选点**：只对 Pareto 前沿或预算内的候选点跑 HLS/Vivado，收集真实报告。
6. **更新模型**：用实测 Fmax、资源、吞吐校正模型参数，再搜索下一轮。
7. **固定配置并回归**：把最终配置写入版本控制，跑功能回归、时序回归和资源检查。

编译器工程师可以把 DSE 看成“带约束的调度/映射搜索”：tile 是循环分块，parallel 是空间展开，buffer depth 是存储分配，接口宽度是数据布局。不同点在于目标函数包含硬件资源和时序。

## 对比与取舍

| 架构 | 吞吐 | 面积 | 控制复杂度 | 适用场景 |
|---|---|---|---|---|
| 串行 DMA + 计算 | 低 | 小 | 低 | 原型、低功耗 |
| 单循环 pipeline | 中 | 中 | 中 | 规则流式处理 |
| dataflow + 双缓冲 | 高 | 中高 | 高 | 大矩阵、连续流 |
| 多引擎并行 | 很高 | 高 | 很高 | 高吞吐加速器 |
| 脉动阵列 | 很高 | 高 | 高（局部控制） | 深度学习、规则矩阵 |

选择时先看瓶颈：如果 DMA 是瓶颈，增加计算并行度没有意义；如果计算是瓶颈，先看 II 和资源，再看 tile；如果两者接近，双缓冲和 dataflow 能把串行等待隐藏掉。

## 踩雷集锦

1. **以为加了 `DATAFLOW` 就会自动并发**：任务之间没有 stream/FIFO 或存在共享内存依赖时，工具可能无法并发，甚至报 dataflow 检查错误。
2. **FIFO 深度拍脑袋**：太浅会频繁反压或死锁，太深会浪费 BRAM；要根据生产/消费速率和突发长度计算。
3. **双缓冲没有检查带宽**：如果 DMA 比计算慢，双缓冲只能遮住计算，整体仍受带宽限制；此时应该优化数据复用或接口，而不是继续加计算单元。
4. **不同配置不在同一条件下比较**：时钟频率、精度、接口位宽、测试数据不同，比较结果没有意义。对比表必须写清约束。
5. **把 DSE 模型当综合报告**：模型只能做早期筛选；最终 Fmax、LUT/FF/BRAM/DSP 必须来自综合/实现报告。
6. **忽略接口对齐和 burst**：`m_axi` 的非对齐访问、过小的 burst 或过窄的数据位宽会显著降低有效带宽。
7. **只看平均吞吐，不看尾延迟和反压**：连续流场景要看稳态吞吐，交互式场景还要看单次 latency 和最坏情况。

## 进阶：多级 tiling 与流水线平衡

真实 GEMM 加速器通常有多级 tiling：

```
DDR tile (大块) ──► BRAM tile (中块) ──► PE 局部 tile (小块) ──► 寄存器
```

- **外层 tile** 决定 DRAM 访存和复用；
- **中层 tile** 决定 BRAM 容量和端口；
- **内层 tile** 决定 PE 阵列的并行度和寄存器复用；
- **双缓冲** 可以放在 DDR→BRAM 层，也可以放在 BRAM→PE 层；
- **dataflow** 可以把 load、compute、store 拆成独立任务，用 FIFO 连接。

设计时要让每一级的吞吐匹配：DDR 带宽、BRAM 端口、MAC 数量和输出写回能力。任何一级明显慢于其他级，都会成为整体瓶颈。编译器工程师可以把这看成“多级存储层次上的调度问题”：每一级都有自己的容量、带宽和延迟，目标是让数据在正确的时间出现在正确的位置。

## 动手练习

1. 运行 `dse_gemm.py`，把 `DRAM_BW_GBS` 改成 1.0 和 10.0，比较有效吞吐和预算推荐配置如何变化。
2. 把 `BRAM36_BYTES` 改成 18432（假设更大的存储块或不同器件），观察 BRAM36 列的变化。
3. 给脚本增加一个目标函数 `score = effective_gops / (bram36 + parallel)`，看看排名前五的配置是什么，并解释这个分数是否合理。
4. 修改 `overlap()`，分别计算 `T_compute > T_dma` 和 `T_dma > T_compute` 两种情况的加速比，验证公式。
5. 如果你有 Vitis HLS，把本章的 guided `gemm_stream` 补成可综合的 producer/compute/consumer 三任务 dataflow，综合后记录 `csynth.rpt` 中的 latency、II、BRAM、DSP 和 FIFO 深度。
6. 用 Practice B 的 2×2 RTL 引擎作为 compute 任务，写一个 Python 模型估算加入双缓冲后的吞吐，并说明 RTL 侧还需要增加哪些控制信号。

## 本章重点整理

- `dataflow` 让不同任务并发，`pipeline` 让同一循环的迭代重叠；两者解决的是不同层次的并行。
- 接口综合决定外部吞吐：`axis` 流式、`m_axi` 突发、`s_axi` 控制、`ap_memory` 片上存储，各有握手和带宽约束。
- 双缓冲把串行 `compute + DMA` 变成 `max(compute, DMA)`，但会增加存储和同步成本；收益取决于瓶颈在哪一侧。
- DSE 把 tile、并行度、缓冲和接口映射到吞吐/面积/时序指标，用模型先筛选，再用综合报告校正。
- 任何模型数字都要写清假设；没有综合报告时，不能把模型预测写成实测结果。

## 自我检核

- [ ] 能解释 `dataflow` 和 `pipeline` 的区别，并各举一个适用场景。
- [ ] 能说出 `m_axi`、`s_axi`、`axis`、`ap_memory` 的职责和典型吞吐约束。
- [ ] 能推导双缓冲的 `T_serial` 和 `T_overlap`，并判断什么时候没有收益。
- [ ] 能解释 DSE 表中 `compute`、`memory`、`effective` 三列的关系。
- [ ] 能根据 BRAM/DSP 预算从 DSE 表中选出一个配置，并说明取舍。
- [ ] 能列出至少三个让 dataflow 无法并发或死锁的原因。

## 延伸阅读

- **[Vitis HLS User Guide (UG1399)](https://docs.amd.com/r/en-US/ug1399-vitis-hls)** — AMD/Xilinx
  - **读哪里**：Dataflow、Interfaces、Pragmas、Arrays 和 Design Optimization 章节；重点看 `DATAFLOW` 检查规则和 `m_axi`/`axis` 接口。
  - **能学到什么**：工业 HLS 工具如何综合 dataflow、FIFO、双缓冲和 AXI 接口，以及常见错误报告。
  - **和本章的关联**：本章的接口表和 dataflow 示意图对应 UG1399 的接口/优化章节，实际工程以工具文档为准。

- **[Vitis HLS Introductory Examples](https://github.com/Xilinx/Vitis-HLS-Introductory-Examples)** — Xilinx
  - **读哪里**：`Interface`、`Dataflow`、`Pipelining` 目录；优先看 `stream` 和 `dataflow` 示例。
  - **能学到什么**：可运行的 HLS 工程如何写 `hls::stream`、FIFO 深度和 Tcl 综合脚本。
  - **和本章的关联**：本章的 guided `gemm_stream` 可以对照这些示例补全；本机缺少 Vitis HLS，因此没有伪造综合数字。

- **[TVM: An Automated End-to-End Optimizing Compiler for Deep Learning](https://www.usenix.org/conference/osdi18/presentation/chen)** — Chen et al.，OSDI 2018
  - **读哪里**：schedule 抽象、loop tiling、memory hierarchy 和 auto-tuning 部分。
  - **能学到什么**：如何把 tile、并行、缓存和流水线表示成可搜索的 schedule 空间。
  - **和本章的关联**：本章的 DSE 枚举是手工版 schedule 搜索；TVM 把这套思想产品化到深度学习编译器。

- **[Gemmini: Enabling Systematic Deep-Learning Architecture Evaluation via Full-Stack Integration](https://doi.org/10.1109/DAC18074.2021.9586216)** — Genc et al.，DAC 2021
  - **读哪里**：架构参数、数据流、存储层次和软硬件协同评估部分。
  - **能学到什么**：一个可参数化的 GEMM 加速器如何做系统级 DSE，以及编译器/运行时如何配合。
  - **和本章的关联**：本章的 tile/parallel/BRAM/DSP 取舍在 Gemmini 里有更完整的工程实现和评估方法。

- **[Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785)** — Williams, Waterman, Patterson，CACM 2009
  - **读哪里**：arithmetic intensity 和 roofline 模型部分。
  - **能学到什么**：如何把带宽上限和算力上限放进同一个 DSE 目标函数。
  - **和本章的关联**：DSE 表中的 `compute` 和 `memory` 两列就是 roofline 的两个上界，`effective` 是两者的最小值。

下一章进入硬件 IR：看 MLIR、CIRCT 和 Calyx 如何把高层计算图逐步 lower 到硬件控制与数据流。

→ [Practice C HLS vs RTL GEMM 对比](./practice-c-hls-vs-rtl-gemm.md)
