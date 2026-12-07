# 练习 D — 并发、动态并行与性能归因

> **目标**：把 Ch 23–25 的三件事拼成一个可复现的实验包：用 pinned memory、多流与 event 时间线量化传输/计算重叠；用一个小实验看清 dynamic parallelism（CDP）的启动路径与开销；最后写一份不依赖 `ncu` 的 profiling 报告，用 `cudaEvent`、手算带宽/吞吐、`-Xptxas -v` 与 `compute-sanitizer` 给每个数字找到归因。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM / 640 FP32 lane / 2 GiB / 112.1 GB/s / 1.86 TFLOP/s FP32 / L2 1 MiB），CUDA 12.4.131。`compute-sanitizer` 可用；`ncu` 在本机不可用（Pascal 不支持/权限错误），`nsys` 统计受限。实验在 `/tmp/pmpp-lab/practice-d/`，统一用 `nvcc -O3 -arch=sm_61 -lineinfo` 编译。文内输出均为本机实测；GPU 频率会波动，复现时看趋势与量级。

---

## 为什么需要这个？

单个 kernel 写对，只说明你掌握了线程与内存。真实 GPU 程序还要回答三个更难的问题：

1. **数据什么时候到 GPU？** 一个 64 MiB 的数组，H2D、kernel、D2H 串行执行时，copy engine 和 SM 大部分时间在互相等。流（stream）让你把不同 chunk 的传输与计算排进同一条时间线，但重叠不是免费的：pageable memory 会偷偷同步，流的数量超过 copy engine 数量也不会继续加速。
2. **谁在启动 kernel？** 主机端循环启动大量小 kernel 时，每次 launch 都有驱动与队列开销。dynamic parallelism 允许 GPU 上的父 kernel 直接启动子 kernel，省掉主机往返。但子 kernel 的调度仍要经过设备运行时，网格太大、递归太深时，收益会被尾延迟吃掉。
3. **这个数字为什么是这个值？** 没有 `ncu` 的硬件计数器时，仍然可以用事件计时、逻辑字节/FLOP 账、编译器的寄存器报告和 sanitizer 把“快/慢”拆成可检验的假设。反过来，如果只会贴一个时间，没有数据规模、计时方式和归因，这个数字对性能工程没有价值。

PMPP 的 Ch 23–25 分别讲并发、动态并行与更高级的实践。这个练习把它们放进同一套测量框架，因为真实项目里三者经常同时出现：一个推理服务用多流重叠预处理与计算，用 CDP 处理不规则的递归任务，最后由工程师判断瓶颈在传输、启动还是计算。

---

## 先建立直觉：三条时间线

先看三条时间线。每一条都表示“同一个 4-chunk 任务”在 GPU 上的执行顺序。

```
A. pageable + 单流：每次拷贝都要等主机缓冲区就位

H2D0 | K0 | D2H0 || H2D1 | K1 | D2H1 || H2D2 | K2 | D2H2 || H2D3 | K3 | D2H3
      └── 一次只有一件事在做，copy engine 与 SM 轮流空闲 ──┘

B. pinned + 单流：拷贝本身变快，但仍然串行

H2D0 | K0 | D2H0 | H2D1 | K1 | D2H1 | H2D2 | K2 | D2H2 | H2D3 | K3 | D2H3

C. pinned + 4 流：不同 chunk 的阶段可以叠在一起

stream0  H2D0 | K0 | D2H0
stream1     H2D1 | K1 | D2H1
stream2        H2D2 | K2 | D2H2
stream3           H2D3 | K3 | D2H3
          └── 重叠发生在“阶段之间”，不是把 112.1 GB/s 乘以 4 ──┘
```

三个直觉先钉住：

- **pinned 解决的是“主机内存能不能被 DMA 直接读”**，不是“多流能不能重叠”。pageable 缓冲区要先拷进驱动内部 staging buffer，`cudaMemcpyAsync` 常常在 host 侧阻塞。
- **多流解决的是“不同队列的 work 能不能同时排队”**，上限由 copy engine 数量、SM 资源和依赖关系共同决定。本机 `asyncEngineCount=2`，H2D 与 D2H 可以各走一个引擎，但同方向的多个 H2D 仍会排队。
- **event 是时间线上的刻度**，不是性能计数器。它能告诉你“这段区间用了多久”，但不能直接告诉你“L2 miss 了多少”。后者需要 `ncu`；本机没有，就用逻辑账与微基准替代。

> 如果你对 stream 与 event 的 API 还不熟，先回看 [Ch 23 — 流、集群与并发](./23-streams-clusters.md) 的“流与事件”一节；CDP 的父子网格关系见 [Ch 24 — 动态并行](./24-dynamic-parallelism.md)。

---

## 任务规格

### 实验 1：streams 重叠

固定 4 个 chunk，每个 chunk 4,194,304 个 `float`（16 MiB）。对每个 chunk 执行：

```
H2D 16 MiB -> scale_kernel(y = 2x + 1) -> D2H 16 MiB
```

`scale_kernel` 用 grid-stride，grid=160、block=256。比较三种执行方式：

| 方案 | 主机内存 | 流 | 目的 |
|---|---|---|---|
| A | pageable `malloc` | 默认流 | 基线 |
| B | `cudaMallocHost` | 默认流 | 隔离 pinned 的收益 |
| C | `cudaMallocHost` | 4 条 stream | 隔离多流的收益 |

计时要求：

- 每个阶段用一对 `cudaEvent` 包住：H2D、kernel、D2H 各一对；另记一个全局 `t0`。
- 全部工作结束后 `cudaDeviceSynchronize()`，再记录 `end` 并 `cudaEventSynchronize(end)`，最后用 `cudaEventElapsedTime(t0,end)` 得到总时间。**不要**在异步 launch 之后立刻读时间。
- 每个阶段的时间线用 `cudaEventElapsedTime(t0, ev)` 输出，单位为 ms。
- 逻辑字节统一按 `3 × 4 × 16 MiB = 201.3 MB` 计算；有效带宽 = 逻辑字节 / 总时间。这个数字是“表观带宽”，不是 DRAM 峰值。
- 每个方案至少跑 2 次，取较稳定的一次；如果 GPU 上有其他进程，记录“并发环境”并优先比较同一轮的 A/B/C。

验收：pinned + 4 流相对 pinned + 单流有可测的重叠收益；4 个 chunk 的输出都等于 `2*x+1`；时间线中至少能看到两个 chunk 的阶段区间相交。

### 实验 2：CDP 小实验

父 kernel `parent<<<256,32>>>`，每个 block 的 `threadIdx.x==0` 启动一个 `child<<<1,32>>>`。子 kernel 对 `out[blockIdx.x]` 做一次 `+=1`。比较：

- 主机端循环启动 256 个 `plain<<<1,32>>>`；
- 一次 CDP 父 kernel 启动 256 个子 kernel。

计时用 `cudaEvent` 包住 50 次迭代，除以 50 得到每次迭代的毫秒数，再除以 256 得到每个 launch 的微秒数。要求：

- 编译加 `-rdc=true` 与 `-lcudadevrt`；
- 先验证 256 个子 launch 全部落地（`out[i]==1`）；
- 再跑第二遍，验证 `out[i]==2`，确认子 kernel 不是“只执行一次”的假象；
- 报告 host/CDP 的比值，并解释这个比值在子 kernel 变大、父网格超过 residency 时会怎样变化。

验收：CDP 版本结果正确；能看到 CDP 在“大量极小 launch”场景下的优势，也能说出它的适用边界。

### 实验 3：一份不靠 `ncu` 的 profiling 报告

在 `/tmp/pmpp-lab/practice-d/profile.cu` 里实现四个 microbenchmark：

1. `add_naive`：一维 vector add，`N=16,777,216`，每线程一个元素。
2. `add_grid`：同样的加法，grid-stride，grid=640、block=256。
3. `add_vec4`：`float4` 版本的 grid-stride。
4. `gather_stride8`：`c[i]=a[i*8]`，故意让每个 32-byte sector 只用到 4 字节。
5. `fma_chain`：每线程 4 条独立 FMA 链，跑 4096 次迭代，作为 compute-bound 对照。

对每个 kernel 报告：

```
ms, GB/s = 逻辑字节 / ms / 1e6, % peak = GB/s / 112.1,
GFLOP/s = FLOP / ms / 1e6, 以及 roofline 所需的 arithmetic intensity
```

同时给出：

- `nvcc -Xptxas -v` 的寄存器、shared memory、spill 报告；
- `compute-sanitizer --tool memcheck` 的 `ERROR SUMMARY`；
- 一段 8–15 行的文字，说明每个数字的归因：是带宽、指令、占用率，还是计时/启动开销。

验收：报告里每个性能断言都能对应到一个公式或一条编译/运行输出；不能出现“ncu 显示 L2 命中率 XX%”这种本机无法产生的数据。

### 文件与构建

```
/tmp/pmpp-lab/practice-d/
├── streams.cu      # 实验 1
├── cdp.cu          # 实验 2
├── profile.cu      # 实验 3
├── streams.out
├── cdp.out
├── profile.out
├── ptxas.out
└── sanitizer.out
```

```bash
nvcc -O3 -arch=sm_61 -lineinfo streams.cu -o streams
nvcc -O3 -arch=sm_61 -lineinfo -rdc=true cdp.cu -o cdp -lcudadevrt
nvcc -O3 -arch=sm_61 -lineinfo -Xptxas -v profile.cu -o profile 2> ptxas.out
```

禁止调用 cuBLAS、Thrust 或任何现成 benchmark；kernel 自己写。允许用 C++ 标准库做主机端分配与参考计算。

---

## 期望输出

### 实验 1：三条时间线

下面是本机一次代表性运行（空闲窗口，GPU 约 1.78 GHz）。时间线省略了部分空格，数字单位是 ms。

```
device: NVIDIA GeForce GTX 1050 sm_61 SMs=5 copyEngines=2
  pageable/1-stream timeline (ms, relative to t0):
    chunk 0  H2D [  0.00,  2.03]  K [  2.03,  2.40]  D2H [  2.40,  4.62]
    chunk 1  H2D [  4.62,  6.67]  K [  6.68,  7.04]  D2H [  7.04,  9.23]
    chunk 2  H2D [  9.23, 11.22]  K [ 11.22, 11.59]  D2H [ 11.59, 13.68]
    chunk 3  H2D [ 13.68, 15.64]  K [ 15.65, 16.01]  D2H [ 16.02, 18.12]
    total 18.136 ms, logical bytes 201.3 MB, apparent 11.1 GB/s
  pinned/1-stream timeline (ms, relative to t0):
    chunk 0  H2D [  0.00,  1.43]  K [  1.43,  1.80]  D2H [  1.80,  3.32]
    chunk 1  H2D [  3.32,  4.76]  K [  4.76,  5.13]  D2H [  5.13,  6.70]
    chunk 2  H2D [  6.70,  8.15]  K [  8.15,  8.52]  D2H [  8.52, 10.05]
    chunk 3  H2D [ 10.05, 11.46]  K [ 11.46, 11.82]  D2H [ 11.82, 13.37]
    total 13.388 ms, logical bytes 201.3 MB, apparent 15.0 GB/s
  pinned/4-stream timeline (ms, relative to t0):
    chunk 0  H2D [  0.00,  1.39]  K [  1.39,  1.84]  D2H [  1.84,  4.09]
    chunk 1  H2D [  0.04,  5.55]  K [  5.56,  6.00]  D2H [  6.01,  8.13]
    chunk 2  H2D [  0.06,  7.69]  K [  7.69,  8.10]  D2H [  8.11,  9.65]
    chunk 3  H2D [  0.07,  3.35]  K [  3.35,  3.80]  D2H [  3.81,  6.24]
    total 9.656 ms, logical bytes 201.3 MB, apparent 20.9 GB/s

summary
  pageable + 1 stream :  18.136 ms  11.1 GB/s
  pinned   + 1 stream :  13.388 ms  15.0 GB/s
  pinned   + 4 streams:   9.656 ms  20.9 GB/s  speedup vs pinned/1 1.39x
  maxerr after 4-stream run: 0.0e+00 PASS
```

先读三件事：

- pageable → pinned，单流从 18.1 ms 降到 13.4 ms。这部分收益来自去掉 staging buffer 的同步拷贝，与多流无关。
- pinned 单流 → pinned 四流，从 13.4 ms 降到 9.66 ms，约 1.39×。四流没有把时间降到 1/4，因为同方向 H2D 仍共享 copy engine，且 D2H 与 H2D 的引擎/队列有竞争。
- 时间线里 chunk 1 的 H2D 从 0.04 ms 开始，但到 5.55 ms 才结束；它和 chunk 0 的 D2H、kernel 区间相交。重叠真实存在，但被 copy engine 排队拉长。

### 实验 2：CDP 启动开销

```
device: NVIDIA GeForce GTX 1050 sm_61 SMs=5 CDP=coop-capable
CDP correctness: 256/256 child launches landed (PASS)
host loop    256 tiny launches:    0.333 ms/iter  (1.3 us/launch)
CDP parent   256 child launches:    0.126 ms/iter  (0.5 us/child)
ratio host/CDP: 2.63x
after reset, one CDP pass: d[0]=1.0 d[255]=1.0 (expected 1.0)
after second CDP pass: d[0]=2.0 d[255]=2.0 (expected 2.0)
```

这里比较的是“256 个极小 kernel”的 launch 开销，不是 kernel 计算时间。CDP 把 256 次主机 launch 压成一次父 launch + 256 次设备端 launch，所以 2.63× 的比值并不奇怪。注意 Ch 24 的对照实验用 `parent<<<1,256>>>` + `child<<<1,1>>>`，测到 CDP 比 host 慢 3.1×（0.949 ms vs 0.307 ms）；本实验用 `parent<<<256,32>>>`，父 block 可以并发提交，才看到相反的趋势。两个数字都真实，报告时必须带上网格配置。换成一个每 child 做 1 ms 计算的 kernel，launch 开销占比下降，比值会迅速接近 1；换成一个父网格超过 GPU residency 的实验，子 launch 要等父 block 被调度，尾延迟会变差。这两个方向的实验放在“动手练习”里。

### 实验 3：profiling 报告

```
device: NVIDIA GeForce GTX 1050 sm_61 SMs=5 clock=1455 MHz mem=3504 MHz bus=128-bit
ridge point = 16.6 FLOP/byte

vector add N=16777216, logical bytes=201.3 MB, peak BW=112.1 GB/s
  naive                2.122 ms    94.9 GB/s   84.6% peak  7.91 GFLOP/s
  grid-stride          2.100 ms    95.9 GB/s   85.5% peak  7.99 GFLOP/s
  float4 grid-stride   2.083 ms    96.7 GB/s   86.2% peak  8.06 GFLOP/s
  speedup grid/naive 1.01x, vec4/naive 1.02x

strided gather (stride=8) N=2097152
    0.800 ms  useful 21.0 GB/s  actual DRAM 94.4 GB/s  sector efficiency 22.2%

FMA chain: 640 blocks x 256 threads x 4096 iters x 4 FMA
    2.524 ms  2127 GFLOP/s  114.4% of nominal 1.86 TFLOP/s
```

对应的 `-Xptxas -v` 关键行：

```
add_naive:        Used 8 registers,  348 bytes cmem[0]
add_grid:         Used 10 registers, 348 bytes cmem[0]
add_vec4:         Used 14 registers, 348 bytes cmem[0]
gather_stride8:   Used 12 registers, 340 bytes cmem[0]
fma_chain:        Used 8 registers,  332 bytes cmem[0], 8 bytes cmem[2]
全部 kernel: 0 bytes spill stores, 0 bytes spill loads
```

`compute-sanitizer --tool memcheck`：

```
========= ERROR SUMMARY: 0 errors
```

这份报告要说清楚四件事：

1. **vector add 是带宽受限**。逻辑字节 `3 × N × 4 = 201.3 MB`；8.06 GFLOP/s 看似很低，但算术强度只有 `N FLOP / 201.3 MB ≈ 0.083 FLOP/byte`，远低于 ridge point 16.6，瓶颈只能是内存。
2. **naive 与 grid-stride 几乎一样**。`N` 很大时，naive 的 grid 已经足够填满 5 个 SM；grid-stride 的优势主要在 `N` 小、grid 需要固定或需要控制尾效应时出现。float4 也只快 2%，因为向量化减少的是指令数，不是 DRAM 字节数。
3. **stride=8 的 gather 是“有用带宽”骗局**。每个 warp 读 32 个元素，但元素间隔 32 字节，硬件仍要搬回整段 sector；有用字节 16.8 MB，实际 DRAM 流量约 75.5 MB，sector efficiency 22.2%。如果只报告“有用带宽 21.0 GB/s”，会误判成访问模式没问题。
4. **FMA chain 超过标称 1.86 TFLOP/s 不代表物理峰值被打破**。标称值按 1455 MHz 计算，实测时 GPU boost 到约 1.78 GHz；2.13 TFLOP/s 对应约 87% 的 boost 峰值。报告里要写清时钟假设，不能把 boost 后的数字和 base 峰值直接比较。

---

## 底层机制：重叠、启动与归因

### 为什么 pinned 能省时间

pageable 主机内存的物理页可能被换出，DMA 引擎不能直接拿它的地址。驱动会在内部准备一块 pinned staging buffer，先把数据从 pageable 拷进去，再发起 DMA；`cudaMemcpyAsync` 在这个阶段经常同步等待。`cudaMallocHost` 分配的是 page-locked memory，DMA 可以直接读，host 侧只负责把请求排进队列。

代价是 pinned 内存不能被 OS 换出。分配太多会挤压系统可用内存，甚至让其他进程变慢。生产代码通常用固定大小的 pinned buffer 池，而不是每个 tensor 都 `cudaMallocHost`。

### 为什么多流不是线性加速

本机 `asyncEngineCount=2`，通常对应一个 H2D 引擎和一个 D2H 引擎。四条流可以同时排队，但：

- 同方向的 H2D 仍要串行使用同一个引擎；
- kernel 之间会争 SM；5 个 SM 上同时跑 4 个 scale_kernel，每个 kernel 的 block 数会被摊薄；
- 默认流与其它流之间有隐式同步语义（除非用 `cudaStreamNonBlocking` 或 per-thread default stream），实验里要明确用的哪条流。

所以 1.39× 是“copy 与 compute 阶段重叠 + 部分 D2H 重叠”的结果，不是“4 条流 = 4 倍带宽”。流数量继续加到 8、16，收益通常会在 copy engine 饱和后消失，甚至因为队列开销变差。

### CDP 的启动路径

主机 launch 的路径大致是：

```
host code -> CUDA runtime -> driver queue -> GPU front-end -> grid scheduler -> SM
```

CDP 的子 launch 发生在设备端：

```
parent block -> device runtime -> device-side queue -> grid scheduler -> SM
```

设备端 launch 省掉了 host→driver 的一次往返，但仍然要经过设备运行时、写入 device-side queue、由 grid scheduler 调度。子 kernel 与父 kernel 共享 GPU 资源；父 block 没有退出时，子 grid 可能要等 residency。CDP 适合“递归、分治、运行时才知道要开多少 grid”的不规则任务，不适合把本来就能一次开大的规则网格拆成很多小 grid。

### 没有 ncu 时怎么归因

本机不能跑 `ncu`，所以报告采用“可证伪的替代证据”：

```
逻辑字节 / 逻辑 FLOP  ──►  roofline 上的位置
cudaEvent 时间          ──►  实际吞吐
-Xptxas -v              ──►  寄存器 / shared / spill，判断占用率上限
compute-sanitizer       ──►  越界、未初始化、竞争
微基准（stride、FMA）    ──►  把“带宽”和“指令”分开
```

这套证据不能替代硬件计数器，但足以回答“这个 kernel 是带宽受限还是 compute 受限”“瓶颈是不是寄存器 spill”“访问模式有没有浪费 sector”。如果结论依赖 L2 命中率、DRAM 实际事务数或 warp stall 原因，必须明确写“本机无法验证，需要在支持 ncu 的机器上复测”。

---

## 如果你卡住了

1. **多流版本反而更慢**：先确认 `cudaMemcpyAsync` 的源/目的都是 pinned。pageable 指针会让异步拷贝退化成同步，四条流排在同一条隐式同步链上。再确认每条流用的是 `cudaStreamCreate` 创建的独立流，不是默认流。
2. **时间线里所有事件都是 0 或负数**：`cudaEventElapsedTime` 要求两个事件都已完成。先 `cudaDeviceSynchronize()`，再记录 `end`，再 `cudaEventSynchronize(end)`，最后才读 elapsed。跨流的事件也要等所有流 join 之后再读。
3. **CDP 编译报 `undefined reference to __cudaRegisterLinkedBinary`**：漏了 `-rdc=true` 或 `-lcudadevrt`。两个都要加；只加一个会在链接阶段或运行阶段失败。
4. **CDP 结果少几个 block**：父网格超过 residency 时，子 launch 会等父 block 被调度；如果父 kernel 在子 kernel 完成前退出，行为取决于运行时。先用小父网格（≤ SM 数 × 每 SM 可驻留 block 数）验证，再扩大；必要时在父 kernel 末尾 `cudaDeviceSynchronize()`。
5. **profiling 的百分比算错**：`GB/s = bytes / ms / 1e6`，不是 `bytes / ms / 1e9`。`% peak = GB/s / 112.1`。`GFLOP/s = FLOP / ms / 1e6`。把单位写在纸上再代数字。
6. **sanitizer 报 OOM 而不是越界**：`compute-sanitizer` 会拦截 CUDA API 错误。如果你故意跑一个“分配 2 GiB 看它失败”的 OOM 探针，sanitizer 会把这次失败计成 API error；把探针放在 `quick`/非 sanitizer 分支，或单独跑。

---

## 实作步骤建议

### Step 1：搭计时与对拍框架

先写 `bench`/`time_it` 模板：warmup 至少 3 次，正式计时 9–20 次，取中位数。所有 kernel 跑完用 `cudaDeviceSynchronize()` 收尾。写一个 `CHECK` 宏把 `cudaError_t` 转成文件名+行号，避免“静默失败”。

### Step 2：先做 pageable 单流

用 `malloc` 分配 4 个 16 MiB 主机缓冲区，默认流跑 H2D→kernel→D2H。记录每阶段事件。确认输出等于 `2*x+1`。这一步的 18 ms 是后面的对照，不要跳过。

### Step 3：pinned 与多流

把主机缓冲区换成 `cudaMallocHost`，先跑单流，确认时间降到 13 ms 量级；再创建 4 条流，每个 chunk 一条。打印每阶段相对 `t0` 的区间，检查是否有相交。若没有相交，回到卡点 1。

### Step 4：CDP

先写 `child` 和 `plain` 两个 kernel，验证主机循环版本的 256 个结果都是 1。再加 `parent`，用 `-rdc=true -lcudadevrt` 编译，验证 256 个子 launch 都落地。最后用 50 次迭代测 host/CDP 的每 launch 开销。

### Step 5：profiling 与报告

按“naive → grid-stride → float4 → stride-8 → FMA”的顺序跑。每个 kernel 先用小 `N` 验证正确，再上 16M。编译时保存 `-Xptxas -v` 到 `ptxas.out`，最后跑一次 `compute-sanitizer --tool memcheck`。报告里每个数字配一条公式和一条证据。

---

## 完整参考解答

**写完再看。** 下面只贴关键部分；完整可编译文件在 `/tmp/pmpp-lab/practice-d/`，与本机实际运行的是同一份。

<details>
<summary>点开参考实现（streams.cu / cdp.cu / profile.cu 核心）</summary>

### streams.cu：多流主循环

```cuda
static const int NCHUNK = 4;
static const size_t CHUNK_FLOATS = 4u * 1024u * 1024u;   // 16 MiB
static const size_t CHUNK_BYTES  = CHUNK_FLOATS * sizeof(float);

__global__ void scale_kernel(float* x, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)blockDim.x * gridDim.x;
  for (; i < n; i += stride) x[i] = 2.0f * x[i] + 1.0f;
}

// mode 0: 默认流顺序执行；mode 1: 每个 chunk 一条独立流
static float run_case(int mode, float* d[NCHUNK], float* h[NCHUNK], Timing& T) {
  cudaStream_t s[NCHUNK];
  for (int i = 0; i < NCHUNK; ++i) {
    if (mode == 1) CHECK(cudaStreamCreate(&s[i]));
    else s[i] = 0;
  }
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaEventRecord(T.t0));
  for (int i = 0; i < NCHUNK; ++i) {
    CHECK(cudaEventRecord(T.h2d[i][0], s[i]));
    CHECK(cudaMemcpyAsync(d[i], h[i], CHUNK_BYTES, cudaMemcpyHostToDevice, s[i]));
    CHECK(cudaEventRecord(T.h2d[i][1], s[i]));
    CHECK(cudaEventRecord(T.ker[i][0], s[i]));
    scale_kernel<<<160, 256, 0, s[i]>>>(d[i], CHUNK_FLOATS);
    CHECK(cudaEventRecord(T.ker[i][1], s[i]));
    CHECK(cudaEventRecord(T.d2h[i][0], s[i]));
    CHECK(cudaMemcpyAsync(h[i], d[i], CHUNK_BYTES, cudaMemcpyDeviceToHost, s[i]));
    CHECK(cudaEventRecord(T.d2h[i][1], s[i]));
  }
  CHECK(cudaDeviceSynchronize());
  cudaEvent_t end; cudaEventCreate(&end);
  CHECK(cudaEventRecord(end));
  CHECK(cudaEventSynchronize(end));
  float total; CHECK(cudaEventElapsedTime(&total, T.t0, end));
  cudaEventDestroy(end);
  for (int i = 0; i < NCHUNK; ++i) if (mode == 1) cudaStreamDestroy(s[i]);
  return total;
}
```

注意 `mode 0` 也走 `cudaMemcpyAsync`，但源是 pageable 时驱动会插入同步；这正是要观察的差异。`Timing` 结构体为每个 chunk 的 H2D/kernel/D2H 各存一对事件，打印时用 `cudaEventElapsedTime(T.t0, ev)`。

### cdp.cu：父子 kernel

```cuda
__global__ void child(float* out, int tag) { out[tag] += 1.0f; }

__global__ void parent(float* out, int nblocks) {
  int b = blockIdx.x;
  if (threadIdx.x == 0 && b < nblocks) child<<<1, 32>>>(out, b);
}

__global__ void plain(float* out, int tag) { out[tag] += 1.0f; }

// host 循环版
for (int i = 0; i < N; ++i) plain<<<1, 32>>>(d, i);
// CDP 版
parent<<<N, 32>>>(d, N);
```

编译命令：

```bash
nvcc -O3 -arch=sm_61 -lineinfo -rdc=true cdp.cu -o cdp -lcudadevrt
```

### profile.cu：带宽与吞吐

```cuda
__global__ void add_naive(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
__global__ void add_grid(const float* __restrict__ a, const float* __restrict__ b,
                         float* __restrict__ c, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    c[i] = a[i] + b[i];
}
__global__ void add_vec4(const float4* __restrict__ a, const float4* __restrict__ b,
                         float4* __restrict__ c, int n4) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * gridDim.x) {
    float4 x = a[i], y = b[i];
    c[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
  }
}
__global__ void gather_stride8(const float* __restrict__ a, float* __restrict__ c, int n8) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += blockDim.x * gridDim.x)
    c[i] = a[i * 8];
}
```

计时模板：

```cuda
template <typename F>
static float bench(F launch, int warm, int iters) {
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  for (int i = 0; i < warm; ++i) launch();
  CHECK(cudaDeviceSynchronize());
  std::vector<float> t;
  for (int i = 0; i < iters; ++i) {
    CHECK(cudaEventRecord(a)); launch(); CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));
    float ms; CHECK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms);
  }
  cudaEventDestroy(a); cudaEventDestroy(b);
  std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
```

`gather_stride8` 的实际 DRAM 流量按 `9 × N/8 × 4` 估算：读方向 8× over-fetch，写方向 1×。有用字节是 `2 × N/8 × 4`，所以 sector efficiency 是 `2/9 ≈ 22.2%`，与实测一致。

</details>

---

## 测试用例

| 输入/场景 | 预期输出 | 说明 |
|---|---|---|
| 4 chunk scale，初始值 `i+1` | 每个元素 `2(i+1)+1`，maxerr 0 | 基本正确性 |
| pageable + 单流 | 约 18 ms / 11 GB/s | 有 staging buffer 开销 |
| pinned + 单流 | 约 13 ms / 15 GB/s | 去掉 staging 开销 |
| pinned + 4 流 | 约 9.7 ms / 21 GB/s，1.39× | 重叠收益，不是 4× |
| CDP 256 child，第一遍 | 256/256 个 1.0 | 子 launch 全部落地 |
| CDP 第二遍 | 256/256 个 2.0 | 排除“只执行一次” |
| host 256 tiny launch | 约 1.3 μs/launch | 启动开销基线 |
| CDP 256 child | 约 0.5 μs/child | 2.63× |
| vector add N=2^24 | 84–86% peak，maxerr 0 | 带宽受限 |
| gather stride=8 | useful 21 GB/s，sector eff 22.2% | 访问模式反例 |
| FMA chain | 约 2.1 TFLOP/s（boost） | compute-bound 对照 |
| sanitizer | 0 errors | 内存安全 |

边界与失败：

- `N=0` 的 scale/gather 不应 launch 空 grid；host 侧直接返回。
- `N` 不是 4 的倍数时，`float4` 版本要退回标量尾部，不能越界。
- 4 条流每条的 chunk 必须独立，不能有跨流数据依赖；否则重叠会被依赖链打断。
- CDP 父网格超过 residency 时，子 launch 的尾延迟会变差；用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 估算安全父网格。

---

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用情境 |
|---|---|---|---|
| pageable 单流 | 代码最简单，内存可换出 | staging 拷贝、主机阻塞 | 一次性小传输、原型 |
| pinned 单流 | DMA 直接读，传输快 | 锁页内存有限，分配贵 | 固定 buffer 池、频繁传输 |
| pinned 多流 | 传输与计算可重叠 | 受 copy engine、SM、依赖限制 | 分块流水线、预处理+推理 |
| host 循环 launch | 语义简单，易调试 | 每次 launch 有驱动开销 | 少量大 kernel |
| CDP | 省主机往返，支持递归/不规则 | 设备运行时开销，residency 限制 | 递归分治、运行时决定网格 |
| `cudaEvent` 计时 | 不需要 ncu，能测异步区间 | 只有时间，没有硬件计数器 | 本机唯一可用的主计时手段 |
| `ncu` | 硬件计数器、stall 归因 | Pascal 本机不可用 | 支持 ncu 的 sm_70+ 机器 |

---

## 踩雷集锦

1. **“多流一定线性加速”**：四条流不是四倍带宽。本机 `asyncEngineCount=2`，同方向 H2D 仍排队；实测 1.39×。正确认识是“重叠阶段，不叠加物理资源”。
2. **“`cudaMemcpyAsync` 一定是异步的”**：源或目的是 pageable 时，驱动会同步或分阶段拷贝。必须配 pinned 才能稳定重叠；这也是 A/B/C 三组对照存在的原因。
3. **“event 记录完就能读时间”**：`cudaEventElapsedTime` 要求两个事件都完成。跨流时先 `cudaDeviceSynchronize()`，再记录 `end`、`cudaEventSynchronize(end)`，最后读。少了这一步会得到 `cudaErrorDeviceNotReady` 或垃圾值。
4. **“CDP 总是比 host launch 快”**：只在大量极小 kernel 时明显。子 kernel 变大、父网格超过 residency、递归层次太深时，CDP 的设备运行时和尾延迟会吃掉收益。先量，再决定。
5. **“有用带宽就是 DRAM 带宽”**：`gather_stride8` 的有用带宽 21 GB/s，实际 DRAM 约 94 GB/s。只看有用字节会漏掉 8× over-fetch；必须同时报告 sector efficiency。
6. **“`-Xptxas -v` 的寄存器数直接等于占用率”**：占用率还受 shared memory、block 大小、每 SM 线程上限约束。本机 48 KiB/block、96 KiB/SM、2048 threads/SM；寄存器只是其中一个维度。
7. **“sanitizer 0 errors 就等于性能没问题”**：sanitizer 只查内存/竞争，不查性能。它和 event/roofline 是互补证据，不能互相替代。
8. **“复用了 host 缓冲区却没重置”**：第一次跑完 `h[i]` 已变成 `2x+1`，第二次再跑会变成 `2(2x+1)+1`，正确性检查会 FAIL。每次计时前重置输入；这个坑在本练习的实现里真实踩过一次。

---

## 进阶：再往深一层

1. **CUDA Graphs**：把“H2D→kernel→D2H”的固定序列捕获成 graph，减少重复 launch 的 CPU 开销。它和多流不冲突：graph 内部仍可表达并行分支。适合推理服务的固定 shape 流水线。
2. **双缓冲与流水线**：把 chunk 数增加到 8/16，用两个 pinned buffer 交替 H2D 与计算，让 D2H 与下一个 H2D 重叠。记录“每 chunk 稳态时间”，而不是总时间；稳态更能暴露 copy engine 饱和点。
3. **流优先级**：`cudaStreamCreateWithPriority` 可以让延迟敏感的小 kernel 优先调度，但它不增加物理资源；在 5 SM 的机器上，优先级只改变排队顺序，不改变总吞吐。
4. **CDP 的递归分治**：用 CDP 写一个 device-side quicksort 或 N-body tree，观察子 grid 数量随深度增长时的尾延迟。把父网格控制在 residency 以内，再比较“每层同步”与“完全异步”的差异。
5. **没有 ncu 的替代工具链**：`cuobjdump -sass` 看指令；`nvdisasm` 看寄存器依赖；`clock64()` 在 kernel 内打点；`cudaOccupancyMaxActiveBlocksPerMultiprocessor` 算占用率上限；`compute-sanitizer --tool racecheck` 查 shared/原子竞争。它们不能替代硬件计数器，但能把假设缩小到可验证的范围。

---

## 动手练习

1. 把 chunk 数从 4 改成 1、2、8、16，保持总字节 64 MiB。记录 pinned 单流与多流的总时间、表观带宽和加速比，画出“流数→加速比”曲线，找出本机的饱和点。
2. 把 `scale_kernel` 换成一个 compute-bound 的 FMA 循环（每元素 128 次 FMA），再跑多流。观察当 kernel 时间远大于 copy 时间时，重叠收益是否还存在；解释 copy engine 与 SM 谁成了瓶颈。
3. 用 CDP 写一个深度为 4 的二叉树：每个父节点启动 2 个子节点，叶子写结果。统计子 grid 总数、总时间和最大同时驻留 grid 数；和 host 递归版本对比。
4. 给 `profile.cu` 加一个 `copy_stride1` 与 `copy_stride8` 的对照，分别报告有用带宽、实际 DRAM 流量、sector efficiency；再用 `float4` 版本看向量化能否缓解 stride 损失。
5. 把实验 3 的报告扩成一张 roofline 表：为每个 kernel 填 `FLOP`、`bytes`、`AI`、`bound`，并写出“下一步该改什么”。要求至少一条建议是否定性的（例如“这个 kernel 已经接近带宽上限，继续调指令没有意义”）。

---

### 加分挑战

- 用 CUDA Graphs 把实验 1 的 H2D→kernel→D2H 序列捕获成 graph，比较多流版与 graph 版的 CPU launch 开销；要求 graph 内部仍保留 4 个 chunk 的并行分支。
- 写一个 CDP 版二叉树归约（深度 5），统计子 grid 总数与最大同时驻留数；和 host 递归版比时间，并解释父网格 residency 对尾延迟的影响。
- 给 profiling 报告加一个 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 计算，把寄存器、shared、block 大小三个约束分别算一遍，指出哪个是当前 kernel 的第一限制。

## 本章重点整理

- pinned memory 去掉 pageable 的 staging 拷贝；多流把不同 chunk 的传输与计算排进同一时间线，但受 copy engine 与 SM 资源限制，本机 4 流约 1.39×。
- event 时间线是并发实验的主要证据；记录、同步、读取三步缺一不可。
- CDP 把 host launch 变成 device-side launch，在大量极小 kernel 时有 2.63× 的启动优势；父网格 residency 与子 kernel 大小决定它是否值得。
- 没有 `ncu` 时，用逻辑字节/FLOP、`cudaEvent`、`-Xptxas -v`、sanitizer 和微基准做归因；不能编造硬件计数器。
- vector add 的 85% peak 是带宽上限的证据；stride=8 的 22.2% sector efficiency 是访问模式的反例；FMA chain 的 114% 标称值是 boost clock 的提醒。
- 所有性能数字都要带数据规模、计时方式与单位换算；没有归因的数字不算结果。

## 自我检核

- [ ] 不看代码，能画出 pageable 单流、pinned 单流、pinned 四流的三条时间线，并解释每条线的空闲区间。
- [ ] 能用自己的话说明 pinned memory 省掉了哪一次拷贝，以及为什么不能无限分配。
- [ ] 能解释为什么 4 条流没有把 pinned 单流的 13.4 ms 降到 3.3 ms；本机 `asyncEngineCount` 在其中起什么作用。
- [ ] 能写出 event 计时的正确顺序，并说出漏掉 `cudaEventSynchronize` 会发生什么。
- [ ] 能解释 CDP 的父/子 grid 调度路径，以及父网格超过 residency 时为什么尾延迟会变差。
- [ ] 拿到一个 kernel，能算出它的逻辑字节、FLOP、arithmetic intensity，并判断它在 roofline 的哪一侧。
- [ ] 能解释 `gather_stride8` 的“有用带宽”和“实际 DRAM 带宽”为什么差 4.5 倍。
- [ ] 知道本机 `ncu` 不可用时，哪些结论不能下，以及需要什么环境才能验证。

## 延伸阅读

- **CUDA C Programming Guide, “Asynchronous Concurrent Execution” 与 “Dynamic Parallelism”**
  - 读哪里：streams、events、`cudaMemcpyAsync` 的同步语义；Dynamic Parallelism 一节关于 device-side launch、`-rdc=true`、嵌套深度的限制。
  - 学到什么：本练习实验 1/2 的 API 语义与边界；文档明确写了 pageable 拷贝的行为和 CDP 的编译要求。
  - 前提：能写基本的 CUDA kernel 与 host 端 `cudaMalloc`/`cudaMemcpy`。
- **[How to Overlap Data Transfers in CUDA C/C++](https://developer.nvidia.com/blog/how-overlap-data-transfers-cuda-cc/)** — Mark Harris, NVIDIA
  - 读哪里：整篇，重点是 pinned memory、多流与“copy engine 数量决定重叠上限”的示例。
  - 学到什么：为什么多流不是线性加速；如何用时间线判断重叠是否发生。
  - 前提：读完本练习的实验 1。
- **[Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://dl.acm.org/doi/10.1145/1498765.1498785)** — Williams, Waterman, Patterson, CACM 2009
  - 读哪里：第 2–3 节的 roofline 构造与 arithmetic intensity 定义。
  - 学到什么：本练习用 16.6 FLOP/byte 的 ridge point 判断 memory/compute bound 的理论依据。
  - 前提：知道 FLOP 与字节数的基本计算。
- **PMPP 4th ed., streams / dynamic parallelism / advanced practices 三章**
  - 读哪里：stream 与 event 的章节、dynamic parallelism 的章节、以及 advanced practices 中关于并发与性能工程的部分。
  - 学到什么：本练习三个实验在教材中的完整上下文；尤其是 CDP 的适用场景与限制。
  - 前提：读完 Ch 23–25 的正文。

> 并发与归因练完，下一步把这些零件拼成一个真正的深度学习 kernel 套件：卷积、LayerNorm、softmax 与 attention，每个阶段都要有正确性、性能和 roofline 证据。

→ [Final Project — mini 深度学习 kernel 套件](./final-project-dl-kernel-suite.md)
