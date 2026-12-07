# Ch 23 — CUDA Streams 与异构集群：重叠、pinned memory、多 GPU

> **目标**：把“kernel 时间”放回整条数据通路里看。理解 stream 的排序语义、copy engine 的并发上限、pinned（页锁定）与 pageable（可分页）内存的真实差别，能用多流把拷贝和计算叠起来；并能把单机实验推广到多 GPU 的分工与通信模型（MPI/NCCL）。学完你能对一个“拷贝 + 计算”的流水线算出理论上限，并判断再加一条流有没有用。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，2 GiB，112.1 GB/s），CUDA 12.4.131。实验在 `/tmp/pmpp-lab/ch23/`，用 `nvcc -O3 -arch=sm_61 -lineinfo` 编译，计时用 `cudaEvent`，输出为本机复跑。课程记录把这条链路记为 PCIe 3.0 x8；本机 `sysfs` 在负载下报告 8.0 GT/s ×16，本章把两种账都算清楚。多 GPU、MPI、NCCL 部分为 **guided**：本机只有一张 GPU，且未安装 MPI/NCCL。

本章代码在 `/tmp/pmpp-lab/ch23/`：`streams_copy.cu`（单流/多流、pinned/pageable）、`overlap.cu`（拷贝与计算重叠）、`stale_async.cu`（异步读边界）、`pcie_bw.cu`（单向链路带宽）、`probe.cu`（copy engine 数量）。

---

## 为什么需要这个？

一个 kernel 的 benchmark 只测了 GPU 忙碌的那段时间。真实程序还有三段常被忽略的时间：host 把数据搬上 GPU、GPU 把结果搬回 host、以及两者之间的等待。数据量一大，这三段会盖过 kernel 本身。

课程 `05_streams` 基线（4 个 16 MiB 的 chunk，每个做一次 H2D 和一次 D2H，共 128 MiB 流量）：

```
单流：12.892 ms   10.4 GB/s
4 流： 9.739 ms   13.8 GB/s   1.32x
```

如果 4 条流能线性扩展，应该是 3.2 ms 左右；实际只有 1.32×。原因不在 kernel，而在 PCIe 链路和 copy engine：它们才是这段代码的主角。本章要回答三个问题：

1. `cudaMemcpyAsync` 到底在什么时候真的异步？
2. 多流为什么没有把带宽乘以 4？
3. 一张 GPU 内的流水线，怎么推广到多张 GPU 的集群？

---

## 先建立直觉：一条流水线，而不是一根更粗的管子

把一次 H2D 拷贝想成把货从仓库（host）运到车间（GPU），D2H 是把成品运回。单流是“送一趟、等卸货、再送下一趟”：

```
单流：
PCIe  H2D#0 ──────►│ D2H#0 ──────►│ H2D#1 ──────►│ D2H#1 ...
GPU              idle              idle
```

多流允许“上一批还在卸货，下一批已经上路”，但前提是路面（PCIe）和装卸口（copy engine）都还有空：

```
多流（pinned）：
stream 0:  H2D#0 ──────► D2H#0 ──────►
stream 1:      H2D#1 ──────► D2H#1 ──────►
stream 2:          H2D#2 ──────► D2H#2 ──────►
                  ↑ 同一时刻只能有一个 H2D 在 DMA
```

stream 是一串**有序**操作：同一个 stream 里，后面的拷贝必须等前面的完成。不同 stream 之间没有顺序，硬件可以并发，也可以完全不并发——这取决于资源。把 stream 想成“排队窗口”，不是“额外的一条 PCIe lane”。

---

## 底层机制：一次 H2D 拷贝走了哪条路

### pageable 与 pinned 的分岔

普通 `malloc` 得到的是可分页（pageable）内存。操作系统可以把它换出、迁移，GPU 的 DMA 引擎不能直接在一个随时会变的物理地址上工作。驱动于是走一条中转路径：

```
pageable:
  host buffer ──CPU memcpy──► 驱动的 pinned bounce buffer ──DMA──► GPU
               (同步、占 CPU)         (固定物理页)

pinned:
  host buffer（物理页锁定） ───────────────DMA──────────────► GPU
```

这条中转路径解释了 pageable 版本的两个现象：`cudaMemcpyAsync` 在 host 端可能等到 bounce buffer 填完才返回；多条流也无法真正重叠，因为提交要经过 host 侧的 staging 路径，DMA 要等 staging 完成。`cudaHostAlloc` 分配的页锁定（pinned）内存把物理页固定住，DMA 可以直接读写，`cudaMemcpyAsync` 才能立即返回、由 GPU 异步完成。

pinned 不是免费午餐：它锁定物理页，减少操作系统可用的页框；分配和释放都比 `malloc` 贵。正确做法是启动时分配一次、循环复用，而不是每次拷贝都 `cudaHostAlloc`。

### copy engine 的数量

本机查询：

```
asyncEngineCount=2
concurrentKernels=1
SMs=5
```

`concurrentKernels=1` 是布尔值，表示支持并发 kernel，不是“只能跑一个 kernel”。`asyncEngineCount=2` 表示这张卡有两条 DMA 通路：一条专用于 H2D，一条专用于 D2H。它们可以同时工作（全双工），但**同一方向上的多个 H2D 不能并行**。所以 4 条流并不能让 4 个 H2D 同时跑；它们只能在 H2D 与 D2H 之间做双向重叠。

这直接给出了多流拷贝的上限：串行版本是 `H2D → D2H → H2D → …`，多流最好情况是 `H2D` 与 `D2H` 同时进行，理论上限约 2×，而不是 4×。实测 1.32×（基线）和 1.23×（本次复跑）都在这个上限之下，差额来自 chunk 太小、依赖关系和链路利用率。

### PCIe 3.0 x8 的账

PCIe 3.0 每 lane 8 GT/s，使用 128b/130b 编码，单 lane 单方向的有效带宽是：

```
8 GT/s × 128/130 = 7.877 GB/s
x8 单方向 = 7.877 × 8 = 63.0 Gb/s ≈ 7.88 GB/s
x8 双向合计 ≈ 15.75 GB/s
```

基线搬运 128 MiB（64 MiB 上行 + 64 MiB 下行）用了 9.739 ms：

```
128 MiB / 9.739 ms = 13.79 GB/s
13.79 / 15.75 = 87.6%
```

也就是说，4 流版本已经吃掉了 x8 链路约 88% 的双向带宽。剩下 12% 的空间，无论再加多少条流都拿不回来。**流的水龙头再多个，水管只有那么粗。**

本机是 x16，理论上限翻倍，但短 chunk 的流水线只跑到 14.37 GB/s（约 46%）。单独做 256 MiB 单向拷贝时：

```
H2D 256 MiB: 22.048 ms  12.17 GB/s
D2H 256 MiB: 24.841 ms  10.81 GB/s
```

单向 12.17 GB/s 是 x16 每方向理论值 15.75 GB/s 的约 77%，说明链路本身是 x16；14.37 GB/s 的双向数字受限于 16 MiB chunk 的启动/收尾开销和 copy engine 的调度，而不是链路宽度。把两件事分开看，才不会把“链路到顶”和“流水线没排满”混为一谈。

| 链路 | 单方向理论 | 双向理论 | 本章相关实测 |
|---|---:|---:|---|
| PCIe 3.0 x8 | 7.88 GB/s | 15.75 GB/s | 基线 13.79 GB/s（88%） |
| PCIe 3.0 x16 | 15.75 GB/s | 31.5 GB/s | 单向 12.17 GB/s；4×16 MiB 双向 14.37 GB/s |

---

## 实验 1：单流 vs 4 流，pinned vs pageable

`streams_copy.cu` 把 4 个 16 MiB 的 chunk 按 stream 轮转，每个 chunk 在同一个 stream 里先 H2D 再 D2H：

```cpp
for (int i = 0; i < NCHUNK; ++i) {
  cudaStream_t st = (nstreams == 1) ? 0 : s[i % nstreams];
  cudaMemcpyAsync(bufs[i].d, bufs[i].h_in,  CHUNK, cudaMemcpyHostToDevice, st);
  cudaMemcpyAsync(bufs[i].h_out, bufs[i].d, CHUNK, cudaMemcpyDeviceToHost, st);
}
```

同一个 stream 内的顺序保证了 D2H 不会抢在 H2D 前面；不同 stream 之间则由硬件决定谁先谁后。每个配置跑 1 次 warmup + 7 次，取中位数。

本机复跑：

```
host memory: pageable
  streams=1  median= 17.852 ms  combined=  7.52 GB/s
  streams=4  median= 18.353 ms  combined=  7.31 GB/s
host memory: pinned
  streams=1  median= 11.465 ms  combined= 11.71 GB/s
  streams=4  median=  9.339 ms  combined= 14.37 GB/s
```

`combined` 把 H2D 和 D2H 的字节数加在一起除以总时间，不等于链路单向带宽。绝对时间会随 GPU 时钟和并发变化；这里比较的是同一轮里的相对关系。

四组对比：

| 配置 | 时间 | combined | 相对单流 pageable | 说明 |
|---|---:|---:|---:|---|
| pageable, 1 流 | 17.852 ms | 7.52 GB/s | 1.00× | 每次拷贝经 bounce buffer |
| pageable, 4 流 | 18.353 ms | 7.31 GB/s | 0.97× | 异步是假的，反而多一点调度开销 |
| pinned, 1 流 | 11.465 ms | 11.71 GB/s | 1.56× | 直接 DMA |
| pinned, 4 流 | 9.339 ms | 14.37 GB/s | 1.91× | H2D/D2H 双向重叠 |

两个结论：

- **pageable 上多流没有收益**。`cudaMemcpyAsync` 仍然是“提交到 bounce buffer 后返回/阻塞”，4 条流没有可重叠的独立 DMA。
- **pinned 上多流有收益，但受 copy engine 限制**。1.23×（本次）和 1.32×（课程基线）都远小于 4×；`asyncEngineCount=2` 决定了同方向不能并行。

如果把 chunk 改大（例如 4×64 MiB），单次 DMA 的启动开销摊薄，pinned 多流会更接近双向链路上限；如果 chunk 改小（例如 4×1 MiB），启动开销会吃掉全部收益。这也是“为什么 benchmark 要报告数据规模”的具体例子。

---

## 实验 2：copy 与 compute 重叠

拷贝之外，更常见的是“一边搬下一块，一边算当前块”。`overlap.cu` 把 4 个 16 MiB chunk 串成两条路：

```cpp
cudaStream_t st = pipeline ? s[i % 2] : s[0];
cudaMemcpyAsync(b[i].d, b[i].hin, CHUNK, cudaMemcpyHostToDevice, st);
burn<<<40, 256, 0, st>>>(b[i].d, CHUNK / 4, 2000);   // 每元素 2000 次 FMA
cudaMemcpyAsync(b[i].hout, b[i].d, CHUNK, cudaMemcpyDeviceToHost, st);
```

`burn` 每个元素做 2000 次 `fmaf`，把计算拉长到足以观察重叠；它只读一次、写一次，内存流量很小。串行版全部放在 stream 0；流水线版把相邻 chunk 放到两条 stream，让 chunk i+1 的 H2D 与 chunk i 的 compute 重叠。

本机复跑（中位数，5 次）：

```
pure copy    median= 11.529 ms  (4 chunks, H2D+D2H)
pure compute median= 42.414 ms  (4 chunks, no copy)
serial       median= 54.179 ms  (copy+compute, 1 stream)
pipeline     median= 45.076 ms  (2 streams)  speedup=1.20x
ideal lower bound max(copy,compute)=42.414 ms; overhead=2.662 ms
```

这张表比“1.20×”本身更有信息量：

- 串行时间 54.179 ms ≈ 拷贝 11.529 + 计算 42.414 = 53.943 ms，说明两段几乎没有重叠。
- 流水线时间 45.076 ms，已经接近下界 42.414 ms（计算时间），重叠效率约 94%。
- 加速比只有 1.20×，因为计算占总时间的 78%。Amdahl 定律在这里的直接含义是：**能藏起来的只有拷贝那 22%**，计算本身不会因为多一条流而变快。

```
串行：  [H2D][compute──────][D2H][H2D][compute──────][D2H] ...
流水线：[H2D][compute──────][D2H]
            [H2D][compute──────][D2H]
                  ...
        拷贝被藏进计算里，总时间趋近 compute 总和
```

重叠也有代价：compute 和 copy 都会访问 device memory，copy engine 写显存会占用带宽，计算 kernel 的访存也会被拖慢。实测流水线比理论下界多 2.66 ms，就是这部分争用和流水线起停的成本。

### 用 event 表达依赖

两条 stream 不是“随便并发”。如果 kernel 必须等某次 H2D 完成，用 event 把依赖写清楚：

```cpp
cudaEvent_t ready;
cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
cudaEventRecord(ready, copy_stream);          // H2D 之后
cudaStreamWaitEvent(compute_stream, ready);   // compute 等这次拷贝
```

不要用 `cudaDeviceSynchronize()` 在循环里做依赖；它会把所有 stream 一起拦住，重叠直接消失。`cudaStreamSynchronize()` 只等一条 stream，粒度更细。

---

## 异步的边界：host 立刻读 pinned buffer

pinned 只保证“DMA 可以直接访问”，不保证“函数返回时数据已经到了”。下面这段代码在 `cudaMemcpyAsync` 之后立刻读 `h[0]`：

```cpp
cudaMemcpyAsync(h, d, N, cudaMemcpyDeviceToHost, s);
printf("immediately: h[0]=%.3f\n", h[0]);   // 读到的可能是旧值
cudaStreamSynchronize(s);
printf("after sync:  h[0]=%.3f\n", h[0]);
```

本机输出（设备端预填 `0x3f3f3f3f`，即 0.747）：

```
immediately after async D2H: h[0]=0.000
after cudaStreamSynchronize:  h[0]=0.747
```

第一次读到的是 host 缓冲区原来的 0，不是设备数据。这是一个真实的竞态：程序在单次运行里可能“碰巧”读对，压力越大越容易错。规则只有一条：**host 读 pinned 输出之前，必须 `cudaStreamSynchronize` 或 `cudaEventSynchronize`**。`compute-sanitizer` 的 memcheck 抓不到 host 侧的这类竞争，别指望工具替你发现。

`streams_copy` 与 `overlap` 的 device 端检查都是 0 errors：

```
$ compute-sanitizer --tool memcheck ./streams_copy
========= ERROR SUMMARY: 0 errors
$ compute-sanitizer --tool memcheck ./overlap
========= ERROR SUMMARY: 0 errors
```

（sanitizer 下时间会显著变慢，上面两章的计时数字都来自不带 sanitizer 的运行。）

---

## 多 GPU 与集群：分工与通信模型（guided）

本机只有一张 GTX 1050，`nvidia-smi topo -m` 只显示一个 `GPU0`，没有 NVLink、没有 MPI/NCCL。以下内容是模型推演，不是本机实测；数字只用于量级比较。

### 四种分工

| 分工方式 | 谁负责什么 | 主要通信 | 通信量级 | 典型瓶颈 |
|---|---|---|---|---|
| 数据并行 | 每张卡一份模型副本，切分 batch | all-reduce 梯度 | 每步 O(参数量) | 梯度 all-reduce |
| 张量并行 | 切分单层权重/矩阵乘 | all-gather / reduce-scatter | 每层 O(激活 × 隐藏维) | 层内高频通信 |
| 流水并行 | 每张卡放若干层 | 相邻 stage 点对点 | O(batch × 激活) | pipeline bubble |
| 区域分解 | 每张卡算一个空间子域 | halo 交换 | O(边界面积) | 表面积/体积比 |

区域分解最适合用“表面积/体积”判断：三维网格切成 P 块，计算量按体积增长，通信量按表面积增长，块越小通信占比越高。这也是 Ch 9–10 的 stencil/convolution 在多 GPU 上扩展时的第一道账。

### 通信原语与硬件

- **PCIe**：单方向带宽有限，GPU 之间走 PCIe 往往要经过 host bridge；P2P（peer-to-peer）是否可用取决于拓扑和 IOMMU。
- **NVLink/NVSwitch**：GPU 间直连，带宽和延迟都优于 PCIe；NVSwitch 让多卡之间近似全互联。
- **NCCL**：集合通信库，负责根据拓扑选 ring/tree 算法。大消息常用 ring（带宽最优），小消息常用 tree（延迟更低）。
- **MPI**：进程级编排。常见做法是一个 rank 绑一张 GPU：`cudaSetDevice(local_rank)`，然后用 CUDA-aware MPI 直接传 device pointer。

ring all-reduce 的字节账（N 张卡、消息 S 字节）：每张卡大约搬运 `2(N-1)/N × S`。N 大时趋近 `2S`，所以“梯度越大、卡越多，通信越贵”。延迟项则是 `α + S/B`：小消息被 α 主导，大消息被带宽 B 主导。

### MPI + NCCL 的骨架（guided，未运行）

```cpp
// 每个进程一张 GPU；真实程序还要处理 rank/device 映射和错误检查
int rank, local_rank;
MPI_Init(&argc, &argv);
MPI_Comm_rank(MPI_COMM_WORLD, &rank);
MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node_comm);
MPI_Comm_rank(node_comm, &local_rank);
cudaSetDevice(local_rank);

ncclComm_t comm;
ncclUniqueId id;
if (rank == 0) ncclGetUniqueId(&id);
MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
ncclCommInitRank(&comm, world_size, id, rank);

ncclAllReduce(d_grad, d_grad, count, ncclFloat, ncclSum, comm, stream);
```

这段代码在本机无法验证（没有 MPI/NCCL），只用来展示调用顺序：**先确定 rank→device 映射，再建 NCCL communicator，最后把 collective 放进一条专用 stream**。

### 把通信藏进计算

多 GPU 的流水线和单机多流是同一个思想：通信（copy）与计算（kernel）放在不同 stream，用 event 连接。反向传播里常见的做法是梯度分桶（bucketing）：某一层梯度就绪就立刻开始 all-reduce，不必等整个模型。通信和计算能否重叠，取决于 NCCL 是否使用独立的 copy engine、网络是否全双工，以及 bucket 是否足够大。

---

## 对比与取舍

| 方案 | 本机时间/带宽 | 适用 | 不适用 |
|---|---|---|---|
| 单流 pageable | 17.852 ms / 7.52 GB/s | 一次性小传输、原型 | 任何需要重叠的流水线 |
| 4 流 pageable | 18.353 ms / 7.31 GB/s | 无 | 以为“多流就一定快” |
| 单流 pinned | 11.465 ms / 11.71 GB/s | 简单、可预测 | 链路本身没吃饱时 |
| 4 流 pinned | 9.339 ms / 14.37 GB/s | 双向拷贝、chunk 足够大 | 同方向多流（copy engine 只有一条） |
| 2 流 copy+compute | 45.076 ms（1.20×） | 计算占主导、拷贝可藏 | 计算很短、拷贝占主导 |
| 多 GPU + NCCL | guided | 模型/数据放不下单卡 | 通信量大于计算量、拓扑差 |

选择顺序：

1. 先测单向大拷贝带宽，确认链路和 pinned 是否正常。
2. 再测串行总时间，拆出 copy 与 compute 各占多少。
3. 只有 copy 占比不可忽略时，才引入多流；流的数量从 2 开始，不要一上来 8 条。
4. 多 GPU 先算通信/计算比，再决定数据并行、张量并行还是区域分解。

---

## 踩雷集锦

### 1. “用了 `cudaMemcpyAsync` 就是异步”

**错误直觉**：函数名里有 Async，所以 pageable 内存也会立即返回并和 host 并行。

**正确认识**：pageable 拷贝通常要经过驱动的 pinned bounce buffer，host 端要参与 staging；4 流 pageable 实测 18.353 ms，比单流还慢。只有 pinned（或 `cudaHostRegister` 锁定的内存）才具备真正的异步 DMA 条件。

### 2. “流越多，带宽越高”

**错误直觉**：4 条流没到 4×，那就开 16 条。

**正确认识**：`asyncEngineCount=2` 表示同方向只有一条 DMA 通路；PCIe x8 的双向理论上限是 15.75 GB/s，基线已经用到 13.79 GB/s。加流不会增加链路或 copy engine，只会增加调度开销。

### 3. “pinned 拷贝完成了，host 可以立刻读”

**错误直觉**：`cudaMemcpyAsync` 返回就代表数据到了 host。

**正确认识**：异步拷贝只保证“已提交”。host 读之前要 `cudaStreamSynchronize` 或等 event；否则读到旧值，且错误不稳定复现。

### 4. “pinned memory 越多越好”

**错误直觉**：既然 pinned 快，就把所有 host 缓冲都 pinned。

**正确认识**：pinned 锁定物理页，挤压操作系统可用的页框；大量分配会拖慢系统，分配本身也贵。按“流水线在飞的 chunk 数”分配，循环复用。

### 5. “多 GPU 用 `cudaMemcpyPeer` 就够了”

**错误直觉**：卡间拷贝就是一次 `cudaMemcpyPeer`，和单卡 D2D 一样。

**正确认识**：P2P 是否可用取决于 PCIe 拓扑、ACS/IOMMU；不可用时 peer copy 会绕 host，带宽和延迟都变差。集合通信还要考虑算法（ring/tree）、消息大小和重叠，NCCL 做的正是这些事。

### 6. “stream 优先级能保证关键 kernel 先跑”

**错误直觉**：给关键 stream 设高优先级，就能抢占正在跑的 kernel。

**正确认识**：优先级只影响调度器从就绪队列里挑谁，不能抢占已在 SM 上执行的 block。真正的隔离要靠资源切分（MPS/MIG）或控制并发。

---

## 进阶：再往深一层

**CUDA Graphs**。当流水线由很多小 kernel/拷贝组成时，host 端逐个提交的 launch 开销会变成主项。把整张 stream DAG 捕获成 graph，再一次性 replay，可以显著降低 CPU 提交成本；graph 也允许驱动做跨 stream 的依赖优化。代价是图一旦实例化，动态形状和动态控制流就不那么灵活。

**copy engine 与 SM 的并发**。多流能否重叠，不只取决于 stream 数量，还取决于 copy engine 和 SM 是否都被占满。一个把 5 个 SM 全部占满的长 kernel，仍然可以和 H2D 重叠（copy engine 独立），但会和 D2H 争用显存带宽。

**GPUDirect RDMA / NVLink**。前者让网卡直接读写 GPU 显存，绕过 host；后者让 GPU 间直接通信。它们改变的是“数据经过谁”，不改变本章的流水线原则：先算通信量，再谈重叠。

**MPS/MIG**。MPS 让多个进程共享一张 GPU 的 SM 和 copy engine；MIG 把 GPU 切成独立实例。多租户场景下，stream 优先级不够用，资源切分才是边界。

---

## 动手练习

1. **把 chunk 从 16 MiB 改成 64 MiB 和 1 MiB**，重跑 `streams_copy`。记录 pinned 4 流的时间，画出“chunk 大小 → 有效带宽”的曲线，并解释拐点来自哪里。
2. **把流数量从 2 加到 8**，保持总字节数不变。验证 `asyncEngineCount=2` 的推论：同方向多流不会线性扩展。
3. **用 event 改写 `overlap.cu` 的依赖**：让 compute 只等自己的 H2D，D2H 只等自己的 compute；确认结果与同 stream 版本一致，并用 `compute-sanitizer --tool memcheck` 检查。
4. **设计一个多 GPU 区域分解**（不需要真跑）：把 1024×1024 的 stencil 切成 4 块，算每块的 halo 字节数和计算量，估计通信/计算比；再说明在 PCIe 3.0 x8 与 NVLink 两种链路上，哪种切法更合理。

<details>
<summary>练习 2 的参考方向（先自己算，再展开）</summary>

总字节固定时，增加流只改变“同时有多少个 chunk 在飞”，不改变链路和 copy engine 的上限。若 4 流已经让 H2D/D2H 双向重叠，8 流不会更快；若 chunk 很小，8 流反而因为每个 DMA 的启动开销和 queue 管理而变慢。判断标准是：单次 DMA 的传输时间是否远大于启动开销。

</details>

---

## 本章重点整理

- stream 是**有序队列**，不是额外带宽；不同 stream 能否并发取决于 copy engine、SM 和链路。
- pageable 拷贝经过 pinned bounce buffer，`cudaMemcpyAsync` 在 host 侧仍可能同步；pinned 才能直接 DMA。
- 本机 `asyncEngineCount=2`：一条 H2D、一条 D2H，同方向多流不能并行。
- PCIe 3.0 x8 单方向 7.88 GB/s、双向 15.75 GB/s；基线 13.79 GB/s 已用掉 88%，所以 4 流只有 1.32×。
- 本机复跑：pinned 1 流 11.465 ms → 4 流 9.339 ms（1.23×）；pageable 4 流没有收益。
- copy+compute 流水线：纯拷贝 11.529 ms、纯计算 42.414 ms、串行 54.179 ms、2 流 45.076 ms（1.20×），已接近计算下界。
- host 读 pinned 输出前必须同步；异步拷贝返回不等于数据到达。
- 多 GPU 的核心是通信/计算比：数据并行看梯度 all-reduce，张量并行看层内 collective，流水并行看 bubble，区域分解看表面积/体积。

## 自我检核

- [ ] 不看笔记，能画出 pageable 与 pinned 两条 H2D 路径，并说出 bounce buffer 的作用。
- [ ] 能解释为什么 4 条流在 `asyncEngineCount=2` 的卡上不能把拷贝带宽乘以 4。
- [ ] 能手算 PCIe 3.0 x8 的单向/双向理论上限，并用 128 MiB / 9.739 ms 验证 88% 的利用率。
- [ ] 能解释 `cudaMemcpyAsync` 在 pageable 上为什么可能阻塞，以及 pinned 为什么能异步。
- [ ] 拿到“拷贝 10 ms、计算 30 ms”的串行程序，能估算 2 流流水线的下界和大致加速比。
- [ ] 能说出 host 读取异步 D2H 结果前必须做什么，以及不做会发生什么。
- [ ] 能针对数据并行、张量并行、流水并行、区域分解各说出一个主要通信原语和瓶颈。
- [ ] 能解释为什么“多流”不能替代多 GPU，也不能替代算法层面的通信削减。

## 延伸阅读

- **PMPP 4th ed., Chapter 20 “Programming a Heterogeneous Computing Cluster”**
  - 读什么：20.1–20.5，stream、events、pinned memory、多 GPU 与 MPI 的教材叙述。
  - 学到什么：本章机制的系统化版本；原书对集群编程模型的边界讲得更完整。
  - 前提：读完 Ch 5–7，理解 kernel 与内存层次。
- **CUDA C++ Programming Guide 12.4，“Asynchronous Concurrent Execution” 与 “Multi-Device System”**
  - 读什么：streams、events、`cudaMemcpyAsync`、pinned memory、P2P、UVA 的官方语义。
  - 学到什么：API 的精确边界；本章实验的规范来源。
  - 前提：能写基本 CUDA 程序。
- **NCCL User Guide（NVIDIA 官方文档）**
  - 读什么：collective 操作、ring/tree 算法、拓扑检测、环境变量与调优。
  - 学到什么：多 GPU 集合通信的实际实现；本章只给了模型，文档给出可操作的旋钮。
  - 前提：有多 GPU 环境；单卡读者可只读算法部分。
- **MPI 4.0 Standard（MPI Forum）**
  - 读什么：point-to-point、collective、communicator 的语义。
  - 学到什么：多进程编排的底层契约；CUDA-aware MPI 是它在 GPU 上的扩展。
  - 前提：有并行编程基础；不需要先有 GPU。
- **NVIDIA Technical Blog，“CUDA Graphs”**
  - 读什么：graph capture、instantiate、replay，以及它解决的是哪类 launch 开销。
  - 学到什么：当流水线由很多小操作组成时，如何把 host 提交成本降下来。
  - 前提：读完本章的多流与 event 部分。

> 下一章把“谁来 launch”这件事推到设备端：父 kernel 在 GPU 上直接启动子 kernel。它能表达 host 看不到的动态形状，但每一次 launch 都有真实的开销。

→ [Ch 24 动态并行：device 端 launch 的收益与代价](./24-dynamic-parallelism.md)
