# Ch 0 — 环境搭建与测量规范：先把尺子校准

> **目标**：把本机 CUDA 环境、设备规格、计时方法、资源检查与正确性工具全部跑通；建立一套“任何性能数字都能复现、能归因”的测量规范。学完你能独立回答：这个 kernel 在什么机器上、以多少字节/多少 FLOP、跑了多少毫秒、离硬件上限多远。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61），CUDA 12.4.131，驱动 580。本章所有输出均为本机实测。

---

## 为什么需要这个？

PMPP 的每一章都在讲“这样改会更快”。但“更快”是相对于某台机器、某个数据规模、某种计时方式而言的。同一段代码在 T4 上快 3 倍，在你的笔记本上可能只快 1.2 倍；用 CPU 计时可能把 launch 开销算进去，用错误的字节数可能把 90 GB/s 算成 180 GB/s。

在写第一个 kernel 之前，先把四件事钉死：

1. **机器是谁**：SM 数、每 SM 线程上限、shared memory、L2、带宽、FP32 峰值。这些数字决定了 roofline 的横轴和纵轴。
2. **时间怎么量**：`cudaEvent` 记录的是 GPU 时间线，不是 CPU 墙钟；异步错误不会在 launch 时暴露。
3. **资源用了多少**：寄存器、shared memory、spill，决定了 occupancy 的上限。
4. **结果对不对**：`compute-sanitizer` 能抓越界、race、未初始化读取；`cudaGetLastError` 抓不到异步的访存错误。

这一章不写复杂 kernel，只把“尺子”造好。后面每一章的性能结论，都建立在这套尺子上。

---

## 先建立直觉：一次测量就是一个受控实验

```
        你改的变量                你观测的量                 你要排除的噪声
   ┌──────────────┐      ┌──────────────────┐      ┌────────────────────┐
   │ block size   │      │ 时间 (ms)        │      │ 时钟 boost/降频    │
   │ tile size    │ ───► │ 带宽 (GB/s)      │ ◄─── │ 首次 launch/JIT    │
   │ 访存模式     │      │ 吞吐 (GFLOP/s)   │      │ 其他进程占 GPU     │
   └──────────────┘      └──────────────────┘      └────────────────────┘
                                  │
                                  ▼
                    和 roofline 上限比较，算利用率
```

如果噪声没排除，你看到的“差异”可能只是 GPU 从 1455 MHz 掉到 1200 MHz。测量规范的作用，就是让差异可归因。

---

## 环境清单

本机实测（`nvidia-smi`、`nvcc --version`、设备查询）：

| 项目 | 值 | 对课程的意义 |
|---|---|---|
| GPU | NVIDIA GeForce GTX 1050（GP107） | Pascal 架构，无 Tensor Core |
| Compute Capability | 6.1（sm_61） | 只能用 CUDA 12.x 工具链；CUDA 13 移除了 Pascal 离线编译 |
| SM 数 | 5 | 并行度很小，occupancy 实验的差异会被放大 |
| FP32 lane / SM | 128（总 640） | FP32 峰值 1.86 TFLOP/s |
| SM 时钟 | 1455 MHz（boost） | 性能随温度/功耗波动 |
| 显存 | 1.95 GiB，128-bit GDDR5 | 大 tensor 会 OOM，实验要把规模压到几百 MiB |
| 理论带宽 | 112.1 GB/s | 带宽受限 kernel 的天花板 |
| L2 | 1 MiB | 小到无法掩盖差的访存模式 |
| Shared memory | 48 KiB/block，96 KiB/SM | tiling 的可用预算 |
| 每 SM 线程上限 | 2048（64 warp） | occupancy 计算的分母 |
| 每 block 线程上限 | 1024 | launch 配置的硬限制 |
| 寄存器 | 65536 / SM | 寄存器压力会限制常驻 block 数 |
| 工具 | `compute-sanitizer` ✅、`cuda-gdb` ✅、`ncu` ❌、`nsys` ⚠️ | ncu 不支持 Pascal；用 event + 手算替代 |

> **为什么不用 CUDA 13**：CUDA 13.0 起移除了 Maxwell / Pascal / Volta 的离线编译支持。驱动显示的 “CUDA 13.0” 是驱动支持的最高 runtime 版本，不代表 nvcc 能编 sm_61。装 12.4 工具链即可。

---

## 步骤 1：验证工具链

```bash
nvcc --version
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
```

本机输出（节选）：

```
Cuda compilation tools, release 12.4, V12.4.131
name, driver_version, memory.total [MiB], clocks.max.sm [MHz]
NVIDIA GeForce GTX 1050, 580.196.07, 2048 MiB, 1455 MHz
```

再确认 `compute-sanitizer` 与 `cuda-gdb`：

```bash
compute-sanitizer --version | head -2
cuda-gdb --version | head -1
```

如果 `nvcc` 能编但程序跑不起来，先看驱动与 runtime 是否匹配；本机 580 驱动向下兼容 12.4 runtime，二者可以共存。

---

## 步骤 2：查询设备规格

不要背规格，让程序告诉你。下面这个文件后面会反复用到：

```cuda
// /tmp/pmpp-lab/ch0/device_info.cu
#include <cstdio>
#include <cuda_runtime.h>

int main() {
  int n = 0;
  cudaGetDeviceCount(&n);
  printf("visible devices: %d\n", n);
  for (int i = 0; i < n; ++i) {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, i);
    printf("\n--- device %d: %s ---\n", i, p.name);
    printf("compute capability      : %d.%d (sm_%d%d)\n", p.major, p.minor, p.major, p.minor);
    printf("SMs / CUDA cores        : %d / %d\n", p.multiProcessorCount,
           p.multiProcessorCount * 128);            // Pascal: 128 FP32 lane/SM
    printf("clock (SM / mem)        : %.0f MHz / %.0f MHz\n",
           p.clockRate / 1000.0, p.memoryClockRate / 1000.0);
    printf("memory                  : %.2f GiB, bus %d bit\n",
           p.totalGlobalMem / 1073741824.0, p.memoryBusWidth);
    printf("theoretical bandwidth   : %.1f GB/s\n",
           2.0 * p.memoryClockRate * 1000.0 * (p.memoryBusWidth / 8) / 1e9);
    printf("theoretical FP32 FMA    : %.2f TFLOP/s\n",
           2.0 * p.multiProcessorCount * 128 * p.clockRate * 1000.0 / 1e12);
    printf("L2 cache                : %.2f MiB\n", p.l2CacheSize / 1048576.0);
    printf("shared mem / SM / block : %zu KiB / %zu KiB\n",
           p.sharedMemPerMultiprocessor / 1024, p.sharedMemPerBlock / 1024);
    printf("regs / SM               : %d (32-bit)\n", p.regsPerMultiprocessor);
    printf("max threads / block     : %d\n", p.maxThreadsPerBlock);
    printf("max threads / SM        : %d\n", p.maxThreadsPerMultiProcessor);
    printf("warp size               : %d\n", p.warpSize);
  }
}
```

编译运行：

```bash
nvcc -O3 -arch=sm_61 device_info.cu -o device_info && ./device_info
```

本机输出：

```
visible devices: 1

--- device 0: NVIDIA GeForce GTX 1050 ---
compute capability      : 6.1 (sm_61)
SMs / CUDA cores        : 5 / 640
clock (SM / mem)        : 1455 MHz / 3504 MHz
memory                  : 1.95 GiB, bus 128 bit
theoretical bandwidth   : 112.1 GB/s
theoretical FP32 FMA    : 1.86 TFLOP/s
L2 cache                : 1.00 MiB
shared mem / SM / block : 96 KiB / 48 KiB
regs / SM               : 65536 (32-bit)
max threads / block     : 1024
max threads / SM        : 2048
warp size               : 32
```

**怎么读这些数**：

- **带宽 112.1 GB/s**：`2 × 3504 MHz × (128/8)`。GDDR5 是双沿传输，所以乘 2。这是理论值，实际 copy 能到 ~90 GB/s（约 80%），已经很健康。
- **FP32 1.86 TFLOP/s**：`2 × 5 SM × 128 lane × 1.455 GHz`。FMA 算 2 FLOP。这是 FMA 峰值，不是所有指令都能跑满。
- **Ridge point**：`1.86e12 / 112.1e9 ≈ 16.6 FLOP/byte`。算术强度低于 16.6 的 kernel 是带宽受限，高于它才可能计算受限。Ch 7 会用这条线判断每个 kernel 的位置。
- **L2 只有 1 MiB**：矩阵分块一旦超过这个量级，复用就必须靠 shared memory 或寄存器，不能指望 L2。

---

## 步骤 3：计时器与单位换算

GPU kernel 是异步 launch 的。`std::chrono` 包住 launch 只会量到 CPU 提交命令的时间，量不到 kernel 执行。正确做法是 `cudaEvent`：

```cuda
// common.cuh（节选）
struct GpuTimer {
  cudaEvent_t start_, stop_;
  GpuTimer()  { cudaEventCreate(&start_); cudaEventCreate(&stop_); }
  ~GpuTimer() { cudaEventDestroy(start_); cudaEventDestroy(stop_); }
  void start() { cudaEventRecord(start_); }
  void stop()  { cudaEventRecord(stop_); cudaEventSynchronize(stop_); }
  float ms() const { float v = 0; cudaEventElapsedTime(&v, start_, stop_); return v; }
};
```

单位换算统一用十进制（厂商口径）：

```cuda
inline double to_gbps(double bytes, double ms)  { return bytes / (ms * 1e6); }   // 1e9 B/s
inline double to_tflops(double flops, double ms){ return flops / (ms * 1e9); }
```

**为什么用 1e9 而不是 1024³**：GPU 厂商的 GB/s 与 TFLOP/s 都按十进制。用 GiB 算带宽会得到偏大的数字，和规格表对不上。

**一个容易错的账**：`y[i] = a*x[i] + y[i]` 的流量是 `读 x + 读 y + 写 y = 3 × N × 4` 字节。只算 2 个数组会低估带宽需求 33%。

---

## 步骤 4：看编译器的资源账单

`-Xptxas -v` 会打印每个 kernel 的寄存器、shared memory、spill：

```bash
nvcc -O3 -arch=sm_61 -Xptxas -v regs.cu -o regs
```

本机输出：

```
ptxas info    : Compiling entry function '_Z5saxpyfPKfPfi' for 'sm_61'
ptxas info    : Function properties for _Z5saxpyfPKfPfi
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 7 registers, 348 bytes cmem[0]
```

**怎么读**：

- **7 registers/thread**：256 线程/block → 1792 寄存器/block。远低于 65536，寄存器不是瓶颈。
- **0 spill**：没有寄存器溢出到 local memory。spill 会让本来在寄存器里的值多一次访存，是性能杀手。
- **348 bytes cmem[0]**：kernel 参数与常量 bank，不是 shared memory。
- **occupancy 上限**：256 线程/block 时，每 SM 最多 `2048/256 = 8` 个 block；寄存器允许 `65536/(7×256) ≈ 36` 个 block；block 数上限通常是 32。所以 8 个 block、64 warp、100% occupancy（只要 shared memory 不拦）。

SASS 里能看到实际指令（`cuobjdump -sass regs`）：

```
/*0098*/  LDG.E R4, [R4] ;                 // 读 x[i]
/*00b0*/  LDG.E R6, [R2] ;                 // 读 y[i]
/*00b8*/  FFMA R0, R4, c[0x0][0x140], R6 ; // a*x + y
/*00c8*/  STG.E [R2], R0 ;                 // 写 y[i]
```

四条指令就是整个 kernel 的核心。Ch 27 会系统讲怎么读 SASS；现在要记住的是：编译器没有帮你做任何“魔法”，带宽受限的 kernel 就是几条 LDG/STG。

---

## 步骤 5：正确性工具——异步错误不会自己冒出来

故意写一个越界 kernel：

```cuda
__global__ void oob(float* a) { a[threadIdx.x + 1] = 1.0f; }

int main() {
  float* d; cudaMalloc(&d, 32 * sizeof(float));
  oob<<<1, 32>>>(d);
  cudaDeviceSynchronize();
  printf("kernel done: %s\n", cudaGetErrorString(cudaGetLastError()));
  cudaFree(d);
}
```

直接跑：

```
kernel done: no error
```

它说 “no error”，但 thread 31 写到了分配区外 4 字节。为什么？因为越界写不一定触发 MMU 异常——它可能落在同一个页里的其他分配上，或者写进了未被使用的 padding。`cudaGetLastError` 只报告 launch 配置错误和同步点能捕获的错误。

用 `compute-sanitizer`：

```bash
compute-sanitizer --tool memcheck ./oob
```

本机输出（节选）：

```
========= Invalid __global__ write of size 4 bytes
=========     at oob(float *)+0x50 in /tmp/pmpp-lab/ch0/oob.cu:2
=========     by thread (31,0,0) in block (0,0,0)
=========     Address 0x7088c9600080 is out of bounds
=========     and is 1 bytes after the nearest allocation at 0x7088c9600000 of size 128 bytes
========= Program hit cudaErrorLaunchFailure (error 719) due to "unspecified launch failure"
```

**结论**：每个新 kernel 在测性能之前，先跑一遍 `compute-sanitizer --tool memcheck`；有 shared memory 或原子操作时再加 `--tool racecheck`。正确性没锁死，性能数字没有意义。

---

## 步骤 6：测量协议

后面的章节统一用这套协议，保证数字可比：

1. **warmup 不少于 5 次**：第一次 launch 可能触发模块加载、JIT、cache 冷启动。
2. **重复不少于 30 次**，报告 **中位数**（或最小值）；均值会被偶发的降频拖偏。
3. **每次测量前后同步**：`cudaEventSynchronize`，不要让 CPU 跑到 GPU 前面。
4. **固定数据规模**，并在文中写明：N、字节数、FLOP 数。
5. **报告三个数**：时间（ms）、达成的带宽/吞吐、占理论峰值的百分比。只报时间无法跨 kernel 比较。
6. **记录环境**：GPU 型号、时钟、CUDA 版本。频率会随温度变化，绝对值有 ±5% 波动。
7. **同一张表里只比较一个变量**：block size、tile size、访存模式，一次只改一个。

一个可复用的 benchmark 骨架：

```cuda
template <class F>
float bench(F launch, int warmup = 5, int repeat = 50) {
  for (int i = 0; i < warmup; ++i) launch();
  cudaDeviceSynchronize();

  cudaEvent_t a, b;
  cudaEventCreate(&a); cudaEventCreate(&b);
  std::vector<float> t;
  for (int i = 0; i < repeat; ++i) {
    cudaEventRecord(a);
    launch();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    t.push_back(ms);
  }
  cudaEventDestroy(a); cudaEventDestroy(b);
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];   // 中位数
}
```

**为什么不用 `nsys` 的统计**：本机 `nsys` 2023.4 缺少 importer，`--stats=true` 生成不了汇总；它能采时间线，但本课的性能表统一用 event + 手算，避免工具差异。

---

## 底层机制：event 为什么能量准

`cudaEventRecord` 在 GPU 的命令流里插入一个时间戳标记，`cudaEventElapsedTime` 读的是 GPU 时钟域的两个时间戳之差。它不受 CPU 调度、系统调用、Python GC 影响，也不包含 launch 之前的 host 代码。

它仍然有误差：

- **分辨率**：约 0.5 µs；kernel 短于 2 µs 时相对误差很大。
- **排队**：event 记录的是命令流中的位置；如果前面有拷贝或别的 kernel，时间会把它们算进去（除非你用 stream 隔离）。
- **异步错误**：event 同步点会返回错误，但仍不如 sanitizer 定位得准。

所以短 kernel 要 batch 多次再除，或者把 N 调大。PMPP 的实验规模通常足够大（几十 MiB），这不是问题；但如果你测一个 launch 只有 3 µs 的小 kernel，先把循环放进 kernel 里再测。

---

## 对比与取舍：四种测量手段

| 手段 | 能看到什么 | 看不到什么 | 本机可用性 |
|---|---|---|---|
| `cudaEvent` + 手算 | 端到端时间、带宽、吞吐、相对加速比 | 指令级 stall、cache 命中率、sector 计数 | ✅ 推荐为主 |
| `-Xptxas -v` | 寄存器、spill、shared、cmem | 运行时行为、实际 occupancy | ✅ |
| `compute-sanitizer` | 越界、race、未初始化读 | 性能 | ✅ |
| `ncu` | 完整硬件计数器、roofline、stall 原因 | 需要权限与架构支持 | ❌ 本机 Pascal 不支持 |
| `nsys` | 时间线、拷贝/计算重叠、API 调用 | 指令级细节 | ⚠️ 可采但统计受限 |

**没有 ncu 怎么办**：用 A/B 实验 + 手算上界 + SASS 验证。比如判断一个 kernel 是否带宽受限：算它的算术强度，和 ridge point 比；再跑一个只读不写的变体，看时间是否接近 `bytes/带宽`。Ch 7 会反复用这套方法。

---

## 踩雷集锦

1. **用 CPU 墙钟包 kernel launch**：`auto t0 = now(); kernel<<<...>>>(); auto t1 = now();` 量到的是提交命令的时间，不是执行时间。必须 `cudaDeviceSynchronize()` 或 event。
2. **忘记算写流量**：`y[i] = x[i]` 是读 4 字节 + 写 4 字节，不是 4 字节。带宽算错一倍，结论全错。
3. **第一次 launch 就计时**：模块加载和 JIT 会污染第一个样本。warmup 至少 5 次。
4. **用 `cudaGetLastError` 判断正确性**：异步越界可能返回 “no error”。先跑 `compute-sanitizer`。
5. **把理论峰值当可达峰值**：112.1 GB/s 是理论值；本机 copy 实测约 89–97 GB/s。用“占理论峰值百分比”报告，不要宣称“达到了 112”。
6. **忽略降频**：连续跑大 kernel 后 SM 时钟会掉。比较 A/B 时交替运行，或报告多次实验的范围。

---

## 进阶：把“上界”算出来再优化

写 kernel 之前，先做一张纸面预算：

```
问题：C = A @ B，N=1024，FP32
FLOP：2 × N³ = 2.15 GFLOP
最小流量（理想复用）：读 A + 读 B + 写 C = 3 × 4 MiB = 12 MiB
算术强度：2.15e9 / 12.6e6 ≈ 171 FLOP/byte  → 远高于 ridge point 16.6
理论上界：min(2.15e9 / 1.86e12, 12.6e6 / 112.1e9) = min(1.16 ms, 0.112 ms)
```

理想情况下这个 GEMM 是计算受限，上界约 1.16 ms。本机 naive 是 19.0 ms（113.2 GFLOP/s），TILE=32 tiled 是 3.55 ms（605.4 GFLOP/s），TILE=64 是 2.22 ms（970.0 GFLOP/s），离上界还有距离。这个“先算上界、再看差距、再归因”的循环，就是 Ch 28 的性能工程方法论。

---

## 动手练习

1. 跑通 `device_info.cu`，把你的 GPU 的 5 个关键数字填进表格：SM 数、带宽、FP32 峰值、shared/block、L2。
2. 用 `GpuTimer` 测 `01_vector_add` 的 naive 与 grid-stride 版本，算两者的 GB/s，和 112.1 比。
3. 给 `oob.cu` 加一个 `if (threadIdx.x < 31)` 的修复，再跑 `compute-sanitizer`，确认 0 error。
4. 用 `-Xptxas -v` 编译一个 256 线程、使用 32 KiB shared memory 的 kernel，手算它的 occupancy 上限（提示：先看 shared/SM，再看线程/SM，再看寄存器）。
5. 把 `bench` 骨架改成报告 min / median / p90，观察波动。

---

## 本章重点整理

- 测量的第一步是钉死机器：SM、带宽、FP32 峰值、shared、L2，缺一个都无法解释性能。
- `cudaEvent` 量 GPU 时间线；CPU 墙钟量不到异步 kernel。
- 带宽账要算全：读 + 写，单位用十进制 GB/s。
- `-Xptxas -v` 给寄存器/spill/shared；occupancy 由三者共同限制。
- `cudaGetLastError` 抓不到异步越界；`compute-sanitizer` 才是正确性闸门。
- 没有 ncu 也能做性能分析：手算上界 + A/B 实验 + SASS 验证。

## 自我检核

- [ ] 不看笔记，能说出本机 5 个决定性能的硬件数字，以及它们各自限制什么。
- [ ] 能解释为什么 `y[i] = a*x[i] + y[i]` 的带宽账是 3 个数组而不是 2 个。
- [ ] 能解释 `cudaEvent` 与 CPU 墙钟的区别，以及 event 的误差来源。
- [ ] 拿到一个新 kernel，能说出先看哪三个编译产物指标，再跑哪两个工具。
- [ ] 能在一个陌生 GPU 上，用 10 分钟重建这套测量环境。

## 延伸阅读

- **CUDA C++ Programming Guide, “CUDA C++ Programming Guide — Programming Model” 与 “Performance Guidelines”**
  - 读什么：第 2 章（编程模型）与第 5 章（性能指南）的 “Memory Optimizations”“Execution Configuration” 两节。
  - 学到什么：本章的测量规范与 occupancy 计算的官方定义；后面 Ch 5–7 反复引用。
  - 前提：能读 C++ 与基本 CUDA 语法。
- **CUDA C++ Best Practices Guide, “Performance Metrics” 与 “Memory Optimizations”**
  - 读什么：性能指标一节（带宽、吞吐、occupancy 的定义）与内存优化一节。
  - 学到什么：怎么把“时间”翻译成“离峰值多远”，以及常见的测量陷阱。
  - 前提：读完本章。
- **NVIDIA, “CUDA Toolkit 12.4 Release Notes — Removed and Deprecated Features”**
  - 读什么：关于 Maxwell/Pascal/Volta 离线编译支持的说明。
  - 学到什么：为什么本机必须用 12.4 而不是 13.x；版本选择的边界。
  - 前提：无。

> 下一章先把 PMPP 这本书的地图摊开：23 章怎么组织、三条主线是什么、12 个模式如何贯穿全课。测量尺子已经校准，接下来决定量什么。

→ [Ch 1 PMPP 怎么读：23 章地图、三条主线与 12 个模式](./01-how-to-read-pmpp.md)
