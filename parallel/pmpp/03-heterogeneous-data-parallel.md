# Ch 3 — 异构数据并行：第一个 kernel 与 grid-stride

> **目标**：把 PMPP 第 2 章的编程模型落到可运行代码：host 与 device 各自管理什么、kernel 怎么声明和启动、`<<<grid, block>>>` 的两个参数各自控制什么、thread/block/grid 三级索引怎么算、SPMD 与 grid-stride 为什么能处理任意 N。学完你能独立写出带边界检查、带错误处理、能被 `compute-sanitizer` 验证的 vector add，并能解释它离带宽上限还有多远。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，640 FP32 lane，112.1 GB/s，1.86 TFLOP/s FP32），CUDA 12.4.131。本章所有 CUDA 输出均为 `/tmp/pmpp-lab/ch03/` 下 `nvcc -O3 -arch=sm_61 -lineinfo` 实测；GPU 时钟会波动，绝对值看量级，趋势看对比。

---

## 为什么需要这个？

PMPP 第 1 章讲完“为什么需要并行”，第 2 章立刻给出 CUDA 的最小模型。原因很直接：GPU 不是“更快的 CPU”，它有一块和主机分离的显存、一套独立的执行层级、一种以 32 个线程为一组的调度方式。如果不先把这些边界钉死，后面所有优化都会变成调参。

这一章回答四个问题：

1. **数据在哪**：host 内存和 device 显存是两块地址空间，谁负责搬？
2. **谁在跑**：一个 kernel 启动后，grid/block/thread 各自是什么，索引怎么落到数组元素上？
3. **怎么覆盖任意 N**：N 不是 blockDim 的整数倍时，多出来的线程怎么办？grid-stride 为什么能同时解决“任意 N”和“launch 开销”？
4. **怎么知道跑对了**：异步错误为什么 `cudaGetLastError` 抓不到，`compute-sanitizer` 能抓到什么？

先把这四件事做对，再谈性能。本章的 vector add 代码不长，但它是后面卷积、reduction、stencil 的共同骨架。

---

## 先建立直觉：host 是导演，device 是片场

```
        host（CPU + 系统内存）                    device（GPU + 显存）
   ┌──────────────────────────┐          ┌──────────────────────────────┐
   │ float *h_a, *h_b, *h_c;  │          │ float *d_a, *d_b, *d_c;      │
   │                          │          │                              │
   │  cudaMalloc(&d_a, bytes) │ ───────► │ 显存分配                      │
   │  cudaMemcpy(d_a, h_a,    │ ───────► │ H2D 拷贝                      │
   │             bytes, H2D)  │          │                              │
   │                          │          │  ┌────────────────────────┐  │
   │  vecadd<<<grid, block>>> │ ───────► │  │ grid                   │  │
   │      (d_a, d_b, d_c, N); │  启动    │  │  ├─ block 0            │  │
   │                          │          │  │  │   ├─ thread 0      │  │
   │  cudaDeviceSynchronize() │ ◄─────── │  │  │   ├─ thread 1      │  │
   │                          │  完成    │  │  │   └─ ...           │  │
   │  cudaMemcpy(h_c, d_c,    │ ◄─────── │  │  ├─ block 1            │  │
   │             bytes, D2H)  │          │  │  └─ ...                │  │
   └──────────────────────────┘          └──────────────────────────────┘
```

把 host 想成导演，device 想成片场：导演写剧本（host 代码）、把道具运进片场（H2D）、喊“开拍”（kernel launch），但导演不会亲自演每一个群众演员。GPU 上的每个 thread 拿到自己的编号，执行同一段剧本的不同数据——这就是**单程序多数据（SPMD, Single Program Multiple Data）**。

三级层级的关键点：

- **grid** 是一次 kernel launch 的全体线程集合；
- **block** 是调度单位，一个 block 内的线程可以同步、可以共享 shared memory（Ch 6 展开）；
- **thread** 是执行单位，但硬件以 **warp**（32 个 thread）为单位调度（Ch 5 展开）。

对一维数组，索引只有一行：

```
int i = blockIdx.x * blockDim.x + threadIdx.x;
```

`blockIdx.x` 是“第几个 block”，`blockDim.x` 是“每个 block 多少 thread”，`threadIdx.x` 是“block 内第几个 thread”。三者相乘相加，得到全局线程编号。这个编号不是自动的数组下标，它只是你算出来的一个整数；越界与否由你负责。

---

## 底层机制：一次 kernel launch 发生了什么

### kernel 声明与执行配置

CUDA 用 `__global__` 标记“在 device 上执行、从 host 调用”的函数：

```cuda
__global__ void vecadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
```

启动语法是 `<<<grid, block>>>`：

```cuda
int block = 256;
int grid  = (N + block - 1) / block;   // ceil(N / block)
vecadd<<<grid, block>>>(d_a, d_b, d_c, N);
```

两个参数的含义：

| 参数 | 类型 | 控制什么 | 本机上限 |
|---|---|---|---|
| `grid` | `dim3` | 启动多少个 block | `gridDim.x` 最大 2³¹−1；`y/z` 最大 65535（sm_61） |
| `block` | `dim3` | 每个 block 多少 thread | 每 block 最多 1024 thread |

`grid` 不是“线程数”，是“block 数”。把 `grid` 当成线程数来算，是第一个常见错误。

### thread、block、grid 的索引

一维情况下，全局编号就是上面那行。二维、三维的展开方式在 Ch 4 讲；这里先记住一个原则：**CUDA 的线性化是 x 最快、y 次之、z 最慢**，和 C 的 row-major 一致。

```
gridDim.x = 4, blockDim.x = 3
block 0: thread 0 1 2   → 全局 0 1 2
block 1: thread 0 1 2   → 全局 3 4 5
block 2: thread 0 1 2   → 全局 6 7 8
block 3: thread 0 1 2   → 全局 9 10 11
```

### host/device 分离：谁分配、谁拷贝、谁同步

CUDA 的显存不会自动和 host 数组共享（除非用 unified memory，Ch 23 再谈）。最小流程是：

```cuda
float *d_a, *d_b, *d_c;
cudaMalloc(&d_a, N * sizeof(float));       // device 分配
cudaMalloc(&d_b, N * sizeof(float));
cudaMalloc(&d_c, N * sizeof(float));
cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);

vecadd<<<grid, block>>>(d_a, d_b, d_c, N);

cudaMemcpy(h_c, d_c, N * sizeof(float), cudaMemcpyDeviceToHost);  // 隐式同步
cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
```

`cudaMemcpy` 的 D2H 是同步的；kernel launch 本身是异步的。也就是说，`vecadd<<<...>>>` 返回时，GPU 可能还没开始跑。用 CPU 墙钟包住 launch，量到的是“提交命令”的时间，不是执行时间。计时必须用 `cudaEvent` 或 `cudaDeviceSynchronize()`，原因见 [Ch 0](./00-environment-measurement.md)。

### SPMD：同一段程序，不同的数据

SPMD 的意思是：所有 thread 执行同一份 kernel 代码，但 `blockIdx`/`threadIdx` 不同，于是访问不同数据。它不是“每个线程有一份独立的程序”，也不是“线程之间自动合作”。线程之间要合作，必须显式用 shared memory、`__syncthreads()`、warp shuffle 或原子操作。

一个容易混淆的点：`if (i < n)` 让一部分线程不做事，这不是“不同程序”，只是同一程序里的分支。分支在 warp 内不一致时会产生 divergence，Ch 5 专门讲。

---

## 实验 1：vector add，N = 16,777,216

先看两个版本。naive 版本一个线程算一个元素；grid-stride 版本让每个线程每隔一个 grid 跨度再算一个元素。

```cuda
// /tmp/pmpp-lab/ch03/vecadd.cu（节选）
__global__ void vecadd_naive(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

__global__ void vecadd_grid_stride(const float* a, const float* b, float* c, int n) {
  int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    c[i] = a[i] + b[i];
}
```

计时用 event，A/B 交替，取 80 次的中位数（完整骨架见 [Ch 0](./00-environment-measurement.md)）。`grid-stride` 的 grid 取“一个满波”：每 SM 8 个 256-thread block，5 SM 共 40 个 block。

```cuda
int per_sm = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, vecadd_grid_stride, 256, 0);
int grid_gs = per_sm * 5;   // 本机 per_sm = 8 → 40
```

本机实测（`N = 16,777,216`，`block = 256`）：

```
N=16777216  block=256  grid_naive=65536  grid_stride=40 (per-SM blocks=8)
correctness: bad=0 (naive)
correctness: bad=0 (grid-stride)
naive       median 2.121 ms  min 2.117 ms  94.9 GB/s (min: 95.1)
grid-stride median 2.092 ms  min 2.080 ms  96.2 GB/s (min: 96.8)
speedup (median) = 1.01x
```

课程基线（同一台机器、较早一次测量）是 naive 2.176 ms / 92.5 GB/s，grid-stride 2.076 ms / 97.0 GB/s。本次复跑确认在同一量级；差异来自 boost 时钟与后台负载，不是代码变化。

带宽账要算全。每个元素读 `a`、读 `b`、写 `c`，共 12 字节：

```
总流量 = 3 × N × 4 B = 3 × 16,777,216 × 4 = 201,326,592 B ≈ 201.3 MB
2.092 ms 的有效带宽 = 0.2013 GB / 0.002092 s ≈ 96.2 GB/s
占理论峰值 112.1 GB/s 的 85.8%
```

两个版本在这个 N 下只差 1%。这不是 grid-stride “没用”，而是 N 很大时 naive 的 65536 个 block 把 launch 和调度开销摊薄了，带宽已经接近饱和。grid-stride 的真正价值在下一节和“任意 N”的场景。

---

## 实验 2：N 不能被 blockDim 整除

把 N 换成 `10,000,003`，block 仍是 256：

```
10,000,003 = 256 × 39,062 + 131
```

最后一个 block 只有 131 个有效线程，其余 125 个必须被挡住。`grid = ceil(N/256) = 39,063`，总线程 10,000,128，线程利用率 99.9988%。

```cuda
int grid = (N + block - 1) / block;   // 39063
add_guard<<<grid, block>>>(a, b, c, N);

int stride = blockDim.x * gridDim.x;
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
  c[i] = a[i] + b[i];
```

本机实测：

```
N=10000003 block=256 grid=39063 last_block_valid=131/256 utilization=99.9988%
grid-stride grid=40, iterations per thread: 976..977
correctness guard: bad=0
correctness grid-stride: bad=0
guard       median 1.263 ms   95.0 GB/s
grid-stride median 1.249 ms   96.1 GB/s
```

两个版本都正确，吞吐只差约 1%。注意 grid-stride 每个线程循环 976 或 977 次：`40 × 256 × 976 = 9,994,240`，剩下的 5,763 个元素由前 5,763 个线程多跑一次。循环条件 `i < n` 同时承担了“覆盖所有元素”和“挡住尾部”两个职责。

### 为什么 grid-stride 适合任意 N

把 grid-stride 想成“固定数量的工人，围着一条传送带循环取货”：

```
线程 0..10239（40 block × 256 thread）站在传送带旁
第 1 轮：取 0, 1, 2, ..., 10239
第 2 轮：取 10240, 10241, ..., 20479
...
直到所有 N 个元素取完
```

它有三个性质：

1. **grid 大小与 N 解耦**：grid 只影响“同时有多少线程”，不影响“能不能覆盖 N”。N 再大，循环多跑几轮。
2. **没有尾部浪费**：不需要为最后一个 block 的无效线程单独设计 padding；`i < n` 自然处理。
3. **launch 开销固定**：不管 N 是 1 万还是 10 亿，启动的 block 数都是一个满波或几个波，调度开销不随 N 线性增长。

代价是每个线程多一个循环变量和一次加法。对带宽受限的 kernel，这点开销被内存延迟盖住；对计算密集、循环体极短的 kernel，要实测。

---

## 失败实验：没有边界检查会怎样

把 `if (i < n)` 删掉，N 取 100，block 仍是 256。第 0 个 block 的 156 个线程会访问 `a[100..255]`、`b[100..255]`，并写 `c[100..255]`。

```cuda
// /tmp/pmpp-lab/ch03/oob.cu
__global__ void vecadd_nobounds(const float* a, const float* b, float* c) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;  // no if (i < N)
  c[i] = a[i] + b[i];
}
```

直接运行时，程序甚至不会报错：

```
launch returned: no error
(156 of 256 threads in block 0 are out of range)
```

原因：显存分配有粒度，越界地址可能仍落在驱动分配的页内，硬件不会触发 fault；`cudaGetLastError`/`cudaDeviceSynchronize` 也看不到。用 `compute-sanitizer` 才能抓到：

```bash
compute-sanitizer --tool memcheck --print-limit 1 ./oob
```

```
========= Invalid __global__ read of size 4 bytes
=========     at vecadd_nobounds(const float *, const float *, float *)+0x78 in /tmp/pmpp-lab/ch03/oob.cu:10
=========     by thread (100,0,0) in block (0,0,0)
=========     Address 0x791113600190 is out of bounds
=========     and is 1 bytes after the nearest allocation at 0x791113600000 of size 400 bytes
launch returned: unspecified launch failure
(156 of 256 threads in block 0 are out of range)
========= ERROR SUMMARY: 60 errors
========= ERROR SUMMARY: 59 errors were not printed. Use --print-limit option to adjust the number of printed errors
```

加上 `if (i < N)` 的版本，同样的 N、同样的 launch：

```bash
compute-sanitizer --tool memcheck ./guard
```

```
========= COMPUTE-SANITIZER
launch returned: no error
========= ERROR SUMMARY: 0 errors
```

这个对比是本章最重要的一课：**“没报错”不等于“没越界”**。正确性检查不能只靠 `cudaGetLastError`。

本章的 `vecadd` 和 `bounds` 也跑过 `compute-sanitizer --tool memcheck`，两者都是 `ERROR SUMMARY: 0 errors`；只有故意去掉边界检查的 `oob` 才报错。

---

## 错误处理：异步错误与 CHECK 宏

CUDA 的错误分两类：

- **同步错误**：参数非法、显存不足、launch 配置超过上限。launch 时或下一次同步时返回。
- **异步错误**：kernel 内部的越界、非法地址、未对齐访问。可能在 launch 很久之后才由驱动报告，错误归因也会被后续 launch 搅乱。

一个够用的检查宏：

```cuda
#define CK(x) do { cudaError_t err = (x);                                  \
  if (err != cudaSuccess) {                                                \
    std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(err),       \
                __FILE__, __LINE__);                                       \
    std::exit(1);                                                          \
  } } while (0)
```

使用方式：

```cuda
CK(cudaMalloc(&d_a, bytes));
vecadd<<<grid, block>>>(d_a, d_b, d_c, N);
CK(cudaGetLastError());          // 抓 launch 配置错误
CK(cudaDeviceSynchronize());     // 等执行完，抓异步错误
```

注意顺序：`cudaGetLastError()` 只能抓“launch 时就能发现”的错误；kernel 内部的越界要等 `cudaDeviceSynchronize()` 或 `compute-sanitizer`。在性能实验里，`cudaDeviceSynchronize()` 会破坏异步重叠，所以只在正确性检查阶段用；计时阶段用 event。

---

## nvcc 编译流程：从 .cu 到 SASS

`nvcc` 不是单一编译器，它把 host 代码和 device 代码分开处理，再打包成一个可执行文件。`nvcc -v` 会打印完整流水线（节选）：

```
#$ gcc ... -E -x c++ ... vecadd.cu -o ...cpp4.ii
#$ cudafe++ ... --gen_c_file_name ...cudafe1.cpp ...
#$ cicc ... -arch compute_61 ... -o ...ptx
#$ ptxas -arch=sm_61 ... -o ...sm_61.cubin
#$ fatbinary ... --image3=kind=elf,sm=61,... --image3=kind=ptx,sm=61,...
#$ gcc ... -c ...cudafe1.cpp -o ...o
```

对应关系：

| 阶段 | 工具 | 产物 | 你可以用它看什么 |
|---|---|---|---|
| 预处理 + host 编译 | `gcc` / `cudafe++` | `.ii`、`.cpp` | 宏展开、host 与 device 代码分离 |
| device 前端 | `cicc` | `.ptx` | 虚拟指令、寄存器声明、地址空间 |
| device 后端 | `ptxas` | `.cubin`（SASS） | 真实指令、寄存器数、spill |
| 打包 | `fatbinary` | fatbin | cubin + PTX 一起嵌入可执行文件 |
| host 链接 | `gcc` | 可执行文件 | 启动 stub、runtime 调用 |

编译命令：

```bash
nvcc -O3 -arch=sm_61 -lineinfo vecadd.cu -o vecadd
```

`-arch=sm_61` 同时指定虚拟架构 `compute_61` 和真实架构 `sm_61`。`-lineinfo` 把 SASS 映射回源码行，让 `compute-sanitizer` 和 `cuda-gdb` 能报告源码位置。`-G` 是 device 调试版，会关掉大部分优化，不要拿 `-G` 的产物做性能结论。

看资源用量：

```bash
nvcc -O3 -arch=sm_61 -Xptxas -v vecadd.cu -o vecadd
```

本机输出（节选）：

```
ptxas info    : Compiling entry function '_Z12vecadd_naivePKfS0_Pfi' for 'sm_61'
ptxas info    : Function properties for _Z12vecadd_naivePKfS0_Pfi
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 8 registers, 348 bytes cmem[0]

ptxas info    : Compiling entry function '_Z18vecadd_grid_stridePKfS0_Pfi' for 'sm_61'
ptxas info    : Used 28 registers, 348 bytes cmem[0]
```

naive 只用 8 个寄存器，grid-stride 用 28 个（多一个循环变量和 stride）。两者都没有 spill。

PTX 里能看到索引计算：

```
mov.u32     %r3, %ctaid.x;
mov.u32     %r4, %ntid.x;
mov.u32     %r5, %tid.x;
mad.lo.s32  %r1, %r3, %r4, %r5;
setp.ge.s32 %p1, %r1, %r2;
@%p1 bra    $L__BB1_2;
```

SASS 里对应的是 `S2R` 读特殊寄存器、`XMAD` 算索引、`ISETP` 比较、`@P0 EXIT` 提前退出：

```
S2R  R0, SR_CTAID.X ;
S2R  R2, SR_TID.X ;
XMAD R2, R0, c[0x0][0x8], R2 ;
ISETP.GE.AND P0, PT, R0, c[0x0][0x158], PT ;
@P0 EXIT ;
LDG.E R4, [R4] ;
LDG.E R2, [R2] ;
FADD R0, R2, R4 ;
STG.E [R6], R0 ;
```

读 SASS 不是为了手写汇编，而是为了确认：编译器有没有把边界判断消掉、有没有生成向量化访存、有没有 spill。这些在 Ch 7 会反复用到。

---

## 对比与取舍：naive、guard、grid-stride

| 版本 | grid 大小 | 尾部处理 | 索引开销 | 任意 N | 适用场景 |
|---|---|---|---|---|---|
| naive 无检查 | `ceil(N/block)` | 无，越界 | 最低 | 否 | 只用于教学失败例 |
| naive + guard | `ceil(N/block)` | `i < n` | 低 | 是 | N 大、launch 开销可忽略 |
| grid-stride | 一个满波或几个波 | 循环条件 | 每轮一次加法 | 是 | N 变化大、要控制 launch 开销、persistent kernel |
| grid-stride + 多元素/线程 | 更小的 grid | 循环条件 | 略高 | 是 | 提高 ILP、减少调度（Ch 7） |

一个常见误解是“grid-stride 一定比 naive 快”。本机 N=16.7M 时两者只差 1%；在 N 很小（比如 1024）时，naive 的 grid 只有 4 个 block，grid-stride 的 40 个 block 反而可能因为 block 数超过数据量而多出无效线程。选择依据是 N、launch 开销和是否需要固定常驻线程，不是“grid-stride 更高级”。

---

## 踩雷集锦

1. **把 `grid` 当成线程数** → `grid` 是 block 数。总线程数是 `grid × block`；`grid = N / block` 只在能整除时刚好覆盖全部元素；它本身仍是 block 数，不是线程数。
2. **用 CPU 墙钟包 kernel launch** → launch 是异步的，CPU 计时量到的是提交时间。用 `cudaEvent` 或 `cudaDeviceSynchronize()`。
3. **用 `cudaGetLastError` 判断正确性** → 异步越界可能返回 `no error`。正确性闸门是 `compute-sanitizer --tool memcheck`。
4. **忘记 `ceil`** → `grid = N / block` 在 N 不整除时少一个 block，最后一段元素永远不被计算。用 `(N + block - 1) / block`。
5. **边界检查只写一半** → 一维用 `i < n`；二维要 `col < w && row < h`，少一个维度就会越界（Ch 4 的失败例）。
6. **用 `int` 算大数组的字节数或下标** → `N * 4`、`row * W + col` 在 N 接近 2³¹ 时会溢出（`N * sizeof(float)` 因为 `sizeof` 是 `size_t`，反而会提升到 64 位，容易让人误判风险）。字节数用 `size_t`，索引也用 64 位或分块。
7. **以为 block 越大越好** → block 上限 1024，但大 block 会增加寄存器/共享内存压力，反而降低 occupancy（Ch 5）。

---

## 进阶：再往深一层

**1. grid-stride 是 persistent kernel 的雏形。** 固定 grid 大小、让线程循环取任务，可以避免反复 launch。Ch 12 的 reduction、Ch 13 的 scan 都会用这个结构。再往后，Ch 23 的 streams 会让多个 kernel 重叠，Ch 24 的动态并行会让 device 自己 launch。

**2. 每个线程处理多个元素。** 把 `float` 换成 `float4`，一次读写 16 字节，能减少指令数、提高每线程的字节数。Ch 7 会用它解释“为什么 1 byte/thread 的图像反转只有 37 GB/s，而 `uchar4` 能到 91 GB/s”。本章先把索引和边界写对，向量化是下一步。

**3. SPMD 不等于自动并行。** 线程之间的依赖、共享内存的可见性、warp 内的分支，都需要显式处理。Ch 5 讲 warp 和 divergence，Ch 6 讲 shared memory 和 tiling，Ch 12 讲 warp shuffle。

**4. unified memory 不是免费午餐。** `cudaMallocManaged` 让 host/device 共用一个指针，但页迁移有开销；本机 256 MiB 按需迁移约 63 ms，prefetch 后约 28 ms（Ch 23 详谈）。本章的显式 `cudaMalloc` + `cudaMemcpy` 仍然是最可控的基线。

---

## 动手练习

1. 复现 `vecadd.cu`，把 block 改成 128、512、1024，记录 naive 与 grid-stride 的 median 和 GB/s。解释为什么 1024 不一定最快。
2. 把 N 改成 `10,000,003`，先用 `grid = N / block`（故意少一个 block），用 `compute-sanitizer` 或 checksum 证明最后一段没被算；再改成 `ceil` 修好。
3. 写一个 `vecadd` 的越界版本，N=100、block=256，先直接跑（观察 `no error`），再跑 `compute-sanitizer --tool memcheck`，把第一条错误抄下来。
4. 给 grid-stride 版本加“每个线程处理 2 个元素”的变体（一次循环算 `i` 和 `i + stride`），比较 grid 大小与吞吐。
5. 用 `-Xptxas -v` 编译你的三个版本，记录寄存器数；用 `cuobjdump -sass` 找 `LDG`/`STG`，确认没有 spill。

<details>
<summary>练习 4 的一个起点</summary>

```cuda
__global__ void vecadd_gs2(const float* a, const float* b, float* c, int n) {
  int stride = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += 2 * stride) {
    c[i] = a[i] + b[i];
    int j = i + stride;
    if (j < n) c[j] = a[j] + b[j];
  }
}
```

注意第二个元素也要单独做边界检查；`2 * stride` 的步长和 `j < n` 的守卫缺一不可。
</details>

---

## 本章重点整理

- host 与 device 有分离的地址空间；`cudaMalloc` 分配、`cudaMemcpy` 搬运、kernel 异步执行。
- `__global__` 声明 device 端入口；`<<<grid, block>>>` 中 grid 是 block 数、block 是每 block 线程数。
- 全局索引是 `blockIdx.x * blockDim.x + threadIdx.x`；这个编号不会自动做边界检查。
- SPMD 是“同一程序、不同数据”，不是线程自动合作；合作要靠 shared memory、同步、warp 原语。
- grid-stride 用固定 grid 覆盖任意 N，天然处理尾部，适合 persistent kernel 和 N 变化大的场景。
- 正确性检查必须用 `compute-sanitizer`；`cudaGetLastError` 抓不到异步越界。
- `nvcc` 流水线是 host 编译 + `cicc`→PTX + `ptxas`→SASS + `fatbinary` 打包；`-Xptxas -v` 看寄存器/spill。

## 自我检核

- [ ] 不看笔记，能写出 naive vector add 的完整索引、边界检查和 launch 配置。
- [ ] 能解释 `grid` 与“总线程数”的区别，以及 `grid = (N + block - 1) / block` 为什么是 ceil。
- [ ] 能用自己的话说明 grid-stride 为什么能处理任意 N，以及它的代价是什么。
- [ ] 能解释为什么直接运行越界 kernel 可能显示 `no error`，而 `compute-sanitizer` 能抓到。
- [ ] 能画出 `nvcc` 从 `.cu` 到 SASS 的流水线，并说出 `-Xptxas -v` 的三个关键输出。
- [ ] 拿到一个一维 kernel，能在 5 分钟内判断它有没有尾部越界风险。

## 延伸阅读

- **PMPP 4th ed., Chapter 2 “Heterogeneous Data Parallel Computing”**
  - 读什么：2.1–2.5 节，特别是 CUDA 编程模型、kernel launch、thread/block/grid 的定义。
  - 学到什么：本章的概念骨架；原书用 vector add 贯穿，和本章实验一一对应。
  - 前提：读完本课 [Ch 2](./02-why-parallel.md)，知道 CPU/GPU 的分工。
- **CUDA C++ Programming Guide, “Programming Model” 与 “Writing CUDA Applications”**
  - 读什么：Kernels、Thread Hierarchy、Memory Hierarchy、Asynchronous SIMT Programming Model 几节。
  - 学到什么：`__global__`、`dim3`、grid/block 上限的官方定义；行为不符预期时的最终仲裁。
  - 前提：能读 C++ 与基本 CUDA 语法。
- **CUDA C++ Best Practices Guide, “Execution Configuration”**
  - 读什么：block size 选择、occupancy 与 launch 配置的建议。
  - 学到什么：为什么本章的 256 是一个合理起点，以及什么时候该改。
  - 前提：读完本章。
- **Mark Harris, “CUDA Pro Tip: Write Flexible Kernels with Grid-Stride Loops”**（NVIDIA 开发者博客）
  - 读什么：全文，尤其是“为什么 grid-stride 能适应任意数据规模”的段落。
  - 学到什么：grid-stride 的工程用法与 persistent kernel 的动机；和本章实验互相印证。
  - 前提：能写基本 kernel。
- **NVIDIA Compute Sanitizer User Manual, “Memcheck”**
  - 读什么：memcheck 的错误类型、`--print-limit`、如何读“out of bounds”报告。
  - 学到什么：把本章的失败实验变成日常调试习惯；知道 `cudaGetLastError` 的边界。
  - 前提：能在本机跑 `compute-sanitizer`。

> 下一章把一维索引扩展到二维、三维：图像和矩阵怎么映射到 2D block，row-major 线性化怎么做，非方形尺寸和边界不整除时怎么保证每个像素都被处理且只处理一次。

→ [Ch 4 多维网格与数据：2D/3D 索引、边界与图像](./04-multidimensional-grids.md)
