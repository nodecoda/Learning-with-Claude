# Ch 25 — 高级实践与未来演进：`cp.async`、TMA、cluster、Blackwell

> **目标**：把 Ch 6/7 的 tiling 与 occupancy 模型接到现代 GPU 的五个新机制上：`cp.async`、TMA、thread block cluster/DSMEM、warp specialization、Blackwell 的 tensor memory。每个机制都回答同一个问题——它放松了旧模型里的哪条约束，代价是什么。学完你能在 sm_61 上用 `-ptx` 静态检查 sm_80/90 指令，并能推演“换到新架构，tile 该怎么改”。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，2 GiB，112.1 GB/s），CUDA 12.4.131。本机**不能运行** `cp.async`、TMA、cluster、Tensor Core、Blackwell 指令；本章用 `nvcc -arch=sm_80 -ptx`、`-arch=sm_90 -ptx` 和 `cuobjdump -sass` 做静态检查，所有这类内容都标为 **guided**。`nvcc --list-gpu-arch` 在本机最高到 `sm_90`，没有 `sm_100`，所以 Blackwell 只做文档推演。

本章代码在 `/tmp/pmpp-lab/ch25/`：`cp_async_sm80.cu`、`mma_sm80.cu`、`tma_sm90.cu`、`cluster_sm90.cu`。它们只编译，不运行。

---

## 为什么需要这个？

Ch 6 的 tiling 模型有一个隐含前提：global → shared 的搬运要经过寄存器，而且由每个线程自己算地址、自己发 load/store。Ch 7 的 occupancy 模型也默认 shared 是“每个 block 私有”，寄存器是唯一的片上累加器。Pascal 上这些前提都成立，所以 `TILE=32`、`2×2`/线程、8 KiB shared 的 GEMM 能跑到 605 GFLOP/s。

但内存墙没有消失，反而更陡：算力增长快于带宽。于是新架构逐个放松旧约束：

| 代际 | 代表特性 | 放松的约束 |
|---|---|---|
| Pascal（sm_61） | 本章基线 | — |
| Volta（sm_70） | Tensor Core、independent thread scheduling | 标量 FMA、warp 严格同步 |
| Ampere（sm_80） | `cp.async`、TF32/BF16 | 拷贝必须经过寄存器 |
| Hopper（sm_90） | TMA、thread block cluster/DSMEM、warp specialization | 每线程算地址、shared 私有、所有 warp 同角色 |
| Blackwell（sm_100） | 第五代 Tensor Core、TMEM、2-SM MMA、FP4/FP6 | 累加器必须在寄存器、单 SM 独立 MMA |

这张表不是“新特性清单”，而是“旧模型的哪条假设被拿掉了”。拿掉一条假设，tiling 的账就要重算一次。

---

## 先建立直觉：四面墙

把 Ch 6/7 的模型想成一个房间，四面墙限制了 tile 能多大、流水线能多深：

```
┌──────────────────────────────────────────────────────┐
│ 墙 1：global → register → shared，同步且占寄存器      │
│ 墙 2：每个线程自己算地址，拷贝是 elementwise          │
│ 墙 3：shared 是 block 私有，跨 block 只能走 global    │
│ 墙 4：所有 warp 执行同一段循环，角色相同              │
└──────────────────────────────────────────────────────┘
```

- `cp.async` 在墙上开了一条“global → shared 直达”的洞，数据不经过寄存器。
- TMA 把“每个线程算地址”换成“一个线程提交一张多维描述符”，硬件负责地址生成。
- cluster/DSMEM 把 shared 的墙往外推了一格：同 cluster 的 block 可以读彼此的 shared。
- warp specialization 把“所有 warp 同角色”拆成 producer/consumer，各自跑不同的循环。

Blackwell 则把累加器从寄存器搬到 tensor memory（TMEM），并把 MMA 扩展到两个 SM 协作。墙没有消失，只是位置变了。

---

## 底层机制：`cp.async` 放松“拷贝必须经过寄存器”

### 直觉

Ampere 之前，把 global 的一个 tile 搬进 shared 是：

```
LDG  R0, [global]     // 先读到寄存器
STS  [shared], R0     // 再写到 shared
```

两条指令、一个寄存器中转，而且 `LDG` 的延迟会卡住 warp。`cp.async` 把它变成一条异步指令：

```
LDGSTS [shared], [global]   // global → shared，绕过寄存器
```

warp 发完 `LDGSTS` 可以继续算，等数据到了再 `wait`。这就是 Ch 6 里“双缓冲”想要的硬件支持：不用先把数据读进寄存器再搬。

### 代码

```cpp
__device__ unsigned smem_addr(const void* p) {
  return (unsigned)__cvta_generic_to_shared(p);
}

__global__ void cp_async_tile(const float* in, float* out, int n) {
  __shared__ __align__(16) float tile[32 * 32];
  int t = threadIdx.x;
  int g = blockIdx.x * 1024 + t * 4;          // 每线程 16 B
  unsigned dst = smem_addr(&tile[t * 4]);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(dst), "l"(in + g));
  asm volatile("cp.async.commit_group;\n");
  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();
  // 使用 tile ...
}
```

三个要点：

- `cg` 表示 cache-global，绕过 L1；16 字节是允许的拷贝粒度之一。
- `commit_group` 把之前提交的异步拷贝打包成一组；`wait_group 0` 等所有组完成。双缓冲时通常 `wait_group 1`，只等上一组。
- 目标地址必须是 shared，源地址是 global；对齐和越界要自己保证。

### 静态证据（sm_80，不运行）

```
$ nvcc -O3 -arch=sm_80 -ptx cp_async_sm80.cu -o cp_async_sm80.ptx
$ grep cp.async cp_async_sm80.ptx
cp.async.cg.shared.global [%r3], [%rd2], 16;
cp.async.commit_group;
cp.async.wait_group 0;

$ nvcc -O3 -arch=sm_80 -cubin cp_async_sm80.cu -o cp_async_sm80.cubin
$ cuobjdump -sass cp_async_sm80.cubin | grep LDGSTS
LDGSTS.E.BYPASS.128 [R5], [R2.64] ;
```

PTX 里是 `cp.async`，SASS 里是 `LDGSTS`（Load Global Store Shared）。`BYPASS` 表示绕过 L1，`.128` 表示 128 位。**guided：本机 sm_61 没有这条指令，以上只是编译产物。**

### 与 Ch 6/7 的对应

- Ch 6 的 tiling 解决“搬多少”；`cp.async` 解决“搬的时候 warp 能不能继续算”。它不减少字节，只把延迟藏起来。
- Ch 7 的 occupancy 受寄存器限制；`cp.async` 不经过寄存器，能降低 register pressure，让更多 warp 常驻，或者把省下的寄存器用于更大的 tile。
- 它仍然是带宽受限：如果 tile 的复用不够，`cp.async` 只是让“等带宽”变得更隐蔽，不会让带宽变大。

---

## 底层机制 2：TMA 放松“每个线程算地址”

### 直觉

`cp.async` 还是 elementwise：每个线程算自己的地址、发自己的 16 字节。一个 128×128 的 tile 需要几千条指令。TMA（Tensor Memory Accelerator）把这件事变成“一个线程提交一张描述符”：

```
线程 0：TMA copy(tensor_map, 坐标, 目标 shared, mbarrier)
硬件：  按描述符生成地址、处理边界、按 swizzle 写入 shared
完成：  mbarrier 收到字节计数，消费者 wait
```

一张 2D tile 的地址不再由 256 个线程各算一遍，而是由 TMA 引擎算一遍。指令数从 O(tile 元素数) 降到 O(1)。

### 代码骨架

```cpp
__global__ void tma_load_2d(const __grid_constant__ CUtensorMap tmap, float* out) {
  __shared__ __align__(128) float tile[32 * 32];
  __shared__ __align__(8) unsigned long long bar;
  unsigned bar_a = smem_u32(&bar);
  unsigned dst = smem_u32(tile);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar_a));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 4096;" :: "r"(bar_a));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst), "l"(&tmap), "r"(0), "r"(0), "r"(bar_a) : "memory");
  }
  __syncthreads();
  // 消费者等 mbarrier，再读 tile ...
}
```

`CUtensorMap` 由 host 用 `cuTensorMapEncodeTiled` 创建，描述维度、stride、box 大小、元素类型和 swizzle。device 端只传坐标。TMA 还负责越界填充（OOB fill）和 shared 的 swizzle 布局，这两件事在手写 `cp.async` 里都要自己处理。

### 静态证据（sm_90，不运行）

```
$ nvcc -O3 -arch=sm_90 -ptx tma_sm90.cu -o tma_sm90.ptx
$ grep cp.async.bulk.tensor tma_sm90.ptx
cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
  [%r4], [%rd3, {%r6, %r6}], [%r2];

$ cuobjdump -sass tma_sm90.cubin | grep UTMA
UTMALDG.2D [UR4], [UR8] ;
```

`UTMALDG.2D` 是 Hopper 的 TMA load。**guided：sm_61 不支持，只做静态检查。**

### 与 Ch 6/7 的对应

- Ch 6 的 tile 越大，复用越高，但地址计算和指令数也越多；TMA 把地址计算的成本从“每线程”降到“每 tile”，让更大的 tile 变得可行。
- Ch 7 的 shared bank conflict 可以通过 TMA 的 swizzle 模式缓解；swizzle 不是“自动优化”，它改变了 shared 的物理布局，消费者必须按同样的布局读。
- occupancy 的账变了：TMA 省下的是指令 issue 和寄存器，不是 shared 容量；tile 能不能放下仍然由 shared 决定。

---

## 底层机制 3：cluster/DSMEM 放松“shared 是 block 私有”

### 直觉

Hopper 的 thread block cluster 把一组 block 绑成一个调度单元。cluster 内的 block 可以：

- 用 `cluster.sync()` 做跨 block 同步；
- 用 `map_shared_rank` 直接读另一个 block 的 shared（DSMEM，distributed shared memory）；
- 用 TMA multicast 把同一份数据一次发到多个 block 的 shared。

```
普通 grid：  block 0 [shared]   block 1 [shared]   （彼此不可见）
cluster：    block 0 [shared] ⇄ block 1 [shared]   （DSMEM 可见）
```

这把 shared 的作用域从“block”推到“cluster”。对 GEMM 的意义很直接：两个 block 可以共享同一块 A 或 B tile，减少一次 global 读。

### 代码骨架

```cpp
__global__ void __cluster_dims__(2, 1, 1) cluster_copy(float* out) {
  __shared__ float smem[256];
  cg::cluster_group cl = cg::this_cluster();
  int rank = cl.block_rank();
  int peer = 1 - rank;
  smem[threadIdx.x] = (float)(rank * 1000 + threadIdx.x);
  cl.sync();
  float* remote = cl.map_shared_rank(smem, peer);   // DSMEM
  out[blockIdx.x * blockDim.x + threadIdx.x] = remote[threadIdx.x];
}
```

### 静态证据（sm_90，不运行）

```
$ nvcc -O3 -arch=sm_90 -ptx cluster_sm90.cu -o cluster_sm90.ptx
$ grep -E "reqnctapercluster|barrier.cluster|mapa" cluster_sm90.ptx
.reqnctapercluster 2, 1, 1
barrier.cluster.arrive;
barrier.cluster.wait;
mapa.u64 %rd4, %rd3, %r3;
```

`.reqnctapercluster 2,1,1` 声明 cluster 形状；`barrier.cluster` 是跨 block 同步；`mapa` 把本地 shared 地址映射到 peer 的 shared 地址。**guided：sm_61 不支持 cluster，只做静态检查。**

### 与 Ch 6/7 的对应

- Ch 6 的复用只在 block 内；cluster 把复用扩展到多个 block。两个 CTA 共享 B tile，global 流量可以少一半（理想情况下）。
- Ch 7 的 occupancy 多了一条约束：cluster 的 block 必须能同时放进同一个 GPC，cluster 越大，调度越不灵活。可移植上限通常是 8 个 block，具体设备可能更大，需要查询。
- DSMEM 的延迟高于本地 shared，低于 global；它不是“免费的 shared”，跨 block 访问要算进流水线。

---

## 底层机制 4：warp specialization 放松“所有 warp 同一角色”

### 直觉

传统 kernel 里，所有 warp 执行同一段循环：大家一起 load、一起算、一起等。warp specialization 把它们分成角色：

```
producer warp：发 TMA / cp.async，填 shared，更新 mbarrier
consumer warps：等 mbarrier，读 shared，发 MMA
```

这样 producer 可以在 consumer 算当前 tile 时准备下一个 tile，流水线不靠“所有 warp 一起等”来推进。CUTLASS 3.x 的 Hopper GEMM 就是这种结构：一个或少数 producer warp + 多个 consumer warpgroup。

### 与 Ch 6/7 的对应

- Ch 6 的双缓冲是“所有 warp 一起 load、一起算”；warp specialization 把 load 和算拆到不同 warp，流水线更深，但需要更细的同步。
- Ch 7 的 occupancy 不再是“多少 warp 常驻”这么简单：producer 和 consumer 的寄存器/shared 预算不同，要分别算。消费者 warp 通常需要更多累加器寄存器，producer 需要更少。
- 代价是复杂度和平衡：producer 太快会撑爆 shared，太慢会让 consumer 等；mbarrier 的 arrive/wait 也有开销。小 kernel 上用 warp specialization 往往得不偿失。

**guided：本机 sm_61 没有 TMA/mbarrier 的这套组合，以上是结构与映射，不是本机实测。**

---

## Blackwell：把 tile 和累加器再放大（guided）

Blackwell（sm_100）在 Hopper 的基础上继续拆墙：

- **第五代 Tensor Core**：支持 FP4/FP6 等更低精度，峰值更高；代价是缩放（scaling）和数值设计更复杂。
- **Tensor Memory（TMEM）**：累加器可以放在专门的片上存储，不再全部占寄存器；寄存器压力下降，tile 可以更大。
- **2-SM MMA**：两个 SM 协作完成一个大 MMA，tile 的 M/N 维度可以继续增大；代价是跨 SM 的同步和数据布局。
- **NVLink 5 / HBM3e**：片间和片内带宽继续提高；不改变“先算复用、再谈带宽”的顺序。

**guided：CUDA 12.4 的 `nvcc --list-gpu-arch` 最高到 sm_90，本机无法编译 sm_100，也没有 Blackwell 硬件。** 这一节只建立映射：TMEM 放松“累加器必须在寄存器”，2-SM MMA 放松“一个 MMA 只能在一个 SM 内完成”。它们让 Ch 6 的 tile 继续变大，但 shared/TMEM 容量、cluster 调度和数据布局仍然是新的约束。

---

## 静态证据汇总：在 sm_61 上编译 sm_80/90

所有命令都不运行，只检查编译产物：

| 特性 | 编译命令 | PTX 关键指令 | SASS 关键指令 | 最低架构 |
|---|---|---|---|---|
| `cp.async` | `nvcc -arch=sm_80 -ptx` | `cp.async.cg.shared.global` | `LDGSTS.E.BYPASS.128` | sm_80 |
| TF32 MMA | `nvcc -arch=sm_80 -ptx` | `mma.sync...tf32` | `HMMA.1688.F32.TF32` | sm_80 |
| TMA 2D | `nvcc -arch=sm_90 -ptx` | `cp.async.bulk.tensor.2d...` | `UTMALDG.2D` | sm_90 |
| cluster/DSMEM | `nvcc -arch=sm_90 -ptx` | `.reqnctapercluster`、`mapa.u64` | `UCGABAR_ARV` 等 | sm_90 |

### 边界：sm_61 编译 `cp.async`

把同一个文件按 sm_61 编译，ptxas 直接拒绝（真实输出）：

```
ptxas ... error : Feature 'cp.async' requires .target sm_80 or higher
ptxas ... error : Feature 'cp.async.commit_group' requires .target sm_80 or higher
ptxas ... error : Feature 'cp.async.wait_group' requires .target sm_80 or higher
ptxas fatal   : Ptx assembly aborted due to errors
```

这不是“运行时才失败”，而是编译期就失败。**架构特性不能靠“写上去再试”跨代使用**；目标架构、PTX 版本和硬件能力必须匹配。

---

## 如果我有 sm_80/90：tile 会怎么改

Ch 6 的本机基线：N=1024，TILE=32，每线程 2×2，shared 8 KiB，256 threads，3.55 ms / 605 GFLOP/s。下面是把同一道 GEMM 迁移到 sm_80/90 的推演；数字是设计账，不是本机实测。

### sm_80：128×128 CTA + `cp.async` 双缓冲

```
CTA tile:      128 × 128
warp tile:     32 × 64（8 个 warp，4×2 排列）
thread tile:   8 × 8
K stage:       32
shared/stage:  (128×32 + 32×128) × 4 B = 32 KiB
stages:        2 → 64 KiB
threads:       256
accum regs:    8×8 = 64 个 float
```

账：

- 每个 CTA 每层 K 读 `128×32 + 32×128 = 8192` 个 float = 32 KiB；计算 `128×128×32` 次 FMA。复用比从 TILE=32 的每字节约 8 FLOP 提高到约 32 FLOP/B。
- 64 KiB shared 在 A100 的 164 KiB/SM 预算内，可以放 2 个 CTA（128 KiB），但寄存器会限制：每线程约 100 个寄存器 × 256 线程 = 25.6K，两个 CTA 51.2K，仍低于 64K。实际能不能 2 CTA 要看编译器的寄存器分配和 shared 上限设置。
- `cp.async` 让 load 不经过寄存器，省下的寄存器可以给 8×8 累加器；双缓冲让 load 和 MMA 重叠。

这就是 Ch 6 的 tiling 模型在新硬件上的直接延伸：**tile 变大，是因为 shared 和寄存器都更宽裕，而 `cp.async` 把搬运的寄存器成本拿掉了。**

### sm_90：cluster 2 CTA + TMA multicast + warp specialization

```
cluster:       2 个 CTA，CTA tile 128 × 128 → cluster tile 256 × 128
A tile:        每个 CTA 各自 TMA load（或 DSMEM 共享）
B tile:        TMA multicast 到两个 CTA 的 shared
shared/CTA:    A 128×32×4 + B 32×128×4 = 32 KiB/stage
stages:        3–4 → 96–128 KiB/CTA
warp 角色:     1 个 producer warp（或 producer warpgroup）+ 若干 consumer warpgroup
```

账：

- B tile 只从 global 读一次，multicast 到两个 CTA；B 的 global 流量减半。A tile 可以各自读，也可以通过 DSMEM 共享。
- 3–4 级流水线把 TMA 的延迟藏得更深；producer 不需要和 consumer 抢同一个循环。
- cluster 的 block 必须落在同一个 GPC，调度灵活性下降；cluster 越大，occupancy 的可选形状越少。
- shared 96–128 KiB/CTA 在 H100 的 228 KiB/SM 预算内：96 KiB 可以放 2 个 CTA，128 KiB 只能放 1 个。occupancy 的具体数字取决于 shared carveout，但每个 CTA 的 ILP 和流水线深度可以把低 occupancy 补回来。

### Blackwell：256×256 + TMEM + 2-SM MMA（guided）

继续外推：累加器从寄存器搬到 TMEM，256×256 的 CTA tile 不再被 64 个累加器寄存器卡住；2-SM MMA 让两个 SM 合作完成更大的 M/N。代价是 TMEM 的分配、跨 SM 同步、以及 FP4/FP6 的缩放设计。**这一层的具体数字需要 sm_100 硬件和当前 CUDA 版本，本机无法验证；这里只给出方向，不写性能数字。**

| 代际 | CTA tile | 流水线 | shared/CTA | 主要约束 | 与 Ch 6/7 的关系 |
|---|---|---|---:|---|---|
| sm_61 | 32×32 | 同步双缓冲 | 8 KiB | 寄存器、shared | 基线 |
| sm_80 | 128×128 | `cp.async` 2 级 | 64 KiB | shared、寄存器 | tile 变大，搬运不占寄存器 |
| sm_90 | 256×128（cluster） | TMA 3–4 级 + warp spec | 96–128 KiB | cluster 调度、shared | 跨 CTA 复用，流水线专门化 |
| sm_100 | 256×256（2-SM，推演） | TMEM + 2-SM MMA | 取决于 TMEM/shared | TMEM、跨 SM 同步 | 累加器离开寄存器 |

---

## 对比与取舍

| 特性 | 放松的约束 | 收益 | 代价 | 最低架构 |
|---|---|---|---|---|
| `cp.async` | global→shared 经过寄存器 | 异步、省寄存器、可双缓冲 | 对齐、commit/wait、仍受带宽限制 | sm_80 |
| TMA | 每线程算地址 | 指令少、支持大 tile、OOB/swizzle | 描述符、mbarrier、对齐、粒度 | sm_90 |
| cluster/DSMEM | shared 私有 | 跨 CTA 复用、multicast | GPC 调度约束、DSMEM 延迟 | sm_90 |
| warp specialization | 所有 warp 同角色 | 更深流水、隐藏延迟 | 平衡、barrier、复杂度 | sm_80+（TMA 版 sm_90） |
| Blackwell TMEM/2-SM | 累加器在寄存器、单 SM MMA | 更大 tile、更低寄存器压力 | 新编程模型、缩放/同步 | sm_100 |

选择顺序：

1. 先问“瓶颈是不是搬运”。如果是计算受限，`cp.async`/TMA 不会救你。
2. 再看 tile 能不能变大。shared 容量和寄存器是硬约束，新特性只改变“搬运成本”，不改变容量。
3. 最后才考虑 cluster/warp specialization。它们的收益依赖跨 CTA 复用和流水线深度，小 kernel 上通常是负收益。

---

## 踩雷集锦

### 1. “`cp.async` 是免费加速”

**错误直觉**：既然绕过寄存器，所有 global→shared 都应该换成 `cp.async`。

**正确认识**：`cp.async` 只改变搬运路径，不减少字节；没有复用的大 tile 仍然是带宽受限。它还需要 `commit_group`/`wait_group`、16 字节对齐和双缓冲设计，用错会引入等待和额外的 shared 压力。

### 2. “TMA 会自动让 GEMM 变快”

**错误直觉**：硬件负责地址生成，所以 tile 越大越好。

**正确认识**：TMA 需要 tensor map、mbarrier、对齐和 swizzle 布局；小 tile 的描述符/同步开销会盖过收益。tile 能否变大仍由 shared 容量和消费者布局决定。

### 3. “cluster 就是让更多 SM 一起跑，肯定更快”

**错误直觉**：cluster 里的 block 越多，并行度越高。

**正确认识**：cluster 的 block 必须能同时调度到同一个 GPC，cluster 越大，调度越不灵活；DSMEM 延迟高于本地 shared。只有存在跨 CTA 复用（例如共享 B tile）时，cluster 才有明确收益。

### 4. “warp specialization 是通用优化”

**错误直觉**：producer/consumer 结构比普通循环先进，应该 everywhere 使用。

**正确认识**：它需要 producer 和 consumer 的吞吐匹配、额外的 mbarrier 同步和不同的寄存器预算。小 kernel 或负载不稳定的 kernel 上，专门化的开销大于收益。

### 5. “新架构让 tiling 不重要了”

**错误直觉**：TMA、cluster、TMEM 都在自动搬数据，Ch 6 的复用分析过时了。

**正确认识**：新特性降低的是“搬运的执行成本”，不是“搬运的字节数”。复用比、算术强度、roofline 仍然决定上限；tile 设计仍然是第一性问题。

### 6. “sm_80 的 PTX 可以拿到 sm_61 上跑”

**错误直觉**：PTX 是中间表示，JIT 一下就能在新旧卡上通用。

**正确认识**：`cp.async` 这类指令在 ptxas 阶段就要求 `.target sm_80 or higher`；sm_61 上编译直接失败（本章有真实输出）。PTX 的可移植性受指令集和架构条件限制。

---

## 进阶：再往深一层

**流水线深度的账**。`cp.async` 的 stage 数不是越多越好：每多一级就多一份 shared tile，shared 容量会先撞墙；同时 stage 太深会让“最后一级”的数据在 shared 里等太久。经验做法是先算“单次 DMA 的延迟 × 带宽”需要多少在飞字节，再除以每 stage 的 tile 字节数。

**swizzle 与 bank conflict**。TMA 的 swizzle 模式（32B/64B/128B）改变 shared 的物理布局，目的是让消费者按行/列读时落在不同 bank。它和 Ch 7 的 padding 是同一类手段：不是减少数据，而是改变地址映射。

**cluster 的 multicast**。TMA multicast 让同一份数据一次写入多个 CTA 的 shared，减少 global 读；代价是 cluster 内的同步和 GPC 调度。它适合“多个 CTA 共享同一块权重/激活”的 GEMM 和 attention。

**CUTLASS/CuTe 的抽象**。CUTLASS 3.x 把 tile、pipeline、cluster、warp specialization 封装成 policy；CuTe 用 layout 代数描述 shared/register 的映射。读它们的目的是理解“这些旋钮怎么组合”，不是背 API。

**低精度的数值边界**。FP8/FP4 的峰值很高，但缩放因子、累加精度和溢出会改变结果。新特性放松的是“数据宽度/累加器位置”，不放松数值正确性的要求；Ch 8 的误差分析仍然适用。

---

## 动手练习

1. **静态对比 `cp.async` 的 stage 数**：把 `cp_async_sm80.cu` 改成 1/2/3 级流水线（用不同的 `wait_group`），分别编译到 sm_80 PTX，数 `cp.async`、`commit_group`、`wait_group` 的出现次数，并解释 shared 预算怎么变。
2. **手算 sm_80 tile 的 occupancy**：对 128×128 CTA、256 threads、64 KiB shared、每线程约 100 个寄存器，算 A100（164 KiB shared/SM、64K 寄存器/SM）上能放几个 CTA；再算 shared 改成 96 KiB 时的变化。
3. **改 TMA 例子为 3D**：把 `tma_sm90.cu` 的 2D 描述符改成 3D，编译到 sm_90 PTX，确认 `cp.async.bulk.tensor.3d` 出现；说明坐标和 box 大小怎么对应到 Ch 4 的三维 grid。
4. **设计一个 cluster GEMM**：两个 CTA 组成 cluster，共享 B tile。画出 A/B 的 global 读次数、TMA multicast 的路径、DSMEM 的访问点，并估算 global 流量相对单 CTA 版本减少多少。
5. **如果你能访问 sm_80/90**：把 Ch 6 的 tiled GEMM 改成 `cp.async` 双缓冲版本，测 N=1024/4096 的 GFLOP/s；再用 `ncu` 看 shared/L1 的流量。记录“静态推演”和“实测”的差距。

<details>
<summary>练习 2 的参考方向（先自己算，再展开）</summary>

64 KiB shared 时，164 KiB/SM 最多放 2 个 CTA（128 KiB），但还要看每 SM 的 shared 上限是否被 carveout 限制；寄存器 100×256=25.6K/CTA，两个 CTA 51.2K < 64K，寄存器不是瓶颈。shared 改成 96 KiB 后，164/96 = 1 个 CTA，occupancy 直接减半。结论：大 tile 的 shared 预算往往比寄存器更早成为硬约束。

</details>

---

## 本章重点整理

- `cp.async` 放松“global→shared 必须经过寄存器”，用 `LDGSTS` 直达；它不减少字节，只隐藏延迟、省寄存器。
- TMA 放松“每线程算地址”，用 tensor map + mbarrier 让一个线程提交多维 tile；SASS 是 `UTMALDG.2D`。
- cluster/DSMEM 放松“shared 私有”，同 cluster 的 block 可互读 shared；PTX 有 `.reqnctapercluster`、`barrier.cluster`、`mapa`。
- warp specialization 放松“所有 warp 同角色”，producer/consumer 分工；收益依赖流水线深度和负载平衡。
- Blackwell 的 TMEM/2-SM MMA 把累加器移出寄存器、把 MMA 扩展到两个 SM；本机 CUDA 12.4 最高 sm_90，只能 guided 推演。
- 静态证据：sm_80 的 `cp.async` → `LDGSTS`，TF32 MMA → `HMMA.1688.F32.TF32`；sm_90 的 TMA → `UTMALDG.2D`。
- sm_61 编译 `cp.async` 会在 ptxas 阶段报 `requires .target sm_80 or higher`。
- tile 推演：sm_80 的 128×128 + 64 KiB shared 双缓冲；sm_90 的 cluster 256×128 + TMA multicast + warp specialization；Blackwell 的 256×256 + TMEM。

## 自我检核

- [ ] 能用自己的话说明 `cp.async` 绕过的是什么、没有绕过的是什么。
- [ ] 能画出 `cp.async` 的 `commit_group`/`wait_group` 双缓冲时序，并解释 `wait_group 1` 的含义。
- [ ] 能说明 TMA 相比 `cp.async` 少算了哪些地址、多了哪些同步。
- [ ] 能解释 cluster/DSMEM 让 shared 的作用域发生了什么变化，以及它对 occupancy 的新约束。
- [ ] 能说出 warp specialization 中 producer 和 consumer 各自负责什么，为什么小 kernel 不适合。
- [ ] 能把 `cp.async`、TMA、cluster、TMEM 分别映射到 Ch 6 的 tiling 或 Ch 7 的 occupancy。
- [ ] 能手算 128×128 tile、64 KiB shared 在 164 KiB/SM 上的 CTA 数量。
- [ ] 能解释为什么“新架构”没有让 roofline 和复用分析过时。

## 延伸阅读

- **PMPP 4th ed., Chapter 22 “Advanced Practices and Future Evolution”**
  - 读什么：22.1–22.5，异步拷贝、TMA、cluster、warp specialization 与未来方向的教材叙述。
  - 学到什么：本章机制的原始框架；原书对“放松了哪条约束”的讨论更系统。
  - 前提：读完 Ch 6–7，理解 tiling 与 occupancy。
- **CUDA C++ Programming Guide 12.4，“Asynchronous Data Copies”“TMA”“Thread Block Clusters”**
  - 读什么：`cuda::memcpy_async`、pipeline、`cp.async.bulk.tensor`、cluster launch 与 DSMEM 的官方语义。
  - 学到什么：API 与 PTX 的精确边界；本章静态例子的规范来源。
  - 前提：能写基本 CUDA kernel；有 sm_80/90 硬件更好。
- **NVIDIA H100 Tensor Core GPU Architecture Whitepaper**
  - 读什么：TMA、thread block cluster、DSMEM、warp specialization 的架构动机。
  - 学到什么：这些特性为什么在 Hopper 上一起出现；硬件块图与本章的“四面墙”对应。
  - 前提：读完本章；不需要 H100 硬件。
- **NVIDIA Blackwell Architecture Technical Brief**
  - 读什么：第五代 Tensor Core、TMEM、2-SM MMA、FP4/FP6、NVLink 5。
  - 学到什么：Blackwell 把哪些约束继续外推；本章 guided 推演的官方依据。
  - 前提：读完本章；注意文档的营销数字不能直接当 kernel 性能。
- **CUTLASS 3.x Documentation（GEMM / CuTe / Hopper kernels）**
  - 读什么：tile 分层、pipeline、cluster、warp specialization 的工程实现。
  - 学到什么：本章的“设计账”在成熟库里怎么落地；适合作为下一步的代码阅读材料。
  - 前提：熟悉模板与 GEMM；先读本章和 Ch 6。

> 下一章把整门课收束成一组可迁移的判断：哪些并行模式会随硬件继续变快，哪些会被内存墙、控制流和规模限制。本章的五个机制，正好是那组判断的“变的部分”。

→ [Ch 26 结论与展望：什么会 scale，什么不会](./26-conclusion-outlook.md)
