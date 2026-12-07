# Ch 22 — Tensor Core 与现代 GPU：MMA、混合精度与 FlashAttention

> **目标**：理解 Tensor Core 不是“更快的 CUDA core”，而是一条把矩阵乘加压缩进专用流水线的指令族；能说清 `global → shared → register → tensor core` 四层数据流、WMMA 与 `mma.sync` 的关系、`ldmatrix`/`cp.async` 各自解决什么；能用低精度累加实验解释 FP16/BF16/FP8/FP4 的风险；能用 online softmax 的账本说明 FlashAttention 为什么是 IO-aware，而不是“少算了几次乘法”。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，640 FP32 lane，112.1 GB/s，1.86 TFLOP/s FP32，L2 1 MiB），CUDA 12.4.131。本机实验统一用 `nvcc -O3 -arch=sm_61 -lineinfo`；PTX 静态证据用 `nvcc -arch=sm_80 -ptx`。**本机没有 Tensor Core**：`sm_61` 上不能执行 WMMA/MMA，所有 TC 运行结果都标 **guided**；本章的 PTX 由 `nvcc -arch=sm_80 -ptx` 静态生成，只用于观察编译器输出，未在 GTX 1050 上运行。FMA attention 基线、低精度累加实验、S 大小拷贝带宽为本机实测。

---

## 为什么需要这个？

在 Volta 之前，GPU 做矩阵乘法的方式很直接：每个 CUDA core 一个 FMA，`C[i][j] += A[i][k] * B[k][j]`。tiling、register blocking、shared memory 能把访存压下来，但乘加本身仍然占满 FP32 lane。PMPP 前 18 章反复做的“提高算术强度”，到了深度学习时代遇到一个新问题：**矩阵乘法的 FLOP 需求增长得比 FP32 lane 快**。

2017 年 Volta 引入 Tensor Core（张量核心）。它不再让 32 个 lane 各自做标量 FMA，而是让一个 warp 发出一条矩阵乘加指令，由专用硬件在一次操作里完成一小块 `D = A × B + C`。这条路径的吞吐远高于 CUDA core，但代价是：

- 数据类型被限制在 FP16/BF16/TF32/FP8/FP4 等低精度格式；
- 操作数必须按特定布局切好，放在寄存器或 shared memory 的指定位置；
- 数据必须被及时喂进来，否则 Tensor Core 会空转。

所以现代 GPU 的性能故事不是“有了 Tensor Core 就快”，而是**矩阵单元、存储层次、数据格式、kernel 融合四件事一起设计**。FlashAttention 就是这条链上的典型：它没有减少注意力的渐进复杂度，却通过不物化 `N×N` 矩阵，把 HBM 流量从二次降到线性，让 Tensor Core 的算力有机会被用满。

这一章先建立数据流直觉，再看 Volta → Ampere → Hopper → Blackwell 的主线（Turing 作为过渡单列），最后用本机可跑的 FMA 版本把 attention 的 IO 账算清楚。TC 的执行细节标 guided，但**账本和风险是本机实测的**。

---

## 先建立直觉：一条指令算一小块矩阵

CUDA core 的模型是“一个线程一个标量”：

```
thread 0: c0 += a0 * b0
thread 1: c1 += a1 * b1
...
thread 31: c31 += a31 * b31
```

Tensor Core 的模型是“一个 warp 合作一小块矩阵”：

```
        A tile (16×16)          B tile (16×8)          C tile (16×8)
        ┌───────────────┐       ┌──────────┐           ┌──────────┐
        │               │       │          │           │          │
        │   16×16       │  ×    │  16×8    │     +     │  16×8    │
        │               │       │          │           │          │
        └───────────────┘       └──────────┘           └──────────┘
                 \                   |                     ^
                  \                  |                     |
                   +──── mma.sync ───+──── accumulate ─────+
```

一条 `mma.sync.aligned.m16n8k16` 让一个 warp 完成 `16×8×16` 的乘加：`A` 是 16×16，`B` 是 16×8，`C` 是 16×8。不同架构、不同数据格式的 shape 不同（`m16n8k8`、`m16n8k32`、`m64n256k16` 等），但模型一样：**warp 级、块状、累加**。

把镜头拉远，一次 GEMM 的数据流是四层：

```
global memory
   │  cp.async / TMA：大块搬入，绕过寄存器
   ▼
shared memory
   │  ldmatrix：按 MMA 需要的布局装入寄存器
   ▼
registers (fragments)
   │  mma.sync / wgmma / tcgen05.mma
   ▼
accumulators
   │  epilogue：加 bias、激活、写回
   ▼
global memory
```

四层里只有第三层是 Tensor Core 本身。前两层决定“喂得饱不饱”，第四层决定“算完能不能高效写回”。一个 TC kernel 慢，常见原因不在 MMA 指令，而在 shared memory 的 bank conflict、流水线没重叠、epilogue 写回不合并。

---

## Tensor Core 的演进：Volta → Ampere → Hopper → Blackwell

| 代际 | 代表架构（年份） | 代表指令/API | 新增能力 | 对写 kernel 的影响 |
|---|---|---|---|---|
| 1 | Volta V100（2017） | `wmma` / HMMA | FP16 输入、FP32 累加；warp 级 4×4×4 基本块 | 第一次把矩阵乘加变成 warp 指令；布局由 fragment 封装 |
| 2 | Turing（2018） | HMMA 变体 | FP16/INT8/INT4；更多 shape | 推理开始用低精度；但仍以 warp 为单位 |
| 3 | Ampere A100（2020） | `mma.sync`、`cp.async` | TF32、BF16、2:4 结构化稀疏；异步 global→shared | 需要自己管 fragment 布局、double buffer、稀疏元数据 |
| 4 | Hopper H100（2022） | `wgmma.mma_async`、TMA | FP8、warpgroup（128 线程）异步 MMA、thread block cluster/DSMEM | MMA 可以异步发射；数据搬运交给 TMA descriptor |
| 5 | Blackwell（2024） | `tcgen05.mma`、TMEM | FP4/NVFP4、block-scaled 格式、第二代 Transformer Engine | 累加器进 tensor memory；更低精度需要块级 scale |

这张表只列“代际特征”，不代表每个 SKU 都有全部能力。比如同样是 Ampere，消费级卡可能没有 2:4 稀疏加速；同样是 Hopper，不同型号的 FP8 吞吐也不同。写 kernel 前先查目标 GPU 的 compute capability 和官方支持矩阵，不要按“代际”猜。

这条主线的共同方向是**把更多工作从 CUDA core 移到专用单元，同时把数据搬运也专用化**：

- Volta 解决“有没有矩阵单元”；
- Ampere 解决“怎么把数据异步送进去、怎么支持更多格式”；
- Hopper 解决“一个 warp 不够，让 128 个线程的 warpgroup 一起发异步 MMA；搬运交给 TMA”；
- Blackwell 解决“FP4 这种极低精度怎么在块级 scale 下可用，以及累加器怎么不占寄存器”。

这也解释了一个常见误解：**Tensor Core 的峰值不是单个 kernel 能达到的吞吐**。峰值需要大矩阵、合适的 tile、足够的 occupancy、无 bank conflict 的 shared 布局、重叠的搬运与计算。少一个条件，实际吞吐就掉。

---

## 底层机制：从 GEMM 层次到 Tensor Core

### 四层数据流的账

设 GEMM 为 `C[M,N] = A[M,K] × B[K,N]`，tile 为 `BM×BN`，K 方向分块 `BK`。

一次输出 tile 的计算需要：

- 读 `A` 的 `BM×K` 和 `B` 的 `K×BN`；
- 做 `BM×BN×K` 次乘加；
- 写 `BM×BN` 个输出。

如果每个输出都直接从 global 读 A/B，流量是 `BM×BN×(K+K)`，复用为零。分块后，一个 `BM×BN` tile 的 A/B 只读一次，block 内所有输出共享；寄存器 blocking 再让每个线程复用自己那一小块的 A/B。算术强度从 `O(1)` 提到 `O(tile size)`。

```
global:   A[M,K]  B[K,N]          每个 tile 只读一次
            │         │
            ▼         ▼
shared:   As[BM,BK] Bs[BK,BN]      block 内复用
            │         │
            ▼         ▼
regs:     ar[TM,BK] br[BK,TN]      线程内复用
            │         │
            ▼         ▼
TC:       mma / wgmma               累加进 fragment
```

本机没有 TC，但可以用 CUDA core 的 tiled GEMM 看到“层次”本身的价值。课程基线（GPU 空闲、boost 1784 MHz）：

```
N=1024  naive                         18.96 ms   113.2 GFLOP/s
N=1024  TILE=32, 2×2/thread            3.55 ms   605.4 GFLOP/s  (5.34×)
N=1024  TILE=64, 4×4/thread            2.22 ms   970.0 GFLOP/s  (8.58×)
```

这 8.58× 全部来自数据复用和寄存器 blocking，一行 Tensor Core 指令都没用。TC 版本会把内层的 FMA 换成 `mma.sync`，但**四层数据流不变**；如果 shared 布局或流水线没做好，TC 版本的加速会远小于峰值比。

### WMMA：CUDA C++ 的 warp 级封装

WMMA（Warp Matrix Functions）是 CUDA C++ 对 Tensor Core 的高层封装。fragment 是不透明类型，不能假设它的元素按行主序排列；必须用 `load_matrix_sync` / `store_matrix_sync` 搬运。

```cuda
#include <mma.h>
using namespace nvcuda;

// guided: 需要 sm_70+；本机 sm_61 不能编译/运行
__global__ void wmma_f16(const half* A, const half* B, float* C) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);
  wmma::load_matrix_sync(a, A, 16);   // leading dimension = 16
  wmma::load_matrix_sync(b, B, 16);
  wmma::mma_sync(c, a, b, c);         // D = A*B + C
  wmma::store_matrix_sync(C, c, 16, wmma::mem_row_major);
}
```

三个细节：

1. `load_matrix_sync` 的 stride 是**元素个数**，不是字节数；A 行主序时 stride 是 K，B 列主序时也是 K。
2. fragment 的寄存器数量由 shape 和架构决定；`wmma::fragment` 不能跨 warp 共享。
3. `mma_sync` 是 warp 级同步操作，warp 内所有 lane 必须一起到达。

### 从 WMMA 到 PTX：编译器到底生成了什么

在 `sm_80` 上把上面的 WMMA kernel 编成 PTX：

```bash
nvcc -arch=sm_80 -ptx tc_ptx.cu -o tc_ptx.ptx
```

生成的文件里能看到（`tc_ptx.ptx`，本机静态生成，**guided：未在 sm_61 运行**）：

```ptx
.target sm_80
wmma.load.a.sync.aligned.row.m16n16k16.global.f16 {%r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9}, [%rd6], %r1;
wmma.load.b.sync.aligned.col.m16n16k16.global.f16 {%r10, %r11, %r12, %r13, %r14, %r15, %r16, %r17}, [%rd4], %r1;
wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%f2, %f3, %f4, %f5, %f6, %f7, %f8, %f9}, {%r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9}, {%r10, %r11, %r12, %r13, %r14, %r15, %r16, %r17}, {%f1, %f1, %f1, %f1, %f1, %f1, %f1, %f1};
wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%rd5], {%f2, %f3, %f4, %f5, %f6, %f7, %f8, %f9}, %r1;
```

注意这里是 `wmma.mma.sync`，不是 `mma.sync`。WMMA 是高层操作，编译器可以选择把它 lowering 成一条或多条 `mma.sync`/HMMA；我们这次静态编译保留了 `wmma.mma.sync` 形式。若直接写内联 PTX，能看到更底层的指令：

```ptx
// 16×8×16, FP16 输入, FP32 累加
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1,%f2,%f3,%f4}, {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%f1,%f2,%f3,%f4};

// 16×8×8, TF32 输入, FP32 累加
mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%f1,%f2,%f3,%f4}, {%r1,%r2,%r3,%r4}, {%r5,%r6}, {%f1,%f2,%f3,%f4};
```

这两条指令的操作数都是寄存器：A 4 个 32-bit 寄存器、B 2 个、C/D 4 个。一个 warp 的 32 个 lane 各持有 fragment 的一部分，具体映射由指令 shape 决定。**不要拿 PTX 当稳定 ABI**：不同 CUDA 版本、不同架构、不同 shape 的 lowering 都可能变；要 portable 就用 WMMA 或 CUTLASS，不要手写死寄存器映射。

### `ldmatrix`：把 shared tile 装进 fragment

`ldmatrix.sync.aligned.m8n8.x4.shared.b16` 从 shared memory 一次装入 4 个 8×8 的 16-bit 矩阵（合起来 16×16），并直接排成 MMA 需要的寄存器布局：

```ptx
ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r9,%r10,%r11,%r12}, [%r13];
```

它解决两个问题：

- **指令数**：不用每个 lane 自己算地址、发 4 次 `ld.shared`；
- **布局**：MMA 的 fragment 不是简单的行主序，`ldmatrix` 负责把 shared 里的行/列块映射到正确的 lane。

`ldmatrix` 有 `.trans` 变体用于转置。B 矩阵常常需要列主序，如果 shared 里存的是行主序，可以用 `.trans` 或在搬运时转置。代价是 shared memory 的 bank conflict：32 个 lane 同时读 8×8 tile 的不同行，如果 stride 没做 padding/swizzle，就会撞 bank。

### `cp.async`：绕过寄存器的 global→shared 拷贝

普通 `ld.global` + `st.shared` 要经过寄存器，占用寄存器带宽，还会让 load 和 compute 串行。`cp.async` 直接把 global 的 4/8/16 字节拷到 shared：

```ptx
cp.async.ca.shared.global [%r1], [%rd2], 16;   // 16 B per thread
cp.async.commit_group;                          // 把已发出的拷贝归为一组
cp.async.wait_group 0;                          // 等第 0 组完成
bar.sync 0;                                     // 再同步整个 block
```

`commit_group` / `wait_group` 是流水线的基础。典型的多 stage 循环：

```
stage 0: cp.async tile k+2  ──┐
stage 1: ldmatrix tile k+1  ──┼── 与 mma tile k 重叠
stage 2: mma tile k         ──┘
```

如果没有 `wait_group` 就读 shared，读到的是旧数据；如果 `wait_group` 等得太狠，流水线又退化成串行。stage 数、每 stage 的 shared 大小、`cp.async` 的字节数要一起调。

Hopper 把这件事更进一步：TMA（Tensor Memory Accelerator）用 descriptor 做多维 bulk copy，一条指令搬一个 tile，不需要每个线程算地址；Blackwell 的 `tcgen05` 则把累加器放进 tensor memory（TMEM），减少寄存器压力。这些都需要 sm_90+/sm_100 硬件，本机只能读文档和 PTX。

---

## 混合精度：格式、累加与风险

Tensor Core 的吞吐来自低精度输入，但**输入精度和累加精度是两件事**。常见组合是“FP16/BF16 输入 + FP32 累加”，而不是“FP16 输入 + FP16 累加”。

| 格式 | 符号/指数/尾数 | 相对精度（约） | 动态范围 | 典型角色 | 主要风险 |
|---|---|---|---:|---|---|
| FP32 | 1/8/23 | `2^-24 ≈ 6e-8` | 很大 | 累加、参考值 | 带宽/算力成本高 |
| TF32 | 1/8/10 | `2^-11 ≈ 5e-4` | 与 FP32 同 | Ampere 上的 FP32 替代输入 | 尾数只有 10 位，不能当精确 FP32 |
| FP16 | 1/5/10 | `2^-11 ≈ 5e-4` | 最大 65504 | 推理/训练输入 | 溢出、下溢、累加误差 |
| BF16 | 1/8/7 | `2^-8 ≈ 4e-3` | 与 FP32 同 | 大模型训练输入 | 尾数短，累加误差更大 |
| FP8 E4M3 | 1/4/3 | `2^-4 ≈ 6e-2` | 最大约 448 | 推理/训练中的激活/权重 | 必须 scaling，离群值敏感 |
| FP8 E5M2 | 1/5/2 | `2^-3 ≈ 1e-1` | 最大约 57344 | 梯度、需要更大范围 | 精度更低 |
| FP4 E2M1 | 1/2/1 | `2^-2 ≈ 0.25` | 很小 | 权重/激活的块级量化 | 必须 block scale + 校准 |

“相对精度”是按尾数位数估的上界，不是实际误差；实际误差还取决于数值分布、累加顺序和 scale。FP8/FP4 的关键不是格式本身，而是**scale 怎么选、离群值怎么处理、累加用什么精度**。Blackwell 的 NVFP4/MXFP4 用块级 scale（例如每 16 或 32 个元素一个指数）来扩展动态范围；没有 scale 的裸 FP4 在真实模型上通常不可用。

### 本机实验：累加精度比存储精度更致命

在 `sm_61` 上不需要 Tensor Core 也能演示风险：构造 4096 个 `2^-12` 的项，精确和是 1.0；分别用 FP32、FP16 存储+FP16 累加、FP16 乘+FP16 累加、BF16 舍入+BF16 累加。

```cuda
// 核心：每项 2^-12，累加 4096 次
float p = x[k] * y[k];
s32 += p;                                      // FP32 累加
s16 = __hadd(s16, __float2half(p));            // FP16 存储 + FP16 累加
sbf = bf16_round(sbf + bf16_round(p));         // BF16 舍入 + BF16 累加
```

本机实测（`/tmp/pmpp-lab/ch22/precision.cu`）：

```
dot length=4096 exact=1.000000000
  fp32 accumulate      : 1.000000000  rel.err=0.000e+00
  fp16 store + fp16 acc: 0.500000000  rel.err=5.000e-01
  fp16 mul  + fp16 acc : 0.500000000  rel.err=5.000e-01
  bf16 round + bf16 acc: 0.125000000  rel.err=8.750e-01
```

为什么 FP16 累加停在 0.5？当累加器到 0.5 附近，FP16 的 ulp 约为 `2^-11 ≈ 4.9e-4`，而每项是 `2.44e-4`，小于半个 ulp，连续加法被舍入掉。BF16 的尾数更短，停在 0.125。这个实验没有用 Tensor Core，也不代表 TC 的累加器行为；BF16 舍入用的是 round-half-up 近似，不是严格的 RNE，所以数字只用于说明趋势。它只说明一件事：**低精度存储可以接受，低精度累加通常不可接受**。

生产做法：

- 输入用 FP16/BF16/FP8，累加用 FP32（或厂商指定的更高精度累加器）；
- 训练时用 loss scaling 防止 FP16 梯度下溢；
- FP8/FP4 需要 per-tensor/per-channel/block scale，并在校准集上检查离群值；
- 对 Softmax、LayerNorm、reduction 这类对累加敏感的算子，保持 FP32；
- 每次换格式都做数值对拍：最大绝对误差、相对误差、以及任务指标（accuracy/perplexity）三条线都要看。

---

## FlashAttention：IO-aware 与 online softmax

### 标准 attention 的 IO 问题

标准 attention：

```
S = Q K^T / sqrt(d)        // N×N
P = softmax(S, dim=-1)     // N×N
O = P V                    // N×d
```

如果按这个顺序写 kernel，`S` 和 `P` 都要落到 HBM。`N=4096` 时 `S` 是 `4096²×4 B = 64 MiB`；`N=32768` 时是 4 GiB。即使 GPU 有 80 GiB HBM，读写这些矩阵也要花掉大量带宽，而真正的计算只有 `O(N²d)`。

FlashAttention 的核心不是“近似”或“稀疏化”，而是**不物化 N×N 矩阵**：把 Q 分成块，沿 K/V 方向流式扫描，在寄存器/shared 里维护 softmax 的充分统计量，最后直接写出 O。

### online softmax 的递推

对一行 query，softmax 需要 `max` 和 `sum`。流式扫描时，最大值会变，之前算的 `exp` 不能直接用。在线算法维护 `(m, l, O)`：

```
m_new = max(m, s)
alpha = exp(m - m_new)
l     = l * alpha + exp(s - m_new)
O     = O * alpha + exp(s - m_new) * V
m     = m_new
```

`alpha` 把旧的 `l` 和 `O` 重新缩放，使它们相对于新的最大值仍然正确。扫描完所有 K/V 块后，`O = O / l` 就是精确的 softmax 输出。这个过程是**数学等价**的，不是近似。

```
for each Q block Q_i:
    m = -inf; l = 0; O = 0
    for each K/V block (K_j, V_j):
        S_ij = Q_i K_j^T
        m_new = max(m, rowmax(S_ij))
        P_ij = exp(S_ij - m_new)
        alpha = exp(m - m_new)
        l = l * alpha + rowsum(P_ij)
        O = O * alpha + P_ij V_j
        m = m_new
    O_i = O / l
```

### 本机 FMA 基线：物化 vs online

本机没有 TC，我们用 FMA 写两版 attention，规模 `N=1024/2048`、`d=64`：

- `materialized`：三个 kernel——算 `S`、行 softmax、`P V`；`S/P` 落在 global。
- `online`：一个 kernel，一个 warp 负责一行 query，沿 key 方向流式更新 `m/l/O`；不写 `S/P`。

online 内核的核心（完整文件 `/tmp/pmpp-lab/ch22/attention.cu`）：

```cuda
float q0 = Q[row*D + lane], q1 = Q[row*D + lane + 32];
float m = -INFINITY, l = 0.f, o0 = 0.f, o1 = 0.f;
for (int j = 0; j < N; ++j) {
  float p = q0 * K[j*D + lane] + q1 * K[j*D + lane + 32];
  for (int off = 16; off > 0; off >>= 1) p += __shfl_down_sync(0xffffffffu, p, off);
  float score = __shfl_sync(0xffffffffu, p, 0) * scale;
  float m_new = fmaxf(m, score);
  float alpha = 0.f, pj = 0.f;
  if (lane == 0) { alpha = expf(m - m_new); pj = expf(score - m_new); }
  alpha = __shfl_sync(0xffffffffu, alpha, 0);
  pj    = __shfl_sync(0xffffffffu, pj, 0);
  l  = l * alpha + pj;
  o0 = o0 * alpha + pj * V[j*D + lane];
  o1 = o1 * alpha + pj * V[j*D + lane + 32];
  m  = m_new;
}
O[row*D + lane] = o0 / l;
O[row*D + lane + 32] = o1 / l;
```

本机实测（`/tmp/pmpp-lab/ch22/attention.cu`，一次干净窗口）：

```
attention N=1024 d=64 scale=0.125000
  materialized: 10.418 ms  25.8 GFLOP/s  logical S/P traffic 64.0 MiB  eff 6.4 GB/s
  online softmax: 1.969 ms  136.3 GFLOP/s  ideal external traffic 1.0 MiB  eff 0.5 GB/s
  max |O_materialized - O_online| = 1.602e-07  OK
  speedup online/materialized = 5.29x

attention N=2048 d=64 scale=0.125000
  materialized: 26.832 ms  40.0 GFLOP/s  logical S/P traffic 256.0 MiB  eff 10.0 GB/s
  online softmax: 8.747 ms  122.8 GFLOP/s  ideal external traffic 2.0 MiB  eff 0.2 GB/s
  max |O_materialized - O_online| = 1.471e-07  OK
  speedup online/materialized = 3.07x
```

连续跑 3 次的波动范围：N=1024 materialized 8.1–10.9 ms、online 1.97–2.16 ms；N=2048 materialized 23.2–26.8 ms、online 7.4–8.7 ms。绝对时间随 boost/并发变化，**趋势**是 online 少 3–5×。表里的 `eff` 是把逻辑流量除以实际时间，不是 DRAM 带宽计数器；online 的 0.2–0.5 GB/s 恰好说明时间主要花在计算，而不是外部 HBM。

正确性：`compute-sanitizer --tool memcheck ./attention` 报 `ERROR SUMMARY: 0 errors`；两版输出的最大差 1.6e-7。

### 这个 3–5× 是 IO 省出来的吗？

不是全部。本机测了 S 大小的拷贝带宽：

```
N=1024 S=4.0 MiB  copy(read+write)=0.091 ms 92.0 GB/s
N=2048 S=16.0 MiB copy(read+write)=0.358 ms 93.6 GB/s
```

N=2048 时 `S/P` 逻辑流量 256 MiB；按 93.6 GB/s 算，纯拷贝约 `256/93.6 ≈ 2.7 ms`。但 materialized 实测 26.8 ms，说明在这个 FMA 版本里，**点积、exp、三次 kernel 往返**才是主成本，HBM 流量只占一小部分。online 版省掉了 S/P 的 global 往返和两次 kernel launch，所以快 3×；这不是“FlashAttention 在 GTX 1050 上只靠 IO 就能快 8×”的证据。

真正让 FlashAttention 价值变大的，是 Tensor Core 把矩阵乘加做得极快之后：计算时间下降，`S/P` 的 HBM 流量占比上升，IO 成为瓶颈。那时“不物化 N×N”才从“省一点”变成“决定能不能跑”。所以：

- 在小 GPU、FMA 路径上，online softmax 的收益主要来自融合和少写 global；
- 在 A100/H100 上，TC 让 `QK^T` 和 `PV` 变快，IO-aware 的收益才接近论文里的量级；
- 不要把本机的 3–5× 外推到 TC GPU，也不要把论文的 2–4× 当成所有规模的定值。

FlashAttention 的三个版本可以这样记：

| 版本 | 关键变化 | 解决的问题 |
|---|---|---|
| FlashAttention 1（2022） | tiling + online softmax + 反向重计算 | 不物化 N×N，HBM 流量从 O(N²) 降到 O(N) |
| FlashAttention-2（2023） | 更好的 work partitioning、减少非 matmul FLOP、并行化 | GPU 利用率、warp 空闲、序列长度方向的负载 |
| FlashAttention-3（2024） | Hopper WGMMA/TMA 异步、FP8 | 让 MMA 与 softmax 重叠，逼近 Hopper 峰值 |

---

## 对比与取舍

| 方案 | 是否物化 S/P | HBM 流量（数量级） | 计算 | 本机 FMA 时间 | 适用 |
|---|---|---:|---|---:|---|
| naive attention | 是 | `O(N²)` 读写多次 | `O(N²d)` | 26.8 ms（N=2048） | 教学、极小 N |
| online softmax（FMA） | 否 | `O(N²d)` 的理论下界附近 | `O(N²d)` + exp | 8.7 ms（N=2048） | 无 TC、带宽/融合受限 |
| TC + FlashAttention | 否 | `O(N²d)` 分块流式 | TC 做 QK/PV | guided，本机无 TC | A100/H100/Blackwell |
| 稀疏/近似 attention | 可能 | 更低 | 更低 | 不适用 | 长序列、可接受近似 |

三个取舍点：

1. **精度 vs 吞吐**：FP16/BF16 输入 + FP32 累加是默认；FP8/FP4 需要 scaling 和校准，收益要拿任务指标换。
2. **融合 vs 可维护性**：online softmax 把 softmax、QK、PV 融进一个 kernel，少了 global 往返，但调试、边界处理、反向传播都更复杂。
3. **专用指令 vs 可移植性**：WMMA/CUTLASS 可移植；内联 `mma.sync` 能榨性能但绑定架构；`wgmma`/`tcgen05` 再快也只能在对应硬件跑。

---

## 踩雷集锦

### 1. “有 Tensor Core 就一定快”

**错误直觉**：把 GEMM 换成 WMMA，性能自然翻几倍。

**正确认识**：TC 需要合适的 shape、布局、occupancy 和流水线。小矩阵（比如 `16×16`）、memory-bound 的 kernel、fragment 布局错、shared bank conflict，都会让 TC 利用率很低。本机 `sm_61` 根本没有 TC；在 sm_80+ 上，也要先确认 dtype 和 shape 被支持。用“峰值 TFLOPS × 利用率”做预算，不要用峰值当预期。

### 2. “fragment 就是一块行主序数组，可以直接下标访问”

**错误直觉**：`wmma::fragment` 的 `x[i]` 就是第 i 个元素，按行排。

**正确认识**：fragment 的寄存器映射由架构和 shape 决定，是不透明布局。读写必须走 `load_matrix_sync` / `store_matrix_sync`；跨 lane 的 element mapping 不是 API 契约。直接按 `x[i]` 拼矩阵，在小例子上可能碰巧对，换架构就错。

### 3. “FP16 存储和 FP16 累加是一回事”

**错误直觉**：输入是 FP16，累加器也用 FP16，省寄存器还更快。

**正确认识**：存储精度决定“每个数能表示多细”，累加精度决定“加很多次之后还剩多少有效位”。本机实验里 4096 个 `2^-12` 相加，FP16 累加得到 0.5、BF16 得到 0.125，FP32 得到 1.0。Tensor Core 通常提供 FP32 累加器；不要把“输入低精度”误当成“累加也低精度”。

### 4. “`ldmatrix` 只是少发几条 load，随便怎么排都行”

**错误直觉**：shared 里按行存，`ldmatrix` 一读就完事。

**正确认识**：`ldmatrix` 要求 8×8 tile 的地址和 lane 映射匹配；B 矩阵常需 `.trans`。shared 的 stride 不 padding/swizzle 会 bank conflict，`ldmatrix` 再快也被拖慢。先画 lane→bank 的映射，再决定 shared 布局。

### 5. “`cp.async` 发出去就开始算了”

**错误直觉**：`cp.async` 是异步的，发完直接读 shared。

**正确认识**：必须 `commit_group` 后用 `wait_group` 等对应组完成，再 `__syncthreads()`。少一个 wait 就读到旧数据；wait 太早则流水线退化。多 stage 时，stage 的 shared buffer 不能复用得太早。

### 6. “FlashAttention 就是把 softmax 改成 online，计算量没变所以不会更快”

**错误直觉**：FLOP 一样，性能应该一样。

**正确认识**：FlashAttention 的收益是 IO，不是 FLOP。它不物化 `N×N` 的 S/P，减少 HBM 读写；反向还要重计算。FLOP 一样甚至略多，但 memory traffic 从 `O(N²)` 降到 `O(N)` 量级。判断是否值得，要看 roofline 上落在哪一侧，不是只看乘法次数。

### 7. “TF32 和 FP16 都是 10 位尾数，可以互换”

**错误直觉**：两者精度一样，随便选。

**正确认识**：TF32 是 8 位指数 + 10 位尾数，动态范围和 FP32 一样；FP16 是 5 位指数，最大 65504，容易溢出/下溢。TF32 适合替代 FP32 输入做 GEMM；FP16 适合范围可控的推理/训练。选格式先看数值范围，再看尾数。

---

## 进阶：再往深一层

1. **`wgmma` 与 warpgroup**：Hopper 的 `wgmma.mma_async` 让 128 个线程的 warpgroup 共同发一条异步 MMA，操作数可以来自 shared memory，累加器在寄存器。它把“搬 operand”和“发 MMA”解耦，配合 TMA 做多 stage 流水线。读 PTX ISA 的 `wgmma` 章节，重点看 `wgmma.fence`、`commit_group`、`wait_group` 的同步语义。
2. **TMA 与 descriptor**：TMA 用 tensor map 描述多维布局，一条 `cp.async.bulk.tensor` 搬一个 tile。它把地址计算从每个线程移到专用单元，适合大 tile 和复杂 swizzle。CUDA 的 `cuda::memcpy_async` / CUTLASS 的 TMA 封装可以先上手。
3. **Blackwell 的 `tcgen05` 与 TMEM**：累加器放进 tensor memory，减少寄存器压力，支持更大 tile 和 FP4。读 PTX ISA 的 `tcgen05` 章节，注意它是 sm_100 家族指令，和 `mma.sync` 不是一条路径。
4. **2:4 结构化稀疏**：Ampere 起支持每 4 个元素保留 2 个的稀疏 MMA，需要 metadata 和 compress 后的 operand。它能把理论吞吐翻倍，但要求权重真的满足 2:4 模式；非结构化稀疏不能直接用。
5. **Block-scaled 低精度**：MXFP8/MXFP4/NVFP4 用块级 scale 扩展动态范围。实现时要管 scale 的布局、舍入、以及 scale 本身的精度；不是把 FP32 强转成 FP4 就结束。

---

## 动手练习

1. 用 `nvcc -arch=sm_80 -ptx` 编译本章的 `tc_ptx.cu`，把 `wmma.mma.sync` 和 `mma.sync` 的行号找出来；解释为什么 WMMA 没有直接生成 `mma.sync`。这是静态观察，不要试图在 sm_61 上运行。
2. 把 online attention 的 K/V 读取改成 shared tile：每个 block 先 `cp.async` 一个 `K/V` tile，再让 4 个 warp 共用。测 N=1024/2048 的时间，和本章的 global 版本比较；解释 shared tile 在 5 个 SM 上是否划算。
3. 修改 `precision.cu` 的项数和每项大小（比如 `2^-10`、`2^-14`），画出 FP16/BF16 累加误差随项数变化的曲线；找出 FP16 累加“完全停住”的临界点。
4. 写一个 `TILE=32` 的 FP32 GEMM，把内层 FMA 保留；再写一个注释版，说明若把内层换成 `mma.sync.m16n8k16`，A/B fragment 该怎么从 shared 装入。第二个版本不需要在本机运行。
5. 用 `compute-sanitizer --tool memcheck` 跑 `attention`，确认 online kernel 没有越界；再故意把 `row >= N` 的提前返回删掉，看越界是否被抓住（小 N）。
6. 如果你有 sm_80+ 的机器：跑一个 `16×16×16` 的 WMMA 例子，和 CPU 对拍；再把 `N` 从 16 增到 4096，记录 TC 利用率随规模的变化。没有硬件就只做 PTX 静态分析。

---

## 本章重点整理

- Tensor Core 是 warp 级矩阵乘加单元，不是“更快的 CUDA core”；它把 `D=A×B+C` 做成专用指令，但要求低精度输入、特定 fragment 布局和持续的数据供给。
- 四层数据流：global → shared（`cp.async`/TMA）→ register（`ldmatrix`）→ tensor core（`mma`/`wgmma`/`tcgen05`）→ epilogue。
- WMMA 是高层 C++ 封装；PTX 里的 `wmma.mma.sync` 和 `mma.sync` 是不同层级的表示，不要把手写 PTX 当稳定 ABI。
- `ldmatrix` 解决 fragment 布局和 shared 装载；`cp.async` 解决绕过寄存器的异步拷贝；两者配合多 stage 流水线才能喂饱 TC。
- 混合精度的关键在累加：FP16 输入 + FP32 累加是常态；FP16/BF16 累加会严重丢精度。本机 4096 项实验：FP32 误差 0，FP16 50%，BF16 87.5%。
- TF32/BF16/FP8/FP4 的取舍是范围、尾数、scale 和校准；FP4 没有 block scale 基本不可用。
- FlashAttention 的收益是 IO-aware：不物化 `N×N`，用 online softmax 流式更新 `m/l/O`；FLOP 不变甚至略多，HBM 流量大幅下降。
- 本机 FMA attention 的 3–5× 主要来自融合和少写 global，不是 TC 性能；不要把本机数字外推到 A100/H100。
- `sm_61` 没有 Tensor Core；本章所有 TC 执行都标 guided，PTX 只是静态编译证据。

---

## 自我检核

- [ ] 能不看笔记画出 `global → shared → register → tensor core → epilogue` 的四层数据流，并说出每层用什么指令/硬件。
- [ ] 能解释 WMMA 的 fragment 为什么不能直接下标访问，以及 `load_matrix_sync` 的 stride 单位。
- [ ] 能说出 `ldmatrix` 和 `cp.async` 各自解决什么问题，以及少一次 `wait_group` 会发生什么。
- [ ] 能解释 FP16 存储 + FP32 累加与 FP16 存储 + FP16 累加的区别，并用本章的 4096 项实验说明误差来源。
- [ ] 能写出 online softmax 的 `m/l/O` 递推，并说明 `alpha` 的作用。
- [ ] 能用 HBM 流量和 roofline 解释：为什么 FlashAttention 在 TC GPU 上收益更大，而在本机 FMA 路径上收益主要来自融合。
- [ ] 能说出至少三个 Tensor Core kernel 的性能陷阱，以及怎么用 PTX/计时/对拍去验证。
- [ ] 知道 `sm_61` 不能运行本章的 TC 代码，能区分“静态 PTX 证据”和“实测性能”。

## 延伸阅读

- **PMPP 4th ed., Chapter 16 “Deep Learning”**
  - 读什么：16.1–16.5 节，卷积、GEMM、cuDNN 与深度学习算子的 GPU 映射。
  - 学到什么：本章的 GEMM 层次和 tiling 是从这里长出来的；先看没有 TC 时代怎么优化，再看 TC 改了什么。
  - 前提：读完本课 Ch 9（卷积）与 Ch 17（稀疏矩阵）的 tiling/带宽账。
- **CUDA C++ Programming Guide, “Warp Matrix Functions” 与 “Asynchronous Data Copies”**
  - 读什么：WMMA 的 fragment、`load_matrix_sync`/`mma_sync` 的 shape 与 layout 要求；`cp.async` 的 commit/wait 语义。
  - 学到什么：官方 API 的边界条件；本章的 guided 代码就是按这两节写的。
  - 前提：能写基本 CUDA kernel，理解 warp 与 shared memory。
- **Dao et al., “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness”** — NeurIPS 2022（arXiv:2205.14135）
  - 读什么：第 3 节的 IO-aware 分析、online softmax、tiling；第 4 节的实验。
  - 学到什么：为什么“不物化 N×N”能把 HBM 流量降下来；本章的 `m/l/O` 递推就是论文 Algorithm 1。
  - 前提：知道 attention 的 `QK^T/softmax/PV` 三步，读过本课 Ch 12 的 reduction。
- **Dao, “FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning”** — 2023（arXiv:2307.08691）
  - 读什么：第 2–3 节的 work partitioning、非 matmul FLOP 削减、序列长度方向的并行。
  - 学到什么：为什么 FlashAttention 1 在真实 GPU 上仍有空闲；2 版怎么把 occupancy 和负载均衡做好。
  - 前提：读完 FlashAttention 1，理解 warp/block 的调度。
- **Micikevicius et al., “Mixed Precision Training”** — ICLR 2018（arXiv:1710.03740）
  - 读什么：FP16 训练的主权重副本、loss scaling、FP32 累加。
  - 学到什么：本章“低精度存储 + 高精度累加”的原始工程依据；为什么 FP16 累加会毁掉训练。
  - 前提：基本的浮点表示与反向传播。

> Tensor Core 把矩阵乘加压进专用流水线，FlashAttention 把 attention 的 IO 压到线性；两者合起来，才是现代 GPU 上大模型 kernel 的主线。下一部分把 conv、SpMV、BFS 三个“非深度学习”的应用拼成一个练习，检查你是否真的能把 tiling、CSR 和 frontier 的账算清楚。

→ [练习 C：卷积、SpMV 与 BFS](./practice-c-applications.md)
