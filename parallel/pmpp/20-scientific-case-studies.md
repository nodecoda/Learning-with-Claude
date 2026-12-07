# Ch 20 — 科学计算案例：MRI 重建与静电势

> **目标**：把两个真实科学计算问题拆回已学的模式：MRI 重建是 FFT + 逐点乘 + 迭代正则化，静电势是 stencil + 迭代求解；能算清一次 2D Jacobi 的字节账与收敛代价，能用 DFT/cuFFT 对照说明 `O(N²)` 与 `O(N log N)` 的差距；能判断什么时候瓶颈从计算转到通信/收敛。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM / 640 FP32 lane / 112.1 GB/s / 1.86 TFLOP/s FP32 / shared 48 KiB per block / L2 1 MiB），CUDA 12.4.131。实验在 `/tmp/pmpp-lab/ch20`：`jacobi.cu`（2D/3D Jacobi、red-black GS、收敛表）与 `dft_fft.cu`（naive DFT vs cuFFT）。编译命令 `nvcc -O3 -arch=sm_61 -lineinfo`，DFT 实验链接 `-lcufft`。文内数字为本机实测，取 GPU 预热后的计时；冷启动首轮可能偏慢。MRI 的完整重建是 guided，只有 FFT 计算量对照是跑过的。

---

## 为什么需要这个？

科学计算是 GPU 最早的战场之一。它的 workload 有几个共同特征：

- **规则网格**：PDE、图像、场模拟，数据落在 `H×W` 或 `N³` 的格点上，邻居关系固定。
- **浮点密集**：每个格点做几次到几十次乘加，精度要求高，FP64 常见。
- **迭代到收敛**：很多问题没有闭式解，只能反复扫网格，直到残差足够小。
- **通信与全局约束**：多 GPU 要换 halo，迭代要算全局残差，收敛慢会把并行收益吃掉。

这些特征和前面章节的模式一一对应：stencil（Ch 10）、reduction（Ch 12）、FFT（本章）、稀疏矩阵/迭代求解（Ch 17）。PMPP 第 17、18 章用 MRI 和静电势把“模式如何落到真实问题”讲了一遍；这一章沿着两条线走：

```
MRI:       k-space 采样 ──► FFT/IFFT ──► 图像 ──► 正则化迭代
           计算映射：FFT + 逐点乘 + stencil(TV) + reduction

静电势:    网格 + 边界 ──► Jacobi/Gauss-Seidel ──► 收敛的 φ
           计算映射：stencil + reduction(残差) + halo 交换
```

两条线的共同问题不是“怎么把一个 kernel 写快”，而是“整个迭代循环的哪一段主导时间”。一个 stencil kernel 很快，但如果要跑一百万次才收敛，真正的优化对象是收敛速度，不是单次 kernel。

---

## 先建立直觉：两个看不见的场

MRI 不直接拍像素。扫描仪在频域（k-space）采样，图像和 k-space 是一对傅里叶变换：

```
     object ρ(r)                         k-space S(k)
   ┌──────────────┐     Fourier      ┌──────────────┐
   │  人体切片     │  ───────────►    │ 低频在中心    │
   │  质子密度     │                  │ 高频在边缘    │
   └──────────────┘  ◄───────────    └──────────────┘
                         IFFT              ▲
                                          │ 扫描仪逐条采样
```

图里按显示习惯把零频放在中心；原始数组的零频在索引 0，重建前要用 `fftshift`/`ifftshift` 对齐。低频决定图像的大体形状和对比度，高频决定边缘和细节。加快扫描的常用办法是**少采一些 k-space 线**（undersampling）；少采之后直接做 IFFT，图像会出现混叠（aliasing），于是需要迭代重建和正则化把缺失的信息补回来。

静电势则是另一种直觉：一个带电区域放在导体/介质中，电势 `φ` 满足泊松方程。把空间离散成网格，每个格点的电势等于它上下左右邻居的平均值（加上源项）。从一个初始猜测出发，反复让每个格点“问邻居”，直到整个网格不再变化。

```
    固定边界 φ=0                  每次迭代：
    ┌─────────────────┐          φ[i][j] ← 0.25·(φ[i-1][j] + φ[i+1][j]
    │ ·  ·  ·  ·  ·  │                          + φ[i][j-1] + φ[i][j+1])
    │ ·  ·  ·  ·  ·  │
    │ ·  ·  ·  ·  ·  │          内部点并行更新；边界固定
    │ ·  ·  ·  ·  ·  │
    └─────────────────┘          直到 max|Δφ| < tolerance
```

这两个问题的共同点：**规则、局部、可并行；但收敛是全局的**。单次迭代只碰邻居，迭代次数却由整个网格的尺度和边界决定。

---

## 案例一：MRI 重建

### k-space 与 FFT

MRI 信号可以写成质子密度 `ρ(r)` 的傅里叶变换：

```
S(k) = ∫ ρ(r) · e^{-i2π k·r} dr
```

扫描仪采样的是 `S(k)` 的离散点；重建是逆变换 `ρ = IFFT(S)`。二维 FFT 可以分离成“先对每行做 1D FFT，再对每列做 1D FFT”：

```
k-space [H][W]
   │
   ├── 每行 1D FFT ──► 中间 [H][W]
   │
   └── 每列 1D FFT ──► 图像 [H][W]
```

计算量：`O(H·W·(log H + log W))`，而直接算二维 DFT 是 `O((H·W)²)`。按模型估算，这个比值在 256×256 时约 `8×10³`，在 1024×1024 时约 `10⁵`。

本机用 1D DFT 做对照：一个线程算一个频点 `X[k]`，遍历所有 `N` 个输入点，复数乘加：

```cuda
__global__ void dft_naive(const float2* x, float2* X, int N) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= N) return;
  float2 s = {0.f, 0.f};
  for (int n = 0; n < N; ++n) {
    double ang = -2.0 * M_PI * ((double)k * n) / N;
    float sn, cs;
    __sincosf((float)ang, &sn, &cs);      // fast SFU sin/cos
    float2 v = x[n];
    s.x += v.x * cs - v.y * sn;
    s.y += v.x * sn + v.y * cs;
  }
  X[k] = s;
}
```

和 cuFFT 的 `cufftExecC2C` 对照（本机实测）：

| N | naive DFT | cuFFT | 加速比 | DFT 模型复杂乘加 | FFT 模型蝶形 |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 7.91 ms / 17.0 GFLOP/s | 0.0042 ms | 约 1.9×10³ | 16.8 M | 24.6 K |
| 8,192 | 26.69 ms / 20.1 GFLOP/s | 0.0071 ms | 约 3.8×10³ | 67.1 M | 53.2 K |
| 16,384 | 101.75 ms / 21.1 GFLOP/s | 约 0.01 ms | 约 10⁴ | 268.4 M | 114.7 K |

naive DFT 的 GFLOP/s 只有 17–21，不是 GPU 不会算，而是每个频点做 `N` 次 `sin/cos`，SFU 吞吐和指令数把算术压死了。cuFFT 用 radix-2/4/8 的蝶形和 twiddle 复用，把 `O(N²)` 降到 `O(N log N)`；`N=16384` 时模型比值约 2341×，实测加速比更高，因为 naive 还多付了 `sin/cos` 的钱。cuFFT 的时间已经接近 kernel launch 与计时下限，绝对毫秒会随测量波动；看数量级，不要把它当成精确基准。

正确性：`N=4096` 时 `max |DFT - cuFFT| = 0.42`，信号幅度是 4096，相对误差约 `1e-4`。误差来自 `__sincosf` 的 fast-math 和 float 角度精度；教学对照够用，生产重建不会用 naive DFT。`compute-sanitizer --tool memcheck` 报 `0 errors`。

> **guided**：完整的 2D MRI 重建没有在本机跑。原因是没有真实的 k-space 数据和扫描轨迹，而且迭代重建需要多 coil 的 sensitivity map。下面讲清计算结构；能跑的只有上面的 1D DFT/FFT 对照。

### 零填充重建与混叠

如果 k-space 只采了一部分（比如只采中心 50% 的相位编码线），最简单的重建是“缺失的线补零，然后 IFFT”：

```
S_full[k] = { S_measured[k], k 在采样轨迹上
            { 0,              其他
ρ_zero = IFFT(S_full)
```

零填充不是“免费补信息”。缺失的高频会让图像模糊，缺失的低频/规则欠采样会让图像出现规则混叠（比如 parallel imaging 的 fold-over）。混叠的程度取决于采样模式：随机欠采样产生 incoherent artifact，适合压缩感知（compressed sensing）；规则欠采样产生 coherent aliasing，需要更 structure-aware 的方法。

### 迭代重建与正则化

迭代重建把“补缺失数据”写成一个优化问题：

```
minimize_S   || F S - y ||²  +  λ R(S)
             └────┬────┘        └─┬─┘
              数据保真项        正则项
```

- `F` 是傅里叶采样算子（FFT + 采样 mask）；
- `y` 是测到的 k-space；
- `R(S)` 是正则项，常见的有 Tikhonov（`||S||²`）、总变差（TV，`||∇S||₁`）、小波稀疏；
- `λ` 控制“相信数据”与“相信先验”的权衡。

最朴素的梯度下降：

```
S ← S - α · F^H (F S - y) - α · λ · ∇R(S)
```

每一次迭代要做：

1. `F S`：2D FFT；
2. 与 `y` 相减、乘采样 mask；
3. `F^H`：2D IFFT；
4. `∇R(S)`：TV 是 stencil（Ch 10），Tikhonov 是逐元素乘，小波是阈值；
5. 步长/残差：reduction（Ch 12）。

多 coil 的 SENSE 重建还要把 coil sensitivity 乘进去：`F` 变成“每个 coil 一个 FFT，再按 sensitivity 加权求和”。sensitivity map 的估计和 coil 组合可以写成 GEMM（Ch 6），形状是 `coil × pixel` 乘 `pixel × pixel` 或逐点乘。

计算映射表：

| 步骤 | 模式 | 本课对应 | 瓶颈 |
|---|---|---|---|
| `F S` / `F^H` | FFT | 本章 cuFFT | 带宽 + twiddle |
| coil sensitivity 组合 | GEMM/逐点乘 | Ch 6 | 形状、布局 |
| TV 正则 | stencil | Ch 10 | 带宽 |
| 残差/步长 | reduction | Ch 12 | 归约延迟 |
| 采样 mask | 逐元素 | — | 带宽 |

迭代次数通常是 10–50（取决于欠采样率和正则），每次 2 个 FFT 加若干逐元素/stencil。单次 FFT 在 GPU 上很快（本机 1D `N=16384` 约 0.01 ms，2D `512²` 未单独计时，但同量级），但如果每次迭代都要把中间结果写回 global、再启动下一个 kernel，kernel launch 和带宽会成为主项。生产实现会把 FFT、mask、sensitivity 组合融合成更少的 kernel，或者用 cuFFT 的 batched plan 一次处理多 coil/多 slice。

### 正则化的取舍

- **Tikhonov**：`λ||S||²`，线性、可闭式求解（`(F^H F + λI)S = F^H y`），但会过度平滑边缘。
- **TV**：`λ||∇S||₁`，保边缘，但优化是非线性的（需要 split Bregman / primal-dual），每次迭代多一个 stencil。
- **小波/学习型先验**：稀疏性更强，但实现复杂，超参数多。

`λ` 太大，图像过平滑、细节丢失；`λ` 太小，噪声和混叠被放大。这个取舍没有“正确值”，只能按任务（诊断、分割、定量）调。科学计算里的“正确性”往往不是逐位相等，而是“在容差内逼近物理量”；这也是为什么本章强调残差和收敛，而不是像 GEMM 那样追求 0 error。

---

## 案例二：静电势

### 方程与离散

泊松方程：

```
∇²φ = -ρ / ε₀
```

二维、均匀网格、步长 `h`，五点差分：

```
(φ[i-1][j] + φ[i+1][j] + φ[i][j-1] + φ[i][j+1] - 4φ[i][j]) / h² = -ρ[i][j]/ε₀
```

整理成 Jacobi 更新：

```
φ_new[i][j] = 0.25 · (φ[i-1][j] + φ[i+1][j] + φ[i][j-1] + φ[i][j+1] + h²ρ[i][j]/ε₀)
```

没有源项时，它就是“邻居平均”。边界可以是 Dirichlet（固定值）、Neumann（固定梯度）或周期；本章用 Dirichlet：左右边界 `φ=0/1`，上下边界线性插值，精确解是 `φ(x)=x/(W-1)`。

### Jacobi 与 Gauss-Seidel

- **Jacobi**：所有点用旧值 `φ` 算新值 `φ_new`，读写两个 buffer。天然并行，一次迭代一个 kernel。
- **Gauss-Seidel（GS）**：原地更新，用已经更新过的邻居。收敛更快（信息在一次扫描内从左到右传播），但串行依赖强，不能直接并行。
- **Red-black GS**：把网格按棋盘染成红黑两色，同色点互不依赖。先更新所有红点，再更新所有黑点；每次“迭代”是两个半扫描，可并行。

GPU 上 Jacobi 最容易写，red-black GS 是并行 GS 的常用替代。本章两个都实现并对照。

2D 的 GPU 映射：一个线程一个内部点，读 5 个邻居、写 1 个值。shared tile 版本把 `(BX+2)×(BY+2)` 的 tile 搬进来，halo 一圈；这和 Ch 10 的 5 点 stencil 是同一个 kernel，只是迭代很多次。

## 底层机制：一次 Jacobi 迭代的字节账

`1024×1024`、2000 次迭代、`cudaEvent` 计时，取平均：

```
naive 5-point :  0.1038 ms/iter  request 201.2 GB/s (20 B/pt)  DRAM-side 80.5 GB/s (8 B/pt)
shared tiled  :  0.1458 ms/iter  request  57.3 GB/s ( 8 B/pt)  DRAM-side 57.3 GB/s  speedup 0.71x
```

两个带宽数字要分开看：

- **request 字节**：naive 每个点发 4 次邻居读 + 1 次写，`20 B/pt`。`(1024-2)² × 20 B / 0.104 ms ≈ 201 GB/s`，超过 112.1 GB/s 的 DRAM 峰值，因为相邻线程的 4 个邻居读高度重叠，大部分被 L1/L2 接住。
- **DRAM 字节**：每个点最终对应一次 DRAM 读旧值、一次写新值，`8 B/pt`，`8.4 MB / 0.104 ms ≈ 80.5 GB/s`，是本机峰值的 72%。

shared tiled 反而慢 1.4×。原因和 [Ch 10 — Stencil](./10-stencil.md) 的 5 点结论一致：复用距离太短（只有 1 圈邻居），L1 已经能接住重复请求；shared 版本多付了 halo load、`__syncthreads()` 和阶段化延迟，收益抵不过成本。tiling 要到 25 点或更大的复用半径才开始赢。

3D 七点 stencil（`96³`，100 次迭代）：

```
naive 7-point :  0.1068 ms/iter  request 217.9 GB/s (28 B/pt)  DRAM-side 62.2 GB/s (8 B/pt)
```

3D 每个点读 6 个邻居 + 写 1 个，request `28 B/pt`；DRAM 侧仍然是 `8 B/pt`，`7.1 MB / 0.107 ms ≈ 62.2 GB/s`。3D 的 halo 是 3D 外壳，shared 用量增长快，本章不做 shared 版本；这个数字用来看“3D 的带宽效率比 2D 低”，因为 z 方向 stride 大、L1 命中率下降。`compute-sanitizer --tool memcheck ./jacobi quick` 报 `0 errors`。

## 收敛：Jacobi 的真正成本

单次迭代 0.104 ms 看起来很快，但 Jacobi 的收敛很慢。`N=128`、误差对精确解 `L∞`：

```
iter     0  L_inf err = 9.9213e-01
iter  4000  L_inf err = 2.4012e-01
iter  8000  L_inf err = 7.0095e-02
iter 12000  L_inf err = 2.0610e-02
iter 16000  L_inf err = 6.0614e-03
iter 20000  L_inf err = 1.7832e-03
```

每 4000 次迭代误差降约 3.4×，收敛因子接近 `1 - O(1/N²)`。网格变大，迭代次数按 `O(N²)` 增长。同样跑 2000 次，不同网格的误差：

| N | 2000 次后的 L∞ 误差 |
|---:|---:|
| 64 | 6.733e-02 |
| 128 | 4.489e-01 |
| 256 | 7.070e-01 |
| 512 | 8.363e-01 |
| 1024 | 9.104e-01 |

`N=1024` 跑 2000 次几乎没动（误差 0.91，初始 0.99）。这不是 kernel 慢，是算法需要约 `O(N²)` 次迭代；`1024²` 要降到 `1e-3` 可能需要百万次量级。**Jacobi 的并行性很好，但收敛性是它的硬伤。**

Red-black GS 的对照（`N=128`，2000 次）：

```
Jacobi  L_inf err = 4.489e-01
RBGS    L_inf err = 2.402e-01
```

RBGS 的误差大约等于 Jacobi 4000 次的结果。但 RBGS 的“一次迭代”是两个半扫描（红 + 黑），每个半扫描都要读一遍网格、写一遍；所以它的墙上时间并不比 Jacobi 少一半，甚至可能更多。**red-black 的价值是“把 GS 变成可并行”，不是“免费加速收敛”**。这个结果和很多教材的“GS 比 Jacobi 快 2 倍”不矛盾：那是按扫描次数算的；按 kernel 时间算，要乘上每个扫描的成本。

## 边界、残差与停止条件

实际代码不会用“和精确解的误差”做停止条件（精确解未知）。常用的是残差：

```
r = b - Aφ
||r|| / ||b|| < tolerance
```

或者简单看两次迭代的最大变化 `max|φ_new - φ| < tol`。后者便宜，但可能被缓慢的低频误差骗过；前者要做一次 SpMV/ stencil + reduction，成本更高但更可靠。

边界处理是最容易出错的地方：

- **Dirichlet**：边界值固定，不更新；kernel 只写内部点。
- **Neumann**：边界梯度固定，需要 ghost cell 或单边差分。
- **周期**：左右/上下相连，halo 要 wrap，不能用零填充。

本章的 Jacobi 只更新内部点，边界在初始化时设好、之后不动。如果 kernel 不小心写了边界，或者 shared tile 的 halo 用了零填充而边界不是零，解会收敛到错误的值。

## 为什么科学计算适合 GPU，什么时候不适合

适合的部分：

- 规则网格、局部邻居，线程间独立，GPU 的带宽和大量 lane 能吃满。
- 单次 stencil 的算术强度低（5 点约 0.6 FLOP/byte），正好是 GPU 带宽优势的场景。
- FFT、GEMM、SpMV 都有成熟的 GPU 库（cuFFT、cuBLAS、cuSPARSE）。

不适合/受限的部分：

- **收敛慢**：Jacobi 需要 `O(N²)` 次迭代，单次 kernel 再快也架不住次数多。算法层面的 multigrid、共轭梯度、预条件子比 kernel 优化更重要。
- **通信**：多 GPU 每次迭代要换 halo；如果计算/通信比低，互连会成为瓶颈。3D 的 surface-to-volume 比 2D 更差，halo 占比更高。
- **全局归约**：每次迭代算残差要做全网格 reduction + 同步；迭代几千次，同步开销累积。
- **FP64**：消费级 Pascal（GP107）的 FP64 吞吐是 FP32 的 1/32，本机的 1.86 TFLOP/s 是 FP32；双精度科学代码在这张卡上会慢一个数量级。数据中心卡（A100/H100）的 FP64 比例高得多，这是硬件定位差异，不是代码问题。
- **稀疏/不规则**：有限元、粒子、自适应网格，访存不规则，GPU 的优势会缩小（Ch 17/18）。

---

## 对比与取舍

| 方案 | 计算量 | 并行性 | 收敛/精度 | 本机结果 | 适用 |
|---|---|---|---|---|---|
| naive DFT | `O(N²)` | 高（每频点独立） | 参考级（浮点误差内） | 101.75 ms @ 16384 | 教学、极小的 N |
| cuFFT | `O(N log N)` | 高（库内优化） | 参考级 | 约 0.01 ms @ 16384 | 生产 FFT |
| Jacobi 2D | `O(N²)` 次迭代 | 高 | 慢 | 0.104 ms/iter @ 1024² | 简单、易并行 |
| RBGS 2D | 约 `O(N²)` 次半扫描 | 中（红黑两相） | 每次扫描略快 | 2000 次误差 0.240 | 需要 GS 收敛性时 |
| Multigrid | `O(N)` 总工作量，V-cycle 次数与网格无关 | 中（层次间依赖） | 快 | 未实现（guided） | 大规模 PDE |
| 3D Jacobi | `O(N³)` 点/次 | 高 | 慢 | 0.107 ms/iter @ 96³ | 3D 场模拟 |

MRI 的完整重建不在表里：它是 FFT + 迭代正则化的组合，单次迭代的成本由 FFT 和 stencil 决定，总时间由迭代次数和收敛速度决定。`guided` 的部分是“真实数据上的重建质量”，不是“计算结构”。

---

## 踩雷集锦

1. **shared tile 的 load 索引用 tile 宽度做 stride，留下空洞**。我们第一版写的是 `for (i = ty*(BX+2)+tx; ...; i += BX*BY)`：初始 index 在每行末尾跳过 `sx=32,33`，第二次 `+256` 又对不齐，导致 `s[1][32]` 这类 halo 从未被加载。单次迭代就有 106 个点和 naive 不同，右边界输出 0 而不是 0.25。正确写法是用 `blockDim.x` 做 stride：`i = ty*blockDim.x + tx; i += blockDim.x*blockDim.y`。这个 bug 不会崩溃，只会让边界悄悄错。

2. **拿 request 带宽当 DRAM 带宽**。5 点 naive 的 request 是 `201 GB/s`，超过 112.1 GB/s 的峰值；如果拿它宣称“GPU 带宽被突破了”就错了。真正的 DRAM 侧是 `80.5 GB/s`（`8 B/pt`）。两个账要分开：request 字节看指令和 L1，DRAM 字节看物理带宽。

3. **以为跑 2000 次 Jacobi 就“收敛了”**。`N=1024` 跑 2000 次误差还有 0.91；Jacobi 的迭代次数是 `O(N²)`，网格翻倍，次数约翻四倍。先算收敛目标需要多少次，再决定是换算法（multigrid/CG）还是加算力。

4. **red-black GS 用两个 buffer 乒乓，最后只拿到一半颜色**。`color=0` 写 `b`，`color=1` 读 `b` 写 `a`；最后一次迭代后 `a` 里只有 color=1 的新值，color=0 还是旧的。正确做法是原地更新同一个 buffer：同色点互不依赖，红扫描写 `u`，黑扫描读 `u` 写 `u`，不需要乒乓。这个 bug 的表现是“棋盘格一半不收敛”。

5. **FFT 的归一化和 shift 搞错**。`ifft(fft(x))` 在不同库里有 `1/N` 或 `1/sqrt(N)` 的归一化；`fftshift` 把零频移到中心，但 `ifft2` 之后不 shift 回来，图像会看起来像四个象限交换。先确认库的约定，再用一个 delta 函数验证。

6. **边界条件用零填充，但物理边界不是零**。Jacobi 的 shared tile 如果对 halo 一律补零，而边界是 `φ=1`，解会在边界附近收敛到错误值。零填充只适用于“边界本来就是零”的 Dirichlet 问题；其他边界要显式加载 ghost cell。

7. **在消费级 GPU 上按 FP32 峰值估 FP64 时间**。GP107 的 FP64 是 FP32 的 1/32；一个双精度 stencil 的实测时间可能是 FP32 的几十倍。先查设备的 FP64 比例，再决定精度策略。

---

## 进阶：再往深一层

### Multigrid

Jacobi 的低频误差收敛极慢，因为局部更新一次只能把信息传播一格。Multigrid 在粗网格上解低频误差，再把修正插值回细网格：

```
细网格 smooth 几次 ──► 限制到粗网格 ──► 粗网格求解 ──► 插值回细网格 ──► 再 smooth
```

理想情况下，V-cycle 的迭代次数与网格大小无关（`O(N)` 总工作量）。代价是实现复杂：限制/插值算子、粗网格边界、并行时的负载均衡。PMPP 第 18 章提到 multigrid 作为 Jacobi 的改进方向；本章没有实现，因为它的价值在“收敛次数”，而本机的 5 SM 规模不足以展示大规模 multigrid 的并行效率。

### FFT 求解泊松方程

周期边界下，泊松方程可以在频域直接解：

```
∇²φ = f  ──FFT──►  -|k|² φ̂ = f̂  ──►  φ̂ = -f̂ / |k|²  ──IFFT──►  φ
```

一次 FFT + 逐点除 + 一次 IFFT，`O(N log N)`，比 Jacobi 的 `O(N²)` 快得多。限制是边界必须是周期的（或通过 sine/cosine 变换处理 Dirichlet/Neumann），且 `|k|=0` 的零模要单独处理。这是“换算法比换 kernel 更有效”的典型例子。

### 混合精度与通信避免

科学计算常用 FP64，但并非所有步骤都需要。可以把残差/预条件用 FP32，外层迭代用 FP64；或者用 mixed-precision iterative refinement。多 GPU 时，halo 交换可以用 `cudaMemcpyAsync` + streams 重叠（Ch 23），或者把网格分块做到“计算/通信比”足够高。收敛慢的问题不能靠通信优化解决；先换算法，再优化通信。

---

## 动手练习

1. 跑 `jacobi.cu`，把 `N` 从 64 改到 1024，记录“误差降到 `1e-3` 需要多少次迭代”。画出迭代次数 vs `N`，验证 `O(N²)` 趋势。
2. 把 2D 5 点改成 9 点（含对角），重跑 naive 与 shared tiled；shared 是否开始赢？用 halo 倍数解释。
3. 实现 3D 7 点的 shared tile 版本（比如 `16×8×8`），和 naive 比；算 3D halo 倍数与 shared 用量。
4. 把 red-black GS 改成原地更新，确认结果和乒乓版一致；比较两者的墙上时间。
5. 用 `cufftPlan2d` 对一个合成的 256×256 phantom 做 2D FFT/IFFT，验证 `ifft2(fft2(x)) ≈ x`；再把中心 50% 的 k-space 置零，观察零填充重建的混叠。
6. 把 Jacobi 的 `float` 改成 `double`，重跑 `1024²`，比较时间；用设备的 FP64/FP32 比例解释差距。

---

## 本章重点整理

- MRI 重建 = k-space 采样 + FFT/IFFT + 迭代正则化；计算映射到 FFT、逐点乘、stencil（TV）、reduction（残差）。
- naive DFT 是 `O(N²)`，cuFFT 是 `O(N log N)`；本机 `N=16384` 时 101.75 ms vs 约 0.01 ms，加速约 10⁴×。差距来自算法，不是 GPU 利用率。
- 静电势 = 泊松方程 + 5/7 点 stencil + 迭代；Jacobi 并行性好但收敛慢，`O(N²)` 次迭代。
- 2D Jacobi `1024²`：0.104 ms/iter，DRAM 侧 80.5 GB/s（峰值的 72%）；shared tiled 0.146 ms，反而慢 1.4×，因为 5 点复用太短。
- 3D 7 点 `96³`：0.107 ms/iter，DRAM 侧 62.2 GB/s；3D halo 更大，带宽效率低于 2D。
- RBGS 2000 次误差 0.240 vs Jacobi 0.449，但 RBGS 每次迭代两个半扫描；按墙上时间算，收益远小于“迭代次数减半”。
- 科学计算适合 GPU 的条件是规则、局部、可并行；限制来自收敛速度、通信/全局归约、FP64 比例和不规则访存。

## 自我检核

- [ ] 能画出 MRI 的 object → k-space → IFFT 流程，并说出欠采样为什么会混叠。
- [ ] 能把迭代重建的每一步映射到 FFT/GEMM/stencil/reduction，并说出哪一步是带宽瓶颈。
- [ ] 能解释 naive DFT 为什么只有 20 GFLOP/s，而 cuFFT 快几千倍；这是算法差距还是实现差距？
- [ ] 能写出 2D 5 点 Jacobi 的更新公式，并算出 `1024²` 每次迭代的 request 字节与 DRAM 字节。
- [ ] 能解释为什么 shared tiled 在 5 点 stencil 上反而比 naive 慢。
- [ ] 能说出 Jacobi 的迭代次数为什么随 `N` 按 `O(N²)` 增长，以及 multigrid 想解决什么。
- [ ] 能说出 red-black GS 相比 Jacobi 的真实收益与代价。
- [ ] 能列出至少三个科学计算中“通信/收敛限制收益”的场景。

## 延伸阅读

- **PMPP 4th ed., Chapter 17 “MRI Reconstruction”**
  - 读什么：17.1–17.4 节，k-space、FFT、零填充重建、迭代重建与正则化。
  - 学到什么：本章的原始框架；本课用 DFT/cuFFT 对照补了计算量的实测。
  - 前提：读完 Ch 12 的 reduction 与基本的傅里叶变换。
- **PMPP 4th ed., Chapter 18 “Electrostatic Potential”**
  - 读什么：18.1–18.5 节，泊松方程、Jacobi、Gauss-Seidel、边界条件与收敛。
  - 学到什么：stencil 迭代求解的完整案例；本章补了本机带宽、收敛表和 RBGS 对照。
  - 前提：读完 Ch 10 的 stencil。
- **cuFFT Library User’s Guide**
  - 读什么：plan 的创建/复用、batched transform、归一化约定、`fftshift` 的注意事项。
  - 学到什么：生产 FFT 的 API 与性能陷阱；为什么 plan 不该在每次迭代里重建。
  - 前提：能读 CUDA C++。
- **Fessler, “Model-Based Image Reconstruction for MRI”** — IEEE Signal Processing Magazine, 2010
  - 读什么：SENSE、压缩感知、正则化的统一框架。
  - 学到什么：迭代重建的优化目标与加速策略；本章的 `min ||FS-y||² + λR(S)` 从哪来。
  - 前提：线性代数与基本的信号处理。
- **Briggs, Henson, McCormick, *A Multigrid Tutorial*, 2nd ed.**
  - 读什么：第 1–3 章的 V-cycle、限制/插值、收敛分析。
  - 学到什么：为什么 Jacobi 的低频误差收敛慢，multigrid 如何做到 `O(N)`。
  - 前提：理解 Jacobi 与网格离散。

> 科学计算的性能边界往往不在单个 kernel，而在“迭代多少次才收敛”和“每次迭代要同步多少”。下一章把这些判断整理成一套可复用的计算思维：分解、选模式、算 roofline、定布局，再决定要不要写 kernel。

→ [Ch 21 计算思维：从问题到模式到优化](./21-computational-thinking.md)
