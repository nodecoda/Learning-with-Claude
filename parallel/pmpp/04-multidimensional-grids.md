# Ch 4 — 多维网格与数据：2D/3D 索引、边界与图像

> **目标**：把一维 vector add 的索引扩展到二维、三维：`dim3` 的 block/grid 怎么组织、row-major 线性化怎么算、图像和矩阵怎么映射到 2D 网格、非方形尺寸和边界不整除时怎么保证每个像素都被处理且只处理一次。学完你能在 2D 索引与 1D 展开之间做有依据的取舍，并能用 `compute-sanitizer` 抓出“只检查了一个维度”的典型越界。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，112.1 GB/s），CUDA 12.4.131。实验在 `/tmp/pmpp-lab/ch04/` 下用 `nvcc -O3 -arch=sm_61 -lineinfo` 编译运行；图像为 `uint8_t` 灰度图，数字是本机实测。GPU 时钟会波动，绝对值看量级，趋势看对比。

---

## 为什么需要这个？

一维索引能处理数组，但真实数据很少是一维的：图像有宽高，矩阵有行列，体数据有深度。你可以把二维图像拍平成一维数组，用 `idx = row * W + col` 自己算；也可以把 grid 和 block 也做成二维，让 `blockIdx.y`、`threadIdx.y` 直接对应行。

两种写法都能跑，差别在：

1. **可读性**：`out[row * w + col]` 比 `out[blockIdx.x * blockDim.x + threadIdx.x]` 更能表达“这是一个像素”。
2. **映射正确性**：二维边界要检查两个维度，少一个就会越界；一维展开只有一个 `idx < n`，但要把 `row/col` 反算对。
3. **性能**：block 的形状会影响一个 warp 覆盖的是不是连续内存。16×16 的 block 和 32×8 的 block 线程数一样，warp 的内存访问形态不同。

这一章把“数据形状”和“执行形状”对齐。后面 Ch 6 的 tiling、Ch 9 的卷积、Ch 10 的 stencil 都建立在二维/三维索引之上。

---

## 先建立直觉：把图像铺成网格

一张 `W × H` 的图像在内存里是连续的一维数组，row-major：

```
内存地址（字节，假设 1 字节/像素）：

  row 0:  [ (0,0) (0,1) (0,2) ... (0,W-1) ]
  row 1:  [ (1,0) (1,1) (1,2) ... (1,W-1) ]
  ...
  row H-1:[ (H-1,0) ...          (H-1,W-1) ]

线性下标 = row * W + col
```

二维 grid/block 把这张图切成小块：

```
block(16,16)          grid = (ceil(W/16), ceil(H/16))

  ┌────┬────┬────┬────┐
  │B00 │B10 │B20 │... │   blockIdx.y = 0
  ├────┼────┼────┼────┤
  │B01 │B11 │B21 │... │   blockIdx.y = 1
  ├────┼────┼────┼────┤
  │B02 │B12 │B22 │... │   blockIdx.y = 2
  └────┴────┴────┴────┘
   blockIdx.x = 0  1  2

每个 block 内部：
  threadIdx.y = 0..15 （行）
  threadIdx.x = 0..15 （列，最快变化）
```

一个 block 的 256 个线程覆盖 16×16 个像素；grid 的每个格子对应图像的一块。`blockIdx.x` 沿列方向走，`blockIdx.y` 沿行方向走。

---

## 底层机制：2D 网格与 row-major 线性化

### 基本写法

```cuda
__global__ void invert2d(const unsigned char* in, unsigned char* out, int w, int h) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col < w && row < h) {
    int idx = row * w + col;          // row-major linearization
    out[idx] = 255 - in[idx];
  }
}
```

launch 配置：

```cuda
dim3 block(16, 16);
dim3 grid((W + block.x - 1) / block.x, (H + block.y - 1) / block.y);
invert2d<<<grid, block>>>(d_in, d_out, W, H);
```

三个细节：

- `grid.x = ceil(W / block.x)`，`grid.y = ceil(H / block.y)`；两个维度都要 ceil。
- 边界检查是 `col < w && row < h`，不是只检查其中一个。
- 线性下标用 `row * w + col`，其中 `w` 是图像的**逻辑宽度**，不是分配时的 pitch（见“踩雷”第 6 条）。

### 3D 网格与线性化

三维体数据的规则一样，只是多一层：

```cuda
int x = blockIdx.x * blockDim.x + threadIdx.x;
int y = blockIdx.y * blockDim.y + threadIdx.y;
int z = blockIdx.z * blockDim.z + threadIdx.z;
if (x < w && y < h && z < d) {
  int idx = z * w * h + y * w + x;   // x 最快，z 最慢
  out[idx] = in[idx] * 2.0f;
}
```

本机跑一个 `256×256×64` 的体数据（16 MiB），block `(8,8,8)`，grid `(32,32,8)`：

```cuda
dim3 block(8, 8, 8), grid((W + 7) / 8, (H + 7) / 8, (D + 7) / 8);
scale3d<<<grid, block>>>(d_in, d_out, W, H, D);
```

```
volume 256x256x64 = 16.0 MiB, grid (32,32,8) x block (8,8,8), 4194304 threads
correctness: bad=0
scale3d median 0.4741 ms  70.8 GB/s
```

`compute-sanitizer --tool memcheck` 对这个 3D kernel 报 `ERROR SUMMARY: 0 errors`（sanitizer 下时间会被插桩拖慢，不要拿它做性能结论）。

### grid/block 的硬限制

| 维度 | 上限（sm_61） | 说明 |
|---|---|---|
| `gridDim.x` | 2³¹−1 | 通常够用；一维展开大图时注意 |
| `gridDim.y`、`gridDim.z` | 65535 | 三维体数据容易被 z 卡住 |
| `blockDim.x` | 1024 | 单维上限 |
| `blockDim.x * y * z` | 1024 | 每 block 总线程上限 |
| 每 SM 常驻 block | 32 | 见 Ch 5 |

如果 `ceil(H / block.y)` 超过 65535，二维 grid 会 launch 失败；这时要么增大 block.y，要么把 y 维度并进 x 做一维展开。

### 矩阵映射：同一个公式，换一个 leading dimension

矩阵和图像的索引公式相同，只是元素类型变成 `float`，宽度叫 `leading dimension`（`ld`）：

```cuda
__global__ void matadd(const float* a, const float* b, float* c, int n) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col < n && row < n) {
    int idx = row * n + col;      // row-major: A[row][col]
    c[idx] = a[idx] + b[idx];
  }
}
```

本机跑 `1024×1024` 的矩阵加法，block `(32,8)`：

```
matrix 1024x1024, grid (32,128) x block (32,8), bad=0
========= ERROR SUMMARY: 0 errors
```

如果矩阵以列优先存储（例如从 Fortran 或某些 BLAS 接口来），线性下标要改成 `col * ld + row`；边界检查不变，但 warp 的访存会变成跨行，性能通常显著下降。**先确认数据的存储顺序，再决定索引公式**，不要假设所有矩阵都是 row-major。

---

## 实验：4K 图像灰度反转

用 `3840×2160`（4K UHD）的 `uint8_t` 灰度图，做 `out = 255 - in`。这是最简单的逐像素操作，没有邻域依赖，适合单独比较索引写法。

三个配置：

```cuda
// 2D 索引，block (16,16)
__global__ void invert2d(const unsigned char* in, unsigned char* out, int w, int h) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col < w && row < h) {
    int idx = row * w + col;
    out[idx] = 255 - in[idx];
  }
}

// 1D 展开，把图像当成 N 个字节
__global__ void invert1d(const unsigned char* in, unsigned char* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = 255 - in[idx];
}
```

本机实测（A/B 交替，200 次取中位数）：

```
image 3840x2160 = 8294400 px, 15.8 MiB in+out
2D grid = (240,135) x block (16,16)
2D grid = (120,270) x block (32,8)
1D grid = 32400 x block 256
correctness 2D: bad=0
correctness 2D(32x8): bad=0
correctness 1D: bad=0
2D-index  median 0.4526 ms  36.7 GB/s
2D(32x8)  median 0.4465 ms  37.2 GB/s
1D-flat   median 0.4198 ms  39.5 GB/s
```

带宽账：每个像素读 1 字节、写 1 字节，总流量 `2 × 8,294,400 = 16.6 MB`。0.45 ms 对应约 37 GB/s，只有 vector add（95 GB/s）的四成。原因不是 2D 索引“天生慢”，而是**每个线程只搬 1 字节**：一个 warp 的 32 个线程只覆盖 32 字节，一条 `LDG`/`STG` 指令的有效载荷太小，指令吞吐和内存级并行都受限。把 4 个像素打包成 `uchar4`（进阶节）后，同一张图能到 91.5 GB/s。

### 2D block 形状与 warp 的对应关系

`threadIdx.x` 是最快变化的维度。对 `block(16,16)`，一个 warp 的 32 个线程是：

```
warp 0 = (x=0..15, y=0) + (x=0..15, y=1)
         └── 第 0 行的 16 字节 ──┘   └── 第 1 行的 16 字节 ──┘
```

这两段在内存里相隔 `W` 字节，不是连续的 32 字节。对 32 字节的 sector 来说，每一段只用了一半。`block(32,8)` 让一个 warp 正好覆盖同一行的 32 个连续像素，访存形态更接近一维展开。本机 32×8 比 16×16 快约 1.4%，1D 又比 32×8 快约 6%；后者主要是索引算术和 2D grid 调度的差异，不是单一因素。

结论：**block 的 x 维度尽量取 32 的倍数**，让一个 warp 落在同一行；但这不是绝对规则，最终看实测。

---

## 边界处理：非方形、不整除

换一张 `1000×751` 的图。`1000` 和 `751` 都不能被 16 整除：

```
grid.x = ceil(1000/16) = 63
grid.y = ceil(751/16)  = 47
总线程 = 63 × 47 × 256 = 758,016
像素   = 1000 × 751   = 751,000
线程利用率 = 751000 / 758016 = 99.07%
```

launch 和结果：

```
image 1000x751, grid (63,47)x block (16,16), threads=758016, pixels=751000
launch: no error
correctness: bad=0
========= ERROR SUMMARY: 0 errors
```

注意最后一行：`bad=0` 说明逐像素结果正确，`0 errors` 说明没有越界。两个检查都要做；结果对不代表访存对（越界可能写到别的行，恰好被后续覆盖）。

### 失败例：只检查行，不检查列

把 `if (col < w && row < h)` 改成 `if (row < h)`，其他不变：

```cuda
__global__ void invert2d_bug(const unsigned char* in, unsigned char* out, int w, int h) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < h) out[row * w + col] = 255 - in[row * w + col];  // col >= w 没挡住
}
```

对于大多数行，`col = 1000..1007` 会落到下一行的开头，读写仍在分配范围内，程序不会崩；但最后一行 `row = 750` 的越界会落到分配之外。`compute-sanitizer` 抓到的第一条是：

```
========= Invalid __global__ read of size 1 bytes
=========     at invert2d_bug(const unsigned char *, unsigned char *, int, int)+0xd8 in /tmp/pmpp-lab/ch04/bug2d.cu:8
=========     by thread (8,14,0) in block (62,46,0)
=========     Address 0x79d72d6b7598 is out of bounds
=========     and is 1 bytes after the nearest allocation at 0x79d72d600000 of size 751000 bytes
launch returned: unspecified launch failure
========= ERROR SUMMARY: 4 errors
========= ERROR SUMMARY: 2 errors were not printed. Use --print-limit option to adjust the number of printed errors
```

`thread (8,14,0)` 在 `block (62,46,0)`：`col = 62×16 + 8 = 1000`，`row = 46×16 + 14 = 750`，正好是最后一行的第一个越界像素。地址比 751,000 字节的分配多 1 字节，定位非常直接。

如果只检查列、不检查行，越界会更大：`row = 751` 的整行 1000 个像素都会越界。两个维度的检查不能省。

### 一维展开的等价边界

如果把图像拍平，边界检查退化成 `idx < W*H`：

```cuda
int idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx < n) out[idx] = 255 - in[idx];
```

它和 `col < w && row < h` 在数学上等价，但有前提：`W*H` 不能溢出 `int`，且你不需要从 `idx` 反算 `row/col`。一旦 kernel 需要邻域（比如 3×3 模糊），就必须知道 `row/col` 才能判断“左边有没有像素”，这时一维展开要额外做除法和取模，二维索引更直接。

---

## 对比与取舍：1D 展开 vs 2D 索引

| 维度 | 1D 展开 | 2D 索引 |
|---|---|---|
| 代码可读性 | 低：`idx` 不表达行列 | 高：`row/col` 直接对应数据 |
| 索引算术 | 1 次乘加 | 1 次乘加 + 1 次 `row*w` |
| 边界检查 | 一个 `idx < n` | 每维一个条件 |
| 非方形/非整除 | 天然支持 | 天然支持，但要两个 ceil |
| 邻域访问 | 要反算 `row/col` | 直接 `row±1, col±1` |
| 访存合并 | 容易：warp 连续 | 取决于 block 形状 |
| 3D 数据 | 手动算 `z*w*h + y*w + x` | `blockIdx.z` 直接表达 |
| 本机 4K 反转 | 39.5 GB/s | 36.7 GB/s（16×16） |

选择建议：

- **纯逐元素、无邻域**：一维展开足够，索引开销最低。
- **有邻域、有行列语义、需要调试**：二维索引更不容易写错，尤其卷积/stencil。
- **性能敏感**：两种都写，实测。2D 的 block 形状要配合 row-major；不要让一个 warp 跨两行的大间隔。

一个常见误解是“2D 索引一定比 1D 慢”。本机差距只有约 7%，而且 32×8 的 2D block 已经追到约 1.4% 以内。真正的性能分水岭在每线程字节数（1 字节 vs 4 字节 vs 16 字节），不在索引写法本身。

---

## 踩雷集锦

1. **只检查一个维度** → `if (row < h)` 或 `if (col < w)` 都会越界。两个维度都要检查；一维展开则用 `idx < n`。
2. **grid 用 floor 而不是 ceil** → `grid.x = W / block.x` 在 W 不整除时丢掉最后一列/最后一行。两个维度都用 `(dim + block - 1) / block`。
3. **以为 16×16 block 一定 coalesced** → `threadIdx.x` 只有 16 个，一个 warp 会跨两行；两段各 16 字节，sector 利用率减半。x 维度取 32 的倍数更稳。
4. **把 row 和 col 搞反** → `blockIdx.x` 对应列（最快变化），`blockIdx.y` 对应行。写反了结果像“转置”，但边界检查可能仍然通过，错误很隐蔽。
5. **3D grid 的 y/z 超过 65535** → `gridDim.y/z` 上限是 65535（sm_61）。大体积数据要合并维度或分块。
6. **忽略 pitch** → 用 `cudaMallocPitch` 或图像库分配时，每行可能有 padding，实际行跨度是 `pitch` 字节而不是 `W`。kernel 里要用 `pitch` 算地址，逻辑宽度仍用 `W` 做边界。
7. **以为 `W*H` 一定放得下 int** → 大图（例如 50000×50000）会溢出。用 `size_t` 算字节数和线性下标。

---

## 进阶：再往深一层

**1. 每线程处理多个像素。** 把 `unsigned char` 换成 `uchar4`，一次读写 4 个像素：

```cuda
__global__ void invert4(const uchar4* in, uchar4* out, int n4) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) {
    uchar4 v = in[i];
    v.x = 255 - v.x; v.y = 255 - v.y; v.z = 255 - v.z; v.w = 255 - v.w;
    out[i] = v;
  }
}
```

同一张 4K 图，本机实测：

```
uchar4: 2073600 threads, bad=0
uchar4 median 0.1812 ms  91.5 GB/s
```

从 39.5 GB/s 到 91.5 GB/s，代码只改了数据宽度。这是“每线程字节数”对带宽利用率的直接影响，Ch 7 会用 roofline 和 coalescing 继续解释。`float4`、`int4` 同理，但要注意对齐：`uchar4` 要求 4 字节对齐，`float4` 要求 16 字节对齐。

**2. pitch 与真实图像。** `cudaMallocPitch` 返回的 `pitch` 是每行实际字节数，通常大于 `W` 以满足对齐。二维索引要写成 `in[row * pitch + col]`，其中 `pitch` 的单位是字节；如果指针按 `float*` 索引，要先把 `pitch` 除以 `sizeof(float)` 转成元素数。卷积和 stencil 的 halo 访问会放大 pitch 写错的后果。

**3. 3D 的编号顺序与 L2 复用。** block 的线性编号是 `blockIdx.x` 最快、`blockIdx.y` 次之、`blockIdx.z` 最慢；硬件通常大致按编号分派，所以相邻编号的 block 如果访问相邻的 z 切片，L2 复用更好。但执行顺序不保证，不能把“编号相邻”当成正确性前提。Ch 6 的 tiling 会把这条规律用到矩阵乘法。

**4. 图像原点不是 CUDA 的事。** `row = 0` 只是内存里的第一行，不一定是图像的“顶部”。加载 PNG/JPEG 时，行 0 可能是顶部也可能是底部；灰度反转不关心，卷积、旋转、坐标变换必须和图像库的约定对齐。

---

## 动手练习

1. 复现 `invert2d.cu`，把 block 改成 `(16,16)`、`(32,8)`、`(8,32)`、`(32,32)`，记录 GB/s。解释哪种形状让一个 warp 落在同一行。
2. 用 `1000×751` 的图跑正确性与 `compute-sanitizer`；然后故意删掉 `col < w`，确认 sanitizer 能定位到最后一行的越界线程。
3. 写一个 3D kernel，对 `256×256×64` 的体数据做 `out = in * 2`，用 `block(8,8,8)` 跑通；再把 z 维度改成 70000，观察 launch 失败并解释原因。
4. 把灰度反转改成 3×3 模糊的 naive 版本（每个像素取周围 9 个像素的平均），只处理边界内的像素；先不优化，记录 GB/s。这是 Ch 9/Ch 10 的预告。
5. 用 `uchar4` 重写反转，比较 1 字节/线程与 4 字节/线程的带宽；再用 `float4` 做一次矩阵加法，确认对齐要求。

<details>
<summary>练习 4 的边界提示</summary>

3×3 模糊的 naive 版本对每个像素要读 9 次。边界像素没有完整的 3×3 邻域，可以跳过（不写输出）或复制原值；两种策略都要在报告里写清楚。不要在本章展开 tiling，Ch 9/Ch 10 会讲怎么用 shared memory 把 9 次读降下来。
</details>

---

## 本章重点整理

- 二维 grid/block 用 `dim3`；`blockIdx.x/threadIdx.x` 对应列（最快变化），`y` 对应行。
- 线性下标是 `row * W + col`；3D 是 `z * W * H + y * W + x`。
- grid 的每个维度都要 `ceil`；边界要检查每个维度，不能只检查一个。
- 1D 展开与 2D 索引数学等价；2D 可读性更好，邻域访问更方便，性能取决于 block 形状与每线程字节数。
- 一个 warp 跨两行会降低 sector 利用率；block 的 x 维度取 32 的倍数通常更稳。
- 非方形、不整除的图用 `1000×751` 验证：线程利用率 99.07%，sanitizer 0 error。
- 每线程 1 字节只有约 37 GB/s；`uchar4` 能到 91.5 GB/s，瓶颈在指令/字节而不是索引写法。

## 自我检核

- [ ] 不看笔记，能写出二维 kernel 的 `col/row`、`idx`、边界检查和 launch 配置。
- [ ] 能解释为什么 `block(16,16)` 的一个 warp 会跨两行，以及这对访存意味着什么。
- [ ] 能说出 1D 展开和 2D 索引各自更适合什么场景，并各举一个例子。
- [ ] 能解释 `gridDim.y/z` 的 65535 上限会在什么数据规模下咬人。
- [ ] 拿到一张非方形、尺寸不整除的图，能算出 grid、总线程、利用率和边界条件。
- [ ] 能解释为什么“结果正确”不代表“没有越界”，以及怎么用 sanitizer 验证。

## 延伸阅读

- **PMPP 4th ed., Chapter 3 “Multidimensional Grids and Data”**
  - 读什么：3.1–3.4 节，特别是二维/三维 grid、row-major 线性化、图像模糊的例子。
  - 学到什么：本章的原始叙述；原书用图像处理把索引和边界讲透。
  - 前提：读完本课 [Ch 3](./03-heterogeneous-data-parallel.md)。
- **CUDA C++ Programming Guide, “Programming Model — Thread Hierarchy” 与 “Compute Capabilities”**
  - 读什么：`dim3`、grid/block 上限、各 compute capability 的 `maxGridSize`。
  - 学到什么：`gridDim.y/z = 65535` 这类硬限制的官方来源；换架构时知道查哪张表。
  - 前提：能写基本 kernel。
- **CUDA C++ Best Practices Guide, “Coalesced Access to Global Memory”**
  - 读什么：warp 访存如何合并成 sector/cache line，什么模式会浪费带宽。
  - 学到什么：解释本章 16×16 与 32×8 差异的底层机制；Ch 7 会展开。
  - 前提：知道 warp 是 32 个线程（Ch 5）。
- **NVIDIA 开发者博客, “How to Access Global Memory Efficiently in CUDA C/C++ Kernels”**
  - 读什么：coalescing 的图解与例子。
  - 学到什么：把“block 形状”与“warp 访存”连起来；适合配合本章实验看。
  - 前提：读完本章。
- **CUDA C++ Programming Guide, “Device Memory Accesses” 与 `cudaMallocPitch` 文档**
  - 读什么：对齐要求、pitch 的含义、二维分配的 API。
  - 学到什么：处理真实图像/矩阵时，`W` 与 `pitch` 的区别；避免行尾 padding 导致的错误。
  - 前提：写过二维 kernel。

> 下一章走进硬件：一个 SM 里有什么、warp 怎么以 SIMT 方式执行、block 怎么被调度、warp divergence 为什么让同一段代码跑两遍，以及 occupancy 到底由哪些资源共同决定。

→ [Ch 5 计算架构与调度：SM、warp、block 与 occupancy](./05-compute-architecture-scheduling.md)
