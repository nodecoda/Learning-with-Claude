# 练习 C — 三个应用：卷积、SpMV 与 BFS

> **目标**：把 Ch 9 的卷积、Ch 17 的 CSR SpMV、Ch 18 的 BFS 拼成一个可复现的应用基准套件。完成后你能对三个形状完全不同的 workload 给出正确性证据、逻辑字节账、有效吞吐，并解释为什么同一个“复用”原则在规则网格、稀疏矩阵和图上会变成三种不同的瓶颈。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，640 FP32 lane，2 GiB，112.1 GB/s，L2 1 MiB），CUDA 12.4.131。实验在 `/tmp/pmpp-lab/practice-c/`，编译命令 `nvcc -O3 -arch=sm_61 -lineinfo applications.cu -o applications`。参考解答在本机实际编译运行；数字来自一次干净窗口，GPU 被其他进程占用时绝对时间会变慢。
---

## 背景与动机

Part III 的三个应用看起来毫不相关：卷积处理规则的二维图像，SpMV 处理不规则的稀疏矩阵，BFS 处理会随层数膨胀的图。但它们共享同一个问题：**数据复用不在你手里，而在访存模式里**。

- 卷积的复用来自空间邻域：一个输入像素会被 `K×K` 个输出用到。你要决定是把邻域留在 L1，还是显式搬进 shared。
- SpMV 的复用来自矩阵行：`x[col[k]]` 会被多行共享，但行长度和列号由矩阵结构决定。你要决定按行切还是按非零元切。
- BFS 的复用来自 frontier：同一层的顶点可以并行扩展，但“谁先访问到邻居”要抢。你要决定用原子抢写，还是换方向扫描。

真实系统里这三件事经常同时出现：一个图像管线可能先做卷积，再把结果投影到稀疏基上做 SpMV，最后在像素图上做 BFS 分割。每一步的瓶颈不同，优化手段不能互换。这个练习的目的不是再抄三份代码，而是练一种判断：**拿到一个 kernel，先看它的数据形状和复用来源，再决定用什么存储层次和并行映射**。

如果你对其中某一块不熟，先回看：

- [Ch 9 — 卷积：constant memory、cache 与边界](./09-convolution.md)
- [Ch 17 — 稀疏矩阵：COO/CSR/ELL、SpMV 与负载均衡](./17-sparse-matrix.md)
- [Ch 18 — 图遍历：CSR、frontier 与 direction-optimizing BFS](./18-graph-traversal.md)
---

## 先建立直觉：三种“把输入变成输出”的方式

```
卷积：  邻域窗口              SpMV：一行非零元            BFS：一层 frontier
  ┌─────────┐                  row r: [k0 k1 k2]           frontier = {u0,u1,...}
  │ a b c   │                    │   │   │                    │
  │ d e f   │  × mask            ▼   ▼   ▼                    ▼
  │ g h i   │  ──────► out      x[c0] x[c1] x[c2]          neighbors(u)
  └─────────┘                    └── sum ──┘                 │
     复用：空间邻域                 复用：x 的列索引            ▼
     瓶颈：halo/带宽                瓶颈：行长/随机访存       next = 未访问邻居
                                                              复用：frontier
                                                              瓶颈：原子/负载
```

三个 workload 的对照：

| 应用 | 数据形状 | 复用来源 | 主要瓶颈 | 本练习的对照 |
|---|---|---|---|---|
| 卷积 | 规则 `H×W` 网格 | 空间邻域、mask | halo、边界、带宽 | direct vs shared |
| SpMV | CSR 行/非零元 | 行内 `x`、跨行 cache | 行长不均、随机列 | 5-point vs 1..64 偏斜 |
| BFS | CSR 图 + frontier | 同层顶点、邻居 | 原子、frontier 波动 | 网格图 vs 随机图 |

一个关键区别：卷积的并行度是“输出像素数”，SpMV 是“行数”，BFS 是“当前 frontier 的大小”。前两者在 kernel 启动时就知道工作量，BFS 的工作量每层都在变。这决定了 BFS 不能用“一次 launch 算完”的写法，必须层同步。
---

## 任务规格

实现一个 `applications.cu`，包含三个部分，并在 `main` 里自动对拍、计时、打印结果。

### 1. 卷积

- 输入：`H×W` 的 `float` 图像，`K×K` 的 `float` mask，`K` 必须是奇数（3、5）。
- 边界：零填充（zero padding），输出与输入同尺寸 `H×W`。
- 实现两版：
  - `conv_direct`：每个线程一个输出，直接读 global 的 `K×K` 邻域。
  - `conv_shared`：block tile 为 `32×8`，把 `(32+2R)×(8+2R)` 的输入（含 halo）搬进 shared，再算 `K×K`。
- 必须支持 `H≠W`、`H=1`、`W=1`、`H=0` 或 `W=0`。
- CPU 用 `double` 累加做参考值；GPU 结果的最大绝对误差 `< 1e-4` 判 OK。
- 报告“理想逻辑字节”：direct 按 `H·W·K²·4 + H·W·4 + K²·4` 算；shared 按 `H·W·8 + K²·4` 算。标明这是逻辑字节，不是 DRAM 计数器。

### 2. SpMV

- 输入：CSR 格式的 `A`，`rowPtr[n+1]`、`col[nnz]`、`val[nnz]`；`x` 长度 `cols`；输出 `y` 长度 `rows`。
- 支持 `rows≠cols`、`nnz=0`、`rows=0`。
- 实现 `spmv_csr`：一个线程一行，grid-stride；`y[r] = Σ val[k]·x[col[k]]`。
- CPU 用 `double` 累加做参考值；最大绝对误差 `< 1e-3` 判 OK。
- 至少跑三个矩阵：
  - `512×512` 五点差分网格，`nnz=1,308,672`；
  - `4096×4096` 偏斜矩阵，第 `r` 行长度 `r%64+1`，`nnz=133,120`；
  - `3×5` 非方形小矩阵，以及 `0×0` 空矩阵、`4×4` 全零行矩阵。
- 报告 `nnz`、逻辑字节 `8·nnz + 8·rows`、有效 GB/s。

### 3. BFS

- 输入：CSR 无向图，`rowPtr[n+1]`、`col[m]`；源点 `src`。
- 输出：`dist[n]`，未访问为 `-1`；源点距离 0。
- 实现 `bfs_topdown`：每个 frontier 顶点一个线程，遍历邻居，用 `atomicCAS(&dist[v], -1, level)` 抢访问权；抢到后 `atomicAdd` 到 `next`。
- 必须支持空图、单顶点、非连通图、非方形网格图。
- 至少跑：
  - `192×320` 非方形网格图（`n=61,440`，`m=244,736`），源点 0；
  - 100,000 顶点、平均出度 8 的随机图（`m=1,600,000`），源点 0；
  - 6 顶点非连通图（`0-1-2` 与 `3-4`），源点 0；
  - 1 顶点、0 顶点。
- 和 CPU BFS 逐顶点对拍，`mismatch=0` 判 OK；报告最大距离、Medges/s、前几层 frontier 大小。

### 验收

- 所有用例打印 `OK`；任何 `FAIL` 都视为不通过。
- 用 `compute-sanitizer --tool memcheck` 跑一遍，`ERROR SUMMARY: 0 errors`。
- 有原子/shared 竞争时再跑 `--tool racecheck`，`0 hazards`。
- 不使用 cuSPARSE/cuGraph；CSR 构建、kernel、CPU 参考都自己写。
---

## 期望输出范例

下面是参考解答的关键行（省略中间用例；完整真实输出见“本机实测输出”）。你的绝对时间可以不同，但结构、字段和 `OK` 应该一致。

```
device: NVIDIA GeForce GTX 1050 sm_61 SMs=5
  main-3x3     H=1024 W=1024 K=3
    direct    0.382 ms ideal-logical   40.00 MiB  109.8 GB/s err=1.19e-07 OK
  grid-5pt     rows=262144  cols=262144  nnz=1308672  0.227 ms 55.3 GB/s err=2.38e-07 OK
  grid-192x320 n=61440   m=244736   maxdist=510  7.915 ms 30.92 Medges/s mismatch=0 OK
all tests finished
```

边界输入的行为：

```
edge-1x1 / 1x8 / 8x1   OK（err=0 / 7.45e-09），验证单点、单行、单列 halo
edge-empty             empty: OK (skipped)；edge-evenK  K=4 reject (K must be odd)
edge-3x5 / zero-rows   OK（非方形；nnz=0 但 rows=4，y 全 0）
disconnected           maxdist=2，3/4/5 的距离为 -1
```
---

## 如果你卡住了

1. **shared 卷积的结果整体偏移一格**：shared tile 的原点是 `(y0-R, x0-R)`，输出 `(y,x)` 的窗口起点在 shared 里的索引是 `(threadIdx.y, threadIdx.x)`，不是 `(threadIdx.y-R, threadIdx.x-R)`。画一个 `R=1` 的 4×4 tile，把 halo 标出来，再对一遍下标。
2. **shared 版没有比 direct 快**：先算 halo 开销。`32×8` tile、`R=1` 要搬 `34×10=340` 个元素，有效输出 `256` 个，halo 多 32.8%；`R=2` 要搬 `36×12=432` 个，多 68.75%。3×3 时 direct 靠 L1 已经能复用，shared 的搬运和屏障不一定划得来；5×5 的 25 倍复用才容易摊薄。
3. **SpMV 算出超过 112 GB/s 的带宽**：你算的是逻辑字节，不是 DRAM 字节。小矩阵（比如 128×128 五点差分，工作集 700 KiB）整个在 1 MiB L2 里，逻辑带宽可以超过 DRAM 峰值。报告时写清工作集大小和“逻辑”二字。
4. **BFS 的 `next` 里出现重复顶点**：把普通写改成 `atomicCAS(&dist[v], -1, level)`；只有返回 `-1` 的线程才追加。每层开始前把 `nextCount` 清零；源点 `dist[src]=0`，其余 `-1`。
5. **空输入/非方形直接崩**：`cudaMalloc(0)` 的行为不要依赖；所有分配用 `std::max(n,1)`，`n=0` 时跳过 launch。CSR 的 `rows` 和 `cols` 分开传，不要假设方阵。
---

## 实作步骤建议

### Step 1：搭好对拍与计时框架

先写 `CHECK` 宏、`cudaEvent` 计时、`median`，以及三个 CPU 参考函数。每个 GPU 结果都要能拿到 host 上和参考值逐元素比较。计时统一用 `cudaEventRecord` 包住多次 launch，最后 `cudaEventSynchronize` 再除以次数；不要用 CPU 墙钟包异步 launch。

### Step 2：卷积 direct

先写 direct 版，跑 `1×1`、`1×8`、`8×1` 和 `1024×1024`。确认零填充的边界公式 `iy=y+ky-R`、`ix=x+kx-R` 正确。CPU 参考用 `double`，GPU 用 `float`，误差应该在 `1e-7` 量级。

### Step 3：卷积 shared

把 tile 搬进 shared，注意 halo 的边界补零。先跑 `32×8`、`R=1`，和 direct 对拍；再把 `R` 改到 2。记录两种 tile 的 halo 倍数和实际时间，解释 3×3 与 5×5 的差异。

### Step 4：SpMV

写 CSR 构建器：先数每行长度，做前缀和，再填 `col/val`。先跑 `3×5` 和 `4×4` 全零行，确认非方形和 `nnz=0` 不崩；再跑 512×512 五点差分和 4096×4096 偏斜矩阵。报告 `nnz`、逻辑字节、GB/s。

### Step 5：BFS 与整合

先写 `bfs_cpu`，再写 top-down GPU。用 6 顶点非连通图验证 `-1`，用 192×320 非方形网格验证 `maxdist=510`，用 100k 随机图验证 frontier 波形。最后把三个部分放进一个 `main`，统一打印，跑 sanitizer。
---

## 完整参考解答
**写完再看！不要偷看**，否则学不到东西。下面的代码就是本机实际编译运行的那一份（208 行）。

<details>
<summary>点开参考实现（applications.cu）</summary>

```cuda
// Practice C reference: conv + CSR SpMV + BFS
// nvcc -O3 -arch=sm_61 -lineinfo applications.cu -o applications
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>
#include <queue>
#include <algorithm>
#include <cuda_runtime.h>
#define CHECK(c) do{cudaError_t e=(c);if(e!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(e),__LINE__);exit(1);}}while(0)
static float ms_between(cudaEvent_t a,cudaEvent_t b){float m;cudaEventElapsedTime(&m,a,b);return m;}
static float median(std::vector<float> v){std::sort(v.begin(),v.end());return v[v.size()/2];}

// ---------------- convolution ----------------
__global__ void conv_direct(const float* in,const float* mask,float* out,int H,int W,int K){
  int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x>=W||y>=H)return; int R=K/2; float a=0;
  for(int ky=0;ky<K;ky++)for(int kx=0;kx<K;kx++){
    int iy=y+ky-R,ix=x+kx-R;
    if(iy>=0&&iy<H&&ix>=0&&ix<W)a+=in[iy*W+ix]*mask[ky*K+kx];
  }
  out[y*W+x]=a;
}
__global__ void conv_shared(const float* in,const float* mask,float* out,int H,int W,int K){
  extern __shared__ float sm[]; int R=K/2,SW=blockDim.x+2*R,SH=blockDim.y+2*R;
  int x0=blockIdx.x*blockDim.x,y0=blockIdx.y*blockDim.y;
  for(int ly=threadIdx.y;ly<SH;ly+=blockDim.y)for(int lx=threadIdx.x;lx<SW;lx+=blockDim.x){
    int gy=y0+ly-R,gx=x0+lx-R;
    sm[ly*SW+lx]=(gy>=0&&gy<H&&gx>=0&&gx<W)?in[gy*W+gx]:0.f;
  }
  __syncthreads(); int x=x0+threadIdx.x,y=y0+threadIdx.y;
  if(x>=W||y>=H)return; float a=0;
  for(int ky=0;ky<K;ky++)for(int kx=0;kx<K;kx++)a+=sm[(threadIdx.y+ky)*SW+threadIdx.x+kx]*mask[ky*K+kx];
  out[y*W+x]=a;
}
static void conv_cpu(const std::vector<float>& in,const std::vector<float>& mask,std::vector<float>& out,int H,int W,int K){
  int R=K/2; for(int y=0;y<H;y++)for(int x=0;x<W;x++){double a=0;
    for(int ky=0;ky<K;ky++)for(int kx=0;kx<K;kx++){int iy=y+ky-R,ix=x+kx-R;
      if(iy>=0&&iy<H&&ix>=0&&ix<W)a+=(double)in[iy*W+ix]*mask[ky*K+kx];}
    out[y*W+x]=(float)a;}
}
static void test_conv(const char* tag,int H,int W,int K,bool bench){
  if(K%2==0){printf("  %-12s K=%d even K: reject (K must be odd)\n",tag,K);return;}
  int n=H*W; std::vector<float> in(std::max(n,1)),mask(K*K),ref(std::max(n,1)),out(n);
  for(int i=0;i<n;i++)in[i]=std::sin(0.01f*i)+0.1f*(i%7);
  for(int i=0;i<K*K;i++)mask[i]=1.f/(K*K);
  conv_cpu(in,mask,ref,H,W,K);
  if(n==0){printf("  %-12s H=%-4d W=%-4d K=%d empty: OK (skipped)\n",tag,H,W,K);return;}
  float *di,*dm,*do_; CHECK(cudaMalloc(&di,n*4));CHECK(cudaMalloc(&dm,K*K*4));CHECK(cudaMalloc(&do_,n*4));
  CHECK(cudaMemcpy(di,in.data(),n*4,cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dm,mask.data(),K*K*4,cudaMemcpyHostToDevice));
  dim3 blk(32,8),grid((W+31)/32,(H+7)/8); int R=K/2;
  size_t sh=(size_t)(blk.y+2*R)*(blk.x+2*R)*4;
  cudaEvent_t e0,e1;cudaEventCreate(&e0);cudaEventCreate(&e1);
  double bytes[2]={(double)n*K*K*4.0+n*4.0+K*K*4.0,(double)n*8.0+K*K*4.0};
  printf("  %-12s H=%-4d W=%-4d K=%d\n",tag,H,W,K);
  for(int v=0;v<2;v++){std::vector<float> t;
    for(int r=0;r<(bench?5:1);r++){CHECK(cudaMemset(do_,0,n*4));cudaEventRecord(e0);
      if(v==0)conv_direct<<<grid,blk>>>(di,dm,do_,H,W,K);
      else conv_shared<<<grid,blk,sh>>>(di,dm,do_,H,W,K);
      cudaEventRecord(e1);cudaEventSynchronize(e1);t.push_back(ms_between(e0,e1));}
    CHECK(cudaMemcpy(out.data(),do_,n*4,cudaMemcpyDeviceToHost));
    float err=0;for(int i=0;i<n;i++)err=std::max(err,std::fabs(out[i]-ref[i]));
    float ms=median(t);
    printf("    %-6s %8.3f ms ideal-logical %7.2f MiB %6.1f GB/s err=%.2e %s\n",
      v==0?"direct":"shared",ms,bytes[v]/1048576.0,bytes[v]/ms/1e6,err,err<1e-4?"OK":"FAIL");}
  cudaFree(di);cudaFree(dm);cudaFree(do_);
}

// ---------------- CSR SpMV ----------------
struct Csr{int rows=0,cols=0;long long nnz=0;std::vector<int> rowPtr,col;std::vector<float> val;};
static Csr build_csr(int rows,int cols,const std::vector<std::vector<std::pair<int,float>>>& adj){
  Csr A;A.rows=rows;A.cols=cols;A.rowPtr.assign(rows+1,0);
  for(int r=0;r<rows;r++)A.rowPtr[r+1]=A.rowPtr[r]+(int)adj[r].size();
  A.nnz=A.rowPtr[rows];A.col.resize(A.nnz);A.val.resize(A.nnz);
  for(int r=0;r<rows;r++)for(size_t k=0;k<adj[r].size();k++){
    int p=A.rowPtr[r]+(int)k;A.col[p]=adj[r][k].first;A.val[p]=adj[r][k].second;}
  return A;
}
__global__ void spmv_csr(const int* rp,const int* col,const float* val,const float* x,float* y,int rows){
  for(int r=blockIdx.x*blockDim.x+threadIdx.x;r<rows;r+=blockDim.x*gridDim.x){
    float s=0;for(int k=rp[r];k<rp[r+1];k++)s+=val[k]*x[col[k]];y[r]=s;}
}
static void spmv_cpu(const Csr& A,const std::vector<float>& x,std::vector<float>& y){
  y.assign(A.rows,0);for(int r=0;r<A.rows;r++){double s=0;
    for(int k=A.rowPtr[r];k<A.rowPtr[r+1];k++)s+=(double)A.val[k]*x[A.col[k]];y[r]=(float)s;}
}
static void test_spmv(const char* tag,const Csr& A,bool bench,bool hist){
  std::vector<float> x(std::max(A.cols,1)),yr,y(A.rows);
  for(int i=0;i<A.cols;i++)x[i]=1.f+0.01f*(i%13);
  spmv_cpu(A,x,yr);
  if(A.rows==0){printf("  %-12s rows=0 nnz=0 empty: OK (skipped)\n",tag);return;}
  int *rp,*col;float *val,*dx,*dy;
  CHECK(cudaMalloc(&rp,(A.rows+1)*4));CHECK(cudaMalloc(&col,std::max(A.nnz,1LL)*4));
  CHECK(cudaMalloc(&val,std::max(A.nnz,1LL)*4));CHECK(cudaMalloc(&dx,std::max(A.cols,1)*4));
  CHECK(cudaMalloc(&dy,A.rows*4));
  CHECK(cudaMemcpy(rp,A.rowPtr.data(),(A.rows+1)*4,cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(col,A.col.data(),A.nnz*4,cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(val,A.val.data(),A.nnz*4,cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dx,x.data(),A.cols*4,cudaMemcpyHostToDevice));
  cudaEvent_t e0,e1;cudaEventCreate(&e0);cudaEventCreate(&e1);std::vector<float> t;
  for(int r=0;r<(bench?5:1);r++){cudaEventRecord(e0);spmv_csr<<<64,256>>>(rp,col,val,dx,dy,A.rows);
    cudaEventRecord(e1);cudaEventSynchronize(e1);t.push_back(ms_between(e0,e1));}
  CHECK(cudaMemcpy(y.data(),dy,A.rows*4,cudaMemcpyDeviceToHost));
  float err=0;for(int i=0;i<A.rows;i++)err=std::max(err,std::fabs(y[i]-yr[i]));
  double bytes=(double)A.nnz*8.0+(double)A.rows*8.0;float ms=median(t);
  printf("  %-12s rows=%-7d cols=%-7d nnz=%-8lld %.3f ms %.1f GB/s err=%.2e %s\n",
    tag,A.rows,A.cols,A.nnz,ms,bytes/ms/1e6,err,err<1e-3?"OK":"FAIL");
  if(hist){std::vector<int> h(65);for(int r=0;r<A.rows;r++)h[std::min(64,A.rowPtr[r+1]-A.rowPtr[r])]++;
    printf("    row-length histogram:");for(int l=1;l<=64;l++)if(h[l])printf(" %d:%d",l,h[l]);printf("\n");}
  cudaFree(rp);cudaFree(col);cudaFree(val);cudaFree(dx);cudaFree(dy);
}

// ---------------- BFS ----------------
struct Graph{int n=0;long long m=0;std::vector<int> rowPtr,col;};
static Graph build_graph(int n,const std::vector<std::pair<int,int>>& edges){
  Graph g;g.n=n;g.rowPtr.assign(n+1,0);
  for(auto&e:edges)g.rowPtr[e.first+1]++;
  for(int i=0;i<n;i++)g.rowPtr[i+1]+=g.rowPtr[i];
  g.m=g.rowPtr[n];g.col.resize(g.m);std::vector<int> pos=g.rowPtr;
  for(auto&e:edges)g.col[pos[e.first]++]=e.second;return g;
}
__global__ void bfs_topdown(const int* rp,const int* col,const int* frontier,int fc,
                            int* next,int* nc,int* dist,int level){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=fc)return;int u=frontier[i];
  for(int k=rp[u];k<rp[u+1];k++){int v=col[k];
    if(atomicCAS(&dist[v],-1,level)==-1){int p=atomicAdd(nc,1);next[p]=v;}}
}
static std::vector<int> bfs_cpu(const Graph& g,int src){
  std::vector<int> d(g.n,-1);if(g.n==0)return d;std::queue<int> q;d[src]=0;q.push(src);
  while(!q.empty()){int u=q.front();q.pop();
    for(int k=g.rowPtr[u];k<g.rowPtr[u+1];k++){int v=g.col[k];if(d[v]==-1){d[v]=d[u]+1;q.push(v);}}}
  return d;
}
static void test_bfs(const char* tag,const Graph& g,int src,bool bench){
  if(g.n==0){printf("  %-12s n=0 empty: OK (skipped)\n",tag);return;}
  std::vector<int> ref=bfs_cpu(g,src);
  int *rp,*col,*df,*dn,*dd,*dc;
  CHECK(cudaMalloc(&rp,(g.n+1)*4));CHECK(cudaMalloc(&col,std::max(g.m,1LL)*4));
  CHECK(cudaMalloc(&df,g.n*4));CHECK(cudaMalloc(&dn,g.n*4));CHECK(cudaMalloc(&dd,g.n*4));
  CHECK(cudaMalloc(&dc,4));CHECK(cudaMemcpy(rp,g.rowPtr.data(),(g.n+1)*4,cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(col,g.col.data(),g.m*4,cudaMemcpyHostToDevice));
  cudaEvent_t e0,e1;cudaEventCreate(&e0);cudaEventCreate(&e1);std::vector<float> t;
  std::vector<int> d(g.n),wave;
  for(int run=0;run<(bench?3:1);run++){
    CHECK(cudaMemset(dd,0xff,g.n*4));int zero=0;CHECK(cudaMemcpy(dd+src,&zero,4,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(df,&src,4,cudaMemcpyHostToDevice));int fc=1,level=1,it=0;
    cudaEventRecord(e0);
    while(fc>0&&it<g.n+2){zero=0;CHECK(cudaMemcpy(dc,&zero,4,cudaMemcpyHostToDevice));
      bfs_topdown<<<(fc+255)/256,256>>>(rp,col,df,fc,dn,dc,dd,level);
      CHECK(cudaMemcpy(&fc,dc,4,cudaMemcpyDeviceToHost));std::swap(df,dn);
      if(run==0&&it<10)wave.push_back(fc);level++;it++;}
    cudaEventRecord(e1);cudaEventSynchronize(e1);t.push_back(ms_between(e0,e1));
  }
  CHECK(cudaMemcpy(d.data(),dd,g.n*4,cudaMemcpyDeviceToHost));
  int maxd=0,bad=0;for(int i=0;i<g.n;i++){maxd=std::max(maxd,d[i]);bad+=(d[i]!=ref[i]);}
  float ms=median(t);
  printf("  %-12s n=%-7d m=%-8lld maxdist=%-4d %.3f ms %.2f Medges/s mismatch=%d %s\n",
    tag,g.n,g.m,maxd,ms,g.m/ms/1e3,bad,bad==0?"OK":"FAIL");
  printf("    frontier wave:");for(int v:wave)printf(" %d",v);printf(" ...\n");
  cudaFree(rp);cudaFree(col);cudaFree(df);cudaFree(dn);cudaFree(dd);cudaFree(dc);
}

int main(){
  cudaDeviceProp p;CHECK(cudaGetDeviceProperties(&p,0));
  printf("device: %s sm_%d%d SMs=%d\n\n",p.name,p.major,p.minor,p.multiProcessorCount);
  printf("[conv] zero padding, same-size output\n");
  test_conv("main-3x3",1024,1024,3,true);
  test_conv("main-5x5",512,1024,5,true);
  test_conv("edge-1x1",1,1,3,false);
  test_conv("edge-1x8",1,8,5,false);
  test_conv("edge-8x1",8,1,5,false);
  test_conv("edge-empty",0,0,3,false);
  test_conv("edge-evenK",8,8,4,false);
  printf("\n[spmv] CSR, one thread per row\n");
  {int H=512,W=512,rows=H*W;std::vector<std::vector<std::pair<int,float>>> adj(rows);
   for(int r=0;r<rows;r++){int y=r/W,x=r%W;adj[r].push_back({r,4.f});
     if(y>0)adj[r].push_back({r-W,-1.f});if(y+1<H)adj[r].push_back({r+W,-1.f});
     if(x>0)adj[r].push_back({r-1,-1.f});if(x+1<W)adj[r].push_back({r+1,-1.f});}
   test_spmv("grid-5pt",build_csr(rows,rows,adj),true,false);}
  {int rows=4096,cols=4096;std::vector<std::vector<std::pair<int,float>>> adj(rows);
   for(int r=0;r<rows;r++){int len=r%64+1;for(int k=0;k<len;k++)
     adj[r].push_back({(r*37+k*17)%cols,1.f/(k+1)});}
   test_spmv("skew-1..64",build_csr(rows,cols,adj),true,true);}
  {std::vector<std::vector<std::pair<int,float>>> adj(3);
   adj[0]={{0,2.f},{3,-1.f}};adj[1]={{1,1.f},{4,2.f}};adj[2]={{2,3.f}};
   test_spmv("edge-3x5",build_csr(3,5,adj),false,false);}
  {std::vector<std::vector<std::pair<int,float>>> adj(4);test_spmv("zero-rows",build_csr(4,4,adj),false,false);}
  {Csr A;A.rows=0;A.cols=0;A.rowPtr.assign(1,0);test_spmv("edge-empty",A,false,false);}
  printf("\n[bfs] top-down, atomicCAS frontier\n");
  {int H=192,W=320,n=H*W;std::vector<std::pair<int,int>> e;
   for(int y=0;y<H;y++)for(int x=0;x<W;x++){int u=y*W+x;
     if(x+1<W){e.push_back({u,u+1});e.push_back({u+1,u});}
     if(y+1<H){e.push_back({u,u+W});e.push_back({u+W,u});}}
   test_bfs("grid-192x320",build_graph(n,e),0,true);}
  {int n=100000,D=8;std::vector<std::pair<int,int>> e;
   for(int v=0;v<n;v++)for(int k=0;k<D;k++){
     uint32_t z=(uint32_t)v*0x9e3779b9u+(uint32_t)k*0x85ebca6bu;
     z^=z>>16;z*=0x7feb352du;z^=z>>15;int u=(int)(z%(uint32_t)n);
     e.push_back({v,u});e.push_back({u,v});}
   test_bfs("random-100k",build_graph(n,e),0,true);}
  {std::vector<std::pair<int,int>> e={{0,1},{1,0},{1,2},{2,1},{3,4},{4,3}};
   test_bfs("disconnected",build_graph(6,e),0,false);}
  {test_bfs("single",build_graph(1,{}),0,false);}
  {Graph g;test_bfs("empty",g,0,false);}
  printf("\nall tests finished\n");
}

```

</details>
**解答说明**：

- **卷积 direct vs shared**：3×3 时 direct 0.382 ms、shared 0.430 ms，direct 赢；5×5 时 direct 0.459 ms、shared 0.354 ms，shared 赢。原因不是“shared 一定更快”，而是 5×5 的 25 倍复用把 68.75% 的 halo 搬运摊薄了；3×3 的 9 倍复用摊不薄 32.8% 的 halo，direct 还能吃到 L1。
- **SpMV 的行长效应**：五点差分每行 3–5 个非零元，warp 内 32 行长度接近，lane 利用率高；偏斜矩阵行长度 1..64，warp 要等最长的行，逻辑带宽从 55.3 GB/s 掉到 17.1 GB/s。这不是“偏斜矩阵的 nnz 少所以更快/更慢”能解释的，必须看每 nnz 的有效吞吐。
- **BFS 的直径效应**：192×320 非方形网格从角上出发，最大距离 510，要 510 次层同步 launch，所以只有 31 Medges/s；100k 随机图直径 6，层数少，frontier 大，单层能并行，做到 485 Medges/s。同一个 top-down kernel，图的形状决定性能。
- ** `atomicCAS` 的必要性**：两个线程同时看到同一个未访问邻居时，普通写会让两个都追加，下一层重复扩展。`atomicCAS` 只有一个成功，`next` 里每个顶点最多一次。
- **空输入**：`cudaMalloc(0)`、0 block launch、`std::vector::data()` 为空都可能出问题；代码用 `std::max(n,1)` 分配、`n==0` 提前返回，保证边界用例不崩。
---

## 测试用例

| 用例 | 输入 | 预期输出 | 说明 |
|---|---|---|---|
| 卷积主例 | `1024×1024`, `K=3` | direct/shared 都 OK，err≈1.2e-7 | 3×3 在 direct 上更快 |
| 卷积主例 | `512×1024`, `K=5` | 都 OK，err≈1.5e-7 | 非方形 + 5×5，shared 反超 |
| 单像素 | `1×1`, `K=3` | OK，err=0 | 只有中心 mask 生效 |
| 单行 | `1×8`, `K=5` | OK，err≈7e-9 | 上下越界全补零 |
| 单列 | `8×1`, `K=5` | OK，err≈7e-9 | 左右越界全补零 |
| 空图/空矩阵 | `0×0` | `empty: OK (skipped)` | 不 launch，不崩 |
| 偶数 K | `K=4` | `reject (K must be odd)` | 窗口不居中，规格不支持 |
| SpMV 规则 | 512×512 五点差分 | `nnz=1308672`，err≈2.4e-7 | 行长 3–5，lane 利用率高 |
| SpMV 偏斜 | 4096×4096，len=1..64 | `nnz=133120`，err≈3.3e-6 | 行长不均，带宽下降 |
| SpMV 非方形 | `3×5` | OK，err=0 | `cols≠rows` |
| SpMV 全零行 | `4×4`, `nnz=0` | OK，y 全 0 | `nnz=0` 但 `rows>0` |
| BFS 网格 | 192×320（非方形），src=0 | maxdist=510，mismatch=0 | 长直径，多次层同步 |
| BFS 随机 | 100k，度 8 | maxdist=6，mismatch=0 | 短直径，frontier 大 |
| BFS 非连通 | 6 顶点，src=0 | maxdist=2，3/4/5 为 -1 | 验证不可达 |
| BFS 单点 | 1 顶点 | maxdist=0 | `m=0`，不崩 |
| BFS 空图 | 0 顶点 | `empty: OK (skipped)` | 不 launch |
---

## 本机实测输出

下面是参考解答在 GPU 空闲窗口的一次完整输出（`/tmp/pmpp-lab/practice-c/doc-run3.log`）：

```
device: NVIDIA GeForce GTX 1050 sm_61 SMs=5

[conv] zero padding, same-size output
  main-3x3     H=1024 W=1024 K=3
    direct    0.382 ms ideal-logical   40.00 MiB  109.8 GB/s err=1.19e-07 OK
    shared    0.430 ms ideal-logical    8.00 MiB   19.5 GB/s err=1.19e-07 OK
  main-5x5     H=512  W=1024 K=5
    direct    0.459 ms ideal-logical   52.00 MiB  118.9 GB/s err=1.49e-07 OK
    shared    0.354 ms ideal-logical    4.00 MiB   11.8 GB/s err=1.49e-07 OK
  edge-1x1     H=1    W=1    K=3
    direct    0.007 ms ideal-logical    0.00 MiB    0.0 GB/s err=0.00e+00 OK
    shared    0.006 ms ideal-logical    0.00 MiB    0.0 GB/s err=0.00e+00 OK
  edge-1x8     H=1    W=8    K=5
    direct    0.007 ms ideal-logical    0.00 MiB    0.1 GB/s err=7.45e-09 OK
    shared    0.007 ms ideal-logical    0.00 MiB    0.0 GB/s err=7.45e-09 OK
  edge-8x1     H=8    W=1    K=5
    direct    0.006 ms ideal-logical    0.00 MiB    0.1 GB/s err=7.45e-09 OK
    shared    0.006 ms ideal-logical    0.00 MiB    0.0 GB/s err=7.45e-09 OK
  edge-empty   H=0    W=0    K=3 empty: OK (skipped)
  edge-evenK   K=4 even K: reject (K must be odd)

[spmv] CSR, one thread per row
  grid-5pt     rows=262144  cols=262144  nnz=1308672  0.227 ms 55.3 GB/s err=2.38e-07 OK
  skew-1..64   rows=4096    cols=4096    nnz=133120   0.064 ms 17.1 GB/s err=3.34e-06 OK
    row-length histogram: 1:64 2:64 3:64 4:64 5:64 6:64 7:64 8:64 9:64 10:64 11:64 12:64 13:64 14:64 15:64 16:64 17:64 18:64 19:64 20:64 21:64 22:64 23:64 24:64 25:64 26:64 27:64 28:64 29:64 30:64 31:64 32:64 33:64 34:64 35:64 36:64 37:64 38:64 39:64 40:64 41:64 42:64 43:64 44:64 45:64 46:64 47:64 48:64 49:64 50:64 51:64 52:64 53:64 54:64 55:64 56:64 57:64 58:64 59:64 60:64 61:64 62:64 63:64 64:64
  edge-3x5     rows=3       cols=5       nnz=5        0.010 ms 0.0 GB/s err=0.00e+00 OK
  zero-rows    rows=4       cols=4       nnz=0        0.005 ms 0.0 GB/s err=0.00e+00 OK
  edge-empty   rows=0 nnz=0 empty: OK (skipped)

[bfs] top-down, atomicCAS frontier
  grid-192x320 n=61440   m=244736   maxdist=510  7.915 ms 30.92 Medges/s mismatch=0 OK
    frontier wave: 2 3 4 5 6 7 8 9 10 11 ...
  random-100k  n=100000  m=1600000  maxdist=6    3.299 ms 484.97 Medges/s mismatch=0 OK
    frontier wave: 13 206 3145 37411 59161 63 0 ...
  disconnected n=6       m=6        maxdist=2    0.048 ms 0.13 Medges/s mismatch=0 OK
    frontier wave: 1 1 0 ...
  single       n=1       m=0        maxdist=0    0.013 ms 0.00 Medges/s mismatch=0 OK
    frontier wave: 0 ...
  empty        n=0 empty: OK (skipped)

all tests finished
```

连续跑三次的关键范围：conv 3×3 direct 0.31–0.38 ms、shared 0.35–0.43 ms；5×5 direct 0.35–0.46 ms、shared 0.28–0.35 ms；SpMV 五点 0.20–0.23 ms、偏斜 0.05–0.06 ms；BFS 网格 7.7–9.5 ms、随机 3.2–3.3 ms。绝对时间随 boost 和并发变化，**相对趋势**比单个数字更可靠。

正确性工具：

```
$ compute-sanitizer --tool memcheck ./applications
========= ERROR SUMMARY: 0 errors

$ compute-sanitizer --tool racecheck ./applications
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
```
---

## 对比与取舍

| 对照 | 时间（本机） | 有效吞吐 | 结论 |
|---|---:|---:|---|
| 3×3 direct | 0.382 ms | 109.8 GB/s（逻辑） | 9 倍复用 + L1，halo 32.8% 不划算 |
| 3×3 shared | 0.430 ms | 19.5 GB/s（逻辑） | 搬运 + 屏障吃掉收益，本机没有赢 |
| 5×5 direct | 0.459 ms | 118.9 GB/s（逻辑） | 25 倍复用，但每次都读 global |
| 5×5 shared | 0.354 ms | 11.8 GB/s（逻辑） | halo 68.75%，但 25 倍复用摊薄，反超 |
| 5-point SpMV | 0.227 ms | 55.3 GB/s（逻辑） | 行长均匀，row-per-thread 接近最优 |
| skew SpMV | 0.064 ms | 17.1 GB/s（逻辑） | 行长 1..64，warp 等最长行，带宽下降 |
| 网格 BFS | 7.915 ms | 30.92 Medges/s | 直径 510，层同步多 |
| 随机 BFS | 3.302 ms | 484.59 Medges/s | 直径 6，frontier 大，并行度高 |

两个容易被误读的数字：

1. **卷积的 109.8/118.9 GB/s 是逻辑字节**。direct 每个输出读 `K²` 个输入，但相邻输出大量命中 L1/L2；实际 DRAM 流量远小于逻辑流量。不要拿它和 112.1 GB/s 的 DRAM 峰值直接比较，更不要因为超过峰值就说“硬件坏了”。
2. **偏斜 SpMV 的 17.1 GB/s 不是“矩阵太小所以慢”**。它的 `nnz` 只有 133,120，逻辑字节约 1.1 MiB，工作集接近 L2；但每行的长度差异让 warp 的 lane 大量空转。看每 nnz 的有效吞吐，而不是只看总时间。
---

## 踩雷集锦

### 1. “shared 卷积的下标只要在 global 下标上减 R”

**错误直觉**：shared tile 存的是原图，所以输出 `(y,x)` 的窗口起点还是 `(y-R,x-R)`。

**正确认识**：shared tile 的原点已经是 `(y0-R, x0-R)`，输出 `(y,x)` 对应 shared 的 `(threadIdx.y+R, threadIdx.x+R)`；窗口起点是 `(threadIdx.y, threadIdx.x)`。再减一次 `R` 会整体偏移，边界还会读越界。用 `compute-sanitizer` 跑 `1×8`、`8×1` 能快速抓住。

### 2. “卷积用了 shared 就一定比 direct 快”

**错误直觉**：shared 是“更快的 memory”，所以 shared 版应该赢。

**正确认识**：shared 版多了 halo 搬运、`__syncthreads()`、地址计算。3×3 在 `32×8` tile 上 halo 多 32.8%，本机 direct 0.382 ms、shared 0.430 ms，direct 赢；5×5 的 25 倍复用把 68.75% 的 halo 摊薄，shared 才反超。先算复用倍数和 halo 比例，再决定。

### 3. “SpMV 的有效带宽超过 112 GB/s，说明算错了”

**错误直觉**：本机 DRAM 峰值 112.1 GB/s，任何超过它的数字都是错的。

**正确认识**：你算的是逻辑字节，不是 DRAM 字节。小矩阵整个在 1 MiB L2 里，L2 带宽远高于 DRAM；逻辑带宽超过 112 GB/s 很正常。报告时要写“逻辑 GB/s”并给出工作集大小，否则读者会把它当 DRAM 带宽。

### 4. “BFS 的邻居用普通写就行，反正同一层不会重复”

**错误直觉**：同一层的顶点互不依赖，写 `dist[v]=level` 不会冲突。

**正确认识**：不同 frontier 顶点可能共享同一个邻居。普通写会让多个线程都追加 `v`，`next` 出现重复，后面的层指数级膨胀。必须用 `atomicCAS(&dist[v], -1, level)` 抢写；抢到的线程才 `atomicAdd` 追加。用 `racecheck` 和“故意去掉 atomicCAS”的版本对照，能看到重复。

### 5. “BFS 的 dist 初始化成 0 就行，源点也是 0”

**错误直觉**：源点距离 0，其他顶点也初始化 0，省一次 memset。

**正确认识**：`0` 会被当成“已访问”，BFS 一层就结束。未访问必须是 `-1`（或一个不会与真实距离冲突的哨兵），源点单独设 0。`cudaMemset(d_dist, 0xff, ...)` 把 `int` 全置 `-1`，再写源点。

### 6. “空输入/0 大小分配不会出问题”

**错误直觉**：`H=0`、`rows=0`、`n=0` 时，kernel 不干活，随便传指针就行。

**正确认识**：`cudaMalloc(0)` 可能返回错误或空指针；0 block launch 也可能被当成非法配置；`std::vector::data()` 在空 vector 上不保证可解引用。代码用 `std::max(n,1)` 分配、`n==0` 提前返回，所有边界用例都走显式的“skipped”分支。

### 7. “K 是偶数也能用同样的 `K/2` 居中”

**错误直觉**：`R=K/2` 对任意 K 都成立。

**正确认识**：偶数 K 没有唯一的中心像素，`K/2` 会让窗口偏向一侧，输出和“零填充同尺寸”的定义不一致。规格限定奇数 K；参考解答直接拒绝 `K%2==0`，而不是悄悄算一个偏移的结果。
---

## 延伸挑战（加分）

- **卷积可分离核**：把 5×5 高斯核拆成横向 + 纵向两趟，比较计算量（25→10 次乘加）和额外内存流量；解释为什么在本机上两趟不一定更快。再试 `64×8`、`64×16` tile，找 5×5 的最优 tile。
- **SpMV 负载均衡**：实现 warp-per-row 版本，在五点差分和 1..64 偏斜矩阵上对比；再实现按 nnz 切块的 merge-based 版本，报告 merge 查找和跨行写的代价。参考 Ch 17 的 warp 利用率模型，预测再实测。
- **BFS direction-optimizing**：加一个 bottom-up kernel，`frontier_size > N/16` 时切换；在 256×256 网格和 100k 随机图上测阈值，解释为什么网格图不一定适合 bottom-up。
- **端到端管线**：把卷积输出当作 SpMV 的 `x`，再把 SpMV 结果当作 BFS 的边权（或反过来），做一个三阶段管线；分别计时每个阶段和总时间，找出占比最大的阶段。
- **更大规模**：把网格 BFS 放大到 1024×1024，观察 2046 层 launch 的开销；把随机图放大到 1M 顶点，观察原子争用。注意 2 GiB 显存上限。
---

## 自我检核

- [ ] 能画出卷积 direct/shared 的 halo 图，并算出 `32×8` tile、`R=1/2` 的 halo 倍数。
- [ ] 能解释为什么 3×3 在本机 direct 更快，而 5×5 shared 反超；能说出至少两个影响因素。
- [ ] 能写出 CSR 的三个数组和 `rowPtr` 的长度关系，并能手算 512×512 五点差分的 `nnz`。
- [ ] 能解释 SpMV 的逻辑 GB/s 为什么会超过 DRAM 峰值，以及报告时该怎么写。
- [ ] 能写出 `atomicCAS` 抢访问权的 BFS 核心，并解释普通写为什么会重复入队。
- [ ] 能用 frontier 大小和图的直径解释网格 BFS 与随机 BFS 的吞吐差异。
- [ ] 能说出空输入、非方形、`nnz=0`、偶数 K 四类边界分别该怎么处理。
- [ ] 能比较自己的实现和参考解答，指出至少一处取舍差异（tile 大小、原子策略、计时方式）。

## 延伸阅读

- **PMPP 4th ed., Chapter 7 “Convolution: An Introduction to Constant Memory and Caching”**
  - 读什么：7.1–7.5 节，constant memory 广播、shared tiling、halo 与边界。
  - 学到什么：本章卷积部分的原始框架；对照本机“3×3 shared 不赢”的反例。
  - 前提：读完本课 Ch 6 的 shared memory 与 tiling。
- **PMPP 4th ed., Chapter 14 “Sparse Matrix Computation”**
  - 读什么：14.1–14.4 节，COO/CSR/ELL、row-based SpMV、负载不均。
  - 学到什么：CSR 的存储账和行切分的局限；本章的偏斜矩阵实验是它的本机版本。
  - 前提：理解 CSR 与 warp 执行模型。
- **PMPP 4th ed., Chapter 15 “Graph Traversal”**
  - 读什么：15.1–15.4 节，top-down/bottom-up BFS、frontier、方向切换。
  - 学到什么：本章 BFS 的原始框架；为什么长直径网格和短直径随机图表现差这么多。
  - 前提：读完本课 Ch 18 的 frontier 与 `atomicCAS` 讨论。
- **Bell & Garland, “Implementing Sparse Matrix-Vector Multiplication on Throughput-Oriented Processors”** — SC 2009
  - 读什么：row-based、ELL、HYB、merge-based 的对比实验。
  - 学到什么：为什么“按行分”在偏斜矩阵上会输；本章 1..64 偏斜矩阵的 17.1 GB/s 对应哪一类。
  - 前提：能读 GPU kernel 的访存与负载分析。
- **Beamer, Asanovic, Patterson, “Direction-optimizing Breadth-First Search”** — SC 2012
  - 读什么：第 3–5 节的 top-down/bottom-up 代价模型与切换启发式。
  - 学到什么：如何根据 frontier 大小换方向；本章的延伸挑战可以直接按这篇实现。
  - 前提：理解 BFS 与 CSR。

> 三个应用拼在一起，检查的是“看数据形状选映射”的能力：卷积看 halo，SpMV 看行长，BFS 看 frontier。下一章把视角从单个 kernel 拉到执行流：streams 如何重叠拷贝与计算，cluster 如何把多个 block 绑在一起共享 distributed shared memory。

→ [Ch 23 CUDA Streams 与异构集群：重叠、pinned memory、多 GPU](./23-streams-clusters.md)
