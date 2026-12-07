# Ch 24 — 动态并行：device 端 launch 的收益与代价

> **目标**：理解 CUDA 动态并行（Dynamic Parallelism，CDP）的执行模型：父 kernel 如何在 device 上启动子 kernel、父子之间怎么同步、launch 开销从哪里来。能在 sm_61 上写递归 child kernel，并用本机实验判断“什么时候 CDP 值得用，什么时候它一定更慢”。

> **环境**：Ubuntu 26.04，GTX 1050（GP107，Pascal，sm_61，5 SM，2 GiB，112.1 GB/s），CUDA 12.4.131。CDP 需要 `nvcc -O3 -arch=sm_61 -rdc=true -lineinfo`（`-rdc=true` 是硬性条件）。实验在 `/tmp/pmpp-lab/ch24/`，输出为本机实测；本章的 CDP 语义是 CDP1（sm_61），CDP2 在 sm_90 上的差异单独标注。

本章代码：`cdp_smoke.cu`（最小父子 launch）、`cdp_per_element.cu`（每元素一个 child）、`cdp_recursive.cu`（递归二分归约）、`cdp_launch_storm.cu`（launch 数量爆炸的失败例）。

---

## 为什么需要这个？

普通的 CUDA 程序由 host 决定 grid 形状：`kernel<<<grid, block>>>(...)`。但有些问题的形状在 host 提交时还不知道：

- 图遍历的 frontier 大小要等上一层跑完才知道；
- 自适应网格细化的哪些格子要加密，由 device 上的误差估计决定；
- 递归分割/快速排序的下一层分区大小，只有 device 算完当前层才清楚；
- 稀疏图的连通分量、树的遍历，深度和分支都不规则。

在这些场景里，host 只能“跑一层、拷回结果、再决定下一层”，每次都要 device→host 同步；或者把整个算法写成一个 persistent kernel，用原子队列自己调度工作。CDP 提供第三条路：让 device 上的父 kernel 直接启动子 kernel，把“决定形状”和“启动下一层”都留在 GPU 上。

PMPP 第 21 章把 CDP 放在“动态数据与不规则并行”之后，原因很直接：它解决的是**控制流的动态性**，不是吞吐。理解它的关键在于承认一个事实：device 端 launch 不是免费的，甚至比 host 端 launch 更贵。本章用三个实验把这个代价量化。

---

## 先建立直觉：包工头与临时工

host 是总包，父 kernel 是现场包工头，子 kernel 是临时工。包工头可以在现场决定“这块活需要 37 个人”，不需要打电话回总部；但每招一批临时工，都要填表、报备、等调度：

```
host
 │  launch parent
 ▼
parent grid ──launch──► child grid A
 │                      │
 ├──launch──► child B    └──launch──► grandchild
 │
 └── return（CDP1：等所有后代完成）
```

“现场决定”是 CDP 的价值，“每招一批都要填表”是 CDP 的成本。表填得越多（launch 次数越多）、每批活越短（child 计算量越小），包工头就越不划算。

---

## 底层机制：device runtime、launch queue 与父子同步

普通 CUDA 编译把 host 代码和 device 代码分开；CDP 需要 device 端也能调用 runtime API（`<<<>>>`、`cudaDeviceSynchronize`、`cudaMalloc` 等），所以必须开独立编译：

```
nvcc -O3 -arch=sm_61 -rdc=true file.cu -o file
```

`-rdc=true` 让编译器生成可重定位的 device 代码，并链接 device runtime（`cudadevrt`）。不开这个 flag，编译器在编译期就会拒绝 device 端 launch。下面是一个最小例子：

```cpp
__global__ void child(int* out) { *out = 42; }

__global__ void parent(int* out) {
  child<<<1, 1>>>(out);        // device 端 launch
}

int main() {
  int* d;
  cudaMalloc(&d, sizeof(int));
  cudaMemset(d, 0, sizeof(int));
  parent<<<1, 1>>>(d);
  cudaError_t e = cudaDeviceSynchronize();
  int h = 0;
  cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost);
  printf("sync=%s value=%d\n", cudaGetErrorString(e), h);   // sync=no error value=42
}
```

不开 `-rdc=true` 的编译输出（真实）：

```
cdp_smoke.cu(3): error: kernel launch from __device__ or __global__ functions requires separate compilation mode
            void parent(int* out){ child<<<1,1>>>(out); }
                                   ^
1 error detected in compilation of "cdp_smoke.cu".
```

### 父子同步的语义

CDP1（本章的 sm_61 语义）：

- device 端 launch 是**异步**的：父线程提交后继续执行，不会自动等子 kernel。
- 父 grid 的“完成”包括它启动的所有后代：host 对顶层 kernel 做 `cudaDeviceSynchronize()`，会等到整棵 launch 树结束。上面的 `value=42` 依赖这一点。
- 如果父 kernel 想在**自己退出前**读子 kernel 的结果，必须显式同步（`cudaDeviceSynchronize()` 或 stream/event 同步）。不同步就读，是竞态。
- device 端的 `cudaDeviceSynchronize()` 在 CUDA 11.6 起被标为 deprecated，在 compute_90+ 编译时被移除；新代码不应依赖它。

### 资源上限

官方文档（CUDA 12.4）给出的 CDP1 限制：

| 限制 | 数值 | 含义 |
|---|---:|---|
| 最大嵌套深度 | 24 | 超过这个深度的 launch 直接失败 |
| 默认 pending launch 槽位 | 2048 | 已提交但未开始执行的 launch/event 缓冲 |
| 默认同步深度 | 2 | 为显式父子同步预留的存储层数 |
| device runtime 内存足迹 | 每个同步层可达数百 MB（文档给出约 860 MB 的保守上界） | 深递归 + 显式同步会吃显存 |

`cudaLimitDevRuntimePendingLaunchCount`、`cudaLimitDevRuntimeSyncDepth` 可以调，但都必须在顶层 kernel launch 之前设置。调大 pending 槽位只改变“能排队多少”，不改变每次 launch 的延迟。

### 一次 device launch 的钱花在哪

host launch 和 device launch 都要经过“提交 → 排队 → 前端调度 → block 分发”，但 device launch 多了一层 device runtime：

```
host launch:
  host 线程 → CUDA driver → command buffer → GPU 前端 → block 分发

device launch:
  device 线程 → device runtime → launch queue（默认 2048 槽）
              → GPU 前端 → block 分发 → 子 grid
```

四段固定成本：runtime 调用、参数打包、队列管理、前端调度。它们与 child 的计算量无关，所以 child 越小，单位工作的开销越高。本机 1-thread child 约 3.7 µs，256-thread child 约 12.7 µs，差别主要来自子 grid 的调度和 block 分发，而不是“多算了多少”。

### 父 kernel 内读 child 结果：一个竞态

```cpp
__global__ void parent(int* out) {
  child<<<1, 1>>>(out);       // 异步提交
  *out += 1;                  // 错误：child 可能还没写
}
```

这段代码在父 kernel 内立刻读 `out`，但 child 只是“已提交”。CDP1 保证的是“host 在顶层同步后，整棵树都完成了”，不是“父 kernel 在 launch 后立刻能看到 child 的写”。要在父 kernel 内读，必须显式同步；而显式 device 同步在 sm_90+ 已被移除，所以这种写法不可移植。正确做法是把“读 child 结果”的工作放到 tail launch，或者干脆让 host 在整棵树结束后读。

### child 与父 block 争资源

子 grid 不会凭空多出 SM。父 block 只要还在常驻，就占着寄存器和 shared；child 要等父 block 释放资源，或者和父 block 共享剩余槽位。父 grid 越大、child 越多，调度器能在“父子之间”做的重叠越少。CDP 的并行度不是“父 grid + 子 grid 相加”，而是同一张 GPU 上的资源再分配。

---

## 实验 1：每元素一个 child kernel

先看最坏情况：父 kernel 的每个线程都启动一个 1-thread 子 kernel，每个子 kernel 只写一个元素。

```cpp
__global__ void child_one(float* out, int i) { out[i] = 2.0f * i + 1.0f; }

__global__ void parent_many(float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) child_one<<<1, 1>>>(out, i);
}
```

对照三组：host 循环 256 次 `child_one<<<1,1>>>`、CDP 一次父 kernel 启动 256 个子 kernel、以及一个普通 fused kernel。

本机实测（N=256，5 次中位数）：

```
N=256 (one child kernel per element)
  host loop  median=   0.307 ms  (N launches)
  CDP        median=   0.949 ms  (N child launches from one parent)
  fused      median=   0.003 ms  (1 launch)
  last value=511.0 (expect 511.0)
```

结果很直接：

- CDP 比 host 循环慢约 3.1×（0.949 / 0.307）。
- 两者都被 launch 开销支配：host 每次约 1.2 µs，CDP 每次约 3.7 µs。
- fused 一次 launch 只要约 3 µs，比 256 次 launch 快两个数量级。

这不是“CDP 实现得不好”，而是 device 端 launch 的现实：父 kernel 的线程要经过 device runtime 的 launch 队列，参数要复制，子 grid 要等调度。**child 的计算量小于几微秒时，launch 成本一定盖过收益。**

这个结论有一个限定：它是在“一个父 block、256 个线程各发一个 1-thread child”的配置下得到的。Practice D 换成 `parent<<<256,32>>>`（256 个父 block 并发，各自发一个 child）后，CDP 反而比 host 循环快 2.63×（0.126 ms vs 0.333 ms）。两组都是真跑，差别在父网格形状：多个 block 能把 device launch 并发推进队列，墙上时间不再等于 256 次延迟相加。所以别记“CDP 快/慢”，要记**launch 吞吐取决于父网格、child 大小和队列深度，必须按自己的形状测**。

---

## 实验 2：递归二分归约

换一个更像 CDP 适用场景的例子：递归把数组对半切，直到每段不超过 8192 个元素，再用一个 block 做局部归约，`atomicAdd` 到总和。

```cpp
__global__ void cdp_sum(const float* a, int n, float* out) {
  if (n <= THRESHOLD) { block_sum(a, n, out); return; }
  int mid = n / 2;
  if (threadIdx.x == 0) {                 // 关键：只让一个线程 launch
    cdp_sum<<<1, 256>>>(a, mid, out);
    cdp_sum<<<1, 256>>>(a + mid, n - mid, out);
  }
}
```

`threadIdx.x == 0` 不是可选的。device 端 launch 是**每线程**语义：如果 256 个线程都执行这两条 launch，就会产生 512 个子 kernel；下一层再乘 256，很快变成 launch 风暴。第一次写这个例子时漏了这个 guard，程序 60 秒没有返回——这不是死锁，是 launch 数量指数爆炸。

对照：host 端用同样的递归结构逐个 launch；以及一个常规的两遍归约（pass1 分块求和，pass2 收尾）。

本机实测（N=1,048,576，threshold=8192，5 次中位数）：

```
N=1048576 threshold=8192  (CPU double ref=1048821.822278)
  host recursive launches median=   0.516 ms  sum=1048822.000000  relerr=1.69e-07
  CDP recursive          median=   3.235 ms  sum=1048822.000000  relerr=1.69e-07
  two-pass reduction     median=   0.060 ms  sum=1048821.750000  relerr=6.89e-08
```

三组结果都正确（相对误差约 1.7e-7），但速度差很大：

| 方案 | 时间 | 相对 CDP | launch 次数 | 说明 |
|---|---:|---:|---:|---|
| host 递归 launch | 0.516 ms | 0.16× | 255 | host 端逐层提交 |
| CDP 递归 | 3.235 ms | 1.00× | 255 | device 端逐层提交 |
| 两遍归约 | 0.060 ms | 0.019× | 2 | 规则的固定形状 |

CDP 比 host 递归慢 6.3×，比两遍归约慢约 54×。递归树有 7 层，总共 255 次 launch；CDP 每次约 12.7 µs，host 每次约 2.0 µs。**同样的 launch 次数，device 端更贵**；而两遍归约只用 2 次 launch，根本没有必要递归。

这个实验也说明：CDP 的价值不在“并行度”——递归树的叶子本来就可以用一次 grid 覆盖；它的价值只在“下一层的形状必须由 device 决定”。归约的形状是固定的，所以 CDP 是错误工具。

---

## 失败例：launch 风暴

把“每个线程都 launch”的错误放大到两层，能看到开销的量级：

```cpp
__global__ void leaf() { }
__global__ void mid()  { leaf<<<1, 1>>>(); }      // 256 threads -> 256 leaves
__global__ void top()  { mid<<<1, 256>>>(); }     // 256 threads -> 256 mids
```

`top<<<1,256>>>` 启动 256 个 `mid`，每个 `mid` 的 256 个线程又各启动一个 `leaf`，总共 65,536 个空 kernel。本机：

```
sync: no error
65,536 empty child kernels: 229.765 ms (3.51 us each)
```

65,536 个空 kernel 花了约 230 ms，平均约 3.5 µs 一个。空 kernel 没有任何计算，时间全是 launch 和调度。这里没有触发 pending 上限，因为子 kernel 开始执行后会释放槽位；如果 launch 速度持续高于执行速度，队列才会填满。把它换成递归里的 256 路分支，就是前面 60 秒不返回的那次事故。

`compute-sanitizer --tool memcheck` 对本章的 per-element 和递归例子都报告 0 errors；它们没有内存错误，只是**性能错误**。工具抓不到“launch 太多”，要用计时和 launch 计数自己抓。

```
$ compute-sanitizer --tool memcheck ./cdp_recursive
========= ERROR SUMMARY: 0 errors
$ compute-sanitizer --tool memcheck ./cdp_per_element
========= ERROR SUMMARY: 0 errors
```

---

## 成本模型：把 launch 次数乘出来

把一次 CDP 运行的总时间拆成三项：

```
T ≈ T_work + N_launch × t_launch + T_sync
```

- `T_work`：所有 child 真正干活的时间（理想情况下可以并行）；
- `N_launch × t_launch`：launch 的固定成本，串行叠加；
- `T_sync`：父子同步、队列管理和尾部等待。

用递归归约的数字代入：`N_launch=255`，本机 `t_launch≈12.7 µs`，仅 launch 一项就是 `255 × 12.7 µs ≈ 3.24 ms`，和实测的 3.235 ms 几乎完全吻合。换句话说，这个例子里 CDP 的时间几乎全是 launch，归约本身的工作被完全淹没。

这个模型也解释了为什么“把 child 做大”有用：`T_work` 随 child 工作量增长，而 `N_launch × t_launch` 不变；当 `T_work` 远大于 launch 项时，CDP 才开始划算。判断阈值时，先估 `t_launch`，再问“每个 child 的工作能不能把它摊到 10% 以下”。

---

## 什么时候值得用

把 CDP 当成“device 端的控制流工具”，而不是“性能优化工具”。判断顺序：

1. **形状是否真的只能由 device 决定？** 如果 host 能算出 grid，直接用 host launch 或 fused kernel。
2. **每次 child 的计算量是否远大于 launch 开销？** 本机 device launch 约 4–13 µs；若 child 只跑几微秒，CDP 一定亏。按 10% 开销估算，child 至少要几十到上百微秒。
3. **launch 次数是否可控？** 递归深度 7 层、255 次 launch 已经让 CDP 慢 6×；更深的树要考虑 persistent kernel。
4. **是否可以用规则算法替代？** 归约、scan、排序都有固定形状的多遍实现；不要为了“动态”而动态。

| 场景 | CDP 是否合适 | 原因 / 替代 |
|---|---|---|
| 每元素一个 child | 否 | launch 风暴；用 fused kernel |
| 规则归约/scan | 否 | 两遍/多遍固定 grid 更快（Ch 12、Ch 13） |
| 递归分割、深度由数据决定 | 有条件 | child 足够大、深度有限时可用；否则 persistent kernel |
| BFS 的 frontier 扩展 | 有条件 | frontier 大小 device 才知道；但 Ch 18 的 persistent/方向优化通常更快 |
| 自适应网格细化 | 有条件 | 每个 cell 决定是否加密，适合表达；注意 launch 数和负载均衡 |
| 图/树的动态遍历 | 有条件 | 分支不规则；优先考虑 work queue + atomic |

一句话：**CDP 买到的是“不用回 host 就能决定下一层”，付出的是一次 device launch 的固定成本。** 当这个成本占比很高时，收益为负。

---

## 对比与取舍

| 方案 | 本机数据 | 适用 | 代价 |
|---|---|---|---|
| host 循环 launch | 0.307 ms / 256 次 | 形状已知、次数少 | host 往返、同步 |
| CDP 每元素 child | 0.949 ms / 256 次 | 几乎不适用 | device launch 开销 |
| CDP 递归 | 3.235 ms / 255 次 | 数据依赖的递归 | 比 host 递归更贵 |
| host 递归 launch | 0.516 ms / 255 次 | 形状可由 host 逐步决定 | 每层要 host 参与 |
| 两遍归约 | 0.060 ms / 2 次 | 规则归约 | 需要额外缓冲 |
| persistent kernel + 队列 | 取决于实现 | 不规则、大量小任务 | 实现复杂、需全局同步设计 |

---

## 踩雷集锦

### 1. “CDP 会把递归自动变快”

**错误直觉**：device 端 launch 更接近数据，所以比 host 端快。

**正确认识**：本机 CDP 每次 launch 约 3.7–12.7 µs，host 约 1.2–2.0 µs；同样 255 次 launch，CDP 慢 6.3×。CDP 解决的是“能不能在 device 上决定形状”，不是“launch 得更快”。

### 2. “每个线程都可以独立 launch，不用担心数量”

**错误直觉**：`<<<>>>` 写在 kernel 里，每个线程执行一次很自然。

**正确认识**：device 端 launch 是每线程语义。256 个线程各 launch 一次就是 256 个子 kernel；两层就是 65,536 个。用 `if (threadIdx.x == 0)` 把 launch 收敛到一个线程，或者改用 work queue。

### 3. “父 kernel 退出前可以随便读 child 的结果”

**错误直觉**：子 kernel 是父 kernel 启动的，父 kernel 自然能看到结果。

**正确认识**：device 端 launch 是异步的。父 kernel 内要读 child 输出，必须显式同步；CDP1 的“父 grid 完成包含后代”只保证 host 在顶层同步后能看到结果，不保证父 kernel 在启动后立刻能看到。显式 device 同步在 sm_90+ 已被移除，新代码应避免依赖。

### 4. “不加 `-rdc=true` 也能编译，运行时再说”

**错误直觉**：CDP 只是 runtime 行为，编译 flag 不重要。

**正确认识**：不开 `-rdc=true` 直接在编译期报错（本章开头的真实输出）。它需要独立编译和 device runtime 链接，不是可选的优化开关。

### 5. “嵌套深度只受显存限制”

**错误直觉**：只要显存够，递归多深都行。

**正确认识**：最大嵌套深度是 24；默认 pending launch 槽位 2048；默认同步深度 2；显式同步的每一层还可能预留数百 MB。深递归会在多个维度同时撞墙。

### 6. “sm_90 上 CDP 和 sm_61 一样”

**错误直觉**：CDP 是 CUDA 的老功能，新卡上语义不变。

**正确认识**：CDP2（sm_90+）把 launch 做得更异步，父子之间不再有隐式可见性；device 端 `cudaDeviceSynchronize()` 在 compute_90+ 编译时被移除。跨代移植要重读当前版本的 CDP 文档，不能照搬 CDP1 代码。

---

## 进阶：再往深一层

**CDP2 的三种 launch 模式（guided：本机 sm_61 无法验证）**。CUDA 12 文档给出 fire-and-forget、tail launch、sibling launch：fire-and-forget 提交后立即独立执行；tail launch 在当前 grid 完成后执行，用来安全地读取子 grid 的结果；sibling 用于设备端 graph 的并行分支。它们改变的是“父子完成顺序”，不改变 launch 的固定成本。

**死锁边界**。如果父 kernel 显式等待子 kernel，而父 block 已经占满所有 SM，子 kernel 就永远拿不到执行资源。5 个 SM 的卡上启动 5 个父 block、每个都 `cudaDeviceSynchronize()`，就是一个可构造的死锁。规避方式：限制父 grid 的常驻 block 数、让父 block 不等待、或改用 persistent kernel。本章的递归例子不等待，所以不会死锁。

**persistent kernel 作为替代**。把工作项放进全局队列，固定数量的 block 用 `atomicAdd` 领任务，直到队列空。它没有 launch 开销，负载均衡也好，代价是要自己设计队列、终止条件和全局同步。Ch 18 的 BFS 已经展示过这个思路；对“大量小而不规则的任务”，persistent kernel 通常比 CDP 更稳。

**CUDA Graphs 解决的是另一半**。CDP 减少 host 往返，但不减少 device launch；CUDA Graphs 把 host 端的多次 launch 折叠成一次 replay，减少 host 提交成本。两者解决不同的问题，不能互相替代。

---

## 动手练习

1. **测 launch 开销随 child 工作量的变化**：让 `child_one` 每个元素做 0、10、100、1000 次 FMA，画“child 工作量 → CDP 相对 fused 的倍率”。找出 CDP 开始不亏的拐点。
2. **扫递归阈值**：把 `THRESHOLD` 从 1024 改到 65536，记录 CDP 与 host 递归的时间、launch 次数。解释为什么阈值越大，CDP 越接近 host。
3. **复现 launch 风暴**：去掉递归例子里的 `threadIdx.x == 0`，把 N 调小到 4096、threshold=1024，观察时间；再用 `cudaLimitDevRuntimePendingLaunchCount` 调整队列，看错误/时间怎么变。
4. **设计一个 BFS 的 CDP 版本**：每层父 kernel 根据 frontier 大小启动子 kernel。写出 launch 次数和每层工作量的估算，再和 Ch 18 的 direction-optimizing/persistent 版本比较，说明你会选哪个。

<details>
<summary>练习 2 的参考方向（先自己跑，再展开）</summary>

阈值越大，叶子越少，launch 次数按 `2^(levels)-1` 下降；但每个叶子的串行工作量变大，并行度下降。CDP 的固定开销被摊薄，时间会先降后升，最优点通常在“叶子数刚好覆盖 SM、每个叶子仍有足够工作”的位置。host 递归的曲线形状类似，但每次 launch 更便宜，最优点会偏向更小的阈值。

</details>

---

## 本章重点整理

- CDP 让 device 端启动子 kernel，必须 `-rdc=true`；不开会在编译期报错。
- device 端 launch 是异步的；CDP1 的父 grid 完成包含所有后代，host 顶层同步后才能看到整棵树的结果。
- 本机 launch 成本：host 约 1.2–2.0 µs，CDP 约 3.7–12.7 µs；child 计算量太小时 CDP 一定更慢。
- 每元素一个 child：CDP 0.949 ms，host 循环 0.307 ms，fused 0.003 ms；CDP 慢 3.1×。
- 递归归约：CDP 3.235 ms，host 递归 0.516 ms，两遍归约 0.060 ms；CDP 慢 6.3×。
- launch 风暴：65,536 个空 kernel 约 230 ms（约 3.5 µs 一个）；递归里漏掉 `threadIdx.x == 0` 会让 launch 数指数增长。
- 限制：嵌套深度 24、默认 pending 2048、默认同步深度 2、显式同步的显存足迹可达数百 MB。
- CDP 是控制流工具；规则形状用多遍 kernel，不规则大量小任务优先 persistent kernel/work queue。

## 自我检核

- [ ] 能解释 `-rdc=true` 为什么是 CDP 的硬性条件，以及不开时会发生什么。
- [ ] 能画出父 grid、子 grid、host 同步三者的完成顺序，并指出父 kernel 内读 child 结果需要什么。
- [ ] 能用自己的话解释“device launch 是每线程语义”，并写出防止 launch 风暴的 guard。
- [ ] 能根据本机 launch 开销，估算一个 child 至少要做多少工作才值得用 CDP。
- [ ] 能解释为什么递归归约用 CDP 比两遍归约慢 50 倍以上。
- [ ] 能说出 CDP 的四个资源限制，以及深递归会在哪一维先撞墙。
- [ ] 能说出 CDP2 与 CDP1 在父子可见性上的关键差异。
- [ ] 拿到一个“形状由 device 决定”的问题，能比较 CDP、persistent kernel、host 往返三种方案。

## 延伸阅读

- **PMPP 4th ed., Chapter 21 “CUDA Dynamic Parallelism”**
  - 读什么：21.1–21.4，device 端 launch、父子同步、嵌套与性能讨论。
  - 学到什么：本章机制的教材版；原书对适用场景的边界有更完整的案例。
  - 前提：读完 Ch 5–7 和 Ch 12 的归约。
- **CUDA C++ Programming Guide 12.4，Dynamic Parallelism 一节（含 CDP1/CDP2）**
  - 读什么：launch 语义、nesting/synchronization depth、pending launch、CDP2 的 tail/fire-and-forget。
  - 学到什么：官方语义与限制的精确来源；本章数字对应的规则都在这里。
  - 前提：能写基本 CUDA kernel。
- **NVIDIA Technical Blog，“CUDA Dynamic Parallelism API and Principles”**
  - 读什么：CDP 的设计动机、API 用法和早期案例。
  - 学到什么：为什么 NVIDIA 在 Kepler 上引入它，以及最初的性能预期。
  - 前提：读完本章；注意文章年代较早，限制以当前文档为准。
- **Merrill & Garland，“Single-Pass Parallel Prefix Scan with Decoupled Look-back”**
  - 读什么：用一次 kernel 完成 scan 的 look-back 机制。
  - 学到什么：不靠递归 launch、也不靠多遍 kernel 的第三种组织方式；理解“动态”不等于“必须 CDP”。
  - 前提：读完 Ch 13 的 scan。
- **CUDA C++ Programming Guide 12.4，CUDA Graphs 一节**
  - 读什么：graph capture、instantiate、replay。
  - 学到什么：host 端 launch 开销的另一种解法；与 CDP 的 device launch 成本对照。
  - 前提：读完本章与 Ch 23 的 stream 部分。

> 下一章把视角从“怎么启动”拉到“硬件还放松了哪些约束”：`cp.async`、TMA、thread block cluster、warp specialization，以及 Blackwell 这一代把 tile 和 occupancy 的账改成了什么样。

→ [Ch 25 高级实践与未来演进：`cp.async`、TMA、cluster、Blackwell](./25-advanced-practices-future.md)
