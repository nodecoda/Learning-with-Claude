# Ch 27 — 从 PMPP 到编译器：PTX/SASS、Triton/MLIR 与 tiling 合法性

> **目标**：把 PMPP 的执行模型接到编译器的三层表示：CUDA C++ → PTX → SASS，以及 Triton/MLIR 的 TTIR → TTGIR → LLVM IR → PTX。学完你能看懂一个 kernel 编译后 shared memory tiling、reduction、coalescing 分别变成了哪些指令；能判断一次 tiling/layout 变换是否合法；能用这套语言回答“编译器到底帮你做了什么、没做什么”。

> **环境**：CUDA 12.4.131，GTX 1050（sm_61）。PTX/SASS 片段由 `nvcc -arch=sm_61 -ptx`、`ptxas -v`、`cuobjdump -sass` 本机生成；Triton 产物来自 `/data/nvgpu/triton-pipeline/out`（sm_61 上已实测）。Tensor Core / sm_80+ 指令在本章只做静态说明，不假装运行。

---

## 为什么需要这个？

PMPP 教你“把数据搬进 shared memory，让同一个 block 的线程复用”。但你在面试或工程里会碰到更细的问题：

- 我写了 `__shared__ float As[32][32]`，编译器生成的是 `LDS`/`STS` 还是别的？为什么循环里还有 `BAR.SYNC`？
- 我说这个循环“已经 coalesced”，PTX/SASS 里怎么验证？`LDG.E.128` 和 `LDG.E` 差在哪？
- Triton 的 `tl.dot` 在 sm_61 上没有 Tensor Core，最后降成了什么？为什么仍然能跑？
- 我想把 `for k` 循环 tiling，怎么知道这个变换合法？边界、依赖、别名各自要看什么？
- 编译器为什么没把我写的 reduction 变成 warp shuffle？它在保守什么？

这些问题在 PMPP 的模型层里没有答案，因为 PMPP 停在“硬件怎么执行”；编译器层要回答“你的意图怎么变成这些指令”。这一章是两者的接口。

---

## 先建立直觉：同一个 kernel 的三层表示

```
CUDA C++（你的意图）
   │  nvcc 前端 / NVVM IR
   ▼
PTX（虚拟 ISA + 契约）
   │  ptxas（寄存器分配、指令选择、调度）
   ▼
SASS（真实机器码）
   │  GPU 执行
   ▼
SM 上的 warp / LDG / FFMA / BAR

另一条路：
Triton Python → TTIR（tensor 级）→ TTGIR（layout 级）→ LLVM IR → PTX → SASS
MLIR → gpu/nvgpu dialect → NVVM → LLVM IR → PTX → SASS
```

**关键认知**：PTX 不是“汇编”，它是 NVIDIA 定义的虚拟 ISA 与 ABI 契约；`ptxas` 才做寄存器分配、指令选择和调度。你在 CUDA C++ 里写的 tiling，到了 PTX 是 `ld.shared`/`st.shared`/`bar.sync`；到了 SASS 是 `LDS`/`STS`/`BAR.SYNC`。Triton 的 `tt.reduce` 到了 LLVM IR 是 `llvm.nvvm.shfl.sync.bfly`，到了 PTX 是 `shfl.sync.bfly`。

这三层各有各的“看不到”：

| 层 | 能看到 | 看不到 |
|---|---|---|
| CUDA C++ | 你的算法、tile 大小、循环结构 | 寄存器分配、指令调度、实际访存宽度 |
| PTX | 虚拟寄存器、地址空间、`ld.global`/`ld.shared`、`bar.sync` | 真实寄存器编号、stall、dual issue |
| SASS | 真实指令、寄存器、scoreboard、访存宽度 | 算法意图、循环边界（被展开/重排后） |

性能分析要跨层对照：**在 C++ 层改一个变量，在 PTX/SASS 层看它变成了什么**。

---

## 第一层：PTX 是契约，不是机器码

把 Ch 0 的 SAXPY 编译成 PTX：

```bash
nvcc -O3 -arch=sm_61 -ptx saxpy.cu -o saxpy.ptx
```

核心片段（本机输出，省略参数加载）：

```ptx
.visible .entry _Z5saxpyfPKfPfi(...)
{
    .reg .pred  %p<2>;
    .reg .f32   %f<5>;
    .reg .b32   %r<6>;
    .reg .b64   %rd<8>;

    mov.u32     %r3, %ctaid.x;
    mov.u32     %r4, %ntid.x;
    mov.u32     %r5, %tid.x;
    mad.lo.s32  %r1, %r3, %r4, %r5;
    setp.ge.s32 %p1, %r1, %r2;
    @%p1 bra    $L__BB0_2;

    cvta.to.global.u64 %rd3, %rd2;
    cvta.to.global.u64 %rd4, %rd1;
    mul.wide.s32       %rd5, %r1, 4;
    add.s64            %rd6, %rd4, %rd5;
    ld.global.f32      %f2, [%rd6];
    add.s64            %rd7, %rd3, %rd5;
    ld.global.f32      %f3, [%rd7];
    fma.rn.f32         %f4, %f2, %f1, %f3;
    st.global.f32      [%rd7], %f4;
$L__BB0_2:
    ret;
}
```

逐行读：

- `mov %ctaid.x / %ntid.x / %tid.x`：从特殊寄存器读 block id、block 维度、thread id。PTX 层就把“线程索引”暴露给你。
- `mad.lo.s32`：`blockIdx.x * blockDim.x + threadIdx.x`，一条乘加。
- `setp.ge` + `@%p1 bra`：边界检查变成 predicate + 分支。
- `cvta.to.global`：把 generic 指针转换成 global 地址空间。PTX 有地址空间概念（`.global`/`.shared`/`.local`），Ch 6 的“数据在哪里”在这里变成显式指令。
- `ld.global.f32`：一次 4 字节全局读。**没有向量化**，因为每个线程只读一个 float。
- `fma.rn.f32`：round-to-nearest 的 FMA；`rn` 是舍入模式，Ch 8 的数值行为在这里。
- `st.global.f32`：写回。

**PTX 层能验证的事**：

1. 循环有没有被展开（看 `bra` 和重复的 `ld`）。
2. 访存是不是 `ld.global.v4.f32`（向量化）还是标量。
3. shared memory 访问是不是 `ld.shared`/`st.shared`，同步是不是 `bar.sync`。
4. 有没有 `ld.local`（spill）——这是性能警报。

**PTX 层不能验证的事**：真实寄存器编号、stall、dual issue、L1 命中。那些要下到 SASS。

---

## 第二层：ptxas 与 SASS——tiling 变成了什么

用 `/data/nvgpu/src/08_matmul.cu` 的 tiled 版本：

```bash
nvcc -O3 -arch=sm_61 -Xptxas -v -c 08_matmul.cu -o matmul.o
```

本机输出：

```
ptxas info    : Compiling entry function '_Z12matmul_tiledPKfS0_Pfi' for 'sm_61'
ptxas info    : Function properties for _Z12matmul_tiledPKfS0_Pfi
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 8192 bytes smem, 348 bytes cmem[0]
```

**怎么读**：

- **32 registers/thread**：block 是 16×16=256 线程，每 block 用 `32×256 = 8192` 寄存器；65536/8192 = 8 个 block/SM，线程上限 2048/256 = 8，两者一致 → occupancy 上限 100%（shared 也允许 8 个 block：8×8192 = 64 KiB < 96 KiB）。
- **8192 bytes smem**：`As[32][32] + Bs[32][32]` = 2 × 1024 × 4 = 8192。PTX/SASS 的资源账单和你在 C++ 里声明的一致。
- **0 spill**：寄存器够用。如果 tile 再大、每线程累加器再多，可能出现 spill，性能会断崖。

SASS 里 tiling 的骨架（本机 `cuobjdump -sass`，节选）：

```
LDG.E.CI R16, [R10] ;          // 从 global 读 A tile
LDG.E.CI R18, [R10+0x40] ;
LDG.E.CI R28, [R8] ;           // 从 global 读 B tile
...
STS [R23+0x1000], R16 ;        // 写 shared（A）
STS [R23+0x1040], R18 ;
STS [R23+0x1800], R28 ;        // 写 shared（B）
...
BAR.SYNC 0x0 ;                 // __syncthreads()
MEMBAR.CTA ;
LDS.U.32  R11, [R24+0x1000] ;  // 从 shared 读
LDS.U.128 R12, [R25] ;         // 128-bit shared 读（4 个 float）
FFMA R10, R11, R12, R17 ;      // 累加
FFMA R12, R12, R9, R19 ;
```

这张图和 PMPP 的 tiling 叙事一一对应：

| C++ / PMPP 概念 | PTX | SASS |
|---|---|---|
| `As[ty][tx] = A[...]` | `st.shared` | `STS` |
| `__syncthreads()` | `bar.sync` | `BAR.SYNC` |
| `As[ty][k]` 读 | `ld.shared` | `LDS` |
| `acc += a*b` | `fma.rn.f32` | `FFMA` |
| global 读 | `ld.global` | `LDG` |
| 128-bit 向量读 | `ld.shared.v4` | `LDS.U.128` |

**编译器帮你做的**：把二维数组线性化成 shared 地址、把连续的 shared 读合并成 `LDS.U.128`、把 FMA 调度进流水线、把循环展开。
**编译器没帮你做的**：选择 tile 大小、决定 padding、消除 bank conflict、决定是否用 `cp.async`。这些是算法/架构决策，PMPP 的模型层负责。

> 一个常见误解：看到 `LDS.U.128` 就以为“编译器自动优化了 bank conflict”。128-bit 读只是把 4 个连续 float 打包，是否 conflict 取决于 32 个 bank 的映射。Ch 7 的 padding 实验（25.8 → 49.2 → 73.3 GB/s）才是冲突是否消除的证据。

---

## 第三层：Triton/MLIR——同一件事的更高层表示

### Triton 的 softmax 管线

`/data/nvgpu/triton-pipeline` 把一个 row-wise softmax（4096×1024，fp32）从 Triton 降到 cubin，产物在 `out/`。本机实测的关键片段：

**TTIR（tensor 级）**：

```mlir
%x_5 = tt.load %x_4, %mask_0, %x : tensor<1024x!tt.ptr<f32>>
%value = "tt.reduce"(%x_5) <{axis = 0 : i32}> ({
  tt.reduce.return %value_10 : f32
})
%num = math.exp %x_6 : tensor<1024xf32>
%den = "tt.reduce"(%num) <{axis = 0 : i32}> ({
  tt.reduce.return %den_10 : f32
})
```

TTIR 只表达“对一个 1024 元素的 tensor 做 reduce”，不决定 layout。这正是 PMPP 的 reduction 模式在 tensor 层的形态：`max` 和 `sum` 两个 reduce。

**TTGIR（layout 级）**：

```mlir
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32],
                          warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:61"}
```

`#blocked` 把 1024 个元素分给 4 个 warp × 32 线程：每个线程先拿 8 个连续元素（`sizePerThread=1` 加循环），warp 内连续，跨 warp 连续。这个 layout 决定了：
- global load 是否 coalesced；
- reduction 是否需要 `shfl.sync` + `bar.sync`；
- 写回是否连续。

**LLVM IR（接近硬件）**：

```llvm
%59 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %58, i32 16, i32 31)
%63 = tail call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %62, i32 8, i32 31)
...
tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
%102 = tail call float @llvm.nvvm.ex2.approx.f32(float %101)
```

**PTX（契约）**：

```ptx
.version 8.4
.target sm_61
.reqntid 128
shfl.sync.bfly.b32 %r37, %r36, 16, 31, -1;
bar.sync 0;
ex2.approx.f32 %r68, %r67;
```

**这条链把 PMPP 的概念逐一落地**：

| PMPP 概念 | Triton/MLIR 表示 | 最终指令 |
|---|---|---|
| reduction | `tt.reduce` | `shfl.sync.bfly` + `bar.sync` |
| softmax 的 exp | `math.exp` | `ex2.approx.f32`（近似） |
| tiling / layout | `#ttg.blocked` | 地址计算 + `LDG`/`STS` |
| coalescing | blocked layout 的 `order` | `LDG.E` 宽度/连续性 |
| 跨 warp 归约 | `tt.reduce` 的 axis | shared + `bar.sync` |

**一个重要的观察**：Triton 在 sm_61 上没有 Tensor Core，`tl.dot` 会降成 FMA 循环；softmax 没有 dot，所以这条链主要是 `shfl` + `ex2` + 向量化 load/store。资源账单（`cuobjdump --dump-resource-usage`）是 `REG:26 STACK:0 SHARED:0 LOCAL:0`，与 Triton 自带 ptxas 的产物一致（该工作区已验证两个 cubin 逐位相同）。这说明：**高层 DSL 最终仍要落到同一套 PTX/SASS 契约**，PMPP 的模型没有过时。

### MLIR 的 GPU/NVGPU 方言

`/data/nvgpu/mlir-nvgpu/vector_add.mlir` 是一个最小端到端例子：

```mlir
gpu.module @kernels {
  gpu.func @vector_add(%a: memref<1024xf32>, %b: memref<1024xf32>,
                       %c: memref<1024xf32>) kernel {
    %tx = gpu.thread_id x
    %bx = gpu.block_id x
    %bd = gpu.block_dim x
    %base = arith.muli %bx, %bd : index
    %i = arith.addi %base, %tx : index
    %va = memref.load %a[%i] : memref<1024xf32>
    %vb = memref.load %b[%i] : memref<1024xf32>
    %s = arith.addf %va, %vb : f32
    memref.store %s, %c[%i] : memref<1024xf32>
    gpu.return
  }
}
```

它和 CUDA C++ 的对应关系是直接的：

| CUDA C++ | MLIR GPU dialect |
|---|---|
| `threadIdx.x` | `gpu.thread_id x` |
| `blockIdx.x` | `gpu.block_id x` |
| `blockDim.x` | `gpu.block_dim x` |
| `__shared__` | `gpu.shared_memory` / memref 地址空间 |
| `__syncthreads()` | `gpu.barrier` |
| `<<<grid, block>>>` | `gpu.launch_func blocks in (...) threads in (...)` |

`nvgpu` dialect 在这之上补 NVIDIA 特有的信息（warp 级操作、`ldmatrix`、`mma`、`cp.async` 等）。Ch 22 的 Tensor Core 和 Ch 25 的现代特性，在 MLIR 里就是这些 op 的 lowering。

---

## 编译器视角的四个问题

### 1. tiling 合法性：不是所有循环都能切

一个循环 nest 可以 tiling，前提是切分后语义不变。需要检查：

- **依赖距离**：如果迭代 `i` 依赖 `i-1`，把 `i` 切成 block 后，跨 block 的依赖还在不在？
- **边界**：`N` 不是 tile 的整数倍时，尾块要加守卫；否则越界。
- **别名**：`A` 和 `B` 是否可能指向同一块内存？如果是，tiling 可能改变读写顺序。
- **同步**：跨 tile 的共享数据是否需要 `bar.sync` 或更重的同步？

以 stencil 为例：

```c
// 1D 5 点 stencil：out[i] = in[i-2] + in[i-1] + in[i] + in[i+1] + in[i+2]
// 切成 tile 后，每个 tile 需要读 halo（左右各 2 个元素）
```

halo 是 tiling 的“额外开销”：tile 越大，halo 占比越小；但 tile 太大又会让 shared memory/occupancy 下降。Ch 10 会用实测找这个平衡点。

### 2. layout 与 coalescing：编译器不会替你选 layout

Triton 的 `#blocked` layout、MLIR 的 `memref` layout、CUDA 的 `__restrict__` 和 `__ldg`，本质都在回答“哪个线程读哪个地址”。编译器能做局部优化（向量化、合并），但不能改变算法层的映射。

**判断方法**：看 PTX 的 `ld.global` 宽度和地址表达式。如果邻近线程的地址相差 4 字节，且编译器生成了 `ld.global.v4`，说明它把 4 个连续元素打包；如果每个线程的地址跨了 4096 字节，再好的编译器也救不了 coalescing。

### 3. cost model：编译器怎么选 tile/展开/向量化

`ptxas` 有自己的 cost model（寄存器压力、指令延迟、occupancy），但它不知道你的应用语义。所以：

- 它可能为了减少寄存器而放弃展开，导致 ILP 下降。
- 它可能为了向量化而改变访存顺序，改变 bank conflict。
- 它不会替你搜索 tile 大小；自动调优（autotuning）是上层的事。

Triton 的 autotuner、TVM 的 schedule search、CUTLASS 的 tile 配置，都是在“编译器之上”做搜索。面试里问“怎么选 tile”，正确回答不是“试出来的”，而是“先算 shared/寄存器/occupancy 的可行域，再在可行域里用测量选”。

### 4. 自动调优：搜索空间与测量噪声

一个 tile 搜索空间可能有几千个点。每个点都要编译 + 运行 + 计时。测量噪声（频率、缓存、并发）会让“最优”不稳定。工程上的做法：

- 先剪枝：shared/寄存器/occupancy 不满足的直接排除。
- 再用小规模代理（proxy）排序，最后在大规模上验证。
- 记录方差，不只看均值。

这部分在 Ch 28 的性能工程方法论里会展开。

---

## 读 SASS 的实战清单

拿到一个 kernel 的 SASS，按这个顺序看：

1. **资源**：`ptxas -v` 的 registers/spill/shared；先排除 spill。
2. **访存宽度**：`LDG.E` vs `LDG.E.128`；`LDS.U.32` vs `LDS.U.128`。
3. **同步**：`BAR.SYNC` 的数量与位置；是否在循环里反复同步。
4. **计算**：`FFMA` 的密度；有没有被 `IADD`/`ISETP`/分支淹没。
5. **控制流**：`BRA` 是否在热循环里；`@P0 BRA` 是否造成 divergence。
6. **shared 地址**：`STS [R23+0x1000]` 的偏移是否造成 bank 冲突（需要结合 32 bank 映射算）。

一个反例：如果 tiled matmul 的 SASS 里 `STS`/`LDS` 之间没有 `BAR.SYNC`，说明编译器把同步移出了循环或优化掉了——这通常是错的（除非它证明了无依赖）。看到异常要回 C++/PTX 对照。

---

## 对比与取舍：手写 CUDA vs Triton vs MLIR

| 方式 | 控制力 | 开发速度 | 可移植性 | 适合 |
|---|---|---|---|---|
| 手写 CUDA | 最高（寄存器、shared、warp 原语） | 慢 | 绑定 NVIDIA | 极致性能、新硬件特性 |
| Triton | 中（tile 级、layout 由编译器选） | 快 | 较好（后端可换） | DL kernel、快速迭代 |
| MLIR 方言 | 高（可自定义 op/lowering） | 慢 | 取决于 lowering | 编译器/DSL 基础设施 |
| 库（cuBLAS/CUB） | 低（调参） | 最快 | 好 | 标准算子 |

**判断**：先问“这个 kernel 是不是标准模式”。是 GEMM/softmax/reduction，先用库或 Triton；是新的 fused pattern、需要控制寄存器/流水线，再手写；是要给很多人用、需要跨后端，考虑 MLIR。

---

## 踩雷集锦

1. **把 PTX 当机器码**：PTX 的虚拟寄存器数量和 SASS 的真实寄存器不是一回事；`ptxas` 会重命名、合并、分配。看寄存器压力要看 `-Xptxas -v` 或 SASS。
2. **看到 `LDS.U.128` 就以为没有 bank conflict**：128-bit 只是打包宽度，冲突取决于 32 个 bank 的映射。用 padding 实验验证。
3. **以为 `__syncthreads()` 一定生成 `BAR.SYNC`**：编译器可能因为无共享写而删掉，也可能把多个同步合并。以 SASS 为准。
4. **在 Triton 里手调 layout**：TTGIR 的 layout 是编译器选的；你在 Python 层能控制的是 tile/num_warps，不是 `#blocked` 的每个字段。要控制 layout 得写 MLIR pass。
5. **忽略 PTX 版本/目标**：`-arch=sm_61` 与 `-arch=sm_80` 生成的指令集不同；sm_80 的 `mma.sync` 在 sm_61 上不存在。跨代对比必须固定目标。
6. **把“编译器没优化”当 bug**：先确认你的 C++ 语义是否允许优化（别名、边界、浮点严格性）。`__restrict__`、`-use_fast_math` 会改变结果。

---

## 进阶：用编译产物做 A/B 实验

一个可复用的流程：

```bash
# 1. 生成 PTX，比较两种写法的指令
nvcc -O3 -arch=sm_61 -ptx kernel_a.cu -o a.ptx
nvcc -O3 -arch=sm_61 -ptx kernel_b.cu -o b.ptx
diff <(grep -E 'ld\.|st\.|fma|bar\.' a.ptx) <(grep -E 'ld\.|st\.|fma|bar\.' b.ptx)

# 2. 看资源
nvcc -O3 -arch=sm_61 -Xptxas -v -c kernel_a.cu -o a.o 2>&1 | grep -E 'registers|spill|smem'

# 3. 看 SASS 的关键指令
cuobjdump -sass a.o | grep -E 'LDG|STG|LDS|STS|BAR|FFMA' | head -40
```

这个流程能回答“我改的这行到底有没有生效”。比如把 `As[ty][tx]` 改成 `As[ty][tx+1]` 做 padding，SASS 里 `STS` 的偏移会变，bank conflict 可能消失；如果 SASS 没变，说明编译器把你的改动优化掉了或根本没进热循环。

---

## 动手练习

1. 把 Ch 0 的 SAXPY 用 `float4` 改写，生成 PTX，确认出现 `ld.global.v4.f32`；比较 SASS 的 `LDG.E.128` 与标量版的指令数。
2. 编译 `/data/nvgpu/src/08_matmul.cu`，用 `cuobjdump -sass` 找出 `BAR.SYNC` 的位置，解释为什么它在 `STS` 之后、`LDS` 之前。
3. 在 Triton 的 softmax 产物里，找出 `shfl.sync.bfly` 的 5 个 offset（16/8/4/2/1），解释为什么是这五个。
4. 写一个 MLIR `gpu.func` 的 reduction（或修改 vector_add），用 `gpu.thread_id`/`gpu.block_id` 表达索引，说明它和 CUDA 的一一对应。
5. 选一个你写过的 kernel，列出它最可能被编译器优化掉的三处，并在 SASS 里验证。

---

## 本章重点整理

- CUDA C++ → PTX → SASS 是三层契约：PTX 暴露地址空间与虚拟 ISA，SASS 暴露真实寄存器与指令。
- tiling 在 PTX/SASS 里落地为 `st.shared`/`bar.sync`/`ld.shared`/`FFMA`；编译器不会替你选 tile 或 padding。
- Triton 的 `tt.reduce` 最终变成 `shfl.sync` + `bar.sync`；MLIR 的 `gpu.thread_id` 与 CUDA 索引一一对应。
- tiling 合法性要看依赖、边界、别名、同步；layout 决定 coalescing，编译器只做局部优化。
- 读 SASS 的顺序：资源 → 访存宽度 → 同步 → 计算密度 → 控制流 → shared 地址。
- 高层 DSL 与手写 CUDA 最终都落到同一套 PTX/SASS，PMPP 的执行模型仍然适用。

## 自我检核

- [ ] 能解释 PTX 与 SASS 的分工，以及为什么看寄存器压力不能只看 PTX。
- [ ] 能在一段 tiled matmul 的 SASS 里指出 `LDG`/`STS`/`BAR.SYNC`/`LDS`/`FFMA` 各自对应 C++ 的哪一行。
- [ ] 能解释 Triton 的 `tt.reduce` 为什么会变成 `shfl.sync.bfly`，以及跨 warp 时为什么还需要 `bar.sync`。
- [ ] 能说出 tiling 合法性的四个检查点，并给一个反例。
- [ ] 拿到一个新 kernel，能在 15 分钟内用 PTX/SASS 验证“我的优化有没有生效”。

## 延伸阅读

- **PMPP 4th ed., Chapter 22 “Advanced practices and future evolution”**
  - 读什么：编译器/DSL/自动调优相关的段落，以及作者对“程序员还要不要手写”的讨论。
  - 学到什么：本章“高层 DSL 与手写 CUDA 的分工”的书本视角。
  - 前提：读完 Part II 与 Ch 22。
- **[LLVM NVPTX backend 文档](https://llvm.org/docs/NVPTXUsage.html)**
  - 读什么：地址空间、`llvm.nvvm.*` intrinsic、PTX 版本/目标控制。
  - 学到什么：Triton/MLIR 产物里的 `llvm.nvvm.shfl.sync.bfly` 从哪来；Ch 27 的 LLVM 层细节。
  - 前提：知道 LLVM IR 的基本语法。
- **[Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillem.pdf)** — Tillet, Kung, Cox, MAPL 2019
  - 读什么：第 3–4 节的 tile 级 IR 与 layout 讨论。
  - 学到什么：TTIR/TTGIR 的设计动机；为什么 `#blocked` 是编译器选的。
  - 前提：读过本章的 Triton 片段。
- **[MLIR GPU Dialect 文档](https://mlir.llvm.org/docs/Dialects/GPU/)**
  - 读什么：`gpu.thread_id`、`gpu.block_id`、`gpu.launch_func`、`gpu.barrier` 的语义。
  - 学到什么：MLIR 里怎么表达 CUDA 的执行模型；Ch 27 的 MLIR 片段逐条对照。
  - 前提：知道 MLIR 的基本结构（module/func/op）。
- **[CUTLASS: Fast Linear Algebra in CUDA C++](https://github.com/NVIDIA/cutlass)**
  - 读什么：`include/cutlass/gemm` 的 tile 层次与 policy。
  - 学到什么：工业级 GEMM 怎么把 tiling、layout、流水线组织成模板；与 Ch 22/28 互相印证。
  - 前提：熟悉 C++ 模板与 GEMM。

> 下一章把整门课收束成一套可操作的性能工程方法论，并给出面试可用的“五级 matmul”叙事。

→ [Ch 28 性能工程方法论与面试表达：五级 matmul 叙事](./28-performance-engineering-interview.md)
