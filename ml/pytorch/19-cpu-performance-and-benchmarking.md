# Ch 19 — CPU 性能与基准测试

> **目标**：把 CPU 上的 PyTorch 性能拆成可测量、可复现的变量——线程数、并行后端、内存布局、分配器与计时协议；知道什么时候该看 `torch.utils.benchmark`，什么时候该看 profiler，以及为什么一次 `time.perf_counter()` 得出的数字不能直接下结论。

> **环境**：Linux x86_64（Intel Core i7-7700，4 物理核 / 8 逻辑核，15 GiB RAM），Python 3.14.4，`torch 2.16.0+cpu`（CPU-only wheel），无 GPU；默认 `get_num_threads() == 4`、`get_num_interop_threads() == 4`。

## 为什么需要这个？

GPU 章节里，性能问题常常集中在 kernel launch、显存带宽与同步。CPU 侧是另一套瓶颈：算子最终调用的是 MKL、oneDNN 还是 ATen native 实现，OpenMP 线程池开了几个线程，输入张量的 stride 是否让底层 GEMM 需要额外拷贝，内存分配是否每次都在向系统要页，以及测量本身有没有把预热和噪声算进去。

CPU 性能在历史上也不是「小号 GPU」的问题。深度学习框架进入 GPU 之前，卷积和矩阵乘就依赖 BLAS、MKL、oneDNN 这类高度优化库；PyTorch 的 Dispatcher 需要在运行时从多个 CPU 实现里挑一个。到 2.16 的 CPU-only wheel，这条链路仍然存在，只是被自动选择遮住了。一次 `a @ b` 的耗时变化，可能来自线程 oversubscription、CPU 频率、缓存命中或另一个进程的干扰，而不是 Python 代码本身。

另一个常见误区是把「CPU 优化 = 多开线程」。本机有 8 个逻辑核，PyTorch 默认只开 4 个 intra-op 线程，恰好等于 4 个物理核。把线程数调到 8 有时更快，有时更慢：超线程共享执行单元，线程调度和同步开销也随线程数增长。基准测试的任务不是猜，而是把这些变量固定住，再解释数字。

这一章会横向对照 [Ch 06 — 内存布局](./06-memory-layout-views-and-contiguity.md) 里的 stride 与 contiguous，也会和 [Ch 20 — CUDA 运行时语义](./20-cuda-runtime-semantics.md) 的 caching allocator 做对比：CPU 没有 CUDA 那种块级缓存分配器，二者不能用同一套内存指标。

## 先建立直觉

把一次 CPU 矩阵乘想成一条从 Python 到执行单元的流水线：

```
Python:      y = a @ b
               │
               ▼
Dispatcher:  aten::matmul -> aten::mm
               │  选择 backend / layout / dtype
               ▼
CPU 库:      MKL sgemm  或  oneDNN 路径 或  ATen native
               │  按线程数切分工作
               ▼
OpenMP:      intra-op 线程池  [4 threads]
               │  把任务分给物理核，必要时用超线程
               ▼
内存:        CPUAllocator 提供 64-byte 对齐缓冲区
```

计时也有自己的时间线：

```
第一次调用     预热若干轮        多轮采样             报告
   │              │                 │                 │
初始化库/线程   JIT/缓存稳定    Timer 自动选 block size   median + min + runs
   └──── 不应混入稳态 ────┘  └──── 这些才是实验数据 ────┘
```

关键点是：**「代码快不快」不是孤立属性，而是 (shape, dtype, threads, layout, machine load, warmup) 的函数**。后面所有数字都带这些条件。

## 计时协议：Timer 比手写 stopwatch 多做了什么

`torch.utils.benchmark.Timer` 不是 `timeit` 的简单包装。它会在设定的线程数下先做预热，再根据 `min_run_time` 决定每轮重复多少次，最后返回多个 block 的统计量。下表是 2.16 实测到的接口要点：

| 项目 | 行为 | 为什么重要 |
|---|---|---|
| `blocked_autorange(min_run_time=...)` | 自动估 block size，再重复到累计时间超过阈值 | 减少 timer 本身对单次调用的相对开销 |
| `num_threads` | 在测量期间临时设置 `torch.set_num_threads`，结束后恢复 | 避免不同线程配置互相污染 |
| `median` / `mean` / `times` | 给出稳健中心值与原始样本 | 中位数比均值更能抵抗偶发抢占 |
| `min(times)` | 最接近「无干扰」的下界 | 共享机器上要看它和 median 的差距 |

下面是 `ml/pytorch/code/19_02_cpu_benchmark_and_profile.py` 的完整脚本。它同时测线程缩放、布局差异和 CPU profiler 表：

```python
from __future__ import annotations

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.benchmark import Timer


def measure(stmt: str, globs: dict[str, torch.Tensor], threads: int) -> tuple[float, float, int]:
    timer = Timer(stmt, globals=globs, num_threads=threads)
    result = timer.blocked_autorange(min_run_time=0.3)
    return result.median * 1e3, min(result.times) * 1e3, len(result.times)


def main() -> None:
    torch.manual_seed(0)
    n = 1024
    a = torch.randn(n, n)
    b = torch.randn(n, n)
    torch.set_num_threads(4)
    print(f"matmul shape=({n}, {n}) dtype=float32 warmup=3 min_run_time=0.3s")
    for _ in range(3):
        _ = a @ b

    print("== thread scaling ==")
    for threads in (1, 2, 4, 8):
        median_ms, min_ms, runs = measure("a @ b", {"a": a, "b": b}, threads)
        print(f"threads={threads}: median={median_ms:.3f} ms min={min_ms:.3f} ms runs={runs}")

    print("== layout: contiguous vs transpose vs strided view ==")
    bt = b.t()
    b_strided = torch.randn(n, 2 * n)[:, ::2]
    b_contig = b_strided.contiguous()
    layouts = [
        ("a @ b (contiguous)", "a @ b", {"a": a, "b": b}),
        ("a @ b.t() (transposed view)", "a @ bt", {"a": a, "bt": bt}),
        ("a @ b_strided (step=2 view)", "a @ b_strided", {"a": a, "b_strided": b_strided}),
        ("a @ b_contig (copy)", "a @ b_contig", {"a": a, "b_contig": b_contig}),
    ]
    for label, stmt, globs in layouts:
        median_ms, min_ms, runs = measure(stmt, globs, 4)
        print(f"{label}: median={median_ms:.3f} ms min={min_ms:.3f} ms runs={runs}")
    print(
        "strides:",
        "b", b.stride(), "b.t()", bt.stride(), "b_strided", b_strided.stride(),
    )

    print("== CPU profiler table (warmup=2, profiled calls=3) ==")
    pa = torch.randn(512, 512)
    pb = torch.randn(512, 512)
    for _ in range(2):
        _ = torch.relu(pa @ pb)
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        for _ in range(3):
            _ = torch.relu(pa @ pb)
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=8))


if __name__ == "__main__":
    main()
```

在本机（4 物理核 / 8 逻辑核，运行时有其他负载）的一次真实运行：

```text
matmul shape=(1024, 1024) dtype=float32 warmup=3 min_run_time=0.3s
== thread scaling ==
threads=1: median=18.203 ms min=17.584 ms runs=17
threads=2: median=10.320 ms min=9.399 ms runs=29
threads=4: median=9.541 ms min=9.427 ms runs=3
threads=8: median=8.990 ms min=6.919 ms runs=33
== layout: contiguous vs transpose vs strided view ==
a @ b (contiguous): median=9.555 ms min=9.384 ms runs=32
a @ b.t() (transposed view): median=10.279 ms min=9.997 ms runs=30
a @ b_strided (step=2 view): median=10.300 ms min=10.053 ms runs=29
a @ b_contig (copy): median=9.747 ms min=9.545 ms runs=31
strides: b (1024, 1) b.t() (1, 1024) b_strided (2048, 2)
== CPU profiler table (warmup=2, profiled calls=3) ==
----------------------  ------------  ------------  ------------  ------------  ------------  ------------  
                  Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls  
----------------------  ------------  ------------  ------------  ------------  ------------  ------------  
              aten::mm        92.13%       3.762ms        92.17%       3.764ms       1.255ms             3  
       aten::clamp_min         7.16%     292.588us         7.16%     292.588us      97.529us             3  
            aten::relu         0.47%      19.130us         7.63%     311.718us     103.906us             3  
          aten::matmul         0.20%       8.122us        92.37%       3.772ms       1.257ms             3  
    aten::resolve_conj         0.04%       1.707us         0.04%       1.707us       0.190us             9  
----------------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 4.084ms
```

这组数字说明三件事，也暴露两个陷阱：

- 1→2 线程的收益明显（约 18.2 ms → 10.3 ms），4 线程进入平台，8 线程在这台 4 物理核机器上没有稳定线性收益。`threads=4` 的 `runs=3` 说明共享机器上的采样轮数也会被负载压缩，不能只看单个 median 下结论。
- `a @ b.t()` 只比 contiguous 慢约 7%，因为它仍是规则 stride，BLAS GEMM 可以直接用转置标志读取，不必先拷贝。`b_strided[:, ::2]` 的 stride 是 `(2048, 2)`，GEMM 无法直接消费，输入处理更复杂。
- profiler 表里 `aten::matmul` 的 Self CPU 只有 8.12 µs，CPU total 却有 3.772 ms，因为它把工作交给子调用 `aten::mm`。同样，`aten::relu` 的 Self 只有 19.13 µs，真正耗时在子调用 `aten::clamp_min`。所以排序看 Self CPU 才是找叶子操作的入口，不能把 Python 入口的 Self 当成全部。

计时数字只用于演示方法。换 CPU、换 shape、换机器负载，结果会变；可复现的结论必须连同条件一起报告。

## 线程数、OpenMP 与 MKL：谁决定并行度

在 `torch 2.16.0+cpu` 上，`torch.__config__.show()` 给出了构建时的后端信息。下面是本机输出的节选：

```text
PyTorch built with:
  - GCC 13.3
  - C++ Version: 202002
  - Intel(R) oneAPI Math Kernel Library Version 2026.2-Product Build 20260915 for Intel(R) 64 architecture applications
  - Intel(R) MKL-DNN v3.14.1 (Git Hash a190d4ab9b001e930d91a9c323089602b6c3d730)
  - OpenMP 201511 (a.k.a. OpenMP 4.5)
  - LAPACK is enabled (usually provided by MKL)
  - CPU capability usage: AVX2
```

同一构建的关键开关包括 `BLAS_INFO=mkl`、`USE_MKL=ON`、`USE_MKLDNN=ON`、`USE_OPENMP=ON`、`USE_CUDA=0`。`torch.backends.mkldnn.is_available()` 与 `torch.backends.mkl.is_available()` 都返回 `True`，`torch.backends.mkldnn.enabled` 返回 `True`。

`torch.__config__.parallel_info()` 进一步把「配置了多少线程」和「硬件有多少线程」分开：

```text
ATen/Parallel:
	at::get_num_threads() : 4
	at::get_num_interop_threads() : 4
OpenMP 201511 (a.k.a. OpenMP 4.5)
	omp_get_max_threads() : 4
Intel(R) oneAPI Math Kernel Library Version 2026.2-Product Build 20260915 ...
	mkl_get_max_threads() : 4
Intel(R) MKL-DNN v3.14.1 ...
std::thread::hardware_concurrency() : 8
Environment variables:
	OMP_NUM_THREADS : [not set]
	MKL_NUM_THREADS : [not set]
ATen parallel backend: OpenMP
```

这里有三种线程概念：

1. **intra-op 线程**：一个算子内部用多少线程，例如矩阵乘如何切分 M/N/K 维。默认值由构建与硬件决定，本机是 4。`torch.set_num_threads(n)` 影响它；`OMP_NUM_THREADS`、`MKL_NUM_THREADS` 在进程启动前设置也会进入初始化路径。
2. **inter-op 线程**：parallel region 之间的独立工作调度，由 `torch.get_num_interop_threads()` 查看；本机是 4。它在并行工作开始后不能反复重设。
3. **逻辑核数与物理核数**：`hardware_concurrency()` 是 8，`lscpu` 显示 4 核 8 线程。两者不相等，所以「开满 8 个线程」可能是在争用 4 个物理核的执行单元。

下面的独立片段把线程状态、错误与 CPU 分配器对齐放在一起。完整脚本 `code/19_01_cpu_backend_and_threads.py` 还会打印完整的 `__config__` 与 `parallel_info`：

```python
import os

import torch

print("threads:", torch.get_num_threads(), "interop:", torch.get_num_interop_threads())
print("env:", os.environ.get("OMP_NUM_THREADS"), os.environ.get("MKL_NUM_THREADS"))

torch.set_num_threads(2)
print("after set_num_threads(2):", torch.get_num_threads())
try:
    torch.set_num_threads(0)
except RuntimeError as exc:
    print("set_num_threads(0):", type(exc).__name__, exc)

torch.set_num_threads(4)
torch.set_num_interop_threads(2)
print("interop:", torch.get_num_interop_threads())
try:
    torch.set_num_interop_threads(3)
except RuntimeError as exc:
    print("second interop set:", type(exc).__name__, exc)

for n in (0, 1, 1024):
    x = torch.empty(n)
    ptr = x.data_ptr()
    print("numel", n, "null", ptr == 0, "mod64", None if ptr == 0 else ptr % 64)
```

真实输出：

```text
threads: 4 interop: 4
env: None None
after set_num_threads(2): 2
set_num_threads(0): RuntimeError set_num_threads expects a positive integer
interop: 2
second interop set: RuntimeError Error: cannot set number of interop threads after parallel work has started or set_num_interop_threads called
numel 0 null True mod64 None
numel 1 null False mod64 0
numel 1024 null False mod64 0
```

对应源码路径很清楚：`aten/src/ATen/ParallelOpenMP.cpp` 的 `set_num_threads` 同时调用 `omp_set_num_threads`、`mkl_set_num_threads_local`，并同步 `caffe2::pthreadpool`；`get_num_threads()` 从 `omp_get_max_threads()` 读取。也就是说，改线程数不是只改一个 Python 变量，而是在改一整组执行池的配置。

启动前设置环境变量与运行中调用 API 是两套时机。例如：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .scratch/pytorch-env/bin/python -c \
  "import torch; print(torch.get_num_threads(), torch.get_num_interop_threads())"
```

本机实测输出为 `2 4`：`OMP/MKL` 影响 intra-op 线程，inter-op 仍是 4。把环境变量留在 shell 里，再运行 DataLoader 多 worker 或 DDP 多进程，可能产生线程叠乘；[Ch 15](./15-dataset-dataloader-and-pipeline.md) 和 [Ch 24](./24-ddp.md) 会再遇到这个问题。

## 底层机制：CPU 内存分配与对齐

CUDA 有 caching allocator，CPU 没有同名机制。2.16 的 `c10/core/impl/alloc_cpu.cpp` 里，默认 `alloc_cpu(nbytes)` 的 Linux 路径调用 `posix_memalign(&data, c10_compute_alignment(nbytes), nbytes)`，X86 的 `gAlignment` 在 `c10/core/alignment.h` 中是 64 字节；`nbytes == 0` 直接返回 `nullptr`；`free_cpu` 最终调用 `free`。这就是上面 `numel=1/1024` 的指针都满足 `mod64 == 0`、零元素张量的 `data_ptr()` 为 0 的原因。

CPU allocator 还可以通过环境变量启用透明大页（`THP_MEM_ALLOC_ENABLE`）或零填充/垃圾填充，但默认行为就是对齐分配。它没有 CUDA 那种「free 后留在 reserve pool 里等待复用」的语义，因此：

| 问题 | CPU 默认 allocator | CUDA caching allocator（Ch 20） |
|---|---|---|
| free 后内存去哪 | 返回系统 allocator | 可能留在缓存块中，供后续复用 |
| 能否查 allocated/reserved | 没有 PyTorch 级 API | `memory_allocated` / `memory_reserved` |
| 分配器阻塞来源 | 系统 `malloc` 与页错误 | `cudaMalloc` / 块拆分 / OOM 回收 |
| 跨设备/跨流语义 | 无 CUDA stream 概念 | block 与 stream、event、graph pool 绑定 |

这也解释了为什么在 CPU 上不要照搬 CUDA 的 `empty_cache()` 思路：每次新建大张量后 `del`，再由系统 allocator 管理即可；真要复用缓冲区，可以显式维护 Python 对象或 workspace，但不要假装存在一个 `torch.cpu.memory_reserved()`。

## CPU profiler：把算子调用链摊开

刚才的表不是「性能排行榜」，而是**调用结构**：

- `aten::matmul` 的 Self CPU 很小，总时间几乎都在子调用 `aten::mm`。
- `aten::relu` 的 Self CPU 很小，主要时间在 `aten::clamp_min`。
- `aten::resolve_conj` 被调用 9 次（3 次 `matmul` × 每次 3 个相关检查），每个只有约 0.19 µs，属于调度/元数据路径的可见痕迹。

如果想看 Python 栈或导成 Chrome trace，可以继续用 `record_shapes=True`、`with_stack=True`、`export_chrome_trace()`，Ch 29 会系统展开。这一章只强调一条：**profiler 的 `Self CPU` 是 CPU 侧算子时间，不等于 GPU 时间，也不等于端到端墙钟**。在 CPU 上它很适合找「哪个叶子算子吃掉了时间」，不适合直接回答「训练一步多久」。

## 底层机制：同一算子有不止一条 CPU 路径

`aten/src/ATen/native/CPUBlas.cpp` 把「CPU GEMM」写成了多级回退，而不是单一 kernel：

- float32 `gemm` 先尝试 oneDNN 的 `mkldnn_reduced_f32_gemm`，不可用时走 BLAS `sgemm_`，再不行落到 `gemm_stub` 的 native 实现；
- bfloat16 `gemm` 先尝试 `mkldnn_bf16_gemm`，随后按构建能力尝试 `sbgemm_` 或 `mkl_gemm_bf16bf16f32`，最后才回退到 `gemm_stub`；
- half `gemm` 也先尝试 `mkldnn_fp16_gemm`，再走向 BLAS 的 half 路径或通用回退。

这条分层意味着，`torch.backends.mkldnn.enabled`、dtype、shape 和 `lda/ldb/ldc` 对齐方式共同决定最后落到哪条实现。一次 float32 的线程缩放实验，不能直接外推到 bf16 或卷积分支；一次关闭 oneDNN 的快慢对比，也只对当前 dtype/shape 的路径成立。基准测试要先把「被测算子走哪条后端」这件事缩小到可解释的范围，否则数字只是几条代码路径的混合平均值。

## 对比与取舍

| 工具/选择 | 优点 | 代价 | 适用场景 |
|---|---|---|---|
| `Timer.blocked_autorange` | 自动预热、控制线程、给 median/min | 每个进程/线程配置要单独测 | 微基准与算子对比 |
| 手写 `perf_counter` 循环 | 简单，可包住任意 Python 逻辑 | 容易漏预热、漏统计、被负载干扰 | 端到端粗测，必须自己固定协议 |
| `torch.profiler` | 看到算子层级、调用次数、Self/Total | 有采样与记录开销；不是墙钟计时器 | 找热点与调用链 |
| 4 intra-op 线程 | 与 4 物理核匹配，减少争用 | 大 GEMM 可能还能从更多硬件资源获益 | 本机默认训练/推理 |
| 8 intra-op 线程 | 可利用超线程或隐藏部分延迟 | 线程同步/缓存争用；收益依负载 | 需实测，不能默认更快 |
| 转置 view | 无拷贝、GEMM 可直接消费 | 布局对后续算子可能不友好 | `a @ b.t()` 等规则转置 |
| `.contiguous()` 拷贝 | 后续 GEMM 走最规则路径 | 多一次分配与拷贝；拷贝成本可能大于收益 | stride 复杂、复用多次时再评估 |

这里没有「CPU 上永远用 4 线程」或「转置一定慢」的结论。可复现的流程是：固定 shape/dtype/线程/环境，先预热，多次采样，同时记录 median 与 min；改变一个变量，再看差异是否超过机器噪声。

## 踩雷集锦

1. **把第一次调用算进稳态**：第一次可能加载库、建线程池、分配缓存或触发懒初始化。正确做法是先预热，再用 `Timer` 或自己的多轮循环。
2. **在 benchmark 中途反复改线程数**：`set_num_threads` 是进程/线程运行时状态，会影响 MKL、OpenMP 与 pthreadpool；一个脚本里混着不同线程配置的结果无法比较。用 `Timer(num_threads=...)` 或在独立进程里测。
3. **只比较 Python 表达式，不比较条件**：`a @ b` 在 (512, 512) 与 (1024, 1024)、float32 与 bfloat16、1 线程与 4 线程下不是同一个实验。每次报告都要写清条件。
4. **把 `a @ b.t()` 当成「非连续一定慢」**：规则转置的 stride 仍能被 GEMM 直接消费；真正麻烦的是 `[:, ::2]` 这类无法用简单转置标志表达的布局。需要时先做 `.contiguous()`，但要连拷贝成本一起测。
5. **只看单次 `time.perf_counter()` 的均值**：共享机器上偶发抢占会抬高均值；一次结果没有统计意义。至少看 median、min 与轮数，并注明机器状态。
6. **用 profiler 的 Self CPU 直接下结论**：`aten::matmul` 的 Self 很低不代表它不耗时，时间在子算子 `aten::mm`；反过来，profiler 记录本身也有开销，不能拿它当端到端吞吐基准。
7. **把 `torch.compile` 的编译时间算进稳态**：第一次编译要花时间，稳态计时必须把编译阶段和重复执行阶段分开，详见 [Ch 22](./22-torch-compile-boundary.md)。

## 进阶：再往深一层

如果要做更可靠的 CPU 基准，可以按下面的顺序增加控制：

- **固定数据驻留**：大矩阵在循环前创建，避免把 `torch.randn` 分配成本算进算子。若测分配路径，就单独把分配放进被测语句。
- **隔离 CPU 干扰**：用 `torch.set_num_threads(1)` 做数值/布局的确定性对照，再单独测多线程吞吐；需要更干净的结果时，用系统工具查看 CPU 频率、负载与亲和性。
- **区分算子与框架开销**：对很小的张量，Python→Dispatcher→校验可能比计算本身更贵；这时 profiler 里的 `aten::matmul`、`aten::mm`、shape 检查会一起出现。
- **和 oneDNN 开关对照**：本机 `torch.backends.mkldnn.enabled` 为 `True`。比较卷积/线性层时，可以分别在开启与关闭 oneDNN 下测同一算子，观察差异来自哪条后端路径。
- **测试形状敏感性**：CPU BLAS 对小矩阵、非方阵、不同 batch size 的 tile 选择不同。一个 shape 的线程缩放结论不能直接外推到另一个 shape。
- **避免线程叠乘**：DataLoader `num_workers`、多进程 DDP、后台推理线程和 intra-op 线程会共享物理核。总线程数超过物理核数时，通常先出现上下文切换和缓存抖动，而不是线性加速。

一个很实用的习惯是把测量脚本写成「打印机器条件和样本统计」的形式，而不是只打印一个 `ms`。例如：

```text
shape=(1024, 1024) dtype=float32 threads=4 warmup=3 min_run_time=0.3s
median=9.541ms min=9.427ms runs=3
```

读者拿到这样的记录，才能判断两次运行是否可比。

## 动手练习

1. 运行 `ml/pytorch/code/19_02_cpu_benchmark_and_profile.py`，把 `n` 改为 512 和 2048 各跑一次，记录 `threads=1/2/4/8` 的 median 与 min。比较 512×512 与 2048×2048 在哪个线程数开始饱和；把差异和 4 物理核 / 8 逻辑核联系起来。
2. 在脚本里加入 `a @ b.t().contiguous()` 和 `a @ b.t()` 的对比。注意计时前先构造好 `b.t().contiguous()`，否则你测到的是转置拷贝加乘法；再把拷贝语句放进计时，比较两种口径。
3. 用 `torch.backends.mkldnn.enabled = False` 关闭 oneDNN，测一个 `nn.Conv2d(32, 32, 3, padding=1)` 的 CPU 前向，再恢复 `True`。运行时注意 `torch.set_num_threads(4)`，并解释你观察到的差异是否随 shape 改变。
4. 把 `19_02` 的 `threads=4` 改为 `Timer(num_threads=1)`，重复 3 次完整运行，记录 3 组 median/min。说明哪一组受后台负载影响最大，以及为什么不能只报告最快的一组。
5. 故意把 `torch.set_num_threads(0)` 和第二次 `torch.set_num_interop_threads` 放进脚本，抄下真实异常类型与消息，并解释它们分别检查的是哪一层约束。

## 本章重点整理

- CPU 性能由 shape、dtype、线程数、布局、后端库和机器负载共同决定；没有脱离条件的「快」。
- `torch.get_num_threads()` 是 intra-op 并行度，`get_num_interop_threads()` 是 inter-op 并行度；本机默认都是 4，逻辑核数是 8。
- `Timer.blocked_autorange` 自动预热并按 `num_threads` 控线程；报告应包含条件与 median/min/runs。
- MKL 负责 BLAS/GEMM 路径，oneDNN（旧称 MKL-DNN）负责卷积等相关路径；构建信息要从 `torch.__config__` 和 `backend` 查询。
- CPU 默认 allocator 用对齐的 `posix_memalign` + `free`，没有 CUDA 式 reserved 缓存指标；不要拿 `memory_reserved` 的思维理解 CPU 内存。
- `transpose` 的规则 stride 可能被 BLAS 直接接受，复杂 strided view 才更容易触发拷贝；`.contiguous()` 的成本要一起算。
- profiler 用来理解调用链与叶子算子，不替代带条件的统计基准。

## 自我检核

- [ ] 不看笔记，能说出 intra-op 与 inter-op 线程的区别，以及为什么本机 `hardware_concurrency() == 8` 而默认线程是 4。
- [ ] 为什么 `OMP_NUM_THREADS=2` 要在进程启动前设置，而运行中改线程数应使用 `torch.set_num_threads`？
- [ ] 为什么 `a @ b.t()` 可能和 contiguous 差不多快，而 `a @ b[:, ::2]` 不一定？请从 stride 与 BLAS 接口解释。
- [ ] 你能解释 profiler 表里 `aten::matmul` 的 Self CPU 很小、Total 很大，以及 `aten::relu` 时间落到 `aten::clamp_min` 的原因吗？
- [ ] CPU 上为什么没有 `memory_reserved()` 这样的 PyTorch API？如果要复用一个大缓冲区，你会怎样做？
- [ ] 给出一份可以复现的性能记录，至少写出 shape、dtype、线程、warmup、采样方式和统计量。

## 延伸阅读

- **[Benchmark Utils — `torch.utils.benchmark`（PyTorch 2.16）](https://docs.pytorch.org/docs/2.16/utils/benchmark.html#torch.utils.benchmark.Timer)**
  - **读哪里**：从 `Timer` 的构造参数读到 `blocked_autorange` 与 `Measurement` 的字段说明。
  - **学什么 / 关联**：Timer 为什么替代裸 `timeit`、`num_threads` 与预热如何工作；对应本章「计时协议」一节。
- **[`torch.set_num_threads`（PyTorch 2.16）](https://docs.pytorch.org/docs/2.16/generated/torch.set_num_threads.html)**
  - **读哪里**：函数签名与说明，再对照 `get_num_threads` / `get_num_interop_threads` 页面。
  - **前置**：先读本章「线程数、OpenMP 与 MKL」；能区分 intra-op 与 inter-op。
  - **学什么 / 关联**：线程 API 的官方契约，避免把环境变量、DataLoader worker 和算子线程混在一起。
- **[PyTorch Profiler（PyTorch 2.16）](https://docs.pytorch.org/docs/2.16/profiler.html)**
  - **读哪里**：`profile` 的 `activities`、`record_shapes`、`key_averages` 与作者建议的入门示例。
  - **学什么 / 关联**：本章只展示 `Self CPU` 与 `CPU total` 的关系；文档会补上 schedule、Chrome trace 与内存分析，Ch 29 再展开。
- **[Reproducibility — PyTorch Notes](https://docs.pytorch.org/docs/2.16/notes/randomness.html)**
  - **读哪里**：随机种子、deterministic algorithms、多线程与 DataLoader worker 的章节。
  - **学什么 / 关联**：把性能实验和 Ch 18 的复现实验分开：固定线程可能让数值更可重复，但不代表吞吐代表生产配置。
- **[`c10/core/impl/alloc_cpu.cpp` — PyTorch v2.16.0 源码](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/core/impl/alloc_cpu.cpp)**
  - **读哪里**：`c10_compute_alignment`、`alloc_cpu`、`free_cpu` 三个函数，以及 `posix_memalign` 分支。
  - **前置**：知道虚拟内存与对齐的基本概念；读过 Ch 06 的 Storage。
  - **学什么 / 关联**：把本章的对齐实验落到源码：64 字节对齐从哪来、为什么零大小返回空指针、CPU 分配器为什么没有缓存块池。
- **[`aten/src/ATen/native/CPUBlas.cpp` — PyTorch v2.16.0 源码](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/CPUBlas.cpp)**
  - **读哪里**：`void gemm(...)` 的 float、bfloat16、half 三个重载，看 oneDNN、BLAS、`gemm_stub` 的依次回退。
  - **前置**：知道 BLAS 的 `gemm` 参数与 stride 的基本概念。
  - **学什么 / 关联**：解释为什么同一个 `a @ b` 会随 dtype、构建选项和开启的 oneDNN 走向不同实现；为本章的线程缩放和布局实验提供源码依据。

CPU 侧的单进程性能框架建立起来后，下一步看 GPU 侧完全不同的异步执行、stream/event 与 caching allocator。

→ [Ch 20 CUDA 运行时语义：streams、allocator、pinned memory 与 CUDA graphs](./20-cuda-runtime-semantics.md)
