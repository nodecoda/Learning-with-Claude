# Ch 00 — 环境与基线

> **目标**：搭好一套可复现的 PyTorch 实验环境，知道版本、线程、默认 dtype、随机性如何影响结果，并在本机跑出第一份基线数字。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，15 GiB RAM，无 GPU。

## 为什么需要这个？

学任何运行时，第一个问题都不是「API 怎么调」，而是「我现在到底在跑什么」。

PyTorch 的结果不只取决于你的 Python 代码。同一个 `x @ w`，在不同机器、不同安装方式、不同默认设置下，可能：

- 跑在 AVX2 的 MKL kernel 上，也可能跑在别的 BLAS 后端；
- 默认开 4 个线程，也可能被 `OMP_NUM_THREADS` 改成 1 个；
- 默认 `float32`，也可能被上一段代码改成 `float64`；
- 是 `2.16.0+cpu`，也可能混进了一个系统包里旧的 `torch`；
- 第一次调用有初始化开销，连续调用才进入稳态。

如果不在开始前把这些「隐式状态」钉死，后面调试 Tensor 语义、autograd、内存和性能时，你会分不清「这是 PyTorch 的设计」还是「这是我机器上的环境噪声」。这和环境搭建在编译课里要先钉编译器版本、在 CUDA 课里要先 `nvidia-smi` 是同一件事。

历史地看，PyTorch 安装的复杂度已经从「用源码编译一小时、配 CUDA/cuDNN」降到「一条 pip 命令」。但 wheel 也分 CPU-only 版、CUDA 版和其他后端版；它们共享同一套 Python API，底层编译选项却不同。比如 CPU wheel 里 `torch.version.cuda` 是 `None`，请求 CUDA 设备会直接抛错——这不是你代码写错了，是安装的 build 里根本没有 CUDA 支持。

所以这一章做三件事：**建隔离环境**、**把隐式状态打印出来**、**建立一份可复现的基线**。

## 先建立直觉

把实验想成一张实验记录表：

```
┌────────────────────────────────────────────────────────┐
│ 代码：   x = torch.ones(2)                             │
│ 环境：   Python 3.14.4 / torch 2.16.0+cpu / Linux x86_64 │
│ 状态：   default_dtype=float32 / threads=4 / seed=0     │
│ 结果：   tensor([1., 1.])                              │
└────────────────────────────────────────────────────────┘
```

只记「代码 → 结果」一行，实验无法复现；把环境和隐式状态一起记下来，才叫基线（baseline）。

PyTorch 的隐式状态主要藏在三层：

```
Python 层      解释器版本、已装的包、模块搜索结果
   ↓
torch 构建层   torch 版本、CPU/CUDA wheel、MKL/oneDNN、AVX 支持
   ↓
运行时状态层   默认 dtype、线程数、随机种子、deterministic 开关
```

这一章会把三层都打印一遍；后面每一章遇到版本差异时，都会回到这些基线。

## 建一个只属于这门课的 venv

课程统一使用仓库根目录下的 `.scratch/pytorch-env`。它在 `.gitignore` 里，不会进版本库，也不会污染系统 Python：

```bash
cd /data/Learning-with-Claude
python3 -m venv .scratch/pytorch-env
.scratch/pytorch-env/bin/pip install --upgrade pip
.scratch/pytorch-env/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.scratch/pytorch-env/bin/pip install numpy pytest
```

三个决定：

- **用 CPU-only index**：本机没有可用的 NVIDIA 驱动；`--index-url https://download.pytorch.org/whl/cpu` 只装 CPU 版。普通 `pip install torch` 在 Linux 上默认可能拉 CUDA 依赖，体积大很多，而且这里用不上。
- **用 venv，不装系统 Python**：避免和系统包、其它课程环境互相覆盖。后文每条命令都用 `.scratch/pytorch-env/bin/python` 显式调用。
- **装 NumPy 和 pytest**：前者用于练习里手算/对照张量语义，后者用于写可重复的测试。它们不是 PyTorch 的依赖（2.16 的 CPU wheel 可以没有 NumPy），需要单独装。

装完核对（2026-12-22 实测）：

```text
torch 2.16.0+cpu
numpy 2.5.5
pytest 9.2.0
```

如果输出是 `2.16.0+cpu` 而不是 `2.16.0`，说明你装到的是 CPU-only wheel，符合本课基线。

> 如果你自己的机器有 GPU，可以改装 CUDA 版；本课需要 GPU 的章节都会标 `guided`，并给源码依据与上机步骤。

## 环境探测：把隐式状态摆到台面

把下面脚本存成 `ml/pytorch/code/00_env_probe.py`（仓库里有）：

```python
from __future__ import annotations

import os
import platform
import sys

import torch


def main() -> None:
    print(f"python: {sys.version.split()[0]}")
    print(f"executable: {sys.executable}")
    print(f"platform: {platform.platform()}")
    print(f"machine: {platform.machine()}")
    print(f"cpu_count: {os.cpu_count()}")
    print(f"torch: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"torch.cuda.is_available: {torch.cuda.is_available()}")
    print(f"torch.__file__: {torch.__file__}")
    print(f"num_threads: {torch.get_num_threads()}")
    print(f"num_interop_threads: {torch.get_num_interop_threads()}")
    print(f"default_dtype: {torch.get_default_dtype()}")
    print(f"float32_matmul_precision: {torch.get_float32_matmul_precision()}")
    print(f"deterministic: {torch.are_deterministic_algorithms_enabled()}")
    print(f"mkldnn: {torch.backends.mkldnn.is_available()}")
    print(f"openmp: {torch.backends.openmp.is_available()}")
    print(f"OMP_NUM_THREADS: {os.environ.get('OMP_NUM_THREADS')}")
    print(f"MKL_NUM_THREADS: {os.environ.get('MKL_NUM_THREADS')}")

    x = torch.tensor([1.0, 2.0, 3.0])
    print(f"x: {x.tolist()} dtype={x.dtype} device={x.device} stride={x.stride()}")
    print(f"torch.add type: {type(torch.add)}")
    print(f"aten.add.Tensor schema: {torch.ops.aten.add.Tensor._schema}")


if __name__ == "__main__":
    main()
```

运行：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/00_env_probe.py
```

本机实测输出：

```text
python: 3.14.4
executable: /data/Learning-with-Claude/.scratch/pytorch-env/bin/python
platform: Linux-7.0.0-48-generic-x86_64-with-glibc2.43
machine: x86_64
cpu_count: 8
torch: 2.16.0+cpu
torch.version.cuda: None
torch.cuda.is_available: False
torch.__file__: /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/__init__.py
num_threads: 4
num_interop_threads: 4
default_dtype: torch.float32
float32_matmul_precision: highest
deterministic: False
mkldnn: True
openmp: True
OMP_NUM_THREADS: None
MKL_NUM_THREADS: None
x: [1.0, 2.0, 3.0] dtype=torch.float32 device=cpu stride=(1,)
torch.add type: <class 'builtin_function_or_method'>
aten.add.Tensor schema: aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
```

逐项读：

- `executable` 和 `torch.__file__` 都在 `.scratch/pytorch-env` 下：确认没有用错解释器或装到系统里。
- `torch.version.cuda: None` + `torch.cuda.is_available: False`：CPU-only build，本机也就没有可用 GPU。
- `torch.__file__` 的父目录是 `site-packages/torch/`：后面读源码（`_tensor.py`、`nn/modules/module.py`、`_ops.py`）就是从这里进。
- `cpu_count: 8` 但 `num_threads: 4`：不是 bug，见下一节。
- `x.stride() == (1,)`：一维连续张量；stride 是 Ch 03/06 的主角。
- `torch.add` 是 `<class 'builtin_function_or_method'>`：Python 看到的不是普通 Python 函数，而是 C 绑定的入口；`torch.ops.aten.add.Tensor` 才是算子 schema 视角。

## 三条最容易被忽略的隐式状态

### 默认 dtype 是进程级全局状态

```python
import torch

print(torch.get_default_dtype())        # torch.float32
torch.set_default_dtype(torch.float64)
print(torch.get_default_dtype())        # torch.float64
print(torch.ones(2).dtype)              # torch.float64

torch.set_default_dtype(torch.float32)  # 用完改回去
```

本机实测：

```text
torch.float32
torch.float64
torch.float64
```

`set_default_dtype` 是全局状态：一个 notebook cell 或库函数改了它，后面所有没显式写 `dtype=` 的创建都会跟着变。写库或写实验时，宁可每个创建都显式指定 dtype，也不要把默认值当契约。

### 线程数不等于逻辑核数

`os.cpu_count()` 返回 8，`torch.get_num_threads()` 返回 4。原因是本机为 4 物理核 × 2 超线程；PyTorch 的 CPU 线程池默认按**物理核数**取（更准确地说，由并行后端与 `std::thread::hardware_concurrency` 的策略决定，不同版本/平台可能不同）。`torch.__config__.parallel_info()` 把这层展开：

```text
ATen/Parallel:
	at::get_num_threads() : 4
	at::get_num_interop_threads() : 4
OpenMP 201511 (a.k.a. OpenMP 4.5)
	omp_get_max_threads() : 4
Intel(R) oneAPI Math Kernel Library Version 2026.2-Product Build 20260915 for Intel(R) 64 architecture applications
	mkl_get_max_threads() : 4
...
std::thread::hardware_concurrency() : 8
```

所以后面做 benchmark 时，「把线程开到 8」和「开到 4」在这种矩阵乘上是同一回事——见下一节的实测。`set_num_threads()` 会影响进程内后续的并行算子，也会影响你测到的性能；所有性能记录都要带上线程数。

### 随机性要自己固定

```python
import torch

torch.manual_seed(0)
print(torch.rand(2).tolist())
torch.manual_seed(0)
print(torch.rand(2).tolist())
```

实测输出（两次一致）：

```text
[0.49625658988952637, 0.7682217955589294]
[0.49625658988952637, 0.7682217955589294]
```

这里只设了 CPU 的 `manual_seed`；如果以后用 GPU，CUDA 随机数、DataLoader worker 的种子、多卡 rank 都要分别设。可复现性不是一个开关，而是一组约定，Ch 18 会系统地讲。

## 第一份基线：warmup、多轮、线程对照

把下面脚本存成 `ml/pytorch/code/00_baseline_bench.py`：

```python
from __future__ import annotations

import statistics
import time

import torch


def bench(fn, n_warmup: int = 5, n_iters: int = 20) -> tuple[float, float]:
    for _ in range(n_warmup):
        fn()
    times_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times_ms), min(times_ms)


def main() -> None:
    torch.manual_seed(0)
    a = torch.randn(1024, 1024)
    b = torch.randn(1024, 1024)

    for threads in (1, 2, 4, 8):
        torch.set_num_threads(threads)
        median_ms, best_ms = bench(lambda: a @ b)
        print(
            f"threads={threads}: median={median_ms:7.2f} ms  "
            f"min={best_ms:7.2f} ms  out[0,0]={float((a @ b)[0, 0]):.6f}"
        )


if __name__ == "__main__":
    main()
```

本机实测输出：

```text
threads=1: median=  17.55 ms  min=  17.28 ms  out[0,0]=-10.616885
threads=2: median=   9.30 ms  min=   9.23 ms  out[0,0]=-10.616885
threads=4: median=   5.37 ms  min=   5.33 ms  out[0,0]=-10.616885
threads=8: median=   5.34 ms  min=   5.29 ms  out[0,0]=-10.616885
```

读法：

- **1→2→4 几乎线性加速**（17.55 → 9.30 → 5.37 ms）；**4→8 不再变快**（5.34 ms），因为 8 个逻辑核里只有 4 个物理核，hyperthread 对这类 dense matmul 帮助有限。
- **`out[0,0]` 在四种线程数下都是 `-10.616885`**：这个 shape、这个 CPU 后端、这次运行里结果一致。不要把它推广成「多线程永远确定」——归约顺序、线程数、后端都可能改变最后几位；需要 bitwise 复现时要用 Ch 18 的 determinism 设置和测试。
- **warmup 的意义**：第一次调用可能包含线程池初始化、内存页分配、cache 冷启动；小 shape 上差距不一定大，但到首次 `torch.compile` 或首次大张量分配时，差距会完全不同。固定 warmup + 多轮 + 中位数，是最低限度的实验纪律。
- **这个数字不是「PyTorch 的 matmul 速度」**：它是「本机、1024×1024、float32、这个 wheel、这个线程数、这个时刻」的数字。同一段脚本我在另一轮跑过 5.48 ms 到 10.87 ms 的波动（CPU 频率调节/负载），所以不写条件的性能结论没有意义。

## 第一次看三层栈：一条 `torch.add` 的旅程

把环境摸清楚后，先看一眼后面 Part 0 要拆的东西。脚本 `ml/pytorch/code/00_first_look.py`：

```python
import torch

x = torch.tensor(1.0, requires_grad=True)
y = x + 1.0
print("y =", y)
print("y.grad_fn =", type(y.grad_fn).__name__)
print("x.is_leaf =", x.is_leaf, " y.is_leaf =", y.is_leaf)

op = torch.ops.aten.add.Tensor
print("op =", op)
print("schema =", op._schema)

dump = torch._C._dispatch_dump("aten::add.Tensor")
for line in dump.splitlines()[:8]:
    print(line)
```

本机实测输出：

```text
y = tensor(2., grad_fn=<AddBackward0>)
y.grad_fn = AddBackward0
x.is_leaf = True  y.is_leaf = False
op = aten.add.Tensor
schema = aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
name: aten::add.Tensor
schema: aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
debug: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterSchema.cpp:6
alias analysis kind: FROM_SCHEMA
MkldnnCPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterMkldnnCPU_0.cpp:161 :: (Tensor _0, Tensor _1, Scalar _2) -> Tensor _0 [ boxed unboxed ]
ZeroTensor: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterZeroTensor_0.cpp:113 :: (Tensor _0, Tensor _1, Scalar _2) -> Tensor _0 [ boxed unboxed ]
Tracer: registered at /__w/pytorch/pytorch/torch/csrc/autograd/generated/TraceType_2.cpp:7396 :: (Tensor _0, Tensor _1, Scalar _2) -> Tensor _0 [ boxed unboxed ]
FuncTorchBatched: registered at /__w/pytorch/pytorch/aten/src/ATen/functorch/BatchRulesBinaryOps.cpp:472 :: (Tensor _0, Tensor _1, Scalar _2) -> Tensor _0 [ boxed unboxed ]
```

同一行 `x + 1.0` 里已经出现了三条线索：

1. **Autograd**：`x` 是叶子张量，结果 `y` 挂了 `AddBackward0`——反向图是运行时动态建出来的。Ch 08–11 拆它。
2. **算子 schema**：`aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor`。`aten::add` 有多个 overload（Tensor、Scalar、out 等）；`torch.ops.aten.add.Tensor` 是其中一个 `OpOverload`。Ch 02 讲 dispatcher 怎么从一次调用走到具体 kernel。
3. **Dispatch key 表**：`_dispatch_dump` 里出现 `MkldnnCPU`、`ZeroTensor`、`Tracer`、`FuncTorchBatched`、`CPU`、`Meta`、`SparseCPU`……这些 key 就是「同一算子在不同语义/设备下各有一份实现」的索引。Ch 01 先把全景画出来，Ch 02 再进表。

> 这里只是预告。第 1 章会把「Python → C++ → kernel」的三层栈完整走一遍；现在只要记住：你在 Python 里看到的 `torch.add`，只是这条链的最上端。

## 没有 GPU 的机器上，CUDA 代码会怎样

```python
import torch

print(torch.cuda.is_available())
try:
    torch.ones(2, device="cuda")
except Exception as e:
    print(type(e).__name__, ":", str(e))
```

本机实测：

```text
False
AssertionError : Torch not compiled with CUDA enabled
```

两点：

- 这是 **build 层**的缺失（CPU-only wheel 里根本没编 CUDA backend），不是驱动没装好。换一台有 GPU 的机器、装 CUDA wheel 后，这段代码才可能走通。
- 本课用 `guided` 标记这类内容：给源码路径、步骤、预期行为，但不在没有硬件的机器上伪造输出。CPU 侧的 dispatcher、autograd、nn、DataLoader、`torch.compile`（Inductor CPU 后端）都可以在本机完整实测。

## 踩雷集锦

1. **用系统 Python 跑课程脚本，或装了多个 torch。** 症状：明明升了级，行为还是旧的。检查 `sys.executable` 与 `torch.__file__` 是否都指向 `.scratch/pytorch-env`。以后每条命令都用 venv 里的 python。
2. **`torch.version.cuda` 是 `None`，以为装坏了。** CPU-only wheel 本来就是这样；判断能不能用 CUDA，要看 `torch.cuda.is_available()` 以及 `torch.ones(1, device="cuda")` 的实际结果。
3. **把 `os.cpu_count()` 当成 PyTorch 线程数。** 本机 8 逻辑核，默认 `get_num_threads()` 是 4；benchmark 里设 8 线程不会让这个 matmul 更快。性能记录要写清线程数。
4. **只跑一次计时就下结论。** 本机同一段 1024×1024 matmul 出现过 5.48 ms 与 10.87 ms 两个量级的读数（CPU 频率/负载波动）。至少 warmup + 多轮 + 报中位数/最小值与区间。
5. **改了 `torch.set_default_dtype` 不还原。** 进程内全局状态，影响后续所有未显式指定 dtype 的创建。脚本结尾还原成 `float32`，或每个创建都显式写 `dtype=`。
6. **在 2.16.0+cpu 上直接 `torch.__config__.show()` 却看不到输出。** 本机实测这个版本的 `show()` 返回字符串而不是打印；用 `print(torch.__config__.show())`。不同版本行为可能不同，以自己环境的实测为准。

## 进阶：再往深一层

### 看完整构建信息

```python
import torch
print(torch.__config__.show())
```

本机前几行（实测）：

```text
PyTorch built with:
  - GCC 13.3
  - C++ Version: 202002
  - Intel(R) oneAPI Math Kernel Library Version 2026.2-Product Build 20260915 for Intel(R) 64 architecture applications
  - Intel(R) MKL-DNN v3.14.1 (Git Hash a190d4ab9b001e930d91a9c323089602b6c3d730)
  - OpenMP 201511 (a.k.a. OpenMP 4.5)
  - LAPACK is enabled (usually provided by MKL)
```

后面还有 build flags（`USE_CUDA=0`、`USE_MKL=ON`、`USE_MKLDNN=ON`、`PERF_WITH_AVX2=1` 等）。这解释了你测到的性能来自哪个 kernel 库（这里是 MKL + oneDNN，AVX2）；遇到「同一段代码在两台机器速度差一个量级」，先对比这份输出。

### 用 `collect_env` 生成可粘贴的环境报告

提 issue 或求助时，不要只写「torch 跑不起来」，附上环境报告：

```bash
.scratch/pytorch-env/bin/python -m torch.utils.collect_env
```

本机输出（节选，实测）：

```text
PyTorch version: 2.16.0+cpu
Is debug build: False
CUDA used to build PyTorch: Could not collect
OS: Ubuntu 26.04.1 LTS (x86_64)
GCC version: (Ubuntu 15.2.0-16ubuntu1) 15.2.0
Python version: 3.14.4 (main, Aug 20 2026, 10:41:58) [GCC 15.2.0] (64-bit runtime)
Is CUDA available: False
CPU(s): 8
Model name: Intel(R) Core(TM) i7-7700 CPU @ 3.60GHz
...
[pip3] numpy==2.5.5
[pip3] torch==2.16.0+cpu
```

> 在 2.16.0+cpu 上直接 `python -m torch.utils.collect_env` 会先打印一条 `<frozen runpy>:128: RuntimeWarning`（模块被提前导入导致）；不影响后面的报告。想避开警告可以调 `torch.utils.collect_env.get_pretty_env_info()`。

### 影响实验的环境变量

这一章实际影响线程状态的是 `OMP_NUM_THREADS` / `MKL_NUM_THREADS`（本机都未设置，所以走默认 4）。它们必须在解释器启动前设置才稳定，运行中改它们不能可靠覆盖已经创建的线程池；运行中要改线程数，用 `torch.set_num_threads()`。后面还会遇到：`TORCH_LOGS`（Ch 22 调 compile）、`PYTORCH_CUDA_ALLOC_CONF`（Ch 20，CUDA allocator）等，遇到再讲。

## 动手练习

1. 运行 `00_env_probe.py`，把输出存进一个文本文件；和本章的输出逐行对比，列出所有不同的行，并解释每一项差异的来源。
2. 运行 `00_baseline_bench.py`，把矩阵大小改成 512 和 2048 各跑一次（线程仍为 1/2/4/8）。看看 4→8 线程的差距在哪个 shape 上会变化，并把它和物理核/逻辑核的关系联系起来。
3. 在基准脚本里加 `torch.set_default_dtype(torch.float64)`，重新跑 1024×1024，记录中位数变化（预期会更慢，但请自己测出数字）。
4. 故意把 `torch.manual_seed(0)` 删掉，连续运行两次随机数打印，观察两次结果不同；然后固定种子，确认两次一致。
5. 用 `python -c "import torch; print(torch.__config__.show())"` 找到 `USE_CUDA=` 与 `USE_MKL=` 两行，抄下来；再判断本机的 `torch.ones(2, device="cuda")` 会抛什么错、为什么。

## 本章重点整理

- **基线 = 代码 + 环境 + 隐式状态 + 输出**。只记代码和结果，实验不可复现。
- 本机基线：Python 3.14.4、`torch 2.16.0+cpu`、Linux x86_64、4 物理核 / 8 逻辑核、无 GPU；默认 `float32`、4 线程、`float32_matmul_precision=highest`。
- `torch.set_default_dtype`、`torch.set_num_threads`、`manual_seed` 都是进程级状态；写库和做实验时不要假设默认值。
- 线程数默认按物理核数走（这里 4），不是逻辑核数（8）；4→8 对 dense matmul 没有收益。
- 性能数字必须带条件（shape、dtype、线程、warmup、轮数、机器）；无条件的「更快」不可信。
- CPU-only wheel 的 CUDA 报错是 build 层缺失；涉及 CUDA/多卡的章节标 `guided`。

## 自我检核

- [ ] 不看笔记，能说出为什么必须用 venv + CPU-only wheel，以及怎样确认自己没有用错解释器。
- [ ] 能解释 `cpu_count == 8` 与 `get_num_threads() == 4` 为什么不矛盾。
- [ ] 能说出为什么「跑一次计时」不足以支撑性能结论，并给出一个可复现的测量协议。
- [ ] 能解释 `x + 1.0` 的输出里 `grad_fn`、`aten::add.Tensor` schema、`_dispatch_dump` 这些线索分别对应 Part 0 的哪一章。
- [ ] 知道本机环境与 `guided` 标记的边界：哪些内容能实测，哪些不能。

## 延伸阅读

- **[Get Started — PyTorch 官方安装页](https://pytorch.org/get-started/locally/)**
  - **读哪里**：选 OS / Compute Platform 的交互表，看 CPU 与 CUDA wheel 的安装命令差异。
  - **为什么读**：本章 venv 与 `--index-url .../cpu` 的官方依据；换机器搭环境时按它选 wheel。
- **[PyTorch Docs — Reproducibility（Randomness）](https://pytorch.org/docs/stable/notes/randomness.html)**
  - **读哪里**：前半段关于随机种子、DataLoader worker、CUDA 随机性与确定性算法的说明。
  - **为什么读**：本章只固定了 CPU 种子；这篇讲清楚「可复现」还缺哪些条件，对应 Ch 18。
- **[PyTorch Docs — CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html)**
  - **读哪里**：开头「Asynchronous execution」与显存管理小节。
  - **为什么读**：解释为什么 CPU-only build 的行为与 CUDA build 不同；Ch 07/20 的正式材料。
- **[PyTorch Internals](http://blog.ezyang.com/2019/05/pytorch-internals/) — Edward Yang（2019）**
  - **读哪里**：从开头到 Tensor、`TensorImpl`、Storage 的部分。
  - **为什么读**：读完本章会对 `torch.__file__` 下的代码好奇；这篇是理解 Ch 01–03 的最佳导览。
- **[torch.set_num_threads 文档](https://pytorch.org/docs/stable/generated/torch.set_num_threads.html)**
  - **读哪里**：整页很短；记住它只影响进程内并行计算线程，不保证与 `OMP_NUM_THREADS` 的交互在所有场景一致。
  - **为什么读**：本章 benchmark 用到了它，Ch 19 会继续展开。

现在环境已经可复现，下一步把「一次普通调用在 PyTorch 内部经过哪几层」完整画出来。

→ [Ch 01 PyTorch 全景：从 Python 调用到 kernel 的三层栈](./01-pytorch-architecture-map.md)
