# Ch 07 — 设备、stream 与异步执行语义

> **目标**：分清「设备描述符」「张量所在设备」「当前构建是否有该后端」三件事；掌握 `.to()`/`.cpu()` 何时返回 self、何时拷贝，`torch.set_default_device` 的作用范围，meta 设备与 CPU-only 构建的真实报错；建立 CUDA stream / event / `non_blocking` / caching allocator 的异步执行模型（CUDA 部分为 guided）。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，15 GiB RAM，无 GPU。CPU 侧行为均为本机实测；需要 CUDA 的段落标 `guided`，只给官方文档与源码依据，不伪造运行输出。

## 为什么需要这个？

模型代码里最常出现的一行是 `.to(device)`。它看起来像类型转换，其实同时涉及三件事：张量有没有被复制、复制发生在哪个执行队列、调用方什么时候被阻塞。把这三件事混在一起，就会在生产里遇到下面这些症状：

- 训练循环里每个 batch 都 `.to(device)`，profile 里看到传输和同步比计算还贵；
- 做性能对比时忘了 `torch.cuda.synchronize()`，测到的只是 kernel 入队耗时；
- 用了 `non_blocking=True` 仍然没有重叠，或者反过来在拷贝完成前改了源张量，拿到脏数据；
- 在 CI 的 CPU-only 机器上，`torch.cuda.memory_allocated()` 返回 `0`，监控面板显示「显存正常」，其实机器上根本没有 CUDA；
- `x.to("cpu")` 没拷贝，`x.to("cpu:0")` 却拷贝了，调试时 `data_ptr` 对不上。

这些都不是「API 记错了」，而是对设备边界和异步执行模型没有心智模型。更早的框架把张量固定在 CPU 或某块 GPU 上，搬运由框架隐式完成；PyTorch 把设备作为张量元数据的一部分，把搬运和执行队列暴露给用户，换来灵活性和可控性，代价就是每个 `device` 参数和每个 `non_blocking` 参数都成了语义的一部分。

这一章只解决两个问题：**张量在哪个设备上、一次转换会不会拷贝**；**GPU 工作如何入队、什么时候必须同步**。显存分配器与 CUDA graphs 的完整细节留到 Ch 20，本章只给出读源码所需的入口。

## 先建立直觉

把 host（CPU 线程）和 device（GPU）想成两个有各自时钟的房间。host 线程把任务写到 device 的队列里就返回；device 按队列顺序执行。在默认配置下，每个设备有一条默认 stream：

```
host (CPU 进程)                               device (GPU，guided)
┌──────────────────────────────────┐         ┌───────────────────────────────┐
│ Python 线程                      │         │ 默认 stream（FIFO）            │
│   a = a.to("cuda")  ──enqueue──► │         │  ┌───────┐  ┌─────┐  ┌─────┐ │
│   y = a @ b         ──enqueue──► │         │  │ H2D   │→ │ gemm│→ │ add │ │
│   loss = y.sum()    ──enqueue──► │         │  └───────┘  └─────┘  └─────┘ │
│   loss.item()       ◄──同步点─── │         │                               │
│                                  │         │ 其他 stream（并发，需显式同步）│
└──────────────────────────────────┘         └───────────────────────────────┘
```

关键推论：

- **队列内有序，队列间无序**：同一 stream 上的 kernel 按入队顺序执行；不同 stream 上的 kernel 可能并发，需要 `wait_stream` / `wait_event` 显式建立依赖。
- **host 时间 ≠ device 时间**：host 调用的耗时主要是入队与 Python/dispatcher 开销；要测 device 上的真实执行时间，必须同步或用 Event。
- **转移默认同步**：`to()` / `cuda()` 的 host↔device 拷贝默认会在拷贝后等待（`non_blocking=False`）；`non_blocking=True` 才跳过这次等待，但能否真正与计算重叠取决于 pinned memory 和拷贝方向。

`.to()` 的判断可以画成一棵小决策树：

```
x.to(device, dtype):
  dtype 与 device 都已是目标值，且未指定 copy=True
        └─► 返回 x 本身（不分配、不拷贝）
  否则
        └─► 返回新 Tensor；设备变了走 H2D/D2H 拷贝，dtype 变了走类型转换
```

CPU 上也能观察这套语义的大部分：`.to("cpu")` 返回 self，`.to(torch.float64)` 拷贝，`.to("cpu:0")` 因为设备描述符不同而拷贝；`pin_memory()`、CUDA stream 等则在 CPU-only 构建上给出确定的报错。先用本机把确定性部分钉死，再理解 guided 的 GPU 行为。

## 设备对象与 `.to()` 的拷贝规则

`torch.device` 只是「设备类型 + 可选序号」的描述符，构造它不需要真的有硬件。`cpu` 与 `cuda` 的 index 可以是 `None`（表示当前设备）或显式整数。下面这段独立脚本在本机实测：

```python
import torch

x = torch.tensor([1.0, 2.0])
print("x.device:", x.device, "x.dtype:", x.dtype)
print("x.to('cpu') is x:", x.to("cpu") is x)
print("x.cpu() is x:", x.cpu() is x)
print("x.to('cpu', non_blocking=True) is x:", x.to("cpu", non_blocking=True) is x)
print("x.to(torch.float64) is x:", x.to(torch.float64) is x)
print("x.to('cpu', copy=True) is x:", x.to("cpu", copy=True) is x)
print("x.to('cpu:0') is x:", x.to("cpu:0") is x, "device:", x.to("cpu:0").device)
print("device('cpu') == device('cpu:0'):", torch.device("cpu") == torch.device("cpu:0"))
y = torch.tensor([1, 2], dtype=torch.int64)
print("x.to(other):", x.to(y).dtype, x.to(y).device)
```

本机实测输出：

```text
x.device: cpu x.dtype: torch.float32
x.to('cpu') is x: True
x.cpu() is x: True
x.to('cpu', non_blocking=True) is x: True
x.to(torch.float64) is x: False
x.to('cpu', copy=True) is x: False
x.to('cpu:0') is x: False device: cpu
device('cpu') == device('cpu:0'): False
x.to(other): torch.int64 cpu
```

逐项读：

- `.to("cpu")`、`.cpu()`、`.to(torch.device("cpu"))` 都返回**同一个 Python 对象**。`Tensor.to` 文档（2.16）写明：dtype 与 device 都已匹配时返回 self，否则返回拷贝。判断是否拷贝不能看 `device` 字符串是否相似，要看对象身份或 `data_ptr()`。
- `.to(torch.float64)` 返回新张量，`data_ptr` 不同；`.to("cpu", copy=True)` 即使设备已经匹配也强制拷贝。
- `torch.device("cpu") != torch.device("cpu:0")`，于是 `.to("cpu:0")` 按「device 不匹配」走拷贝分支；返回张量的 `.device` 仍然打印为 `cpu`（不显示 index 0）。这是 2.16.0+cpu 的实测行为，写代码时不要依赖 `cpu:0` 作为 no-op 写法。
- `x.to(other)` 采用 `other` 的 dtype 和 device；`requires_grad=True` 的浮点张量转成整数类型时 `requires_grad` 变为 `False`（文档 Note 与实测一致）。
- `non_blocking=True` 在没有真实跨设备拷贝时（同设备且 dtype 匹配）只是返回 self；它不会把 dtype 转换变成异步。
- `.to()` 还支持 `memory_format=`（Ch 06 的 `channels_last` 就在这里传入）；不同 `memory_format` 可能触发布局转换与拷贝。

## 默认设备：进程级开关

`torch.set_default_device` 和 Ch 00 的 `set_default_dtype` 一样是进程级状态：影响之后所有未显式写 `device=` 的张量创建。下面脚本同样可独立运行：

```python
import torch

torch.set_default_device("meta")
print("default tensor device:", torch.ones(1).device)
torch.set_default_device("cpu")
print("reset:", torch.ones(1).device)

try:
    torch.set_default_device("cuda")
    torch.ones(1)
except Exception as exc:
    print("default cuda create ->", type(exc).__name__, ":", exc)
finally:
    torch.set_default_device("cpu")
```

本机实测输出：

```text
default tensor device: meta
reset: cpu
default cuda create -> AssertionError : Torch not compiled with CUDA enabled
```

`set_default_device("meta")` 后 `torch.ones(1)` 直接落在 meta 设备上，不需要任何数据存储；`set_default_device("cuda")` 本身不检查构建能力，直到真正创建张量才抛 `AssertionError: Torch not compiled with CUDA enabled`。`set_default_device("bogus")` 会抛 `RuntimeError`，完整消息以本机 `code/07_01_devices_and_transfers.py` 的输出为准。调用方记得在 `finally` 里恢复，否则会污染同一进程里后续的实验（这一点和默认 dtype 的坑完全相同）。

## CPU-only build 上的设备边界：meta 与 CUDA 报错

meta 设备是「只有元数据、没有数据」的张量。它保留 shape、dtype、stride 和 device，但没有 Storage，因此常被用来做形状推导和编译追踪。本机实测：

```python
import torch

x = torch.tensor([1.0, 2.0])
meta = x.to("meta")
print("meta.device:", meta.device, "is_meta:", meta.is_meta, "data_ptr:", meta.data_ptr())
try:
    meta.to("cpu")
except Exception as exc:
    print("meta.to('cpu') ->", type(exc).__name__, ":", exc)

torch.set_default_device("meta")
print("default tensor device:", torch.ones(1).device)
torch.set_default_device("cpu")
print("reset:", torch.ones(1).device)
```

本机实测输出：

```text
meta.device: meta is_meta: True data_ptr: 0
meta.to('cpu') -> NotImplementedError : Cannot copy out of meta tensor; no data!
default tensor device: meta
reset: cpu
```

`meta.data_ptr()` 返回 `0`，因为根本没有分配内存；`meta.to("cpu")` 和 `meta.tolist()` 都抛 `NotImplementedError: Cannot copy out of meta tensor; no data!`。meta 张量可以参与 shape 推理和部分算子推导，但不能参与需要真实数值的运算或 `.item()`。Ch 22 的 `torch.compile` / Ch 27 的 `torch.export` 会反复借用这个特性。

接着看 CPU-only wheel 请求 CUDA 时的真实行为：

```python
import torch

print("is_available:", torch.cuda.is_available(), "is_built:", torch.backends.cuda.is_built())
print("device_count:", torch.cuda.device_count(), "version.cuda:", torch.version.cuda)
print("device object is constructible:", torch.device("cuda:0"))
for label, fn in [
    ("torch.ones(2, device='cuda')", lambda: torch.ones(2, device="cuda")),
    ("x.cuda()", lambda: torch.tensor([1.0]).cuda()),
    ("torch.cuda.Stream()", lambda: torch.cuda.Stream()),
    ("torch.cuda.Event()", lambda: torch.cuda.Event()),
    ("torch.cuda.synchronize()", lambda: torch.cuda.synchronize()),
]:
    try:
        fn()
    except Exception as exc:
        print(f"{label} -> {type(exc).__name__}: {exc}")
```

本机实测输出：

```text
is_available: False is_built: False
device_count: 0 version.cuda: None
device object is constructible: cuda:0
torch.ones(2, device='cuda') -> AssertionError: Torch not compiled with CUDA enabled
x.cuda() -> AssertionError: Torch not compiled with CUDA enabled
torch.cuda.Stream() -> RuntimeError: torch.cuda.Stream requires CUDA support
torch.cuda.Event() -> RuntimeError: Tried to instantiate dummy base class Event
torch.cuda.synchronize() -> AssertionError: Torch not compiled with CUDA enabled
```

这些报错来自不同层，读法不同：

- `torch.cuda.is_available()` 为 `False`、`torch.backends.cuda.is_built()` 为 `False`、`torch.version.cuda` 为 `None`：当前 wheel 在**编译期**就没有 CUDA backend。`torch.device("cuda:0")` 依然能构造，因为设备对象只是字符串解析，不做能力检查。
- 张量创建、`.cuda()`、`.to("cuda")`、`torch.cuda.synchronize()`、`torch.cuda.current_stream()` 等最终触碰 CUDA 运行时的入口，抛出 `AssertionError: Torch not compiled with CUDA enabled`。
- `torch.cuda.Stream()` 先在 Python 层检查 `torch.backends.cuda.is_built()`（`torch/cuda/streams.py`），因此是 `RuntimeError: torch.cuda.Stream requires CUDA support`；`torch.cuda.Event()` 在无 CUDA 时只有 dummy base class，抛出 `RuntimeError: Tried to instantiate dummy base class Event`。同一个「没有 CUDA」的前提，报错类型并不统一，写 `except` 时不要假设只有一种异常。
- 还有一批接口**静默返回空值**：`torch.cuda.memory_allocated()`、`memory_reserved()`、`max_memory_allocated()` 返回 `0`，`memory_stats()` 返回 `OrderedDict()`，`empty_cache()` 返回 `None`；而 `memory_summary()` 抛 `KeyError: 'allocated_bytes.all.current'`，`reset_peak_memory_stats()` 抛 `AttributeError: module 'torch._C' has no attribute '_cuda_resetPeakMemoryStats'`。原因在 Python 源码里：`memory_allocated()` 只是 `memory_stats().get("allocated_bytes.all.current", 0)`，`empty_cache()` 先判断 `is_initialized()`；`reset_peak_memory_stats()` 直接调用未编译出来的 `_cuda_resetPeakMemoryStats`。

这些细节说明：**「没有 GPU」和「CPU-only build」是两层边界**。前者是驱动/硬件问题，通常能通过 `torch.cuda.is_available() == False` 与 `device_count() == 0` 判断；后者是安装的 wheel 根本不包含 CUDA backend（`is_built() == False`、`version.cuda is None`），换一台有 GPU 的机器也不会自动出现 CUDA，必须装 CUDA 版 wheel。完整探测脚本在 `ml/pytorch/code/07_02_cuda_error_probes.py`。

## pin_memory、non_blocking 与真实可重叠条件

CPU 内存默认是可换页的（pageable）：CUDA 的 DMA 引擎不能直接对可换页内存做可靠的异步传输，驱动需要先把数据拷到一块锁页（pinned / page-locked）的临时区域。`Tensor.pin_memory()` 返回一个数据位于 pinned 区域的**拷贝**；`torch.empty(..., pin_memory=True)` 直接在该区域分配；`DataLoader(..., pin_memory=True)` 让 worker 把 batch 放进 pinned 内存（Ch 15 会用到）。本机没有 accelerator，实测两次调用都给出明确错误：

```python
import torch

x = torch.tensor([1.0, 2.0])
print("x.is_pinned():", x.is_pinned())
try:
    x.pin_memory()
except Exception as exc:
    print("x.pin_memory() ->", type(exc).__name__, ":", exc)
try:
    torch.empty(2, pin_memory=True)
except Exception as exc:
    print("torch.empty(2, pin_memory=True) ->", type(exc).__name__, ":", exc)
print("x.to('cpu', non_blocking=True) is x:", x.to("cpu", non_blocking=True) is x)
```

本机实测输出：

```text
x.is_pinned(): False
x.pin_memory() -> RuntimeError : Cannot access accelerator device when none is available.
torch.empty(2, pin_memory=True) -> RuntimeError : pin_memory=True requires a CUDA or other accelerator backend; no pinned memory allocator is available on this system.
x.to('cpu', non_blocking=True) is x: True
```

在 CUDA 机器上，`x.pin_memory()` 会返回 pinned 拷贝（guided，本机未实测）。要注意官方 2.16 教程《A guide on good usage of non_blocking and pin_memory()》给出的几个反直觉结论：

- `to(device, non_blocking=True)` 的 CPU→GPU 方向，如果没有 pinned memory，调用仍会走异步拷贝，但驱动会把数据先 stage 到 pinned buffer；也就是说 **pinned 不是「异步开关」，而是「省掉一次内部 stage、真正能与 kernel 重叠」的条件**。一次性小拷贝时 `tensor.pin_memory().to(device, non_blocking=True)` 甚至可能比直接 `tensor.to(device)` 更慢，因为 pinning 本身有成本。
- 默认 `non_blocking=False` 时，H2D 拷贝会在拷贝后做一次 stream 同步，所以 host 会等到拷贝完成；GPU 计算 kernel 本身仍然是异步入队的。
- `cuda_tensor.to("cpu", non_blocking=True)` 之后，若没有显式同步就读取 CPU 张量，可能读到尚未写入完成的数据；`non_blocking=True` 下 CPU→GPU 拷贝时也不要在拷贝完成前修改 pinned 源张量。
- 显存与主机内存都是有限资源：过度使用 pinned memory 会挤压系统可用 RAM；官方文档建议只在确有重叠收益的大块、重复传输上使用。

结论：`non_blocking=True` 必须和「方向 + 是否 pinned + 何时同步 + 源数据生命周期」一起设计，单独加一个参数不会自动带来加速。

## 底层机制：CUDA stream、event 与异步执行（guided）

> 本段未在本机实测，为理论预期/官方文档行为。依据：PyTorch 2.16 文档 [CUDA semantics — Asynchronous execution / CUDA streams](https://docs.pytorch.org/docs/2.16/notes/cuda.html#asynchronous-execution)、[torch.cuda API（Stream / Event）](https://docs.pytorch.org/docs/2.16/cuda.html#torch.cuda.Stream)、本地 `torch/cuda/streams.py`，以及 GitHub `v2.16.0` 的 `c10/cuda/CUDAStream.h`、`torch/csrc/cuda/Stream.cpp`。

```
host 线程      to() ─ enqueue ─► a @ b ─ enqueue ─► sum ─ enqueue ─► .item() / synchronize()
                    │               │                │
default stream     H2D copy ──────► gemm ──────────► reduce ──────────► D2H copy
                    └── 入队立即返回；只有同步点才让 host 等 device ──┘
```

### stream：线性执行队列

CUDA stream 是绑定到某个设备上的线性执行序列。不显式创建时，每个设备有一条默认 stream；同一 stream 内的操作按创建顺序串行执行，不同 stream 之间没有隐含顺序。`torch.cuda.Stream(device=...)` 创建新 stream，`with torch.cuda.stream(s):` 把块内操作切到 `s` 上，`torch.cuda.current_stream()` 返回当前 stream。

跨 stream 的依赖必须显式建立（官方 CUDA semantics 的经典例子）：

```python
# guided：需要在有 CUDA 的机器上运行；本机未实测
import torch

device = torch.device("cuda:0")
s = torch.cuda.Stream(device=device)
a = torch.empty((1024, 1024), device=device)

s.wait_stream(torch.cuda.default_stream(device))  # s 等默认 stream 当前已入队的工作
with torch.cuda.stream(s):
    out = torch.sum(a)          # 在 s 上执行
a.record_stream(s)              # 告诉 caching allocator：s 用完前不要复用 a 的存储
s.synchronize()                 # host 等 s 上所有工作完成

# 反向传播同理：每个 backward op 在对应 forward 所用的 stream 上执行；
# 若前向在多个 stream 上跑，梯度跨 stream 使用时需要 wait_stream / wait_event。
```

三个容易漏掉的点：

- `wait_stream` 只影响**调用之后**入队到该 stream 的工作，不会阻塞 host；它是在 stream 之间插一个依赖。
- `record_stream` 是给 caching allocator 的提示。它不建立计算依赖，只防止张量在 Python 侧被释放后，其显存块被分配器提前复用给别的 stream；跨 stream 共享存储时必须配对使用。
- `s.synchronize()` 只等这一条 stream；`torch.cuda.synchronize()` 等当前设备所有 stream；`Event.synchronize()` 等指定事件之前的工作。

### event：轻量同步点与计时器

`torch.cuda.Event(enable_timing=True)` 可以记录时间点并测量之间耗时。正确的计时方式是把 Event 插到 stream 上，最后同步一次：

```python
# guided：需要在有 CUDA 的机器上运行；本机未实测
import torch

device = torch.device("cuda")
a = torch.randn(4096, 4096, device=device)
b = torch.randn(4096, 4096, device=device)
torch.cuda.synchronize()                 # 清掉之前的入队工作

start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
start.record()
c = a @ b                                # 入队后 host 立即继续
end.record()
torch.cuda.synchronize()                 # 等 end 真正执行完
print("gemm ms:", start.elapsed_time(end))
```

如果只用 `time.perf_counter()` 包住 `a @ b` 而不做同步，测到的是 Python/调度器/入队开销；对于大矩阵乘，它可能比真实 kernel 小几个数量级。反过来，在 benchmark 循环里每一步都 `synchronize()` 会把流水线打断，测到的是「同步后的单发延迟」。两种数字回答不同问题，报告时必须写清测量协议（是否预热、是否同步、用 Event 还是 wall clock）。

调试异步报错时，可以设置环境变量 `CUDA_LAUNCH_BLOCKING=1` 让每个 CUDA kernel 同步执行，这样异常栈能对上真正出错的 op；注意它会让性能大幅下降，只用于定位。CUDA graphs（`torch.cuda.CUDAGraph`、warmup、静态输入输出、capture 限制）把一段 stream 录制下来重复发射，属于 Ch 20 的运行时主题，这里只标记入口。

## 对比与取舍

| 方案 | 行为 | 何时用 | 主要代价 / 边界 |
|---|---|---|---|
| `x.to(device)` / `.cpu()` | 设备或 dtype 不匹配时返回拷贝；匹配时返回 self | 一般搬运与类型转换 | 每次调用都可能分配；默认同步拷贝 |
| `x.cuda()` | `to("cuda")` 的快捷写法 | 代码明确只跑 CUDA 时 | 不可移植；无 CUDA build 直接报错 |
| 创建时 `device=` | 直接在目标设备分配 | 初始化权重、mask、buffer | 需要提前知道 device；不能解决数据搬运 |
| `non_blocking=True` | 跳过 host 侧同步（若可异步） | 大块 H2D、pinned 源、可重叠流水线 | pinned 成本；需管理同步与源数据生命周期 |
| 默认 stream | 同设备操作默认有序 | 绝大多数训练/推理代码 | 多 stream 并发收益用不上 |
| 显式 `Stream` | 允许并发，需手写依赖与 `record_stream` | 多流流水线、异步拷贝与计算重叠 | 依赖/生命周期错误会变成静默脏数据或 allocator 复用 bug |
| `Event` | 轻量依赖点与 device 计时 | 跨 stream 同步、benchmark | 仍需最终同步；不能替代正确依赖设计 |
| meta 设备 | 只有元数据，无数据 | 形状推导、编译追踪、模型导出前置 | 不能 `.item()` / `.tolist()` / 拷回 CPU |

## 踩雷集锦

1. **错误直觉：`x.cuda()` 之后所有 GPU 操作都同步完成。** 实际上设备端拷贝默认会同步 host，但后续 kernel 是异步入队的；`y = a @ b` 返回时计算可能还没开始。正确认识：host 返回 ≠ 计算完成；计时和读结果前要 `torch.cuda.synchronize()` 或用 Event。
2. **错误直觉：`time.perf_counter()` 包住 GPU 操作就是 kernel 耗时。** 这样测到的主要是入队开销，大矩阵乘会严重低估。正确认识：先 warmup，再用 Event 记录，或在计时循环外同步；报告里写清同步协议。
3. **错误直觉：`non_blocking=True` 有无 pinned memory 都一样异步。** 实际 pageable 源需要驱动先拷贝到 pinned staging buffer，无法与计算真正重叠；pinned 源拷贝也可能因为 pin 成本让一次性传输变慢。正确认识：先确认方向、是否 pinned、源是否会被并发修改，再决定是否用 `non_blocking`。
4. **错误直觉：`.to(device)` 写在 forward 里没关系，反正会复用。** 每次 forward 都会重新检查并搬运输入/常量，可能引入额外拷贝和同步；模型权重、mask、位置编码这类常量应在初始化时一次性搬到目标设备。正确认识：把 device 迁移移出热路径，用 profiler 或 `data_ptr` 变化验证。
5. **错误直觉：CPU-only 构建请求 CUDA 失败是驱动没装好。** 本机 `torch.backends.cuda.is_built()` 为 `False`、`torch.version.cuda` 为 `None`，是 wheel 本身不含 CUDA backend；驱动问题会表现为 `is_available() == False` 但 `is_built() == True`（在 CUDA 版 wheel 上）。正确认识：先看 `is_built()` 与 `version.cuda`，再判断要不要换 wheel。
6. **错误直觉：`torch.cuda.memory_allocated() == 0` 说明显存没占用。** CPU-only 构建里这些函数静默返回 `0` / 空字典，因为 `memory_allocated()` 只是从空 `memory_stats()` 取默认值；同一构建下 `memory_summary()` 会抛 `KeyError`。正确认识：监控代码先判 `torch.cuda.is_available()` 与 `is_built()`，不要用零值当健康信号。
7. **错误直觉：`x.to("cpu")` 和 `x.to("cpu:0")` 等价。** `torch.device("cpu") != torch.device("cpu:0")`，后者会触发一次拷贝，返回新对象。正确认识：设备比较按完整 device 对象（含 index）进行；想 no-op 就用与张量一致的 `.device`。
8. **错误直觉：meta 张量可以像普通张量一样打印数值。** 它没有 Storage，`data_ptr()` 为 `0`，`.item()`/`.tolist()`/`.to("cpu")` 都报 `NotImplementedError`。正确认识：meta 只用于 shape/dtype/stride 推导与图构建。

## 进阶：再往深一层

### caching allocator：allocated 与 reserved 不是一回事

CUDA 上每次 `cudaMalloc` / `cudaFree` 都很慢，PyTorch 用 caching allocator（源码入口 `c10/cuda/CUDACachingAllocator.h`）复用显存块。文档口径（[CUDA semantics — Memory management](https://docs.pytorch.org/docs/2.16/notes/cuda.html#memory-management)）：

- `torch.cuda.memory_allocated()` / `max_memory_allocated()`：当前/峰值由张量实际占用的字节数；
- `torch.cuda.memory_reserved()` / `max_memory_reserved()`：caching allocator 向 CUDA 申请并持有的总字节数（含空闲缓存块），`nvidia-smi` 看到的是这部分加上 CUDA context 等开销；
- `torch.cuda.empty_cache()`：释放未占用的缓存块给其他进程；**不会**释放仍被张量持有的显存，也不保证降低 PyTorch 自己的峰值占用；
- `memory_stats()` 给出按分配器划分的详细字典，`memory_snapshot()` 可导出完整分配轨迹；`torch.cuda.OutOfMemoryError` 在本机实测就是 `torch.OutOfMemoryError`（`RuntimeError` 子类），捕获 OOM 时不要只写 `except RuntimeError` 而误吞其它错误。

碎片与配置：2.16 文档说明缓存分配器行为由环境变量 `PYTORCH_ALLOC_CONF` 控制（`PYTORCH_CUDA_ALLOC_CONF` 为兼容别名），格式 `<option>:<value>,...`；常用项包括 `backend`（`native` 默认 / `cudaMallocAsync`）、`max_split_size_mb`（限制大块切分以缓解碎片，代价视分配模式而定）、`roundup_power2_divisions` 等；调试 `cuda-memcheck` 时可设 `PYTORCH_NO_CUDA_MEMORY_CACHING=1` 关闭缓存。Ch 20 会把这些参数和 OOM 诊断流程拆开讲。

### `torch.accelerator`：跨 accelerator 的统一入口

2.16 提供 `torch.accelerator` 作为设备无关 API（文档：[Accelerator](https://docs.pytorch.org/docs/2.16/accelerator.html)）。本机实测：

```python
import torch

print("is_available:", torch.accelerator.is_available())
print("device_count:", torch.accelerator.device_count())
print("current_accelerator:", torch.accelerator.current_accelerator())
try:
    torch.accelerator.synchronize()
except Exception as exc:
    print("synchronize ->", type(exc).__name__, ":", exc)
```

本机实测输出：

```text
is_available: False
device_count: 0
current_accelerator: None
synchronize -> RuntimeError : Cannot access accelerator device when none is available.
```

在有 GPU 的机器上，`current_accelerator()` 返回当前 accelerator 的设备类型（如 `cuda`），`torch.accelerator.synchronize()` / `memory_allocated()` 会转发到对应后端（guided，本机未实测）。写设备无关代码时可以用它替代硬编码 `"cuda"`，再按 `torch.accelerator.is_available()` 决定回退到 CPU；`torch.cuda` 下的 API 仍然存在且更细粒度，Ch 20 会对照两者。

## 动手练习

1. 运行 `ml/pytorch/code/07_01_devices_and_transfers.py`，把每条 `.to(...)` 的结果按「返回 self / 返回拷贝 / 抛异常」分类，并解释每一条的分类依据。
2. 运行 `ml/pytorch/code/07_02_cuda_error_probes.py`，把输出按「AssertionError / RuntimeError / AttributeError / KeyError / 静默返回」归类，说明每类来自哪一层。
3. 写一个函数 `describe_tensor(x)`，返回 `{"shape": ..., "dtype": ..., "device": ..., "is_meta": ..., "is_pinned": ...}`；分别对 `torch.ones(2)`、`torch.ones(2).to("meta")`、`torch.ones(2).to("cpu:0")` 调用并对比。
4. 用 `torch.empty_strided((2, 3), (0, 1))` 造一个零 stride 张量，检查它的 `.stride()`、`.is_contiguous()` 与 `x.expand(...)` 的行为，联系练习 A 的 `expand_shape_stride`。
5. 在有 CUDA 的机器上（guided）：对同一个 2048×2048 矩阵乘，分别测「不 sync 的 wall clock」「Event elapsed」「每轮 sync 的 wall clock」，写清三次测量的条件（warmup、轮数、线程/设备、是否 pinned），比较结果的物理含义。

## 本章重点整理

- `torch.device` 是描述符；`torch.device("cuda:0")` 在 CPU-only 机器上也能构造，不代表能用 CUDA。
- `.to()` / `.cpu()` 在 dtype 与 device（含 index）都匹配且没有 `copy=True` 时返回 self；否则返回拷贝。`device("cpu") != device("cpu:0")`。
- `torch.set_default_device` 是进程级开关，影响之后所有未显式指定 `device=` 的创建；用它要像默认 dtype 一样恢复。
- meta 设备没有 Storage（`data_ptr()==0`），用于 shape/dtype/stride 推导与编译追踪，不能读数值。
- CPU-only wheel 的 CUDA 报错分多类：核心入口是 `AssertionError: Torch not compiled with CUDA enabled`，`Stream()` 是 `RuntimeError`，部分监控接口静默返回 `0`，部分抛 `KeyError`/`AttributeError`；先用 `is_built()` / `version.cuda` 判断构建能力。
- `pin_memory` 返回 pinned 拷贝（本机无 accelerator，`pin_memory()` 与 `pin_memory=True` 均抛 `RuntimeError`）；`non_blocking=True` 能否真正重叠取决于方向、pinned、源数据生命周期与同步位置。
- CUDA 上 GPU 计算异步入队：同一 stream 有序、跨 stream 无序，需 `wait_stream`/`event`/`record_stream`；计时要用 Event 或先同步；调试可用 `CUDA_LAUNCH_BLOCKING=1`。
- caching allocator 的 allocated 与 reserved 不同；`empty_cache()` 只释放空闲缓存块；`PYTORCH_ALLOC_CONF` 控制分配器行为（Ch 20 展开）。

## 自我检核

- [ ] 不看笔记，解释为什么 `x.to("cpu") is x` 为真而 `x.to("cpu:0") is x` 为假，并说出检查是否拷贝的两种方法。
- [ ] 能区分 `torch.cuda.is_available()`、`torch.backends.cuda.is_built()`、`torch.version.cuda` 三者各回答什么问题。
- [ ] 说出 CPU-only wheel 上 `x.cuda()`、`torch.cuda.Stream()`、`torch.cuda.memory_allocated()`、`torch.cuda.memory_summary()` 各自的结果类型，并解释为什么不是同一种异常。
- [ ] 能画出 host 线程与 GPU stream 的时间线，说明为什么 `a @ b` 返回不代表计算完成，以及 Event 计时的正确写法。
- [ ] 能说清 `non_blocking=True` 在 CPU→GPU 与 GPU→CPU 两个方向上的风险，以及 pinned memory 解决什么问题、带来什么成本。
- [ ] 知道 meta 张量能做什么、不能做什么，以及 `torch.set_default_device` 为什么必须在 `finally` 里恢复。
- [ ] 能说明 `memory_allocated()` 与 `memory_reserved()` 的差别，以及为什么 `empty_cache()` 不会释放仍在使用的张量显存。

## 延伸阅读

- **[CUDA semantics — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/notes/cuda.html)**
  - **读哪里**：Asynchronous execution、CUDA streams、Memory management、Use pinned memory buffers 四节；重点看 `torch.cuda.synchronize()` 与 Event 计时的官方示例。
  - **能学到什么 / 关联**：本章 guided 部分的完整依据；stream 语义、跨 stream 依赖、caching allocator 和 pinned memory 的官方口径都在这里，Ch 20 会继续展开。

- **[torch.Tensor.to — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.to.html)**
  - **读哪里**：开头三个重载与 Note 段落，尤其是「already has the correct dtype/device 时返回 self」「`non_blocking`/`copy`/`memory_format`」说明。
  - **能学到什么 / 关联**：解释本章实测的 self/拷贝规则和 `requires_grad` 在浮点→整数转换时的变化；写 device 无关工具函数前先对齐这些约定。

- **[torch.cuda API reference（Stream / Event / memory）— PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/cuda.html#torch.cuda.Stream)**
  - **读哪里**：`torch.cuda.Stream`、`torch.cuda.Event`、`torch.cuda.synchronize`、`torch.cuda.memory_allocated`、`torch.cuda.empty_cache` 条目及 `wait_stream`/`record_event` 说明。
  - **能学到什么 / 关联**：把本章的 stream/event 心智模型对应到实际 API 参数与返回语义；配合本地 `torch/cuda/streams.py` 看 Python 层封装。

- **[A guide on good usage of non_blocking and pin_memory() in PyTorch](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)**
  - **读哪里**：Asynchronous vs. Synchronous Operations with `non_blocking=True`、pinned memory 的收益与陷阱、以及「CPU→GPU 安全、其它方向需同步」的总结段落。
  - **能学到什么 / 关联**：本章「`non_blocking` 不等于自动加速」的实测/文档依据，讲清 pinned 成本、pageable staging 与源张量被修改时的竞争风险。

- **[c10/cuda/CUDAStream.h 与 c10/cuda/CUDACachingAllocator.h（PyTorch v2.16.0）](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/cuda/CUDAStream.h)**
  - **读哪里**：`CUDAStream` 接口注释与 `CUDACachingAllocator` 顶部的分配器说明；再对照 `torch/csrc/cuda/Stream.cpp` 看 Python 绑定。
  - **能学到什么 / 关联**：把「stream 是队列」「allocator 按块复用并按 stream 标记生命周期」落到 C++ 类型；读 Ch 20 的 allocator 和 graphs 前先过一遍。

下一章进入 autograd：看 `requires_grad`、`grad_fn` 和 `backward()` 如何在 eager 执行中动态建图，以及 `.detach()` 为什么共享 storage 却不建图。

→ [Ch 08 动态计算图与反向传播](./08-dynamic-graph-and-backprop.md)
