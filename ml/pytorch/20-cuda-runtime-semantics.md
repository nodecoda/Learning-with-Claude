# Ch 20 — CUDA 运行时语义：streams、allocator、pinned memory 与 CUDA graphs

> **目标**：把 CUDA 侧「host 返回不等于计算完成」这句话拆成可验证的运行时契约：stream 内的顺序与跨 stream 的显式依赖、event 计时、host↔device 拷贝与 pinned memory、caching allocator 的 allocated/reserved/碎片与 OOM，以及 CUDA graph 的捕获/重放前提。读完能判断一段计时、一段拷贝或一个 graph 捕获为什么错。

> **环境**：本机是 Linux x86_64（Intel i7-7700，4 物理核 / 8 逻辑核，15 GiB RAM），Python 3.14.4，`torch 2.16.0+cpu`（CPU-only wheel，`torch.backends.cuda.is_built() == False`、`torch.cuda.is_available() == False`），无 GPU。**本章所有 CUDA 行为均为 `guided`：代码与结论来自官方文档与 v2.16.0 源码，未在本机 CUDA 上实测；CPU 侧边界探测与报错为真实运行结果。**

## 为什么需要这个？

[Ch 07](./07-device-streams-and-async.md) 已经讲过设备对象、`.to()` 和「kernel 默认异步入队」。这一章继续往下问：如果一行 `loss.backward()` 返回到 Python 时 GPU 可能还没算完，那么：

- 你测到的时间到底是谁的时间？为什么 `time.perf_counter()` 包住 `a @ b` 会严重低估？
- 你在 stream A 上生成的张量，什么时候可以安全地在 stream B 上消费？既然这是同一块显存，为什么还需要 `wait_stream` 和 `record_stream`？
- `torch.cuda.memory_allocated()` 和 `memory_reserved()` 为什么一个降回 0、另一个不降？`empty_cache()` 到底释放了什么？
- `CUDA out of memory` 时，是张量真的占满了显存，还是缓存块切得太碎？
- CUDA graph 为什么能把重复 launch 的开销压下去，又有哪些代码不能出现在捕获区间？

这些问题的共同点是：CUDA 的执行模型是**异步流 + 缓存分配器 + 设备端事件**三层契约。只记住「`.item()` 会同步」不够，因为同步发生在不同位置、代价不同，而且有些同步不会出现在你写的代码里。

先说明本章的边界：本机是 CPU-only 构建，不能运行任何 CUDA kernel。因此你会看到两种内容交替出现：

1. **真实实测（CPU 侧）**：`20_01_cuda_capability_probes.py` 探测 build、device、stream/event 构造、pinned 请求和 allocator 查询在这台机器上的真实返回与异常。
2. **`guided`（CUDA 侧）**：streams/events、allocator 行为、CUDA graph 代码与结论，明确标注「本段未在本机实测」，依据是 PyTorch 2.16 官方文档与 `v2.16.0` 源码；真正运行需要在装有 CUDA wheel 与 NVIDIA GPU 的机器上执行 `20_02_cuda_semantics_guided.py`。

## 先建立直觉

先看单 stream 的时间线。host 线程负责把操作「入队」，device 按队列顺序执行：

```
host (CPU)         enqueue copy H->D   enqueue kernel A   enqueue kernel B   enqueue copy D->H
   │                    │                   │                  │                  │
   ├── 返回 ────────────┴───────────────────┴──────────────────┴──────────────────┤
   │                           host 已经跑到下一行 Python，device 还在后面追      │
   ▼
device (GPU)  ────── copy ──────► kernel A ──────► kernel B ──────► copy ──────► 完成
                            ▲                      ▲
                     同一个 stream 内严格顺序      跨 stream 不再有顺序保证
```

跨 stream 时，host 必须显式建立依赖，否则会出现两种错误：数据竞争（consumer 读到旧值）和 use-after-free（allocator 提前复用显存）：

```
default stream:   [produce a] ─────────────────────────────►
                                     │
                                     ├─ side.wait_stream(default)   ← 让 side 等 producer
side stream:                         ▼
                                  [consume a] ──► 完成
                                     │
                                     └─ default.wait_stream(side)   ← 需要时再让 default 等 side
                                     └─ a.record_stream(side)       ← 告诉 allocator：a 还会被 side 用
```

最后一行 `record_stream` 是很多显存 bug 的来源：**张量对象的 Python 引用释放时机**与**设备端最后使用时机**不是同一件事。allocator 只跟踪它知道的 stream；如果张量在 side stream 上使用过，就必须让 allocator 知道，避免它在 default stream 上被提前回收再分配。

计时同理。GPU 计时不是「在 Python 里掐表」，而是「在 stream 上插两个事件，读它们之间的设备时间戳」：

```
start_event.record() → [kernel A] → [kernel B] → end_event.record()
end_event.synchronize()
elapsed = start_event.elapsed_time(end_event)   ← 设备时间，不受 host 入队延迟影响
```

## CPU 侧能真实测到的边界：build、device 与静默返回值

在写任何 CUDA 代码之前，先分清楚三个不同层次的问题：

| 层次 | 问题 | 本机实测值 |
|---|---|---|
| build | wheel 里有没有编译 CUDA backend | `torch.backends.cuda.is_built() == False`、`torch.version.cuda is None` |
| availability | 当前能否找到可用 GPU | `torch.cuda.is_available() == False`、`device_count() == 0`、`get_arch_list() == []` |
| descriptor | 能否构造设备对象 | `torch.device("cuda:0")` 正常返回 `cuda:0` |

完整脚本是 `ml/pytorch/code/20_01_cuda_capability_probes.py`：

```python
from __future__ import annotations

import torch


def probe(label: str, fn) -> None:
    try:
        value = fn()
    except Exception as exc:  # noqa: BLE001 - 演示真实异常类型与消息
        print(f"{label}: {type(exc).__name__}: {exc}")
    else:
        print(f"{label}: OK -> {value!r}")


def main() -> None:
    print("== build capability ==")
    print("torch:", torch.__version__)
    print("torch.version.cuda:", torch.version.cuda)
    print("torch.cuda.is_available():", torch.cuda.is_available())
    print("torch.cuda.device_count():", torch.cuda.device_count())
    print("torch.backends.cuda.is_built():", torch.backends.cuda.is_built())
    print("torch.cuda.is_initialized():", torch.cuda.is_initialized())
    print("get_arch_list():", torch.cuda.get_arch_list())
    print("== device descriptor vs device operation ==")
    print("torch.device('cuda:0'):", torch.device("cuda:0"))
    x = torch.tensor([1.0, 2.0])
    probe("torch.ones(2, device='cuda')", lambda: torch.ones(2, device="cuda"))
    probe("x.to('cuda')", lambda: x.to("cuda"))

    print("== streams, events, graphs ==")
    probe("torch.cuda.synchronize()", lambda: torch.cuda.synchronize())
    probe("torch.cuda.current_stream()", lambda: torch.cuda.current_stream())
    probe("torch.cuda.Stream()", lambda: torch.cuda.Stream())
    probe("torch.cuda.Event()", lambda: torch.cuda.Event())
    probe("torch.cuda.CUDAGraph()", lambda: torch.cuda.CUDAGraph())
    probe("is_current_stream_capturing()", lambda: torch.cuda.is_current_stream_capturing())

    print("== pinned memory ==")
    probe("x.is_pinned()", lambda: x.is_pinned())
    probe("x.pin_memory()", lambda: x.pin_memory())
    probe("torch.empty(2, pin_memory=True)", lambda: torch.empty(2, pin_memory=True))
    print("== allocator queries ==")
    probe("memory_allocated()", lambda: torch.cuda.memory_allocated())
    probe("memory_reserved()", lambda: torch.cuda.memory_reserved())
    probe("memory_stats()", lambda: torch.cuda.memory_stats())
    probe("empty_cache()", lambda: torch.cuda.empty_cache())
    probe("memory_summary()", lambda: torch.cuda.memory_summary())
    probe("get_allocator_backend()", lambda: torch.cuda.get_allocator_backend())

    print("== OOM exception class ==")
    print("torch.cuda.OutOfMemoryError:", torch.cuda.OutOfMemoryError)
    print("is torch.OutOfMemoryError:", torch.cuda.OutOfMemoryError is torch.OutOfMemoryError)
    print("issubclass RuntimeError:", issubclass(torch.cuda.OutOfMemoryError, RuntimeError))


if __name__ == "__main__":
    main()
```

本机真实运行输出：

```text
== build capability ==
torch: 2.16.0+cpu
torch.version.cuda: None
torch.cuda.is_available(): False
torch.cuda.device_count(): 0
torch.backends.cuda.is_built(): False
torch.cuda.is_initialized(): False
get_arch_list(): []
== device descriptor vs device operation ==
torch.device('cuda:0'): cuda:0
torch.ones(2, device='cuda'): AssertionError: Torch not compiled with CUDA enabled
x.to('cuda'): AssertionError: Torch not compiled with CUDA enabled
== streams, events, graphs ==
torch.cuda.synchronize(): AssertionError: Torch not compiled with CUDA enabled
torch.cuda.current_stream(): AssertionError: Torch not compiled with CUDA enabled
torch.cuda.Stream(): RuntimeError: torch.cuda.Stream requires CUDA support
torch.cuda.Event(): RuntimeError: Tried to instantiate dummy base class Event
torch.cuda.CUDAGraph(): RuntimeError: Tried to instantiate dummy base class CUDAGraph
is_current_stream_capturing(): RuntimeError: Tried to instantiate dummy base class _cuda_isCurrentStreamCapturing
== pinned memory ==
x.is_pinned(): OK -> False
x.pin_memory(): RuntimeError: Cannot access accelerator device when none is available.
torch.empty(2, pin_memory=True): RuntimeError: pin_memory=True requires a CUDA or other accelerator backend; no pinned memory allocator is available on this system.
== allocator queries ==
memory_allocated(): OK -> 0
memory_reserved(): OK -> 0
memory_stats(): OK -> OrderedDict()
empty_cache(): OK -> None
memory_summary(): KeyError: 'allocated_bytes.all.current'
get_allocator_backend(): AttributeError: module 'torch._C' has no attribute '_cuda_getAllocatorBackend'
== OOM exception class ==
torch.cuda.OutOfMemoryError: <class 'torch.OutOfMemoryError'>
is torch.OutOfMemoryError: True
issubclass RuntimeError: True
```

读法比数字本身重要：

- `torch.device("cuda:0")` 能构造成功，只说明设备描述符解析不依赖运行时；`torch.ones(2, device="cuda")` 和 `x.to("cuda")` 才触达后端，抛 `AssertionError: Torch not compiled with CUDA enabled`。
- `torch.cuda.Stream()` 的报错来自 Python 层 `torch/cuda/streams.py` 里对 `torch.backends.cuda.is_built()` 的检查，所以是 `RuntimeError: torch.cuda.Stream requires CUDA support`。`Event()` 与 `CUDAGraph()` 则直接撞上无 CUDA 构建里的 dummy base class，报 `Tried to instantiate dummy base class Event` / `CUDAGraph`。同样是「没有 CUDA」，异常类型和消息不一致，代码里不要假设只有一种异常。
- `memory_allocated()`、`memory_reserved()`、`memory_stats()`、`empty_cache()` **静默返回零值**：`torch/cuda/memory.py` 里 `memory_allocated()` 的实现是 `memory_stats(device=device).get("allocated_bytes.all.current", 0)`，空字典自然取到默认值 0；`empty_cache()` 先看 `is_initialized()`，未初始化直接返回。只有 `memory_summary()` 因为直接索引该键而抛 `KeyError: 'allocated_bytes.all.current'`。
- `get_allocator_backend()` 在本构建上连 `_C._cuda_getAllocatorBackend` 符号都没有，抛 `AttributeError`。监控脚本应先判 `torch.cuda.is_available()` 与 `torch.backends.cuda.is_built()`，不要把 0 当健康信号。

## Streams 与 Events：依赖是显式契约

PyTorch 的 stream 语义直接映射 CUDA stream：

- 每个设备有一个默认 stream（默认 stream 的编号由 `torch.cuda.default_stream(device)` 查询），所有未显式指定 stream 的 kernel 都在当前 stream 上入队。
- **同一个 stream 内的操作按入队顺序执行**，不需要额外同步。
- **不同 stream 之间没有顺序保证**。如果 stream B 要读 stream A 刚刚产出的张量，必须让 B 等 A：`B.wait_stream(A)`，或者在 A 上记录 event、让 B `wait_event`。
- `with torch.cuda.stream(s)` 只改变当前线程/上下文的「当前 stream」，不会自动建立与其他 stream 的依赖。

`ml/pytorch/code/20_02_cuda_semantics_guided.py` 的 stream/event 演示如下（**guided**：本段未在本机实测，依据 2.16 官方 CUDA semantics note 与 `torch/cuda/streams.py` 中 `Stream`/`Event` 的 Python 封装；需在 CUDA 机器上运行）：

```python
# guided：需要在有 CUDA 的机器上运行；本机未实测
import torch


def demo_streams_and_event(device: torch.device) -> None:
    a = torch.randn(1024, 1024, device=device)
    side = torch.cuda.Stream(device=device)

    # 默认流生产 a，side stream 消费 a：先建立依赖，再告知 allocator 跨流使用。
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        b = a @ a
    torch.cuda.current_stream(device).wait_stream(side)
    a.record_stream(side)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    c = b @ b
    end.record()
    end.synchronize()
    elapsed_ms = start.elapsed_time(end)
    print(f"stream result shape={tuple(c.shape)} event_elapsed={elapsed_ms:.3f} ms")
```

这段代码包含三条容易漏掉的契约：

1. **`side.wait_stream(default)`**：在 side stream 入队之前，先让 side 等 default 把前面所有工作完成。如果没有这行，`a @ a` 可能在 `a` 还在被生成/拷贝时就读取它，结果是数据竞争（有时对、有时错）。
2. **`default.wait_stream(side)`**：如果后续 default 上的代码要消费 `b`，就需要反向等待。很多训练循环里后续操作会回到 default stream，因此这一步不能省。
3. **`a.record_stream(side)`**：`a` 在 default 上分配，却在 side 上被读取。allocator 需要在默认流之外记录这次跨流使用，否则 `a` 的 Python 引用释放后，分配的块可能被复用，而 side stream 上的 kernel 还可能没读完。官方文档把这条规则概括为：**在非默认 stream 上使用张量时，调用方负责 `record_stream`**；如果张量是在与当前 stream 相关的分配上下文中产生的，且生命周期被正确管理，则不需要，但跨 stream 消费场景要显式写出来。

把跨 stream 依赖写成表：

| 场景 | 需要做什么 | 漏掉的后果 |
|---|---|---|
| producer 与 consumer 在同一 stream | 无 | 同 stream 顺序由 CUDA 保证 |
| consumer 在另一 stream 读取 producer 的输出 | consumer 所在 stream `wait_stream`/`wait_event` | 读到未完成的数据，结果不稳定 |
| 张量在 stream A 分配、stream B 使用 | 在 B 使用前 `record_stream(B)`（或确保 B 同步后才释放引用） | allocator 提前复用显存，输出被覆盖 |
| 多个 stream 并发写同一张量 | 不要这样做；用独立输出再合并 | 竞争写，结果不可预测 |
| host 要读 GPU 结果 | `synchronize()` 或 `tensor.item()`/`.cpu()` 等（见下一节） | host 读到尚未写入的内存或计时失真 |

Event 是 stream 上的标记点，支持两种用途：

- **同步**：`event.record(stream)` 后，另一 stream 可以 `stream.wait_event(event)`，host 可以 `event.synchronize()`。这适合「等某个里程碑完成」而不阻塞整个设备。
- **计时**：创建 `torch.cuda.Event(enable_timing=True)`，在待测区间前后 `record()`，`synchronize()` 后调用 `elapsed_time()`。注意开启 `enable_timing` 的 event 才有 `elapsed_time`，普通 event 用来同步。

## 异步执行、隐式同步与 pinned memory

host 与 device 的异步关系决定了「隐式同步点」在哪里。`torch.cuda` 官方 note 列出的同步点包括：

- `torch.cuda.synchronize()` / `stream.synchronize()` / `event.synchronize()`：显式等待。
- `.item()`、`.cpu()`、`.to("cpu")`、`.numpy()`、`torch.Tensor.tolist()` 等把设备数据搬回 host 的操作：会等待相关 stream 上的写入完成；`.numpy()` 还要求张量在 CPU 上，GPU 张量要先 `.cpu()`。
- `print(tensor)` 在打印前也会把设备数值读回 host，因此常常隐式同步。
- `if tensor > 0:`、`while loss > ...` 这类依赖设备数值的 Python 分支同样需要读回标量。

在性能敏感的循环里，隐式同步会把 pipeline 打断。下面是一个示意片段（guided，非完整脚本）：

```python
# guided 示意片段：需要有 CUDA 的机器上运行；本机未实测
# 反例：每步都 .item() 读回 loss，host 被迫等 GPU 当前步骤排空
for step in range(num_steps):
    loss = compute_loss(model, batch)
    if step % 10 == 0:
        print(loss.item())  # 这里发生 host-device 同步
```

更好的做法是把需要记录的标量累积在设备端张量里，或减少读回频率，在日志间隔统一同步一次。具体取舍取决于训练循环结构，[Ch 17](./17-training-loop-engineering.md) 的循环工程会给出位置。

### host→device 拷贝与 pinned memory
`Tensor.to(device)` / `Tensor.cuda()` 默认是带同步语义的 host→device 拷贝；文档说明 `non_blocking=True` 时，如果源张量位于 **pinned（page-locked）内存**，拷贝可以与 host 计算重叠；如果源是 pageable 内存，驱动仍需先经内部 staging buffer，不能获得真正的重叠。反向 device→host 拷贝在 `non_blocking=True` 下会立即返回，但**读取 host 数据前必须显式同步**（`torch.cuda.synchronize()` 或等待 event）。

需要 pinned 内存时有两种常见入口：

```python
# guided：需要在有 CUDA 的机器上运行；本机未实测
import torch

host = torch.randn(1 << 20)
pinned = host.pin_memory()                 # 分配 page-locked host buffer 并拷贝
gpu = pinned.to("cuda", non_blocking=True) # pinned 源 + non_blocking 才可能重叠
torch.cuda.synchronize()                   # 在 host 使用 gpu 结果前完成同步
```

`torch.utils.data.DataLoader(pin_memory=True)` 会在取 batch 时把 CPU 张量放进 pinned 缓冲区，配合 `batch.to(device, non_blocking=True)` 使用；[Ch 15](./15-dataset-dataloader-and-pipeline.md) 已覆盖 DataLoader 侧。注意 `pin_memory` 是稀缺的锁页内存，分给大量 pinned 张量或很多 worker 会占用系统内存，不是越多越好。

本机实测（CPU-only）的 pinned 边界已经出现在 `20_01` 输出中：`torch.tensor([1.0, 2.0]).is_pinned()` 返回 `False`，`x.pin_memory()` 抛 `RuntimeError: Cannot access accelerator device when none is available.`，`torch.empty(2, pin_memory=True)` 抛 `RuntimeError: pin_memory=True requires a CUDA or other accelerator backend; no pinned memory allocator is available on this system.`。`is_pinned()` 不报错是因为 CPU 张量本来就不在 pinned 区域，返回 `False`；分配 pinned 内存才需要 accelerator 后端。

## CUDA caching allocator：allocated、reserved 与碎片

CUDA 的 `cudaMalloc`/`cudaFree` 是昂贵的设备级调用，PyTorch 用 **caching allocator** 把释放的显存块留在池中复用。`c10/cuda/CUDACachingAllocator.cpp` 顶部注释（v2.16.0）把策略写得很直接：

- 分配与 **stream** 关联；释放的块可以在同一 stream 上复用，但默认不能直接在其他 stream 上复用（跨 stream 需要 event/stream 语义支撑）。
- 分配请求先找最小的可容纳缓存块；块大于请求时可以切分；找不到可用块才 `cudaMalloc`。
- `cudaMalloc` 失败时会先释放足够大的未切分缓存块并重试，再失败就释放所有未切分缓存块重试。
- 大块（>1 MB）与小块分池管理；小块打包进 2 MB 缓冲区，大块用最小空闲块或新申请。
- 为避免碎片，1 MB 到 10 MB 的请求会申请并切一个 20 MB 块；达到 `max_split_size` 的大块不再切分。

这解释了三个容易混淆的指标：

| 指标 / API | 含义 | 何时会变化 |
|---|---|---|
| `memory_allocated()` / `max_memory_allocated()` | 当前/峰值**张量实际占用**的字节 | 张量创建/释放时 |
| `memory_reserved()` / `max_memory_reserved()` | 当前/峰值 allocator 向 CUDA 申请并持有的总字节（含空闲缓存块） | `cudaMalloc` 新段、`empty_cache()` 归还时 |
| `memory_stats()` | allocated/reserved/active/inactive_split、段与 OOM 计数等详细字典 | 随分配器事件更新 |
| `empty_cache()` | 把**未占用**的缓存块还给 CUDA | 分配器释放空闲段时；不会释放仍被张量持有的块 |

下面是 guided 的 allocator 观测示例（**本段未在本机实测**，依据 `torch/cuda/memory.py` 的 `memory_allocated`/`memory_reserved`/`empty_cache` 实现与官方 CUDA semantics note）：

```python
# guided：需要在有 CUDA 的机器上运行；本机未实测
import torch


def demo_allocator(device: torch.device) -> None:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    size_bytes = 64 * 1024 * 1024  # 64 MiB
    before_allocated = torch.cuda.memory_allocated(device)
    before_reserved = torch.cuda.memory_reserved(device)

    x = torch.empty(size_bytes // 4, dtype=torch.float32, device=device)
    print(
        "allocator live:",
        "allocated_delta_mib=", (torch.cuda.memory_allocated(device) - before_allocated) / 2**20,
        "reserved_mib=", torch.cuda.memory_reserved(device) / 2**20,
    )
    del x
    torch.cuda.synchronize()
    print(
        "after del: allocated_mib=", torch.cuda.memory_allocated(device) / 2**20,
        "reserved_mib=", torch.cuda.memory_reserved(device) / 2**20,
        "before_reserved_mib=", before_reserved / 2**20,
    )
    torch.cuda.empty_cache()
    print("after empty_cache: reserved_mib=", torch.cuda.memory_reserved(device) / 2**20)
```

按上述语义，`del x` 之后 `allocated` 会下降，但 `reserved` 可能保持不变（块回到缓存池）；调用 `empty_cache()` 后，未占用的缓存块才可能归还给 CUDA，`reserved` 才下降。官方文档也明确说明：`torch.cuda.empty_cache()` 不会增加 PyTorch 可用的 GPU 内存总量，它只释放未被引用的缓存内存，不能释放仍被张量使用的显存。

### 碎片、OOM 与 `PYTORCH_ALLOC_CONF`
OOM 有两类来源：一是**总量不足**（活跃张量 + 缓存已经接近设备内存），二是**碎片**（缓存池里总空闲够，但没有连续可用块，或者块被切得太碎）。PyTorch 2.16 的 allocator 配置由环境变量控制：

- **首选 `PYTORCH_ALLOC_CONF`**（官方文档口径）；`PYTORCH_CUDA_ALLOC_CONF` 是向后兼容别名。注意 2.16 的 `CUDACachingAllocator.cpp` 中 `parseEnvForBackend()` 选择后端时先读 `PYTORCH_CUDA_ALLOC_CONF`、再读 `PYTORCH_ALLOC_CONF`；两者同时设置时以你的环境实测/源码为准。格式是 `<option>:<value>,...`，必须在 CUDA 初始化前设置；运行期修改入口在 2.16 源码中已标记为内部/deprecated 接口，生产代码不应依赖。
- `backend`：默认 `native`（上面的缓存分配器）；可选 `cudaMallocAsync`（CUDA 原生异步分配器）。选择哪个取决于 CUDA 版本、工作负载和是否需要跨进程/显存池特性，不是「新的一定更快」。
- `max_split_size_mb`：限制大块切分。文档把它列为缓解碎片/减少 reserved 膨胀的旋钮之一，代价是可能更早 OOM 或需要更多段。
- `expandable_segments`：让分配器使用可扩展的虚拟地址段（文档标为实验性），目标是减少碎片；`CUDACachingAllocator.cpp` 中 `expandable_segments:True` 对应可扩展段路径。它带来额外限制（如跨进程共享 tensor 的问题），启用前要读对应版本文档。
- `garbage_collection_threshold`：当 reserved 超过阈值时触发回收空闲块（默认 1.0 表示不触发），适合长时间运行、显存紧张的服务。

排查 OOM 的顺序建议是：先看 `memory_allocated()` / `max_memory_allocated()` 判断活跃张量是否真的超了；再看 `memory_reserved()` 与 `memory_stats()` 判断是否缓存保留过多；最后才考虑配置项和 `empty_cache()`。可以捕获 `torch.cuda.OutOfMemoryError`（本机实测它就是 `torch.OutOfMemoryError`，是 `RuntimeError` 子类）并在必要时清理缓存重试，但不要用 `except RuntimeError` 把形状错误、设备错误一起吞掉。

与 [Ch 19](./19-cpu-performance-and-benchmarking.md) 的 CPU allocator 对比：

| 维度 | CPU 默认 allocator（Ch 19） | CUDA caching allocator（Ch 20） |
|---|---|---|
| 分配路径 | `posix_memalign` + `free` | 缓存块池 + 必要时 `cudaMalloc` |
| 释放后去向 | 立即归还系统 allocator | 留在池中等待同 stream 复用 |
| 观测 API | 无 PyTorch 级 allocated/reserved | `memory_allocated` / `memory_reserved` / `memory_stats` |
| 主要瓶颈 | 页错误、系统 malloc 与库开销 | `cudaMalloc`、碎片、OOM 回收 |
| 跨 stream 语义 | 无 | 块与 stream/event 绑定，`record_stream` 参与 |

## CUDA graphs：把 launch 序列录成可重放图

小模型或小 batch 的训练/推理里，GPU 时间有相当一部分花在 **kernel launch 开销**上：host 逐个把 kernel 入队，device 频繁切换。CUDA graph 的做法是把一段固定的 kernel 序列（含参数与依赖）捕获成一张图，之后用一个 `graph.replay()` 提交整张图，减少 host 侧的逐次 launch。

PyTorch 2.16 的入口是 `torch.cuda.CUDAGraph` 与上下文管理器 `torch.cuda.graph`。`torch/cuda/graphs.py` 中 `graph()` 的签名（2.16.0）为：

```text
# 摘自 torch/cuda/graphs.py（v2.16.0），伪代码签名，用于对照 API
# def graph(cuda_graph, pool=None, stream=None,
#           capture_error_mode="global", enable_annotations=False,
#           annotation_config=None, check_input_liveness=False) -> None
```

`CUDAGraph.__init__` 的签名是 `keep_graph=False, num_rng_states=8`。使用模式可以概括成四步：

1. **warmup**：在 side stream 上先跑几次完整前向/反向，触发库初始化、kernel 选择和缓存分配。
2. **准备静态 buffer**：graph 捕获的是固定地址的张量；模型输入、输出必须复用同一块显存。
3. **capture**：`with torch.cuda.graph(g): static_out = model(static_in)`。`torch.cuda.graph` 默认使用一个内部 side stream 并分配私有内存池，所以无需自己切 stream；不要只把捕获放在默认 stream 上，也不要在捕获期间做 CPU-GPU 同步。
4. **replay**：把新输入 `copy_()` 进静态输入 buffer，调用 `g.replay()`，然后从静态输出 buffer 读取结果。

`ml/pytorch/code/20_02_cuda_semantics_guided.py` 中的 graph 示例（**guided**：本段未在本机实测，依据官方 CUDA graphs note 与 `torch/cuda/graphs.py`；需在 CUDA 机器上运行）：

```python
# guided：需要在有 CUDA 的机器上运行；本机未实测
import torch
import torch.nn as nn


def demo_cuda_graph(device: torch.device) -> None:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 16),
    ).to(device).eval()
    static_x = torch.randn(32, 64, device=device)
    # 官方建议：先在 side stream 上 warmup，覆盖 allocator 与 kernel 初始化。
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = model(static_x)
    torch.cuda.current_stream(device).wait_stream(side)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = model(static_x)

    new_x = torch.randn_like(static_x)
    expected = model(new_x)
    static_x.copy_(new_x)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_y, expected)
    print("cuda graph replay ok, output_shape=", tuple(static_y.shape))
```

本机运行 `20_02_cuda_semantics_guided.py` 时，由于 `torch.cuda.is_available()` 为 `False`，脚本只走 guard 分支，真实输出是：

```text
CUDA 不可用：guided CUDA 演示分支跳过（本机未实测）。
```

CUDA graph 的限制来自捕获机制本身。官方 *CUDA Graphs* note 列出的主要约束：

| 约束 | 原因 | 规避方式 |
|---|---|---|
| 捕获期间不能有 CPU-GPU 同步（`.item()`、`.cpu()`、`.numpy()`、`print`） | 同步会打断捕获流，图无法表达 host 往返 | 把日志/判定移出捕获区间 |
| 形状必须固定 | 图里记录了每个 kernel 的 grid/参数地址 | 静态 shape；动态 shape 改用 eager 或 `torch.compile` 动态分支 |
| 一般不能有动态控制流（如 data-dependent `if`） | 图只记录捕获时实际走过的路径 | 用固定路径；`torch.cond` 是官方提到的例外 |
| 同一进程同一时间只能有一个捕获 | CUDA capture 的全局状态 | 串行捕获，先结束一个再开下一个 |
| 捕获区间内不要执行未被捕获的 CUDA 工作 | 会污染捕获流 | warmup/allocator 初始化都放在 capture 前 |
| replay 使用相同虚拟地址 | 图里引用的是指针 | 静态输入输出 buffer + `copy_()` 更新输入 |
| graph 使用私有内存池 | replay 时不走常规 allocator | replay 期间不要分配会改变地址的新张量；必要时用 `graph.pool()` 共享池 |

另一个常见问题是 RNG：`dropout` 等随机操作在 graph 中需要管理 RNG 状态（`CUDAGraph` 构造有 `num_rng_states` 参数），[Ch 18](./18-checkpointing-reproducibility-and-diagnostics.md) 的可复现性讨论同样适用于 graph 中的采样。

## 对比与取舍

| 机制 / 工具 | 解决什么 | 代价 / 适用边界 |
|---|---|---|
| 默认 stream + 隐式同步 | 写起来最省心，host 读回结果正确 | 容易在循环里打断 pipeline；异步重叠需要显式协议 |
| 多 stream + event | 让拷贝、计算、通信重叠 | 依赖、`record_stream`、调试复杂度上升；小任务可能得不偿失 |
| pinned memory + `non_blocking` | 提升 H2D/D2H 重叠 | 锁页内存稀缺；源不是 pinned 时没有收益 |
| caching allocator 默认配置 | 避免反复 `cudaMalloc` | `reserved` 可能长期高于 `allocated`；碎片需配置或拆分配 |
| `empty_cache()` | 把空闲缓存还给系统/其他进程 | 有调用开销；不解决活跃张量太多的问题 |
| CUDA graph | 降低小 kernel 的 launch 开销 | 静态 shape/地址、无同步与动态控制流；需要 warmup |
| `torch.compile` | 图优化 + kernel 融合（Ch 22） | 不是 CUDA graph 的替代品：Dynamo 关注 Python 捕获与后端优化 |

## 踩雷集锦

1. **错误直觉：`time.perf_counter()` 包住 GPU 计算就是 kernel 耗时。** 它测到的是 host 入队时间；大 kernel 的 device 执行时间可能远大于此。正确认识：先 warmup，再用 `torch.cuda.Event(enable_timing=True)` 记录 stream 内区间，或计时循环外同步；报告里写清同步协议。
2. **错误直觉：`memory_allocated()` 和 `memory_reserved()` 是一回事。** `allocated` 是张量实际占用，`reserved` 是 allocator 向 CUDA 持有的总量（含缓存）；`del x` 后前者降、后者可能不降。正确认识：判断泄漏看 `allocated`/`max_memory_allocated`，判断缓存/碎片看 `reserved`/`memory_stats`，`empty_cache()` 只归还空闲缓存。
3. **错误直觉：`.item()` 只是取值，没有副作用。** 它会等待产生该张量的 stream 完成并把数据搬回 host；循环里频繁 `.item()` 会让 GPU 流水线反复排空。正确认识：日志/断言集中同步，或用设备端累积再一次性读回。
4. **错误直觉：设了 `non_blocking=True` 就一定异步。** 源是 pageable 内存时，驱动需要先拷进内部 pinned staging buffer，重叠有限；device→host 的 `non_blocking` 拷贝返回后，host 读数据前仍需同步。正确认识：确认源是 `pin_memory()` 或 `DataLoader(pin_memory=True)`，并在消费前同步。
5. **错误直觉：张量 Python 引用释放了，显存就可以立刻复用。** 如果张量在另一个 stream 上还有未完成的 kernel 在读它，allocator 需要知道这次使用（`record_stream`）或需要显式同步，否则会出现结果被覆盖的间歇性错误。正确认识：跨 stream 使用时同时管理依赖（`wait_stream`/`wait_event`）与生命周期（`record_stream`）。
6. **错误直觉：CUDA graph 可以把任意训练循环录制下来。** 捕获期间不能有 `.item()`/`.cpu()` 之类的 host 同步，形状必须固定，动态控制流通常不行；输入还需要静态 buffer 并 `copy_()` 更新。正确认识：graph 适合固定 shape、固定路径的重复执行；动态形状用 eager 或编译器的动态分支，先读官方 CUDA Graphs note 的限制表。
7. **错误直觉：多 stream 并发总比单 stream 快。** 额外的 event/依赖、内存池与 launch 开销可能抵消收益；小张量在 stream 间切换的成本会超过并行收益。正确认识：先确认有可重叠的大块拷贝/计算/通信，再用 profiler 或 event 计时验证重叠是否真的发生。
8. **错误直觉：CPU-only wheel 下 `torch.cuda.memory_allocated() == 0` 说明显存没问题。** 本机它静默返回 0，`memory_stats()` 是空 `OrderedDict`，`memory_summary()` 甚至抛 `KeyError`。正确认识：先检查 `torch.cuda.is_available()` 和 `torch.backends.cuda.is_built()`，再解释指标。

## 进阶：再往深一层

`torch.cuda.memory_stats()` 返回的字典能区分更多维度：`allocated_bytes.*`（当前/峰值）、`reserved_bytes.*`（当前/峰值）、`active_bytes.*`、`inactive_split_bytes.*`、`num_alloc_retries`、`num_ooms` 等（键名随版本演进，以你所在环境的实际输出为准）。排查长期运行服务时，`num_ooms` 与 `num_alloc_retries` 上升说明 allocator 正在通过释放缓存块重试，问题可能不只是一次性峰值；`memory_snapshot()` 能导出每个缓存块的地址、大小、stream、allocated/free 状态，是分析碎片和跨流复用的工具。

`PYTORCH_ALLOC_CONF=backend:cudaMallocAsync` 可以切到 CUDA 原生异步分配器；它和默认 native allocator 的内存池、可观测 API（`memory_allocated` 等）和释放时机不同。做对比实验前先读 CUDA semantics note 的 *Memory management* 与 *Optimizing memory usage with `PYTORCH_ALLOC_CONF`* 小节，并固定 CUDA 版本。

`torch.profiler` 的 `ProfilerActivity.CUDA` 可以显示 kernel 与显存事件，但要注意 profiler 自己也会同步和引入开销；[Ch 29](./29-profiling-introspection-and-testing.md) 会系统讲 profiler。事件计时适合测「设备上的区间」，profiler 适合看「哪些 kernel/分配发生」，两者不能互相替代。`torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle())` 还可以让多个 graph 共享同一个私有内存池，减少独占池造成的显存占用；共享池时各 graph 的 replay 顺序与活跃图之间的内存复用关系需要自己保证，使用前对照 `torch/cuda/graphs.py` 注释与官方 note。

## 动手练习

1. 在本机运行 `20_01_cuda_capability_probes.py`，把输出里的接口按「AssertionError / RuntimeError / 静默零值 / 属性缺失」分成四类，并解释每一类来自构建层还是 Python 包装层。
2. 如果有一台 CUDA 机器：运行 `20_02_cuda_semantics_guided.py`，记录 `event_elapsed` 与 `memory_allocated`/`memory_reserved` 在创建、`del`、`empty_cache()` 三个时刻的变化。把 `del x` 后的 `reserved` 与 `before_reserved` 对比，说明为什么不一定回到初始值。
3. 在 guided 的 stream 示例里去掉 `side.wait_stream(...)`，改用 `torch.cuda.synchronize()` 包住生产与消费，比较两种写法的正确性与开销；再思考为什么 `record_stream` 不能由 `torch.cuda.synchronize()` 代替（提示：释放时机 vs 执行完成时机）。
4. 把 `demo_cuda_graph` 的静态输入改成每次新建 `x = torch.randn_like(static_x)` 并直接喂给 `model`（不在 graph 内），说明为什么 `replay` 仍然读到旧输入；再用 `static_x.copy_(new_x)` 修正并验证 `assert_close`。
5. 阅读 `CUDACachingAllocator.cpp` 顶部注释与 `parseEnvForBackend()`，列出默认 native allocator 的块切分策略，以及 `PYTORCH_ALLOC_CONF` 与 `PYTORCH_CUDA_ALLOC_CONF` 的优先级关系；解释为什么这些配置项要在 CUDA 初始化前设置。

## 本章重点整理

- CUDA 执行是异步的：host 返回只是入队，stream 内有序、stream 间无序；跨 stream 依赖需要 `wait_stream`/`wait_event`。
- 在非默认 stream 使用张量时，allocator 需要 `record_stream` 来避免提前复用；同步执行完成和释放安全是两件事。
- 隐式同步点包括 `.item()`、`.cpu()`、`.numpy()`、`print`、依赖设备值的 Python 分支；事件计时（`Event(enable_timing=True)`）测的是设备时间。
- pinned memory 是 `non_blocking` 能够真正重叠的前提；device→host 异步拷贝后，host 消费前必须同步。
- caching allocator 的 `allocated` 是活跃张量，`reserved` 是持有总量（含缓存）；`empty_cache()` 只归还空闲缓存，`memory_stats()` 给出更细的碎片与 OOM 统计。
- `PYTORCH_ALLOC_CONF`（`PYTORCH_CUDA_ALLOC_CONF` 为兼容别名）控制 backend、切分、expandable segments 与回收阈值，需在 CUDA 初始化前设置。
- CUDA graph 通过 warmup、静态输入输出、capture、replay 降低 launch 开销；捕获区间禁止同步与动态形状/控制流，同一进程一次只捕获一张图。
- 本机是 CPU-only wheel：`is_built() == False`、`is_available() == False`；Python 层的错误类型不统一，allocator 查询会静默返回零值，监控前先判断可用性。

## 自我检核

- [ ] 不看笔记，能画出单 stream 与跨 stream 两条时间线，并指出 `wait_stream` 和 `record_stream` 各自解决什么问题吗？
- [ ] 为什么 `time.perf_counter()` 测 `a @ b` 会低估，而 `torch.cuda.Event(enable_timing=True)` 不会？`event.synchronize()` 在计时里起什么作用？
- [ ] `memory_allocated()` 下降而 `memory_reserved()` 不降，说明什么？`empty_cache()` 之后两者分别会怎样？
- [ ] `non_blocking=True` 在什么条件下可能没有重叠效果？device→host 拷贝后的同步要求是什么？
- [ ] 列出 CUDA graph 捕获期间至少三条禁止事项，并解释它们各自的机制原因。
- [ ] 本机 `torch.cuda.memory_allocated()` 返回 0，你能说出它为什么不是「显存健康」的证据吗？

## 延伸阅读

- **[CUDA semantics — PyTorch 2.16 Notes](https://docs.pytorch.org/docs/2.16/notes/cuda.html)**
  - **读哪里**：先读 *Asynchronous execution*、*CUDA streams*、*Memory management*、*CUDA graphs*、*Use pinned memory buffers* 五节；本章几乎所有契约都出自这里。
  - **学什么 / 关联**：官方对 stream 依赖、`record_stream`、allocator 配置、pinned memory 与 graph 限制的原始表述，适合在写 CUDA 代码前逐条对照。
- **[`torch.cuda.memory` — PyTorch 2.16 文档](https://docs.pytorch.org/docs/2.16/cuda.html#memory-management)**
  - **读哪里**：`memory_allocated`、`memory_reserved`、`max_memory_allocated`、`memory_stats`、`empty_cache`、`memory_snapshot` 的函数说明。
  - **前置**：先读本章「CUDA caching allocator」一节，知道 allocated 与 reserved 的区别。
  - **学什么 / 关联**：每个查询 API 的精确定义、默认参数与版本注意事项；把本机实测的静默零值与文档契约对上。
- **[`torch.cuda.Stream`（2.16 文档）](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.Stream_class.html)**
  - **读哪里**：构造参数、`wait_stream`、`wait_event`、`record_event`、`synchronize` 与 `query` 的说明。
  - **学什么 / 关联**：stream 依赖 API 的完整列表，以及 `torch.cuda.stream` 上下文管理器的使用方式（`torch/cuda/streams.py` 是 Python 侧实现）。
- **[`torch.cuda.Event`（2.16 文档）](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.Event.html)**
  - **读哪里**：`enable_timing`、`record`、`synchronize`、`elapsed_time`、`wait`。
  - **学什么 / 关联**：如何正确做设备端事件计时与跨 stream 同步，替代 host 侧 `time.perf_counter()`。
- **[`torch.cuda.CUDAGraph` 与 `torch.cuda.graph`（2.16 文档）](https://docs.pytorch.org/docs/2.16/generated/torch.cuda.CUDAGraph.html)**
  - **读哪里**：构造参数、`capture_begin`/`capture_end`、`replay`、`reset`、`pool`，以及 `torch.cuda.graph` 上下文管理器的说明。
  - **学什么 / 关联**：graph 的完整生命周期与内存池管理，对应本章「CUDA graphs」一节的源码依据（`torch/cuda/graphs.py`）。
- **[Accelerating PyTorch with CUDA Graphs — PyTorch Blog](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)**
  - **读哪里**：动机（kernel launch 开销）、捕获/replay 示例与注意事项。
  - **学什么 / 关联**：把官方 note 的规则放回一个完整的性能案例；注意博客的 CUDA/PyTorch 版本较早，API 以 2.16 文档为准。
- **[`c10/cuda/CUDACachingAllocator.cpp` — PyTorch v2.16.0 源码](https://github.com/pytorch/pytorch/blob/v2.16.0/c10/cuda/CUDACachingAllocator.cpp)**
  - **读哪里**：文件顶部注释（分配策略、池与切分）、`parseEnvForBackend()`、`CUDAAllocatorConfig` 相关解析、expandable segments 的错误信息。
  - **前置**：读过本章「CUDA caching allocator」与 Ch 19 的 CPU allocator 对比。
  - **学什么 / 关联**：把 `memory_stats` 里的指标和 `PYTORCH_ALLOC_CONF` 配置项落回实现，理解碎片、切分与跨 stream 复用的约束。

CPU 侧的性能与内存模型已经建立，GPU 侧的异步、stream、allocator 与 graph 契约也清楚了。下一步回到数值本身：降低精度能带来什么收益、代价落在哪里，以及 autocast 与 GradScaler 如何在这套异步运行时上工作。

→ [Ch 21 混合精度与低精度数值](./21-mixed-precision-and-low-precision.md)
