# Ch 12 — 内存、分配器、设备与 stream

> **目标**：建立 PyTorch 内存系统的四层心智模型：`TensorImpl` 元数据、`StorageImpl` 存储、`DataPtr` 所有权与 `Allocator` 分配器；理解 `DeviceGuard`、stream/event、`record_stream`、pinned memory 与 CUDA 分配器的生命周期契约。
> **环境/基线**：源码树 `/data/pytorch`，`version.txt = 2.17.0a0`，HEAD `fd9446a5b80c`（2026-12-22）；运行环境 `.scratch/pytorch-env/bin/python`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`；`torch.cuda.is_available() == False`，`device_count == 0`。
> **CUDA 标记**：本机无 GPU。12.6 整节与本章其他 CUDA 行为结论均以 `guided` 标注；这些内容只给源码读法、命令与预期，不伪造运行输出。CPU 分配器、Storage、DeviceGuard 与 C++ 探针为实测。
> **前置**：Ch 07 的 `TensorImpl`/`StorageImpl`、Ch 11 的 Autograd 多 stream 背景；Ch 13 会继续用本章的 `record_stream` 与生命周期不变量定位内存相关 bug。

## 12.1 为什么维护者关心

内存问题在 PyTorch 中很少以“显存泄漏”四个字出现。更常见的是三类现象：

1. **生命周期错位**：Tensor 已经 `del`，但一个 view 或保存的 `SavedVariable` 仍持有 Storage；或者 `StorageImpl::release_resources()` 释放了数据指针，但 `nbytes` 仍被后续代码读取。
2. **跨 stream 提前复用**：CUDA 缓存分配器把 block 归还到池里，另一个 stream 立刻复用同一块地址，而前一个 stream 的 kernel 还没算完，表现为数值随机错误或偶发崩溃（`guided`）。
3. **设备上下文错位**：调用代码在 GPU 1 上构造 Tensor，却因为当前 device 仍是 GPU 0，走了错误的 allocator 或错误的 runtime API。`DeviceGuard` 与 `CUDAStreamGuard` 就是用来消灭这类隐式状态（`guided`）。

维护者修改内存路径时，review 的核心问题通常不是“能不能跑”，而是：**谁拥有这块内存、谁负责释放、跨线程/跨 stream 时谁保证顺序、失败时异常会不会穿过 `noexcept` 析构函数**。本章按这四条问题展开。

## 12.2 先建立直觉

把 Python Tensor 想成“一张描述卡 + 一块后备存储 + 一个带所有权语义的指针”：

```text
Python Tensor / C++ TensorImpl
  |  sizes, strides, storage_offset, dtype, requires_grad, grad_fn
  |
  +--> StorageImpl (唯一拥有 data_ptr_)
         |  nbytes, resizable, allocator_, version_counter_
         |
         +--> DataPtr (data + context + deleter + device)
                |
                +--> Allocator
                       |
                       +-- CPU: DefaultCPUAllocator -> alloc_cpu / free_cpu
                       +-- CUDA: CUDACachingAllocator -> segments / blocks / stream
```

几个直接推论：

- **view 共享 `StorageImpl`，不复制数据**；`TensorImpl` 只改变 `storage_offset`、sizes/strides。因此多个 Tensor 共享同一个版本计数器（version counter）和同一个 `DataPtr`。
- **clone 新建 `StorageImpl` 与 `DataPtr`**，所以不共享内存，也不共享 in-place 版本检查。
- **DataPtr 是唯一所有权**：`Allocator::allocate()` 返回它，`StorageImpl` 持有它；copy/move 语义与 deleter 决定析构时怎么归还。
- **设备和 stream 是两套独立状态**：当前 device 由 `DeviceGuard`/`set_device` 控制；当前 stream 是“某设备上的 thread-local 状态”，`CUDAStreamGuard` 会同时切换两者（`guided`）。

再画一条跨 stream 的时间线（`guided`）：

```text
stream A:  allocate block B  |  kernel_1(B)  |  free(B)  |
                                \                     \
stream C:                        kernel_2(B) ------------> time
                                   ^
                                   |
                         B 在 stream C 上被使用
                         free(B) 不能立刻把 B 放回池中；
                         record_stream(C) 或 event 必须等 C 完成
```

如果没有 `record_stream`/event，`free(B)` 会把 block 放回池里，stream A 后续的分配可能拿到同一地址，而 stream C 的 `kernel_2` 还在读写它。问题在 CPU 侧看起来完全正常，在 GPU 上却变成非确定性数值错误——这也是 Ch 13 会把“跨 stream 生命周期”归入内存/异步类 bug 的原因。

## 12.3 主线一：Allocator、DataPtr 与 CPU 分配器

`c10/core/Allocator.h:41-46` 定义了本章最核心的契约：`DataPtr` 是一个带 deleter 和 deleter context 的唯一指针，同时记录数据所在 device；空指针仍可携带非 CPU 的 device，以便零大小分配与普通分配走统一接口。`DataPtr` 类本身在 `:48`，构造函数在 `:58`，`clear()` 在 `:67`，`release_context()` 在 `:79`。

`Allocator` 接口在 `c10/core/Allocator.h:188`，关键成员：

| 成员 | 位置 | 契约 |
|---|---|---|
| `allocate(size_t n)` | `c10/core/Allocator.h:191` | 纯虚，返回 `DataPtr`；零字节也返回合法 DataPtr |
| `clone(data, n)` | `c10/core/Allocator.h:202` | 调用 `copy_data` 复制；要求输入来自同一 allocator |
| `raw_deleter()` | `c10/core/Allocator.h:212` | 返回 deleter 才表示 raw 接口可用；必须始终返回同一个函数 |
| `raw_allocate(n)` | `c10/core/Allocator.h:215` | 内部断言 `data == context`，因为 raw 接口只返回一个 `void*` |
| `raw_deallocate(ptr)` | `c10/core/Allocator.h:220` | 通过 `raw_deleter()` 释放 |
| `copy_data(dest, src, count)` | `c10/core/Allocator.h:235` | 纯虚；注释明确 CUDA 实现要在 current stream 上排队，包括 capture 期间（`guided`） |
| `allocation_stream_info(ptr)` | `c10/core/Allocator.h:240` | 可选返回分配来源 stream/capture；未知后端返回 `nullopt` |
| `SetAllocator` | `c10/core/Allocator.h:292-306` | allocator 指针必须静态生命周期；非线程安全；priority 只能升不能降 |

CPU 默认分配器 `DefaultCPUAllocator` 在 `c10/core/CPUAllocator.cpp:17`。它的 `allocate`（`:19-28`）调用 `c10::alloc_cpu`，失败时向 profiler 报告 OOM，成功时先 `profiledCPUMemoryReporter().New(data, nbytes)`，再返回 `{data, data, &ReportAndDelete, Device(CPU)}`。`ReportAndDelete`（`:31-37`）在释放时先 `Delete(ptr)` 再 `free_cpu(ptr)`；`raw_deleter()`（`:39-41`）返回同一个函数；`copy_data`（`:43-45`）走 `default_copy_data`。

移动端还有一个带 guard bytes 的 `DefaultMobileCPUAllocator`（`c10/core/CPUAllocator.cpp:74`）。它解决的是 QNNPACK/XNNPACK 为 SIMD 尾部有意越界访问的设计（`:53-69` 的长注释）：分配时多留前/后 guard，`DataPtr` 的 `data` 指向偏移后的位置，`context` 仍指向真实分配起点，因此 `raw_allocate` 的 `data == context` 断言不再成立，`raw_deleter` 虽然存在，但 `is_simple_data_ptr`（`:145-149`）会识别这种偏差。这个例子很好地说明了为什么“读 allocator 源码”比“假设指针就是 malloc 返回值”重要。

### 12.3.1 Python 侧 CPU 探针（实测）

```python
import torch

print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
x = torch.arange(6, dtype=torch.float32)
s = x.untyped_storage()
v = x[1:4]
print("x:", x.tolist(), "nbytes:", s.nbytes(), "resizable:", s.resizable())
print("view shares storage:", v.untyped_storage()._cdata == s._cdata,
      "offset:", v.storage_offset(), "view nbytes:", v.untyped_storage().nbytes())
c = x.clone()
print("clone shares storage:", c.untyped_storage()._cdata == s._cdata)

s2 = torch.empty(0, dtype=torch.float32).untyped_storage()
print("s2 before:", s2.nbytes(), "after resize_(16):", (s2.resize_(16), s2.nbytes())[1],
      "after resize_(4):", (s2.resize_(4), s2.nbytes())[1])

z = torch.empty(0, dtype=torch.float32)
print("zero-size:", z.untyped_storage().nbytes(), "data_ptr:", z.data_ptr())

try:
    torch.empty(4, pin_memory=True)
except Exception as e:
    print("pin error:", type(e).__name__, str(e).splitlines()[0])

try:
    torch.cuda.Stream()
except Exception as e:
    print("cuda stream error:", type(e).__name__, str(e).splitlines()[0])
```

```bash
.scratch/pytorch-env/bin/python /tmp/ch12_clean.py
```

```text
torch: 2.16.0+cpu cuda: False
x: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0] nbytes: 24 resizable: True
view shares storage: True offset: 1 view nbytes: 24
clone shares storage: False
s2 before: 0 after resize_(16): 16 after resize_(4): 4
zero-size: 0 data_ptr: 0
pin error: RuntimeError pin_memory=True requires a CUDA or other accelerator backend; no pinned memory allocator is available on this system.
cuda stream error: RuntimeError torch.cuda.Stream requires CUDA support
```

这里有几个需要准确解读的点：

- `x` 是 6 个 float32，所以 `storage.nbytes() == 24`；`view` 的 offset 是 1，但它的 `untyped_storage().nbytes()` 仍是 24，因为 view 共享整个 Storage，而不是切出一块新的 20 字节 Storage。
- `clone()` 得到不同的 Storage（`_cdata` 不同），所以 `clone shares storage: False`。
- `resize_` 改的是 `StorageImpl` 的 `nbytes`，从 0 到 16 到 4；这在 `c10/core/StorageImpl.h:141` 的 `set_nbytes` 与 `:151` 的 `SymInt` 重载中有对应实现。
- 零大小 Tensor 的 `data_ptr` 是 0，但 `DataPtr` 仍记录 CPU device（见 `c10/core/Allocator.h:45-46`）。
- `pin_memory=True` 在纯 CPU 环境报错，说明 pinned memory 不是“CPU 分配器的一个标志”，而是由 accelerator hook 提供的 host allocator（本节后面详述）。

## 12.4 Storage 生命周期、版本计数与 profiler（实测）

`c10/core/StorageImpl.h:45-61` 的注释把 Storage 的所有权不变量写得很清楚：Storage 应该唯一拥有 data pointer；两个非空 data pointer 当且仅当来自同一个 Storage 时才 alias；如果用 `at::from_blob` 创建不拥有内存的 Storage，所有权的假设会被打破，深拷贝、版本计数都可能失效。版本计数之所以放在 Storage 层，是因为共享同一块数据的多个 Tensor 必须看到同一个 in-place 变更计数。

`StorageImpl` 的关键路径：

- 构造函数 `:66-83` 接收 `DataPtr` 与 `resizable`，并断言 `resizable` 时必须有 allocator。
- 第二构造函数 `:85-97` 直接调用 `allocator->allocate(...)`，所以创建 Storage 时可能立刻发生真实分配。
- `reset()`（`:106-114`）与 `release_resources()`（`:118-124`）都会清空 `data_ptr_` 和 materializer，但**不会把 `nbytes` 清零**；`release_resources` 还会清掉 cow retired data。
- `nbytes()`（`:130-134`）读取 `size_bytes_`；`data_ptr()`（`:159-167`）可能触发 COW 检查或 materializer；`mutable_data_ptr()`（`:169-183`）可能抛错或触发 materialize。
- `allocator()`（`:246-252`）与 `set_allocator()`（`:258-260`）允许在特殊场景替换分配器；`device()`（`:262-264`）直接取 `data_ptr_.device()`。
- `UniqueStorageShareExternalPointer`（`:288-297`）把外部指针交给 Storage 后会把 `allocator_` 置空、`resizable_` 置 false，避免错误地归还外部内存。

运行生命周期与 profiler 探针：

```python
import gc, weakref, torch
from torch.profiler import profile, ProfilerActivity

base = torch.arange(8, dtype=torch.float32)
view = base[2:5]
print("base._base:", base._base, "view._base is base:", view._base is base)
print("same storage cdata:", base.untyped_storage()._cdata == view.untyped_storage()._cdata)
print("view version:", view._version, "base version:", base._version)
bw, vw = weakref.ref(base), weakref.ref(view)
del base
gc.collect()
print("after del base: base alive=", bw() is not None, "view alive=", vw() is not None)
print("view still reads:", view.tolist())
del view
gc.collect()
print("after del view: base alive=", bw() is not None, "view alive=", vw() is not None)

a = torch.arange(4, dtype=torch.float32)
b = a[1:3]
print("nbytes shared:", a.untyped_storage().nbytes(), b.untyped_storage().nbytes())
print("a storage_offset:", a.storage_offset(), "b storage_offset:", b.storage_offset())
b.add_(10)
print("after b.add_(10): a=", a.tolist(), "b=", b.tolist())
print("versions after b.add_: a=", a._version, "b=", b._version)

with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
    m = torch.empty(1_000_000, dtype=torch.float32)
    n = m + 1
    del m, n
    gc.collect()
for evt in prof.events():
    if getattr(evt, "cpu_memory_usage", 0):
        print("mem event:", evt.name, evt.cpu_memory_usage)
```

```bash
.scratch/pytorch-env/bin/python /tmp/ch12_storage_life.py 2>/dev/null
```

```text
base._base: None view._base is base: True
same storage cdata: True
view version: 0 base version: 0
after del base: base alive= True view alive= True
view still reads: [2.0, 3.0, 4.0]
after del view: base alive= False view alive= False
nbytes shared: 16 16
a storage_offset: 0 b storage_offset: 1
after b.add_(10): a= [0.0, 11.0, 12.0, 3.0] b= [11.0, 12.0]
versions after b.add_: a= 1 b= 1
mem event: aten::empty 4000000
mem event: [memory] 8
mem event: aten::add 4000000
mem event: aten::to 4
mem event: aten::_to_copy 4
mem event: aten::empty_strided 4
mem event: [memory] -8
mem event: [memory] -4000000
mem event: [memory] -4000000
```

解读这组输出：

- `del base` 之后 `base` 的 Python 对象仍活着，因为 `view._base` 持有引用；反过来只保留 `base` 时，view 不会让 base 的 Tensor 对象一直活着，但 Storage 由 base 持有。我们这次探针只验证了 `view -> base` 这一方向。
- `a` 与 `b` 共享 Storage，`b.add_(10)` 修改 `a` 能看到的位置，且两者的 `_version` 都从 0 变成 1；版本计数在 Storage 层，所以共享同一 Storage 的 Tensor 都受影响。
- profiler 里的大块 `4000000` 对应两个 1,000,000 个 float32 的 Tensor（`m` 与 `n`，各 4 MB）；`aten::empty` 分配 `m`，`aten::add` 分配 `n`，两次 `[memory] -4000000` 对应释放。小额的 `4`/`8` 来自运行时内部或类型转换，读内存 profiler 时要结合事件名，不能只看数字。

## 12.5 DeviceGuard 与 C++ 探针（实测）

`c10/core/DeviceGuard.h:23` 定义了 `DeviceGuard`：构造函数保存当前 device 并切到目标 device，析构函数恢复构造时的 device（`:11-22` 的注释）。它不可拷贝、不可移动（`:40-46`），因为它没有“未初始化”状态；如果确实可能不设置 guard，用 `OptionalDeviceGuard`（`:87` 起）或循环内复用 `reset_device`（`:93-100`）。`DeviceGuard` 的 `original_device()` 在 `:73`，`current_device()` 在 `:79`。

实现分三层：

```text
DeviceGuard
  -> InlineDeviceGuard<VirtualGuardImpl>
       -> VirtualGuardImpl
            -> DeviceGuardImplInterface（按 DeviceType 注册的虚接口）
                 -> NoOpDeviceGuardImpl<CPU/Meta> 或 CUDA/HIP/... 实现
```

图中的 CUDA/HIP 后端及其 guard 行为标为 `guided`；本机仅实测 CPU 的 no-op 实现。

- `c10/core/impl/InlineDeviceGuard.h:57` 的模板类在构造时调用 `exchangeDevice` 或读取当前 device（`:72-77`），析构时调用 `uncheckedSetDevice(original_device_)`（`:112-114`），所以析构路径不能抛异常。
- `c10/core/impl/DeviceGuardImplInterface.h:81` 定义接口，`exchangeDevice` 在 `:98`，`setDevice` 在 `:120`，`uncheckedSetDevice` 在 `:126`。
- CPU 与 Meta 使用 `NoOpDeviceGuardImpl`（`c10/core/impl/DeviceGuardImplInterface.h:342-355`），它们的 `exchangeDevice` 返回 `Device(D, -1)`，`setDevice` 是空操作。
- 实现通过 `C10_REGISTER_GUARD_IMPL` 宏注册（`:457-459`），`getDeviceGuardImpl` 查表（`:461-470`）。

下面用真实 C++ 程序直接调用 `GetCPUAllocator`、`DataPtr`、`DeviceGuard` 与 `StorageImpl`：

```cpp
#include <c10/core/Allocator.h>
#include <c10/core/CPUAllocator.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/StorageImpl.h>
#include <c10/util/intrusive_ptr.h>
#include <iostream>

int main() {
  auto* allocator = c10::GetCPUAllocator();
  auto data_ptr = allocator->allocate(24);
  std::cout << "allocator: " << (allocator ? "non-null" : "null") << "\n";
  std::cout << "data_ptr.get!=ctx: " << (data_ptr.get() != data_ptr.get_context()) << "\n";
  std::cout << "data_ptr.device: " << data_ptr.device() << "\n";
  std::cout << "raw_deleter: " << (allocator->raw_deleter() != nullptr) << "\n";

  c10::DeviceGuard guard{c10::Device(c10::DeviceType::CPU)};
  std::cout << "guard.original: " << guard.original_device()
            << " guard.current: " << guard.current_device() << "\n";

  auto storage = c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(),
      c10::SymInt(24),
      allocator,
      /*resizable=*/true);
  std::cout << "storage.nbytes: " << storage->nbytes()
            << " resizable: " << storage->resizable()
            << " data_nonnull: " << (storage->data() != nullptr) << "\n";
  storage->release_resources();
  std::cout << "after release: data_null: " << (storage->data() == nullptr)
            << " nbytes: " << storage->nbytes() << "\n";
  return 0;
}
```

```bash
PY_ROOT=/data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch
g++ -std=c++20 -O0 -I"$PY_ROOT/include" /tmp/ch12_cpp_probe.cpp \
  -L"$PY_ROOT/lib" -ltorch_cpu -lc10 -Wl,-rpath,"$PY_ROOT/lib" -o /tmp/ch12_cpp_probe
/tmp/ch12_cpp_probe
```

```text
allocator: non-null
data_ptr.get!=ctx: 0
data_ptr.device: cpu
raw_deleter: 1
guard.original: cpu guard.current: cpu
storage.nbytes: 24 resizable: 1 data_nonnull: 1
after release: data_null: 1 nbytes: 24
```

输出验证了三件事：CPU allocator 的 `raw_deleter` 可用，且 `data == context`；`DeviceGuard` 在 CPU 上通过 no-op 实现工作；`StorageImpl::release_resources()` 清空 `data_ptr_`，但 `nbytes` 仍保留 24。最后一点不是 bug，而是 API 区分“释放后备内存”与“重置元数据”的结果；如果调用方在 `release_resources()` 之后仍用 `nbytes()` 做分配或拷贝决策，就可能越界。

一个真实构建坑：如果只链接 `-lc10` 而不链接 `-ltorch_cpu`，程序会在 `DeviceGuard` 构造处抛出 `PyTorch is not linked with support for cpu devices`（对应源码 `c10/core/impl/DeviceGuardImplInterface.h:474` 的 `TORCH_CHECK`）。原因是 CPU 的 guard 实现由 `torch_cpu` 注册，`libc10` 自己只有注册表与通用接口。看到这个错误时，应检查链接库与初始化顺序，而不是怀疑 `DeviceGuard` 代码写错。

## 12.6 CUDA 分配器、stream、event 与 record_stream（guided）

> **guided**：以下内容基于 `/data/pytorch` 源码阅读与 PyTorch CUDA 契约，本机没有 GPU，未执行 CUDA 探针。文中的命令与预期行为需要在有 CUDA 的环境重新验证。

### 12.6.1 CUDA 分配器接口与 block 归属

`c10/cuda/CUDACachingAllocator.h:187` 的 `CUDAAllocator` 继承 `DeviceAllocator`，接口包含 `raw_alloc` / `raw_alloc_with_stream` / `raw_delete`（`:189-191`）、`init` / `getMemoryFraction` / `setMemoryFraction`（`:192-194`）、`recordStream(const DataPtr&, CUDAStream)`（`:202`），以及 `beginAllocateToPool` / `endAllocateToPool` / `markCaptureBegin` / `markCaptureEnd` / `isCaptureContext`（`:210-245`）。它还把通用 `c10::Stream` 适配到 CUDA stream（`:203-206`），并在 `:523-525` 提供内联的 `recordStream` 转发。

原生实现 `DeviceCachingAllocator` 在 `c10/cuda/CUDACachingAllocator.cpp`。开头注释（`:113-142`）说明了核心规则：

- allocation 与 stream 关联；释放后的 block 只在**同一个 stream** 上复用，不能直接给其他 stream。
- 分配器优先找最小的可用缓存 block；大/小请求分池；`cudaMalloc` 失败时尝试释放未切分的缓存 block。
- 跨 stream 使用时，程序员必须插入同步；`recordStream()` 的作用就是保证 block 在每个记录 stream 完成工作前不被复用。

源码路径：

- `DeviceCachingAllocator::recordStream`（`:2891-2909`）忽略“使用 stream 等于分配 stream”的情况（`:2893-2896`），也忽略同一 capture reuse domain 内的使用（`:2898-2903`）；其余情况把 stream 插入 `block->stream_uses`（`:2905`），capture 期间还记录 `block_to_cudagraph_stream_uses`（`:2906-2908`）。
- 释放路径调用 `insert_events(block)`（`:5168-5185`），为 `stream_uses` 里的每个 stream 创建并记录一个 `cudaEvent`，同时递增 `block->event_count`。
- `process_events`（`:5206-5247`）轮询这些 event；未就绪的留在队列里，完成的递减 `event_count`，归零时调用 `free_block`（`:5234-5237`）。因此 `FREE_REQUESTED` 与真正可复用之间有一个 event 延迟。
- 顶层 `recordStream(const DataPtr&, CUDAStream)`（`:5734-5753`）先跳过空指针（零大小 Tensor）和外来 deleter（跨进程共享等，`:5736-5747`），再通过 `get_allocated_block` 找到 block 并转发（`:5749-5752`）。

CUDA Graph capture 有额外不变量：`c10/cuda/CUDACachingAllocator.cpp:145-175` 的注释说明，capture 会把地址固化进 graph，因此 capture 期间的分配走 graph-private pool，直到 graph 销毁才 `cudaFree`，以保证 replay 时地址稳定。`CUDAAllocator::beginAllocateToPool` 与 `markCaptureBegin/markCaptureEnd` 的区别也在 `c10/cuda/CUDACachingAllocator.h:210-245` 的注释里：前者只把分配路由到私有 pool，不要求真的在 capture 中；后者告诉分配器 capture 已开始/结束。

### 12.6.2 Stream 池、当前 stream 与 StreamGuard

`c10/cuda/CUDAStream.h:8-42` 的 “Stream pool note” 是读 CUDA stream 代码的入口：

- 每个 device 有一个 default stream，以及最多 4 个 priority pool。
- 每个 priority pool 含 32 个 stream，按 round-robin 返回；第 1 次与第 33 次请求同一个 pool 会拿到同一个 stream，因此这两个任务不能在该 stream 上并发。
- “当前 stream”是线程局部（thread-local）的；stream pool 是全局的。stream 本身线程安全，多个线程可向同一 stream 入队。

`CUDAStream` 在 `c10/cuda/CUDAStream.h:52`，可从 `c10::Stream` 构造并检查设备类型（`:56-60`），可隐式转 `cudaStream_t`（`:76`），有 `device()`（`:98`）、`synchronize()`（`:109`）、`is_capturing()`（`:111`）与 `priority()`（`:121`）。获取默认/当前 stream 的入口在 `:224` 与 `:233`。

特别记住 `setCurrentCUDAStream`（`:235-245`）的警告：它只修改“传入 stream 所属 device”的当前 stream，**不切换当前 device**；如果希望同时切换 device 与 stream，应使用 `CUDAStreamGuard`。`CUDAStreamGuard` 在 `c10/cuda/CUDAGuard.h:144`，构造时切到 stream 所属 device 并设置该 device 的当前 stream（`:148-151`），还提供 `reset_stream`（`:175`）以及 `original_stream`/`current_stream`（`:181-189`）。注意 `reset_stream` 的警告（`:172-174`）：它不保留其他 device 上之前设置的 stream，多 device 场景需要 `CUDAMultiStreamGuard`。

### 12.6.3 Event 的懒创建与 block/wait 语义

`c10/core/Event.h:44` 的设备无关 `Event` 是 `DeviceGuardImplInterface` 的另一层封装。`record()` 在 `:100`，`recordOnce()` 在 `:90`，`block()` 在 `:112`，`query()` 在 `:122`。具体语义在 `c10/core/impl/InlineEvent.h:10-24` 的 “Note [Event Semantics]”：

- `event_` 在首次 `record()`、从 IPC handle 重建、或导出 IPC handle 时懒初始化；`block()`/`query()` 必须检查 `event_ != nullptr`，而不是只看 `was_marked_for_recording_`。
- `record()` 检查 stream 的 device type 与 event 一致（`:87-99`），然后记录设备索引。
- `block()` 在 event 尚未创建时直接返回（`:101-115`）；`query()` 在未创建时返回 true（`:117-122`）。

CUDA 专用 `CUDAEvent`（`c10/cuda/CUDAEvent.h:33`）在第一次 `record` 时才创建（`:23-31` 注释）；它从第一个 record 的 stream 决定 device，后续 record 的 stream 必须匹配（`:129-140`）。析构时会在创建它的 device 上销毁（`:47-58`），避免在错误 device 上建立 CUDA context。它只能 move 不能 copy（`:61-72`）。`recordOnce`（`:124-127`）只在未记录过时记录一次。跨 stream 同步的正确用法是：在生成 stream 上 `event.record(producer_stream)`，在消费 stream 上 `event.block(consumer_stream)`。

### 12.6.4 Autograd 的 stream 同步契约与 record_stream

Autograd 引擎处理的是“梯度张量从 producer 节点流向 consumer 节点”。`torch/csrc/autograd/input_buffer.cpp:294-315` 写明了多 device 的 stream 同步契约：

1. 消费梯度的节点在执行前，应在自己的 canonical stream 上等待；
2. 生产梯度的节点，应保证梯度在其 canonical stream 上就绪。

`record_stream_any_impl`（`torch/csrc/autograd/input_buffer.cpp:70-116`）负责按 Tensor 布局找到正确的 `DataPtr` 并通知 allocator：普通 strided Tensor 用 `var.storage().data_ptr()`（`:109-110`），batched Tensor 用其底层 value（`:79-85`），sparse CSR 需要分别记录 values/compressed_indices/plain_indices（`:88-99`），sparse COO 记录 values/indices（`:102-107`）。如果 stream 的 device index 与张量不一致，直接返回（`:73-75`）。

真正的 producer-consumer 同步在 `InputBuffer::add` 一带（`torch/csrc/autograd/input_buffer.cpp:464-498` 第一个 producer，`:500-525` 第 N 个 producer）：

- 第一个 producer：根据 consumer stream、producer stream、accumulation stream 是否一致决定是否 `record_stream_any_impl`（`:468-484`）；如果不一致，创建 `c10::Event` 在 producer stream 记录，供后续等待（`:490-498`）。
- 第 N 个 producer：如果 accumulation stream 不同，在 producer stream 记录 event 并让 accumulation stream wait，同时 `record_stream_any_impl`（`:506-511`）；若 accumulation stream 与 ready stream 不同，等待旧 event 并再次 record（`:512-517`）；随后在 `OptionalStreamGuard` 下做 accumulate（`:519-520`），最后为 consumer stream 记录新 event（`:522-527`）。

Python 层的 `Tensor.record_stream(stream)` 最终走到 `aten/src/ATen/native/cuda/RecordStream.cu:12-15`：把 `c10::Stream` 拆成 `StreamData3`，再调用 `CUDACachingAllocator::recordStream(self.storage().data_ptr(), CUDAStream)`。因此：

- `record_stream` 只对 CUDA 且由本地 caching allocator 分配的 Storage 有效；
- 空 Storage、外来 deleter 会被安全跳过（`c10/cuda/CUDACachingAllocator.cpp:5734-5747`）；
- 它延长的是 block 的可复用时间，不是“阻止 Python 对象析构”；Python Tensor 仍会析构，只是底层 block 在 event 完成前不会回到池里。

### 12.6.5 Pinned memory（页锁定主机内存）

`aten/src/ATen/native/Memory.cpp:28` 的 `is_pinned` 只对 CPU Tensor 继续检查（`:36-41`），并通过 `at::globalContext().isPinnedPtr(...)` 询问设备无关的 accelerator hooks。`pin_memory`（`:44-56`）如果已经 pinned 就返回自身，否则调用 `_pin_memory`（`:58-73`）：它要求 CPU Tensor，取得 pinned memory allocator，创建一个 `resizable=false` 的 Storage（`:64-69`），再用 `set_` 建立 CPU Tensor 并 `copy_` 原数据（`:70-72`）。

CUDA 的 pinned allocator 来自 `aten/src/ATen/cuda/PinnedMemoryAllocator.h:7-8` 的 `at::getHostAllocator(at::kCUDA)`。`aten/src/ATen/cuda/CachingHostAllocator.cpp` 实现了 host 侧的缓存分配：

- `CUDACachingHostAllocatorImpl::allocate_host_memory`（`:41-50`）优先从 reserve segment 切块，失败再走慢路径。
- 慢路径（`:125-172`）先尝试找到已有 primary context 并切 device（`:137-143`），再根据 `pinned_use_cuda_host_register` 选择 `cudaHostRegister` 或 `cudaHostAlloc`（`:146-159`）；capture 期间会临时用 relaxed capture mode（`:151-158`）。
- `free`（`:19-36`）捕获 `CachingHostAllocatorImpl::free` 的异常；当 `pinned_free_catch_all` 开启时抑制异常并记 gauge，避免异常穿过 `StorageImpl` 的 `noexcept` 析构导致 `std::terminate`。
- `record_stream`（`:238-244`）为记录 stream 创建并记录 event；`query_event`（`:246-255`）在 capture 期间使用 relaxed mode 查询。
- `free_block`（`:174-188`）对 reserve segment 的块不真正释放；普通块才走 slowpath 归还。

纯 CPU 环境的真实报错（见 12.3 探针）说明：没有 accelerator 时，`globalContext().getPinnedMemoryAllocator()` 找不到 host allocator，于是给出 `pin_memory=True requires a CUDA or other accelerator backend`。写跨后端测试时，这个分支要按 accelerator 可用性跳过，而不是假设 `pin_memory=True` 在 CPU-only 环境也成功。

## 12.7 可跑实验汇总

CPU 侧有三条已经在本机跑通的命令：

```bash
.scratch/pytorch-env/bin/python /tmp/ch12_clean.py
.scratch/pytorch-env/bin/python /tmp/ch12_storage_life.py 2>/dev/null
PY_ROOT=/data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch
g++ -std=c++20 -O0 -I"$PY_ROOT/include" /tmp/ch12_cpp_probe.cpp \
  -L"$PY_ROOT/lib" -ltorch_cpu -lc10 -Wl,-rpath,"$PY_ROOT/lib" -o /tmp/ch12_cpp_probe
/tmp/ch12_cpp_probe
```

它们分别验证：Python 侧 Storage 共享/克隆/resize/零大小与 accelerator 缺失错误；view 生命周期/版本计数/profiler 内存事件；C++ 侧 `Allocator::allocate`、`DataPtr`、`DeviceGuard` 与 `StorageImpl::release_resources`。

CUDA 侧（`guided`）建议在 GPU 机器上做一个最小生命周期探针，观察 memory snapshot 中的 `record_stream` 延迟：

```python
# guided：需要 CUDA，本机未执行
import torch
s = torch.cuda.Stream()
t = torch.cuda.Stream()
with torch.cuda.stream(s):
    x = torch.randn(1024, device="cuda")
with torch.cuda.stream(t):
    y = x * 2
    x.record_stream(t)   # t 仍在用 x 的 Storage
del x
torch.cuda.synchronize()
print(y.sum())
```

读法是：在 `x.record_stream(t)` 之后删除 Python 引用，`x` 的 block 不会立刻回到池里；在 `torch.cuda.synchronize()` 之后，`t` 上的 event 完成，分配器才可能把 block 标成可复用。如果去掉 `x.record_stream(t)`，同一段代码可能“有时正确、有时错误”，这取决于 allocator 是否及时复用该 block。不要把这段当作稳定复现；要稳定暴露问题，需要在 `t` 上安排足够长的 kernel，并在 `s` 上立刻分配同尺寸张量。

## 12.8 Review / 贡献视角

**改动该放哪一层？** 如果问题是“分配器返回的指针所有权不对”，改 `Allocator`/`DataPtr` 或具体 allocator；如果是“Storage resize 后元数据/版本检查不对”，改 `StorageImpl` 或调用方；如果是“view 让基类 Tensor 生命周期意外延长/缩短”，先看 `TensorImpl` 的 `_base` 与 Python 绑定，不要动 allocator；如果是“CUDA 上跨 stream 提前复用”，看 `record_stream` 路径与 `InputBuffer` 的 stream 契约（`guided`）；如果是“当前设备被意外改变”，看 `DeviceGuard` 的使用位置与 `DeviceGuardImplInterface` 的实现。

**reviewer 会问什么？**

1. `DataPtr` 的 `data`、`context`、`deleter` 是否仍然匹配？`raw_allocate` 要求 `data == context`，移动端 guard bytes 会打破这个假设（`c10/core/CPUAllocator.cpp:102-149`）。
2. 新 allocator 的 `raw_deleter()` 是否始终返回同一个函数？`SetAllocator` 是否只允许更高 priority（`c10/core/Allocator.h:292-306`）？
3. 失败路径会不会在析构函数或 `noexcept` 路径抛异常？参考 pinned allocator 的 `free` 异常抑制（`aten/src/ATen/cuda/CachingHostAllocator.cpp:19-36`，`guided`）。
4. 是否考虑了零大小分配、空 `DataPtr`、外来 deleter、跨进程共享 Tensor？`recordStream` 顶层就在处理这些边界（`c10/cuda/CUDACachingAllocator.cpp:5734-5747`，`guided`）。
5. 是否考虑了 CUDA Graph capture？capture 期间分配必须走 private pool，地址必须在 replay 时稳定（`c10/cuda/CUDACachingAllocator.cpp:145-175`，`guided`）。
6. 测试是否同时覆盖 CPU（无 GPU 也能跑）与 CUDA（device-guarded，`guided`）？CUDA 测试是否用 `@skipIfNoCuda` 或设备类型测试框架，避免 CI 在 CPU-only 上失败？
7. 错误消息是否能指出“哪个 Tensor、哪个 stream、哪个版本”？例如版本计数错误在 `torch/csrc/autograd/saved_variable.cpp:163-196`，测试应匹配关键信息而不是整段文本。

**真实 commit 的读法。** 提交 `310bd664b2d`（PR #206541，`[CUDA] resize_ of a 0-sized tensor uses the current allocator`）只改 `aten/src/ATen/native/cuda/Resize.cpp` 21 行（`guided`，本机未运行 CUDA 测试）。当前源码 `aten/src/ATen/native/cuda/Resize.cpp:18-33` 的 `current_cuda_allocator_for` 说明：空 Storage 如果 allocator 已不是当前 allocator（例如 capture router 替换过），resize 时应改用当前 allocator；已经有数据的 Storage 保留原 allocator。`aten/src/ATen/native/cuda/Resize.cpp:49-52` 在非零大小路径调用它。这个案例说明内存 PR 往往不是改 allocator 本体，而是修“调用点对 allocator 归属的假设”。

## 12.9 踩雷集锦

1. **错误直觉：view 会复制一份数据。**
   正确认识：view 共享 `StorageImpl`，只改变 `TensorImpl` 的 offset/sizes/strides；因此修改 view 会影响 base，版本计数也是共享的。只有 `clone`、`contiguous` 等在必要时才新建 Storage。

2. **错误直觉：`StorageImpl::release_resources()` 会把 `nbytes` 清零。**
   正确认识：它只清 `data_ptr_`、materializer 和 cow retired data（`c10/core/StorageImpl.h:118-124`）；我们实测 `release_resources` 后 `data_null: 1`、`nbytes: 24`。需要同时重置大小应调用 `reset()` 或显式 `set_nbytes(0)`。

3. **错误直觉：`setCurrentCUDAStream(stream)` 会同时切换 device。**
   正确认识：它只改 stream 所属 device 的当前 stream，不改变当前 device（`c10/cuda/CUDAStream.h:235-245`）；用 `CUDAStreamGuard` 同时切换并恢复二者（`c10/cuda/CUDAGuard.h:144-151`，`guided`）。

4. **错误直觉：allocator 只会在同 stream 复用，跨 stream 用一下没关系。**
   正确认识：block 只保证在分配 stream 上安全复用；跨 stream 使用必须 `record_stream` 或 event 同步，否则可能提前复用（`c10/cuda/CUDACachingAllocator.cpp:113-142` 与 `:2891-2909`，`guided`）。

5. **错误直觉：pinned memory 是 CUDA 分配器分配的设备内存。**
   正确认识：pinned memory 是主机内存，由 host allocator 通过 `cudaHostAlloc`/`cudaHostRegister` 页锁定（`aten/src/ATen/cuda/CachingHostAllocator.cpp:125-159`）；`is_pinned` 只对 CPU Tensor 有意义（`aten/src/ATen/native/Memory.cpp:36-41`，`guided`）。

6. **错误直觉：`record_stream` 会让 Tensor 对象一直活着。**
   正确认识：它只把 stream 依赖登记到 allocator，延长 block 的可复用时间；Python Tensor 仍可析构，底层 block 在 event 完成前不会回到池里（`c10/cuda/CUDACachingAllocator.cpp:5168-5185` 与 `:5206-5247`，`guided`）。

7. **错误直觉：C++ 程序只链接 `libc10` 就能使用 CPU `DeviceGuard`。**
   正确认识：CPU guard 实现由 `torch_cpu` 注册；只链接 `-lc10` 会抛 `PyTorch is not linked with support for cpu devices`。本机实测中链接 `-ltorch_cpu -lc10` 才通过。

## 12.10 进阶层

**1. 分配器的 trace 与“延迟释放”（`guided`）。** `c10/core/CachingDeviceAllocator.h:140-157` 的 `TraceEntry::Action` 包含 `FREE_REQUESTED` 与 `FREE_COMPLETED`，注释明确后者可能因 `record_stream` 延迟。`DeviceAllocator::recordStream` 的接口注释在 `:265-268`：把 allocation 与 stream 关联，阻止在所有记录 stream 完成前复用。读 memory snapshot 时，`FREE_COMPLETED` 晚于 `FREE_REQUESTED` 往往是正常现象，不是泄漏。

**2. 可插拔分配器与异步拷贝（`guided`）。** `Allocator::copy_data` 注释（`c10/core/Allocator.h:226-235`，CUDA 行为为 `guided`）说明 CUDA 实现会把拷贝排到 current stream，包括 capture 期间；`allocation_stream_info`（`:240-243`）让调用方知道分配来源的 stream/capture，以便安全延迟拷贝。改 `copy_data` 或 `clone` 时，要同时检查同步语义与 capture 语义，不能只按 `memcpy` 理解。

**3. CUDA Graph 与私有池（`guided`）。** `c10/cuda/CUDACachingAllocator.cpp:145-175` 解释了为什么 graph capture 的分配必须留在 graph-private pool 直到 graph 销毁；`c10/cuda/CUDACachingAllocator.h:210-245` 区分“路由到私有 pool”和“真实 capture 开始/结束”。这一层的 bug 往往表现为 replay 后数据被覆盖或地址冲突，复现时应保留 graph 的创建、replay 与销毁顺序。

**4. 真实 PR #206541 的启示。** 只改 `Resize.cpp` 的 21 行（`aten/src/ATen/native/cuda/Resize.cpp:18-33`、`:49-52`），却解决了 FSDP2 每次从 0 resize 参数时跟随当前 allocator 的问题（PR 描述，`guided`）。维护者读内存 bug 时，应先问“调用点认为 Storage 属于哪个 allocator/stream/device”，再决定是否改 allocator 本体。

## 动手练习

1. 用 `weakref` 验证 `base` 与 `view` 的双向生命周期：先删 view 再删 base，与先删 base 再删 view 分别观察对象何时被回收，并解释 `_base` 引用链。
2. 写一个 C++ 程序调用 `DefaultCPUAllocator` 的 `clone`/`copy_data`，验证复制后的 `DataPtr` 独立释放；再故意用 `raw_allocate` 分配，确认 `data == context`。
3. 在 Python 中构造共享 Storage 的两个 Tensor，分别做 `detach()`、`view()`、`clone()`，记录 `_version` 变化，并与 `c10/core/StorageImpl.h:45-61` 的不变量对照。
4. （`guided`）在 CUDA 机器上记录一次 `record_stream` 前后的 memory snapshot，找到 `FREE_REQUESTED` 与 `FREE_COMPLETED` 的时间差。
5. （`guided`）阅读 `aten/src/ATen/native/cuda/Resize.cpp:18-33`，写出一个“空 Storage 的 allocator 被替换后 resize”的最小单测思路，说明为何 `current_cuda_allocator_for` 只对空 Storage 生效。

## 本章重点整理

- Tensor 的元数据在 `TensorImpl`，后备内存与版本计数在 `StorageImpl`，所有权与 deleter 在 `DataPtr`，实际分配在 `Allocator`。
- `Allocator` 的 `raw_allocate` 要求 `data == context`；移动端 guard bytes 与外部指针会打破这个简化假设，需要 `is_simple_data_ptr` 与 `raw_deleter` 契约。
- `DefaultCPUAllocator` 把分配/释放报告给 profiler，是 CPU memory profiler 事件的来源。
- `StorageImpl::release_resources()` 清空数据指针但不重置 `nbytes`；`resize_` 修改 `nbytes`；view 共享 Storage 与版本计数。
- `DeviceGuard` 是 RAII：构造交换 device，析构用 `uncheckedSetDevice` 恢复；CPU/Meta 走 no-op 实现，CUDA 走注册的 guard impl（`guided`）。
- CUDA 分配器的 block 与 stream 绑定；跨 stream 复用必须用 `record_stream`/event；autograd 通过 `InputBuffer` 的 producer-consumer 同步契约接入这套机制（`guided`）。
- Pinned memory 是 host allocator 提供的页锁定主机内存；CUDA Graph capture 使用私有 pool 保证 replay 地址稳定（`guided`）。

## 自我检核

- [ ] 能说明 `DataPtr` 的四个组成，以及空 `DataPtr` 为什么仍要保存 device。
- [ ] 能解释 `raw_allocate` 的 `data == context` 断言和移动端 guard bytes 的关系。
- [ ] 能说出 `StorageImpl::release_resources()` 与 `reset()` 的差异，并用探针验证。
- [ ] 能画出 `DeviceGuard -> InlineDeviceGuard -> VirtualGuardImpl -> DeviceGuardImplInterface` 的调用链。
- [ ] 能解释 `CUDAStreamGuard` 与 `setCurrentCUDAStream` 的行为差异。
- [ ] 能说明 `record_stream` 从 Python 到 allocator 的路径，以及它为什么不能阻止 Tensor 对象析构。
- [ ] 能区分 pinned memory、CUDA device memory 与 CUDA Graph private pool 三者的生命周期。
- [ ] 能举例说明一个内存修复应该放在 allocator、StorageImpl、TensorImpl 还是调用点。

## 延伸阅读

- `c10/core/Allocator.h` 的 `DataPtr` 与 `Allocator` 注释：本章的契约源头，重点读 `raw_allocate`、`copy_data`、`allocation_stream_info` 与 `SetAllocator`。
- `c10/core/StorageImpl.h` 与 `c10/core/CPUAllocator.cpp`：把 Storage 所有权、版本计数、释放路径与 profiler 事件对应起来；对应 12.3–12.4。
- `c10/core/DeviceGuard.h`、`c10/core/impl/InlineDeviceGuard.h`、`c10/core/impl/DeviceGuardImplInterface.h`：理解 RAII guard 如何通过注册表跨后端工作；对应 12.5。
- `c10/cuda/CUDACachingAllocator.cpp` 的 `recordStream`、`insert_events`、`process_events` 与 `CUDACachingAllocator.h`：读跨 stream 延迟复用的完整链路（`guided`）；对应 12.6。
- `aten/src/ATen/native/cuda/Resize.cpp` 与 PR #206541：一个只改调用点、却涉及 allocator 归属的真实内存修复（`guided`）；对应 12.10。

→ [Ch 13 核心 bug 定位与最小复现](./13-core-bug-hunting-and-minimal-repro.md)
