# Ch 13 — 核心 bug 定位与最小复现

> **目标**：把“用户报错/现象”变成可复核的最小复现（minimal repro），再用 dispatch/autograd trace、GDB/stacktrace、sanitizer、determinism 开关与 commit 考古，把问题定位到源码层的一条不变量。
> **环境/基线**：源码树 `/data/pytorch`，`version.txt = 2.17.0a0`，HEAD `fd9446a5b80c`（2026-12-22）；运行环境 `.scratch/pytorch-env/bin/python`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`；无 GPU。GDB/ASan 探针是独立 C++ 程序，用于演示定位方法；对完整 PyTorch 构建做 sanitizer/bisect 的部分标为 `guided`。
> **前置**：Ch 02 的 issue/PR 证据纪律、Ch 04–07 的 Dispatcher、Ch 11–12 的 Autograd 与内存/stream；会读 stack trace、用 Git 与基础 GDB 命令。

## 13.1 为什么维护者关心

“升级后坏了”“跑两次结果不一样”“GPU 上偶发崩溃”不能直接变成补丁，因为它们混合了环境、版本、输入、异步时序和数值误差。维护者的第一项工作不是猜代码，而是**把现象压缩成可重复、可观察、可证伪的最小实验**。

PyTorch 的 bug 定位还有两个特殊难点：

1. **源码与运行二进制分离**。wheel 的 traceback 指向 `site-packages/torch`，而课程源码在 `/data/pytorch`；行号可能不同。必须先固定 wheel 的 `git_version` 与源码 HEAD，再把现象映射到源码函数，而不是抄 traceback 行号。
2. **层边界多**。同一个错误可能来自 Python 前端、Dispatcher 的 dispatch key、Autograd 图的版本检查、CUDA allocator 的 stream 复用，或者编译器的图追踪。错误信息往往只暴露最外层，需要沿着“输入 → 调用路径 → 图/内存状态”逐层缩小。

本章的目标不是列出所有调试命令，而是给出一套可复用的漏斗：

```text
原始 report
  -> 固定版本/环境（wheel、源码、CPU/CUDA、确定性设置）
  -> 最小复现（删输入、删 op、缩形状、固定 seed、区分 eager/compile）
  -> 分类（崩溃 / 异常 / 数值 / 梯度 / 调度 / 内存或异步）
  -> 取证（dispatch/autograd trace、GDB、ASan、determinism、bisect）
  -> 源码落点（file:line + 不变量）
  -> 修复 + 在旧代码上失败的回归测试
```

## 13.2 先建立直觉

先把 bug 分成几类，每类对应不同的第一工具：

| 现象 | 第一怀疑 | 第一工具 | 常见证据 |
|---|---|---|---|
| 段错误/abort | 非法内存、生命周期、C++ 断言 | GDB stack trace、ASan、`PYTHONFAULTHANDLER=1` | 崩溃栈、越界地址、构造/析构路径 |
| Python 异常 | 参数校验、dispatch 无实现、形状/dtype/device 不匹配 | 最小复现、`torch._C._dispatch_dump_table`、traceback | 具体 op、schema、dispatch key |
| 数值结果错 | 公式、dtype/精度、in-place、算法差异 | `gradcheck`、与参考实现对照、固定 seed | 最大误差、输入/输出对照 |
| 梯度错/缺失 | `Function` 契约、view/in-place、AOT 输出分类 | eager vs compile 对照、creation meta、联合图 | `grad_fn`、`grad` 差异、图内容 |
| 结果不稳定 | 原子加、重复索引、非确定算法、跨 stream | `torch.use_deterministic_algorithms(True)`、stream 同步 | 多次运行差异、确定性报错 |
| 偶发 GPU 错/挂起 | 异步错误、stream/event 生命周期 | `CUDA_LAUNCH_BLOCKING=1`、`compute-sanitizer`、memory snapshot | 事件时间线、首个异步错误 |

一个高效的调试循环是：先让错误**稳定出现**，再**最小出现**，再变成**可断言/可测试**，最后才读源码。CPU eager 可复现时，不要先怀疑 CUDA kernel；必须 GPU 才复现时，先排查跨 stream 生命周期与异步错误。

## 13.3 主线一：最小化、dispatch/autograd trace 与数值错误

### 13.3.1 最小化的顺序

对一个 PyTorch bug，推荐的删减顺序是：

1. **删模型结构**：用单个 `torch.autograd.Function` 或单个 ATen op 替代整个模型；
2. **删输入**：把 batch size、序列长度、通道数缩到 1 或 2；保持触发条件（如非连续 stride、特定 dtype、requires_grad）；
3. **固定随机性**：`torch.manual_seed(0)`；GPU 上还要考虑 cuDNN benchmark、TF32 等；
4. **区分路径**：eager 能否复现？`torch.compile` 才复现？CPU 能否复现？`torch.func` 才复现？
5. **记录期望值**：不要只写“结果不对”，要写清楚期望多少、实际多少、哪个张量/元素/梯度不同；
6. **把复现变成脚本**：脚本必须退出码稳定：失败返回非 0，成功返回 0，才能交给 bisect 和 CI。

我们用一个真实例子演示“最外层 `grad_fn` 会掩盖自定义 backward”：

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode

class LogOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        return func(*args, **(kwargs or {}))

class Foo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)
    @staticmethod
    def backward(ctx, gx):
        return gx * 100.0

x = torch.ones(3, requires_grad=True)
with LogOps() as log:
    y = Foo.apply(x).unsqueeze(0)
print("dispatch ops:", log.ops)
print("y.grad_fn:", type(y.grad_fn).__name__)
print("y._is_view:", y._is_view(), "creation_meta:", torch._C._autograd._get_creation_meta(y))
```

```bash
.scratch/pytorch-env/bin/python -W ignore /tmp/ch13_trace_clean.py
```

```text
dispatch ops: ['aten.view.default', 'aten.unsqueeze.default']
y.grad_fn: UnsqueezeBackward0
y._is_view: True creation_meta: CreationMeta.IN_CUSTOM_FUNCTION
gradcheck error: GradcheckError Jacobian mismatch for output 0 with respect to input 0,
```

这段输出有三个重要信息：

- `TorchDispatchMode`（`torch/utils/_python_dispatch.py:93` 定义类，`:164` 定义 `__torch_dispatch__`）只看到 `aten.view.default` 与 `aten.unsqueeze.default`，看不到 `Foo.apply` 本身。原因是 Python `autograd.Function` 在常规 Dispatcher 之前执行；只有在 functorch/AOT 下才会被包成 `custom_function_call` 高阶算子（Ch 11 已解释）。
- `y.grad_fn` 是 `UnsqueezeBackward0`，因为最外层操作是 `unsqueeze`，不是 `Foo.apply`。
- 但 `creation_meta` 仍是 `IN_CUSTOM_FUNCTION`（来源 `torch/csrc/autograd/custom_function.cpp:451-456`）。只看 `grad_fn` 会得出“这里没有自定义 backward”的错误结论；AOTAutograd 的输出别名分类必须额外检查这个元数据。

### 13.3.2 数值错误：先用 `gradcheck` 说话

同一个脚本后半段还定义了错误的 backward：

```python
class WrongScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x * x
    @staticmethod
    def backward(ctx, gx): return gx * 2

x2 = torch.tensor([2.0, 3.0], dtype=torch.double, requires_grad=True)
torch.autograd.gradcheck(WrongScale.apply, (x2,), eps=1e-6, atol=1e-5, rtol=1e-3)
```

它抛出 `GradcheckError Jacobian mismatch for output 0 with respect to input 0,`（对应完整输出的最后一行）。`gradcheck` 用有限差分估计数值 Jacobian，再与解析 backward 比较；这里 `forward = x^2`，正确 backward 应是 `2*x*gx`，代码写成 `2*gx`，在 `x=[2,3]` 处立刻不匹配。维护者应优先用 `double`、固定 `eps`、明确的 `atol`/`rtol` 做数值检查，再考虑编译/kernel 路径。

如果数值错误只在 CUDA 出现，还要检查是否由 `torch.backends.cuda.matmul.allow_tf32`、`torch.backends.cudnn.allow_tf32`、不同算法选择、原子加或跨 stream 复用造成。把这些因素写进复现脚本，reviewer 才能判断这是“可接受的浮点差异”还是“语义错误”。

## 13.4 主线二：GDB/ASan、determinism 与版本/异常

### 13.4.1 GDB stack trace（真实 C++ 探针）

先看一个故意解引用空指针的最小 C++ 程序：

```cpp
#include <vector>
int main() {
  std::vector<int> v(4, 1);
  int* p = nullptr;
  return v[0] + *p;
}
```

```bash
g++ -g -O0 -std=c++20 /tmp/ch13_crash.cpp -o /tmp/ch13_crash
gdb -q -batch -ex 'set debuginfod enabled off' -ex run -ex 'bt 5' /tmp/ch13_crash
```

```text
Program received signal SIGSEGV, Segmentation fault.
0x00005555555552af in main () at /tmp/ch13_crash.cpp:5
5	  return v[0] + *p;
#0  0x00005555555552af in main () at /tmp/ch13_crash.cpp:5
```

GDB 给出“崩溃点 + 调用栈 + 源码行”。wheel 带符号时可用 `gdb -q -batch -ex run -ex 'thread apply all bt' --args .scratch/pytorch-env/bin/python repro.py`；符号不可用则需要本地 `RelWithDebInfo` 构建（`guided`）。

### 13.4.2 AddressSanitizer（真实 C++ 探针）

下面的程序越界读取 `p[4]`（数组只有 4 个元素，合法下标 0–3）：

```cpp
#include <iostream>
int main() {
  int* p = new int[4]{1, 2, 3, 4};
  std::cout << "p[4]=" << p[4] << "\n";
  delete[] p;
  return 0;
}
```

```bash
g++ -g -O0 -fsanitize=address -fno-omit-frame-pointer -std=c++20 /tmp/ch13_asan.cpp -o /tmp/ch13_asan
ASAN_OPTIONS=detect_leaks=0 /tmp/ch13_asan
```

真实输出（节选）：

```text
ERROR: AddressSanitizer: heap-buffer-overflow on address 0x71987f5e0020 at pc 0x5bbef2073403 bp 0x7ffc3795b490 sp 0x7ffc3795b480
READ of size 4 at 0x71987f5e0020 thread T0
    #0 0x5bbef2073402 in main /tmp/ch13_asan.cpp:4
0x71987f5e0020 is located 0 bytes after 16-byte region [0x71987f5e0010,0x71987f5e0020)
allocated by thread T0 here:
    #0 0x757880b2c8cf in operator new[](unsigned long) ../../../../src/libsanitizer/asan/asan_new_delete.cpp:111
SUMMARY: AddressSanitizer: heap-buffer-overflow /tmp/ch13_asan.cpp:4 in main
```

ASan 把“越界读 4 字节、地址在 16 字节区域之后、分配点在哪”一次说清。PyTorch 的 `USE_ASAN=1` 构建是 `guided`（需完整重编），读报告的方法相同：先看越界/UAF 位置，再看 allocation/free 栈，并结合 Ch 12 的 `StorageImpl`/`DataPtr` 生命周期。

CUDA 上的越界/竞态需要 `compute-sanitizer`（`guided`），并配合 `CUDA_LAUNCH_BLOCKING=1` 把异步错误定位到具体 kernel。CPU 的 ASan 无法检查 GPU 显存越界，两者的证据不能互相替代。

### 13.4.3 Determinism：把“偶发不同”变成确定性报错

运行下面的探针：

```python
import torch
import torch.nn.functional as F

print("deterministic before:", torch.are_deterministic_algorithms_enabled())
torch.use_deterministic_algorithms(True)

try:
    x = torch.tensor([0.0, 1.0, 2.0])
    idx = torch.tensor([2, 0, 1])
    x.put_(idx, torch.tensor([9.0, 8.0, 7.0]))
    print("put_ ok:", x.tolist())
except Exception as e:
    print("put_ error:", type(e).__name__, str(e).split(". ")[0])

try:
    inp = torch.randn(1, 1, 2, 2)
    idx = torch.tensor([[[[0, 1], [2, 3]]]])
    y = F.max_unpool2d(inp, idx, kernel_size=2)
    print("max_unpool2d ok:", y.shape)
except Exception as e:
    print("max_unpool2d error:", type(e).__name__, str(e).split(". ")[0])

torch.use_deterministic_algorithms(False)
```

```bash
.scratch/pytorch-env/bin/python -W ignore /tmp/ch13_determinism_clean.py
```

```text
deterministic before: False
put_ error: RuntimeError put_ does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True)'
max_unpool2d error: RuntimeError max_unpooling2d_forward_out does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True)'
```

对应源码：

- `aten/src/ATen/native/TensorAdvancedIndexing.cpp:901-912` 的 `put_` 在 `!accumulate` 或 CUDA 上 accumulate 时调用 `alertNotDeterministic("put_")`；
- `aten/src/ATen/native/MaxUnpooling.cpp:18-25` 的 CPU `max_unpooling2d_forward_out_cpu` 直接调用 `alertNotDeterministic("max_unpooling2d_forward_out")`。

CUDA 侧还有更多“原子加导致非确定”的路径（`guided`）：`aten/src/ATen/native/cuda/DilatedMaxPool3d.cu:631-633`、`aten/src/ATen/native/cuda/ScatterGatherKernel.cu:729-733` 都调用 `alertNotDeterministic`；`aten/src/ATen/native/cuda/Indexing.cu:1962-1970` 在确定性模式下改走 `index_put_`，说明有些算子可以通过确定性实现修复。

`torch.use_deterministic_algorithms(True)` 不是“变慢一点”，而是**把不支持确定性的算子变成显式错误**。遇到“结果不稳定”，先固定 seed 并打开该开关，看错误是否指向某个原子操作。

### 13.4.4 版本计数与 anomaly：in-place 改写了保存的张量

```python
import torch

class SaveBad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clone()
    @staticmethod
    def backward(ctx, gx):
        (x,) = ctx.saved_tensors
        return gx

x = torch.tensor([1.0, 2.0], requires_grad=True)
y = SaveBad.apply(x)
with torch.no_grad():
    x.add_(10.0)
try:
    y.sum().backward()
except Exception as e:
    print(type(e).__name__, str(e).splitlines()[0])
```

```bash
.scratch/pytorch-env/bin/python -W ignore /tmp/ch13_version_clean.py
```

```text
RuntimeError one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2]] is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True, check_nan=False).
```

版本检查在 `torch/csrc/autograd/saved_variable.cpp:163-196`：`SavedVariable` 保存了 `saved_version_`，解包时拿到当前 `version_counter`，不相等就抛出这段消息。错误里的版本号（1 vs 0）直接告诉我们：`save_for_backward(x)` 之后，`x` 被 in-place 修改了一次。

打开 anomaly 时，前向调用栈会在 `torch/csrc/autograd/python_anomaly_mode.cpp:85-120` 打印出来。下面这段在 forward 与 backward 期间都开启 anomaly：

```python
import torch
from torch.autograd import set_detect_anomaly

class SaveBad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clone()
    @staticmethod
    def backward(ctx, gx):
        (x,) = ctx.saved_tensors
        return gx

x = torch.tensor([1.0, 2.0], requires_grad=True)
with set_detect_anomaly(True):
    y = SaveBad.apply(x)
    with torch.no_grad():
        x.add_(10.0)
    try:
        y.sum().backward()
    except RuntimeError as e:
        print(e)
```

```bash
.scratch/pytorch-env/bin/python /tmp/ch13_anomaly_clean.py 2>&1 | sed -n '1,8p'
```

```text
.../torch/autograd/graph.py:1113: UserWarning: Error detected in SaveBadBackward. Traceback of forward call that caused the error:
  File "/tmp/ch13_anomaly_clean.py", line 17, in <module>
    y = SaveBad.apply(x)
 (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/python_anomaly_mode.cpp:108.)
  return Variable._execution_engine.run_backward(...)
one of the variables needed for gradient computation has been modified by an inplace operation: ...
```

上述输出是真实日志的节选（省略安装路径前缀）。注意两个真实坑：第一，前向栈由 `UserWarning` 打印，命令不要加 `-W ignore`，否则会把最关键的前向栈过滤掉；第二，如果只在 backward 那一刻 `with set_detect_anomaly(True):`，前向已经结束，anomaly 没有记录前向栈，只会警告 `No forward pass information available`（对应 `torch/csrc/autograd/python_anomaly_mode.cpp:89-95`）。所以复现 in-place 问题时，必须在**前向调用之前**开启 anomaly，或者用 `torch.autograd.set_detect_anomaly(True)` 包住整个 forward + backward 生命周期。

## 13.5 主线三：bisect 与真实 commit 考古

### 13.5.1 `git bisect` 的正确用法

`git bisect` 只理解“好/坏”的退出码。对一个提交区间做二分，先准备一个能在旧代码上失败、在新代码上通过的脚本：

```bash
# guided：需要为每个 commit 构建或可运行的源码环境
git bisect start <bad-commit> <good-commit>
git bisect run .scratch/pytorch-env/bin/python /tmp/repro.py
```

`repro.py` 的约定是：bug 存在返回非 0，bug 不存在返回 0；不要依赖 stdout 文本让 `git bisect` 猜。完整 PyTorch 的 bisect 通常需要每个 commit 重新编译 C++，本机没有构建产物，因此这一步标为 `guided`。但 Python 内部逻辑的改动（例如 `torch/_functorch/_aot_autograd/`）可以通过 `git log -S`、`git blame` 与 `git show` 做**源码考古**，不需要重编。

### 13.5.2 真实 commit 考古：AOT 输出 view 的自定义 backward

以 Practice C 的 bug 为例，在 `/data/pytorch` 运行：

```bash
git log -S '_is_result_of_custom_autograd_fn' --oneline -- \
  torch/_functorch/_aot_autograd/collect_metadata_analysis.py
```

真实输出：

```text
4663760e67e [AOTAutograd] Honor custom autograd.Function backward for views of its output (#209217)
```

再看提交统计：

```bash
git show --stat --oneline 4663760e67e
```

```text
4663760e67e [AOTAutograd] Honor custom autograd.Function backward for views of its output (#209217)
 test/functorch/test_aotdispatch.py                 | 58 ++++++++++++++++++++++
 .../_aot_autograd/collect_metadata_analysis.py     | 29 +++++++----
 2 files changed, 78 insertions(+), 9 deletions(-)
```

这个提交的 message 直接给出 issue #200572、根因与修复：AOTAutograd 原本只看输出自身的 `grad_fn`，普通 view 节点（`Fn.apply(x).unsqueeze(0)` 的外层 `UnsqueezeBackward0`）会被当成 `alias_of_input` 重放，导致自定义 backward 丢失；修复增加了 creation meta `IN_CUSTOM_FUNCTION` 检查。这是 `git log -S` 的真实提交，不是本地运行 bisect；wheel 2.16 的复现放在 Practice C。

`git show 4663760e67e^:torch/_functorch/_aot_autograd/collect_metadata_analysis.py` 还能看到修复前的旧代码：它只判断 `type(grad_fn).__name__ == "CppFunction"` 或 `isinstance(grad_fn, BackwardCFunction)`。这种“提交前后对照”比只看最终版本更能解释 reviewer 为什么会问“为什么不直接遍历 `grad_fn` 链”。

## 13.6 源码落点

把本章工具连接到具体源码：

**A. Dispatcher / 记录工具**

| 锚点 | 作用 |
|---|---|
| `aten/src/ATen/core/dispatch/Dispatcher.h:72` | `Dispatcher` 类声明 |
| `aten/src/ATen/core/dispatch/Dispatcher.cpp:151` | `findSchemaOrThrow`：找不到 schema 时区分“完全没注册”与“有实现但缺 def” |
| `torch/utils/_python_dispatch.py:93` | `TorchDispatchMode` 类 |
| `torch/utils/_python_dispatch.py:164` | `__torch_dispatch__` 钩子入口 |

**B. Autograd 执行与错误**

| 锚点 | 作用 |
|---|---|
| `torch/csrc/autograd/engine.cpp:1116-1186` | `call_function`：hook、执行节点、校验输出梯度、post-hook |
| `torch/csrc/autograd/engine.cpp:1224` | `Engine::evaluate_function` 调度入口 |
| `torch/csrc/autograd/saved_variable.cpp:163-196` | 版本计数检查与 in-place 错误文本 |
| `torch/csrc/autograd/python_anomaly_mode.cpp:85-120` | 未开启前向 anomaly 的警告与 forward traceback 打印 |
| `torch/csrc/autograd/input_buffer.cpp:70-116` | 按布局记录 `record_stream` |
| `torch/csrc/autograd/input_buffer.cpp:294-315` | Autograd 多 device 的 stream 同步契约 |
| `torch/csrc/autograd/input_buffer.cpp:464-525` | producer-consumer 的 event 与 `record_stream` |

**C. Determinism**

| 锚点 | 作用 |
|---|---|
| `aten/src/ATen/native/TensorAdvancedIndexing.cpp:901-912` | `put_` 的非确定性分支与 `alertNotDeterministic` |
| `aten/src/ATen/native/MaxUnpooling.cpp:18-25` | CPU `max_unpooling2d_forward_out` 的确定性报错 |
| `aten/src/ATen/native/cuda/DilatedMaxPool3d.cu:631-633` | CUDA 原子加导致的非确定性（`guided`） |
| `aten/src/ATen/native/cuda/Indexing.cu:1962-1970` | 确定性模式下改走 `index_put_` 的分支（`guided`） |
| `aten/src/ATen/native/cuda/ScatterGatherKernel.cu:729-733` | CUDA scatter reduce 的原子操作非确定性（`guided`） |

**D. Practice C 将要修改的 AOT 分类**

| 锚点 | 作用 |
|---|---|
| `torch/_functorch/_aot_autograd/collect_metadata_analysis.py:82-98` | 当前 `_is_result_of_custom_autograd_fn`（含 creation meta 检查） |
| `torch/_functorch/_aot_autograd/collect_metadata_analysis.py:539-548` | 输出分类为 `custom_function_view` 的判断 |
| `torch/_functorch/_aot_autograd/schemas.py:80-83` | `OutputType.custom_function_view` 定义 |
| `torch/_functorch/_aot_autograd/runtime_wrappers.py:344-361` | `custom_function_view` 走 `NoopAliasHandler`，`alias_of_input` 走 `AliasOfInputHandler` |
| `torch/csrc/autograd/custom_function.cpp:451-456` | view 标记 `IN_CUSTOM_FUNCTION` |
| `torch/csrc/autograd/custom_function.cpp:468-478` | 多输出 view 标记 `MULTI_OUTPUT_NODE` |
| `test/functorch/test_aotdispatch.py:2346-2401` | 修复提交新增的两个回归测试 |

读这些锚点时，把“现象 → 机构”连起来：`TorchDispatchMode` 看不到 `Function.apply`，因为它是 HOP 之外的 Python 边界；`grad_fn` 是 `UnsqueezeBackward0`，因为最外层是 view；但 creation meta 是 `IN_CUSTOM_FUNCTION`，因为 `Foo.apply` 的 view 元数据被传播；AOT 的分类代码若只看 `grad_fn`，就会把输出错归为 `alias_of_input`；运行期走 `AliasOfInputHandler` 重放普通 view，`custom backward` 就消失了。

## 13.7 可跑实验汇总

本章的可复现命令：

```bash
# dispatch/autograd trace + gradcheck
.scratch/pytorch-env/bin/python -W ignore /tmp/ch13_trace_clean.py

# determinism
.scratch/pytorch-env/bin/python -W ignore /tmp/ch13_determinism_clean.py

# version counter
.scratch/pytorch-env/bin/python -W ignore /tmp/ch13_version_clean.py

# anomaly（含前向 stack）
.scratch/pytorch-env/bin/python /tmp/ch13_anomaly_clean.py 2>&1 | sed -n '1,8p'
```

GDB 与 ASan 的编译/运行命令见 13.4.1 与 13.4.2；`compute-sanitizer`、完整调试构建与逐 commit 编译 bisect 为 `guided`。

这些脚本都在当前 CPU wheel 环境或系统 `g++`/`gdb` 上实际跑过。涉及“完整 PyTorch 调试构建”“每个 commit 重新编译 bisect”“CUDA compute-sanitizer”的步骤未在本机执行，均标为 `guided`。

一个最小的复现脚本模板：

```python
import sys, torch
torch.manual_seed(0)
x = torch.ones(3, requires_grad=True)          # 尽量少的输入
try:
    (x * x).sum().backward()                   # 一个待验证的操作
except Exception as exc:
    print("FAIL:", type(exc).__name__, exc); sys.exit(1)
if not torch.allclose(x.grad, torch.tensor([2.0, 2.0, 2.0])):
    print("FAIL: grad =", x.grad); sys.exit(1) # 明确期望值
print("PASS")
```

这个模板的意义是：失败时非 0 退出，输出包含可比较的数值，方便人工复核、pytest 化与 `git bisect run`。不要把“打印了一堆日志但退出码为 0”当作通过。

## 13.8 Review / 贡献视角

**复现要写到什么程度？** 精确版本（源码 commit、wheel `git_version`、CPU/CUDA/OS）、最小脚本、期望/实际值、eager/compile/CUDA、确定性设置、完整 traceback 或崩溃栈，缺一不可。

**改动该放哪一层？** 先根据证据判断：

- op 缺失/选错：查 Dispatcher / kernel / `torch.library` 注册；
- `grad_fn`、version counter、saved tensor 异常：查 Autograd 与 `Function` 桥；
- eager 正确、compile 错误：查追踪/图捕获与 AOT 输出分类；
- 跨 stream 偶发错误：查 `record_stream`/event 与 allocator 生命周期；
- 确定性开关报错：确认应提供确定性实现，还是文档/错误消息问题。

**测试必须在旧代码上失败。** 这是维护者判断补丁是否真正修复问题的关键。如果测试在旧代码上也通过，说明它没覆盖根因（或者依赖了环境中的新版本）。对 compile/AOT 修复，应同时覆盖 eager 对照、`aot_function` 与 `torch.compile(backend="aot_eager")`；对 in-place/version 修复，测试应断言错误消息中的版本号/操作名；对 memory/stream 修复，测试应包含生命周期或存储别名断言。

**不要扩大影响面。** 一个 Function view 的 AOT 梯度问题，不应顺手改 Dispatcher 全局 fallback 或所有输出别名策略；PR 要写清修复前后行为、BC 影响与未覆盖情况（如多输出 Function）。

**错误消息的 review。** 错误消息也是 API。`torch/csrc/autograd/saved_variable.cpp:168-195` 包含版本号、期望值、形状与 anomaly 提示，是好的范例；测试只匹配稳定片段，避免锁死整段文本。

## 13.9 踩雷集锦

1. **错误直觉：traceback 的行号可以直接拿去改 PyTorch 源码。** → 正确认识：wheel 指向 `site-packages/torch`，源码树在 `/data/pytorch`，两者版本不同；必须先在源码树用 `rg -n`/`nl` 核对函数与行号，再建立映射。

2. **错误直觉：结果不对就是 kernel 实现有问题。** → 正确认识：先排除输入形状/dtype/device、非确定算法、in-place 改写、TF32/精度、版本计数与 stream 复用；`gradcheck`、确定性开关与 eager/compile 对照常常能在读 kernel 之前定位问题。

3. **错误直觉：打开 `torch.use_deterministic_algorithms(True)` 只是变慢。** → 正确认识：对没有确定性实现的算子，它会直接抛出 `RuntimeError`（如 `put_`、`max_unpool2d`）。这是把隐藏的不可复现行为显式化，不是性能开关。

4. **错误直觉：anomaly 在 backward 时打开就能看到 forward traceback。** → 正确认识：anomaly 需要在前向执行时记录调用栈；只在 backward 时开启，只会得到 `No forward pass information available`（`torch/csrc/autograd/python_anomaly_mode.cpp:89-95`）。

5. **错误直觉：GDB/ASan 只能用于完整重编 PyTorch。** → 正确认识：独立 C++ 探针、Python `faulthandler`、wheel 自带符号的 gdb 都可以先用；只有需要读取完整 PyTorch C++ 符号或注入 ASan 时才需要重新构建（`guided`）。

## 13.10 进阶层

**1. Dispatcher 取证。** `torch._C._dispatch_dump_table("aten::foo")` 可查看 op 注册表，`TorchDispatchMode` 可记录每次 dispatch 的 `func` 与 `types`；怀疑 fallback 选错时，直接看 dispatch table 与 `Dispatcher::findSchemaOrThrow`（`aten/src/ATen/core/dispatch/Dispatcher.cpp:151`）。

**2. 图级调试。** 对 `torch.compile` 问题，`torch._dynamo.explain(fn)(x)` 能看出图断裂原因；AOTAutograd 可以像 Ch 11 那样用 `fw_compiler`/`bw_compiler` 打印前向/后向图。若错误只在编译后出现，先确认图里是否出现 `aten._local_scalar_dense`、意外 `copy_`、错误 alias 或缺失自定义 backward，再决定改前端、AOT 还是后端。

**3. 从 bug 到 PR 的完整证据链。** 成熟补丁包含 issue 复现、根因、最小 diff、旧代码失败的测试、修复后通过的测试、BC 说明与未覆盖范围（commit `4663760e67e` 明确说明多输出 Function 的 view 不在修复范围）。

## 动手练习

1. 把本章的最小复现模板改写成 pytest：使用参数化分别覆盖 eager、`torch.autograd.gradcheck`、`torch.compile(backend="aot_eager")`；失败时打印期望/实际值。
2. 对一个真实算子（如 `torch.nn.functional.max_unpool2d`）打开 `torch.use_deterministic_algorithms(True)`，找到对应源码的 `alertNotDeterministic`，写出一个“确定性模式下应报错”的测试。
3. 对 commit `4663760e67e` 做一次源码考古：写出修复前 `torch/_functorch/_aot_autograd/collect_metadata_analysis.py` 的分类逻辑、修复后的判定条件，以及为什么不能简单遍历 `grad_fn` 链。
4. （`guided`）在一台 GPU 机器上，用 `CUDA_LAUNCH_BLOCKING=1` 与 `compute-sanitizer` 分别复现一个越界访问，记录两条命令的差异与各自能回答的问题。

## 本章重点整理

- 最小复现是维护者的通用货币：固定版本/输入/seed，区分 eager/compile/CPU/CUDA，期望值与实际值明确，退出码可被测试与 bisect 使用。
- `TorchDispatchMode` 看到的是 ATen op，不是 Python `Function.apply`；找自定义 Function 语义要看 `grad_fn`、creation meta 与 AOT 图。
- GDB 给崩溃点与调用栈；ASan 给越界/UAF 的分配与访问位置；`compute-sanitizer` 是 CUDA 对应工具（`guided`）。
- 确定性开关会把不支持确定性的算子显式报错；先看 `alertNotDeterministic`，再判断是实现缺失还是用户预期问题。
- 版本计数错误说明保存的张量被 in-place 修改；anomaly 必须在前向期间开启才能记录有效的前向栈。
- `git bisect` 需要可重编/可运行环境；`git log -S`/`git show` 可用于源码考古，但不能替代运行验证。
- 读 bug 的终点是“源码不变量 + 旧代码失败的测试”，不是“我这里能跑”。

## 自我检核

- [ ] 能把一个报告压缩成 10 行以内、退出码稳定的最小复现。
- [ ] 能用 `TorchDispatchMode` 观察 dispatch，并解释为什么看不到 `Function.apply`。
- [ ] 能用 GDB 与 ASan 分别定位崩溃点与越界读写，并说明两者证据的边界。
- [ ] 能解释 `put_`/`max_unpool2d` 在确定性模式下为什么报错。
- [ ] 能读懂 `SavedVariable` 的版本错误，并用 anomaly 获取前向调用栈。
- [ ] 能区分 `git bisect`（需要可运行环境）与 `git log -S`（源码考古）。
- [ ] 能提出一个在旧代码上失败、在新代码上通过的回归测试。

## 延伸阅读

- `aten/src/ATen/core/dispatch/Dispatcher.h` 与 `aten/src/ATen/core/dispatch/Dispatcher.cpp`：对照 `findSchemaOrThrow` 理解“缺 def”与“缺实现”的区别；对应 13.6。
- `torch/csrc/autograd/saved_variable.cpp:163-196` 与 `torch/csrc/autograd/python_anomaly_mode.cpp:85-120`：版本检查与 anomaly 的实现；对应 13.4。
- `aten/src/ATen/native/TensorAdvancedIndexing.cpp:901-912`、`aten/src/ATen/native/MaxUnpooling.cpp:18-25`：从 `alertNotDeterministic` 学习确定性错误的设计；对应 13.4。
- PyTorch 官方 *Reproducibility* 文档与 `torch.use_deterministic_algorithms` API 文档：理解确定性模式、CUBLAS 工作区与随机种子的边界。
- `git show 4663760e67e` 与 `test/functorch/test_aotdispatch.py:2346-2401`：真实 bug 的提交、测试与 BC 说明，也是 Practice C 的题目来源。

→ [Practice C 在真实源码里定位一个 autograd/dispatch/内存边界问题](./practice-c-core-bug-source-hunt.md)
