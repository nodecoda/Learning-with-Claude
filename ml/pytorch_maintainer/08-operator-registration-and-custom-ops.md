# Ch 08 — 算子注册与自定义算子

> **目标**：能把一个算子从 schema 声明到 Python/C++ 注册、FakeTensor、Autograd 与扩展 ABI 串起来；能读懂 `_dispatch_dump_table` 与 `TorchDispatchMode` 的差异，并判断一个改动该落在核心 ATen 还是 out-of-tree 扩展。
> **环境/基线**：源码依据为 `/data/pytorch`（`version.txt = 2.17.0a0`，HEAD `fd9446a5b80`，2026-12-22）；运行输出来自 `.scratch/pytorch-env` 的 `torch 2.16.0+cpu`（Python 3.14.4，wheel `git_version 3136e671b665`，Linux x86_64，无 GPU）。源码行号按 `/data/pytorch` 核对，wheel 与源码树版本不同，差异处会明确说明。
> **前置**：[Ch 04](./04-native-functions-yaml-and-torchgen.md)、[Ch 05](./05-aten-operator-implementation-path.md)、[Ch 06](./06-dispatcher-internals.md)、[Ch 07](./07-tensor-tensorimpl-and-python-bridge.md)。

## 8.1 为什么维护者关心

一个 out-of-tree 扩展最常见的诉求是“把一个 C++/Triton/外部库函数包成 PyTorch 算子”。最容易写出的版本有两种：把实现写成普通 Python helper，或者只注册 schema 与 CPU kernel 并跑通 eager。前者在 `torch.compile`/`torch.export` 中会把内部操作暴露为图节点或触发 graph break；后者会因为缺少 FakeTensor 实现而失败，在 autograd 下可能悄悄记录错误的图，升级 PyTorch 后还可能因 ABI 不匹配在加载 `.so` 时崩溃。

上游维护者关心的不是“能不能调用”，而是**这个算子的契约是否完整**：

- schema 是否准确描述了参数、返回值、可变性和别名关系；
- 每个必须的 dispatch key 是否都有实现，未知 kernel 会落到哪个 fallback；
- FakeTensor / meta 语义是否只依赖形状、步长、设备和 dtype；
- Autograd 公式是否存在、是否可追踪、在零点和 in-place 边界是否与参考实现一致；
- C++ 扩展是按当前 wheel 的完整 C++ ABI 编译，还是使用了更窄的 stable ABI；
- 回归测试是否能在缺少某个注册时明确失败，而不是“碰巧能跑”。

`torch.library.custom_op` 把这些契约集中到一个装饰器里，但它不会替我们决定语义。`torch::Library::impl` 则把底层机制暴露出来：既可以手工注册到指定 dispatch key，也可以让缺少 autograd kernel 的算子落到 fallback。

## 8.2 先建立直觉

先看一次 eager 调用的完整路径：

```text
Python: scale_relu(x, 2.0) → torch.ops.maint.scale_relu.default
  → Dispatcher::findSchemaOrThrow → OperatorEntry
  → 输入 DispatchKeySet（CPU, ADInplaceOrView, AutogradCPU, Python, ...）
  → OperatorEntry::dispatchTable_[index] 按最高优先级 key 查表
      ├─ AutogradCPU → autograd kernel → redispatch 到 CPU
      ├─ Python      → __torch_dispatch__ / TorchDispatchMode
      ├─ Meta / Fake → 无数据形状推导
      └─ CPU         → 数值 kernel
```

这张图里有三个独立维度，初学时很容易混在一起：

| 维度 | 解决的问题 | 本章例子 |
|---|---|---|
| 名字与 schema | 这个算子怎么被调用、参数/返回值是什么 | `maint::scale_relu(Tensor x, float alpha) -> Tensor` |
| dispatch key | 这次调用该由哪个 backend/功能层处理 | `CPU`、`AutogradCPU`、`ADInplaceOrView`、`Meta`、`Fake` |
| 语义层 | 数值、自动微分、抽象形状、编译行为 | 数值 kernel、`register_autograd`、`register_fake`、`opcheck` |

再记住两条经验：

1. **注册一个 kernel 不等于注册了一个完整算子**。`Library.impl("double", ..., "CPU")` 只覆盖 `CPU` 这条路径；`AutogradCPU` 仍然可能是 fallback。
2. **`_dispatch_dump_table` 看的是“表里有什么”，`TorchDispatchMode` 看的是“实际调用时拦到了什么”**。前者适合审查注册，后者适合审查运行时行为。

## 8.3 schema 与三种注册入口

### 8.3.1 schema 的最小语法

Python 侧的 `Library.define` 接收的 schema 形式如下：

```text
maint_low::double(Tensor x) -> Tensor
maint::scale_relu(Tensor x, float alpha) -> Tensor
maint_practice::paired_leaky_relu(Tensor x, float negative_slope=0.01) -> Tensor
```

几个维护者会逐项检查的点：

- `::` 左边是 namespace，右边是算子名；点号后缀是 overload（例如 `add.Tensor` 与 `add.Scalar`）。
- 参数中的 `Tensor(a!)` 表示会修改该 Tensor，`Tensor(a)` 是别名标记；改写 schema 时，可变性和别名关系必须与实现一致。
- `*` 后面的参数是 keyword-only；默认值、`Optional[Tensor]`、`Tensor[]`、`SymInt` 等类型都会进入代码生成与 Python 绑定。
- 函数返回类型、参数个数和顺序是 BC 面；上游不允许为了一个实现细节随意改 schema。

`torch.library.custom_op` 通常不建议手写 schema，而是从 Python 类型注解推断。源码在 `torch/_library/custom_ops.py:239` 调用 `infer_schema`，并在 `:262` 检查显式 schema 的别名标注与 `mutates_args` 是否一致。下面两个错误是本机实际触发的：

```python
import torch

try:
    @torch.library.custom_op(
        "maint_bad::mut", mutates_args=(), schema="(Tensor(a!) x) -> Tensor(a!)"
    )
    def bad_mut(x):
        x.add_(1)
        return x
except Exception as exc:
    print("mutation mismatch:", type(exc).__name__ + ":", exc)

try:
    @torch.library.custom_op("maint_bad::notype", mutates_args=())
    def no_type(x):
        return x
except Exception as exc:
    print("no type hints:", type(exc).__name__ + ":", str(exc).splitlines()[0])
```

输出（实测，wheel 2.16.0+cpu）：

```text
mutation mismatch: ValueError: Attempted to create a custom op with `mutates_args=()` and `schema=(Tensor(a!) x) -> Tensor(a!). The schema suggests that the op mutates {'x'}which is different from what was provided to us in `mutates_args`. Please make these consistent.
no type hints: ValueError: infer_schema(func): Parameter x must have a type annotation. Got func with signature (x))
```

第一行是 schema 与可变性声明冲突；第二行是类型注解缺失。维护者看到这两个报错，应该优先补语义，而不是改成 `mutates_args="unknown"` 来绕过。

### 8.3.2 三个入口的分工

| 入口 | 适合场景 | 自动做什么 | 仍需手工做什么 |
|---|---|---|---|
| `torch.library.custom_op` | 大多数 Python 自定义算子 | 推断 schema、定义 op、注册 kernel、注册 Autograd/ADInplaceOrView 壳 | `register_fake`、`register_autograd`，以及数值/边界测试 |
| `torch.library.Library` | 需要精确控制 `DEF`/`IMPL`/`FRAGMENT`、已有 namespace 或底层注册 | 创建 `torch::Library` 句柄；`define` / `impl` 显式绑定 | dispatch key、Autograd、Meta/Fake、别名分析、测试 |
| C++ `TORCH_LIBRARY` / `TORCH_LIBRARY_IMPL` | 生产扩展、性能敏感 kernel、上游 C++ 算子 | 静态初始化时定义 schema/绑定 C++ 函数 | 多 dispatch key、Autograd、Fake/Meta、ABI 与构建链 |

对应的 Python 源码入口很集中：

- `torch/library.py:213` 定义支持 `DEF`/`IMPL`/`FRAGMENT` 的 `Library`；`:444` 的 `impl` 把 `fn` 绑定到指定 dispatch key，`with_keyset=True` 时会传入当前 keyset 供 redispatch。
- `torch/_library/custom_ops.py:70` 是 `custom_op` 公开入口；`:814` 的 `_register_to_dispatcher` 建 schema 后依次注册 Fake、Autograd、ADInplaceOrView；`:585`/`:701` 分别是 `register_fake`/`register_autograd`。

## 8.4 `Library.impl`：底层能做什么，不能保证什么

先写一个只有 CPU 实现的算子。这个例子不依赖自定义 C++ 扩展，可以直接在 CPU 上运行：

```python
import torch

lib = torch.library.Library("maint_low", "DEF")
lib.define("double(Tensor x) -> Tensor")
lib.impl("double", lambda x: x * 2, "CPU")

print("schema:", torch.ops.maint_low.double.default._schema)
print("CPU kernel:", torch._C._dispatch_has_kernel_for_dispatch_key("maint_low::double", "CPU"))
for line in torch._C._dispatch_dump_table("maint_low::double").splitlines():
    if line.startswith(("CPU:", "AutogradCPU:", "ADInplaceOrView:")):
        print(" ", line)

x0 = torch.tensor([1.0, 2.0], requires_grad=True)
y0 = torch.ops.maint_low.double(x0)
print("raw y0.grad_fn:", type(y0.grad_fn).__name__)
y0.sum().backward()
```

实际输出（节选；`stderr` 的 warning 与 `stdout` 顺序可能因终端而不同，注册路径也随运行脚本变化）：

```text
  CPU: registered at /tmp/final_ch08.py:14 [kernel]
  ADInplaceOrView: fallthrough registered at /__w/pytorch/pytorch/aten/src/ATen/core/VariableFallbackKernel.cpp:103 [backend fallback]
  AutogradCPU: registered at /__w/pytorch/pytorch/aten/src/ATen/core/VariableFallbackKernel.cpp:66 [backend fallback]
schema: maint_low::double(Tensor x) -> Tensor
CPU kernel: True
raw y0.grad_fn: MulBackward0
UserWarning: maint_low::double: an autograd kernel was not registered to the Autograd key(s) but we are trying to backprop through it. This may lead to silently incorrect behavior. This behavior is deprecated and will be removed in a future version of PyTorch.
```

这段输出有两个值得停下来看的地方：

1. `_dispatch_dump_table` 里 `CPU` 是我们的 kernel，而 `AutogradCPU` 是 `aten/src/ATen/core/VariableFallbackKernel.cpp:66` 的 fallback，不是我们注册的 autograd kernel。
2. `y0.grad_fn` 恰好是 `MulBackward0`，因为 CPU 实现的 lambda 仍然执行了 `x * 2`，内部 ATen 乘法在 grad mode 下被记录。**这个“碰巧正确”不能当作契约**：如果实现调用外部库、直接写内存、或跨设备异步执行，fallback 就无法给出可靠梯度。PyTorch 因此在 backward 时警告，并说明未来会拒绝这段路径。

要把它变成明确的算子，必须补上 `register_autograd`，或者对不可微算子显式注册 fallthrough/不可微说明。`Library.impl` 只负责“这个 dispatch key 下调用哪个函数”，不负责替我们发明数学语义。

## 8.5 `custom_op`：定义、Fake 与 Autograd 的闭环

下面用 `maint::scale_relu` 演示一个完整 CPU 算子：先确认注册前后 dispatch table 和 TorchDispatchMode 的差异，再补 FakeTensor 与 Autograd。

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch._subclasses.fake_tensor import FakeTensorMode

print("before has op:", hasattr(torch.ops.maint, "scale_relu"))
print("before dump lines:", len(torch._C._dispatch_dump_table("maint::scale_relu").splitlines()))
@torch.library.custom_op("maint::scale_relu", mutates_args=(), device_types="cpu")
def scale_relu(x: torch.Tensor, alpha: float) -> torch.Tensor:
    return torch.relu(x * alpha)
print("schema after def:", torch.ops.maint.scale_relu.default._schema)
try:
    with FakeTensorMode():
        scale_relu(torch.empty(2, 3), 2.0)
except Exception as exc:
    print("missing fake:", type(exc).__name__ + ":", str(exc).splitlines()[0])
try:
    scale_relu(torch.tensor([1.0], requires_grad=True), 2.0).sum().backward()
except Exception as exc:
    print("missing autograd:", type(exc).__name__ + ":", str(exc).splitlines()[0])
@scale_relu.register_fake
def _(x, alpha):
    return torch.empty_like(x)
def setup_context(ctx, inputs, output):
    x, alpha = inputs
    ctx.save_for_backward(x)
    ctx.alpha = alpha
def backward(ctx, grad):
    x, = ctx.saved_tensors
    local = torch.where(x > 0, 1.0, ctx.alpha)
    return grad * local, None
scale_relu.register_autograd(backward, setup_context=setup_context)
dump = torch._C._dispatch_dump_table("maint::scale_relu")
print("after registration:")
print("dump lines:", len(dump.splitlines()))
for line in dump.splitlines():
    if line.startswith(("CPU:", "Meta:", "AutogradCPU:", "ADInplaceOrView:", "BackendSelect:")):
        print(" ", line)
```

这段代码的实测输出如下。`dump lines` 在定义前是 `0`，定义后完整表有 46 行；下面筛选出与当前讨论直接相关的 CPU、Meta、Autograd 和 fallback 行：

```text
before has op: False
before dump lines: 0
schema after def: maint::scale_relu(Tensor x, float alpha) -> Tensor
missing fake: RuntimeError There was no fake impl registered for <CustomOpDef(maint::scale_relu)>. This is necessary for torch.compile/export/fx tracing to work. Please use `scale_relu.register_fake` to add an fake impl.
missing autograd: RuntimeError Trying to backward through maint.scale_relu.default but no autograd formula was registered. Please use register_autograd to add one.
after registration:
dump lines: 46
  CPU: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_library/custom_ops.py:1134 [kernel]
  Meta: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_library/custom_ops.py:1134 [kernel]
  BackendSelect: fallthrough registered at /__w/pytorch/pytorch/aten/src/ATen/core/BackendSelectFallbackKernel.cpp:3 [backend fallback]
  ADInplaceOrView: fallthrough registered at /__w/pytorch/pytorch/aten/src/ATen/core/VariableFallbackKernel.cpp:103 [backend fallback]
  AutogradCPU: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_library/custom_ops.py:1134 [autograd kernel]
```

注意 `dump lines: 46` 的含义：一条算子定义不只对应一个 kernel，`AutogradOther`、各个 `Autograd*` key、fallback 和 Python 相关项都会出现在表里。维护者审查时不要只看到 `CPU` 就结束，还要确认 `AutogradCPU`/`AutogradOther` 是 `[autograd kernel]` 而不是 `[backend fallback]`，并确认 `Fake`/`Meta` 有可用的抽象实现。

再看 `TorchDispatchMode` 的差异：

```python
class Trace(TorchDispatchMode):
    def __init__(self):
        self.events = []
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.events.append(str(func))
        return func(*args, **(kwargs or {}))

x = torch.tensor([-2.0, 0.0, 3.0], requires_grad=True)
before = Trace()
with before:
    builtin = torch.relu(x * 2.0)
print("builtin trace:", before.events)
after = Trace()
x2 = torch.tensor([-2.0, 0.0, 3.0], requires_grad=True)
with after:
    y = scale_relu(x2, 2.0)
print("custom trace:", after.events)
print("y:", y, "grad_fn:", type(y.grad_fn).__name__)
y.sum().backward()
print("x2.grad:", x2.grad)
```

实际输出：

```text
builtin trace: ['aten.mul.Tensor', 'aten.relu.default', 'aten.detach.default']
custom trace: ['maint.scale_relu.default']
y: tensor([0., 0., 6.], grad_fn=<GeneratedBackwardFor_maint_scale_relu_defaultBackward>)
x2.grad: tensor([2., 2., 1.])
```

这里要把两个观察分开：

- **自定义算子在 trace 中只出现一次**。`maint.scale_relu.default` 是一个不透明节点，内部 `relu(x * alpha)` 不会作为 `aten.mul`/`aten.relu` 暴露给 `torch.compile`、`torch.export` 或模式追踪器。这是自定义算子隔离编译边界的目的，也是 FakeTensor 与 Autograd 必须单独注册的原因。
- **内建表达式会暴露多个 ATen 节点**。`x * 2.0`、`relu`、以及 autograd 需要的 `detach` 都可见，模式追踪器可以逐个重写它们。

## 8.6 `register_fake`、`register_autograd` 与 `opcheck`

### 8.6.1 FakeTensor 只回答“元数据”

`torch.library.register_fake` 的公开文档在 `torch/library.py:1189`，`CustomOpDef.register_fake` 在 `torch/_library/custom_ops.py:585`。它要求实现：

- 不读取 Tensor 的真实数据或 storage；
- 只根据输入 shape/stride/storage_offset/device/dtype 推导输出元数据；
- 对数据依赖输出形状，使用 `torch.library.get_ctx().new_dynamic_size()` 构造符号尺寸，而不是访问值。

对 `scale_relu`，输出与输入同形状、同 stride，因此 `torch.empty_like(x)` 正确。实测 FakeTensor 与 `opcheck`：

```python
with FakeTensorMode():
    fake = scale_relu(torch.empty(2, 4), 3.0)
print("fake:", tuple(fake.shape), fake.device, fake.dtype, fake.stride())
print("opcheck:", torch.library.opcheck(
    scale_relu, (torch.randn(3, requires_grad=True), 2.0)
))
```

输出：

```text
fake: (2, 4) cpu torch.float32 (4, 1)
opcheck: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

`torch.library.opcheck` 的入口在 `torch/library.py:1838`，默认检查 `test_schema`、`test_autograd_registration`、`test_faketensor` 与 `test_aot_dispatch_dynamic`。它检查的是**注册契约与组合行为**，不是数学正确性；浮点梯度仍要用 `torch.autograd.gradcheck` 或用例级 `assert_close` 验证。

### 8.6.2 Autograd 公式是可追踪的计算

`custom_op` 的 `register_autograd` 在 `torch/_library/custom_ops.py:701`，底层 `make_autograd_impl` 在 `torch/_library/autograd.py:45`。实现要点：

- `setup_context(ctx, inputs, output)` 在 forward 期间保存反向需要的数据；这里保存 `x` 和 scalar `alpha`。
- `backward(ctx, grad_output)` 返回与输入一一对应的梯度，标量参数返回 `None`。
- `torch.where(x > 0, 1.0, ctx.alpha)` 与 `leaky_relu` 在零点取 `alpha` 的 PyTorch 语义一致；如果写成 `x >= 0`，零点梯度会改变，属于容易漏掉的边界。
- forward、backward、setup_context 必须可追踪；不要直接读 `data_ptr()`、不要把值写入全局变量，也不要用 `.item()` 改变控制流。需要非可追踪计算时，把它拆成另一个 `custom_op`。
- `register_autograd` 文档明确提醒梯度 stride 未定义（`torch/library.py:1386`）；底层 kernel 若假设连续布局，必须自行 `.contiguous()`。

两条注册错误已经出现在 8.5 的实测输出中，应直接进入 PR 回归测试：一个用例断言缺少 Fake/autograd 会失败，另一个断言补齐注册后通过。`opcheck` 只有输入带 `requires_grad=True` 时才会验证反向路径。

## 8.7 C++ `TORCH_LIBRARY` 与扩展边界

Python 的 `custom_op` 适合快速迭代；生产扩展通常把 kernel 放在 C++ 中。下面是一个最小 CPU 扩展，使用 wheel 头文件实际编译并加载（临时目录 `/tmp/maint_ext_build`，不是仓库文件）：

```python
import os
import torch
from torch.utils.cpp_extension import load_inline

os.makedirs("/tmp/maint_ext_build", exist_ok=True)
cpp = r'''
#include <torch/extension.h>

torch::Tensor double_cpu(const torch::Tensor& x) {
  return x * 2;
}

TORCH_LIBRARY(maint_ext, m) {
  m.def("double(Tensor x) -> Tensor");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}

TORCH_LIBRARY_IMPL(maint_ext, CPU, m) {
  m.impl("double", double_cpu);
}
'''

load_inline(
    name="maint_ext",
    cpp_sources=cpp,
    is_python_module=True,
    build_directory="/tmp/maint_ext_build",
    verbose=False,
)
print("torch:", torch.__version__, "abi:", torch.compiled_with_cxx11_abi())
print("schema:", torch.ops.maint_ext.double.default._schema)
x = torch.tensor([1., 2., 3.])
print("result:", torch.ops.maint_ext.double(x))
for line in torch._C._dispatch_dump_table("maint_ext::double").splitlines():
    if line.startswith(("CPU:", "BackendSelect:", "ADInplaceOrView:", "AutogradCPU:")):
        print(" ", line)
```

实测输出：

```text
torch: 2.16.0+cpu abi: True
schema: maint_ext::double(Tensor x) -> Tensor
result: tensor([2., 4., 6.])
  CPU: registered at /tmp/maint_ext_build/main.cpp:15 [kernel]
  BackendSelect: fallthrough registered at /__w/pytorch/pytorch/aten/src/ATen/core/BackendSelectFallbackKernel.cpp:3 [backend fallback]
  ADInplaceOrView: fallthrough registered at /__w/pytorch/pytorch/aten/src/ATen/core/VariableFallbackKernel.cpp:103 [backend fallback]
  AutogradCPU: registered at /__w/pytorch/pytorch/aten/src/ATen/core/VariableFallbackKernel.cpp:66 [backend fallback]
```

这段代码能运行，靠的是 `TORCH_LIBRARY` 的静态初始化：

- `torch/library.h:957` 的 `TORCH_LIBRARY(ns, m)` 展开为 `Library::DEF` 和一个静态 `TorchLibraryInit`；`m.def(...)` 在共享库加载时进入 dispatcher。
- `torch/library.h:1039` 的 `TORCH_LIBRARY_IMPL(ns, k, m)` 展开为 `Library::IMPL`，并用 `std::make_optional(c10::DispatchKey::k)` 绑定整个 block 的 dispatch key；这里就是 `CPU`。
- `torch/library.h:533` 定义 `TORCH_API Library`，`:598`/`:681` 分别是 `def`/`impl`；`aten/src/ATen/core/dispatch/Dispatcher.cpp:151` 的 `findSchemaOrThrow` 按 `(name, overload_name)` 查 schema。
- `aten/src/ATen/core/dispatch/OperatorEntry.h:174` 的 `lookup` 用 `DispatchKeySet` 选择 `dispatchTable_` 槽位；没有可用 kernel 时调用 `reportError`。

注意 C++ 版本同样没有显式 autograd kernel：`TORCH_LIBRARY_IMPL(maint_ext, CPU, ...)` 只给 `CPU`，`AutogradCPU` 仍显示 fallback。生产扩展如果算子可微，应再提供 `TORCH_LIBRARY_IMPL(..., AutogradCPU, ...)` 或使用 Autograd 生成机制；如果不可微，应明确注册 fallthrough/不可微策略。

> **guided（源码树版本）**：上面的编译实测使用的是 wheel 2.16 的头文件与库。要在 `/data/pytorch` 的 2.17 源码树中验证同一扩展，需要先按 Ch 03 完成完整构建，再用该构建的 `torch`、头文件和库编译；`CUDA`/`XPU`/`PrivateUse1` 扩展还需要对应后端工具链。本段未在 2.17 源码构建上重跑，不把 wheel 输出伪装成源码构建结果。

## 8.8 dispatch key 与 `_dispatch_dump_table` 的读法

`c10/core/DispatchKey.h:136` 定义 `enum class DispatchKey`。其中几个关键层次：

- `Python` 在 `:229`，用于 Python dispatcher / `TorchDispatchMode` 等拦截；
- `ADInplaceOrView` 在 `:289`，负责 view 建立和 in-place version bump；
- `Autograd` 与 `CompositeImplicitAutograd` 在 `:443`、`:444`，`CompositeImplicitAutograd` 是“没有单独 autograd 公式、但可拆成可微 aten 操作”的别名路径；
- `CPU` 等 backend 决定最终数值 kernel 所在设备。

`c10/core/DispatchKeySet.h:167` 的 `DispatchKeySet` 把功能键和 backend 键压进位图；`:430` 的 `highestPriorityTypeId()` 返回当前 Tensor 集合中优先级最高的键。`OperatorEntry::lookup` 再用它查 `dispatchTable_`。因此 `torch._C._dispatch_dump_table("maint::scale_relu")` 打印的是**每个 key 的注册/回退情况**，而不是某次调用的完整动态轨迹。

在维护场景中，至少检查以下几行：

1. `CPU`：是否有真实 kernel？`Meta`/`Fake` 是否是可用抽象实现，而不是 `missing kernel`？
2. `AutogradCPU`/`AutogradOther`：是 `[autograd kernel]` 还是 `[backend fallback]`？
3. `ADInplaceOrView`：in-place/view 算子是否处理版本号和 view 语义，还是 fallthrough？
4. `Python`/`PythonDispatcher`：拦截 fallback 是否符合预期，`TorchDispatchMode` 会看到哪些层？

`torch._C._dispatch_has_kernel_for_dispatch_key(name, key)` 适合写测试断言；完整的 `_dispatch_dump_table` 输出包含注册位置与 kernel/fallback 类型，适合写进 issue/PR 的诊断记录。

## 8.9 ABI 与扩展边界

实测当前 wheel：

```text
torch.compiled_with_cxx11_abi() = True
```

`torch/utils/cpp_extension.py:644` 的 `get_compiler_abi_compatibility_and_version` 会检查编译器是否与 PyTorch 二进制的 ABI 兼容，`ABI_INCOMPATIBILITY_WARNING` 位于 `:369`。C++ 扩展的边界不只是“头文件能编译”：

- **编译期与运行期 ABI**：C++ 标准库、`_GLIBCXX_USE_CXX11_ABI`、编译器版本、Python SOABI 必须与 PyTorch 构建配置匹配；`TORCH_API Library`、`at::Tensor`、`c10::DispatchKey` 依赖完整 libtorch 符号和布局，不能把旧 wheel 的 `.so` 无条件复制到另一个版本；
- **构建基线**：本课源码树是 `2.17.0a0`，运行 wheel 是 `2.16.0+cpu`。在仓库外扩展中，应以实际加载的 `torch` 版本和头文件为准；若要对 2.17 源码改动，必须重建并重新编扩展；
- **稳定 ABI 是另一条路**：2.17 源码树中已有 `torch/csrc/stable/library.h:359` 的 `STABLE_TORCH_LIBRARY`、`torch/csrc/stable/tensor_struct.h:24` 的 `torch::stable::Tensor`，以及 `aten/src/ATen/core/TensorBase.h:11` 中 `TORCH_STABLE_ONLY` 的边界检查。它使用 C shim 和 `AtenTensorHandle` 来提供更窄的稳定接口，不等同于普通 `TORCH_LIBRARY` 的完整 C++ ABI。选择稳定 ABI 前要按 `torch/csrc/stable/version.h:5` 的版本目标规则验证。

> **guided（稳定 ABI）**：`STABLE_TORCH_LIBRARY` 的目标版本、`TORCH_TARGET_VERSION` 与 `torch::stable::Tensor` 的完整编译/加载流程本段未实测，为源码阅读结论与理论预期行为；普通 `TORCH_LIBRARY` 的编译/加载已在上面的 wheel 小实验实测。

## 8.10 源码落点

要把注册链路背下来，按以下顺序读比从头翻文件有效：

1. `torch/library.py:213` — `Library` 的 kind/finalizer；`:444` 的 `impl` 处理 `dispatch_key`、`with_keyset`、`allow_override`；`:274` 的 `define` 解析 schema 和 tag。
2. `torch/_library/custom_ops.py:70` — `custom_op`；`:239` 推断 schema；`:701` 注册 autograd；`:814` 建 schema 并注册；`:845`/`:862` 注册 Fake/Autograd 壳。
3. `torch/library.py:1189` — `register_fake`；`:1362` — `register_autograd`；`:1838` — `opcheck` 串联 schema/autograd/fake/AOT 检查；`torch/_library/autograd.py:45`/`:150` 生成 backward 并给出缺公式错误。
4. `aten/src/ATen/core/dispatch/Dispatcher.cpp:151` — `findSchemaOrThrow`；`aten/src/ATen/core/dispatch/OperatorEntry.h:174` — `lookup`；`c10/core/DispatchKeySet.h:167`/`:430` — keyset 与最高优先级键。
5. `torch/library.h:533` — C++ `Library`；`:598`/`:681` — `def`/`impl`；`:957`/`:1039` — `TORCH_LIBRARY`/`TORCH_LIBRARY_IMPL`。
6. `torch/utils/cpp_extension.py:644` — 编译器 ABI 检查；`torch/csrc/stable/library.h:359` — 稳定 ABI 注册宏。

## 8.11 Review / 贡献视角

**改动该放哪一层？**

- 要新增 PyTorch 核心算子：先在 `aten/src/ATen/native/native_functions.yaml` 定义 schema、dispatch、structured 关系，再在 `aten/src/ATen/native/...` 写 meta/kernel，并在 `tools/autograd/derivatives.yaml` 补导数；最后加 OpInfo/生成测试。不要用 Python `custom_op` 冒充核心算子。
- 要修复某个 backend 的 kernel：优先改对应 `dispatch` 映射与 kernel，不改变 schema 和默认 semantic。
- 要做第三方算子：优先 `torch.library.custom_op` + `register_fake` + `register_autograd` + `opcheck`；只有性能或 C++ 集成需要时才引入扩展。

**Reviewer 会问什么？**

- schema 是否把可变参数标成 `Tensor(a!)`？别名与 `mutates_args` 是否真实？是否影响 `torch.export`、functionalization 或 BC？
- 有没有 `Fake`/`Meta` 实现？数据依赖形状是否用了 `new_dynamic_size()`？是否访问真实数据？
- `AutogradCPU`/`AutogradOther` 是真实公式还是 fallback？零点、负数、空 Tensor、broadcast、非连续输入是否有测试？
- 扩展是否锁定匹配的 PyTorch 版本/ABI？测试是否覆盖“缺注册会失败”的负例，并在 `requires_grad=True` 上跑 `opcheck`？

**可执行的验证组合**：`python -m pytest <你的测试文件> -q`；在源码构建环境中追加 `python -m pytest test/test_library.py test/test_custom_ops.py -q` 与 `python -m lintrunner <changed-files>`。本章本机实跑了 `opcheck` 与 C++ 扩展小实验，上游测试与 lint 标为 `guided`。

## 8.12 踩雷集锦

- **错误直觉**：`Library.impl("foo", fn, "CPU")` 注册成功，所以 autograd 也能用。  
  **正确认识**：没有 Autograd kernel 时，`AutogradCPU` 可能是 fallback；内部实现碰巧由可微 aten 操作组成时会“看起来对”，但这是被警告的行为，不是契约。显式 `register_autograd` 或明确不可微 fallthrough。

- **错误直觉**：`custom_op` 会自动处理 `torch.compile`，不需要 FakeTensor。  
  **正确认识**：`custom_op` 只定义 op 和 autograd/ADInplaceOrView 壳；`register_fake` 缺失时 FakeTensor/export/compile 会报 `There was no fake impl registered`。

- **错误直觉**：FakeTensor 实现可以直接用 `x.numpy()` 或读值决定 shape。  
  **正确认识**：FakeTensor 没有 storage；只能使用元数据与 PyTorch 抽象操作。数据依赖形状用 `torch.library.get_ctx().new_dynamic_size()`。

- **错误直觉**：`TorchDispatchMode` 看到 `maint.scale_relu.default` 就说明内部实现也会被追踪；C++ 扩展在 2.16 wheel 下编译通过，就能直接加载到 2.17。  
  **正确认识**：模式默认只拦截最外层 op，内部 `aten` 调用在 redispatch 时弹出模式；普通 `TORCH_LIBRARY` 走完整 C++ ABI，编译器、libstdc++、Python ABI、PyTorch 版本都要匹配，跨版本稳定需评估 `torch::stable`。

## 8.13 进阶层

1. **学习型算子 vs 业务算子**：业务算子可保持不透明边界；若希望编译器分解，应注册 composite/decomposition，而不是把算子当原子 op。`opcheck` 的 `test_aot_dispatch_dynamic` 只检查 eager/compile 一致性，提交前还要在 `torch.export.export` 中确认 schema、functionalization 和 fake 路径。
2. **自定义设备与 ABI 迁移**：`device_types`、`BackendSelect`、`Autocast`、`Fake` 要按 Ch 06 的 keyset 顺序逐项确认；跨版本发行前阅读 `torch/csrc/stable/library.h:359`、`torch/csrc/stable/tensor_struct.h:24` 与 `aten/src/ATen/core/TensorBase.h:11` 的稳定 ABI 边界，不要未经测试把 `TORCH_LIBRARY` 当作稳定 ABI。

## 动手练习

1. 把本章 `scale_relu` 改成支持 `alpha` 为 keyword-only 参数，重新生成 schema，确认 `torch.ops.maint.scale_relu.default._schema` 中的 `*` 出现在正确位置。
2. 故意删掉 `register_fake`，运行 `torch.library.opcheck`，记录 `test_faketensor` 与 `test_aot_dispatch_dynamic` 的失败信息；再恢复它。
3. 给算子增加一个数据依赖形状的变体（例如返回输入中非零元素的位置），用 `new_dynamic_size()` 写 Fake 实现，并解释为什么不能直接 `nonzero.size()`。
4. 把 C++ 小实验的 `double` 改成 `scale_relu`，再给 `AutogradCPU` 写一个手写 kernel；对比 `_dispatch_dump_table` 中 `CPU` 与 `AutogradCPU` 的来源。

## 本章重点整理

- schema 是算子契约，`mutates_args`/alias 标注必须和实现一致。
- `Library.impl` 只注册一个 dispatch key；`custom_op` 管定义与 autograd 壳，但 Fake 和公式仍要显式提供。
- `_dispatch_dump_table` 看注册表；`TorchDispatchMode` 看运行时拦截；二者回答不同问题。
- `register_fake` 只能使用元数据；`register_autograd` 的 forward/backward/setup_context 必须可追踪。
- `opcheck` 检查注册契约，`gradcheck` 检查数学正确性，两者都要有。
- 普通 `TORCH_LIBRARY` 依赖完整 C++ ABI；源码构建与 wheel 的版本差异必须在证据里说清楚。

## 自我检核

- [ ] 能解释为什么 `Library.impl` 的 CPU kernel 在 `_dispatch_dump_table` 中仍显示 `AutogradCPU` fallback。
- [ ] 能写出一个带 `register_fake`、`register_autograd` 与 `opcheck` 的 CPU `custom_op`。
- [ ] 能说出 `TorchDispatchMode` 为什么默认看不到自定义算子内部的 ATen 调用。
- [ ] 能指出普通 `TORCH_LIBRARY` 与 `torch::stable` 的 ABI 边界差异。
- [ ] 能列出至少三项 reviewer 会要求的负例或边界测试。

## 延伸阅读

- **PyTorch Docs — Custom Operators Landing Page**（https://pytorch.org/tutorials/advanced/custom_ops_landing_page.html）与 **`torch.library` API**（https://pytorch.org/docs/stable/library.html）：前者给从 `custom_op` 到 FakeTensor/autograd/compile 的路线，后者查 `Library`、`register_fake`、`register_autograd`、`opcheck` 的参数与限制；对照本章 `scale_relu` 的三段注册。
- **本地 `torch/library.py:213`**：`Library` 的三种 kind、`impl` 的 `with_keyset` 与 `allow_override`，以及 `opcheck` 的四个默认检查项。读源码比只看教程更容易理解错误信息。
- **本地 `torch/library.h:533` 与 Edward Yang — Let's talk about the PyTorch dispatcher**（http://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/）：前者给 C++ `Library`/宏展开，后者解释 dispatch key、alias key 与 fallback 的历史设计；配合本章 C++ 实验阅读。

→ 下一站：[练习 B：追踪并注册一个算子](./practice-b-trace-and-register-an-operator.md)
