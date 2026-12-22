# Ch 23 — 自定义算子：torch.library、register_fake、扩展与 Triton 集成

> **目标**：能把一个 Python/C++/Triton 实现注册成 PyTorch 可识别的算子：用 `torch.library.custom_op` 声明 schema 与 eager 实现，用 `register_fake` 描述元数据，用 `register_autograd` 提供反向公式，用 `opcheck` 和 `gradcheck` 分别验证“注册自洽”与“数学正确”，并让它在 `torch.compile`/`torch.export` 中以稳定节点出现。
>
> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`，Linux x86_64，无 GPU；`torch.version.cuda is None`，`triton` 未安装（`importlib.util.find_spec("triton") is None`），有 `g++ 15.2.0`。`custom_op`、`register_fake`、`register_autograd`、`opcheck` 与最小 CPU C++ 扩展均在本机实测；CUDA 扩展、`torch.library.triton_op` 与 `@triton.jit` 标 `guided`，不伪造输出。

## 为什么需要这个？

当实现离开“PyTorch 组合算子”的舒适区，就会遇到一类共同问题：

- **性能 kernel**：手写 CUDA/Triton/C++ kernel 想被 `torch.compile`、`torch.export` 和 autograd 接受，但又不想让编译器去猜内部行为。
- **第三方库/自定义层**：融合算子（如 RMSNorm、fused scale+relu、custom attention）需要在 Dispatcher 里有稳定名字、schema 和设备实现。
- **编译边界**：`torch.compile` 默认会继续追进 Python 函数体；对已验证过的 kernel、外部库或带副作用的函数，需要把它标记成**不透明节点**，让编译器把它当算子调用。

在 `torch.library` 之前，常用 `torch.autograd.Function` 解决 autograd，用 TorchScript `@torch.jit.script`/`torch.ops` 暴露算子；它们在 autograd 或脚本化场景可用，但与 Dynamo/`torch.export` 的边界、schema 校验、fake 推导和 `opcheck` 并不统一。`torch.library` 把契约拆成四件事：**schema**（名字、类型、`mutates_args`）、**eager 实现**、**fake 实现**（不读数据的元数据推导）、**autograd 公式**（反向与前向保存）。缺任何一块，都会在某个子系统里报错：返回张量的 functional op 缺 fake，`torch.compile`/`torch.export` 无法追踪；缺 autograd，反向断掉；`mutates_args` 声明错，schema 检查失败。

## 先建立直觉

把 custom op 想成 Dispatcher 表里的一个格子，周围挂着几个实现：

```
torch.ops.mylib.scale_relu(x, 2.0)
          │
          ▼
┌───────────────────────────────────────┐
│ Dispatcher entry                      │
│  schema: (Tensor x, float scale)      │
│          -> Tensor; mutates_args=()   │
└───────┬───────────────┬───────────────┘
        │               │
   eager 调用        compile/export 追踪
        │               │
        ▼               ▼
┌──────────────┐  ┌─────────────────────┐
│ eager impl   │  │ FakeTensor impl     │ 只看元数据：shape/stride/dtype
│ torch ops    │  │ (register_fake)     │
└──────┬───────┘  └─────────────────────┘
       │
       ▼
┌───────────────────────────────────────┐
│ Autograd formula (register_autograd)  │
│  setup_context 保存张量/标量           │
│  backward 返回每个输入的梯度           │
└───────────────────────────────────────┘
```

对 `torch.compile` 来说，`custom_op` 是**不透明**的：Dynamo 不追进 Python 实现，而是生成一个 `call_function` 节点调用该算子；所以对返回张量的 functional `custom_op`，必须给 fake，让编译期知道输出元数据。对 autograd 来说，前向能产生 `grad_fn`，但反向公式必须显式注册；不注册时前向仍能跑，反向才报错。对 Dispatcher 来说，`namespace::name` 是全局键，`opcheck` 会用真实张量验证实现有没有违反 schema 契约。

> 如果你对 Dispatcher key、schema 和 `torch.ops` 还不熟，先回看 [Ch 02 — Dispatcher 与算子注册](./02-dispatcher-and-operator-registration.md)；如果你对 autograd `Function` 的 `setup_context`/`backward` 语义不熟，回看 [Ch 10 — hooks、高阶梯度与自定义 Function](./10-hooks-higher-order-and-function.md)。

## custom_op：schema 与 eager 实现

`torch.library.custom_op(name, mutates_args=...)` 根据类型注解推导 schema，生成 `CustomOpDef`，并把函数注册为 `CompositeExplicitAutograd` 实现；类型注解必须写全。完整脚本在 [`code/23_01_custom_op_basics.py`](./code/23_01_custom_op_basics.py)。

```python
import torch
from torch import Tensor

@torch.library.custom_op("pytorch_course_ch23::scale_relu", mutates_args=())
def scale_relu(x: Tensor, scale: float) -> Tensor:
    return torch.relu(x * scale)

print("schema:", torch.ops.pytorch_course_ch23.scale_relu.default._schema)
x = torch.randn(4, 5)
y = scale_relu(x, 2.0)
print("eager forward close:", torch.allclose(y, torch.relu(x * 2.0)))
```

实测输出：

```text
schema: pytorch_course_ch23::scale_relu(Tensor x, float scale) -> Tensor
eager forward close: True
```

命名建议用项目名做 namespace（例如 `pytorch_course_ch23::`），避免与内置或第三方算子冲突。`mutates_args=()` 表示不修改任何输入；若算子原地改某个参数，必须写成 `mutates_args=("x",)`，否则 `opcheck` 的 `test_schema` 会报 `Argument x is not defined as mutable but was mutated`。

`torch._C._dispatch_dump` 能列出该 schema 在 Dispatcher 中的注册项（脚本输出，路径前缀省略）：

```text
name: pytorch_course_ch23::scale_relu
schema: pytorch_course_ch23::scale_relu(Tensor x, float scale) -> Tensor
debug: registered at <site-packages>/torch/_library/custom_ops.py:1134
alias analysis kind: FROM_SCHEMA
Meta: registered at <site-packages>/torch/_library/custom_ops.py:1134 :: (none) [ boxed ]
Autograd[alias]: registered at <site-packages>/torch/_library/custom_ops.py:1134 :: (none) [ boxed ]
```

不要把这段 dump 当成“fake 与 autograd 都已补齐”的证明。`custom_op` 在注册时就会先挂上 `Meta`（fake/meta 槽位）与 `Autograd`（反向槽位）的占位包装：未调用 `register_fake` 时，`Meta` 路径实测会抛 `There was no fake impl registered ...`；未调用 `register_autograd` 时，前向仍能跑，反向才抛 `Trying to backward ... but no autograd formula was registered`。`FROM_SCHEMA` 表示别名信息来自 schema 声明，而不是实现内部推断。因此 dump 适合确认算子名、schema、别名分析与注册位置；fake 和 autograd 是否真正可用，仍以 `opcheck`、`torch.compile` 与真实反向为准。

## register_fake：只推导元数据，不碰数据

FakeTensor 是“有 shape/stride/dtype/device、没有 storage”的张量。`register_fake` 的函数只在元数据上运行，不能读数值、调 `.item()` 或访问 `data_ptr()`；它返回的元数据必须与真实实现**完全一致**（shape、stride、dtype、device）。

```python
import torch
from torch import Tensor

@torch.library.custom_op("pytorch_course_ch23::scale_relu", mutates_args=())
def scale_relu(x: Tensor, scale: float) -> Tensor:
    return torch.relu(x * scale)

@scale_relu.register_fake
def _scale_relu_fake(x, scale):
    return torch.empty_like(x)

x = torch.randn(4, 5)
xt = torch.randn(3, 4).t()
print("eager forward close:", torch.allclose(scale_relu(x, 2.0), torch.relu(x * 2.0)))
print("non-contiguous strides:", xt.stride(), "is_contiguous:", xt.is_contiguous())
print("opcheck non-contiguous:", torch.library.opcheck(scale_relu, (xt, 2.0)))
```

实测输出：

```text
eager forward close: True
non-contiguous strides: (1, 4) is_contiguous: False
opcheck non-contiguous: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

这里实现 `torch.relu(x * scale)` 对非连续输入保留布局，`torch.empty_like(x)` 也保留布局，两者一致。反过来，如果实现先做 `x.contiguous()`，输出 stride 变成 `(3, 1)`，而 fake 仍写 `empty_like(x)`（`(1, 4)`），`opcheck` 会报真实的 stride mismatch（来自 [`code/23_02_custom_op_errors.py`](./code/23_02_custom_op_errors.py)）：

```text
bad_stride input strides: (1, 4) eager output strides: (3, 1)
[bad_stride] opcheck failures: {'test_faketensor': 'When comparing the output of pytorch_course_ch23_err.bad_stride.default on FakeTensor and concrete Tensors, found mismatched tensor metadata: Stride mismatch! Strides are (3, 1) and (1, 4) (mismatched at 0)!'}
```

所以 fake 要么精确镜像实现的布局（如 `torch.empty_like(x.contiguous())`），要么让实现与 fake 共用同一套元数据表达式。若输出 shape 依赖数据（如 `nonzero` 的行数），faketensor 无法从输入元数据算出；官方文档使用 `torch.library.get_ctx().new_dynamic_size()` 创建符号维度，本章的 `scale_relu` 是静态形状，未展开该例，需要时按 [`torch.library.register_fake` 文档](https://docs.pytorch.org/docs/2.16/library.html#torch.library.register_fake) 的 data-dependent 示例处理。

## register_autograd：保存前向信息，写反向公式

`register_autograd(backward, setup_context=...)` 的语义与 `torch.autograd.Function` 一致：`setup_context(ctx, inputs, output)` 在前向时把反向需要的张量/标量存到 `ctx`（张量用 `save_for_backward`）；`backward(ctx, *grads)` 接收每个输出的梯度，返回每个输入的梯度（非张量用 `None`）。对 `relu(x * scale)`：

```python
import torch
from torch import Tensor

@torch.library.custom_op("pytorch_course_ch23::scale_relu", mutates_args=())
def scale_relu(x: Tensor, scale: float) -> Tensor:
    return torch.relu(x * scale)

def _setup_context(ctx, inputs, output):
    x, scale = inputs
    ctx.save_for_backward(x)
    ctx.scale = scale

def _backward(ctx, grad):
    (x,) = ctx.saved_tensors
    return grad * ((x * ctx.scale) > 0) * ctx.scale, None

scale_relu.register_autograd(_backward, setup_context=_setup_context)

x = torch.randn(4, 5, requires_grad=True)
y = scale_relu(x, 2.0)
g = torch.autograd.grad(y.sum(), x)[0]
g_ref = torch.autograd.grad(torch.relu(x * 2.0).sum(), x)[0]
print("grad_fn:", type(y.grad_fn).__name__)
print("grad close:", torch.allclose(g, g_ref))

x64 = torch.tensor([[-2.0, -0.5, 0.5, 1.0], [0.25, -1.5, 2.0, -0.75]],
                   dtype=torch.float64, requires_grad=True)
print("gradcheck (float64):", torch.autograd.gradcheck(lambda t: scale_relu(t, 2.0), (x64,)))
```

实测输出：

```text
grad_fn: GeneratedBackwardFor_pytorch_course_ch23_scale_relu_defaultBackward
grad close: True
gradcheck (float64): True
```

两个容易忽略的点：

- **反向输入梯度的 stride 不保证与 forward 输出一致**（文档明确警告）。若反向公式要调用假设连续布局的底层 kernel，先对 `grad` 调 `.contiguous()`；用 PyTorch 组合算子写公式（本例）时由算子自己处理 stride。
- **公式本身必须可被追踪**：`backward` 里不要读 `data_ptr`、不要依赖可变全局状态；需要不透明逻辑时，再包一层 `custom_op`。`opcheck` 检查注册契约以及 compile/eager 的行为一致性，**不检查公式是否等于数学导数**；数学正确性要用 `gradcheck`（`float64`，避开 ReLU 在 0 处的不可导点）或解析参考对照。`float32` 下 `gradcheck` 会发“not double precision”警告并可能因有限差分误差失败。

## opcheck：注册契约的自动体检

`torch.library.opcheck(op, args, kwargs=None, test_utils=..., raise_exception=True)` 默认检查四项：

| 测试 | 检查什么 | 常见失败 |
|---|---|---|
| `test_schema` | 实现是否遵守 schema 的 mutability/别名声明 | 声明 `mutates_args=()` 但原地修改输入 |
| `test_autograd_registration` | autograd 是否按受支持方式注册 | 手改 Autograd key、非函数式算子 |
| `test_faketensor` | fake 与真实输出元数据（shape/stride/dtype/device）是否一致 | fake 形状或 stride 算错 |
| `test_aot_dispatch_dynamic` | AOT/compile 路径下前向与反向能否跑通 | 缺 autograd 公式、fake 不能处理动态路径 |

通过时返回四个 `'SUCCESS'`；失败时默认抛异常，也可用 `raise_exception=False` 拿字典逐项查看。下面输出来自 `23_01` 与 `23_02`（合并节选）：

```text
opcheck: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
[bad_shape] opcheck failures: {'test_faketensor': 'When comparing the output of pytorch_course_ch23_err.bad_shape.default on FakeTensor and concrete Tensors, found mismatched tensor metadata: Shapes torch.Size([4, 5]) and torch.Size([4]) are not equal!'}
[noautograd] opcheck failures: {'test_aot_dispatch_dynamic': 'Trying to backward through pytorch_course_ch23_err.noautograd.default but no autograd formula was registered. Please use register_autograd to add one.'}
[bad_mutate] opcheck failures: {'test_schema': 'Argument t is not defined as mutable but was mutated'}
```

注意第二条：`test_autograd_registration` 仍可能是 `SUCCESS`，失败落在 `test_aot_dispatch_dynamic`——因为测试确实运行了反向，才发现缺公式。`opcheck` 应多跑几组有代表性的输入：需要梯度的输入、非连续输入、零尺寸/边界形状、目标 dtype/device。

## 底层机制：FakeTensor、Autograd 与 compile 看到的 custom op

Dynamo 追到 `custom_op` 调用时，不会进入 Python 函数体，而是生成一个调用 `torch.ops.<ns>.<name>.default` 的 FX 节点。编译期需要输出元数据，所以调用 fake；需要反向时，AOTAutograd 在图上查找注册的 autograd 公式。完整脚本见 `23_01_custom_op_basics.py`，下面是自包含的最小验证：

```python
import torch
from torch import Tensor

@torch.library.custom_op("pytorch_course_ch23::scale_relu", mutates_args=())
def scale_relu(x: Tensor, scale: float) -> Tensor:
    return torch.relu(x * scale)

@scale_relu.register_fake
def _scale_relu_fake(x, scale):
    return torch.empty_like(x)

def _setup_context(ctx, inputs, output):
    x, scale = inputs
    ctx.save_for_backward(x)
    ctx.scale = scale

def _backward(ctx, grad):
    (x,) = ctx.saved_tensors
    return grad * ((x * ctx.scale) > 0) * ctx.scale, None

scale_relu.register_autograd(_backward, setup_context=_setup_context)

x = torch.randn(4, 5, requires_grad=True)
compiled = torch.compile(lambda t: scale_relu(t, 2.0) + 1.0, fullgraph=True)
y = compiled(x)
y.sum().backward()
print("forward close:", torch.allclose(y, torch.relu(x.detach() * 2.0) + 1.0))
print("backward grad close:", torch.allclose(x.grad, (x.detach() * 2.0 > 0) * 2.0))
```

实测输出：

```text
forward close: True
backward grad close: True
```

`23_01` 里用自定义 backend 观察到的图节点（真实输出）：

```text
[('placeholder', 'l_t_', 'L_t_'), ('call_function', 'scale_relu_default', 'pytorch_course_ch23.scale_relu.default'), ('call_function', 'add', '<built-in function add>'), ('output', 'output', 'output')]
```

custom op 是一个 `call_function` 节点，而不是被展开成 `mul`/`relu`。漏掉 fake 时，`torch.compile` 在 FakeTensor 追踪阶段失败。`23_02_custom_op_errors.py` 的真实错误（节选，略去 Hint 等行）：

```text
[nofake+compile] TorchRuntimeError: RuntimeError when making fake tensor call
    Explanation: Dynamo failed to run FX node with fake tensors: call_function pytorch_course_ch23_err.nofake.default(*(FakeTensor(..., size=(4, 5)),), **{}): got RuntimeError('There was no fake impl registered for <CustomOpDef(pytorch_course_ch23_err::nofake)>. This is necessary for torch.compile/export/fx tracing to work. Please use `nofake.register_fake` to add an fake impl.')
```

fake 形状算错时，`opcheck` 先报元数据 mismatch；直接 compile 则报 `AssertionError: wrong number of dimensions2 for op: ...`（同样来自 `23_02`）。**fake 不是可选装饰，而是编译期的形状契约**。

## 旧式 API：define / impl 与 Library

`custom_op` 是 2.x 的推荐入口；旧式 API 仍可用，适合显式写 schema、按设备 key 注册或与已有 `TORCH_LIBRARY` 代码对接（完整脚本 [`code/23_03_legacy_define_impl.py`](./code/23_03_legacy_define_impl.py)）：

```python
import torch

torch.library.define("pytorch_course_ch23_legacy::add_one", "(Tensor x) -> Tensor")
torch.library.impl("pytorch_course_ch23_legacy::add_one", "CPU", lambda x: x + 1.0)

x = torch.tensor([1.0, 2.0])
print("module API eager:", torch.ops.pytorch_course_ch23_legacy.add_one(x))

@torch.library.register_fake("pytorch_course_ch23_legacy::add_one")
def _(t):
    return torch.empty_like(t)

compiled = torch.compile(lambda t: torch.ops.pytorch_course_ch23_legacy.add_one(t) * 2.0)
print("compiled:", compiled(x))
```

实测输出：

```text
module API eager: tensor([2., 3.])
compiled: tensor([4., 6.])
```

显式调用 `register_fake` 后，`torch._C._dispatch_dump` 会显示 `CPU` 与 `Meta` 两个实现分别注册在 `torch/library.py` 的 `impl` 与 `register_fake` 路径（脚本输出节选）：

```text
CPU: registered at <site-packages>/torch/library.py:945
Meta: registered at <site-packages>/torch/library.py:1021
```

也可以用 `lib = torch.library.Library(namespace, "DEF")` 持有句柄，再 `lib.define(...)` / `lib.impl(...)`；脚本里同时演示了 `mul_two`。与 `custom_op` 的差别：`custom_op` 从类型注解推导 schema 并自动做包装、别名检查和 `mutates_args` 验证；`define/impl` 要手写 schema 字符串、按 `"CPU"`/`"CUDA"` 注册实现，旧代码迁移时常见。两者都不会自动提供 fake 或 autograd 公式；`define/impl` 需要显式 `register_fake`/`register_autograd`。重复 `torch.library.define` 同名 schema 会抛 `RuntimeError: Tried to register an operator ... with the same name and overload name multiple times`；`custom_op` 同名重定义在本机 2.16 会覆盖旧实现而不报错（`23_02` 实测 `[dup custom_op] first wrapper: tensor([2.]) second: tensor([2.])`），旧 wrapper 也调用后注册实现，命名空间和加载顺序要自己管好。

## C++ 扩展：从 load_inline 到 custom_op

本机没有 GPU 且 `torch.version.cuda is None`，但 CPU-only 扩展可以用 `torch.utils.cpp_extension.load_inline` 编译。脚本 [`code/23_04_cpp_extension.py`](./code/23_04_cpp_extension.py) 用临时 `build_directory` 测冷构建。下面是一个完整自包含版本（标量循环，只支持 `float32` CPU，不是优化 kernel）：

```python
import tempfile
import torch
from torch import Tensor
from torch.utils.cpp_extension import load_inline

cpp_src = r"""
#include <torch/extension.h>
torch::Tensor scale_relu_cpu(torch::Tensor x, double scale) {
  TORCH_CHECK(x.is_cpu(), "scale_relu_cpu expects a CPU tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "scale_relu_cpu expects float32");
  auto xc = x.contiguous();
  auto out = torch::empty_like(xc);
  const float* xp = xc.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const float s = static_cast<float>(scale);
  for (int64_t i = 0; i < xc.numel(); ++i) {
    float v = xp[i] * s;
    op[i] = v > 0.0f ? v : 0.0f;
  }
  return out;
}
"""
build_dir = tempfile.mkdtemp(prefix="pytorch_course_ch23_cpp_")
ext = load_inline(
    name="pytorch_course_ch23_scale_relu_ext",
    cpp_sources=cpp_src,
    functions=["scale_relu_cpu"],
    build_directory=build_dir,
    extra_cflags=["-O2"],
    verbose=False,
)

@torch.library.custom_op("pytorch_course_ch23::cpp_scale_relu", mutates_args=())
def cpp_scale_relu(t: Tensor, scale: float) -> Tensor:
    return ext.scale_relu_cpu(t, scale)

@cpp_scale_relu.register_fake
def _(t, scale):
    return torch.empty_like(t.contiguous())

x = torch.tensor([-2.0, 0.0, 1.0, 4.0])
print("cpp eager:", ext.scale_relu_cpu(x, 2.0))
print("opcheck:", torch.library.opcheck(cpp_scale_relu, (x, 2.0)))
print("opcheck non-contiguous:", torch.library.opcheck(cpp_scale_relu, (torch.randn(3, 4).t(), 2.0)))
```

实测输出（冷构建约 18–20 s，随负载/ccache 与缓存状态变化）：

```text
cpp eager: tensor([0., 0., 2., 8.])
opcheck: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
opcheck non-contiguous: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

`23_04_cpp_extension.py` 还注册了 autograd 公式并跑 `torch.compile(..., fullgraph=True)`：

```text
compiled out: tensor([0., 0., 2., 8.], grad_fn=<CompiledFunctionBackward>)
compiled grad: tensor([0., 0., 2., 2.])
```

注意 fake 写的是 `torch.empty_like(t.contiguous())`，因为 C++ 实现先 `contiguous()` 再分配输出；若写 `empty_like(t)`，非连续输入会触发 stride mismatch。要把扩展做成 PyTorch 内置风格算子，C++ 侧通常用 `TORCH_LIBRARY` + `TORCH_LIBRARY_IMPL` 注册到 Dispatcher；本机未展开该路径，写法见 [C++ extension 文档](https://docs.pytorch.org/docs/2.16/cpp_extension.html) 与 [cpp_extension 教程](https://docs.pytorch.org/tutorials/advanced/cpp_extension.html)。CUDA 扩展需要 CUDA 版 torch 与 CUDA 工具链（本例 `torch.version.cuda is None`），标 `guided`。

## Triton 集成（guided）

`torch.library.triton_op` 在 2.16 存在（本机实测 `hasattr(torch.library, "triton_op") == True`，签名 `triton_op(name, fn=None, /, *, mutates_args, schema=None)`），但 `triton` 未安装且无 GPU。下面按源码 docstring（`torch/_library/triton.py`）整理，**未在本机运行**：

```python
# guided：本机未安装 triton / 无 GPU，未实测，不提供运行输出
import torch
import triton
from triton import language as tl
from torch.library import triton_op, wrap_triton

@triton.jit
def add_kernel(in_ptr0, in_ptr1, out_ptr, n_elements, BLOCK_SIZE: "tl.constexpr"):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(in_ptr0 + offsets, mask=mask)
    y = tl.load(in_ptr1 + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)

@triton_op("mylib::add", mutates_args={})
def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    wrap_triton(add_kernel)[grid](x, y, output, n_elements, 16)
    return output
```

要点（依据 `torch/_library/triton.py` 的 `triton_op` docstring）：`custom_op` 对 `torch.compile`/`torch.export` 不透明，而 `triton_op` 让实现里的 Triton kernel（必须经 `wrap_triton` 调用）对被追踪子系统可见；若不需要算子像内置算子那样参与 Dispatcher/子类/`TorchDispatchMode`，文档建议直接用 Triton kernel，不必额外包一层。kernel 的 grid、constexpr、mask 与 IR 编译细节属于 [`compilers/triton_source_deep_dive`](../../compilers/triton_source_deep_dive/README.md)；接入示例见 [torch.library docs 的 triton_op 小节](https://docs.pytorch.org/docs/2.16/library.html#torch.library.triton_op)。

## 对比与取舍

| 方式 | schema / Dispatcher | fake 推导 | autograd | compile/export 可见性 | 适用场景 |
|---|---|---|---|---|---|
| 普通 Python 函数 + torch ops | 否 | 不需要（可追踪内部） | 自动 | 可追踪内部 | 可直接组合的算子 |
| `torch.autograd.Function` | 否 | 不直接提供 | 手写 `forward/backward` | Dynamo 可追踪，边界不如 custom op 明确 | 自定义反向、教学 autograd |
| `custom_op` + fake + autograd | 是 | 显式 `register_fake` | 显式 `register_autograd` | 不透明 `call_function` 节点 | 融合算子、外部库、C++/CUDA kernel 封装 |
| `define`/`impl`（旧式） | 是 | 显式 `register_fake` | 显式 `register_autograd` | 需 fake；兼容旧代码 | 已有 schema/设备分派代码 |
| `triton_op`（guided） | 是 | 包装路径处理 | 按文档注册 | 让 Triton kernel 对追踪可见 | GPU Triton kernel 作为算子 |
| `cpp_extension` 直接 pybind | 否（除非另外注册） | 无 | 无 | 不能作为稳定节点 | 原型扩展；上编译需包 custom op |

## 踩雷集锦

1. **没有 fake 就上 compile**：eager 能跑不代表 compile 能跑；`torch.compile` 在 FakeTensor 阶段报 `There was no fake impl registered for ...`（真实错误见 `23_02`）。
2. **fake 只算 shape，漏了 stride/dtype/device**：实现先 `contiguous()`、fake 返回 `empty_like(x)` 时，`test_faketensor` 报 stride mismatch（真实输出 (3,1) 与预测 (1,4) 不一致）。
3. **忘记 `register_autograd`**：前向正常、`requires_grad=True` 成立，但 `.backward()` 报 `Trying to backward through ... but no autograd formula was registered`；`test_autograd_registration` 仍可能 SUCCESS，失败在 `test_aot_dispatch_dynamic`。
4. **`mutates_args` 写错**：原地改输入却声明 `mutates_args=()`，`opcheck` 报 `Argument ... is not defined as mutable but was mutated`；声明可变但返回输入本身还会触发“输出不得别名输入”的运行时错误（需 `clone()`）。
5. **重复注册同名 schema**：`torch.library.define` 同名重复直接抛 `RuntimeError`；`custom_op` 同名在本机 2.16 会覆盖旧实现而不报错，两个模块容易互相踩实现，namespace 要固定且唯一。
6. **把 `opcheck` 通过当成数学正确**：它验证 schema/fake/注册与 AOT 动态路径下的行为一致性；梯度数值正确性要用 `gradcheck`（double）或与参考实现 `assert_close` 对照。反过来 `gradcheck` 通过也不代表 fake 正确。
7. **在 `site-packages` 里改生成的注册代码**：算子注册应放自己的模块/扩展，用 `torch.library` 或 `TORCH_LIBRARY`；直接改安装目录不可复现，升级或 CI 会丢失。
8. **C++ kernel 的 dtype/布局假设没进 fake 或检查**：本例 C++ 只接受 `float32` CPU；若扩展支持其他 dtype 或非连续输入，必须有 `TORCH_CHECK` 与匹配的 fake，否则错误会延迟或变成 metadata mismatch。

## 进阶：再往深一层

- **`opcheck` 覆盖真实输入**：至少包含 `requires_grad=True`、非连续张量、边界形状与目标 dtype/device；每个组合都跑 `torch.library.opcheck(op, args)`。
- **`mutates_args` 与 functionalization**：`mutates_args=("x",)` 会参与函数化/别名分析；只读并返回新张量时保持 `mutates_args=()`。需要原地 op 时按 `torch.library.custom_op` 文档处理 out/inplace 变体。
- **与 `torch.export` 的衔接**：export 会把 custom op 保留为图中节点，要求 fake 能推导输出元数据；导出流程与运行时约束见 Ch 27。
- **C++ 标准注册**：真实扩展通常在 C++ 用 `TORCH_LIBRARY(ns, m)` 定义 schema、`TORCH_LIBRARY_IMPL(ns, CPU, m)` 注册实现；本机 `load_inline` 先用 pybind 暴露函数，再在 Python 层包 `custom_op`，适合快速实验。
- **Dispatcher 视角**：`torch._C._dispatch_dump("ns::op")` 能看到 Meta/Autograd/CPU/CompositeExplicitAutograd 等注册槽位（有槽位不代表公式已填好，仍需 `opcheck` 验证），与 [Ch 02](./02-dispatcher-and-operator-registration.md) 的 key 表对照可判断某个子系统为何没走到你的实现。
- **Triton 路径**：GPU 上先独立验证 `@triton.jit`，再用 `wrap_triton` + `torch.library.triton_op` 接入；Triton 编译器的 AST/TTIR/TTGIR/LLVM 流程见 [`compilers/triton_source_deep_dive`](../../compilers/triton_source_deep_dive/README.md)。

## 动手练习

1. 把 `scale_relu` 改成 `rms_norm(x, eps)`：先写纯 PyTorch 参考实现，再用 `custom_op` + `register_fake`（输出 shape 与输入相同）+ `register_autograd` 实现；用 `opcheck` 和 `gradcheck` 验证。
2. 故意把 `register_fake` 的返回改成 `torch.empty(x.shape[:-1])`，观察 `opcheck` 哪个测试失败、报什么错；改回后确认通过。
3. 写一个 `mutates_args=("x",)` 的原地 `scale_relu_`，用 `opcheck` 确认 schema 测试通过；再对比 `mutates_args=()` 时的报错。
4. 在 `torch.compile(..., fullgraph=True)` 下调用 custom op，用自定义 backend 打印图节点，确认它是不透明 `call_function`；对比普通 Python 函数的 `mul`/`relu` 节点。
5. 若有 GPU：按 `torch.library.triton_op` 文档把 `add` kernel 跑通并与 `x + y` 对照；没有 GPU 时阅读 Triton 课程中 `@triton.jit` → TTIR 的入门章，写下 `BLOCK_SIZE` 与 grid 的对应关系。

## 本章重点整理

- `torch.library.custom_op` 从类型注解推导 schema，生成 `CustomOpDef`；`mutates_args` 必须准确描述输入是否被修改。
- `register_fake` 只推导元数据，必须匹配真实输出的 shape、stride、dtype、device；缺 fake 时 `torch.compile` 在 FakeTensor 阶段失败。
- `register_autograd` 用 `setup_context` 保存前向信息、`backward` 返回输入梯度（非张量为 `None`）；未注册时前向可用、反向报错。
- `opcheck` 验证 schema、autograd 注册、faketensor 与 AOT dispatch dynamic 四项；数学正确性用 `gradcheck`（double）或参考实现对照。
- 在 `torch.compile` 中，custom op 是不透明 `call_function` 节点；`fullgraph=True` 下前向与反向都依赖 fake 与 autograd 公式。
- 旧式 `torch.library.define`/`impl` 或 `Library("DEF")` 仍可用，需显式写 schema、按设备 key 注册，并补 fake/autograd。
- CPU C++ 扩展可用 `torch.utils.cpp_extension.load_inline` 实测构建；包成 `custom_op` 后同样需要 fake（匹配 stride）与 autograd。
- `torch.library.triton_op` 在 2.16 存在，但本机无 Triton/GPU，属 guided；Triton kernel 与 `wrap_triton` 用法见官方文档与 Triton 课程。

## 自我检核

- [ ] 不看笔记，画出 custom op 在 eager、autograd、`torch.compile` 三条路径上分别走哪几个注册项（eager impl / fake / autograd）。
- [ ] 能解释为什么 `opcheck` 的 `test_autograd_registration` 可能通过而 `test_aot_dispatch_dynamic` 失败。
- [ ] 给一个输出 stride 与输入不同的算子写 fake，并说明 `test_faketensor` 会检查哪些元数据。
- [ ] 说清 `setup_context` 与 `backward` 的职责，以及为什么反向里不要把 `grad` 的 stride 当连续。
- [ ] 比较 `custom_op`、`torch.autograd.Function`、C++ `TORCH_LIBRARY` 与 `torch.library.triton_op` 的适用边界。
- [ ] 解释为什么 `mutates_args` 声明错误会在 `test_schema` 暴露，而输出别名输入会在运行时被拒绝。
- [ ] 复述 `torch.library.custom_op` 从类型注解到 schema 的基本过程，并指出需要显式注册的两个可选能力（fake 与 autograd）。

## 延伸阅读

- **[torch.library — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/library.html)**
  - **读哪里**：`custom_op`、`register_fake`、`register_autograd`、`opcheck` 与 `triton_op` 的 API 说明和示例。
  - **能学到什么 / 关联**：本章所有注册 API 的权威定义；对照 `opcheck` 四项测试、`mutates_args` 与 data-dependent fake 的官方示例。

- **[Custom Operators — PyTorch 2.16 notes](https://docs.pytorch.org/docs/2.16/notes/custom_operators.html)**
  - **读哪里**：为什么需要 custom op、Python/C++/Triton 三种定义方式、fake/autograd 注册与 export 约束。
  - **能学到什么 / 关联**：把本章的 `scale_relu` 与官方流程对齐；补上 out 变体、别名分析与 `torch.export` 的注意点。

- **[Extending PyTorch — PyTorch 2.16 notes](https://docs.pytorch.org/docs/2.16/notes/extending.html)**
  - **读哪里**：`torch.autograd.Function` 的扩展方式、与 `torch.library` 的关系、C++/Python 扩展入口。
  - **能学到什么 / 关联**：理解本章为什么没有把 `autograd.Function` 当作唯一答案，以及旧式/新式自定义反向的差异。

- **[Custom Operators Landing Page — PyTorch Tutorials](https://docs.pytorch.org/tutorials/advanced/custom_ops_landing_page.html)**
  - **读哪里**：custom op 的选型决策树、Python→C++/CUDA/Triton 路线图、`torch.compile`/`torch.export` 集成检查表。
  - **能学到什么 / 关联**：动手前判断“是否真的需要注册成算子”，配合本章对比表与 `opcheck` 清单使用。

- **[torch.utils.cpp_extension — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/cpp_extension.html)** 与 **[Custom C++ and CUDA Operators — Tutorial](https://docs.pytorch.org/tutorials/advanced/cpp_extension.html)**
  - **读哪里**：`load_inline`、`load`、`CppExtension`/`CUDAExtension` 参数；教程里的 CUDA kernel 绑定与 JIT/build 流程。
  - **能学到什么 / 关联**：`23_04` 的 `load_inline` 是最小版本；教程补上正式构建、CUDA 扩展与 `TORCH_LIBRARY` 注册。CUDA 部分未在本机实测（`torch.version.cuda is None`）。

- **[TorchInductor 深潜](../../compilers/inductor_deep_dive/README.md)** 与 **[Triton 源码深潜](../../compilers/triton_source_deep_dive/README.md)**
  - **读哪里**：Inductor 的图降级/调度/代码生成；Triton 的 `@triton.jit` 前端、TTIR/TTGIR 与 kernel 编译。
  - **能学到什么 / 关联**：custom op 与 `triton_op` 只是接入 Dispatcher/编译器边界的入口；改 kernel 生成或提升性能需要这两门课的内部视角。

下一站把本章的 custom op、数值对照与计时方法放进 Practice D：实现一个带 fake/autograd 的算子，用 `opcheck` 验证，在 `torch.compile` 下与参考实现对照，并按条件做 benchmark。

→ [练习 D — 自定义算子 + 基准测试 + torch.compile](./practice-d-custom-op-and-compile.md)
