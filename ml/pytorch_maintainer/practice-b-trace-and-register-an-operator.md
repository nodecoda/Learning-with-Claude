# 练习 B — 从 native_functions.yaml 追到自定义算子

> **目标**：完成一次“上游算子考古 + out-of-tree 注册”的完整演练。你要先把 `aten::leaky_relu` 从 `native_functions.yaml` 追踪到 structured kernel、CPU kernel 与 autograd 导数，再实现一个 CPU 可跑、可追踪、可求导、可被 `opcheck` 验证的自定义算子。
> **环境/基线**：源码 `/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80`）；运行环境 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，无 GPU）。所有输出均为本机实测；需要 CUDA/源码重建的部分明确标 `guided`。
> **前置**：[Ch 04](./04-native-functions-yaml-and-torchgen.md)、[Ch 05](./05-aten-operator-implementation-path.md)、[Ch 06](./06-dispatcher-internals.md)、[Ch 08](./08-operator-registration-and-custom-ops.md)。
> **预计时间**：90–150 分钟。

## B.1 背景与动机

假设你在维护一个内部推理/训练扩展。团队需要一个算子：

```text
输入 x 经过 leaky_relu 后，在最后一维同时保留主分支和 0.5 倍缩放分支。
```

它的名字、schema、FakeTensor、Autograd 和测试要能被 `torch.compile` / `torch.export` 识别，而不能依赖“把实现函数当黑盒直接调用”。在写自己的算子之前，维护者要求你先回答三个上游问题：

1. `aten::leaky_relu` 在 `native_functions.yaml` 中是如何声明的？为什么它自己没有 `CPU` dispatch，却能在 CPU 上运行？
2. 它的 CPU 数值实现、structured meta 函数与 autograd 导数分别落在哪些文件？
3. 你的新算子如何证明“注册前会失败、注册后通过”，以及如何让 `_dispatch_dump_table` 与 `TorchDispatchMode` 给出可审计的证据？

这道练习不是让你背 `leaky_relu` 的公式，而是让你掌握一条可复用的追踪路径：**schema → 生成规则 → structured kernel → dispatch key → 数值 kernel → autograd 公式 → 测试**。

## B.2 精确任务规格

### B.2.1 交付物

你需要提交两份可复核产物（文件名可自定，但内容必须可贴进 issue/PR）：

1. **上游追踪档案**：`aten::leaky_relu` 的 YAML 条目、`structured_delegate` 指向、meta/impl/C++ CPU kernel、autograd 导数，以及你实际抓到的 dispatch trace。
2. **自定义算子实现与测试**：一个 `torch.library.custom_op`，包含 CPU kernel、FakeTensor 实现、Autograd 公式、正常/边界/负例测试。

### B.2.2 自定义算子的契约

| 项目 | 要求 |
|---|---|
| 算子名 | `maint_practice::paired_leaky_relu` |
| schema | `(Tensor x, float negative_slope=0.01) -> Tensor` |
| 输入 `x` | CPU Tensor，`ndim >= 1`；支持浮点 dtype；不允许修改输入 |
| 输入 `negative_slope` | Python `float`，默认 `0.01` |
| 输出 | 与 `x` 同 dtype、同 device；形状为 `(*x.shape[:-1], 2 * x.shape[-1])`；先放 `leaky_relu(x)`，再放 `0.5 * leaky_relu(x)` |
| 注册 key | 数值实现只注册 `CPU`；同时注册 FakeTensor 与 Autograd |
| 可变性 | `mutates_args=()`；无 in-place、无 view |
| 错误边界 | `x.ndim == 0` 时抛出 `RuntimeError`，消息包含 `at least one dimension`；非 CPU 输入交给未注册 kernel 的调度错误 |
| 数值要求 | 前向与 `F.leaky_relu` + `torch.cat([y, 0.5*y], dim=-1)` 一致；零点按 PyTorch `leaky_relu` 语义，反向取 `negative_slope` |
| 测试要求 | 前向、解析梯度、`gradcheck`、FakeTensor 元数据、`opcheck` 四项、缺少 Fake 与缺少 Autograd 的负例、注册前后 dispatch 对比 |

### B.2.3 验收命令与预期结果

在仓库根目录创建你的测试文件后，至少运行：

```text
.scratch/pytorch-env/bin/python <your_script.py>
```

最终必须看到类似以下的真实结果（具体路径和地址可以不同）：

```text
schema: maint_practice::paired_leaky_relu(Tensor x, float negative_slope=0.01) -> Tensor
custom trace: ['maint_practice.paired_leaky_relu.default']
gradcheck: True
fake meta: (2, 3, 8) cpu torch.float32 (24, 8, 1)
opcheck: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
```

验收不是“截图看起来对”：你要能解释 `46` 行 dispatch table 中哪些是 kernel、哪些是 fallback、哪些是 autograd 壳，以及为什么 TorchDispatchMode 只看到一个 `maint_practice.paired_leaky_relu.default`。

## B.3 第一步：追踪内建 `aten::leaky_relu`

### B.3.1 从 YAML 条目开始

`aten/src/ATen/native/native_functions.yaml:12281` 定义了 out 变体：

```yaml
- func: leaky_relu.out(Tensor self, Scalar negative_slope=0.01, *, Tensor(a!) out) -> Tensor(a!)
  structured: True
  structured_inherits: TensorIteratorBase
  device_check: NoCheck   # TensorIterator
  python_module: nn
  dispatch:
    CPU, CUDA, MPS, XPU: leaky_relu_out
    QuantizedCPU: leaky_relu_out_quantized_cpu
```

紧接着 `:12290` 的常用函数式条目是：

```yaml
- func: leaky_relu(Tensor self, Scalar negative_slope=0.01) -> Tensor
  structured_delegate: leaky_relu.out
  device_check: NoCheck   # TensorIterator
  python_module: nn
  dispatch:
    QuantizedCPU: leaky_relu_quantized_cpu
  tags: [core, pointwise]
```

这里最关键的是 `structured_delegate: leaky_relu.out`。它表示：`leaky_relu` 的 CPU/CUDA/MPS/XPU 数值实现不写在它自己的 `dispatch` 里，而是委托给 `.out` 变体；`leaky_relu` 条目自己只额外声明了 `QuantizedCPU`。

同一条链上的 backward 定义在 `:12298` 与 `:12305`：

```yaml
- func: leaky_relu_backward.grad_input(Tensor grad_output, Tensor self, Scalar negative_slope, bool self_is_result, *, Tensor(a!) grad_input) -> Tensor(a!)
  structured: True
  structured_inherits: TensorIteratorBase
  python_module: nn
  dispatch:
    CPU, CUDA, MPS, XPU: leaky_relu_backward_out
...
- func: leaky_relu_backward(Tensor grad_output, Tensor self, Scalar negative_slope, bool self_is_result) -> Tensor
  structured_delegate: leaky_relu_backward.grad_input
  python_module: nn
```

### B.3.2 从 YAML 到 C++ 与 CPU kernel

把上面的 YAML 继续往下读，会得到以下源码链：

| 阶段 | 源码落点 | 作用 |
|---|---|---|
| YAML 解析 | `torchgen/gen.py:177`、`:262` | `parse_native_yaml_struct` / `parse_native_yaml` 把条目解析为 `NativeFunction` |
| 模型 | `torchgen/model.py:520` | `NativeFunction` 保存 schema、dispatch、structured 委托等 |
| structured meta | `aten/src/ATen/native/Activation.cpp:171` | `TORCH_META_FUNC(leaky_relu)` 使用 `build_unary_op` 推导形状/步长 |
| structured impl | `aten/src/ATen/native/Activation.cpp:330` | `TORCH_IMPL_FUNC(leaky_relu_out)` 调用 `leaky_relu_stub` |
| backward meta/impl | `aten/src/ATen/native/Activation.cpp:183`、`:336` | 检查 in-place 负斜率限制并调用 backward stub |
| CPU kernel | `aten/src/ATen/native/cpu/Activation.cpp:863` | `leaky_relu_kernel` 实现向量化分支 |
| CPU stub | `aten/src/ATen/native/cpu/Activation.cpp:1309` | `REGISTER_DISPATCH(leaky_relu_stub, &leaky_relu_kernel)` |
| autograd 导数 | `tools/autograd/derivatives.yaml:2228` | `leaky_relu` 的 `self` 导数调用 `leaky_relu_backward(...)` |

CPU kernel 的核心语义只有一行分支（向量化版本等价）：

```cpp
// aten/src/ATen/native/cpu/Activation.cpp:891-892
return a > scalar_t(0) ? a : a * negval;
```

注意这里是严格 `>`，所以 `a == 0` 时走 `a * negval`，即零点的导数为 `negative_slope`。这不是实现细节，而是测试必须对齐的语义边界。

### B.3.3 实测 dispatch 轨迹

先在不注册任何自定义算子的情况下，抓内建 `leaky_relu` 的动态轨迹和 dispatch table：

```python
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

class LogDispatch(TorchDispatchMode):
    def __init__(self):
        self.events = []
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.events.append(str(func))
        return func(*args, **(kwargs or {}))

x = torch.tensor([[-2.0, 0.0, 3.0]], requires_grad=True)
t = LogDispatch()
with t:
    y = F.leaky_relu(x, 0.2)
print("builtin trace:", t.events)
print("builtin grad_fn:", type(y.grad_fn).__name__)
y.sum().backward()
print("builtin grad:", x.grad)
```

实际输出：

```text
builtin trace: ['aten.leaky_relu.default']
builtin grad_fn: LeakyReluBackward0
builtin grad: tensor([[0.2000, 0.2000, 1.0000]])
```

这里的 `aten.leaky_relu.default` 是 schema 名加 overload 的默认项；`LeakyReluBackward0` 是 `tools/autograd/derivatives.yaml:2228` 生成的反向节点（生成文件在构建目录，不在源码树中）。再检查 runtime 注册：

```python
dump = torch._C._dispatch_dump_table("aten::leaky_relu")
print("lines:", len(dump.splitlines()))
for line in dump.splitlines():
    if line.startswith(("CPU:", "Meta:", "AutogradCPU:", "ADInplaceOrView:")):
        print(line)
print("CPU:", torch._C._dispatch_has_kernel_for_dispatch_key("aten::leaky_relu", "CPU"))
print("Meta:", torch._C._dispatch_has_kernel_for_dispatch_key("aten::leaky_relu", "Meta"))
```

实际输出：

```text
lines: 92
CPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCPU_2.cpp:6880 [kernel]
Meta: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_meta_registrations.py:61 [kernel]
ADInplaceOrView: fallthrough registered at /__w/pytorch/pytorch/aten/src/ATen/core/VariableFallbackKernel.cpp:103 [backend fallback]
AutogradCPU: registered at /__w/pytorch/pytorch/torch/csrc/autograd/generated/VariableType_6.cpp:9171 [autograd kernel]
CPU: True
Meta: True
```

在当前 wheel 上，`aten::relu` 表有 53 行，`aten::leaky_relu` 有 92 行；两者都包含多设备、多功能键条目，且 `CPU` 与 `Meta` 均存在。注意：当前 wheel 的 `Meta` 位置显示的是 `torch/_meta_registrations.py`，而源码树 2.17 的 structured meta 由 `TORCH_META_FUNC(leaky_relu)` 生成；这正是“源码锚点”和“wheel 注册位置”不能混为一谈的例子。

## B.4 第二步：实现自定义算子

先写最小骨架，让注册链完整但暂时不补 Fake/Autograd，观察真实失败：

```python
@torch.library.custom_op("maint_practice::paired_leaky_relu", mutates_args=(), device_types="cpu")
def paired_leaky_relu(x: torch.Tensor, negative_slope: float = 0.01) -> torch.Tensor:
    if x.dim() < 1:
        raise RuntimeError("paired_leaky_relu: x must have at least one dimension")
    y = F.leaky_relu(x, negative_slope)
    return torch.cat([y, y * 0.5], dim=-1)
```

此时 schema 会从类型注解和默认值推断为：

```text
maint_practice::paired_leaky_relu(Tensor x, float negative_slope=0.01) -> Tensor
```

为什么输出做成 `cat([y, 0.5*y], dim=-1)`，而不是简单 `x * 2`？因为输出最后一维翻倍会让“缺 FakeTensor”真正暴露：没有 Fake 实现时，FakeTensorMode 无法从输入元数据得到输出形状，必须报错；如果输出和输入同形状，框架可能走 trivial fake 路径，练习的负例就失去意义。

## B.5 第三步：补 FakeTensor 与 Autograd

### B.5.1 FakeTensor 实现

```python
@paired_leaky_relu.register_fake
def _(x, negative_slope):
    if x.dim() < 1:
        raise RuntimeError("paired_leaky_relu: x must have at least one dimension")
    return x.new_empty((*x.shape[:-1], x.shape[-1] * 2))
```

这个实现只读取 `x` 的 shape 与 dtype/device 选项，不接触数据。`new_empty` 保持 device、dtype，默认产生连续 stride；真实 kernel 的 `torch.cat` 也产生连续输出，因此 `opcheck` 的元数据比较能通过。

### B.5.2 Autograd 公式

设 `y = leaky_relu(x, s)`，输出为 `[y, 0.5*y]`。给定上游梯度 `g = [g0, g1]`：

```text
dL/dx = (g0 + 0.5 * g1) * (x > 0 ? 1 : s)
dL/ds = None（s 是 Python float，不是可微 Tensor）
```

在 `x == 0` 处，`torch.where(x > 0, 1.0, s)` 取 `s`，与 `leaky_relu_kernel` 的严格 `>` 一致。

## B.6 第四步：测试与负例

你至少需要这些断言：

1. 前向：`torch.testing.assert_close(paired_leaky_relu(x, s), torch.cat([F.leaky_relu(x, s), 0.5 * F.leaky_relu(x, s)], dim=-1))`。
2. 反向：用非均匀 `grad_output` 手算 `(left + 0.5 * right) * where(x > 0, 1, s)`，与 `x.grad` 比较。
3. `torch.autograd.gradcheck`：使用 `dtype=torch.double`、包含负数/零点/正数的输入。
4. Fake：`FakeTensorMode` 下输出 shape/dtype/device/stride 正确；`x.dim() == 0` 抛错。
5. `opcheck`：四项全部 `SUCCESS`，输入至少包含一个 `requires_grad=True` 样本。
6. 负例：未注册 Fake 时 `FakeTensorMode` 抛 `There was no fake impl registered`；未注册 Autograd 时 `.backward()` 抛 `no autograd formula was registered`。
7. dispatch：定义前 `hasattr(torch.ops.maint_practice, "paired_leaky_relu")` 为假、dump 0 行；定义后 trace 只有 `maint_practice.paired_leaky_relu.default`，`AutogradCPU` 为 `[autograd kernel]`。

### B.6.1 可落盘的契约测试

下面的测试函数假定 `paired_leaky_relu`、`register_fake` 与 `register_autograd` 已按 B.9 定义；把它们追加到同一脚本即可运行。它把断言失败直接变成退出码，而不是靠肉眼比对输出：

```python
def test_forward_grad_and_opcheck():
    x = torch.tensor([[-2.0, 0.0, 3.0]], requires_grad=True)
    s = 0.2
    y = paired_leaky_relu(x, s)
    ref = torch.cat([F.leaky_relu(x.detach(), s), 0.5 * F.leaky_relu(x.detach(), s)], dim=-1)
    torch.testing.assert_close(y, ref)
    weights = torch.arange(1.0, 7.0).reshape(1, 6)
    (y * weights).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[0.6, 0.9, 6.0]]))

    xg = torch.tensor([[-1.5, 0.25, 2.0]], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(paired_leaky_relu, (xg, 0.2))
    checks = torch.library.opcheck(
        paired_leaky_relu, (torch.randn(2, 3, requires_grad=True), 0.2)
    )
    assert set(checks.values()) == {"SUCCESS"}

def test_fake_and_validation():
    with FakeTensorMode():
        fake = paired_leaky_relu(torch.empty(2, 3, 4), 0.2)
    assert tuple(fake.shape) == (2, 3, 8)
    assert fake.device.type == "cpu" and fake.dtype == torch.float32
    try:
        paired_leaky_relu(torch.tensor(1.0), 0.2)
    except RuntimeError as exc:
        assert "at least one dimension" in str(exc)
    else:
        raise AssertionError("scalar input should fail")

test_forward_grad_and_opcheck()
test_fake_and_validation()
print("contract tests: OK")
```

本机实测输出：

```text
contract tests: OK
```

## B.7 第五步：形成追踪报告

把结果整理成一张“从上游到扩展”的 checklist：

- `native_functions.yaml` 的 `structured_delegate` 指向哪一条？
- `leaky_relu` 的 CPU 数值实现在哪一行？它由哪个 stub 注册？
- autograd 的导数定义在 `derivatives.yaml` 哪一行？它调用哪个 backward 算子？
- 你的自定义算子注册了哪些 key？哪些 key 仍是 fallback？
- 测试如何证明“不注册就会失败”，而不仅是“注册后能跑”？

| 审计项 | 证据 | 通过标准 |
|---|---|---|
| 上游 schema | `aten/src/ATen/native/native_functions.yaml:12281`/`:12290` | `.out` 与函数式条目通过 `structured_delegate` 连接 |
| 数值 kernel | `aten/src/ATen/native/cpu/Activation.cpp:863`/`:1309` | `leaky_relu_kernel` 由 `REGISTER_DISPATCH` 注册 |
| 注册表 | `_dispatch_dump_table("maint_practice::paired_leaky_relu")` | `CPU`/`Meta` 为 `[kernel]`，`AutogradCPU` 为 `[autograd kernel]` |
| 动态轨迹 | `TorchDispatchMode` | 内建调用只暴露 `aten.leaky_relu.default`，自定义调用只暴露外层 op |
| 负例 | 延迟注册 Fake/Autograd | 缺少对应注册时错误消息与 B.9 输出一致 |

## B.8 卡点提示

1. **`leaky_relu` 条目里没有 `CPU` 不代表没有 CPU kernel**。先找 `structured_delegate`，再追到 `.out` 条目的 `dispatch`；`leaky_relu` 自己只针对 `QuantizedCPU` 额外声明了实现。
2. **`custom_op` 需要类型注解**。参数没有注解时，`infer_schema` 直接报 `Parameter ... must have a type annotation`；有默认值的浮点参数会自动写进 schema。
3. **FakeTensor 里不要调用 `x.item()`、`x.numpy()` 或 `.nonzero()`**。这些操作需要真实数据或返回数据依赖形状；前者在 Fake 下报错，后者需要 `torch.library.get_ctx().new_dynamic_size()`。
4. **零点梯度是核心边界**。`leaky_relu` 对 `x > 0` 取 1，否则取 `negative_slope`；写 `x >= 0` 会在零点产生 `True` 分支，`gradcheck` 或边界断言会暴露。
5. **`opcheck` 不等于 mathematically correct**。它能检查 schema、注册、Fake 与 AOT dispatch 的一致性，但公式写错时仍需 `gradcheck` 和手算对照。

## B.9 参考解答

<details>
<summary>参考解答（完整可跑代码与实测输出）</summary>

下面是一份单文件实现，已在 `.scratch/pytorch-env` 中实际运行：

```python
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch._subclasses.fake_tensor import FakeTensorMode

print("torch:", torch.__version__, "git:", torch.version.git_version[:12])

class LogDispatch(TorchDispatchMode):
    def __init__(self):
        self.events = []
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.events.append(str(func))
        return func(*args, **(kwargs or {}))

x = torch.tensor([[-2.0, 0.0, 3.0]], requires_grad=True)
t = LogDispatch()
with t:
    y = F.leaky_relu(x, 0.2)
print("builtin trace:", t.events)
print("builtin grad_fn:", type(y.grad_fn).__name__)
y.sum().backward()
print("builtin grad:", x.grad)

print("before has op:", hasattr(torch.ops.maint_practice, "paired_leaky_relu"))
print("before dump lines:", len(torch._C._dispatch_dump_table("maint_practice::paired_leaky_relu").splitlines()))

@torch.library.custom_op("maint_practice::paired_leaky_relu", mutates_args=(), device_types="cpu")
def paired_leaky_relu(x: torch.Tensor, negative_slope: float = 0.01) -> torch.Tensor:
    if x.dim() < 1:
        raise RuntimeError("paired_leaky_relu: x must have at least one dimension")
    y = F.leaky_relu(x, negative_slope)
    return torch.cat([y, y * 0.5], dim=-1)

print("schema:", torch.ops.maint_practice.paired_leaky_relu.default._schema)

try:
    with FakeTensorMode():
        paired_leaky_relu(torch.empty(2, 3), 0.2)
except Exception as exc:
    print("missing fake:", type(exc).__name__ + ":", str(exc).splitlines()[0])

@paired_leaky_relu.register_fake
def _(x, negative_slope):
    if x.dim() < 1:
        raise RuntimeError("paired_leaky_relu: x must have at least one dimension")
    return x.new_empty((*x.shape[:-1], x.shape[-1] * 2))

x_ng = torch.tensor([[-2.0, 0.0, 3.0]], requires_grad=True)
try:
    paired_leaky_relu(x_ng, 0.2).sum().backward()
except Exception as exc:
    print("missing autograd:", type(exc).__name__ + ":", str(exc).splitlines()[0])

def setup_context(ctx, inputs, output):
    x, negative_slope = inputs
    ctx.save_for_backward(x)
    ctx.negative_slope = negative_slope

def backward(ctx, grad_output):
    x, = ctx.saved_tensors
    left, right = grad_output.chunk(2, dim=-1)
    local = torch.where(x > 0, 1.0, ctx.negative_slope)
    return (left + 0.5 * right) * local, None

paired_leaky_relu.register_autograd(backward, setup_context=setup_context)

x2 = torch.tensor([[-2.0, 0.0, 3.0]], requires_grad=True)
t2 = LogDispatch()
with t2:
    y2 = paired_leaky_relu(x2, 0.2)
print("custom trace:", t2.events)
print("custom y:", y2, "grad_fn:", type(y2.grad_fn).__name__)
(y2 * torch.arange(1.0, 7.0).reshape(1, 6)).sum().backward()
print("custom grad:", x2.grad)

xg = torch.tensor([[-1.5, 0.25, 2.0]], dtype=torch.double, requires_grad=True)
print("gradcheck:", torch.autograd.gradcheck(paired_leaky_relu, (xg, 0.2)))

with FakeTensorMode():
    fake = paired_leaky_relu(torch.empty(2, 3, 4), 0.2)
print("fake meta:", tuple(fake.shape), fake.device, fake.dtype, fake.stride())
print("opcheck:", torch.library.opcheck(
    paired_leaky_relu, (torch.randn(2, 3, requires_grad=True), 0.2)
))

dump = torch._C._dispatch_dump_table("maint_practice::paired_leaky_relu")
print("after total dump lines:", len(dump.splitlines()))
want = ("CPU:", "Meta:", "AutogradCPU:", "ADInplaceOrView:", "BackendSelect:")
for line in dump.splitlines():
    if line.startswith(want):
        print(" ", line)
```

实测输出（时间/路径可随运行环境变化，结构不变）：

```text
torch: 2.16.0+cpu git: 3136e671b665
builtin trace: ['aten.leaky_relu.default']
builtin grad_fn: LeakyReluBackward0
builtin grad: tensor([[0.2000, 0.2000, 1.0000]])
before has op: False
before dump lines: 0
schema: maint_practice::paired_leaky_relu(Tensor x, float negative_slope=0.01) -> Tensor
missing fake: RuntimeError: There was no fake impl registered for <CustomOpDef(maint_practice::paired_leaky_relu)>. This is necessary for torch.compile/export/fx tracing to work. Please use `paired_leaky_relu.register_fake` to add an fake impl.
missing autograd: RuntimeError: Trying to backward through maint_practice.paired_leaky_relu.default but no autograd formula was registered. Please use register_autograd to add one.
custom trace: ['maint_practice.paired_leaky_relu.default']
custom y: tensor([[-0.4000,  0.0000,  3.0000, -0.2000,  0.0000,  1.5000]],
       grad_fn=<GeneratedBackwardFor_maint_practice_paired_leaky_relu_defaultBackward>) grad_fn: GeneratedBackwardFor_maint_practice_paired_leaky_relu_defaultBackward
custom grad: tensor([[0.6000, 0.9000, 6.0000]])
gradcheck: True
fake meta: (2, 3, 8) cpu torch.float32 (24, 8, 1)
opcheck: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
after total dump lines: 46
  CPU: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_library/custom_ops.py:1134 [kernel]
  Meta: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_library/custom_ops.py:1134 [kernel]
  BackendSelect: fallthrough registered at /__w/pytorch/pytorch/aten/src/ATen/core/BackendSelectFallbackKernel.cpp:3 [backend fallback]
  ADInplaceOrView: fallthrough registered at /__w/pytorch/pytorch/aten/src/ATen/core/VariableFallbackKernel.cpp:103 [backend fallback]
  AutogradCPU: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_library/custom_ops.py:1134 [autograd kernel]
```

解读这份输出：

- `builtin trace` 只有一个 `aten.leaky_relu.default`，因为 `leaky_relu` 已经是一个独立算子；不要期待在 TorchDispatchMode 里看到它内部的 `TensorIterator` 细节。
- `missing fake` 与 `missing autograd` 是主动设计的负例：先证明缺少某注册时失败，再注册并验证通过。
- 自定义算子的 trace 只有 `maint_practice.paired_leaky_relu.default`，说明内部 `leaky_relu`、`cat`、`mul` 被隔离在算子边界内。
- `after total dump lines: 46` 包含大量 `Autograd*` 设备键；这是 `custom_op` 为所有 Autograd backend 建立 autograd 壳的结果。真正决定 CPU 数值执行的是 `CPU` 行，决定 `ADInplaceOrView` 语义的是对应 fallthrough/注册行。
- `custom grad: tensor([[0.6000, 0.9000, 6.0000]])` 对应 `x = [-2, 0, 3]`、`s = 0.2`、上游梯度 `[1..6]`：第一列 `(1 + 0.5*4)*0.2 = 0.6`，第二列 `(2 + 0.5*5)*0.2 = 0.9`，第三列 `(3 + 0.5*6)*1 = 6.0`。
- `opcheck` 的四项全部通过，说明 schema 与实现、autograd 注册、FakeTensor 和 AOT dynamic dispatch 都满足契约。

</details>

## B.10 加分挑战

1. **动态形状**：再写一个 `maint_practice::masked_fill` 变体，让输出包含一个基于输入非零元素的动态维度。使用 `ctx = torch.library.get_ctx(); nnz = ctx.new_dynamic_size()` 写 Fake 实现，并解释为什么不能在 Fake 里调用 `x.nonzero()`。
2. **C++ 实现**：用 `TORCH_LIBRARY` 把 `paired_leaky_relu` 的 CPU 数值 kernel 移到 C++（参考 Ch 08 的扩展实验），再为它注册 `AutogradCPU`。你需要记录：C++ 扩展的编译器/ABI 基线是什么？与 Python `custom_op` 版本相比，dispatch table 有哪些变化？
3. **编译边界**：在 CPU 上尝试 `torch.compile(paired_leaky_relu, fullgraph=True)`，并对比“有 `register_fake`”和“删掉 `register_fake`”的行为。完整编译/Inductor 性能测试超出本练习基线，需要源码构建或更多时间时按 `guided` 处理。
4. **非连续输入**：传入 `x = torch.randn(2, 6)[:, ::2]`，检查 fake 输出 stride 与真实 `cat` 输出 stride 是否一致；如果不一致，修正 Fake 实现并保留回归测试。
5. **CUDA 扩展（`guided`）**：在当前无 GPU 环境中只能验证 CPU；若你的机器有 CUDA，为 `paired_leaky_relu` 注册 `device_types="cuda"`，用 `device="cuda"` 跑 `opcheck`，并记录 GPU kernel 与 CPU kernel 的 `autograd` 注册差异。

## B.11 交付自检

- [ ] 能指出 `aten/src/ATen/native/native_functions.yaml:12290` 的 `structured_delegate` 指向 `:12281` 的 `.out` 条目。
- [ ] 能说出 `leaky_relu` 的 CPU 数值 kernel 与 `REGISTER_DISPATCH` 的具体文件行号。
- [ ] 自定义算子有 CPU kernel、FakeTensor、Autograd，且 `opcheck` 四项通过。
- [ ] 有缺少 Fake 与缺少 Autograd 的负例，且输出是真实抓到的。
- [ ] 记录了定义前后 `_dispatch_dump_table` 与 `TorchDispatchMode` 的差异。
- [ ] 明确区分 wheel 实测（2.16.0+cpu）与源码锚点（2.17.0a0），并标出 `guided` 项。

完成本练习后，继续读 [Ch 09：Autograd 图模型](./09-autograd-graph-model.md)，把自定义算子的 `grad_fn` 放回 Node/Edge 图里理解。
