# Ch 14 — nn.Module 协议、Hook 与 Python 前端

> **目标**：把 `nn.Module` 从“模型容器”还原成一套 Python 前端协议：调用分发、hook 顺序、`state_dict` 键空间、parametrization 属性注入、`functional_call` 的张量替换，以及 `__torch_function__`、`__torch_dispatch__`、Tensor subclass 与 `torch.compile` 的边界。读完后，你能判断一个问题该改 `module.py`、`overrides.py`、`_python_dispatch.py`，还是用户自己的 subclass。
> **环境/基线**：源码依据为 `/data/pytorch`（`version.txt = 2.17.0a0`，HEAD `fd9446a5b80`，2026-12-22）；运行环境为仓库根目录 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，Linux x86_64，无 GPU）。源码行号按 `/data/pytorch` 核对；实验输出来自本地 wheel，二者不是同一快照。
> **前置**：[Ch 08 算子注册与自定义算子](./08-operator-registration-and-custom-ops.md)、[Ch 09 Autograd 图模型](./09-autograd-graph-model.md)、[Ch 10 Autograd 引擎](./10-autograd-engine.md)。本章只讨论 Python 前端协议，不重复 Dispatcher 的 C++ 查表细节。

## 14.1 为什么维护者关心

用户看到的 `model(x)` 是一行 Python，但它同时触发五类契约：

- **调用契约**：`nn.Module.__call__` 是否先走编译包装器，再走 hook，再进 `forward`；hook 返回值如何改写输入或输出。
- **状态契约**：哪些参数、persistent buffer、non-persistent buffer、parametrization 原始张量进入 `state_dict`；键名和层级如何组成。
- **函数式契约**：`functional_call` 如何临时替换参数与 buffer，调用后是否恢复，以及为什么它对 JIT/`DataParallel` 明确拒绝。
- **协议契约**：`__torch_function__` 在 Python API 层拦截，`__torch_dispatch__` 在 ATen 算子层拦截；两者看到的对象、参数和返回路径不同。
- **编译契约**：Tensor subclass 如何被 Dynamo、FX、FakeTensor 与 AOTAutograd 追踪；一个只实现 `__torch_dispatch__` 的包装子类为什么在 `fullgraph=True` 下可能失败。

上游 issue 往往卡在边界而不是公式。例如：hook 在 `torch.compile` 后是否被执行；给 `Linear.weight` 加 parametrization 后 `state_dict` 的键为什么变成 `parametrizations.weight.original`；`functional_call` 是否修改原模块；自定义 `TorchDispatchMode` 为什么在编译图内被跳过；wrapper subclass 为什么 eager 正常而编译报错。回答这些问题需要先有分层直觉，再回到源码锚点。

## 14.2 先建立直觉：从一次调用到一条 ATen 指令

```text
model(x)
  │
  ▼  Module.__call__ = _wrapped_call_impl
_wrapped_call_impl
  ├─ self._compiled_call_impl 存在？ ──► 编译包装器（torch.compile 的入口）
  └─ 否则 ──► _call_impl
                 │
                 ├─ 无任何 hook ──► 直接调用 forward
                 └─ 有 hook ──► 全局/本地 forward pre-hook
                                  │
                                  ▼
                             self.forward(*args, **kwargs)
                                  │
                                  ▼
                             forward post-hook（可改写 result）
                                  │
                                  ▼
                             backward hook 注册到输出 Tensor 的 grad_fn

forward 内的 Python API（如 F.relu(x * 2 + 1)）
  │
  ▼  __torch_function__：Python API 层、TorchFunctionMode、Tensor subclass 的类方法
ATen 算子分派（如 aten.mul.Tensor / aten.add.Tensor）
  │
  ▼  __torch_dispatch__：TorchDispatchMode、wrapper Tensor subclass、FakeTensor
C++ Dispatcher 与后端 kernel
```

对应到对象模型：

| 层 | 关键对象 | 解决的问题 | 本章落点 |
|---|---|---|---|
| Module 调用层 | `Module.__call__`、`_call_impl` | hook 顺序、编译包装、forward 调用 | `torch/nn/modules/module.py:1787` |
| 状态与参数化层 | `state_dict`、`ParametrizationList`、`_reparametrize_module` | 键空间、临时替换、恢复 | `torch/nn/modules/module.py:2207` |
| Python API 协议层 | `__torch_function__`、`TorchFunctionMode` | 拦截 `torch.*`/运算符 API | `torch/overrides.py:1833` |
| ATen 分发协议层 | `__torch_dispatch__`、`TorchDispatchMode` | 拦截 `aten.*` 算子 | `torch/utils/_python_dispatch.py:93` |
| 编译交互层 | Dynamo、traceable wrapper subclass | 把 Python 对象变成可追图输入 | `torch/utils/_python_dispatch.py:573` |

先记住两条边界：

1. **`__torch_function__` 比 `__torch_dispatch__` 更靠前**。前者能看到 `torch.nn.functional.relu` 这样的 Python API；后者看到的是 `aten.relu.default`。
2. **eager 能跑不代表可编译**。当 Python API 或 C 级特殊方法没有被 Dynamo 的 VariableTracker 建模时，`torch.compile` 会 graph break，`fullgraph=True` 会直接失败。

## 14.3 主线：Module 调用、状态、协议与编译

### 14.3.1 `Module.__call__` 与 hook 顺序

`torch/nn/modules/module.py:1787` 的 `_wrapped_call_impl` 只做一次分流：如果 `self._compiled_call_impl` 不为 `None`，直接调用它；否则调用 `_call_impl`。这个字段由 `Module.compile()`（`torch/nn/modules/module.py:3061`）设置，它把 `torch.compile(self._call_impl, ...)` 挂到实例上，所以 `model.compile()` 是原地编译 `__call__`；顶层 `torch.compile(model)` 则返回 `OptimizedModule` 包装器（`torch/_dynamo/eval_frame.py:589`），由包装器的 forward 调用原模块。`__getstate__` 在 `torch/nn/modules/module.py:1932` 会移除 `_compiled_call_impl`，避免把编译产物写进普通 pickling 状态。

`_call_impl` 从 `torch/nn/modules/module.py:1795` 开始。它先检查本地与全局的 backward/forward hook 是否全部为空；如果为空，走 `torch/nn/modules/module.py:1799` 的快路径，直接调用 `forward_call(*args, **kwargs)`。只要有任意 hook，就进入完整流程：

1. **forward pre-hook**（`torch/nn/modules/module.py:1818`）：全局 pre-hook 先于模块自身 pre-hook；普通 hook 返回 `None` 时保持输入不变，返回 tuple 时替换 `args`；带 `with_kwargs=True` 的 hook 必须返回 `None` 或 `(new_args, new_kwargs)`，否则抛 `RuntimeError`。
2. **forward 调用**（`torch/nn/modules/module.py:1845`）：执行 `forward_call(*args, **kwargs)`。
3. **forward post-hook**（`torch/nn/modules/module.py:1846`）：按注册顺序执行；返回非 `None` 时替换 `result`。
4. **backward hook**：full backward hook 通过 `BackwardHook` 包装输入/输出；非 full hook 注册到输出的 `grad_fn`，因此要求输出是 Tensor 或 Tensor tuple。

一个容易忽略的细节在 `torch/nn/modules/module.py:1893`：当 `torch.compiler.is_compiling()` 为真时，异常路径会用 `inner()` 补跑，并处理 `always_call` 的 hook 标记。hook 在编译图中不是被“忽略”，而是由 Dynamo 与 `always_call` 逻辑共同保证语义。维护者修改 hook 注册、执行顺序或返回契约时，必须同时考虑 eager、`torch.compile`、序列化与删除 hook handle。

### 14.3.2 `state_dict`：参数、buffer 与 persistent 标志

`state_dict` 的局部保存逻辑在 `torch/nn/modules/module.py:2156` 的 `_save_to_state_dict`：

- 遍历 `self._parameters`，跳过 `None`，写入 `prefix + name`；
- 遍历 `self._buffers`，只写入不在 `_non_persistent_buffers_set` 里的 buffer；
- 如果子类实现了 `get_extra_state`，额外写入 `_extra_state` 键。

这说明 `register_buffer(..., persistent=False)` 的 buffer 不进入 `state_dict`，也不会被 `load_state_dict` 期待。它不是“可丢弃的普通属性”，仍有设备迁移、模块遍历等语义；只是状态字典不包含它。`state_dict` 返回的是浅拷贝，Tensor 默认 detach；`keep_vars=True` 才保留变量引用。

加载侧从 `torch/nn/modules/module.py:2358` 的 `_load_from_state_dict` 开始，本模块只处理自己的键，子模块由 `load_state_dict` 递归调用。`load_state_dict`（`torch/nn/modules/module.py:2543`）把输入的 `Mapping` 复制为 `OrderedDict`，保留 `_metadata`，收集 `missing_keys`、`unexpected_keys` 与 `error_msgs`。`strict=True` 时，缺失与多余键都会变成 `RuntimeError`；`strict=False` 时返回两类键的 NamedTuple。`_metadata` 里保存每层的 `version`，子类可以在 `_load_from_state_dict` 里按版本做迁移，这是 state_dict 层面的 BC 入口。

### 14.3.3 parametrization 与 `functional_call`：改变的是属性，不是权重键

`torch/nn/utils/parametrize.py:344` 的 `_inject_new_class` 会动态生成一个 `Parametrized<Cls>` 子类并替换 `module.__class__`，再在 `torch/nn/utils/parametrize.py:447` 把目标属性（例如 `weight`）注入为 property。读取 `module.weight` 时执行 `parametrization(module.parametrizations.weight[0])`；写入时调用 `right_inverse`。原始张量被移动到 `module.parametrizations.weight.original`，因此 `state_dict` 里出现的是 `parametrizations.weight.original`，而不是裸 `weight`。

这带来两个维护后果：

- 参数化改变了状态字典的键布局；修改注册/注入逻辑会影响 checkpoint 兼容性，必须用已有 parametrized module 的保存/加载测试锁定。
- 参数化模块不能靠整模块 pickle 保存；`_inject_new_class` 注入的 `__getstate__` 会明确报错，要求通过 `state_dict` 保存。注释也提醒 deepcopy 与序列化走不同路径。

`functional_call` 是另一条“替换后恢复”的路径。公开入口在 `torch/_functorch/functional_call.py:13`，实际转调 `torch/nn/utils/stateless.py:243` 的 `_functional_call`。它在 `torch/nn/utils/stateless.py:253` 拒绝 JIT 模块与 `nn.DataParallel`，随后在 `torch/nn/utils/stateless.py:276` 进入 `_reparametrize_module`。`_reparametrize_module` 维护 `orig_parameters_and_buffers`，用 `NamedMemberAccessor.swap_tensors_dict` 临时换入张量，离开 `with` 时换回原张量，并把调用期间新增或替换的映射写回。对已有 parametrization 的模块，传入键必须是 `parametrizations.weight.original`，这一点在 `torch/_functorch/functional_call.py:25` 的注释里明确说明。

### 14.3.4 `__torch_function__`：Python API 层的拦截

`torch/_tensor.py:102` 的 `Tensor` 类实现了 `torch/_tensor.py:1557` 的 `__torch_function__`：如果调用方类型都是 `cls` 或其子类，就在关闭 subclass 递归的状态下执行 `func(*args, **kwargs)`，再按需把结果包装回 `cls`；否则返回 `NotImplemented`。同时，基类把 `__torch_dispatch__` 设为 `torch/_tensor.py:1584` 的 `_disabled_torch_dispatch_impl`，表示普通 `Tensor` 不在 Python 层拦截 ATen 分发。

`torch/overrides.py:1754` 的 `_get_overloaded_args` 负责确定调用哪个类型的协议实现。它按 NEP-0018 规则收集参数：去重类型、子类优先于父类、同层按参数从左到右；跳过 `_disabled_torch_function_impl`。`torch/overrides.py:1833` 的 `handle_torch_function` 是公开 `torch.*` API 的公共入口：先找出 overloaded args；如果有多个实现，依次调用，遇到非 `NotImplemented` 的结果就返回；全部返回 `NotImplemented` 时抛 `TypeError`。

`TorchFunctionMode`（`torch/overrides.py:2162`）让用户不创建 subclass 也能在动态作用域内覆写所有可重载 Python API。模式可以叠加，进入 `with` 时压栈，退出时弹栈；在 `__torch_function__` 内再次调用 PyTorch API，默认会转发给下一个模式，而不是递归回到自己。实现体在 `torch/overrides.py:2199`，要求子类覆盖 `__torch_function__`。这使得日志、mock、工厂函数拦截与 API 级调试都能不侵入模型结构。

### 14.3.5 `__torch_dispatch__`：ATen 算子层的拦截

`torch/utils/_python_dispatch.py:93` 的 `TorchDispatchMode` 与 `TorchFunctionMode` 不同：它拦截的是 Dispatcher 已经解析后的 `OpOverload`，例如 `aten.mul.Tensor`、`aten.add.Tensor`、`aten.relu.default`。自定义模式在 `__torch_dispatch__` 中拿到 `func`、`types`、`args`、`kwargs`，可以记录、改写或转调回原算子。

这里有一个对编译至关重要的默认策略：`TorchDispatchMode.__init_subclass__` 在 `torch/utils/_python_dispatch.py:131` 检查 `_should_skip_dynamo()`；默认实现（`torch/utils/_python_dispatch.py:230`）返回 `True`，于是子类若定义了 `__torch_dispatch__`，会被 `torch._disable_dynamo(raw, recursive=True)` 包住。源码注释把原因写得很清楚：这是跳过“在 `__torch_dispatch__` 帧内继续做 PT2 编译”的临时 rollout 策略。维护者如果遇到“模式在 eager 里拦截到了，但在 `torch.compile` 图内没有拦截”，先检查这个默认跳过逻辑以及子类是否覆盖 `_should_skip_dynamo`。

`__torch_function__` 与 `__torch_dispatch__` 的叠加顺序可以直接实测。下面的模式同时记录两层事件：

```python
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

fn_events, disp_events = [], []

class FnMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, "__name__", repr(func))
        if name in {"mul", "add", "relu"}:
            fn_events.append(f"{name}:{types[0].__name__ if types else '-'}")
        return func(*args, **(kwargs or {}))

class DispMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        disp_events.append(str(func))
        return func(*args, **(kwargs or {}))

x = torch.tensor([-1.0, 2.0])
with FnMode(), DispMode():
    y = F.relu(x * 2 + 1)
print("torch_function:", fn_events)
print("torch_dispatch:", disp_events)
print("result:", y.tolist())
```

实跑输出：

```text
torch_function: ['mul:-', 'add:-', 'relu:Tensor']
torch_dispatch: ['aten.mul.Tensor', 'aten.add.Tensor', 'aten.relu.default']
result: [0.0, 5.0]
```

`mul` 与 `add` 来自 Tensor 运算符重载，`types` 为空，因此记录为 `-`；`F.relu` 是 Python 函数，overloaded args 中能取到 `Tensor` 类型。下层 `DispMode` 看到的是三个 ATen 算子。这个实验也能说明：**在 `__torch_function__` 中记录并转发，不等于拦截到底层算子**；如果你要统计实际内核调用，必须在 `__torch_dispatch__` 或 Profiler 层做。

### 14.3.6 Tensor subclass 与 `torch.compile`：从 wrapper 到 traceable wrapper

Tensor subclass 常见两种写法。第一种是用 `Tensor._make_wrapper_subclass` 创建外层 Tensor，内部持有真实张量 `elem`，在 `__torch_dispatch__` 中递归 unwrap/rewrap；第二种是直接替换数据存储。编译栈主要能理解前一种，因为外层 Tensor 的 metadata（size、stride、dtype、device、requires_grad）与内部张量分离，Dynamo/FakeTensor 可以通过协议重建对象。

`torch/utils/_python_dispatch.py:482` 定义了 `TraceableWrapperSubclass` 协议：子类需要 `__tensor_flatten__()` 返回内部张量属性名与上下文，还需要 `__tensor_unflatten__(inner_tensors, ctx, outer_size, outer_stride)` 重建外层对象。`torch/utils/_python_dispatch.py:573` 的 `is_traceable_wrapper_subclass` 只检查这两个方法是否存在；紧接着的 docstring 明确警告：匹配协议是“必要非充分条件”，`__torch_dispatch__` 的实现还必须能被追踪为 dispatcher 算子，并在需要时用 `return_and_correct_aliasing()` 保留别名语义。`torch/utils/_python_dispatch.py:601` 的 `transform_subclass` 则演示了标准路径：flatten 内部张量，对每个属性调用回调，再 unflatten 成新外层对象。

先看一个 eager 正常但编译失败的普通 wrapper subclass：

```python
import torch
from torch.utils._pytree import tree_map

class LogTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, elem):
        r = torch.Tensor._make_wrapper_subclass(
            cls, elem.size(), strides=elem.stride(), dtype=elem.dtype,
            device=elem.device, requires_grad=elem.requires_grad,
        )
        r.elem = elem
        return r

    def __repr__(self):
        return f"LogTensor {self.elem.tolist()}"

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        def unwrap(x):
            return x.elem if isinstance(x, LogTensor) else x
        def wrap(x):
            return cls(x) if isinstance(x, torch.Tensor) else x
        kwargs = kwargs or {}
        out = func(*tree_map(unwrap, args), **tree_map(unwrap, kwargs))
        return tree_map(wrap, out)

x = torch.tensor([1.0, 2.0])
lt = LogTensor(x)
print("eager:", lt * 3)
try:
    torch.compile(lambda a: a * 3, backend="eager", fullgraph=True)(lt)
except Exception as exc:
    print("plain_compile:", type(exc).__name__, str(exc).splitlines()[0])
```

实跑输出：

```text
eager: LogTensor [3.0, 6.0]
plain_compile: Unsupported C-implemented special method without VariableTracker model
```

失败不是 `__torch_dispatch__` 没被调用，而是 `LogTensor` 的 C 级乘法特殊方法没有 Dynamo 的 VariableTracker 模型；Dynamo 无法把“外层 subclass 的运算符语义”转换成可追踪节点。给同一个类补上 traceable wrapper 协议后，Dynamo 与 AOTAutograd 就能通过 flatten/unflatten 重建外层对象：

```python
class TraceLogTensor(LogTensor):
    def __tensor_flatten__(self):
        return ["elem"], None

    @staticmethod
    def __tensor_unflatten__(inner_tensors, meta, outer_size, outer_stride):
        return TraceLogTensor(inner_tensors["elem"])

tt = TraceLogTensor(x)
compiled = torch.compile(lambda a: a * 3, backend="eager", fullgraph=True)
print("traceable_fullgraph:", compiled(tt))
```

实跑输出：

```text
traceable_fullgraph: LogTensor [3.0, 6.0]
```

注意 `__repr__` 继承自父类，所以显示 `LogTensor`，对象类型实际是 `TraceLogTensor`。这里还有一个常见陷阱：在 `__torch_dispatch__` 里用 `as_subclass(torch.Tensor)` 解包，会再次进入 dispatcher，导致递归；wrapper subclass 应该持有独立 `elem` 并用 `tree_map` 同时处理 args、kwargs 和返回值。对于需要 alias 语义的算子（view、in-place、`set_`），还要遵守别名修正协议，不能只做值拷贝。

### 14.3.7 Module hook、parametrization 与 functional_call 的联合实验

下面这个实验把 Module 调用、hook、persistent buffer、parametrization 与 `functional_call` 串起来。`Outer` 持有一个 `Inner`；`Inner` 有参数 `weight=2`、persistent buffer `scale=3`、non-persistent buffer `scratch=5`。outer pre-hook 把输入加 1，inner pre-hook 把输入乘 10，inner post-hook 把输出加 1：

```python
import torch
import torch.nn as nn
from torch.nn.utils import parametrize
from torch.func import functional_call

class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))
        self.register_buffer("scale", torch.tensor(3.0))
        self.register_buffer("scratch", torch.tensor(5.0), persistent=False)

    def forward(self, x):
        return x * self.weight + self.scale

class Outer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = Inner()

    def forward(self, x):
        return self.inner(x)

m = Outer()
m.register_forward_pre_hook(lambda mod, args: (args[0] + 1,))
m.inner.register_forward_pre_hook(lambda mod, args: (args[0] * 10,))
m.inner.register_forward_hook(lambda mod, args, out: out + 1)
print("state_keys:", list(m.state_dict().keys()))
print("out:", m(torch.tensor(1.0)).item())

class Symmetric(nn.Module):
    def forward(self, x):
        return torch.triu(x) + torch.triu(x, 1).T

    def right_inverse(self, x):
        return torch.triu(x)

lin = nn.Linear(2, 2, bias=False)
parametrize.register_parametrization(lin, "weight", Symmetric())
print("weight_symmetric:", torch.allclose(lin.weight, lin.weight.T))
print("param_state_keys:", list(lin.state_dict().keys()))
orig_before = lin.parametrizations.weight.original.detach().clone()
new_w = torch.zeros(2, 2)
out = functional_call(
    lin, {"parametrizations.weight.original": new_w}, torch.ones(1, 2)
)
print("functional_call_out:", out.tolist())
print("original_unchanged:", torch.equal(lin.parametrizations.weight.original, orig_before))
```

实跑输出：

```text
state_keys: ['inner.weight', 'inner.scale']
out: 44.0
weight_symmetric: True
param_state_keys: ['parametrizations.weight.original']
functional_call_out: [[0.0, 0.0]]
original_unchanged: True
```

数值链条是 `1 -> 2 -> 20 -> 20*2+3+1 = 44`。`scratch` 不出现在 `state_keys`；`Symmetric` 把任意权重投影为上三角对称矩阵，但 state_dict 保存的是原始参数；`functional_call` 传入全零原始张量时，参数化后的权重为零，所以输出 `[[0.0, 0.0]]`。最后一行在调用前保存原始参数的 `clone()`，调用后逐元素比较，确认原参数的值未被修改；如果只比较对象自身，只能证明可读，无法证明值未变。

## 14.4 源码落点：一条前端调用链的锚点

| 关注点 | 源码锚点 | 读什么 |
|---|---|---|
| 调用分流 | `torch/nn/modules/module.py:1787` | `_compiled_call_impl` 优先，否则进 `_call_impl` |
| hook 快路径与完整路径 | `torch/nn/modules/module.py:1795`、`:1799`、`:1845` | 无 hook 直接调用；pre/forward/post 的顺序 |
| 编译异常补跑 | `torch/nn/modules/module.py:1893` | `torch.compiler.is_compiling()` 与 `inner()` |
| `__call__` 绑定 | `torch/nn/modules/module.py:1930` | 实例调用为何进入 `_wrapped_call_impl` |
| 状态保存 | `torch/nn/modules/module.py:2156`、`:2207` | 参数、persistent buffer、extra state、深浅拷贝 |
| 状态加载 | `torch/nn/modules/module.py:2358`、`:2543` | 递归加载、metadata、strict 键检查 |
| parametrization 类注入 | `torch/nn/utils/parametrize.py:344`、`:447`、`:450` | 动态子类与属性 property |
| `functional_call` | `torch/_functorch/functional_call.py:13`、`:25`；`torch/nn/utils/stateless.py:243`、`:276` | 公开 API、parametrization 键语义、临时替换与恢复 |
| `Tensor` 默认协议 | `torch/_tensor.py:1557`、`:1584` | 默认 `__torch_function__` 与禁用 `__torch_dispatch__` |
| Python 重载解析 | `torch/overrides.py:1754`、`:1833` | NEP-0018 优先级、`handle_torch_function` |
| 模式栈 | `torch/overrides.py:2162`、`:2199` | `TorchFunctionMode` 的压栈与转发 |
| ATen 分发模式 | `torch/utils/_python_dispatch.py:93`、`:131`、`:230` | `TorchDispatchMode` 与默认跳过 Dynamo |
| traceable wrapper 协议 | `torch/utils/_python_dispatch.py:482`、`:573`、`:601` | flatten/unflatten 契约、必要非充分、`transform_subclass` |

阅读源码时，建议按“调用分流 → hook 循环 → `forward` → 状态字典 → 协议解析”的顺序，而不是从文件顶部线性读起。`module.py` 很大，但本章涉及的调用链集中在 `_wrapped_call_impl` 到 `_call_impl` 的百余行；`overrides.py` 的核心在 overloaded args 与 `handle_torch_function`；`_python_dispatch.py` 的核心在 mode 基类的 `__init_subclass__` 与协议类型定义。

## 14.5 可跑实验：把协议边界固定成证据

本章实验都可以直接在仓库根目录执行，不需要 GPU 或重编 PyTorch。建议按以下顺序跑：

```bash
.scratch/pytorch-env/bin/python - <<'PY'
# 粘贴 14.3.7 的 Module + parametrization + functional_call 代码
PY

.scratch/pytorch-env/bin/python - <<'PY'
# 粘贴 14.3.5 的 FnMode + DispMode 代码
PY

.scratch/pytorch-env/bin/python - <<'PY'
# 粘贴 14.3.6 的 LogTensor + TraceLogTensor 代码
PY
```

三个实验分别回答三个不同问题：

1. **Module 层**：hook 是否改写输入/输出，non-persistent buffer 是否进入状态字典，parametrization 是否改变 state_dict 键，`functional_call` 是否临时替换原始参数。
2. **协议层**：`__torch_function__` 与 `__torch_dispatch__` 各自看到什么名字与类型；同一表达式在两层记录的事件为什么不同。
3. **编译层**：eager 下可用的 wrapper subclass 在 `fullgraph=True` 下为何失败；补上 `__tensor_flatten__`/`__tensor_unflatten__` 后为何恢复。

如果修改实验，优先改变观测点而不是只改数值。例如把 `fullgraph=True` 改为 `fullgraph=False`，观察 Dynamo 是否 graph break 后回退 eager；把 `TorchDispatchMode` 的 `_should_skip_dynamo` 类方法改为返回 `False`，再放进 `torch.compile` 观察行为变化；把 `functional_call` 的键改成 `weight`，确认 parametrization 为什么要求原始参数键。每个变化都对应源码里的一个分支或一条契约。

## 14.6 Review / 贡献视角：改动该落在哪一层

审一个 Python 前端 PR 时，先问“它改的是哪一层契约”，再检查测试是否覆盖了相邻层：

- **Module 调用层改动**：必须覆盖本地/全局 hook、普通与 `with_kwargs` hook、返回 `None`/tuple/非法值的错误、`always_call`、编译路径与旧 checkpoint 加载。hook 执行顺序是用户可观察行为，不能为了性能私自调整。
- **state_dict/parametrization 改动**：必须提供保存→加载 round-trip、旧 checkpoint 兼容、`persistent=False` buffer、子模块前缀、`strict=True/False`、`_metadata` 版本迁移测试。键名属于 BC 面，改键名等同于破坏已有 checkpoint。
- **`functional_call` 改动**：测试输入参数、buffer、parametrization、共享/tied 权重、异常时是否恢复现场、与 JIT/`DataParallel` 的明确拒绝。临时替换不是“把模块改一改再改回来”，异常安全是核心不变量。
- **`__torch_function__`/`overload` 改动**：测试多类型优先级（子类优先）、返回 `NotImplemented` 的链式回退、模式栈与递归保护。改 `_get_overloaded_args` 会影响所有 `torch.*` API。
- **`__torch_dispatch__`/subclass 改动**：至少覆盖 eager、FakeTensor、`torch.compile`、`fullgraph=True`、别名/view、in-place 与异常传播。只跑 eager 不能证明编译语义。
- **协议 review 的核心问题**：这个改动是否把 Python 层行为偷偷带进 C++ dispatcher，或把 C++ 语义泄漏到 Python 前端？是否需要增加 `torch/_dynamo` 的 VariableTracker、FakeTensor 规则、AOTAutograd 的 metadata 处理？如果没有，为什么现有通用协议足够？

测试落点也要匹配。Module/hook 改动通常在 `test/test_nn.py`、`test/nn/test_module_hooks.py` 附近；parametrization 在 `test/nn/test_parametrization.py`；`functional_call` 在 `test/test_stateless.py` 或相关 functorch 测试；`__torch_function__` 在 `test/test_overrides.py`；subclass 与 dispatch mode 在 `test/test_python_dispatch.py`、`test/test_subclass.py`、`test/dynamo/` 下。提交前用 `rg` 找到相邻测试的命名与 fixture 风格，避免新建孤立测试文件。

## 14.7 踩雷集锦

- **错误直觉**：`.buffer` 注册了就应该进 `state_dict`。  
  **正确认识**：`register_buffer(..., persistent=False)` 明确排除在 `state_dict` 之外；它仍会随模块移动设备、参与遍历，只是不参与状态保存。

- **错误直觉**：pre-hook 可以随意返回 Tensor 或单个值。  
  **正确认识**：普通 pre-hook 返回 `None` 或 tuple（会被当作新 `args`）；`with_kwargs=True` 时必须返回 `None` 或 `(new_args, new_kwargs)`，其他返回值会触发 `RuntimeError`（`torch/nn/modules/module.py:1829`）。

- **错误直觉**：`state_dict` 返回的是参数副本，改它不会影响模块。  
  **正确认识**：默认返回浅拷贝并 detach Tensor 视图；`keep_vars=True` 保留变量引用，底层存储仍可能与模块共享。需要独立快照时显式 `clone()`。

- **错误直觉**：给 `weight` 加 parametrization 后，`state_dict` 仍然保存 `weight`。  
  **正确认识**：原始张量被移到 `parametrizations.weight.original`，加载也使用这个键；`functional_call` 对参数化模块同样按原始键传值（`torch/_functorch/functional_call.py:25`）。

- **错误直觉**：`functional_call` 会永久修改模块参数。  
  **正确认识**：它通过 `_reparametrize_module` 临时 swap，并在 `finally` 中换回；但 `finally` 也会把调用期间的某些变更写回，理解具体行为要读 `torch/nn/utils/stateless.py:132-156`，不能用“绝对无副作用”概括。

- **错误直觉**：`__torch_function__` 与 `__torch_dispatch__` 可以互相替代。  
  **正确认识**：前者拦截 Python API 与运算符，后者拦截 `aten.*` 分发；`F.relu` 与 `aten.relu.default` 不是同一个层级的名字。

- **错误直觉**：自定义 `TorchDispatchMode` 在 eager 中工作，在 `torch.compile` 中也一定工作。  
  **正确认识**：`TorchDispatchMode.__init_subclass__` 默认用 `_disable_dynamo` 包住 `__torch_dispatch__`（`torch/utils/_python_dispatch.py:131`、`:230`），模式作者需要理解这个临时跳过策略及其覆盖方法。

- **错误直觉**：wrapper subclass 只要能 eager 跑，就能直接 `fullgraph=True`。  
  **正确认识**：Dynamo 需要建模外层特殊方法，AOTAutograd 还需要 flatten/unflatten 协议与别名语义；`is_traceable_wrapper_subclass` 只证明协议存在，不证明实现可追踪（`torch/utils/_python_dispatch.py:580-586`）。

## 14.8 进阶层：从协议到编译器

1. **模式叠加与优先级**：`TorchFunctionMode` 与 `TorchDispatchMode` 都可以多层压栈。跟踪时不要只记录“有没有被调用”，还要记录进入/退出顺序、`NotImplemented` 返回与下一层转发。`torch/overrides.py` 的栈与 `torch/utils/_python_dispatch.py` 的 dispatch mode stack 是两套独立机制，调试时分别检查。

2. **`__torch_dispatch__` 与 `FakeTensor` 的协作**：`FakeTensor.__torch_dispatch__`（`torch/_subclasses/fake_tensor.py:2273`）会处理混合 subclass、查找 `fake_mode`、避免重复激活 mode，并在遇到不认识的类型时返回 `NotImplemented`。自定义 subclass 与 FakeTensor 一起用时，要保证 `func` 的参数解包、metadata 传播与 `NotImplemented` 语义一致。

3. **`torch.compile` 对 hook 的处理**：`torch/nn/modules/module.py:1893` 的 `is_compiling()` 分支、Dynamo 对 `nn.Module` 的 guard 与 `always_call` hook 共同决定编译后的执行语义。修 hook 与编译交互的 bug 时，需要同时跑 eager 与 compile，并检查 guard 是否因为 hook 存在而变化。

4. **parametrization 与编译**：`register_parametrization` 注入的是 property，dynamo 需要追踪读取 `module.weight` 时的 parametrization 调用；`parametrizations.weight.original` 是真正的参数。若编译图里看到奇怪的 `parametrizations` 访问路径，先检查是否绕过了 Python property 语义或触发了 graph break。

5. **（guided）CUDA/Triton 下的 subclass 行为**：本章实验在 CPU wheel 上完成。CUDA、Triton 或第三方设备扩展下的 wrapper subclass，还涉及设备切换、stream、storage 与 kernel 调用约定；这些路径在本机未实测，不能把 CPU 结果直接外推。

## 动手练习

1. **修复实验中的“值未修改”断言**：在 `functional_call` 前保存 `original = lin.parametrizations.weight.original.detach().clone()`，调用后比较 `torch.equal(original, lin.parametrizations.weight.original)`，并故意在 `functional_call` 的模块里做一次输入参数修改，观察 `_reparametrize_module` 的恢复行为。
2. **hook 返回契约实验**：分别让 pre-hook 返回 `None`、单个 Tensor、`(new_args,)`、`with_kwargs=True` 返回 `(new_args, new_kwargs)` 和非法值，记录哪些成功、哪些抛错，并对照 `torch/nn/modules/module.py:1823-1838`。
3. **模式优先级实验**：叠加两个 `TorchFunctionMode`，让外层返回 `NotImplemented`，内层记录事件并转发；再对 `TorchDispatchMode` 做同样实验。解释两种协议在“回退到下一层”上的差异。
4. **wrapper subclass 别名实验**：为 `TraceLogTensor` 增加 `view` 或 `transpose` 场景，记录 `__tensor_flatten__` 与 `__tensor_unflatten__` 被调用的次数；然后尝试在 `__tensor_unflatten__` 里忽略 `outer_size`/`outer_stride`，观察编译或运行时断言是否触发。
5. **state_dict 迁移练习**：写一个 `nn.Module` 子类，覆写 `_save_to_state_dict` 与 `_load_from_state_dict`，存下 `version=1` 的旧键名，并在加载时迁移到新键名；用 `strict=True` 验证旧 checkpoint 仍可加载。

## 本章重点整理

- `Module.__call__` 绑定 `_wrapped_call_impl`：优先编译包装器，否则进 `_call_impl`；有 hook 时按“全局 pre → 本地 pre → forward → post → backward hook”执行。
- 无 hook 快路径会直接调用 forward；`is_compiling()` 分支与 `always_call` 处理保证编译路径下的 hook 语义（`torch/nn/modules/module.py:1799`、`:1893`）。
- `state_dict` 只保存参数、persistent buffer 与 extra state；non-persistent buffer 被排除；加载时 `strict` 决定缺失/多余键是报错还是返回列表。
- parametrization 通过动态子类和属性 property 改写访问语义，原始张量存入 `parametrizations.<name>.original`；`functional_call` 用临时 swap 实现函数式调用，并对 JIT/`DataParallel` 明确拒绝。
- `__torch_function__` 拦截 Python API，`__torch_dispatch__` 拦截 ATen 算子；`TorchFunctionMode` 与 `TorchDispatchMode` 分别提供动态作用域模式。
- `TorchDispatchMode` 默认通过 `_disable_dynamo` 跳过 `__torch_dispatch__` 帧内编译，这是模式与 `torch.compile` 交互的关键边界。
- wrapper subclass 在 eager 可运行不等于可编译；traceable wrapper 需要 flatten/unflatten 协议与可追踪的 dispatch、别名语义，协议存在只是必要条件。

## 自我检核

- [ ] 能不打开源码画出 `model(x) → _wrapped_call_impl → _call_impl → hook → forward → hook` 的路径，并指出无 hook 快路径。
- [ ] 能解释 `register_buffer(..., persistent=False)` 与 `parametrizations.weight.original` 对 `state_dict` 键空间的不同影响。
- [ ] 能说出 `functional_call` 为什么拒绝 JIT/`DataParallel`，以及 `_reparametrize_module` 的恢复逻辑在哪里。
- [ ] 能区分 `__torch_function__` 与 `__torch_dispatch__` 的观测层次，并解释 `F.relu` 与 `aten.relu.default` 的对应关系。
- [ ] 能解释为什么普通 wrapper subclass 在 `fullgraph=True` 下失败，而补齐 `__tensor_flatten__`/`__tensor_unflatten__` 后可以通过。
- [ ] 能说出 `TorchDispatchMode` 默认 `_should_skip_dynamo` 的位置与含义，并知道如何验证它是否影响了编译行为。

## 延伸阅读

- **本地 `torch/nn/modules/module.py:1787-1935`**：调用分流、hook 循环与 `__getstate__` 的完整实现。重点读 `_call_impl` 中 pre-hook 返回契约与 post-hook 改写 `result` 的位置；与本章实验对照。
- **本地 `torch/overrides.py:1754-1890` 与 `:2162-2205`**：NEP-0018 的 overloaded args 优先级、`handle_torch_function` 与 `TorchFunctionMode`。读完能理解为什么多类型运算会选某一个 `__torch_function__`，以及模式为何要压栈。
- **本地 `torch/utils/_python_dispatch.py:93-250` 与 `:482-626`**：`TorchDispatchMode` 的默认 Dynamo 跳过策略、`TraceableWrapperSubclass` 协议与 `transform_subclass`。这是自定义 Tensor 子类维护者的必读入口。
- **PyTorch Docs — Extending PyTorch（官方）**：https://pytorch.org/docs/stable/notes/extending.html 。读 `__torch_function__`、subclass 与 dispatch mode 章节，建立使用者视角；再回到本章源码确认边界。
- **本地 `torch/nn/utils/parametrize.py:344-465`**：`_inject_new_class`、`_inject_property` 与 `register_parametrization`。重点看 property 的 getter/setter 如何改写访问语义，以及为何整模块 pickle 被拒绝。

→ 下一章：[Ch 15 — 序列化安全边界：zip 格式、state_dict 与 BC](./15-serialization-weights-only-and-bc.md)
