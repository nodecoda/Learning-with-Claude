# Ch 29 — 调试、自省与测试：profiler、FX graph、TorchDispatchMode、torch.testing

> **目标**：用三层工具看清一次 PyTorch 调用：`torch.profiler` 收集运行时事件，FX 捕获计算图，`TorchDispatchMode` / `TorchFunctionMode` / `__torch_function__` 定位 Python 与 ATen 边界；再用 `torch.testing.assert_close` 与 `pytest` 把行为固化成可重复测试。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU；`pytest` 9.2.0。贴出的输出来自本机同一 venv 的真实运行。

## 为什么需要这个？

训练脚本出问题时，单靠打印 tensor 的 shape 和值，通常只能看到“输入不对、输出不对”，看不到中间发生了什么。慢可能来自某层 `addmm`、profiler 采集本身，或 CUDA 异步执行下被误读的 CPU 计时；数值不一致可能来自广播把一个 `(2, 2)` 和 `(1,)` 当成合法输入；`torch.compile` 或 `torch.export` 失败，则可能是 Python 控制流在某个点偷偷断了图。

这些问题需要四种互补的观察面：

1. **时间花在哪**：`torch.profiler` 记录算子事件、调用次数、输入 shape、内存与可导出的 trace。
2. **模型被捕获成什么图**：`torch.fx.symbolic_trace` 保留模块调用层级，`make_fx` 记录实际执行到的 ATen 算子。
3. **在哪一层拦截或改写算子**：`TorchDispatchMode` 在 Dispatcher/ATen 边界工作；`TorchFunctionMode` 与 Tensor 子类的 `__torch_function__` 在 Python API 层工作。
4. **如何证明改动没有破坏语义**：`torch.testing.assert_close` 检查 shape/dtype/device/容差，`pytest` 负责组织、参数化与失败复现。

在这些工具出现前，常见做法是手写计时、monkey-patch 函数、在测试里写 `assert torch.allclose(...)`。手写计时常把编译、首次分配和热身后的耗时混在一起；单个计时器看不到嵌套调用；`allclose` 会广播 shape，也允许意外的 dtype 转换，让测试放过真实 bug。工具本身也有代价：profiler 和 dispatch mode 都会改变执行路径。**观察工具用于定位，不能把带观察工具时的耗时直接当生产性能。**

> Dispatcher 和 dispatch key 的层次见 [Ch 02 — Dispatcher 与算子注册](./02-dispatcher-and-operator-registration.md)；Dynamo 的 graph break 与 `torch.compile` 边界见 [Ch 22 — torch.compile 边界](./22-torch-compile-boundary.md)；`ExportedProgram` 与导出的图见 [Ch 27 — 模型导出与互操作](./27-model-export-and-interop.md)。

## 先建立直觉

一次 `model(x)` 调用可以沿着三条水平线被观察：最上面是 Python 函数调用，中间是 Dispatcher 选中的 ATen 算子，最下面是运行时记录下来的事件。越往下，信息越接近执行；越往上，越接近你写的代码。

```text
Python:  y = (x @ W1).relu() + b      nn.Linear -> nn.ReLU
   │
   ├─[A] Python API 层
   │      TorchFunctionMode / Tensor.__torch_function__
   │      FX symbolic_trace（保留 nn.Module 调用树）
   │
   ├─[B] ATen / Dispatcher 层（Ch 02）
   │      aten::matmul -> aten::relu -> aten::add
   │      make_fx、TorchDispatchMode / __torch_dispatch__
   │
   └─[C] 运行时事件层
          torch.profiler：op 事件、输入 shape、CPU/CUDA activity
          （本机只有 CPU activity；CUDA/Kineto 部分为 guided）
```

用三个具体问题记住这三层：

- `TorchDispatchMode` 收到的是 `aten.mm.default` 这样的 **ATen 算子重载名**；`TorchFunctionMode` 收到的是 `matmul`、`relu`、`add` 这样的 **Python 调用名**。
- `symbolic_trace` 的图里保留 `call_module[target=fc]`；`make_fx` 的图里是 `call_function[target=torch.ops.aten.mm.default]`。
- `profiler` 不负责解释模型结构，它把一次运行拆成带时间戳的事件，帮你确认“究竟是哪个节点慢、被调用了几次”。

## torch.profiler：把一次调用拆成事件

`torch.profiler.profile` 是上下文管理器。`activities` 选择要采集的 activity；本机 CPU-only 构建的 `supported_activities()` 实测为 `{<ProfilerActivity.CPU: 0>}`。下面的脚本把一个小 MLP 连跑 6 步，用 `schedule` 只采集其中 2 步，打印聚合表，并导出一份 Chrome trace。完整脚本见 `ml/pytorch/code/29_01_profiler.py`，这里保留最小可读版本。

```python
import json, os, tempfile
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function, schedule

torch.manual_seed(0)
x, model = torch.randn(32, 64), nn.Sequential(
    nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 16)).eval()
def step():
    with torch.inference_mode(), record_function("inference_step"):
        return (model(x) * 2).sum()
with tempfile.TemporaryDirectory() as tmp:
    trace = os.path.join(tmp, "trace.json")
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True,
                 profile_memory=True,
                 schedule=schedule(wait=1, warmup=1, active=2, repeat=1)) as prof:
        for _ in range(6):
            step()
            prof.step()
    print(prof.key_averages(group_by_input_shape=True).table(
        sort_by="cpu_time_total", row_limit=6))
    prof.export_chrome_trace(trace)
    events = json.load(open(trace))["traceEvents"]
    print("trace bytes:", os.path.getsize(trace))
    print("events:", len(events), "cpu_op:", sum(e.get("cat") == "cpu_op" for e in events))
```

本机一次运行输出（省略 stderr 的 USDT `profiler_start/stop` 日志；时间是该次共享 CPU 条件下的示例，不是性能结论）：

```text
-----------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ----------------------------------------  
                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg       CPU Mem  Self CPU Mem    # of Calls                              Input Shapes  
-----------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ----------------------------------------  
          ProfilerStep*        15.43%      53.901us       100.00%     349.427us     174.713us           0 B          -8 B             2                                        []  
         inference_step        33.08%     115.576us        84.57%     295.526us     147.763us           8 B     -72.00 KB             2                                        []  
           aten::linear         3.09%      10.785us        22.61%      79.008us      39.504us      32.00 KB           0 B             2              [[32, 64], [128, 64], [128]]  
            aten::addmm         9.09%      31.749us        12.59%      43.991us      21.996us      32.00 KB      32.00 KB             2      [[128], [32, 64], [64, 128], [], []]  
           aten::linear         0.89%       3.116us        10.46%      36.537us      18.269us       4.00 KB           0 B             2              [[32, 128], [16, 128], [16]]  
              aten::mul         4.83%      16.861us         9.61%      33.572us      16.786us       4.00 KB       3.99 KB             2                            [[32, 16], []]  
-----------------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ------------  ----------------------------------------  
Self CPU time total: 349.427us

trace bytes: 37888
events: 105 cpu_op: 62
```

读这张表时抓住四点：

- **`Self CPU` 与 `CPU total` 不是同一件事**：`aten::linear` 的 `CPU total` 包含它下面的 `aten::addmm`，所以 total 大于 self；排查“哪一个叶子算子贵”看 self，排查“这个模块整体占多少”看 total，并顺着层级往下钻。只盯 self 会漏掉被拆成多个子事件的高层算子。
- **`record_shapes=True`** 多出 `Input Shapes` 列；源码注释说明它会临时持有 tensor 引用，可能阻止依赖引用计数的优化并产生额外开销。**`profile_memory=True`** 增加 `CPU Mem` / `Self CPU Mem` 列，同样有采集成本。定位结构时再开它们。
- **`schedule(wait=1, warmup=1, active=2, repeat=1)`** 把长任务切成周期：先跳过等待步、做 warmup，再只记录 active 步，避免把整段训练都纳入 trace。`prof.step()` 推进周期；本脚本调用 6 次，实际记录 2 个 `ProfilerStep*`。
- **`export_chrome_trace`** 写出 JSON trace。脚本实测 105 个事件，其中 62 个 `cat` 为 `cpu_op`；这种文件可交给 Trace Event 查看器逐条看时间线。表适合快速筛选，trace 适合看依赖和耗时重叠。

**CUDA 部分为 guided（本机无 GPU，未实测）**：在有 GPU 的环境中，profiler 还会通过 CUPTI/Kineto 收集 CUDA kernel 事件。由于 CUDA 启动是异步的，CPU 侧的算子时间往往只覆盖 launch，不代表 kernel 在设备上执行完的时间；需要看 CUDA 事件视图，并在做墙钟基准前同步设备。不要把本章 CPU 表中“某个 op 的 CPU total”直接当成 GPU 上的端到端耗时。

## FX graph：symbolic_trace 与 make_fx

FX 把一个可调用的 Python 函数变成由节点组成的有向无环图，再包回 `GraphModule`。它有两个风格不同的入口：

- `torch.fx.symbolic_trace(module_or_fn)`：用 `Proxy` 包住输入，执行 Python 的 `forward`，把 `nn.Module` 调用记录成 `call_module` 节点。它保留模块层级，方便做模块替换、图级改写和调试。
- `torch.fx.experimental.proxy_tensor.make_fx(fn)(*args)`：用 Python dispatch 机制记录实际执行到的 ATen 算子，默认产出扁平的 `call_function` 节点。它更接近算子级 IR，`torch.export` 和编译链路会用到这一层的思路。

下面把两个入口放在同一段脚本里，并故意加入一个数据依赖分支和一个 `.item()` 读取。

```python
import torch
import torch.nn as nn
from torch.fx.experimental.proxy_tensor import make_fx

class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc, self.act = nn.Linear(4, 3), nn.ReLU()
    def forward(self, x):
        return self.act(self.fc(x))
torch.manual_seed(0)
x, model = torch.randn(2, 4), Toy().eval()
gm = torch.fx.symbolic_trace(model)
print(gm.graph)
print("matches eager:", torch.allclose(gm(x), model(x)))

def branch(x):
    if x.sum() > 0:
        return x + 1
    return x - 1
try:
    torch.fx.symbolic_trace(branch)
except Exception as exc:
    print("trace:", type(exc).__name__, exc)

def fn(t):
    return torch.relu(t @ torch.ones(4, 3)) + 1.0
print(make_fx(fn)(x).graph)
def dyn(t):
    return t.reshape(t.shape[0], -1).sum(dim=1)
print(make_fx(dyn, tracing_mode="symbolic")(torch.randn(3, 4)).graph)
def dd(t):
    return t * t.sum().item()
try:
    make_fx(dd)(x)
except Exception as exc:
    print("data-dependent:", type(exc).__name__, str(exc).split(" - ")[0])
```

本机实测输出：

```text
graph():
    %x : [num_users=1] = placeholder[target=x]
    %fc : [num_users=1] = call_module[target=fc](args = (%x,), kwargs = {})
    %act : [num_users=1] = call_module[target=act](args = (%fc,), kwargs = {})
    return act
matches eager: True
trace: TraceError symbolically traced variables cannot be used as inputs to control flow
graph():
    %t_1 : [num_users=1] = placeholder[target=t_1]
    %ones : [num_users=1] = call_function[target=torch.ops.aten.ones.default](args = ([4, 3],), kwargs = {device: cpu, pin_memory: False})
    %mm : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%t_1, %ones), kwargs = {})
    %relu : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%mm,), kwargs = {})
    %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu, 1.0), kwargs = {})
    return add
graph():
    %t_1 : [num_users=2] = placeholder[target=t_1]
    %sym_size_int_1 : [num_users=1] = call_function[target=torch.ops.aten.sym_size.int](args = (%t_1, 0), kwargs = {})
    %view : [num_users=1] = call_function[target=torch.ops.aten.view.default](args = (%t_1, [%sym_size_int_1, -1]), kwargs = {})
    %sum_1 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view, [1]), kwargs = {})
    return sum_1
data-dependent: RuntimeError It appears that you're trying to get value out of a tracing tensor with aten._local_scalar_dense.default
```

这四段输出对应四个不同事实：

- **`symbolic_trace` 保留模块边界**：`fc` 和 `act` 是 `call_module` 节点；生成的图与 eager 输出 `torch.allclose` 为 `True`。`gm.code` 是重新生成的 Python `forward`，不是原始源码字符串，但语义相同。Node 层面没有展开 `Linear` 内部的 `aten::addmm`，这正是模块级改写需要的粒度。
- **数据依赖控制流不能直接追踪**：`if x.sum() > 0` 需要把 `Proxy` 转成 Python `bool`，而符号值无法决定走哪条分支，因此抛出真实的 `TraceError: symbolically traced variables cannot be used as inputs to control flow`。要导出或图编译，需改成 `torch.where` 等张量算子；这也解释了为什么 `torch.export` 要求消除 Python 分支。
- **`make_fx` 记录 ATen 算子**：`t @ torch.ones(4, 3)` 变成 `aten.mm.default`，`relu` 和加法也各自成为 `call_function` 节点。与 `symbolic_trace` 相比，它丢失了 `fc` / `act` 模块名，但得到了更接近后端和导出的规范化算子图。
- **动态 shape 能进入图里**：`tracing_mode="symbolic"` 把 `t.shape[0]` 变成 `aten.sym_size.int` 节点，再喂给 `view`。注意源码文档把该模式标为兼容性入口：它默认把所有维度变成带约束假设的 backed symbolic size，官方建议在需要显式动态 shape 时优先使用 `tracing_mode="fake"` 配合 `dynamic_shapes`，或使用 [Ch 27](./27-model-export-and-interop.md) 的 `torch.export.Dim`。数据依赖的 `.item()` 则在 `make_fx` 中触发 `aten._local_scalar_dense.default` 报错，因为追踪器不能把一个符号 tensor 当作具体 Python 数值继续执行。

## TorchDispatchMode、TorchFunctionMode 与 `__torch_function__`

如果要把拦截器放进已有代码，而不逐个修改 tensor 子类，可以用两个上下文管理器。它们的粒度不同：

- `TorchDispatchMode` 实现 `__torch_dispatch__`，在 Dispatcher 处拦截 ATen 算子；`func` 是 `OpOverload`，例如 `aten.mm.default`。
- `TorchFunctionMode` 实现 `__torch_function__`，在 Python API 层拦截；`func` 常是 `torch.matmul`、`torch.relu` 或 `Tensor.add` 这类对象。
- Tensor 子类实现 `__torch_function__`，让涉及该子类的调用走自定义路径，并保留子类返回类型。

```python
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

class LogDispatch(TorchDispatchMode):
    def __init__(self):
        self.calls = []
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls.append(str(func))
        return func(*args, **(kwargs or {}))

class LogFunction(TorchFunctionMode):
    def __init__(self):
        self.calls = []
    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.calls.append(getattr(func, "__name__", str(func)))
        return func(*args, **(kwargs or {}))

class LoggedTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        print("subclass saw:", getattr(func, "__name__", func))
        return super().__torch_function__(func, types, args, kwargs or {})
x, y = torch.randn(2, 4), torch.randn(4, 2)
dm = LogDispatch()
with dm:
    _ = (x @ y).relu() + 1.0
print("dispatch:", dm.calls)
fm = LogFunction()
with fm:
    _ = (x @ y).relu() + 1.0
print("function:", fm.calls)
out = LoggedTensor(torch.randn(2, 2)) + 1
print("type:", type(out).__name__)
```

本机实测输出：

```text
dispatch: ['aten.mm.default', 'aten.relu.default', 'aten.add.Tensor']
function: ['matmul', 'relu', 'add']
subclass saw: add
type: LoggedTensor
```

同一个表达式 `(x @ y).relu() + 1.0`，在 dispatch 层看到的是 `aten.mm.default`、`aten.relu.default`、`aten.add.Tensor`；在 Python function 层看到的是 `matmul`、`relu`、`add`。差异来自观察点，不是哪一个“抓漏了”。`TorchDispatchMode` 适合观察和改写算子级行为，`TorchFunctionMode` 适合模拟 API 语义或处理不经过真实 tensor 的调用。两者都必须**正确转发并返回结果**：mode 里的 `func(*args, **(kwargs or {}))` 是拦截器能继续工作的前提。
`TorchDispatchMode` 与 Tensor 子类还有一个实际区别：子类只能拦到“参数里有该子类实例”的调用，而 mode 能覆盖当前动态作用域里的所有 ATen 调用，包括不需要 tensor 输入的工厂函数。独立 mode 之间按栈组合，源码在 `torch/utils/_python_dispatch.py` 的 `TorchDispatchMode` 文档里说明了这一点。拦截器每次调用都要进入 Python 回调，因此**不要在开启 mode 时做性能结论**；它还会改变算子分发路径，定位完后应退出作用域再跑基准。

## 底层机制：三层观察点

| 观察层 | 入口 | 看到的对象 | 本章工具 | 适合回答 |
|---|---|---|---|---|
| Python API | `TorchFunctionMode.__torch_function__`、`Tensor.__torch_function__` | `matmul`、`relu`、`add`、模块调用 | `symbolic_trace`、`TorchFunctionMode` | 哪个 Python API / 模块被调用？ |
| Dispatcher / ATen | `TorchDispatchMode.__torch_dispatch__`、`make_fx` | `aten.mm.default`、`aten.add.Tensor` | `make_fx`、`TorchDispatchMode` | 规范化算子是什么？在 dispatch 之前/之后发生了什么？ |
| 运行时事件 | profiler 回调、Kineto 事件 | 事件名称、`cat`、时间戳、输入 shape | `torch.profiler` | 哪一个事件被调用、耗时和调用次数是多少？ |

`symbolic_trace` 的实现位于 `torch/fx/_symbolic_trace.py`：`Tracer.trace` 用 `Proxy` 替换输入，遍历 `nn.Module.__call__`，遇到叶子模块就生成 `call_module`，遇到可包装函数就生成 `call_function`。`make_fx` 则用 `torch/fx/experimental/proxy_tensor.py` 的 `PythonKeyTracer` 与 dispatch 拦截记录实际算子，因此输出更扁平。`TorchDispatchMode` 的 `__enter__` 把 mode 压栈，`__exit__` 弹栈；`TorchFunctionMode` 也通过 `_push_mode` / `_pop_mode` 管理同一类动态作用域。`torch._dynamo` 位于更上层，它分析 Python 字节码并把代码捕获成 FX 图；后面的「进阶」一节会用 `explain` 看它如何报告 graph break（完整机制回到 [Ch 22](./22-torch-compile-boundary.md)）。

## torch.testing：assert_close 与 torch.allclose

测试里常见的 `torch.allclose` 返回一个 `bool`，适合做快速判断；`torch.testing.assert_close` 是断言函数，会先检查结构属性，再按 dtype 对应的默认容差比较，失败时给出具体差异。下面把两者最容易混淆的四类边界放在一起。

```python
import torch

def fail(label, fn):
    try:
        fn()
    except Exception as exc:
        print(label, type(exc).__name__, str(exc).splitlines()[0])
a, b = torch.ones(2, 2), torch.ones(1)
print("allclose broadcast:", torch.allclose(a, b))
fail("assert_close shape:", lambda: torch.testing.assert_close(a, b))
x, y = torch.tensor([1.0]), torch.tensor([1.000011])
print("allclose 1.000011:", torch.allclose(x, y))
torch.testing.assert_close(x, y)
print("assert_close 1.000011: passed")
i, f = torch.tensor([1, 2, 3]), torch.tensor([1.0, 2.0, 3.0])
fail("allclose dtype:", lambda: torch.allclose(i, f))
fail("assert_close dtype:", lambda: torch.testing.assert_close(i, f))
n = torch.tensor([float("nan")])
print("allclose nan:", torch.allclose(n, n))
fail("assert_close nan:", lambda: torch.testing.assert_close(n, n))
torch.testing.assert_close(n, n, equal_nan=True)
fail("partial tol:", lambda: torch.testing.assert_close(x, y, rtol=1e-3))
```

本机实测输出：

```text
allclose broadcast: True
assert_close shape: AssertionError The values for attribute 'shape' do not match: torch.Size([2, 2]) != torch.Size([1]).
allclose 1.000011: False
assert_close 1.000011: passed
allclose dtype: RuntimeError Long did not match Float
assert_close dtype: AssertionError The values for attribute 'dtype' do not match: torch.int64 != torch.float32.
allclose nan: False
assert_close nan: AssertionError Tensor-likes are not close!
partial tol: ValueError Both 'rtol' and 'atol' must be either specified or omitted, but got no atol.
```

这些差异都能从实现与文档直接解释：

- **比较公式**：`torch.testing.assert_close` 文档给出 `|actual - expected| <= atol + rtol * |expected|`。`allclose` 也使用类似公式，但默认值是 `rtol=1e-5, atol=1e-8`（从本机 `torch.allclose.__doc__` 测得），而 `assert_close` 对 float32 使用 `rtol=1.3e-6, atol=1e-5`。因此 diff 为 `1.0967e-5` 的 `1.0` 与 `1.000011`：`allclose` 的允许误差约为 `1.00001e-5`，返回 `False`；`assert_close` 的允许误差约为 `1.13e-5`，通过。
- **shape**：`allclose` 走广播，所以 `(2, 2)` 与 `(1,)` 比较返回 `True`。`assert_close` 先要求 shape 完全一致，否则报 `The values for attribute 'shape' do not match`。测试若依赖 `allclose`，会把模型错误广播掩盖掉。
- **dtype 与属性**：`assert_close` 默认检查 `check_device=True`、`check_dtype=True`、`check_layout=True`；`allclose` 在 CPU 上遇到 `int64` 与 `float32` 时触发 `RuntimeError: Long did not match Float`。确有需要时，显式传 `check_dtype=False`，不要依赖隐式转换。
- **NaN 与容差参数**：两者默认都把 NaN 判为不相等；`equal_nan=True` 才把 NaN 位置视为相等。`assert_close` 的 `rtol` 与 `atol` 必须同时省略或同时指定，只给 `rtol` 会得到实测的 `ValueError`。

本机 `torch/testing/_comparison.py` 的 `_DTYPE_PRECISIONS` 给出以下默认值（`29_03_testing_helpers.py` 也通过失败消息验证了对应上限）：

| dtype | `rtol` | `atol` |
|---|---:|---:|
| `float16` | `1e-3` | `1e-5` |
| `bfloat16` | `1.6e-2` | `1e-5` |
| `float32` | `1.3e-6` | `1e-5` |
| `float64` | `1e-7` | `1e-7` |

需要造测试输入时，`torch.testing.make_tensor` 能按 shape、dtype、device 生成值，并可指定区间和非连续布局：

```python
import torch

torch.manual_seed(0)
t = torch.testing.make_tensor((2, 3), dtype=torch.float32, device="cpu")
print(t)
print(torch.testing.make_tensor((2, 3), dtype=torch.int64, device="cpu", low=-2, high=3))
nc = torch.testing.make_tensor((2, 3), dtype=torch.float32, device="cpu", noncontiguous=True)
print("stride:", nc.stride(), "contiguous:", nc.is_contiguous())
```

本机实测输出：

```text
tensor([[-0.0674,  4.8280, -7.4074],
        [-6.6235, -3.4664,  2.4134]])
tensor([[ 0,  1,  0],
        [ 1, -1, -1]])
stride: (6, 2) contiguous: False
```

`make_tensor` 适合验证 shape、dtype、device、非连续 stride 等性质；同一个 `torch.manual_seed` 会复现同一组值。如果测试关心具体数值，直接写 `torch.tensor([...])` 更易读，也不会把随机生成器的细节当作语义契约。

## pytest 风格测试

把上面的观察写成测试文件，用 `pytest` 收集并运行。默认收集规则包括文件名 `test_*.py` 或 `*_test.py`、函数名 `test_*`、类名 `Test*`；本文件用 `*_test.py` 后缀，放在 `ml/pytorch/code/`。`@pytest.mark.parametrize` 把三种 batch 展开成三个独立用例，`pytest.raises(..., match=...)` 用正则匹配真实异常消息。

`ml/pytorch/code/29_04_pytest_demo_test.py` 的完整内容：

```python
import pytest
import torch
import torch.nn as nn

class TinyLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)
    def forward(self, x):
        return self.fc(x)

def make_module():
    torch.manual_seed(0)
    return TinyLinear().eval()

def test_linear_matches_manual_matmul():
    module = make_module()
    x = torch.testing.make_tensor((3, 4), dtype=torch.float32, device="cpu")
    torch.testing.assert_close(module(x), x @ module.fc.weight.T + module.fc.bias)

@pytest.mark.parametrize("batch", [1, 4, 7])
def test_export_matches_eager(batch):
    module = make_module()
    x = torch.testing.make_tensor((batch, 4), dtype=torch.float32, device="cpu")
    ep = torch.export.export(module, (x,))
    with torch.inference_mode():
        torch.testing.assert_close(ep.module()(x), module(x))
def test_inference_tensor_cannot_be_saved_for_backward():
    with torch.inference_mode():
        inference_tensor = torch.ones(3)
    weight = torch.ones(3, requires_grad=True)
    with pytest.raises(RuntimeError, match="Inference tensors cannot be saved for backward"):
        (weight * inference_tensor).sum().backward()
def test_assert_close_rejects_shape_broadcast():
    with pytest.raises(AssertionError, match="shape"):
        torch.testing.assert_close(torch.ones(2, 2), torch.ones(1))
    assert torch.allclose(torch.ones(2, 2), torch.ones(1))
```

从仓库根目录运行：

```bash
.scratch/pytorch-env/bin/python -m pytest -q ml/pytorch/code/29_04_pytest_demo_test.py
```

本机实测输出（耗时为一次运行，受负载影响）：

```text
......                                                                   [100%]
6 passed in 1.92s
```

6 个测试项来自：1 个手算 matmul 对照 + `parametrize` 的 3 个 batch 导出对照 + 1 个 inference tensor 反向报错 + 1 个 `assert_close` 拒绝广播。这个组合覆盖了本章的三类断言：**数值对照**（`assert_close`）、**异常契约**（`inference_mode` 张量不能进入 backward）和**负例行为**（`assert_close` 拒绝 `allclose` 接受的广播）。测试函数尽量小，失败时 pytest 会直接指出是哪一个 batch 或哪一条断言。

## 踩雷集锦

1. **错误直觉：`CPU total` 就是 CUDA kernel 的执行时间。** 正确认识：本机只有 CPU activity。在 CUDA 上，CPU 计时覆盖的是 host 调用/launch，设备执行异步进行；需要查看 CUDA 事件并同步后再做墙钟测量。把 CPU total 当 GPU kernel 时间，会得出完全相反的性能判断。
2. **错误直觉：只看 `Self CPU` 就够了。** 正确认识：self 时间排除子事件，适合定位叶子算子；高层模块的时间主要在 total 里。本章的 `aten::linear` total 大于 self，因为其下还有 `aten::addmm`。判断“整体慢不慢”和“哪个算子慢”要用不同列。
3. **错误直觉：开着 profiler 可以直接测性能。** 正确认识：`record_shapes=True` 会临时持有 tensor 引用，`profile_memory=True` 也增加采集开销；`schedule` 是为了限制记录窗口，不是消除开销。定位问题和跑基准要分开，基准时关闭不需要的采集器。
4. **错误直觉：`symbolic_trace` 能处理任意 Python 模型。** 正确认识：它按 Python 实际执行路径追踪，遇到 `if x.sum() > 0` 这样的数据依赖分支会抛 `TraceError`。要图捕获，就把分支改写成张量算子，或接受 graph break；图捕获不能保留任意运行时控制流。
5. **错误直觉：`symbolic_trace` 与 `make_fx` 可以互相替代。** 正确认识：前者保留 `call_module` 模块层级，适合模块级变换；后者记录扁平 ATen `call_function`，适合算子级分析。`make_fx(..., tracing_mode="symbolic")` 还有 backed symbolic size 的兼容性语义，显式动态 shape 应优先考虑 `fake` + `dynamic_shapes` 或 `torch.export.Dim`。
6. **错误直觉：`TorchDispatchMode` 只是“无成本日志”。** 正确认识：它把每个 ATen 算子送进 Python 回调，带来开销并改变分发路径；拦截器还必须转发参数和返回值。诊断完要退出 mode 再跑性能测试。
7. **错误直觉：测试里 `torch.allclose` 和 `assert_close` 等价。** 正确认识：`allclose` 会广播 shape 且使用不同默认容差；`assert_close` 默认严格检查 shape、dtype、device、layout，并给出可读失败消息。除非测试明确要允许广播，否则用 `assert_close`。
8. **错误直觉：pytest 会收集目录里的任意 `.py`。** 正确认识：默认只匹配 `test_*.py` / `*_test.py`，函数匹配 `test_*`。文件名或函数名前缀不对，测试不会被执行；从仓库根目录运行并查看 `collected N items` 能避免“假通过”。

## 进阶：再往深一层

遇到 `torch.compile` 不生效，先分清是“图没抓到”还是“抓到了但优化不好”。`torch._dynamo.explain` 是 Ch 22 介绍的诊断入口：它让 Dynamo 捕获一次并返回 `ExplainOutput`，列出 `graph_count`、`graph_break_count`、`break_reasons`、`ops_per_graph` 等字段。本机 2.16 中它返回对象，不是旧代码示例里的可解包元组。

```python
import torch
from torch._dynamo import explain

def f(x):
    if x.sum().item() > 0:
        return x + 1
    return x - 1
out = explain(f)(torch.ones(2))
print(type(out).__name__)
print("graphs:", out.graph_count, "breaks:", out.graph_break_count)
print("reason:", out.break_reasons[0].reason.splitlines()[0])
```

本机实测输出（stderr 会有 Dynamo graph-break 日志，这里省略）：

```text
ExplainOutput
graphs: 2 breaks: 1
reason: Unsupported Tensor.item() call with capture_scalar_outputs=False
```

`graphs: 2, breaks: 1` 说明函数被切成两块图；`reason` 给出了 `Tensor.item()` 在 `capture_scalar_outputs=False` 下的 graph break。这个问题与 FX 的 `TraceError` 同源，但 Dynamo 的态度是“断开后继续执行”，而不是像 `symbolic_trace` 那样直接失败。完整编译边界、后端与重编译问题回到 [Ch 22](./22-torch-compile-boundary.md)；导出到交付格式则见 [Ch 27](./27-model-export-and-interop.md)。

另外两条进阶路线：

- **从 trace 看时间线**：`export_chrome_trace` 生成的 JSON 里，本章脚本只检查了 `traceEvents` 和 `cat == "cpu_op"`。实际排查时，可以在 Trace Event 查看器里看事件嵌套、同线程序列和 `record_function` 标记的 `inference_step`。若同时记录 CUDA activity，要对照 host launch 与设备 kernel 的时间线（本机 guided）。
- **把诊断变成回归测试**：把“某层输出匹配手工公式”“导出图与 eager 一致”“特定输入应抛某异常”写成 pytest 用例，而不是只留一个一次性脚本。测试覆盖形状、dtype 和异常契约，性能结论则用独立基准脚本并注明线程、warmup 和设备条件。

## 动手练习

1. 修改 `29_01_profiler.py` 的 schedule 为 `wait=0, warmup=1, active=1, repeat=2`，让循环跑 4 步；观察 `ProfilerStep*` 的次数，并说明 `wait`、`warmup`、`active`、`repeat` 各自跳过了哪一步。
2. 把 `branch` 函数里的 `if x.sum() > 0` 改写成 `torch.where(x.sum() > 0, x + 1, x - 1)`，重新运行 `symbolic_trace` 与 `make_fx`，比较两个图里分别出现了哪些节点。
3. 给 `LogDispatch` 加一个“只记录、不转发”的错误版本，观察递归或错误结果；再恢复 `return func(*args, **(kwargs or {}))`，解释为什么拦截器必须有出口。
4. 在 `29_04_pytest_demo_test.py` 里增加一个参数化测试，检查 `torch.testing.make_tensor(..., dtype=torch.float32, device="cpu")` 的 shape、dtype 和 `is_contiguous()`，并用 `pytest -q` 确认新用例被收集。

## 本章重点整理

- `torch.profiler` 收集的是**事件**：`activities` 选采集面，`record_shapes` / `profile_memory` 增列也增开销，`schedule` + `step()` 控制采样窗口，`export_chrome_trace` 产出可逐条查看的 JSON。表里要同时看 `Self CPU` 与 `CPU total`。
- `torch.fx.symbolic_trace` 沿 Python 执行路径生成保留 `call_module` 的图；`make_fx` 在每个 ATen 算子处生成扁平的 `call_function` 节点。数据依赖的 Python 分支和 `.item()` 都会打断图捕获，原因不同，报错也不同。
- `TorchDispatchMode` 在 Dispatcher/ATen 层看到 `aten.*` 算子名；`TorchFunctionMode` 与 `__torch_function__` 在 Python API 层看到 `matmul`/`relu`/`add`。所有拦截器都要转发，且会引入开销。
- `torch.testing.assert_close` 默认检查结构属性并按 dtype 使用容差，给出具体差异；`torch.allclose` 更宽松，可能静默接受广播。默认容差以 `_DTYPE_PRECISIONS` 和当前版本源码为准。
- `pytest` 通过命名规则收集测试，`parametrize` 展开参数，`pytest.raises(..., match=...)` 验证异常文本。把数值、结构和异常契约都写成小测试，比一次性打印更能防止回归。
- `torch._dynamo.explain` 与 FX 处于不同层：它报告 Dynamo 捕获时的 graph break；FX 工具则让你直接检查图或算子序列。跨层跳转前先确认自己在看哪一层。

## 自我检核

- [ ] 不看笔记，画出 Python API → Dispatcher/ATen → 运行时事件的三层图，并为每层说出一个工具和一个会看到的名字。
- [ ] 为什么 `symbolic_trace` 遇到 `if x.sum() > 0` 会抛 `TraceError`，而 `make_fx` 遇到 `t * t.sum().item()` 会抛出 `aten._local_scalar_dense` 相关错误？两者分别丢了什么信息？
- [ ] `make_fx` 的 `tracing_mode="symbolic"` 在图中如何表示 `t.shape[0]`？为什么源码建议显式动态 shape 优先用 `fake` + `dynamic_shapes`？
- [ ] 用自己的话解释本章 `aten::linear` 的 self 与 total 为什么不同；如果要找最慢的叶子算子，你会点开哪一列？
- [ ] `allclose((2, 2), (1,))` 为什么返回 `True`，而 `assert_close` 失败？给出一个这会掩盖的真实模型 bug。
- [ ] 为什么 `1.0` 与 `1.000011` 会得到 `allclose=False`、`assert_close` 通过？写出两侧的默认 `rtol`/`atol` 与不等式。
- [ ] `TorchDispatchMode` 与 `TorchFunctionMode` 分别在哪一层拦截？如果忘了 `return func(...)`，会发生什么？
- [ ] 设计一个 pytest 用例，验证 `inference_mode` 中创建的 tensor 不能保存用于 backward，并确保失败时 pytest 能检查异常文字。

## 延伸阅读

- **[PyTorch Profiler — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/profiler.html)**
  - **读哪里**：`torch.profiler.profile` 参数表、`schedule`、`key_averages().table`、`export_chrome_trace`、CUDA activity 与 memory profiling 小节；**学什么 / 关联**：本章的 `record_shapes`、`profile_memory`、schedule 窗口和 trace JSON 都对应这里，CUDA/Kineto 与异步计时部分可作补 GPU 实验的入口。
- **[torch.fx — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/fx.html)**
  - **读哪里**：`symbolic_trace`、`Tracer`、`Proxy`、`GraphModule` 与 `Interpreter`，重点看 leaf module 与 `wrap` 边界；**学什么 / 关联**：解释本章图里的 `call_module[target=fc]`，以及如何自定义 `Tracer` 把模块展开成算子节点。
- **[make_fx — PyTorch 2.16 API](https://docs.pytorch.org/docs/2.16/generated/torch.fx.experimental.proxy_tensor.make_fx.html)**
  - **读哪里**：函数签名、`tracing_mode` 的 `real` / `fake` / `symbolic` 说明与 `pre_dispatch`、`decomposition_table`；**学什么 / 关联**：对应本章 ATen `call_function` 节点，以及为什么 symbolic 模式是兼容性入口、显式动态 shape 更适合 `fake` + `dynamic_shapes`。
- **[torch.testing — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/testing.html)**
  - **读哪里**：`assert_close` 的默认容差表、属性检查开关、`equal_nan`，以及 `make_tensor` 的生成区间与 `noncontiguous` 参数；**学什么 / 关联**：本章 `assert_close` 与 `allclose` 的差异、float32 默认 `rtol/atol`、shape/dtype 检查和 `make_tensor` 输出都能逐项核对。
- **[torch.overrides — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/torch.overrides.html) 与 [`torch/utils/_python_dispatch.py`（v2.16.0 源码）](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/_python_dispatch.py)**
  - **读哪里**：`TorchFunctionMode`、`__torch_function__` 协议、`TorchDispatchMode.__torch_dispatch__` 与 mode stack 的文档字符串，再看 `BaseTorchDispatchMode`；**学什么 / 关联**：本章两个拦截器为何位于不同层、为何要转发，以及 mode 为何能覆盖工厂函数而 Tensor 子类不能。
- **[`torch/testing/_comparison.py`（v2.16.0 源码）](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/testing/_comparison.py)**
  - **读哪里**：`_DTYPE_PRECISIONS`、`get_tolerances`、`assert_close` 的属性和值比较路径（`TensorLikePair`）；**学什么 / 关联**：本章表格中的默认容差、shape/dtype/device/layout 检查顺序，以及 `rtol`/`atol` 必须成对出现的实现。
- **[pytest 官方文档](https://docs.pytest.org/en/stable/)**
  - **读哪里**：Getting started 的 test discovery、`parametrize`、`pytest.raises` 与 `-q` 输出说明；**学什么 / 关联**：解释 `29_04_pytest_demo_test.py` 为什么被收集成 6 个用例，以及如何把本章的异常契约扩成参数化回归测试。

这一章把“观察、抓图、拦截、断言”四套工具连了起来：它们帮你看清执行，但不会替你决定什么行为才正确。下一章转向这些机制在 PyTorch 仓库中的位置：源码目录、wheel 里有什么、测试体系与上游贡献流程。

→ [Ch 30 — 源码地图与上游生态：torch 仓库、test/、CI 与 PR](./30-source-map-and-upstream-ecosystem.md)
