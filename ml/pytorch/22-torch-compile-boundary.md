# Ch 22 — torch.compile 边界：Dynamo、graph break 与 backend 接口

> **目标**：能画出 `torch.compile` 从 Python 字节码到 FX 图、再到 `AOTAutograd` 与后端的三段边界；会用 `torch._dynamo.explain`、`fullgraph=True` 和自定义 backend 判断“哪里进了图、哪里被 graph break、哪里重编译”，并知道本机 CPU Inductor 编译耗时与计时前提。
>
> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，Intel i7-7700（4 物理核 / 8 逻辑核），15 GiB RAM，无 GPU；默认线程数 4，dtype `float32`。Dynamo 行为与报错以本机 2.16.0 实测为准；Inductor 内部 IR、调度和代码生成不在这里重讲，交给 [`compilers/inductor_deep_dive`](../../compilers/inductor_deep_dive/README.md)。

## 为什么需要这个？

Eager PyTorch 每执行一次 Python 语句就分派一次算子：`x @ w.t() + b` 会依次经过 Python 调用、Dispatcher 和 CPU kernel。编译器想做的第一件事，是把这一串逐 op 调用收成一张图，再决定融合、重排或生成代码。问题是：Python 代码不一定是可静态捕获的——它可能读 `.item()` 得到真实数值、按数值走 `if`、调用 `print`、或进入第三方 C++ 扩展。

`torch.compile` 把这件事拆成明确的两层：

- **TorchDynamo** 在 Python 字节码层面捕获一段 frame，产出 FX `GraphModule`；遇到无法捕获的操作就 **graph break**，把函数切成多段图，段与段之间回到 eager Python。
- **后端（backend）** 接收这张图并返回一个可调用对象。默认是 `inductor`，也可以换成 `aot_eager`、`eager` 或自定义函数。

如果只记住“`torch.compile` 会加速”，就会误判边界：一段被 graph break 切碎的函数仍然显示“编译成功”，但大部分代码可能根本没进图；动态 shape 或 Python 分支会触发重编译；首次编译把几十毫秒到几秒的编译时间算进延迟。理解边界的价值在于：**能判断哪些代码真正被捕获、为什么被切、重编译由什么触发，以及什么时候不该编译**。

## 先建立直觉

把一次 `compiled_fn(x)` 想成下面这条流水线。注意两条分界线：Dynamo 与图的边界、后端与可调用对象的边界。

```
Python call: compiled_fn(x)
        │
        ▼
┌───────────────────────────┐
│ TorchDynamo               │  读 Python bytecode，追踪 Tensor/可捕获操作
│  - 捕获 frame             │  遇到 .item()/数据相关分支/禁用函数 → graph break
│  - guard: shape/dtype/... │  不匹配 guard → 重新编译或回退 eager
└──────────────┬────────────┘
               │ FX GraphModule + example_inputs
               ▼
┌───────────────────────────┐
│ AOTAutograd               │  前向图 + 反向图；由后端组合处理
└──────────────┬────────────┘
               ▼
┌───────────────────────────┐
│ backend(gm, example_inputs)│
│  default: inductor        │  其他：aot_eager / eager / 自定义 callable
│  返回 callable            │
└──────────────┬────────────┘
               ▼
       compiled callable 执行
```

一个重要推论：Dynamo 交给 backend 的是 **FX 图**，不是“已经优化好的机器码”。自定义 backend 可以直接遍历 `gm.graph.nodes`，看到 `call_function matmul`、`call_function relu` 这样的节点；至于这些节点如何被 Inductor 降到 loop-level IR、融合、调库或生成 C++，是 Inductor 课程的内容。

> 如果你对 FX 图、Dispatcher 或 autograd 图的区别还不熟，先回看 [Ch 01 — PyTorch 全景](./01-pytorch-architecture-map.md) 与 [Ch 08 — 动态计算图](./08-dynamic-graph-and-backprop.md)。Ch 22 只处理“Python → 图”的捕获与后端接口。

## 入口、默认后端与 fullgraph

`torch.compile` 的常用参数（本机 `inspect.signature` 实测）：

```text
torch.compile(model=None, *, fullgraph=False, dynamic=None, backend=None,
              mode=None, options=None, name=None, disable=False,
              recompile_limit=None, isolate_recompiles=False, dynamic_shapes=None)
```

先看最小用法。完整脚本在 [`code/22_01_compile_basics.py`](./code/22_01_compile_basics.py)。

```python
import torch

def f(x):
    return torch.relu(x * 2.0 + 1.0)

x = torch.randn(4, 8)
print("default backend:", torch.compiler.get_default_backend())
print("in-tree backends:", torch._dynamo.list_backends())

cf = torch.compile(f)
y_eager = f(x)
y_compiled = cf(x)
print("eager is_compiling:", torch.compiler.is_compiling())
print("matches eager:", torch.allclose(y_compiled, y_eager))

cf_full = torch.compile(f, fullgraph=True)
print("fullgraph matches eager:", torch.allclose(cf_full(x), y_eager))
```

本机实测输出（节选）：

```text
default backend: inductor
in-tree backends: ['cudagraphs', 'inductor', 'openxla', 'tvm']
eager is_compiling: False
matches eager: True
fullgraph matches eager: True
```

几个要点：

- `torch.compiler.get_default_backend()` 返回 `inductor`；`torch._dynamo.list_backends()` 只列出当前环境可见的 in-tree backend，列表里出现 `cudagraphs` 不代表本机有 GPU 或能运行它。
- `torch.compiler.is_compiling()` 在普通 eager 调用里是 `False`；它用于区分“当前是否处于 Dynamo/Export 追踪中”，不是“这个函数有没有被 compile 过”。
- `fullgraph=True` 要求整段函数落进单张图；它同时打开 `capture_scalar_outputs` 与 `capture_dynamic_output_shape_ops` 的 unbacked 语义（源码：`torch/_dynamo/variables/tensor.py` 的 `method_item` 注释 “We enable capture_scalar_outputs when full_graph=True by default.”，以及 `torch/_dynamo/eval_frame.py` 中 `torch.compile` 文档）。

再看训练路径：compile 一个 `nn.Module` 后，前向 loss 与所有参数梯度必须和 eager 一致。仍来自 `22_01_compile_basics.py`：

```python
import torch

def make_model():
    return torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 8),
    )

torch.manual_seed(1)
model_eager = make_model()
model_compiled = make_model()
model_compiled.load_state_dict(model_eager.state_dict())
xb = torch.randn(32, 16)

loss_eager = model_eager(xb).pow(2).mean()
loss_eager.backward()

compiled_model = torch.compile(model_compiled)
loss_compiled = compiled_model(xb).pow(2).mean()
loss_compiled.backward()

print("loss close:", torch.allclose(loss_eager, loss_compiled))
print("all param grads close:", all(
    torch.allclose(pe.grad, pc.grad)
    for pe, pc in zip(model_eager.parameters(), model_compiled.parameters())
))
print("num params:", sum(p.numel() for p in model_eager.parameters()))
```

实测输出：

```text
loss close: True
all param grads close: True
num params: 808
```

`808` 来自两层参数：`16*32 + 32 = 544` 与 `32*8 + 8 = 264`。这里验证的是数值一致性，不是速度；编译正确性必须先把这条基准立住。

## graph break：Dynamo 在哪里切图

Dynamo 读的是 Python 字节码，不是 Tensor 计算图。它能追踪张量算子及其元数据，但遇到依赖真实数据的 Python 控制流、无法解释的内建函数或主动跳过的函数时，就会结束当前图的捕获，把控制权交回 Python，再在后续可捕获区域重新开图。这个断点就是 **graph break**。

`torch._dynamo.explain(f)(*args)` 会返回一个包含 `graph_count`、`graph_break_count`、`ops_per_graph`、`break_reasons`、`out_guards`、`compile_times` 的对象。下面的脚本在 [`code/22_02_graph_breaks.py`](./code/22_02_graph_breaks.py)。先看最典型的 `.item()` 与数据相关 `if`：

```python
import logging
import torch

# 屏蔽 Tensor.item() 的重复 warning，仍从 explain 读取真实 break 原因
logging.getLogger("torch._dynamo.variables.tensor").setLevel(logging.ERROR)
x = torch.randn(4, 8)

def f_item(t):
    scale = t.sum().item()
    return t * scale

ex = torch._dynamo.explain(f_item)(x)
print("item:", ex.graph_count, ex.graph_break_count, ex.ops_per_graph)
print("reason:", str(ex.break_reasons[0].reason).splitlines()[0])

def f_if(t):
    if t.sum() > 0:
        return t * 2.0
    return t * -2.0

ex_if = torch._dynamo.explain(f_if)(x)
print("if:", ex_if.graph_count, ex_if.graph_break_count, ex_if.ops_per_graph)
print("reason:", str(ex_if.break_reasons[0].reason).splitlines()[0])
```

实测输出：

```text
item: 2 1 [[], [<built-in function mul>]]
reason: Unsupported Tensor.item() call with capture_scalar_outputs=False
if: 2 1 [[<built-in function gt>], [<built-in function mul>]]
reason: generic_jump TensorVariable()
```

读法：`item` 被切成两张图，第一张图因为没有可留下的张量算子而为空（`[]`），第二张图留下 `mul`；`if` 的第一张图留下 `gt`（比较），第二张图留下所选分支的 `mul`。`ops_per_graph` 的长度就是图的数量，空列表不是 bug，而是断点前只有标量 Python 逻辑。

接下来验证三条“版本相关”的行为——它们在 2.16.0 上与本机实测一致，旧版 PyTorch 可能不同：

**1. `fullgraph=True` 会拒绝 graph break。**

```python
import torch

def f_if(t):
    if t.sum() > 0:
        return t * 2.0
    return t * -2.0

try:
    torch.compile(f_if, fullgraph=True)(torch.randn(4, 8))
except Exception as exc:
    print(type(exc).__name__, str(exc).splitlines()[0])
```

实测输出：

```text
Unsupported Data-dependent branching
```

而 `f_item` 在 `fullgraph=True` 下反而能通过（`shape=(4, 8)`）：因为 `fullgraph=True` 会打开 `capture_scalar_outputs`，`.item()` 被当作图内标量输出捕获，不再切图。源码依据是 `torch/_dynamo/variables/tensor.py` 第 1928 行附近的 `method_item`，以及 `torch/_dynamo/eval_frame.py` 中 `fullgraph` 的参数说明。`capture_scalar_outputs` 的默认值在本机为 `False`（`torch._dynamo.config.capture_scalar_outputs`）；手动设为 `True` 后，`explain` 对 `f_item` 报 `graphs=1 breaks=0`，`ops=[[<built-in function mul>]]`（见 `22_02_graph_breaks.py` 输出）。

**2. `print` 在 2.16 的非 fullgraph 路径下被当作副作用，不增加 `graph_count`；但 `fullgraph=True` 拒绝它。**

```python
import torch

def f_print(t):
    print("  (print side effect ran)")
    return t * 2.0

ex = torch._dynamo.explain(f_print)(torch.randn(4, 8))
print("print:", ex.graph_count, ex.graph_break_count, ex.ops_per_graph)
try:
    torch.compile(f_print, fullgraph=True)(torch.randn(4, 8))
except Exception as exc:
    print("fullgraph:", type(exc).__name__, str(exc).splitlines()[0])
```

实测输出（地址与重复日志省略）：

```text
  (print side effect ran)
print: 1 0 [[<built-in function mul>]]
fullgraph: Unsupported Failed to trace builtin operator
```

副作用在每次调用时仍然执行，但它不在 FX 图里；不要把 `print`、日志或全局状态修改当作可被 Inductor 优化的计算，也不要依赖它在图内的执行顺序。

**3. `.numpy()` 在 2.16 默认 `trace_numpy=True`，可以被追踪；设为 `False` 才出现边界。**

```python
import torch

def f_numpy(t):
    return torch.from_numpy(t.detach().numpy() * 2.0)

x = torch.randn(4, 8)
print("trace_numpy default:", torch._dynamo.config.trace_numpy)
ex = torch._dynamo.explain(f_numpy)(x)
print("numpy default:", ex.graph_count, ex.graph_break_count, ex.ops_per_graph)

old = torch._dynamo.config.trace_numpy
torch._dynamo.config.trace_numpy = False
torch._dynamo.reset()
ex2 = torch._dynamo.explain(f_numpy)(x)
print("numpy off:", ex2.graph_count, ex2.graph_break_count, ex2.ops_per_graph)
print("reason:", str(ex2.break_reasons[0].reason).splitlines()[0])
torch._dynamo.config.trace_numpy = old
```

实测输出：

```text
trace_numpy default: True
numpy default: 1 0 [[<Wrapped operator <original wrapped_mul>>, <built-in method as_tensor of type object at 0x...]]
numpy off: 1 0 [[]]
reason: Tensor.numpy() with trace_numpy=False
```

注意最后一组数字：`trace_numpy=False` 时 `explain` 的 `graph_break_count` 仍是 `0`，但 `break_reasons` 明确给出 `Tensor.numpy() with trace_numpy=False`，且图里没有算子。判断边界时要同时看 `ops_per_graph`、`break_reasons` 与实际 backend 收到的图，不能只看一个计数字段。

**4. `torch.compiler.disable` 把被标记函数留在 eager，其余代码仍可成图。**

```python
import torch

x = torch.randn(4, 8)

@torch.compiler.disable
def blocked(t):
    print("  blocked() ran outside the graph")
    return t * 3.0

def f_disabled(t):
    return blocked(t) + 1.0

graphs = []

def count_backend(gm, example_inputs):
    graphs.append([node.name for node in gm.graph.nodes])
    return gm.forward

cf = torch.compile(f_disabled, backend=count_backend)
y = cf(x)
print("backend calls:", len(graphs), "nodes:", graphs[0])
print("matches eager:", torch.allclose(y, f_disabled(x)))
```

实测输出：

```text
  blocked() ran outside the graph
backend calls: 1 nodes: ['l_stack0_', 'add', 'output']
  blocked() ran outside the graph
matches eager: True
```

`blocked` 没有进入 FX 图，图里只有外层的 `add`；`torch.compiler.disable` 适合隔离确定不该编译的调试/第三方 Python 逻辑。若给被禁用函数传复杂参数，边界仍会产生额外 guard 与调用开销，所以不要用它替代“把热点路径写成可编译代码”。

## 底层机制：guard、重编译与动态形状

Dynamo 生成的编译结果带 guard。guard 是对输入元数据和 Python 环境的断言：shape、dtype、device、stride/布局、全局变量、函数身份等。每次调用先检查 guard；不匹配就触发 **recompile**（重新捕获并交给 backend），直到达到缓存上限后回退 eager。

本机相关默认值（`torch._dynamo.config` 实测）：

| 配置 | 本机默认 | 作用 |
|---|---|---|
| `capture_scalar_outputs` | `False` | 是否把 `.item()` 这类标量输出留在图内；`fullgraph=True` 会打开 |
| `capture_dynamic_output_shape_ops` | `False` | 是否捕获数据相关输出形状的一类算子 |
| `trace_numpy` | `True` | 是否追踪 `Tensor.numpy()` / NumPy 互操作路径 |
| `cache_size_limit` / `recompile_limit` | `8` | 单个代码对象允许的编译缓存上限；超出后回退 eager |

`dynamic` 参数直接决定怎么对待 shape：

```python
import torch

def run(dynamic):
    torch._dynamo.reset()
    compiled_inputs = []

    def counting_backend(gm, example_inputs):
        input_types = tuple(type(t).__name__ for t in example_inputs)
        tensor_shapes = [
            tuple(int(d) for d in t.shape)
            for t in example_inputs
            if hasattr(t, "shape")
        ]
        compiled_inputs.append((input_types, tensor_shapes))
        return gm.forward

    def g(t):
        return torch.relu(t @ t.t() + 1.0)

    compiled_g = torch.compile(g, backend=counting_backend, dynamic=dynamic)
    for shape in [(4, 8), (4, 8), (8, 8), (4, 8), (16, 8)]:
        compiled_g(torch.randn(*shape))
    print(f"dynamic={dynamic}: compile calls={len(compiled_inputs)} inputs={compiled_inputs}")

for flag in (False, True, None):
    run(flag)
```

本机实测输出（`code/22_03_backends_and_dynamic.py`）：

```text
dynamic=False: compile calls=3 inputs=[(('Tensor',), [(4, 8)]), (('Tensor',), [(8, 8)]), (('Tensor',), [(16, 8)])]
dynamic=True: compile calls=1 inputs=[(('SymInt', 'SymInt', 'Tensor'), [(4, 8)])]
dynamic=None: compile calls=2 inputs=[(('Tensor',), [(4, 8)]), (('SymInt', 'Tensor'), [(8, 8)])]
```

三种策略的差别：

- `dynamic=False`：每次都按具体形状特化；`(4, 8)`、`(8, 8)`、`(16, 8)` 各触发一次编译，共 3 次。
- `dynamic=True`：一开始就使用符号形状（`SymInt`）；五种调用只编译 1 次。注意 backend 的 `example_inputs` 里会出现 `SymInt`，不要假设它们全是 Tensor。
- `dynamic=None`（默认）：先按静态形状编译，观察到动态性后重编译为动态版本；本例从 3 次降到 2 次，再由动态图覆盖 `(16, 8)`。

源码上的解释在 `torch/_dynamo/eval_frame.py` 的 `torch.compile` docstring 与 `torch/_dynamo/output_graph.py` 的 guard 构造路径；排查重编译时用 `TORCH_LOGS=recompiles`、`TORCH_LOGS=dynamic` 或 `TORCH_LOGS=guards`，比猜更快。`torch._dynamo.explain` 返回的 `out_guards` 也能看到本次生成的 guard。

## 自定义 backend：接口只有两个参数

backend 的契约很短：`backend(gm, example_inputs)` 接收 FX `GraphModule` 和示例输入，返回一个可调用对象。返回值会被当作编译结果调用；如果返回非 callable，Dynamo 抛 `BackendCompilerFailed`。下面的自定义 backend 把节点打印出来并返回 `gm.forward`（完整脚本 [`code/22_03_backends_and_dynamic.py`](./code/22_03_backends_and_dynamic.py)）：

```python
import torch

x = torch.randn(4, 8)
w = torch.randn(3, 8)

def f(x, w):
    return torch.relu(x @ w.t() + 1.0)

def my_backend(gm, example_inputs):
    for node in gm.graph.nodes:
        print(f"  node: {node.op:14s} {node.name:12s} target={node.target}")
    return gm.forward

cf = torch.compile(f, backend=my_backend)
out = cf(x, w)
print("matches eager:", torch.allclose(out, f(x, w)))
```

实测节点与结果（节选，地址省略）：

```text
  node: placeholder    l_w_         target=L_w_
  node: placeholder    l_x_         target=L_x_
  node: call_method    t            target=t
  node: call_function  matmul       target=<built-in function matmul>
  node: call_function  add          target=<built-in function add>
  node: call_function  relu         target=<built-in method relu of type object at ...>
  node: output         output       target=output
matches eager: True
```

这张图还保留 `w.t()` 的 `call_method t`（转置视图），没有把它和 `matmul` 融合；融合、布局选择和代码生成由 Inductor（或其他 backend）完成。你可以把 `my_backend` 当作观察窗口：先确认 Dynamo 捕获了什么，再讨论后端优化。

内置 backend 的定位：

- `"inductor"`：默认，AOTAutograd + Inductor，负责后续的降级、调度与代码生成/库调用（细节见 [`compilers/inductor_deep_dive`](../../compilers/inductor_deep_dive/README.md)）。
- `"aot_eager"`：走 AOTAutograd 的图变换与反向图构造，但用 eager 执行算子；适合隔离“是 Dynamo 捕获问题还是 Inductor 代码生成问题”。本机实测前向与梯度都与 eager 一致：

```text
aot_eager forward close: True
aot_eager grads close: True
```

- `"eager"`：只做捕获并直接执行 FX 图，适合调试追踪与副作用。
- 自定义 callable：用于教程、诊断、原型后端或接入外部编译器；必须返回 callable。

错误返回的真实报错（节选，整理为两行）：

```text
BackendCompilerFailed: backend='<lambda>' raised:
AssertionError: compiler_fn did not return callable
```

## 默认 Inductor 的 CPU 实测与计时条件

这一节只回答“在本机 CPU 上，首次编译与 steady-state 大概是什么量级、计时需要交代什么条件”。它**不是**跨机器性能结论。脚本 [`code/22_04_compile_timing.py`](./code/22_04_compile_timing.py) 使用：

- 模型：`Linear(256,1024) → ReLU → Linear(1024,128)`，`float32`，batch=512；
- 线程：`torch.set_num_threads(4)`；
- 计时：eager 先 warmup 5 次再测 20 次；compiled 先记录首次调用（含编译），再 warmup 5 次测 20 次；报告 median 与 min；
- 负载：并行撰写期间机器有其他任务，单次结果波动明显。

本机一次实测输出：

```text
conditions:
  batch=512 in=256 hidden=1024 out=128
  dtype=float32 threads=4 warmup=5 rounds=20
  torch=2.16.0+cpu cpu-only=True
results:
  compile+first_train_step: 0.734 s
  second_train_step: 4.337 ms
  eager median: 4.742 ms (min 4.543 ms)
  compiled median: 7.078 ms (min 5.615 ms)
  median ratio (eager/compiled): 0.67x
```

同一脚本在并行负载较低的另一次运行得到过 `compile+first_train_step: 2.474 s`、eager median 4.553 ms、compiled median 3.176 ms；还出现过 0.831 s / 1.38x 的组合。差异来源包括：

- **首次编译时间**受 Inductor 磁盘 FX/代码缓存命中、CPU 频率与并发负载影响，本机观察范围约 0.7–2.5 s；不能把编译时间算进稳态吞吐。
- **模型太小**时，编译与调度开销占比高，Inductor 未必比 eager 快；本例即使从 4.55 ms 到 3.18 ms，也只有约 1.4 倍量级，不是“必然加速”。
- 计时必须先 warmup；第一次调用同时包含捕获、编译和首次执行，`second_train_step` 仍可能受 CPU 频率和调度波动影响。

因此，性能结论至少需要：固定 shape/dtype/线程、独立进程、预热、多轮重复、报告 median/min 与编译时间，并在目标机器空闲时复测。Ch 19 的 benchmark 方法同样适用。

## 对比与取舍

| 方案 | 进入图/编译？ | 反向图 | 优点 | 代价 / 适用边界 |
|---|---|---|---|---|
| eager | 否 | 动态建图 | 行为直观，调试方便，无编译延迟 | Python/分派开销；跨 op 融合机会少 |
| `torch.compile(..., backend="inductor")` | 是（可能分段） | AOTAutograd | 默认优化路径；CPU 可生成融合/向量化代码 | 首次编译慢；动态 shape/guard 会重编译；graph break 需排查 |
| `backend="aot_eager"` | 是（Dynamo + AOTAutograd） | 是 | 隔离捕获与反向图问题 | 无 Inductor 优化；适合诊断而非追求峰值 |
| `backend="eager"` | 是 | 取决于图 | 看 Dynamo 捕获了什么，保留 eager 执行 | 不优化 kernel；仍可能分段 |
| `fullgraph=True` | 必须单图 | 是 | 强制暴露 graph break，适合性能关键区域 | 含数据相关分支/print 的函数需要改写或降级 |
| 自定义 backend | 由你决定 | 由你决定 | 可接外部编译器、做图分析 | 必须返回 callable；要自己处理 guard/缓存语义 |
| `torch.compiler.disable` | 否（局部） | 否 | 隔离第三方/调试代码 | 调用边界有开销，热点路径不要滥用 |

## 踩雷集锦

1. **把“能运行”当成“全图编译”**：非 `fullgraph` 模式下有 graph break 仍会返回正确结果，但函数被切成多张图；只看 `graph_count` 还不够，要结合 `ops_per_graph` 与 `break_reasons`。
2. **以为 `.item()` 一定切图**：2.16 默认 `capture_scalar_outputs=False` 时确实切；`fullgraph=True` 会自动打开它，`.item()` 被捕获。反过来，依赖真实标量值的 Python `if` 在 `fullgraph=True` 下仍报 `Unsupported: Data-dependent branching`。
3. **把 `print` / 日志当作可优化计算**：2.16 非 fullgraph 下 `print` 作为副作用执行、不增加图数，但 `fullgraph=True` 直接拒绝内建 `print`；副作用不在图内且可能被重排。
4. **以为 `.numpy()` 必然 graph break**：2.16 默认 `trace_numpy=True`，NumPy 互操作可被追踪；关闭后才出现 `Tensor.numpy() with trace_numpy=False` 边界（此时 `graph_break_count` 甚至可能显示 0，要看 `break_reasons` 与图算子）。
5. **动态 shape 忘记重编译**：`dynamic=False` 下每个新 shape 都编译一次；默认 `dynamic=None` 也至少会在发现动态性后再编译一次；上限由 `recompile_limit`/`cache_size_limit` 控制，超出后回退 eager。
6. **把编译时间算进推理延迟**：首次调用包含 Dynamo 捕获、AOTAutograd 与 Inductor 编译；warmup 后再测 steady-state，并单独报告 compile time。不要把本机在并发负载下测得的数字当性能承诺。
7. **backend 返回了非 callable**：自定义 backend 必须返回可调用对象；返回整数、图对象或 `None` 都会报 `BackendCompilerFailed: ... AssertionError: compiler_fn did not return callable`。

## 进阶：再往深一层

- **先用 `torch._dynamo.explain` 定位，再开日志**：`explain` 给出图数、break 原因与 ops；需要看 guard 触发与重编译原因时设置 `TORCH_LOGS=recompiles`、`TORCH_LOGS=guards`、`TORCH_LOGS=dynamic`。
- **把编译区写成纯函数**：输入尽量是张量，控制流尽量用 `torch.where` 等张量算子表达；需要在 Python 侧读标量（如 loss 日志）时，放在编译区域外或显式允许 `capture_scalar_outputs`，并接受 guard/重编译成本。
- **区分 Dynamo 图与 AOTAutograd 图**：自定义 backend 收到的是 Dynamo 产出的 FX 图；`aot_eager` / Inductor 会在其内部再走 AOTAutograd 生成前向/反向图。排查“反向为什么断”时要看 AOTAutograd 层，而不是只看 Dynamo 的 `ops_per_graph`。
- **Inductor 内部**：FX 图如何被降到 loop-level IR、如何做调度、融合与代码生成，见 [`compilers/inductor_deep_dive/README.md`](../../compilers/inductor_deep_dive/README.md)；生成的 Triton/GPU kernel 如何编译与调度，见 [`compilers/triton_source_deep_dive/README.md`](../../compilers/triton_source_deep_dive/README.md)。本章停在“图与 backend 接口”这个边界。
- **`torch.compile` 与 `torch.export` 的分工**：前者面向同一进程内的执行优化，允许 graph break/回退与重编译；后者面向可交付的 `ExportedProgram`，对动态控制流和输入约束更严格。导出细节见 Ch 27。

## 动手练习

1. 写一个包含 `.item()` 的函数，分别运行 `torch._dynamo.explain`、`fullgraph=True`、以及设置 `capture_scalar_outputs=True` 后的 `explain`，记录 `graph_count` 与 `ops_per_graph` 的变化。
2. 写一个数据相关 `if`，用 `torch.where` 改写为纯张量表达式；确认改写后在 `fullgraph=True` 下可编译且数值一致。
3. 写一个自定义 backend，统计图中的 `call_function` 节点数并打印目标名；用 `dynamic=False/True/None` 分别调用两个不同 shape，观察 backend 被调用的次数。
4. 找一个自己模型里的 `nn.Module`，对比 eager、`aot_eager`、`inductor` 的 loss 与梯度是否一致；再给 `inductor` 计时，写清 shape、dtype、线程、warmup 和轮数。
5. 给一个 helper 加 `@torch.compiler.disable`，用自定义 backend 检查它是否还在图里；然后猜测并验证去掉 disable 后图节点如何变化。

## 本章重点整理

- `torch.compile` = Dynamo 捕获 Python 字节码 → FX 图 → AOTAutograd/backend；默认 backend 是 `inductor`，backend 接收 `(gm, example_inputs)` 并返回 callable。
- graph break 是捕获边界，不是错误；`torch._dynamo.explain` 的 `graph_count`、`ops_per_graph`、`break_reasons` 一起看，不能只看一个计数。
- 2.16 实测：`capture_scalar_outputs=False` 时 `.item()` 切图，`fullgraph=True` 自动捕获它；数据相关 `if` 即使 fullgraph 也会报 `Data-dependent branching`；`print` 非 fullgraph 作为副作用不切图但 fullgraph 拒绝；`trace_numpy` 默认 `True`。
- guard 由 shape/dtype/device/布局/Python 环境构成；`dynamic=False` 按形状特化，`dynamic=True` 用 `SymInt` 一次捕获，`dynamic=None` 先静态后动态；重编译上限默认 8。
- `aot_eager` 用于隔离捕获/反向图问题；`torch.compiler.disable` 隔离 eager helper；自定义 backend 是观察 FX 图的最小入口。
- 计时必须 warmup、固定条件并单独报告首次编译；本机并行负载下数字波动明显，不能把单次结果写成性能结论。
- Inductor 的 IR/调度/代码生成属于 Inductor 课程，Triton 编译器内部属于 Triton 课程；本章只负责划清“Python → 图 → backend”的边界。

## 自我检核

- [ ] 不看笔记，画出 `compiled_fn(x)` 从 Python 调用到 backend 可调用对象的流程图，并标出 Dynamo、AOTAutograd、Inductor 各自负责什么。
- [ ] 解释为什么 `.item()` 在 `fullgraph=False` 下切图、在 `fullgraph=True` 下却能被捕获；源码依据在哪个文件哪个方法？
- [ ] 给出一段数据相关 `if`，说明它为什么触发 `Unsupported: Data-dependent branching`，以及如何用 `torch.where` 改写。
- [ ] 解释 `dynamic=False/True/None` 在两种 shape 上的重编译差异，以及为什么 `dynamic=True` 时 backend 的 `example_inputs` 里会出现 `SymInt`。
- [ ] 自定义 backend 的契约是什么？返回非 callable 会看到什么错误？
- [ ] 为什么本章的 CPU 计时不能直接当作 `torch.compile` 的性能结论？列出至少四个需要固定的条件。
- [ ] 能说出至少三个 `torch.compiler.disable` 的适用场景，以及一个不该用它的场景。

## 延伸阅读

- **[torch.compiler — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/torch.compiler.html)**
  - **读哪里**：开头的 overview、Dynamo / AOTAutograd / Inductor 分工，以及链接到的 programming model 与 troubleshooting。
  - **能学到什么 / 关联**：把本章的流水线放回官方术语体系；确认 `torch.compile`、`torch.export`、`torch.compiler.disable` 的边界与推荐用法。

- **[torch.compile — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/generated/torch.compile.html)**
  - **读哪里**：参数表里的 `fullgraph`、`dynamic`、`backend`、`recompile_limit` 说明。
  - **能学到什么 / 关联**：核对本章实测的默认值与官方语义；`fullgraph=True` 打开 unbacked 语义、`dynamic=None` 的自动动态行为都以这里为准。

- **[Custom Backends — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/torch.compiler_custom_backends.html)**
  - **读哪里**：自定义 backend 函数签名、注册方式与 `gm`/`example_inputs` 契约。
  - **能学到什么 / 关联**：本章的 `my_backend` 是最小版本；这篇补上 out-of-tree backend 注册、返回 callable 的要求与调试建议。

- **[TorchDynamo Troubleshooting — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/torch.compiler_troubleshooting.html)**
  - **读哪里**：graph break 排查、`TORCH_LOGS` 环境变量、recompile 与 guard 诊断章节。
  - **能学到什么 / 关联**：把本章的 `explain` 结果接到真实排查流程：为什么重编译、为什么某段没进图、如何定位 guard 失败。

- **[TorchDynamo Core Concepts — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.html)**
  - **读哪里**：frame、guard、graph break、cache entry 的概念定义。
  - **能学到什么 / 关联**：补足本章“字节码 frame 与 guard”的精确术语；读完再回看 `dynamic` 三种策略的重编译输出会更清楚。

- **[TorchInductor: a PyTorch-native compiler with define-by-run IR and symbolic shapes](https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747)**
  - **读哪里**：开头的设计动机、FX graph → loop-level IR 的转换，以及 symbolic shapes 在 Inductor 中的处理。
  - **能学到什么 / 关联**：本章停在 backend 接口；这篇解释默认 backend 接手 FX 图后为什么选择 loop-level IR 与符号形状，进一步可读 [`compilers/inductor_deep_dive`](../../compilers/inductor_deep_dive/README.md)。

- **[PyTorch 2.0 — get started](https://pytorch.org/get-started/pytorch-2.0/)**
  - **读哪里**：PyTorch 2.0 发布说明中的 `torch.compile` 概览、`mode` 选项与支持矩阵。
  - **能学到什么 / 关联**：理解 Dynamo/Inductor 的设计目标与历史背景；注意发布页的版本信息早于 2.16，具体 API 以本机实测与 2.16 文档为准。

下一章进入图的另一端：当 Python 或 C++/Triton kernel 需要作为一个稳定算子交给 Dispatcher、autograd、`torch.compile` 和 `torch.export` 时，如何用 `torch.library` 声明 schema、fake 实现与梯度公式，并用 `opcheck` 验证。

→ [Ch 23 — 自定义算子：torch.library、register_fake、扩展与 Triton 集成](./23-custom-operators-and-extensions.md)
