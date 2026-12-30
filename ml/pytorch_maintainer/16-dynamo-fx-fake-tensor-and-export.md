# Ch 16 — Dynamo、FX、FakeTensor 与 Export

> **目标**：把 `torch.compile` 与 `torch.export` 共享的“Python 抓图前端”拆成五层：C 层帧拦截与缓存、字节码追踪、FX 图、guard 与 graph break、FakeTensor 元数据推演；理解 `torch/export/__init__.py:59` 的 AOT 导出契约、`strict` 两种路径，以及为什么数据依赖分支会让导出失败。
> **环境/基线**：源码依据为 `/data/pytorch`（`version.txt = 2.17.0a0`，HEAD `fd9446a5b80`，2026-12-22）；运行环境为 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，无 GPU）。源码行号按 `/data/pytorch` 核对；动态 shape 符号名（如 `s77`）是 runtime 2.16 的输出细节，不代表源码树固定编号。
> **前置**：[Ch 14 nn.Module 协议与 Python 前端](./14-nn-module-protocols-and-python-frontend.md)、[Ch 15 序列化安全边界与 BC](./15-serialization-weights-only-and-bc.md)、[Ch 08 算子注册与自定义算子](./08-operator-registration-and-custom-ops.md)。本章不展开 Inductor 的 lowering/scheduling，那部分在 [Ch 17](./17-aot-autograd-inductor-and-compile.md)。

## 16.1 为什么维护者关心

用户看到的是 `torch.compile(model)` 或 `torch.export.export(model, args)`，维护者要面对的是同一个 Python 程序在“运行时执行”和“编译期抓图”之间的语义差异：

- Dynamo 在 C 层拦截 Python 帧，改写字节码并插入 guard；当输入 shape、dtype、grad mode 或代码对象变化时，guard 失败，需要重新编译或回退。
- Python 控制流如果依赖 `Tensor.item()`、`bool(tensor)` 或动态 shape，Dynamo 可能 graph break，把一个函数拆成多张图；`fullgraph=True` 会把 graph break 变成硬错误。
- FX 是图表示层：`torch.fx.symbolic_trace` 通过 Proxy 对象记录 Python 算子调用，`GraphModule` 再把图变成可执行 Python 代码；Dynamo 的输出也是 `torch.fx.GraphModule`。
- FakeTensor 在无真实数据的情况下执行算子形状推导（shape/dtype/stride/device propagation），是 `torch.compile` 与 `torch.export` 能提前分析图的元数据基础。
- `torch.export` 要求把程序规范化成 functional ATen 算子集、消除 Python 控制流，并记录未来输入必须满足的 shape 约束；`strict` 改变抓图路径，但不允许忽略数据依赖假设。

上游 issue 常见的根因是“前端契约不匹配”：某个算子缺少 FakeTensor 实现、某个 Python 调用触发意外 graph break、guard 没有覆盖真实变化条件、`export` 在 `strict=True/False` 下给出不同错误、或者自定义 subclass 没有 traceable wrapper 协议。能把问题定位到“帧拦截/字节码追踪/guard/FX/FakeTensor/export 规范化”中的哪一层，是写补丁前的第一步。

## 16.2 先建立直觉：一条从 Python 帧到导出图的主线

```text
Python 函数 f(x)
  │
  ▼  CPython 执行帧入口被 Dynamo 的 eval-frame 钩子拦截
torch/csrc/dynamo/eval_frame_cpp.cpp
  ├─ 从 code object extra state 取 CacheEntry（guard_manager + 优化后的 code）
  ├─ get_compile_inputs(...) / dynamo_call_callback(...)
  └─ 命中有效 guard → 执行优化字节码；未命中 → 回调 Python
        │
        ▼
torch/_dynamo/convert_frame.py
  compile_frame(...)  <- torch.compile 与 torch.export 共享入口
    └─ transform_code_object(...) 逐条解释字节码
         ├─ 构造 FX Graph（Proxy + symbolic conversion）
         ├─ 遇到不支持的操作 → graph break / RestartAnalysis / SkipFrame
         └─ 产出 Bytecode + guards + output graph
        │
        ▼
torch/fx.GraphModule（Graph + 生成代码）
  ├─ torch.compile：交给 backend（eager/inductor/...）
  └─ torch.export：继续走 AOT 导出，规范化成 functional ATen + shape constraints
        │
        ▼
FakeTensorMode 在抓图/导出期间推演 shape、dtype、stride、device
```

五层职责可以简表如下：

| 层 | 核心问题 | 关键源码 |
|---|---|---|
| 帧拦截与缓存 | 何时进入编译、命中哪段字节码、guard 是否通过 | `torch/csrc/dynamo/eval_frame_cpp.cpp:639`、`torch/csrc/dynamo/cache_entry.h:17` |
| 字节码追踪 | 如何解释 Python 帧、何时 restart/skip/graph break | `torch/_dynamo/convert_frame.py:1341`、`:1402`、`:1417` |
| FX 图 | 如何表示算子与调用、如何生成可执行 `GraphModule` | `torch/fx/_symbolic_trace.py:815`、`torch/fx/graph_module.py:518` |
| Guard | 哪些输入/全局状态变化需要重编译 | `torch/_dynamo/guards.py:5516`、`torch/_guards.py:147` |
| FakeTensor | 没有数据时如何推演 Tensor metadata | `torch/_subclasses/fake_tensor.py:2000`、`:2273` |
| Export | 如何把合法 Python 程序变成可序列化、可验证的图 | `torch/export/__init__.py:59`、`torch/export/_trace.py:2641` |

先记住三条路径差异：

1. **Dynamo（`torch.compile`）偏运行时**：允许 graph break，把程序切成多张图，周围用剩余字节码串起来；缓存与 guard 在运行中持续复用。
2. **FX（`symbolic_trace`）偏显式跟踪**：用 Proxy 对象沿 Python 调用路径记录算子，控制流如果落在被 trace 的 Python 分支上，可能只记录实际执行的一支。
3. **Export（`torch.export`）偏契约输出**：要求图只表达 Tensor 计算、算子规范化、Python 控制流被移除，并显式记录动态 shape 约束；数据依赖分支通常无法导出。

## 16.3 主线：帧、图、守卫、FakeTensor 与 Export

### 16.3.1 帧拦截与代码对象缓存

Dynamo 不修改用户的 Python 源码文件，而是在运行时接管帧执行。`torch/csrc/dynamo/eval_frame_cpp.cpp:639` 通过 `get_compile_inputs(code, isolate_recompiles_id)` 取得代码对象对应的缓存与帧状态，`:640` 调用 `dynamo_call_callback`，把当前 frame、locals、cache entry 和 frame state 交给 Python 侧；回调返回新的执行策略、是否应用到代码对象以及优化后的 `guarded_code`。

缓存放在哪里？`torch/csrc/dynamo/cache_entry.h:17-33` 的注释说明：缓存挂在 code object 的 extra state 上，结构是 `ExtraState → CacheEntry 列表 → guard_manager + code`，另有 `FrameState` 共享帧间状态。`CacheEntry`（`:41`）保存 `guard_manager`、优化后的 `code`、`compile_id`、root guard manager 与 backend 等信息。这解释了两个现象：

- 同一个函数用不同 shape 调用时，cache 列表里可能挂多条 entry；每次执行先跑 guard 检查，命中就执行对应优化字节码。
- 函数被 `torch.compile` 包装后，第一次调用触发编译，后续调用即使在 C 层执行，仍然受 guard 约束；guard 失败会回到 Python 侧重新追踪。

### 16.3.2 `compile_frame`：共享的抓图前端

`torch/_dynamo/convert_frame.py:1341` 的 `compile_frame` 不是 `torch.compile` 专属。docstring（`:1358-1363`）明确指出，它接收一个 frame 与 backend，返回生成的 bytecode 与 guards，是 `torch.compile`、`torch.export` 等多个编译器前端共享的抓图接口。`trace_frame`（`:631`）负责实际符号执行与图构建；在 `:1402`，`transform_code_object(code, transform)` 逐条解释字节码并产出 `bytecode` 与 `tracer_output`。

`RestartAnalysis`（`:1417`）处理“追踪过程中发现了需要重新分析的信息”，例如动态 shape 或 specialization 变化；源码设置最多重试 100 次（`:1432`），超过后报 `Excessive RestartAnalysis() calls`，避免编译时间失控。`SkipFrame`（`:1441`）表示当前帧不适合编译，向上游传播跳过。实际维护中，看到“Dynamo 编译很慢/反复重编译”，要区分是 guard 失败导致的新 cache entry，还是同一帧的 `RestartAnalysis` 循环。

### 16.3.3 FX：Proxy 追踪与 GraphModule

FX 的最小模型是“代理对象（Proxy）+ 记录器（Tracer）+ 图（Graph）”。`torch/fx/_symbolic_trace.py:815` 的 `Tracer.trace` 接受 `nn.Module` 或 callable，返回 `Graph`；`torch/fx/_symbolic_trace.py:1599` 的 `symbolic_trace` 是便捷入口。`concrete_args`（`:1609`）允许对部分参数做特化，从而把某些控制流折叠掉——这不是 export 的 shape 约束，而是 FX 的“固定实参”机制，二者不要混用。

`torch/fx/graph_module.py:518` 的 `GraphModule` 是“由 `fx.Graph` 生成的 `nn.Module`”：它同时有 `graph`、`code` 和 `forward`。`:520-530` 的 docstring 提醒：重新赋值 `graph` 会自动重新生成 `code` 与 `forward`；如果直接修改 graph 内容而没有重新赋值，必须调用 `recompile()`。`:532-549` 的 `__new__` 为每个实例动态创建一个 `GraphModuleImpl` 子类，以便挂载该实例独有的 `forward` 方法。这解释了为什么 `type(gm)` 的名字是 `GraphModuleImpl`，而 `isinstance(gm, GraphModule)` 仍为真。

一个最小 FX 追踪实例如下：

```python
import torch
import torch.nn.functional as F
from torch.fx import symbolic_trace

def f(x):
    return F.relu(x * 2 + 1)

gm = symbolic_trace(f)
print("isinstance:", isinstance(gm, torch.fx.GraphModule))
print(gm.graph)
```

实跑输出（`print(gm.graph)` 的多行内容）：

```text
isinstance: True
graph():
    %x : [num_users=1] = placeholder[target=x]
    %mul : [num_users=1] = call_function[target=operator.mul](args = (%x, 2), kwargs = {})
    %add : [num_users=1] = call_function[target=operator.add](args = (%mul, 1), kwargs = {})
    %relu : [num_users=1] = call_function[target=torch.nn.functional.relu](args = (%add,), kwargs = {inplace: False})
    return relu
```

注意 FX 图里 `relu` 还是 `torch.nn.functional.relu`（一个 Python call_function），不是 `aten.relu.default`。Dynamo 在更后面会把 Python API 转换为 ATen 算子，`torch.export` 更会把它规范化成 functional ATen；FX 的 `symbolic_trace` 本身只记录 Python 调用。

### 16.3.4 Guard、重编译与 `torch._dynamo.explain`

`torch/_guards.py:147` 的 `GuardSource` 枚举列出 guard 的来源，`SHAPE_ENV = 6`（`:154`）表示 shape 环境相关 guard；`Guard` dataclass（`:264`）保存原始 source、生成函数与解释。`torch/_dynamo/guards.py:5516` 的 `compile_check_fn` 负责把 guard 列表编译成运行时检查函数；其中 `SHAPE_ENV`（`:3183`）处理符号 shape 约束，`DETERMINISTIC_ALGORITHMS`（`:3109`）等全局状态 guard 由 `GlobalStateGuard` 统一检查（注释在 `:3102-3110`）。

`torch/_dynamo/eval_frame.py:2149` 的 `explain` 是诊断入口：它在内部用 `optimize(..., nopython=False, guard_export_fn=...)` 跑一遍，并通过 `dynamo_graph_accumulating_compiler`（`:2164`）收集每张图；`:2192-2193` 计算 `graph_count = len(graphs)` 与 `graph_break_count = graph_count - 1`；`:2199` 返回 `ExplainOutput`。`explain` 不是“预测编译器会不会好”，它实际执行一遍并收集观测结果，因此输入、随机状态与副作用都可能发生；调试后记得 `torch._dynamo.reset()` 清理缓存。

### 16.3.5 Graph break：Dynamo 的“分段执行”与 `fullgraph` 的硬约束

当 Dynamo 遇到无法用 Symbolic Variable 表示的操作时，默认策略是 graph break：把当前已捕获的图结束，剩余 Python 代码继续 eager 执行，遇到下一个可捕获边界再开始新图。对用户来说性能可能下降，但程序语义仍要正确；对维护者来说，graph break 的原因与剩余代码的执行边界是正确性核心。

一个最经典的触发点是 `float(x.sum())` 或 `x.item()`：结果依赖 Tensor 的实际数据，而编译期没有真实数据。下面函数在 `if float(x.sum()) > 0` 处分支：

```python
import torch

def branchy(x):
    if float(x.sum()) > 0:
        return x * 2 + 1
    return x - 2

x = torch.ones(4)
explanation = torch._dynamo.explain(branchy)(x)
print("graph_count:", explanation.graph_count)
print("graph_break_count:", explanation.graph_break_count)
print("ops_per_graph:", [[str(op) for op in ops] for ops in explanation.ops_per_graph])
print("first_reason:", explanation.break_reasons[0].reason if explanation.break_reasons else None)
```

实跑输出：

```text
graph_count: 2
graph_break_count: 1
ops_per_graph: [[], ['<built-in function mul>', '<built-in function add>']]
first_reason: Unsupported Tensor.item() call with capture_scalar_outputs=False
  Explanation: Dynamo does not support tracing `Tensor.item()` with config.capture_scalar_outputs=False.
  Hint: Set `torch._dynamo.config.capture_scalar_outputs = True` or `export TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1` to include these operations in the captured graph.
```

这里 `graph_count=2`：第一张图只包含 `item` 之前的计算（在本例为空），第二张图是数据分支确定后执行的 `x * 2 + 1`。`stderr` 还会打印 `Graph break from Tensor.item()` 的警告，并给出 `capture_scalar_outputs` 提示。打开 `capture_scalar_outputs=True` 可能把标量抽取纳入图，但它会引入新的 guard/动态性约束，不能把它当作无条件优化。

同一个函数使用 `torch.compile(..., fullgraph=True)` 时，Dynamo 不允许回退：

```python
try:
    torch.compile(branchy, backend="eager", fullgraph=True)(torch.ones(4))
except Exception as exc:
    print("fullgraph_error:", type(exc).__name__, str(exc).splitlines()[0])
```

实跑输出：

```text
fullgraph_error: UserError Consider annotating your code using torch._check*(). Could not guard on data-dependent expression zuf0 > 0.0 (unhinted: zuf0 > 0.0).
```

这里的 `zuf0` 是运行时生成的符号标量（unbacked symint/表达式），不是用户源码里的变量名。`fullgraph=True` 把“编译失败”显式暴露，适合要求整段代码必须被优化的场景；默认 `fullgraph=False` 则保证程序仍能执行。维护者修复 graph break 时，要同时验证两种模式：默认模式不能因新规则产生错误分段，`fullgraph=True` 应尽可能覆盖可控路径；如果 `fullgraph` 报错信息不足，检查 `explain` 的 `break_reasons` 与 `attempt` 次数。

Shape 变化导致的 guard 失败与 graph break 不同。下面用后端记录图数量：第一次 `(4,)` 编译并缓存，第二次 `(4,)` 命中，第二次 `(5,)` 触发新 cache entry 与新图：

```python
import torch

graphs = []

def backend(gm, example_inputs):
    graphs.append(gm)
    return gm.forward

def f(x):
    return (x * 2 + 1).relu()

compiled = torch.compile(f, backend=backend)
for shape in [(4,), (4,), (5,)]:
    compiled(torch.ones(shape))
    print("shape", shape, "graphs_so_far", len(graphs))
```

实跑输出：

```text
shape (4,) graphs_so_far 1
shape (4,) graphs_so_far 1
shape (5,) graphs_so_far 2
```

这说明缓存不是按函数名缓存，而是按“代码对象 + guard 条件”缓存；shape 是 guard 的一部分。若想让 `(4,)` 与 `(5,)` 共享一张符号 shape 图，需要进入动态 shape 配置/`torch.export` 的 `Dim` 机制，而不是关闭 guard。

### 16.3.6 FakeTensor：无数据推演 Tensor 元数据

`torch/_subclasses/fake_tensor.py:2000` 的 `FakeTensor` 继承 `Tensor`，docstring 说明：MetaTensor 只能在没有真实数据时表示“meta device”张量，不模拟设备传播；FakeTensor 在 MetaTensor 基础上再携带 `fake_device`（`:2002-2006`），从而记录“如果真算，结果会在哪个设备上”。

`FakeTensorMode` 是动态作用域：`torch/_subclasses/fake_tensor.py:1087` 的 `CppFakeTensorMode`、`:1097` 的 `allow_non_fake_inputs`、`:1159` 的 `from_tensor`、`:1207` 的 `__enter__` 提供了模式进入与真实张量转换。进入 mode 后，`fake_x * 2 + 1` 不会分配真实输出，却会根据算子 meta 规则推演 shape、dtype、stride 与 device。`FakeTensor.__torch_dispatch__`（`:2273`）负责在 dispatcher 层拦截所有 ATen 算子，处理混合 subclass（`:2304-2316`）、查找 `fake_mode`（`:2318-2322`）并避免重复激活 mode（`:2327-2334`）。如果某个新算子缺少 fake/meta 实现，编译或导出就会在这里失败；Ch 08 里 `register_fake` 的意义正在于此。

一个最小实验：

```python
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

with FakeTensorMode() as mode:
    fake_x = mode.from_tensor(torch.randn(2, 3))
    fake_y = (fake_x * 2 + 1).relu()
    print("fake:", type(fake_y).__name__, fake_y.device, fake_y.shape, fake_y.untyped_storage().nbytes())
```

实跑输出：

```text
fake: FakeTensor cpu torch.Size([2, 3]) 24
```

`24` 字节是 `2 × 3 × sizeof(float32)`；真实数据没有参与数值计算，但 storage 的抽象大小、shape、dtype 与 device 都被保留下来。维护者要检查的是“metadata 传播是否正确”，而不是数值是否等于某个结果；数值正确性由 eager/reference 测试负责。

### 16.3.7 `torch.export`：规范化、Shape 约束与 `strict`

`torch/export/__init__.py:59` 的 `export` 接收 `nn.Module` 与示例输入，返回 `ExportedProgram`。docstring（`:71-78`）给出三条核心保证：

1. 输出图使用规范化的 functional ATen 算子集（以及用户显式自定义算子）；
2. 消除 Python 控制流与数据结构（少数例外除外）；
3. 记录必要的 shape 约束，证明这种规范化与消除对未来输入仍然 sound（可靠）。

实现上，`export` 在 `torch/export/__init__.py:250-259` 调用 `_export(..., pre_dispatch=True, ...)`；`torch/export/_trace.py:2641` 的 `_export` 根据 `strict` 选择 `_strict_export` 或 `_non_strict_export`（`:2745-2746`）。`strict` 的语义在 `torch/export/__init__.py:203-211` 写得清楚：默认 `strict=False` 通过 Python 运行时抓图，仍会验证多数关键 shape 假设，但某些隐含假设可能无法完全验证；`strict=True` 通过 TorchDynamo 抓图以确保图 soundness，但 TorchDynamo 的 Python 覆盖率有限，可能报更多错。无论 strict 取值，最终 IR 规格与序列化格式相同。

静态 shape 示例：

```python
class Tiny(torch.nn.Module):
    def forward(self, x):
        return (x * 2 + 1).relu()

ep = torch.export.export(Tiny(), (torch.randn(2, 3),))
print("ep_type:", type(ep).__name__)
print("ops:", [str(n.target) for n in ep.graph.nodes if n.op == "call_function"])
print(ep.graph_module.code.strip())
```

实跑输出：

```text
ep_type: ExportedProgram
ops: ['aten.mul.Tensor', 'aten.add.Tensor', 'aten.relu.default']
def forward(self, x):
    mul = torch.ops.aten.mul.Tensor(x, 2);  x = None
    add = torch.ops.aten.add.Tensor(mul, 1);  mul = None
    relu = torch.ops.aten.relu.default(add);  add = None
    return (relu,)
```

与前面的 FX 图对比：`torch.nn.functional.relu` 变成 `torch.ops.aten.relu.default`，返回值变成 tuple；这就是 `ExportedProgram` 的规范化结果。

动态维度需要显式 `Dim` 与 `dynamic_shapes`：

```python
import torch

class AddOne(torch.nn.Module):
    def forward(self, x):
        return x + 1

batch = torch.export.Dim("batch")
ep = torch.export.export(AddOne(), (torch.randn(4, 3),), dynamic_shapes=({0: batch},))
print("range_constraints:", ep.range_constraints)
ph = next(n for n in ep.graph.nodes if n.op == "placeholder")
print("placeholder_shape:", ph.meta["val"].shape)
```

在 runtime wheel 2.16 上实跑输出：

```text
range_constraints: {s77: VR[0, int_oo]}
placeholder_shape: torch.Size([s77, 3])
```

`VR[0, int_oo]` 表示该符号维度至少为 0、上界为 `int_oo`（无限）；`s77` 是本次运行的符号名。符号名可能在别的版本/运行里不同，但“动态维度必须是符号，且约束进入 `range_constraints`”是稳定契约。`[0, int_oo]` 也说明只约束了维度非负，没有自动推导业务上的上限；需要更紧约束时使用 `Dim(..., max=...)` 或 `torch._check*` 等机制，并在导出/运行时验证。

### 16.3.8 Export 的 soundness：strict 不是放宽数据依赖

如果控制流依赖 Tensor 数据，而不是 shape，静态导出无法把两条分支都放进同一张图。对 16.3.5 的 `Branchy` 函数分别用 `strict=False` 与 `strict=True` 导出：

```python
class Branchy(torch.nn.Module):
    def forward(self, x):
        if float(x.sum()) > 0:
            return x * 2 + 1
        return x - 2

for strict in (False, True):
    try:
        torch.export.export(Branchy(), (torch.ones(4),), strict=strict)
    except Exception as exc:
        print("export_strict", strict, type(exc).__name__, str(exc).splitlines()[0])
```

实跑输出：

```text
export_strict False GuardOnDataDependentSymNode Could not guard on data-dependent expression zuf0 (unhinted: zuf0).
export_strict True UserError Consider annotating your code using torch._check*(). Could not guard on data-dependent expression zuf0 > 0.0 (unhinted: zuf0 > 0.0).
```

两者都失败，只是异常类型与上下文不同。这证明了导出契约的核心：**strict 改变抓图路径与错误呈现，不改变“数据依赖不能作为静默 shape 假设”的原则**。`torch.export` 不是把动态控制流偷偷变成运行时分支，它要求图对未来输入都成立。修复路径通常有三种：

1. 把分支外提到 Python 层，导出一个不含该数据依赖的模块/函数；
2. 用 `torch.cond`/控制流算子显式表达两条分支，让图本身包含选择语义（具体支持范围按当前版本算子集核对）；
3. 重构计算，使控制流只依赖静态/符号 shape 或可验证的 `torch._check*` 条件。

## 16.4 源码落点：抓图主线的锚点

| 关注点 | 源码锚点 | 读什么 |
|---|---|---|
| C 层帧输入与回调 | `torch/csrc/dynamo/eval_frame_cpp.cpp:639`、`:640` | `get_compile_inputs` 与 `dynamo_call_callback` |
| 代码对象缓存结构 | `torch/csrc/dynamo/cache_entry.h:17`、`:41` | extra state、CacheEntry、guard_manager 与优化 code |
| 追踪入口 | `torch/_dynamo/convert_frame.py:631`、`:1341`、`:1358` | `trace_frame`、共享 `compile_frame` 接口 |
| 字节码变换与重试 | `torch/_dynamo/convert_frame.py:1402`、`:1417`、`:1441` | `transform_code_object`、`RestartAnalysis`、`SkipFrame` |
| Explain 诊断 | `torch/_dynamo/eval_frame.py:2149`、`:2164`、`:2192`、`:2199` | 图累计、graph break 计数、`ExplainOutput` |
| Guard 生成 | `torch/_dynamo/guards.py:3104`、`:3109`、`:3183`、`:5516` | 全局状态 guard、shape 环境、check 函数编译 |
| Guard 数据结构 | `torch/_guards.py:147`、`:154`、`:264` | `GuardSource`、`SHAPE_ENV`、`Guard` |
| FX 追踪 | `torch/fx/_symbolic_trace.py:815`、`:1599`、`:1609` | `Tracer.trace`、`symbolic_trace`、`concrete_args` |
| GraphModule | `torch/fx/graph_module.py:518`、`:520`、`:532` | 动态子类、graph/code/forward、`recompile()` 警告 |
| FakeTensor 定义 | `torch/_subclasses/fake_tensor.py:2000`、`:2273` | MetaTensor + `fake_device`、dispatcher 拦截 |
| FakeTensorMode | `torch/_subclasses/fake_tensor.py:1087`、`:1097`、`:1159`、`:1207` | 模式、非 fake 输入、从真实张量转换、进入/退出 |
| Export 入口 | `torch/export/__init__.py:59`、`:71`、`:203`、`:250` | 签名、三条保证、strict 语义、`_export` 调用 |
| Export 实现 | `torch/export/_trace.py:2641`、`:2722`、`:2745` | pre_dispatch training IR、strict/non-strict 分流 |

阅读源码时，把“运行时缓存”和“编译期追踪”分开看：`eval_frame_cpp.cpp` 与 `cache_entry.h` 讲缓存如何挂在 code object 上；`convert_frame.py` 讲一次追踪如何执行字节码并产出图与 guard；`export/_trace.py` 则把抓图结果继续规范化。不要从 Inductor 文件反推前端行为，Ch 17 会说明后端接口。

## 16.5 可跑实验：06 脚本、graph break 与 FakeTensor/Export

### 16.5.1 复用 `06_probe_compile.py`

仓库脚本 `ml/pytorch_maintainer/code/06_probe_compile.py` 构造 `Tiny.forward = (x * 2 + 1).relu()`，先用 `torch.compile(..., backend="eager")` 执行，再用 `torch._dynamo.explain` 计数。真实输出保存在 `.scratch/pytorch_maintainer_outputs/06_compile.txt`，本章直接引用如下：

```text
compiled output: tensor([4.0820, 0.4131, 0.0000, 2.1369])
graph_count: 1
graph_break_count: 0
ops_per_graph: [['<built-in function mul>', '<built-in function add>']]
guard_count: 9
first_guards: [('SHAPE_ENV', None), ('DETERMINISTIC_ALGORITHMS', None), ('GRAD_MODE', None), ('DEFAULT_DEVICE', ['utils_device.CURRENT_DEVICE == None'])]
```

解读：

- `graph_count=1`、`graph_break_count=0`：整个 `forward` 被捕进一张图，没有分段。
- `ops_per_graph` 里看到的是 Python/operator 级名字 `mul`、`add`；`explain` 的 `ops_per_graph` 记录的是追踪时看到的算子对象，不等于最终 ATen 图（后者需要看导出/FX 或日志）。
- `guard_count=9` 包含 shape 环境、确定性算法、grad mode、默认设备等；这些 guard 会在每次调用时检查，任一不满足就会重编译/回退。
- `first_guards` 的 `code_list` 对部分 guard 为 `None`，因为 `SHAPE_ENV` 等 guard 通过 guard manager 的专用检查实现，而不是一段独立 Python 条件字符串；这与 `torch/_dynamo/guards.py:3183` 的 `skip_guard_check_spec` 对应。

### 16.5.2 亲自跑一个 graph break

按照 16.3.5 的 `branchy` 代码实跑 `explain` 与 `fullgraph=True`。观察三点：

1. `stderr` 出现 `Graph break from Tensor.item()` 警告，并提示 `capture_scalar_outputs`；这是定位“为什么分段”的第一手日志。
2. `graph_count=2`、`graph_break_count=1`，第一张图为空，第二张图包含 `mul` 与 `add`；分段边界就在 `if float(x.sum()) > 0`。
3. `fullgraph=True` 抛 `UserError`，错误信息里出现 `zuf0`（运行时生成的符号表达式）与 `Could not guard on data-dependent expression`。这说明 graph break 与 `fullgraph` 失败是同一根因的两种表现：Dynamo 不能在编译期决定数据依赖分支。

若要把它变成可编译图，可以尝试打开 `torch._dynamo.config.capture_scalar_outputs = True`，再运行同一个 `explain`；预期 `graph_count` 与 `break_reasons` 会变化，但具体行为取决于 runtime 版本，读者应记录实际输出而不是照搬本章。即使标量输出可捕获，`export` 仍会坚持 soundness 要求，不能把数据依赖分支静默当成静态分支。

### 16.5.3 FakeTensor 与 Export 动态 shape

按照 16.3.6 与 16.3.7 的代码运行，确认：

- `FakeTensorMode` 下 `fake_y` 是 `FakeTensor`，device 为 `cpu`，shape 为 `torch.Size([2, 3])`，storage 字节数为 `24`；没有真实计算，但 metadata 完整。
- 静态 `torch.export.export(Tiny(), (randn(2, 3),))` 得到 `ExportedProgram`，图中算子为 `aten.mul.Tensor`、`aten.add.Tensor`、`aten.relu.default`；`graph_module.code` 直接调用 `torch.ops.aten.*`。
- 动态维度 `Dim("batch")` 导出时，`ep.range_constraints` 和 placeholder 的 `meta["val"].shape` 显示符号维度（本次为 `s77`，范围 `VR[0, int_oo]`）。符号名不是 API，约束与 shape 元数据才是。
- `Branchy` 在 `strict=False/True` 下都失败，错误分别是 `GuardOnDataDependentSymNode` 与 `UserError`。这组对照应作为“export 不是更宽松的 compile”的证据。

## 16.6 Review / 贡献视角：前端问题该修哪里

### 16.6.1 Graph break 与 Dynamo 支持

一个“请支持某 Python 特性”的 PR，首先要判断它应该进入 Dynamo 的哪一个 VariableTracker、是否应该允许 graph break、是否需要新 guard：

- **新的 Python 内置/运算符支持**：通常落在 `torch/_dynamo/variables/` 对应 tracker；必须覆盖 eager 与 compile 语义一致、`fullgraph=True` 可过、异常类型一致，并考虑 guard（例如依赖长度、类型、常量）。
- **不支持的库调用**：先确认是否应该 graph break（保持语义、提示信息清晰），还是实现跟踪。不能为了减少 graph break 而改变语义或跳过副作用。
- **自定义算子**：需要 schema、CPU/CUDA kernel、Meta/Fake 实现、Autograd 公式与 `opcheck`（见 Ch 08）；Dynamo/Export 只负责抓图，不能替代算子契约。
- **错误信息**：graph break 的 `reason`、`Explanation`、`Hint` 与 `Developer debug context` 都是用户可见表面；修改时要更新测试快照，避免只改字符串而没有修复根因。

### 16.6.2 Guard 与重编译

Review guard 相关改动时，问四个问题：

1. **guard 是否过宽**：条件不足会让错误输入复用旧图，产生静默错误；必须为 shape、dtype、device、grad mode、`torch._dynamo.config` 等真实依赖加 guard。
2. **guard 是否过窄**：无谓的 specialization 会导致频繁重编译；例如把 shape 全静态化、把 Python 常量全部特化。动态 shape 支持需要在 guard 与符号化之间平衡。
3. **guard 是否可清除/可观测**：`torch._dynamo.reset()`、cache 统计、`explain` 的 `out_guards` 与重编译计数是调试手段；测试要能观察到重编译次数或 guard 行为。
4. **错误恢复**：guard 失败后应安全回退/重编译，不能把失败的图留在 cache 里；`RestartAnalysis` 上限与 `SkipFrame` 语义要保留。

### 16.6.3 FakeTensor 与 Export 契约

- **FakeTensor 实现**：新增算子必须提供 meta/fake 规则，覆盖广播、stride、dtype 提升、空张量、符号 shape 与设备传播；测试应比较 fake 输出与真实输出的 shape/dtype/stride/device，而不只是“能跑”。
- **Export 规范化**：导出后的 ATen 图必须 functional、无 Python 控制流、shape 假设可验证。PR 若改变某算子的分解/规范化，要同时检查 `torch.export` 图稳定性、`run_decompositions()`、序列化和 `ExportedProgram` 的 `range_constraints`。
- **strict 双路径**：如果改动影响 export，测试通常应覆盖 `strict=False` 与 `strict=True`；只测一条路径可能遗漏 soundness 问题。注意 `strict` 改变的只是抓图路径，不能作为放宽数据依赖的借口。
- **序列化与 BC**：`ExportedProgram` 的图、signature 与 range constraints 是导出的契约，任何算子改名/语义变化都会影响下游；需要版本化与迁移测试，不能只看单次导出成功。

## 16.7 踩雷集锦

- **错误直觉**：`torch.compile` 只是把 Python 翻译成一张静态图。  
  **正确认识**：默认模式允许 graph break，把程序切成多张图并用剩余字节码连接；每张图都有自己的 guard 与 cache entry（`torch/csrc/dynamo/cache_entry.h:17`、`torch/_dynamo/eval_frame.py:2192`）。

- **错误直觉**：`graph_break_count == 0` 就说明一定优化得最好。  
  **正确认识**：`explain` 统计的是捕获图数量与断点，不代表 Inductor 融合、内存或 kernel 性能；要看最终 IR 与 profiling。反之，有 graph break 也不总是 bug，它可能是保持语义的安全选择。

- **错误直觉**：`fullgraph=False` 时 `Tensor.item()` 能跑，所以 `export` 也能导出。  
  **正确认识**：`compile` 可回退 eager，`export` 要求图对未来输入 sound；数据依赖分支在两种 strict 下都会失败（16.3.8 实测），只是错误类型不同。

- **错误直觉**：`torch.export` 的 `strict=False` 是“不检查 soundness”。  
  **正确认识**：docstring（`torch/export/__init__.py:203-211`）说非 strict 模式仍验证多数关键假设，且不改变最终 IR/序列化格式；数据依赖 guard 仍会失败。strict 影响抓图路径与 Python 覆盖率，不是安全豁免。

- **错误直觉**：FakeTensor 只是“形状为空的 Tensor”，随便返回 `empty_like` 就可以。  
  **正确认识**：FakeTensor 需要准确传播 shape、stride、dtype、device，并在 dispatcher 层处理混合 subclass、mode 重复激活与 `NotImplemented`（`torch/_subclasses/fake_tensor.py:2304-2337`）；错误的 fake 规则会在导出/编译期埋下静默错误。

- **错误直觉**：FX 的 `symbolic_trace` 图就是 `torch.export` 的图。  
  **正确认识**：FX 记录 Python 调用（如 `torch.nn.functional.relu`）；`export` 会规范化成 functional ATen（`aten.relu.default`）并记录 shape 约束，二者目标不同。

- **错误直觉**：`GraphModule` 修改了 `gm.graph` 就会自动更新 `forward`。  
  **正确认识**：`torch/fx/graph_module.py:520-530` 提醒：只有重新赋值 `graph` 才自动重生成；直接编辑 graph 节点后需要 `recompile()`，否则运行的是旧代码。

- **错误直觉**：动态 shape 符号名（如 `s77`）是 API 契约。  
  **正确认识**：符号名随运行/版本变化；稳定契约是符号维度、`range_constraints` 与 placeholder 的 `meta["val"]` 元数据，不是字符串名字本身。

## 16.8 进阶层：缓存、动态 shape 与后端边界

1. **缓存与重编译的代价模型**：Dynamo 在首次编译与 guard 失败时付出编译成本，命中后执行优化代码。维护者调优时，要区分“首次编译慢”“shape 特化导致重复编译”“`RestartAnalysis` 重试”和“后端编译慢”；`TORCH_LOGS=recompiles`、`guards`、`dynamo` 与 `explain` 分别提供不同视角。不要只用一个计数判断问题。

2. **动态 shape 与符号化**：`torch.export` 用 `Dim` 与 `range_constraints` 把形状假设显式化；Dynamo 内部也有动态 shape 配置与符号 shape 环境。两者的共同问题是“哪些维度可以共享符号、哪些条件在运行时必须 guard/断言”。在 Ch 17 我们会看到 AOTAutograd 如何把这些信息带进 joint graph 与 Inductor。

3. **FakeTensor 与子类**：`FakeTensor.__torch_dispatch__` 对混合 subclass 与重复 mode 的处理说明它不只是“一个 meta Tensor”。自定义 wrapper subclass 与 FakeTensor 一起使用时，必须满足 Ch 14 的 traceable wrapper 协议，并确保嵌套 dispatch 不会无限递归。

4. **Export 训练 IR 与序列化**：`torch/export/_trace.py:2722` 显示 `pre_dispatch=True` 且 training IR rollout 开启时会走 `_export_for_training`；最终 IR 的选择会影响后续 decomposition、训练/推理语义与序列化。下游编译器或运行时消费 `ExportedProgram` 时，要把 IR 版本与算子集当作 ABI 的一部分审查。

5. **（guided）CUDA/Triton 与分布式编译**：本章实验都在 CPU wheel。CUDA 下的设备传播、Triton kernel、多卡编译、NCCL 与 DTensor 对 Dynamo/Export 的交互在本机无法实测；相关结论只能按源码阅读与官方文档给出，标 `guided`，不能把 CPU 的 guard/local 行为写成 GPU 实测。

## 动手练习

1. **改写 `06` 脚本做对照**：分别把模型改成 `return x * 2 + 1`、`return (x * 2 + 1).relu()`、`return x.sum().item()`，记录 `graph_count`、`graph_break_count`、`guard_count` 与首条 break reason。
2. **Shape guard 实验**：用 16.3.5 的自定义 backend 记录 `(4,) → (4,) → (5,) → (5,)` 四次调用，解释为什么图数量在第 3 次增加、第 4 次不再增加；再把 `(5,)` 改成 `(5, 1)`，观察 rank 变化是否触发新图。
3. **FakeTensor 元数据检查**：对 `x + y`（不同广播 shape）、`x.transpose(0, 1)`、`torch.cat` 三个表达式在 `FakeTensorMode` 下打印 shape、stride、dtype、device，并与真实 Tensor 输出对比；强调比较的是 metadata，不是数值。
4. **Export 动态维度实验**：把 16.3.7 的 `AddOne` 改成同时支持 `(B, 3)` 与 `(B, 4)` 输入（用 `Dim("batch")` 约束两处），检查 `range_constraints` 与 placeholder shape；再故意收紧 `max`，观察超界输入的错误。
5. **strict 路径对比**：构造一个不含数据依赖、但含 Python `list`/`dict` 结构的模块，分别用 `strict=False` 和 `strict=True` 导出，比较图、`range_constraints` 与错误信息；解释为什么 strict 可能报更多错但不应改变 soundness。

## 本章重点整理

- Dynamo 在 C 层通过 `torch/csrc/dynamo/eval_frame_cpp.cpp:639-640` 拦截帧，命中 code object extra state 中的 `CacheEntry`（guard_manager + 优化 code）；未命中则回调 Python 追踪。
- `compile_frame`（`torch/_dynamo/convert_frame.py:1341`）是 `torch.compile` 与 `torch.export` 共享的抓图前端；`transform_code_object` 解释字节码，`RestartAnalysis` 最多重试 100 次，`SkipFrame` 表示跳过当前帧。
- FX 是图表示层：`Tracer` 记录 Python 调用，`GraphModule` 动态创建实例子类并生成 `forward`；修改 graph 内容后需要 `recompile()`。
- guard 决定缓存是否复用；`SHAPE_ENV`、`GRAD_MODE`、`DETERMINISTIC_ALGORITHMS` 等 guard 来自 `_guards.py` 与 `guards.py`，`explain` 输出图数量、断点与 guard 列表。
- graph break 是默认 `compile` 的合法分段策略，`fullgraph=True` 把它变成硬错误；shape 变化触发新图/重编译，不是 graph break。
- FakeTensor 在无数据时传播 shape/stride/dtype/device；`FakeTensor.__torch_dispatch__` 处理混合 subclass、mode 与 `NotImplemented`，新算子必须有 meta/fake 实现。
- `torch.export` 输出 functional ATen 图、消除 Python 控制流、记录 shape 约束；`strict` 只改抓图路径，不放宽数据依赖假设；数据依赖分支在两种 strict 下都失败。
- 源码树（2.17 HEAD）与运行 wheel（2.16）不是同一快照；`s77` 等符号名与部分运行时输出属于 wheel 细节，源码行号只证明结构定位。

## 自我检核

- [ ] 能画出 `eval_frame_cpp → compile_frame → trace_frame → FX GraphModule → guards/cache` 的主线，并指出缓存挂在 code object extra state 上。
- [ ] 能解释 `graph_count=2`、`graph_break_count=1` 与 `fullgraph=True` 报错之间的联系，并说出 `Tensor.item()` 为什么触发断点。
- [ ] 能区分 shape guard 失败（重编译/新图）与 graph break（分段/eager 回退），并知道如何用自定义 backend 或 `explain` 观察。
- [ ] 能解释 FakeTensor 与 MetaTensor 的差别，以及为什么新算子缺少 fake 实现会让 compile/export 失败。
- [ ] 能说出 `torch.export` 的三条保证、`strict=False` 与 `strict=True` 的差异，以及为什么 strict 不能解决数据依赖分支。
- [ ] 能识别 `06_compile.txt` 中哪些是稳定行为、哪些是 runtime 版本输出细节，并知道动态 shape 符号名不是 BC 契约。

## 延伸阅读

- **本地 `torch/_dynamo/convert_frame.py:631-660`、`:1341-1450`**：`trace_frame`、共享 `compile_frame`、字节码变换、`RestartAnalysis` 与 `SkipFrame`。重点读 docstring 与重试上限，理解 `torch.compile`/`torch.export` 如何共用前端。
- **本地 `torch/csrc/dynamo/eval_frame_cpp.cpp:620-660` 与 `torch/csrc/dynamo/cache_entry.h:17-55`**：C 层帧回调与 code object 缓存结构；把 Python 侧的 `compile_frame` 与 C 侧 `get_compile_inputs` 连接起来。
- **本地 `torch/_subclasses/fake_tensor.py:2000-2012`、`:2273-2340`**：FakeTensor 的 MetaTensor + `fake_device` 设计，以及 `__torch_dispatch__` 对混合 subclass/mode 的处理；配合 Ch 08 的自定义算子 Fake 注册阅读。
- **本地 `torch/export/__init__.py:59-107`、`:203-227` 与 `torch/export/_trace.py:2641-2765`**：Export 的签名、三条保证、strict 语义、`pre_dispatch` 与 strict/non-strict 分流；这是判断导出行为的权威落点。
- **PyTorch Docs — torch.compile / torch.export（官方）**：https://pytorch.org/docs/stable/torch.compiler.html 与 https://pytorch.org/docs/stable/export.html 。读 graph break、动态 shape、export 限制与 debug 文档；与本章 CPU 实测和源码行号交叉核对。
- **本地 `torch/fx/graph_module.py:518-549` 与 `torch/fx/_symbolic_trace.py:815-840`**：FX 的图表示与 `GraphModule` 动态子类机制；适合与 `06_compile.txt` 的 `ops_per_graph` 对照，理解 Python 级 FX 与 ATen 级导出图的差别。

→ 下一章：[Ch 17 — AOTAutograd、Functionalization、Decomposition 与 Inductor 接口](./17-aot-autograd-inductor-and-compile.md)
