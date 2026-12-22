# Ch 27 — 模型导出与互操作：torch.export、TorchScript 与 ONNX

> **目标**：把训练好的 `nn.Module` 变成可交付的图：理解 `torch.export.export` 产出的 `ExportedProgram` 由什么组成，会用 `Dim` 声明动态 shape，知道 `.pt2` 归档里装了什么，能分辨 `torch.export`、`torch.compile`、TorchScript 与 ONNX 四条路径的边界。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，无 GPU；`onnx 1.24.0` 已装，`onnxscript` 与 `onnxruntime` 未装。所有实测输出来自本机 venv。

## 为什么需要这个？

训练循环跑通之后，模型仍然只是进程里的 Python 对象：权重在 `state_dict`，控制流在 Python 字节码里，shape 约束散落在各个 `assert` 和 `if` 中。换一台机器部署、交给推理引擎、转成 ONNX，或者编译到手机，都需要先把"这个模型算什么"固定下来。

`torch.save(model.state_dict())` 只保存权重，不保存计算图；加载方必须用同一份 Python 代码重新搭建结构。`torch.compile` 能优化执行速度，但它的产物仍留在当前进程和当前 PyTorch 版本里，不是可移植的交付格式。TorchScript 曾经承担"导出可序列化图"的角色，但它在 2.5 已标记弃用，本机 Python 3.14 下连 `torch.jit.trace` / `torch.jit.script` 都不再暴露。ONNX 解决跨框架和跨运行时的互操作，但它有自己的算子语义与 opset 版本，转换过程会引入新的约束。

`torch.export` 想解决的是中间那层：从 eager 模型捕获一份**只包含张量计算**的规范化图，附带形状约束与参数映射，既能本地重放，也能保存为 `.pt2`，再改写成 ONNX 或 ExecuTorch 等下游格式。它不追求保留 Python 控制流，而是要求你把动态分支改写成张量算子，或者明确声明哪些维度是动态的。

## 先建立直觉

把模型交付想成一次"把菜谱从厨师脑内写下来"的过程。eager 模型是厨师本人：看到食材才决定下一步；`torch.compile` 是给厨师配一个现场教练，边做边优化，但厨师仍站在厨房里；`torch.export` 是把菜谱写成标准步骤表，每一步只能是标准化操作（ATen 算子），并注明"几人份"的取值范围；下游的 ONNX / ExecuTorch 则是把这份步骤表翻译成另一家厨房的语言。

```text
Python 模型 (nn.Module + Python 控制流)
   │
   ├─ eager ────────────────► 原样执行，图不存在
   ├─ torch.compile ────────► 运行时捕获后优化，仍在当前进程
   │
   ├─ torch.export.export ──► ExportedProgram
   │      ├─ graph: 规范化 ATen 算子
   │      ├─ state_dict / graph_signature: 参数与输入输出
   │      ├─ range_constraints: 动态维度约束
   │      ├─ .module() 本地重放
   │      ├─ torch.export.save → .pt2（zip 归档）
   │      └─ 下游转换: ONNX / ExecuTorch（Edge dialect → .pte）
   │
   └─ TorchScript trace/script ► 旧路径（2.16 + Python 3.14 不暴露入口）
```

这张图有三个可独立回答的问题：捕获的是什么（张量图还是 Python 字节码）、交付物是什么（活对象、`ExportedProgram` 还是文件）、动态性由谁负责（导出时固定，还是用 `Dim` 写进约束）。后面的 API 都围绕这三问展开。

> 四条执行路径的总体对照在 [Ch 01 — PyTorch 全景](./01-pytorch-architecture-map.md) 的「四条路径」一节；`torch.compile` 的捕获边界和 graph break 在 [Ch 22 — torch.compile 边界](./22-torch-compile-boundary.md) 展开。

## 四条路径的职责边界

先把最容易混淆的一条分清楚：`torch.compile` **不产出可交付文件**。它是对正在运行的 Python 函数做一次图捕获，交给 backend 编译，然后继续在原进程里执行；捕获失败就回退到 eager 或分段执行。`torch.export` 则把捕获结果作为一个独立对象返回，目标是"离开当前 Python 执行也能重放"。

| 路径 | 捕获/产物 | 保留 Python 控制流 | 本机状态 | 典型用途 |
|---|---|---|---|---|
| eager | 无图 | 是 | 可用 | 调试、训练、动态逻辑 |
| `torch.compile` | Dynamo 图 + backend 编译结果 | 允许 graph break | 可用（Ch 22） | 同进程加速 |
| `torch.export` | `ExportedProgram`（ATen 图 + 约束） | 否，须改写 | 实测可用 | 交付、下游 lowering |
| `torch.jit.trace/script` | `ScriptModule` | trace 否 / script 子集 | 入口不暴露 | 旧项目迁移 |
| ONNX | `.onnx` 文件 | 否 | legacy 路径可用 | 跨框架推理 |
| ExecuTorch | Edge dialect → `.pte` | 否 | 未安装，guided | 移动端/嵌入式 |

## 导出第一个模型：ExportedProgram 的解剖

`torch.export.export(model, args)` 返回 `ExportedProgram`，不是原模型。它包含一份 FX `GraphModule`、一份 `state_dict`、一份 `graph_signature`、输入输出规格 `call_spec`，以及动态 shape 的 `range_constraints`。先看一个小 MLP 的导出结果，完整脚本见 [`code/27_01_export_basics.py`](./code/27_01_export_basics.py)。

```python
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


torch.manual_seed(0)
model = MLP().eval()
x = torch.randn(4, 8)
ep = torch.export.export(model, (x,))
print(type(ep).__name__, type(ep.graph_module).__name__)
print(ep.graph)
print("state_dict:", list(ep.state_dict))
print(ep.graph_signature)
with torch.inference_mode():
    print("max diff:", (ep.module()(x) - model(x)).abs().max().item())
```

本机实测输出：

```text
ExportedProgram GraphModule
graph():
    %p_fc1_weight : [num_users=1] = placeholder[target=p_fc1_weight]
    %p_fc1_bias : [num_users=1] = placeholder[target=p_fc1_bias]
    %p_fc2_weight : [num_users=1] = placeholder[target=p_fc2_weight]
    %p_fc2_bias : [num_users=1] = placeholder[target=p_fc2_bias]
    %x : [num_users=1] = placeholder[target=x]
    %linear : [num_users=1] = call_function[target=torch.ops.aten.linear.default](args = (%x, %p_fc1_weight, %p_fc1_bias), kwargs = {})
    %relu : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%linear,), kwargs = {})
    %linear_1 : [num_users=1] = call_function[target=torch.ops.aten.linear.default](args = (%relu, %p_fc2_weight, %p_fc2_bias), kwargs = {})
    return (linear_1,)
state_dict: ['fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias']
# inputs
p_fc1_weight: PARAMETER target='fc1.weight'
p_fc1_bias: PARAMETER target='fc1.bias'
p_fc2_weight: PARAMETER target='fc2.weight'
p_fc2_bias: PARAMETER target='fc2.bias'
x: USER_INPUT
# outputs
linear_1: USER_OUTPUT
max diff: 0.0
```

逐项读这份结果：

- 图的节点是 `call_function[target=torch.ops.aten.linear.default]`，不是 `nn.Linear` 对象。`nn.Module` 这层 Python 壳已经被拆掉，剩下的是规范化 ATen operator set；文档把这种图称为 normalized functional ATen operator set。
- 参数被提升成图输入 `p_fc1_weight` / `p_fc1_bias` 等，节点以 placeholder 出现；真正的参数张量放在 `ep.state_dict` 中，键名仍是 `fc1.weight`。`graph_signature` 把图里的 placeholder 和 `PARAMETER` / `USER_INPUT` / `USER_OUTPUT` 对上号，这就是"图输入"和"权重"分离的依据。
- `ep.graph_module` 是 `torch.fx.GraphModule`；`ep.module()` 返回的不是原 `MLP` 实例，而是把这份图与一份参数绑定后的 `GraphModule`。实测两者输出 `max diff: 0.0`。
- `torch.export.export` 在 2.16 的签名里 `strict` 默认是 `False`（实测 `inspect.signature(...).parameters["strict"].default` 为 `False`）。简单模块在 `strict=True/False` 下给出同样结构的图；`strict` 的差异主要体现在 autocast 区域和捕获路径，代码需要兼容两者时不要依赖隐式默认值。
- 导出发生在 `eval` 模式下更安全。若模块还处在 train 模式，`Dropout`、`BatchNorm` 的状态会被直接写进图里，后面会看到具体后果。

## 动态 shape：Dim、range_constraints 与 guard

默认导出会把示例输入的每个维度固定成静态值。要让 batch 维可变，用 `torch.export.Dim("batch", min=1, max=16)` 声明范围，并通过 `dynamic_shapes` 映射到输入。`run_decompositions()` 会进一步把高层算子拆成更基础的 ATen 算子；`torch.export.save/load` 则把 `ExportedProgram` 写成 `.pt2` 归档。下面这段脚本同时演示三件事。

```python
import os
import tempfile

import torch
import torch.nn as nn


class GELUMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


torch.manual_seed(0)
model = GELUMLP().eval()
x = torch.randn(4, 8)
batch = torch.export.Dim("batch", min=1, max=16)
ep = torch.export.export(model, (x,), dynamic_shapes={"x": {0: batch}})
print("range_constraints:", ep.range_constraints)
for n in (7, 16, 20):
    try:
        with torch.inference_mode():
            print(n, tuple(ep.module()(torch.randn(n, 8)).shape))
    except Exception as exc:
        print(n, type(exc).__name__, exc)
print(ep.run_decompositions().graph)
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "ep.pt2")
    torch.export.save(ep, path)
    print("pt2 bytes:", os.path.getsize(path))
    loaded = torch.export.load(path)
    print(type(loaded).__name__, loaded.range_constraints)
```

本机实测输出：

```text
range_constraints: {s77: VR[1, 16]}
7 (7, 3)
16 (16, 3)
20 AssertionError Guard failed: x.size()[0] <= 16
graph():
    %p_fc1_weight : [num_users=1] = placeholder[target=p_fc1_weight]
    %p_fc1_bias : [num_users=1] = placeholder[target=p_fc1_bias]
    %p_fc2_weight : [num_users=1] = placeholder[target=p_fc2_weight]
    %p_fc2_bias : [num_users=1] = placeholder[target=p_fc2_bias]
    %x : [num_users=1] = placeholder[target=x]
    %permute : [num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%p_fc1_weight, [1, 0]), kwargs = {})
    %addmm : [num_users=1] = call_function[target=torch.ops.aten.addmm.default](args = (%p_fc1_bias, %x, %permute), kwargs = {})
    %gelu : [num_users=1] = call_function[target=torch.ops.aten.gelu.default](args = (%addmm,), kwargs = {})
    %permute_1 : [num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%p_fc2_weight, [1, 0]), kwargs = {})
    %addmm_1 : [num_users=1] = call_function[target=torch.ops.aten.addmm.default](args = (%p_fc2_bias, %gelu, %permute_1), kwargs = {})
    return (addmm_1,)
pt2 bytes: 12400
ExportedProgram {s77: VR[1, 16]}
```

几个关键点：

- `range_constraints` 里是符号维度 `s77: VR[1, 16]`。这是**运行时契约**：输入 batch 小于 1 或大于 16 时，`ep.module()` 会在运行时报 `AssertionError: Guard failed: x.size()[0] <= 16`，而不是在导出时报。也就是说，导出只验证示例输入满足约束；部署时必须保证真实批量落在区间内。
- `Dim` 还提供 `Dim.AUTO`、`Dim.DYNAMIC` 与 `Dim.STATIC` 三种 hint（源码见 [`torch/export/dynamic_shapes.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/export/dynamic_shapes.py) 的 `class Dim`）。命名 `Dim` 适合需要精确上下界和维度关系的场景；`AUTO` 让导出器推断，灵活性更高，但约束形状由工具决定，需要在结果里检查 `range_constraints`。
- `dynamic_shapes` 的 dict 键必须和 `forward` 的形参名一致。对 `forward(self, x)` 写 `{"x": {0: batch}}` 可用；若直接导出 `nn.Linear`（其 `forward` 形参名是 `input`），写 `{"x": ...}` 会得到真实错误：`UserError ... top-level keys must be the arg names ['input']`。按 `forward` 签名写，或传与位置参数对齐的 list/tuple。
- `run_decompositions()` 把 `aten.linear` 拆成 `aten.permute` + `aten.addmm`，`GELU` 保留为 `aten.gelu`。分解改变的是算子粒度：高层复合算子交给已注册的分解规则，得到更接近后端/编译器核心集合的图。它不改变语义（实测分解后 `assert_close` 与原 eager 输出一致）；需要自定义分解时给 `run_decompositions(decomp_table={...})` 传表。
- `torch.export.save` 写出的 `.pt2` 是 zip 归档，实测约 12 KB；`torch.export.load` 会恢复成 `ExportedProgram`，并且 `range_constraints` 也保留。归档内部包含 `exported_program/models/model.json`（序列化的图）、`data/weights/*`（参数与 buffer）、`data/sample_inputs/model.pt` 以及版本与字节序元数据；2.16 的文档仍标它 "under active development"，跨版本加载要谨慎。

## 导出失败的边界：数据依赖控制流、随机性与可变状态

`torch.export` 的目标是张量图，因此"Python 里根据张量值决定走哪条分支"无法被静态记录。下面这段脚本同时展示控制流失败、`.item()` 的两种情况，以及 train 模式 Dropout 被固化进图后的重放结果。

```python
import torch
import torch.nn as nn


class Branch(nn.Module):
    def forward(self, x):
        if x.sum() > 0:
            return x + 1
        return x - 1


class Drop(nn.Module):
    def __init__(self):
        super().__init__()
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        return self.drop(x)


try:
    torch.export.export(Branch(), (torch.randn(4),))
except Exception as exc:
    print(type(exc).__name__, str(exc).splitlines()[0])

torch.manual_seed(0)
ep = torch.export.export(Drop(), (torch.ones(6, 4),))
print(ep.graph)
with torch.inference_mode():
    print(ep.module()(torch.ones(6, 4))[0].tolist())
    print(ep.module()(torch.ones(6, 4))[0].tolist())
```

本机实测输出（节选，省略 torch 内部日志）：

```text
GuardOnDataDependentSymNode Could not guard on data-dependent expression Eq(u0, 1) (unhinted: Eq(u0, 1)).
graph():
    %x : [num_users=1] = placeholder[target=x]
    %dropout : [num_users=1] = call_function[target=torch.ops.aten.dropout.default](args = (%x, 0.5, True), kwargs = {})
    return (dropout,)
[0.0, 0.0, 2.0, 0.0]
[2.0, 0.0, 0.0, 0.0]
```

这里有三条不同的结论，不要混成一条：

1. **数据依赖的控制流直接失败**：`if x.sum() > 0` 要读张量值，导出器只能发出 `GuardOnDataDependentSymNode`。改写成 `torch.where(cond, x + 1, x - 1)` 这类张量算子，或在模型外决定分支，才能导出。`torch.export` 不会替你猜运行时走哪边。
2. **`.item()` 不一定报错**：若 `item()` 的结果还留在张量表达式里，例如 `x * x.sum().item()`，2.16 可以把它记录成 `aten.item.default` 节点（见 [`code/27_03_export_errors_and_onnx.py`](./code/27_03_export_errors_and_onnx.py) 的实测图）；只有结果被 Python 用在分支或循环条件里时才会触发数据依赖 guard。问题在"拿张量值做 Python 决策"，不在 `item()` 这个调用本身。
3. **Dropout 在 train 模式下会被写成 `training=True`**：导出的图保留随机 dropout，两次重放得到不同结果（上面两行不同）。导出前调用 `model.eval()`，并在模型里避免依赖外部随机状态；`BatchNorm` 的 running stats 也是 buffer，训练模式会更新它，导出时同样需要明确 eval 语义。若模型里有 `self.count += 1` 这样的 buffer 变异，导出结果会出现 `aten.add_` 与 `aten.copy_` 节点以保留副作用，但推理场景通常应去掉这类状态。

## TorchScript：legacy 路径与本机现状

TorchScript 是 `torch.export` 之前的交付方案：`trace` 记录一次执行经过的算子（丢掉数据依赖控制流），`script` 尝试把 Python 子集编译成 TorchScript IR。它在 PyTorch 2.5 已被标记弃用，文档建议新代码迁移到 `torch.compile` / `torch.export`。本机环境的实测状态很直接：

```python
import torch
print("trace:", hasattr(torch.jit, "trace"), "| script:", hasattr(torch.jit, "script"))
print("jit file:", torch.jit.__file__.split("site-packages/")[-1])
```

本机实测输出：

```text
trace: False | script: False
jit file: torch/jit/__init__.py
```

`torch.jit` 模块存在，也还导出 `ScriptModule`、`export`、`Annotation` 等符号，但 `torch/jit/__init__.py` 不再导出 `trace` / `script`；同时 `torch/jit/_trace.py` 与 `torch/jit/_script.py` 在 `sys.version_info >= (3, 14)` 分支发出 "not supported in Python 3.14+" 警告（源码行 957 与 1328）。因此在 Python 3.14 + torch 2.16 下，本课不把 TorchScript 当作可执行路径，也不伪造其输出。

旧 Python（如 3.11/3.12）上 `torch.jit.trace` / `script` 的概念仍值得知道：`trace` 适合无控制流、无数据依赖的纯张量模块，产出 `ScriptModule`，可以 `torch.jit.save`；`script` 限制更多，需要类型标注与 TorchScript 支持的 Python 子集。若接手旧项目，先确认迁移到 `torch.export` 是否可行，不要在新项目里继续使用 TorchScript。这里的旧版本行为属于 **guided**：本机未执行。

## ONNX 互操作：新默认需要 onnxscript，legacy 路径可实测

ONNX 是跨框架交换格式：图由标准算子（`Gemm`、`Relu`、`Conv` 等）和 opset 组成，运行时可以是 ONNX Runtime、TensorRT、OpenVINO 等。PyTorch 2.16 的 `torch.onnx.export` 签名里 `dynamo` 默认是 `True`——新的导出路径基于 `torch.export`，源码 `torch/onnx/_internal/exporter/_core.py` 在模块顶层 `import onnxscript`。本机没有装 `onnxscript`，所以默认路径的真实结果是 `ModuleNotFoundError`；旧路径 `dynamo=False` 仍可工作（会发 DeprecationWarning）。

```python
import os
import tempfile
import warnings

import torch
import torch.nn as nn

model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3)).eval()
x = torch.randn(4, 8)
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "model.onnx")
    try:
        torch.onnx.export(model, (x,), path)
    except Exception as exc:
        print("default:", type(exc).__name__, exc)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.onnx.export(
            model, (x,), path, dynamo=False,
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=20,
        )
    print("warnings:", sorted({w.category.__name__ for w in caught}))
    import onnx

    m = onnx.load(path)
    onnx.checker.check_model(m)
    print("nodes:", [n.op_type for n in m.graph.node])
    dims = m.graph.input[0].type.tensor_type.shape.dim
    print("input:", [d.dim_param or d.dim_value for d in dims])
```

本机实测输出：

```text
default: ModuleNotFoundError No module named 'onnxscript'
warnings: ['DeprecationWarning']
nodes: ['Gemm', 'Relu', 'Gemm']
input: ['batch', 8]
```

- 默认 `dynamo=True`：走 `torch.export.ExportedProgram` → ONNX Script 的翻译路径；本机缺 `onnxscript`，未执行。该路径还依赖 `onnx` 与 `onnx_ir` 等包，属于 **guided**：按官方 `onnx.html` / `onnx_export.html` 的安装说明补依赖后再验证，不要复用 `dynamic_axes` 之外的旧参数假设。
- `dynamo=False`：走旧的 TorchScript-based exporter，本机实测生成成功，`onnx.checker.check_model` 通过；opset 20 下两层全连接变成 `Gemm`、`Relu`、`Gemm`，动态 batch 维名 `batch` 被保留。警告 "legacy TorchScript-based ONNX export" 在 2.16 仍会发出，新项目应优先解决 `onnxscript` 依赖并迁移到默认路径。
- 本机没有 `onnxruntime`（实测 `ModuleNotFoundError`），因此"ONNX 文件能被 ONNX Runtime 跑出数值"这一步未实测，属于 **guided**；这里只验证了文件结构、checker 与输入维度声明。安装 `onnxruntime` 后应拿同一输入比较 PyTorch 与 ONNX 输出，确认容差。
- `dynamic_axes` 与 `dynamic_shapes` 属于两条不同路径：`dynamic_axes` 配 `dynamo=False`，`dynamic_shapes` 配 `dynamo=True`，不要混用。

## ExecuTorch 与移动端：guided

ExecuTorch 把 PyTorch 模型带到手机和嵌入式设备。不在本机安装范围，属于 **guided**；依据 [ExecuTorch 官方导出文档](https://docs.pytorch.org/executorch/stable/using-executorch-export.html)，主流程是：

```text
nn.Module → torch.export.export → ExportedProgram
       → exir.to_edge_transform_and_lower(...)  （partition 到 backend delegate）
       → to_executorch(...) → 序列化 .pte
       → 设备上的 ExecuTorch runtime 加载 .pte
```

这里的关键概念是 **Edge dialect**：对导出的 ATen 图做移动端友好的改写与分区，部分子图交给 XNNPACK、CoreML、Vulkan 等 backend。它与 `torch.export` 的关系是"下游消费者"：先有 `ExportedProgram`，再谈 `.pte`；不要在 ExecuTorch 里重新用 Python 控制流定义模型。本机未安装 `executorch`，也没有移动设备，未执行任何 `.pte` 步骤。

## 底层机制：ExportedProgram、FX 与 `.pt2`

`torch.export` 的图捕获发生在 fake tensor 上：给模型一组与真实输入同 shape/dtype 的 `FakeTensor`，算子照常走 dispatcher，但不真正分配数据；导出器记录 `aten` 节点、把参数与 buffer 提升为图输入，并对 `SymInt` 维度建立形状约束。生产出的 `ExportedProgram` 本质上是一个"带元数据的 FX `GraphModule`"——`ep.graph_module` 是 `GraphModule`，`ep.graph` 是它的 FX `Graph`，`ep.state_dict` 与 `graph_signature` 告诉你参数如何绑定。`torch.export` 的文档把结果描述为规范化、函数式的 ATen 图，并记录未来输入所需的 shape 约束，这些约束就是上面看到的 `range_constraints` 与 guard。

`.pt2` 归档把这份图、权重、示例输入和版本信息打包成一个 zip。可以用 Python 的 `zipfile` 打开查看（本机实测 `torch.export.save` 写出 zip，含 `models/model.json`、`data/weights/weight_*`、`data/sample_inputs/model.pt` 等）。它的边界也很清楚：`torch.export.load` 在文档中警告底层使用 pickle，"**Never load data from an untrusted source**"，并且格式仍在演进，跨 PyTorch 版本不保证直接可读。需要跨版本部署时，优先在目标版本重新导出，或走 ONNX/ExecuTorch 这类独立格式。

与 FX 的关系可以一句话总结：`torch.export` 的产物就是 FX 图，但比普通 `torch.fx.symbolic_trace` 多做了三件事——用 fake tensor 捕获、规范化 ATen 算子与参数提升、记录 shape 约束与可序列化归档。Ch 29 会直接用 FX 和 `make_fx` 观察图结构；现阶段先建立这个判断：导出图是 FX 图的一种更严格形态。

## 踩雷集锦

1. **把 `torch.compile` 当导出工具**：`torch.compile(model)` 返回 `OptimizedModule`，仍在当前进程和当前 PyTorch 中运行；不能当作 `.pt2`/`.onnx` 交付给别的运行时。需要交付时用 `torch.export`。
2. **忘记 `model.eval()`**：Dropout 导出成 `dropout(..., True)`，重放结果随机；BatchNorm 的训练态统计也会进入图。导出前固定模式，并用两次重放比较输出。
3. **用张量值控制 Python 分支**：`if x.sum() > 0`、`while x.max() > 0`、把 `.item()` 结果用于 Python 判断都会触发数据依赖 guard；改写成 `torch.where` 等张量算子，或把决策移到模型外。
4. **`dynamic_shapes` 的键名猜错**：dict 顶层键必须是 `forward` 的形参名（`nn.Linear` 是 `input` 而不是 `x`）；传错会在导出前得到 `UserError`。用 tuple/list 按位置传更稳。
5. **把 `Dim(min, max)` 当装饰**：真实输入超出区间会在运行时抛 `Guard failed`；部署批量范围变化时要重新导出或放宽约束，并补充边界测试。
6. **认为 ONNX 默认路径开箱即用**：2.16 默认 `dynamo=True` 需要 `onnxscript`；缺包会直接 `ModuleNotFoundError`。先检查依赖，确认是走新路径还是显式 `dynamo=False`。
7. **把 TorchScript 当新项目入口**：本机 Python 3.14 不暴露 `trace/script`，且 TorchScript 已弃用；旧代码迁移优先 `torch.export`，临时保留时标注版本限制。
8. **直接 `torch.export.load` 不可信文件**：官方文档明确提醒底层 pickle；只加载自己生成或可信来源的 `.pt2`。

## 进阶：再往深一层

- **自定义分解表**：`ep.run_decompositions(decomp_table={...})` 可以把自己的复合算子映射到目标后端认识的核心算子；[`torch.export` 文档](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/export.html) 的 decomposition 小节给出表结构与默认分解集合。分解越彻底，下游越容易匹配，但图节点数量会增加。
- **`strict` 与 autocast**：2.16 文档指出 `strict=True` 会把子模块内的 autocast 区域提升到顶层，影响 `unflatten` 和 `preserve_module_call_signature`；使用 autocast 的模型默认 `strict=False` 更合适，并在导出后核对 cast 节点是否仍在预期位置。
- **`draft_export`**：导出失败时，`torch.export.draft_export` 会尽量生成带警告的草稿程序，用来一次收集多个导出问题；它不保证语义等价，不能直接交付。适合在迁移大模型时定位问题清单。
- **约束关系**：命名 `Dim` 之间可以写线性关系（如 `3 * s0 + 4`），超出关系的输入由 guard 拒绝；复杂动态 shape 场景要读 `range_constraints` 并设计对应边界测试，而不是只测示例 batch。
- **ONNX 新路径的 `verify=True`**：安装 `onnxscript` 后，`torch.onnx.export(..., verify=True)` 会用 ONNX Script evaluator 校验导出结果；本机缺依赖未实测，属于 guided，验证步骤应结合 `onnx.checker` 与真实 runtime 数值对比。

## 动手练习

1. 把 `MLP` 里的 `ReLU` 换成 `GELU`，导出后查看 `ep.graph`，再用 `run_decompositions()` 对比节点差异；用 `torch.testing.assert_close` 验证两条路径输出一致。
2. 给 `forward(self, x, mask)` 增加第二个输入，写一个按 `mask` 做加权的张量表达式；用 `torch.export.export(model, (x, mask))` 导出，观察 `graph_signature` 的 `USER_INPUT` 数量。
3. 故意写 `if x.sum() > 0:` 触发导出错误，记录异常类型与首行；再改成 `torch.where(x.sum() > 0, x + 1, x - 1)` 并重新导出，确认图里出现 `aten.where`。
4. 用 `Dim("batch", min=2, max=8)` 导出，分别跑 batch 1、2、8、9，记录哪些通过、哪些抛 `Guard failed`；思考生产输入校验应放在哪一层。
5. 导出 `.pt2` 并用 `zipfile` 列出条目；再对同一模型用 `dynamo=False` 导 ONNX，比较两个归档的组成差异。

## 本章重点整理

- `torch.export.export` 在 fake tensor 上捕获模型，产出 `ExportedProgram`：FX 图（规范化 ATen 算子）+ `state_dict` + `graph_signature` + `range_constraints`；`ep.module()` 返回可重放的 `GraphModule`。
- `torch.compile` 是进程内优化，`torch.export` 是可交付图；TorchScript 是已弃用的旧路径，本机 Python 3.14 不暴露 `trace/script`。
- 动态 shape 用 `torch.export.Dim` 声明范围，约束表现为 `range_constraints` 与运行时 guard；dict 键必须匹配 `forward` 形参名。
- `run_decompositions()` 把高层算子拆到核心 ATen 集合；`torch.export.save/load` 读写 `.pt2` zip（参数、图 JSON、示例输入、元数据）。
- 数据依赖控制流、train 模式 Dropout、外部可变状态都会破坏可导出性；导出前 `eval()`、消除 Python 分支、明确 buffer 语义。
- 2.16 的 `torch.onnx.export` 默认 `dynamo=True` 需要 `onnxscript`；本机实测 `dynamo=False` 的 legacy 路径可生成 opset 20 模型，数值执行需另装 `onnxruntime`（guided）。
- ExecuTorch 与 ONNX 都是 `ExportedProgram` 的下游消费者；`.pt2` 仍标开发中且加载用 pickle，只加载可信文件。

## 自我检核

- [ ] 不看笔记，能画出 `nn.Module → torch.export → ExportedProgram → .pt2/ONNX/ExecuTorch` 的流程，并说出每一步的产物。
- [ ] 能解释 `graph_signature` 里的 `PARAMETER`、`USER_INPUT` 与 `state_dict` 键名的对应关系；为什么参数会变成图里的 placeholder？
- [ ] 能预测把 `if x.sum() > 0` 写进 `forward` 会在导出时发生什么，以及为什么 `x * x.sum().item()` 却能导出。
- [ ] 能说出 `Dim("batch", min=1, max=16)` 的约束在哪一层生效，超出范围时抛什么；`dynamic_shapes` 键名为什么对 `nn.Linear` 是 `input`？
- [ ] 能解释 `run_decompositions()` 把 `linear` 变成 `permute + addmm` 的目的，以及 `.pt2` 归档里至少三类内容。
- [ ] 能说出本机 `torch.jit.trace/script` 的状态与原因，以及 ONNX 默认路径失败时缺什么依赖、如何验证 legacy 结果。
- [ ] 能列出至少四个导出踩雷点，并说明各自的修复方向。

## 延伸阅读

- **[torch.export 用户指南（PyTorch 2.16）](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/export.html)**
  - **读哪里**：`torch.export` 的导出 IR、训练与推理区分、`strict` 路径、限制列表；再看 `Limitations of torch.export`。
  - **能学到什么 / 关联**：本章的 `ExportedProgram`、动态 shape 与限制条目都来自这份指南；它解释了为什么导出要求消除 Python 控制流，以及 `strict` 与 autocast 的边界。
- **[torch.export API Reference（PyTorch 2.16）](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/export/api_reference.html)**
  - **读哪里**：`torch.export.export`、`ExportedProgram` 的属性与方法（`graph`、`graph_signature`、`run_decompositions`、`module`）、`torch.export.save/load`。
  - **能学到什么 / 关联**：把本章实测的属性逐项对照官方定义；需要查默认参数、签名和 `run_decompositions(decomp_table=...)` 用法时，这里是权威入口。
- **[torch.export 示例库（ExportDB，PyTorch 2.16）](https://docs.pytorch.org/docs/2.16/generated/exportdb/index.html)**
  - **读哪里**：`python.control-flow`、`torch.dynamic-shape`、`python.object-model` 等类别的最小示例。
  - **能学到什么 / 关联**：本章的数据依赖 `if` 失败与 `Dim` 用法都有对应条目；遇到"这个写法能不能导出"时，先对照 ExportDB 的改写模式。
- **[torch.onnx（PyTorch 2.16）](https://docs.pytorch.org/docs/2.16/onnx.html) 与 [torch.onnx.export 文档](https://docs.pytorch.org/docs/2.16/onnx_export.html)**
  - **读哪里**：新 `dynamo=True` 导出路径、`onnxscript` 依赖与安装、`dynamic_shapes` 与 `dynamic_axes` 的区分、`verify` 选项。
  - **能学到什么 / 关联**：解释本章 ONNX 默认路径为何在本机报 `No module named 'onnxscript'`，以及补依赖后应该怎么验证新路径。
- **[TorchScript 源码：`torch/jit/_trace.py` 与 `_script.py`（v2.16.0）](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/jit/_trace.py)**
  - **读哪里**：`trace` / `script` 定义与 `sys.version_info >= (3, 14)` 警告分支（`_trace.py` 约 957 行、`_script.py` 约 1328 行），再看 `torch/jit/__init__.py` 的导出列表。
  - **能学到什么 / 关联**：解释本机 `hasattr(torch.jit, "trace") == False` 的来源，帮助判断接手旧 TorchScript 项目时的迁移风险。
- **[ExecuTorch — Model Export and Lowering](https://docs.pytorch.org/executorch/stable/using-executorch-export.html)**
  - **读哪里**：`torch.export.export → to_edge_transform_and_lower → to_executorch` 的流程与 `.pte` 概念。
  - **能学到什么 / 关联**：本章 ExecuTorch 段落即依据此文档；它说明 `ExportedProgram` 如何作为移动端 lowering 的入口，以及 Edge dialect 的职责。

导出解决的是"把模型固定成可交付的图"。下一章讨论模型固定下来之后如何让推理本身更快：`inference_mode`、量化、KV cache 与 `torch.compile` 的推理取舍。

→ [Ch 28 — 推理优化：inference_mode、量化与 KV cache](./28-inference-optimization.md)
