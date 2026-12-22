# Ch 12 — nn.Module 体系：Parameter、Buffer、模块树与 hooks

> **目标**：理解 `nn.Module` 如何把张量组织成可训练、可保存、可遍历的模块树；能解释 `Parameter` 与普通 Tensor 的区别、`train()/eval()` 改变什么、`__call__` 与 hooks 的执行顺序，并能定位模块注册失败的原因。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。本章不涉及 CUDA；`torch.nn` 源码按 GitHub `v2.16.0` tag 对照。

## 为什么需要这个？

只写数学表达式时，一个模型可以写成 `y = x @ W.T + b`。训练还需要回答四组工程问题：

1. 哪些张量需要梯度、要交给优化器更新？
2. 哪些张量只是统计量，例如 BatchNorm 的 running mean，不该被梯度更新，但要随 checkpoint 保存？
3. 哪些子计算可以整体切换到评估模式，或者递归地移动到另一个设备？
4. 调用 `model(x)` 时，前向、反向 hook 在什么顺序触发；为什么直接调 `model.forward(x)` 会跳过它们？

如果把这些责任都塞进普通 Python 对象，每个训练脚本都要自己维护参数列表、保存哪些张量、递归切换模式和设备。PyTorch 的 `nn.Module` 解决的是**注册与生命周期**问题：它把模块组织成一棵树，用三张注册表记录参数、缓冲区和子模块，再沿着命名的路径提供统一的遍历、保存和模式切换接口。

历史地看，早期框架常常先声明完整的静态图，再统一管理变量与初始化；PyTorch 选择 define-by-run，把模型当成普通 Python 程序，同时用 `nn.Module` 把运行时需要跟踪的状态显式标出来。`Parameter` 和 `Buffer` 不是数学运算需要的东西，而是运行时为了训练、序列化和迁移而加的标记。明白这一层，才能理解为什么“把 Tensor 存在属性里”和“注册一个 Parameter”行为完全不同。

## 先建立直觉

把一个模型想成一棵带标签的文件树：

```
TinyNet (根模块)
├── _parameters
│   └── "w"             -> Parameter([1., 2.])
├── _buffers
│   ├── "running"       -> Tensor([0., 0.])     persistent=True
│   └── "tmp"           -> Tensor([1., 1.])     persistent=False
├── _modules
│   ├── "lin"           -> Linear(2, 1, bias=False)
│   └── "layers"        -> ModuleList([Linear(2,2), Linear(2,2)])
└── __dict__ 里的普通属性
    ├── plain           -> Tensor([3., 4.])     不在任何注册表里
    └── python_list     -> [Linear(2,2)]        没有被注册
```

在 `nn.Module` 视角里，状态有四种身份：

| 身份 | 怎样进入模块 | 会进 `parameters()` | 会进 `state_dict()` | 会被 `.to()`/`apply()` 递归处理 |
|---|---|---|---|---|
| `nn.Parameter` | `self.w = nn.Parameter(...)` | 会 | 会 | 会 |
| 持久 buffer | `register_buffer(name, tensor)` | 不会 | 会 | 会 |
| 非持久 buffer | `register_buffer(name, tensor, persistent=False)` | 不会 | 不会 | 会 |
| 普通属性 / Python list | `self.x = ...` | 不会 | 不会 | 不会自动处理容器里的模块 |

模块树和名字路径是对应的：嵌套模块的参数名用点号连接，例如 `layers.0.weight`。优化器、保存逻辑和调试工具都依赖这些名字，而不是靠 Python 反射去猜哪些属性是参数。

> 如果你对 Tensor 与 Storage 的关系还不熟，可回看 [Ch 03 — Tensor 模型](./03-tensor-model.md) 和 [Ch 06 — 内存布局](./06-memory-layout-views-and-contiguity.md)。本章关心的是模块如何“登记”张量，不重复讲 stride 和 storage。

## 模块树：三张注册表与命名路径

下面的片段可直接运行；完整实验脚本在 [`code/12_01_module_tree.py`](./code/12_01_module_tree.py)。它对比了 Parameter、普通 Tensor、持久/非持久 buffer、`ModuleList` 和 Python list：

```python
import torch
from torch import nn


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([1.0, 2.0]))
        self.plain = torch.tensor([3.0, 4.0])
        self.register_buffer("running", torch.zeros(2))
        self.register_buffer("tmp", torch.ones(2), persistent=False)
        self.lin = nn.Linear(2, 1, bias=False)
        self.layers = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
        self.python_list = [nn.Linear(2, 2)]
        with torch.no_grad():
            self.lin.weight.copy_(torch.tensor([[1.0, -1.0]]))

    def forward(self, x):
        return self.lin(x) + self.w.sum()


def zero_bias(module):
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


net = TinyNet()
print("params:", [n for n, _ in net.named_parameters()])
print("buffers:", [n for n, _ in net.named_buffers()])
print("state:", list(net.state_dict()))
print("children:", [n for n, _ in net.named_children()])
print("plain registered:", any(p is net.plain for p in net.parameters()))
net.layers[0].requires_grad_(False)
print("trainable:", sum(p.numel() for p in net.parameters() if p.requires_grad))
net.apply(zero_bias)
print("zeroed biases:", sum(int(m.bias.abs().sum()) for m in net.modules() if isinstance(m, nn.Linear) and m.bias is not None))
```

运行：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/12_01_module_tree.py
```

本机实测输出：

```text
params: ['w', 'lin.weight', 'layers.0.weight', 'layers.0.bias', 'layers.1.weight', 'layers.1.bias']
buffers: ['running', 'tmp']
state: ['w', 'running', 'lin.weight', 'layers.0.weight', 'layers.0.bias', 'layers.1.weight', 'layers.1.bias']
children: ['lin', 'layers']
plain registered: False
trainable: 10
zeroed biases: 0
```

逐项读这份输出：

- `w` 是显式创建的 `nn.Parameter`，所以出现在 `named_parameters()`；`plain` 只是普通 Tensor 属性，不在参数表里，`plain registered: False` 直接验证了这一点。
- `running` 和 `tmp` 都是 buffer，会出现在 `named_buffers()` 和 `.to()` 的递归处理里；但 `tmp` 设置了 `persistent=False`，所以不出现在 `state_dict()` 中。这个区别适合存放“运行时可重算、无需保存”的缓存。
- `children` 只有 `lin` 和 `layers`，Python list 属性 `python_list` 不会进入 `_modules`，里面的 `Linear` 也不会出现在参数表或 `state_dict()` 里。把列表换成 `nn.ModuleList` 才会注册。
- 参数总数是 16：`w` 2 个，`lin.weight` 2 个，两个 `Linear(2,2)` 各 6 个（4 个权重 + 2 个偏置）。冻结 `layers[0]` 后，`requires_grad=True` 的元素剩 10 个；`requires_grad_(False)` 只冻梯度，不删除参数，所以它仍在 `named_parameters()` 和 `state_dict()` 里。
- `apply(zero_bias)` 会递归遍历模块树（包含根模块），所以所有带 bias 的 `Linear` 都被清零，`zeroed biases: 0`。

`Parameter` 在类型上是 `Tensor` 的子类，默认 `requires_grad=True`。它被赋给 `Module` 属性时，`Module.__setattr__` 会拦截这次赋值并把它放进 `_parameters`；普通 Tensor 赋值则落到对象的 `__dict__`，不会触发注册。源码位置见 [`torch/nn/modules/module.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py) 的 `__setattr__`、`register_parameter`、`register_buffer` 与 [`torch/nn/parameter.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/parameter.py) 的 `Parameter` 定义。

## 调用路径与 hooks

`model(x)` 不是直接调用 `forward`。核心路径是：

```
model(x)
  └─ Module.__call__        (torch/nn/modules/module.py)
       └─ _wrapped_call_impl
            └─ _call_impl
                 ├─ forward_pre hooks
                 ├─ forward(*args, **kwargs)
                 ├─ forward hooks（可以替换输出）
                 └─ 把输出包成 BackwardHook 节点（注册了 full_backward hooks 时）
```

下面这段代码同时验证两件事：hooks 的触发顺序，以及 `train()` / `eval()` 对 Dropout 和 BatchNorm 的影响。完整脚本见 [`code/12_02_call_hooks_modes.py`](./code/12_02_call_hooks_modes.py)。

```python
import torch
from torch import nn

trace = []


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(2.0))

    def forward(self, x):
        trace.append("forward")
        return x * self.w


m = Scale()
h1 = m.register_forward_pre_hook(lambda mod, args: trace.append("pre"))
h2 = m.register_forward_hook(lambda mod, args, out: trace.append("fwd_hook"))
h3 = m.register_full_backward_hook(lambda mod, gi, go: trace.append("bwd_hook"))
x = torch.tensor([3.0], requires_grad=True)
m(x).sum().backward()
print("hooks:", trace)
trace.clear()
m.forward(x)
print("direct:", trace)
for h in (h1, h2, h3):
    h.remove()

torch.manual_seed(0)
d = nn.Dropout(0.5)
z = torch.ones(6)
print("dropout train:", d(z).tolist(), d.training)
d.eval()
print("dropout eval:", d(z).tolist(), d.training)

bn = nn.BatchNorm1d(2)
data = torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
print("bn train row0:", [round(v, 4) for v in bn(data)[0].tolist()])
print("bn stats:", [round(v, 4) for v in bn.running_mean.tolist()], [round(v, 4) for v in bn.running_var.tolist()], bn.num_batches_tracked.item())
bn.eval()
print("bn eval row0:", [round(v, 4) for v in bn(data)[0].tolist()])
lin = nn.Linear(2, 1)
lin.eval()
y = lin(torch.ones(1, 2, requires_grad=True))
print("eval requires_grad:", y.requires_grad)
```

本机实测输出：

```text
hooks: ['pre', 'forward', 'fwd_hook', 'bwd_hook']
direct: ['forward']
dropout train: [0.0, 0.0, 2.0, 0.0, 0.0, 0.0] True
dropout eval: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] False
bn train row0: [-1.2247, -1.2247]
bn stats: [0.3, 0.6] [1.3, 2.5] 1
bn eval row0: [0.6139, 0.8854]
eval requires_grad: True
```

读法：

- 通过 `m(x)` 调用时，顺序是 `forward_pre` → `forward` → `forward_hook`；`full_backward_hook` 不发生在 forward 阶段，而是在 `backward()` 里梯度经过该模块时触发，所以整体 trace 最后出现 `bwd_hook`。完整脚本还记录了梯度参数：`grad_input=(tensor([2.0]),)`、`grad_output=(tensor([1.0]),)`，与 `y = x * 2` 的导数一致。
- `m.forward(x)` 直接绕过 `__call__` 和 `_call_impl`，所以 trace 只有 `['forward']`。这就是为什么调试、记录激活或修改输出时不能直接调用 `forward`，否则所有 hook 都会消失。
- `remove()` 返回一个 `RemovableHandle`，调用 `handle.remove()` 会把对应 hook 从模块字典里移除；注册多个 hook 时按插入顺序执行（全局 hook 在模块局部 hook 之前，见下一节）。
- `Dropout(0.5)` 在 train 模式把部分元素置零，并把保留元素乘以 `1 / (1 - 0.5) = 2`；`eval()` 后直接返回输入。输出中的 `[0, 0, 2, 0, 0, 0]` 是固定 `manual_seed(0)` 下的结果，不是所有 p=0.5 运行都会恰好保留一个元素。
- `BatchNorm1d(2)` 在 train 模式用当前 batch 的均值/方差归一化，并更新 `running_mean`、`running_var`、`num_batches_tracked`；`eval()` 后改用 running 统计量，且不再更新 `num_batches_tracked`。所以同一组 `data` 在 train 和 eval 下输出不同，`bn stats` 中的 1 在 eval 后仍是 1。
- `lin.eval()` 后 `y.requires_grad` 仍是 `True`。`eval()` 只修改模块的 `training` 标志并递归传给子模块，不改变 `requires_grad`，也不开启 `no_grad`。推理时通常同时使用 `with torch.no_grad()` 或 `torch.inference_mode()`，但那是另一层控制（见 Ch 17/28）。

## 底层机制：注册、遍历与 `_call_impl`

### `__setattr__` 的三路分流

当你写 `self.w = ...` 时，Python 调用 `Module.__setattr__`，它按值类型决定注册位置（Linux 源码对照 [`torch/nn/modules/module.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py)）：

```
value 是 Parameter? ──是──► _parameters[name] = value
        │否
        ▼
name 已在 _parameters? ──是──► 必须是 Parameter 或 None，否则 TypeError
        │否
        ▼
value 是 Module? ────────是──► _modules[name] = value
        │否
        ▼
name 已是已有 buffer / value 是 Buffer? ──是──► register_buffer
        │否
        ▼
普通属性：object.__setattr__（进入 __dict__）
```

这也解释了为什么 `self.lin = nn.Linear(...)` 不需要显式调用 `register_module`：`Module` 实例赋值时自动进入 `_modules`。`register_parameter` / `register_buffer` / `register_module` 适合需要在条件分支里显式注册、且可以接受校验错误的场景。

### 遍历命名路径

`named_parameters()`、`named_buffers()`、`named_modules()` 都在模块树上做深度优先遍历，并默认用 `memo` 去重（`remove_duplicate=True`）。路径前缀由父模块名加 `.` 拼接；根模块在 `named_modules()` 中显示为空字符串 `''`，在 `named_children()` 中不出现。共享参数或共享子模块时，去重后的 `named_parameters()` 只返回第一次遇到的名字，但 `state_dict()` 仍会为每个注册路径写出键——第 13 章会用 `Tied` 例子实测这一点。

`children()` 和 `modules()` 是同一组遍历的“只要对象”版本；`apply(fn)` 对每个子模块调用 `fn(module)`，常用于初始化、冻结或替换层。源码里的 `_apply(fn)` 则负责把 `to()`、`half()`、`to_empty()` 等操作递归施加到参数和 buffer 上；普通 Python 属性不在处理范围。

### `_call_impl` 与 hook 的类型

`_call_impl` 先检查当前模块和全局 hook 字典是否都为空；如果都为空，直接调用 `forward`，所以没有 hook 的普通调用几乎没有额外 Python 行走。只要存在任一 hook，它才会走完整的 `inner()` 路径：先执行 pre hooks（返回值可替换 args/kwargs），再执行 forward，再执行 post/forward hooks（返回值可替换输出）；若注册了 full backward hooks，则把输出包进 `BackwardHook` 节点，在反向阶段调用 `grad_input`/`grad_output` 回调。

源码还区分：

- `register_forward_pre_hook` / `register_forward_hook`：可带 `with_kwargs=True`，让 hook 看到 kwargs；默认只给位置参数元组。
- `register_full_backward_hook`：接收 `(grad_input, grad_output)`，两者是 tuple；当模块输出不是 Tensor/tuple 时会给出 warning，具体行为以实现为准。
- 全局版本 `torch.nn.modules.module.register_module_forward_pre_hook` 等：对进程内所有模块生效，适合调试/profile，不应在业务逻辑里滥用，因为它是全局状态。

### `train()` 与 `eval()` 的实现

`train(mode=True)` 做的事情很窄：设置 `self.training = mode`，然后对 `self.children()` 递归调用 `train(mode)`。`eval()` 只是 `train(False)` 的别名。因此：

- 它不会遍历非 Module 属性，也不会修改自定义属性的行为；
- 自定义层必须自己读取 `self.training` 来实现训练/推理差异；
- `Dropout`、`BatchNorm` 等标准层读取该标志；
- `eval()` 不会改变 `Parameter.requires_grad`，也不会自动关闭 autograd。

## 边界与错误：注册失败长什么样

`nn.Module` 对注册表的校验很具体。下面片段覆盖四个常见错误；完整脚本见 [`code/12_03_module_boundaries.py`](./code/12_03_module_boundaries.py)。

```python
import torch
from torch import nn


def run(label, fn):
    try:
        fn()
    except Exception as exc:
        print(f"{label}: {type(exc).__name__}: {exc}")


class MissingSuper(nn.Module):
    def __init__(self):
        self.w = nn.Parameter(torch.ones(1))


class HasParam(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.ones(2))


class BadBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("x", 3)


run("missing super", MissingSuper)
run("plain tensor", lambda: setattr(HasParam(), "w", torch.zeros(2)))
run("bad buffer", BadBuffer)
run("bad name", lambda: HasParam().register_parameter("a.b", nn.Parameter(torch.ones(1))))
```

本机实测输出：

```text
missing super: AttributeError: cannot assign parameters before Module.__init__() call
plain tensor: TypeError: cannot assign 'torch.FloatTensor' as parameter 'w' (torch.nn.Parameter or None expected)
bad buffer: TypeError: cannot assign 'int' object to buffer 'x' (torch Tensor or None required)
bad name: KeyError: 'parameter name can\'t contain "."'
```

这些错误都发生在构造阶段，定位比训练中途“某个参数没更新”容易得多：

- 漏掉 `super().__init__()` 时，`_parameters` 还没有建立，`self.w = Parameter(...)` 直接抛 `AttributeError`。修复方式是先调用 `super().__init__()`，再注册任何状态。
- 参数槽位已经是 `Parameter` 后，把普通 Tensor 赋给同名属性会抛 `TypeError`，因为 `Module.__setattr__` 不接受把参数替换成非 Parameter。要改值用 `with torch.no_grad(): self.w.copy_(...)`，要换参数对象用 `self.w = nn.Parameter(...)`。
- `register_buffer` 只接受 Tensor 或 None；整数、列表等应放在普通属性里，或先转换成 Tensor。
- 参数和 buffer 名不能包含 `.`，因为点号被保留为模块路径分隔符；名字也不能为空字符串。`register_module` 同样校验这些规则。

## 冻结、参数计数与 `apply`

冻结参数常用 `module.requires_grad_(False)`。它在原地把该模块所有参数的 `requires_grad` 设为 `False`，不会从 `parameters()` / `state_dict()` 中删除它们。参数计数的常见写法是：

```python
import torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
model[0].requires_grad_(False)
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("total", total, "trainable", trainable)
```

本机实测输出：

```text
total 58 trainable 18
```

这组计数是“元素数”，不是字节数；要得到字节量还要乘 `p.element_size()`。如果你要把冻结参数排除在优化器之外，需要显式过滤 `p.requires_grad`；如果直接把 `model.parameters()` 交给优化器，冻结参数仍会出现在 `param_groups` 中（通常梯度为 `None`，但不同优化器对 weight decay 等状态的处理要单独核对）。

`apply(fn)` 是递归初始化、替换层的入口；片段中的 `zero_bias` 在每个 `Linear` 上调用 `nn.init.zeros_`。注意 `apply` 的返回值被忽略，初始化函数应原地修改张量或通过 `setattr` 替换属性；不要把它当成 map 来收集新模块。

## 对比与取舍

| 方案 | 能自动进 `parameters()` | 进 `state_dict()` | 会被 `.to()` 递归移动 | 适合存什么 |
|---|---|---|---|---|
| `nn.Parameter` | 是 | 是 | 是 | 需要梯度、要交给优化器的权重 |
| 持久 buffer | 否 | 是 | 是 | running mean/var、注册表、需要随 checkpoint 保存的统计量 |
| 非持久 buffer | 否 | 否 | 是 | 可重算缓存、临时掩码、运行时状态 |
| 普通 Tensor 属性 | 否 | 否 | 否 | 真正不会随设备迁移的常量或临时数据 |

| 写法 | 优点 | 代价 / 边界 |
|---|---|---|
| Python list 存子模块 | 写法随意 | 不注册，参数不在 `state_dict`，`.to()` 不处理 |
| `nn.ModuleList` | 注册子模块、可索引迭代、键名稳定 | 不自动定义 `forward`，需要自己循环 |
| `nn.Sequential` | 自动注册、自动顺序前向 | 层只能是单输入链式组合，复杂分支不适合 |
| 重写 `forward` 加工输入输出 | 逻辑集中、便于阅读 | 直接调 `forward` 会绕过 hooks；需要模块级副作用时用 hook 更合适 |

## 踩雷集锦

1. **普通 Tensor 属性不会训练也会丢。** 错误直觉是“张量挂在 `self` 上就算模型的一部分”；正确做法：要梯度用 `nn.Parameter`，要随 checkpoint 保存但不训练用 `register_buffer`。
2. **Python list 里的模块不会注册。** 错误直觉是“里面都是 `nn.Module`，框架会自动发现”；正确做法：用 `nn.ModuleList` 或 `nn.ModuleDict`，否则 `named_parameters()`、`state_dict()`、`.to()` 都看不到它们。
3. **直接调用 `model.forward(x)` 会跳过 hooks。** 错误直觉是“forward 和 `__call__` 等价”；正确做法：始终用 `model(x)` 触发正常调用路径，只有明确要绕过 hooks 的诊断场景才直接调 `forward`。
4. **漏写 `super().__init__()`。** 错误直觉是“父类没有自己的状态，不写也行”；正确做法：先调用 `super().__init__()`，否则任何 Parameter/buffer/子模块注册都会抛 `AttributeError`。
5. **把 `eval()` 当成 `no_grad()`。** 错误直觉是“切到 eval 后就不会建反向图”；正确做法：`eval()` 只切换模块的 `training` 标志，关闭梯度要单独用 `no_grad()` 或 `inference_mode()`。
6. **非持久 buffer 以为会自动保存。** `register_buffer(..., persistent=False)` 仍会参与 `.to()`，但不会写入 `state_dict()`；如果它实际影响推理结果，模型加载后必须重新计算它。
7. **把 `parameters()` 数量当成“可训练参数量”。** `parameters()` 默认包含所有参数，不管 `requires_grad` 是 True 还是 False；统计可训练参数时要过滤 `p.requires_grad`，并注意共享参数只算一次。

## 进阶：再往深一层

### 全局 hook 与局部 hook 的优先级

模块局部的 `register_forward_pre_hook`/`register_forward_hook` 是最常用的；源码里还保留了进程级的 `register_module_forward_pre_hook`、`register_module_forward_hook`、`register_module_full_backward_hook` 等。全局 hook 的字典检查排在局部 hook 前面，因此同一个模块的全局 pre-hook 会先执行。它们适合调试器、profiler 或测试夹具，不适合作为模型行为的一部分：全局字典会影响同一进程内所有模块，注册后记得保存 `RemovableHandle` 并移除。

### 共享模块与重复遍历

同一个子模块对象如果挂到两个属性名上，`_modules` 会保留两个键；`named_modules(remove_duplicate=True)` 默认只 yield 一次，但 `state_dict()` 会按两个路径分别写出键。共享参数时同理：参数对象是同一个，`named_parameters()` 默认去重，`state_dict(keep_vars=True)` 可以看到两个键指向同一 Parameter。第 13 章会从权重共享的角度展开，第 14 章会说明它如何影响 `state_dict` 加载与 safetensors。

### 查看模块树和源码入口

调试时可以按顺序打印：

```python
import torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
for name, module in model.named_modules():
    print(name, type(module).__name__)
print("parameters:", [(n, tuple(p.shape), p.requires_grad) for n, p in model.named_parameters()])
print("buffers:", [(n, tuple(b.shape)) for n, b in model.named_buffers()])
```

本机实测输出：

```text
 Sequential
0 Linear
1 ReLU
2 Linear
parameters: [('0.weight', (8, 4), True), ('0.bias', (8,), True), ('2.weight', (2, 8), True), ('2.bias', (2,), True)]
buffers: []
```

本章对应的源码入口主要是 [`torch/nn/modules/module.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py)（`__setattr__`、`register_*`、`_call_impl`、`state_dict`、`train`）和 [`torch/nn/parameter.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/parameter.py)（`Parameter`）。`torch/nn/modules/module.py` 在 2.16.0 中仍包含历史遗留的 tracing 分支（`_slow_forward`），但本机 Python 3.14 不暴露 `torch.jit.trace/script`，本课不以 TorchScript 为教学路径；Ch 01 已说明该边界。

## 动手练习

1. 在 `TinyNet` 中把 `self.layers` 从 `nn.ModuleList` 改回 Python list，重新运行并记录 `named_parameters()`、`state_dict()` 的变化；再尝试把 `self.layers[0].requires_grad_(False)` 放进 list 版本，观察 trainable 计数为什么不变。
2. 给 `TinyNet` 注册一个持久 buffer 和一个非持久 buffer，分别保存 `.to(torch.float64)` 前后的 dtype 和 `state_dict()` 是否包含；解释 `_apply` 和 `state_dict` 的区别。
3. 写一个带 `forward_pre_hook`、`forward_hook`、`register_full_backward_hook` 的小模块，打印 hook 参数；故意改为直接调用 `.forward()`，确认 hooks 消失。
4. 写一个嵌套 `Sequential(Dropout, BatchNorm1d, Linear)`，先 `eval()` 再检查所有子模块的 `.training` 标志；只用 `no_grad()` 但不调用 `eval()` 跑一次，说明为什么 Dropout 仍然随机。
5. 故意构造一个缺 `super().__init__()` 的子类、一个给参数赋普通 Tensor 的操作、一个含点号的参数名，记录完整异常类型与首行消息；与本章的实测输出对照。

## 本章重点整理

- `nn.Module` 的核心是三张注册表：`_parameters`、`_buffers`、`_modules`，以及由模块树路径生成的命名空间。
- `nn.Parameter` 是带注册语义的 Tensor 子类；普通 Tensor 属性既不会进 `parameters()`，也不会进 `state_dict()`。
- buffer 分为持久与非持久：两者都参与递归设备/类型转换，但只有持久 buffer 会写入 `state_dict()`。
- `model(x)` 走 `__call__ → _call_impl → forward`，hooks 在这一层插入；直接 `model.forward(x)` 会绕过 hooks。
- `train()` / `eval()` 只设置 `self.training` 并递归传给子模块；它们不修改 `requires_grad`，也不关闭 autograd。
- `ModuleList` / `ModuleDict` / `Sequential` 会注册子模块；Python list 不会。
- `requires_grad_(False)` 冻结参数但不删除参数；参数计数要区分总数、可训练数和唯一参数对象数。
- `apply()` 是递归遍历模块树的工具；`state_dict()` 是按路径收集参数与持久 buffer 的浅引用字典。

## 自我检核

- [ ] 不看笔记，能画出 `Module.__setattr__` 对 Parameter、buffer、子模块、普通属性的分流，并说明每类是否进 `state_dict()`。
- [ ] 能解释为什么 `plain = torch.tensor(...)` 出现在对象里，却不出现在 `named_parameters()`；以及为什么 Python list 里的 `nn.Linear` 也不出现。
- [ ] 能预测调用 `model(x)` 时 `forward_pre_hook`、`forward`、`forward_hook`、`full_backward_hook` 的先后顺序，并说出直接调用 `forward()` 的区别。
- [ ] 能解释 `eval()` 为什么不关闭梯度，以及 Dropout 与 BatchNorm 在 train/eval 下分别依赖什么状态。
- [ ] 能说出至少三个注册阶段会真实抛出的异常类型与触发条件。
- [ ] 知道什么时候应使用 buffer、什么时候应使用 Parameter、什么时候普通属性反而更合适。

## 延伸阅读

- **[torch.nn.Module — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Module.html)**
  - **读哪里**：`register_buffer`、`register_parameter`、`register_forward_hook`、`register_full_backward_hook`、`state_dict` 和 `train` 的 API 说明。
  - **能学到什么 / 关联**：把本章的模块树、hook 签名和 `eval()` 语义对照到官方文档；具体到 `persistent=False` 与 `assign` 等参数时，文档的默认值说明最权威。

- **[PyTorch Notes — Modules](https://docs.pytorch.org/docs/2.16/notes/modules.html)**
  - **读哪里**：开头到“Module Initialization”和“Module Hooks”相关小节，重点看模块嵌套与 hook 的官方解释。
  - **能学到什么 / 关联**：本章的 `_parameters`/`_buffers`/`_modules` 是源码视角；这篇 note 从设计约定解释为什么模块状态要显式注册，有助于理解自定义层的写法。

- **[torch.nn — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/nn.html#torch.nn.Parameter)**
  - **读哪里**：`torch.nn.Parameter` 条目以及 `nn.Module` 的“Parameters and buffers”段落。
  - **能学到什么 / 关联**：确认 `Parameter` 的 `requires_grad` 默认行为，以及 `no_grad()` 不会阻止 `Parameter` 自身创建梯度的边界；和本章的 `plain registered: False` 对照阅读。

- **[PyTorch Notes — Autograd mechanics](https://docs.pytorch.org/docs/2.16/notes/autograd.html)**
  - **读哪里**：“Locally disabling gradient computation” 一节，区分 `requires_grad`、`no_grad`、`inference_mode` 与 `eval()` 的不同职责。
  - **能学到什么 / 关联**：本章只强调 `eval()` 不等于关梯度；读完这一节可以把 Ch 08–11 的 autograd 规则和本章的模式切换接起来，为 Ch 17 的训练循环做准备。

[下一章](./13-layers-and-functional-api.md) 会把本章的注册与调用机制落到具体层：`Linear`、`Conv2d`、归一化、Dropout、Embedding 和 Attention 如何把参数、buffer 与函数式 API 组织起来。

→ [Ch 13 — 核心层与 functional API](./13-layers-and-functional-api.md)
