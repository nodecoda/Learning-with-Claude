# Ch 14 — 序列化与 state_dict：save/load、weights_only 与 meta device

> **目标**：分清“模型结构”“state_dict 张量引用”“磁盘文件格式”三层；能用 `state_dict()` / `load_state_dict()`、`torch.save/load`、safetensors 和 meta device 完成权重保存、严格校验与低内存初始化，并知道 `weights_only` 与 pickle 的安全边界。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU；`safetensors 0.8.0` 已安装。`torch.save/load` 与 `state_dict` 源码按 GitHub `v2.16.0` tag 对照；CUDA checkpoint 的跨设备加载本机无 GPU，未实测，按官方 `map_location` 文档标 `guided`。

## 为什么需要这个？

训练跑完以后，权重必须离开进程：存成文件、跨机器复制、在不同进程中重建模型、加载到推理服务。这里最常见的误解是把“模型对象”当成唯一需要保存的东西：

- `model` 包含 Python 类定义、模块树、方法、可能还有闭包里的配置；直接 pickle 整个对象会把类路径写进文件。
- `state_dict()` 只包含有名字的 Tensor（参数与持久 buffer），不含模型结构代码；它更容易跨实现迁移，也更容易检查键名。
- 磁盘格式决定文件里到底存了什么：`torch.save` 默认使用 Python pickle 包装张量与对象；safetensors 只存张量字节和字符串元数据，不执行任意 pickle 反序列化。
- `torch.load` 的 `weights_only` 默认值会随 PyTorch 版本变化；在 2.16.0+cpu 上，默认解析为 `True`，整模型 pickle 会因此被拒绝。

所以这一章先把 `state_dict` 的引用语义讲清楚，再看 `torch.save/load` 的默认行为、safetensors 的限制，最后用 meta device 解释“先建结构、后填权重”的流程。完整的训练 checkpoint（optimizer、scheduler、epoch、RNG 状态）在 Ch 18 展开；本章聚焦模型与 `state_dict`。

## 先建立直觉

把模型到文件的过程想成三层：

```
Layer 1  Python 模型
  Net.forward / 子模块树 / 类定义
                │
                │  state_dict()
                ▼
Layer 2  命名字典（路径 -> Tensor 引用）
  {"lin.weight": Tensor, "lin.bias": Tensor, ...}
                │
     ┌──────────┴───────────┐
     ▼                      ▼
torch.save               safetensors
（pickle + tensor 包装）    （张量字节 + 字符串 metadata）
     │                      │
     ▼                      ▼
checkpoint.pt            model.safetensors
```

`state_dict()` 返回的不是一份与模型完全断开的深拷贝：默认返回的 Tensor 与模型共享 storage，只是被 `detach()` 掉；修改字典里的张量会改到模型本身。而 `load_state_dict()` 默认是把值 `copy_` 进现有参数（保留参数对象），`assign=True` 则是替换参数对象。两种加载行为在 meta device 和优化器绑定上差别很大。

另一个关键分野是 **可执行对象 vs 纯数据**：pickle 能保存任意 Python 对象，因此能保存整个 `nn.Module`，但反序列化时可以触发构造调用；`weights_only=True` 把可接受的对象限制在张量、基础容器和白名单类型，因此适合加载权重字典，却不适合直接加载自定义类实例。safetensors 更极端：它只接受张量字节和字符串 metadata。

## state_dict 是命名张量引用

先验证引用语义、`keep_vars`、默认 copy 加载与 `assign=True` 的差异。完整脚本：[`code/14_01_state_dict_semantics.py`](./code/14_01_state_dict_semantics.py)。

```python
import torch
from torch import nn

torch.manual_seed(0)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 2)
        self.register_buffer("scale", torch.tensor([1.0, 2.0]))


net = Net()
state = net.state_dict()
print("keys:", list(state), "types:", {k: type(v).__name__ for k, v in state.items()})
print("shares:", state["lin.weight"].data_ptr() == net.lin.weight.data_ptr())
print("keep_vars:", isinstance(net.state_dict(keep_vars=True)["lin.weight"], nn.Parameter))
before = net.lin.weight.detach().clone()
state["lin.weight"].add_(10.0)
print("mutated:", not torch.equal(net.lin.weight, before), round(before[0, 0].item(), 4), round(net.lin.weight[0, 0].item(), 4))
copy = Net()
old_copy = copy.lin.weight
copy.load_state_dict(state)
assign = Net()
old_assign = assign.lin.weight
assign.load_state_dict(state, assign=True)
print("copy keeps obj:", copy.lin.weight is old_copy, "assign replaces:", assign.lin.weight is not old_assign, "assign shares:", assign.lin.weight.data_ptr() == state["lin.weight"].data_ptr())
```

本机实测输出：

```text
keys: ['scale', 'lin.weight', 'lin.bias'] types: {'scale': 'Tensor', 'lin.weight': 'Tensor', 'lin.bias': 'Tensor'}
shares: True
keep_vars: True
mutated: True -0.0053 9.9947
copy keeps obj: True assign replaces: True assign shares: True
```

逐项读：

- `state_dict()` 的键就是模块树路径；根模块自己的 buffer `scale` 排在子模块 `lin` 的参数前面，这是本例的遍历结果。**不要把键顺序当作稳定协议**，按名字访问，不要按位置索引。
- 默认返回的 `lin.weight` 是 `Tensor`（不是 `Parameter`），`requires_grad=False`，`data_ptr()` 与模型参数相同。它是一份“脱离 autograd 的视图”，原地 `add_(10)` 会直接改到模型权重（输出中 `-0.0053 -> 9.9947` 是加了 10 的结果）。
- 要保留变量对象、用于分析或自定义 hook，可传 `keep_vars=True`；输出中 `keep_vars: True` 表示返回的是 `nn.Parameter`，需要小心原地修改它会影响 autograd。
- `load_state_dict(state)` 默认逐项拷贝：目标模块原来的 Parameter 对象保留（`copy keeps obj: True`），值被写进同一块参数存储。`assign=True` 则把目标模块的 `lin.weight` 换成字典里的张量对象（`assign replaces: True`），并且和 `state` 里的张量共享 storage（`assign shares: True`）。
- 完整脚本还验证了优化器的陷阱：先创建 `SGD(model.parameters())` 再 `load_state_dict(..., assign=True)`，输出的 `optimizer holds old param: True`、`model still holds old: False`。优化器保存的是旧 Parameter 引用，模型参数对象已被替换；因此源码文档建议在 `assign=True` 加载之后再创建优化器，或者避免在已有优化器时用 `assign=True`。

源码上，[`torch/nn/modules/module.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/module.py) 的 `state_dict` 会递归遍历 `_parameters` 与 `_buffers`，默认 `keep_vars=False` 时通过 `detach()` 包装；`_load_from_state_dict` 根据当前的 dtype/device 和 `assign` 标记决定 `copy_` 还是替换。

## 严格加载与键名前缀

`load_state_dict(strict=True)` 默认要求键集合完全一致；`strict=False` 会跳过 missing/unexpected 并返回 `_IncompatibleKeys`。但**形状不匹配不会因为 `strict=False` 而放过**。完整脚本：[`code/14_02_load_state_dict_errors.py`](./code/14_02_load_state_dict_errors.py)。

```python
import torch
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(2, 2)
        self.b = nn.Linear(2, 2)


class Wrapped(nn.Module):
    def __init__(self):
        super().__init__()
        self.module = nn.Linear(2, 1)


model = Net()
good = model.state_dict()
bad = dict(good)
del bad["b.bias"]
bad["extra.weight"] = torch.ones(1)
try:
    model.load_state_dict(bad)
except Exception as exc:
    print("strict:", type(exc).__name__, " ".join(str(exc).split()))
result = model.load_state_dict(bad, strict=False)
print("strict=False:", type(result).__name__, result.missing_keys, result.unexpected_keys)
wrong = dict(good)
wrong["a.weight"] = torch.ones(3, 3)
try:
    model.load_state_dict(wrong, strict=False)
except Exception as exc:
    print("shape:", type(exc).__name__, " ".join(str(exc).split()))
print("wrapped:", list(Wrapped().state_dict()))
```

本机实测输出：

```text
strict: RuntimeError Error(s) in loading state_dict for Net: Missing key(s) in state_dict: "b.bias". Unexpected key(s) in state_dict: "extra.weight".
strict=False: _IncompatibleKeys ['b.bias'] ['extra.weight']
shape: RuntimeError Error(s) in loading state_dict for Net: size mismatch for a.weight: copying a param with shape torch.Size([3, 3]) from checkpoint, the shape in current model is torch.Size([2, 2]).
wrapped: ['module.weight', 'module.bias']
```

要点：

- 这里把所有错误消息把换行压成空格便于展示；原始消息会带 `\n\t`。遇到报错先看 missing/unexpected 两类键，再区分形状 mismatch。
- `strict=False` 返回的 `_IncompatibleKeys` 有 `missing_keys`、`unexpected_keys` 两个字段，适合在迁移实验里记录“哪些层没加载到”，但加载后要确认缺失层是否保持预期初始化。
- `Wrapped` 把 `nn.Linear` 注册在属性 `module` 下，所以键名天然带 `module.` 前缀。PyTorch 的 `DataParallel`/`DistributedDataParallel` 也把被包装模型存为 `self.module`（源码 `torch/nn/parallel/distributed.py` 中可确认），因此“单卡训练的 `state_dict` 加载进 DDP 模型”时经常需要给键加或去 `module.`。加载前先对齐包装结构，比事后逐键改字典更安全。
- `load_state_dict` 还支持 `register_load_state_dict_pre_hook` 等钩子来适配历史键名；这类迁移逻辑放在模型/转换脚本里并写测试，不要在生产加载路径里静默丢弃未知键。

## torch.save / torch.load 与 weights_only

这一节直接看默认行为和报错。完整脚本：[`code/14_03_torch_save_load.py`](./code/14_03_torch_save_load.py)。

```python
import re
import tempfile
from pathlib import Path

import torch
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 1)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    full = root / "full.pt"
    torch.save(Net(), full)
    try:
        torch.load(full)
    except Exception as exc:
        lines = re.sub(r"\x1b\[[0-9;]*m", "", str(exc)).splitlines()
        reason = next(line.strip() for line in lines if "Unsupported global" in line)
        print("default:", type(exc).__name__, lines[0].strip())
        print("reason:", reason.split("Please use")[0].strip())
    loaded_model = torch.load(full, weights_only=False)
    print("weights_only=False:", type(loaded_model).__name__)
    checkpoint = root / "ckpt.pt"
    torch.save({"model": Net().state_dict(), "epoch": 3}, checkpoint)
    loaded = torch.load(checkpoint)
    print("state dict:", list(loaded), loaded["epoch"], loaded["model"]["lin.weight"].device.type)
    on_meta = torch.load(checkpoint, map_location="meta")
    on_cpu = torch.load(checkpoint, map_location="cpu")
    print("meta/cpu:", on_meta["model"]["lin.weight"].device.type, on_cpu["model"]["lin.weight"].device.type)
```

本机实测输出：

```text
default: UnpicklingError Weights only load failed. This file can still be loaded, to do so you have two options, do those steps only if you trust the source of the checkpoint.
reason: WeightsUnpickler error: Unsupported global: GLOBAL __main__.Net was not an allowed global by default.
weights_only=False: Net
state dict: ['model', 'epoch'] 3 cpu
meta/cpu: meta cpu
```

### `weights_only` 在 2.16.0 的真实默认

`torch.load` 的 Python 签名里 `weights_only=None`，表示“自动决定”；[`torch/serialization.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/serialization.py) 的 `_default_to_weights_only` 在标准 wheel 下解析为 `True`。这与旧教程里“默认 `False`”不同：错误消息明确写到 PyTorch 2.6 起把默认值从 `False` 改成 `True`。因此：

- `torch.load("full_model.pt")` 加载整个 `nn.Module` 会抛 `UnpicklingError`，原因是 `GLOBAL __main__.Net was not an allowed global by default`——`weights_only` 不允许反序列化自定义类。
- `torch.load("ckpt.pt")` 加载 `{"model": state_dict, "epoch": 3}` 成功，因为其中只有字典、字符串、整数和张量；这就是推荐保存的形态。
- `weights_only=False` 能恢复 `Net` 实例，但官方警告这等同于允许反序列化任意对象，**只对可信文件使用**。`torch.save(model)` 还依赖 pickle 的类路径：类名、模块路径或字段变化后，旧文件可能无法重建；迁移到新代码时应优先保存 `state_dict` 并重新构造模型结构。
- 如果确实要使用 `weights_only=True` 加载某些自定义类型，源码提供了 `torch.serialization.add_safe_globals` / `safe_globals` 白名单机制（错误消息也会提示），但放行前必须确认该类型的反序列化不会执行不想要的代码；生产推理更倾向纯 `state_dict` 或 safetensors。

### `map_location`

`torch.load` 会把存储按保存时的设备标签映射回设备；如果目标机器没有该设备，可能失败。`map_location` 可以指定统一目标或映射表：

- 本机 CPU-only，实测 `map_location="meta"` 让张量落在 `meta`，`map_location="cpu"` 落在 `cpu`；
- 真实场景中“GPU 上保存、CPU 上加载推理”应使用 `map_location="cpu"`，避免先尝试分配 CUDA 存储；
- 本机没有 GPU，CUDA 保存/加载和多设备映射未实测，属于 `guided`；使用方式以 `torch.load` 文档的 `map_location` 小节为准。

## safetensors：无 pickle 的张量容器

`safetensors 0.8.0` 的 `save_file/load_file` 只存张量字节和字符串 metadata，不保存 Python 对象。它比 pickle 更容易做跨语言读取，但格式也有硬约束：Tensor 必须连续、不能共享 storage、metadata 的 value 必须是字符串。完整脚本：[`code/14_04_safetensors.py`](./code/14_04_safetensors.py)。

```python
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, load_model, save_file, save_model
from torch import nn


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(2, 2, bias=False)
        self.b = nn.Linear(2, 2, bias=False)
        self.b.weight = self.a.weight


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    state = {"w": torch.arange(4.0).reshape(2, 2), "b": torch.ones(2)}
    path = root / "m.safetensors"
    save_file(state, path, metadata={"step": "3"})
    loaded = load_file(path)
    with safe_open(path, framework="pt", device="cpu") as handle:
        print("meta:", sorted(handle.metadata().items()))
    print("loaded:", sorted(loaded), loaded["w"].device.type)
    try:
        save_file({"w": torch.arange(6.0).reshape(2, 3).t()}, root / "bad.safetensors")
    except Exception as exc:
        print("noncontig:", type(exc).__name__, str(exc).split(". ")[0] + ".")
    shared = torch.ones(2, 2)
    try:
        save_file({"a": shared, "b": shared}, root / "shared.safetensors")
    except Exception as exc:
        message = next(line.strip() for line in str(exc).splitlines() if line.strip())
        print("shared:", type(exc).__name__, message.split(": [")[0] + ":")
    tied = Tied()
    tied_path = root / "tied.safetensors"
    save_model(tied, str(tied_path))
    restored = Tied()
    load_model(restored, str(tied_path))
    with safe_open(tied_path, framework="pt", device="cpu") as handle:
        print("save_model:", list(handle.keys()), handle.metadata())
    print("sharing restored:", restored.a.weight is restored.b.weight)
```

本机实测输出：

```text
meta: [('step', '3')]
loaded: ['b', 'w'] cpu
noncontig: ValueError You are trying to save a non contiguous tensor: `w` which is not allowed.
shared: RuntimeError Some tensors share memory, this will lead to duplicate memory on disk and potential differences when loading them again:
save_model: ['a.weight'] {'b.weight': 'a.weight'}
sharing restored: True
```

解释：

- `save_file` 接收字典（键为字符串，值为 Tensor），`load_file` 默认把所有张量读回 CPU；`metadata` 只支持 `str -> str`。完整脚本里传 `metadata={"step": 3}` 会得到 `TypeError: argument 'metadata': 'int' object is not an instance of 'str'`。
- 传入转置后的非连续张量会抛 `ValueError`，提示先 `contiguous()`。这不是性能偏好，而是格式要求：safetensors 按连续字节块写入，不塞入 stride 元数据。
- 两个键指向同一 storage 会抛 `RuntimeError`，因为文件里不能依赖内存地址关系；加载时如果分别存两份，会破坏共享关系并让文件变大。safetensors 提供 `save_model` / `load_model` 处理 `nn.Module`：例子中 `save_model` 只写了 `a.weight`，把 `b.weight` 的别名关系写进 metadata `{'b.weight': 'a.weight'}`；`load_model` 在目标模型的绑定结构上恢复成同一个 Parameter（`sharing restored: True`）。
- 注意 `save_file` 不会保存 epoch、optimizer 状态、scheduler 或 RNG；需要这些信息时要么单独存 metadata/额外文件，要么使用能保存完整 checkpoint 的方案（Ch 18）。safetensors 的 metadata 只是字符串字典，不是任意 Python 对象容器。

## meta device 与 extra state

`meta` 设备让你只创建形状/dtype/device 元数据而不分配数据；`get_extra_state`/`set_extra_state` 让模块把非 Tensor 的额外状态放进 `state_dict()`。完整脚本：[`code/14_05_meta_and_extra_state.py`](./code/14_05_meta_and_extra_state.py)。

```python
import warnings

import torch
from torch import nn

with torch.device("meta"):
    net = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
print("meta:", [(n, p.device.type) for n, p in net.named_parameters()][:2])
with torch.device("meta"):
    out = net(torch.empty(2, 3, device="meta"))
print("forward:", tuple(out.shape), out.device.type)
try:
    net[0].weight.detach().numpy()
except Exception as exc:
    print("numpy:", type(exc).__name__, str(exc).splitlines()[0])

source = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
state = source.state_dict()
net.to_empty(device="cpu")
net.load_state_dict(state)
print("to_empty+load:", net[0].weight.device.type, torch.equal(net[0].weight, source[0].weight))
with torch.device("meta"):
    target = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    target.load_state_dict(state)
print("default meta load:", len(caught), "warnings; device:", target[0].weight.device.type)
target.load_state_dict(state, assign=True)
print("assign:", target[0].weight.device.type, torch.equal(target[0].weight, source[0].weight))


class Extra(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 1)
        self.epoch = 0
    def get_extra_state(self):
        return {"epoch": self.epoch}
    def set_extra_state(self, state):
        self.epoch = int(state["epoch"])


extra = Extra()
extra.epoch = 7
sd = extra.state_dict()
restored = Extra()
restored.load_state_dict(sd)
print("extra:", list(sd), sd["_extra_state"], restored.epoch)
```

本机实测输出：

```text
meta: [('0.weight', 'meta'), ('0.bias', 'meta')]
forward: (2, 2) meta
numpy: TypeError can't convert meta device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.
to_empty+load: cpu True
default meta load: 4 warnings; device: meta
assign: cpu True
extra: ['_extra_state', 'lin.weight', 'lin.bias'] {'epoch': 7} 7
```

### meta device 的工作流

- `with torch.device("meta"):` 创建的参数/buffer 只有 `size`、`stride`、`dtype`、`device=meta` 等元数据，没有实际 storage；对 meta 输入做 forward 可以得到 `(2, 2)` 的 meta 输出，但不能转成 NumPy（`TypeError`），用 CPU 输入喂给 meta 模型也会报设备不匹配。
- 想把 meta 模型变成可计算模型，有两条常见路径：

```
A. meta 建结构
   └─ module.to_empty(device="cpu")     # 分配未初始化存储
      └─ load_state_dict(state)          # 把权重拷进去

B. meta 建结构
   └─ load_state_dict(state, assign=True)  # 直接把 checkpoint 张量挂到模块上
```

  第一条路径中 `to_empty` 后的内存未初始化，必须马上加载权重，不能直接前向。第二条路径省掉一次分配，但会替换 Parameter 对象；和前面一致，优化器要在 assign 之后创建。`to_empty` 的 `device` 是必填关键字参数，漏传会得到 `TypeError: Module.to_empty() missing 1 required keyword-only argument: 'device'`。
- **默认 `load_state_dict(state)` 加载到 meta 模型不会报错，但也不会写数据**：它发出 warning，提示“copying from a non-meta parameter in the checkpoint to a meta parameter ... is a no-op”，然后保持 meta。片段里是 4 个警告（两个 Linear 的 weight+bias），`device: meta` 说明没有落到 CPU。因此不要把“没有异常”当成“已经加载成功”；可以检查 `p.is_meta` 或参数 device。
- `assign=True` 后输出 `cpu True`，说明 Parameter 被替换为 checkpoint 的 CPU 张量，且值相等。

### `get_extra_state` / `set_extra_state`

`state_dict()` 会在每个模块的本地状态后加入 `_extra_state`（本例顺序是 `_extra_state`、`lin.weight`、`lin.bias`），值来自 `get_extra_state()`；`load_state_dict()` 看到这个键时会调用 `set_extra_state(state)`。例子中 epoch=7 被保存并恢复为 7。官方文档强调 extra state 应可 pickle；`weights_only` 模式下它还必须处于允许的类型集合，否则加载整份 state_dict 也需要白名单。生产模型优先把版本号、预处理参数等放进显式的基础类型字典，并为它写迁移逻辑。

## 底层机制：state_dict 递归与序列化边界

把三条路径放在一起：

```
model.state_dict()
  ├─ 当前模块的 _parameters（detach 后）
  ├─ 当前模块的 _buffers（persistent=True）
  ├─ get_extra_state() -> "_extra_state"
  └─ 对每个 child module 递归，prefix 追加 "child_name."

torch.save(obj, f)
  ├─ pickle 对象图（类、dict、tuple 等）
  └─ 对 Tensor storage 单独打包（默认 zip 格式）

safetensors.save_file(dict, f)
  ├─ 校验：字符串 key、Tensor、连续、无 shared storage
  ├─ 写入 header（shape/dtype/offset + metadata 字符串）
  └─ 顺序写原始字节

meta 模型
  └─ TensorImpl 保留 shape/stride/dtype，storage 为空；没有 data_ptr 指向的有效数据
```

meta 不是“空的 CPU Tensor”：它没有可读写的 storage，不能 `.numpy()`，不能做真实数值计算；它适用于在初始化前检查参数量、构建超大模型结构、按需分配。`to_empty` 接收一个设备参数，给 meta 参数分配未初始化存储；`to_empty` 和 `load_state_dict(assign=True)` 都可以把模型从 meta 变成真实设备，但前者需要你随后加载数据，后者直接替换参数。

## 对比与取舍

| 方案 | 保存内容 | 加载依赖 | 优点 | 主要边界 |
|---|---|---|---|---|
| `torch.save(model.state_dict())` + 重建模型 | 参数 + 持久 buffer（可选 extra state） | 需要同样的模型类/结构 | 可读键名、便于检查与迁移 | 不含 optimizer/scheduler/RNG，不是完整训练 checkpoint；键前缀和结构要对齐 |
| `torch.save(model)` | 整个 Python 模块对象 | 类定义、模块路径、pickle 环境 | 加载后直接有模型对象 | 依赖 pickle；`weights_only=True` 默认拒绝自定义类；重构后易坏 |
| `safetensors.save_file(state_dict)` | 仅张量字节 + 字符串 metadata | 自己记录模型结构/配置 | 无 pickle、跨语言、读取清晰 | 连续限制、共享存储限制、不能存任意对象；不自动保存 optimizer |
| `meta` + `to_empty` + `load_state_dict` | 先建形状，后填权重 | 分配设备与权重来源 | 避免大模型初始化时一次性分配全部内存 | `to_empty` 后未初始化；默认 load 到 meta 是 no-op，要用 assign/正确流程 |
| `load_state_dict(assign=True)` | 替换 Parameter/Buffer 对象 | 优化器需在之后创建 | 可直接承接 checkpoint 张量、省拷贝 | 已创建优化器会持有旧参数；默认加载与 assign 语义不同 |

## 踩雷集锦

1. **把 `torch.save(model)` 当成可长期迁移的格式。** 错误直觉是“文件里有模型，哪都能加载”；正确认识是 pickle 记录类路径，类名或模块布局改动后就可能加载失败，而且默认 `weights_only=True` 会直接拒绝这类文件。长期保存优先存 `state_dict` 与配置，重建结构后再加载权重。
2. **以为 `weights_only` 默认仍是 `False`。** 2.16.0 的签名是 `weights_only=None`，标准 wheel 自动解析为 `True`；整模型加载会报 `UnpicklingError`。不要为了省事随手传 `weights_only=False`，只对可信来源使用，并优先检查文件来源。
3. **把 `load_state_dict()` 没报错当成已加载。** 对 meta 模型默认加载会发出每个参数的“copying ... is a no-op”警告并保持 meta；`strict=False` 不会修复形状 mismatch，只放过 missing/unexpected。加载后检查 `device`、`is_meta`、关键权重是否变化，必要时使用 `assign=True`。
4. **只保存 `state_dict` 就以为完成了训练 checkpoint。** `state_dict` 只有模型参数与持久 buffer，缺少 optimizer state、scheduler、epoch、RNG 状态和训练配置；严格 resume 需要 Ch 18 的完整 checkpoint，而不是只 `torch.save(model.state_dict())`。
5. **键名前缀不一致。** 包装器（如 `self.module`、DDP）会给键加 `module.`；直接加载会得到 unexpected/missing 错误。先打印目标模型 `state_dict().keys()` 与 checkpoint keys，再用包装结构或显式 key 映射对齐。
6. **safetensors 直接存带共享权重或转置视图的 state_dict。** 它会分别报 “Some tensors share memory...” 或 “non contiguous tensor...”；共享权重用 `save_model/load_model` 或先拆分别名，非连续张量先 `contiguous()`，metadata 只放字符串。

## 进阶：再往深一层

### 为什么 `weights_only=True` 仍要小心

`weights_only` 限制反序列化可构造的对象集合，避免加载 checkpoint 时执行任意 Python 调用；它不是一个完整的沙箱，也不能代替对来源的信任。用 `add_safe_globals` 放行自定义类、或者退回 `weights_only=False`，都会扩大可执行代码面。推理部署最稳的输入是只含张量/基础容器的 state dict，或者 safetensors 文件；加载后再按代码中的模型类重建结构。

### 迁移与验证

结构变化时用 `load_state_dict(..., strict=True)`、键/形状断言与显式 `missing_keys`/`unexpected_keys` 记录差异，并对共享参数、meta/assign 与完整 checkpoint 字段（Ch 18）分别测试。

### 低内存初始化的完整顺序

对超大模型，常见顺序是：

```
with torch.device("meta"): model = build_model(config)  # 只建结构，不分配数据
model.to_empty(device="cpu")  # 或目标设备
state = torch.load(ckpt, map_location="cpu", weights_only=True)
model.load_state_dict(state, assign=False)  # 或 assign=True，随后再创建 optimizer
model.eval()
```

如果直接把 `load_state_dict(state)` 套在 meta 模型上，缺少 `to_empty`/`assign`，就会得到“看起来成功、实际仍是 meta”的静默 no-op 警告。写完初始化代码后，至少检查一次参数的 `device` 和 `is_meta`，再用一小批输入做 forward 冒烟测试。

## 动手练习

1. 定义一个含 `nn.Linear` 与 buffer 的小模块，打印 `state_dict()` 的键、值和 `data_ptr()`；原地修改其中一个张量，确认模型输出随之改变；再用 `keep_vars=True` 重复并比较类型。
2. 故意删除一个键、增加一个键、再改成错误形状，分别调用 `load_state_dict(strict=True)` 与 `strict=False`，记录异常类型、消息和返回的 `_IncompatibleKeys`。
3. 分别用 `torch.save(model)` 与 `torch.save({"model": model.state_dict()})` 保存到临时目录，用默认参数 `torch.load` 加载，记录哪一个成功、哪一个抛 `UnpicklingError`；再用 `weights_only=False` 加载整模型，说明为什么不应在不可信文件上这样用。
4. 创建一个转置参数和一组共享权重，分别调用 `safetensors.torch.save_file` 与 `save_model`，对照真实报错、保存键数与 metadata。
5. 在 `with torch.device("meta"):` 下构建两层 MLP，分别测试：直接 `load_state_dict(state)`、`to_empty(device="cpu")` 后加载、`load_state_dict(state, assign=True)`；检查每个路径后的 `device`、`is_meta` 和 `torch.equal`。

## 本章重点整理

- `state_dict()` 返回命名张量引用：默认 detach、共享 storage；修改字典里的值会改到模型；`keep_vars=True` 保留 Parameter。
- `load_state_dict` 默认 copy 保留目标 Parameter 对象；`assign=True` 替换对象并共享 checkpoint storage，且要留意已有优化器持有旧引用。
- `strict=True` 检查 missing/unexpected 键；`strict=False` 只放宽键集合，不放过形状 mismatch，返回 `_IncompatibleKeys`。
- 包装层（`module` 属性、DDP）会在键名前加 `module.`；加载前对齐包装结构或做显式映射。
- 2.16.0 中 `torch.load` 的 `weights_only=None` 在标准 wheel 解析为 `True`；加载整模型自定义类默认 `UnpicklingError`，`weights_only=False` 只用于可信文件。
- `map_location` 控制张量落点；本机实测 `meta`/`cpu`，GPU 跨设备迁移属于 `guided`。
- safetensors 只存连续、非共享张量字节与字符串 metadata；共享权重用 `save_model/load_model`，非连续先 `contiguous()`。
- meta device 保存形状但不分配 storage；`to_empty` 后需加载权重，默认 `load_state_dict` 到 meta 是带警告的 no-op，`assign=True` 才替换为真实张量。
- `get_extra_state`/`set_extra_state` 通过 `_extra_state` 键保存可序列化的模块附加状态；它不是完整训练 checkpoint。

## 自我检核

- [ ] 能不看笔记解释 `state_dict()` 为什么返回浅引用、修改它为何影响模型，以及 `load_state_dict` 默认与 `assign=True` 对 Parameter 身份、storage 和优化器的不同影响。
- [ ] 能预测 `strict=True`/`strict=False` 在 missing、unexpected、shape mismatch 三种情况下的行为。
- [ ] 能解释为什么 `torch.save(model)` 在 2.16.0 默认 `torch.load` 下失败，以及 `weights_only=False` 的风险。
- [ ] 能说出 safetensors 对连续性和共享存储的限制，并解释 `save_model` 如何处理共享权重。
- [ ] 能描述 meta 模型的三种路径及其风险，并说出 `_extra_state` 何时写入/恢复、为何不能当完整 checkpoint。

## 延伸阅读

- **[PyTorch Notes — Serialization](https://docs.pytorch.org/docs/2.16/notes/serialization.html)**
  - **读哪里**：`weights_only` 安全说明、推荐保存 `state_dict` 的模式、文件格式与迁移注意事项。
  - **能学到什么 / 关联**：本章的 `weights_only` 与整模型 pickle 讨论直接对应这篇 note；它解释为什么官方建议优先保存张量状态，以及 `weights_only=True` 的边界。

- **[torch.save — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/generated/torch.save.html)**
  - **读哪里**：参数表（`pickle_module`、`pickle_protocol`、`_use_new_zipfile_serialization`）与保存/加载兼容性说明。
  - **能学到什么 / 关联**：理解 `torch.save` 是 pickle 对象图 + storage 打包，而不是 safetensors 那样的纯张量格式；对比本章的整模型与 state_dict 取舍。

- **[torch.load — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/generated/torch.load.html)**
  - **读哪里**：`weights_only`、`map_location`、`mmap` 参数说明与安全警告。
  - **能学到什么 / 关联**：核对 2.16 的默认参数解析、`map_location` 的设备映射语义；本机 GPU 部分未测，可把文档里的 CUDA 示例当作上机时的 guided 参考。

- **[Safetensors — Hugging Face documentation](https://huggingface.co/docs/safetensors/index)**
  - **读哪里**：格式概览与 PyTorch 保存/加载示例；再看 [Safetensors Torch API](https://huggingface.co/docs/safetensors/api/torch) 的 `save_file`、`load_file`、`save_model`、`load_model` 说明。
  - **能学到什么 / 关联**：本章实测的连续性、共享存储与 metadata 约束都来自这一格式；API 文档能帮你把 `state_dict` 迁移到更安全的部署格式。

下一章会把 `state_dict` 之外的训练数据流补上：Dataset、Sampler 与 DataLoader 如何按 batch 产出张量，以及 worker、collate 和随机顺序如何影响训练。

→ [Ch 15 — Dataset、Sampler 与 DataLoader](./15-dataset-dataloader-and-pipeline.md)
