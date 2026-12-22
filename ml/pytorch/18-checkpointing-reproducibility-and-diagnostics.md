# Ch 18 — Checkpoint、可复现性与训练诊断

> **目标**：把「保存模型权重」升级为「保存训练过程的可恢复状态」：完整 checkpoint 包含 model、optimizer、scheduler、epoch/step、RNG 状态和配置；用固定 seed、单线程与确定性算法做精确续跑对照；理解只恢复模型权重为何会偏离；用梯度范数、非有限值检测、anomaly detection 和激活/权重统计定位训练故障。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。本章实验固定 `torch.set_num_threads(1)` 并开启 `torch.use_deterministic_algorithms(True)`；CUDA RNG、CUDA 确定性实现和多卡训练为 `guided`，不在本机伪造输出。

## 为什么需要这个？

训练跑了几小时或几天，进程在 epoch 8 被抢占、OOM 或机器重启。假如只保存了 `model.state_dict()`，恢复后你会得到一个「参数对了、时钟和随机性没对」的训练器：

- SGD 的 momentum buffer、Adam 的一阶/二阶矩没了，下一步更新方向立刻不同；
- scheduler 的 `last_epoch` 和当前 lr 丢了，学习率从头开始衰减；
- epoch/step 和数据集进度丢了，样本可能重复或跳过；
- 全局 RNG 丢了，Dropout、数据增强和随机采样结果变了；
- 配置和数据版本没保存，明天加载时甚至不知道用的是哪组超参。

PyTorch 的 `state_dict()` 是各组件导出状态的入口，但不存在一个自动替你组合所有训练状态的总开关。**checkpoint 是你为训练进程设计的一份持久化协议**：哪些状态必须一起提交、写入时如何避免半截文件、加载时如何校验版本与配置、哪些随机源需要恢复。只有把这些当成协议，恢复训练才是同一条轨迹的延续，而不是碰巧从相近的参数重新开始。

> 术语提醒：Ch 11 的 `torch.utils.checkpoint` 是**激活重算**（activation checkpointing），用计算换显存；本章的 checkpoint 是**训练检查点**（training checkpoint），用于中断恢复、回滚和诊断。两者名字相近，解决的问题不同。

## 先建立直觉

把训练进程想成一台正在跑长实验的仪器。checkpoint 不是只拍下「样本重量」，而是把仪器的整套状态封存：

```
训练进程状态
├─ model.state_dict()        参数 + buffer
├─ optimizer.state_dict()    momentum / Adam moments / param_groups
├─ scheduler.state_dict()    last_epoch / base_lrs
├─ progress                  epoch / global_step / 已消费样本
├─ RNG                       torch.get_rng_state()（CPU 默认 generator）
└─ config + version          超参、数据/模型标识、格式版本
        │
        │ torch.save(tmp) + flush + fsync + os.replace
        ▼
   checkpoint.pt ──load──► 新进程恢复各组件 → 从 next_epoch / next_step 继续
```

可复现性也有层次，混在一起会让验收标准含糊：

- **实验可复现**：换一台同规格机器，用同 seed、同配置跑，指标落在统计误差内；
- **恢复等价**：中断后从 checkpoint 继续，之后每一步的参数、loss、指标与不中断运行一致；
- **bitwise 等价**：上述状态逐位相等，需要固定线程、确定性算法、相同版本和完整 RNG 状态。

本章主要证明第二层，并用单线程 + 固定 seed 展示第三层；真实项目通常接受第二层的数值等价，第三层用于定位 bug 和带确定性的回归测试。

为什么不能只存模型权重？因为训练是「参数 × 优化器状态 × 调度器 × 数据顺序 × 随机性」的联合状态。恢复点只有其中一维，后续轨迹会迅速分叉。可以类比编译器的增量构建缓存：只恢复输出产物、不恢复依赖图和增量状态，下一次构建就不会得到同样的结果。

## 完整 checkpoint：字段、版本与原子写

一个可以精确续跑的 checkpoint 至少包含下表这些内容。字段名可以按项目改，但语义不能少：

| 字段 | 保存内容 | 缺失时的表现 |
|---|---|---|
| `model` | `model.state_dict()`：参数与 buffer | 权重丢失；buffer 或架构不匹配时加载报错 |
| `optimizer` | `optimizer.state_dict()`：momentum、Adam moments、param groups | 优化器冷启动；即使模型权重相同，更新方向也变 |
| `scheduler` | `scheduler.state_dict()`：`last_epoch`、`base_lrs` 等 | 学习率从头调度 |
| `epoch` / `global_step` | 已完成 epoch、优化器 step、消费样本数 | 数据重复/跳过，日志和恢复点错位 |
| `rng_state` | `torch.get_rng_state()`（CPU 默认 generator） | Dropout、增强、随机采样结果不同 |
| `config`、`format_version` | 超参、模型/数据标识、格式版本 | 加载到不一致的配置而无从察觉 |

下面是一个最小可运行例子，展示一份完整 payload 的字段。省略训练逻辑，观察每类状态都来自哪个组件：

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
model = torch.nn.Linear(3, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
x, y = torch.randn(4, 3), torch.tensor([0, 1, 0, 1])
optimizer.zero_grad(set_to_none=True)
F.cross_entropy(model(x), y).backward()
optimizer.step()
scheduler.step()

checkpoint = {
    "format_version": 1,
    "config": {"lr": 0.1, "momentum": 0.9, "gamma": 0.5},
    "epoch": 1,
    "global_step": 1,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "scheduler": scheduler.state_dict(),
    "rng_state": torch.get_rng_state(),
}
print("keys:", sorted(checkpoint))
print("rng:", checkpoint["rng_state"].dtype, tuple(checkpoint["rng_state"].shape))
print("next_lr:", optimizer.param_groups[0]["lr"])
```

本机实测（`torch 2.16.0+cpu`）：

```text
keys: ['config', 'epoch', 'format_version', 'global_step', 'model', 'optimizer', 'rng_state', 'scheduler']
rng: torch.uint8 (5056,)
next_lr: 0.05
```

`rng_state` 是 CPU 默认 generator 的 `uint8` 字节张量（本机长度 5056，不同版本/构建可能有差异，不要把它当固定 shape 的契约），随 checkpoint 一起序列化。`next_lr` 是 scheduler 在 `step()` 之后算出的下一次 lr；恢复时 scheduler 的 `last_epoch` 也必须一起恢复，否则下一个 epoch 会用错 lr。

版本字段不是形式主义：以后模型结构或配置变了，可以拒绝加载或迁移，而不是默默把不兼容的 dict 塞进模型。配置里建议记录能解释训练结果的字段：seed、batch size、梯度累积步数、最大范数、学习率与 scheduler 参数，以及数据生成/切分版本。

### 环境元数据也要写进 checkpoint

模型、优化器、scheduler 和 RNG 都在 checkpoint 里，仍有两个环境因素会让「同一份文件」在另一台机器上出现末位差异：**PyTorch 构建/版本**和**线程/后端配置**。建议在 payload 的 `metadata` 下额外记录：

- `torch.__version__`、是否有 CUDA（本机 `torch.version.cuda is None`）以及平台/架构；
- 调用方固定下来的 `torch.get_num_threads()`、`torch.backends.mkldnn.deterministic`、`torch.are_deterministic_algorithms_enabled()`；
- 数据生成器/切分脚本的版本或 hash、代码 commit、scheduler 的配置副本。

这些元数据不是加载张量所必需，但能把「为什么恢复后最后几位不同」从猜测变成可复现的对照：先对齐环境，再判断 checkpoint 逻辑有没有问题。

### 原子写：先写临时文件，再替换

如果进程在 `torch.save()` 写文件途中被杀掉，直接覆盖原文件会同时失去旧 checkpoint 和新 checkpoint。可靠做法是在目标文件同一目录写临时文件，刷新并 `fsync`，然后用 `os.replace()` 原子替换：

```python
import os
import tempfile
from pathlib import Path

import torch

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "ckpt.pt"
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        torch.save({"step": 7}, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    print("exists_after_replace:", path.exists(), temporary.exists())
    print("loaded_step:", torch.load(path, weights_only=True)["step"])
```

本机实测：

```text
exists_after_replace: True False
loaded_step: 7
```

`os.replace` 在 POSIX 同文件系统内是原子重命名：要么看到旧的完整文件，要么看到新的完整文件。`fsync` 把写入刷到文件系统；若需要抵抗整机断电，还要对父目录 `fsync` 并保证存储设备按约定落盘。若把临时文件放到 `/tmp`、目标放到另一个挂载点，`os.replace` 可能抛 `OSError`（跨文件系统），所以临时文件必须和目标是同一目录。`torch.save` 到同一文件句柄也可以避免先写内存再写盘。

## 恢复流程：先校验，再按组件加载

加载 checkpoint 不是把 dict 一次性塞进模型，而是一个有顺序的恢复协议：

1. **先读元数据**：`torch.load(path, map_location="cpu", weights_only=True)`，检查顶层类型、`format_version` 和 `config`。先放到 CPU 上可避免源模型在 CUDA、当前机器无 GPU 时直接反序列化失败；真正恢复设备时再按需搬运（CUDA 部分为 `guided`）。
2. **先构造组件，再加载状态**：根据当前配置创建模型、optimizer 和 scheduler。optimizer 的 `state_dict` 按 param group 与参数顺序绑定，不能让加载结果去猜一个不存在的参数表；scheduler 也必须持有已经构造好的 optimizer。
3. **按依赖加载**：依次 `model.load_state_dict(..., strict=True)`、`optimizer.load_state_dict(...)`、`scheduler.load_state_dict(...)`，最后 `torch.set_rng_state(ckpt["rng_state"])`。顺序错误或漏掉后一项，都会在下一 step 才暴露为数值差异。
4. **从下一进度继续**：把 `epoch` / `global_step` 恢复到训练器，然后从 `range(ckpt["epoch"], total_epochs)` 继续。已经完成的 epoch 不要再调用一次 `scheduler.step()`，也不要把恢复的 step 重复计入日志。
5. **先跑一个验证 batch**：恢复后先算一次不更新的 loss，和第 1 步记录下来的 baseline 对比；确认 loss、dtype、设备、参数数量都符合预期，再投入长跑。

如果校验失败，应该尽快失败：`state_dict` 的 missing/unexpected keys、optimizer 的 param group 数量、scheduler 的 `last_epoch`、RNG 张量的 dtype/shape、`config` 的字段差异，都是比「训练一会儿再发现不对」便宜得多的检查。推理场景只加载权重时可以用 `strict=False` 查看缺了哪些键，但训练续跑不应默默忽略 missing keys。

## 恢复对照：完整状态与只恢复 model

完整脚本在 `ml/pytorch/code/18_01_checkpoint_resume.py`。它构造一个带 Dropout 的小 MLP，使用 `SGD(momentum=0.9)` 和 `StepLR`，每 epoch 用全局 RNG 生成 shuffle 顺序并训练 4 个 mini-batch。固定 `seed=20261222`、`set_num_threads(1)`、`use_deterministic_algorithms(True)` 后，分别跑：

1. **不中断**：连续训练 2 个 epoch；
2. **完整恢复**：训练 1 个 epoch，保存 model/optimizer/scheduler/epoch/step/RNG/config，换一个新模型与优化器，加载后训练第 2 个 epoch；
3. **只恢复模型**：只加载 `model.state_dict()`，优化器、scheduler、RNG 重新初始化，再训练第 2 个 epoch。

运行：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/18_01_checkpoint_resume.py
```

本机实测（输出节选）：

```text
checkpoint_keys: ['config', 'epoch', 'format_version', 'global_step', 'model', 'optimizer', 'rng_state', 'scheduler']
uninterrupted_losses: [1.304195, 1.17049, 1.041017, 1.053159, 1.115074, 1.002987, 0.913549, 0.764231]
resumed_losses:       [1.115074, 1.002987, 0.913549, 0.764231]
bitwise_param_equal: True
max_param_diff: 0.0
max_loss_diff: 0.0
model_only_epoch1_losses: [0.960545, 1.000661, 0.92238, 0.8764]
model_only_max_param_diff: 0.04605572298169136
final_lr_full_run: 0.02
final_lr_model_only_resume: 0.04
default_load_error: UnpicklingError
explicit_weights_only_false_ok: True
```

读法：

- **完整恢复的最终参数逐位相等**（`bitwise_param_equal: True`，最大参数差 0.0）；恢复后的第 2 个 epoch 损失序列也与不中断运行的后 4 个 batch 完全一致。这里的「逐位」只针对这台机器、这套 PyTorch 构建、固定单线程和固定种子；换线程数或后端不能直接外推。
- **只恢复 model 的参数偏差达到 `0.046`**，而且恢复后的 lr 是 `0.04` 而不是 `0.02`。原因有三层：optimizer 的 momentum 没了、scheduler 的 `last_epoch` 从 0 开始、没有恢复 `rng_state`（脚本在只恢复 model 的分支里重新设了初始 seed）。这说明「权重能加载」和「训练能续跑」是两回事。
- 最后两行来自 `weights_only` 小实验：`torch.load` 在 2.16 中默认使用 `weights_only=True`，遇到自定义类会抛 `UnpicklingError`；显式 `weights_only=False` 才能反序列化（仅对可信文件）。不要通过全局关闭 `weights_only` 来「修好」一个本来就不该装自定义对象的 checkpoint。

`torch.save` 内部使用 pickle 与 zip 序列化；加载不可信文件可能执行任意代码。生产 checkpoint 的加载路径应固定 `map_location`、显式使用 `weights_only=True`，并只接受受信任目录中的文件。Ch 14 已经讲过 `state_dict` 的引用语义与 `load_state_dict(strict=...)`，这里把它当作 checkpoint 的一个字段使用。

## RNG 状态、DataLoader worker 与随机性边界

`torch.get_rng_state()` / `torch.set_rng_state()` 操作的是 CPU 默认 generator。下面这段独立例子展示了「消耗随机数 → 恢复状态 → 消耗随机数」得到的序列完全相同：

```python
import torch

torch.manual_seed(1234)
state = torch.get_rng_state()
first = torch.rand(3)
torch.set_rng_state(state)
second = torch.rand(3)

print("state:", state.dtype, tuple(state.shape))
print("first: ", [round(v, 6) for v in first.tolist()])
print("second:", [round(v, 6) for v in second.tolist()])
print("equal:", torch.equal(first, second))
```

本机实测：

```text
state: torch.uint8 (5056,)
first:  [0.028979, 0.401899, 0.259844]
second: [0.028979, 0.401899, 0.259844]
equal: True
```

`torch.get_rng_state()` 的文档和源码（`torch/random.py`）都说明它只返回 CPU 默认 generator 的状态。CUDA 的随机状态由 `torch.cuda.get_rng_state()` / `torch.cuda.set_rng_state()` 管理，属于 `guided` 范围；多卡时每个 rank 的 seed 和随机状态都要分别处理。DataLoader worker 的随机数又是另一维：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/18_02_determinism_and_rng.py
```

本机实测（输出节选，完整脚本还测了确定性与线程差异）：

```text
workers=0_first_row: [0, -1, -1, -1]
workers=2_run1_worker_ids: [[0, 0, 0], [1, 1, 1], [0, 0]]
workers=2_run1_first_batch_rows: [[0, 0, 203053, 203053], [1, 0, 203053, 203053], [2, 0, 203053, 203053]]
workers=2_run2_equal: True
mkldnn.deterministic=False: repeat_equal=True
mkldnn.deterministic=True: repeat_equal=True
mkldnn_default: False flag_false_vs_true_equal: True
```

`get_worker_info()` 在主进程中返回 `None`，所以 `workers=0` 时 worker id 和 worker seed 都是 `-1`；开启 2 个 worker 后，每个 worker 看到自己的 id 与 seed。这里的 `203053` 是脚本对 seed 取模 `1_000_000` 后的值，两个 203053 分别来自 `info.seed` 和 `torch.initial_seed()`，说明 worker 内的 PyTorch RNG 已经被设成同一 seed。源码 `torch/utils/data/_utils/worker.py` 的 `_worker_loop` 用 `seed = base_seed + worker_id`，然后调用 `random.seed(seed)`、`torch.manual_seed(seed)`（本机源码位置，版本不同可能略有移动）；所以主进程 RNG 与 worker RNG 是**两个不同的状态空间**。

这对恢复的含义：

- `num_workers=0` 时，训练主进程的 RNG 决定 shuffle、Dropout 等；保存并恢复 `torch.get_rng_state()` 覆盖了它。
- `num_workers>0` 时，DataLoader 每次创建 iterator 会从主进程取 `base_seed`，再派生 worker 的 seed；worker 内部的随机 state 不会被 `torch.get_rng_state()` 自动包含。若要精确续跑，通常让每个 epoch 的数据顺序由一个显式 `torch.Generator` 按 `seed + epoch` 生成，并让 transform 的随机性也按样本索引可复现；这样恢复 epoch 编号就能重建数据顺序。练习 C 采用 `num_workers=0` + epoch 派生 generator，先把状态机讲清楚。

## 确定性不是单一开关

`torch.use_deterministic_algorithms(True)` 的契约是：如果某个操作有确定性实现，就用确定性实现；如果没有，就抛 `RuntimeError`。`warn_only=True` 则改为警告并继续。它不会自动解决线程数、DataLoader worker、输入顺序和模型初始化，也不保证跨设备或跨版本一致。

```python
import warnings

import torch

torch.use_deterministic_algorithms(True)
try:
    torch.zeros(4).put_(torch.tensor([0, 1]), torch.tensor([1.0, 2.0]))
except RuntimeError as exc:
    print(type(exc).__name__ + ":", str(exc).split(" You can")[0])

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    torch.use_deterministic_algorithms(True, warn_only=True)
    out = torch.zeros(4).put_(torch.tensor([0, 1]), torch.tensor([1.0, 2.0]))
print("warn_only:", out.tolist(), "warnings:", len(caught))
torch.use_deterministic_algorithms(False)

torch.manual_seed(0)
x = torch.randn(200_000)
for threads in (1, 2, 4):
    torch.set_num_threads(threads)
    value = (x.sin() * x.cos()).sum()
    print(f"threads={threads}: {value.item():.12f} {value.item().hex()}")
```

本机实测：

```text
RuntimeError: put_ does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True)'.
warn_only: [1.0, 2.0, 0.0, 0.0] warnings: 1
threads=1: -50.664894104004 -0x1.9551b40000000p+5
threads=2: -50.664924621582 -0x1.9551c40000000p+5
threads=4: -50.664894104004 -0x1.9551b40000000p+5
```

三个观察：

1. **`put_` 在本机 CPU 上没有确定性实现**，严格模式抛 `RuntimeError`；`warn_only=True` 只产生一条 warning 并给出结果。我们另外探测了 `index_add_`、`bincount`、`scatter_add_`、`cumsum`、`Embedding` 反向和 `max_pool2d` 反向，在本机 CPU 上均未触发异常；但这只说明这些调用/形状被当前实现接受，不代表其他后端或版本都无差异。官方文档列出的「会报错/会改用确定性实现」清单是核对依据。
2. **线程数改变浮点归约顺序**：`200_000` 个元素（取这么大是为了让多线程分段求和的舍入差异稳定显现，不是某个模型层的大小）的 `sum()` 在 1 线程和 2 线程下相差约 `3.05e-5`，4 线程又回到 1 线程的值。不是 bug，而是并行分段求和的结合顺序变了。需要 bitwise 对照时，把 `torch.set_num_threads(1)` 固定下来，并记录线程数；需要性能时要接受非 bitwise 的可接受误差（Ch 19）。
3. **`torch.backends.mkldnn.deterministic` 是一个额外的 DNNL 算法约束**。本机实测默认 `False`；`18_02` 里对 `64×128` matmul 开关该标志，重复计算都相等，`False` 与 `True` 的结果也相等（小算例没有体现算法差异）。它不能替代单线程、固定 seed 和 RNG 恢复；把它作为确定性配置的一部分，而不是唯一开关。

## 训练诊断：先让故障可见

训练不收敛时，先问「模型连一个小 batch 都过拟合不了吗」「梯度范数突然爆了吗」「loss 里什么时候出现 NaN」。`ml/pytorch/code/18_03_diagnostics.py` 做了一个最小诊断面板：

1. 取 8 个样本的固定 batch，用 Adam 训练 80 步（足够让这个 8 样本小 batch 收敛），观察 loss 能否接近 0；
2. 记录最后一步每个参数的梯度范数与总范数；
3. 用 `torch.isfinite` 找出 NaN/Inf；
4. 用 `torch.autograd.set_detect_anomaly(True)` 捕获反向中的非有限值；
5. 通过 forward hook 抓取 ReLU 激活，统计 min/max/mean/std；对第一层权重做同样的统计。

运行：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/18_03_diagnostics.py
```

本机实测：

```text
one_batch_loss: 0.788393 -> 0.000105, acc=1.00
last_step_grad_norms: {'0.weight': 0.000224, '0.bias': 6.8e-05, '2.weight': 0.000203, '2.bias': 1.6e-05}
last_step_total_grad_norm: 0.000310
isfinite_mask: [True, True, False, False, False]
nonfinite_count: 3
detect_anomaly_type: RuntimeError
detect_anomaly_message: Function 'SqrtBackward0' returned nan values in its 0th output.
activation_shape: (8, 16)
activation_stats: {'min': 0.0, 'max': 4.93114, 'mean': 0.807781, 'std': 1.157088}
fc1_weight_stats: {'min': -1.571204, 'max': 1.392912, 'mean': -0.030328, 'std': 0.648944}
```

怎么读这些数字：

- **单 batch 过拟合**：loss 从 `0.788393` 降到 `0.000105`，准确率 1.00。若一个 8 样本 batch 都过拟合不了，优先检查标签对齐、输入归一化、loss 公式、学习率和梯度是否真的更新；不要先去调大模型。
- **梯度范数**：`clip_grad_norm_` 返回的是裁剪前的总范数，并会原地修改梯度。记录它时要在调用之后立刻保存返回值，且同时观察总范数和每层范数；只看总范数会被某一层的大梯度掩盖。最后一步范数很小（`0.000310`），符合已经收敛到近乎零 loss 的 batch。
- **NaN/Inf 检测**：`torch.isfinite(x)` 对每个元素返回 bool；对 loss 或梯度用 `.all()` / `(~mask).sum()`。在 `backward()` 和 `optimizer.step()` 前设 guard，比让 NaN 传播到整个参数表更容易定位。
- **`set_detect_anomaly`**：开启后会记录 forward trace 并在反向遇到 NaN 时抛出带函数名的 `RuntimeError`（这里是 `SqrtBackward0`，因为对负数开方）。它适合小规模复现，开销明显，不要长期留在每个训练 step 上。
- **激活与权重统计**：`min=0` 与 `mean=0.807781` 说明 ReLU 有部分单元输出 0；若 `std` 长期为 0，可能是 dead ReLU 或输入全为常数。权重 min/max 突然膨胀，或某层梯度范数持续高出其他层一个量级，都是检查初始化、lr 和 clip 的信号。这些统计不证明模型「健康」，只是把看不见的数值状态变成可比较的曲线。

想看每个算子的 CPU/GPU 耗时、调用次数和显存峰值，转到 Ch 29 的 `torch.profiler`；本章处理的是**训练状态和数值异常**，不是性能剖析。

## 对比与取舍

| 方案 | 保留了什么 | 能精确续跑吗 | 适用场景与代价 |
|---|---|---|---|
| 只存 `model.state_dict()` | 参数与 buffer | 不能 | 推理部署、迁移学习；文件小，缺少优化器/调度器/RNG |
| 完整训练 checkpoint | model + optimizer + scheduler + progress + RNG + config | 能（在相同环境/线程/种子下） | 断点续训、故障复现；文件更大，需要自己维护 schema 和版本 |
| `torch.save(model)` 整个对象 | Python 对象、类名、结构引用 | 通常不能更可靠 | 快速 demo；类重命名/移动就破坏，反序列化有代码执行风险 |
| best checkpoint 与 last checkpoint 分开 | `best.pt` 指标最优、`last.pt` 最新进度 | last 可续跑，best 供评估 | 只看 best 会丢进度；覆盖 best 前必须比较指标 |

## 踩雷集锦

1. **「把 model.state_dict 存下来就能 resume」**：错误直觉是参数决定一切。实际上 optimizer 的 momentum/Adam moments、scheduler 的 lr 进度、epoch/step 和 RNG 都会改变下一步；`18_01` 里只恢复 model 导致最大参数差 `0.046`。正确认识是：推理加载权重、训练恢复状态，是两套不同的契约。
2. **「恢复了 RNG 就够了」**：错误直觉是 `torch.manual_seed` 或 `set_rng_state` 覆盖所有随机性。DataLoader worker 有自己的 seed 和 RNG；恢复时应同时固定 epoch 派生的数据顺序/generator，并清楚 `num_workers` 的生命周期。练习 C 用单进程加显式 epoch generator 保证可验证的精确续跑。
3. **「开了 deterministic 就一定 bitwise 一模一样」**：错误直觉是 `use_deterministic_algorithms(True)` 是万能开关。它可能直接抛错（本机 `put_`），也需要固定线程数（`sum` 在 1/2 线程不同）、固定输入和完整 RNG 状态；且文档明确不覆盖有内部内存重叠的 in-place 操作。
4. **「多线程更快，所以对照实验都用默认线程」**：错误直觉是线程数只影响速度。本机 `sum` 的 1 线程和 2 线程结果相差 `3.05e-5`；做精确恢复对照时固定 `torch.set_num_threads(1)`，性能测试时再单独记录线程条件（Ch 19）。
5. **「`torch.load` 能加载所有 checkpoint」**：2.16 默认 `weights_only=True`，checkpoint 里塞自定义类会得到 `UnpicklingError`；用 `weights_only=False` 前必须确认来源可信。正确做法是 checkpoint 只放张量、基础类型和字典/列表，并且显式加载。
6. **「每个 epoch 都覆盖 best」**：错误直觉是训练越久越好。后期验证指标可能变差，无条件写 `best.pt` 会把最好模型覆盖掉；应比较当前验证指标与 `best_metric`，只在提升时原子替换，同时保留 `last.pt` 供续跑。

## 进阶：再往深一层

- **checkpoint schema 与迁移**：给 `format_version` 和 `config` 加校验；加载时先读 header，确认架构、特征维度、类别数和关键超参一致，再调用 `load_state_dict`。如果未来改了模型结构，写一个显式 `migrate_checkpoint(old)`，而不是在加载处堆条件分支。
- **best/last 双轨**：`last.pt` 每个 epoch（或每 N step）原子写，用于精确续跑；`best.pt` 只在验证指标提升时写，保存 `metric_name`、`best_metric` 和对应 epoch。恢复时从 `last.pt` 读进度，从 `best.pt` 读评估权重。
  ```
  epoch       1      2      3      4
  val_loss   0.45   0.39   0.41   0.36
  last.pt    e1     e2     e3     e4      ← 用于恢复最新进度
  best.pt    e1     e2     e2     e4      ← 只在指标变好时替换
  ```
  上面的时间线里，epoch 3 的 `val_loss` 变差，所以 `best.pt` 仍指向 epoch 2；若每个 epoch 都无条件覆盖，最终会丢掉 epoch 2 的模型。
- **步级恢复**：本章在 epoch 末尾切分。若要在一个 epoch 中途恢复，checkpoint 需要保存 `step_in_epoch`（或已消费的 batch 数）以及数据顺序状态；单纯保存 epoch 会重复或跳过本 epoch 的剩余 batch。若使用 `IterableDataset` 或 `num_workers>0`，优先用 epoch/step 派生的 deterministic sampler，减少对 worker 内部状态的依赖。
- **CUDA 与分布式（`guided`）**：CUDA 需要 `torch.cuda.get_rng_state_all()` / `set_rng_state_all()`；DDP 每个 rank 的 optimizer、scheduler 和 RNG 都应在同一 barrier 下保存，建议由 rank 0 合并写出，其余 rank 等待。本机无 GPU，不给这些调用的伪造输出；Ch 24 会展开分布式训练。
- **不要混淆诊断工具与性能工具**：`set_detect_anomaly`、逐层范数和激活 hook 会改变运行时间；它们用于小 batch 复现。steady-state 的性能定位用 Ch 29 的 `torch.profiler`，并在 Ch 19 固定线程和计时协议。

## 动手练习

1. 修改 `18_01_checkpoint_resume.py`，在第 1 个 epoch 的**第 2 个 batch 后**保存 checkpoint（记录 `step_in_epoch`），恢复后从该 batch 继续。比较最终参数与不中断运行；思考 scheduler 应在 batch 还是 epoch 级 `step()`。
2. 删除完整恢复分支里的 `torch.set_rng_state(loaded["rng_state"])`，只保留 model/optimizer/scheduler，重跑并记录第一个分歧的 loss；再只删除 optimizer 状态，观察差异来源。
3. 把 `18_02` 的 `put_` 换成 `index_put_`、`scatter_add_` 等操作，在 `use_deterministic_algorithms(True)` 下测试哪些抛错、哪些通过；把结果与 `torch.use_deterministic_algorithms` 文档的列表核对。
4. 写一个 `save_best_if_improved(metric, path)`：只有当 `metric < best_metric`（或 `>`，按指标方向）时原子写 `best.pt`，并保留 `last.pt`；人为构造一个先好后差的指标序列验证 best 不被覆盖。
5. 在 `18_03` 中给每层梯度加 `torch.isfinite` 检查，并把激活 hook 的统计结果改成逐层打印；制造一个全负输入让 ReLU 全 0，观察 `std` 和梯度变化。

## 本章重点整理

- **checkpoint 是训练进程的状态协议**：model、optimizer、scheduler、epoch/step、RNG、config 与版本要一起保存；只加载 `state_dict` 适合推理，不足以精确续训。
- **精确恢复 = 状态一致 + 顺序一致 + 随机性一致 + 环境一致**：固定 seed、单线程、确定性算法、同一版 PyTorch、同一数据顺序，才谈得上 bitwise 对照。
- **RNG 有多个作用域**：`torch.get_rng_state()` 是 CPU 默认 generator；CUDA 有独立状态；DataLoader worker 在 `_worker_loop` 中按 `base_seed + worker_id` 初始化自己的 RNG。
- **原子写**：同目录临时文件 + `flush`/`fsync` + `os.replace`；跨挂载点不原子；需要整机断电保证时再考虑父目录同步。
- **`use_deterministic_algorithms(True)` 会抛错，也会改变性能**：先让它在小 batch 上暴露不支持的操作，再用 `warn_only=True` 做兼容性排查；不要把它当成跨线程/跨后端的全局保证。
- **诊断顺序**：先过拟合一个 batch 验证链路，再看梯度范数、输入/激活/权重统计、NaN/Inf 和 anomaly；`torch.profiler` 属于 Ch 29 的性能工具。

## 自我检核

- [ ] 不看笔记，能列出完整 checkpoint 至少 6 类字段，并说明每类缺失后会让下一次更新或评估怎样偏离。
- [ ] 能解释为什么「只恢复 model 后权重形状都对」仍不能精确续跑，并给出至少 3 个会变化的量。
- [ ] 能说明 `torch.get_rng_state()`、`torch.cuda.get_rng_state()` 和 DataLoader worker seed 的作用域差异。
- [ ] 面对一个 `loss=nan` 的训练，能设计一条从单 batch 过拟合、`isfinite`、梯度范数到 `set_detect_anomaly` 的排查路径，并说明每一步的开销。
- [ ] 能写出原子保存的步骤，并解释为什么临时文件必须和目标在同一目录。
- [ ] 知道什么情况下不应使用 `weights_only=False`，以及为什么不应每个 epoch 无条件覆盖 `best.pt`。

## 延伸阅读

- **[PyTorch Docs — Reproducibility（Randomness）](https://docs.pytorch.org/docs/2.16/notes/randomness.html)**
  - **读哪里**：从 "Controlling sources of randomness" 到 "Avoiding nondeterministic algorithms" 以及 DataLoader worker 的说明。
  - **为什么读**：把本章的 seed、DataLoader worker、确定性算法和跨设备差异放在同一张清单里；写复现实验时按它的检查项逐条核对。
- **[torch.use_deterministic_algorithms](https://docs.pytorch.org/docs/2.16/generated/torch.use_deterministic_algorithms.html)**
  - **读哪里**：参数 `warn_only` 的说明、会改用确定性实现的算子列表、会抛 `RuntimeError` 的算子列表，以及"不检测内存重叠"的限制。
  - **为什么读**：本章的 `put_` 失败与 `warn_only=True` 只是入口；这份列表能告诉你换模型或后端后还要检查哪些算子。
- **[torch.get_rng_state](https://docs.pytorch.org/docs/2.16/generated/torch.get_rng_state.html)**
  - **读哪里**：函数签名、返回值 `ByteTensor`、只针对 CPU 默认 generator 的 note，并对照 `torch.set_rng_state`。
  - **为什么读**：明确本章 RNG 恢复的边界；有 GPU 时再读 CUDA 对应 API，避免把 CPU 状态当成全设备状态。
- **[torch.load](https://docs.pytorch.org/docs/2.16/generated/torch.load.html)**
  - **读哪里**：`weights_only` 默认值与安全警告、`map_location` 的设备重映射说明、以及反序列化不可信文件的风险。
  - **为什么读**：本章的 `weights_only` 实验解释了为什么 checkpoint 应只保存张量和基础对象，以及为什么加载前要校验来源与配置。
- **[torch.autograd — set_detect_anomaly](https://docs.pytorch.org/docs/2.16/autograd.html#torch.autograd.set_detect_anomaly)**
  - **读哪里**：`set_detect_anomaly` 与 `detect_anomaly` 的用法、forward traceback 的作用和性能警告。
  - **为什么读**：本章用它对负数开方抓到了 `SqrtBackward0` 的 NaN；读完后你知道何时开启、何时关掉，以及它不替代梯度检查。

当你能把一次训练完整保存、恢复并复现同一条损失曲线，也就能把「为什么这里变慢」从功能问题里分离出来。下一章把计时协议、线程、oneDNN/MKL 和 CPU allocator 放到实验台上。

→ [Ch 19 CPU 性能与基准测试](./19-cpu-performance-and-benchmarking.md)
