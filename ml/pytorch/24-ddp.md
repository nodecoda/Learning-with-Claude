# Ch 24 — 数据并行与 DDP：参数广播、梯度 all-reduce 与 CPU Gloo 实测

> **目标**：理解数据并行（Data Parallelism）与 `DistributedDataParallel`（DDP）的数值契约和通信机制；能在多进程 CPU/Gloo 上验证 DDP 梯度平均等于单进程 full-batch，并能定位初始化、unused 参数、buffer 同步、`DistributedSampler` 和 `torchrun` 的常见问题。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`，Linux x86_64，4 物理核 / 8 逻辑核，15 GiB RAM，无 GPU；`torch.distributed.is_gloo_available() == True`，NCCL/MPI 不可用。本章实验均在 2 个 CPU 进程 + Gloo 上实测；初始化使用文件方式（`file://...`）并显式设置 timeout；NCCL/多卡路径标 `guided`。

## 为什么需要这个？

单进程训练的吞吐受两件事限制：一次 `optimizer.step()` 只能处理一个 batch，且模型参数、梯度、优化器状态都在同一块内存里。数据并行把**同一个模型复制到多个进程**，每个进程处理不同的数据子集，再把梯度同步起来，等价于用更大的全局 batch 训练。它不减少单步延迟，而是提高吞吐；它也不减少单卡显存占用，那是 [Ch 25 — FSDP 与模型并行](./25-fsdp-dtensor-and-model-parallelism.md) 的主题。

历史上有两条路径：

- `torch.nn.DataParallel`：单进程、多 GPU。每次 forward 把一个 batch 切到各 GPU，复制模型，forward 后再 gather 输出到主 GPU。它实现简单，但受 Python 单进程、GIL、每步重复复制模型和 gather 的限制，通常只适合小模型或调试。
- `DistributedDataParallel`（DDP）：每个 rank 是独立进程，各持一份完整模型。初始化时广播一次参数，之后每次 backward 通过 `all_reduce` 平均梯度。Python 开销分布在多个进程，计算与通信可以重叠，是 GPU 数据并行的常规选择。

这也是 DDP 与 [Ch 08 — 动态计算图](./08-dynamic-graph-and-backprop.md)、[Ch 16 — 损失函数与优化器](./16-loss-and-optimizers.md) 的交界：DDP 不改变 `loss.backward()` 的 autograd 语义，而是在参数梯度累加完成后，用分布式通信把各 rank 的 `.grad` 变成一致的值。

## 先建立直觉

先看两个 rank 的生命周期：

```
构造 DDP 时：
  rank0 参数 ─────── broadcast ───────► rank1 参数
  （此后所有 rank 的参数初始值一致）

每个训练 step：
  rank0: batch A ─► forward ─► loss_A ─► backward（本地梯度 g_A）──┐
  rank1: batch B ─► forward ─► loss_B ─► backward（本地梯度 g_B）──┤
                                                                  ▼
                                                     all_reduce(mean)
                                                     (g_A + g_B) / 2
                                                                  │
                                          两个 rank 的 param.grad 相同
                                                                  ▼
                                                     optimizer.step()
                                          两个 rank 的参数继续相同
```

关键点只有一个：**DDP 同步的是梯度，不是模型副本**。每个 rank 都有自己的优化器，但优化器看到同一个平均梯度，因此在相同超参数下，参数更新后仍然一致。

数学上，如果 rank $r$ 的局部损失是 $L_r = \frac{1}{B_r}\sum_{i \in r} \ell_i$，DDP 得到

$$g = \frac{1}{W}\sum_{r=0}^{W-1} g_r = \frac{1}{W}\sum_{r=0}^{W-1}\frac{\partial L_r}{\partial \theta}.$$

当所有 rank 的本地 batch 大小相同（$B_r = B$）且 `loss` 是 mean reduction 时，

$$g = \frac{1}{W\cdot B}\sum_i \nabla_\theta \ell_i,$$

恰好等于单进程对全局 batch 的梯度。这个等式是本章第一个可运行实验要验证的契约；如果本地 batch 大小不同，或者 `loss` 用了 `sum`，等式不成立。

## 初始化：进程组、world_size 与 Gloo

先用 `torch.distributed` 探测本机能力。脚本 [`code/24_01_cpu_gloo_ddp_grad.py`](./code/24_01_cpu_gloo_ddp_grad.py) 在真正启动进程前打印：

```text
availability: gloo=True nccl=False mpi=False cuda=False
```

`is_gloo_available()` 为真表示 wheel 编译进了 Gloo 后端，可以在 CPU 上做集合通信；`is_nccl_available()` 为假对应 CPU-only build。`init_process_group` 的几种初始化方式：

- `file:///path/to/file`（`init_method` 传入）：各进程通过共享文件 rendezvous，不占网络端口，适合本机实验和测试。退出后用 `tempfile.TemporaryDirectory()` 自动清理。
- `tcp://<host>:<port>`：需要提前选一个空闲端口；端口被占用或上次进程没退出时最容易踩坑。
- `env://`：从 `MASTER_ADDR`、`MASTER_PORT`、`RANK`、`WORLD_SIZE` 读取；`torchrun` 默认走这一条。

初始化必须显式给出 `timeout`，否则 Gloo 的默认超时是 30 分钟（Ch 26 有实测）；实验脚本应当用秒级 timeout 让挂起尽快暴露。进程组用完后在 `finally` 中调用 `dist.destroy_process_group()`：

```python
dist.init_process_group(
    "gloo",
    init_method=f"file://{init_file}",
    rank=rank,
    world_size=2,
    timeout=datetime.timedelta(seconds=30),
)
try:
    ...
finally:
    if dist.is_initialized():
        dist.destroy_process_group()
```

进程启动用 `torch.multiprocessing.spawn`。`spawn` 会启动全新的 Python 解释器，不继承父进程已初始化的线程、锁和已打开的文件描述符，比 `fork` 更适合和 OpenMP/MKL、进程组一起工作；代价是函数必须定义在模块顶层、参数可 pickle，并且入口要放在 `if __name__ == "__main__":` 下。完整脚本在结束时还验证了：

```text
destroyed: [True, True]
after_spawn_initialized: False
```

也就是说，子进程各自销毁了进程组，父进程从未初始化进程组。这是一个容易被忽略的清理边界：忘记 `destroy_process_group()` 会让端口、文件或后台线程留在进程里，后续重跑或复用测试进程时出现难以解释的超时。

## DDP 的数值契约：梯度平均

下面这份紧凑脚本是 [`code/24_01_cpu_gloo_ddp_grad.py`](./code/24_01_cpu_gloo_ddp_grad.py) 的核心部分，可以直接从仓库根目录运行（需要保存为文件，因为 `spawn` 要重新导入模块）：

```python
import datetime as dt
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 6)
        self.fc2 = nn.Linear(6, 2)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def worker(rank, world, init_file):
    torch.manual_seed(0)
    x, y = torch.randn(8, 4), torch.randn(8, 2)
    torch.manual_seed(123)
    ref = Tiny()
    ref_loss = nn.functional.mse_loss(ref(x), y)
    ref_loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in ref.named_parameters()}

    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}",
        rank=rank, world_size=world, timeout=dt.timedelta(seconds=30),
    )
    try:
        torch.manual_seed(123)
        ddp = DDP(Tiny())
        xb, yb = x[rank * 4 : (rank + 1) * 4], y[rank * 4 : (rank + 1) * 4]
        loss = nn.functional.mse_loss(ddp(xb), yb)
        loss.backward()
        diffs = {
            n: (p.grad - ref_grads[n]).abs().max().item()
            for n, p in ddp.module.named_parameters()
        }
        print(
            f"rank{rank} local_loss={loss.item():.10f} "
            f"ref_loss={ref_loss.item():.10f} "
            f"max_diff={max(diffs.values()):.3e}",
            flush=True,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker, args=(2, os.path.join(tmp, "init")), nprocs=2, join=True)
```

本机实测输出（两个子进程的打印顺序不固定）：

```text
rank1 local_loss=1.3113980293 ref_loss=0.7814810872 max_diff=1.490e-08
rank0 local_loss=0.2515640557 ref_loss=0.7814810872 max_diff=1.490e-08
```

逐项读：

- 两个 rank 的局部损失不同（`0.2515` 与 `1.3114`），因为各自只看到 4 个样本；参考损失 `0.7815` 是同一模型在 8 个样本上的 full-batch 均方误差。
- `max_diff` 是两个 rank 的每个参数梯度相对 full-batch 参考梯度的最大绝对误差，量级 `1.49e-08`。这是 float32 下不同归约顺序造成的舍入差异，不是 DDP 用错了公式。完整脚本逐参数打印的结果是 `fc1.weight 3.725e-09`、`fc1.bias 7.451e-09`、`fc2.weight 1.490e-08`、`fc2.bias 0.000e+00`，`torch.allclose` 全为 `True`。
- 参考模型和 DDP 模型都必须用同一个随机种子初始化。`DDP(Tiny())` 会在构造时把 rank0 的参数广播到其他 rank；即使其他 rank 的种子不同，构造后也会被拉齐（这一点在下一节的脚本里单独验证）。参考模型如果用了另一个种子，比较的就是两个不同的模型。

两个容易忽略的前提：

1. **本地 loss 必须是 mean**。如果写成 `mse_loss(..., reduction="sum")`，DDP 平均的是各 rank 的 sum，结果是全局 sum 除以 `world_size`，不是全局 mean。
2. **本地 batch 大小必须一致**，或者你要按样本数做加权。如果 rank0 处理 2 个样本、rank1 处理 6 个样本，DDP 取的是 $(g_0 + g_1)/2$，两个局部均值等权，小 batch 的 rank 会被放大。用 `DistributedSampler(drop_last=False)` 或手动补齐可以保证每 rank 样本数相同。

## 底层机制：DDP 内部做了什么

DDP 的工作可以拆成三个阶段：

```
1. 构造
   rank0 参数 ── broadcast_coalesced ──► 其他 rank
   注册 autograd hooks（每个 parameter 的梯度就绪时通知 reducer）

2. forward
   普通 nn.Module 计算；DDP 只做少量包装：
   - 若启用 buffer 同步，在 forward 开始前广播 buffer
   - 结束时检查输出是否包含 loss 所需的张量

3. backward
   autograd 计算每个参数的梯度
        │  hook 把梯度写入 bucket（默认上限 25 MiB，首 bucket 1 MiB）
        ▼
   bucket 满 ──► 异步 all_reduce ──► 与剩余 backward 重叠
        ▼
   所有 bucket 完成 ──► 每个 rank 的 .grad 都成为全局平均
```

在 2.16.0 源码中，`torch/nn/parallel/distributed.py` 的 `DDP.__init__` 暴露了这些参数：`bucket_cap_mb=None`（注释写明默认 25 MiB）、`bucket_cap_mb_list`、`find_unused_parameters`、`forward_sync_buffers`、`static_graph`、`gradient_as_bucket_view`、`batched_grad_copy` 等。`torch.distributed._DEFAULT_FIRST_BUCKET_BYTES` 在本机实测为 `1048576`（1 MiB）。首 bucket 小是为了让最早算完的梯度更早进入通信，减少整体等待；bucket 总量大则通信次数少但首包延迟高。

**初始化广播**可以单独观察。脚本 [`code/24_02_ddp_init_nosync.py`](./code/24_02_ddp_init_nosync.py) 故意让两个 rank 用不同种子初始化，再打印 `fc1.weight[0,0]`：

```text
rank0: before=-0.203888 after=-0.203888 changed_by_init=False error=None
rank1: before=-0.347385 after=-0.203888 changed_by_init=True error=None
```

rank1 的参数在 `DDP(model)` 构造时被 rank0 的值覆盖，所以 `changed_by_init=True`。这说明即使只在 rank0 设置种子，构造后的初始值也会被广播成一致；但更稳妥的做法仍是让各 rank 用相同种子独立构造出相同状态，避免初始化阶段的隐式依赖。

**`no_sync()` 与梯度累积**。当显存不够、需要把一个 batch 拆成多个 micro-batch 时，DDP 提供 `ddp.no_sync()` 上下文：在上下文里 `backward()` 只累加本地梯度，不触发 all-reduce；退出后下一次 `forward/backward` 再同步。它同步的是“累积后的总和”，因此每个 micro-batch 的 loss 要除以累积步数：

```python
ddp.zero_grad()
for step in range(2):
    ctx = ddp.no_sync() if step == 0 else contextlib.nullcontext()
    with ctx:
        loss = nn.functional.mse_loss(ddp(xb), yb) / 2
        loss.backward()
```

同脚本在 2 个 rank、每 rank 2 个 micro-batch、`loss / 2` 的条件下实测：

```text
no_sync accumulation (loss / 2) vs single full-batch:
  fc1.weight: rank0 diff=3.725e-09 rank1 diff=7.451e-09 allclose=True
  fc1.bias: rank0 diff=7.451e-09 rank1 diff=7.451e-09 allclose=True
  fc2.weight: rank0 diff=3.725e-09 rank1 diff=1.490e-08 allclose=True
  fc2.bias: rank0 diff=3.725e-09 rank1 diff=3.725e-09 allclose=True
```

如果不除以累积步数，累加得到的就是两个 micro-batch 梯度之和，数值会随累积步数放大；这与普通梯度累积的规则一致，只是 DDP 把 all-reduce 推迟到了同步的那一次 backward。

## 常见开关与边界：unused 参数、buffer 与 SyncBatchNorm

### `find_unused_parameters`：为什么第一轮没报错，第二轮才报

如果模型里有条件分支，某些 rank 的某些参数可能不参与 loss，DDP 默认 `find_unused_parameters=False`，它期望每个参数的 autograd hook 都在一次 backward 中触发。下面的紧凑脚本在 2 个 rank 上构造一个永远不调用 `self.b` 的模块，并连续跑两次 backward：

```python
import datetime as dt
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 4)  # 从不参与 forward

    def forward(self, x):
        return self.a(x)


def worker(rank, world, init_file, find_unused):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}",
        rank=rank, world_size=world, timeout=dt.timedelta(seconds=20),
    )
    try:
        torch.manual_seed(0)
        ddp = DDP(Branch(), find_unused_parameters=find_unused)
        for _ in range(2):
            ddp(torch.randn(2, 4)).sum().backward()
        print(f"rank{rank} find_unused={find_unused}: ok", flush=True)
    except Exception as exc:
        first = str(exc).splitlines()[0]
        print(f"rank{rank} find_unused={find_unused}: {type(exc).__name__}: {first}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    for flag in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(worker, args=(2, os.path.join(tmp, "init"), flag), nprocs=2, join=True)
```

本机实测输出（错误消息首行，路径与末尾建议省略）：

```text
rank0 find_unused=False: RuntimeError: Expected to have finished reduction in the prior iteration before starting a new one. This error indicates that your module has parameters that were not used in producing loss. ...
rank1 find_unused=False: RuntimeError: Expected to have finished reduction in the prior iteration before starting a new one. This error indicates that your module has parameters that were not used in producing loss. ...
rank0 find_unused=True: ok
rank1 find_unused=True: ok
```

`find_unused_parameters=False` 的报错发生在**第二次 backward 开始时**，因为 reducer 在第一次结束时还没发现缺失的 hook，到下一次开始才检查“上一轮是否完成”。开启 `find_unused_parameters=True` 后，DDP 每次 forward 后遍历 autograd 图标记未使用参数；完整脚本 [`code/24_03_ddp_flags_errors.py`](./code/24_03_ddp_flags_errors.py) 显示 `a.weight/a.bias` 有梯度、`b.weight/b.bias` 为 `False`（`.grad is None`）。这个开关有额外遍历成本；如果模型的未使用模式固定，可以用 `static_graph=True` 让 DDP 缓存图结构。

### buffer 同步：2.16 的 `forward_sync_buffers`

DDP 默认在初始化时同步 buffer，并在每次 forward 开始前从 rank0 广播 buffer。2.16 对 `broadcast_buffers` 给出了弃用警告，推荐使用 `forward_sync_buffers`（源码 `torch/nn/parallel/distributed.py` 中的 `FutureWarning`）：

> `broadcast_buffers` is deprecated. Use `forward_sync_buffers` instead. IMPORTANT: unlike `broadcast_buffers=False`, `forward_sync_buffers=False` still syncs buffers at init. ...

完整脚本的输出验证了行为：

```text
=== forward_sync_buffers=True
rank0: after_init=0.0 before_fwd=1.0 after_fwd=1.0
rank1: after_init=0.0 before_fwd=2.0 after_fwd=1.0
=== forward_sync_buffers=False
rank0: after_init=0.0 before_fwd=1.0 after_fwd=1.0
rank1: after_init=0.0 before_fwd=2.0 after_fwd=2.0
```

两个 rank 在 `after_init` 都是 `0.0`（初始化时已经同步），随后故意把 rank0 的 buffer 改成 `1.0`、rank1 改成 `2.0`。`forward_sync_buffers=True` 时，rank1 在一次 forward 开始时被 rank0 覆盖成 `1.0`；为 `False` 时保留自己的 `2.0`。注意这只是在 forward **开始时**广播现存值，并不会把各 rank 在 forward 中更新出的 buffer 做平均。

### BatchNorm：`SyncBatchNorm` 在 CPU 上不可用

普通 `BatchNorm` 的 `running_mean/running_var` 是 buffer。DDP 只做上面的广播，不会把两个 rank 在当前 batch 上算出的统计量合并。若需要跨 rank 的 batch 统计，官方提供 `nn.SyncBatchNorm` 和 `convert_sync_batchnorm`，但本机 CPU/Gloo 实测报错：

```text
=== SyncBatchNorm on CPU/Gloo
rank0: error=ValueError: SyncBatchNorm layers only work with GPU modules
rank1: error=ValueError: SyncBatchNorm layers only work with GPU modules
```

这条错误来自 `torch/nn/parallel/distributed.py` 的 DDP 初始化检查，不是你的数据写错了。CPU 实验可以用普通 BatchNorm；GPU 上的 `SyncBatchNorm` 行为与开销在本机未实测，按官方文档标 `guided`。另外，FSDP 场景下 BatchNorm 的同步策略与 DDP 不同，见下一章。

## 数据分片：DistributedSampler

DDP 只同步梯度，**不替你切数据**。每个 rank 的数据加载器必须看到不同的子集，否则两个 rank 用同一批样本，同步出来的梯度仍然是单份数据的梯度，只是多花了通信时间。

`DistributedSampler` 把数据集按 rank 分片，并在长度不能被 `world_size` 整除时从开头复制样本补齐。脚本 [`code/24_04_distributed_sampler.py`](./code/24_04_distributed_sampler.py) 使用长度为 7 的数据集，本机实测：

```text
world=1 shuffle=False drop_last=False num_samples=7 -> {0: [0, 1, 2, 3, 4, 5, 6]}
world=1 shuffle=True drop_last=False num_samples=7 -> {0: [1, 6, 3, 5, 4, 0, 2]}
world=2 shuffle=False drop_last=False num_samples=4 -> {0: [0, 2, 4, 6], 1: [1, 3, 5, 0]}
world=2 shuffle=False drop_last=True num_samples=3 -> {0: [0, 2, 4], 1: [1, 3, 5]}
world=2 shuffle=True drop_last=False num_samples=4 -> {0: [1, 3, 4, 2], 1: [6, 5, 0, 1]}
world=2 shuffle=True drop_last=True num_samples=3 -> {0: [1, 3, 4], 1: [6, 5, 0]}
set_epoch changes shuffle order (rank=0, shuffle=True, seed=42):
  epoch=0: [1, 3, 4, 2]
  epoch=1: [3, 2, 5, 6]
  epoch=2: [2, 4, 3, 5]
without set_epoch, order repeats: True [1, 3, 4, 2]
```

读的时候注意三件事：

- `world=2, drop_last=False` 时 `num_samples=4`、`total_size=8`；样本 0 被复制到 rank1 的末尾（`[1, 3, 5, 0]`）。源码 `torch/utils/data/distributed.py` 直接执行 `indices += indices[:padding_size]`，所以补齐发生在索引列表开头。
- `drop_last=True` 时每个 rank 只有 3 个样本，最后 1 个样本被丢弃；好处是每 rank 的 batch 数严格一致，坏处是数据量少时会丢数据。
- `shuffle=True` 时每个 epoch 必须调用 `sampler.set_epoch(epoch)`，否则 `DistributedSampler` 内部用同一个 epoch 种子，每个 epoch 的顺序完全一样（上面最后一行为 `True`）。在训练循环里通常写成：

```python
for epoch in range(epochs):
    sampler.set_epoch(epoch)
    for xb, yb in loader:
        ...
```

这里 `epochs` 是你的总 epoch 数；不要同时给 `DataLoader` 传 `shuffle=True` 和 `sampler`，这在 [Ch 15 — Dataset 与 DataLoader](./15-dataset-dataloader-and-pipeline.md) 会看到真实报错。）

## `torchrun`：用环境变量启动多进程

手动 `mp.spawn` 适合单元测试和教学；正式任务通常用 `torchrun`。它在每个子进程里设置 `RANK`、`WORLD_SIZE`、`LOCAL_RANK`、`MASTER_ADDR`、`MASTER_PORT` 等环境变量，脚本里直接 `init_process_group("gloo")` 走 `env://`。脚本 [`code/24_05_torchrun_env.py`](./code/24_05_torchrun_env.py)：

```python
import datetime as dt
import os

import torch
import torch.distributed as dist


def main() -> None:
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group("gloo", timeout=dt.timedelta(seconds=20))
    try:
        tensor = torch.tensor([float(rank + 1)])
        dist.all_reduce(tensor)
        print(
            f"[rank{rank} local{local_rank}/{world}] "
            f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} "
            f"torch_threads={torch.get_num_threads()} "
            f"backend={dist.get_backend()} all_reduce={tensor.item():.1f}",
            flush=True,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

从仓库根目录运行（`--master_port` 选一个空闲端口；本机测试用 29631）：

```bash
.scratch/pytorch-env/bin/torchrun --standalone --nproc_per_node=2 \
  --master_port=29631 ml/pytorch/code/24_05_torchrun_env.py
```

本机实测输出（`W1222 ...` 是 torchrun 自身的告警前缀，时间戳因运行而异）：

```text
W1222 10:35:59.696000 1304555 torch/distributed/run.py:982]
W1222 10:35:59.696000 1304555 torch/distributed/run.py:982] *****************************************
W1222 10:35:59.696000 1304555 torch/distributed/run.py:982] Setting OMP_NUM_THREADS environment variable for each process to be 1 in default, ...
W1222 10:35:59.696000 1304555 torch/distributed/run.py:982] *****************************************
[rank0 local0/2] OMP_NUM_THREADS=1 torch_threads=1 backend=gloo all_reduce=3.0
[rank1 local1/2] OMP_NUM_THREADS=1 torch_threads=1 backend=gloo all_reduce=3.0
```

两个细节：

- `torchrun` 默认把每个进程的 `OMP_NUM_THREADS` 设为 1，因此这里 `torch.get_num_threads()` 也是 1。这对多进程 CPU 任务是合理的默认值，避免每 rank 各开 4 个线程互相抢核；如果确实需要更多线程，再按核数和 rank 数显式调整。这个默认行为在 Ch 26 的 CPU 过载讨论里还会出现。
- `--standalone` 适合单机多 worker，用的是本地 rendezvous；多机需要 `--nnodes`、`--node_rank`、`--rdzv_endpoint` 等参数，属于 `guided`，官方文档的 Usage 与 Failure Modes 小节有说明。`torchrun` 的弹性机制（fault tolerance / membership change）不在本章实测范围内。

## 对比与取舍

| 方案 | 参数/梯度/优化器状态 | 通信 | 适用场景 | 主要代价 |
|---|---|---|---|---|
| 单进程 full-batch | 都在一个进程 | 无 | 模型小、数据少、调试 | 吞吐受单机单进程限制 |
| `nn.DataParallel` | 单进程、多 GPU 复制 | 每步 scatter/gather + 广播 | 旧代码、小模型 | 单进程 GIL、复制开销、扩展性差 |
| DDP | 每 rank 一份完整副本 | backward 中 all-reduce 梯度 | 模型能放进单卡、追求吞吐 | 每 rank 参数+梯度+优化器状态全份（P+G+O） |
| DDP + `no_sync` | 同上 | 累积后一次 all-reduce | 显存不足、模拟大 batch | 需手动缩放 loss、累加期间梯度是本地值 |
| FSDP / ZeRO | 参数、梯度、优化器状态分片 | all-gather + reduce-scatter | 单卡放不下模型状态 | 额外通信、wrap 粒度调优（Ch 25） |

如果模型参数、梯度和优化器状态能放进一张卡，DDP 是改动最小的数据并行方案；如果内存瓶颈来自这些全量副本，就需要下一章的 FSDP。NCCL 与 Gloo 的选择：Gloo 支持 CPU，适合本课这种无 GPU 环境；NCCL 面向 NVIDIA GPU，性能与拓扑相关，但本机没有 NCCL build，相关调优标 `guided`。

## 踩雷集锦

1. **端口冲突或重复初始化**：`tcp://` 初始化时端口被占用，或者同一进程里两次调用 `init_process_group`，都会直接报错或挂起。本机实验用 `file://` 加 `tempfile.TemporaryDirectory()`，并在 `finally` 里 `destroy_process_group()`；`torchrun` 路径注意 `--master_port` 冲突。
2. **以为第一轮就会报 unused 参数错**：`find_unused_parameters=False` 的 `RuntimeError: Expected to have finished reduction in the prior iteration...` 在第二次 backward 开始才出现；看到它要检查是否有参数没参与 loss，而不是怀疑学习率。开启 `find_unused_parameters=True` 后，未使用参数的 `.grad` 仍是 `None`，不是零张量。
3. **忘记 `DistributedSampler.set_epoch()`**：每个 epoch 的 shuffle 顺序完全重复（实测最后一行为 `True`）；如果还配合固定 checkpoint/resume，会让不同 epoch 看到相同顺序。
4. **loss 缩放与 sample 加权错**：`no_sync` 累积时忘除累积步数，梯度放大；本地 microbatch 大小不等或 `reduction="sum"` 时，DDP 的平均不等于全局 mean。先明确“每 rank 多少人、loss 用什么 reduction”，再写同步代码。
5. **把 buffer 同步当成 BatchNorm 统计同步**：`forward_sync_buffers=True` 只在 forward 开始广播 rank0 的 buffer，不跨 rank 平均当前 batch 统计；`SyncBatchNorm` 在 CPU 上直接报 `ValueError: SyncBatchNorm layers only work with GPU modules`，GPU 用法需上机验证。
6. **`spawn` 入口没有 `if __name__ == "__main__":` 保护**：`spawn` 重新导入模块，一些顶层代码（比如直接创建进程或拿资源）会在子进程里再次执行，导致重复启动或初始化错误。把 worker 函数放顶层，入口放 main guard。
7. **把单机 Gloo 的吞吐当成 GPU 数据并行的结论**：2 个 CPU 进程能验证数值契约、同步顺序和错误路径，但通信实现（Gloo TCP vs NCCL NVLink/InfiniBand）、overlap 和显存行为都不同；性能结论必须在目标硬件上测，并记录条件（见 Ch 26）。

## 进阶：再往深一层

- **bucket 调优与通信重叠**：`bucket_cap_mb` 默认 25 MiB，首 bucket 1 MiB。模型梯度很小或很大时，bucket 数量会改变 all-reduce 的启动次数和尾延迟；`bucket_cap_mb_list` 在 2.16 提供按 bucket 分别设上限的接口（构造签名可见），但依赖 Python reducer 的限制；本机未做大规模调参，标 `guided/源码依据`。
- **`gradient_as_bucket_view=True`**：让 `.grad` 直接指向 bucket 内存，减少一次从 bucket 到 `.grad` 的拷贝；省内存/拷贝时间的代价是梯度与 bucket 生命周期绑定，不能在 `backward` 前长期保留指向旧 bucket 的视图。`static_graph=True` 可以缓存 unused 参数分析并减少 hook 检查开销。
- **自定义通信 hook**：`DDP.register_comm_hook` 在 2.16 存在，可接入梯度压缩、混合精度通信等策略；`DDP.join()` 处理不等长输入（例如不同 rank 最后不足一个 batch），避免一个 rank 提前离开导致其他 rank 等待。两者本章未实测，作为下一步方向。
- **`torch.compile` 与 DDP**：官方 DDP note 有 `TorchDynamo DDPOptimizer` 小节，讨论 Dynamo 如何把 DDP 的 bucket 边界纳入编译图；与 [Ch 22 — `torch.compile` 边界](./22-torch-compile-boundary.md) 对照阅读。本机未做编译+DDP 的性能对比。
- **NCCL 路径**：GPU 上把 `init_process_group("gloo")` 换成 `"nccl"`，通过 `torch.cuda.device_count()` 与 `LOCAL_RANK` 绑定 device；`NCCL_DEBUG=INFO` 可看初始化和通道信息，`NCCL_DEBUG_SUBSYS=COLL` 可看集合通信日志（官方文档 Common environment variables）。本机无 NCCL/GPU，未实测。

## 动手练习

1. 把紧凑脚本改成 3 个 rank，并让三个 rank 的本地 batch 大小分别为 2、3、3（总 8 个样本）。先直接 `mse_loss` 求梯度，再与单进程 8 样本 full-batch 比较；解释为什么不同，然后在 loss 上乘以 `world_size / len(xb)` 重新验证平均值。提示：先手推权重，再跑代码。
2. 在 [`code/24_03_ddp_flags_errors.py`](./code/24_03_ddp_flags_errors.py) 的 `Branch` 上加一行 `if self.training: ...` 或按 rank 决定是否使用 `b`，观察 `find_unused_parameters=True` 时的行为；再试着打开 `static_graph=True`，确认是否会报错或改变结果。
3. 用 `forward_sync_buffers=False`，在 forward 里让 `self.b.add_(x.mean().detach())`，打印每个 rank 的 buffer；解释为什么即使两个 rank 输入相同，buffer 也可能分叉，以及什么时候必须用 `SyncBatchNorm`（GPU）。
4. 把训练循环改成 `DistributedSampler` + `DataLoader`，数据集长度设为 10、world_size=2，分别用 `drop_last=False/True` 打印每个 epoch 每个 rank 看到的索引；再故意不调用 `set_epoch`，观察两个 epoch 的顺序。
5. 用 `torchrun --standalone --nproc_per_node=2` 启动一个会打印 `rank`、`LOCAL_RANK` 和 `OMP_NUM_THREADS` 的脚本；把 `--master_port` 改成一个已占用的端口，记录真实报错。

## 本章重点整理

- DDP 在每个 rank 保存完整模型副本，构造时广播参数，backward 时用 bucket 化的 all-reduce 平均梯度；它不切模型，也不替你切数据。
- 数值契约：本地 `loss` 为 mean 且每 rank batch 大小相同时，DDP 梯度等于单进程 full-batch 梯度；float32 归约顺序会带来 `1e-8` 量级差异，属于正常舍入。
- `no_sync` 把多个 micro-batch 的本地梯度累加后再同步，loss 需要除以累积步数；`find_unused_parameters` 处理条件分支，`forward_sync_buffers` 控制 buffer 同步，2.16 中 `broadcast_buffers` 已弃用。
- `DistributedSampler` 负责分片、补齐和 `set_epoch`；长度不整除时 `drop_last=False` 会复制样本开头，`drop_last=True` 会丢样本。
- CPU/Gloo + 文件初始化 + 显式 timeout + `destroy_process_group` 是最小可重复实验组合；NCCL/GPU 路径需要单独验证。

## 自我检核

- [ ] 不看书，能否写出 DDP 单步的公式，并说明为什么本地 batch 大小不同时会破坏“等于 full-batch”？
- [ ] 若某个 rank 的 loss 用了 `sum` 而不是 `mean`，DDP 同步后的梯度是什么？如何修正？
- [ ] `find_unused_parameters=False` 的错误为什么通常在第二轮 backward 才出现？开启该开关后，未使用参数的 `.grad` 是什么？
- [ ] `forward_sync_buffers=True` 在 forward 的哪个时刻广播 buffer？它能替代 `SyncBatchNorm` 吗？
- [ ] `DistributedSampler(drop_last=False)` 在 7 个样本、2 个 rank 时具体复制了哪个样本？不调用 `set_epoch` 会怎样？
- [ ] `torchrun` 相比 `mp.spawn` 多做了哪些环境变量设置？为什么它默认把 `OMP_NUM_THREADS` 设为 1？

## 延伸阅读

- **[Distributed communication package — torch.distributed (PyTorch 2.16)](https://pytorch.org/docs/2.16/distributed.html)**
  - **读哪里**：`Backends`、`Which backend to use?`、`Initialization`（含 `file://` 与 `env://`）、`Collective functions`、`Debugging torch.distributed applications`。
  - **学什么**：后端选择、初始化方式和集合通信 API 的权威定义；`Debugging` 小节正好接上 Ch 26 的 timeout 与 debug 开关。
  - **前提**：读完本章的初始化与 Gloo 实测即可。

- **[Distributed Data Parallel — Notes (PyTorch 2.16)](https://pytorch.org/docs/2.16/notes/ddp.html)**
  - **读哪里**：`Internal Design`、`Implementation`、`ProcessGroup`、`DistributedDataParallel`、`TorchDynamo DDPOptimizer`。
  - **学什么**：DDP 如何把梯度按 bucket 组织、何时触发 all-reduce、构造时广播参数的内部流程；最后一节是 DDP 与 `torch.compile` 的接口。
  - **和本章的关联**：本章的“底层机制”与 GLOO 实测是这张设计图的运行时对照。

- **[torchrun (Elastic Launch) (PyTorch 2.16)](https://pytorch.org/docs/2.16/distributed/elastic/run.html)**
  - **读哪里**：`Usage`、`Environment Variables`、`Failure Modes`，`Single-node multi-worker` 例子。
  - **学什么**：`torchrun` 如何设置 rank 环境变量、如何做 rendezvous、失败重启策略与常见错误信息。
  - **注意**：本课只实测了单机 `--standalone` 路径；多机与弹性扩缩容按官方文档操作。

- **[torch.nn.parallel.DistributedDataParallel — API (PyTorch 2.16)](https://pytorch.org/docs/2.16/generated/torch.nn.parallel.DistributedDataParallel.html)**
  - **读哪里**：构造函数参数列表与 `no_sync()`、`join()`、`register_comm_hook()` 的方法说明。
  - **学什么**：`bucket_cap_mb`、`find_unused_parameters`、`forward_sync_buffers`、`gradient_as_bucket_view`、`static_graph` 等开关的准确含义。
  - **注意**：2.16 的构造函数还包含 `device_mesh`、`bucket_cap_mb_list` 等新参数；以页面与本地 `inspect.signature` 为准。

- **[torch.utils.data — DistributedSampler (PyTorch 2.16)](https://pytorch.org/docs/2.16/data.html#torch.utils.data.distributed.DistributedSampler)**
  - **读哪里**：`DistributedSampler` 的 `__init__`、`set_epoch` 说明。
  - **学什么**：`num_replicas`、`rank`、`shuffle`、`seed`、`drop_last` 的精确语义；与本章实测的补齐行为对照。
  - **和本章的关联**：这是“为什么还要写 `set_epoch`”以及“样本为什么会重复”的官方依据。

DDP 解决了“多份完整模型如何同步梯度”，但没有解决“每张卡都放完整参数/梯度/优化器状态”的内存天花板。下一章把模型本身切开，进入 FSDP、DTensor 与模型并行。

→ [Ch 25 FSDP、DTensor 与模型并行](./25-fsdp-dtensor-and-model-parallelism.md)
