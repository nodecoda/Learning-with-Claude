# 练习 E — CPU/Gloo 多进程 DDP

> **目标**：在没有 GPU 的本机上用 `torch.multiprocessing.spawn` 启动 2 个进程，以 Gloo 跑通 `DistributedDataParallel`（DDP）与 `DistributedSampler`：验证 DDP 梯度等于单进程 full-batch、rank 间参数保持同步、只有 rank0 写 checkpoint，并用 `torch.profiler` 和状态报告做诊断。

> **环境**：Python 3.14.4、`torch 2.16.0+cpu`、`pytest 9.2.0`，Linux x86_64，4 物理核 / 8 逻辑核，15 GiB RAM，无 GPU；`torch.distributed.is_gloo_available() == True`，NCCL 与 MPI 不可用。脚本为 `ml/pytorch/code/practice_e_cpu_ddp.py` 与 `ml/pytorch/code/practice_e_tests.py`；以下输出均在本机实测，耗时数字会随机器负载变化。

## 背景与动机

单进程训练一次 `optimizer.step()` 只能消费一个 batch，模型、梯度和优化器状态都压在同一份内存里。数据并行（Data Parallelism）给每个进程一份完整模型，把数据切给各进程，再用集合通信（collective communication）把梯度平均起来，等价于用更大的全局 batch 更新同一个模型。历史上有两条路线：`torch.nn.DataParallel` 在单进程里把 batch 拆到多张 GPU，受 Python 单线程、GIL 和每步复制/gather 的拖累；`DistributedDataParallel`（DDP）让每个 rank 成为独立进程，各持完整副本，在 backward 期间用 all-reduce 同步梯度，是现在数据并行的常规入口。

本机没有 GPU，但 Gloo 后端可以在 CPU 上跑同一套 `init_process_group`、DDP、`DistributedSampler` 和 all-reduce API。把 CPU/Gloo 的 2 进程实验做扎实，有两层价值：一是核对 DDP 的数值契约（同步后的梯度是否等于单进程 full-batch）；二是练习分布式工程里最容易挂起或误判的地方——唯一 rendezvous、显式 timeout、collective 顺序一致、进程组清理、采样补齐与 rank0 checkpoint。GPU/NCCL 路径的知识与 API 一致，本练习不实测多卡，需要时按 `guided` 处理。

DDP 一次训练步的数据流：

```text
rank0 / rank1 各自持有：全量数据(16) → DistributedSampler → shard A/B(各 8)
                              ↓ 各一个 local batch
                    TinyMLP 完整副本 → local loss(mean) → backward
                              ↓
                 Gloo all_reduce(mean)：两 rank 梯度 = (g_A + g_B) / 2
                              ↓
        optimizer.step() 后参数仍一致 → rank0 写 rank0_checkpoint.pt
```

等价公式只在条件满足时成立：每个 rank 的 local batch 大小相同（都是 $B$），每个 rank 的 loss 使用 `mean` reduction，且各 rank 看到的样本互不重复、合起来覆盖目标集合。此时

$$g=\frac{1}{W}\sum_{r=0}^{W-1} g_r=\frac{1}{W\cdot B}\sum_{i}\nabla_\theta \ell_i,$$

恰好等于单进程对 $W\cdot B$ 个样本做 full-batch 的平均梯度。float32 下不同归约顺序会带来 $10^{-8}$ 到 $10^{-7}$ 量级的差异，属于正常舍入。若 loss 用 `sum`、各 rank 的 batch 大小不同，或 `DistributedSampler` 为补齐复制了样本，等式会按对应方式改变——这些正是本练习要测试的边界。

> 前置概念：DDP 原理与 bucket 见 [Ch 24 — 数据并行与 DDP](./24-ddp.md)；`Dataset`/`DataLoader` 管线见 [Ch 15](./15-dataset-dataloader-and-pipeline.md)；loss 与 SGD 见 [Ch 16](./16-loss-and-optimizers.md)；checkpoint/复现见 [Ch 18](./18-checkpointing-reproducibility-and-diagnostics.md)；分布式挂起与 profiler 见 [Ch 26](./26-distributed-debugging-and-performance.md)。

## 任务规格

**交付文件**：

- 实现与入口：`ml/pytorch/code/practice_e_cpu_ddp.py`
- pytest 测试：`ml/pytorch/code/practice_e_tests.py`

**运行方式**（从仓库根目录执行）：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/practice_e_cpu_ddp.py
.scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_e_tests.py -q
```

**配置**：`DDPConfig`（frozen dataclass）至少包含下表中的字段；非正数、非整数（含 `bool`）、非有限/非正的 `lr` 都要在构造时抛 `ValueError`。

| 字段 | 默认值 | 含义与约束 |
|---|---|---|
| `world_size` | `2` | 进程数；`>= 1` |
| `epochs` | `2` | 训练轮数；`>= 1` |
| `n_samples` | `16` | 合成回归样本数；`>= 1` |
| `batch_size` | `4` | **每个 rank** 的 DataLoader batch；全局 batch 为 `world_size * batch_size` |
| `in_features` / `hidden` / `out_features` | `4` / `6` / `1` | 小型 MLP 维度，均为正整数 |
| `lr` | `0.05` | SGD 学习率；有限正数 |
| `seed` / `sampler_seed` | `2026` / `2026` | 数据与模型初始化种子 / `DistributedSampler` 种子 |
| `shuffle` | `True` | sampler 是否每 epoch 打乱索引 |
| `drop_last` | `False` | sampler 与 DataLoader 是否丢弃不能整除的尾部；`True` 时必须保证每 rank 至少一个完整 batch |
| `timeout_seconds` | `30` | `init_process_group` 的 Gloo timeout |

**数据与模型**：

- `RegressionDataset(n_samples, in_features, seed)` 用 `torch.Generator().manual_seed(seed)` 生成固定数据 `y = x @ w + b + 0.2 * noise`，支持负索引，越界抛 `IndexError`；每个 rank 构造完全相同的全量数据，再由 sampler 分片。
- `TinyMLP` 为 `Linear(in_features, hidden) -> ReLU -> Linear(hidden, out_features)`；损失用 `F.mse_loss`（默认 `mean` reduction）；优化器用 `torch.optim.SGD(lr=config.lr)`。
- 梯度契约实验里，每个 rank 把分到的整个 shard 作为**一个** local batch（`DataLoader(batch_size=len(sampler))`），避免“多个 backward 累加”把公式放大；训练循环才按 `config.batch_size` 切 mini-batch。

**必须实现的 API 与语义**：

1. `DDPConfig` 校验与 `to_dict()`；测试覆盖 `world_size=0`、`batch_size=0`、`lr=nan`、`drop_last=True` 导致 0 样本等非法输入。
2. `gradient_worker` / `run_gradient_contract(config)`：用 `mp.spawn` 启动 `world_size` 个 rank，`DistributedSampler` 取 epoch 0 分片，DDP 构造后比较：
   - 各 rank 的梯度与单进程参考梯度（按 sampler 实际索引拼出的样本多重集）的最大绝对差；
   - 各 rank 的 `local_loss` 均值与 full-batch loss；
   - rank 间参数同步差（`all_gather` 展平后两两最大差）与梯度同步差；
   - 构造 DDP 前各 rank 故意用 `seed + rank` 初始化，记录 `pre_ddp_param_sum`；构造后 DDP 应把 rank0 参数广播到全部 rank，同步差为 0。
3. `train_worker` / `run_ddp_training(config, output_dir)`：按 epoch 调用 `sampler.set_epoch(epoch)`，训练 `epochs` 轮并记录每个 rank 的 `epoch_losses` 与总步数；训练结束后再做一次 `all_gather` 参数同步差；在每个 rank 上跑 `torch.profiler`（collective 必须各 rank 同步执行），由 rank0 汇总事件计数；训练完保存前向探针输出，供加载 checkpoint 后对拍。
4. rank0 checkpoint：只由 `rank == 0` 写入 `<output_dir>/rank0_checkpoint.pt`；payload 为普通 dict，至少包含 `format_version`、`saved_by_rank`、`config`、`epoch`、`model`（`model.state_dict()`，不能是带 `module.` 前缀的 `ddp.state_dict()`）、`optimizer`、`sync`、`epoch_losses`。先写临时文件再 `os.replace` 原子落盘，不留下 `.tmp`。
5. `load_checkpoint(path, config=None)`：用 `torch.load(..., map_location="cpu", weights_only=True)` 读取；拒绝非 dict、缺字段、版本不符、`saved_by_rank != 0`、配置不匹配、空模型、`module.` 前缀；用 `strict=True` 装载到新鲜 `TinyMLP`，再在探针输入上验证输出与 rank0 保存前一致。

**分布式与挂起约束**：

- 每次运行使用新的 `file://` 临时 rendezvous 文件（不存在复用旧文件）；若用 `tcp://`，端口必须临时选空闲且不与其他实验冲突。PyTorch 2.16 的 `init_process_group` 要显式传 `timeout=dt.timedelta(seconds=30)`。
- 所有 rank 必须经过完全相同的 collective 序列；不要把 `all_gather`/`barrier` 放进 `if rank == 0:`。rank0 的本地文件写入可以在条件分支里，但随后的 `barrier()` 要由所有 rank 一起执行。
- 每个 worker 在 `finally` 中调用 `dist.destroy_process_group()`；`mp.spawn(..., join=True)` 等所有子进程退出。主进程 spawn 后 `dist.is_initialized()` 必须为 `False`。
- DataLoader 使用 `num_workers=0`，每个 rank 的 `torch.set_num_threads(1)`；2 个进程各自默认 4 线程会超订 4 个物理核，也会引入不必要的调度噪声。
- worker 函数必须定义在可 import 的模块文件里；把 worker 写在 stdin/heredoc 里时，`spawn` 会因无法重新导入 `__main__` 失败。

## 期望输出范例

默认配置（2 rank、16 样本、2 epoch、每 rank batch 4，故每 rank 共 4 步）在本机运行 `practice_e_cpu_ddp.py` 的 stdout（耗时字段随负载变化，事件计数稳定）：

```text
environment: python=3.14.4 torch=2.16.0+cpu cuda=False gloo=True nccl=False mpi=False threads=1 platform=Linux-7.0.0-48-generic-x86_64-with-glibc2.43
config: world=2 epochs=2 n_samples=16 per_rank_batch=4 global_batch=8 seed=2026
gradient contract: shard_sizes=[8, 8] local_losses=[5.38130045, 10.41509914] full_batch_loss=7.8981995583 loss_mean_diff=2.384e-07
  per_param_max_diff={'fc1.weight': 5.96e-08, 'fc1.bias': 1.192e-07, 'fc2.weight': 2.384e-07, 'fc2.bias': 0.0}
  max_abs_diff=2.384e-07 weight_sync_max_diff=0.000e+00 grad_sync_max_diff=0.000e+00
rank0: epoch_losses=[4.90994847, 3.88294476] steps=4 sync_max_diff=0.000e+00 elapsed_ms_with_profiler=910.56
rank1: epoch_losses=[9.57780886, 5.89736009] steps=4 sync_max_diff=0.000e+00 elapsed_ms_with_profiler=837.03
weight sync: max_abs_diff=0.000e+00 init_sync_max_diff=0.000e+00
checkpoint: saved_by_rank=0 epoch=2 files=['rank0_checkpoint.pt'] model_keys=['fc1.bias', 'fc1.weight', 'fc2.bias', 'fc2.weight'] optimizer_has_state=True weights_only_load_ok=True probe_max_abs_diff=0.000e+00
profile(rank0): DistributedDataParallel.forward count=4 self_cpu_us=990.54
profile(rank0): c10d::allreduce_ count=4 self_cpu_us=189.57
profile(rank0): c10d::broadcast_ count=2 self_cpu_us=87.87
after_spawn: is_initialized= False
```

边界输入：9 个样本、2 个 rank、`drop_last=False`，sampler 每 rank 拿到 5 个索引（合计 10，索引 `6` 被补齐复制一次）。把 `DDPConfig(world_size=2, epochs=1, n_samples=9, batch_size=5)` 传给 `run_gradient_contract`，实测：

```text
shard_sizes=[5, 5] indices=[6, 3, 5, 4, 8, 7, 2, 0, 1, 6] max_abs_diff=5.960e-08 loss_mean_diff=4.768e-07 weight_sync=0.000e+00
```

此时 DDP 梯度匹配的是“补齐后的 10 样本多重集”；与原始 9 样本 full-batch 的梯度最大差实测为 `0.3027922213`，因此不能拿原始 unique 集合做 oracle。

非法/边界行为：模型含从不参与 `forward` 的 `unused` 线性层时，`find_unused_parameters=False` 在第二次 backward 前报错（测试中两个 rank 均如此）：

```text
rank0/rank1: steps_done=1 error=RuntimeError: Expected to have finished reduction in the prior iteration before starting a new one...
```

把 `find_unused_parameters=True` 后两轮都能完成，`unused.weight`/`unused.bias` 的 `.grad` 为 `None`，其余参数有梯度。开启该开关需要额外遍历 autograd 图；固定的未使用模式可以用 `static_graph=True` 优化，但不要在未验证前打开。

## 如果你卡住了

1. **先排查挂起，而不是怀疑数学**：所有 rank 的集体通信调用次数和顺序必须一致；检查是否把 `barrier`/`all_gather` 放进了 `if rank == 0`。再用新的 `file://` 路径与 30 秒 timeout，确认 `destroy_process_group()` 在 `finally` 里。
2. **梯度对不上时先检查“参考集合”和“batch 大小”**：`DistributedSampler(drop_last=False)` 在样本数不能整除时会复制样本，参考 full-batch 必须按 sampler 索引的多重集构造；确认每个 rank 的 local batch 一样大、loss 是 `mean`、所有 rank 用同一个 `DDPConfig.seed` 初始化单进程参考。
3. **checkpoint 加载报键名/缺字段**：先看保存的是 `model.state_dict()` 还是 `ddp.state_dict()`；后者键名带 `module.` 前缀。加载用 `weights_only=True` 且 payload 只用 dict/list/基础类型和 Tensor，不要塞 dataclass 实例。
4. **不要把 profiler 的微秒数当性能结论**：CPU profiler 本身有开销，`elapsed_ms_with_profiler` 也包含 profiler 与启动同步。可靠信号是事件计数：每一步 backward 对应一次 `c10d::allreduce_`，4 步对应 4 次；绝对时间要在固定线程、warmup、多轮条件下单独测。
5. **pytest 卡住时先看 worker 定义位置**：`mp.spawn` 会重新 import 模块，worker 必须是模块顶层函数；测试里给每次 spawn 一个独立临时目录，预期报错用 `allow_errors=True` 收集 JSON，不要用 `python -` / heredoc 直接跑 spawn 入口。

## 实作步骤建议

### Step 1：配置、数据与 sampler 边界

先实现 `DDPConfig` 与 `RegressionDataset`，写纯单进程测试：非法配置抛 `ValueError`，负索引与越界行为正确，同一 seed 两次构造数据一致。再用 `DistributedSampler` 直接检查：16 样本 / 2 rank 分片为 8+8；9 样本 / 2 rank、`drop_last=False` 分片为 5+5 且复制 1 个样本；`drop_last=True` 为 4+4 且只覆盖 8 个样本；`set_epoch(0)` 可复现，`set_epoch(1)` 改变顺序。

### Step 2：单进程 full-batch 参考

写 `single_process_full_batch(config, indices)`：用 `config.seed` 初始化模型，对给定的索引多重集做一次 `F.mse_loss` + `backward()`，返回 loss 与梯度。用同一数据集/种子和 sampler 复现出的索引列表验证确定性；注意此时不需要也不会初始化进程组。

### Step 3：2 进程梯度契约

写 `gradient_worker` 与 `_spawn`：每个 rank 建 sampler、按 `len(sampler)` 组成一个 local batch，构造 `DDP(model)`；故意让各 rank 先用 `seed + rank` 初始化，记录构造前参数和，再在 DDP 后检查参数同步差为 0。backward 后用 `dist.all_gather` 计算 rank 间梯度最大差，并把梯度写入各自的 `.pt` 文件。主进程读取后与 Step 2 参考对拍，检查 `max_abs_diff <= 1e-5`，并验证 `mean(local_losses) ≈ full_batch_loss`。

### Step 4：训练循环、同步与 rank0 checkpoint

写 `train_worker`：每个 epoch 建 sampler 并调用 `set_epoch(epoch)`，DataLoader `num_workers=0`；用 SGD 更新。训练结束后 `all_gather` 展平参数确认所有 rank 一致；在 `torch.inference_mode()` 下记录固定探针输入的输出。只有 rank0 用临时文件 + `os.replace` 保存 checkpoint（`model.state_dict()`、`optimizer.state_dict()` 与同步差异），保存后 `dist.barrier()`。主进程用 `weights_only=True` 读回并校验、做探针输出对拍。

### Step 5：诊断与 pytest

给训练循环包 `torch.profiler.profile(activities=[ProfilerActivity.CPU])`，rank0 从 `key_averages()` 提取 `c10d::allreduce_`、`DistributedDataParallel.forward`、`c10d::broadcast_` 的调用次数与 self CPU 时间。补齐 `practice_e_tests.py`：world size 1/2、样本不整除补齐、不同 per-rank batch、`drop_last`、unused 参数、非法配置、损坏/带 `module.` 前缀的 checkpoint、原子保存；运行脚本与 pytest，确认全部通过且 `dist.is_initialized()` 在 spawn 后为 `False`。

## 完整参考解答

**写完再看，不要偷看**，否则学不到东西。

<details>
<summary>点开参考实现（完整可运行）</summary>

```python
"""练习 E：CPU/Gloo 2 进程 DDP —— 梯度契约、权重同步、rank0 checkpoint 与诊断。

从仓库根目录运行：.scratch/pytorch-env/bin/python ml/pytorch/code/practice_e_cpu_ddp.py
每次运行使用唯一的 file:// rendezvous 文件与显式 timeout，并在 finally 中销毁进程组。
"""
from __future__ import annotations

import dataclasses, datetime as dt, json, math, os, platform, tempfile, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch, torch.distributed as dist, torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

FORMAT_VERSION = 1
CHECKPOINT_FILENAME = "rank0_checkpoint.pt"
REQUIRED_CHECKPOINT_KEYS = {"format_version", "saved_by_rank", "config", "epoch",
                            "model", "optimizer", "sync", "epoch_losses"}

@dataclass(frozen=True)
class DDPConfig:
    world_size: int = 2
    epochs: int = 2
    n_samples: int = 16
    batch_size: int = 4
    in_features: int = 4
    hidden: int = 6
    out_features: int = 1
    lr: float = 0.05
    seed: int = 2026
    sampler_seed: int = 2026
    shuffle: bool = True
    drop_last: bool = False
    timeout_seconds: int = 30

    def __post_init__(self) -> None:
        names = ("world_size", "epochs", "n_samples", "batch_size",
                 "in_features", "hidden", "out_features", "timeout_seconds")
        for name in names:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if (isinstance(self.lr, bool) or not isinstance(self.lr, (int, float))
                or not math.isfinite(self.lr) or self.lr <= 0):
            raise ValueError(f"lr must be a positive finite number, got {self.lr!r}")
        per_rank = (self.n_samples // self.world_size if self.drop_last
                    else math.ceil(self.n_samples / self.world_size))
        if self.drop_last and (per_rank == 0 or self.batch_size > per_rank):
            raise ValueError(f"drop_last=True needs 1 <= batch_size <= per-rank samples; "
                             f"got batch_size={self.batch_size}, per_rank={per_rank}")

    def to_dict(self) -> dict[str, Any]: return dataclasses.asdict(self)

class RegressionDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, n_samples: int, in_features: int, seed: int) -> None:
        if n_samples < 1 or in_features < 1:
            raise ValueError("n_samples and in_features must be positive")
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n_samples, in_features, generator=g)
        true_w = torch.randn(in_features, 1, generator=g)
        self.y = self.x @ true_w + torch.randn(1, generator=g) + 0.2 * torch.randn(
            n_samples, 1, generator=g)

    def __len__(self) -> int: return len(self.x)
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]

class TinyMLP(nn.Module):
    def __init__(self, in_features: int, hidden: int, out_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))

def make_model(config: DDPConfig, seed: int | None = None) -> nn.Module:
    torch.manual_seed(config.seed if seed is None else seed)
    return TinyMLP(config.in_features, config.hidden, config.out_features)

def _gathered_max_diff(tensors: list[torch.Tensor]) -> float:
    """跨 rank all_gather 展平张量，返回所有 rank 两两最大绝对差。"""
    flat = torch.cat([t.detach().reshape(-1) for t in tensors])
    gathered = [torch.empty_like(flat) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, flat)
    return max((a - b).abs().max().item() for a in gathered for b in gathered)

def single_process_full_batch(config: DDPConfig,
                              indices: list[int] | None = None) -> dict[str, Any]:
    """单进程参考：一次 forward/backward 处理整份（或指定索引）数据。"""
    data = RegressionDataset(config.n_samples, config.in_features, config.seed)
    x, y = (data.x, data.y) if indices is None else (data.x[indices], data.y[indices])
    model = make_model(config, seed=config.seed)
    loss = F.mse_loss(model(x), y)
    loss.backward()
    return {"loss": loss.item(), "grads": {
        n: p.grad.detach().clone() for n, p in model.named_parameters()}}

def _init_group(rank: int, world_size: int, config: DDPConfig, init_file: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size,
        timeout=dt.timedelta(seconds=config.timeout_seconds))

def _spawn(worker: Any, config: DDPConfig, out_dir: str | Path,
           extra_args: tuple[Any, ...] = (), *, allow_errors: bool = False) -> list[dict[str, Any]]:
    """清理旧 rendezvous 文件、spawn world_size 个进程并收集各 rank JSON。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    init_file = out / "init"
    if init_file.exists(): init_file.unlink()
    mp.spawn(worker, nprocs=config.world_size, join=True, args=(
        config.world_size, config.to_dict(), str(init_file), str(out), *extra_args))
    results = [json.loads((out / f"rank{r}.json").read_text()) for r in range(config.world_size)]
    errors = [r for r in results if "error" in r]
    if errors and not allow_errors:
        raise RuntimeError("; ".join(f"rank{r['rank']}: {r['error']}" for r in errors))
    return results

def gradient_worker(rank: int, world_size: int, config_dict: dict[str, Any],
                    init_file: str, out_dir: str) -> None:
    """每个 rank 把自己的完整 shard 作为一个 local batch，再对比 DDP 梯度。"""
    config, out, result = DDPConfig(**config_dict), Path(out_dir), {"rank": rank}
    torch.set_num_threads(1)
    try:
        _init_group(rank, world_size, config, init_file)
        dataset = RegressionDataset(config.n_samples, config.in_features, config.seed)
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=config.shuffle,
            seed=config.sampler_seed, drop_last=config.drop_last)
        sampler.set_epoch(0)
        shard_indices = [int(i) for i in sampler]
        loader = DataLoader(dataset, batch_size=len(sampler), sampler=sampler, num_workers=0)
        # 故意用 rank 相关种子初始化；DDP 构造时会把 rank0 参数广播给其他 rank。
        model = make_model(config, seed=config.seed + rank)
        pre_sum = float(sum(p.detach().double().sum() for p in model.parameters()))
        ddp = DDP(model)
        init_diff = _gathered_max_diff(list(model.parameters()))
        xb, yb = next(iter(loader))
        loss = F.mse_loss(ddp(xb), yb)
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in ddp.module.named_parameters()}
        result.update({"local_loss": loss.item(), "shard_size": len(shard_indices),
                       "pre_ddp_param_sum": pre_sum, "init_weight_sync_max_diff": init_diff,
                       "grad_sync_max_diff": _gathered_max_diff(list(grads.values()))})
        torch.save({"grads": grads}, out / f"grads_rank{rank}.pt")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        (out / f"rank{rank}.json").write_text(json.dumps(result), encoding="utf-8")
        if dist.is_initialized():
            dist.destroy_process_group()

def run_gradient_contract(config: DDPConfig) -> dict[str, Any]:
    """验证 DDP 梯度等于单进程 full-batch（按 DistributedSampler 实际索引）。"""
    dataset = RegressionDataset(config.n_samples, config.in_features, config.seed)
    indices: list[int] = []
    for rank in range(config.world_size):
        sampler = DistributedSampler(
            dataset, num_replicas=config.world_size, rank=rank, shuffle=config.shuffle,
            seed=config.sampler_seed, drop_last=config.drop_last)
        sampler.set_epoch(0)
        indices.extend(int(i) for i in sampler)
    torch.set_num_threads(1)
    reference = single_process_full_batch(config, indices)
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn(gradient_worker, config, tmp)
        rank_grads = [torch.load(Path(tmp) / f"grads_rank{r}.pt", map_location="cpu",
                                 weights_only=True)["grads"] for r in range(config.world_size)]
        per_param = {name: max((g[name] - ref).abs().max().item() for g in rank_grads)
                     for name, ref in reference["grads"].items()}
    losses = [r["local_loss"] for r in results]
    return {
        "world_size": config.world_size, "n_samples": config.n_samples,
        "shard_sizes": [r["shard_size"] for r in results],
        "local_losses": losses, "full_batch_loss": reference["loss"],
        "loss_mean_diff": abs(sum(losses) / len(losses) - reference["loss"]),
        "per_param_max_diff": per_param, "max_abs_diff": max(per_param.values()),
        "weight_sync_max_diff": max(r["init_weight_sync_max_diff"] for r in results),
        "grad_sync_max_diff": max(r["grad_sync_max_diff"] for r in results),
        "pre_ddp_param_sums": [r["pre_ddp_param_sum"] for r in results],
        "reference_indices": indices}

def train_worker(rank: int, world_size: int, config_dict: dict[str, Any],
                 init_file: str, out_dir: str) -> None:
    config, out, result = DDPConfig(**config_dict), Path(out_dir), {"rank": rank}
    torch.set_num_threads(1)
    start = time.perf_counter()
    try:
        _init_group(rank, world_size, config, init_file)
        dataset = RegressionDataset(config.n_samples, config.in_features, config.seed)
        model = make_model(config, seed=config.seed + rank)
        ddp = DDP(model)
        init_diff = _gathered_max_diff(list(model.parameters()))
        optimizer = torch.optim.SGD(ddp.parameters(), lr=config.lr)
        epoch_losses: list[float] = []
        total_steps = 0
        prof = profile(activities=[ProfilerActivity.CPU])
        with prof:
            for epoch in range(config.epochs):
                sampler = DistributedSampler(
                    dataset, num_replicas=world_size, rank=rank, shuffle=config.shuffle,
                    seed=config.sampler_seed, drop_last=config.drop_last)
                sampler.set_epoch(epoch)  # 每个 epoch 换顺序；恢复训练时必须保存 epoch
                loader = DataLoader(dataset, batch_size=config.batch_size, sampler=sampler,
                                    num_workers=0, drop_last=config.drop_last)
                losses: list[float] = []
                for xb, yb in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.mse_loss(ddp(xb), yb)
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.item())
                    total_steps += 1
                if not losses:
                    raise ValueError(f"rank {rank}: DataLoader produced no batches")
                epoch_losses.append(sum(losses) / len(losses))
        sync_diff = _gathered_max_diff(list(model.parameters()))
        with torch.inference_mode():
            probe_output = model(dataset.x[:2]).detach().tolist()
        result.update({
            "epoch_losses": epoch_losses, "total_steps": total_steps,
            "init_weight_sync_max_diff": init_diff, "sync_max_diff": sync_diff,
            "probe_output": probe_output,
            "elapsed_ms_with_profiler": (time.perf_counter() - start) * 1000.0,
            "profile_events": {e.key: {"count": int(e.count), "self_cpu_time_total_us":
                                       round(float(e.self_cpu_time_total), 3)}
                               for e in prof.key_averages()
                               if "c10d" in e.key or "DistributedDataParallel" in e.key}})
        if rank == 0:
            # 只由 rank0 写 checkpoint；保存 model.state_dict()，不是 ddp.state_dict()。
            payload = {
                "format_version": FORMAT_VERSION, "saved_by_rank": 0,
                "config": config.to_dict(), "epoch": config.epochs,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "sync": {"init_max_diff": init_diff, "final_max_diff": sync_diff},
                "epoch_losses": epoch_losses}
            save_checkpoint_atomic(payload, out / CHECKPOINT_FILENAME)
        dist.barrier()
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        (out / f"rank{rank}.json").write_text(json.dumps(result), encoding="utf-8")
        if dist.is_initialized():
            dist.destroy_process_group()

def save_checkpoint_atomic(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()

def load_checkpoint(path: str | Path,
                    config: DDPConfig | None = None) -> tuple[dict[str, Any], TinyMLP]:
    """以 weights_only=True 读取并校验 rank0 checkpoint，返回 payload 与新鲜模型。"""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must be a dict")
    missing = sorted(REQUIRED_CHECKPOINT_KEYS - set(payload))
    if missing:
        raise ValueError(f"checkpoint missing keys: {missing}")
    if payload["format_version"] != FORMAT_VERSION:
        raise ValueError(f"unsupported format_version: {payload['format_version']!r}")
    if payload["saved_by_rank"] != 0:
        raise ValueError(f"checkpoint must be saved by rank0, got {payload['saved_by_rank']!r}")
    if config is not None and payload["config"] != config.to_dict():
        raise ValueError("checkpoint config does not match the requested config")
    state = payload["model"]
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint model must be a non-empty state_dict")
    if any(key.startswith("module.") for key in state):
        raise ValueError("checkpoint model keys must not start with 'module.'; "
                         "save ddp.module.state_dict()")
    cfg = payload["config"]
    model = TinyMLP(int(cfg["in_features"]), int(cfg["hidden"]), int(cfg["out_features"]))
    model.load_state_dict(state, strict=True)
    return payload, model

def run_ddp_training(config: DDPConfig,
                     output_dir: str | Path | None = None) -> dict[str, Any]:
    if output_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            return run_ddp_training(config, tmp)
    out = Path(output_dir)
    results = _spawn(train_worker, config, out)
    payload, loaded_model = load_checkpoint(out / CHECKPOINT_FILENAME, config)
    dataset = RegressionDataset(config.n_samples, config.in_features, config.seed)
    with torch.inference_mode():
        probe_output = loaded_model(dataset.x[:2]).detach().tolist()
    probe_diff = max(abs(a - b) for row_a, row_b in zip(results[0]["probe_output"], probe_output)
                     for a, b in zip(row_a, row_b))
    return {
        "config": config.to_dict(), "rank_results": results,
        "sync_max_diff": max(r["sync_max_diff"] for r in results),
        "init_weight_sync_max_diff": max(r["init_weight_sync_max_diff"] for r in results),
        "checkpoint": {
            "exists": (out / CHECKPOINT_FILENAME).exists(),
            "checkpoint_files": sorted(p.name for p in out.glob("rank0_checkpoint*")),
            "saved_by_rank": payload["saved_by_rank"], "epoch": payload["epoch"],
            "model_keys": sorted(payload["model"]),
            "optimizer_has_state": "state" in payload["optimizer"],
            "probe_max_abs_diff": probe_diff, "weights_only_load_ok": True},
        "profile_events": results[0]["profile_events"]}

def main() -> None:
    torch.set_num_threads(1)
    config = DDPConfig()
    print(f"environment: python={platform.python_version()} torch={torch.__version__} "
          f"cuda={torch.cuda.is_available()} gloo={dist.is_gloo_available()} "
          f"nccl={dist.is_nccl_available()} mpi={dist.is_mpi_available()} "
          f"threads={torch.get_num_threads()} platform={platform.platform()}")
    print(f"config: world={config.world_size} epochs={config.epochs} "
          f"n_samples={config.n_samples} per_rank_batch={config.batch_size} "
          f"global_batch={config.world_size * config.batch_size} seed={config.seed}")
    contract = run_gradient_contract(config)
    print(f"gradient contract: shard_sizes={contract['shard_sizes']} "
          f"local_losses={[round(x, 8) for x in contract['local_losses']]} "
          f"full_batch_loss={contract['full_batch_loss']:.10f} "
          f"loss_mean_diff={contract['loss_mean_diff']:.3e}")
    print("  per_param_max_diff="
          f"{ {k: round(v, 10) for k, v in contract['per_param_max_diff'].items()} }")
    print(f"  max_abs_diff={contract['max_abs_diff']:.3e} "
          f"weight_sync_max_diff={contract['weight_sync_max_diff']:.3e} "
          f"grad_sync_max_diff={contract['grad_sync_max_diff']:.3e}")
    training = run_ddp_training(config)
    for r in training["rank_results"]:
        print(f"rank{r['rank']}: epoch_losses={[round(x, 8) for x in r['epoch_losses']]} "
              f"steps={r['total_steps']} sync_max_diff={r['sync_max_diff']:.3e} "
              f"elapsed_ms_with_profiler={r['elapsed_ms_with_profiler']:.2f}")
    ckpt = training["checkpoint"]
    print(f"weight sync: max_abs_diff={training['sync_max_diff']:.3e} "
          f"init_sync_max_diff={training['init_weight_sync_max_diff']:.3e}")
    print(f"checkpoint: saved_by_rank={ckpt['saved_by_rank']} epoch={ckpt['epoch']} "
          f"files={ckpt['checkpoint_files']} model_keys={ckpt['model_keys']} "
          f"optimizer_has_state={ckpt['optimizer_has_state']} "
          f"weights_only_load_ok={ckpt['weights_only_load_ok']} "
          f"probe_max_abs_diff={ckpt['probe_max_abs_diff']:.3e}")
    for key, event in sorted(training["profile_events"].items()):
        print(f"profile(rank0): {key} count={event['count']} "
              f"self_cpu_us={event['self_cpu_time_total_us']:.2f}")
    print("after_spawn: is_initialized=", dist.is_initialized())

if __name__ == "__main__":
    main()
```

**解答说明**：

- `_spawn` 每次清掉旧 `init` 文件并交给新的 `file://` 路径，避免复用上一次 rendezvous 状态；`mp.spawn(..., join=True)` 等所有 rank 退出，正常路径下父进程 `dist.is_initialized()` 始终为 `False`。
- `gradient_worker` 故意让每个 rank 用 `config.seed + rank` 初始化，并在 DDP 构造前后分别记录参数和与同步差；DDP 构造时的参数广播使 `pre_ddp_param_sums` 不同而 `init_weight_sync_max_diff == 0.0`。它把整份 shard 作为一个 local batch，公式才直接对应 full-batch；若用 `batch_size=4` 的多个 batch 累加，需要把每个 micro-batch 的 loss 除以本地 batch 数，否则梯度会被放大。
- `run_gradient_contract` 不启动进程组就能复现 sampler 在 epoch 0 的索引，所以 9 样本补齐场景的参考是“按采样索引拼出的 10 样本多重集”，而不是原始 9 个样本。
- `train_worker` 在每个 epoch 调 `sampler.set_epoch(epoch)`，并用 `_gathered_max_diff` 在训练前后各检查一次参数同步；profiler 由所有 rank 一起跑，但只有 rank0 提取事件摘要。`find_unused_parameters` 的报错与成功路径在配套测试里用独立的 `UnusedBranch` 验证。
- rank0 保存的是 `model.state_dict()` 与 `optimizer.state_dict()`，由 `load_checkpoint` 以 `weights_only=True` 读取；后者还验证版本、`saved_by_rank`、配置一致性和 `module.` 前缀，再用固定探针输入对拍输出。这样既验证了文件可读，也验证了它确实是训练结束时的 rank0 权重。
- 配套 `practice_e_tests.py` 共 29 个测试，覆盖配置/数据非法输入、sampler 整除与补齐、`drop_last`、`set_epoch`、world size 1/2 梯度契约、不同 per-rank batch、unused 参数报错与开关、训练后权重同步、rank0 checkpoint 校验与损坏 payload、原子替换不残留临时文件。

</details>

## 测试用例

运行测试：

```bash
.scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_e_tests.py -q
```

本机实测输出（耗时随负载波动）：

```text
.............................                                            [100%]
29 passed in 18.06s
```

| 输入 / 场景 | 预期输出或行为 | 说明 |
|---|---|---|
| 默认配置，world=2，16 样本，每 rank batch 4 | 每 rank 8 样本、2 epoch 共 4 步；梯度差 `2.384e-07`；同步差 `0.0` | 正常路径 |
| world=1，8 样本，batch 8 | `shard_sizes=[8]`；梯度差与 loss 差均为 `0.0` | 单 rank 边界 |
| 16 样本 / 2 rank，`drop_last=False` | sampler 输出 8+8，恰好覆盖 0..15 一次 | 整除分片 |
| 9 样本 / 2 rank，`drop_last=False` | 5+5，共 10 个索引，复制 1 个样本；DDP 梯度匹配补齐参考（差 `5.96e-08`），与 unique-9 参考相差 `0.3028` | 补齐边界：最容易把 oracle 写错 |
| 9 样本 / 2 rank，`drop_last=True` | 4+4，共 8 个唯一样本，1 个被丢弃 | 丢样本边界 |
| 同一 epoch 重复调用 `set_epoch` | 采样顺序完全相同；换成下一个 epoch 顺序变化 | 可复现性 |
| 每 rank batch=8，16 样本，1 epoch | 每 rank 仅 1 步；`allreduce` 计数 1；同步差 `0.0` | 不同 batch 大小 |
| `world_size=0`、`batch_size=0`、`lr<=0`/`nan`/`inf` | 构造 `DDPConfig` 时抛 `ValueError` | 非法配置 |
| `drop_last=True` 且每 rank 无完整 batch | 构造 `DDPConfig` 时抛 `ValueError` | 非法组合 |
| `RegressionDataset(0, ...)` 或越界索引 | 构造抛 `ValueError`；越界索引抛 `IndexError` | 数据边界 |
| 模型含未使用层，`find_unused_parameters=False` | 第一次 backward 完成，第二次弹 `RuntimeError: Expected to have finished reduction...` | DDP 契约：unused 参数 |
| 同上，`find_unused_parameters=True` | 两轮完成；`unused.weight/bias.grad is None`，其余参数有梯度 | unused 参数开关 |
| 训练结束后检查各 rank 参数 | `init_sync_max_diff=0.0`、`sync_max_diff=0.0`（不同初始化种子也被广播拉齐） | rank 间权重同步 |
| 训练后 rank0 checkpoint | 只存在 `rank0_checkpoint.pt`；`saved_by_rank=0`；键无 `module.` 前缀；`optimizer` 含 `state`；`weights_only=True` 成功装载；探针输出差 `0.0` | rank0 checkpoint 验收 |
| 检查 checkpoint 的 payload | 非 dict、缺字段、`format_version=999`、`saved_by_rank=1`、config 不匹配、空模型、带 `module.` 前缀 | 均抛 `ValueError`；错误形状抛 `RuntimeError` |
| profiler 事件摘要 | `DistributedDataParallel.forward count=4`、`c10d::allreduce_ count=4`、`c10d::broadcast_ count>=1`；self CPU 为正 | 诊断计数，不作绝对性能结论 |
| 存在陈旧 `init` 文件时重新运行 | `_spawn` 删除旧文件后成功建立进程组；`after_spawn: is_initialized=False` | rendezvous 清理与退出 |
| `save_checkpoint_atomic` 连续写两次 | 覆盖目标文件，目录中无 `*.tmp` 残留 | 原子写入 |

## 延伸挑战（加分）

1. **`no_sync()` 梯度累积**：在一个 epoch 内把每 rank 的 8 个样本切成 4 个 micro-batch，用 `ddp.no_sync()` 抑制前 3 次 all-reduce，只在最后一次同步；loss 除以累积步数后再 backward。比较其梯度与直接对 8 个样本做一次 mean loss 的 DDP 梯度，确认 `allreduce` 计数降到 1。
2. **world size 3 与非整除**：把 `n_samples` 调成 10，用 3 个进程运行，验证 `DistributedSampler` 补齐到 4+4+4（复制 2 个样本）后的 full-batch 等价关系；观察 `dist.all_gather` 在任意 world size 下的参数差异仍为 0。
3. **改用 `torchrun` 启动（`guided` / 本机可试）**：把 `mp.spawn` 换成 `torchrun --standalone --nproc_per_node=2 --master_port=<free>`，用 `env://` 与 `RANK`/`WORLD_SIZE`/`LOCAL_RANK` 初始化进程组；对照 jobs、进程退出与 `OMP_NUM_THREADS` 的默认行为，记录 `torchrun` 与 `mp.spawn` 的差异。
4. **profiler 深入**：在固定 shape、线程数、warmup 与多轮条件下比较 `c10d::allreduce_` 与计算时间，导出 Chrome trace（`prof.export_chrome_trace`）和 `key_averages().table()`；试试 `schedule` 只采一轮，解释为什么不能把单次 `elapsed_ms` 当性能结论。
5. **完整恢复训练**：把 checkpoint 中的 `optimizer`、`sampler` 的 epoch 和 `torch.get_rng_state()` 一起保存；从 epoch 1 恢复后验证最终权重与不中断训练逐位一致，并补一个加载时配置不匹配的失败测试。
6. **NCCL/多卡（`guided`）**：如果换到 GPU 机器，把 backend 改为 `nccl`、`device_ids=[local_rank]`、模型 `.to(local_rank)`；本机无 GPU，未实测，按 [PyTorch Notes — DDP](https://pytorch.org/docs/2.16/notes/ddp.html) 与 Ch 24 的 NCCL 注意项核对。

## 延伸阅读

- **[Distributed communication package — torch.distributed（PyTorch 2.16）](https://pytorch.org/docs/2.16/distributed.html)**：读 `Backends`、`Initialization`、`Collective functions` 与调试小节；核对 Gloo/NCCL/MPI、`file://`/`tcp://`/`env://`、`all_gather`/`all_reduce`/`barrier` 与 timeout 语义。
- **[Distributed Data Parallel — Notes（PyTorch 2.16）](https://pytorch.org/docs/2.16/notes/ddp.html)**：读 `Internal Design`、`Implementation`、`ProcessGroup`；理解 bucket 组织梯度、backward 中触发 all-reduce、构造时广播参数，以及为什么同步不在 `optimizer.step()`。
- **[torch.nn.parallel.DistributedDataParallel — API（PyTorch 2.16）](https://pytorch.org/docs/2.16/generated/torch.nn.parallel.DistributedDataParallel.html)**：重点看 `find_unused_parameters`、`bucket_cap_mb`、`gradient_as_bucket_view`、`static_graph`、`forward_sync_buffers`；解释本练习的 unused 参数行为与后续性能开关。
- **[torch.utils.data — PyTorch 2.16（DistributedSampler）](https://pytorch.org/docs/2.16/data.html)**：读 `__init__`、`set_epoch` 与迭代说明；核对 `num_replicas`、`rank`、`shuffle`、`seed`、`drop_last` 的精确行为及 9 样本补齐测试。
- **[torch.profiler — PyTorch 2.16](https://pytorch.org/docs/2.16/profiler.html)**：读 `torch.profiler.profile`、`ProfilerActivity`、`key_averages()`、`export_chrome_trace()` 与 `schedule`；学习多轮采样、self vs total CPU time 和 trace 导出。
- **[PyTorch Distributed: Experiences on Accelerating Data Parallel Training](https://arxiv.org/abs/2006.15704)**（Li et al., VLDB 2020）：读 DDP 算法、gradient bucketing、all-reduce 与反向传播重叠；理解生产实现为什么需要 bucket、分层 all-reduce 和通信重叠。
- **[torchrun (Elastic Launch) — PyTorch 2.16](https://pytorch.org/docs/2.16/distributed/elastic/run.html)**：读 `Usage`、`Environment Variables` 与单机多 worker 示例；延伸挑战 3 把 `mp.spawn` 换成 `torchrun` 时需要 `RANK`/`WORLD_SIZE`/`LOCAL_RANK` 与 rendezvous 参数。

## 自我检核

- [ ] 能写出 DDP 单步的梯度等式，并说明 loss 用 `sum`、各 rank batch 大小不同、sampler 补齐复制样本时，等式分别怎样失效。
- [ ] 不看代码，能解释为什么 9 样本 / 2 rank 的 DDP 梯度匹配 10 样本多重集而不是原始 9 样本，以及测试如何证明两者不同。
- [ ] 能说清 `model.state_dict()` 与 `ddp.state_dict()` 的键名差异，以及为什么 rank0 checkpoint 要同时校验 `format_version`、`saved_by_rank` 与配置。
- [ ] 能解释 DDP 构造时的参数广播与 backward 时的 all-reduce 各自同步什么；为什么初始化时故意用不同种子仍能得到一致参数。
- [ ] 能说出至少三个会造成分布式挂起或错误结论的原因（collective 顺序、固定端口/旧 init 文件、只在 rank0 跑 profiler/collective），并给出对应修复。
- [ ] 能说明 `c10d::allreduce_` 的调用次数为什么应等于 backward 步数，以及为什么不能拿 profiler 的单次微秒数下性能结论。
- [ ] 能设计一个 `no_sync()` 梯度累积实验，并预测 `allreduce` 次数与 loss 缩放方式。

DDP 的同步与数值契约验证完，下一步把训练好的模型从 Python 训练路径交给导出与推理运行时：`torch.export`、ONNX 与互操作边界。

→ [Ch 27 模型导出与互操作](./27-model-export-and-interop.md)
