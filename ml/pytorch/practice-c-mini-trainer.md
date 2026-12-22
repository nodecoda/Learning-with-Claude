# 练习 C — 端到端 mini 训练器

> **目标**：把 Ch 12–18 拼成一条可暂停、可恢复、可复现的小型训练流水线：自定义 Dataset/collate、MLP、optimizer + scheduler、梯度累积与裁剪、完整 checkpoint/resume、验证集评估和诊断报告。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（`.scratch/pytorch-env`，Linux x86_64，无 GPU），pytest 9.2.0。所有实验固定单线程、确定性算法与固定种子；不需要 NumPy、scikit-learn 或额外包。

## 背景与动机

真实训练不是一次 `model.fit()`：实验会被抢占，超参会调很多轮，验证指标可能先好后坏，NaN 往往在几百步后才出现。你需要的是一个**能信任的训练器**——给定同样输入能复现，暂停后能从断点继续，指标变差时知道看什么。

这个练习把前面各章拆开的部分放进同一个循环：Ch 12 的 `nn.Module`/`state_dict`、Ch 15 的 Dataset/DataLoader/collate、Ch 16 的 loss/optimizer/scheduler、Ch 17 的梯度累积/裁剪与 train/eval 切换、Ch 18 的完整 checkpoint 与诊断。数据是合成的，但代码结构就是一个小型训练服务的骨架：配置、数据、模型、优化器、训练循环、checkpoint、评估、诊断报告和自动化测试。

验收的核心不是「loss 降到多低」，而是：**连续训练和中断恢复是否走到完全相同的参数与历史**，以及你能否解释每一步状态为什么需要保存、边界情况为什么不能被忽略。

## 任务规格

**实现文件**：

- 训练器与可运行入口：`ml/pytorch/code/practice_c_mini_trainer.py`
- 测试集：`ml/pytorch/code/practice_c_tests.py`

**配置与数据**：

- `TrainerConfig` 至少包含：`seed=2026`、`n_train=96`、`n_val=32`、`in_features=6`、`num_classes=3`、`hidden=24`、`batch_size=12`、`epochs=8`、`lr=0.12`、`momentum=0.9`、`grad_accum_steps=2`、`max_grad_norm=1.0`、`scheduler_step_size=1`、`scheduler_gamma=0.8`、`drop_last=False`。
- 合成数据用 `torch.Generator().manual_seed(seed + 1)` 生成 3 个类别中心与噪声：`features = centers[labels] + 0.35 * noise`（0.35 让类簇可分但仍有重叠）；按 `n_train` / `n_val` 切分。切分后 label 对齐，训练集和验证集不能共享样本。96/32 的样本量与 8 个 epoch 是 CPU 上几秒内可验证的教学规模，不是性能基准。
- `SyntheticDataset` 返回 `(features[i], labels[i])`，支持负索引并拒绝越界；`collate_batch` 用 `torch.stack` 拼成 batch，空 batch 抛 `ValueError`。
- 模型用一个小 MLP：`Linear(in_features, hidden) -> ReLU -> Dropout(0.1) -> Linear(hidden, num_classes)`。Dropout 让 RNG 状态成为 checkpoint 的必要部分。

**训练语义**：

- 优化器用 `SGD(lr, momentum)`，scheduler 用 `StepLR`，每 epoch 结束调用一次 `scheduler.step()`；checkpoint 里保存 scheduler 的状态，恢复后不能重复 step 已完成的 epoch。
- 梯度累积：每个 micro-batch 的 loss 除以当前累积窗口的 batch 数后 `backward()`；窗口满或到达 epoch 最后一个 batch 时，调用 `torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)`，再 `optimizer.step()` 与 `optimizer.zero_grad(set_to_none=True)`。最后一个窗口可能不足 `grad_accum_steps`，分母必须用实际窗口大小。
- DataLoader 的 shuffle 使用 `Generator().manual_seed(seed + 1000 + 10 * epoch)` 派生，保证 `epoch` 编号恢复后数据顺序一致；`num_workers=0`，让精确恢复不被 worker 进程的独立 RNG 与预取状态干扰。
- 验证：`model.eval()` + `torch.inference_mode()`，DataLoader 不 shuffle、不 drop；统计加权平均 loss 和 accuracy，结束后恢复调用前的 `model.training`。

**checkpoint 与报告**：

- checkpoint 必须包含：`format_version`、`config`、`epoch`、`global_step`、`model`、`optimizer`、`scheduler`、`rng_state`（`torch.get_rng_state()`）。
- 保存用同目录临时文件 + `flush()` + `fsync()` + `os.replace()`；加载显式使用 `map_location="cpu"` 和 `weights_only=True`；加载时校验顶层类型、必需字段、`format_version` 与 `config` 一致性。
- 每个 epoch 输出：`train_loss`、`val_loss`、`val_acc`、`grad_norm(mean/max)`、`lr`、`optimizer_steps`。主程序还要比较：连续运行 vs 第 4 个 epoch 后恢复、同 seed 重跑。

**验收标准**：

1. 8 个 epoch 后训练 loss 明显下降（实测 `0.999882 -> 0.317495`），最终验证准确率 `>= 0.75`（实测 `0.875`）。
2. 第 4 个 epoch 后保存完整 checkpoint，换新 `MiniTrainer` 恢复再训练到 8：最终参数逐位相等（最大参数差 `0.0`），完整 epoch 历史相等。
3. 同 seed 重跑两次：参数与历史相等。
4. `pytest` 全部通过（27 个测试），覆盖单样本、最后一个不足的累积窗口、奇数 batch、`drop_last`、空数据集、空验证集、空 batch、非法配置、损坏与配置不匹配的 checkpoint。
5. 不使用 `torch.save(model)` 保存整个对象，也不通过 `weights_only=False` 加载不可信内容；checkpoint 只包含张量与基础 Python 容器。

## 期望输出范例

运行训练器：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/practice_c_mini_trainer.py
```

本机实测输出（`torch 2.16.0+cpu`，单线程，固定 seed；耗时随机器负载变化）：

```text
config: TrainerConfig(seed=2026, n_train=96, n_val=32, in_features=6, num_classes=3, hidden=24, batch_size=12, epochs=8, lr=0.12, momentum=0.9, grad_accum_steps=2, max_grad_norm=1.0, scheduler_step_size=1, scheduler_gamma=0.8, drop_last=False)
epoch=0 train_loss=0.999882 val_loss=0.847472 val_acc=0.500 grad_norm(mean/max)=0.742/1.016 lr=0.1200 opt_steps=4
epoch=1 train_loss=0.712720 val_loss=0.800360 val_acc=0.594 grad_norm(mean/max)=0.400/0.453 lr=0.0960 opt_steps=4
epoch=2 train_loss=0.607387 val_loss=0.684082 val_acc=0.594 grad_norm(mean/max)=0.360/0.410 lr=0.0768 opt_steps=4
epoch=3 train_loss=0.491742 val_loss=0.558307 val_acc=0.625 grad_norm(mean/max)=0.276/0.353 lr=0.0614 opt_steps=4
epoch=4 train_loss=0.403964 val_loss=0.464861 val_acc=0.781 grad_norm(mean/max)=0.231/0.270 lr=0.0492 opt_steps=4
epoch=5 train_loss=0.364262 val_loss=0.411728 val_acc=0.781 grad_norm(mean/max)=0.231/0.269 lr=0.0393 opt_steps=4
epoch=6 train_loss=0.323139 val_loss=0.380606 val_acc=0.875 grad_norm(mean/max)=0.236/0.347 lr=0.0315 opt_steps=4
epoch=7 train_loss=0.317495 val_loss=0.363376 val_acc=0.875 grad_norm(mean/max)=0.315/0.428 lr=0.0252 opt_steps=4
train_loss_change: 0.999882 -> 0.317495
final_val_acc: 0.875
resume_parameters_equal: True
resume_max_param_diff: 0.0
resume_history_equal: True
fixed_seed_rerun_parameters_equal: True
fixed_seed_rerun_history_equal: True
```

边界与非法输入实测（来自 `practice_c_tests.py` 调用的相同实现）：

```text
collate_batch([]) -> ValueError: cannot collate an empty batch
TrainerConfig(batch_size=0) -> ValueError: batch_size must be positive
fit empty train -> ValueError: training DataLoader produced no batches
fit empty val -> ValueError: validation DataLoader produced no batches
```

## 如果你卡住了

1. **先画状态，不要先写 `torch.save`**：列出模型、优化器、scheduler、epoch/step、RNG 和 config 各自来自哪里、缺失后哪个量会变。对照 `state_dict()` 的键和 Ch 18 的 checkpoint 表，缺一项就补一项。
2. **Resume 对不上时，按时间顺序查四件事**：恢复的 `epoch` 是不是下一个要训练的 epoch；scheduler 是否在恢复后又对已完成 epoch 调用了 `step()`；训练 DataLoader 的 shuffle 是否由 `seed + epoch` 决定；全局 `rng_state` 是否在模型构造之后才恢复（模型构造本身会消耗 RNG）。
3. **梯度累积的边界在最后一个窗口**：如果 `len(loader)` 不是 `grad_accum_steps` 的整数倍，最后一个窗口的 loss 分母不能继续用固定的 `grad_accum_steps`。先用 `window_len = min(accum, num_batches - window_start)` 算实际窗口大小，再决定何时 `optimizer.step()`。
4. **验证模式要和训练模式成对**：`evaluate` 保存 `was_training = model.training`，用 `try/finally` 确保异常时也能恢复。验证循环放进 `torch.inference_mode()`，不要用训练集上的 `model` 直接算完就走。
5. **先做 bitwise 对照，再谈优化**：固定 `torch.set_num_threads(1)`、`torch.use_deterministic_algorithms(True)`、固定 seed、`num_workers=0`。如果 resume 仍不等，先打印各 state_dict 的键和 `torch.equal`，不要先改学习率。

## 实作步骤建议

### Step 1：配置、合成数据、Dataset 与 collate

写出 `TrainerConfig` 的字段校验、`SyntheticDataset`、`collate_batch` 和 `make_synthetic_data`。产物：能打印训练/验证切分的 shape、label 范围，空 batch 抛 `ValueError`。

### Step 2：模型、优化器与带累积的训练 epoch

实现 `SmallMLP`、SGD + StepLR、`train_epoch`。产物：每个 epoch 返回 `train_loss`、`grad_norm_mean/max`、`optimizer_steps`、`samples`、`batches`、`lr`；先用一个小 batch 检查 loss 能下降。

### Step 3：验证集评估

实现 `evaluate`：`model.eval()`、不放回采样、`inference_mode()`、按样本数加权 loss 和 accuracy。产物：评估返回 `val_loss`、`val_acc`、`val_samples`，并恢复训练模式。

### Step 4：完整 checkpoint 与精确续跑

实现 `state_dict`/`load_state_dict`、原子 `save_checkpoint`、`load_checkpoint`。先跑完整 8 epoch，再在第 4 epoch 后保存、换新 trainer 加载、跑剩余 4 epoch。产物：最终参数和 epoch 历史逐位相等。

### Step 5：诊断报告与 pytest 边界

把连续/恢复比较、固定 seed 重跑、边界和非法输入写进 `practice_c_tests.py`，再让主程序输出完整报告。产物：`pytest` 全绿，且你能解释每条测试保护的契约。

## 完整参考解答

**先自己写一遍再看！** 参考实现位于 `ml/pytorch/code/practice_c_mini_trainer.py`，测试位于 `ml/pytorch/code/practice_c_tests.py`。

<details>
<summary>点开参考实作（完整可运行）</summary>

```python
"""Practice C: an end-to-end, resumable mini classification trainer.

Run from the repository root:

    .scratch/pytorch-env/bin/python ml/pytorch/code/practice_c_mini_trainer.py
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class TrainerConfig:
    seed: int = 2026
    n_train: int = 96
    n_val: int = 32
    in_features: int = 6
    num_classes: int = 3
    hidden: int = 24
    batch_size: int = 12
    epochs: int = 8
    lr: float = 0.12
    momentum: float = 0.9
    grad_accum_steps: int = 2
    max_grad_norm: float = 1.0
    scheduler_step_size: int = 1
    scheduler_gamma: float = 0.8
    drop_last: bool = False

    def __post_init__(self) -> None:
        if self.n_train < 0 or self.n_val < 0:
            raise ValueError("n_train and n_val must be non-negative")
        if self.in_features <= 0 or self.hidden <= 0 or self.num_classes < 2:
            raise ValueError("invalid model dimensions")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.epochs < 0:
            raise ValueError("epochs must be non-negative")
        if self.lr <= 0 or self.momentum < 0:
            raise ValueError("lr must be positive and momentum non-negative")
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be positive")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if self.scheduler_step_size <= 0 or self.scheduler_gamma <= 0:
            raise ValueError("invalid scheduler settings")


class SyntheticDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        if features.ndim != 2 or labels.ndim != 1:
            raise ValueError("features must be 2D and labels must be 1D")
        if len(features) != len(labels):
            raise ValueError("features and labels must have equal length")
        self.features = features
        self.labels = labels

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return self.features[index], self.labels[index]


def collate_batch(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    if not batch:
        raise ValueError("cannot collate an empty batch")
    features, labels = zip(*batch)
    return torch.stack(list(features), dim=0), torch.stack(list(labels), dim=0)


def make_synthetic_data(
    config: TrainerConfig,
) -> tuple[SyntheticDataset, SyntheticDataset]:
    generator = torch.Generator().manual_seed(config.seed + 1)
    total = config.n_train + config.n_val
    centers = torch.randn(config.num_classes, config.in_features, generator=generator)
    labels = torch.randint(0, config.num_classes, (total,), generator=generator)
    noise = torch.randn(total, config.in_features, generator=generator)
    features = centers[labels] + 0.35 * noise
    train_ds = SyntheticDataset(
        features[: config.n_train].clone(), labels[: config.n_train].clone()
    )
    val_ds = SyntheticDataset(
        features[config.n_train :].clone(), labels[config.n_train :].clone()
    )
    return train_ds, val_ds


class SmallMLP(nn.Module):
    def __init__(self, in_features: int, hidden: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def configure_reproducibility(seed: int) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.deterministic = True
    torch.manual_seed(seed)


class MiniTrainer:
    def __init__(self, config: TrainerConfig) -> None:
        self.config = config
        configure_reproducibility(config.seed)
        self.train_ds, self.val_ds = make_synthetic_data(config)
        self.model = SmallMLP(config.in_features, config.hidden, config.num_classes)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=config.lr, momentum=config.momentum
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=config.scheduler_step_size,
            gamma=config.scheduler_gamma,
        )
        self.epoch = 0
        self.global_step = 0

    def _train_loader(self, epoch: int) -> DataLoader:
        if len(self.train_ds) == 0:
            raise ValueError("training DataLoader produced no batches")
        generator = torch.Generator().manual_seed(self.config.seed + 1000 + 10 * epoch)
        return DataLoader(
            self.train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=self.config.drop_last,
            collate_fn=collate_batch,
            num_workers=0,
            generator=generator,
        )

    def train_epoch(self, epoch: int) -> dict[str, float | int]:
        self.model.train()
        loader = self._train_loader(epoch)
        num_batches = len(loader)
        if num_batches == 0:
            raise ValueError("training DataLoader produced no batches")

        accum = self.config.grad_accum_steps
        pending = 0
        total_loss = 0.0
        total_samples = 0
        grad_norms: list[float] = []
        self.optimizer.zero_grad(set_to_none=True)
        lr_used = float(self.optimizer.param_groups[0]["lr"])

        for batch_index, (xb, yb) in enumerate(loader):
            logits = self.model(xb)
            loss = F.cross_entropy(logits, yb)
            window_start = (batch_index // accum) * accum
            window_len = min(accum, num_batches - window_start)
            (loss / window_len).backward()

            total_loss += loss.item() * len(yb)
            total_samples += len(yb)
            pending += 1

            if pending == window_len:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.max_grad_norm
                    )
                )
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                grad_norms.append(grad_norm)
                self.global_step += 1
                pending = 0

        self.scheduler.step()
        return {
            "train_loss": total_loss / total_samples,
            "grad_norm_mean": sum(grad_norms) / len(grad_norms),
            "grad_norm_max": max(grad_norms),
            "lr": lr_used,
            "optimizer_steps": len(grad_norms),
            "samples": total_samples,
            "batches": num_batches,
        }

    def evaluate(self) -> dict[str, float | int]:
        was_training = self.model.training
        loader = DataLoader(
            self.val_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_batch,
            num_workers=0,
        )
        if len(loader) == 0:
            raise ValueError("validation DataLoader produced no batches")

        total_loss = 0.0
        correct = 0
        total_samples = 0
        self.model.eval()
        try:
            with torch.inference_mode():
                for xb, yb in loader:
                    logits = self.model(xb)
                    loss = F.cross_entropy(logits, yb)
                    total_loss += loss.item() * len(yb)
                    correct += int((logits.argmax(dim=1) == yb).sum().item())
                    total_samples += len(yb)
        finally:
            self.model.train(was_training)
        return {
            "val_loss": total_loss / total_samples,
            "val_acc": correct / total_samples,
            "val_samples": total_samples,
        }

    def state_dict(self) -> dict:
        return {
            "format_version": 1,
            "config": asdict(self.config),
            "epoch": self.epoch,
            "global_step": self.global_step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "rng_state": torch.get_rng_state(),
        }

    def load_state_dict(self, checkpoint: dict) -> None:
        if not isinstance(checkpoint, dict):
            raise ValueError("checkpoint must be a dict")
        required = {
            "format_version",
            "config",
            "epoch",
            "global_step",
            "model",
            "optimizer",
            "scheduler",
            "rng_state",
        }
        missing = required - set(checkpoint)
        if missing:
            raise ValueError(f"checkpoint missing keys: {sorted(missing)}")
        if checkpoint["format_version"] != 1:
            raise ValueError("unsupported checkpoint format_version")
        if checkpoint["config"] != asdict(self.config):
            raise ValueError("checkpoint config does not match current config")
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        torch.set_rng_state(checkpoint["rng_state"])
        self.epoch = int(checkpoint["epoch"])
        self.global_step = int(checkpoint["global_step"])

    def save_checkpoint(self, path: str | os.PathLike[str]) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"{destination.name}.tmp.{os.getpid()}")
        try:
            with temporary.open("wb") as handle:
                torch.save(self.state_dict(), handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    def fit(
        self, epochs: int | None = None, checkpoint: str | os.PathLike[str] | None = None
    ) -> list[dict[str, float | int]]:
        target_epochs = self.config.epochs if epochs is None else epochs
        if target_epochs < self.epoch:
            raise ValueError("target epochs must be >= current epoch")
        history: list[dict[str, float | int]] = []
        for epoch in range(self.epoch, target_epochs):
            entry: dict[str, float | int] = {"epoch": epoch}
            entry.update(self.train_epoch(epoch))
            self.epoch = epoch + 1
            entry.update(self.evaluate())
            history.append(entry)
            if checkpoint is not None:
                self.save_checkpoint(checkpoint)
        return history


def load_checkpoint(path: str | os.PathLike[str]) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def run_continuous(
    config: TrainerConfig, checkpoint: str | os.PathLike[str] | None = None
) -> tuple[MiniTrainer, list[dict[str, float | int]]]:
    trainer = MiniTrainer(config)
    history = trainer.fit(epochs=config.epochs, checkpoint=checkpoint)
    return trainer, history


def run_split_resume(
    config: TrainerConfig, split_epoch: int, checkpoint: str | os.PathLike[str]
) -> tuple[MiniTrainer, list[dict[str, float | int]]]:
    first = MiniTrainer(config)
    first_history = first.fit(epochs=split_epoch, checkpoint=checkpoint)

    resumed = MiniTrainer(config)
    resumed.load_state_dict(load_checkpoint(checkpoint))
    second_history = resumed.fit(epochs=config.epochs)
    return resumed, first_history + second_history


def max_parameter_diff(left: nn.Module, right: nn.Module) -> float:
    left_state = left.state_dict()
    right_state = right.state_dict()
    return max(
        (left_state[key] - right_state[key]).abs().max().item() for key in left_state
    )


def parameters_equal(left: nn.Module, right: nn.Module) -> bool:
    left_state = left.state_dict()
    right_state = right.state_dict()
    return all(torch.equal(left_state[key], right_state[key]) for key in left_state)


def print_history(history: list[dict[str, float | int]]) -> None:
    for row in history:
        print(
            f"epoch={row['epoch']} train_loss={row['train_loss']:.6f} "
            f"val_loss={row['val_loss']:.6f} val_acc={row['val_acc']:.3f} "
            f"grad_norm(mean/max)={row['grad_norm_mean']:.3f}/{row['grad_norm_max']:.3f} "
            f"lr={row['lr']:.4f} opt_steps={row['optimizer_steps']}"
        )


def main() -> None:
    config = TrainerConfig()
    checkpoint_path = Path(".scratch/practice_c_checkpoint.pt")

    continuous, full_history = run_continuous(config, checkpoint=checkpoint_path)
    resumed, resumed_history = run_split_resume(config, config.epochs // 2, checkpoint_path)
    replica, replica_history = run_continuous(config)

    first_loss = full_history[0]["train_loss"]
    last_loss = full_history[-1]["train_loss"]
    print("config:", config)
    print_history(full_history)
    print(f"train_loss_change: {first_loss:.6f} -> {last_loss:.6f}")
    print(f"final_val_acc: {full_history[-1]['val_acc']:.3f}")
    print("resume_parameters_equal:", parameters_equal(continuous.model, resumed.model))
    print("resume_max_param_diff:", max_parameter_diff(continuous.model, resumed.model))
    print("resume_history_equal:", full_history == resumed_history)
    print("fixed_seed_rerun_parameters_equal:", parameters_equal(continuous.model, replica.model))
    print("fixed_seed_rerun_history_equal:", full_history == replica_history)
    checkpoint_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
```

**解答说明**：

- `make_synthetic_data` 只用局部 `torch.Generator`，不消耗全局 RNG；模型初始化与 Dropout 才使用全局 RNG，所以恢复 `model` 之后还要在正确时点恢复 `rng_state`。
- `train_epoch` 从 `len(loader)` 反推当前累积窗口长度：满窗口用 `grad_accum_steps`，最后一个窗口用实际剩余 batch 数；每次窗口结束调用 `clip_grad_norm_` 并记录裁剪前总范数，随后 `step()` 和 `zero_grad(set_to_none=True)`。
- `state_dict` 保存训练协议而不是整个对象；`load_state_dict` 检查字段、格式版本和配置；`save_checkpoint` 先写临时文件并 `fsync` 再 `os.replace`。
- `evaluate` 在 `model.eval()` 与 `torch.inference_mode()` 内计算，结束后恢复原来的 `training` 状态；测试包含 `evaluate` 不改训练模式、不留下梯度。
- 配套 `practice_c_tests.py` 有 27 个测试，覆盖正常训练、恢复一致、固定 seed、单样本、不足累积窗口、奇数 batch、`drop_last`、空数据集、空 batch、非法配置和损坏 checkpoint。

</details>

## 测试用例

| 输入 | 预期输出 | 说明 |
|---|---|---|
| 默认 `TrainerConfig()` 训练 8 epoch | 训练 loss 从约 `1.0` 降到约 `0.32`；最终 val_acc 约 `0.875` | 正常路径；数值随机器/版本可能有末位差异，趋势应一致 |
| 连续 8 epoch vs 第 4 epoch 后完整恢复 | 最终参数逐位相等，`resume_max_param_diff=0.0`，完整历史相等 | 验证 model/optimizer/scheduler/epoch/step/RNG/config 一起恢复 |
| 同 seed 独立运行两次 | 参数与历史相等 | 固定 seed 可复现；依赖单线程与确定性设置 |
| `n_train=1, n_val=1, batch_size=8, grad_accum_steps=4` | 每 epoch 1 个 batch、1 次 optimizer step、1 个验证样本；无残留梯度 | 单样本与最后一个不足窗口 |
| `n_train=5, batch_size=3, drop_last=True/False` | `True`：1 batch/3 samples；`False`：2 batches/5 samples | `drop_last` 边界 |
| `n_train=18, batch_size=6, grad_accum_steps=2` | 3 个 batch 产生 2 次 optimizer step，最后不足窗口完成 step | 奇数 batch 与累积窗口对齐 |
| `n_train=0, n_val=4` | `ValueError: training DataLoader produced no batches` | 空训练集，非法输入 |
| `n_train=4, n_val=0` | `ValueError: validation DataLoader produced no batches` | 空验证集，非法输入 |
| `n_train=2, batch_size=4, drop_last=True` | `ValueError: training DataLoader produced no batches` | 所有样本被 `drop_last` 丢弃 |
| `collate_batch([])` | `ValueError: cannot collate an empty batch` | 自定义 collate 的空 batch 防呆 |
| `batch_size=0` / `grad_accum_steps=0` / `max_grad_norm=0` / `num_classes=1` | 构造 `TrainerConfig` 时抛对应 `ValueError` | 非法配置在启动前失败 |
| 加载 `config` 不同的 checkpoint | `ValueError: checkpoint config does not match current config` | 防止把错误配置塞进训练器 |
| checkpoint 缺字段、`format_version=999` 或传入非 dict | `ValueError: checkpoint missing keys ...` / `unsupported checkpoint format_version` / `must be a dict` | 损坏或版本不匹配的 checkpoint |
| 已训练到 epoch 2 后调用 `fit(epochs=1)` | `ValueError: target epochs must be >= current epoch` | 防止训练时钟倒退 |

运行测试：

```bash
.scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_c_tests.py -q
```

本机实测输出：

```text
...........................                                              [100%]
27 passed in 1.88s
```

（耗时随机器负载波动；测试数与通过状态是稳定的。）

## 延伸挑战（加分）

1. **CPU bf16 autocast**：在 `train_epoch` 的前向和 loss 计算外包 `torch.amp.autocast("cpu", dtype=torch.bfloat16)`，比较 loss、val_acc 和参数 dtype；注意模型参数仍保持 float32，部分算子可能自动回退，结合 Ch 21 解释收益与数值边界。
2. **EMA（指数移动平均）权重**：维护一份 shadow model，每个 optimizer step 更新 `ema = decay * ema + (1 - decay) * param`；评估时比较原始权重与 EMA 权重的 val_acc，并把 EMA 状态放进 checkpoint。
3. **早停与 best checkpoint**：在恢复后的训练循环里加入 `patience`、`best_metric` 和 `best.pt`/`last.pt` 双轨；构造一个「先好后坏」的验证指标序列，验证早停不会覆盖最佳权重。
4. **多 worker 的数据管线**：给 `DataLoader` 加 `num_workers=2`，用 `worker_init_fn` 或显式 epoch generator 固定每个 worker 的 seed，并写测试比较与 `num_workers=0` 的数据顺序和恢复一致性；思考是否还需要保存 worker 内部 RNG。
5. **步级恢复**：把 checkpoint 切点从 epoch 边界移到 epoch 中间，保存 `step_in_epoch` 与对应的数据顺序，验证恢复后不会重复或漏掉 micro-batch。

## 延伸阅读

- **[PyTorch Notes — Reproducibility（Randomness）](https://docs.pytorch.org/docs/2.16/notes/randomness.html)**：读 DataLoader worker、CUDA RNG 与确定性算法三部分，对照本练习为什么先用 `num_workers=0` 和 epoch 派生 generator 做可控基线。
- **[torch.get_rng_state](https://docs.pytorch.org/docs/2.16/generated/torch.get_rng_state.html)**：确认 CPU 默认 generator 的状态类型与作用域；再把 CUDA 部分留到后面的 GPU/分布式章节（`guided`）。
- **[torch.use_deterministic_algorithms](https://docs.pytorch.org/docs/2.16/generated/torch.use_deterministic_algorithms.html)**：读 `warn_only`、会报错的算子列表和内存重叠限制，理解本练习「单线程 + 固定 seed」的边界。
- **[torch.nn.utils.clip_grad_norm_](https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.clip_grad_norm_.html)**：确认返回值是裁剪前总范数、以及它会原地修改梯度，解释为什么测试要检查 `grad_norm` 和 `set_to_none`。

## 自我检核

- [ ] 能解释 `SyntheticDataset`、`collate_batch` 和 `MiniTrainer` 各自负责什么，以及为什么自定义 collate 要在空 batch 上显式失败。
- [ ] 能写出梯度累积的 loss 缩放公式，并解释最后一个不足窗口为何不能除以固定 `grad_accum_steps`。
- [ ] 能说出 checkpoint 中每个字段缺失后会影响哪一步，并能从零解释「为什么只加载 model 不能精确 resume」。
- [ ] 能解释为什么 `evaluate` 要同时使用 `model.eval()` 与 `torch.inference_mode()`，以及 `try/finally` 恢复训练模式的意义。
- [ ] 能设计 resume、单样本、`drop_last`、空数据集和损坏 checkpoint 的测试，并说明每个测试保护的行为。
- [ ] 能比较 `num_workers=0` 的确定性基线、`num_workers>0` 的 worker RNG 和 bf16/EMA 等延伸挑战的取舍。

训练器能稳定复现和续跑之后，下一步把注意力放到 CPU 性能与基准测试：同样一段训练循环，线程数、oneDNN/MKL 和计时协议会怎样改变你看到的数字。

→ [Ch 19 CPU 性能与基准测试](./19-cpu-performance-and-benchmarking.md)
