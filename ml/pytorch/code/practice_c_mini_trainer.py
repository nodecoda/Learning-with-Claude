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
