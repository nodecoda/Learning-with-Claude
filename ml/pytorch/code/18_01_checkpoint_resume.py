from __future__ import annotations

import io
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR

SEED = 20261222
BATCH_SIZE = 6
LR = 0.08
MOMENTUM = 0.9
EPOCHS = 2
CKPT_PATH = Path(".scratch/ch18_checkpoint.pt")


class CustomConfig:
    pass


def set_reproducible(seed: int) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


def make_data() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(7)
    x = torch.randn(24, 4, generator=g)
    truth_w = torch.tensor(
        [[1.1, -0.3, 0.6], [-0.8, 0.9, 0.2], [0.4, 0.7, -1.0], [-0.2, 0.5, 0.8]]
    )
    logits = x @ truth_w + torch.tensor([0.1, -0.2, 0.05])
    y = logits.argmax(dim=1)
    return x, y


def make_model() -> nn.Module:
    return nn.Sequential(
        nn.Linear(4, 16),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(16, 3),
    )


def make_optimizer_and_scheduler(
    model: nn.Module,
) -> tuple[torch.optim.Optimizer, StepLR]:
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.5)
    return optimizer, scheduler


def train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: StepLR,
    x: torch.Tensor,
    y: torch.Tensor,
) -> list[float]:
    model.train()
    perm = torch.randperm(len(x))
    losses: list[float] = []
    for start in range(0, len(x), BATCH_SIZE):
        idx = perm[start : start + BATCH_SIZE]
        optimizer.zero_grad(set_to_none=True)
        out = model(x[idx])
        loss = F.cross_entropy(out, y[idx])
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    scheduler.step()
    return losses


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def full_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: StepLR,
    completed_epochs: int,
) -> dict:
    return {
        "format_version": 1,
        "config": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "momentum": MOMENTUM,
            "scheduler_step": 1,
            "scheduler_gamma": 0.5,
            "epochs": EPOCHS,
        },
        "epoch": completed_epochs,
        "global_step": completed_epochs * (24 // BATCH_SIZE),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng_state": torch.get_rng_state(),
    }


def run_uninterrupted(x: torch.Tensor, y: torch.Tensor) -> tuple[dict, list[float], float]:
    set_reproducible(SEED)
    model = make_model()
    optimizer, scheduler = make_optimizer_and_scheduler(model)
    all_losses: list[float] = []
    for _ in range(EPOCHS):
        all_losses.extend(train_epoch(model, optimizer, scheduler, x, y))
    return model.state_dict(), all_losses, scheduler.get_last_lr()[0]


def run_resumed(x: torch.Tensor, y: torch.Tensor) -> tuple[dict, list[float]]:
    set_reproducible(SEED)
    model = make_model()
    optimizer, scheduler = make_optimizer_and_scheduler(model)
    train_epoch(model, optimizer, scheduler, x, y)

    checkpoint = full_checkpoint(model, optimizer, scheduler, completed_epochs=1)
    atomic_save(checkpoint, CKPT_PATH)
    print(f"checkpoint_bytes: {CKPT_PATH.stat().st_size}")
    print("checkpoint_keys:", sorted(checkpoint))
    print("rng_state_dtype_shape:", checkpoint["rng_state"].dtype, tuple(checkpoint["rng_state"].shape))

    loaded = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    resumed_model = make_model()
    resumed_optimizer, resumed_scheduler = make_optimizer_and_scheduler(resumed_model)
    resumed_model.load_state_dict(loaded["model"])
    resumed_optimizer.load_state_dict(loaded["optimizer"])
    resumed_scheduler.load_state_dict(loaded["scheduler"])
    torch.set_rng_state(loaded["rng_state"])

    start_epoch = loaded["epoch"]
    resumed_losses: list[float] = []
    for _ in range(start_epoch, EPOCHS):
        resumed_losses.extend(
            train_epoch(resumed_model, resumed_optimizer, resumed_scheduler, x, y)
        )
    return resumed_model.state_dict(), resumed_losses


def run_model_only_resume(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[dict, list[float], float]:
    loaded = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    set_reproducible(SEED)  # 常见错误：重新读入初始种子，而不是恢复 checkpoint 的 RNG
    model = make_model()
    optimizer, scheduler = make_optimizer_and_scheduler(model)
    model.load_state_dict(loaded["model"])  # 只恢复 model，optimizer/scheduler/RNG 都是新的
    losses = train_epoch(model, optimizer, scheduler, x, y)
    return model.state_dict(), losses, scheduler.get_last_lr()[0]


def weights_only_demo() -> None:
    buffer = io.BytesIO()
    torch.save({"config": CustomConfig()}, buffer)
    buffer.seek(0)
    try:
        torch.load(buffer)
        print("default_load_ok: True")
    except Exception as exc:
        print("default_load_error:", type(exc).__name__)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False)
    print("explicit_weights_only_false_ok:", isinstance(loaded["config"], CustomConfig))


def main() -> None:
    x, y = make_data()
    full_params, full_losses, full_final_lr = run_uninterrupted(x, y)
    resumed_params, resumed_losses = run_resumed(x, y)

    all_equal = all(torch.equal(full_params[k], resumed_params[k]) for k in full_params)
    max_param_diff = max(
        (full_params[k] - resumed_params[k]).abs().max().item() for k in full_params
    )
    max_loss_diff = max(abs(a - b) for a, b in zip(full_losses[4:], resumed_losses))
    print("uninterrupted_losses:", [round(v, 6) for v in full_losses])
    print("resumed_losses:      ", [round(v, 6) for v in resumed_losses])
    print("bitwise_param_equal:", all_equal)
    print("max_param_diff:", max_param_diff)
    print("max_loss_diff:", max_loss_diff)

    model_only_params, model_only_losses, model_only_final_lr = run_model_only_resume(x, y)
    model_only_param_diff = max(
        (full_params[k] - model_only_params[k]).abs().max().item() for k in full_params
    )
    print("model_only_epoch1_losses:", [round(v, 6) for v in model_only_losses])
    print("model_only_max_param_diff:", model_only_param_diff)
    print("final_lr_full_run:", full_final_lr)
    print("final_lr_model_only_resume:", model_only_final_lr)
    weights_only_demo()
    CKPT_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
