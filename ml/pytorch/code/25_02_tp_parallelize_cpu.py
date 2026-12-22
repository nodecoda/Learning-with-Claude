"""Ch 25 — Tensor Parallel：CPU/Gloo 上用 parallelize_module 切分 MLP。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/25_02_tp_parallelize_cpu.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.tensor import DeviceMesh
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    parallelize_module,
)


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def make_data() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    return torch.randn(3, 8), torch.randn(3, 4)


def train(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> list[float]:
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    losses = []
    for _ in range(3):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
    x, y = make_data()
    out: dict = {"rank": rank}
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world,
            timeout=dt.timedelta(seconds=20),
        )
        mesh = DeviceMesh("cpu", list(range(world)))
        torch.manual_seed(7)
        model = MLP()
        model = parallelize_module(
            model,
            mesh,
            {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()},
        )
        out["losses"] = train(model, x, y)
        out["out"] = model(x).detach().tolist()
        out["fc1_weight"] = {
            "type": type(model.fc1.weight).__name__,
            "placements": [str(p) for p in model.fc1.weight.placements],
            "local_shape": list(model.fc1.weight.to_local().shape),
        }
        out["fc2_weight"] = {
            "type": type(model.fc2.weight).__name__,
            "placements": [str(p) for p in model.fc2.weight.placements],
            "local_shape": list(model.fc2.weight.to_local().shape),
        }
        out["ok"] = True
    except Exception as exc:  # pragma: no cover
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    x, y = make_data()
    torch.manual_seed(7)
    reference = MLP()
    ref_losses = train(reference, x, y)
    ref_out = reference(x).detach().tolist()
    print("single-process losses:", [round(v, 12) for v in ref_losses])

    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(worker, args=(2, init_file, tmp), nprocs=2, join=True)
        results = []
        for rank in range(2):
            with open(os.path.join(tmp, f"rank{rank}.json")) as f:
                results.append(json.load(f))

    for res in results:
        if "error" in res:
            print(f"rank{res['rank']}: error={res['error']}")
            continue
        loss_diff = max(abs(a - b) for a, b in zip(res["losses"], ref_losses))
        out_diff = (torch.tensor(res["out"]) - torch.tensor(ref_out)).abs().max().item()
        print(
            f"rank{res['rank']}: losses={[round(v, 12) for v in res['losses']]} "
            f"max_loss_diff={loss_diff:.3e} out_diff={out_diff:.3e}"
        )
        print(f"  fc1.weight: {res['fc1_weight']}")
        print(f"  fc2.weight: {res['fc2_weight']}")


if __name__ == "__main__":
    main()
