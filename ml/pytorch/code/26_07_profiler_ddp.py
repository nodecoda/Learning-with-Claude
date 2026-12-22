"""Ch 26 — 在 DDP 训练循环里用 torch.profiler 看 forward 与 c10d::allreduce_。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/26_07_profiler_ddp.py
"""
from __future__ import annotations

import datetime as dt
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import ProfilerActivity, profile


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
        timeout=dt.timedelta(seconds=30),
    )
    try:
        torch.manual_seed(0)
        model = DDP(Tiny())
        x = torch.randn(8, 16)
        y = torch.randn(8, 4)
        for _ in range(2):
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            model.zero_grad()
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(3):
                loss = nn.functional.mse_loss(model(x), y)
                loss.backward()
                model.zero_grad()
        if rank == 0:
            table = prof.key_averages().table(
                sort_by="self_cpu_time_total", row_limit=10
            )
            with open(os.path.join(out_dir, "table.txt"), "w") as f:
                f.write(table)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(worker, args=(2, init_file, tmp), nprocs=2, join=True)
        with open(os.path.join(tmp, "table.txt")) as f:
            print(f.read())


if __name__ == "__main__":
    main()
