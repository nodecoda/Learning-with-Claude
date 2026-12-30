#!/usr/bin/env python3
"""Run a two-process CPU Gloo all-reduce (no GPU or NCCL required)."""
from __future__ import annotations

import os
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int, store_path: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{store_path}", rank=rank, world_size=world
    )
    t = torch.tensor([rank + 1.0])
    dist.all_reduce(t)
    print(f"rank={rank} world_size={world} reduced={t.item()}", flush=True)
    dist.destroy_process_group()


def main() -> None:
    path = tempfile.mktemp(prefix="pytorch_maintainer_gloo_")
    try:
        mp.spawn(worker, args=(2, path), nprocs=2, join=True)
    finally:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
