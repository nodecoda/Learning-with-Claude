"""Ch 26 — 分布式调试环境变量与 rank0-only 日志。

推荐运行命令（DETAIL 日志需要 C++ 日志级别配合）：
    TORCH_DISTRIBUTED_DEBUG=DETAIL TORCH_CPP_LOG_LEVEL=INFO \
        /data/Learning-with-Claude/.scratch/pytorch-env/bin/python \
        ml/pytorch/code/26_04_debug_env_and_logging.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def rank0_log(rank: int, message: str) -> None:
    if rank == 0:
        print(f"[rank0] {message}", flush=True)


def worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
    out: dict = {"rank": rank}
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
        timeout=dt.timedelta(seconds=20),
    )
    try:
        dist.set_debug_level_from_env()
        rank0_log(rank, f"world={dist.get_world_size()} backend={dist.get_backend()}")
        tensor = torch.tensor([float(rank + 1)])
        dist.all_reduce(tensor)
        rank0_log(rank, f"all_reduce={tensor.item():.1f}")
        out["value"] = tensor.item()
        out["debug_env"] = os.environ.get("TORCH_DISTRIBUTED_DEBUG")
        out["cpp_log_level"] = os.environ.get("TORCH_CPP_LOG_LEVEL")
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(worker, args=(2, init_file, tmp), nprocs=2, join=True)
        for rank in range(2):
            with open(os.path.join(tmp, f"rank{rank}.json")) as f:
                print("result:", json.load(f), flush=True)


if __name__ == "__main__":
    main()
