"""Ch 24 — torchrun 启动的最小脚本（读取环境变量初始化默认进程组）。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/torchrun \
        --standalone --nproc_per_node=2 --master_port=29631 \
        ml/pytorch/code/24_05_torchrun_env.py
"""
from __future__ import annotations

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
