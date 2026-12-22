"""Ch 26 — straggler 效应：一个 rank 慢，barrier 让所有 rank 一起等。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/26_06_straggler_barrier.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import statistics
import tempfile
import time

import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
    out: dict = {"rank": rank, "steps_ms": []}
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
        timeout=dt.timedelta(seconds=30),
    )
    try:
        for _ in range(5):
            start = time.perf_counter()
            if rank == 0:
                time.sleep(0.15)  # 模拟 rank0 的数据加载/前处理变慢
            dist.barrier()
            out["steps_ms"].append(round((time.perf_counter() - start) * 1000, 1))
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(worker, args=(2, init_file, tmp), nprocs=2, join=True)
        results = []
        for rank in range(2):
            with open(os.path.join(tmp, f"rank{rank}.json")) as f:
                results.append(json.load(f))

    for res in results:
        steps = res["steps_ms"]
        print(
            f"rank{res['rank']}: steps_ms={steps} "
            f"median={statistics.median(steps):.1f}ms"
        )


if __name__ == "__main__":
    main()
