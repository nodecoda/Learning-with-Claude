"""Ch 26 — CPU/Gloo all_reduce 小基准（2 进程、同机 loopback）。

条件：8 逻辑核机器、每进程 torch.set_num_threads(1)、warmup 10 次、
测量前 dist.barrier()、1KB/1MB 各 200 次、8MB 50 次，取 median。
这是共享机器上的粗略量级，不是跨机性能结论。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/26_05_gloo_allreduce_bench.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import statistics
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SIZES = [("1KB", 256, 200), ("1MB", 262144, 200), ("8MB", 2097152, 50)]


def worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
    out: dict = {"rank": rank, "sizes": {}}
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
        timeout=dt.timedelta(seconds=30),
    )
    try:
        torch.set_num_threads(1)
        for name, numel, iters in SIZES:
            tensor = torch.ones(numel, dtype=torch.float32)
            for _ in range(10):
                dist.all_reduce(tensor)
            samples_ms = []
            for _ in range(iters):
                dist.barrier()
                start = time.perf_counter()
                dist.all_reduce(tensor)
                samples_ms.append((time.perf_counter() - start) * 1000)
            out["sizes"][name] = {
                "bytes": numel * 4,
                "iters": iters,
                "median_ms": round(statistics.median(samples_ms), 3),
                "min_ms": round(min(samples_ms), 3),
                "p90_ms": round(sorted(samples_ms)[int(len(samples_ms) * 0.9)], 3),
            }
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    print(
        f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
        f"logical_cpus={os.cpu_count()}"
    )
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(worker, args=(2, init_file, tmp), nprocs=2, join=True)
        results = []
        for rank in range(2):
            with open(os.path.join(tmp, f"rank{rank}.json")) as f:
                results.append(json.load(f))

    for res in results:
        print(f"rank{res['rank']}:")
        for name, values in res["sizes"].items():
            print(f"  {name}: {values}")


if __name__ == "__main__":
    main()
