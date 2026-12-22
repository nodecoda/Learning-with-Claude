"""Ch 26 — collective 次数/顺序不一致：rank0 调用 all_reduce，rank1 没调用。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/26_02_collective_mismatch_timeout.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int, init_file: str, out_dir: str, timeout_s: int) -> None:
    out: dict = {"rank": rank}
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
        timeout=dt.timedelta(seconds=timeout_s),
    )
    try:
        if rank == 0:
            tensor = torch.ones(1)
            start = time.perf_counter()
            try:
                dist.all_reduce(tensor)
                out["all_reduce"] = "ok"
            except Exception as exc:
                out["error"] = f"{type(exc).__name__}: {exc}"
                out["elapsed_s"] = round(time.perf_counter() - start, 2)
        else:
            out["sleep_s"] = timeout_s + 2
            time.sleep(timeout_s + 2)
            try:
                dist.barrier()
                out["barrier"] = "ok"
            except Exception as exc:
                out["barrier_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def main() -> None:
    timeout_s = 3
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(worker, args=(2, init_file, tmp, timeout_s), nprocs=2, join=True)
        results = []
        for rank in range(2):
            with open(os.path.join(tmp, f"rank{rank}.json")) as f:
                results.append(json.load(f))

    for res in results:
        print(f"=== rank{res['rank']}")
        for key, value in res.items():
            if key != "rank":
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
