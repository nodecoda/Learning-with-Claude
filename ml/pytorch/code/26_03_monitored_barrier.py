"""Ch 26 — monitored_barrier：正常同步与某 rank 迟到时的诊断信息。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/26_03_monitored_barrier.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import time

import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int, init_file: str, out_dir: str, mode: str) -> None:
    out: dict = {"rank": rank}
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
        timeout=dt.timedelta(seconds=20),
    )
    try:
        if mode == "ok":
            dist.monitored_barrier(timeout=dt.timedelta(seconds=5))
            out["result"] = "ok"
        elif rank == 0:
            start = time.perf_counter()
            try:
                dist.monitored_barrier(timeout=dt.timedelta(seconds=2))
                out["result"] = "ok"
            except Exception as exc:
                out["error"] = f"{type(exc).__name__}: {exc}"
                out["elapsed_s"] = round(time.perf_counter() - start, 2)
        else:
            out["sleep_s"] = 4
            time.sleep(4)
            out["result"] = "slept past barrier"
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def run_mode(mode: str) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(worker, args=(2, init_file, tmp, mode), nprocs=2, join=True)
        results = []
        for rank in range(2):
            with open(os.path.join(tmp, f"rank{rank}.json")) as f:
                results.append(json.load(f))
    return results


def main() -> None:
    for mode in ("ok", "fail"):
        print(f"=== mode={mode}", flush=True)
        results = run_mode(mode)
        for res in results:
            print(res, flush=True)


if __name__ == "__main__":
    main()
