"""Ch 25 — DTensor on CPU/Gloo：DeviceMesh、Shard/Replicate/Partial 与分片传播。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/25_01_dtensor_cpu_gloo.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import (
    DeviceMesh,
    Replicate,
    Shard,
    distribute_tensor,
)


def describe(name: str, dtensor) -> dict:
    return {
        "name": name,
        "shape": list(dtensor.shape),
        "placements": [str(p) for p in dtensor.placements],
        "local_shape": list(dtensor.to_local().shape),
    }


def worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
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
        out["mesh"] = str(mesh)

        base = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        d_shard = distribute_tensor(base, mesh, [Shard(0)])
        d_rep = distribute_tensor(base, mesh, [Replicate()])
        out["shard"] = describe("Shard(0)", d_shard)
        out["shard_local"] = d_shard.to_local().tolist()
        out["rep"] = describe("Replicate", d_rep)

        total = d_shard.sum()
        out["sum_partial"] = describe("sum()", total)
        out["sum_partial_local"] = total.to_local().item()
        total_rep = total.redistribute(mesh, [Replicate()])
        out["sum_replicated_local"] = total_rep.to_local().item()

        shard_to_rep = d_shard.redistribute(mesh, [Replicate()])
        out["shard_to_rep"] = describe("redistribute Shard->Replicate", shard_to_rep)

        mat = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        w_rep = distribute_tensor(mat, mesh, [Replicate()])
        w_shard_col = distribute_tensor(mat, mesh, [Shard(1)])
        mat_shard_row = distribute_tensor(mat, mesh, [Shard(0)])

        out["mm_s0_s0"] = describe("Shard(0) @ Replicate", d_shard @ w_rep)
        out["mm_rep_s1"] = describe("Replicate @ Shard(1)", d_shard.redistribute(mesh, [Replicate()]) @ w_shard_col)
        out["mm_s1_s0"] = describe("Shard(1) @ Shard(0)", d_shard.redistribute(mesh, [Shard(1)]) @ mat_shard_row)
        out["ok"] = True
    except Exception as exc:  # pragma: no cover
        out["error"] = f"{type(exc).__name__}: {exc}"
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
        print(f"=== rank{res['rank']} error={res.get('error')}")
        for key in (
            "mesh",
            "shard",
            "shard_local",
            "rep",
            "sum_partial",
            "sum_partial_local",
            "sum_replicated_local",
            "shard_to_rep",
            "mm_s0_s0",
            "mm_rep_s1",
            "mm_s1_s0",
        ):
            print(f"  {key}: {res.get(key)}")


if __name__ == "__main__":
    main()
