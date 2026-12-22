"""Ch 25 — FSDP1（FullyShardedDataParallel）在 CPU/Gloo 上的限制与可行路径。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/25_04_fsdp1_cpu_limits.py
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
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def worker(rank: int, world: int, init_file: str, out_dir: str, mode: str) -> None:
    out: dict = {"rank": rank}
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world,
            timeout=dt.timedelta(seconds=20),
        )
        torch.manual_seed(0)
        model = MLP()
        if mode == "default":
            wrapped = FSDP(model)
        else:
            wrapped = FSDP(model, device_id=torch.device("cpu"))
        opt = torch.optim.SGD(wrapped.parameters(), lr=0.1)
        x = torch.randn(4, 8)
        y = torch.randn(4, 4)
        losses = []
        for _ in range(2):
            opt.zero_grad()
            loss = nn.functional.mse_loss(wrapped(x), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        out["losses"] = losses
        out["param_names"] = [name for name, _ in wrapped.named_parameters()]
        out["ok"] = True
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        if dist.is_initialized():
            dist.destroy_process_group()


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
    results = run_mode("default")
    print("=== FSDP1 without device_id on CPU/Gloo")
    for res in results:
        error = res.get("error", "")
        print(f"rank{res['rank']}: {error.splitlines()[0]}")

    results = run_mode("cpu_device")
    print("=== FSDP1 with device_id=torch.device('cpu')")
    for res in results:
        if "error" in res:
            print(f"rank{res['rank']}: error={res['error']}")
        else:
            print(
                f"rank{res['rank']}: losses={[round(v, 10) for v in res['losses']]} "
                f"param_names={res['param_names']}"
            )


if __name__ == "__main__":
    main()
