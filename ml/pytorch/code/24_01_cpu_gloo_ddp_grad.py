"""Ch 24 — CPU Gloo + mp.spawn 2 进程：DDP 梯度平均 == 单进程 full-batch。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/24_01_cpu_gloo_ddp_grad.py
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
from torch.nn.parallel import DistributedDataParallel as DDP


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 6)
        self.fc2 = nn.Linear(6, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def make_data() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    return torch.randn(8, 4), torch.randn(8, 2)


def single_full_batch(x: torch.Tensor, y: torch.Tensor) -> tuple[float, dict]:
    torch.manual_seed(123)
    model = Tiny()
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    grads = {name: p.grad.clone().tolist() for name, p in model.named_parameters()}
    return loss.item(), grads


def worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
    x, y = make_data()
    result = {"rank": rank}
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world,
            timeout=dt.timedelta(seconds=30),
        )
        result["backend"] = dist.get_backend()
        result["rank"] = dist.get_rank()
        result["world_size"] = dist.get_world_size()
        torch.manual_seed(123)
        model = Tiny()
        ddp = DDP(model)
        xb = x[rank * (len(x) // world) : (rank + 1) * (len(x) // world)]
        yb = y[rank * (len(y) // world) : (rank + 1) * (len(y) // world)]
        loss = nn.functional.mse_loss(ddp(xb), yb)
        loss.backward()
        result["loss"] = loss.item()
        result["grads"] = {
            name: p.grad.clone().tolist() for name, p in model.named_parameters()
        }
    except Exception as exc:  # pragma: no cover - 只为展示错误
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(result, f)
        if dist.is_initialized():
            dist.destroy_process_group()
        result["destroyed"] = not dist.is_initialized()
        with open(os.path.join(out_dir, f"rank{rank}_cleanup.json"), "w") as f:
            json.dump({"destroyed": result["destroyed"]}, f)


def main() -> None:
    x, y = make_data()
    single_loss, single_grads = single_full_batch(x, y)
    print(
        "availability:",
        f"gloo={dist.is_gloo_available()}",
        f"nccl={dist.is_nccl_available()}",
        f"mpi={dist.is_mpi_available()}",
        f"cuda={torch.cuda.is_available()}",
    )
    print(f"single full-batch loss={single_loss:.10f}")

    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(worker, args=(2, init_file, tmp), nprocs=2, join=True)
        results = []
        for rank in range(2):
            with open(os.path.join(tmp, f"rank{rank}.json")) as f:
                results.append(json.load(f))
        cleanups = []
        for rank in range(2):
            with open(os.path.join(tmp, f"rank{rank}_cleanup.json")) as f:
                cleanups.append(json.load(f))

    for res in results:
        print(
            f"rank{res['rank']}: backend={res.get('backend')} world={res.get('world_size')} "
            f"local_loss={res.get('loss'):.10f} error={res.get('error')}"
        )
    for name in single_grads:
        full = torch.tensor(single_grads[name])
        diffs = []
        for res in results:
            grads = torch.tensor(res["grads"][name])
            diffs.append((grads - full).abs().max().item())
        print(
            f"{name}: max_abs_diff rank0={diffs[0]:.3e} rank1={diffs[1]:.3e} "
            f"allclose={torch.allclose(torch.tensor(results[0]['grads'][name]), full)}"
        )
    print("destroyed:", [c["destroyed"] for c in cleanups])
    print("after_spawn_initialized:", dist.is_initialized())


if __name__ == "__main__":
    main()
