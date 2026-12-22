"""Ch 24 — DDP 初始化参数广播 + no_sync 梯度累积。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/24_02_ddp_init_nosync.py
"""
from __future__ import annotations

import contextlib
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


def single_full_batch(x: torch.Tensor, y: torch.Tensor) -> dict:
    torch.manual_seed(123)
    model = Tiny()
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    return {name: p.grad.clone().tolist() for name, p in model.named_parameters()}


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
        torch.manual_seed(123 + rank)  # 故意让每个 rank 的初始参数不同
        model = Tiny()
        before = model.fc1.weight.detach().clone()
        ddp = DDP(model)  # DDP 构造时从 rank0 广播参数
        result["changed_by_init"] = not torch.equal(before, model.fc1.weight.detach())
        result["fc1_first_before"] = round(before[0, 0].item(), 6)
        result["fc1_first_after"] = round(model.fc1.weight[0, 0].item(), 6)

        ddp.zero_grad()
        accum_steps = 2
        for step in range(accum_steps):
            start = rank * 4 + step * 2
            xb, yb = x[start : start + 2], y[start : start + 2]
            ctx = ddp.no_sync() if step == 0 else contextlib.nullcontext()
            with ctx:
                loss = nn.functional.mse_loss(ddp(xb), yb) / accum_steps
                loss.backward()
        result["grads"] = {
            name: p.grad.clone().tolist() for name, p in model.named_parameters()
        }
        result["ok"] = True
    except Exception as exc:  # pragma: no cover
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(result, f)
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    x, y = make_data()
    single_grads = single_full_batch(x, y)
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(worker, args=(2, init_file, tmp), nprocs=2, join=True)
        results = []
        for rank in range(2):
            with open(os.path.join(tmp, f"rank{rank}.json")) as f:
                results.append(json.load(f))

    for res in results:
        print(
            f"rank{res['rank']}: before={res.get('fc1_first_before')} "
            f"after={res.get('fc1_first_after')} changed_by_init={res.get('changed_by_init')} "
            f"error={res.get('error')}"
        )
    print("no_sync accumulation (loss / 2) vs single full-batch:")
    for name in single_grads:
        full = torch.tensor(single_grads[name])
        r0 = torch.tensor(results[0]["grads"][name])
        r1 = torch.tensor(results[1]["grads"][name])
        print(
            f"  {name}: rank0 diff={(r0 - full).abs().max().item():.3e} "
            f"rank1 diff={(r1 - full).abs().max().item():.3e} "
            f"allclose={torch.allclose(r0, full)}"
        )


if __name__ == "__main__":
    main()
