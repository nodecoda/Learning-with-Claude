"""Ch 24 — DDP 常见边界：unused 参数、buffer 同步、CPU 上的 SyncBatchNorm。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/24_03_ddp_flags_errors.py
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


class Branch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.a(x)  # self.b 从不参与计算


class BufNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 1)
        self.register_buffer("b", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) + self.b


class BNNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.bn = nn.BatchNorm1d(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.fc(x))


def init_group(rank: int, init_file: str, world: int) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
        timeout=dt.timedelta(seconds=20),
    )


def unused_worker(rank: int, world: int, init_file: str, out_dir: str, find_unused: bool) -> None:
    out = {"rank": rank}
    try:
        init_group(rank, init_file, world)
        torch.manual_seed(0)
        ddp = DDP(Branch(), find_unused_parameters=find_unused)
        for step in range(2):
            loss = ddp(torch.randn(2, 4)).sum()
            loss.backward()
            out["steps_done"] = step + 1
        out["grads"] = {
            name: (p.grad is not None) for name, p in ddp.module.named_parameters()
        }
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {str(exc)[:260]}"
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        if dist.is_initialized():
            dist.destroy_process_group()


def buffer_worker(
    rank: int, world: int, init_file: str, out_dir: str, forward_sync: bool
) -> None:
    out = {"rank": rank}
    try:
        init_group(rank, init_file, world)
        torch.manual_seed(0)
        module = BufNet()
        ddp = DDP(module, forward_sync_buffers=forward_sync)
        out["after_init"] = module.b.item()
        module.b.fill_(float(rank + 1))
        out["before_fwd"] = module.b.item()
        ddp(torch.ones(2, 2))
        out["after_fwd"] = module.b.item()
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {str(exc)[:260]}"
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        if dist.is_initialized():
            dist.destroy_process_group()


def syncbn_worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
    out = {"rank": rank}
    try:
        init_group(rank, init_file, world)
        torch.manual_seed(0)
        module = nn.SyncBatchNorm.convert_sync_batchnorm(BNNet())
        ddp = DDP(module)
        ddp(torch.randn(4, 4))
        out["ok"] = True
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        if dist.is_initialized():
            dist.destroy_process_group()


def run_two(
    fn, args: tuple = (), extra: tuple = ()
) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(fn, args=(2, init_file, tmp, *extra) + args, nprocs=2, join=True)
        results = []
        for rank in range(2):
            with open(os.path.join(tmp, f"rank{rank}.json")) as f:
                results.append(json.load(f))
    return results


def main() -> None:
    for find_unused in (False, True):
        results = run_two(unused_worker, extra=(find_unused,))
        print(f"=== unused branch, find_unused_parameters={find_unused}")
        for res in results:
            if "error" in res:
                first_line = res["error"].splitlines()[0][:190] + " ..."
                print(f"rank{res['rank']}: steps_done={res.get('steps_done', 0)} error={first_line}")
            else:
                print(f"rank{res['rank']}: steps_done={res['steps_done']} grads={res['grads']}")

    for forward_sync in (True, False):
        results = run_two(buffer_worker, extra=(forward_sync,))
        print(f"=== forward_sync_buffers={forward_sync}")
        for res in results:
            print(
                f"rank{res['rank']}: after_init={res['after_init']} "
                f"before_fwd={res['before_fwd']} after_fwd={res['after_fwd']}"
            )

    results = run_two(syncbn_worker)
    print("=== SyncBatchNorm on CPU/Gloo")
    for res in results:
        print(f"rank{res['rank']}: error={res.get('error')}")


if __name__ == "__main__":
    main()
