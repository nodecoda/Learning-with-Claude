"""Ch 25 — FSDP2 (fully_shard) on CPU/Gloo：分片参数、forward 全收集、梯度归约。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/25_03_fsdp2_cpu_gloo.py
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
from torch.distributed.fsdp import fully_shard


class TaggedLinear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.weight, "to_local"):
            self.seen_weight_shape = list(self.weight.to_local().shape)
        else:
            self.seen_weight_shape = list(self.weight.shape)
        return super().forward(x)


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = TaggedLinear(8, 16)
        self.fc2 = TaggedLinear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def make_data() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    return torch.randn(8, 8), torch.randn(8, 4)


def single_reference(x: torch.Tensor, y: torch.Tensor) -> tuple[float, dict]:
    torch.manual_seed(7)
    model = MLP()
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    return loss.item(), {
        name: p.grad.clone().tolist() for name, p in model.named_parameters()
    }


def worker(rank: int, world: int, init_file: str, out_dir: str) -> None:
    x, y = make_data()
    out: dict = {"rank": rank}
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world,
            timeout=dt.timedelta(seconds=20),
        )
        mesh = torch.distributed.device_mesh.init_device_mesh("cpu", (world,))
        torch.manual_seed(7)
        model = MLP()
        for layer in (model.fc1, model.fc2):
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)

        out["before_fwd"] = list(model.fc1.weight.to_local().shape)
        xb = x[rank * 4 : (rank + 1) * 4]
        yb = y[rank * 4 : (rank + 1) * 4]
        loss = nn.functional.mse_loss(model(xb), yb)
        out["loss"] = loss.item()
        out["inside_fc1"] = model.fc1.seen_weight_shape
        out["inside_fc2"] = model.fc2.seen_weight_shape
        out["after_fwd_fc1"] = list(model.fc1.weight.to_local().shape)
        loss.backward()
        out["after_bwd_fc1"] = list(model.fc1.weight.to_local().shape)
        out["grad_local_shapes"] = {
            name: list(p.grad.to_local().shape) for name, p in model.named_parameters()
        }
        out["grad_full"] = {
            name: p.grad.full_tensor().tolist() for name, p in model.named_parameters()
        }
        state = model.state_dict()
        out["state_dict"] = {
            key: {
                "type": type(val).__name__,
                "shape": list(val.shape),
                "full_shape": list(val.full_tensor().shape),
            }
            for key, val in state.items()
        }
        out["ok"] = True
    except Exception as exc:  # pragma: no cover
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(out, f)
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    x, y = make_data()
    single_loss, single_grads = single_reference(x, y)
    print(f"single full-batch loss={single_loss:.10f}")

    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(worker, args=(2, init_file, tmp), nprocs=2, join=True)
        results = []
        for rank in range(2):
            with open(os.path.join(tmp, f"rank{rank}.json")) as f:
                results.append(json.load(f))

    for res in results:
        if "error" in res:
            print(f"rank{res['rank']}: error={res['error']}")
            continue
        print(
            f"rank{res['rank']}: local_loss={res['loss']:.10f} "
            f"before_fwd_fc1={res['before_fwd']} inside_fc1={res['inside_fc1']} "
            f"inside_fc2={res['inside_fc2']} after_fwd_fc1={res['after_fwd_fc1']} "
            f"after_bwd_fc1={res['after_bwd_fc1']}"
        )
        print(f"  grad_local_shapes: {res['grad_local_shapes']}")
        print(f"  state_dict: {res['state_dict']}")

    print("full_tensor gradient vs single full-batch:")
    for name in single_grads:
        full = torch.tensor(single_grads[name])
        r0 = torch.tensor(results[0]["grad_full"][name])
        r1 = torch.tensor(results[1]["grad_full"][name])
        print(
            f"  {name}: rank0 diff={(r0 - full).abs().max().item():.3e} "
            f"rank1 diff={(r1 - full).abs().max().item():.3e} "
            f"allclose={torch.allclose(r0, full)}"
        )


if __name__ == "__main__":
    main()
