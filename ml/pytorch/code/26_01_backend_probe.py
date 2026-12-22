"""Ch 26 — 分布式后端可用性、默认 timeout 与初始化错误。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/26_01_backend_probe.py
"""
from __future__ import annotations

import datetime as dt
import os
import tempfile

import torch
import torch.distributed as dist
from torch.distributed import constants


def main() -> None:
    print(
        f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
        f"gloo={dist.is_gloo_available()} nccl={dist.is_nccl_available()} "
        f"mpi={dist.is_mpi_available()}"
    )
    print(f"default_pg_timeout={constants.default_pg_timeout}")
    print(f"default_pg_nccl_timeout={constants.default_pg_nccl_timeout}")

    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init_gloo")
        dist.init_process_group(
            "gloo",
            init_method=f"file://{init_file}",
            rank=0,
            world_size=1,
            timeout=dt.timedelta(seconds=5),
        )
        print(
            f"gloo init ok: backend={dist.get_backend()} "
            f"rank={dist.get_rank()} world={dist.get_world_size()} "
            f"initialized={dist.is_initialized()}"
        )
        dist.destroy_process_group()
        print(f"after destroy: initialized={dist.is_initialized()}")

        for backend in ("nccl", "mpi", "foo"):
            init_file = os.path.join(tmp, f"init_{backend}")
            try:
                dist.init_process_group(
                    backend,
                    init_method=f"file://{init_file}",
                    rank=0,
                    world_size=1,
                    timeout=dt.timedelta(seconds=5),
                )
                print(f"{backend}: unexpected success")
                dist.destroy_process_group()
            except Exception as exc:
                print(f"{backend}: {type(exc).__name__}: {str(exc).splitlines()[0]}")
                if dist.is_initialized():
                    dist.destroy_process_group()


if __name__ == "__main__":
    main()
