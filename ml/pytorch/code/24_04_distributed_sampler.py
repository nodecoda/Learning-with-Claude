"""Ch 24 — DistributedSampler 的分片、补齐与 set_epoch。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/24_04_distributed_sampler.py
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler


class SmallDataset(Dataset):
    def __len__(self) -> int:
        return 7

    def __getitem__(self, index: int) -> int:
        return index


def main() -> None:
    dataset = SmallDataset()
    for world in (1, 2):
        for shuffle in (False, True):
            for drop_last in (False, True):
                per_rank = {}
                for rank in range(world):
                    sampler = DistributedSampler(
                        dataset,
                        num_replicas=world,
                        rank=rank,
                        shuffle=shuffle,
                        drop_last=drop_last,
                        seed=42,
                    )
                    per_rank[rank] = list(sampler)
                print(
                    f"world={world} shuffle={shuffle} drop_last={drop_last} "
                    f"num_samples={len(sampler)} -> {per_rank}"
                )

    print("set_epoch changes shuffle order (rank=0, shuffle=True, seed=42):")
    sampler = DistributedSampler(dataset, num_replicas=2, rank=0, shuffle=True, seed=42)
    for epoch in (0, 1, 2):
        sampler.set_epoch(epoch)
        print(f"  epoch={epoch}: {list(sampler)}")

    # 不调用 set_epoch 时，重复迭代得到相同顺序
    fresh = DistributedSampler(dataset, num_replicas=2, rank=0, shuffle=True, seed=42)
    first, second = list(fresh), list(fresh)
    print("without set_epoch, order repeats:", first == second, first)


if __name__ == "__main__":
    main()
