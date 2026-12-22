from __future__ import annotations

import torch
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    Dataset,
    RandomSampler,
    SequentialSampler,
    TensorDataset,
    WeightedRandomSampler,
)


class LabeledDataset(Dataset):
    """返回 (float 特征 [2], int64 标签) 的最小自定义 Dataset。"""

    def __init__(self, xs: torch.Tensor, ys: torch.Tensor) -> None:
        assert len(xs) == len(ys)
        self.xs = xs
        self.ys = ys

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, idx: int):
        return self.xs[idx], self.ys[idx]


def main() -> None:
    torch.manual_seed(0)
    ds = LabeledDataset(torch.arange(10, dtype=torch.float32).reshape(5, 2), torch.arange(5))
    print("len:", len(ds), "item[0]:", ds[0], "item[-1]:", ds[-1])
    print("tensor dataset:", TensorDataset(torch.ones(3, 1), torch.arange(3).float())[1])

    ds10 = TensorDataset(torch.arange(10))
    print("sequential:", list(SequentialSampler(ds10)))
    g = torch.Generator().manual_seed(7)
    print("random(gen=7):", list(RandomSampler(ds10, generator=g)))
    g = torch.Generator().manual_seed(7)
    print("random(replacement):", list(RandomSampler(ds10, replacement=True, num_samples=12, generator=g)))

    wg = torch.Generator().manual_seed(0)
    weights = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    wsampler = WeightedRandomSampler(weights, num_samples=200, replacement=True, generator=wg)
    counts = torch.bincount(torch.tensor(list(wsampler)), minlength=7)
    print("weighted counts:", counts.tolist())

    bs = BatchSampler(SequentialSampler(ds10), batch_size=4, drop_last=True)
    print("batch_sampler drop_last=True:", list(bs))
    bs_keep = BatchSampler(SequentialSampler(ds10), batch_size=4, drop_last=False)
    print("batch_sampler drop_last=False:", list(bs_keep))

    dl_batched = DataLoader(ds, batch_size=2, shuffle=False)
    batch = next(iter(dl_batched))
    print("batched shapes:", [tuple(t.shape) for t in batch], "dtypes:", [t.dtype for t in batch])
    dl_none = DataLoader(ds, batch_size=None)
    print("batch_size=None first:", next(iter(dl_none)))

    g = torch.Generator().manual_seed(11)
    dl_rand = DataLoader(ds10, batch_size=3, shuffle=True, generator=g)
    print("shuffle batches:", [b[0].tolist() for b in dl_rand])


if __name__ == "__main__":
    main()
