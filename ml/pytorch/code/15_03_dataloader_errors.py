from __future__ import annotations

import warnings

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, SequentialSampler, TensorDataset, get_worker_info


class BadDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: int):
        if idx == 2:
            raise ValueError(f"bad sample at {idx}")
        return idx


class Stream(IterableDataset):
    def __iter__(self):
        yield from range(4)


def main() -> None:
    ds = TensorDataset(torch.arange(6))
    sampler = SequentialSampler(ds)

    cases = [
        ("shuffle + sampler", lambda: DataLoader(ds, batch_size=2, shuffle=True, sampler=sampler)),
        ("batch_size=0", lambda: DataLoader(ds, batch_size=0)),
        ("persistent_workers w/o workers", lambda: DataLoader(ds, num_workers=0, persistent_workers=True)),
        ("prefetch_factor w/o workers", lambda: DataLoader(ds, num_workers=0, prefetch_factor=2)),
    ]
    for name, fn in cases:
        try:
            fn()
        except Exception as exc:
            print(f"{name}: {type(exc).__name__}: {exc}")

    # 默认 collate 对变长张量报错
    class VarLen(Dataset):
        def __len__(self): return 2
        def __getitem__(self, i): return torch.arange(i + 1, dtype=torch.float32)

    try:
        next(iter(DataLoader(VarLen(), batch_size=2)))
    except Exception as exc:
        print(f"variable-length default collate: {type(exc).__name__}: {exc}")

    # 主进程没有 worker 信息；IterableDataset 没有 len
    print("main get_worker_info():", get_worker_info())
    try:
        len(DataLoader(Stream(), batch_size=None))
    except Exception as exc:
        print(f"len(IterableDataset loader): {type(exc).__name__}: {exc}")

    # 本机 CPU-only wheel：DataLoader(pin_memory=True) 只警告并继续；tensor.pin_memory() 才报错
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pinned_loader = DataLoader(ds, batch_size=2, pin_memory=True)
        batches = [b[0].tolist() for b in pinned_loader]
    msg = str(caught[0].message).splitlines()[0] if caught else "no warning"
    print("DataLoader pin_memory=True on CPU:", batches, "warning:", msg)
    try:
        torch.tensor([1.0]).pin_memory()
    except Exception as exc:
        print(f"Tensor.pin_memory() on CPU-only: {type(exc).__name__}: {exc}")

    # drop_last 丢掉全部样本时不会报错，只是空 loader
    dl = DataLoader(ds, batch_size=10, drop_last=True)
    print("drop_last empty batches:", len(list(dl)))

    # worker 内异常会被包装并原样 reraise，带原始 traceback
    try:
        list(DataLoader(BadDataset(), batch_size=2, num_workers=2))
    except Exception as exc:
        first_line = str(exc).splitlines()[0]
        print(f"worker exception: {type(exc).__name__}: {first_line}")

    # Python 3.14 + forkserver：local class 不可 pickle，num_workers>0 会失败
    class LocalDataset(Dataset):
        def __len__(self): return 2
        def __getitem__(self, idx): return idx

    try:
        list(DataLoader(LocalDataset(), batch_size=1, num_workers=2))
    except Exception as exc:
        print(f"local class num_workers=2: {type(exc).__name__}: {str(exc).splitlines()[0]}")


if __name__ == "__main__":
    main()
