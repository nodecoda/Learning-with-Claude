from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info


class RecordDataset(Dataset):
    def __init__(self, n: int = 8) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        return {
            "id": idx,
            "seq": torch.arange(1, (idx % 3) + 2, dtype=torch.float32),
        }


def collate_pad(batch: list[dict]):
    # 变长序列：右侧补 0 到本 batch 最长长度；mask 标出真实位置
    max_len = max(len(item["seq"]) for item in batch)
    seqs = torch.zeros(len(batch), max_len)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for row, item in enumerate(batch):
        n = len(item["seq"])
        seqs[row, :n] = item["seq"]
        mask[row, :n] = True
    ids = torch.tensor([item["id"] for item in batch], dtype=torch.long)
    return ids, seqs, mask


def init_worker(worker_id: int) -> None:
    # 2.16 默认已按 base_seed + worker_id 初始化 worker RNG；这里演示用自定义种子覆盖 torch RNG
    seed = 1000 + worker_id
    torch.manual_seed(seed)
    info = get_worker_info()
    print(f"[init_worker] worker_id={worker_id} info.id={None if info is None else info.id} seed={seed}")


class NoisyDataset(Dataset):
    def __init__(self, n: int = 6) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        info = get_worker_info()
        worker = -1 if info is None else info.id
        # 记录每个样本由哪个 worker 读出（使用 worker 内随机数证明 RNG 隔离）
        noise = float(torch.rand(1))
        return torch.tensor([float(idx), float(worker), noise])


class RangeIterable(IterableDataset):
    def __init__(self, start: int, end: int) -> None:
        self.start, self.end = start, end

    def __iter__(self):
        info = get_worker_info()
        if info is None:
            start, step = self.start, 1
        else:
            # 正确分片：各 worker 只负责自己余数类别的样本
            start = self.start + info.id
            step = info.num_workers
        return iter(range(start, self.end, step))


class Unsharded(IterableDataset):
    def __init__(self, n: int = 8) -> None:
        self.n = n

    def __iter__(self):
        # 陷阱：每个 worker 都从 0 跑到 n-1，总样本数翻倍
        yield from range(self.n)


def main() -> None:
    ds = RecordDataset(8)
    default_dl = DataLoader(ds, batch_size=3)
    ids, seqs, mask = collate_pad([ds[i] for i in range(3)])
    print("custom collate:", ids.tolist(), seqs.tolist(), mask.tolist())

    try:
        next(iter(DataLoader(ds, batch_size=3)))
    except RuntimeError as exc:
        print("default collate variable length -> RuntimeError:", str(exc).splitlines()[0])

    # 固定 generator 比较 shuffle 顺序：num_workers 不影响 sampler 产生的索引顺序
    plain = torch.arange(10)
    g0 = torch.Generator().manual_seed(42)
    dl0 = DataLoader(plain, batch_size=3, shuffle=True, generator=g0, num_workers=0)
    g2 = torch.Generator().manual_seed(42)
    dl2 = DataLoader(plain, batch_size=3, shuffle=True, generator=g2, num_workers=2)
    dl0_batches = [b.tolist() for b in dl0]
    dl2_batches = [b.tolist() for b in dl2]
    print("workers=0 order:", dl0_batches)
    print("workers=2 order:", dl2_batches, "same:", dl0_batches == dl2_batches)

    # 默认 worker RNG 已按 base_seed + worker_id 隔离；worker_init_fn 可改成显式自定义种子
    dl_workers = DataLoader(NoisyDataset(6), batch_size=2, num_workers=2, worker_init_fn=init_worker)
    print("workers rows:", [row.tolist() for b in dl_workers for row in b])

    # persistent_workers + prefetch_factor：迭代两轮复用 worker
    dl_persist = DataLoader(
        NoisyDataset(4), batch_size=2, num_workers=2, persistent_workers=True, prefetch_factor=2
    )
    first_pass = [b[:, 1].tolist() for b in dl_persist]
    second_pass = [b[:, 1].tolist() for b in dl_persist]
    print("persistent pass1:", first_pass, "pass2:", second_pass, "same workers:", first_pass == second_pass)

    # IterableDataset：不 get_worker_info 分片会重复；分片后每个样本恰好一次。
    # batch_size=None 时不做 collate，DataLoader 直接产出 __iter__ 里的 Python int。
    shard0 = DataLoader(RangeIterable(0, 8), batch_size=None, num_workers=0)
    print("iterable sharded workers=0:", list(shard0))
    shard2 = DataLoader(RangeIterable(0, 8), batch_size=None, num_workers=2)
    print("iterable sharded workers=2:", sorted(shard2))

    unsharded_dl = DataLoader(Unsharded(8), batch_size=None, num_workers=2)
    vals = list(unsharded_dl)
    print("iterable unsharded workers=2: len:", len(vals), "counts:", [vals.count(i) for i in range(8)])


if __name__ == "__main__":
    main()
