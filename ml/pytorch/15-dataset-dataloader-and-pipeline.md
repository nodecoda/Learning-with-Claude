# Ch 15 — Dataset、Sampler 与 DataLoader

> **目标**：把「样本怎么取」和「样本怎么攒成 batch」拆开理解：能用自定义 `Dataset` / `IterableDataset`、`Sampler`、`BatchSampler` 和 `collate_fn` 组织数据管线，知道 `DataLoader` 在多 worker 下如何调度、种子怎么隔离、顺序怎么保证，并能定位常见的重复样本与报错。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。多进程部分在本机实测；Linux 下 Python 3.14 的默认 multiprocessing 启动方式为 `forkserver`。CUDA 张量放进 Dataset、`pin_memory` 在真实 GPU 上的加速效果本机未测，标 `guided`。

## 为什么需要这个？

训练循环里真正昂贵的不总是矩阵乘。读图、解码 JPEG、分词、随机裁剪、拼接变长序列，这些工作在 CPU 上往往比一个小模型的前向更慢；如果全部串行写在训练循环里，GPU 或 CPU 的算力会大段空转。

更早的做法是把所有样本预加载成一个大张量，或者每轮手写 `for i in range(0, N, B)`、手写 `random.shuffle(indices)`、手写 `torch.stack([...])`。样本小且能全部放进内存时，这个做法直接有效；一旦数据需要在线读取、样本长度不一致、要做数据增强，或者读取本身成为瓶颈，手写循环就会同时承担四件事：

- 定义「第 i 个样本是什么」；
- 决定这一轮按什么顺序、以什么分组访问样本；
- 把若干样本合并成一个 batch（补零、堆叠、打包 metadata）；
- 把读取/合并放到多个进程里，并与主训练循环同步。

PyTorch 把这四件事拆成四个可替换的部件：**Dataset**（样本集合）、**Sampler**（索引顺序）、**BatchSampler**（把索引分成 batch）、**collate_fn**（把样本列表变成 batch 张量）。`DataLoader` 则是调度器：把前三个部件组合起来，决定在单进程还是多进程里执行 `__getitem__` 与 collate。

这种拆分解决的核心问题是**组合爆炸**：`Dataset` 不需要知道 batch size，`Sampler` 不需要知道样本长什么样，`collate_fn` 不需要知道数据从磁盘还是内存来。于是一个带权重采样的不定长文本数据集，与一个顺序读取的定长图像数据集，可以复用同一套 `DataLoader` 和 worker 调度逻辑。

这一章是 Part 3 的训练系统入口：Ch 12 讲了 `nn.Module` 怎么组织参数，Ch 14 讲了权重如何序列化；接下来先搞清楚一个 batch 是怎样从数据集流到训练循环里的，Ch 16 再讨论拿到 batch 后 loss 与优化器怎么更新参数。

## 先建立直觉

先看 Map-style 数据集的管线：

```
Dataset.__getitem__(i)      每个 i 产出样本（tensor / tuple / dict / 自定义对象）
        ▲
        │ 索引从哪来？
Sampler(i)                  一轮产出索引序列：0,1,2... 或随机排列
        │
        ▼
BatchSampler                 把索引流切成 [0,1,2,3], [4,5,6,7], ...
        │
        ▼
DataLoader                  把每个索引 batch 交给 fetcher
        │
        ├── num_workers=0：主进程直接 fetch + collate
        └── num_workers>0：index_queue → worker 进程（fetch + collate）→ data_queue → 主进程
        │
        ▼
next(iter(dataloader))      主进程拿到 collate 后的 batch
```

另一个分支是 `IterableDataset`：它不按索引取样本，而是直接 `__iter__()` 产出样本流。它不需要 `Sampler`，也没有 `__len__` 保证；分片逻辑要由数据集自己在 `__iter__` 里用 `get_worker_info()` 完成。

```
IterableDataset.__iter__()
   │  每个 worker 各自调用一次 __iter__()
   ├── 不读 get_worker_info()：每个 worker 都从头遍历 → 样本翻倍
   └── 读 get_worker_info()：按 worker_id/num_workers 切分 → 每个样本一次
```

## Dataset 协议与 Sampler：把“取哪个样本”和“怎么取”分开

`Dataset` 的最小协议是 `__getitem__` 返回单个样本，外加可选的 `__len__` 返回样本数（`len(dataloader)` 与 `RandomSampler` 需要它）。`TensorDataset` 是内置实现：它把若干张量按第 0 维对齐，`__getitem__(i)` 返回每个张量在第 `i` 行的切片。自定义 Dataset 实现同样的接口即可。完整脚本见 [`code/15_01_dataset_and_samplers.py`](./code/15_01_dataset_and_samplers.py)。

```python
import torch
from torch.utils.data import (
    BatchSampler, DataLoader, Dataset,
    RandomSampler, SequentialSampler, WeightedRandomSampler,
)

class LabeledDataset(Dataset):
    def __init__(self, xs, ys):
        self.xs, self.ys = xs, ys
    def __len__(self):
        return len(self.xs)
    def __getitem__(self, idx):
        return self.xs[idx], self.ys[idx]

ds = LabeledDataset(torch.arange(10, dtype=torch.float32).reshape(5, 2), torch.arange(5))
print("len:", len(ds), "item[0]:", ds[0], "item[-1]:", ds[-1])

ds10 = torch.utils.data.TensorDataset(torch.arange(10))
print("sequential:", list(SequentialSampler(ds10)))
g = torch.Generator().manual_seed(7)
print("random(gen=7):", list(RandomSampler(ds10, generator=g)))
print("drop_last=True:", list(BatchSampler(SequentialSampler(ds10), 4, drop_last=True)))
print("drop_last=False:", list(BatchSampler(SequentialSampler(ds10), 4, drop_last=False)))

wg = torch.Generator().manual_seed(0)
w = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
ws = WeightedRandomSampler(w, num_samples=200, replacement=True, generator=wg)
counts = torch.bincount(torch.tensor(list(ws)), minlength=7)
print("weighted counts:", counts.tolist())

dl = DataLoader(ds, batch_size=2, shuffle=False)
batch = next(iter(dl))
print("batched shapes:", [tuple(t.shape) for t in batch], "dtypes:", [t.dtype for t in batch])
print("batch_size=None first:", next(iter(DataLoader(ds, batch_size=None))))
```

本机实测输出：

```text
len: 5 item[0]: (tensor([0., 1.]), tensor(0)) item[-1]: (tensor([8., 9.]), tensor(4))
sequential: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
random(gen=7): [5, 0, 3, 4, 1, 7, 9, 6, 8, 2]
drop_last=True: [[0, 1, 2, 3], [4, 5, 6, 7]]
drop_last=False: [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
weighted counts: [0, 0, 0, 0, 0, 99, 101]
batched shapes: [(2, 2), (2,)] dtypes: [torch.float32, torch.int64]
batch_size=None first: [tensor([0., 1.]), tensor(0)]
```

逐项读：

- 自定义 Dataset 的 `item[-1]` 返回最后一个样本，是因为 `self.xs[idx]` 直接用了张量的负索引；`Dataset` 本身不对负索引做特殊处理。做自定义映射（比如从文件路径列表取文件）时要明确是否支持负索引。
- `SequentialSampler` 只产出整数索引，不碰样本数据。`RandomSampler(generator=g)` 固定 `g` 后顺序可复现：`[5, 0, 3, ...]`；在 2.16 里 `DataLoader(..., shuffle=True, generator=g)` 内部用的就是 `RandomSampler` 加 `random_`，因此主进程采样顺序与 `num_workers` 无关。
- `BatchSampler` 的 `drop_last` 决定末尾不足一个 batch 的索引是否保留：`drop_last=True` 丢掉 `[8, 9]`，`drop_last=False` 保留。
- `WeightedRandomSampler` 的 `weights` 是每个样本被抽到的相对权重；本例前五个样本权重为 0、后两个为 1，抽 200 次得到 `[0, 0, 0, 0, 0, 99, 101]`。权重为零的样本不会出现；若 `replacement=False`，`num_samples` 不能超过非零权重样本数。
- `DataLoader` 默认 `collate_fn=default_collate`。本例 Dataset 返回 tuple，默认 collate 会把 tuple 里每个位置分别沿新 batch 维堆叠，于是得到形状 `(2, 2)` 的特征和 `(2,)` 的标签；类型也保留下来：`float32` 与 `int64`。
- `batch_size=None` 关闭自动成批（`auto_collation=False`），默认 collate 变成 `default_convert`：样本里的张量不会加 batch 维，tuple 被转换成长度为 2 的 list。后面的 IterableDataset 示例也用了 `batch_size=None`，所以它产出的是 Python `int`，而不是单元素张量。

`RandomSampler` 的 `replacement=True` 时还能配合 `num_samples` 做有放回抽样；`WeightedRandomSampler` 常用于类别不平衡。注意权重不是概率归一化要求，PyTorch 会按权重总和归一化抽样，但 `num_samples` 决定一轮产出多少个索引。

## 默认 collate、变长序列与自定义 collate_fn

`default_collate` 的规则可以概括为：把 batch 列表里的每个元素按结构对齐，然后对叶子值做堆叠或转张量。对 tensor、数值、bool、list/tuple、dict 都有一套确定规则；字符串不在默认支持范围，变长张量也无法直接 stack。完整脚本见 [`code/15_02_dataloader_pipeline.py`](./code/15_02_dataloader_pipeline.py)。

```python
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

class RecordDataset(Dataset):
    def __init__(self, n=8): self.n = n
    def __len__(self): return self.n
    def __getitem__(self, idx):
        return {"id": idx, "seq": torch.arange(1, (idx % 3) + 2, dtype=torch.float32)}

def collate_pad(batch):
    max_len = max(len(item["seq"]) for item in batch)
    seqs = torch.zeros(len(batch), max_len)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for row, item in enumerate(batch):
        n = len(item["seq"])
        seqs[row, :n] = item["seq"]
        mask[row, :n] = True
    return torch.tensor([item["id"] for item in batch]), seqs, mask

class RangeIterable(IterableDataset):
    def __init__(self, start, end): self.start, self.end = start, end
    def __iter__(self):
        info = get_worker_info()
        start = self.start if info is None else self.start + info.id
        step = 1 if info is None else info.num_workers
        return iter(range(start, self.end, step))

class Unsharded(IterableDataset):
    def __iter__(self):
        yield from range(8)

def main():
    ds = RecordDataset()
    ids, seqs, mask = collate_pad([ds[i] for i in range(3)])
    print("custom collate ids:", ids.tolist())
    print("seqs:", seqs.tolist())
    print("mask:", mask.tolist())
    try:
        next(iter(DataLoader(ds, batch_size=3)))
    except RuntimeError as exc:
        print("default collate:", str(exc).splitlines()[0])
    print("iterable sharded workers=2:", sorted(DataLoader(RangeIterable(0, 8), batch_size=None, num_workers=2)))
    vals = list(DataLoader(Unsharded(), batch_size=None, num_workers=2))
    print("iterable unsharded len:", len(vals), "counts:", [vals.count(i) for i in range(8)])

if __name__ == "__main__":
    main()
```

本机实测输出：

```text
custom collate ids: [0, 1, 2]
seqs: [[1.0, 0.0, 0.0], [1.0, 2.0, 0.0], [1.0, 2.0, 3.0]]
mask: [[True, False, False], [True, True, False], [True, True, True]]
default collate: stack expects each tensor to be equal size, but got [1] at entry 0 and [2] at entry 1
iterable sharded workers=2: [0, 1, 2, 3, 4, 5, 6, 7]
iterable unsharded len: 16 counts: [2, 2, 2, 2, 2, 2, 2, 2]
```

`collate_pad` 做了三件事：求出当前 batch 的最大序列长度（示例里因为 `idx % 3` 最大为 2，长度在 1 到 3 之间），把每条序列写进左侧对齐的零矩阵，再生成 bool mask 标出真实 token。补零长度是「本 batch 内最大值」而不是全局最大值，因此不同 batch 的 `seqs` 形状可能不同；下游模型或 loss 要能处理这个变化，或者把长度固定到全局上限。

`default_collate` 直接 stack 变长张量时抛出的错误是 `RuntimeError: stack expects each tensor to be equal size, but got [1] at entry 0 and [2] at entry 1`。这个信息同时给出了冲突的两条样本的 rank 和 shape，定位时比笼统的 shape mismatch 更有用。

`IterableDataset` 的分片结果对照很清楚：

- `RangeIterable` 在 `__iter__` 里读取 `get_worker_info()`，用 `worker_id` 与 `num_workers` 做步长分片，两个 worker 合计恰好产出 `0..7` 各一次。
- `Unsharded` 没有读 worker 信息，每个 worker 都从头 `yield from range(8)`，总长度变成 16，每个值出现 2 次；这就是多 worker 下重复样本与 epoch 变长的直接来源。

## 底层机制：DataLoader 迭代器如何调度 worker

以 `num_workers>0` 为例，`torch/utils/data/dataloader.py` 里的 `_MultiProcessingDataLoaderIter` 把一次 `for batch in loader` 变成生产者—消费者流水线（源码见 [v2.16.0 dataloader.py](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py)）：

```
主进程                                   worker 进程（每个有自己的 dataset copy / iterator）
  │
  │ sampler 产生 batch 索引
  │ _next_index() → index_queue.put((idx, index))
  ├───────────────────────────────► index_queue
  │                                      │
  │                                      ▼
  │                                fetcher.fetch(index)
  │                                  Map-style: [dataset[i] for i in index]
  │                                           然后 collate_fn(samples)
  │                                  Iterable: next(dataset_iter) ... 然后 collate
  │                                      │
  │                                      ▼
  │                                data_queue.put((idx, batch))
  │◄─────────────────────────────── data_queue
  │
  │ 主进程按 idx 重排（in_order=True），yield batch
  │
  ▼
训练循环拿到 batch
```

几个对调试很关键的细节：

1. **`collate_fn` 在 worker 里执行**。`_utils/worker.py` 的 `_worker_loop` 调用 `fetcher.fetch(index)`，而 `_MapDatasetFetcher.fetch` 会先对每个索引执行 `dataset[idx]`，再调用 `collate_fn(data)`。所以自定义 collate 的耗时也计入 worker 并行度；同时 collate 里捕获的异常会被包装成 worker 异常传回主进程。
2. **主进程负责按索引重排**。`in_order=True`（默认）时，哪个 worker 先完成不重要，主进程会把结果放回该 batch 对应的位置，因此输出顺序与 sampler 一致。`in_order=False` 允许跳过慢 worker 的阻塞、乱序返回，但正如源码 docstring 警告的，会破坏可复现性，并在类别不平衡数据上可能造成数据分布偏移。
3. **主进程与 worker 的随机数状态是分开的**。`shuffle=True` 的索引顺序在主进程由 `generator` 决定，因此固定 `generator` 后 `num_workers=0` 与 `num_workers=2` 的 batch 内容完全一致。worker 进程启动时，2.16 的 `_worker_loop` 会用 `seed = base_seed + worker_id` 初始化 Python `random` 与 `torch`，并为 NumPy 设置由 `base_seed`/`worker_id` 派生的种子（源码 `torch/utils/data/_utils/worker.py`），因此每个 worker 默认拥有不同的 RNG 流；`worker_init_fn` 用于覆盖默认种子或在读取前做额外初始化。完整脚本里的 `init_worker` 把 torch 种子显式设为 `1000+worker_id`，所以 worker 0 与 worker 1 的随机数不同。
4. **`persistent_workers=True` 把 worker 生命周期延长到多次 `iter(loader)` 之间**。普通模式下每轮 `for` 结束会关闭 worker，下一轮重新创建；`persistent_workers=True` 复用它们，减少启动开销。它要求 `num_workers>0`，否则构造时报错。`prefetch_factor` 控制每个 worker 预取的 batch 数，默认值随 worker 数生效，同样要求 `num_workers>0`。
5. **Python 3.14 的 `forkserver` 会影响能 pickle 什么**。worker 通过 pickle 获取 dataset、collate_fn、`worker_init_fn` 等对象；定义在函数内部的类、lambda 或闭包会触发 `PicklingError`。本机实测在 `num_workers=2` 下使用函数内局部类会抛出 `PicklingError: Can't pickle local object ...`；另外，主模块会被 worker 重新 import，所有顶层副作用（打印、打开文件、启动进程）都应放进 `if __name__ == "__main__":` 或函数里。

## 多 worker、种子与 IterableDataset 实测

下面把数据顺序、worker 归属、种子隔离和资源复用放到一个可复现的脚本里。[`code/15_02_dataloader_pipeline.py`](./code/15_02_dataloader_pipeline.py) 的核心输出如下（节选）：

```text
[init_worker] worker_id=1 info.id=1 seed=1001
[init_worker] worker_id=0 info.id=0 seed=1000
workers rows: [[0.0, 0.0, 0.3189346194267273], [1.0, 0.0, 0.6135610938072205], [2.0, 1.0, 0.395438015460968], [3.0, 1.0, 0.15935570001602173], [4.0, 0.0, 0.44177669286727905], [5.0, 0.0, 0.2580375671386719]]
persistent pass1: [[0.0, 0.0], [1.0, 1.0]] pass2: [[0.0, 0.0], [1.0, 1.0]] same workers: True
```

读法：

- `workers rows` 每行依次是 `[样本索引, worker_id, worker 内随机数]`：索引 0、1、4、5 落在 worker 0，2、3 落在 worker 1。批次之间的顺序仍按索引递增排列，这是 `in_order=True` 的效果；worker 分配是主进程按轮询把 batch 任务发到各 worker 的自然结果。
- `init_worker` 打印顺序是 worker 1 先于 worker 0，说明 worker 启动完成顺序不保证与 id 顺序一致；不要依赖 init 日志的顺序做断言。
- 两个 worker 的随机数分别来自自定义种子 1000/1001，数值不同且稳定；即使不传 `worker_init_fn`，2.16 也会按 `base_seed + worker_id` 为 Python `random`、`torch` 与 NumPy 初始化每 worker 独立的种子，因此不同 worker 默认不共享同一条 RNG 流。`worker_init_fn` 的作用是把默认种子改成你指定的值，或在数据集迭代前初始化其它库；只要固定 `generator` 与 worker 数，worker 内随机数在重跑时可复现（本机实测）。
- `persistent_workers=True` 的脚本里两轮迭代都看到相同的 worker 分配，说明 worker 被复用；`prefetch_factor=2` 允许每个 worker 提前准备两个任务。

`IterableDataset` 的另一个常见问题是 `drop_last` 与长度语义。对 Map-style 数据集，`drop_last=True` 精确丢掉最后一个不完整 batch；对 IterableDataset，只是在每个 worker 的流末尾按 batch 内剩余数量决定是否丢弃；`DataLoader` 文档里的 `len(dataloader)` 对 IterableDataset 只是基于 `len(dataset)` 的估计，且数据集没有 `__len__` 时直接不可用。本机 `code/15_03_dataloader_errors.py` 实测 `len(DataLoader(Stream(), batch_size=None))` 抛出 `TypeError: object of type 'Stream' has no len()`，说明 `len()` 不是 IterableDataset 的通用能力。

## 错误与边界：真实报错

[`code/15_03_dataloader_errors.py`](./code/15_03_dataloader_errors.py) 把所有常见构造错误集中跑了一遍。以下脚本本身可独立运行：

```python
import warnings
import torch
from torch.utils.data import DataLoader, Dataset, SequentialSampler, TensorDataset

class BadDataset(Dataset):
    def __len__(self): return 4
    def __getitem__(self, idx):
        if idx == 2: raise ValueError(f"bad sample at {idx}")
        return idx

def main():
    ds = TensorDataset(torch.arange(6))
    sampler = SequentialSampler(ds)
    try:
        DataLoader(ds, batch_size=2, shuffle=True, sampler=sampler)
    except ValueError as exc:
        print("shuffle+sampler:", exc)
    for label, kw in [
        ("batch_size=0", {"batch_size": 0}),
        ("persistent_workers", {"num_workers": 0, "persistent_workers": True}),
        ("prefetch_factor", {"num_workers": 0, "prefetch_factor": 2}),
    ]:
        try:
            DataLoader(ds, **kw)
        except ValueError as exc:
            print(f"{label}:", exc)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batches = [b[0].tolist() for b in DataLoader(ds, batch_size=2, pin_memory=True)]
    print("pin_memory batches:", batches, "warn:", str(caught[0].message).splitlines()[0])
    try:
        torch.tensor([1.0]).pin_memory()
    except RuntimeError as exc:
        print("Tensor.pin_memory:", exc)
    print("drop_last empty:", len(list(DataLoader(ds, batch_size=10, drop_last=True))))
    try:
        list(DataLoader(BadDataset(), batch_size=2, num_workers=2))
    except ValueError as exc:
        print("worker error:", str(exc).splitlines()[0])

if __name__ == "__main__":
    main()
```

本机实测输出：

```text
shuffle+sampler: sampler option is mutually exclusive with shuffle
batch_size=0: batch_size should be a positive integer value, but got batch_size=0
persistent_workers: persistent_workers option needs num_workers > 0
prefetch_factor: prefetch_factor option could only be specified in multiprocessing.let num_workers > 0 to enable multiprocessing, otherwise set prefetch_factor to None.
pin_memory batches: [[0, 1], [2, 3], [4, 5]] warn: 'pin_memory' argument is set as true but no accelerator is found, then device pinned memory won't be used.
Tensor.pin_memory: Cannot access accelerator device when none is available.
drop_last empty: 0
worker error: Caught ValueError in DataLoader worker process 1.
```

字段含义与判断方式：

- `shuffle=True` 与显式 `sampler` 互斥，构造函数直接抛 `ValueError`。想自定义采样器就不要同时设置 `shuffle`；想随机顺序就让 `DataLoader` 自己创建 `RandomSampler`。
- `batch_size=0`、`num_workers=0` 搭配 `persistent_workers=True`、`num_workers=0` 搭配 `prefetch_factor` 都是构造期参数错误，不会等到迭代时才暴露。注意 `prefetch_factor` 的报错原文在 `multiprocessing.let` 处少了一个空格（`multiprocessing. let` 被截成连写），这是 2.16.0 消息原文，做字符串匹配时不要自行加空格。
- `pin_memory=True` 在无加速器的 CPU-only wheel 上**只警告并继续**：DataLoader 把 `_pin_memory` 置为 `False`，后续批次照常产出。直接调用 `Tensor.pin_memory()` 才会抛 `RuntimeError: Cannot access accelerator device when none is available.`。不要把这两件事混为一谈；在真实 GPU 环境里，DataLoader 的 `pin_memory=True` 才会真正分配 page-locked memory 并配合 `non_blocking` 传输（详见 Ch 07 的 guided 部分）。
- `drop_last=True` 且 `batch_size > len(dataset)` 时不会报错，只会得到 0 个 batch；循环里要能接受空 loader，或在上层先断言 `len(dataset) >= batch_size`。
- worker 内抛出的 `ValueError` 会被包装并附上原始 traceback，主进程捕获到的首行是 `Caught ValueError in DataLoader worker process 1.`；真正异常行在后续的 `Original Traceback` 段里。排查时不要把首行当成唯一的错误信息。
- 在 Python 3.14 的 `forkserver` + `num_workers>0` 下，函数内定义的 Dataset 类还会触发 `PicklingError`；把 Dataset、collate_fn、worker_init_fn 放到模块顶层，并保留 `if __name__ == "__main__":` 入口，能避免大部分启动失败。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用情境 |
|---|---|---|---|
| `num_workers=0` | 无进程启动成本、顺序与调试简单、异常直接 | 数据读取与 collate 阻塞主循环 | 小数据、调试、Windows/macOS 启动受限、GPU 计算很快但数据很少时 |
| `num_workers>0` | 读取/collate 与计算重叠 | 进程启动与 pickle 约束、worker RNG 要单独设、调试更难 | 图像解码、分词、在线增强等 CPU 重数据管线 |
| `persistent_workers=True` | 跨 epoch 复用 worker，减少启动抖动 | worker 长期占用内存/句柄；leak 更明显 | 多 epoch 训练、每个 worker 初始化成本高 |
| Map-style `Dataset` | 支持随机访问、`shuffle`/Sampler 直接可用、长度明确 | 需要可按索引访问的数据源 | 内存数组、文件路径列表、可随机读的索引存储 |
| `IterableDataset` | 适合流式/不确定长度数据 | 无 `len` 保证；必须自己分片；`shuffle` 受限 | 日志流、大型文本分片、数据库游标 |
| 默认 `collate_fn` | 零配置、覆盖 tensor/数值/字典/列表 | 不处理变长张量、字符串、自定义对象 | 定长张量、简单 tuple/dict 样本 |
| 自定义 `collate_fn` | 可以 pad、拼接、生成 mask、做 label 变换 | 在 worker 中执行，耗时计入数据管线 | NLP 变长序列、检测框、图 batch |
| `batch_size=None` | 不做自动成批，直接拿样本或流式 batch | 训练循环需自行处理 batch 结构；无 `BatchSampler` | IterableDataset 产出自定义 batch、调试单个样本 |

选择顺序通常是：先让 `num_workers=0` 跑通并记录每个 batch 的形状与类型；数据读取成为瓶颈后再加 worker，并用固定 `generator` 对比 `num_workers=0` 与 `num_workers=2` 的 batch 序列是否一致。若两者不一致，优先检查：`shuffle` 是否用了固定 generator、Dataset 是否依赖全局 RNG、collate 是否在 worker 里引入了随机性。

## 踩雷集锦

1. **以为 `num_workers` 会自动去重**：多个 worker 只是在并行调用同一个 Dataset 的 `__getitem__`；Map-style 的去重/划分由 Sampler 保证，`IterableDataset` 则必须自己在 `__iter__` 里根据 `get_worker_info()` 分片，否则每个 worker 都会从头产出全部样本（上一节实测 `len=16`、每个值出现两次）。
2. **把 `shuffle=True` 和自定义 `sampler` 一起传**：两者控制同一件事，构造函数抛 `ValueError: sampler option is mutually exclusive with shuffle`。要么用 `shuffle=True`，要么传 `sampler` 并保持 `shuffle=False`。
3. **以为 worker 直接继承主进程的 RNG 状态**：主进程用 `generator` 决定索引顺序；worker 的 RNG 由 `_worker_loop` 按 `base_seed + worker_id`（NumPy 另有派生种子）分别初始化，不会继承主进程当前随机序列。数据集里应只使用 worker 内 RNG；若用第三方库或需要在 `__iter__` 前初始化，就在 `worker_init_fn` 中显式设种子。
4. **把 CUDA 张量放进 Dataset 的 `__getitem__`**：worker 是独立进程；在 Dataset 中调用 `.cuda()` 会触发 CUDA 初始化，而 fork/forkserver 与 CUDA runtime 的交互在 GPU 环境中容易报错或复制显存上下文。正确做法是 Dataset 返回 CPU 张量，主进程拿到 batch 后再 `.to(device, non_blocking=True)`（CUDA 部分 `guided`，详见 Ch 07）。
5. **把 `Dataset` 或 `collate_fn` 写成局部类/lambda**：`num_workers>0` 需要把对象 pickle 给 worker；函数内定义的类在 Python 3.14 的 forkserver 下会抛出 `PicklingError: Can't pickle local object`。把它们定义在模块顶层。
6. **把 `pin_memory=True` 当作在 CPU 上也能提速**：本机 CPU-only 环境只发出一条 UserWarning 并禁用 pinning，不会加速；只有真实 CUDA 设备上，page-locked memory 配合异步 H2D 拷贝才有意义。训练代码里也不要对每个 batch 重复 `.pin_memory()`。
7. **把 `DataLoader` 的 `__getitem__` 返回值当成已 detach / 只读的副本**：DataLoader 只保证按索引取样和 collate；如果 Dataset 返回的是底层张量的视图，样本可能共享存储。训练时对 batch 做原地修改（例如就地归一化）前，确认是否会影响下一个 epoch 读到的原始数据；必要时 `.clone()`。
8. **在验证/训练循环里忽略 `drop_last=True` 的尾部丢弃**：`drop_last=True` 会丢掉最后一个不完整 batch，小数据集上可能连一个 batch 都不剩；对 BatchNorm 等依赖 batch 统计的层，最后一个 batch 过小也会改变更新方差。需要保留尾部时用 `drop_last=False`，并确保模型能处理 batch size 1。

## 进阶：再往深一层

**`in_order=False` 的代价与收益。** 默认 `in_order=True` 下，主进程按 index 重排结果，慢 worker 会阻塞后续 batch 的产出；`in_order=False` 让任意就绪的 batch 先返回，能减少尾部等待，但输出顺序不再与 sampler 一致，训练数据的遍历顺序也会随调度变化。做可复现实验或需要严格 epoch 语义时保持默认；只有数据读取耗时方差极大、且模型不在意 batch 顺序时才考虑关闭，并固定 `generator` 与 worker 数。

**`timeout` 与 worker 异常。** `timeout` 是等待一个 batch 的超时秒数。如果某个 worker 卡死（例如阻塞在磁盘或网络），主进程会抛出 `DataLoader worker (pid(s) ...) is killed by signal` 或超时错误。调试 worker 卡死时先把 `num_workers=0` 复现，再逐步开到 1、2，确认问题来自数据源还是并行调度。

**共享内存与 IPC。** worker 把 collate 后的批数据经队列传回主进程，PyTorch 对张量使用共享内存机制减少拷贝（`torch.multiprocessing` 的 reduction 实现）。你在 worker 中返回自定义对象、numpy 数组或大量 Python 容器时，序列化成本可能抵消并行收益。把 batch 尽量组织成紧凑的 CPU tensor，是工程上常见的选择。关于 CUDA tensor 在进程间传递与 `share_memory_()` 的细节，本机无 GPU 未实测，属 `guided`，可结合 Ch 07 与 Ch 24 阅读。

**与训练系统其余部分的连接。** DataLoader 只负责「把样本变成 batch」，不负责把 batch 搬到 GPU、不负责 `zero_grad()`、也不负责记录样本元数据。Ch 17 会把 batch 消费端补全（`train()/eval()`、梯度累积、AMP、scheduler）；Ch 18 会讨论如何把 DataLoader 的随机状态纳入 checkpoint，做到断点恢复后数据顺序一致。

## 动手练习

1. 把 [`code/15_01_dataset_and_samplers.py`](./code/15_01_dataset_and_samplers.py) 里的 `RandomSampler` 改成 `replacement=False, num_samples=20`，观察 `ValueError` 或长度限制；再改成 `replacement=True`，验证一轮样本是否可能重复。
2. 给 `LabeledDataset` 加一个字符串字段（例如样本文件名），用默认 `DataLoader` 迭代，记录真实的 `TypeError`；然后写一个 `collate_fn` 把字符串保留为 list，验证输出结构。
3. 在 `IterableDataset` 中分别实现「不分片」「按 worker_id 取模分片」「按连续区间分片」三种版本，在 `num_workers=2` 下用 `Counter` 统计每个索引出现次数，说明哪种分片在 worker 负载不均时更稳。
4. 构造一个固定 `generator` 的 `DataLoader(shuffle=True, num_workers=2)`，把 worker 数改成 4，重复运行三次，比较每个 epoch 的 batch 索引序列是否一致；再故意不传 `generator`，记录差异。
5. 用 `timeout=0.01` 搭配一个 `time.sleep(0.5)` 的 Dataset，观察 `DataLoader` 的真实超时异常（提示：在 worker 里卡住时看主进程抛出的消息），然后改回 `num_workers=0` 对比行为。

## 本章重点整理

- Map-style 数据集的链路是 `Dataset`（样本）→ `Sampler`（索引）→ `BatchSampler`（索引 batch）→ `DataLoader`（调度 + collate）。四者独立，替换其中一个不影响其余三个。
- `collate_fn` 在 worker 中执行；默认 `default_collate` 对定长张量/数值/容器自动堆叠，变长张量会抛 `RuntimeError: stack expects each tensor to be equal size`，需要自定义 pad/mask。
- `num_workers>0` 时主进程用 `generator` 决定索引顺序，worker 负责 fetch + collate 并通过队列返回；`in_order=True`（默认）会重排以保证与 sampler 一致，`in_order=False` 会破坏顺序与可复现性。
- `IterableDataset` 没有 `len` 保证，多 worker 时必须用 `get_worker_info()` 显式分片，否则样本数按 worker 数倍增。
- Python 3.14 默认 `forkserver` 要求 Dataset/collate 可 pickle、主模块有 `__main__` 保护；局部类会触发 `PicklingError`。
- CPU-only 环境下 `DataLoader(pin_memory=True)` 只警告并禁用；`Tensor.pin_memory()` 抛 `RuntimeError`。GPU 上的实际 pinning 行为标 `guided`。

## 自我检核

- [ ] 能不看笔记画出从 `Dataset.__getitem__` 到 `collate_fn` 的数据流，并指出 `collate_fn` 在 `num_workers>0` 时运行在哪个进程。
- [ ] 解释为什么 `shuffle=True, generator=g` 时 `num_workers=0` 和 `num_workers=2` 的 batch 内容一致，而 worker 内的 `torch.rand` 不一致。
- [ ] 给出一个 `IterableDataset` 在 2 个 worker 下重复样本的最小复现，并写出正确分片的 `__iter__`。
- [ ] 能说出 `default_collate` 遇到变长张量时的真实错误类型与消息核心，以及自定义 collate 至少要补哪两样东西（padding 与 mask）。
- [ ] 能解释 `drop_last=True` 在小数据集上的边界行为，以及为什么 `batch_size=None` 时样本不会被加 batch 维。
- [ ] 能说出 `pin_memory=True` 在 CPU-only 和 CUDA 环境下的差异，并指出哪部分需要上机验证。

## 延伸阅读

- **[PyTorch Docs — torch.utils.data](https://docs.pytorch.org/docs/2.16/data.html)**
  - **读哪里**：`Dataset`、`IterableDataset`、`DataLoader`、`Sampler`、`BatchSampler`、`collate_fn` 的 API 说明与参数默认值；尤其对照 `DataLoader` 的 `num_workers`、`persistent_workers`、`prefetch_factor`、`pin_memory` 小节。
  - **能学到什么 / 关联**：本章实测的参数约束（互斥、`num_workers>0` 才能用 `persistent_workers` 等）都能在该页找到对应说明；遇到版本默认值差异时以本机 2.16 实测与文档并读。

- **[PyTorch Docs — DataLoader](https://docs.pytorch.org/docs/2.16/data.html#torch.utils.data.DataLoader)**
  - **读哪里**：构造参数表、`__iter__` 行为、`in_order` 的警告、`pin_memory` 与 accelerator 的说明。
  - **能学到什么 / 关联**：本章的迭代器时序图与你能在本页读到的调度约束互补；`in_order=False` 的 docstring 警告直接解释了为什么不建议在可复现训练里默认关闭它。

- **[PyTorch Docs — IterableDataset](https://docs.pytorch.org/docs/2.16/data.html#torch.utils.data.IterableDataset)**
  - **读哪里**：`__iter__` 的语义、`get_worker_info()` 的用法示例、多 worker 下分片的说明。
  - **能学到什么 / 关联**：本章的 `RangeIterable` 与 `Unsharded` 对照，就是该文档「每个 worker 独立迭代」规则的最小复现；流式数据或按 shard 读取的文本/日志管线都应先读这一节。

- **[PyTorch Docs — Multiprocessing best practices](https://docs.pytorch.org/docs/2.16/notes/multiprocessing.html)**
  - **读哪里**：`torch.multiprocessing` 的启动方式、共享内存、张量 IPC 与注意事项。
  - **能学到什么 / 关联**：解释为什么 worker 里不能随意持有 CUDA 上下文、为什么返回张量比返回 Python 对象更省通信成本；本机无 GPU，CUDA 相关段落按 `guided` 阅读，但 CPU 共享内存部分可直接验证。

- **[PyTorch 源码 v2.16.0 — torch/utils/data/dataloader.py](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/utils/data/dataloader.py)**
  - **读哪里**：`DataLoader.__init__` 里的参数校验、`_SingleProcessDataLoaderIter` 与 `_MultiProcessingDataLoaderIter` 的 `_next_data` / `_process_data`、以及 `_index_sampler` 的选择逻辑。
  - **能学到什么 / 关联**：本章「哪些错误在构造期抛、哪些在迭代期抛」「collate 在 worker 中执行」「主进程按 idx 重排」的结论都来自这段源码，适合在调试时对照行号读。

DataLoader 把 batch 送到了训练循环手里，但拿到 logits 和标签之后，loss 该怎么算、优化器如何根据梯度更新参数、参数组和历史状态如何保存，是下一步要解决的问题。

→ [Ch 16 — 损失函数与优化器](./16-loss-and-optimizers.md)
