# Ch 03 — Tensor 模型：Storage、TensorImpl、dtype 与 stride

> **目标**：把 `x` 从「一个张量」拆成三层可检查的对象：Python `torch.Tensor` 包装、C++ `TensorImpl` 元数据、`StorageImpl` 缓冲区；并用 `data_ptr`、`storage_offset`、`stride`、`nbytes` 和 autograd 元数据验证「视图共享、clone 复制、meta 没有真实数据」这些语义。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。CUDA 显存管理与 pinned memory 未在本机实测，标 `guided`；CPU 上的 Tensor、Storage、meta、sparse 输出均为实测。

## 为什么需要这个？

Ch 02 里 Dispatcher 读取了 `TensorImpl::key_set_`，Ch 01 里 `x + 1.0` 最终返回了新的 Python `Tensor`。如果只把 `Tensor` 当成「一块带 shape 的内存」，下面这些现象都会变成魔法：

- `x[1:, 1:]` 和 `x.t()` 为什么没有复制 24 字节的数据，却有了新的 shape、stride 或起始地址？
- 修改 `x` 的一个切片，为什么原张量也变了？改 `x.clone()` 为什么不影响原张量？
- `x.data_ptr()` 和 `x.untyped_storage().data_ptr()` 为什么可以不同？`storage_offset()` 到底偏移了多少字节？
- `x.nbytes`、`x.untyped_storage().nbytes()` 和 `sys.getsizeof(x)` 为什么是三个不同的数字？
- 为什么 `meta` 张量能算出 shape、却读不出数值？为什么 `sparse_coo` 张量调用 `untyped_storage()` 直接报错？
- `requires_grad`、`grad_fn`、`_base`、`_version` 这些 autograd 状态放在哪里，为什么视图和原张量会同步版本号？

这些问题的共同答案是：**PyTorch 把「如何解释缓冲区」与「缓冲区本身」拆开了**。Tensor 不是一块内存的同义词；它是一份元数据 + 一个指向共享存储的句柄。理解这个拆分，后面的索引、广播、内存布局、autograd 和 `torch.compile` 才有统一的解释。

历史背景也解释了这套形状。`StorageImpl` 的源码注释直接写着：storage 概念继承自 Torch7，社区一直想把它拿掉，但因为别名、版本计数和内存所有权的关系，至今仍保留。现代 PyTorch 用 `TensorImpl` 承载 sizes/strides/offset/dtype/device/layout/dispatch key/autograd meta，用 `StorageImpl` 承载 `DataPtr` 和字节数；多个 `TensorImpl` 可以共享同一个 `StorageImpl`，从而让切片、转置、`detach` 成为零拷贝或轻量操作。

> 如果你对「Python `Tensor` 只是 C++ 对象的 wrapper」还不熟，先回看 [Ch 01 — PyTorch 全景](./01-pytorch-architecture-map.md) 的 Layer 2 与 `TensorImpl` / `StorageImpl` 小节；本章把这两个对象展开。

## 先建立直觉

把张量想成「取景框 + 底片」：底片（Storage）是一段连续字节；取景框（TensorImpl）决定从底片哪个位置开始、每个维度跨多少字节、看多大范围、按什么 dtype 解释。Python 里的 `x` 只是拿在手里的取景框遥控器。

```
Python: x = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=float32)
   │
   ▼
torch.Tensor (Python wrapper)
   │  torch._C.TensorBase / at::TensorBase
   ▼
TensorImpl
   ├─ sizes              [2, 3]
   ├─ strides            [3, 1]        (以元素为单位，不是字节)
   ├─ storage_offset     0
   ├─ numel              6
   ├─ dtype / device      float32 / cpu
   ├─ key_set             {CPU, AutogradCPU, ...}   ← Ch 02
   ├─ is_contiguous_      true
   ├─ version_counter_    shared by views
   └─ autograd_meta_      nullptr 或 requires_grad / grad_fn / base ...
   │
   └─ Storage (引用计数句柄)
         ▼
      StorageImpl
         ├─ DataPtr        data_ptr_, device, deleter
         ├─ size_bytes_    24
         ├─ resizable_
         └─ allocator_
         │
         ▼
      缓冲区 [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
```

元素 `(i, j)` 的字节地址不是 `base + (i * shape[1] + j) * element_size` 这么写死，而是：

```
element_index = storage_offset + i * stride[0] + j * stride[1]
byte_address  = storage.data_ptr + element_index * element_size
```

对连续行主序的 `(2, 3)` 张量，`stride=(3, 1)`；转置后 `shape=(3, 2)`、`stride=(1, 3)`，取景框的“行”和“列”换了步长，底片完全没动。下一节先用 Python 实测把这个图钉住。

## 核心概念：Python wrapper、TensorImpl 与 StorageImpl

三层对象的合同分别是：

| 层 | 本机对象 / API | 负责什么 | 不负责什么 |
|---|---|---|---|
| Python 表面 | `torch.Tensor`、`torch._C.TensorBase` | Python 属性、方法、`__torch_function__` 等入口 | 不拥有数据；只是 C++ 张量的包装 |
| 张量元数据 | `TensorImpl`（`at::Tensor` 通过 `intrusive_ptr<TensorImpl>` 持有） | sizes、strides、storage_offset、numel、dtype、device、layout、key set、autograd meta、version counter | 不直接拥有分配的缓冲区（它持有 `Storage` 句柄） |
| 存储与分配 | `StorageImpl`（`c10::Storage` 持有 `intrusive_ptr<StorageImpl>`） | `DataPtr`、字节数、allocator、是否可 resize | 不知道 shape、stride、autograd |

源码位置（GitHub `v2.16.0`，路径均已用 `curl` 核实）：

- `aten/src/ATen/core/TensorBase.h`：`TensorBase` 持有 `intrusive_ptr<TensorImpl> impl_`，大多数 shape/stride 访问转发给 `impl_`；
- `c10/core/TensorImpl.h`：`Storage storage_`、`SizesAndStrides sizes_and_strides_`、`storage_offset_`、`numel_`、`data_type_`、`device_opt_`、`key_set_`、`is_contiguous_`、`autograd_meta_`、`version_counter_` 等字段；
- `c10/core/StorageImpl.h`：`DataPtr data_ptr_`、`SymInt size_bytes_`、`resizable_`、`allocator_`（2.16 还有 lazy clone/CoW 相关状态，本章不展开）；
- `torch/csrc/autograd/variable.h`：`AutogradMeta` 中的 `grad_`、`grad_fn_`、`grad_accumulator_`、`requires_grad_`、`is_view_`，以及 `DifferentiableViewMeta` 的 `base_`。

## 解剖一个张量：字段与真实输出

脚本 `ml/pytorch/code/03_01_tensor_anatomy.py`：

```python
import sys

import torch


def main() -> None:
    x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    storage = x.untyped_storage()
    print("x:", x.tolist())
    print("shape:", tuple(x.shape), "stride:", x.stride(), "offset:", x.storage_offset())
    print("numel:", x.numel(), "element_size:", x.element_size(), "nbytes:", x.nbytes)
    print("dtype:", x.dtype, "device:", x.device, "layout:", x.layout)
    print("is_contiguous:", x.is_contiguous(), "is_meta:", x.is_meta)
    print("requires_grad:", x.requires_grad, "is_leaf:", x.is_leaf)
    print("grad_fn:", x.grad_fn, "base:", x._base, "is_view:", x._is_view(), "version:", x._version)

    print("\nstorage:")
    print("  type:", type(storage), "nbytes:", storage.nbytes(), "size:", storage.size())
    print("  x.data_ptr() == storage.data_ptr():", x.data_ptr() == storage.data_ptr())
    print("  storage.data_ptr() != 0:", storage.data_ptr() != 0)
    print("  sys.getsizeof(x):", sys.getsizeof(x), "bytes; storage nbytes:", storage.nbytes())
    print("dispatch keys:", torch._C._dispatch_keys(x))
    print("isinstance TensorBase:", isinstance(x, torch._C.TensorBase))


if __name__ == "__main__":
    main()
```

运行 `.scratch/pytorch-env/bin/python ml/pytorch/code/03_01_tensor_anatomy.py`，本机输出：

```text
x: [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
shape: (2, 3) stride: (3, 1) offset: 0
numel: 6 element_size: 4 nbytes: 24
dtype: torch.float32 device: cpu layout: torch.strided
is_contiguous: True is_meta: False
requires_grad: False is_leaf: True
grad_fn: None base: None is_view: False version: 0

storage:
  type: <class 'torch.storage.UntypedStorage'> nbytes: 24 size: 24
  x.data_ptr() == storage.data_ptr(): True
  storage.data_ptr() != 0: True
  sys.getsizeof(x): 72 bytes; storage nbytes: 24
dispatch keys: DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
isinstance TensorBase: True
```

逐项读：

- `shape=(2, 3)`、`stride=(3, 1)`、`numel=6` 来自 `TensorImpl` 的 `sizes_and_strides_` 与 `numel_`；`element_size()==4` 是 `float32` 的类型宽度；`nbytes==24` 是 `numel * element_size`。2.16 的 `Tensor.nbytes` 直接存在（实测 24）；若在更老的版本找不到这个属性，用 `numel() * element_size()` 得到同一值。
- `x.untyped_storage()` 返回 `UntypedStorage`，`nbytes()`/`size()` 都是 24 字节；此时 `x.data_ptr() == storage.data_ptr()` 为 `True`，因为 `storage_offset` 是 0。2.16 仍可调用 `x.storage()`，但会打印 TypedStorage 弃用警告，新代码用 `untyped_storage()`。
- `sys.getsizeof(x)` 是 72 字节（Python 3.14.4 实测），量的是 **Python wrapper 对象**，不是 C++ `TensorImpl`/`StorageImpl`，也不递归统计 `Storage` 指向的 24 字节。把 72 当作「张量占用的内存」会得出完全错误的结论。
- `layout` 是 `torch.strided`，`device` 是 `cpu`；`_dispatch_keys` 返回 Ch 02 看过的 key set，说明 `key_set_` 确实存在 `TensorImpl` 上。
- `base: None`、`is_view: False` 表示这个张量不是视图；`is_leaf: True`、`requires_grad: False`、`grad_fn: None` 表示它没有反向节点。

## 底层机制：视图、clone 与 autograd 元数据

### 共享存储不等于同一个张量

脚本 `ml/pytorch/code/03_02_views_and_autograd.py` 对 `x` 做切片、转置、`contiguous()`、`clone()`、`detach()` 和 grad 视图，比较 storage 指针、`data_ptr`、`_base` 与 `grad_fn`：

```python
import torch


def describe(label: str, t: torch.Tensor, root: torch.Tensor) -> None:
    same_storage = t.untyped_storage().data_ptr() == root.untyped_storage().data_ptr()
    same_data_ptr = t.data_ptr() == root.data_ptr()
    base = None if t._base is None else tuple(t._base.shape)
    print(f"{label}: shape={tuple(t.shape)} stride={t.stride()} offset={t.storage_offset()}")
    delta = t.data_ptr() - root.data_ptr() if same_storage else None
    print(f"  same_storage={same_storage} same_data_ptr={same_data_ptr} data_ptr_delta={delta}")
    print(f"  is_contiguous={t.is_contiguous()} is_view={t._is_view()} base_is_root={t._base is root} base={base}")
    print(f"  requires_grad={t.requires_grad} grad_fn={type(t.grad_fn).__name__ if t.grad_fn is not None else None} version={t._version}")


def main() -> None:
    x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    print("--- storage sharing ---")
    describe("x", x, x)
    sliced = x[1:, 1:]
    describe("x[1:, 1:]", sliced, x)
    print("  sliced values:", sliced.tolist(), "nbytes:", sliced.nbytes, "storage nbytes:", sliced.untyped_storage().nbytes())

    transposed = x.t()
    describe("x.t()", transposed, x)
    transposed_contig = transposed.contiguous()
    describe("x.t().contiguous()", transposed_contig, x)

    cloned = x.clone()
    describe("x.clone()", cloned, x)
    print("  equal values:", torch.equal(cloned, x))

    detached = x.detach()
    describe("x.detach()", detached, x)

    print("\n--- autograd meta on views ---")
    xg = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    yg = xg[1:]
    describe("xg", xg, xg)
    describe("xg[1:]", yg, xg)
    print("  leaf in-place without no_grad:")
    try:
        xg.add_(10.0)
    except Exception as exc:
        print(f"    {type(exc).__name__}: {str(exc).strip()}")
    print("  before in-place (under no_grad): xg._version=", xg._version, "yg._version=", yg._version)
    with torch.no_grad():
        xg.add_(10.0)
    print("  after in-place: xg._version=", xg._version, "yg._version=", yg._version)
    print("  values: xg=", xg.tolist(), "yg=", yg.tolist())


if __name__ == "__main__":
    main()
```

运行 `.scratch/pytorch-env/bin/python ml/pytorch/code/03_02_views_and_autograd.py`，本机输出：

```text
--- storage sharing ---
x: shape=(2, 3) stride=(3, 1) offset=0
  same_storage=True same_data_ptr=True data_ptr_delta=0
  is_contiguous=True is_view=False base_is_root=False base=None
  requires_grad=False grad_fn=None version=0
x[1:, 1:]: shape=(1, 2) stride=(3, 1) offset=4
  same_storage=True same_data_ptr=False data_ptr_delta=16
  is_contiguous=True is_view=True base_is_root=True base=(2, 3)
  requires_grad=False grad_fn=None version=0
  sliced values: [[4.0, 5.0]] nbytes: 8 storage nbytes: 24
x.t(): shape=(3, 2) stride=(1, 3) offset=0
  same_storage=True same_data_ptr=True data_ptr_delta=0
  is_contiguous=False is_view=True base_is_root=True base=(2, 3)
  requires_grad=False grad_fn=None version=0
x.t().contiguous(): shape=(3, 2) stride=(2, 1) offset=0
  same_storage=False same_data_ptr=False data_ptr_delta=None
  is_contiguous=True is_view=False base_is_root=False base=None
  requires_grad=False grad_fn=None version=0
x.clone(): shape=(2, 3) stride=(3, 1) offset=0
  same_storage=False same_data_ptr=False data_ptr_delta=None
  is_contiguous=True is_view=False base_is_root=False base=None
  requires_grad=False grad_fn=None version=0
  equal values: True
x.detach(): shape=(2, 3) stride=(3, 1) offset=0
  same_storage=True same_data_ptr=True data_ptr_delta=0
  is_contiguous=True is_view=False base_is_root=False base=None
  requires_grad=False grad_fn=None version=0

--- autograd meta on views ---
xg: shape=(3,) stride=(1,) offset=0
  same_storage=True same_data_ptr=True data_ptr_delta=0
  is_contiguous=True is_view=False base_is_root=False base=None
  requires_grad=True grad_fn=None version=0
xg[1:]: shape=(2,) stride=(1,) offset=1
  same_storage=True same_data_ptr=False data_ptr_delta=4
  is_contiguous=True is_view=True base_is_root=True base=(3,)
  requires_grad=True grad_fn=SliceBackward0 version=0
  leaf in-place without no_grad:
    RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.
  before in-place (under no_grad): xg._version= 0 yg._version= 0
  after in-place: xg._version= 1 yg._version= 1
  values: xg= [11.0, 12.0, 13.0] yg= [12.0, 13.0]
```

把输出按「新 `TensorImpl` / 新 `StorageImpl`」读成一张表：

| 操作 | 新 `TensorImpl`？ | 共享同一 storage？ | `storage_offset` / `data_ptr` | 关键解释 |
|---|---|---|---|---|
| `x` | 原始 | — | `0` / 指向第 0 字节 | 逻辑尺寸 2×3，`nbytes=24` |
| `x[1:, 1:]` | 是（视图） | 是 | `offset=4`，`data_ptr+16` | 4 个元素 × 4 字节；`nbytes=8` 只是逻辑大小，底层仍是 24 字节 |
| `x.t()` | 是（视图） | 是 | `offset=0`，`data_ptr` 相同 | 只交换 stride，`is_contiguous=False` |
| `x.t().contiguous()` | 是 | 否 | 新缓冲区 | 把非连续布局复制成连续布局 |
| `x.clone()` | 是 | 否 | 新缓冲区 | 数值相等，storage 不同；`clone` 会复制 |
| `x.detach()` | 是 | 是 | 相同 | 共享存储、去掉 autograd 跟踪；并不复制数据 |

切片例子最能说明「`data_ptr` 相同 ≠ 同一个张量」，也说明「`data_ptr` 不同 ≠ 不同 storage」：`x[1:, 1:]` 的 `data_ptr` 比 `x` 大 16 字节，但 `untyped_storage().data_ptr()` 完全相同。判断是否共享底层缓冲，要看 `untyped_storage().data_ptr()`（或 storage 身份），再看 `storage_offset` 与 stride；看单个 `data_ptr()` 会把这两个问题混在一起。

还有两个容易忽略的点：

- **`x[1:, 1:]` 仍是 contiguous。** 它的逻辑 shape 是 `(1, 2)`，stride 是 `(3, 1)`；第 0 维大小为 1，该维 stride 不参与实际地址变化，PyTorch 的 `is_contiguous()` 返回 `True`。`is_contiguous` 检查的是逻辑布局映射，不是「`storage_offset` 必须为 0」或「stride 必须等于行主序公式」。
- **`detach()` 不复制。** 它返回新的 `TensorImpl`，共享同一 `Storage`，但 autograd 追踪被切断；因此对 detached 结果做原地写仍会改到原张量数据（Ch 06/08 会继续展开 `detach` 与 `data` 的风险）。

### 自动求导元数据放在哪里

`xg` 是 `requires_grad=True` 的叶子张量：`grad_fn=None`、`is_leaf=True`。`yg = xg[1:]` 是切片视图：`requires_grad=True`、`grad_fn=SliceBackward0`、`is_leaf=False`、`_base is xg`。这些状态对应 `torch/csrc/autograd/variable.h` 里的 `AutogradMeta` / `DifferentiableViewMeta`：

- `requires_grad_`、`grad_`、`grad_fn_`、`grad_accumulator_` 描述反向图；
- `DifferentiableViewMeta` 的 `base_` 记录视图的根张量，`is_view_` 标记视图身份；
- `TensorImpl::autograd_meta_` 可以为空（源码注释说这是优化：不需要 grad 的张量通常没有 materialized `AutogradMeta`）；
- `version_counter_` 在视图与原张量之间共享：`xg` 和 `yg` 原地更新前都是 version 0，更新后都变成 1。

在叶子张量上直接写 `xg.add_(10.0)` 会被 autograd 拒绝，真实错误是：

```text
RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.
```

把更新放进 `torch.no_grad()` 后原地写被允许，`xg` 与 `yg` 的 `_version` 同时递增，且两者数值同步变化。这验证了视图共享 storage 与版本计数；也说明为什么 autograd 引擎能在反向传播前发现「某块被视图看到的存储被原地改过」。Ch 08 会从动态图角度继续讲这个机制。

## stride 与 storage_offset：手算和验证

脚本 `ml/pytorch/code/03_03_stride_math.py` 用行主序公式手算 stride，再用 `storage_offset + Σ(idx[d] * stride[d])` 定位元素，并和 `x` 的扁平缓冲区比较：

```python
import torch


def row_major_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def check(label: str, shape: tuple[int, ...], strides: tuple[int, ...], storage_offset: int, flat_values: torch.Tensor) -> None:
    print(f"{label}: shape={shape} stride={strides} storage_offset={storage_offset}")
    for idx in [tuple(0 for _ in shape), tuple(s - 1 for s in shape)]:
        if len(shape) == 0:
            idx = ()
        storage_index = storage_offset
        for index, stride in zip(idx, strides):
            storage_index += index * stride
        print(f"  idx={idx}: storage_index={storage_index} value={flat_values[storage_index].item()}")
    print("  row_major(shape):", row_major_strides(shape), "mismatch:", row_major_strides(shape) != strides)


def main() -> None:
    flat = torch.arange(6.0)
    x = flat.reshape(2, 3)
    t = x.t()
    s = x[1:, 1:]
    print("flat:", flat.tolist())
    check("x [2,3] contiguous", tuple(x.shape), x.stride(), x.storage_offset(), flat)
    check("x.t() [3,2]", tuple(t.shape), t.stride(), t.storage_offset(), flat)
    check("x[1:,1:] [1,2]", tuple(s.shape), s.stride(), s.storage_offset(), flat)
    print("t values:", t.tolist(), "s values:", s.tolist())

    print("\nmanual check t[i,j] == flat[storage_offset + i*s0 + j*s1]:")
    for i in range(3):
        for j in range(2):
            idx = t.storage_offset() + i * t.stride()[0] + j * t.stride()[1]
            print(f"  t[{i},{j}]={t[i, j].item():.1f} flat[{idx}]={flat[idx].item():.1f} match={t[i,j].item() == flat[idx].item()}")


if __name__ == "__main__":
    main()
```

运行 `.scratch/pytorch-env/bin/python ml/pytorch/code/03_03_stride_math.py`，本机输出（节选）：

```text
flat: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
x [2,3] contiguous: shape=(2, 3) stride=(3, 1) storage_offset=0
  idx=(0, 0): storage_index=0 value=0.0
  idx=(1, 2): storage_index=5 value=5.0
  row_major(shape): (3, 1) mismatch: False
x.t() [3,2]: shape=(3, 2) stride=(1, 3) storage_offset=0
  idx=(0, 0): storage_index=0 value=0.0
  idx=(2, 1): storage_index=5 value=5.0
  row_major(shape): (2, 1) mismatch: True
x[1:,1:] [1,2]: shape=(1, 2) stride=(3, 1) storage_offset=4
  idx=(0, 0): storage_index=4 value=4.0
  idx=(0, 1): storage_index=5 value=5.0
  row_major(shape): (2, 1) mismatch: True
t values: [[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]] s values: [[4.0, 5.0]]

manual check t[i,j] == flat[storage_offset + i*s0 + j*s1]:
  t[0,0]=0.0 flat[0]=0.0 match=True
  t[0,1]=3.0 flat[3]=3.0 match=True
  t[1,0]=1.0 flat[1]=1.0 match=True
  t[1,1]=4.0 flat[4]=4.0 match=True
```

读法：

- 连续行主序的 stride 从最后一维向前算：`stride[-1] = 1`，`stride[d] = stride[d+1] * shape[d+1]`。因此 `(2, 3)` 得到 `(3, 1)`。
- `x.t()` 只交换了 shape 与 stride：`shape=(3, 2)`，`stride=(1, 3)`；逻辑第 `(i, j)` 个元素是底片偏移 `i*1 + j*3`，即原 `x[j, i]`。它和“行主序 `shape (3,2)` 应有 `(2,1)`”不一致，所以 `row_major(shape)` 的 mismatch 是 `True`，`is_contiguous()` 也是 `False`（03_02 输出）。
- `x[1:, 1:]` 的 `storage_offset=4`，所以 `(0, 0)` 映射到 flat 下标 4（值 `4.0`）。它的逻辑 stride `(3, 1)` 也不是严格行主序 `(2, 1)`，但第 0 维大小为 1，PyTorch 仍判为 contiguous；手算工具里的 `row_major(shape)` 只适合“紧凑行主序”这个特例，不能替代 `is_contiguous()` 的完整规则。
- `storage_offset` 的单位是**元素**，不是字节。`data_ptr` 的差值才是 `storage_offset * element_size()`：本例 `4 * 4 = 16` 字节，和 03_02 的 `data_ptr_delta=16` 对齐。下一章会看到 `expand` 用 stride=0 表示广播维；Ch 06 会讨论 `channels_last` 和更一般的 `is_contiguous(memory_format=...)`。

## meta、sparse 与 layout 边界

脚本 `ml/pytorch/code/03_04_meta_and_layouts.py` 测试两种“不是普通 CPU dense 缓冲区”的张量。运行 `.scratch/pytorch-env/bin/python ml/pytorch/code/03_04_meta_and_layouts.py`，本机输出（节选）：

```text
--- meta tensor ---
shape: (2, 3) stride: (3, 1) offset: 0
numel: 6 element_size: 4 nbytes: 24
device: meta layout: torch.strided is_meta: True contiguous: True
m.data_ptr(): 0 storage: UntypedStorage storage.data_ptr(): 0 storage.nbytes(): 24
dispatch keys: DispatchKeySet(Meta, ADInplaceOrView, AutogradMeta)
m[0, 0] -> tensor(..., device='meta', size=())
m.sum().item():
  RuntimeError: Tensor.item() cannot be called on meta tensors
m.tolist():
  NotImplementedError: Cannot copy out of meta tensor; no data!
m.numpy():
  TypeError: can't convert meta device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.

--- sparse COO layout ---
layout: torch.sparse_coo is_sparse: True shape: (2, 2)
stride: (0, 0) storage_offset: 0
sparse.untyped_storage():
  NotImplementedError: Cannot access storage of SparseTensorImpl
to_dense: [[0.0, 1.0], [2.0, 0.0]]
```

这里的结论要和 Ch 02 的 key set 连起来看：

- **meta 张量是“形状与元数据张量”，不是“零字节张量”。** 它仍有 `TensorImpl` 的 shape/stride/offset/dtype/numel，`untyped_storage()` 也返回一个 meta `UntypedStorage`，`nbytes()` 报告逻辑字节数 24；但 `data_ptr()` 与 `untyped_storage().data_ptr()` 都是 `0`，没有可读写的主机缓冲区。meta 上的逐元素运算可以推导 shape（如 `m[0,0]`、`m.sum()` 仍返回 meta 张量），一旦要把值读出来就会失败：`.item()` 抛 `RuntimeError`、`.tolist()` 抛 `NotImplementedError`、`.numpy()` 抛 `TypeError`。不要用 `data_ptr()` 判断「meta 张量存在」；它只是 0。
- **sparse COO 不是 dense `TensorImpl`。** `layout=torch.sparse_coo`、`is_sparse=True`，它走 `SparseTensorImpl` 的表示；`stride()` 返回 `(0, 0)` 只是接口占位，不能当成可寻址的 strided 存储。调用 `untyped_storage()` 会抛 `NotImplementedError: Cannot access storage of SparseTensorImpl`，需要 `to_dense()` 才得到普通 dense 张量。layout 是 `TensorImpl` 层的分派/表示属性，不是 dtype 或 device 的附属品。
- 另外，运行该脚本时 PyTorch 会在 stderr 打印一条 `Sparse invariant checks are implicitly disabled...` 警告（源码 `aten/src/ATen/Context.cpp`）；它提示构造稀疏张量时默认不检查内部不变量，和本章的存储模型无关，但在调试稀疏张量时要记得。

CUDA 上的 storage/allocator 行为（例如显存缓存分配器、`cuda` 张量的 `data_ptr` 与异步拷贝）本机 CPU-only wheel 无法实测，属于 `guided`，将在 Ch 07 和 Ch 20 展开；本章不把 CPU 的 `data_ptr` 语义外推到 GPU 显存管理。

## 对比与取舍

| 表示 / 操作 | 共享存储 | 是否视图 | 何时用 | 代价与风险 |
|---|---|---|---|---|
| 切片 `x[a:b]` | 是 | 是 | 取子区域、避免拷贝 | 改切片会改原张量；offset/stride 可能非直观 |
| `transpose` / `t()` | 是 | 是 | 交换维度、矩阵转置 | 非连续；下游若要求连续 kernel 可能触发复制 |
| `contiguous()` | 视情况（已连续时共享） | 非连续时否 | 把非连续布局变连续 | 非连续输入会分配并复制整块存储（Ch 06） |
| `clone()` | 否 | 否 | 需要独立副本、避免别名 | 复制数据与内存；autograd 也会建 CloneBackward |
| `detach()` | 是 | 否 | 断开 autograd、做诊断/导出边界 | 不是拷贝；原地修改会影响原存储 |
| `meta` 张量 | 无真实缓冲区 | — | 推导 shape/dtype、编译/导出占位 | 不能读数值；`data_ptr()==0`；不等于 CPU 张量 |
| `sparse_coo` | 无 dense storage 接口 | — | 稀疏表示/低密度数据 | 很多操作为 dense 专有；需要 `to_dense()` 或稀疏 kernel |

把 `TensorImpl` 与 `StorageImpl` 分开，是为了让「视图」成为 O(1) 的轻量对象，而不是为了省掉一次拷贝这么简单：没有共享存储，切片/转置/大多数形状变换都要复制数据，autograd 也无法用原始缓冲区追踪别名与空间位置。共享带来的代价是别名分析、版本计数和 `contiguous()` 的显式复制时机；这正是 Ch 06、Ch 08 和 Ch 11 要处理的问题。

## 踩雷集锦

1. **把 `view`/切片当成拷贝。** `x[1:, 1:]`、`x.t()` 共享同一 storage（`untyped_storage().data_ptr()` 相同），只是 `TensorImpl` 的 offset/stride 改变；改视图会改原张量。需要独立副本用 `clone()`，需要修 layout 用 `contiguous()`（不是 `view()` 能自动完成的）。
2. **用 `data_ptr` 相等判断两个张量完全相同。** `x[1:, 1:]` 的 `data_ptr` 与 `x` 不同，但共享 storage（差 16 字节来自 `offset=4`）；`x.t()` 的 `data_ptr` 与 `x` 相同，却是不同的 shape/stride、非连续视图。要分开检查 `untyped_storage().data_ptr()`、`storage_offset()`、stride、`is_view` 和 autograd 元数据。
3. **把 `storage_offset` 当字节数。** 本机 `x[1:, 1:]` 的 `storage_offset=4`，`data_ptr` 相差 `4 * 4 = 16` 字节。用指针算术或 `from_blob` 时必须乘 `element_size()`；只拿 `data_ptr()` 做偏移再传给外部库，会读到错位的元素。
4. **把 `sys.getsizeof(x)` 当张量占用内存。** 本机 72 字节是 Python wrapper；`x.nbytes=24` 是逻辑张量字节，`x.untyped_storage().nbytes()=24` 是底层 storage 分配；切片 `x[1:, 1:]` 逻辑只有 8 字节却仍占 24 字节 storage。三者回答不同问题，不能互相替代。
5. **以为 meta 张量有可读数据，或者没有 storage 对象。** 本机 meta 的 `untyped_storage()` 仍存在且报告 `nbytes=24`，但 `data_ptr()==0`，`.tolist()`/`.item()` 都会抛错；meta 用于形状传播和编译占位，不是 CPU 上的空张量。
6. **把 `layout` / `stride` 当成所有张量通用。** `torch.sparse_coo` 的 `stride()` 返回 `(0, 0)`，`untyped_storage()` 直接 `NotImplementedError`；先看 `layout`/`is_sparse`/`is_meta`，再决定能不能用 dense storage API。`x.storage()` 在 2.16 还会触发 TypedStorage 弃用警告，统一用 `untyped_storage()`。
7. **忽略 `is_contiguous()` 的边界。** `x[1:, 1:]` 的 stride `(3, 1)` 不等于行主序公式 `(2, 1)`，但因为第 0 维大小为 1，PyTorch 仍判为 contiguous；`x.t()` 则因交换 stride 而是非连续。手写 stride 检查时，要按 PyTorch 的 singleton 维规则处理，或者直接以 `is_contiguous()` 为准。

## 进阶：再往深一层

### `TensorImpl` 是所有权与元数据的汇合点

`TensorImpl` 同时持有 `Storage storage_` 和 `key_set_`，因此两个看似无关的问题在这里接上：

- **存储问题**：`storage_` 是带引用计数的 `Storage` 句柄；视图创建新的 `TensorImpl` 并拷贝这个句柄，所以底层 `StorageImpl` 的引用计数增加，原张量释放后存储仍活着。
- **调度问题**：`key_set_` 告诉 Dispatcher「这个张量需要哪些语义」（Ch 02）。同一个 `Storage` 可以有多个 `TensorImpl`，例如一个 CPU 基张量、它的切片视图和需要反向的视图；它们共享缓冲区，却可以有不同的 `key_set_`、`autograd_meta_` 和 `storage_offset`。反过来，meta 张量也有 `TensorImpl`/`Storage` 对象，但它的 `data_ptr()` 是 0，不能和 CPU storage 混为一谈。

`torch/csrc/autograd/variable.h` 的 `AutogradMeta` 把 `grad_`、`grad_fn_`、`grad_accumulator_` 放在 `TensorImpl::autograd_meta_`；`DifferentiableViewMeta` 额外保存 `base_`。因此 `TensorImpl` 的大小不仅随维度变化，也随「是否真的需要 autograd 元数据」变化；源码注释特意指出 `autograd_meta_` 可为空以避免不必要的分配。

### 版本计数与原地修改

`version_counter_` 是 `TensorImpl` 上的一个共享版本计数对象（`VariableVersion`）；切片/转置等视图与原张量共享它。我们在 03_02 看到 `xg` 与 `yg` 的 `_version` 从 0 一起变到 1。autograd 在保存反向所需张量时会记录版本；反向传播前若发现版本变了，就报「modified by an in-place operation」。这解释了为什么原地修改不只是数值覆盖，还会影响反向正确性（Ch 08/11 会给出真实报错路径）。

### `__torch_function__` 在这里的位置

Python 层的 Tensor subclass（例如自定义对象实现 `__torch_function__`）可以拦截顶层 Python 函数，但它不改变 `TensorImpl`/`StorageImpl` 的布局语义；它和 `TorchDispatchMode`（Ch 02）是不同层的扩展点。Ch 29 会用 `TorchDispatchMode`、`TorchFunctionMode` 和 `torch.testing` 对比它们的拦截边界；本章要区分的是「Python wrapper 上的协议」与「C++ 张量对象的字段」。

## 动手练习

1. 运行 4 个 `03_*.py` 脚本，把 `shape / stride / storage_offset / data_ptr_delta / untyped_storage().nbytes() / nbytes / sys.getsizeof` 填成一张表；挑出所有「`data_ptr` 相同但语义不同」和「`data_ptr` 不同但共享 storage」的组合。
2. 在 `03_01` 里把 dtype 改成 `torch.int64`，重跑并记录 `element_size`、`nbytes`、`storage.nbytes()` 的变化；解释 6 个元素从 24 字节变成多少、为什么。
3. 在 `03_03` 里构造 `u = x[::2]` 或 `v = x[:, 1:]`，先手算 shape/stride/offset 和元素地址，再用 `.stride()`、`.storage_offset()`、`is_contiguous()` 验证；对非连续结果调一次 `.contiguous()`，比较 storage 指针。
4. 创建一个 `requires_grad=True` 的 `1×3` 张量，取切片并尝试直接 `add_`；记录真实错误，再放进 `torch.no_grad()`，观察 base/视图的 `_version` 和值。最后用 `clone()` 重复，比较 `grad_fn`（`SliceBackward0` vs `CloneBackward0`）与 storage 指针。
5. 试 `m = torch.empty(2, 3, device="meta")`，分别调用 `m.tolist()`、`m.to("cpu")`、`m.sum()`；记录哪些抛错、哪些只传播 meta shape，并解释为什么 `m.untyped_storage().nbytes()` 是 24 但 `m.data_ptr()` 是 0。
6. 用 `torch.sparse_coo_tensor` 构造一个 2×2 稀疏张量，检查 `layout`、`stride`、`untyped_storage()`，然后 `to_dense()` 后再次检查。比较 dense/sparse 两种情况下哪些 `TensorImpl` 字段还有意义。

## 本章重点整理

- `torch.Tensor` 只是 Python wrapper；`TensorBase` 通过 `intrusive_ptr<TensorImpl>` 持有元数据，`TensorImpl` 通过 `Storage` 句柄指向 `StorageImpl` 的缓冲区。
- `TensorImpl` 保存 shape、stride、storage_offset、numel、dtype、device、layout、key set、`is_contiguous_`、autograd meta 和 version counter；`StorageImpl` 保存 `DataPtr`、字节数、allocator。
- 切片、转置、`detach` 共享 storage；`clone` 和需要时的 `contiguous` 创建新 storage。共享 storage 不代表同一个 Tensor，也不代表共享 dispatch key 或 autograd meta。
- 元素地址公式：`storage_offset + Σ(index[d] * stride[d])`，单位是元素；字节偏移还要乘 `element_size()`。locally `x[1:,1:]` 的 offset=4 → data_ptr 偏移 16 字节。
- `x.nbytes`（2.16 有）= 逻辑字节数，`untyped_storage().nbytes()` = 底层 storage 字节数，`sys.getsizeof(x)` = Python wrapper（本机 72 字节）；三者不能混用。
- meta 张量的 `data_ptr()==0`、`.tolist()`/`.item()` 不可读；sparse layout 没有 dense storage 接口。先看 `layout`/`is_meta`/`is_sparse` 再选 API。
- `_version` 在 base 和视图之间共享，用于 autograd 检测原地修改；叶子张量的原地写需要 `no_grad` 或显式设计。

## 自我检核

- [ ] 不看笔记，画出 Python `Tensor` → `TensorImpl` → `StorageImpl` → 缓冲区的对象图，并标出哪些字段属于哪一层。
- [ ] 解释为什么 `x[1:, 1:]` 与 `x.t()` 的 `untyped_storage().data_ptr()` 相同，但 `data_ptr()` 可能不同；你会用哪些 API 证明？
- [ ] 给定 `shape=(2, 3)` 和 `stride=(3, 1)`，手算 `(1, 2)` 的元素下标；再对 `x.t()` 手算 `(2, 1)`，证明两者对应同一个底层元素。
- [ ] 为什么 `x[1:, 1:]` 的 `row_major(shape)` 与 `stride` 不一致，`is_contiguous()` 却仍可能是 `True`？说出 singleton 维在里面的作用。
- [ ] `x.nbytes`、`x.untyped_storage().nbytes()`、`sys.getsizeof(x)` 在本机各是多少？分别代表什么？
- [ ] meta 张量的 `data_ptr()` 是 0，但 `untyped_storage().nbytes()` 是 24；如何用一句话解释这两个数不矛盾？
- [ ] `x.clone()`、`x.detach()`、`x.t().contiguous()` 各有没有新 storage？哪个会改变 autograd 图？
- [ ] 为什么对需要梯度的叶子张量直接原地写会报错？去掉这个限制后，视图的 `_version` 为什么会跟着变？

## 延伸阅读

- **[PyTorch Internals](https://blog.ezyang.com/2019/05/pytorch-internals/)** — Edward Yang（2019）
  - **读哪里**：从 Tensor / `TensorImpl` / Storage 的对象图读到 strides、views 和 autograd meta 相关段落；作者是 PyTorch 核心维护者。
  - **能学到什么 / 关联**：本章的三层对象图和「视图共享 storage」在这篇里有更长的推导；读完再回看 `03_02` 输出会更清楚。

- **[PyTorch Tensor Attributes — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/tensor_attributes.html)**
  - **读哪里**：`torch.dtype`、`torch.device`、`torch.layout` 与 `torch.Tensor` 属性表；重点看 `layout`（`strided` / `sparse_coo`）和 `is_contiguous` 的说明。
  - **能学到什么 / 关联**：把 `x.dtype` / `x.device` / `x.layout` 这些属性与 `TensorImpl` 字段对齐；Ch 05/06 会继续展开 dtype 与 layout 的边界。

- **[torch.Storage — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/storage.html)**
  - **读哪里**：`torch.UntypedStorage` 与 `Storage` 的接口说明，注意 TypedStorage 已弃用、`untyped_storage()` 是当前入口。
  - **能学到什么 / 关联**：本章 `untyped_storage().data_ptr()` / `.nbytes()` / `.size()` 的官方定义；读完能解释为什么旧代码里的 `x.storage()` 会产生警告。

- **[torch.Tensor.untyped_storage — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.untyped_storage.html)**
  - **读哪里**：整页较短，重点看返回对象类型、字节视图与 `data_ptr()`/`nbytes()` 的用法。
  - **能学到什么 / 关联**：本章用 `untyped_storage()` 区分「共享 storage」与「不同 `data_ptr`」；Ch 06 查看 `as_strided`、`contiguous` 时会继续用它做证据。

- **[torch.Tensor.is_contiguous — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.is_contiguous.html)**
  - **读哪里**：`memory_format` 参数与 contiguous 定义；本章用默认 `torch.contiguous_format`，Ch 06 会补 `channels_last`。
  - **能学到什么 / 关联**：理解 `x.t()` 为什么非连续、`x[1:,1:]` 为什么在 singleton 维下仍连续，以及为什么 `contiguous()` 有时不复制。

下一章从 Tensor 的 stride 与 storage_offset 出发，看索引和广播如何利用这套布局语义：哪些索引返回视图、哪些返回副本，`expand` 的 stride 0 又代表什么。

→ [Ch 04 索引、广播与 shape 语义](./04-indexing-broadcasting-and-shape.md)
