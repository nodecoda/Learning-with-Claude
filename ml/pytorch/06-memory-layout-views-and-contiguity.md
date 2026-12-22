# Ch 06 — 内存布局：view / reshape / contiguous 与 storage 共享

> **目标**：把 `shape`、`stride`、`storage_offset` 和 `is_contiguous()` 连成一张可验证的地图；能预测 `view` 什么时候失败、`reshape` 什么时候静默拷贝、`transpose`/`detach`/`data` 如何共享存储，以及 `channels_last` 改变了什么。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`，Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。行为与错误消息以该版本实测为准。

## 为什么需要这个？

同一个逻辑张量，可以有很多种物理摆放方式。一个 `(3, 4)` 的张量，默认按行主序连续存放；`x.t()` 之后 shape 是 `(4, 3)`，但数据一个字节都没搬，只是把 stride 从 `(4, 1)` 换成 `(1, 4)`。这时如果调用 `t.view(-1)`，PyTorch 会拒绝，因为 `t` 在内存中不是「按新 shape 连续铺开」的；`t.reshape(-1)` 却能成功，因为它发现不能做视图，就悄悄分配一块新内存复制过去。

这个差别在三个地方会造成真实后果：

- **性能与显存**：在训练循环里对 `transpose` 结果反复 `.reshape()`，每一步都可能触发隐式拷贝；大张量上这是可观的带宽和峰值内存。反过来，无脑在所有地方写 `.contiguous()`，又会在不需要时制造拷贝。
- **正确性**：`view`/`transpose`/`detach` 共享同一块存储，修改其中一个会影响其他；`.data` 还会绕过 autograd 的版本计数，让反向用上被改过的值而不报错。
- **后端与算子**：CPU 的 `TensorIterator`、oneDNN、CUDA 的 cuDNN 对布局的期望不同；卷积常用 `channels_last`，线性层和 `view` 常用标准连续布局。理解 stride 才能读懂为什么 `contiguous(memory_format=torch.channels_last)` 会改变卷积性能，而不改变数值。

历史上，PyTorch 选择了「stride 描述的张量视图」模型（与 NumPy 同源），而不是为每种布局维护独立张量类。好处是一个 storage 上的不同视图能零拷贝地参与算子、转置和切片；代价是「连续」成为需要显式检查和处理的属性。理解 `stride` 是理解整个内存布局系统的钥匙。

> 前置：Storage 与 `TensorImpl` 的对象模型见 [Ch 03 — Tensor 模型](./03-tensor-model.md)；`expand` 的 stride 0 语义见 [Ch 04 — 索引、广播与 shape 语义](./04-indexing-broadcasting-and-shape.md)。

## 先建立直觉

把张量想成「一维存储 + 一组步长」：

```text
storage:  [ 0  1  2  3  4  5  6  7  8  9 10 11 ]   (12 个 int64, 96 B)
x: shape (3, 4), stride (4, 1), offset 0
   元素 (i, j) 的存储下标 = offset + i*4 + j*1
   (0,0)=0  (0,3)=3  (1,0)=4  (2,3)=11

x.t(): shape (4, 3), stride (1, 4), offset 0   ← 同一块 storage，只改元数据
   元素 (i, j) 的存储下标 = i*1 + j*4
   (0,0)=0  (0,1)=4  (0,2)=8  (1,0)=1 ...     ← 每次沿列方向跳 4

x.view(-1): 要求「按行优先顺序遍历元素时，存储下标也连续递增」
   x 可以：0,1,2,...,11 → shape (12,) stride (1,)
   x.t() 不行：按 (4,3) 行优先读出的存储顺序是 0,4,8,1,5,9,2,... → 跳步
   → view 报错；reshape 复制成一块新的连续存储再返回
```

判断一个张量是否「标准连续（contiguous）」的公式是：

```text
从最后一维往前：
  stride[-1] == 1
  stride[i] == stride[i + 1] * size[i + 1]
（size == 1 的维度，其 stride 不参与一致性判断）
（size 乘积为 0 的空张量按连续处理）
```

`x` 的 stride `(4, 1)` 满足 `4 == 1 * 4`，所以连续；`x.t()` 的 stride `(1, 4)` 要求 `1 == 4 * 3`，不成立。转置后 `.t().t()` 又把 stride 换回 `(4, 1)`，于是重新连续。

## stride 与 contiguity 的判据

运行 `ml/pytorch/code/06_01_views_and_contiguity.py`（从仓库根目录执行 `.scratch/pytorch-env/bin/python ml/pytorch/code/06_01_views_and_contiguity.py`）能看到这些量：

```python
x = torch.arange(12).reshape(3, 4)
t = x.t()
print(tuple(x.shape), x.stride(), x.is_contiguous())
print(tuple(t.shape), t.stride(), t.is_contiguous())
print(t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())
print(t.T.is_contiguous(), t.T.stride())
```

```text
x shape=(3, 4) stride=(4, 1) contiguous=True offset=0
x.t(): (4, 3) (1, 4) contiguous= False
shared_storage: True
t.T contiguous: True (4, 1)
```

`is_contiguous()` 无参数时问的是「标准连续布局（contiguous format）」。两个容易忽略的边界（脚本末尾有实测）：

```text
empty(0, 3): shape= (0, 3) stride= (3, 1) contiguous= True
(2, 1, 4) stride (4, 77, 1) contiguous: True
(2, 1, 4) stride (99, 77, 1) contiguous: False
```

- **空张量算连续**：元素数为 0 时没有实际的遍历顺序冲突。
- **size=1 的维不检查 stride**：`(2, 1, 4)` 的中间维只有 1 个元素，它的 stride 写 77 还是 1 都不影响元素排列；但第 0 维 stride 必须等于 `1 * 4 = 4`，改成 99 就不连续了。

`is_contiguous(memory_format=torch.channels_last)` 是另一个问题：它问张量是不是按 NHWC 顺序排列。一个 `channels_last` 张量对 `is_contiguous()`（默认参数）返回 `False`，但对 `is_contiguous(memory_format=torch.channels_last)` 返回 `True`——本章后半会验证。

## view、reshape 与 contiguous

### `view` 只接受能重新解释的布局

`view` 不复制数据，它尝试为目标 shape 计算一组新 stride。存在合法 stride 时就返回共享 storage 的视图；否则报错（`06_01_views_and_contiguity.py`）：

```text
t.view(-1): RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
```

错误消息直接写明了「至少有一维跨了两个连续子空间」以及替代方案 `.reshape(...)`。对连续张量，`view` 的常见用法都成立：

```python
x.view(2, 6)    # shape (2, 6), stride (6, 1), 共享 storage
x.view(-1)      # shape (12,), stride (1,)
x.view(4, -1)   # shape (4, 3), stride (3, 1)
```

`-1` 表示「该维大小自动推断」，一次只能出现一个。`view` 还支持 `dtype` 重解释（`view(torch.float32)`），见进阶小节。

### `reshape` 优先视图，必要时拷贝

`reshape` 是「我要这个 shape，内存怎么摆你自己决定」的接口。实测：

```text
t.reshape(-1): torch.Size([12]) (1,) copied= True
[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
```

`t.reshape(-1)` 返回 `(12,)` 连续张量，存储指针与 `x` 不同（`copied=True`），元素顺序是 `t` 的行优先顺序 `0,4,8,1,5,9,...`。而对连续张量：

```text
x.reshape(2, 6): (2, 6) (6, 1) shared= True
```

实现依据在 `aten/src/ATen/native/TensorShape.cpp` 的 `reshape`（行 2035–2072）：先用 `at::detail::computeStride` 尝试为 `proposed_shape` 求 stride，成功就返回 `_reshape_alias`（共享存储的视图）；失败则 `self.clone(at::MemoryFormat::Contiguous)` 后再 `_unsafe_view`。所以**只要用 `reshape`，就必须意识到「这一行可能分配内存」**；如果代码对是否拷贝敏感（比如需要保证别名或避免峰值显存），用 `view` 显式表达「不允许拷贝」，失败时自己决定怎么处理。

### `contiguous`：连续就返回自身，否则复制

```python
c = t.contiguous()
print(tuple(c.shape), c.stride(), c.is_contiguous(),
      c.untyped_storage().data_ptr() != x.untyped_storage().data_ptr())
```

```text
t.contiguous(): (4, 3) (3, 1) contiguous= True copied= True
tensor([[ 0,  4,  8],
        [ 1,  5,  9],
        [ 2,  6, 10],
        [ 3,  7, 11]])
```

`t.contiguous()` 分配新存储并按 `t` 的逻辑顺序写出，所以新张量的 stride 是 `(3, 1)`；它的数值与 `t` 相同，但布局变成标准连续。幂等性与「已经是连续时不拷贝」：

```python
x.contiguous() is x        # True
t.contiguous() is t        # False
c.contiguous() is c        # True
```

`x.contiguous()` 直接返回同一个 Python 对象，不分配；`c.contiguous()` 同样返回自身；只有对非连续张量 `t` 才复制。`contiguous(memory_format=...)` 还接受 `torch.channels_last` / `channels_last_3d`，下面单独讲。

## 视图操作家族

很多常用操作本质上只是改 `shape`/`stride`/`offset`，不搬数据：

| 操作 | 结果 | 是否共享 storage | 实测要点 |
|---|---|---|---|
| `x.t()` / `x.T` | 交换/反转维 | 是 | `.t()` 仅 ≤2 维（3D 报错）；`.T` 对 >2 维已弃用并警告，建议 `mT` 或 `permute` |
| `x.transpose(d0, d1)` | 交换指定两维 | 是 | 任意维数；2D 时 `x.transpose(0, 1)` 与 `x.permute(1, 0)` 等价 |
| `x.permute(*dims)` | 任意重排维 | 是 | stride 按新维顺序重排 |
| `x.select(dim, i)` | 固定一维取索引 | 是 | 相当于 `x[:, ..., i, ...]` |
| `x.narrow(dim, start, len)` | 在指定维取连续切片 | 是 | 相当于切片，offset 前移 |
| `x.squeeze()` / `squeeze(dim)` | 去掉 size=1 的维 | 是 | `squeeze(5)` 越界报 `IndexError` |
| `x.unsqueeze(dim)` | 插入 size=1 的维 | 是 | 与 `None` 索引等价 |
| `x.flatten()` | 展平为一维 | 可能拷贝 | 连续时视图，转置后拷贝 |
| `x.reshape(...)` | 任意改 shape | 可能拷贝 | 能 view 就 view，否则 clone |
| `x.view(...)` | 只允许视图 | 是 | 不可视图时抛 `RuntimeError` |

脚本实测节选：

```text
x.permute(1, 0): (4, 3) (1, 4)
t.tolist() first row: [0, 4, 8]
x.select(0, 1): (4,) (1,) offset= 4 shared= True
x.narrow(1, 1, 2): (3, 2) (4, 1) offset= 1 shared= True
s: (1, 2, 2) (4, 2, 1)
squeeze(): (2, 2)
squeeze(1): (1, 2, 2)
unsqueeze(0): (1, 1, 2, 2) (4, 4, 2, 1)
flatten(): (12,) shared= True
t.flatten(): (12,) shared= False
squeeze(5): IndexError: Dimension out of range (expected to be in range of [-3, 2], but got 5)
```

`select` 与 `narrow` 的 `offset` 变化可以直接从输出读出：`x.select(0, 1)` 丢弃第 0 维、offset 变为 4；`x.narrow(1, 1, 2)` 在第 1 维从下标 1 开始取 2 列，offset 变为 1、shape 变 `(3, 2)`、stride 保持 `(4, 1)`。`t.flatten()` 不复用存储，`x.flatten()` 复用，原因仍然是 `t` 不连续。

`.t()` 只适用于 ≤2 维张量；对 3 维张量调用会得到 `RuntimeError: t() expects a tensor with <= 2 dimensions, but self is 3D`，改用 `transpose(0, 1)` 或 `permute`。`.T` 对 >2 维张量会反转所有维并发出弃用警告（本机 2.16 实测提示改用 `mT` 或 `permute`），新代码不要依赖。

## storage 共享、`detach` 与 `.data`

`detach()` 返回一个与源张量共享 storage、但 `requires_grad=False` 的新张量。本机验证（`06_01_views_and_contiguity.py`）：

```python
y = torch.tensor([1.0, 2.0], requires_grad=True)
out = (y * y).sum()
d = y.detach()
d[0] = 5.0
try:
    out.backward()
except Exception as exc:
    print(f"backward after detach write: {type(exc).__name__}: {str(exc).splitlines()[0]}")
```

```text
detach shares storage: True
d.requires_grad: False
after d[0] = 5.0: y = [5.0, 2.0] y._version = 1
backward after detach write: RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2]] is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True, check_nan=False).
```

`d[0] = 5.0` 修改的是 `y` 的存储，`y` 变成 `[5.0, 2.0]`；同时张量的版本计数 `_version` 从 0 变成 1。反向传播检查 saved tensor 的版本，发现前向保存的是版本 0、现在是 1，于是报错，而不是悄悄用错值。

对比 `.data`：

```python
y2 = torch.tensor([1.0, 2.0], requires_grad=True)
out2 = (y2 * y2).sum()
y2.data[0] = 5.0
out2.backward()
```

```text
after y2.data[0] = 5.0: y2 = [5.0, 2.0] y2._version = 0
backward after .data write succeeded; y2.grad = [10.0, 4.0]
```

`.data` 同样共享存储、`requires_grad=False`，但**不更新版本计数**（仍是 0）。反向传播没有报错，算出的梯度是 `[2*5, 2*2] = [10, 4]`——看起来自洽，其实前向已经用了旧值参与图，如果后续计算依赖保存的激活，这种「无警报修改」会让梯度悄悄错掉。Ch 08 / 09 会从 autograd 引擎的角度讲版本计数与 saved tensor；本章的结论是：

- 想临时断开梯度但保留共享关系：用 `detach()`；
- 想独立修改、不影响原张量：用 `detach().clone()` 或 `x.clone().detach()`；
- **不要用 `.data` 做原地修改**；它绕过 autograd 追踪，属于遗留接口。

## `as_strided` 与 `empty_strided`：直接控制布局

`torch.as_strided` 允许你手动指定 `size`、`stride` 和 `storage_offset`，是理解 stride 的最直接工具，也是「没有边界保护就不该用」的危险接口。安全示例（`06_01_views_and_contiguity.py`）：

```python
base = torch.arange(6)
view = base.as_strided((2, 3), (3, 1))
overlap = base.as_strided((2, 2), (1, 1), storage_offset=1)
```

```text
base.as_strided((2, 3), (3, 1)):
tensor([[0, 1, 2],
        [3, 4, 5]])
shared= True
overlap as_strided((2, 2), (1, 1), offset=1):
tensor([[1, 2],
        [2, 3]])
```

`view` 与 `base` 共享 storage；`overlap` 的 stride `(1, 1)` 让 `(0, 1)` 和 `(1, 0)` 指向同一个元素 2。重叠视图本身可以读取，写入时要注意多个逻辑位置指向同一地址，前面 Ch 04 的 `expand` 就是 stride 0 的特例。

如果手动指定的范围超出 storage，PyTorch 会在构造时检查并报错：

```text
out of bounds: RuntimeError: setStorage: sizes [4], strides [1], storage offset 4, and itemsize 8 requiring a storage size of 64 are out of bounds for storage of size 48
```

这个检查只保证「最大访问下标不超过 storage 大小」，不检查 stride 重叠是否合理，也不阻止你构造出逻辑上混乱的视图。自定义 kernel、FFT/卷积的 im2col 视图会用 `as_strided`，业务代码里应优先用 `unfold`、`narrow`、`expand` 等有明确语义的算子。

`torch.empty_strided(shape, stride)` 直接分配指定布局的未初始化张量：

```text
shape= (2, 3) stride= (1, 2) contiguous= False
```

它不初始化内容，只创建布局；后面的 kernel 填充前读取会得到未定义值。

## memory format：`channels_last` 与 `channels_last_3d`

标准连续布局按 `N, C, H, W` 从外到内排列，stride 是 `(C*H*W, H*W, W, 1)`。`channels_last` 把通道维放到最内层，变成按 `N, H, W, C` 排列，逻辑 shape 仍是 `(N, C, H, W)`，只是 stride 变了。运行 `ml/pytorch/code/06_02_memory_formats.py`：

```python
nchw = torch.randn(2, 3, 4, 5)
cl = nchw.contiguous(memory_format=torch.channels_last)
```

```text
shape= (2, 3, 4, 5) stride= (60, 20, 5, 1)
is_contiguous(): True
is_contiguous(channels_last): False
cl stride= (60, 1, 15, 3)
is_contiguous(): False
is_contiguous(channels_last): True
copied: True
same values: True
```

`(2, 3, 4, 5)` 的 `channels_last` stride `(60, 1, 15, 3)` 怎么来：

```text
按内存顺序 N, H, W, C 排列：
  C 是最后一维 → stride(C) = 1
  W 的步长 = 经过 C 个通道 → stride(W) = C = 3
  H 的步长 = 经过 W 个位置 × C → stride(H) = W * C = 5 * 3 = 15
  N 的步长 = H * W * C = 4 * 5 * 3 = 60
按逻辑 shape (N, C, H, W) 的槽位写出来 → (60, 1, 15, 3)
```

因此同一份数值有两种合法布局：`nchw.is_contiguous()` 为 `True`、`nchw.is_contiguous(memory_format=torch.channels_last)` 为 `False`；转换后的 `cl` 反过来。只说「这是连续的」会丢失信息，检查布局要写清 memory format。

转换与幂等性（实测）：

```text
cl.contiguous(memory_format=channels_last) is cl: True
cl.contiguous() stride: (60, 20, 5, 1) copied: True
nchw.to(cl) stride: (60, 1, 15, 3) copied: True
cl.to(preserve) is cl: True
empty_like(cl) stride: (60, 1, 15, 3)
```

- `cl.contiguous(memory_format=torch.channels_last)` 已是目标布局，返回自身；`cl.contiguous()` 回到标准布局并复制。
- `tensor.to(memory_format=torch.channels_last)` 等价于 `contiguous(memory_format=...)` 的转换版；`to(memory_format=torch.preserve_format)` 在已是目标布局时返回自身。
- `torch.empty_like(nchw, memory_format=torch.channels_last)` 创建的输出直接采用 `channels_last`。

`contiguous` 与 `preserve_format` 直接组合不受支持，会报：

```text
cl.contiguous(preserve_format): RuntimeError: preserve memory format is unsupported by the contiguous operator
```

想保留原布局时用 `.to(memory_format=torch.preserve_format)`，不要传给 `.contiguous()`。

### `channels_last` 对 view / reshape 的影响

`cl` 对标准布局是「非连续」的，因此：

```text
cl.view(-1): RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
cl.reshape(-1): (120,) copied: True
cl.flatten(): (120,) copied: True
```

`reshape(-1)` 和 `flatten()` 都会把 `cl` 复制成标准连续的一维张量。如果模型在卷积后立刻 `flatten()` 接全连接层，这一步的拷贝是 `channels_last` 布局的固有成本；反过来，卷积层之间保持 `channels_last` 可以减少 NHWC 到 NCHW 的重排（具体收益取决于后端和形状，在 Ch 19 / Ch 20 实测）。

### 3D 与更高维：`channels_last_3d`

5D 张量（如视频 `(N, C, D, H, W)`）有对应的 `torch.channels_last_3d`，实测：

```text
stride: (360, 1, 90, 18, 3)
is_contiguous(): False
is_contiguous(channels_last_3d): True
```

stride 公式是 `N` 步长 `D*H*W*C`、`C` 为 1、`D` 步长 `H*W*C`、`H` 步长 `W*C`、`W` 步长 `C`。检查方式同样是显式传 `memory_format`。

## 对比与取舍

| 操作 | 是否拷贝 | 结果布局 | 用途/注意 |
|---|---|---|---|
| `t()` / `transpose` / `permute` | 否 | 转置后的 stride | 零拷贝调整视角；下游若要求连续需 `.contiguous()` |
| `view` | 否（否则报错） | 指定 shape 的 stride | 对布局有硬要求时首选，失败即暴露问题 |
| `reshape` | 能视图则否，否则拷贝 | 标准连续（拷贝时） | 通用改 shape；可能静默分配内存 |
| `contiguous()` | 仅当不连续时 | 标准连续 | 传给要求连续布局的 kernel；做之前确认是否已连续 |
| `contiguous(memory_format=...)` | 仅当不匹配时 | 指定 memory format | 卷积/推理布局转换 |
| `flatten` | 连续时否，否则拷贝 | 一维 | 展平；对 channels_last / 转置张量会复制 |
| `expand` | 否 | stride 0 | 广播（Ch 04）；写入受别名限制 |
| `as_strided` | 否 | 手动指定 | 底层视图构造；越界检查有限，易造出重叠布局 |

## 踩雷集锦

1. **`transpose` 之后直接 `view(-1)`。** `x.t()` 不连续，`view(-1)` 会抛 `RuntimeError: view size is not compatible ...`；要么先 `.contiguous()`，要么用 `.reshape(-1)` 并接受可能拷贝。
2. **以为 `reshape` 一定是视图。** `t.reshape(-1)` 静默分配新内存（`data_ptr` 变化）；在训练循环中反复对转置结果做 `reshape` 或 `flatten`，会累积拷贝和峰值内存。需要「必须共享」时用 `view`。
3. **把 `.data` 当 `detach()` 用。** 两者都共享 storage、`requires_grad=False`，但 `.data` 不更新 `_version`；本机实测 `.data[0] = 5.0` 后 `y2._version` 仍为 0，反向无报错地用了新值。改数据用 `detach().clone()`，不要用 `.data`。
4. **`detach` 后原地修改以为安全。** `d = y.detach(); d[0] = 5.0` 会同时改 `y` 并推进 `_version`，之后 `out.backward()` 报「modified by an inplace operation」。要独立副本用 `.clone()`。
5. **用 `is_contiguous()` 判断 `channels_last`。** 它默认检查标准连续布局，对 `channels_last` 返回 `False`；必须显式 `is_contiguous(memory_format=torch.channels_last)`。反过来，`contiguous(memory_format=torch.preserve_format)` 会报 `preserve memory format is unsupported by the contiguous operator`。
6. **对 `as_strided` 的重叠布局写入。** 构造时只检查 storage 越界，不防止重叠；重叠视图的某个元素写入会改变多个逻辑位置。业务代码优先用 `unfold`/`narrow`/`expand`，只有在写底层 kernel 或 im2col 时才手动算 stride。

## 进阶：再往深一层

### `view(dtype)`：按字节重新解释

`Tensor.view(dtype)` 不改变数据，只改变元素类型和最后一维的长度。实测（`06_01_views_and_contiguity.py`）：

```text
int64(4) -> float32: (8,) torch.float32
[0.0, 0.0, 1.401298464324817e-45, 0.0, 2.802596928649634e-45, 0.0, 4.203895392974451e-45, 0.0]
```

4 个 `int64` 共 32 字节，按 `float32` 读成 8 个元素。要把比特位从整数格式解释成浮点，这个接口能零拷贝地做到；但结果的数值通常没有意义，除非你明确知道自己在做位模式重解释。它要求最后一维连续、最后一维字节数能被新 dtype 大小整除，否则报错。

### 为什么算子关心 contiguity

- **`view`/`reshape` 自身**依赖 stride 关系判断能否零拷贝。
- **CPU `TensorIterator`**：对二元算术，它会在运行时根据输入 stride 选择连续/非连续循环、向量化路径；输出通常分配为连续布局。非连续输入经常退到较慢的逐元素路径（具体行为取决于算子与版本，Ch 19 可实测）。
- **oneDNN / MKLDNN**：某些路径要求特定布局或在内部先做重排；`channels_last` 对卷积权重/激活可能减少重排。
- **CUDA / cuDNN**：NHWC 卷积在 Tensor Core 上通常更高效；搬运与 kernel 选择见 Ch 20 / Ch 21。
- **`torch.compile`**：stride 是图里的元数据；动态形状、非连续输入会影响 guard 与生成代码（Ch 22）。

所以 `.contiguous()` 不是「保险开关」：它把一切变标准连续，可能帮了某个 kernel，却破坏了另一个 kernel 喜欢的 `channels_last`，并在不需要时复制。正确做法是先确认下游要求，再在边界处做一次布局转换。

### 与 Ch 04 的 stride 0 对照

`expand` 是 `as_strided` 的一个受控特例：把扩展维的 stride 设为 0，让多个逻辑位置共享一个存储地址。Ch 04 里 `e += 1` 报错、`e[0,0] = 9` 影响源张量，本质都是这里的 stride 0。加上本章的 `_version` 和视图概念，可以完整解释「视图写入什么时候被允许、什么时候被拒绝、什么时候悄悄影响原张量」。

## 动手练习

1. 构造 `x = torch.arange(12).reshape(3, 4)`，写出它的 `stride()`；预测 `x.t()`、`x.permute(1, 0)`、`x.t().T` 的 `is_contiguous()` 并用脚本验证。
2. 在 `x.t()` 上分别运行 `.view(-1)`、`.reshape(-1)`、`.contiguous().view(-1)`，记录三次的异常或 `data_ptr` 变化，解释哪一步复用了内存。
3. 把 `x` 改成 `torch.empty_strided((2, 1, 4), (4, 77, 1))`，验证 `is_contiguous()` 为真；再把 stride 改成 `(99, 77, 1)`，观察结果。
4. 用 `N, C, H, W = 2, 3, 4, 5` 手算 `channels_last` 的 stride，然后用 `torch.randn(N, C, H, W).contiguous(memory_format=torch.channels_last)` 验证；再检查 `is_contiguous()` 与 `is_contiguous(memory_format=torch.channels_last)` 的返回值。
5. 写一个 `y`（`requires_grad=True`）和 `out = (y*y).sum()`，分别用 `y.detach()[0] = 5` 与 `y.data[0] = 5` 修改，记录 `_version`、是否报错和梯度值；思考为什么一种行为比另一种安全。

## 本章重点整理

- 张量 = storage + `shape` + `stride` + `storage_offset`；`is_contiguous()` 检查标准连续布局，size=1 的维不参与 stride 一致性判断，空张量视为连续。
- `transpose`/`permute`/`t()`/`select`/`narrow`/`squeeze`/`unsqueeze` 是零拷贝视图；`view` 只在目标布局可表达时成功，否则报错；`reshape` 能 view 则 view、否则 clone。
- `contiguous()` 在已经连续时返回自身，不连续时复制成标准连续布局；`contiguous(memory_format=...)` 处理 `channels_last` / `channels_last_3d`。
- `detach()` 共享 storage 且推进版本计数；`.data` 共享 storage 但绕过版本计数，会让反向传播静默使用被修改的数据。
- `as_strided` 与 `empty_strided` 直接控制布局，构造时检查 storage 越界但不阻止重叠；业务代码优先用高层算子。
- `channels_last` 逻辑 shape 仍是 NCHW，stride 是 `(H*W*C, 1, W*C, C)`；它满足 `is_contiguous(memory_format=torch.channels_last)` 而不满足默认 `is_contiguous()`。
- `reshape` 和 `flatten` 在非连续张量上会拷贝；`.contiguous()` 不是免费保险，要先确认下游真正需要哪种布局。

## 自我检核

- [ ] 不看笔记，能写出 `(3, 4)` 标准连续张量的 stride，以及转置后 `.view(-1)` 为什么失败。
- [ ] 能解释 `reshape` 与 `view` 在实现上的分叉：何时 `_reshape_alias`，何时 `clone` + `_unsafe_view`。
- [ ] 能说清 `detach()` 与 `.data` 的区别，并解释为什么 `.data` 修改后反向不报错反而是危险的。
- [ ] 给出 `(N, C, H, W)` 的 `channels_last` stride 公式，并说明 `is_contiguous()` 与 `is_contiguous(memory_format=...)` 的区别。
- [ ] 知道 `as_strided` 的边界检查覆盖什么、不覆盖什么，以及为什么重叠视图的写入要小心。
- [ ] 能说出至少两种情况，`contiguous()` 会制造不必要的拷贝，或破坏更合适的布局。

## 延伸阅读

- **[PyTorch Docs — Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)**
  - **读哪里**：开头的「What is a view?」，以及列出的 view 操作、何时返回 view、哪些操作会强制拷贝的说明。
  - **能学到什么 / 关联**：本章视图家族的官方总表；读完能判断任意一个 pytorch 操作是否可能共享 storage，配合 `data_ptr` 验证。

- **[PyTorch Docs — Tensor Attributes / Memory Format](https://docs.pytorch.org/docs/stable/tensor_attributes.html)**
  - **读哪里**：`torch.memory_format` 与 `torch.channels_last` / `torch.channels_last_3d` 的说明，以及 `is_contiguous` 的参数。
  - **能学到什么 / 关联**：本章 `channels_last` stride 与 `is_contiguous(memory_format=...)` 的规范依据；也解释了 `torch.preserve_format` 的用途。

- **[torch.Tensor.view — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html)**
  - **读哪里**：参数说明、`-1` 的规则，以及「view 要求兼容 stride」和 `view(dtype)` 的说明。
  - **能学到什么 / 关联**：补全 `view` 的错误条件与 `view(dtype)` 的字节重解释；本章 view 小节的边界都能在这里核对。

- **[torch.Tensor.as_strided — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.as_strided.html)**
  - **读哪里**：参数说明和警告段；重点看它不保证不重叠、以及 `storage_offset` 的含义。
  - **能学到什么 / 关联**：本章 `as_strided` 示例的官方依据；理解它后，`expand`、`unfold`、im2col 的 stride 构造都能自己推导。

- **[PyTorch Internals](https://blog.ezyang.com/2019/05/pytorch-internals/)** — Edward Yang（2019）
  - **读哪里**：Tensor 章节中关于 `TensorImpl`、storage、stride、view 的段落。
  - **能学到什么 / 关联**：把本章的 `shape`/`stride`/`storage_offset` 表对应到 C++ 对象字段；再看 Ch 03 的 Tensor 模型，能把「Python 包装 → TensorImpl → StorageImpl」串起来。

- **[torch.Tensor.contiguous — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.contiguous.html)**
  - **读哪里**：`memory_format` 参数的可选值和「already contiguous returns self」语义。
  - **能学到什么 / 关联**：本章 `contiguous` 幂等性与 `channels_last` 转换的官方说明；同时可看到 `contiguous` 与 `to(memory_format=...)` 的分工。

下一章从布局走向设备：`.to()` 在 CPU 与设备间怎么搬数据、`pin_memory` 和 stream 异步为什么必须成对理解，以及无 GPU 的机器上哪些结论只能按官方文档 `guided` 执行。

→ [Ch 07 设备、stream 与异步执行语义](./07-device-streams-and-async.md)
