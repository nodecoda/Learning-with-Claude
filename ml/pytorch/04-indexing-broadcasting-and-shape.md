# Ch 04 — 索引、广播与 shape 语义

> **目标**：说清 PyTorch 索引为什么有的返回视图、有的返回拷贝；掌握广播三条规则与 `expand` / `repeat` 在 stride 和内存上的差别；能从真实错误消息反推 shape 错在哪一维。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`，Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。

## 为什么需要这个？

写模型时，shape 错误比数值错误出现得更频繁：`x[:, None]` 把一个向量变成列向量、`mask` 的维度少了一维、`logits` 和 `labels` 差了一个 batch 维、两个张量在某条轴上长度分别为 3 和 4。这些错误都会在某一层以一个短句报出来：

```text
RuntimeError: The size of tensor a (3) must match the size of tensor b (4) at non-singleton dimension 1
```

要读懂这句话并快速定位，必须知道两件事：索引操作对存储做了什么，以及广播规则怎样把两个 shape 对齐到同一个输出 shape。

历史地看，PyTorch 的索引和广播语义直接继承了 NumPy。这样做的收益是迁移成本低、教程和栈溢出答案通用；代价是 NumPy 里「basic indexing 返回 view、fancy indexing 返回 copy」这种不对称也一起继承下来了。PyTorch 没有把它改成统一拷贝或统一视图，因为两种语义各有明确用途：

- **视图**便宜，切片、转置、扩维都不分配新内存；模型里 `x[:, :, :seq_len]` 这类操作如果每次拷贝，显存和带宽会成倍浪费。
- **拷贝**安全，按索引查表得到的是独立结果，修改它不会意外改到原张量；训练数据增强、重排、mask 选择需要这种隔离。

广播则是另一条设计线：如果没有广播，`x + bias` 就得先手写 `bias.expand_as(x)`；广播把「逻辑上重复」和「物理上复制」分开，让 1 维 bias 在 0 字节额外存储下参与任意 batch 的加法。理解了这一层，`expand` 的 stride 0、`repeat` 的拷贝、以及为什么 `x.expand(...) += 1` 会报错，就都是同一件事的不同侧面。

> 前置：Storage、`shape`、`stride`、`storage_offset` 的模型见 [Ch 03 — Tensor 模型](./03-tensor-model.md)。本章所有「共享存储」判断都用 `untyped_storage().data_ptr()` 验证。

## 先建立直觉

把张量想成「一块一维内存 + 一张坐标换算表」：

```text
storage:  [ 0  1  2  3 | 4  5  6  7 | 8  9 10 11 ]   (12 个 int64)
                  ▲
x = shape (3, 4), stride (4, 1), offset 0
     元素 (i, j) 在 storage 的下标 = offset + i*4 + j*1

basic indexing（切片 / 整数 / None / ...）
     只改 shape、stride、offset，不改 storage
     x[1]     -> shape (4,), stride (1,), offset 4
     x[:, 1]  -> shape (3,), stride (4,), offset 1
     └─ 视图：和 x 共用同一块内存

advanced indexing（整数张量 / bool mask）
     按坐标把选中的元素写进一块新内存
     x[[0, 2]] -> shape (2, 4), stride (4, 1), 新 storage
     └─ 拷贝：改它不影响 x

广播
     (3, 1) + (1, 4) -> (3, 4)
     3x1 在逻辑上复制 4 次，但 stride 的广播维变成 0：
     访问第 0 行和第 2 行落到同一地址，不分配 3x4 的中间输入
```

视图和拷贝的分界线是「结果能不能用原 storage 上一组规则坐标表达」。切片能：起始偏移 + 新 stride 就能描述。按任意索引表取元素不能：结果的下标对应的原 storage 位置不连续、也不成规律，所以必须复制。广播则是在算子内部给输入声明一个「这一维 stride=0」的虚拟形状，输出仍按正常连续内存分配。

## 核心机制：basic indexing 与 advanced indexing

### basic indexing 返回视图

可运行脚本：`ml/pytorch/code/04_01_indexing.py`（仓库根目录执行 `.scratch/pytorch-env/bin/python ml/pytorch/code/04_01_indexing.py`）。以下节选实测输出：

```python
x = torch.arange(12).reshape(3, 4)
row = x[1]
col = x[:, 1]
sub = x[1:, 2:]
print(f"x shape={tuple(x.shape)} stride={x.stride()} offset={x.storage_offset()}")
for name, t in [("x[1]", row), ("x[:, 1]", col), ("x[1:, 2:]", sub)]:
    print(name, tuple(t.shape), t.stride(), t.storage_offset(),
          t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())
```

```text
x shape=(3, 4) stride=(4, 1) offset=0
x[1]       shape=(4,) stride=(1,) offset=4 shared_storage=True
x[:, 1]    shape=(3,) stride=(4,) offset=1 shared_storage=True
x[1:, 2:]  shape=(2, 2) stride=(4, 1) offset=6 shared_storage=True
x[1]: [4, 5, 6, 7]
x[:, 1]: [1, 5, 9]
x[1:, 2:]: [[6, 7], [10, 11]]
```

三个结果都复用同一块 96 字节存储，变的是三件元数据：

| 写法 | shape | stride | storage_offset | 含义 |
|---|---|---|---|---|
| `x[1]` | `(4,)` | `(1,)` | 4 | 第 1 行从第 4 个元素开始，沿行内连续读 4 个 |
| `x[:, 1]` | `(3,)` | `(4,)` | 1 | 第 1 列每读一个元素跳过 4 个 |
| `x[1:, 2:]` | `(2, 2)` | `(4, 1)` | 6 | 行跨度为 4，行内跨度为 1 |

注意 `x[1]` 的 `data_ptr()` 和 `x.data_ptr()` 并不相等（它指向 offset 4 的地址），判断「是否共享同一存储」要看 `untyped_storage().data_ptr()`。只看元素指针会得出错误结论。

Python 层的 `None`（`newaxis`）和 `...`（Ellipsis）同样只改元数据：

```python
print("x[None, :, 1:3].shape:", tuple(x[None, :, 1:3].shape))
print("x[..., -1]:", x[..., -1].tolist())
scalar = x[-1, -2]
print("x[-1, -2]:", scalar.item(), "ndim=", scalar.ndim, "shape=", tuple(scalar.shape))
```

```text
x[None, :, 1:3].shape: (1, 3, 2)
x[..., -1]: [3, 7, 11]
x[-1, -2]: 10 ndim= 0 shape= ()
```

- `None` 在指定位置插入 size=1 的维，stride 取相邻维的组合值。
- `...` 展开为「其余所有维的完整切片」，在不知道维数时写 `x[..., -1]` 比数冒号更稳。
- 负索引按 `size + index` 归一化；用标量整数索引会把那一维消掉，全部维都消掉后得到 0 维张量（`shape=()`），而不是 Python `int`。要拿 Python 数字得显式 `.item()`。

> `x[1]` 得到的是张量；`x[1].item()`、`int(x[1])` 才会触发 Python 标量转换。这个区分在调试 `grad_fn` 和 `torch.compile` 边界时很重要，见 Ch 08 / Ch 22。

### advanced indexing 返回拷贝

索引位置放张量（或 list）会进入 advanced indexing。两种常见形式：

```python
rows = torch.tensor([0, 2])
adv = x[rows]                 # 整数张量索引
mask = x > 5
picked = x[mask]              # bool mask 索引
```

实测：

```text
x[rows]:
tensor([[ 0,  1,  2,  3],
        [ 8,  9, 10, 11]])
adv shape=(2, 4) contiguous=True shared_storage=False
after adv[0, 0] = 999, x[0, 0] = 0
mask dtype: torch.bool mask numel: 12
x[x > 5]: [6, 7, 8, 9, 10, 11] dtype: torch.int64
masked copy shared_storage: False
```

两条关键事实：

1. **结果是新分配的内存。** `adv` 和 `picked` 的 `untyped_storage().data_ptr()` 与 `x` 不同；把 `adv[0, 0]` 改成 999，`x[0, 0]` 仍是 0。想改回原张量，必须写回：`x[rows] = new_values`。
2. **bool mask 的语义是「按位置筛选」。** `x[mask]` 返回 1 维张量，元素按行优先顺序收集所有 `True` 对应位置。mask 的 dtype 必须是 `torch.bool`；`mask` 的 shape 要从左对齐匹配被索引张量（见下）。

多个 advanced 索引同时出现时，它们的索引张量先互相广播，然后把结果维拼起来。混合 basic 切片时，结果 shape 的摆放规则是：**当被 advanced 索引的维相邻时，结果维插在该位置；当它们被切片/其他维隔开时，advanced 结果维统一摆到最前面**。本机实测：

```python
x3 = torch.arange(24).reshape(2, 3, 4)
idx0 = torch.tensor([0, 1])
idx2 = torch.tensor([1, 2])
print(tuple(x3[idx0, :, idx2].shape))   # (2, 3)
print(x3[[0, 1], :, [1, 2]])
```

```text
x3[idx0, :, idx2].shape: (2, 3)
x3[[0, 1], :, [1, 2]]:
tensor([[ 1,  5,  9],
        [14, 18, 22]])
```

`idx0` 和 `idx2` 本应贡献两个结果维，各长 2；但中间隔着一个切片 `:`，两个 advanced 维被广播后合并成一个 `(2,)` 形状并移到最前，后面接中间的 `3`，于是得到 `(2, 3)`。这是 NumPy 的既有规则，PyTorch 2.16 保持一致。写代码时如果同时用多个索引张量，尽量让它们相邻，结果 shape 更直观。

### 索引类型与错误消息

```python
for label, fn in [
    ("int tensors shape mismatch", lambda: x[[0, 1], [0, 1, 2]]),
    ("bool mask shape mismatch", lambda: x[torch.tensor([True, False])]),
    ("float tensor index", lambda: x[torch.tensor([0.0, 1.0])]),
    ("index out of bounds", lambda: x[torch.tensor([0, 12])]),
]:
    try:
        fn()
    except Exception as exc:
        print(f"{label}: {type(exc).__name__}: {exc}")
```

```text
int tensors shape mismatch: IndexError: shape mismatch: indexing tensors could not be broadcast together with shapes [2], [3]
bool mask shape mismatch: IndexError: The shape of the mask [2] at index 0 does not match the shape of the indexed tensor [3, 4] at index 0
float tensor index: IndexError: tensors used as indices must be long, int, byte or bool tensors
index out of bounds: IndexError: index 12 is out of bounds for dimension 0 with size 3
```

从本机 2.16.0 实测还能确认两个细节：

- 索引整数类型接受 `int32` 与 `int64`；`int8`/`int16` 会触发 `IndexError: tensors used as indices must be long, int, byte or bool tensors`。`float` 张量同样被拒绝。
- `uint8` 索引仍被当作 mask 处理，但会打印弃用警告：`indexing with dtype torch.uint8 is now deprecated, please use a dtype torch.bool instead.`（触发位置 `aten/src/ATen/native/IndexingUtils.h:37`）。新代码不要依赖它。

### `index_select`、`gather` 与 `where`

三个经常和高级索引混用的 API 语义不同：

| API | 选择方式 | 输出 shape | 典型用途 |
|---|---|---|---|
| `x[idx]`（advanced） | 每个索引张量各管一维，按广播规则组合 | 索引形状 + 其余切片维 | 重排 batch、过滤样本 |
| `torch.index_select(x, dim, idx)` | 固定一维 `dim`，`idx` 必须是 1 维 | 其余维不变，`dim` 变为 `len(idx)` | embedding 查表、按索引取行 |
| `torch.gather(x, dim, idx)` | `idx` 与输出同 shape，每个输出元素指出该维取哪个位置 | 与 `idx` 相同 | 分类 logits 按 label 取分数、beam search |

真实输出（`04_01_indexing.py`）：

```python
src = torch.arange(12).reshape(3, 4)
print(torch.index_select(src, 0, torch.tensor([2, 0])))
gidx = torch.tensor([[0, 2], [1, 3], [0, 3]])
print(torch.gather(src, 1, gidx))
a = torch.tensor([1.0, -2.0, 3.0])
print(torch.where(a > 0, a, 0.0).tolist())
print(torch.where(a > 0, 1.0, -1.0).tolist())
```

```text
tensor([[ 8,  9, 10, 11],
        [ 0,  1,  2,  3]])
tensor([[ 0,  2],
        [ 5,  7],
        [ 8, 11]])
[1.0, 0.0, 3.0]
[1.0, -1.0, 1.0]
```

`torch.where(condition, input, other)` 的 `condition` 必须是 bool 张量，`input`/`other` 可以是张量或 Python 标量，三者按广播规则对齐。条件传成 float 会得到：

```text
RuntimeError: where expected condition to be a boolean tensor, but got a tensor with dtype Float
```

## 广播：三条规则与底层实现

广播只回答一个问题：两个形状能否扩展成同一个形状？规则按从右到左逐维检查：

1. **右对齐**：维数不同时，在较短的 shape 左边补 1。
2. **长度为 1 的维可以扩展**成另一边的长度；两边都是 1 或相等时，结果取该长度。
3. **能扩展就成对；不能扩展（两边都大于 1 且不相等）就抛错**，不会尝试交换轴或截断。

`torch.broadcast_shapes` 可以单独算输出形状而不分配数据（`04_02_broadcasting.py`）：

```python
print(torch.broadcast_shapes((3, 1), (1, 4)))        # torch.Size([3, 4])
print(torch.broadcast_shapes((2, 3, 1), (4,)))       # torch.Size([2, 3, 4])
print(torch.broadcast_shapes((8, 1, 6, 1), (7, 1, 5)))  # torch.Size([8, 7, 6, 5])
```

第三个例子的对齐过程：

```text
        8  1  6  1
           7  1  5      ← 左边补 1，再逐维比较
-------------------
        8  7  6  5      ← 1 扩成 7、6 保留、1 扩成 5
```

底层实现在 `aten/src/ATen/ExpandUtils.cpp` 的 `infer_size_impl`（GitHub `v2.16.0`，行 17–45）：从最后一维往前遍历，较短张量缺失的维取 1；如果两边都不是 1，就用 `TORCH_MAYBE_SYM_CHECK` 检查相等，否则报出你在开头见过的错误。这里还处理了 symbolic shape（`SymInt`），所以 `torch.compile` 下动态 shape 走的是同一套规则。

广播失败的真实消息（`04_02_broadcasting.py`）：

```python
try:
    torch.broadcast_shapes((2, 3), (3, 2))
except Exception as exc:
    print(f"mismatch: {type(exc).__name__}: {exc}")
```

```text
mismatch: RuntimeError: Attempting to broadcast a dimension of length 2 at -1! Mismatching argument at index 1 had (3, 2); but expected shape should be broadcastable to [2, 3]
```

这条消息里的 `at -1` 指最后一维（`-1`），`index 1 had (3, 2)` 指第二个参数。看报错时先把两个 shape 从右对齐写出来，再找第一个都为非 1 且不相等的维。

## `expand`、`broadcast_to` 与 `repeat`：同一形状，两种内存

`expand` 把 size=1 的维变成目标长度，做法是把该维的 stride 设为 0，并共享原 storage（`04_02_broadcasting.py`）：

```python
v = torch.tensor([1.0, 2.0, 3.0])
e = v.expand(2, 3)
print(tuple(e.shape), e.stride(),
      e.untyped_storage().data_ptr() == v.untyped_storage().data_ptr())
print(e[0].data_ptr() == e[1].data_ptr())
```

```text
v shape=(3,) stride=(1,)
e shape=(2, 3) stride=(0, 1)
shared_storage: True
e[0].data_ptr == e[1].data_ptr: True
tensor([[1., 2., 3.],
        [1., 2., 3.]])
```

`expand` 的规则细节：

- 目标维数必须大于等于原维数，左边补的维也被看作 size=1，可扩成任意长度；
- 目标长度写 `-1` 表示「沿用原长度」：`v.expand(2, -1)` 得到 `(2, 3)`；
- 非 1 维不能改成别的尺寸，`v.expand(2, 4)` 的真实错误：

```text
RuntimeError: The expanded size of the tensor (4) must match the existing size (3) at non-singleton dimension 1.  Target sizes: [2, 4].  Tensor sizes: [3]
```

`torch.broadcast_to(v, (2, 3))` 与 `expand` 同义，`v.expand_as(other)` 等价于 `v.expand(other.shape)`。三者在 2.16 都返回 stride 0 的视图。

源码 `aten/src/ATen/native/TensorShape.cpp` 的 `expand`（行 1266–1293）先做维数检查，再调用 `inferExpandGeometry_dimvector`，最后 `self.as_strided(...)` 返回视图。`inferExpandGeometryImpl`（`ExpandUtils.cpp` 行 65–117）在 `size != targetSize` 时把 `stride = 0`——这就是「不复制」的实现方式。`repeat`（`TensorShape.cpp` 行 1848 起）先 `expand` 再 `empty(target_size)`，最后把数据拷贝进去，所以它一定分配新存储：

```python
r = v.repeat(2, 1)
print(tuple(r.shape), r.stride(),
      r.untyped_storage().data_ptr() == v.untyped_storage().data_ptr())
r[0, 0] = 77.0
print("r[0] =", r[0].tolist(), "v =", v.tolist())
```

```text
r shape=(2, 3) stride=(3, 1)
shared_storage: False
after r[0, 0] = 77.0: r[0] = [77.0, 2.0, 3.0] v = [1.0, 2.0, 3.0]
v.repeat(2, 2):
tensor([[1., 2., 3., 1., 2., 3.],
        [1., 2., 3., 1., 2., 3.]])
```

注意 `repeat` 不是「在广播维度上重复」：`v.repeat(2, 2)` 的第二个参数把最后一维本身铺了两遍；`expand` 要求目标维本来就是 1 或 `-1`。两者从不同时间点消费同一形状：`expand` 要输入维为 1，`repeat` 对任意维做平铺。

### `expand` 是视图，写入会穿透或报错

`expand` 的 stride 0 意味着多个逻辑元素指向同一地址。PyTorch 允许对单个元素赋值，也允许很多不改变元素数量的视图操作，但当一次写入会让同一地址被写多次时，会拒绝：

```python
v2 = torch.tensor([1.0, 2.0, 3.0])
e2 = v2.expand(2, 3)
e2[0, 0] = 9.0
print("v2 =", v2.tolist())
print(e2)
try:
    e2 += 1
except Exception as exc:
    print(f"e2 += 1 -> {type(exc).__name__}: {exc}")
```

```text
after e2[0, 0] = 9.0: v2 = [9.0, 2.0, 3.0]
e2 =
tensor([[9., 2., 3.],
        [9., 2., 3.]])
e2 += 1 -> RuntimeError: unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation.
```

两个现象都来自同一份 storage：

- `e2[0, 0] = 9.0` 只写一个地址，PyTorch 不阻止，但 `v2[0]` 跟着变了，`e2[1, 0]` 也显示 9.0。这就是视图的穿透效果。
- `e2 += 1` 会让 `(0,0)` 和 `(1,0)` 这两个逻辑元素都指向的地址被加两次；PyTorch 检测到「一次写入中多个元素别名同一地址」后直接拒绝。先 `e2.clone()` 变成独立张量再做原地运算，或在 `no_grad` 外分配新张量，才符合预期。

## 广播错误与 in-place 形状约束

广播不止出现在二元算术里。任何接收多张量的算子（`torch.where`、`torch.maximum`、`torch.add`）都按同一规则对齐。in-place 算子还多一条约束：**输出形状固定为被改写张量的形状**，右边只能广播到这个形状，不能把左边撑大。

```python
out = torch.zeros(2, 3)
try:
    out += torch.arange(4)
except Exception as exc:
    print(f"out += arange(4) -> {type(exc).__name__}: {exc}")
```

```text
out += arange(4) -> RuntimeError: The size of tensor a (3) must match the size of tensor b (4) at non-singleton dimension 1
```

如果左边是 `(2, 1)` 而右边是 `(2, 3)`，同样不合法：`(2, 1) += (2, 3)` 的真实报错是 `RuntimeError: output with shape [2, 1] doesn't match the broadcast shape [2, 3]`。判断方式：先按右对齐求 `broadcast_shapes(out.shape, rhs.shape)`，结果必须恰好等于 `out.shape`；否则 in-place 不合法。非 in-place 的 `out = out + rhs` 允许输出变成 `(2, 3)`，因为它会分配新张量。

## 隐式广播的内存代价

广播让表达式短，但不会消除输出分配。`(512, 1) + (1, 512)` 的输出是完整的 `(512, 512)`：

```python
p = torch.ones(512, 1)
q = torch.ones(1, 512)
z = p + q
nbytes = z.numel() * z.element_size()
print(tuple(z.shape), z.numel(), nbytes, f"({nbytes / 1024:.0f} KiB)")
```

```text
z shape=(512, 512) numel=262144 bytes=1048576 (1024 KiB)
p numel=512 q numel=512 z numel=262144
```

两个输入各 512 个 float32（共 4 KiB），中间输出 1 MiB。如果是 `(B, T, 1) - (1, 1, V)` 这样的 logits 运算，输出大小是 `B × T × V`；模型里的显存峰值往往就由这些「一行表达式」决定。**输入广播不分配，输出一定分配**；想让某一步不分配，要么把规约提前（例如先对输入求均值再广播），要么把计算改写成分块循环或融合 kernel（Ch 19 / Ch 22）。

## 对比与取舍

| 操作 | 是否分配新内存 | 结果 stride | 什么时候用 | 主要风险 |
|---|---|---|---|---|
| 切片 / 整数 / `None` / `...` | 否（视图） | 继承并改写 | 切片序列、扩维、取行 | 与原张量共享，写入穿透 |
| 高级索引（int tensor / bool mask） | 是（拷贝） | 连续 | 按索引取子集、过滤 | 大索引表造成额外分配 |
| `expand` / `broadcast_to` | 否（视图） | 扩展维 stride=0 | 把 1 维扩成目标形状供算子使用 | 原地修改报错，单点写入穿透 |
| `repeat` | 是（拷贝） | 连续 | 真的要把数据平铺多份 | 容易误当 expand 用，内存翻倍 |
| `torch.where(cond, a, b)` | 是 | 连续 | 条件选择，可替代 mask 赋值 | `cond` 必须是 bool，且参与广播 |
| `index_select` / `gather` | 是 | 连续 | 固定维查表 / 逐元素收集 | `gather` 的 `idx` 形状必须匹配输出 |

## 踩雷集锦

1. **把 bool mask 和整数索引混为一谈。** `x[torch.tensor([0, 1])]` 是按行号取两行；`x[torch.tensor([True, False])]` 是 mask，shape 必须和被索引张量的前几维匹配。本机 2.16 里 `uint8` 掩码仍被接受但会警告，`int8`/`int16` 索引直接 `IndexError`，`float` 索引也报错。拿不准时用 `.bool()` 或 `.long()` 显式转换。
2. **以为高级索引返回视图。** `sub = x[rows]` 后执行 `sub.fill_(0)` 不会改 `x`。要修改原张量必须写回 `x[rows] = ...`；如果目标是就地修改一个视图，用切片 `x[0:2]`，不是索引张量。
3. **对 `expand` 的结果做原地运算。** `e = x.expand(...)` 后 `e += 1` 会抛「more than one element ... refers to a single memory location」；单元素赋值不会抛错，但会直接改到源张量。要独立修改就 `e = x.expand(...).clone()`。
4. **以为广播不占内存。** `a + b` 的输出总是新分配；`(B, T, 1) + (1, 1, V)` 会产生 `B×T×V` 的中间张量。能提前规约、分块或融合的步骤，不要靠「一行广播」硬撑。
5. **忽略 `torch.tensor([1, 2])` 默认是 `int64`。** 它做索引没问题，但拿去做除法会得到 `float32`（`a / b`），`//` 则是 int64 的向下取整（`-7 // 2 == -4`）。混入 `float` 标量时结果又变成 `float32`，参与 `log`/`softmax` 前应显式 `.float()` 或指定 `dtype`。
6. **多个 advanced 索引被隔开时结果维跑到最前。** `x3[idx0, :, idx2]` 返回 `(2, 3)` 而不是 `(2, 3, 2)`；需要保留原布局时把索引张量放在相邻位置，或拆成两次索引。

## 进阶：再往深一层

### 广播与 autograd 的接口

前向广播把 `(3, 1)` 的输入扩成 `(3, 4)` 的输出；反向时梯度必须从 `(3, 4)` 缩回 `(3, 1)`，做法是对被广播的维求和（unbroadcast）。这项逻辑在 autograd 的 `sum_to_size` / `expand` 反向节点里，Ch 08 会看到最小例子。这里可以先记住结果：**广播不会造成梯度形状不一致，但会让「一次标量 loss 对广播源张量的梯度」等于多个输出的梯度之和**。

### `torch.where` 与掩码赋值的区别

`torch.where` 总是返回新张量；`x[mask] = value` 是高级索引的 in-place 写入，直接修改原存储。两者在 autograd 下的语义也不同：对 `masked_select` / 高级索引做反向只把梯度回传到被选中的位置（Ch 08 / Ch 10）。调试 NaN 时常见写法 `x = torch.where(torch.isnan(x), 0.0, x)` 是安全的新张量；`x[torch.isnan(x)] = 0` 虽然也能工作，但在计算图里会对被修改张量做原地写，可能撞上版本计数检查（Ch 06 会显示同样的报错）。

### 什么时候该用 `expand`，什么时候该用 `repeat`

- 只是为了让某个算子接受可广播形状：用 `expand`，零拷贝。
- 需要把同一组系数当作独立参数参与后续 in-place 更新（如 Adam 的 `exp_avg` 状态）：用 `repeat` 或 `expand(...).clone()`，否则更新的是同一个地址。
- 需要让数据在内存中真的连续重复（例如构造 `repeat_interleave` 风格输入、拼接 batch）：用 `repeat`，但先估算 `numel() * element_size()`，避免无意中把显存放大一个数量级。

## 动手练习

1. 用 `torch.arange(24).reshape(2, 3, 4)` 构造张量，分别验证：`x[1]`、`x[1, :, 1:3]`、`x[[0, 1]]`、`x[x > 10]`、`x[:, [0, 1]]` 的 `shape`、`stride()` 和 `untyped_storage().data_ptr()`，判断谁是视图谁拷贝。
2. 故意写一个 advanced 索引：`x[[0, 1], [0, 1, 2]]`，记录完整 `IndexError`；把其中一个索引改成可广播形状后重跑，观察输出 shape 如何变化。
3. 构造 `(3, 1)` 和 `(1, 4)`，比较 `a + b`、`a.expand(3, 4) + b`、`a.repeat(1, 4) + b` 三个结果的值与 `stride()`；再用 `data_ptr` 证明只有 `expand` 分支在输入侧没有复制。
4. 对 `v = torch.arange(3.)` 执行 `e = v.expand(2, 3)`，先改 `e[0, 1]`，再试 `e *= 2` 和 `e.add_(1)`，记录哪些操作被拒绝、哪些静默改了 `v`。
5. 用 `torch.broadcast_shapes` 找出 `(2, 1, 4)` 与 `(3, 4)` 的广播结果；再构造一个失败的 shape 对，抄下报错里 `at -k` 的位置并解释它指向哪一维。

## 本章重点整理

- 索引分成两条路：basic indexing 只改 `shape`/`stride`/`storage_offset`，共享 storage；advanced indexing（整数张量、bool mask）分配新存储。
- bool mask 的 shape 要从左对齐匹配；多个 advanced 索引先广播，且被非 advanced 维隔开时结果维移到最前。
- 广播三条规则：右对齐补 1、1 可扩展、非 1 必须相等；`broadcast_shapes` 可单独求输出形状。
- `expand` / `broadcast_to` 是 stride 0 的视图，`repeat` 是分配拷贝；`expand` 结果原地整体写入会因单地址多元素被拒绝，单元素写入会穿透到源张量。
- in-place 运算的输出形状固定为左侧形状，广播结果必须恰好等于它；非 in-place 才能撑大输出。
- 隐式广播不分配输入，但一定分配输出；大维度上的广播表达式是显存峰值常见来源。
- `index_select` 固定维度取行，`gather` 逐输出元素取索引，`where` 做 bool 条件选择。

## 自我检核

- [ ] 不看笔记，能说出为什么 `x[1]` 和 `x[[1]]` 一个是视图、一个是拷贝。
- [ ] 能解释 `x[rows]` 改完为什么不会影响 `x`，以及怎样把改动写回原张量。
- [ ] 给出 `(2, 3, 1)` 与 `(4,)` 的广播结果，并解释每一步对齐。
- [ ] 能画出 `expand` 后的 stride 0 结构，并说明 `e += 1` 为什么报错而 `e[0,0] = 9` 不报错。
- [ ] 看到 `The size of tensor a (3) must match ... dimension 1` 时，能定位是哪两个张量的哪一维冲突。
- [ ] 能说出三种会复制内存的索引/广播操作，以及两种零拷贝视图操作。

## 延伸阅读

- **[PyTorch Notes — Broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html)**
  - **读哪里**：开头「General semantics」和「Backwards compatibility」两节，对照本章三条规则；再看里面给的 shape 示例。
  - **能学到什么 / 关联**：这是广播规则的规范来源；读完后能自己推导任意两个 shape 的结果，也能解释为什么 `expand` 被实现为 stride 0。

- **[torch.Tensor.expand — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.expand.html)**
  - **读哪里**：参数说明、`-1` 的含义和「returned tensor cannot be modified in-place」的注意段。
  - **能学到什么 / 关联**：补全本章 `expand` 的边界情况（新前导维、`-1`、非单例维报错），对应本章的 `expand` 小节。

- **[torch.broadcast_shapes — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/stable/generated/torch.broadcast_shapes.html)**
  - **读哪里**：整页很短，重点看示例和「useful for verifying」的说明。
  - **能学到什么 / 关联**：不分配内存就能预检 shape，适合放在自定义层或数据管线的入口做断言。

- **[PyTorch Internals](https://blog.ezyang.com/2019/05/pytorch-internals/)** — Edward Yang（2019）
  - **读哪里**：从「A tensor is a view」附近开始，读到 stride、storage offset 和 broadcasting 的部分。
  - **能学到什么 / 关联**：把本章的视图表放回 `TensorImpl`/`StorageImpl` 对象图；后面 Ch 06 的内存布局与 Ch 03 的存储模型都靠这篇建立直觉。

- **[torch.where — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/stable/generated/torch.where.html)**
  - **读哪里**：三参数重载的说明与广播示例；一参数版本（`nonzero` 等价）可略读。
  - **能学到什么 / 关联**：条件张量必须 bool、输出形状按广播决定，和本章的 mask 小节直接对应。

索引解决「取哪些元素」，下一章解决「这些元素用什么数值类型存和算」：dtype 决定一次加减是否会溢出、舍入误差落在哪一位。

→ [Ch 05 dtype、类型提升与数值边界](./05-dtype-promotion-and-numerics.md)
