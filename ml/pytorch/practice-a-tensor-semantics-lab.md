# 练习 A — Tensor 语义实验室

> **目标**：用纯 Python 重写 Ch 03–06 的四类核心语义——row-major stride、view 兼容性与新 stride、广播 shape、expand stride——再用 `torch.empty_strided` / `Tensor.view` / `torch.broadcast_shapes` / `Tensor.expand` 的真实行为做 oracle 校验。完成后你能手算任意 shape/stride 组合，并能读懂 `computeStride_impl` 这类 C++ 实现。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu` + `pytest 9.2.0`，Linux x86_64，无 GPU。以下示例与测试均为本机实测；脚本放在 `ml/pytorch/code/practice_a_*.py`。

## 背景与动机

模型里几乎所有「形状对了但内存不对」的问题，最后都能归结为两个元组：`shape` 和 `stride`。`transpose` 之后 `.view(-1)` 报错、`expand` 看起来没占内存却改不了、零维张量或空张量在 reshape 时行为诡异、`torch.export` 的动态 shape 约束、写 Triton/CUDA kernel 时的下标计算——这些都不是 API 记忆题，而是要能从 `(shape, stride)` 推导出「第 i 个逻辑元素落在哪个 storage 偏移」。

PyTorch 自己把规则写成了 C++：

- 连续 stride 的计算在 `c10/core/TensorImpl.cpp` / `TensorUtils.cpp` 的 `defaultStrides`；
- view 是否合法、新 stride 是多少，在 `aten/src/ATen/TensorUtils.cpp` 的 `computeStride_impl`（v2.16.0 约第 327 行）；
- 广播 shape 在 `aten/src/ATen/ExpandUtils.cpp` 的 `infer_size_impl`；
- `expand` 的 stride 推导在同一个文件的 `inferExpandGeometryImpl`。

这个练习要求你先不看这些实现，靠语义推导写出一份纯 Python 版本，再用 `torch` 当 oracle 逐项对拍。和直接读源码相比，先自己写一遍会暴露你对 size-1 维度、零元素张量、0 与 1 广播、新前导维 stride 这些边界条件到底哪里含糊。

## 任务规格

在 `ml/pytorch/code/practice_a_tensor_lab.py` 中实现下列 5 个函数（这些函数内部**不得调用 torch**；torch 只允许出现在测试与 oracle 校验中）：

| 函数 | 签名 | 契约 |
|---|---|---|
| `compute_strides` | `(shape: Sequence[int]) -> tuple[int, ...]` | 与 `torch.empty(shape).stride()` 完全一致 |
| `compute_view_strides` | `(shape, strides, new_shape) -> tuple[int, ...] \| None` | 等价于 `torch.empty_strided(shape, strides).view(new_shape).stride()`；不可 view 返回 `None` |
| `is_view_compatible` | `(shape, strides, new_shape) -> bool` | `compute_view_strides(...) is not None` |
| `get_broadcast_shape` | `(shapes: Iterable[Sequence[int]]) -> tuple[int, ...]` | 与 `torch.broadcast_shapes(*shapes)` 一致；冲突抛 `ValueError` |
| `expand_shape_stride` | `(shape, strides, target_shape) -> tuple[int, ...]` | 与 `torch.empty_strided(shape, strides).expand(target_shape).stride()` 一致；非法扩展抛 `ValueError` |

### 通用输入约定

- shape / strides / target_shape 都是非负整数序列（`target_shape` 允许 `-1`，见下）。元素不是 `int`（`bool` 也不算）→ `TypeError`；遇到负值 → `ValueError`。
- `strides` 的长度必须等于 `shape` 的长度，否则 `ValueError`。本练习核心版本不接受负 stride 和非零 `storage_offset`（这两个留给延伸挑战）。
- 返回类型统一为 `tuple[int, ...]`，不返回 `torch.Size`，不修改输入。
- 边界对象：0 维张量（`shape == ()`）、空张量（至少一个维度为 0）、size 为 1 的维度、补零 stride（广播得到的 stride 0）。

### 1. `compute_strides(shape)`

- 按 C-order（row-major）从最右维开始累乘：最右维 stride 为 1，向左依次乘 `max(dim, 1)`。
- 0 维 shape 返回 `()`。
- **零尺寸维按 1 参与累乘**，这样才和 PyTorch 一致：`(0, 3) -> (3, 1)`、`(2, 0, 4) -> (4, 4, 1)`、`(3, 0, 5, 0) -> (5, 5, 1, 1)`。如果直接拿 `0` 去乘，就会得到 `(0, 4, 1)` 这类与 `torch.empty` 不符的结果。

### 2. `compute_view_strides(shape, strides, new_shape)` 与 `is_view_compatible`

契约是复刻 `torch.empty_strided(shape, strides).view(new_shape)` 的行为：成功时返回结果张量的 stride，失败时返回 `None`。规则分四层：

1. **元素数必须相同**：`prod(shape) == prod(new_shape)`，否则 `None`。
2. **0 维源张量**：`shape == ()` 且新 shape 的元素数为 1 时，返回全 `1` 长度的 tuple（例如 `() -> (1, 1)` 得 `(1, 1)`）；元素数不是 1 则 `None`。
3. **空张量（numel == 0）**：新 shape 只要元素数也为 0 就可以 view；若 `shape == new_shape` 保留原 strides，否则返回 `compute_strides(new_shape)`。例如 `(0, 3)` strides `(3, 1)` 可以 view 成 `(0, 4)`（新 stride `(4, 1)`），不能 view 成 `(6,)`。
4. **一般情况**：把旧 shape 从右向左切成若干「连续块（chunk）」。第 `d` 个旧维度能并入当前块，当且仅当 `shape[d] == 1`，或 `strides[d] == 当前块元素数 * 当前块基准 stride`。旧块切完后，新 shape 也必须能从右向左切成**同样数量、每块元素数相同**的块；新 shape 中大小为 1 的维度可以额外消耗。每个新维度的 stride = 它在当前块内的偏移基数 × 该块的基准 stride。
   - 这条规则就是 `aten/src/ATen/TensorUtils.cpp` 里 `computeStride_impl` 的语义；必要时对照源码确认 size-1 维和 `chunk` 边界的细节。
   - 直观例子：`(2, 3, 4)` 连续 strides `(12, 4, 1)` 可以 view 成 `(6, 4)`、`(24,)`、`(2, 12)`；`(2, 3, 4).transpose(1, 2)` 的 `(2, 4, 3)` strides `(12, 1, 4)` 仍然只能 view 成能按块拆分的形状，不能直接拍平成 `(24,)` 或 `(2, 12)`。

`is_view_compatible` 只做布尔判断，不返回新 stride；但测试时建议同时检查 `compute_view_strides` 的具体值。

### 3. `get_broadcast_shape(shapes)`

- 输入是 shape 的可迭代对象，允许为空（返回 `()`）；每个 shape 自身也可以是 `()`。
- 把当前结果与下一个 shape 右对齐后逐维合并：相等取该值；其中一个为 `1` 取另一个；否则抛 `ValueError`。
- 注意 **0 与 1 的规则不是 `max`**：`(0, 3)` 与 `(1, 3)` 广播结果是 `(0, 3)`，因为 `1` 可以变成 `0`；`(0,)` 与 `(2,)` 冲突。
- 缺失的前导维按 `1` 处理；结果必须是 `tuple[int, ...]`。

### 4. `expand_shape_stride(shape, strides, target_shape)`

契约是复刻 `torch.empty_strided(shape, strides).expand(target_shape).stride()`。从 `target_shape` 最右维向左逐维计算：

- `len(target_shape) < len(shape)` → `ValueError`。
- `target_shape` 中的 `-1` 表示「沿用对齐的原始维度大小」，只允许出现在与原始维度对齐的位置；出现在新前导维 → `ValueError`。其它小于 `-1` 的值 → `ValueError`。
- 对齐后的原维度 size 记为 `S`、stride 记为 `T`（新前导维初始 `S = 1`）：
  - `target == S`：保留 stride `T`（包括 `S == 1` 且 `target == 1` 的情况）。
  - `target != S`：只有 `S == 1` 才合法，此时新 stride 为 `0`；否则 `ValueError`。
  - 新前导维的初始 `T = 已算出的右侧维度 size * 右侧维度 stride`（从右往左递推），因此新前导维如果保持大小 1 会拿到一个非零 stride，扩成 >1 后变为 0。
- 0 维源张量（标量）：`target_shape` 不允许出现 `-1`，返回与目标秩等长的全 0 tuple（`torch.tensor(1.0).expand(2, 3).stride() == (0, 0)`）。

### 验收标准

1. 核心函数不接受 torch 依赖；`python ml/pytorch/code/practice_a_tensor_lab.py` 的 `oracle_check` 输出 `matched torch` 且无断言失败。
2. 测试文件 `ml/pytorch/code/practice_a_test.py` 用 pytest 跑通，覆盖正常路径、边界输入与非法输入。
3. 每个函数的返回值、错误类型和异常消息稳定（消息内容可以自定，但错误类型要符合上表）。

## 期望输出范例

运行参考脚本：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/practice_a_tensor_lab.py
```

本机实测输出：

```text
compute_strides((2, 3, 4)) = (12, 4, 1)
compute_strides((2, 0, 4)) = (4, 4, 1)
compute_strides(()) = ()
compute_view_strides((2, 3, 4), (12, 4, 1), (6, 4)) = (4, 1)
is_view_compatible((2, 4, 3), (12, 1, 4), (2, 12)) = False
get_broadcast_shape([(2, 1), (1, 3)]) = (2, 3)
get_broadcast_shape([(0, 3), (1, 3)]) = (0, 3)
expand_shape_stride((1, 3), (3, 1), (4, 3)) = (0, 1)
expand_shape_stride((3,), (1,), (1, 1, 3)) = (3, 3, 1)
get_broadcast_shape([(3,), (4,)]) -> ValueError: cannot broadcast shapes (3,) and (4,) at dimension 0
expand_shape_stride((2, 3), (3, 1), (2, 4)) -> ValueError: cannot expand dimension 1 from 3 to 4
compute_strides((2, -1)) -> ValueError: shape must contain ints >= 0, got (2, -1)
oracle_check: 1234 view/stride cases matched torch
```

四个关键读法：

- `(2, 0, 4)` 的 stride 是 `(4, 4, 1)` 而不是 `(0, 4, 1)`：零尺寸维按 `max(dim, 1)` 参与累乘。
- 转置后的 `(2, 4, 3)` strides `(12, 1, 4)` 不能 view 成 `(2, 12)`：两个维度不再构成同一个连续块。
- `(0, 3)` 与 `(1, 3)` 广播为 `(0, 3)`：大小为 1 的维度可以向 0 广播。
- `expand` 的新前导维 `(1, 1, 3)` 得到 `(3, 3, 1)`：最右原始维 size 3 stride 1，新前导维按 `size * stride = 3 * 1` 递推；如果扩成 4，则 stride 变 0。

## 如果你卡住了

1. **`compute_strides` 先写边界**：从 0 维、1 维和 `(0, 3)` 开始和 `torch.empty(shape).stride()` 对拍；如果 `(2, 0, 4)` 输出 `(0, 4, 1)`，检查你是否漏掉了零尺寸维按 1 处理。
2. **view 不要从左往右硬拼**：先写下 `torch.arange(24).reshape(2, 3, 4).transpose(1, 2)` 的 storage 偏移表，观察哪些维度是一个「连续块」；然后先单独处理标量（0 维）和空张量（numel 0），再写一般块循环。
3. **view 主循环的结构**：用旧维度指针 `tensor_d`、新维度指针 `view_d`、当前块元素数 `tensor_numel` 和块基准 stride `chunk_base_stride`，两边都从右向左走；旧块结束时，用新维度从右向左把 `view_numel` 凑到与 `tensor_numel` 相等，凑不出就返回 `None`。对照 `aten/src/ATen/TensorUtils.cpp` 的 `computeStride_impl` 核对 `shape[tensor_d - 1] == 1` 这个分支。
4. **广播冲突别用 `max`**：`max(0, 1) == 1` 与 PyTorch 的 `(0, 3) + (1, 3) -> (0, 3)` 矛盾；按「相等 / 一侧为 1」三种分支写。
5. **expand 从右向左算**：新前导维的 stride 由「已经算出的右侧维度 size × stride」给出；先把 `-1` 替换成原 size 再做相等判断；原 size 为 1 且目标仍为 1 时保留原 stride，只有扩到 != 1 才置 0。
6. **用 `torch.empty_strided` 做 oracle**：不要只测连续张量；自己构造任意 strides（包括 0 stride 的广播张量、转置后的非连续张量），再和 `x.view(...)` / `x.expand(...)` 对比。

## 实作步骤建议

### Step 1：实现 `compute_strides` 并和 torch 对拍

写出 10 行以内的实现；用 `(), (5,), (2, 3, 4), (0, 3), (2, 0, 4), (3, 0, 5, 0), (1, 2, 1, 3)` 对拍 `torch.empty(shape).stride()`。确认负维度与非 int 的输入错误类型符合规格。

### Step 2：实现 `compute_view_strides` 与 `is_view_compatible`

先写「numel 不等 → None」「标量」「空张量」三个前置分支；再实现从右向左的块循环。用这些用例验收：

- 连续 `(2, 3, 4)` → `(6, 4)`、`(24,)`、`(2, 12)` 成功，返回 stride 与 `x.view(...).stride()` 一致；
- 转置 `(2, 4, 3)` strides `(12, 1, 4)` → `(24,)`、`(2, 12)` 失败；
- size-1 维 `(1, 3, 1, 4)` → `(3, 4)` 成功；
- 空张量 `(0, 3)` → `(0, 4)` 成功、`(6,)` 失败；
- 0 维 `()` → `(1, 1)` 成功、`(2,)` 失败。

### Step 3：实现 `get_broadcast_shape`

先支持两个 shape，再通过循环折叠多个 shape。测试空列表、0 维 shape、`(0, 3)` 与 `(1, 3)`、`(2, 1)` 与 `(1, 3)` 等组合，并对冲突形状验证 `ValueError`。

### Step 4：实现 `expand_shape_stride`

从 `target_shape` 最右维向左遍历；处理新前导维、`-1`、size-1 扩展和非法目标维。重点核对下面四个结果：

- `(1, 3)` strides `(3, 1)` → `(4, 3)` 得 `(0, 1)`；
- `(2, 1, 3)` strides `(3, 3, 1)` → `(2, 5, 3)` 得 `(3, 0, 1)`；
- `(3,)` strides `(1,)` → `(1, 1, 3)` 得 `(3, 3, 1)`；
- `(2, 3)` strides `(3, 1)` → `(-1, -1)` 得 `(3, 1)`。

### Step 5：补齐 pytest 与 oracle 抽检

在 `practice_a_test.py` 中写 `pytest.mark.parametrize` 覆盖正常、边界、非法输入，并加一个确定性 oracle 抽检（小 shape 网格 × 小 target 网格）。运行：

```bash
.scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_a_test.py -q
```

通过标准：全部通过，且 `practice_a_tensor_lab.py` 的 `oracle_check` 无断言失败。

## 完整参考解答

**写完再看！不要偷看**，否则学不到东西。

<details>
<summary>点开参考实作</summary>

```python
"""练习 A — Tensor 语义实验室（参考实现）。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/practice_a_tensor_lab.py
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

Shape = tuple[int, ...]


def _check_ints(value: Iterable[int], name: str, *, minimum: int = 0) -> Shape:
    dims = tuple(value)
    for dim in dims:
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError(f"{name} must contain ints, got {dim!r}")
        if dim < minimum:
            raise ValueError(f"{name} must contain ints >= {minimum}, got {dims}")
    return dims


def _numel(shape: Shape) -> int:
    n = 1
    for dim in shape:
        n *= dim
    return n


def compute_strides(shape: Sequence[int]) -> Shape:
    """C-order stride，与 torch.empty(shape).stride() 一致。"""
    shape = _check_ints(shape, "shape")
    strides = [0] * len(shape)
    running = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = running
        running *= max(shape[i], 1)
    return tuple(strides)


def compute_view_strides(
    shape: Sequence[int],
    strides: Sequence[int],
    new_shape: Sequence[int],
) -> Shape | None:
    """返回 x.view(new_shape) 的 stride；不可 view 时返回 None。"""
    shape = _check_ints(shape, "shape")
    strides = _check_ints(strides, "strides")
    new_shape = _check_ints(new_shape, "new_shape")
    if len(shape) != len(strides):
        raise ValueError("shape and strides must have the same length")
    if _numel(shape) != _numel(new_shape):
        return None
    if not shape:
        return (1,) * len(new_shape)
    if _numel(shape) == 0:
        return strides if shape == new_shape else compute_strides(new_shape)

    view_d = len(new_shape) - 1
    chunk_base_stride = strides[-1]
    tensor_numel = 1
    view_numel = 1
    result = [0] * len(new_shape)
    for tensor_d in range(len(shape) - 1, -1, -1):
        tensor_numel *= shape[tensor_d]
        end_of_chunk = tensor_d == 0 or (
            shape[tensor_d - 1] != 1
            and strides[tensor_d - 1] != tensor_numel * chunk_base_stride
        )
        if end_of_chunk:
            while view_d >= 0 and (
                view_numel < tensor_numel or new_shape[view_d] == 1
            ):
                result[view_d] = view_numel * chunk_base_stride
                view_numel *= new_shape[view_d]
                view_d -= 1
            if view_numel != tensor_numel:
                return None
            if tensor_d > 0:
                chunk_base_stride = strides[tensor_d - 1]
                tensor_numel = 1
                view_numel = 1
    return tuple(result) if view_d == -1 else None


def is_view_compatible(
    shape: Sequence[int],
    strides: Sequence[int],
    new_shape: Sequence[int],
) -> bool:
    """判断 torch.empty_strided(shape, strides).view(new_shape) 是否成功。"""
    return compute_view_strides(shape, strides, new_shape) is not None


def get_broadcast_shape(shapes: Iterable[Sequence[int]]) -> Shape:
    """返回所有 shape 的广播结果；冲突时抛 ValueError。"""
    result: Shape = ()
    for raw in shapes:
        shape = _check_ints(raw, "shape")
        ndim = max(len(result), len(shape))
        merged = [0] * ndim
        for i in range(ndim - 1, -1, -1):
            offset = ndim - 1 - i
            da = len(result) - 1 - offset
            db = len(shape) - 1 - offset
            a = result[da] if da >= 0 else 1
            b = shape[db] if db >= 0 else 1
            if a == b:
                merged[i] = a
            elif a == 1:
                merged[i] = b
            elif b == 1:
                merged[i] = a
            else:
                raise ValueError(
                    f"cannot broadcast shapes {result} and {shape} at dimension {i}"
                )
        result = tuple(merged)
    return result


def expand_shape_stride(
    shape: Sequence[int],
    strides: Sequence[int],
    target_shape: Sequence[int],
) -> Shape:
    """返回 x.expand(target_shape) 的 stride；非法扩展抛 ValueError。

    target_shape 中的 -1 表示沿用对齐维度的原大小，仅允许出现在已有维度上。
    """
    shape = _check_ints(shape, "shape")
    strides = _check_ints(strides, "strides")
    target = _check_ints(target_shape, "target_shape", minimum=-1)
    if len(shape) != len(strides):
        raise ValueError("shape and strides must have the same length")
    if len(target) < len(shape):
        raise ValueError(
            f"target rank {len(target)} must be >= source rank {len(shape)}"
        )
    if not shape:
        if any(t == -1 for t in target):
            raise ValueError("-1 is not allowed for a 0-dim source tensor")
        return (0,) * len(target)

    ndim = len(target)
    tensor_dim = len(shape)
    expanded_sizes = [0] * ndim
    expanded_strides = [0] * ndim
    for i in range(ndim - 1, -1, -1):
        offset = ndim - 1 - i
        dim = tensor_dim - 1 - offset
        size = shape[dim] if dim >= 0 else 1
        stride = (
            strides[dim]
            if dim >= 0
            else expanded_sizes[i + 1] * expanded_strides[i + 1]
        )
        target_size = target[i]
        if target_size == -1:
            if dim < 0:
                raise ValueError(f"-1 is not allowed in new leading dimension {i}")
            target_size = size
        if size != target_size:
            if size != 1:
                raise ValueError(
                    f"cannot expand dimension {i} from {size} to {target_size}"
                )
            size = target_size
            stride = 0
        expanded_sizes[i] = size
        expanded_strides[i] = stride
    return tuple(expanded_strides)


def demo() -> None:
    print("compute_strides((2, 3, 4)) =", compute_strides((2, 3, 4)))
    print("compute_strides((2, 0, 4)) =", compute_strides((2, 0, 4)))
    print("compute_strides(()) =", compute_strides(()))
    print(
        "compute_view_strides((2, 3, 4), (12, 4, 1), (6, 4)) =",
        compute_view_strides((2, 3, 4), (12, 4, 1), (6, 4)),
    )
    print(
        "is_view_compatible((2, 4, 3), (12, 1, 4), (2, 12)) =",
        is_view_compatible((2, 4, 3), (12, 1, 4), (2, 12)),
    )
    print("get_broadcast_shape([(2, 1), (1, 3)]) =", get_broadcast_shape([(2, 1), (1, 3)]))
    print(
        "get_broadcast_shape([(0, 3), (1, 3)]) =",
        get_broadcast_shape([(0, 3), (1, 3)]),
    )
    print(
        "expand_shape_stride((1, 3), (3, 1), (4, 3)) =",
        expand_shape_stride((1, 3), (3, 1), (4, 3)),
    )
    print(
        "expand_shape_stride((3,), (1,), (1, 1, 3)) =",
        expand_shape_stride((3,), (1,), (1, 1, 3)),
    )
    for label, fn in (
        ("get_broadcast_shape([(3,), (4,)])", lambda: get_broadcast_shape([(3,), (4,)])),
        ("expand_shape_stride((2, 3), (3, 1), (2, 4))", lambda: expand_shape_stride((2, 3), (3, 1), (2, 4))),
        ("compute_strides((2, -1))", lambda: compute_strides((2, -1))),
    ):
        try:
            fn()
        except ValueError as exc:
            print(f"{label} -> ValueError: {exc}")


def oracle_check() -> None:
    """用 torch 的真实行为抽检，零失配才通过。"""
    import itertools

    import torch

    checks = 0
    for ndim in range(4):
        for shape in itertools.product(range(3), repeat=ndim):
            t = torch.empty(shape)
            assert compute_strides(shape) == t.stride(), shape
            checks += 1
            numel = t.numel()
            for nndim in range(4):
                for new_shape in itertools.product(range(4), repeat=nndim):
                    n = 1
                    for d in new_shape:
                        n *= d
                    if n != numel:
                        continue
                    mine = compute_view_strides(shape, t.stride(), new_shape)
                    try:
                        expected = t.view(new_shape).stride()
                    except RuntimeError:
                        expected = None
                    assert mine == expected, (shape, new_shape, mine, expected)
                    checks += 1
    print(f"oracle_check: {checks} view/stride cases matched torch")


if __name__ == "__main__":
    demo()
    oracle_check()
```

**解答说明**：

- `compute_strides` 把 `max(shape[i], 1)` 放进累乘，保持与 PyTorch 对零尺寸张量的 stride 约定一致。
- `compute_view_strides` 按 `computeStride_impl` 的结构写成「旧形状切块 → 新形状同 numel 切块 → 分配块内 stride」，并在进入主循环前处理标量与空张量两类特例，避免它们把块循环搞乱。
- `get_broadcast_shape` 逐对折叠，`a == b` 优先于 `a == 1` / `b == 1` 的分支，保证 `0` 与 `1` 广播得到 `0`。
- `expand_shape_stride` 从右向左递推新前导维的 stride；`-1` 先解析成原 size，再做相等/扩展判断，这样 size-1 维在目标也为 1 时能保留 stride。
- 配套测试在 `ml/pytorch/code/practice_a_test.py`，共 52 个用例：含 0 维、空张量、size-1、零 stride、转置非连续、`-1`、负数、rank 不匹配与非单例扩展冲突；并在脚本内跑 1234 项 stride/view 对拍。

</details>

## 测试用例

运行测试：

```bash
.scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_a_test.py -q
```

本机实测（耗时随机器负载浮动）：

```text
..................................................                       [100%]
52 passed in 1.36s
```

| 输入 | 预期输出 / 行为 | 覆盖点 |
|---|---|---|
| `compute_strides((2, 3, 4))` | `(12, 4, 1)` | 普通连续张量 |
| `compute_strides(())` | `()` | 0 维张量边界 |
| `compute_strides((2, 0, 4))` | `(4, 4, 1)` | 空张量、零尺寸维按 1 累乘 |
| `compute_strides((3, 0, 5, 0))` | `(5, 5, 1, 1)` | 多个零尺寸维 |
| `compute_strides((2, -1))` | `ValueError` | 非法输入：负维度 |
| `compute_strides((2.0, 3))` | `TypeError` | 非法输入：非整数维度 |
| `compute_view_strides((2, 3, 4), (12, 4, 1), (6, 4))` | `(4, 1)` | 连续维度合并 |
| `compute_view_strides((2, 3, 4), (12, 4, 1), (24,))` | `(1,)` | 连续张量拍平 |
| `is_view_compatible((2, 4, 3), (12, 1, 4), (2, 12))` | `False` | 非法 view：转置后非连续 |
| `is_view_compatible((2, 4, 3), (12, 1, 4), (24,))` | `False` | 非连续张量不能直接拍平 |
| `compute_view_strides((1, 3, 1, 4), (12, 4, 4, 1), (3, 4))` | `(4, 1)` | size-1 维度可自由拆分 |
| `compute_view_strides((0, 3), (3, 1), (0, 4))` | `(4, 1)` | 空张量 view 到另一零元素形状 |
| `compute_view_strides((0, 3), (3, 1), (6,))` | `None` | 非法输入：零元素与 6 元素不匹配 |
| `compute_view_strides((), (), (1, 1))` | `(1, 1)` | 0 维张量 view 到 numel 1 |
| `compute_view_strides((), (), (2,))` | `None` | 非法输入：0 维张量 numel 不匹配 |
| `compute_view_strides((2, 3), (0, 1), (2, 3))` | `(0, 1)` | 零 stride 广播张量保持形状 |
| `compute_view_strides((2, 3), (0, 1), (6,))` | `None` | 零 stride 张量不能拍平 |
| `get_broadcast_shape([(2, 1), (1, 3)])` | `(2, 3)` | 常规广播 |
| `get_broadcast_shape([])` | `()` | 空形状列表边界 |
| `get_broadcast_shape([(0, 3), (1, 3)])` | `(0, 3)` | 0 与 1 广播得 0 |
| `get_broadcast_shape([(3,), (4,)])` | `ValueError` | 非法输入：广播冲突 |
| `get_broadcast_shape([(0,), (2,)])` | `ValueError` | 非法输入：0 与 2 冲突 |
| `expand_shape_stride((1, 3), (3, 1), (4, 3))` | `(0, 1)` | 广播维 stride 0 |
| `expand_shape_stride((2, 1, 3), (3, 3, 1), (2, 5, 3))` | `(3, 0, 1)` | 中间维扩展为 5 |
| `expand_shape_stride((3,), (1,), (1, 1, 3))` | `(3, 3, 1)` | 新前导维 size 1 的 stride 递推 |
| `expand_shape_stride((2, 4), (4, 1), (1, 2, 4))` | `(8, 4, 1)` | 新前导维 stride = 2 × 4 |
| `expand_shape_stride((2, 3), (3, 1), (-1, -1))` | `(3, 1)` | `-1` 沿用原大小 |
| `expand_shape_stride((2, 3), (3, 1), (2, 4))` | `ValueError` | 非法输入：非单例维不能扩展 |
| `expand_shape_stride((2, 4), (4, 1), (2,))` | `ValueError` | 非法输入：目标秩小于源秩 |
| `expand_shape_stride((3,), (1,), (-1, 3))` | `ValueError` | 非法输入：新前导维不允许 `-1` |
| `expand_shape_stride((), (), (2, 3))` | `(0, 0)` | 0 维张量扩展到任意形状 |
| `expand_shape_stride((), (), (-1,))` | `ValueError` | 非法输入：0 维张量不允许 `-1` |

表中标为 `ValueError` / `TypeError` 的行，测试用 `pytest.raises` 验证；与 torch 行为可比的行（合法 view / 广播 / expand 及 torch 同样抛 `RuntimeError` 的冲突用例）在 `practice_a_test.py` 中同时对拍。

## 延伸挑战（加分）

1. **`is_contiguous` 与 channels_last**：实现 `is_contiguous(shape, strides)` 和 `is_contiguous(shape, strides, memory_format="channels_last")`，并用 `torch.empty(...).contiguous(memory_format=...)` 对拍；理解为什么判断条件不能只写「stride 严格递减」。
2. **storage size 与 `as_strided` 模拟**：实现 `storage_size(shape, strides, offset=0) = offset + 1 + sum((size_i - 1) * stride_i)`（空张量特殊处理），再实现小张量的 `as_strided(shape, strides, offset)` 偏移表生成器；用 `torch.empty_strided`（无 offset）和 `torch.as_strided` 验证，越界时模仿 torch 的报错。注意 PyTorch 2.16 的 `as_strided` 拒绝负 stride（实测消息：`as_strided: Negative strides are not supported at the moment, got strides: [-1]`）。
3. **负 stride 与非零 offset**：在纯 Python 模型里支持负 stride 和 `storage_offset`，和 NumPy 的 `np.lib.stride_tricks.as_strided` 对拍（注意 NumPy 的 stride 单位是字节，PyTorch 是元素）；记录 PyTorch 为什么暂不支持负 stride。
4. **`view` 支持 `-1`**：在 `compute_view_strides` 中支持 `new_shape` 含一个 `-1`（按 PyTorch 的 infer 规则推导，含零元素张量这种 `-1 -> 0` 的边界），并与 `x.view(...)` 对拍。
5. **随机 fuzz / 属性测试**：构造随机 `(shape, strides, new_shape, target)`（包含 stride 0、size 1、空张量、高秩），断言你的函数与 `torch.empty_strided(...).view/expand` 在所有合法/非法输入上一致；把它做成 pytest 参数化或独立脚本，统计对拍数量。
6. **接入自定义 kernel 下标数学**：用 `(shape, strides, offset)` 写一个纯 Python 的 gather/add kernel 模拟器，对拍 `x + 1`、`x.transpose(...) + 1`、`x.expand(...) + 1` 的结果；为 Ch 22/23 的编译与自定义算子打基础。

## 自我检核

- [ ] 不看答案，能手算 `(2, 0, 4)` 和 `(3, 0, 5, 0)` 的连续 stride，并解释零尺寸维为什么按 `max(dim, 1)` 处理。
- [ ] 能用自己的话解释 view 的「连续块」规则，并说明为什么 `(2, 3, 4).transpose(1, 2)` 不能直接 `.view(24)`。
- [ ] 能说出 `compute_view_strides` 中三个必须单独处理的特例（numel 不等、0 维源张量、numel 0），以及各返回什么。
- [ ] 能解释 `(0, 3)` 与 `(1, 3)` 为什么广播为 `(0, 3)`，而不是 `(1, 3)` 或报错。
- [ ] 能推导 `expand_shape_stride((3,), (1,), (1, 1, 3)) == (3, 3, 1)`，并解释 size-1 目标维和扩展维的 stride 为什么不同。
- [ ] 能说明 `torch.empty_strided` 在 oracle 测试里的作用，以及为什么只测连续张量会漏掉大量边界。
- [ ] 能不看参考解答，独立写出至少 `compute_strides`、`get_broadcast_shape` 和 `expand_shape_stride`，并让 pytest 通过。

## 延伸阅读

- **[Broadcasting semantics — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/notes/broadcasting.html)**
  - **读哪里**：开头两条规则（右对齐、维度相等或其中一个为 1）与 `expand` / `repeat` 的对比小节。
  - **能学到什么 / 关联**：本章 `get_broadcast_shape` 与 `expand_shape_stride` 的官方规则来源；文档的措辞偏一般情况，`0` 与 `1` 广播成 `0`、以及新前导维 size 为 1 时的 stride 需要结合实测确认。

- **[torch.Tensor.view — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.view.html)**
  - **读哪里**：函数说明里关于「返回 view 需与原张量共享存储、何时会失败、为什么不能对非连续张量直接 view」的段落，以及 `reshape` 与 `view` 的区别提示。
  - **能学到什么 / 关联**：解释为什么 `(2, 3, 4).transpose(1, 2).view(24)` 必须改成 `reshape`/`contiguous`，对应测试表里的非连续用例。

- **[PyTorch v2.16.0 — `aten/src/ATen/TensorUtils.cpp`](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/TensorUtils.cpp)**
  - **读哪里**：`computeStride_impl`（v2.16.0 约第 327 行）与 `defaultStrides` 两段；先看顶部注释描述的 chunk 思路，再对读循环。
  - **能学到什么 / 关联**：把本练习的块分解规则和 `shape[d] == 1` 特例落到真实源码；看完再回来检查你的实现为什么在这些边界上一致。

- **[PyTorch v2.16.0 — `aten/src/ATen/ExpandUtils.cpp`](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/ExpandUtils.cpp)**
  - **读哪里**：`inferExpandGeometryImpl`（约第 65 行）与 `infer_size_impl`（约第 20 行）。
  - **能学到什么 / 关联**：`expand_shape_stride` 中新前导维 stride 递推、`-1` 检查、`size == 1` 才能扩展的精确来源；也是 0 维张量返回全 0 stride 的依据。

- **[torch.Tensor.as_strided — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.as_strided.html)**
  - **读哪里**：函数说明与警告段，重点看 `size`、`stride`、`storage_offset` 三个参数的约束及越界/重叠风险。
  - **能学到什么 / 关联**：延伸挑战里实现 `as_strided` 偏移表模拟与 `storage_size` 校验的官方口径；也解释为什么 PyTorch 目前拒绝负 stride（2.16 实测报错）。

到这里，Tensor 的三层语义（dtype/shape-stride/device）已经闭环。下一章进入动态计算图：看一次前向计算如何边执行边建出 `grad_fn` 链，以及 `backward()` 如何沿图累积梯度。

→ [Ch 08 动态计算图与反向传播](./08-dynamic-graph-and-backprop.md)
