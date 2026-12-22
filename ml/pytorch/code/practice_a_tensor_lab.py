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
