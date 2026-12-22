"""练习 A 的 pytest 测试：边界、非法输入与 torch oracle 对照。

运行（仓库根目录）：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_a_test.py -q
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from practice_a_tensor_lab import (  # noqa: E402
    compute_strides,
    compute_view_strides,
    expand_shape_stride,
    get_broadcast_shape,
    is_view_compatible,
)


def torch_view_strides(t: torch.Tensor, new_shape: tuple[int, ...]):
    try:
        return t.view(new_shape).stride()
    except RuntimeError:
        return None


@pytest.mark.parametrize(
    "shape",
    [
        (),
        (5,),
        (2, 3),
        (2, 3, 4),
        (1, 2, 1, 3),
        (0,),
        (0, 3),
        (2, 0, 4),
        (3, 0, 5, 0),
        (1, 1, 1),
    ],
)
def test_compute_strides_matches_torch(shape):
    assert compute_strides(shape) == torch.empty(shape).stride()


def test_compute_strides_known_values():
    assert compute_strides(()) == ()
    assert compute_strides((2, 3, 4)) == (12, 4, 1)
    assert compute_strides((2, 0, 4)) == (4, 4, 1)
    assert compute_strides((3, 0, 5, 0)) == (5, 5, 1, 1)


@pytest.mark.parametrize("shape", [(-1,), (2, -1), (2, 3, -4)])
def test_compute_strides_rejects_negative(shape):
    with pytest.raises(ValueError):
        compute_strides(shape)


def test_compute_strides_rejects_non_int():
    with pytest.raises(TypeError):
        compute_strides((2.0, 3))


def test_view_contiguous_splits_and_merges():
    t = torch.arange(24).reshape(2, 3, 4)
    for new_shape in [(6, 4), (3, 8), (24,), (2, 12), (2, 3, 2, 2)]:
        expected = torch_view_strides(t, new_shape)
        assert compute_view_strides(t.shape, t.stride(), new_shape) == expected
        assert is_view_compatible(t.shape, t.stride(), new_shape) is True


def test_view_transposed_is_limited():
    t = torch.arange(24).reshape(2, 3, 4).transpose(1, 2)
    assert t.shape == torch.Size([2, 4, 3])
    assert t.stride() == (12, 1, 4)
    assert is_view_compatible((2, 4, 3), (12, 1, 4), (2, 4, 3)) is True
    assert is_view_compatible((2, 4, 3), (12, 1, 4), (24,)) is False
    assert is_view_compatible((2, 4, 3), (12, 1, 4), (2, 12)) is False
    for shape in [(2, 4, 3), (24,), (2, 12), (4, 6), (2, 6, 2)]:
        assert compute_view_strides((2, 4, 3), (12, 1, 4), shape) == torch_view_strides(t, shape)


def test_view_size_one_dims_are_flexible():
    t = torch.empty(1, 3, 1, 4)
    for new_shape in [(3, 4), (1, 12), (1, 3, 4), (3, 1, 4), (1, 1, 3, 4)]:
        assert compute_view_strides(t.shape, t.stride(), new_shape) == torch_view_strides(t, new_shape)


def test_view_zero_numel_tensors():
    t = torch.empty(0, 3)
    for new_shape in [(0, 3), (0, 4), (2, 0, 3), (0,)]:
        assert compute_view_strides(t.shape, t.stride(), new_shape) == torch_view_strides(t, new_shape)
    assert compute_view_strides((0, 3), (3, 1), (6,)) is None
    assert is_view_compatible((0, 3), (3, 1), (6,)) is False


def test_view_zero_stride_broadcast_tensor():
    t = torch.empty_strided((2, 3), (0, 1))
    assert t.stride() == (0, 1)
    assert compute_view_strides((2, 3), (0, 1), (2, 3)) == (0, 1)
    assert compute_view_strides((2, 3), (0, 1), (6,)) is None


def test_view_scalar_and_size_mismatch():
    scalar = torch.tensor(5.0)
    assert compute_view_strides((), (), (1, 1)) == (1, 1)
    assert compute_view_strides((), (), ()) == ()
    assert compute_view_strides((), (), (2,)) is None
    assert compute_view_strides((2, 3), (3, 1), (4, 4)) is None
    assert is_view_compatible((2, 3), (3, 1), (5,)) is False


def test_view_rejects_bad_arguments():
    with pytest.raises(ValueError):
        compute_view_strides((2, 3), (3,), (6,))
    with pytest.raises(ValueError):
        compute_view_strides((2, 3), (-3, 1), (6,))
    with pytest.raises(ValueError):
        compute_view_strides((2, 3), (3, 1), (2, -3))


@pytest.mark.parametrize(
    "shapes,expected",
    [
        ([], ()),
        ([()], ()),
        ([(2, 1), (1, 3)], (2, 3)),
        ([(0, 3), (1, 3)], (0, 3)),
        ([(0, 1), (1, 3)], (0, 3)),
        ([(1, 1, 3), (2, 1, 3)], (2, 1, 3)),
        ([(1, 2), (3, 2), (1, 1)], (3, 2)),
        ([(5,), (2, 3, 1)], (2, 3, 5)),
    ],
)
def test_broadcast_shape_matches_examples(shapes, expected):
    assert get_broadcast_shape(shapes) == expected
    assert get_broadcast_shape(shapes) == tuple(torch.broadcast_shapes(*shapes))


@pytest.mark.parametrize(
    "shapes",
    [
        [(3,), (4,)],
        [(2, 3), (3, 2)],
        [(0,), (2,)],
        [(5,), (2, 3)],
        [(2, 0, 3), (2, 1, 4)],
    ],
)
def test_broadcast_conflicts(shapes):
    with pytest.raises(ValueError):
        get_broadcast_shape(shapes)
    with pytest.raises(RuntimeError):
        torch.broadcast_shapes(*shapes)


def test_broadcast_rejects_negative_dim():
    with pytest.raises(ValueError):
        get_broadcast_shape([(2, -1)])


@pytest.mark.parametrize(
    "shape,strides,target,expected",
    [
        ((1, 3), (3, 1), (1, 3), (3, 1)),
        ((1, 3), (3, 1), (4, 3), (0, 1)),
        ((2, 1, 3), (3, 3, 1), (2, 5, 3), (3, 0, 1)),
        ((3,), (1,), (1, 3), (3, 1)),
        ((3,), (1,), (2, 4, 3), (0, 0, 1)),
        ((2, 1), (1, 1), (2, 4), (1, 0)),
        ((3,), (1,), (1, 1, 3), (3, 3, 1)),
        ((2, 4), (4, 1), (2, 2, 4), (0, 4, 1)),
        ((2, 4), (4, 1), (1, 2, 4), (8, 4, 1)),
        ((0, 1), (1, 1), (0, 4), (1, 0)),
        ((), (), (), ()),
        ((), (), (2, 3), (0, 0)),
        ((2, 1, 3), (3, 3, 1), (2, -1, 3), (3, 3, 1)),
        ((2, 3), (3, 1), (-1, -1), (3, 1)),
    ],
)
def test_expand_shape_stride_examples(shape, strides, target, expected):
    assert expand_shape_stride(shape, strides, target) == expected
    x = torch.empty_strided(shape, strides)
    assert x.expand(target).stride() == expected


def test_expand_rejects_invalid_targets():
    with pytest.raises(ValueError):
        expand_shape_stride((2, 3), (3, 1), (2, 4))
    with pytest.raises(ValueError):
        expand_shape_stride((2, 4), (4, 1), (2,))
    with pytest.raises(ValueError):
        expand_shape_stride((3,), (1,), (-1, 3))
    with pytest.raises(ValueError):
        expand_shape_stride((3,), (1,), (-2, 3))
    with pytest.raises(ValueError):
        expand_shape_stride((), (), (-1,))
    with pytest.raises(ValueError):
        expand_shape_stride((2, 3), (3,), (2, 3))


def test_oracle_sample_matches_torch():
    """确定性抽检：view / broadcast / expand / strides 与 torch 一致。"""
    shapes = [(), (0,), (1,), (2,), (1, 3), (2, 3), (2, 1, 3), (0, 3), (3, 4)]
    targets = [(), (0,), (1,), (2,), (3,), (1, 3), (2, 3), (4, 3), (2, 1, 3), (2, 4, 3), (-1, 3)]
    for shape in shapes:
        x = torch.empty(shape)
        assert compute_strides(shape) == x.stride()
        for target in targets:
            try:
                expected = x.expand(target).stride()
            except RuntimeError:
                with pytest.raises(ValueError):
                    expand_shape_stride(shape, x.stride(), target)
            else:
                assert expand_shape_stride(shape, x.stride(), target) == expected
    for combo in itertools.product([(), (0,), (1,), (2,), (1, 3), (2, 3), (2, 1, 3)], repeat=2):
        try:
            expected = tuple(torch.broadcast_shapes(*combo))
        except RuntimeError:
            with pytest.raises(ValueError):
                get_broadcast_shape(combo)
        else:
            assert get_broadcast_shape(combo) == expected
