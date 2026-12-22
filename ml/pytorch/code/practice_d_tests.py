"""练习 D 的 pytest 测试：自定义算子、opcheck、autograd 与 torch.compile。

从仓库根目录运行：

    .scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_d_tests.py -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.insert(0, str(Path(__file__).resolve().parent))

from practice_d_custom_op import (  # noqa: E402
    CustomScaleReLUBlock,
    ScaleReLUBlock,
    benchmark_callable,
    compare_models,
    fused_scale_relu,
    make_block_pair,
    reference_fused_scale_relu,
    run_opcheck_cases,
)


def _reference_grad(x: torch.Tensor, scale: float, grad_out: torch.Tensor):
    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = reference_fused_scale_relu(x_ref, scale)
    (grad_x,) = torch.autograd.grad(y_ref, x_ref, grad_outputs=grad_out)
    return y_ref.detach(), grad_x.detach()


def test_registered_schema():
    schema = fused_scale_relu._opoverload._schema
    assert schema.name == "pytorch_course::fused_scale_relu"
    assert str(schema) == "pytorch_course::fused_scale_relu(Tensor x, float scale) -> Tensor"
    assert fused_scale_relu._namespace == "pytorch_course"
    assert fused_scale_relu._name == "fused_scale_relu"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [1.5, -2.0, 0.0])
@pytest.mark.parametrize("shape", [(), (1,), (2, 3), (2, 3, 4)])
def test_eager_values_match_reference(dtype, scale, shape):
    x = torch.linspace(-2.0, 2.0, math.prod(shape), dtype=dtype).reshape(shape)
    actual = fused_scale_relu(x, scale)
    expected = reference_fused_scale_relu(x, scale)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    assert actual.is_contiguous()


@pytest.mark.parametrize("shape", [(0,), (0, 5), (2, 0, 3)])
def test_zero_numel_tensors_preserve_metadata(shape):
    x = torch.empty(shape, dtype=torch.float32)
    actual = fused_scale_relu(x, 1.75)
    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    assert actual.numel() == 0
    assert actual.is_contiguous()


@pytest.mark.parametrize("layout", ["transpose", "slice", "channels_last"])
def test_noncontiguous_inputs_return_contiguous_values(layout):
    if layout == "transpose":
        x = torch.linspace(-2.0, 2.0, 8 * 4).reshape(8, 4).t()
    elif layout == "slice":
        x = torch.linspace(-2.0, 2.0, 4 * 8).reshape(4, 8)[:, ::2]
    else:
        x = torch.linspace(-2.0, 2.0, 2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
        x = x.to(memory_format=torch.channels_last)
    assert not x.is_contiguous()
    actual = fused_scale_relu(x, -1.25)
    expected = reference_fused_scale_relu(x, -1.25)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert actual.is_contiguous()


def test_gradient_matches_reference_for_positive_and_negative_scale():
    base = torch.linspace(-2.0, 2.0, 4 * 5).reshape(4, 5)
    grad_out = torch.linspace(-0.5, 1.5, 4 * 5).reshape(4, 5)
    for scale in (1.5, -2.0, 0.0):
        x = base.clone().requires_grad_(True)
        actual = fused_scale_relu(x, scale)
        (grad_x,) = torch.autograd.grad(actual, x, grad_outputs=grad_out)
        expected, expected_grad = _reference_grad(base, scale, grad_out)
        torch.testing.assert_close(actual.detach(), expected, rtol=0.0, atol=0.0)
        torch.testing.assert_close(grad_x, expected_grad, rtol=0.0, atol=0.0)


def test_zero_input_gradient_is_zero_at_relu_kink():
    x = torch.tensor([-1.0, 0.0, 1.0], requires_grad=True)
    for scale in (2.0, -2.0):
        x.grad = None
        y = fused_scale_relu(x, scale)
        (grad_x,) = torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y))
        expected, expected_grad = _reference_grad(
            x.detach(), scale, torch.ones_like(y.detach())
        )
        torch.testing.assert_close(y.detach(), expected, rtol=0.0, atol=0.0)
        torch.testing.assert_close(grad_x, expected_grad, rtol=0.0, atol=0.0)


def test_noncontiguous_grad_output_matches_reference():
    x_base = torch.linspace(-2.0, 2.0, 4 * 3).reshape(4, 3)
    grad_base = torch.linspace(-1.0, 1.0, 3 * 4).reshape(3, 4).t()
    assert not grad_base.is_contiguous()
    x = x_base.clone().requires_grad_(True)
    y = fused_scale_relu(x, -1.5)
    (grad_x,) = torch.autograd.grad(y, x, grad_outputs=grad_base)
    expected, expected_grad = _reference_grad(x_base, -1.5, grad_base)
    torch.testing.assert_close(y.detach(), expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(grad_x, expected_grad, rtol=0.0, atol=0.0)


def test_opcheck_reports_success_for_all_boundary_cases():
    results = run_opcheck_cases()
    assert set(results) == {
        "contiguous",
        "noncontiguous_negative_scale",
        "channels_last",
        "empty",
        "scalar_at_zero",
    }
    for case, checks in results.items():
        assert checks, case
        assert set(checks.values()) == {"SUCCESS"}, (case, checks)


def test_fake_tensor_output_metadata_matches_real_contiguous_contract():
    real_input = torch.linspace(-2.0, 2.0, 8 * 4).reshape(8, 4).t()
    real_output = fused_scale_relu(real_input, 1.25)
    with FakeTensorMode():
        fake_input = torch.empty_strided(real_input.shape, real_input.stride())
        fake_output = fused_scale_relu(fake_input, 1.25)
        assert fake_output.shape == real_output.shape
        assert fake_output.stride() == real_output.stride()
        assert fake_output.dtype == real_output.dtype
        assert fake_output.device == real_output.device


def test_integer_and_complex_inputs_are_rejected():
    with pytest.raises(ValueError, match="floating-point tensor"):
        fused_scale_relu(torch.tensor([1, 2], dtype=torch.int64), 1.0)
    with pytest.raises(ValueError, match="floating-point tensor"):
        fused_scale_relu(torch.tensor([1.0 + 1.0j], dtype=torch.complex64), 1.0)


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_scale_is_rejected(scale):
    with pytest.raises(ValueError, match="finite scale"):
        fused_scale_relu(torch.ones(2), scale)


def test_non_float_scale_is_rejected_by_schema():
    with pytest.raises(RuntimeError, match="Expected a value of type 'float'"):
        fused_scale_relu(torch.ones(2), "bad")


def test_compare_models_rejects_empty_input():
    reference = ScaleReLUBlock(features=4)
    custom = CustomScaleReLUBlock(features=4)
    custom.load_state_dict(reference.state_dict())
    with pytest.raises(ValueError, match="non-empty input"):
        compare_models(reference, custom, torch.empty(0, 4))


def test_compiled_fullgraph_matches_reference_forward_and_backward():
    reference, custom = make_block_pair(seed=2026, features=64, scale=1.25)
    compiled_custom = torch.compile(custom, fullgraph=True)
    x = torch.linspace(-1.0, 1.0, 32 * 64).reshape(32, 64)
    diffs = compare_models(reference, compiled_custom, x, rtol=1e-5, atol=1e-5)
    assert diffs["forward_max_abs"] <= 1e-5
    assert diffs["input_grad_max_abs"] <= 1e-5
    assert diffs["weight_grad_max_abs"] <= 1e-5


def test_benchmark_helper_reports_finite_positive_stats():
    x = torch.linspace(-1.0, 1.0, 16).reshape(4, 4)
    stats = benchmark_callable(
        lambda t: fused_scale_relu(t, 1.25), x, warmup=2, rounds=3, iters=2
    )
    assert stats["warmup"] == 2
    assert stats["rounds"] == 3
    assert stats["iters"] == 2
    assert stats["min_ms"] > 0.0
    assert stats["min_ms"] <= stats["median_ms"] <= stats["max_ms"]
    assert all(math.isfinite(float(stats[k])) for k in ("median_ms", "min_ms", "max_ms"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"warmup": -1, "rounds": 1, "iters": 1},
        {"warmup": 0, "rounds": 0, "iters": 1},
        {"warmup": 0, "rounds": 1, "iters": 0},
    ],
)
def test_benchmark_helper_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        benchmark_callable(lambda t: t, torch.ones(2), **kwargs)
