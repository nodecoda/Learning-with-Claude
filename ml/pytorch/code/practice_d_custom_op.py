"""练习 D：自定义算子、opcheck、autograd 与 torch.compile。

从仓库根目录运行：

    .scratch/pytorch-env/bin/python ml/pytorch/code/practice_d_custom_op.py
"""

from __future__ import annotations

import math
import platform
import statistics
import time
from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn as nn

OP_NAME = "pytorch_course::fused_scale_relu"
BENCHMARK_SHAPE = (32, 64)
BENCHMARK_FEATURES = 64
BENCHMARK_SCALE = 1.25
BENCHMARK_WARMUP = 10
BENCHMARK_ROUNDS = 9
BENCHMARK_ITERS = 50


def _validate_scale(scale: float) -> None:
    if not math.isfinite(scale):
        raise ValueError(f"{OP_NAME} requires a finite scale, got {scale!r}")


def _validate_inputs(x: torch.Tensor, scale: float) -> None:
    if not x.is_floating_point():
        raise ValueError(f"{OP_NAME} expects a floating-point tensor, got {x.dtype}")
    _validate_scale(scale)


@torch.library.custom_op(OP_NAME, mutates_args=(), device_types="cpu")
def fused_scale_relu(x: torch.Tensor, scale: float) -> torch.Tensor:
    """返回 contiguous 的 relu(scale * x)，只在 CPU 上注册。"""
    _validate_inputs(x, scale)
    return torch.relu(x * scale).contiguous()


@fused_scale_relu.register_fake
def _fused_scale_relu_fake(x: torch.Tensor, scale: float) -> torch.Tensor:
    """FakeTensor/meta 路径：只推导 shape、dtype、device 与连续 stride。"""
    _validate_inputs(x, scale)
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    x, scale = inputs
    ctx.save_for_backward(x)
    ctx.scale = scale


def _backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
    (x,) = ctx.saved_tensors
    # relu(scale * x) 在 scale * x > 0 处对 x 的导数为 scale；含负 scale 时也成立。
    grad_x = grad * ctx.scale * ((x * ctx.scale) > 0)
    return grad_x, None


fused_scale_relu.register_autograd(_backward, setup_context=_setup_context)


def reference_fused_scale_relu(x: torch.Tensor, scale: float) -> torch.Tensor:
    """纯 torch 参考实现，不经过自定义算子。"""
    return torch.relu(x * scale)


class ScaleReLUBlock(nn.Module):
    """参考模块：Linear -> relu(scale * y)。"""

    def __init__(self, features: int = 64, scale: float = 1.25) -> None:
        super().__init__()
        if features <= 0:
            raise ValueError("features must be positive")
        _validate_scale(scale)
        self.linear = nn.Linear(features, features)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return reference_fused_scale_relu(self.linear(x), self.scale)


class CustomScaleReLUBlock(ScaleReLUBlock):
    """把第二段换成自定义算子的模块。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_scale_relu(self.linear(x), self.scale)


def make_block_pair(
    seed: int = 2026, features: int = 64, scale: float = 1.25
) -> tuple[ScaleReLUBlock, CustomScaleReLUBlock]:
    """构造权重完全一致的参考模块与自定义算子模块。"""
    torch.manual_seed(seed)
    reference = ScaleReLUBlock(features=features, scale=scale)
    custom = CustomScaleReLUBlock(features=features, scale=scale)
    custom.load_state_dict(reference.state_dict())
    return reference, custom


def _linear_of(module: nn.Module) -> nn.Linear:
    if isinstance(module, nn.Linear):
        return module
    linear = getattr(module, "linear", None)
    if isinstance(linear, nn.Linear):
        return linear
    original = getattr(module, "_orig_mod", None)
    if original is not None:
        return _linear_of(original)
    raise TypeError(f"cannot find .linear on {type(module).__name__}")


def compare_models(
    reference: nn.Module,
    candidate: nn.Module,
    x: torch.Tensor,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> dict[str, float]:
    """对拍前向与梯度，返回最大绝对误差。x 必须非空。"""
    if x.numel() == 0:
        raise ValueError("compare_models requires a non-empty input")
    ref_input = x.detach().clone().requires_grad_(True)
    candidate_input = x.detach().clone().requires_grad_(True)
    reference.zero_grad(set_to_none=True)
    candidate.zero_grad(set_to_none=True)

    ref_out = reference(ref_input)
    candidate_out = candidate(candidate_input)
    torch.testing.assert_close(candidate_out, ref_out, rtol=rtol, atol=atol)

    # 固定权重避免全 1 梯度掩盖单个元素的误差。
    weights = torch.linspace(0.5, 1.5, ref_out.numel(), dtype=ref_out.dtype).reshape(
        ref_out.shape
    )
    (ref_out * weights).sum().backward()
    (candidate_out * weights).sum().backward()

    ref_linear = _linear_of(reference)
    candidate_linear = _linear_of(candidate)
    assert ref_input.grad is not None and candidate_input.grad is not None
    assert ref_linear.weight.grad is not None and candidate_linear.weight.grad is not None
    assert ref_linear.bias.grad is not None and candidate_linear.bias.grad is not None
    torch.testing.assert_close(candidate_input.grad, ref_input.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(
        candidate_linear.weight.grad, ref_linear.weight.grad, rtol=rtol, atol=atol
    )
    torch.testing.assert_close(
        candidate_linear.bias.grad, ref_linear.bias.grad, rtol=rtol, atol=atol
    )
    return {
        "forward_max_abs": (candidate_out.detach() - ref_out.detach()).abs().max().item(),
        "input_grad_max_abs": (candidate_input.grad - ref_input.grad).abs().max().item(),
        "weight_grad_max_abs": (
            candidate_linear.weight.grad - ref_linear.weight.grad
        ).abs().max().item(),
    }


def run_opcheck_cases() -> dict[str, dict[str, str]]:
    """对多类输入跑完整 opcheck：schema、autograd 注册、FakeTensor、AOT 分派。"""
    base = torch.linspace(-2.0, 2.0, 4 * 8).reshape(4, 8)
    cases: dict[str, tuple[torch.Tensor, float]] = {
        "contiguous": (base.clone().requires_grad_(True), 1.5),
        "noncontiguous_negative_scale": (
            torch.linspace(-2.0, 2.0, 8 * 4).reshape(8, 4).t().requires_grad_(True),
            -2.0,
        ),
        "channels_last": (
            torch.linspace(-2.0, 2.0, 2 * 3 * 4 * 5)
            .reshape(2, 3, 4, 5)
            .to(memory_format=torch.channels_last)
            .requires_grad_(True),
            0.75,
        ),
        "empty": (torch.empty(0, 5, requires_grad=True), 2.0),
        "scalar_at_zero": (torch.tensor(0.0, requires_grad=True), -3.0),
    }
    results: dict[str, dict[str, str]] = {}
    for name, args in cases.items():
        results[name] = torch.library.opcheck(
            fused_scale_relu, args, raise_exception=True
        )
    return results


def benchmark_callable(
    fn: Callable[[torch.Tensor], torch.Tensor],
    arg: torch.Tensor,
    *,
    warmup: int,
    rounds: int,
    iters: int,
) -> dict[str, float | int]:
    """返回每轮平均单次调用毫秒数的中位数、最小值和最大值。"""
    if warmup < 0 or rounds <= 0 or iters <= 0:
        raise ValueError("warmup must be >= 0, rounds and iters must be positive")
    with torch.no_grad():
        for _ in range(warmup):
            fn(arg)
        samples_ms: list[float] = []
        for _ in range(rounds):
            start = time.perf_counter()
            for _ in range(iters):
                fn(arg)
            elapsed_s = time.perf_counter() - start
            samples_ms.append(elapsed_s * 1000.0 / iters)
    ordered = sorted(samples_ms)
    return {
        "median_ms": statistics.median(samples_ms),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "warmup": warmup,
        "rounds": rounds,
        "iters": iters,
    }


def run_benchmark(
    reference: ScaleReLUBlock,
    custom: CustomScaleReLUBlock,
    compiled_reference: nn.Module,
    compiled_custom: nn.Module,
    x: torch.Tensor,
    *,
    warmup: int = BENCHMARK_WARMUP,
    rounds: int = BENCHMARK_ROUNDS,
    iters: int = BENCHMARK_ITERS,
) -> dict[str, dict[str, float | int]]:
    """对拍四个路径的稳态延迟；warmup（含首次编译）不计入正式样本。"""
    results = {
        "reference_eager": benchmark_callable(
            reference, x, warmup=warmup, rounds=rounds, iters=iters
        ),
        "custom_eager": benchmark_callable(
            custom, x, warmup=warmup, rounds=rounds, iters=iters
        ),
        "reference_compiled": benchmark_callable(
            compiled_reference, x, warmup=warmup, rounds=rounds, iters=iters
        ),
        "custom_compiled": benchmark_callable(
            compiled_custom, x, warmup=warmup, rounds=rounds, iters=iters
        ),
    }
    return results


def _format_benchmark(results: Mapping[str, Mapping[str, float | int]]) -> None:
    for name, stats in results.items():
        print(
            f"{name}: median={stats['median_ms']:.4f}ms "
            f"[min={stats['min_ms']:.4f}, max={stats['max_ms']:.4f}] "
            f"(warmup={stats['warmup']}, rounds={stats['rounds']}, iters={stats['iters']})"
        )


def main() -> None:
    print(
        f"python={platform.python_version()} torch={torch.__version__} "
        f"cuda_available={torch.cuda.is_available()}"
    )
    print("op_schema:", fused_scale_relu._opoverload._schema)

    opcheck_results = run_opcheck_cases()
    for name, result in opcheck_results.items():
        print(f"opcheck[{name}]: {result}")

    reference, custom = make_block_pair(
        seed=2026, features=BENCHMARK_FEATURES, scale=BENCHMARK_SCALE
    )
    compiled_reference = torch.compile(reference, fullgraph=True)
    compiled_custom = torch.compile(custom, fullgraph=True)
    x = torch.linspace(-1.0, 1.0, math.prod(BENCHMARK_SHAPE)).reshape(BENCHMARK_SHAPE)

    print("eager_vs_reference:", compare_models(reference, custom, x))
    print(
        "compiled_vs_reference:",
        compare_models(reference, compiled_custom, x, rtol=1e-5, atol=1e-5),
    )

    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        results = run_benchmark(
            reference, custom, compiled_reference, compiled_custom, x
        )
    finally:
        torch.set_num_threads(original_threads)

    print(
        f"benchmark conditions: shape={BENCHMARK_SHAPE} features={BENCHMARK_FEATURES} "
        f"dtype={x.dtype} threads=1 device=cpu fullgraph=True"
    )
    _format_benchmark(results)
    print("note: first compiled call triggers Dynamo/Inductor and is excluded from timing")


if __name__ == "__main__":
    main()
