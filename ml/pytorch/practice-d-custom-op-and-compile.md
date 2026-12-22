# 练习 D — 自定义算子 + opcheck + torch.compile

> **目标**：把一个 `relu(scale * x)` 算子完整接入 PyTorch 运行时——注册 schema、FakeTensor、autograd，跑 `torch.library.opcheck`，再让 `torch.compile` 编译调用它的 `nn.Module`，并用参考实现、pytest 与带条件的小型 benchmark 验证各层契约。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu` + `pytest 9.2.0`，Linux x86_64，无 GPU。以下结果均在本机实测；脚本位于 `ml/pytorch/code/practice_d_*.py`。

## 背景与动机

真实项目里，一个算子可能来自手写 C++/CUDA kernel、第三方库，或一组你**不希望编译器拆开**的计算。把它直接写成 Python 函数交给 `torch.compile`，Dynamo 会尝试追踪函数体；函数里有 NumPy 调用、动态控制流或外部库时，轻则 graph break，重则 trace 失败。把它直接作为普通 `nn.Module` 的一部分，`torch.export`、FakeTensor 传播和 autograd 也拿不到稳定的算子边界。

`torch.library.custom_op` 提供的是一条明确的运行时边界：

```text
参考 eager：     Linear ──► aten::mul ──► aten::relu
自定义算子：     Linear ──► pytorch_course::fused_scale_relu
                              ▲
                              └─ 不透明边界：Python 实现不会被 Dynamo 展开

compile 之后：   Inductor 仍能优化 Linear；
                 遇到 custom op 时发出对 torch.ops.pytorch_course.fused_scale_relu.default 的调用
```

一条完整的自定义算子注册要同时回答四个问题：

| 层 | 回答的问题 | 对应机制 |
|---|---|---|
| schema | 参数与返回值是什么类型，哪些参数会被修改 | `torch.library.custom_op` 推断或显式声明 |
| FakeTensor / meta | 没有真实数据时，输出 shape、dtype、device、stride 是什么 | `register_fake` |
| autograd | 反向传播怎么由输出梯度算输入梯度 | `register_autograd` |
| 编译与测试 | 这些声明彼此一致吗，能否走 AOTAutograd / Inductor | `torch.library.opcheck` + `torch.compile` |

本练习选 `fused_scale_relu(x, scale) = relu(scale * x)`。它足够小，可以把注意力放在注册契约而不是数值公式；同时包含非连续输入、负 `scale`、零张量、0 维张量和非法 dtype 等边界。算子内部的实现仍是 PyTorch 组合，目的是先掌握**边界**；真正的 C++/CUDA kernel 留给延伸挑战。

> 前置概念：Dispatcher、`TorchDispatchMode` 与算子注册见 [Ch 02](./02-dispatcher-and-operator-registration.md)；动态图与梯度语义见 [Ch 08](./08-dynamic-graph-and-backprop.md)；Dynamo、graph break 与 backend 接口见 [Ch 22](./22-torch-compile-boundary.md)，自定义算子 API 全景见 [Ch 23](./23-custom-operators-and-extensions.md)。

## 任务规格

**实现文件**：

- 算子、模块、opcheck 与 benchmark：`ml/pytorch/code/practice_d_custom_op.py`
- pytest 测试：`ml/pytorch/code/practice_d_tests.py`

### 1. 自定义算子契约

- 算子名：`pytorch_course::fused_scale_relu`，使用 `@torch.library.custom_op(..., mutates_args=(), device_types="cpu")` 注册。
- 签名：`(x: torch.Tensor, scale: float) -> torch.Tensor`，语义为 `y = relu(scale * x)`。
- 输出契约：返回**新分配的 contiguous 张量**；shape、dtype、device 与 `x` 相同；不修改 `x` 或其底层 storage。
- 合法输入：CPU 上的浮点张量（`float32`、`float64` 等）；`scale` 为有限实数；允许 0 维张量、零元素张量、负 `scale`、`scale == 0`。
- 非法输入：
  - `x` 为整数或复数 dtype → `ValueError`；
  - `scale` 为 `nan` / `inf` / `-inf` → `ValueError`；
  - `scale` 不是 schema 接受的 `float`（例如字符串）→ 由 Dispatcher/schema 绑定抛出 `RuntimeError`。

### 2. FakeTensor 契约

- 用 `register_fake` 注册 FakeTensor / meta 实现。
- fake 函数只能根据输入的元数据返回一个占位张量，**不得读取数据值**（不能调用 `.item()`、`.numpy()` 或访问 `data_ptr()`）。
- fake 输出必须与真实实现完全一致：shape、dtype、device、stride 与 storage offset 都要匹配。本练习把真实输出固定为 contiguous，所以 fake 返回 `torch.empty(x.shape, dtype=x.dtype, device=x.device)`。

### 3. autograd 契约

- 用 `register_autograd` 注册反向公式；`setup_context` 保存计算梯度所需的 `x`，标量 `scale` 存到 `ctx`。
- 对 `x` 的导数：`grad_x = grad_out * scale`，当且仅当 `scale * x > 0`；否则为 0。该公式对正、负 `scale` 都成立，且在 ReLU 拐点 `x == 0` 处取 0，与 `torch.relu` 一致。
- 因为 `scale` 是 Python 标量，不是需要梯度的 Tensor，所以 backward 返回 `(grad_x, None)`。
- 真实输入、反向传入的 `grad_out` 都可能是非连续张量，公式需保持正确。

### 4. opcheck 与 compile 验收

- 对以下五类输入运行完整 `torch.library.opcheck`，四项检查都必须返回 `SUCCESS`：
  1. 连续 `(4, 8)`，`requires_grad=True`；
  2. 转置非连续 `(8, 4).t()`，负 `scale=-2.0`；
  3. `channels_last` 四维张量；
  4. 零元素 `(0, 5)`；
  5. 0 维标量 `0.0`，负 `scale=-3.0`。
- 构造 `ScaleReLUBlock`（`Linear -> torch.relu(scale * y)`）与权重相同的 `CustomScaleReLUBlock`（`Linear -> fused_scale_relu`）。
- 用 `torch.compile(custom, fullgraph=True)` 编译自定义算子模块；`fullgraph=True` 会把任何 graph break 变成错误。
- 用 `torch.testing.assert_close` 对拍参考模块与自定义模块（eager 和 compiled 都要）：
  - 前向输出；
  - 输入梯度；
  - `Linear.weight.grad` 与 `Linear.bias.grad`。
  - compiled 路径允许 CPU 矩阵乘累加顺序带来的浮点差异，测试容差固定为 `rtol=1e-5, atol=1e-5`。

### 5. 小型 benchmark 验收

- 对拍四条路径：`reference_eager`、`custom_eager`、`reference_compiled`、`custom_compiled`。
- 固定条件并打印：输入 shape `(32, 64)`、`features=64`、`dtype=torch.float32`、`torch.set_num_threads(1)`、`torch.no_grad()`、`warmup=10`、`rounds=9`、`iters=50`。
- 每一轮计时 `iters` 次调用，换算成单次毫秒数，报告各轮的中位数、最小值、最大值；**首次编译不能计入稳态样本**：`main()` 在数值验证阶段已触发编译，单独调用 `run_benchmark` 时则由 warmup 吸收首次调用。
- benchmark 不做性能阈值断言，只检查统计值有限、为正且 `min <= median <= max`。本机在并行撰写负载下运行，毫秒数只作示例，不是跨机器或跨形状的性能结论。

## 期望输出范例

运行完整脚本（仓库根目录）：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/practice_d_custom_op.py
```

本机实测输出（benchmark 毫秒数会随负载波动）：

```text
python=3.14.4 torch=2.16.0+cpu cuda_available=False
op_schema: pytorch_course::fused_scale_relu(Tensor x, float scale) -> Tensor
opcheck[contiguous]: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
opcheck[noncontiguous_negative_scale]: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
opcheck[channels_last]: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
opcheck[empty]: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
opcheck[scalar_at_zero]: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
eager_vs_reference: {'forward_max_abs': 0.0, 'input_grad_max_abs': 0.0, 'weight_grad_max_abs': 0.0}
compiled_vs_reference: {'forward_max_abs': 0.0, 'input_grad_max_abs': 0.0, 'weight_grad_max_abs': 0.0}
benchmark conditions: shape=(32, 64) features=64 dtype=torch.float32 threads=1 device=cpu fullgraph=True
reference_eager: median=0.0267ms [min=0.0220, max=0.0268] (warmup=10, rounds=9, iters=50)
custom_eager: median=0.0430ms [min=0.0426, max=0.0449] (warmup=10, rounds=9, iters=50)
reference_compiled: median=0.0510ms [min=0.0504, max=0.0580] (warmup=10, rounds=9, iters=50)
custom_compiled: median=0.0956ms [min=0.0940, max=0.1011] (warmup=10, rounds=9, iters=50)
note: first compiled call triggers Dynamo/Inductor and is excluded from timing
```

非法输入的真实错误（节选）：

```text
int_dtype: ValueError: pytorch_course::fused_scale_relu expects a floating-point tensor, got torch.int64
nan_scale: ValueError: pytorch_course::fused_scale_relu requires a finite scale, got nan
str_scale: RuntimeError: pytorch_course::fused_scale_relu() Expected a value of type 'float' for argument 'scale' but instead found type 'str'.
```

pytest 实测输出：

```text
...............................................                          [100%]
47 passed in 3.61s
```

注意最后一组数字反直觉但重要：这个 shape 足够小，从量级看，Python/Dispatcher 与编译 wrapper 的固定开销更可能占主导（要确认需用 profiler 分解），所以本机这次 `compiled` 反而更慢；并且 `custom_op` 是一条不透明边界，Inductor 不会把 Python 算子体与相邻运算融合。这并不矛盾——`torch.compile` 优化的是它**能看到的图**，而不是自动把所有 Python 包装变快。

## 如果你卡住了

1. **先把“四件事”分开**：真实实现、schema、fake、autograd。别一边写算子一边调 compile。先确认 `fused_scale_relu._opoverload._schema` 打印出来的名字和参数类型正确，再逐个补齐另外三块。
2. **FakeTensor 不读数据，但要精确匹配元数据**：真实实现返回什么 layout，fake 就必须返回什么 layout。如果在真实实现里保留输入的非连续 stride，而 fake 一律 `torch.empty(...)` 成 contiguous，`opcheck` 的 `test_faketensor` 会报 `MetadataMismatchError`。要么显式把真实输出变成 contiguous，要么在 fake 里精确重建相同 stride。
3. **负 `scale` 是反向公式的照妖镜**：`relu(scale * x)` 的激活区域由 `scale * x > 0` 决定。只写 `x > 0` 在 `scale < 0` 时会得到错误符号与错误区域；`scale == 0` 时所有梯度应为 0。标量参数没有梯度，backward 的对应位置返回 `None`。
4. **编译边界要用 `fullgraph=True` 测**：如果只是“能跑”，graph break 会悄悄退回 eager，测试仍然通过但没验证到编译路径。`fullgraph=True` 把 graph break 直接变成错误。第一次调用触发 Dynamo/Inductor 编译，先做 warmup，再开计时。
5. **边界输入先于性能**：0 维、零元素、转置、切片、`channels_last`、零点和非法 dtype 都会暴露不同的契约缺口。benchmark 只检查统计值结构，不在 pytest 里断言“必须比 eager 快”，否则机器负载会让测试随机失败。

## 实作步骤建议

### Step 1：注册 custom op 与 fake，先对拍 eager

写出 `fused_scale_relu` 和 fake 实现，确认 `device_types="cpu"`、`mutates_args=()`，并让真实实现返回 contiguous 输出。先在几张固定小张量上比较 `fused_scale_relu(x, scale)` 与 `torch.relu(x * scale)`，打印 schema，确认非法输入的错误类型符合规格。

### Step 2：补 autograd，验证正负 scale 与拐点

写 `setup_context` / `backward`，用 `torch.autograd.grad` 对拍参考实现的梯度。至少覆盖 `scale=1.5`、`scale=-2.0`、`scale=0.0`，以及 `x` 包含 0 的情况；再加一个非连续 `grad_output`，确认公式没有偷偷假设连续内存。

### Step 3：跑 opcheck，修 FakeTensor 与注册问题

对连续、转置、`channels_last`、零元素、0 维标量五组输入调用 `torch.library.opcheck(..., raise_exception=True)`。逐项看四个结果：`test_schema`、`test_autograd_registration`、`test_faketensor`、`test_aot_dispatch_dynamic`。任何一项不是 `SUCCESS`，都先回到对应的注册层修契约，不要用重试或跳过测试掩盖。

### Step 4：接入 `nn.Module` 与 `torch.compile`

构造权重相同的参考模块和自定义模块，用 `torch.compile(custom, fullgraph=True)` 编译。比较前向输出、输入梯度、weight/bias 梯度；注意 compiled 路径使用显式容差，并让不同模块使用各自的输入叶子张量，避免梯度在同一个 Tensor 上重复累加。

### Step 5：加入 benchmark 与 pytest，记录条件

实现 `benchmark_callable` 和 `run_benchmark`：warmup 后多轮计时，输出 median/min/max，并在 `main()` 中固定单线程、`no_grad()`、shape、dtype 等条件。最后补齐测试并运行：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/practice_d_custom_op.py
.scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_d_tests.py -q
```

产物：`opcheck` 全部 `SUCCESS`，eager/compiled 对拍全绿，pytest 全部通过，benchmark 输出带完整条件与“首次编译不计入计时”的说明。

## 完整参考解答

**写完再看！不要偷看**，否则学不到东西。

<details>
<summary>点开参考实作（完整可运行）</summary>

```python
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
```

**解答说明**：

- `device_types="cpu"` 把这份实现明确限定在 CPU；要扩展到 CUDA，需要为对应设备注册真实 kernel 与匹配的 fake 实现，不能用 CPU 实现冒充。
- 真实实现末尾的 `.contiguous()` 是**契约的一部分**：它把输出布局固定下来，fake 才能用最直接的 `torch.empty(...)` 精确复现元数据。如果不想要这次拷贝，就要让 fake 精确匹配输入布局，并重新定义输出 layout 契约。
- `_validate_inputs` 同时被真实实现和 fake 调用，因此非法 dtype / 非有限 `scale` 在 eager、FakeTensor 与编译追踪阶段保持一致。
- `_backward` 使用 `(x * ctx.scale) > 0` 判断激活区域，覆盖负 `scale`、`scale == 0` 与 ReLU 在 0 点的导数为 0 的约定；第二个返回值 `None` 对应非 Tensor 参数 `scale`。
- `compare_models` 用非均匀权重计算标量 loss，避免全 1 梯度掩盖单元素差异；参考模块与候选模块使用各自独立的输入副本，防止梯度重复累积。
- `run_benchmark` 把首次编译与 warmup 排除在正式样本外，并在单线程、固定 shape/dtype 下比较四条路径；它报告分布，不把某一次毫秒数当作普适结论。
- 配套 `practice_d_tests.py` 有 47 个测试，覆盖数值与梯度对拍、0 维/零元素、转置/切片/`channels_last`、零点、非连续梯度、非法输入、fake 元数据、完整 opcheck、compiled 前向/反向与 benchmark 参数校验。

</details>

## 测试用例

| 输入 / 场景 | 预期输出或行为 | 覆盖点 |
|---|---|---|
| 连续 `float32`，`scale=1.5` | 与 `torch.relu(x * scale)` 逐元素相等，梯度相等 | 正常路径 |
| `float64`，正/负/零 `scale` | 输出与梯度均和参考实现一致 | dtype 与 `scale` 符号 |
| `x` 为 0 维标量 | 输出 shape `()`，值正确，反向梯度正确 | 0 维边界 |
| `x` 形状 `(0,)`、`(0,5)`、`(2,0,3)` | 返回同 shape 的空 contiguous 张量 | 零元素边界 |
| `x=(8,4).t()`，`scale=-2.0` | 数值与参考一致；输出 contiguous；opcheck 全 `SUCCESS` | 非连续输入与负 scale |
| `x=(4,8)[:, ::2]` | 数值一致，输出 contiguous | 非连续切片 |
| `x` 为 `channels_last` 四维张量 | 数值一致，输出标准 contiguous；opcheck 全 `SUCCESS` | memory format |
| `x` 含 0，`scale=2.0` 或 `-2.0` | 0 点梯度为 0，其余位置与参考一致 | ReLU 拐点 |
| 非连续 `grad_output` | 输入梯度与参考实现一致 | 反向布局边界 |
| `x` 为 `int64` 或 `complex64` | `ValueError: ... expects a floating-point tensor` | 非法 dtype |
| `scale` 为 `nan` / `inf` / `-inf` | `ValueError: ... requires a finite scale` | 非法数值 |
| `scale="bad"` | `RuntimeError: ... Expected a value of type 'float'` | schema 类型绑定 |
| compiled 模块，`fullgraph=True` | 不出现 graph break；前向与三组梯度均在 `1e-5` 容差内 | compile 路径 |
| `compare_models(..., empty x)` | `ValueError: compare_models requires a non-empty input` | 测试工具边界 |
| `benchmark_callable` 的 warmup/rounds/iters 非法 | 负 warmup、非正 rounds/iters 均抛 `ValueError` | 参数校验 |
| 合法 benchmark 辅助调用 | 统计字段齐全、有限、为正且 `min <= median <= max` | 结果结构，不测绝对速度 |

## 延伸挑战（加分）

1. **把算子体换成真正的 C++ CPU kernel**：用 `torch.utils.cpp_extension.load_inline` 或 PyTorch C++ 扩展接口写一个循环/TensorIterator kernel，再注册成同名 custom op，保持 fake 与 autograd 契约不变。本机未编译这类扩展，属于 `guided` 练习；完成后用同一套 `opcheck` 和数值测试验收，不要只看“能 import”。
2. **实现 RMSNorm 自定义算子**：输入 `(x, weight, eps)`，输出 `x * rsqrt(mean(x^2, last_dim) + eps) * weight`。你需要处理广播、非连续输入、零长度或非法 `eps`，推导更复杂的反向公式，并让 fake 精确匹配布局；这会迫使你真正区分 reduction 维度与可广播维度。
3. **接入 `torch.library.triton_op`（GPU，`guided`）**：在 CUDA/Triton 环境把同一个算子写成 Triton kernel，用 `torch.library.triton_op` 或 `wrap_triton` 注册。本机无 GPU、无 CUDA，因此这部分未实测；参考 TorchInductor 与 Triton 深潜课程，并用 `opcheck` 在 CUDA 上验证。
4. **动态 shape 编译**：用 `torch.compile(..., dynamic=True)` 编译调用自定义算子的模型，测试不同 batch size。观察 recompilation、fake 推导与输出布局是否稳定；禁止在 op 内调用 `.item()` 或把 shape 固化成 Python 全局变量。
5. **做可信的 benchmark 实验**：扩大 shape、batch 与线程数，比较不同工作区间；用 `torch.profiler` 或 `torch.utils.benchmark.Timer` 分解 Dispatcher、custom op 调用与矩阵乘成本。报告必须带 shape、dtype、线程数、warmup、轮数和负载条件，避免把一次噪声写成“加速 X 倍”。

## 延伸阅读

- **[torch.library — PyTorch 2.16 documentation](https://pytorch.org/docs/2.16/library.html#torch.library.custom_op)**
  - **读哪里**：同一页的 `torch.library.custom_op`、`register_fake`、`register_autograd`、`opcheck` 四个小节。
  - **能学到什么**：schema 类型约束、`mutates_args` 的含义、FakeTensor 实现职责、backward 签名，以及 `opcheck` 与 `gradcheck` 的分工；本练习的四个注册层就是按这四节组织的。

- **[Custom Operators — PyTorch 2.16 documentation](https://pytorch.org/docs/2.16/notes/custom_operators.html)**
  - **读哪里**：从 `torch.library.custom_op` 的端到端示例读到 FakeTensor、autograd、编译与导出的章节。
  - **能学到什么**：为什么自定义算子要作为不透明边界、何时选 `custom_op` 而不是普通 Python 函数；遇到本练习没展开的导出和动态 shape 问题时，这里是官方索引。

- **[torch.compile — PyTorch 2.16 documentation](https://pytorch.org/docs/2.16/generated/torch.compile.html)**
  - **读哪里**：参数说明中的 `fullgraph`、`dynamic`、`backend`，以及 Dynamo 对 Python 代码的捕获边界说明。
  - **能学到什么**：`fullgraph=True` 为什么能暴露 graph break，第一次调用为什么包含编译开销；对应本练习的编译验收与 warmup 设计。

- **[PyTorch v2.16.0 — torch/library.py](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/library.py)**
  - **读哪里**：`opcheck` 定义（约第 1807 行）及其转到 `torch.testing._internal.optests.opcheck` 的调用；再对照 `custom_op`、`register_fake`、`register_autograd` 的公开入口。
  - **能学到什么**：测试工具到底检查哪四类性质，以及为什么 `opcheck` 测“注册是否正确”，而数学正确性还要数值对拍与 `gradcheck`。

- **[PyTorch v2.16.0 — torch/_library/custom_ops.py](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/_library/custom_ops.py)**
  - **读哪里**：`custom_op` 重载（约第 41 行起）、`CustomOpDef`（约第 277 行）、`register_fake`（约第 539 行）与 `register_autograd`（约第 655 行）。
  - **能学到什么**：装饰器如何生成 `CustomOpDef`、如何包装真实 kernel、FakeTensor 与 autograd 如何挂到 Dispatcher；读完再回看 `torch.ops.pytorch_course.fused_scale_relu.default`，能对应到具体 Python 层。

## 自我检核

- [ ] 不看代码，能解释一条自定义算子注册的四个部分（schema、fake、autograd、真实实现）各自负责什么，以及缺少任一部分会在哪条路径暴露。
- [ ] 能预测 `opcheck` 四项检查分别在验证什么；能说出为什么 fake 输出 stride 与真实输出不一致会导致 `MetadataMismatchError`。
- [ ] 能独立推导 `relu(scale * x)` 对 `x` 的导数，并说明负 `scale`、`scale == 0`、`x == 0` 三种边界为什么都需要测试。
- [ ] 能解释为什么 `torch.compile` 后的调用图里仍是 `torch.ops.pytorch_course.fused_scale_relu.default`，以及为什么这既带来稳定性也限制跨边界融合。
- [ ] 能解释 `fullgraph=True`、`assert_close` 容差、warmup 与 `min/median/max` 在验证中各自防住了哪一种误判。
- [ ] 能说出为什么本机这次 benchmark 中 compiled 路径没有更快，以及要得到可比较的性能结论还需要固定或报告哪些条件。
- [ ] 能把同一套流程迁移到 RMSNorm 或 C++/Triton kernel：先定义契约，再补 fake 与 autograd，最后用 `opcheck`、数值测试与带条件的 benchmark 验收。

下一章把单进程模型扩展成多进程数据并行：同样的梯度对拍思路会用于验证 DDP 的 all-reduce 是否等于单进程 full-batch 梯度。

→ [Ch 24 — 数据并行与 DDP](./24-ddp.md)
