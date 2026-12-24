"""Ch 24: CPU 上 torch.compile / Dynamo explain / graph break 实测。

说明：
- backend="eager" 只验证 Dynamo 前端捕获与图断点，不触发 Inductor codegen。
- 默认 backend="inductor" 在本机 CPU wheel + 可见 NVIDIA 驱动环境下，
  Triton driver 可能误选 CUDA 并报 "Torch not compiled with CUDA enabled"。
  如设置 `CUDA_VISIBLE_DEVICES="" TRITON_DEFAULT_BACKEND=cpu` 可得到成功路径。
- CUDA graph 无法在 CPU 上运行，本章为 guided。

运行：
  .scratch/vllm-env/bin/python ml/vllm/code/24_compile_demo.py
  CUDA_VISIBLE_DEVICES="" TRITON_DEFAULT_BACKEND=cpu \\
    .scratch/vllm-env/bin/python ml/vllm/code/24_compile_demo.py
"""

from __future__ import annotations

import logging
import os

import torch


def stable_block(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """纯张量操作，没有数据依赖控制流，Dynamo 可捕获为一张图。"""
    return torch.tanh(x @ y) + x.sum(dim=-1, keepdim=True)


def branch_block(x: torch.Tensor) -> torch.Tensor:
    """y.sum().item() 引入 CPU scalar，Dynamo 默认在此断开图。"""
    y = x + 1.0
    if y.sum().item() > 0:
        y = y * 2.0
    return y


def quiet_explain(fn, *args):
    logger = logging.getLogger("torch._dynamo")
    old_level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        return torch._dynamo.explain(fn)(*args)
    finally:
        logger.setLevel(old_level)


def demo_stable_and_break() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(24)
    x = torch.randn(4, 8, generator=gen)
    y = torch.randn(8, 6, generator=gen)

    print("== eager vs torch.compile(backend='eager') ==")
    torch._dynamo.reset()
    eager_out = stable_block(x, y)
    compiled = torch.compile(stable_block, backend="eager")
    compiled_out = compiled(x, y)
    print(
        f"shape={tuple(compiled_out.shape)} "
        f"max_abs={(compiled_out - eager_out).abs().max().item():.3e} "
        f"allclose={torch.allclose(compiled_out, eager_out)}"
    )

    print("\n== dynamo explain: stable_block ==")
    torch._dynamo.reset()
    exp_good = quiet_explain(stable_block, x, y)
    print(
        f"graph_count={exp_good.graph_count} "
        f"graph_break_count={exp_good.graph_break_count} "
        f"break_reasons={len(exp_good.break_reasons)}"
    )

    print("\n== dynamo explain: branch_block (.item() 导致断图) ==")
    torch._dynamo.reset()
    exp_bad = quiet_explain(branch_block, torch.ones(4, 4))
    print(
        f"graph_count={exp_bad.graph_count} "
        f"graph_break_count={exp_bad.graph_break_count} "
        f"break_reasons={len(exp_bad.break_reasons)}"
    )
    if exp_bad.break_reasons:
        first_line = exp_bad.break_reasons[0].reason.splitlines()[0]
        print(f"first_break_reason={first_line}")

    print("\n== branch_block 在 fullgraph=False 仍可运行 ==")
    torch._dynamo.reset()
    c_bad = torch.compile(branch_block, backend="eager")
    inp = torch.ones(4, 4)
    print(
        f"compiled_out_max={(c_bad(inp) - branch_block(inp)).abs().max().item():.3e} "
        f"allclose={torch.allclose(c_bad(inp), branch_block(inp))}"
    )

    print("\n== failure: fullgraph=True 拒绝图断点 ==")
    torch._dynamo.reset()
    try:
        c_full = torch.compile(branch_block, backend="eager", fullgraph=True)
        _ = c_full(inp)
    except Exception as exc:  # noqa: BLE001
        first = str(exc).splitlines()[0]
        print(f"fullgraph=True -> {type(exc).__name__}: {first}")

    return x, y


def demo_inductor(x: torch.Tensor, y: torch.Tensor) -> None:
    print("\n== default Backend: inductor on CPU ==")
    env_note = (
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} "
        f"TRITON_DEFAULT_BACKEND={os.environ.get('TRITON_DEFAULT_BACKEND')!r}"
    )
    print(f"env: {env_note}")
    torch._dynamo.reset()
    try:
        c_ind = torch.compile(stable_block, backend="inductor")
        out_ind = c_ind(x, y)
        ref = stable_block(x, y)
        print(
            f"inductor status=ok max_abs={(out_ind - ref).abs().max().item():.3e} "
            f"allclose={torch.allclose(out_ind, ref)}"
        )
    except Exception as exc:  # noqa: BLE001
        first = str(exc).splitlines()[0]
        print(f"inductor status=error type={type(exc).__name__} first_line={first}")
        print("hint: run with CUDA_VISIBLE_DEVICES='' TRITON_DEFAULT_BACKEND=cpu")


def main() -> None:
    print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
    x, y = demo_stable_and_break()
    demo_inductor(x, y)


if __name__ == "__main__":
    main()
