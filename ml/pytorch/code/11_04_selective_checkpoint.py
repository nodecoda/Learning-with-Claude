"""Ch 11 experiment 4 (advanced): selective activation checkpointing policy."""

from __future__ import annotations

import torch
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

SAVE_OPS = {torch.ops.aten.mm.default}


def policy(ctx, op, *args, **kwargs):
    if op in SAVE_OPS:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def context_fn():
    return create_selective_checkpoint_contexts(policy)


def block(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(x @ w).relu()


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(8, 16, requires_grad=True)
    w = torch.randn(16, 16, requires_grad=True)

    ref = block(x, w)
    ref.sum().backward()
    grad_x_ref, grad_w_ref = x.grad.clone(), w.grad.clone()
    x.grad = None
    w.grad = None

    out = checkpoint(block, x, w, use_reentrant=False, context_fn=context_fn)
    out.sum().backward()

    print("saved ops policy:", sorted(op._schema.name for op in SAVE_OPS))
    print("out allclose:", torch.allclose(ref.detach(), out.detach()))
    print("grad x allclose:", torch.allclose(grad_x_ref, x.grad))
    print("grad w allclose:", torch.allclose(grad_w_ref, w.grad))


if __name__ == "__main__":
    main()
