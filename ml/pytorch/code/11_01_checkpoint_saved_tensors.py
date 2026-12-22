"""Ch 11 experiment 1: activation checkpointing vs eager saved tensors and RNG."""

from __future__ import annotations

import copy

import torch
from torch.utils.checkpoint import checkpoint


def count_saved_tensors(fn):
    saved: list[tuple[tuple[int, ...], str]] = []

    def pack(t: torch.Tensor) -> torch.Tensor:
        saved.append((tuple(t.shape), str(t.dtype).replace("torch.", "")))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, saved


def main() -> None:
    torch.manual_seed(0)
    block = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.GELU(),
        torch.nn.Dropout(p=0.25),
        torch.nn.Linear(32, 16),
    )
    block_ckpt = copy.deepcopy(block)
    x = torch.randn(32, 16, requires_grad=True)

    torch.manual_seed(1234)
    out_eager, saved_eager = count_saved_tensors(lambda: block(x))
    out_eager.sum().backward()
    grad_eager = x.grad.clone()
    x.grad = None

    torch.manual_seed(1234)
    out_ckpt, saved_ckpt = count_saved_tensors(
        lambda: checkpoint(block_ckpt, x, use_reentrant=False)
    )
    out_ckpt.sum().backward()
    grad_ckpt = x.grad.clone()
    x.grad = None

    print("eager saved:", len(saved_eager), [s for s, _ in saved_eager])
    print("ckpt  saved:", len(saved_ckpt), [s for s, _ in saved_ckpt])
    torch.testing.assert_close(out_eager.detach(), out_ckpt.detach())
    torch.testing.assert_close(grad_eager, grad_ckpt)
    print("assert_close(eager, ckpt): OK, grad max abs diff:",
          (grad_eager - grad_ckpt).abs().max().item())

    for use_reentrant in (False, True):
        for preserve in (True, False):
            x_try = x.detach().clone().requires_grad_(True)
            torch.manual_seed(1234)
            out_try = checkpoint(
                block_ckpt,
                x_try,
                use_reentrant=use_reentrant,
                preserve_rng_state=preserve,
            )
            out_try.sum().backward()
            print(
                f"use_reentrant={use_reentrant!s:5} preserve_rng_state={preserve!s:5} "
                f"forward_close={torch.allclose(out_eager.detach(), out_try.detach())} "
                f"grad_close={torch.allclose(grad_eager, x_try.grad)}"
            )


if __name__ == "__main__":
    main()
