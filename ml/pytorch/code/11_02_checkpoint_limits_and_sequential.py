"""Ch 11 experiment 2: reentrant vs non-reentrant limits, seq checkpointing."""

from __future__ import annotations

import warnings

import torch
from torch.utils.checkpoint import checkpoint, checkpoint_sequential


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, requires_grad=True)

    # 1) use_reentrant=None: still defaults to reentrant but warns
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y = checkpoint(lambda t: (t * t).sum(), x)
        y.backward()
    print("use_reentrant=None warning count:", len(caught))
    print("first warning:", str(caught[0].message)[:140])
    print("grad:", x.grad.tolist())
    x.grad = None

    # 2) reentrant does not support autograd.grad / backward(inputs=...)
    def block(t: torch.Tensor) -> torch.Tensor:
        return (t * t).sum()

    try:
        y = checkpoint(block, x, use_reentrant=True)
        torch.autograd.grad(y, x)
    except RuntimeError as exc:
        print("reentrant autograd.grad error:", type(exc).__name__)
        print(str(exc))

    y = checkpoint(block, x, use_reentrant=False)
    (g,) = torch.autograd.grad(y, x)
    print("non-reentrant autograd.grad ok:", g.tolist())

    # 3) reentrant runs forward under no_grad, so detach() inside breaks it
    def block_detach(t: torch.Tensor) -> torch.Tensor:
        return t.detach() * 2

    x2 = torch.randn(3, requires_grad=True)
    try:
        y = checkpoint(block_detach, x2, use_reentrant=True)
        y.sum().backward()
    except RuntimeError as exc:
        print("reentrant detach error:", type(exc).__name__, str(exc)[:120])

    # 4) reentrant warns when no input requires grad
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        checkpoint(lambda t: t * 2, torch.randn(3), use_reentrant=True)
    print("reentrant no-grad warning:", str(caught[0].message))

    # 5) checkpoint_sequential: 6 layers split into 3 segments
    torch.manual_seed(0)
    layers = [torch.nn.Linear(8, 8) for _ in range(6)]
    inp = torch.randn(4, 8, requires_grad=True)

    ref = inp
    for layer in layers:
        ref = layer(ref)
    ref.sum().backward()
    grad_ref = inp.grad.clone()
    inp.grad = None

    for use_reentrant in (True, False):
        x_in = inp.detach().clone().requires_grad_(True)
        out = checkpoint_sequential(
            layers, segments=3, input=x_in, use_reentrant=use_reentrant
        )
        out.sum().backward()
        print(
            f"sequential use_reentrant={use_reentrant!s:5} "
            f"out_close={torch.allclose(out.detach(), ref.detach())} "
            f"grad_close={torch.allclose(x_in.grad, grad_ref)}"
        )


if __name__ == "__main__":
    main()
