#!/usr/bin/env python3
"""Inspect an autograd graph, saved tensors, version counters, and hooks."""
from __future__ import annotations

import torch


def main() -> None:
    x = torch.tensor([-1.0, 2.0], requires_grad=True)
    print("x version:", x._version, "is_leaf:", x.is_leaf, "requires_grad:", x.requires_grad)

    saved = []

    def pack(t):
        saved.append((tuple(t.shape), t._version, t.requires_grad))
        return t

    def unpack(t):
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        y = (x * 2 + 1).relu()
        z = y.sum()

    print("y.grad_fn:", type(y.grad_fn).__name__)
    print("y.grad_fn.next_functions:", [(type(n).__name__, idx) for n, idx in y.grad_fn.next_functions])
    print("saved during forward:", saved)
    print("z.grad_fn:", type(z.grad_fn).__name__)

    z.backward()
    print("x.grad after backward:", x.grad)
    print("grad_fn after backward:", y.grad_fn)

    # Version counter changes on in-place mutation.
    x2 = torch.tensor([1.0], requires_grad=True)
    print("x2 version before add_:", x2._version)
    try:
        x2.add_(1)
    except RuntimeError as exc:
        print("leaf in-place error:", str(exc).splitlines()[0])
    with torch.no_grad():
        x2.add_(1)
    print("x2 version after no_grad add_:", x2._version)


if __name__ == "__main__":
    main()
