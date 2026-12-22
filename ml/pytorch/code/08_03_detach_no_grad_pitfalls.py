"""Ch 08 — detach、no_grad、requires_grad_ 与常见陷阱。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/08_03_detach_no_grad_pitfalls.py
"""
from __future__ import annotations

import torch


def main() -> None:
    x = torch.tensor([1.0, 2.0])
    x.requires_grad_(True)
    print("requires_grad_(True):", x.requires_grad, "is_leaf:", x.is_leaf)
    x.requires_grad_(False)
    print("requires_grad_(False):", x.requires_grad)

    leaf = torch.tensor([2.0], requires_grad=True)
    with torch.no_grad():
        y = leaf * leaf
        explicit_leaf = torch.tensor([5.0], requires_grad=True)
    print("no_grad op:", y.requires_grad, y.grad_fn)
    print("no_grad explicit leaf:", explicit_leaf.requires_grad, explicit_leaf.is_leaf)

    with torch.no_grad():
        leaf.add_(1.0)
    print("no_grad in-place on leaf:", leaf.tolist())

    base = torch.tensor([1.0, 2.0], requires_grad=True)
    base_out = base * base
    detached = base.detach()
    print(
        "detach shares storage:",
        detached.data_ptr() == base.data_ptr(),
        "requires_grad:",
        detached.requires_grad,
        "is_leaf:",
        detached.is_leaf,
        "versions:",
        base._version,
        detached._version,
    )
    detached.add_(1.0)
    print(
        "after detached.add_:",
        base.tolist(),
        "versions:",
        base._version,
        detached._version,
    )
    try:
        base_out.sum().backward()
    except RuntimeError as exc:
        # backprop 中已保存的版本是 add_ 之前的 0
        print("detach mutation:", type(exc).__name__, str(exc).splitlines()[0])

    data_leaf = torch.tensor([2.0], requires_grad=True)
    data_out = data_leaf * data_leaf
    forward_value = data_out.item()
    data_leaf.data.add_(1.0)
    data_out.sum().backward()
    print(
        "data mutation:",
        "forward=",
        forward_value,
        "x=",
        data_leaf.tolist(),
        "version=",
        data_leaf._version,
        "grad=",
        data_leaf.grad.tolist(),
        "(forward derivative would be 4.0)",
    )

    inplace_leaf = torch.tensor([1.0], requires_grad=True)
    try:
        inplace_leaf.add_(1.0)
    except RuntimeError as exc:
        print("leaf in-place:", type(exc).__name__, str(exc))

    item_out = torch.tensor([2.0], requires_grad=True) * 2.0
    scalar = item_out.item()
    print("item type/value:", type(scalar).__name__, scalar)
    try:
        scalar.backward()
    except AttributeError as exc:
        print("item backward:", type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
