"""Ch 09 — 版本计数、no_grad / inference_mode、多线程开关与 reentrant backward。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/09_03_versions_threads_inference.py
"""
from __future__ import annotations

import torch


def main() -> None:
    x = torch.tensor([2.0], requires_grad=True)
    y = x * x
    with torch.no_grad():
        x.mul_(2.0)
    print("x after no_grad mul_:", x.tolist(), "version:", x._version)
    try:
        y.sum().backward()
    except RuntimeError as exc:
        print("saved tensor version:", type(exc).__name__, str(exc).splitlines()[0])

    with torch.no_grad():
        normal = torch.ones(2)
    print("no_grad tensor:", normal.is_inference(), "is_leaf:", normal.is_leaf)
    normal.requires_grad_(True)
    marker = torch.tensor([3.0], requires_grad=True)
    (normal * marker).sum().backward()
    print("no_grad tensor reused, marker.grad:", marker.grad.tolist())

    with torch.inference_mode():
        inference = torch.ones(2)
    print(
        "inference tensor:",
        inference.is_inference(),
        "requires_grad:",
        inference.requires_grad,
    )
    try:
        inference.requires_grad_(True)
    except RuntimeError as exc:
        print("inference requires_grad_:", type(exc).__name__, str(exc))

    print(
        "threads:",
        torch.get_num_threads(),
        "interop:",
        torch.get_num_interop_threads(),
    )
    z = torch.tensor([1.0], requires_grad=True)
    a = z * 2.0
    b = z * 3.0
    order = []
    a.register_hook(lambda grad: order.append(("a", grad.item())) or None)
    b.register_hook(lambda grad: order.append(("b", grad.item())) or None)
    with torch.autograd.set_multithreading_enabled(False):
        (a + b).backward()
    print("hook order with multithreading disabled:", order)

    outer_x = torch.tensor([2.0], requires_grad=True)
    outer_y = outer_x * outer_x
    inner_leaf = torch.tensor([3.0], requires_grad=True)
    inner_y = inner_leaf * inner_leaf
    fired = []

    def hook(grad):
        if not fired:
            fired.append(True)
            inner_y.backward()
            print("nested inner_leaf.grad:", inner_leaf.grad.tolist())
        return grad

    outer_y.register_hook(hook)
    outer_y.backward()
    print("outer_x.grad:", outer_x.grad.tolist(), "nested fired:", bool(fired))


if __name__ == "__main__":
    main()
