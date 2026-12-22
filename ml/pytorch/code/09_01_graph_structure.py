"""Ch 09 — 反向图结构、sequence_nr、AccumulateGrad 与 ready queue 顺序。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/09_01_graph_structure.py
"""
from __future__ import annotations

import torch


def names(edges):
    return [
        (type(fn).__name__ if fn is not None else None, input_nr)
        for fn, input_nr in edges
    ]


def main() -> None:
    print(
        "threads:",
        torch.get_num_threads(),
        "interop:",
        torch.get_num_interop_threads(),
        "cuda:",
        torch.cuda.is_available(),
    )

    x = torch.tensor([1.0], requires_grad=True)
    a = x * 2.0
    b = x * 3.0
    y = a + b

    print("y.grad_fn:", type(y.grad_fn).__name__, "next:", names(y.grad_fn.next_functions))
    print("a.grad_fn:", type(a.grad_fn).__name__, "next:", names(a.grad_fn.next_functions))
    print("b.grad_fn:", type(b.grad_fn).__name__, "next:", names(b.grad_fn.next_functions))

    acc_a = a.grad_fn.next_functions[0][0]
    acc_b = b.grad_fn.next_functions[0][0]
    print("same AccumulateGrad:", acc_a is acc_b)
    print(
        "sequence_nr:",
        "a=",
        a.grad_fn._sequence_nr(),
        "b=",
        b.grad_fn._sequence_nr(),
        "y=",
        y.grad_fn._sequence_nr(),
        "AccumulateGrad=",
        acc_a._sequence_nr(),
    )

    order = []
    a.register_hook(lambda grad: order.append(("a", grad.item())) or None)
    b.register_hook(lambda grad: order.append(("b", grad.item())) or None)
    y.backward()
    print("hook order:", order)
    print("x.grad:", x.grad.tolist())


if __name__ == "__main__":
    main()
