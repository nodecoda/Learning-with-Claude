"""Ch 10 — Tensor hooks、Module hooks、saved_tensors_hooks 与 multi-grad hook。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/10_01_hooks.py
"""
from __future__ import annotations

import warnings

import torch
from torch import nn


class TwoStep(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0 + 1.0


def main() -> None:
    x = torch.tensor([2.0], requires_grad=True)
    events = []
    x.register_hook(lambda grad: events.append(("first", grad.item())) or None)
    x.register_hook(lambda grad: events.append(("second", grad.item())) or grad * 2)
    (x * x).sum().backward()
    print("tensor hook events:", events)
    print("tensor hook final x.grad:", x.grad.tolist())

    removed_calls = []
    other = torch.tensor([1.0], requires_grad=True)
    handle = other.register_hook(
        lambda grad: removed_calls.append(grad.item()) or grad
    )
    handle.remove()
    (other * 2.0).sum().backward()
    print("removed hook called:", bool(removed_calls))

    model = TwoStep()
    module_events = []
    model.register_forward_pre_hook(
        lambda mod, inputs: module_events.append(("pre", inputs[0].tolist()))
    )
    model.register_forward_hook(
        lambda mod, inputs, output: module_events.append(("forward", output.tolist()))
    )
    model.register_full_backward_hook(
        lambda mod, grad_input, grad_output: module_events.append(
            ("full_backward", grad_input[0].tolist(), grad_output[0].tolist())
        )
    )
    mx = torch.tensor([3.0], requires_grad=True)
    my = model(mx)
    my.sum().backward()
    print("full hook events:", module_events)
    print("full hook x.grad:", mx.grad.tolist())

    legacy_model = TwoStep()
    legacy_events = []
    legacy_x = torch.tensor([3.0], requires_grad=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        legacy_model.register_backward_hook(
            lambda mod, grad_input, grad_output: legacy_events.append(
                (
                    None if grad_input[0] is None else grad_input[0].tolist(),
                    grad_output[0].tolist(),
                )
            )
        )
        legacy_y = legacy_model(legacy_x)
        legacy_y.sum().backward()
    print("legacy hook events:", legacy_events)
    print("legacy x.grad:", legacy_x.grad.tolist())
    print(
        "legacy warning:",
        caught[0].category.__name__,
        str(caught[0].message).splitlines()[0],
    )

    saved_x = torch.tensor([2.0, 3.0], requires_grad=True)
    saved_events = []

    def pack(tensor: torch.Tensor):
        saved_events.append(("pack", tuple(tensor.shape)))
        return tensor.detach().clone()

    def unpack(tensor: torch.Tensor):
        saved_events.append(("unpack", tuple(tensor.shape)))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        saved_y = (saved_x * saved_x).sum()
    print("saved events after forward:", saved_events)
    saved_y.backward()
    print("saved events after backward:", saved_events)
    print("saved x.grad:", saved_x.grad.tolist())

    a = torch.tensor([2.0], requires_grad=True)
    b = a * 3.0
    c = a * 4.0
    seen_all = []
    torch.autograd.graph.register_multi_grad_hook(
        [b, c],
        lambda grads: seen_all.append(
            [None if g is None else g.item() for g in grads]
        ),
    )
    (b.sum() + c.sum()).backward()
    print("multi hook mode=all:", seen_all, "a.grad:", a.grad.tolist())

    a2 = torch.tensor([2.0], requires_grad=True)
    b2 = a2 * 3.0
    c2 = a2 * 4.0
    seen_any = []
    torch.autograd.graph.register_multi_grad_hook(
        [b2, c2],
        lambda grad: seen_any.append(grad.item()),
        mode="any",
    )
    (b2.sum() + c2.sum()).backward()
    print("multi hook mode=any:", seen_any)


if __name__ == "__main__":
    main()
