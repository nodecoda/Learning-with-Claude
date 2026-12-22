"""Ch 28 — inference_mode vs no_grad、eval() 与 inference tensor 边界。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/28_01_inference_mode.py
"""
from __future__ import annotations

import torch
import torch.nn as nn


def main() -> None:
    x = torch.tensor([1.0, 2.0], requires_grad=True)

    with torch.no_grad():
        y = x * 2
    print("no_grad:  is_inference=", y.is_inference(), " requires_grad=", y.requires_grad, " grad_fn=", y.grad_fn)

    with torch.inference_mode():
        z = x * 2
        print("inside inference_mode flag:", torch.is_inference_mode_enabled())
    print("infer:    is_inference=", z.is_inference(), " requires_grad=", z.requires_grad, " grad_fn=", z.grad_fn)

    with torch.no_grad():
        print("inside no_grad flag:", torch.is_inference_mode_enabled())

    with torch.inference_mode():
        created = torch.ones(3)
        created_grad = torch.ones(3, requires_grad=True)
    print("created inside inference_mode: is_inference=", created.is_inference(), "requires_grad=", created.requires_grad)
    print("requires_grad=True inside:    is_inference=", created_grad.is_inference(), "requires_grad=", created_grad.requires_grad)

    try:
        created._version
    except Exception as exc:  # noqa: BLE001
        print("inference tensor version counter:", type(exc).__name__, exc)

    try:
        created.add_(1)
    except Exception as exc:  # noqa: BLE001
        print("in-place outside inference_mode:", type(exc).__name__, str(exc).split("You can")[0].strip())

    w = torch.ones(3, requires_grad=True)
    try:
        loss = (w * created).sum()
        loss.backward()
    except Exception as exc:  # noqa: BLE001
        print("using inference tensor in autograd:", type(exc).__name__)
        print(str(exc).splitlines()[0])

    print("op outside inference_mode on inference tensor is_inference:", (created * 2).is_inference())

    with torch.inference_mode():
        with torch.inference_mode(False):
            inside_false = torch.ones(2).is_inference()
            flag_false = torch.is_inference_mode_enabled()
    print("nested inference_mode(False): flag=", flag_false, " is_inference=", inside_false)

    with torch.no_grad():
        with torch.enable_grad():
            regrad = x * 3
    print("no_grad + enable_grad: requires_grad=", regrad.requires_grad, "grad_fn=", type(regrad.grad_fn).__name__)

    with torch.inference_mode():
        with torch.enable_grad():
            inf_regrad = x * 3
    print("inference_mode + enable_grad: requires_grad=", inf_regrad.requires_grad, "grad_fn=", inf_regrad.grad_fn, "is_inference=", inf_regrad.is_inference())

    print("== eval() and dropout ==")

    class Drop(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.drop = nn.Dropout(0.5)

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return self.drop(t)

    torch.manual_seed(0)
    model = Drop()
    inp = torch.ones(8)
    model.train()
    train_out = model(inp)
    model.eval()
    eval_out = model(inp)
    print("train:", train_out.tolist())
    print("eval: ", eval_out.tolist())
    print("eval does not disable grad:", torch.is_grad_enabled())


if __name__ == "__main__":
    main()
