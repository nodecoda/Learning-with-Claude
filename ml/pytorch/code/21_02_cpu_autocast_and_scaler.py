"""Ch 21 — CPU bf16 autocast、边界 dtype 与 GradScaler('cpu') 实测。

用法：
    .scratch/pytorch-env/bin/python ml/pytorch/code/21_02_cpu_autocast_and_scaler.py
"""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    )


def main() -> None:
    print("== CPU bf16 autocast forward / loss / backward ==")
    torch.manual_seed(0)
    x = torch.randn(8, 16)
    target = torch.randint(0, 4, (8,))
    model = make_model()
    print("parameter dtype:", next(model.parameters()).dtype)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        hidden1 = model[0](x)
        hidden2 = model[1](hidden1)
        logits = model[2](hidden2)
        loss = F.cross_entropy(logits, target)
        probs = torch.softmax(logits, dim=-1)
        total = logits.sum()
    print(
        "dtypes:",
        "hidden1=", hidden1.dtype,
        "logits=", logits.dtype,
        "loss=", loss.dtype,
        "softmax=", probs.dtype,
        "sum=", total.dtype,
    )
    print("loss value:", round(loss.item(), 6))
    print("outside autocast:", torch.is_autocast_enabled("cpu"))
    loss.backward()
    print(
        "after backward:",
        "weight=", model[0].weight.dtype,
        "grad=", model[0].weight.grad.dtype,
        "param dtype=", next(model.parameters()).dtype,
    )

    print("== fp32 vs bf16 autocast with identical weights and input ==")
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model_fp32 = make_model()
    model_bf16 = make_model()
    model_fp32.load_state_dict(state)
    model_bf16.load_state_dict(state)
    with torch.no_grad():
        logits_fp32 = model_fp32(x)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            logits_bf16 = model_bf16(x)
        diff = (logits_fp32 - logits_bf16.float()).abs()
    print(
        "logits max_abs_diff=", round(diff.max().item(), 8),
        "mean_abs_diff=", round(diff.mean().item(), 8),
        "fp32_dtype=", logits_fp32.dtype,
        "bf16_dtype=", logits_bf16.dtype,
    )

    print("== nested autocast and cpu float16 ==")
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        outer = model_fp32(x)
        with torch.autocast(device_type="cpu", enabled=False):
            inner = model_fp32(x)
        back = model_fp32(x)
    print("nested dtypes:", outer.dtype, inner.dtype, back.dtype)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            fp16_out = model_fp32(x)
        print("cpu fp16 autocast dtype:", fp16_out.dtype, "warnings:", len(caught))

    print("== GradScaler('cpu') real behavior ==")
    torch.manual_seed(1)
    x_small = torch.randn(3, 4)
    y_small = torch.randn(3, 1)
    probe = nn.Linear(4, 1)
    reference_model = nn.Linear(4, 1)
    scaled_model = nn.Linear(4, 1)
    reference_model.load_state_dict(probe.state_dict())
    scaled_model.load_state_dict(probe.state_dict())

    ref_opt = torch.optim.SGD(reference_model.parameters(), lr=0.1)
    ref_opt.zero_grad()
    F.mse_loss(reference_model(x_small), y_small).backward()
    ref_grad = reference_model.weight.grad.detach().clone()
    ref_opt.step()

    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0, growth_interval=2)
    scaled_opt = torch.optim.SGD(scaled_model.parameters(), lr=0.1)
    scaled_opt.zero_grad()
    scaled_loss = F.mse_loss(scaled_model(x_small), y_small)
    scaler.scale(scaled_loss).backward()
    print(
        "enabled=", scaler.is_enabled(),
        "device=", scaler._device,
        "scale=", scaler.get_scale(),
        "grad_is_1024x=", torch.equal(scaled_model.weight.grad, ref_grad * 1024.0),
    )
    scaler.step(scaled_opt)
    print(
        "weights_match_reference=",
        torch.allclose(scaled_model.weight, reference_model.weight, rtol=0.0, atol=1e-8),
        "state_after_step=", scaler.state_dict(),
    )
    scaler.update()
    print("state_after_update=", scaler.state_dict())

    print("== GradScaler overflow skip on CPU ==")
    over_model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        over_model.weight.fill_(1.0)
    over_opt = torch.optim.SGD(over_model.parameters(), lr=0.1)
    over_scaler = torch.amp.GradScaler("cpu", init_scale=1024.0, growth_interval=1)
    before = over_model.weight.detach().clone()
    over_loss = F.mse_loss(over_model(torch.ones(1, 1)), torch.tensor([[1e38]]))
    over_scaler.scale(over_loss).backward()
    over_scaler.step(over_opt)
    over_scaler.update()
    print(
        "loss_finite=", torch.isfinite(over_loss).item(),
        "grad_finite=", torch.isfinite(over_model.weight.grad).item(),
        "weight_unchanged=", torch.equal(before, over_model.weight.detach()),
        "scale_after_update=", over_scaler.get_scale(),
    )


    print("== optimizer state stays fp32 under bf16 autocast ==")
    torch.manual_seed(2)
    adam_model = nn.Linear(16, 4)
    adam_opt = torch.optim.Adam(adam_model.parameters(), lr=1e-2)
    adam_opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        adam_loss = F.cross_entropy(adam_model(x), target)
    adam_loss.backward()
    adam_opt.step()
    adam_state = adam_opt.state[adam_model.weight]
    print(
        "param_dtype=", adam_model.weight.dtype,
        "exp_avg_dtype=", adam_state["exp_avg"].dtype,
        "exp_avg_sq_dtype=", adam_state["exp_avg_sq"].dtype,
        "step_dtype=", adam_state["step"].dtype,
    )

    print("== GradScaler('cuda') on CPU-only build and misuse guard ==")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cuda_scaler = torch.amp.GradScaler("cuda")
        print(
            "cuda scaler enabled=", cuda_scaler.is_enabled(),
            "warnings=", len(caught),
            "first_warning=", str(caught[0].message).splitlines()[0] if caught else "none",
        )
    unused_scaler = torch.amp.GradScaler("cpu")
    try:
        unused_scaler.update()
    except AssertionError as exc:
        print("update before scale:", type(exc).__name__, str(exc).splitlines()[0])


if __name__ == "__main__":
    main()
