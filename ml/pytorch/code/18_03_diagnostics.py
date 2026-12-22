from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


def tensor_stats(t: torch.Tensor) -> dict[str, float]:
    flat = t.detach().float().reshape(-1)
    return {
        "min": flat.amin().item(),
        "max": flat.amax().item(),
        "mean": flat.mean().item(),
        "std": flat.std(unbiased=False).item(),
    }


def make_data() -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(9)
    x = torch.randn(16, 4, generator=g)
    score = 1.0 * x[:, 0] - 0.7 * x[:, 1] + 0.4 * x[:, 2] + 0.2 * x[:, 3]
    y = (score > 0).long()
    return x, y


def make_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(4, 16),
        nn.ReLU(),
        nn.Linear(16, 2),
    )


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(2026)
    x, y = make_data()
    xb, yb = x[:8], y[:8]
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    initial_loss = None
    last_grad_norms: dict[str, float] = {}
    total_grad_norm = 0.0
    for step in range(80):
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        if step == 0:
            initial_loss = loss.item()
        loss.backward()
        if step == 79:
            last_grad_norms = {
                name: param.grad.norm().item()
                for name, param in model.named_parameters()
                if param.grad is not None
            }
            total_grad_norm = torch.linalg.vector_norm(
                torch.tensor(list(last_grad_norms.values()))
            ).item()
        optimizer.step()

    final_loss = loss.item()
    with torch.no_grad():
        acc = (model(xb).argmax(dim=1) == yb).float().mean().item()
    print(f"one_batch_loss: {initial_loss:.6f} -> {final_loss:.6f}, acc={acc:.2f}")
    print("last_step_grad_norms:", {k: round(v, 6) for k, v in last_grad_norms.items()})
    print(f"last_step_total_grad_norm: {total_grad_norm:.6f}")

    probe = torch.tensor([0.0, 1.0, float("nan"), float("inf"), float("-inf")])
    finite_mask = torch.isfinite(probe)
    print("isfinite_mask:", finite_mask.tolist())
    print("nonfinite_count:", (~finite_mask).sum().item())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bad_x = torch.tensor([-1.0], requires_grad=True)
        try:
            with torch.autograd.set_detect_anomaly(True):
                torch.sqrt(bad_x).sum().backward()
        except RuntimeError as exc:
            print("detect_anomaly_type:", type(exc).__name__)
            print("detect_anomaly_message:", str(exc).splitlines()[0])

    captured: list[torch.Tensor] = []
    handle = model[1].register_forward_hook(
        lambda _module, _inputs, output: captured.append(output.detach())
    )
    model.eval()
    with torch.no_grad():
        _ = model(xb)
    handle.remove()
    activation = captured[0]
    weight = model[0].weight
    print("activation_shape:", tuple(activation.shape))
    print("activation_stats:", {k: round(v, 6) for k, v in tensor_stats(activation).items()})
    print("fc1_weight_stats:", {k: round(v, 6) for k, v in tensor_stats(weight).items()})


if __name__ == "__main__":
    main()
