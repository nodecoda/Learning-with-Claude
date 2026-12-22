"""Ch 31 — 一次小训练的全链路运行时回放（CPU，torch 2.16.0+cpu）。"""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(7)
    centers = torch.tensor([[-1.0, -1.0], [0.0, 1.5], [1.5, -0.5]])
    xs = [centers[c] + 0.25 * torch.randn(64, 2, generator=gen) for c in range(3)]
    ys = [torch.full((64,), c, dtype=torch.long) for c in range(3)]
    x, y = torch.stack(xs), torch.stack(ys)
    return x[:, :48].reshape(-1, 2), y[:, :48].reshape(-1), x[:, 48:].reshape(-1, 2), y[:, 48:].reshape(-1)


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    loss_fn, total_loss, correct, n = nn.CrossEntropyLoss(), 0.0, 0, 0
    with torch.inference_mode():
        for xb, yb in loader:
            logits = model(xb)
            total_loss += float(loss_fn(logits, yb)) * len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum())
            n += len(yb)
    return total_loss / n, correct / n


def train_epoch(model: nn.Module, opt: torch.optim.Optimizer, loader: DataLoader, epoch: int) -> None:
    model.train()
    loss_fn, running, n = nn.CrossEntropyLoss(), 0.0, 0
    for xb, yb in loader:
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        running += float(loss.detach()) * len(yb)
        n += len(yb)
    print(f"  epoch {epoch}: train_loss={running / n:.4f}")


def make_opt(model: nn.Module) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.StepLR]:
    opt = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.9)
    return opt, torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)


def main() -> None:
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    x_train, y_train, x_val, y_val = make_data()
    train_set, val_set = TensorDataset(x_train, y_train), TensorDataset(x_val, y_val)
    gen = torch.Generator().manual_seed(42)
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True, generator=gen)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False)
    xb, yb = next(iter(train_loader))
    print("=== 1. data ===")
    print("train/val/batch:", (len(train_set), tuple(x_train.shape), x_train.stride()),
          (len(val_set), tuple(x_val.shape), x_val.stride()), (tuple(xb.shape), xb.dtype, yb.dtype, xb.stride()))

    print("=== 2. model and first forward/backward ===")
    model = TinyMLP()
    opt, sched = make_opt(model)
    loss_fn = nn.CrossEntropyLoss()
    print("state_dict keys:", list(model.state_dict().keys()))
    opt.zero_grad(set_to_none=True)
    logits = model(xb)
    loss = loss_fn(logits, yb)
    print("logits:", tuple(logits.shape), logits.dtype, logits.stride(), "grad_fn:", type(logits.grad_fn).__name__)
    print("loss:", round(float(loss.detach()), 4), "grad_fn:", type(loss.grad_fn).__name__)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    print("grad_norm:", round(float(norm), 4), "weight grad:", tuple(model.net[0].weight.grad.shape))
    opt.step()

    print("=== 3. train, checkpoint, resume ===")
    for epoch in (0, 1):
        train_epoch(model, opt, train_loader, epoch)
        sched.step()
    print("lr after epoch 1:", opt.param_groups[0]["lr"])
    print("val after epoch 1: loss=%.4f acc=%.4f" % evaluate(model, val_loader))

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "ckpt.pt"
        checkpoint = {
            "epoch": 2, "model": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(), "torch_rng_state": torch.get_rng_state(),
            "loader_gen_state": gen.get_state(),
        }
        torch.save(checkpoint, ckpt_path)
        expected_rand = torch.rand(3)
        expected_batch = next(iter(train_loader))[0].clone()
        expected_logits = model.eval()(x_val[:4]).detach().clone()

        loaded = torch.load(ckpt_path, weights_only=True)
        resumed = TinyMLP()
        resumed.load_state_dict(loaded["model"])
        resumed_opt, resumed_sched = make_opt(resumed)
        resumed_opt.load_state_dict(loaded["optimizer"])
        resumed_sched.load_state_dict(loaded["scheduler"])
        torch.set_rng_state(loaded["torch_rng_state"])
        resumed_gen = torch.Generator()
        resumed_gen.set_state(loaded["loader_gen_state"])
        resumed_loader = DataLoader(train_set, batch_size=16, shuffle=True, generator=resumed_gen)
        resumed.eval()
        print("checkpoint keys:", list(loaded.keys()), "bytes:", ckpt_path.stat().st_size)
        print("restored logits equal:", torch.equal(resumed(x_val[:4]), expected_logits))
        print("restored rng equal:", torch.equal(torch.rand(3), expected_rand))
        print("restored batch equal:", torch.equal(next(iter(resumed_loader))[0], expected_batch))
        train_epoch(resumed, resumed_opt, resumed_loader, 2)
        resumed_sched.step()
        print("val after resume: loss=%.4f acc=%.4f" % evaluate(resumed, val_loader))

    print("=== 4. torch.compile capture ===")
    eval_model = copy.deepcopy(resumed).eval()
    example, captured = x_val[:4], []

    def record_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        captured.extend((n.op, getattr(n.target, "__name__", str(n.target))) for n in gm.graph.nodes)
        gm.recompile()
        return gm.forward

    compiled_out = torch.compile(eval_model, backend=record_backend)(example)
    eager_out = eval_model(example)
    print("compiled nodes:", captured)
    print("compile matches eager:", torch.allclose(compiled_out, eager_out, atol=1e-6, rtol=1e-5))

    print("=== 5. torch.export and inference_mode ===")
    ep = torch.export.export(eval_model, (example,))
    print("export nodes:", [(n.op, str(n.target)) for n in ep.graph.nodes])
    print("export state_dict keys:", list(ep.state_dict.keys()))
    for node in ep.graph.nodes:
        if "dropout" in str(node.target):
            print("dropout args:", node.args)
    with torch.inference_mode():
        out = ep.module()(example)
    print("inference_mode:", torch.is_inference(out), "requires_grad:", out.requires_grad)
    print("export logits:", tuple(out.shape), [round(v, 4) for v in out[0].tolist()])
    print("export matches eager:", torch.allclose(out, eager_out, atol=1e-6, rtol=1e-5))


if __name__ == "__main__":
    main()
