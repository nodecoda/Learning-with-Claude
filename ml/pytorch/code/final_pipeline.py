"""Final Project — 端到端 mini 训练-编译-导出系统（CPU，torch 2.16.0+cpu）。

从仓库根目录运行：
    .scratch/pytorch-env/bin/python ml/pytorch/code/final_pipeline.py
    .scratch/pytorch-env/bin/python ml/pytorch/code/final_pipeline.py --ddp
"""
from __future__ import annotations

import argparse, dataclasses, datetime as dt, json, os, tempfile, time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

# 1. 自定义算子：torch.library + fake + autograd
@torch.library.custom_op("pytorch_course_final::affine_relu", mutates_args=())
def affine_relu(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """y = relu(x * weight + bias)，x: (N, D)，weight/bias: (D,)。"""
    return torch.relu(x * weight.to(x.dtype) + bias.to(x.dtype))

@affine_relu.register_fake
def _affine_relu_fake(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    return torch.empty_like(x)

def _setup_context(ctx: Any, inputs: tuple[Tensor, Tensor, Tensor], output: Tensor) -> None:
    x, weight, bias = inputs
    ctx.save_for_backward(x, weight, output)
    ctx.weight_dtype, ctx.bias_dtype = weight.dtype, bias.dtype

def _backward(ctx: Any, grad: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    x, weight, output = ctx.saved_tensors
    g = grad * (output > 0).to(grad.dtype)
    dims = tuple(range(x.ndim - 1))
    d_weight = (g * x.to(grad.dtype)).sum(dim=dims).to(ctx.weight_dtype)
    d_bias = g.sum(dim=dims).to(ctx.bias_dtype)
    return g * weight.to(grad.dtype), d_weight, d_bias

affine_relu.register_autograd(_backward, setup_context=_setup_context)

# 2. 自定义层、模型与数据
class AffineAct(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
    def forward(self, x: Tensor) -> Tensor:
        return affine_relu(x, self.weight, self.bias)

class MiniNet(nn.Module):
    def __init__(self, in_dim: int = 2, hidden: int = 16, num_classes: int = 3, p: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = AffineAct(hidden)
        self.drop = nn.Dropout(p)
        self.fc2 = nn.Linear(hidden, num_classes)
    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x))))

class BlobDataset(Dataset):
    def __init__(self, x: Tensor, y: Tensor) -> None:
        self.x, self.y = x, y
    def __len__(self) -> int:
        return len(self.y)
    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.x[index], self.y[index]

def make_data() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    gen = torch.Generator().manual_seed(7)
    centers = torch.tensor([[-1.2, -1.0], [0.0, 1.4], [1.4, -0.4]])
    train_x, train_y, val_x, val_y = [], [], [], []
    for cls in range(3):
        pts = centers[cls] + 0.22 * torch.randn(40, 2, generator=gen)
        labels = torch.full((40,), cls, dtype=torch.long)
        train_x.append(pts[:32])
        train_y.append(labels[:32])
        val_x.append(pts[32:])
        val_y.append(labels[32:])
    return torch.cat(train_x), torch.cat(train_y), torch.cat(val_x), torch.cat(val_y)

# 3. 配置、构建与训练循环
@dataclasses.dataclass(frozen=True)
class Config:
    seed: int = 2026
    epochs: int = 6
    batch_size: int = 16
    accum_steps: int = 2
    lr: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 2.0
    bf16: bool = True
    hidden: int = 16
    dropout: float = 0.1

def build(cfg: Config, seed: int):
    torch.manual_seed(seed)
    model = MiniNet(hidden=cfg.hidden, p=cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    return model, opt, sched, torch.Generator().manual_seed(42)

def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.inference_mode():
        for xb, yb in loader:
            logits = model(xb)
            total_loss += F.cross_entropy(logits, yb).item() * len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum())
            count += len(yb)
    return total_loss / count, correct / count

def train_epochs(cfg, model, opt, sched, loader_gen, train_set, val_set, start_epoch, end_epoch, global_step=0):
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, generator=loader_gen)
    val_loader = DataLoader(val_set, batch_size=24, shuffle=False)
    assert len(train_loader) % cfg.accum_steps == 0, "batch 数必须能被 accum_steps 整除"
    history = []
    for epoch in range(start_epoch, end_epoch):
        lr = opt.param_groups[0]["lr"]
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum, seen, grad_norms, grad_abs_max = 0.0, 0, [], 0.0
        for step, (xb, yb) in enumerate(train_loader):
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=cfg.bf16):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            (loss / cfg.accum_steps).backward()
            loss_sum += loss.detach().item() * len(yb)
            seen += len(yb)
            if (step + 1) % cfg.accum_steps == 0:
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                grad_abs_max = max(grad_abs_max, max(float(g.abs().max()) for g in grads))
                grad_norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)))
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
        sched.step()
        val_loss, val_acc = evaluate(model, val_loader)
        finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
        record = {"epoch": epoch, "lr": lr, "train_loss": round(loss_sum / seen, 6),
                  "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
                  "grad_norm_max": round(max(grad_norms), 6), "grad_abs_max": round(grad_abs_max, 6),
                  "finite": finite}
        history.append(record)
        print("  " + json.dumps(record))
    return history, global_step

# 4. 完整 checkpoint / resume
def save_checkpoint(path, completed_epoch, global_step, model, opt, sched, loader_gen, cfg, history):
    payload = {
        "format_version": 1, "epoch": completed_epoch, "global_step": global_step,
        "config": dataclasses.asdict(cfg), "model": model.state_dict(),
        "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "loader_generator_state": loader_gen.get_state(), "history": history,
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)

def load_checkpoint(path):
    return torch.load(path, weights_only=True)

def restore_training_state(ckpt, model, opt, sched, loader_gen):
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["optimizer"])
    sched.load_state_dict(ckpt["scheduler"])
    loader_gen.set_state(ckpt["loader_generator_state"])
    torch.set_rng_state(ckpt["torch_rng_state"])

# 5. compile / export / inference_mode
def compile_and_export(model: nn.Module, example: Tensor) -> None:
    model.eval()
    torch._dynamo.reset()
    compiled = torch.compile(model, fullgraph=True)
    start = time.perf_counter()
    compiled(example)
    elapsed_ms = (time.perf_counter() - start) * 1000
    with torch.inference_mode():
        eager = model(example)
        compiled_out = compiled(example)
    torch.testing.assert_close(compiled_out, eager, atol=1e-6, rtol=1e-5)
    print(f"compile: fullgraph=True first_call_ms={elapsed_ms:.1f} is_inference={compiled_out.is_inference()}")
    torch._dynamo.reset()
    explanation = torch._dynamo.explain(model)(example)
    print(f"dynamo: graph_count={explanation.graph_count} break_count={explanation.graph_break_count}")
    batch_dim = torch.export.Dim("batch", min=1, max=64)
    ep = torch.export.export(model, (example,), dynamic_shapes={"x": {0: batch_dim}})
    nodes = [(n.op, str(n.target)) for n in ep.graph.nodes]
    print("export nodes:", nodes)
    print("export state_dict keys:", list(ep.state_dict.keys()))
    print("export range_constraints:", ep.range_constraints)
    assert any("pytorch_course_final.affine_relu" in target for _, target in nodes)
    with tempfile.TemporaryDirectory() as tmp:
        pt2_path = Path(tmp) / "final_mininet.pt2"
        torch.export.save(ep, pt2_path)
        loaded = torch.export.load(pt2_path)
        print(f"pt2: bytes={pt2_path.stat().st_size}")
        with torch.inference_mode():
            for batch in (1, 4, 17):
                xb = example[:1].repeat(batch, 1)
                out = loaded.module()(xb)
                torch.testing.assert_close(out, model(xb), atol=1e-6, rtol=1e-5)
                print(f"inference batch={batch}: shape={tuple(out.shape)} is_inference={out.is_inference()} requires_grad={out.requires_grad} close=True")

# 6. 可选：CPU Gloo + 2 进程 DDP
def _ddp_make_batch() -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(0)
    return torch.randn(8, 2, generator=gen), torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long)

def ddp_worker(rank: int, world_size: int, init_file: str, out_dir: str) -> None:
    x, y = _ddp_make_batch()
    result: dict[str, Any] = {"rank": rank}
    try:
        dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank,
                                world_size=world_size, timeout=dt.timedelta(seconds=30))
        torch.manual_seed(123)
        model = MiniNet(p=0.0)
        ddp_model = DDP(model)
        chunk = len(x) // world_size
        xb, yb = x[rank * chunk:(rank + 1) * chunk], y[rank * chunk:(rank + 1) * chunk]
        loss = F.cross_entropy(ddp_model(xb), yb)
        loss.backward()
        result["loss"] = loss.item()
        result["grads"] = {k: p.grad.clone().tolist() for k, p in model.named_parameters() if p.grad is not None}
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(result))
        if dist.is_initialized():
            dist.destroy_process_group()

def run_ddp_check() -> None:
    x, y = _ddp_make_batch()
    torch.manual_seed(123)
    ref = MiniNet(p=0.0)
    F.cross_entropy(ref(x), y).backward()
    ref_grads = {name: p.grad.clone() for name, p in ref.named_parameters()}
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(ddp_worker, args=(2, os.path.join(tmp, "init"), tmp), nprocs=2, join=True)
        results = [json.loads(Path(tmp, f"rank{r}.json").read_text()) for r in range(2)]
    print("ddp: gloo_available=", dist.is_gloo_available(), "errors=", [r.get("error") for r in results])
    for r in results:
        print(f"rank{r['rank']}: local_loss={r['loss']:.6f}")
    all_close = True
    for name, ref_grad in ref_grads.items():
        got = torch.tensor(results[0]["grads"][name])
        close = torch.allclose(got, ref_grad, atol=1e-6, rtol=1e-5)
        all_close = all_close and close
        print(f"  {name}: close={close} max_abs_diff={(got - ref_grad).abs().max().item():.2e}")
    assert all_close
    print("ddp: averaged grads match single-process full batch")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ddp", action="store_true", help="运行可选的 CPU Gloo 2 进程 DDP 验证")
    args = parser.parse_args()
    if args.ddp:
        run_ddp_check()
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = Config()
    train_x, train_y, val_x, val_y = make_data()
    train_set, val_set = BlobDataset(train_x, train_y), BlobDataset(val_x, val_y)
    print(f"torch={torch.__version__} threads={torch.get_num_threads()} train={len(train_set)} val={len(val_set)}")
    print(f"batches={len(DataLoader(train_set, batch_size=cfg.batch_size))} accum={cfg.accum_steps} bf16={cfg.bf16}")

    print("== full run ==")
    model_full, opt_full, sched_full, gen_full = build(cfg, seed=cfg.seed)
    history_full, steps_full = train_epochs(
        cfg, model_full, opt_full, sched_full, gen_full, train_set, val_set, 0, cfg.epochs)

    print("== split run: 3 epochs + checkpoint + resume ==")
    model_a, opt_a, sched_a, gen_a = build(cfg, seed=cfg.seed)
    history_a, steps_a = train_epochs(cfg, model_a, opt_a, sched_a, gen_a, train_set, val_set, 0, 3)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "final_ckpt.pt"
        save_checkpoint(ckpt_path, 3, steps_a, model_a, opt_a, sched_a, gen_a, cfg, history_a)
        ckpt = load_checkpoint(ckpt_path)
        print(f"checkpoint: bytes={ckpt_path.stat().st_size} keys={sorted(ckpt)}")
        assert ckpt["config"] == dataclasses.asdict(cfg)
    model_b, opt_b, sched_b, gen_b = build(cfg, seed=999)
    restore_training_state(ckpt, model_b, opt_b, sched_b, gen_b)
    history_b, steps_b = train_epochs(
        cfg, model_b, opt_b, sched_b, gen_b, train_set, val_set,
        ckpt["epoch"], cfg.epochs, ckpt["global_step"])
    full_state, resumed_state = model_full.state_dict(), model_b.state_dict()
    bitwise = all(torch.equal(full_state[k], resumed_state[k]) for k in full_state)
    max_diff = max((full_state[k] - resumed_state[k]).abs().max().item() for k in full_state)
    print(f"resume: bitwise={bitwise} max_param_diff={max_diff} steps={steps_full}/{steps_b} history_equal={history_full == history_a + history_b}")
    assert bitwise and steps_full == steps_b and history_full == history_a + history_b

    print("== compile / export / inference_mode ==")
    compile_and_export(model_full, val_x[:4])

if __name__ == "__main__":
    main()
