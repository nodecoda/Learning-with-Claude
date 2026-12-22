"""Final Project 自测：pytest 断言 + 可独立运行的自检脚本（CPU，torch 2.16.0+cpu）。

从仓库根目录运行：
    .scratch/pytorch-env/bin/python ml/pytorch/code/final_selfcheck.py
    .scratch/pytorch-env/bin/python ml/pytorch/code/final_selfcheck.py --ddp
    .scratch/pytorch-env/bin/pytest -q ml/pytorch/code/final_selfcheck.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

from final_pipeline import (
    BlobDataset, Config, MiniNet, affine_relu, build, load_checkpoint,
    make_data, restore_training_state, run_ddp_check, save_checkpoint, train_epochs,
)

def test_custom_op_contract() -> None:
    torch.manual_seed(0)
    x = torch.randn(5, 4, requires_grad=True)
    weight = torch.randn(4, requires_grad=True)
    bias = torch.randn(4, requires_grad=True)
    y, ref = affine_relu(x, weight, bias), torch.relu(x * weight + bias)
    torch.testing.assert_close(y, ref)
    for got, want in zip(torch.autograd.grad(y.sum(), (x, weight, bias)),
                         torch.autograd.grad(ref.sum(), (x, weight, bias))):
        torch.testing.assert_close(got, want)
    report = torch.library.opcheck(affine_relu, (x, weight, bias))
    assert all(status == "SUCCESS" for status in report.values()), report
    x64 = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    w64 = torch.randn(4, dtype=torch.float64, requires_grad=True)
    b64 = torch.randn(4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(affine_relu, (x64, w64, b64))
    xt = torch.randn(4, 5).t()
    report_nc = torch.library.opcheck(affine_relu, (xt, weight.detach(), bias.detach()))
    assert all(status == "SUCCESS" for status in report_nc.values()), report_nc
    print("custom_op:", report)

def test_autocast_and_accumulation() -> None:
    torch.manual_seed(1)
    base = MiniNet(p=0.0)
    x = torch.randn(8, 2)
    y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long)
    m_amp = MiniNet(p=0.0)
    m_amp.load_state_dict(base.state_dict())
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = m_amp(x)
        loss_amp = F.cross_entropy(logits, y)
    assert logits.dtype == torch.bfloat16 and loss_amp.dtype == torch.float32
    loss_amp.backward()
    assert m_amp.fc1.weight.grad.dtype == torch.float32

    m_full, m_acc = MiniNet(p=0.0), MiniNet(p=0.0)
    m_full.load_state_dict(base.state_dict())
    m_acc.load_state_dict(base.state_dict())
    F.cross_entropy(m_full(x), y).backward()
    m_acc.zero_grad(set_to_none=True)
    for start in (0, 4):
        (F.cross_entropy(m_acc(x[start:start + 4]), y[start:start + 4]) / 2).backward()
    for p_full, p_acc in zip(m_full.parameters(), m_acc.parameters()):
        torch.testing.assert_close(p_full.grad, p_acc.grad, atol=1e-6, rtol=1e-5)
    norm = float(torch.nn.utils.clip_grad_norm_(m_acc.parameters(), max_norm=0.2))
    after = torch.sqrt(sum(p.grad.pow(2).sum() for p in m_acc.parameters())).item()
    assert norm > 0.2 and after <= 0.2 + 1e-5
    print(f"autocast: logits={logits.dtype} loss={loss_amp.dtype} param_grad={m_amp.fc1.weight.grad.dtype}")
    print(f"accumulation: grads_match=True pre_clip_norm={norm:.4f} post_clip_norm={after:.4f}")

def test_checkpoint_resume_bitwise() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = Config(epochs=2, hidden=8)
    train_x, train_y, val_x, val_y = make_data()
    train_set, val_set = BlobDataset(train_x, train_y), BlobDataset(val_x, val_y)
    model_full, opt_full, sched_full, gen_full = build(cfg, seed=cfg.seed)
    history_full, steps_full = train_epochs(
        cfg, model_full, opt_full, sched_full, gen_full, train_set, val_set, 0, cfg.epochs)
    model_a, opt_a, sched_a, gen_a = build(cfg, seed=cfg.seed)
    history_a, steps_a = train_epochs(cfg, model_a, opt_a, sched_a, gen_a, train_set, val_set, 0, 1)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "selfcheck.pt"
        save_checkpoint(ckpt_path, 1, steps_a, model_a, opt_a, sched_a, gen_a, cfg, history_a)
        ckpt = load_checkpoint(ckpt_path)
    assert set(ckpt) >= {"model", "optimizer", "scheduler", "torch_rng_state",
                         "loader_generator_state", "epoch", "global_step", "config"}
    model_b, opt_b, sched_b, gen_b = build(cfg, seed=999)
    restore_training_state(ckpt, model_b, opt_b, sched_b, gen_b)
    history_b, steps_b = train_epochs(
        cfg, model_b, opt_b, sched_b, gen_b, train_set, val_set,
        ckpt["epoch"], cfg.epochs, ckpt["global_step"])
    full_state, resumed_state = model_full.state_dict(), model_b.state_dict()
    bitwise = all(torch.equal(full_state[k], resumed_state[k]) for k in full_state)
    assert bitwise and steps_full == steps_b and history_full == history_a + history_b

    model_c, opt_c, sched_c, gen_c = build(cfg, seed=999)
    model_c.load_state_dict(ckpt["model"])
    gen_c.set_state(ckpt["loader_generator_state"])
    torch.set_rng_state(ckpt["torch_rng_state"])
    train_epochs(cfg, model_c, opt_c, sched_c, gen_c, train_set, val_set, 1, 2)
    partial = all(torch.equal(full_state[k], model_c.state_dict()[k]) for k in full_state)
    assert not partial
    print(f"resume: full_bitwise={bitwise} model_only_bitwise={partial} history_equal=True")

def test_compile_export_inference() -> None:
    torch.manual_seed(0)
    model = MiniNet(p=0.1).eval()
    x = torch.randn(4, 2)
    torch._dynamo.reset()
    compiled = torch.compile(model, fullgraph=True)
    with torch.inference_mode():
        eager = model(x)
        compiled_out = compiled(x)
    torch.testing.assert_close(compiled_out, eager, atol=1e-6, rtol=1e-5)
    assert compiled_out.is_inference() and not compiled_out.requires_grad
    explanation = torch._dynamo.explain(model)(x)
    assert explanation.graph_count == 1 and explanation.graph_break_count == 0
    batch_dim = torch.export.Dim("batch", min=1, max=32)
    ep = torch.export.export(model, (x,), dynamic_shapes={"x": {0: batch_dim}})
    targets = [str(node.target) for node in ep.graph.nodes]
    assert any("pytorch_course_final.affine_relu" in target for target in targets)
    assert "act.weight" in ep.state_dict
    with tempfile.TemporaryDirectory() as tmp:
        pt2_path = Path(tmp) / "selfcheck.pt2"
        torch.export.save(ep, pt2_path)
        size = pt2_path.stat().st_size
        loaded = torch.export.load(pt2_path)
        with torch.inference_mode():
            for batch in (1, 3, 17):
                xb = x[:1].repeat(batch, 1)
                out = loaded.module()(xb)
                torch.testing.assert_close(out, model(xb), atol=1e-6, rtol=1e-5)
                assert out.is_inference() and not out.requires_grad
    print(f"compile_export: graphs=1 breaks=0 nodes={len(targets)} pt2_bytes={size} batches_ok=(1,3,17)")

def test_ddp_cpu_gloo_optional() -> None:
    if os.environ.get("FINAL_RUN_DDP") != "1":
        print("ddp: skipped (set FINAL_RUN_DDP=1 to run)")
        return
    run_ddp_check()

if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checks = [test_custom_op_contract, test_autocast_and_accumulation,
              test_checkpoint_resume_bitwise, test_compile_export_inference]
    for fn in checks:
        fn()
        print(f"PASS {fn.__name__}")
    if "--ddp" in sys.argv:
        run_ddp_check()
        print("PASS ddp_cpu_gloo")
    print(f"SELFCHECK PASSED ({len(checks)} checks)")
