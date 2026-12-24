"""pytest smoke tests for Ch 21-24 helper scripts (CPU only)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def load_module(filename: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, HERE / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


sampling = load_module("21_sampling_demo.py", "sampling_demo")
tp = load_module("22_tp_sim.py", "tp_sim")
quant = load_module("23_quant_demo.py", "quant_demo")
compile_demo = load_module("24_compile_demo.py", "compile_demo")


def test_sampling_greedy_and_filters():
    logits = sampling.SAMPLE_LOGITS
    _, greedy = sampling.process_logits(logits, sampling.Params(temperature=0.0))
    assert int(greedy.argmax()) == 0
    _, topk = sampling.process_logits(logits, sampling.Params(top_k=2))
    assert int((topk > 0).sum()) == 2
    _, topp = sampling.process_logits(logits, sampling.Params(top_p=0.75))
    assert int((topp > 0).sum()) >= 1
    assert torch.isclose(topp.sum(), torch.tensor(1.0))


def test_sampling_seed_repeatable():
    _, probs = sampling.process_logits(sampling.SAMPLE_LOGITS, sampling.Params(temperature=1.0))
    a = sampling.categorical_counts(probs, 2000, seed=7)
    b = sampling.categorical_counts(probs, 2000, seed=7)
    assert torch.equal(a, b)


def test_tp_mlp_matches_unsharded():
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(4, 32, generator=gen)
    w1 = torch.randn(64, 32, generator=gen) * 0.1
    b1 = torch.randn(64, generator=gen) * 0.01
    w2 = torch.randn(32, 64, generator=gen) * 0.1
    b2 = torch.randn(32, generator=gen) * 0.01
    ref = tp.unsharded_mlp(x, w1, b1, w2, b2)
    for world in (1, 2, 4):
        out = tp.tp_mlp(x, w1, b1, w2, b2, world)
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-4)


def test_tp_comm_volume_monotonic():
    rank1, total1 = tp.ring_allreduce_bytes(12_288, 1)
    rank2, total2 = tp.ring_allreduce_bytes(12_288, 2)
    rank8, total8 = tp.ring_allreduce_bytes(12_288, 8)
    assert (rank1, total1) == (0, 0)
    assert 0 < rank2 < rank8
    assert 0 < total2 < total8


def test_quant_per_token_reduces_outlier_damage():
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(8, 128, generator=gen) * 0.5
    x[2, 7] = 40.0
    q_tensor = quant.quantize_int8_per_tensor(x)
    q_token = quant.quantize_int8_per_row(x)
    mask = torch.ones(8, dtype=torch.bool)
    mask[2] = False
    err_tensor = (x[mask] - q_tensor[mask]).abs().mean().item()
    err_token = (x[mask] - q_token[mask]).abs().mean().item()
    assert err_token < err_tensor


def test_quant_storage_savings():
    sizes = quant.tensor_storage_bytes(256, 768)
    assert sizes["int8_per_channel"] < sizes["fp16"] * 0.51
    assert sizes["w4_group128"] < sizes["fp16"] / 3


def test_compile_explain_stable_vs_break():
    torch._dynamo.reset()
    x = torch.randn(4, 8)
    y = torch.randn(8, 6)
    good = compile_demo.quiet_explain(compile_demo.stable_block, x, y)
    torch._dynamo.reset()
    bad = compile_demo.quiet_explain(compile_demo.branch_block, torch.ones(4, 4))
    assert good.graph_count == 1 and good.graph_break_count == 0
    assert bad.graph_break_count >= 1
