"""pytest tests for 10_hybrid_budget.py.

运行（仓库根目录）：
  .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/10_hybrid_budget_tests.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


hybrid = _load("hybrid_budget", "10_hybrid_budget.py")


def _oracle_sw_blocks(length: int, window: int, block_size: int) -> int:
    """独立按块集合计算：跑过窗口起点所在块的全部块都仍被持有。"""
    if length == 0:
        return 0
    first_needed = max(0, length - (window - 1))
    first_block = first_needed // block_size
    last_block_exclusive = (length + block_size - 1) // block_size
    return last_block_exclusive - first_block


@pytest.mark.parametrize("length", [0, 1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 31, 64])
@pytest.mark.parametrize("window", [1, 2, 4, 6, 8, 16])
@pytest.mark.parametrize("block_size", [1, 2, 3, 4, 8])
def test_sw_blocks_matches_window_oracle(length, window, block_size):
    assert hybrid.sw_blocks(length, window, block_size) == _oracle_sw_blocks(
        length, window, block_size
    )


def test_sw_skipped_tokens_and_blocks():
    assert hybrid.sw_skipped_tokens(12, 6) == 7
    assert hybrid.sw_blocks(12, 6, 4) == 2
    assert hybrid.sw_blocks(4, 6, 4) == 1
    assert hybrid.sw_blocks(5, 6, 4) == 2
    assert hybrid.full_blocks(16, 4) == 4
    assert hybrid.sw_cache_hit_blocks(6, 4) == 2


def test_sw_admission_bound_matches_vllm_formula():
    assert hybrid.sw_max_admission_blocks(6, 4, 4, 64) == 4
    assert hybrid.sw_max_admission_blocks(6, 4, 0, 64) == 3
    assert hybrid.sw_max_admission_blocks(6, 4, 100, 8) == (8 + 3) // 4 + 1


def test_grouping_and_hybrid_budget():
    layer_configs = {}
    for i in range(3):
        name, cfg = hybrid.make_full_layer(f"full.{i}", block_size=4)
        layer_configs[name] = cfg
    for i in range(9):
        name, cfg = hybrid.make_sw_layer(f"sw.{i}", sliding_window=6, block_size=4)
        layer_configs[name] = cfg
    groups = hybrid._get_kv_cache_groups_uniform_page_size(layer_configs)
    assert len(groups) == 4
    assert [len(g.layer_names) for g in groups] == [3, 3, 3, 3]
    assert {g.page_size_bytes for g in groups} == {768}
    assert groups[0].manager_cls is hybrid.FullAttentionManager
    assert all(g.manager_cls is hybrid.SlidingWindowManager for g in groups[1:])

    plan = hybrid.blocks_per_group(layer_configs, 16, 6)
    assert sum(blocks for _, _, _, blocks in plan) == 10


def test_unify_page_size_divisible_and_padding():
    a = hybrid.KVCacheLayerConfig(
        hybrid.ManagerConfig(
            hybrid.FullAttentionManager, hybrid.FullAttentionManager.Params()
        ),
        hybrid.AttentionSpec(
            block_size=4, num_kv_heads=2, head_size=8, dtype=torch.float16
        ),
    )
    b = hybrid.KVCacheLayerConfig(
        hybrid.ManagerConfig(
            hybrid.FullAttentionManager, hybrid.FullAttentionManager.Params()
        ),
        hybrid.AttentionSpec(
            block_size=4, num_kv_heads=4, head_size=8, dtype=torch.float16
        ),
    )
    unified = hybrid.unify_kv_cache_spec_page_size({"a": a, "b": b})
    assert unified["a"].spec.block_size == 8
    assert unified["a"].spec.page_size_bytes == unified["b"].spec.page_size_bytes == 512

    c = hybrid.KVCacheLayerConfig(
        hybrid.ManagerConfig(
            hybrid.FullAttentionManager, hybrid.FullAttentionManager.Params()
        ),
        hybrid.AttentionSpec(
            block_size=2, num_kv_heads=3, head_size=8, dtype=torch.float16
        ),
    )
    padded = hybrid.unify_kv_cache_spec_page_size({"a": a, "c": c})
    assert padded["c"].spec.page_size_bytes == 256
    assert padded["c"].spec.page_size_padded == 256
    assert padded["c"].spec.block_size == 2


def test_mamba_spec_and_block_count():
    from vllm.v1.kv_cache_interface import MambaSpec

    spec = MambaSpec(block_size=4, shapes=((16,),), dtypes=(torch.float32,))
    assert spec.page_size_bytes == 64
    cfg = hybrid.ManagerConfig(hybrid.MambaManager, hybrid.MambaManager.Params())
    assert hybrid.MambaManager.max_allocated_blocks_per_request(cfg, 4, False, None) == 1
    cfg_pc = hybrid.ManagerConfig(
        hybrid.MambaManager, hybrid.MambaManager.Params(enable_prefix_caching=True)
    )
    assert hybrid.MambaManager.max_allocated_blocks_per_request(cfg_pc, 4, False, None) == 2


def test_mla_nondivisible_raises_real_error():
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    attn = hybrid.KVCacheLayerConfig(
        hybrid.ManagerConfig(
            hybrid.FullAttentionManager, hybrid.FullAttentionManager.Params()
        ),
        hybrid.AttentionSpec(
            block_size=2, num_kv_heads=3, head_size=8, dtype=torch.float16
        ),
    )
    mla = hybrid.KVCacheLayerConfig(
        hybrid.ManagerConfig(
            hybrid.FullAttentionManager, hybrid.FullAttentionManager.Params()
        ),
        MLAAttentionSpec(
            block_size=4, num_kv_heads=2, head_size=8, dtype=torch.float16
        ),
    )
    with pytest.raises(NotImplementedError, match="not divisible"):
        hybrid.unify_kv_cache_spec_page_size({"attn": attn, "mla": mla})


@pytest.mark.parametrize(
    "fn,args,match",
    [
        ("sw_blocks", (10, 0, 4), "sliding_window"),
        ("full_blocks", (10, 0), "divisor"),
        ("sw_max_admission_blocks", (6, 0, 4, 64), "positive"),
        ("sw_cache_hit_blocks", (6, 0), "positive"),
    ],
)
def test_invalid_inputs(fn, args, match):
    with pytest.raises(ValueError, match=match):
        getattr(hybrid, fn)(*args)
