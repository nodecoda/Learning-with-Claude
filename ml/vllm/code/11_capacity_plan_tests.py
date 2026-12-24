"""pytest tests for 11_capacity_plan.py.

运行（仓库根目录）：
  .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/11_capacity_plan_tests.py
"""

from __future__ import annotations

import importlib.util
import subprocess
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


cap = _load("capacity_plan", "11_capacity_plan.py")

# 第 2 节的真实字节预算：requested - consumed = 5,000,053,607 B
LOCAL_BUDGET = 5_000_053_607


def _plan(**overrides):
    params = {
        "explicit_kv_bytes": LOCAL_BUDGET,
        "block_size": 128,
        "bytes_per_token": 36_864,
        "max_model_len": 256,
    }
    params.update(overrides)
    return cap.plan_capacity(**params)


def test_cdiv_and_geometry():
    assert cap.cdiv(0, 4) == 0
    assert cap.cdiv(1, 4) == 1
    assert cap.cdiv(4, 4) == 1
    assert cap.cdiv(5, 4) == 2
    with pytest.raises(ValueError, match="divisor"):
        cap.cdiv(3, 0)
    with pytest.raises(ValueError, match="non-negative"):
        cap.cdiv(-1, 4)

    assert cap.kv_bytes_per_token(12, 12, 64, 2) == 36_864
    assert cap.kv_bytes_per_token(12, 6, 64, 2) == 18_432
    assert cap.kv_bytes_per_token(1, 1, 1, 1) == 2
    with pytest.raises(ValueError, match="positive"):
        cap.kv_bytes_per_token(0, 12, 64, 2)


def test_local_baseline_matches_135552_and_529_50x():
    p = cap.plan_capacity(
        total_bytes=16_130_134_016,
        utilization=0.4,
        consumed_bytes=1_452_000_000,
        block_size=128,
        bytes_per_token=36_864,
        max_model_len=256,
    )
    assert p.requested_bytes == 6_452_053_607
    assert p.kv_budget_bytes == 5_000_053_607
    assert p.bytes_per_block == 4_718_592
    assert p.num_blocks == 1059
    assert p.blocks_per_request == 2
    assert p.max_concurrency == 529.5
    assert p.kv_tokens == 135_552
    assert p.full_requests == 529
    assert p.full_request_tokens == 135_424
    assert p.leftover_bytes == 3_064_679
    assert p.slot_util_pct == pytest.approx(100.0)
    assert cap.format_gib(p.kv_budget_bytes) == "4.66"


def test_block_size_64_changes_block_rounding():
    p64 = _plan(block_size=64)
    assert p64.bytes_per_block == 2_359_296
    assert p64.num_blocks == 2119
    assert p64.blocks_per_request == 4
    assert p64.max_concurrency == 529.75
    assert p64.kv_tokens == 135_616
    assert p64.full_requests == 529
    assert p64.full_request_tokens == 135_424
    assert p64.leftover_bytes == 705_383

    # 把 128 口径的 token 容量直接除以 64 会得到 2118 块；真实字节预算能多切出 1 块。
    assert 135_552 // 64 == 2118
    p128 = _plan()
    assert p128.leftover_bytes > p64.bytes_per_block
    assert p64.num_blocks == p128.num_blocks * 2 + 1


@pytest.mark.parametrize(
    "max_len, concurrency, kv_tokens, full_tokens, slot_util",
    [
        (256, 529.5, 135_552, 135_424, 100.0),
        (200, 529.5, 105_900, 105_800, 78.125),
        (129, 529.5, 68_305, 68_241, 50.390625),
        (128, 1059.0, 135_552, 135_552, 100.0),
        (512, 264.75, 135_552, 135_168, 100.0),
    ],
)
def test_max_model_len_table(max_len, concurrency, kv_tokens, full_tokens, slot_util):
    p = _plan(max_model_len=max_len)
    assert p.blocks_per_request == cap.cdiv(max_len, 128)
    assert p.max_concurrency == concurrency
    assert p.kv_tokens == kv_tokens == int(p.max_concurrency * max_len)
    assert p.full_request_tokens == full_tokens
    assert p.slot_util_pct == pytest.approx(slot_util)


def test_explicit_budget_and_one_request_boundary():
    one_request = 2 * 128 * 36_864
    p = _plan(explicit_kv_bytes=one_request)
    assert p.num_blocks == 2
    assert p.blocks_per_request == 2
    assert p.max_concurrency == 1.0
    assert p.kv_tokens == 256
    assert p.leftover_bytes == 0

    with pytest.raises(ValueError, match="not enough KV cache for one request"):
        _plan(explicit_kv_bytes=one_request - 1)
    p_small = _plan(explicit_kv_bytes=one_request - 1, max_model_len=128, require_one_request=False)
    assert p_small.blocks_per_request == 1
    assert p_small.num_blocks == 1


def test_invalid_inputs_raise_before_allocation():
    with pytest.raises(ValueError, match="utilization"):
        _plan(utilization=0.0)
    with pytest.raises(ValueError, match="utilization"):
        _plan(utilization=1.01)
    with pytest.raises(ValueError, match="block_size"):
        _plan(block_size=0)
    with pytest.raises(ValueError, match="bytes_per_token"):
        _plan(bytes_per_token=0)
    with pytest.raises(ValueError, match="max_model_len"):
        _plan(max_model_len=0)
    with pytest.raises(ValueError, match="consumed_bytes"):
        _plan(consumed_bytes=-1)
    with pytest.raises(ValueError, match="explicit_kv_bytes"):
        _plan(explicit_kv_bytes=0)
    with pytest.raises(ValueError, match="total_bytes"):
        cap.plan_capacity(block_size=128)
    with pytest.raises(ValueError, match="non-positive"):
        cap.plan_capacity(total_bytes=1000, utilization=0.4, consumed_bytes=500)
    with pytest.raises(ValueError, match="budget"):
        _plan(explicit_kv_bytes=1_000_000, max_model_len=256)


def test_format_gib_matches_vllm_rounding():
    gib = 1 << 30
    assert cap.format_gib(5_000_053_607) == "4.66"
    assert cap.format_gib(6_452_053_607) == "6.01"
    assert cap.format_gib(1_452_000_000) == "1.35"
    assert cap.format_gib(gib) == "1.0"


def test_real_vllm_defaults_and_block_size_preference():
    from vllm.config import CacheConfig
    from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend

    assert CacheConfig().block_size == 64
    assert CacheConfig().resolved_gpu_memory_utilization == 0.92
    assert CPUAttentionBackend.get_preferred_block_size(128) == 128
    assert CPUAttentionBackend.get_supported_kernel_block_sizes()[0].base == 32
    expected_fp8 = torch.cpu._is_amx_tile_supported() or torch.cpu._is_avx512_supported()
    assert CPUAttentionBackend.supports_kv_cache_dtype("fp8") is expected_fp8
    assert CPUAttentionBackend.supports_kv_cache_dtype("auto") is True


def test_real_vllm_capacity_functions_match_plan():
    mc = cap.load_opt_model_config()
    bytes_per_token, spec = cap.section_geometry(mc)
    assert bytes_per_token == 36_864
    assert spec.page_size_bytes == 393_216

    from vllm.config import CacheConfig, VllmConfig
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
    from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheLayerConfig,
        ManagerConfig,
    )

    cache_config = CacheConfig(block_size=128, gpu_memory_utilization=0.4)
    cache_config.kv_cache_layout = "LBHNC"
    vc = VllmConfig(model_config=mc, cache_config=cache_config)
    layer_configs = {
        f"layer.{i}": KVCacheLayerConfig(
            manager_config=ManagerConfig(
                FullAttentionManager, FullAttentionManager.Params()
            ),
            spec=spec,
        )
        for i in range(12)
    }
    groups = get_kv_cache_groups(vc, layer_configs)
    kvc = KVCacheConfig(num_blocks=1059, kv_cache_tensors=[], kv_cache_groups=groups)
    assert get_kv_cache_capacity(vc, kvc) == (135_552, 529.5)


def test_calc_cli_path_uses_real_argument_parser():
    cmd = [
        sys.executable,
        str(HERE / "11_capacity_plan.py"),
        "--calc",
        "--total-gib",
        "15",
        "--util",
        "0.4",
        "--consumed-gib",
        "1.35",
        "--block-size",
        "64",
        "--max-model-len",
        "256",
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "total=15.0 GiB util=0.4 requested=6.0 GiB consumed=1.35 GiB kv_budget=4.65 GiB" in proc.stdout
    assert "block_size=64 bytes/token=36864 bytes/block=2359296 num_blocks=2116" in proc.stdout
    assert "concurrency=529.00x kv_tokens=135424 full_requests=529" in proc.stdout
