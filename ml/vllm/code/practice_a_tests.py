"""练习 A 的 pytest：KVPlan / kv_ledger / padding_waste。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from practice_a_kv_calculator import (  # noqa: E402
    CPU_BLOCK_SIZE,
    GIB,
    OPT_125M_MHA_BYTES_PER_TOKEN,
    MemoryBudgetError,
    kv_ledger,
    padding_waste,
)

LOG_KWARGS = dict(
    num_layers=12,
    num_kv_heads=12,
    head_dim=64,
    kv_dtype="float16",
    block_size=CPU_BLOCK_SIZE,
    total_memory_gib=15.02,
    memory_utilization=0.4,
    consumed_gib=1.35,
    tokens_per_request=256,
)


def test_opt125m_fp16_mha_per_token_and_per_block() -> None:
    plan = kv_ledger(**LOG_KWARGS)
    assert plan.bytes_per_token == OPT_125M_MHA_BYTES_PER_TOKEN == 36_864
    assert plan.bytes_per_block == 128 * 36_864 == 4_718_592
    assert plan.bytes_per_block == 4_718_592


def test_vllm_log_baseline_135552_tokens_and_529_50x() -> None:
    plan = kv_ledger(**LOG_KWARGS)
    assert plan.budget_bytes == 5_001_489_416
    assert plan.leftover_bytes == 4_500_488
    assert plan.num_blocks == 1_059
    assert plan.allocated_token_slots == 135_552
    assert plan.blocks_per_request == 2
    assert plan.max_concurrency == pytest.approx(529.50)
    assert plan.useful_token_slots == 135_552
    assert plan.block_slack_slots == 0


def test_exact_log_footprint_uses_1059_blocks() -> None:
    exact_bytes = 1_059 * 4_718_592
    plan = kv_ledger(
        num_layers=12,
        num_kv_heads=12,
        head_dim=64,
        block_size=128,
        memory_bytes=exact_bytes,
        tokens_per_request=256,
    )
    assert plan.num_blocks == 1_059
    assert plan.leftover_bytes == 0
    assert plan.allocated_token_slots == 135_552


def test_gqa_four_kv_heads_cuts_bytes_and_raises_blocks() -> None:
    mha = kv_ledger(**LOG_KWARGS)
    gqa = kv_ledger(**{**LOG_KWARGS, "num_kv_heads": 4})
    assert gqa.bytes_per_token == 12_288
    assert gqa.bytes_per_token * 3 == mha.bytes_per_token
    assert gqa.num_blocks == 3_179
    assert gqa.allocated_token_slots == 406_912
    assert gqa.max_concurrency == pytest.approx(1_589.5)


def test_gqa_with_fp8_combines_both_savings() -> None:
    plan = kv_ledger(**{**LOG_KWARGS, "num_kv_heads": 4, "kv_dtype": "fp8"})
    assert plan.dtype_bytes == 1
    assert plan.bytes_per_token == 6_144
    assert plan.num_blocks == 6_359


def test_fp8_kv_dtype_is_one_byte() -> None:
    fp16 = kv_ledger(**LOG_KWARGS)
    fp8 = kv_ledger(**{**LOG_KWARGS, "kv_dtype": "fp8"})
    assert fp8.bytes_per_token == 18_432
    assert fp8.bytes_per_block == 2_359_296
    assert fp8.num_blocks == 2_119
    assert fp8.num_blocks > fp16.num_blocks
    assert fp8.max_concurrency == pytest.approx(1_059.5)


@pytest.mark.parametrize("alias", ["fp8", "FP8_E4M3", "float8_e4m3fn", "float8_e5m2"])
def test_fp8_aliases(alias: str) -> None:
    base = {
        k: v
        for k, v in LOG_KWARGS.items()
        if k not in ("total_memory_gib", "memory_utilization", "consumed_gib")
    }
    plan = kv_ledger(**{**base, "kv_dtype": alias, "memory_bytes": 4_718_592})
    assert plan.dtype_bytes == 1
    assert plan.bytes_per_token == 18_432


def test_non_divisible_request_length_rounds_up_to_two_blocks() -> None:
    plan = kv_ledger(**{**LOG_KWARGS, "tokens_per_request": 130})
    assert plan.blocks_per_request == 2
    assert plan.max_concurrency == pytest.approx(529.50)
    assert plan.allocated_token_slots == 135_552
    assert plan.useful_token_slots == 68_835
    assert plan.block_slack_slots == 66_717
    assert plan.block_slack_slots / plan.allocated_token_slots == pytest.approx(126 / 256)


def test_memory_budget_with_partial_remainder_floor_blocks() -> None:
    block_bytes = 4_718_592
    budget = block_bytes * 3 + block_bytes // 2
    plan = kv_ledger(
        num_layers=12,
        num_kv_heads=12,
        head_dim=64,
        memory_bytes=budget,
        block_size=128,
        tokens_per_request=256,
    )
    assert plan.num_blocks == 3
    assert plan.leftover_bytes == block_bytes // 2
    assert plan.max_concurrency == pytest.approx(1.5)


def test_insufficient_memory_for_one_request_raises() -> None:
    with pytest.raises(MemoryBudgetError, match="KV cache 空间不足"):
        kv_ledger(
            num_layers=12,
            num_kv_heads=12,
            head_dim=64,
            memory_gib=0.005,
            tokens_per_request=256,
        )


def test_non_positive_budget_raises() -> None:
    with pytest.raises(MemoryBudgetError, match="预算非正"):
        kv_ledger(
            num_layers=12,
            num_kv_heads=12,
            head_dim=64,
            total_memory_gib=15.02,
            memory_utilization=0.1,
            consumed_gib=2.0,
            tokens_per_request=256,
        )


def test_static_padding_and_block_fragmentation_report() -> None:
    report = padding_waste([16, 48, 112, 256])
    assert report.static_padded_slots == 1_024
    assert report.static_useful_slots == 432
    assert report.static_wasted_slots == 592
    assert report.static_waste_ratio == pytest.approx(592 / 1_024)
    assert report.static_padded_bytes == 1_024 * 36_864
    assert report.block_padded_slots == 640
    assert report.block_wasted_slots == 208
    assert report.block_waste_ratio == pytest.approx(208 / 640)


def test_padding_waste_for_non_divisible_block() -> None:
    report = padding_waste([130])
    assert report.static_wasted_slots == 0
    assert report.block_padded_slots == 256
    assert report.block_wasted_slots == 126
    assert report.block_waste_ratio == pytest.approx(126 / 256)


def test_padding_waste_accepts_numpy_array() -> None:
    report = padding_waste(np.array([64, 129, 129], dtype=np.int64), block_size=128)
    assert report.lengths == (64, 129, 129)
    assert report.static_padded_slots == 387
    assert report.static_wasted_slots == 65
    assert report.block_padded_slots == 128 + 256 + 256
    assert report.block_wasted_slots == 318


@pytest.mark.parametrize(
    "bad_kwargs, match",
    [
        ({"kv_dtype": "int8"}, "不支持的 KV dtype"),
        ({"block_size": 0}, "正整数"),
        ({"num_layers": 0}, "正整数"),
        ({"num_kv_heads": -1}, "正整数"),
        ({"head_dim": True}, "正整数"),
        ({"tokens_per_request": 0}, "正整数"),
        ({"memory_gib": 1.0, "memory_bytes": 1024}, "三者之一"),
        ({"memory_utilization": 1.5}, "memory_utilization"),
        ({"consumed_gib": -0.1}, "consumed_gib"),
    ],
)
def test_invalid_inputs_raise_value_error(bad_kwargs: dict, match: str) -> None:
    kwargs = {**LOG_KWARGS, **bad_kwargs}
    with pytest.raises(ValueError, match=match):
        kv_ledger(**kwargs)


def test_default_memory_source_required() -> None:
    kwargs = {**LOG_KWARGS}
    kwargs.pop("total_memory_gib")
    with pytest.raises(ValueError, match="三者之一"):
        kv_ledger(**kwargs)


def test_padding_waste_rejects_bad_lengths() -> None:
    with pytest.raises(ValueError, match="非空一维"):
        padding_waste([])
    with pytest.raises(ValueError, match="正整数"):
        padding_waste([0, 8])
    with pytest.raises(ValueError, match="整数序列"):
        padding_waste(np.array([1.5, 2.0]))


def test_memory_gib_rounded_display_can_overestimate_one_block() -> None:
    # 日志的 4.66 GiB 是四舍五入显示值；直接把 4.66 当精确预算会向上跨过
    # 一个 block 边界，得到 1060 blocks，而日志实际是 1059 blocks。
    rounded = kv_ledger(
        num_layers=12,
        num_kv_heads=12,
        head_dim=64,
        memory_gib=4.66,
        block_size=128,
        tokens_per_request=256,
    )
    exact_log = kv_ledger(**LOG_KWARGS)
    assert rounded.num_blocks == 1_060
    assert exact_log.num_blocks == 1_059
    assert rounded.num_blocks - exact_log.num_blocks == 1
    assert rounded.budget_bytes > 1_059 * 4_718_592
