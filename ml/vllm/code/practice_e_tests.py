"""练习 E 的 pytest：规则解析、单行掩码、批处理 processor 与可选真引擎 smoke。

运行：
  .scratch/vllm-env/bin/python -m pytest ml/vllm/code/practice_e_tests.py -q

需要额外跑真实 opt-125m 引擎 smoke 时：
  RUN_VLLM_ENGINE_SMOKE=1 LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
  TRITON_DEFAULT_BACKEND=cpu \
    .scratch/vllm-env/bin/python -m pytest ml/vllm/code/practice_e_tests.py -q
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


practice = _load("practice_e_logits_processor", "practice_e_logits_processor.py")

from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.worker.gpu.sample.logits_processor.interface import (  # noqa: E402
    LogitsContext,
)


@dataclass
class FakePromptLen:
    gpu: torch.Tensor
    np: np.ndarray


@dataclass
class FakeReqStates:
    device: torch.device
    max_num_reqs: int
    vocab_size: int
    prompt_len: FakePromptLen


def _make_processor(
    *, max_num_reqs: int = 3, vocab_size: int = 8
) -> tuple[object, FakeReqStates]:
    prompt_len = torch.zeros(max_num_reqs, dtype=torch.int32)
    prompt_len_np = prompt_len.numpy()
    req_states = FakeReqStates(
        device=torch.device("cpu"),
        max_num_reqs=max_num_reqs,
        vocab_size=vocab_size,
        prompt_len=FakePromptLen(gpu=prompt_len, np=prompt_len_np),
    )
    proc = practice.TokenRuleLogitsProcessor(None, req_states)
    return proc, req_states


def _make_context(
    expanded_idx_mapping: list[int],
    positions: list[int],
    idx_mapping: list[int] | None = None,
) -> LogitsContext:
    rows = len(expanded_idx_mapping)
    if idx_mapping is None:
        idx_mapping = sorted(set(expanded_idx_mapping))
    return LogitsContext(
        expanded_idx_mapping=torch.tensor(expanded_idx_mapping, dtype=torch.int64),
        idx_mapping=torch.tensor(idx_mapping, dtype=torch.int64),
        idx_mapping_np=np.asarray(idx_mapping, dtype=np.int32),
        expanded_local_pos=torch.zeros(rows, dtype=torch.int64),
        input_ids=torch.zeros(rows, dtype=torch.int64),
        pos=torch.tensor(positions, dtype=torch.int64),
        seq_lens_upper_bound_np=np.asarray(positions) + 1,
    )


def test_rule_from_empty_and_unknown_extra_args() -> None:
    assert practice.rule_from_extra_args(None) == practice.TokenRule()
    assert practice.rule_from_extra_args({}) == practice.TokenRule()
    assert practice.rule_from_extra_args({"other_processor": [1, 2]}) == practice.TokenRule()
    assert not practice.TokenRule().active


def test_rule_parses_dedupes_bans_and_preserves_prefix_order() -> None:
    rule = practice.rule_from_extra_args(
        {
            "banned_token_ids": [3, 3, 1],
            "required_prefix": [5, 5, 2],
        },
        vocab_size=8,
    )
    assert rule.banned_token_ids == (3, 1)
    assert rule.required_prefix == (5, 5, 2)
    assert rule.active


def test_rule_rejects_conflict_and_out_of_range() -> None:
    with pytest.raises(ValueError, match="冲突"):
        practice.rule_from_extra_args(
            {"banned_token_ids": [2], "required_prefix": [1, 2]}, vocab_size=8
        )
    with pytest.raises(ValueError, match="超出词表"):
        practice.rule_from_extra_args({"banned_token_ids": [8]}, vocab_size=8)
    with pytest.raises(ValueError, match="超出词表"):
        practice.rule_from_extra_args({"required_prefix": [9]}, vocab_size=8)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ("344", "必须是整数列表"),
        ([True], "必须是整数"),
        ([1.5], "必须是整数"),
        ([-1], "不能为负数"),
        (list(range(9)), "最多"),
    ],
)
def test_rule_rejects_bad_types_and_too_many(value, match) -> None:
    with pytest.raises(ValueError, match=match):
        practice.rule_from_extra_args({"banned_token_ids": value}, vocab_size=8)


def test_rule_rejects_non_dict_extra_args() -> None:
    with pytest.raises(ValueError, match="dict"):
        practice.rule_from_extra_args([("banned_token_ids", [1])])


def test_required_token_at_positions() -> None:
    prefix = (4, 5, 6)
    assert practice.required_token_at(prefix, -1) is None
    assert practice.required_token_at(prefix, 0) == 4
    assert practice.required_token_at(prefix, 2) == 6
    assert practice.required_token_at(prefix, 3) is None


def test_mask_logits_row_ban_changes_argmax_and_zeroes_probs() -> None:
    row = torch.tensor([2.0, 1.0, 0.5, 0.0, -0.5, -1.0])
    masked = practice.mask_logits_row(row, banned_token_ids=(0, 2))
    probs = torch.softmax(masked, dim=-1)
    assert int(masked.argmax()) == 1
    assert float(probs[0]) == 0.0
    assert float(probs[2]) == 0.0
    assert torch.isfinite(probs).all()


def test_mask_logits_row_required_token_keeps_original_value() -> None:
    row = torch.tensor([2.0, 1.0, 0.5, 0.0, -0.5, -1.0])
    masked = practice.mask_logits_row(row, required_token=4)
    assert int(masked.argmax()) == 4
    assert float(masked[4]) == float(row[4])
    assert bool(torch.isneginf(masked[[0, 1, 2, 3, 5]]).all())


def test_mask_logits_row_required_token_does_not_reinflate_grammar_mask() -> None:
    row = torch.tensor([2.0, 1.0, 0.5, 0.0, float("-inf"), -1.0])
    with pytest.raises(ValueError, match="all tokens in a row are masked"):
        practice.mask_logits_row(row, required_token=4)


def test_mask_logits_row_all_banned_raises() -> None:
    row = torch.tensor([0.0, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="all tokens in a row are masked"):
        practice.mask_logits_row(row, banned_token_ids=(0, 1, 2, 3))


def test_mask_logits_row_bad_inputs() -> None:
    row = torch.tensor([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="一维"):
        practice.mask_logits_row(row.unsqueeze(0))
    with pytest.raises(ValueError, match="超出词表"):
        practice.mask_logits_row(row, banned_token_ids=(3,))
    with pytest.raises(ValueError, match="超出词表"):
        practice.mask_logits_row(row, required_token=-1)


def test_validate_params_accepts_valid_and_rejects_bad() -> None:
    good = SamplingParams(
        extra_args={"banned_token_ids": [344, 344], "required_prefix": [133, 38]}
    )
    practice.TokenRuleLogitsProcessor.validate_params(good)

    for extra_args, match in [
        ({"banned_token_ids": [344], "required_prefix": [344]}, "冲突"),
        ({"banned_token_ids": [practice.OPT125M_VOCAB_SIZE]}, "超出词表"),
        ({"banned_token_ids": "344"}, "必须是整数列表"),
        ({"required_prefix": [True]}, "必须是整数"),
    ]:
        sp = SamplingParams(extra_args=extra_args)
        with pytest.raises(ValueError, match=match):
            practice.TokenRuleLogitsProcessor.validate_params(sp)


def test_processor_apply_batch_with_multi_row_request() -> None:
    proc, req_states = _make_processor(max_num_reqs=3, vocab_size=8)
    # slot 0: prompt_len=6, output_pos=0/1 -> 强制前缀 [4, 5]
    # slot 1: prompt_len=3, output_pos=0 -> 只禁选 1
    req_states.prompt_len.gpu.copy_(torch.tensor([6, 3, 4], dtype=torch.int32))
    req_states.prompt_len.np[:] = req_states.prompt_len.gpu.numpy()

    assert proc.add_request(
        0,
        SamplingParams(
            extra_args={
                "banned_token_ids": [2],
                "required_prefix": [4, 5],
            }
        ),
    )
    assert proc.add_request(
        1, SamplingParams(extra_args={"banned_token_ids": [1]})
    )
    assert not proc.add_request(2, SamplingParams())
    proc.apply_staged_writes()

    ctx = _make_context(
        expanded_idx_mapping=[0, 0, 1],
        positions=[5, 6, 2],
        idx_mapping=[0, 1],
    )
    base = torch.arange(8, dtype=torch.float32) * 0.1
    logits = base.repeat(3, 1).clone()
    out = proc.apply(logits, ctx)

    # row 0: 只能选 4；row 1: 只能选 5
    assert int(out[0].argmax()) == 4
    assert float(out[0, 4]) == pytest.approx(0.4)
    assert bool(torch.isneginf(out[0, [0, 1, 2, 3, 5, 6, 7]]).all())
    assert int(out[1].argmax()) == 5
    assert float(out[1, 5]) == pytest.approx(0.5)
    assert bool(torch.isneginf(out[1, [0, 1, 2, 3, 4, 6, 7]]).all())

    # row 2: 只禁 1，其余 logits 保持原值
    assert bool(torch.isneginf(out[2, 1]))
    assert torch.equal(out[2, [0, 2, 3, 4, 5, 6, 7]], base[[0, 2, 3, 4, 5, 6, 7]])


def test_processor_slot_reuse_clears_previous_state() -> None:
    proc, req_states = _make_processor(max_num_reqs=2, vocab_size=8)
    req_states.prompt_len.gpu.fill_(4)
    req_states.prompt_len.np[:] = 4

    proc.add_request(
        0,
        SamplingParams(
            extra_args={
                "banned_token_ids": [1],
                "required_prefix": [3],
            }
        ),
    )
    proc.apply_staged_writes()
    ctx = _make_context([0], [3])
    base = torch.arange(8, dtype=torch.float32) * 0.1
    first = proc.apply(base.clone().unsqueeze(0), ctx)
    assert int(first.argmax()) == 3

    # 同一个槽位换成一个没有任何规则的新请求。
    assert not proc.add_request(0, SamplingParams())
    proc.apply_staged_writes()
    second = proc.apply(base.clone().unsqueeze(0), ctx)
    assert torch.equal(second.squeeze(0), base)


def test_processor_untouched_rows_stay_unchanged() -> None:
    proc, req_states = _make_processor(max_num_reqs=2, vocab_size=8)
    req_states.prompt_len.gpu.fill_(4)
    req_states.prompt_len.np[:] = 4
    proc.add_request(0, SamplingParams(extra_args={"banned_token_ids": [0]}))
    proc.add_request(1, SamplingParams())
    proc.apply_staged_writes()

    ctx = _make_context([0, 1], [3, 3], idx_mapping=[0, 1])
    base = torch.arange(8, dtype=torch.float32) * 0.1
    logits = base.repeat(2, 1).clone()
    out = proc.apply(logits, ctx)
    assert bool(torch.isneginf(out[0, 0]))
    assert torch.equal(out[1], base)


def test_processor_raises_on_all_masked_rows() -> None:
    proc, req_states = _make_processor(max_num_reqs=1, vocab_size=4)
    req_states.prompt_len.gpu.fill_(2)
    req_states.prompt_len.np[:] = 2
    proc.add_request(
        0, SamplingParams(extra_args={"banned_token_ids": [0, 1, 2, 3]})
    )
    proc.apply_staged_writes()

    ctx = _make_context([0], [1])
    logits = torch.zeros((1, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="all tokens in a row are masked"):
        proc.apply(logits, ctx)


def test_processor_does_not_reinflate_grammar_masked_target() -> None:
    proc, req_states = _make_processor(max_num_reqs=1, vocab_size=4)
    req_states.prompt_len.gpu.fill_(2)
    req_states.prompt_len.np[:] = 2
    proc.add_request(0, SamplingParams(extra_args={"required_prefix": [2]}))
    proc.apply_staged_writes()

    ctx = _make_context([0], [1])
    logits = torch.tensor([[0.0, 1.0, float("-inf"), 2.0]])
    with pytest.raises(ValueError, match="all tokens in a row are masked"):
        proc.apply(logits, ctx)


def test_processor_skips_negative_output_pos_during_chunked_prefill() -> None:
    proc, req_states = _make_processor(max_num_reqs=1, vocab_size=4)
    req_states.prompt_len.gpu.fill_(10)
    req_states.prompt_len.np[:] = 10
    proc.add_request(0, SamplingParams(extra_args={"required_prefix": [2]}))
    proc.apply_staged_writes()

    # 还在 prefill 中间：pos=1 -> output_pos = 1 - 10 + 1 = -8，不应强加前缀。
    ctx = _make_context([0], [1])
    logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    out = proc.apply(logits, ctx)
    assert torch.equal(out, logits)


@pytest.mark.skipif(
    os.environ.get("RUN_VLLM_ENGINE_SMOKE") != "1",
    reason="设置 RUN_VLLM_ENGINE_SMOKE=1 才加载真实 opt-125m CPU 引擎",
)
def test_real_engine_smoke() -> None:
    result = practice.run_engine_smoke()
    assert result.baseline_ids[0] == 344
    assert 344 not in result.banned_ids
    assert result.prefix_ids[:2] == (133, 38)
