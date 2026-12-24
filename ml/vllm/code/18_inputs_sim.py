"""Ch 18: 把两个请求拼成一个 ModelRunner 输入 batch 的最小模拟。

运行：
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
  TRITON_DEFAULT_BACKEND=cpu \
  .scratch/vllm-env/bin/python ml/vllm/code/18_inputs_sim.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.cpu.model_runner import CPUModelRunner
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

BLOCK_SIZE = 64          # CacheConfig.DEFAULT_BLOCK_SIZE (vllm/config/cache.py:185)
MAX_MODEL_LEN = 256      # 示例上限；opt-125m 的 max_model_len 也取 256
MAX_NUM_REQS = 4         # 示例 graph padding 后的请求槽位
MAX_NUM_TOKENS = 256     # 示例 batch token 上限
TOKEN_PAD_ALIGN = 16     # 示例按 16 token 向上取整，演示 graph padding


@dataclass(frozen=True)
class RequestPlan:
    req_id: str
    scheduled_token_ids: tuple[int, ...]
    num_computed_tokens: int
    block_ids: tuple[int, ...]


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def simulate_batch(
    requests: list[RequestPlan],
    *,
    block_size: int = BLOCK_SIZE,
    max_model_len: int = MAX_MODEL_LEN,
    max_num_reqs: int = MAX_NUM_REQS,
    max_num_tokens: int = MAX_NUM_TOKENS,
    graph_token_align: int = TOKEN_PAD_ALIGN,
) -> dict[str, object]:
    """Assemble unpadded and graph-padded views of one step.

    核心公式与 vLLM 0.35.0 的 GPU worker 保持一致：
      query_start_loc = cumsum(num_scheduled_tokens)
      seq_len         = num_computed_tokens + query_len
      slot            = block_table[pos // block_size] * block_size + pos % block_size
    填充 token 的 slot 使用 PAD_SLOT_ID，而不是一个可被误读成合法地址的 0。
    """
    if not requests:
        raise ValueError("batch must contain at least one request")
    if len(requests) > max_num_reqs:
        raise ValueError(
            f"too many requests: {len(requests)} > max_num_reqs={max_num_reqs}"
        )

    table_width = ceil_div(max_model_len, block_size)
    input_ids: list[int] = []
    positions: list[int] = []
    slot_mapping: list[int] = []
    seq_lens: list[int] = []
    query_start_loc = [0]
    block_table: list[list[int]] = []

    for req in requests:
        query_len = len(req.scheduled_token_ids)
        if query_len <= 0:
            raise ValueError(f"request {req.req_id} has no scheduled tokens")
        if req.num_computed_tokens < 0:
            raise ValueError(f"request {req.req_id} has negative computed tokens")
        total_len = req.num_computed_tokens + query_len
        if total_len > max_model_len:
            raise ValueError(
                f"request {req.req_id} length {total_len} exceeds "
                f"max_model_len={max_model_len}"
            )
        needed_blocks = ceil_div(total_len, block_size)
        if len(req.block_ids) < needed_blocks:
            raise ValueError(
                f"request {req.req_id} needs {needed_blocks} blocks "
                f"(num_computed={req.num_computed_tokens} + query_len={query_len} "
                f"over block_size={block_size}), got {len(req.block_ids)}"
            )

        for offset in range(query_len):
            pos = req.num_computed_tokens + offset
            block_index = pos // block_size
            block_offset = pos % block_size
            physical_block = req.block_ids[block_index]
            slot = physical_block * block_size + block_offset
            input_ids.append(req.scheduled_token_ids[offset])
            positions.append(pos)
            slot_mapping.append(slot)

        seq_lens.append(total_len)
        query_start_loc.append(query_start_loc[-1] + query_len)
        row = list(req.block_ids[:needed_blocks])
        row.extend([0] * (table_width - len(row)))  # 0 是 null block id
        block_table.append(row)

    num_tokens = len(input_ids)
    if num_tokens > max_num_tokens:
        raise ValueError(
            f"batch has {num_tokens} tokens > max_num_tokens={max_num_tokens}"
        )

    padded_num_reqs = max(len(requests), min(max_num_reqs, len(requests) + 2))
    padded_num_tokens = ceil_div(num_tokens, graph_token_align) * graph_token_align

    query_start_loc_padded = query_start_loc + [num_tokens] * (
        padded_num_reqs - len(requests)
    )
    seq_lens_padded = seq_lens + [0] * (padded_num_reqs - len(requests))
    block_table_padded = block_table + [
        [0] * table_width for _ in range(padded_num_reqs - len(requests))
    ]
    input_ids_padded = input_ids + [0] * (padded_num_tokens - num_tokens)
    positions_padded = positions + [0] * (padded_num_tokens - num_tokens)
    slot_mapping_padded = slot_mapping + [PAD_SLOT_ID] * (
        padded_num_tokens - num_tokens
    )

    common_attn_metadata = CommonAttentionMetadata(
        query_start_loc=torch.tensor(query_start_loc_padded, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor(query_start_loc_padded, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens_padded, dtype=torch.int32),
        num_reqs=padded_num_reqs,
        num_actual_tokens=padded_num_tokens,
        max_query_len=max(len(r.scheduled_token_ids) for r in requests),
        max_seq_len=max(seq_lens),
        block_table_tensor=torch.tensor(block_table_padded, dtype=torch.int32),
        slot_mapping=torch.tensor(slot_mapping_padded, dtype=torch.int64),
    )

    return {
        "num_tokens": num_tokens,
        "padded_num_tokens": padded_num_tokens,
        "input_ids": input_ids,
        "positions": positions,
        "slot_mapping": slot_mapping,
        "query_start_loc": query_start_loc,
        "seq_lens": seq_lens,
        "block_table": block_table,
        "padded_input_ids": input_ids_padded,
        "padded_positions": positions_padded,
        "padded_slot_mapping": slot_mapping_padded,
        "padded_query_start_loc": query_start_loc_padded,
        "padded_seq_lens": seq_lens_padded,
        "padded_block_table": block_table_padded,
        "common_attn_metadata": common_attn_metadata,
    }


def main() -> None:
    print("== environment ==")
    print(f"vllm: {__import__('vllm').__version__}")
    print(f"platform: {type(current_platform).__name__} device_type={current_platform.device_type}")
    print(f"arch: {current_platform.get_cpu_architecture().name}")
    print(f"HAS_TRITON: {HAS_TRITON}")
    print(f"uses_standalone_cpu_model_runner: {current_platform.uses_standalone_cpu_model_runner()}")
    print(f"CPUModelRunner subclasses GPUModelRunner: {issubclass(CPUModelRunner, GPUModelRunner)}")

    print("\n== two-request batch ==")
    requests = [
        RequestPlan(
            req_id="req-A",
            scheduled_token_ids=tuple(1000 + i for i in range(70)),
            num_computed_tokens=0,
            block_ids=(5, 8),
        ),
        RequestPlan(
            req_id="req-B",
            scheduled_token_ids=tuple(2000 + i for i in range(5)),
            num_computed_tokens=0,
            block_ids=(3,),
        ),
    ]
    out = simulate_batch(requests)

    print(f"num_tokens={out['num_tokens']} padded_num_tokens={out['padded_num_tokens']}")
    print(f"input_ids[:6]={out['input_ids'][:6]}")
    print(f"positions[:6]={out['positions'][:6]}")
    print(f"seq_lens={out['seq_lens']}")
    print(f"query_start_loc={out['query_start_loc']}")
    print(f"block_table={out['block_table']}")
    slots = out["slot_mapping"]
    print(f"slot_mapping[:4]={slots[:4]}")
    print(f"slot_mapping[62:70]={slots[62:70]}")
    print(f"slot_mapping[70:75]={slots[70:75]}")

    print("\n== graph-padded view ==")
    print(f"padded_seq_lens={out['padded_seq_lens']}")
    print(f"padded_query_start_loc={out['padded_query_start_loc']}")
    print(f"padded_block_table={out['padded_block_table']}")
    print(f"padded_input_ids[-5:]={out['padded_input_ids'][-5:]}")
    print(f"padded_positions[-5:]={out['padded_positions'][-5:]}")
    print(f"padded_slot_mapping[-5:]={out['padded_slot_mapping'][-5:]}")

    cam = out["common_attn_metadata"]
    assert isinstance(cam, CommonAttentionMetadata)
    print(
        "CommonAttentionMetadata: "
        f"num_reqs={cam.num_reqs} num_actual_tokens={cam.num_actual_tokens} "
        f"max_query_len={cam.max_query_len} max_seq_len={cam.max_seq_len} "
        f"block_table_shape={tuple(cam.block_table_tensor.shape)} "
        f"slot_mapping_shape={tuple(cam.slot_mapping.shape)}"
    )

    print("\n== failure example: insufficient block table ==")
    bad = RequestPlan(
        req_id="bad",
        scheduled_token_ids=tuple(range(9)),
        num_computed_tokens=60,
        block_ids=(7,),
    )
    try:
        simulate_batch([bad])
    except ValueError as exc:
        print(f"{type(exc).__name__}: {exc}")

    print("\n== failure example: duplicate/invalid request count ==")
    try:
        simulate_batch([requests[0]] * 5)
    except ValueError as exc:
        print(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
