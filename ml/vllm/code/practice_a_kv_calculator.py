"""练习 A 参考实现：KVPlan / kv_ledger 与 padding 浪费计算（仅 Python + numpy）。

运行：
  .scratch/vllm-env/bin/python ml/vllm/code/practice_a_kv_calculator.py
  .scratch/vllm-env/bin/python -m pytest ml/vllm/code/practice_a_tests.py -q
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

GIB = 1 << 30
MIB = 1 << 20

KV_DTYPE_BYTES: dict[str, int] = {
    "float16": 2, "fp16": 2, "half": 2,
    "bfloat16": 2, "bf16": 2,
    "float32": 4, "fp32": 4, "float": 4,
    "fp8": 1, "fp8_e4m3": 1, "float8_e4m3fn": 1,
    "fp8_e5m2": 1, "float8_e5m2": 1,
}

# Ch 00 基线日志事实（vLLM 0.35.0+cpu, opt-125m, max_model_len=256）
VLLM_LOG_TOKENS = 135_552
VLLM_LOG_CONCURRENCY = 529.50
CPU_BLOCK_SIZE = 128
OPT_125M_MHA_BYTES_PER_TOKEN = 36_864


class MemoryBudgetError(ValueError):
    """KV cache 预算无法容纳至少一条请求。"""


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} 必须是正整数，收到 {value!r}")
    return value


def cdiv(a: int, b: int) -> int:
    if b <= 0 or a < 0:
        raise ValueError(f"非法除法：a={a}, b={b}")
    return (a + b - 1) // b if a else 0


def normalize_kv_dtype(kv_dtype: str) -> tuple[str, int]:
    if not isinstance(kv_dtype, str):
        raise ValueError(f"kv_dtype 必须是字符串，收到 {kv_dtype!r}")
    key = kv_dtype.strip().lower()
    if key not in KV_DTYPE_BYTES:
        raise ValueError(f"不支持的 KV dtype {kv_dtype!r}；可选：{sorted(KV_DTYPE_BYTES)}")
    return key, KV_DTYPE_BYTES[key]


@dataclass(frozen=True)
class KVPlan:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype: str
    dtype_bytes: int
    block_size: int
    budget_bytes: int
    bytes_per_token: int
    bytes_per_block: int
    num_blocks: int
    leftover_bytes: int
    tokens_per_request: int
    blocks_per_request: int
    max_concurrency: float
    allocated_token_slots: int
    useful_token_slots: int
    block_slack_slots: int


@dataclass(frozen=True)
class PaddingReport:
    lengths: tuple[int, ...]
    block_size: int
    bytes_per_token: int
    static_padded_slots: int
    static_useful_slots: int
    static_wasted_slots: int
    static_waste_ratio: float
    static_padded_bytes: int
    block_padded_slots: int
    block_wasted_slots: int
    block_waste_ratio: float
    block_padded_bytes: int


def _resolve_budget_bytes(
    *,
    memory_bytes: int | None,
    memory_gib: float | None,
    total_memory_gib: float | None,
    memory_utilization: float,
    consumed_gib: float,
) -> int:
    if sum(x is not None for x in (memory_bytes, memory_gib, total_memory_gib)) != 1:
        raise ValueError("必须且只能提供 memory_bytes、memory_gib、total_memory_gib 三者之一")
    if not math.isfinite(memory_utilization) or not (0 < memory_utilization <= 1):
        raise ValueError(f"memory_utilization 必须在 (0, 1]，收到 {memory_utilization!r}")
    if not math.isfinite(consumed_gib) or consumed_gib < 0:
        raise ValueError(f"consumed_gib 必须是非负有限数，收到 {consumed_gib!r}")
    if total_memory_gib is None and consumed_gib:
        raise ValueError("consumed_gib 只在提供 total_memory_gib 时有效")

    if memory_bytes is not None:
        budget = _positive_int("memory_bytes", memory_bytes)
    elif memory_gib is not None:
        if not math.isfinite(memory_gib) or memory_gib <= 0:
            raise ValueError(f"memory_gib 必须是正有限数，收到 {memory_gib!r}")
        budget = math.floor(memory_gib * GIB)
    else:
        assert total_memory_gib is not None
        if not math.isfinite(total_memory_gib) or total_memory_gib <= 0:
            raise ValueError(f"total_memory_gib 必须是正有限数，收到 {total_memory_gib!r}")
        budget = (
            math.ceil(total_memory_gib * memory_utilization * GIB)
            - math.ceil(consumed_gib * GIB)
        )
    if budget <= 0:
        raise MemoryBudgetError(f"KV cache 预算非正：{budget} B")
    return budget


def kv_ledger(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: str = "float16",
    block_size: int = CPU_BLOCK_SIZE,
    memory_bytes: int | None = None,
    memory_gib: float | None = None,
    total_memory_gib: float | None = None,
    memory_utilization: float = 1.0,
    consumed_gib: float = 0.0,
    tokens_per_request: int = 256,
) -> KVPlan:
    """计算 KV cache 账本；内存预算在 memory_bytes / memory_gib /
    total_memory_gib 三者中选一提供。tokens_per_request 为平均
    prompt + output 长度，按 block 向上取整分配。
    """
    layers = _positive_int("num_layers", num_layers)
    kv_heads = _positive_int("num_kv_heads", num_kv_heads)
    head = _positive_int("head_dim", head_dim)
    block = _positive_int("block_size", block_size)
    avg_tokens = _positive_int("tokens_per_request", tokens_per_request)
    dtype_name, dtype_bytes = normalize_kv_dtype(kv_dtype)
    budget_bytes = _resolve_budget_bytes(
        memory_bytes=memory_bytes,
        memory_gib=memory_gib,
        total_memory_gib=total_memory_gib,
        memory_utilization=memory_utilization,
        consumed_gib=consumed_gib,
    )

    bytes_per_token = 2 * layers * kv_heads * head * dtype_bytes
    bytes_per_block = block * bytes_per_token
    num_blocks = budget_bytes // bytes_per_block
    leftover_bytes = budget_bytes - num_blocks * bytes_per_block
    blocks_per_request = cdiv(avg_tokens, block)
    if num_blocks < blocks_per_request:
        needed = blocks_per_request * bytes_per_block
        raise MemoryBudgetError(
            f"KV cache 空间不足：一条请求需要 {blocks_per_request} blocks "
            f"({needed:,} B)，当前预算 {budget_bytes:,} B 只能容纳 {num_blocks} blocks"
        )

    max_concurrency = num_blocks / blocks_per_request
    allocated = num_blocks * block
    useful = (num_blocks * avg_tokens) // blocks_per_request
    return KVPlan(
        num_layers=layers,
        num_kv_heads=kv_heads,
        head_dim=head,
        kv_dtype=dtype_name,
        dtype_bytes=dtype_bytes,
        block_size=block,
        budget_bytes=budget_bytes,
        bytes_per_token=bytes_per_token,
        bytes_per_block=bytes_per_block,
        num_blocks=num_blocks,
        leftover_bytes=leftover_bytes,
        tokens_per_request=avg_tokens,
        blocks_per_request=blocks_per_request,
        max_concurrency=max_concurrency,
        allocated_token_slots=allocated,
        useful_token_slots=useful,
        block_slack_slots=allocated - useful,
    )


def padding_waste(
    lengths: Sequence[int] | np.ndarray,
    *,
    block_size: int = CPU_BLOCK_SIZE,
    bytes_per_token: int = OPT_125M_MHA_BYTES_PER_TOKEN,
) -> PaddingReport:
    """比较静态 batch padding（补齐到最长）与 block 内部碎片。"""
    block = _positive_int("block_size", block_size)
    token_bytes = _positive_int("bytes_per_token", bytes_per_token)
    arr = np.asarray(lengths)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("lengths 必须是非空一维序列")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"lengths 必须是整数序列，收到 dtype={arr.dtype}")
    vals = tuple(int(x) for x in arr.tolist())
    if any(x <= 0 for x in vals):
        raise ValueError(f"lengths 中每个长度都必须为正整数，收到 {vals}")

    static_padded = len(vals) * max(vals)
    useful = sum(vals)
    block_padded = sum(cdiv(x, block) * block for x in vals)
    return PaddingReport(
        lengths=vals,
        block_size=block,
        bytes_per_token=token_bytes,
        static_padded_slots=static_padded,
        static_useful_slots=useful,
        static_wasted_slots=static_padded - useful,
        static_waste_ratio=(static_padded - useful) / static_padded,
        static_padded_bytes=static_padded * token_bytes,
        block_padded_slots=block_padded,
        block_wasted_slots=block_padded - useful,
        block_waste_ratio=(block_padded - useful) / block_padded,
        block_padded_bytes=block_padded * token_bytes,
    )


def main() -> None:
    base = dict(
        num_layers=12, head_dim=64, kv_dtype="float16", block_size=128,
        total_memory_gib=15.02, memory_utilization=0.4, consumed_gib=1.35,
        tokens_per_request=256,
    )
    baseline = kv_ledger(num_kv_heads=12, **base)
    print("-- baseline (match Ch 00) --")
    for key in (
        "bytes_per_token", "bytes_per_block", "budget_bytes", "num_blocks",
        "leftover_bytes", "blocks_per_request", "max_concurrency",
        "allocated_token_slots", "useful_token_slots", "block_slack_slots",
    ):
        print(f"{key}={getattr(baseline, key)}")
    print(f"log_tokens={VLLM_LOG_TOKENS} log_concurrency={VLLM_LOG_CONCURRENCY:.2f}x")

    gqa = kv_ledger(num_kv_heads=4, **base)
    fp8 = kv_ledger(num_kv_heads=12, **{**base, "kv_dtype": "fp8"})
    non_div = kv_ledger(num_kv_heads=12, **{**base, "tokens_per_request": 130})
    print("-- GQA / FP8 / non-divisible 130 --")
    print("gqa:", gqa.bytes_per_token, gqa.num_blocks, f"{gqa.max_concurrency:.2f}x")
    print("fp8:", fp8.bytes_per_token, fp8.num_blocks, f"{fp8.max_concurrency:.2f}x")
    print(
        "non_div:", non_div.blocks_per_request, f"{non_div.max_concurrency:.2f}x",
        non_div.allocated_token_slots, non_div.useful_token_slots, non_div.block_slack_slots,
    )

    static = padding_waste([16, 48, 112, 256])
    frag = padding_waste([130])
    print("-- padding --")
    print(
        "static:", static.static_padded_slots, static.static_useful_slots,
        static.static_wasted_slots, f"{static.static_waste_ratio:.1%}",
        static.block_padded_slots, static.block_wasted_slots,
        f"{static.block_waste_ratio:.1%}",
    )
    print("frag[130]:", frag.block_padded_slots, frag.block_wasted_slots,
          f"{frag.block_waste_ratio:.1%}")

    print("-- expected error --")
    try:
        kv_ledger(
            num_layers=12, num_kv_heads=12, head_dim=64,
            memory_gib=0.005, tokens_per_request=256,
        )
    except MemoryBudgetError as exc:
        print(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
