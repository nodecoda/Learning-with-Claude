#!/usr/bin/env python3
"""vLLM 性能直觉计算器：KV 账本、decode 带宽上限、prefill 计算占比与旋钮。

所有带宽 / 算力数字都由参数指定，属于直觉模型输入，不是本机 benchmark。
默认参数对应 facebook/opt-125m（见 Ch 00/02）和本机 Ch 00 日志中的
4.66 GiB KV cache（135,552 tokens, block_size=128）。

用法（仓库根目录）：
    .scratch/vllm-env/bin/python ml/vllm/code/33_roofline_playground.py
    .scratch/vllm-env/bin/python ml/vllm/code/33_roofline_playground.py --bw-gbs 2000 --contexts 256 2048
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    hidden: int
    num_heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    max_pos: int
    pos_extra: int
    weight_dtype_bytes: int = 2  # FP16
    lm_head_tied: bool = True


OPT_125M = ModelSpec(
    name="facebook/opt-125m",
    layers=12,
    hidden=768,
    num_heads=12,
    kv_heads=12,
    head_dim=64,
    ffn=3072,
    vocab=50272,
    max_pos=2048,
    pos_extra=2,  # OPT 的 embed_positions 是 max_position_embeddings + 2
)


def opt_param_count(spec: ModelSpec) -> int:
    """按 OPT 结构推导参数量；不动权重，只做算术。"""
    embed = spec.vocab * spec.hidden
    pos = (spec.max_pos + spec.pos_extra) * spec.hidden
    attn = 4 * (spec.hidden * spec.hidden + spec.hidden)
    ffn = (spec.hidden * spec.ffn + spec.ffn) + (spec.ffn * spec.hidden + spec.hidden)
    norms = 4 * spec.hidden  # 每层 self_attn_layer_norm 与 final_layer_norm 的 weight+bias
    per_layer = attn + ffn + norms
    decoder_final_norm = 2 * spec.hidden
    lm_head = 0 if spec.lm_head_tied else spec.vocab * spec.hidden
    return embed + pos + spec.layers * per_layer + decoder_final_norm + lm_head


def kv_bytes_per_token(spec: ModelSpec, kv_dtype_bytes: int) -> int:
    """2 个矩阵 K/V × 层数 × KV 头数 × head_dim × 每元素字节数。"""
    return 2 * spec.layers * spec.kv_heads * spec.head_dim * kv_dtype_bytes


def decode_model(
    batch: int,
    context_len: int,
    weights_bytes: int,
    kv_per_token: int,
    bw_gbs: float,
) -> dict[str, float]:
    """decode 一步的显存流量与两种吞吐估计。

    naive:      B * BW / W               (忽略 KV cache 读取，短上下文/模型下界)
    kv_aware:   B * BW / (W + B*KV*L)    (把本步每请求的 KV 读取算进去)
    """
    bytes_per_s = bw_gbs * 1e9
    kv_bytes = batch * kv_per_token * context_len
    total_bytes = weights_bytes + kv_bytes
    naive_tps = batch * bytes_per_s / weights_bytes
    aware_tps = batch * bytes_per_s / total_bytes
    return {
        "kv_gb": kv_bytes / 1e9,
        "total_gb": total_bytes / 1e9,
        "naive_tps": naive_tps,
        "aware_tps": aware_tps,
        "step_ms": total_bytes / bytes_per_s * 1e3,
    }


def print_header() -> None:
    print("说明：本脚本的带宽/算力输入均为假设值，用来展示变量关系，不是本机实测吞吐。")


def print_accounting(spec: ModelSpec, kv_tokens_log: int, block_size: int) -> None:
    params = opt_param_count(spec)
    weights_bytes = params * spec.weight_dtype_bytes
    kv16 = kv_bytes_per_token(spec, 2)
    kv8 = kv_bytes_per_token(spec, 1)

    kv_tokens_from_log = kv_tokens_log
    kv_bytes_log = kv_tokens_from_log * kv16
    kv_gib_log = kv_bytes_log / 2**30
    blocks = kv_tokens_from_log // block_size
    block_bytes = kv16 * block_size
    concurrency_256 = blocks / (256 // block_size)

    print("== 1) OPT-125M 与 KV cache 账本 ==")
    print(f"model={spec.name} layers={spec.layers} hidden={spec.hidden} "
          f"heads={spec.num_heads} kv_heads={spec.kv_heads} head_dim={spec.head_dim}")
    print(f"params_derived={params:,}  (OPT 结构公式；与 transformers 实例化结果 125,239,296 对齐)")
    print(f"weights_fp16={weights_bytes:,} B = {weights_bytes / 1e6:.2f} MB = {weights_bytes / 2**20:.2f} MiB")
    print(f"kv_token_fp16={kv16:,} B/token; kv_token_fp8={kv8:,} B/token")
    print(f"log_kv={kv_tokens_from_log:,} tokens -> {kv_gib_log:.4f} GiB (约 {kv_gib_log:.2f} GiB)")
    print(f"block_size={block_size} -> block_bytes={block_bytes:,} B; blocks={blocks:,}")
    print(f"concurrency_at_256_tokens=blocks/(256/{block_size})={concurrency_256:.2f}x")


def print_decode_table(
    spec: ModelSpec,
    bw_gbs: float,
    batch_sizes: list[int],
    contexts: list[int],
) -> None:
    params = opt_param_count(spec)
    weights_bytes = params * spec.weight_dtype_bytes
    kv16 = kv_bytes_per_token(spec, 2)
    print()
    print(f"== 2) decode 带宽模型（假设有效带宽 BW_eff={bw_gbs:g} GB/s，FP16 权重）==")
    print("公式: naive_tps = B*BW/W ; kv_aware_tps = B*BW/(W + B*KV_per_token*L)")
    print(f"{'B':>3} {'ctx':>6} {'KV_GB':>8} {'total_GB':>9} {'naive_tok/s':>12} {'kv_aware_tok/s':>15} {'step_ms':>8}")
    for batch in batch_sizes:
        for ctx in contexts:
            row = decode_model(batch, ctx, weights_bytes, kv16, bw_gbs)
            print(f"{batch:>3} {ctx:>6} {row['kv_gb']:>8.3f} {row['total_gb']:>9.3f} "
                  f"{row['naive_tps']:>12.1f} {row['aware_tps']:>15.1f} {row['step_ms']:>8.3f}")


def print_knob_examples(spec: ModelSpec, bw_gbs: float) -> None:
    params = opt_param_count(spec)
    weights_bytes = params * spec.weight_dtype_bytes
    kv16 = kv_bytes_per_token(spec, 2)
    kv8 = kv_bytes_per_token(spec, 1)
    gqa = ModelSpec(**{**spec.__dict__, "kv_heads": 4})
    kv_gqa = kv_bytes_per_token(gqa, 2)

    print()
    print("== 3) 旋钮示例：kv_cache_dtype 与 GQA 对 KV 流量的影响（B=32, ctx=4096）==")
    for label, kv in (("OPT fp16 KV", kv16), ("OPT fp8 KV", kv8), ("假设 GQA kv_heads=4", kv_gqa)):
        row = decode_model(32, 4096, weights_bytes, kv, bw_gbs)
        print(f"{label:22s} kv/token={kv:>6,} B  total={row['total_gb']:6.3f} GB  "
              f"kv_aware={row['aware_tps']:8.1f} tok/s")

    per_block = kv16 * 128
    print(f"KV 容量例子：1 GiB KV cache 可放 {2**30 // per_block:,} 个 block（block_size=128, fp16）")


def print_prefill_split(spec: ModelSpec, prompt_lens: list[int]) -> None:
    params = opt_param_count(spec)
    print()
    print("== 4) prefill 计算量粗分：线性层 vs 注意力（单条 prompt，因果掩码）==")
    print("linear_flops ≈ 2*params*tokens ; attn_flops ≈ 2*layers*hidden*L^2")
    print(f"{'prompt_L':>8} {'linear_GFLOP':>13} {'attn_GFLOP':>11} {'attn/linear':>12}")
    for length in prompt_lens:
        linear = 2 * params * length
        attn = 2 * spec.layers * spec.hidden * length * length
        print(f"{length:>8} {linear/1e9:>13.1f} {attn/1e9:>11.1f} {attn/linear:>12.1%}")


def print_chunk_examples(prompt_len: int, budgets: list[int]) -> None:
    print()
    print(f"== 5) chunked prefill：prompt={prompt_len} tokens 在不同 budget 下需要几个 chunk ==")
    for budget in budgets:
        chunks = (prompt_len + budget - 1) // budget
        print(f"max_num_batched_tokens={budget:>5d} -> chunks={chunks:>2d}  "
              f"(单请求独占 budget 时；混合 decode 时还会更碎)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bw-gbs", type=float, default=1000.0, help="假设有效显存带宽 GB/s")
    parser.add_argument("--kv-tokens", type=int, default=135552, help="Ch 00 日志的 KV cache token 容量")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--contexts", nargs="+", type=int, default=[512, 4096])
    parser.add_argument("--prompt-len", type=int, default=8192)
    parser.add_argument("--budgets", nargs="+", type=int, default=[512, 2048, 8192])
    args = parser.parse_args()

    print_header()
    print()
    print_accounting(OPT_125M, args.kv_tokens, args.block_size)
    print_decode_table(OPT_125M, args.bw_gbs, args.batch_sizes, args.contexts)
    print_knob_examples(OPT_125M, args.bw_gbs)
    print_prefill_split(OPT_125M, [512, 2048, 8192])
    print_chunk_examples(args.prompt_len, args.budgets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
