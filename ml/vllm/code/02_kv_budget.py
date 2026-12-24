"""Ch 02 KV cache 账本：读 opt-125m 配置、推导字节数并与 vLLM 日志对照。

运行（从仓库根目录；纯 Python，不启动 vLLM 引擎）：
  .scratch/vllm-env/bin/python ml/vllm/code/02_kv_budget.py

数据来源：
- config 优先读本机 Hugging Face 缓存的 facebook/opt-125m/config.json；
  读不到时使用与 v0.35.0 缓存一致的 fallback（下方打印来源）。
- 135,552 tokens 与 529.50x 来自 Ch 00 的 vLLM 0.35.0+cpu 启动日志（max_model_len=256）。
"""

from __future__ import annotations

import math
from typing import Any

OPT_125M_FALLBACK: dict[str, Any] = {
    "hidden_size": 768,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "ffn_dim": 3072,
    "vocab_size": 50272,
    "max_position_embeddings": 2048,
    "torch_dtype": "float16",
}

KV_DTYPE_BYTES = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
}

# 本机 Ch 00 的 vLLM 0.35.0+cpu 日志事实（opt-125m, max_model_len=256）
VLLM_LOG_TOKENS = 135_552
VLLM_LOG_CONCURRENCY = 529.50
MAX_MODEL_LEN = 256
CPU_BLOCK_SIZE = 128  # vllm/platforms/cpu.py:586-589 传 128 给 _preferred_block_size_for_backends


def load_opt_125m_config() -> tuple[dict[str, Any], str]:
    try:
        from transformers import AutoConfig

        c = AutoConfig.from_pretrained("facebook/opt-125m", local_files_only=True)
        # transformers 5.x 用 config.dtype；旧字段 torch_dtype 会触发 deprecation 提示
        dtype_obj = getattr(c, "dtype", None)
        if dtype_obj is None:
            dtype_obj = getattr(c, "torch_dtype", "float16")
        dtype = str(dtype_obj).replace("torch.", "")
        cfg = {
            "hidden_size": int(c.hidden_size),
            "num_hidden_layers": int(c.num_hidden_layers),
            "num_attention_heads": int(c.num_attention_heads),
            "ffn_dim": int(c.ffn_dim),
            "vocab_size": int(c.vocab_size),
            "max_position_embeddings": int(c.max_position_embeddings),
            "torch_dtype": dtype,
        }
        return cfg, "huggingface_cache"
    except Exception as exc:  # 没缓存时走 fallback，保证脚本可独立运行
        return dict(OPT_125M_FALLBACK), f"fallback ({type(exc).__name__})"


def kv_bytes_per_token(
    cfg: dict[str, Any],
    *,
    kv_dtype: str | None = None,
    num_kv_heads: int | None = None,
) -> dict[str, int]:
    """每 token KV 字节数 = 2 * L * H_kv * d_head * bytes_per_elem。"""
    hidden = int(cfg["hidden_size"])
    layers = int(cfg["num_hidden_layers"])
    q_heads = int(cfg["num_attention_heads"])
    if hidden <= 0 or layers <= 0 or q_heads <= 0:
        raise ValueError("hidden_size、num_hidden_layers、num_attention_heads 必须为正数")
    if hidden % q_heads != 0:
        raise ValueError(
            f"hidden_size ({hidden}) 必须能被 num_attention_heads ({q_heads}) 整除"
        )
    head_dim = hidden // q_heads
    kv_heads = int(
        num_kv_heads
        if num_kv_heads is not None
        else cfg.get("num_key_value_heads")
        or cfg.get("num_kv_heads")
        or q_heads
    )
    if kv_heads <= 0 or kv_heads > q_heads:
        raise ValueError(f"num_kv_heads 必须在 1..{q_heads} 之间，收到 {kv_heads}")
    dtype = (kv_dtype or cfg.get("torch_dtype", "float16")).replace("torch.", "")
    if dtype not in KV_DTYPE_BYTES:
        raise ValueError(f"未知 KV dtype: {dtype}")
    elem = KV_DTYPE_BYTES[dtype]
    per_layer = 2 * kv_heads * head_dim * elem
    return {
        "head_dim": head_dim,
        "num_kv_heads": kv_heads,
        "bytes_per_elem": elem,
        "bytes_per_layer": per_layer,
        "bytes_per_token": layers * per_layer,
    }


def bytes_human(n: int) -> str:
    return f"{n:,} B = {n / 1024**3:.4f} GiB"


def print_kv_budget(cfg: dict[str, Any], source: str) -> int:
    kv = kv_bytes_per_token(cfg)
    per_token = kv["bytes_per_token"]
    print("cfg_source:", source)
    print(
        "opt-125m:",
        f"layers={cfg['num_hidden_layers']}",
        f"q_heads={cfg['num_attention_heads']}",
        f"kv_heads={kv['num_kv_heads']}",
        f"head_dim={kv['head_dim']}",
        f"dtype={cfg['torch_dtype']} ({kv['bytes_per_elem']} B/elem)",
    )
    print("bytes_per_token_per_layer:", kv["bytes_per_layer"])
    print("bytes_per_token:", per_token)
    print("formula: 2 * 12 layers * 12 kv_heads * 64 head_dim * 2 B =", per_token)
    return per_token


def print_vllm_log_match(per_token: int) -> None:
    total_bytes = VLLM_LOG_TOKENS * per_token
    num_blocks = VLLM_LOG_TOKENS // CPU_BLOCK_SIZE
    block_bytes = CPU_BLOCK_SIZE * per_token
    blocks_per_req = math.ceil(MAX_MODEL_LEN / CPU_BLOCK_SIZE)
    concurrency = num_blocks / blocks_per_req
    print("\n-- vLLM 日志对照 --")
    print(
        "tokens * bytes_per_token:",
        f"{VLLM_LOG_TOKENS:,} * {per_token:,} = {total_bytes:,} B",
        f"({total_bytes / 1024**3:.4f} GiB, {total_bytes / 1e9:.3f} GB)",
    )
    print(
        "cpu block geometry:",
        f"block_size={CPU_BLOCK_SIZE}",
        f"num_blocks={num_blocks}",
        f"block_bytes={block_bytes:,} ({block_bytes / 1024**2:.2f} MiB)",
    )
    print(
        "concurrency:",
        f"{VLLM_LOG_TOKENS:,} tokens / {MAX_MODEL_LEN} = {VLLM_LOG_TOKENS / MAX_MODEL_LEN:.2f}x;",
        f"blocks: {num_blocks} / {blocks_per_req} = {concurrency:.2f}x;",
        f"log={VLLM_LOG_CONCURRENCY:.2f}x",
        f"match={abs(concurrency - VLLM_LOG_CONCURRENCY) < 1e-9}",
    )
    # 若用 CacheConfig 默认 block_size=64，总容量与并发都不变（256 是 64 的整数倍）
    alt_blocks = VLLM_LOG_TOKENS // 64
    alt_concurrency = alt_blocks / math.ceil(MAX_MODEL_LEN / 64)
    print(
        "block_size=64 check:",
        f"num_blocks={alt_blocks}",
        f"concurrency={alt_concurrency:.2f}x",
    )


def print_concurrency_table(per_token: int) -> None:
    print("\n-- block 粒度与 max_model_len --")
    print("max_len | blocks/req | max_concurrency | useful_tokens | block_util")
    num_blocks = VLLM_LOG_TOKENS // CPU_BLOCK_SIZE
    for max_len in (64, 100, 128, 129, 256, 512):
        blocks_per_req = math.ceil(max_len / CPU_BLOCK_SIZE)
        conc = num_blocks / blocks_per_req
        useful = conc * max_len
        print(
            f"{max_len:7d} | {blocks_per_req:10d} | {conc:15.2f} | "
            f"{useful:13.1f} | {useful / VLLM_LOG_TOKENS:9.2%}"
        )
    print("note: useful_tokens = max_concurrency * max_len；cap 总量是", f"{VLLM_LOG_TOKENS:,}")


def print_gqa_table(cfg: dict[str, Any], per_token_mha: int) -> None:
    print("\n-- GQA / MQA：保持 12 个 Q heads，改变 KV heads --")
    print("kv_heads | q_per_kv | bytes/token | vs MHA | saving")
    for kv_heads in (12, 6, 4, 2, 1):
        kv = kv_bytes_per_token(cfg, num_kv_heads=kv_heads)
        b = kv["bytes_per_token"]
        print(
            f"{kv_heads:8d} | {12 // kv_heads:8d} | {b:11,d} | "
            f"{per_token_mha / b:6.2f}x | {1 - b / per_token_mha:6.1%}"
        )

    large = {
        "hidden_size": 8192,
        "num_hidden_layers": 80,
        "num_attention_heads": 64,
        "torch_dtype": "float16",
    }
    print("\n-- 假设的大模型配置：80 层、hidden 8192、64 Q heads、head_dim 128、FP16 --")
    print("kv_heads | bytes/token | 4096-token KV/request")
    for kv_heads in (64, 8, 1):
        kv = kv_bytes_per_token(large, num_kv_heads=kv_heads)
        b = kv["bytes_per_token"]
        print(f"{kv_heads:8d} | {b:11,d} | {b * 4096 / 1024**3:6.2f} GiB")


def print_padding_waste(per_token: int) -> None:
    print("\n-- padding / 预分配浪费 --")
    lengths = [16, 48, 112, 256]
    padded_slots = len(lengths) * max(lengths)
    useful = sum(lengths)
    print(
        "static prompt pad:",
        f"lengths={lengths}",
        f"padded_slots={padded_slots}",
        f"useful={useful}",
        f"waste={padded_slots - useful} ({(padded_slots - useful) / padded_slots:.1%})",
    )
    print(
        "static prompt pad bytes:",
        f"padded={padded_slots * per_token / 1024**2:.2f} MiB",
        f"useful={useful * per_token / 1024**2:.2f} MiB",
    )

    prealloc = MAX_MODEL_LEN
    actual = 8
    print(
        "max_model_len=256 prealloc for 8 tokens:",
        f"waste={(prealloc - actual) / prealloc:.1%}",
        f"reserved={prealloc * per_token:,} B",
        f"useful={actual * per_token:,} B",
    )
    seq_len = 130
    slots = math.ceil(seq_len / CPU_BLOCK_SIZE) * CPU_BLOCK_SIZE
    print(
        f"internal fragmentation (seq_len={seq_len}, block={CPU_BLOCK_SIZE}):",
        f"slots={slots}",
        f"waste={(slots - seq_len) / slots:.1%}",
    )

    out_lens = [4, 8, 32, 6]
    static_steps = max(out_lens)
    reserved_slot_steps = len(out_lens) * static_steps
    useful_slot_steps = sum(out_lens)
    print(
        "static decode tail:",
        f"out_lens={out_lens}",
        f"reserved_slot_steps={reserved_slot_steps}",
        f"useful={useful_slot_steps}",
        f"waste={(reserved_slot_steps - useful_slot_steps) / reserved_slot_steps:.1%}",
    )


def print_latency_example() -> None:
    print("\n-- 延迟/吞吐公式示例（假设值，不是本机实测） --")
    ttft, tpot, n_out = 0.40, 0.02, 100
    e2e = ttft + (n_out - 1) * tpot
    print(
        f"ttft={ttft}s tpot={tpot}s n_out={n_out} ->",
        f"e2e={e2e:.2f}s, single_stream_output_tps={n_out / e2e:.2f}",
    )
    batch, batch_e2e = 16, 3.00
    print(
        f"hypothetical batch={batch} e2e={batch_e2e}s ->",
        f"aggregate_output_tps={batch * n_out / batch_e2e:.1f} req/s={batch / batch_e2e:.1f}",
    )


def print_bad_config_errors() -> None:
    print("\n-- 故意写错配置，看校验报错 --")
    bad_cases = [
        ("hidden 不能被 heads 整除", dict(OPT_125M_FALLBACK, hidden_size=770)),
        ("kv_heads 大于 q_heads", dict(OPT_125M_FALLBACK, num_key_value_heads=16)),
    ]
    for label, cfg in bad_cases:
        try:
            kv_bytes_per_token(cfg)
        except ValueError as exc:
            print(f"{label}: ValueError: {exc}")


def main() -> None:
    cfg, source = load_opt_125m_config()
    per_token = print_kv_budget(cfg, source)
    print_vllm_log_match(per_token)
    print_concurrency_table(per_token)
    print_gqa_table(cfg, per_token)
    print_padding_waste(per_token)
    print_latency_example()
    print_bad_config_errors()


if __name__ == "__main__":
    main()
