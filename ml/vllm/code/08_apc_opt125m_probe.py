"""Ch 08 可选实测：用 opt-125m 在 CPU 上观察 APC 命中与统计。

需要先满足本机 vLLM CPU 运行前置（见 Ch 05）：
  cd /data/Learning-with-Claude
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
  TRITON_DEFAULT_BACKEND=cpu \
  .scratch/vllm-env/bin/python ml/vllm/code/08_apc_opt125m_probe.py

说明：会加载 opt-125m，耗时数十秒；共享机器上仅作功能观察，不用作性能基准。
"""

from __future__ import annotations

import time

from vllm import LLM, SamplingParams
from vllm.config.cache import CacheConfig
from vllm.v1.metrics.reader import Counter


def prefix_cache_counters(llm: LLM) -> dict[str, float]:
    out: dict[str, float] = {}
    for metric in llm.get_metrics():
        if metric.name not in ("vllm:prefix_cache_queries", "vllm:prefix_cache_hits"):
            continue
        if isinstance(metric, Counter):
            out[metric.name] = out.get(metric.name, 0.0) + metric.value
    return out


def main() -> None:
    base = "The history of computing spans several centuries and includes many important inventions. "
    prompt = base * 11 + "Summarize the key idea in one word:"
    print("CacheConfig().block_size (config 默认) =", CacheConfig().block_size)

    t0 = time.time()
    llm = LLM(
        model="facebook/opt-125m",
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,
        disable_log_stats=False,  # 离线 LLM 默认关闭统计；打开才能看指标与日志
    )
    print(f"load_seconds={time.time() - t0:.2f}")
    cache_cfg = llm.llm_engine.vllm_config.cache_config
    print(
        "enable_prefix_caching=", cache_cfg.enable_prefix_caching,
        "| resolved block_size=", cache_cfg.block_size,
        "| prefix_caching_hash_algo=", cache_cfg.prefix_caching_hash_algo,
    )
    tokenizer = llm.get_tokenizer()
    prompt_len = len(tokenizer(prompt).input_ids)
    expected_hit = ((prompt_len - 1) // cache_cfg.block_size) * cache_cfg.block_size
    print(
        f"prompt_tokens={prompt_len}, full_blocks={prompt_len // cache_cfg.block_size}, "
        f"predicted_hit_tokens_for_repeat={expected_hit}"
    )

    params = SamplingParams(temperature=0.0, max_tokens=2)
    prev = prefix_cache_counters(llm)
    for round_idx in (1, 2):
        before = prev
        t1 = time.time()
        outputs = llm.generate([prompt], params)
        dt = time.time() - t1
        prev = prefix_cache_counters(llm)
        delta_q = prev.get("vllm:prefix_cache_queries", 0.0) - before.get("vllm:prefix_cache_queries", 0.0)
        delta_h = prev.get("vllm:prefix_cache_hits", 0.0) - before.get("vllm:prefix_cache_hits", 0.0)
        out = outputs[0]
        print(
            f"round={round_idx} elapsed_s={dt:.2f} "
            f"prompt_tokens={len(out.prompt_token_ids)} "
            f"output_token_ids={out.outputs[0].token_ids} "
            f"delta_queries={delta_q:.0f} delta_hits={delta_h:.0f} "
            f"round_hit_rate={delta_h / delta_q:.3f}" if delta_q else
            f"round={round_idx} elapsed_s={dt:.2f} delta_queries=0"
        )

    print("metrics_snapshot:", prefix_cache_counters(llm))


if __name__ == "__main__":
    main()
