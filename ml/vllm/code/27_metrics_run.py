"""Ch 27 指标与可观测性：LoggingStatLogger 统计行 + 指标快照。

运行（从仓库根目录）：
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so TRITON_DEFAULT_BACKEND=cpu \
    .scratch/vllm-env/bin/python ml/vllm/code/27_metrics_run.py

先做一段不依赖模型的 CachingMetrics 计算，再用 opt-125m 跑同一条
36-token 提示两遍（第二遍触发前缀缓存），打开 disable_log_stats=False。
"""

from __future__ import annotations

import time

from vllm import LLM, SamplingParams
from vllm.v1.metrics.reader import Counter, Gauge, Histogram
from vllm.v1.metrics.stats import CachingMetrics, PrefixCacheStats


def demo_caching_metrics() -> None:
    metrics = CachingMetrics()
    metrics.observe(PrefixCacheStats(requests=1, queries=100, hits=60))
    metrics.observe(PrefixCacheStats(requests=1, queries=50, hits=40))
    print(
        f"caching_demo: queries={metrics.aggregated_query_total} "
        f"hits={metrics.aggregated_query_hit} "
        f"hit_rate={metrics.hit_rate:.4f} (={100}/{150})"
    )
    metrics.reset()
    print(f"caching_demo_after_reset: empty={metrics.empty} hit_rate={metrics.hit_rate}")


def show_selected_metrics(llm: LLM) -> None:
    keywords = (
        "num_requests_running",
        "num_requests_waiting",
        "kv_cache_usage_perc",
        "prefix_cache_queries",
        "prefix_cache_hits",
        "prompt_tokens",
        "generation_tokens",
        "request_success",
        "num_preemptions",
        "time_to_first_token",
        "request_time_per_output_token",
        "request_prompt_tokens",
        "request_generation_tokens",
    )
    for metric in llm.get_metrics():
        if not any(k in metric.name for k in keywords):
            continue
        labels = ",".join(f"{k}={v}" for k, v in sorted(metric.labels.items()))
        if isinstance(metric, Counter):
            print(f"{metric.name}{{{labels}}} = {metric.value}")
        elif isinstance(metric, Gauge):
            print(f"{metric.name}{{{labels}}} = {metric.value:.4f}")
        elif isinstance(metric, Histogram):
            print(
                f"{metric.name}{{{labels}}} count={metric.count} "
                f"sum={metric.sum:.6f}"
            )


def main() -> None:
    demo_caching_metrics()

    t0 = time.time()
    llm = LLM(
        model="facebook/opt-125m",
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,
        disable_log_stats=False,  # 打开 LoggingStatLogger 与 PrometheusStatLogger
    )
    print(f"load_seconds={time.time() - t0:.1f} (shared machine, example only)")
    print(f"block_size={llm.llm_engine.vllm_config.cache_config.block_size}")

    prompt = "Hello, my name is " * 32  # 本机 CPU backend 的 block_size=128，需超过 128 tokens
    params = SamplingParams(temperature=0.0, max_tokens=8)

    first = llm.generate([prompt], params, use_tqdm=False)[0]
    second = llm.generate([prompt], params, use_tqdm=False)[0]
    print(
        f"first: prompt_tokens={len(first.prompt_token_ids)} "
        f"cached_tokens={first.num_cached_tokens} "
        f"cache_creation_tokens={first.num_cache_creation_tokens} "
        f"output_tokens={len(first.outputs[0].token_ids)}"
    )
    print(
        f"second: prompt_tokens={len(second.prompt_token_ids)} "
        f"cached_tokens={second.num_cached_tokens} "
        f"cache_creation_tokens={second.num_cache_creation_tokens} "
        f"output_tokens={len(second.outputs[0].token_ids)} "
        f"request_id={second.request_id}"
    )
    if second.metrics is not None:
        m = second.metrics
        print(
            f"second.metrics: generation_tokens={m.num_generation_tokens} "
            f"first_token_latency_s={m.first_token_latency:.6f} "
            f"preemptions={m.num_preemptions}"
        )

    # 显式触发一次 LoggingStatLogger.log()，避免短测试等不到 10s 周期。
    llm.llm_engine.do_log_stats()
    print("--- llm.get_metrics() selected snapshot ---")
    show_selected_metrics(llm)


if __name__ == "__main__":
    main()
