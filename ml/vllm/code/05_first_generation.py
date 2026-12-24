"""Ch 05：在 CPU 上加载 facebook/opt-125m 并跑通离线 LLM.generate。

运行（仓库根目录；只启动一个 LLM 实例）：
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so TRITON_DEFAULT_BACKEND=cpu \
    .scratch/vllm-env/bin/python ml/vllm/code/05_first_generation.py

脚本依次展示：
1. 引擎加载后的关键对象与配置字段；
2. greedy 单 prompt 的完整 RequestOutput / CompletionOutput 字段；
3. max_tokens 截断（finish_reason=length）；
4. 多 prompt 一次离线批处理；
5. temperature + seed 的随机采样差异。
"""

from __future__ import annotations

import time
from typing import Any

from vllm import LLM, SamplingParams

MODEL = "facebook/opt-125m"
PROMPT = "Hello, my name is"


def _banner(title: str) -> None:
    print(f"\n=== {title} ===")


def _show_config(llm: LLM) -> None:
    vllm_config: Any = llm.llm_engine.vllm_config
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    scheduler_config = vllm_config.scheduler_config
    device_config = vllm_config.device_config
    compilation_config = vllm_config.compilation_config

    _banner("engine / config 字段")
    engine = llm.llm_engine
    print("llm.llm_engine:", f"{type(engine).__module__}.{type(engine).__name__}")
    print("device_type:", device_config.device_type)
    print("model:", model_config.model)
    print("dtype:", model_config.dtype)
    print("max_model_len:", model_config.max_model_len)
    print("num_hidden_layers:", model_config.get_total_num_hidden_layers())
    print("num_kv_heads:", model_config.get_total_num_kv_heads())
    print("head_dim:", model_config.get_head_size())
    print("block_size:", cache_config.block_size)
    print("kv_cache_size_tokens:", cache_config.kv_cache_size_tokens)
    print("kv_cache_max_concurrency:", cache_config.kv_cache_max_concurrency)
    print("enable_prefix_caching:", cache_config.enable_prefix_caching)
    print("enable_chunked_prefill:", scheduler_config.enable_chunked_prefill)
    print("max_num_batched_tokens:", scheduler_config.max_num_batched_tokens)
    print("max_num_seqs:", scheduler_config.max_num_seqs)
    print(
        "compilation_mode:",
        int(compilation_config.mode),
        getattr(compilation_config.mode, "name", str(compilation_config.mode)),
    )


def _show_request_output(label: str, out: Any) -> None:
    completion = out.outputs[0]
    print(f"\n[{label}]")
    print("RequestOutput type:", f"{type(out).__module__}.{type(out).__name__}")
    print("  request_id:", out.request_id)
    print("  prompt:", repr(out.prompt))
    print("  prompt_token_ids:", out.prompt_token_ids)
    print("  finished:", out.finished)
    print("  num_cached_tokens:", out.num_cached_tokens)
    print("  metrics:", out.metrics)
    print("CompletionOutput type:", f"{type(completion).__module__}.{type(completion).__name__}")
    print("  index:", completion.index)
    print("  token_ids:", completion.token_ids)
    print("  text:", repr(completion.text))
    print("  finish_reason:", completion.finish_reason)
    print("  stop_reason:", completion.stop_reason)
    print("  cumulative_logprob:", completion.cumulative_logprob)
    print("  logprobs:", completion.logprobs)


def _show_brief(label: str, out: Any) -> None:
    completion = out.outputs[0]
    print(f"[{label}] prompt_token_ids={out.prompt_token_ids}")
    print(
        f"  token_ids={list(completion.token_ids)} "
        f"finish_reason={completion.finish_reason!r} text={completion.text!r}"
    )


def main() -> None:
    t0 = time.perf_counter()
    llm = LLM(
        model=MODEL,
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,  # CPU 后端：按 host RAM 比例预留
    )
    load_seconds = time.perf_counter() - t0
    print(f"\n[timing] load_seconds={load_seconds:.2f} （共享机器，仅作示例）")

    _show_config(llm)

    # 1) 与 Ch 00 基线同参数：greedy, 8 tokens。
    greedy8 = SamplingParams(temperature=0.0, max_tokens=8)
    t1 = time.perf_counter()
    out = llm.generate(PROMPT, greedy8, use_tqdm=False)[0]
    print(f"\n[timing] first_generate_seconds={time.perf_counter() - t1:.2f}")
    _show_request_output("greedy / max_tokens=8", out)

    # 2) 缩短 max_tokens，观察 finish_reason 变化。
    greedy4 = SamplingParams(temperature=0.0, max_tokens=4)
    out4 = llm.generate(PROMPT, greedy4, use_tqdm=False)[0]
    _banner("max_tokens=4")
    _show_brief("greedy4", out4)

    # 3) 多 prompt 一次生成，按输入顺序返回。
    prompts = [
        PROMPT,
        "The capital of France is",
        "1 + 1 =",
    ]
    multi = llm.generate(prompts, greedy8, use_tqdm=False)
    _banner("多 prompt / temperature=0.0 / max_tokens=8")
    for prompt, result in zip(prompts, multi):
        print(f"prompt={prompt!r}")
        _show_brief("multi", result)

    # 4) temperature=0.8：固定 seed 降低复现难度，不同 seed 观察采样差异。
    sampling_list = [
        SamplingParams(temperature=0.8, top_p=0.9, seed=0, max_tokens=8),
        SamplingParams(temperature=0.8, top_p=0.9, seed=1, max_tokens=8),
    ]
    temp_outs = llm.generate([PROMPT, PROMPT], sampling_list, use_tqdm=False)
    _banner("temperature=0.8 / top_p=0.9 / seed=0 与 seed=1")
    for seed, result in zip((0, 1), temp_outs):
        _show_brief(f"seed={seed}", result)

    print(f"\n[timing] total_seconds={time.perf_counter() - t0:.2f} （共享机器，仅作示例）")


if __name__ == "__main__":
    main()
