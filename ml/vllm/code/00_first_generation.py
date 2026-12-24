"""Ch 00 最小可用生成：CPU 上加载 opt-125m 并做一次 greedy 生成。

运行（从仓库根目录）：
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so TRITON_DEFAULT_BACKEND=cpu \
    .scratch/vllm-env/bin/python ml/vllm/code/00_first_generation.py
"""

from __future__ import annotations

import time

from vllm import LLM, SamplingParams


def main() -> None:
    t0 = time.time()
    llm = LLM(
        model="facebook/opt-125m",
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,  # CPU 后端：保留 40% host RAM 给 worker
    )
    load_s = time.time() - t0
    print(f"load_seconds={load_s:.2f}")

    params = SamplingParams(temperature=0.0, max_tokens=8)
    outputs = llm.generate(["Hello, my name is"], params)
    out = outputs[0]
    print("prompt_token_ids:", out.prompt_token_ids)
    print("output_token_ids:", out.outputs[0].token_ids)
    print("text:", repr(out.outputs[0].text))
    print("finish_reason:", out.outputs[0].finish_reason)
    print(f"total_seconds={time.time() - t0:.2f}")


if __name__ == "__main__":
    main()
