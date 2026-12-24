#!/usr/bin/env python3
"""CPU-side benchmark wrapper and deterministic tuning audit for vLLM 0.35.0.

Default mode launches one tiny official `vllm bench latency` run against
facebook/opt-125m. Numbers are wall-clock samples on a shared machine, not
stable hardware baselines. `audit` mode performs no model load and prints
KV-cache arithmetic plus a deliberately invalid config so the validation
boundary is visible.
"""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

MODEL = "facebook/opt-125m"


def vllm_binary() -> str:
    sibling = Path(sys.executable).with_name("vllm")
    if sibling.exists():
        return str(sibling)
    found = shutil.which("vllm")
    if found:
        return found
    raise SystemExit("vllm executable not found next to current Python or on PATH")


def check_cpu_env() -> None:
    problems: list[str] = []
    if not os.environ.get("LD_PRELOAD"):
        problems.append("LD_PRELOAD is unset (expect libiomp5.so from the CPU wheel)")
    if os.environ.get("TRITON_DEFAULT_BACKEND") != "cpu":
        problems.append("TRITON_DEFAULT_BACKEND is not 'cpu' (avoids gumbel_sample CUDA error)")
    if problems:
        raise SystemExit("CPU environment preflight failed:\n- " + "\n- ".join(problems))


def build_latency_cmd(args: argparse.Namespace) -> list[str]:
    return [
        vllm_binary(),
        "bench",
        "latency",
        "--model",
        args.model,
        "--max-model-len",
        "256",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.4",
        "--input-len",
        str(args.input_len),
        "--output-len",
        str(args.output_len),
        "--batch-size",
        str(args.batch_size),
        "--num-iters-warmup",
        str(args.warmup_iters),
        "--num-iters",
        str(args.iters),
        "--disable-detokenize",
    ]


def run_bench(args: argparse.Namespace) -> int:
    check_cpu_env()
    cmd = build_latency_cmd(args)
    print("command:", shlex.join(cmd))
    print("condition: shared machine, one process at a time; treat timings as examples")
    completed = subprocess.run(cmd, env=os.environ.copy(), check=False)
    return completed.returncode


def run_audit() -> int:
    # opt-125m: 12 layers, 12 KV heads, head_dim 64, fp16 (2 bytes), K and V.
    bytes_per_token = 2 * 12 * 12 * 64 * 2
    capacity_tokens = 135_552
    block_size = 128
    request_len = 256

    total_blocks = capacity_tokens // block_size
    blocks_per_request = (request_len + block_size - 1) // block_size
    concurrency = total_blocks // blocks_per_request
    print(f"kv_bytes_per_token={bytes_per_token}")
    print(f"capacity_tokens={capacity_tokens} block_size={block_size} total_blocks={total_blocks}")
    print(
        f"request_len={request_len} blocks_per_request={blocks_per_request} "
        f"whole_requests={concurrency}"
    )
    for budget in (128, 256, 512):
        chunks = (640 + budget - 1) // budget
        print(f"prompt=640 max_num_batched_tokens={budget} chunked_prefill_steps={chunks}")

    from vllm.config import CacheConfig

    try:
        CacheConfig(gpu_memory_utilization=1.2)
    except Exception as exc:  # Deliberate invalid input: show the real validator error.
        print("deliberate_invalid_config: gpu_memory_utilization=1.2")
        print(f"exception_type={type(exc).__name__}")
        print(str(exc))
    else:
        print("unexpected_success: CacheConfig accepted gpu_memory_utilization=1.2")
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bench", "audit", "dry-run"), default="bench")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--input-len", type=int, default=8)
    parser.add_argument("--output-len", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "audit":
        return run_audit()
    cmd = build_latency_cmd(args)
    if args.mode == "dry-run":
        print(shlex.join(cmd))
        return 0
    return run_bench(args)


if __name__ == "__main__":
    raise SystemExit(main())
