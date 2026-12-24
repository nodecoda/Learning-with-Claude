#!/usr/bin/env python3
"""Safe, parameterized vLLM 0.35.0 CPU error reproductions.

Every case runs in an isolated child process group with a timeout. The default
case is the fast max_model_len validation error; engine-heavy cases (memory,
cuda, spawn) are opt-in via --case. On timeout the whole child process group
is terminated so no EngineCore worker is left behind.
"""
from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

MODEL = "facebook/opt-125m"

CASE_TIMEOUTS = {
    "max-len": 90,
    "chat-template": 60,
    "unsupported-arch": 90,
    "spawn": 75,
    "memory": 180,
    "cuda": 180,
}

EXPECTED_MARKERS = {
    "max-len": ("greater than the derived max_model_len",),
    "chat-template": ("chat_template is not set",),
    "unsupported-arch": ("are not supported for now",),
    "spawn": ("bootstrapping phase", "freeze_support", "if __name__"),
    "memory": ("less than requested memory for kv", "The worker already uses"),
    "cuda": ("Torch not compiled with CUDA enabled",),
}

CASE_SCRIPTS = {
    "max-len": """\
from vllm import LLM


def main() -> None:
    LLM(
        model="facebook/opt-125m",
        max_model_len=4096,
        max_num_batched_tokens=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,
    )


if __name__ == "__main__":
    main()
""",
    "spawn": """\
from vllm import LLM, SamplingParams

# Deliberately no if __name__ == "__main__" guard.
llm = LLM(
    model="facebook/opt-125m",
    max_model_len=256,
    enforce_eager=True,
    gpu_memory_utilization=0.4,
)
out = llm.generate(
    ["Hello"], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False
)[0]
print(out.outputs[0].text)
""",
    "memory": """\
from vllm import LLM


def main() -> None:
    LLM(
        model="facebook/opt-125m",
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.92,
    )


if __name__ == "__main__":
    main()
""",
    "cuda": """\
from vllm import LLM, SamplingParams


def main() -> None:
    llm = LLM(
        model="facebook/opt-125m",
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,
    )
    llm.generate(
        ["Hello"], SamplingParams(temperature=0.7, max_tokens=2), use_tqdm=False
    )


if __name__ == "__main__":
    main()
""",
}

INLINE_SCRIPTS = {
    "chat-template": """\
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("facebook/opt-125m")
print("chat_template:", tok.chat_template)
tok.apply_chat_template([{"role": "user", "content": "Hello"}], tokenize=False)
""",
    "unsupported-arch": """\
from vllm.config import ModelConfig

ModelConfig(
    model="facebook/opt-125m",
    model_impl="vllm",
    hf_overrides={"architectures": ["NoSuchForCausalLM"]},
)
""",
}


def preflight() -> None:
    missing: list[str] = []
    if not os.environ.get("LD_PRELOAD"):
        missing.append("LD_PRELOAD is unset (expect libiomp5.so)")
    if os.environ.get("TRITON_DEFAULT_BACKEND") != "cpu":
        missing.append("TRITON_DEFAULT_BACKEND is not 'cpu'")
    if missing:
        raise SystemExit("Environment preflight failed:\n- " + "\n- ".join(missing))


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"[{omitted} earlier chars omitted]\n" + text[-limit:]


def child_env(case: str) -> dict[str, str]:
    env = os.environ.copy()
    if case == "cuda":
        # Intentionally restore the failing condition from vLLM issue #62484:
        # CPU torch + visible NVIDIA driver, without the CPU Triton override.
        env.pop("TRITON_DEFAULT_BACKEND", None)
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def run_process(cmd: list[str], env: dict[str, str], timeout: int, label: str) -> tuple[int, bool, str, str]:
    print(f"\n=== case={label} ===")
    print("command:", shlex.join(cmd))
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
    finally:
        # Clean any descendant that outlived an erroring parent.
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    print(f"timeout_seconds={timeout} timed_out={timed_out} exit_code={proc.returncode}")
    if stdout.strip():
        print("--- stdout (tail) ---")
        print(clip(stdout.strip(), 2200))
    if stderr.strip():
        print("--- stderr (tail) ---")
        print(clip(stderr.strip(), 6500))
    return proc.returncode if proc.returncode is not None else -1, timed_out, stdout, stderr


def run_case(case: str, timeout: int | None = None) -> int:
    effective_timeout = CASE_TIMEOUTS[case] if timeout is None else timeout
    with tempfile.TemporaryDirectory(prefix=f"vllm_repro_{case}_") as tmp:
        if case in CASE_SCRIPTS:
            script = Path(tmp) / f"{case}.py"
            script.write_text(CASE_SCRIPTS[case], encoding="utf-8")
            cmd = [sys.executable, str(script)]
        else:
            cmd = [sys.executable, "-c", INLINE_SCRIPTS[case]]

        rc, timed_out, stdout, stderr = run_process(
            cmd, child_env(case), effective_timeout, case
        )

    combined = stdout + "\n" + stderr
    markers = EXPECTED_MARKERS[case]
    matched = any(marker in combined for marker in markers)
    reproduced = (not timed_out) and rc != 0 and matched
    print(
        f"result case={case} reproduced={reproduced} "
        f"expected_marker_hit={matched} child_exit={rc} timed_out={timed_out}"
    )
    return 0 if reproduced else 1


def parse_args() -> argparse.Namespace:
    cases = list(CASE_TIMEOUTS)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=cases + ["fast", "all"],
        default="max-len",
        help="Single case, fast (max-len + chat-template + unsupported-arch), or all.",
    )
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--list", action="store_true", help="List cases and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.list:
        for case in CASE_TIMEOUTS:
            print(f"{case}: default_timeout={CASE_TIMEOUTS[case]}s")
        return 0
    preflight()
    if args.case == "all":
        selected = list(CASE_TIMEOUTS)
    elif args.case == "fast":
        selected = ["max-len", "chat-template", "unsupported-arch"]
    else:
        selected = [args.case]
    results = [run_case(case, args.timeout) for case in selected]
    print("\nsummary:", {case: ("ok" if code == 0 else "failed") for case, code in zip(selected, results)})
    return 0 if all(code == 0 for code in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
