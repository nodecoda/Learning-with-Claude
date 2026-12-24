#!/usr/bin/env python3
r"""vLLM v0.35.0 源码静态索引：入口、行数、符号搜索。

用法（仓库根目录）：
    .scratch/vllm-env/bin/python ml/vllm/code/31_source_index.py \
        --src .scratch/vllm-src-v0.35.0

    .scratch/vllm-env/bin/python ml/vllm/code/31_source_index.py \
        --src .scratch/vllm-src-v0.35.0 \
        --pattern 'def (schedule|prepare_inputs)\(' --roots vllm/v1
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

# 三层入口 + 关键接口的导读清单：路径相对 vLLM 源码根。
MANIFEST: list[tuple[str, str, tuple[str, ...]]] = [
    ("L1 离线入口", "vllm/entrypoints/llm.py", ("LLM", "generate", "enqueue", "chat")),
    ("L1 服务入口", "vllm/entrypoints/cli/serve.py", ("ServeSubcommand", "cmd")),
    ("L1 HTTP 路由", "vllm/entrypoints/openai/completion/api_router.py", ("create_completion",)),
    ("L1 服务实现", "vllm/entrypoints/openai/completion/serving.py", ("OpenAIServingCompletion", "create_completion")),
    ("L2 同步编排", "vllm/v1/engine/llm_engine.py", ("LLMEngine", "add_request", "step")),
    ("L2 异步编排", "vllm/v1/engine/async_llm.py", ("AsyncLLM", "add_request", "generate")),
    ("L2 客户端", "vllm/v1/engine/core_client.py", ("EngineCoreClient", "make_client", "InprocClient")),
    ("L2 引擎核心", "vllm/v1/engine/core.py", ("EngineCore", "add_request", "step")),
    ("L3 调度接口", "vllm/v1/core/sched/interface.py", ("SchedulerInterface", "schedule", "update_from_output")),
    ("L3 调度实现", "vllm/v1/core/sched/scheduler.py", ("Scheduler", "schedule", "_preempt_request", "update_from_output")),
    ("L3 调度输出", "vllm/v1/core/sched/output.py", ("SchedulerOutput",)),
    ("L3 KV 管理", "vllm/v1/core/kv_cache_manager.py", ("KVCacheManager", "get_computed_blocks", "allocate_slots", "free")),
    ("L3 块池", "vllm/v1/core/block_pool.py", ("BlockPool", "get_cached_block", "get_new_blocks", "free_blocks")),
    ("L3 块与哈希", "vllm/v1/core/kv_cache_utils.py", ("KVCacheBlock", "FreeKVCacheBlockQueue", "hash_block_tokens")),
    ("L3 执行器接口", "vllm/v1/executor/abstract.py", ("Executor", "execute_model")),
    ("L3 多进程执行器", "vllm/v1/executor/multiproc_executor.py", ("MultiprocExecutor", "execute_model")),
    ("L3 GPU Runner", "vllm/v1/worker/gpu/model_runner.py", ("GPUModelRunner", "prepare_inputs", "execute_model")),
    ("L3 CPU Runner", "vllm/v1/worker/cpu/model_runner.py", ("CPUModelRunner",)),
    ("L3 CPU 独立 Runner", "vllm/v1/worker/cpu/standalone_model_runner.py", ("StandaloneCPUModelRunner", "prepare_inputs", "execute_model")),
    ("L3 Attention 接口", "vllm/v1/attention/backend.py", ("AttentionBackend", "AttentionMetadata", "AttentionMetadataBuilder")),
    ("L3 后端选择", "vllm/v1/attention/selector.py", ("get_attn_backend",)),
    ("L3 GPU 采样", "vllm/v1/worker/gpu/sample/sampler.py", ("Sampler", "sample")),
    ("L3 CPU 采样", "vllm/v1/worker/cpu/sampler.py", ("CPUSamplingStates",)),
    ("L3 输入处理", "vllm/v1/engine/input_processor.py", ("InputProcessor", "process_inputs")),
    ("L3 输出处理", "vllm/v1/engine/output_processor.py", ("OutputProcessor", "process_outputs")),
]


def collect_symbols(path: Path, focus: tuple[str, ...]) -> list[tuple[str, str, int]]:
    """用 ast 读取顶层类/函数与指定方法的真实行号。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[str, str, int]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in focus:
            found.append(("class", node.name, node.lineno))
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name in focus:
                    found.append(("method", f"{node.name}.{child.name}", child.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in focus:
            found.append(("function", node.name, node.lineno))
    return sorted(found, key=lambda item: item[2])


def tree_stats(root: Path) -> tuple[int, int]:
    files = 0
    lines = 0
    for path in root.rglob("*.py"):
        files += 1
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            lines += sum(1 for _ in handle)
    return files, lines


def scan_symbols(src: Path, roots: list[str], pattern: re.Pattern[str]) -> list[tuple[str, int, str]]:
    hits: list[tuple[str, int, str]] = []
    for root in roots:
        base = src / root
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if pattern.search(line):
                    hits.append((path.relative_to(src).as_posix(), lineno, line.strip()))
    return hits


def print_manifest(src: Path) -> None:
    print("== 入口清单（ast 解析，行号来自当前源码）==")
    for label, rel, focus in MANIFEST:
        path = src / rel
        if not path.exists():
            print(f"[定位] {label:14s} {rel}  <-- 文件不存在（版本或路径已变化）")
            continue
        lines = sum(1 for _ in path.open("r", encoding="utf-8", errors="replace"))
        print(f"[定位] {label:14s} {rel}:{lines} lines")
        for kind, name, lineno in collect_symbols(path, focus):
            print(f"       {kind:8s} {name} :{lineno}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default=".scratch/vllm-src-v0.35.0", help="vLLM 源码根目录")
    parser.add_argument("--pattern", default=r"^\s*(?:async\s+)?def (?:schedule|prepare_inputs)\(")
    parser.add_argument("--roots", nargs="+", default=["vllm/v1"])
    parser.add_argument("--no-manifest", action="store_true")
    args = parser.parse_args()

    src = Path(args.src)
    if not src.is_dir():
        print(f"[error] 源码目录不存在: {src}", file=sys.stderr)
        print("先执行: git clone --depth 1 --branch v0.35.0 https://github.com/vllm-project/vllm .scratch/vllm-src-v0.35.0", file=sys.stderr)
        return 2

    if not args.no_manifest:
        print_manifest(src)
        print()

    print("== 目录规模 ==")
    for rel in ("vllm", "vllm/v1", "tests/v1"):
        base = src / rel
        if base.is_dir():
            files, lines = tree_stats(base)
            print(f"{rel:10s} files={files:4d} lines={lines:7d}")

    print()
    print(f"== 符号扫描 pattern={args.pattern!r} roots={args.roots} ==")
    pattern = re.compile(args.pattern)
    hits = scan_symbols(src, args.roots, pattern)
    for rel, lineno, line in hits:
        print(f"{rel}:{lineno}: {line}")
    print(f"matches={len(hits)}")
    print("等价 shell 命令（更省事，但本章脚本能顺带给出 ast 入口行号）:")
    print("  grep -rn --include='*.py' -E 'def (schedule|prepare_inputs)\\(' vllm/v1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
