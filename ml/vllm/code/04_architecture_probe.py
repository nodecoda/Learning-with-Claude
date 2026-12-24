"""Ch 04 架构探测：只 import 关键类并打印它们的源码位置，不启动引擎。

运行：
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so TRITON_DEFAULT_BACKEND=cpu \
    .scratch/vllm-env/bin/python ml/vllm/code/04_architecture_probe.py
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from pathlib import Path

TARGETS: list[tuple[str, str]] = [
    ("vllm.entrypoints.llm", "LLM"),
    ("vllm.v1.engine.llm_engine", "LLMEngine"),
    ("vllm.v1.engine.async_llm", "AsyncLLM"),
    ("vllm.v1.engine.core", "EngineCore"),
    ("vllm.v1.engine.core_client", "EngineCoreClient"),
    ("vllm.v1.engine.core_client", "MPClient"),
    ("vllm.v1.engine.core_client", "SyncMPClient"),
    ("vllm.v1.engine.core_client", "AsyncMPClient"),
    ("vllm.v1.core.sched.scheduler", "Scheduler"),
    ("vllm.v1.core.kv_cache_manager", "KVCacheManager"),
    ("vllm.v1.core.block_pool", "BlockPool"),
    ("vllm.v1.executor.abstract", "Executor"),
    ("vllm.v1.executor.multiproc_executor", "MultiprocExecutor"),
    ("vllm.v1.worker.worker_base", "WorkerBase"),
    ("vllm.v1.worker.cpu_worker", "CPUWorker"),
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner"),
    ("vllm.v1.engine.input_processor", "InputProcessor"),
    ("vllm.v1.engine.output_processor", "OutputProcessor"),
    ("vllm.v1.engine.detokenizer", "BaseIncrementalDetokenizer"),
]


def main() -> None:
    site_packages = Path(importlib.util.find_spec("vllm").origin).parent  # type: ignore[union-attr]
    print("vllm package root:", site_packages)
    print("-" * 78)
    for mod_name, cls_name in TARGETS:
        try:
            mod = importlib.import_module(mod_name)
            obj = getattr(mod, cls_name)
        except Exception as exc:  # noqa: BLE001
            print(f"{mod_name}.{cls_name}: IMPORT FAILED ({type(exc).__name__}: {exc})")
            continue
        src = inspect.getsourcefile(obj) or "<builtin>"
        try:
            line = inspect.getsourcelines(obj)[1]
        except (OSError, TypeError):
            line = -1
        rel = Path(src).relative_to(site_packages) if str(src).startswith(str(site_packages)) else src
        print(f"{mod_name}.{cls_name:28s} -> vllm/{rel}:{line}")


if __name__ == "__main__":
    main()
