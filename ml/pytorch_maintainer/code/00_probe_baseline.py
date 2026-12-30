#!/usr/bin/env python3
"""Print the runtime/source evidence baseline used by the maintainer course."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path("/data/pytorch")


def git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(SOURCE), *args], text=True).strip()
    except Exception as exc:  # pragma: no cover - diagnostic path
        return f"<git error: {exc}>"


def main() -> None:
    import torch
    import torch.distributed as dist

    print("== runtime ==")
    print("python:", sys.version.split()[0])
    print("platform:", platform.platform())
    print("torch:", torch.__version__)
    print("torch_file:", torch.__file__)
    print("torch_git_version:", torch.version.git_version)
    print("cxx11_abi:", torch._C._GLIBCXX_USE_CXX11_ABI)
    print("gloo:", dist.is_gloo_available(), "nccl:", dist.is_nccl_available())

    print("\n== source tree ==")
    print("source:", SOURCE)
    print("version.txt:", (SOURCE / "version.txt").read_text().strip())
    print("head:", git("rev-parse", "--short=12", "HEAD"))
    print("head_date:", git("show", "-s", "--format=%ci", "HEAD"))
    print("head_subject:", git("show", "-s", "--format=%s", "HEAD"))
    tracked = git("ls-files").splitlines()
    print("tracked_files:", len(tracked))
    print("python_files:", sum(p.endswith(".py") for p in tracked))
    print("cxx_files:", sum(p.endswith((".cpp", ".cc", ".c", ".h", ".hpp")) for p in tracked))
    print("markdown_files:", sum(p.endswith(".md") for p in tracked))

    print("\n== delta ==")
    wheel_git = torch.version.git_version
    head = git("rev-parse", "HEAD")
    print("wheel_matches_source_head:", wheel_git == head)
    if wheel_git != head:
        print("note: runtime wheel and /data/pytorch are different snapshots; cite source line anchors from the tree.")

    # Machine-readable summary for scripts/tests.
    summary = {
        "torch_version": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "source_version": (SOURCE / "version.txt").read_text().strip(),
        "source_head": head,
        "tracked_files": len(tracked),
    }
    print("\nJSON:", json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
