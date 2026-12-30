#!/usr/bin/env python3
"""Inspect test harness definitions without requiring optional test dependencies.

The local torch 2.16.0+cpu venv does not ship `expecttest`, so importing
`torch.testing._internal.common_utils` fails. Maintainers often need to read the
framework first; this script parses the source tree instead.
"""
from __future__ import annotations

import ast
from pathlib import Path

SOURCE = Path("/data/pytorch")
FILES = {
    "TestCase": SOURCE / "torch/testing/_internal/common_utils.py",
    "run_tests": SOURCE / "torch/testing/_internal/common_utils.py",
    "instantiate_device_type_tests": SOURCE / "torch/testing/_internal/common_device_type.py",
    "OpInfo": SOURCE / "torch/testing/_internal/opinfo/core.py",
}


def find_def(path: Path, name: str) -> tuple[int, str] | None:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node.lineno, type(node).__name__
    return None


def main() -> None:
    print("source:", SOURCE)
    for name, path in FILES.items():
        hit = find_def(path, name)
        print(f"{name:32s} {path.relative_to(SOURCE)}:{hit[0] if hit else '?'} ({hit[1] if hit else 'missing'})")
    print("test/REVIEW.md:", (SOURCE / "test/REVIEW.md").exists())
    print("note: runtime venv lacks expecttest; importing common_utils fails, so read before running.")
    try:
        import expecttest  # noqa: F401
        print("expecttest: available")
    except Exception as exc:
        print("expecttest: missing ->", type(exc).__name__)


if __name__ == "__main__":
    main()
