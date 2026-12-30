#!/usr/bin/env python3
"""Parse native_functions.yaml with torchgen and inspect a few operator entries.

Run with system Python (which has PyYAML) and the source tree on PYTHONPATH:
    PYTHONPATH=/data/pytorch /usr/bin/python3 ml/pytorch_maintainer/code/02_probe_native_functions.py
"""
from __future__ import annotations

from collections import Counter
import sys
from pathlib import Path

SOURCE = Path("/data/pytorch")


def main() -> None:
    try:
        import yaml  # noqa: F401
        from torchgen.gen import parse_native_yaml
    except Exception as exc:
        print("missing dependency:", type(exc).__name__, exc)
        print("hint: PYTHONPATH=/data/pytorch /usr/bin/python3 <this script>")
        sys.exit(1)

    parsed = parse_native_yaml(
        str(SOURCE / "aten/src/ATen/native/native_functions.yaml"),
        str(SOURCE / "aten/src/ATen/native/tags.yaml"),
    )
    print("native_functions:", len(parsed.native_functions))
    print("backend_indices:", len(parsed.backend_indices))
    print("dispatch_keys:", ", ".join(sorted(k.name for k in parsed.backend_indices)))

    structured = [f for f in parsed.native_functions if f.structured]
    delegates = [f for f in parsed.native_functions if f.structured_delegate]
    manual = [f for f in parsed.native_functions if f.manual_kernel_registration]
    print("structured:", len(structured), "with_delegate:", len(delegates), "manual_kernel_registration:", len(manual))

    variants = Counter()
    for f in parsed.native_functions:
        for v in f.variants:
            variants[v.name] += 1
    print("variants:", dict(variants))

    print("\n== example: add.Tensor ==")
    for f in parsed.native_functions:
        if str(f.func.name) == "add.Tensor":
            print("schema:", f.func)
            print("structured:", f.structured, "structured_delegate:", f.structured_delegate)
            print("variants:", sorted(v.name for v in f.variants))
            print("tags:", sorted(str(t) for t in f.tags))
            break

    print("\n== example: structured entries ==")
    for f in structured[:8]:
        print("-", f.func.name, "delegate=", f.structured_delegate)


if __name__ == "__main__":
    main()
