#!/usr/bin/env python3
"""Static QA for the PyTorch maintainer course.

Checks:
- expected file set
- relative Markdown links resolve
- `path:line` source anchors resolve under /data/pytorch (or the repo)
- line counts / a small forbidden-word list
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
COURSE = ROOT / "ml/pytorch_maintainer"
SOURCE = Path("/data/pytorch")

EXPECTED = ["README.md"]
EXPECTED += [f"{i:02d}-{name}.md" for i, name in enumerate([
    "environment-and-evidence-baseline", "repo-map-and-architecture",
    "issue-pr-lifecycle-and-maintainer-protocol", "build-codegen-and-test-entrypoints",
    "native-functions-yaml-and-torchgen", "aten-operator-implementation-path",
    "dispatcher-internals", "tensor-tensorimpl-and-python-bridge",
    "operator-registration-and-custom-ops", "autograd-graph-model",
    "autograd-engine", "python-autograd-functorch-and-hooks",
    "memory-allocator-device-and-stream", "core-bug-hunting-and-minimal-repro",
    "nn-module-protocols-and-python-frontend", "serialization-weights-only-and-bc",
    "dynamo-fx-fake-tensor-and-export", "aot-autograd-inductor-and-compile",
    "distributed-c10d-ddp-fsdp-dtensor", "testing-infrastructure-and-opinfo",
    "writing-regression-tests-maintainers-trust", "ci-lint-build-failure-triage",
    "backward-compatibility-and-deprecation", "pr-shape-description-and-review",
    "reviewing-code-as-a-maintainer", "contribution-strategy-and-issue-landscape",
    "case-study-aten-inductor-correctness", "case-study-dynamo-protocol-parity",
    "case-study-c10d-serialization-and-bc", "maintainer-judgment-and-community-health",
    "first-five-prs-roadmap", "full-course-source-map-and-recap",
])]
EXPECTED += [
    "practice-a-upstream-archaeology-dossier.md",
    "practice-b-trace-and-register-an-operator.md",
    "practice-c-core-bug-source-hunt.md",
    "practice-d-cross-subsystem-trace.md",
    "practice-e-pr-review-simulation.md",
    "final-project-issue-to-pr-ready-patch.md",
]

FORBIDDEN = ["just ", "simply", "trivially", "obviously", "easily", "只需要", "很简单", "显然"]

LINK_RE = re.compile(r"\]\(\./([^)#]+)\)")
ANCHOR_RE = re.compile(r"`([A-Za-z0-9_./-]+\.(?:py|cpp|cc|h|hpp|md|yaml|yml|sh|toml)):([0-9][0-9/\-,]*)`")


def resolve_source(path: str) -> Path | None:
    for base in (SOURCE, ROOT):
        p = base / path
        if p.is_file():
            return p
    return None


def main() -> int:
    problems: list[str] = []
    missing = [f for f in EXPECTED if not (COURSE / f).exists()]
    if missing:
        problems.append("missing files: " + ", ".join(missing))

    total_lines = 0
    for path in sorted(COURSE.glob("*.md")):
        text = path.read_text()
        lines = text.splitlines()
        total_lines += len(lines)
        if path.name != "README.md" and len(lines) < 200:
            problems.append(f"short chapter ({len(lines)} lines): {path.name}")
        for m in LINK_RE.finditer(text):
            target = m.group(1)
            if target.startswith("http"):
                continue
            if not (COURSE / target).exists():
                problems.append(f"broken link in {path.name}: ./{target}")
        for m in ANCHOR_RE.finditer(text):
            src, line_spec = m.group(1), m.group(2)
            src_path = resolve_source(src)
            if src_path is None:
                problems.append(f"unknown source anchor in {path.name}: {src}:{line_spec}")
                continue
            nlines = len(src_path.read_text(errors="replace").splitlines())
            line_nos = [int(x) for x in re.findall(r"\d+", line_spec)]
            if any(n < 1 or n > nlines for n in line_nos):
                problems.append(f"line out of range in {path.name}: {src}:{line_spec} (max {nlines})")
            for a, b in re.findall(r"(\d+)-(\d+)", line_spec):
                if int(a) > int(b):
                    problems.append(f"reversed line range in {path.name}: {src}:{line_spec}")
        for word in FORBIDDEN:
            if word in text:
                problems.append(f"forbidden word {word!r} in {path.name}")

    print(f"files={len(list(COURSE.glob('*.md')))}/{len(EXPECTED)} total_lines={total_lines}")
    if problems:
        print(f"problems={len(problems)}")
        for p in problems[:100]:
            print("-", p)
        return 1
    print("problems=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
