#!/usr/bin/env python3
"""Analyze recent commit shapes in the local PyTorch source tree.

This is the local, reproducible part of the maintainer "why small PRs win"
argument. GitHub issue/PR counts are a separate dated snapshot, not computed here.
"""
from __future__ import annotations

import collections
import re
import statistics
import subprocess
from pathlib import Path

SOURCE = Path("/data/pytorch")


def main() -> None:
    raw = subprocess.check_output(
        [
            "git", "-C", str(SOURCE), "log", "--since=90.days", "--no-merges",
            "--shortstat", "--pretty=format:@@%h@@%s",
        ],
        text=True,
    )
    commits: list[dict[str, object]] = []
    cur: dict[str, object] | None = None
    for line in raw.splitlines():
        if line.startswith("@@"):
            if cur is not None:
                commits.append(cur)
            _, short, subject = line.split("@@", 2)
            cur = {"hash": short, "subject": subject, "files": 0, "ins": 0, "del": 0}
        elif "changed" in line and cur is not None:
            m = re.search(
                r"(\d+) files? changed(?:, (\d+) insertions?\(\+\))?(?:, (\d+) deletions?\(-\))?",
                line,
            )
            if m:
                cur["files"] = int(m.group(1))
                cur["ins"] = int(m.group(2) or 0)
                cur["del"] = int(m.group(3) or 0)
    if cur is not None:
        commits.append(cur)
    commits = [c for c in commits if c["files"]]

    n = len(commits)
    small = [c for c in commits if c["files"] <= 3 and c["ins"] + c["del"] <= 80]
    one = [c for c in commits if c["files"] == 1]
    prefixes = collections.Counter()
    for c in commits:
        m = re.match(r"\[([^\]]+)\]", str(c["subject"]))
        if m:
            prefixes[m.group(1)] += 1

    print("source:", SOURCE)
    print("window: last 90 days, non-merge commits")
    print("commits:", n)
    print("avg_files:", round(sum(int(c['files']) for c in commits) / n, 1))
    print("median_files:", statistics.median(int(c['files']) for c in commits))
    print("median_changed_lines:", statistics.median(int(c['ins']) + int(c['del']) for c in commits))
    print("small_files_le_3_lines_le_80:", len(small), f"({len(small)/n*100:.1f}%)")
    print("one_file_commits:", len(one), f"({len(one)/n*100:.1f}%)")
    print("top_subject_prefixes:")
    for prefix, count in prefixes.most_common(12):
        print(f"  {prefix:24s} {count}")


if __name__ == "__main__":
    main()
