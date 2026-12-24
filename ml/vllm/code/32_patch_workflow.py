#!/usr/bin/env python3
"""在临时副本上演示一次 vLLM 纯 Python 小 patch 的完整验证流程。

不修改 .scratch/vllm-src-v0.35.0 本身；所有写操作都发生在 TemporaryDirectory。

用法（仓库根目录）：
    LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
    TRITON_DEFAULT_BACKEND=cpu \
    .scratch/vllm-env/bin/python ml/vllm/code/32_patch_workflow.py
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TARGET_REL = "vllm/v1/core/sched/utils.py"

OLD_IMPORT = "import contextlib\n"
OLD_BLOCK = '''    if len(items_to_remove) == 1:
        # Fast path for single item removal (most common case)
        item = next(iter(items_to_remove))
        with contextlib.suppress(ValueError):
            lst.remove(item)
        return lst
'''
NEW_BLOCK = '''    if len(items_to_remove) == 1:
        # Fast path for single item removal (most common case)
        item = next(iter(items_to_remove))
        lst[:] = (entry for entry in lst if entry != item)
        return lst
'''

TEST_SOURCE = '''import importlib.util
import os
from pathlib import Path


def load_module():
    path = Path(os.environ["TARGET_SCHED_UTILS"])
    spec = importlib.util.spec_from_file_location("sched_utils_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_remove_all_removes_every_duplicate_in_place():
    mod = load_module()
    items = ["a", "b", "a", "c"]
    result = mod.remove_all(items, {"a"})
    assert result is items
    assert items == ["b", "c"]


def test_remove_all_absent_item_is_noop():
    mod = load_module()
    items = ["a", "b"]
    result = mod.remove_all(items, {"z"})
    assert result is items
    assert items == ["a", "b"]


def test_remove_all_multiple_targets_returns_new_list():
    mod = load_module()
    items = ["a", "b", "c", "a"]
    result = mod.remove_all(items, {"a", "c"})
    assert result is not items
    assert result == ["b"]
    assert items == ["a", "b", "c", "a"]


def test_remove_all_empty_set_returns_original():
    mod = load_module()
    items = ["a", "b"]
    result = mod.remove_all(items, set())
    assert result is items
    assert items == ["a", "b"]
'''


def make_patched(source_text: str) -> str:
    if OLD_IMPORT not in source_text or OLD_BLOCK not in source_text:
        raise RuntimeError("v0.35.0 目标代码块与脚本预期不一致；先用 grep 核对源码再改脚本")
    patched = source_text.replace(OLD_IMPORT, "", 1)
    return patched.replace(OLD_BLOCK, NEW_BLOCK, 1)


def run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return proc.returncode, proc.stdout.strip()


def run_pytest(workdir: Path, target: Path) -> tuple[int, str]:
    env = os.environ.copy()
    env["TARGET_SCHED_UTILS"] = str(target)
    code, out = run(
        [sys.executable, "-m", "pytest", "test_remove_all.py", "-q", "-p", "no:cacheprovider"],
        cwd=workdir,
        env=env,
    )
    summary = [line for line in out.splitlines() if line.strip()]
    return code, summary[-1] if summary else out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default=".scratch/vllm-src-v0.35.0")
    args = parser.parse_args()

    src = Path(args.src).resolve()
    target = src / TARGET_REL
    if not target.is_file():
        print(f"[error] 找不到目标文件: {target}", file=sys.stderr)
        return 2

    original_bytes = target.read_bytes()
    original_digest = hashlib.sha256(original_bytes).hexdigest()[:12]
    original_text = original_bytes.decode("utf-8")
    patched_text = make_patched(original_text)

    diff = "".join(
        difflib.unified_diff(
            original_text.splitlines(keepends=True),
            patched_text.splitlines(keepends=True),
            fromfile=f"a/{TARGET_REL}",
            tofile=f"b/{TARGET_REL}",
        )
    )

    with tempfile.TemporaryDirectory(prefix="vllm-patch-demo-") as tmp:
        workdir = Path(tmp)
        work_target = workdir / TARGET_REL
        work_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, work_target)

        (workdir / "test_remove_all.py").write_text(TEST_SOURCE, encoding="utf-8")
        patch_path = workdir / "0001-remove-all-duplicates.patch"
        patch_path.write_text(diff, encoding="utf-8")

        print(f"== 1) diff（{TARGET_REL}）==")
        print(diff)
        print(f"patch file: {patch_path.name}  bytes={len(diff.encode('utf-8'))}")

        print("== 2) 旧代码先跑测试（负例应失败）==")
        old_code, old_summary = run_pytest(workdir, work_target)
        print(f"pytest exit={old_code}  {old_summary}")

        print("== 3) patch --dry-run 与正式应用 ==")
        dry_code, dry_out = run(["patch", "--dry-run", "-p1", "-i", str(patch_path)], cwd=workdir)
        print(f"dry-run exit={dry_code}  {dry_out}")
        apply_code, apply_out = run(["patch", "-p1", "-i", str(patch_path)], cwd=workdir)
        print(f"apply   exit={apply_code}  {apply_out}")

        print("== 4) 语法检查（py_compile）==")
        compile_code, compile_out = run(
            [sys.executable, "-m", "py_compile", str(work_target)], cwd=workdir
        )
        print(f"py_compile exit={compile_code}  {compile_out or 'ok (no output)'}")

        print("== 5) 新代码再跑测试（应通过）==")
        new_code, new_summary = run_pytest(workdir, work_target)
        print(f"pytest exit={new_code}  {new_summary}")

    after_digest = hashlib.sha256(target.read_bytes()).hexdigest()[:12]
    print("== 6) 源码树只读检查 ==")
    print(f"target sha256[:12] before={original_digest} after={after_digest} untouched={original_digest == after_digest}")

    ok = (old_code != 0) and (new_code == 0) and (dry_code == 0) and (apply_code == 0) and (compile_code == 0)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
