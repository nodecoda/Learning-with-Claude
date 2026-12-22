"""Ch 30 — 检查本机 torch wheel 里实际包含什么、缺少什么。"""
from __future__ import annotations

import importlib.metadata as md
import importlib.util
import pathlib
from collections import Counter

import torch


def count_files(root: pathlib.Path, pattern: str) -> int:
    return sum(1 for _ in root.rglob(pattern))


def main() -> None:
    torch_root = pathlib.Path(torch.__file__).parent
    site_root = torch_root.parent
    print("python:", __import__("sys").version.split()[0])
    print("torch:", torch.__version__)
    print("torch.__file__:", torch.__file__)
    print("torch._C.__file__:", torch._C.__file__)
    print("torch root entries:", len(list(torch_root.iterdir())))

    spec = importlib.util.find_spec("torchgen")
    print("torchgen spec:", spec.origin if spec else None)
    yaml_path = pathlib.Path(spec.origin).parent / "packaged/ATen/native/native_functions.yaml" if spec else None
    print("packaged native_functions.yaml:", yaml_path, "exists=", bool(yaml_path and yaml_path.exists()))
    if yaml_path and yaml_path.exists():
        print("packaged yaml bytes:", yaml_path.stat().st_size)
    print("native_functions.yaml under torch/:", len(list(torch_root.rglob("native_functions.yaml"))))
    print("torch/csrc entries:", [str(p.relative_to(torch_root)) for p in (torch_root / "csrc").rglob("*")])

    include = torch_root / "include"
    print("headers under torch/include:", count_files(include, "*.h"))
    print("shared objects under torch/lib:", len(list((torch_root / "lib").glob("*.so*"))))
    print("python files under torch:", count_files(torch_root, "*.py"))
    test_files = [p for p in (torch_root / "test").glob("*") if p.is_file()]
    elf_files = [p for p in test_files if p.read_bytes()[:4] == b"\x7fELF"]
    print("ELF files under torch/test:", len(elf_files), "/", len(test_files))
    print("test/test_ops.py in wheel:", (torch_root / "test/test_ops.py").exists())
    print("opinfo core in wheel:", (torch_root / "testing/_internal/opinfo/core.py").exists())

    dist = md.distribution("torch")
    files = [str(f) for f in (dist.files or [])]
    prefixes = Counter(f.split("/")[0] for f in files)
    print("installed metadata files:", len(files))
    print("top-level distribution prefixes:", prefixes.most_common(4))

    if yaml_path:
        text = yaml_path.read_text()
        pos = text.find("- func: add.Tensor(")
        print("--- add.Tensor in packaged YAML ---")
        for line in text[pos : pos + 380].splitlines()[:9]:
            print(line)

    add_header = include / "ATen/ops/add.h"
    lines = add_header.read_text().splitlines()
    print("--- generated header lines ---")
    for number in (4, 26, 27, 28):
        print(f"{number}: {lines[number - 1]}")

    try:
        import torchgen.gen  # noqa: F401
    except Exception as exc:
        print("import torchgen.gen:", type(exc).__name__, str(exc))


if __name__ == "__main__":
    main()
