"""Ch 30 — 用 Python 自省和 collect_env 导航本机源码位置。"""
from __future__ import annotations

import inspect
import pathlib

import torch
from torch.utils import collect_env


def describe(label: str, obj: object) -> None:
    try:
        location = inspect.getsourcefile(obj)
        line = inspect.getsourcelines(obj)[1]
        print(f"{label}: {location}:{line}")
    except (TypeError, OSError) as exc:
        print(f"{label}: no Python source ({type(obj).__name__}, {type(exc).__name__})")


def main() -> None:
    targets = [
        ("torch.Tensor.__add__", torch.Tensor.__add__),
        ("torch.nn.Linear.forward", torch.nn.Linear.forward),
        ("torch.nn.Module._call_impl", torch.nn.Module._call_impl),
        ("torch.utils.collect_env.get_pretty_env_info", collect_env.get_pretty_env_info),
    ]
    for label, obj in targets:
        describe(label, obj)

    env_path = pathlib.Path(collect_env.__file__)
    lines = env_path.read_text().splitlines()
    print("collect_env lines:", len(lines))
    print("--- collect_env.py:932-945 ---")
    for number in range(932, 946):
        print(f"{number}: {lines[number - 1]}")

    pretty = collect_env.get_pretty_env_info().splitlines()
    print("--- get_pretty_env_info first 10 lines ---")
    for line in pretty[:10]:
        print(line)

    print("torch.add code object:", getattr(torch.add, "__code__", None))


if __name__ == "__main__":
    main()
