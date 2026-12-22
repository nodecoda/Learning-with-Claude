"""Ch 11 experiment 3: anomaly detection errors and grad_fn graph walk."""

from __future__ import annotations

import warnings
from collections import deque

import torch


def describe_graph(root: torch.autograd.graph.Node) -> None:
    queue = deque([(root, 0)])
    seen = {id(root)}
    while queue:
        node, depth = queue.popleft()
        print("  " * depth + f"- {node.name()}")
        for child, _ in node.next_functions:
            if child is not None and id(child) not in seen:
                seen.add(id(child))
                queue.append((child, depth + 1))


def print_caught(label: str, caught, exc: RuntimeError) -> None:
    print(f"{label}: {type(exc).__name__}")
    print("  message:", str(exc).splitlines()[0])
    if caught:
        lines = str(caught[0].message).splitlines()
        print("  warning:", lines[0])
        file_lines = [ln.strip() for ln in lines if ln.strip().startswith("File ")]
        if file_lines:
            print("  forward:", file_lines[-1].rsplit("/", 1)[-1])


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, requires_grad=True)
    h = (x @ x.T).relu()
    y = h.exp().sum()
    print("root:", y.grad_fn.name())
    describe_graph(y.grad_fn)

    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch.autograd.set_detect_anomaly(True):
                a = torch.tensor([1.0, 2.0], requires_grad=True)
                scale = torch.tensor([float("nan"), 1.0])
                loss = (a * scale).sum()
                loss.backward()
    except RuntimeError as exc:
        print_caught("nan", caught, exc)

    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch.autograd.set_detect_anomaly(True):
                b = torch.randn(2, 3, requires_grad=True)
                t = b * 2
                c = torch.sin(t)
                t.add_(1)
                c.sum().backward()
    except RuntimeError as exc:
        print_caught("inplace", caught, exc)


if __name__ == "__main__":
    main()
