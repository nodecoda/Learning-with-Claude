from __future__ import annotations

import torch
from torch import nn


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(2, 2)
        self.b = nn.Linear(2, 2)


class Wrapped(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.module = nn.Linear(2, 1)


def one_line(exc: Exception) -> str:
    return " ".join(str(exc).split())


def main() -> None:
    model = Net()
    good = model.state_dict()

    missing = {k: v for k, v in good.items() if k != "b.bias"}
    try:
        model.load_state_dict(missing)
    except Exception as exc:
        print("missing:", type(exc).__name__, one_line(exc))

    unexpected = dict(good)
    unexpected["extra.weight"] = torch.ones(1)
    try:
        model.load_state_dict(unexpected)
    except Exception as exc:
        print("unexpected:", type(exc).__name__, one_line(exc))

    both = dict(missing)
    both["extra.weight"] = torch.ones(1)
    result = model.load_state_dict(both, strict=False)
    print(
        "strict=False:",
        type(result).__name__,
        result.missing_keys,
        result.unexpected_keys,
    )

    wrong_shape = dict(good)
    wrong_shape["a.weight"] = torch.ones(3, 3)
    try:
        model.load_state_dict(wrong_shape, strict=False)
    except Exception as exc:
        print("shape:", type(exc).__name__, one_line(exc))

    print("wrapped keys:", list(Wrapped().state_dict()))


if __name__ == "__main__":
    main()
