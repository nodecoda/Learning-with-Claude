from __future__ import annotations

import math

import torch
from torch import nn


def main() -> None:
    torch.manual_seed(0)
    kaiming = torch.empty(1000, 1000)
    nn.init.kaiming_normal_(kaiming, mode="fan_in", nonlinearity="relu")
    expected_kaiming = math.sqrt(2.0 / 1000)
    print(
        "kaiming mean/std:",
        round(kaiming.mean().item(), 6),
        round(kaiming.std(unbiased=False).item(), 5),
        "expected:",
        round(expected_kaiming, 5),
    )

    torch.manual_seed(0)
    xavier = torch.empty(1000, 1000)
    nn.init.xavier_uniform_(xavier)
    bound = math.sqrt(6.0 / (1000 + 1000))
    print(
        "xavier min/max/std:",
        round(xavier.min().item(), 5),
        round(xavier.max().item(), 5),
        round(xavier.std(unbiased=False).item(), 5),
        "bound:",
        round(bound, 5),
    )

    failures = [
        ("xavier 1d", lambda: nn.init.xavier_uniform_(torch.empty(3))),
        (
            "kaiming int32",
            lambda: nn.init.kaiming_normal_(torch.empty(3, 3, dtype=torch.int32)),
        ),
    ]
    for label, fn in failures:
        try:
            fn()
        except Exception as exc:
            print(f"{label}: {type(exc).__name__}: {str(exc).splitlines()[0]}")

    seq = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    print("sequential keys:", list(seq.state_dict()))
    print("sequential out:", tuple(seq(torch.randn(5, 3)).shape))
    module_list = nn.ModuleList([nn.Linear(3, 3), nn.ReLU(), nn.Linear(3, 2)])
    print("modulelist params:", [n for n, _ in module_list.named_parameters()])
    module_dict = nn.ModuleDict({"enc": nn.Linear(3, 4), "head": nn.Linear(4, 2)})
    print(
        "moduledict out:",
        tuple(module_dict["head"](module_dict["enc"](torch.randn(1, 3))).shape),
    )

    class Tied(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(3, 3, bias=False)
            self.b = nn.Linear(3, 3, bias=False)
            self.b.weight = self.a.weight

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.b(self.a(x))

    tied = Tied()
    state = tied.state_dict()
    print("tied same object:", tied.a.weight is tied.b.weight)
    print("named default:", [n for n, _ in tied.named_parameters()])
    print(
        "named no dedup:",
        [n for n, _ in tied.named_parameters(remove_duplicate=False)],
    )
    print(
        "state keys:",
        list(state),
        "shared ptr:",
        state["a.weight"].data_ptr() == state["b.weight"].data_ptr(),
    )


if __name__ == "__main__":
    main()
