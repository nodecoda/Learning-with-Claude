from __future__ import annotations

import torch
from torch import nn


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 2)
        self.register_buffer("scale", torch.tensor([1.0, 2.0]))


def main() -> None:
    torch.manual_seed(0)
    net = Net()
    state = net.state_dict()
    print("keys:", list(state))
    print("types:", {k: type(v).__name__ for k, v in state.items()})
    print("requires_grad:", {k: v.requires_grad for k, v in state.items()})
    print(
        "shares storage:",
        state["lin.weight"].data_ptr() == net.lin.weight.data_ptr(),
    )
    keep = net.state_dict(keep_vars=True)
    print(
        "keep_vars:",
        isinstance(keep["lin.weight"], nn.Parameter),
        keep["lin.weight"].requires_grad,
    )

    before = net.lin.weight.detach().clone()
    state["lin.weight"].add_(10.0)
    print(
        "mutate state changes model:",
        not torch.equal(net.lin.weight, before),
        round(before[0, 0].item(), 4),
        round(net.lin.weight[0, 0].item(), 4),
    )

    copied = Net()
    original_param = copied.lin.weight
    copied.load_state_dict(state)
    print("copy load keeps Parameter object:", copied.lin.weight is original_param)

    assigned = Net()
    old_param = assigned.lin.weight
    assigned.load_state_dict(state, assign=True)
    print("assign replaces Parameter:", assigned.lin.weight is not old_param)
    print(
        "assign shares checkpoint storage:",
        assigned.lin.weight.data_ptr() == state["lin.weight"].data_ptr(),
    )

    linear = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(linear.parameters(), lr=1.0)
    old_linear_weight = linear.weight
    linear.load_state_dict(
        {"weight": torch.full((1, 2), 10.0), "bias": torch.zeros(1)},
        assign=True,
    )
    print(
        "optimizer holds old param:",
        optimizer.param_groups[0]["params"][0] is old_linear_weight,
        "model still holds old:",
        linear.weight is old_linear_weight,
    )


if __name__ == "__main__":
    main()
