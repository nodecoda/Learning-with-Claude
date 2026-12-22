from __future__ import annotations

import torch


def show(label: str, fn) -> None:
    try:
        fn()
        print(f"{label}: NO ERROR")
    except Exception as exc:
        print(f"{label}: {type(exc).__name__}: {str(exc).splitlines()[0]}")


def main() -> None:
    one = lambda: torch.nn.Parameter(torch.ones(1))  # noqa: E731
    show("empty params", lambda: torch.optim.SGD([], lr=0.1))
    show("negative lr", lambda: torch.optim.SGD([one()], lr=-0.1))
    show("negative momentum", lambda: torch.optim.SGD([one()], lr=0.1, momentum=-1))
    show("nesterov without momentum", lambda: torch.optim.SGD([one()], lr=0.1, nesterov=True))
    show("nesterov with dampening", lambda: torch.optim.SGD([one()], lr=0.1, momentum=0.9, dampening=0.1, nesterov=True))
    show("negative weight_decay", lambda: torch.optim.SGD([one()], lr=0.1, weight_decay=-1))
    show("non-leaf tensor", lambda: torch.optim.SGD([torch.ones(2, requires_grad=True) * 2], lr=0.1))
    show("beta=1.0", lambda: torch.optim.Adam([one()], lr=0.1, betas=(1.0, 0.999)))
    show("negative eps", lambda: torch.optim.AdamW([one()], eps=-1.0))

    # load_state_dict 参数组数量不匹配
    src = torch.optim.SGD([one()], lr=0.1).state_dict()
    dst = torch.optim.SGD([one(), one()], lr=0.1)
    show("load_state_dict group size mismatch", lambda: dst.load_state_dict(src))

    # step() 前没有梯度：静默跳过（不报错），但也不会创建状态
    p = one()
    opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
    opt.step()
    print("step without grad leaves param/state:", p.item(), list(opt.state.keys()))


if __name__ == "__main__":
    main()
