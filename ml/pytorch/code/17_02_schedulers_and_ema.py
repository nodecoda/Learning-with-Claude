from __future__ import annotations

import warnings

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_avg_fn


class EMA:
    """对浮点参数/buffer 做指数滑动平均；非浮点 buffer（如计数器）直接复制。"""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self.frozen: dict[str, torch.Tensor] = {}
        for key, value in model.state_dict().items():
            if value.is_floating_point():
                self.shadow[key] = value.detach().clone().float()
            else:
                self.frozen[key] = value.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for key, value in model.state_dict().items():
            if key in self.shadow:
                self.shadow[key].mul_(self.decay).add_(value.detach().float(), alpha=1 - self.decay)
            else:
                self.frozen[key].copy_(value)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        restored = {}
        for key, value in model.state_dict().items():
            source = self.shadow[key] if key in self.shadow else self.frozen[key]
            restored[key] = source.to(dtype=value.dtype, device=value.device).clone()
        model.load_state_dict(restored)


def lrs(optimizer: torch.optim.Optimizer) -> list[float]:
    return [round(group["lr"], 6) for group in optimizer.param_groups]


def main() -> None:
    p = nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.SGD([p], lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    seq = []
    for _ in range(6):
        seq.append(round(opt.param_groups[0]["lr"], 5))
        p.grad = torch.ones(1)
        opt.step()
        sched.step()
    print("StepLR lr per step:", seq, "after 6 steps:", round(opt.param_groups[0]["lr"], 5))

    # 顺序反了：scheduler.step() 在 optimizer.step() 之前会触发 UserWarning
    p = nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.SGD([p], lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sched.step()
    print("wrong order warning:", str(caught[0].message).splitlines()[0])

    p = nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.SGD([p], lr=0.1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4, eta_min=0.01)
    seq = []
    for _ in range(6):
        seq.append(round(opt.param_groups[0]["lr"], 5))
        p.grad = torch.ones(1)
        opt.step()
        cosine.step()
    print("CosineAnnealingLR lr:", seq)

    p = nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.SGD([p], lr=0.1)
    onecycle = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=6)
    seq = []
    for _ in range(6):
        seq.append(round(opt.param_groups[0]["lr"], 6))
        p.grad = torch.ones(1)
        opt.step()
        onecycle.step()
    print("OneCycleLR lr:", seq)

    p = nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.SGD([p], lr=0.1)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)
    seq = []
    for metric in [1.0, 0.8, 0.8, 0.8, 0.9]:
        plateau.step(metric)
        seq.append(round(opt.param_groups[0]["lr"], 5))
    print("ReduceLROnPlateau lr:", seq)

    p = nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.SGD([p], lr=0.1)
    warmup = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: min(1.0, (step + 1) / 3))
    seq = []
    for _ in range(5):
        seq.append(round(opt.param_groups[0]["lr"], 5))
        p.grad = torch.ones(1)
        opt.step()
        warmup.step()
    print("warmup LambdaLR lr:", seq)

    # scheduler state_dict 保存/恢复后继续给出相同 lr 序列
    p1 = nn.Parameter(torch.tensor([1.0]))
    o1 = torch.optim.SGD([p1], lr=0.1)
    s1 = torch.optim.lr_scheduler.StepLR(o1, step_size=2, gamma=0.5)
    for _ in range(3):
        p1.grad = torch.ones(1)
        o1.step()
        s1.step()
    saved = {"opt": o1.state_dict(), "sched": s1.state_dict()}
    seq_a = []
    for _ in range(3):
        p1.grad = torch.ones(1)
        o1.step()
        s1.step()
        seq_a.append(round(o1.param_groups[0]["lr"], 5))

    p2 = nn.Parameter(torch.tensor([1.0]))
    o2 = torch.optim.SGD([p2], lr=0.9)
    s2 = torch.optim.lr_scheduler.StepLR(o2, step_size=1, gamma=0.1)
    o2.load_state_dict(saved["opt"])
    s2.load_state_dict(saved["sched"])
    seq_b = []
    for _ in range(3):
        p2.grad = torch.ones(1)
        o2.step()
        s2.step()
        seq_b.append(round(o2.param_groups[0]["lr"], 5))
    print("resume scheduler matches:", seq_a == seq_b, seq_a, seq_b)

    # EMA：手算验证两轮更新；非浮点 buffer 保持原值
    m = nn.Linear(2, 1)
    m.register_buffer("updates", torch.tensor(7, dtype=torch.long))
    with torch.no_grad():
        m.weight.fill_(2.0)
        m.bias.fill_(4.0)
    ema = EMA(m, decay=0.9)
    ema.update(m)
    with torch.no_grad():
        m.weight.fill_(12.0)
        m.bias.fill_(4.0)
    ema.update(m)
    print("EMA weight after 2 updates (0.9*2+0.1*12=3):", [round(v, 4) for v in ema.shadow["weight"][0].tolist()])
    with torch.no_grad():
        m.weight.fill_(99.0)
        m.updates.fill_(8)
    ema.copy_to(m)
    print("EMA copy_to weight:", [round(v, 4) for v in m.weight[0].tolist()], "non-float buffer keeps EMA snapshot (7):", m.updates.item())

    # 内置 torch.optim.swa_utils.AveragedModel + get_ema_avg_fn 可做同样的事（第一次 update 是覆盖）
    m2 = nn.Linear(1, 1)
    with torch.no_grad():
        m2.weight.fill_(2.0)
        m2.bias.fill_(1.0)
    ema2 = AveragedModel(m2, avg_fn=get_ema_avg_fn(0.9))
    ema2.update_parameters(m2)
    with torch.no_grad():
        m2.weight.fill_(12.0)
        m2.bias.fill_(1.0)
    ema2.update_parameters(m2)
    print("AveragedModel after 2 then 12:", ema2.module.weight.item(), "n_averaged:", ema2.n_averaged.item())


if __name__ == "__main__":
    main()
