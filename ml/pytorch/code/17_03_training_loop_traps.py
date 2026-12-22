from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn


def main() -> None:
    torch.manual_seed(0)

    # 1) 忘记 zero_grad：梯度累加，第二步更新幅度变大
    m = nn.Linear(2, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    x = torch.tensor([[1.0, 1.0]])
    y = torch.tensor([[1.0]])
    m.zero_grad(set_to_none=True)
    F.mse_loss(m(x), y).backward()
    g1 = m.weight.grad.clone()
    opt.step()
    F.mse_loss(m(x), y).backward()
    g2_without_zero = m.weight.grad.clone()
    m.zero_grad(set_to_none=True)
    F.mse_loss(m(x), y).backward()
    g2_fresh = m.weight.grad.clone()
    print("grad step1:", [round(v, 4) for v in g1[0].tolist()])
    print(
        "grad step2 no zero = old + fresh:",
        [round(v, 4) for v in g2_without_zero[0].tolist()],
        "fresh:",
        [round(v, 4) for v in g2_fresh[0].tolist()],
        "sum matches:",
        torch.allclose(g2_without_zero, g1 + g2_fresh, atol=1e-6),
    )

    # 2) 把 loss 张量直接累加并每步 backward，第二次会复用旧图
    px = torch.tensor([1.0], requires_grad=True)
    pw = torch.tensor([2.0], requires_grad=True)
    running = 0.0
    try:
        for i in range(2):
            running = running + (pw * px * (i + 1)).sum()
            running.backward()
    except RuntimeError as exc:
        print("accumulated tensor backward error:", str(exc).splitlines()[0])

    # 验证集把 loss 累加到张量：虽然不 backward，也一直持有每批计算图
    val_total = torch.tensor(0.0)
    for i in range(3):
        loss_i = (pw * (i + 1)).sum()
        val_total = val_total + loss_i
    print("val_total keeps graph:", val_total.grad_fn is not None, "type:", type(val_total.grad_fn).__name__)
    detached_total = 0.0
    for i in range(3):
        detached_total += (pw * (i + 1)).sum().item()
    print("python float total:", round(detached_total, 4), type(detached_total).__name__)

    # 3) 验证忘记 eval()：Dropout 仍生效，结果不可复现；且 BatchNorm 会改 running stats
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Dropout(0.5), nn.Linear(8, 2))
    xb = torch.randn(4, 4)
    model.train()
    with torch.no_grad():
        a1, a2 = model(xb), model(xb)
    print("train-mode validation deterministic:", torch.equal(a1, a2), "dropout.training:", model[2].training)
    before = model[1].running_mean.clone()
    with torch.no_grad():
        _ = model(xb)
    changed = not torch.equal(before, model[1].running_mean)
    model.eval()
    with torch.no_grad():
        e1, e2 = model(xb), model(xb)
    print("eval-mode validation deterministic:", torch.equal(e1, e2), "train() updated running_mean:", changed)

    # 4) clip 在 optimizer.step() 之后：梯度被截断了但参数已经用未截断梯度更新过
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1.0)
    p.grad = torch.tensor([10.0])
    before_step = p.item()
    opt.step()
    returned = torch.nn.utils.clip_grad_norm_([p], max_norm=1.0)
    print("clip after step: p moved by", round(p.item() - before_step, 2), "returned norm:", returned.item(), "grad now:", p.grad.item())

    # 5) loss.item() 与 loss 张量的区别：是否需要保留计算图
    loss = (torch.tensor([2.0, 3.0], requires_grad=True) * 2).sum()
    print("loss:", loss, "requires_grad:", loss.requires_grad, "grad_fn:", type(loss.grad_fn).__name__, "item type:", type(loss.item()).__name__)

    # 6) 默认 GradScaler 在无 CUDA 机器上自动禁用并警告
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scaler = torch.amp.GradScaler()
    print("default GradScaler enabled:", scaler.is_enabled(), "warning:", str(caught[0].message).splitlines()[0] if caught else "none")


if __name__ == "__main__":
    main()
