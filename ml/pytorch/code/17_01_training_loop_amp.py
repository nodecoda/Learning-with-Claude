from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def make_model(p_dropout: float = 0.2) -> nn.Module:
    return nn.Sequential(
        nn.Linear(6, 16),
        nn.ReLU(),
        nn.Dropout(p_dropout),
        nn.Linear(16, 3),
    )


def grad_snapshot(model: nn.Module) -> list[torch.Tensor]:
    return [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]


def main() -> None:
    torch.manual_seed(0)
    X = torch.randn(32, 6)
    true_w = torch.randn(6, 3)
    y = (X @ true_w).argmax(dim=1)
    loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=False)

    # 1) 训练循环骨架：train 模式、zero_grad、forward/loss/backward、clip、step、item
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
    model.train()
    first_loss = None
    for step, (xb, yb) in enumerate(loader):
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        loss.backward()
        pre_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        if step == 0:
            first_loss = loss.item()
        print(f"step={step} loss={loss.item():.4f} logits.dtype={logits.dtype} loss.dtype={loss.dtype} pre_clip_norm={pre_clip.item():.4f}")
    print("first loss (python float):", round(first_loss, 4))

    # 2) train vs eval + Dropout，以及验证用 no_grad
    model.eval()
    with torch.no_grad():
        v1 = model(X[:4])
        v2 = model(X[:4])
    model.train()
    t1 = model(X[:4])
    t2 = model(X[:4])
    print("eval deterministic:", torch.equal(v1, v2), "train stochastic:", not torch.equal(t1, t2), "eval dropout.training:", model[2].training)

    # 3) CPU bf16 autocast：logits/loss dtype，以及参数与梯度仍是 fp32
    model.eval()  # 关掉 Dropout，下面的 bf16/fp32 数值差才不混入随机 mask
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits_bf16 = model(X[:8])
        loss_bf16 = F.cross_entropy(logits_bf16, y[:8])
    print("autocast logits:", logits_bf16.dtype, "loss:", loss_bf16.dtype, "weight:", model[0].weight.dtype)
    loss_bf16.backward()
    print("grad dtype under autocast:", model[0].weight.grad.dtype)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        l_bf = F.cross_entropy(model(X[:8]), y[:8])
    l_fp = F.cross_entropy(model(X[:8]), y[:8])
    print("bf16 loss vs fp32 loss:", round(l_bf.item(), 5), round(l_fp.item(), 5), "abs diff:", round(abs(l_bf.item() - l_fp.item()), 5))

    # 4) 梯度累积：2 x micro-batch(4) + loss/2 应等于一次 batch(8) 的梯度
    # 注意：这里用 p_dropout=0 的模型，保证两个 micro-batch 与 full batch 的 forward 确定性一致
    torch.manual_seed(1)
    base = make_model(p_dropout=0.0)
    m_full = copy.deepcopy(base)
    m_acc = copy.deepcopy(base)
    m_bad = copy.deepcopy(base)
    opt_full = torch.optim.SGD(m_full.parameters(), lr=0.1)
    opt_acc = torch.optim.SGD(m_acc.parameters(), lr=0.1)
    xb, yb = X[:8], y[:8]

    m_full.zero_grad(set_to_none=True)
    F.cross_entropy(m_full(xb), yb).backward()
    full_grads = grad_snapshot(m_full)
    opt_full.step()

    m_acc.zero_grad(set_to_none=True)
    for i in range(2):
        micro_loss = F.cross_entropy(m_acc(xb[i * 4:(i + 1) * 4]), yb[i * 4:(i + 1) * 4])
        (micro_loss / 2).backward()
    acc_grads = grad_snapshot(m_acc)
    max_diff = max((a - b).abs().max().item() for a, b in zip(full_grads, acc_grads))
    opt_acc.step()
    param_diff = max((p - q).abs().max().item() for p, q in zip(m_full.parameters(), m_acc.parameters()))
    print("accum grads max diff:", round(max_diff, 8), "param diff after step:", round(param_diff, 8))

    # 忘记除 accum_steps 时，梯度总范数约放大 2 倍
    m_bad.zero_grad(set_to_none=True)
    for i in range(2):
        F.cross_entropy(m_bad(xb[i * 4:(i + 1) * 4]), yb[i * 4:(i + 1) * 4]).backward()
    bad_grads = grad_snapshot(m_bad)
    bad_norm = torch.sqrt(sum(g.pow(2).sum() for g in bad_grads))
    full_norm = torch.sqrt(sum(g.pow(2).sum() for g in full_grads))
    print("forgot divide: total grad norm ratio:", round((bad_norm / full_norm).item(), 4))

    # 5) clip_grad_norm_ 返回值与截断后范数
    p = nn.Parameter(torch.zeros(3))
    p.grad = torch.tensor([3.0, 4.0, 0.0])
    ret = torch.nn.utils.clip_grad_norm_([p], max_norm=2.0)
    print("clip ret norm:", ret.item(), "clipped grad:", [round(v, 4) for v in p.grad.tolist()], "after norm:", round(p.grad.norm().item(), 4))

    # 6) GradScaler 在 CPU 上可构造且 enabled；bf16 不需要 loss scaling
    scaler = torch.amp.GradScaler("cpu")
    print("CPU GradScaler enabled:", scaler.is_enabled(), "initial scale:", scaler.get_scale())


if __name__ == "__main__":
    main()
