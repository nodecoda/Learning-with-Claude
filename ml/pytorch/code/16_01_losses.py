from __future__ import annotations

import torch
import torch.nn.functional as F


def show_error(label: str, fn) -> None:
    try:
        fn()
    except Exception as exc:
        print(f"{label}: {type(exc).__name__}: {str(exc).splitlines()[0]}")


def main() -> None:
    torch.manual_seed(0)
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 1.2, 0.3], [0.0, 0.0, 0.0]])
    target = torch.tensor([0, 2, 1])

    ce = F.cross_entropy(logits, target)
    log_probs = F.log_softmax(logits, dim=1)
    manual = -log_probs[torch.arange(3), target].mean()
    print("logits shape:", tuple(logits.shape), "target:", target.tolist(), "dtype:", target.dtype)
    print("cross_entropy:", round(ce.item(), 7), "manual:", round(manual.item(), 7), "close:", torch.allclose(ce, manual))

    print("per-sample (reduction='none'):", [round(v, 6) for v in F.cross_entropy(logits, target, reduction="none").tolist()])
    print("sum:", round(F.cross_entropy(logits, target, reduction="sum").item(), 6))

    t_ignore = torch.tensor([0, -100, 1])
    ign = F.cross_entropy(logits, t_ignore, ignore_index=-100)
    kept = torch.stack([F.cross_entropy(logits[0:1], t_ignore[0:1]), F.cross_entropy(logits[2:3], t_ignore[2:3])]).mean()
    print("ignore_index:", round(ign.item(), 6), "manual kept mean:", round(kept.item(), 6), "close:", torch.allclose(ign, kept))

    ls = F.cross_entropy(logits, target, label_smoothing=0.1)
    C = logits.shape[1]
    target_dist = torch.full((3, C), 0.1 / C)
    target_dist[torch.arange(3), target] += 0.9
    manual_ls = -(log_probs * target_dist).sum(dim=1).mean()
    print("label_smoothing=0.1:", round(ls.item(), 7), "manual:", round(manual_ls.item(), 7), "close:", torch.allclose(ls, manual_ls))

    weights = torch.tensor([1.0, 2.0, 0.5])
    weighted = F.cross_entropy(logits, target, weight=weights, reduction="none")
    print("weighted per-sample:", [round(v, 6) for v in weighted.tolist()])

    double_softmax = F.cross_entropy(F.softmax(logits, dim=1), target)
    print("logits loss:", round(ce.item(), 6), "softmax-then-CE loss:", round(double_softmax.item(), 6))

    show_error("float target", lambda: F.cross_entropy(logits, target.float()))
    show_error("out-of-bounds target", lambda: F.cross_entropy(logits, torch.tensor([0, 3, 1])))
    show_error("batch mismatch", lambda: F.cross_entropy(logits, torch.tensor([0, 1])))

    # BCEWithLogits 把 sigmoid 与 BCE 合并为稳定形式
    x = torch.tensor([0.2, -0.3, 2.0])
    y = torch.tensor([0.0, 1.0, 1.0])
    bce_logits = F.binary_cross_entropy_with_logits(x, y)
    bce_manual = F.binary_cross_entropy(torch.sigmoid(x), y)
    print("BCEWithLogits:", round(bce_logits.item(), 7), "sigmoid+BCE:", round(bce_manual.item(), 7), "close:", torch.allclose(bce_logits, bce_manual))

    # 大 logits 下显式调用 sigmoid 会丢精度：PyTorch 的 BCE 会 clamp log，故两者都有限；
    # 比较 sigmoid 饱和后的梯度更直观
    big = torch.tensor([50.0, -50.0], requires_grad=True)
    loss_big = F.binary_cross_entropy_with_logits(big, torch.tensor([0.0, 1.0]))
    loss_big.backward()
    print("BCEWithLogits failure gradient at +-50:", [round(g, 6) for g in big.grad.tolist()], "loss:", round(loss_big.item(), 6))

    pred = torch.tensor([1.0, 2.0, 3.0])
    tgt = torch.tensor([1.0, 0.0, 2.0])
    print("mse_loss:", round(F.mse_loss(pred, tgt).item(), 6), "manual:", round(((pred - tgt) ** 2).mean().item(), 6))

    ce_module = torch.nn.CrossEntropyLoss()
    print("nn.CrossEntropyLoss matches F:", torch.allclose(ce_module(logits, target), ce))


if __name__ == "__main__":
    main()
