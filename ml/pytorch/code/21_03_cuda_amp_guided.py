"""Ch 21 — CUDA fp16 autocast + GradScaler 演示（guided）。

用法：
    .scratch/pytorch-env/bin/python ml/pytorch/code/21_03_cuda_amp_guided.py

本机无 GPU，脚本走 guard 分支并退出；CUDA 分支需要在 CUDA 机器上运行，未在本机实测。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA 不可用：guided CUDA AMP 演示分支跳过（本机未实测）。")
        return

    device = torch.device("cuda")
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 4),
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cuda")

    for step in range(3):
        x = torch.randn(8, 16, device=device)
        target = torch.randint(0, 4, (8,), device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(x)
            loss = F.cross_entropy(logits, target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        print(f"step={step} loss={loss.item():.4f} scale={scaler.get_scale()}")


if __name__ == "__main__":
    main()
