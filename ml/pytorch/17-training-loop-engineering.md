# Ch 17 — 训练循环工程：train/eval、梯度累积、AMP、scheduler 与 EMA

> **目标**：把 Ch 15 的 batch 和 Ch 16 的 loss/optimizer 组装成一个可复现、可诊断、可扩展的训练循环：正确切换 `train()/eval()`、用 `.item()` 记录指标、实现梯度累积与裁剪、在 CPU 上实测 bf16 autocast、掌握 scheduler 的调用顺序与 EMA 权重维护，并识别循环里最常犯的顺序错误。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。CPU bf16 `torch.autocast` 为本章实测；CUDA 上 fp16 + `GradScaler` 的训练流程、CUDA autocast 的实际加速比属于 `guided`，只给依据与步骤，不伪造输出。

## 为什么需要这个？

有了 Dataset、loss 和 optimizer 之后，很多人会写一个能跑的最短循环：取 batch、`forward`、`backward`、`step`。它能训练小模型，但在真实训练里会陆续暴露出一组彼此耦合的问题：

- **Dropout/BatchNorm 在验证时行为不同**：忘了 `model.eval()`，验证结果每次抖动，BatchNorm 的 running stats 还会被验证集更新。
- **显存/内存被计算图占满**：把 `loss` 张量累加到 `total_loss` 而不是累加 `.item()`，每个 batch 的激活图都被保留；想用梯度累积又没有除以累积步数，有效学习率翻倍。
- **数值不稳定**：大梯度没裁剪导致参数一步飞掉；低精度训练时 fp16 下溢或梯度溢出，需要 autocast 与 loss scaling。
- **学习率调度错位**：`scheduler.step()` 放在 `optimizer.step()` 之前会触发警告并跳过第一个学习率；按 batch 调度的 `OneCycleLR` 却按 epoch 调用，曲线就完全变形。
- **评估模型选错权重**：训练末期的权重不一定最好，需要 EMA 或早停保留一份平滑/最优的模型。

这些都不是模型结构问题，而是**训练循环工程**问题。PyTorch 选择「小块原语 + 可组合循环」的路线：`model.train()/eval()`、`torch.no_grad()`/`autocast`、`clip_grad_norm_`、`lr_scheduler`、`GradScaler` 各自独立，由训练循环按正确顺序组装。本章讲清每个原语放在哪里、放错后出现什么真实症状；完整 checkpoint/RNG/determinism 留到 Ch 18，`torch.compile`、CUDA stream 与分布式训练分别在 Ch 22、Ch 20、Ch 24 展开。

## 先建立直觉

把一次迭代想成一条有严格先后顺序的流水线：

```
for epoch:
    model.train()                          ── ► Dropout 开启、BatchNorm 更新 running stats
    for step, (xb, yb) in enumerate(loader):
        optimizer.zero_grad(set_to_none=True)
        with autocast(...):                ── ► 可选：前向用 bf16/fp16
            loss = loss_fn(model(xb), yb)
        (loss / accum_steps).backward()    ── ► 梯度累加到 .grad，图在此步释放
        if (step + 1) % accum_steps == 0:
            clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step(); scheduler.step()   ── ► scheduler 必须在 step 之后
            optimizer.zero_grad(set_to_none=True); ema.update(model)
        train_loss_sum += loss.item()      ── ► .item() 变成 Python float，不保留图
    model.eval()                           ── ► Dropout 关闭、BatchNorm 用 running stats
    with torch.no_grad():
        for xb, yb in val_loader:
            val_loss_sum += loss_fn(model(xb), yb).item()
```

`train()`/`eval()` 切换的是 Dropout/BatchNorm 等模块的 `training` 标志，不关闭梯度；关梯度要 `no_grad()`（或 Ch 28 的 `inference_mode`）。`.backward()` 释放计算图，`.item()` 只取标量；累积指标时保留 `loss` 张量会把每批的图留在内存里。

## 标准训练骨架：train/eval、loss、裁剪与 bf16 autocast

下面这个脚本覆盖了训练循环的核心顺序，以及 CPU bf16 autocast、梯度累积与裁剪的实测。完整脚本见 [`code/17_01_training_loop_amp.py`](./code/17_01_training_loop_amp.py)，以下为可独立运行的节选版本：

```python
import copy
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def make_model(p_dropout=0.2):
    return nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Dropout(p_dropout), nn.Linear(16, 3))

torch.manual_seed(0)
X = torch.randn(32, 6); true_w = torch.randn(6, 3); y = (X @ true_w).argmax(dim=1)
loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=False)
model = make_model()
opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
model.train()
for step, (xb, yb) in enumerate(loader):
    opt.zero_grad(set_to_none=True)
    logits = model(xb)
    loss = F.cross_entropy(logits, yb)
    loss.backward()
    pre_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step()
    print(f"step={step} loss={loss.item():.4f} pre_clip={pre_clip.item():.4f}")

model.eval()
with torch.no_grad():
    v1, v2 = model(X[:4]), model(X[:4])
model.train()
t1, t2 = model(X[:4]), model(X[:4])
print("eval deterministic:", torch.equal(v1, v2), "train stochastic:", not torch.equal(t1, t2), "dropout.training:", model[2].training)

model.eval()
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    logits_bf = model(X[:8]); loss_bf = F.cross_entropy(logits_bf, y[:8])
print("autocast logits:", logits_bf.dtype, "loss:", loss_bf.dtype, "weight:", model[0].weight.dtype)
loss_bf.backward()
print("grad dtype:", model[0].weight.grad.dtype)
opt.zero_grad(set_to_none=True)
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    l_bf = F.cross_entropy(model(X[:8]), y[:8])
l_fp = F.cross_entropy(model(X[:8]), y[:8])
print("bf16 vs fp32 loss:", round(l_bf.item(), 5), round(l_fp.item(), 5), "diff:", round(abs(l_bf.item() - l_fp.item()), 5))

def grads(m):
    return [p.grad.detach().clone() for p in m.parameters()]

torch.manual_seed(1)
base = make_model(0.0)
m_full, m_acc, m_bad = copy.deepcopy(base), copy.deepcopy(base), copy.deepcopy(base)
o_full = torch.optim.SGD(m_full.parameters(), lr=0.1)
o_acc = torch.optim.SGD(m_acc.parameters(), lr=0.1)
xb, yb = X[:8], y[:8]
m_full.zero_grad(set_to_none=True)
F.cross_entropy(m_full(xb), yb).backward()
fg = grads(m_full); o_full.step()
m_acc.zero_grad(set_to_none=True)
for i in range(2):
    (F.cross_entropy(m_acc(xb[i*4:(i+1)*4]), yb[i*4:(i+1)*4]) / 2).backward()
ag = grads(m_acc)
print("accum max grad diff:", round(max((a-b).abs().max().item() for a, b in zip(fg, ag)), 8))
o_acc.step()
print("param diff after step:", round(max((p-q).abs().max().item() for p, q in zip(m_full.parameters(), m_acc.parameters())), 8))
m_bad.zero_grad(set_to_none=True)
for i in range(2):
    F.cross_entropy(m_bad(xb[i*4:(i+1)*4]), yb[i*4:(i+1)*4]).backward()
bg = grads(m_bad)
ratio = torch.sqrt(sum(g.pow(2).sum() for g in bg)) / torch.sqrt(sum(g.pow(2).sum() for g in fg))
print("forgot divide norm ratio:", round(ratio.item(), 4))

p = nn.Parameter(torch.zeros(3)); p.grad = torch.tensor([3.0, 4.0, 0.0])
ret = torch.nn.utils.clip_grad_norm_([p], max_norm=2.0)
print("clip ret:", ret.item(), "grad:", [round(v, 4) for v in p.grad.tolist()], "after norm:", round(p.grad.norm().item(), 4))
print("CPU GradScaler enabled:", torch.amp.GradScaler("cpu").is_enabled())
```

本机实测输出：

```text
step=0 loss=1.2210 pre_clip=1.2161
step=1 loss=1.1975 pre_clip=1.1501
step=2 loss=1.0813 pre_clip=0.9691
step=3 loss=1.0269 pre_clip=0.7418
eval deterministic: True train stochastic: True dropout.training: True
autocast logits: torch.bfloat16 loss: torch.float32 weight: torch.float32
grad dtype: torch.float32
bf16 vs fp32 loss: 0.96477 0.96503 diff: 0.00026
accum max grad diff: 1e-08
param diff after step: 1e-08
forgot divide norm ratio: 2.0
clip ret: 5.0 grad: [1.2, 1.6, 0.0] after norm: 2.0
CPU GradScaler enabled: True
```

逐项读：

- 训练步的 `loss` 与 `pre_clip` 都是 Python float（调用了 `.item()`）；4 个 batch 的 loss 从 `1.2210` 降到 `1.0269`、裁剪前范数从 `1.2161` 降到 `0.7418`，说明模型在合成数据上拟合。数值依赖随机种子与合成数据，不构成对其他数据集的性能断言。
- `eval deterministic: True train stochastic: True`：同一批输入在 `eval()` 下两次输出完全一致，在 `train()` 下因 Dropout(0.2) 的随机 mask 不同而输出不同。`dropout.training: True` 说明切回 `train()` 后 Dropout 模块的 `training` 标志也随之变为 `True`。
- CPU bf16 autocast 下，`Linear` 输出与 `loss` 的 dtype 分别是 `bfloat16` 与 `float32`：`sum` 输出 bf16，但 `F.cross_entropy` 在本次 2.16.0+cpu 实测中返回 fp32。模型的权重仍是 `float32`，反向传播后 `weight.grad` 的 dtype 也是 `float32`（autocast 只影响前向 ops 的计算/输出，参数与梯度保留主 dtype）。
- bf16 与 fp32 在同一个 eval 模型、同一输入上的 loss 分别为 `0.96477` 与 `0.96503`，绝对差 `0.00026`；这说明 bf16 会引入数值差异，但在此例中量级很小。bf16 的尾数位数少于 fp16，动态范围大，CPU 上不需要 GradScaler。
- 梯度累积：用 `p_dropout=0` 的确定性模型，把 batch 8 拆成两个 micro-batch 4，每个 loss 除以 2 再 backward，累积后的梯度与一次性 batch 8 的最大差为 `1e-08`，`SGD.step()` 后的参数差也是 `1e-08`。若忘记除以 2，梯度总范数是原来的 `2.0` 倍（受浮点归约顺序影响，实测正好 `2.0`）。
- 裁剪：`clip_grad_norm_` 对 `[3,4,0]`（L2 范数 5）裁剪到 `max_norm=2` 后得到 `[1.2,1.6,0]`（缩放系数 `2/5=0.4`），返回值是**裁剪前**的总范数 `5.0`，裁剪后范数为 `2.0`。若设置 `error_if_nonfinite=True`，遇到 NaN/Inf 会抛 `RuntimeError`，消息包含 `The total norm of order 2.0 ... is non-finite`。
- `torch.amp.GradScaler("cpu")` 在 2.16 上可以构造且 `is_enabled()` 为 `True`；但对 CPU bf16 训练不需要 loss scaling，通常也不启用它。CUDA fp16 下需要 `GradScaler` 把 loss 放大再反向、在 `step` 前 unscale 并跳过 inf/nan 的更新，这部分本机无 GPU 未实测，属 `guided`。

### 梯度累积的完整边界

梯度累积把「多个 micro-batch 的梯度平均」模拟成「一个大 batch 的梯度」：`(1/N)·Σ grad(l_i) = (1/K)·Σ_j grad(mean_{i∈micro_j} l_i)`（K 个等大 micro-batch、每个 loss 除以 K 时成立）。micro-batch 大小不等时要按样本数加权；Dropout、随机增强或 BatchNorm 会让拆 batch 与大 batch 不完全等价，上面实测用 `p_dropout=0` 才得到 `1e-08` 的一致。`zero_grad()` 放在累积周期开始或 `step()` 之后，`step()` 与 `scheduler.step()` 放在 `(step+1) % accum_steps == 0` 分支；每个 micro-batch 都 `step()` 会退化成小 batch，每步都 `zero_grad()` 则累积不生效。

## 底层机制：autocast 与 loss scaling 在做什么

`torch.autocast(device_type, dtype=..., enabled=True, cache_enabled=...)` 是一个上下文管理器，它本身不改参数 dtype，也不改整个上下文的全局默认 dtype；它改变的是**上下文内被调用的算子如何选择计算 dtype**。每个支持 autocast 的算子有 cast policy：

```
进入 autocast 上下文：
  算子如 linear / matmul：输入 cast 到目标低精度（bf16 或 fp16）计算，输出低精度
  算子如 cross_entropy / softmax / loss：按策略强制 fp32 计算，输出 fp32
  参数（nn.Parameter）仍是 float32；autograd 保存的梯度按参数 dtype 累加
离开上下文：
  算子恢复按输入 dtype 正常分派
```

本次实测正好展示了这三点：`Linear` 输出 `bfloat16`，`F.cross_entropy` 输出 `float32`，`weight` 与 `weight.grad` 仍是 `float32`。具体的算子 cast 列表随版本与后端变化，调试某个算子是否被降精度时，以你环境里实际输出的 dtype 为准，或查官方 autocast 文档的 op reference。

为什么需要 `GradScaler`（主要针对 CUDA fp16）？fp16 能表示的指数范围较小（最大约 `65504`），小梯度容易下溢为 0，大梯度容易溢出为 `inf`。`GradScaler` 的做法是：

```
scale = 初始值（如 65536）
scaled_loss = loss * scale
scaled_loss.backward()         ──► 梯度也被放大 scale 倍，避免小梯度下溢
scaler.step(optimizer)         ──► 先 unscale 回真实梯度；若发现 inf/nan，跳过本次 step
scaler.update()                ──► 连续正常则放大 scale，出现 inf/nan 则缩小 scale
```

bf16 的指数范围与 fp32 相同（8 位指数），小梯度不容易下溢，因此 CPU bf16 训练通常不使用 GradScaler。注意：`torch.amp.GradScaler()` 不传 device 时默认面向 CUDA；本机无 CUDA 实测它 `is_enabled() == False` 并发出警告 `torch.cuda.amp.GradScaler is enabled, but CUDA is not available.  Disabling.`。在 GPU 上使用 fp16 autocast 时，标准顺序如下（**guided**；本段未在本机实测，依据 `torch.amp` 官方文档与 AMP examples）：

```python
# guided：需要 CUDA；本机未实测，依据 torch.amp 文档与 amp_examples note
import torch
# 假设 model / optimizer / loss_fn / loader 已定义
scaler = torch.amp.GradScaler("cuda")
for xb, yb in loader:
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        loss = loss_fn(model(xb), yb)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)                     # 可选：先 unscale 再裁剪
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
```

在 CUDA 上，若需要在 `scaler.step()` 前做梯度裁剪，要先 `scaler.unscale_(optimizer)`；否则裁剪作用在放大后的梯度上，阈值就失真了。这段不能在 CPU-only 环境验证，标为 `guided`，上机时请用 Ch 20/21 的 GPU 环境实测。

## Scheduler：序列、调用顺序与断点恢复

`scheduler` 不直接修改参数，只修改 `optimizer.param_groups` 里的 `lr`（以及 OneCycle 的 momentum）。调用顺序必须固定为 `optimizer.step()` 之后、`scheduler.step()` 之前不要做额外更新；若先调 `scheduler.step()`，2.16 会发出警告，原文为 `Detected call of \`lr_scheduler.step()\` before \`optimizer.step()\`. ...`。完整脚本见 [`code/17_02_schedulers_and_ema.py`](./code/17_02_schedulers_and_ema.py)。

```python
import warnings
import torch
from torch import nn

def run_sched(name, make_sched, steps=6):
    p = nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.SGD([p], lr=0.1)
    sched = make_sched(opt)
    seq = []
    for _ in range(steps):
        seq.append(round(opt.param_groups[0]["lr"], 6))
        p.grad = torch.ones(1); opt.step(); sched.step()
    print(name, seq)

run_sched("StepLR", lambda o: torch.optim.lr_scheduler.StepLR(o, step_size=2, gamma=0.5))
run_sched("CosineANN", lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=4, eta_min=0.01))
run_sched("OneCycle", lambda o: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=0.1, total_steps=6))

p = nn.Parameter(torch.tensor([1.0])); opt = torch.optim.SGD([p], lr=0.1)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    sched.step()
print("wrong-order warning:", str(caught[0].message).splitlines()[0][:96])

p = nn.Parameter(torch.tensor([1.0])); opt = torch.optim.SGD([p], lr=0.1)
plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)
seq = []
for metric in [1.0, 0.8, 0.8, 0.8, 0.9]:
    plateau.step(metric); seq.append(round(opt.param_groups[0]["lr"], 5))
print("Plateau:", seq)

p = nn.Parameter(torch.tensor([1.0])); opt = torch.optim.SGD([p], lr=0.1)
warm = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: min(1.0, (step + 1) / 3))
seq = []
for _ in range(5):
    seq.append(round(opt.param_groups[0]["lr"], 5)); p.grad = torch.ones(1); opt.step(); warm.step()
print("Warmup:", seq)
```

本机实测输出：

```text
StepLR [0.1, 0.1, 0.05, 0.05, 0.025, 0.025]
CosineANN [0.1, 0.08682, 0.055, 0.02318, 0.01, 0.02318]
OneCycle [0.004, 0.099442, 0.081175, 0.046264, 0.013348, 0.0]
wrong-order warning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, yo
Plateau: [0.1, 0.1, 0.1, 0.05, 0.05]
Warmup: [0.03333, 0.06667, 0.1, 0.1, 0.1]
```

解释：

- `StepLR(step_size=2, gamma=0.5)` 每 2 次 `scheduler.step()` 把 lr 乘以 0.5，因此序列为 `0.1, 0.1, 0.05, 0.05, 0.025, 0.025`；6 步后再调一次会变成 `0.0125`。`step_size` 的单位是**调用 `scheduler.step()` 的次数**，不是自动的 epoch 或 batch；你按 epoch 调它就是 epoch 衰减，按 batch 调就是 batch 衰减。
- `CosineAnnealingLR(T_max=4, eta_min=0.01)` 在 4 次 step 内从 `0.1` 余弦降到 `0.01`，之后回升（`0.02318`），周期为 `2*T_max`；`T_max` 通常设为总步数或半周期。
- `OneCycleLR(max_lr=0.1, total_steps=6)` 从 `max_lr/div_factor = 0.1/25 = 0.004` 起步，升到接近 `0.1` 再降到接近 0；`total_steps` 是所有调用次数，通常每 batch 调一次，**不能按 epoch 调用**。它默认 `cycle_momentum=True` 还会调度 momentum；本机额外实测 `OneCycleLR(AdamW(...))` 会把 `betas[0]` 从 `0.9` 改成 `0.95`，不想改 beta 时传 `cycle_momentum=False`。
- `ReduceLROnPlateau` 需要传入验证指标（`plateau.step(metric)`）。本例 `mode='min'`、`patience=1`、`factor=0.5`：指标 `1.0→0.8` 改善，之后连续 3 次 `0.8` 没有改善，在 patience 用尽后把 lr 从 `0.1` 降到 `0.05`，随后 `0.9` 更差但未超过新的 patience。它不需要固定总步数，于是学习率变化取决于指标，而不是 step 计数。
- `LambdaLR` 的 warmup 用 `min(1.0, (step+1)/3)` 在前 3 步线性升到基线 `0.1`，之后保持不变。注意 `last_epoch=-1` 初始化时已把 lr 设为 `lambda(0)*base_lr`，所以第一个记录值是 `0.03333`（`0.1 * 1/3`）。
- 断点恢复：把 `optimizer.state_dict()` 与 `scheduler.state_dict()` 一起保存，加载后从相同 step 继续，后续 lr 序列与不中断完全一致。`code/17_02_schedulers_and_ema.py` 实测 `resume scheduler matches: True`（`[0.025, 0.025, 0.0125]`）。只存 optimizer 不存 scheduler，恢复后 `last_epoch` 归零，lr 会跳回初值。

## EMA：权重滑动平均与内置 AveragedModel

EMA（Exponential Moving Average，指数滑动平均）维护一份模型参数（以及可选 buffer）的平滑副本：

```
shadow ← decay * shadow + (1 - decay) * current
```

其中 `decay` 常取 0.99~0.999。训练过程中逐步更新 shadow，评估或导出时把 shadow 拷回模型，通常比使用最后一步的原始权重更平稳。实现时有两个容易忽略的边界：初始化时要先复制当前权重作为 shadow 的起点；非浮点 buffer（如 `num_batches_tracked` 的 int64 计数）不应参与浮点平均，而是直接复制。

```python
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_avg_fn

class EMA:
    def __init__(self, model, decay=0.99):
        self.decay = decay
        self.shadow, self.frozen = {}, {}
        for k, v in model.state_dict().items():
            if v.is_floating_point(): self.shadow[k] = v.detach().clone().float()
            else: self.frozen[k] = v.detach().clone()
    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)
            else:
                self.frozen[k].copy_(v)
    @torch.no_grad()
    def copy_to(self, model):
        out = {}
        for k, v in model.state_dict().items():
            src = self.shadow[k] if k in self.shadow else self.frozen[k]
            out[k] = src.to(dtype=v.dtype, device=v.device).clone()
        model.load_state_dict(out)

m = nn.Linear(2, 1)
m.register_buffer("updates", torch.tensor(7, dtype=torch.long))
with torch.no_grad():
    m.weight.fill_(2.0); m.bias.fill_(4.0)
ema = EMA(m, decay=0.9)
ema.update(m)
with torch.no_grad():
    m.weight.fill_(12.0)
ema.update(m)
print("EMA weight:", [round(v, 4) for v in ema.shadow["weight"][0].tolist()])
with torch.no_grad():
    m.weight.fill_(99.0); m.updates.fill_(8)
ema.copy_to(m)
print("EMA restore:", [round(v, 4) for v in m.weight[0].tolist()], "buffer:", m.updates.item())

m2 = nn.Linear(1, 1)
with torch.no_grad():
    m2.weight.fill_(2.0); m2.bias.fill_(1.0)
ema2 = AveragedModel(m2, avg_fn=get_ema_avg_fn(0.9))
ema2.update_parameters(m2)
with torch.no_grad():
    m2.weight.fill_(12.0)
ema2.update_parameters(m2)
print("AveragedModel EMA:", ema2.module.weight.item(), "n_averaged:", ema2.n_averaged.item())
```

本机实测输出：

```text
EMA weight: [3.0, 3.0]
EMA restore: [3.0, 3.0] buffer: 7
AveragedModel EMA: 3.0 n_averaged: 2
```

读法：

- EMA 初始化时 `m.weight=2.0`，第一次 `update` 后 shadow 保持 `2.0`；改成 `12.0` 再更新，`0.9*2.0 + 0.1*12.0 = 3.0`（实测 `[3.0, 3.0]`）。
- `copy_to` 后权重为 `3.0`，训练中改过的 `updates` buffer 被恢复成 EMA 侧保存的快照 `7`（不是当前模型的 `8`）。评估时若要用当前 BatchNorm running stats，可在 `copy_to` 后单独同步非浮点 buffer，或对浮点 buffer 也做 EMA。
- 内置 `torch.optim.swa_utils.AveragedModel` 搭配 `get_ema_avg_fn(decay)` 实测两轮（先 2 再 12）后为 `3.0`、`n_averaged=2`；它在 `n_averaged=0` 的第一次 update 直接复制当前权重，之后按 `avg_fn` 混合。
- EMA 的 shadow 不参与反向传播（全程 `torch.no_grad()`），也不应交给优化器；断点恢复 EMA 要把 `ema.shadow` / `ema.frozen` 一起保存（Ch 18）。

## 训练循环里的真实错误

把常见的顺序/状态错误放在同一个脚本里跑，能看到它们各自的具体表现。[`code/17_03_training_loop_traps.py`](./code/17_03_training_loop_traps.py) 的节选如下：

```python
import warnings
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
m = nn.Linear(2, 1); opt = torch.optim.SGD(m.parameters(), lr=0.1)
x = torch.tensor([[1.0, 1.0]]); y = torch.tensor([[1.0]])
m.zero_grad(set_to_none=True); F.mse_loss(m(x), y).backward()
g1 = m.weight.grad.clone(); opt.step()
F.mse_loss(m(x), y).backward(); g2 = m.weight.grad.clone()
m.zero_grad(set_to_none=True); F.mse_loss(m(x), y).backward(); g_fresh = m.weight.grad.clone()
print("forgot zero_grad sum matches:", torch.allclose(g2, g1 + g_fresh, atol=1e-6), "g2:", round(g2[0, 0].item(), 4), "fresh:", round(g_fresh[0, 0].item(), 4))

px = torch.tensor([1.0], requires_grad=True); pw = torch.tensor([2.0], requires_grad=True)
running = 0.0
try:
    for i in range(2):
        running = running + (pw * px * (i + 1)).sum()
        running.backward()
except RuntimeError as exc:
    print("accumulated tensor backward:", str(exc).splitlines()[0])
val_total = torch.tensor(0.0)
for i in range(3):
    val_total = val_total + (pw * (i + 1)).sum()
print("val_total keeps graph:", val_total.grad_fn is not None, type(val_total.grad_fn).__name__)

model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Dropout(0.5), nn.Linear(8, 2))
xb = torch.randn(4, 4)
model.train()
with torch.no_grad():
    a1, a2 = model(xb), model(xb)
print("train-mode validation deterministic:", torch.equal(a1, a2), "dropout.training:", model[2].training)
before = model[1].running_mean.clone()
with torch.no_grad():
    _ = model(xb)
model.eval()
with torch.no_grad():
    e1, e2 = model(xb), model(xb)
print("eval deterministic:", torch.equal(e1, e2), "train updated running_mean:", not torch.equal(before, model[1].running_mean))

p = nn.Parameter(torch.zeros(1)); opt = torch.optim.SGD([p], lr=1.0)
p.grad = torch.tensor([10.0]); opt.step()
ret = torch.nn.utils.clip_grad_norm_([p], max_norm=1.0)
print("clip after step: moved", round(p.item(), 2), "returned norm:", ret.item(), "grad now:", round(p.grad.item(), 6))

loss = (torch.tensor([2.0, 3.0], requires_grad=True) * 2).sum()
print("loss requires_grad:", loss.requires_grad, "type(loss.item()):", type(loss.item()).__name__)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    scaler = torch.amp.GradScaler()
print("default GradScaler enabled:", scaler.is_enabled(), "warning:", str(caught[0].message).splitlines()[0] if caught else "none")
```

本机实测输出：

```text
forgot zero_grad sum matches: True g2: -3.3823 fresh: -0.9664
accumulated tensor backward: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
val_total keeps graph: True AddBackward0
train-mode validation deterministic: False dropout.training: True
eval deterministic: True train updated running_mean: True
clip after step: moved -10.0 returned norm: 10.0 grad now: 1.0
loss requires_grad: True type(loss.item()): float
default GradScaler enabled: False warning: torch.cuda.amp.GradScaler is enabled, but CUDA is not available.  Disabling.
```

逐项解释：

- 第一次 backward 得到 `g1=-2.4159`，`opt.step()` 更新权重后再次 backward 得到新梯度 `g_fresh=-0.9664`；没有 `zero_grad` 时 `.grad` 变成两者之和 `-3.3823`，实测 `torch.allclose(g2, g1 + g_fresh)` 为 `True`。优化器随后会把这份陈旧梯度一起用于更新；每步都要在 `backward` 前清零（或按累积周期清零）。
- `running = running + loss; running.backward()` 在第二个 batch 触发 `RuntimeError: Trying to backward through the graph a second time ...`：第一个 batch 的图已释放，`running` 仍指向上一个图输出。
- 验证循环即使不 backward，`val_total` 累加张量也让 `val_total.grad_fn` 不为 `None`（`AddBackward0`）：每批的图都串在 `val_total` 上，内存随验证 batch 数增长。改用 `val_total += loss.item()`。
- 验证时忘记 `model.eval()`：同一输入两次前向结果不同（Dropout 仍启用），且这次前向更新了 BatchNorm 的 `running_mean`（实测 `train updated running_mean: True`）。切到 `eval()` 后两次输出一致。注意 `eval()` 只改变 Dropout/BN 等模块行为，不关闭梯度；关梯度仍要 `torch.no_grad()`（或 Ch 28 的 `inference_mode`）。
- 把 `clip_grad_norm_` 放在 `optimizer.step()` 之后：参数已经按未裁剪的梯度 `10.0` 走了一步（`moved -10.0`），之后再裁剪只是把 `.grad` 改小，对已完成的更新无效。裁剪必须在 `backward()` 之后、`optimizer.step()` 之前。
- `loss` 是带 `grad_fn` 的张量（`requires_grad: True`），而 `loss.item()` 返回 Python `float`。日志、平均 loss、早停判断都应使用 `.item()`；需要保留张量做分析时，至少 `.detach()` 并清楚它不再能 backward。
- 不指定 device 的 `torch.amp.GradScaler()` 在无 CUDA 机器上会自动禁用并警告 `torch.cuda.amp.GradScaler is enabled, but CUDA is not available.  Disabling.`。CPU bf16 训练直接 `torch.autocast('cpu', dtype=torch.bfloat16)`，无需 GradScaler。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用情境 |
|---|---|---|---|
| `train()` / `eval()` | 统一管理 Dropout/BN 等模块行为 | 是全局状态，容易忘记切换；不关闭梯度 | 所有含 Dropout/BN 的模型；验证前务必 `eval()` |
| `no_grad()` | 关闭图构建，省内存、防误 backward | 仍会计算前向；`requires_grad` 不总是完全关闭 | 验证、推理评估、特征提取 |
| `inference_mode()` | 更彻底地禁用版本计数/推理优化 | 与部分 autograd 操作不兼容；细节见 Ch 28 | 纯推理、导出前跑数 |
| 梯度累积 | 用小显存模拟大 batch | 前向非确定性（Dropout/BN）时不等价；需除 `accum_steps`；与 `no_sync`（DDP）配合 | 显存受限、需要大有效 batch |
| `clip_grad_norm_` | 限制总梯度范数，稳定训练 | 阈值是全局超参；需 `error_if_nonfinite` 时注意报错 | RNN/Transformer、易梯度爆炸的模型 |
| CPU bf16 autocast | 动态范围同 fp32、不缺 GradScaler、CPU 可用 | 尾数精度低于 fp16/fp32，数值有差异；实际加速依赖算子与硬件 | CPU 上尝试低精度前向、内存/带宽受限 |
| CUDA fp16 autocast + GradScaler | 吞吐潜力大、fp16 精度高于 bf16 | 需要处理 scale/unscale/溢出，逻辑复杂；本机未实测（`guided`） | 支持 fp16 tensor core 的 GPU 训练 |
| `ReduceLROnPlateau` | 按验证指标自适应降 lr | 依赖指标噪声，可能过早降 lr | 验证集稳定但收敛进入平台期 |
| EMA 权重 | 评估/导出更平滑，通常泛化略好 | 需要额外一份模型状态；恢复与量化时要明确用哪份权重 | 最终评估、导出、稳定收敛 |

对大多数 CPU 教学实验，先用 fp32 + `AdamW` + `StepLR` 或余弦调度把循环跑通并用 `.item()` 记录 loss/范数，再按需要加入 AMP、累积、EMA。GPU 上使用 fp16 时再启用 `GradScaler` 与 `unscale_`；不要在没有验证数值一致性的情况下同时打开多个复杂特性。

## 踩雷集锦

1. **验证忘记 `model.eval()`**：Dropout 继续随机丢弃、BatchNorm 继续更新 running stats，导致验证 loss 抖动、指标偏乐观或偏悲观（本章实测 train 模式下同一输入两次输出不同，且 `running_mean` 被更新）。验证前 `model.eval()`，验证后切回 `model.train()`。
2. **把 `loss` 张量直接累加做统计**：`total_loss += loss` 会让每批的计算图挂在 `total_loss` 上，validation 循环里也会持续占内存；训练中如果跨 batch 对累加的 `total_loss` 再做 backward，还会触发二次 backward 的 `RuntimeError`。统一用 `total_loss += loss.item()`。
3. **梯度累积忘记除以 `accum_steps` 或忘记清零**：忘记除以 K 会让有效梯度范数放大约 K 倍（实测 2 倍），等效学习率变大；忘记清零则把上一步的 `.grad` 带入（本章实测 `g2 = g1 + g_fresh`）。把 `zero_grad(set_to_none=True)` 放在累积周期结束的 `step()` 之后，并确保 `loss / accum_steps`。
4. **`scheduler.step()` 放在 `optimizer.step()` 之前**：2.16 会发出 `Detected call of lr_scheduler.step() before optimizer.step()` 警告，并且第一次学习率会被跳过/错位；每个 optimizer 步对应一次 scheduler step（按 batch）或每个 epoch 一次（按 epoch），保持一致，不要混用。
5. **把 `OneCycleLR` 当 epoch 调度或忘记传 `total_steps`**：`OneCycleLR` 要求 `total_steps`（或 `epochs`+`steps_per_epoch`），按调用次数走完周期；如果每个 epoch 调一次但 `total_steps` 设的是 batch 数，学习率几乎不动或提前结束。确认调度单位后选择 `total_steps` 或 `epochs` 参数。
6. **把 `clip_grad_norm_` 放在 `optimizer.step()` 之后**：参数已经用未裁剪的梯度更新（实测 `p` 一次移动了 `-10.0`），之后再裁剪只影响残留的 `.grad`，对本步更新无效。裁剪放在 `backward()` 后、`step()` 前。
7. **在 CPU 上照搬 CUDA fp16 + GradScaler 配方**：CPU bf16 不需要 GradScaler，`GradScaler()` 默认检测到 CUDA 不可用会禁用并警告；CPU fp16 autocast 虽然在本机可运行并输出 fp16，但 CPU 上 fp16 计算不一定比 fp32 快，且需要额外验证数值，切换前先做基准与精度对照。
8. **EMA 权重与非浮点 buffer 处理不当**：把 `int64` 的 `num_batches_tracked` 或 `updates` 计数器也做浮点平均会产生错误类型/值；EMA 应只对浮点张量做滑动平均，非浮点 buffer 直接复制，并明确评估时使用 EMA 权重还是原始权重。
9. **忘了 `optimizer.zero_grad(set_to_none=True)` 后还读取 `p.grad`**：2.16 默认把 `.grad` 置为 `None`，随后做 `p.grad.norm()` 会抛 `AttributeError`；读取梯度统计要在 `backward()` 之后、`zero_grad()` 之前，或显式传 `set_to_none=False`。

## 进阶：再往深一层

**早停与最佳权重。** 维护 `best_metric` 与 `best_state = copy.deepcopy(model.state_dict())`；每个 epoch 比较 `val_loss`，低于 `best_metric - min_delta` 才更新，patience 用尽则 `break`。Ch 14 讲过 `state_dict()` 返回共享 storage 的引用，保存最佳权重时应克隆/序列化，避免后续训练覆盖。

**梯度累积与 DDP。** DDP（Ch 24）按 backward 自动 all-reduce；每个 micro-batch 都 backward 会多做 K 次通信，可用 `model.no_sync()` 在非累积边界跳过同步（多卡环境，标 `guided`）。

**EMA 与量化/导出。** 导出（Ch 27）或量化（Ch 28）前要把 EMA 权重 `copy_to` 到模型；若 EMA shadow 是 fp32 而模型是 bf16，拷回会 cast。量化前建议保持 fp32 权重并单独评估精度。

**复现性。** 本章合成数据用 `torch.manual_seed(0)` 固定了权重与输入；多线程归约、DataLoader worker 种子、dropout RNG 状态在断点恢复时都要显式保存，Ch 18 会统一处理。复现本章脚本至少保持同一解释器、同一线程数（本机 `torch.get_num_threads()==4`）与同一 seed。

## 动手练习

1. 把 `17_01_training_loop_amp.py` 的 `accum_steps` 从 1 改成 4，分别测试「每个 batch 都 `step()`」「每 4 个 batch `step()` 且 loss/4」两种写法，比较 20 步后的参数与 `grad` 范数；再打开 `Dropout(0.2)` 观察累积与大 batch 的差异。
2. 在训练循环里加入 `torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)`，故意把 `lr` 调到 `1e3` 制造梯度爆炸，记录真实报错或训练发散时的 `pre_clip` 值。
3. 用 `StepLR`、`CosineAnnealingLR`、`OneCycleLR` 分别跑 10 步，把 lr 序列画成列表对照；再把 `scheduler.step()` 移到 `optimizer.step()` 之前，记录警告内容与 lr 差异。
4. 实现一个带 `ReduceLROnPlateau` 的验证循环：人为让验证 loss 在 epoch 3–6 停滞，观察 lr 何时从 0.1 降到 0.05；尝试把 `patience` 改为 2 对比。
5. 用 `EMA(decay=0.99)` 包住 `17_01` 的模型，训练 4 步后在验证集上分别评估原始权重与 EMA 权重；把 EMA 的 `shadow` 存成临时文件并重新加载，确认恢复后的 `copy_to` 结果一致。
6. 在 CPU 上比较 fp32、bf16 autocast、fp16 autocast 三种前向的 dtype 与 loss 数值（小批量），记录差异；再尝试 `GradScaler("cpu")`，说明为什么 bf16 不依赖它。

## 本章重点整理

- 训练循环顺序：`zero_grad` → `autocast` 下 forward/loss → `loss.backward()` → `clip_grad_norm_` → `optimizer.step()` → `scheduler.step()` → `ema.update()`；验证循环：`model.eval()` + `torch.no_grad()` + `loss.item()`。
- `model.train()/eval()` 只切换模块的 `training` 状态，不关闭梯度；`no_grad()` 关闭建图；`inference_mode()` 在 Ch 28 详解。
- 梯度累积要除以 `accum_steps`，并在累积周期结束后 `step()` 与 `zero_grad()`；只有在确定性前向（无 Dropout/BN 差异）时与小批平均严格等价（实测差 `1e-08`，忘除系数则梯度范数为 2 倍）。
- `clip_grad_norm_` 返回裁剪前的总范数（实测 `5.0`），按 `max_norm / total_norm` 缩放后范数不超过 `max_norm`（实测 `2.0`）；必须放在 `optimizer.step()` 之前。
- CPU bf16 `torch.autocast("cpu", dtype=torch.bfloat16)` 下 `Linear` 输出 bf16、`CrossEntropyLoss` 输出 fp32、权重与梯度保持 fp32；bf16 不需要 GradScaler；CUDA fp16 + GradScaler 为 `guided`。
- scheduler 的单位是「调用 `scheduler.step()` 的次数」：`StepLR`/余弦按 step 计数，`OneCycleLR` 需总步数，`ReduceLROnPlateau` 传验证指标；`scheduler.step()` 必须在 `optimizer.step()` 之后。
- EMA `shadow = decay*shadow + (1-decay)*current` 不参与反向传播，非浮点 buffer 直接复制；`AveragedModel + get_ema_avg_fn` 是内置替代。

## 自我检核

- [ ] 能按正确顺序写出训练循环的 7 个步骤，并解释每一步如果放错位置会出现什么症状。
- [ ] 能解释 `model.eval()` 与 `torch.no_grad()` 的区别，以及验证循环里只用其中一个会发生什么（用 Dropout/BatchNorm 举例）。
- [ ] 能推导梯度累积除以 `accum_steps` 的原因，并说明什么情况下累积与大 batch 不严格等价。
- [ ] 能说出 CPU bf16 autocast 下 `Linear`、`CrossEntropyLoss`、权重、梯度各自实测到的 dtype，以及 `GradScaler` 为什么主要针对 CUDA fp16。
- [ ] 能根据训练预算是按 epoch 还是按 step 来选 `StepLR`/`CosineAnnealingLR`/`OneCycleLR`，并说出 `ReduceLROnPlateau` 的 `patience` 与 `factor` 作用。
- [ ] 能写出 EMA 的更新公式、初始化方式、非浮点 buffer 的处理方式，并说明评估/导出时如何切换权重。
- [ ] 能识别「累加 loss 张量」「验证忘记 eval」「clip 放在 step 后」三个错误各自的具体症状与修复方法。

## 延伸阅读

- **[PyTorch Docs — Automatic Mixed Precision](https://docs.pytorch.org/docs/2.16/amp.html)**
  - **读哪里**：`torch.autocast` 的设备支持、dtype 选择、cache 选项，以及 `GradScaler` 的 API 与 CPU/CUDA 支持说明。
  - **能学到什么 / 关联**：本章 CPU bf16 实测对应的设备/算子策略、GradScaler 在 CPU 与 CUDA 上的不同行为，都能在该页核对；尤其确认 2.16 中 `torch.amp.GradScaler(device=...)` 的用法。
- **[PyTorch Docs — AMP examples](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html)**
  - **读哪里**：典型训练循环的 autocast + GradScaler 顺序、梯度裁剪前的 `unscale_`、多模型/多优化器用法。
  - **能学到什么 / 关联**：本章 `guided` 的 CUDA 训练骨架直接对应这篇 note 的范例；上机时按该顺序检查 `scale/unscale/step/update`。
- **[PyTorch Docs — torch.optim.lr_scheduler.StepLR](https://docs.pytorch.org/docs/2.16/generated/torch.optim.lr_scheduler.StepLR.html)**
  - **读哪里**：参数 `step_size`、`gamma`、`last_epoch` 与 `get_last_lr()` / `state_dict()` 行为。
  - **能学到什么 / 关联**：解释本章 `StepLR` 序列为什么重复两次才衰减，以及断点恢复时 `last_epoch` 为什么必须随 checkpoint 保存。
- **[PyTorch Docs — torch.nn.utils.clip_grad_norm_](https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.clip_grad_norm_.html)**
  - **读哪里**：`max_norm`、`norm_type`、`error_if_nonfinite` 以及返回值定义（裁剪前总范数）。
  - **能学到什么 / 关联**：本章实测 `clip ret: 5.0`、裁剪后 `2.0` 与该页返回值说明一致；也说明 `norm_type=inf` 时的行为。
- **[PyTorch Docs — torch.optim.swa_utils.AveragedModel](https://docs.pytorch.org/docs/2.16/generated/torch.optim.swa_utils.AveragedModel.html)**
  - **读哪里**：`avg_fn`、`multi_avg_fn`、`update_parameters` 与 `get_ema_avg_fn` 的说明。
  - **能学到什么 / 关联**：本章内置 `AveragedModel` 实测（两轮后 `3.0`）对应此页的 EMA 用法；也提醒它与 SWA 默认等权平均的区别。
- **[Mixed Precision Training](https://arxiv.org/abs/1710.03740)** — Micikevicius et al., ICLR 2018
  - **读哪里**：Section 2 的 FP16 训练问题（梯度下溢/权重舍入）与 loss scaling、master weights 方案。
  - **和本章的关联**：解释 GradScaler 的 scale/unscale 设计来源，以及为什么权重与优化器状态保持 fp32。

训练循环能稳定跑了，但「改了一行代码怎么定位」「中断后如何精确续训」「多线程/多 worker 下结果为什么不可复现」「梯度/激活出现 NaN 怎么查」仍需要系统方法；下一章把 checkpoint、RNG、determinism 与训练诊断串起来。

→ [Ch 18 — Checkpoint、可复现性与训练诊断](./18-checkpointing-reproducibility-and-diagnostics.md)
