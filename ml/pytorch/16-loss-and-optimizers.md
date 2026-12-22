# Ch 16 — 损失函数与优化器

> **目标**：理解损失函数的数值语义（尤其是 `CrossEntropyLoss` 与 logits 的关系）和优化器的更新规则（SGD momentum/nesterov、Adam、AdamW 的解耦 weight decay），能手算验证一步更新、正确组织 `param_groups` 与 `zero_grad()`，并识别目标类型、形状和优化器状态上的常见错误。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。以下所有公式与报错均在本机实测；`foreach`/`fused` 等加速后端的行为在 CPU 上未逐一对比，按官方文档与源码标注。

## 为什么需要这个？

上一章的 DataLoader 把一批输入和标签送进训练循环，但训练并不会因为拿到 batch 就自动收敛。两件事决定了参数往哪个方向走、走多远：

- **损失函数**定义「当前预测有多差」，它的梯度是反向传播的起点；
- **优化器**决定如何把梯度变成参数更新，并维护动量、二阶矩等跨 step 的状态。

在框架出现之前，这两部分通常和模型代码耦合在一起：手写 softmax 的数值稳定版本、手写 `log` 防止下溢、手写 SGD 更新、手写 momentum buffer。耦合带来的问题是：换一个损失或优化器就要改训练循环，且数值细节（减最大值、eps 位置、bias correction、weight decay 是否进入动量）经常写错，而且错了不会报错，只会表现为收敛变慢或精度差一点。

PyTorch 把损失做成 `nn.Module` / `functional`，把优化器做成 `torch.optim.Optimizer` 子类，目的就是把这些容易写错的数值细节封装成有明确公式和可序列化状态的组件。与此同时，封装也带来了新的坑：`CrossEntropyLoss` 接收的是 **logits** 而不是概率；`Adam` 的 `weight_decay` 和 `AdamW` 不是同一种正则化；`zero_grad()` 的默认行为在版本之间变过；优化器状态必须和模型参数一起保存，断点恢复才不会重置动量。

这一章先拆损失函数（交叉熵、BCE、MSE）的输入形状与数值实现，再拆优化器（SGD、Adam、AdamW、RMSprop）的更新公式、参数组和状态字典。训练循环的 `train()/eval()`、梯度累积、AMP、scheduler 和 EMA 留到 Ch 17；checkpoint 的完整保存与恢复在 Ch 18。

## 先建立直觉

先看分类损失在算什么。假设模型对 3 个样本、3 个类别输出 logits：

```
logits (3, 3)                      log_softmax(dim=1)                  target = [0, 2, 1]
[[ 2.0,  0.5, -1.0],   ──►   [[-0.24, -1.74, -3.24],   ──►   取每个样本正确类别的
 [ 0.1,  1.2,  0.3],          [-1.29, -0.19, -1.09],           -log_prob，再平均
 [ 0.0,  0.0,  0.0]]          [-1.10, -1.10, -1.10]]           → 0.9311624
```

`CrossEntropyLoss` 内部把 `LogSoftmax` 和 `NLLLoss` 合在一起做，所以它接收原始 logits，而不是已经过 `softmax` 的概率。如果你先做 `softmax` 再喂进去，等于把同一个变换做两遍，数值会明显偏离正确值（本章实测从 `0.931162` 变成 `1.004595`）。

再看优化器的状态。以 AdamW 为例，每个参数除了自身的 `data` 和 `grad`，还维护两份与参数同形状的状态：

```
参数 p ──► grad g
            │
            ├─► exp_avg    m ← β1·m + (1-β1)·g          一阶矩（动量）
            ├─► exp_avg_sq v ← β2·v + (1-β2)·g²         二阶矩
            ├─► step        t ← t + 1                   偏置修正需要它
            └─► 更新：p ← p·(1 - lr·wd) - lr · m̂ / (√v̂ + eps)
```

这三份额外状态（`exp_avg`、`exp_avg_sq`、`step`）就是为什么优化器也要进 checkpoint：只恢复模型权重而不恢复优化器状态，等价于把动量和二阶矩清零，训练曲线会在恢复点附近抖动。

## 交叉熵：CrossEntropyLoss 吃 logits，不吃概率

`F.cross_entropy(input, target, ...)` 的输入 `input` 形状是 `(N, C)`（或带额外维度的 `(N, C, d1, ...)`），`target` 是对应的类别索引，形状 `(N,)`，dtype 为 `int64`（`Long`）或 `uint8`（`Byte`）。`nn.CrossEntropyLoss` 是对它的模块封装，默认 `reduction='mean'`。完整脚本见 [`code/16_01_losses.py`](./code/16_01_losses.py)。

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 1.2, 0.3], [0.0, 0.0, 0.0]])
target = torch.tensor([0, 2, 1])
ce = F.cross_entropy(logits, target)
log_probs = F.log_softmax(logits, dim=1)
manual = -log_probs[torch.arange(3), target].mean()
print("ce:", round(ce.item(), 7), "manual:", round(manual.item(), 7), "close:", torch.allclose(ce, manual))
print("none:", [round(v, 6) for v in F.cross_entropy(logits, target, reduction="none").tolist()])
t_ignore = torch.tensor([0, -100, 1])
ign = F.cross_entropy(logits, t_ignore, ignore_index=-100)
print("ignore:", round(ign.item(), 6))
ls = F.cross_entropy(logits, target, label_smoothing=0.1)
C = logits.shape[1]
dist = torch.full((3, C), 0.1 / C)
dist[torch.arange(3), target] += 0.9
manual_ls = -(log_probs * dist).sum(dim=1).mean()
print("label_smoothing:", round(ls.item(), 7), "manual:", round(manual_ls.item(), 7))
print("softmax then CE:", round(F.cross_entropy(F.softmax(logits, dim=1), target).item(), 6))
for label, fn in [
    ("float target", lambda: F.cross_entropy(logits, target.float())),
    ("oob target", lambda: F.cross_entropy(logits, torch.tensor([0, 3, 1]))),
    ("batch mismatch", lambda: F.cross_entropy(logits, torch.tensor([0, 1]))),
]:
    try:
        fn()
    except Exception as exc:
        print(f"{label}: {type(exc).__name__}: {str(exc).splitlines()[0]}")

x = torch.tensor([0.2, -0.3, 2.0]); y = torch.tensor([0.0, 1.0, 1.0])
a = F.binary_cross_entropy_with_logits(x, y)
b = F.binary_cross_entropy(torch.sigmoid(x), y)
print("BCEWithLogits:", round(a.item(), 7), "sigmoid+BCE:", round(b.item(), 7), "close:", torch.allclose(a, b))
pred = torch.tensor([1.0, 2.0, 3.0]); tgt = torch.tensor([1.0, 0.0, 2.0])
print("mse:", round(F.mse_loss(pred, tgt).item(), 6))
```

本机实测输出：

```text
ce: 0.9311624 manual: 0.9311624 close: True
none: [0.241311, 1.453564, 1.098612]
ignore: 0.669962
label_smoothing: 0.9733846 manual: 0.9733847
softmax then CE: 1.004595
float target: RuntimeError: expected target dtype to be Long or Byte, but got Float
oob target: IndexError: Target 3 is out of bounds.
batch mismatch: ValueError: Expected input batch_size (3) to match target batch_size (2).
BCEWithLogits: 0.5931407 sigmoid+BCE: 0.5931407 close: True
mse: 1.666667
```

逐项解释：

- `ce` 与手算的 `-log_softmax(logits)[i, target_i].mean()` 完全一致（`0.9311624`），说明 `CrossEntropyLoss` 的语义就是「对正确类别的 log 概率取负、再按 reduction 聚合」。
- `reduction='none'` 返回每个样本的损失 `[0.241311, 1.453564, 1.098612]`；三者均值就是 `0.9311624`，`reduction='sum'` 则返回 `2.793487`。做样本加权或逐样本分析时用 `none`，训练默认用 `mean`。
- `ignore_index=-100` 跳过对应样本：`t_ignore=[0, -100, 1]` 只保留第 0 和第 2 个样本，均值 `(0.241311 + 1.098612) / 2 = 0.669962`。即便标签里出现 -100，模型输出层仍可为它产出 logits，梯度不会从该样本回传。
- `label_smoothing=0.1` 把 one-hot 目标改成 `0.9` 给正确类、`0.1/C` 分给其余类；手算分布与 `F.cross_entropy` 输出一致（`0.9733846` 与 `0.9733847`，差异来自 float32 舍入）。
- 先 `softmax` 再传给 `F.cross_entropy` 得到 `1.004595`，明显大于正确的 `0.9311624`。这是最常见的分类训练错误之一：`CrossEntropyLoss` 的文档明确要求 raw logits。
- 目标 dtype 必须是 `Long` 或 `Byte`；传 `Float` 报 `RuntimeError: expected target dtype to be Long or Byte, but got Float`。标签越界报 `IndexError: Target 3 is out of bounds.`；batch 大小不匹配报 `ValueError: Expected input batch_size (3) to match target batch_size (2).`。这三类错误都在 forward 阶段抛出，不会静默算出一个错误 loss。
- `BCEWithLogitsLoss` 把 `sigmoid + binary_cross_entropy` 合并成一个数值稳定的算子；在本例输入范围内两者输出相同（`0.5931407`）。二分类/多标签任务应优先用 `binary_cross_entropy_with_logits`，避免显式 `sigmoid` 在极端 logits 下的精度问题。
- `mse_loss` 是逐元素平方误差均值，`((pred-tgt)**2).mean()` 与它一致（`1.666667`）。

## 底层机制：交叉熵为什么把 LogSoftmax 和 NLL 合在一起

手算 `softmax` 再取 `log` 会遇到数值问题：如果 logits 里有 `1000`，`exp(1000)` 在 float32 中直接溢出为 `inf`，`softmax` 变成 `nan`。`log_softmax` 的实现先减去该行最大值，再计算 `x - logsumexp(x)`，即：

```
log_softmax(x)_i = x_i - m - log( sum_j exp(x_j - m) ),   m = max_j x_j
```

这样 `exp` 的输入不超过 0，不会上溢；最终 `NLLLoss` 只取正确类别的 `-log_softmax`。在 `torch/nn/functional.py` 中，`cross_entropy` 会先处理 target 的类型/形状和 `weight`、`ignore_index`、`label_smoothing`，再调用 ATen 的 `cross_entropy_loss`（见 [v2.16.0 torch/nn/functional.py](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/functional.py) 与 [torch/nn/modules/loss.py](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/loss.py)）。

`label_smoothing` 在内部把目标分布变为：

```
q_c = (1 - ε) · 1[c == target] + ε / C
loss = - sum_c q_c · log_softmax(x)_c
```

这与前面手算的 `dist` 一致。`weight` 则在 per-sample loss 上乘以 `weight[target_i]`；当 `reduction='mean'` 时，PyTorch 用本 batch 中 `sum_i weight[target_i]` 归一化（不是简单除以 N，也不是按全部类别权重之和），所以不同 `weight` 会改变 loss 的尺度。本机额外验证：当标签全为类别 0、`weight=[1,5,0.5]` 时，隐式分母为 `3.0`（三条样本的 `weight[0]` 之和），而不是 `6.5`（全部权重之和）。完整脚本里的 `weighted per-sample` 输出为 `[0.241311, 0.726782, 2.197225]`，对应 `weight=[1.0, 2.0, 0.5]`：第 0 个样本权重 1 不变，第 1 个样本原始 loss 约 `0.363391` 乘 2，第 2 个样本原始 loss `1.098612` 乘 2（因为其 target=1，权重取 `weight[1]=2`）。

`nn.CrossEntropyLoss` 和 `F.cross_entropy` 在数值上一致（脚本最后验证 `torch.allclose` 为 True）；选择模块还是函数取决于你是否需要把 loss 放进 `nn.Module` 树（例如被 `state_dict`、`to()` 或 hook 管理）。对于带 `weight` 的损失，注册成 buffer 跟随模型迁移更省心。

## 优化器：SGD momentum/nesterov 与 AdamW 手算

优化器的共同接口是 `step()` / `zero_grad()` / `state_dict()` / `load_state_dict()`。`torch.optim.SGD` 支持 `momentum`、`dampening`、`weight_decay`、`nesterov`；`Adam`/`AdamW` 支持 `betas`、`eps`、`weight_decay`、`amsgrad`。完整脚本见 [`code/16_02_optimizers.py`](./code/16_02_optimizers.py)。

```python
import torch

def sgd_ref(w, g, lr, mom, wd, nesterov, buf):
    g = g + wd * w
    buf = buf.mul(mom).add(g)
    g = g + mom * buf if nesterov else buf
    return w - lr * g, buf

g = torch.tensor([0.5, -1.0])
for mom, nest in [(0.0, False), (0.9, False), (0.9, True)]:
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    opt = torch.optim.SGD([p], lr=0.1, momentum=mom, weight_decay=0.01, nesterov=nest)
    w, buf = p.detach().clone(), torch.zeros(2)
    ok = []
    for _ in range(3):
        p.grad = g.clone(); opt.step()
        w, buf = sgd_ref(w, g, 0.1, mom, 0.01, nest, buf)
        ok.append(torch.allclose(p, w, atol=1e-6))
    print(f"SGD mom={mom} nesterov={nest}: {[round(x,5) for x in p.tolist()]} allclose={all(ok)}")

p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
opt = torch.optim.AdamW([p], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
w, m, v = p.detach().clone(), torch.zeros(2), torch.zeros(2)
g = torch.tensor([0.2, -0.5])
for t in range(1, 4):
    p.grad = g.clone(); opt.step()
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g * g
    w = w * (1 - 0.1 * 0.01) - 0.1 * (m / (1 - 0.9**t)) / (torch.sqrt(v / (1 - 0.999**t)) + 1e-8)
    print(f"AdamW step {t}: opt={[round(x,7) for x in p.tolist()]} manual={[round(x,7) for x in w.tolist()]} close={torch.allclose(p, w, atol=1e-6)}")
print("AdamW state:", round(opt.state[p]["step"].item(), 1), [round(x, 6) for x in opt.state[p]["exp_avg"].tolist()])

def one_step(cls, **kw):
    param = torch.nn.Parameter(torch.tensor([1.0]))
    o = cls([param], lr=0.1, weight_decay=0.1, **kw)
    param.grad = torch.tensor([0.0]); o.step()
    return round(param.item(), 6), o.state[param]

w_aw, s_aw = one_step(torch.optim.AdamW)
w_ad, s_ad = one_step(torch.optim.Adam, decoupled_weight_decay=True)
w_cp, s_cp = one_step(torch.optim.Adam)
print("zero-grad step1 AdamW:", w_aw, "Adam(decoupled):", w_ad, "Adam(coupled):", w_cp)
print("coupled exp_avg:", [round(x, 6) for x in s_cp["exp_avg"].tolist()], "decoupled exp_avg:", [round(x, 6) for x in s_aw["exp_avg"].tolist()])

p = torch.nn.Parameter(torch.tensor([1.0])); opt = torch.optim.RMSprop([p], lr=0.01, alpha=0.99, eps=1e-8)
p.grad = torch.tensor([1.0]); opt.step()
print("RMSprop step1:", round(p.item(), 7), "square_avg:", [round(x, 6) for x in opt.state[p]["square_avg"].tolist()])

p1, p2 = torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.ones(1))
opt = torch.optim.SGD([{"params": [p1], "lr": 0.1}, {"params": [p2], "lr": 0.01}], lr=0.5, momentum=0.9)
print("group lrs:", [grp["lr"] for grp in opt.param_groups], "defaults lr:", opt.defaults["lr"])
p1.grad = torch.ones(1); p2.grad = torch.ones(1); opt.step()
print("after step1:", round(p1.item(), 4), round(p2.item(), 4))
opt.zero_grad()
print("zero_grad() default:", p1.grad)
p1.grad = torch.ones(1); opt.zero_grad(set_to_none=False)
print("zero_grad(set_to_none=False):", p1.grad)
sd = opt.state_dict()
print("state_dict keys:", list(sd.keys()), "groups:", len(sd["param_groups"]), "state entries:", list(sd["state"].keys()), "entry0:", {k: round(v.item(), 4) for k, v in sd["state"][0].items()})
```

本机实测输出：

```text
SGD mom=0.0 nesterov=False: [0.84715, -1.69431] allclose=True
SGD mom=0.9 nesterov=False: [0.71413, -1.42827] allclose=True
SGD mom=0.9 nesterov=True: [0.59021, -1.18042] allclose=True
AdamW step 1: opt=[0.899, -1.898] manual=[0.899, -1.898] close=True
AdamW step 2: opt=[0.798101, -1.796102] manual=[0.7981009, -1.796102] close=True
AdamW step 3: opt=[0.6973029, -1.6943059] manual=[0.6973028, -1.6943059] close=True
AdamW state: 3.0 [0.0542, -0.1355]
zero-grad step1 AdamW: 0.99 Adam(decoupled): 0.99 Adam(coupled): 0.9
coupled exp_avg: [0.01] decoupled exp_avg: [0.0]
RMSprop step1: 0.9 square_avg: [0.01]
group lrs: [0.1, 0.01] defaults lr: 0.5
after step1: 0.9 0.99
zero_grad() default: None
zero_grad(set_to_none=False): tensor([0.])
state_dict keys: ['state', 'param_groups'] groups: 2 state entries: [0, 1] entry0: {'momentum_buffer': 1.0}
```

关键结论：

- `SGD` 的更新在 momentum 情况下，PyTorch 先算 `g = grad + weight_decay * p`，再累加到 `buf`：`buf = momentum * buf + g`；`nesterov=True` 时实际使用的是 `g + momentum * buf`，而不是 `buf`。手算与优化器在三步后完全一致（`allclose=True`）；`momentum=0` 时简化为 `p -= lr * (grad + wd * p)`。
- `AdamW` 的更新顺序是：先算偏差修正后的 `m_hat`、`v_hat`，再乘以 `(1 - lr * weight_decay)`，最后减学习率项。三步手算与 `torch.optim.AdamW` 输出一致到 `1e-7` 量级。
- **耦合 vs 解耦 weight decay**：第一步给零梯度可以看到最直接的差别。`Adam(weight_decay=0.1)` 把 `wd * p` 当成梯度，写进 `exp_avg`（输出 `coupled exp_avg: [0.01]`）和二阶矩，最终更新到 `0.9`；`AdamW` 不把它写进动量，只做权重衰减，更新到 `0.99`（`0.99 = 1 - 0.1 * 0.1`），`exp_avg` 保持 `0.0`。本机实测 `Adam(..., decoupled_weight_decay=True)` 与 `AdamW(..., weight_decay=0.1)` 的结果完全相同（`0.99`）；2.16 源码里 `AdamW` 正是调用共享 Adam 实现并传入 `decoupled_weight_decay=True`（见 [v2.16.0 torch/optim/adamw.py](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adamw.py)）。
- `RMSprop` 第一步：`square_avg = alpha * 0 + (1-alpha) * g^2 = 0.01`，更新量 `lr * g / (sqrt(square_avg) + eps) = 0.01 / 0.1 = 0.1`，`p` 从 `1.0` 变为 `0.9`。
- 参数组（`param_groups`）可以为不同子集设置不同 `lr`：`p1` 的组 lr 为 `0.1`，`p2` 为 `0.01`，一步后分别为 `0.9` 和 `0.99`；构造时的 `lr=0.5` 保存在 `opt.defaults['lr']`，只作为未显式指定 lr 的组的默认值。修改 lr 时遍历 `opt.param_groups` 改 `group['lr']`，而不是改 `opt.defaults`。
- `zero_grad()` 在 2.16 的签名是 `set_to_none: bool = True`（实测确认）：调用后 `p.grad` 变成 `None`，而不是零张量；传 `set_to_none=False` 才把 `p.grad` 填成 `tensor([0.])`。从 Ch 08/09 可知，`grad` 为 `None` 与零张量在内存和 `KEEP_VARS` 行为上不同；早期版本默认 `False`，所以旧教程常写“`zero_grad()` 会把梯度清零”。
- `state_dict()` 顶层只有 `state` 与 `param_groups` 两个键；`state` 以参数在参数组中的整数下标为键，SGD+momentum 存 `momentum_buffer`，Adam/AdamW 存 `step`（0 维 tensor）、`exp_avg`、`exp_avg_sq`。没有状态的参数不会出现在 `state` 里（例如 `SGD` 无 momentum 时）。

## 底层机制：optimizer.step 做了什么

`torch.optim.Optimizer` 在构造时把传入的 `params` 规范化成 `param_groups` 列表，每个组是一个 dict：包含本组独有的超参（`lr`、`momentum`、`weight_decay` 等）和 `params` 列表。之后 `step()` 遍历每个参数组，对组内每个参数做：

```
for group in param_groups:
    for p in group['params']:
        if p.grad is None:              # 没有梯度就跳过
            continue
        state = self.state[p]           # 惰性创建该参数的 state dict
        update(p, p.grad, group, state)
```

这个结构解释了本章观察到的几个行为：

1. **`step()` 在没有梯度时静默跳过**，见后面的错误脚本：参数值保持不变，`opt.state` 也是空的，不抛异常。这意味着如果你忘了做 `loss.backward()`，训练会「跑起来但不更新」，排查时要检查 `p.grad is None` 的参数数量。
2. **`state` 是惰性分配的**：只有某个参数第一次在非空梯度下更新，才会为它创建 `step`/`exp_avg` 等状态。因此 `state_dict()` 中缺失某些参数是正常的；恢复时如果目标优化器的参数数量不一致，会报参数组大小不匹配的错误。
3. **`zero_grad()` 只清理 `.grad`，不碰优化器状态**：`exp_avg`、`exp_avg_sq`、`step` 跨 step 保留，这就是动量/二阶矩生效的前提。
4. **`load_state_dict()` 会按参数组下标恢复超参和状态**，默认用 checkpoint 里的 `lr` 覆盖当前优化器的 `lr`；这也是为什么 Ch 18 要把 scheduler 状态和 optimizer 状态一起保存。
5. **`foreach` / `fused` 是执行路径的选择**：2.16 的 `SGD`/`Adam`/`AdamW` 签名里都有 `foreach: bool | None = None`、`fused: bool | None = None`，默认由 PyTorch 根据设备与参数数量选择批量（foreach）或逐参数路径。CPU 上的性能差异需要基准测试，不能仅凭参数名推断；本章的小例子关注数值结果，不比较吞吐。

源码入口：[`torch/optim/sgd.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/sgd.py)、[`torch/optim/adam.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adam.py)、[`torch/optim/adamw.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adamw.py)（均对照 `v2.16.0` tag）。

## 优化器错误与边界

构造优化器时会做一批参数校验，把明显的配置错误挡在训练开始前。以下脚本可独立运行：

```python
import torch

def show(label, fn):
    try:
        fn()
        print(f"{label}: NO ERROR")
    except Exception as exc:
        print(f"{label}: {type(exc).__name__}: {str(exc).splitlines()[0]}")

one = lambda: torch.nn.Parameter(torch.ones(1))
show("empty params", lambda: torch.optim.SGD([], lr=0.1))
show("negative lr", lambda: torch.optim.SGD([one()], lr=-0.1))
show("negative momentum", lambda: torch.optim.SGD([one()], lr=0.1, momentum=-1))
show("nesterov without momentum", lambda: torch.optim.SGD([one()], lr=0.1, nesterov=True))
show("nesterov with dampening", lambda: torch.optim.SGD([one()], lr=0.1, momentum=0.9, dampening=0.1, nesterov=True))
show("negative weight_decay", lambda: torch.optim.SGD([one()], lr=0.1, weight_decay=-1))
show("non-leaf tensor", lambda: torch.optim.SGD([torch.ones(2, requires_grad=True) * 2], lr=0.1))
show("beta=1.0", lambda: torch.optim.Adam([one()], lr=0.1, betas=(1.0, 0.999)))
show("negative eps", lambda: torch.optim.AdamW([one()], eps=-1.0))
src = torch.optim.SGD([one()], lr=0.1).state_dict()
dst = torch.optim.SGD([one(), one()], lr=0.1)
show("load_state_dict mismatch", lambda: dst.load_state_dict(src))
p = one(); opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
opt.step()
print("step without grad leaves param/state:", p.item(), list(opt.state.keys()))
```

本机实测输出：

```text
empty params: ValueError: optimizer got an empty parameter list
negative lr: ValueError: Invalid learning rate: -0.1
negative momentum: ValueError: Invalid momentum value: -1
nesterov without momentum: ValueError: Nesterov momentum requires a momentum and zero dampening
nesterov with dampening: ValueError: Nesterov momentum requires a momentum and zero dampening
negative weight_decay: ValueError: Invalid weight_decay value: -1
non-leaf tensor: ValueError: can't optimize a non-leaf Tensor
beta=1.0: ValueError: Invalid beta parameter at index 0: 1.0
negative eps: ValueError: Invalid epsilon value: -1.0
load_state_dict mismatch: ValueError: loaded state dict contains a parameter group that doesn't match the size of optimizer's group
step without grad leaves param/state: 1.0 []
```

读法：

- 空参数列表、负学习率、负动量、负 weight decay、负 eps、非法 beta（要求 `0 <= beta < 1`）都在构造函数抛出 `ValueError`，消息直接指出是哪个超参。
- `nesterov=True` 要求 `momentum>0` 且 `dampening==0`；满足这两条之前，`nesterov` 的合法性检查会与 `dampening` 冲突并报同一句消息。
- 传入非叶子张量（例如 `torch.ones(2, requires_grad=True) * 2`）会被拒绝：`ValueError: can't optimize a non-leaf Tensor`。优化器要长期持有参数并写入 `.grad`，非叶子张量在每次 forward 后都是新的中间结果，无法承载跨 step 的状态。
- `load_state_dict` 的参数组数量/大小不匹配会抛 `ValueError`，不会静默忽略多余参数或缺失参数。2.16 的 `Optimizer.load_state_dict` 支持加载按参数组顺序排列的状态，并会用保存的组超参覆盖当前组。
- 没有梯度时 `step()` 是静默 no-op：参数仍为 `1.0`，`opt.state` 为空。它不会给你「没 backward」的提示，所以训练循环里要自己保证 backward 已经执行。

## 对比与取舍

| 损失 / 优化器 | 数值语义 | 优点 | 代价 / 限制 | 适用情境 |
|---|---|---|---|---|
| `CrossEntropyLoss` / `F.cross_entropy` | logits → log_softmax → NLL，内部稳定 | 不用自己写 softmax；支持 `weight`、`ignore_index`、`label_smoothing` | 输入必须是 logits 与整型类别；不适用于多标签 | 单标签多分类 |
| `BCEWithLogitsLoss` | sigmoid + BCE 合并 | 数值稳定、避免显式 sigmoid | target 需为浮点/同形状；多标签需自行决定阈值 | 二分类、多标签分类 |
| `BCELoss(sigmoid(x), y)` | 先 sigmoid 再算 BCE | 语义直观 | 极端 logits 下 sigmoid 饱和，精度与梯度不如合并实现 | 需要显式概率输出或调试 |
| `MSELoss` | 平方误差均值 | 简单、可微、回归标准 | 对离群点敏感 | 回归、自编码器重构 |
| `SGD` | 一阶更新，可选 momentum/nesterov | 状态小（无动量时零状态）、超参直观 | 对学习率与缩放敏感，收敛常需调度器 | 凸问题、微调、需要显存节省 |
| `Adam` | 一阶+二阶矩，耦合 weight decay | 自适应学习率，默认超参稳健 | 每个参数两份状态（大模型显存开销）；耦合 weight decay 不等价于 L2 | 通用训练起点、稀疏梯度 |
| `AdamW` | 解耦 weight decay | 正则化不进入动量，通常泛化更好 | 同样需要 `exp_avg`/`exp_avg_sq` 状态 | Transformer / 现代网络默认选择 |
| `RMSprop` | 滑动平方梯度归一化 | 无动量状态，适合非平稳目标 | 对超参较敏感 | 循环网络、部分在线学习任务 |

选择上：分类任务默认 `CrossEntropyLoss(logits, target)`；多标签用 `BCEWithLogitsLoss`；回归用 `MSELoss`。优化器默认优先 `AdamW`（weight_decay 与 Adam 分开），显存紧张或需要更简单更新时用 `SGD(momentum=0.9)`；使用 `Adam` 时要意识到默认 `weight_decay=0`，而 `AdamW` 默认 `weight_decay=0.01`（本机 `inspect.signature` 实测），不能把同一组超参直接互搬。

## 踩雷集锦

1. **把 softmax 后的概率喂给 `CrossEntropyLoss`**：`CrossEntropyLoss` 自己会做 `log_softmax`，重复 softmax 会让 loss 偏大（本章实测 `0.931162` vs `1.004595`），严重时 logits 被压到接近均匀导致梯度消失。传 raw logits，不要在模型末尾加 softmax。
2. **标签 dtype 写成 float**：`target` 必须是 `Long`（`int64`）或 `Byte`（`uint8`）；传 float 报 `RuntimeError: expected target dtype to be Long or Byte, but got Float`。从 NumPy/Pandas 读标签时显式 `.long()`，并检查 `ignore_index` 之外是否还有越界值。
3. **忘 `zero_grad()` 导致梯度累加**：`backward()` 是累加语义，不清零会把上一步梯度一起用于更新（Ch 08 已从 autograd 角度解释过）；2.16 的 `optimizer.zero_grad()` 默认 `set_to_none=True`，把 `.grad` 置为 `None`，所以不要假设调用后能直接读 `p.grad` 做数值比较。
4. **以为 `Adam(weight_decay=...)` 等于 `AdamW`**：Adam 的 L2 正则进入梯度并被二阶矩归一化；AdamW 的解耦 weight decay 不进入动量（本章零梯度测试：`0.9` vs `0.99`，耦合的 `exp_avg=[0.01]`）。迁移论文/配置时不要只改类名不核对 `weight_decay` 与 `lr`。
5. **在 `optimizer` 创建后替换模型参数对象**：`optimizer` 持有的是构造时传入的 Parameter 引用列表。如果先建优化器、再 `load_state_dict(..., assign=True)` 或把模型换成新层，优化器仍在更新旧参数；先完成模型构建/加载，再创建优化器（Ch 14 已实测 `assign=True` 下优化器持有旧对象）。本机 CPU 上 `model.to('cpu')` 保留参数对象与 `data_ptr()`，不会触发这个问题；但 `.to('cuda')` 要按设备语义单独确认（`guided`）。
6. **只保存 `model.state_dict()` 就以为能完整恢复训练**：优化器的 `exp_avg`、`exp_avg_sq`、`step` 不在模型 `state_dict` 里；恢复后动量被重置，曲线会突然变化。完整 checkpoint 需同时保存 `optimizer.state_dict()`，并在恢复参数后重建/加载优化器（Ch 18 展开）。
7. **改学习率时改错位置**：改 `opt.defaults['lr']` 不会影响已有参数组；要遍历 `for g in opt.param_groups: g['lr'] = new_lr`。反过来，从 checkpoint 加载优化器状态会覆盖当前 `param_groups` 里的超参，若想保留新学习率，需在 `load_state_dict` 之后重新设置。
8. **对二分类任务使用 `CrossEntropyLoss` 时传错形状**：`CrossEntropyLoss` 期望 `(N, C)` logits 与 `(N,)` 类别索引；如果模型输出 `(N, 1)` 的 sigmoid 概率，更合适的损失是 `BCEWithLogitsLoss`（输入 logits、目标 float 同形状）。形状不匹配时 `CrossEntropyLoss` 会报 batch size mismatch，而不是自动把 1 列当二分类。

## 进阶：再往深一层

**`foreach` 与 `fused` 的执行路径。** 2.16 的优化器签名中 `foreach` 默认 `None`，表示由内部启发式选择是否把同一组参数的更新合并成批量算子（在 CUDA 上通常显著减少 Python/launch 开销）；`fused=True` 则走进一步融合的 kernel 路径。CPU 上的收益随参数数量和内存带宽变化，不能从参数名直接推断；复现实验时若关注吞吐，应固定 `foreach` 与线程数并做 warmup。模型正确性验证时先保持默认，确认数值后再比较性能。

**`Adam` 的 `decoupled_weight_decay` 参数。** 2.16 的 `torch.optim.Adam` 签名新增（或公开）了 `decoupled_weight_decay: bool = False`。设为 `True` 后，`Adam` 与 `AdamW` 在相同 `lr`、`betas`、`eps`、`weight_decay` 下给出相同轨迹（本章实测零梯度一步均为 `0.99`）。做旧代码迁移或自定义优化器封装时，可以显式传这个开关，而不必在两个类之间切换。

**参数组做分层学习率。** 微调预训练模型时，常见做法是把 backbone 与 head 放进两个参数组，分别设置较小/较大的 `lr` 与 `weight_decay`：

```python
import torch
from torch import nn

backbone = nn.Linear(4, 4)
head = nn.Linear(4, 2)
opt = torch.optim.AdamW([
    {"params": backbone.parameters(), "lr": 1e-5, "weight_decay": 0.01},
    {"params": head.parameters(), "lr": 1e-3, "weight_decay": 0.0},
], lr=1e-2)  # 未显式指定的组继承这个默认 lr
print([g["lr"] for g in opt.param_groups], opt.defaults["lr"])
```

这段代码在本机实测输出为 `[1e-05, 0.001] 0.01`：显式组的 `lr` 覆盖默认值，`defaults['lr']` 只影响没有写 `lr` 的组。冻结 backbone 时注意配合 `requires_grad_(False)`，否则优化器仍会为它保留状态（虽然无梯度时跳过更新），浪费内存。

**与 Ch 17 / Ch 18 的接口。** 优化器把「怎么更新」封装好了，但训练循环还缺「什么时候调用 `zero_grad` / `backward` / `step`」「如何累积梯度」「何时切换 `train()/eval()`」「如何用 scheduler 调 lr」「AMP 下怎么缩放梯度」。这些问题会在下一章串成一个可运行的训练骨架；优化器状态如何与 scheduler、RNG 一起持久化，则在 Ch 18 讨论。

## 动手练习

1. 修改 `16_01_losses.py` 的 `logits`，把每一行都加上一个大常数（例如 `+1000.0`），验证 `F.cross_entropy` 的结果不变（因为 log-softmax 平移不变）；再手动用 `torch.exp(logits)` 直接算 softmax，观察溢出为 `inf`/`nan` 的现象。
2. 自己手算一遍 `F.cross_entropy(logits, target, weight=weights, reduction='mean')` 的归一化分母：比较「按样本数 N 平均」「按 weight 之和平均」「按 weight[target] 之和平均」哪种与 PyTorch 输出一致，并用脚本验证。
3. 在 `16_02_optimizers.py` 中把 `adamw` 替换为 `Adam(decoupled_weight_decay=True)`，确认至少 3 步输出与 AdamW 一致；再改成 `Adam(decoupled_weight_decay=False)`，记录第一步参数差异。
4. 给 `SGD` 设置 `dampening=0.5` 与 `momentum=0.9`，手推 2 步更新并与优化器对照；再开启 `weight_decay`，验证 weight decay 是在动量累加之前加到梯度上。
5. 构造两个参数组，第一组 1 个参数、第二组 2 个参数，保存 `state_dict()` 后加载到一个结构不同的优化器，记录真实报错；然后修改为相同的组结构，确认加载成功并检查 `lr` 是否被 checkpoint 覆盖。

## 本章重点整理

- `CrossEntropyLoss` / `F.cross_entropy` 接收 raw logits 与整型类别标签，内部等价于 `log_softmax + nll_loss`；先 softmax 再传入会改变数值（实测 `0.931162` → `1.004595`）。
- `ignore_index` 跳过指定标签；`label_smoothing` 把 one-hot 目标变为 `(1-ε)` + `ε/C`；`weight` 在 per-sample loss 上加权，`reduction='mean'` 时按权重和归一化。
- `BCEWithLogitsLoss` 将 sigmoid 与 BCE 合并，二分类/多标签优先使用；`MSELoss` 是逐元素平方误差均值。
- `SGD` 的 momentum 维护 `momentum_buffer`，nesterov 使用 `g + momentum * buf`；`AdamW` 的 decoupled weight decay 不进入动量，第一步零梯度即可区分（`0.99` vs `0.9`）。
- 2.16 的 `Adam` 有 `decoupled_weight_decay` 开关；`AdamW` 在其上设 `True`，默认 `weight_decay=0.01`。
- `optimizer.zero_grad()` 默认 `set_to_none=True`（2.16 实测），把 `.grad` 置为 `None`；`step()` 在没有梯度时静默跳过。
- `param_groups` 支持分组超参；`state_dict()` 含 `state` 与 `param_groups`，状态按参数组内下标保存；完整 checkpoint 需同时保存 optimizer 状态（Ch 18）。

## 自我检核

- [ ] 不看笔记，推导 `CrossEntropyLoss` 与 `log_softmax + nll_loss` 为什么等价，并解释为什么先 softmax 再传入会得到不同结果。
- [ ] 能说出 `ignore_index`、`label_smoothing`、`weight` 各自改变了公式里的哪一项；知道标签 dtype 与越界时报什么错误。
- [ ] 能手写 SGD（含 momentum 与 nesterov）一步更新公式，并解释 `nesterov=True` 时实际使用的梯度与 `momentum_buffer` 的关系。
- [ ] 能手写 AdamW 一步更新公式，指出 bias correction、eps 位置与解耦 weight decay 各自的位置，并解释它与耦合 weight decay 的差异。
- [ ] 能解释 `optimizer.zero_grad()` 默认行为、`step()` 在无梯度时的行为，以及为什么优化器状态不进模型 `state_dict`。
- [ ] 能说出至少两种会导致构造期 `ValueError` 的优化器配置错误，以及为什么非叶子张量不能被优化。
- [ ] 能判断什么任务该用 `CrossEntropyLoss`、`BCEWithLogitsLoss` 或 `MSELoss`，以及为什么分类网络末端不应再接 softmax。

## 延伸阅读

- **[Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)** — Kingma & Ba, ICLR 2015
  - **核心贡献**：提出一阶矩与二阶矩的自适应估计及偏差修正，是 `torch.optim.Adam` 的原始论文。
  - **读哪里**：Section 2（Algorithm 1）与 Section 3（初始化偏差修正）；可以先跳过收敛性证明，对照本章手算公式读算法步骤。
  - **和本章的关联**：本章 `Adam` 的 `exp_avg`、`exp_avg_sq`、`step` 与 `m_hat`/`v_hat` 对应 Algorithm 1 的 `m_t`、`v_t`、`m̂_t`、`v̂_t`。

- **[Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)** — Loshchilov & Hutter, ICLR 2019
  - **核心贡献**：指出 L2 正则与 Adam 的自适应缩放耦合会改变有效正则强度，提出解耦的 AdamW。
  - **读哪里**：Section 2（AdamW 的更新公式）与 Section 4 的实验分析；关注「为什么 weight decay 不应进入二阶矩」。
  - **和本章的关联**：解释了本章零梯度测试里 `Adam(coupled)=0.9` 与 `AdamW=0.99` 的差异来源，也是 `torch.optim.AdamW` 的设计依据。

- **[PyTorch Docs — torch.optim](https://docs.pytorch.org/docs/2.16/optim.html)**
  - **读哪里**：Optimizer 的 `zero_grad`、`step`、`state_dict`、`param_groups` 小节，以及 SGD/Adam/AdamW 的参数说明。
  - **能学到什么 / 关联**：`foreach`/`fused`/`maximize` 等 2.16 参数、参数组的用法与本章进阶部分对应；遇到版本默认值变化时以本页与实测为准。

- **[PyTorch Docs — torch.nn.functional.cross_entropy](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.cross_entropy.html)**
  - **读哪里**：参数表（`weight`、`ignore_index`、`label_smoothing`、`reduction`）与「input 应为 unnormalized logits」的说明。
  - **能学到什么 / 关联**：本章所有 CrossEntropy 参数语义与报错条件都以此为准；也提醒 `label_smoothing` 的计算公式。

- **[PyTorch 源码 v2.16.0 — torch/optim/adam.py / adamw.py](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/adam.py)**
  - **读哪里**：`_single_tensor_adam` 中 weight decay 分支、`decoupled_weight_decay` 的处理，以及 `adamw.py` 的构造函数传参。
  - **能学到什么 / 关联**：对照本章手算公式确认 `step` 计数、偏差修正与 `(1 - lr * wd)` 的执行顺序，也是理解 2.16 `Adam` 与 `AdamW` 可互换实现的入口。

- **[Mixed Precision Training](https://arxiv.org/abs/1710.03740)** — Micikevicius et al., ICLR 2018（延伸）
  - **读哪里**：Section 2 的 loss scaling 与 master weights 讨论即可，完整 AMP 在 Ch 17 与 Ch 21 展开。
  - **和本章的关联**：理解为什么低精度训练时优化器状态和权重仍需保持在 fp32，以及为什么梯度尺度会影响 `eps` 附近的更新。

损失和更新规则都确定了，下一步要把它们放进一个工程化的训练循环：`train()/eval()` 切换、梯度累积、裁剪、AMP 与 scheduler 的调用顺序，以及 EMA 权重的维护。

→ [Ch 17 — 训练循环工程：train/eval、梯度累积、AMP、scheduler 与 EMA](./17-training-loop-engineering.md)
