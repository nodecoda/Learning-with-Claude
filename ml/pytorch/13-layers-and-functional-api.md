# Ch 13 — 核心层与 functional API

> **目标**：理解 `nn.Linear`、`nn.Conv2d`、归一化、Embedding、Dropout 与 Attention 的输入输出契约，分清“持有状态的层（`nn.*`）”与“无状态函数（`F.*`）”，并能通过形状、参数量、buffer 和初始化结果验证它们的行为。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。本章的初始化统计是固定随机种子下的一次采样，不是跨硬件的性能或精度保证；`torch.nn` 源码按 GitHub `v2.16.0` tag 对照。

## 为什么需要这个？

上一章解决了“怎样把参数注册进模块树”。接下来会遇到另一组问题：参数怎么参与具体计算？为什么 `nn.Linear(3, 2)` 的权重形状是 `(2, 3)` 而不是 `(3, 2)`？为什么 `Conv2d` 的高宽公式里要加 `2 * padding`？为什么 `BatchNorm` 在 `train()` 和 `eval()` 下的输出不同？为什么 `nn.Dropout` 在 `eval()` 下什么也不做？

PyTorch 把这些问题拆成两层：

1. **层（layer/module）**：一个 `nn.Module` 子类，负责创建并注册 `Parameter`/buffer，定义 `forward()`，并通常调用 functional API 完成计算；
2. **函数式 API（`torch.nn.functional` / `F`）**：无状态函数，参数由调用者显式传入，例如 `F.linear(x, weight, bias)`、`F.relu(x)`、`F.scaled_dot_product_attention(q, k, v)`。

这种拆分不是重复造 API，而是把“谁来持有状态”与“计算本身是什么”分开。写自定义层时，你通常继承 `nn.Module` 管理权重，在 `forward()` 里调用 `F.*`；写推理或一次性实验时，可以直接用 `F.*` 操作手头的 Tensor。理解这层关系，才能解释为什么 `nn.Linear` 与 `F.linear` 的数值结果相同，但前者会出现在 `state_dict()` 里，后者不会。

## 先建立直觉

把一层想成“带抽屉的机器”：

```
nn.Linear(in_features=3, out_features=2)
├── 抽屉（注册表）
│   ├── weight: Parameter(2, 3)   # (out_features, in_features)
│   └── bias:   Parameter(2)      # 可能为 None
└── forward(x)
    └── 调用 F.linear(x, self.weight, self.bias)
          └── 计算 x @ weight.T + bias

直接调用 F.linear(x, weight, bias)
└── 没有抽屉；weight/bias 必须由你传入
```

同样地，`nn.BatchNorm1d` 的抽屉里同时有可训练参数（`weight`、`bias`）和 buffer（`running_mean`、`running_var`、`num_batches_tracked`）；`nn.MultiheadAttention` 的抽屉里有投影权重；`F.relu` 和 `F.cross_entropy` 则只有函数逻辑，不需要保存状态。

下面用几个最小例子验证形状、参数和边界。所有片段都可以直接运行；完整脚本在 `ml/pytorch/code/13_*.py`。

## 线性层与卷积层：形状是契约

先看 `Linear` 与 `Conv2d`。完整脚本：[`code/13_01_linear_conv_shapes.py`](./code/13_01_linear_conv_shapes.py)。

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
lin = nn.Linear(3, 2)
x = torch.tensor([[1.0, 2.0, 3.0]])
y = lin(x)
print("linear:", tuple(lin.weight.shape), tuple(y.shape), torch.allclose(y, x @ lin.weight.T + lin.bias))
print("F.linear:", torch.allclose(y, F.linear(x, lin.weight, lin.bias)))
print("params:", sum(p.numel() for p in lin.parameters()), "no_bias:", sum(p.numel() for p in nn.Linear(3, 2, bias=False).parameters()))
conv = nn.Conv2d(3, 8, 3, stride=2, padding=1)
image = torch.arange(2 * 3 * 7 * 5, dtype=torch.float32).reshape(2, 3, 7, 5)
out = conv(image)
h_out = (7 + 2 * 1 - 1 * (3 - 1) - 1) // 2 + 1
w_out = (5 + 2 * 1 - 1 * (3 - 1) - 1) // 2 + 1
print("conv:", tuple(conv.weight.shape), tuple(out.shape), (h_out, w_out), sum(p.numel() for p in conv.parameters()))
print("flatten:", tuple(out.flatten(1).shape))
```

本机实测输出：

```text
linear: (2, 3) (1, 2) True
F.linear: True
params: 8 no_bias: 6
conv: (8, 3, 3, 3) (2, 8, 4, 3) (4, 3) 224
flatten: (2, 96)
```

### `nn.Linear` 的权重视角

`nn.Linear(in_features, out_features)` 的权重形状是 `(out_features, in_features)`，偏置形状是 `(out_features,)`。因此：

- 输入 `x` 形状为 `(..., in_features)`，输出形状为 `(..., out_features)`；
- 数学上就是 `y = x @ weight.T + bias`，所以 `weight` 的转置才与 `x` 的最后一维相乘；
- 参数量是 `in_features * out_features + out_features`（当 `bias=True`）。例子中 `3 * 2 + 2 = 8`；`bias=False` 时是 `3 * 2 = 6`，`bias` 为 `None`；
- `nn.Linear.forward` 的实现就是 `F.linear(input, self.weight, self.bias)`，源码见 [`torch/nn/modules/linear.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/linear.py)。因此 `nn.Linear` 是“注册了 weight/bias 的包装”，计算核与 `F.linear` 相同。

### `nn.Conv2d` 的 NCHW 契约与输出公式

PyTorch 的二维卷积默认布局是 `NCHW`（batch、channel、height、width）。例子中：

- 输入 `image` 形状 `(2, 3, 7, 5)`：2 个样本、3 个输入通道、高 7、宽 5；
- `Conv2d(3, 8, kernel_size=3, stride=2, padding=1)` 的权重形状 `(out_channels, in_channels, kH, kW) = (8, 3, 3, 3)`，偏置形状 `(8,)`；
- 输出高宽公式（dilation=1）：

```
H_out = floor((H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
W_out = floor((W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
```

代入 `H=7, W=5, k=3, stride=2, padding=1`：

```
H_out = floor((7 + 2 - 2 - 1) / 2) + 1 = 4
W_out = floor((5 + 2 - 2 - 1) / 2) + 1 = 3
```

得到 `(2, 8, 4, 3)`。参数量是 `8 * 3 * 3 * 3 + 8 = 224`：`8 * 3 * 3 * 3 = 216` 个权重加 8 个 bias。卷积输出是四维的，接 `Linear` 前通常用 `out.flatten(1)` 把它变成 `(2, 8 * 4 * 3) = (2, 96)`；忘记 flatten 或把通道维放错位置，是维度报错最常见的来源。源码见 [`torch/nn/modules/conv.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/conv.py)。

## 归一化、查表与正则化

这一组层展示了三种不同的状态管理方式：BatchNorm 有 running buffer，LayerNorm 只有可训练仿射参数，Embedding 有一张可训练查找表，Dropout 没有参数但有 `training` 标志。完整脚本：[`code/13_02_norm_embed_dropout.py`](./code/13_02_norm_embed_dropout.py)。

```python
import torch
from torch import nn


def r1(t):
    return [round(v, 4) for v in t.tolist()]


bn = nn.BatchNorm1d(2)
data = torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
print("bn train:", r1(bn(data)[0]), "stats:", r1(bn.running_mean), r1(bn.running_var), bn.num_batches_tracked.item())
bn.eval()
print("bn eval:", r1(bn(data)[0]), "stats:", r1(bn.running_mean), bn.num_batches_tracked.item())
bn2 = nn.BatchNorm2d(1)
volume = torch.arange(8.0).reshape(1, 1, 2, 4)
print("bn2:", tuple(bn2(volume).shape), tuple(bn2.running_mean.shape))

ln = nn.LayerNorm(4)
batch = torch.tensor([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]])
normalized = ln(batch)
print("ln:", r1(normalized[0]), "mean/std:", r1(normalized.mean(-1)), r1(normalized.std(-1, unbiased=False)))
emb = nn.Embedding(10, 4)
idx = torch.tensor([[1, 2], [1, 9]])
emb_out = emb(idx)
print("emb:", tuple(emb.weight.shape), tuple(emb_out.shape), torch.equal(emb_out[0, 0], emb_out[1, 0]))
try:
    emb(torch.tensor([1.0]))
except Exception as exc:
    print("emb float:", type(exc).__name__, str(exc).splitlines()[0])

torch.manual_seed(1)
drop = nn.Dropout(0.5)
z = torch.ones(6)
print("dropout:", r1(drop(z)))
drop.eval()
print("dropout eval:", r1(drop(z)))
```

本机实测输出：

```text
bn train: [-1.2247, -1.2247] stats: [0.3, 0.6] [1.3, 2.5] 1
bn eval: [0.6139, 0.8854] stats: [0.3, 0.6] 1
bn2: (1, 1, 2, 4) (1,)
ln: [-1.3416, -0.4472, 0.4472, 1.3416] mean/std: [0.0, 0.0] [1.0, 1.0]
emb: (10, 4) (2, 2, 4) True
emb float: RuntimeError Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int; but got torch.FloatTensor instead (while checking arguments for embedding)
dropout: [2.0, 2.0, 2.0, 2.0, 0.0, 2.0]
dropout eval: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

### BatchNorm1d / BatchNorm2d：训练统计与推理统计

`BatchNorm1d(num_features)` 输入形状是 `(N, C)` 或 `(N, C, L)`，`BatchNorm2d(num_features)` 输入是 `(N, C, H, W)`。它默认 `affine=True`、`track_running_stats=True`：

- `weight` / `bias` 是每个通道的可训练仿射参数（长度 `C`）；
- `running_mean` / `running_var` 是 buffer（形状 `(C,)`），训练时按 `momentum` 更新，推理时使用它们；
- `num_batches_tracked` 是 buffer，记录训练 batch 数。

片段中第一个 batch 的两列分别是 `[1, 3, 5]` 和 `[2, 6, 10]`。训练模式用当前 batch 的均值/方差归一化，输出列为 `[-1.2247, 0, 1.2247]`；同时把 `running_mean` 更新为 `[0.3, 0.6]`，`running_var` 更新为 `[1.3, 2.5]`，`num_batches_tracked` 变成 1。切到 `eval()` 后使用 `running_mean`/`running_var`，输出变成 `[0.6139, 0.8854]`，并且 `1` 不再增加。具体数值依赖 `eps=1e-5` 和 `momentum=0.1`，源码见 [`torch/nn/modules/batchnorm.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/batchnorm.py)。

### LayerNorm：按最后一个维度归一化

`LayerNorm(normalized_shape)` 对输入的最后 `len(normalized_shape)` 个维度计算均值和方差，再做仿射变换。它不需要跨样本统计，因此没有 running buffer，`train()` 与 `eval()` 行为一致。例子中 `LayerNorm(4)` 对每一行独立归一化，归一化后的行均值是 0、标准差（`unbiased=False`）约为 1；它还注册了长度为 4 的 `weight` 和 `bias`，共 8 个参数。源码见 [`torch/nn/modules/normalization.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/normalization.py)。

### Embedding：把整数索引映射成向量

`nn.Embedding(num_embeddings, embedding_dim)` 注册一张形状 `(num_embeddings, embedding_dim)` 的权重表。例子中 `(10, 4)` 的表接收 `(2, 2)` 的整数索引，输出 `(2, 2, 4)`；相同索引 `1` 取出的两行值相同（`torch.equal(...) == True`）。索引必须是 `Long`/`Int` 类型，传入浮点 Tensor 会报 `RuntimeError`，错误消息明确指出 `indices` 只接受这些标量类型。源码见 [`torch/nn/modules/sparse.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/sparse.py)。

### Dropout：训练时随机置零，推理时恒等

`Dropout(p)` 在训练模式以概率 `p` 把元素置零，并把保留元素乘以 `1 / (1 - p)`，使期望值不变；本例 `p=0.5` 时缩放因子是 2。`eval()` 后 Dropout 返回输入本身，不再采样。它没有参数，但读取 `self.training`，因此 `train()/eval()` 的递归切换对它至关重要。源码见 [`torch/nn/modules/dropout.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/dropout.py)。

## functional API 与自动求导边界

`F.*` 不是“更底层的私有 API”，而是 `torch.nn.functional` 暴露的公开函数。层的 `forward` 通常就是对这些函数的组合调用。下面的片段展示 ReLU 的就地行为、Softmax 的维度参数和 CrossEntropy 的输入类型约束；完整脚本：[`code/13_03_functional_api_attention.py`](./code/13_03_functional_api_attention.py)。

```python
import warnings

import torch
import torch.nn.functional as F

x = torch.tensor([-1.0, 0.0, 2.0], requires_grad=True)
y = F.relu(x)
print("relu new:", y.tolist(), x.detach().tolist(), y.data_ptr() == x.data_ptr())
plain = torch.tensor([-1.0, 0.0, 2.0])
z = F.relu(plain, inplace=True)
print("relu inplace:", z.tolist(), z.data_ptr() == plain.data_ptr())
try:
    F.relu(x, inplace=True)
except Exception as exc:
    print("leaf inplace:", type(exc).__name__, str(exc).splitlines()[0])

probs = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    implicit = F.softmax(probs)
print("softmax warning:", str(caught[0].message))
print("softmax dim=-1:", [[round(v, 4) for v in row] for row in F.softmax(probs, dim=-1).tolist()])
print("softmax dim=0 row0:", [round(v, 4) for v in F.softmax(probs, dim=0)[0].tolist()])

logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
target = torch.tensor([0, 2])
loss = F.cross_entropy(logits, target)
print("ce:", round(loss.item(), 4), tuple(loss.shape))
try:
    F.cross_entropy(logits, torch.tensor([0.0, 2.0]))
except Exception as exc:
    print("ce float:", type(exc).__name__, str(exc).splitlines()[0])
```

本机实测输出：

```text
relu new: [0.0, 0.0, 2.0] [-1.0, 0.0, 2.0] False
relu inplace: [0.0, 0.0, 2.0] True
leaf inplace: RuntimeError a leaf Variable that requires grad is being used in an in-place operation.
softmax warning: Implicit dimension choice for softmax has been deprecated. Change the call to include dim=X as an argument.
softmax dim=-1: [[0.2689, 0.7311], [0.2689, 0.7311]]
softmax dim=0 row0: [0.1192, 0.1192]
ce: 0.7531 ()
ce float: RuntimeError expected target dtype to be Long or Byte, but got Float
```

关键点：

- `F.relu(x)` 创建新 Tensor（`data_ptr` 不同，`x` 未变）；`F.relu(plain, inplace=True)` 复用原 storage（`data_ptr` 相同，`plain` 被改写）。对需要梯度的叶子 Tensor 做原地操作会抛 `RuntimeError`，因为原地修改会破坏 autograd 保存的前向值；如果确实要原地修改参数或已 detach 的缓冲区，应放在 `torch.no_grad()` 下并确认不会与保存的中间结果冲突。
- `F.softmax` 必须显式给 `dim`。在 2.16.0+cpu 上，省略 `dim` 没有立刻抛异常，而是发出 `UserWarning` 并按隐式维度计算（2D 输入时等价于最后一维）；但 `dim=-1` 与 `dim=0` 的结果明显不同（第一行 `[0.2689, 0.7311]` 对 `[0.1192, 0.1192]`）。这条隐式路径已被标记为弃用，库代码和新教程都应写成 `F.softmax(logits, dim=-1)`。
- `F.cross_entropy(logits, target)` 接收**未归一化的 logits** 和类别索引 `target`，默认返回标量损失（`()` 形状）；`target` 必须是 `Long` 或 `Byte`，浮点目标会报 `RuntimeError`。损失的 reduction、`ignore_index`、label smoothing 以及它内部与 `log_softmax + nll_loss` 的等价关系放在 Ch 16 展开，这里只确认输入契约。
- `F.linear`、`F.relu`、`F.cross_entropy` 都不会把参数挂到模块树上；它们的输出是否带 `grad_fn` 取决于输入是否 `requires_grad` 以及是否在 `no_grad` 上下文里，这一点和普通 Tensor 运算完全一致。

## Attention：MultiheadAttention 与 SDPA

Attention 有两种常见入口：带参数的 `nn.MultiheadAttention` 和函数式的 `F.scaled_dot_product_attention`（SDPA）。片段用 `batch_first=True`，把输入形状设为 `(B, L, E)`；完整脚本：[`code/13_03_functional_api_attention.py`](./code/13_03_functional_api_attention.py)。

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
batch, length, embed, heads = 2, 5, 8, 2
q = torch.randn(batch, length, embed)
k = torch.randn(batch, length, embed)
v = torch.randn(batch, length, embed)
mha = nn.MultiheadAttention(embed, heads, dropout=0.0, batch_first=True)
out, weights = mha(q, k, v, need_weights=False)
print("mha:", tuple(out.shape), weights, sum(p.numel() for p in mha.parameters()))
_, averaged = mha(q, k, v, need_weights=True)
print("mha attn:", tuple(averaged.shape), [round(x, 3) for x in averaged.sum(-1)[0].tolist()])
qh = q.reshape(batch, length, heads, embed // heads).transpose(1, 2)
kh = k.reshape(batch, length, heads, embed // heads).transpose(1, 2)
vh = v.reshape(batch, length, heads, embed // heads).transpose(1, 2)
normal = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
causal = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
print("sdpa:", tuple(normal.shape), "causal changes:", not torch.allclose(normal, causal))
```

本机实测输出：

```text
mha: (2, 5, 8) None 288
mha attn: (2, 5, 5) [1.0, 1.0, 1.0, 1.0, 1.0]
sdpa: (2, 2, 5, 4) causal changes: True
```

读法：

- `MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)` 的 `q/k/v` 都是 `(B, L, E)=(2, 5, 8)`，输出仍是 `(2, 5, 8)`。`need_weights=False` 时第二项返回 `None`；`need_weights=True` 时默认对所有 head 求平均，权重形状是 `(B, L, S)=(2, 5, 5)`，每行求和为 1。若要保留每个 head 的权重，传 `average_attn_weights=False`，形状会变成 `(B, H, L, S)`；这是源码中的 `average_attn_weights` 参数控制的。
- 该 MHA 实例共有 288 个参数：输入投影权重 `3 * E * E = 192`，输入投影偏置 `3 * E = 24`，输出投影权重 `E * E = 64`，输出偏置 `E = 8`，合计 288。它因此是一个有状态的模块，适合训练。
- SDPA 不创建参数，要求调用者传入已经投影并整理成 `(B, H, L, D)`（或更一般的前导维 + `H, L, D`）的 `q/k/v`。例子中 `D = E / H = 4`，输出形状 `(2, 2, 5, 4)`；`is_causal=True` 添加因果掩码，输出与 `is_causal=False` 不同（`causal changes: True`）。注意 `causal` 是通过比较输出得到的布尔结论，不是计时结论。
- MHA 和 SDPA 的关系在源码层面是“高层模块调用注意力实现”；本课不把 MHA 当作性能内核细节，Ch 21/28 会从精度与推理角度再看 Attention 的显存和布局。源码见 [`torch/nn/modules/activation.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/activation.py) 和 [`torch/nn/functional.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/functional.py)。

## 初始化、容器与权重共享

最后一组实验把“参数从哪来”“谁来组织子模块”“共享参数怎么注册”放在一起。完整脚本：[`code/13_04_init_containers_sharing.py`](./code/13_04_init_containers_sharing.py)。

```python
import math

import torch
from torch import nn

torch.manual_seed(0)
kaiming = torch.empty(1000, 1000)
nn.init.kaiming_normal_(kaiming, mode="fan_in", nonlinearity="relu")
print("kaiming:", round(kaiming.mean().item(), 6), round(kaiming.std(unbiased=False).item(), 5), "expected:", round(math.sqrt(2 / 1000), 5))
torch.manual_seed(0)
xavier = torch.empty(1000, 1000)
nn.init.xavier_uniform_(xavier)
print("xavier:", round(xavier.min().item(), 5), round(xavier.max().item(), 5), round(xavier.std(unbiased=False).item(), 5), "bound:", round(math.sqrt(6 / 2000), 5))
for label, fn in [
    ("xavier 1d", lambda: nn.init.xavier_uniform_(torch.empty(3))),
    ("kaiming int32", lambda: nn.init.kaiming_normal_(torch.empty(3, 3, dtype=torch.int32))),
]:
    try:
        fn()
    except Exception as exc:
        print(f"{label}: {type(exc).__name__}: {str(exc).splitlines()[0]}")

seq = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
print("seq:", list(seq.state_dict()), tuple(seq(torch.randn(5, 3)).shape))
ml = nn.ModuleList([nn.Linear(3, 3), nn.ReLU()])
md = nn.ModuleDict({"enc": nn.Linear(3, 4), "head": nn.Linear(4, 2)})
print("containers:", [n for n, _ in ml.named_parameters()], tuple(md["head"](md["enc"](torch.randn(1, 3))).shape))


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(3, 3, bias=False)
        self.b = nn.Linear(3, 3, bias=False)
        self.b.weight = self.a.weight


tied = Tied()
state = tied.state_dict()
print("tie:", [n for n, _ in tied.named_parameters()], [n for n, _ in tied.named_parameters(remove_duplicate=False)], state["a.weight"].data_ptr() == state["b.weight"].data_ptr())
```

本机实测输出：

```text
kaiming: -7e-05 0.04472 expected: 0.04472
xavier: -0.05477 0.05477 0.03162 bound: 0.05477
xavier 1d: ValueError: Fan in and fan out can not be computed for tensor with fewer than 2 dimensions
kaiming int32: NotImplementedError: "normal_kernel_cpu" not implemented for 'Int'
seq: ['0.weight', '0.bias', '2.weight', '2.bias'] (5, 2)
containers: ['0.weight', '0.bias'] (1, 2)
tie: ['a.weight'] ['a.weight', 'b.weight'] True
```

### 初始化公式与采样

`nn.init` 的初始化器原地修改传入 Tensor，并返回同一个 Tensor。两个常用分布：

- `kaiming_normal_(tensor, mode="fan_in", nonlinearity="relu")`：对形状 `(out_features, in_features)` 的权重，`fan_in = in_features = 1000`，ReLU 的 gain 为 `sqrt(2)`，因此目标标准差为 `sqrt(2 / fan_in) = sqrt(2/1000) ≈ 0.04472`。本例样本均值约 `-7e-05`、样本标准差 `0.04472`，和理论值一致。
- `xavier_uniform_(tensor)`：在 `[-bound, bound]` 均匀采样，`bound = sqrt(6 / (fan_in + fan_out)) = sqrt(6/2000) ≈ 0.05477`。均匀分布 `U(-b, b)` 的标准差是 `b / sqrt(3) ≈ 0.03162`，与样本标准差 `0.03162` 一致。

这里用 `1000 x 1000` 的矩阵是为了让样本量足够大、统计量接近理论值；它仍是固定种子下的一次采样，不是严格证明。初始化失败也值得记住：`xavier_uniform_` 无法从 1D Tensor 计算 fan-in/fan-out，会抛 `ValueError`；在 `int32` Tensor 上做 `kaiming_normal_` 会抛 `NotImplementedError`，因为整数类型没有对应的正态采样 kernel。初始化应针对正确的形状、浮点 dtype 和设备进行，最好紧跟模块创建之后。源码见 [`torch/nn/init.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/init.py)。

### 容器：Sequential、ModuleList 与 ModuleDict

- `nn.Sequential` 按顺序调用子模块，自动用 `"0"`、`"1"`、`"2"` 作为键；例子中 `seq.state_dict()` 的键是 `0.weight`、`0.bias`、`2.weight`、`2.bias`，因为索引 1 的 `ReLU` 没有参数。输入 `(5, 3)` 经过 `Linear(3,4)`、`ReLU`、`Linear(4,2)` 得到 `(5,2)`。
- `nn.ModuleList` 只负责注册和迭代，不定义 `forward`；你用循环自己控制流向，适合多个同构 block。它的参数键如 `0.weight`，不会因为包含 `ReLU` 而多出空键。
- `nn.ModuleDict` 用字符串键索引子模块，适合按配置选择分支；例子中 `enc` 和 `head` 分别执行后得到 `(1, 2)`。

### 权重共享：同一 Parameter 挂到两个位置

`Tied` 把 `self.b.weight` 直接指向 `self.a.weight`，两个 `Linear` 共享同一个 Parameter 对象（`bias=False` 避免额外差异）。输出验证：

- `named_parameters()` 默认去重，只返回 `['a.weight']`；
- `named_parameters(remove_duplicate=False)` 返回 `['a.weight', 'b.weight']`；
- `state_dict()` 仍包含两个键，但 `state["a.weight"].data_ptr() == state["b.weight"].data_ptr()` 为 True，说明它们指向同一块 storage。

因此，优化器若使用默认的 `model.parameters()`，共享权重只会被更新一次；保存后加载时，目标模型也必须在 `__init__` 中重新绑定同一个 Parameter，否则 `module.` 路径会变成两份独立权重（Ch 14 会结合 `load_state_dict` 和 safetensors 再验证）。

## 底层机制：层只是有状态的函数包装

把前面的行为压缩成一条路径：

```
nn.Linear(x)
  └─ Module.__call__ → ... → Linear.forward(x)
       └─ F.linear(x, self.weight, self.bias)
            └─ aten::linear / addmm 等算子（Ch 01/02）
```

`nn.BatchNorm1d` 的路径多一层状态读取：

```
BatchNorm1d.forward(x)
  ├─ self.training == True
  │    └─ 用 batch 统计量归一化 + 更新 running_mean/running_var buffer
  └─ self.training == False
       └─ 用 running_mean/running_var buffer 归一化
```

`nn.MultiheadAttention` 则是“多个线性投影 + attention 计算 + 输出投影”的模块包装；`F.scaled_dot_product_attention` 则是直接接收 `q/k/v` 的张量算子。它们的共同点是：层本身不实现新的数学规则，只负责**保存参数/缓冲区、检查形状、把调用委托给 functional API 或底层 aten 算子**。

源码入口可以按下面定位：

| 主题 | PyTorch `v2.16.0` 源码 |
|---|---|
| Linear | [`torch/nn/modules/linear.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/linear.py) |
| Conv2d | [`torch/nn/modules/conv.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/conv.py) |
| BatchNorm | [`torch/nn/modules/batchnorm.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/batchnorm.py) |
| LayerNorm | [`torch/nn/modules/normalization.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/normalization.py) |
| Embedding | [`torch/nn/modules/sparse.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/sparse.py) |
| Dropout | [`torch/nn/modules/dropout.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/dropout.py) |
| Attention | [`torch/nn/modules/activation.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/activation.py) |
| Functional | [`torch/nn/functional.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/functional.py) |
| 初始化 | [`torch/nn/init.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/init.py) |
| 容器 | [`torch/nn/modules/container.py`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/container.py) |

## 对比与取舍

| 选择 | 优点 | 代价 / 边界 |
|---|---|---|
| `nn.Linear` 等层对象 | 自动注册参数、可放进模块树和 `state_dict` | 需要实例化并管理状态；层对象本身不表示任意计算图 |
| `F.linear` 等函数 | 无状态、便于复用外部权重、容易写自定义 forward | 调用者要自己管理权重形状、设备、dtype 与注册 |
| `nn.Sequential` | 顺序模型写法短，参数名自动生成 | 只适合单输入链式结构；分支和多输入要自己写 Module |
| `nn.ModuleList` | 可索引、可迭代、自动注册 | 需要自己实现 forward 逻辑 |
| `nn.ModuleDict` | 按名字选择子模块，适合配置化网络 | 需要自己定义 forward 和缺省策略 |
| `nn.MultiheadAttention` | 投影、分头、注意力、输出投影打包，参数自动注册 | 输入 shape/`batch_first`/掩码约定多，调试时需逐项核对 |
| `F.scaled_dot_product_attention` | 无参数、直接控制 q/k/v 布局与 mask | 不帮你创建投影权重，调用者要自行拆分 head 和整理维度 |

## 踩雷集锦

1. **`Conv2d` 输出是四维的，接 `Linear` 前忘记 flatten 或把通道/空间维顺序弄错。** 错误直觉是“卷积输出可以直接当一维特征”；正确做法是核对 `NCHW`，使用 `out.flatten(1)` 得到 `(N, C*H*W)`，再确认下一层的 `in_features` 等于 `C*H*W`。错误消息往往是 matmul 的 shape 不匹配，但根源在上一层布局。
2. **`F.softmax` 省略 `dim`。** 在 2.16.0 它给出 `UserWarning` 并按隐式维度计算，这不是“可以省略”的保证；不同维度的结果不同（`dim=-1` 与 `dim=0` 的实测输出不同）。库代码和实验中都显式写 `dim=-1` 或所需维度。
3. **`nn.Dropout` 在 `eval()` 下仍然随机？** 错误直觉是“Dropout 永远按概率丢弃”；正确做法是确认父模块已经 `eval()`，并且调用的是 `model(x)`（或至少会走到 Dropout 的 forward）。如果自己做 `forward` 循环时漏传 `training` 状态，要检查子模块的 `.training`。
4. **普通层里的 `F.relu(..., inplace=True)` 改坏了输入。** `F.relu(x)` 默认返回新 Tensor，`inplace=True` 会复用并改写输入 storage；对 `requires_grad=True` 的叶子 Tensor 原地操作会直接报错。用 `nn.ReLU(inplace=True)` 或 `F.relu(..., inplace=True)` 前，要确认该 Tensor 不是需要保留的叶子/保存值。
5. **把 `F.softmax` 或概率当 `F.cross_entropy` 的输入，或者传 `float` 做 target。** `cross_entropy` 接收 logits 与整数类别索引；先做 softmax 会改变数值语义，`target` 是 `Long`/`Byte` 才合法，浮点目标在 2.16 会报 `RuntimeError`。损失函数的完整语义见 Ch 16。
6. **初始化器用错 dtype/形状，或者初始化到错误对象上。** `kaiming_normal_` 在 `int32` Tensor 上报 `NotImplementedError`，`xavier_uniform_` 在 1D Tensor 上报 `ValueError`；`nn.init` 原地修改传入张量，若你初始化了临时 Tensor 却没有把它赋回模块，模块权重不会发生变化。
7. **共享参数只改一半引用。** `self.b.weight = self.a.weight` 必须赋的是同一个 `Parameter`；如果你复制了值或只在 forward 里共用某个普通 Tensor，优化器和 `state_dict` 会把它们当独立状态。共享后还要检查 `named_parameters()` 的去重与 `state_dict()` 的双键。

## 进阶：再往深一层

### 从源码看“层调函数”

以 `Linear` 为例，`__init__` 做两件事：创建 `weight`/`bias`（`Parameter`）并调用 `reset_parameters()`；`forward` 只有一行 `return F.linear(input, self.weight, self.bias)`。`BatchNorm` 则把 running stats 注册成 buffer，并在 `forward` 里根据 `self.training` 选择路径。把这些模式记住后，自己写层时就能保持相同的结构：**在 `__init__` 注册状态，在 `forward` 调用 `F.*` 或 `torch.*`，不要在前向过程中创建新的可训练状态**。

### 形状检查顺序

遇到维度报错时，按以下顺序核对比盲试 reshape 更可靠：

1. 输入 batch/序列维与最后一维是否符合层的 API 契约（`Linear` 看最后一维，`Conv2d` 看 `NCHW`，`Embedding` 看整数索引，MHA 看 `batch_first`）；
2. 参数形状是否匹配（`Linear.weight` 是 `(out, in)`，`Conv2d.weight` 是 `(out, in/groups, kH, kW)`）；
3. 是否需要 flatten / transpose / reshape；优先用 `x.flatten(1)` 或显式 `reshape`，避免把 batch 维混进特征维；
4. 最后才是检查 dtype/device 与计算图，不要把形状问题误判为 kernel 问题。

### 初始化与可复现性

初始化器依赖随机数生成器，因此固定 `torch.manual_seed` 能复现初始化结果；但同一段代码在 CPU 与 CUDA、不同线程设置或不同 torch 版本上不保证逐位一致。初始化的目标是让前向/反向的尺度合理，不是让模型“必然收敛”。自定义层若需要特殊初始化，通常覆盖 `reset_parameters()` 并在 `__init__` 调用它；`nn.init` 的参数（如 `mode`、`nonlinearity`）要与后续激活函数匹配，否则 `fan_in`/`gain` 的假设就不成立。

## 动手练习

1. 把 `Conv2d` 的 `stride` 改为 1、`padding` 改为 0，手动用公式算输出 H/W，再用实际 `out.shape` 验证；把 `padding=1, stride=1` 得到“same”尺寸的情况也跑一遍。
2. 用一个 `nn.Sequential` 构造 `Linear -> BatchNorm1d -> Dropout -> Linear` 分类器，在 `train()` 和 `eval()` 下分别输入同一 batch，记录输出和 `running_mean`/`num_batches_tracked` 的变化。
3. 调用 `F.softmax` 时分别省略 `dim`、传 `dim=0`、传 `dim=-1`；记录 warning 与输出行和。再对 `F.cross_entropy` 传 `target` 为 `float` 与 `long`，记录真实报错。
4. 写一个含 `ModuleList` 的残差块堆叠模型，比较 `named_parameters()` 与 `state_dict()` 的键；把其中一个 `Linear` 的 `weight` 共享给另一个层，确认 `remove_duplicate=False` 下的行为。
5. 用 `torch.manual_seed(0)` 分别初始化两个形状 `(512, 512)` 的 `Linear`，统计 `kaiming_uniform_` 和 `xavier_uniform_` 的样本标准差，并与公式值比较；说明 1000×1000 样本为什么比 10×10 更接近理论值。

## 本章重点整理

- `nn.Linear` 权重形状是 `(out_features, in_features)`，计算等价于 `x @ weight.T + bias`；`F.linear` 是同一计算的无状态入口。
- `Conv2d` 默认 `NCHW`，权重形状 `(out_channels, in_channels/groups, kH, kW)`，高宽由 `floor((H + 2*padding - dilation*(k-1) - 1)/stride) + 1` 决定；接线性层前要 flatten。
- BatchNorm 在 train 模式用 batch 统计量并更新 running buffer，在 eval 模式用 running buffer；LayerNorm 按最后若干维归一化，无 running buffer。
- Embedding 的索引必须是整数类型；Dropout 训练时按 `1/(1-p)` 缩放并随机置零，eval 时恒等。
- `MultiheadAttention` 是有参数的模块，SDPA 是无参数的 `q/k/v` 函数；两者输出布局取决于 `batch_first` 和输入 head 维度。
- `nn.init` 原地修改 Tensor；`kaiming_normal_`、`xavier_uniform_` 的公式和约束要与形状、dtype 匹配。
- `Sequential`、`ModuleList`、`ModuleDict` 都是注册子模块的容器；共享权重是同一个 Parameter 对象，`named_parameters()` 默认去重但 `state_dict()` 保留多个路径键。
- `F.*` 的输入契约（dtype、dim、inplace）必须显式检查；盲试 reshape/transpose 不能替代形状语义检查。

## 自我检核

- [ ] 能不看代码写出 `Linear` 的权重形状、输出形状和参数量公式，并解释为什么是 `weight.T`。
- [ ] 能手动计算给定 `H/W/kernel/padding/stride` 的 `Conv2d` 输出大小，并指出接 `Linear` 前需要多少维的 flatten。
- [ ] 能说出 BatchNorm 的哪些状态是 Parameter、哪些是 buffer，以及 train/eval 下分别用哪组统计量。
- [ ] 能解释 `F.relu(x)` 与 `F.relu(x, inplace=True)` 的 storage 行为，以及叶子 Tensor 原地操作为什么报错。
- [ ] 能说出在 2.16.0 中省略 `F.softmax` 的 `dim` 会发生什么，以及为什么仍应显式传 `dim`。
- [ ] 能区分 `nn.MultiheadAttention` 和 `F.scaled_dot_product_attention` 的职责，并说出输入输出 shape 的约定。
- [ ] 能解释共享权重时 `named_parameters()` 和 `state_dict()` 为什么给出不同的键数量。
- [ ] 能说出至少三个初始化的输入/形状约束，并解释为什么固定种子仍不等于跨环境逐位复现。

## 延伸阅读

- **[torch.nn — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/nn.html)**
  - **读哪里**：`Linear`、`Conv2d`、`BatchNorm1d/2d`、`LayerNorm`、`Embedding`、`Dropout`、`MultiheadAttention` 的类页面，重点看 `Shape`、`Attributes` 与 `forward` 签名。
  - **能学到什么 / 关联**：把本章的 shape 公式和默认参数逐项对照官方文档；遇到参数名、默认值或布局差异时，这里是最快的权威入口。

- **[torch.nn.functional — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/nn.functional.html)**
  - **读哪里**：`linear`、`relu`、`softmax`、`cross_entropy`、`scaled_dot_product_attention` 的签名与 note。
  - **能学到什么 / 关联**：理解层与 functional 的边界：函数只接收显式权重/输入，不负责注册状态；重点阅读 `softmax` 的 `dim` 要求和 `scaled_dot_product_attention` 的输入布局。

- **[torch.nn.init — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/nn.init.html)**
  - **读哪里**：`calculate_gain`、`kaiming_normal_`、`xavier_uniform_` 的公式定义和参数说明。
  - **能学到什么 / 关联**：本章的采样结果只是公式的数值验证；这篇文档给出 gain、fan-in/fan-out 和均匀/正态分布的完整定义，适合在写自定义初始化时查阅。

- **[torch.nn.functional.scaled_dot_product_attention — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html)**
  - **读哪里**：参数表（`attn_mask`、`dropout_p`、`is_causal`、`scale`、`enable_gqa`）和 shape 说明。
  - **能学到什么 / 关联**：本章只展示了最基础的 `(B, H, L, D)` 形状和因果掩码；这篇文档说明 mask 广播与不同后端选择，为进一步看 Ch 21/28 的推理与 Attention 优化打基础。

下一章会把这些参数和 buffer 放进文件：`state_dict()` 如何引用它们、`torch.save/load` 与 `weights_only` 的边界、safetensors 与 meta device 的取舍。

→ [Ch 14 — 序列化与 state_dict：save/load、weights_only 与 meta device](./14-serialization-and-state-dict.md)
