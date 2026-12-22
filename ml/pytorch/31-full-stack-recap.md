# Ch 31 — 全链路回顾：一次训练的运行时回放

> **目标**：用一个可运行的小训练脚本，把数据、Tensor、Dispatcher、Autograd、`nn.Module`、DataLoader、优化器、scheduler、checkpoint、`torch.compile`、`torch.export` 和 `inference_mode` 串成一条可观测的链路；每次断掉时，能说出它停在哪一层、该回哪一章。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，无 GPU。为确定性把线程数设为 1；CUDA、多卡、AMP 的完整链路见 Ch 20/21/24–26，本机部分标 `guided`。

## 为什么需要这个？

前 31 章按机制切开：Ch 03 看 Tensor 的 Storage 与 stride，Ch 08–11 看动态图与 autograd 引擎，Ch 15 看 DataLoader，Ch 17–18 看训练循环和 checkpoint，Ch 22 看 `torch.compile` 边界，Ch 27–28 看导出与推理。单看每一段都清楚，真实排障却常常发生在**接缝**：

- 数据从 Dataset 出来，为什么 batch 的 stride、dtype 和预期不同？
- `logits` 的 `grad_fn` 是 `AddmmBackward0`，loss 是 `NllLossBackward0`，反向传播到底在什么时候建图、什么时候累积？
- 训练能收敛，为什么 resume 后验证指标偏了？checkpoint 少了谁？
- `torch.compile` 捕获了什么图？为什么 eval 模式的图里还有 `dropout`？
- `torch.export` 的 `ExportedProgram` 和 `torch.compile` 的 FX 图有什么区别？
- `inference_mode` 的输出为什么 `requires_grad=False`，和 `no_grad` 又差在哪？

如果这些问题只能按章节回忆，说明知识还是孤立的。本章不新增 API 细节，只做一次**运行时回放**：用一个足够小的模型，让每个阶段的中间状态都能打印、对照、复现。目标不是背诵整条命令，而是看到一个现象时能定位边界——比如「验证指标异常」先查 `eval()` 与 `inference_mode()`，「resume 不精确」先查 optimizer/scheduler/RNG，「compile 图断开」先查 `.item()` 与数据相关控制流。

## 先建立直觉

把一次训练想成一条流水线，每个工位都往外递一个带状态的工件：

```
合成数据
  │ TensorDataset + DataLoader（shuffle、batch、collate）
  ▼
Tensor x, y                         shape / dtype / stride / storage
  │ TinyMLP.forward
  ▼
Dispatcher → aten.linear / relu / dropout → CPU kernel
  │ 记录动态图
  ▼
logits: requires_grad=True, grad_fn=AddmmBackward0
  │ CrossEntropyLoss → NllLossBackward0
  ▼
loss.backward() → 参数 .grad 累积 → clip_grad_norm_
  │ SGD.step() + StepLR.step()
  ▼
state_dict / optimizer / scheduler / RNG / loader generator
  │ torch.save / torch.load(weights_only=True)
  ▼
checkpoint（模型、优化器、调度器与随机状态）
  │ torch.compile：Dynamo 捕获 FX 图 → 后端
  │ torch.export：ATen 级 ExportedProgram
  ▼
inference_mode() 推理：无梯度、无 view 跟踪
```

每个工位对应一组可观测字段：

| 边界 | 观测什么 | 对应章节 |
|---|---|---|
| 数据 | batch shape、dtype、stride、样本顺序 | Ch 03/04/06/15 |
| 前向 | `requires_grad`、`grad_fn`、logits shape/stride | Ch 08/12/13 |
| 反向 | loss 值、grad_fn、梯度形状与 norm | Ch 08–11/16 |
| 更新 | `zero_grad`、clip、`optimizer.step()`、lr 序列 | Ch 16/17 |
| 持久化 | `state_dict` keys、checkpoint bytes、RNG/loader state | Ch 14/18 |
| 编译 | Dynamo 图节点、graph break、后端行为 | Ch 22/29 |
| 导出/推理 | ATen 图节点、`ExportedProgram`、`is_inference` | Ch 27/28 |

## 实验设计：小到能看清每个节点

脚本 `ml/pytorch/code/31_01_full_pipeline.py` 的配置都经过控制：

- **数据**：3 类、2 维特征、每类 64 个合成点，共 192 个。每类前 48 个作训练集（144 个），后 16 个作验证集（48 个）：两个集合都含三类，训练集能被 `batch_size=16` 整除，验证集很小，循环一眼能看完。
- **模型**：`Linear(2, 16) → ReLU → Dropout(0.1) → Linear(16, 3)`。只有两层线性，图节点少；保留 Dropout 是为了让 `train()/eval()` 与 RNG checkpoint 有真实意义。
- **训练**：`CrossEntropyLoss`、`SGD(lr=0.2, momentum=0.9)`、`StepLR(step_size=2, gamma=0.5)`；每 epoch 调一次 `scheduler.step()`，避免把 scheduler 当作每 batch 调用。
- **确定性**：`torch.manual_seed(2026)`、`torch.set_num_threads(1)`，DataLoader 的 shuffle 用独立 `Generator().manual_seed(42)`。这样参数、dropout mask 和数据顺序都被钉住，便于比较「保存/恢复」与「重复运行」。

这是一份**机制演示**，不是性能基准：CPU、单线程、极小 shape，输出里的 loss/acc 只用于验证链路，不能外推到真实训练速度。

## 完整脚本

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/31_01_full_pipeline.py
```

```python
"""Ch 31 — 一次小训练的全链路运行时回放（CPU，torch 2.16.0+cpu）。"""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(7)
    centers = torch.tensor([[-1.0, -1.0], [0.0, 1.5], [1.5, -0.5]])
    xs = [centers[c] + 0.25 * torch.randn(64, 2, generator=gen) for c in range(3)]
    ys = [torch.full((64,), c, dtype=torch.long) for c in range(3)]
    x, y = torch.stack(xs), torch.stack(ys)
    return x[:, :48].reshape(-1, 2), y[:, :48].reshape(-1), x[:, 48:].reshape(-1, 2), y[:, 48:].reshape(-1)


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    loss_fn, total_loss, correct, n = nn.CrossEntropyLoss(), 0.0, 0, 0
    with torch.inference_mode():
        for xb, yb in loader:
            logits = model(xb)
            total_loss += float(loss_fn(logits, yb)) * len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum())
            n += len(yb)
    return total_loss / n, correct / n


def train_epoch(model: nn.Module, opt: torch.optim.Optimizer, loader: DataLoader, epoch: int) -> None:
    model.train()
    loss_fn, running, n = nn.CrossEntropyLoss(), 0.0, 0
    for xb, yb in loader:
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        running += float(loss.detach()) * len(yb)
        n += len(yb)
    print(f"  epoch {epoch}: train_loss={running / n:.4f}")


def make_opt(model: nn.Module) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.StepLR]:
    opt = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.9)
    return opt, torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)


def main() -> None:
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    x_train, y_train, x_val, y_val = make_data()
    train_set, val_set = TensorDataset(x_train, y_train), TensorDataset(x_val, y_val)
    gen = torch.Generator().manual_seed(42)
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True, generator=gen)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False)
    xb, yb = next(iter(train_loader))
    print("=== 1. data ===")
    print("train/val/batch:", (len(train_set), tuple(x_train.shape), x_train.stride()),
          (len(val_set), tuple(x_val.shape), x_val.stride()), (tuple(xb.shape), xb.dtype, yb.dtype, xb.stride()))

    print("=== 2. model and first forward/backward ===")
    model = TinyMLP()
    opt, sched = make_opt(model)
    loss_fn = nn.CrossEntropyLoss()
    print("state_dict keys:", list(model.state_dict().keys()))
    opt.zero_grad(set_to_none=True)
    logits = model(xb)
    loss = loss_fn(logits, yb)
    print("logits:", tuple(logits.shape), logits.dtype, logits.stride(), "grad_fn:", type(logits.grad_fn).__name__)
    print("loss:", round(float(loss.detach()), 4), "grad_fn:", type(loss.grad_fn).__name__)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    print("grad_norm:", round(float(norm), 4), "weight grad:", tuple(model.net[0].weight.grad.shape))
    opt.step()

    print("=== 3. train, checkpoint, resume ===")
    for epoch in (0, 1):
        train_epoch(model, opt, train_loader, epoch)
        sched.step()
    print("lr after epoch 1:", opt.param_groups[0]["lr"])
    print("val after epoch 1: loss=%.4f acc=%.4f" % evaluate(model, val_loader))

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "ckpt.pt"
        checkpoint = {
            "epoch": 2, "model": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(), "torch_rng_state": torch.get_rng_state(),
            "loader_gen_state": gen.get_state(),
        }
        torch.save(checkpoint, ckpt_path)
        expected_rand = torch.rand(3)
        expected_batch = next(iter(train_loader))[0].clone()
        expected_logits = model.eval()(x_val[:4]).detach().clone()

        loaded = torch.load(ckpt_path, weights_only=True)
        resumed = TinyMLP()
        resumed.load_state_dict(loaded["model"])
        resumed_opt, resumed_sched = make_opt(resumed)
        resumed_opt.load_state_dict(loaded["optimizer"])
        resumed_sched.load_state_dict(loaded["scheduler"])
        torch.set_rng_state(loaded["torch_rng_state"])
        resumed_gen = torch.Generator()
        resumed_gen.set_state(loaded["loader_gen_state"])
        resumed_loader = DataLoader(train_set, batch_size=16, shuffle=True, generator=resumed_gen)
        resumed.eval()
        print("checkpoint keys:", list(loaded.keys()), "bytes:", ckpt_path.stat().st_size)
        print("restored logits equal:", torch.equal(resumed(x_val[:4]), expected_logits))
        print("restored rng equal:", torch.equal(torch.rand(3), expected_rand))
        print("restored batch equal:", torch.equal(next(iter(resumed_loader))[0], expected_batch))
        train_epoch(resumed, resumed_opt, resumed_loader, 2)
        resumed_sched.step()
        print("val after resume: loss=%.4f acc=%.4f" % evaluate(resumed, val_loader))

    print("=== 4. torch.compile capture ===")
    eval_model = copy.deepcopy(resumed).eval()
    example, captured = x_val[:4], []

    def record_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        captured.extend((n.op, getattr(n.target, "__name__", str(n.target))) for n in gm.graph.nodes)
        gm.recompile()
        return gm.forward

    compiled_out = torch.compile(eval_model, backend=record_backend)(example)
    eager_out = eval_model(example)
    print("compiled nodes:", captured)
    print("compile matches eager:", torch.allclose(compiled_out, eager_out, atol=1e-6, rtol=1e-5))

    print("=== 5. torch.export and inference_mode ===")
    ep = torch.export.export(eval_model, (example,))
    print("export nodes:", [(n.op, str(n.target)) for n in ep.graph.nodes])
    print("export state_dict keys:", list(ep.state_dict.keys()))
    for node in ep.graph.nodes:
        if "dropout" in str(node.target):
            print("dropout args:", node.args)
    with torch.inference_mode():
        out = ep.module()(example)
    print("inference_mode:", torch.is_inference(out), "requires_grad:", out.requires_grad)
    print("export logits:", tuple(out.shape), [round(v, 4) for v in out[0].tolist()])
    print("export matches eager:", torch.allclose(out, eager_out, atol=1e-6, rtol=1e-5))


if __name__ == "__main__":
    main()
```

本机实测输出（两次运行逐字一致）：

```text
=== 1. data ===
train/val/batch: (144, (144, 2), (2, 1)) (48, (48, 2), (2, 1)) ((16, 2), torch.float32, torch.int64, (2, 1))
=== 2. model and first forward/backward ===
state_dict keys: ['net.0.weight', 'net.0.bias', 'net.3.weight', 'net.3.bias']
logits: (16, 3) torch.float32 (3, 1) grad_fn: AddmmBackward0
loss: 1.0508 grad_fn: NllLossBackward0
grad_norm: 0.9477 weight grad: (16, 2)
=== 3. train, checkpoint, resume ===
  epoch 0: train_loss=0.2859
  epoch 1: train_loss=0.0049
lr after epoch 1: 0.1
val after epoch 1: loss=0.0000 acc=1.0000
checkpoint keys: ['epoch', 'model', 'optimizer', 'scheduler', 'torch_rng_state', 'loader_gen_state'] bytes: 14933
restored logits equal: True
restored rng equal: True
restored batch equal: True
  epoch 2: train_loss=0.0162
val after resume: loss=0.0000 acc=1.0000
=== 4. torch.compile capture ===
compiled nodes: [('placeholder', 'L_self_modules_net_modules_0_parameters_weight_'), ('placeholder', 'L_self_modules_net_modules_0_parameters_bias_'), ('placeholder', 'L_x_'), ('placeholder', 'L_self_modules_net_modules_3_parameters_weight_'), ('placeholder', 'L_self_modules_net_modules_3_parameters_bias_'), ('call_function', 'linear'), ('call_function', 'relu'), ('call_function', 'dropout'), ('call_function', 'linear'), ('output', 'output')]
compile matches eager: True
=== 5. torch.export and inference_mode ===
export nodes: [('placeholder', 'p_net_0_weight'), ('placeholder', 'p_net_0_bias'), ('placeholder', 'p_net_3_weight'), ('placeholder', 'p_net_3_bias'), ('placeholder', 'x'), ('call_function', 'aten.linear.default'), ('call_function', 'aten.relu.default'), ('call_function', 'aten.dropout.default'), ('call_function', 'aten.linear.default'), ('output', 'output')]
export state_dict keys: ['net.0.weight', 'net.0.bias', 'net.3.weight', 'net.3.bias']
dropout args: (relu, 0.1, False)
inference_mode: True requires_grad: False
export logits: (4, 3) [9.875, -5.2338, -5.4135]
export matches eager: True
```

## 逐段回放：每个数字对应哪层机制

### 1. 数据：从合成点到 Tensor batch

`TensorDataset` 只按索引取出 `(x[i], y[i])`，真正的 batch 组装由 DataLoader 的默认 `collate_fn` 完成：把 16 个 `(2,)` 样本堆成 `(16, 2)`，把 16 个标量标签堆成 `(16,)`。

- `train` 是 `(144, 2)`，`stride=(2, 1)`：一维行优先连续布局；`val` 同理 `(48, 2)`。
- 标签是 `torch.int64`，这是 `nn.CrossEntropyLoss` 期望的类别索引 dtype（不是 float，也不是 one-hot）。
- `DataLoader(shuffle=True, generator=gen)` 使用独立 generator；这保证「换了全局 `torch.manual_seed` 之外的数据顺序仍然可复现」，也是 checkpoint 里需要保存 `loader_gen_state` 的原因（Ch 15/18）。
- 这一步出问题，先查 Dataset 返回值、`collate_fn`、dtype 与 batch 维度，而不是先怀疑模型（Ch 13/15）。若把 CUDA 张量放进 Dataset，会在多 worker 下踩进程/设备坑（Ch 07/15）。

### 2. 前向与反向：动态图在什么时候长出来

- `model.state_dict()` 只有四个参数：`net.0.weight/bias` 与 `net.3.weight/bias`。`ReLU` 与 `Dropout` 没有可训练参数，因此不出现在 `state_dict` 里；这验证了 `nn.Sequential` 的编号键规则（Ch 12/14）。
- `logits` 形状 `(16, 3)`、`stride=(3, 1)`、`requires_grad=True`、`grad_fn=AddmmBackward0`。最后一层 `nn.Linear` 内部是 `addmm`，其输出挂上 autograd 节点；这对应 Ch 08 的动态图记录与 Ch 13 的线性层实现。
- `CrossEntropyLoss` 把 logits 与类别索引合成标量 loss，`grad_fn` 为 `NllLossBackward0`（内部先 log-softmax，再 nll；Ch 16）。
- `loss.backward()` 从 `NllLossBackward0` 沿 `AddmmBackward0` 和 ReLU/Dropout 反向节点推进，把梯度累积到每个叶参数 `.grad`。`weight grad: (16, 2)` 与第一层权重形状一致；`clip_grad_norm_` 返回所有参数梯度的总范数 `0.9477`（<5.0，所以这一步没有缩放）。
- `opt.zero_grad(set_to_none=True)` 把旧 `.grad` 置为 `None`，防止跨 step 累加；Ch 16/17 已经展示过忘记清零会让梯度翻倍。Ch 31 的 `31_02_failure_modes.py` 也复现了：连续两次 backward 后 `grad2 == 2 * grad1` 为 `True`。

### 3. 训练、checkpoint 与恢复：验证的是状态协议

- 每个 epoch 开头 `model.train()` 开启 Dropout；每个 batch 顺序为：清零梯度 → 前向 → loss → 反向 → clip → `optimizer.step()`。`StepLR(step_size=2, gamma=0.5)` 在每 epoch 结束后 `step()`，所以 epoch 1 后 lr 从 0.2 变为 0.1；把 scheduler 放进 batch 循环里会得到完全不同的 lr 曲线（Ch 17）。
- 训练 loss 从 `0.2859` 降到 `0.0049`，验证在 `model.eval()` + `torch.inference_mode()` 下进行，`acc=1.0`。验证阶段用 inference mode 是为了关闭 autograd 与 view 跟踪、减少记录开销；如果忘了 `eval()`，Dropout 会继续随机丢弃（Ch 17/28）。
- checkpoint 不是只有 `model.state_dict()`。脚本保存了 `epoch`、模型、optimizer、scheduler、`torch_rng_state`、`loader_gen_state`，共 14,933 字节；`torch.load(..., weights_only=True)` 只允许安全的基础类型/张量。恢复后用三行对照验证：
  - `restored logits equal: True`：参数与 `eval()` 状态精确恢复；
  - `restored rng equal: True`：保存后的全局 RNG 序列可复现（Dropout 会用到）；
  - `restored batch equal: True`：DataLoader 的下一个 shuffle batch 与保存点一致。
- 这三个 `True` 只说明保存点上的状态一致；要做到「中断后与不中断运行每个周期都一致」，还要把 optimizer state、scheduler `last_epoch`、学习率、数据生成器与模型配置一起恢复，并保证环境/线程设置一致。Ch 18 用完整续跑对照展示了这一点。

### 4. `torch.compile`：Dynamo 捕获的图长什么样

脚本使用一个 recording backend，把 Dynamo 交给后端的 FX 图节点打印出来，然后直接返回 `gm.forward` 执行：

- 5 个 `placeholder` 分别是 4 个参数和输入 `x`；`call_function` 节点是 `linear → relu → dropout → linear`，最后 `output`。
- 图里出现 `dropout` 不代表推理时一定丢弃：`eval_model` 已切到 `eval()`，`nn.Dropout` 会把 `training=False` 作为常量传进算子。要确认语义，应看节点参数/导出图，而不是只看节点名（导出图里明确打印了 `dropout args: (relu, 0.1, False)`）。
- `compile matches eager: True` 验证了捕获后的执行数值一致。这里的 recording backend 只用于**观察 Dynamo 图**；真实 `torch.compile` 默认交给 Inductor，会继续做 AOTAutograd、分解、融合与 codegen，也可能在数据相关控制流处 graph break（Ch 22/29）。拿这个脚本测「编译加速」没有意义，因为没有 warmup、计时与默认后端。
- 若把模型改成 `if x.sum().item() > 0` 分支，Dynamo 会在这里断开图；`31_02_failure_modes.py` 实测 `graph_count=2`、`graph_break_count=1`，原因是 `Unsupported Tensor.item() call with capture_scalar_outputs=False`（Ch 01/22）。

### 5. `torch.export` 与 `inference_mode`：从训练对象到可交付图

`torch.export.export(eval_model, (example,))` 产出 `ExportedProgram`，它和 `torch.compile` 的 FX 图不是同一个层次：

- 导出图把参数提升为显式 `placeholder`（`p_net_0_weight` 等），并调用 `aten.linear.default`、`aten.relu.default`、`aten.dropout.default`、`aten.linear.default`；`ep.state_dict` 仍保留参数键 `net.0.weight` 等，便于加载/保存。
- `dropout args: (relu, 0.1, False)` 说明 `eval()` 的 `training=False` 被固化进图；这正是「导出前必须先 `eval()`」的具体证据。若在 `train()` 下导出，Dropout 的随机行为会被捕获成需要特殊处理的形式。
- 在 `with torch.inference_mode():` 下执行 `ep.module()(example)`，输出满足 `torch.is_inference(out) == True` 且 `requires_grad == False`；这与训练时的 `logits.requires_grad=True` 形成对照。`inference_mode` 的 tensor 不能再参与需要 autograd 的后续计算，适合纯推理/部署路径（Ch 09/28）。
- `ExportedProgram` 是可交付的图 IR，不等于「已经在 Python 外运行」；消费它的运行时、动态 shape 约束、算子覆盖与 ONNX/TorchScript 的边界见 Ch 27。验证导出的第一原则仍是数值对照：`export matches eager: True`。

`inference_mode` 与 `no_grad` 的差别可以直接用错误消息确认：

```python
import torch

w = torch.ones(2, requires_grad=True)
with torch.inference_mode():
    x = torch.ones(2)
with torch.no_grad():
    x2 = torch.ones(2)
print("inference:", torch.is_inference(x), x.requires_grad)
print("no_grad:", torch.is_inference(x2), x2.requires_grad)
try:
    (x * w).sum().backward()
except RuntimeError as exc:
    print(type(exc).__name__ + ":", str(exc).splitlines()[0])
```

本机实测输出：

```text
inference: True False
no_grad: False False
RuntimeError: Inference tensors cannot be saved for backward. Please do not use Tensors created in inference mode in computation tracked by autograd. To work around this, you can make a clone to get a normal tensor and use it in autograd, or use `torch.no_grad()` instead of `torch.inference_mode()`.
```

因此 `inference_mode` 不是 `no_grad` 的别名：前者创建的 tensor 带 inference 标记，不能进入需要保存中间量的 autograd 计算；推理/验证用它可以省掉版本跟踪，交互式调试或需要把结果再交给训练图时用 `no_grad()` 更灵活（Ch 09/28）。

## 横向章节对照

| 章节 | 一句话 | 关键 API | 关键源码入口 |
|---|---|---|---|
| Ch 00 | 固定解释器、wheel 与线程/随机基线 | `torch.__version__`、`collect_env` | `torch/utils/collect_env.py` |
| Ch 01 | 一次调用穿过 Python、C++ 与后端三层 | `torch.add`、`torch.ops.aten` | `torch/__init__.py`、`aten/src/ATen/core/dispatch/Dispatcher.h` |
| Ch 02 | Dispatcher 按 key set 选实现并支持 redispatch | `_dispatch_dump`、`TorchDispatchMode` | `aten/src/ATen/core/dispatch/Dispatcher.h` |
| Ch 03 | Tensor 是 TensorImpl + Storage + metadata | `TensorImpl`、`stride()`、`storage_offset()` | `c10/core/TensorImpl.h` |
| Ch 04 | 索引、广播与 shape 推导规则 | `__getitem__`、`expand`、`broadcast_shapes` | `aten/src/ATen/native/TensorAdvancedIndexing.cpp` |
| Ch 05 | dtype 提升、溢出、舍入与数值边界 | `promote_types`、`bfloat16`、`isfinite` | `torch/_prims_common/__init__.py` |
| Ch 06 | view/reshape/contiguous 与 storage 共享 | `view`、`reshape`、`contiguous` | `torch/_tensor.py`、`aten/src/ATen/native/Resize.cpp` |
| Ch 07 | device、stream 与异步执行语义（CUDA guided） | `.to()`、`torch.cuda.Stream` | `torch/cuda/streams.py` |
| Ch 08 | requires_grad 与动态反向图的构建 | `requires_grad`、`grad_fn`、`backward` | `torch/csrc/autograd/engine.cpp`、`variable.h` |
| Ch 09 | Autograd 引擎的依赖计数与就绪队列 | `torch.autograd.grad`、`no_grad` | `torch/csrc/autograd/engine.cpp` |
| Ch 10 | hooks、高阶梯度与自定义 Function | `register_hook`、`autograd.Function` | `torch/autograd/function.py` |
| Ch 11 | 激活重算、anomaly 与反向调试 | `utils.checkpoint`、`set_detect_anomaly` | `torch/utils/checkpoint.py`、`anomaly_mode.cpp` |
| Ch 12 | Module 树、参数注册与 call hooks | `nn.Module`、`named_parameters` | `torch/nn/modules/module.py` |
| Ch 13 | 核心层、functional API 与初始化 | `nn.Linear`、`F.relu`、`F.scaled_dot_product_attention` | `torch/nn/modules/linear.py`、`torch/nn/functional.py` |
| Ch 14 | state_dict 与 save/load、meta device | `state_dict`、`load_state_dict`、`torch.save` | `torch/serialization.py` |
| Ch 15 | Dataset/Sampler/DataLoader 数据管线 | `DataLoader`、`collate_fn`、`Generator` | `torch/utils/data/dataloader.py` |
| Ch 16 | 损失函数与优化器的数值/状态语义 | `CrossEntropyLoss`、`SGD`、`AdamW` | `torch/nn/modules/loss.py`、`torch/optim/` |
| Ch 17 | train/eval、累积、clip、AMP、scheduler | `train()`、`eval()`、`clip_grad_norm_` | `torch/optim/lr_scheduler.py`、`nn/utils/clip_grad.py` |
| Ch 18 | 完整 checkpoint、确定性与训练诊断 | `get_rng_state`、`use_deterministic_algorithms` | `torch/random.py`、`torch/csrc/autograd/anomaly_mode.cpp` |
| Ch 19 | CPU 性能：线程、后端与 benchmark 协议 | `set_num_threads`、`benchmark.Timer` | `torch/utils/benchmark/utils/timer.py`、`c10/core/CPUAllocator.cpp` |
| Ch 20 | CUDA stream/event/allocator 与 CUDA graphs（guided） | `torch.cuda.Event`、`CUDACachingAllocator` | `torch/cuda/streams.py`、`c10/cuda/CUDACachingAllocator.cpp` |
| Ch 21 | autocast、GradScaler 与低精度数值 | `torch.autocast`、`GradScaler` | `torch/amp/autocast_mode.py`、`torch/amp/grad_scaler.py` |
| Ch 22 | Dynamo 捕获边界、graph break 与后端接口 | `torch.compile`、`_dynamo.explain` | `torch/_dynamo/` |
| Ch 23 | 自定义算子注册、fake 与 autograd | `torch.library`、`register_fake` | `torch/library.py` |
| Ch 24 | DDP 梯度桶与 all-reduce | `DistributedDataParallel`、`no_sync` | `torch/nn/parallel/distributed.py` |
| Ch 25 | FSDP/DTensor/模型并行（部分 guided） | `FSDP`、`DTensor` | `torch/distributed/fsdp/`、`torch/distributed/tensor/` |
| Ch 26 | 分布式调试与 collective 性能（部分 guided） | `Profiler`、Gloo/NCCL | `torch/csrc/distributed/c10d/ProcessGroup.hpp` |
| Ch 27 | `torch.export`、ONNX、TorchScript 边界 | `torch.export.export`、`export.save` | `torch/export/__init__.py` |
| Ch 28 | inference mode、量化与推理优化 | `inference_mode`、`ao.quantization` | `torch/autograd/grad_mode.py`、`torch/ao/quantization/` |
| Ch 29 | profiler、FX、dispatch mode 与测试 | `profiler`、`assert_close`、`make_fx` | `torch/profiler/profiler.py`、`torch/testing/_comparison.py` |
| Ch 30 | 源码树、wheel、torchgen 与上游测试/PR | `torchgen`、`test_ops.py`、`OpInfo` | `torchgen/`、`test/test_ops.py` |
| Ch 31 | 用完整脚本回放整条训练/编译/导出链 | 本章 `31_01` / `31_02` | `ml/pytorch/code/31_01_full_pipeline.py` |

## 踩雷总结：跨章 Top 8

1. **忘记 `zero_grad` 或清零位置错**：梯度会跨 batch 累加。`31_02_failure_modes.py` 实测：两次 backward 不 step/不清零后 `grad2` 正好是 `grad1` 的两倍（Ch 16/17）。
2. **训练/验证忘记切换 `train()`/`eval()`**：Dropout 与 BatchNorm 的行为会不同。脚本中同一输入在 `train()` 下两次 Dropout 得到不同结果，在 `eval()` 下得到确定输出（Ch 12/13/17）。
3. **只保存 `state_dict` 却声称完整 resume**：模型参数之外的 optimizer、scheduler、epoch、RNG、DataLoader generator 都会影响后续轨迹；缺任何一项都可能「权重一样、loss 不同」（Ch 14/18）。
4. **在循环中保留带图的 loss（如 `total += loss`）**：会把反向图留在内存里，训练越久越慢/越涨内存；统计量用 `loss.detach()` 或 `loss.item()`（Ch 11/17）。
5. **在 `torch.compile` 区域里用 `.item()` 做数据相关分支**：Dynamo 在这里 graph break；本章 `31_02` 的真实原因是 `Unsupported Tensor.item() call with capture_scalar_outputs=False`（Ch 01/22）。
6. **把 recording backend 或单次计时当作性能结论**：捕获到的图只说明 Dynamo 看到了什么；Inductor 的编译、融合与加速需要默认后端、warmup、多轮和明确 shape/线程条件（Ch 19/22）。
7. **看到图里有 `dropout` 就认为推理会随机丢弃**：`eval()` 的 `training=False` 是图里的常量参数；导出前务必 `eval()`，并通过参数或数值对照确认，而不是只读节点名（Ch 13/27）。
8. **把 `no_grad()` 与 `inference_mode()` 混为一谈**：推理/验证优先 `inference_mode()`（无梯度且不做 view 版本跟踪）；`no_grad()` 只控制 autograd 记录。两者都能让 `requires_grad` 为假，但 inference tensor 不能进入后续 autograd 计算；同时仍要手动 `eval()` 处理 Dropout/BN（Ch 09/28）。

### 故障模式实测

脚本 `ml/pytorch/code/31_02_failure_modes.py` 把上面三条最容易复发的错误压缩成可重复实验：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/31_02_failure_modes.py
```

本机实测输出：

```text
=== missing zero_grad ===
grad1: [[-0.49329638481140137, -0.9865927696228027]]
grad2: [[-0.9865927696228027, -1.9731855392456055]]
grad2 == 2 * grad1: True
=== dropout train/eval ===
train draw 1: [2.0, 0.0, 0.0, 0.0]
train draw 2: [0.0, 2.0, 2.0, 2.0]
eval draw: [1.0, 1.0, 1.0, 1.0]
=== compile graph break ===
graph_count: 2
graph_break_count: 1
reason: Unsupported Tensor.item() call with capture_scalar_outputs=False
```

**复跑说明**：上面的数值来自本机一次真实运行；复跑时如果改过 seed、线程数或 PyTorch 版本，浮点末位可能变化，但 `grad2 == 2 * grad1: True`、`eval draw` 全为 1.0、graph break 计数与首行原因应保持同样的结构。

## 动手练习

1. **改随机性**：删掉 `torch.manual_seed(2026)` 与 DataLoader 的 `generator`，连续运行两次，比较 `train_loss`、`val` 和 `export logits`。再只恢复其中一个种子，观察哪部分先不稳定（Ch 15/18）。
2. **改 Dropout**：把 `p` 从 0.1 调到 0.5，比较 epoch 0/1 的 loss 与 `checkpoint bytes`。思考为什么 `state_dict` 键没变，但恢复后输出会变。
3. **改 resume 字段**：从 checkpoint 里删掉 `loader_gen_state`，重复恢复并比较 `restored batch equal`。再删 `torch_rng_state`，观察哪项先失败（Ch 18）。
4. **观察 graph break**：运行 `.scratch/pytorch-env/bin/python ml/pytorch/code/31_02_failure_modes.py`，把三个故障模式与你修改过的模型对应起来；再把 `x.sum().item()` 改成张量比较（不转 Python 标量）并重新捕获（Ch 22）。
5. **换后端**：把 `record_backend` 改成默认 `torch.compile(eval_model)`，分别记录首次调用与第二次调用的耗时（带 warmup、明确 shape/线程）；不要只报一个「加速比」（Ch 19/22）。
6. **改推理 API**：把 `with torch.inference_mode()` 换成 `with torch.no_grad()`，对比 `torch.is_inference(out)` 与把 `out` 再送入 `out.sum().backward()` 时是否报错；把结果与 Ch 09/28 的说明对照。
7. **导出往返**：把 `ep` 用 `torch.export.save` 写到临时 `.pt2`，再 `torch.export.load`，比较重新加载后的输出与 `eval_model`（Ch 27）。

## 本章重点整理

- 一条训练链由多个可观测边界组成：data loader 产出 shape/dtype/stride，forward 建立 `grad_fn`，backward 累积 `.grad`，optimizer/scheduler 更新状态，checkpoint 保存全部恢复契约。
- `logits.grad_fn`、`loss.grad_fn`、`weight.grad.shape`、`lr`、`state_dict` keys 是比「loss 在下降」更有诊断力的状态；它们分别对应 Dispatcher/autograd、loss、优化器、调度器与序列化。
- 完整 resume 需要模型、optimizer、scheduler、RNG 与数据顺序；只存 `state_dict` 只能恢复权重，不保证后续轨迹一致。
- `torch.compile` 的 recording backend 展示的是 Dynamo 捕获层；默认后端继续降级到 Inductor，性能结论必须带 warmup、shape、线程与轮数。
- `torch.export` 产出 ATen 级 `ExportedProgram`，参数与 `eval()` 常量显式进入图；导出前必须 `eval()`，并用 eager 数值对照验证。
- `inference_mode()` 产出 inference tensor，`requires_grad=False`；它不替代 `eval()`，也不改变模型参数，只改变 autograd/view 跟踪与推理开销边界。

## 自我检核

- [ ] 不看脚本，能说出一次训练从 DataLoader 到 optimizer.step 之间每个边界传递的状态，并至少列出三个可观测字段。
- [ ] 能解释 `AddmmBackward0` 与 `NllLossBackward0` 分别从哪里来，以及为什么 `model.state_dict()` 没有 ReLU/Dropout 的键。
- [ ] 给出一份最小完整 checkpoint 字段，并说明删掉 optimizer、scheduler、RNG、loader generator 各会造成什么偏差。
- [ ] 能解释 recording backend 捕获的图与默认 Inductor 编译的差别，为什么不能用本章输出宣称加速。
- [ ] 能读懂 `export nodes` 与 `dropout args: (relu, 0.1, False)` 的含义，并设计数值对照证明导出正确。
- [ ] 能区分 `eval()`、`no_grad()`、`inference_mode()` 各自解决的问题，并给出一个它们被混用的排障案例。

## 延伸阅读

- **[PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703)** — Paszke et al., NeurIPS 2019
  - **读哪里**：Section 3（design principles）、4.1（模型就是 Python 程序）、5.1（C++ core）。
  - **能学到什么 / 关联**：解释为什么动态图 + 急切执行 + C++ 核心能同时成立；本章从 `grad_fn` 到 `torch.compile` 的分工，正是这套设计的延伸。
  - **前提**：完成 Ch 01–09；能读懂系统论文的架构图。

- **[PyTorch Internals](https://blog.ezyang.com/2019/05/pytorch-internals/)** — Edward Yang（2019）
  - **读哪里**：Tensor/TensorImpl/Storage、dispatcher 与 `Variable` 相关段落。
  - **能学到什么 / 关联**：把 `stride`、`grad_fn`、`_ops` 的对象图补齐；读完再回看本章的 `state_dict` keys 与 `dispatch_dump`，能理解「Python wrapper 之下还有一层」。
  - **前提**：读过 Ch 01–03；对 C++ 对象模型有基本概念。

- **[PyTorch 2.16 Documentation](https://docs.pytorch.org/docs/2.16/index.html)**
  - **读哪里**：Autograd mechanics、Serialization、torch.export、`torch.compile` 与 Data 的官方页面，用于复核本章结论。
  - **能学到什么 / 关联**：当本机输出与文档表述不一致时，先确认版本（2.16）与页面；它是查 API 语义和跨版本差异的索引。
  - **前提**：已经跑过 Ch 00 的环境探测；能区分 stable 文档与 2.16 固定版本。

- **[Autograd mechanics — PyTorch 2.16 notes](https://docs.pytorch.org/docs/2.16/notes/autograd.html)**
  - **读哪里**：`How autograd encodes the history`、`In-place operations on Variables`、`Inference mode` 小节。
  - **能学到什么 / 关联**：补足本章没有展开的版本计数、in-place 检查与 `inference_mode` 的实现取舍；排查 `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation` 时必读。
  - **前提**：读过 Ch 08–11；知道 `grad_fn` 与 `requires_grad` 的含义。

- **[`torch.export` — PyTorch 2.16 user guide](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/export.html)**
  - **读哪里**：`ExportedProgram` 的输入/输出约束、动态 shape、数据相关控制流限制，以及保存/加载流程。
  - **能学到什么 / 关联**：解释本章 `export nodes` 为什么是 ATen 级、参数为什么成为 placeholder，以及导出到部署运行时前还要处理哪些约束（Ch 27）。
  - **前提**：完成 Ch 22 与本章第 5 节；能读懂 FX 图节点。

- **[`torch.optim.lr_scheduler.StepLR` — PyTorch 2.16 docs](https://docs.pytorch.org/docs/2.16/generated/torch.optim.lr_scheduler.StepLR.html)**
  - **读哪里**：`step_size`、`gamma`、`step()` 的调用时机与 `state_dict()` 示例。
  - **能学到什么 / 关联**：确认本章为何把 `scheduler.step()` 放在 epoch 末尾，以及为什么恢复训练要保存 scheduler 状态；避免每 batch/每 epoch 混用导致 lr 曲线错误（Ch 17/18）。
  - **前提**：读过 Ch 16/17 的 optimizer 与 scheduler 小节。

下一站是 Final Project：把本章每个边界换成可配置、可验收的 mini 训练-编译-导出系统，并加上自定义算子、AMP、checkpoint/resume 与可选 DDP。

→ [Final Project：端到端 mini 训练-编译-导出系统](./final-project-pytorch-pipeline.md)
