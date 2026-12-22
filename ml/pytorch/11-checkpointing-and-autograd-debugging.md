# Ch 11 — 激活重算与 autograd 调试

> **目标**：理解 `torch.utils.checkpoint` 如何用重算换内存、reentrant 与 non-reentrant 两种实现的差别；能用 `saved_tensors_hooks` 量化 saved tensor 数量，用 `set_detect_anomaly` 与 `grad_fn` 遍历定位反向传播错误。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。本章实验全在 CPU 上实测；涉及 CUDA 的内存/stream 细节标 `guided`。

## 为什么需要这个？

训练时的内存大头通常不是参数，而是为反向传播保存的中间激活（activations）。每层前向算出的中间结果要留到反向才能算梯度，层数一多，保存量线性增长。激活重算（activation checkpointing，也叫 gradient checkpointing）砍掉这份保存：前向只保留分段边界，反向需要某个中间结果时把那段前向再跑一遍。代价是额外计算，换来更低的激活内存；入口是 `torch.utils.checkpoint.checkpoint`。

先澄清一个跨课程的命名冲突：本章的 checkpoint 是**激活重算**；[Ch 18](./18-checkpointing-reproducibility-and-diagnostics.md) 的 checkpoint 是把模型、优化器、RNG 状态写到磁盘的**训练状态存档**。两者解决不同问题，中文里都叫「checkpoint」，读文档要看上下文。

第二个问题：autograd 出错时，报错位置在反向，根因往往在前向。一个 `NaN` 梯度、一个被 in-place 改掉的张量、一段随机掩码不一致，报错栈都指向 `loss.backward()`。调试它们需要看见反向图（`grad_fn` 链）和引擎异常模式（`set_detect_anomaly`）。前置概念见 [Ch 08](./08-dynamic-graph-and-backprop.md)、[Ch 09](./09-autograd-engine.md)、[Ch 10](./10-hooks-higher-order-and-function.md)。

## 先建立直觉

普通 eager 前向要把每层中间结果保存到反向：

```
eager:  x ──f1──► h1 ──f2──► h2 ──f3──► loss
                │保存        │保存
                ▼            ▼
反向：  dloss ──f3'──► dh2 ──f2'──► dh1 ──f1'──► dx
              需要 h2        需要 h1
```

checkpoint 把中间状态扔掉，只留分段输入：

```
checkpoint(f):  x ──f1──► h1 ──f2──► h2 ──f3──► loss
                │只留 x；h1、h2 不保存
反向需要 h1：  从 x 重跑 f1（必要时到 f2），重建 h1、h2，再算梯度
```

心智模型：**把「保存中间结果」换成「需要时重放」**。它和 memoization 相反——memoization 用内存省计算，checkpoint 用计算省内存。调试侧的心智图则是一张反向 DAG：`loss.grad_fn ──► grad_fn ──► ... ──► AccumulateGrad（叶子）`；每个节点知道 `name()` 与 `next_functions`（上游节点和输出槽位）。

## checkpoint 做了什么：数一下 saved tensor

`torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)` 可以拦截 autograd 保存的每个张量：`pack` 在保存时调用并返回持有对象，`unpack` 在反向取用时收到该对象并返回张量。在 `pack` 里记录 shape 并返回张量本身，就能不改模型数出前向保存了几个张量。

脚本 `ml/pytorch/code/11_01_checkpoint_saved_tensors.py`：

```python
"""Ch 11 experiment 1: activation checkpointing vs eager saved tensors and RNG."""

from __future__ import annotations

import copy

import torch
from torch.utils.checkpoint import checkpoint


def count_saved_tensors(fn):
    saved: list[tuple[tuple[int, ...], str]] = []

    def pack(t: torch.Tensor) -> torch.Tensor:
        saved.append((tuple(t.shape), str(t.dtype).replace("torch.", "")))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    return out, saved


def main() -> None:
    torch.manual_seed(0)
    block = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.GELU(),
        torch.nn.Dropout(p=0.25),
        torch.nn.Linear(32, 16),
    )
    block_ckpt = copy.deepcopy(block)
    x = torch.randn(32, 16, requires_grad=True)

    torch.manual_seed(1234)
    out_eager, saved_eager = count_saved_tensors(lambda: block(x))
    out_eager.sum().backward()
    grad_eager = x.grad.clone()
    x.grad = None

    torch.manual_seed(1234)
    out_ckpt, saved_ckpt = count_saved_tensors(
        lambda: checkpoint(block_ckpt, x, use_reentrant=False)
    )
    out_ckpt.sum().backward()
    grad_ckpt = x.grad.clone()
    x.grad = None

    print("eager saved:", len(saved_eager), [s for s, _ in saved_eager])
    print("ckpt  saved:", len(saved_ckpt), [s for s, _ in saved_ckpt])
    torch.testing.assert_close(out_eager.detach(), out_ckpt.detach())
    torch.testing.assert_close(grad_eager, grad_ckpt)
    print("assert_close(eager, ckpt): OK, grad max abs diff:",
          (grad_eager - grad_ckpt).abs().max().item())

    for use_reentrant in (False, True):
        for preserve in (True, False):
            x_try = x.detach().clone().requires_grad_(True)
            torch.manual_seed(1234)
            out_try = checkpoint(
                block_ckpt,
                x_try,
                use_reentrant=use_reentrant,
                preserve_rng_state=preserve,
            )
            out_try.sum().backward()
            print(
                f"use_reentrant={use_reentrant!s:5} preserve_rng_state={preserve!s:5} "
                f"forward_close={torch.allclose(out_eager.detach(), out_try.detach())} "
                f"grad_close={torch.allclose(grad_eager, x_try.grad)}"
            )


if __name__ == "__main__":
    main()
```

运行：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/11_01_checkpoint_saved_tensors.py
```

本机实测输出：

```text
eager saved: 6 [(32, 16), (16, 32), (32, 32), (32, 32), (32, 32), (32, 16)]
ckpt  saved: 1 [(32, 16)]
assert_close(eager, ckpt): OK, grad max abs diff: 0.0
use_reentrant=False preserve_rng_state=True  forward_close=True grad_close=True
use_reentrant=False preserve_rng_state=False forward_close=True grad_close=False
use_reentrant=True  preserve_rng_state=True  forward_close=True grad_close=True
use_reentrant=True  preserve_rng_state=False forward_close=True grad_close=False
```

读这份输出：

- **6 → 1**：eager 保存 6 个张量（两层 `Linear` 的输入与权重转置、`GELU` 输入、`Dropout` mask 等，shape 见输出），checkpoint 后用户侧 hook 只看到 1 个——边界输入 `x`（shape `(32, 16)`）。中间激活被 checkpoint 自己的内部 hook 截走，不再长期持有。
- **`assert_close(eager, ckpt): OK, grad max abs diff: 0.0`**：`torch.testing.assert_close` 对前向输出和梯度都通过；最大绝对差 0.0，说明重算路径与 eager 数值上完全一致，不是勉强落在容差内。
- **RNG 四行**：`Dropout` 在重算时会重新采样。如果 RNG 状态没恢复，前向输出一样（第一次前向已生成 mask），但反向用的 mask 不同，梯度就对不上：`preserve_rng_state=False` 时 `forward_close=True, grad_close=False`；默认 `True` 时两边都 `True`。reentrant / non-reentrant 结论一致。

示例尺寸说明：batch 32、输入 16 维、隐藏 32 维只是让 6 个 saved tensor 的 shape 差异可读、CPU 上跑得快，不代表具体模型；`p=0.25` 让 dropout 在统计上明显起作用。seed 0 用于权重与输入，seed 1234 用于 dropout mask；两段对比前都重设同一 seed，否则比较的是两次不同随机样本。

> saved tensor 的数量不等于内存字节数。`saved_tensors_hooks` 只数「被 autograd 保存的张量个数」，输出张量、参数本身、Python 侧持有物都不在里面；大张量和小张量各算 1。它适合做重算前后保存量的相对比较，不适合当内存 profiler（Ch 19/29 用 `torch.profiler` 与内存统计）。

## 底层机制：reentrant 与 non-reentrant 两种实现

`torch.utils.checkpoint.checkpoint` 在 2.16 的签名是 `(function=None, *args, use_reentrant: bool | None = None, preserve_rng_state: bool = True, context_fn=noop_context_fn, determinism_check='default', debug: bool = False, early_stop: bool = True, respect_saved_tensors_hooks: bool | None = None, **kwargs)`。关键在 `use_reentrant`，它选的是两套完全不同的实现。

### 路径 A：reentrant（`use_reentrant=True`，旧实现）

`torch/utils/checkpoint.py` 里的 `CheckpointFunction(torch.autograd.Function)`：

```
forward：  在 torch.no_grad() 下跑 run_function(*args)，只 ctx.save_for_backward(输入)
           （preserve_rng_state 时再存 CPU RNG state）
backward： 恢复 RNG → detach 输入并重设 requires_grad → torch.enable_grad() 下重跑 run_function
           → 对输出调用 torch.autograd.backward(...)，取出输入梯度返回
```

前向在 `no_grad` 下跑，所以这一段的输出 `grad_fn` 是 `<CheckpointFunctionBackward>`，整个 segment 在反向里由这个 Function 的 `backward` 统一调度。反向是「在原 backward 执行期间再次进入 autograd 引擎」，所以叫 reentrant。限制随之而来（官方文档 + 实测）：反向重入期间不允许 `autograd.grad` 或带 `inputs=` 的 `.backward()`；前向里的 `detach()` 或 grad 操作会破坏「所有输出都 require grad」的假设；嵌套结构（list/dict）里的张量不参与；至少一个输入/输出要有 `requires_grad=True`。

### 路径 B：non-reentrant（`use_reentrant=False`，推荐）

它不用 `autograd.Function`，而是安装内部的 `saved_tensors_hooks`：

```
forward：  正常跑 run_function，autograd 图照常构建；pack_hook 把每个 saved tensor 换成轻量 holder
backward： 引擎取 saved tensor 时触发 unpack_hook → 从边界输入重跑 run_function（enable_grad）
           → 重算 hook 把需要的张量记进 frame.recomputed
           → 全部所需张量重算完后 early_stop 抛内部异常停止重算 → 返回张量给引擎
```

不需要重入 autograd，因此支持 `torch.autograd.grad`、前向里嵌套 grad、嵌套容器、关键字参数；重算默认 `early_stop=True`，拿到所需张量后提前停。对应内部类在 `torch/utils/checkpoint.py`：`_CheckpointFrame`、`_checkpoint_hook`、`_recomputation_hook`。

2.16 的关键事实：`use_reentrant` 默认值是 `None`，此时仍按 reentrant 走，但会发 `UserWarning`：

```text
torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly. In a future release, calling checkpoint without use_reentrant will raise an exception. use_reentrant=False is recommended, but if you need to preserve the current default behavior, you can pass use_reentrant=True.
```

所以新代码一律显式写 `use_reentrant=False`。

## 限制、边界与 checkpoint_sequential

下面这段独立脚本对比 reentrant 与 non-reentrant 在 `autograd.grad` 和 `detach()` 上的行为（完整脚本见 `ml/pytorch/code/11_02_checkpoint_limits_and_sequential.py`）：

```python
import torch
from torch.utils.checkpoint import checkpoint

torch.manual_seed(0)
x = torch.randn(4, requires_grad=True)


def block(t):
    return (t * t).sum()


# reentrant cannot use autograd.grad / backward(inputs=...)
try:
    y = checkpoint(block, x, use_reentrant=True)
    torch.autograd.grad(y, x)
except RuntimeError as exc:
    print("reentrant grad error:", type(exc).__name__)
    print(" ", str(exc))

# non-reentrant supports autograd.grad
y = checkpoint(block, x, use_reentrant=False)
(g,) = torch.autograd.grad(y, x)
print("non-reentrant grad ok:", torch.allclose(g, 2 * x))

# reentrant runs forward under no_grad; detach() inside gives an output with no grad
try:
    y = checkpoint(lambda t: t.detach() * 2, x, use_reentrant=True)
    y.sum().backward()
except RuntimeError as exc:
    print("reentrant detach error:", type(exc).__name__, str(exc))
```

实测输出：

```text
reentrant grad error: RuntimeError
  When use_reentrant=True, torch.utils.checkpoint is incompatible with .grad() or passing an `inputs` parameter to .backward(). To resolve this error, you can either set use_reentrant=False, or call .backward() without passing the `inputs` argument.
non-reentrant grad ok: True
reentrant detach error: RuntimeError none of output has requires_grad=True, this checkpoint() is not necessary
```

- `use_reentrant=True` 下 `torch.autograd.grad(y, x)` 直接抛 `RuntimeError`，消息明确建议改 `use_reentrant=False` 或不带 `inputs` 的 `.backward()`。
- `use_reentrant=False` 下 `autograd.grad` 正常；输出的 `grad_fn` 是真实算子（这里是 `SumBackward0`），不是 `CheckpointFunctionBackward`。
- reentrant 的 forward 在 `no_grad` 下执行，`t.detach() * 2` 没有任何输出 require grad，所以抛 `none of output has requires_grad=True, this checkpoint() is not necessary`。确实要在 segment 内 detach，就放到 checkpoint 外面。
- 若 reentrant 的输入全部 `requires_grad=False`，会得到 `None of the inputs have requires_grad=True. Gradients will be None` 警告，同时分段不产生梯度。

`checkpoint_sequential` 把一组层按 `segments` 切成块，对除了最后一块之外的每个块做 checkpoint：

```python
import torch
from torch.utils.checkpoint import checkpoint_sequential

torch.manual_seed(0)
layers = [torch.nn.Linear(8, 8) for _ in range(6)]
x = torch.randn(4, 8, requires_grad=True)

ref = x
for layer in layers:
    ref = layer(ref)
ref.sum().backward()
g_ref = x.grad.clone()

x.grad = None
out = checkpoint_sequential(layers, segments=3, input=x, use_reentrant=False)
out.sum().backward()
print("out_close:", torch.allclose(out.detach(), ref.detach()))
print("grad_close:", torch.allclose(x.grad, g_ref))
```

实测输出：

```text
out_close: True
grad_close: True
```

6 个 `nn.Linear`、`segments=3` → 前两块被 checkpoint（每块 2 层），最后一块直接跑（源码行为：最后一段不 checkpoint）。输出和梯度与逐层 eager 完全一致。限制和 `nn.Sequential` 一样：输入与中间输出只支持单个 Tensor。`segments` 大于层数时 `len(functions) // segments` 变成 0，循环步长为 0，会抛 `ValueError: range() arg 3 must not be zero`（实测）；别把 block 数切得比层数还多。

## autograd 调试：detect_anomaly 与图遍历

反向错误难在定位。`torch.autograd.set_detect_anomaly(True)` 打开异常模式，做两件事：反向某节点算出 `NaN` 时立即抛 `RuntimeError`（`check_nan=True` 默认值）；若打开异常模式时前向也发生在该上下文中，报错附带「造成这个 backward 节点的 forward 调用栈」。

脚本 `ml/pytorch/code/11_03_detect_anomaly_and_graph_walk.py`：

```python
"""Ch 11 experiment 3: anomaly detection errors and grad_fn graph walk."""

from __future__ import annotations

import warnings
from collections import deque

import torch


def describe_graph(root: torch.autograd.graph.Node) -> None:
    queue = deque([(root, 0)])
    seen = {id(root)}
    while queue:
        node, depth = queue.popleft()
        print("  " * depth + f"- {node.name()}")
        for child, _ in node.next_functions:
            if child is not None and id(child) not in seen:
                seen.add(id(child))
                queue.append((child, depth + 1))


def print_caught(label: str, caught, exc: RuntimeError) -> None:
    print(f"{label}: {type(exc).__name__}")
    print("  message:", str(exc).splitlines()[0])
    if caught:
        lines = str(caught[0].message).splitlines()
        print("  warning:", lines[0])
        file_lines = [ln.strip() for ln in lines if ln.strip().startswith("File ")]
        if file_lines:
            print("  forward:", file_lines[-1].rsplit("/", 1)[-1])


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, requires_grad=True)
    h = (x @ x.T).relu()
    y = h.exp().sum()
    print("root:", y.grad_fn.name())
    describe_graph(y.grad_fn)

    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch.autograd.set_detect_anomaly(True):
                a = torch.tensor([1.0, 2.0], requires_grad=True)
                scale = torch.tensor([float("nan"), 1.0])
                loss = (a * scale).sum()
                loss.backward()
    except RuntimeError as exc:
        print_caught("nan", caught, exc)

    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch.autograd.set_detect_anomaly(True):
                b = torch.randn(2, 3, requires_grad=True)
                t = b * 2
                c = torch.sin(t)
                t.add_(1)
                c.sum().backward()
    except RuntimeError as exc:
        print_caught("inplace", caught, exc)


if __name__ == "__main__":
    main()
```

实测输出：

```text
root: SumBackward0
- SumBackward0
  - ExpBackward0
    - ReluBackward0
      - MmBackward0
        - torch::autograd::AccumulateGrad
        - PermuteBackward0
nan: RuntimeError
  message: Function 'MulBackward0' returned nan values in its 0th output.
  warning: Error detected in MulBackward0. Traceback of forward call that caused the error:
  forward: 11_03_detect_anomaly_and_graph_walk.py", line 49, in main
inplace: RuntimeError
  message: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2, 3]], which is output 0 of Add, is at version 1; expected version 0 instead. Hint: the backtrace further above shows the operation that failed to compute its gradient. The variable in question was changed in there or anywhere later. Good luck!
  warning: Error detected in SinBackward0. Traceback of forward call that caused the error:
  forward: 11_03_detect_anomaly_and_graph_walk.py", line 61, in main
```

逐段读：

- **图遍历**：`y.grad_fn` 是反向 DAG 的根（`SumBackward0`）。`node.next_functions` 每项是 `(Node | None, output_nr)`，BFS 就能打印形状。`MmBackward0` 下面是 `PermuteBackward0`（`x @ x.T` 的转置是 permute）与 `torch::autograd::AccumulateGrad`（叶子累加点）。想定位「这个 `grad_fn` 是谁造的」，从根往叶子走或给节点 `register_hook`（Ch 10）。
- **NaN**：`MulBackward0` 返回 NaN，`RuntimeError: Function 'MulBackward0' returned nan values in its 0th output.`。同样的代码不在异常模式里跑，反向会静默把 NaN 写进 `.grad`，直到后面某层才爆。
- **in-place**：`t = b * 2; c = torch.sin(t); t.add_(1)` 改了 `sin` 反向需要的 `t`。报错说 `which is output 0 of Add, is at version 1; expected version 0 instead`——张量有 version counter，反向保存时记下版本号，取用时发现变了就报错。这比「梯度数值悄悄错了」强，但 `.data` 等写法可能绕开检查（Ch 08）。
- 脚本用 `warnings.catch_warnings` 抓了包含 `Traceback of forward call that caused the error` 的 `UserWarning`，并打印前向代码位置：`line 49` 对应 `loss = (a * scale).sum()`，`line 61` 对应 `c = torch.sin(t)`（它把 `t` 保存给反向）。

代价：异常模式要在每个 backward 节点保留/检查元数据，官方文档明确说只在调试时开。复现问题时临时包一层 `with torch.autograd.set_detect_anomaly(True):`；作为函数调用会全局生效，直到 `set_detect_anomaly(False)`（`torch/autograd/anomaly_mode.py` 的 `__init__` 直接改全局开关）。

## 对比与取舍

| 方案 | 内存（激活） | 计算 | 限制/适用 |
|---|---|---|---|
| 不 checkpoint（eager） | 全部中间激活留到反向 | 1 次前向 + 1 次反向 | 默认；显存够时最省时间 |
| `checkpoint(use_reentrant=False)` | 只留分段边界 + 重算期间的临时量 | 反向多跑 1 次分段前向 | 推荐；支持 `autograd.grad`、嵌套结构、kwargs |
| `checkpoint(use_reentrant=True)` | 同上 | 同上，整段重算 | 旧接口；不能 `autograd.grad`，前向不能有 grad 操作 |
| `checkpoint_sequential` | 除最后一段外都 checkpoint | 多段重算 | `nn.Sequential` 形状的单输入模型 |
| selective checkpointing | 由策略决定哪些算子保存/重算 | 只重算被标记的算子 | 需要 `context_fn`；策略写错会多存或少存 |
| 不做重算，改小 batch / 梯度累积 | 激活与 batch 成正比 | 多步前向反向 | 不改图，但改变训练动力学（Ch 17） |

## 踩雷集锦

1. **「forward 数值一样，梯度就一样」→ dropout + `preserve_rng_state=False` 时梯度错**：实测 `forward_close=True` 但 `grad_close=False`。重算时随机数状态已往前走，重采样出不同 mask。checkpoint 里有随机算子（`Dropout`、数据增广）时保持默认 `preserve_rng_state=True`，或把随机决策放到 checkpoint 外面。
2. **「用 checkpoint 就能用 autograd.grad」→ reentrant 下直接报错**：`use_reentrant=True` 抛 `incompatible with .grad() or passing an inputs parameter`。不是 bug，是重入引擎的设计限制；显式写 `use_reentrant=False`。
3. **「打开 anomaly detection 对训练没影响」→ 它是重型调试工具**：它在每个 backward 节点加检查和元数据，官方文档建议只在调试时开。它也不自动修 bug：抓到的是 `NaN`/in-place 等引擎可检测的问题，RNG 不一致这类数值错误仍需自己对照。
4. **「checkpoint 让前向峰值也变低」→ 收益在保存时长，不是前向瞬时峰值**：分段内部在 forward 期间仍会生成中间张量；把整个模型包成一个 checkpoint，前向峰值几乎没变，甚至因反向重算的临时张量出现新峰值。分段越细，长期持有的激活越少，重算开销越高。
5. **「多次 backward 没关系」→ checkpoint 每次 backward 都可能重算**：`retain_graph=True` 或重复 `backward()` 会在每次反向重新触发重算（时间成本翻倍），reentrant 还与 `retain_graph` 组合出更多限制。只对需要多次反向的图用 checkpoint，先量清楚内存/时间取舍。

## 进阶：再往深一层

### Selective activation checkpointing（SAC）

全都重算太贵时，可以按算子策略决定「哪些保存、哪些重算」。2.16 提供 `create_selective_checkpoint_contexts(policy_fn)` 作为 `context_fn` 传给 `checkpoint`。`CheckpointPolicy` 枚举（实测 `list(CheckpointPolicy.__members__)`）：

```text
['MUST_SAVE', 'PREFER_SAVE', 'MUST_RECOMPUTE', 'PREFER_RECOMPUTE', 'MUST_CPU_OFFLOAD', 'PREFER_CPU_OFFLOAD']
```

下面是最小示例（完整脚本 `ml/pytorch/code/11_04_selective_checkpoint.py`）：策略是「`aten::mm` 保存，其余尽量重算」。

```python
import torch
from torch.utils.checkpoint import (
    CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts,
)

SAVE_OPS = {torch.ops.aten.mm.default}

def policy(ctx, op, *args, **kwargs):
    return CheckpointPolicy.MUST_SAVE if op in SAVE_OPS else CheckpointPolicy.PREFER_RECOMPUTE

def block(x, w):
    return torch.nn.functional.gelu(x @ w).relu()

torch.manual_seed(0)
x = torch.randn(8, 16, requires_grad=True)
w = torch.randn(16, 16, requires_grad=True)
ref = block(x, w)
ref.sum().backward()
gx, gw = x.grad.clone(), w.grad.clone()
x.grad = None
w.grad = None
out = checkpoint(block, x, w, use_reentrant=False,
                 context_fn=lambda: create_selective_checkpoint_contexts(policy))
out.sum().backward()
print("out allclose:", torch.allclose(ref.detach(), out.detach()))
print("grad x allclose:", torch.allclose(gx, x.grad))
print("grad w allclose:", torch.allclose(gw, w.grad))
```

实测输出：

```text
out allclose: True
grad x allclose: True
grad w allclose: True
```

`out`、`grad x`、`grad w` 都与 eager 一致。策略函数拿到 `(ctx, op, *args, **kwargs)`，按 `op`（`torch.ops.aten.*`）返回策略；`MUST_*` 是硬约束，`PREFER_*` 给重算器/编译器留余地。`MUST_CPU_OFFLOAD` 是给 GPU→CPU offload 用的（`guided`：本机无 GPU，未实测；官方博客有完整示例）。2.16 的一个实际坑：SAC 与用户自己的 `saved_tensors_hooks` 同时使用时，默认 `respect_saved_tensors_hooks=None` 会直接报 `RuntimeError` 要求显式选择 `True/False`（本机实测，相关讨论见源码提示的 issue #191236）。

### 源码入口（GitHub `v2.16.0` 核对过路径）

- `torch/utils/checkpoint.py`：`CheckpointFunction`（reentrant）、`_CheckpointFrame`、`_checkpoint_hook`、`_recomputation_hook`、`_checkpoint_without_reentrant_generator_impl`；文件顶部长注释解释 non-reentrant 的规则（持有者、early stop、recomputed 张量生命周期）。注释还给嵌套 checkpoint 两条规则：内部 checkpoint 的 saved tensor 由最内层管理、对外层隐藏；内部 checkpoint 的输入视为父 checkpoint 保存的张量。
- `torch/autograd/anomaly_mode.py` 与 `torch/csrc/autograd/python_anomaly_mode.cpp`：`detect_anomaly`/`set_detect_anomaly` 与异常检查、`Traceback of forward call...` 警告。
- `torch/csrc/autograd/engine.cpp`、`torch/csrc/autograd/saved_variable.cpp`：反向引擎与 saved tensor 的底层实现（Ch 09/29）。

## 动手练习

1. 修改 `11_01`：把 `block` 改成 4 层 `Linear + ReLU`（无 dropout），对比 eager 与 checkpoint 的 saved tensor 数量；再把 checkpoint 只包前两层，观察数量落在 6 与 2 之间的哪个值。
2. 修改 `11_01` 的 `preserve_rng_state` 组合，在 eager 时手动保存并恢复 RNG（`torch.get_rng_state` / `set_rng_state`），让 `preserve_rng_state=False` 的梯度也恢复一致。
3. 写一个 5 层 `nn.Sequential`，用 `checkpoint_sequential(..., segments=2)` 和 `segments=5` 各跑一次，比较输出、梯度以及（若装了 profiler）节省的保存张量数量。
4. 在 `11_03` 的 `describe_graph` 上加 `register_hook`，打印每个节点 incoming 梯度的范数；对比 `relu` 负半轴让哪些节点梯度为 0。再把 `t.add_(1)` 改到 `sin` 之前，观察 version counter 错误消失。

## 本章重点整理

- 激活重算用「重算」换「不长期保存中间激活」：`torch.utils.checkpoint.checkpoint`；不要和 Ch 18 的训练状态 checkpoint 混淆。
- 2.16 中 `use_reentrant` 默认是 `None`（实际走 reentrant 并警告）；新代码显式用 `use_reentrant=False`，除非有历史兼容理由。
- reentrant 用 `autograd.Function` + `no_grad` 前向 + 反向重跑；non-reentrant 用内部 `saved_tensors_hooks` + 重算 frame + early stop，支持 `autograd.grad`、前向内 grad、嵌套结构。
- checkpoint 段内有随机算子时需要 RNG 恢复（`preserve_rng_state=True` 默认），否则前向一致、梯度不一致。
- `saved_tensors_hooks` 量化「保存了几个张量」，不是字节级内存 profiler；`set_detect_anomaly(True)` 抓 `NaN` 与 in-place 版本错误，只在调试时开。
- 图遍历从 `loss.grad_fn` 用 `next_functions` BFS；`AccumulateGrad` 是叶子累加点。

## 自我检核

- [ ] 不看笔记，能画出 eager 与 checkpoint 前向/反向各保存什么、重算什么。
- [ ] 能解释 reentrant 为什么不能用于 `autograd.grad`，以及 non-reentrant 用 `saved_tensors_hooks` 的实现思路。
- [ ] 能说出 `preserve_rng_state=False` 时「前向一致、梯度不一致」的原因，并给出两种修复。
- [ ] 能解释 `set_detect_anomaly` 输出的两段信息（`RuntimeError` 与 forward traceback warning）分别从哪来。
- [ ] 知道 `checkpoint_sequential` 哪一段不 checkpoint、`segments` 的边界行为，并判断你的模型该不该用 SAC。

## 延伸阅读

- **[torch.utils.checkpoint 官方文档](https://pytorch.org/docs/2.16/utils/checkpoint.html)**
  - **读哪里**：开头「Checkpoint a model or part of the model」的 note（reentrant vs non-reentrant 列表）、`checkpoint` 的 Args（`preserve_rng_state` / `context_fn` / `early_stop` / `respect_saved_tensors_hooks`）；再看 `checkpoint_sequential`、`CheckpointPolicy`、`create_selective_checkpoint_contexts`。
  - **为什么读**：本章两种实现的直接来源，也是 2.16 参数默认值的权威定义。
- **[PyTorch Notes — Autograd mechanics](https://pytorch.org/docs/2.16/notes/autograd.html#saved-tensors-doc)**
  - **读哪里**：`Saved tensors`、`Hooks for saved tensors` / `Registering hooks for a saved tensor`、`In-place operations with autograd`、`In-place correctness checks`。
  - **为什么读**：解释 `saved_tensors_hooks` 契约、version counter 与 in-place 报错背后的模型，和 `11_01`、`11_03` 的实验对应。
- **[torch.autograd API：set_detect_anomaly 与 saved_tensors_hooks](https://pytorch.org/docs/2.16/autograd.html#torch.autograd.set_detect_anomaly)**
  - **读哪里**：`torch.autograd.set_detect_anomaly`、`torch.autograd.detect_anomaly` 与同页的 `torch.autograd.graph.saved_tensors_hooks`（anchor `#torch.autograd.graph.saved_tensors_hooks`）。
  - **为什么读**：`check_nan` 默认值、上下文/函数两种调用方式的差异、官方对调试开销的警告；`saved_tensors_hooks` 的 pack/unpack 返回值约定。
- **[Current and New Activation Checkpointing Techniques in PyTorch](https://pytorch.org/blog/activation-checkpointing-techniques/)**
  - **读哪里**：开头讲 `torch.utils.checkpoint` 的两种模式，再读 selective checkpointing / SAC 与 `CheckpointPolicy` 的例子；后面的 GPU/compile 场景本机无 GPU，只作了解。
  - **为什么读**：PyTorch 官方博客，把本章 `context_fn` 的用法和真实训练中的选择讲清楚了。
- **[Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)** — Chen, Xu, Zhang, Guestrin（arXiv 2016）
  - **核心贡献**：提出用重算把训练内存从 O(N) 降到 O(√N) 的 checkpoint 策略，是 activation checkpointing 的经典来源。
  - **读哪里**：第 3 节（algorithm / chain fragmentation），跳过实验细节；第 1 节对比「保存全部激活」的基线。
  - **为什么读**：理解「为什么 checkpoint 要分段而不是整模型」以及重算次数的权衡，对应本章 `checkpoint_sequential` 的 segments。

下一步进入 Part 3：有了反向传播和调试手段，开始搭 `nn.Module` 的模块树、参数与 hooks。

→ [Ch 12 nn.Module 体系：Parameter、Buffer、模块树与 hooks](./12-nn-module-system.md)
