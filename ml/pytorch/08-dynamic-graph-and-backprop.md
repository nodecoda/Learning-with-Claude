# Ch 08 — 动态计算图与反向传播

> **目标**：理解 eager 模式下前向如何即时记录计算图，`grad_fn`、`next_functions` 与叶子张量分别代表什么，VJP 如何把输出梯度传回输入，以及 `.grad` 累积、`autograd.grad`、`retain_grad`、`no_grad`、`detach` 的边界行为。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，15 GiB RAM，无 GPU。本章输出均为本机实测；涉及引擎调度、线程与 `retain_graph` 的机制在 [Ch 09](./09-autograd-engine.md) 展开。

## 为什么需要这个？

在 PyTorch 出现之前，主流深度学习框架常采用「先定义静态图，再启动会话执行」的流程：先声明节点与边，再反复 `run`。静态图便于做全局优化，但调试困难，Python 的 `if`、循环、容器操作和动态 shape 都需要额外机制接入；出错时也很难沿着普通 Python 调用栈定位。

PyTorch 选择定义即运行（define-by-run）的急切执行（eager execution）：Python 程序本身就是模型。每执行一个可微算子，运行时就在当前输出张量上挂一个反向节点，记录它依赖了谁、反向时需要哪些保存值。前向结束，反向图也已经建好；反向从标量 loss 出发，沿边把梯度传回叶子张量。

这不意味着「PyTorch 没有图」。它没有在运行前固定一张静态图，但运行过程中仍维护一张有向无环图（DAG）。这张图不是给编译器预先优化用的，它首先服务于自动微分（automatic differentiation）。理解这张运行时图的形状，后面才能解释：

- 为什么 `x.grad` 在 `backward()` 前是 `None`，而不是自动变成零张量；
- 为什么中间结果默认没有 `.grad`，需要 `retain_grad()`；
- 为什么对同一个叶子连续 `backward()` 会累加；
- 为什么 `.detach()`、`.data`、`no_grad`、`.item()` 看似都能「停止梯度」，实际语义并不相同。

## 先建立直觉

把一次前向想成在纸上画一张带方向的流水线：

```
前向数据流：

  x (leaf) ──┐
             ├── @ W1 ──► h ──┐
  W1, b1 ────┘               ├── @ W2 ──► out ── sum ──► loss (标量)
  W2 ────────────────────────┘

反向依赖边（loss 沿 grad_fn 往回看）：

  loss
   └─ SumBackward0
       └─ MmBackward0
           └─ AddBackward0
               ├─ MmBackward0 ──► AccumulateGrad(W1)
               └─ AccumulateGrad(b1)
           └─ AccumulateGrad(W2)
```

这里有两张视角不同的图：前向描述数据从输入流向输出，反向描述梯度从输出流向输入。每个带 `grad_fn` 的张量在 Python 侧暴露自己的反向节点，节点通过 `next_functions` 指向它的输入节点。叶子张量的 `grad_fn` 是 `None`，反向图的末端会创建 `AccumulateGrad` 节点，把传回来的梯度写到叶子的 `.grad`。

需要先记住一个边界：反向传播计算的是**向量-雅可比积**（vector-Jacobian product, VJP）。若输出 `y` 非标量，调用方必须提供与 `y` 同形的梯度向量 `v`；运行时算的是 `v^T J`，不是凭空构造一个完整雅可比矩阵。标量输出只是 `v` 退化成 1 的特例。

## 前向记录什么：`grad_fn`、`next_functions` 与叶子

先看最小可跑例子。以下片段和仓库中的 [`code/08_01_dynamic_graph.py`](./code/08_01_dynamic_graph.py) 使用同一组数值：

```python
import torch

x = torch.tensor([[1.0, 2.0]])
w1 = torch.tensor([[0.5, -1.0], [2.0, 0.5]], requires_grad=True)
b1 = torch.tensor([0.1, -0.2], requires_grad=True)
w2 = torch.tensor([[1.5], [-0.5]], requires_grad=True)

h = x @ w1 + b1
loss = (h @ w2).sum()
print(loss.item(), type(loss.grad_fn).__name__)
print([(type(fn).__name__ if fn else None, nr) for fn, nr in loss.grad_fn.next_functions])
loss.backward()
print(w1.grad.tolist(), b1.grad.tolist(), w2.grad.tolist())
```

本机实测输出：

```text
6.999999523162842 SumBackward0
[('MmBackward0', 0)]
[[1.5, -0.5], [3.0, -1.0]] [1.5, -0.5] [[4.599999904632568], [-0.20000000298023224]]
```

先核对前向数值：`h = x @ w1 + b1 = [4.6, -0.2]`，`out = h @ w2 = [[7.0]]`，`loss = 7.0`（浮点运算显示为近似值）。再看反向：

- `loss.grad_fn` 是 `SumBackward0`；它的 `next_functions` 是 `(MmBackward0, 0)`，`0` 表示这是前驱节点的第 0 个输入。
- `loss.backward()` 后，`w1.grad`、`b1.grad`、`w2.grad` 被写入，而中间张量 `h` 的属性仍是 `grad_fn=AddBackward0`、`is_leaf=False`，默认没有 `.grad`。
- 叶子张量（leaf tensor）指不是由带 `grad_fn` 的操作产生的张量：`x` 不需要梯度，所以它是叶子但不是可微叶子；`w1`、`b1`、`w2` 由用户创建且 `requires_grad=True`，是可微叶子。

手算与输出一致。对 `L = sum((x W1 + b1) W2)`：

```
dL/dW2 = h^T * 1            = [[4.6], [-0.2]]
dL/dh  = W2^T               = [1.5, -0.5]
dL/db1 = dL/dh              = [1.5, -0.5]
dL/dW1 = x^T @ dL/dh        = [[1.5, -0.5], [3.0, -1.0]]
```

`next_functions` 的返回项是 `(Node, input_nr)` 元组，不是张量列表。`Node` 是 C++ 侧的反向节点，Python 将它的类型名暴露成 `AddBackward0`、`MmBackward0` 这样的字符串。源码上，前向算子在需要建立梯度边时调用 `create_gradient_edge`，把张量的 `grad_fn` 指向对应函数节点；`collect_next_edges` 负责把输入张量的反向边收集成 `next_edges`（`torch/csrc/autograd/function.h:53`、`:71`）。节点自身通过 `next_edges()` 暴露后继边，见 `torch/csrc/autograd/node.h:130`、`:335`。

为什么中间张量默认不保存 `.grad`？因为训练通常只要参数的梯度；为每条中间边都分配 `.grad` 会增加内存。若确实要观察梯度在某一层的大小，在反向之前调用 `h.retain_grad()`。实测中，对未 `retain_grad()` 的 `h` 读取 `.grad` 会得到 `UserWarning`，值仍是 `None`；调用 `retain_grad()` 后，`h.grad` 才会有值。

### 哪些张量没有 `grad_fn`？

`grad_fn` 为 `None` 的原因不止一种，排查时先分清：

| 张量来源 | `requires_grad` | `grad_fn` | 说明 |
|---|---|---|---|
| `torch.tensor([1.0])` | `False` | `None` | 普通张量，不参与求导 |
| `torch.tensor([1.0], requires_grad=True)` | `True` | `None` | 可微叶子；反传后写 `.grad` |
| `x.detach()` | `False` | `None` | 共享存储的无梯度视图，自身是叶子 |
| `with torch.no_grad(): x * 2` | `False` | `None` | 上下文期间不建图 |
| `x * 2`（`x` 可微，grad mode 开） | `True` | `MulBackward0` | 非叶子，挂反向节点 |
| `x * 2`（`x` 可微，但结果经 `detach`） | `False` | `None` | 切掉与上游的历史 |

这张表解释了为什么「张量有 `requires_grad=True`」不等于「它有 `grad_fn`」：叶子是图上的起点，节点由算子生成；反过来，非叶子也不一定保留 `.grad`，因为梯度默认只往叶子累积。判断某段逻辑有没有被 autograd 记录，看结果的 `grad_fn` 和 `requires_grad` 比看输入更直接。

## VJP 语义：`backward()` 与 `autograd.grad`

下面片段覆盖非标量输出、`autograd.grad` 返回值、梯度累积与 `retain_grad`，完整脚本见 [`code/08_02_vjp_and_accumulation.py`](./code/08_02_vjp_and_accumulation.py)：

```python
import torch

x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x * x
(vjp,) = torch.autograd.grad(y, x, grad_outputs=torch.tensor([2.0, 3.0]))
print("vjp:", vjp.tolist(), "x.grad:", x.grad)

try:
    (x * 2.0).backward()
except RuntimeError as exc:
    print("non-scalar:", type(exc).__name__, str(exc))

leaf = torch.tensor([3.0], requires_grad=True)
for _ in range(2):
    (leaf * leaf).sum().backward()
    print("acc:", leaf.grad.tolist())
leaf.grad.zero_()
print("zero_:", leaf.grad.tolist())

h = torch.tensor([2.0], requires_grad=True) * 3.0
h.retain_grad()
(h * h).backward()
print("retained h:", h.grad.tolist())
```

本机实测输出：

```text
vjp: [4.0, 12.0] x.grad: None
non-scalar: RuntimeError grad can be implicitly created only for scalar outputs
acc: [6.0]
acc: [12.0]
zero_: [0.0]
retained h: [12.0]
```

逐行读：

1. `y = [1, 4]`，取 `v = [2, 3]`。VJP 结果是 `v * 2x = [4, 12]`，正好是 `y` 对 `x` 的雅可比乘 `v`。`torch.autograd.grad` 返回一个元组，元素的顺序与传入的 `inputs` 相同；它**不会**写回 `x.grad`，所以打印为 `None`。
2. 对非标量 `(x * 2.0)` 直接调用 `.backward()` 会报 `RuntimeError: grad can be implicitly created only for scalar outputs`。给出 `gradient=` 或先 `.sum()` 化成标量再反传；两者数学含义不同，前者允许你自定义上游梯度。
3. `.backward()` 默认把梯度**累加**到叶子 `.grad`。第一次 `leaf.grad=[6]`，第二次不清零则变成 `[12]`，而不是覆盖为 `[6]`。真实训练在每个优化步前调用 `optimizer.zero_grad()` 或手动 `p.grad = None`，原因就在这里。
4. `h.retain_grad()` 让非叶子节点 `h` 也保留 `.grad`；`h = x * 3` 且 `(h * h)` 对 `h` 的导数是 `2h = 12`。

### 梯度形状与广播反传

VJP 的输出形状必须与对应输入形状一致。前向发生广播时，反向节点要把多出来的维度求和回去。比如把形状 `(2,)` 的 `x` 加到形状 `(3, 2)` 的 `w` 上，`x` 被广播成三份：

```python
import torch

x = torch.tensor([1.0, 2.0], requires_grad=True)
w = torch.ones(3, 2, requires_grad=True)
y = (x + w).sum()
y.backward()
print("x.grad:", x.grad.tolist())
print("w.grad:", w.grad.tolist())
```

本机实测输出：

```text
x.grad: [3.0, 3.0]
w.grad: [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
```

`x` 的每个元素参与了三行加法，所以梯度是 3；`w` 的每个元素只参与一次，所以梯度是 1。这里不需要手写 `unbroadcast`，生成的 `AddBackward0` 已经根据输入形状做了归约。自定义 `autograd.Function` 时，这一步要由你的 `backward` 自己负责（Ch 10）。

`.backward()` 与 `torch.autograd.grad()` 的差异可以归纳为：

| 维度 | `tensor.backward()` | `torch.autograd.grad(outputs, inputs)` |
|---|---|---|
| 写入 `.grad` | 累积到叶子张量的 `.grad` | 不写入 `.grad`，直接返回梯度元组 |
| 返回 | `None`（主要副作用是写 `.grad`） | 与 `inputs` 对应的梯度元组 |
| 非标量输出 | 必须传 `gradient=` | 可用 `grad_outputs=` |
| 典型用途 | 训练循环反向传播 | 求导、梯度裁剪/检查、高阶导、只取部分梯度 |
| 图的释放 | 默认释放保存张量；`retain_graph=True` 保留 | 默认释放；`retain_graph=True` 保留（Ch 09） |

## `no_grad`、`detach` 与 `.data`：停止梯度不是同一件事

第二个边界是「停止记录」和「停止追踪版本」的差别。下面片段覆盖 `.detach()`、`.data`、`no_grad`、叶子 in-place 和 `.item()`，完整脚本见 [`code/08_03_detach_no_grad_pitfalls.py`](./code/08_03_detach_no_grad_pitfalls.py)：

```python
import torch

base = torch.tensor([1.0, 2.0], requires_grad=True)
out = base * base
d = base.detach()
print("detach shares:", d.data_ptr() == base.data_ptr(), d.requires_grad, d.is_leaf, base._version, d._version)
d.add_(1.0)
print("versions:", base._version, d._version)
try:
    out.sum().backward()
except RuntimeError as exc:
    print("detach mutation:", type(exc).__name__, str(exc).splitlines()[0])

x = torch.tensor([2.0], requires_grad=True)
y = x * x
print("forward:", y.item())
x.data.add_(1.0)
y.sum().backward()
print("data mutation: x=", x.tolist(), "version=", x._version, "grad=", x.grad.tolist())

with torch.no_grad():
    z = torch.tensor([5.0], requires_grad=True)
    out2 = z * z
print("no_grad:", out2.requires_grad, out2.grad_fn, "explicit leaf:", z.requires_grad, z.is_leaf)

leaf = torch.tensor([1.0], requires_grad=True)
try:
    leaf.add_(1.0)
except RuntimeError as exc:
    print("leaf in-place:", type(exc).__name__, str(exc))

value = (torch.tensor([2.0], requires_grad=True) * 2.0).item()
print("item:", type(value).__name__, value)
try:
    value.backward()
except AttributeError as exc:
    print("item backward:", type(exc).__name__, str(exc))
```

本机实测输出：

```text
detach shares: True False True 0 0
versions: 1 1
detach mutation: RuntimeError one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2]] is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True, check_nan=False).
forward: 4.0
data mutation: x= [3.0] version= 0 grad= [6.0]
no_grad: False None explicit leaf: True True
leaf in-place: RuntimeError a leaf Variable that requires grad is being used in an in-place operation.
item: float 4.0
item backward: AttributeError 'float' object has no attribute 'backward'
```

读法要抓住三处差异：

- **`detach()` 共享存储与版本计数**：`d.data_ptr() == base.data_ptr()` 为 `True`，`d.requires_grad` 为 `False`，且 `d` 本身是叶子。`d.add_(1.0)` 同时把 `base` 的内容改成 `[2, 3]`，版本号从 0 变成 1。因为前向 `out = base * base` 保存的 `base` 原本是版本 0，反向时会报版本不匹配错误。这与 [Ch 06](./06-memory-layout-views-and-contiguity.md) 的视图共享是同一件事在 autograd 层的延伸。
- **`.data` 绕过版本检查，产生静默错误**：`x.data.add_(1.0)` 同样修改共享存储，却**不**增加 `x._version`（仍为 0）。前向 `y = x^2` 在 `x=2` 时输出 4，正确的局部导数是 4；修改后反向却按共享存储中的 `x=3` 算出 `grad=6`，而且没有抛错。这个错误比 `detach()` 更危险，因为它不报警。**不要用 `.data` 改写参与 autograd 的张量**；需要无梯度视图时用 `.detach()`，需要临时无梯度计算时用 `with torch.no_grad():`。
- **`no_grad()` 关闭记录，不改变显式 `requires_grad` 属性**：在 `no_grad` 中执行的 `z * z` 得到 `requires_grad=False`、`grad_fn=None`；但显式 `torch.tensor(..., requires_grad=True)` 创建的 `z` 仍是 `requires_grad=True` 的叶子。`no_grad` 只是让算子在记录开关关闭时执行，不会把已存在的属性改成 `False`。`no_grad` 里直接对叶子做 `leaf.add_(1.0)` 也被允许，因为写操作不建立新图；但若旧图已保存该张量，版本号变化仍会在反传时报错（Ch 09 实测）。

最后，`.item()` 把单元素张量取出为 Python `float`/`int`。它只适合日志、打印和不需再反传的统计；对返回值调用 `.backward()` 会得到 `AttributeError`，因为 Python 标量没有 autograd 图。需要保留梯度路径时继续使用张量，或使用 `.detach()` 后再取标量。

## 底层机制：一条反向边如何被建立与消费

把 Python 表面和 C++ 运行时放在一起看：

```
前向执行 x @ W1 + b1：
  1. 输入张量的 requires_grad / grad mode 决定是否需要记录
  2. 算子执行时创建 Node（如 AddBackward0）
     - next_edges：指向上游 Node 或 AccumulateGrad
     - saved tensors：反向所需的中间值（如 x、W1）
  3. 输出 Tensor 的 grad_fn 指向该 Node
  4. 若输入是叶子，其边最终指向 AccumulateGrad

反向执行 loss.backward()：
  1. 引擎从 loss.grad_fn 出发，算出每个节点的依赖数
  2. 按依赖就绪顺序执行 Node::operator() -> apply()
  3. 节点读取上游梯度与 saved tensors，算 local VJP
  4. 把梯度写入下游输入边；叶子处由 AccumulateGrad 累加到 .grad
  5. 默认释放 saved tensors（除非 retain_graph=True）
```

本章只解释到「节点保存什么、VJP 如何写回」这一层；依赖计数、就绪队列、线程和 `retain_graph` 的完整调度在 [Ch 09](./09-autograd-engine.md)。这里先记住三条源码事实：

- C++ 侧 `Node` 的接口与 `apply`、`release_variables` 在 `torch/csrc/autograd/node.h:130`、`:588`、`:644`；Python 看到的 `grad_fn` 是它的包装。
- 叶子累积由 `AccumulateGrad` 完成；源码 `torch/csrc/autograd/functions/accumulate_grad.cpp:84-87` 明确把它的 `sequence_nr` 设为 `UINT64_MAX`，让它在反向末端执行（Ch 09 会看到实测值 `18446744073709551615`）。
- 反向图是一张 DAG，不是树。一个张量被多处使用时，会有多条边汇入同一个节点/`AccumulateGrad`，因此引擎必须按依赖计数调度，不能简单递归遍历。

## 对比与取舍

| 操作 | 是否建图 | 是否共享存储 | 版本计数 | 主要用途 / 陷阱 |
|---|---|---|---|---|
| 正常张量运算 | 是（`requires_grad` 且 grad mode 开） | 输出新建 | 递增 | 训练前向；中间张量默认无 `.grad` |
| `x.detach()` | 否，返回叶子视图 | 是 | 与 `x` 共享 | 取无梯度视图；改它会触发版本错误 |
| `x.data` | 否 | 是 | **不**共享更新 | 遗留接口；可静默破坏 saved tensor |
| `with torch.no_grad():` | 否 | 由具体 op 决定 | 由具体 op 决定 | 推理/评估/冻结参数；不清理已有图 |
| `.item()` | Python 标量 | 无 | 无 | 日志/控制流；返回值不能反传 |
| `torch.autograd.grad` | 默认不建高阶图 | 返回新张量 | — | 取指定输入梯度，不写 `.grad` |
| `retain_grad()` | 保留已有图上的梯度 | — | — | 观察非叶子梯度；会增加内存 |

**为什么不用 `.data` 代替 `detach()`？** `.data` 的历史作用是绕过 autograd 追踪；代价是同时绕过版本检查。PyTorch 2.x 中需要无梯度视图时，`.detach()` 会保留共享版本计数，使 in-place 改动在反传时暴露出来；需要临时关闭记录时，上下文管理器 `torch.no_grad()` 的意图也更清楚。

**为什么默认 `.backward()` 是累加而不是覆盖？** 一个参数可能在一个 batch 或多个 micro-batch 中被多次使用；梯度按微积分链式法则相加。优化器步进前统一清零是训练循环的责任，不是引擎替用户猜测何时清零。

## 踩雷集锦

1. **忘记清零梯度**：错误直觉是「第二次 `backward()` 会覆盖旧梯度」。实测对同一叶子连续两次反传，`leaf.grad` 从 `[6.0]` 变成 `[12.0]`。正确认识：`.backward()` 把新梯度加到 `.grad`；每个优化步前要 `zero_grad()` 或设 `.grad = None`。
2. **把 `no_grad` 当成 `detach`**：错误直觉是「`with torch.no_grad()` 会把已存在的张量变成 `requires_grad=False`」。实测在 `no_grad` 中显式创建的 `z` 仍是 `requires_grad=True` 的叶子；`no_grad` 只阻止新算子记录图。需要切掉某个张量的历史时，使用 `.detach()`。
3. **对叶子直接 in-place**：错误直觉是「`x.add_(1)` 和 `x = x + 1` 一样」。实测 `leaf.add_(1.0)` 对 `requires_grad=True` 的叶子直接抛 `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.`。正确做法是先做非 in-place 运算，或在确实不追踪的上下文里操作；不要在需要梯度时用 `.data` 绕过。
4. **用 `.item()` 后继续反传**：错误直觉是「取出数值后还能接着求导」。实测 `.item()` 返回 `float`，对它调用 `.backward()` 报 `AttributeError: 'float' object has no attribute 'backward'`。正确认识：`.item()` 是图的终点，适合日志；需要梯度就保持在张量里，或使用 `.detach()` 但不要再期望反传。
5. **以为非叶子天然有 `.grad`**：错误直觉是「`h.grad` 在前向后就可用」。实测中间 `h` 的 `.grad` 默认是 `None`，读取还会发 `UserWarning`；只有调用 `h.retain_grad()` 后才在反传时填充。正确认识：默认只给叶子分配 `.grad`，观察中间梯度要显式保留。
6. **`.data` 看起来能改，结果是静默错**：错误直觉是「`.data` 和 `.detach()` 一样安全」。实测 `x.data.add_(1.0)` 不增加版本号，反传把前向 `x=2` 的导数算成了 `6`（正确值 4）；`detach()` 的修改则会触发版本错误。正确认识：`.data` 绕过 autograd 的安全检查，不应出现在需要梯度的代码路径里。

## 进阶：再往深一层

### 冻结与临时关闭记录的边界

`requires_grad_(False)` 会影响**之后**由该张量参与的操作；已经建立好的图不会因为后来把参数改成 `False` 而消失。冻结预训练层时，常见做法是在模型参数上设 `requires_grad_(False)`，或者用 `with torch.no_grad():` 包住前向的一部分。两者不完全等价：前者改变参数的下一次图记录，后者在上下文期间关闭记录；`torch.inference_mode()` 更强，它创建的张量带 inference 标记，不能随意再用于需要保存张量的 autograd（Ch 09/28 详述）。

### 为什么需要 `retain_graph`

默认反传会释放节点保存的中间值，降低峰值内存；`retain_graph=True` 保留它们，允许同一图再次反传。这并不意味着应当把所有反传都设成 `retain_graph=True`：保留保存张量会占用额外内存，而且对同一叶子重复反传会继续累加 `.grad`。如果只是要取多个输入的梯度，优先一次 `torch.autograd.grad(loss, [a, b, ...])` 返回元组，而不是连续多次 `.backward()`。

### 从 VJP 到高阶导

`torch.autograd.grad(..., create_graph=True)` 会保留导数计算本身的图，因此可以对梯度再求导；Ch 10 会把 `create_graph`、二阶导和 `torch.autograd.Functional` 的 `jacobian`、`vjp`、`jvp`、`hessian` 串起来。理解本章的 VJP，是理解后面反向模式的雅可比积、前向模式的 JVP 以及 `autograd.Function` 中 `backward` 返回值形状的基础。

### Python 控制流会改变图的形状

define-by-run 的一个直接后果是：前向执行了哪个分支，反向图就只包含那个分支。下面的 `if` 若依赖普通 Python 变量，每次运行可以走不同路径；若依赖张量数值，就必须先取出 Python 标量（例如 `.item()`），而这个取出动作把该判断从可微路径上切开了。

```python
import torch

flag = True
x = torch.tensor([2.0], requires_grad=True)
if flag:
    y = x * 3.0
else:
    y = x * x
y.backward()
print(y.item(), x.grad.tolist())
```

本机实测输出：

```text
6.0 [3.0]
```

把 `flag` 改成 `False`，图会改成 `PowBackward0`，输出 `4.0`、梯度 `[4.0]`。这也是后面 `torch.compile` 需要处理数据相关控制流的原因：编译路径要把 Python 分支变成可捕获的守卫或图断裂（Ch 22）。本章的 eager 语义没有「图必须固定」的约束，代价是控制流与图结构绑定在每一次执行上。

### 源码阅读路线

从 `torch/csrc/autograd/node.h` 的 `Node` 定义开始，重点看 `next_edges()`、`sequence_nr()`、`apply()`、`release_variables()`；再看 `torch/csrc/autograd/function.h` 的 `create_gradient_edge` 与 `collect_next_edges`，最后跳到 `torch/csrc/autograd/functions/accumulate_grad.cpp` 观察叶子累积和 `UINT64_MAX` 的序列号。读到 `engine.cpp` 时，先确认本章的「边」如何被引擎消费，再进入 Ch 09 的依赖计数与队列。

## 动手练习

1. 把 `08_01_dynamic_graph.py` 中的 `x` 改成 `requires_grad=True`，重新打印 `loss.grad_fn.next_functions` 与 `x.grad`；解释为什么 `x` 是叶子但它的 `.grad` 需要等反传后才出现。
2. 把 `w2` 的数值改成 `[[2.0], [-1.0]]`，先手算 `w1.grad`、`b1.grad`、`w2.grad`，再运行脚本对照；至少写出一处浮点误差的来源。
3. 修改 `08_02_vjp_and_accumulation.py`，在第一次 `backward()` 后打印 `leaf.grad`，第二次前只把 `leaf.grad` 设为 `None`，观察第二次结果；再对比 `leaf.grad.zero_()`。
4. 在 `08_03_detach_no_grad_pitfalls.py` 中把 `x.data.add_(1.0)` 换成 `with torch.no_grad(): x.add_(1.0)`，观察是否报版本错误；再在 `x` 参与前向之前修改它，结果是否不同？
5. 构造 `z = torch.tensor([2.0], requires_grad=True)`，计算 `a = z * 2` 与 `b = z * 3`，用 `torch.autograd.grad(a + b, z)` 和 `(a + b).backward()` 各算一次。比较 `.grad` 是否有值，并解释两条路径的差异。

## 本章重点整理

- PyTorch 的 eager 模式是「定义即运行」：前向执行时即时创建 `grad_fn`/`Node` 和边，反向按图计算 VJP；不是没有计算图，而是运行时动态建图。
- `grad_fn` 是反向节点；`next_functions` 是 `(Node, input_nr)` 的边列表；叶子张量默认通过 `AccumulateGrad` 接收梯度，`.grad` 在反传前是 `None`。
- 非标量输出反传必须提供同形的上游梯度；`torch.autograd.grad` 返回梯度元组且不写 `.grad`，`.backward()` 把梯度累加到叶子 `.grad`。
- `retain_grad()` 用于观察非叶子梯度；`.detach()` 共享存储和版本计数，`.data` 绕过版本检查并可能静默算错；`no_grad` 只关闭记录，不改变显式 `requires_grad`。
- `no_grad`、`detach`、`.item()`、in-place 操作各自影响的是记录、版本、Python 标量或叶子约束，不能混用为一个「断开梯度」开关。
- 需要调度细节、图释放、`retain_graph` 与线程语义时，进入 Ch 09；需要高阶导与自定义反向公式时，进入 Ch 10。

## 自我检核

- [ ] 不看笔记，能画出 `loss = ((x @ W1 + b1) @ W2).sum()` 的正向数据流和反向 `grad_fn` 链，并指出哪些张量是叶子。
- [ ] 能解释 `vjp` 中 `v` 的形状、`torch.autograd.grad` 返回元组的顺序，以及它为什么不会修改叶子的 `.grad`。
- [ ] 能说出 `.detach()` 与 `.data` 在版本计数上的差别，并解释为什么 `.data` 后的反传结果可能「不报错但算错」。
- [ ] 遇到连续两次 `backward()` 结果翻倍、`.backward()` 报非标量错误或 `.grad` 为 `None` 时，能分别给出原因和修复方式。
- [ ] 能说明 `no_grad` 与 `retain_graph` 各自改变的是「是否建图/是否释放图」，而不是数值计算本身。
- [ ] 能指出本章哪些行为由 Python API 可见、哪些需要进入 C++ `Node`/`AccumulateGrad` 源码才能看到。

## 延伸阅读

- **[Autograd mechanics — PyTorch 2.16 文档](https://docs.pytorch.org/docs/2.16/notes/autograd.html)**
  - **读哪里**：先读「How autograd encodes the history」「Saved tensors」「Locally disabling gradient computation」「Graph retaining」四节；后面「In-place operations with autograd」再对照本章的版本错误。
  - **能学到什么**：官方对 `grad_fn` 历史编码、为什么保存张量、`no_grad`/`inference_mode` 差异和 `retain_graph` 的完整表述；本章的实测是这些规则在 CPU 环境上的具体落点。
  - **前提知识**：本章的 leaf、VJP、`.detach()` 与版本计数。

- **[`torch.autograd.grad` 文档 — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/generated/torch.autograd.grad.html)**
  - **读哪里**：参数表的 `grad_outputs`、`retain_graph`、`create_graph`、`allow_unused`，以及「返回与 inputs 对应的梯度」说明。
  - **能学到什么**：什么时候用 `autograd.grad` 而不是 `.backward()`；如何只对部分输入求导；与 Ch 10 的高阶导接口如何衔接。
  - **注意**：文档中的默认参数与图释放行为应以你所用版本为准；本章实测基于 `torch 2.16.0+cpu`。

- **[PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703) — Paszke et al., NeurIPS 2019**
  - **读哪里**：Section 4（Usability centric design）的 4.1 与 4.3 小节，以及 Section 5 中关于 C++ core 的部分；不必先读完整 benchmark 表。
  - **能学到什么**：define-by-run、Python 作为模型语言、autograd 记录历史与 C++ 运行时的设计动机；这篇论文解释了为什么 PyTorch 宁可承担逐算子记录成本，也要保留动态 Python 控制流。
  - **前提知识**：能读懂计算图、链式法则和反向模式自动微分的基本概念。

- **[`torch.no_grad` 文档 — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/generated/torch.no_grad.html)**
  - **读哪里**：上下文管理器说明与与 `torch.enable_grad()` 的嵌套关系。
  - **能学到什么**：为什么推理、评估和冻结层使用 `no_grad`，以及它与 `inference_mode` 的区别边界；把本章实测的 `explicit leaf: True` 放回官方语义中理解。
  - **注意**：`no_grad` 不负责清空旧图；`detach`、`inference_mode` 的使用场景不同。

下一章进入 Autograd 引擎的调度核心：依赖计数、就绪队列、梯度累积、保存张量的释放和线程边界。

→ [Ch 09 Autograd 引擎：依赖计数、队列与梯度累积](./09-autograd-engine.md)
