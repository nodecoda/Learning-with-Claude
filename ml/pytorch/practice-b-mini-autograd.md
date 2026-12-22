# 练习 B — 从零实现 MiniAutograd

> **目标**：不依赖 PyTorch 的 autograd，用 NumPy 从零实现一个支持广播、矩阵乘与 `no_grad` 的极简反向模式自动微分引擎；写完再拿 `torch.autograd.grad` 做随机对照，验证你对 Ch 08–11 的计算图、梯度累积与广播反传的理解。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu` + NumPy 2.5.5（`.scratch/pytorch-env`）。引擎本体只依赖 NumPy；PyTorch 只用于对照与测试。

## 背景与动机

Ch 08–11 里，`y = (x @ w).relu().exp().mean()` 一行代码会自动建图、拓扑排序、在反向把梯度累加回叶子。平时它像黑盒：只有当梯度对不上、广播形状报错、或者 `no_grad` 没关掉时，你才会去想 `grad_fn` 和 `_prev` 到底存了什么。

这个练习把黑盒拆开。你要在一个文件里实现一个「够用」的反向模式自动微分（reverse-mode autodiff）引擎：

- 每个 `Tensor` 记录数据、梯度、`requires_grad`、父节点 `_prev`，以及一个局部反向函数 `_backward`；
- 每个算子在正向计算的同时，注册「给定输出梯度，如何得到每个输入的梯度」；
- `backward()` 对计算图做拓扑排序，按逆序传播并累加梯度；
- 广播的反向用 `unbroadcast` 把梯度求和回原 shape。

它和 Karpathy 的 micrograd 思想相同，但这里是张量版：有矩阵乘、NumPy 广播、`no_grad` 上下文和与 PyTorch 的随机数值对照。写完这个引擎，你再看 PyTorch 的 `AddBackward0`、`MmBackward0`、`AccumulateGrad`，就知道它们各自在做什么。

## 任务规格

**实现位置**：`ml/pytorch/code/practice_b_mini_autograd.py`（参考解答即此文件）；测试放 `ml/pytorch/code/practice_b_tests.py`。

**依赖限制**：`practice_b_mini_autograd.py` 的引擎本体只能用标准库 + NumPy。PyTorch 只允许出现在对照函数或测试里，不得参与建图与求导。

**`Tensor` 接口**：

| 成员 | 类型 | 语义 |
|---|---|---|
| `data` | `np.ndarray`（float64） | 前向数值；用 float64 以便与 `torch.float64` 在 `1e-9` 容差下对照 |
| `grad` | `np.ndarray \| None` | 叶子张量的累计梯度；未 backward 前为 `None` |
| `requires_grad` | `bool` | 是否需要求导 |
| `_prev` | `tuple[Tensor, ...]` | 建图时的父节点；只包含 `requires_grad=True` 的输入 |
| `_backward` | `Callable[[ndarray], list[tuple[Tensor, ndarray]]]` | 给定输出梯度，返回 `(父节点, 父梯度)` 列表 |
| `_op` | `str` | 调试标签（`add` / `mul` / `matmul` / ...） |

**必须支持的运算**（标量操作数自动包装为 `requires_grad=False` 的常量）：

| 运算 | 前向 | 局部反向（输出梯度 `g`） | 备注 |
|---|---|---|---|
| `a + b` | `a.data + b.data` | `(a, unbroadcast(g, a.shape))`、`(b, unbroadcast(g, b.shape))` | 支持 `__radd__`、广播 |
| `a * b` | `a.data * b.data` | `(a, unbroadcast(g * b.data, a.shape))`、`(b, unbroadcast(g * a.data, b.shape))` | 支持 `__rmul__`、广播 |
| `a @ b` | `a.data @ b.data` | `(a, g @ b.data.T)`、`(b, a.data.T @ g)` | 仅 2D；非 2D 抛 `ValueError` |
| `a.sum()` | 全部元素求和 | `(a, g * ones_like(a))` | 结果 0 维 |
| `a.mean()` | 全部元素均值 | `(a, g * ones_like(a) / a.size)` | 结果 0 维 |
| `a.relu()` | `max(a, 0)` | `(a, g * (a.data > 0))` | `x == 0` 时梯度为 0 |
| `a.exp()` | `exp(a)` | `(a, g * exp(a))` | 与 PyTorch 一致 |

**`backward(gradient=None)` 规则**：

1. 仅当 `self.requires_grad` 为真时可调用，否则抛 `RuntimeError`（消息同 PyTorch 的核心语义：`element 0 of tensors does not require grad and does not have a grad_fn`）。
2. `gradient is None` 时只允许 1 元素输出（标量或形状含 1 维单元素），种子为 `ones_like(self.data)`；否则抛 `RuntimeError`（`grad can be implicitly created only for scalar outputs`）。
3. 显式 `gradient` 的形状必须等于输出形状，否则抛 `RuntimeError`。
4. 反向顺序：DFS 后序得到拓扑序，再逆序遍历（子先于父）。
5. 共享节点（菱形图）不同路径的梯度必须相加；**非叶子**的 `.grad` 保持 `None`，只有叶子（`_prev == ()` 且 `requires_grad=True`）把梯度写入 `.grad`。
6. 连续两次 `backward()` 在叶子上累加（第一次赋值，之后 `+=`）；本练习的图不释放，等价于 PyTorch 的 `retain_graph=True`。
7. `_prev` 只记录 `requires_grad=True` 的父节点；输出 `requires_grad` 为「梯度开启且有任一输入需要梯度」。

**`no_grad()` 语义**：上下文管理器；进入后所有运算都不建图，输出 `requires_grad=False`、`_prev == ()`，即使输入需要梯度；退出后恢复（包括发生异常时通过 `try/finally` 恢复）。

**刻意不做**：in-place 运算、二阶导数（`create_graph`）、`retain_graph` 参数、任意维度 `@`（只支持 2D）、线程安全。这些在「延伸挑战」里选做。

## 期望输出范例

先看参考解答自带的自检脚本：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/practice_b_mini_autograd.py
```

本机实测输出：

```text
scalar dy/dx: 7.0 expected: 7.0
broadcast b.grad: [2. 2. 2.] shape: (3,)
accumulate grad: 6.0 -> 12.0 ratio: 2.0
no_grad requires_grad: False grad_fn op: mul prev: ()
torch cross-check (float64, rtol=atol=1e-9):
  broadcast add/mul/relu/mean: output close=True, grads close=True
  chained matmul/relu/exp/mean: output close=True, grads close=True
  diamond shared node: output close=True, grads close=True
cross-check: ALL PASS
```

前四行的含义：标量 `y = x² + 3x` 在 `x = 2` 处导数为 7；`(2,3)` 加 `(3,)` 后 `.sum()` 对 `b` 的梯度是每行求和 `[2, 2, 2]`；两次 `backward()` 把叶子梯度从 6 累加到 12；`no_grad` 内结果不建图。下半段是与 `torch.autograd.grad` 的随机对照（float64，`rtol=atol=1e-9`）：对每组表达式，输出与全部叶子梯度都同时 `close=True`。

再看广播与非法输入的用法示例（`ml/pytorch/code/` 已在 `sys.path`）：

```python
import sys

import numpy as np

sys.path.insert(0, "ml/pytorch/code")
from practice_b_mini_autograd import tensor

a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
b = tensor([10.0, 20.0, 30.0], requires_grad=True)
(a + b).sum().backward()
print("a.grad:", a.grad.tolist())
print("b.grad:", b.grad.tolist(), "shape:", b.grad.shape)

for label, fn in [
    ("non-scalar backward", lambda: (tensor([1.0, 2.0], requires_grad=True) * 2.0).backward()),
    ("requires_grad=False", lambda: (tensor(2.0, requires_grad=False) * 2.0).backward()),
    ("matmul non-2d", lambda: tensor(np.ones(3), requires_grad=True) @ tensor(np.ones((3, 2)), requires_grad=True)),
    ("grad shape mismatch", lambda: (tensor([1.0, 2.0], requires_grad=True) * 2.0).backward(gradient=np.ones(3))),
]:
    try:
        fn()
    except Exception as exc:
        print(f"{label}: {type(exc).__name__}: {exc}")
```

本机实测输出：

```text
a.grad: [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
b.grad: [2.0, 2.0, 2.0] shape: (3,)
non-scalar backward: RuntimeError: grad can be implicitly created only for scalar outputs
requires_grad=False: RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
matmul non-2d: ValueError: @ expects 2D tensors, got (3,) and (3, 2)
grad shape mismatch: RuntimeError: Mismatch in shape: grad_output has shape (3,) but expected (2,)
```

## 如果你卡住了

1. **节点先想清楚携带什么**：`Tensor` 至少要有 `data`、`grad`、`requires_grad`、`_prev`、`_backward`。`_backward` 的目标不是「直接改 `.grad`」，而是「给定输出梯度，算出每个父节点的梯度」。把局部导数写在纸上（如 `mul` 对 `a` 的导数是 `g * b.data`），再写代码。
2. **广播反传先单独写 `_unbroadcast(grad, shape)`**：广播是形状不匹配的根源。规则是：多出来的前导维 `sum(axis=0)`；目标为 1、当前不为 1 的维用 `sum(axis=..., keepdims=True)`；最后 `reshape(shape)`。先用 NumPy 验证 `(2,3)+(3,)` 与 `(2,1)*(1,3)` 两个例子。
3. **用拓扑排序，不要在递归里直接传播**：DFS 后序把「父节点」排在「子节点」之前，再 `reversed(topo)` 处理；用 `visited`（按 `id(node)`）避免共享节点重复入栈。每次传播的梯度放进局部 `dict[Tensor, ndarray]`，最后只写叶子的 `.grad`。
4. **菱形图与 `_backward` 的返回值**：`y = x*x; z = y + y` 里 `+` 有两个相同的父节点 `y`。如果 `_backward` 返回 `dict`，第二个 `y` 会覆盖第一个；返回 `list[(parent, grad)]`，由引擎累加，两个贡献都保留。`x*x + x*x` 的叶子梯度应为 `4x`。
5. **先跑标量再上张量**：第一步只做 0 维标量，验证 `y = x*x + 3*x` 在 `x=2` 的梯度是 7；再加广播、`@`、`sum/mean/relu/exp`；最后才写 `torch` 随机对照。对照时两边都用 float64。

## 实作步骤建议

### Step 1：最小标量引擎（`+`、`*`、`backward`）

实现 `Tensor` 构造函数、`_make_result`、`__add__`、`__mul__`、`backward` 的拓扑排序骨架（先假设没有广播，`unbroadcast` 恒等）。用 `x = tensor(2.0, requires_grad=True); y = x*x + 3.0*x; y.backward()` 验证 `x.grad == 7.0`，并打印 `y._prev` 确认父节点关系。

### Step 2：广播与 `_unbroadcast`

写出 `_unbroadcast(grad, shape)`，在 `+`/`*` 里对两个父节点分别调用。用 `(2,3)+(3,)`、`(2,3)+(1,)`、`(2,1)*(1,3)` 与 NumPy 手算结果（或 `torch`）比对形状与数值；检查标量参与运算（`2.0 * x`）时目标 shape 为 `()`。

### Step 3：`@`、`sum`、`mean`、`relu`、`exp`

实现 `__matmul__`（只接受 2D，维度不匹配让 NumPy 抛 `ValueError`；非 2D 自己抛 `ValueError`）、归约与逐元素算子。验证链式 `(x @ w1).relu() @ w2` 的输出与梯度形状，以及 `relu` 在负数和 0 处的梯度（0）。

### Step 4：`no_grad`、`requires_grad` 传播与累加

加入模块级开关和 `no_grad()` 上下文管理器；在 `_make_result` 里决定输出的 `requires_grad` 并过滤 `_prev`。测试：常量输入不进图；`no_grad` 内输出 `requires_grad=False` 且 `backward` 报错；退出后恢复；两次 `backward()` 使叶子梯度翻倍；`x*x + x*x` 得到 `4x`；非叶子 `.grad` 为 `None`。

### Step 5：与 PyTorch 对照并补非法输入测试

写随机对照：同一随机数组分别喂给 `tensor(...)` 与 `torch.tensor(..., dtype=torch.float64, requires_grad=True)`，执行同样的表达式；PyTorch 侧用 `torch.autograd.grad(t_loss, t_inputs)` 取梯度，本引擎侧用 `m_loss.backward()`，再用 `np.allclose(rtol=1e-9, atol=1e-9)` 比较输出与所有叶子梯度。再补非法输入的明确报错（非标量无梯度 backward、`requires_grad=False` backward、显式梯度形状不符、非 2D `@`）。最后运行 `pytest`。

## 完整参考解答

**写完再看！不要偷看**，否则学不到东西。

<details>
<summary>点开参考实作</summary>

```python
"""Practice B reference implementation: a minimal reverse-mode autograd on NumPy.

Run as a script for a demo + torch cross-check, or import it from tests:

    .scratch/pytorch-env/bin/python ml/pytorch/code/practice_b_mini_autograd.py
"""

from __future__ import annotations

import contextlib
from typing import Callable, Iterable

import numpy as np

_grad_enabled = True


def is_grad_enabled() -> bool:
    return _grad_enabled


@contextlib.contextmanager
def no_grad():
    """Disable graph construction for the duration of the block."""
    global _grad_enabled
    previous = _grad_enabled
    _grad_enabled = False
    try:
        yield
    finally:
        _grad_enabled = previous


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum a broadcast gradient back down to `shape`."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, (gdim, tdim) in enumerate(zip(grad.shape, shape)):
        if tdim == 1 and gdim != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


def _as_tensor(value) -> "Tensor":
    if isinstance(value, Tensor):
        return value
    return Tensor(value, requires_grad=False)


class Tensor:
    """A NumPy array plus reverse-mode autograd metadata."""

    def __init__(
        self,
        data,
        requires_grad: bool = False,
        _children: Iterable["Tensor"] = (),
        _op: str = "",
    ) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = bool(requires_grad)
        self.grad: np.ndarray | None = None
        self._prev: tuple[Tensor, ...] = tuple(_children)
        self._op = _op
        self._backward: Callable[
            [np.ndarray], list[tuple["Tensor", np.ndarray]]
        ] = lambda g: []

    # ---- helpers -----------------------------------------------------
    def item(self) -> float:
        if self.data.size != 1:
            raise ValueError(f"item() requires a 1-element tensor, got {self.data.shape}")
        return float(self.data.reshape(()))

    def zero_grad(self) -> None:
        self.grad = None

    def _make_result(
        self,
        data: np.ndarray,
        children: tuple["Tensor", ...],
        op: str,
        backward: Callable[[np.ndarray], list[tuple["Tensor", np.ndarray]]],
    ) -> "Tensor":
        requires_grad = is_grad_enabled() and any(c.requires_grad for c in children)
        active = tuple(c for c in children if c.requires_grad) if requires_grad else ()
        out = Tensor(data, requires_grad=requires_grad, _children=active, _op=op)
        if requires_grad:
            out._backward = backward
        return out

    # ---- elementwise / shape ops ------------------------------------
    def __add__(self, other) -> "Tensor":
        other = _as_tensor(other)

        def backward(g: np.ndarray):
            return [
                (self, _unbroadcast(g, self.data.shape)),
                (other, _unbroadcast(g, other.data.shape)),
            ]

        return self._make_result(self.data + other.data, (self, other), "add", backward)

    __radd__ = __add__

    def __mul__(self, other) -> "Tensor":
        other = _as_tensor(other)

        def backward(g: np.ndarray):
            return [
                (self, _unbroadcast(g * other.data, self.data.shape)),
                (other, _unbroadcast(g * self.data, other.data.shape)),
            ]

        return self._make_result(self.data * other.data, (self, other), "mul", backward)

    __rmul__ = __mul__

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __sub__(self, other) -> "Tensor":
        return self + _as_tensor(other) * -1.0

    def __matmul__(self, other) -> "Tensor":
        other = _as_tensor(other)
        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError(
                f"@ expects 2D tensors, got {self.data.shape} and {other.data.shape}"
            )

        def backward(g: np.ndarray):
            return [
                (self, g @ other.data.T),
                (other, self.data.T @ g),
            ]

        return self._make_result(self.data @ other.data, (self, other), "matmul", backward)

    def sum(self) -> "Tensor":
        def backward(g: np.ndarray):
            return [(self, g * np.ones_like(self.data))]

        return self._make_result(np.asarray(self.data.sum()), (self,), "sum", backward)

    def mean(self) -> "Tensor":
        def backward(g: np.ndarray):
            return [(self, g * np.ones_like(self.data) / self.data.size)]

        return self._make_result(np.asarray(self.data.mean()), (self,), "mean", backward)

    def relu(self) -> "Tensor":
        def backward(g: np.ndarray):
            return [(self, g * (self.data > 0))]

        return self._make_result(np.maximum(self.data, 0.0), (self,), "relu", backward)

    def exp(self) -> "Tensor":
        out_data = np.exp(self.data)

        def backward(g: np.ndarray):
            return [(self, g * out_data)]

        return self._make_result(out_data, (self,), "exp", backward)

    # ---- reverse mode ------------------------------------------------
    def backward(self, gradient=None) -> None:
        if not self.requires_grad:
            raise RuntimeError(
                "element 0 of tensors does not require grad and does not have a grad_fn"
            )
        if gradient is None:
            if self.data.size != 1:
                raise RuntimeError(
                    "grad can be implicitly created only for scalar outputs"
                )
            seed = np.ones_like(self.data)
        else:
            seed = (
                gradient.data
                if isinstance(gradient, Tensor)
                else np.asarray(gradient, dtype=np.float64)
            )
            if seed.shape != self.data.shape:
                raise RuntimeError(
                    f"Mismatch in shape: grad_output has shape {seed.shape} "
                    f"but expected {self.data.shape}"
                )

        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(node: Tensor) -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for parent in node._prev:
                build(parent)
            topo.append(node)

        build(self)
        local_grads: dict[Tensor, np.ndarray] = {self: seed}
        for node in reversed(topo):
            g = local_grads.get(node)
            if g is None:
                continue
            if not node._prev:
                if node.requires_grad:
                    node.grad = g.copy() if node.grad is None else node.grad + g
                continue
            for parent, parent_grad in node._backward(g):
                if not parent.requires_grad:
                    continue
                if parent_grad.shape != parent.data.shape:
                    raise RuntimeError(
                        f"gradient shape {parent_grad.shape} does not match "
                        f"parent shape {parent.data.shape}"
                    )
                if parent in local_grads:
                    local_grads[parent] = local_grads[parent] + parent_grad
                else:
                    local_grads[parent] = parent_grad


def tensor(data, requires_grad: bool = False) -> Tensor:
    return Tensor(data, requires_grad=requires_grad)


def _torch_crosscheck() -> bool:
    import torch

    rng = np.random.default_rng(2026)
    ok = True

    def check(name: str, build, inputs: list[np.ndarray], tol: float = 1e-9) -> None:
        nonlocal ok
        t_inputs = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in inputs]
        m_inputs = [tensor(x, requires_grad=True) for x in inputs]
        t_loss = build(*t_inputs)
        m_loss = build(*m_inputs)
        t_grads = torch.autograd.grad(t_loss, t_inputs)
        m_loss.backward()
        grads_ok = True
        for i, (t_grad, m_in) in enumerate(zip(t_grads, m_inputs)):
            if m_in.grad is None or not np.allclose(m_in.grad, t_grad.numpy(), rtol=tol, atol=tol):
                grads_ok = False
                diff = None if m_in.grad is None else np.abs(m_in.grad - t_grad.numpy()).max()
                print(f"  [{name}] input {i} mismatch: max diff {diff}")
        out_ok = np.allclose(m_loss.item(), t_loss.item(), rtol=tol, atol=tol)
        ok = ok and grads_ok and out_ok
        print(f"  {name}: output close={out_ok}, grads close={grads_ok}")

    print("torch cross-check (float64, rtol=atol=1e-9):")
    check(
        "broadcast add/mul/relu/mean",
        lambda a, b, c, d: ((a + b) * c + d).relu().mean(),
        [rng.standard_normal((2, 3)), rng.standard_normal((3,)),
         rng.standard_normal((2, 3)), rng.standard_normal((2, 1))],
    )
    check(
        "chained matmul/relu/exp/mean",
        lambda x, w1, w2: ((x @ w1).relu() @ w2).exp().mean(),
        [rng.standard_normal((4, 3)), rng.standard_normal((3, 5)),
         rng.standard_normal((5, 2))],
    )
    check(
        "diamond shared node",
        lambda x: (x * x + x * x).sum(),
        [rng.standard_normal((3, 2))],
    )
    return ok


def main() -> None:
    # scalar chain: y = x^2 + 3x at x = 2 -> dy/dx = 7
    x = tensor(2.0, requires_grad=True)
    y = x * x + 3.0 * x
    y.backward()
    print("scalar dy/dx:", x.grad.reshape(()), "expected: 7.0")

    # broadcasting: (2, 3) + (3,) -> gradient of bias is summed over rows
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    b = tensor([10.0, 20.0, 30.0], requires_grad=True)
    (a + b).sum().backward()
    print("broadcast b.grad:", b.grad, "shape:", b.grad.shape)

    # gradient accumulation across two backward calls
    s = tensor(3.0, requires_grad=True)
    loss = s * s
    loss.backward()
    first = float(s.grad.reshape(()))
    loss.backward()
    print("accumulate grad:", first, "->", float(s.grad.reshape(())),
          "ratio:", float(s.grad.reshape(())) / first)

    # no_grad: result is a constant, no graph is recorded
    with no_grad():
        z = s * s
    print("no_grad requires_grad:", z.requires_grad, "grad_fn op:", z._op, "prev:", z._prev)

    if _torch_crosscheck():
        print("cross-check: ALL PASS")
    else:
        raise SystemExit("cross-check failed")


if __name__ == "__main__":
    main()
```

**解答说明**：

- `_backward` 返回 `list[(parent, grad)]` 而不是直接修改 `parent.grad`：局部规则只管「输出梯度 → 各父梯度」，累加交给引擎。这样共享节点（菱形图）每条边的贡献都会被加起来；返回 `dict` 会丢失重复父节点的贡献。
- 反向用局部 `dict[Tensor, ndarray]` 收集传播中的梯度，最后才把叶子的梯度写进 `.grad`。好处与 PyTorch 一致：非叶子 `.grad` 保持 `None`，连续两次 `backward()` 是在叶子 `.grad` 上累加（第一次赋值、之后 `+=`），不会因为中间节点残留旧梯度而算重。
- `_make_result` 只把 `requires_grad=True` 的父节点放进 `_prev`，并在 `is_grad_enabled()` 为假时直接产出 `requires_grad=False` 的结果。这与 PyTorch 的图裁剪和 `no_grad` 语义对应：不需要梯度的输入不建边，`no_grad` 内不建图。
- `_unbroadcast` 处理两类广播：前导新增维（`grad.ndim > len(shape)` 时反复 `sum(axis=0)`）和 size-1 维（`keepdims=True` 求和）；最后 `reshape(shape)` 处理 0 维标量目标。广播反传的数学本质是对被复制多次的输入求和。
- `backward` 的 `gradient` 参数命名与 PyTorch 一致（`Tensor.backward(gradient=...)`），显式传梯度时校验形状；默认只允许 1 元素输出，种子为 `ones_like`。
- `no_grad` 用模块级 `_grad_enabled` + `try/finally` 恢复；单线程演示够用，多线程需换成 `contextvars`/线程局部（延伸挑战）。
- 与 PyTorch 的差异（刻意保留的边界）：图不释放，所以可反复 `backward()`（类似 `retain_graph=True`，但 PyTorch 默认第二次会报错）；没有 in-place 与二阶导；`@` 只支持 2D；`_op` 只是调试标签。

</details>

## 测试用例

完整 pytest 套件在 `ml/pytorch/code/practice_b_tests.py`，覆盖下列用例（含边界与非法输入）：

| 输入 | 预期输出 | 说明 |
|---|---|---|
| `x=tensor(2.0, requires_grad=True); y=x*x+3.0*x; y.backward()` | `y.item()==10.0`，`x.grad==7.0` | 标量链式法则；`None` 起始梯度 |
| `a=tensor(np.array(1.5), requires_grad=True); (a*b).exp().backward()` | `a.data.shape == ()`；梯度匹配解析式与 torch | 0 维张量 |
| `(2,3) + (3,)` 后 `.sum().backward()` | `b.grad.shape == (3,)`，值为 `[2,2,2]`；与 torch 一致 | 右对齐广播，行求和 |
| `(2,3) + (1,)` 后 `.sum().backward()` | `b.grad.shape == (1,)`，值为 `[6.]` | size-1 张量广播，`keepdims` 求和 |
| `(2,1) * (1,3)` 后 `.sum().backward()` | 两输入梯度形状 `(2,1)`、`(1,3)`；与 torch 一致 | 双向广播 |
| `(4,3) @ (3,5) @ (5,3) @ (3,2)` 链式 matmul | 输出 `(4,2)`；所有叶子梯度匹配 torch | `@` 反向：`g@B.T`、`A.T@g` |
| `relu` 输入 `[-1, 0, 2]` 后 `mean` | loss 为 `2/3`；梯度 `[0, 0, 1/3]` | `x==0` 处梯度 0（与 torch 一致） |
| `x*x + x*x`（菱形共享节点） | `x.grad == 4*x` | 每条边都贡献；`list` 避免 dict 覆盖 |
| 对 `y=x*x` 连续两次 `y.backward()` | `x.grad` 从 `6.0` 变为 `12.0` | 叶子梯度累积；图不释放 |
| `x * const`（`const.requires_grad=False`） | `x.grad` 正确；`const.grad is None`；`const._prev == ()` | `requires_grad` 传播与常量裁剪 |
| `with no_grad(): y = x*x` | `y.requires_grad is False`；`y.backward()` 抛 `RuntimeError`；退出后恢复 | `no_grad` 语义与 `try/finally` |
| `y = x*x; y.backward()` 后检查中间节点 | `y.grad is None`，`x.grad` 非空 | 非叶子不保存 `.grad` |
| 非标量 `(x*2.0).backward()` | `RuntimeError: grad can be implicitly created only for scalar outputs` | 非法：非标量未给梯度 |
| `requires_grad=False` 输出调用 `.backward()` | `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn` | 非法：无图可反传 |
| `(x*2.0).backward(gradient=np.ones(3))`（输出 shape `(2,)`） | `RuntimeError: Mismatch in shape: grad_output has shape (3,) but expected (2,)` | 非法：显式梯度形状不符 |
| `tensor(np.ones(3)) @ tensor(np.ones((3,2)))` | `ValueError: @ expects 2D tensors, got (3,) and (3, 2)` | 非法：`@` 非 2D |
| `(2,3) @ (4,2)` | NumPy `ValueError`（`size 4 is different from 3`） | 非法：内维不匹配 |
| 随机 5 组 `seed`，表达式 `(((a+b)@w).relu()+1).exp().mean()` | 输出与全部梯度 `rtol=atol=1e-9` 匹配 torch float64 | 随机对照，防特例硬编码 |

运行测试：

```bash
.scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_b_tests.py -q
```

本机实测输出：

```text
...................                                                      [100%]
19 passed in 1.24s
```

（`pytest -q` 末尾的耗时随机器负载波动；测试数与通过状态是稳定的。）

## 延伸挑战（加分）

1. **`tanh` 与 `sigmoid`**：实现为 `Tensor` 方法或函数，反向分别用 `g * (1 - out**2)` 与 `g * out * (1 - out)`；用 torch 随机对照验证到 `1e-9`。
2. **数值梯度检查（numerical gradient check）**：对每个输入元素做中心差分 `(f(x+eps) - f(x-eps)) / (2*eps)`（`eps=1e-6`），与解析梯度比较，写一个 `gradcheck(fn, inputs, eps=1e-6, tol=1e-5)` 工具；解释为什么 float64 比 float32 适合做数值检查。
3. **加 `retain_graph` 参数**：`backward(retain_graph=False)` 后清空图的 `_prev`（或标记已消费），第二次 backward 抛与 PyTorch 类似的错误；`retain_graph=True` 时允许重复反传。用它对比练习里「图不释放」的简化语义。
4. **高阶导数（可选）**：为 `backward(create_graph=True)` 造出第二张图，至少支持 `x**2`、`x**3` 的二阶导；或者用有限差分验证 `d²/dx²`。
5. **线程安全的 `no_grad`**：把全局 `_grad_enabled` 换成 `contextvars.ContextVar` 或 `threading.local()`，写一个多线程测试证明不同线程的开关互不干扰。
6. **小优化**：把顶部排序从递归改成显式栈，避免深图触发 Python 递归上限；或给 `Tensor` 加 `zero_grad()`、`detach()`（共享 data 但不建图）并写测试。

## 自我检核

- [ ] 不看代码，能解释 `backward()` 为什么要先拓扑排序、再逆序遍历。
- [ ] 能写出广播反传的两种求和场景（前导维、size=1 维），并解释为什么是求和而不是复制。
- [ ] 能解释为什么 `_backward` 返回 `(parent, grad)` 列表而不是直接写 `.grad`，以及菱形图会怎样。
- [ ] 能说出你的实现和 PyTorch 在「非叶子 `.grad`」「重复 backward / `retain_graph`」「`no_grad`」上的相同与不同。
- [ ] 能设计一个随机对照实验，用 1e-9 容差证明你的引擎与 `torch.autograd` 数值一致。
- [ ] 知道当前实现的边界（2D `@`、单线程 `no_grad`、无 in-place、无一阶以上导数），并知道延伸挑战从哪补。

## 延伸阅读

- **[PyTorch Notes — Autograd mechanics](https://pytorch.org/docs/2.16/notes/autograd.html)**
  - **读哪里**：`How autograd encodes the history`、`Saved tensors`、`Locally disabling gradient computation`、`In-place operations with autograd`。
  - **为什么读**：把你实现的 `_prev` / `_backward` / `no_grad` 逐条对到 PyTorch 的精确定义；特别留意「非叶子不保留梯度」「in-place 版本计数」这些你刻意没做的部分。
- **[micrograd](https://github.com/karpathy/micrograd)** — Andrej Karpathy
  - **读哪里**：`micrograd/engine.py` 的 `Value` 类与 `backward()`（约 100 行），再对照本练习的 `Tensor` 版本。
  - **为什么读**：标量版反向模式引擎的最小实现，适合分清「引擎骨架」与「张量/广播带来的复杂度」；本练习的广播与 `@` 是它没有覆盖的部分。
- **[Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767)** — Baydin, Pearlmutter, Radul, Siskind（JMLR 2018）
  - **核心贡献**：系统比较 forward-mode 与 reverse-mode、计算成本与实现方式。
  - **读哪里**：第 3–4 节（forward / reverse mode 的复杂度与 adjoint 计算）；跳过生物/历史引言的细节。
  - **为什么读**：解释为什么反向模式适合「标量 loss、海量参数」的训练场景，以及你为什么在 `backward()` 里只存叶子梯度。
- **[CS231n — Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/)** — Stanford CS231n
  - **读哪里**：`Simple expressions and interpretation of the gradient`、`Patterns in backward flow`（add / mul / max gates）与广播例子。
  - **为什么读**：把每个 gate 的局部导数讲成模式，直接对应你写的 `+`/`*`/`relu`/`@` 的 `_backward`；先读懂 gate 再写引擎会顺很多。
- **[Overview of PyTorch Autograd Engine](https://pytorch.org/blog/overview-of-pytorch-autograd-engine/)** — PyTorch Blog
  - **读哪里**：`Graph creation`、`Autograd engine`、`Grad accumulation` 几节；看它如何用依赖计数与 ready queue 调度节点。
  - **为什么读**：你的引擎用递归 DFS 拓扑排序；这篇讲真实引擎为什么用迭代的依赖计数与队列（对应 Ch 09），是下一步「往深一层」的入口。

学完这个练习，回到 PyTorch 看 `nn.Module` 的参数树与 hooks 会清楚很多：参数本身就是 `requires_grad=True` 的叶子张量。

→ [Ch 12 nn.Module 体系：Parameter、Buffer、模块树与 hooks](./12-nn-module-system.md)
