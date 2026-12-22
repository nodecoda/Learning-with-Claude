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
