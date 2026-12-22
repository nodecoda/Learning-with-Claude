"""Pytest suite for Practice B (MiniAutograd).

Run from the repository root:

    .scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_b_tests.py -q
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from practice_b_mini_autograd import Tensor, no_grad, tensor


def _torch_tensor(arr: np.ndarray, requires_grad: bool = True) -> torch.Tensor:
    return torch.tensor(arr, dtype=torch.float64, requires_grad=requires_grad)


def _assert_grads_close(m_tensors, t_tensors, rtol=1e-9, atol=1e-9):
    for m, t in zip(m_tensors, t_tensors):
        assert m.grad is not None
        np.testing.assert_allclose(m.grad, t.grad.numpy(), rtol=rtol, atol=atol)


def test_scalar_chain():
    x = tensor(2.0, requires_grad=True)
    y = x * x + 3.0 * x
    y.backward()
    assert y.item() == 10.0
    np.testing.assert_allclose(x.grad, 7.0)


def test_zero_dim_shapes():
    a = tensor(np.array(1.5), requires_grad=True)
    b = tensor(np.array(-2.0), requires_grad=True)
    assert a.data.shape == ()
    out = (a * b).exp()
    assert out.data.shape == ()
    out.backward()
    np.testing.assert_allclose(a.grad, b.data * np.exp(a.data * b.data))
    np.testing.assert_allclose(b.grad, a.data * np.exp(a.data * b.data))


def test_broadcast_elementwise_matches_torch():
    rng = np.random.default_rng(0)
    a_np = rng.standard_normal((2, 3))
    b_np = rng.standard_normal((3,))
    c_np = rng.standard_normal((2, 1))
    d_np = rng.standard_normal((1, 3))
    a, b, c, d = (tensor(v, requires_grad=True) for v in (a_np, b_np, c_np, d_np))
    ta, tb, tc, td = (_torch_tensor(v) for v in (a_np, b_np, c_np, d_np))
    loss = ((a + b) * c + d).relu().mean()
    t_loss = ((ta + tb) * tc + td).relu().mean()
    loss.backward()
    t_loss.backward()
    np.testing.assert_allclose(loss.item(), t_loss.item())
    assert b.grad.shape == (3,) and c.grad.shape == (2, 1) and d.grad.shape == (1, 3)
    _assert_grads_close([a, b, c, d], [ta, tb, tc, td])


def test_broadcast_shape_one_matches_torch():
    rng = np.random.default_rng(1)
    a_np = rng.standard_normal((2, 3))
    b_np = rng.standard_normal((1,))
    a = tensor(a_np, requires_grad=True)
    b = tensor(b_np, requires_grad=True)
    ta, tb = _torch_tensor(a_np), _torch_tensor(b_np)
    (a * b).sum().backward()
    (ta * tb).sum().backward()
    assert b.grad.shape == (1,)
    _assert_grads_close([a, b], [ta, tb])


def test_chained_matmul_matches_torch():
    rng = np.random.default_rng(2)
    x_np = rng.standard_normal((4, 3))
    w1_np = rng.standard_normal((3, 5))
    w2_np = rng.standard_normal((5, 3))
    w3_np = rng.standard_normal((3, 2))
    xs = [tensor(v, requires_grad=True) for v in (x_np, w1_np, w2_np, w3_np)]
    ts = [_torch_tensor(v) for v in (x_np, w1_np, w2_np, w3_np)]
    y = ((xs[0] @ xs[1]).relu() @ xs[2]).exp() @ xs[3]
    ty = ((ts[0] @ ts[1]).relu() @ ts[2]).exp() @ ts[3]
    y.sum().backward()
    ty.sum().backward()
    assert y.data.shape == (4, 2)
    _assert_grads_close(xs, ts)


def test_matmul_rejects_non_2d():
    x = tensor(np.ones((3,)), requires_grad=True)
    y = tensor(np.ones((3, 2)), requires_grad=True)
    with pytest.raises(ValueError, match="@ expects 2D tensors"):
        _ = x @ y


def test_matmul_shape_mismatch():
    x = tensor(np.ones((2, 3)), requires_grad=True)
    y = tensor(np.ones((4, 2)), requires_grad=True)
    with pytest.raises(ValueError):
        _ = x @ y


def test_backward_non_scalar_without_grad_raises():
    x = tensor([1.0, 2.0], requires_grad=True)
    y = x * 2.0
    with pytest.raises(RuntimeError, match="grad can be implicitly created only for scalar outputs"):
        y.backward()


def test_backward_requires_grad_false_raises():
    x = tensor([1.0, 2.0], requires_grad=False)
    y = x * 2.0
    with pytest.raises(RuntimeError, match="does not require grad"):
        y.backward()


def test_backward_explicit_grad_matches_torch():
    x_np = np.array([1.0, -2.0, 3.0])
    g_np = np.array([0.5, 2.0, -1.0])
    x = tensor(x_np, requires_grad=True)
    tx = _torch_tensor(x_np)
    y = (x * x).exp()
    ty = (tx * tx).exp()
    y.backward(gradient=g_np)
    ty.backward(gradient=torch.tensor(g_np, dtype=torch.float64))
    _assert_grads_close([x], [tx])
    assert x.grad.shape == (3,)


def test_backward_grad_shape_mismatch_raises():
    x = tensor([1.0, 2.0], requires_grad=True)
    y = x * 2.0
    with pytest.raises(RuntimeError, match="Mismatch in shape"):
        y.backward(gradient=np.ones(3))


def test_no_grad_disables_graph_but_restores():
    x = tensor(2.0, requires_grad=True)
    with no_grad():
        y = x * x
        assert y.requires_grad is False
        with pytest.raises(RuntimeError, match="does not require grad"):
            y.backward()
    z = x * x
    assert z.requires_grad is True
    z.backward()
    np.testing.assert_allclose(x.grad, 4.0)


def test_requires_grad_propagation_and_constants():
    x = tensor([1.0, 2.0], requires_grad=True)
    const = tensor([3.0, 4.0], requires_grad=False)
    out = (x * const).sum()
    assert out.requires_grad is True
    out.backward()
    np.testing.assert_allclose(x.grad, [3.0, 4.0])
    assert const.grad is None
    assert const._prev == ()


def test_two_backward_calls_accumulate():
    x = tensor(3.0, requires_grad=True)
    y = x * x
    assert x.grad is None
    y.backward()
    assert x.grad.item() == 6.0
    y.backward()
    assert x.grad.item() == 12.0


def test_diamond_shared_node_accumulates_once_per_edge():
    x = tensor(np.array([1.0, 2.0]), requires_grad=True)
    y = (x * x + x * x).sum()
    y.backward()
    np.testing.assert_allclose(x.grad, 4.0 * x.data)


def test_intermediate_grad_stays_none():
    x = tensor(2.0, requires_grad=True)
    h = x * x
    y = h * h
    y.backward()
    assert h.grad is None
    assert x.grad is not None
    np.testing.assert_allclose(x.grad, 32.0)


def test_relu_boundary_and_mean_sum():
    x_np = np.array([-1.0, 0.0, 2.0])
    x = tensor(x_np, requires_grad=True)
    tx = _torch_tensor(x_np)
    loss = x.relu().mean()
    t_loss = tx.relu().mean()
    loss.backward()
    t_loss.backward()
    assert loss.item() == pytest.approx(2.0 / 3.0)
    _assert_grads_close([x], [tx])


def test_scalar_constants_radd_and_rmul():
    x = tensor(2.0, requires_grad=True)
    y = 3.0 * x + 5.0 + x
    y.backward()
    np.testing.assert_allclose(x.grad, 4.0)


def test_random_crosscheck_multiple_seeds():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        a_np = rng.standard_normal((3, 4))
        b_np = rng.standard_normal((4,))
        w_np = rng.standard_normal((4, 2))
        a = tensor(a_np, requires_grad=True)
        b = tensor(b_np, requires_grad=True)
        w = tensor(w_np, requires_grad=True)
        ta, tb, tw = _torch_tensor(a_np), _torch_tensor(b_np), _torch_tensor(w_np)
        loss = (((a + b) @ w).relu() + 1.0).exp().mean()
        t_loss = (((ta + tb) @ tw).relu() + 1.0).exp().mean()
        loss.backward()
        t_loss.backward()
        assert np.allclose(loss.item(), t_loss.item(), rtol=1e-9, atol=1e-9)
        _assert_grads_close([a, b, w], [ta, tb, tw])
