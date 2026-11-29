"""Phase 6 tests: SGD (with/without momentum) and Adam."""
import numpy as np
import pytest

from nn.model import build_mlp
from nn.optim import SGD, Adam, make_optimizer
from nn.utils import make_rng


def _bowl(opt, steps):
    """Minimise f(theta) = 0.5 * ||theta - c||^2, gradient = theta - c."""
    c = np.array([3.0, -2.0, 0.5])
    theta = np.zeros(3)
    params = {"t": theta}
    for _ in range(steps):
        opt.step(params, {"t": theta - c})
    return theta, c


@pytest.mark.parametrize("opt,steps", [
    (SGD(lr=0.1), 300),
    (SGD(lr=0.1, momentum=0.9), 300),
    (Adam(lr=0.05), 2000),
])
def test_quadratic_bowl_converges(opt, steps):
    theta, c = _bowl(opt, steps)
    np.testing.assert_allclose(theta, c, atol=1e-3)


def test_sgd_exact_step():
    p = np.array([1.0, 2.0])
    SGD(lr=0.5).step({"p": p}, {"p": np.array([0.2, -0.4])})
    np.testing.assert_allclose(p, [0.9, 2.2])


def test_sgd_momentum_two_steps():
    p = np.array([0.0])
    opt = SGD(lr=0.1, momentum=0.9)
    g = {"p": np.array([1.0])}
    opt.step({"p": p}, g)            # v = 1        -> p = -0.1
    opt.step({"p": p}, g)            # v = 0.9 + 1  -> p = -0.1 - 0.19
    np.testing.assert_allclose(p, [-0.29])


def test_adam_first_step_is_lr_times_sign():
    """Bias correction makes the first update ~ lr * sign(g) regardless of |g|."""
    g = np.array([1e-4, -3.0, 50.0, -0.02])
    p = np.zeros(4)
    Adam(lr=1e-3).step({"p": p}, {"p": g})
    np.testing.assert_allclose(p, -1e-3 * np.sign(g), rtol=1e-3)


def test_updates_are_in_place_in_the_model():
    rng = make_rng(0)
    model = build_mlp(sizes=(10, 6, 3), rng=rng)
    before = model.state_dict()
    X = rng.normal(size=(8, 10)).astype(np.float32)
    y = rng.integers(0, 3, 8)
    for name in ("sgd", "adam"):
        opt = make_optimizer(name)
        model.loss(X, y)
        model.backward()
        opt.step(model.params(), model.grads())
    after = model.params()
    assert all(not np.array_equal(before[k], after[k]) for k in ("W1", "W2"))
    assert all(after[k].dtype == np.float32 for k in after)   # Adam keeps float32
