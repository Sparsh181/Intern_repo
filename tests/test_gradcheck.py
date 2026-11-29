"""Phase 4 tests: backprop matches centered finite differences.

Includes "mutation" tests: we deliberately break the backward pass and
assert the checker catches it — this proves the checker itself works.
"""
import numpy as np
import pytest

from nn import layers as L
from nn.gradcheck import check_gradients, numerical_grad, rel_error
from nn.utils import make_rng
from helpers import make_batch, make_net

TOL = 1e-7          # pass threshold (float64)
BUG = 1e-3          # a broken gradient must be at least this wrong


# ---------------- the checker itself ---------------- #
def test_numerical_grad_on_known_function():
    x = np.array([1.0, -2.0, 3.0])
    g = numerical_grad(lambda: float((x ** 3).sum()), x)
    np.testing.assert_allclose(g, 3 * x ** 2, rtol=1e-8)
    np.testing.assert_array_equal(x, [1.0, -2.0, 3.0])  # restored afterwards


def test_rel_error_basics():
    a = np.array([1.0, 2.0])
    assert rel_error(a, a) == 0.0
    assert rel_error(a, -a) == pytest.approx(1.0)
    assert rel_error(np.zeros(2), np.zeros(2)) == 0.0


# ---------------- correct backprop passes ---------------- #
@pytest.mark.parametrize("l2", [0.0, 1e-2])
def test_small_net_all_entries(l2):
    rng = make_rng(0)
    net = make_net([20, 15, 10, 5], rng, l2=l2)
    X, y = make_batch(8, 20, 5, rng)
    errs = check_gradients(net, X, y)
    assert set(errs) == {"W1", "b1", "W2", "b2", "W3", "b3"}
    assert max(errs.values()) < TOL, errs


def test_real_architecture_sampled_entries():
    rng = make_rng(1)
    net = make_net([784, 256, 128, 10], rng, l2=1e-3)
    X, y = make_batch(8, 784, 10, rng)
    errs = check_gradients(net, X, y, max_entries=100, rng=rng)
    assert max(errs.values()) < TOL, errs


def test_with_dropout_fixed_mask():
    rng = make_rng(2)
    net = make_net([20, 15, 10, 5], rng, dropout=0.3)
    X, y = make_batch(8, 20, 5, rng)
    drops = [l for l in net.layers if isinstance(l, L.Dropout)]

    def loss_fn():
        for i, d in enumerate(drops):           # same mask on every evaluation
            d.rng = np.random.default_rng(100 + i)
        return net.loss(X, y, train=True)

    errs = check_gradients(net, X, y, loss_fn=loss_fn)
    assert max(errs.values()) < TOL, errs


def test_sigmoid_net():
    rng = make_rng(3)
    net = make_net([10, 8, 4], rng)
    net.layers[1] = L.Sigmoid()
    X, y = make_batch(6, 10, 4, rng)
    assert max(check_gradients(net, X, y).values()) < TOL


def test_input_gradient():
    # dL/dX is not used for training but checks the whole chain end to end.
    rng = make_rng(4)
    net = make_net([12, 9, 6, 3], rng)
    X, y = make_batch(5, 12, 3, rng)
    net.loss(X, y, train=False)
    dX = net.backward()
    num = numerical_grad(lambda: net.loss(X, y, train=False), X)
    assert rel_error(dX, num) < TOL


# ---------------- mutation tests: broken backprop must FAIL ---------------- #
def _errors():
    rng = make_rng(5)
    net = make_net([20, 15, 10, 5], rng)
    X, y = make_batch(8, 20, 5, rng)
    return check_gradients(net, X, y)


def test_catches_missing_batch_mean(monkeypatch):
    def bad(self):
        dz = self._p.copy()
        dz[np.arange(len(self._y)), self._y] -= 1.0
        return dz                                   # BUG: forgot / N
    monkeypatch.setattr(L.SoftmaxCrossEntropy, "backward", bad)
    assert max(_errors().values()) > BUG


def test_catches_relu_passing_everything(monkeypatch):
    monkeypatch.setattr(L.ReLU, "backward", lambda self, dout: dout)  # BUG: no mask
    assert max(_errors().values()) > BUG


def test_catches_wrong_bias_gradient(monkeypatch):
    orig = L.Linear.backward

    def bad(self, dout):
        dx = orig(self, dout)
        self.grads["b"][...] = dout.mean(axis=0)    # BUG: mean instead of sum
        return dx
    monkeypatch.setattr(L.Linear, "backward", bad)
    errs = _errors()
    assert errs["b1"] > BUG and errs["W1"] < TOL   # only biases are wrong


def test_catches_missing_l2_gradient(monkeypatch):
    rng = make_rng(6)
    net = make_net([20, 15, 10, 5], rng, l2=0.1)
    X, y = make_batch(8, 20, 5, rng)
    real_backward = net.backward

    def bad():
        saved, net.l2 = net.l2, 0.0                 # BUG: L2 left out of gradient
        out = real_backward()
        net.l2 = saved
        return out
    net.backward = bad
    errs = check_gradients(net, X, y)
    assert errs["W1"] > BUG and errs["b1"] < TOL   # biases are not decayed
