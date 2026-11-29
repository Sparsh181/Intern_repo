"""Phase 2 tests: forward/backward behaviour of each layer."""
import numpy as np
import pytest

from nn.layers import (
    Dropout, Linear, ReLU, Sequential, Sigmoid, SoftmaxCrossEntropy, log_softmax, softmax,
)
from nn.utils import make_rng
from helpers import make_batch, make_net


# ---------------- softmax / loss ---------------- #
def test_softmax_rows_sum_to_one():
    z = make_rng(0).normal(size=(5, 10))
    np.testing.assert_allclose(softmax(z).sum(axis=1), 1.0, rtol=1e-12)


def test_softmax_is_stable_for_huge_logits():
    z = np.array([[1000.0, 0.0, -1000.0], [-1e4, -1e4, -1e4]])
    p, lp = softmax(z), log_softmax(z)
    assert np.all(np.isfinite(p)) and np.all(np.isfinite(lp))
    np.testing.assert_allclose(p[0], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(p[1], 1 / 3)


def test_softmax_shift_invariant():
    z = make_rng(1).normal(size=(4, 6))
    np.testing.assert_allclose(softmax(z), softmax(z + 123.4), rtol=1e-10)


def test_cross_entropy_uniform_logits_is_ln10():
    loss = SoftmaxCrossEntropy().forward(np.zeros((8, 10)), np.arange(8) % 10)
    assert loss == pytest.approx(np.log(10), rel=1e-12)


def test_cross_entropy_hand_example():
    # 1 sample, 2 classes, z = [0, ln 3] -> p = [1/4, 3/4]; true class 1
    z = np.array([[0.0, np.log(3.0)]])
    ce = SoftmaxCrossEntropy()
    loss = ce.forward(z, np.array([1]))
    assert loss == pytest.approx(-np.log(0.75))
    np.testing.assert_allclose(ce.backward(), [[0.25, -0.25]])  # p - y


def test_cross_entropy_gradient_divides_by_batch():
    z = np.zeros((4, 2))
    ce = SoftmaxCrossEntropy()
    ce.forward(z, np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(ce.backward(), [[-0.125, 0.125]] * 2 + [[0.125, -0.125]] * 2)


# ---------------- linear ---------------- #
def test_linear_forward_and_backward_shapes():
    rng = make_rng(2)
    lin = Linear(rng.normal(size=(7, 3)), rng.normal(size=3))
    x = rng.normal(size=(5, 7))
    out = lin.forward(x)
    assert out.shape == (5, 3)
    dx = lin.backward(np.ones((5, 3)))
    assert dx.shape == (5, 7)
    assert lin.grads["W"].shape == (7, 3) and lin.grads["b"].shape == (3,)


def test_linear_hand_example():
    W = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([0.5, -0.5])
    lin = Linear(W, b)
    x = np.array([[1.0, 1.0]])
    np.testing.assert_allclose(lin.forward(x), [[4.5, 5.5]])
    dx = lin.backward(np.array([[1.0, -1.0]]))
    np.testing.assert_allclose(lin.grads["W"], [[1.0, -1.0], [1.0, -1.0]])
    np.testing.assert_allclose(lin.grads["b"], [1.0, -1.0])
    np.testing.assert_allclose(dx, [[-1.0, -1.0]])


def test_linear_keeps_float32():
    rng = make_rng(3)
    lin = Linear(rng.normal(size=(4, 2)).astype(np.float32), np.zeros(2, np.float32))
    out = lin.forward(rng.normal(size=(3, 4)).astype(np.float32))
    assert out.dtype == np.float32
    lin.backward(np.ones_like(out))
    assert lin.grads["W"].dtype == np.float32


# ---------------- activations ---------------- #
def test_relu_forward_backward():
    r = ReLU()
    x = np.array([[-2.0, 0.0, 3.0]])
    np.testing.assert_array_equal(r.forward(x), [[0.0, 0.0, 3.0]])
    np.testing.assert_array_equal(r.backward(np.array([[5.0, 5.0, 5.0]])), [[0.0, 0.0, 5.0]])


def test_sigmoid_values_and_stability():
    s = Sigmoid()
    out = s.forward(np.array([[0.0, 1000.0, -1000.0]]))
    np.testing.assert_allclose(out, [[0.5, 1.0, 0.0]], atol=1e-12)
    np.testing.assert_allclose(s.backward(np.ones((1, 3))), [[0.25, 0.0, 0.0]], atol=1e-12)


# ---------------- dropout ---------------- #
def test_dropout_eval_is_identity():
    d = Dropout(0.5, make_rng(0))
    x = make_rng(1).normal(size=(10, 10))
    np.testing.assert_array_equal(d.forward(x, train=False), x)
    np.testing.assert_array_equal(d.backward(x), x)


def test_dropout_train_drop_rate_and_mean_preserved():
    p = 0.3
    d = Dropout(p, make_rng(0))
    x = np.ones((1000, 1000))
    out = d.forward(x, train=True)
    assert np.mean(out == 0) == pytest.approx(p, abs=0.005)
    assert out.mean() == pytest.approx(1.0, abs=0.01)            # inverted scaling
    np.testing.assert_allclose(np.unique(out), [0.0, 1 / (1 - p)])


def test_dropout_backward_uses_same_mask():
    d = Dropout(0.5, make_rng(0))
    x = np.ones((50, 50))
    out = d.forward(x, train=True)
    np.testing.assert_array_equal(d.backward(np.ones_like(x)), out)


# ---------------- sequential ---------------- #
def test_sequential_param_names_and_sharing():
    net = make_net([6, 5, 4, 3], make_rng(0))
    assert list(net.params()) == ["W1", "b1", "W2", "b2", "W3", "b3"]
    net.params()["W1"][0, 0] = 99.0                               # same array, not a copy
    assert net.layers[0].params["W"][0, 0] == 99.0


def test_sequential_shapes_and_predict():
    rng = make_rng(1)
    net = make_net([6, 5, 4, 3], rng)
    X, y = make_batch(9, 6, 3, rng)
    loss = net.loss(X, y)
    assert np.isfinite(loss)
    assert net.backward().shape == X.shape
    pred = net.predict(X)
    assert pred.shape == (9,) and set(pred) <= {0, 1, 2}


def test_l2_penalty_value():
    rng = make_rng(2)
    net = make_net([4, 3, 2], rng, l2=0.1)
    expected = 0.05 * sum((w ** 2).sum() for k, w in net.params().items() if k.startswith("W"))
    assert net.l2_penalty() == pytest.approx(expected)
    X, y = make_batch(5, 4, 2, rng)
    no_l2 = Sequential(net.layers, l2=0.0).loss(X, y)
    assert net.loss(X, y) == pytest.approx(no_l2 + expected)
