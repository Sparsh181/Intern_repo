"""Phase 5 tests: model assembly and weight initialisation."""
import numpy as np
import pytest

from nn.data import load_fashion_mnist
from nn.init import init_weight
from nn.layers import Dropout, Linear
from nn.model import build_mlp
from nn.optim import Adam
from nn.utils import make_rng


def test_param_count_default_architecture():
    model = build_mlp(rng=make_rng(0))
    assert model.num_params() == 784 * 256 + 256 + 256 * 128 + 128 + 128 * 10 + 10 == 235_146


def test_initial_loss_is_ln10_with_tiny_output_weights():
    """Near-zero logits -> uniform softmax -> loss = ln(10) exactly."""
    rng = make_rng(0)
    model = build_mlp(rng=rng)
    model.params()["W3"][...] *= 1e-4
    X = rng.random((512, 784), dtype=np.float32)
    y = rng.integers(0, 10, 512)
    assert model.loss(X, y, train=False) == pytest.approx(np.log(10), abs=1e-3)


@pytest.mark.parametrize("init", ["he", "xavier"])
def test_initial_loss_near_ln10(init):
    """He/Xavier keep logits at std ~1, so E[loss] ~ ln(10) + var/2: a bit
    above 2.30 on real Fashion-MNIST (seed 0: Xavier 2.45, He 2.61)."""
    ds = load_fashion_mnist()
    model = build_mlp(init=init, rng=make_rng(0))
    loss = model.loss(ds.X_val[:2000], ds.y_val[:2000], train=False)
    assert np.log(10) - 0.05 < loss < 3.0


def test_he_std_matches_theory():
    W = init_weight("he", 784, 256, make_rng(0))
    assert W.std() == pytest.approx(np.sqrt(2 / 784), rel=0.02)
    assert abs(W.mean()) < 1e-3


def test_xavier_std_matches_theory():
    W = init_weight("xavier", 784, 256, make_rng(0))
    assert W.std() == pytest.approx(np.sqrt(2 / (784 + 256)), rel=0.02)


def test_biases_are_zero_and_unknown_scheme_rejected():
    model = build_mlp(rng=make_rng(0))
    for k, p in model.params().items():
        if k.startswith("b"):
            assert not p.any()
    with pytest.raises(ValueError):
        init_weight("bogus", 3, 3, make_rng(0))
    with pytest.raises(ValueError):
        build_mlp()  # rng is required


def test_zeros_init_symmetry():
    """With W = 0, all hidden units in a layer get identical gradients, so they
    can never become different. With ReLU they are in fact all exactly zero."""
    rng = make_rng(0)
    model = build_mlp(sizes=(20, 8, 6, 3), init="zeros", rng=rng)
    X = rng.normal(size=(32, 20)).astype(np.float32)
    y = rng.integers(0, 3, 32)
    model.loss(X, y)
    model.backward()
    g = model.grads()
    for k in ("W1", "W2"):
        cols = g[k]
        assert np.allclose(cols, cols[:, :1])     # every unit (column) identical
        assert not cols.any()                      # ReLU(0) = 0 -> no gradient at all
    assert g["b3"].any()                           # only the output bias can learn


def test_same_seed_same_weights_and_dropout_layers():
    a = build_mlp(rng=make_rng(7), dropout=0.3).params()
    b = build_mlp(rng=make_rng(7), dropout=0.3).params()
    assert all(np.array_equal(a[k], b[k]) for k in a)
    m = build_mlp(rng=make_rng(7), dropout=0.3)
    assert sum(isinstance(l, Dropout) for l in m.layers) == 2
    assert sum(isinstance(l, Linear) for l in m.layers) == 3


def test_overfit_small_batch():
    """100 samples, a few hundred Adam steps -> ~100% train accuracy.
    If this fails, something is broken in backward or the optimizer."""
    rng = make_rng(0)
    X = rng.normal(size=(100, 784)).astype(np.float32)
    y = rng.integers(0, 10, 100)
    model = build_mlp(rng=rng)
    opt = Adam(lr=1e-3)
    for _ in range(300):
        loss = model.loss(X, y)
        model.backward()
        opt.step(model.params(), model.grads())
    assert (model.predict(X) == y).mean() == 1.0
    assert model.loss(X, y, train=False) < 0.01
