"""Phase 7 tests: training loop and evaluation (synthetic data, fast)."""
import time

import numpy as np

from nn.data import Dataset
from nn.layers import Dropout
from nn.model import build_mlp
from nn.optim import SGD, Adam
from nn.train import evaluate, train
from nn.utils import make_rng


def _toy_dataset(n=1000, d=784, seed=0):
    """Linearly separable-ish 10-class data: class means + noise."""
    rng = make_rng(seed)
    centers = rng.normal(size=(10, d)).astype(np.float32)
    def make(m):
        y = rng.integers(0, 10, m)
        X = (centers[y] + 2.0 * rng.normal(size=(m, d))).astype(np.float32)
        return X, y
    Xtr, ytr = make(n)
    Xva, yva = make(300)
    Xte, yte = make(300)
    return Dataset(Xtr, ytr, Xva, yva, Xte, yte)


def _run(seed=1, epochs=2, dropout=0.0):
    ds = _toy_dataset()
    model = build_mlp(rng=make_rng(seed), dropout=dropout)
    hist = train(model, Adam(lr=1e-3), ds, epochs=epochs, batch_size=64,
                 rng=make_rng(seed + 100), verbose=False)
    return model, ds, hist


def test_loss_decreases_after_one_epoch():
    _, _, hist = _run(epochs=1)
    assert hist["train_loss"][1] < hist["train_loss"][0]
    assert hist["val_acc"][1] > hist["val_acc"][0]


def test_reproducible_with_same_seed():
    _, _, a = _run(seed=3)
    _, _, b = _run(seed=3)
    for k in ("iter_loss", "train_loss", "val_loss", "val_acc"):
        assert a[k] == b[k]
    _, _, c = _run(seed=4)
    assert a["iter_loss"] != c["iter_loss"]


def test_history_shape_and_best_checkpoint():
    model, ds, hist = _run(epochs=3)
    assert hist["epoch"] == [0, 1, 2, 3]
    assert len(hist["iter_loss"]) == 3 * hist["iters_per_epoch"] == 3 * 16
    assert hist["best_val_acc"] == max(hist["val_acc"])
    # the restored weights really are the best-epoch weights
    assert evaluate(model, ds.X_val, ds.y_val)[1] == hist["best_val_acc"]


def test_evaluation_uses_eval_mode(monkeypatch):
    """evaluate() must call forward with train=False (dropout off)."""
    model, ds, _ = _run(epochs=1, dropout=0.5)
    seen = []
    for layer in model.layers:
        if isinstance(layer, Dropout):
            orig = layer.forward
            def spy(x, train=True, _o=orig):
                seen.append(train)
                return _o(x, train=train)
            monkeypatch.setattr(layer, "forward", spy)
    r1 = evaluate(model, ds.X_val, ds.y_val)
    r2 = evaluate(model, ds.X_val, ds.y_val)
    assert seen and not any(seen)
    assert r1 == r2                          # deterministic => no random masks


def test_divergence_is_detected():
    ds = _toy_dataset()
    model = build_mlp(rng=make_rng(0))
    with np.errstate(all="ignore"):
        hist = train(model, SGD(lr=1e3), ds, epochs=3, batch_size=64,
                     rng=make_rng(1), verbose=False)
    assert hist["diverged"]
    assert hist["best_epoch"] == 0          # nothing better than the start was kept


def test_smoke_speed():
    t = time.perf_counter()
    _run(epochs=1)
    assert time.perf_counter() - t < 5.0
