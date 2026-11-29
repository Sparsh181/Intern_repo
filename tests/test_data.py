"""Phase 1 tests: Fashion-MNIST loading, preprocessing, splitting, batching."""
import gzip
import struct

import numpy as np
import pytest

from nn.data import (
    CLASS_NAMES, NUM_FEATURES, batch_iterator, load_fashion_mnist, load_raw,
    one_hot, parse_idx, train_val_split,
)
from nn.utils import make_rng


@pytest.fixture(scope="module")
def ds():
    return load_fashion_mnist(seed=42)


# ---------------- raw files ---------------- #
def test_raw_shapes_and_types():
    Xtr, ytr, Xte, yte = load_raw()
    assert Xtr.shape == (60000, 28, 28) and Xte.shape == (10000, 28, 28)
    assert ytr.shape == (60000,) and yte.shape == (10000,)
    assert Xtr.dtype == np.uint8 and ytr.dtype == np.uint8


def test_parse_idx_on_handmade_file(tmp_path):
    # Build a tiny IDX file by hand: 2 images of 2x3 pixels.
    pixels = np.arange(12, dtype=np.uint8)
    header = bytes([0, 0, 0x08, 3]) + struct.pack(">iii", 2, 2, 3)
    path = tmp_path / "tiny.gz"
    with gzip.open(path, "wb") as fh:
        fh.write(header + pixels.tobytes())
    out = parse_idx(str(path))
    np.testing.assert_array_equal(out, pixels.reshape(2, 2, 3))


# ---------------- processed dataset ---------------- #
def test_split_shapes(ds):
    assert ds.X_train.shape == (50000, NUM_FEATURES)
    assert ds.X_val.shape == (10000, NUM_FEATURES)
    assert ds.X_test.shape == (10000, NUM_FEATURES)
    assert len(ds.y_train) == 50000 and len(ds.y_val) == 10000 and len(ds.y_test) == 10000


def test_dtype_and_range(ds):
    for X in (ds.X_train, ds.X_val, ds.X_test):
        assert X.dtype == np.float32
        assert X.min() >= 0.0 and X.max() <= 1.0


def test_labels_valid(ds):
    for y in (ds.y_train, ds.y_val, ds.y_test):
        assert y.min() == 0 and y.max() == 9
    assert len(CLASS_NAMES) == 10


def test_classes_balanced(ds):
    # Original train set has exactly 6000 per class; after a random 50k/10k
    # split each class should still be close to 5000 / 1000.
    tr = np.bincount(ds.y_train, minlength=10)
    va = np.bincount(ds.y_val, minlength=10)
    assert tr.sum() == 50000 and va.sum() == 10000
    assert np.all(np.abs(tr - 5000) < 200)
    assert np.all(np.abs(va - 1000) < 150)
    np.testing.assert_array_equal(tr + va, 6000)
    np.testing.assert_array_equal(np.bincount(ds.y_test, minlength=10), 1000)


def test_split_is_disjoint_and_complete():
    X = np.arange(100).reshape(100, 1)
    y = np.arange(100)
    Xtr, ytr, Xva, yva = train_val_split(X, y, 20, make_rng(0))
    assert len(set(ytr) & set(yva)) == 0
    assert sorted(np.concatenate([ytr, yva])) == list(range(100))
    np.testing.assert_array_equal(Xtr[:, 0], ytr)  # X and y stay aligned


def test_split_reproducible_and_seed_dependent():
    a = load_fashion_mnist(seed=42)
    b = load_fashion_mnist(seed=42)
    c = load_fashion_mnist(seed=7)
    np.testing.assert_array_equal(a.y_val, b.y_val)
    np.testing.assert_array_equal(a.X_val, b.X_val)
    assert not np.array_equal(a.y_val, c.y_val)


def test_standardize_uses_train_stats_only():
    s = load_fashion_mnist(seed=42, standardize=True)
    # train split: per-pixel mean ~0; overall std ~1 (constant pixels -> 0)
    assert np.abs(s.X_train.mean(axis=0)).max() < 1e-3
    assert 0.9 < s.X_train.std() < 1.1
    # stats come from the train split, so val mean is close to 0 but not exact
    assert np.abs(s.X_val.mean()) < 0.05
    assert s.mean.shape == (NUM_FEATURES,) and np.all(s.std > 0)


# ---------------- helpers ---------------- #
def test_one_hot():
    y = np.array([0, 3, 9])
    Y = one_hot(y)
    assert Y.shape == (3, 10)
    np.testing.assert_array_equal(Y.sum(axis=1), 1)
    np.testing.assert_array_equal(Y.argmax(axis=1), y)


@pytest.mark.parametrize("n,bs", [(100, 32), (100, 25), (7, 10)])
def test_batch_iterator_covers_every_sample_once(n, bs):
    X = np.arange(n).reshape(n, 1)
    y = np.arange(n)
    batches = list(batch_iterator(X, y, bs, make_rng(0)))
    seen = np.concatenate([yb for _, yb in batches])
    assert sorted(seen) == list(range(n))
    assert len(batches) == -(-n // bs)  # ceil
    assert all(len(yb) == bs for _, yb in batches[:-1])
    for Xb, yb in batches:
        np.testing.assert_array_equal(Xb[:, 0], yb)  # aligned


def test_batch_iterator_shuffles_reproducibly():
    X = np.arange(50).reshape(50, 1)
    y = np.arange(50)
    a = np.concatenate([yb for _, yb in batch_iterator(X, y, 10, make_rng(1))])
    b = np.concatenate([yb for _, yb in batch_iterator(X, y, 10, make_rng(1))])
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, y)  # actually shuffled
    c = np.concatenate([yb for _, yb in batch_iterator(X, y, 10, shuffle=False)])
    np.testing.assert_array_equal(c, y)


def test_batch_iterator_requires_rng_when_shuffling():
    with pytest.raises(ValueError):
        next(batch_iterator(np.zeros((4, 1)), np.zeros(4), 2))
