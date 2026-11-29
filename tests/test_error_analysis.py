"""Phase 9 tests: confusion matrix and per-class metrics (own NumPy code)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from error_analysis import confusion_matrix, per_class_metrics, top_confusions  # noqa: E402


def test_confusion_matrix_counts_and_trace():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 10, 5000)
    pred = np.where(rng.random(5000) < 0.7, y, rng.integers(0, 10, 5000))
    cm = confusion_matrix(y, pred)
    assert cm.sum() == len(y)
    assert (cm.sum(1) == np.bincount(y, minlength=10)).all()        # rows = true counts
    assert (cm.sum(0) == np.bincount(pred, minlength=10)).all()     # cols = predicted counts
    assert np.trace(cm) / len(y) == np.mean(pred == y)              # trace / N = accuracy


def test_per_class_metrics_hand_example():
    # 3 classes; class 0: 2 right, 1 called class 1; class 1: 1 right; class 2: 1 right, 1 called class 1
    y = np.array([0, 0, 0, 1, 2, 2])
    p = np.array([0, 0, 1, 1, 2, 1])
    cm = confusion_matrix(y, p, k=3)
    recall, precision, f1 = per_class_metrics(cm)
    np.testing.assert_allclose(recall, [2 / 3, 1, 1 / 2])
    np.testing.assert_allclose(precision, [1, 1 / 3, 1])
    assert top_confusions(np.pad(cm, ((0, 7), (0, 7))), 2)[0][2] == 1


def test_top_confusions_ignores_diagonal():
    cm = np.diag(np.full(10, 100))
    cm[6, 0] = 30
    cm[4, 2] = 20
    assert top_confusions(cm, 2) == [(6, 0, 30), (4, 2, 20)]
