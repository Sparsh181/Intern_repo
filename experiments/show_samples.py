"""Phase 1 visual check: download data, print a summary, save a labelled image grid.

Run:  python experiments/show_samples.py
Output: results/samples.png
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from nn.data import CLASS_NAMES, load_fashion_mnist
from nn.utils import RESULTS_DIR, make_rng


def main():
    ds = load_fashion_mnist()
    for name in ("train", "val", "test"):
        X, y = getattr(ds, f"X_{name}"), getattr(ds, f"y_{name}")
        counts = np.bincount(y, minlength=10)
        print(f"{name:5s} X={X.shape} {X.dtype} range=[{X.min():.2f}, {X.max():.2f}] "
              f"y={y.shape} per-class min/max={counts.min()}/{counts.max()}")

    idx = make_rng(0).choice(len(ds.X_train), 25, replace=False)
    fig, axes = plt.subplots(5, 5, figsize=(8, 9))
    for ax, i in zip(axes.flat, idx):
        ax.imshow(ds.X_train[i].reshape(28, 28), cmap="gray")
        ax.set_title(CLASS_NAMES[ds.y_train[i]], fontsize=9)
        ax.axis("off")
    fig.suptitle("Fashion-MNIST training samples")
    fig.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "samples.png")
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
