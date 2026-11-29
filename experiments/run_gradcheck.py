"""Phase 4: run the numerical gradient check and save the numbers for the report.

Run:  python experiments/run_gradcheck.py
Output: results/gradcheck.json (+ printed table)

Checks (all float64, eps = 1e-5, real Fashion-MNIST images):
  1. small net 784-32-16-10, every single parameter entry, no L2
  2. same, with L2 (lambda = 1e-3)
  3. full architecture 784-256-128-10, 200 random entries per tensor, with L2
  4. a deliberately broken backward pass (missing 1/N) -> must fail
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from nn import layers as L
from nn.data import load_fashion_mnist
from nn.gradcheck import check_gradients
from nn.utils import make_rng, save_json

EPS = 1e-5
TOL = 1e-7


def build(sizes, rng, l2=0.0):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(L.Linear(rng.normal(0, np.sqrt(2 / a), (a, b)), rng.normal(0, 0.1, b)))
        if i < len(sizes) - 2:
            layers.append(L.ReLU())
    return L.Sequential(layers, l2=l2)


def main():
    ds = load_fashion_mnist(seed=42, dtype=np.float64)
    X, y = ds.X_train[:16], ds.y_train[:16]
    rng = make_rng(0)

    runs = {
        "small_784-32-16-10_all_entries": dict(sizes=[784, 32, 16, 10], l2=0.0, max_entries=None),
        "small_784-32-16-10_all_entries_L2": dict(sizes=[784, 32, 16, 10], l2=1e-3, max_entries=None),
        "full_784-256-128-10_200_per_tensor_L2": dict(sizes=[784, 256, 128, 10], l2=1e-3, max_entries=200),
    }
    results = {"eps": EPS, "tolerance": TOL, "batch_size": len(X), "dtype": "float64", "runs": {}}
    for name, cfg in runs.items():
        net = build(cfg["sizes"], rng, cfg["l2"])
        errs = check_gradients(net, X, y, eps=EPS, max_entries=cfg["max_entries"], rng=rng)
        results["runs"][name] = {"config": cfg, "rel_errors": errs, "passed": max(errs.values()) < TOL}

    # Mutation: drop the 1/N in the softmax-CE gradient. The check must fail.
    orig = L.SoftmaxCrossEntropy.backward
    L.SoftmaxCrossEntropy.backward = lambda self: orig(self) * len(self._y)
    try:
        net = build([784, 32, 16, 10], rng)
        errs = check_gradients(net, X, y, eps=EPS)
    finally:
        L.SoftmaxCrossEntropy.backward = orig
    results["runs"]["MUTATION_missing_1_over_N"] = {
        "rel_errors": errs, "detected": max(errs.values()) > 1e-3}

    path = save_json(results, "gradcheck.json")

    print(f"{'run':42s} " + " ".join(f"{k:>9s}" for k in ["W1", "b1", "W2", "b2", "W3", "b3"]) + "  result")
    for name, r in results["runs"].items():
        e = r["rel_errors"]
        status = ("PASS" if r["passed"] else "FAIL") if "passed" in r else \
                 ("bug detected" if r["detected"] else "NOT DETECTED")
        print(f"{name:42s} " + " ".join(f"{e[k]:9.1e}" for k in ["W1", "b1", "W2", "b2", "W3", "b3"]) + f"  {status}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
