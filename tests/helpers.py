"""Shared test helpers."""
import numpy as np

from nn.layers import Dropout, Linear, ReLU, Sequential


def make_net(sizes, rng, l2=0.0, dropout=0.0, dtype=np.float64, dropout_seed=0):
    """Small ReLU MLP with He-scaled random weights *and random biases*.

    Random (non-zero) biases make the bias gradients non-trivial, so the
    gradient check actually exercises them.
    """
    layers = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        W = rng.normal(0, np.sqrt(2.0 / n_in), size=(n_in, n_out)).astype(dtype)
        b = rng.normal(0, 0.1, size=n_out).astype(dtype)
        layers.append(Linear(W, b))
        if i < len(sizes) - 2:  # no activation after the output layer
            layers.append(ReLU())
            if dropout:
                layers.append(Dropout(dropout, np.random.default_rng(dropout_seed)))
    return Sequential(layers, l2=l2)


def make_batch(n, d, k, rng, dtype=np.float64):
    return rng.normal(size=(n, d)).astype(dtype), rng.integers(0, k, size=n)
