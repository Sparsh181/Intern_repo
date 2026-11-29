"""Model builder (Phase 5).

Default architecture (the assignment's 2-hidden-layer network):

    x(784) -> Linear(784,256) -> ReLU -> [Dropout]
           -> Linear(256,128) -> ReLU -> [Dropout]
           -> Linear(128,10)  -> Softmax + cross-entropy

Parameters: 784*256+256 + 256*128+128 + 128*10+10 = 235,146
"""
import numpy as np

from .init import init_weight
from .layers import Dropout, Linear, ReLU, Sequential, Sigmoid

ACTIVATIONS = {"relu": ReLU, "sigmoid": Sigmoid}
DEFAULT_SIZES = (784, 256, 128, 10)


def build_mlp(sizes=DEFAULT_SIZES, activation: str = "relu", init: str = "he",
              dropout: float = 0.0, l2: float = 0.0, rng: np.random.Generator | None = None,
              dtype=np.float32, init_std: float | None = None) -> Sequential:
    """Build an MLP as a ``Sequential``.

    sizes      : layer widths including input and output, e.g. (784, 256, 128, 10)
    activation : 'relu' or 'sigmoid' (applied after every hidden layer)
    init       : 'zeros' | 'xavier' | 'he' | 'normal' (needs init_std)
    dropout    : drop probability after each hidden activation (0 = off)
    l2         : weight-decay strength lambda in (lambda/2)*||W||^2
    rng        : generator for weights and dropout masks (required)
    """
    if rng is None:
        raise ValueError("build_mlp needs an explicit rng for reproducibility")
    act = ACTIVATIONS[activation]
    layers = []
    n_layers = len(sizes) - 1
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        W = init_weight(init, n_in, n_out, rng, dtype=dtype, std=init_std)
        layers.append(Linear(W, np.zeros(n_out, dtype=dtype)))
        if i < n_layers - 1:
            layers.append(act())
            if dropout > 0:
                # independent stream for masks, derived from the model rng
                layers.append(Dropout(dropout, np.random.default_rng(rng.integers(2**63))))
    return Sequential(layers, l2=l2)
