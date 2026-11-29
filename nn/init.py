"""Weight initialisation schemes (Phase 5). Biases are always zero.

zeros  : W = 0. Every hidden unit computes the same thing and gets the same
         gradient, so they can never become different (symmetry problem).
         With ReLU it is worse: all pre-activations are 0, the ReLU mask is
         0, and W1, W2 receive exactly zero gradient.
xavier : W ~ N(0, 2 / (n_in + n_out))  — keeps activation variance ~constant
         for symmetric activations (tanh/sigmoid around 0). Glorot & Bengio 2010.
he     : W ~ N(0, 2 / n_in)            — ReLU zeroes half its inputs, so the
         variance is doubled to compensate. He et al. 2015.
normal : W ~ N(0, std^2) with a user-chosen std (for the exploding/vanishing
         gradient stretch experiment).
"""
import numpy as np

SCHEMES = ("zeros", "xavier", "he", "normal")


def init_weight(scheme: str, n_in: int, n_out: int, rng: np.random.Generator,
                dtype=np.float32, std: float | None = None) -> np.ndarray:
    if scheme == "zeros":
        return np.zeros((n_in, n_out), dtype=dtype)
    if scheme == "xavier":
        s = np.sqrt(2.0 / (n_in + n_out))
    elif scheme == "he":
        s = np.sqrt(2.0 / n_in)
    elif scheme == "normal":
        if std is None:
            raise ValueError("scheme='normal' needs std")
        s = std
    else:
        raise ValueError(f"unknown init scheme {scheme!r}; choose from {SCHEMES}")
    return rng.normal(0.0, s, size=(n_in, n_out)).astype(dtype)
