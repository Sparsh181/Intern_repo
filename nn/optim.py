"""Optimizers (Phase 6). Both update parameter arrays IN PLACE.

Usage:
    opt = Adam(lr=1e-3)
    model.loss(X, y); model.backward()
    opt.step(model.params(), model.grads())

State (velocity / moments) is kept per parameter name, so the same
optimizer object must be used for the whole training run.
"""
import numpy as np


class SGD:
    """theta <- theta - lr * g                                (momentum = 0)
    v <- mu * v + g ;  theta <- theta - lr * v                (momentum = mu)
    """

    def __init__(self, lr: float = 0.1, momentum: float = 0.0):
        self.lr, self.momentum = lr, momentum
        self.v: dict[str, np.ndarray] = {}

    def step(self, params: dict, grads: dict) -> None:
        for k, p in params.items():
            g = grads[k]
            if self.momentum:
                v = self.v.setdefault(k, np.zeros_like(p))
                v *= self.momentum
                v += g
                p -= self.lr * v
            else:
                p -= self.lr * g


class Adam:
    """Kingma & Ba 2015.

    m <- b1 m + (1-b1) g            first moment  (mean of gradients)
    v <- b2 v + (1-b2) g^2          second moment (uncentred variance)
    m_hat = m / (1 - b1^t),  v_hat = v / (1 - b2^t)    bias correction (m, v start at 0)
    theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)

    Each coordinate gets its own effective step size ~ lr / RMS(gradient).
    """

    def __init__(self, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}
        self.t = 0

    def step(self, params: dict, grads: dict) -> None:
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for k, p in params.items():
            g = grads[k]
            m = self.m.setdefault(k, np.zeros_like(p))
            v = self.v.setdefault(k, np.zeros_like(p))
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * (g * g)
            p -= (self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)).astype(p.dtype)


def make_optimizer(name: str, **kw):
    return {"sgd": SGD, "adam": Adam}[name](**kw)
