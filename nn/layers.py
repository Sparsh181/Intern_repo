"""Layers with hand-written forward and backward passes (Phase 2).

Every layer follows the same contract:
    out = layer.forward(x, train=True)   # caches what backward needs
    dx  = layer.backward(dout)           # dout = dL/d(out); fills layer.grads

Shapes: x is (N, D_in) with N = batch size. Parameters live in
``layer.params`` (name -> array) and their gradients in ``layer.grads``
(same names), so optimizers can treat every layer generically.

Equation numbers in comments refer to the derivation (PLAN.md, Phase 3):
    (Eq.3) dL/dz      = (p - y) / N               softmax + cross-entropy
    (Eq.4) dL/dW      = h^T delta,  dL/db = sum_n delta_n,  dL/dh = delta W^T
    (Eq.5) dL/du      = dL/da * 1[u > 0]           ReLU
    (Eq.7) dL/dW     += lambda * W                  L2 penalty (lambda/2)||W||^2
"""
import numpy as np


# --------------------------------------------------------------------------- #
# Numerically stable softmax helpers
# --------------------------------------------------------------------------- #
def log_softmax(z: np.ndarray) -> np.ndarray:
    """log softmax via the log-sum-exp trick: z - max - log(sum(exp(z - max)))."""
    z = z - z.max(axis=1, keepdims=True)  # largest logit becomes 0 -> no overflow
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def softmax(z: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(z))


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #
class Layer:
    def __init__(self):
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    def forward(self, x, train=True):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Linear (fully connected)
# --------------------------------------------------------------------------- #
class Linear(Layer):
    """out = x @ W + b with W of shape (D_in, D_out) and b of shape (D_out,)."""

    def __init__(self, W: np.ndarray, b: np.ndarray):
        super().__init__()
        assert W.ndim == 2 and b.shape == (W.shape[1],), "W must be (D_in, D_out), b (D_out,)"
        self.params = {"W": W, "b": b}
        self.grads = {"W": np.zeros_like(W), "b": np.zeros_like(b)}
        self._x = None

    def forward(self, x, train=True):
        self._x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout):
        x, W = self._x, self.params["W"]
        self.grads["W"][...] = x.T @ dout          # (Eq.4) dL/dW = h^T delta
        self.grads["b"][...] = dout.sum(axis=0)    # (Eq.4) dL/db = sum over batch
        return dout @ W.T                          # (Eq.4) dL/dh = delta W^T


# --------------------------------------------------------------------------- #
# Activations
# --------------------------------------------------------------------------- #
class ReLU(Layer):
    def forward(self, x, train=True):
        self._mask = x > 0
        return x * self._mask

    def backward(self, dout):
        return dout * self._mask                   # (Eq.5) pass gradient only where u > 0


class Sigmoid(Layer):
    """Used for the vanishing-gradient stretch experiment."""

    def forward(self, x, train=True):
        # 0.5 * (1 + tanh(x/2)) == 1 / (1 + e^-x) but never overflows
        self._s = 0.5 * (1.0 + np.tanh(0.5 * x))
        return self._s

    def backward(self, dout):
        s = self._s
        return dout * s * (1.0 - s)                # sigma'(x) = sigma(x)(1 - sigma(x)) <= 0.25


# --------------------------------------------------------------------------- #
# Dropout (inverted)
# --------------------------------------------------------------------------- #
class Dropout(Layer):
    """Zero each unit with probability p during training and scale survivors
    by 1/(1-p), so the expected activation is unchanged and evaluation needs
    no rescaling (identity at test time)."""

    def __init__(self, p: float, rng: np.random.Generator):
        super().__init__()
        assert 0.0 <= p < 1.0
        self.p = p
        self.rng = rng
        self._mask = None

    def forward(self, x, train=True):
        if not train or self.p == 0.0:
            self._mask = None
            return x
        keep = self.rng.random(x.shape) >= self.p
        self._mask = keep.astype(x.dtype) / (1.0 - self.p)
        return x * self._mask

    def backward(self, dout):
        return dout if self._mask is None else dout * self._mask


# --------------------------------------------------------------------------- #
# Softmax + cross-entropy loss (combined)
# --------------------------------------------------------------------------- #
class SoftmaxCrossEntropy:
    """L = -(1/N) sum_n log p[n, y_n],  p = softmax(z).

    Combining the two gives the simple, stable gradient (p - Y) / N (Eq.3)
    instead of multiplying through the full softmax Jacobian.
    """

    def forward(self, z: np.ndarray, y: np.ndarray) -> float:
        n = len(y)
        logp = log_softmax(z)
        self._p = np.exp(logp)
        self._y = y
        return float(-logp[np.arange(n), y].mean())

    def backward(self) -> np.ndarray:
        n = len(self._y)
        dz = self._p.copy()
        dz[np.arange(n), self._y] -= 1.0           # (Eq.3) p - y (y one-hot)
        return dz / n                              # (Eq.3) mean over the batch

    @property
    def probs(self):
        return self._p


# --------------------------------------------------------------------------- #
# Sequential container (layers + loss + optional L2)
# --------------------------------------------------------------------------- #
class Sequential:
    """Chain of layers ending in SoftmaxCrossEntropy.

    Linear layers are numbered from 1, so parameters are named
    W1, b1, W2, b2, ... in ``params()`` and ``grads()``.
    L2 (weight decay) adds (lambda/2) * sum ||W||^2 to the loss, weights only.
    """

    def __init__(self, layers: list[Layer], l2: float = 0.0):
        self.layers = layers
        self.loss_fn = SoftmaxCrossEntropy()
        self.l2 = l2
        self._names = []  # (layer, param_key, public_name)
        k = 0
        for layer in layers:
            if isinstance(layer, Linear):
                k += 1
                self._names += [(layer, "W", f"W{k}"), (layer, "b", f"b{k}")]

    # ---- parameter access (arrays are shared, not copied) ----
    def params(self) -> dict[str, np.ndarray]:
        return {name: layer.params[key] for layer, key, name in self._names}

    def grads(self) -> dict[str, np.ndarray]:
        return {name: layer.grads[key] for layer, key, name in self._names}

    # ---- passes ----
    def forward(self, X, train=True):
        out = X
        for layer in self.layers:
            out = layer.forward(out, train=train)
        return out

    def l2_penalty(self) -> float:
        if self.l2 == 0.0:
            return 0.0
        return 0.5 * self.l2 * sum(float((l.params["W"] ** 2).sum())
                                   for l in self.layers if isinstance(l, Linear))

    def loss(self, X, y, train=True) -> float:
        """Forward pass + data loss + L2 penalty. Call backward() afterwards."""
        logits = self.forward(X, train=train)
        return self.loss_fn.forward(logits, y) + self.l2_penalty()

    def backward(self):
        dout = self.loss_fn.backward()
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        if self.l2:
            for layer in self.layers:
                if isinstance(layer, Linear):
                    layer.grads["W"] += self.l2 * layer.params["W"]   # (Eq.7)
        return dout

    def predict(self, X) -> np.ndarray:
        return self.forward(X, train=False).argmax(axis=1)

    def predict_proba(self, X) -> np.ndarray:
        return softmax(self.forward(X, train=False))

    # ---- checkpointing ----
    def state_dict(self) -> dict[str, np.ndarray]:
        """Copies of all parameters (safe to keep while training continues)."""
        return {k: v.copy() for k, v in self.params().items()}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        """Write saved values back into the existing arrays (in place)."""
        for k, p in self.params().items():
            p[...] = state[k]

    def num_params(self) -> int:
        return sum(p.size for p in self.params().values())
