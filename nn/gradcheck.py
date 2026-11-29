"""Numerical gradient check with centered finite differences (Phase 4).

For each checked parameter entry theta_i:

    g_num_i = [ L(theta_i + eps) - L(theta_i - eps) ] / (2 eps)        error O(eps^2)

and per tensor we report

    rel_error = ||g_ana - g_num||_2 / (||g_ana||_2 + ||g_num||_2)

Run in float64: in float32 the round-off in L(theta +- eps) is ~1e-7 * |L|,
which divided by 2*eps swamps the true difference and hides real bugs.
"""
from typing import Callable

import numpy as np


def rel_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) + np.linalg.norm(b)
    return 0.0 if denom == 0 else float(np.linalg.norm(a - b) / denom)


def numerical_grad(f: Callable[[], float], x: np.ndarray, eps: float = 1e-5,
                   indices=None) -> np.ndarray:
    """Centered-difference gradient of scalar ``f()`` w.r.t. array ``x``.

    ``x`` is perturbed in place (and restored), so ``f`` must read it — e.g.
    ``x`` is a model parameter and ``f`` recomputes the model loss.
    If ``indices`` (list of flat indices) is given, only those entries are
    computed; the result is then a 1-D array aligned with ``indices``.
    """
    flat = x.reshape(-1)  # view: writing to flat writes to x
    idx = range(flat.size) if indices is None else indices
    out = np.empty(len(idx), dtype=np.float64)
    for j, i in enumerate(idx):
        old = flat[i]
        flat[i] = old + eps
        f_plus = f()
        flat[i] = old - eps
        f_minus = f()
        flat[i] = old
        out[j] = (f_plus - f_minus) / (2 * eps)
    return out.reshape(x.shape) if indices is None else out


def check_gradients(model, X, y, eps: float = 1e-5, max_entries: int | None = None,
                    rng: np.random.Generator | None = None,
                    loss_fn: Callable[[], float] | None = None) -> dict[str, float]:
    """Compare backprop gradients of ``model`` with numerical ones.

    model     : nn.layers.Sequential (float64 parameters recommended)
    max_entries: check at most this many random entries per tensor (None = all)
    loss_fn   : zero-arg function returning the loss; defaults to
                ``model.loss(X, y, train=False)``. Pass a custom one to check
                with dropout (it must re-seed dropout so the mask is fixed).
    Returns {param_name: relative error}.
    """
    if loss_fn is None:
        loss_fn = lambda: model.loss(X, y, train=False)  # noqa: E731

    loss_fn()
    model.backward()
    analytic = {k: g.copy() for k, g in model.grads().items()}

    errors = {}
    for name, p in model.params().items():
        if max_entries is not None and p.size > max_entries:
            if rng is None:
                raise ValueError("sampling entries needs an rng")
            idx = rng.choice(p.size, max_entries, replace=False)
            num = numerical_grad(loss_fn, p, eps, indices=idx)
            ana = analytic[name].reshape(-1)[idx]
        else:
            num = numerical_grad(loss_fn, p, eps)
            ana = analytic[name]
        errors[name] = rel_error(ana, num)
    return errors
