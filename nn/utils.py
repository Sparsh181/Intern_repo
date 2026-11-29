"""Reproducibility and small I/O helpers.

Rule used throughout the project: never call global ``np.random.*``.
Every function that needs randomness takes an explicit ``rng`` argument
(a ``np.random.Generator``) so a single seed fixes the whole run.
"""
import json
import os

import numpy as np

DEFAULT_SEED = 42

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def make_rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Return a fresh, independent random generator for ``seed``."""
    return np.random.default_rng(seed)


def save_json(obj, name: str, directory: str = RESULTS_DIR) -> str:
    """Save ``obj`` as pretty JSON to ``directory/name`` and return the path."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name)
    text = json.dumps(obj, indent=2, default=_to_builtin)   # serialise fully before touching disk
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)                                   # atomic: never leaves a half-written file
    return path


def load_json(name: str, directory: str = RESULTS_DIR):
    with open(os.path.join(directory, name), encoding="utf-8") as fh:
        return json.load(fh)


def _to_builtin(x):
    """Let json serialise NumPy scalars and arrays."""
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"Not JSON serialisable: {type(x)}")
