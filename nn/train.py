"""Training loop and evaluation (Phase 7)."""
import time

import numpy as np

from .data import batch_iterator
from .layers import SoftmaxCrossEntropy


def evaluate(model, X, y, batch_size: int = 2000) -> tuple[float, float]:
    """Mean cross-entropy (data loss only, no L2) and accuracy, eval mode."""
    ce = SoftmaxCrossEntropy()
    total_loss, correct = 0.0, 0
    for start in range(0, len(X), batch_size):
        xb, yb = X[start:start + batch_size], y[start:start + batch_size]
        logits = model.forward(xb, train=False)
        total_loss += ce.forward(logits, yb) * len(yb)
        correct += int((logits.argmax(axis=1) == yb).sum())
    return total_loss / len(X), correct / len(X)


def train(model, optimizer, ds, epochs: int, batch_size: int, rng: np.random.Generator,
          train_eval_size: int = 10_000, keep_best: bool = True, verbose: bool = True) -> dict:
    """Mini-batch training with per-epoch validation.

    ds         : nn.data.Dataset (uses X_train/y_train and X_val/y_val only)
    rng        : generator for shuffling
    train_eval_size : train metrics are measured on a fixed subset of this
                 size (in eval mode) to keep epochs fast
    keep_best  : restore the weights from the epoch with best val accuracy

    Returns a history dict. Epoch 0 = before any update.
    Stops early (diverged=True) if the loss becomes nan/inf.
    """
    Xtr, ytr = ds.X_train, ds.y_train
    Xev, yev = Xtr[:train_eval_size], ytr[:train_eval_size]
    hist = {"iter_loss": [], "epoch": [], "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [], "time": [], "diverged": False}

    def log_epoch(ep, t):
        trl, tra = evaluate(model, Xev, yev)
        val, vaa = evaluate(model, ds.X_val, ds.y_val)
        for k, v in zip(("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "time"),
                        (ep, trl, tra, val, vaa, t)):
            hist[k].append(v)
        if verbose:
            print(f"  epoch {ep:3d}  train {trl:.4f}/{tra:.4f}  val {val:.4f}/{vaa:.4f}  {t:6.1f}s")
        return vaa

    t0 = time.perf_counter()
    best_acc, best_state, best_epoch = log_epoch(0, 0.0), model.state_dict(), 0

    for ep in range(1, epochs + 1):
        for xb, yb in batch_iterator(Xtr, ytr, batch_size, rng):
            loss = model.loss(xb, yb, train=True)
            if not np.isfinite(loss):
                hist["diverged"] = True
                break
            model.backward()
            optimizer.step(model.params(), model.grads())
            hist["iter_loss"].append(loss)
        if hist["diverged"]:
            if verbose:
                print(f"  diverged in epoch {ep} (loss = {loss})")
            break
        vaa = log_epoch(ep, time.perf_counter() - t0)
        if vaa > best_acc:
            best_acc, best_state, best_epoch = vaa, model.state_dict(), ep

    if keep_best:
        model.load_state_dict(best_state)
    hist["best_epoch"], hist["best_val_acc"] = best_epoch, best_acc
    hist["iters_per_epoch"] = -(-len(Xtr) // batch_size)
    return hist
