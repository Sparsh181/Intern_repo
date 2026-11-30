"""Shared helpers for the Phase 8 experiment scripts.

Each run is saved to results/runs/<exp>/<run>_s<seed>.json. A run whose file
already exists is loaded instead of retrained, so a script can be stopped and
restarted, and plots can be redrawn without retraining (--plot-only).

--quick : 1 epoch on 2,000 training samples, one seed, written to
          results/quick/ (checks a script end to end in well under a minute).
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn.data import Dataset, load_fashion_mnist  # noqa: E402
from nn.model import build_mlp  # noqa: E402
from nn.optim import make_optimizer  # noqa: E402
from nn.train import train  # noqa: E402
from nn.utils import RESULTS_DIR, load_json, make_rng, save_json  # noqa: E402

SEEDS = (0, 1, 2)

# Reference categorical palette (light mode), assigned in this fixed order.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def parse_args(desc: str):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--quick", action="store_true", help="1 epoch, 2k samples, 1 seed")
    ap.add_argument("--plot-only", action="store_true", help="redraw plots from saved json")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    a = ap.parse_args()
    if a.quick:
        a.seeds = a.seeds[:1]
    return a


_DS_CACHE: dict = {}


def get_data(quick: bool) -> Dataset:
    if quick not in _DS_CACHE:
        ds = load_fashion_mnist()
        if quick:
            ds = Dataset(ds.X_train[:2000], ds.y_train[:2000], ds.X_val[:2000], ds.y_val[:2000],
                         ds.X_test, ds.y_test)
        _DS_CACHE[quick] = ds
    return _DS_CACHE[quick]


def run(exp: str, name: str, seed: int, args, *, epochs: int, batch_size: int = 128,
        opt: str = "adam", opt_kw: dict | None = None, model_kw: dict | None = None,
        model_out=None) -> dict:
    """Train one configuration (or load it if already saved) and return its history."""
    opt_kw, model_kw = opt_kw or {}, model_kw or {}
    root = os.path.join(RESULTS_DIR, "quick" if args.quick else "runs", exp)
    fname = f"{name}_s{seed}.json"
    if model_out is None and os.path.exists(os.path.join(root, fname)):
        return load_json(fname, root)
    if args.plot_only:
        raise FileNotFoundError(f"{root}/{fname} missing; run without --plot-only first")
    if args.quick:
        epochs = 1
    print(f"[{exp}] {name} seed={seed} epochs={epochs} bs={batch_size} {opt}{opt_kw} {model_kw}", flush=True)
    model = model_out if model_out is not None else build_mlp(rng=make_rng(seed), **model_kw)
    t0 = time.perf_counter()
    with np.errstate(over="ignore", invalid="ignore"):   # divergence is detected, not fatal
        hist = train(model, make_optimizer(opt, **opt_kw), get_data(args.quick), epochs=epochs,
                     batch_size=batch_size, rng=make_rng(seed + 1000), verbose=True)
    hist["config"] = dict(name=name, seed=seed, epochs=epochs, batch_size=batch_size,
                          opt=opt, opt_kw=opt_kw, model_kw=model_kw)
    hist["wall_time"] = time.perf_counter() - t0
    hist["iter_loss"] = [float(x) for x in hist["iter_loss"]]
    save_json(hist, fname, root)
    return hist


def run_seeds(exp, name, args, **kw) -> list[dict]:
    return [run(exp, name, s, args, **kw) for s in args.seeds]


# --------------------------------------------------------------------------- #
# Aggregation and plotting
# --------------------------------------------------------------------------- #
def stack(hists: list[dict], key: str) -> np.ndarray:
    """(n_seeds, T) array; shorter (diverged) runs are padded with nan."""
    T = max(len(h[key]) for h in hists)
    out = np.full((len(hists), T), np.nan)
    for i, h in enumerate(hists):
        out[i, :len(h[key])] = h[key]
    return out


def mean_std(hists, key):
    a = stack(hists, key)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(a, 0), np.nanstd(a, 0)


def smooth(x, k):
    """Moving average with window k (for noisy per-iteration losses)."""
    k = min(k, max(1, len(x) // 4))   # short (--quick) runs: shrink the window
    if k <= 1:
        return np.asarray(x, float)
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    return (c[k:] - c[:-k]) / k


def summary_row(hists) -> dict:
    """Final / best validation numbers averaged over seeds."""
    best = np.array([h["best_val_acc"] for h in hists])
    final = np.array([h["val_acc"][-1] for h in hists])
    gap = np.array([h["train_acc"][-1] - h["val_acc"][-1] for h in hists])
    return dict(best_val_acc_mean=best.mean(), best_val_acc_std=best.std(),
                final_val_acc_mean=final.mean(), final_val_acc_std=final.std(),
                final_gap_mean=gap.mean(), diverged=sum(h["diverged"] for h in hists),
                n_seeds=len(hists), wall_time_mean=float(np.mean([h["wall_time"] for h in hists])))


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "legend.frameon": False,
    })
    return plt


def band(ax, x, mean, std, color, label, **kw):
    """Mean line with a +-1 std shaded band (band only drawn for >1 seed)."""
    ax.plot(x, mean, color=color, label=label, **kw)
    if np.nanmax(std) > 0:
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)


def out_paths(exp: str, args):
    root = os.path.join(RESULTS_DIR, "quick" if args.quick else "")
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, f"{exp}.png"), f"{exp}_summary.json", root


# --------------------------------------------------------------------------- #
# Final model (Phase 9)
# --------------------------------------------------------------------------- #
FINAL = dict(epochs=30, batch_size=128, opt="adam", opt_kw=dict(lr=1e-3), seed=0)


def run_final(name: str, model_kw: dict, quick: bool = False):
    """Train (or reload) the final model: E4 recipe, seed 0, best-val weights.

    Same recipe and seed as the seed-0 run of that E4 arm. It is bit-identical
    only with the same BLAS thread count (float32 summation order), see README.
    Weights go to results/final_model.npz so the analysis can be re-run cheaply.
    """
    root = os.path.join(RESULTS_DIR, "quick") if quick else RESULTS_DIR
    wpath = os.path.join(root, "final_model.npz")
    model = build_mlp(rng=make_rng(FINAL["seed"]), **model_kw)
    if os.path.exists(wpath):
        z = np.load(wpath, allow_pickle=False)
        if str(z["config"]) == name:
            model.load_state_dict({k: z[k] for k in z.files if k != "config"})
            return model, load_json("final_model_history.json", root)
    args = argparse.Namespace(quick=quick, plot_only=False)
    hist = run("final", name, FINAL["seed"], args, epochs=FINAL["epochs"],
               batch_size=FINAL["batch_size"], opt=FINAL["opt"], opt_kw=FINAL["opt_kw"],
               model_kw=model_kw, model_out=model)
    os.makedirs(root, exist_ok=True)
    np.savez(wpath, config=name, **model.state_dict())
    save_json(hist, "final_model_history.json", root)
    return model, hist
