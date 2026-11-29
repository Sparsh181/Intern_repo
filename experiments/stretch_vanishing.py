"""Phase 10 (stretch): vanishing / exploding gradients in a deep MLP.

Network: 784 -> 10 x 128 hidden -> 10. Four conditions:
  sigmoid + Xavier      sigma'(x) <= 0.25 and ||W|| ~ 1, so each layer shrinks
                        the gradient (~4x)                                     -> vanishing
  sigmoid + N(0, 1)     I expected saturation -> vanishing. Observed instead:
                        the large ||W|| roughly cancels sigma' (gradient
                        ratio first/last ~0.2), but saturated units still
                        learn slowly                                           -> neither, slow
  ReLU + N(0, (2x He std)^2)   per-layer gain ~2 > 1, activations and
                        gradients blow up (~1e4) and SGD diverges              -> exploding
  ReLU + He             gain ~1 per layer                                      -> healthy

(1) Per-layer gradient norm ||dL/dW_l|| at initialisation, 3 seeds, batch of 512.
(2) Short training run with plain SGD (eta=0.05, 5 epochs): Adam would rescale
    each parameter's step and hide the effect we want to show.

Run:  python experiments/stretch_vanishing.py [--quick]
Out:  results/stretch_vanishing.png, results/stretch_vanishing.json
"""
import argparse
import os

import numpy as np

from common import COLORS, RESULTS_DIR, get_data, save_json, setup_mpl, smooth
from nn.model import build_mlp
from nn.optim import SGD
from nn.train import train
from nn.utils import make_rng

SIZES = (784,) + (128,) * 10 + (10,)
HE_STD = np.sqrt(2 / 128)
CONDS = [  # key, label, build_mlp kwargs
    ("sig_xavier", "sigmoid + Xavier", dict(activation="sigmoid", init="xavier")),
    ("sig_big", "sigmoid + N(0, 1)", dict(activation="sigmoid", init="normal", init_std=1.0)),
    ("relu_big", "ReLU + N(0, (2·He std)²)", dict(activation="relu", init="normal", init_std=2 * HE_STD)),
    ("relu_he", "ReLU + He", dict(activation="relu", init="he")),
]


def layer_grad_norms(model, X, y):
    model.loss(X, y, train=True)
    model.backward()
    g = model.grads()
    n = sum(1 for k in g if k.startswith("W"))
    return np.array([np.linalg.norm(g[f"W{i}"].astype(np.float64)) for i in range(1, n + 1)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    ds = get_data(args.quick)
    epochs = 1 if args.quick else 5
    X, y = ds.X_train[:512], ds.y_train[:512]

    norms, hists = {}, {}
    for key, label, kw in CONDS:
        norms[key] = np.stack([layer_grad_norms(build_mlp(SIZES, rng=make_rng(s), **kw), X, y)
                               for s in range(3)])
        print(f"[stretch] {key}: grad norm layer1 {norms[key][:, 0].mean():.2e}  "
              f"layer11 {norms[key][:, -1].mean():.2e}", flush=True)
        with np.errstate(over="ignore", invalid="ignore"):
            hists[key] = train(build_mlp(SIZES, rng=make_rng(0), **kw), SGD(lr=0.05), ds,
                               epochs=epochs, batch_size=128, rng=make_rng(1000), verbose=False)
        h = hists[key]
        print(f"           SGD {epochs} ep: best val acc {h['best_val_acc']:.4f}  diverged={h['diverged']}")

    plt = setup_mpl()
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4))
    layers = np.arange(1, len(SIZES))
    for i, (key, label, _) in enumerate(CONDS):
        m = np.exp(np.log(norms[key]).mean(0))          # geometric mean over seeds
        lo, hi = norms[key].min(0), norms[key].max(0)
        a1.plot(layers, m, color=COLORS[i], marker="o", markersize=4, label=label)
        a1.fill_between(layers, lo, hi, color=COLORS[i], alpha=0.18, linewidth=0)
        h = hists[key]
        if h["iter_loss"]:
            yv = smooth(h["iter_loss"], 50)
            a2.plot(np.arange(len(yv)) + len(h["iter_loss"]) - len(yv), yv, color=COLORS[i], label=label + (" (diverged)" if h["diverged"] else ""))
        a3.plot(h["epoch"], h["val_acc"], color=COLORS[i], marker="o", markersize=4, label=label)
    a1.set(yscale="log", title="‖∂L/∂W‖ per layer at initialisation", xlabel="layer (1 = input side)",
           ylabel="gradient norm (log)", xticks=layers)
    a2.set(yscale="log", title="Training loss, SGD η=0.05 (moving avg. 50)", xlabel="iteration",
           ylabel="cross-entropy")
    a3.set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0, 1))
    a3.axhline(0.1, color="#666666", linewidth=1, linestyle=":")
    for ax in (a1, a2, a3):
        ax.legend(fontsize=8)
    fig.suptitle("Stretch  Vanishing / exploding gradients, 10 hidden layers × 128", x=0.01, ha="left", y=1.04)

    root = os.path.join(RESULTS_DIR, "quick") if args.quick else RESULTS_DIR
    os.makedirs(root, exist_ok=True)
    fig.savefig(os.path.join(root, "stretch_vanishing.png"))
    out = {key: dict(grad_norm_per_layer_mean=np.exp(np.log(norms[key]).mean(0)).tolist(),
                     ratio_first_to_last=float(np.exp(np.log(norms[key][:, 0] / norms[key][:, -1]).mean())),
                     best_val_acc=hists[key]["best_val_acc"], diverged=hists[key]["diverged"],
                     val_acc=hists[key]["val_acc"])
           for key, *_ in CONDS}
    save_json(out, "stretch_vanishing.json", root)
    for k, v in out.items():
        print(f"{k:11s} first/last layer grad ratio {v['ratio_first_to_last']:.2e}")


if __name__ == "__main__":
    main()
