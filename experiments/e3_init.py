"""E3: weight initialisation — zeros vs Xavier vs He (ReLU network, Adam 1e-3).

Run:  python experiments/e3_init.py [--quick] [--plot-only]
Out:  results/e3_init.png, results/e3_init_summary.json
"""
from common import (COLORS, band, mean_std, out_paths, parse_args, run_seeds, save_json,
                    setup_mpl, smooth, stack, summary_row)
import numpy as np

EXP = "e3_init"
EPOCHS = 15
INITS = [("zeros", "zeros"), ("xavier", "Xavier  N(0, 2/(n_in+n_out))"), ("he", "He  N(0, 2/n_in)")]


def main():
    args = parse_args(__doc__)
    res = {k: run_seeds(EXP, k, args, epochs=EPOCHS, model_kw=dict(init=k)) for k, _ in INITS}

    plt = setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.subplots_adjust(wspace=0.3)
    for i, (k, label) in enumerate(INITS):
        h = res[k]
        it = np.stack([smooth(x, 50) for x in stack(h, "iter_loss")])
        band(axes[0], np.arange(it.shape[1]) + 50, it.mean(0), it.std(0), COLORS[i], label)
        for ax, key in ((axes[1], "val_loss"), (axes[2], "val_acc")):
            m, s = mean_std(h, key)
            band(ax, h[0]["epoch"], m, s, COLORS[i], label, marker="o", markersize=4)
    axes[0].set(title="Training loss per iteration (moving avg. 50)", xlabel="iteration",
                ylabel="cross-entropy", yscale="log")
    axes[1].set(title="Validation loss", xlabel="epoch", ylabel="cross-entropy", yscale="log")
    axes[2].set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0, 1))
    axes[2].axhline(0.1, color="#666666", linewidth=1, linestyle=":")
    axes[2].annotate("chance (10%)", (0, 0.1), textcoords="offset points", xytext=(4, 4),
                     fontsize=8, color="#666666")
    for ax in axes:
        ax.legend(fontsize=8, loc="center right")
    fig.suptitle(f"E3  Initialisation (mean ± std over {len(args.seeds)} seed(s))", x=0.01, ha="left", y=1.04)

    png, js, root = out_paths(EXP, args)
    fig.savefig(png)
    summary = {k: summary_row(res[k]) for k, _ in INITS}
    summary["initial_val_loss"] = {k: float(np.mean([h["val_loss"][0] for h in res[k]])) for k, _ in INITS}
    save_json(summary, js, root)
    for k, _ in INITS:
        v = summary[k]
        print(f"{k:7s} best val {v['best_val_acc_mean']:.4f} ± {v['best_val_acc_std']:.4f}  "
              f"init loss {summary['initial_val_loss'][k]:.3f}")
    print("saved", png)


if __name__ == "__main__":
    main()
